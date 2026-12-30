"""CPU coverage for routing and preservation of the original TP2 row order."""

from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_ascend_adapter import tp2_ar as ar


@pytest.mark.parametrize(
    "scheduled,done,lengths,expected",
    [
        ([8, 8], [2048, 2050], [2048, 2048], None),
        ([1920, 8], [128, 2048], [2048, 2048], (0, 1920, 1928)),
        ([8, 1920], [4096, 0], [4096, 2048], (8, 1928, 1928)),
        ([8, 1920, 16], [4096, 0, 4096], [4096, 2048, 4096], (8, 1928, 1944)),
        ([2048, 1920], [0, 0], [2048, 4096], (0, 3968, 3968)),
        ([2049], [0], [2048], (0, 2048, 2049)),
        ([1024, 8, 1024], [0, 2048, 0], [1024, 2048, 1024], None),
        ([640, 16], [0, 2048], [2048, 2048], None),
        ([1025], [0], [1025], None),
        ([4096], [0], [4096], (0, 4096, 4096)),
        ([4160], [0], [8192], None),
        ([], [], [], None),
    ],
)
def test_prompt_region(scheduled, done, lengths, expected):
    assert ar.prompt_region(scheduled, done, lengths) == expected


def test_layout_uses_current_prompt_and_ignores_padding():
    entry = SimpleNamespace()
    runner = SimpleNamespace(
        _build_attention_metadata=lambda **kw: ({"X.self_attn.attn": entry}, None),
        use_cp=False,
        input_batch=SimpleNamespace(num_computed_tokens_cpu=[2048, 0, 0], num_prompt_tokens=[2048, 4096, 2048]),
    )
    ar.install_layout(runner)
    result, _ = runner._build_attention_metadata(
        num_scheduled_tokens_np=[8, 1920, 1920], num_scheduled_tokens=1928, num_reqs=2
    )
    assert result["X.self_attn.attn"].memfabric_ar_region == (8, 1928, 1928)
    runner.input_batch.num_computed_tokens_cpu[1] = 4096
    runner._build_attention_metadata(num_scheduled_tokens_np=[8, 8, 0], num_scheduled_tokens=16, num_reqs=2)
    assert entry.memfabric_ar_region is None


def dummy_runtime():
    runtime = ar.TP2Reduce.__new__(ar.TP2Reduce)
    runtime.metadata_key = "attn"
    runtime.observer = None
    runtime.backend = "fused"
    runtime.session = Mock()
    runtime.rank = 0
    runtime.bound = Counter()
    runtime.calls = Counter()
    runtime.skipped = Counter()
    runtime.mixed = Counter()
    runtime.moe_min_rows = ar.MIN_ROWS
    return runtime


def test_padded_and_graph_decode_use_stock():
    runtime = dummy_runtime()
    entry = SimpleNamespace(memfabric_ar_region=(8, 1928, 1928))
    ctx = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE, attn_metadata={"attn": entry})
    with patch.object(ar, "get_forward_context", return_value=ctx):
        assert runtime.region(1928) == (8, 1928)
        assert runtime.region(1936) is None
        assert runtime.region(4097) is None
        assert runtime.region(8) is None
        ctx.cudagraph_runtime_mode = CUDAGraphMode.FULL
        assert runtime.region(1928) is None


def test_projection_mixed_rows_and_fallback():
    runtime = dummy_runtime()
    base = Mock(side_effect=lambda x: (x + 1, None))
    runtime.region = Mock(return_value=(8, 1032))

    def project(x, w, y, a, b):
        assert (a, b) == (8, 1032)
        y[a:b].copy_(x[a:b] + 2)

    runtime.project_rows = Mock(side_effect=project)
    method = type("AscendUnquantizedLinearMethod", (), {})()
    layer = SimpleNamespace(
        input_is_parallel=True,
        bias=None,
        reduce_results=True,
        return_bias=True,
        tp_size=2,
        weight=torch.empty((2048, 2048), dtype=torch.float16),
        quant_method=method,
        forward=base,
    )
    with patch.object(ar.torch_npu, "npu_format_cast", side_effect=lambda x, fmt: x, create=True):
        runtime.bind_projection(layer, "gdn", 0)
    x = torch.zeros(1040, 2048, dtype=torch.float16)
    out, bias = layer.forward(x)
    assert bias is None and base.call_count == 2
    assert torch.all(out[8:1032] == 2) and torch.all(out[:8] == 1) and torch.all(out[1032:] == 1)
    assert runtime.calls == runtime.mixed == {"gdn.0": 1}
    runtime.region.return_value = None
    assert torch.all(layer.forward(x)[0] == 1)
    assert base.call_count == 3 and runtime.project_rows.call_count == 1


def test_moe_tail_respects_prompt_order_and_falls_back_on_both_sides():
    runtime = dummy_runtime()
    x = torch.arange(10, dtype=torch.float16)[:, None].expand(10, 16).contiguous()
    w = torch.ones_like(x)
    gate = torch.ones(10, 1, dtype=torch.float16) * 0.5

    def reduce_rows(a, b, g, y):
        y.copy_(a + g * b + 4)

    runtime.reduce_rows = Mock(side_effect=reduce_rows)
    with patch.object(ar, "tensor_model_parallel_all_reduce", side_effect=lambda t: t + 2) as native:
        y = runtime.moe_rows((2, 8), x, w, gate)
    assert native.call_count == 2 and runtime.reduce_rows.call_count == 1
    ref = x + gate * w + 2
    ref[2:8] += 2
    torch.testing.assert_close(y, ref, rtol=0, atol=0)


@pytest.mark.parametrize("mixed", [False, True])
def test_mc2_only_receives_prompt(mixed):
    runtime = dummy_runtime()
    runtime.backend = "mc2"
    runtime.session = None
    runtime.comm = "tp"
    start = 8 if mixed else 0
    runtime.region = Mock(return_value=(start, start + 1024))
    layer = SimpleNamespace(
        input_is_parallel=True,
        bias=None,
        reduce_results=True,
        return_bias=True,
        tp_size=2,
        weight=torch.zeros((2048, 2048), dtype=torch.float16),
        quant_method=type("AscendUnquantizedLinearMethod", (), {})(),
        forward=Mock(side_effect=lambda x: (x + 1, None)),
    )
    x = torch.zeros(start + 1024, 2048, dtype=torch.float16)
    with (
        patch.object(ar.torch_npu, "npu_format_cast", side_effect=lambda t, fmt: t) as cast,
        patch.object(ar.torch_npu, "get_npu_format", return_value=2),
        patch.object(ar.torch_npu, "npu_mm_all_reduce_base", side_effect=lambda t, w, comm: t + 2) as mc2,
    ):
        runtime.bind_projection(layer, "full", 3)
        out, bias = layer.forward(x)
    assert cast.call_args.args[1] == 2
    assert mc2.call_count == 1 and mc2.call_args.args[0].shape == (1024, 2048)
    assert mc2.call_args.args[2] == "tp"
    assert bias is None and torch.all(out[start:] == 2) and torch.all(out[:start] == 1)
    assert runtime.calls["full.3"] == 1 and runtime.mixed["full.3"] == int(mixed)
