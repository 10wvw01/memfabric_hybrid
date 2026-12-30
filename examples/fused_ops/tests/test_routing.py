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
    runtime.merged = Counter()
    runtime.fuse_mixed = False
    runtime.moe_min_rows = ar.MIN_ROWS
    return runtime


@pytest.mark.parametrize("fuse_mixed", [False, True])
def test_padded_and_graph_decode_use_stock(fuse_mixed):
    runtime = dummy_runtime()
    runtime.fuse_mixed = fuse_mixed
    entry = SimpleNamespace(memfabric_ar_region=(8, 1928, 1928))
    ctx = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE, attn_metadata={"attn": entry})
    with patch.object(ar, "get_forward_context", return_value=ctx):
        assert runtime.region(1928) == (8, 1928)
        assert runtime.region(1936) is None
        assert runtime.region(4097) is None
        assert runtime.region(8) is None
        ctx.cudagraph_runtime_mode = CUDAGraphMode.FULL
        assert runtime.region(1928) is None


@pytest.mark.parametrize("rows", [1928, 1936, 1944, 1952])
@pytest.mark.parametrize("site", ["full.3", "gdn.0", "moe.0"])
def test_fuse_mixed_only_after_prompt_validation(rows, site):
    runtime = dummy_runtime()
    prompt = (rows - 1920, rows)
    assert runtime.fused_rows(site, prompt, rows) == prompt
    runtime.fuse_mixed = True
    assert runtime.fused_rows(site, prompt, rows) == (0, rows)
    assert runtime.fused_rows(site, (0, 1920), 1928) == (0, 1928)
    assert runtime.fused_rows(site, (0, 1920), 1921) == (0, 1920)
    assert runtime.fused_rows(site, (0, 1920), 1920) == (0, 1920)
    assert runtime.merged == {site: 2}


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

    runtime.fuse_mixed = True
    runtime.region.return_value = (8, 1032)
    runtime.project_rows.side_effect = lambda x, w, y, a, b: y[a:b].copy_(x[a:b] + 2)
    out, _ = layer.forward(x)
    assert torch.all(out == 2) and base.call_count == 3
    assert runtime.project_rows.call_args.args[-2:] == (0, 1040)
    assert runtime.mixed["gdn.0"] == 2 and runtime.merged["gdn.0"] == 1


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


def test_merged_moe_uses_one_collective_and_preserves_row_order():
    runtime = dummy_runtime()
    runtime.fuse_mixed = True
    x = torch.arange(1928, dtype=torch.float16)[:, None].expand(1928, 16).contiguous()
    w = torch.ones_like(x)
    gate = torch.ones(1928, 1, dtype=torch.float16)
    runtime.reduce_rows = Mock(side_effect=lambda a, b, g, y: y.copy_(a + b * g))
    with patch.object(ar, "tensor_model_parallel_all_reduce") as native:
        region = runtime.fused_rows("moe.0", (8, 1928), len(x))
        out = runtime.moe_rows(region, x, w, gate)
    native.assert_not_called()
    runtime.reduce_rows.assert_called_once()
    torch.testing.assert_close(out, x + 1, rtol=0, atol=0)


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


def combine_fixture():
    rt = dummy_runtime()
    rt.args = (1, 2, 3, 0)
    rt.parts = 8
    rt.moe_combine = "ordered"
    n = 16
    values = torch.zeros((n, ar.WIDTH), dtype=torch.half)
    gate = torch.full((n, 1), 0.125, dtype=torch.half)
    hidden = values.repeat(8, 1)
    meta = SimpleNamespace(
        topk_weights=torch.ones((n, 8), dtype=torch.half),
        expanded_row_idx=torch.arange(n * 8, dtype=torch.int32),
        restore_shape=values.shape,
    )
    return rt, values, gate, hidden, meta


@pytest.mark.parametrize("mode,expected", [("ordered", 2), ("ready", 3)])
def test_combine_replaces_unpermute_once_and_restores_the_dispatcher(mode, expected):
    runtime, values, gate, hidden, meta = combine_fixture()
    runtime.moe_combine = mode
    original = Mock()
    dispatcher = type("Dispatcher", (), {"token_combine": original})()

    def run():
        return dispatcher.token_combine(hidden_states=hidden, combine_metadata=meta)

    with patch.object(ar.torch.ops.custom, "memfabric_moe_combine", create=True) as kernel:
        out, used = runtime.combine_experts(dispatcher, run, values, gate)
    original.assert_not_called()
    kernel.assert_called_once_with(
        hidden, values, gate, meta.expanded_row_idx, meta.topk_weights, out, *runtime.args, 8, expected, 0
    )
    assert used and dispatcher.token_combine is original and "token_combine" not in vars(dispatcher)


@pytest.mark.parametrize("failure", ["bias", "index", "weights", "restore", "length", "outside", "matrix"])
def test_combine_keeps_native_unpermute_for_unsupported_inputs(failure):
    runtime, values, gate, hidden, meta = combine_fixture()
    original = Mock()
    dispatcher = SimpleNamespace(token_combine=original)
    bias = 1 if failure == "bias" else None
    if failure == "index":
        meta.expanded_row_idx = meta.expanded_row_idx.long()
    elif failure == "weights":
        meta.topk_weights = meta.topk_weights[:, :4].contiguous()
    elif failure == "restore":
        meta.restore_shape = (1, *meta.restore_shape)
    elif failure == "length":
        meta.expanded_row_idx = meta.expanded_row_idx[:-1]
    elif failure == "matrix":
        hidden = hidden[:-1]

    def run():
        return dispatcher.token_combine(hidden, meta, bias)

    with (
        patch.object(ar.torch.ops.custom, "memfabric_moe_combine", create=True) as kernel,
        patch.object(ar, "get_ident", side_effect=[1, 2 if failure == "outside" else 1]),
    ):
        out, used = runtime.combine_experts(dispatcher, run, values, gate)
    kernel.assert_not_called()
    original.assert_called_once_with(hidden, meta, bias)
    assert not used and out is original.return_value and dispatcher.token_combine is original


@pytest.mark.parametrize("bound", [False, True])
def test_dispatcher_restored_on_failed_kernel(bound):
    runtime, values, gate, hidden, meta = combine_fixture()
    original = Mock()
    dispatcher = type("Dispatcher", (), {"token_combine": original})()
    if bound:
        dispatcher.token_combine = original

    def run():
        return dispatcher.token_combine(hidden, meta)

    with (
        patch.object(ar.torch.ops.custom, "memfabric_moe_combine", side_effect=RuntimeError("boom"), create=True),
        pytest.raises(RuntimeError, match="boom"),
    ):
        runtime.combine_experts(dispatcher, run, values, gate)
    assert ("token_combine" in vars(dispatcher)) == bound
    assert dispatcher.token_combine is original


@pytest.mark.parametrize("region,merged", [(None, False), ((0, 1024), True), ((8, 1032), True)])
def test_only_prefill_combined_output_skips_the_second_reduce(region, merged):
    rt, values, gate, _, _ = combine_fixture()
    rt.combined = Counter()
    rt.fuse_mixed = True
    x = torch.empty((1032 if region and region[0] else 1024, ar.WIDTH), dtype=torch.half)
    rt.region = Mock(return_value=region)
    # 验证已归约的输出直接进入下一步。构造非常规步长，防止它触发原有尾部的二次归约。
    result = torch.empty((ar.WIDTH, len(x)), dtype=x.dtype).t()
    rt.moe_inputs = Mock(return_value=(result, values, gate, True))
    rt.moe_rows = Mock()
    runner = fake_runner()
    native = runner.forward
    ctx = SimpleNamespace(flash_comm_v1_enabled=False, in_profile_run=False, moe_comm_type=ar.MoECommType.ALLGATHER)
    rt.bind_moe(runner, 17)
    with patch.object(ar, "_EXTRA_CTX", ctx):
        out = runner.forward(x, None)
    assert out is (result if merged else native.return_value)
    assert native.call_count == int(not merged) and rt.combined["moe.17"] == int(merged)
    assert rt.moe_inputs.call_count == int(merged)
    runner._maybe_reduce_final_output.assert_not_called()
    rt.moe_rows.assert_not_called()


def fake_runner():
    return SimpleNamespace(
        forward=Mock(),
        _shared_experts=SimpleNamespace(gate_up_proj=object(), expert_gate=object()),
        is_internal_router=False,
        multistream_overlap_shared_expert=False,
        dynamic_eplb=False,
        enable_shared_expert_dp=False,
        routed_scaling_factor=1,
        routed_output_transform=None,
        routed_input_transform=None,
        moe_config=SimpleNamespace(hidden_dim=ar.WIDTH),
        _maybe_add_zero_expert_output=lambda out: out,
        _maybe_reduce_final_output=Mock(),
    )


@pytest.mark.parametrize("n,count", [(1928, 4), (1024, 3), (2048, 8)])
def test_chunked_hccl_uses_exact_offsets_and_waits_after_last_launch(n, count):
    from vllm_ascend_adapter import moe_hccl

    meta = torch.arange(n * 8, dtype=torch.int32)
    probs = meta.view(n, 8)
    shared = torch.arange(n, dtype=torch.int32)
    out = torch.zeros_like(shared)
    events = []
    group = object()

    def combine(down, local, gate, indices, topk, dest, *args):
        assert dest.storage_offset() * 8 == indices.storage_offset() == topk.storage_offset()
        assert dest.storage_offset() == gate.storage_offset() == local.storage_offset()
        assert len(dest) == len(local) == len(topk) == len(gate) == len(indices) // 8 > 0
        assert len(dest) % 8 == 0
        assert args == (0, 0, 0, 0, 1, 0, 0)
        dest.copy_(local + 1)
        events.append("kernel")

    def reduce(tensor, **kwargs):
        assert kwargs == {"group": group, "async_op": True}
        events.append("launch")
        tensor.add_(2)
        return SimpleNamespace(wait=lambda: events.append("wait"))

    with (
        patch.object(ar.torch.ops.custom, "memfabric_moe_combine", side_effect=combine, create=True),
        patch.object(moe_hccl.dist, "all_reduce", side_effect=reduce),
    ):
        actual = moe_hccl.chunked_hccl(None, shared, shared, meta, probs, out, count, group)
    torch.testing.assert_close(actual, shared + 3, rtol=0, atol=0)
    assert events == ["kernel", "launch"] * count + ["wait"] * count


def test_worker_captures_first_mixed_layer_once_and_never_overwrites(tmp_path):
    worker = dummy_runtime()
    worker.rank = 1
    worker.moe_combine = "ordered"
    worker.fuse_mixed = True
    worker.capture_moe(tmp_path, 2048)
    data = [torch.full((8, 2), i) for i in range(6)]
    worker.capture(*data)
    assert worker.capture is None
    saved = torch.load(tmp_path / "moe-2048-r1.pt", weights_only=True)
    assert saved["layer"] == 17 and saved["rank"] == 1 and saved["input"] == 2048
    for name, value in zip(("down", "shared", "gate", "inverse", "probs", "out"), data, strict=True):
        assert torch.equal(saved[name], value)
    worker.capture_moe(tmp_path, 2048)
    with pytest.raises(FileExistsError):
        worker.capture(*data)


def test_isolated_hccl_fallback_does_not_use_a_memfabric_session():
    rt = dummy_runtime()
    rt.backend = "hccl"
    rt.session = None
    rt.region = Mock(return_value=(0, 1024))
    x = torch.zeros((1024, ar.WIDTH), dtype=torch.half)
    gate = torch.ones((1024, 1), dtype=x.dtype)
    rt.moe_inputs = Mock(return_value=(x, x, gate, False))
    rt.moe_rows = Mock()
    runner = fake_runner()
    ctx = SimpleNamespace(flash_comm_v1_enabled=False, in_profile_run=False, moe_comm_type=ar.MoECommType.ALLGATHER)
    rt.bind_moe(runner, 0)
    with patch.object(ar, "_EXTRA_CTX", ctx):
        result = runner.forward(x, None)
    assert result is runner._maybe_reduce_final_output.return_value
    runner._maybe_reduce_final_output.assert_called_once()
    rt.moe_rows.assert_not_called()
    assert rt.skipped["moe.0"] == 1 and rt.calls["moe.0"] == 0
