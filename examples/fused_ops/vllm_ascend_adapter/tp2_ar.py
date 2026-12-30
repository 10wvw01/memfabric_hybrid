"""TP=2 FP16 AllReduce at Qwen attention projections and the MoE tail on 310P."""

from collections import Counter
from functools import wraps
from threading import get_ident

import torch
import torch_npu
from vllm.config import CUDAGraphMode
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType

WIDTH = 2048
MIN_ROWS = 1024
MAX_ROWS = 4096
ROWS_ALIGN = 64
MIXED_ALIGN = 8
SITES = ("full", "gdn", "moe")
POOL_BYTES = 96 << 20


def prompt_region(scheduled, computed, lengths):
    """Find the contiguous prompt interval and unpadded length before choosing a reduction path."""
    begin = end = None
    offset = 0
    for count, done, length in zip(scheduled, computed, lengths, strict=True):
        count = int(count)
        n = min(count, max(0, int(length) - int(done)))
        if n:
            if end is not None and offset != end:
                return None
            if begin is None:
                begin = offset
            end = offset + n
        offset += count
    if begin is None or end - begin < MIN_ROWS or end - begin > MAX_ROWS or (end - begin) % ROWS_ALIGN:
        return None
    return begin, end, offset


def install_layout(runner):
    original = runner._build_attention_metadata

    @wraps(original)
    def build(*args, **kwargs):
        metadata, common = original(*args, **kwargs)
        if isinstance(metadata, dict) and kwargs.get("num_scheduled_tokens") is not None and not runner.use_cp:
            n = kwargs["num_reqs"]
            region = prompt_region(
                kwargs["num_scheduled_tokens_np"][:n],
                runner.input_batch.num_computed_tokens_cpu[:n],
                runner.input_batch.num_prompt_tokens[:n],
            )
            for name, entry in metadata.items():
                if name.endswith(".self_attn.attn"):
                    entry.memfabric_ar_region = region
        return metadata, common

    runner._build_attention_metadata = build


def tensor_ok(tensor, rows, width=WIDTH):
    return tensor.shape == (rows, width) and tensor.dtype == torch.float16 and tensor.is_contiguous()


class TP2Reduce:
    """Use the same prompt routing for MC2 and MemFabric."""

    def __init__(self, worker, options):
        from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer

        self.rank = int(worker.rank)
        self.backend = options.get("backend", "fused")
        self.session = None
        self.sites = frozenset(options.get("sites", SITES))
        self.moe_combine = options.get("moe_combine", "off")
        self.combined = Counter()
        self.capture = None
        if self.moe_combine not in ("off", "hccl4", "ordered", "ready") or (
            self.moe_combine != "off" and ("moe" not in self.sites or self.backend == "mc2")
        ):
            raise ValueError("moe_combine requires the MoE site and accepts off, hccl4, ordered, or ready")
        self.parts = int(options.get("parts", 8))
        self.moe_min_rows = int(options.get("moe_min_rows", MIN_ROWS))
        self.calls = Counter()
        self.mixed = Counter()
        self.merged = Counter()
        self.fuse_mixed = options.get("fuse_mixed", False)
        self.skipped = Counter()
        self.bound = Counter()
        self.metadata_key = None
        config = worker.vllm_config
        parallel = config.parallel_config
        if (
            self.backend not in ("mc2", "fused", "hccl")
            or (self.backend == "hccl" and (self.sites != {"moe"} or self.moe_combine != "hccl4"))
            or (self.backend == "mc2" and "moe" in self.sites)
            or not isinstance(self.fuse_mixed, bool)
            or (self.fuse_mixed and self.backend == "mc2")
            or not self.sites
            or not self.sites.issubset(SITES)
            or not 1 <= self.parts <= 8
            or not MIN_ROWS <= self.moe_min_rows <= MAX_ROWS
            or self.moe_min_rows % ROWS_ALIGN
            or parallel.tensor_parallel_size != 2
            or parallel.data_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or config.model_config.dtype != torch.float16
            or config.model_config.hf_text_config.model_type not in ("qwen3_5_moe", "qwen3_5_moe_text")
        ):
            raise ValueError("Expected FP16 Qwen3.5/3.6 MoE, TP2, DP1, PP1 with valid reduction sites")
        runner = worker.model_runner
        blocks = [module for module in runner.get_model().modules() if type(module) is Qwen3_5DecoderLayer]
        if len(blocks) != 40 or runner.use_cp:
            raise ValueError("TP2 Prefill requires 40 Qwen decoder layers without context parallelism")
        install_layout(runner)
        for i, block in enumerate(blocks):
            if block.layer_type == "linear_attention":
                if "gdn" in self.sites:
                    self.bind_projection(block.linear_attn.out_proj, "gdn", i)
            else:
                attn = block.self_attn
                if self.metadata_key is None:
                    self.metadata_key = attn.o_proj.prefix.removesuffix(".o_proj") + ".attn"
                if "full" in self.sites:
                    self.bind_projection(attn.o_proj, "full", i)
            if "moe" in self.sites:
                self.bind_moe(block.mlp.experts, i)
        expected = {"full": 10, "gdn": 30, "moe": 40}
        if self.metadata_key is None or any(self.bound[k] != expected[k] for k in self.sites):
            raise RuntimeError(f"Incomplete installation: {self.bound}")
        if self.backend == "mc2":
            from torch import distributed as dist
            from vllm.distributed import get_tp_group

            group = get_tp_group().device_group
            rank = dist.get_global_rank(group, dist.get_rank(group))
            self.comm = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
            return

        from memfabric_fused_ops import KERNEL_ROWS_ALIGN, SmemSession

        if self.fuse_mixed and MIXED_ALIGN % KERNEL_ROWS_ALIGN:
            raise RuntimeError("Rebuild the fused operators with support for 8-row mixed batches")

        # 独立对照只加载本地计算内核。投影和分块归约均走 HCCL，无需启动 SDMA Proxy。
        if self.backend == "hccl":
            return
        dev = int(worker.local_rank)
        self.session = SmemSession(dev, self.rank, 2, store_url=options.get("store_url"), pool_bytes=POOL_BYTES)
        s = self.session
        self.args = (s.gva, s.symm, s.status.data_ptr(), self.rank)
        x = torch.zeros((MIN_ROWS, WIDTH), dtype=torch.float16, device=f"npu:{dev}")
        w = torch_npu.npu_format_cast(torch.zeros((WIDTH, WIDTH), dtype=x.dtype, device=x.device), 29)
        torch.npu.current_stream().synchronize()
        s.barrier()
        for _ in range(3):
            s.launch(x, w, MIN_ROWS)
        torch.npu.current_stream().synchronize()
        s.barrier()
        if any(s.status.cpu().tolist()):
            raise RuntimeError("TP2 MemFabric warmup failed")

    def region(self, rows):
        if self.backend == "fused" and self.session is None:
            return None
        if rows < MIN_ROWS or rows > MAX_ROWS or torch.compiler.is_compiling():
            return None
        ctx = get_forward_context()
        if ctx.cudagraph_runtime_mode != CUDAGraphMode.NONE or not isinstance(ctx.attn_metadata, dict):
            return None
        region = getattr(ctx.attn_metadata.get(self.metadata_key), "memfabric_ar_region", None)
        if region is None or region[2] != rows:
            return None
        return region[:2]

    def fused_rows(self, name, region, rows):
        # region 已检查有效的 prompt 区间、图模式和填充。只有显式开启时才合并验证行。
        if self.fuse_mixed and region != (0, rows) and rows % MIXED_ALIGN == 0:
            self.merged[name] += 1
            return 0, rows
        return region

    def snapshot(self):
        torch.npu.current_stream().synchronize()
        return {
            "rank": self.rank,
            "backend": self.backend,
            "bound": dict(self.bound),
            "calls": dict(self.calls),
            "mixed": dict(self.mixed),
            "fuse_mixed": self.fuse_mixed,
            "merged": dict(self.merged),
            "skipped": dict(self.skipped),
            "status": self.session.status.cpu().tolist() if self.session is not None else [],
            "wait_diagnostics": self.session.wait_diagnostics() if self.session is not None else [],
            "moe_combine": self.moe_combine,
            "combined": dict(self.combined),
            "parts": self.parts,
            "moe_min_rows": self.moe_min_rows,
        }

    def bind_projection(self, layer, site, index):
        if (
            not layer.input_is_parallel
            or layer.bias is not None
            or not layer.reduce_results
            or not layer.return_bias
            or layer.tp_size != 2
            or layer.weight.shape != (WIDTH, WIDTH)
            or layer.weight.dtype != torch.float16
            or type(layer.quant_method).__name__ != "AscendUnquantizedLinearMethod"
        ):
            raise ValueError(f"Unsupported {site} layer {index} projection")
        original = layer.forward
        name = f"{site}.{index}"
        # 310P 的 MC2 二维权重入口使用 ND。提前转换，避免每步重新排布权重。
        weight = torch_npu.npu_format_cast(layer.weight, 2 if self.backend == "mc2" else 29)
        self.bound[site] += 1

        @wraps(original)
        def project(input_, **kwargs):
            region = self.region(len(input_))
            if region is None or kwargs or not tensor_ok(input_, len(input_)):
                if len(input_) >= MIN_ROWS:
                    self.skipped[name] += 1
                return original(input_, **kwargs)
            start, end = self.fused_rows(name, region, len(input_))
            if self.backend == "mc2" and start == 0 and end == len(input_):
                output = torch_npu.npu_mm_all_reduce_base(input_, weight.t(), self.comm)
            else:
                output = torch.empty_like(input_)
                self.project_rows(input_, weight, output, start, end)
            if start or end < len(input_):
                for a, b in ((0, start), (end, len(input_))):
                    if a < b:
                        output[a:b].copy_(original(input_[a:b])[0])
            if region != (0, len(input_)):
                self.mixed[name] += 1
            self.calls[name] += 1
            return output, None

        layer.forward = project

    def project_rows(self, x, w, y, a, b):
        src = x[a:b]
        if torch_npu.get_npu_format(src) != 2:
            src = torch_npu.npu_format_cast(src, 2)
        if self.backend == "mc2":
            y[a:b].copy_(torch_npu.npu_mm_all_reduce_base(src, w.t(), self.comm))
        else:
            self.session.launch(src, w, b - a, out=y[a:b])

    def reduce_rows(self, routed, shared, gate, y, *, prepared=False, parts=None):
        torch.ops.custom.memfabric_moe_all_reduce(routed, shared, gate, y, *self.args, parts or self.parts, prepared)

    def capture_moe(self, directory, length):
        """Save the first mixed step of layer 17 during a separate correctness run."""
        from pathlib import Path

        if self.moe_combine == "off" or not self.fuse_mixed:
            raise ValueError("MoE capture requires whole mixed batches with expert combine enabled")
        target = Path(directory) / f"moe-{length}-r{self.rank}.pt"

        def save(down, shared, gate, inverse, probs, out):
            tensors = {"down": down, "shared": shared, "gate": gate, "inverse": inverse, "probs": probs, "out": out}
            saved = {key: value.cpu() for key, value in tensors.items()}
            with target.open("xb") as f:
                torch.save(dict(input=length, rank=self.rank, layer=17, **saved), f)
            self.capture = None

        self.capture = save

    def combine_experts(self, dispatcher, run, values, gate, capture=None):
        """在原有专家计算完成后使用逆索引，保持原有路由和专家 GMM。"""
        original = dispatcher.token_combine
        bound = "token_combine" in vars(dispatcher)
        owner = get_ident()
        used = False
        n = len(values)

        def combine(hidden_states, combine_metadata, bias=None):
            nonlocal used
            if get_ident() != owner or used or bias is not None:
                return original(hidden_states, combine_metadata, bias)
            inverse = combine_metadata.expanded_row_idx
            probs = combine_metadata.topk_weights
            if (
                tuple(combine_metadata.restore_shape) != (n, WIDTH)
                or not tensor_ok(hidden_states, n * 8)
                or not tensor_ok(probs, n, 8)
                or inverse.dtype != torch.int32
                or inverse.numel() != n * 8
                or not inverse.is_contiguous()
            ):
                return original(hidden_states, combine_metadata, bias)
            out = torch.empty_like(values)
            if self.moe_combine == "hccl4":
                from vllm.distributed import get_tp_group

                from .moe_hccl import chunked_hccl

                chunked_hccl(hidden_states, values, gate, inverse, probs, out, 4, get_tp_group().device_group)
            else:
                mode = 2 if self.moe_combine == "ordered" else 3
                torch.ops.custom.memfabric_moe_combine(
                    hidden_states, values, gate, inverse, probs, out, *self.args, self.parts, mode, 0
                )
            if capture is not None:
                capture(hidden_states, values, gate, inverse, probs, out)
            used = True
            return out

        # 同步 TP2 前向中的 dispatcher 为多个层共用。异常和正常退出都要恢复实例的原始属性。
        dispatcher.token_combine = combine
        try:
            return run(), used
        finally:
            if bound:
                dispatcher.token_combine = original
            else:
                del dispatcher.token_combine

    def moe_inputs(self, runner, hidden_states, router_logits, region, name):
        n = len(hidden_states)
        whole = region == (0, n) or (self.fuse_mixed and n % MIXED_ALIGN == 0)
        early = self.moe_combine != "off" and whole
        shared = runner._shared_experts

        def route():
            return runner.no_shared_forward_impl(hidden_states, router_logits)

        with runner._sequence_parallel_context():
            if not early:
                routed = route()
            hidden = shared.act_fn(runner._shared_experts_part1(hidden_states))
            values, _ = shared.down_proj(hidden)
            logits, _ = shared.expert_gate(hidden_states)
            gate = torch.sigmoid(logits)
            used = False
            if early:
                from vllm_ascend._310p.fused_moe.token_dispatcher import (
                    TokenDispatcherWithAllGather310,
                )

                dispatcher = getattr(_EXTRA_CTX.moe_comm_method, "token_dispatcher", None)
                if (
                    type(dispatcher) is TokenDispatcherWithAllGather310
                    and tensor_ok(values, n)
                    and tensor_ok(gate, n, 1)
                ):
                    capture = self.capture if name == "moe.17" and region != (0, n) else None
                    routed, used = self.combine_experts(dispatcher, route, values, gate, capture)
                else:
                    routed = route()
        return routed, values, gate, used

    def bind_moe(self, runner, index):
        shared = runner._shared_experts
        if (
            getattr(shared, "expert_gate", None) is None
            or hasattr(shared.gate_up_proj, "weight_scale")
            or runner.is_internal_router
            or runner.multistream_overlap_shared_expert
            or runner.dynamic_eplb
            or runner.enable_shared_expert_dp
            or runner.routed_scaling_factor != 1.0
            or runner.routed_output_transform is not None
            or runner.routed_input_transform is not None
            or runner.moe_config.hidden_dim != WIDTH
        ):
            raise ValueError(f"Unsupported MoE layer {index}")
        original = runner.forward
        name = f"moe.{index}"
        self.bound["moe"] += 1

        @wraps(original)
        def forward(hidden_states, router_logits, input_ids=None):
            n = len(hidden_states)
            region = self.region(n)
            if (
                region is None
                or region[1] - region[0] < self.moe_min_rows
                or input_ids is not None
                or not tensor_ok(hidden_states, n)
                or _EXTRA_CTX.flash_comm_v1_enabled
                or _EXTRA_CTX.in_profile_run
                or _EXTRA_CTX.moe_comm_type != MoECommType.ALLGATHER
            ):
                if n >= MIN_ROWS:
                    self.skipped[name] += 1
                return original(hidden_states, router_logits, input_ids)
            routed, values, gate, combined = self.moe_inputs(runner, hidden_states, router_logits, region, name)
            if not combined and (
                self.backend == "hccl" or not (tensor_ok(routed, n) and tensor_ok(values, n) and tensor_ok(gate, n, 1))
            ):
                self.skipped[name] += 1
                result = runner._maybe_reduce_final_output(gate * values + routed, WIDTH)
            else:
                rows = self.fused_rows(name, region, n)
                if combined:
                    # 新内核已完成跨 die 求和，输出可以直接进入模型的后续计算。
                    result = routed
                    self.combined[name] += 1
                else:
                    result = self.moe_rows(rows, routed, values, gate)
                self.calls[name] += 1
                if region != (0, n):
                    self.mixed[name] += 1
            return runner._maybe_add_zero_expert_output(result)

        runner.forward = forward

    def moe_rows(self, region, routed, values, gate):
        start, end = region
        output = torch.empty_like(routed)
        self.reduce_rows(routed[start:end], values[start:end], gate[start:end], output[start:end])
        for a, b in ((0, start), (end, len(routed))):
            if a < b:
                local = gate[a:b] * values[a:b] + routed[a:b]
                output[a:b].copy_(tensor_model_parallel_all_reduce(local))
        return output
