#pragma once
#include <ATen/MemoryOverlap.h>
#include "memfabric_moe_combine_tiling.h"

namespace custom {
namespace {
// 分块 HCCL 对照保留完整专家输出，逆索引仍然以整个输入为基准。
void combineMoe(const at::Tensor &down, const at::Tensor &shared, const at::Tensor &gate, const at::Tensor &inverse,
                const at::Tensor &probs, at::Tensor &out, int64_t gva, int64_t symm, int64_t status, int64_t rank,
                int64_t parts, int64_t mode, int64_t layout)
{
    TORCH_CHECK(shared.dim() == 2 && shared.size(1) == kWidth, "Expected shared output [tokens,2048]");
    const int64_t rows = shared.size(0);
    const bool local = mode == kLocalOnly;
    TORCH_CHECK(rows >= (local ? kInlineRowsAlign : kMinRows) && rows <= kMaxRows && rows % kInlineRowsAlign == 0,
                "MoE token rows must be divisible by eight, got ", rows);
    TORCH_CHECK(down.dim() == 2 && down.size(1) == kWidth && down.size(0) >= rows * kTopK &&
                    down.size(0) <= kMaxRows * kTopK && down.size(0) % kTopK == 0 && gate.numel() == rows &&
                    inverse.numel() == rows * kTopK && probs.dim() == 2 && probs.size(0) == rows &&
                    probs.size(1) == kTopK && shared.sizes() == out.sizes(),
                "Inconsistent top-8 MoE dimensions");
    TORCH_CHECK(inverse.device() == down.device() && inverse.scalar_type() == at::kInt && inverse.is_contiguous(),
                "Expected contiguous INT32 inverse row indices on the same die");
    for (const auto &t : {down, shared, gate, probs, out}) {
        TORCH_CHECK(t.device() == down.device() && t.scalar_type() == at::kHalf && t.is_contiguous(),
                    "Expected contiguous FP16 tensors on the same die");
    }
    for (const auto &src : {down, shared, gate, inverse, probs})
        at::assert_no_overlap(out, src);
    TORCH_CHECK(parts >= 1 && parts <= kInlineCores && mode >= 0 && mode <= kReadyGet && layout >= 0 &&
                    layout <= kDecreasingRows,
                "Invalid MoE packet configuration");
    TORCH_CHECK(local ? parts == 1
                      : (gva && symm >= static_cast<int64_t>(kTailFloor) && status && rank >= 0 && rank < 2),
                "Invalid MoE communication context");
    TORCH_CHECK(c10_npu::currentStreamCaptureStatusMayInitCtx() == c10_npu::CaptureStatus::None,
                "MoE combine requires eager prefill");
    const int64_t expertRows = down.size(0);
    EXEC_NPU_CMD_V1(aclnnMemfabricMoeCombine, down, shared, gate, inverse, probs, gva, symm, status, rank, rows,
                    expertRows, parts, mode, layout, out);
}
} // namespace
} // namespace custom

TORCH_LIBRARY_FRAGMENT(custom, m)
{
    m.def("memfabric_moe_combine(Tensor down, Tensor shared, Tensor gate, Tensor inverse, Tensor probs, Tensor(a!) out,"
          " int gva, int symm, int status, int rank, int parts, int mode, int layout) -> ()");
}
TORCH_LIBRARY_IMPL(custom, PrivateUse1, m)
{
    m.impl("memfabric_moe_combine", &custom::combineMoe);
}
