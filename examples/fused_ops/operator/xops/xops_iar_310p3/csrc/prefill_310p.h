#pragma once
#include "memfabric_tail310p_tiling.h"

namespace custom {
namespace {
TransferWindow moeWindow(int64_t base, uint32_t count)
{
    static auto submit = getSubmit();
    TORCH_CHECK(c10_npu::currentStreamCaptureStatusMayInitCtx() == c10_npu::CaptureStatus::None,
                "MemFabric MoE prefill requires eager dispatch");
    return {submit, static_cast<uint64_t>(base), count};
}


void reduceTail(const at::Tensor& routed, const at::Tensor& shared, const at::Tensor& gate,
                at::Tensor& result, int64_t gva, int64_t symm, int64_t status, int64_t rank, int64_t parts, bool prepared)
{
    const int64_t rows = routed.size(0);
    TORCH_CHECK(routed.dim() == 2 && routed.size(1) == kWidth && shared.sizes() == routed.sizes() &&
                result.sizes() == routed.sizes() && (prepared ? gate.sizes() == routed.sizes() : gate.numel() == rows), "Bad MoE tail dimensions");
    for (const auto& t : {routed, shared, gate, result}) {
        TORCH_CHECK(t.device() == routed.device() && t.scalar_type() == at::kHalf &&
                    t.is_contiguous(), "Expected contiguous FP16 MoE tail tensors on a single die");
    }
    TORCH_CHECK(rows >= 1024 && rows <= kMaxRows && rows % 64 == 0 && parts >= 1 && parts <= 8 &&
                rank >= 0 && rank < 2 && gva && status && symm >= static_cast<int64_t>(kTailFloor),
                "Invalid MoE tail geometry");
    const int64_t ready = prepared;
    const auto window = moeWindow(gva, tp2_tail_requests(static_cast<uint32_t>(parts), prepared));
    EXEC_NPU_CMD_V1(aclnnMemfabricTail310p, window, routed, shared, gate, gva, symm, status, rank,
                    rows, parts, ready, result);
}
}
}

TORCH_LIBRARY_FRAGMENT(custom, m)
{
    m.def("memfabric_tail310p(Tensor routed, Tensor shared, Tensor gate, Tensor(a!) out, int gva, int symm,"
          " int status, int rank, int parts, bool prepared) -> ()");
}
TORCH_LIBRARY_IMPL(custom, PrivateUse1, m)
{
    m.impl("memfabric_tail310p", &custom::reduceTail);
}
