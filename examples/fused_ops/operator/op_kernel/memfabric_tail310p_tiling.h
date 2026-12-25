#pragma once
#include "smem_mm_iar_310p3_inline_layout.h"

struct MemfabricTail310pTilingData {
    uint64_t gva;
    uint64_t symm;
    uint64_t status;
    uint32_t rank;
    uint32_t rows;
    uint32_t parts;
    uint32_t prepared;
};

// One SDMA producer per physical AICore. Keep flag lines and receive
// buffers disjoint from the inline MatMul workspace.
constexpr uint64_t kTailEpoch = kInlineDoneOff + kInlineCores * 64;
constexpr uint64_t kTailFlag = kTailEpoch + kInlineCores * 64;
constexpr uint64_t kTailBase = kInlineUsableBytes;
constexpr uint64_t kTailFloor = kTailBase + 2 * kDataBytes + (2ULL << 20);
static_assert(kTailFlag + 2 * kInlineCores * 64 <= kInlineRecvOff, "tail flags exceed control space");

// On a paired build the optional MoE path coalesces the eight local slices
// of each packet. The SDMA host service must expect a signal and a GET per
// packet. A prepared independent reduction still sends from every core.
#ifdef __CCE_AICORE__
__aicore__
#endif
constexpr uint32_t tp2_tail_requests(uint32_t parts, bool prepared)
{
    return (prepared ? kInlineCores : 2U) * parts;
}
static_assert(tp2_tail_requests(1, false) == 2 && tp2_tail_requests(8, false) == 16,
              "grouped MoE requires one notification and one GET per packet");
constexpr uint64_t kTailProgress = kTailFlag + 2 * kInlineCores * 64;
constexpr uint64_t kTailDone = kTailProgress + kInlineCores * 64;
static_assert(kTailDone + kInlineCores * 64 <= kInlineRecvOff, "grouped tail control area overlaps payload");
static_assert(tp2_tail_requests(4, true) == 4 * kInlineCores,
              "independent reduction must use a separate producer per core");
