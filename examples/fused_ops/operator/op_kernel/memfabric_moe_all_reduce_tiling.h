#pragma once
#include "memfabric_matmul_all_reduce_inline_layout.h"

constexpr uint32_t kPreparedRowsAlign = 64;

struct MemfabricMoeAllReduceTilingData {
    uint64_t gva;
    uint64_t symm;
    uint64_t status;
    uint32_t rank;
    uint32_t rows;
    uint32_t parts;
    uint32_t prepared;
    uint32_t waitWindows;
};

// One SDMA producer per physical AICore. Keep flag lines and receive
// buffers disjoint from the inline MatMul workspace.
constexpr uint64_t kTailEpoch = kInlineDoneOff + kInlineCores * 64;
constexpr uint64_t kTailFlag = kTailEpoch + kInlineCores * 64;
constexpr uint64_t kTailBase = kInlineUsableBytes;
constexpr uint64_t kTailFloor = kTailBase + 2 * kDataBytes + (2ULL << 20);
static_assert(kTailFlag + 2 * kInlineCores * 64 <= kInlineRecvOff, "tail flags exceed control space");

constexpr uint64_t kTailProgress = kTailFlag + 2 * kInlineCores * 64;
constexpr uint64_t kTailDone = kTailProgress + kInlineCores * 64;
static_assert(kTailDone + kInlineCores * 64 <= kInlineRecvOff, "grouped tail control area overlaps payload");
