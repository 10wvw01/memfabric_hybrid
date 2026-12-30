#pragma once
#include "memfabric_matmul_all_reduce_inline_layout.h"

// 2048 token 的调度预算下，最后一个 128 行块经常只剩部分有效行。
#ifdef __CCE_AICORE__
__aicore__
#endif
constexpr bool tp2_near_2048_rows(uint32_t rows)
{
    return rows >= kInlineShortRows - kInlineTileRows && rows <= kInlineShortRows;
}

// A packet sends one readiness notification and one GET on the paired protocol.
#ifdef __CCE_AICORE__
__aicore__
#endif
constexpr uint32_t tp2_projection_tiles(uint32_t rows)
{
    return rows <= kInlineShortRows ? 2U : kInlinePairs;
}

#ifdef __CCE_AICORE__
__aicore__
#endif
constexpr uint32_t tp2_projection_packets(uint32_t rows)
{
    return rows == 0 ? 0 : 1U + (rows - 1U) / (tp2_projection_tiles(rows) * kInlineTileRows);
}

constexpr uint32_t kTp2ShortPackets = tp2_projection_packets(kInlineShortRows);
constexpr uint32_t kTp2LongPackets = tp2_projection_packets(kMaxRows);
constexpr uint32_t kTp2MaxPackets = kTp2ShortPackets > kTp2LongPackets ? kTp2ShortPackets : kTp2LongPackets;
static_assert(kInlinePairs % tp2_projection_tiles(kInlineShortRows) == 0, "incomplete short packet group");
static_assert(kInlinePairs % tp2_projection_tiles(kMaxRows) == 0, "incomplete long packet group");
static_assert(kTp2MaxPackets <= kInlineCores, "reserve one completion slot and one issuer per packet");
