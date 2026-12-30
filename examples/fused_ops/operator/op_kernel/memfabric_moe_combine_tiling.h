#pragma once

#include "memfabric_moe_all_reduce_tiling.h"

constexpr uint32_t kTopK = 8;
constexpr uint32_t kLocalOnly = 0;
constexpr uint32_t kAfterCompute = 1;
constexpr uint32_t kOrderedGet = 2;
constexpr uint32_t kReadyGet = 3;
constexpr uint32_t kEqualRows = 0;
constexpr uint32_t kIncreasingRows = 1;
constexpr uint32_t kDecreasingRows = 2;

struct MemfabricMoeCombineTilingData {
    uint64_t gva;
    uint64_t symm;
    uint64_t status;
    uint32_t rank;
    uint32_t rows;
    uint32_t expertRows;
    uint32_t parts;
    uint32_t mode;
    uint32_t layout;
    uint32_t waitWindows;
};

// 非末包按 8 核 × 每核两行对齐。最后不足 16 行的部分仍按每两行分配，保留对齐。
#ifdef __CCE_AICORE__
__aicore__
#endif
    inline uint32_t
    CombineBoundary(uint32_t i, uint32_t parts, uint32_t rows, uint32_t layout)
{
    if (i == parts)
        return rows;
    const uint32_t align = kInlineCores * 2;
    const uint32_t chunks = rows / align;
    if (layout == kEqualRows)
        return (i * chunks / parts) * align;
    const uint32_t j = layout == kIncreasingRows ? i : parts - i;
    const uint32_t denominator = parts * (parts + 1);
    const uint32_t position = (j * (j + 1) * chunks + denominator / 2) / denominator;
    return (layout == kIncreasingRows ? position : chunks - position) * align;
}

// 两个 token 的 16 个 FP16 路由权重占 32 B。核间分界点保证索引和权重都能无填充搬入 UB。
#ifdef __CCE_AICORE__
__aicore__
#endif
    inline uint32_t
    CombineCoreBoundary(uint32_t first, uint32_t end, uint32_t core)
{
    const uint32_t span = (end - first) / kInlineCores;
    return first + ((core * span) & ~1U);
}
