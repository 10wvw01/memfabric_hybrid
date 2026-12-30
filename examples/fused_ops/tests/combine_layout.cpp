#include <cassert>
#include <cstdint>
#include <iostream>
#include "memfabric_moe_combine_tiling.h"

// 同一包内 8 核的读写范围要连续且互斥，允许最后一个包只有 8 行余数。
static void VerifyPacket(uint32_t first, uint32_t end)
{
    assert(end > first && (end - first) % kInlineRowsAlign == 0);
    uint32_t expected = first;
    for (uint32_t core = 0; core < kInlineCores; ++core) {
        const uint32_t start = CombineCoreBoundary(first, end, core);
        const uint32_t stop = CombineCoreBoundary(first, end, core + 1);
        assert(start == expected && stop >= start && stop <= end);
        assert((start * kTopK * 2) % 32 == 0 && ((stop - start) * kTopK * 2) % 32 == 0);
        assert(stop - start <= kMaxRows / kInlineCores);
        expected = stop;
    }
    assert(expected == end);
}

int main()
{
    int cases = 0;
    for (uint32_t rows = kInlineRowsAlign; rows <= kMaxRows; rows += kInlineRowsAlign) {
        for (uint32_t parts = 1; parts <= (rows >= kMinRows ? kInlineCores : 1); ++parts) {
            for (uint32_t layout = kEqualRows; layout <= kDecreasingRows; ++layout) {
                uint32_t start = CombineBoundary(0, parts, rows, layout);
                assert(start == 0);
                for (uint32_t i = 1; i <= parts; ++i) {
                    uint32_t end = CombineBoundary(i, parts, rows, layout);
                    VerifyPacket(start, end);
                    start = end;
                }
                assert(start == rows);
                ++cases;
            }
        }
    }
    std::cout << "Checked " << cases << " layouts\n";
}
