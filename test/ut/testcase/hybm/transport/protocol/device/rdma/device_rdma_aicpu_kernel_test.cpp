/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#include <gtest/gtest.h>
#include <limits>
#include <random>

#include "hybm_rdma_aicpu.h"

using ock::mf::aicpu::RdmaSparseCopyArgs;
using ock::mf::aicpu::RdmaMemoryRegionCache;

namespace {
constexpr uint64_t TEST_LOCAL_BASE = 0x1000ULL;
constexpr uint64_t TEST_REMOTE_BASE = 0x2000ULL;
constexpr uint64_t TEST_REMOTE_SECOND_BASE = 0x3000ULL;
constexpr uint64_t TEST_DEVICE_BASE = 0x100000ULL;
constexpr uint64_t TEST_REGION_BYTES = 512ULL;
constexpr uint32_t TEST_COPY_BYTES = 32U;
constexpr uint32_t TEST_RANDOM_SEED = 17U;
constexpr uint32_t TEST_RANDOM_QUERIES = 10000U;
constexpr uint32_t TEST_REGION_COUNT = 16U;
constexpr uint64_t TEST_ADDRESS_SPAN = 4096ULL;
constexpr uint64_t TEST_OFFSET = 64ULL;

RdmaSparseCopyArgs MakeMemoryArgs()
{
    RdmaSparseCopyArgs args{};
    args.mrCount = 3U;
    args.selfRank = 0U;
    args.regions[0] = {TEST_LOCAL_BASE, TEST_DEVICE_BASE, TEST_REGION_BYTES, 0U, 7U};
    args.regions[1] = {TEST_REMOTE_BASE, 2ULL * TEST_DEVICE_BASE, TEST_REGION_BYTES, 1U, 9U};
    args.regions[2] = {TEST_REMOTE_SECOND_BASE, 3ULL * TEST_DEVICE_BASE, TEST_REGION_BYTES, 2U, 11U};
    return args;
}

TEST(RdmaAicpuMemoryRegionTest, RepeatedHitsAndRegionChanges)
{
    const auto args = MakeMemoryArgs();
    RdmaMemoryRegionCache cache;
    for (uint32_t repeat = 0; repeat < TEST_REGION_COUNT; ++repeat) {
        for (uint32_t region = 0; region < args.mrCount; ++region) {
            const auto address = args.regions[region].address + TEST_OFFSET;
            EXPECT_EQ(cache.Find(args, address, TEST_COPY_BYTES), &args.regions[region]);
            EXPECT_EQ(cache.Find(args, address + TEST_COPY_BYTES, TEST_COPY_BYTES), &args.regions[region]);
        }
    }
}

TEST(RdmaAicpuMemoryRegionTest, CachedHitsRespectBounds)
{
    const auto args = MakeMemoryArgs();
    RdmaMemoryRegionCache cache;
    ASSERT_EQ(cache.Find(args, TEST_REMOTE_BASE, TEST_COPY_BYTES), &args.regions[1]);
    EXPECT_EQ(cache.Find(args, TEST_REMOTE_BASE - 1ULL, TEST_COPY_BYTES), nullptr);
    EXPECT_EQ(cache.Find(args, TEST_REMOTE_BASE + TEST_REGION_BYTES, TEST_COPY_BYTES), nullptr);
    EXPECT_EQ(cache.Find(args, TEST_REMOTE_BASE + TEST_REGION_BYTES - TEST_COPY_BYTES + 1ULL, TEST_COPY_BYTES),
              nullptr);
    EXPECT_EQ(cache.Find(args, TEST_REMOTE_BASE + TEST_REGION_BYTES - TEST_COPY_BYTES, TEST_COPY_BYTES),
              &args.regions[1]);
}

TEST(RdmaAicpuMemoryRegionTest, EarlierSubregionKeepsFirstMatch)
{
    auto args = MakeMemoryArgs();
    args.mrCount = 2U;
    args.regions[0].address = TEST_REMOTE_BASE + TEST_OFFSET;
    args.regions[0].size = TEST_OFFSET;
    RdmaMemoryRegionCache cache;
    ASSERT_EQ(cache.Find(args, TEST_REMOTE_BASE, TEST_COPY_BYTES), &args.regions[1]);
    EXPECT_EQ(cache.Find(args, TEST_REMOTE_BASE + TEST_OFFSET, TEST_COPY_BYTES), &args.regions[0]);
    EXPECT_EQ(cache.Find(args, TEST_REMOTE_BASE + TEST_OFFSET, 2U * TEST_OFFSET), &args.regions[1]);
    EXPECT_EQ(cache.Find(args, TEST_REMOTE_BASE + TEST_OFFSET, TEST_COPY_BYTES), &args.regions[0]);
}

TEST(RdmaAicpuMemoryRegionTest, AliasedRangesKeepFirstKey)
{
    auto args = MakeMemoryArgs();
    args.regions[1].address = args.regions[0].address;
    RdmaMemoryRegionCache cache;
    for (uint32_t repeat = 0; repeat < TEST_REGION_COUNT; ++repeat) {
        const auto *mr = cache.Find(args, TEST_LOCAL_BASE + TEST_OFFSET, TEST_COPY_BYTES);
        ASSERT_EQ(mr, &args.regions[0]);
        EXPECT_EQ(mr->key, 7U);
        EXPECT_EQ(mr->rank, args.selfRank);
    }
}

TEST(RdmaAicpuMemoryRegionTest, AlternatingRangesPreserveEarlierSubregion)
{
    auto args = MakeMemoryArgs();
    args.regions[0].address = TEST_REMOTE_BASE + TEST_OFFSET;
    args.regions[0].size = TEST_OFFSET;
    RdmaMemoryRegionCache cache;
    for (uint32_t repeat = 0U; repeat < TEST_REGION_COUNT; ++repeat) {
        EXPECT_EQ(cache.Find(args, TEST_REMOTE_BASE, TEST_COPY_BYTES), &args.regions[1]);
        EXPECT_EQ(cache.Find(args, TEST_REMOTE_SECOND_BASE, TEST_COPY_BYTES), &args.regions[2]);
        EXPECT_EQ(cache.Find(args, TEST_REMOTE_BASE + TEST_OFFSET, TEST_COPY_BYTES), &args.regions[0]);
        EXPECT_EQ(cache.Find(args, TEST_REMOTE_SECOND_BASE + TEST_OFFSET, TEST_COPY_BYTES), &args.regions[2]);
        EXPECT_EQ(cache.Find(args, TEST_REMOTE_BASE + 2ULL * TEST_OFFSET, TEST_COPY_BYTES), &args.regions[1]);
        EXPECT_EQ(cache.Find(args, TEST_REMOTE_BASE + TEST_OFFSET, TEST_COPY_BYTES), &args.regions[0]);
    }
}

TEST(RdmaAicpuMemoryRegionTest, EmptyAndHighAddressRanges)
{
    RdmaSparseCopyArgs args{};
    RdmaMemoryRegionCache cache;
    EXPECT_EQ(cache.Find(args, TEST_LOCAL_BASE, TEST_COPY_BYTES), nullptr);
    args.mrCount = 2U;
    const auto high = std::numeric_limits<uint64_t>::max() - TEST_REGION_BYTES + 1ULL;
    args.regions[1] = {high, TEST_DEVICE_BASE, TEST_REGION_BYTES, 1U, 9U};
    ASSERT_EQ(cache.Find(args, high, TEST_COPY_BYTES), &args.regions[1]);
    EXPECT_EQ(cache.Find(args, high + TEST_OFFSET, TEST_COPY_BYTES), &args.regions[1]);
    EXPECT_EQ(cache.Find(args, TEST_LOCAL_BASE, TEST_COPY_BYTES), nullptr);
}

TEST(RdmaAicpuMemoryRegionTest, HighestRegionIndex)
{
    RdmaSparseCopyArgs args{};
    constexpr uint32_t regionCount = 64U;
    args.mrCount = regionCount;
    args.regions[regionCount - 1U] = {TEST_REMOTE_BASE, TEST_DEVICE_BASE, TEST_REGION_BYTES, 1U, 9U};
    RdmaMemoryRegionCache cache;
    EXPECT_EQ(cache.Find(args, TEST_REMOTE_BASE, TEST_COPY_BYTES), &args.regions[regionCount - 1U]);
    EXPECT_EQ(cache.Find(args, TEST_REMOTE_BASE + TEST_OFFSET, TEST_COPY_BYTES), &args.regions[regionCount - 1U]);
}

TEST(RdmaAicpuMemoryRegionTest, RandomRangesMatchUncachedLookup)
{
    RdmaSparseCopyArgs args{};
    args.mrCount = TEST_REGION_COUNT;
    std::mt19937 random(TEST_RANDOM_SEED);
    for (uint32_t i = 0; i < args.mrCount; ++i) {
        const auto address = TEST_LOCAL_BASE + random() % TEST_ADDRESS_SPAN;
        const auto bytes = 1ULL + random() % TEST_REGION_BYTES;
        args.regions[i] = {address, TEST_DEVICE_BASE + address, bytes, i, i};
    }
    RdmaMemoryRegionCache cache;
    for (uint32_t query = 0; query < TEST_RANDOM_QUERIES; ++query) {
        const auto address = TEST_LOCAL_BASE + random() % TEST_ADDRESS_SPAN;
        const auto bytes = static_cast<uint32_t>(1U + random() % TEST_COPY_BYTES);
        const ock::mf::aicpu::RdmaMemoryRegion *expected = nullptr;
        for (uint32_t i = 0; i < args.mrCount; ++i) {
            const auto &mr = args.regions[i];
            if (address >= mr.address && address - mr.address < mr.size && bytes <= mr.size - (address - mr.address)) {
                expected = &mr;
                break;
            }
        }
        EXPECT_EQ(cache.Find(args, address, bytes), expected);
    }
}

} // namespace
