/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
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
#include <mockcpp/mockcpp.hpp>

#include <sys/mman.h>
#include <unistd.h>
#include <limits>
#include <vector>

#define private   public
#define protected public
#include "hybm_host_shm_segment.h"
#undef private
#undef protected

#include "hybm_ex_info_transfer.h"
#include "hybm_va_manager.h"

using namespace ock::mf;

class HybmHostShmSegmentTest : public testing::Test {
protected:
    static MemSegmentOptions MakeOptions(uint64_t size = HYBM_LARGE_PAGE_SIZE * 2UL, uint32_t rankCnt = 3U,
                                         uint32_t rankId = 1U)
    {
        MemSegmentOptions options{};
        options.segType = HYBM_MST_DRAM;
        options.size = size;
        options.maxSize = size;
        options.rankCnt = rankCnt;
        options.rankId = rankId;
        return options;
    }

    static void SetManualMemoryWindow(HybmHostShmSegment &segment, std::vector<uint8_t> &window)
    {
        segment.globalVirtualAddress_ = window.data();
        segment.totalVirtualSize_ = window.size();
        segment.localVirtualBase_ = segment.globalVirtualAddress_ + segment.options_.size * segment.options_.rankId;
    }

    static void ResetManualMemoryWindow(HybmHostShmSegment &segment)
    {
        segment.globalVirtualAddress_ = nullptr;
        segment.totalVirtualSize_ = 0;
        segment.localVirtualBase_ = nullptr;
    }

    void SetUp() override
    {
        GlobalMockObject::reset();
    }

    void TearDown() override
    {
        GlobalMockObject::verify();
        GlobalMockObject::reset();
    }
};

TEST_F(HybmHostShmSegmentTest, ValidateOptions_CoversSuccessAndInvalidBranches)
{
    auto options = MakeOptions();
    HybmHostShmSegment segment(options, 0);
    EXPECT_EQ(segment.ValidateOptions(), BM_OK);

    options = MakeOptions();
    options.segType = HYBM_MST_HBM;
    HybmHostShmSegment badType(options, 0);
    EXPECT_EQ(badType.ValidateOptions(), BM_INVALID_PARAM);

    options = MakeOptions();
    options.size = 0;
    HybmHostShmSegment zeroSize(options, 0);
    EXPECT_EQ(zeroSize.ValidateOptions(), BM_INVALID_PARAM);

    options = MakeOptions();
    options.size = HYBM_LARGE_PAGE_SIZE / 2UL;
    HybmHostShmSegment misalignedSize(options, 0);
    EXPECT_EQ(misalignedSize.ValidateOptions(), BM_INVALID_PARAM);

    options = MakeOptions((1ULL << 63U), 2U, 0U);
    HybmHostShmSegment overflow(options, 0);
    EXPECT_EQ(overflow.ValidateOptions(), BM_INVALID_PARAM);
}

TEST_F(HybmHostShmSegmentTest, AllocLocalMemory_CoversValidUnalignedAndOverflow)
{
    auto options = MakeOptions(HYBM_LARGE_PAGE_SIZE * 2UL, 2U, 1U);
    HybmHostShmSegment segment(options, 0);
    std::vector<uint8_t> window(options.size * options.rankCnt, 0U);
    SetManualMemoryWindow(segment, window);

    MemSlicePtr slice;
    ASSERT_EQ(segment.AllocLocalMemory(HYBM_LARGE_PAGE_SIZE, slice), BM_OK);
    ASSERT_NE(slice, nullptr);
    EXPECT_EQ(slice->index_, 0U);
    EXPECT_EQ(slice->size_, HYBM_LARGE_PAGE_SIZE);
    EXPECT_EQ(slice->vAddress_, reinterpret_cast<uint64_t>(segment.localVirtualBase_));
    EXPECT_EQ(slice->gva_, reinterpret_cast<uint64_t>(segment.globalVirtualAddress_) + options.size * options.rankId);

    MemSlicePtr unalignedSlice;
    EXPECT_EQ(segment.AllocLocalMemory(HYBM_LARGE_PAGE_SIZE / 2UL, unalignedSlice), BM_INVALID_PARAM);

    MemSlicePtr overflowSlice;
    EXPECT_EQ(segment.AllocLocalMemory(HYBM_LARGE_PAGE_SIZE * 2UL, overflowSlice), BM_INVALID_PARAM);

    ResetManualMemoryWindow(segment);
}

TEST_F(HybmHostShmSegmentTest, ExportSlice_CoversNullUnknownSerializeAndCacheReuse)
{
    auto options = MakeOptions(HYBM_LARGE_PAGE_SIZE * 2UL, 2U, 1U);
    HybmHostShmSegment segment(options, 0);
    std::vector<uint8_t> window(options.size * options.rankCnt, 0U);
    SetManualMemoryWindow(segment, window);

    std::string exInfo;
    EXPECT_EQ(segment.Export(nullptr, exInfo), BM_INVALID_PARAM);

    auto unknownSlice =
        std::make_shared<MemSlice>(9U, HYBM_MEM_TYPE_HOST, MEM_PT_TYPE_SVM, reinterpret_cast<uint64_t>(window.data()),
                                   reinterpret_cast<uint64_t>(window.data()), HYBM_LARGE_PAGE_SIZE);
    EXPECT_EQ(segment.Export(unknownSlice, exInfo), BM_INVALID_PARAM);

    MemSlicePtr localSlice;
    ASSERT_EQ(segment.AllocLocalMemory(HYBM_LARGE_PAGE_SIZE, localSlice), BM_OK);
    ASSERT_NE(localSlice, nullptr);

    ASSERT_EQ(segment.Export(localSlice, exInfo), BM_OK);
    ASSERT_EQ(segment.exportMap_.count(localSlice->index_), 1U);

    ShmExportInfo info{};
    ASSERT_EQ(LiteralExInfoTranslater<ShmExportInfo>{}.Deserialize(exInfo, info), BM_OK);
    EXPECT_EQ(info.magic, DRAM_SLICE_EXPORT_INFO_MAGIC);
    EXPECT_EQ(info.version, EXPORT_INFO_VERSION);
    EXPECT_EQ(info.mappingOffset, 0U);
    EXPECT_EQ(info.sliceIndex, localSlice->index_);
    EXPECT_EQ(info.rankId, options.rankId);
    EXPECT_EQ(info.size, localSlice->size_);
    EXPECT_EQ(info.pageTblType, MEM_PT_TYPE_SVM);
    EXPECT_EQ(info.memSegType, HYBM_MST_DRAM);
    EXPECT_EQ(info.exchangeType, HYBM_INFO_EXG_IN_NODE);
    EXPECT_FALSE(info.useHugetlbfs);

    std::string cached = "cache_miss";
    ASSERT_EQ(segment.Export(localSlice, cached), BM_OK);
    EXPECT_EQ(cached, exInfo);

    ResetManualMemoryWindow(segment);
}

TEST_F(HybmHostShmSegmentTest, Import_ReturnsInvalidParamWhenDeserializeFails)
{
    HybmHostShmSegment segment(MakeOptions(), 0);
    std::vector<std::string> allExInfo{"bad_format"};

    EXPECT_EQ(segment.Import(allExInfo, nullptr), BM_INVALID_PARAM);
}

TEST_F(HybmHostShmSegmentTest, Import_ReturnsInvalidParamWhenMagicIsInvalid)
{
    HybmHostShmSegment segment(MakeOptions(), 0);

    ShmExportInfo info{};
    info.magic = 0x1234ULL;
    info.rankId = 0U;
    std::string exInfo;
    ASSERT_EQ(LiteralExInfoTranslater<ShmExportInfo>{}.Serialize(info, exInfo), BM_OK);

    EXPECT_EQ(segment.Import({exInfo}, nullptr), BM_INVALID_PARAM);
}

TEST_F(HybmHostShmSegmentTest, ImportPreservesSlicesRegardlessOfOrderAndCapacity)
{
    constexpr uint64_t chunk = HYBM_LARGE_PAGE_SIZE;
    constexpr uint64_t capacity = 2UL * chunk;
    constexpr uint32_t peer = 0U;
    ShmExportInfo info{};
    info.rankId = peer;
    info.size = chunk;
    std::string first;
    std::string second;
    ASSERT_EQ(LiteralExInfoTranslater<ShmExportInfo>{}.Serialize(info, first), BM_OK);
    info.mappingOffset = chunk;
    info.sliceIndex = 1U;
    ASSERT_EQ(LiteralExInfoTranslater<ShmExportInfo>{}.Serialize(info, second), BM_OK);

    auto &mgr = HybmVaManager::GetInstance();
    for (const auto initial : {chunk, capacity}) {
        auto options = MakeOptions(initial, 2U, 1U);
        options.maxSize = capacity;
        HybmHostShmSegment segment(options, 0);
        const auto window = capacity * options.rankCnt;
        auto *base = static_cast<uint8_t *>(mmap(nullptr, window, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        ASSERT_NE(base, MAP_FAILED);
        segment.globalVirtualAddress_ = base;
        segment.localVirtualBase_ = base + capacity;
        segment.totalVirtualSize_ = window;
        const auto addr = reinterpret_cast<uint64_t>(base);
        for (bool reverse : {false, true}) {
            const int fd = memfd_create("host_shm_import", MFD_CLOEXEC);
            ASSERT_GE(fd, 0);
            segment.importedShmFds_[peer] = fd;
            ASSERT_EQ(ftruncate(fd, capacity), 0);
            ASSERT_EQ(segment.Import({reverse ? second : first, reverse ? first : second, first}, nullptr), BM_OK);
            ASSERT_EQ(segment.Mmap(), BM_OK);
            for (const auto offset : {0UL, chunk}) {
                auto [slice, found] = mgr.FindAllocByVa(addr + offset);
                ASSERT_TRUE(found);
                EXPECT_EQ(slice.base.va[HVM_HVA], addr + offset);
                EXPECT_EQ(slice.base.size, chunk);
                EXPECT_EQ(slice.RankId(), peer);
            }
            ASSERT_EQ(segment.RemoveImported({peer}), BM_OK);
            EXPECT_FALSE(mgr.FindAllocByVa(addr).second);
            EXPECT_FALSE(mgr.FindAllocByVa(addr + chunk).second);
        }
        ResetManualMemoryWindow(segment);
        munmap(base, window);
    }
}

TEST_F(HybmHostShmSegmentTest, ReleaseSliceMemory_CoversNullUnknownAndValid)
{
    auto options = MakeOptions(HYBM_LARGE_PAGE_SIZE * 2UL, 2U, 1U);
    HybmHostShmSegment segment(options, 0);
    std::vector<uint8_t> window(options.size * options.rankCnt, 0U);
    SetManualMemoryWindow(segment, window);

    EXPECT_EQ(segment.ReleaseSliceMemory(nullptr), BM_INVALID_PARAM);

    auto unknownSlice =
        std::make_shared<MemSlice>(100U, HYBM_MEM_TYPE_HOST, MEM_PT_TYPE_SVM, 0U, 0U, HYBM_LARGE_PAGE_SIZE);
    EXPECT_EQ(segment.ReleaseSliceMemory(unknownSlice), BM_INVALID_PARAM);

    MemSlicePtr localSlice;
    ASSERT_EQ(segment.AllocLocalMemory(HYBM_LARGE_PAGE_SIZE, localSlice), BM_OK);
    ASSERT_NE(localSlice, nullptr);
    EXPECT_EQ(segment.ReleaseSliceMemory(localSlice), BM_OK);

    ResetManualMemoryWindow(segment);
}

TEST_F(HybmHostShmSegmentTest, GetExportSliceSize_ReturnsShmExportInfoSize)
{
    HybmHostShmSegment segment(MakeOptions(), 0);
    size_t size = 0U;

    EXPECT_EQ(segment.GetExportSliceSize(size), BM_OK);
    EXPECT_EQ(size, sizeof(ShmExportInfo));
}

TEST_F(HybmHostShmSegmentTest, UnReserveMemorySpace_NoCrash)
{
    HybmHostShmSegment segment(MakeOptions(), 0);
    auto ret = segment.UnReserveMemorySpace();
    EXPECT_EQ(ret, BM_OK);
}

TEST_F(HybmHostShmSegmentTest, MemoryInRange_NoInit_ReturnsFalse)
{
    HybmHostShmSegment segment(MakeOptions(), 0);
    EXPECT_FALSE(segment.MemoryInRange(reinterpret_cast<void *>(0x1000), 0));
}

TEST_F(HybmHostShmSegmentTest, ReleaseSliceMemory_NullSlice_NoCrash)
{
    HybmHostShmSegment segment(MakeOptions(), 0);
    auto ret = segment.ReleaseSliceMemory(nullptr);
    EXPECT_NE(ret, BM_OK);
}

TEST_F(HybmHostShmSegmentTest, DramGrowthPreservesExistingDataAndRejectsOverflow)
{
    auto options = MakeOptions(HYBM_LARGE_PAGE_SIZE, 1U, 0U);
    options.maxSize = 2 * options.size;
    HybmHostShmSegment segment(options, 0);
    ASSERT_EQ(segment.ValidateOptions(), BM_OK);
    const int fd = memfd_create("host_shm_growth", MFD_CLOEXEC);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(ftruncate(fd, options.size), 0);
    auto *base = static_cast<uint8_t *>(mmap(nullptr, options.maxSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    ASSERT_NE(base, MAP_FAILED);
    ASSERT_EQ(mmap(base, options.size, PROT_READ | PROT_WRITE, MAP_FIXED | MAP_SHARED, fd, 0), base);
    segment.globalVirtualAddress_ = base;
    segment.localVirtualBase_ = base;
    segment.totalVirtualSize_ = options.maxSize;
    segment.localShmFd_ = fd;
    MemSlicePtr first, second, overflow;
    EXPECT_EQ(segment.AllocLocalMemory(options.size, first), BM_OK);
    base[0] = 42;
    EXPECT_EQ(segment.AllocLocalMemory(options.size, second), BM_OK);
    EXPECT_EQ(lseek(fd, 0, SEEK_END), static_cast<off_t>(options.maxSize));
    EXPECT_EQ(segment.AllocLocalMemory(options.size, overflow), BM_INVALID_PARAM);
    EXPECT_EQ(segment.ReleaseSliceMemory(second), BM_OK);
    EXPECT_EQ(lseek(fd, 0, SEEK_END), static_cast<off_t>(options.size));
    EXPECT_EQ(base[0], 42);
    EXPECT_EQ(segment.ReleaseSliceMemory(first), BM_OK);
    segment.localShmFd_ = -1;
    close(fd);
    ResetManualMemoryWindow(segment);
    munmap(base, options.maxSize);
}
