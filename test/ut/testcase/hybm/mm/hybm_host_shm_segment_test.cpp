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

#include <fcntl.h>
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

TEST_F(HybmHostShmSegmentTest, Import_DeduplicatesDuplicateRanksIntoImports)
{
    auto options = MakeOptions();
    options.dataOpType = HYBM_DOP_TYPE_HOST_SHM;
    HybmHostShmSegment segment(options, 0);

    ShmExportInfo first{};
    first.rankId = 0U;
    first.bootIdHead = segment.bootIdHead_;
    first.sliceIndex = 1U;
    first.mappingOffset = 128U;
    first.size = HYBM_LARGE_PAGE_SIZE;
    first.useHugetlbfs = false;

    ShmExportInfo duplicate = first;
    duplicate.sliceIndex = 2U;
    duplicate.mappingOffset = 256U;
    duplicate.useHugetlbfs = true;

    ShmExportInfo second{};
    second.rankId = 2U;
    second.bootIdHead = segment.bootIdHead_;
    second.sliceIndex = 3U;
    second.mappingOffset = 512U;
    second.size = HYBM_LARGE_PAGE_SIZE;
    second.useHugetlbfs = true;

    std::string ex1;
    std::string ex2;
    std::string ex3;
    ASSERT_EQ(LiteralExInfoTranslater<ShmExportInfo>{}.Serialize(first, ex1), BM_OK);
    ASSERT_EQ(LiteralExInfoTranslater<ShmExportInfo>{}.Serialize(duplicate, ex2), BM_OK);
    ASSERT_EQ(LiteralExInfoTranslater<ShmExportInfo>{}.Serialize(second, ex3), BM_OK);

    ASSERT_EQ(segment.Import({ex1, ex2, ex3}, nullptr), BM_OK);
    ASSERT_EQ(segment.imports_.size(), 2U);
    EXPECT_EQ(segment.imports_[0].rankId, 0U);
    EXPECT_EQ(segment.imports_[0].sliceIndex, 1U);
    EXPECT_EQ(segment.imports_[1].rankId, 2U);
    EXPECT_EQ(segment.imports_[1].sliceIndex, 3U);
    EXPECT_EQ(segment.imports_[0].useHugetlbfs, false);
    EXPECT_EQ(segment.imports_[1].useHugetlbfs, true);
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

TEST_F(HybmHostShmSegmentTest, RejectsInvalidRankAndRemoteMachineBeforeMapping)
{
    HybmHostShmSegment segment(MakeOptions(), 0);
    ShmExportInfo info{};
    info.rankId = segment.options_.rankCnt;
    info.bootIdHead = segment.bootIdHead_;
    std::string ex;
    ASSERT_EQ(LiteralExInfoTranslater<ShmExportInfo>{}.Serialize(info, ex), BM_OK);
    EXPECT_EQ(segment.Import({ex}, nullptr), BM_INVALID_PARAM);
    info.rankId = 0;
    info.bootIdHead ^= 1;
    ASSERT_EQ(LiteralExInfoTranslater<ShmExportInfo>{}.Serialize(info, ex), BM_OK);
    EXPECT_EQ(segment.Import({ex}, nullptr), BM_INVALID_PARAM);
    EXPECT_TRUE(segment.imports_.empty());
}

TEST_F(HybmHostShmSegmentTest, SdmaIsolatesJobsAndEntitiesWithIdenticalRanks)
{
    auto options = MakeOptions();
    const int id = getpid();
    HybmHostShmSegment first(options, id);
    HybmHostShmSegment second(options, id);
    HybmHostShmSegment other(options, id + 1);
    ASSERT_EQ(first.OpenLocalShm(), BM_OK);
    ASSERT_EQ(second.OpenLocalShm(), BM_OK);
    ASSERT_EQ(other.OpenLocalShm(), BM_OK);
    EXPECT_NE(first.fileSlot_, second.fileSlot_);
    EXPECT_NE(first.inode_, second.inode_);
    EXPECT_NE(first.inode_, other.inode_);
    options.dataOpType = HYBM_DOP_TYPE_HOST_SHM;
    HybmHostShmSegment host(options, id);
    EXPECT_NE(host.GetShmFilePath(1), first.GetShmFilePath(1));
}

TEST_F(HybmHostShmSegmentTest, SdmaTracksRemoteHvaOnlyWhileMapped)
{
    // 使用独占文件，避免触碰同机业务进程的 rank 0 和 1。
    const uint32_t peer = 100 + getpid() % 1000;
    const auto size = HYBM_LARGE_PAGE_SIZE;
    HybmHostShmSegment owner(MakeOptions(size, peer + 1, peer), 0);
    owner.useHugetlbfs_ = false;
    ASSERT_EQ(owner.OpenLocalShm(), BM_OK);
    ASSERT_EQ(ftruncate(owner.localShmFd_, size), 0);
    HybmHostShmSegment segment(MakeOptions(size, peer + 1, 0), 0);
    const auto total = size * (peer + 1UL);
    auto base = mmap(nullptr, total, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    ASSERT_NE(base, MAP_FAILED);
    segment.globalVirtualAddress_ = static_cast<uint8_t *>(base);
    segment.totalVirtualSize_ = total;
    ShmExportInfo source{};
    source.rankId = peer;
    source.fileSlot = owner.fileSlot_;
    source.inode = owner.inode_;
    const auto gva = reinterpret_cast<uint64_t>(base) + size * peer;
    auto &mgr = HybmVaManager::GetInstance();
    ASSERT_EQ(segment.MapImportedShm(source, size), BM_OK);
    ASSERT_TRUE(segment.CheckSdmaReaches(peer));
    ++source.inode;
    EXPECT_EQ(segment.MapImportedShm(source, size), BM_INVALID_PARAM);
    --source.inode;
    auto [info, found] = mgr.FindAllocByVa(gva + 16);
    ASSERT_TRUE(found);
    EXPECT_EQ(info.base.va[HVM_HVA], gva);
    EXPECT_EQ(info.importedRankId, peer);
    ASSERT_EQ(segment.RemoveImported({peer}), BM_OK);
    EXPECT_FALSE(segment.CheckSdmaReaches(peer));
    EXPECT_FALSE(mgr.FindAllocByVa(gva, HVM_HVA).second);
    ASSERT_EQ(segment.MapImportedShm(source, size), BM_OK);
    ASSERT_EQ(segment.Unmap(), BM_OK);
    EXPECT_FALSE(mgr.FindAllocByVa(gva).second);
}

TEST_F(HybmHostShmSegmentTest, SdmaGrowsWithoutMovingExistingSlices)
{
    const uint32_t peer = 100 + getpid() % 1000;
    const auto size = HYBM_LARGE_PAGE_SIZE;
    auto options = MakeOptions(size, peer + 1, peer);
    options.maxSize = 3 * size;
    HybmHostShmSegment owner(options, 0);
    options.rankId = 0;
    options.size = options.maxSize;
    HybmHostShmSegment reader(options, 0);
    const auto total = options.maxSize * options.rankCnt;
    for (auto *segment : {&owner, &reader}) {
        auto base = mmap(nullptr, total, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        ASSERT_NE(base, MAP_FAILED);
        segment->globalVirtualAddress_ = static_cast<uint8_t *>(base);
        segment->totalVirtualSize_ = total;
    }
    owner.localVirtualBase_ = owner.globalVirtualAddress_ + peer * options.maxSize;
    ASSERT_EQ(owner.OpenLocalShm(), BM_OK);
    ASSERT_EQ(ftruncate(owner.localShmFd_, size), 0);
    ASSERT_EQ(mmap(owner.localVirtualBase_, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, owner.localShmFd_, 0),
              owner.localVirtualBase_);
    auto *remote = reader.globalVirtualAddress_ + peer * options.maxSize;
    std::vector<MemSlicePtr> slices(3);
    for (size_t i = 0; i < slices.size(); ++i) {
        ASSERT_EQ(owner.AllocLocalMemory(size, slices[i]), BM_OK);
        ASSERT_EQ(slices[i]->gva_, reinterpret_cast<uint64_t>(owner.localVirtualBase_ + i * size));
        owner.localVirtualBase_[i * size] = i + 1;
        std::string info;
        ASSERT_EQ(owner.Export(slices[i], info), BM_OK);
        ASSERT_EQ(reader.Import({info, info}, nullptr), BM_OK);
        ASSERT_EQ(reader.Mmap(), BM_OK);
        EXPECT_EQ(remote[i * size], i + 1);
        EXPECT_EQ(remote[0], 1);
        EXPECT_EQ(reader.remoteMappings_.at(peer).ends.size(), i + 1);
        EXPECT_TRUE(HybmVaManager::GetInstance().FindAllocByVa(reinterpret_cast<uint64_t>(remote + i * size)).second);
    }
    MemSlicePtr extra;
    EXPECT_EQ(owner.AllocLocalMemory(size, extra), BM_INVALID_PARAM);
    EXPECT_EQ(reader.RemoveImported({peer}), BM_OK);
    for (const auto &slice : slices) {
        EXPECT_EQ(owner.ReleaseSliceMemory(slice), BM_OK);
    }
    EXPECT_FALSE(HybmVaManager::GetInstance().FindAllocByVa(reinterpret_cast<uint64_t>(remote + 2 * size)).second);
}

TEST_F(HybmHostShmSegmentTest, SdmaRejectsInvalidGrowthBeforeMapping)
{
    const auto size = HYBM_LARGE_PAGE_SIZE;
    auto options = MakeOptions(size, 2, 0);
    options.maxSize = size * 2;
    HybmHostShmSegment segment(options, 0);
    ShmExportInfo info{};
    info.rankId = 1;
    info.bootIdHead = segment.bootIdHead_;
    info.size = size;
    for (uint64_t offset : {1UL, options.maxSize, UINT64_MAX}) {
        info.mappingOffset = offset;
        std::string exported;
        ASSERT_EQ(LiteralExInfoTranslater<ShmExportInfo>{}.Serialize(info, exported), BM_OK);
        EXPECT_EQ(segment.Import({exported}, nullptr), BM_INVALID_PARAM);
    }
    EXPECT_TRUE(segment.imports_.empty());
    EXPECT_FALSE(segment.CheckSdmaReaches(1));

    std::vector<uint8_t> window(options.maxSize * options.rankCnt);
    SetManualMemoryWindow(segment, window);
    segment.allocatedSize_ = size;
    MemSlicePtr slice;
    // 文件描述符无效时，扩容不能消耗剩余容量或留下可访问的地址记录。
    EXPECT_EQ(segment.AllocLocalMemory(size, slice), BM_ERROR);
    EXPECT_EQ(segment.allocatedSize_, size);
    EXPECT_EQ(slice, nullptr);
    auto addr = reinterpret_cast<uint64_t>(window.data() + size);
    EXPECT_FALSE(HybmVaManager::GetInstance().FindAllocByVa(addr).second);
    ResetManualMemoryWindow(segment);
}
