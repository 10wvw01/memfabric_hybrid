/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#include <chrono>
#include <condition_variable>
#include <mutex>

#include <gtest/gtest.h>
#include <mockcpp/mockcpp.hpp>

#define private   public
#define protected public
#include "hybm_vmm_based_segment.h"
#undef private
#undef protected

#include "hybm_va_manager.h"
#include "vendor/vendor_api.h"
#include "mf_scope_guard.h"

#define MOCKER_CPP(api, TT) MOCKCPP_NS::mockAPI(#api, reinterpret_cast<TT>(api))

using namespace ock::mf;

namespace {
constexpr std::chrono::seconds HAL_MEM_CALL_TIMEOUT{10};
std::mutex gHalMemCallMutex;
std::condition_variable gHalMemCallCv;
int gHalMemUnmapCalls = 0;
int gHalMemReleaseCalls = 0;
int gHalMemAddressFreeCalls = 0;

void RecordHalMemCall(int &counter)
{
    {
        std::lock_guard<std::mutex> lock(gHalMemCallMutex);
        counter++;
    }
    gHalMemCallCv.notify_all();
}

bool WaitHalMemCalls(int unmapCalls, int releaseCalls)
{
    std::unique_lock<std::mutex> lock(gHalMemCallMutex);
    return gHalMemCallCv.wait_for(lock, HAL_MEM_CALL_TIMEOUT, [unmapCalls, releaseCalls] {
        return gHalMemUnmapCalls >= unmapCalls && gHalMemReleaseCalls >= releaseCalls;
    });
}

void ResetHalMemCalls()
{
    std::lock_guard<std::mutex> lock(gHalMemCallMutex);
    gHalMemUnmapCalls = 0;
    gHalMemReleaseCalls = 0;
    gHalMemAddressFreeCalls = 0;
    }

void *reserveExpected = nullptr;
void *reserveResult = nullptr;
void *releasedAddress = nullptr;
size_t reservedWindowSize = 0;
uint64_t reservedWindowFlags = 0;
int reserveReturnCode = BM_OK;

uint32_t createdMemTypes[2]{};
uint32_t createCallCount = 0;
int firstCreateResult = BM_OK;
int secondCreateResult = BM_OK;

int CreatePhysicalFor310P(drv_mem_handle_t **handle, size_t size, const drv_mem_prop *prop, uint64_t flags)
{
    EXPECT_EQ(prop->devid, 7U);
    EXPECT_EQ(prop->side, MEM_DEV_SIDE);
    EXPECT_EQ(prop->pg_type, MEM_HUGE_PAGE_TYPE);
    EXPECT_EQ(size, HYBM_LARGE_PAGE_SIZE);
    EXPECT_EQ(flags, 0U);
    if (createCallCount < 2) {
        createdMemTypes[createCallCount] = prop->mem_type;
    }
    ++createCallCount;
    if (createCallCount == 1 && firstCreateResult != BM_OK) {
        return firstCreateResult;
    }
    if (createCallCount == 2 && secondCreateResult != BM_OK) {
        return secondCreateResult;
    }
    *handle = reinterpret_cast<drv_mem_handle_t *>(0x1234);
    return BM_OK;
}

ock::mf::Result ReserveAddressForTest(void **base, size_t size, size_t, void *expected, uint64_t flags)
{
    reserveExpected = expected;
    reservedWindowSize = size;
    reservedWindowFlags = flags;
    *base = reserveResult == nullptr ? expected : reserveResult;
    return reserveReturnCode;
}

ock::mf::Result ReleaseAddressForTest(void *address)
{
    releasedAddress = address;
    return BM_OK;
}

int HalMemImportOk(drv_mem_handle_type, MemShareHandle *, uint32_t, drv_mem_handle_t **handle)
{
    *handle = reinterpret_cast<drv_mem_handle_t *>(0x1234);
    return BM_OK;
}

int HalMemImportShareableOk(uint64_t, uint32_t, drv_mem_handle_t **handle)
{
    *handle = reinterpret_cast<drv_mem_handle_t *>(0x1234);
    return BM_OK;
}

int HalMemMapOk(void *, size_t, size_t, drv_mem_handle_t *, uint64_t)
{
    return BM_OK;
}

int HalMemMapFail(void *, size_t, size_t, drv_mem_handle_t *, uint64_t)
{
    return BM_ERROR;
}

int gHalMemMapCalls = 0;
int HalMemMapSuccessAfterFirstFailure(void *, size_t, size_t, drv_mem_handle_t *, uint64_t)
{
    return (gHalMemMapCalls++ == 0) ? BM_ERROR : BM_OK;
}

int HalMemReleaseOk(drv_mem_handle_t *)
{
    RecordHalMemCall(gHalMemReleaseCalls);
    return BM_OK;
}

int HalMemUnmapOk(void *)
{
    RecordHalMemCall(gHalMemUnmapCalls);
    return BM_OK;
}

int HalMemAddressReserveOk(void **ptr, size_t, size_t, void *addr, uint64_t)
{
    *ptr = addr;
    return BM_OK;
}

int HalMemAddressFreeOk(void *)
{
    RecordHalMemCall(gHalMemAddressFreeCalls);
    return BM_OK;
}
int peerUserIdForRelease = 1;
int convertPeerResult = BM_OK;
int disablePeerResult = BM_OK;
int disablePeerCalls = 0;

void MockSocType(AscendSocType socType)
{
    MOCKER_CPP(&AscendApiImpl::GetSocName, AscendSocType(*)(AscendApiImpl *))
        .stubs()
        .will(returnValue(socType));
}

ock::mf::Result ConvertPeerForRelease(AscendApiImpl *, int32_t phyId, int32_t *userId)
{
    EXPECT_EQ(phyId, 6);
    *userId = peerUserIdForRelease;
    return convertPeerResult;
}

ock::mf::Result DisablePeerForRelease(AscendApiImpl *, int32_t userId, uint32_t flags)
{
    EXPECT_EQ(userId, 1);
    EXPECT_EQ(flags, 0U);
    ++disablePeerCalls;
    return disablePeerResult;
}

void Mock310PRelease()
{
    MockSocType(ASCEND_310P);
    MOCKER_CPP(&AscendApiImpl::GetLogicDevIdByPhyDevId,
               ock::mf::Result(*)(AscendApiImpl *, int32_t, int32_t *))
        .stubs()
        .will(invoke(ConvertPeerForRelease));
    MOCKER_CPP(&AscendApiImpl::DeviceDisablePeerAccess,
               ock::mf::Result(*)(AscendApiImpl *, int32_t, uint32_t))
        .stubs()
        .will(invoke(DisablePeerForRelease));
}
} // namespace

class HybmVmmBasedSegmentTest : public testing::Test {
protected:
    void SetUp() override
    {
        GlobalMockObject::reset();
        HybmVaManager::GetInstance().ClearAll();
        ResetHalMemCalls();
        originalHalMemRelease_ = DlHalApi::pHalMemRelease;
        peerUserIdForRelease = 1;
        convertPeerResult = BM_OK;
        disablePeerResult = BM_OK;
        disablePeerCalls = 0;
        reserveResult = nullptr;
        reserveExpected = nullptr;
        releasedAddress = nullptr;
        reserveReturnCode = BM_OK;
        createCallCount = 0;
        firstCreateResult = BM_OK;
        secondCreateResult = BM_OK;
    }

    void TearDown() override
    {
        DlHalApi::pHalMemRelease = originalHalMemRelease_;
        GlobalMockObject::verify();
        GlobalMockObject::reset();
        HybmVaManager::GetInstance().ClearAll();
    }

    halMemReleaseFunc originalHalMemRelease_{nullptr};
};

TEST_F(HybmVmmBasedSegmentTest, Mmap_RemoteSlice_SucceedsAndSkipsLocal)
{
    MemSegmentOptions opt{};
    opt.segType = HYBM_MST_DRAM;
    opt.maxSize = HYBM_LARGE_PAGE_SIZE;
    opt.rankCnt = 3UL;
    opt.rankId = 0;
    opt.shared = true;

    HybmVmmBasedSegment seg(opt, 0);
    HybmVaManager::GetInstance().AllocReserveGva(
        {opt.maxSize * opt.rankCnt, opt.maxSize * opt.rankCnt, HYBM_MEM_TYPE_HOST});

    HostSdmaExportInfo local{};
    local.gva = 0x1000;
    local.rankId = 0;
    local.size = HYBM_LARGE_PAGE_SIZE;
    local.segmentType = SEGMENT_TYPE_VMM;

    HostSdmaExportInfo remote{};
    remote.gva = opt.maxSize;
    remote.deviceVa = opt.maxSize;
    remote.rankId = 1;
    remote.size = HYBM_LARGE_PAGE_SIZE;
    remote.segmentType = SEGMENT_TYPE_VMM;
    remote.magic = DRAM_SLICE_EXPORT_INFO_MAGIC;
    remote.superPodId = 1;
    remote.serverId = 1;

    auto sameGva = remote;
    sameGva.rankId = 2U;
    sameGva.deviceVa = opt.maxSize * sameGva.rankId;
    seg.imports_ = {local, remote, sameGva};

    MOCKER_CPP(&MemSegment::CanSdmaReaches, bool (*)(MemSegment *, uint32_t, uint32_t, uint32_t))
        .stubs()
        .will(returnValue(true));
    MOCKER_CPP(&DlHalApi::HalMemImport, int (*)(drv_mem_handle_type, MemShareHandle *, uint32_t, drv_mem_handle_t **))
        .stubs()
        .will(invoke(HalMemImportOk));
    MOCKER_CPP(&DlHalApi::HalMemMap, int (*)(void *, size_t, size_t, drv_mem_handle_t *, uint64_t))
        .stubs()
        .will(invoke(HalMemMapOk));
    // 异步线程最后一次调用是 HalMemRelease；mockcpp 的 ProcStub 在 stub 返回后还会写成员 result，
    // 直接替换函数指针，保证计数到位后线程不再触碰任何 mock 对象
    DlHalApi::pHalMemRelease = HalMemReleaseOk;
    MOCKER_CPP(&DlHalApi::HalMemUnmap, int (*)(void *)).stubs().will(invoke(HalMemUnmapOk));

    auto ret = seg.Mmap();
    EXPECT_EQ(ret, BM_OK);
    EXPECT_TRUE(seg.imports_.empty());
    EXPECT_EQ(seg.mappedGvaMem_.size(), 1U);
    EXPECT_TRUE(seg.mappedGvaMem_.count(remote.gva) == 1U);
    EXPECT_EQ(HybmVaManager::GetInstance().GetAllocCount(), 1U);
    EXPECT_TRUE(seg.CheckSdmaReaches(remote.rankId));
    EXPECT_FALSE(seg.CheckSdmaReaches(sameGva.rankId));
    ASSERT_EQ(seg.RemoveImported({sameGva.rankId}), BM_OK);
    auto &vaManager = HybmVaManager::GetInstance();
    EXPECT_EQ(vaManager.TransformVa(remote.gva, HVM_GVA, HVM_DVA), remote.deviceVa);
    ASSERT_EQ(seg.RemoveImported({remote.rankId}), BM_OK);
    EXPECT_TRUE(WaitHalMemCalls(1, 1)) << "async unmap/release not finished";
    EXPECT_EQ(vaManager.TransformVa(remote.gva, HVM_GVA, HVM_DVA), HVM_INVALID_VA);
}

TEST_F(HybmVmmBasedSegmentTest, Mmap_MapFailure_RollsBackVaInfo)
{
    MemSegmentOptions opt{};
    opt.segType = HYBM_MST_DRAM;
    opt.maxSize = HYBM_LARGE_PAGE_SIZE;
    opt.rankCnt = 2UL;
    opt.rankId = 0;
    opt.shared = true;

    HybmVmmBasedSegment seg(opt, 0);
    HybmVaManager::GetInstance().AllocReserveGva(
        {opt.maxSize * opt.rankCnt, opt.maxSize * opt.rankCnt, HYBM_MEM_TYPE_HOST});

    HostSdmaExportInfo remote{};
    remote.gva = opt.maxSize;
    remote.deviceVa = opt.maxSize;
    remote.rankId = 1;
    remote.size = HYBM_LARGE_PAGE_SIZE;
    remote.segmentType = SEGMENT_TYPE_VMM;
    remote.magic = DRAM_SLICE_EXPORT_INFO_MAGIC;
    remote.superPodId = 1;
    remote.serverId = 1;

    seg.imports_.push_back(remote);

    MOCKER_CPP(&MemSegment::CanSdmaReaches, bool (*)(MemSegment *, uint32_t, uint32_t, uint32_t))
        .stubs()
        .will(returnValue(true));
    MOCKER_CPP(&DlHalApi::HalMemImport, int (*)(drv_mem_handle_type, MemShareHandle *, uint32_t, drv_mem_handle_t **))
        .stubs()
        .will(invoke(HalMemImportOk));
    MOCKER_CPP(&DlHalApi::HalMemMap, int (*)(void *, size_t, size_t, drv_mem_handle_t *, uint64_t))
        .stubs()
        .will(invoke(HalMemMapFail));
    MOCKER_CPP(&DlHalApi::HalMemRelease, int (*)(drv_mem_handle_t *)).stubs().will(invoke(HalMemReleaseOk));

    auto ret = seg.Mmap();
    EXPECT_EQ(ret, BM_ERROR);
    EXPECT_TRUE(seg.mappedGvaMem_.empty());
    EXPECT_EQ(HybmVaManager::GetInstance().GetAllocCount(), 0U);
}

/**
* Mmap_Failure_KeepsPendingImportsForRetry
*  - 映射失败时不得清空 imports_，否则上层重试 hybm_mmap() 时无数据可映射，对端 slice 永久丢失。
*/
TEST_F(HybmVmmBasedSegmentTest, Mmap_Failure_KeepsPendingImportsForRetry)
{
    MemSegmentOptions opt{};
    opt.segType = HYBM_MST_DRAM;
    opt.maxSize = HYBM_LARGE_PAGE_SIZE;
    opt.rankCnt = 2UL;
    opt.rankId = 0;
    opt.shared = true;

    HybmVmmBasedSegment seg(opt, 0);
    HybmVaManager::GetInstance().AllocReserveGva(
        {opt.maxSize * opt.rankCnt, opt.maxSize * opt.rankCnt, HYBM_MEM_TYPE_HOST});

    HostSdmaExportInfo remote{};
    remote.gva = opt.maxSize;
    remote.deviceVa = opt.maxSize;
    remote.rankId = 1;
    remote.size = HYBM_LARGE_PAGE_SIZE;
    remote.segmentType = SEGMENT_TYPE_VMM;
    remote.magic = DRAM_SLICE_EXPORT_INFO_MAGIC;
    remote.superPodId = 1;
    remote.serverId = 1;

    seg.imports_.push_back(remote);
    gHalMemMapCalls = 0;

    MOCKER_CPP(&MemSegment::CanSdmaReaches, bool (*)(MemSegment *, uint32_t, uint32_t, uint32_t))
        .stubs()
        .will(returnValue(true));
    MOCKER_CPP(&DlHalApi::HalMemImport, int (*)(drv_mem_handle_type, MemShareHandle *, uint32_t, drv_mem_handle_t **))
        .stubs()
        .will(invoke(HalMemImportOk));
    MOCKER_CPP(&DlHalApi::HalMemMap, int (*)(void *, size_t, size_t, drv_mem_handle_t *, uint64_t))
        .stubs()
        .will(invoke(HalMemMapSuccessAfterFirstFailure));
    MOCKER_CPP(&DlHalApi::HalMemRelease, int (*)(drv_mem_handle_t *)).stubs().will(invoke(HalMemReleaseOk));
    MOCKER_CPP(&DlHalApi::HalMemUnmap, int (*)(void *)).stubs().will(invoke(HalMemUnmapOk));

    // 首次映射失败：待映射项必须保留，供上层重试
    auto ret = seg.Mmap();
    EXPECT_EQ(ret, BM_ERROR);
    EXPECT_EQ(seg.imports_.size(), 1U);
    EXPECT_TRUE(seg.mappedGvaMem_.empty());

    // 重试成功：从断点继续补齐
    ret = seg.Mmap();
    EXPECT_EQ(ret, BM_OK);
    EXPECT_TRUE(seg.imports_.empty());
    EXPECT_EQ(seg.mappedGvaMem_.size(), 1U);
    EXPECT_EQ(HybmVaManager::GetInstance().GetAllocCount(), 1U);
}

/**
* Mmap_A2_HBM_CrossMachine
*  - A2跨机 Device_rdma访问HBM内存，VaManager中只记录gva和rank_id，hva和dva值0
*/
TEST_F(HybmVmmBasedSegmentTest, Mmap_A2_HBM_CrossMachine)
{
    MemSegmentOptions opt{};
    opt.segType = HYBM_MST_HBM;
    opt.maxSize = HYBM_LARGE_PAGE_SIZE;
    opt.rankCnt = 2UL;
    opt.rankId = 0;
    opt.shared = true;
    opt.dataOpType = static_cast<hybm_data_op_type>(HYBM_DOP_TYPE_SDMA | HYBM_DOP_TYPE_DEVICE_RDMA);

    HybmVmmBasedSegment seg(opt, 0);
    HybmVaManager::GetInstance().AllocReserveGva(
        {opt.maxSize * opt.rankCnt, opt.maxSize * opt.rankCnt, HYBM_MEM_TYPE_DEVICE});

    HostSdmaExportInfo local{};
    local.gva = 0x1000;
    local.rankId = 0;
    local.size = HYBM_LARGE_PAGE_SIZE;
    local.segmentType = SEGMENT_TYPE_VMM;

    HostSdmaExportInfo remote{};
    remote.gva = opt.maxSize;
    remote.deviceVa = opt.maxSize;
    remote.rankId = 1;
    remote.size = HYBM_LARGE_PAGE_SIZE;
    remote.segmentType = SEGMENT_TYPE_VMM;
    remote.magic = VMM_BASE_HBM_SLICE_EXPORT_INFO_MAGIC;
    remote.superPodId = 1;
    remote.serverId = 1;

    seg.imports_ = {local, remote};

    MOCKER_CPP(&MemSegment::CanSdmaReaches, bool (*)(MemSegment *, uint32_t, uint32_t, uint32_t))
        .stubs()
        .will(returnValue(false));
    MOCKER_CPP(&DlHalApi::HalMemImport, int (*)(drv_mem_handle_type, MemShareHandle *, uint32_t, drv_mem_handle_t **))
        .stubs()
        .will(invoke(HalMemImportOk));
    MOCKER_CPP(&DlHalApi::HalMemMap, int (*)(void *, size_t, size_t, drv_mem_handle_t *, uint64_t))
        .stubs()
        .will(invoke(HalMemMapOk));
    MOCKER_CPP(&DlHalApi::HalMemRelease, int (*)(drv_mem_handle_t *)).stubs().will(invoke(HalMemReleaseOk));
    MOCKER_CPP(&DlHalApi::HalMemUnmap, int (*)(void *)).stubs().will(invoke(HalMemUnmapOk));

    auto ret = seg.Mmap();
    EXPECT_EQ(ret, BM_OK);
    EXPECT_TRUE(seg.imports_.empty());
    EXPECT_EQ(seg.mappedGvaMem_.size(), 0U);
    EXPECT_EQ(HybmVaManager::GetInstance().GetAllocCount(), 1U);

    auto outDva = HybmVaManager::GetInstance().TransformVa(remote.gva, HVM_GVA, HVM_DVA); // dva == 0
    EXPECT_EQ(outDva, 0U);
    auto outHva = HybmVaManager::GetInstance().TransformVa(remote.gva, HVM_GVA, HVM_HVA); // hva == 0
    EXPECT_EQ(outHva, 0U);
    EXPECT_FALSE(seg.CheckSdmaReaches(remote.rankId));

    seg.imports_ = {remote};
    ASSERT_EQ(seg.Mmap(), BM_OK);
    ASSERT_EQ(seg.RemoveImported({remote.rankId}), BM_OK);
    EXPECT_EQ(HybmVaManager::GetInstance().TransformVa(remote.gva, HVM_GVA, HVM_DVA), HVM_INVALID_VA);
}

TEST_F(HybmVmmBasedSegmentTest, RemoveImported_CleansUpRdmaGva)
{
    MemSegmentOptions opt{};
    opt.segType = HYBM_MST_HBM;
    opt.maxSize = GB;
    opt.rankCnt = 3U;
    opt.shared = false;
    opt.dataOpType = HYBM_DOP_TYPE_DEVICE_RDMA;
    HybmVmmBasedSegment seg(opt, 0);

    HostSdmaExportInfo first{};
    first.magic = VMM_BASE_HBM_SLICE_EXPORT_INFO_MAGIC;
    first.rankId = 1U;
    first.gva = opt.maxSize * opt.rankCnt;
    first.size = HYBM_LARGE_PAGE_SIZE;
    auto sameGva = first;
    sameGva.rankId = 2U;

    seg.imports_ = {first, sameGva};
    ASSERT_EQ(seg.Mmap(), BM_OK);
    seg.imports_ = {first};
    ASSERT_EQ(seg.Mmap(), BM_OK);

    auto &vaManager = HybmVaManager::GetInstance();
    ASSERT_EQ(seg.RemoveImported({first.rankId}), BM_OK);
    ASSERT_EQ(seg.RemoveImported({first.rankId}), BM_OK);
    EXPECT_EQ(vaManager.TransformVa(first.gva, HVM_GVA, HVM_DVA), 0U);
    ASSERT_EQ(seg.RemoveImported({sameGva.rankId}), BM_OK);
    EXPECT_EQ(vaManager.TransformVa(first.gva, HVM_GVA, HVM_DVA), HVM_INVALID_VA);

    seg.imports_ = {first};
    ASSERT_EQ(seg.Mmap(), BM_OK);
    ASSERT_EQ(seg.Unmap(), BM_OK);
    EXPECT_EQ(vaManager.TransformVa(first.gva, HVM_GVA, HVM_DVA), HVM_INVALID_VA);
}

TEST_F(HybmVmmBasedSegmentTest, RemoveImportedAndUnmap_ReleaseReservedLva)
{
    MemSegmentOptions opt{};
    opt.segType = HYBM_MST_DRAM;
    opt.maxSize = HYBM_LARGE_PAGE_SIZE;
    opt.rankCnt = 2UL;
    opt.rankId = 0;
    opt.shared = true;
    opt.enable56BitsGva = true;

    HybmVmmBasedSegment seg(opt, 0);

    HostSdmaExportInfo remote{};
    remote.gva = opt.maxSize;
    remote.deviceVa = opt.maxSize;
    remote.rankId = 1;
    remote.size = HYBM_LARGE_PAGE_SIZE;
    remote.segmentType = SEGMENT_TYPE_VMM;
    remote.magic = DRAM_SLICE_EXPORT_INFO_MAGIC;
    seg.imports_ = {remote};

    MOCKER_CPP(&MemSegment::CanSdmaReaches, bool (*)(MemSegment *, uint32_t, uint32_t, uint32_t))
        .stubs()
        .will(returnValue(true));
    MOCKER_CPP(&DlHalApi::HalMemAddressReserve, int (*)(void **, size_t, size_t, void *, uint64_t))
        .stubs()
        .will(invoke(HalMemAddressReserveOk));
    MOCKER_CPP(&DlHalApi::HalMemAddressFree, int (*)(void *)).stubs().will(invoke(HalMemAddressFreeOk));
    MOCKER_CPP(&DlHalApi::HalMemImport, int (*)(drv_mem_handle_type, MemShareHandle *, uint32_t, drv_mem_handle_t **))
        .stubs()
        .will(invoke(HalMemImportOk));
    MOCKER_CPP(&DlHalApi::HalMemMap, int (*)(void *, size_t, size_t, drv_mem_handle_t *, uint64_t))
        .stubs()
        .will(invoke(HalMemMapOk));
    MOCKER_CPP(&DlHalApi::HalMemUnmap, int (*)(void *)).stubs().will(invoke(HalMemUnmapOk));
    DlHalApi::pHalMemRelease = HalMemReleaseOk;

    ASSERT_EQ(seg.Mmap(), BM_OK);
    ASSERT_EQ(seg.reservedLva_.size(), 1U);

    ASSERT_EQ(seg.RemoveImported({remote.rankId}), BM_OK);
    EXPECT_TRUE(WaitHalMemCalls(1, 1)) << "async unmap/release not finished";
    EXPECT_TRUE(seg.reservedLva_.empty());
    EXPECT_EQ(gHalMemAddressFreeCalls, 1);

    seg.imports_ = {remote};
    ASSERT_EQ(seg.Mmap(), BM_OK);
    ASSERT_EQ(seg.reservedLva_.size(), 1U);
    ASSERT_EQ(seg.Unmap(), BM_OK);
    EXPECT_TRUE(seg.reservedLva_.empty());
    EXPECT_EQ(gHalMemAddressFreeCalls, 2);
}

// ReserveLva 非56bit返回im.deviceVa
TEST_F(HybmVmmBasedSegmentTest, ReserveLva_Non56Bit_ReturnsDeviceVa)
{
    MemSegmentOptions opts;
    opts.enable56BitsGva = false;
    HybmVmmBasedSegment seg(opts, 0);
    HostSdmaExportInfo im;
    im.magic = VMM_BASE_HBM_SLICE_EXPORT_INFO_MAGIC;
    im.deviceVa = 0x1000;
    im.size = 4096; // 4096
    uint64_t lva = seg.ReserveLva(im);
    EXPECT_EQ(lva, 0x1000U);
}

// ValidateOptions HBM通过
TEST_F(HybmVmmBasedSegmentTest, ValidateOptions_Hbm_Passes)
{
    MemSegmentOptions opts;
    opts.segType = HYBM_MST_HBM;
    opts.maxSize = GB;
    opts.rankCnt = 2; // 2
    opts.size = 0;
    HybmVmmBasedSegment seg(opts, 0);
    EXPECT_EQ(seg.ValidateOptions(), BM_OK);
}

TEST_F(HybmVmmBasedSegmentTest, Destroy_NoCrash)
{
    MemSegmentOptions opts;
    opts.segType = HYBM_MST_HBM;
    HybmVmmBasedSegment seg(opts, 0);
}

TEST_F(HybmVmmBasedSegmentTest, ValidateOptions_ErrorBranches)
{
    MemSegmentOptions opts;
    opts.segType = HYBM_MST_DRAM;
    opts.maxSize = GB;
    opts.rankCnt = 2; // 2
    // DRAM 段 size 需 GB 对齐 → 非法
    opts.size = GB / 2; // 2
    HybmVmmBasedSegment seg1(opts, 0);
    EXPECT_EQ(seg1.ValidateOptions(), BM_INVALID_PARAM);

    // maxSize 非 GB 对齐 → 非法
    opts.size = 0;
    opts.maxSize = HYBM_LARGE_PAGE_SIZE;
    HybmVmmBasedSegment seg2(opts, 0);
    EXPECT_EQ(seg2.ValidateOptions(), BM_INVALID_PARAM);

    // rankCnt * maxSize 溢出 → 非法
    opts.maxSize = GB;
    opts.rankCnt = UINT32_MAX;
    HybmVmmBasedSegment seg3(opts, 0);
    EXPECT_EQ(seg3.ValidateOptions(), BM_INVALID_PARAM);

    // 内存池 > 128T 且未启用 56 位 GVA → 非法
    opts.maxSize = 64ULL * GB;
    opts.rankCnt = 4096; // 4096
    opts.enable56BitsGva = false;
    HybmVmmBasedSegment seg4(opts, 0);
    EXPECT_EQ(seg4.ValidateOptions(), BM_INVALID_PARAM);
}

TEST_F(HybmVmmBasedSegmentTest, ReleaseSliceMemory_ErrorPaths)
{
    MemSegmentOptions opts;
    opts.segType = HYBM_MST_HBM;
    opts.maxSize = GB;
    opts.rankCnt = 1;
    HybmVmmBasedSegment seg(opts, 0);

    EXPECT_EQ(seg.ReleaseSliceMemory(nullptr), BM_INVALID_PARAM);

    // slices_ 同 index 不同对象 → magic 不匹配
    auto realSlice = std::make_shared<MemSlice>(5, HYBM_MEM_TYPE_DEVICE, MEM_PT_TYPE_GVM, 0x1000, 0x2000, 4096);
    seg.slices_.emplace(realSlice->index_, MemSliceStatus(realSlice, nullptr));
    auto fakeSlice = std::make_shared<MemSlice>(5, HYBM_MEM_TYPE_DEVICE, MEM_PT_TYPE_GVM, 0x1000, 0x2000, 4096);
    EXPECT_EQ(seg.ReleaseSliceMemory(fakeSlice), BM_INVALID_PARAM);

    // 不在任何容器 → not exist
    auto unknown = std::make_shared<MemSlice>(99, HYBM_MEM_TYPE_DEVICE, MEM_PT_TYPE_GVM, 0x3000, 0x4000, 4096);
    EXPECT_EQ(seg.ReleaseSliceMemory(unknown), BM_INVALID_PARAM);

    // registerSlices_ 同 index 不同对象 → magic 不匹配
    auto regSlice = std::make_shared<MemSlice>(7, HYBM_MEM_TYPE_HOST, MEM_PT_TYPE_GVM, 0x5000, 0x6000, 4096);
    seg.registerSlices_.emplace(regSlice->index_, std::make_pair(MemSliceStatus(regSlice, nullptr), 0x7000ULL));
    auto fakeReg = std::make_shared<MemSlice>(7, HYBM_MEM_TYPE_HOST, MEM_PT_TYPE_GVM, 0x5000, 0x6000, 4096);
    EXPECT_EQ(seg.ReleaseSliceMemory(fakeReg), BM_INVALID_PARAM);
}

TEST_F(HybmVmmBasedSegmentTest, ReleaseRegisteredHostMemoryForDeviceUrma)
{
    MemSegmentOptions opts;
    opts.segType = HYBM_MST_DRAM;
    opts.dataOpType = static_cast<hybm_data_op_type>(HYBM_DOP_TYPE_SDMA | HYBM_DOP_TYPE_DEVICE_URMA);
    HybmVmmBasedSegment seg(opts, 0);
    auto slice = std::make_shared<MemSlice>(1, HYBM_MEM_TYPE_HOST, MEM_PT_TYPE_SVM, 0, 0x6000, 4096);
    seg.registerSlices_.emplace(slice->index_, std::make_pair(MemSliceStatus(slice), 0x7000ULL));
    MOCKER(&DlHalApi::HalHostUnregisterEx).expects(once()).will(returnValue(BM_OK));

    EXPECT_EQ(seg.ReleaseSliceMemory(slice), BM_OK);
    EXPECT_TRUE(seg.registerSlices_.empty());
}

TEST_F(HybmVmmBasedSegmentTest, MemoryInRange_ErrorBranches)
{
    MemSegmentOptions opts;
    opts.segType = HYBM_MST_HBM;
    opts.maxSize = GB;
    opts.rankCnt = 1;
    HybmVmmBasedSegment seg(opts, 0);
    seg.globalVirtualAddress_ = reinterpret_cast<uint8_t *>(0x20000000);
    seg.totalVirtualSize_ = GB;

    EXPECT_FALSE(seg.MemoryInRange(reinterpret_cast<void *>(0x10000000), 4096)); // 4096
    EXPECT_FALSE(seg.MemoryInRange(reinterpret_cast<void *>(0x20000000), static_cast<uint64_t>(GB) + 1));
    EXPECT_TRUE(seg.MemoryInRange(reinterpret_cast<void *>(0x20000000), 4096)); // 4096
}

/* 310P 工厂分派: 统一路由到共用类(差异由类内 Is310PPath 分支处理, 专用段已删除) */
TEST_F(HybmVmmBasedSegmentTest, CreateDispatchesToVmmBasedFor310P)
{
    MOCKER_CPP(&ock::mf::MemSegment::InitDeviceInfo, int32_t(*)(int32_t)).stubs().will(returnValue(BM_OK));
    MemSegment::socType_ = AscendSocType::ASCEND_310P;
    MemSegmentOptions opt{};
    opt.segType = HYBM_MST_HBM;
    opt.rankId = 0;
    opt.rankCnt = 2;
    opt.maxSize = HYBM_LARGE_PAGE_SIZE;
    opt.size = HYBM_LARGE_PAGE_SIZE;
    auto seg = MemSegment::Create(opt, 0);
    GlobalMockObject::verify();
    ASSERT_NE(seg, nullptr);
    ASSERT_NE(std::dynamic_pointer_cast<HybmVmmBasedSegment>(seg), nullptr);
}

namespace {
void MockRemoteWindowReservation()
{
    MockSocType(AscendSocType::ASCEND_310P);
    MOCKER_CPP(&DlHalApi::HalMemAddressReserve, int (*)(void **, size_t, size_t, void *, uint64_t))
        .stubs()
        .will(invoke(ReserveAddressForTest));
    MOCKER_CPP(&DlHalApi::HalMemAddressFree, int (*)(void *)).stubs().will(invoke(ReleaseAddressForTest));
}
MemSegmentOptions SmallHbmPool(uint32_t ranks)
{
    MemSegmentOptions options{};
    options.segType = HYBM_MST_HBM;
    options.rankCnt = ranks;
    options.maxSize = HYBM_LARGE_PAGE_SIZE;
    options.size = HYBM_LARGE_PAGE_SIZE;
    return options;
}
} // namespace

TEST_F(HybmVmmBasedSegmentTest, ReserveUsesHalRemoteWindowAndGiBAlignmentOn310P)
{
    MockRemoteWindowReservation();
    for (uint32_t ranks : {1U, 2U}) {
        HybmVmmBasedSegment segment(SmallHbmPool(ranks), 0);
        void *address = nullptr;
        ASSERT_EQ(segment.ReserveMemorySpace(&address), BM_OK);
        EXPECT_EQ(address, reinterpret_cast<void *>(HYBM_GVM_START_ADDR));
        EXPECT_EQ(reserveExpected, address);
        EXPECT_EQ(reservedWindowFlags, MEM_RSV_TYPE_REMOTE_MAP);
        EXPECT_EQ(reservedWindowSize, GB);
        EXPECT_EQ(segment.UnReserveMemorySpace(), BM_OK);
        EXPECT_EQ(releasedAddress, address);
        EXPECT_EQ(HybmVaManager::GetInstance().GetReservedCount(), 0U);
    }
}

TEST_F(HybmVmmBasedSegmentTest, RemoteWindowFailureClearsManagerWithoutFreeingUnownedAddress)
{
    MockRemoteWindowReservation();
    reserveReturnCode = BM_MALLOC_FAILED;
    HybmVmmBasedSegment segment(SmallHbmPool(2), 0);
    void *address = nullptr;
    EXPECT_EQ(segment.ReserveMemorySpace(&address), BM_MALLOC_FAILED);
    EXPECT_EQ(address, nullptr);
    EXPECT_EQ(releasedAddress, nullptr);
    EXPECT_EQ(HybmVaManager::GetInstance().GetReservedCount(), 0U);
}

TEST_F(HybmVmmBasedSegmentTest, RemoteWindowMismatchReleasesReturnedAddressAndClearsManager)
{
    MockRemoteWindowReservation();
    reserveResult = reinterpret_cast<void *>(HYBM_GVM_START_ADDR + GB);
    HybmVmmBasedSegment segment(SmallHbmPool(2), 0);
    void *address = nullptr;
    EXPECT_EQ(segment.ReserveMemorySpace(&address), BM_MALLOC_FAILED);
    EXPECT_EQ(address, nullptr);
    EXPECT_EQ(releasedAddress, reserveResult);
    EXPECT_EQ(HybmVaManager::GetInstance().GetReservedCount(), 0U);
}

TEST_F(HybmVmmBasedSegmentTest, RemotePoolsUseDistinctWindowsAndReuseReleasedWindow)
{
    MockRemoteWindowReservation();
    HybmVmmBasedSegment first(SmallHbmPool(2), 0), second(SmallHbmPool(2), 1), reused(SmallHbmPool(2), 2);
    void *a = nullptr, *b = nullptr, *c = nullptr;
    ASSERT_EQ(first.ReserveMemorySpace(&a), BM_OK);
    ASSERT_EQ(second.ReserveMemorySpace(&b), BM_OK);
    EXPECT_EQ(reinterpret_cast<uint64_t>(b), reinterpret_cast<uint64_t>(a) + GB);
    EXPECT_EQ(first.UnReserveMemorySpace(), BM_OK);
    ASSERT_EQ(reused.ReserveMemorySpace(&c), BM_OK);
    EXPECT_EQ(c, a);
    EXPECT_EQ(second.UnReserveMemorySpace(), BM_OK);
    EXPECT_EQ(reused.UnReserveMemorySpace(), BM_OK);
    EXPECT_EQ(HybmVaManager::GetInstance().GetReservedCount(), 0U);
}

TEST_F(HybmVmmBasedSegmentTest, Malloc310PUsesDriverP2pDdr)
{
    MockSocType(ASCEND_310P);
    MOCKER_CPP(&DlHalApi::HalMemCreate, int (*)(drv_mem_handle_t **, size_t, const drv_mem_prop *, uint64_t))
        .stubs()
        .will(invoke(CreatePhysicalFor310P));
    HybmVmmBasedSegment segment(MemSegmentOptions{}, 0);
    drv_mem_handle_t *handle = nullptr;
    bool sameCardOnly = true;
    EXPECT_EQ(segment.MallocFromDevice(HYBM_LARGE_PAGE_SIZE, 7, &handle, &sameCardOnly), BM_OK);
    EXPECT_EQ(sameCardOnly, false);
    EXPECT_EQ(createCallCount, 1U);
    EXPECT_EQ(createdMemTypes[0], MEM_P2P_DDR_TYPE);
    EXPECT_EQ(handle, reinterpret_cast<drv_mem_handle_t *>(0x1234));
}

TEST_F(HybmVmmBasedSegmentTest, Malloc310PFallsBackOnDriverOutOfMemory)
{
    MockSocType(ASCEND_310P);
    MOCKER_CPP(&DlHalApi::HalMemCreate, int (*)(drv_mem_handle_t **, size_t, const drv_mem_prop *, uint64_t))
        .stubs()
        .will(invoke(CreatePhysicalFor310P));
    firstCreateResult = HAL_OUT_OF_MEMORY_ERROR;
    HybmVmmBasedSegment segment(MemSegmentOptions{}, 0);
    drv_mem_handle_t *handle = nullptr;
    bool sameCardOnly = true;
    EXPECT_EQ(segment.MallocFromDevice(HYBM_LARGE_PAGE_SIZE, 7, &handle, &sameCardOnly), BM_OK);
    EXPECT_EQ(sameCardOnly, true);
    EXPECT_EQ(createCallCount, 2U);
    EXPECT_EQ(createdMemTypes[0], MEM_P2P_DDR_TYPE);
    EXPECT_EQ(createdMemTypes[1], MEM_DDR_TYPE);
}

TEST_F(HybmVmmBasedSegmentTest, Malloc310PDoesNotRetryOtherDriverErrors)
{
    MockSocType(ASCEND_310P);
    MOCKER_CPP(&DlHalApi::HalMemCreate, int (*)(drv_mem_handle_t **, size_t, const drv_mem_prop *, uint64_t))
        .stubs()
        .will(invoke(CreatePhysicalFor310P));
    firstCreateResult = BM_INVALID_PARAM;
    HybmVmmBasedSegment segment(MemSegmentOptions{}, 0);
    drv_mem_handle_t *handle = nullptr;
    EXPECT_EQ(segment.MallocFromDevice(HYBM_LARGE_PAGE_SIZE, 7, &handle), BM_INVALID_PARAM);
    EXPECT_EQ(createCallCount, 1U);
    EXPECT_EQ(handle, nullptr);
}

TEST_F(HybmVmmBasedSegmentTest, Malloc310PPropagatesFallbackFailure)
{
    MockSocType(ASCEND_310P);
    MOCKER_CPP(&DlHalApi::HalMemCreate, int (*)(drv_mem_handle_t **, size_t, const drv_mem_prop *, uint64_t))
        .stubs()
        .will(invoke(CreatePhysicalFor310P));
    firstCreateResult = HAL_OUT_OF_MEMORY_ERROR;
    secondCreateResult = BM_ERROR;
    HybmVmmBasedSegment segment(MemSegmentOptions{}, 0);
    drv_mem_handle_t *handle = nullptr;
    bool sameCardOnly = true;
    EXPECT_EQ(segment.MallocFromDevice(HYBM_LARGE_PAGE_SIZE, 7, &handle, &sameCardOnly), BM_ERROR);
    EXPECT_EQ(sameCardOnly, false);
    EXPECT_EQ(createCallCount, 2U);
    EXPECT_EQ(createdMemTypes[1], MEM_DDR_TYPE);
    EXPECT_EQ(handle, nullptr);
}

TEST_F(HybmVmmBasedSegmentTest, MallocNon310PKeepsHbmAndDoesNotUseDdrFallback)
{
    MockSocType(ASCEND_910C);
    MOCKER_CPP(&DlHalApi::HalMemCreate, int (*)(drv_mem_handle_t **, size_t, const drv_mem_prop *, uint64_t))
        .stubs()
        .will(invoke(CreatePhysicalFor310P));
    firstCreateResult = HAL_OUT_OF_MEMORY_ERROR;
    HybmVmmBasedSegment segment(MemSegmentOptions{}, 0);
    drv_mem_handle_t *handle = nullptr;
    EXPECT_EQ(segment.MallocFromDevice(HYBM_LARGE_PAGE_SIZE, 7, &handle), HAL_OUT_OF_MEMORY_ERROR);
    EXPECT_EQ(createCallCount, 1U);
    EXPECT_EQ(createdMemTypes[0], MEM_HBM_TYPE);
    EXPECT_EQ(handle, nullptr);
}

TEST_F(HybmVmmBasedSegmentTest, ReleaseP2P310PConvertsPhysicalToUserDevice)
{
    Mock310PRelease();
    HybmVmmBasedSegment segment(MemSegmentOptions{}, 0);
    segment.p2pLeases_.insert(6);
    segment.ReleaseP2PLeases();
    EXPECT_EQ(disablePeerCalls, 1);
    EXPECT_TRUE(segment.p2pLeases_.empty());
}

TEST_F(HybmVmmBasedSegmentTest, ReleaseP2P310PRetainsLeaseWhenConversionFails)
{
    Mock310PRelease();
    convertPeerResult = BM_ERROR;
    HybmVmmBasedSegment segment(MemSegmentOptions{}, 0);
    segment.p2pLeases_.insert(6);
    segment.ReleaseP2PLeases();
    EXPECT_EQ(disablePeerCalls, 0);
    EXPECT_EQ(segment.p2pLeases_.count(6), 1U);
    convertPeerResult = BM_OK;
    segment.ReleaseP2PLeases();
    EXPECT_EQ(disablePeerCalls, 1);
    EXPECT_TRUE(segment.p2pLeases_.empty());
}

TEST_F(HybmVmmBasedSegmentTest, ReleaseP2P310PRejectsNegativeConvertedDevice)
{
    Mock310PRelease();
    peerUserIdForRelease = -1;
    HybmVmmBasedSegment segment(MemSegmentOptions{}, 0);
    segment.p2pLeases_.insert(6);
    segment.ReleaseP2PLeases();
    EXPECT_EQ(disablePeerCalls, 0);
    EXPECT_EQ(segment.p2pLeases_.count(6), 1U);
}

TEST_F(HybmVmmBasedSegmentTest, ReleaseP2P310PRetainsFailedLeaseForRetry)
{
    Mock310PRelease();
    disablePeerResult = BM_ERROR;
    HybmVmmBasedSegment segment(MemSegmentOptions{}, 0);
    segment.p2pLeases_.insert(6);
    segment.ReleaseP2PLeases();
    EXPECT_EQ(disablePeerCalls, 1);
    EXPECT_EQ(segment.p2pLeases_.count(6), 1U);
    disablePeerResult = BM_OK;
    segment.ReleaseP2PLeases();
    EXPECT_EQ(disablePeerCalls, 2);
    EXPECT_TRUE(segment.p2pLeases_.empty());
}

TEST_F(HybmVmmBasedSegmentTest, ReleaseP2PNon310PUsesOriginalDeviceNumbers)
{
    MockSocType(ASCEND_910C);
    MOCKER_CPP(&AscendApiImpl::DisableP2P, ock::mf::Result(*)(AscendApiImpl *, uint32_t, uint32_t))
        .expects(once())
        .with(any(), eq(2U), eq(6U))
        .will(returnValue(BM_OK));
    const int originalDeviceId = MemSegment::deviceId_;
    MemSegment::deviceId_ = 2;
    HybmVmmBasedSegment segment(MemSegmentOptions{}, 2);
    segment.p2pLeases_.insert(6);
    segment.ReleaseP2PLeases();
    EXPECT_TRUE(segment.p2pLeases_.empty());
    MemSegment::deviceId_ = originalDeviceId;
}

TEST_F(HybmVmmBasedSegmentTest, ReleaseP2PSharedPeerWaitsForLastRemovedRank)
{
    Mock310PRelease();
    HybmVmmBasedSegment segment(MemSegmentOptions{}, 0);
    HostSdmaExportInfo first{};
    first.rankId = 1;
    first.devicePhyId = 6;
    HostSdmaExportInfo second = first;
    second.rankId = 2;
    segment.imports_ = {first, second};
    segment.p2pLeases_.insert(6);
    segment.ReleaseP2PLeases({1});
    EXPECT_EQ(disablePeerCalls, 0);
    EXPECT_EQ(segment.p2pLeases_.count(6), 1U);
    segment.ReleaseP2PLeases({1, 2});
    EXPECT_EQ(disablePeerCalls, 1);
    EXPECT_TRUE(segment.p2pLeases_.empty());
}

TEST_F(HybmVmmBasedSegmentTest, Non310PFailedReleaseKeepsOriginalRecordRemoval)
{
    MockSocType(ASCEND_910C);
    MOCKER_CPP(&AscendApiImpl::DisableP2P, ock::mf::Result(*)(AscendApiImpl *, uint32_t, uint32_t))
        .expects(once())
        .will(returnValue(BM_ERROR));
    HybmVmmBasedSegment segment(MemSegmentOptions{}, 0);
    segment.p2pLeases_.insert(6);
    segment.ReleaseP2PLeases();
    EXPECT_TRUE(segment.p2pLeases_.empty());
}

TEST_F(HybmVmmBasedSegmentTest, Malloc310PFourRanksDoesNotFallbackOnOutOfMemory)
{
    MockSocType(ASCEND_310P);
    MOCKER_CPP(&DlHalApi::HalMemCreate, int (*)(drv_mem_handle_t **, size_t, const drv_mem_prop *, uint64_t))
        .stubs()
        .will(invoke(CreatePhysicalFor310P));
    firstCreateResult = HAL_OUT_OF_MEMORY_ERROR;
    MemSegmentOptions options{};
    options.rankCnt = 4;
    HybmVmmBasedSegment segment(options, 0);
    drv_mem_handle_t *handle = nullptr;
    EXPECT_EQ(segment.MallocFromDevice(HYBM_LARGE_PAGE_SIZE, 7, &handle), HAL_OUT_OF_MEMORY_ERROR);
    EXPECT_EQ(createCallCount, 1U);
    EXPECT_EQ(createdMemTypes[0], MEM_P2P_DDR_TYPE);
}

TEST_F(HybmVmmBasedSegmentTest, Malloc310POneAndTwoRanksAllowDdrFallback)
{
    MockSocType(ASCEND_310P);
    MOCKER_CPP(&DlHalApi::HalMemCreate, int (*)(drv_mem_handle_t **, size_t, const drv_mem_prop *, uint64_t))
        .stubs()
        .will(invoke(CreatePhysicalFor310P));
    for (uint32_t count : {1U, 2U}) {
        createCallCount = 0;
        firstCreateResult = HAL_OUT_OF_MEMORY_ERROR;
        MemSegmentOptions options{};
        options.rankCnt = count;
        HybmVmmBasedSegment segment(options, 0);
        drv_mem_handle_t *handle = nullptr;
        EXPECT_EQ(segment.MallocFromDevice(HYBM_LARGE_PAGE_SIZE, 7, &handle), BM_OK);
        EXPECT_EQ(createCallCount, 2U);
        EXPECT_EQ(createdMemTypes[0], MEM_P2P_DDR_TYPE);
        EXPECT_EQ(createdMemTypes[1], MEM_DDR_TYPE);
    }
}

TEST_F(HybmVmmBasedSegmentTest, Mmap310PQueryAddrMarksOnlyCrossCardImports)
{
    const auto savedSoc = MemSegment::socType_;
    const auto savedPhyId = MemSegment::devicePhyId_;
    auto restoreStatics = make_scope_guard(0, [=](int) {
        MemSegment::socType_ = savedSoc;
        MemSegment::devicePhyId_ = savedPhyId;
    });
    MemSegment::socType_ = ASCEND_310P;
    MemSegment::devicePhyId_ = 4;

    auto options = SmallHbmPool(4);
    options.shared = true;
    HybmVmmBasedSegment segment(options, 0);
    MOCKER_CPP(&DlHalApi::HalMemAddressReserve, int (*)(void **, size_t, size_t, void *, uint64_t))
        .stubs()
        .will(invoke(ReserveAddressForTest));
    MOCKER_CPP(&DlHalApi::HalMemAddressFree, int (*)(void *)).stubs().will(invoke(ReleaseAddressForTest));
    void *address = nullptr;
    ASSERT_EQ(segment.ReserveMemorySpace(&address), BM_OK);

    auto makeImport = [&](uint32_t rankId, uint32_t devicePhyId) {
        HostSdmaExportInfo info{};
        info.magic = VMM_BASE_HBM_SLICE_EXPORT_INFO_MAGIC;
        info.gva = reinterpret_cast<uint64_t>(address) + rankId * options.maxSize;
        info.deviceVa = info.gva;
        info.rankId = rankId;
        info.devicePhyId = devicePhyId;
        info.size = options.maxSize;
        info.serverId = MemSegment::serverId_;
        info.superPodId = MemSegment::superPodId_;
        return info;
    };
    const auto sameCard = makeImport(1, 5);
    const auto crossCard = makeImport(2, 6);
    segment.imports_ = {sameCard, crossCard};

    MOCKER_CPP(&AscendApiImpl::SetDevice, ock::mf::Result(*)(AscendApiImpl *, int32_t, bool))
        .stubs()
        .will(returnValue(BM_OK));
    MOCKER_CPP(&AscendApiImpl::GetLogicDevIdByUserDevId, ock::mf::Result(*)(AscendApiImpl *, int32_t, int32_t *))
        .stubs()
        .will(invoke(+[](AscendApiImpl *, int32_t, int32_t *logicId) {
            *logicId = 7;
            return BM_OK;
        }));
    MOCKER_CPP(&DlHalApi::HalMemImportFromShareableHandle,
               int (*)(uint64_t, uint32_t, drv_mem_handle_t **))
        .stubs()
        .will(invoke(HalMemImportShareableOk));
    MOCKER_CPP(&DlHalApi::HalMemMap, int (*)(void *, size_t, size_t, drv_mem_handle_t *, uint64_t))
        .stubs()
        .will(invoke(HalMemMapOk));
    MOCKER_CPP(&DlHalApi::HalMemSetAccess, int (*)(void *, size_t, drv_mem_access_desc *, size_t))
        .stubs()
        .will(returnValue(BM_OK));
    MOCKER_CPP(&DlHalApi::HalMemUnmap, int (*)(void *)).stubs().will(invoke(HalMemUnmapOk));
    MOCKER_CPP(&DlHalApi::HalMemRelease, int (*)(drv_mem_handle_t *)).stubs().will(invoke(HalMemReleaseOk));

    ASSERT_EQ(segment.Mmap(), BM_OK);
    auto &vaManager = HybmVaManager::GetInstance();
    const auto sameCardQuery = vaManager.QueryAddr(sameCard.gva);
    EXPECT_TRUE(sameCardQuery.inAllocGva);
    EXPECT_TRUE(sameCardQuery.imported);
    EXPECT_FALSE(sameCardQuery.crossCard);
    const auto crossCardQuery = vaManager.QueryAddr(crossCard.gva);
    EXPECT_TRUE(crossCardQuery.inAllocGva);
    EXPECT_TRUE(crossCardQuery.imported);
    EXPECT_TRUE(crossCardQuery.crossCard);

    EXPECT_EQ(segment.Unmap(), BM_OK);
    EXPECT_EQ(segment.UnReserveMemorySpace(), BM_OK);
}
