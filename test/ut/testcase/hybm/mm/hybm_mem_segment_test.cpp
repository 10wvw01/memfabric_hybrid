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

#define private   public
#define protected public
#include "hybm_asymmetric_mem_segment.h"
#include "hybm_conn_based_segment.h"
#include "hybm_mem_segment.h"
#include "hybm_vmm_based_segment.h"
#include "vendor/vendor_api.h"
#undef private
#undef protected

#include "hybm_va_manager.h"
#include "hybm_ex_info_transfer.h"
#include "hybm_gva_version.h"
#include "hybm_host_shm_segment.h"

#define MOCKER_CPP(api, TT) MOCKCPP_NS::mockAPI(#api, reinterpret_cast<TT>(api))

namespace {
static ock::mf::AscendApiImpl &AscendRtApi()
{
    return *static_cast<ock::mf::AscendApiImpl *>(ock::mf::VendorApi::Api());
}
} // namespace

namespace {
constexpr int TEST_ENTITY_ID = 100; // G.CNS.02: 段构造的 entityId 参数具名化
struct MemSegmentAclFnGuard {
    ock::mf::aclrtSetDeviceFunc oldSetDevice{AscendRtApi().pAclrtSetDevice_};
    ock::mf::rtGetLogicDevIdByUserDevIdFunc oldGetLogicDevId{AscendRtApi().pRtGetLogicDevIdByUserDevId_};
    ock::mf::aclrtGetPhyDevIdByLogicDevIdFunc oldGetPhyDev{AscendRtApi().pAclrtGetPhyDevIdByLogicDevId_};
    ock::mf::rtDeviceGetBareTgidFunc oldGetBareTgid{AscendRtApi().pRtDeviceGetBareTgid_};
    ock::mf::rtGetDeviceInfoFunc oldGetDeviceInfo{AscendRtApi().pRtGetDeviceInfo_};

    ~MemSegmentAclFnGuard()
    {
        AscendRtApi().pAclrtSetDevice_ = oldSetDevice;
        AscendRtApi().pRtGetLogicDevIdByUserDevId_ = oldGetLogicDevId;
        AscendRtApi().pAclrtGetPhyDevIdByLogicDevId_ = oldGetPhyDev;
        AscendRtApi().pRtDeviceGetBareTgid_ = oldGetBareTgid;
        AscendRtApi().pRtGetDeviceInfo_ = oldGetDeviceInfo;
    }
};

int g_rtGetDeviceInfoCallCount = 0;

struct MemSegmentStaticsGuard {
    bool deviceInfoReady{ock::mf::MemSegment::deviceInfoReady_};
    int deviceId{ock::mf::MemSegment::deviceId_};
    int logicDeviceId{ock::mf::MemSegment::logicDeviceId_};
    int devicePhyId{ock::mf::MemSegment::devicePhyId_};
    uint32_t pid{ock::mf::MemSegment::pid_};
    uint32_t sdid{ock::mf::MemSegment::sdid_};
    uint32_t serverId{ock::mf::MemSegment::serverId_};
    uint32_t superPodId{ock::mf::MemSegment::superPodId_};
    std::string sysBoolId{ock::mf::MemSegment::sysBoolId_};
    uint32_t bootIdHead{ock::mf::MemSegment::bootIdHead_};
    ock::mf::AscendSocType socType{ock::mf::MemSegment::socType_};

    ~MemSegmentStaticsGuard()
    {
        ock::mf::MemSegment::deviceInfoReady_ = deviceInfoReady;
        ock::mf::MemSegment::deviceId_ = deviceId;
        ock::mf::MemSegment::logicDeviceId_ = logicDeviceId;
        ock::mf::MemSegment::devicePhyId_ = devicePhyId;
        ock::mf::MemSegment::pid_ = pid;
        ock::mf::MemSegment::sdid_ = sdid;
        ock::mf::MemSegment::serverId_ = serverId;
        ock::mf::MemSegment::superPodId_ = superPodId;
        ock::mf::MemSegment::sysBoolId_ = sysBoolId;
        ock::mf::MemSegment::bootIdHead_ = bootIdHead;
        ock::mf::MemSegment::socType_ = socType;
    }
};
} // namespace

class HybmMemSegmentTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        GlobalMockObject::reset();
        auto ret = hybm_init(0, 0);
        // 前置失败必须跳过用例体：否则用例会带着未初始化的全局态继续执行，
        // 一旦命中无保护的下标/迭代器解引用，就会 SIGSEGV 掉整个测试进程，掩盖后续所有 suite。
        ASSERT_EQ(ret, BM_OK) << "hybm_init failed, check ASCEND_HOME_PATH / driver env, ret=" << ret;
        staticsGuard = std::make_unique<MemSegmentStaticsGuard>();
    }

    void TearDown() override
    {
        staticsGuard.reset();
        GlobalMockObject::verify();
        GlobalMockObject::reset();
        hybm_uninit();
    }

    std::unique_ptr<MemSegmentStaticsGuard> staticsGuard;
};

TEST_F(HybmMemSegmentTest, Create_Rejects_InvalidRank)
{
    ock::mf::MemSegmentOptions opt{};
    opt.rankCnt = 4;
    opt.rankId = 4; // 等于 rankCnt，非法
    opt.segType = ock::mf::HYBM_MST_HBM;
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;

    auto seg = ock::mf::MemSegment::Create(opt, 0);
    EXPECT_EQ(seg, nullptr);
}

TEST_F(HybmMemSegmentTest, Create_Fails_When_InitDeviceInfo_Failed)
{
    ock::mf::MemSegmentOptions opt{};
    opt.rankCnt = 4;
    opt.rankId = 0;
    opt.segType = ock::mf::HYBM_MST_HBM;
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;

    MOCKER(ock::mf::MemSegment::InitDeviceInfo).stubs().will(returnValue(-1));

    auto seg = ock::mf::MemSegment::Create(opt, 0);
    EXPECT_EQ(seg, nullptr);
}

TEST_F(HybmMemSegmentTest, Create_Hbm_NonV4_ReturnsNull)
{
    ock::mf::MemSegmentOptions opt{};
    opt.rankCnt = 2;
    opt.rankId = 0;
    opt.segType = ock::mf::HYBM_MST_HBM;
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;

    MOCKER(ock::mf::HybmGetGvaVersion).stubs().will(returnValue(ock::mf::HYBM_GVA_UNKNOWN));
    ock::mf::MemSegment::socType_ = ock::mf::AscendSocType::ASCEND_910B;
    MOCKER(ock::mf::MemSegment::InitDeviceInfo).stubs().will(returnValue(0));

    auto seg = ock::mf::MemSegment::Create(opt, 0);
    EXPECT_EQ(seg, nullptr);
}

TEST_F(HybmMemSegmentTest, Create_Hbm_V4_910C_NoMte_Uses_VmmBasedSegment)
{
    ock::mf::MemSegmentOptions opt{};
    opt.rankCnt = 2;
    opt.rankId = 0;
    opt.segType = ock::mf::HYBM_MST_HBM;
    opt.dataOpType = HYBM_DOP_TYPE_SDMA;
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;

    MOCKER(ock::mf::HybmGetGvaVersion).stubs().will(returnValue(ock::mf::HYBM_GVA_V4));
    ock::mf::MemSegment::socType_ = ock::mf::AscendSocType::ASCEND_910C;

    MOCKER(ock::mf::MemSegment::InitDeviceInfo).stubs().will(returnValue(0));

    auto seg = ock::mf::MemSegment::Create(opt, 1);
    ASSERT_NE(seg, nullptr);
    auto vmmSeg = std::dynamic_pointer_cast<ock::mf::HybmVmmBasedSegment>(seg);
    EXPECT_NE(vmmSeg, nullptr);
}

TEST_F(HybmMemSegmentTest, Create_Dram_V4_910C_Uses_VmmBasedSegment)
{
    ock::mf::MemSegmentOptions opt{};
    opt.rankCnt = 2;
    opt.rankId = 0;
    opt.segType = ock::mf::HYBM_MST_DRAM;
    opt.dataOpType = HYBM_DOP_TYPE_SDMA;
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;

    MOCKER(ock::mf::HybmGetGvaVersion).stubs().will(returnValue(ock::mf::HYBM_GVA_V4));
    ock::mf::MemSegment::socType_ = ock::mf::AscendSocType::ASCEND_910C;

    MOCKER(ock::mf::MemSegment::InitDeviceInfo).stubs().will(returnValue(0));

    auto seg = ock::mf::MemSegment::Create(opt, 2);
    ASSERT_NE(seg, nullptr);
    auto vmmSeg = std::dynamic_pointer_cast<ock::mf::HybmVmmBasedSegment>(seg);
    EXPECT_NE(vmmSeg, nullptr);
}

TEST_F(HybmMemSegmentTest, Create_Dram_V4_910C_MixedDeviceTransportUsesVmm)
{
    ock::mf::MemSegmentOptions opt{};
    opt.rankCnt = 2;
    opt.rankId = 0;
    opt.segType = ock::mf::HYBM_MST_DRAM;
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;
    MOCKER(ock::mf::HybmGetGvaVersion).stubs().will(returnValue(ock::mf::HYBM_GVA_V4));
    MOCKER(ock::mf::MemSegment::InitDeviceInfo).stubs().will(returnValue(0));
    ock::mf::MemSegment::socType_ = ock::mf::AscendSocType::ASCEND_910C;

    struct TestCase {
        hybm_data_op_type dataOpType;
        bool expectVmm;
    };
    const TestCase testCases[] = {
        {HYBM_DOP_TYPE_DEVICE_RDMA, false},
        {HYBM_DOP_TYPE_DEVICE_URMA, false},
        {static_cast<hybm_data_op_type>(HYBM_DOP_TYPE_SDMA | HYBM_DOP_TYPE_DEVICE_RDMA), true},
        {static_cast<hybm_data_op_type>(HYBM_DOP_TYPE_SDMA | HYBM_DOP_TYPE_DEVICE_URMA), true},
        {static_cast<hybm_data_op_type>(HYBM_DOP_TYPE_SDMA | HYBM_DOP_TYPE_HOST_TCP), false},
    };
    for (const auto &testCase : testCases) {
        opt.dataOpType = testCase.dataOpType;
        auto segment = ock::mf::MemSegment::Create(opt, 2);
        ASSERT_NE(segment, nullptr);
        EXPECT_EQ(std::dynamic_pointer_cast<ock::mf::HybmVmmBasedSegment>(segment) != nullptr, testCase.expectVmm);
        EXPECT_EQ(std::dynamic_pointer_cast<ock::mf::HybmConnBasedSegment>(segment) != nullptr, !testCase.expectVmm);
    }
}

TEST_F(HybmMemSegmentTest, Create_Dram_Default_Uses_ConnBasedSegment)
{
    ock::mf::MemSegmentOptions opt{};
    opt.rankCnt = 2;
    opt.rankId = 0;
    opt.segType = ock::mf::HYBM_MST_DRAM;
    opt.dataOpType = HYBM_DOP_TYPE_SDMA;
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;

    MOCKER(ock::mf::HybmGetGvaVersion).stubs().will(returnValue(ock::mf::HYBM_GVA_V4));
    ock::mf::MemSegment::socType_ = ock::mf::AscendSocType::ASCEND_910B;

    MOCKER(ock::mf::MemSegment::InitDeviceInfo).stubs().will(returnValue(0));

    auto seg = ock::mf::MemSegment::Create(opt, 3);
    ASSERT_NE(seg, nullptr);
    auto connSeg = std::dynamic_pointer_cast<ock::mf::HybmConnBasedSegment>(seg);
    EXPECT_NE(connSeg, nullptr);
}

TEST_F(HybmMemSegmentTest, Create_Asymmetric_Uses_AsymmetricMemSegment)
{
    ock::mf::MemSegmentOptions opt{};
    opt.rankCnt = 1;
    opt.rankId = 0;
    opt.segType = ock::mf::HYBM_MST_ASYMMETRIC;
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;

    MOCKER(ock::mf::HybmGetGvaVersion).stubs().will(returnValue(ock::mf::HYBM_GVA_V4));
    ock::mf::MemSegment::socType_ = ock::mf::AscendSocType::ASCEND_910C;
    MOCKER(ock::mf::MemSegment::InitDeviceInfo).stubs().will(returnValue(0));

    auto seg = ock::mf::MemSegment::Create(opt, 4);
    ASSERT_NE(seg, nullptr);
}

TEST_F(HybmMemSegmentTest, VmmBasedSegment_ValidateOptions)
{
    ock::mf::MemSegmentOptions opt{};
    opt.segType = ock::mf::HYBM_MST_DRAM;
    opt.maxSize = ock::mf::GB;
    opt.rankCnt = 8;

    ock::mf::HybmVmmBasedSegment segOk(opt, 0);
    EXPECT_EQ(segOk.ValidateOptions(), BM_OK);

    opt.maxSize = 0;
    ock::mf::HybmVmmBasedSegment segZero(opt, 0);
    EXPECT_EQ(segZero.ValidateOptions(), BM_INVALID_PARAM);

    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE * UINT32_MAX;
    opt.rankCnt = UINT32_MAX;
    ock::mf::HybmVmmBasedSegment segMax(opt, 0);
    EXPECT_EQ(segMax.ValidateOptions(), BM_INVALID_PARAM);
}

TEST_F(HybmMemSegmentTest, ConnBasedSegment_ValidateOptions)
{
    ock::mf::MemSegmentOptions opt{};
    opt.segType = ock::mf::HYBM_MST_DRAM;
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;
    opt.rankCnt = 2;

    ock::mf::HybmConnBasedSegment segOk(opt, 0);
    EXPECT_EQ(segOk.ValidateOptions(), BM_OK);

    opt.segType = ock::mf::HYBM_MST_HBM;
    ock::mf::HybmConnBasedSegment segBadType(opt, 0);
    EXPECT_EQ(segBadType.ValidateOptions(), BM_INVALID_PARAM);

    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE * UINT32_MAX;
    opt.rankCnt = UINT32_MAX;
    ock::mf::HybmConnBasedSegment segMax(opt, 0);
    EXPECT_EQ(segMax.ValidateOptions(), BM_INVALID_PARAM);
}

/**
 * CanLocalHostReaches_SameServerAndSuperPod
 *  - 本地与远端 serverId / superPodId 完全相同时，始终可达。
 *  - 对 910B 还需额外检查 deviceId 是否在同一“连接组”。
 */
TEST_F(HybmMemSegmentTest, CanLocalHostReaches_SameServerAndSuperPod)
{
    ock::mf::MemSegment::superPodId_ = 0x12;
    ock::mf::MemSegment::serverId_ = 0x34;
    ock::mf::MemSegment::socType_ = ock::mf::AscendSocType::ASCEND_910C; // 非 910B，忽略 device 分组
    ock::mf::MemSegment::deviceId_ = 0;

    EXPECT_TRUE(ock::mf::MemSegment::CanLocalHostReaches(0x12, 0x34, 7));
}

TEST_F(HybmMemSegmentTest, CanLocalHostReaches_DifferentServerOrSuperPod)
{
    ock::mf::MemSegment::superPodId_ = 0x12;
    ock::mf::MemSegment::serverId_ = 0x34;
    ock::mf::MemSegment::socType_ = ock::mf::AscendSocType::ASCEND_910C;
    ock::mf::MemSegment::deviceId_ = 0;

    EXPECT_FALSE(ock::mf::MemSegment::CanLocalHostReaches(0x13, 0x34, 0));
    EXPECT_FALSE(ock::mf::MemSegment::CanLocalHostReaches(0x12, 0x35, 0));
}

TEST_F(HybmMemSegmentTest, CanSdmaReaches_SameServer_DiffSuperPod)
{
    ock::mf::MemSegment::serverId_ = 0x56;
    ock::mf::MemSegment::socType_ = ock::mf::AscendSocType::ASCEND_910C; // 非 910B，不受连接分组限制
    ock::mf::MemSegment::deviceId_ = 0;
    ock::mf::MemSegment::superPodId_ = ock::mf::invalidSuperPodId; // 本端 superPodId 未知

    EXPECT_TRUE(ock::mf::MemSegment::CanSdmaReaches(ock::mf::invalidSuperPodId, 0x56, 1));
}

/**
 * CanLocalHostReaches_910B_ComparesLocalPhysicalDeviceId
 *  - 容器把物理设备 8..15 映射为 user 设备 0..7 时，本端 deviceId_=0、devicePhyId_=8；
 *    对端 export info 携带物理号 9..15，与本端同属一个连接组，0..7 和 16 不属于。
 */
TEST_F(HybmMemSegmentTest, CanLocalHostReaches_910B_ComparesLocalPhysicalDeviceId)
{
    ock::mf::MemSegment::superPodId_ = 0x12;
    ock::mf::MemSegment::serverId_ = 0x34;
    ock::mf::MemSegment::socType_ = ock::mf::AscendSocType::ASCEND_910B;
    ock::mf::MemSegment::deviceId_ = 0;
    ock::mf::MemSegment::devicePhyId_ = 8;

    for (uint32_t peerPhyId = 9; peerPhyId < 16; ++peerPhyId) {
        EXPECT_TRUE(ock::mf::MemSegment::CanLocalHostReaches(0x12, 0x34, peerPhyId)) << "peer phy id " << peerPhyId;
    }
    EXPECT_FALSE(ock::mf::MemSegment::CanLocalHostReaches(0x12, 0x34, 0));
    EXPECT_FALSE(ock::mf::MemSegment::CanLocalHostReaches(0x12, 0x34, 16));
}

/**
 * CanSdmaReaches_910B_ComparesLocalPhysicalDeviceId
 *  - 同 server 的 910B 设备同样按物理号分组，不因 user 设备号与物理号错位而误判不可达。
 */
TEST_F(HybmMemSegmentTest, CanSdmaReaches_910B_ComparesLocalPhysicalDeviceId)
{
    ock::mf::MemSegment::superPodId_ = 0x12;
    ock::mf::MemSegment::serverId_ = 0x34;
    ock::mf::MemSegment::socType_ = ock::mf::AscendSocType::ASCEND_910B;
    ock::mf::MemSegment::deviceId_ = 0;
    ock::mf::MemSegment::devicePhyId_ = 8;

    for (uint32_t peerPhyId = 9; peerPhyId < 16; ++peerPhyId) {
        EXPECT_TRUE(ock::mf::MemSegment::CanSdmaReaches(0x12, 0x34, peerPhyId)) << "peer phy id " << peerPhyId;
    }
    EXPECT_FALSE(ock::mf::MemSegment::CanSdmaReaches(0x12, 0x34, 0));
    EXPECT_FALSE(ock::mf::MemSegment::CanSdmaReaches(0x12, 0x34, 16));
}

TEST_F(HybmMemSegmentTest, ConnBasedSegment_ExportSlice_UsesCache)
{
    ock::mf::MemSegmentOptions opt{};
    opt.segType = ock::mf::HYBM_MST_DRAM;
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;
    opt.rankCnt = 2;
    opt.rankId = 0;

    ock::mf::HybmConnBasedSegment seg(opt, 0);

    auto slice =
        std::make_shared<ock::mf::MemSlice>(1, HYBM_MEM_TYPE_HOST, ock::mf::MEM_PT_TYPE_SVM, 0x1000, 0x1000, 0x2000);
    seg.slices_.emplace(slice->index_, ock::mf::MemSliceStatus(slice));

    auto getSlice = seg.GetMemSlice(&slice, true);
    EXPECT_EQ(getSlice, nullptr);
    getSlice = seg.GetMemSlice(&slice, false);
    EXPECT_EQ(getSlice, nullptr);

    std::string cached = "export-info-cache";
    seg.exportMap_[slice->index_] = cached;

    std::string exInfo;
    auto ret = seg.Export(slice, exInfo);
    EXPECT_EQ(ret, BM_OK);
    EXPECT_EQ(exInfo, cached);
}

// 第一次导出构造 HostExportInfo
TEST_F(HybmMemSegmentTest, ConnBasedSegment_ExportSlice_Not_UsesCache)
{
    ock::mf::MemSegmentOptions opt{};
    opt.segType = ock::mf::HYBM_MST_DRAM;
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;
    opt.rankCnt = 2;
    opt.rankId = 0;

    ock::mf::AllocatedGvaInfo info{};
    info.base.va[ock::mf::HVM_HVA] = 0x1000;
    info.base.size = 0x2000;
    info.base.memType = HYBM_MEM_TYPE_HOST;

    ock::mf::HybmConnBasedSegment seg(opt, 0);
    ock::mf::HybmVaManager::GetInstance().AllocReserveGva(
        {opt.maxSize * opt.rankCnt, opt.maxSize * opt.rankCnt, HYBM_MEM_TYPE_HOST});
    EXPECT_EQ(ock::mf::HybmVaManager::GetInstance().AddVaInfo(info), BM_OK);

    auto slice =
        std::make_shared<ock::mf::MemSlice>(255, HYBM_MEM_TYPE_HOST, ock::mf::MEM_PT_TYPE_SVM, 0x1000, 0x1000, 0x2000);
    seg.slices_.emplace(slice->index_, ock::mf::MemSliceStatus(slice));

    auto getSlice = seg.GetMemSlice(&slice, true);
    EXPECT_EQ(getSlice, nullptr);
    getSlice = seg.GetMemSlice(&slice, false);
    EXPECT_EQ(getSlice, nullptr);

    std::string exInfo;
    auto ret = seg.Export(slice, exInfo);
    EXPECT_EQ(ret, BM_OK);
    ret = seg.Export(exInfo);
    ock::mf::HybmVaManager::GetInstance().RemoveOneVaInfo(0x1000, ock::mf::HVM_HVA);
    EXPECT_EQ(ret, BM_OK);
}

TEST_F(HybmMemSegmentTest, ConnBasedSegment_ExportSlice_InvalidSlice)
{
    ock::mf::MemSegmentOptions opt{};
    opt.segType = ock::mf::HYBM_MST_DRAM;
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;
    opt.rankCnt = 2;
    opt.rankId = 0;

    ock::mf::HybmConnBasedSegment seg(opt, 0);

    auto slice =
        std::make_shared<ock::mf::MemSlice>(2, HYBM_MEM_TYPE_HOST, ock::mf::MEM_PT_TYPE_SVM, 0x2000, 0x2000, 0x1000);
    std::string exInfo;
    auto ret = seg.Export(slice, exInfo);
    EXPECT_EQ(ret, BM_INVALID_PARAM);

    ret = seg.Export(nullptr, exInfo);
    EXPECT_EQ(ret, BM_INVALID_PARAM);
}

TEST_F(HybmMemSegmentTest, ConnBasedSegment_Import_AddsRemoteVaInfo)
{
    ock::mf::MemSegmentOptions opt{};
    opt.segType = ock::mf::HYBM_MST_DRAM;
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;
    opt.rankCnt = 2;
    opt.rankId = 0; // 本地 rank 0

    ock::mf::HybmConnBasedSegment seg(opt, 0);
    ock::mf::HybmVaManager::GetInstance().AllocReserveGva(
        {opt.maxSize * opt.rankCnt, opt.maxSize * opt.rankCnt, HYBM_MEM_TYPE_HOST});

    /* 未走 reserve, 手工建立覆盖 info.gva 的窗口以满足 Mmap 的预留区间校验 */
    seg.globalVirtualAddress_ = nullptr;
    seg.totalVirtualSize_ = opt.maxSize * opt.rankCnt;

    // 构造一个来自 rank1 的 HostExportInfo，并序列化
    ock::mf::HostExportInfo info{};
    info.rankId = 1;
    info.gva = opt.maxSize * info.rankId;
    info.sliceIndex = 1;
    info.size = 0x2000;
    info.pageTblType = ock::mf::MEM_PT_TYPE_SVM;
    info.memSegType = ock::mf::HYBM_MST_DRAM;
    info.exchangeType = ock::mf::HYBM_INFO_EXG_IN_NODE;

    std::string encoded;
    auto serRet = ock::mf::LiteralExInfoTranslater<ock::mf::HostExportInfo>{}.Serialize(info, encoded);
    ASSERT_EQ(serRet, BM_OK);

    std::vector<std::string> allExInfo{encoded};

    void *addresses[1]{};
    std::vector<ock::mf::ImportEntryKind> results(allExInfo.size(), ock::mf::ImportEntryKind::PeerSlice);
    auto ret = seg.Import(allExInfo, addresses, HYBM_IMPORT_RANK_INVALID, results);
    EXPECT_EQ(ret, BM_OK);
    // imports_ 应该包含一条记录；必须先确认非空，否则失败时下标访问会 SEGV 掉整个测试进程
    ASSERT_EQ(seg.imports_.size(), 1U) << "Import ret=" << ret;
    EXPECT_EQ(seg.imports_[0].gva, info.gva);
    ret = seg.Mmap();
    EXPECT_EQ(ret, BM_OK);
    ret = seg.Unmap();
    EXPECT_EQ(ret, BM_OK);
    ret = seg.RemoveImported({1});
    EXPECT_EQ(ret, BM_OK);
}

TEST_F(HybmMemSegmentTest, ConnBasedSegment_MmapAndUnmap_IntegratesWithVaManager)
{
    ock::mf::MemSegmentOptions opt{};
    opt.segType = ock::mf::HYBM_MST_DRAM;
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;
    opt.rankCnt = 2;
    opt.rankId = 0;

    ock::mf::HybmConnBasedSegment seg(opt, 0);

    /* 未走 reserve, 手工建立覆盖 local/remote gva 的窗口以满足 Mmap 的预留区间校验 */
    seg.globalVirtualAddress_ = nullptr;
    seg.totalVirtualSize_ = opt.maxSize * opt.rankCnt;

    ock::mf::HostExportInfo local{};
    local.gva = 0x1000;
    local.rankId = 0;
    local.size = 0x1000;

    ock::mf::HostExportInfo remote{};
    remote.gva = 0x2000;
    remote.rankId = 1;
    remote.size = 0x1000;

    seg.imports_.push_back(local);
    seg.imports_.push_back(remote);

    // Mmap 只处理远端 rank
    auto ret = seg.Mmap();
    EXPECT_EQ(ret, BM_OK);
    EXPECT_TRUE(seg.imports_.empty());
    ASSERT_EQ(seg.mappedGvaMem_.size(), 1U) << "Mmap ret=" << ret;
    EXPECT_EQ(*seg.mappedGvaMem_.begin(), remote.gva);

    ret = seg.Unmap();
    EXPECT_EQ(ret, BM_OK);
    EXPECT_TRUE(seg.mappedGvaMem_.empty());
}

TEST_F(HybmMemSegmentTest, HybmConnBasedSegment_MemoryInRange)
{
    ock::mf::MemSegmentOptions options{};
    options.segType = ock::mf::HYBM_MST_DRAM;
    options.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;
    options.rankCnt = 1;

    auto segment = ock::mf::HybmConnBasedSegment::Create(options, 600);
    if (segment) {
        bool inRange = segment->MemoryInRange(nullptr, 0);
        EXPECT_EQ(inRange, true);

        hybm_mem_type memType = segment->GetMemoryType();
        EXPECT_EQ(memType, HYBM_MEM_TYPE_HOST);
    }
}

TEST_F(HybmMemSegmentTest, ConnBasedSegment_GetExportSliceSize_ReturnsStructSize)
{
    ock::mf::MemSegmentOptions opt{};
    opt.segType = ock::mf::HYBM_MST_DRAM;
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;
    opt.rankCnt = 1;
    opt.rankId = 0;

    ock::mf::HybmConnBasedSegment seg(opt, 0);
    size_t size = 0;
    auto ret = seg.GetExportSliceSize(size);
    EXPECT_EQ(ret, BM_OK);
    EXPECT_EQ(size, sizeof(ock::mf::HostExportInfo));
}

TEST_F(HybmMemSegmentTest, HybmConnBasedSegment_ReserveMemorySpace)
{
    ock::mf::MemSegmentOptions options{};
    options.segType = ock::mf::HYBM_MST_DRAM;
    options.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;
    options.rankCnt = 1;
    options.enable56BitsGva = true;

    ock::mf::HybmConnBasedSegment segment(options, 100);
    auto validateRet = segment.ValidateOptions();
    EXPECT_EQ(validateRet, BM_OK);

    void *address;
    auto reserveRet = segment.ReserveMemorySpace(&address);
    EXPECT_EQ(reserveRet, BM_OK);

    // AllocLocalMemory
    ock::mf::MemSlicePtr slice;
    auto ret = segment.AllocLocalMemory(1, slice);
    EXPECT_EQ(ret, BM_INVALID_PARAM);

    ret = segment.AllocLocalMemory(0, slice);
    EXPECT_EQ(ret, BM_OK);

    ret = segment.AllocLocalMemory(ock::mf::HYBM_LARGE_PAGE_SIZE, slice);
    EXPECT_EQ(ret, BM_OK);

    auto unreserveRet = segment.UnReserveMemorySpace();
    EXPECT_EQ(unreserveRet, BM_OK);
}

TEST_F(HybmMemSegmentTest, HybmConnBasedSegment_CheckSdmaReaches)
{
    ock::mf::MemSegmentOptions options{};
    options.segType = ock::mf::HYBM_MST_DRAM;
    options.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;
    options.rankCnt = 1;
    options.rankId = 0;

    ock::mf::HybmConnBasedSegment segment(options, 100);

    bool sdmaReaches = segment.CheckSdmaReaches(0);
    EXPECT_EQ(sdmaReaches, true);
}

TEST_F(HybmMemSegmentTest, VmmBasedSegment_GetExportSliceSize_ReturnsStructSize)
{
    ock::mf::MemSegmentOptions opt{};
    opt.segType = ock::mf::HYBM_MST_DRAM;
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;
    opt.rankCnt = 1;
    opt.rankId = 0;

    ock::mf::HybmVmmBasedSegment seg(opt, 0);
    size_t size = 0;
    auto ret = seg.GetExportSliceSize(size);
    EXPECT_EQ(ret, BM_OK);
    EXPECT_EQ(size, sizeof(ock::mf::HostSdmaExportInfo));
}

TEST_F(HybmMemSegmentTest, VmmBasedSegment_Import_WhenShareDisabled)
{
    ock::mf::MemSegmentOptions opt{};
    opt.segType = ock::mf::HYBM_MST_DRAM;
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;
    opt.rankCnt = 1;
    opt.rankId = 0;
    opt.shared = false;

    ock::mf::HybmVmmBasedSegment seg(opt, 0);
    std::vector<std::string> allExInfo = {"dummy-info"};
    void *addresses[1]{};
    std::vector<ock::mf::ImportEntryKind> results(allExInfo.size(), ock::mf::ImportEntryKind::PeerSlice);
    auto ret = seg.Import(allExInfo, addresses, HYBM_IMPORT_RANK_INVALID, results);
    EXPECT_EQ(ret, BM_INVALID_PARAM);
    ret = seg.Mmap();
    EXPECT_EQ(ret, BM_OK);
    ret = seg.Unmap();
    EXPECT_EQ(ret, BM_OK);
    ret = seg.RemoveImported({0});
    EXPECT_EQ(ret, BM_OK);
}

TEST_F(HybmMemSegmentTest, HybmVmmBasedSegment_ReserveMemorySpace)
{
    ock::mf::MemSegmentOptions options{};
    options.segType = ock::mf::HYBM_MST_DRAM;
    options.maxSize = ock::mf::GB;
    options.rankCnt = 1;

    ock::mf::HybmVmmBasedSegment segment(options, 100);
    auto validateRet = segment.ValidateOptions();
    EXPECT_EQ(validateRet, BM_OK);

    void *address;
    auto reserveRet = segment.ReserveMemorySpace(&address);
    EXPECT_EQ(reserveRet, BM_OK);

    // AllocLocalMemory
    options.segType = ock::mf::HYBM_MST_HBM;
    ock::mf::MemSlicePtr slice;
    auto ret = segment.AllocLocalMemory(1, slice);
    EXPECT_EQ(ret, BM_INVALID_PARAM);

    ret = segment.AllocLocalMemory(0, slice);
    EXPECT_EQ(ret, BM_OK);

    ret = segment.AllocLocalMemory(ock::mf::HYBM_LARGE_PAGE_SIZE, slice);
    EXPECT_EQ(ret, BM_OK);

    options.segType = ock::mf::HYBM_MST_ASYMMETRIC;
    int eid = 100;
    ock::mf::HybmVmmBasedSegment invalidSegTypeSegment(options, eid);
    ret = invalidSegTypeSegment.AllocLocalMemory(ock::mf::HYBM_LARGE_PAGE_SIZE, slice);
    EXPECT_EQ(ret, BM_NOT_INITIALIZED);

    auto unreserveRet = segment.UnReserveMemorySpace();
    EXPECT_EQ(unreserveRet, BM_OK);
}

TEST_F(HybmMemSegmentTest, HybmVmmBasedSegment_CheckSdmaReaches)
{
    ock::mf::MemSegmentOptions options{};
    options.segType = ock::mf::HYBM_MST_DRAM;
    options.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;
    options.rankCnt = 2;
    options.rankId = 0;

    ock::mf::HybmVmmBasedSegment segment(options, 100);
    EXPECT_TRUE(segment.CheckSdmaReaches(0));
    EXPECT_FALSE(segment.CheckSdmaReaches(1));
}

TEST_F(HybmMemSegmentTest, AsymmetricMemSegment_CheckSdmaReaches)
{
    ock::mf::MemSegmentOptions options{};
    options.segType = ock::mf::HYBM_MST_DRAM;
    options.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;
    options.rankCnt = 1;
    options.rankId = 0;

    ock::mf::AsymmetricMemSegment segment(options, TEST_ENTITY_ID);
    ock::mf::HbmExportDeviceInfo exportInfo;
    exportInfo.superPodId = 0;
    segment.importedDeviceInfo_[0] = exportInfo;
    segment.superPodId_ = 0;
    bool sdmaReaches = segment.CheckSdmaReaches(0);
    EXPECT_EQ(sdmaReaches, true);
}

TEST_F(HybmMemSegmentTest, AsymmetricMemSegment_ReserveMemorySpace)
{
    ock::mf::MemSegmentOptions options{};
    options.segType = ock::mf::HYBM_MST_HBM;
    options.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;
    options.rankCnt = 1;

    ock::mf::AsymmetricMemSegment segment(options, TEST_ENTITY_ID);
    auto validateRet = segment.ValidateOptions();
    EXPECT_EQ(validateRet, BM_OK);

    void *address;
    auto reserveRet = segment.ReserveMemorySpace(&address);
    EXPECT_EQ(reserveRet, BM_INVALID_PARAM);

    // AllocLocalMemory
    options.segType = ock::mf::HYBM_MST_DRAM;
    ock::mf::MemSlicePtr slice;

    auto ret = segment.RegisterMemory(nullptr, 0, slice);
    EXPECT_EQ(ret, BM_INVALID_PARAM);

    uint64_t addr;
    ret = segment.RegisterMemory(&addr, 0, slice);
    EXPECT_EQ(ret, BM_INVALID_PARAM);

    ret = segment.AllocLocalMemory(0, slice);
    EXPECT_EQ(ret, BM_NOT_SUPPORTED);
}

TEST_F(HybmMemSegmentTest, ResetDeviceInfoInChild_ResetsStatics)
{
    ock::mf::MemSegment::deviceInfoReady_ = true;
    ock::mf::MemSegment::deviceId_ = 3;      // 3
    ock::mf::MemSegment::logicDeviceId_ = 4; // 4
    ock::mf::MemSegment::devicePhyId_ = 5;   // 5
    ock::mf::MemSegment::pid_ = 6U;          // 6
    ock::mf::MemSegment::sdid_ = 7U;         // 7
    ock::mf::MemSegment::serverId_ = 8U;     // 8
    ock::mf::MemSegment::superPodId_ = 9U;   // 9
    ock::mf::MemSegment::sysBoolId_ = "test-boot";
    ock::mf::MemSegment::bootIdHead_ = 10U; // 10
    ock::mf::MemSegment::socType_ = ock::mf::AscendSocType::ASCEND_910C;

    ock::mf::MemSegment::ResetDeviceInfoInChild();

    EXPECT_FALSE(ock::mf::MemSegment::deviceInfoReady_);
    EXPECT_EQ(ock::mf::MemSegment::deviceId_, -1);
    EXPECT_EQ(ock::mf::MemSegment::logicDeviceId_, -1);
    EXPECT_EQ(ock::mf::MemSegment::devicePhyId_, -1);
    EXPECT_EQ(ock::mf::MemSegment::pid_, 0U);
    EXPECT_EQ(ock::mf::MemSegment::sdid_, 0U);
    EXPECT_EQ(ock::mf::MemSegment::serverId_, 0U);
    EXPECT_EQ(ock::mf::MemSegment::superPodId_, 0U);
    EXPECT_TRUE(ock::mf::MemSegment::sysBoolId_.empty());
    EXPECT_EQ(ock::mf::MemSegment::bootIdHead_, 0U);
    EXPECT_EQ(ock::mf::MemSegment::socType_, ock::mf::AscendSocType::ASCEND_UNKNOWN);
}

TEST_F(HybmMemSegmentTest, InitDeviceInfo_AlreadyReady_SameAndDifferentDev)
{
    ock::mf::MemSegment::deviceInfoReady_ = true;
    ock::mf::MemSegment::deviceId_ = 5; // 5

    EXPECT_EQ(ock::mf::MemSegment::InitDeviceInfo(5), BM_OK);            // 5
    EXPECT_EQ(ock::mf::MemSegment::InitDeviceInfo(6), BM_INVALID_PARAM); // 6
}

TEST_F(HybmMemSegmentTest, EnableRemotePeerAccess_InvalidAndSelf)
{
    EXPECT_EQ(ock::mf::MemSegment::EnableRemotePeerAccess(-1), BM_INVALID_PARAM);

    ock::mf::MemSegment::devicePhyId_ = 7;                            // 7
    EXPECT_EQ(ock::mf::MemSegment::EnableRemotePeerAccess(7), BM_OK); // 7
}

TEST_F(HybmMemSegmentTest, CanSdmaReaches_InvalidSuperPodBranches)
{
    ock::mf::MemSegment::serverId_ = 0x56;
    ock::mf::MemSegment::superPodId_ = ock::mf::invalidSuperPodId;

    EXPECT_FALSE(ock::mf::MemSegment::CanSdmaReaches(0x99, 0x78, 1));

    ock::mf::MemSegment::superPodId_ = 0xAA;
    EXPECT_TRUE(ock::mf::MemSegment::CanSdmaReaches(0xAA, 0x78, 1));
    EXPECT_FALSE(ock::mf::MemSegment::CanSdmaReaches(0xBB, 0x78, 1));
}

TEST_F(HybmMemSegmentTest, Create_Dram_HostShmFlag_UsesHostShmSegment)
{
    ock::mf::MemSegmentOptions opt{};
    opt.rankCnt = 2; // 2
    opt.rankId = 0;
    opt.segType = ock::mf::HYBM_MST_DRAM;
    opt.dataOpType = HYBM_DOP_TYPE_HOST_SHM;
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;

    MOCKER(ock::mf::HybmGetGvaVersion).stubs().will(returnValue(ock::mf::HYBM_GVA_V4));
    MOCKER(ock::mf::MemSegment::InitDeviceInfo).stubs().will(returnValue(0));
    ock::mf::MemSegment::socType_ = ock::mf::AscendSocType::ASCEND_910B;

    auto seg = ock::mf::MemSegment::Create(opt, 0);
    ASSERT_NE(seg, nullptr);
    auto hostSeg = std::dynamic_pointer_cast<ock::mf::HybmHostShmSegment>(seg);
    EXPECT_NE(hostSeg, nullptr);
}

TEST_F(HybmMemSegmentTest, SelectDramSegmentKind_HostShmAndProxyPriority)
{
    using Kind = ock::mf::MemSegment::DramSegmentKind;
    ock::mf::MemSegmentOptions opt{};
    constexpr auto soc = ock::mf::AscendSocType::ASCEND_910B;

    opt.dataOpType = HYBM_DOP_TYPE_HOST_SHM;
    opt.clusterRole = HYBM_CLUSTER_ROLE_PROXY;
    EXPECT_EQ(ock::mf::MemSegment::SelectDramSegmentKind(opt, soc), Kind::HostShm);

    opt.dataOpType = static_cast<hybm_data_op_type>(HYBM_DOP_TYPE_HOST_SHM | HYBM_DOP_TYPE_DEVICE_RDMA);
    opt.deploymentMode = HYBM_DEPLOYMENT_MODE_STANDALONE;
    EXPECT_EQ(ock::mf::MemSegment::SelectDramSegmentKind(opt, soc), Kind::ConnBased);

    opt.dataOpType = HYBM_DOP_TYPE_DEVICE_URMA;
    opt.deploymentMode = HYBM_DEPLOYMENT_MODE_IN_PROCESS;
    EXPECT_EQ(ock::mf::MemSegment::SelectDramSegmentKind(opt, soc), Kind::ConnBased);
}

TEST_F(HybmMemSegmentTest, SelectDramSegmentKind_VmmCapability)
{
    using Kind = ock::mf::MemSegment::DramSegmentKind;
    ock::mf::MemSegmentOptions opt{};
    opt.dataOpType = static_cast<hybm_data_op_type>(HYBM_DOP_TYPE_SDMA | HYBM_DOP_TYPE_DEVICE_RDMA);
    opt.shmFd = -1;

    MOCKER(ock::mf::HybmGetGvaVersion).stubs().will(returnValue(ock::mf::HYBM_GVA_V4));
    EXPECT_TRUE(ock::mf::MemSegment::IsVmmSupported(opt, ock::mf::AscendSocType::ASCEND_910C));
    EXPECT_EQ(ock::mf::MemSegment::SelectDramSegmentKind(opt, ock::mf::AscendSocType::ASCEND_910C), Kind::Vmm);

    // 910B 不支持 VMM
    EXPECT_FALSE(ock::mf::MemSegment::IsVmmSupported(opt, ock::mf::AscendSocType::ASCEND_910B));
    EXPECT_EQ(ock::mf::MemSegment::SelectDramSegmentKind(opt, ock::mf::AscendSocType::ASCEND_910B), Kind::ConnBased);

    // HOST_RDMA 与 VMM 互斥
    opt.dataOpType = static_cast<hybm_data_op_type>(HYBM_DOP_TYPE_SDMA | HYBM_DOP_TYPE_HOST_RDMA);
    EXPECT_FALSE(ock::mf::MemSegment::IsVmmSupported(opt, ock::mf::AscendSocType::ASCEND_910C));
}

TEST_F(HybmMemSegmentTest, Create_Dram_Proxy_UsesConnBasedSegment)
{
    ock::mf::MemSegmentOptions opt{};
    opt.rankCnt = 2;
    opt.rankId = 0;
    opt.segType = ock::mf::HYBM_MST_DRAM;
    opt.dataOpType = static_cast<hybm_data_op_type>(HYBM_DOP_TYPE_HOST_SHM | HYBM_DOP_TYPE_DEVICE_URMA);
    opt.clusterRole = HYBM_CLUSTER_ROLE_PROXY;
    opt.deploymentMode = HYBM_DEPLOYMENT_MODE_STANDALONE;
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;

    MOCKER(ock::mf::HybmGetGvaVersion).stubs().will(returnValue(ock::mf::HYBM_GVA_UNKNOWN));
    MOCKER(ock::mf::MemSegment::InitDeviceInfo).stubs().will(returnValue(0));
    ock::mf::MemSegment::socType_ = ock::mf::AscendSocType::ASCEND_910B;

    auto seg = ock::mf::MemSegment::Create(opt, 0);
    ASSERT_NE(seg, nullptr);
    EXPECT_NE(std::dynamic_pointer_cast<ock::mf::HybmConnBasedSegment>(seg), nullptr);
}

TEST_F(HybmMemSegmentTest, Create_Dram_HostShmOnlyWithProxyRole_UsesHostShmSegment)
{
    ock::mf::MemSegmentOptions opt{};
    opt.rankCnt = 2;
    opt.rankId = 0;
    opt.segType = ock::mf::HYBM_MST_DRAM;
    opt.dataOpType = HYBM_DOP_TYPE_HOST_SHM;
    opt.clusterRole = HYBM_CLUSTER_ROLE_PROXY;
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;

    MOCKER(ock::mf::HybmGetGvaVersion).stubs().will(returnValue(ock::mf::HYBM_GVA_UNKNOWN));
    MOCKER(ock::mf::MemSegment::InitDeviceInfo).stubs().will(returnValue(0));
    ock::mf::MemSegment::socType_ = ock::mf::AscendSocType::ASCEND_910B;

    auto seg = ock::mf::MemSegment::Create(opt, 0);
    ASSERT_NE(seg, nullptr);
    EXPECT_NE(std::dynamic_pointer_cast<ock::mf::HybmHostShmSegment>(seg), nullptr);
}

TEST_F(HybmMemSegmentTest, Create_InvalidSegType_ReturnsNull)
{
    ock::mf::MemSegmentOptions opt{};
    opt.rankCnt = 2; // 2
    opt.rankId = 0;
    opt.segType = static_cast<ock::mf::MemSegType>(0x7FFF);
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;

    MOCKER(ock::mf::HybmGetGvaVersion).stubs().will(returnValue(ock::mf::HYBM_GVA_V4));
    MOCKER(ock::mf::MemSegment::InitDeviceInfo).stubs().will(returnValue(0));
    ock::mf::MemSegment::socType_ = ock::mf::AscendSocType::ASCEND_910B;

    auto seg = ock::mf::MemSegment::Create(opt, 0);
    EXPECT_EQ(seg, nullptr);
}

TEST_F(HybmMemSegmentTest, Create_Fails_When_VaManagerInitFailed)
{
    ock::mf::MemSegmentOptions opt{};
    opt.rankCnt = 2;
    opt.rankId = 0;
    opt.segType = ock::mf::HYBM_MST_HBM;
    opt.maxSize = ock::mf::HYBM_LARGE_PAGE_SIZE;

    MOCKER(ock::mf::HybmGetGvaVersion).stubs().will(returnValue(ock::mf::HYBM_GVA_V4));
    MOCKER(ock::mf::MemSegment::InitDeviceInfo).stubs().will(returnValue(0));
    ock::mf::MemSegment::socType_ = ock::mf::AscendSocType::ASCEND_910B;
    MOCKER_CPP(&ock::mf::HybmVaManager::Initialize,
               ock::mf::Result(*)(ock::mf::HybmVaManager *, ock::mf::AscendSocType))
        .stubs()
        .will(returnValue(BM_ERROR));

    auto seg = ock::mf::MemSegment::Create(opt, 0);
    EXPECT_EQ(seg, nullptr);
}

TEST_F(HybmMemSegmentTest, InitDeviceInfo_AclrtSetDeviceFails)
{
    ock::mf::MemSegment::deviceInfoReady_ = false;
    MemSegmentAclFnGuard guard;
    AscendRtApi().pAclrtSetDevice_ = [](int32_t) -> int32_t { return -1; };

    EXPECT_EQ(ock::mf::MemSegment::InitDeviceInfo(0), BM_DL_FUNCTION_FAILED);
}

TEST_F(HybmMemSegmentTest, InitDeviceInfo_RtGetLogicDevIdFails)
{
    ock::mf::MemSegment::deviceInfoReady_ = false;
    MemSegmentAclFnGuard guard;
    AscendRtApi().pRtGetLogicDevIdByUserDevId_ = [](const int32_t, int32_t *const) -> int32_t { return -1; };

    EXPECT_EQ(ock::mf::MemSegment::InitDeviceInfo(0), BM_DL_FUNCTION_FAILED);
}

TEST_F(HybmMemSegmentTest, InitDeviceInfo_RtDeviceGetBareTgidFails)
{
    ock::mf::MemSegment::deviceInfoReady_ = false;
    MemSegmentAclFnGuard guard;
    AscendRtApi().pRtDeviceGetBareTgid_ = [](uint32_t *) -> int32_t { return -1; };

    EXPECT_EQ(ock::mf::MemSegment::InitDeviceInfo(0), BM_DL_FUNCTION_FAILED);
}

TEST_F(HybmMemSegmentTest, InitDeviceInfo_RtGetDeviceInfoFails_Sdid)
{
    ock::mf::MemSegment::deviceInfoReady_ = false;
    MemSegmentAclFnGuard guard;
    g_rtGetDeviceInfoCallCount = 0;
    AscendRtApi().pRtGetDeviceInfo_ = [](uint32_t, int32_t, int32_t, int64_t *value) -> int32_t {
        g_rtGetDeviceInfoCallCount++;
        if (g_rtGetDeviceInfoCallCount == 1) {
            return -1;
        }
        *value = 0x1000;
        return 0;
    };

    EXPECT_EQ(ock::mf::MemSegment::InitDeviceInfo(0), BM_DL_FUNCTION_FAILED);
}

TEST_F(HybmMemSegmentTest, InitDeviceInfo_RtGetDeviceInfoFails_ServerId)
{
    ock::mf::MemSegment::deviceInfoReady_ = false;
    MemSegmentAclFnGuard guard;
    g_rtGetDeviceInfoCallCount = 0;
    AscendRtApi().pRtGetDeviceInfo_ = [](uint32_t, int32_t, int32_t, int64_t *value) -> int32_t {
        g_rtGetDeviceInfoCallCount++;
        if (g_rtGetDeviceInfoCallCount == 2) { // 2
            return -1;
        }
        *value = 0x1000;
        return 0;
    };

    EXPECT_EQ(ock::mf::MemSegment::InitDeviceInfo(0), BM_DL_FUNCTION_FAILED);
}

TEST_F(HybmMemSegmentTest, InitDeviceInfo_RtGetDeviceInfoFails_SuperPodId)
{
    ock::mf::MemSegment::deviceInfoReady_ = false;
    MemSegmentAclFnGuard guard;
    g_rtGetDeviceInfoCallCount = 0;
    AscendRtApi().pRtGetDeviceInfo_ = [](uint32_t, int32_t, int32_t, int64_t *value) -> int32_t {
        g_rtGetDeviceInfoCallCount++;
        if (g_rtGetDeviceInfoCallCount == 3) { // 3
            return -1;
        }
        *value = 0x1000;
        return 0;
    };

    EXPECT_EQ(ock::mf::MemSegment::InitDeviceInfo(0), BM_DL_FUNCTION_FAILED);
}

TEST_F(HybmMemSegmentTest, InitDeviceInfo_SuccessWithInvalidPodServer_FallsBackToBootId)
{
    ock::mf::MemSegment::deviceInfoReady_ = false;
    MemSegmentAclFnGuard guard;
    AscendRtApi().pRtGetDeviceInfo_ = [](uint32_t, int32_t, int32_t infoType, int64_t *value) -> int32_t {
        if (infoType == ock::mf::INFO_TYPE_SDID) {
            *value = 0x1234;
            return 0;
        }
        if (infoType == ock::mf::INFO_TYPE_SERVER_ID) {
            *value = ock::mf::invalidServerId;
            return 0;
        }
        if (infoType == ock::mf::INFO_TYPE_SUPER_POD_ID) {
            *value = ock::mf::invalidSuperPodId;
            return 0;
        }
        return -1;
    };

    EXPECT_EQ(ock::mf::MemSegment::InitDeviceInfo(0), BM_OK);
    EXPECT_EQ(ock::mf::MemSegment::sdid_, 0x1234U);
    if (ock::mf::MemSegment::bootIdHead_ != 0) {
        EXPECT_EQ(ock::mf::MemSegment::serverId_, ock::mf::MemSegment::bootIdHead_);
    }
}
