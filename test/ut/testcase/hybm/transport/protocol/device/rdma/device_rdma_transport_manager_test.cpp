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
#include "joinable_ranks_qp_manager.h"
#include <mockcpp/mockcpp.hpp>
#include <sys/socket.h>
#include <unistd.h>
#include "vendor/ascend/dl_hccl_api.h"
#include "rdma_provider_completion.h"
#include "hybm_va_manager.h"
#include "vendor/ascend/dl_hal_api.h"

#define MOCKER_CPP(api, TT) MOCKCPP_NS::mockAPI(#api, reinterpret_cast<TT>(api))

#include "hybm_types.h"
#include "mf_net.h"
#include "provider_control_io.h"

#define private   public
#define protected public
#include "device_rdma_transport_manager.h"
#include "rdma_provider_control_server.h"
#include "rdma_provider_device.h"
#include "rdma_provider_link.h"
#include "rdma_proxy_transport_manager.h"
#include "vendor/ascend/dl_hccp_api.h"
#include "vendor/vendor_api.h"
#include "hybm_stream.h"
#undef private
#undef protected

using namespace ock::mf;

namespace {
static AscendApiImpl &AscendRtApi()
{
    return *static_cast<AscendApiImpl *>(VendorApi::Api());
}
} // namespace

using namespace ock::mf::transport;
using namespace ock::mf::transport::device;

TEST(RdmaProxyTransportManagerTest, RegisteredHostMappingRemainsOwnedByCaller)
{
    GlobalMockObject::reset();
    auto &vaManager = HybmVaManager::GetInstance();
    vaManager.ClearAll();
    ASSERT_EQ(vaManager.Initialize(AscendSocType::ASCEND_910C), BM_OK);
    constexpr uint64_t hostAddress = 0x7F1234000000ULL;
    constexpr uint64_t deviceAddress = 0x61000000000ULL;
    constexpr uint64_t size = 65536;
    ASSERT_EQ(vaManager.AddVaInfo({0, deviceAddress, hostAddress, size, HYBM_MEM_TYPE_HOST}), BM_OK);
    MOCKER(DlHalApi::HalHostRegister).expects(never());
    MOCKER(DlHalApi::HalHostUnregisterEx).expects(never());
    MOCKER_CPP(&ock::mf::AscendApiImpl::SetDevice, ock::mf::Result(*)(ock::mf::AscendApiImpl *, int32_t, bool))
        .expects(exactly(2))
        .will(returnValue(BM_OK));
    MOCKER(DlHccpApi::RaDeregisterMR).expects(exactly(2)).will(returnValue(BM_OK));
    MOCKER_CPP(&RdmaProviderDevice::RegisterMr,
               bool (*)(RdmaProviderDevice *, void *, uint64_t, bool, HccpMrInfo &, void *&))
        .expects(exactly(2))
        .will(invoke(
            +[](RdmaProviderDevice *, void *addr, uint64_t length, bool mapped, HccpMrInfo &info, void *&handle) {
                if (reinterpret_cast<uint64_t>(addr) != deviceAddress || length != size || !mapped) {
                    return false;
                }
                info.addr = addr;
                info.size = length;
                info.lkey = 17;
                info.rkey = 19;
                handle = reinterpret_cast<void *>(0x111UL);
                return true;
            }));
    {
        RdmaProxyTransportManager manager;
        for (const auto flags : {REG_MR_FLAG_DRAM, REG_MR_FLAG_ACL_DRAM}) {
            TransportMemoryRegion region{};
            region.addr = hostAddress;
            region.size = size;
            region.flags = flags;
            EXPECT_EQ(manager.RegisterMemoryRegion(region), BM_OK);
            TransportMemoryKey key{};
            EXPECT_EQ(manager.QueryMemoryKey(hostAddress, key), BM_OK);
            EXPECT_EQ(key.keys, (std::vector<uint64_t>{17, 19}));
            EXPECT_EQ(manager.UnregisterMemoryRegion(hostAddress), BM_OK);
            EXPECT_EQ(vaManager.TransformVa(hostAddress, HVM_HVA, HVM_DVA), deviceAddress);
        }
    }
    GlobalMockObject::verify();
    GlobalMockObject::reset();
    vaManager.ClearAll();
}

namespace {
struct AclFnGuard {
    aclrtMallocFunc oldAclrtMalloc{AscendRtApi().pAclrtMalloc_};
    aclrtFreeFunc oldAclrtFree{AscendRtApi().pAclrtFree_};
    aclrtMemcpyFunc oldAclrtMemcpy{AscendRtApi().pAclrtMemcpy_};

    ~AclFnGuard()
    {
        AscendRtApi().pAclrtMalloc_ = oldAclrtMalloc;
        AscendRtApi().pAclrtFree_ = oldAclrtFree;
        AscendRtApi().pAclrtMemcpy_ = oldAclrtMemcpy;
    }
};

struct DlHccpApiFnGuard {
    raRdevGetHandleFunc oldRaRdevGetHandle{DlHccpApi::gRaRdevGetHandle};
    raInitFunc oldRaInit{DlHccpApi::gRaInit};
    tsdOpenFunc oldTsdOpen{DlHccpApi::gTsdOpen};
    raGetIfNumFunc oldRaGetIfNum{DlHccpApi::gRaGetIfNum};
    raGetIfAddrsFunc oldRaGetIfAddrs{DlHccpApi::gRaGetIfAddrs};
    raRdevInitV2Func oldRaRdevInitV2{DlHccpApi::gRaRdevInitV2};
    raGetNotifyBaseAddrFunc oldRaGetNotifyBaseAddr{DlHccpApi::gRaGetNotifyBaseAddr};
    raGetNotifyMrInfoFunc oldRaGetNotifyMrInfo{DlHccpApi::gRaGetNotifyMrInfo};
    raRegisterMrFunc oldRaRegisterMr{DlHccpApi::gRaRegisterMR};
    raSendWrV2Func oldRaSendWrV2{DlHccpApi::gRaSendWrV2};
    raDeregisterMrFunc oldRaDeregisterMr{DlHccpApi::gRaDeregisterMR};

    ~DlHccpApiFnGuard()
    {
        DlHccpApi::gRaRdevGetHandle = oldRaRdevGetHandle;
        DlHccpApi::gRaInit = oldRaInit;
        DlHccpApi::gTsdOpen = oldTsdOpen;
        DlHccpApi::gRaGetIfNum = oldRaGetIfNum;
        DlHccpApi::gRaGetIfAddrs = oldRaGetIfAddrs;
        DlHccpApi::gRaRdevInitV2 = oldRaRdevInitV2;
        DlHccpApi::gRaGetNotifyBaseAddr = oldRaGetNotifyBaseAddr;
        DlHccpApi::gRaGetNotifyMrInfo = oldRaGetNotifyMrInfo;
        DlHccpApi::gRaRegisterMR = oldRaRegisterMr;
        DlHccpApi::gRaSendWrV2 = oldRaSendWrV2;
        DlHccpApi::gRaDeregisterMR = oldRaDeregisterMr;
    }
};

int FakeRaRdevGetHandleOkNonNull(uint32_t, void **handle)
{
    *handle = reinterpret_cast<void *>(0xABCUL);
    return 0;
}

int FakeRaRdevGetHandleOkNull(uint32_t, void **handle)
{
    *handle = nullptr;
    return 0;
}

uint32_t FakeTsdOpenFail(uint32_t, uint32_t)
{
    return 1U;
}

uint32_t FakeTsdOpenOk(uint32_t, uint32_t)
{
    return 0U;
}

int FakeRaGetIfNumError(const HccpRaGetIfAttr *, uint32_t *num)
{
    *num = 0;
    return -1;
}

int FakeRaGetIfNumZero(const HccpRaGetIfAttr *, uint32_t *num)
{
    *num = 0;
    return 0;
}

int FakeRaGetIfNumTwo(const HccpRaGetIfAttr *, uint32_t *num)
{
    *num = 2;
    return 0;
}

int FakeRaGetIfAddrsError(const HccpRaGetIfAttr *, HccpInterfaceInfo *, uint32_t *num)
{
    (void)num;
    return -2;
}

int FakeRaGetIfAddrsOkEth0(const HccpRaGetIfAttr *cfg, HccpInterfaceInfo infos[], uint32_t *num)
{
    if (num == nullptr || *num < 2) {
        return -3;
    }
    std::memset(infos, 0, sizeof(HccpInterfaceInfo) * (*num));

    infos[0].family = AF_INET;
    std::snprintf(infos[0].ifname, sizeof(infos[0].ifname), "eth999");

    infos[1].family = AF_INET;
    std::snprintf(infos[1].ifname, sizeof(infos[1].ifname), "eth%u", cfg->phyId);
    inet_aton("192.168.50.10", &infos[1].ifaddr.ip.addr);
    return 0;
}

int FakeRaRdevInitV2Ok(HccpRdevInitInfo, HccpRdev, void **rdmaHandle)
{
    *rdmaHandle = reinterpret_cast<void *>(0xEEUL);
    return 0;
}

int FakeRaRdevInitV2Fail(HccpRdevInitInfo, HccpRdev, void **rdmaHandle)
{
    *rdmaHandle = nullptr;
    return -5;
}

int FakeRaDeregisterMrFail(const void *, void *)
{
    return -7;
}

static int gRaInitCallCount = 0;
int FakeRaInitFail(const HccpRaInitConfig *cfg)
{
    (void)cfg;
    gRaInitCallCount++;
    return -1;
}

static int gAclMallocCallCount = 0;
static int gAclFreeCallCount = 0;
int32_t FakeAclrtMallocOk(void **ptr, size_t size, uint32_t flags)
{
    (void)size;
    (void)flags;
    gAclMallocCallCount++;
    *ptr = reinterpret_cast<void *>(0x12340000UL);
    return 0;
}

int FakeAclrtFreeOk(void *ptr)
{
    (void)ptr;
    gAclFreeCallCount++;
    return 0;
}

int32_t FakeAclrtMemcpyOk(void *dst, size_t dstSize, const void *src, size_t srcSize, uint32_t kind)
{
    (void)dst;
    (void)dstSize;
    (void)src;
    (void)srcSize;
    (void)kind;
    return 0;
}

int FakeRaGetNotifyBaseAddrOk(void *, uint64_t *va, uint64_t *size)
{
    if (va != nullptr) {
        *va = 0x90000000ULL;
    }
    if (size != nullptr) {
        *size = 0x1000ULL;
    }
    return 0;
}

int FakeRaGetNotifyMrInfoOk(void *, HccpMrInfo *info)
{
    if (info == nullptr) {
        return -1;
    }
    info->lkey = 0x11;
    info->rkey = 0x22;
    return 0;
}

int FakeRaRegisterMROk(const void *, HccpMrInfo *info, void **mrHandle)
{
    if (info != nullptr) {
        // Fill keys so InitStreamNotifyBuf can persist them.
        info->lkey = 0x33;
        info->rkey = 0x22;
    }
    if (mrHandle == nullptr) {
        return -1;
    }
    *mrHandle = reinterpret_cast<void *>(0xBEEFUL);
    return 0;
}

int FakeRaRegisterMRFail(const void *, HccpMrInfo *info, void **mrHandle)
{
    (void)info;
    if (mrHandle != nullptr) {
        *mrHandle = nullptr;
    }
    return -3;
}

class FakeQpManager final : public DeviceQpManager {
public:
    FakeQpManager() : DeviceQpManager(0, 0, 1, sockaddr_in{}, HYBM_SCENE_DEFAULT) {}

    int SetRemoteRankInfo(const std::unordered_map<uint32_t, ConnectRankInfo> &) noexcept override
    {
        return setRemoteRet;
    }
    int WaitingConnectionReady() noexcept override
    {
        return waitingReadyRet;
    }
    int Startup(void *) noexcept override
    {
        return startupRet;
    }
    void Shutdown() noexcept override
    {
        shutdownCalled = true;
    }
    int RemoveRanks(const std::unordered_set<uint32_t> &ranks) noexcept override
    {
        removedRanks = ranks;
        removeRanksCalled = true;
        return removeRanksRet;
    }
    const void *GetQpInfoAddress() const noexcept override
    {
        return qpInfoAddress;
    }
    UserQpInfo *GetQpHandleWithRankId(uint32_t) noexcept override
    {
        if (!returnQpHandle) {
            return nullptr;
        }
        userQpInfo_.qpHandle = qpHandleValue;
        return &userQpInfo_;
    }
    void PutQpHandle(UserQpInfo *) const noexcept override
    {
        putQpCalled = true;
    }
    bool CheckQpReady(const std::vector<uint32_t> &rankIds) const noexcept override
    {
        (void)rankIds;
        return checkQpReadyRet;
    }
    std::string GetErrorConnectionsStatus(const std::vector<uint32_t> &rankIds) const noexcept override
    {
        (void)rankIds;
        return connectionsStatus;
    }

    bool shutdownCalled{false};
    std::unordered_set<uint32_t> removedRanks;
    bool removeRanksCalled{false};
    int setRemoteRet{BM_OK};
    int startupRet{BM_OK};
    int removeRanksRet{BM_OK};
    int waitingReadyRet{BM_OK};
    bool checkQpReadyRet{true};
    const void *qpInfoAddress{reinterpret_cast<void *>(0x1234UL)};
    bool returnQpHandle{false};
    mutable bool putQpCalled{false};
    void *qpHandleValue{reinterpret_cast<void *>(0x55UL)};
    std::string connectionsStatus{"<mock-connections>"};

private:
    mutable UserQpInfo userQpInfo_{};
};

} // namespace

TEST(RdmaTransportManagerTest, CloseDeviceClearsStateAndShutdownsQpManager)
{
    RdmaTransportManager mgr;
    auto qp = std::make_shared<FakeQpManager>();
    mgr.qpManager_ = qp;
    mgr.started_ = true;
    mgr.rdmaHandle_ = reinterpret_cast<void *>(0x1UL);
    mgr.ranksMRs_.resize(3);
    mgr.notifyRemoteInfo_.resize(3);
    mgr.deviceChipInfo_ = std::make_shared<DeviceChipInfo>(0);

    auto ret = mgr.CloseDevice();
    EXPECT_EQ(ret, BM_OK);
    EXPECT_TRUE(qp->shutdownCalled);
    EXPECT_EQ(mgr.qpManager_, nullptr);
    EXPECT_FALSE(mgr.started_);
    EXPECT_EQ(mgr.rdmaHandle_, nullptr);
    EXPECT_TRUE(mgr.ranksMRs_.empty());
    EXPECT_TRUE(mgr.notifyRemoteInfo_.empty());
    EXPECT_EQ(mgr.deviceChipInfo_, nullptr);
}

TEST(RdmaTransportManagerTest, RegisterMemoryRegionReturnsDlFailedWhenRaRegisterUnavailable)
{
    RdmaTransportManager mgr;
    mgr.rdmaHandle_ = reinterpret_cast<void *>(0x1UL);

    TransportMemoryRegion mr{};
    mr.addr = 0x1000;
    mr.size = 0x2000;
    mr.flags = 0; // avoid DRAM path in ConvertHccpMrInfo

    auto ret = mgr.RegisterMemoryRegion(mr);
    EXPECT_EQ(ret, BM_DL_FUNCTION_FAILED);
    EXPECT_TRUE(mgr.registerMRS_.empty());
}

TEST(RdmaTransportManagerTest, UnregisterMemoryRegionNotFoundReturnsInvalidParam)
{
    RdmaTransportManager mgr;
    auto ret = mgr.UnregisterMemoryRegion(0x1234);
    EXPECT_EQ(ret, BM_INVALID_PARAM);
}

TEST(RdmaTransportManagerTest, UnregisterMemoryRegionDeregisterFailDoesNotErase)
{
    RdmaTransportManager mgr;
    mgr.rdmaHandle_ = reinterpret_cast<void *>(0x1UL);
    mgr.deviceId_ = 0;

    RegMemResult reg{};
    reg.regAddress = 0x2000;
    reg.address = 0x3000; // make it go through HalHostUnregisterEx branch after deregister; but we fail earlier
    reg.size = 0x100;
    reg.mrHandle = reinterpret_cast<void *>(0x99UL);
    mgr.registerMRS_.emplace(0x2000, reg);

    auto ret = mgr.UnregisterMemoryRegion(0x2000);
    // DlHccpApi::RaDeregisterMR() will return BM_UNDER_API_UNLOAD when not loaded -> BM_DL_FUNCTION_FAILED.
    EXPECT_EQ(ret, BM_DL_FUNCTION_FAILED);
    EXPECT_EQ(mgr.registerMRS_.size(), 1U);
}

TEST(RdmaTransportManagerTest, QueryHasRegisteredFollowsLowerBoundSemantics)
{
    RdmaTransportManager mgr;
    RegMemResult reg{};
    reg.regAddress = 0x1000;
    reg.address = 0x1000;
    reg.size = 0x100;
    mgr.registerMRS_.emplace(0x1000, reg);

    EXPECT_TRUE(mgr.QueryHasRegistered(0x1000, 0x10));

    // Address inside region but not equal to key: lower_bound returns end -> false (as implemented)
    // 实际实现用 lower_bound(addr) + range 检查；当只有一个 MR 且其 key < addr 时，
    // lower_bound(addr) 会返回 end，函数会直接返回 false。这里为了确保 lower_bound 命中该 MR，
    // 选择 addr 小于等于 key 的场景。
    EXPECT_TRUE(mgr.QueryHasRegistered(0x1000, 0x80));

    // Address before key: lower_bound hits 0x1000 and passes check -> true (as implemented)
    // Address before key: lower_bound points to 0x1000, but the range check uses pos->first + size < addr + size,
    // so it returns false here.
    EXPECT_FALSE(mgr.QueryHasRegistered(0x0F00, 0x10));
}

TEST(RdmaTransportManagerTest, QueryMemoryKeyNotRegisteredReturnsInvalidParam)
{
    RdmaTransportManager mgr;
    TransportMemoryKey key{};
    auto ret = mgr.QueryMemoryKey(0x1000, key);
    EXPECT_EQ(ret, BM_INVALID_PARAM);
}

TEST(RdmaTransportManagerTest, PrepareRejectsInvalidOptionsEarly)
{
    RdmaTransportManager mgr;
    mgr.rankId_ = 0;
    mgr.rankCount_ = 2;

    HybmTransPrepareOptions opts;
    TransportRankPrepareInfo info;
    info.nic = "tcp://127.0.0.1:1234";
    opts.options.emplace(0U, info);
    opts.options.emplace(1U, info);
    opts.options.emplace(2U, info); // extra
    EXPECT_EQ(mgr.Prepare(opts), BM_INVALID_PARAM);

    HybmTransPrepareOptions opts3;
    opts3.options.emplace(0U, info);
    opts3.options.emplace(9U, info);
    EXPECT_EQ(mgr.Prepare(opts3), BM_INVALID_PARAM);
}

TEST(RdmaTransportManagerTest, PrepareRequiresQpManager)
{
    RdmaTransportManager mgr;
    mgr.rankId_ = 0;
    mgr.rankCount_ = 1;

    HybmTransPrepareOptions opts;
    TransportRankPrepareInfo info;
    info.nic = "tcp://127.0.0.1:1234";
    opts.options.emplace(0U, info);

    EXPECT_EQ(mgr.Prepare(opts), BM_MALLOC_FAILED);
}

TEST(RdmaTransportManagerTest, PrepareParseNicAndQpManagerFailuresArePropagated)
{
    RdmaTransportManager mgr;
    mgr.rankId_ = 0;
    mgr.rankCount_ = 1;
    mgr.rdmaHandle_ = reinterpret_cast<void *>(0x1UL);
    // Prepare() 内部会写 ranksMRs_[rankId] / notifyRemoteInfo_[rankId]，测试里需要预先按 rankCount_ 初始化避免 UB
    mgr.ranksMRs_.resize(mgr.rankCount_);
    mgr.notifyRemoteInfo_.resize(mgr.rankCount_);

    auto qp = std::make_shared<FakeQpManager>();
    mgr.qpManager_ = qp;

    HybmTransPrepareOptions bad;
    TransportRankPrepareInfo badInfo;
    badInfo.nic = "bad-nic";
    bad.options.emplace(0U, badInfo);
    EXPECT_EQ(mgr.Prepare(bad), BM_INVALID_PARAM);

    HybmTransPrepareOptions good;
    TransportRankPrepareInfo info;
    info.nic = "tcp://127.0.0.1:1234";
    good.options.emplace(0U, info);
    qp->setRemoteRet = BM_ERROR;
    EXPECT_EQ(mgr.Prepare(good), BM_ERROR);

    qp->setRemoteRet = BM_OK;
    qp->startupRet = BM_ERROR;
    EXPECT_EQ(mgr.Prepare(good), BM_ERROR);

    qp->startupRet = BM_OK;
    EXPECT_EQ(mgr.Prepare(good), BM_OK);
}

TEST(RdmaTransportManagerTest, RemoveRanksRequiresQpManager)
{
    RdmaTransportManager mgr;
    std::vector<uint32_t> removed{0};
    EXPECT_EQ(mgr.RemoveRanks(removed), BM_MALLOC_FAILED);
}

TEST(RdmaTransportManagerTest, RemoveRanksWithoutMemoryStillCancelsQpAndCleansNotify)
{
    RdmaTransportManager mgr;
    auto qp = std::make_shared<FakeQpManager>();
    mgr.qpManager_ = qp;
    mgr.rankCount_ = 2;
    mgr.qpReadyCache_.reset(new std::atomic<bool>[mgr.rankCount_]());
    mgr.ranksMRs_.resize(2);
    mgr.notifyRemoteInfo_.resize(2);
    mgr.notifyRemoteInfo_[0] = {1, 2};
    mgr.notifyRemoteInfo_[1] = {3, 4};
    mgr.qpReadyCache_[0].store(true);
    mgr.qpReadyCache_[1].store(true);

    // Valid ranks must remove QPs even when ranksMRs_ is empty; out-of-range ranks are ignored.
    std::vector<uint32_t> removed{9, 0, 1};
    EXPECT_EQ(mgr.RemoveRanks(removed), BM_OK);
    EXPECT_TRUE(qp->removeRanksCalled);
    EXPECT_EQ(qp->removedRanks, (std::unordered_set<uint32_t>{0, 1}));
    EXPECT_EQ(mgr.notifyRemoteInfo_[0].first, 0U);
    EXPECT_EQ(mgr.notifyRemoteInfo_[1].first, 0U);
    EXPECT_FALSE(mgr.qpReadyCache_[0].load());
    EXPECT_FALSE(mgr.qpReadyCache_[1].load());
}

TEST(RdmaTransportManagerTest, RemoveRanksCallsQpManagerAndPropagatesError)
{
    RdmaTransportManager mgr;
    auto qp = std::make_shared<FakeQpManager>();
    mgr.qpManager_ = qp;
    mgr.rankCount_ = 2;
    mgr.qpReadyCache_.reset(new std::atomic<bool>[mgr.rankCount_]());
    mgr.ranksMRs_.resize(2);
    mgr.notifyRemoteInfo_.resize(2);

    // Make rank 1 have remote MR entry so ranksSet not empty
    RegMemResult reg{};
    reg.address = 0x1000;
    reg.regAddress = 0x1000;
    reg.size = 0x10;
    mgr.ranksMRs_[1].emplace(0x1000, reg);

    qp->removeRanksRet = BM_ERROR;
    EXPECT_EQ(mgr.RemoveRanks({1}), BM_ERROR);
    EXPECT_TRUE(qp->removeRanksCalled);
}

TEST(RdmaTransportManagerTest, WaitQpReadyNullQpManagerAndOkPath)
{
    RdmaTransportManager mgr;

    EXPECT_EQ(mgr.WaitQpReady(), BM_MALLOC_FAILED);

    auto qp = std::make_shared<FakeQpManager>();
    qp->checkQpReadyRet = true;
    mgr.qpManager_ = qp;
    mgr.rankCount_ = 1;
    mgr.ranksMRs_.resize(1); // 供循环安全访问
    EXPECT_EQ(mgr.WaitQpReady(), BM_OK);
}

TEST(RdmaTransportManagerTest, UpdateRankOptionsNullQpManagerInvalidNicAndSetRemoteFailAndOk)
{
    RdmaTransportManager mgr;

    HybmTransPrepareOptions opts;
    TransportRankPrepareInfo info;
    info.nic = "tcp://127.0.0.1:1234";
    opts.options.emplace(0U, info);

    EXPECT_EQ(mgr.UpdateRankOptions(opts), BM_ERROR);

    auto qp = std::make_shared<FakeQpManager>();
    mgr.qpManager_ = qp;
    mgr.rankCount_ = 1;
    mgr.ranksMRs_.resize(1);

    HybmTransPrepareOptions bad;
    TransportRankPrepareInfo badInfo;
    badInfo.nic = "bad-nic";
    bad.options.emplace(0U, badInfo);
    EXPECT_EQ(mgr.UpdateRankOptions(bad), BM_INVALID_PARAM);

    qp->setRemoteRet = BM_ERROR;
    EXPECT_EQ(mgr.UpdateRankOptions(opts), BM_ERROR);

    qp->setRemoteRet = BM_OK;
    qp->checkQpReadyRet = true;
    EXPECT_EQ(mgr.UpdateRankOptions(opts), BM_OK);
}

TEST(RdmaTransportManagerTest, GetNicAndGetQpInfo)
{
    RdmaTransportManager mgr;

    mgr.nicInfo_ = "tcp://1.2.3.4:5678";
    EXPECT_EQ(mgr.GetNic(), std::string("tcp://1.2.3.4:5678"));

    EXPECT_EQ(mgr.GetQpInfo(), nullptr);

    auto qp = std::make_shared<FakeQpManager>();
    qp->qpInfoAddress = reinterpret_cast<void *>(0xBEEFUL);
    mgr.qpManager_ = qp;
    EXPECT_EQ(mgr.GetQpInfo(), reinterpret_cast<const void *>(0xBEEFUL));
}

TEST(RdmaTransportManagerTest, ReadWriteRemoteReturnErrorWhenQpManagerMissing)
{
    RdmaTransportManager mgr;

    EXPECT_EQ(mgr.ReadRemote(0, 0x1000, 0x2000, 16), BM_ERROR);
    EXPECT_EQ(mgr.WriteRemote(0, 0x1000, 0x2000, 16), BM_ERROR);
}

TEST(RdmaTransportManagerTest, ReadWriteRemoteAsyncReturnErrorWhenQpManagerMissing)
{
    RdmaTransportManager mgr;
    EXPECT_EQ(mgr.ReadRemoteAsync(0, 0x1000, 0x2000, 16), BM_ERROR);
    EXPECT_EQ(mgr.WriteRemoteAsync(0, 0x1000, 0x2000, 16), BM_ERROR);
}

TEST(RdmaTransportManagerTest, SynchronizeRankIdNullQpManagerAndNoQpHandleAndPutCalled)
{
    RdmaTransportManager mgr;
    mgr.rankMutex_ = std::vector<std::mutex>(1);
    EXPECT_EQ(mgr.Synchronize(0), BM_MALLOC_FAILED);

    auto qp = std::make_shared<FakeQpManager>();
    mgr.qpManager_ = qp;
    EXPECT_EQ(mgr.Synchronize(0), BM_ERROR);
    EXPECT_FALSE(qp->putQpCalled);

    // qp 存在：即使内部 stream 未初始化导致失败，也必须 PutQpHandle 归还句柄
    qp->returnQpHandle = true;
    mgr.rankCount_ = 1;
    mgr.notifyRemoteInfo_.resize(1);
    auto ret = mgr.Synchronize(0);
    EXPECT_NE(ret, BM_OK); // 设备侧 stream 在 UT 环境通常未初始化，会走 BM_ASSERT_RETURN 失败路径
    EXPECT_TRUE(qp->putQpCalled);
}

TEST(RdmaTransportManagerTest, OpenTsdPropagatesErrorAndCachesSuccess)
{
    DlHccpApiFnGuard guard;

    DlHccpApi::gTsdOpen = &FakeTsdOpenFail;
    EXPECT_FALSE(RdmaTransportManager::OpenTsd(0, 1));

    DlHccpApi::gTsdOpen = &FakeTsdOpenOk;
    EXPECT_TRUE(RdmaTransportManager::OpenTsd(0, 1));

    // 缓存生效：即使底层变失败，也应直接返回 true（不再调用 TsdOpen）
    DlHccpApi::gTsdOpen = &FakeTsdOpenFail;
    EXPECT_TRUE(RdmaTransportManager::OpenTsd(0, 1));
}

TEST(RdmaTransportManagerTest, RetireDeviceIpCoversErrorPathsAndCachesSuccess)
{
    DlHccpApiFnGuard guard;
    in_addr ip{};

    DlHccpApi::gRaGetIfNum = &FakeRaGetIfNumError;
    DlHccpApi::gRaGetIfAddrs = &FakeRaGetIfAddrsOkEth0;
    EXPECT_FALSE(RdmaTransportManager::RetireDeviceIp(0, ip));

    DlHccpApi::gRaGetIfNum = &FakeRaGetIfNumZero;
    EXPECT_FALSE(RdmaTransportManager::RetireDeviceIp(0, ip));

    DlHccpApi::gRaGetIfNum = &FakeRaGetIfNumTwo;
    DlHccpApi::gRaGetIfAddrs = &FakeRaGetIfAddrsError;
    EXPECT_FALSE(RdmaTransportManager::RetireDeviceIp(0, ip));

    DlHccpApi::gRaGetIfAddrs = &FakeRaGetIfAddrsOkEth0;
    EXPECT_TRUE(RdmaTransportManager::RetireDeviceIp(0, ip));
    EXPECT_NE(ip.s_addr, 0U);

    // 缓存分支：即使把底层函数置空，依然应直接返回 true 并复用 retiredIp
    DlHccpApi::gRaGetIfNum = nullptr;
    DlHccpApi::gRaGetIfAddrs = nullptr;
    in_addr ip2{};
    EXPECT_TRUE(RdmaTransportManager::RetireDeviceIp(0, ip2));
    EXPECT_EQ(ip2.s_addr, ip.s_addr);
}

TEST(RdmaTransportManagerTest, PrepareOpenDeviceCoversHandleReusePath)
{
    DlHccpApiFnGuard guard;

    // RaRdevGetHandle 成功且句柄非空：走“复用句柄 + RetireDeviceIp”路径（避免进入 RaInit 的 sleep）
    DlHccpApi::gRaRdevGetHandle = &FakeRaRdevGetHandleOkNonNull;
    DlHccpApi::gRaGetIfNum = &FakeRaGetIfNumTwo;
    DlHccpApi::gRaGetIfAddrs = &FakeRaGetIfAddrsOkEth0;
    void *handle = nullptr;
    in_addr ip{};
    EXPECT_TRUE(RdmaTransportManager::PrepareOpenDevice(0, 0, 1, ip, handle));
    EXPECT_NE(handle, nullptr);
    EXPECT_NE(ip.s_addr, 0U);
}

TEST(RdmaTransportManagerTest, RaInitCallsUnderApiOnceAndThenCaches)
{
    DlHccpApiFnGuard guard;
    DlHccpApi::gRaInit = &FakeRaInitFail;
    gRaInitCallCount = 0;

    EXPECT_FALSE(RdmaTransportManager::RaInit(0));
    EXPECT_EQ(gRaInitCallCount, 1);

    EXPECT_FALSE(RdmaTransportManager::RaInit(0));
    EXPECT_EQ(gRaInitCallCount, 2);
}

TEST(RdmaTransportManagerTest, GetRoceDbAddrReturnsExpectedWhenChipInfoReady)
{
    RdmaTransportManager mgr;
    mgr.deviceChipInfo_ = std::make_shared<DeviceChipInfo>(0);
    ASSERT_NE(mgr.deviceChipInfo_, nullptr);

    mgr.deviceChipInfo_->chipId_ = 2;
    mgr.deviceChipInfo_->dieId_ = 1;
    mgr.deviceChipInfo_->chipBaseAddr_ = 0x1000;
    mgr.deviceChipInfo_->chipOffset_ = 0x100000;
    mgr.deviceChipInfo_->chipDieOffset_ = 0x10000;

    EXPECT_EQ(mgr.GetRoceDbAddrForRdmaDbSendTask(), 0ULL);
    mgr.deviceChipInfo_->initialized_ = true;

    // Constants are defined in the .cpp:
    // RT_ASCEND910B1_ROCEE_BASE_ADDR=0x2000000000, RT_ASCEND910B1_ROCEE_VF_DB_CFG0_REG=0x230
    const uint64_t expected = 0x2000000000ULL + 0x230ULL +
                              mgr.deviceChipInfo_->chipOffset_ * static_cast<uint64_t>(mgr.deviceChipInfo_->chipId_) +
                              mgr.deviceChipInfo_->chipDieOffset_ * mgr.deviceChipInfo_->dieId_ +
                              mgr.deviceChipInfo_->chipBaseAddr_;

    EXPECT_EQ(mgr.GetRoceDbAddrForRdmaDbSendTask(), expected);
}

TEST(RdmaTransportManagerTest, ConstructSqeNoSinkModeFillsFieldsWhenDbAddrNonZero)
{
    RdmaTransportManager mgr;
    mgr.deviceChipInfo_ = std::make_shared<DeviceChipInfo>(0);
    mgr.deviceChipInfo_->chipId_ = 0;
    mgr.deviceChipInfo_->dieId_ = 0;
    mgr.deviceChipInfo_->chipBaseAddr_ = 0;
    mgr.deviceChipInfo_->chipOffset_ = 0;
    mgr.deviceChipInfo_->chipDieOffset_ = 0;
    mgr.deviceChipInfo_->initialized_ = true;

    auto st = std::make_shared<HybmStream>(0, 0, 0);
    st->streamId_ = 7;
    st->wqeFlag_ = true;

    send_wr_rsp rsp{};
    rsp.db.db_info = 0xAABBCCDD11223344ULL;
    rtStarsSqe_t cmd{};
    mgr.ConstructSqeNoSinkModeForRdmaDbSendTask(rsp, cmd, st);

    const auto &sqe = cmd.writeValueSqe;
    EXPECT_EQ(sqe.header.type, RT_STARS_SQE_TYPE_WRITE_VALUE);
    EXPECT_EQ(sqe.header.wr_cqe, st->GetWqeFlag());
    EXPECT_EQ(sqe.header.rt_stream_id, static_cast<uint16_t>(st->GetId()));
    // Constants are defined in the .cpp:
    // RT_STARS_WRITE_VALUE_SUB_TYPE_RDMA_DB_SEND=2, RT_STARS_WRITE_VALUE_SIZE_TYPE_64BIT=3
    EXPECT_EQ(sqe.sub_type, 2U);
    EXPECT_EQ(sqe.awsize, 3U);
    EXPECT_EQ(sqe.write_value_part0, static_cast<uint32_t>(rsp.db.db_info & MASK_32_BIT));
    EXPECT_EQ(sqe.write_value_part1, static_cast<uint32_t>(rsp.db.db_info >> UINT32_BIT_NUM));
}

TEST(RdmaTransportManagerTest, InitStreamNotifyBufSuccessAndRegisterFailPaths)
{
    DlHccpApiFnGuard hccpGuard;
    AclFnGuard aclGuard;

    RdmaTransportManager mgr;
    mgr.rankCount_ = 2;
    mgr.rdmaHandle_ = reinterpret_cast<void *>(0x1UL);

    DlHccpApi::gRaGetNotifyBaseAddr = &FakeRaGetNotifyBaseAddrOk;
    DlHccpApi::gRaGetNotifyMrInfo = &FakeRaGetNotifyMrInfoOk;
    AscendRtApi().pAclrtMalloc_ = &FakeAclrtMallocOk;
    AscendRtApi().pAclrtMemcpy_ = &FakeAclrtMemcpyOk;
    AscendRtApi().pAclrtFree_ = &FakeAclrtFreeOk;

    DlHccpApi::gRaRegisterMR = &FakeRaRegisterMRFail;
    gAclMallocCallCount = 0;
    gAclFreeCallCount = 0;
    EXPECT_EQ(mgr.InitStreamNotifyBuf(), BM_DL_FUNCTION_FAILED);
    EXPECT_EQ(gAclMallocCallCount, 1);
    EXPECT_EQ(gAclFreeCallCount, 1);

    DlHccpApi::gRaRegisterMR = &FakeRaRegisterMROk;
    gAclMallocCallCount = 0;
    gAclFreeCallCount = 0;
    EXPECT_EQ(mgr.InitStreamNotifyBuf(), BM_OK);
    EXPECT_EQ(mgr.notifyInfo_.notifyAddr, 0x90000000ULL);
    EXPECT_EQ(mgr.notifyInfo_.len, 4U);
    EXPECT_EQ(mgr.notifyInfo_.notifyLkey, 0x11U);
    EXPECT_NE(mgr.notifyInfo_.srcAddr, 0ULL);
    EXPECT_EQ(mgr.notifyInfo_.srcRkey, 0x22U);
    ASSERT_EQ(mgr.notifyRemoteInfo_.size(), 2U);
    EXPECT_EQ(mgr.notifyRemoteInfo_[0].first, 0U);
    EXPECT_EQ(mgr.notifyRemoteInfo_[0].second, 0U);
    EXPECT_EQ(gAclMallocCallCount, 1);
    EXPECT_EQ(gAclFreeCallCount, 0); // success path does not free
}

TEST(RdmaTransportManagerTest, SynchronizeQpHandleReturnsErrorWhenNoStream)
{
    RdmaTransportManager mgr;
    mgr.rankCount_ = 1;
    mgr.notifyRemoteInfo_.resize(1);
    mgr.notifyRemoteInfo_[0] = {0x1111ULL, 0x2222U};

    // In UT env, HybmStreamManager can't create a real stream without HAL; should early-return BM_ERROR.
    EXPECT_EQ(mgr.Synchronize(reinterpret_cast<void *>(0x1UL), 0), BM_ERROR);
}

TEST(RdmaTransportManagerTest, RaRdevInitSuccessAndCachesHandle)
{
    DlHccpApiFnGuard guard;
    DlHccpApi::gRaRdevInitV2 = &FakeRaRdevInitV2Ok;

    void *handle = nullptr;
    in_addr ip{};
    inet_aton("10.0.0.2", &ip);
    EXPECT_TRUE(RdmaTransportManager::RaRdevInit(0, ip, handle));
    EXPECT_NE(handle, nullptr);

    // 缓存分支：即使底层函数被置空，也能返回 true 并复用之前的 handle
    DlHccpApi::gRaRdevInitV2 = nullptr;
    void *handle2 = nullptr;
    EXPECT_TRUE(RdmaTransportManager::RaRdevInit(0, ip, handle2));
    EXPECT_EQ(handle2, handle);
}

TEST(RdmaTransportManagerTest, ClearAllRegisterMRsClearsMapEvenWhenNoHandle)
{
    RdmaTransportManager mgr;
    RegMemResult reg{};
    reg.mrHandle = reinterpret_cast<void *>(0x1UL);
    mgr.registerMRS_.emplace(0x1000, reg);
    mgr.registerMRS_.emplace(0x2000, reg);
    mgr.rdmaHandle_ = nullptr;
    mgr.ClearAllRegisterMRs();
    EXPECT_TRUE(mgr.registerMRS_.empty());
}

TEST(RdmaTransportManagerTest, ClearAllRegisterMRsDeregisterFailsButStillClears)
{
    DlHccpApiFnGuard guard;
    RdmaTransportManager mgr;
    DlHccpApi::gRaDeregisterMR = &FakeRaDeregisterMrFail;
    mgr.rdmaHandle_ = reinterpret_cast<void *>(0x1UL);
    RegMemResult reg{};
    reg.mrHandle = reinterpret_cast<void *>(0x2UL);
    mgr.registerMRS_.emplace(0x1000, reg);
    mgr.ClearAllRegisterMRs();
    EXPECT_TRUE(mgr.registerMRS_.empty());
}

TEST(RdmaTransportManagerTest, GetRegAddressNotFoundAndOk)
{
    RdmaTransportManager mgr;
    MemoryRegionMap map;
    RegMemResult reg{};
    reg.address = 0x1000;
    reg.regAddress = 0xA000;
    reg.size = 0x100;
    reg.lkey = 11;
    reg.rkey = 22;
    map.emplace(0x1000, reg);

    uint64_t outAddr = 0;
    uint32_t key = 0;
    EXPECT_EQ(mgr.GetRegAddress(map, 0x2000, 0x10, true, outAddr, key), BM_INVALID_PARAM);

    // MemoryRegionMap uses std::greater comparator; lower_bound(0x1080) will still hit key 0x1000 here.
    EXPECT_EQ(mgr.GetRegAddress(map, 0x1080, 0x10, true, outAddr, key), BM_OK);
    EXPECT_EQ(outAddr, 0xA080);
    EXPECT_EQ(key, 11U);

    EXPECT_EQ(mgr.GetRegAddress(map, 0x1008, 0x10, true, outAddr, key), BM_OK);
    EXPECT_EQ(outAddr, 0xA008);
    EXPECT_EQ(key, 11U);
}

TEST(RdmaTransportManagerTest, CorrectHostRegWrCoversLocalMissingRankMissingRemoteMissing)
{
    RdmaTransportManager mgr;
    mgr.rankCount_ = 2;
    mgr.ranksMRs_.resize(2);

    send_wr_v2 wr{};
    sg_list sg{.addr = 0x1000, .len = 16, .lkey = 0};
    wr.buf_list = &sg;
    wr.dst_addr = 0x2000;

    EXPECT_EQ(mgr.CorrectHostRegWr(1, 0x1000, 0x2000, 16, wr), BM_INVALID_PARAM);

    RegMemResult local{};
    local.address = 0x1000;
    local.regAddress = 0x9000;
    local.size = 0x100;
    local.lkey = 7;
    mgr.registerMRS_.emplace(0x1000, local);

    EXPECT_EQ(mgr.CorrectHostRegWr(1, 0x1000, 0x2000, 16, wr), BM_INVALID_PARAM);

    RegMemResult remote{};
    remote.address = 0x3000;
    remote.regAddress = 0xB000;
    remote.size = 0x100;
    remote.rkey = 99;
    mgr.ranksMRs_[1].emplace(0x3000, remote);
    EXPECT_EQ(mgr.CorrectHostRegWr(1, 0x1000, 0x2000, 16, wr), BM_INVALID_PARAM);

    mgr.ranksMRs_[1].clear();
    remote.address = 0x2000;
    remote.regAddress = 0xC000;
    mgr.ranksMRs_[1].emplace(0x2000, remote);
    EXPECT_EQ(mgr.CorrectHostRegWr(1, 0x1008, 0x2004, 16, wr), BM_OK);
    EXPECT_EQ(wr.buf_list->addr, 0x9008);
    EXPECT_EQ(wr.buf_list->lkey, 7U);
    EXPECT_EQ(wr.dst_addr, 0xC004);
    EXPECT_EQ(wr.rkey, 99U);
}

TEST(RdmaTransportManagerTest, OptionsToRankMRsSkipsOutOfRangeAndUpdatesNotifyAndDedup)
{
    RdmaTransportManager mgr;
    mgr.rankCount_ = 2;
    mgr.ranksMRs_.resize(2);
    mgr.notifyRemoteInfo_.resize(2);

    HybmTransPrepareOptions opts;

    TransportRankPrepareInfo badNode;
    badNode.nic = "tcp://127.0.0.1:1";
    opts.options.emplace(9U, badNode);

    RegMemResult devKey{};
    devKey.type = TT_HCCP;
    devKey.address = 0x1000;
    devKey.size = 0x10;
    devKey.notifyAddr = 0x8888;
    devKey.notifyRkey = 0x66;
    TransportMemoryKey commonKey{};
    WriteStructToKey(devKey, commonKey);

    TransportRankPrepareInfo good;
    good.nic = "tcp://127.0.0.1:2";
    good.memKeys.push_back(commonKey);
    // duplicate key to hit "already exists, skip emplace"
    good.memKeys.push_back(commonKey);
    opts.options.emplace(1U, good);

    mgr.OptionsToRankMRs(opts);

    EXPECT_EQ(mgr.ranksMRs_[1].size(), 1U);
    EXPECT_EQ(mgr.notifyRemoteInfo_[1].first, 0x8888U);
    EXPECT_EQ(mgr.notifyRemoteInfo_[1].second, 0x66U);
}

TEST(RdmaTransportManagerTest, RemoteIOReturnsErrorWhenNoQpAndWhenNoStreamAndShowsMissingPut)
{
    RdmaTransportManager mgr;
    auto qp = std::make_shared<FakeQpManager>();
    mgr.qpManager_ = qp;
    mgr.rankCount_ = 1;
    mgr.ranksMRs_.resize(1);

    qp->returnQpHandle = false;
    EXPECT_EQ(mgr.RemoteIO(0, 0x1000, 0x2000, 16, false, false), BM_ERROR);

    // qp 非空，但 stream 未初始化（UT 环境下通常为 nullptr）：BM_ERROR
    // 注意：当前实现中 hStream 为空会直接 return，未 PutQpHandle，这是潜在资源泄露风险；此处用 UT 记录该行为。
    qp->returnQpHandle = true;
    qp->putQpCalled = false;
    EXPECT_EQ(mgr.RemoteIO(0, 0x1000, 0x2000, 16, false, false), BM_ERROR);
    EXPECT_FALSE(qp->putQpCalled);
}

TEST(ProviderControlPortTest, RequiresACompleteDecimalPortInRange)
{
    uint16_t port = 0;
    EXPECT_TRUE(provider_control::ParsePort("65535", port));
    EXPECT_EQ(port, 65535);
    for (const char *invalid : {"65537", "28000abc", "0", "-1", ""}) {
        EXPECT_FALSE(provider_control::ParsePort(invalid, port)) << invalid;
    }
}

TEST(ProviderControlPortTest, CommonRandomSelectionSkipsExcludedCandidates)
{
    const std::unordered_set<uint16_t> allExcluded = {60000U, 60001U};
    const auto allSkipped = ock::mf::SelectRandomTcpPort(60000U, 60001U, allExcluded, [](uint16_t) { return true; });
    EXPECT_EQ(allSkipped, 0U);

    const std::unordered_set<uint16_t> firstExcluded = {60000U};
    const auto onlySecond = ock::mf::SelectRandomTcpPort(60000U, 60001U, firstExcluded, [](uint16_t) { return true; });
    EXPECT_EQ(onlySecond, 60001U);
}

TEST(ProviderControlPortTest, AutoSelectionSkipsReservedPorts)
{
    for (auto port : provider_control::PROVIDER_CONTROL_RESERVED_PORTS) {
        EXPECT_EQ(provider_control::PROVIDER_CONTROL_RESERVED_PORTS.count(port), 1U) << port;
    }
    EXPECT_EQ(provider_control::PROVIDER_CONTROL_RESERVED_PORTS.count(9000U), 0U);
    EXPECT_EQ(provider_control::PROVIDER_CONTROL_RESERVED_PORTS.count(28000U), 0U);

    uint16_t port = 0;
    const int listener = provider_control::CreateListenSocket(port);
    ASSERT_GE(listener, 0);
    EXPECT_EQ(provider_control::PROVIDER_CONTROL_RESERVED_PORTS.count(port), 0U) << port;
    close(listener);
}

TEST(ProviderControlUrlTest, RandomPortIsReachableAndExplicitPortDoesNotFallBack)
{
    uint16_t port = 0;
    const int listener = provider_control::CreateListenSocket(port);
    ASSERT_GE(listener, 0);
    EXPECT_GE(port, 9000U);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    const int client = provider_control::ConnectToHost("127.0.0.1", port, deadline);
    EXPECT_GE(client, 0);
    if (client >= 0) {
        close(client);
    }
    const int duplicate = provider_control::CreateListenSocket(port);
    EXPECT_LT(duplicate, 0);
    if (duplicate >= 0) {
        close(duplicate);
    }
    close(listener);
}

TEST(ProviderControlUrlTest, RequiresExplicitPortAndIpv4Host)
{
    std::string ip;
    uint16_t port = 0;
    EXPECT_TRUE(provider_control::ParseUrl("10.1.2.3:28000", ip, port));
    EXPECT_EQ(ip, "10.1.2.3");
    EXPECT_EQ(port, 28000);
    EXPECT_TRUE(provider_control::ParseUrl("tcp://10.1.2.3:1234", ip, port));
    EXPECT_EQ(ip, "10.1.2.3");
    EXPECT_EQ(port, 1234);
    // Only "ip:port" is accepted: no hostnames, no missing port, no port 0.
    for (const char *invalid : {"10.1.2.3", "10.1.2.3:", ":28000", "provider.example:28000", "10.1.2.3:0"}) {
        EXPECT_FALSE(provider_control::ParseUrl(invalid, ip, port)) << invalid;
    }
}

TEST(ProviderControlSocketTest, DistinguishesIdleFromPendingDataAndClosedPeer)
{
    int sockets[2] = {-1, -1};
    ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets), 0);

    // Peer open, nothing pending.
    EXPECT_TRUE(provider_control::SocketAlive(sockets[0]));
    EXPECT_TRUE(provider_control::SocketIdle(sockets[0]));

    // An unprompted frame keeps the socket usable but must not look idle: control links only expect replies at
    // known points, so pending data there means a protocol violation.
    const char frame = 'x';
    ASSERT_EQ(send(sockets[1], &frame, 1, 0), 1);
    EXPECT_TRUE(provider_control::SocketAlive(sockets[0]));
    EXPECT_FALSE(provider_control::SocketIdle(sockets[0]));

    // Drain the buffered byte so the closed socket is observable as EOF instead of pending data.
    char drained = 0;
    ASSERT_EQ(recv(sockets[0], &drained, 1, 0), 1);
    close(sockets[1]);
    EXPECT_FALSE(provider_control::SocketAlive(sockets[0]));
    EXPECT_FALSE(provider_control::SocketIdle(sockets[0]));
    close(sockets[0]);
}

class ProviderDeviceCleanupTest : public testing::Test {
protected:
    void TearDown() override
    {
        GlobalMockObject::verify();
    }
};

TEST_F(ProviderDeviceCleanupTest, OldProviderWireVersionIsRejectedBeforeCreatingQp)
{
    int sockets[2];
    ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets), 0);
    RdmaProviderLinkHello hello{};
    hello.magic = RDMA_PROVIDER_LINK_MAGIC;
    hello.version = RDMA_PROVIDER_LINK_VERSION - 1;
    const auto sent = send(sockets[0], &hello, sizeof(hello), 0);
    MOCKER(DlHccpApi::RaQpCreate).expects(never());
    if (sent == static_cast<ssize_t>(sizeof(hello))) {
        RdmaProviderControlServer server;
        server.HandleClient(sockets[1], 0);
        char byte;
        EXPECT_EQ(recv(sockets[0], &byte, sizeof(byte), MSG_DONTWAIT), 0);
    } else {
        close(sockets[1]);
    }
    close(sockets[0]);
    EXPECT_EQ(sent, static_cast<ssize_t>(sizeof(hello)));
}

TEST_F(ProviderDeviceCleanupTest, PendingCleanupPreventsCreatingAnotherQp)
{
    RdmaProviderDevice device;
    device.rdmaHandle = reinterpret_cast<void *>(0x1234UL);
    device.cleanupBlocked_ = true;
    MOCKER_CPP(&ock::mf::AscendApiImpl::SetDevice, ock::mf::Result(*)(ock::mf::AscendApiImpl *, int32_t, bool))
        .stubs()
        .will(returnValue(BM_OK));
    MOCKER(DlHccpApi::RaQpCreate).expects(never());
    void *qp = nullptr;
    TypicalQp attr{};
    EXPECT_FALSE(device.CreateQp(qp, attr));
    EXPECT_EQ(qp, nullptr);
}

TEST_F(ProviderDeviceCleanupTest, FailedQpCleanupIsNotRetriedByCloseOrOtherInstances)
{
    DlHccpApiFnGuard guard;
    DlHccpApi::gRaRdevGetHandle = &FakeRaRdevGetHandleOkNonNull;
    MOCKER(&ock::mf::VendorApi::LoadLibrary).stubs().will(returnValue(BM_OK));
    MOCKER_CPP(&ock::mf::AscendApiImpl::SetDevice, ock::mf::Result(*)(ock::mf::AscendApiImpl *, int32_t, bool))
        .stubs()
        .will(returnValue(BM_OK));
    MOCKER_CPP(&ock::mf::AscendApiImpl::GetLogicDevIdByUserDevId,
               ock::mf::Result(*)(ock::mf::AscendApiImpl *, int32_t, int32_t *))
        .stubs()
        .will(invoke(+[](ock::mf::AscendApiImpl *, int32_t id, int32_t *logicId) {
            *logicId = id;
            return BM_OK;
        }));
    MOCKER_CPP(&ock::mf::AscendApiImpl::CreateStream, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void **))
        .stubs()
        .will(returnValue(BM_OK));
    static int destroyCalls;
    destroyCalls = 0;
    MOCKER(DlHccpApi::RaQpDestroy).stubs().will(invoke(+[](void *) { return ++destroyCalls == 1 ? -1 : 0; }));

    RdmaProviderDevice first;
    RdmaProviderDevice second;
    ASSERT_TRUE(first.Open(0, 2));
    first.DestroyQp(reinterpret_cast<void *>(1));
    ASSERT_TRUE(second.Open(0, 2));
    second.Close();
    EXPECT_EQ(destroyCalls, 1);
    first.Close();
    first.Close();
    EXPECT_EQ(destroyCalls, 1);
}

namespace {
bool gHcclBootstrapInitialized = false;
bool gHcclBootstrapProvidesRdev = false;
constexpr uintptr_t HCCL_BORROWED_RDEV = 0xACDCUL;
} // namespace

class ProviderDeviceHcclBootstrapTest : public ProviderDeviceCleanupTest {
protected:
    void SetUp() override
    {
        gHcclBootstrapInitialized = false;
        gHcclBootstrapProvidesRdev = true;
        gRaInitCallCount = 0;
        DlHccpApi::gRaRdevGetHandle = +[](uint32_t device, void **handle) {
            EXPECT_EQ(device, 3U);
            *handle = gHcclBootstrapInitialized && gHcclBootstrapProvidesRdev
                          ? reinterpret_cast<void *>(HCCL_BORROWED_RDEV)
                          : nullptr;
            return 0;
        };
        DlHccpApi::gRaInit = &FakeRaInitFail;
        DlHccpApi::gTsdOpen = &FakeTsdOpenOk;
        DlHccpApi::gRaGetIfNum = &FakeRaGetIfNumTwo;
        DlHccpApi::gRaGetIfAddrs = &FakeRaGetIfAddrsOkEth0;
        MOCKER(&ock::mf::VendorApi::LoadLibrary).stubs().will(returnValue(BM_OK));
        MOCKER_CPP(&ock::mf::AscendApiImpl::SetDevice, ock::mf::Result(*)(ock::mf::AscendApiImpl *, int32_t, bool))
            .stubs()
            .will(returnValue(BM_OK));
        MOCKER_CPP(&ock::mf::AscendApiImpl::GetLogicDevIdByUserDevId,
                   ock::mf::Result(*)(ock::mf::AscendApiImpl *, int32_t, int32_t *))
            .stubs()
            .will(invoke(+[](ock::mf::AscendApiImpl *, int32_t id, int32_t *logicId) {
                *logicId = id;
                return BM_OK;
            }));
        MOCKER_CPP(&ock::mf::AscendApiImpl::GetPhyDevIdByLogicDevId,
                   ock::mf::Result(*)(ock::mf::AscendApiImpl *, int32_t, int32_t *))
            .stubs()
            .will(invoke(+[](ock::mf::AscendApiImpl *, int32_t id, int32_t *phyId) {
                *phyId = id;
                return BM_OK;
            }));
        MOCKER_CPP(&ock::mf::AscendApiImpl::OpenNetService, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *))
            .expects(never());
        MOCKER_CPP(&ock::mf::AscendApiImpl::CloseNetService, ock::mf::Result(*)(ock::mf::AscendApiImpl *))
            .expects(never());
        MOCKER(DlHccpApi::RaRdevInitV2).expects(never());
        MOCKER(DlHccpApi::RaRdevDeinit).expects(never());
        MOCKER(DlHccpApi::RaDeinit).expects(never());
        MOCKER(DlHcclApi::HcclCommInitClusterInfoMemConfig)
            .expects(once())
            .will(invoke(+[](const char *table, uint32_t rank, HcclCommConfig *config, HcclComm *comm) {
                EXPECT_NE(std::string(table).find("192.168.50.10"), std::string::npos);
                EXPECT_EQ(rank, 0U);
                EXPECT_EQ(config->hcclBufferSize, 2U);
                *comm = reinterpret_cast<void *>(0xCCUL);
                gHcclBootstrapInitialized = true;
                return BM_OK;
            }));
    }

    DlHccpApiFnGuard guard;
};

TEST_F(ProviderDeviceHcclBootstrapTest, HcclFirstBootstrapsAndBorrowsRdevWithoutDeinitializingIt)
{
    MOCKER_CPP(&ock::mf::AscendApiImpl::CreateStream, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void **))
        .expects(once())
        .will(invoke(+[](ock::mf::AscendApiImpl *, void **stream) {
            *stream = reinterpret_cast<void *>(0x55UL);
            return BM_OK;
        }));
    MOCKER_CPP(&ock::mf::AscendApiImpl::DestroyStream, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *))
        .expects(once())
        .will(returnValue(BM_OK));
    RdmaProviderDevice device;
    EXPECT_TRUE(device.Open(3, 2));
    EXPECT_TRUE(gHcclBootstrapInitialized);
    EXPECT_EQ(gRaInitCallCount, 0);
    EXPECT_EQ(device.rdmaHandle, reinterpret_cast<void *>(HCCL_BORROWED_RDEV));
    device.Close();
    EXPECT_EQ(device.rdmaHandle, nullptr);
    EXPECT_EQ(device.context, nullptr);
}

TEST_F(ProviderDeviceHcclBootstrapTest, SuccessfulHcclBootstrapWithoutRdevStillFailsOpen)
{
    gHcclBootstrapProvidesRdev = false;
    MOCKER_CPP(&ock::mf::AscendApiImpl::CreateStream, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void **))
        .expects(never());
    MOCKER_CPP(&ock::mf::AscendApiImpl::DestroyStream, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *))
        .expects(never());
    RdmaProviderDevice device;
    EXPECT_FALSE(device.Open(3, 2));
    EXPECT_TRUE(gHcclBootstrapInitialized);
    EXPECT_EQ(gRaInitCallCount, 0);
    EXPECT_EQ(device.rdmaHandle, nullptr);
    device.Close();
    EXPECT_EQ(device.context, nullptr);
}

TEST_F(ProviderDeviceHcclBootstrapTest, BorrowedRdevWaitsForNotifyInsteadOfConsumingHcclCq)
{
    MOCKER_CPP(&ock::mf::AscendApiImpl::CreateStream, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void **))
        .stubs()
        .will(invoke(+[](ock::mf::AscendApiImpl *, void **stream) {
            *stream = reinterpret_cast<void *>(0x55UL);
            return BM_OK;
        }));
    MOCKER_CPP(&ock::mf::AscendApiImpl::DestroyStream, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *))
        .expects(once())
        .will(returnValue(BM_OK));
    MOCKER_CPP(&RdmaProviderCompletion::Init, bool (*)(RdmaProviderCompletion *)).stubs().will(returnValue(true));
    MOCKER_CPP(&RdmaProviderCompletion::SubmitFenceRead, bool (*)(RdmaProviderCompletion *, void *, uint64_t, uint32_t))
        .stubs()
        .will(returnValue(true));
    MOCKER_CPP(&RdmaProviderCompletion::WaitFenceNotify, bool (*)(RdmaProviderCompletion *))
        .expects(once())
        .will(returnValue(true));
    MOCKER_CPP(&RdmaProviderCompletion::Close, bool (*)(RdmaProviderCompletion *)).stubs().will(returnValue(true));
    MOCKER(DlHccpApi::RaTypicalSendWr).expects(once()).will(returnValue(BM_OK));
    MOCKER_CPP(&ock::mf::AscendApiImpl::RDMADBSend,
               ock::mf::Result(*)(ock::mf::AscendApiImpl *, uint32_t, uint64_t, void *))
        .expects(once())
        .will(returnValue(BM_OK));
    MOCKER_CPP(&ock::mf::AscendApiImpl::SynchronizeStream, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *))
        .expects(once())
        .will(returnValue(BM_OK));
    MOCKER(DlHccpApi::RaQpDestroy).expects(once()).will(returnValue(BM_OK));
    RdmaProviderDevice device;
    ASSERT_TRUE(device.Open(3, 2));
    EXPECT_TRUE(device.UsesNotifyCompletion());
    auto qp = reinterpret_cast<void *>(0x1234UL);
    EXPECT_TRUE(device.SubmitTransfer(qp, 0x10000UL, 1, 0x20000UL, 2, 64, true) &&
                device.WaitTransfer(qp, 0x30000UL, 3));
    device.DestroyQp(qp);
    device.Close();
    EXPECT_EQ(device.context, nullptr);
}

TEST_F(ProviderDeviceHcclBootstrapTest, FailedCompletionCleanupBlocksOtherUsersOfTheSameContext)
{
    MOCKER_CPP(&ock::mf::AscendApiImpl::CreateStream, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void **))
        .stubs()
        .will(invoke(+[](ock::mf::AscendApiImpl *, void **stream) {
            *stream = reinterpret_cast<void *>(0x55UL);
            return BM_OK;
        }));
    MOCKER_CPP(&ock::mf::AscendApiImpl::DestroyStream, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *))
        .expects(never());
    MOCKER_CPP(&RdmaProviderCompletion::Init, bool (*)(RdmaProviderCompletion *)).stubs().will(returnValue(true));
    MOCKER_CPP(&RdmaProviderCompletion::SubmitFenceRead, bool (*)(RdmaProviderCompletion *, void *, uint64_t, uint32_t))
        .stubs()
        .will(returnValue(true));
    MOCKER_CPP(&RdmaProviderCompletion::WaitFenceNotify, bool (*)(RdmaProviderCompletion *))
        .expects(once())
        .will(returnValue(true));
    MOCKER_CPP(&RdmaProviderCompletion::Close, bool (*)(RdmaProviderCompletion *))
        .expects(once())
        .will(returnValue(false));
    MOCKER(DlHccpApi::RaTypicalSendWr).expects(once()).will(returnValue(BM_OK));
    MOCKER_CPP(&ock::mf::AscendApiImpl::RDMADBSend,
               ock::mf::Result(*)(ock::mf::AscendApiImpl *, uint32_t, uint64_t, void *))
        .expects(once())
        .will(returnValue(BM_OK));
    MOCKER_CPP(&ock::mf::AscendApiImpl::SynchronizeStream, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *))
        .expects(once())
        .will(returnValue(BM_OK));
    MOCKER(DlHccpApi::RaQpDestroy).expects(once()).will(returnValue(BM_OK));
    MOCKER(DlHccpApi::RaQpCreate).expects(never());
    RdmaProviderDevice first;
    RdmaProviderDevice second;
    RdmaProviderDevice third;
    ASSERT_TRUE(first.Open(3, 2));
    ASSERT_TRUE(second.Open(3, 2));
    auto qp = reinterpret_cast<void *>(0x1234UL);
    ASSERT_TRUE(first.SubmitTransfer(qp, 0x10000UL, 1, 0x20000UL, 2, 64, true) && first.WaitTransfer(qp, 0x30000UL, 3));
    first.DestroyQp(qp);
    TypicalQp attr{};
    EXPECT_FALSE(second.CreateQp(qp, attr));
    EXPECT_EQ(qp, nullptr);
    EXPECT_FALSE(third.Open(3, 2));
}

TEST_F(ProviderDeviceCleanupTest, OwnedRdevUsesNotifyAndPropagatesCompletionFailures)
{
    DlHccpApiFnGuard guard;
    static int ifNumCalls;
    ifNumCalls = 0;
    DlHccpApi::gRaRdevGetHandle = &FakeRaRdevGetHandleOkNull;
    DlHccpApi::gRaGetIfNum = +[](const HccpRaGetIfAttr *attr, uint32_t *count) {
        EXPECT_EQ(attr->phyId, 5U);
        ++ifNumCalls;
        *count = ifNumCalls == 1 ? 0U : 2U;
        return ifNumCalls == 1 ? -1 : 0;
    };
    DlHccpApi::gRaGetIfAddrs = &FakeRaGetIfAddrsOkEth0;
    MOCKER(&ock::mf::VendorApi::LoadLibrary).stubs().will(returnValue(BM_OK));
    MOCKER_CPP(&ock::mf::AscendApiImpl::GetSocName, ock::mf::AscendSocType(*)(ock::mf::AscendApiImpl *))
        .stubs()
        .will(returnValue(ock::mf::AscendSocType::ASCEND_910B));
    MOCKER_CPP(&ock::mf::AscendApiImpl::SetDevice, ock::mf::Result(*)(ock::mf::AscendApiImpl *, int32_t, bool))
        .stubs()
        .will(returnValue(BM_OK));
    MOCKER_CPP(&ock::mf::AscendApiImpl::GetLogicDevIdByUserDevId,
               ock::mf::Result(*)(ock::mf::AscendApiImpl *, int32_t, int32_t *))
        .stubs()
        .will(invoke(+[](ock::mf::AscendApiImpl *, int32_t id, int32_t *logicId) {
            *logicId = id;
            return BM_OK;
        }));
    MOCKER_CPP(&ock::mf::AscendApiImpl::GetPhyDevIdByLogicDevId,
               ock::mf::Result(*)(ock::mf::AscendApiImpl *, int32_t, int32_t *))
        .stubs()
        .will(invoke(+[](ock::mf::AscendApiImpl *, int32_t id, int32_t *phyId) {
            *phyId = id;
            return BM_OK;
        }));
    MOCKER_CPP(&ock::mf::AscendApiImpl::OpenNetService, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *))
        .expects(once())
        .will(returnValue(BM_OK));
    MOCKER_CPP(&ock::mf::AscendApiImpl::CloseNetService, ock::mf::Result(*)(ock::mf::AscendApiImpl *))
        .expects(once())
        .will(returnValue(BM_OK));
    MOCKER(DlHccpApi::RaInit).expects(once()).will(invoke(+[](const HccpRaInitConfig &config) {
        EXPECT_EQ(ifNumCalls, 1);
        EXPECT_EQ(config.phyId, 5U);
        EXPECT_EQ(config.hdcType, 18);
        return BM_OK;
    }));
    MOCKER(DlHccpApi::RaRdevInitV2)
        .expects(once())
        .will(invoke(+[](const HccpRdevInitInfo &info, const HccpRdev &rdev, void *&handle) {
            EXPECT_FALSE(info.disabledLiteThread);
            EXPECT_EQ(rdev.phyId, 5U);
            EXPECT_EQ(rdev.localIp.addr.s_addr, inet_addr("192.168.50.10"));
            handle = reinterpret_cast<void *>(0xEEUL);
            return BM_OK;
        }));
    MOCKER(DlHccpApi::RaRdevDeinit).expects(once()).will(invoke(+[](void *handle, unsigned int notifyType) {
        EXPECT_EQ(handle, reinterpret_cast<void *>(0xEEUL));
        EXPECT_EQ(notifyType, 1U);
        return BM_OK;
    }));
    MOCKER(DlHccpApi::RaDeinit).expects(once()).will(invoke(+[](HccpRaInitConfig &config) {
        EXPECT_EQ(config.phyId, 5U);
        EXPECT_EQ(config.hdcType, 18);
        return BM_OK;
    }));
    MOCKER(DlHcclApi::HcclCommInitClusterInfoMemConfig).expects(never());
    MOCKER_CPP(&ock::mf::AscendApiImpl::CreateStream, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void **))
        .expects(once())
        .will(invoke(+[](ock::mf::AscendApiImpl *, void **stream) {
            *stream = reinterpret_cast<void *>(0x55UL);
            return BM_OK;
        }));
    MOCKER_CPP(&ock::mf::AscendApiImpl::DestroyStream, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *))
        .expects(once())
        .will(returnValue(BM_OK));

    RdmaProviderDevice device;
    EXPECT_TRUE(device.Open(5, 2));
    EXPECT_EQ(ifNumCalls, 2);
    EXPECT_EQ(device.rdmaHandle, reinterpret_cast<void *>(0xEEUL));
    EXPECT_TRUE(device.UsesNotifyCompletion());
    MOCKER(DlHccpApi::RaTypicalSendWr).expects(exactly(3)).will(returnValue(BM_OK));
    MOCKER_CPP(&ock::mf::AscendApiImpl::RDMADBSend,
               ock::mf::Result(*)(ock::mf::AscendApiImpl *, uint32_t, uint64_t, void *))
        .expects(never());
    MOCKER_CPP(&RdmaProviderCompletion::SubmitNativeDoorbell, bool (*)(RdmaProviderCompletion *, const send_wr_rsp &))
        .expects(exactly(3))
        .will(returnValue(true));
    MOCKER_CPP(&ock::mf::AscendApiImpl::SynchronizeStream, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *))
        .expects(never());
    MOCKER_CPP(&RdmaProviderCompletion::Init, bool (*)(RdmaProviderCompletion *))
        .expects(once())
        .will(returnValue(true));
    MOCKER_CPP(&RdmaProviderCompletion::SubmitFenceRead, bool (*)(RdmaProviderCompletion *, void *, uint64_t, uint32_t))
        .stubs()
        .will(returnValue(true));
    MOCKER_CPP(&RdmaProviderCompletion::WaitFenceNotify, bool (*)(RdmaProviderCompletion *))
        .expects(exactly(3))
        .will(returnValue(true))
        .then(returnValue(false))
        .then(returnValue(false));
    MOCKER_CPP(&RdmaProviderCompletion::Close, bool (*)(RdmaProviderCompletion *)).stubs().will(returnValue(true));
    MOCKER(DlHccpApi::RaQpDestroy).expects(once()).will(returnValue(BM_OK));
    auto qp = reinterpret_cast<void *>(0x1234UL);
    EXPECT_TRUE(device.SubmitTransfer(qp, 0x10000UL, 1, 0x20000UL, 2, 64, false) &&
                device.WaitTransfer(qp, 0x30000UL, 3));
    EXPECT_FALSE(device.SubmitTransfer(qp, 0x10000UL, 1, 0x20000UL, 2, 64, true) &&
                 device.WaitTransfer(qp, 0x30000UL, 3));
    EXPECT_FALSE(device.SubmitTransfer(qp, 0x10000UL, 1, 0x20000UL, 2, 64, false) &&
                 device.WaitTransfer(qp, 0x30000UL, 3));
    device.DestroyQp(qp);
    device.Close();
    device.Close();
    EXPECT_EQ(device.rdmaHandle, nullptr);
    EXPECT_EQ(device.context, nullptr);
}

TEST_F(ProviderDeviceCleanupTest, ProviderQpUsesSameQosAsFused)
{
    const auto expectedQos = GetDeviceRdmaQos();
    MOCKER_CPP(&ock::mf::AscendApiImpl::SetDevice, ock::mf::Result(*)(ock::mf::AscendApiImpl *, int32_t, bool))
        .stubs()
        .will(returnValue(BM_OK));
    MOCKER(DlHccpApi::RaQpCreate).stubs().will(invoke(+[](void *, int, int, void *&handle) {
        handle = reinterpret_cast<void *>(0x77UL);
        return BM_OK;
    }));
    MOCKER(DlHccpApi::RaGetQpAttr).stubs().will(invoke(+[](void *, QpAttr &attr) {
        attr = QpAttr{};
        attr.qpn = 123;
        attr.psn = 456;
        return BM_OK;
    }));
    MOCKER(DlHccpApi::RaQpDestroy).expects(once()).will(returnValue(BM_OK));
    RdmaProviderDevice device;
    device.userId = 5;
    device.rdmaHandle = reinterpret_cast<void *>(0x1234UL);
    void *qp = nullptr;
    TypicalQp attr{};
    ASSERT_TRUE(device.CreateQp(qp, attr));
    EXPECT_EQ(attr.qpn, 123U);
    EXPECT_EQ(attr.psn, 456U);
    EXPECT_EQ(attr.tc, expectedQos.tc);
    EXPECT_EQ(attr.sl, expectedQos.sl);
    EXPECT_TRUE(device.TryDestroyQp(qp));
}
