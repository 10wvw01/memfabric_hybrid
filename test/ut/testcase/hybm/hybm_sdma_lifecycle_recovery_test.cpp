#include <gtest/gtest.h>
#include <mockcpp/mockcpp.hpp>
#include <array>
#include <vector>
#include <filesystem>
#include <sstream>
#include <condition_variable>
#include "dl_acl_api.h"
#include "hybm_common_include.h"
#include "hybm.h"
#include "hybm_gva.h"
#include "hybm_gva_version.h"
#include "hybm_ptracer.h"
#include "hybm_stream_manager.h"
#include "dl_api.h"
#include "dl_rt_api.h"
#include "smem_shm.h"
#define private public
#include "hybm_sdma_orchestrator.h"
#include "hybm_entity_default.h"
#include "hybm_entity_factory.h"
#include "smem_shm_entry.h"
#include "smem_shm_entry_manager.h"
#undef private

#if defined(__aarch64__)
#define HybmSdmaOrchEpoch LifecycleRecoveryKernelEpoch
#define HybmSdmaVerifyDeploy LifecycleRecoveryVerifyDeploy
#define halSqCqQuery LifecycleRecoveryQuery
#define halSqCqConfig LifecycleRecoveryConfig
#define drvMemSmmuQuery LifecycleRecoverySsid
#include "../../../../src/hybm/ops/hybm_kernel/hybm_sdma_orch_kernel.cc"
#undef HybmSdmaOrchEpoch
#undef HybmSdmaVerifyDeploy
#undef halSqCqQuery
#undef halSqCqConfig
#undef drvMemSmmuQuery
#endif

using namespace ock::mf;
#define MOCKER_CPP(api, TT) MOCKCPP_NS::mockAPI(#api, reinterpret_cast<TT>(api))
extern bool g_smemShmInited;
static int deviceSubmissions;
extern "C" int32_t LifecycleRecoveryQuery(uint32_t, void *) { return 1; }
extern "C" int32_t LifecycleRecoveryConfig(uint32_t, void *) { ++deviceSubmissions; return 0; }
extern "C" int32_t LifecycleRecoverySsid(uint32_t, uint32_t *ssid) { *ssid = 1; return 0; }

class SdmaLifecycleRecoveryTest : public testing::Test {
protected:
    void SetUp() override { GlobalMockObject::reset(); }
    void TearDown() override { GlobalMockObject::verify(); GlobalMockObject::reset(); }
};

#if defined(__aarch64__)
TEST_F(SdmaLifecycleRecoveryTest, FreshKernelQueryFailureAllowsResourceRecovery)
{
    alignas(64) std::array<uint8_t, 4096> workspace{};
    std::vector<uint64_t> pool(SMEM_SHM_SDMA_RESERVED / 8, 0);
    HybmSdmaOrchParam p{};
    p.resultAddr = reinterpret_cast<uint64_t>(workspace.data());
    p.resBase = reinterpret_cast<uint64_t>(pool.data());
    p.stopAddr = p.resultAddr + HYBM_SDMA_ORCH_WS_STOP_OFF;
    p.instance = 1;
    p.rankCount = 2;
    p.producerMask = 0xFF;
    p.stopTimeoutMs = 1000;
    p.hostLeaseMs = 10000;
    deviceSubmissions = 0;
    EXPECT_EQ(LifecycleRecoveryKernelEpoch(&p), 0U);
    auto result = *reinterpret_cast<HybmSdmaOrchResult *>(workspace.data());
    ASSERT_EQ(deviceSubmissions, 0);
    ASSERT_EQ(result.serviceState, SMEM_SHM_SDMA_FAILED);

    SdmaOrchestrator prep;
    alignas(64) std::array<uint8_t, 256> control{};
    prep.epochParam_ = p;
    prep.epochLaunched_ = true;
    prep.releaseConfirmed_ = false;
    prep.epochStream_ = reinterpret_cast<void *>(1);
    prep.controlHost_ = control.data();
    prep.workerDone_ = true;
    MOCKER(DlAclApi::AclrtSetCurrentContext).stubs().will(returnValue(BM_OK));
    MOCKER(DlAclApi::AclrtMemcpyAsync).stubs().will(returnValue(BM_OK));
    MOCKER(DlAclApi::AclrtSynchronizeStreamWithTimeout).stubs().will(returnValue(BM_OK));
    MOCKER(DlAclApi::AclrtDestroyStream).expects(once()).will(returnValue(BM_OK));
    MOCKER_CPP(&SdmaOrchestrator::ReadServiceResult,
               int32_t(*)(SdmaOrchestrator *, HybmSdmaOrchResult &))
        .stubs().with(any(), outBound(result)).will(returnValue(BM_OK));
    bool finished = false;
    EXPECT_EQ(prep.HandleServiceResult(result, finished), BM_ERROR);
    const auto stop = prep.StopEpoch();
    EXPECT_EQ(stop, BM_OK) << "Fresh startup failed before accepting requests; stream completion was confirmed";
    EXPECT_FALSE(prep.HasUnconfirmedResources());
}

#endif

TEST_F(SdmaLifecycleRecoveryTest, RollbackRetainsPoolAfterFailedEntityShutdown)
{
    auto &mgr = ock::smem::SmemShmEntryManager::Instance();
    mgr.inited_ = true;
    ock::smem::SmemShmEntryPtr entry;
    ASSERT_EQ(mgr.CreateEntryById(619, entry), ock::smem::SM_OK);
    auto engine = std::make_shared<MemEntityDefault>(619);
    engine->initialized_ = true;
    engine->orchAcquired_ = true;
    engine->hbmGva_ = reinterpret_cast<void *>(0x10000000);
    engine->options_.rankId = 0;
    engine->options_.maxHBMSize = 0x100000;
    engine->options_.deviceVASpace = 0x100000;
    auto &orch = SdmaOrchestrator::GetInstance();
    orch.boundReservation_ = 0x10001000;
    auto &factory = MemEntityFactory::Instance();
    hybm_entity_t handle = reinterpret_cast<hybm_entity_t>(engine.get());
    factory.engines_[619] = engine;
    factory.enginesFromAddress_[handle] = 619;
    entry->entity_ = handle;
    entry->slice_ = reinterpret_cast<hybm_mem_slice_t>(0x20000000);
    entry->gva_ = engine->hbmGva_;
    MOCKER(hybm_free_local_memory).stubs().will(returnValue(BM_TIMEOUT));
    MOCKER_CPP(&SdmaOrchestrator::StopEpoch, int32_t(*)(SdmaOrchestrator *))
        .stubs().will(returnValue(BM_TIMEOUT));
    entry->InitStepFreeSlice();
    entry->InitStepUnreserveMemory();
    entry->InitStepDestroyEntity();
    ASSERT_NE(factory.FindEngineByPtr(handle), nullptr);
    const auto remove = mgr.RemoveEntryByPtr(reinterpret_cast<uintptr_t>(entry.Get()));
    EXPECT_NE(remove, ock::smem::SM_OK);
    EXPECT_TRUE(mgr.HasEntries());
    entry->entity_ = nullptr;
    entry->slice_ = nullptr;
    entry->gva_ = nullptr;
    mgr.ptr2EntryMap_.clear();
    mgr.entryIdMap_.clear();
    mgr.inited_ = false;
    engine->initialized_ = false;
    engine->orchAcquired_ = false;
    engine->hbmGva_ = nullptr;
    orch.boundReservation_ = 0;
    factory.RemoveEngine(handle);
}

static int stopCalls;
static int StopOnceFails(SdmaOrchestrator *)
{
    return ++stopCalls == 1 ? BM_TIMEOUT : BM_OK;
}

TEST_F(SdmaLifecycleRecoveryTest, GlobalUninitRetriesAfterBackendRetainsService)
{
    ASSERT_FALSE(HybmHasInited());
    MOCKER(HalGvaPrecheck).stubs().will(returnValue(BM_OK));
    MOCKER_CPP(DlApi::LoadLibrary, int32_t(*)(const std::string &, uint32_t))
        .stubs().will(returnValue(BM_OK));
    MOCKER(ptracer_init).stubs().will(returnValue(BM_OK));
    MOCKER_CPP(hybm_init_hbm_gva, int32_t(*)(uint16_t, uint64_t, uint64_t &))
        .stubs().will(returnValue(BM_OK));
    MOCKER(ptracer_uninit).stubs();
    MOCKER(HybmStreamManager::DestroyAllThreadHybmStream).stubs();
    MOCKER(DlApi::CleanupLibrary).stubs();
    MOCKER(DlAclApi::GetAscendSocType).stubs().will(returnValue(AscendSocType::ASCEND_310P));
    MOCKER(DlAclApi::AclrtSetDevice).stubs().will(returnValue(BM_OK));
    MOCKER(DlRtApi::LoadLibrary).stubs().will(returnValue(BM_OK));
    MOCKER(DlAclApi::AclrtGetCurrentContext).stubs().will(invoke(+[](void **ctx) {
        *ctx = reinterpret_cast<void *>(1);
        return BM_OK;
    }));
    MOCKER(DlAclApi::AclrtSetCurrentContext).stubs().will(returnValue(BM_OK));
    MOCKER_CPP(&SdmaOrchestrator::InitOnce, int32_t(*)(SdmaOrchestrator *, uint16_t))
        .stubs().will(returnValue(BM_OK));
    auto &mgr = ock::smem::SmemShmEntryManager::Instance();
    mgr.inited_ = true;
    MOCKER_CPP(&ock::smem::SmemShmEntryManager::Destroy,
               void(*)(ock::smem::SmemShmEntryManager *)).stubs();
    ASSERT_EQ(hybm_init(0, HYBM_FLAG_INIT_SHMEM_META), BM_OK);
    g_smemShmInited = true;
    stopCalls = 0;
    MOCKER_CPP(&SdmaOrchestrator::StopEpoch, int32_t(*)(SdmaOrchestrator *))
        .stubs().will(invoke(StopOnceFails));
    smem_shm_uninit(0);
    EXPECT_TRUE(g_smemShmInited);
    smem_shm_uninit(0);
    EXPECT_FALSE(HybmHasInited());
    EXPECT_GE(stopCalls, 2);
    hybm_uninit();
    g_smemShmInited = false;
    mgr.inited_ = false;
}

#if defined(__aarch64__)
TEST_F(SdmaLifecycleRecoveryTest, StartupFailureRetainsPreviouslySubmittedTransfers)
{
    alignas(64) std::array<uint8_t, 4096> workspace{};
    std::vector<uint64_t> pool(SMEM_SHM_SDMA_RESERVED / 8, 0);
    HybmSdmaOrchParam p{};
    p.resultAddr = reinterpret_cast<uint64_t>(workspace.data());
    p.resBase = reinterpret_cast<uint64_t>(pool.data());
    storeCell(p.resBase + SMEM_SHM_SDMA_RS_REQ_HEAD, 1);
    EXPECT_EQ(LifecycleRecoveryKernelEpoch(&p), 0U);
    auto result = *reinterpret_cast<HybmSdmaOrchResult *>(workspace.data());
    EXPECT_EQ(result.releaseConfirmed, 0U);
}
#endif
