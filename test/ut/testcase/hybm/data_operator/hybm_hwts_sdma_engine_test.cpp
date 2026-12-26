/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 * You may use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#include <gtest/gtest.h>
#include <mockcpp/mockcpp.hpp>
#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

#include "hybm.h"
#include "hybm_common_include.h"
#define private public
#include "dl_acl_api.h"
#include "dl_hal_api.h"
#include "hybm_data_op_sdma.h"
#include "hybm_entity_default.h"
#undef private

#include "hybm_entity_factory.h"
#include "hybm_stream_manager.h"
#include "hybm_compose_data_op.h"
#include "hybm_data_op.h"
#include "hybm_data_op_factory.h"
#include "hybm_va_manager.h"
#include "hybm_vmm_based_segment.h"

namespace ock {
namespace mf {
namespace {
constexpr uint32_t LOCAL_RANK = 0U;
constexpr uint32_t PEER_RANK = 1U;
constexpr int32_t DEVICE_ID = 0;
constexpr int32_t ENTITY_ID = 1;
constexpr uint64_t DEVICE_GVA = 0x50000000UL;
constexpr size_t PAGE_BYTES = 4096UL;
constexpr size_t COPY_BYTES = 64UL;
constexpr uint64_t PEER_GVA = DEVICE_GVA + PAGE_BYTES;
constexpr size_t MARKER_WORDS = HwtsSdmaEngine::MARKER_STRIDE / sizeof(uint64_t);
constexpr size_t COMPLETED = HwtsSdmaEngine::MARKER_VALUES * MARKER_WORDS;
constexpr int32_t COPY_ERROR = 42;
constexpr auto H2D = HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE;
constexpr auto D2H = HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST;
constexpr auto D2D = HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE;
} // namespace

class HybmHwtsSdmaEngineTest : public testing::Test {
protected:
    void SetUp() override
    {
        GlobalMockObject::reset();
        ASSERT_EQ(hybm_init(DEVICE_ID, 0U), BM_OK);
        copy_ = DlAclApi::pAclrtMemcpy;
        asyncCopy_ = DlAclApi::pAclrtMemcpyAsync;
        sync_ = DlAclApi::pAclrtSynchronizeStream;
        DlAclApi::pAclrtMemcpy = [](void *dst, size_t, const void *src, size_t size, uint32_t) {
            std::memcpy(dst, src, size);
            return 0;
        };
        submit_ = DlHalApi::pHalMemCpyAsync;
        wait_ = DlHalApi::pHalMemCpyAsyncWaitFinish;
        ASSERT_NE(submit_, nullptr);
        ASSERT_NE(wait_, nullptr);
        async_.flags = ASYNC_COPY_FLAG;
        get_ = DlHalApi::pHalSqMemGet;
        send_ = DlHalApi::pHalSqMsgSend;
        op_.sdmaHwts_.emplace(LOCAL_RANK);
        ASSERT_EQ(op_.Initialize(), BM_OK);
    }

    void TearDown() override
    {
        if (op_.sdmaHwts_->markers_ == markers_) {
            // 故障用例可能留下未确认的完成标记，先恢复读取，再移除测试用的队列。
            DlHalApi::pHalMemCpyAsync = submit_;
            DlHalApi::pHalMemCpyAsyncWaitFinish = wait_;
            EXPECT_EQ(op_.WaitBeforeUnmap(), BM_OK);
            op_.sdmaHwts_->markers_ = nullptr;
            op_.sdmaHwts_->stream_ = nullptr;
        }
        op_.UnInitialize();
        auto &mgr = HybmVaManager::GetInstance();
        if (mgr.QueryAddr(DEVICE_GVA).inAllocGva) {
            mgr.RemoveOneVaInfo(DEVICE_GVA);
        }
        for (auto gva : {PEER_GVA, PEER_GVA + COPY_BYTES}) {
            if (mgr.QueryAddr(gva).inAllocGva) {
                mgr.RemoveOneVaInfo(gva);
            }
        }
        DlAclApi::pAclrtMemcpy = copy_;
        DlAclApi::pAclrtMemcpyAsync = asyncCopy_;
        DlAclApi::pAclrtSynchronizeStream = sync_;
        DlHalApi::pHalSqMemGet = get_;
        DlHalApi::pHalSqMsgSend = send_;
        DlHalApi::pHalMemCpyAsync = submit_;
        DlHalApi::pHalMemCpyAsyncWaitFinish = wait_;
        GlobalMockObject::verify();
        GlobalMockObject::reset();
        hybm_uninit();
    }

    void InstallHwtsQueue()
    {
        submissions_.clear();
        for (size_t i = 0; i < HwtsSdmaEngine::MARKER_VALUES; ++i) {
            markers_[i * MARKER_WORDS] = i;
        }
        op_.sdmaHwts_->stream_ = markers_;
        op_.sdmaHwts_->markers_ = markers_;
        DlHalApi::pHalSqMemGet = [](uint32_t, halSqMemGetInput *in, halSqMemGetOutput *out) {
            out->cmdCount = in->cmdCount;
            out->cmdPtr = commands_;
            return 0;
        };
        DlHalApi::pHalSqMsgSend = [](uint32_t, halSqMsgInfo *send) {
            EXPECT_EQ(send->reportCount, 0U);
            submissions_.push_back(send->cmdCount);
            for (uint32_t i = 0; i < send->cmdCount * 8; i += 8) {
                EXPECT_EQ(commands_[i] >> 48, 5U);
                EXPECT_EQ((commands_[i + 5] >> 16) & 0xff, 2U);
                std::memcpy(reinterpret_cast<void *>(commands_[i + 3]), reinterpret_cast<void *>(commands_[i + 2]),
                            commands_[i + 4]);
            }
            return 0;
        };
    }

    void InstallPeer(bool crossCard = false)
    {
        InstallHwtsQueue();
        auto &mgr = HybmVaManager::GetInstance();
        BaseAllocatedGvaInfo local{DEVICE_GVA, reinterpret_cast<uint64_t>(local_), 0, sizeof(local_),
                                   HYBM_MEM_TYPE_DEVICE};
        ASSERT_EQ(mgr.AddVaInfo(local, LOCAL_RANK), BM_OK);
        for (size_t offset : {0UL, COPY_BYTES}) {
            AllocatedGvaInfo info{
                {PEER_GVA + offset, reinterpret_cast<uint64_t>(peer_ + offset), 0, COPY_BYTES, HYBM_MEM_TYPE_DEVICE},
                LOCAL_RANK,
                PEER_RANK};
            info.crossCard = crossCard;
            ASSERT_EQ(mgr.AddVaInfo(info), BM_OK);
        }
    }

    uint8_t local_[2 * COPY_BYTES]{};
    uint8_t peer_[2 * COPY_BYTES]{};
    inline static uint64_t commands_[HwtsSdmaEngine::hwtsMaxCommands * 8]{};
    inline static std::vector<uint32_t> submissions_;
    uint64_t markers_[COMPLETED + MARKER_WORDS]{};
    HostDataOpSDMA op_;
    ExtOptions async_{};
    HalSqMemGetFunc get_{};
    HalSqMsgSendFunc send_{};
    HalMemCpyAsyncFunc submit_{};
    HalMemCpyAsyncWaitFinishFunc wait_{};
    aclrtMemcpyFunc copy_{};
    aclrtMemcpyAsyncFunc asyncCopy_{};
    aclrtSynchronizeStreamFunc sync_{};
};

TEST_F(HybmHwtsSdmaEngineTest, FactorySelectsSdmaFor310P)
{
    MOCKER(DlAclApi::GetAscendSocType).stubs().will(returnValue(ASCEND_310P));
    auto op = DataOperatorFactory::CreateSdmaDataOperator(LOCAL_RANK);
    auto sdma = dynamic_cast<HostDataOpSDMA *>(op.get());
    ASSERT_NE(sdma, nullptr);
    EXPECT_TRUE(sdma->sdmaHwts_.has_value());
}

TEST_F(HybmHwtsSdmaEngineTest, OtherSocTypesKeepSdmaBatchBehavior)
{
    MOCKER(DlAclApi::GetAscendSocType)
        .stubs()
        .will(returnValue(ASCEND_910B))
        .then(returnValue(ASCEND_910C))
        .then(returnValue(ASCEND_950));
    for (auto soc : {ASCEND_910B, ASCEND_910C, ASCEND_950}) {
        auto op = DataOperatorFactory::CreateSdmaDataOperator(LOCAL_RANK);
        auto sdma = dynamic_cast<HostDataOpSDMA *>(op.get());
        ASSERT_NE(sdma, nullptr);
        EXPECT_FALSE(sdma->sdmaHwts_.has_value()) << soc;
        EXPECT_EQ(sdma->WaitBeforeUnmap(), BM_OK) << soc;
        hybm_batch_copy_params empty{};
        EXPECT_EQ(sdma->BatchDataCopy(empty, H2D, {}), BM_OK) << soc;
        EXPECT_EQ(sdma->BatchDataCopy(empty, D2H, {}), BM_OK) << soc;
    }
}

TEST_F(HybmHwtsSdmaEngineTest, HwtsCopiesMappedDataAndAdvancesMarker)
{
    uint64_t data[]{17, 0};
    const auto dva = reinterpret_cast<uint64_t>(data);
    auto &mgr = HybmVaManager::GetInstance();
    ASSERT_EQ(mgr.AddVaInfo({{DEVICE_GVA, dva, 0, sizeof(data), HYBM_MEM_TYPE_DEVICE}, LOCAL_RANK}), BM_OK);
    InstallHwtsQueue();
    hybm_copy_params params{reinterpret_cast<void *>(DEVICE_GVA), reinterpret_cast<void *>(DEVICE_GVA + 8), 8};
    for (uint64_t i : {1U, 2U}) {
        ++data[0];
        ASSERT_EQ(op_.DataCopy(params, D2D, {}), BM_OK);
        EXPECT_EQ(data[1], data[0]);
        EXPECT_EQ(markers_[COMPLETED], i);
    }
    uint64_t local = 42;
    void *src = &local;
    void *dst = reinterpret_cast<void *>(DEVICE_GVA + 8);
    const uint64_t size = sizeof(local);
    hybm_batch_copy_params put{&src, &dst, &size, 1};
    hybm_batch_copy_params get{&dst, &src, &size, 1};
    ASSERT_EQ(op_.BatchDataCopy(put, HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE, {}), BM_OK);
    EXPECT_EQ(data[1], local);
    EXPECT_EQ(markers_[COMPLETED], 3U);
    ++data[1];
    ASSERT_EQ(op_.BatchDataCopy(get, HYBM_GLOBAL_DEVICE_TO_LOCAL_DEVICE, {}), BM_OK);
    EXPECT_EQ(local, data[1]);
    EXPECT_EQ(markers_[COMPLETED], 4U);
    // 发送阶段的相同错误码不能触发换流重试。
    DlHalApi::pHalSqMsgSend = [](uint32_t, halSqMsgInfo *) { return DlHalApi::HWTS_NO_SLOTS; };
    ++data[0];
    EXPECT_EQ(op_.DataCopy(params, D2D, {}), BM_ERROR);
    EXPECT_NE(data[1], data[0]);
    EXPECT_EQ(op_.DataCopy(params, D2D, {}), BM_ERROR);
    EXPECT_EQ(submissions_, (std::vector<uint32_t>{2, 2, 2, 2}));
}

TEST_F(HybmHwtsSdmaEngineTest, HwtsBatchSplitsAtCapacityAndPreservesDependencies)
{
    InstallHwtsQueue();
    constexpr uint32_t count = HwtsSdmaEngine::hwtsMaxCommands + 3;
    uint64_t data[count + 1]{73};
    const auto dva = reinterpret_cast<uint64_t>(data);
    auto &mgr = HybmVaManager::GetInstance();
    ASSERT_EQ(mgr.AddVaInfo({{DEVICE_GVA, dva, 0, sizeof(data), HYBM_MEM_TYPE_DEVICE}, LOCAL_RANK}), BM_OK);
    void *src[count], *dst[count];
    uint64_t sizes[count];
    for (uint32_t i = 0; i < count; ++i) {
        src[i] = reinterpret_cast<void *>(DEVICE_GVA + i * sizeof(uint64_t));
        dst[i] = reinterpret_cast<void *>(DEVICE_GVA + (i + 1) * sizeof(uint64_t));
        sizes[i] = sizeof(uint64_t);
    }
    hybm_batch_copy_params batch{src, dst, sizes, count};
    ASSERT_EQ(op_.BatchDataCopy(batch, D2D, {}), BM_OK);
    EXPECT_EQ(submissions_, (std::vector<uint32_t>{HwtsSdmaEngine::hwtsMaxCommands, 5}));
    EXPECT_EQ(data[count], data[0]);
    EXPECT_EQ(markers_[COMPLETED], 2U);
}

TEST_F(HybmHwtsSdmaEngineTest, HwtsMergesContiguousCopiesWithinEachSlice)
{
    InstallPeer();
    constexpr uint32_t count = 2U * COPY_BYTES;
    void *src[count], *dst[count];
    uint64_t sizes[count];
    for (uint32_t i = 0; i < count; ++i) {
        local_[i] = static_cast<uint8_t>(i + 1U);
        src[i] = reinterpret_cast<void *>(DEVICE_GVA + i);
        dst[i] = reinterpret_cast<void *>(PEER_GVA + i);
        sizes[i] = 1U;
    }
    hybm_batch_copy_params batch{src, dst, sizes, count};
    ASSERT_EQ(op_.BatchDataCopy(batch, D2D, {}), BM_OK);
    EXPECT_EQ(submissions_, (std::vector<uint32_t>{3U}));
    constexpr size_t lengthWord = 4U;
    constexpr size_t wordsPerSqe = 8U;
    EXPECT_EQ(commands_[lengthWord], COPY_BYTES);
    EXPECT_EQ(commands_[wordsPerSqe + lengthWord], COPY_BYTES);
    EXPECT_EQ(std::memcmp(local_, peer_, count), 0);
}

TEST_F(HybmHwtsSdmaEngineTest, HwtsDoesNotMergeAcrossGaps)
{
    InstallPeer();
    auto ptr = [](uint64_t va) { return reinterpret_cast<void *>(va); };
    void *src[]{ptr(DEVICE_GVA), ptr(DEVICE_GVA + 1U), ptr(DEVICE_GVA + 3U)};
    void *dst[]{ptr(PEER_GVA), ptr(PEER_GVA + 2U), ptr(PEER_GVA + 3U)};
    const uint64_t sizes[]{1U, 1U, 1U};
    hybm_batch_copy_params batch{src, dst, sizes, 3U};
    ASSERT_EQ(op_.BatchDataCopy(batch, D2D, {}), BM_OK);
    EXPECT_EQ(submissions_, (std::vector<uint32_t>{4U}));
}

TEST_F(HybmHwtsSdmaEngineTest, HwtsLimitsQueuedGroupsAndWrapsMarkers)
{
    InstallPeer();
    auto &engine = *op_.sdmaHwts_;
    hybm_copy_params params{reinterpret_cast<void *>(DEVICE_GVA), reinterpret_cast<void *>(PEER_GVA), COPY_BYTES};
    local_[0] = 1U;
    for (uint32_t i = 0; i < 3U * HwtsSdmaEngine::MARKER_VALUES; ++i) {
        ASSERT_EQ(op_.DataCopy(params, D2D, async_), BM_OK);
        EXPECT_EQ(engine.queuedGroups_, 1U + i % HwtsSdmaEngine::MAX_QUEUED_GROUPS);
        EXPECT_EQ(markers_[COMPLETED], (i + 1U) % HwtsSdmaEngine::MARKER_VALUES);
    }
    ASSERT_EQ(op_.Wait(0), BM_OK);
    EXPECT_EQ(engine.queuedGroups_, 0U);
    EXPECT_EQ(peer_[0], local_[0]);
}

TEST_F(HybmHwtsSdmaEngineTest, HwtsCrossCardWaitsBetweenGroups)
{
    InstallPeer(true);
    hybm_copy_params params{reinterpret_cast<void *>(DEVICE_GVA), reinterpret_cast<void *>(PEER_GVA), COPY_BYTES};
    ASSERT_EQ(op_.DataCopy(params, D2D, async_), BM_OK);
    EXPECT_EQ(op_.sdmaHwts_->queuedGroups_, 0U);
    DlHalApi::pHalMemCpyAsync = [](DVdeviceptr, size_t, DVdeviceptr, size_t, uint64_t *) { return COPY_ERROR; };
    EXPECT_EQ(op_.DataCopy(params, D2D, async_), COPY_ERROR);
    EXPECT_EQ(submissions_, (std::vector<uint32_t>{2U}));
}

TEST_F(HybmHwtsSdmaEngineTest, HwtsFailedSubmissionDrainsPreviousMarker)
{
    InstallPeer();
    auto &engine = *op_.sdmaHwts_;
    hybm_copy_params params{reinterpret_cast<void *>(DEVICE_GVA), reinterpret_cast<void *>(PEER_GVA), COPY_BYTES};
    ASSERT_EQ(op_.DataCopy(params, D2D, async_), BM_OK);
    DlHalApi::pHalSqMsgSend = [](uint32_t, halSqMsgInfo *) { return COPY_ERROR; };
    EXPECT_EQ(op_.DataCopy(params, D2D, async_), BM_ERROR);
    EXPECT_EQ(engine.expected_, markers_[COMPLETED]);
    EXPECT_EQ(engine.pending_, HwtsSdmaEngine::Pending::NONE);
    EXPECT_EQ(engine.queuedGroups_, 0U);
    EXPECT_EQ(op_.DataCopy(params, D2D, async_), BM_ERROR);
    EXPECT_EQ(submissions_, (std::vector<uint32_t>{2U}));
}

TEST_F(HybmHwtsSdmaEngineTest, HwtsFailedMarkerReadKeepsLastGroupUntilConfirmed)
{
    InstallPeer();
    auto &engine = *op_.sdmaHwts_;
    hybm_copy_params put{reinterpret_cast<void *>(DEVICE_GVA), reinterpret_cast<void *>(PEER_GVA), COPY_BYTES};
    ASSERT_EQ(op_.DataCopy(put, D2D, async_), BM_OK);
    ASSERT_EQ(op_.DataCopy(put, D2D, async_), BM_OK);
    const auto expected = engine.expected_;

    // 模拟标记读取已提交，但 HAL 等待失败并回收了本次读操作的句柄。
    DlHalApi::pHalMemCpyAsync = [](DVdeviceptr, size_t, DVdeviceptr, size_t, uint64_t *fd) {
        *fd = 0;
        return BM_OK;
    };
    DlHalApi::pHalMemCpyAsyncWaitFinish = [](uint64_t) { return COPY_ERROR; };
    EXPECT_EQ(op_.Wait(0), COPY_ERROR);
    EXPECT_EQ(op_.WaitBeforeUnmap(), COPY_ERROR);
    EXPECT_EQ(engine.pending_, HwtsSdmaEngine::Pending::HWTS);
    EXPECT_EQ(engine.queuedGroups_, 2U);
    EXPECT_EQ(engine.expected_, expected);
    EXPECT_EQ(op_.DataCopy(put, D2D, async_), BM_ERROR);

    DlHalApi::pHalMemCpyAsync = submit_;
    DlHalApi::pHalMemCpyAsyncWaitFinish = wait_;
    // HAL 恢复可读时可能仍是上一组的标记，不能据此释放当前组。
    markers_[COMPLETED] = expected - 1;
    EXPECT_EQ(op_.WaitBeforeUnmap(), BM_TIMEOUT);
    EXPECT_EQ(engine.pending_, HwtsSdmaEngine::Pending::HWTS);
    markers_[COMPLETED] = expected;
    EXPECT_EQ(op_.Wait(0), BM_OK);
    EXPECT_EQ(engine.pending_, HwtsSdmaEngine::Pending::NONE);
    EXPECT_EQ(engine.queuedGroups_, 0U);
    EXPECT_EQ(op_.DataCopy(put, D2D, async_), BM_ERROR);
    EXPECT_EQ(submissions_, (std::vector<uint32_t>{2U, 2U}));
}

TEST_F(HybmHwtsSdmaEngineTest, HwtsFailedWaitKeepsEntityAndMappingsUntilRetry)
{
    InstallPeer(true);
    hybm_copy_params put{reinterpret_cast<void *>(DEVICE_GVA), reinterpret_cast<void *>(PEER_GVA), COPY_BYTES};
    ASSERT_EQ(op_.DataCopy(put, D2D, async_), BM_OK);
    auto &factory = MemEntityFactory::Instance();
    auto entity = factory.GetOrCreateEngine(ENTITY_ID, 0);
    ASSERT_NE(entity, nullptr);
    entity->initialized_ = true;
    entity->hbmSegment_ = std::make_shared<HybmVmmBasedSegment>(MemSegmentOptions{}, ENTITY_ID);
    std::weak_ptr<MemSegment> segment = entity->hbmSegment_;
    entity->dataOperator_ = std::shared_ptr<DataOperator>(&op_, [](DataOperator *) {});
    DlHalApi::pHalMemCpyAsync = [](DVdeviceptr, size_t, DVdeviceptr, size_t, uint64_t *) { return COPY_ERROR; };

    EXPECT_EQ(op_.Wait(0), COPY_ERROR);
    EXPECT_EQ(entity->RemoveImported({PEER_RANK}), COPY_ERROR);
    EXPECT_EQ(entity->UnReserveMemorySpace(), COPY_ERROR);
    hybm_destroy_entity(entity.get(), 0);
    EXPECT_EQ(factory.FindEngineByPtr(entity.get()), entity);
    EXPECT_TRUE(entity->initialized_);
    EXPECT_EQ(entity->Initialize(&entity->options_), BM_ERROR);
    EXPECT_EQ(entity->dataOperator_.get(), &op_);
    EXPECT_FALSE(segment.expired());
    EXPECT_EQ(hybm_create_entity(ENTITY_ID, &entity->options_, 0), nullptr);
    EXPECT_EQ(factory.FindEngineByPtr(entity.get()), entity);

    DlHalApi::pHalMemCpyAsync = submit_;
    hybm_destroy_entity(entity.get(), 0);
    EXPECT_EQ(factory.FindEngineByPtr(entity.get()), nullptr);
    EXPECT_FALSE(entity->initialized_);
    EXPECT_EQ(entity->dataOperator_, nullptr);
    EXPECT_TRUE(segment.expired());
    EXPECT_EQ(submissions_, (std::vector<uint32_t>{2U}));
}

TEST_F(HybmHwtsSdmaEngineTest, FactoryShutdownChecksPendingMarkerOnce)
{
    InstallPeer();
    hybm_copy_params put{reinterpret_cast<void *>(DEVICE_GVA), reinterpret_cast<void *>(PEER_GVA), COPY_BYTES};
    ASSERT_EQ(op_.DataCopy(put, D2D, async_), BM_OK);
    static uint32_t reads;
    reads = 0;
    DlHalApi::pHalMemCpyAsync = [](DVdeviceptr, size_t, DVdeviceptr, size_t, uint64_t *) {
        ++reads;
        return COPY_ERROR;
    };

    // 保留实体引用，单独检查工厂析构时的等待次数。
    EngineImplPtr entity;
    {
        MemEntityFactory factory;
        entity = factory.GetOrCreateEngine(ENTITY_ID, 0);
        entity->initialized_ = true;
        entity->dataOperator_ = std::shared_ptr<DataOperator>(&op_, [](DataOperator *) {});
    }
    EXPECT_EQ(reads, 1U);
    EXPECT_TRUE(entity->IsReleasePending());
    DlHalApi::pHalMemCpyAsync = submit_;
    entity->UnInitialize();
    EXPECT_FALSE(entity->IsReleasePending());
}

TEST_F(HybmHwtsSdmaEngineTest, HwtsRecoveredEntityCanBeRecreatedOnFirstAttempt)
{
    hybm_options options{};
    options.bmType = HYBM_TYPE_HOST_INITIATE;
    options.memType = HYBM_MEM_TYPE_DEVICE;
    options.bmDataOpType = HYBM_DOP_TYPE_SDMA;
    options.rankCount = 2;
    options.rankId = LOCAL_RANK;
    options.devId = DEVICE_ID;
    options.role = HYBM_ROLE_PEER;
    options.maxHBMSize = options.deviceVASpace = 32UL * 1024 * 1024;
    options.scene = HYBM_SCENE_DEFAULT;

    auto &factory = MemEntityFactory::Instance();
    auto handle = hybm_create_entity(ENTITY_ID, &options, 0);
    auto entity = factory.FindEngineByPtr(handle);
    ASSERT_NE(entity, nullptr);
    InstallPeer();
    hybm_copy_params put{reinterpret_cast<void *>(DEVICE_GVA), reinterpret_cast<void *>(PEER_GVA), COPY_BYTES};
    ASSERT_EQ(op_.DataCopy(put, D2D, async_), BM_OK);
    entity->dataOperator_ = std::shared_ptr<DataOperator>(&op_, [](DataOperator *) {});
    std::weak_ptr<MemSegment> segment = entity->hbmSegment_;
    DlHalApi::pHalMemCpyAsync = [](DVdeviceptr, size_t, DVdeviceptr, size_t, uint64_t *) { return COPY_ERROR; };
    hybm_destroy_entity(handle, 0);
    EXPECT_EQ(hybm_create_entity(ENTITY_ID, &options, 0), nullptr);
    EXPECT_EQ(factory.FindEngineByPtr(handle), entity);
    EXPECT_FALSE(segment.expired());

    // BM 销毁后不再持有旧句柄，恢复时只能用原 ID 直接创建。
    DlHalApi::pHalMemCpyAsync = submit_;
    auto replacement = hybm_create_entity(ENTITY_ID, &options, 0);
    EXPECT_NE(replacement, nullptr);
    EXPECT_EQ(factory.FindEngineByPtr(handle), nullptr);
    EXPECT_TRUE(segment.expired());
    EXPECT_EQ(submissions_, (std::vector<uint32_t>{2U}));
    if (replacement != nullptr) {
        EXPECT_EQ(hybm_create_entity(ENTITY_ID, &options, 0), replacement);
        hybm_destroy_entity(replacement, 0);
    }
}

TEST_F(HybmHwtsSdmaEngineTest, HwtsTimeoutDefersQueueReleaseUntilMarkerIsReadable)
{
    InstallPeer();
    hybm_copy_params put{reinterpret_cast<void *>(DEVICE_GVA), reinterpret_cast<void *>(PEER_GVA), COPY_BYTES};
    ASSERT_EQ(op_.DataCopy(put, D2D, async_), BM_OK);
    auto &engine = *op_.sdmaHwts_;
    auto destroy = DlAclApi::pAclrtDestroyStream;
    auto freeMarker = DlAclApi::pAclrtFree;
    static uint32_t destroyed;
    static uint32_t freed;
    destroyed = 0;
    freed = 0;
    DlAclApi::pAclrtDestroyStream = [](void *) {
        ++destroyed;
        return 0;
    };
    DlAclApi::pAclrtFree = [](void *) {
        ++freed;
        return 0;
    };
    DlHalApi::pHalMemCpyAsync = [](DVdeviceptr, size_t, DVdeviceptr, size_t, uint64_t *) {
        return static_cast<int>(BM_TIMEOUT);
    };
    EXPECT_EQ(op_.Wait(0), BM_TIMEOUT);
    op_.UnInitialize();
    EXPECT_EQ(destroyed, 0U);
    EXPECT_EQ(freed, 0U);
    EXPECT_EQ(engine.markers_, markers_);
    EXPECT_EQ(engine.stream_, markers_);
    EXPECT_NE(op_.Initialize(), BM_OK);

    DlHalApi::pHalMemCpyAsync = submit_;
    op_.UnInitialize();
    op_.UnInitialize();
    EXPECT_EQ(destroyed, 1U);
    EXPECT_EQ(freed, 1U);
    EXPECT_EQ(op_.Initialize(), BM_OK);
    EXPECT_EQ(submissions_, (std::vector<uint32_t>{2U}));
    DlAclApi::pAclrtDestroyStream = destroy;
    DlAclApi::pAclrtFree = freeMarker;
}

TEST_F(HybmHwtsSdmaEngineTest, HwtsDirectionChangeWaitsForPreviousGroups)
{
    InstallPeer();
    hybm_copy_params put{reinterpret_cast<void *>(DEVICE_GVA), reinterpret_cast<void *>(PEER_GVA), COPY_BYTES};
    hybm_copy_params get{put.dest, put.src, COPY_BYTES};
    ASSERT_EQ(op_.DataCopy(put, D2D, async_), BM_OK);
    ASSERT_EQ(op_.DataCopy(put, D2D, async_), BM_OK);
    EXPECT_EQ(op_.sdmaHwts_->queuedGroups_, 2U);
    DlHalApi::pHalMemCpyAsync = [](DVdeviceptr, size_t, DVdeviceptr, size_t, uint64_t *) { return COPY_ERROR; };
    EXPECT_EQ(op_.DataCopy(get, D2D, async_), COPY_ERROR);
    EXPECT_EQ(submissions_, (std::vector<uint32_t>{2U, 2U}));
}

TEST_F(HybmHwtsSdmaEngineTest, HwtsFullQueueDoesNotSwitchStreamsAfterWaitFailure)
{
    InstallPeer();
    hybm_copy_params put{reinterpret_cast<void *>(DEVICE_GVA), reinterpret_cast<void *>(PEER_GVA), COPY_BYTES};
    ASSERT_EQ(op_.DataCopy(put, D2D, async_), BM_OK);
    DlHalApi::pHalSqMemGet = [](uint32_t, halSqMemGetInput *, halSqMemGetOutput *) { return DlHalApi::HWTS_NO_SLOTS; };
    DlHalApi::pHalMemCpyAsync = [](DVdeviceptr, size_t, DVdeviceptr, size_t, uint64_t *) { return COPY_ERROR; };
    EXPECT_EQ(op_.DataCopy(put, D2D, async_), BM_ERROR);
    EXPECT_EQ(op_.sdmaHwts_->stream_, markers_);
    EXPECT_TRUE(op_.sdmaHwts_->failed_);
    EXPECT_EQ(submissions_, (std::vector<uint32_t>{2U}));
}

TEST_F(HybmHwtsSdmaEngineTest, HwtsFlushesBeforeStagingAndInvalidItem)
{
    InstallHwtsQueue();
    uint64_t data[]{42, 0, 0, 0, 0};
    const auto dva = reinterpret_cast<uint64_t>(data);
    auto &mgr = HybmVaManager::GetInstance();
    ASSERT_EQ(mgr.AddVaInfo({{DEVICE_GVA, dva, 0, sizeof(data), HYBM_MEM_TYPE_DEVICE}, LOCAL_RANK}), BM_OK);
    auto gva = [](uint64_t i) { return reinterpret_cast<void *>(DEVICE_GVA + i * sizeof(uint64_t)); };
    // 第二项用未登记的设备地址走中转，拉取第一项的结果。无效项之后的数据不得提交。
    void *src[]{gva(0), gva(1), gva(2), nullptr, gva(0)};
    void *dst[]{gva(1), &data[2], gva(3), gva(4), gva(4)};
    const uint64_t sizes[]{8, 8, 8, 8, 8};
    hybm_batch_copy_params batch{src, dst, sizes, 5};
    EXPECT_EQ(op_.BatchDataCopy(batch, D2D, {}), BM_INVALID_PARAM);
    EXPECT_EQ(submissions_, (std::vector<uint32_t>{2, 2}));
    EXPECT_EQ(data[3], data[0]);
    EXPECT_EQ(data[4], 0U);
}

TEST_F(HybmHwtsSdmaEngineTest, HwtsWaitFailureBlocksReplay)
{
    InstallHwtsQueue();
    uint64_t data[]{17, 0, 0};
    const auto dva = reinterpret_cast<uint64_t>(data);
    auto &mgr = HybmVaManager::GetInstance();
    ASSERT_EQ(mgr.AddVaInfo({{DEVICE_GVA, dva, 0, sizeof(data), HYBM_MEM_TYPE_DEVICE}, LOCAL_RANK}), BM_OK);
    void *src[]{reinterpret_cast<void *>(DEVICE_GVA), reinterpret_cast<void *>(DEVICE_GVA + 8)};
    void *dst[]{src[1], reinterpret_cast<void *>(DEVICE_GVA + 16)};
    const uint64_t sizes[]{8, 8};
    hybm_batch_copy_params batch{src, dst, sizes, 2};
    // 同时模拟提交和等待，避免跳过桩函数对异步句柄的释放。
    DlHalApi::pHalMemCpyAsync = [](DVdeviceptr, size_t, DVdeviceptr, size_t, uint64_t *fd) {
        *fd = 0;
        return BM_OK;
    };
    DlHalApi::pHalMemCpyAsyncWaitFinish = [](uint64_t) { return COPY_ERROR; };
    EXPECT_NE(op_.BatchDataCopy(batch, D2D, {}), BM_OK);
    EXPECT_EQ(op_.BatchDataCopy(batch, D2D, {}), BM_ERROR);
    EXPECT_EQ(submissions_, (std::vector<uint32_t>{3}));
}

TEST_F(HybmHwtsSdmaEngineTest, HwtsRejectsPartialReservation)
{
    halSqMemGetInput in{};
    in.cmdCount = 2U;
    halSqMemGetOutput out{};
    DlHalApi::pHalSqMemGet = [](uint32_t, halSqMemGetInput *, halSqMemGetOutput *out) {
        out->cmdCount = 1U;
        out->cmdPtr = commands_;
        return 0;
    };
    DlHalApi::pHalSqMsgSend = [](uint32_t, halSqMsgInfo *) { return 0; };
    EXPECT_EQ(DlHalApi::HalSqMemGet(DEVICE_ID, in, out), BM_ERROR);
    DlHalApi::pHalSqMemGet = [](uint32_t, halSqMemGetInput *, halSqMemGetOutput *) {
        return DlHalApi::HWTS_NO_SLOTS;
    };
    EXPECT_EQ(DlHalApi::HalSqMemGet(DEVICE_ID, in, out), DlHalApi::HWTS_NO_SLOTS);
    DlHalApi::pHalSqMsgSend = nullptr;
    EXPECT_EQ(DlHalApi::HalSqMemGet(DEVICE_ID, in, out), BM_UNDER_API_UNLOAD);
    halSqMsgInfo send{};
    EXPECT_EQ(DlHalApi::HalSqMsgSend(DEVICE_ID, send), BM_UNDER_API_UNLOAD);
}

TEST_F(HybmHwtsSdmaEngineTest, MappedCrossCardD2DUsesHwtsAndMissingQueueUsesStaging)
{
    InstallHwtsQueue();
    uint64_t data[]{31, 0};
    const auto dva = reinterpret_cast<uint64_t>(data);
    auto &mgr = HybmVaManager::GetInstance();
    AllocatedGvaInfo info{{DEVICE_GVA, dva, 0, sizeof(data), HYBM_MEM_TYPE_DEVICE}, LOCAL_RANK, PEER_RANK};
    info.crossCard = true;
    ASSERT_EQ(mgr.AddVaInfo(info), BM_OK);
    hybm_copy_params params{reinterpret_cast<void *>(DEVICE_GVA), reinterpret_cast<void *>(DEVICE_GVA + 8), 8};
    ASSERT_EQ(op_.DataCopy(params, D2D, {}), BM_OK);
    EXPECT_EQ(data[1], data[0]);
    EXPECT_EQ(submissions_, (std::vector<uint32_t>{2}));
    EXPECT_EQ(op_.sdmaHwts_->staging_, nullptr);
    DlHalApi::pHalSqMsgSend = nullptr;
    ++data[0];
    ASSERT_EQ(op_.DataCopy(params, D2D, {}), BM_OK);
    EXPECT_EQ(data[1], data[0]);
    EXPECT_NE(op_.sdmaHwts_->staging_, nullptr);
}

TEST_F(HybmHwtsSdmaEngineTest, SlowCrossCardCompletionsKeepUsingHwts)
{
    InstallHwtsQueue();
    constexpr size_t size = 64U * 1024U;
    std::vector<uint8_t> local(size);
    std::vector<uint8_t> peer(size);
    AllocatedGvaInfo info{
        {DEVICE_GVA, reinterpret_cast<uint64_t>(peer.data()), 0, size, HYBM_MEM_TYPE_DEVICE}, LOCAL_RANK, PEER_RANK};
    info.crossCard = true;
    ASSERT_EQ(HybmVaManager::GetInstance().AddVaInfo(info), BM_OK);
    static decltype(wait_) waitFinish;
    waitFinish = wait_;
    DlHalApi::pHalMemCpyAsyncWaitFinish = [](uint64_t fd) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return waitFinish(fd);
    };
    hybm_copy_params put{local.data(), reinterpret_cast<void *>(DEVICE_GVA), size};
    hybm_copy_params get{put.dest, put.src, size};
    for (uint8_t i = 1; i <= 3; ++i) {
        local.front() = i;
        ASSERT_EQ(op_.DataCopy(put, HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE, {}), BM_OK);
        EXPECT_EQ(peer, local);
        peer.back() = i;
        ASSERT_EQ(op_.DataCopy(get, HYBM_GLOBAL_DEVICE_TO_LOCAL_DEVICE, {}), BM_OK);
        EXPECT_EQ(local, peer);
    }
    EXPECT_EQ(submissions_, (std::vector<uint32_t>{2U, 2U, 2U, 2U, 2U, 2U}));
    EXPECT_EQ(op_.sdmaHwts_->staging_, nullptr);
}

TEST_F(HybmHwtsSdmaEngineTest, HwtsDefersLastMarkerAndDrainsBeforeNextCopy)
{
    InstallHwtsQueue();
    uint64_t data[]{31, 0};
    const auto dva = reinterpret_cast<uint64_t>(data);
    auto &mgr = HybmVaManager::GetInstance();
    ASSERT_EQ(mgr.AddVaInfo({{DEVICE_GVA, dva, 0, sizeof(data), HYBM_MEM_TYPE_DEVICE}, LOCAL_RANK}), BM_OK);
    hybm_copy_params params{reinterpret_cast<void *>(DEVICE_GVA), reinterpret_cast<void *>(DEVICE_GVA + 8), 8};
    ASSERT_EQ(op_.DataCopy(params, D2D, async_), BM_OK);
    EXPECT_EQ(op_.sdmaHwts_->pending_, HwtsSdmaEngine::Pending::HWTS);
    ASSERT_EQ(op_.Wait(0), BM_OK);
    EXPECT_EQ(op_.sdmaHwts_->pending_, HwtsSdmaEngine::Pending::NONE);
    ASSERT_EQ(op_.DataCopy(params, D2D, async_), BM_OK);
    DlHalApi::pHalMemCpyAsync = [](DVdeviceptr, size_t, DVdeviceptr, size_t, uint64_t *) { return COPY_ERROR; };
    EXPECT_EQ(op_.DataCopy(params, D2D, {}), COPY_ERROR);
    EXPECT_EQ(op_.DataCopy(params, D2D, {}), BM_ERROR);
    EXPECT_EQ(submissions_, (std::vector<uint32_t>{2, 2}));
    EXPECT_EQ(op_.sdmaHwts_->staging_, nullptr);
}

TEST_F(HybmHwtsSdmaEngineTest, HwtsBlockingBatchesWaitOnlyAfterLastGroup)
{
    InstallPeer();
    constexpr uint32_t capacity = HwtsSdmaEngine::hwtsMaxCommands;
    constexpr uint32_t count = 2U * (capacity - 1U) + 1U;
    void *src[count], *dst[count];
    uint64_t sizes[count];
    for (uint32_t i = 0; i < count; ++i) {
        local_[2U * i] = static_cast<uint8_t>(i + 1U);
        src[i] = reinterpret_cast<void *>(DEVICE_GVA + 2U * i);
        dst[i] = reinterpret_cast<void *>(PEER_GVA + 2U * i);
        sizes[i] = 1U;
    }
    hybm_batch_copy_params batch{src, dst, sizes, count};
    uint32_t streamWaits = 0;
    async_.stream = &streamWaits;
    DlAclApi::pAclrtSynchronizeStream = [](void *stream) {
        ++*static_cast<uint32_t *>(stream);
        return BM_OK;
    };
    // 每次读完成标记时检查已提交的组数，逐组等待会在第一次读时失败。
    static decltype(wait_) waitFinish;
    waitFinish = wait_;
    DlHalApi::pHalMemCpyAsyncWaitFinish = [](uint64_t fd) {
        EXPECT_EQ(submissions_, (std::vector<uint32_t>{capacity, capacity, 2U}));
        return waitFinish(fd);
    };
    for (auto options : {ExtOptions{}, async_}) {
        submissions_.clear();
        std::memset(peer_, 0, sizeof(peer_));
        ASSERT_EQ(op_.BatchDataCopy(batch, D2D, options), BM_OK);
        EXPECT_EQ(std::memcmp(local_, peer_, sizeof(peer_)), 0);
        EXPECT_EQ(op_.sdmaHwts_->pending_, HwtsSdmaEngine::Pending::NONE);
        EXPECT_EQ(op_.sdmaHwts_->queuedGroups_, 0U);
    }
    EXPECT_EQ(streamWaits, 1U);
}

TEST_F(HybmHwtsSdmaEngineTest, HwtsBlockingCopyDrainsEarlierAsyncCallBeforeSubmitting)
{
    InstallPeer();
    hybm_copy_params put{reinterpret_cast<void *>(DEVICE_GVA), reinterpret_cast<void *>(PEER_GVA), COPY_BYTES};
    ASSERT_EQ(op_.DataCopy(put, D2D, async_), BM_OK);
    DlHalApi::pHalMemCpyAsync = [](DVdeviceptr, size_t, DVdeviceptr, size_t, uint64_t *) { return COPY_ERROR; };
    EXPECT_EQ(op_.DataCopy(put, D2D, {}), COPY_ERROR);
    EXPECT_EQ(submissions_, (std::vector<uint32_t>{2U}));
}

TEST_F(HybmHwtsSdmaEngineTest, HwtsInvalidFirstItemDrainsQueuedGroups)
{
    InstallPeer();
    hybm_copy_params put{reinterpret_cast<void *>(DEVICE_GVA), reinterpret_cast<void *>(PEER_GVA), COPY_BYTES};
    ASSERT_EQ(op_.DataCopy(put, D2D, async_), BM_OK);
    put.dataSize = 0;
    EXPECT_EQ(op_.sdmaHwts_->Submit(put, D2D, async_), BM_INVALID_PARAM);
    EXPECT_EQ(op_.sdmaHwts_->pending_, HwtsSdmaEngine::Pending::NONE);
    EXPECT_EQ(op_.sdmaHwts_->queuedGroups_, 0U);
}

TEST_F(HybmHwtsSdmaEngineTest, HwtsExternalStreamWaitsBeforeSubmittingAndReturning)
{
    InstallHwtsQueue();
    uint64_t data[]{31, 0};
    const auto dva = reinterpret_cast<uint64_t>(data);
    auto &mgr = HybmVaManager::GetInstance();
    ASSERT_EQ(mgr.AddVaInfo({{DEVICE_GVA, dva, 0, sizeof(data), HYBM_MEM_TYPE_DEVICE}, LOCAL_RANK}), BM_OK);
    hybm_copy_params params{data, reinterpret_cast<void *>(DEVICE_GVA + 8), 8};
    async_.stream = data;
    DlAclApi::pAclrtSynchronizeStream = [](void *stream) {
        ++*static_cast<uint64_t *>(stream);
        return BM_OK;
    };
    ASSERT_EQ(op_.DataCopy(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE, async_), BM_OK);
    EXPECT_EQ(data[1], 32U);
    EXPECT_EQ(submissions_, (std::vector<uint32_t>{2}));
    EXPECT_EQ(op_.sdmaHwts_->pending_, HwtsSdmaEngine::Pending::NONE);
}

TEST_F(HybmHwtsSdmaEngineTest, RejectsInvalidInputsAndMissingSymbols)
{
    uint64_t src = 1UL;
    uint64_t dst = 0UL;
    hybm_copy_params params{&src, &dst, sizeof(src)};
    EXPECT_EQ(op_.DataCopy(params, HYBM_DATA_COPY_DIRECTION_AUTO, {}), BM_INVALID_PARAM);
    EXPECT_EQ(op_.DataCopy(params, HYBM_DATA_COPY_DIRECTION_BUTT, {}), BM_INVALID_PARAM);
    hybm_batch_copy_params empty{};
    EXPECT_EQ(op_.BatchDataCopy(empty, D2D, {}), BM_INVALID_PARAM);
    EXPECT_EQ(op_.BatchDataCopy(empty, H2D, {}), BM_INVALID_PARAM);
    EXPECT_EQ(op_.BatchDataCopy(empty, D2H, {}), BM_INVALID_PARAM);
    hybm_batch_copy_params batch{&params.src, &params.dest, &params.dataSize, 1};
    EXPECT_EQ(op_.BatchDataCopy(batch, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, {}), BM_INVALID_PARAM);
    batch.sources = nullptr;
    EXPECT_EQ(op_.BatchDataCopy(batch, H2D, {}), BM_INVALID_PARAM);
    DlHalApi::pHalMemCpyAsyncWaitFinish = nullptr;
    EXPECT_EQ(op_.DataCopy(params, H2D, async_), BM_UNDER_API_UNLOAD);
    EXPECT_EQ(op_.DataCopy(params, D2H, async_), BM_UNDER_API_UNLOAD);
    EXPECT_EQ(op_.Wait(0), BM_OK);
    op_.UnInitialize();
    EXPECT_EQ(op_.DataCopy(params, H2D, {}), BM_NOT_INITIALIZED);
    EXPECT_EQ(op_.Initialize(), BM_UNDER_API_UNLOAD);
    DlHalApi::pHalMemCpyAsyncWaitFinish = wait_;
    DlHalApi::pHalMemCpyAsync = nullptr;
    EXPECT_EQ(op_.Initialize(), BM_UNDER_API_UNLOAD);
    EXPECT_EQ(dst, 0UL);
}

TEST_F(HybmHwtsSdmaEngineTest, AcceptsOnlyDevicePoolDirections)
{
    MOCKER(DlAclApi::AclrtMemcpyAsync).expects(never());
    uint64_t src = 1UL;
    for (uint32_t i = 0U; i < HYBM_DATA_COPY_DIRECTION_AUTO; ++i) {
        uint64_t dst = 0UL;
        hybm_copy_params params{&src, &dst, sizeof(src)};
        auto dir = static_cast<hybm_data_copy_direction>(i);
        const bool supported = dir == H2D || dir == D2H || dir == D2D ||
                               dir == HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE || dir == HYBM_GLOBAL_DEVICE_TO_LOCAL_DEVICE;
        EXPECT_EQ(op_.DataCopy(params, dir, {}), supported ? BM_OK : BM_INVALID_PARAM) << i;
        EXPECT_EQ(dst, supported ? src : 0UL) << i;
    }
}

TEST_F(HybmHwtsSdmaEngineTest, TranslatesDeviceGvaWithOffset)
{
    uint64_t host[]{0UL, 1UL};
    uint64_t device[]{0UL, 0UL};
    auto &mgr = HybmVaManager::GetInstance();
    const auto dva = reinterpret_cast<uint64_t>(device);
    ASSERT_EQ(mgr.AddVaInfo({{DEVICE_GVA, dva, 0, sizeof(device), HYBM_MEM_TYPE_DEVICE}, LOCAL_RANK, PEER_RANK}),
              BM_OK);
    void *src = host + 1;
    auto dst = reinterpret_cast<void *>(DEVICE_GVA + sizeof(device[0]));
    hybm_copy_params params{src, dst, sizeof(host[0])};
    ASSERT_EQ(op_.DataCopy(params, H2D, {}), BM_OK);
    EXPECT_EQ(device[0], 0UL);
    EXPECT_EQ(device[1], host[1]);
    EXPECT_EQ(params.src, src);
    EXPECT_EQ(params.dest, dst);
    op_.TransformVa(src, dst, H2D);
    EXPECT_EQ(src, host + 1);
    EXPECT_EQ(dst, device + 1);
    params.dataSize += 1UL;
    EXPECT_EQ(op_.DataCopy(params, H2D, {}), BM_INVALID_PARAM);
}

TEST_F(HybmHwtsSdmaEngineTest, EntityWaitsBeforeReleasingAddresses)
{
    MOCKER(DlAclApi::GetAscendSocType).stubs().will(returnValue(ASCEND_310P));
    uint64_t src = 1UL;
    uint64_t dst = 0UL;
    void *sources[]{&src};
    void *destinations[]{&dst};
    const uint64_t sizes[]{sizeof(src)};
    hybm_batch_copy_params batch{sources, destinations, sizes, 1U};
    MemEntityDefault entity(ENTITY_ID);
    entity.options_.bmType = HYBM_TYPE_HOST_INITIATE;
    entity.options_.bmDataOpType = HYBM_DOP_TYPE_SDMA;
    entity.dataOperator_ = std::make_shared<HostComposeDataOp>(entity.options_, nullptr, nullptr);
    entity.initialized_ = true;
    ASSERT_EQ(entity.dataOperator_->Initialize(), BM_OK);
    ASSERT_EQ(entity.dataOperator_->BatchDataCopy(batch, H2D, async_), BM_OK);
    ASSERT_EQ(dst, 0UL);
    ASSERT_EQ(entity.UnReserveMemorySpace(), BM_OK);
    EXPECT_EQ(dst, src);
    src = 2UL;
    ASSERT_EQ(entity.dataOperator_->BatchDataCopy(batch, D2H, async_), BM_OK);
    ASSERT_EQ(entity.RemoveImported({PEER_RANK}), BM_OK);
    EXPECT_EQ(dst, src);
}

TEST_F(HybmHwtsSdmaEngineTest, AsyncWaitConsumesHandleOnce)
{
    uint64_t src = 1UL;
    uint64_t dst = 0UL;
    hybm_copy_params params{&src, &dst, sizeof(src)};
    ASSERT_EQ(op_.DataCopyAsync(params, H2D, async_), BM_OK);
    EXPECT_EQ(dst, 0UL);
    ASSERT_EQ(op_.Wait(0), BM_OK);
    EXPECT_EQ(dst, src);
    EXPECT_EQ(op_.Wait(0), BM_OK);
    dst = 0UL;
    ASSERT_EQ(op_.DataCopy(params, D2H, async_), BM_OK);
    op_.UnInitialize();
    EXPECT_EQ(dst, src);
    EXPECT_EQ(op_.Initialize(), BM_OK);
}

TEST_F(HybmHwtsSdmaEngineTest, StagedD2DHandlesTailAndKeepsBufferUntilWait)
{
    constexpr size_t bytes = (4UL << 20U) + COPY_BYTES;
    std::vector<uint8_t> src(bytes, 1U);
    std::vector<uint8_t> dst(bytes);
    src.back() = 2U;
    hybm_copy_params params{src.data(), dst.data(), bytes};
    ASSERT_EQ(op_.DataCopy(params, D2D, async_), BM_OK);
    EXPECT_EQ(dst.back(), 0U);
    ASSERT_EQ(op_.Wait(0), BM_OK);
    EXPECT_EQ(dst, src);
}

TEST_F(HybmHwtsSdmaEngineTest, AsyncBatchKeepsDependentCopiesInOrder)
{
    uint64_t src = 1UL;
    uint64_t intermediate = 0UL;
    uint64_t dst = 0UL;
    void *sources[]{&src, &intermediate};
    void *destinations[]{&intermediate, &dst};
    const uint64_t sizes[]{sizeof(src), sizeof(src)};
    hybm_batch_copy_params batch{sources, destinations, sizes, 2U};
    ASSERT_EQ(op_.BatchDataCopy(batch, D2D, async_), BM_OK);
    ASSERT_EQ(op_.Wait(0), BM_OK);
    EXPECT_EQ(dst, src);
    EXPECT_EQ(intermediate, src);
}

TEST_F(HybmHwtsSdmaEngineTest, RejectsGvaWithoutLocalMapping)
{
    auto &mgr = HybmVaManager::GetInstance();
    const AllocatedGvaInfo remote{{DEVICE_GVA, 0, 0, PAGE_BYTES, HYBM_MEM_TYPE_DEVICE}, LOCAL_RANK, PEER_RANK};
    ASSERT_EQ(mgr.AddVaInfo(remote, true), BM_OK);
    uint64_t src = 1UL;
    hybm_copy_params params{&src, reinterpret_cast<void *>(DEVICE_GVA), sizeof(src)};
    EXPECT_EQ(op_.DataCopy(params, H2D, {}), BM_INVALID_PARAM);
}

TEST_F(HybmHwtsSdmaEngineTest, PinnedHostBatchWaitsForPageableThenCopiesDirectly)
{
    uint64_t step = 0, device = 0;
    void *stream = &step;
    MOCKER(&HybmStreamManager::GetThreadAclStream).stubs().will(returnValue(stream));
    DlAclApi::pAclrtMemcpyAsync = [](void *, size_t, const void *, size_t, uint32_t, void *st) {
        EXPECT_EQ(++*static_cast<uint64_t *>(st), 1U);
        return BM_OK;
    };
    DlAclApi::pAclrtSynchronizeStream = [](void *st) {
        EXPECT_EQ(++*static_cast<uint64_t *>(st), 2U);
        return BM_OK;
    };
    DlAclApi::pAclrtMemcpy = [](void *dst, size_t, const void *, size_t, uint32_t kind) {
        EXPECT_EQ(kind, ACL_MEMCPY_HOST_TO_DEVICE);
        EXPECT_EQ(++*static_cast<uint64_t *>(dst), 3U);
        return BM_OK;
    };
    void *sources[]{&step, reinterpret_cast<void *>(HYBM_HBM_START_ADDR + PAGE_BYTES)};
    void *destinations[]{&device, &step};
    const uint64_t sizes[]{8, 8};
    hybm_batch_copy_params batch{sources, destinations, sizes, 2U};
    ASSERT_EQ(op_.BatchDataCopy(batch, H2D, {}), BM_OK);
    EXPECT_EQ(step, 3U);
}

TEST_F(HybmHwtsSdmaEngineTest, StagedD2DStopsOnFailedRead)
{
    uint64_t src = 1UL;
    uint64_t dst = 0UL;
    DlHalApi::pHalMemCpyAsync = [](DVdeviceptr, size_t, DVdeviceptr, size_t, uint64_t *) { return COPY_ERROR; };
    EXPECT_EQ(op_.sdmaHwts_->CopyStaged({&src, &dst, sizeof(src)}, false), COPY_ERROR);
    EXPECT_EQ(dst, 0UL);
}

TEST_F(HybmHwtsSdmaEngineTest, SubmissionAndWaitErrorsDoNotReplayCopy)
{
    uint64_t src = 1UL;
    uint64_t dst = 0UL;
    hybm_copy_params params{&src, &dst, sizeof(src)};
    DlHalApi::pHalMemCpyAsync = [](DVdeviceptr, size_t, DVdeviceptr, size_t, uint64_t *) { return COPY_ERROR; };
    EXPECT_EQ(op_.DataCopy(params, H2D, async_), COPY_ERROR);
    EXPECT_EQ(op_.DataCopyAsync(params, H2D, async_), BM_DL_FUNCTION_FAILED);
    EXPECT_EQ(op_.Wait(0), BM_OK);
    DlHalApi::pHalMemCpyAsync = [](DVdeviceptr, size_t, DVdeviceptr, size_t, uint64_t *fd) {
        *fd = 0UL;
        return BM_OK;
    };
    DlHalApi::pHalMemCpyAsyncWaitFinish = [](uint64_t) { return COPY_ERROR; };
    ASSERT_EQ(op_.DataCopy(params, H2D, async_), BM_OK);
    EXPECT_EQ(op_.Wait(0), COPY_ERROR);
    EXPECT_EQ(op_.Wait(0), BM_OK);
    EXPECT_EQ(dst, 0UL);
    DlHalApi::pHalMemCpyAsync = submit_;
    DlHalApi::pHalMemCpyAsyncWaitFinish = wait_;
    EXPECT_EQ(op_.DataCopy(params, H2D, {}), BM_OK);
    EXPECT_EQ(dst, src);
}

TEST_F(HybmHwtsSdmaEngineTest, HostBatchesUseOneStreamWait)
{
    uint64_t waits = 0;
    void *stream = &waits;
    MOCKER(&HybmStreamManager::GetThreadAclStream).stubs().will(returnValue(stream));
    DlAclApi::pAclrtSynchronizeStream = [](void *st) {
        ++*static_cast<uint64_t *>(st);
        return 0;
    };
    DlAclApi::pAclrtMemcpyAsync = [](void *dst, size_t, const void *src, size_t size, uint32_t kind, void *) {
        EXPECT_EQ(kind, *static_cast<const uint64_t *>(src));
        std::memcpy(dst, src, size);
        return 0;
    };
    uint64_t value = 0, first = 0, last = 0;
    void *sources[]{&value, &first};
    void *destinations[]{&first, &last};
    const uint64_t sizes[]{sizeof(value), sizeof(value)};
    hybm_batch_copy_params batch{sources, destinations, sizes, 2U};
    for (auto dir : {H2D, D2H}) {
        value = dir == H2D ? ACL_MEMCPY_HOST_TO_DEVICE : ACL_MEMCPY_DEVICE_TO_HOST;
        first = last = waits = 0;
        ASSERT_EQ(op_.BatchDataCopy(batch, dir, {}), BM_OK);
        EXPECT_EQ(last, value);
        EXPECT_EQ(waits, 1UL);
    }
    sources[1] = nullptr;
    EXPECT_EQ(op_.BatchDataCopy(batch, D2H, {}), BM_INVALID_PARAM);
    EXPECT_EQ(waits, 2UL);
}

TEST_F(HybmHwtsSdmaEngineTest, HostBatchWaitFailureDoesNotReplay)
{
    uint64_t value = 0, dst = 0;
    void *stream = &value;
    MOCKER(&HybmStreamManager::GetThreadAclStream).stubs().will(returnValue(stream));
    DlAclApi::pAclrtMemcpyAsync = [](void *, size_t, const void *, size_t, uint32_t, void *st) {
        return ++*static_cast<uint64_t *>(st) == 1 ? 0 : COPY_ERROR;
    };
    DlAclApi::pAclrtSynchronizeStream = [](void *) { return COPY_ERROR; };
    void *sources[]{&value, &value};
    void *destinations[]{&dst, &dst};
    const uint64_t sizes[]{sizeof(value), sizeof(value)};
    hybm_batch_copy_params batch{sources, destinations, sizes, 2U};
    EXPECT_EQ(op_.BatchDataCopy(batch, H2D, {}), COPY_ERROR);
    EXPECT_EQ(value, 2UL);
    EXPECT_EQ(dst, 0UL);
    value = 0;
    DlAclApi::pAclrtSynchronizeStream = [](void *) { return 0; };
    ASSERT_EQ(op_.BatchDataCopy(batch, H2D, {}), BM_OK);
    EXPECT_EQ(dst, 2UL);
    DlAclApi::pAclrtMemcpy = [](void *, size_t, const void *, size_t, uint32_t) { return COPY_ERROR; };
    hybm_copy_params params{&value, &dst, sizeof(value)};
    EXPECT_EQ(op_.DataCopy(params, D2H, {}), COPY_ERROR);
}

TEST_F(HybmHwtsSdmaEngineTest, FailedBatchStopsAtFirstError)
{
    uint64_t src = 1UL;
    uint64_t dst = 0UL;
    uint64_t untouched = 0UL;
    void *sources[]{&src, nullptr, &src};
    void *destinations[]{&dst, &dst, &untouched};
    const uint64_t sizes[]{sizeof(src), sizeof(src), sizeof(src)};
    hybm_batch_copy_params batch{sources, destinations, sizes, 3U};
    EXPECT_EQ(op_.BatchDataCopy(batch, H2D, async_), BM_INVALID_PARAM);
    EXPECT_EQ(dst, src);
    EXPECT_EQ(untouched, 0UL);
    EXPECT_EQ(op_.Wait(0), BM_OK);
}

TEST_F(HybmHwtsSdmaEngineTest, ExternalStreamFailurePreventsCopy)
{
    uint64_t src = 1UL;
    uint64_t dst = 0UL;
    hybm_copy_params params{&src, &dst, sizeof(src)};
    async_.stream = &src;
    DlAclApi::pAclrtSynchronizeStream = nullptr;
    EXPECT_EQ(op_.DataCopy(params, H2D, async_), BM_UNDER_API_UNLOAD);
    DlAclApi::pAclrtSynchronizeStream = [](void *) { return COPY_ERROR; };
    EXPECT_EQ(op_.DataCopy(params, H2D, async_), COPY_ERROR);
    EXPECT_EQ(dst, 0UL);
}

TEST_F(HybmHwtsSdmaEngineTest, ExternalStreamBatchCompletesBeforeReturning)
{
    uint64_t src = 1UL;
    uint64_t first = 0UL;
    uint64_t second = 0UL;
    void *sources[]{&src, &src};
    void *destinations[]{&first, &second};
    const uint64_t sizes[]{sizeof(src), sizeof(src)};
    hybm_batch_copy_params batch{sources, destinations, sizes, 2U};
    async_.stream = &src;
    // 流中的前序任务更新源数据。两项都应读到更新后的值，且整个批次只等待一次。
    DlAclApi::pAclrtSynchronizeStream = [](void *stream) {
        ++(*static_cast<uint64_t *>(stream));
        return BM_OK;
    };
    ASSERT_EQ(op_.BatchDataCopy(batch, H2D, async_), BM_OK);
    EXPECT_EQ(src, 2UL);
    EXPECT_EQ(first, src);
    EXPECT_EQ(second, src);
}
} // namespace mf
} // namespace ock
