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
#include <cstring>
#include <vector>

#include "hybm.h"
#include "hybm_common_include.h"
#define private public
#include "dl_hal_api.h"
#include "dl_rt_api.h"
#include "hybm_data_op_sdma.h"
#include "hybm_entity_default.h"
#undef private

#include "dl_acl_api.h"
#include "hybm_compose_data_op.h"
#include "hybm_data_op.h"
#include "hybm_data_op_factory.h"
#include "hybm_va_manager.h"

namespace ock {
namespace mf {
namespace {
constexpr uint32_t LOCAL_RANK = 0U;
constexpr uint32_t PEER_RANK = 1U;
constexpr int32_t DEVICE_ID = 0;
constexpr int32_t ENTITY_ID = 1;
constexpr uint64_t DEVICE_GVA = 0x50000000UL;
constexpr uint64_t HOST_GVA = 0x60000000UL;
constexpr size_t PAGE_BYTES = 4096UL;
constexpr size_t COPY_BYTES = 64UL;
constexpr int32_t COPY_ERROR = 42;
constexpr auto H2D = HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE;
constexpr auto D2H = HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST;
constexpr auto D2D = HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE;
} // namespace

class HybmDataOpHalMemcpyTest : public testing::Test {
protected:
    void SetUp() override
    {
        GlobalMockObject::reset();
        ASSERT_EQ(hybm_init(DEVICE_ID, 0U), BM_OK);
        submit_ = DlHalApi::pHalMemCpyAsync;
        wait_ = DlHalApi::pHalMemCpyAsyncWaitFinish;
        streamSync_ = DlRtApi::pRtStreamSynchronize;
        ASSERT_NE(submit_, nullptr);
        ASSERT_NE(wait_, nullptr);
        async_.flags = ASYNC_COPY_FLAG;
        get_ = DlHalApi::pHalSqMemGet;
        send_ = DlHalApi::pHalSqMsgSend;
        op_.sdma310p_.emplace(LOCAL_RANK);
        ASSERT_EQ(op_.Initialize(), BM_OK);
    }

    void TearDown() override
    {
        op_.UnInitialize();
        auto &mgr = HybmVaManager::GetInstance();
        for (auto gva : {DEVICE_GVA, HOST_GVA}) {
            if (mgr.QueryAddr(gva).inAllocGva) {
                mgr.RemoveOneVaInfo(gva);
            }
        }
        DlHalApi::pHalSqMemGet = get_;
        DlHalApi::pHalSqMsgSend = send_;
        DlHalApi::pHalMemCpyAsync = submit_;
        DlHalApi::pHalMemCpyAsyncWaitFinish = wait_;
        DlRtApi::pRtStreamSynchronize = streamSync_;
        GlobalMockObject::verify();
        GlobalMockObject::reset();
        hybm_uninit();
    }

    HostDataOpSDMA op_;
    ExtOptions async_{};
    HalSqMemGetFunc get_{};
    HalSqMsgSendFunc send_{};
    HalMemCpyAsyncFunc submit_{};
    HalMemCpyAsyncWaitFinishFunc wait_{};
    RtStreamSynchronizeFunc streamSync_{};
};

TEST_F(HybmDataOpHalMemcpyTest, FactorySelectsSdmaFor310P)
{
    MOCKER(DlAclApi::GetAscendSocType).stubs().will(returnValue(ASCEND_310P));
    auto op = DataOperatorFactory::CreateSdmaDataOperator(LOCAL_RANK);
    auto sdma = dynamic_cast<HostDataOpSDMA *>(op.get());
    ASSERT_NE(sdma, nullptr);
    EXPECT_TRUE(sdma->sdma310p_.has_value());
}

TEST_F(HybmDataOpHalMemcpyTest, FactoryKeepsSdmaFor910B)
{
    MOCKER(DlAclApi::GetAscendSocType).stubs().will(returnValue(ASCEND_910B));
    auto op = DataOperatorFactory::CreateSdmaDataOperator(LOCAL_RANK);
    auto sdma = dynamic_cast<HostDataOpSDMA *>(op.get());
    ASSERT_NE(sdma, nullptr);
    EXPECT_FALSE(sdma->sdma310p_.has_value());
}

TEST_F(HybmDataOpHalMemcpyTest, HwtsCopiesMappedDataAndAlternatesMarker)
{
    uint64_t data[]{17, 0};
    const auto dva = reinterpret_cast<uint64_t>(data);
    auto &mgr = HybmVaManager::GetInstance();
    ASSERT_EQ(mgr.AddVaInfo({{DEVICE_GVA, dva, 0, sizeof(data), HYBM_MEM_TYPE_DEVICE}, LOCAL_RANK}), BM_OK);
    static uint64_t commands[16];
    uint64_t markers[24]{};
    markers[8] = 1;
    auto &backend = *op_.sdma310p_;
    backend.stream_ = markers;
    backend.markers_ = markers;
    DlHalApi::pHalSqMemGet = [](uint32_t, halSqMemGetInput *in, halSqMemGetOutput *out) {
        EXPECT_EQ(in->cmdCount, 2U);
        out->cmdCount = in->cmdCount;
        out->cmdPtr = commands;
        return 0;
    };
    DlHalApi::pHalSqMsgSend = [](uint32_t, halSqMsgInfo *send) {
        EXPECT_EQ(send->reportCount, 0U);
        EXPECT_EQ(send->cmdCount, 2U);
        for (auto i : {0, 8}) {
            EXPECT_EQ(commands[i] >> 48, 5U);
            EXPECT_EQ((commands[i + 5] >> 16) & 0xff, 2U);
            std::memcpy(reinterpret_cast<void *>(commands[i + 3]), reinterpret_cast<void *>(commands[i + 2]),
                        commands[i + 4]);
        }
        return 0;
    };
    hybm_copy_params params{reinterpret_cast<void *>(DEVICE_GVA), reinterpret_cast<void *>(DEVICE_GVA + 8), 8};
    for (uint64_t i : {1U, 0U}) {
        ++data[0];
        ASSERT_EQ(op_.DataCopy(params, D2D, {}), BM_OK);
        EXPECT_EQ(data[1], data[0]);
        EXPECT_EQ(markers[16], i);
    }
    // 发送阶段的相同错误码不能触发换流重试。
    DlHalApi::pHalSqMsgSend = [](uint32_t, halSqMsgInfo *) { return DlHalApi::HWTS_NO_SLOTS; };
    ++data[0];
    EXPECT_EQ(op_.DataCopy(params, D2D, {}), BM_ERROR);
    EXPECT_NE(data[1], data[0]);
    EXPECT_EQ(op_.DataCopy(params, D2D, {}), BM_ERROR);
    backend.markers_ = nullptr;
    backend.stream_ = nullptr;
}

TEST_F(HybmDataOpHalMemcpyTest, HwtsRejectsPartialReservation)
{
    uint64_t commands[16]{};
    DlHalApi::pHalSqMemGet = [](uint32_t, halSqMemGetInput *, halSqMemGetOutput *out) {
        out->cmdCount = 1;
        return 0;
    };
    DlHalApi::pHalSqMsgSend = [](uint32_t, halSqMsgInfo *) {
        ADD_FAILURE() << "partial reservation must not be submitted";
        return 0;
    };
    EXPECT_EQ(DlHalApi::SubmitHwts(0, 0, commands, sizeof(commands)), BM_ERROR);
    DlHalApi::pHalSqMemGet = [](uint32_t, halSqMemGetInput *, halSqMemGetOutput *) {
        return DlHalApi::HWTS_NO_SLOTS;
    };
    EXPECT_EQ(DlHalApi::SubmitHwts(0, 0, commands, sizeof(commands)), DlHalApi::HWTS_NO_SLOTS);
}

TEST_F(HybmDataOpHalMemcpyTest, CrossCardAndMissingQueueKeepStaging)
{
    uint64_t data[]{31, 0};
    const auto dva = reinterpret_cast<uint64_t>(data);
    auto &mgr = HybmVaManager::GetInstance();
    AllocatedGvaInfo info{{DEVICE_GVA, dva, 0, sizeof(data), HYBM_MEM_TYPE_DEVICE}, LOCAL_RANK, PEER_RANK};
    info.crossCard = true;
    ASSERT_EQ(mgr.AddVaInfo(info), BM_OK);
    hybm_copy_params params{reinterpret_cast<void *>(DEVICE_GVA), reinterpret_cast<void *>(DEVICE_GVA + 8), 8};
    DlHalApi::pHalSqMemGet = [](uint32_t, halSqMemGetInput *, halSqMemGetOutput *) {
        ADD_FAILURE() << "cross-card copy must not reserve HWTS slots";
        return COPY_ERROR;
    };
    DlHalApi::pHalSqMsgSend = [](uint32_t, halSqMsgInfo *) { return COPY_ERROR; };
    ASSERT_EQ(op_.DataCopy(params, D2D, {}), BM_OK);
    EXPECT_EQ(data[1], data[0]);
    mgr.RemoveOneVaInfo(DEVICE_GVA);
    info.crossCard = false;
    ASSERT_EQ(mgr.AddVaInfo(info), BM_OK);
    DlHalApi::pHalSqMsgSend = nullptr;
    ++data[0];
    ASSERT_EQ(op_.DataCopy(params, D2D, {}), BM_OK);
    EXPECT_EQ(data[1], data[0]);
}

TEST_F(HybmDataOpHalMemcpyTest, RejectsInvalidInputsAndMissingSymbols)
{
    uint64_t src = 1UL;
    uint64_t dst = 0UL;
    hybm_copy_params params{&src, &dst, sizeof(src)};
    EXPECT_EQ(op_.DataCopy(params, HYBM_DATA_COPY_DIRECTION_AUTO, {}), BM_INVALID_PARAM);
    EXPECT_EQ(op_.DataCopy(params, HYBM_DATA_COPY_DIRECTION_BUTT, {}), BM_INVALID_PARAM);
    hybm_batch_copy_params empty{};
    EXPECT_EQ(op_.BatchDataCopy(empty, D2D, {}), BM_INVALID_PARAM);
    DlHalApi::pHalMemCpyAsyncWaitFinish = nullptr;
    EXPECT_EQ(op_.DataCopy(params, H2D, async_), BM_UNDER_API_UNLOAD);
    EXPECT_EQ(op_.DataCopy(params, D2H, {}), BM_UNDER_API_UNLOAD);
    EXPECT_EQ(op_.Wait(0), BM_OK);
    op_.UnInitialize();
    EXPECT_EQ(op_.DataCopy(params, H2D, {}), BM_NOT_INITIALIZED);
    EXPECT_EQ(op_.Initialize(), BM_UNDER_API_UNLOAD);
    DlHalApi::pHalMemCpyAsyncWaitFinish = wait_;
    DlHalApi::pHalMemCpyAsync = nullptr;
    EXPECT_EQ(op_.Initialize(), BM_UNDER_API_UNLOAD);
    EXPECT_EQ(dst, 0UL);
}

TEST_F(HybmDataOpHalMemcpyTest, AllDirectionsCopyDataWithoutAcl)
{
    MOCKER(DlAclApi::AclrtMemcpy).expects(never());
    MOCKER(DlAclApi::AclrtMemcpyAsync).expects(never());
    uint64_t src = 1UL;
    for (uint32_t i = 0U; i < HYBM_DATA_COPY_DIRECTION_AUTO; ++i) {
        uint64_t dst = 0UL;
        hybm_copy_params params{&src, &dst, sizeof(src)};
        ASSERT_EQ(op_.DataCopy(params, static_cast<hybm_data_copy_direction>(i), {}), BM_OK) << i;
        EXPECT_EQ(dst, src) << i;
    }
}

TEST_F(HybmDataOpHalMemcpyTest, TranslatesHostAndDeviceGvaWithOffset)
{
    uint64_t host[]{0UL, 1UL};
    uint64_t device[]{0UL, 0UL};
    auto &mgr = HybmVaManager::GetInstance();
    const auto hva = reinterpret_cast<uint64_t>(host);
    const auto dva = reinterpret_cast<uint64_t>(device);
    ASSERT_EQ(mgr.AddVaInfo({{HOST_GVA, 0, hva, sizeof(host), HYBM_MEM_TYPE_HOST}, LOCAL_RANK}), BM_OK);
    ASSERT_EQ(mgr.AddVaInfo({{DEVICE_GVA, dva, 0, sizeof(device), HYBM_MEM_TYPE_DEVICE}, LOCAL_RANK, PEER_RANK}),
              BM_OK);
    auto src = reinterpret_cast<void *>(HOST_GVA + sizeof(host[0]));
    auto dst = reinterpret_cast<void *>(DEVICE_GVA + sizeof(device[0]));
    hybm_copy_params params{src, dst, sizeof(host[0])};
    ASSERT_EQ(op_.DataCopy(params, HYBM_GLOBAL_HOST_TO_GLOBAL_DEVICE, {}), BM_OK);
    EXPECT_EQ(device[0], 0UL);
    EXPECT_EQ(device[1], host[1]);
    EXPECT_EQ(params.src, src);
    EXPECT_EQ(params.dest, dst);
    op_.TransformVa(src, dst, HYBM_GLOBAL_HOST_TO_GLOBAL_DEVICE);
    EXPECT_EQ(src, host + 1);
    EXPECT_EQ(dst, device + 1);
    params.dataSize += 1UL;
    EXPECT_EQ(op_.DataCopy(params, HYBM_GLOBAL_HOST_TO_GLOBAL_DEVICE, {}), BM_INVALID_PARAM);
}

TEST_F(HybmDataOpHalMemcpyTest, EntityWaitsBeforeReleasingAddresses)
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

TEST_F(HybmDataOpHalMemcpyTest, AsyncWaitConsumesHandleOnce)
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

TEST_F(HybmDataOpHalMemcpyTest, StagedD2DHandlesTailAndKeepsBufferUntilWait)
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

TEST_F(HybmDataOpHalMemcpyTest, AsyncBatchKeepsDependentCopiesInOrder)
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

TEST_F(HybmDataOpHalMemcpyTest, RejectsGvaWithoutLocalMapping)
{
    auto &mgr = HybmVaManager::GetInstance();
    const AllocatedGvaInfo remote{{DEVICE_GVA, 0, 0, PAGE_BYTES, HYBM_MEM_TYPE_DEVICE}, LOCAL_RANK, PEER_RANK};
    ASSERT_EQ(mgr.AddVaInfo(remote, true), BM_OK);
    uint64_t src = 1UL;
    hybm_copy_params params{&src, reinterpret_cast<void *>(DEVICE_GVA), sizeof(src)};
    EXPECT_EQ(op_.DataCopy(params, H2D, {}), BM_INVALID_PARAM);
}

TEST_F(HybmDataOpHalMemcpyTest, OnlyCrossCardPinnedHostNeedsStaging)
{
    auto &mgr = HybmVaManager::GetInstance();
    AllocatedGvaInfo remote{{DEVICE_GVA, DEVICE_GVA, 0, PAGE_BYTES, HYBM_MEM_TYPE_DEVICE}, LOCAL_RANK, PEER_RANK};
    constexpr uint64_t pinned = HYBM_HBM_START_ADDR + PAGE_BYTES;
    ASSERT_EQ(mgr.AddVaInfo(remote), BM_OK);
    EXPECT_FALSE(op_.sdma310p_->NeedsHostStaging(pinned, DEVICE_GVA));
    mgr.RemoveOneVaInfo(DEVICE_GVA);
    remote.crossCard = true;
    ASSERT_EQ(mgr.AddVaInfo(remote), BM_OK);
    EXPECT_TRUE(op_.sdma310p_->NeedsHostStaging(pinned, DEVICE_GVA));
    EXPECT_FALSE(op_.sdma310p_->NeedsHostStaging(HYBM_HBM_END_ADDR, DEVICE_GVA));
}

TEST_F(HybmDataOpHalMemcpyTest, StagedHostCopiesAndFailedRead)
{
    uint64_t src = 1UL;
    uint64_t dev = 0UL;
    uint64_t dst = 0UL;
    ASSERT_EQ(op_.sdma310p_->CopyStaged({&src, &dev, sizeof(src)}, false, true, false), BM_OK);
    ASSERT_EQ(op_.sdma310p_->CopyStaged({&dev, &dst, sizeof(src)}, true, false, false), BM_OK);
    ASSERT_EQ(dst, src);
    dst = 0UL;
    DlHalApi::pHalMemCpyAsync = [](DVdeviceptr, size_t, DVdeviceptr, size_t, uint64_t *) { return COPY_ERROR; };
    EXPECT_EQ(op_.sdma310p_->CopyStaged({&dev, &dst, sizeof(src)}, true, false, false), COPY_ERROR);
    EXPECT_EQ(dst, 0UL);
}

TEST_F(HybmDataOpHalMemcpyTest, SubmissionAndWaitErrorsDoNotReplayCopy)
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

TEST_F(HybmDataOpHalMemcpyTest, SyncCopyReportsHalErrorsBeforeReturning)
{
    uint64_t src = 1UL;
    uint64_t dst = 0UL;
    hybm_copy_params params{&src, &dst, sizeof(src)};
    DlHalApi::pHalMemCpyAsync = [](DVdeviceptr, size_t, DVdeviceptr, size_t, uint64_t *) { return COPY_ERROR; };
    EXPECT_EQ(op_.DataCopy(params, H2D, {}), COPY_ERROR);
    DlHalApi::pHalMemCpyAsync = [](DVdeviceptr, size_t, DVdeviceptr, size_t, uint64_t *fd) {
        *fd = 0UL;
        return BM_OK;
    };
    DlHalApi::pHalMemCpyAsyncWaitFinish = [](uint64_t) { return COPY_ERROR; };
    EXPECT_EQ(op_.DataCopy(params, D2H, {}), COPY_ERROR);
    EXPECT_EQ(op_.Wait(0), BM_OK);
    EXPECT_EQ(dst, 0UL);
}

TEST_F(HybmDataOpHalMemcpyTest, FailedBatchStopsAtFirstError)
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

TEST_F(HybmDataOpHalMemcpyTest, ExternalStreamFailurePreventsCopy)
{
    uint64_t src = 1UL;
    uint64_t dst = 0UL;
    hybm_copy_params params{&src, &dst, sizeof(src)};
    async_.stream = &src;
    MOCKER(DlRtApi::LoadLibrary).stubs().will(returnValue(BM_OK));
    DlRtApi::pRtStreamSynchronize = nullptr;
    EXPECT_EQ(op_.DataCopy(params, H2D, async_), BM_UNDER_API_UNLOAD);
    DlRtApi::pRtStreamSynchronize = [](void *) { return COPY_ERROR; };
    EXPECT_EQ(op_.DataCopy(params, H2D, async_), COPY_ERROR);
    EXPECT_EQ(dst, 0UL);
}

TEST_F(HybmDataOpHalMemcpyTest, ExternalStreamBatchCompletesBeforeReturning)
{
    uint64_t src = 1UL;
    uint64_t first = 0UL;
    uint64_t second = 0UL;
    void *sources[]{&src, &src};
    void *destinations[]{&first, &second};
    const uint64_t sizes[]{sizeof(src), sizeof(src)};
    hybm_batch_copy_params batch{sources, destinations, sizes, 2U};
    async_.stream = &src;
    MOCKER(DlRtApi::LoadLibrary).stubs().will(returnValue(BM_OK));
    // 流中的前序任务更新源数据。两项都应读到更新后的值，且整个批次只等待一次。
    DlRtApi::pRtStreamSynchronize = [](void *stream) {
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
