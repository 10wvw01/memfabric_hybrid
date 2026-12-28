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
#include <cstring>
#include "hybm_data_operator.h"

#define private public
#include "vendor/ascend/dl_hal_api.h"
#include "hybm_hwts_sdma_engine.h"
#undef private

namespace ock {
namespace mf {
namespace {
uint32_t waits = 0;
bool failCopy = false;

class HybmHwtsSdmaEngineTest : public testing::Test {
protected:
    void SetUp() override
    {
        waits = 0;
        failCopy = false;
        DlHalApi::pHalMemCpyAsync = [](DVdeviceptr dst, size_t, DVdeviceptr src, size_t size, uint64_t *fd) {
            if (failCopy) {
                return static_cast<DVresult>(1);
            }
            std::memcpy(reinterpret_cast<void *>(dst), reinterpret_cast<const void *>(src), size);
            *fd = 17;
            return static_cast<DVresult>(0);
        };
        DlHalApi::pHalMemCpyAsyncWaitFinish = [](uint64_t fd) {
            ++waits;
            return static_cast<DVresult>(fd == 17 ? 0 : 1);
        };
    }

    void TearDown() override
    {
        DlHalApi::pHalMemCpyAsync = copy_;
        DlHalApi::pHalMemCpyAsyncWaitFinish = wait_;
    }

    HalMemCpyAsyncFunc copy_ = DlHalApi::pHalMemCpyAsync;
    HalMemCpyAsyncWaitFinishFunc wait_ = DlHalApi::pHalMemCpyAsyncWaitFinish;
    HwtsSdmaEngine engine_{0};
};

TEST_F(HybmHwtsSdmaEngineTest, MissingWaitSymbolRejectsInitialization)
{
    DlHalApi::pHalMemCpyAsyncWaitFinish = nullptr;
    EXPECT_EQ(engine_.Initialize(), BM_UNDER_API_UNLOAD);
}

TEST_F(HybmHwtsSdmaEngineTest, RejectsInvalidBatchAndHostOnlyDirection)
{
    hybm_batch_copy_params batch{};
    EXPECT_EQ(engine_.Submit(batch, HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE, {}), BM_INVALID_PARAM);
    EXPECT_FALSE(HwtsSdmaEngine::Supports(HYBM_GLOBAL_HOST_TO_GLOBAL_HOST));
    EXPECT_TRUE(HwtsSdmaEngine::Supports(HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE));
}

TEST_F(HybmHwtsSdmaEngineTest, WaitConsumesHalHandleOnce)
{
    uint64_t src = 42;
    uint64_t dst = 0;
    ASSERT_EQ(engine_.Initialize(), BM_OK);
    ASSERT_EQ(engine_.CopyDevice(reinterpret_cast<uint64_t>(&dst), reinterpret_cast<uint64_t>(&src),
                                 sizeof(src), true), BM_OK);
    EXPECT_EQ(waits, 0U);
    EXPECT_EQ(engine_.Wait(), BM_OK);
    EXPECT_EQ(engine_.Wait(), BM_OK);
    EXPECT_EQ(waits, 1U);
    EXPECT_EQ(dst, src);
    engine_.UnInitialize();
}

TEST_F(HybmHwtsSdmaEngineTest, SynchronousCopyWaitsBeforeReturn)
{
    uint64_t src = 33;
    uint64_t dst = 0;
    ASSERT_EQ(engine_.Initialize(), BM_OK);
    ASSERT_EQ(engine_.CopyDevice(reinterpret_cast<uint64_t>(&dst), reinterpret_cast<uint64_t>(&src),
                                 sizeof(src), false), BM_OK);
    EXPECT_EQ(waits, 1U);
    EXPECT_EQ(dst, src);
    engine_.UnInitialize();
    EXPECT_EQ(waits, 1U);
}

TEST_F(HybmHwtsSdmaEngineTest, FailedSubmissionLeavesNoHandle)
{
    uint64_t src = 1;
    uint64_t dst = 0;
    ASSERT_EQ(engine_.Initialize(), BM_OK);
    failCopy = true;
    EXPECT_NE(engine_.CopyDevice(reinterpret_cast<uint64_t>(&dst), reinterpret_cast<uint64_t>(&src),
                                 sizeof(src), true), BM_OK);
    EXPECT_EQ(engine_.Wait(), BM_OK);
    EXPECT_EQ(waits, 0U);
    engine_.UnInitialize();
}

TEST_F(HybmHwtsSdmaEngineTest, FailedMarkerReadPreservesQueueForRetry)
{
    constexpr size_t bytes = (HwtsSdmaEngine::MARKER_VALUES + 1) * HwtsSdmaEngine::MARKER_STRIDE;
    uint64_t markers[bytes / sizeof(uint64_t)]{};
    engine_.markers_ = markers;
    engine_.pending_ = HwtsSdmaEngine::Pending::HWTS;
    engine_.queuedGroups_ = 1;
    engine_.expected_ = 0;
    failCopy = true;
    engine_.UnInitialize();
    EXPECT_EQ(engine_.markers_, markers);
    EXPECT_EQ(engine_.queuedGroups_, 1U);
    EXPECT_EQ(engine_.pending_, HwtsSdmaEngine::Pending::HWTS);
    failCopy = false;
    EXPECT_EQ(engine_.Wait(), BM_OK);
    EXPECT_EQ(engine_.queuedGroups_, 0U);
    EXPECT_EQ(engine_.pending_, HwtsSdmaEngine::Pending::NONE);
    engine_.markers_ = nullptr;
}
} // namespace
} // namespace mf
} // namespace ock
