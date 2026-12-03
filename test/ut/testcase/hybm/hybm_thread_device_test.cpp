/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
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

#include <atomic>
#include <cstdint>
#include <thread>

#include <sys/syscall.h>
#include <unistd.h>

#include "hybm_def.h"

#define private public
#include "hybm_entity_default.h"
#include "hybm_gva.h"
#include "dl_api.h"
#include "vendor/vendor_api.h"
#include "vendor/ascend/dl_hal_api.h"
#undef private

namespace {
using namespace ock::mf;

static AscendApiImpl &AscendRtApi()
{
    return *static_cast<AscendApiImpl *>(VendorApi::Api());
}

constexpr int32_t INIT_DEVICE_ID = 0;
constexpr int32_t OTHER_DEVICE_ID = 1;

// 假 ACL 状态：currentDevice 为线程级（aclrtSetDevice 是线程语义），计数为进程级
thread_local int32_t currentDevice = OTHER_DEVICE_ID;
std::atomic<int32_t> gSetCalls{0};
std::atomic<int32_t> gResetCalls{0};
std::atomic<int32_t> gResetDev0{0};
std::atomic<int32_t> gResetDev1{0};
std::atomic<int32_t> gSetResult{0};
std::atomic<int32_t> gResetResult{0};
std::atomic<int64_t> gResetTid{0};
// 记录 Reset 被调用时 ACL 符号是否仍然可用，用于验证 Reset 早于 CleanupLibrary
std::atomic<bool> gResetWhileLoaded{false};
// 模拟 ACL 进程级引用计数：只有减到 0 才真正释放 Device
std::atomic<int32_t> gDeviceRefCount{0};
std::atomic<int32_t> gDeviceReleaseCalls{0};

int32_t FakeGetDevice(int32_t *device)
{
    *device = currentDevice;
    return 0;
}

int32_t FakeSetDevice(int32_t device)
{
    ++gSetCalls;
    if (gSetResult.load() == 0) {
        currentDevice = device;
        ++gDeviceRefCount;
    }
    return gSetResult.load();
}

int32_t FakeResetDevice(int32_t device)
{
    ++gResetCalls;
    if (gResetResult.load() == 0) {
        if (--gDeviceRefCount == 0) {
            ++gDeviceReleaseCalls;
        }
    }
    if (device == INIT_DEVICE_ID) {
        ++gResetDev0;
    } else if (device == OTHER_DEVICE_ID) {
        ++gResetDev1;
    }
    gResetTid.store(static_cast<int64_t>(syscall(SYS_gettid)));
    gResetWhileLoaded.store(AscendRtApi().pAclrtSetDevice_ != nullptr);
    return gResetResult.load();
}

struct AclDeviceFunctionsGuard {
    aclrtGetDeviceFunc oldGetDevice{AscendRtApi().pAclrtGetDevice_};
    aclrtSetDeviceFunc oldSetDevice{AscendRtApi().pAclrtSetDevice_};
    aclrtResetDeviceFunc oldResetDevice{AscendRtApi().pAclrtResetDevice_};

    AclDeviceFunctionsGuard()
    {
        ResetFakeState();
        AscendRtApi().pAclrtGetDevice_ = FakeGetDevice;
        AscendRtApi().pAclrtSetDevice_ = FakeSetDevice;
        AscendRtApi().pAclrtResetDevice_ = FakeResetDevice;
    }

    ~AclDeviceFunctionsGuard()
    {
        // 先确保假 Reset 可用，归还本线程遗留计数，避免污染后续用例
        AscendRtApi().pAclrtResetDevice_ = FakeResetDevice;
        AscendRtApi().ResetOwnedDevices();
        AscendRtApi().pAclrtGetDevice_ = oldGetDevice;
        AscendRtApi().pAclrtSetDevice_ = oldSetDevice;
        AscendRtApi().pAclrtResetDevice_ = oldResetDevice;
    }

    static void ResetFakeState()
    {
        currentDevice = OTHER_DEVICE_ID;
        gSetCalls = 0;
        gResetCalls = 0;
        gResetDev0 = 0;
        gResetDev1 = 0;
        gSetResult = 0;
        gResetResult = 0;
        gResetTid = 0;
        gResetWhileLoaded = false;
        gDeviceRefCount = 0;
        gDeviceReleaseCalls = 0;
    }
};

class HybmThreadDeviceTest : public testing::Test {
public:
    void SetUp() override
    {
        ASSERT_EQ(hybm_init(INIT_DEVICE_ID, 0), BM_OK);
    }

    void TearDown() override
    {
        hybm_uninit();
    }
};

TEST_F(HybmThreadDeviceTest, RestoresDeviceAfterExternalSwitch)
{
    AclDeviceFunctionsGuard guard;
    MemEntityDefault entity(INIT_DEVICE_ID);
    ASSERT_EQ(entity.SetThreadAclDevice(), BM_OK);
    ASSERT_EQ(currentDevice, INIT_DEVICE_ID);
    ASSERT_EQ(gSetCalls.load(), 1);

    // Simulate another runtime releasing an event and restoring its cached device.
    currentDevice = OTHER_DEVICE_ID;
    ASSERT_EQ(entity.SetThreadAclDevice(), BM_OK);
    EXPECT_EQ(currentDevice, INIT_DEVICE_ID);
    EXPECT_EQ(gSetCalls.load(), 2);

    ASSERT_EQ(entity.SetThreadAclDevice(), BM_OK);
    EXPECT_EQ(gSetCalls.load(), 2);
}

TEST_F(HybmThreadDeviceTest, PropagatesRebindFailureAfterSuccess)
{
    AclDeviceFunctionsGuard guard;
    MemEntityDefault entity(INIT_DEVICE_ID);
    ASSERT_EQ(entity.SetThreadAclDevice(), BM_OK);
    currentDevice = OTHER_DEVICE_ID;
    gSetResult = BM_ERROR;

    EXPECT_EQ(entity.SetThreadAclDevice(), BM_ERROR);
    EXPECT_EQ(currentDevice, OTHER_DEVICE_ID);
    EXPECT_EQ(gSetCalls.load(), 2);

    gSetResult = 0;
    EXPECT_EQ(entity.SetThreadAclDevice(), BM_OK);
    EXPECT_EQ(currentDevice, INIT_DEVICE_ID);
}

/* UT-01：去重分支（当前线程已绑定同一 device）不计次 */
TEST(HybmDeviceRefTest, SameDeviceSetIsNotCounted)
{
    AclDeviceFunctionsGuard guard;
    currentDevice = INIT_DEVICE_ID;

    EXPECT_EQ(VendorApi::Api()->SetDevice(INIT_DEVICE_ID), BM_OK);
    EXPECT_EQ(gSetCalls.load(), 0);
    VendorApi::Api()->ResetOwnedDevices();
    EXPECT_EQ(gResetCalls.load(), 0);
}

/* UT-02：正常配对，Reset 参数等于 Set 的 deviceId */
TEST(HybmDeviceRefTest, ActualSetIsCountedAndReset)
{
    AclDeviceFunctionsGuard guard;

    ASSERT_EQ(VendorApi::Api()->SetDevice(INIT_DEVICE_ID), BM_OK);
    EXPECT_EQ(gSetCalls.load(), 1);
    EXPECT_EQ(AscendRtApi().OutstandingDeviceRefs(), 1);

    VendorApi::Api()->ResetOwnedDevices();
    EXPECT_EQ(gResetCalls.load(), 1);
    EXPECT_EQ(gResetDev0.load(), 1);
    EXPECT_EQ(AscendRtApi().OutstandingDeviceRefs(), 0);
}

/* UT-03：force=true 每次调用都计次 */
TEST(HybmDeviceRefTest, ForceSetIsCountedPerCall)
{
    AclDeviceFunctionsGuard guard;

    ASSERT_EQ(VendorApi::Api()->SetDevice(INIT_DEVICE_ID, true), BM_OK);
    ASSERT_EQ(VendorApi::Api()->SetDevice(INIT_DEVICE_ID, true), BM_OK);
    ASSERT_EQ(VendorApi::Api()->SetDevice(INIT_DEVICE_ID, true), BM_OK);

    VendorApi::Api()->ResetOwnedDevices();
    EXPECT_EQ(gSetCalls.load(), 3);
    EXPECT_EQ(gResetCalls.load(), 3);
    EXPECT_EQ(gResetDev0.load(), 3);
    EXPECT_EQ(AscendRtApi().OutstandingDeviceRefs(), 0);
}

/* UT-04：同线程多卡（provider accept 线程按 userId 切换）分别归还 */
TEST(HybmDeviceRefTest, MultiDeviceInOneThread)
{
    AclDeviceFunctionsGuard guard;

    ASSERT_EQ(VendorApi::Api()->SetDevice(INIT_DEVICE_ID, true), BM_OK);
    ASSERT_EQ(VendorApi::Api()->SetDevice(INIT_DEVICE_ID, true), BM_OK);
    ASSERT_EQ(VendorApi::Api()->SetDevice(OTHER_DEVICE_ID, true), BM_OK);

    VendorApi::Api()->ResetOwnedDevices();
    EXPECT_EQ(gResetDev0.load(), 2);
    EXPECT_EQ(gResetDev1.load(), 1);
    EXPECT_EQ(AscendRtApi().OutstandingDeviceRefs(), 0);
}

/* UT-05：aclrtSetDevice 失败不记账 */
TEST(HybmDeviceRefTest, SetFailureIsNotCounted)
{
    AclDeviceFunctionsGuard guard;
    gSetResult = BM_ERROR;

    EXPECT_NE(VendorApi::Api()->SetDevice(INIT_DEVICE_ID, true), BM_OK);
    EXPECT_EQ(AscendRtApi().OutstandingDeviceRefs(), 0);

    gSetResult = 0;
    VendorApi::Api()->ResetOwnedDevices();
    EXPECT_EQ(gResetCalls.load(), 0);
}

/* UT-06：aclrtResetDevice 失败时计数仍归零，不重试死循环 */
TEST(HybmDeviceRefTest, ResetFailureClearsCountAndLogs)
{
    AclDeviceFunctionsGuard guard;
    ASSERT_EQ(VendorApi::Api()->SetDevice(INIT_DEVICE_ID, true), BM_OK);
    gResetResult = -1;

    VendorApi::Api()->ResetOwnedDevices();
    EXPECT_EQ(gResetCalls.load(), 1);
    EXPECT_EQ(AscendRtApi().OutstandingDeviceRefs(), 0);

    gResetResult = 0;
    VendorApi::Api()->ResetOwnedDevices();
    EXPECT_EQ(gResetCalls.load(), 1);
}

/* UT-07：线程自治，跨线程 Reset 无效 */
TEST(HybmDeviceRefTest, ThreadOwnershipIsolation)
{
    AclDeviceFunctionsGuard guard;
    std::atomic<int64_t> workerTid{0};

    std::thread worker([&workerTid]() {
        workerTid.store(static_cast<int64_t>(syscall(SYS_gettid)));
        EXPECT_EQ(VendorApi::Api()->SetDevice(INIT_DEVICE_ID), BM_OK);
        VendorApi::Api()->ResetOwnedDevices();
    });
    worker.join();

    EXPECT_EQ(gSetCalls.load(), 1);
    EXPECT_EQ(gResetCalls.load(), 1);
    EXPECT_EQ(gResetTid.load(), workerTid.load());

    // 主线程没有记账，重复 Reset 不触发 ACL
    VendorApi::Api()->ResetOwnedDevices();
    EXPECT_EQ(gResetCalls.load(), 1);
    EXPECT_EQ(AscendRtApi().OutstandingDeviceRefs(), 0);
}

/* UT-08：重复调用幂等 */
TEST(HybmDeviceRefTest, DoubleResetIsNoop)
{
    AclDeviceFunctionsGuard guard;
    ASSERT_EQ(VendorApi::Api()->SetDevice(INIT_DEVICE_ID, true), BM_OK);

    VendorApi::Api()->ResetOwnedDevices();
    VendorApi::Api()->ResetOwnedDevices();
    EXPECT_EQ(gResetCalls.load(), 1);
}

/* UT-09：Reset 符号置空后为 no-op，不崩溃 */
TEST(HybmDeviceRefTest, ResetAfterCleanupIsNoop)
{
    AclDeviceFunctionsGuard guard;
    ASSERT_EQ(VendorApi::Api()->SetDevice(INIT_DEVICE_ID, true), BM_OK);

    AscendRtApi().pAclrtResetDevice_ = nullptr;
    VendorApi::Api()->ResetOwnedDevices();
    EXPECT_EQ(gResetCalls.load(), 0);
    // 账本保留，等符号恢复后仍可归还
    EXPECT_EQ(AscendRtApi().OutstandingDeviceRefs(), 1);
}

/* UT-10：归还未记账的 device 不崩溃、下溢有保护 */
TEST(HybmDeviceRefTest, OutstandingUnderflowIsGuarded)
{
    AclDeviceFunctionsGuard guard;

    EXPECT_NE(VendorApi::Api()->ResetDevice(INIT_DEVICE_ID), BM_OK);
    EXPECT_NE(VendorApi::Api()->ResetDevice(INIT_DEVICE_ID), BM_OK);
    EXPECT_EQ(gResetCalls.load(), 0);
    EXPECT_EQ(AscendRtApi().OutstandingDeviceRefs(), 0);
}

/* UT-11：首次 hybm_init 失败时归还设备，且发生在 CleanupLibrary 之前 */
TEST(HybmDeviceRefTest, HybmInitFailureResetsBeforeCleanup)
{
    // 先加载库，避免 hybm_init 内部 LoadLibrary 覆盖下面注入的假 ACL 函数
    ASSERT_EQ(DlApi::LoadLibrary(HybmGetGvaVersion()), BM_OK);
    AclDeviceFunctionsGuard guard;

    auto oldReserve = DlHalApi::pHalMemAddressReserve;
    DlHalApi::pHalMemAddressReserve = [](void **, size_t, size_t, void *, uint64_t) { return -1; };
    auto ret = hybm_init(INIT_DEVICE_ID, HYBM_FLAG_INIT_SHMEM_META);
    DlHalApi::pHalMemAddressReserve = oldReserve;

    EXPECT_NE(ret, BM_OK);
    EXPECT_EQ(gSetCalls.load(), 1);
    EXPECT_EQ(gResetCalls.load(), 1);
    EXPECT_TRUE(gResetWhileLoaded.load());
    EXPECT_EQ(AscendRtApi().OutstandingDeviceRefs(), 0);
}

/* UT-17：二次 init 失败不得归还首次 init 仍持有的引用，由最终 uninit 归还 */
TEST(HybmDeviceRefTest, SecondInitFailureKeepsFirstInitRef)
{
    ASSERT_EQ(DlApi::LoadLibrary(HybmGetGvaVersion()), BM_OK);
    AclDeviceFunctionsGuard guard;
    ASSERT_EQ(hybm_init(INIT_DEVICE_ID, 0), BM_OK);
    EXPECT_EQ(gSetCalls.load(), 1);

    // 首次 init 后线程已绑该卡，二次 SetDevice 命中去重分支，不新增引用
    currentDevice = INIT_DEVICE_ID;
    auto oldReserve = DlHalApi::pHalMemAddressReserve;
    DlHalApi::pHalMemAddressReserve = [](void **, size_t, size_t, void *, uint64_t) { return -1; };
    auto ret = hybm_init(INIT_DEVICE_ID, HYBM_FLAG_INIT_SHMEM_META);
    DlHalApi::pHalMemAddressReserve = oldReserve;

    EXPECT_NE(ret, BM_OK);
    EXPECT_EQ(gSetCalls.load(), 1);
    EXPECT_EQ(gResetCalls.load(), 0);
    EXPECT_EQ(AscendRtApi().OutstandingDeviceRefs(), 1);

    hybm_uninit();
    EXPECT_EQ(gResetCalls.load(), 1);
    EXPECT_EQ(AscendRtApi().OutstandingDeviceRefs(), 0);
}

/* UT-12：hybm_uninit 顺序为 Stream 销毁 → Reset → Cleanup */
TEST(HybmDeviceRefTest, HybmUninitOrderStreamResetCleanup)
{
    ASSERT_EQ(hybm_init(INIT_DEVICE_ID, 0), BM_OK);
    AclDeviceFunctionsGuard guard;
    ASSERT_EQ(VendorApi::Api()->SetDevice(INIT_DEVICE_ID, true), BM_OK);

    hybm_uninit();

    EXPECT_EQ(gResetCalls.load(), 1);
    EXPECT_TRUE(gResetWhileLoaded.load());
    EXPECT_EQ(AscendRtApi().OutstandingDeviceRefs(), 0);
}

/* UT-13：库自建线程出口规则 */
TEST(HybmDeviceRefTest, WorkerThreadExitResets)
{
    AclDeviceFunctionsGuard guard;
    std::atomic<int64_t> workerTid{0};

    std::thread worker([&workerTid]() {
        workerTid.store(static_cast<int64_t>(syscall(SYS_gettid)));
        EXPECT_EQ(VendorApi::Api()->SetDevice(INIT_DEVICE_ID, true), BM_OK);
        EXPECT_EQ(VendorApi::Api()->SetDevice(INIT_DEVICE_ID, true), BM_OK);
        VendorApi::Api()->ResetOwnedDevices();
    });
    worker.join();

    EXPECT_EQ(gResetCalls.load(), 2);
    EXPECT_EQ(gResetTid.load(), workerTid.load());
    EXPECT_EQ(AscendRtApi().OutstandingDeviceRefs(), 0);
}

/* UT-14：RAII guard 覆盖提前 return */
TEST(HybmDeviceRefTest, EarlyReturnPathStillResets)
{
    AclDeviceFunctionsGuard guard;
    ASSERT_EQ(VendorApi::Api()->SetDevice(INIT_DEVICE_ID, true), BM_OK);

    auto earlyReturn = []() {
        ThreadDeviceRefsResetGuard deviceRefsGuard;
        return 1;
    };
    EXPECT_EQ(earlyReturn(), 1);
    EXPECT_EQ(gResetCalls.load(), 1);
    EXPECT_EQ(AscendRtApi().OutstandingDeviceRefs(), 0);
}

/* UT-15：库线程退出只还自己的账，其他线程仍持有的 Device 不会被释放 */
TEST(HybmDeviceRefTest, ThreadExitKeepsOtherThreadsRef)
{
    AclDeviceFunctionsGuard guard;
    ASSERT_EQ(VendorApi::Api()->SetDevice(INIT_DEVICE_ID, true), BM_OK);
    EXPECT_EQ(gDeviceRefCount.load(), 1);

    std::thread worker([]() {
        EXPECT_EQ(VendorApi::Api()->SetDevice(INIT_DEVICE_ID, true), BM_OK);
        VendorApi::Api()->ResetOwnedDevices();
    });
    worker.join();

    EXPECT_EQ(gResetCalls.load(), 1);
    EXPECT_EQ(gDeviceRefCount.load(), 1);
    EXPECT_EQ(gDeviceReleaseCalls.load(), 0);

    VendorApi::Api()->ResetOwnedDevices();
    EXPECT_EQ(gDeviceRefCount.load(), 0);
    EXPECT_EQ(gDeviceReleaseCalls.load(), 1);
}

/* UT-16：应用已绑定同卡时，init/uninit 既不新增也不释放应用自己的绑定 */
TEST(HybmDeviceRefTest, ExternalBindingIsNotReleasedByInitAndUninit)
{
    ASSERT_EQ(DlApi::LoadLibrary(HybmGetGvaVersion()), BM_OK);
    AclDeviceFunctionsGuard guard;
    currentDevice = INIT_DEVICE_ID;
    ++gDeviceRefCount;

    ASSERT_EQ(hybm_init(INIT_DEVICE_ID, 0), BM_OK);
    EXPECT_EQ(gSetCalls.load(), 0);
    hybm_uninit();

    EXPECT_EQ(gResetCalls.load(), 0);
    EXPECT_EQ(gDeviceRefCount.load(), 1);
    EXPECT_EQ(gDeviceReleaseCalls.load(), 0);
}
} // namespace
