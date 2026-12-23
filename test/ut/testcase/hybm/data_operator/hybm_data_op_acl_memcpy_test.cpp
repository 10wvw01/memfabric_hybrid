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

/* P3 UT：HostDataOpAclMemcpy(310P aclrtMemcpy 算子)。
 * ACL stub 提供默认实现、同步失败注入与调用计数，中转和同卡路径使用 AscendApiImpl 成员 mock。
 */
#include <gtest/gtest.h>
#include <dlfcn.h>
#include <mockcpp/mockcpp.hpp>
#include <cstring>
#include <vector>
#include "hybm_va_manager.h"
#include "vendor/vendor_api.h"

#define MOCKER_CPP(api, TT) MOCKCPP_NS::mockAPI(#api, reinterpret_cast<TT>(api))

#define private   public
#define protected public
#include "hybm_data_op_acl_memcpy.h"
#undef private
#undef protected

#include "hybm.h"

namespace ock {
namespace mf {
namespace {
/* ACL stub 由 VendorApi 加载，测试经 dlsym 取注入标志/计数器 */
int32_t *StubSym(const char *name)
{
    void *h = dlopen("libascendcl.so", RTLD_LAZY);
    return reinterpret_cast<int32_t *>(dlsym(h, name));
}
} // namespace

class HybmDataOpAclMemcpyTest : public testing::Test {
protected:
    void SetUp() override
    {
        GlobalMockObject::reset();
        Result ret = hybm_init(0, 0);
        ASSERT_EQ(ret, BM_OK) << "hybm_init failed, ret=" << ret;
        auto *fail = StubSym("g_stubSyncStreamFail");
        ASSERT_NE(fail, nullptr) << "stub g_stubSyncStreamFail not found";
        *fail = 0;
    }
    void TearDown() override
    {
        for (const char *sym : {"g_stubSyncStreamFail", "g_stubSetCurrentContextFail", "g_stubSetDeviceFail"}) {
            auto *flag = StubSym(sym);
            if (flag != nullptr) {
                *flag = 0;
            }
        }
        GlobalMockObject::verify();
        GlobalMockObject::reset();
        hybm_uninit();
    }

    hybm_copy_params MakeParams(void *dst, void *src, uint64_t size)
    {
        hybm_copy_params p{};
        p.dest = dst;
        p.src = src;
        p.dataSize = size;
        return p;
    }
};

TEST_F(HybmDataOpAclMemcpyTest, InitializeAndUninitialize)
{
    HostDataOpAclMemcpy op(0);
    ASSERT_EQ(op.Initialize(), BM_OK);
    ASSERT_EQ(op.Initialize(), BM_OK); // 幂等
    op.UnInitialize();
    ASSERT_FALSE(op.inited_);
    op.UnInitialize(); // 重复 UnInit 安全
}

TEST_F(HybmDataOpAclMemcpyTest, DataCopyBeforeInitRejected)
{
    HostDataOpAclMemcpy op(0);
    auto params = MakeParams(nullptr, nullptr, 16);
    ASSERT_EQ(op.DataCopy(params, HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE, {}), BM_NOT_INITIALIZED);
}

TEST_F(HybmDataOpAclMemcpyTest, SupportedDirections)
{
    /* stub 的 aclrtMemcpy/aclrtMemcpyAsync 为直通 no-op(不搬运数据), 本用例校验方向分派与返回码 */
    HostDataOpAclMemcpy op(0);
    ASSERT_EQ(op.Initialize(), BM_OK);

    uint64_t hostBuf[4] = {1, 2, 3, 4};
    uint64_t devBuf[4] = {0};
    ExtOptions options{};

    // H2D(LH2GD/LH2GH): async aclrtMemcpyAsync + SyncStream 路径
    auto p1 = MakeParams(devBuf, hostBuf, sizeof(hostBuf));
    ASSERT_EQ(op.DataCopy(p1, HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE, options), BM_OK);
    auto p1b = MakeParams(devBuf, hostBuf, sizeof(hostBuf));
    ASSERT_EQ(op.DataCopy(p1b, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options), BM_OK);
    // D2H(GD2LH/GH2LH): async aclrtMemcpyAsync + SyncStream 路径
    auto p2 = MakeParams(hostBuf, reinterpret_cast<void *>(devBuf), sizeof(devBuf));
    ASSERT_EQ(op.DataCopy(p2, HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST, options), BM_OK);
    auto p2b = MakeParams(hostBuf, reinterpret_cast<void *>(devBuf), sizeof(devBuf));
    ASSERT_EQ(op.DataCopy(p2b, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options), BM_OK);

    // D2D(GD2GD/LD2GD/GD2LD): async MemcpyAsync + SynchronizeStream 路径
    uint64_t devBuf2[4] = {0};
    auto p3 = MakeParams(devBuf2, reinterpret_cast<void *>(devBuf), sizeof(devBuf));
    ASSERT_EQ(op.DataCopy(p3, HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE, options), BM_OK);
    auto p4 = MakeParams(devBuf2, reinterpret_cast<void *>(devBuf), sizeof(devBuf));
    ASSERT_EQ(op.DataCopy(p4, HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE, options), BM_OK);
    auto p5 = MakeParams(devBuf, reinterpret_cast<void *>(devBuf2), sizeof(devBuf));
    ASSERT_EQ(op.DataCopy(p5, HYBM_GLOBAL_DEVICE_TO_LOCAL_DEVICE, options), BM_OK);

    // 不支持方向拒绝(AUTO 不在 D2D/H2D/D2H 任一类)
    auto p6 = MakeParams(devBuf, hostBuf, sizeof(hostBuf));
    ASSERT_EQ(op.DataCopy(p6, HYBM_DATA_COPY_DIRECTION_AUTO, options), BM_INVALID_PARAM);
}

TEST_F(HybmDataOpAclMemcpyTest, BatchCopyAndAsyncAndWait)
{
    HostDataOpAclMemcpy op(0);
    ASSERT_EQ(op.Initialize(), BM_OK);

    uint64_t src[2][4] = {{1, 1, 1, 1}, {2, 2, 2, 2}};
    uint64_t dst[2][4] = {{0}, {0}};
    void *srcs[2] = {src[0], src[1]};
    void *dsts[2] = {dst[0], dst[1]};
    uint64_t sizes[2] = {sizeof(src[0]), sizeof(src[1])};
    hybm_batch_copy_params bp{};
    bp.sources = srcs;
    bp.destinations = dsts;
    bp.dataSizes = sizes;
    bp.batchSize = 2;
    ExtOptions options{};
    ASSERT_EQ(op.BatchDataCopy(bp, HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE, options), BM_OK);

    // async 真实异步: 提交到内部 stream + InnerWait 同步
    auto p = MakeParams(dst[0], reinterpret_cast<void *>(src[0]), sizeof(src[0]));
    ASSERT_EQ(op.DataCopyAsync(p, HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE, options), BM_OK);
    // Wait 同步内部流
    ASSERT_EQ(op.Wait(0), BM_OK);

    // batch 非法方向拒绝(AUTO 不在 D2D/H2D/D2H 任一类)
    ASSERT_EQ(op.BatchDataCopy(bp, HYBM_DATA_COPY_DIRECTION_AUTO, options), BM_INVALID_PARAM);
}

TEST_F(HybmDataOpAclMemcpyTest, TransformVaIsNoop)
{
    HostDataOpAclMemcpy op(0);
    ASSERT_EQ(op.Initialize(), BM_OK);
    void *src = reinterpret_cast<void *>(0x1234);
    void *dst = reinterpret_cast<void *>(0x5678);
    op.TransformVa(src, dst, HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE);
    ASSERT_EQ(src, reinterpret_cast<void *>(0x1234));
    ASSERT_EQ(dst, reinterpret_cast<void *>(0x5678));
}

TEST_F(HybmDataOpAclMemcpyTest, StreamRecoveryAfterSyncFailure)
{
    constexpr int64_t kStubNo = 0;
    constexpr int64_t kStubFail = 1;
    auto *fail = StubSym("g_stubSyncStreamFail");
    auto *creates = StubSym("g_stubCreateStreamCalls");
    auto *destroys = StubSym("g_stubDestroyStreamCalls");
    ASSERT_NE(creates, nullptr);
    ASSERT_NE(destroys, nullptr);

    HostDataOpAclMemcpy op(0);
    ASSERT_EQ(op.Initialize(), BM_OK);
    uint64_t src[2] = {1, 2};
    uint64_t dst[2] = {0};

    // 注入同步失败: SyncStream 销毁重建 stream(各一次), CopyD2D 回退同步 AclrtMemcpy 成功
    *fail = static_cast<int32_t>(kStubFail);
    const int32_t createBefore = *creates;
    const int32_t destroyBefore = *destroys;
    auto p1 = MakeParams(dst, src, sizeof(src));
    ASSERT_EQ(op.DataCopy(p1, HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE, {}), BM_OK);
    ASSERT_EQ(*destroys - destroyBefore, 1);
    ASSERT_EQ(*creates - createBefore, 1);

    // 恢复注入后同一算子仍可完成 D2D
    *fail = static_cast<int32_t>(kStubNo);
    auto p2 = MakeParams(dst, src, sizeof(src));
    ASSERT_EQ(op.DataCopy(p2, HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE, {}), BM_OK);
    op.UnInitialize();
}

TEST_F(HybmDataOpAclMemcpyTest, BatchD2DUsesSingleSync)
{
    auto *syncs = StubSym("g_stubSyncStreamCalls");
    ASSERT_NE(syncs, nullptr);
    HostDataOpAclMemcpy op(0);
    ASSERT_EQ(op.Initialize(), BM_OK);

    constexpr uint32_t kBatchSize = 4;
    uint64_t src[kBatchSize][2] = {{1, 1}, {2, 2}, {3, 3}, {4, 4}};
    uint64_t dst[kBatchSize][2] = {{0}, {0}, {0}, {0}};
    void *srcs[kBatchSize] = {src[0], src[1], src[2], src[3]};
    void *dsts[kBatchSize] = {dst[0], dst[1], dst[2], dst[3]};
    uint64_t sizes[kBatchSize] = {sizeof(src[0]), sizeof(src[1]), sizeof(src[2]), sizeof(src[3])};
    hybm_batch_copy_params bp{};
    bp.sources = srcs;
    bp.destinations = dsts;
    bp.dataSizes = sizes;
    bp.batchSize = kBatchSize;

    // 两阶段: N 次提交仅 1 次流同步(同一 stream 保序)
    const int32_t syncBefore = *syncs;
    ASSERT_EQ(op.BatchDataCopy(bp, HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE, {}), BM_OK);
    ASSERT_EQ(*syncs - syncBefore, 1);
    op.UnInitialize();
}
} // namespace mf
} // namespace ock

namespace ock {
namespace mf {
namespace {
Result CopyForStaging(AscendApiImpl *, void *dest, size_t, const void *src, size_t size, uint32_t, void *)
{
    std::memcpy(dest, src, size);
    return BM_OK;
}

struct DirectCopyCall {
    void *destination;
    const void *source;
    uint32_t kind;
    void *stream;
};
std::vector<DirectCopyCall> directCopyCalls;

Result RecordDirectCopy(AscendApiImpl *, void *destination, size_t, const void *source, size_t, uint32_t kind,
                        void *stream)
{
    directCopyCalls.push_back({destination, source, kind, stream});
    return BM_OK;
}
} // namespace

TEST_F(HybmDataOpAclMemcpyTest, HostStagingPreservesDataForBothDirections)
{
    MOCKER_CPP(&AscendApiImpl::MemcpyAsync,
               Result(*)(AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t, void *))
        .stubs()
        .will(invoke(CopyForStaging));
    HostDataOpAclMemcpy op(0);
    ASSERT_EQ(op.Initialize(), BM_OK);
    uint64_t source[] = {1, 2, 3, 4};
    uint64_t device[4]{};
    uint64_t dest[4]{};
    EXPECT_EQ(op.CopyWithHostStaging(device, source, sizeof(source), ACL_MEMCPY_HOST_TO_DEVICE), BM_OK);
    EXPECT_EQ(std::memcmp(device, source, sizeof(source)), 0);
    EXPECT_EQ(op.CopyWithHostStaging(dest, device, sizeof(device), ACL_MEMCPY_DEVICE_TO_HOST), BM_OK);
    EXPECT_EQ(std::memcmp(dest, source, sizeof(source)), 0);
}

TEST_F(HybmDataOpAclMemcpyTest, HostStagingChecksCrossCardDeviceAndSvmHostRange)
{
    MOCKER_CPP(&AscendApiImpl::GetSocName, AscendSocType(*)(AscendApiImpl *))
        .stubs()
        .will(returnValue(ASCEND_310P));
    auto &manager = HybmVaManager::GetInstance();
    const uint64_t remote = 0x50000000;
    AllocatedGvaInfo crossCard({{remote, remote, 0}, 4096, HYBM_MEM_TYPE_DEVICE}, AddressOwnership::Imported);
    crossCard.crossCard = true;
    ASSERT_EQ(manager.AddVaInfo(crossCard), BM_OK);
    AllocatedGvaInfo sameCard({{remote + 4096, remote + 4096, 0}, 4096, HYBM_MEM_TYPE_DEVICE},
                              AddressOwnership::Imported);
    ASSERT_EQ(manager.AddVaInfo(sameCard), BM_OK);
    HostDataOpAclMemcpy op(0);
    auto pinned = reinterpret_cast<void *>(HYBM_HBM_START_ADDR + 4096);
    EXPECT_TRUE(op.NeedsHostStaging(pinned, reinterpret_cast<void *>(remote)));
    EXPECT_FALSE(op.NeedsHostStaging(pinned, reinterpret_cast<void *>(remote + 4096)));
    EXPECT_FALSE(op.NeedsHostStaging(reinterpret_cast<void *>(0x1000), reinterpret_cast<void *>(remote)));
    EXPECT_FALSE(op.NeedsHostStaging(pinned, reinterpret_cast<void *>(0x2000)));
}

TEST_F(HybmDataOpAclMemcpyTest, SameCardPinnedHostSingleCopiesUseOriginalEndpoints)
{
    MOCKER_CPP(&AscendApiImpl::GetSocName, AscendSocType(*)(AscendApiImpl *))
        .stubs()
        .will(returnValue(ASCEND_310P));
    auto &manager = HybmVaManager::GetInstance();
    const uint64_t remote = 0x50000000;
    AllocatedGvaInfo sameCard({{remote, remote, 0}, 4096, HYBM_MEM_TYPE_DEVICE}, AddressOwnership::Imported);
    ASSERT_EQ(manager.AddVaInfo(sameCard), BM_OK);
    auto pinned = reinterpret_cast<void *>(HYBM_HBM_START_ADDR + 4096);
    auto device = reinterpret_cast<void *>(remote);
    directCopyCalls.clear();
    MOCKER_CPP(&AscendApiImpl::MemcpyAsync,
               Result(*)(AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t, void *))
        .expects(exactly(2))
        .will(invoke(RecordDirectCopy));
    HostDataOpAclMemcpy op(0);
    ASSERT_EQ(op.Initialize(), BM_OK);
    EXPECT_EQ(op.CopyH2D(device, pinned, 64), BM_OK);
    EXPECT_EQ(op.CopyD2H(pinned, device, 64), BM_OK);
    ASSERT_EQ(directCopyCalls.size(), 2U);
    EXPECT_EQ(directCopyCalls[0].source, pinned);
    EXPECT_EQ(directCopyCalls[0].destination, device);
    EXPECT_EQ(directCopyCalls[0].kind, ACL_MEMCPY_HOST_TO_DEVICE);
    EXPECT_EQ(directCopyCalls[1].source, device);
    EXPECT_EQ(directCopyCalls[1].destination, pinned);
    EXPECT_EQ(directCopyCalls[1].kind, ACL_MEMCPY_DEVICE_TO_HOST);
}

TEST_F(HybmDataOpAclMemcpyTest, SameCardPinnedHostBatchUsesSingleSync)
{
    MOCKER_CPP(&AscendApiImpl::GetSocName, AscendSocType(*)(AscendApiImpl *))
        .stubs()
        .will(returnValue(ASCEND_310P));
    auto &manager = HybmVaManager::GetInstance();
    const uint64_t remote = 0x50000000;
    AllocatedGvaInfo sameCard({{remote, remote, 0}, 4096, HYBM_MEM_TYPE_DEVICE}, AddressOwnership::Imported);
    ASSERT_EQ(manager.AddVaInfo(sameCard), BM_OK);
    auto pinned = reinterpret_cast<void *>(HYBM_HBM_START_ADDR + 4096);
    auto device = reinterpret_cast<void *>(remote);
    directCopyCalls.clear();
    MOCKER_CPP(&AscendApiImpl::MemcpyAsync,
               Result(*)(AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t, void *))
        .expects(exactly(4))
        .will(invoke(RecordDirectCopy));
    void *sources[] = {pinned, pinned, pinned, pinned};
    void *destinations[] = {device, device, device, device};
    uint64_t sizes[] = {64, 64, 64, 64};
    hybm_batch_copy_params params{sources, destinations, sizes, 4};
    HostDataOpAclMemcpy op(0);
    ASSERT_EQ(op.Initialize(), BM_OK);
    auto *syncs = StubSym("g_stubSyncStreamCalls");
    ASSERT_NE(syncs, nullptr);
    const auto before = *syncs;
    EXPECT_EQ(op.BatchDataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE, {}), BM_OK);
    EXPECT_EQ(*syncs - before, 1);
    ASSERT_EQ(directCopyCalls.size(), 4U);
    for (const auto &call : directCopyCalls) {
        EXPECT_EQ(call.source, pinned);
        EXPECT_EQ(call.destination, device);
        EXPECT_EQ(call.kind, ACL_MEMCPY_HOST_TO_DEVICE);
    }
}

TEST_F(HybmDataOpAclMemcpyTest, SameCardPinnedHostAsyncUsesUserStream)
{
    MOCKER_CPP(&AscendApiImpl::GetSocName, AscendSocType(*)(AscendApiImpl *))
        .stubs()
        .will(returnValue(ASCEND_310P));
    auto &manager = HybmVaManager::GetInstance();
    const uint64_t remote = 0x50000000;
    AllocatedGvaInfo sameCard({{remote, remote, 0}, 4096, HYBM_MEM_TYPE_DEVICE}, AddressOwnership::Imported);
    ASSERT_EQ(manager.AddVaInfo(sameCard), BM_OK);
    auto pinned = reinterpret_cast<void *>(HYBM_HBM_START_ADDR + 4096);
    auto device = reinterpret_cast<void *>(remote);
    auto stream = reinterpret_cast<void *>(0x1234);
    directCopyCalls.clear();
    MOCKER_CPP(&AscendApiImpl::MemcpyAsync,
               Result(*)(AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t, void *))
        .expects(once())
        .will(invoke(RecordDirectCopy));
    MOCKER_CPP(&AscendApiImpl::SynchronizeStream, Result(*)(AscendApiImpl *, void *)).expects(never());
    HostDataOpAclMemcpy op(0);
    ASSERT_EQ(op.Initialize(), BM_OK);
    ExtOptions options{};
    options.stream = stream;
    auto params = MakeParams(device, pinned, 64);
    EXPECT_EQ(op.DataCopyAsync(params, HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE, options), BM_OK);
    ASSERT_EQ(directCopyCalls.size(), 1U);
    EXPECT_EQ(directCopyCalls[0].source, pinned);
    EXPECT_EQ(directCopyCalls[0].destination, device);
    EXPECT_EQ(directCopyCalls[0].stream, stream);
}

TEST_F(HybmDataOpAclMemcpyTest, HostStagingFailurePreservesDestination)
{
    MOCKER_CPP(&AscendApiImpl::MemcpyAsync,
               Result(*)(AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t, void *))
        .stubs()
        .will(returnValue(BM_ERROR));
    HostDataOpAclMemcpy op(0);
    ASSERT_EQ(op.Initialize(), BM_OK);
    uint64_t source = 1;
    uint64_t dest = 2;
    EXPECT_EQ(op.CopyWithHostStaging(&dest, &source, sizeof(source), ACL_MEMCPY_DEVICE_TO_HOST), BM_ERROR);
    EXPECT_EQ(dest, 2U);
}

TEST_F(HybmDataOpAclMemcpyTest, HostStagingUsesAndWaitsForExternalStream)
{
    auto external = reinterpret_cast<void *>(0x1234);
    MOCKER_CPP(&AscendApiImpl::MemcpyAsync,
               Result(*)(AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t, void *))
        .expects(once())
        .with(any(), any(), any(), any(), any(), eq(static_cast<uint32_t>(ACL_MEMCPY_HOST_TO_DEVICE)), eq(external))
        .will(invoke(CopyForStaging));
    MOCKER_CPP(&AscendApiImpl::SynchronizeStream, Result(*)(AscendApiImpl *, void *))
        .expects(once())
        .with(any(), eq(external))
        .will(returnValue(BM_OK));
    HostDataOpAclMemcpy op(0);
    uint64_t source = 7;
    uint64_t dest = 0;
    EXPECT_EQ(op.CopyWithHostStaging(&dest, &source, sizeof(source), ACL_MEMCPY_HOST_TO_DEVICE, external), BM_OK);
    EXPECT_EQ(dest, source);
}
} // namespace mf
} // namespace ock
