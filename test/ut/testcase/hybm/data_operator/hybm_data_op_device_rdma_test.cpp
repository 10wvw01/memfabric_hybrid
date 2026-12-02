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
#include "hybm_data_op_test_helper.h"
#include <gtest/gtest.h>
#include <mockcpp/mockcpp.hpp>
#include <sys/mman.h>
#include <cstdlib>
#include <cstring>

#define private public
#include "hybm_data_op_device_rdma.h"
#undef private
#include "hybm_transport_manager.h"
#include "vendor/vendor_api.h"
#include "vendor/ascend/dl_hal_api.h"
#include "hybm_functions.h"
#include "hybm_gva.h"
#include "hybm_stream_manager.h"
#include "mf_env_util.h"

#define MOCKER_CPP(api, TT) MOCKCPP_NS::mockAPI(#api, reinterpret_cast<TT>(api))

static void *g_mockParamSpace = nullptr;
static void *g_mockOutput = nullptr;

static void InitMockAddresses()
{
    constexpr uint64_t MOCK_PARAM_SPACE_SIZE = 64 * 1024 * 1024 + 256 * 1024;
    g_mockParamSpace = mmap(nullptr, MOCK_PARAM_SPACE_SIZE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    g_mockOutput = mmap(nullptr, 4096UL, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
}

static void CleanupMockAddresses()
{
    if (g_mockParamSpace != nullptr && g_mockParamSpace != MAP_FAILED) {
        munmap(g_mockParamSpace, 4096UL);
        g_mockParamSpace = nullptr;
    }
    if (g_mockOutput != nullptr && g_mockOutput != MAP_FAILED) {
        munmap(g_mockOutput, 4096UL);
        g_mockOutput = nullptr;
    }
}

// 模拟 HalMemAlloc 函数的实现
static int HalMemAllocStub(void **ptr, uint64_t size, uint64_t flag)
{
    (void)flag;
    if (ptr == nullptr || size == 0) {
        return -1;
    }
    if (g_mockParamSpace == nullptr) {
        InitMockAddresses();
    }
    *ptr = g_mockParamSpace;
    return 0;
}

// 模拟 HalHostRegister 函数的实现
static int HalHostRegisterStub(void *addr, uint64_t size, uint32_t flags, uint32_t devId, void **output)
{
    *output = g_mockOutput;
    return 0;
}

static int g_halMemFreeCallCount = 0;
static int HalMemFreeCountingStub(void *ptr)
{
    (void)ptr;
    g_halMemFreeCallCount++;
    return 0;
}

static ock::mf::AscendSocType g_mockSocType = ock::mf::AscendSocType::ASCEND_910B;

static ock::mf::AscendSocType GetSocNameStub(ock::mf::AscendApiImpl *)
{
    return g_mockSocType;
}

// 本文件与其它 UT 文件存在同名的 TransportManagerMock。同名类的 vtable 与内联成员函数
// 在链接期会跨 TU 合并，若各文件的成员布局不一致，就会读到错的成员。放入匿名命名空间隔离。
namespace {
class TransportManagerMock : public ock::mf::transport::TransportManager {
public:
    TransportManagerMock() = default;
    ~TransportManagerMock() override = default;

    ock::mf::Result OpenDevice(const ock::mf::transport::TransportOptions &options) noexcept override
    {
        openDeviceCount++;
        return openDeviceResult;
    }

    ock::mf::Result CloseDevice() noexcept override
    {
        closeDeviceCount++;
        return closeDeviceResult;
    }

    ock::mf::Result RegisterMemoryRegion(const ock::mf::transport::TransportMemoryRegion &memory) noexcept override
    {
        registerMemoryRegionCount++;
        lastRegisteredMemory = memory;
        if (rejectHbmRegistration && (memory.flags & ock::mf::transport::REG_MR_FLAG_HBM) != 0U) {
            return BM_ERROR;
        }
        return registerMemoryRegionResult;
    }

    ock::mf::Result UnregisterMemoryRegion(uint64_t addr) noexcept override
    {
        unregisterMemoryRegionCount++;
        return unregisterMemoryRegionResult;
    }

    ock::mf::Result QueryMemoryKey(uint64_t addr, ock::mf::transport::TransportMemoryKey &key) noexcept override
    {
        queryMemoryKeyCount++;
        return queryMemoryKeyResult;
    }

    void UpdateMemoryKey(ock::mf::transport::TransportMemoryKey &key, void *addr) noexcept override
    {
        return;
    }

    ock::mf::Result Prepare(const ock::mf::transport::HybmTransPrepareOptions &options) noexcept override
    {
        prepareCount++;
        return prepareResult;
    }

    ock::mf::Result RemoveRanks(const std::vector<uint32_t> &removedRanks) noexcept override
    {
        removeRanksCount++;
        return removeRanksResult;
    }

    ock::mf::Result UpdateRankOptions(const ock::mf::transport::HybmTransPrepareOptions &options) noexcept override
    {
        updateRankOptionsCount++;
        return updateRankOptionsResult;
    }

    const std::string &GetNic() const noexcept override
    {
        getNicCount++;
        return nicName;
    }

    const ock::mf::transport::TransportPrivateData GetPrivateData() const override
    {
        return ock::mf::transport::TransportPrivateData{};
    }

    ock::mf::Result WriteRemote(uint32_t rankId, uint64_t srcAddr, uint64_t destAddr, uint64_t length) noexcept override
    {
        writeRemoteCount++;
        return writeRemoteResult;
    }

    ock::mf::Result ReadRemote(uint32_t rankId, uint64_t destAddr, uint64_t srcAddr, uint64_t length) noexcept override
    {
        readRemoteCount++;
        return readRemoteResult;
    }

    ock::mf::Result WriteRemoteAsync(uint32_t rankId, uint64_t srcAddr, uint64_t destAddr,
                                     uint64_t length) noexcept override
    {
        writeRemoteAsyncCount++;
        return writeRemoteAsyncResult;
    }

    ock::mf::Result ReadRemoteAsync(uint32_t rankId, uint64_t destAddr, uint64_t srcAddr,
                                    uint64_t length) noexcept override
    {
        readRemoteAsyncCount++;
        return readRemoteAsyncResult;
    }

    ock::mf::Result Synchronize(uint32_t rankId) noexcept override
    {
        synchronizeCount++;
        return synchronizeResult;
    }

    ock::mf::Result WriteRemoteBatchAsync(uint32_t rankId, const ock::mf::CopyDescriptor &descriptor) noexcept override
    {
        writeRemoteBatchAsyncCount++;
        lastWriteBatchSize = descriptor.counts.size();
        if (copyBatchMemory) {
            for (size_t i = 0; i < descriptor.counts.size(); ++i) {
                std::memcpy(descriptor.globalAddrs[i], descriptor.localAddrs[i], descriptor.counts[i]);
            }
        }
        return writeRemoteBatchAsyncResult;
    }

    ock::mf::Result ReadRemoteBatchAsync(uint32_t rankId, const ock::mf::CopyDescriptor &descriptor) noexcept override
    {
        readRemoteBatchAsyncCount++;
        lastReadBatchSize = descriptor.counts.size();
        if (copyBatchMemory) {
            for (size_t i = 0; i < descriptor.counts.size(); ++i) {
                std::memcpy(descriptor.localAddrs[i], descriptor.globalAddrs[i], descriptor.counts[i]);
            }
        }
        return readRemoteBatchAsyncResult;
    }

    bool QueryHasRegistered(uint64_t addr, uint64_t length) noexcept override
    {
        queryHasRegisteredCount++;
        return queryHasRegisteredResult;
    }

    // 计数器
    uint64_t openDeviceCount{0};
    uint64_t closeDeviceCount{0};
    uint64_t registerMemoryRegionCount{0};
    uint64_t unregisterMemoryRegionCount{0};
    uint64_t queryMemoryKeyCount{0};
    uint64_t prepareCount{0};
    uint64_t removeRanksCount{0};
    uint64_t updateRankOptionsCount{0};
    mutable uint64_t getNicCount{0};
    uint64_t writeRemoteCount{0};
    uint64_t readRemoteCount{0};
    uint64_t writeRemoteAsyncCount{0};
    uint64_t readRemoteAsyncCount{0};
    uint64_t synchronizeCount{0};
    uint64_t writeRemoteBatchAsyncCount{0};
    uint64_t readRemoteBatchAsyncCount{0};
    uint64_t lastWriteBatchSize{0};
    uint64_t lastReadBatchSize{0};
    uint64_t queryHasRegisteredCount{0};

    // 结果
    ock::mf::Result openDeviceResult{BM_OK};
    ock::mf::Result closeDeviceResult{BM_OK};
    ock::mf::Result registerMemoryRegionResult{BM_OK};
    ock::mf::Result unregisterMemoryRegionResult{BM_OK};
    ock::mf::Result queryMemoryKeyResult{BM_OK};
    ock::mf::Result prepareResult{BM_OK};
    ock::mf::Result removeRanksResult{BM_OK};
    ock::mf::Result updateRankOptionsResult{BM_OK};
    ock::mf::Result writeRemoteResult{BM_OK};
    ock::mf::Result readRemoteResult{BM_OK};
    ock::mf::Result writeRemoteAsyncResult{BM_OK};
    ock::mf::Result readRemoteAsyncResult{BM_OK};
    ock::mf::Result synchronizeResult{BM_OK};
    ock::mf::Result writeRemoteBatchAsyncResult{BM_OK};
    ock::mf::Result readRemoteBatchAsyncResult{BM_OK};
    bool queryHasRegisteredResult{false};
    bool rejectHbmRegistration{false};
    bool copyBatchMemory{false};
    ock::mf::transport::TransportMemoryRegion lastRegisteredMemory{};
    std::string nicName{"eth0"};

    // 重置方法
    void Reset() noexcept
    {
        openDeviceCount = 0;
        closeDeviceCount = 0;
        registerMemoryRegionCount = 0;
        unregisterMemoryRegionCount = 0;
        queryMemoryKeyCount = 0;
        prepareCount = 0;
        removeRanksCount = 0;
        updateRankOptionsCount = 0;
        getNicCount = 0;
        writeRemoteCount = 0;
        readRemoteCount = 0;
        writeRemoteAsyncCount = 0;
        readRemoteAsyncCount = 0;
        synchronizeCount = 0;
        writeRemoteBatchAsyncCount = 0;
        readRemoteBatchAsyncCount = 0;
        lastWriteBatchSize = 0;
        lastReadBatchSize = 0;
        queryHasRegisteredCount = 0;

        openDeviceResult = BM_OK;
        closeDeviceResult = BM_OK;
        registerMemoryRegionResult = BM_OK;
        unregisterMemoryRegionResult = BM_OK;
        queryMemoryKeyResult = BM_OK;
        prepareResult = BM_OK;
        removeRanksResult = BM_OK;
        updateRankOptionsResult = BM_OK;
        writeRemoteResult = BM_OK;
        readRemoteResult = BM_OK;
        writeRemoteAsyncResult = BM_OK;
        readRemoteAsyncResult = BM_OK;
        synchronizeResult = BM_OK;
        writeRemoteBatchAsyncResult = BM_OK;
        readRemoteBatchAsyncResult = BM_OK;
        queryHasRegisteredResult = false;
        nicName = "eth0";
    }
};
} // namespace

class HybmDataOpDeviceRdmaTest : public testing::Test {
public:
    void SetUp() override
    {
        ock::mf::test::StubIdentityVaMappings();
        // 分配模拟内存
        mockMemory = malloc(1024ULL * 1024ULL * 128ULL); // 128MB
        transportManagerMock_ = std::make_shared<TransportManagerMock>();
        dataOp_ = std::make_shared<ock::mf::DataOpDeviceRDMA>(rankId_, transportManagerMock_);

        // 模拟 AscendApiImpl::GetSocName（AllocSwapMemory 的 A5 判断需要），对所有测试生效。
        MOCKER_CPP(&ock::mf::AscendApiImpl::GetSocName, ock::mf::AscendSocType(*)(ock::mf::AscendApiImpl *))
            .stubs()
            .will(invoke(GetSocNameStub));
    }

    void TearDown() override
    {
        GlobalMockObject::verify();
        GlobalMockObject::reset();
        g_mockSocType = ock::mf::AscendSocType::ASCEND_910B;
        transportManagerMock_->Reset();

        // 释放模拟内存
        if (mockMemory) {
            free(mockMemory);
            mockMemory = nullptr;
        }
    }

    void InitMockEnv()
    {
        // 模拟 DlHalApi::HalMemAlloc 方法
        MOCKER(&ock::mf::DlHalApi::HalMemAlloc).stubs().will(invoke(HalMemAllocStub));

        // 模拟 DlHalApi::HalMemFree 方法
        MOCKER(&ock::mf::DlHalApi::HalMemFree).stubs().will(invoke(HalMemFreeCountingStub));

        // 模拟 AscendApiImpl::Memcpy 方法
        MOCKER_CPP(&ock::mf::AscendApiImpl::Memcpy,
                   ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t))
            .stubs()
            .will(returnValue(0));

        // 模拟 AscendApiImpl::MemcpyAsync 方法
        MOCKER_CPP(&ock::mf::AscendApiImpl::MemcpyAsync,
                   ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t, void *))
            .defaults()
            .will(returnValue(0));

        // 模拟 AscendApiImpl::SynchronizeStream 方法
        MOCKER_CPP(&ock::mf::AscendApiImpl::SynchronizeStream, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *))
            .defaults()
            .will(returnValue(0));

        // 模拟 DlHalApi::HalHostRegister 方法
        MOCKER(&ock::mf::DlHalApi::HalHostRegister).stubs().will(invoke(HalHostRegisterStub));

        // 模拟 DlHalApi::HalHostUnregisterEx 方法
        MOCKER(&ock::mf::DlHalApi::HalHostUnregisterEx).stubs().will(returnValue(0));

        // 模拟全局函数
        MOCKER(HybmGetInitDeviceId).stubs().will(returnValue(0));
    }

protected:
    uint32_t rankId_{0};
    std::shared_ptr<TransportManagerMock> transportManagerMock_;
    std::shared_ptr<ock::mf::DataOpDeviceRDMA> dataOp_;
    static void *mockMemory;
};

void *HybmDataOpDeviceRdmaTest::mockMemory = nullptr;

using HybmDataOpDeviceRdmaDeathTest = HybmDataOpDeviceRdmaTest;

TEST_F(HybmDataOpDeviceRdmaTest, LocalAclBatchRejectsUnavailableStream)
{
    constexpr uint64_t bytes = 16ULL;
    constexpr uint32_t count = 1U;
    void *sources[count]{mockMemory};
    void *destinations[count]{static_cast<uint8_t *>(mockMemory) + bytes};
    const uint64_t sizes[count]{bytes};
    hybm_batch_copy_params params{sources, destinations, sizes, count};
    dataOp_->localCopy_ = std::make_unique<ock::mf::HybmLocalCopyWrapper>();
    MOCKER(&ock::mf::HybmStreamManager::GetThreadAclStream)
        .expects(once())
        .will(returnValue(static_cast<void *>(nullptr)));
    MOCKER_CPP(&ock::mf::AscendApiImpl::MemcpyBatch,
               ock::mf::Result(*)(ock::mf::AscendApiImpl *, void **, size_t *, void **, size_t *, size_t, void *,
                                  size_t *, size_t, size_t *))
        .expects(never());
    EXPECT_EQ(dataOp_->BatchDataCopyLocalBatch(params, ock::mf::ACL_MEMCPY_HOST_TO_DEVICE, {}), BM_DL_FUNCTION_FAILED);
}

TEST_F(HybmDataOpDeviceRdmaDeathTest, LocalAclBatchFallbackSkipsCompletedChunk)
{
    GTEST_FLAG_SET(death_test_style, "fast");
    EXPECT_EXIT(
        ([&] {
            static constexpr uint32_t firstChunkCount = 4096U;
            constexpr uint32_t count = firstChunkCount + 1U;
            static constexpr uint64_t bytes = 16ULL;
            static constexpr uint64_t remainderBytes = bytes * 2U;
            auto *remainderSrc = static_cast<uint8_t *>(mockMemory) + bytes;
            auto *remainderDst = remainderSrc + remainderBytes;
            std::vector<void *> sources(count, mockMemory);
            std::vector<void *> destinations(count, remainderDst + remainderBytes);
            std::vector<uint64_t> sizes(count, bytes);
            sources.back() = remainderSrc;
            destinations.back() = remainderDst;
            sizes.back() = remainderBytes;
            hybm_batch_copy_params params{sources.data(), destinations.data(), sizes.data(), count};
            dataOp_->localCopy_ = std::make_unique<ock::mf::HybmLocalCopyWrapper>();
            MOCKER_CPP(&ock::mf::AscendApiImpl::MemcpyBatch,
                       ock::mf::Result(*)(ock::mf::AscendApiImpl *, void **, size_t *, void **, size_t *, size_t,
                                          void *, size_t *, size_t, size_t *))
                .expects(exactly(3U))
                .will(invoke(+[](ock::mf::AscendApiImpl *, void **, size_t *, void **, size_t *, size_t chunk, void *,
                                 size_t *, size_t, size_t *) { return chunk == firstChunkCount ? BM_OK : BM_ERROR; }));
            MOCKER(&ock::mf::HybmStreamManager::GetThreadAclStream).expects(once()).will(returnValue(mockMemory));
            MOCKER_CPP(
                &ock::mf::AscendApiImpl::MemcpyAsync,
                ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t, void *))
                .expects(once())
                .will(invoke(+[](ock::mf::AscendApiImpl *, void *dst, size_t destMax, const void *src, size_t size,
                                 uint32_t direction, void *stream) {
                    const auto *expectedSrc = static_cast<uint8_t *>(mockMemory) + bytes;
                    EXPECT_EQ(src, expectedSrc);
                    EXPECT_EQ(dst, expectedSrc + remainderBytes);
                    EXPECT_EQ(size, remainderBytes);
                    EXPECT_EQ(destMax, remainderBytes);
                    EXPECT_EQ(direction, ock::mf::ACL_MEMCPY_DEVICE_TO_HOST);
                    EXPECT_EQ(stream, mockMemory);
                    return BM_OK;
                }));
            MOCKER_CPP(&ock::mf::AscendApiImpl::SynchronizeStream, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *))
                .expects(once())
                .will(returnValue(BM_OK));
            EXPECT_EQ(dataOp_->BatchDataCopyLocalBatch(params, ock::mf::ACL_MEMCPY_DEVICE_TO_HOST, {}), BM_OK);
            GlobalMockObject::verify();
            std::_Exit(HasFailure() ? EXIT_FAILURE : EXIT_SUCCESS);
        }()),
        testing::ExitedWithCode(EXIT_SUCCESS), "");
}

TEST_F(HybmDataOpDeviceRdmaTest, LocalCopyInitFailureKeepsWrapperForAclFallback)
{
    InitMockEnv();
    MOCKER_CPP(&ock::mf::HybmLocalCopyWrapper::Init,
               ock::mf::Result(*)(ock::mf::HybmLocalCopyWrapper *, const ock::mf::hybm_lcopy_config_t &))
        .expects(once())
        .will(returnValue(BM_ERROR));
    EXPECT_EQ(dataOp_->Initialize(), BM_OK);
    EXPECT_NE(dataOp_->localCopy_, nullptr);
    EXPECT_NE(dataOp_->rdmaSwapBaseAddr_, nullptr);
    EXPECT_EQ(transportManagerMock_->unregisterMemoryRegionCount, 0U);
    dataOp_->UnInitialize();
    EXPECT_EQ(transportManagerMock_->unregisterMemoryRegionCount, 1U);
    EXPECT_EQ(dataOp_->rdmaSwapBaseAddr_, nullptr);
}

TEST_F(HybmDataOpDeviceRdmaTest, FailedUnregisterPreservesSwapForCleanupRetry)
{
    InitMockEnv();
    ASSERT_EQ(dataOp_->Initialize(), BM_OK);
    const auto *swap = dataOp_->rdmaSwapBaseAddr_;
    ASSERT_NE(swap, nullptr);
    transportManagerMock_->unregisterMemoryRegionResult = BM_ERROR;
    dataOp_->UnInitialize();
    EXPECT_EQ(transportManagerMock_->unregisterMemoryRegionCount, 1U);
    EXPECT_EQ(dataOp_->rdmaSwapBaseAddr_, swap);

    transportManagerMock_->unregisterMemoryRegionResult = BM_OK;
    dataOp_->UnInitialize();
    EXPECT_EQ(transportManagerMock_->unregisterMemoryRegionCount, 2U);
    EXPECT_EQ(dataOp_->rdmaSwapBaseAddr_, nullptr);
}

TEST_F(HybmDataOpDeviceRdmaTest, A5HbmRegistrationFailureRollsBackDramSwap)
{
    InitMockEnv();
    g_mockSocType = ock::mf::AscendSocType::ASCEND_950;
    transportManagerMock_->rejectHbmRegistration = true;
    MOCKER_CPP(&ock::mf::AscendApiImpl::Malloc, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void **, size_t, uint32_t))
        .expects(once())
        .will(invoke(+[](ock::mf::AscendApiImpl *, void **ptr, size_t, uint32_t) {
            *ptr = mockMemory;
            return BM_OK;
        }));
    MOCKER_CPP(&ock::mf::AscendApiImpl::Free, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *))
        .expects(once())
        .will(returnValue(BM_OK));

    EXPECT_EQ(dataOp_->Initialize(), BM_MALLOC_FAILED);
    EXPECT_EQ(transportManagerMock_->registerMemoryRegionCount, 2U);
    EXPECT_EQ(transportManagerMock_->unregisterMemoryRegionCount, 1U);
    EXPECT_EQ(dataOp_->rdmaSwapBaseAddr_, nullptr);
    EXPECT_EQ(dataOp_->hbmSwapBaseAddr_, nullptr);
}

TEST_F(HybmDataOpDeviceRdmaTest, A5HbmPipelinePreservesDataAcrossSlotReuse)
{
    constexpr uint64_t kSlotBytes = 1ULL << 20U;
    constexpr uint64_t kItemBytes = kSlotBytes;
    constexpr uint32_t kItems = 3U;
    InitMockEnv();
    ASSERT_EQ(dataOp_->Initialize(), BM_OK);
    dataOp_->isA5_ = true;
    const auto dramSwapSize = dataOp_->rdmaSwapSpaceSize_;
    dataOp_->rdmaSwapSpaceSize_ = 2ULL * kSlotBytes;
    dataOp_->hbmSwapMemoryAllocator_ =
        std::make_unique<ock::mf::RbtreeRangePool>(static_cast<uint8_t *>(mockMemory), dataOp_->rdmaSwapSpaceSize_);
    transportManagerMock_->copyBatchMemory = true;
    transportManagerMock_->queryHasRegisteredResult = true;

    std::vector<uint8_t> local(kItems * kItemBytes);
    std::vector<uint8_t> remote(local.size());
    void *localAddrs[kItems];
    void *remoteAddrs[kItems];
    uint64_t sizes[kItems];
    for (uint32_t i = 0; i < kItems; ++i) {
        localAddrs[i] = local.data() + i * kItemBytes;
        remoteAddrs[i] = remote.data() + i * kItemBytes;
        sizes[i] = kItemBytes;
        std::memset(localAddrs[i], static_cast<int>(i + 1U), kItemBytes);
    }
    struct PendingCopy {
        void *dst{nullptr};
        const void *src{nullptr};
        size_t size{0};
    };
    static PendingCopy pending;
    pending = {};
    MOCKER_CPP(&ock::mf::AscendApiImpl::MemcpyAsync,
               ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t, void *))
        .expects(exactly(2U * kItems))
        .will(invoke(
            +[](ock::mf::AscendApiImpl *, void *dst, size_t, const void *src, size_t bytes, uint32_t kind, void *) {
                EXPECT_EQ(kind, ock::mf::ACL_MEMCPY_DEVICE_TO_DEVICE);
                EXPECT_EQ(pending.dst, nullptr);
                pending = {dst, src, bytes};
                return BM_OK;
            }));
    MOCKER_CPP(&ock::mf::AscendApiImpl::SynchronizeStream, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *))
        .expects(exactly(2U * kItems))
        .will(invoke(+[](ock::mf::AscendApiImpl *, void *) {
            if (pending.dst != nullptr) {
                std::memcpy(pending.dst, pending.src, pending.size);
                pending = {};
            }
            return BM_OK;
        }));

    const auto expected = local;
    hybm_batch_copy_params write{localAddrs, remoteAddrs, sizes, kItems};
    hybm_batch_copy_params read{remoteAddrs, localAddrs, sizes, kItems};
    ock::mf::ExtOptions options{};
    options.stream = mockMemory;
    options.srcRankId = rankId_;
    options.destRankId = rankId_ + 1U;
    EXPECT_EQ(dataOp_->BatchCopyLD2GD(write, options), BM_OK);
    EXPECT_EQ(remote, expected);
    std::fill(local.begin(), local.end(), 0U);
    std::swap(options.srcRankId, options.destRankId);
    EXPECT_EQ(dataOp_->BatchCopyGD2LD(read, options), BM_OK);
    EXPECT_EQ(local, expected);
    EXPECT_EQ(transportManagerMock_->queryHasRegisteredCount, 0U);
    EXPECT_EQ(transportManagerMock_->writeRemoteBatchAsyncCount, kItems);
    EXPECT_EQ(transportManagerMock_->readRemoteBatchAsyncCount, kItems);
    EXPECT_TRUE(dataOp_->hbmSwapMemoryAllocator_->CanAllocate(dataOp_->rdmaSwapSpaceSize_));
    dataOp_->isA5_ = false;
    dataOp_->rdmaSwapSpaceSize_ = dramSwapSize;
    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, A5SmallDeviceHostBatchesUseDramSwap)
{
    constexpr uint32_t kItems = ock::mf::HYBM_LCOPY_MIN_BATCH;
    constexpr uint64_t kItemBytes = 2048U;
    InitMockEnv();
    ASSERT_EQ(dataOp_->Initialize(), BM_OK);
    dataOp_->isA5_ = true;
    transportManagerMock_->queryHasRegisteredResult = true;
    std::vector<void *> local(kItems, mockMemory);
    std::vector<void *> remote(kItems, g_mockParamSpace);
    std::vector<uint64_t> sizes(kItems, kItemBytes);
    hybm_batch_copy_params write{local.data(), remote.data(), sizes.data(), kItems};
    hybm_batch_copy_params read{remote.data(), local.data(), sizes.data(), kItems};
    ock::mf::ExtOptions options{};
    options.stream = mockMemory;
    options.srcRankId = rankId_;
    options.destRankId = rankId_ + 1U;
    MOCKER_CPP(&ock::mf::HybmLocalCopyWrapper::BatchCopy,
               ock::mf::Result(*)(ock::mf::HybmLocalCopyWrapper *, void **, const void **, const uint64_t *, uint32_t,
                                  uint32_t, void *))
        .expects(exactly(2U))
        .will(invoke(+[](ock::mf::HybmLocalCopyWrapper *, void **dst, const void **src, const uint64_t *,
                         uint32_t count, uint32_t direction, void *) {
            EXPECT_EQ(count, ock::mf::HYBM_LCOPY_MIN_BATCH);
            if (direction == ock::mf::HYBM_COPY_DEVICE_TO_HOST) {
                EXPECT_EQ(dst[0], g_mockParamSpace);
            } else {
                EXPECT_EQ(direction, ock::mf::HYBM_COPY_HOST_TO_DEVICE);
                EXPECT_EQ(src[0], g_mockParamSpace);
            }
            return BM_OK;
        }));
    EXPECT_EQ(dataOp_->BatchCopyLD2GH(write, options), BM_OK);
    std::swap(options.srcRankId, options.destRankId);
    EXPECT_EQ(dataOp_->BatchCopyGH2LD(read, options), BM_OK);
    EXPECT_EQ(transportManagerMock_->queryHasRegisteredCount, 0U);
    EXPECT_EQ(transportManagerMock_->writeRemoteBatchAsyncCount, 1U);
    EXPECT_EQ(transportManagerMock_->readRemoteBatchAsyncCount, 1U);
    dataOp_->isA5_ = false;
    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, DirectSwapRejectsMissingTransportOrAllocator)
{
    constexpr uint32_t kBatchSize = 1U;
    constexpr uint64_t kItemBytes = 64ULL;
    InitMockEnv();
    ock::mf::DataOpDeviceRDMA noTransport(rankId_, nullptr);
    ASSERT_EQ(noTransport.Initialize(), BM_OK);
    void *local[kBatchSize] = {mockMemory};
    void *remote[kBatchSize] = {g_mockParamSpace};
    const uint64_t sizes[kBatchSize] = {kItemBytes};
    hybm_batch_copy_params params{local, remote, sizes, kBatchSize};
    ock::mf::ExtOptions options{};
    options.stream = mockMemory;
    options.destRankId = rankId_ + 1U;
    EXPECT_EQ(noTransport.BatchCopyViaSwapDirect(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST, options), BM_ERROR);
    EXPECT_EQ(dataOp_->BatchCopyViaSwapDirect(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST, options), BM_ERROR);
    EXPECT_EQ(transportManagerMock_->writeRemoteBatchAsyncCount, 0ULL);
}

TEST_F(HybmDataOpDeviceRdmaTest, DirectSwapSplitsAtRecordLimit)
{
    constexpr uint32_t kBatchSize = HYBM_LCOPY_MAX_BATCH + 1U;
    constexpr uint64_t kItemBytes = 64ULL;
    InitMockEnv();
    ASSERT_EQ(dataOp_->Initialize(), BM_OK);
    std::vector<void *> local(kBatchSize, mockMemory);
    std::vector<void *> remote(kBatchSize, g_mockParamSpace);
    std::vector<uint64_t> sizes(kBatchSize, kItemBytes);
    hybm_batch_copy_params write{local.data(), remote.data(), sizes.data(), kBatchSize};
    hybm_batch_copy_params read{remote.data(), local.data(), sizes.data(), kBatchSize};
    ock::mf::ExtOptions options{};
    options.stream = mockMemory;
    options.destRankId = rankId_ + 1U;
    MOCKER_CPP(&ock::mf::HybmLocalCopyWrapper::BatchCopy,
               ock::mf::Result(*)(ock::mf::HybmLocalCopyWrapper *, void **, const void **, const uint64_t *, uint32_t,
                                  uint32_t, void *))
        .expects(exactly(4U))
        .will(invoke(+[](ock::mf::HybmLocalCopyWrapper *, void **, const void **, const uint64_t *, uint32_t count,
                         uint32_t, void *) {
            EXPECT_TRUE(count == HYBM_LCOPY_MAX_BATCH || count == 1U);
            return BM_OK;
        }));
    EXPECT_EQ(dataOp_->BatchCopyViaSwapDirect(write, HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST, options), BM_OK);
    options.srcRankId = rankId_ + 1U;
    EXPECT_EQ(dataOp_->BatchCopyViaSwapDirect(read, HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE, options), BM_OK);
    EXPECT_EQ(transportManagerMock_->writeRemoteBatchAsyncCount, 2ULL);
    EXPECT_EQ(transportManagerMock_->readRemoteBatchAsyncCount, 2ULL);
    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, DirectSwapDrainsPartialLocalSubmission)
{
    constexpr uint32_t kBatchSize = 2U;
    constexpr uint64_t kItemBytes = 64ULL;
    InitMockEnv();
    ASSERT_EQ(dataOp_->Initialize(), BM_OK);
    void *local[kBatchSize] = {mockMemory, mockMemory};
    void *remote[kBatchSize] = {g_mockParamSpace, g_mockParamSpace};
    const uint64_t sizes[kBatchSize] = {kItemBytes, kItemBytes};
    hybm_batch_copy_params params{local, remote, sizes, kBatchSize};
    ock::mf::ExtOptions options{};
    options.stream = mockMemory;
    options.destRankId = rankId_ + 1U;
    MOCKER_CPP(&ock::mf::AscendApiImpl::MemcpyAsync,
               ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t, void *))
        .expects(exactly(kBatchSize))
        .will(returnValue(BM_OK))
        .then(returnValue(BM_ERROR));
    MOCKER_CPP(&ock::mf::AscendApiImpl::SynchronizeStream, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *))
        .expects(once())
        .will(returnValue(BM_OK));
    EXPECT_EQ(dataOp_->BatchCopyViaSwapDirect(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST, options), BM_ERROR);
    EXPECT_EQ(transportManagerMock_->writeRemoteBatchAsyncCount, 0ULL);
    EXPECT_TRUE(dataOp_->rdmaSwapMemoryAllocator_->CanAllocate(dataOp_->rdmaSwapSpaceSize_));
    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, DirectSwapPreservesScatteredData)
{
    constexpr uint32_t kBatchSize = 3U;
    constexpr uint64_t kStride = 256ULL;
    const uint64_t sizes[kBatchSize] = {64ULL, 32ULL, 96ULL};
    InitMockEnv();
    ASSERT_EQ(dataOp_->Initialize(), BM_OK);
    transportManagerMock_->copyBatchMemory = true;
    std::vector<uint8_t> local(kStride * kBatchSize, 0U);
    std::vector<uint8_t> remote(kStride * kBatchSize, 0U);
    void *localAddrs[kBatchSize];
    void *remoteAddrs[kBatchSize];
    for (uint32_t i = 0U; i < kBatchSize; ++i) {
        localAddrs[i] = local.data() + kStride * i;
        remoteAddrs[i] = remote.data() + kStride * i;
        std::memset(localAddrs[i], static_cast<int>(i + 1U), sizes[i]);
    }
    const auto expected = local;
    hybm_batch_copy_params write{localAddrs, remoteAddrs, sizes, kBatchSize};
    hybm_batch_copy_params read{remoteAddrs, localAddrs, sizes, kBatchSize};
    ock::mf::ExtOptions options{};
    options.stream = mockMemory;
    options.destRankId = rankId_ + 1U;
    MOCKER_CPP(&ock::mf::AscendApiImpl::MemcpyAsync,
               ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t, void *))
        .expects(exactly(kBatchSize * 2U))
        .will(invoke(+[](ock::mf::AscendApiImpl *, void *dst, size_t, const void *src, size_t bytes, uint32_t, void *) {
            std::memcpy(dst, src, bytes);
            return BM_OK;
        }));
    ASSERT_EQ(dataOp_->BatchCopyViaSwapDirect(write, HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST, options), BM_OK);
    std::fill(local.begin(), local.end(), 0U);
    options.srcRankId = rankId_ + 1U;
    EXPECT_EQ(dataOp_->BatchCopyViaSwapDirect(read, HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE, options), BM_OK);
    EXPECT_EQ(local, expected);
    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, DirectSwapReleasesMemoryAfterLocalCopyFailure)
{
    constexpr uint32_t kBatchSize = 1U;
    constexpr uint64_t kItemBytes = 64ULL;
    InitMockEnv();
    ASSERT_EQ(dataOp_->Initialize(), BM_OK);
    void *local[kBatchSize] = {mockMemory};
    void *remote[kBatchSize] = {g_mockParamSpace};
    const uint64_t sizes[kBatchSize] = {kItemBytes};
    hybm_batch_copy_params params{local, remote, sizes, kBatchSize};
    ock::mf::ExtOptions options{};
    options.stream = mockMemory;
    options.destRankId = rankId_ + 1U;
    MOCKER_CPP(&ock::mf::HybmLocalCopyWrapper::BatchCopy,
               ock::mf::Result(*)(ock::mf::HybmLocalCopyWrapper *, void **, const void **, const uint64_t *, uint32_t,
                                  uint32_t, void *))
        .expects(once())
        .will(returnValue(BM_ERROR));
    EXPECT_EQ(dataOp_->BatchCopyViaSwapDirect(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST, options), BM_ERROR);
    EXPECT_TRUE(dataOp_->rdmaSwapMemoryAllocator_->CanAllocate(dataOp_->rdmaSwapSpaceSize_));
    EXPECT_EQ(transportManagerMock_->writeRemoteBatchAsyncCount, 0ULL);
    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, DirectSwapChunksReleaseMemoryAfterRemoteSyncFailure)
{
    constexpr uint32_t kBatchSize = HYBM_LCOPY_MAX_BATCH + 1U;
    constexpr uint64_t kItemBytes = 64ULL;
    InitMockEnv();
    ASSERT_EQ(dataOp_->Initialize(), BM_OK);
    std::vector<void *> local(kBatchSize, mockMemory);
    std::vector<void *> remote(kBatchSize, g_mockParamSpace);
    std::vector<uint64_t> sizes(kBatchSize, kItemBytes);
    hybm_batch_copy_params params{remote.data(), local.data(), sizes.data(), kBatchSize};
    ock::mf::ExtOptions options{};
    options.stream = mockMemory;
    options.srcRankId = rankId_ + 1U;
    transportManagerMock_->synchronizeResult = BM_ERROR;
    EXPECT_EQ(dataOp_->BatchCopyViaSwapDirect(params, HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE, options), BM_ERROR);
    EXPECT_TRUE(dataOp_->rdmaSwapMemoryAllocator_->CanAllocate(dataOp_->rdmaSwapSpaceSize_));
    EXPECT_EQ(transportManagerMock_->readRemoteBatchAsyncCount, 1ULL);
    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, initialize_success)
{
    InitMockEnv();
    // 测试 Initialize 成功场景
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);
    ASSERT_EQ(1UL, transportManagerMock_->registerMemoryRegionCount);
    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, initialize_already_inited)
{
    InitMockEnv();
    // 测试重复初始化场景
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);
    ASSERT_EQ(1UL, transportManagerMock_->registerMemoryRegionCount);

    // 再次调用 Initialize 应该返回 BM_OK
    ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);
    // 不应再次调用 RegisterMemoryRegion
    ASSERT_EQ(1UL, transportManagerMock_->registerMemoryRegionCount);
    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, initialize_register_memory_failed)
{
    InitMockEnv();
    // 测试 RegisterMemoryRegion 失败场景
    transportManagerMock_->registerMemoryRegionResult = BM_MALLOC_FAILED;
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_MALLOC_FAILED, ret);
    ASSERT_EQ(1UL, transportManagerMock_->registerMemoryRegionCount);
    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, initialize_hal_host_register_fail_frees_malloc_host)
{
    g_halMemFreeCallCount = 0;
    MOCKER(&ock::mf::DlHalApi::HalMemAlloc).stubs().will(invoke(HalMemAllocStub));
    MOCKER(&ock::mf::DlHalApi::HalHostRegister).stubs().will(returnValue(-1));
    MOCKER(&ock::mf::DlHalApi::HalMemFree).stubs().will(invoke(HalMemFreeCountingStub));
    auto ret = dataOp_->Initialize();
    ASSERT_NE(BM_OK, ret);
    ASSERT_EQ(1, g_halMemFreeCallCount);
    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, uninitialize)
{
    InitMockEnv();
    // 测试 UnInitialize 场景
    // 即使 Initialize 失败，UnInitialize 也应该能正常调用
    dataOp_->UnInitialize();
    // 验证资源是否被释放
    // 由于 UnInitialize 主要是释放内存，这里主要测试调用是否成功
    ASSERT_TRUE(true);
}

TEST_F(HybmDataOpDeviceRdmaTest, data_copy_all_directions)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);
    hybm_copy_params params{};
    ock::mf::ExtOptions options1{};
    options1.srcRankId = rankId_;
    options1.destRankId = rankId_;
    ock::mf::ExtOptions options2{};
    options2.srcRankId = rankId_ + 1;
    options2.destRankId = rankId_;

    ret = dataOp_->DataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options1);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_GLOBAL_HOST, options1);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_GLOBAL_DEVICE, options1);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options1);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_DEVICE_TO_GLOBAL_HOST, options1);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE, options1);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE, options1);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST, options1);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST, options1);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE, options1);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE, options1);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_DEVICE_TO_LOCAL_DEVICE, options1);
    ASSERT_EQ(BM_OK, ret);

    ret = dataOp_->DataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options2);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_GLOBAL_HOST, options2);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_GLOBAL_DEVICE, options2);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options2);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_DEVICE_TO_GLOBAL_HOST, options2);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE, options2);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE, options2);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST, options2);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST, options2);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE, options2);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE, options2);
    ASSERT_EQ(BM_OK, ret);
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_DEVICE_TO_LOCAL_DEVICE, options2);
    ASSERT_EQ(BM_OK, ret);

    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, data_copy_failed)
{
    MOCKER_CPP(&ock::mf::AscendApiImpl::Memcpy,
               ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t))
        .stubs()
        .will(returnValue(-1));
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);
    hybm_copy_params params{};
    ock::mf::ExtOptions options1{};
    options1.srcRankId = rankId_;
    options1.destRankId = rankId_;

    ret = dataOp_->DataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options1);
    ASSERT_EQ(BM_DL_FUNCTION_FAILED, ret);
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST, options1);
    ASSERT_EQ(BM_DL_FUNCTION_FAILED, ret);
    ret = dataOp_->DataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE, options1);
    ASSERT_EQ(BM_DL_FUNCTION_FAILED, ret);
    ret = dataOp_->DataCopy(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE, options1);
    ASSERT_EQ(BM_DL_FUNCTION_FAILED, ret);

    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, data_copy_async)
{
    InitMockEnv();
    // 测试异步数据拷贝
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_;
    options.destRankId = rankId_ + 1;

    ret = dataOp_->DataCopyAsync(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_ERROR, ret);

    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, wait)
{
    InitMockEnv();
    // 测试等待操作
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    ret = dataOp_->Wait(0);
    ASSERT_EQ(BM_OK, ret);

    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, transform_va)
{
    InitMockEnv();
    // 测试 VA 转换
    // TransformVa 方法不依赖于初始化状态，直接调用即可
    void *src = nullptr;
    void *dst = nullptr;
    dataOp_->TransformVa(src, dst, HYBM_LOCAL_HOST_TO_GLOBAL_HOST);
    // TransformVa 是一个空实现，这里主要测试调用是否成功
    ASSERT_TRUE(true);
}

TEST_F(HybmDataOpDeviceRdmaTest, safe_put_host_src)
{
    InitMockEnv();
    // 测试 SafePut 函数（源是主机内存）
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    // 模拟 QueryHasRegistered 返回 false，强制使用 SafePut 的完整逻辑
    transportManagerMock_->queryHasRegisteredResult = false;

    hybm_copy_params params{};
    params.src = reinterpret_cast<void *>(20480ULL);
    params.dest = reinterpret_cast<void *>(40960ULL);
    params.dataSize = 1024ULL;
    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_;
    options.destRankId = rankId_ + 1;

    // 这里我们不关心具体的内存地址，只测试函数调用是否成功
    ret = dataOp_->DataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);

    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, safe_put_device_src)
{
    InitMockEnv();
    // 测试 SafePut 函数（源是设备内存）
    auto ret = dataOp_->Initialize();
    // 即使初始化失败，我们也继续测试，因为主要目标是测试函数覆盖

    // 模拟 QueryHasRegistered 返回 false，强制使用 SafePut 的完整逻辑
    transportManagerMock_->queryHasRegisteredResult = false;

    hybm_copy_params params{};
    params.src = reinterpret_cast<void *>(20480ULL);
    params.dest = reinterpret_cast<void *>(40960ULL);
    params.dataSize = 1024ULL;
    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_;
    options.destRankId = rankId_ + 1;

    // 测试从设备到全局的拷贝
    ret = dataOp_->DataCopy(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);

    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, safe_get_host_dest)
{
    InitMockEnv();
    // 测试 SafeGet 函数（目标是主机内存）
    auto ret = dataOp_->Initialize();
    // 即使初始化失败，我们也继续测试，因为主要目标是测试函数覆盖

    // 模拟 QueryHasRegistered 返回 false，强制使用 SafeGet 的完整逻辑
    transportManagerMock_->queryHasRegisteredResult = false;

    hybm_copy_params params{};
    params.src = reinterpret_cast<void *>(20480ULL);
    params.dest = reinterpret_cast<void *>(40960ULL);
    params.dataSize = 1024ULL;
    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_ + 1;
    options.destRankId = rankId_;

    // 测试从全局到本地主机的拷贝
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);

    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, safe_get_device_dest)
{
    InitMockEnv();
    // 测试 SafeGet 函数（目标是设备内存）
    auto ret = dataOp_->Initialize();
    // 即使初始化失败，我们也继续测试，因为主要目标是测试函数覆盖

    // 模拟 QueryHasRegistered 返回 false，强制使用 SafeGet 的完整逻辑
    transportManagerMock_->queryHasRegisteredResult = false;

    hybm_copy_params params{};
    params.src = reinterpret_cast<void *>(20480ULL);
    params.dest = reinterpret_cast<void *>(40960ULL);
    params.dataSize = 1024ULL;
    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_ + 1;
    options.destRankId = rankId_;

    // 测试从全局到本地设备的拷贝
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);

    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, copy_gh2gh_unregistered_push_uses_safe_put)
{
    /* GH2GH 的 push 分支：本端是 src、缓冲区未注册 → 走 SafePut（swap 中转 + WriteRemote），不应发起读 */
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);
    transportManagerMock_->queryHasRegisteredResult = false;

    hybm_copy_params params{};
    params.src = reinterpret_cast<void *>(20480ULL);
    params.dest = reinterpret_cast<void *>(40960ULL);
    params.dataSize = 1024ULL;
    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_;
    options.destRankId = rankId_ + 1;

    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_GLOBAL_HOST, options);
    EXPECT_EQ(ret, BM_OK);
    EXPECT_GT(transportManagerMock_->writeRemoteCount, 0U);
    EXPECT_EQ(transportManagerMock_->readRemoteCount, 0U);

    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, copy_gh2gh_unregistered_pull_uses_safe_get)
{
    /* GH2GH 的 pull 分支：本端是 dest、缓冲区未注册 → 走 SafeGet（ReadRemote + swap 中转），不应发起写 */
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);
    transportManagerMock_->queryHasRegisteredResult = false;

    hybm_copy_params params{};
    params.src = reinterpret_cast<void *>(20480ULL);
    params.dest = reinterpret_cast<void *>(40960ULL);
    params.dataSize = 1024ULL;
    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_ + 1;
    options.destRankId = rankId_;

    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_GLOBAL_HOST, options);
    EXPECT_EQ(ret, BM_OK);
    EXPECT_GT(transportManagerMock_->readRemoteCount, 0U);
    EXPECT_EQ(transportManagerMock_->writeRemoteCount, 0U);

    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, copy_gh2gh_without_local_endpoint_returns_invalid)
{
    /* 两个端点都在远端：本端没有可达端点，必须直接报参数错误而不是发起 one-sided RDMA */
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    params.src = reinterpret_cast<void *>(20480ULL);
    params.dest = reinterpret_cast<void *>(40960ULL);
    params.dataSize = 1024ULL;
    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_ + 1;
    options.destRankId = rankId_ + 2;

    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_GLOBAL_HOST, options);
    EXPECT_EQ(ret, BM_INVALID_PARAM);
    EXPECT_EQ(transportManagerMock_->writeRemoteCount, 0U);
    EXPECT_EQ(transportManagerMock_->readRemoteCount, 0U);

    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, batch_data_copy_all_directions)
{
    InitMockEnv();
    // 测试 BatchDataCopy 函数的所有方向
    auto ret = dataOp_->Initialize();
    // 即使初始化失败，我们也继续测试，因为主要目标是测试函数覆盖

    ock::mf::ExtOptions options{};
    options.stream = mockMemory;

    // 准备批量拷贝参数
    uint64_t hostGvaStart = 10000000ULL;
    uint64_t deviceGvaStart = 20000000ULL;
    uint64_t spaceSize = 40960ULL;
    uint64_t rankCount = 4ULL;
    dataOp_->UpdateGvaSpace(HYBM_MEM_TYPE_HOST, hostGvaStart, spaceSize, rankCount);
    dataOp_->UpdateGvaSpace(HYBM_MEM_TYPE_DEVICE, deviceGvaStart, spaceSize, rankCount);

    uint64_t localHostAddr = hostGvaStart;
    uint64_t remoteHostAddr1 = hostGvaStart + spaceSize;
    uint64_t remoteHostAddr2 = hostGvaStart + spaceSize * 2;
    uint64_t localDeviceAddr = deviceGvaStart;
    uint64_t remoteDeviceAddr1 = deviceGvaStart + spaceSize;
    uint64_t remoteDeviceAddr2 = deviceGvaStart + spaceSize * 2;
    void *srcLH[2] = {reinterpret_cast<void *>(localHostAddr), reinterpret_cast<void *>(localHostAddr)};
    void *srcGH[2] = {reinterpret_cast<void *>(remoteHostAddr1), reinterpret_cast<void *>(remoteHostAddr2)};
    void *dstLH[2] = {reinterpret_cast<void *>(localHostAddr), reinterpret_cast<void *>(localHostAddr)};
    void *dstGH[2] = {reinterpret_cast<void *>(remoteHostAddr1), reinterpret_cast<void *>(remoteHostAddr2)};
    void *srcLD[2] = {reinterpret_cast<void *>(localDeviceAddr), reinterpret_cast<void *>(localDeviceAddr)};
    void *srcGD[2] = {reinterpret_cast<void *>(remoteDeviceAddr1), reinterpret_cast<void *>(remoteDeviceAddr2)};
    void *dstLD[2] = {reinterpret_cast<void *>(localDeviceAddr), reinterpret_cast<void *>(localDeviceAddr)};
    void *dstGD[2] = {reinterpret_cast<void *>(remoteDeviceAddr1), reinterpret_cast<void *>(remoteDeviceAddr2)};
    uint64_t dataSizes[2] = {1024, 2048};

    hybm_batch_copy_params params{};
    params.batchSize = 2UL;
    params.dataSizes = dataSizes;

    params.sources = srcLH;
    params.destinations = dstGH;
    ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);

    params.sources = srcGH;
    params.destinations = dstLH;
    ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);

    params.sources = srcLH;
    params.destinations = dstGD;
    ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_HOST_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);

    params.sources = srcGH;
    params.destinations = dstLH;
    ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);

    params.sources = srcGD;
    params.destinations = dstLH;
    ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_DEVICE_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);

    params.sources = srcGD;
    params.destinations = dstLD;
    ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);

    params.sources = srcLH;
    params.destinations = dstGD;
    ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);

    params.sources = srcGD;
    params.destinations = dstLH;
    ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);

    params.sources = srcLD;
    params.destinations = dstGH;
    ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);

    params.sources = srcGH;
    params.destinations = dstLD;
    ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);

    params.sources = srcLD;
    params.destinations = dstGD;
    ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);

    params.sources = srcGD;
    params.destinations = dstLD;
    ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_DEVICE_TO_LOCAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);

    // AUTO must be resolved by the public entry before backend dispatch.
    ret = dataOp_->BatchDataCopy(params, HYBM_DATA_COPY_DIRECTION_AUTO, options);
    ASSERT_EQ(BM_INVALID_PARAM, ret);

    // 测试已注册远程地址走注册路径：整批一次提交（只 fence 一次）
    transportManagerMock_->queryHasRegisteredResult = true;
    transportManagerMock_->queryHasRegisteredCount = 0;
    transportManagerMock_->writeRemoteBatchAsyncCount = 0;
    transportManagerMock_->readRemoteBatchAsyncCount = 0;

    ock::mf::ExtOptions remoteOptions{};
    remoteOptions.stream = mockMemory;
    remoteOptions.srcRankId = rankId_;
    remoteOptions.destRankId = rankId_ + 1;

    params.sources = srcLH;
    params.destinations = dstGH;
    ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, remoteOptions);
    ASSERT_EQ(BM_OK, ret);
    ASSERT_EQ(2UL, transportManagerMock_->queryHasRegisteredCount);
    ASSERT_EQ(1UL, transportManagerMock_->writeRemoteBatchAsyncCount);
    ASSERT_EQ(2UL, transportManagerMock_->lastWriteBatchSize);

    transportManagerMock_->queryHasRegisteredCount = 0;
    transportManagerMock_->readRemoteBatchAsyncCount = 0;
    remoteOptions.srcRankId = rankId_ + 1;
    remoteOptions.destRankId = rankId_;
    params.sources = srcGH;
    params.destinations = dstLH;
    ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, remoteOptions);
    ASSERT_EQ(BM_OK, ret);
    ASSERT_EQ(2UL, transportManagerMock_->queryHasRegisteredCount);
    ASSERT_EQ(1UL, transportManagerMock_->readRemoteBatchAsyncCount);
    ASSERT_EQ(2UL, transportManagerMock_->lastReadBatchSize);

    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, RemoteBatchAndSingleCopyUseSwapWhenRequired)
{
    InitMockEnv();

    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);
    dataOp_->useHcomm_ = true;

    uint64_t hostGvaStart = 10000000ULL;
    uint64_t spaceSize = 40960ULL;
    uint64_t rankCount = 4ULL;
    dataOp_->UpdateGvaSpace(HYBM_MEM_TYPE_HOST, hostGvaStart, spaceSize, rankCount);

    uint64_t localHostAddr = hostGvaStart;
    uint64_t remoteHostAddr1 = hostGvaStart + spaceSize;
    uint64_t remoteHostAddr2 = hostGvaStart + spaceSize * 2;

    void *srcLH[2] = {reinterpret_cast<void *>(localHostAddr), reinterpret_cast<void *>(localHostAddr)};
    void *dstGH[2] = {reinterpret_cast<void *>(remoteHostAddr1), reinterpret_cast<void *>(remoteHostAddr2)};
    void *srcGH[2] = {reinterpret_cast<void *>(remoteHostAddr1), reinterpret_cast<void *>(remoteHostAddr2)};
    void *dstLH[2] = {reinterpret_cast<void *>(localHostAddr), reinterpret_cast<void *>(localHostAddr)};

    uint64_t dataSizes[2] = {1024, 2048};

    hybm_batch_copy_params params{};
    params.batchSize = 2UL;
    params.dataSizes = dataSizes;

    ock::mf::ExtOptions remoteOptions{};
    remoteOptions.stream = mockMemory;
    remoteOptions.srcRankId = rankId_;
    remoteOptions.destRankId = rankId_ + 1;

    transportManagerMock_->queryHasRegisteredResult = true;
    transportManagerMock_->queryHasRegisteredCount = 0;
    transportManagerMock_->writeRemoteAsyncCount = 0;

    params.sources = srcLH;
    params.destinations = dstGH;
    ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, remoteOptions);
    ASSERT_EQ(BM_OK, ret);
    ASSERT_EQ(0UL, transportManagerMock_->queryHasRegisteredCount);

    transportManagerMock_->queryHasRegisteredCount = 0;
    transportManagerMock_->readRemoteAsyncCount = 0;

    remoteOptions.srcRankId = rankId_ + 1;
    remoteOptions.destRankId = rankId_;

    params.sources = srcGH;
    params.destinations = dstLH;
    ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, remoteOptions);
    ASSERT_EQ(BM_OK, ret);
    ASSERT_EQ(0UL, transportManagerMock_->queryHasRegisteredCount);

    hybm_copy_params single{srcGH[0], dstLH[0], dataSizes[0]};
    EXPECT_EQ(dataOp_->DataCopy(single, HYBM_GLOBAL_HOST_TO_GLOBAL_HOST, remoteOptions), BM_OK);
    std::swap(remoteOptions.srcRankId, remoteOptions.destRankId);
    std::swap(single.src, single.dest);
    EXPECT_EQ(dataOp_->DataCopy(single, HYBM_GLOBAL_HOST_TO_GLOBAL_HOST, remoteOptions), BM_OK);
    EXPECT_EQ(transportManagerMock_->queryHasRegisteredCount, 0U);
    EXPECT_EQ(transportManagerMock_->readRemoteCount, 1U);
    EXPECT_EQ(transportManagerMock_->writeRemoteCount, 1U);

    dataOp_->UnInitialize();
}

// ── BatchMergedWrite/Read via BatchDataCopy (GLOBAL_HOST direction) ──
// These exercise the private BatchMergedWrite/BatchMergedRead internally.

TEST_F(HybmDataOpDeviceRdmaTest, batch_merged_write_contiguous_remote)
{
    InitMockEnv();
    ASSERT_EQ(BM_OK, dataOp_->Initialize());

    // Use LOCAL_HOST -> GLOBAL_HOST path which calls BatchMergedWrite
    // Two entries with contiguous remote GVA → should merge into one WriteRemoteAsync
    uint64_t hostAddr = 0x1000;
    uint64_t remoteAddrs[2] = {0xA000, 0xA000 + 1024};
    uint64_t dataSizes[2] = {1024, 2048};
    void *srcLH[2] = {reinterpret_cast<void *>(hostAddr), reinterpret_cast<void *>(hostAddr + 0x1000)};
    void *dstGH[2] = {reinterpret_cast<void *>(remoteAddrs[0]), reinterpret_cast<void *>(remoteAddrs[1])};

    hybm_batch_copy_params params{};
    params.batchSize = 2; // 2
    params.sources = srcLH;
    params.destinations = dstGH;
    params.dataSizes = dataSizes;

    ock::mf::ExtOptions options{};
    options.stream = mockMemory;
    options.srcRankId = 0;
    options.destRankId = 1;
    options.flags = 0;

    transportManagerMock_->writeRemoteAsyncCount = 0;
    auto ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
    // Contiguous GVA → merged into 1 call
    ASSERT_EQ(1UL, transportManagerMock_->writeRemoteAsyncCount);

    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, batch_merged_write_noncontiguous_remote)
{
    InitMockEnv();
    ASSERT_EQ(BM_OK, dataOp_->Initialize());

    // Non-contiguous → separate calls
    uint64_t hostAddr = 0x1000;
    uint64_t remoteAddrs[2] = {0xA000, 0xC000};
    uint64_t dataSizes[2] = {1024, 2048};
    void *srcLH[2] = {reinterpret_cast<void *>(hostAddr), reinterpret_cast<void *>(hostAddr + 0x1000)};
    void *dstGH[2] = {reinterpret_cast<void *>(remoteAddrs[0]), reinterpret_cast<void *>(remoteAddrs[1])};

    hybm_batch_copy_params params{};
    params.batchSize = 2; // 2
    params.sources = srcLH;
    params.destinations = dstGH;
    params.dataSizes = dataSizes;

    ock::mf::ExtOptions options{};
    options.stream = mockMemory;
    options.srcRankId = 0;
    options.destRankId = 1;

    transportManagerMock_->writeRemoteAsyncCount = 0;
    auto ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
    ASSERT_EQ(2UL, transportManagerMock_->writeRemoteAsyncCount);

    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, batch_merged_write_remote_fail)
{
    InitMockEnv();
    ASSERT_EQ(BM_OK, dataOp_->Initialize());

    uint64_t hostAddr = 0x1000;
    uint64_t remoteAddrs[1] = {0xA000};
    uint64_t dataSizes[1] = {1024};
    void *srcLH[1] = {reinterpret_cast<void *>(hostAddr)};
    void *dstGH[1] = {reinterpret_cast<void *>(remoteAddrs[0])};

    hybm_batch_copy_params params{};
    params.batchSize = 1;
    params.sources = srcLH;
    params.destinations = dstGH;
    params.dataSizes = dataSizes;

    ock::mf::ExtOptions options{};
    options.stream = mockMemory;
    options.srcRankId = 0;
    options.destRankId = 1;

    transportManagerMock_->writeRemoteAsyncResult = BM_ERROR;
    auto ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_NE(BM_OK, ret);

    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, batch_merged_write_sync_fail)
{
    InitMockEnv();
    ASSERT_EQ(BM_OK, dataOp_->Initialize());

    uint64_t hostAddr = 0x1000;
    uint64_t remoteAddrs[1] = {0xA000};
    uint64_t dataSizes[1] = {1024};
    void *srcLH[1] = {reinterpret_cast<void *>(hostAddr)};
    void *dstGH[1] = {reinterpret_cast<void *>(remoteAddrs[0])};

    hybm_batch_copy_params params{};
    params.batchSize = 1;
    params.sources = srcLH;
    params.destinations = dstGH;
    params.dataSizes = dataSizes;

    ock::mf::ExtOptions options{};
    options.stream = mockMemory;
    options.srcRankId = 0;
    options.destRankId = 1;

    transportManagerMock_->synchronizeResult = BM_ERROR;
    auto ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_NE(BM_OK, ret);

    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, batch_merged_read_contiguous_remote)
{
    InitMockEnv();
    ASSERT_EQ(BM_OK, dataOp_->Initialize());

    // GLOBAL_HOST -> LOCAL_HOST path calls BatchMergedRead
    uint64_t hostAddr = 0x1000;
    uint64_t remoteAddrs[2] = {0xA000, 0xA000 + 1024};
    uint64_t dataSizes[2] = {1024, 2048};
    void *srcGH[2] = {reinterpret_cast<void *>(remoteAddrs[0]), reinterpret_cast<void *>(remoteAddrs[1])};
    void *dstLH[2] = {reinterpret_cast<void *>(hostAddr), reinterpret_cast<void *>(hostAddr + 0x1000)};

    hybm_batch_copy_params params{};
    params.batchSize = 2; // 2
    params.sources = srcGH;
    params.destinations = dstLH;
    params.dataSizes = dataSizes;

    ock::mf::ExtOptions options{};
    options.stream = mockMemory;
    options.srcRankId = 1;
    options.destRankId = 0;

    transportManagerMock_->readRemoteAsyncCount = 0;
    auto ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
    // Contiguous → merged
    ASSERT_EQ(1UL, transportManagerMock_->readRemoteAsyncCount);

    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, batch_merged_read_noncontiguous_remote)
{
    InitMockEnv();
    ASSERT_EQ(BM_OK, dataOp_->Initialize());

    uint64_t hostAddr = 0x1000;
    uint64_t remoteAddrs[2] = {0xA000, 0xC000};
    uint64_t dataSizes[2] = {1024, 2048};
    void *srcGH[2] = {reinterpret_cast<void *>(remoteAddrs[0]), reinterpret_cast<void *>(remoteAddrs[1])};
    void *dstLH[2] = {reinterpret_cast<void *>(hostAddr), reinterpret_cast<void *>(hostAddr + 0x1000)};

    hybm_batch_copy_params params{};
    params.batchSize = 2; // 2
    params.sources = srcGH;
    params.destinations = dstLH;
    params.dataSizes = dataSizes;

    ock::mf::ExtOptions options{};
    options.stream = mockMemory;
    options.srcRankId = 1;
    options.destRankId = 0;

    transportManagerMock_->readRemoteAsyncCount = 0;
    auto ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
    ASSERT_EQ(2UL, transportManagerMock_->readRemoteAsyncCount);

    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, batch_merged_read_remote_fail)
{
    InitMockEnv();
    ASSERT_EQ(BM_OK, dataOp_->Initialize());

    uint64_t hostAddr = 0x1000;
    uint64_t remoteAddrs[1] = {0xA000};
    uint64_t dataSizes[1] = {1024};
    void *srcGH[1] = {reinterpret_cast<void *>(remoteAddrs[0])};
    void *dstLH[1] = {reinterpret_cast<void *>(hostAddr)};

    hybm_batch_copy_params params{};
    params.batchSize = 1;
    params.sources = srcGH;
    params.destinations = dstLH;
    params.dataSizes = dataSizes;

    ock::mf::ExtOptions options{};
    options.stream = mockMemory;
    options.srcRankId = 1;
    options.destRankId = 0;

    transportManagerMock_->readRemoteAsyncResult = BM_ERROR;
    auto ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options);
    ASSERT_NE(BM_OK, ret);

    dataOp_->UnInitialize();
}

TEST_F(HybmDataOpDeviceRdmaTest, batch_merged_read_sync_fail)
{
    InitMockEnv();
    ASSERT_EQ(BM_OK, dataOp_->Initialize());

    uint64_t hostAddr = 0x1000;
    uint64_t remoteAddrs[1] = {0xA000};
    uint64_t dataSizes[1] = {1024};
    void *srcGH[1] = {reinterpret_cast<void *>(remoteAddrs[0])};
    void *dstLH[1] = {reinterpret_cast<void *>(hostAddr)};

    hybm_batch_copy_params params{};
    params.batchSize = 1;
    params.sources = srcGH;
    params.destinations = dstLH;
    params.dataSizes = dataSizes;

    ock::mf::ExtOptions options{};
    options.stream = mockMemory;
    options.srcRankId = 1;
    options.destRankId = 0;

    transportManagerMock_->synchronizeResult = BM_ERROR;
    auto ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options);
    ASSERT_NE(BM_OK, ret);

    dataOp_->UnInitialize();
}
