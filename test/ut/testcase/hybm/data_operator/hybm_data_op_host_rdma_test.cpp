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

#include "hybm_data_op_host_rdma.h"
#include "standalone_host_rdma_transport_manager.h"
#include "vendor/vendor_api.h"
#include "hybm_functions.h"

#define MOCKER_CPP(api, TT) MOCKCPP_NS::mockAPI(#api, reinterpret_cast<TT>(api))

template<class Base>
class HostTransportMock : public Base {
public:
    HostTransportMock() = default;
    ~HostTransportMock() override = default;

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
        registeredRegion = memory;
        registerMemoryRegionCount++;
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

    const ock::mf::transport::TransportPrivateData GetPrivateData() const noexcept override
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
        writeSources.push_back(srcAddr);
        writeRemoteAsyncCount++;
        return writeRemoteAsyncResult;
    }

    ock::mf::Result ReadRemoteAsync(uint32_t rankId, uint64_t destAddr, uint64_t srcAddr,
                                    uint64_t length) noexcept override
    {
        readDestinations.push_back(destAddr);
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
        return writeRemoteBatchAsyncResult;
    }

    ock::mf::Result ReadRemoteBatchAsync(uint32_t rankId, const ock::mf::CopyDescriptor &descriptor) noexcept override
    {
        readRemoteBatchAsyncCount++;
        readBatchDescriptor = descriptor;
        return readRemoteBatchAsyncResult;
    }

    bool QueryHasRegistered(uint64_t addr, uint64_t length) noexcept override
    {
        queryHasRegisteredCount++;
        return queryHasRegisteredResult;
    }

    ock::mf::transport::TransportMemoryRegion registeredRegion{};
    std::vector<uint64_t> writeSources;
    std::vector<uint64_t> readDestinations;
    ock::mf::CopyDescriptor readBatchDescriptor;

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
    uint64_t queryHasRegisteredCount{0};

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
    std::string nicName{"eth0"};

    void Reset() noexcept
    {
        registeredRegion = {};
        writeSources.clear();
        readDestinations.clear();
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

using TransportManagerMock = HostTransportMock<ock::mf::transport::TransportManager>;
using StandaloneTransportMock = HostTransportMock<ock::mf::transport::host::StandaloneHostRdmaTransportManager>;

class HybmDataOpHostRdmaTest : public testing::Test {
public:
    void SetUp() override
    {
        ock::mf::test::StubIdentityVaMappings();
        MOCKER_CPP(&ock::mf::AscendApiImpl::Memcpy,
                   ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t))
            .stubs()
            .will(returnValue(0));

        aclCopies.clear();
        MOCKER_CPP(&ock::mf::AscendApiImpl::MemcpyAsync,
                   ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t, void *))
            .stubs()
            .will(invoke(+[](ock::mf::AscendApiImpl *, void *dst, size_t, const void *src, size_t size, uint32_t kind,
                             void *) -> ock::mf::Result {
                aclCopies.push_back({src, dst, size, kind});
                return BM_OK;
            }));

        MOCKER_CPP(&ock::mf::AscendApiImpl::SynchronizeStream, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *))
            .stubs()
            .will(returnValue(0));

        MOCKER(HybmGetInitDeviceId).stubs().will(returnValue(0));

        transportManagerMock_ = std::make_shared<TransportManagerMock>();
        dataOp_ = std::make_shared<ock::mf::HostDataOpRDMA>(rankId_, transportManagerMock_);
    }

    void TearDown() override
    {
        // 清理本用例初始化的对象，避免把已初始化状态泄漏给后续用例
        if (dataOp_ != nullptr) {
            dataOp_->UnInitialize();
        }
        GlobalMockObject::verify();
        transportManagerMock_->Reset();
    }

protected:
    struct AclCopy {
        const void *src;
        void *dst;
        size_t size;
        uint32_t kind;
    };
    inline static std::vector<AclCopy> aclCopies;

    auto UseStandaloneTransport()
    {
        auto manager = std::make_shared<StandaloneTransportMock>();
        dataOp_ = std::make_shared<ock::mf::HostDataOpRDMA>(rankId_, manager);
        return manager;
    }

    uint32_t rankId_{0};
    std::shared_ptr<TransportManagerMock> transportManagerMock_;
    std::shared_ptr<ock::mf::HostDataOpRDMA> dataOp_;
};

TEST_F(HybmDataOpHostRdmaTest, initialize_success)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);
    ASSERT_EQ(1UL, transportManagerMock_->registerMemoryRegionCount);
}

TEST_F(HybmDataOpHostRdmaTest, initialize_already_inited)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);
    ASSERT_EQ(1UL, transportManagerMock_->registerMemoryRegionCount);

    ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);
    ASSERT_EQ(1UL, transportManagerMock_->registerMemoryRegionCount);
}

TEST_F(HybmDataOpHostRdmaTest, initialize_register_memory_failed)
{
    transportManagerMock_->registerMemoryRegionResult = BM_MALLOC_FAILED;
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_MALLOC_FAILED, ret);
    ASSERT_EQ(1UL, transportManagerMock_->registerMemoryRegionCount);
}

TEST_F(HybmDataOpHostRdmaTest, uninitialize)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    dataOp_->UnInitialize();
    ASSERT_EQ(1UL, transportManagerMock_->unregisterMemoryRegionCount);
}

TEST_F(HybmDataOpHostRdmaTest, data_copy_local_host_to_global_host_same_rank)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_;
    options.destRankId = rankId_;

    ret = dataOp_->DataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpHostRdmaTest, data_copy_local_host_to_global_host_different_rank)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    params.dataSize = 1024ULL; // 设置非零数据大小
    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_;
    options.destRankId = rankId_ + 1;

    ret = dataOp_->DataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    // 由于QueryHasRegistered默认返回false，且rdmaSwapSpaceSize_不为0，所以会使用SafePut
    ASSERT_EQ(BM_OK, ret);
    ASSERT_EQ(1UL, transportManagerMock_->writeRemoteCount);
}

TEST_F(HybmDataOpHostRdmaTest, data_copy_local_device_to_global_host_same_rank)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_;
    options.destRankId = rankId_;

    ret = dataOp_->DataCopy(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpHostRdmaTest, data_copy_local_device_to_global_host_different_rank)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    params.dataSize = 1024ULL; // 设置非零数据大小
    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_;
    options.destRankId = rankId_ + 1;

    ret = dataOp_->DataCopy(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
    ASSERT_EQ(1UL, transportManagerMock_->writeRemoteCount);
}

TEST_F(HybmDataOpHostRdmaTest, data_copy_global_host_to_local_host_same_rank)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_;
    options.destRankId = rankId_;

    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpHostRdmaTest, data_copy_global_host_to_local_host_different_rank)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    params.dataSize = 1024ULL; // 设置非零数据大小
    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_ + 1;
    options.destRankId = rankId_;

    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
    ASSERT_EQ(1UL, transportManagerMock_->readRemoteCount);
}

TEST_F(HybmDataOpHostRdmaTest, data_copy_unsupported_direction)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopy(params, static_cast<hybm_data_copy_direction>(HYBM_DATA_COPY_DIRECTION_BUTT), options);
    ASSERT_EQ(BM_INVALID_PARAM, ret);
}

TEST_F(HybmDataOpHostRdmaTest, data_copy_async)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_;
    options.destRankId = rankId_ + 1UL;

    ret = dataOp_->DataCopyAsync(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_ERROR, ret);
}

TEST_F(HybmDataOpHostRdmaTest, wait)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    ret = dataOp_->Wait(0);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpHostRdmaTest, transform_va)
{
    // TransformVa 方法不依赖于初始化状态，直接调用即可
    void *src = nullptr;
    void *dst = nullptr;
    dataOp_->TransformVa(src, dst, HYBM_LOCAL_HOST_TO_GLOBAL_HOST);
    ASSERT_TRUE(true);
}

TEST_F(HybmDataOpHostRdmaTest, batch_data_copy)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_batch_copy_params params{};
    ock::mf::ExtOptions options{};

    void *sources[2] = {nullptr, nullptr};
    void *destinations[2] = {nullptr, nullptr};
    uint64_t dataSizes[2] = {1024ULL, 2048ULL};
    params.batchSize = 2UL;
    params.sources = sources;
    params.destinations = destinations;
    params.dataSizes = dataSizes;

    std::pair<uint32_t, uint32_t> p2pInfo{0UL, 1UL};
    options.groupMap[p2pInfo].push_back(0UL);
    options.groupMap[p2pInfo].push_back(1UL);

    ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_TRUE(ret == BM_OK || ret == BM_MALLOC_FAILED);
}

TEST_F(HybmDataOpHostRdmaTest, batch_data_copy_local_device_to_global_host)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_batch_copy_params params{};
    ock::mf::ExtOptions options{};

    void *sources[2] = {nullptr, nullptr};
    void *destinations[2] = {nullptr, nullptr};
    uint64_t dataSizes[2] = {1024ULL, 2048ULL};
    params.batchSize = 2UL;
    params.sources = sources;
    params.destinations = destinations;
    params.dataSizes = dataSizes;

    ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST, options);
    ASSERT_TRUE(ret == BM_OK || ret == BM_MALLOC_FAILED);
}

TEST_F(HybmDataOpHostRdmaTest, batch_data_copy_global_host_to_local_device)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_batch_copy_params params{};
    ock::mf::ExtOptions options{};

    void *sources[2] = {nullptr, nullptr};
    void *destinations[2] = {nullptr, nullptr};
    uint64_t dataSizes[2] = {1024ULL, 2048ULL};
    params.batchSize = 2UL;
    params.sources = sources;
    params.destinations = destinations;
    params.dataSizes = dataSizes;

    ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE, options);
    ASSERT_TRUE(ret == BM_OK || ret == BM_MALLOC_FAILED);
}

TEST_F(HybmDataOpHostRdmaTest, batch_data_copy_global_host_to_local_host)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_batch_copy_params params{};
    ock::mf::ExtOptions options{};

    void *sources[2] = {nullptr, nullptr};
    void *destinations[2] = {nullptr, nullptr};
    uint64_t dataSizes[2] = {1024ULL, 2048ULL};
    params.batchSize = 2UL;
    params.sources = sources;
    params.destinations = destinations;
    params.dataSizes = dataSizes;

    ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options);
    ASSERT_TRUE(ret == BM_OK || ret == BM_MALLOC_FAILED);
}

TEST_F(HybmDataOpHostRdmaTest, batch_data_copy_global_host_to_global_host)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_batch_copy_params params{};
    ock::mf::ExtOptions options{};

    void *sources[2] = {nullptr, nullptr};
    void *destinations[2] = {nullptr, nullptr};
    uint64_t dataSizes[2] = {1024ULL, 2048ULL};
    params.batchSize = 2UL;
    params.sources = sources;
    params.destinations = destinations;
    params.dataSizes = dataSizes;

    ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_TRUE(ret == BM_OK || ret == BM_MALLOC_FAILED);
}

TEST_F(HybmDataOpHostRdmaTest, batch_data_copy_invalid_direction)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_batch_copy_params params{};
    ock::mf::ExtOptions options{};

    void *sources[2] = {nullptr, nullptr};
    void *destinations[2] = {nullptr, nullptr};
    uint64_t dataSizes[2] = {1024ULL, 2048ULL};
    params.batchSize = 2UL;
    params.sources = sources;
    params.destinations = destinations;
    params.dataSizes = dataSizes;

    ret = dataOp_->BatchDataCopy(params, static_cast<hybm_data_copy_direction>(HYBM_DATA_COPY_DIRECTION_BUTT), options);
    ASSERT_EQ(BM_INVALID_PARAM, ret);
}

TEST_F(HybmDataOpHostRdmaTest, data_copy_global_host_to_local_device)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    params.dataSize = 1024ULL;
    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_;

    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpHostRdmaTest, data_copy_global_host_to_global_host)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    params.dataSize = 1024ULL;
    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_;
    options.destRankId = rankId_ + 1UL;

    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_TRUE(ret == BM_OK || ret == BM_ERROR);
}

TEST_F(HybmDataOpHostRdmaTest, data_copy_global_host_to_global_host_remote)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    params.dataSize = 1024ULL;
    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_ + 1UL;
    options.destRankId = rankId_ + 2UL;

    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_INVALID_PARAM, ret);
}

TEST_F(HybmDataOpHostRdmaTest, test_batch_operations)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_batch_copy_params params{};
    ock::mf::ExtOptions options{};

    void *sources[2] = {reinterpret_cast<void *>(0x1000), reinterpret_cast<void *>(0x3000)};
    void *destinations[2] = {reinterpret_cast<void *>(0x2000), reinterpret_cast<void *>(0x4000)};
    uint64_t dataSizes[2] = {HYBM_PRE_REG_SIZE_THRES + 1ULL, HYBM_PRE_REG_SIZE_THRES + 1ULL};
    params.batchSize = 2UL;
    params.sources = sources;
    params.destinations = destinations;
    params.dataSizes = dataSizes;

    ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_TRUE(ret == BM_OK || ret == BM_MALLOC_FAILED);
}

TEST_F(HybmDataOpHostRdmaTest, test_batch_copy_ld2gh)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_batch_copy_params params{};
    ock::mf::ExtOptions options{};

    void *sources[2] = {reinterpret_cast<void *>(0x1000), reinterpret_cast<void *>(0x3000)};
    void *destinations[2] = {reinterpret_cast<void *>(0x2000), reinterpret_cast<void *>(0x4000)};
    uint64_t dataSizes[2] = {1024ULL, 2048ULL};
    params.batchSize = 2UL;
    params.sources = sources;
    params.destinations = destinations;
    params.dataSizes = dataSizes;

    ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST, options);
    ASSERT_TRUE(ret == BM_OK || ret == BM_MALLOC_FAILED);
}

TEST_F(HybmDataOpHostRdmaTest, test_batch_copy_gh2ld)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_batch_copy_params params{};
    ock::mf::ExtOptions options{};

    void *sources[2] = {reinterpret_cast<void *>(0x1000), reinterpret_cast<void *>(0x3000)};
    void *destinations[2] = {reinterpret_cast<void *>(0x2000), reinterpret_cast<void *>(0x4000)};
    uint64_t dataSizes[2] = {1024ULL, 2048ULL};
    params.batchSize = 2UL;
    params.sources = sources;
    params.destinations = destinations;
    params.dataSizes = dataSizes;

    ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE, options);
    ASSERT_TRUE(ret == BM_OK || ret == BM_MALLOC_FAILED);
}

TEST_F(HybmDataOpHostRdmaTest, test_get_local_mr_addr_indirect)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_batch_copy_params params{};
    void *sources[2] = {reinterpret_cast<void *>(0x1000), reinterpret_cast<void *>(0x3000)};
    void *destinations[2] = {reinterpret_cast<void *>(0x2000), reinterpret_cast<void *>(0x4000)};
    uint64_t dataSizes[2] = {HYBM_PRE_REG_SIZE_THRES + 1ULL, HYBM_PRE_REG_SIZE_THRES + 1ULL};
    params.batchSize = 2UL;
    params.sources = sources;
    params.destinations = destinations;
    params.dataSizes = dataSizes;

    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_;
    options.destRankId = rankId_ + 1UL;

    ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_TRUE(ret == BM_OK || ret == BM_MALLOC_FAILED);
}

TEST_F(HybmDataOpHostRdmaTest, test_batch_data_copy_large_buffer)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_batch_copy_params params{};
    void *sources[2] = {reinterpret_cast<void *>(0x1000), reinterpret_cast<void *>(0x3000)};
    void *destinations[2] = {reinterpret_cast<void *>(0x2000), reinterpret_cast<void *>(0x4000)};
    uint64_t dataSizes[2] = {HYBM_PRE_REG_SIZE_THRES + 1ULL, HYBM_PRE_REG_SIZE_THRES + 1ULL};
    params.batchSize = 2UL;
    params.sources = sources;
    params.destinations = destinations;
    params.dataSizes = dataSizes;

    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_;
    options.destRankId = rankId_;

    ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_TRUE(ret == BM_OK || ret == BM_MALLOC_FAILED);
}

TEST_F(HybmDataOpHostRdmaTest, test_copy_gva2_device_indirect)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    params.src = reinterpret_cast<void *>(0x1000);
    params.dest = reinterpret_cast<void *>(0x2000);
    params.dataSize = 1024ULL;
    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_;

    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpHostRdmaTest, test_copy_gva2_gva_indirect)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    params.src = reinterpret_cast<void *>(0x1000);
    params.dest = reinterpret_cast<void *>(0x2000);
    params.dataSize = 1024ULL;
    ock::mf::ExtOptions options{};

    options.srcRankId = rankId_;
    options.destRankId = rankId_ + 1;
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_TRUE(ret == BM_OK || ret == BM_ERROR);

    options.srcRankId = rankId_ + 1UL;
    options.destRankId = rankId_ + 2UL;
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_INVALID_PARAM, ret);
}

TEST_F(HybmDataOpHostRdmaTest, test_batch_copy_lh2gh_large_buffer)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_batch_copy_params params{};
    void *sources[2] = {reinterpret_cast<void *>(0x1000), reinterpret_cast<void *>(0x3000)};
    void *destinations[2] = {reinterpret_cast<void *>(0x2000), reinterpret_cast<void *>(0x4000)};
    uint64_t dataSizes[2] = {HYBM_PRE_REG_SIZE_THRES + 1ULL, HYBM_PRE_REG_SIZE_THRES + 1ULL};
    params.batchSize = 2UL;
    params.sources = sources;
    params.destinations = destinations;
    params.dataSizes = dataSizes;

    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_;
    options.destRankId = rankId_ + 1;

    ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_TRUE(ret == BM_OK || ret == BM_MALLOC_FAILED);
}

TEST_F(HybmDataOpHostRdmaTest, test_batch_copy_lh2gh_small_buffer)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_batch_copy_params params{};
    void *sources[2] = {reinterpret_cast<void *>(0x1000), reinterpret_cast<void *>(0x3000)};
    void *destinations[2] = {reinterpret_cast<void *>(0x2000), reinterpret_cast<void *>(0x4000)};
    uint64_t dataSizes[2] = {1024ULL, 2048ULL};
    params.batchSize = 2UL;
    params.sources = sources;
    params.destinations = destinations;
    params.dataSizes = dataSizes;

    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_;
    options.destRankId = rankId_ + 1;

    ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_TRUE(ret == BM_OK || ret == BM_MALLOC_FAILED);
}

TEST_F(HybmDataOpHostRdmaTest, test_batch_write_ld2rh_indirect)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_batch_copy_params params{};
    void *sources[2] = {reinterpret_cast<void *>(0x1000), reinterpret_cast<void *>(0x3000)};
    void *destinations[2] = {reinterpret_cast<void *>(0x2000), reinterpret_cast<void *>(0x4000)};
    uint64_t dataSizes[2] = {1024ULL, 2048ULL};
    params.batchSize = 2UL;
    params.sources = sources;
    params.destinations = destinations;
    params.dataSizes = dataSizes;

    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_;
    options.destRankId = rankId_ + 1UL;

    ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST, options);
    ASSERT_TRUE(ret == BM_OK || ret == BM_MALLOC_FAILED);
}

TEST_F(HybmDataOpHostRdmaTest, test_batch_read_rh2ld_indirect)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_batch_copy_params params{};
    void *sources[2] = {reinterpret_cast<void *>(0x1000), reinterpret_cast<void *>(0x3000)};
    void *destinations[2] = {reinterpret_cast<void *>(0x2000), reinterpret_cast<void *>(0x4000)};
    uint64_t dataSizes[2] = {1024ULL, 2048ULL};
    params.batchSize = 2UL;
    params.sources = sources;
    params.destinations = destinations;
    params.dataSizes = dataSizes;

    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_ + 1UL;
    options.destRankId = rankId_;

    ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE, options);
    ASSERT_TRUE(ret == BM_OK || ret == BM_MALLOC_FAILED);
}

TEST_F(HybmDataOpHostRdmaTest, test_inner_batch_read_rh2lh_indirect)
{
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_batch_copy_params params{};
    void *sources[2] = {reinterpret_cast<void *>(0x1000), reinterpret_cast<void *>(0x3000)};
    void *destinations[2] = {reinterpret_cast<void *>(0x2000), reinterpret_cast<void *>(0x4000)};
    uint64_t dataSizes[2] = {1024ULL, 2048ULL};
    params.batchSize = 2UL;
    params.sources = sources;
    params.destinations = destinations;
    params.dataSizes = dataSizes;

    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_ + 1UL;
    options.destRankId = rankId_;

    ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options);
    ASSERT_TRUE(ret == BM_OK || ret == BM_MALLOC_FAILED);
}

TEST_F(HybmDataOpHostRdmaTest, StandaloneRegisteredHbmWritesDirectlyAndReadsViaSwap)
{
    void *hbm[] = {reinterpret_cast<void *>(0x1000), reinterpret_cast<void *>(0x2000)};
    void *remote[] = {reinterpret_cast<void *>(0x8000), reinterpret_cast<void *>(0x9000)};
    const uint64_t sizes[] = {64, 128};
    const std::vector<uint64_t> hbmAddrs{reinterpret_cast<uint64_t>(hbm[0]), reinterpret_cast<uint64_t>(hbm[1])};
    hybm_batch_copy_params read{remote, hbm, sizes, 2};
    hybm_batch_copy_params write{hbm, remote, sizes, 2};
    ock::mf::ExtOptions readOptions{};
    readOptions.srcRankId = rankId_ + 1;
    readOptions.stream = reinterpret_cast<void *>(1);

    transportManagerMock_->queryHasRegisteredResult = true;
    ASSERT_EQ(dataOp_->Initialize(), BM_OK);
    ASSERT_EQ(dataOp_->BatchDataCopy(read, HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE, readOptions), BM_OK);
    EXPECT_EQ(transportManagerMock_->readDestinations, hbmAddrs);
    EXPECT_TRUE(aclCopies.empty());

    auto manager = UseStandaloneTransport();
    manager->queryHasRegisteredResult = true;
    ASSERT_EQ(dataOp_->Initialize(), BM_OK);
    ock::mf::ExtOptions writeOptions{};
    writeOptions.destRankId = readOptions.srcRankId;
    ASSERT_EQ(dataOp_->BatchDataCopy(write, HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST, writeOptions), BM_OK);
    EXPECT_EQ(manager->writeSources, hbmAddrs);
    EXPECT_EQ(manager->writeRemoteBatchAsyncCount, 0U);

    EXPECT_TRUE(aclCopies.empty());
    const auto registrationChecks = manager->queryHasRegisteredCount;
    ASSERT_EQ(dataOp_->BatchDataCopy(read, HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE, readOptions), BM_OK);
    EXPECT_EQ(manager->queryHasRegisteredCount, registrationChecks);
    EXPECT_EQ(manager->readRemoteBatchAsyncCount, 0U);
    ASSERT_EQ(manager->readDestinations.size(), read.batchSize);
    ASSERT_EQ(aclCopies.size(), read.batchSize);
    const auto &swap = manager->registeredRegion;
    for (size_t i = 0; i < read.batchSize; ++i) {
        const auto addr = manager->readDestinations[i];
        ASSERT_GE(swap.size, sizes[i]);
        ASSERT_GE(addr, swap.addr);
        EXPECT_LE(addr - swap.addr, swap.size - sizes[i]);
        EXPECT_EQ(aclCopies[i].src, reinterpret_cast<const void *>(addr));
        EXPECT_EQ(aclCopies[i].dst, hbm[i]);
        EXPECT_EQ(aclCopies[i].size, sizes[i]);
        EXPECT_EQ(aclCopies[i].kind, ock::mf::ACL_MEMCPY_HOST_TO_DEVICE);
    }
}

TEST_F(HybmDataOpHostRdmaTest, ReadFallsBackOnlyForRemainingRegisteredBuffers)
{
    class ReadTransport : public StandaloneTransportMock {
    public:
        ock::mf::Result RegisterMemoryRegion(const ock::mf::transport::TransportMemoryRegion &mr) noexcept override
        {
            swapSize = mr.size;
            return BM_OK;
        }
        bool QueryHasRegistered(uint64_t addr, uint64_t) noexcept override
        {
            checked.push_back(addr);
            return queryHasRegisteredResult;
        }
        uint64_t swapSize{};
        std::vector<uint64_t> checked;
    };
    auto manager = std::make_shared<ReadTransport>();
    dataOp_ = std::make_shared<ock::mf::HostDataOpRDMA>(rankId_, manager);
    ASSERT_EQ(dataOp_->Initialize(), BM_OK);
    ASSERT_GT(manager->swapSize, 0U);
    void *src[] = {reinterpret_cast<void *>(0x1000), reinterpret_cast<void *>(0x2000)};
    void *dst[] = {reinterpret_cast<void *>(0x8000), reinterpret_cast<void *>(0x9000)};
    const uint64_t sizes[] = {64, manager->swapSize + 1};
    hybm_batch_copy_params params{src, dst, sizes, 2};
    ock::mf::ExtOptions options{};
    options.srcRankId = 1;
    options.stream = reinterpret_cast<void *>(1);

    manager->queryHasRegisteredResult = true;
    ASSERT_EQ(dataOp_->BatchDataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE, options), BM_OK);
    EXPECT_EQ(manager->checked, (std::vector<uint64_t>{reinterpret_cast<uint64_t>(dst[1])}));
    EXPECT_EQ(manager->readRemoteAsyncCount, 2U);
    EXPECT_EQ(manager->synchronizeCount, 2U);

    manager->checked.clear();
    manager->queryHasRegisteredResult = false;
    EXPECT_EQ(dataOp_->BatchDataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE, options), BM_INVALID_PARAM);
    EXPECT_EQ(manager->checked, (std::vector<uint64_t>{reinterpret_cast<uint64_t>(dst[1])}));
    EXPECT_EQ(manager->readRemoteAsyncCount, 3U);
}

TEST_F(HybmDataOpHostRdmaTest, DirectWriteWaitsForSubmittedPrefixOnError)
{
    class FailSecondWrite : public StandaloneTransportMock {
    public:
        ock::mf::Result WriteRemoteAsync(uint32_t, uint64_t, uint64_t, uint64_t) noexcept override
        {
            return ++writeRemoteAsyncCount == 2 ? BM_ERROR : BM_OK;
        }
    };
    auto manager = std::make_shared<FailSecondWrite>();
    manager->queryHasRegisteredResult = true;
    dataOp_ = std::make_shared<ock::mf::HostDataOpRDMA>(rankId_, manager);
    ASSERT_EQ(dataOp_->Initialize(), BM_OK);
    void *src[] = {reinterpret_cast<void *>(0x1000), reinterpret_cast<void *>(0x2000)};
    void *dst[] = {reinterpret_cast<void *>(0x8000), reinterpret_cast<void *>(0x9000)};
    const uint64_t sizes[] = {64, 128};
    hybm_batch_copy_params params{src, dst, sizes, 2};
    ock::mf::ExtOptions options{};
    options.destRankId = 1;
    EXPECT_EQ(dataOp_->BatchDataCopy(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST, options), BM_ERROR);
    EXPECT_EQ(manager->writeRemoteAsyncCount, 2U);
    EXPECT_EQ(manager->synchronizeCount, 1U);
}

TEST_F(HybmDataOpHostRdmaTest, StandaloneSwapBatchesTwoItemsPerCopy)
{
    auto manager = UseStandaloneTransport();
    ASSERT_EQ(dataOp_->Initialize(), BM_OK);
    void *src[] = {reinterpret_cast<void *>(0x1000), reinterpret_cast<void *>(0x2000)};
    void *dst[] = {reinterpret_cast<void *>(0x8000), reinterpret_cast<void *>(0x9000)};
    const uint64_t sizes[] = {64, 128};
    hybm_batch_copy_params params{src, dst, sizes, 2};
    ock::mf::ExtOptions options{};
    options.stream = reinterpret_cast<void *>(1);
    options.destRankId = 1;
    ASSERT_EQ(dataOp_->BatchDataCopy(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST, options), BM_OK);
    ASSERT_EQ(dataOp_->BatchDataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options), BM_OK);
    EXPECT_EQ(manager->writeRemoteBatchAsyncCount, 0U);
    EXPECT_EQ(manager->writeRemoteAsyncCount, 4U);
    options.srcRankId = 1;
    options.destRankId = 0;
    ASSERT_EQ(dataOp_->BatchDataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE, options), BM_OK);
    ASSERT_EQ(dataOp_->BatchDataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options), BM_OK);
    EXPECT_EQ(manager->readRemoteBatchAsyncCount, 0U);
    EXPECT_EQ(manager->readRemoteAsyncCount, 4U);
    EXPECT_EQ(manager->synchronizeCount, 4U);
}

TEST_F(HybmDataOpHostRdmaTest, RegisteredHostBatchesSplitSmallAndLargeIoInBothModes)
{
    void *src[] = {reinterpret_cast<void *>(0x1000), reinterpret_cast<void *>(0x8000)};
    void *dst[] = {reinterpret_cast<void *>(0x100000), reinterpret_cast<void *>(0x200000)};
    const uint64_t sizes[] = {64, 128 * 1024};
    hybm_batch_copy_params params{src, dst, sizes, 2};

    auto checkHostBatch = [&](const auto &manager) {
        manager->queryHasRegisteredResult = true;
        ASSERT_EQ(dataOp_->Initialize(), BM_OK);
        ock::mf::ExtOptions options{};
        options.destRankId = rankId_ + 1;
        ASSERT_EQ(dataOp_->BatchDataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options), BM_OK);
        EXPECT_EQ(manager->writeRemoteBatchAsyncCount, 1U);
        EXPECT_EQ(manager->writeRemoteAsyncCount, 1U);
        EXPECT_EQ(manager->writeSources, (std::vector<uint64_t>{reinterpret_cast<uint64_t>(src[1])}));
        EXPECT_EQ(manager->synchronizeCount, 1U);

        options.srcRankId = rankId_ + 1;
        options.destRankId = rankId_;
        ASSERT_EQ(dataOp_->BatchDataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options), BM_OK);
        EXPECT_EQ(manager->readRemoteBatchAsyncCount, 1U);
        EXPECT_EQ(manager->readRemoteAsyncCount, 1U);
        EXPECT_EQ(manager->readDestinations, (std::vector<uint64_t>{reinterpret_cast<uint64_t>(dst[1])}));
        EXPECT_EQ(manager->readBatchDescriptor.localAddrs, (std::vector<void *>{src[0]}));
        EXPECT_EQ(manager->readBatchDescriptor.globalAddrs, (std::vector<void *>{dst[0]}));
        EXPECT_EQ(manager->readBatchDescriptor.counts, (std::vector<uint64_t>{sizes[0]}));
        EXPECT_EQ(manager->synchronizeCount, 2U);
    };

    {
        SCOPED_TRACE("fusion");
        checkHostBatch(transportManagerMock_);
    }
    SCOPED_TRACE("standalone");
    checkHostBatch(UseStandaloneTransport());
}

TEST_F(HybmDataOpHostRdmaTest, BatchDataCopy_GdToGh_RemoteSourceToLocalHost)
{
    auto manager = UseStandaloneTransport();
    manager->queryHasRegisteredResult = true;
    ASSERT_EQ(dataOp_->Initialize(), BM_OK);
    void *sources[] = {reinterpret_cast<void *>(0x1000), reinterpret_cast<void *>(0x8000)};
    void *destinations[] = {reinterpret_cast<void *>(0x100000), reinterpret_cast<void *>(0x200000)};
    const uint64_t sizes[] = {64, 128 * 1024};
    hybm_batch_copy_params params{sources, destinations, sizes, 2};
    ock::mf::ExtOptions options{};
    options.srcRankId = rankId_ + 1;
    options.destRankId = rankId_;

    ASSERT_EQ(dataOp_->BatchDataCopy(params, HYBM_GLOBAL_DEVICE_TO_GLOBAL_HOST, options), BM_OK);
    EXPECT_EQ(manager->readRemoteBatchAsyncCount, 1U);
    EXPECT_EQ(manager->readRemoteAsyncCount, 1U);
    EXPECT_EQ(manager->readDestinations, (std::vector<uint64_t>{reinterpret_cast<uint64_t>(destinations[1])}));
    EXPECT_EQ(manager->readBatchDescriptor.localAddrs, (std::vector<void *>{sources[0]}));
    EXPECT_EQ(manager->readBatchDescriptor.globalAddrs, (std::vector<void *>{destinations[0]}));
    EXPECT_EQ(manager->synchronizeCount, 1U);
}

TEST_F(HybmDataOpHostRdmaTest, BatchDataCopy_GdToGh_RejectsLocalSourceOrRemoteDestination)
{
    auto manager = UseStandaloneTransport();
    manager->queryHasRegisteredResult = true;
    ASSERT_EQ(dataOp_->Initialize(), BM_OK);
    void *sources[] = {reinterpret_cast<void *>(0x1000)};
    void *destinations[] = {reinterpret_cast<void *>(0x8000)};
    const uint64_t sizes[] = {64};
    hybm_batch_copy_params params{sources, destinations, sizes, 1};
    ock::mf::ExtOptions options{};
    options.destRankId = rankId_;

    EXPECT_EQ(dataOp_->BatchDataCopy(params, HYBM_GLOBAL_DEVICE_TO_GLOBAL_HOST, options), BM_INVALID_PARAM);

    options.srcRankId = rankId_ + 1;
    options.destRankId = rankId_ + 2;
    EXPECT_EQ(dataOp_->BatchDataCopy(params, HYBM_GLOBAL_DEVICE_TO_GLOBAL_HOST, options), BM_INVALID_PARAM);
    EXPECT_EQ(manager->readRemoteAsyncCount, 0U);
    EXPECT_EQ(manager->readRemoteBatchAsyncCount, 0U);
}
