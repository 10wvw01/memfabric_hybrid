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
#include <sys/mman.h>
#include <mockcpp/mockcpp.hpp>

#include "hybm_data_op_sdma.h"
#include "hybm_stream_manager.h"
#include "vendor/vendor_api.h"
#include "vendor/ascend/dl_hal_api.h"
#include "dl_hybm_copy_extend.h"
#include "hybm_functions.h"
#include "hybm_data_op.h"
#include "hybm_gva.h"
#include "hybm_mem_segment.h"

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

int MockAclrtMallocHost(ock::mf::AscendApiImpl *, void **ptr, size_t size)
{
    if (ptr == nullptr || size == 0) {
        return -1;
    }
    if (g_mockParamSpace == nullptr) {
        InitMockAddresses();
    }
    *ptr = g_mockParamSpace;
    return 0;
}

int MockAclrtFreeHost(ock::mf::AscendApiImpl *, void *ptr)
{
    return 0;
}

// 模拟 AclrtMalloc 函数的实现：批量 staging 要求返回非空地址
int MockAclrtMalloc(ock::mf::AscendApiImpl *, void **ptr, size_t size, uint32_t type)
{
    (void)size;
    (void)type;
    if (ptr == nullptr) {
        return -1;
    }
    *ptr = reinterpret_cast<void *>(0x10000000ULL);
    return 0;
}

int MockHalHostRegister(void *addr, uint64_t size, uint32_t flags, uint32_t devId, void **output)
{
    *output = g_mockOutput;
    return 0;
}

class HybmDataOpSdmaTest : public testing::Test {
public:
    void SetUp() override
    {
        ock::mf::test::StubIdentityVaMappings();
        dataOp_ = std::make_shared<ock::mf::HostDataOpSDMA>();
    }

    void TearDown() override
    {
        dataOp_->UnInitialize();
        GlobalMockObject::verify();
        GlobalMockObject::reset();
    }

    void InitMockEnv()
    {
        MOCKER_CPP(&ock::mf::AscendApiImpl::MallocHost, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void **, size_t))
            .stubs()
            .will(invoke(MockAclrtMallocHost));

        MOCKER_CPP(&ock::mf::AscendApiImpl::FreeHost, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *))
            .stubs()
            .will(invoke(MockAclrtFreeHost));

        MOCKER_CPP(&ock::mf::AscendApiImpl::Malloc,
                   ock::mf::Result(*)(ock::mf::AscendApiImpl *, void **, size_t, uint32_t))
            .stubs()
            .will(invoke(MockAclrtMalloc));

        MOCKER_CPP(&ock::mf::AscendApiImpl::Free, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *))
            .stubs()
            .will(returnValue(0));

        MOCKER_CPP(&ock::mf::AscendApiImpl::Memcpy,
                   ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t))
            .stubs()
            .will(returnValue(0));

        MOCKER_CPP(&ock::mf::AscendApiImpl::MemcpyAsync,
                   ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t, void *))
            .stubs()
            .will(returnValue(0));

        // 模拟 AscendApiImpl::MemcpyBatch 方法，覆盖批量 staging 快路径
        MOCKER_CPP(&ock::mf::AscendApiImpl::MemcpyBatch,
                   ock::mf::Result(*)(ock::mf::AscendApiImpl *, void **, size_t *, void **, size_t *, size_t, void *,
                                      size_t *, size_t, size_t *))
            .stubs()
            .will(returnValue(0));

        MOCKER_CPP(&ock::mf::AscendApiImpl::SynchronizeStream, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *))
            .stubs()
            .will(returnValue(0));

        MOCKER_CPP(&ock::mf::AscendApiImpl::MemcpyAsyncWithoutCheckKind,
                   ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t, void *))
            .stubs()
            .will(returnValue(0));

        MOCKER_CPP(&ock::mf::AscendApiImpl::GetSocName, ock::mf::AscendSocType(*)(ock::mf::AscendApiImpl *))
            .stubs()
            .will(returnValue(ock::mf::AscendSocType::ASCEND_910B));

        MOCKER(&ock::mf::DlHalApi::HalHostRegister).stubs().will(returnValue(0));

        MOCKER(&ock::mf::DlHalApi::HalHostUnregisterEx).stubs().will(returnValue(0));

        MOCKER(&ock::mf::DlHybmExtendApi::HybmCopyExtend).stubs().will(returnValue(0));

        MOCKER(&ock::mf::DlHybmExtendApi::HybmBatchCopyExtend).stubs().will(returnValue(0));

        MOCKER(HybmGetInitDeviceId).stubs().will(returnValue(0));
        MOCKER(&ock::mf::HybmGetInitedLogicDeviceId).stubs().will(returnValue(0));
        MOCKER(&ock::mf::IsArmArch).stubs().will(returnValue(true));

        void *mockAclStream = nullptr;
        MOCKER(&ock::mf::HybmStreamManager::GetThreadAclStream).stubs().will(returnValue(mockAclStream));

        mockStream_ = std::make_shared<ock::mf::HybmStream>(0, 0, 0);
        MOCKER(&ock::mf::HybmStreamManager::GetThreadHybmStream).stubs().will(returnValue(mockStream_));
        MOCKER(&ock::mf::HybmStreamManager::DestroyAllThreadHybmStream).stubs().will(returnValue(0));
        MOCKER_CPP(&ock::mf::HybmStream::SubmitTasks, int32_t(*)(ock::mf::HybmStream *, const ock::mf::StreamTask &))
            .stubs()
            .will(returnValue(0));
        MOCKER_CPP(&ock::mf::HybmStream::Synchronize, int32_t(*)(ock::mf::HybmStream *, uint32_t))
            .stubs()
            .will(returnValue(0));

        // Make MemSegment::InitDeviceInfo succeed with deterministic ids, so reachability
        // checks behave consistently in UT.
        MOCKER_CPP(&ock::mf::AscendApiImpl::SetDevice, ock::mf::Result(*)(ock::mf::AscendApiImpl *, int32_t, bool))
            .stubs()
            .will(returnValue(0));
        MOCKER_CPP(&ock::mf::AscendApiImpl::DeviceGetBareTgid, ock::mf::Result(*)(ock::mf::AscendApiImpl *, uint32_t *))
            .stubs()
            .will(returnValue(0));
        MOCKER_CPP(&ock::mf::AscendApiImpl::GetLogicDevIdByUserDevId,
                   ock::mf::Result(*)(ock::mf::AscendApiImpl *, int32_t, int32_t *))
            .stubs()
            .will(returnValue(0));
        MOCKER_CPP(&ock::mf::AscendApiImpl::GetDeviceInfo,
                   ock::mf::Result(*)(ock::mf::AscendApiImpl *, uint32_t, int32_t, int32_t, int64_t *))
            .stubs()
            .will(returnValue(0));
        (void)ock::mf::MemSegment::InitDeviceInfo(0);
    }

protected:
    std::shared_ptr<ock::mf::HostDataOpSDMA> dataOp_;
    std::shared_ptr<ock::mf::HybmStream> mockStream_;
};

TEST_F(HybmDataOpSdmaTest, initialize_success)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, initialize_already_inited)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, initialize_failed)
{
    MOCKER(&ock::mf::DlHalApi::HalHostRegister).stubs().will(returnValue(-1));
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_ERROR, ret);
}

TEST_F(HybmDataOpSdmaTest, uninitialize)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    dataOp_->UnInitialize();
    ASSERT_TRUE(true);
}

TEST_F(HybmDataOpSdmaTest, data_copy_local_device_to_global_device)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopy(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_global_device_to_local_device)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_DEVICE_TO_LOCAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_local_host_to_global_device)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_local_host_to_global_device_failed)
{
    MOCKER_CPP(&ock::mf::AscendApiImpl::Malloc, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void **, size_t, uint32_t))
        .stubs()
        .will(returnValue(-1))
        .then(returnValue(0));
    MOCKER_CPP(&ock::mf::AscendApiImpl::Memcpy,
               ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t))
        .stubs()
        .will(returnValue(-1))
        .then(returnValue(0));
    std::shared_ptr<ock::mf::HybmStream> mockStream = nullptr;
    MOCKER(&ock::mf::HybmStreamManager::GetThreadHybmStream).stubs().will(returnValue(mockStream));
    InitMockEnv();

    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);
    hybm_copy_params params{};
    ock::mf::ExtOptions options{};
    ret = dataOp_->DataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_DL_FUNCTION_FAILED, ret);
    ret = dataOp_->DataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_DL_FUNCTION_FAILED, ret);
    ret = dataOp_->DataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_ERROR, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_global_device_to_local_host)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_global_device_to_local_host_failed)
{
    MOCKER_CPP(&ock::mf::AscendApiImpl::Malloc, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void **, size_t, uint32_t))
        .stubs()
        .will(returnValue(-1))
        .then(returnValue(0));
    MOCKER_CPP(&ock::mf::AscendApiImpl::Memcpy,
               ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t))
        .stubs()
        .will(returnValue(-1));
    std::shared_ptr<ock::mf::HybmStream> mockStream1 = nullptr;
    std::shared_ptr<ock::mf::HybmStream> mockStream2 = std::make_shared<ock::mf::HybmStream>(0, 0, 0);
    MOCKER(&ock::mf::HybmStreamManager::GetThreadHybmStream)
        .stubs()
        .will(returnValue(mockStream1))
        .then(returnValue(mockStream1))
        .then(returnValue(mockStream2));
    InitMockEnv();

    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);
    hybm_copy_params params{};
    ock::mf::ExtOptions options{};
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_DL_FUNCTION_FAILED, ret);
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_ERROR, ret);
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_DL_FUNCTION_FAILED, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_global_device_to_global_device)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_global_device_to_global_host)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_DEVICE_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_global_host_to_global_device)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_global_host_to_global_host)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_local_device_to_global_host)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopy(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_local_host_to_global_host)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_local_host_to_global_host_failed)
{
    MOCKER_CPP(&ock::mf::AscendApiImpl::Malloc, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void **, size_t, uint32_t))
        .stubs()
        .will(returnValue(-1))
        .then(returnValue(0));
    MOCKER_CPP(&ock::mf::AscendApiImpl::Memcpy,
               ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t))
        .stubs()
        .will(returnValue(-1))
        .then(returnValue(0));
    std::shared_ptr<ock::mf::HybmStream> mockStream = nullptr;
    MOCKER(&ock::mf::HybmStreamManager::GetThreadHybmStream).stubs().will(returnValue(mockStream));
    InitMockEnv();

    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);
    hybm_copy_params params{};
    ock::mf::ExtOptions options{};
    ret = dataOp_->DataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_DL_FUNCTION_FAILED, ret);
    ret = dataOp_->DataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_DL_FUNCTION_FAILED, ret);
    ret = dataOp_->DataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_ERROR, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_global_host_to_local_host)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_global_host_to_local_host_failed)
{
    MOCKER_CPP(&ock::mf::AscendApiImpl::Malloc, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void **, size_t, uint32_t))
        .stubs()
        .will(returnValue(-1))
        .then(returnValue(0));
    MOCKER_CPP(&ock::mf::AscendApiImpl::Memcpy,
               ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t))
        .stubs()
        .will(returnValue(-1));
    std::shared_ptr<ock::mf::HybmStream> mockStream1 = nullptr;
    std::shared_ptr<ock::mf::HybmStream> mockStream2 = std::make_shared<ock::mf::HybmStream>(0, 0, 0);
    MOCKER(&ock::mf::HybmStreamManager::GetThreadHybmStream)
        .stubs()
        .will(returnValue(mockStream1))
        .then(returnValue(mockStream1))
        .then(returnValue(mockStream2));
    InitMockEnv();

    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);
    hybm_copy_params params{};
    ock::mf::ExtOptions options{};
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_DL_FUNCTION_FAILED, ret);
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_ERROR, ret);
    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_DL_FUNCTION_FAILED, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_global_host_to_local_device)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopy(params, HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_unsupported_direction)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopy(params, static_cast<hybm_data_copy_direction>(HYBM_DATA_COPY_DIRECTION_BUTT), options);
    ASSERT_EQ(BM_INVALID_PARAM, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_async)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};
    options.flags = ASYNC_COPY_FLAG;

    ret = dataOp_->DataCopyAsync(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_async_local_device_to_global_device)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopyAsync(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_async_global_device_to_local_device)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopyAsync(params, HYBM_GLOBAL_DEVICE_TO_LOCAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_async_local_host_to_global_device)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopyAsync(params, HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_async_local_host_to_global_device_failed)
{
    MOCKER_CPP(&ock::mf::AscendApiImpl::Malloc, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void **, size_t, uint32_t))
        .stubs()
        .will(returnValue(-1))
        .then(returnValue(0));
    MOCKER_CPP(&ock::mf::AscendApiImpl::Memcpy,
               ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t))
        .stubs()
        .will(returnValue(-1))
        .then(returnValue(0));
    std::shared_ptr<ock::mf::HybmStream> mockStream = nullptr;
    MOCKER(&ock::mf::HybmStreamManager::GetThreadHybmStream).stubs().will(returnValue(mockStream));
    InitMockEnv();

    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);
    hybm_copy_params params{};
    ock::mf::ExtOptions options{};
    ret = dataOp_->DataCopyAsync(params, HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_DL_FUNCTION_FAILED, ret);
    ret = dataOp_->DataCopyAsync(params, HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_DL_FUNCTION_FAILED, ret);
    ret = dataOp_->DataCopyAsync(params, HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_ERROR, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_async_global_device_to_local_host)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopyAsync(params, HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_async_global_device_to_local_host_failed)
{
    MOCKER_CPP(&ock::mf::AscendApiImpl::Malloc, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void **, size_t, uint32_t))
        .stubs()
        .will(returnValue(-1))
        .then(returnValue(0));
    MOCKER_CPP(&ock::mf::AscendApiImpl::Memcpy,
               ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t))
        .stubs()
        .will(returnValue(-1));
    std::shared_ptr<ock::mf::HybmStream> mockStream1 = nullptr;
    std::shared_ptr<ock::mf::HybmStream> mockStream2 = std::make_shared<ock::mf::HybmStream>(0, 0, 0);
    MOCKER(&ock::mf::HybmStreamManager::GetThreadHybmStream)
        .stubs()
        .will(returnValue(mockStream1))
        .then(returnValue(mockStream1))
        .then(returnValue(mockStream2));
    InitMockEnv();

    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);
    hybm_copy_params params{};
    ock::mf::ExtOptions options{};
    ret = dataOp_->DataCopyAsync(params, HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_DL_FUNCTION_FAILED, ret);
    ret = dataOp_->DataCopyAsync(params, HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_ERROR, ret);
    ret = dataOp_->DataCopyAsync(params, HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_DL_FUNCTION_FAILED, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_async_global_device_to_global_device)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopyAsync(params, HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_async_global_device_to_global_host)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopyAsync(params, HYBM_GLOBAL_DEVICE_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_async_global_host_to_global_device)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopyAsync(params, HYBM_GLOBAL_HOST_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_async_global_host_to_global_host)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopyAsync(params, HYBM_GLOBAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_async_local_device_to_global_host)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopyAsync(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_async_local_host_to_global_host)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopyAsync(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_async_local_host_to_global_host_failed)
{
    MOCKER_CPP(&ock::mf::AscendApiImpl::Malloc, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void **, size_t, uint32_t))
        .stubs()
        .will(returnValue(-1))
        .then(returnValue(0));
    MOCKER_CPP(&ock::mf::AscendApiImpl::Memcpy,
               ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t))
        .stubs()
        .will(returnValue(-1))
        .then(returnValue(0));
    std::shared_ptr<ock::mf::HybmStream> mockStream = nullptr;
    MOCKER(&ock::mf::HybmStreamManager::GetThreadHybmStream).stubs().will(returnValue(mockStream));
    InitMockEnv();

    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);
    hybm_copy_params params{};
    ock::mf::ExtOptions options{};
    ret = dataOp_->DataCopyAsync(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_DL_FUNCTION_FAILED, ret);
    ret = dataOp_->DataCopyAsync(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_DL_FUNCTION_FAILED, ret);
    ret = dataOp_->DataCopyAsync(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_ERROR, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_async_global_host_to_local_host)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopyAsync(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_async_global_host_to_local_host_failed)
{
    MOCKER_CPP(&ock::mf::AscendApiImpl::Malloc, ock::mf::Result(*)(ock::mf::AscendApiImpl *, void **, size_t, uint32_t))
        .stubs()
        .will(returnValue(-1))
        .then(returnValue(0));
    MOCKER_CPP(&ock::mf::AscendApiImpl::Memcpy,
               ock::mf::Result(*)(ock::mf::AscendApiImpl *, void *, size_t, const void *, size_t, uint32_t))
        .stubs()
        .will(returnValue(-1));
    std::shared_ptr<ock::mf::HybmStream> mockStream1 = nullptr;
    std::shared_ptr<ock::mf::HybmStream> mockStream2 = std::make_shared<ock::mf::HybmStream>(0, 0, 0);
    MOCKER(&ock::mf::HybmStreamManager::GetThreadHybmStream)
        .stubs()
        .will(returnValue(mockStream1))
        .then(returnValue(mockStream1))
        .then(returnValue(mockStream2));
    InitMockEnv();

    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);
    hybm_copy_params params{};
    ock::mf::ExtOptions options{};
    ret = dataOp_->DataCopyAsync(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_DL_FUNCTION_FAILED, ret);
    ret = dataOp_->DataCopyAsync(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_ERROR, ret);
    ret = dataOp_->DataCopyAsync(params, HYBM_GLOBAL_HOST_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_DL_FUNCTION_FAILED, ret);
}

TEST_F(HybmDataOpSdmaTest, data_copy_async_global_host_to_local_device)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_copy_params params{};
    ock::mf::ExtOptions options{};

    ret = dataOp_->DataCopyAsync(params, HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, wait)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    ret = dataOp_->Wait(0);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, cleanup)
{
    InitMockEnv();
    dataOp_->CleanUp();
    ASSERT_TRUE(true);
}

TEST_F(HybmDataOpSdmaTest, transform_va)
{
    InitMockEnv();
    // TransformVa 方法不依赖于初始化状态，直接调用即可
    void *src = nullptr;
    void *dst = nullptr;
    dataOp_->TransformVa(src, dst, HYBM_LOCAL_HOST_TO_GLOBAL_HOST);
    ASSERT_TRUE(true);
}

TEST_F(HybmDataOpSdmaTest, batch_data_copy_local_host_to_global_device)
{
    InitMockEnv();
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

    ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, batch_data_copy_global_device_to_local_host)
{
    InitMockEnv();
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

    ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, batch_data_copy_local_device_to_global_host)
{
    InitMockEnv();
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
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, batch_data_copy_global_host_to_local_device)
{
    InitMockEnv();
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
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, batch_data_copy_local_device_to_global_device)
{
    InitMockEnv();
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

    ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, batch_data_copy_global_device_to_local_device)
{
    InitMockEnv();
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

    ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_DEVICE_TO_LOCAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, batch_data_copy_local_host_to_global_host)
{
    InitMockEnv();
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

    ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_HOST_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, batch_data_copy_global_host_to_local_host)
{
    InitMockEnv();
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
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, batch_data_copy_global_device_to_global_host)
{
    InitMockEnv();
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

    ret = dataOp_->BatchDataCopy(params, HYBM_GLOBAL_DEVICE_TO_GLOBAL_HOST, options);
    ASSERT_EQ(BM_OK, ret);
}

TEST_F(HybmDataOpSdmaTest, batch_data_copy_extend)
{
    InitMockEnv();
    auto ret = dataOp_->Initialize();
    ASSERT_EQ(BM_OK, ret);

    hybm_batch_copy_params params{};
    ock::mf::ExtOptions options{};
    options.flags |= COPY_EXTEND_FLAG;
    options.flags |= ASYNC_COPY_FLAG;

    void *sources[2] = {nullptr, nullptr};
    void *destinations[2] = {nullptr, nullptr};
    uint64_t dataSizes[2] = {1024ULL, 2048ULL};
    params.batchSize = 2UL;
    params.sources = sources;
    params.destinations = destinations;
    params.dataSizes = dataSizes;

    ret = dataOp_->BatchDataCopy(params, HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE, options);
    ASSERT_EQ(BM_OK, ret);
}
