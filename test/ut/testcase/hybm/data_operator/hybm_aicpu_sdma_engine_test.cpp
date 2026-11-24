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
#include <mockcpp/mockcpp.hpp>

#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#define private   public
#define protected public
#include "hybm_aicpu_sdma_engine.h"
#include "hybm_data_op_sdma.h"
#include "dl_api.h"
#include "dl_op_api.h"
#include "hybm_stream_manager.h"
#include "vendor/vendor_api.h"
#undef private
#undef protected

#include "hybm_define.h"
#include "mf_env_define.h"
#include "mf_env_util.h"

using namespace ock::mf;
using namespace ock::mf::aicpu;

namespace {

AscendApiImpl &AscendRtApi()
{
    return *static_cast<AscendApiImpl *>(VendorApi::Api());
}

constexpr uint64_t FAKE_ADDR_BASE = 0x200000000000ULL;
constexpr uint32_t FAKE_SQ_DEPTH = 2048U;
constexpr size_t CONTROL_BUFFER_BYTES = 2U * HYBM_SDMA_AICPU_MAX_CHANNELS * HYBM_SDMA_AICPU_CONTROL_STRIDE;

struct FakeState {
    uint64_t nextAddr{FAKE_ADDR_BASE};
    uint32_t d2hCalls{0};
    uint32_t sqDepth{FAKE_SQ_DEPTH};
    uint32_t postedPerRead{1};
    int32_t kernelRet{0};
    int32_t completionRet{0};
    int32_t syncRet{0};
    int32_t outsReadRet{0};
    int32_t descCopyRet{0};
    int32_t launchRet{0};
    size_t failMallocSize{0};
    size_t failMemsetSize{0};
    uint32_t launchCount{0};
    uint32_t lastDescCount{0};
    uint32_t lastChannelCount{0};
};

FakeState g_fake;

int32_t FakeMalloc(void **ptr, size_t size, uint32_t type)
{
    (void)type;
    if (g_fake.failMallocSize != 0U && size == g_fake.failMallocSize) {
        return -1;
    }
    *ptr = reinterpret_cast<void *>(g_fake.nextAddr);
    g_fake.nextAddr += 0x1000U;
    return 0;
}

int32_t FakeFree(void *ptr)
{
    (void)ptr;
    return 0;
}

int32_t FakeMemset(void *dst, size_t destMax, int32_t value, size_t count)
{
    if (g_fake.failMemsetSize != 0U && count == g_fake.failMemsetSize) {
        return -1;
    }
    (void)dst;
    (void)destMax;
    (void)value;
    return 0;
}

void FillOutSlots(void *dst, size_t bytes)
{
    const size_t slotBytes = HYBM_SDMA_AICPU_CONTROL_STRIDE;
    const uint32_t slots = static_cast<uint32_t>(bytes / slotBytes);
    for (uint32_t i = 0U; i < slots; ++i) {
        auto *out = reinterpret_cast<SdmaAicpuOut *>(static_cast<uint8_t *>(dst) + i * slotBytes);
        out->posted = (i == 0U) ? g_fake.postedPerRead : 0U;
        out->kernelRet = g_fake.kernelRet;
        out->completionRet = g_fake.completionRet;
    }
}

int32_t FakeMemcpy(void *dst, size_t dstSize, const void *src, size_t srcSize, uint32_t kind)
{
    if (kind == ACL_MEMCPY_HOST_TO_DEVICE) {
        if (srcSize == sizeof(SdmaSegment) && g_fake.descCopyRet != 0) {
            return g_fake.descCopyRet;
        }
        return 0;
    }
    if (kind == ACL_MEMCPY_DEVICE_TO_HOST) {
        ++g_fake.d2hCalls;
        if (g_fake.d2hCalls == 1U) {
            auto *channel = static_cast<HybmSdmaChannelInfo *>(dst);
            channel->sqDepth = g_fake.sqDepth;
            return 0;
        }
        if (g_fake.outsReadRet != 0) {
            return g_fake.outsReadRet;
        }
        FillOutSlots(dst, dstSize);
        return 0;
    }
    (void)dst;
    (void)dstSize;
    (void)src;
    (void)srcSize;
    return 0;
}

int32_t FakeCreateStreamWithConfig(void **stream, int32_t prot, uint32_t config)
{
    (void)prot;
    (void)config;
    *stream = reinterpret_cast<void *>(0xABCD0000ULL + static_cast<uintptr_t>(g_fake.nextAddr));
    g_fake.nextAddr += 0x10U;
    return 0;
}

int32_t FakeDestroyStream(void *stream)
{
    (void)stream;
    return 0;
}

int32_t FakeStreamGetId(void *stream, int32_t *streamId)
{
    (void)stream;
    *streamId = 1;
    return 0;
}

int32_t FakeCreateNotify(void **notify, uint64_t flag)
{
    (void)flag;
    *notify = reinterpret_cast<void *>(0xEEEE0000ULL);
    return 0;
}

int32_t FakeGetNotifyId(void *notify, uint32_t *notifyId)
{
    (void)notify;
    *notifyId = 1U;
    return 0;
}

int32_t FakeDestroyNotify(void *notify)
{
    (void)notify;
    return 0;
}

int32_t FakeGetCurrentContext(void **context)
{
    *context = reinterpret_cast<void *>(0xCCCC0000ULL);
    return 0;
}

int32_t FakeSynchronizeStream(void *stream)
{
    (void)stream;
    return g_fake.syncRet;
}

int32_t FakeGetDevice(int32_t *deviceId)
{
    *deviceId = 0;
    return 0;
}

int32_t FakeRtGetDeviceInfo(uint32_t devId, int32_t deviceType, int32_t infoType, int64_t *value)
{
    (void)devId;
    (void)deviceType;
    (void)infoType;
    *value = 0;
    return 0;
}

int32_t FakeRtStreamGetSqid(const void *stream, uint32_t *sqId)
{
    (void)stream;
    *sqId = 1U;
    return 0;
}

int32_t FakeRtStreamGetCqid(const void *stream, uint32_t *cqId, uint32_t *logicCqId)
{
    (void)stream;
    *cqId = 1U;
    *logicCqId = 1U;
    return 0;
}

int FakeSetStreamAttribute(void *stream, aclrtStreamAttr attrType, aclrtStreamAttrValue *attrValue)
{
    (void)stream;
    (void)attrType;
    (void)attrValue;
    return 0;
}

int32_t FakeBinaryLoadFromFile(const char *path, aclrtBinaryLoadOptions *options, aclrtBinHandle *binHandle)
{
    (void)path;
    (void)options;
    *binHandle = reinterpret_cast<aclrtBinHandle>(0x11110000ULL);
    return 0;
}

int32_t FakeBinaryGetFunction(const aclrtBinHandle binHandle, const char *name, aclrtFuncHandle *funcHandle)
{
    (void)binHandle;
    (void)name;
    *funcHandle = reinterpret_cast<aclrtFuncHandle>(0x22220000ULL);
    return 0;
}

int32_t FakeKernelArgsInit(aclrtFuncHandle funcHandle, aclrtArgsHandle *argsHandle)
{
    (void)funcHandle;
    *argsHandle = reinterpret_cast<aclrtArgsHandle>(0x33330000ULL);
    return 0;
}

int32_t FakeKernelArgsAppend(aclrtArgsHandle argsHandle, void *param, size_t paramSize, aclrtParamHandle *paramHandle)
{
    (void)argsHandle;
    if (param != nullptr && paramSize == sizeof(SdmaAicpuParam)) {
        const auto *sdmaParam = static_cast<const SdmaAicpuParam *>(param);
        g_fake.lastDescCount = sdmaParam->descCount;
        g_fake.lastChannelCount = sdmaParam->channelCount;
    }
    *paramHandle = param;
    return 0;
}

int32_t FakeKernelArgsFinalize(aclrtArgsHandle argsHandle)
{
    (void)argsHandle;
    return 0;
}

int32_t FakeLaunchKernelWithConfig(aclrtFuncHandle funcHandle, uint32_t blockDim, void *stream,
                                   aclrtLaunchKernelCfg *cfg, aclrtArgsHandle argsHandle, void *reserved)
{
    (void)funcHandle;
    (void)blockDim;
    (void)stream;
    (void)cfg;
    (void)argsHandle;
    (void)reserved;
    ++g_fake.launchCount;
    return g_fake.launchRet;
}

aclTensor *FakeCreateTensor(const int64_t *shape, int64_t shapeSize, aclDataType dataType, const int64_t *strides,
                            int64_t strideSize, aclFormat format, const int64_t *offset, int64_t offsetSize, void *addr)
{
    (void)shape;
    (void)shapeSize;
    (void)dataType;
    (void)strides;
    (void)strideSize;
    (void)format;
    (void)offset;
    (void)offsetSize;
    (void)addr;
    return reinterpret_cast<aclTensor *>(0xFFFF0000ULL);
}

int32_t FakeDestroyTensor(aclTensor *tensor)
{
    (void)tensor;
    return 0;
}

int32_t FakeStarsQueryGetWorkspaceSize(aclTensor *input, aclTensor *output, uint64_t *workspaceSize,
                                       aclOpExecutor **executor)
{
    (void)input;
    (void)output;
    *workspaceSize = 1024U;
    *executor = reinterpret_cast<aclOpExecutor *>(0xAAAA0000ULL);
    return 0;
}

int32_t FakeStarsQuery(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, void *stream)
{
    (void)workspace;
    (void)workspaceSize;
    (void)executor;
    (void)stream;
    return 0;
}

struct FnPointerGuard {
    aclrtMallocFunc malloc{AscendRtApi().pAclrtMalloc_};
    aclrtFreeFunc free{AscendRtApi().pAclrtFree_};
    aclrtMemcpyFunc memcpy{AscendRtApi().pAclrtMemcpy_};
    aclrtMemsetFunc memset{AscendRtApi().pAclrtMemset_};
    aclrtCreateStreamWithConfigFunc createStream{AscendRtApi().pAclrtCreateStreamWithConfig_};
    aclrtDestroyStreamFunc destroyStream{AscendRtApi().pAclrtDestroyStream_};
    aclrtStreamGetIdFunc streamGetId{AscendRtApi().pAclrtStreamGetId_};
    aclrtCreateNotifyFunc createNotify{AscendRtApi().pAclrtCreateNotify_};
    aclrtGetNotifyIdFunc getNotifyId{AscendRtApi().pAclrtGetNotifyId_};
    aclrtDestroyNotifyFunc destroyNotify{AscendRtApi().pAclrtDestroyNotify_};
    aclrtGetCurrentContextFunc getCurrentContext{AscendRtApi().pAclrtGetCurrentContext_};
    aclrtSynchronizeStreamFunc synchronizeStream{AscendRtApi().pAclrtSynchronizeStream_};
    aclrtGetDeviceFunc getDevice{AscendRtApi().pAclrtGetDevice_};
    rtGetDeviceInfoFunc getDeviceInfo{AscendRtApi().pRtGetDeviceInfo_};
    rtStreamGetSqidFunc streamGetSqid{AscendRtApi().pRtStreamGetSqid_};
    rtStreamGetCqidFunc streamGetCqid{AscendRtApi().pRtStreamGetCqid_};
    aclrtSetStreamAttributeFunc setStreamAttribute{AscendRtApi().pAclrtSetStreamAttribute_};
    aclrtBinaryLoadFromFileFunc binaryLoadFromFile{AscendRtApi().pAclrtBinaryLoadFromFile_};
    aclrtBinaryGetFunctionFunc binaryGetFunction{AscendRtApi().pAclrtBinaryGetFunction_};
    aclrtKernelArgsInitFunc kernelArgsInit{AscendRtApi().pAclrtKernelArgsInit_};
    aclrtKernelArgsAppendFunc kernelArgsAppend{AscendRtApi().pAclrtKernelArgsAppend_};
    aclrtKernelArgsFinalizeFunc kernelArgsFinalize{AscendRtApi().pAclrtKernelArgsFinalize_};
    aclrtLaunchKernelWithConfigFunc launchKernel{AscendRtApi().pAclrtLaunchKernelWithConfig_};
    aclCreateTensorFunc createTensor{DlOpApi::pAclCreateTensor};
    aclDestroyTensorFunc destroyTensor{DlOpApi::pAclDestroyTensor};
    aclnnShmemSdmaStarsQueryGetWorkspaceSizeFunc starsQueryGetWorkspaceSize{
        DlOpApi::pAclnnShmemSdmaStarsQueryGetWorkspaceSize};
    aclnnShmemSdmaStarsQueryFunc starsQuery{DlOpApi::pAclnnShmemSdmaStarsQuery};

    ~FnPointerGuard()
    {
        AscendRtApi().pAclrtMalloc_ = malloc;
        AscendRtApi().pAclrtFree_ = free;
        AscendRtApi().pAclrtMemcpy_ = memcpy;
        AscendRtApi().pAclrtMemset_ = memset;
        AscendRtApi().pAclrtCreateStreamWithConfig_ = createStream;
        AscendRtApi().pAclrtDestroyStream_ = destroyStream;
        AscendRtApi().pAclrtStreamGetId_ = streamGetId;
        AscendRtApi().pAclrtCreateNotify_ = createNotify;
        AscendRtApi().pAclrtGetNotifyId_ = getNotifyId;
        AscendRtApi().pAclrtDestroyNotify_ = destroyNotify;
        AscendRtApi().pAclrtGetCurrentContext_ = getCurrentContext;
        AscendRtApi().pAclrtSynchronizeStream_ = synchronizeStream;
        AscendRtApi().pAclrtGetDevice_ = getDevice;
        AscendRtApi().pRtGetDeviceInfo_ = getDeviceInfo;
        AscendRtApi().pRtStreamGetSqid_ = streamGetSqid;
        AscendRtApi().pRtStreamGetCqid_ = streamGetCqid;
        AscendRtApi().pAclrtSetStreamAttribute_ = setStreamAttribute;
        AscendRtApi().pAclrtBinaryLoadFromFile_ = binaryLoadFromFile;
        AscendRtApi().pAclrtBinaryGetFunction_ = binaryGetFunction;
        AscendRtApi().pAclrtKernelArgsInit_ = kernelArgsInit;
        AscendRtApi().pAclrtKernelArgsAppend_ = kernelArgsAppend;
        AscendRtApi().pAclrtKernelArgsFinalize_ = kernelArgsFinalize;
        AscendRtApi().pAclrtLaunchKernelWithConfig_ = launchKernel;
        DlOpApi::pAclCreateTensor = createTensor;
        DlOpApi::pAclDestroyTensor = destroyTensor;
        DlOpApi::pAclnnShmemSdmaStarsQueryGetWorkspaceSize = starsQueryGetWorkspaceSize;
        DlOpApi::pAclnnShmemSdmaStarsQuery = starsQuery;
    }
};

constexpr const char *KERNEL_CONFIG_SUFFIX = "/opp/vendors/cust/op_impl/aicpu/hybm/config";

void MakeDirs(const std::string &path)
{
    for (size_t pos = 1U; pos <= path.size(); ++pos) {
        if (pos == path.size() || path[pos] == '/') {
            (void)::mkdir(path.substr(0U, pos).c_str(), 0755);
        }
    }
}

void RemoveDirs(const std::string &path)
{
    std::string current = path;
    while (!current.empty() && current != "/" && current != "/tmp") {
        (void)::rmdir(current.c_str());
        const auto slash = current.find_last_of('/');
        if (slash == std::string::npos || slash == 0U) {
            break;
        }
        current = current.substr(0U, slash);
    }
}

std::string MakeKernelJsonDir()
{
    const std::string dir = "/tmp/mf_sdma_aicpu_ut_" + std::to_string(static_cast<long>(::getpid()));
    const std::string configDir = dir + KERNEL_CONFIG_SUFFIX;
    MakeDirs(configDir);
    std::ofstream(configDir + "/libcann_hybm_kernel.json") << "{\"HybmSdmaAicpuCopy\":{}}";
    return dir;
}

class AicpuSdmaEngineTest : public testing::Test {
public:
    void SetUp() override
    {
        g_fake = FakeState{};
        AscendRtApi().pAclrtMalloc_ = &FakeMalloc;
        AscendRtApi().pAclrtFree_ = &FakeFree;
        AscendRtApi().pAclrtMemcpy_ = &FakeMemcpy;
        AscendRtApi().pAclrtMemset_ = &FakeMemset;
        AscendRtApi().pAclrtCreateStreamWithConfig_ = &FakeCreateStreamWithConfig;
        AscendRtApi().pAclrtDestroyStream_ = &FakeDestroyStream;
        AscendRtApi().pAclrtStreamGetId_ = &FakeStreamGetId;
        AscendRtApi().pAclrtCreateNotify_ = &FakeCreateNotify;
        AscendRtApi().pAclrtGetNotifyId_ = &FakeGetNotifyId;
        AscendRtApi().pAclrtDestroyNotify_ = &FakeDestroyNotify;
        AscendRtApi().pAclrtGetCurrentContext_ = &FakeGetCurrentContext;
        AscendRtApi().pAclrtSynchronizeStream_ = &FakeSynchronizeStream;
        AscendRtApi().pAclrtGetDevice_ = &FakeGetDevice;
        AscendRtApi().pRtGetDeviceInfo_ = &FakeRtGetDeviceInfo;
        AscendRtApi().pRtStreamGetSqid_ = &FakeRtStreamGetSqid;
        AscendRtApi().pRtStreamGetCqid_ = &FakeRtStreamGetCqid;
        AscendRtApi().pAclrtSetStreamAttribute_ = &FakeSetStreamAttribute;
        AscendRtApi().pAclrtBinaryLoadFromFile_ = &FakeBinaryLoadFromFile;
        AscendRtApi().pAclrtBinaryGetFunction_ = &FakeBinaryGetFunction;
        AscendRtApi().pAclrtKernelArgsInit_ = &FakeKernelArgsInit;
        AscendRtApi().pAclrtKernelArgsAppend_ = &FakeKernelArgsAppend;
        AscendRtApi().pAclrtKernelArgsFinalize_ = &FakeKernelArgsFinalize;
        AscendRtApi().pAclrtLaunchKernelWithConfig_ = &FakeLaunchKernelWithConfig;
        DlOpApi::pAclCreateTensor = &FakeCreateTensor;
        DlOpApi::pAclDestroyTensor = &FakeDestroyTensor;
        DlOpApi::pAclnnShmemSdmaStarsQueryGetWorkspaceSize = &FakeStarsQueryGetWorkspaceSize;
        DlOpApi::pAclnnShmemSdmaStarsQuery = &FakeStarsQuery;

        const char *ascendHome = std::getenv("ASCEND_HOME_PATH");
        hadAscendHome_ = ascendHome != nullptr;
        if (hadAscendHome_) {
            ascendHome_ = ascendHome;
        }
        kernelJsonDir_ = MakeKernelJsonDir();
        setenv("ASCEND_HOME_PATH", kernelJsonDir_.c_str(), 1);
        MOCKER(DlApi::LoadExtendLibrary).stubs().will(returnValue(BM_OK));
        MOCKER(&HybmStreamManager::GetThreadAclStream)
            .stubs()
            .will(returnValue(reinterpret_cast<void *>(0x55550000ULL)));
    }

    void TearDown() override
    {
        if (hadAscendHome_) {
            setenv("ASCEND_HOME_PATH", ascendHome_.c_str(), 1);
        } else {
            unsetenv("ASCEND_HOME_PATH");
        }
        const std::string configDir = kernelJsonDir_ + KERNEL_CONFIG_SUFFIX;
        (void)::remove((configDir + "/libcann_hybm_kernel.json").c_str());
        RemoveDirs(configDir);
        GlobalMockObject::verify();
        GlobalMockObject::reset();
    }

    static hybm_batch_copy_params MakeParams(std::vector<void *> &sources, std::vector<void *> &destinations,
                                             std::vector<uint64_t> &sizes)
    {
        hybm_batch_copy_params params{};
        params.sources = sources.data();
        params.destinations = destinations.data();
        params.dataSizes = sizes.data();
        params.batchSize = static_cast<uint32_t>(sizes.size());
        return params;
    }

private:
    FnPointerGuard guard_;
    std::string ascendHome_;
    bool hadAscendHome_{false};
    std::string kernelJsonDir_;
};

TEST_F(AicpuSdmaEngineTest, AicpuFlagRoutesG2GCopyToAicpuEngine)
{
    HostDataOpSDMA dataOp;
    auto engine = std::make_unique<AicpuSdmaEngine>();
    ASSERT_EQ(engine->Initialize(), BM_OK);
    dataOp.aicpuEngine_ = std::move(engine);

    EXPECT_EQ(dataOp.CopyG2G(reinterpret_cast<void *>(0x4000U), reinterpret_cast<void *>(0x3000U), 4096U,
                             COPY_AICPU_SDMA_FLAG, nullptr),
              BM_OK);
    EXPECT_EQ(g_fake.launchCount, 1U);

    std::vector<void *> sources{reinterpret_cast<void *>(0x3000U)};
    std::vector<void *> destinations{reinterpret_cast<void *>(0x4000U)};
    std::vector<uint64_t> sizes{4096U};
    auto params = MakeParams(sources, destinations, sizes);
    ExtOptions options{};
    options.flags = COPY_AICPU_SDMA_FLAG;
    EXPECT_EQ(dataOp.BatchCopyG2G(params, options), BM_OK);
    EXPECT_EQ(g_fake.launchCount, 2U);

    dataOp.aicpuEngine_->UnInitialize();
}

TEST_F(AicpuSdmaEngineTest, AicpuFlagRejectedWhenEngineUnavailable)
{
    HostDataOpSDMA dataOp;
    EXPECT_EQ(dataOp.CopyG2G(reinterpret_cast<void *>(0x4000U), reinterpret_cast<void *>(0x3000U), 4096U,
                             COPY_AICPU_SDMA_FLAG, nullptr),
              BM_NOT_SUPPORTED);

    auto engine = std::make_unique<AicpuSdmaEngine>();
    ASSERT_EQ(engine->Initialize(), BM_OK);
    engine->UnInitialize();
    dataOp.aicpuEngine_ = std::move(engine);
    EXPECT_EQ(dataOp.CopyG2G(reinterpret_cast<void *>(0x4000U), reinterpret_cast<void *>(0x3000U), 4096U,
                             COPY_AICPU_SDMA_FLAG, nullptr),
              BM_NOT_SUPPORTED);

    std::vector<void *> sources{reinterpret_cast<void *>(0x3000U)};
    std::vector<void *> destinations{reinterpret_cast<void *>(0x4000U)};
    std::vector<uint64_t> sizes{4096U};
    auto params = MakeParams(sources, destinations, sizes);
    ExtOptions options{};
    options.flags = COPY_AICPU_SDMA_FLAG;
    EXPECT_EQ(dataOp.BatchCopyG2G(params, options), BM_NOT_SUPPORTED);
}

TEST_F(AicpuSdmaEngineTest, InitializeFailsWhenChannelInfoInvalid)
{
    g_fake.sqDepth = 0U;
    AicpuSdmaEngine engine;
    EXPECT_NE(engine.Initialize(), BM_OK);
    EXPECT_FALSE(engine.inited_);
    EXPECT_FALSE(engine.IsAvailable());
}

TEST_F(AicpuSdmaEngineTest, InitializeFailsWhenKernelJsonMissing)
{
    setenv("ASCEND_HOME_PATH", "/tmp/mf_sdma_aicpu_ut_missing", 1);
    AicpuSdmaEngine engine;
    EXPECT_NE(engine.Initialize(), BM_OK);
    EXPECT_FALSE(engine.inited_);
}

TEST_F(AicpuSdmaEngineTest, InitializeFailsWhenControlBufferAllocFails)
{
    g_fake.failMallocSize = CONTROL_BUFFER_BYTES;
    AicpuSdmaEngine engine;
    EXPECT_EQ(engine.Initialize(), BM_MALLOC_FAILED);
    EXPECT_FALSE(engine.inited_);
}

TEST_F(AicpuSdmaEngineTest, InitializeFailsWhenControlBufferClearFails)
{
    g_fake.failMemsetSize = CONTROL_BUFFER_BYTES;
    AicpuSdmaEngine engine;
    EXPECT_NE(engine.Initialize(), BM_OK);
    EXPECT_FALSE(engine.inited_);
}

TEST_F(AicpuSdmaEngineTest, CopySyncWithoutInitializeIsRejected)
{
    AicpuSdmaEngine engine;
    EXPECT_EQ(engine.CopySync(reinterpret_cast<void *>(0x3000U), reinterpret_cast<void *>(0x4000U), 32U),
              BM_INVALID_PARAM);
    std::vector<void *> sources{reinterpret_cast<void *>(0x3000U)};
    std::vector<void *> destinations{reinterpret_cast<void *>(0x4000U)};
    std::vector<uint64_t> sizes{32U};
    auto params = MakeParams(sources, destinations, sizes);
    EXPECT_EQ(engine.BatchCopySync(params), BM_INVALID_PARAM);
}

TEST_F(AicpuSdmaEngineTest, InitializeTwiceAndCopyZeroLengthSucceed)
{
    AicpuSdmaEngine engine;
    ASSERT_EQ(engine.Initialize(), BM_OK);
    EXPECT_EQ(engine.Initialize(), BM_OK);
    EXPECT_TRUE(engine.IsAvailable());
    EXPECT_EQ(engine.sqDepth_, FAKE_SQ_DEPTH);
    EXPECT_EQ(engine.channelCount_, MfEnvUtil::GetOptionalUintOrDefault(env::MF_HYBM_SDMA_AICPU_CHANNEL_COUNT,
                                                                        HYBM_SDMA_AICPU_DEFAULT_CHANNELS));
    EXPECT_NE(engine.controlBuffer_, nullptr);
    EXPECT_NE(engine.binHandle_, nullptr);
    EXPECT_NE(engine.funcHandles_.sdmaCopy, nullptr);

    EXPECT_EQ(engine.CopySync(reinterpret_cast<void *>(0x3000U), reinterpret_cast<void *>(0x4000U), 0U), BM_OK);
    EXPECT_EQ(g_fake.launchCount, 0U);
    engine.UnInitialize();
    EXPECT_FALSE(engine.inited_);
    EXPECT_EQ(engine.controlBuffer_, nullptr);
    EXPECT_EQ(engine.descBuffer_, nullptr);
}

TEST_F(AicpuSdmaEngineTest, CopySyncSubmitsKernelAndGrowsDescriptorBuffer)
{
    AicpuSdmaEngine engine;
    ASSERT_EQ(engine.Initialize(), BM_OK);

    EXPECT_EQ(engine.CopySync(reinterpret_cast<void *>(0x3000U), reinterpret_cast<void *>(0x4000U), 4096U), BM_OK);
    EXPECT_EQ(g_fake.launchCount, 1U);
    EXPECT_EQ(g_fake.lastDescCount, 1U);
    EXPECT_EQ(g_fake.lastChannelCount, 1U);
    const auto firstCapacity = engine.descCapacity_;
    EXPECT_EQ(firstCapacity, sizeof(SdmaSegment));

    std::vector<void *> sources{reinterpret_cast<void *>(0x3000U), reinterpret_cast<void *>(0x7000U),
                                reinterpret_cast<void *>(0x9000U)};
    std::vector<void *> destinations{reinterpret_cast<void *>(0x4000U), reinterpret_cast<void *>(0x8000U),
                                     reinterpret_cast<void *>(0xA000U)};
    std::vector<uint64_t> sizes{1024U, 1024U, 1024U};
    auto params = MakeParams(sources, destinations, sizes);
    g_fake.postedPerRead = 3U;
    EXPECT_EQ(engine.BatchCopySync(params), BM_OK);
    EXPECT_EQ(g_fake.lastDescCount, 3U);
    EXPECT_GT(engine.descCapacity_, firstCapacity);
    engine.UnInitialize();
}

TEST_F(AicpuSdmaEngineTest, BatchCopySyncMergesContiguousSegments)
{
    AicpuSdmaEngine engine;
    ASSERT_EQ(engine.Initialize(), BM_OK);

    std::vector<void *> sources{reinterpret_cast<void *>(0x3000U), reinterpret_cast<void *>(0x3400U),
                                reinterpret_cast<void *>(0x3800U)};
    std::vector<void *> destinations{reinterpret_cast<void *>(0x4000U), reinterpret_cast<void *>(0x4400U),
                                     reinterpret_cast<void *>(0x4800U)};
    std::vector<uint64_t> sizes{1024U, 1024U, 1024U};
    auto params = MakeParams(sources, destinations, sizes);
    EXPECT_EQ(engine.BatchCopySync(params), BM_OK);
    EXPECT_EQ(g_fake.lastDescCount, 1U);
    EXPECT_EQ(g_fake.launchCount, 1U);
    engine.UnInitialize();
}

TEST_F(AicpuSdmaEngineTest, BatchCopySyncSkipsZeroLengthSegments)
{
    AicpuSdmaEngine engine;
    ASSERT_EQ(engine.Initialize(), BM_OK);

    std::vector<void *> sources{reinterpret_cast<void *>(0x3000U), reinterpret_cast<void *>(0x3400U)};
    std::vector<void *> destinations{reinterpret_cast<void *>(0x4000U), reinterpret_cast<void *>(0x4400U)};
    std::vector<uint64_t> sizes{0U, 0U};
    auto params = MakeParams(sources, destinations, sizes);
    EXPECT_EQ(engine.BatchCopySync(params), BM_OK);
    EXPECT_EQ(g_fake.launchCount, 0U);
    engine.UnInitialize();
}

TEST_F(AicpuSdmaEngineTest, BatchCopySyncRejectsOversizedBatch)
{
    AicpuSdmaEngine engine;
    ASSERT_EQ(engine.Initialize(), BM_OK);

    void *source = reinterpret_cast<void *>(0x3000U);
    void *destination = reinterpret_cast<void *>(0x4000U);
    uint64_t size = 1024U;
    hybm_batch_copy_params params{&source, &destination, &size, 0xFFFFFFFFU};
    EXPECT_EQ(engine.BatchCopySync(params), BM_INVALID_PARAM);
    EXPECT_EQ(g_fake.launchCount, 0U);
    engine.UnInitialize();
}

TEST_F(AicpuSdmaEngineTest, CopySyncFailsWhenDescriptorAllocFails)
{
    AicpuSdmaEngine engine;
    ASSERT_EQ(engine.Initialize(), BM_OK);
    g_fake.failMallocSize = sizeof(SdmaSegment);
    EXPECT_EQ(engine.CopySync(reinterpret_cast<void *>(0x3000U), reinterpret_cast<void *>(0x4000U), 4096U),
              BM_MALLOC_FAILED);
    engine.UnInitialize();
}

TEST_F(AicpuSdmaEngineTest, CopySyncFailsWhenDescriptorCopyFails)
{
    AicpuSdmaEngine engine;
    ASSERT_EQ(engine.Initialize(), BM_OK);
    g_fake.descCopyRet = -1;
    EXPECT_EQ(engine.CopySync(reinterpret_cast<void *>(0x3000U), reinterpret_cast<void *>(0x4000U), 4096U), -1);
    engine.UnInitialize();
}

TEST_F(AicpuSdmaEngineTest, CopySyncFailsWhenControlBufferClearFails)
{
    AicpuSdmaEngine engine;
    ASSERT_EQ(engine.Initialize(), BM_OK);
    g_fake.failMemsetSize = CONTROL_BUFFER_BYTES;
    EXPECT_EQ(engine.CopySync(reinterpret_cast<void *>(0x3000U), reinterpret_cast<void *>(0x4000U), 4096U), -1);
    engine.UnInitialize();
}

TEST_F(AicpuSdmaEngineTest, CopySyncFailsWhenKernelLaunchFails)
{
    AicpuSdmaEngine engine;
    ASSERT_EQ(engine.Initialize(), BM_OK);
    g_fake.launchRet = -1;
    EXPECT_EQ(engine.CopySync(reinterpret_cast<void *>(0x3000U), reinterpret_cast<void *>(0x4000U), 4096U), -1);
    engine.UnInitialize();
}

TEST_F(AicpuSdmaEngineTest, CopySyncFailsWhenDeviceReportsKernelError)
{
    AicpuSdmaEngine engine;
    ASSERT_EQ(engine.Initialize(), BM_OK);
    g_fake.kernelRet = -2;
    EXPECT_EQ(engine.CopySync(reinterpret_cast<void *>(0x3000U), reinterpret_cast<void *>(0x4000U), 4096U), -2);
    EXPECT_TRUE(engine.IsAvailable());
    engine.UnInitialize();
}

TEST_F(AicpuSdmaEngineTest, CopySyncFailsWhenPostedCountMismatches)
{
    AicpuSdmaEngine engine;
    ASSERT_EQ(engine.Initialize(), BM_OK);
    g_fake.postedPerRead = 2U;
    EXPECT_EQ(engine.CopySync(reinterpret_cast<void *>(0x3000U), reinterpret_cast<void *>(0x4000U), 4096U), BM_ERROR);
    EXPECT_TRUE(engine.IsAvailable());
    engine.UnInitialize();
}

TEST_F(AicpuSdmaEngineTest, CopySyncFailsWhenSynchronizeFailsAndQuarantinesChannels)
{
    AicpuSdmaEngine engine;
    ASSERT_EQ(engine.Initialize(), BM_OK);
    g_fake.syncRet = -1;
    EXPECT_EQ(engine.CopySync(reinterpret_cast<void *>(0x3000U), reinterpret_cast<void *>(0x4000U), 4096U), -1);
    EXPECT_FALSE(engine.IsAvailable());

    engine.UnInitialize();
    EXPECT_FALSE(engine.inited_);
    EXPECT_EQ(engine.controlBuffer_, nullptr);
    EXPECT_EQ(engine.descBuffer_, nullptr);
}

TEST_F(AicpuSdmaEngineTest, CopyAfterQuarantineIsRejected)
{
    AicpuSdmaEngine engine;
    EXPECT_EQ(engine.Initialize(), BM_ERROR);
    EXPECT_FALSE(engine.IsAvailable());
    EXPECT_EQ(engine.CopySync(reinterpret_cast<void *>(0x3000U), reinterpret_cast<void *>(0x4000U), 4096U),
              BM_INVALID_PARAM);
    engine.UnInitialize();
}

} // namespace
