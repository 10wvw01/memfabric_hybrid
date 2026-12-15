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
#include "aiv_sdma_transport_manager.h"

#include <unistd.h>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
#include <numeric>

#include "hybm_common_include.h"
#include "vendor/vendor_api.h"
#include "vendor/ascend/dl_hal_api.h"
#include "dl_op_api.h"
#include "vendor/vendor_api.h"
#include "hybm_ptracer.h"
#include "hybm_gva.h"
#include "hybm_va_manager.h"
#include "hybm_sdma_device_copy.h"
#include "hybm_kernel_hepler.h"
#include "mf_scope_guard.h"

namespace ock {
namespace mf {

namespace transport {
namespace device {

SdmaTransportManager::~SdmaTransportManager()
{
    if (inited_) {
        CloseDevice();
    }
}

Result SdmaTransportManager::OpenDevice(const TransportOptions &options)
{
    BM_LOG_DEBUG(rankId_ << " start to init sdma with " << options);

    std::unique_lock<std::mutex> unique_lock(mutex_);
    if (inited_) {
        return BM_OK;
    }

    auto rollback = make_scope_guard(this, [](SdmaTransportManager *manager) { manager->ReleaseResources(); });
    rankId_ = options.rankId;
    rankCount_ = options.rankCount;

    // 创建host测stream（910B/910_93按照最大AIV核数申请）
    auto ret = CreateStarsStreams(MAX_AIV_PER_NPU);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "create stars stream failed, ret=" << ret, ret);

    constexpr size_t workspaceSize = 16 * 1024; // 16KB
    ret = MallocSdmaWorkspace(workspaceSize);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "malloc sdma workspace failed, ret=" << ret, ret);

    ret = CreateNotifyIds();
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "create notify ids failed, ret=" << ret, ret);

    ret = CopyHostOpResToDevice();
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "copy host op res to device failed, ret=" << ret, ret);

    ret = LaunchSdmaAicpuKernel(reinterpret_cast<uint64_t>(opResInfoDevicePtr_), opResInfo_.workspaceAddr);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "launch sdma aicpu kernel failed, ret=" << ret, ret);

    BM_LOG_DEBUG(rankId_ << " init sdma success.");
    inited_ = true;
    rollback.release();
    return BM_OK;
}

Result SdmaTransportManager::CreateNotifyIds()
{
    uint32_t notifyIds[MAX_AIV_PER_NPU] = {0};

    uint32_t *notifyIdBase =
        reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(sdmaWorkspaceAddr_) + STARS_NOTIFY_ADDR_OFFSET);
    int ret = 0;
    for (size_t i = 0; i < MAX_AIV_PER_NPU; i++) {
        notifyArr_[i] = nullptr;
        ret = VendorApi::Api()->CreateNotify(&notifyArr_[i], 0);
        BM_ASSERT_LOG_AND_RETURN(ret == 0, "create notify failed, ret=" << ret, ret);
        ret = VendorApi::Api()->GetNotifyId(notifyArr_[i], &notifyIds[i]);
        BM_ASSERT_LOG_AND_RETURN(ret == 0, "get notify id failed, ret=" << ret, ret);
    }
    ret = VendorApi::Api()->Memcpy(notifyIdBase, MAX_AIV_PER_NPU * sizeof(uint32_t), notifyIds,
                                   MAX_AIV_PER_NPU * sizeof(uint32_t), ACL_MEMCPY_HOST_TO_DEVICE);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "memcpy notify id failed, ret=" << ret, ret);

    return BM_OK;
}

Result SdmaTransportManager::CreateStarsStreams(int32_t channel_num)
{
    int32_t userId = -1;
    auto ret = VendorApi::Api()->GetDevice(&userId);
    BM_ASSERT_LOG_AND_RETURN(ret == 0 && userId >= 0,
                             "AclrtGetDevice() return=" << ret << ", output deviceId=" << userId,
                             BM_DL_FUNCTION_FAILED);

    int64_t dieId = -1;
    constexpr int infoTypePhyDieId = 19;
    ret = VendorApi::Api()->GetDeviceInfo(userId, 0, infoTypePhyDieId, &dieId);

    BM_ASSERT_LOG_AND_RETURN(ret == 0 && dieId >= 0, "get physical die failed", BM_ERROR);
    deviceId_ = static_cast<uint32_t>(dieId);

    streams_.resize(channel_num);
    for (int32_t i = 0; i < channel_num; i++) {
        streams_[i].stream = 0;

        void *stream = nullptr;
        constexpr uint32_t configValue = 0x00000020U;
        ret = VendorApi::Api()->CreateStreamWithConfig(&stream, 0, configValue);
        BM_ASSERT_LOG_AND_RETURN(ret == 0, "create stream " << i << " failed, ret=" << ret, ret);
        streams_[i].stream = reinterpret_cast<uint64_t>(stream);

        int32_t streamId = 0;
        ret = VendorApi::Api()->StreamGetId(stream, &streamId);
        if (ret != 0) {
            BM_LOG_ERROR(rankId_ << " get stream id " << i << " failed");
            return BM_ERROR;
        }
        uint32_t sqId = 0;
        ret = VendorApi::Api()->RtStreamGetSqid(stream, &sqId);
        if (ret != 0) {
            BM_LOG_ERROR(rankId_ << " get sqid " << i << " failed");
            return BM_ERROR;
        }
        uint32_t cqId = 0;
        uint32_t logicCqId = 0;
        ret = VendorApi::Api()->RtStreamGetCqid(stream, &cqId, &logicCqId);
        if (ret != 0) {
            BM_LOG_ERROR(rankId_ << " get cqid " << i << " failed");
            return BM_ERROR;
        }
        void *ctx = nullptr;
        ret = VendorApi::Api()->GetCurrentContext(&ctx);
        if (ret != 0) {
            BM_LOG_ERROR(rankId_ << " get context " << i << " failed");
            return BM_ERROR;
        }
        streams_[i].ctx = reinterpret_cast<uint64_t>(ctx);
        streams_[i].streamId = streamId;
        streams_[i].sqId = sqId;
        streams_[i].cqId = cqId;
        streams_[i].logicCqId = logicCqId;
        streams_[i].devId = dieId;
        BM_LOG_DEBUG(rankId_ << "create stream " << i << "," << streams_[i].stream << "," << streams_[i].devId << ","
                             << streamId << "," << sqId << "," << cqId << "," << logicCqId << "," << streams_[i].ctx);
    }
    BM_LOG_INFO(rankId_ << " create " << channel_num << " stars streams success.");
    return BM_OK;
}

Result SdmaTransportManager::MallocSdmaWorkspace(size_t workspaceSize)
{
    void *sdmaWorkspace = nullptr;
    auto ret = VendorApi::Api()->Malloc(&sdmaWorkspace, workspaceSize, 0);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "malloc sdma workspace failed, ret=" << ret, ret);
    sdmaWorkspaceAddr_ = reinterpret_cast<uint64_t>(sdmaWorkspace);
    ret = VendorApi::Api()->Memset(sdmaWorkspace, workspaceSize, 0, workspaceSize);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "memset sdma workspace failed, ret=" << ret, ret);
    BM_LOG_INFO(rankId_ << " malloc sdmaWorkspace success.");
    return BM_OK;
}

uint64_t SdmaTransportManager::GetSdmaWorkSpaceAddr() const
{
    return sdmaWorkspaceAddr_;
}

Result SdmaTransportManager::CopyHostOpResToDevice()
{
    void *streamsDevicePtr = nullptr;
    size_t streamsSize = streams_.size() * sizeof(HostStreamInfo);
    auto ret = VendorApi::Api()->Malloc(&streamsDevicePtr, streamsSize, 0);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "malloc streams device ptr failed, ret=" << ret, ret);
    opResInfo_.streamsAddr = reinterpret_cast<uint64_t>(streamsDevicePtr);
    ret = VendorApi::Api()->Memcpy(streamsDevicePtr, streamsSize, streams_.data(), streamsSize,
                                   ACL_MEMCPY_HOST_TO_DEVICE);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "memcpy streams to device failed, ret=" << ret, ret);

    opResInfo_.size = streams_.size();
    opResInfo_.workspaceAddr = sdmaWorkspaceAddr_;

    size_t opResSize = sizeof(opResInfo_);
    ret = VendorApi::Api()->Malloc(&opResInfoDevicePtr_, opResSize, 0);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "malloc op res device ptr failed, ret=" << ret, ret);
    ret = VendorApi::Api()->Memset(opResInfoDevicePtr_, opResSize, 0, opResSize);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "memset op res device ptr failed, ret=" << ret, ret);
    ret = VendorApi::Api()->Memcpy(opResInfoDevicePtr_, opResSize, &opResInfo_, opResSize, ACL_MEMCPY_HOST_TO_DEVICE);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "memcpy op res to device failed, ret=" << ret, ret);

    BM_LOG_INFO(rankId_ << " copy op res to device success.");
    return BM_OK;
}

Result SdmaTransportManager::CreateAclTensor(const std::vector<uint64_t> &host_data, const std::vector<int64_t> &shape,
                                             void **device_addr, aclDataType data_type, aclTensor **tensor)
{
    *tensor = nullptr;
    *device_addr = nullptr;
    auto size = std::accumulate(shape.begin(), shape.end(), static_cast<int64_t>(1),
                                [](int64_t a, int64_t b) { return a * b; }) *
                sizeof(uint64_t);
    auto ret = VendorApi::Api()->Malloc(device_addr, size, 0);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "malloc device memory failed, ret=" << ret, ret);
    auto dev_guard = make_scope_guard(*device_addr, [](void *addr) { VendorApi::Api()->Free(addr); });
    ret = VendorApi::Api()->Memcpy(*device_addr, size, host_data.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != 0) {
        BM_LOG_ERROR(rankId_ << " memcpy host data to device failed, ret=" << ret);
        *device_addr = nullptr;
        return ret;
    }

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = DlOpApi::AclCreateTensor(shape.data(), shape.size(), data_type, strides.data(), 0,
                                       aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *device_addr);
    if (*tensor == nullptr) {
        BM_LOG_ERROR(rankId_ << " create acl tensor failed");
        *device_addr = nullptr;
        return BM_ERROR;
    }
    auto tensor_guard = make_scope_guard(*tensor, [](aclTensor *t) { DlOpApi::AclDestroyTensor(t); });

    // 放弃所有权，交给外部接管
    dev_guard.release();
    tensor_guard.release();
    return BM_OK;
}

Result SdmaTransportManager::LaunchSdmaAicpuKernel(uint64_t streams_addr, uint64_t sdmaWorkspaceAddr)
{
    void *aicpuStream = nullptr;
    static uint32_t ACL_STREAM_FAST_LAUNCH = 1U;
    static uint32_t ACL_STREAM_FAST_SYNC = 2U;
    auto ret = VendorApi::Api()->CreateStreamWithConfig(&aicpuStream, 0, ACL_STREAM_FAST_LAUNCH | ACL_STREAM_FAST_SYNC);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "create aicpu stream failed, ret=" << ret, ret);
    auto stream_guard = make_scope_guard(aicpuStream, [](void *stm) { VendorApi::Api()->DestroyStream(stm); });
    aclrtStreamAttrValue value;
    value.failureMode = 1; // 遇错即停
    ret = VendorApi::Api()->SetStreamAttribute(aicpuStream, ACL_STREAM_ATTR_FAILURE_MODE, &value);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "set aicpu stream attribute failed, ret=" << ret, ret);

    std::vector<int64_t> in_shape = {2};
    std::vector<int64_t> out_shape = {1};
    std::vector<uint64_t> in_host_data = {streams_addr, sdmaWorkspaceAddr};
    std::vector<uint64_t> out_host_data = {0};

    void *inDeviceAddr = nullptr;
    aclTensor *input = nullptr;
    ret = CreateAclTensor(in_host_data, in_shape, &inDeviceAddr, aclDataType::ACL_UINT64, &input);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "create input acl tensor failed, ret=" << ret, ret);
    auto input_dev_guard = make_scope_guard(inDeviceAddr, [](void *addr) { VendorApi::Api()->Free(addr); });
    auto input_tensor_guard = make_scope_guard(input, [](aclTensor *t) { DlOpApi::AclDestroyTensor(t); });

    void *outDeviceAddr = nullptr;
    aclTensor *output = nullptr;
    ret = CreateAclTensor(out_host_data, out_shape, &outDeviceAddr, aclDataType::ACL_UINT64, &output);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "create output acl tensor failed, ret=" << ret, ret);
    auto output_dev_guard = make_scope_guard(outDeviceAddr, [](void *addr) { VendorApi::Api()->Free(addr); });
    auto output_tensor_guard = make_scope_guard(output, [](aclTensor *t) { DlOpApi::AclDestroyTensor(t); });

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    ret = DlOpApi::AclnnShmemSdmaStarsQueryGetWorkspaceSize(input, output, &workspaceSize, &executor);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "query workspace size failed, ret=" << ret, ret);

    void *workspace = nullptr;
    auto workspace_guard = make_scope_guard(static_cast<void *>(nullptr), [](void *) {});
    if (workspaceSize > 0) {
        ret = VendorApi::Api()->Malloc(&workspace, workspaceSize, 0);
        BM_ASSERT_LOG_AND_RETURN(ret == 0, "malloc workspace failed, ret=" << ret, ret);
        workspace_guard = make_scope_guard(workspace, [](void *addr) { VendorApi::Api()->Free(addr); });
    }
    ret = DlOpApi::AclnnShmemSdmaStarsQuery(workspace, workspaceSize, executor, aicpuStream);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "query failed, ret=" << ret, ret);
    ret = VendorApi::Api()->SynchronizeStream(aicpuStream);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "synchronize stream failed, ret=" << ret, ret);
    return BM_OK;
}

Result SdmaTransportManager::CloseDevice()
{
    std::lock_guard<std::mutex> lock(mutex_);
    ReleaseResources();
    return BM_OK;
}

void SdmaTransportManager::ReleaseResources()
{
    if (opResInfo_.streamsAddr) {
        (void)VendorApi::Api()->Free(reinterpret_cast<void *>(opResInfo_.streamsAddr));
        opResInfo_.streamsAddr = 0;
    }

    if (opResInfoDevicePtr_) {
        (void)VendorApi::Api()->Free(opResInfoDevicePtr_);
        opResInfoDevicePtr_ = nullptr;
    }

    if (sdmaWorkspaceAddr_) {
        (void)VendorApi::Api()->Free(reinterpret_cast<void *>(sdmaWorkspaceAddr_));
        sdmaWorkspaceAddr_ = 0;
    }

    for (auto &stream : streams_) {
        if (stream.stream) {
            (void)VendorApi::Api()->DestroyStream(reinterpret_cast<void *>(stream.stream));
        }
    }

    for (size_t i = 0; i < MAX_AIV_PER_NPU; i++) {
        if (notifyArr_[i]) {
            (void)VendorApi::Api()->DestroyNotify(notifyArr_[i]);
            notifyArr_[i] = nullptr;
        }
    }

    sparseCopy_.reset();
    streams_.clear();
    opResInfo_ = {};
    inited_ = false;
    BM_LOG_INFO(rankId_ << " sdma transport finalize.");
}

SparseCopyResources::~SparseCopyResources()
{
    if (deviceContext != nullptr) {
        auto ret = VendorApi::Api()->Free(deviceContext);
        if (ret != BM_OK) {
            BM_LOG_ERROR("free SDMA sparse context failed, ret=" << ret);
        }
    }
}

Result SdmaTransportManager::PrepareDeviceCopy(uint32_t rankId, uint64_t poolBase, uint64_t poolSize)
{
    std::lock_guard<std::mutex> lock(mutex_);

    const auto allocation = HybmVaManager::GetInstance().FindAllocByVa(poolBase, HVM_HVA);
    const auto &region = allocation.first.base;
    if (!allocation.second || allocation.first.IsImported() || region.memType != HYBM_MEM_TYPE_HOST ||
        poolSize > region.size - (poolBase - region.va[HVM_HVA]) || region.va[HVM_DVA] == 0) {
        BM_LOG_ERROR("SDMA pool must have a contiguous local device mapping, base=" << poolBase
                                                                                    << " size=" << poolSize);
        return BM_INVALID_PARAM;
    }
    HybmSdmaDeviceCopyContext ctx{};
    ctx.poolBase = poolBase;
    ctx.poolSize = poolSize;
    ctx.devicePoolBase = region.va[HVM_DVA] + (poolBase - region.va[HVM_HVA]);
    auto ret = VendorApi::Api()->Memcpy(&ctx.channel, sizeof(ctx.channel),
                                        reinterpret_cast<void *>(sdmaWorkspaceAddr_ + HYBM_SDMA_CHANNEL_TABLE_OFFSET),
                                        sizeof(ctx.channel), ACL_MEMCPY_DEVICE_TO_HOST);
    BM_ASSERT_LOG_AND_RETURN(ret == BM_OK, "read SDMA channel failed, ret=" << ret, ret);
    ret = VendorApi::Api()->GetNotifyId(notifyArr_[0], &ctx.notifyId);
    BM_ASSERT_LOG_AND_RETURN(ret == BM_OK, "get SDMA notify id failed, ret=" << ret, ret);
    if (ctx.channel.sqBase == 0 || ctx.channel.sqDepth < 4 || ctx.channel.sqDepth > 65536 ||
        ctx.channel.sqTail >= ctx.channel.sqDepth || ctx.channel.streamId > UINT16_MAX || ctx.notifyId > 8191) {
        BM_LOG_ERROR("unsupported A3 SDMA query result, sq=" << ctx.channel.sqId << " depth=" << ctx.channel.sqDepth
                                                             << " tail=" << ctx.channel.sqTail
                                                             << " notify=" << ctx.notifyId);
        return BM_NOT_SUPPORTED;
    }

    sparseCopy_ = std::make_unique<SparseCopyResources>();

    DeviceKernelNames names{};
    names.funcTransfer = "HybmSdmaDeviceCopy";
    DeviceFuncHandles handles{};
    ret = LoadDeviceKernelAndGetHandles(names, sparseCopy_->kernelHandle, handles);
    if (ret != BM_OK) {
        return ret;
    }
    sparseCopy_->function = handles.batchTransfer;
    void *storage = nullptr;
    ret = VendorApi::Api()->Malloc(&storage, sizeof(ctx), 0);
    BM_ASSERT_LOG_AND_RETURN(ret == BM_OK, "allocate SDMA sparse context failed, ret=" << ret, ret);
    auto storageGuard = make_scope_guard(storage, [](void *ptr) { VendorApi::Api()->Free(ptr); });
    ret = VendorApi::Api()->Memcpy(storage, sizeof(ctx), &ctx, sizeof(ctx), ACL_MEMCPY_HOST_TO_DEVICE);
    BM_ASSERT_LOG_AND_RETURN(ret == BM_OK, "initialize SDMA sparse context failed, ret=" << ret, ret);
    sparseCopy_->poolBase = poolBase;
    sparseCopy_->poolSize = poolSize;
    sparseCopy_->deviceContext = static_cast<HybmSdmaDeviceCopyContext *>(storageGuard.abandon());
    return BM_OK;
}

Result SdmaTransportManager::DeviceCopy(const hybm_device_copy_params &params)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (sparseCopy_ == nullptr || sparseCopy_->deviceContext == nullptr || sparseCopy_->submissionFailed) {
        BM_LOG_ERROR("SDMA sparse resources unavailable or submission failed");
        return BM_NOT_INITIALIZED;
    }
    HybmSdmaDeviceCopyArgs args{sparseCopy_->deviceContext, params.srcPtrs, params.dstPtrs, params.lenPtrs,
                                params.sizePtr};
    auto ret = LaunchAicpuKernel(sparseCopy_->function, params.stream, &args, sizeof(args));
    if (ret == BM_OK) {
        ret = VendorApi::Api()->WaitAndResetNotify(notifyArr_[0], params.stream, 60);
    }
    if (ret != BM_OK) {
        sparseCopy_->submissionFailed = true;
        BM_LOG_ERROR("SDMA sparse launch/wait failed, stream=" << params.stream << " ret=" << ret);
    }
    return ret;
}
} // namespace device
} // namespace transport
} // namespace mf
} // namespace ock
