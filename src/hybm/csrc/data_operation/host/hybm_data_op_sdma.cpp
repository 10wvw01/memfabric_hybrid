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
/*
 * Related upstream references; the original source is not established.
 * https://gitcode.com/cann/runtime/blob/v9.1.0/src/runtime/core/src/task/task_info/cmo/cmo_task_v100.cc
 * Upstream copyright:
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Compared with references: Constructed SQEs for local SDMA operations.
 * Upstream copyright and license notices: Open_Source_Software_Notice.md
 */
#include "hybm_data_op_sdma.h"

#include <algorithm>
#include <atomic>
#include <new>
#include <string>
#include <vector>

#include "hybm_aicpu_sdma_engine.h"
#include "hybm_logger.h"
#include "mf_env_define.h"
#include "mf_env_util.h"
#include "vendor/vendor_api.h"
#include "vendor/ascend/dl_hal_api.h"
#include "dl_hybm_copy_extend.h"
#include "hybm_ptracer.h"
#include "hybm_data_op.h"
#include "hybm_gva.h"
#include "hybm_stream_manager.h"
#include "hybm_va_manager.h"

namespace ock {
namespace mf {
constexpr uint32_t HYBM_SINGLE_PARAM_NUM = 16 * 1024;
constexpr uint64_t HYBM_SINGLE_PARAM_SIZE = HYBM_SINGLE_PARAM_NUM * 3 * 8;
constexpr uint64_t HYBM_PARAM_SPACE_CAP = 170;
constexpr uint64_t HYBM_PARAM_SPACE_SIZE = 64 * 1024 * 1024; // HYBM_SINGLE_PARAM_SIZE * HYBM_PARAM_SPACE_CAP = 63.75M
constexpr uint64_t HYBM_PARAM_SPACE_META_OFFSET = HYBM_SINGLE_PARAM_SIZE * HYBM_PARAM_SPACE_CAP; // last 256K
constexpr uint64_t HYBM_PARAM_META_IDX_BASE = 8; // 8 * 8B = 64B, aicore cacheline is 64B

namespace {

// 单个 staging 分块的上限；单段本身超过该值时仍按单段分配
constexpr uint64_t HYBM_SDMA_HOST_STAGING_MAX = 32ULL * 1024 * 1024;
// 单次 batch memcpy 的条目上限，与 device_rdma 的取值保持一致
constexpr uint32_t HYBM_SDMA_MEMCPY_BATCH_CAP = 4096;
// staging 内每段起始地址按 cacheline 对齐
constexpr uint64_t HYBM_SDMA_STAGING_ALIGN = 64ULL;

// 老版本 CANN 未导出 aclrtMemcpyBatch，探测到后不再重复尝试
std::atomic<bool> g_sdmaBatchMemcpyUnsupported{false};

constexpr uint32_t DEFAULT_EXTEND_CONCURRENT = 32U;
constexpr uint32_t MAX_EXTEND_CONCURRENT = 64U;

uint32_t HybmExtendConcurrent() noexcept
{
    static const uint32_t concurrent = []() {
        const std::string &configured = env::MF_HYBM_EXTEND_CONCURRENT;
        uint32_t value = DEFAULT_EXTEND_CONCURRENT;
        if (configured.empty()) {
            return value;
        }
        if (!MfEnvUtil::GetOptionalUint(configured, value) || value == 0U || value > MAX_EXTEND_CONCURRENT) {
            BM_LOG_WARN("extend aiv: invalid MF_HYBM_EXTEND_CONCURRENT=" << configured << ", fallback to "
                                                                         << DEFAULT_EXTEND_CONCURRENT);
            return DEFAULT_EXTEND_CONCURRENT;
        }
        BM_LOG_INFO("extend aiv: concurrent blocks " << value << " from MF_HYBM_EXTEND_CONCURRENT");
        return value;
    }();
    return concurrent;
}

bool UseExtendAiv(uint32_t flags) noexcept
{
    return (flags & COPY_EXTEND_FLAG) != 0U || VendorApi::Api()->GetSocName() == AscendSocType::ASCEND_950;
}

uint64_t AlignStagingOffset(uint64_t offset) noexcept
{
    return (offset + HYBM_SDMA_STAGING_ALIGN - 1U) & ~(HYBM_SDMA_STAGING_ALIGN - 1U);
}

SdmaStagingChunk LocateStagingChunk(const uint64_t counts[], uint32_t batchSize, uint32_t begin) noexcept
{
    SdmaStagingChunk chunk;
    chunk.begin = begin;
    chunk.end = begin;
    while (chunk.end < batchSize) {
        const uint64_t bytes = counts[chunk.end];
        // 零长度段不占空间，也不产生对齐填充
        const uint64_t offset = bytes == 0 ? chunk.bytes : AlignStagingOffset(chunk.bytes);
        if (chunk.end > chunk.begin && offset + bytes > HYBM_SDMA_HOST_STAGING_MAX) {
            break;
        }
        chunk.bytes = offset + bytes;
        chunk.end++;
    }
    return chunk;
}

struct StagingLayout {
    std::vector<void *> gvaAddrs;
    std::vector<void *> hostAddrs;
    std::vector<void *> stagingAddrs;
    std::vector<uint64_t> sizes;
};

bool BuildStagingLayout(StagingLayout &layout, void *gvaAddrs[], void *hostAddrs[], const uint64_t counts[],
                        const SdmaStagingChunk &chunk, uint8_t *stagingBase) noexcept
{
    try {
        const uint32_t segCount = chunk.end - chunk.begin;
        layout.gvaAddrs.reserve(segCount);
        layout.hostAddrs.reserve(segCount);
        layout.stagingAddrs.reserve(segCount);
        layout.sizes.reserve(segCount);
        uint64_t offset = 0;
        for (uint32_t i = chunk.begin; i < chunk.end; i++) {
            if (counts[i] == 0) {
                continue;
            }
            offset = AlignStagingOffset(offset);
            layout.gvaAddrs.push_back(gvaAddrs[i]);
            layout.hostAddrs.push_back(hostAddrs[i]);
            layout.stagingAddrs.push_back(stagingBase + offset);
            layout.sizes.push_back(counts[i]);
            offset += counts[i];
        }
    } catch (const std::bad_alloc &) {
        return false;
    }
    return true;
}

Result MemcpyHostDeviceByBatch(void **destAddrs, void **srcAddrs, const uint64_t *sizes, uint32_t count,
                               bool hostToDevice) noexcept
{
    const auto deviceLoc = aclrtMemLocation{static_cast<uint32_t>(HybmGetInitDeviceId()),
                                            aclrtMemLocationType::ACL_MEM_LOCATION_TYPE_DEVICE};
    const auto hostLoc = aclrtMemLocation{0, aclrtMemLocationType::ACL_MEM_LOCATION_TYPE_HOST};
    const uint32_t cap = std::min(count, HYBM_SDMA_MEMCPY_BATCH_CAP);
    try {
        std::vector<aclrtMemcpyBatchAttr> attrs(cap);
        std::vector<size_t> attrIds(cap);
        std::vector<size_t> batchSizes(cap);
        for (uint32_t i = 0; i < cap; i++) {
            attrs[i] = hostToDevice ? aclrtMemcpyBatchAttr{deviceLoc, hostLoc, {}}
                                    : aclrtMemcpyBatchAttr{hostLoc, deviceLoc, {}};
            attrIds[i] = i;
        }

        for (uint32_t beg = 0; beg < count; beg += cap) {
            const uint32_t now = std::min(cap, count - beg);
            for (uint32_t i = 0; i < now; i++) {
                batchSizes[i] = sizes[beg + i];
            }
            size_t failIdx = 0;
            auto ret =
                VendorApi::Api()->MemcpyBatch(destAddrs + beg, batchSizes.data(), srcAddrs + beg, batchSizes.data(),
                                              now, attrs.data(), attrIds.data(), now, &failIdx);
            if (ret != BM_OK) {
                BM_LOG_DEBUG("sdma staging batch memcpy failed, ret: " << ret << " hostToDevice: " << hostToDevice
                                                                       << " failIndex: " << beg + failIdx);
                return ret;
            }
        }
    } catch (const std::bad_alloc &) {
        BM_LOG_ERROR("sdma staging batch memcpy descriptor allocation failed, count: " << count);
        return BM_MALLOC_FAILED;
    }
    return BM_OK;
}

Result MemcpyHostDeviceByAsync(void **destAddrs, void **srcAddrs, const uint64_t *sizes, uint32_t count,
                               bool hostToDevice) noexcept
{
    const uint32_t kind = hostToDevice ? ACL_MEMCPY_HOST_TO_DEVICE : ACL_MEMCPY_DEVICE_TO_HOST;
    auto stream = HybmStreamManager::GetThreadAclStream();
    for (uint32_t i = 0; i < count; i++) {
        Result ret = BM_UNDER_API_UNLOAD;
        if (stream != nullptr) {
            ret = VendorApi::Api()->MemcpyAsync(destAddrs[i], sizes[i], srcAddrs[i], sizes[i], kind, stream);
        }
        if (ret != BM_OK) {
            // 非 pinned host 内存不支持异步拷贝，退化为同步拷贝
            ret = VendorApi::Api()->Memcpy(destAddrs[i], sizes[i], srcAddrs[i], sizes[i], kind);
        }
        if (ret != BM_OK) {
            BM_LOG_ERROR("sdma staging memcpy failed, ret: " << ret << " hostToDevice: " << hostToDevice
                                                             << " index: " << i << " size: " << sizes[i]);
            if (stream != nullptr) {
                (void)VendorApi::Api()->SynchronizeStream(stream);
            }
            return ret;
        }
    }
    if (stream != nullptr) {
        auto ret = VendorApi::Api()->SynchronizeStream(stream);
        if (ret != BM_OK) {
            BM_LOG_ERROR("sdma staging memcpy synchronize failed, ret: " << ret << " hostToDevice: " << hostToDevice);
            return ret;
        }
    }
    return BM_OK;
}

Result BatchMemcpyHostDevice(void **destAddrs, void **srcAddrs, const uint64_t *sizes, uint32_t count,
                             bool hostToDevice) noexcept
{
    if (count == 0) {
        return BM_OK;
    }
    // A5(950) 沿用 device_rdma 的策略，不使用批量 memcpy 接口
    const bool useBatchApi = VendorApi::Api()->GetSocName() != AscendSocType::ASCEND_950 &&
                             !g_sdmaBatchMemcpyUnsupported.load(std::memory_order_relaxed);
    if (useBatchApi) {
        auto ret = MemcpyHostDeviceByBatch(destAddrs, srcAddrs, sizes, count, hostToDevice);
        if (ret == BM_OK) {
            return BM_OK;
        }
        if (ret == BM_UNDER_API_UNLOAD) {
            g_sdmaBatchMemcpyUnsupported.store(true, std::memory_order_relaxed);
            BM_LOG_WARN("sdma staging batch memcpy is unavailable, fallback to per-segment");
        } else {
            BM_LOG_WARN("sdma staging batch memcpy failed, ret: " << ret << " hostToDevice: " << hostToDevice
                                                                  << " count: " << count);
        }
    }
    return MemcpyHostDeviceByAsync(destAddrs, srcAddrs, sizes, count, hostToDevice);
}
} // namespace

HostDataOpSDMA::HostDataOpSDMA() noexcept = default;

HostDataOpSDMA::HostDataOpSDMA(uint32_t rankId) noexcept
{
    if (VendorApi::Api()->GetSocName() == AscendSocType::ASCEND_310P) {
        sdmaHwts_.emplace(rankId);
    }
}

HostDataOpSDMA::~HostDataOpSDMA()
{
    HostDataOpSDMA::UnInitialize();
}

Result HostDataOpSDMA::Initialize() noexcept
{
    if (sdmaHwts_) {
        auto ret = sdmaHwts_->Initialize();
        inited_ = ret == BM_OK;
        return ret;
    }
    if (inited_) {
        return BM_OK;
    }

    auto ret = VendorApi::Api()->MallocHost(&paramSpace_, HYBM_PARAM_SPACE_SIZE);
    BM_ASSERT_LOG_AND_RETURN(ret == 0 && paramSpace_ != nullptr, "ret = " << ret << ", " << "paramSpace_ is nullptr",
                             BM_MALLOC_FAILED);

    void *output = nullptr;
    ret = DlHalApi::HalHostRegister(paramSpace_, HYBM_PARAM_SPACE_SIZE, HOST_MEM_MAP_DEV, HybmGetInitedLogicDeviceId(),
                                    &output);
    BM_ASSERT_LOG_AND_RETURN(ret == BM_OK, "register param space failed, ret:" << ret, BM_ERROR);

    auto mask = reinterpret_cast<uint64_t *>(reinterpret_cast<uint64_t>(paramSpace_) + HYBM_PARAM_SPACE_META_OFFSET);
    const uint64_t concurrent = HybmExtendConcurrent();
    for (uint32_t i = 0; i < HYBM_PARAM_SPACE_CAP; i++) {
        __atomic_store_n(mask + i * HYBM_PARAM_META_IDX_BASE, concurrent, __ATOMIC_RELEASE);
    }

    paramOffset_ = reinterpret_cast<uint64_t>(output) - reinterpret_cast<uint64_t>(paramSpace_);
    paramSpaceIdx_ = 0;

    if (VendorApi::Api()->GetSocName() == AscendSocType::ASCEND_910C ||
        VendorApi::Api()->GetSocName() == AscendSocType::ASCEND_950) {
        auto engine = std::make_unique<AicpuSdmaEngine>();
        auto ret = engine->Initialize();
        if (ret != BM_OK) {
            BM_LOG_WARN("AICPU SDMA initialization failed, ret: " << ret << ", synchronous G2G copies use Host SDMA.");
        } else {
            aicpuEngine_ = std::move(engine);
            BM_LOG_INFO("AICPU SDMA engine ready, synchronous G2G copies use AICPU.");
        }
    }
    inited_ = true;
    return BM_OK;
}

void HostDataOpSDMA::UnInitialize() noexcept
{
    if (sdmaHwts_) {
        inited_ = false;
        return sdmaHwts_->UnInitialize();
    }
    if (!inited_ && paramSpace_ == nullptr && aicpuEngine_ == nullptr) {
        return;
    }

    aivDirectSdma_.Close();
    if (aicpuEngine_ != nullptr) {
        aicpuEngine_->UnInitialize();
        aicpuEngine_.reset();
    }
    if (paramSpace_ != nullptr) {
        DlHalApi::HalHostUnregisterEx(paramSpace_, HybmGetInitedLogicDeviceId(), HOST_MEM_MAP_DEV);
        VendorApi::Api()->FreeHost(paramSpace_);
        paramSpace_ = nullptr;
    }
    inited_ = false;
}

Result HostDataOpSDMA::DataCopy(hybm_copy_params &params, hybm_data_copy_direction direction,
                                const ExtOptions &options) noexcept
{
    BM_ASSERT_LOG_AND_RETURN(inited_, "inited_ = " << inited_, BM_NOT_INITIALIZED);
    if (sdmaHwts_) {
        return sdmaHwts_->Submit(params, direction, options);
    }

    if (options.flags & ASYNC_COPY_FLAG || options.stream != nullptr) {
        return DataCopyAsync(params, direction, options);
    }
    Result ret;
    auto transformRet = TryTransformVa(params.src, params.dest, direction);
    if (transformRet != BM_OK) {
        return transformRet;
    }
    switch (direction) {
        case HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_LD_TO_GD);
            ret = CopyG2G(params.dest, params.src, params.dataSize, options.flags, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_LD_TO_GD, ret);
            break;
        }
        case HYBM_GLOBAL_DEVICE_TO_LOCAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_GD_TO_LD);
            ret = CopyG2G(params.dest, params.src, params.dataSize, options.flags, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_GD_TO_LD, ret);
            break;
        }
        case HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_LH_TO_GD);
            ret = CopyLH2GD(params.dest, params.src, params.dataSize, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_LH_TO_GD, ret);
            break;
        }
        case HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_GD_TO_LH);
            ret = CopyGD2LH(params.dest, params.src, params.dataSize, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_GD_TO_LH, ret);
            break;
        }
        case HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_GD_TO_GD);
            ret = CopyG2G(params.dest, params.src, params.dataSize, options.flags, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_GD_TO_GD, ret);
            break;
        }
        case HYBM_GLOBAL_DEVICE_TO_GLOBAL_HOST: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_GD_TO_GH);
            ret = CopyG2G(params.dest, params.src, params.dataSize, options.flags, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_GD_TO_GH, ret);
            break;
        }
        case HYBM_GLOBAL_HOST_TO_GLOBAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_GH_TO_GD);
            ret = CopyG2G(params.dest, params.src, params.dataSize, options.flags, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_GH_TO_GD, ret);
            break;
        }
        case HYBM_GLOBAL_HOST_TO_GLOBAL_HOST: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_GH_TO_GD);
            ret = CopyG2G(params.dest, params.src, params.dataSize, options.flags, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_GH_TO_GD, ret);
            break;
        }
        case HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_LD_TO_GH);
            ret = CopyG2G(params.dest, params.src, params.dataSize, options.flags, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_LD_TO_GH, ret);
            break;
        }
        case HYBM_LOCAL_HOST_TO_GLOBAL_HOST: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_LH_TO_GH);
            ret = CopyLH2GH(params.dest, params.src, params.dataSize, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_LH_TO_GH, ret);
            break;
        }
        case HYBM_GLOBAL_HOST_TO_LOCAL_HOST: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_GH_TO_LH);
            ret = CopyGH2LH(params.dest, params.src, params.dataSize, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_GH_TO_LH, ret);
            break;
        }
        case HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_GH_TO_LD);
            ret = CopyG2G(params.dest, params.src, params.dataSize, options.flags, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_GH_TO_LD, ret);
            break;
        }
        default:
            BM_LOG_ERROR("data copy invalid direction: " << direction);
            ret = BM_INVALID_PARAM;
    }
    return ret;
}

Result HostDataOpSDMA::CopyLH2GD(void *gvaAddr, const void *hostAddr, size_t count, void *stream) noexcept
{
    void *copyDevice;
    auto ret = VendorApi::Api()->Malloc(&copyDevice, count, 0);
    if (ret != 0) {
        BM_LOG_ERROR("AclrtMalloc temp copy memory failed, ret: " << ret << " size: " << count << std::hex
                                                                  << " hostAddr: " << hostAddr);
        return BM_DL_FUNCTION_FAILED;
    }

    ret = VendorApi::Api()->Memcpy(copyDevice, count, hostAddr, count, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != 0) {
        BM_LOG_ERROR("AclrtMemcpy(H2D) to temp copy memory failed, ret: " << ret << std::hex << " src: " << hostAddr
                                                                          << " dst: " << copyDevice << std::dec
                                                                          << " size: " << count);
        VendorApi::Api()->Free(copyDevice);
        return BM_DL_FUNCTION_FAILED;
    }

    auto result = CopyG2G(gvaAddr, copyDevice, count, 0, nullptr);
    if (result != BM_OK) {
        VendorApi::Api()->Free(copyDevice);
        return result;
    }

    VendorApi::Api()->Free(copyDevice);
    return BM_OK;
}

Result HostDataOpSDMA::CopyGD2LH(void *hostAddr, const void *gvaAddr, size_t count, void *stream) noexcept
{
    void *copyDevice;
    auto ret = VendorApi::Api()->Malloc(&copyDevice, count, 0);
    if (ret != 0) {
        BM_LOG_ERROR("allocate temp copy memory on local device failed: " << ret);
        return BM_DL_FUNCTION_FAILED;
    }

    auto result = CopyG2G(copyDevice, gvaAddr, count, 0, nullptr);
    if (result != BM_OK) {
        VendorApi::Api()->Free(copyDevice);
        return result;
    }

    ret = VendorApi::Api()->Memcpy(hostAddr, count, copyDevice, count, ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != 0) {
        BM_LOG_ERROR("copy data on temp DEVICE to GVA failed: " << ret);
        VendorApi::Api()->Free(copyDevice);
        return BM_DL_FUNCTION_FAILED;
    }

    VendorApi::Api()->Free(copyDevice);
    return BM_OK;
}

Result HostDataOpSDMA::DataCopyAsync(hybm_copy_params &params, hybm_data_copy_direction direction,
                                     const ExtOptions &options) noexcept
{
    if (sdmaHwts_) {
        auto ret = sdmaHwts_->Submit(params, direction, options);
        // 异步接口的正返回值保留给等待 ID，不能把 HAL 的正错误码当作提交成功。
        return ret > 0 ? BM_DL_FUNCTION_FAILED : ret;
    }
    Result ret;
    auto transformRet = TryTransformVa(params.src, params.dest, direction);
    if (transformRet != BM_OK) {
        return transformRet;
    }
    switch (direction) {
        case HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_LD_TO_GD);
            ret = CopyG2GAsync(params.dest, params.src, params.dataSize, options.flags, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_LD_TO_GD, ret);
            break;
        }
        case HYBM_GLOBAL_DEVICE_TO_LOCAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_GD_TO_LD);
            ret = CopyG2GAsync(params.dest, params.src, params.dataSize, options.flags, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_GD_TO_LD, ret);
            break;
        }
        case HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_LH_TO_GD);
            ret = CopyLH2GD(params.dest, params.src, params.dataSize, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_LH_TO_GD, ret);
            break;
        }
        case HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_GD_TO_LH);
            ret = CopyGD2LH(params.dest, params.src, params.dataSize, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_GD_TO_LH, ret);
            break;
        }
        case HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_GD_TO_GD);
            ret = CopyG2GAsync(params.dest, params.src, params.dataSize, options.flags, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_GD_TO_GD, ret);
            break;
        }
        case HYBM_GLOBAL_DEVICE_TO_GLOBAL_HOST: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_GD_TO_GH);
            ret = CopyG2GAsync(params.dest, params.src, params.dataSize, options.flags, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_GD_TO_GH, ret);
            break;
        }
        case HYBM_GLOBAL_HOST_TO_GLOBAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_GH_TO_GD);
            ret = CopyG2GAsync(params.dest, params.src, params.dataSize, options.flags, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_GH_TO_GD, ret);
            break;
        }
        case HYBM_GLOBAL_HOST_TO_GLOBAL_HOST: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_GH_TO_GD);
            ret = CopyG2GAsync(params.dest, params.src, params.dataSize, options.flags, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_GH_TO_GD, ret);
            break;
        }
        case HYBM_LOCAL_HOST_TO_GLOBAL_HOST: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_LH_TO_GH);
            ret = CopyLH2GH(params.dest, params.src, params.dataSize, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_LH_TO_GH, ret);
            break;
        }
        case HYBM_GLOBAL_HOST_TO_LOCAL_HOST: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_GH_TO_LH);
            ret = CopyGH2LH(params.dest, params.src, params.dataSize, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_GH_TO_LH, ret);
            break;
        }
        case HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_LD_TO_GH_ASYNC);
            ret = CopyG2GAsync(params.dest, params.src, params.dataSize, options.flags, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_LD_TO_GH_ASYNC, ret);
            break;
        }
        case HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_GH_TO_LD_ASYNC);
            ret = CopyG2GAsync(params.dest, params.src, params.dataSize, options.flags, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_GH_TO_LD_ASYNC, ret);
            break;
        }
        default:
            BM_LOG_ERROR("data copy invalid direction: " << direction);
            ret = BM_INVALID_PARAM;
    }
    if (ret != 0) {
        BM_LOG_ERROR("Failed to copy data async ret: " << ret << " direction: " << direction);
        return ret;
    }
    return InnerWait(options, ret);
}

void HostDataOpSDMA::TransformVa(void *&src, void *&dst, hybm_data_copy_direction direction) noexcept
{
    const auto mask = HybmVaManager::dirMask[direction];
    constexpr auto globalMask = HybmVaManager::BIT_GLOBAL_HOST | HybmVaManager::BIT_GLOBAL_DEVICE;
    if (mask & globalMask) {
        auto out = TransformImportedGva(reinterpret_cast<uint64_t>(src));
        src = (out != 0) ? reinterpret_cast<void *>(out) : src;
    }
    if ((mask >> 4) & globalMask) {
        auto out = TransformImportedGva(reinterpret_cast<uint64_t>(dst));
        dst = (out != 0) ? reinterpret_cast<void *>(out) : dst;
    }
}

uint64_t HostDataOpSDMA::TransformImportedGva(uint64_t gva) noexcept
{
    if (importedGvaResolver_ != nullptr) {
        auto lva = importedGvaResolver_(gva);
        if (lva != 0) {
            return lva;
        }
    }
    return HybmVaManager::GetInstance().TransformVa(gva, HVM_GVA, HVM_DVA);
}

Result HostDataOpSDMA::Wait(int32_t waitId) noexcept
{
    if (sdmaHwts_) {
        return sdmaHwts_->Wait();
    }
    auto directRet = aivDirectSdma_.Wait();
    if (directRet != BM_OK)
        return directRet;
    auto hStream = HybmStreamManager::GetThreadHybmStream(HybmGetInitedLogicDeviceId());
    BM_ASSERT_LOG_AND_RETURN(hStream != nullptr, "hStream is nullptr", BM_ERROR);
    return hStream->Synchronize();
}

void HostDataOpSDMA::CleanUp() noexcept
{
    if (sdmaHwts_) {
        return;
    }
    aivDirectSdma_.Close();
    HybmStreamManager::DestroyAllThreadHybmStream();
    if (aicpuEngine_ != nullptr) {
        const auto ret = aicpuEngine_->RebuildChannels();
        if (ret != BM_OK) {
            BM_LOG_ERROR("AICPU SDMA channel rebuild failed, ret: " << ret);
        }
    }
}

Result HostDataOpSDMA::CopyLH2GH(void *destVA, const void *srcVA, uint64_t length, void *stream) noexcept
{
    void *copyDevice;
    auto ret = VendorApi::Api()->Malloc(&copyDevice, length, 0);
    if (ret != 0) {
        BM_LOG_ERROR("allocate temp copy memory on local device failed: " << ret);
        return BM_DL_FUNCTION_FAILED;
    }

    ret = VendorApi::Api()->Memcpy(copyDevice, length, srcVA, length, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != 0) {
        BM_LOG_ERROR("copy host data to temp copy memory on local device failed: " << ret);
        VendorApi::Api()->Free(copyDevice);
        return BM_DL_FUNCTION_FAILED;
    }

    auto result = CopyG2G(destVA, copyDevice, length, 0, nullptr);
    if (result != BM_OK) {
        VendorApi::Api()->Free(copyDevice);
        return result;
    }

    VendorApi::Api()->Free(copyDevice);
    return ret;
}

Result HostDataOpSDMA::CopyGH2LH(void *destVA, const void *srcVA, uint64_t length, void *stream) noexcept
{
    void *copyDevice;
    auto ret = VendorApi::Api()->Malloc(&copyDevice, length, 0);
    if (ret != 0) {
        BM_LOG_ERROR("allocate temp copy memory on local device failed: " << ret);
        return BM_DL_FUNCTION_FAILED;
    }

    auto result = CopyG2G(copyDevice, srcVA, length, 0, nullptr);
    if (result != BM_OK) {
        VendorApi::Api()->Free(copyDevice);
        return result;
    }

    ret = VendorApi::Api()->Memcpy(destVA, length, copyDevice, length, ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != 0) {
        BM_LOG_ERROR("copy host data to temp copy memory on local device failed: " << ret);
        VendorApi::Api()->Free(copyDevice);
        return BM_DL_FUNCTION_FAILED;
    }

    VendorApi::Api()->Free(copyDevice);
    return ret;
}

void HostDataOpSDMA::InitG2GStreamTask(StreamTask &task, void *destVA, const void *srcVA, size_t count) noexcept
{
    if (VendorApi::Api()->GetSocName() == AscendSocType::ASCEND_950) {
        return InitG2GStreamTaskV2(task, destVA, srcVA, count);
    }
    if (count > UINT32_MAX) {
        BM_LOG_ERROR("G2GStream count too large: " << count);
        return;
    }

    auto hStream = HybmStreamManager::GetThreadHybmStream(HybmGetInitedLogicDeviceId());
    BM_ASSERT_RET_VOID(hStream != nullptr, "hStream is nullptr");
    task.type = STREAM_TASK_TYPE_SDMA;
    rtStarsMemcpyAsyncSqe_t *const sqe = &(task.sqe.memcpyAsyncSqe);
    sqe->header.type = RT_STARS_SQE_TYPE_SDMA;
    sqe->header.ie = RT_STARS_SQE_INT_DIR_NO;
    sqe->header.pre_p = RT_STARS_SQE_INT_DIR_NO;
    sqe->header.wr_cqe = hStream->GetWqeFlag();
    sqe->header.rt_stream_id = hStream->GetId();
    sqe->header.task_id = 0;

    sqe->kernelCredit = RT_STARS_DEFAULT_KERNEL_CREDIT;
    sqe->ptrMode = 0;
    sqe->opcode = 0U;

    sqe->src_streamid = 0U; // get sid and ssid from sq, leave 0 here
    sqe->dst_streamid = 0U;
    sqe->src_sub_streamid = 0U;
    sqe->dstSubStreamId = 0U;
    sqe->ie2 = 0U;
    sqe->sssv = 1U;
    sqe->dssv = 1U;
    sqe->sns = 1U;
    sqe->dns = 1U;
    sqe->qos = 6U;
    sqe->sro = 0U;
    sqe->dro = 0U;
    sqe->partid = 0U;
    sqe->mpam = 0U;

    sqe->res3 = 0U;
    sqe->res4 = 0U;
    sqe->res5 = 0U;
    sqe->res6 = 0U;

    sqe->d2dOffsetFlag = 0U;
    sqe->srcOffsetLow = 0U;
    sqe->dstOffsetLow = 0U;
    sqe->srcOffsetHigh = 0U;
    sqe->dstOffsetHigh = 0U;

    sqe->length = count;
    sqe->src_addr_low =
        static_cast<uint32_t>(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcVA)) & 0x00000000FFFFFFFFU);
    sqe->src_addr_high = static_cast<uint32_t>(
        (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcVA)) & 0xFFFFFFFF00000000U) >> UINT32_BIT_NUM);
    sqe->dst_addr_low =
        static_cast<uint32_t>(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(destVA)) & 0x00000000FFFFFFFFU);
    sqe->dst_addr_high = static_cast<uint32_t>(
        (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(destVA)) & 0xFFFFFFFF00000000U) >> UINT32_BIT_NUM);
}

void HostDataOpSDMA::InitG2GStreamTaskV2(StreamTask &task, void *destVA, const void *srcVA, size_t count) noexcept
{
    auto hStream = HybmStreamManager::GetThreadHybmStream(HybmGetInitedLogicDeviceId());
    BM_ASSERT_RET_VOID(hStream != nullptr, "hStream is nullptr");
    task.type = STREAM_TASK_TYPE_DAVID_SDMA;
    RtDavidStarsMemcpySqeT *const sqe = &(task.sqe.davidMemcpySqe);
    sqe->header.type = RT_STARS_SQE_TYPE_SDMA;
    sqe->header.wrCqe = hStream->GetWqeFlag();
    sqe->header.rtStreamId = hStream->GetId();
    sqe->header.taskId = 0;

    sqe->kernelCredit = RT_STARS_DEFAULT_KERNEL_CREDIT_DAVID;
    sqe->opcode = 0U;

    sqe->srcStreamId = 0x1FU; // get sid and ssid from sq, leave 0 here
    sqe->u.strideMode0.dstStreamId = 0x1FU;
    sqe->srcSubStreamId = 1U;
    sqe->u.strideMode0.dstSubStreamId = 1U;
    sqe->vaValid = 0U;
    sqe->ie2 = 0U;
    sqe->sssv = 1U;
    sqe->dssv = 1U;
    sqe->sns = 1U;
    sqe->dns = 1U;
    sqe->sro = 0U;
    sqe->dro = 0U;
    sqe->mapamPartId = 0U;
    sqe->mpamns = 0U;
    sqe->stride = 0U;
    sqe->compEn = 0U;
    sqe->pmg = 0U;
    sqe->qos = 6U;
    sqe->res1 = 0U;
    sqe->res2 = 0U;
    sqe->res3 = 0U;
    sqe->res4 = 0U;

    sqe->d2dOffsetFlag = 0U;
    sqe->u.strideMode0.srcOffsetLow = 0U;
    sqe->u.strideMode0.dstOffsetLow = 0U;
    sqe->u.strideMode0.srcOffsetHigh = 0U;
    sqe->u.strideMode0.dstOffsetHigh = 0U;

    sqe->u.strideMode0.lengthMove = count;
    sqe->u.strideMode0.srcAddrLow =
        static_cast<uint32_t>(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcVA)) & 0x00000000FFFFFFFFU);
    sqe->u.strideMode0.srcAddrHigh = static_cast<uint32_t>(
        (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcVA)) & 0xFFFFFFFF00000000U) >> UINT32_BIT_NUM);
    sqe->u.strideMode0.dstAddrLow =
        static_cast<uint32_t>(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(destVA)) & 0x00000000FFFFFFFFU);
    sqe->u.strideMode0.dstAddrHigh = static_cast<uint32_t>(
        (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(destVA)) & 0xFFFFFFFF00000000U) >> UINT32_BIT_NUM);
}

Result HostDataOpSDMA::CopyG2G(void *destVA, const void *srcVA, size_t count, uint32_t flags, void *stream) noexcept
{
    if (flags & COPY_AIV_DIRECT_SDMA_FLAG) {
        void *source = const_cast<void *>(srcVA);
        const uint64_t bytes = count;
        hybm_batch_copy_params params{&source, &destVA, &bytes, 1};
        return aivDirectSdma_.Copy(params, stream, flags & ~ASYNC_COPY_FLAG);
    }
    if (UseExtendAiv(flags)) {
        void *st = (stream != nullptr) ? stream : HybmStreamManager::GetThreadAclStream();
        auto ret = DlHybmExtendApi::HybmCopyExtend(srcVA, destVA, count, HybmExtendConcurrent(), st);
        BM_ASSERT_LOG_AND_RETURN(ret == BM_OK, "ret = " << ret, ret);
        ret = VendorApi::Api()->SynchronizeStream(st);
        BM_VALIDATE_RETURN(ret == BM_OK, "AclrtSynchronizeStream failed:" << ret, BM_ERROR);
        return BM_OK;
    }
    const bool aicpuReady = aicpuEngine_ != nullptr && aicpuEngine_->IsAvailable();
    if (aicpuReady) {
        return aicpuEngine_->CopySync(destVA, srcVA, count);
    }

    BM_LOG_DEBUG("Host SDMA synchronous G2G selected, src: " << srcVA << ", dst: " << destVA
                                                             << ", dataBytes: " << count);

    StreamTask task{};
    InitG2GStreamTask(task, destVA, srcVA, count);
    auto hStream = HybmStreamManager::GetThreadHybmStream(HybmGetInitedLogicDeviceId());
    BM_ASSERT_LOG_AND_RETURN(hStream != nullptr, "hStream is nullptr", BM_ERROR);

    auto ret = hStream->SubmitTasks(task);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "ret = " << ret, BM_ERROR);

    ret = hStream->Synchronize();
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "ret = " << ret, BM_ERROR);
    return BM_OK;
}

Result HostDataOpSDMA::CopyG2GAsync(void *destVA, const void *srcVA, size_t count, uint32_t flags,
                                    void *stream) noexcept
{
    if (flags & COPY_AIV_DIRECT_SDMA_FLAG) {
        void *source = const_cast<void *>(srcVA);
        const uint64_t bytes = count;
        hybm_batch_copy_params params{&source, &destVA, &bytes, 1};
        return aivDirectSdma_.Copy(params, stream, flags | ASYNC_COPY_FLAG);
    }
    BM_LOG_DEBUG("Host SDMA async G2G selected, src: " << srcVA << ", dst: " << destVA << ", dataBytes: " << count
                                                       << ", stream: " << stream << ", flags: 0x" << std::hex << flags
                                                       << std::dec);
    if (stream != nullptr) {
        if (UseExtendAiv(flags)) {
            return DlHybmExtendApi::HybmCopyExtend(srcVA, destVA, count, HybmExtendConcurrent(), stream);
        }
        return VendorApi::Api()->MemcpyAsyncWithoutCheckKind(destVA, count, srcVA, count, RT_MEMCPY_DEVICE_TO_DEVICE,
                                                             stream);
    }
    StreamTask task{};
    InitG2GStreamTask(task, destVA, srcVA, count);
    auto hStream = HybmStreamManager::GetThreadHybmStream(HybmGetInitedLogicDeviceId());
    BM_ASSERT_LOG_AND_RETURN(hStream != nullptr, "hStream is nullptr", BM_ERROR);

    TP_TRACE_BEGIN(TP_HYBM_SDMA_SUBMIT_G2G_TASK);
    auto ret = hStream->SubmitTasks(task);
    TP_TRACE_END(TP_HYBM_SDMA_SUBMIT_G2G_TASK, ret);
    BM_ASSERT_LOG_AND_RETURN(ret == 0, "ret = " << ret, BM_ERROR);
    return BM_OK;
}

Result HostDataOpSDMA::InnerWait(const ExtOptions &options, int32_t waitId) noexcept
{
    auto asyncRet = BM_OK;
    if (options.flags & ASYNC_COPY_FLAG) {
        return asyncRet;
    }

    if (options.stream != nullptr) {
        TP_TRACE_BEGIN(TP_HYBM_ACL_SYNC_STREAM);
        asyncRet = VendorApi::Api()->SynchronizeStream(options.stream);
        TP_TRACE_END(TP_HYBM_ACL_SYNC_STREAM, asyncRet);
        BM_LOG_DEBUG("AclrtSynchronizeStream stream:" << options.stream << " ret:" << asyncRet);
    } else {
        TP_TRACE_BEGIN(TP_HYBM_SDMA_WAIT);
        asyncRet = Wait(waitId);
        TP_TRACE_END(TP_HYBM_SDMA_WAIT, asyncRet);
        BM_LOG_DEBUG("Wait id:" << waitId << " ret:" << asyncRet);
    }
    if (asyncRet != 0) {
        BM_LOG_ERROR("BatchCopyG2G wait copy stream:" << options.stream << " waitId:" << waitId
                                                      << " failed:" << asyncRet);
    }
    return asyncRet;
}

uint32_t HostDataOpSDMA::TryGetOneParamSpace(void **ptr) noexcept
{
    auto mask = reinterpret_cast<uint64_t *>(reinterpret_cast<uint64_t>(paramSpace_) + HYBM_PARAM_SPACE_META_OFFSET);
    uint32_t st = paramSpaceIdx_;
    for (uint32_t i = 0; i < HYBM_PARAM_SPACE_CAP; i++) {
        uint32_t k = (i + st) % HYBM_PARAM_SPACE_CAP;
        uint32_t idx = k * HYBM_PARAM_META_IDX_BASE;
        uint64_t tmp = HybmExtendConcurrent();
        if (mask[idx] == HybmExtendConcurrent() &&
            __atomic_compare_exchange_n(mask + idx, &tmp, 0U, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
            *ptr = reinterpret_cast<void *>(mask + idx);
            paramSpaceIdx_ = k + 1U;
            return k;
        }
    }
    *ptr = nullptr;
    return UINT32_MAX;
}

Result HostDataOpSDMA::BatchCopyExtend(hybm_batch_copy_params &params, void *stream, uint32_t flags) noexcept
{
    BM_VALIDATE_RETURN(paramSpace_ != nullptr, "not support batch extend copy.", BM_ERROR);
    void *st = (stream != nullptr) ? stream : HybmStreamManager::GetThreadAclStream();
    uint32_t taskNum = (params.batchSize + HYBM_SINGLE_PARAM_NUM - 1) / HYBM_SINGLE_PARAM_NUM;
    for (uint32_t idx = 0; idx < taskNum; idx++) {
        uint32_t nowBatchStart = idx * HYBM_SINGLE_PARAM_NUM;
        uint32_t nowBatchSize = std::min(nowBatchStart + HYBM_SINGLE_PARAM_NUM, params.batchSize) - nowBatchStart;
        void *maskPtr = nullptr;
        uint32_t spaceId = TryGetOneParamSpace(&maskPtr);
        if (spaceId >= HYBM_PARAM_SPACE_CAP) {
            auto ret = VendorApi::Api()->SynchronizeStream(st);
            BM_VALIDATE_RETURN(ret == BM_OK, "AclrtSynchronizeStream failed:" << ret, BM_ERROR);
            spaceId = TryGetOneParamSpace(&maskPtr);
        }
        BM_VALIDATE_RETURN(spaceId < HYBM_PARAM_SPACE_CAP, "alloc param space failed!", BM_ERROR);

        auto tmpParam =
            reinterpret_cast<uint64_t *>(reinterpret_cast<uint64_t>(paramSpace_) + spaceId * HYBM_SINGLE_PARAM_SIZE);
        for (uint32_t i = 0, j = 0; i < nowBatchSize; i++) {
            tmpParam[j++] = reinterpret_cast<uint64_t>(params.sources[nowBatchStart + i]);
            tmpParam[j++] = reinterpret_cast<uint64_t>(params.destinations[nowBatchStart + i]);
            tmpParam[j++] = params.dataSizes[nowBatchStart + i];
        }

        void *remoteAddr = reinterpret_cast<void *>(reinterpret_cast<uint64_t>(tmpParam) + paramOffset_);
        void *maskAddr = reinterpret_cast<void *>(reinterpret_cast<uint64_t>(maskPtr) + paramOffset_);
        const auto ret =
            VendorApi::Api()->GetSocName() == AscendSocType::ASCEND_950
                ? DlHybmExtendApi::HybmBatchCopyExtendBypassScalar(remoteAddr, nowBatchSize, maskAddr,
                                                                   HybmExtendConcurrent(), st)
                : DlHybmExtendApi::HybmBatchCopyExtend(remoteAddr, nowBatchSize, maskAddr, HybmExtendConcurrent(), st);
        if (ret != 0) {
            *reinterpret_cast<uint64_t *>(maskPtr) = HybmExtendConcurrent();
            BM_LOG_ERROR("HybmBatchCopyExtend failed, ret: " << ret << " nowBatchSize: " << nowBatchSize);
            return BM_ERROR;
        }
    }

    if (!(flags & ASYNC_COPY_FLAG)) {
        auto ret = VendorApi::Api()->SynchronizeStream(st);
        BM_VALIDATE_RETURN(ret == BM_OK, "AclrtSynchronizeStream failed:" << ret, BM_ERROR);
    }
    return BM_OK;
}

Result HostDataOpSDMA::BatchCopyG2G(hybm_batch_copy_params &params, const ExtOptions &options) noexcept
{
    if (options.flags & COPY_AIV_DIRECT_SDMA_FLAG) {
        return aivDirectSdma_.Copy(params, options.stream, options.flags);
    }
    if (UseExtendAiv(options.flags)) {
        return BatchCopyExtend(params, options.stream, options.flags);
    }

    if (options.stream == nullptr && (options.flags & ASYNC_COPY_FLAG) == 0U && aicpuEngine_ != nullptr &&
        aicpuEngine_->IsAvailable()) {
        return aicpuEngine_->BatchCopySync(params);
    }

    Result ret = 0;
    Result asyncRet = 0;
    uint64_t src = 0U;
    uint64_t dest = 0U;
    uint64_t len = 0U;

    auto asyncFunc = [&]() {
        asyncRet = CopyG2GAsync(reinterpret_cast<void *>(dest), reinterpret_cast<void *>(src), len, options.flags,
                                options.stream);
        if (asyncRet != 0) {
            BM_LOG_ERROR("BatchCopyG2G failed:" << asyncRet << " src:" << src << " dest:" << dest << " length:" << len);
            ret = asyncRet;
        }
        return;
    };

    for (auto i = 0U; i < params.batchSize; i++) {
        uint64_t srcAddr = reinterpret_cast<uint64_t>(params.sources[i]);
        uint64_t destAddr = reinterpret_cast<uint64_t>(params.destinations[i]);
        uint64_t count = params.dataSizes[i];

        if (len > 0 && src + len == srcAddr && dest + len == destAddr) {
            len += count;
            continue;
        }

        if (len > 0) {
            asyncFunc();
        }
        src = srcAddr;
        dest = destAddr;
        len = count;
    }
    asyncFunc();
    const auto waitRet = InnerWait(options, 0);
    // 提交失败时不能只依赖等待结果，否则调用方会把未下发的拷贝当作成功
    return ret != BM_OK ? ret : waitRet;
}

Result HostDataOpSDMA::BatchDataCopy(hybm_batch_copy_params &params, hybm_data_copy_direction direction,
                                     const ExtOptions &options) noexcept
{
    // HWTS 需要原始 GVA 判断所属 rank 和切片，必须在批量转换地址前提交。
    if (sdmaHwts_) {
        return sdmaHwts_->Submit(params, direction, options);
    }
    auto ret = 0;
    for (uint32_t i = 0; i < params.batchSize; i++) {
        auto transformRet = TryTransformVa(params.sources[i], params.destinations[i], direction);
        if (transformRet != BM_OK) {
            return transformRet;
        }
    }
    switch (direction) {
        case HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE: {
            ret =
                BatchCopyLH2GD(params.destinations, params.sources, params.dataSizes, params.batchSize, options.stream);
            break;
        }
        case HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST: {
            ret =
                BatchCopyGD2LH(params.destinations, params.sources, params.dataSizes, params.batchSize, options.stream);
            break;
        }
        case HYBM_LOCAL_DEVICE_TO_GLOBAL_HOST: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_BATCH_LD_TO_GH);
            ret = BatchCopyG2G(params, options);
            TP_TRACE_END(TP_HYBM_SDMA_BATCH_LD_TO_GH, ret);
            break;
        }
        case HYBM_GLOBAL_HOST_TO_LOCAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_BATCH_GH_TO_LD);
            ret = BatchCopyG2G(params, options);
            TP_TRACE_END(TP_HYBM_SDMA_BATCH_GH_TO_LD, ret);
            break;
        }
        case HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_BATCH_LD_TO_GD);
            ret = BatchCopyG2G(params, options);
            TP_TRACE_END(TP_HYBM_SDMA_BATCH_LD_TO_GD, ret);
            break;
        }
        case HYBM_GLOBAL_DEVICE_TO_LOCAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_BATCH_GD_TO_LD);
            ret = BatchCopyG2G(params, options);
            TP_TRACE_END(TP_HYBM_SDMA_BATCH_GD_TO_LD, ret);
            break;
        }
        case HYBM_LOCAL_HOST_TO_GLOBAL_HOST: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_BATCH_LH_TO_GH);
            ret =
                BatchCopyLH2GH(params.destinations, params.sources, params.dataSizes, params.batchSize, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_BATCH_LH_TO_GH, ret);
            break;
        }
        case HYBM_GLOBAL_HOST_TO_LOCAL_HOST: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_BATCH_GH_TO_LH);
            ret =
                BatchCopyGH2LH(params.destinations, params.sources, params.dataSizes, params.batchSize, options.stream);
            TP_TRACE_END(TP_HYBM_SDMA_BATCH_GH_TO_LH, ret);
            break;
        }
        default:
            TP_TRACE_BEGIN(TP_HYBM_SDMA_BATCH_G_TO_G);
            ret = BatchCopyG2G(params, options);
            TP_TRACE_END(TP_HYBM_SDMA_BATCH_G_TO_G, ret);
    }
    return ret;
}

Result HostDataOpSDMA::BatchCopyLH2GH(void **gvaAddrs, void **hostAddrs, const uint64_t *counts, uint32_t batchSize,
                                      void *stream) noexcept
{
    (void)stream;
    return BatchStagedCopy(gvaAddrs, hostAddrs, counts, batchSize, true, "LH2GH");
}

Result HostDataOpSDMA::BatchCopyGH2LH(void **hostAddrs, void **gvaAddrs, const uint64_t *counts, uint32_t batchSize,
                                      void *stream) noexcept
{
    (void)stream;
    return BatchStagedCopy(gvaAddrs, hostAddrs, counts, batchSize, false, "GH2LH");
}

Result HostDataOpSDMA::BatchCopyLH2GD(void **gvaAddrs, void **hostAddrs, const uint64_t *counts, uint32_t batchSize,
                                      void *stream) noexcept
{
    (void)stream;
    return BatchStagedCopy(gvaAddrs, hostAddrs, counts, batchSize, true, "LH2GD");
}

Result HostDataOpSDMA::BatchCopyGD2LH(void **hostAddrs, void **gvaAddrs, const uint64_t *counts, uint32_t batchSize,
                                      void *stream) noexcept
{
    (void)stream;
    return BatchStagedCopy(gvaAddrs, hostAddrs, counts, batchSize, false, "GD2LH");
}

Result HostDataOpSDMA::BatchStagedCopy(void *gvaAddrs[], void *hostAddrs[], const uint64_t counts[], uint32_t batchSize,
                                       bool hostToGlobal, const char *direction) noexcept
{
    if (batchSize == 0) {
        return BM_OK;
    }
    BM_VALIDATE_RETURN(gvaAddrs != nullptr && hostAddrs != nullptr && counts != nullptr,
                       "invalid batch " << direction << " input", BM_INVALID_PARAM);

    for (uint32_t beg = 0; beg < batchSize;) {
        const auto chunk = LocateStagingChunk(counts, batchSize, beg);
        auto ret = StagedCopyChunk(gvaAddrs, hostAddrs, counts, chunk, hostToGlobal);
        if (ret != BM_OK) {
            BM_LOG_ERROR("batch " << direction << " copy failed, ret: " << ret << " begin: " << chunk.begin
                                  << " end: " << chunk.end << " stagedBytes: " << chunk.bytes);
            return ret;
        }
        beg = chunk.end;
    }
    return BM_OK;
}

Result HostDataOpSDMA::StagedCopyChunk(void *gvaAddrs[], void *hostAddrs[], const uint64_t counts[],
                                       const SdmaStagingChunk &chunk, bool hostToGlobal) noexcept
{
    if (chunk.bytes == 0) {
        return BM_OK;
    }

    void *staging = nullptr;
    auto ret = VendorApi::Api()->Malloc(&staging, chunk.bytes, 0);
    if (ret != BM_OK || staging == nullptr) {
        BM_LOG_ERROR("sdma staging alloc failed, ret: " << ret << " bytes: " << chunk.bytes);
        return BM_MALLOC_FAILED;
    }

    StagingLayout layout;
    if (!BuildStagingLayout(layout, gvaAddrs, hostAddrs, counts, chunk, static_cast<uint8_t *>(staging))) {
        BM_LOG_ERROR("sdma staging descriptor allocation failed, begin: " << chunk.begin << " end: " << chunk.end);
        (void)VendorApi::Api()->Free(staging);
        return BM_MALLOC_FAILED;
    }

    const auto segCount = static_cast<uint32_t>(layout.sizes.size());
    if (hostToGlobal) {
        // 本端 host -> staging(HBM)，批量下发后由 SDMA 一次性搬运到全局地址
        ret = BatchMemcpyHostDevice(layout.stagingAddrs.data(), layout.hostAddrs.data(), layout.sizes.data(), segCount,
                                    true);
        if (ret == BM_OK) {
            hybm_batch_copy_params g2gParams{layout.stagingAddrs.data(), layout.gvaAddrs.data(), layout.sizes.data(),
                                             segCount};
            ExtOptions g2gOptions{};
            ret = BatchCopyG2G(g2gParams, g2gOptions);
        }
    } else {
        // 全局地址 -> staging(HBM)，再由批量 D2H 落回本端 host
        hybm_batch_copy_params g2gParams{layout.gvaAddrs.data(), layout.stagingAddrs.data(), layout.sizes.data(),
                                         segCount};
        ExtOptions g2gOptions{};
        ret = BatchCopyG2G(g2gParams, g2gOptions);
        if (ret == BM_OK) {
            ret = BatchMemcpyHostDevice(layout.hostAddrs.data(), layout.stagingAddrs.data(), layout.sizes.data(),
                                        segCount, false);
        }
    }
    if (ret != BM_OK) {
        // 等待接口可能提前返回错误，确保在飞的 SDMA 和 H2D/D2H 都结束后再释放 staging
        auto hStream = HybmStreamManager::GetThreadHybmStream(HybmGetInitedLogicDeviceId());
        if (hStream != nullptr) {
            (void)hStream->Synchronize();
        }
        auto aclStream = HybmStreamManager::GetThreadAclStream();
        if (aclStream != nullptr) {
            (void)VendorApi::Api()->SynchronizeStream(aclStream);
        }
    }
    (void)VendorApi::Api()->Free(staging);
    return ret;
}
} // namespace mf
} // namespace ock
