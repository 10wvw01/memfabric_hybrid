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

#include "host_data_op_hal_memcpy.h"

#include <algorithm>
#include <cstring>
#include <new>
#include "dl_hal_api.h"
#include "dl_rt_api.h"
#include "hybm_data_op.h"
#include "hybm_va_manager.h"

namespace ock {
namespace mf {
namespace {
constexpr size_t STAGING_LIMIT = 4UL * 1024UL * 1024UL;

struct AddressTypes {
    uint32_t src;
    uint32_t dst;
};

constexpr AddressTypes ADDRESS_TYPES[] = {
    {HVM_HVA, HVM_HVA}, {HVM_HVA, HVM_DVA}, {HVM_DVA, HVM_HVA}, {HVM_DVA, HVM_DVA}, // LH/LD 到 GH/GD
    {HVM_HVA, HVM_HVA}, {HVM_HVA, HVM_DVA}, {HVM_HVA, HVM_HVA}, {HVM_HVA, HVM_DVA}, // GH 到 GH/GD/LH/LD
    {HVM_DVA, HVM_HVA}, {HVM_DVA, HVM_DVA}, {HVM_DVA, HVM_HVA}, {HVM_DVA, HVM_DVA}, // GD 到 GH/GD/LH/LD
};
static_assert(sizeof(ADDRESS_TYPES) / sizeof(AddressTypes) == HYBM_DATA_COPY_DIRECTION_AUTO);

// HAL 和地址管理器使用 64 位地址。C++17 下只复制指针本身的位表示，不访问指向的设备内存。
template<typename T>
uint64_t AddressOf(T *ptr) noexcept
{
    static_assert(sizeof(ptr) == sizeof(uint64_t));
    uint64_t addr = 0;
    std::memcpy(&addr, &ptr, sizeof(addr));
    return addr;
}

void *ResolveAddress(uint64_t addr, uint32_t type, size_t size) noexcept
{
    const auto [info, found] = HybmVaManager::GetInstance().FindAllocByVa(addr);
    if (found) {
        // 全局地址必须有对应的本地映射，且整段数据都在映射内，主机才能安全访问。
        const auto offset = addr - info.base.va[HVM_GVA];
        if (info.base.va[type] == 0 || size > info.base.size - offset) {
            return nullptr;
        }
        addr = info.base.va[type] + offset;
    }
    void *ptr = nullptr;
    std::memcpy(&ptr, &addr, sizeof(ptr));
    return ptr;
}

} // namespace

bool HostDataOpHalMemcpy::NeedsHostStaging(uint64_t host, uint64_t deviceGva) noexcept
{
    if (host < HYBM_HBM_START_ADDR || host >= HYBM_HBM_END_ADDR) {
        return false;
    }
    const auto info = HybmVaManager::GetInstance().QueryAddr(deviceGva);
    return info.memType == HYBM_MEM_TYPE_DEVICE && info.importedRankId != INVALID_RANK_ID && info.crossCard;
}

HostDataOpHalMemcpy::~HostDataOpHalMemcpy()
{
    UnInitialize();
}

Result HostDataOpHalMemcpy::Initialize() noexcept
{
    std::lock_guard<std::mutex> guard(mutex_);
    if (!DlHalApi::HasAsyncMemcpy()) {
        BM_LOG_ERROR("310P 缺少 halMemCpyAsync 或 halMemCpyAsyncWaitFinish，rankId:" << rankId_);
        return BM_UNDER_API_UNLOAD;
    }
    inited_ = true;
    return BM_OK;
}

void HostDataOpHalMemcpy::UnInitialize() noexcept
{
    std::lock_guard<std::mutex> guard(mutex_);
    (void)FinishPending();
    staging_.reset();
    stagingSize_ = 0;
    inited_ = false;
}

Result HostDataOpHalMemcpy::FinishPending() noexcept
{
    if (!pending_) {
        return BM_OK;
    }
    // 驱动在等待时回收句柄，包括等待失败的情况。
    pending_ = false;
    const auto ret = DlHalApi::HalMemCpyAsyncWaitFinish(copyFd_);
    if (ret != BM_OK) {
        BM_LOG_ERROR("halMemCpyAsyncWaitFinish failed, rankId:" << rankId_ << " copyFd:" << copyFd_ << " ret:" << ret);
    }
    return ret;
}

Result HostDataOpHalMemcpy::Wait(int32_t) noexcept
{
    std::lock_guard<std::mutex> guard(mutex_);
    return FinishPending();
}

void HostDataOpHalMemcpy::CleanUp() noexcept
{
    (void)Wait(0);
}

void HostDataOpHalMemcpy::TransformVa(void *&src, void *&dst, hybm_data_copy_direction direction) noexcept
{
    if (static_cast<uint32_t>(direction) >= HYBM_DATA_COPY_DIRECTION_AUTO) {
        BM_LOG_ERROR("Invalid copy direction:" << direction << " rankId:" << rankId_);
        return;
    }
    src = ResolveAddress(AddressOf(src), ADDRESS_TYPES[direction].src, 1);
    dst = ResolveAddress(AddressOf(dst), ADDRESS_TYPES[direction].dst, 1);
}

Result HostDataOpHalMemcpy::CopyDevice(uint64_t dst, uint64_t src, size_t size, bool async) noexcept
{
    // 310P 的 halMemcpy 无法覆盖 H2D 和 D2H，统一使用 HAL 异步提交，同步调用在返回前等待完成。
    const auto ret = DlHalApi::HalMemCpyAsync(dst, src, size, copyFd_);
    if (ret != BM_OK) {
        BM_LOG_ERROR("halMemCpyAsync failed, rankId:" << rankId_ << " src:" << src << " dst:" << dst << " size:" << size
                                                      << " ret:" << ret);
        return ret;
    }
    pending_ = true;
    return async ? BM_OK : FinishPending();
}

Result HostDataOpHalMemcpy::CopyStaged(const hybm_copy_params &params, bool srcDevice, bool dstDevice,
                                       bool async) noexcept
{
    const size_t capacity = std::min<size_t>(params.dataSize, STAGING_LIMIT);
    if (stagingSize_ < capacity) {
        auto buffer = new (std::nothrow) uint8_t[capacity];
        if (buffer == nullptr) {
            BM_LOG_ERROR("Host staging allocation failed, rankId:" << rankId_ << " size:" << capacity);
            return BM_MALLOC_FAILED;
        }
        staging_.reset(buffer);
        stagingSize_ = capacity;
    }

    auto src = static_cast<const uint8_t *>(params.src);
    auto dst = static_cast<uint8_t *>(params.dest);
    for (size_t offset = 0; offset < params.dataSize;) {
        const auto size = std::min<size_t>(params.dataSize - offset, capacity);
        if (srcDevice) {
            auto ret = CopyDevice(AddressOf(staging_.get()), AddressOf(src + offset), size, false);
            if (ret != BM_OK) {
                return ret;
            }
        } else {
            std::memcpy(staging_.get(), src + offset, size);
        }
        if (dstDevice) {
            // 只有最后一块可延后等待，前面的块要在下一轮复用缓冲区。
            const bool defer = async && offset + size == params.dataSize;
            auto ret = CopyDevice(AddressOf(dst + offset), AddressOf(staging_.get()), size, defer);
            if (ret != BM_OK) {
                return ret;
            }
        } else {
            std::memcpy(dst + offset, staging_.get(), size);
        }
        offset += size;
    }
    return BM_OK;
}

Result HostDataOpHalMemcpy::CopyOne(hybm_copy_params params, hybm_data_copy_direction direction, bool async) noexcept
{
    auto ret = FinishPending();
    if (ret != BM_OK) {
        return ret;
    }
    const auto srcGva = AddressOf(params.src);
    const auto dstGva = AddressOf(params.dest);
    params.src = ResolveAddress(srcGva, ADDRESS_TYPES[direction].src, params.dataSize);
    params.dest = ResolveAddress(dstGva, ADDRESS_TYPES[direction].dst, params.dataSize);
    if (params.src == nullptr || params.dest == nullptr || params.dataSize == 0) {
        BM_LOG_ERROR("Invalid HAL copy, rankId:" << rankId_ << " src:" << srcGva << " dst:" << dstGva
                                                 << " size:" << params.dataSize << " direction:" << direction);
        return BM_INVALID_PARAM;
    }
    const bool srcDevice = ADDRESS_TYPES[direction].src == HVM_DVA;
    const bool dstDevice = ADDRESS_TYPES[direction].dst == HVM_DVA;
    if (!srcDevice && !dstDevice) {
        std::memmove(params.dest, params.src, params.dataSize);
        return BM_OK;
    }
    // 共享设备地址之间的拷贝拆为 D2H 和 H2D，避免直接提交共享地址的 D2D。
    const auto src = AddressOf(params.src);
    const auto dst = AddressOf(params.dest);
    if ((srcDevice && dstDevice) || (srcDevice && NeedsHostStaging(dst, srcGva)) ||
        (dstDevice && NeedsHostStaging(src, dstGva))) {
        return CopyStaged(params, srcDevice, dstDevice, async);
    }
    return CopyDevice(dst, src, params.dataSize, async);
}

Result HostDataOpHalMemcpy::PrepareCopy(hybm_data_copy_direction direction, const ExtOptions &options) const noexcept
{
    if (static_cast<uint32_t>(direction) >= HYBM_DATA_COPY_DIRECTION_AUTO) {
        BM_LOG_ERROR("Invalid HAL copy direction:" << direction << " rankId:" << rankId_);
        return BM_INVALID_PARAM;
    }
    const auto stream = options.stream;
    if (stream == nullptr) {
        return BM_OK;
    }
    // HAL 句柄不能加入外部流。先等流中已有任务结束，拷贝完成后再允许调用者提交后续任务。
    auto ret = DlRtApi::RtStreamSynchronize(static_cast<RtStreamHandle *>(stream));
    if (ret != BM_OK) {
        BM_LOG_ERROR("rtStreamSynchronize failed, rankId:" << rankId_ << " stream:" << stream << " ret:" << ret);
    }
    return ret;
}

Result HostDataOpHalMemcpy::DataCopy(hybm_copy_params &params, hybm_data_copy_direction direction,
                                     const ExtOptions &options) noexcept
{
    auto ret = PrepareCopy(direction, options);
    if (ret != BM_OK) {
        return ret;
    }
    std::lock_guard<std::mutex> guard(mutex_);
    BM_ASSERT_LOG_AND_RETURN(inited_, "HAL copy not initialized, rankId:" << rankId_, BM_NOT_INITIALIZED);
    return CopyOne(params, direction, options.stream == nullptr && (options.flags & ASYNC_COPY_FLAG) != 0);
}

Result HostDataOpHalMemcpy::DataCopyAsync(hybm_copy_params &params, hybm_data_copy_direction direction,
                                          const ExtOptions &options) noexcept
{
    // DataCopyAsync 的正返回值保留给等待 ID，驱动的原始错误码已在调用处记录。
    const auto ret = DataCopy(params, direction, options);
    return ret > 0 ? BM_DL_FUNCTION_FAILED : ret;
}

Result HostDataOpHalMemcpy::BatchDataCopy(hybm_batch_copy_params &params, hybm_data_copy_direction direction,
                                          const ExtOptions &options) noexcept
{
    if (params.sources == nullptr || params.destinations == nullptr || params.dataSizes == nullptr ||
        params.batchSize == 0) {
        BM_LOG_ERROR("Invalid HAL batch, rankId:" << rankId_ << " batchSize:" << params.batchSize);
        return BM_INVALID_PARAM;
    }
    auto ret = PrepareCopy(direction, options);
    if (ret != BM_OK) {
        return ret;
    }
    std::lock_guard<std::mutex> guard(mutex_);
    BM_ASSERT_LOG_AND_RETURN(inited_, "HAL copy not initialized, rankId:" << rankId_, BM_NOT_INITIALIZED);
    const bool async = options.stream == nullptr && (options.flags & ASYNC_COPY_FLAG) != 0;
    for (uint32_t i = 0; i < params.batchSize; ++i) {
        hybm_copy_params copy{params.sources[i], params.destinations[i], params.dataSizes[i]};
        ret = CopyOne(copy, direction, async);
        if (ret != BM_OK) {
            BM_LOG_ERROR("HAL batch copy failed, rankId:" << rankId_ << " index:" << i << " ret:" << ret);
            return ret;
        }
    }
    return BM_OK;
}
} // namespace mf
} // namespace ock
