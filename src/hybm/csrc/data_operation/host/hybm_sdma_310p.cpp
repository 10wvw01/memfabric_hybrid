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

#include "hybm_sdma_310p.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <new>
#include <thread>
#include "dl_acl_api.h"
#include "dl_hal_api.h"
#include "dl_rt_api.h"
#include "hybm_data_op.h"
#include "hybm_gva.h"
#include "hybm_va_manager.h"
#include "hybm_stream_manager.h"

namespace ock {
namespace mf {
namespace {
constexpr size_t STAGING_LIMIT = 4UL * 1024UL * 1024UL;

constexpr size_t MARKER_STRIDE = 64;

// 310P DC Runtime 的 HWTS memcpy 命令，字段位置由设备 ABI 定义。
struct HwtsMemcpy {
    uint16_t stream;
    uint16_t task;
    uint16_t nextTask = UINT16_MAX;
    uint16_t type = 5; // TS_TASK_TYPE_MEMCPY
    uint16_t nextStream = UINT16_MAX;
    uint16_t state = 0;
    uint8_t profile = 0;
    uint8_t noReport = 1; // 完成由同队列的末条命令标记，避免向 Runtime 的 CQ 注入报告。
    uint8_t reserved[2]{};
    uint64_t src;
    uint64_t dst;
    uint64_t length;
    uint16_t copyType = 0;
    uint8_t direction = 2; // RT_MEMCPY_DIR_D2D_SDMA
    uint8_t convert = 0;
    uint8_t tail[20]{};
};
static_assert(sizeof(HwtsMemcpy) == 64 && offsetof(HwtsMemcpy, src) == 16 && offsetof(HwtsMemcpy, direction) == 42);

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

void *ResolveAddress(uint64_t addr, uint32_t type, size_t size, bool *sameCard = nullptr) noexcept
{
    const auto [info, found] = HybmVaManager::GetInstance().FindAllocByVa(addr);
    if (found) {
        // 全局地址必须有对应的本地映射，且整段数据都在映射内，主机才能安全访问。
        const auto offset = addr - info.base.va[HVM_GVA];
        if (info.base.va[type] == 0 || size > info.base.size - offset) {
            return nullptr;
        }
        if (sameCard != nullptr) {
            *sameCard = !info.crossCard && info.base.memType == HYBM_MEM_TYPE_DEVICE;
        }
        addr = info.base.va[type] + offset;
    }
    void *ptr = nullptr;
    std::memcpy(&ptr, &addr, sizeof(ptr));
    return ptr;
}

} // namespace

// 每组只在末尾等待一次。分组限制栈空间和单次等待的数据量。
struct Sdma310P::HwtsBatch {
    HwtsMemcpy commands[DlHalApi::HWTS_MAX_COMMANDS]{};
    uint32_t count{0};
    uint64_t bytes{0};
};

// 310P 不支持 aclrtMemcpyBatch，沿用上游的同流异步提交和批末等待。
struct Sdma310P::HostBatch {
    void *stream{nullptr};
    bool pending{false};

    Result Flush() noexcept
    {
        if (!pending) {
            return BM_OK;
        }
        pending = false;
        auto ret = DlAclApi::AclrtSynchronizeStream(stream);
        if (ret != BM_OK) {
            BM_LOG_ERROR("aclrtSynchronizeStream failed, stream:" << stream << " ret:" << ret);
        }
        return ret;
    }

    Result Copy(const hybm_copy_params &params, uint32_t kind) noexcept
    {
        const auto size = params.dataSize;
        if (stream != nullptr) {
            auto ret = DlAclApi::AclrtMemcpyAsync(params.dest, size, params.src, size, kind, stream);
            if (ret == BM_OK) {
                pending = true;
                return BM_OK;
            }
            // 当前项未提交。同步回退前先完成前序任务，保持批内顺序。
            ret = Flush();
            if (ret != BM_OK) {
                return ret;
            }
        }
        auto ret = DlAclApi::AclrtMemcpy(params.dest, size, params.src, size, kind);
        if (ret != BM_OK) {
            BM_LOG_ERROR("aclrtMemcpy failed, kind:" << kind << " size:" << size << " ret:" << ret);
        }
        return ret;
    }
};

bool Sdma310P::NeedsHostStaging(uint64_t host, uint64_t deviceGva) noexcept
{
    if (host < HYBM_HBM_START_ADDR || host >= HYBM_HBM_END_ADDR) {
        return false;
    }
    const auto info = HybmVaManager::GetInstance().QueryAddr(deviceGva);
    return info.memType == HYBM_MEM_TYPE_DEVICE && info.importedRankId != INVALID_RANK_ID && info.crossCard;
}

Result Sdma310P::Initialize() noexcept
{
    std::lock_guard<std::mutex> guard(mutex_);
    if (failed_) {
        BM_LOG_ERROR("HWTS queue not released, rankId:" << rankId_ << " sqId:" << sqId_);
        return BM_ERROR;
    }
    if (!DlHalApi::HasAsyncMemcpy()) {
        BM_LOG_ERROR("310P 缺少 halMemCpyAsync 或 halMemCpyAsyncWaitFinish，rankId:" << rankId_);
        return BM_UNDER_API_UNLOAD;
    }
    inited_ = true;
    return BM_OK;
}

void Sdma310P::UnInitialize() noexcept
{
    std::lock_guard<std::mutex> guard(mutex_);
    (void)FinishPending();
    failed_ = CloseQueue() != BM_OK;
    staging_.reset();
    stagingSize_ = 0;
    inited_ = false;
}

Result Sdma310P::CloseQueue() noexcept
{
    if (stream_ != nullptr) {
        auto ret = DlAclApi::AclrtDestroyStream(stream_);
        if (ret != BM_OK) {
            BM_LOG_ERROR("Destroy HWTS stream failed, deviceId:" << deviceId_ << " sqId:" << sqId_ << " ret:" << ret);
            return BM_ERROR;
        }
        stream_ = nullptr;
    }
    if (markers_ != nullptr) {
        auto ret = DlAclApi::AclrtFree(markers_);
        if (ret != BM_OK) {
            BM_LOG_ERROR("Free markers failed, deviceId:" << deviceId_ << " ret:" << ret);
            return BM_ERROR;
        }
        markers_ = nullptr;
    }
    return BM_OK;
}

Result Sdma310P::FinishPending() noexcept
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

Result Sdma310P::Wait() noexcept
{
    std::lock_guard<std::mutex> guard(mutex_);
    return FinishPending();
}

void Sdma310P::TransformVa(void *&src, void *&dst, hybm_data_copy_direction direction) noexcept
{
    if (static_cast<uint32_t>(direction) >= HYBM_DATA_COPY_DIRECTION_AUTO) {
        BM_LOG_ERROR("Invalid copy direction:" << direction << " rankId:" << rankId_);
        return;
    }
    src = ResolveAddress(AddressOf(src), ADDRESS_TYPES[direction].src, 1);
    dst = ResolveAddress(AddressOf(dst), ADDRESS_TYPES[direction].dst, 1);
}

Result Sdma310P::OpenQueue() noexcept
{
    deviceId_ = HybmGetInitedLogicDeviceId();
    auto ret = DlAclApi::AclrtCreateStream(&stream_);
    if (ret == BM_OK) {
        ret = DlAclApi::AclrtStreamGetId(stream_, &streamId_);
    }
    if (ret == BM_OK) {
        // RtStreamSynchronize 首次调用时加载 Runtime，随后才能查询 SQ。
        ret = DlRtApi::RtStreamSynchronize(static_cast<RtStreamHandle *>(stream_));
    }
    if (ret == BM_OK) {
        ret = DlRtApi::RtStreamGetSqid(stream_, &sqId_);
    }
    if (ret != BM_OK || stream_ == nullptr || streamId_ < 0 || streamId_ >= UINT16_MAX) {
        BM_LOG_ERROR("Create HWTS queue failed, deviceId:" << deviceId_ << " streamId:" << streamId_ << " ret:" << ret);
        return BM_ERROR;
    }
    // 两个固定源值和一个完成标记分别占一个缓存行，交替写入 1 和 0。
    uint64_t initial[3 * MARKER_STRIDE / sizeof(uint64_t)]{};
    initial[MARKER_STRIDE / sizeof(uint64_t)] = 1;
    ret = DlAclApi::AclrtMalloc(&markers_, sizeof(initial), ACL_MEM_MALLOC_NORMAL_ONLY);
    if (ret != BM_OK || markers_ == nullptr) {
        BM_LOG_ERROR("Allocate HWTS markers failed, deviceId:" << deviceId_ << " ret:" << ret);
        return BM_MALLOC_FAILED;
    }
    expected_ = 0;
    taskId_ = 0;
    return CopyDevice(AddressOf(markers_), AddressOf(initial), sizeof(initial), false);
}

Result Sdma310P::WaitMarker(uint64_t expected) noexcept
{
    uint64_t value = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    do {
        auto ret = CopyDevice(AddressOf(&value), AddressOf(markers_) + 2 * MARKER_STRIDE, sizeof(value), false);
        if (ret != BM_OK) {
            return ret;
        }
        if (value == expected) {
            return BM_OK;
        }
        std::this_thread::yield();
    } while (std::chrono::steady_clock::now() < deadline);
    BM_LOG_ERROR("HWTS timeout, deviceId:" << deviceId_ << " sqId:" << sqId_ << " expected:" << expected);
    return BM_TIMEOUT;
}

Result Sdma310P::FlushHwts(HwtsBatch &batch) noexcept
{
    if (batch.count == 0) {
        return BM_OK;
    }
    // 提交或等待失败时，不能重放拷贝，也不能复用可能尚在执行的标记。
    failed_ = true;
    auto ret = SubmitCopy(batch);
    if (ret == DlHalApi::HWTS_NO_SLOTS) {
        // 上一组已完成，队尾连续槽位不足时换流，整组仍未提交。
        BM_LOG_DEBUG("HWTS queue full, deviceId:" << deviceId_ << " sqId:" << sqId_);
        if (CloseQueue() != BM_OK) {
            return BM_ERROR;
        }
        ret = SubmitCopy(batch);
        if (ret == DlHalApi::HWTS_NO_SLOTS) {
            BM_LOG_ERROR("No HWTS slots on new queue, deviceId:" << deviceId_ << " sqId:" << sqId_);
            return BM_ERROR;
        }
    }
    if (ret == BM_OK) {
        ret = WaitMarker(expected_);
    }
    failed_ = ret != BM_OK;
    BM_LOG_DEBUG("310P HWTS deviceId:" << deviceId_ << " sqId:" << sqId_ << " count:" << batch.count
                                       << " bytes:" << batch.bytes << " ret:" << ret);
    batch.count = 0;
    batch.bytes = 0;
    return ret;
}

Result Sdma310P::SubmitCopy(HwtsBatch &batch) noexcept
{
    if (stream_ == nullptr && OpenQueue() != BM_OK) {
        return BM_ERROR;
    }
    expected_ ^= 1;
    for (uint32_t i = 0; i <= batch.count; ++i) {
        batch.commands[i].stream = static_cast<uint16_t>(streamId_);
        batch.commands[i].task = taskId_++;
    }
    auto &marker = batch.commands[batch.count];
    marker.src = AddressOf(markers_) + expected_ * MARKER_STRIDE;
    marker.dst = AddressOf(markers_) + 2 * MARKER_STRIDE;
    marker.length = sizeof(expected_);
    return DlHalApi::SubmitHwts(deviceId_, sqId_, batch.commands, (batch.count + 1) * sizeof(HwtsMemcpy));
}

Result Sdma310P::CopyDevice(uint64_t dst, uint64_t src, size_t size, bool async) noexcept
{
    // 完成标记、异步句柄和中转路径使用 HAL，避免依赖线程的 ACL 流。
    const auto ret = DlHalApi::HalMemCpyAsync(dst, src, size, copyFd_);
    if (ret != BM_OK) {
        BM_LOG_ERROR("halMemCpyAsync failed, rankId:" << rankId_ << " src:" << src << " dst:" << dst << " size:" << size
                                                      << " ret:" << ret);
        return ret;
    }
    pending_ = true;
    return async ? BM_OK : FinishPending();
}

Result Sdma310P::CopyStaged(const hybm_copy_params &params, bool srcDevice, bool dstDevice,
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

Result Sdma310P::CopyOne(hybm_copy_params params, hybm_data_copy_direction direction, bool async,
                         HwtsBatch *batch, HostBatch &host) noexcept
{
    auto ret = FinishPending();
    if (ret != BM_OK) {
        return ret;
    }
    if (failed_) {
        BM_LOG_ERROR("HWTS queue failed, deviceId:" << deviceId_ << " sqId:" << sqId_);
        return BM_ERROR;
    }
    // L2G/G2L 的本地设备指针可由调用者直接分配，仅全局端必须有同卡映射。
    bool srcSameCard = direction == HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE;
    bool dstSameCard = direction == HYBM_GLOBAL_DEVICE_TO_LOCAL_DEVICE;
    const auto srcGva = AddressOf(params.src);
    const auto dstGva = AddressOf(params.dest);
    params.src = ResolveAddress(srcGva, ADDRESS_TYPES[direction].src, params.dataSize, &srcSameCard);
    params.dest = ResolveAddress(dstGva, ADDRESS_TYPES[direction].dst, params.dataSize, &dstSameCard);
    const bool valid = params.src != nullptr && params.dest != nullptr && params.dataSize != 0;
    const bool direct = batch != nullptr && valid && srcSameCard && dstSameCard && params.dataSize <= UINT32_MAX;
    // 跨卡中转、无效项和分组边界前先完成前面的命令，保持原有的执行顺序和失败语义。
    if (batch != nullptr && (!direct || batch->count == DlHalApi::HWTS_MAX_COMMANDS - 1 ||
                             batch->bytes + params.dataSize > UINT32_MAX)) {
        ret = FlushHwts(*batch);
        if (ret != BM_OK) {
            return ret;
        }
    }
    if (!valid) {
        BM_LOG_ERROR("Invalid 310P SDMA copy, rankId:" << rankId_ << " src:" << srcGva << " dst:" << dstGva
                                                 << " size:" << params.dataSize << " direction:" << direction);
        return BM_INVALID_PARAM;
    }
    if (direct) {
        auto &cmd = batch->commands[batch->count++];
        cmd.src = AddressOf(params.src);
        cmd.dst = AddressOf(params.dest);
        cmd.length = params.dataSize;
        batch->bytes += params.dataSize;
        return BM_OK;
    }
    return CopyIndirect(params, direction, async, srcGva, dstGva, host);
}

Result Sdma310P::CopyIndirect(const hybm_copy_params &params, hybm_data_copy_direction direction, bool async,
                              uint64_t srcGva, uint64_t dstGva, HostBatch &host) noexcept
{
    const bool srcDevice = ADDRESS_TYPES[direction].src == HVM_DVA;
    const bool dstDevice = ADDRESS_TYPES[direction].dst == HVM_DVA;
    const auto src = AddressOf(params.src);
    const auto dst = AddressOf(params.dest);
    if (!srcDevice && !dstDevice) {
        if (std::max(src, dst) - std::min(src, dst) < params.dataSize) {
            std::memmove(params.dest, params.src, params.dataSize);
            return BM_OK;
        }
        return host.Copy(params, ACL_MEMCPY_HOST_TO_HOST);
    }
    if ((srcDevice && dstDevice) || (srcDevice && NeedsHostStaging(dst, srcGva)) ||
        (dstDevice && NeedsHostStaging(src, dstGva))) {
        auto ret = host.Flush();
        return ret == BM_OK ? CopyStaged(params, srcDevice, dstDevice, async) : ret;
    }
    if (async) {
        return CopyDevice(dst, src, params.dataSize, true);
    }
    return host.Copy(params, srcDevice ? ACL_MEMCPY_DEVICE_TO_HOST : ACL_MEMCPY_HOST_TO_DEVICE);
}

Result Sdma310P::PrepareCopy(hybm_data_copy_direction direction, const ExtOptions &options) const noexcept
{
    if (static_cast<uint32_t>(direction) >= HYBM_DATA_COPY_DIRECTION_AUTO) {
        BM_LOG_ERROR("Invalid 310P SDMA copy direction:" << direction << " rankId:" << rankId_);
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

Result Sdma310P::DataCopy(hybm_copy_params &params, hybm_data_copy_direction direction,
                          const ExtOptions &options) noexcept
{
    hybm_batch_copy_params batch{&params.src, &params.dest, &params.dataSize, 1};
    return BatchDataCopy(batch, direction, options);
}

Result Sdma310P::BatchDataCopy(hybm_batch_copy_params &params, hybm_data_copy_direction direction,
                               const ExtOptions &options) noexcept
{
    if (params.sources == nullptr || params.destinations == nullptr || params.dataSizes == nullptr ||
        params.batchSize == 0) {
        BM_LOG_ERROR("Invalid 310P SDMA batch, rankId:" << rankId_ << " batchSize:" << params.batchSize);
        return BM_INVALID_PARAM;
    }
    auto ret = PrepareCopy(direction, options);
    if (ret != BM_OK) {
        return ret;
    }
    std::lock_guard<std::mutex> guard(mutex_);
    BM_ASSERT_LOG_AND_RETURN(inited_, "310P SDMA not initialized, rankId:" << rankId_, BM_NOT_INITIALIZED);
    const bool async = options.stream == nullptr && (options.flags & ASYNC_COPY_FLAG) != 0;
    const auto &types = ADDRESS_TYPES[direction];
    const bool hwts = options.stream == nullptr && options.flags == 0 && types.src == HVM_DVA &&
                      types.dst == HVM_DVA && DlHalApi::HasHwtsQueue();
    HostBatch host;
    if (!async && types.src != types.dst && params.batchSize > 1) {
        host.stream = HybmStreamManager::GetThreadAclStream();
    }
    HwtsBatch batch;
    for (uint32_t i = 0; i < params.batchSize; ++i) {
        hybm_copy_params copy{params.sources[i], params.destinations[i], params.dataSizes[i]};
        ret = CopyOne(copy, direction, async, hwts ? &batch : nullptr, host);
        if (ret != BM_OK) {
            BM_LOG_ERROR("310P SDMA batch copy failed, rankId:" << rankId_ << " index:" << i << " ret:" << ret);
            auto waitRet = host.Flush();
            return waitRet == BM_OK ? ret : waitRet;
        }
    }
    return hwts ? FlushHwts(batch) : host.Flush();
}
} // namespace mf
} // namespace ock
