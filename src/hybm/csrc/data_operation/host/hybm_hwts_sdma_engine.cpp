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

#include "hybm_hwts_sdma_engine.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <new>
#include <thread>
#include "dl_acl_api.h"
#include "hybm_ptracer.h"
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

// 310P DC Runtime 的 HWTS memcpy 命令，字段位置由设备 ABI 定义。
// 命令数组与 SQ 按 16 字节对齐，避免部分 memcpy 实现按源地址调整写入位置后触发非对齐访问。
struct alignas(16) HwtsMemcpy {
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
static_assert(alignof(HwtsMemcpy) >= 16);
static_assert(sizeof(HwtsMemcpy) == 64 && offsetof(HwtsMemcpy, src) == 16 && offsetof(HwtsMemcpy, direction) == 42);

// HAL 和地址管理器使用 64 位地址。C++17 下只复制指针本身的位表示，不访问指向的设备内存。
template<typename T>
uint64_t AddressOf(T *ptr) noexcept
{
    static_assert(sizeof(ptr) == sizeof(uint64_t));
    uint64_t addr = 0;
    std::memcpy(&addr, &ptr, sizeof(addr));
    return addr;
}

struct DeviceEndpoint {
    bool mapped;
    uint32_t rank;
    bool crossCard{false};
    uint64_t slice{0};
};

void *ResolveAddress(uint64_t addr, uint32_t type, size_t size, DeviceEndpoint &device) noexcept
{
    const auto [info, found] = HybmVaManager::GetInstance().FindAllocByVa(addr);
    if (found) {
        // 全局地址必须有对应的本地映射，且整段数据都在映射内，主机才能安全访问。
        const auto offset = addr - info.base.va[HVM_GVA];
        if (info.base.va[type] == 0 || size > info.base.size - offset) {
            return nullptr;
        }
        device.mapped = info.base.memType == HYBM_MEM_TYPE_DEVICE;
        device.rank = info.RankId();
        device.crossCard = info.crossCard;
        device.slice = info.base.va[HVM_GVA];
        addr = info.base.va[type] + offset;
    }
    void *ptr = nullptr;
    std::memcpy(&ptr, &addr, sizeof(ptr));
    return ptr;
}

} // namespace

// 每组保留一个完成标记槽位。
struct HwtsSdmaEngine::HwtsBatch {
    HwtsMemcpy commands[hwtsMaxCommands]{};
    uint32_t count{0};
    uint64_t bytes{0};
    Route route{};
    bool pipeline{false};
    uint64_t srcSlice{0};
    uint64_t dstSlice{0};

    bool CanMerge(const hybm_copy_params &params, const DeviceEndpoint &src, const DeviceEndpoint &dst) const noexcept
    {
        // 仅合并不同 rank 的两个已映射切片内的连续区间，避免跨切片或破坏同一地址上的读写依赖。
        if (count == 0 || src.rank == dst.rank || route != Route{src.rank, dst.rank} || src.slice == 0 ||
            dst.slice == 0 || srcSlice != src.slice || dstSlice != dst.slice) {
            return false;
        }
        const auto &last = commands[count - 1];
        return AddressOf(params.src) - last.src == last.length && AddressOf(params.dest) - last.dst == last.length;
    }

    void Append(const hybm_copy_params &params, const DeviceEndpoint &src, const DeviceEndpoint &dst,
                bool canPipeline) noexcept
    {
        const Route next{src.rank, dst.rank};
        pipeline = canPipeline && (count == 0 || (pipeline && route == next));
        bytes += params.dataSize;
        if (CanMerge(params, src, dst)) {
            commands[count - 1].length += params.dataSize;
            return;
        }
        srcSlice = src.slice;
        dstSlice = dst.slice;
        route = next;
        auto &cmd = commands[count++];
        cmd.src = AddressOf(params.src);
        cmd.dst = AddressOf(params.dest);
        cmd.length = params.dataSize;
    }
};

// 310P 不支持 aclrtMemcpyBatch，沿用上游的同流异步提交和批末等待。
struct HwtsSdmaEngine::HostBatch {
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

    Result Copy(const hybm_copy_params &params, bool fromDevice) noexcept
    {
        const auto size = params.dataSize;
        const auto kind = fromDevice ? ACL_MEMCPY_DEVICE_TO_HOST : ACL_MEMCPY_HOST_TO_DEVICE;
        const auto host = AddressOf(fromDevice ? params.dest : params.src);
        // 310P 的 pinned 地址位于 SVM 区间。跨卡使用发起端流可能返回成功但数据错误。
        if (stream != nullptr && (host < HYBM_HBM_START_ADDR || host >= HYBM_HBM_END_ADDR)) {
            auto ret = DlAclApi::AclrtMemcpyAsync(params.dest, size, params.src, size, kind, stream);
            if (ret == BM_OK) {
                pending = true;
                return BM_OK;
            }
        }
        // 混合批次中的同步项必须等前序流任务完成。
        auto ret = Flush();
        if (ret != BM_OK) {
            return ret;
        }
        ret = DlAclApi::AclrtMemcpy(params.dest, size, params.src, size, kind);
        if (ret != BM_OK) {
            BM_LOG_ERROR("aclrtMemcpy failed, kind:" << kind << " size:" << size << " ret:" << ret);
        }
        return ret;
    }
};

// 310P 的全局 Host 池由 HOST_SHM 管理，SDMA 只接受以设备池为全局端的拷贝。
bool HwtsSdmaEngine::Supports(hybm_data_copy_direction direction) noexcept
{
    return direction == HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE || direction == HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST ||
           direction == HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE || direction == HYBM_GLOBAL_DEVICE_TO_LOCAL_DEVICE ||
           direction == HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE;
}

Result HwtsSdmaEngine::Initialize() noexcept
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

void HwtsSdmaEngine::UnInitialize() noexcept
{
    std::lock_guard<std::mutex> guard(mutex_);
    if (FinishPending() != BM_OK && pending_ == Pending::HWTS) {
        // 设备仍可能写入完成标记，保留队列供后续等待和清理。
        return;
    }
    failed_ = CloseQueue() != BM_OK;
    staging_.reset();
    stagingSize_ = 0;
    inited_ = false;
}

Result HwtsSdmaEngine::CloseQueue() noexcept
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

Result HwtsSdmaEngine::FinishPending() noexcept
{
    if (pending_ == Pending::HWTS) {
        const auto ret = WaitMarker(expected_);
        if (ret != BM_OK) {
            failed_ = true;
            return ret;
        }
        pending_ = Pending::NONE;
        queuedGroups_ = 0;
    }
    if (pending_ == Pending::HAL) {
        // HAL 在等待时回收句柄，即使等待失败也不能再次使用。
        pending_ = Pending::NONE;
        return FinishHal();
    }
    return BM_OK;
}

Result HwtsSdmaEngine::FinishHal() noexcept
{
    const auto ret = DlHalApi::HalMemCpyAsyncWaitFinish(copyFd_);
    if (ret != BM_OK) {
        BM_LOG_ERROR("halMemCpyAsyncWaitFinish failed, rankId:" << rankId_ << " copyFd:" << copyFd_ << " ret:" << ret);
    }
    return ret;
}

Result HwtsSdmaEngine::Wait() noexcept
{
    std::lock_guard<std::mutex> guard(mutex_);
    return FinishPending();
}

Result HwtsSdmaEngine::OpenQueue() noexcept
{
    deviceId_ = HybmGetInitedLogicDeviceId();
    auto ret = DlAclApi::AclrtCreateStream(&stream_);
    if (ret == BM_OK) {
        ret = DlAclApi::AclrtStreamGetId(stream_, &streamId_);
    }
    if (ret == BM_OK) {
        ret = DlAclApi::AclrtSynchronizeStream(stream_);
    }
    if (ret == BM_OK) {
        // BM 和 TRANS 可以独立于设备侧 SHMEM 初始化，查询 SQ 前确保 Runtime 已加载。
        ret = DlRtApi::LoadLibrary();
    }
    if (ret == BM_OK) {
        ret = DlRtApi::RtStreamGetSqid(stream_, &sqId_);
    }
    if (ret != BM_OK || stream_ == nullptr || streamId_ < 0 || streamId_ >= UINT16_MAX) {
        BM_LOG_ERROR("Create HWTS queue failed, deviceId:" << deviceId_ << " streamId:" << streamId_ << " ret:" << ret);
        return BM_ERROR;
    }
    // 完成值比允许排队的组数多一个，保证未完成的末组不会与上一次读到的值相同。
    uint64_t initial[(MARKER_VALUES + 1) * MARKER_STRIDE / sizeof(uint64_t)]{};
    for (uint32_t i = 0; i < MARKER_VALUES; ++i) {
        initial[i * MARKER_STRIDE / sizeof(uint64_t)] = i;
    }
    ret = DlAclApi::AclrtMalloc(&markers_, sizeof(initial), ACL_MEM_MALLOC_NORMAL_ONLY);
    if (ret != BM_OK || markers_ == nullptr) {
        BM_LOG_ERROR("Allocate HWTS markers failed, deviceId:" << deviceId_ << " ret:" << ret);
        return BM_MALLOC_FAILED;
    }
    expected_ = 0;
    taskId_ = 0;
    return CopyDevice(AddressOf(markers_), AddressOf(initial), sizeof(initial), false);
}

Result HwtsSdmaEngine::WaitMarker(uint64_t expected) noexcept
{
    uint64_t value = 0;
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::seconds(5);
    do {
        const auto marker = AddressOf(markers_) + MARKER_VALUES * MARKER_STRIDE;
        auto ret = CopyDevice(AddressOf(&value), marker, sizeof(value), false);
        if (ret != BM_OK) {
            return ret;
        }
        if (value == expected) {
            return BM_OK;
        }
        // 首次失败后队列已停用，清理时只复查一次，避免持有实体工厂锁反复轮询。
        if (failed_) {
            BM_LOG_ERROR("HWTS still pending, deviceId:" << deviceId_ << " sqId:" << sqId_ << " expected:" << expected);
            return BM_TIMEOUT;
        }
        std::this_thread::yield();
    } while (Clock::now() < deadline);
    BM_LOG_ERROR("HWTS timeout, deviceId:" << deviceId_ << " sqId:" << sqId_ << " expected:" << expected);
    return BM_TIMEOUT;
}

Result HwtsSdmaEngine::FlushHwts(HwtsBatch &batch, bool async) noexcept
{
    const bool pipeline = batch.count != 0 && batch.pipeline;
    if (queuedGroups_ != 0 && (!pipeline || queuedGroups_ >= MAX_QUEUED_GROUPS || pendingRoute_ != batch.route)) {
        auto ret = FinishPending();
        if (ret != BM_OK) {
            return ret;
        }
    }
    if (batch.count == 0) {
        return BM_OK;
    }
    // 只有保留槽位失败时可以换流重试，提交后的错误不能重放。
    auto ret = SubmitCopy(batch);
    if (ret == DlHalApi::HWTS_NO_SLOTS) {
        // 本组尚未提交。换流前必须等旧队列上的所有任务完成。
        BM_LOG_DEBUG("HWTS queue full, deviceId:" << deviceId_ << " sqId:" << sqId_);
        if (FinishPending() != BM_OK || CloseQueue() != BM_OK) {
            failed_ = true;
            return BM_ERROR;
        }
        ret = SubmitCopy(batch);
        if (ret == DlHalApi::HWTS_NO_SLOTS) {
            failed_ = true;
            BM_LOG_ERROR("No HWTS slots on new queue, deviceId:" << deviceId_ << " sqId:" << sqId_);
            return BM_ERROR;
        }
    }
    if (ret == BM_OK) {
        // 同一队列按序执行，等待最后一个标记即可覆盖此前提交的各组。
        if (pipeline) {
            ++queuedGroups_;
        }
        pendingRoute_ = batch.route;
        pending_ = Pending::HWTS;
        ret = async ? BM_OK : FinishPending();
    } else {
        (void)FinishPending();
    }
    failed_ = ret != BM_OK;
    BM_LOG_DEBUG("310P HWTS deviceId:" << deviceId_ << " sqId:" << sqId_ << " count:" << batch.count
                                       << " bytes:" << batch.bytes << " ret:" << ret);
    batch.count = 0;
    batch.bytes = 0;
    return ret;
}

Result HwtsSdmaEngine::SubmitCopy(HwtsBatch &batch) noexcept
{
    if (stream_ == nullptr && OpenQueue() != BM_OK) {
        return BM_ERROR;
    }
    const auto next = (expected_ + 1) % MARKER_VALUES;
    for (uint32_t i = 0; i <= batch.count; ++i) {
        batch.commands[i].stream = static_cast<uint16_t>(streamId_);
        batch.commands[i].task = taskId_++;
    }
    auto &marker = batch.commands[batch.count];
    marker.src = AddressOf(markers_) + next * MARKER_STRIDE;
    marker.dst = AddressOf(markers_) + MARKER_VALUES * MARKER_STRIDE;
    marker.length = sizeof(expected_);
    halSqMemGetInput in{};
    in.type = DRV_NORMAL_TYPE;
    in.sqId = sqId_;
    in.cmdCount = batch.count + 1;
    halSqMemGetOutput out{};
    auto ret = DlHalApi::HalSqMemGet(deviceId_, in, out);
    if (ret != BM_OK) {
        return ret;
    }
    std::memcpy(const_cast<void *>(out.cmdPtr), batch.commands, in.cmdCount * sizeof(HwtsMemcpy));
    halSqMsgInfo send{};
    send.type = in.type;
    send.sqId = sqId_;
    send.cmdCount = in.cmdCount;
    ret = DlHalApi::HalSqMsgSend(deviceId_, send);
    if (ret == BM_OK) {
        expected_ = next;
    }
    return ret;
}

Result HwtsSdmaEngine::CopyDevice(uint64_t dst, uint64_t src, size_t size, bool async) noexcept
{
    // 完成标记、异步句柄和中转路径使用 HAL，避免依赖线程的 ACL 流。
    const auto ret = DlHalApi::HalMemCpyAsync(dst, src, size, copyFd_);
    if (ret != BM_OK) {
        BM_LOG_ERROR("halMemCpyAsync failed, rankId:" << rankId_ << " src:" << src << " dst:" << dst << " size:" << size
                                                      << " ret:" << ret);
        return ret;
    }
    // 同步读取完成标记时，HAL 句柄只用于这一次读取，不能覆盖在途的 HWTS 状态。
    if (!async) {
        return FinishHal();
    }
    pending_ = Pending::HAL;
    return BM_OK;
}

Result HwtsSdmaEngine::CopyStaged(const hybm_copy_params &params, bool async) noexcept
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
        auto ret = CopyDevice(AddressOf(staging_.get()), AddressOf(src + offset), size, false);
        if (ret != BM_OK) {
            return ret;
        }
        // 只有最后一块可延后等待，前面的块要在下一轮复用缓冲区。
        const bool defer = async && offset + size == params.dataSize;
        ret = CopyDevice(AddressOf(dst + offset), AddressOf(staging_.get()), size, defer);
        if (ret != BM_OK) {
            return ret;
        }
        offset += size;
    }
    return BM_OK;
}

Result HwtsSdmaEngine::CopyOne(hybm_copy_params params, hybm_data_copy_direction direction, bool async,
                               HwtsBatch *batch, HostBatch &host) noexcept
{
    if (failed_) {
        BM_LOG_ERROR("HWTS queue failed, deviceId:" << deviceId_ << " sqId:" << sqId_);
        return BM_ERROR;
    }
    const bool g2g = batch != nullptr && direction == HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE;
    // 同步和外部流只在本次批内排队，不能把前一次调用的等待延后到本批末尾。
    const bool canQueue = g2g && (async || batch->count != 0);
    auto ret = canQueue && queuedGroups_ != 0 ? BM_OK : FinishPending();
    if (ret != BM_OK) {
        return ret;
    }
    // L2G/G2L 的本地设备指针可由调用者直接分配，全局端须有完整的设备映射。
    DeviceEndpoint src{direction == HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE, rankId_};
    DeviceEndpoint dst{direction == HYBM_GLOBAL_DEVICE_TO_LOCAL_DEVICE, rankId_};
    const auto srcGva = AddressOf(params.src);
    const auto dstGva = AddressOf(params.dest);
    const auto srcType = direction == HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE ? HVM_HVA : HVM_DVA;
    params.src = ResolveAddress(srcGva, srcType, params.dataSize, src);
    const auto destType = direction == HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST ? HVM_HVA : HVM_DVA;
    params.dest = ResolveAddress(dstGva, destType, params.dataSize, dst);
    const bool valid = params.src != nullptr && params.dest != nullptr && params.dataSize != 0;
    const bool direct = batch != nullptr && valid && src.mapped && dst.mapped && params.dataSize <= UINT32_MAX;
    // 分组边界可连续提交。中转或返回参数错误前必须等已提交的命令完成。
    if (batch != nullptr &&
        (!direct || batch->count == hwtsMaxCommands - 1 || batch->bytes + params.dataSize > UINT32_MAX)) {
        ret = FlushHwts(*batch, direct && batch->pipeline);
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
        batch->Append(params, src, dst, g2g && !src.crossCard && !dst.crossCard && src.rank != dst.rank);
        return BM_OK;
    }
    if (srcType == HVM_DVA && destType == HVM_DVA) {
        return CopyStaged(params, async);
    }
    if (async) {
        return CopyDevice(AddressOf(params.dest), AddressOf(params.src), params.dataSize, true);
    }
    return host.Copy(params, srcType == HVM_DVA);
}

Result HwtsSdmaEngine::PrepareCopy(const ExtOptions &options) const noexcept
{
    const auto stream = options.stream;
    if (stream == nullptr) {
        return BM_OK;
    }
    // HAL 句柄不能加入外部流。先等流中已有任务结束，拷贝完成后再允许调用者提交后续任务。
    auto ret = DlAclApi::AclrtSynchronizeStream(stream);
    if (ret != BM_OK) {
        BM_LOG_ERROR("aclrtSynchronizeStream failed, rankId:" << rankId_ << " stream:" << stream << " ret:" << ret);
    }
    return ret;
}

Result HwtsSdmaEngine::Submit(hybm_copy_params &params, hybm_data_copy_direction direction,
                              const ExtOptions &options) noexcept
{
    hybm_batch_copy_params batch{&params.src, &params.dest, &params.dataSize, 1};
    switch (direction) {
        case HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_LD_TO_GD);
            auto ret = SubmitBatch(batch, direction, options);
            TP_TRACE_END(TP_HYBM_SDMA_LD_TO_GD, ret);
            return ret;
        }
        case HYBM_GLOBAL_DEVICE_TO_LOCAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_GD_TO_LD);
            auto ret = SubmitBatch(batch, direction, options);
            TP_TRACE_END(TP_HYBM_SDMA_GD_TO_LD, ret);
            return ret;
        }
        case HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_GD_TO_GD);
            auto ret = SubmitBatch(batch, direction, options);
            TP_TRACE_END(TP_HYBM_SDMA_GD_TO_GD, ret);
            return ret;
        }
        case HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_LH_TO_GD);
            auto ret = SubmitBatch(batch, direction, options);
            TP_TRACE_END(TP_HYBM_SDMA_LH_TO_GD, ret);
            return ret;
        }
        case HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_GD_TO_LH);
            auto ret = SubmitBatch(batch, direction, options);
            TP_TRACE_END(TP_HYBM_SDMA_GD_TO_LH, ret);
            return ret;
        }
        default:
            return SubmitBatch(batch, direction, options);
    }
}

Result HwtsSdmaEngine::Submit(hybm_batch_copy_params &params, hybm_data_copy_direction direction,
                              const ExtOptions &options) noexcept
{
    switch (direction) {
        case HYBM_LOCAL_DEVICE_TO_GLOBAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_BATCH_LD_TO_GD);
            auto ret = SubmitBatch(params, direction, options);
            TP_TRACE_END(TP_HYBM_SDMA_BATCH_LD_TO_GD, ret);
            return ret;
        }
        case HYBM_GLOBAL_DEVICE_TO_LOCAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_BATCH_GD_TO_LD);
            auto ret = SubmitBatch(params, direction, options);
            TP_TRACE_END(TP_HYBM_SDMA_BATCH_GD_TO_LD, ret);
            return ret;
        }
        case HYBM_GLOBAL_DEVICE_TO_GLOBAL_DEVICE: {
            TP_TRACE_BEGIN(TP_HYBM_SDMA_BATCH_G_TO_G);
            auto ret = SubmitBatch(params, direction, options);
            TP_TRACE_END(TP_HYBM_SDMA_BATCH_G_TO_G, ret);
            return ret;
        }
        default:
            return SubmitBatch(params, direction, options);
    }
}

Result HwtsSdmaEngine::SubmitBatch(hybm_batch_copy_params &params, hybm_data_copy_direction direction,
                                   const ExtOptions &options) noexcept
{
    if (!Supports(direction)) {
        BM_LOG_ERROR("Invalid HWTS copy direction:" << direction << " rankId:" << rankId_);
        return BM_INVALID_PARAM;
    }
    if (params.sources == nullptr || params.destinations == nullptr || params.dataSizes == nullptr ||
        params.batchSize == 0) {
        BM_LOG_ERROR("Invalid 310P SDMA batch, rankId:" << rankId_ << " batchSize:" << params.batchSize);
        return BM_INVALID_PARAM;
    }
    auto ret = PrepareCopy(options);
    if (ret != BM_OK) {
        return ret;
    }
    std::lock_guard<std::mutex> guard(mutex_);
    BM_ASSERT_LOG_AND_RETURN(inited_, "310P SDMA not initialized, rankId:" << rankId_, BM_NOT_INITIALIZED);
    const bool async = options.stream == nullptr && (options.flags & ASYNC_COPY_FLAG) != 0;
    const bool hostCopy =
        direction == HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE || direction == HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST;
    // 外部流的前序任务已在 PrepareCopy 中完成，本次 HWTS 也必须在返回前完成。
    const bool hwts = !hostCopy && (options.flags & ~ASYNC_COPY_FLAG) == 0 && DlHalApi::HasHwtsQueue();
    HostBatch host;
    if (!async && hostCopy && params.batchSize > 1) {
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
    return hwts ? FlushHwts(batch, async) : host.Flush();
}
} // namespace mf
} // namespace ock
