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

#ifndef MF_HYBM_SDMA_310P_H
#define MF_HYBM_SDMA_310P_H

#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include "hybm_data_operator.h"

namespace ock {
namespace mf {
// 310P 的 HAL 拷贝句柄不属于运行时流。每个实例按提交顺序等待，避免提前复用中转缓冲区。
class HwtsSdmaEngine final {
public:
    explicit HwtsSdmaEngine(uint32_t rankId) noexcept : rankId_(rankId) {}

    Result Initialize() noexcept;
    void UnInitialize() noexcept;
    static bool Supports(hybm_data_copy_direction direction) noexcept;
    Result Submit(hybm_copy_params &params, hybm_data_copy_direction direction, const ExtOptions &options) noexcept;
    Result Submit(hybm_batch_copy_params &params, hybm_data_copy_direction direction,
                  const ExtOptions &options) noexcept;
    Result Wait() noexcept;
    void TransformVa(void *&src, void *&dst, hybm_data_copy_direction direction) noexcept;

private:
    Result OpenQueue() noexcept;
    Result CloseQueue() noexcept;
    using Clock = std::chrono::steady_clock;
    using Route = std::pair<uint32_t, uint32_t>;
    struct RouteState {
        bool slow{false};
        Clock::time_point retry{};
    };
    struct HwtsBatch;
    struct HostBatch;
    static constexpr uint32_t MAX_QUEUED_GROUPS = 8;
    static constexpr uint32_t MARKER_VALUES = MAX_QUEUED_GROUPS + 1;
    static constexpr size_t MARKER_STRIDE = 64;
    Result SubmitCopy(HwtsBatch &batch) noexcept;
    Result FlushHwts(HwtsBatch &batch, bool async = false) noexcept;
    bool UseStaging(Route route) const noexcept;
    void RecordWait(Clock::duration elapsed) noexcept;
    Result WaitMarker(uint64_t expected) noexcept;
    Result CopyOne(hybm_copy_params params, hybm_data_copy_direction direction, bool async,
                   HwtsBatch *batch, HostBatch &host) noexcept;
    Result CopyStaged(const hybm_copy_params &params, bool async) noexcept;
    Result CopyDevice(uint64_t dst, uint64_t src, size_t size, bool async) noexcept;
    Result FinishHal() noexcept;
    Result FinishPending() noexcept;
    Result PrepareCopy(const ExtOptions &options) const noexcept;

    const uint32_t rankId_;
    std::mutex mutex_;
    bool inited_{false};
    enum class Pending { NONE, HAL, HWTS };
    Pending pending_{Pending::NONE};
    uint32_t queuedGroups_{0};
    uint64_t copyFd_{0};
    // 同一发起设备访问两个 rank 时，读和写的速率可能完全不同。
    std::map<Route, RouteState> routes_;
    Route pendingRoute_{};
    uint64_t pendingBytes_{0};

    // 仅本实例在 mutex_ 保护下向该流提交，禁止与外部 Runtime 任务交错。
    void *stream_{nullptr};
    void *markers_{nullptr};
    uint32_t deviceId_{0};
    int32_t streamId_{0};
    uint32_t sqId_{0};
    uint16_t taskId_{0};
    uint64_t expected_{0};
    bool failed_{false};
    std::unique_ptr<uint8_t[]> staging_;
    size_t stagingSize_{0};
};
} // namespace mf
} // namespace ock

#endif // MF_HYBM_SDMA_310P_H
