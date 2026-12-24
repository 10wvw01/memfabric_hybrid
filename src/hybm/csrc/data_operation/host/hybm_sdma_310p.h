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
    struct HwtsBatch;
    struct HostBatch;
    Result SubmitCopy(HwtsBatch &batch) noexcept;
    Result FlushHwts(HwtsBatch &batch) noexcept;
    Result WaitMarker(uint64_t expected) noexcept;
    static bool NeedsHostStaging(uint64_t host, uint64_t deviceGva) noexcept;
    Result CopyOne(hybm_copy_params params, hybm_data_copy_direction direction, bool async,
                   HwtsBatch *batch, HostBatch &host) noexcept;
    Result CopyIndirect(const hybm_copy_params &params, hybm_data_copy_direction direction, bool async,
                        uint64_t srcGva, uint64_t dstGva, HostBatch &host) noexcept;
    Result CopyStaged(const hybm_copy_params &params, bool srcDevice, bool dstDevice, bool async) noexcept;
    Result CopyDevice(uint64_t dst, uint64_t src, size_t size, bool async) noexcept;
    Result FinishPending() noexcept;
    Result PrepareCopy(const ExtOptions &options) const noexcept;

    const uint32_t rankId_;
    std::mutex mutex_;
    bool inited_{false};
    bool pending_{false};
    uint64_t copyFd_{0};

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
