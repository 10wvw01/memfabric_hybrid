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

#ifndef MF_HOST_DATA_OP_HAL_MEMCPY_H
#define MF_HOST_DATA_OP_HAL_MEMCPY_H

#include <memory>
#include <mutex>
#include "hybm_data_operator.h"

namespace ock {
namespace mf {
// 310P 的 HAL 拷贝句柄不属于运行时流。每个实例按提交顺序等待，避免提前复用中转缓冲区。
class HostDataOpHalMemcpy final : public DataOperator {
public:
    explicit HostDataOpHalMemcpy(uint32_t rankId) noexcept : rankId_(rankId) {}
    ~HostDataOpHalMemcpy() override;

    Result Initialize() noexcept override;
    void UnInitialize() noexcept override;
    Result DataCopy(hybm_copy_params &params, hybm_data_copy_direction direction,
                    const ExtOptions &options) noexcept override;
    Result BatchDataCopy(hybm_batch_copy_params &params, hybm_data_copy_direction direction,
                         const ExtOptions &options) noexcept override;
    Result DataCopyAsync(hybm_copy_params &params, hybm_data_copy_direction direction,
                         const ExtOptions &options) noexcept override;
    Result Wait(int32_t waitId) noexcept override;
    void TransformVa(void *&src, void *&dst, hybm_data_copy_direction direction) noexcept override;
    void CleanUp() noexcept override;

private:
    static bool NeedsHostStaging(uint64_t host, uint64_t deviceGva) noexcept;
    Result CopyOne(hybm_copy_params params, hybm_data_copy_direction direction, bool async) noexcept;
    Result CopyStaged(const hybm_copy_params &params, bool srcDevice, bool dstDevice, bool async) noexcept;
    Result CopyDevice(uint64_t dst, uint64_t src, size_t size, bool async) noexcept;
    Result FinishPending() noexcept;
    Result PrepareCopy(hybm_data_copy_direction direction, const ExtOptions &options) const noexcept;

    const uint32_t rankId_;
    std::mutex mutex_;
    bool inited_{false};
    bool pending_{false};
    uint64_t copyFd_{0};
    std::unique_ptr<uint8_t[]> staging_;
    size_t stagingSize_{0};
};
} // namespace mf
} // namespace ock

#endif // MF_HOST_DATA_OP_HAL_MEMCPY_H
