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
#ifndef MEM_FABRIC_HYBRID_HYBM_AICPU_SDMA_ENGINE_H
#define MEM_FABRIC_HYBRID_HYBM_AICPU_SDMA_ENGINE_H

#include <cstddef>
#include <cstdint>

#include "hybm_data_op.h"
#include "hybm_kernel_hepler.h"
#include "hybm_sdma_aicpu.h"

namespace ock {
namespace mf {

class AicpuSdmaEngine {
public:
    AicpuSdmaEngine() = default;
    ~AicpuSdmaEngine();

    Result Initialize() noexcept;
    void UnInitialize() noexcept;
    Result RebuildChannels() noexcept;
    Result CopySync(void *dst, const void *src, uint64_t len) noexcept;
    Result BatchCopySync(const hybm_batch_copy_params &params) noexcept;
    bool IsAvailable() const noexcept;

private:
    Result CopySegmentsSync(const aicpu::SdmaSegment *segments, uint32_t count) noexcept;
    Result CopySegmentsSyncInner(const aicpu::SdmaSegment *segments, uint32_t count) noexcept;
    Result EnsureDescCapacity(size_t bytes) noexcept;
    Result RefreshChannelGroupLocked() noexcept;
    Result EnsureChannelGroupLocked() noexcept;
    void ReleaseResourcesLocked() noexcept;

private:
    bool inited_{false};
    bool resourceAcquired_{false};
    uint64_t resourceVersion_{0U};
    uint64_t channelAddr_{0};
    uint32_t channelCount_{aicpu::HYBM_SDMA_AICPU_DEFAULT_CHANNELS};
    uint32_t sqDepth_{0};
    aclrtBinHandle binHandle_{nullptr};
    transport::device::DeviceFuncHandles funcHandles_{};
    void *descBuffer_{nullptr};
    size_t descCapacity_{0};
    void *controlBuffer_{nullptr};
};

} // namespace mf
} // namespace ock

#endif // MEM_FABRIC_HYBRID_HYBM_AICPU_SDMA_ENGINE_H
