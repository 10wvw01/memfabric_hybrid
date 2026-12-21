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
#include "hybm_aicpu_sdma_engine.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "aiv_sdma_transport_manager.h"
#include "dl_api.h"
#include "vendor/vendor_api.h"
#include "hybm_common_include.h"
#include "hybm_ptracer.h"
#include "hybm_stream_manager.h"
#include "mf_env_define.h"
#include "mf_env_util.h"

namespace ock {
namespace mf {
namespace {

constexpr uint64_t STARS_CHANNEL_INFO_OFFSET = 64U;
constexpr size_t CONTROL_BUFFER_SIZE = 2U * aicpu::HYBM_SDMA_AICPU_MAX_CHANNELS * aicpu::HYBM_SDMA_AICPU_CONTROL_STRIDE;
constexpr uint64_t OUT_BUFFER_OFFSET = aicpu::HYBM_SDMA_AICPU_MAX_CHANNELS * aicpu::HYBM_SDMA_AICPU_CONTROL_STRIDE;
constexpr uint32_t MIN_DESCRIPTORS_PER_CHANNEL = 8U;
constexpr uint32_t MIN_CHANNELS_PER_BATCH = 4U;
constexpr uint32_t MAX_BATCH_DESCRIPTORS = 1024U * 1024U;

struct alignas(64) SdmaAicpuOutSlot {
    aicpu::SdmaAicpuOut value;
    uint8_t padding[aicpu::HYBM_SDMA_AICPU_CONTROL_STRIDE - sizeof(aicpu::SdmaAicpuOut)];
};
static_assert(sizeof(SdmaAicpuOutSlot) == aicpu::HYBM_SDMA_AICPU_CONTROL_STRIDE, "out slot size mismatch");

bool CanMergeTail(const aicpu::SdmaSegment &tail, const aicpu::SdmaSegment &next) noexcept
{
    if (tail.len >= aicpu::HYBM_SDMA_AICPU_MAX_COPY_BYTES ||
        next.len > aicpu::HYBM_SDMA_AICPU_MAX_COPY_BYTES - tail.len) {
        return false;
    }
    return next.srcAddr >= tail.srcAddr && next.srcAddr - tail.srcAddr == tail.len && next.dstAddr >= tail.dstAddr &&
           next.dstAddr - tail.dstAddr == tail.len;
}

aicpu::SdmaAicpuParam NewCopyParam()
{
    aicpu::SdmaAicpuParam param{};
    param.abiVersion = aicpu::HYBM_SDMA_AICPU_ABI_VERSION;
    param.sqeLayout = VendorApi::Api()->GetSocName() == AscendSocType::ASCEND_950
                          ? aicpu::HYBM_SDMA_AICPU_SQE_LAYOUT_DAVID
                          : aicpu::HYBM_SDMA_AICPU_SQE_LAYOUT_LEGACY;
    return param;
}

std::mutex g_sdmaMutex;
std::shared_ptr<transport::device::SdmaTransportManager> g_resourceManager;
uint32_t g_resourceRefs = 0U;
std::atomic<bool> g_channelPoisoned{false};
uint64_t g_resourceVersion = 0U;

} // namespace

AicpuSdmaEngine::~AicpuSdmaEngine()
{
    UnInitialize();
}

// #lizard forgive
Result AicpuSdmaEngine::Initialize() noexcept
{
    std::lock_guard<std::mutex> lock(g_sdmaMutex);
    if (inited_ || g_channelPoisoned) {
        return g_channelPoisoned ? BM_ERROR : BM_OK;
    }

    const auto configuredChannels =
        MfEnvUtil::GetOptionalUintOrDefault(env::MF_HYBM_SDMA_AICPU_CHANNEL_COUNT, channelCount_);
    if (configuredChannels == 0U || configuredChannels > aicpu::HYBM_SDMA_AICPU_MAX_CHANNELS) {
        BM_LOG_WARN("aicpu sdma: invalid channel count " << configuredChannels << ", use default "
                                                         << aicpu::HYBM_SDMA_AICPU_DEFAULT_CHANNELS);
        channelCount_ = aicpu::HYBM_SDMA_AICPU_DEFAULT_CHANNELS;
    } else {
        channelCount_ = configuredChannels;
    }

    if (g_channelPoisoned) {
        BM_LOG_ERROR("aicpu sdma: channel group is unavailable after a completion failure");
        return BM_ERROR;
    }
    if (g_resourceRefs == 0U) {
        const auto loadRet = DlApi::LoadExtendLibrary(DlApiExtendLibraryType::DL_EXT_LIB_DEVICE_SDMA);
        if (loadRet != BM_OK) {
            BM_LOG_ERROR("aicpu sdma: load RT/OP libraries failed, ret: " << loadRet);
            return loadRet;
        }
        auto manager = std::make_shared<transport::device::SdmaTransportManager>();
        transport::TransportOptions options{};
        options.rankId = 0U;
        options.rankCount = 1U;
        const auto ret = manager->OpenDevice(options);
        if (ret != BM_OK) {
            BM_LOG_ERROR("aicpu sdma: init STARS resources failed, ret: " << ret);
            (void)manager->CloseDevice();
            return ret;
        }
        g_resourceManager = manager;
    }
    ++g_resourceRefs;
    resourceAcquired_ = true;
    channelAddr_ = g_resourceManager->GetSdmaWorkSpaceAddr() + STARS_CHANNEL_INFO_OFFSET;
    resourceVersion_ = g_resourceVersion;

    aicpu::HybmSdmaChannelInfo channel{};
    const auto channelPtr = reinterpret_cast<void *>(channelAddr_);
    const auto readRet =
        VendorApi::Api()->Memcpy(&channel, sizeof(channel), channelPtr, sizeof(channel), ACL_MEMCPY_DEVICE_TO_HOST);
    if (readRet != BM_OK || channel.sqDepth <= 2U) {
        BM_LOG_ERROR("aicpu sdma: read stars channel failed, ret: " << readRet << ", sqDepth: " << channel.sqDepth
                                                                    << ", channelAddr: 0x" << std::hex << channelAddr_
                                                                    << std::dec);
        ReleaseResourcesLocked();
        return readRet != BM_OK ? readRet : BM_ERROR;
    }
    sqDepth_ = channel.sqDepth;

    transport::device::DeviceKernelNames names{};
    names.funcSdmaCopy = "HybmSdmaAicpuCopy";
    auto ret = transport::device::LoadDeviceKernelAndGetHandles(names, binHandle_, funcHandles_);
    if (ret != BM_OK) {
        BM_LOG_ERROR("aicpu sdma: load copy kernel failed, ret: " << ret);
        ReleaseResourcesLocked();
        return ret;
    }

    ret = VendorApi::Api()->Malloc(&controlBuffer_, CONTROL_BUFFER_SIZE, 0U);
    if (ret != BM_OK || controlBuffer_ == nullptr) {
        BM_LOG_ERROR("aicpu sdma: alloc control buffer failed, ret: " << ret);
        ReleaseResourcesLocked();
        return BM_MALLOC_FAILED;
    }
    ret = VendorApi::Api()->Memset(controlBuffer_, CONTROL_BUFFER_SIZE, 0, CONTROL_BUFFER_SIZE);
    if (ret != BM_OK) {
        BM_LOG_ERROR("aicpu sdma: clear control buffer failed, ret: " << ret);
        (void)VendorApi::Api()->Free(controlBuffer_);
        controlBuffer_ = nullptr;
        ReleaseResourcesLocked();
        return ret;
    }

    inited_ = true;
    BM_LOG_INFO("aicpu sdma: initialized synchronous multi-channel copy engine, channelAddr: 0x"
                << std::hex << channelAddr_ << std::dec << ", channelCount: " << channelCount_);
    return BM_OK;
}

bool AicpuSdmaEngine::IsAvailable() const noexcept
{
    return inited_ && !g_channelPoisoned.load(std::memory_order_acquire);
}

Result AicpuSdmaEngine::RebuildChannels() noexcept
{
    std::lock_guard<std::mutex> lock(g_sdmaMutex);
    if (!inited_) {
        BM_LOG_ERROR("aicpu sdma: rebuild channels before init");
        return BM_NOT_INITIALIZED;
    }
    auto manager = std::make_shared<transport::device::SdmaTransportManager>();
    transport::TransportOptions options{};
    options.rankId = 0U;
    options.rankCount = 1U;
    auto ret = manager->OpenDevice(options);
    if (ret != BM_OK) {
        BM_LOG_ERROR("aicpu sdma: rebuild STARS resources failed, ret: " << ret);
        (void)manager->CloseDevice();
        return ret;
    }
    aicpu::HybmSdmaChannelInfo channel{};
    const auto channelPtr = reinterpret_cast<void *>(manager->GetSdmaWorkSpaceAddr() + STARS_CHANNEL_INFO_OFFSET);
    const auto readRet =
        VendorApi::Api()->Memcpy(&channel, sizeof(channel), channelPtr, sizeof(channel), ACL_MEMCPY_DEVICE_TO_HOST);
    if (readRet != BM_OK || channel.sqDepth <= 2U) {
        BM_LOG_ERROR("aicpu sdma: read stars channel failed, ret: " << readRet << ", sqDepth: " << channel.sqDepth
                                                                    << ", channelAddr: 0x" << std::hex << channelPtr
                                                                    << std::dec);
        (void)manager->CloseDevice();
        return readRet != BM_OK ? readRet : BM_ERROR;
    }
    if (g_resourceManager != nullptr) {
        g_resourceManager->CloseDevice();
    }
    g_resourceManager = manager;
    g_channelPoisoned = false;
    ++g_resourceVersion;
    BM_LOG_INFO("aicpu sdma: rebuilt channel group, g_version: " << g_resourceVersion);
    return BM_OK;
}

void AicpuSdmaEngine::ReleaseResourcesLocked() noexcept
{
    if (!resourceAcquired_) {
        return;
    }
    resourceAcquired_ = false;
    if (g_resourceRefs > 0U) {
        --g_resourceRefs;
    }
    if (g_resourceRefs == 0U && g_resourceManager != nullptr && !g_channelPoisoned) {
        const auto ret = g_resourceManager->CloseDevice();
        if (ret != BM_OK) {
            BM_LOG_WARN("aicpu sdma: close STARS resources failed, ret: " << ret);
        }
        g_resourceManager.reset();
    }
    channelAddr_ = 0U;
}

void AicpuSdmaEngine::UnInitialize() noexcept
{
    std::lock_guard<std::mutex> lock(g_sdmaMutex);
    // 完成状态不确定时禁止复用或释放，避免迟到的 SDMA/flag 写回造成数据覆盖或 UAF。
    if (g_channelPoisoned) {
        BM_LOG_WARN("aicpu sdma: quarantine device buffers and STARS resources after completion failure");
        descBuffer_ = nullptr;
        descCapacity_ = 0U;
        controlBuffer_ = nullptr;
    } else {
        if (descBuffer_ != nullptr) {
            (void)VendorApi::Api()->Free(descBuffer_);
            descBuffer_ = nullptr;
            descCapacity_ = 0U;
        }
        if (controlBuffer_ != nullptr) {
            (void)VendorApi::Api()->Free(controlBuffer_);
            controlBuffer_ = nullptr;
        }
    }
    funcHandles_ = transport::device::DeviceFuncHandles{};
    inited_ = false;
    ReleaseResourcesLocked();
}

Result AicpuSdmaEngine::EnsureDescCapacity(size_t bytes) noexcept
{
    if (bytes <= descCapacity_) {
        return BM_OK;
    }
    void *newBuffer = nullptr;
    const auto ret = VendorApi::Api()->Malloc(&newBuffer, bytes, 0U);
    if (ret != BM_OK || newBuffer == nullptr) {
        BM_LOG_ERROR("aicpu sdma: alloc descriptor buffer failed, bytes: " << bytes << " ret: " << ret);
        return BM_MALLOC_FAILED;
    }
    if (descBuffer_ != nullptr) {
        (void)VendorApi::Api()->Free(descBuffer_);
    }
    descBuffer_ = newBuffer;
    descCapacity_ = bytes;
    return BM_OK;
}

Result AicpuSdmaEngine::RefreshChannelGroupLocked() noexcept
{
    const auto channelAddr = g_resourceManager->GetSdmaWorkSpaceAddr() + STARS_CHANNEL_INFO_OFFSET;
    aicpu::HybmSdmaChannelInfo channel{};
    auto ret = VendorApi::Api()->Memcpy(&channel, sizeof(channel), reinterpret_cast<void *>(channelAddr),
                                        sizeof(channel), ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != BM_OK || channel.sqDepth <= 2U) {
        BM_LOG_ERROR("aicpu sdma: read stars channel failed, ret: " << ret << ", sqDepth: " << channel.sqDepth
                                                                    << ", channelAddr: 0x" << std::hex << channelAddr
                                                                    << std::dec);
        return ret != BM_OK ? ret : BM_ERROR;
    }
    void *controlBuffer = nullptr;
    ret = VendorApi::Api()->Malloc(&controlBuffer, CONTROL_BUFFER_SIZE, 0U);
    if (ret != BM_OK || controlBuffer == nullptr) {
        BM_LOG_ERROR("aicpu sdma: alloc rebuilt control buffer failed, ret: " << ret);
        return BM_MALLOC_FAILED;
    }
    ret = VendorApi::Api()->Memset(controlBuffer, CONTROL_BUFFER_SIZE, 0, CONTROL_BUFFER_SIZE);
    if (ret != BM_OK) {
        BM_LOG_ERROR("aicpu sdma: clear rebuilt control buffer failed, ret: " << ret);
        (void)VendorApi::Api()->Free(controlBuffer);
        return ret;
    }
    if (descBuffer_ != nullptr) {
        (void)VendorApi::Api()->Free(descBuffer_);
        descBuffer_ = nullptr;
        descCapacity_ = 0U;
    }
    (void)VendorApi::Api()->Free(controlBuffer_);
    controlBuffer_ = controlBuffer;
    channelAddr_ = channelAddr;
    sqDepth_ = channel.sqDepth;
    resourceVersion_ = g_resourceVersion;
    BM_LOG_INFO("aicpu sdma: switched to rebuilt channel group, generation: " << resourceVersion_ << ", channelAddr: 0x"
                                                                              << std::hex << channelAddr_ << std::dec
                                                                              << ", sqDepth: " << sqDepth_);
    return BM_OK;
}

Result AicpuSdmaEngine::EnsureChannelGroupLocked() noexcept
{
    if (g_channelPoisoned) {
        BM_LOG_ERROR("aicpu sdma: reject copy because channel group is unavailable");
        return BM_ERROR;
    }
    if (resourceVersion_ == g_resourceVersion) {
        return BM_OK;
    }
    const auto ret = RefreshChannelGroupLocked();
    if (ret != BM_OK) {
        return ret;
    }
    return BM_OK;
}

Result AicpuSdmaEngine::CopySync(void *dst, const void *src, uint64_t len) noexcept
{
    if (len == 0U) {
        return BM_OK;
    }
    const aicpu::SdmaSegment segment{reinterpret_cast<uint64_t>(src), reinterpret_cast<uint64_t>(dst), len};
    return CopySegmentsSync(&segment, 1U);
}

Result AicpuSdmaEngine::BatchCopySync(const hybm_batch_copy_params &params) noexcept
{
    if (params.batchSize > MAX_BATCH_DESCRIPTORS) {
        BM_LOG_ERROR("aicpu sdma: batch size exceeds limit, batchSize: " << params.batchSize
                                                                         << ", limit: " << MAX_BATCH_DESCRIPTORS);
        return BM_INVALID_PARAM;
    }
    TP_TRACE_BEGIN(TP_HYBM_SDMA_AICPU_BATCH_PREPARE);
    std::vector<aicpu::SdmaSegment> segments;
    segments.reserve(params.batchSize);
    for (uint32_t i = 0U; i < params.batchSize; ++i) {
        if (params.dataSizes[i] == 0U) {
            continue;
        }
        const aicpu::SdmaSegment segment{reinterpret_cast<uint64_t>(params.sources[i]),
                                         reinterpret_cast<uint64_t>(params.destinations[i]), params.dataSizes[i]};
        if (!segments.empty() && CanMergeTail(segments.back(), segment)) {
            segments.back().len += segment.len;
            continue;
        }
        segments.push_back(segment);
    }
    TP_TRACE_END(TP_HYBM_SDMA_AICPU_BATCH_PREPARE, BM_OK);
    if (segments.empty()) {
        return BM_OK;
    }
    BM_LOG_DEBUG("AICPU SDMA descriptors merged, raw: " << params.batchSize << ", merged: " << segments.size());
    return CopySegmentsSync(segments.data(), static_cast<uint32_t>(segments.size()));
}

Result AicpuSdmaEngine::CopySegmentsSync(const aicpu::SdmaSegment *segments, uint32_t count) noexcept
{
    TP_TRACE_BEGIN(TP_HYBM_SDMA_AICPU_COPY_TOTAL);
    const auto ret = CopySegmentsSyncInner(segments, count);
    TP_TRACE_END(TP_HYBM_SDMA_AICPU_COPY_TOTAL, ret);
    return ret;
}

Result AicpuSdmaEngine::CopySegmentsSyncInner(const aicpu::SdmaSegment *segments, uint32_t count) noexcept
{
    if (segments == nullptr || count == 0U) {
        BM_LOG_ERROR("aicpu sdma: invalid copy segments, count: " << count);
        return BM_INVALID_PARAM;
    }
    std::lock_guard<std::mutex> lock(g_sdmaMutex);
    BM_ASSERT_LOG_AND_RETURN(inited_, "sdma aicpu engine is not init", BM_INVALID_PARAM);
    BM_ASSERT_LOG_AND_RETURN(EnsureChannelGroupLocked() == BM_OK, "channel is not ready", BM_ERROR);
    uint64_t expectedPosted = 0U;
    uint64_t dataBytes = 0U;
    for (uint32_t i = 0U; i < count; ++i) {
        if (segments[i].len == 0U) {
            continue;
        }
        dataBytes += segments[i].len;
        expectedPosted +=
            (segments[i].len + aicpu::HYBM_SDMA_AICPU_MAX_COPY_BYTES - 1U) / aicpu::HYBM_SDMA_AICPU_MAX_COPY_BYTES;
    }
    if (expectedPosted == 0U) {
        return BM_OK;
    }
    if (expectedPosted > std::numeric_limits<uint32_t>::max()) {
        BM_LOG_ERROR("aicpu sdma: too many SQEs in one batch: " << expectedPosted);
        return BM_INVALID_PARAM;
    }

    const size_t bytes = count * sizeof(aicpu::SdmaSegment);
    auto ret = EnsureDescCapacity(bytes);
    if (ret != BM_OK) {
        return ret;
    }
    TP_TRACE_BEGIN(TP_HYBM_SDMA_AICPU_DESC_H2D);
    ret = VendorApi::Api()->Memcpy(descBuffer_, bytes, segments, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    TP_TRACE_END(TP_HYBM_SDMA_AICPU_DESC_H2D, ret);
    if (ret != BM_OK) {
        BM_LOG_ERROR("aicpu sdma: copy descriptors to device failed, count: " << count << " ret: " << ret);
        return ret;
    }
    TP_TRACE_BEGIN(TP_HYBM_SDMA_AICPU_CONTROL_CLEAR);
    ret = VendorApi::Api()->Memset(controlBuffer_, CONTROL_BUFFER_SIZE, 0, CONTROL_BUFFER_SIZE);
    TP_TRACE_END(TP_HYBM_SDMA_AICPU_CONTROL_CLEAR, ret);
    if (ret != BM_OK) {
        BM_LOG_ERROR("aicpu sdma: reset control buffer failed, ret: " << ret);
        return ret;
    }

    aicpu::SdmaAicpuParam param = NewCopyParam();
    param.channelAddr = channelAddr_;
    param.descAddr = reinterpret_cast<uint64_t>(descBuffer_);
    param.descCount = count;
    const uint32_t perChannelSqes = std::max(1U, sqDepth_ - 2U);
    const uint32_t depthBound = (expectedPosted + perChannelSqes - 1U) / perChannelSqes;
    const uint32_t spreadBound = std::max(1U, count / MIN_DESCRIPTORS_PER_CHANNEL);
    const uint32_t wanted = std::min(std::max(depthBound, MIN_CHANNELS_PER_BATCH), spreadBound);
    param.channelCount = std::min(wanted, std::min(channelCount_, count));
    param.flagAddr = reinterpret_cast<uint64_t>(controlBuffer_);
    param.outAddr = param.flagAddr + OUT_BUFFER_OFFSET;

    auto stream = HybmStreamManager::GetThreadAclStream();
    BM_ASSERT_LOG_AND_RETURN(stream != nullptr, "aicpu sdma: get thread ACL stream failed", BM_ERROR);
    BM_LOG_DEBUG("AICPU SDMA submit, descCount: " << count << ", dataBytes: " << dataBytes
                                                  << ", expectedPosted: " << expectedPosted << ", descBytes: " << bytes
                                                  << ", channelCount: " << param.channelCount << ", channelAddr: 0x"
                                                  << std::hex << channelAddr_ << std::dec << ", stream: " << stream);
    TP_TRACE_BEGIN(TP_HYBM_SDMA_AICPU_LAUNCH);
    ret = transport::device::LaunchAicpuKernel(funcHandles_.sdmaCopy, stream, &param, sizeof(param));
    TP_TRACE_END(TP_HYBM_SDMA_AICPU_LAUNCH, ret);
    if (ret != BM_OK) {
        BM_LOG_ERROR("aicpu sdma: launch copy kernel failed, count: " << count << " ret: " << ret);
        return ret;
    }

    TP_TRACE_BEGIN(TP_HYBM_SDMA_AICPU_SYNC);
    const auto syncRet = VendorApi::Api()->SynchronizeStream(stream);
    TP_TRACE_END(TP_HYBM_SDMA_AICPU_SYNC, syncRet);
    std::vector<SdmaAicpuOutSlot> outs(param.channelCount);
    const size_t outBytes = param.channelCount * sizeof(SdmaAicpuOutSlot);
    TP_TRACE_BEGIN(TP_HYBM_SDMA_AICPU_RESULT_D2H);
    const auto readRet = VendorApi::Api()->Memcpy(outs.data(), outBytes, reinterpret_cast<void *>(param.outAddr),
                                                  outBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    TP_TRACE_END(TP_HYBM_SDMA_AICPU_RESULT_D2H, readRet);
    if (syncRet != BM_OK) {
        g_channelPoisoned = true;
        BM_LOG_ERROR("aicpu sdma: synchronize copy kernel failed, count: "
                     << count << " ret: " << syncRet << " kernelRet: " << outs.front().value.kernelRet);
        return syncRet;
    }
    if (readRet != BM_OK) {
        g_channelPoisoned = true;
        BM_LOG_ERROR("aicpu sdma: read copy result failed, count: " << count << " ret: " << readRet);
        return readRet;
    }

    uint64_t actualPosted = 0U;
    int32_t deviceRet = BM_OK;
    for (uint32_t i = 0U; i < param.channelCount; ++i) {
        const auto &out = outs[i].value;
        actualPosted += out.posted;
        if (out.completionRet != BM_OK) {
            g_channelPoisoned = true;
        }
        if (out.kernelRet != BM_OK) {
            BM_LOG_ERROR("aicpu sdma: device copy failed, channel: "
                         << i << ", kernelRet: " << out.kernelRet << ", doorbellRet: " << out.doorbellRet
                         << ", completionRet: " << out.completionRet << ", sqBase: 0x" << std::hex << out.sqBaseAddr
                         << ", sqDepth: " << std::dec << out.sqDepth << ", sqTail: " << out.sqTail);
            if (deviceRet == BM_OK) {
                deviceRet = out.kernelRet;
            }
        }
    }
    if (deviceRet != BM_OK) {
        return deviceRet;
    }
    if (actualPosted != expectedPosted) {
        BM_LOG_ERROR("aicpu sdma: device copy posted mismatch, descCount: "
                     << count << ", expectedPosted: " << expectedPosted << ", posted: " << actualPosted);
        return BM_ERROR;
    }
    BM_LOG_DEBUG("AICPU SDMA completed, descCount: " << count << ", dataBytes: " << dataBytes << ", channelCount: "
                                                     << param.channelCount << ", posted: " << actualPosted);
    return BM_OK;
}

} // namespace mf
} // namespace ock
