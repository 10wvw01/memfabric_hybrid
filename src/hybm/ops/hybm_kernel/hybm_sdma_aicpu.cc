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
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "hybm_sdma_aicpu.h"

#include <cstddef>
#include <cstdint>
#include <dlfcn.h>

#include "hybm_def.h"
#include "hybm_kernel_log.h"

using ock::mf::aicpu::HybmSdmaChannelInfo;
using ock::mf::aicpu::HybmSdmaMemcpySqe;
using ock::mf::aicpu::HybmSdmaMemcpySqeDavid;
using ock::mf::aicpu::HybmSdmaSqeHeaderDavid;
using ock::mf::aicpu::HybmSdmaStride00;
using ock::mf::aicpu::SdmaAicpuOut;
using ock::mf::aicpu::SdmaAicpuParam;
using ock::mf::aicpu::SdmaSegment;

namespace {

constexpr uint8_t SQE_TYPE_SDMA = 11U;
constexpr uint8_t DEFAULT_KERNEL_CREDIT = 254U;
constexpr uint8_t DAVID_KERNEL_CREDIT = 253U;
constexpr uint16_t DAVID_INHERIT_STREAM_ID = 0x1FU;
constexpr uint16_t DAVID_SUB_STREAM_ID = 1U;
constexpr uint8_t DAVID_QOS = 6U;
constexpr uint32_t DRV_NORMAL_TYPE = 0U;
constexpr uint32_t DRV_SQCQ_PROP_SQ_TAIL = 2U;
constexpr uint32_t SQCQ_CONFIG_VALUE_LEN = 8U;
constexpr uint32_t FLAG_WAIT_MAX_RETRY = 6000000U;
constexpr uint64_t FLAG_DONE_VALUE = 1ULL;

struct HalSqCqConfigInfo {
    uint32_t type;
    uint32_t tsId;
    uint32_t sqId;
    uint32_t cqId;
    uint32_t prop;
    uint32_t value[SQCQ_CONFIG_VALUE_LEN];
};
static_assert(sizeof(HalSqCqConfigInfo) == 52U, "halSqCq config size mismatch");

using HalSqCqConfig = int (*)(uint32_t devId, HalSqCqConfigInfo *info);

void *g_halHandle = nullptr;
HalSqCqConfig g_halSqCqConfig = nullptr;

int32_t LoadHal()
{
    constexpr const char *halLibName = "libascend_hal.so";
    g_halHandle = dlopen(halLibName, RTLD_NOW | RTLD_NODELETE);
    if (g_halHandle == nullptr) {
        HYBM_LOGE(BM_DL_FUNCTION_FAILED, "[hybm] sdma aicpu dlopen failed, lib=%s error=%s", halLibName, dlerror());
        return BM_DL_FUNCTION_FAILED;
    }
    g_halSqCqConfig = reinterpret_cast<HalSqCqConfig>(dlsym(g_halHandle, "halSqCqConfig"));
    if (g_halSqCqConfig == nullptr) {
        HYBM_LOGE(BM_DL_FUNCTION_FAILED, "[hybm] sdma aicpu dlsym failed, symbol=halSqCqConfig error=%s", dlerror());
        (void)dlclose(g_halHandle);
        g_halHandle = nullptr;
        return BM_DL_FUNCTION_FAILED;
    }
    return BM_OK;
}

int32_t EnsureHalLoaded()
{
    static const int32_t loadRet = LoadHal();
    return loadRet;
}

void FlushCache(const void *addr)
{
    __asm__ __volatile__("dc cvac, %0" ::"r"(reinterpret_cast<uintptr_t>(addr)) : "memory");
}

void InvalidateCache(const void *addr)
{
    __asm__ __volatile__("dc civac, %0" ::"r"(reinterpret_cast<uintptr_t>(addr)) : "memory");
    __asm__ __volatile__("dsb ish" ::: "memory");
}

void InvalidateCacheRange(const void *addr, size_t bytes)
{
    constexpr uintptr_t cacheLineSize = 64U;
    uintptr_t current = reinterpret_cast<uintptr_t>(addr) & ~(cacheLineSize - 1U);
    const uintptr_t end = reinterpret_cast<uintptr_t>(addr) + bytes;
    while (current < end) {
        __asm__ __volatile__("dc civac, %0" ::"r"(current) : "memory");
        current += cacheLineSize;
    }
    __asm__ __volatile__("dsb ish" ::: "memory");
}

void MemoryBarrier()
{
    __asm__ __volatile__("dsb ish" ::: "memory");
}

void FillSqe(uint8_t *slot, const volatile HybmSdmaChannelInfo *channel, uint64_t src, uint64_t dst, uint32_t len,
             uint16_t taskId)
{
    auto *sqe = reinterpret_cast<HybmSdmaMemcpySqe *>(slot);
    __builtin_memset(sqe, 0, sizeof(*sqe));
    sqe->header.type = SQE_TYPE_SDMA;
    sqe->header.rtStreamId = static_cast<uint16_t>(channel->streamId);
    sqe->header.taskId = taskId;
    sqe->kernelCredit = DEFAULT_KERNEL_CREDIT;
    sqe->sssv = 1U;
    sqe->dssv = 1U;
    sqe->sns = 1U;
    sqe->dns = 1U;
    sqe->qos = 6U;
    sqe->sro = 0U;
    sqe->dro = 0U;
    sqe->length = len;
    sqe->srcAddrLow = static_cast<uint32_t>(src & 0xFFFFFFFFULL);
    sqe->srcAddrHigh = static_cast<uint32_t>(src >> 32U);
    sqe->dstAddrLow = static_cast<uint32_t>(dst & 0xFFFFFFFFULL);
    sqe->dstAddrHigh = static_cast<uint32_t>(dst >> 32U);
}

void FillDavidSqe(uint8_t *slot, const volatile HybmSdmaChannelInfo *channel, uint64_t src, uint64_t dst, uint32_t len,
                  uint16_t taskId)
{
    auto *sqe = reinterpret_cast<HybmSdmaMemcpySqeDavid *>(slot);
    __builtin_memset(sqe, 0, sizeof(*sqe));
    sqe->header.type = SQE_TYPE_SDMA;
    sqe->header.rtStreamId = static_cast<uint16_t>(channel->streamId);
    sqe->header.taskId = taskId;
    sqe->kernelCredit = DAVID_KERNEL_CREDIT;
    sqe->sssv = 1U;
    sqe->dssv = 1U;
    sqe->sns = 1U;
    sqe->dns = 1U;
    sqe->qos = DAVID_QOS;
    sqe->srcStreamId = DAVID_INHERIT_STREAM_ID;
    sqe->srcSubStreamId = DAVID_SUB_STREAM_ID;
    sqe->strideMode0.dstStreamId = DAVID_INHERIT_STREAM_ID;
    sqe->strideMode0.dstSubStreamId = DAVID_SUB_STREAM_ID;
    sqe->strideMode0.lengthMove = len;
    sqe->strideMode0.srcAddrLow = static_cast<uint32_t>(src & 0xFFFFFFFFULL);
    sqe->strideMode0.srcAddrHigh = static_cast<uint32_t>(src >> 32U);
    sqe->strideMode0.dstAddrLow = static_cast<uint32_t>(dst & 0xFFFFFFFFULL);
    sqe->strideMode0.dstAddrHigh = static_cast<uint32_t>(dst >> 32U);
}

struct RingCtx {
    volatile HybmSdmaChannelInfo *channel{nullptr};
    uint32_t curTail{0};
    uint32_t pending{0};
    uint32_t posted{0};
    bool awaiting{false};
    int32_t doorbellRet{BM_OK};
    int32_t completionRet{BM_OK};
};

uint64_t ChannelFlagAddr(const SdmaAicpuParam &param, uint32_t channelIndex)
{
    return param.flagAddr + channelIndex * ock::mf::aicpu::HYBM_SDMA_AICPU_CONTROL_STRIDE;
}

uint64_t ChannelOutAddr(const SdmaAicpuParam &param, uint32_t channelIndex)
{
    return param.outAddr + channelIndex * ock::mf::aicpu::HYBM_SDMA_AICPU_CONTROL_STRIDE;
}

int32_t Submit(const SdmaAicpuParam &param, RingCtx &ring, uint32_t channelIndex)
{
    if (ring.pending == 0U) {
        return BM_OK;
    }
    auto *channel = ring.channel;
    const uint32_t sqDepth = channel->sqDepth;
    auto *sqBase = reinterpret_cast<uint8_t *>(channel->sqBase);
    const uint64_t flagAddr = ChannelFlagAddr(param, channelIndex);
    auto *flag = reinterpret_cast<volatile uint64_t *>(flagAddr);
    flag[0] = 0ULL;
    flag[1] = FLAG_DONE_VALUE;
    FlushCache(reinterpret_cast<const void *>(flagAddr));

    const uint32_t flagIdx = (ring.curTail + ring.pending) % sqDepth;
    uint8_t *flagSlot = sqBase + flagIdx * sizeof(HybmSdmaMemcpySqe);
    if (param.sqeLayout == ock::mf::aicpu::HYBM_SDMA_AICPU_SQE_LAYOUT_DAVID) {
        FillDavidSqe(flagSlot, channel, flagAddr + sizeof(uint64_t), flagAddr, sizeof(uint64_t),
                     static_cast<uint16_t>(flagIdx));
    } else {
        FillSqe(flagSlot, channel, flagAddr + sizeof(uint64_t), flagAddr, sizeof(uint64_t),
                static_cast<uint16_t>(flagIdx));
    }
    FlushCache(flagSlot);
    MemoryBarrier();

    const uint32_t newTail = (ring.curTail + ring.pending + 1U) % sqDepth;
    HalSqCqConfigInfo cfg{};
    cfg.type = DRV_NORMAL_TYPE;
    cfg.sqId = channel->sqId;
    cfg.prop = DRV_SQCQ_PROP_SQ_TAIL;
    cfg.value[0] = newTail;
    const int32_t ret = g_halSqCqConfig(channel->devId, &cfg);
    if (ret != 0) {
        ring.doorbellRet = ret;
        HYBM_LOGE(BM_ERROR, "[hybm] sdma aicpu doorbell failed, channel=%u sqId=%u tail=%u ret=%d", channelIndex,
                  channel->sqId, newTail, ret);
        return ret;
    }
    channel->sqTail = newTail;
    ring.curTail = newTail;
    ring.pending = 0U;
    ring.awaiting = true;
    return BM_OK;
}

int32_t Wait(const SdmaAicpuParam &param, RingCtx &ring, uint32_t channelIndex)
{
    if (!ring.awaiting) {
        return BM_OK;
    }
    const uint64_t flagAddr = ChannelFlagAddr(param, channelIndex);
    auto *flag = reinterpret_cast<volatile uint64_t *>(flagAddr);
    for (uint32_t retry = 0U; retry < FLAG_WAIT_MAX_RETRY; ++retry) {
        InvalidateCache(reinterpret_cast<const void *>(flagAddr));
        if (flag[0] == FLAG_DONE_VALUE) {
            ring.awaiting = false;
            return BM_OK;
        }
        __asm__ __volatile__("nop");
    }
    ring.completionRet = BM_TIMEOUT;
    HYBM_LOGE(BM_TIMEOUT, "[hybm] sdma aicpu completion timeout, channel=%u sqId=%u tail=%u posted=%u", channelIndex,
              ring.channel->sqId, ring.curTail, ring.posted);
    return BM_TIMEOUT;
}

int32_t SubmitAndWait(const SdmaAicpuParam &param, RingCtx &ring, uint32_t channelIndex)
{
    const int32_t submitRet = Submit(param, ring, channelIndex);
    if (submitRet != BM_OK) {
        return submitRet;
    }
    return Wait(param, ring, channelIndex);
}

int32_t ValidateParam(const SdmaAicpuParam *param)
{
    if (param == nullptr || param->descAddr == 0ULL || param->descCount == 0U || param->channelAddr == 0ULL ||
        param->flagAddr == 0ULL || param->outAddr == 0ULL || param->channelCount == 0U ||
        param->channelCount > ock::mf::aicpu::HYBM_SDMA_AICPU_MAX_CHANNELS) {
        return BM_INVALID_PARAM;
    }
    if (param->abiVersion != ock::mf::aicpu::HYBM_SDMA_AICPU_ABI_VERSION) {
        HYBM_LOGE(BM_INVALID_PARAM, "[hybm] sdma aicpu ABI mismatch, host=%u kernel=%u", param->abiVersion,
                  ock::mf::aicpu::HYBM_SDMA_AICPU_ABI_VERSION);
        return BM_INVALID_PARAM;
    }
    return BM_OK;
}

void WriteOut(const SdmaAicpuParam &param, const RingCtx &ring, uint32_t channelIndex, int32_t kernelRet)
{
    const uint64_t outAddr = ChannelOutAddr(param, channelIndex);
    auto *out = reinterpret_cast<volatile SdmaAicpuOut *>(outAddr);
    out->sqBaseAddr = ring.channel->sqBase;
    out->posted = ring.posted;
    out->kernelRet = kernelRet;
    out->sqDepth = ring.channel->sqDepth;
    out->sqTail = ring.curTail;
    out->doorbellRet = ring.doorbellRet;
    out->completionRet = ring.completionRet;
    out->devId = ring.channel->devId;
    out->reserved = 0U;
    FlushCache(reinterpret_cast<const void *>(outAddr));
    __asm__ __volatile__("dsb sy" ::: "memory");
}

void WriteAllOut(const SdmaAicpuParam &param, const RingCtx *rings, int32_t kernelRet)
{
    for (uint32_t i = 0U; i < param.channelCount; ++i) {
        WriteOut(param, rings[i], i, kernelRet);
    }
}

int32_t InitRings(const SdmaAicpuParam &param, RingCtx *rings)
{
    auto *channels = reinterpret_cast<volatile HybmSdmaChannelInfo *>(param.channelAddr);
    for (uint32_t i = 0U; i < param.channelCount; ++i) {
        auto *channel = channels + i;
        if (channel->sqBase == 0ULL || channel->sqDepth <= 2U || channel->sqTail >= channel->sqDepth) {
            HYBM_LOGE(BM_ERROR, "[hybm] sdma aicpu invalid channel, index=%u base=0x%lx depth=%u tail=%u", i,
                      channel->sqBase, channel->sqDepth, channel->sqTail);
            return BM_ERROR;
        }
        rings[i].channel = channel;
        rings[i].curTail = channel->sqTail;
    }
    return BM_OK;
}

int32_t PostBatch(const SdmaAicpuParam &param)
{
    RingCtx rings[ock::mf::aicpu::HYBM_SDMA_AICPU_MAX_CHANNELS];
    const int32_t initRet = InitRings(param, rings);
    if (initRet != BM_OK) {
        return initRet;
    }

    const auto *segments = reinterpret_cast<const SdmaSegment *>(param.descAddr);
    InvalidateCacheRange(segments, param.descCount * sizeof(SdmaSegment));
    for (uint32_t i = 0U; i < param.descCount; ++i) {
        const uint32_t channelIndex = i % param.channelCount;
        auto &ring = rings[channelIndex];
        auto *channel = ring.channel;
        const uint32_t sqDepth = channel->sqDepth;
        auto *sqBase = reinterpret_cast<uint8_t *>(channel->sqBase);
        uint64_t offset = 0ULL;
        while (offset < segments[i].len) {
            if (ring.pending + 2U >= sqDepth) {
                const int32_t submitRet = SubmitAndWait(param, ring, channelIndex);
                if (submitRet != BM_OK) {
                    WriteAllOut(param, rings, submitRet);
                    return submitRet;
                }
            }
            const uint64_t remain = segments[i].len - offset;
            const uint32_t chunk = remain > ock::mf::aicpu::HYBM_SDMA_AICPU_MAX_COPY_BYTES
                                       ? static_cast<uint32_t>(ock::mf::aicpu::HYBM_SDMA_AICPU_MAX_COPY_BYTES)
                                       : static_cast<uint32_t>(remain);
            const uint32_t sqeIdx = (ring.curTail + ring.pending) % sqDepth;
            uint8_t *slot = sqBase + sqeIdx * sizeof(HybmSdmaMemcpySqe);
            if (param.sqeLayout == ock::mf::aicpu::HYBM_SDMA_AICPU_SQE_LAYOUT_DAVID) {
                FillDavidSqe(slot, channel, segments[i].srcAddr + offset, segments[i].dstAddr + offset, chunk,
                             static_cast<uint16_t>(sqeIdx));
            } else {
                FillSqe(slot, channel, segments[i].srcAddr + offset, segments[i].dstAddr + offset, chunk,
                        static_cast<uint16_t>(sqeIdx));
            }
            FlushCache(slot);
            ++ring.pending;
            ++ring.posted;
            offset += chunk;
        }
    }

    int32_t finalRet = BM_OK;
    for (uint32_t i = 0U; i < param.channelCount; ++i) {
        if (finalRet == BM_OK) {
            finalRet = Submit(param, rings[i], i);
        }
    }
    // 即使某个 channel 提交或等待失败，也要排空其他已提交 channel，再允许 Host 复用控制区。
    for (uint32_t i = 0U; i < param.channelCount; ++i) {
        const int32_t waitRet = Wait(param, rings[i], i);
        if (finalRet == BM_OK) {
            finalRet = waitRet;
        }
    }
    WriteAllOut(param, rings, finalRet);
    return finalRet;
}

} // namespace

extern "C" {

int32_t HybmSdmaAicpuCopy(SdmaAicpuParam *param)
{
    const int32_t validRet = ValidateParam(param);
    if (validRet != BM_OK) {
        return validRet;
    }
    const int32_t loadRet = EnsureHalLoaded();
    if (loadRet != BM_OK) {
        return loadRet;
    }
    const int32_t batchRet = PostBatch(*param);
    return batchRet == BM_TIMEOUT ? BM_OK : batchRet;
}

} // extern "C"
