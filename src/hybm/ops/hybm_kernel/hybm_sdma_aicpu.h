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
#ifndef MF_HYBM_OPS_HYBM_KERNEL_HYBM_SDMA_AICPU_H
#define MF_HYBM_OPS_HYBM_KERNEL_HYBM_SDMA_AICPU_H

#include <cstddef>
#include <cstdint>

namespace ock {
namespace mf {
namespace aicpu {

constexpr uint32_t HYBM_SDMA_AICPU_ABI_VERSION = 3U;
constexpr uint32_t HYBM_SDMA_AICPU_SQE_LAYOUT_LEGACY = 1U;
constexpr uint32_t HYBM_SDMA_AICPU_SQE_LAYOUT_DAVID = 2U;
constexpr uint32_t HYBM_SDMA_AICPU_SEGMENT_SIZE = 24U;
constexpr uint32_t HYBM_SDMA_AICPU_PARAM_SIZE = 48U;
constexpr uint32_t HYBM_SDMA_AICPU_OUT_SIZE = 40U;
constexpr uint32_t HYBM_SDMA_AICPU_SQE_SIZE = 64U;
constexpr uint32_t HYBM_SDMA_AICPU_CHANNEL_SIZE = 64U;
constexpr uint32_t HYBM_SDMA_AICPU_CONTROL_STRIDE = 64U;
constexpr uint32_t HYBM_SDMA_AICPU_MAX_CHANNELS = 48U;
constexpr uint32_t HYBM_SDMA_AICPU_DEFAULT_CHANNELS = 48U;
constexpr uint64_t HYBM_SDMA_AICPU_MAX_COPY_BYTES = 8ULL * 1024ULL * 1024ULL;

struct SdmaSegment {
    uint64_t srcAddr;
    uint64_t dstAddr;
    uint64_t len;
};

struct SdmaAicpuParam {
    uint32_t abiVersion;
    uint32_t sqeLayout;
    uint64_t channelAddr;
    uint64_t descAddr;
    uint32_t descCount;
    uint32_t channelCount;
    uint64_t flagAddr;
    uint64_t outAddr;
};

struct SdmaAicpuOut {
    uint64_t sqBaseAddr;
    uint32_t posted;
    int32_t kernelRet;
    uint32_t sqDepth;
    uint32_t sqTail;
    int32_t doorbellRet;
    int32_t completionRet;
    uint32_t devId;
    uint32_t reserved;
};

#pragma pack(push, 1)
struct HybmSdmaSqeHeader {
    uint8_t type : 6;
    uint8_t l1Lock : 1;
    uint8_t l1Unlock : 1;
    uint8_t ie : 2;
    uint8_t preP : 2;
    uint8_t postP : 2;
    uint8_t wrCqe : 1;
    uint8_t reserved : 1;
    uint16_t blockDim;
    uint16_t rtStreamId;
    uint16_t taskId;
};

struct HybmSdmaMemcpySqe {
    HybmSdmaSqeHeader header;
    uint32_t res3;
    uint16_t res4;
    uint8_t kernelCredit;
    uint8_t ptrMode : 1;
    uint8_t res5 : 7;
    uint32_t opcode : 8;
    uint32_t ie2 : 1;
    uint32_t sssv : 1;
    uint32_t dssv : 1;
    uint32_t sns : 1;
    uint32_t dns : 1;
    uint32_t qos : 4;
    uint32_t sro : 1;
    uint32_t dro : 1;
    uint32_t partid : 8;
    uint32_t mpam : 1;
    uint32_t d2dOffsetFlag : 1;
    uint32_t res6 : 3;
    uint16_t srcStreamId;
    uint16_t srcSubStreamId;
    uint16_t dstStreamId;
    uint16_t dstSubStreamId;
    uint32_t length;
    uint32_t srcAddrLow;
    uint32_t srcAddrHigh;
    uint32_t dstAddrLow;
    uint32_t dstAddrHigh;
    uint32_t srcOffsetLow;
    uint32_t dstOffsetLow;
    uint16_t srcOffsetHigh;
    uint16_t dstOffsetHigh;
    uint32_t resLast[1];
};

struct HybmSdmaChannelInfo {
    uint32_t sqHead;
    uint32_t sqTail;
    uint64_t sqBase;
    uint64_t sqRegBase;
    uint32_t sqDepth;
    uint32_t sqId;
    uint32_t cqId;
    uint32_t logicCqId;
    uint64_t cqeAddr;
    uint32_t reportCqeNum;
    uint32_t streamId;
    uint32_t devId;
    uint8_t reserved[4];
};

// A5（David）SDMA SQE，与 ts_engine/hybm_task.h 的 RtDavidStarsMemcpySqeT 字段一致
struct HybmSdmaSqeHeaderDavid {
    uint8_t type : 6;
    uint8_t lock : 1;
    uint8_t unlock : 1;
    uint8_t ie : 1;
    uint8_t preP : 1;
    uint8_t postP : 1;
    uint8_t wrCqe : 1;
    uint8_t ptrMode : 1;
    uint8_t rttMode : 1;
    uint8_t headUpdate : 1;
    uint8_t reserved : 1;
    uint16_t blockDim;
    uint16_t rtStreamId;
    uint16_t taskId;
};

struct HybmSdmaStride00 {
    uint16_t dstStreamId;
    uint16_t dstSubStreamId;
    uint32_t srcAddrLow;
    uint32_t srcAddrHigh;
    uint32_t dstAddrLow;
    uint32_t dstAddrHigh;
    uint32_t lengthMove;
    uint32_t srcOffsetLow;
    uint32_t dstOffsetLow;
    uint16_t srcOffsetHigh;
    uint16_t dstOffsetHigh;
};

struct HybmSdmaMemcpySqeDavid {
    HybmSdmaSqeHeaderDavid header;
    uint32_t res1;
    uint16_t res2;
    uint8_t kernelCredit;
    uint8_t res3;
    uint32_t opcode : 8;
    uint32_t sssv : 1;
    uint32_t dssv : 1;
    uint32_t sns : 1;
    uint32_t dns : 1;
    uint32_t sro : 1;
    uint32_t dro : 1;
    uint32_t stride : 2;
    uint32_t ie2 : 1;
    uint32_t compEn : 1;
    uint32_t vaValid : 1;
    uint32_t res4 : 13;
    uint16_t sqeId;
    uint8_t mapamPartId;
    uint8_t mpamns : 1;
    uint8_t pmg : 2;
    uint8_t qos : 4;
    uint8_t d2dOffsetFlag : 1;
    uint16_t srcStreamId;
    uint16_t srcSubStreamId;
    HybmSdmaStride00 strideMode0;
};
#pragma pack(pop)

static_assert(sizeof(SdmaSegment) == HYBM_SDMA_AICPU_SEGMENT_SIZE, "SdmaSegment size mismatch");
static_assert(sizeof(SdmaAicpuParam) == HYBM_SDMA_AICPU_PARAM_SIZE, "SdmaAicpuParam size mismatch");
static_assert(sizeof(SdmaAicpuOut) == HYBM_SDMA_AICPU_OUT_SIZE, "SdmaAicpuOut size mismatch");
static_assert(sizeof(HybmSdmaSqeHeader) == 8U, "SDMA SQE header must be 8 bytes");
static_assert(sizeof(HybmSdmaMemcpySqe) == HYBM_SDMA_AICPU_SQE_SIZE, "SDMA SQE must be 64 bytes");
static_assert(sizeof(HybmSdmaMemcpySqeDavid) == HYBM_SDMA_AICPU_SQE_SIZE, "David SDMA SQE must be 64 bytes");
static_assert(offsetof(HybmSdmaMemcpySqeDavid, srcStreamId) == 24U, "David srcStreamId offset");
static_assert(offsetof(HybmSdmaMemcpySqeDavid, strideMode0) == 28U, "David strideMode0 offset");
static_assert(offsetof(HybmSdmaStride00, lengthMove) == 20U, "David lengthMove offset");
static_assert(sizeof(HybmSdmaChannelInfo) == HYBM_SDMA_AICPU_CHANNEL_SIZE, "SDMA channel must be 64 bytes");

} // namespace aicpu
} // namespace mf
} // namespace ock

extern "C" {
int32_t HybmSdmaAicpuCopy(ock::mf::aicpu::SdmaAicpuParam *param);
}

#endif // MF_HYBM_OPS_HYBM_KERNEL_HYBM_SDMA_AICPU_H
