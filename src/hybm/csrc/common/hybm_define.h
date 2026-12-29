/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */
#ifndef MEM_FABRIC_HYBRID_HYBM_DEFINE_H
#define MEM_FABRIC_HYBRID_HYBM_DEFINE_H

#include <netinet/in.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <cstddef>
#include <vector>

#include "mf_out_logger.h"

namespace ock {
namespace mf {

constexpr uint64_t KB = 1024ULL;
constexpr uint64_t MB = KB * 1024ULL;
constexpr uint64_t GB = MB * 1024ULL;
constexpr uint64_t TB = GB * 1024ULL;

constexpr uint32_t RANK_MAX = 1024UL;
constexpr uint64_t SMALL_PAGE_SIZE = 4U * KB;

constexpr uint64_t HYBM_LARGE_PAGE_SIZE = 2UL * 1024UL * 1024UL; // 大页的size, 2M
constexpr uint64_t HYBM_DEVICE_VA_START = 0x100000000000UL;      // NPU上的地址空间起始: 16T
constexpr uint64_t HYBM_DEVICE_VA_SIZE = 0x80000000000UL;        // NPU上的地址空间范围: 8T
constexpr uint64_t SVM_END_ADDR = HYBM_DEVICE_VA_START + HYBM_DEVICE_VA_SIZE - (1UL << 30UL);
constexpr uint64_t HYBM_DEVICE_PRE_META_SIZE = 128UL;                        // 128B
constexpr uint64_t HYBM_DEVICE_GLOBAL_META_SIZE = HYBM_DEVICE_PRE_META_SIZE; // 128B
constexpr uint64_t HYBM_ENTITY_NUM_MAX = 511UL;
constexpr uint64_t HYBM_DEVICE_META_SIZE =
    HYBM_DEVICE_PRE_META_SIZE * HYBM_ENTITY_NUM_MAX + HYBM_DEVICE_GLOBAL_META_SIZE; // 64K

constexpr uint64_t HYBM_DEVICE_USER_CONTEXT_PRE_SIZE = 64UL * 1024UL; // 64K
constexpr uint64_t HYBM_DEVICE_INFO_SIZE =
    HYBM_DEVICE_USER_CONTEXT_PRE_SIZE * HYBM_ENTITY_NUM_MAX +
    HYBM_DEVICE_META_SIZE; // 元数据+用户context,总大小32M, 对齐HYBM_LARGE_PAGE_SIZE
constexpr uint64_t HYBM_DEVICE_META_ADDR = SVM_END_ADDR - HYBM_DEVICE_INFO_SIZE;
constexpr uint64_t HYBM_DEVICE_USER_CONTEXT_ADDR = HYBM_DEVICE_META_ADDR + HYBM_DEVICE_META_SIZE;
constexpr uint32_t ACL_MEMCPY_HOST_TO_HOST = 0;
constexpr uint32_t ACL_MEMCPY_HOST_TO_DEVICE = 1;
constexpr uint32_t ACL_MEMCPY_DEVICE_TO_HOST = 2;
constexpr uint32_t ACL_MEMCPY_DEVICE_TO_DEVICE = 3;
constexpr uint32_t RT_MEMCPY_DEVICE_TO_DEVICE = 3;

constexpr uint64_t HYBM_HBM_START_ADDR = HYBM_DEVICE_VA_START;
constexpr uint64_t HYBM_HBM_END_ADDR = HYBM_DEVICE_VA_START + HYBM_DEVICE_VA_SIZE;
constexpr uint64_t HYBM_GVM_MAX_POOL_SIZE = 128ULL << 40; // 128T, 910C暂时只做到128TB, 910B无此限制

// 全局 GVM 物理起点（offload + BM/SHM/Trans 共用的 128TB 常规 GVM 区起始地址）
constexpr uint64_t HYBM_GLOBAL_GVM_START_ADDR = 0x280040000000UL;    // 40T+1G,偏移1G规避底层问题
constexpr uint64_t HYBM_GLOBAL_GVM_START_ADDR_A5 = 0x340000000000UL; // 不同HDK版本差异有点大

// offload 独立 GVA/DVA 区段：常规 GVM 区的最前 2TB，与非 offload 模块(BM/SHM)物理隔离。
constexpr uint64_t HYBM_OFFLOAD_VA_SIZE = 2ULL * TB; // 2T
constexpr uint64_t HYBM_OFFLOAD_VA_START_ADDR = HYBM_GLOBAL_GVM_START_ADDR;
constexpr uint64_t HYBM_OFFLOAD_VA_END_ADDR = HYBM_GLOBAL_GVM_START_ADDR + HYBM_OFFLOAD_VA_SIZE;
constexpr uint64_t HYBM_OFFLOAD_VA_START_ADDR_A5 = HYBM_GLOBAL_GVM_START_ADDR_A5;
constexpr uint64_t HYBM_OFFLOAD_VA_END_ADDR_A5 = HYBM_GLOBAL_GVM_START_ADDR_A5 + HYBM_OFFLOAD_VA_SIZE;

// GVM 搜索起点 = offload 区段结束位置。BM/SHM/Trans 在 [GVM_START_ADDR, GVM_END) first-fit，
// 无需感知 offload 区段的存在。需要判断地址是否在整个 GVM 物理范围时使用 HYBM_GLOBAL_GVM_START_ADDR。
constexpr uint64_t HYBM_GVM_START_ADDR = HYBM_OFFLOAD_VA_END_ADDR;
constexpr uint64_t HYBM_GVM_END_ADDR = HYBM_GLOBAL_GVM_START_ADDR + HYBM_GVM_MAX_POOL_SIZE;

constexpr uint64_t HYBM_GVM_START_ADDR_A5 = HYBM_OFFLOAD_VA_END_ADDR_A5;
constexpr uint64_t HYBM_GVM_END_ADDR_A5 = HYBM_GLOBAL_GVM_START_ADDR_A5 + HYBM_GVM_MAX_POOL_SIZE;

constexpr uint64_t HYBM_56BITS_GVA_START_ADDR = 64ULL << 50; // 64P
constexpr uint64_t HYBM_56BITS_GVA_END_ADDR = 128ULL << 50;  // 128P

constexpr uint64_t HYBM_TRANS_GVA_START_ADDR = 1ULL << 60;
constexpr uint64_t HYBM_TRANS_GVA_END_ADDR = 1ULL << 61;

constexpr uint64_t ENTITY_EXPORT_INFO_MAGIC = 0xAABB1234FFFFEE00UL;
constexpr uint64_t HBM_SLICE_EXPORT_INFO_MAGIC = 0xAABB1234FFFFEE01UL;
constexpr uint64_t DRAM_SLICE_EXPORT_INFO_MAGIC = 0xAABB1234FFFFEE02UL;
constexpr uint64_t VMM_BASE_HBM_SLICE_EXPORT_INFO_MAGIC = 0xAABB1234FFFFEE03UL;
constexpr uint64_t VMM_BASE_DRAM_SLICE_EXPORT_INFO_MAGIC = 0xAABB1234FFFFEE04UL;
// trans 用户注册 slice（HBM/DRAM 共用），介质类型由块内 segmentType 字段区分
constexpr uint64_t USER_MEM_SLICE_EXPORT_INFO_MAGIC = 0xAABB1234FFFFEE05UL;
constexpr uint64_t ACL_VMM_HBM_SLICE_EXPORT_INFO_MAGIC = 0xAABB1234FFFFEE06UL;
constexpr uint64_t EXPORT_INFO_VERSION = 0x1UL;
constexpr uint32_t EXPORT_INFO_MAX_LAYER_COUNT = 8U;

constexpr uint16_t SEGMENT_TYPE_VMM = 0x1U;
constexpr uint16_t SEGMENT_TYPE_USER_DEV = 0x2U;
constexpr uint16_t SEGMENT_TYPE_USER_DRAM = 0x3U;
constexpr uint16_t SEGMENT_TYPE_DEFAULT = 0x10U;
constexpr uint16_t SEGMENT_TYPE_OFFSET = 8U;
constexpr uint16_t UNIFIED_EXCHANGE_SEG_INFO_SIZE = 192U; /* all exchange info padding to same size */

inline bool IsHbmAddr(uint64_t va)
{
    return va >= HYBM_HBM_START_ADDR && va < HYBM_HBM_END_ADDR;
}

inline bool IsDramSlice(uint64_t magic)
{
    return magic == DRAM_SLICE_EXPORT_INFO_MAGIC || magic == VMM_BASE_DRAM_SLICE_EXPORT_INFO_MAGIC;
}
inline bool IsHbmSlice(uint64_t magic)
{
    return magic == HBM_SLICE_EXPORT_INFO_MAGIC || magic == VMM_BASE_HBM_SLICE_EXPORT_INFO_MAGIC ||
           magic == ACL_VMM_HBM_SLICE_EXPORT_INFO_MAGIC;
}
inline bool IsUserSlice(uint64_t magic)
{
    return magic == USER_MEM_SLICE_EXPORT_INFO_MAGIC;
}

inline bool IsArmArch()
{
#if defined(__arm__) || defined(__aarch64__)
    return true;
#endif
    return false;
}

enum AscendSocType {
    ASCEND_UNKNOWN = 0,
    ASCEND_910B,
    ASCEND_910C,
    ASCEND_950,
    ASCEND_310P,
};

// 310P3 Duo 的 deviceId/2 是物理卡编号，INFO_TYPE_PHY_CHIP_ID 不能用于区分双 die 所在的卡。
constexpr uint32_t DIES_PER_CARD = 2U;

static inline uint32_t PhysicalCardId(uint32_t deviceId) noexcept
{
    return deviceId / DIES_PER_CARD;
}

static inline bool IsSamePhysicalCard(uint32_t devA, uint32_t devB) noexcept
{
    return PhysicalCardId(devA) == PhysicalCardId(devB);
}

enum DeviceSystemInfoType {
    INFO_TYPE_VERSION = 1,
    INFO_TYPE_PHY_CHIP_ID = 18,
    INFO_TYPE_PHY_DIE_ID,
    INFO_TYPE_SDID = 26,
    INFO_TYPE_SERVER_ID,
    INFO_TYPE_SCALE_TYPE,
    INFO_TYPE_SUPER_POD_ID,
    INFO_TYPE_ADDR_MODE,
    INFO_TYPE_MAINBOARD_ID = 39,
    INFO_TYPE_CHASSI_ID = 48,
    INFO_TYPE_SPOD_TYPE
};

struct HybmDeviceGlobalMeta {
    uint64_t entityCount;
    uint64_t reserved[15]; // total 128B, equal HYBM_DEVICE_PRE_META_SIZE
};

struct HybmDeviceMeta {
    uint32_t entityId;
    uint32_t rankId;
    uint32_t rankSize;
    uint32_t extraContextSize;
    uint64_t symmetricSize;
    uint64_t qpInfoAddress;
    uint64_t sdmaWorkSpace;
    uint64_t physSize;
    uint64_t reserved[10]; // total 128B, equal HYBM_DEVICE_PRE_META_SIZE
};
static_assert(sizeof(HybmDeviceMeta) == HYBM_DEVICE_PRE_META_SIZE, "device metadata size changed");
static_assert(offsetof(HybmDeviceMeta, qpInfoAddress) == 24, "qpInfoAddress offset changed");
static_assert(offsetof(HybmDeviceMeta, sdmaWorkSpace) == 32, "sdmaWorkSpace offset changed");
static_assert(offsetof(HybmDeviceMeta, physSize) == 40, "physSize offset changed");

typedef struct {
    std::vector<void *> localAddrs;
    std::vector<void *> globalAddrs;
    std::vector<uint64_t> counts;
} CopyDescriptor;

#ifndef LIKELY
#define LIKELY(x) (__builtin_expect(!!(x), 1) != 0)
#endif

#ifndef UNLIKELY
#define UNLIKELY(x) (__builtin_expect(!!(x), 0) != 0)
#endif

#define HYBM_API __attribute__((visibility("default")))

// BM 预检与 VMM 导出必须使用同一个物理设备号，可见设备的逻辑编号可能重排。
HYBM_API int32_t HybmGetPhysicalDeviceId() noexcept;

#define DL_LOAD_SYM(TARGET_FUNC_VAR, TARGET_FUNC_TYPE, FILE_HANDLE, SYMBOL_NAME)                        \
    do {                                                                                                \
        TARGET_FUNC_VAR = (TARGET_FUNC_TYPE)dlsym(FILE_HANDLE, SYMBOL_NAME);                            \
        if ((TARGET_FUNC_VAR) == nullptr) {                                                             \
            BM_LOG_ERROR("Failed to call dlsym to load " << (SYMBOL_NAME) << ", error: " << dlerror()); \
            dlclose(FILE_HANDLE);                                                                       \
            FILE_HANDLE = nullptr;                                                                      \
            return BM_DL_FUNCTION_FAILED;                                                               \
        }                                                                                               \
    } while (0)

#define DL_LOAD_SYM_OPTIONAL(TARGET_FUNC_VAR, TARGET_FUNC_TYPE, FILE_HANDLE, SYMBOL_NAME)               \
    do {                                                                                                \
        TARGET_FUNC_VAR = (TARGET_FUNC_TYPE)dlsym(FILE_HANDLE, SYMBOL_NAME);                            \
        if ((TARGET_FUNC_VAR) == nullptr) {                                                             \
            BM_LOG_WARN("Unable to call dlsym to load " << (SYMBOL_NAME) << ", reason: " << dlerror()); \
        }                                                                                               \
    } while (0)

// Provider capabilities accept both SDK naming conventions without failing legacy initialization.
#define DL_LOAD_SYM_ALT_OPTIONAL(TARGET, TYPE, HANDLE, NAME, ALIAS) \
    do {                                                            \
        TARGET = reinterpret_cast<TYPE>(dlsym(HANDLE, NAME));       \
        if (TARGET == nullptr) {                                    \
            DL_LOAD_SYM_OPTIONAL(TARGET, TYPE, HANDLE, ALIAS);      \
        }                                                           \
    } while (0)

#define DL_LOAD_SYM_ALT(TARGET_FUNC_VAR, TARGET_FUNC_TYPE, FILE_HANDLE, SYMBOL_NAME, SYMBOL_NAME_ALT) \
    do {                                                                                              \
        TARGET_FUNC_VAR = (TARGET_FUNC_TYPE)dlsym(FILE_HANDLE, SYMBOL_NAME);                          \
        if ((TARGET_FUNC_VAR) != nullptr) {                                                           \
            BM_LOG_DEBUG("Loaded symbol " << (SYMBOL_NAME) << " successfully");                       \
            break;                                                                                    \
        }                                                                                             \
        TARGET_FUNC_VAR = (TARGET_FUNC_TYPE)dlsym(FILE_HANDLE, SYMBOL_NAME_ALT);                      \
        if ((TARGET_FUNC_VAR) != nullptr) {                                                           \
            BM_LOG_DEBUG("Loaded symbol " << (SYMBOL_NAME_ALT) << " successfully");                   \
            break;                                                                                    \
        }                                                                                             \
        BM_LOG_ERROR("Failed to call dlsym to load " << (SYMBOL_NAME) << " or " << (SYMBOL_NAME_ALT)  \
                                                     << ", error: " << dlerror());                    \
        dlclose(FILE_HANDLE);                                                                         \
        FILE_HANDLE = nullptr;                                                                        \
        return BM_DL_FUNCTION_FAILED;                                                                 \
    } while (0)

enum HybmGvaVersion : uint32_t { HYBM_GVA_V4 = 3, HYBM_GVA_UNKNOWN };

HYBM_API bool HybmIsHostProviderSlice(const void *data, size_t size);

} // namespace mf
} // namespace ock

#endif // MEM_FABRIC_HYBRID_HYBM_DEFINE_H
