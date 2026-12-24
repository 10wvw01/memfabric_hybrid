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
#ifndef MF_HYBRID_HYBM_HOST_SHM_SEGMENT_H
#define MF_HYBRID_HYBM_HOST_SHM_SEGMENT_H

#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "hybm_mem_segment.h"
#include "hybm_mem_common.h"

namespace ock {
namespace mf {

// Export info structure for HOST_SHM segment, independent from HybmConnBasedSegment
struct ShmExportInfo {
    uint64_t magic{DRAM_SLICE_EXPORT_INFO_MAGIC};
    uint64_t version{EXPORT_INFO_VERSION};
    uint64_t mappingOffset{0};
    uint32_t sliceIndex{0};
    uint32_t rankId{0};
    uint64_t size{0};
    MemPageTblType pageTblType{};
    MemSegType memSegType{};
    MemSegInfoExchangeType exchangeType{};
    bool useHugetlbfs{false};
    uint32_t bootIdHead{0}; // 310P SDMA 在打开本机共享文件前校验对端主机。
    uint32_t fileSlot{0};
    uint64_t inode{0};
    char padding_[UNIFIED_EXCHANGE_SEG_INFO_SIZE - 72]{};
};

static_assert(sizeof(ShmExportInfo) == UNIFIED_EXCHANGE_SEG_INFO_SIZE, "ShmExportInfo must match UNIFIED_EXCHANGE_SEG_INFO_SIZE");

class HybmHostShmSegment : public MemSegment {
public:
    explicit HybmHostShmSegment(const MemSegmentOptions &options, int eid) : MemSegment{options, eid} {}
    ~HybmHostShmSegment() override;

    bool CheckSdmaReaches(uint32_t rankId) const noexcept override;
    Result ValidateOptions() noexcept override;
    Result ReserveMemorySpace(void **address) noexcept override;
    Result UnReserveMemorySpace() noexcept override;
    Result AllocLocalMemory(uint64_t size, std::shared_ptr<MemSlice> &slice) noexcept override;
    Result Export(std::string &exInfo) noexcept override;
    Result Export(const std::shared_ptr<MemSlice> &slice, std::string &exInfo) noexcept override;
    Result Import(const std::vector<std::string> &allExInfo, void *addresses[]) noexcept override;
    Result Mmap() noexcept override;
    Result Unmap() noexcept override;
    MemSlicePtr GetMemSlice(hybm_mem_slice_t slice, bool quiet) const noexcept override;
    bool MemoryInRange(const void *begin, uint64_t size) const noexcept override;
    bool IsLocalRange(const void *begin, uint64_t size) const noexcept override;
    Result RemoveImported(const std::vector<uint32_t> &ranks) noexcept override;
    Result RegisterMemory(const void *addr, uint64_t size, std::shared_ptr<MemSlice> &slice) noexcept override;
    Result ReleaseSliceMemory(const std::shared_ptr<MemSlice> &slice) noexcept override;
    Result GetExportSliceSize(size_t &size) noexcept override;
    hybm_mem_type GetMemoryType() const noexcept override
    {
        return HYBM_MEM_TYPE_HOST;
    }

private:
    void FreeMemory() noexcept;
    std::string GetShmFilePath(uint32_t rankId) const noexcept;
    std::string GetShmFilePath(uint32_t rankId, bool useHugetlbfs, uint32_t slot) const noexcept;
    Result OpenLocalShm() noexcept;
    Result MapLocalShm() noexcept;
    Result GrowLocalShm(uint64_t end) noexcept;
    Result OpenImportedShm(const ShmExportInfo &info, int &fd) noexcept;
    Result MapImportedShm(const ShmExportInfo &info, uint64_t end) noexcept;
    Result RestoreReservation(uint8_t *base, uint64_t size) noexcept;
    Result RemapRemoteAsReserved(uint32_t rankId) noexcept;
    bool TryHugetlbfsAvailable() noexcept;

private:
    static uint64_t sUsedOffset_;

    uint8_t *globalVirtualAddress_{nullptr};
    uint64_t totalVirtualSize_{0UL};
    uint8_t *localVirtualBase_{nullptr};
    uint64_t allocatedSize_{0UL};
    uint32_t sliceCount_{0};
    std::map<uint32_t, MemSliceStatus> slices_;
    std::map<uint32_t, std::string> exportMap_;
    std::vector<ShmExportInfo> imports_;
    struct RemoteMapping {
        int fd{-1};
        uint64_t inode{0};
        // 每次追加映射都会单独登记 HVA，撤销时需要逐段删除。
        std::vector<uint64_t> ends;
    };
    std::unordered_map<uint32_t, RemoteMapping> remoteMappings_;
    uint32_t fileSlot_{0};
    uint64_t inode_{0};
    int localShmFd_{-1};
    bool useHugetlbfs_{false};
};

} // namespace mf
} // namespace ock

#endif // MF_HYBRID_HYBM_HOST_SHM_SEGMENT_H
