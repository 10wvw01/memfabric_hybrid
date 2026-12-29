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
#include "hybm_vmm_based_segment.h"

#include <bitset>
#include <cstdint>
#include <exception>
#include <thread>

#include "vendor/vendor_api.h"
#include "hybm_ex_info_transfer.h"
#include "hybm_types.h"
#include "hybm_va_manager.h"
#include "hybm_numa_util.h"
#include "hybm_gva.h"

using namespace ock::mf;

HybmVmmBasedSegment::~HybmVmmBasedSegment()
{
    if (globalVirtualAddress_ == nullptr && localVirtualAddress_ == nullptr && slices_.empty()) {
        return;
    }

    auto ret = UnReserveMemorySpace();
    if (ret != BM_OK) {
        BM_LOG_WARN("Destructor unable to cleanup, ret:" << ret
                                                         << " gva:" << reinterpret_cast<void *>(globalVirtualAddress_)
                                                         << " va:" << reinterpret_cast<void *>(localVirtualAddress_));
    }
}

Result HybmVmmBasedSegment::ValidateOptions() noexcept
{
    auto checkAlignment = [&](uint64_t size, uint64_t align) -> bool {
        if (size == 0 || (align != 0 && size % align) != 0) {
            return false;
        }
        return true;
    };
    uint64_t align = (options_.segType == HYBM_MST_DRAM) ? GB : HYBM_LARGE_PAGE_SIZE;
    if (options_.size != 0 && !checkAlignment(options_.size, align)) {
        BM_LOG_ERROR("Invalid options segType:" << options_.segType << " size:" << options_.size
                                                << " must algin:" << align);
        return BM_INVALID_PARAM;
    }
    /* 310P ACL 路径不走 A5 fabric GVA 的 GB 粒度路由, 物理分配粒度即 2MB 大页 */
    const uint64_t maxAlign = Is310PPath() ? HYBM_LARGE_PAGE_SIZE : GB;
    if (!checkAlignment(options_.maxSize, maxAlign)) {
        BM_LOG_ERROR("Invalid options segType:" << options_.segType << " max size:" << options_.maxSize
                                                << " must align:" << maxAlign);
        return BM_INVALID_PARAM;
    }

    if (UINT64_MAX / options_.maxSize < options_.rankCnt) {
        BM_LOG_ERROR("Validate options error rankCnt(" << options_.rankCnt << ") size(" << options_.maxSize);
        return BM_INVALID_PARAM;
    }

    uint64_t vaUpperLimit =
        (options_.scene == HYBM_SCENE_OFFLOAD) ? HYBM_OFFLOAD_VA_SIZE : (HYBM_GVM_MAX_POOL_SIZE - HYBM_OFFLOAD_VA_SIZE);
    if (options_.maxSize * options_.rankCnt > vaUpperLimit && !options_.enable56BitsGva) {
        BM_LOG_ERROR("Memory pool size > limit. maxSize:" << options_.maxSize << ", rankCnt:" << options_.rankCnt
                                                          << ", limit:" << vaUpperLimit
                                                          << ", scene:" << options_.scene);
        return BM_INVALID_PARAM;
    }
    return BM_OK;
}

Result HybmVmmBasedSegment::ReserveMemorySpace(void **address) noexcept
{
    BM_ASSERT_LOG_AND_RETURN(ValidateOptions() == BM_OK, "Failed to validate options.", BM_INVALID_PARAM);
    BM_ASSERT_LOG_AND_RETURN(globalVirtualAddress_ == nullptr, "Already prepare virtual memory.", BM_NOT_INITIALIZED);
    BM_ASSERT_LOG_AND_RETURN(address != nullptr, "address is nullptr", BM_INVALID_PARAM);
    BM_ASSERT_LOG_AND_RETURN(options_.rankId < options_.rankCnt,
                             "rank(" << options_.rankId << ") but total " << options_.rankCnt, BM_INVALID_PARAM);

    void *base = nullptr;
    totalVirtualSize_ = options_.rankCnt * options_.maxSize;
    auto totalLvaSize = options_.enable56BitsGva ? options_.maxSize : totalVirtualSize_;
    auto mem_type = options_.segType == HYBM_MST_HBM ? HYBM_MEM_TYPE_DEVICE : HYBM_MEM_TYPE_HOST;
    if (Is310PPath()) {
        // Keep small logical pools usable with the driver's GiB remote reservation granularity.
        totalLvaSize = ((totalLvaSize + GB - 1) / GB) * GB;
    }
    auto gvaInfo = HybmVaManager::GetInstance().AllocReserveGva(
        {totalVirtualSize_, totalLvaSize, mem_type, options_.enable56BitsGva, options_.scene, requestedAddress_});
    BM_ASSERT_LOG_AND_RETURN(gvaInfo.va[HVM_GVA] > 0, "gvaInfo.va[HVM_GVA] = " << gvaInfo.va[HVM_GVA], BM_ERROR);
    uint64_t flag = MEM_RSV_TYPE_REMOTE_MAP;
    auto ret =
        DlHalApi::HalMemAddressReserve(&base, totalLvaSize, 0, reinterpret_cast<void *>(gvaInfo.va[HVM_DVA]), flag);
    if (ret != 0 || base != reinterpret_cast<void *>(gvaInfo.va[HVM_DVA])) {
        BM_LOG_ERROR("prepare virtual memory size(" << totalVirtualSize_ << ") failed. ret: " << ret);
        if (ret == 0 && base != nullptr) {
            (void)DlHalApi::HalMemAddressFree(base);
        }
        HybmVaManager::GetInstance().FreeReserveGva(gvaInfo.va[HVM_GVA]);
        return BM_MALLOC_FAILED;
    }
    globalVirtualAddress_ = reinterpret_cast<uint8_t *>(gvaInfo.va[HVM_GVA]);
    localVirtualAddress_ = (uint8_t *)reinterpret_cast<void *>(gvaInfo.va[HVM_DVA]);
    allocatedSize_ = 0UL;
    sliceCount_ = 0;
    *address = globalVirtualAddress_;
    reservedLva_.push_back(localVirtualAddress_);
    return BM_OK;
}

Result HybmVmmBasedSegment::UnReserveMemorySpace() noexcept
{
    BM_LOG_INFO("UnReserveMemorySpace gva:" << reinterpret_cast<void *>(globalVirtualAddress_)
                                            << ", va:" << reinterpret_cast<void *>(localVirtualAddress_));
    Unmap();

    while (!slices_.empty()) {
        auto slice = slices_.begin()->second.slice;
        auto ret = ReleaseSliceMemory(slice);
        if (ret != BM_OK) {
            BM_LOG_WARN("Unable to ReleaseSliceMemory during unreserve, ret:" << ret << " slice:" << slice);
        }
    }
    while (!registerSlices_.empty()) {
        auto slice = registerSlices_.begin()->second.first.slice;
        ReleaseSliceMemory(slice);
    }

    for (auto lva : reservedLva_) {
        HybmVaManager::GetInstance().FreeReserveLva((uintptr_t)lva, HVM_DVA);
        auto freeRet = DlHalApi::HalMemAddressFree(lva);
        BM_LOG_INFO("free reserved address va:" << lva << " return:" << freeRet);
        if (freeRet != BM_OK) {
            BM_LOG_WARN("Unable to free reserved VA, ret:" << freeRet
                                                           << " gva:" << static_cast<void *>(globalVirtualAddress_)
                                                           << " va:" << static_cast<void *>(lva));
        }
    }
    if (globalVirtualAddress_ != nullptr) {
        HybmVaManager::GetInstance().FreeReserveGva((uintptr_t)globalVirtualAddress_);
    }
    localVirtualAddress_ = nullptr;
    globalVirtualAddress_ = nullptr;
    totalVirtualSize_ = 0UL;
    allocatedSize_ = 0UL;
    reservedLva_.clear();
    return BM_OK;
}

Result HybmVmmBasedSegment::HalMemCreateAdapterFromHost(size_t size, drv_mem_handle_t **handle, drv_mem_prop prop)
{
    Result ret = BM_ERROR;
    if (VendorApi::Api()->GetSocName() == AscendSocType::ASCEND_950 || (options_.flags & HYBM_FLAG_UNRESTRICTED_MEM)) {
        prop = {MEM_HOST_SIDE, 0, 0, MEM_HUGE_PAGE_TYPE, MEM_DDR_TYPE, 0};
        auto start = std::chrono::high_resolution_clock::now();
        ret = DlHalApi::HalMemCreate(handle, size, &prop, 0);
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        BM_LOG_INFO("Try HalMemCreate ret:" << ret << " dev:" << prop.devid << " spend time:" << duration.count()
                                            << " size:" << size);
    } else {
        const auto bindInfo = HybmNumaUtil::GetNumaBindPolicyInfo(options_.flags);
        if (!bindInfo.valid) {
            BM_LOG_ERROR("Failed to get numa from flag:" << (std::bitset<UINT32_WIDTH>(options_.flags))
                                                         << " start index:" << HYBM_BIND_NUMA_FLAG_INDEX
                                                         << " flag len:" << HYBM_BIND_NUMA_FLAG_LEN);
            return BM_INVALID_PARAM;
        }
        if (bindInfo.policy == NumaBindPolicy::AUTO) {
            prop.side = MEM_HOST_SIDE;
            prop.devid = 0;
        } else if (bindInfo.policy == NumaBindPolicy::MANUAL) {
            prop.devid = bindInfo.numaIndex;
        } else {
            prop.devid = -1;
        }
        auto start = std::chrono::high_resolution_clock::now();
        ret = DlHalApi::HalMemCreate(handle, size, &prop, 0);
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        BM_LOG_INFO("Try HalMemCreate ret:" << ret << " numa:" << prop.devid << " spend time:" << duration.count()
                                            << " size:" << size);
    }
    return ret;
}

Result HybmVmmBasedSegment::MallocFromHost(size_t size, uint32_t devId, drv_mem_handle_t **handle) noexcept
{
    drv_mem_prop prop{};
    prop = {MEM_HOST_NUMA_SIDE, devId, 0, MEM_GIANT_PAGE_TYPE, MEM_P2P_DDR_TYPE, 0};
    size_t granularity = 0;
    if (VendorApi::Api()->GetSocName() == AscendSocType::ASCEND_950 || // A5当前仅支持huge page
        DlHalApi::HalMemGetAllocationGranularity(&prop, MEM_ALLOC_GRANULARITY_RECOMMENDED, &granularity) != 0) {
        prop.pg_type = MEM_HUGE_PAGE_TYPE;
        BM_LOG_INFO("Not support giant page size change use huge page, memType:" << prop.mem_type);
    }
    int32_t ret = HalMemCreateAdapterFromHost(size, handle, prop);
    if (ret == HAL_OUT_OF_MEMORY_ERROR && prop.pg_type == MEM_GIANT_PAGE_TYPE) {
        BM_LOG_WARN("Try HalMemCreate use 1GB page not successful, ret:" << ret << ", than try 2MB page");
        prop.pg_type = MEM_HUGE_PAGE_TYPE;
        ret = HalMemCreateAdapterFromHost(size, handle, prop);
    }
    if (ret != BM_OK) {
        BM_LOG_ERROR("Try HalMemCreate failed ret:" << ret << " device:" << prop.devid << " spend time:"
                                                    << " size:" << size);
    }
    return ret;
}

Result HybmVmmBasedSegment::MallocFromDevice(size_t size, uint32_t devId, drv_mem_handle_t **handle,
                                             bool *sameCardOnly) noexcept
{
    // 普通设备DDR可在同卡双die间共享，包含跨卡访问的多rank设备池须保留P2P_DDR。
    const bool allowDdrFallback = options_.rankCnt <= 2;
    auto ret = CreateHalMemory(devId, size, handle, allowDdrFallback, sameCardOnly);
    if (Is310PPath() && !allowDdrFallback && ret == HAL_OUT_OF_MEMORY_ERROR) {
        BM_LOG_ERROR("310P BM设备池P2P_DDR内存不足，超过2个rank不支持回退普通设备DDR rank:"
                     << options_.rankId << " rankCnt:" << options_.rankCnt << " device:" << devId << " size:" << size
                     << " ret:" << ret);
    }
    return ret;
}

Result HybmVmmBasedSegment::MallocEmptySlice(MemSlicePtr &slice) noexcept
{
    auto localVirtualBase = localVirtualAddress_ + (options_.enable56BitsGva ? 0 : options_.maxSize * options_.rankId);
    auto globalVirtualBase = globalVirtualAddress_ + options_.maxSize * options_.rankId;
    auto allocAddr = reinterpret_cast<uint64_t>(localVirtualBase + allocatedSize_);
    auto gva = reinterpret_cast<uint64_t>(globalVirtualBase + allocatedSize_);
    auto memType = options_.segType == HYBM_MST_HBM ? HYBM_MEM_TYPE_DEVICE : HYBM_MEM_TYPE_HOST;
    slice = std::make_shared<MemSlice>(sliceCount_++, memType, MEM_PT_TYPE_GVM, gva, allocAddr, 0);
    slices_.emplace(slice->index_, MemSliceStatus(slice, nullptr));

    HostSdmaExportInfo info;
    std::string exInfo;
    info.devicePhyId = devicePhyId_;
    info.magic = (options_.segType == HYBM_MST_DRAM) ? VMM_BASE_DRAM_SLICE_EXPORT_INFO_MAGIC
                                                     : VMM_BASE_HBM_SLICE_EXPORT_INFO_MAGIC;
    info.version = EXPORT_INFO_VERSION;
    info.gva = slice->vAddress_;
    info.deviceVa = slice->vAddress_;
    info.sliceIndex = static_cast<uint32_t>(slice->index_);
    info.rankId = options_.rankId;
    info.size = slice->size_;
    info.sdid = sdid_;
    info.serverId = serverId_;
    info.superPodId = superPodId_;
    auto ret = LiteralExInfoTranslater<HostSdmaExportInfo>{}.Serialize(info, exInfo);
    if (ret != BM_OK) {
        BM_LOG_ERROR("export info failed: " << ret);
        return BM_ERROR;
    }
    BM_LOG_TRACE("Success to export vmm segment info rank:"
                 << info.rankId << " superPodId:" << info.superPodId << " serverId:" << info.serverId
                 << " devId:" << info.devicePhyId << " segType:" << options_.segType << " size:" << info.size);
    exportMap_[slice->index_] = exInfo;
    return BM_OK;
}

Result HybmVmmBasedSegment::AllocLocalMemory(uint64_t size, MemSlicePtr &slice) noexcept
{
    if ((size % HYBM_LARGE_PAGE_SIZE) != 0UL || size + allocatedSize_ > options_.maxSize) {
        BM_LOG_ERROR("invalid allocate memory size : " << size << ", now used " << allocatedSize_ << " of "
                                                       << options_.maxSize);
        return BM_INVALID_PARAM;
    }

    BM_ASSERT_LOG_AND_RETURN(localVirtualAddress_ != nullptr, "localVirtualAddress_ is nullptr", BM_NOT_INITIALIZED);
    if (size == 0) {
        return MallocEmptySlice(slice);
    }
    auto localVirtualBase = localVirtualAddress_ + (options_.enable56BitsGva ? 0 : options_.maxSize * options_.rankId);
    auto globalVirtualBase = globalVirtualAddress_ + options_.maxSize * options_.rankId;
    auto allocAddr = reinterpret_cast<uint64_t>(localVirtualBase + allocatedSize_);
    auto gva = reinterpret_cast<uint64_t>(globalVirtualBase + allocatedSize_);
    drv_mem_handle_t *handle = nullptr;
    Result ret = BM_OK;
    bool sameCardOnly = false;
    switch (options_.segType) {
        case HYBM_MST_HBM:
            ret = MallocFromDevice(size, logicDeviceId_, &handle, &sameCardOnly);
            break;
        case HYBM_MST_DRAM:
            ret = MallocFromHost(size, logicDeviceId_, &handle);
            break;
        default:
            BM_LOG_ERROR("invalid seg type: " << options_.segType);
            return BM_INVALID_PARAM;
    }
    BM_VALIDATE_RETURN(ret == BM_OK,
                       "MallocFromDevice failed: " << ret << " segType:" << options_.segType
                                                   << " devId:" << logicDeviceId_ << " size:" << size,
                       BM_DL_FUNCTION_FAILED);

    allocatedSize_ += size;
    auto memType = options_.segType == HYBM_MST_HBM ? HYBM_MEM_TYPE_DEVICE : HYBM_MEM_TYPE_HOST;
    slice = std::make_shared<MemSlice>(sliceCount_++, memType, MEM_PT_TYPE_GVM, gva, allocAddr, size);
    BM_ASSERT_LOG_AND_RETURN(slice != nullptr, "slice is nullptr", BM_MALLOC_FAILED);
    slices_.emplace(slice->index_, MemSliceStatus(slice, reinterpret_cast<void *>(handle)));
    slices_.at(slice->index_).sameCardOnly = sameCardOnly;
    auto type = options_.segType == HYBM_MST_HBM ? HYBM_MEM_TYPE_DEVICE : HYBM_MEM_TYPE_HOST;
    ret = HybmVaManager::GetInstance().AddVaInfo({gva, slice->vAddress_, slice->vAddress_, size, type});
    if (ret != 0) {
        BM_LOG_ERROR("AddVaInfo failed, size: " << size << " ret: " << ret);
        ReleaseHandle(handle);
        slices_.erase(slice->index_);
        return ret;
    }

    if ((options_.flags & HYBM_FLAG_DRAM_MAP_HOST_VA) == 0) {
        ret = MapMemByImport(slice, allocAddr, size, handle);
    } else {
        ret = MapMemBySetAccess(slice, allocAddr, size, handle);
    }
    BM_ASSERT_LOG_AND_RETURN(ret == BM_OK, "Map mem failed:" << ret, ret);
    BM_LOG_INFO("Alloc mem success, type:" << memType << " addr:" << VaToInfo(allocAddr) << " size:" << size
                                           << " flag:" << options_.flags);
    return BM_OK;
}

Result HybmVmmBasedSegment::MapMemByImport(const MemSlicePtr &slice, uint64_t allocAddr, uint64_t size,
                                           drv_mem_handle_t *handle) noexcept
{
    Result ret = BM_OK;
    MemShareHandle sHandle = {};
    drv_mem_handle_t *dHandle = handle;
    ret = ExportInner(slice, sHandle);
    if (ret != BM_OK) {
        BM_LOG_ERROR("export failed: " << ret);
        ReleaseHandle(handle);
        slices_.erase(slice->index_);
        return BM_ERROR;
    }

    if (options_.segType == HYBM_MST_DRAM && options_.shared && !Is310PPath()) {
        ret = DlHalApi::HalMemImport(MEM_HANDLE_TYPE_FABRIC, &sHandle, logicDeviceId_, &dHandle);
        BM_VALIDATE_RETURN(ret == BM_OK, "HalMemImport memory failed:" << ret, BM_ERROR);
    }

    ret = DlHalApi::HalMemMap(reinterpret_cast<void *>(allocAddr), size, 0, dHandle, 0);
    if (ret != BM_OK) {
        BM_LOG_ERROR("MapMem failed, ret: " << ret << " addr: 0x" << std::hex << allocAddr << " size: " << size
                                            << " segType: " << options_.segType);
        ReleaseHandle(dHandle);
        slices_.erase(slice->index_);
        return BM_DL_FUNCTION_FAILED;
    }
    return BM_OK;
}

Result HybmVmmBasedSegment::MapMemBySetAccess(const MemSlicePtr &slice, uint64_t allocAddr, uint64_t size,
                                              drv_mem_handle_t *handle) noexcept
{
    drv_mem_handle_t *dHandle = handle;
    Result ret = DlHalApi::HalMemMap(reinterpret_cast<void *>(allocAddr), size, 0, dHandle, 0);
    if (ret != BM_OK) {
        BM_LOG_ERROR("HalMemMap failed, ret: " << ret << " addr: 0x" << std::hex << allocAddr << " size: " << size
                                               << " segType: " << options_.segType);
        DlHalApi::HalMemRelease(dHandle);
        slices_.erase(slice->index_);
        return BM_DL_FUNCTION_FAILED;
    }

    if (options_.segType == HYBM_MST_DRAM && options_.shared) {
        struct drv_mem_access_desc desc[1] = {};
        desc[0].location.side = MEM_DEV_SIDE;
        desc[0].location.id = logicDeviceId_;
        desc[0].type = MEM_ACCESS_TYPE_READWRITE;
        ret = DlHalApi::HalMemSetAccess(reinterpret_cast<void *>(allocAddr), size, desc, 1);
        if (ret != BM_OK) {
            BM_LOG_ERROR("HalMemSetAccess failed:" << ret << " rankId:" << options_.rankId << " deviceId:"
                                                   << logicDeviceId_ << " addr:" << allocAddr << " size:" << size);
            DlHalApi::HalMemRelease(dHandle);
            slices_.erase(slice->index_);
            return BM_DL_FUNCTION_FAILED;
        }
    }

    MemShareHandle sHandle = {};
    ret = ExportInner(slice, sHandle);
    if (ret != BM_OK) {
        BM_LOG_ERROR("export failed:" << ret << " rankId:" << options_.rankId << " sliceIndex:" << slice->index_);
        DlHalApi::HalMemRelease(handle);
        slices_.erase(slice->index_);
        return BM_ERROR;
    }
    return BM_OK;
}

Result HybmVmmBasedSegment::RegisterMemory(const void *addr, uint64_t size, MemSlicePtr &slice) noexcept
{
    auto ret = RegisterMemCommon(addr, size, slice);
    BM_ASSERT_LOG_AND_RETURN(ret == BM_OK, "ret = " << ret, ret);

    registerSlices_.emplace(slice->index_, std::make_pair(slice, reinterpret_cast<uint64_t>(addr)));
    BM_LOG_INFO("HybmVmmBasedSegment: RegisterMemory success, size: " << size << " addr: " << VaToInfo(addr));
    return BM_OK;
}

Result HybmVmmBasedSegment::ReleaseSliceMemory(const MemSlicePtr &slice) noexcept
{
    BM_VALIDATE_RETURN(slice != nullptr, "input slice is nullptr", BM_INVALID_PARAM);

    auto pos = slices_.find(slice->index_);
    if (pos != slices_.end()) {
        if (pos->second.slice != slice) {
            BM_LOG_ERROR("input slice(magic:" << std::hex << slice->magic_ << ") not match.");
            return BM_INVALID_PARAM;
        }
        auto res = DlHalApi::HalMemUnmap(reinterpret_cast<void *>(slice->vAddress_));
        BM_LOG_INFO("unmap slice(idx:" << slice->index_ << "), size: " << slice->size_ << " return:" << res);

        ReleaseHandle(reinterpret_cast<drv_mem_handle_t *>(pos->second.handle));
        BM_LOG_INFO("release slice(idx:" << slice->index_ << "), size: " << slice->size_);
        HybmVaManager::GetInstance().RemoveOneVaInfo(slice->vAddress_, HVM_DVA);

        slices_.erase(pos);
        return BM_OK;
    }
    auto registerPos = registerSlices_.find(slice->index_);
    if (registerPos != registerSlices_.end()) {
        if (registerPos->second.first.slice != slice) {
            BM_LOG_ERROR("input slice(magic:" << std::hex << slice->magic_ << ") not match.");
            return BM_INVALID_PARAM;
        }
        uint64_t realAddr = registerPos->second.second;
        bool isDevice = slice->GetMemoryType() == HYBM_MEM_TYPE_DEVICE;
        constexpr auto deviceTransportMask = HYBM_DOP_TYPE_DEVICE_TRANSPORT_MASK;
        if (!isDevice && (options_.dataOpType & deviceTransportMask) != 0U) {
            auto ret =
                DlHalApi::HalHostUnregisterEx(reinterpret_cast<void *>(realAddr), logicDeviceId_, HOST_MEM_MAP_DEV);
            BM_LOG_INFO("unregister slice(idx:" << slice->index_ << "), size: " << slice->size_ << " return:" << ret);
        }
        HybmVaManager::GetInstance().RemoveOneVaInfo(slice->vAddress_, HVM_HVA);
        registerSlices_.erase(registerPos);
        return BM_OK;
    }

    BM_LOG_ERROR("input slice(idx:" << slice->index_ << ") not exist.");
    return BM_INVALID_PARAM;
}

Result HybmVmmBasedSegment::Export(std::string &exInfo) noexcept
{
    return BM_OK;
}

Result HybmVmmBasedSegment::ExportInner(const MemSlicePtr &slice, MemShareHandle &sHandle) noexcept
{
    auto [gvaInfo, stat] = HybmVaManager::GetInstance().FindAllocByVa(slice->vAddress_, HVM_DVA);
    if (!stat) {
        BM_LOG_ERROR("input device va(" << slice->vAddress_ << ") not match.");
        return BM_INVALID_PARAM;
    }

    HostSdmaExportInfo info;
    std::string exInfo;
    auto pos = slices_.find(slice->index_);
    Result ret = BM_OK;

    if (Is310PPath()) {
        uint64_t shareable = 0U;
        ret = DlHalApi::HalMemExportToShareableHandle(reinterpret_cast<drv_mem_handle_t *>(pos->second.handle), &shareable);
        BM_VALIDATE_RETURN(ret == BM_OK, "HAL export failed, rank:" << options_.rankId << " ret:" << ret,
                           BM_DL_FUNCTION_FAILED);
        ShareHandleAttr attr{SHR_HANDLE_NO_WLIST_ENABLE, {0}};
        ret = DlHalApi::HalMemShareHandleSetAttribute(shareable, SHR_HANDLE_ATTR_NO_WLIST_IN_SERVER, attr);
        BM_VALIDATE_RETURN(ret == BM_OK, "HAL handle attribute failed, rank:" << options_.rankId << " ret:" << ret,
                           BM_DL_FUNCTION_FAILED);
        Share310PInfo shared{shareable, Share310PInfo{}.magic, pos->second.sameCardOnly ? 1U : 0U};
        memcpy(info.shareHandle.share_info, &shared, sizeof(shared));
    } else {
        ret = DlHalApi::HalMemExport(reinterpret_cast<drv_mem_handle_t *>(pos->second.handle), MEM_HANDLE_TYPE_FABRIC,
                                     0, &info.shareHandle);
        if (ret != BM_OK) {
            BM_LOG_ERROR("HalMemExport failed, ret: " << ret << " sliceIdx: " << slice->index_ << " va: 0x"
                                                       << std::hex << slice->vAddress_ << " size: " << slice->size_);
            return BM_DL_FUNCTION_FAILED;
        }
        HybmVaManager::GetInstance().AddHandle((void *)(slice->vAddress_), ToShareInfo(info.shareHandle));

        uint64_t shareable = 0U;
        uint32_t sId;
        ret = DlHalApi::HalMemTransShareableHandle(MEM_HANDLE_TYPE_FABRIC, &info.shareHandle, &sId, &shareable);
        BM_VALIDATE_RETURN(ret == BM_OK, "HalMemTransShareableHandle failed:" << ret, BM_ERROR);
        struct ShareHandleAttr attr = {.enableFlag = SHR_HANDLE_NO_WLIST_ENABLE, .rsv = {0}};
        ret = DlHalApi::HalMemShareHandleSetAttribute(shareable, SHR_HANDLE_ATTR_NO_WLIST_IN_SERVER, attr);
        BM_VALIDATE_RETURN(ret == BM_OK, "HalMemShareHandleSetAttribute failed:" << ret, BM_ERROR);
    }

    info.devicePhyId = devicePhyId_;
    info.magic = (options_.segType == HYBM_MST_DRAM) ? VMM_BASE_DRAM_SLICE_EXPORT_INFO_MAGIC
                                                     : VMM_BASE_HBM_SLICE_EXPORT_INFO_MAGIC;
    info.version = EXPORT_INFO_VERSION;
    info.gva = gvaInfo.base.va[HVM_GVA];
    info.deviceVa = gvaInfo.base.va[HVM_DVA];
    info.sliceIndex = static_cast<uint32_t>(slice->index_);
    info.rankId = options_.rankId;
    info.size = slice->size_;
    info.sdid = sdid_;
    info.serverId = serverId_;
    info.superPodId = superPodId_;
    ret = LiteralExInfoTranslater<HostSdmaExportInfo>{}.Serialize(info, exInfo);
    if (ret != BM_OK) {
        BM_LOG_ERROR("export info failed: " << ret);
        return BM_ERROR;
    }

    BM_LOG_TRACE("Success to export vmm segment info rank:"
                 << info.rankId << " superPodId:" << info.superPodId << " serverId:" << info.serverId
                 << " devId:" << info.devicePhyId << " segType:" << options_.segType << " size:" << info.size);
    exportMap_[slice->index_] = exInfo;
    sHandle = info.shareHandle;
    return BM_OK;
}

Result HybmVmmBasedSegment::Export(const MemSlicePtr &slice, std::string &exInfo) noexcept
{
    BM_ASSERT_LOG_AND_RETURN(slice != nullptr, "slice is nullptr", BM_INVALID_PARAM);
    auto pos = slices_.find(slice->index_);
    BM_VALIDATE_RETURN(pos != slices_.end(), "input slice(idx:" << slice->index_ << ") not exist.", BM_INVALID_PARAM);
    BM_VALIDATE_RETURN(pos->second.slice == slice, "input slice(magic:" << std::hex << slice->magic_ << ") not match.",
                       BM_INVALID_PARAM);

    auto exp = exportMap_.find(slice->index_);
    if (exp != exportMap_.end()) {
        exInfo = exp->second;
        return BM_OK;
    } else {
        return BM_ERROR;
    }
}

Result HybmVmmBasedSegment::GetExportSliceSize(size_t &size) noexcept
{
    size = sizeof(HostSdmaExportInfo);
    return BM_OK;
}

Result HybmVmmBasedSegment::Collect310PRankDevice(const HostSdmaExportInfo &info,
                                                  std::map<uint32_t, uint32_t> &rankDevices) const noexcept
{
    if (!CanLocalHostReaches(info.superPodId, info.serverId, info.devicePhyId)) {
        BM_LOG_ERROR("310P设备池要求同一主机 rank:" << options_.rankId << " peer_rank:" << info.rankId
                                                    << " peer_phy:" << info.devicePhyId);
        return BM_NOT_SUPPORTED;
    }
    if ((options_.rankCnt == 2 || options_.rankCnt == 4) && info.rankId >= options_.rankCnt) {
        BM_LOG_ERROR("310P设备池rank超出范围 rank:" << info.rankId << " rankCnt:" << options_.rankCnt);
        return BM_INVALID_PARAM;
    }
    auto [pos, inserted] = rankDevices.emplace(info.rankId, info.devicePhyId);
    if (!inserted && pos->second != info.devicePhyId) {
        BM_LOG_ERROR("310P同一rank的设备描述不一致 rank:" << info.rankId << " previous_phy:" << pos->second
                                                          << " peer_phy:" << info.devicePhyId);
        return BM_NOT_SUPPORTED;
    }
    return BM_OK;
}

Result HybmVmmBasedSegment::Validate310PTopology(const std::map<uint32_t, uint32_t> &rankDevices) const noexcept
{
    if (options_.rankCnt != 2 && options_.rankCnt != 4) {
        return BM_OK;
    }
    std::set<uint32_t> devices;
    std::map<uint32_t, uint32_t> cardRanks;
    for (const auto &[rank, device] : rankDevices) {
        if (!devices.insert(device).second) {
            BM_LOG_ERROR("310P不同rank要求不同die rank:" << rank << " devicePhyId:" << device);
            return BM_NOT_SUPPORTED;
        }
        ++cardRanks[PhysicalCardId(device)];
    }
    // 增量导入允许暂时缺少rank，完整组必须由每卡两个不同die组成。
    const auto expectedCards = options_.rankCnt / 2;
    if (cardRanks.size() > expectedCards ||
        (rankDevices.size() == options_.rankCnt && cardRanks.size() != expectedCards)) {
        BM_LOG_ERROR("310P BM要求TP2使用同卡两个die，TP4使用两张卡且每卡两个die rankCnt:"
                     << options_.rankCnt << " ranks:" << rankDevices.size() << " cards:" << cardRanks.size()
                     << " local_phy:" << devicePhyId_);
        return BM_NOT_SUPPORTED;
    }
    return BM_OK;
}

Result HybmVmmBasedSegment::Validate310PSharing(const std::vector<std::string> &allExInfo) const noexcept
{
    if (!Is310PPath() || !options_.shared || options_.segType != HYBM_MST_HBM) {
        return BM_OK;
    }
    bool sameCardOnly = false;
    bool crossCard = !p2pLeases_.empty();
    std::map<uint32_t, uint32_t> rankDevices{{options_.rankId, static_cast<uint32_t>(devicePhyId_)}};
    for (const auto &slice : slices_) {
        sameCardOnly = sameCardOnly || slice.second.sameCardOnly;
    }
    auto collect = [&](const HostSdmaExportInfo &info) {
        if (info.magic != VMM_BASE_HBM_SLICE_EXPORT_INFO_MAGIC) {
            return BM_OK;
        }
        auto ret = Collect310PRankDevice(info, rankDevices);
        if (ret != BM_OK || info.size == 0) {
            return ret;
        }
        Share310PInfo shared{};
        std::memcpy(&shared, info.shareHandle.share_info, sizeof(shared));
        sameCardOnly = sameCardOnly || shared.magic != Share310PInfo{}.magic || shared.sameCardOnly != 0U;
        crossCard = crossCard || !IsSameCard(info.devicePhyId);
        return BM_OK;
    };
    for (const auto &info : imports_) {
        auto ret = collect(info);
        if (ret != BM_OK) {
            return ret;
        }
    }
    for (const auto &encoded : allExInfo) {
        HostSdmaExportInfo info{};
        auto ret = LiteralExInfoTranslater<HostSdmaExportInfo>{}.Deserialize(encoded, info);
        if (ret != BM_OK) {
            BM_LOG_ERROR("310P共享内存描述符解析失败 rank:" << options_.rankId << " ret:" << ret);
            return BM_INVALID_PARAM;
        }
        ret = collect(info);
        if (ret != BM_OK) {
            return ret;
        }
    }
    auto ret = Validate310PTopology(rankDevices);
    if (ret != BM_OK) {
        return ret;
    }
    if (sameCardOnly && crossCard) {
        BM_LOG_ERROR("310P跨卡设备池要求P2P_DDR内存及共享能力标记 rank:" << options_.rankId
                                                                         << " devicePhyId:" << devicePhyId_);
        return BM_NOT_SUPPORTED;
    }
    return BM_OK;
}

Result HybmVmmBasedSegment::Import(const std::vector<std::string> &allExInfo, void *addresses[], uint32_t overrideRank,
                                   std::vector<ImportEntryKind> &entryKinds) noexcept
{
    (void)overrideRank; // rank 覆盖仅 trans 场景（AsymmetricMemSegment）需要
    BM_ASSERT_LOG_AND_RETURN(entryKinds.size() == allExInfo.size(), "entryKinds must be sized by caller",
                             BM_INVALID_PARAM);
    auto sharingRet = Validate310PSharing(allExInfo);
    if (sharingRet != BM_OK) {
        return sharingRet;
    }
    LiteralExInfoTranslater<HostSdmaExportInfo> translator;
    uint64_t exportMagic = (options_.segType == HYBM_MST_DRAM) ? VMM_BASE_DRAM_SLICE_EXPORT_INFO_MAGIC
                                                               : VMM_BASE_HBM_SLICE_EXPORT_INFO_MAGIC;
    std::vector<HostSdmaExportInfo> deserializedInfos;
    Result ret = BM_ERROR;
    for (auto i = 0U; i < allExInfo.size(); i++) {
        HostSdmaExportInfo info{};
        ret = translator.Deserialize(allExInfo[i], info);
        if (ret != 0) {
            BM_LOG_ERROR("deserialize imported info(" << i << ") failed.");
            return BM_INVALID_PARAM;
        }
        if (info.magic != exportMagic || info.magic == ENTITY_EXPORT_INFO_MAGIC) {
            BM_LOG_WARN("import i(" << i << ") rank(" << info.rankId << ") magic(" << info.magic
                                    << ") invalid skip it.");
            continue;
        }

        if (info.magic != exportMagic) {
            BM_LOG_ERROR("import info(" << i << ") magic(" << info.magic << ") invalid.");
            return BM_INVALID_PARAM;
        }
        if (options_.shared && options_.segType == HYBM_MST_HBM && info.rankId != options_.rankId &&
            devicePhyId_ != static_cast<int>(info.devicePhyId) &&
            CanLocalHostReaches(info.superPodId, info.serverId, info.devicePhyId)) {
            if (Is310PPath()) {
                if (IsSameCard(info.devicePhyId)) {
                    BM_LOG_INFO("310P HAL同卡导入 local_phy:" << devicePhyId_ << " peer_phy:" << info.devicePhyId);
                } else if (p2pLeases_.find(static_cast<int32_t>(info.devicePhyId)) == p2pLeases_.end()) {
                    auto ret = EnableRemotePeerAccess(info.devicePhyId);
                    if (ret != BM_OK) {
                        BM_LOG_ERROR("310P cross-card enable peer access failed, ret:" << ret << " local_user:"
                                                                                      << deviceId_ << " remote_phy:"
                                                                                      << info.devicePhyId << " rank:"
                                                                                      << info.rankId);
                        return ret;
                    }
                    p2pLeases_.insert(static_cast<int32_t>(info.devicePhyId));
                }
            } else {
                auto ret = EnableRemotePeerAccess(info.devicePhyId);
                if (ret != BM_OK) {
                    return ret;
                }
            }
        }
        if (addresses != nullptr) {
            addresses[i] = reinterpret_cast<void *>(info.gva);
        }
        if (info.size == 0) {
            continue;
        }
        deserializedInfos.emplace_back(info);
        BM_LOG_TRACE("Success to import rank:" << info.rankId << " superPodId:" << info.superPodId
                                               << " serverId:" << info.serverId << " devId:" << info.devicePhyId
                                               << " segType:" << options_.segType << " size:" << info.size);
    }

    try {
        std::copy(deserializedInfos.begin(), deserializedInfos.end(), std::back_inserter(imports_));
    } catch (...) {
        BM_LOG_ERROR("copy failed.");
        return BM_MALLOC_FAILED;
    }
    return BM_OK;
}

uint32_t HybmVmmBasedSegment::SameCardPeerRank() const noexcept
{
    // Validate310PTopology 已保证每张卡只有两个不同的 die，rank 顺序可以任意排列。
    for (const auto &info : imports_) {
        if (info.rankId != options_.rankId && IsSameCard(info.devicePhyId)) {
            return info.rankId;
        }
    }
    return UINT32_MAX;
}

uint64_t HybmVmmBasedSegment::ReserveLva(const HostSdmaExportInfo &im)
{
    if (Is310PPath()) {
        /* Device-side access uses GVA directly. All ranks of a pool must reserve the same
         * window and map a peer slice at its exported address. Fixed-range allocation
         * therefore requires the same pool creation order on all ranks. */
        const uint64_t windowBase = reinterpret_cast<uint64_t>(localVirtualAddress_);
        const uint64_t windowEnd = windowBase + totalVirtualSize_;
        if (im.gva < windowBase || im.gva + im.size > windowEnd) {
            BM_LOG_ERROR("310P import gva out of window, rank:" << im.rankId << " gva:" << VaToStr(im.gva) << " size:"
                                                                << im.size << " windowBase:" << VaToStr(windowBase)
                                                                << " windowEnd:" << VaToStr(windowEnd));
            return 0;
        }
        return im.gva;
    }
    if (!options_.enable56BitsGva) {
        return im.deviceVa;
    }
    void *lva = reinterpret_cast<void *>(im.deviceVa);
    auto memType = im.magic == HBM_SLICE_EXPORT_INFO_MAGIC ? HYBM_MEM_TYPE_DEVICE : HYBM_MEM_TYPE_HOST;
    auto info = HybmVaManager::GetInstance().AllocReserveLva(im.size, HVM_DVA, memType);
    auto reservedLva = info.va[HVM_DVA];
    if (reservedLva == 0) {
        BM_LOG_ERROR("AllocReserveLva failed");
        return 0;
    }
    uint64_t flag = MEM_RSV_TYPE_REMOTE_MAP;
    auto ret = DlHalApi::HalMemAddressReserve(&lva, im.size, 0, reinterpret_cast<void *>(reservedLva), flag);
    if (ret != 0 || lva != reinterpret_cast<void *>(reservedLva)) {
        BM_LOG_ERROR("Failed to reserve va local:" << options_.rankId << " remoteRank:" << im.rankId
                                                   << " size:" << im.size << " reservedVa:" << VaToStr(reservedLva)
                                                   << " va:" << lva << " ret:" << ret);
        HybmVaManager::GetInstance().FreeReserveLva(reservedLva, HVM_DVA);
        return 0;
    }
    reservedLva_.push_back(lva);
    return reinterpret_cast<uint64_t>(lva);
}

Result HybmVmmBasedSegment::MmapImport310P(const HostSdmaExportInfo &im, uint64_t lva, void *&mapHandle) noexcept
{
    uint64_t shareable = 0;
    memcpy(&shareable, im.shareHandle.share_info, sizeof(shareable));
    bool sameCard = IsSameCard(im.devicePhyId);
    BM_LOG_INFO("[rank " << options_.rankId << "] 310P3 import step1: rank:" << im.rankId << " devId:" << std::dec
                         << deviceId_ << " sameCard:" << sameCard << " myDevicePhyId:" << devicePhyId_
                         << " peerDevicePhyId:" << im.devicePhyId);
    drv_mem_handle_t *halHandle = nullptr;
    auto ret = DlHalApi::HalMemImportFromShareableHandle(shareable, logicDeviceId_, &halHandle);
    BM_LOG_INFO("[rank " << options_.rankId << "] 310P3 import step2: HalMemImportFromShareableHandle"
                         << " ret:" << ret << " handle:" << halHandle << " rank:" << im.rankId
                         << " deviceId:" << deviceId_ << " logicDeviceId:" << logicDeviceId_
                         << " shareable:" << shareable);
    if (ret != BM_OK || halHandle == nullptr) {
        BM_LOG_ERROR("[rank " << options_.rankId << "] 310P3 import failed:" << ret << " rank:" << im.rankId
                              << " sameCard:" << sameCard << " deviceId:" << deviceId_
                              << " logicDeviceId:" << logicDeviceId_ << " shareable:" << shareable
                              << " segType:" << options_.segType);
        /* do NOT pre-release lva here: it stays in reservedLva_ and will be
         * released by UnReserveMemorySpace. Pre-releasing causes double-free. */
        return BM_ERROR;
    }
    mapHandle = halHandle;
    ret = DlHalApi::HalMemMap(reinterpret_cast<void *>(lva), im.size, 0,
                              reinterpret_cast<drv_mem_handle_t *>(mapHandle), 0);
    BM_LOG_INFO("[rank " << options_.rankId << "] 310P3 import step3: HalMemMap ret:" << ret << " rank:" << im.rankId
                         << " lva:" << VaToStr(lva) << " size:" << im.size);
    if (ret != BM_OK) {
        BM_LOG_ERROR("[rank " << options_.rankId << "] HalMemMap failed:" << ret << " rank:" << im.rankId
                              << " va:" << VaToStr(lva) << " size:" << im.size << " segType:" << options_.segType);
        ReleaseHandle(reinterpret_cast<drv_mem_handle_t *>(mapHandle));
        return BM_ERROR;
    }
    uint32_t driver = 0;
    ret = GetHalDeviceId(static_cast<uint32_t>(deviceId_), driver);
    if (ret == BM_OK) {
        ret = SetHalVmmAccess(reinterpret_cast<void *>(lva), im.size, driver);
    }
    if (ret != BM_OK) {
        (void)DlHalApi::HalMemUnmap(reinterpret_cast<void *>(lva));
        ReleaseHandle(reinterpret_cast<drv_mem_handle_t *>(mapHandle));
        mapHandle = nullptr;
        return BM_ERROR;
    }
    return BM_OK;
}

void HybmVmmBasedSegment::ReleaseMmapLva(uint64_t lva) noexcept
{
    HybmVaManager::GetInstance().FreeReserveLva(lva, HVM_DVA);
    auto it = std::find(reservedLva_.begin(), reservedLva_.end(), reinterpret_cast<void *>(lva));
    if (it != reservedLva_.end()) {
        reservedLva_.erase(it);
    }
    DlHalApi::HalMemAddressFree(reinterpret_cast<void *>(lva));
}

Result HybmVmmBasedSegment::Mmap() noexcept
{
    if (imports_.empty()) {
        return BM_OK;
    }
    if (Is310PPath()) {
        auto deviceRet = VendorApi::Api()->SetDevice(deviceId_, true);
        if (deviceRet != BM_OK) {
            BM_LOG_ERROR("310P import set device failed, rank:" << options_.rankId << " deviceId:" << deviceId_
                                                                 << " ret:" << deviceRet);
            return deviceRet;
        }

        auto sameCardFirst = [this](const HostSdmaExportInfo &a, const HostSdmaExportInfo &b) {
            bool aSame = IsSameCard(a.devicePhyId);
            bool bSame = IsSameCard(b.devicePhyId);
            if (aSame != bSame) {
                return aSame; /* same-card first */
            }
            return a.rankId < b.rankId; /* then by rankId */
        };
        std::stable_sort(imports_.begin(), imports_.end(), sameCardFirst);
    }

    for (auto &im : imports_) {
        if (im.rankId == options_.rankId || im.magic == ENTITY_EXPORT_INFO_MAGIC) {
            continue;
        }

        if (im.segmentType != SEGMENT_TYPE_VMM) {
            BM_LOG_ERROR("mmap failed for invalid segment type in vmm:" << im.segmentType);
            return BM_ERROR;
        }

        if (im.size == 0) {
            BM_LOG_ERROR("mmap failed for invalid size 0");
            return BM_ERROR;
        }

        if (mappedGvaMem_.find(im.gva) != mappedGvaMem_.end()) {
            BM_LOG_INFO("remote slice on rank(" << im.rankId << ") has maped gva:" << VaToStr(im.gva));
            continue;
        }

        if (!options_.shared || !CanSdmaReaches(im.superPodId, im.serverId, im.devicePhyId)) {
            if (gvaOnlyImports_.count({im.rankId, im.gva}) != 0) {
                continue;
            }
            // The imported registration only records the GVA: device_rdma never accesses HVM_DVA, hence DVA/HVA are 0
            // 防止copy的时候地址被TransformVa转换，Transport就找不到 Lkey/Rkey
            auto memType = (options_.segType == HYBM_MST_HBM) ? HYBM_MEM_TYPE_DEVICE : HYBM_MEM_TYPE_HOST;
            auto ret = HybmVaManager::GetInstance().AddVaInfo({im.gva, 0, 0, im.size, memType}, false,
                                                              AddressOwnership::Imported);
            if (ret != BM_OK) {
                BM_LOG_ERROR("AddVaInfo failed:" << ret << " gva:" << VaToStr(im.gva) << " size:" << im.size);
                return ret;
            }
            gvaOnlyImports_.emplace(im.rankId, im.gva);
            continue;
        }

        uint64_t lva = ReserveLva(im);
        BM_ASSERT_LOG_AND_RETURN(lva != 0, "va = " << lva, BM_ERROR);
        BM_LOG_INFO("Try to mmap rank:" << im.rankId << " superPodId:" << im.superPodId << " serverId:" << im.serverId
                                        << " devId:" << im.devicePhyId << " segType:" << options_.segType
                                        << " size:" << im.size << " gva:" << VaToStr(im.gva)
                                        << " dva:" << VaToStr(im.deviceVa) << " va:" << VaToStr(lva));

        if (!Is310PPath() && options_.shared && options_.segType == HYBM_MST_HBM &&
            devicePhyId_ != static_cast<int>(im.devicePhyId) &&
            CanLocalHostReaches(im.superPodId, im.serverId, im.devicePhyId)) {
            uint32_t p2pStatus = 0;
            auto p2pRet = VendorApi::Api()->GetP2PStatus(static_cast<uint32_t>(deviceId_),
                                                         static_cast<uint32_t>(im.devicePhyId), p2pStatus);
            if (p2pRet != BM_OK) {
                BM_LOG_ERROR("query P2P status failed, rank=" << im.rankId << " remote_dev=" << im.devicePhyId
                                                               << " local_dev=" << devicePhyId_ << " ret=" << p2pRet);
                if (options_.enable56BitsGva) {
                    ReleaseMmapLva(lva);
                }
                return BM_ERROR;
            }
            if (p2pStatus != 1) {
                BM_LOG_WARN("P2P not ready, rank=" << im.rankId << " remote_dev=" << im.devicePhyId << " local_dev="
                                                   << devicePhyId_ << " status=" << p2pStatus << ", will retry later");
                if (options_.enable56BitsGva) {
                    ReleaseMmapLva(lva);
                }
                return BM_P2P_NOT_READY;
            }
        }

        void *mapHandle = nullptr;
        Result ret = BM_OK;

        if (Is310PPath()) {
            ret = MmapImport310P(im, lva, mapHandle);
            if (ret != BM_OK) {
                return ret;
            }
        } else {
            drv_mem_handle_t *handle = nullptr;
            ret = DlHalApi::HalMemImport(MEM_HANDLE_TYPE_FABRIC, &im.shareHandle, logicDeviceId_, &handle);
            if (ret != BM_OK) {
                BM_LOG_ERROR("HalMemImport memory failed:" << ret << " local sdid:" << sdid_
                                                           << " remote ssid:" << im.sdid);
                if (options_.enable56BitsGva) {
                    HybmVaManager::GetInstance().FreeReserveLva(lva, HVM_DVA);
                }
                return BM_ERROR;
            }
            mapHandle = reinterpret_cast<void *>(handle);
            ret = DlHalApi::HalMemMap(reinterpret_cast<void *>(lva), im.size, 0,
                                      reinterpret_cast<drv_mem_handle_t *>(mapHandle), 0);
        }


        if (ret != BM_OK) {
            BM_LOG_ERROR("MapMem failed:" << ret << " gva:" << VaToStr(im.gva) << " va:" << VaToStr(lva)
                                          << " dva:" << VaToStr(im.deviceVa) << " size:" << im.size);
            ReleaseHandle(reinterpret_cast<drv_mem_handle_t *>(mapHandle));
            if (options_.enable56BitsGva) {
                ReleaseMmapLva(lva);
            }
            return BM_ERROR;
        }

        auto memType = IsHbmSlice(im.magic) ? HYBM_MEM_TYPE_DEVICE : HYBM_MEM_TYPE_HOST;
        AllocatedGvaInfo vaInfo{{im.gva, lva, 0, im.size, memType}, AddressOwnership::Imported};
        vaInfo.crossCard = Is310PPath() && !IsSameCard(im.devicePhyId);
        ret = HybmVaManager::GetInstance().AddVaInfo(vaInfo);
        if (ret != BM_OK) {
            DlHalApi::HalMemUnmap(reinterpret_cast<void *>(lva));
            ReleaseHandle(reinterpret_cast<drv_mem_handle_t *>(mapHandle));
            if (options_.enable56BitsGva) {
                ReleaseMmapLva(lva);
            }
            return ret;
        }
        mappedGvaMem_.emplace(im.gva, reinterpret_cast<drv_mem_handle_t *>(mapHandle));
        sdmaReachableRanks_.emplace(im.rankId);
        if (!Is310PPath()) {
            HybmVaManager::GetInstance().AddHandle(reinterpret_cast<void *>(lva), ToShareInfo(im.shareHandle));
        }
    }

    /* Pending cross-card imports will be retried by the post-join hybm_mmap call
     * from the main thread. Do NOT retry or clear here — same-card imports on
     * other ranks may still be in progress in their JoinHandle. */
    imports_.clear();
    return BM_OK;
}

Result HybmVmmBasedSegment::Unmap() noexcept
{
    for (auto it : mappedGvaMem_) {
        auto deviceVa = HybmVaManager::GetInstance().TransformVa(it.first, HVM_GVA, HVM_DVA);
        DlHalApi::HalMemUnmap(reinterpret_cast<void *>(deviceVa));
        DlHalApi::HalMemRelease(reinterpret_cast<drv_mem_handle_t *>(it.second));
        HybmVaManager::GetInstance().RemoveOneVaInfo(it.first);
        if (options_.enable56BitsGva) {
            ReleaseMmapLva(deviceVa);
        }
    }
    mappedGvaMem_.clear();
    for (const auto &entry : gvaOnlyImports_) {
        HybmVaManager::GetInstance().RemoveOneVaInfo(entry.second, 0, 0);
    }
    gvaOnlyImports_.clear();
    sdmaReachableRanks_.clear();
    // 拆链后不应残留待映射项：失败重试期间 imports_ 会保留未完成项，若此后再次 hybm_mmap 会把旧项误映射；
    // 这里随完整 unmapping 一并丢弃（对端下线由 RemoveImported 按 rank 单独清理）。
    imports_.clear();

    ReleaseP2PLeases();
    return BM_OK;
}

namespace {
void UnmapAndReleaseAsync(const std::vector<std::pair<void *, drv_mem_handle_t *>> &mappings, bool releaseLva)
{
    if (mappings.empty()) {
        return;
    }

    try {
        std::thread([mappings, releaseLva]() {
            for (const auto &[address, handle] : mappings) {
                auto ret = DlHalApi::HalMemUnmap(address);
                if (ret != BM_OK) {
                    BM_LOG_WARN("async HalMemUnmap failed, skip lva free: ret=" << ret << " address=" << address);
                    continue;
                }
                if (releaseLva) {
                    HybmVaManager::GetInstance().FreeReserveLva(reinterpret_cast<uint64_t>(address), HVM_DVA);
                    ret = DlHalApi::HalMemAddressFree(address);
                    if (ret != BM_OK) {
                        BM_LOG_WARN("async HalMemAddressFree failed: ret=" << ret << " address=" << address);
                    }
                }
            }
            for (const auto &[address, handle] : mappings) {
                auto ret = DlHalApi::HalMemRelease(handle);
                if (ret != BM_OK) {
                    BM_LOG_WARN("async HalMemRelease failed, handle may leak: ret=" << ret << " handle=" << handle);
                }
            }
        }).detach();
    } catch (const std::exception &e) {
        BM_LOG_WARN("async unmap thread failed: " << e.what() << ", " << mappings.size()
                                                  << " mappings not unmapped or released");
    }
}
} // namespace

Result HybmVmmBasedSegment::RemoveImported(const std::vector<uint32_t> &ranks) noexcept
{
    for (auto &rank : ranks) {
        if (options_.shared && rank >= options_.rankCnt) {
            BM_LOG_ERROR("input rank is invalid! rank:" << rank << " rankSize:" << options_.rankCnt);
            return BM_INVALID_PARAM;
        }
    }

    std::vector<std::pair<void *, drv_mem_handle_t *>> pendingMappings;
    for (auto &rank : ranks) {
        auto gvaOnly = gvaOnlyImports_.lower_bound({rank, 0});
        while (gvaOnly != gvaOnlyImports_.end() && gvaOnly->first == rank) {
            HybmVaManager::GetInstance().RemoveOneVaInfo(gvaOnly->second, 0, 0);
            gvaOnly = gvaOnlyImports_.erase(gvaOnly);
        }

        CollectPendingMappings(rank, pendingMappings);
        sdmaReachableRanks_.erase(rank);
    }

    // remove imports_ infos for specified ranks
    std::set<uint32_t> removedRanks(ranks.begin(), ranks.end());
    ReleaseP2PLeases(removedRanks);
    imports_.erase(std::remove_if(imports_.begin(), imports_.end(),
                                  [&removedRanks](const HostSdmaExportInfo &info) {
                                      return removedRanks.find(info.rankId) != removedRanks.end();
                                  }),
                   imports_.end());
    UnmapAndReleaseAsync(pendingMappings, options_.enable56BitsGva);
    return BM_OK;
}

void HybmVmmBasedSegment::CollectPendingMappings(uint32_t rank,
                                                 std::vector<std::pair<void *, drv_mem_handle_t *>> &pendingMappings)
{
    uint64_t gvaLocal = reinterpret_cast<uint64_t>(globalVirtualAddress_) + options_.maxSize * rank;
    auto rangeBegin = mappedGvaMem_.lower_bound(gvaLocal);
    auto rangeEnd = mappedGvaMem_.lower_bound(gvaLocal + options_.maxSize);
    for (auto it = rangeBegin; it != rangeEnd; ++it) {
        auto deviceVa = HybmVaManager::GetInstance().TransformVa(it->first, HVM_GVA, HVM_DVA);
        if (options_.enable56BitsGva) {
            // 异步线程不能访问 this：同步摘除，段析构时不再重复释放；实际释放由线程在 unmap 之后完成
            auto lva = std::find(reservedLva_.begin(), reservedLva_.end(), reinterpret_cast<void *>(deviceVa));
            if (lva != reservedLva_.end()) {
                reservedLva_.erase(lva);
            }
        }
        pendingMappings.emplace_back(reinterpret_cast<void *>(deviceVa), it->second);
        HybmVaManager::GetInstance().RemoveOneVaInfo(it->first);
    }
    mappedGvaMem_.erase(rangeBegin, rangeEnd);
}

MemSlicePtr HybmVmmBasedSegment::GetMemSlice(hybm_mem_slice_t slice, bool quiet) const noexcept
{
    auto index = MemSlice::GetIndexFrom(slice);
    MemSlicePtr target = nullptr;
    auto pos = slices_.find(index);
    auto registerPos = registerSlices_.find(index);
    if (pos != slices_.end()) {
        target = pos->second.slice;
    } else if (registerPos != registerSlices_.end()) {
        target = registerPos->second.first.slice;
    }

    if (target == nullptr || !target->ValidateId(slice)) {
        return nullptr;
    }

    return target;
}

bool HybmVmmBasedSegment::MemoryInRange(const void *begin, uint64_t size) const noexcept
{
    if (begin < globalVirtualAddress_) {
        return false;
    }

    if (reinterpret_cast<const uint8_t *>(begin) + size > globalVirtualAddress_ + totalVirtualSize_) {
        return false;
    }

    return true;
}

bool HybmVmmBasedSegment::CheckSdmaReaches(uint32_t rankId) const noexcept
{
    if (rankId == options_.rankId) {
        return true;
    }
    return sdmaReachableRanks_.find(rankId) != sdmaReachableRanks_.end();
}

Result HybmVmmBasedSegment::ReleaseP2PLease(int32_t phyId) noexcept
{
    Result ret;
    int32_t peerUserId = phyId;
    if (socType_ == AscendSocType::ASCEND_310P) {
        // P2P记录保存物理编号，ACL释放接口使用当前进程的程序设备编号。
        ret = VendorApi::Api()->GetLogicDevIdByPhyDevId(phyId, &peerUserId);
        if (ret != BM_OK || peerUserId < 0) {
            BM_LOG_ERROR("P2P释放设备编号转换失败 ret:" << ret << " local_user:" << deviceId_ << " remote_phy:" << phyId
                                                        << " remote_user:" << peerUserId);
            return BM_DL_FUNCTION_FAILED;
        }
        ret = VendorApi::Api()->DeviceDisablePeerAccess(peerUserId, 0);
    } else {
        ret = VendorApi::Api()->DisableP2P(static_cast<uint32_t>(deviceId_), static_cast<uint32_t>(phyId));
    }
    if (ret != BM_OK) {
        if (Is310PPath()) {
            BM_LOG_ERROR("DisableP2P failed:" << ret << " local_user:" << deviceId_ << " remote_phy:" << phyId
                                              << " remote_user:" << peerUserId);
        } else {
            BM_LOG_WARN("DisableP2P failed:" << ret << " local_user:" << deviceId_ << " remote_phy:" << phyId);
        }
        return ret;
    }
    BM_LOG_INFO("DisableP2P success local_user:" << deviceId_ << " remote_phy:" << phyId);
    return BM_OK;
}

void HybmVmmBasedSegment::ReleaseP2PLeases(const std::set<uint32_t> &removedRanks) noexcept
{
    if (p2pLeases_.empty()) {
        return;
    }
    auto phyIdByRank = [this](uint32_t rank) -> int32_t {
        for (const auto &im : imports_) {
            if (im.rankId == rank) {
                return static_cast<int32_t>(im.devicePhyId);
            }
        }
        return -1;
    };
    std::set<int32_t> toRelease;
    if (removedRanks.empty()) {
        toRelease = p2pLeases_;
    } else {
        for (auto rank : removedRanks) {
            auto phyId = phyIdByRank(rank);
            if (phyId >= 0) {
                toRelease.insert(phyId);
            }
        }
        std::set<int32_t> stillUsed;
        for (const auto &im : imports_) {
            if (removedRanks.find(im.rankId) == removedRanks.end()) {
                stillUsed.insert(static_cast<int32_t>(im.devicePhyId));
            }
        }
        std::set<int32_t> actualRelease;
        for (auto phyId : toRelease) {
            if (stillUsed.find(phyId) == stillUsed.end()) {
                actualRelease.insert(phyId);
            }
        }
        toRelease = std::move(actualRelease);
    }
    for (auto phyId : toRelease) {
        if (ReleaseP2PLease(phyId) == BM_OK || !Is310PPath()) {
            p2pLeases_.erase(phyId);
        }
    }
}

bool HybmVmmBasedSegment::Is310PPath() const noexcept
{
    return socType_ == AscendSocType::ASCEND_310P;
}

void HybmVmmBasedSegment::ReleaseHandle(drv_mem_handle_t *handle) noexcept
{
    if (handle == nullptr) {
        return;
    }
    DlHalApi::HalMemRelease(handle);
}
