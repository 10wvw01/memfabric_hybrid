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
#include "hybm_host_shm_segment.h"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <sstream>
#include <thread>

#include "hybm_ex_info_transfer.h"
#include "hybm_logger.h"
#include "hybm_va_manager.h"

namespace ock {
namespace mf {

uint64_t HybmHostShmSegment::sUsedOffset_ = 0U;

namespace {
constexpr const char *HOST_SHM_HUGEPAGE_DIR = "/dev/hugepages";
constexpr const char *HOST_SHM_FALLBACK_DIR = "/dev/shm";
constexpr unsigned long HOST_SHM_HUGETLBFS_MAGIC = 0x958458f6UL;
constexpr uint32_t HOST_SHM_IMPORT_OPEN_RETRY_TIMES = 50U;
constexpr uint32_t HOST_SHM_IMPORT_OPEN_RETRY_INTERVAL_US = 10000U;

bool IsHugetlbfsMounted() noexcept
{
    struct statfs fsInfo {};
    if (statfs(HOST_SHM_HUGEPAGE_DIR, &fsInfo) != 0) {
        BM_LOG_WARN("Unable to access hugepage dir " << HOST_SHM_HUGEPAGE_DIR << " reason:" << errno << ", "
                                                     << SafeStrError(errno) << ", will fallback to /dev/shm");
        return false;
    }
    if (static_cast<unsigned long>(fsInfo.f_type) != HOST_SHM_HUGETLBFS_MAGIC) {
        BM_LOG_WARN("Hugepage dir " << HOST_SHM_HUGEPAGE_DIR << " is not hugetlbfs, fs type:" << std::hex
                                    << static_cast<unsigned long>(fsInfo.f_type) << ", will fallback to /dev/shm");
        return false;
    }
    return true;
}

bool HasAvailableHugePages() noexcept
{
    std::ifstream memInfoFile("/proc/meminfo");
    if (!memInfoFile.is_open()) {
        BM_LOG_WARN("Unable to open /proc/meminfo, will fallback to /dev/shm");
        return false;
    }

    std::string line;
    while (std::getline(memInfoFile, line)) {
        std::istringstream lineStream(line);
        std::string key;
        uint64_t value = 0;

        if (!(lineStream >> key >> value)) {
            continue;
        }

        if (key != "HugePages_Free:") {
            continue;
        }

        if (value == 0) {
            BM_LOG_WARN("HugePages_Free is 0, will fallback to /dev/shm");
            return false;
        }
        return true;
    }

    BM_LOG_WARN("Unable to parse HugePages_Free from /proc/meminfo, will fallback to /dev/shm");
    return false;
}
} // namespace

HybmHostShmSegment::~HybmHostShmSegment()
{
    FreeMemory();
}

bool HybmHostShmSegment::CheckSdmaReaches(uint32_t rankId) const noexcept
{
    // 实体在预留地址前先检查本端能力，对端则必须已完成共享映射和地址登记。
    return options_.dataOpType == HYBM_DOP_TYPE_SDMA && rankId < options_.rankCnt &&
           (rankId == options_.rankId || remoteMappings_.count(rankId) != 0);
}

Result HybmHostShmSegment::ValidateOptions() noexcept
{
    if (options_.segType != HYBM_MST_DRAM || options_.size == 0 || (options_.size % HYBM_LARGE_PAGE_SIZE) != 0) {
        BM_LOG_ERROR("Validate options error type(" << options_.segType << ") size(" << options_.size);
        return BM_INVALID_PARAM;
    }
    if (options_.maxSize < options_.size || options_.maxSize % HYBM_LARGE_PAGE_SIZE != 0 ||
        options_.maxSize > INT64_MAX || UINT64_MAX / options_.maxSize < options_.rankCnt) {
        BM_LOG_ERROR("Validate options error rankCnt(" << options_.rankCnt << ") maxSize(" << options_.maxSize);
        return BM_INVALID_PARAM;
    }
    return BM_OK;
}

Result HybmHostShmSegment::ReserveMemorySpace(void **address) noexcept
{
    BM_ASSERT_LOG_AND_RETURN(ValidateOptions() == BM_OK, "Failed to validate options.", BM_INVALID_PARAM);
    BM_ASSERT_LOG_AND_RETURN(globalVirtualAddress_ == nullptr, "Already prepare virtual memory.", BM_NOT_INITIALIZED);
    BM_ASSERT_LOG_AND_RETURN(address != nullptr, "Invalid param, address is NULL.", BM_INVALID_PARAM);
    // 各 rank 独立扩容，按上限预留连续地址，避免扩容移动已有切片。
    uint64_t totalSize = options_.rankCnt * options_.maxSize;
    auto gvaInfo =
        HybmVaManager::GetInstance().AllocReserveGva(options_.rankId, totalSize, totalSize, HYBM_MEM_TYPE_HOST, false);
    BM_ASSERT_LOG_AND_RETURN(gvaInfo.va[HVM_GVA] > 0, "Invalid reserved gva.", BM_ERROR);
    void *startAddr = reinterpret_cast<void *>(gvaInfo.va[HVM_GVA]);
    void *mapped =
        mmap(startAddr, totalSize, PROT_NONE, MAP_FIXED_NOREPLACE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_PRIVATE, -1, 0);
    if (mapped == MAP_FAILED || (uint64_t)mapped != (uint64_t)startAddr) {
        BM_LOG_ERROR("Failed to mmap size:" << totalSize << " addr:" << startAddr << " ret:" << mapped
                                            << " error: " << errno);
        HybmVaManager::GetInstance().FreeReserveGva(reinterpret_cast<uintptr_t>(startAddr));
        return BM_ERROR;
    }
    globalVirtualAddress_ = (uint8_t *)startAddr;
    totalVirtualSize_ = totalSize;
    localVirtualBase_ = globalVirtualAddress_ + options_.maxSize * options_.rankId;
    allocatedSize_ = 0UL;
    sliceCount_ = 0;
    auto ret = MapLocalShm();
    if (ret != BM_OK) {
        munmap(globalVirtualAddress_, totalVirtualSize_);
        HybmVaManager::GetInstance().FreeReserveGva(reinterpret_cast<uintptr_t>(globalVirtualAddress_));
        globalVirtualAddress_ = nullptr;
        totalVirtualSize_ = 0;
        localVirtualBase_ = nullptr;
        return ret;
    }
    *address = globalVirtualAddress_;
    return BM_OK;
}

Result HybmHostShmSegment::UnReserveMemorySpace() noexcept
{
    BM_LOG_INFO("un-reserve memory space, reclaiming " << totalVirtualSize_ << " bytes.");
    FreeMemory();
    return BM_OK;
}

Result HybmHostShmSegment::AllocLocalMemory(uint64_t size, std::shared_ptr<MemSlice> &slice) noexcept
{
    if (size == 0 || size % HYBM_LARGE_PAGE_SIZE != 0 || size > options_.maxSize - allocatedSize_) {
        BM_LOG_ERROR("invalid allocate memory size : " << size << ", now used " << allocatedSize_ << " of "
                                                       << options_.maxSize);
        return BM_INVALID_PARAM;
    }
    const auto gva = reinterpret_cast<uint64_t>(localVirtualBase_ + allocatedSize_);
    slice = std::make_shared<MemSlice>(sliceCount_++, HYBM_MEM_TYPE_HOST, MEM_PT_TYPE_SVM, gva, gva, size);
    slices_.emplace(slice->index_, slice);
    auto ret = HybmVaManager::GetInstance().AddVaInfo({gva, 0, gva, size, HYBM_MEM_TYPE_HOST}, options_.rankId);
    if (ret != BM_OK) {
        BM_LOG_ERROR("AddVaInfo failed for slice(idx:" << slice->index_ << "), ret:" << ret);
        slices_.erase(slice->index_);
        slice = nullptr;
        return ret;
    }
    if (allocatedSize_ + size > options_.size) {
        ret = GrowLocalShm(allocatedSize_ + size);
        if (ret != BM_OK) {
            (void)ReleaseSliceMemory(slice);
            slice.reset();
            return ret;
        }
    }
    allocatedSize_ += size;
    BM_LOG_INFO("allocate slice(idx:" << slice->index_ << ", size:" << slice->size_ << " va:" << gva << ").");
    return BM_OK;
}

Result HybmHostShmSegment::GrowLocalShm(uint64_t end) noexcept
{
    const auto offset = std::max(allocatedSize_, options_.size);
    const auto bytes = end - offset;
    // 先为新增页分配空间，避免 tmpfs 容量不足时首次写入触发 SIGBUS。
    int ret = posix_fallocate(localShmFd_, offset, bytes);
    if (ret != 0) {
        BM_LOG_ERROR("Failed to grow shm rank:" << options_.rankId << " offset:" << offset << " bytes:" << bytes
                                                 << " ret:" << ret);
        return BM_ERROR;
    }
    auto *addr = localVirtualBase_ + offset;
    if (mmap(addr, bytes, PROT_READ | PROT_WRITE, MAP_FIXED | MAP_SHARED, localShmFd_, offset) == MAP_FAILED) {
        BM_LOG_ERROR("Failed to map extended shm rank:" << options_.rankId << " offset:" << offset
                                                        << " bytes:" << bytes << " errno:" << errno);
        if (ftruncate(localShmFd_, offset) != 0) {
            BM_LOG_ERROR("Failed to restore shm size:" << offset << " rank:" << options_.rankId << " errno:" << errno);
        }
        return BM_ERROR;
    }
    return BM_OK;
}

Result HybmHostShmSegment::Export(std::string &exInfo) noexcept
{
    return BM_OK;
}

Result HybmHostShmSegment::Export(const std::shared_ptr<MemSlice> &slice, std::string &exInfo) noexcept
{
    if (slice == nullptr) {
        BM_LOG_ERROR("Export slice is nullptr");
        return BM_INVALID_PARAM;
    }
    auto pos = slices_.find(slice->index_);
    if (pos == slices_.end() || pos->second.slice != slice) {
        BM_LOG_ERROR("Export slice not found in slices_, sliceIdx: " << slice->index_);
        return BM_INVALID_PARAM;
    }
    auto exp = exportMap_.find(slice->index_);
    if (exp != exportMap_.end()) {
        exInfo = exp->second;
        return BM_OK;
    }
    ShmExportInfo info;
    info.mappingOffset = slice->vAddress_ - (uint64_t)(localVirtualBase_);
    info.sliceIndex = static_cast<uint32_t>(slice->index_);
    info.rankId = options_.rankId;
    info.size = slice->size_;
    info.pageTblType = MEM_PT_TYPE_SVM;
    info.memSegType = HYBM_MST_DRAM;
    info.exchangeType = HYBM_INFO_EXG_IN_NODE;
    info.useHugetlbfs = useHugetlbfs_;
    if (options_.dataOpType == HYBM_DOP_TYPE_SDMA) {
        info.bootIdHead = bootIdHead_;
        info.fileSlot = fileSlot_;
        info.inode = inode_;
    }
    auto ret = LiteralExInfoTranslater<ShmExportInfo>{}.Serialize(info, exInfo);
    if (ret != BM_OK) {
        return BM_ERROR;
    }
    exportMap_[slice->index_] = exInfo;
    return BM_OK;
}

Result HybmHostShmSegment::Import(const std::vector<std::string> &allExInfo, void *addresses[]) noexcept
{
    LiteralExInfoTranslater<ShmExportInfo> translator;
    std::vector<ShmExportInfo> deserializedInfos{allExInfo.size()};
    for (auto i = 0U; i < allExInfo.size(); i++) {
        auto desRet = translator.Deserialize(allExInfo[i], deserializedInfos[i]);
        if (desRet != 0) {
            BM_LOG_ERROR("Deserialize imported info failed, i: " << i << " ret: " << desRet);
            return BM_INVALID_PARAM;
        }
    }
    std::unordered_set<uint32_t> rankIdSet;
    std::vector<bool> keepSlice(deserializedInfos.size(), false);
    for (auto i = 0U; i < deserializedInfos.size(); i++) {
        const auto &info = deserializedInfos[i];
        if (info.magic != DRAM_SLICE_EXPORT_INFO_MAGIC || info.rankId >= options_.rankCnt ||
            (options_.dataOpType == HYBM_DOP_TYPE_SDMA && info.bootIdHead != bootIdHead_)) {
            BM_LOG_ERROR("Invalid host SHM import, rankId:" << info.rankId << " rankCount:" << options_.rankCnt
                                                            << " bootIdHead:" << info.bootIdHead);
            return BM_INVALID_PARAM;
        }
        // SDMA 各 rank 只约定相同的容量上限，同一 rank 可以发布多个切片。
        if (options_.dataOpType == HYBM_DOP_TYPE_SDMA) {
            if (info.size == 0 || info.mappingOffset > options_.maxSize ||
                info.size > options_.maxSize - info.mappingOffset ||
                info.mappingOffset % HYBM_LARGE_PAGE_SIZE != 0 || info.size % HYBM_LARGE_PAGE_SIZE != 0) {
                BM_LOG_ERROR("Invalid imported slice rank:" << info.rankId << " offset:" << info.mappingOffset
                                                             << " size:" << info.size << " max:" << options_.maxSize);
                return BM_INVALID_PARAM;
            }
        } else if (!rankIdSet.insert(info.rankId).second) {
            BM_LOG_WARN("Duplicate rankId in import: " << deserializedInfos[i].rankId);
            continue;
        }
        keepSlice[i] = true;
    }
    try {
        for (auto i = 0U; i < deserializedInfos.size(); ++i) {
            if (keepSlice[i]) {
                imports_.push_back(deserializedInfos[i]);
            }
        }
    } catch (...) {
        return BM_MALLOC_FAILED;
    }
    return BM_OK;
}

Result HybmHostShmSegment::Mmap() noexcept
{
    std::vector<uint32_t> added;
    for (const auto &im : imports_) {
        if (im.rankId == options_.rankId) {
            continue;
        }
        const auto end = options_.dataOpType == HYBM_DOP_TYPE_SDMA ? im.mappingOffset + im.size : options_.size;
        const bool first = remoteMappings_.count(im.rankId) == 0;
        auto ret = MapImportedShm(im, end);
        if (ret != BM_OK) {
            (void)RemoveImported(added);
            return ret;
        }
        if (first) {
            added.push_back(im.rankId);
        }
    }
    imports_.clear();
    return BM_OK;
}

Result HybmHostShmSegment::Unmap() noexcept
{
    auto ret = BM_OK;
    for (const auto &entry : remoteMappings_) {
        if (RemapRemoteAsReserved(entry.first) != BM_OK) {
            ret = BM_ERROR;
        }
        close(entry.second.fd);
    }
    remoteMappings_.clear();
    return ret;
}

MemSlicePtr HybmHostShmSegment::GetMemSlice(hybm_mem_slice_t slice, bool quiet) const noexcept
{
    auto index = MemSlice::GetIndexFrom(slice);
    auto pos = slices_.find(index);
    if (pos == slices_.end() || !pos->second.slice->ValidateId(slice)) {
        if (!quiet) {
            BM_LOG_ERROR("cannot find slice by id: " << index);
        }
        return nullptr;
    }
    return pos->second.slice;
}

bool HybmHostShmSegment::MemoryInRange(const void *begin, uint64_t size) const noexcept
{
    return !(begin < globalVirtualAddress_ ||
             reinterpret_cast<const uint8_t *>(begin) + size > globalVirtualAddress_ + totalVirtualSize_);
}

bool HybmHostShmSegment::IsLocalRange(const void *begin, uint64_t size) const noexcept
{
    const auto mappedSize = std::max(options_.size, allocatedSize_);
    return size <= mappedSize && begin >= localVirtualBase_ &&
           reinterpret_cast<const uint8_t *>(begin) <= localVirtualBase_ + (mappedSize - size);
}

void HybmHostShmSegment::FreeMemory() noexcept
{
    (void)Unmap();
    if (localShmFd_ >= 0) {
        auto shmPath = GetShmFilePath(options_.rankId);
        if (unlink(shmPath.c_str()) != 0) {
            if (errno != ENOENT) {
                BM_LOG_ERROR("Failed to unlink local shm file " << shmPath << " error:" << errno << " "
                                                                << SafeStrError(errno));
                if (errno == EBUSY || errno == EACCES) {
                    BM_LOG_WARN("File may remain on filesystem, consider manual cleanup");
                }
            }
        }
        close(localShmFd_);
        localShmFd_ = -1;
    }
    localVirtualBase_ = nullptr;
    if (globalVirtualAddress_ != nullptr) {
        (void)munmap(globalVirtualAddress_, totalVirtualSize_);
        HybmVaManager::GetInstance().FreeReserveGva(reinterpret_cast<uintptr_t>(globalVirtualAddress_));
        globalVirtualAddress_ = nullptr;
    }
}

Result HybmHostShmSegment::RemoveImported(const std::vector<uint32_t> &ranks) noexcept
{
    auto ret = BM_OK;
    for (auto rankId : ranks) {
        if (remoteMappings_.count(rankId) == 0) {
            continue;
        }
        if (RemapRemoteAsReserved(rankId) != BM_OK) {
            ret = BM_ERROR;
            continue;
        }
        close(remoteMappings_.at(rankId).fd);
        remoteMappings_.erase(rankId);
    }
    return ret;
}

Result HybmHostShmSegment::RegisterMemory(const void *addr, uint64_t size, std::shared_ptr<MemSlice> &slice) noexcept
{
    auto va = reinterpret_cast<uint64_t>(addr);
    slice = std::make_shared<MemSlice>(sliceCount_++, HYBM_MEM_TYPE_HOST, MEM_PT_TYPE_SVM, va, va, size);
    slices_.emplace(slice->index_, slice);
    return BM_OK;
}

Result HybmHostShmSegment::ReleaseSliceMemory(const std::shared_ptr<MemSlice> &slice) noexcept
{
    if (slice == nullptr) {
        return BM_INVALID_PARAM;
    }
    auto pos = slices_.find(slice->index_);
    if (pos == slices_.end() || pos->second.slice != slice) {
        return BM_INVALID_PARAM;
    }
    HybmVaManager::GetInstance().RemoveOneVaInfo(slice->vAddress_, HVM_HVA);
    slices_.erase(pos);
    return BM_OK;
}

Result HybmHostShmSegment::GetExportSliceSize(size_t &size) noexcept
{
    size = sizeof(ShmExportInfo);
    return BM_OK;
}

bool HybmHostShmSegment::TryHugetlbfsAvailable() noexcept
{
    return IsHugetlbfsMounted() && HasAvailableHugePages();
}

std::string HybmHostShmSegment::GetShmFilePath(uint32_t rankId) const noexcept
{
    return GetShmFilePath(rankId, useHugetlbfs_, fileSlot_);
}

std::string HybmHostShmSegment::GetShmFilePath(uint32_t rankId, bool useHugetlbfs,
                                                uint32_t slot) const noexcept
{
    const char *baseDir = useHugetlbfs ? HOST_SHM_HUGEPAGE_DIR : HOST_SHM_FALLBACK_DIR;
    if (options_.dataOpType == HYBM_DOP_TYPE_SDMA) {
        return std::string(baseDir) + "/memfabric_hybrid_sdma_" + std::to_string(entityId_) + "_" +
               std::to_string(rankId) + "_" + std::to_string(slot);
    }
    return std::string(baseDir) + "/memfabric_hybrid_" + std::to_string(rankId);
}

Result HybmHostShmSegment::OpenLocalShm() noexcept
{
    // 不同任务可复用同一 entityId 和 rank。用文件锁分配空闲文件，向对端发布编号和 inode。
    const bool sdma = options_.dataOpType == HYBM_DOP_TYPE_SDMA;
    fileSlot_ = 0;
    for (;;) {
        const auto path = GetShmFilePath(options_.rankId);
        const int fd = open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, S_IRUSR | S_IWUSR);
        if (fd < 0) {
            BM_LOG_ERROR("Failed to open local shm file " << path << " errno:" << errno);
            return BM_ERROR;
        }
        if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
            const int err = errno;
            close(fd);
            if (sdma && err == EWOULDBLOCK && fileSlot_ < UINT32_MAX) {
                ++fileSlot_;
                continue;
            }
            BM_LOG_ERROR("Failed to lock local shm file " << path << " errno:" << err);
            return BM_ERROR;
        }
        struct stat st {};
        // 前一个持有者可能在 open 与加锁之间删除了文件。拒绝硬链接及其他用户的文件。
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != geteuid() || st.st_nlink > 1) {
            BM_LOG_ERROR("Invalid local shm file " << path << " errno:" << errno);
            close(fd);
            return BM_ERROR;
        }
        // 不能截断旧进程仍映射的文件。移除旧路径后重新创建，让新池获得独立 inode。
        if (st.st_nlink == 0 || st.st_size != 0) {
            if (st.st_nlink != 0 && unlink(path.c_str()) != 0) {
                BM_LOG_ERROR("Failed to unlink stale shm file " << path << " errno:" << errno);
                close(fd);
                return BM_ERROR;
            }
            close(fd);
            continue;
        }
        inode_ = st.st_ino;
        localShmFd_ = fd;
        return BM_OK;
    }
}

Result HybmHostShmSegment::MapLocalShm() noexcept
{
    useHugetlbfs_ = TryHugetlbfsAvailable();
    if (!useHugetlbfs_) {
        /* 回退 tmpfs 前校验容量: 稀疏 ftruncate 可超限"成功", 但 MAP_POPULATE/访问
         * 未填充页将 SIGBUS(裸总线错误无法定位); 池大小超限直接快速失败 */
        struct statfs shmFs {};
        if (statfs(HOST_SHM_FALLBACK_DIR, &shmFs) != 0) {
            BM_LOG_ERROR("Failed to statfs " << HOST_SHM_FALLBACK_DIR << " error:" << errno << " "
                                             << SafeStrError(errno));
            return BM_ERROR;
        }
        const uint64_t shmAvail = static_cast<uint64_t>(shmFs.f_bavail) * static_cast<uint64_t>(shmFs.f_bsize);
        if (options_.size > shmAvail) {
            BM_LOG_ERROR("DRAM pool size exceeds tmpfs capacity, size:"
                         << options_.size << " available:" << shmAvail << " dir:" << HOST_SHM_FALLBACK_DIR
                         << " (mount hugepages at " << HOST_SHM_HUGEPAGE_DIR << " or enlarge tmpfs)");
            return BM_INVALID_PARAM;
        }
    }
    if (OpenLocalShm() != BM_OK) {
        return BM_ERROR;
    }
    auto shmPath = GetShmFilePath(options_.rankId);
    if (ftruncate(localShmFd_, static_cast<off_t>(options_.size)) != 0) {
        BM_LOG_ERROR("Failed to truncate local shm file " << shmPath << " size:" << options_.size << " error:" << errno
                                                          << " " << SafeStrError(errno));
        (void)unlink(shmPath.c_str());
        close(localShmFd_);
        localShmFd_ = -1;
        return BM_ERROR;
    }
    BM_LOG_INFO("Local shm file truncated: " << shmPath << " size=" << options_.size);
    void *mapped = mmap(localVirtualBase_, options_.size, PROT_READ | PROT_WRITE, MAP_FIXED | MAP_SHARED | MAP_POPULATE,
                        localShmFd_, 0);
    if (mapped == MAP_FAILED || mapped != localVirtualBase_) {
        BM_LOG_ERROR("Failed to mmap local shm file " << shmPath << " addr:" << localVirtualBase_
                                                      << " size:" << options_.size << " ret:" << mapped
                                                      << " error:" << errno << " " << SafeStrError(errno));
        (void)unlink(shmPath.c_str());
        close(localShmFd_);
        localShmFd_ = -1;
        return BM_ERROR;
    }
    BM_LOG_INFO("MapLocalShm success: rankId=" << options_.rankId << " addr=" << localVirtualBase_
                                               << " size=" << options_.size << " useHugetlbfs=" << useHugetlbfs_
                                               << " fd=" << localShmFd_);
    return BM_OK;
}

Result HybmHostShmSegment::OpenImportedShm(const ShmExportInfo &info, int &fd) noexcept
{
    const auto rankId = info.rankId;
    const auto shmPath = GetShmFilePath(rankId, info.useHugetlbfs, info.fileSlot);
    constexpr uint32_t extendedRetryTimes = 100U;
    for (uint32_t attempt = 0U; attempt < extendedRetryTimes; ++attempt) {
        fd = open(shmPath.c_str(), O_RDWR | O_NOFOLLOW | O_CLOEXEC);
        if (fd >= 0) {
            break;
        }
        if (errno != ENOENT) {
            BM_LOG_ERROR("Failed to open imported shm file " << shmPath << " rank:" << rankId << " error:" << errno
                                                             << " " << SafeStrError(errno));
            return BM_ERROR;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(HOST_SHM_IMPORT_OPEN_RETRY_INTERVAL_US));
    }
    if (fd < 0) {
        BM_LOG_ERROR("Imported shm file not ready after retry "
                     << shmPath << " rank:" << rankId << " retries:" << extendedRetryTimes
                     << " interval(us):" << HOST_SHM_IMPORT_OPEN_RETRY_INTERVAL_US << " last error:" << errno << " "
                     << SafeStrError(errno));
        return BM_ERROR;
    }
    return BM_OK;
}

Result HybmHostShmSegment::MapImportedShm(const ShmExportInfo &info, uint64_t end) noexcept
{
    const auto rankId = info.rankId;
    auto it = remoteMappings_.find(rankId);
    const bool first = it == remoteMappings_.end();
    const uint64_t offset = first ? 0 : it->second.ends.back();
    if (!first && it->second.inode != info.inode) {
        BM_LOG_ERROR("Imported shm changed while mapped, rank:" << rankId);
        return BM_INVALID_PARAM;
    }
    if (end <= offset) {
        return BM_OK;
    }
    int fd = first ? -1 : it->second.fd;
    if (first && OpenImportedShm(info, fd) != BM_OK) {
        return BM_ERROR;
    }
    struct stat st {};
    if (fstat(fd, &st) != 0 || (options_.dataOpType == HYBM_DOP_TYPE_SDMA && st.st_ino != info.inode) ||
        st.st_size < static_cast<off_t>(end) ||
        st.st_size > static_cast<off_t>(options_.maxSize)) {
        BM_LOG_ERROR("Invalid imported shm rank:" << rankId << " end:" << end << " size:" << st.st_size
                                                   << " errno:" << errno);
        if (first) {
            close(fd);
        }
        return BM_ERROR;
    }
    auto *base = globalVirtualAddress_ + options_.maxSize * rankId + offset;
    const auto size = end - offset;
    if (mmap(base, size, PROT_READ | PROT_WRITE, MAP_FIXED | MAP_SHARED, fd, offset) == MAP_FAILED) {
        BM_LOG_ERROR("Failed to map imported shm rank:" << rankId << " offset:" << offset << " size:" << size
                                                         << " errno:" << errno);
        if (first) {
            close(fd);
        }
        return BM_ERROR;
    }
    const auto gva = reinterpret_cast<uint64_t>(base);
    auto ret = HybmVaManager::GetInstance().AddVaInfoFromExternal(
        {gva, 0, gva, size, HYBM_MEM_TYPE_HOST}, options_.rankId, rankId);
    if (ret != BM_OK) {
        BM_LOG_ERROR("AddVaInfoFromExternal failed for rank " << rankId << " ret:" << ret);
        (void)RestoreReservation(base, size);
        if (first) {
            close(fd);
        }
        return ret;
    }
    auto &mapping = remoteMappings_[rankId];
    mapping.fd = fd;
    mapping.inode = info.inode;
    mapping.ends.push_back(end);
    return BM_OK;
}

Result HybmHostShmSegment::RestoreReservation(uint8_t *base, uint64_t size) noexcept
{
    if (mmap(base, size, PROT_NONE, MAP_FIXED | MAP_ANONYMOUS | MAP_NORESERVE | MAP_PRIVATE, -1, 0) == MAP_FAILED) {
        BM_LOG_ERROR("Failed to restore reserved address:" << static_cast<void *>(base) << " size:" << size
                                                           << " errno:" << errno);
        return BM_ERROR;
    }
    return BM_OK;
}

Result HybmHostShmSegment::RemapRemoteAsReserved(uint32_t rankId) noexcept
{
    auto *base = globalVirtualAddress_ + options_.maxSize * rankId;
    const auto &ends = remoteMappings_.at(rankId).ends;
    if (RestoreReservation(base, ends.back()) != BM_OK) {
        return BM_ERROR;
    }
    uint64_t offset = 0;
    for (auto end : ends) {
        HybmVaManager::GetInstance().RemoveOneVaInfo(reinterpret_cast<uint64_t>(base + offset));
        offset = end;
    }
    return BM_OK;
}

} // namespace mf
} // namespace ock
