#include "smem_bm_entry.h"
#include <algorithm>
#include <chrono>
#include <sstream>
#include <unistd.h>

namespace ock {
namespace smem {

Result SmemBmEntry::GetLocalExtents(smem_bm_mem_type memType, smem_bm_local_mem_extent_t *extents,
                                   uint32_t capacity, uint32_t *count)
{
    std::lock_guard<std::mutex> lock(mutex_);
    SM_VALIDATE_RETURN(inited_ && !resizeFaulted_.load() && memType == SMEM_MEM_TYPE_DEVICE && count != nullptr,
                       "invalid or faulted BM extent query", SM_INVALID_PARAM);
    uint32_t n = 0;
    auto ret = hybm_query_local_extents(entity_, nullptr, 0, &n);
    SM_LOG_ERROR_RETURN_IT_IF_NOT_OK(ret, "query extent count failed");
    *count = n;
    if (extents == nullptr && capacity == 0) { return SM_OK; }
    SM_VALIDATE_RETURN(extents != nullptr && capacity >= n, "extent buffer too small", SM_INVALID_PARAM);
    std::vector<hybm_local_mem_extent_t> result(n);
    ret = hybm_query_local_extents(entity_, result.data(), n, &n);
    SM_LOG_ERROR_RETURN_IT_IF_NOT_OK(ret, "query extents failed");
    for (uint32_t i = 0; i < n; ++i) {
        extents[i] = {result[i].offset, result[i].size, result[i].local_device_addr};
    }
    return SM_OK;
}

Result SmemBmEntry::ResizeBarrier(const std::string &phase, int result)
{
    auto key = resizeKey_ + phase + "/";
    if (!globalGroup_->IsJoined() || globalGroup_->GetRankSize() != options_.rankSize) {
        SM_LOG_ERROR("BM resize membership changed, phase:" << phase);
        result = SM_ERROR;
    }
    auto ret = _configStore->Set(key + std::to_string(options_.rank), std::to_string(result));
    SM_LOG_ERROR_RETURN_IT_IF_NOT_OK(ret, "resize phase publish failed:" << phase);
    int overall = SM_OK;
    for (uint32_t rank = 0; rank < options_.rankSize; ++rank) {
        std::string data;
        ret = _configStore->Get(key + std::to_string(rank), data, options_.controlOperationTimeout * 1000);
        SM_LOG_ERROR_RETURN_IT_IF_NOT_OK(ret, "resize member phase timeout rank:" << rank << " phase:" << phase);
        int member = SM_ERROR;
        std::istringstream(data) >> member;
        if (member != SM_OK) { overall = member; }
    }
    if (overall != SM_OK) { SM_LOG_ERROR("resize phase failed:" << phase << " ret:" << overall); }
    return overall;
}

Result SmemBmEntry::BeginResize()
{
    if (options_.rank == 0) {
        int64_t epoch = 0;
        auto ret = _configStore->Add("bm_resize_epoch", 1, epoch);
        SM_LOG_ERROR_RETURN_IT_IF_NOT_OK(ret, "resize epoch allocation failed");
        resizeBegin_.store(epoch);
        if (options_.rankSize == 1) {
            resizeEpoch_.store(epoch);
        } else {
            ret = Update(0);
        }
        resizeBegin_.store(0);
        SM_LOG_ERROR_RETURN_IT_IF_NOT_OK(ret, "resize rendezvous failed");
    }
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(options_.controlOperationTimeout);
    while (resizeEpoch_.load() <= lastResizeEpoch_ && std::chrono::steady_clock::now() < deadline) { usleep(1000); }
    SM_VALIDATE_RETURN(resizeEpoch_.load() > lastResizeEpoch_, "resize rendezvous timeout", SM_ERROR);
    lastResizeEpoch_ = resizeEpoch_.load();
    resizeKey_ = "bm_resize/" + std::to_string(lastResizeEpoch_) + "/";
    return SM_OK;
}

bool SmemBmEntry::RemoveResizeHistory(int64_t epoch)
{
    const auto prefix = "bm_resize/" + std::to_string(epoch) + "/";
    bool removed = true;
    auto remove = [&](const std::string &key) {
        auto ret = _configStore->Remove(key, false);
        if (ret != SM_OK && ret != StoreErrorCode::NOT_EXIST) {
            SM_LOG_WARN("resize history cleanup will retry key:" << key << " ret:" << ret);
            removed = false;
        }
    };
    for (uint32_t rank = 0; rank < options_.rankSize; ++rank) {
        for (const auto *phase : {"prepared", "allocated", "mapped", "committed", "revoked", "released",
                                  "growth", "target"}) {
            remove(prefix + phase + "/" + std::to_string(rank));
        }
    }
    remove(prefix + "decision");
    return removed;
}

void SmemBmEntry::CleanupResizeHistory()
{
    if (options_.rank != 0) { return; }
    // A later successful prepare proves every caller has stopped reading the retired transaction.
    auto it = retiredResizeEpochs_.begin();
    while (it != retiredResizeEpochs_.end()) {
        if (*it < lastResizeEpoch_ && RemoveResizeHistory(*it)) {
            it = retiredResizeEpochs_.erase(it);
        } else {
            ++it;
        }
    }
}

Result SmemBmEntry::PrepareResize(uint64_t targetSize, std::vector<hybm_local_mem_extent_t> &extents)
{
    uint32_t n = 0;
    auto ret = hybm_query_local_extents(entity_, nullptr, 0, &n);
    SM_LOG_ERROR_RETURN_IT_IF_NOT_OK(ret, "resize query failed");
    extents.resize(n);
    ret = hybm_query_local_extents(entity_, extents.data(), n, &n);
    SM_LOG_ERROR_RETURN_IT_IF_NOT_OK(ret, "resize query failed");
    for (const auto &extent : extents) {
        SM_VALIDATE_RETURN(extent.offset >= targetSize || extent.size <= targetSize - extent.offset,
                           "resize target splits extent offset:" << extent.offset, SM_INVALID_PARAM);
    }
    return _configStore->Set(resizeKey_ + "target/" + std::to_string(options_.rank), std::to_string(targetSize));
}

Result SmemBmEntry::ExchangeResizeGrowth(uint64_t targetSize, hybm_mem_slice_t &newSlice)
{
    int ret = SM_OK;
    std::string data;
    if (targetSize > realHBMSize_) {
        newSlice = hybm_alloc_local_memory(entity_, HYBM_MEM_TYPE_DEVICE, targetSize - realHBMSize_, 0);
        if (newSlice == nullptr) { ret = SM_ERROR; SM_LOG_ERROR("resize physical allocation failed"); }
        if (newSlice != nullptr) {
            slices_.push_back(newSlice);
            hybm_exchange_info info{};
            ret = hybm_export(entity_, newSlice, 0, &info);
            sliceInfos_.push_back(info);
            data.assign(reinterpret_cast<const char *>(&info), sizeof(info));
        }
    }
    if (ret == SM_OK) { ret = _configStore->Set(resizeKey_ + "growth/" + std::to_string(options_.rank), data); }
    auto barrier = ResizeBarrier("allocated", ret);
    if (barrier != SM_OK) { return barrier; }
    for (uint32_t rank = 0; rank < options_.rankSize && ret == SM_OK; ++rank) {
        if (rank == options_.rank) { continue; }
        ret = _configStore->Get(resizeKey_ + "growth/" + std::to_string(rank), data,
                               options_.controlOperationTimeout * 1000);
        if (ret != SM_OK || data.empty()) { continue; }
        if (data.size() != sizeof(hybm_exchange_info)) { ret = SM_ERROR; break; }
        hybm_exchange_info info{};
        std::copy_n(data.data(), sizeof(info), reinterpret_cast<char *>(&info));
        ret = hybm_import(entity_, &info, 1, nullptr, 0);
        if (ret == SM_OK) { ret = hybm_mmap(entity_, 0); }
    }
    return ResizeBarrier("mapped", ret);
}

Result SmemBmEntry::RevokeResizePeers(uint64_t)
{
    int ret = SM_OK;
    for (uint32_t rank = 0; rank < options_.rankSize && ret == SM_OK; ++rank) {
        if (rank == options_.rank) { continue; }
        std::string data;
        ret = _configStore->Get(resizeKey_ + "target/" + std::to_string(rank), data,
                               options_.controlOperationTimeout * 1000);
        if (ret != SM_OK) { break; }
        uint64_t target = UINT64_MAX;
        std::istringstream(data) >> target;
        ret = hybm_trim_imported_memory(entity_, rank, target);
    }
    return ResizeBarrier("revoked", ret);
}

Result SmemBmEntry::CommitResizeLocal(uint64_t targetSize,
                                      const std::vector<hybm_local_mem_extent_t> &extents, hybm_mem_slice_t)
{
    auto ret = targetSize < realHBMSize_ ? hybm_trim_local_memory(entity_, targetSize) : SM_OK;
    if (ret == SM_OK) {
        for (const auto &extent : extents) {
            if (extent.offset < targetSize) { continue; }
            auto it = std::find(slices_.begin(), slices_.end(), extent.slice);
            if (it != slices_.end()) {
                sliceInfos_.erase(sliceInfos_.begin() + std::distance(slices_.begin(), it));
                slices_.erase(it);
            }
        }
        realHBMSize_ = targetSize;
    }
    return ResizeBarrier("released", ret);
}

Result SmemBmEntry::ResizeLocalMem(smem_bm_mem_type memType, uint64_t targetSize)
{
    std::lock_guard<std::mutex> lock(mutex_);
    SM_VALIDATE_RETURN(inited_ && !resizeFaulted_.load() && memType == SMEM_MEM_TYPE_DEVICE &&
                       hybm_get_soc_type() == HYBM_SOC_TYPE_310P &&
                       coreOptions_.bmDataOpType == HYBM_DOP_TYPE_SDMA &&
                       coreOptions_.maxDRAMSize == 0 && coreOptions_.hostVASpace == 0 &&
                       coreOptions_.maxHBMSize > 0 && registedSlice_.empty() &&
                       targetSize <= coreOptions_.maxHBMSize && targetSize % (2ULL << 20) == 0,
                       "unsupported or invalid BM resize target:" << targetSize, SM_INVALID_PARAM);
    SM_VALIDATE_RETURN(globalGroup_->IsJoined() && globalGroup_->GetRankSize() == options_.rankSize,
                       "resize requires all configured members joined", SM_ERROR);
    resizeActive_.store(true);
    auto ret = BeginResize();
    if (ret != SM_OK) {
        resizeFaulted_.store(true);
        resizeActive_.store(false);
        return ret;
    }
    resizeManaged_.store(true);
    std::vector<hybm_local_mem_extent_t> extents;
    ret = ResizeBarrier("prepared", PrepareResize(targetSize, extents));
    if (ret != SM_OK) {
        // No mapping was changed; all members keep their current committed capacity.
        if (options_.rank == 0) { retiredResizeEpochs_.push_back(lastResizeEpoch_); }
        resizeActive_.store(false);
        return ret;
    }
    CleanupResizeHistory();
    hybm_mem_slice_t newSlice = nullptr;
    ret = ExchangeResizeGrowth(targetSize, newSlice);
    if (ret == SM_OK) {
        auto decision = options_.rank == 0 ? _configStore->Set(resizeKey_ + "decision", "COMMIT") : SM_OK;
        ret = ResizeBarrier("committed", decision);
    }
    if (ret == SM_OK) { ret = RevokeResizePeers(targetSize); }
    if (ret == SM_OK) { ret = CommitResizeLocal(targetSize, extents, newSlice); }
    if (ret == SM_OK && options_.rank == 0) { retiredResizeEpochs_.push_back(lastResizeEpoch_); }
    resizeFaulted_.store(ret != SM_OK);
    resizeActive_.store(false);
    return ret;
}

} // namespace smem
} // namespace ock
