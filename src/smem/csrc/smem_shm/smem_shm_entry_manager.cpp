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
#include "smem_shm_entry_manager.h"
#include "hybm.h"
#include <algorithm>
#include "smem_net_common.h"
#include "smem_store_factory.h"

namespace ock {
namespace smem {
namespace {
struct RegisteredShmEntry {
    SmemShmEntryPtr entry;
    std::shared_ptr<SmemShmEntryManager> owner;
};
struct ShmHandleRegistry {
    std::mutex mutex;
    std::map<uintptr_t, RegisteredShmEntry> entries;
};
ShmHandleRegistry &HandleRegistry()
{
    static auto *registry = new ShmHandleRegistry;
    return *registry;
}
} // namespace

SmemShmEntryManager &SmemShmEntryManager::Instance()
{
    static thread_local auto instance = std::make_shared<SmemShmEntryManager>();
    return *instance;
}

SmemShmEntryManager::~SmemShmEntryManager()
{
    Destroy();
}

Result SmemShmEntryManager::Initialize(const char *configStoreIpPort, uint32_t worldSize, uint32_t rankId,
                                       uint16_t deviceId, smem_shm_config_t *config)
{
    std::lock_guard<std::mutex> guard(entryMutex_);
    SM_VALIDATE_RETURN(config != nullptr, "invalid param, config is NULL", SM_INVALID_PARAM);
    SM_VALIDATE_RETURN(configStoreIpPort != nullptr, "invalid param, ipPort is NULL", SM_INVALID_PARAM);
    if (inited_) {
        SM_VALIDATE_RETURN(worldSize_ == worldSize && rankId_ == rankId && deviceId_ == deviceId &&
            storeUrl_ == configStoreIpPort && config_.flags == config->flags &&
            config_.sdmaProducerMask == config->sdmaProducerMask &&
            config_.startConfigStoreServer == config->startConfigStoreServer &&
            config_.shmInitTimeout == config->shmInitTimeout && config_.shmCreateTimeout == config->shmCreateTimeout &&
            config_.controlOperationTimeout == config->controlOperationTimeout,
            "SHMEM thread rank is already initialized with different parameters",
            SM_INVALID_PARAM);
        return SM_OK;
    }

    SM_VALIDATE_RETURN(config != nullptr, "invalid param, config is NULL", SM_INVALID_PARAM);
    SM_VALIDATE_RETURN(configStoreIpPort != nullptr, "invalid param, ipPort is NULL", SM_INVALID_PARAM);

    UrlExtraction option;
    std::string url(configStoreIpPort);
    auto urlRet = option.ExtractIpPortFromUrl(url);
    SM_VALIDATE_RETURN(urlRet == SM_OK, "ExtractIpPortFromUrl failed, url: " << url << " ret: " << urlRet,
                       SM_INVALID_PARAM);
    storeUrl_ = url;
    const auto retries = static_cast<int>(std::min<uint32_t>(config->shmInitTimeout, INT32_MAX));
    store_ = StoreFactory::CreateRankStoreByUrl(storeUrl_, worldSize, rankId,
        rankId == 0 && config->startConfigStoreServer, retries, storeService_);
    SM_VALIDATE_RETURN(store_ != nullptr,
                       "CreateStoreByUrl failed, storeUrl: " << storeUrl_ << " worldSize: " << worldSize
                                                             << " rankId: " << rankId
                                                             << " reason: " << StoreFactory::GetFailedReason(),
                       SM_ERROR);

    config_ = *config;
    deviceId_ = deviceId;
    worldSize_ = worldSize;
    rankId_ = rankId;
    inited_ = true;
    return SM_OK;
}

Result SmemShmEntryManager::CreateEntryById(uint32_t id, SmemShmEntryPtr &entry /* out */)
{
    std::lock_guard<std::mutex> guard(entryMutex_);
    /* look up the shm entry exists or not with lock */
    SM_ASSERT_RETURN(inited_, SM_NOT_STARTED);
    auto iter = entryIdMap_.find(id);
    if (iter != entryIdMap_.end()) {
        SM_LOG_WARN("unable to create shm entry as already exists, id: " << id);
        return SM_DUPLICATED_OBJECT;
    }

    /* create new shm entry */
    auto tmpEntry = SmMakeRef<SmemShmEntry>(id);
    SM_ASSERT_RETURN(tmpEntry != nullptr, SM_NEW_OBJECT_FAILED);

    /* add into set and map */
    entryIdMap_.emplace(id, tmpEntry);
    ptr2EntryMap_.emplace(reinterpret_cast<uintptr_t>(tmpEntry.Get()), tmpEntry);

    /* assign out object ptr */
    entry = tmpEntry;
    entry->SetConfig(config_);
    entry->SetDeviceContext(deviceContext_);
    entry->SetGeneration(deferred_ ? ++generations_[id] : 0);
    {
        std::lock_guard<std::mutex> registryLock(HandleRegistry().mutex);
        HandleRegistry().entries.emplace(reinterpret_cast<uintptr_t>(entry.Get()),
            RegisteredShmEntry{entry, shared_from_this()});
    }

    SM_LOG_DEBUG("create new shm entry success, id: " << id);
    return SM_OK;
}

Result SmemShmEntryManager::GetEntryByPtr(uintptr_t ptr, SmemShmEntryPtr &entry)
{
    std::lock_guard<std::mutex> lock(HandleRegistry().mutex);
    auto found = HandleRegistry().entries.find(ptr);
    if (found != HandleRegistry().entries.end()) {
        entry = found->second.entry;
        return SM_OK;
    }
    SM_LOG_DEBUG("SHMEM handle not registered ptr:" << ptr);
    return inited_ ? SM_OBJECT_NOT_EXISTS : SM_NOT_STARTED;
}

Result SmemShmEntryManager::GetEntryById(uint32_t id, SmemShmEntryPtr &entry)
{
    std::lock_guard<std::mutex> guard(entryMutex_);
    /* look up the shm entry exists or not with lock */
    SM_ASSERT_RETURN(inited_, SM_NOT_STARTED);
    auto iter = entryIdMap_.find(id);
    if (iter != entryIdMap_.end()) {
        entry = iter->second;
        return SM_OK;
    }

    SM_LOG_DEBUG("not found shm entry with id " << id);
    return SM_OBJECT_NOT_EXISTS;
}

Result SmemShmEntryManager::RemoveEntryByPtr(uintptr_t ptr)
{
    std::shared_ptr<SmemShmEntryManager> owner;
    {
        std::lock_guard<std::mutex> lock(HandleRegistry().mutex);
        auto found = HandleRegistry().entries.find(ptr);
        if (found != HandleRegistry().entries.end()) { owner = found->second.owner; }
    }
    if (!owner) {
        SM_LOG_DEBUG("SHMEM handle owner not registered ptr:" << ptr);
        return inited_ ? SM_OBJECT_NOT_EXISTS : SM_NOT_STARTED;
    }
    SmemShmEntryPtr entry;
    {
        std::lock_guard<std::mutex> lock(owner->entryMutex_);
        std::lock_guard<std::mutex> registryLock(HandleRegistry().mutex);
        auto found = HandleRegistry().entries.find(ptr);
        if (found == HandleRegistry().entries.end()) { return SM_OBJECT_NOT_EXISTS; }
        entry = found->second.entry;
        owner->ptr2EntryMap_.erase(ptr);
        owner->entryIdMap_.erase(entry->Id());
        HandleRegistry().entries.erase(found);
    }
    return SM_OK;
}

Result SmemShmEntryManager::PrepareLegacyHybm()
{
    if (hybmInited_) { return SM_OK; }
    auto flags = static_cast<uint64_t>(config_.flags) | HYBM_FLAG_INIT_SHMEM_META;
    auto ret = hybm_init(deviceId_, flags);
    if (ret != 0) {
        SM_LOG_ERROR("SHMEM HYBM initialization failed rank:" << rankId_ << " device:" << deviceId_ << " ret:" << ret);
        return ret;
    }
    hybmInited_ = true;
    return SM_OK;
}

struct TransportAddressExchange {
    uint32_t rankId;
    uint64_t address;
    TransportAddressExchange() : TransportAddressExchange{0, 0} {}
    TransportAddressExchange(uint32_t rk, uint64_t addr) : rankId{rk}, address{addr} {}
};

void SmemShmEntryManager::Destroy()
{
    std::lock_guard<std::mutex> guard(entryMutex_);
    // Remove public handles before releasing rank-owned resources.
    {
        std::lock_guard<std::mutex> registryLock(HandleRegistry().mutex);
        for (const auto &entry : ptr2EntryMap_) { HandleRegistry().entries.erase(entry.first); }
    }
    mf::HybmShmContextGuard context(deviceContext_);
    ptr2EntryMap_.clear();
    entryIdMap_.clear();
    inited_ = false;
    if (hybmInited_) { hybm_uninit(); }
    hybmInited_ = false;
    deferred_ = false;
    deviceContext_ = nullptr;
    generations_.clear();
    store_ = nullptr;
    if (storeService_) { storeService_.reset(); }
    else { StoreFactory::DestroyStore(storeUrl_); }
}
} // namespace smem
} // namespace ock
