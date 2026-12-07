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
#ifndef SMEM_SMEM_SHM_ENTRY_MANAGER_H
#define SMEM_SMEM_SHM_ENTRY_MANAGER_H

#include "smem_common_includes.h"
#include "smem_shm_entry.h"
#include "smem_config_store.h"
#include "smem_store_factory.h"

namespace ock {
namespace smem {
class SmemShmEntryManager : public std::enable_shared_from_this<SmemShmEntryManager> {
public:
    static SmemShmEntryManager &Instance();

public:
    SmemShmEntryManager() = default;
    ~SmemShmEntryManager();

    SmemShmEntryManager(const SmemShmEntryManager &) = delete;
    SmemShmEntryManager(SmemShmEntryManager &&) = delete;
    SmemShmEntryManager &operator=(const SmemShmEntryManager &) = delete;
    SmemShmEntryManager &operator=(SmemShmEntryManager &&) = delete;

    Result Initialize(const char *configStoreIpPort, uint32_t worldSize, uint32_t rankId, uint16_t deviceId,
                      smem_shm_config_t *config);
    Result CreateEntryById(uint32_t id, SmemShmEntryPtr &entry);
    Result GetEntryByPtr(uintptr_t ptr, SmemShmEntryPtr &entry);
    Result GetEntryById(uint32_t id, SmemShmEntryPtr &entry);
    Result RemoveEntryByPtr(uintptr_t ptr);

    uint16_t GetDeviceId() const;

    StorePtr GetStoreClient() const;

    void Destroy();
    Result PrepareLegacyHybm();
    bool Deferred() const { return deferred_; }
    void SetDeferred(bool value) { deferred_ = value; }
    void SetDeviceContext(void *value) { deviceContext_ = value; }
    bool Matches(uint32_t size, uint32_t rank) const { return worldSize_ == size && rankId_ == rank; }
    const std::string &StoreUrl() const { return storeUrl_; }

private:
    std::mutex entryMutex_;
    std::map<uintptr_t, SmemShmEntryPtr> ptr2EntryMap_; /* lookup entry by ptr */
    std::map<uint32_t, SmemShmEntryPtr> entryIdMap_;    /* deduplicate entry by id */
    smem_shm_config_t config_{};
    uint16_t deviceId_ = 0;
    void *deviceContext_{nullptr};
    bool inited_ = false;
    bool deferred_ = false;
    bool hybmInited_ = false;
    uint32_t worldSize_ = 0;
    uint32_t rankId_ = 0;
    std::map<uint32_t, uint64_t> generations_;
    std::shared_ptr<RankStoreService> storeService_;
    std::string storeUrl_;

    StorePtr store_ = nullptr;
};

inline uint16_t SmemShmEntryManager::GetDeviceId() const
{
    return deviceId_;
}

inline StorePtr SmemShmEntryManager::GetStoreClient() const
{
    return store_;
}

} // namespace smem
} // namespace ock

#endif // SMEM_SMEM_SHM_ENTRY_MANAGER_H
