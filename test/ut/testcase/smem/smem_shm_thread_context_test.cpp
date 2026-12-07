#include <chrono>
#include <future>
#include <string>
#include <thread>
#include <unistd.h>
#include <gtest/gtest.h>
#include "smem_shm.h"
#include "smem_shm_entry_manager.h"
#include "smem_store_factory.h"

using namespace ock::smem;

TEST(SmemShmThreadContext, SameLogicalIdIsIndependentAndHandlesCanCrossThreads)
{
    smem_tls_config tls{};
    StoreFactory::SetTlsInfo(tls);
    const auto url = "tcp://127.0.0.1:" + std::to_string(43000 + getpid() % 1000);
    smem_shm_config_t config{};
    ASSERT_EQ(smem_shm_config_init(&config), SM_OK);
    config.shmInitTimeout = 3;
    auto &owner = SmemShmEntryManager::Instance();
    ASSERT_EQ(owner.Initialize(url.c_str(), 2, 0, 2, &config), SM_OK);
    SmemShmEntryPtr local;
    ASSERT_EQ(owner.CreateEntryById(7, local), SM_OK);
    std::promise<SmemShmEntryPtr> published;
    auto remoteEntry = published.get_future();
    std::promise<void> release;
    auto released = release.get_future();
    std::thread peer([&] {
        auto &manager = SmemShmEntryManager::Instance();
        auto peerConfig = config;
        peerConfig.startConfigStoreServer = false;
        const auto status = manager.Initialize(url.c_str(), 2, 1, 3, &peerConfig);
        EXPECT_EQ(status, SM_OK);
        SmemShmEntryPtr entry;
        if (status == SM_OK) { EXPECT_EQ(manager.CreateEntryById(7, entry), SM_OK); }
        published.set_value(entry);
        released.wait();
        SmemShmEntryPtr removed;
        EXPECT_NE(manager.GetEntryById(7, removed), SM_OK);
        manager.Destroy();
    });
    const bool ready = remoteEntry.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
    EXPECT_TRUE(ready);
    if (ready) {
        auto remote = remoteEntry.get();
        EXPECT_NE(remote, nullptr);
        EXPECT_NE(remote.Get(), local.Get());
        SmemShmEntryPtr found;
        if (remote != nullptr) {
            const auto handle = reinterpret_cast<uintptr_t>(remote.Get());
            EXPECT_EQ(owner.GetEntryByPtr(handle, found), SM_OK);
            EXPECT_EQ(found, remote);
            EXPECT_EQ(owner.RemoveEntryByPtr(handle), SM_OK);
        }
        EXPECT_EQ(owner.GetEntryById(7, found), SM_OK);
        EXPECT_EQ(found, local);
    }
    release.set_value();
    peer.join();
    EXPECT_NE(owner.Initialize(url.c_str(), 2, 1, 3, &config), SM_OK);
    owner.Destroy();
}

TEST(SmemShmThreadContext, HandleSurvivesCreatingThreadUntilExplicitDestroy)
{
    smem_tls_config tls{};
    StoreFactory::SetTlsInfo(tls);
    const auto url = "tcp://127.0.0.1:" + std::to_string(45000 + getpid() % 1000);
    auto created = std::async(std::launch::async, [&] {
        smem_shm_config_t config{};
        EXPECT_EQ(smem_shm_config_init(&config), SM_OK);
        config.shmInitTimeout = 3;
        auto &manager = SmemShmEntryManager::Instance();
        SmemShmEntryPtr entry;
        if (manager.Initialize(url.c_str(), 1, 0, 2, &config) == SM_OK) {
            EXPECT_EQ(manager.CreateEntryById(9, entry), SM_OK);
        }
        return entry;
    });
    auto entry = created.get();
    ASSERT_NE(entry, nullptr);
    auto &caller = SmemShmEntryManager::Instance();
    SmemShmEntryPtr found;
    const auto handle = reinterpret_cast<uintptr_t>(entry.Get());
    EXPECT_EQ(caller.GetEntryByPtr(handle, found), SM_OK);
    EXPECT_EQ(found, entry);
    EXPECT_EQ(smem_shm_destroy(reinterpret_cast<void *>(handle), 0), SM_OK);
    EXPECT_NE(caller.GetEntryByPtr(handle, found), SM_OK);
}
