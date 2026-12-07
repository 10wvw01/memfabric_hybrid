#include <array>
#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <unistd.h>
#include <gtest/gtest.h>
#include "smem_store_factory.h"

using namespace ock::smem;

namespace {
std::string RankStoreUrl()
{
    static std::atomic<uint32_t> next{0};
    return "tcp://127.0.0.1:" + std::to_string(41000 + getpid() % 1000 + next.fetch_add(1));
}

struct RankStores {
    std::array<std::shared_ptr<RankStoreService>, 2> services;
    std::array<StorePtr, 2> clients;
    ~RankStores()
    {
        clients[0] = nullptr;
        clients[1] = nullptr;
        services[0].reset();
        services[1].reset();
    }
};

void DisableTls()
{
    smem_tls_config tls{};
    StoreFactory::SetTlsInfo(tls);
}
} // namespace

TEST(SmemRankStoreThreads, RankOneCanConnectWhileRankZeroStartsServer)
{
    DisableTls();
    RankStores stores;
    const auto url = RankStoreUrl();
    auto rankOne = std::async(std::launch::async, [&] {
        stores.clients[1] = StoreFactory::CreateRankStoreByUrl(url, 2, 1, false, 10, stores.services[1]);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    stores.clients[0] = StoreFactory::CreateRankStoreByUrl(url, 2, 0, true, 10, stores.services[0]);
    ASSERT_EQ(rankOne.wait_for(std::chrono::seconds(10)), std::future_status::ready);
    rankOne.get();
    ASSERT_NE(stores.clients[0], nullptr);
    ASSERT_NE(stores.clients[1], nullptr);
    EXPECT_NE(stores.clients[0].Get(), stores.clients[1].Get());
    EXPECT_EQ(stores.services[0], stores.services[1]);
    ASSERT_EQ(stores.clients[0]->Set("rank-zero", std::string("payload-zero")), SM_OK);
    ASSERT_EQ(stores.clients[1]->Set("rank-one", std::string("payload-one")), SM_OK);
    std::string result;
    ASSERT_EQ(stores.clients[0]->Get("rank-one", result, 1000), SM_OK);
    EXPECT_EQ(result, "payload-one");
    ASSERT_EQ(stores.clients[1]->Get("rank-zero", result, 1000), SM_OK);
    EXPECT_EQ(result, "payload-zero");
}

TEST(SmemRankStoreThreads, RemainingRankKeepsServerAlive)
{
    DisableTls();
    RankStores stores;
    const auto url = RankStoreUrl();
    stores.clients[0] = StoreFactory::CreateRankStoreByUrl(url, 2, 0, true, 10, stores.services[0]);
    stores.clients[1] = StoreFactory::CreateRankStoreByUrl(url, 2, 1, false, 10, stores.services[1]);
    ASSERT_NE(stores.clients[0], nullptr);
    ASSERT_NE(stores.clients[1], nullptr);
    stores.clients[0] = nullptr;
    stores.services[0].reset();
    ASSERT_EQ(stores.clients[1]->Set("after-rank-zero-exit", std::string("alive")), SM_OK);
    std::string result;
    ASSERT_EQ(stores.clients[1]->Get("after-rank-zero-exit", result, 1000), SM_OK);
    EXPECT_EQ(result, "alive");
}

TEST(SmemRankStoreThreads, EndpointCanBeRecreatedAfterAllRanksExit)
{
    DisableTls();
    const auto url = RankStoreUrl();
    for (uint32_t cycle = 0; cycle < 2; ++cycle) {
        RankStores stores;
        stores.clients[0] = StoreFactory::CreateRankStoreByUrl(url, 2, 0, true, 10, stores.services[0]);
        stores.clients[1] = StoreFactory::CreateRankStoreByUrl(url, 2, 1, false, 10, stores.services[1]);
        ASSERT_NE(stores.clients[0], nullptr);
        ASSERT_NE(stores.clients[1], nullptr);
        int64_t value = 0;
        ASSERT_EQ(stores.clients[0]->Add("new-session-counter", 1, value), SM_OK);
        EXPECT_EQ(value, 1);
        ASSERT_EQ(stores.clients[1]->Add("new-session-counter", 1, value), SM_OK);
        EXPECT_EQ(value, 2);
    }
}
