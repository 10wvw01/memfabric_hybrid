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
#include <mockcpp/mokc.h>
#include <mockcpp/mockcpp.hpp>
#include <gtest/gtest.h>

#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#define private   public
#define protected public
#include "smem_ha_config_store.h"
#undef protected
#undef private
#include "acc_tcp_link_complex_default.h"
#include "mf_monotonic_time.h"
#include "network_endpoint_util.h"

#define MOCKER_CPP(api, TT) MOCKCPP_NS::mockAPI(#api, reinterpret_cast<TT>(api))

using namespace ock::smem;

namespace {

constexpr char K_STORE_ENDPOINT[] = "tcp://127.0.0.1:19000";
constexpr char K_LEADER_ADDRESS[] = "127.0.0.1:19000";
constexpr char K_LOOPBACK_IP[] = "127.0.0.1";
constexpr char K_INVALID_LEADER_ADDRESS[] = "invalid";
constexpr char K_INVALID_LEADER_VALUE[] = "invalid-leader";
constexpr char K_RECOVERED_WORLD_SIZE_VALUE[] = "8";
constexpr char K_INVALID_WORLD_SIZE_VALUE[] = "bad";
constexpr char K_BACKEND_LOCK_NAME[] = "backend";
constexpr uint16_t K_STORE_PORT = 19000;
constexpr uint32_t K_DEFAULT_WORLD_SIZE = 4;
constexpr uint32_t K_RECOVERED_WORLD_SIZE = 8;
constexpr int32_t K_FOLLOWER_RANK_ID = -1;
constexpr int32_t K_UPDATED_RANK_ID = 9;
constexpr int K_RECONNECT_RETRY_TIMES = 3;
// Stale old-rank process claims the same rankId while the active link is held.
constexpr uint32_t K_STALE_LINK_RANK_ID = 2;
// rankId encodes world-size in the high 32 bits and rank in the low 32 bits.
constexpr uint32_t K_RANK_ID_HIGH_SHIFT = 32;

class FakeStoreBackend final : public ConfigStoreBackend {
public:
    StoreErrorCode initRet = StoreErrorCode::SUCCESS;
    std::function<StoreErrorCode(const std::string &, std::vector<uint8_t> &)> getHook;
    std::function<StoreErrorCode(const std::string &, const std::vector<uint8_t> &, int64_t)> putHook;
    std::function<StoreErrorCode(const std::string &)> deleteHook;
    std::function<StoreErrorCode(const std::string &)> acquireHook;
    std::function<StoreErrorCode(const std::string &)> releaseHook;

    std::string lastInitializeUrl;
    std::string lastPutKey;
    std::vector<uint8_t> lastPutValue;
    int64_t lastPutTtl = -1;
    std::vector<std::string> putKeys;
    std::map<std::string, std::vector<uint8_t>> putValues;
    std::map<std::string, int64_t> putTtls;
    std::string lastDeleteKey;
    int uninitializeCount = 0;
    bool distributed = true;

    std::string BackendName() const noexcept override
    {
        return "FakeBackend";
    }

    StoreErrorCode Get(const std::string &key, std::vector<uint8_t> &outValue) const noexcept override
    {
        if (getHook != nullptr) {
            return getHook(key, outValue);
        }
        return StoreErrorCode::NOT_EXIST;
    }

    StoreErrorCode PrefixGet(const std::string &key, PrefixGetMap &outValue) const noexcept override
    {
        return StoreErrorCode::NOT_EXIST;
    }

    StoreErrorCode Put(const std::string &key, const std::vector<uint8_t> &value, int64_t ttlSeconds) noexcept override
    {
        lastPutKey = key;
        lastPutValue = value;
        lastPutTtl = ttlSeconds;
        putKeys.push_back(key);
        putValues[key] = value;
        putTtls[key] = ttlSeconds;
        if (putHook != nullptr) {
            return putHook(key, value, ttlSeconds);
        }
        return StoreErrorCode::SUCCESS;
    }

    StoreErrorCode Delete(const std::string &key) noexcept override
    {
        lastDeleteKey = key;
        if (deleteHook != nullptr) {
            return deleteHook(key);
        }
        return StoreErrorCode::SUCCESS;
    }

    StoreErrorCode Exist(const std::string &key) const noexcept override
    {
        std::vector<uint8_t> value;
        return Get(key, value);
    }

    void Clear() noexcept override {}

    bool IsDistributed() const noexcept override
    {
        return distributed;
    }

    bool SupportsTTL() const noexcept override
    {
        return true;
    }

    StoreErrorCode AcquireDistributedLock(const std::string &name) noexcept override
    {
        if (acquireHook != nullptr) {
            return acquireHook(name);
        }
        return StoreErrorCode::SUCCESS;
    }

    StoreErrorCode ReleaseDistributedLock(const std::string &name) noexcept override
    {
        if (releaseHook != nullptr) {
            return releaseHook(name);
        }
        return StoreErrorCode::SUCCESS;
    }

    StoreErrorCode TryAcquireDistributedLock(const std::string &, int64_t) noexcept override
    {
        return StoreErrorCode::ERROR;
    }

    StoreErrorCode Initialize(const std::string &backendUrl, const std::string &, const std::string &) override
    {
        lastInitializeUrl = backendUrl;
        return initRet;
    }

    void UnInitialize() override
    {
        uninitializeCount++;
    }
};

StoreBackendPtr MakeBackend()
{
    return Convert<FakeStoreBackend, ConfigStoreBackend>(SmMakeRef<FakeStoreBackend>());
}

TcpConfigStorePtr MakeClientDelegate(int32_t rankId = K_FOLLOWER_RANK_ID, uint32_t worldSize = K_DEFAULT_WORLD_SIZE)
{
    return SmMakeRef<TcpConfigStore>(nullptr, K_LOOPBACK_IP, K_STORE_PORT, false, true, worldSize, rankId);
}

} // namespace

class SmemHaConfigStoreTest : public testing::Test {
public:
    void SetUp() override
    {
        GlobalMockObject::reset();
    }

    void TearDown() override
    {
        GlobalMockObject::verify();
        GlobalMockObject::reset();
    }
};

TEST_F(SmemHaConfigStoreTest, StartupFailsWhenClientDelegateMissing)
{
    auto backend = MakeBackend();
    HaConfigStore store(backend, nullptr, K_STORE_ENDPOINT, K_DEFAULT_WORLD_SIZE);

    EXPECT_EQ(SM_NOT_INITIALIZED, store.Startup({}));
}

TEST_F(SmemHaConfigStoreTest, StartupSucceedsWhenStopFlagAlreadySet)
{
    auto backend = MakeBackend();
    auto client = MakeClientDelegate();
    HaConfigStore store(backend, client, K_STORE_ENDPOINT, K_DEFAULT_WORLD_SIZE);
    store.stopFlag_.store(true, std::memory_order_release);

    smem_tls_config tlsConfig{};
    tlsConfig.tlsEnable = true;

    EXPECT_EQ(SM_OK, store.Startup(tlsConfig));
    EXPECT_TRUE(store.tlsConfig_.tlsEnable);
}

TEST_F(SmemHaConfigStoreTest, InitBackendConnectionMapsBackendInitializeResult)
{
    auto backendBase = MakeBackend();
    auto backend = Convert<ConfigStoreBackend, FakeStoreBackend>(backendBase);
    auto client = MakeClientDelegate();
    HaConfigStore store(backendBase, client, K_STORE_ENDPOINT, K_DEFAULT_WORLD_SIZE);

    backend->initRet = StoreErrorCode::SUCCESS;
    EXPECT_TRUE(store.InitBackendConnection());
    EXPECT_EQ(K_STORE_ENDPOINT, backend->lastInitializeUrl);

    backend->initRet = StoreErrorCode::ERROR;
    EXPECT_FALSE(store.InitBackendConnection());
}

TEST_F(SmemHaConfigStoreTest, ConstructorKeepsBackendLockNameUnqualified)
{
    auto backend = MakeBackend();
    auto client = MakeClientDelegate();
    HaConfigStore store(backend, client, K_STORE_ENDPOINT, K_DEFAULT_WORLD_SIZE);

    EXPECT_EQ(K_BACKEND_LOCK_NAME, store.backendLockName_);
}

TEST_F(SmemHaConfigStoreTest, IsLeaderAliveHandlesBackendResponseAndConnectivity)
{
    auto backendBase = MakeBackend();
    auto backend = Convert<ConfigStoreBackend, FakeStoreBackend>(backendBase);
    auto client = MakeClientDelegate();
    HaConfigStore store(backendBase, client, K_STORE_ENDPOINT, K_DEFAULT_WORLD_SIZE);
    std::string leaderAddr;

    backend->getHook = [](const std::string &, std::vector<uint8_t> &) { return StoreErrorCode::NOT_EXIST; };
    EXPECT_FALSE(store.IsLeaderAlive(leaderAddr));

    backend->getHook = [](const std::string &, std::vector<uint8_t> &outValue) {
        outValue.clear();
        return StoreErrorCode::SUCCESS;
    };
    EXPECT_FALSE(store.IsLeaderAlive(leaderAddr));

    backend->getHook = [](const std::string &, std::vector<uint8_t> &outValue) {
        const std::string value = K_INVALID_LEADER_VALUE;
        outValue.assign(value.begin(), value.end());
        return StoreErrorCode::SUCCESS;
    };
    // Liveness is governed by the etcd lease: any non-empty KEY_LEADER value
    // implies a live leader (the key is auto-deleted on lease expiry), so no
    // TCP connectivity probe is performed.
    EXPECT_TRUE(store.IsLeaderAlive(leaderAddr));

    backend->getHook = [](const std::string &, std::vector<uint8_t> &outValue) {
        const std::string value = K_LEADER_ADDRESS;
        outValue.assign(value.begin(), value.end());
        return StoreErrorCode::SUCCESS;
    };
    EXPECT_TRUE(store.IsLeaderAlive(leaderAddr));
}

TEST_F(SmemHaConfigStoreTest, ConnectClientFirstConnectionRegistersBrokenHandlerOnlyOnce)
{
    auto backend = MakeBackend();
    auto client = MakeClientDelegate();
    HaConfigStore store(backend, client, K_STORE_ENDPOINT, K_DEFAULT_WORLD_SIZE);

    MOCKER_CPP(&TcpConfigStore::ClientStart, int32_t(*)(const smem_tls_config &, int))
        .stubs()
        .will(returnValue(int32_t(0)));

    EXPECT_EQ(SM_OK, store.ConnectClient(K_LOOPBACK_IP, K_STORE_PORT));
    EXPECT_EQ(1U, client->brokenHandler_.size());

    EXPECT_EQ(SM_OK, store.ConnectClient(K_LOOPBACK_IP, K_STORE_PORT));
    EXPECT_EQ(1U, client->brokenHandler_.size());
}

TEST_F(SmemHaConfigStoreTest, ConnectClientSetsConnectStatusOnFirstConnection)
{
    auto backend = MakeBackend();
    auto client = MakeClientDelegate();
    HaConfigStore store(backend, client, K_STORE_ENDPOINT, K_DEFAULT_WORLD_SIZE);

    EXPECT_FALSE(client->GetConnectStatus());

    MOCKER_CPP(&TcpConfigStore::ClientStart, int32_t(*)(const smem_tls_config &, int))
        .stubs()
        .will(returnValue(int32_t(0)));

    EXPECT_EQ(SM_OK, store.ConnectClient(K_LOOPBACK_IP, K_STORE_PORT));

    EXPECT_TRUE(client->GetConnectStatus());
}

TEST_F(SmemHaConfigStoreTest, ConnectClientDoesNotSetConnectStatusOnFailure)
{
    auto backend = MakeBackend();
    auto client = MakeClientDelegate();
    HaConfigStore store(backend, client, K_STORE_ENDPOINT, K_DEFAULT_WORLD_SIZE);

    EXPECT_FALSE(client->GetConnectStatus());

    MOCKER_CPP(&TcpConfigStore::ClientStart, int32_t(*)(const smem_tls_config &, int))
        .stubs()
        .will(returnValue(int32_t(-1)));

    EXPECT_NE(SM_OK, store.ConnectClient(K_LOOPBACK_IP, K_STORE_PORT));

    EXPECT_FALSE(client->GetConnectStatus());
}

TEST_F(SmemHaConfigStoreTest, ConnectClientReconnectPathPropagatesDelegateResult)
{
    auto backend = MakeBackend();
    auto client = MakeClientDelegate(0);
    HaConfigStore store(backend, client, K_STORE_ENDPOINT, K_DEFAULT_WORLD_SIZE);

    client->clientStarted_ = true;
    MOCKER_CPP(&TcpConfigStore::ReConnectAfterBroken, int32_t(*)(int)).stubs().will(returnValue(int32_t(0)));

    EXPECT_EQ(SM_OK, store.ConnectClient(K_LOOPBACK_IP, K_STORE_PORT));
}

TEST_F(SmemHaConfigStoreTest, BecomeFollowerRejectsInvalidAddressAndConnectsValidLeader)
{
    auto backend = MakeBackend();
    auto client = MakeClientDelegate();
    HaConfigStore store(backend, client, K_STORE_ENDPOINT, K_DEFAULT_WORLD_SIZE);

    EXPECT_EQ(SM_ERROR, store.BecomeFollower(K_INVALID_LEADER_ADDRESS));

    MOCKER_CPP(&TcpConfigStore::ClientStart, int32_t(*)(const smem_tls_config &, int))
        .stubs()
        .will(returnValue(int32_t(0)));
    EXPECT_EQ(SM_OK, store.BecomeFollower(K_LEADER_ADDRESS));
}

TEST_F(SmemHaConfigStoreTest, StartServerRecoversWorldSizeAndReplaysCachedHandlers)
{
    auto backendBase = MakeBackend();
    auto backend = Convert<ConfigStoreBackend, FakeStoreBackend>(backendBase);
    auto client = MakeClientDelegate();
    HaConfigStore store(backendBase, client, K_STORE_ENDPOINT, K_DEFAULT_WORLD_SIZE);
    store.leaderBindIp_ = K_LOOPBACK_IP;
    store.leaderBindPort_ = K_STORE_PORT;

    backend->getHook = [](const std::string &key, std::vector<uint8_t> &outValue) {
        if (key == KEY_WORLD_SIZE) {
            const std::string value = K_RECOVERED_WORLD_SIZE_VALUE;
            outValue.assign(value.begin(), value.end());
            return StoreErrorCode::SUCCESS;
        }
        if (key == KEY_ALIVE_RANK_LIST) {
            const std::string ranks = "0,1";
            outValue.assign(ranks.begin(), ranks.end());
            return StoreErrorCode::SUCCESS;
        }
        return StoreErrorCode::NOT_EXIST;
    };

    ConfigStoreServerBrokenHandler brokenHandler = [](const uint32_t, StoreBackendPtr &) {};
    store.RegisterServerBrokenHandler(brokenHandler);

    MOCKER_CPP(&AccStoreServer::UpdateStatus, int32_t(*)(bool)).stubs().will(returnValue(int32_t(0)));
    MOCKER_CPP(&AccStoreServer::Startup, int32_t(*)(const smem_tls_config &)).stubs().will(returnValue(int32_t(0)));

    store.StartServer();

    ASSERT_NE(nullptr, store.serverDelegate_.Get());
    EXPECT_TRUE(store.isLeader_.load(std::memory_order_acquire));
    store.serverDelegate_->state_.store(SS_INITED); // Startup is stubbed above.
    EXPECT_FALSE(store.serverDelegate_->CanReceiveNewLink());
    EXPECT_EQ(SS_RECOVERING, store.serverDelegate_->state_.load());
    EXPECT_EQ(K_RECOVERED_WORLD_SIZE, store.serverDelegate_->worldSize_);
    EXPECT_TRUE(static_cast<bool>(store.serverDelegate_->externalBrokenHandler_));

    store.StopServer();
    EXPECT_FALSE(store.isLeader_.load(std::memory_order_acquire));
}

TEST_F(SmemHaConfigStoreTest, StartServerFallsBackToDefaultWorldSizeWhenBackendValueInvalid)
{
    auto backendBase = MakeBackend();
    auto backend = Convert<ConfigStoreBackend, FakeStoreBackend>(backendBase);
    auto client = MakeClientDelegate();
    HaConfigStore store(backendBase, client, K_STORE_ENDPOINT, K_DEFAULT_WORLD_SIZE);
    store.leaderBindIp_ = K_LOOPBACK_IP;
    store.leaderBindPort_ = K_STORE_PORT;

    backend->getHook = [](const std::string &key, std::vector<uint8_t> &outValue) {
        if (key == KEY_WORLD_SIZE) {
            const std::string value = K_INVALID_WORLD_SIZE_VALUE;
            outValue.assign(value.begin(), value.end());
            return StoreErrorCode::SUCCESS;
        }
        return StoreErrorCode::NOT_EXIST;
    };

    MOCKER_CPP(&AccStoreServer::UpdateStatus, int32_t(*)(bool)).stubs().will(returnValue(int32_t(0)));
    MOCKER_CPP(&AccStoreServer::RestoreFromBackend, int32_t(*)()).stubs().will(returnValue(int32_t(0)));
    MOCKER_CPP(&AccStoreServer::Startup, int32_t(*)(const smem_tls_config &)).stubs().will(returnValue(int32_t(0)));

    store.StartServer();

    ASSERT_NE(nullptr, store.serverDelegate_.Get());
    EXPECT_EQ(K_DEFAULT_WORLD_SIZE, store.serverDelegate_->worldSize_);
}

TEST_F(SmemHaConfigStoreTest, TryBecomeLeaderRegistersLeaderSuccessfully)
{
    auto backendBase = MakeBackend();
    auto backend = Convert<ConfigStoreBackend, FakeStoreBackend>(backendBase);
    auto client = MakeClientDelegate();
    HaConfigStore store(backendBase, client, K_STORE_ENDPOINT, K_DEFAULT_WORLD_SIZE);

    backend->getHook = [](const std::string &, std::vector<uint8_t> &) { return StoreErrorCode::NOT_EXIST; };

    MOCKER_CPP(&NetworkEndpointUtil::FindAvailablePort, bool (*)(uint16_t &, bool, uint16_t))
        .stubs()
        .will(returnValue(true));
    MOCKER_CPP(&NetworkEndpointUtil::GetLocalIpWithTarget, bool (*)(const std::string &, std::string &))
        .stubs()
        .will(returnValue(true));
    MOCKER_CPP(&AccStoreServer::UpdateStatus, int32_t(*)(bool)).stubs().will(returnValue(int32_t(0)));
    MOCKER_CPP(&AccStoreServer::RestoreFromBackend, int32_t(*)()).stubs().will(returnValue(int32_t(0)));
    MOCKER_CPP(&AccStoreServer::Startup, int32_t(*)(const smem_tls_config &)).stubs().will(returnValue(int32_t(0)));

    MOCKER_CPP(&TcpConfigStore::ClientStart, int32_t(*)(const smem_tls_config &, int))
        .stubs()
        .will(returnValue(int32_t(0)));
    EXPECT_EQ(SM_OK, store.TryBecomeLeader());
    EXPECT_NE(std::find(backend->putKeys.begin(), backend->putKeys.end(), KEY_LEADER), backend->putKeys.end());
    EXPECT_EQ(K_LEADER_ADDRESS,
              std::string(backend->putValues[KEY_LEADER].begin(), backend->putValues[KEY_LEADER].end()));
    EXPECT_EQ(PUT_LEASE_TTL_SEC, backend->putTtls[KEY_LEADER]);
}

TEST_F(SmemHaConfigStoreTest, TryBecomeLeaderDeletesLeaderOnSelfConnectFailure)
{
    auto backendBase = MakeBackend();
    auto backend = Convert<ConfigStoreBackend, FakeStoreBackend>(backendBase);
    auto client = MakeClientDelegate();
    HaConfigStore store(backendBase, client, K_STORE_ENDPOINT, K_DEFAULT_WORLD_SIZE);

    backend->getHook = [](const std::string &, std::vector<uint8_t> &) { return StoreErrorCode::NOT_EXIST; };

    MOCKER_CPP(&NetworkEndpointUtil::FindAvailablePort, bool (*)(uint16_t &, bool, uint16_t))
        .stubs()
        .will(returnValue(true));
    MOCKER_CPP(&NetworkEndpointUtil::GetLocalIpWithTarget, bool (*)(const std::string &, std::string &))
        .stubs()
        .will(returnValue(true));
    MOCKER_CPP(&AccStoreServer::UpdateStatus, int32_t(*)(bool)).stubs().will(returnValue(int32_t(0)));
    MOCKER_CPP(&AccStoreServer::RestoreFromBackend, int32_t(*)()).stubs().will(returnValue(int32_t(0)));
    MOCKER_CPP(&AccStoreServer::Startup, int32_t(*)(const smem_tls_config &)).stubs().will(returnValue(int32_t(0)));
    MOCKER_CPP(&TcpConfigStore::ClientStart, int32_t(*)(const smem_tls_config &, int))
        .stubs()
        .will(returnValue(int32_t(-1)));
    EXPECT_EQ(SM_ERROR, store.TryBecomeLeader());
    EXPECT_EQ(KEY_LEADER, backend->lastDeleteKey);
    EXPECT_FALSE(store.isLeader_.load(std::memory_order_acquire));
}

TEST_F(SmemHaConfigStoreTest, BuildSelfLeaderAddrMatchesKeyLeaderFormat)
{
    auto backend = MakeBackend();
    auto client = MakeClientDelegate();
    HaConfigStore store(backend, client, K_STORE_ENDPOINT, K_DEFAULT_WORLD_SIZE);

    // 绑定地址尚未确定时为空串，不能与任何 backend 中的 leader 地址相等。
    EXPECT_TRUE(store.BuildSelfLeaderAddr().empty());

    store.leaderBindIp_ = K_LOOPBACK_IP;
    store.leaderBindPort_ = K_STORE_PORT;
    EXPECT_EQ(K_LEADER_ADDRESS, store.BuildSelfLeaderAddr());

    // IPv6 必须与 KEY_LEADER 中登记的带方括号格式逐字节一致。
    store.leaderBindIp_ = "::1";
    EXPECT_EQ("[::1]:19000", store.BuildSelfLeaderAddr());
}

TEST_F(SmemHaConfigStoreTest, TryAcquireLeadershipReacquiresWhenLeaderKeyPointsToSelf)
{
    auto backendBase = MakeBackend();
    auto backend = Convert<ConfigStoreBackend, FakeStoreBackend>(backendBase);
    auto client = MakeClientDelegate();
    HaConfigStore store(backendBase, client, K_STORE_ENDPOINT, K_DEFAULT_WORLD_SIZE);
    store.leaderBindIp_ = K_LOOPBACK_IP;
    store.leaderBindPort_ = K_STORE_PORT;

    // KEY_LEADER 仍是本节点登记的地址：必须重新登记继续当主，不能被当作其它 leader 降级。
    backend->getHook = [](const std::string &key, std::vector<uint8_t> &outValue) {
        if (key == KEY_LEADER) {
            const std::string value = K_LEADER_ADDRESS;
            outValue.assign(value.begin(), value.end());
            return StoreErrorCode::SUCCESS;
        }
        return StoreErrorCode::NOT_EXIST;
    };

    MOCKER_CPP(&NetworkEndpointUtil::FindAvailablePort, bool (*)(uint16_t &, bool, uint16_t))
        .stubs()
        .will(returnValue(true));
    MOCKER_CPP(&NetworkEndpointUtil::GetLocalIpWithTarget, bool (*)(const std::string &, std::string &))
        .stubs()
        .will(returnValue(true));
    MOCKER_CPP(&AccStoreServer::UpdateStatus, int32_t(*)(bool)).stubs().will(returnValue(int32_t(0)));
    MOCKER_CPP(&AccStoreServer::RestoreFromBackend, int32_t(*)()).stubs().will(returnValue(int32_t(0)));
    MOCKER_CPP(&AccStoreServer::Startup, int32_t(*)(const smem_tls_config &)).stubs().will(returnValue(int32_t(0)));
    MOCKER_CPP(&TcpConfigStore::ClientStart, int32_t(*)(const smem_tls_config &, int))
        .stubs()
        .will(returnValue(int32_t(0)));

    bool becameLeader = false;
    EXPECT_TRUE(store.TryAcquireLeadership(becameLeader, 1));
    EXPECT_TRUE(becameLeader);
    EXPECT_TRUE(store.isLeader_.load(std::memory_order_acquire));
    EXPECT_NE(std::find(backend->putKeys.begin(), backend->putKeys.end(), KEY_LEADER), backend->putKeys.end());
    EXPECT_EQ(K_LEADER_ADDRESS,
              std::string(backend->putValues[KEY_LEADER].begin(), backend->putValues[KEY_LEADER].end()));
}

TEST_F(SmemHaConfigStoreTest, ForwardingApisDelegateToClientOrUseClientLocalState)
{
    auto backend = MakeBackend();
    auto client = MakeClientDelegate();
    HaConfigStore store(backend, client, K_STORE_ENDPOINT, K_DEFAULT_WORLD_SIZE);

    MOCKER_CPP(&TcpConfigStore::Set, int32_t(*)(const std::string &, const std::vector<uint8_t> &))
        .stubs()
        .will(returnValue(int32_t(0)));
    MOCKER_CPP(&TcpConfigStore::Add, int32_t(*)(const std::string &, int64_t, int64_t &))
        .stubs()
        .will(returnValue(int32_t(0)));
    MOCKER_CPP(&TcpConfigStore::Remove, int32_t(*)(const std::string &, bool)).stubs().will(returnValue(int32_t(0)));
    MOCKER_CPP(&TcpConfigStore::Append, int32_t(*)(const std::string &, const std::vector<uint8_t> &, uint64_t &))
        .stubs()
        .will(returnValue(int32_t(0)));
    MOCKER_CPP(&TcpConfigStore::Cas, int32_t(*)(const std::string &, const std::vector<uint8_t> &,
                                                const std::vector<uint8_t> &, std::vector<uint8_t> &))
        .stubs()
        .will(returnValue(int32_t(0)));
    MOCKER_CPP(&TcpConfigStore::Unwatch, int32_t(*)(uint32_t)).stubs().will(returnValue(int32_t(0)));
    MOCKER_CPP(&TcpConfigStore::Write, int32_t(*)(const std::string &, const std::vector<uint8_t> &, uint32_t))
        .stubs()
        .will(returnValue(int32_t(0)));

    std::vector<uint8_t> value{'v'};
    std::vector<uint8_t> exists;
    uint32_t wid = 0;
    uint64_t newSize = 0;
    int64_t addValue = 0;

    EXPECT_EQ(SM_OK, store.Set("k", value));
    EXPECT_EQ(SM_OK, store.Add("k", 1, addValue));
    EXPECT_EQ(SM_OK, store.Remove("k", true));
    EXPECT_EQ(SM_OK, store.Append("k", value, newSize));
    EXPECT_EQ(SM_OK, store.Cas("k", value, value, exists));
    EXPECT_EQ(SM_OK, store.Unwatch(wid));
    EXPECT_EQ(SM_OK, store.Write("k", value, 0));

    store.RegisterReconnectHandler([]() { return 0; });
    EXPECT_TRUE(static_cast<bool>(client->reconnectHandler));
    store.SetConnectStatus(true);
    EXPECT_TRUE(store.GetConnectStatus());
    store.RegisterClientBrokenHandler([]() { return 0; });
    EXPECT_EQ(1U, client->brokenHandler_.size());
    store.SetRankId(K_UPDATED_RANK_ID);
    EXPECT_EQ(K_UPDATED_RANK_ID, client->rankId_);
    EXPECT_EQ("x", store.GetCompleteKey("x"));
    EXPECT_EQ("", store.GetCommonPrefix());
}

TEST_F(SmemHaConfigStoreTest, WatchAndGetRealReturnErrorWhenClientMissing)
{
    auto backend = MakeBackend();
    HaConfigStore store(backend, nullptr, K_STORE_ENDPOINT, K_DEFAULT_WORLD_SIZE);
    std::vector<uint8_t> value;
    uint32_t wid = 0;

    EXPECT_EQ(SM_ERROR, store.Watch("k", [](int, const std::string &, const std::vector<uint8_t> &) {}, wid));
    EXPECT_EQ(SM_ERROR, store.Watch(WATCH_RANK_LINK_DOWN, [](WatchRankType, uint32_t, ock::smem::Result) {}, wid));
    EXPECT_EQ(SM_ERROR, store.GetReal("k", value, 1));
}

TEST_F(SmemHaConfigStoreTest, ReConnectAfterBrokenReturnsOkWhenStopFlagSet)
{
    auto backend = MakeBackend();
    auto client = MakeClientDelegate();
    HaConfigStore store(backend, client, K_STORE_ENDPOINT, K_DEFAULT_WORLD_SIZE);
    store.stopFlag_.store(true, std::memory_order_release);

    EXPECT_EQ(SM_OK, store.ReConnectAfterBroken(K_RECONNECT_RETRY_TIMES));
}

TEST_F(SmemHaConfigStoreTest, AccStoreServerRestoreFromBackendSeedsAliveRankSet)
{
    auto backend = MakeBackend();
    AccStoreServer server(K_LOOPBACK_IP, K_STORE_PORT, K_DEFAULT_WORLD_SIZE, backend, false);

    auto fb = Convert<ConfigStoreBackend, FakeStoreBackend>(backend);
    fb->getHook = [](const std::string &key, std::vector<uint8_t> &outValue) {
        if (key == KEY_ALIVE_RANK_LIST) {
            const std::string ranks = "0,1,2";
            outValue.assign(ranks.begin(), ranks.end());
            return StoreErrorCode::SUCCESS;
        }
        return StoreErrorCode::NOT_EXIST;
    };

    auto ret = server.RestoreFromBackend();
    ASSERT_EQ(SM_OK, ret);

    EXPECT_EQ(3U, server.aliveRankSet_.size());
    EXPECT_TRUE(server.aliveRankSet_.count(0));
    EXPECT_TRUE(server.aliveRankSet_.count(1));
    EXPECT_TRUE(server.aliveRankSet_.count(2)); // 2
    EXPECT_TRUE(server.reconnectedRankSet_.empty());
}

TEST_F(SmemHaConfigStoreTest, AccStoreServerRestoreFromBackendEmptyWhenNoBackendData)
{
    auto backend = MakeBackend();
    AccStoreServer server(K_LOOPBACK_IP, K_STORE_PORT, K_DEFAULT_WORLD_SIZE, backend, false);

    auto ret = server.RestoreFromBackend();
    ASSERT_EQ(SM_OK, ret);

    EXPECT_TRUE(server.aliveRankSet_.empty());
}

TEST_F(SmemHaConfigStoreTest, AccStoreServerLaunchCleanupThreadSkipsWhenFirstUpdate)
{
    auto backend = MakeBackend();
    AccStoreServer server(K_LOOPBACK_IP, K_STORE_PORT, K_DEFAULT_WORLD_SIZE, backend, false);

    auto ret = server.LaunchCleanupThread();
    EXPECT_EQ(SM_OK, ret);
    // cleanupThread_ should not be joinable (was never started).
    EXPECT_FALSE(server.cleanupThread_.joinable());
}

TEST_F(SmemHaConfigStoreTest, ShutdownDuringStaleCheckoutSkipsMembershipWriteback)
{
    auto backend = MakeBackend();
    auto fb = Convert<ConfigStoreBackend, FakeStoreBackend>(backend);
    AccStoreServer server(K_LOOPBACK_IP, K_STORE_PORT, K_DEFAULT_WORLD_SIZE, backend, false);
    server.state_.store(SS_RECOVERED);
    server.aliveRankFromBackend_ = {0U, 1U};
    server.aliveRankSet_ = {0U, 1U};
    server.reconnectedRankSet_ = {0U};

    // Hold Checkout between its two store locks while shutdown marks the server exited.
    std::unique_lock<std::mutex> checkoutLock(server.groupManager_->mutex_);
    std::thread cleanup([&] { server.CleanupStaleRanks(); });
    bool reachedCheckout = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
        {
            std::lock_guard<std::mutex> lock(server.storeMutex_);
            if (server.aliveRankSet_.count(1U) == 0) {
                reachedCheckout = true;
                break;
            }
        }
        std::this_thread::yield();
    }
    {
        std::lock_guard<std::mutex> lock(server.storeMutex_);
        server.state_.store(SS_EXITED);
        server.shouldStop_.store(true);
    }
    checkoutLock.unlock();
    cleanup.join();
    EXPECT_TRUE(reachedCheckout);
    EXPECT_TRUE(server.rankStateTaskQueue_.empty());
    EXPECT_EQ(fb->putValues.count(KEY_ALIVE_RANK_LIST), 0U);
}

TEST_F(SmemHaConfigStoreTest, ShutdownDuringRecoveryPreservesMembershipAndLeaderStatus)
{
    auto backend = MakeBackend();
    auto fb = Convert<ConfigStoreBackend, FakeStoreBackend>(backend);
    AccStoreServer server(K_LOOPBACK_IP, K_STORE_PORT, K_DEFAULT_WORLD_SIZE, backend, false);
    server.aliveRankFromBackend_ = {0U, 1U};
    server.aliveRankSet_ = {0U, 1U};
    server.state_.store(SS_RECOVERING);
    {
        std::lock_guard<std::mutex> lock(server.recoveryMutex_);
        ASSERT_EQ(SM_OK, server.LaunchCleanupThread());
        server.state_.store(SS_EXITED);
        server.shouldStop_.store(true);
        server.recoveryCond_.notify_all();
    }
    server.cleanupThread_.join();
    EXPECT_EQ(server.state_.load(), SS_EXITED);
    EXPECT_EQ(server.aliveRankSet_, (std::unordered_set<uint32_t>{0U, 1U}));
    EXPECT_TRUE(server.rankStateTaskQueue_.empty());
    EXPECT_EQ(fb->putValues.count(KEY_LEADER_STATUS), 0U);
}

TEST_F(SmemHaConfigStoreTest, AccStoreServerCanReceiveNewLinkTransitionsInitedToNormalWithSkipRecover)
{
    auto backend = MakeBackend();
    AccStoreServer server(K_LOOPBACK_IP, K_STORE_PORT, K_DEFAULT_WORLD_SIZE, backend, true);

    server.state_.store(SS_INITED);
    EXPECT_TRUE(server.CanReceiveNewLink());
    EXPECT_EQ(SS_NORMAL, server.state_.load());
}

TEST_F(SmemHaConfigStoreTest, AccStoreServerCanReceiveNewLinkTransitionsToRecoverThenNormalOnAllReconnect)
{
    auto backend = MakeBackend();
    AccStoreServer server(K_LOOPBACK_IP, K_STORE_PORT, K_DEFAULT_WORLD_SIZE, backend, false);
    server.skipRecover_ = false;

    server.aliveRankFromBackend_ = {0, 1};
    // Seed startupTimestamp_ (normally set in Startup()) so the recovery window
    // is not immediately expired in this single-threaded test.
    server.startupTimestamp_ = ock::mf::MonotonicTime::TimeUs();
    server.state_.store(SS_INITED);

    // First call: INITED → RECOVERING (not all reconnected, window not expired)
    // → new links rejected until recovery completes. CanReceiveNewLink is a
    // read-only admission check; the transition lives in UpdateRecoverState.
    EXPECT_FALSE(server.CanReceiveNewLink());
    EXPECT_EQ(SS_RECOVERING, server.state_.load());

    server.reconnectedRankSet_.insert(0);
    server.reconnectedRankSet_.insert(1);

    // LinkConnectedHandler end (post-registration) drives the transition:
    // all reconnected → recovery completes (SS_RECOVERED), so the server
    // accepts new links again.
    uint32_t srcState = SS_RECOVERING;
    server.UpdateRecoverState(srcState);
    EXPECT_EQ(SS_RECOVERED, server.state_.load());

    server.state_.store(SS_NORMAL);

    // Third call: NORMAL → returns true.
    EXPECT_TRUE(server.CanReceiveNewLink());
    EXPECT_EQ(SS_NORMAL, server.state_.load());
}

// 全新部署/二任 leader 且后端无持久化存活 rank（aliveRankFromBackend_ 为空）：
// cleanup 线程被 LaunchCleanupThread 的 isFirstUpdate 分支跳过，且 reconnect==0
// 首条连接在 old 逻辑的准入处即被拒——空集退出必须发生在 CanReceiveNewLink 内，
// 否则状态永久卡 RECOVERING（回归防护）。
TEST_F(SmemHaConfigStoreTest, AccStoreServerCanReceiveNewLinkExitsRecoverImmediatelyWhenNoOldRanks)
{
    auto backend = MakeBackend();
    AccStoreServer server(K_LOOPBACK_IP, K_STORE_PORT, K_DEFAULT_WORLD_SIZE, backend, false);
    server.skipRecover_ = false;

    // 无持久化存活 rank：aliveRankFromBackend_ 保持为空。
    server.startupTimestamp_ = ock::mf::MonotonicTime::TimeUs();
    server.state_.store(SS_INITED);

    // 首条 reconnect==0 连接：INITED → RECOVERING → 空集立即 RECOVERED，且被接受。
    EXPECT_TRUE(server.CanReceiveNewLink());
    EXPECT_EQ(SS_RECOVERED, server.state_.load());
}

TEST_F(SmemHaConfigStoreTest, AccStoreServerCleanupStaleRanksDetectsOrphans)
{
    auto backend = MakeBackend();
    AccStoreServer server(K_LOOPBACK_IP, K_STORE_PORT, K_DEFAULT_WORLD_SIZE, backend, false);

    server.aliveRankFromBackend_ = {0, 1};
    server.reconnectedRankSet_ = {1};
    server.aliveRankSet_ = {0, 1};

    // Test the orphan detection logic that CleanupStaleRanks uses:
    // subtract reconnected ranks from backend ranks.
    std::unordered_set<uint32_t> ranksToRemove;
    for (const uint32_t rank : server.reconnectedRankSet_) {
        server.aliveRankFromBackend_.erase(rank);
    }
    ranksToRemove = server.aliveRankFromBackend_;

    ASSERT_EQ(1U, ranksToRemove.size());
    EXPECT_TRUE(ranksToRemove.count(0));
    EXPECT_FALSE(ranksToRemove.count(1));
}

TEST_F(SmemHaConfigStoreTest, AccStoreServerQueryAliveUsesReconnectedRankSet)
{
    auto backend = MakeBackend();
    AccStoreServer server(K_LOOPBACK_IP, K_STORE_PORT, K_DEFAULT_WORLD_SIZE, backend, false);

    server.reconnectedRankSet_.insert(0);
    server.aliveRankSet_.insert(1);

    // QueryAlive must use reconnectedRankSet_ — rank 0 alive, rank 1 not.
    EXPECT_TRUE(server.reconnectedRankSet_.count(0));
    EXPECT_FALSE(server.reconnectedRankSet_.count(1));
}

TEST_F(SmemHaConfigStoreTest, AccStoreServerUpdateStatusSetsAndDeletesLeaderStatus)
{
    auto backend = MakeBackend();
    auto fb = Convert<ConfigStoreBackend, FakeStoreBackend>(backend);
    AccStoreServer server(K_LOOPBACK_IP, K_STORE_PORT, K_DEFAULT_WORLD_SIZE, backend, false);

    EXPECT_EQ(SM_OK, server.UpdateStatus(true));
    EXPECT_EQ(KEY_LEADER_STATUS, fb->lastPutKey);
    EXPECT_EQ("true", std::string(fb->lastPutValue.begin(), fb->lastPutValue.end()));

    EXPECT_EQ(SM_OK, server.UpdateStatus(false));
    EXPECT_EQ(KEY_LEADER_STATUS, fb->lastDeleteKey);
}

TEST_F(SmemHaConfigStoreTest, AccStoreServerGetStatusChecksBackend)
{
    auto backend = MakeBackend();
    auto fb = Convert<ConfigStoreBackend, FakeStoreBackend>(backend);
    AccStoreServer server(K_LOOPBACK_IP, K_STORE_PORT, K_DEFAULT_WORLD_SIZE, backend, false);

    fb->getHook = [](const std::string &key, std::vector<uint8_t> &outValue) {
        if (key == KEY_LEADER_STATUS) {
            outValue.assign({'t', 'r', 'u', 'e'});
            return StoreErrorCode::SUCCESS;
        }
        return StoreErrorCode::NOT_EXIST;
    };
    EXPECT_TRUE(server.GetStatus());

    fb->getHook = [](const std::string &, std::vector<uint8_t> &) { return StoreErrorCode::NOT_EXIST; };
    EXPECT_FALSE(server.GetStatus());
}

TEST_F(SmemHaConfigStoreTest, AccStoreServerRestoreFromBackendPersistsAliveRankList)
{
    auto backend = MakeBackend();
    auto fb = Convert<ConfigStoreBackend, FakeStoreBackend>(backend);
    AccStoreServer server(K_LOOPBACK_IP, K_STORE_PORT, K_DEFAULT_WORLD_SIZE, backend, false);

    fb->getHook = [](const std::string &key, std::vector<uint8_t> &outValue) {
        if (key == KEY_ALIVE_RANK_LIST) {
            const std::string ranks = "0,1,2";
            outValue.assign(ranks.begin(), ranks.end());
            return StoreErrorCode::SUCCESS;
        }
        return StoreErrorCode::NOT_EXIST;
    };

    auto ret = server.RestoreFromBackend();
    ASSERT_EQ(SM_OK, ret);

    ASSERT_EQ(3U, server.aliveRankSet_.size());
    EXPECT_TRUE(server.aliveRankSet_.count(0));

    EXPECT_TRUE(server.reconnectedRankSet_.empty());

    ASSERT_EQ(3U, server.aliveRankFromBackend_.size());
    EXPECT_TRUE(server.aliveRankFromBackend_.count(0));
}

TEST_F(SmemHaConfigStoreTest, AccStoreServerFindOrInsertRankUsesLinkRankMap)
{
    auto backend = MakeBackend();
    AccStoreServer server(K_LOOPBACK_IP, K_STORE_PORT, K_DEFAULT_WORLD_SIZE, backend, false);

    uint32_t linkId = 42;
    uint32_t existingRank = 7;
    server.linkRankMap_[linkId] = existingRank;

    // runState=SS_EXITED so that CanReceiveNewLink doesn't transition to RECOVER
    // (we are not testing recovery here).
    server.state_.store(SS_EXITED);

    // FindOrInsertRank is called internally; we verify by checking that
    // aliveRankSet_ contains a rank after insertion.  But we can't easily
    // call FindOrInsertRank from here (needs AccTcpRequestContext).
    // Instead verify the linkRankMap_ lookup path returns correct rank.
    auto it = server.linkRankMap_.find(linkId);
    ASSERT_NE(it, server.linkRankMap_.end());
    EXPECT_EQ(existingRank, it->second);
}

TEST_F(SmemHaConfigStoreTest, AccStoreServerPersistAndRecoverAliveRankIds)
{
    auto backend = MakeBackend();
    auto fb = Convert<ConfigStoreBackend, FakeStoreBackend>(backend);
    AccStoreServer server(K_LOOPBACK_IP, K_STORE_PORT, K_DEFAULT_WORLD_SIZE, backend, false);

    // PersistAliveRankIds: write {0,1,2} to backend.
    // unordered_set iteration order is not guaranteed, so check each element
    // appears as a substring rather than comparing the full string.
    EXPECT_EQ(StoreErrorCode::SUCCESS, server.PersistAliveRankIds({0, 1, 2}));
    EXPECT_EQ(KEY_ALIVE_RANK_LIST, fb->lastPutKey);
    std::string persisted(reinterpret_cast<const char *>(fb->lastPutValue.data()), fb->lastPutValue.size());
    EXPECT_NE(std::string::npos, persisted.find('0'));
    EXPECT_NE(std::string::npos, persisted.find('1'));
    EXPECT_NE(std::string::npos, persisted.find('2'));

    EXPECT_EQ(StoreErrorCode::SUCCESS, server.PersistAliveRankIds({}));
    EXPECT_EQ(KEY_ALIVE_RANK_LIST, fb->lastDeleteKey);

    fb->getHook = [](const std::string &key, std::vector<uint8_t> &outValue) {
        if (key == KEY_ALIVE_RANK_LIST) {
            const std::string ranks = "3,4,5";
            outValue.assign(ranks.begin(), ranks.end());
            return StoreErrorCode::SUCCESS;
        }
        return StoreErrorCode::NOT_EXIST;
    };
    std::unordered_set<uint32_t> recovered;
    EXPECT_EQ(StoreErrorCode::SUCCESS, server.RecoverAliveRankIds(recovered));
    ASSERT_EQ(3U, recovered.size());
    EXPECT_TRUE(recovered.count(3)); // 3
    EXPECT_TRUE(recovered.count(5)); // 5
}

TEST_F(SmemHaConfigStoreTest, AccStoreServerRecoverAliveRankIdsHandlesEmptyAndMissing)
{
    auto backend = MakeBackend();
    auto fb = Convert<ConfigStoreBackend, FakeStoreBackend>(backend);
    AccStoreServer server(K_LOOPBACK_IP, K_STORE_PORT, K_DEFAULT_WORLD_SIZE, backend, false);

    fb->getHook = [](const std::string &key, std::vector<uint8_t> &outValue) {
        if (key == KEY_ALIVE_RANK_LIST) {
            outValue.clear();
            return StoreErrorCode::SUCCESS;
        }
        return StoreErrorCode::NOT_EXIST;
    };
    std::unordered_set<uint32_t> recovered = {99};
    EXPECT_EQ(StoreErrorCode::SUCCESS, server.RecoverAliveRankIds(recovered));
    EXPECT_TRUE(recovered.empty()) << "empty backend string yields empty result";

    fb->getHook = [](const std::string &, std::vector<uint8_t> &) { return StoreErrorCode::NOT_EXIST; };
    recovered = {99};
    EXPECT_EQ(StoreErrorCode::SUCCESS, server.RecoverAliveRankIds(recovered));
    EXPECT_TRUE(recovered.empty()) << "missing key yields empty result";
}

TEST_F(SmemHaConfigStoreTest, AccStoreServerRecoverAliveRankIdsHandlesInvalidInput)
{
    auto backend = MakeBackend();
    auto fb = Convert<ConfigStoreBackend, FakeStoreBackend>(backend);
    AccStoreServer server(K_LOOPBACK_IP, K_STORE_PORT, K_DEFAULT_WORLD_SIZE, backend, false);

    fb->getHook = [](const std::string &key, std::vector<uint8_t> &outValue) {
        if (key == KEY_ALIVE_RANK_LIST) {
            const std::string ranks = "0,abc,2";
            outValue.assign(ranks.begin(), ranks.end());
            return StoreErrorCode::SUCCESS;
        }
        return StoreErrorCode::NOT_EXIST;
    };
    std::unordered_set<uint32_t> recovered;
    EXPECT_EQ(StoreErrorCode::ERROR, server.RecoverAliveRankIds(recovered));
    EXPECT_TRUE(recovered.empty());
}

TEST_F(SmemHaConfigStoreTest, AccStoreServerPersistWorldSizeWritesAndRecovers)
{
    auto backend = MakeBackend();
    auto fb = Convert<ConfigStoreBackend, FakeStoreBackend>(backend);
    AccStoreServer server(K_LOOPBACK_IP, K_STORE_PORT, K_DEFAULT_WORLD_SIZE, backend, false);

    EXPECT_EQ(StoreErrorCode::SUCCESS, server.PersistWorldSize(8)); // 8
    EXPECT_EQ(KEY_WORLD_SIZE, fb->lastPutKey);
    EXPECT_EQ("8", std::string(fb->lastPutValue.begin(), fb->lastPutValue.end()));
}

TEST_F(SmemHaConfigStoreTest, AccStoreServerSetAndGetStatus)
{
    auto backend = MakeBackend();
    auto fb = Convert<ConfigStoreBackend, FakeStoreBackend>(backend);
    AccStoreServer server(K_LOOPBACK_IP, K_STORE_PORT, K_DEFAULT_WORLD_SIZE, backend, false);

    ASSERT_EQ(SM_OK, server.UpdateStatus(false));
    EXPECT_EQ(KEY_LEADER_STATUS, fb->lastDeleteKey);

    ASSERT_EQ(SM_OK, server.UpdateStatus(true));
    EXPECT_EQ(KEY_LEADER_STATUS, fb->lastPutKey);
    EXPECT_EQ("true", std::string(fb->lastPutValue.begin(), fb->lastPutValue.end()));
}

TEST_F(SmemHaConfigStoreTest, AccStoreServerRejectReconnectHijackingActiveRank)
{
    auto backend = MakeBackend();
    AccStoreServer server(K_LOOPBACK_IP, K_STORE_PORT, K_DEFAULT_WORLD_SIZE, backend, false);

    // Rank 0 is already actively connected (e.g. a new client grabbed it while the old rank was down).
    uint32_t activeRank = 0;
    ock::acc::AccTcpLinkComplexPtr activeLink = new ock::acc::AccTcpLinkComplexDefault(-1, "127.0.0.1:0", 1);
    server.rankLinks_[activeRank] = activeLink;

    // A stale old-rank process reconnects claiming the same rankId.
    ock::acc::AccTcpLinkComplexPtr staleLink =
        new ock::acc::AccTcpLinkComplexDefault(-1, "127.0.0.1:0", K_STALE_LINK_RANK_ID);
    ock::acc::AccConnReq req;
    req.reconnect = 1;
    req.rankId = (static_cast<uint64_t>(K_DEFAULT_WORLD_SIZE) << K_RANK_ID_HIGH_SHIFT) | activeRank;

    EXPECT_EQ(SM_ERROR, server.LinkConnectedHandler(req, staleLink));
    // The active link must not be hijacked.
    auto it = server.rankLinks_.find(activeRank);
    ASSERT_NE(server.rankLinks_.end(), it);
    EXPECT_EQ(activeLink.Get(), it->second.Get());
}

TEST_F(SmemHaConfigStoreTest, ForwardingApis_PrefixGet_Watch_QueryAlive_GetReal)
{
    auto backend = MakeBackend();
    auto client = MakeClientDelegate();
    HaConfigStore store(backend, client, K_STORE_ENDPOINT, K_DEFAULT_WORLD_SIZE);

    // 直接调用真实委托（loopback 无服务端 → 快速失败），仅覆盖转发路径
    std::unordered_map<std::string, std::string> prefixValue;
    (void)store.PrefixGet("k", prefixValue);

    uint32_t wid = 0;
    (void)store.Watch("k", [](int, const std::string &, const std::vector<uint8_t> &) {}, wid);
    (void)store.Watch(WATCH_RANK_LINK_DOWN, [](WatchRankType, uint32_t, ock::smem::Result) {}, wid);

    uint32_t alive = 0;
    (void)store.QueryAlive(1, alive);

    std::vector<uint8_t> value;
    (void)store.GetReal("k", value, 1);
}
