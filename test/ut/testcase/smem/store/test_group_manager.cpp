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

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <thread>

#include "hybm_conn_based_segment.h"
#define private public
#include "smem_group_manager_server.h"
#undef private
#include "smem_ref.h"

namespace ock {
namespace smem {

constexpr uint32_t K_RANK_COUNT = 8;
constexpr uint32_t K_RANK_TWO = 2;
constexpr uint32_t K_RANK_THREE = 3;
constexpr uint32_t K_RANK_FOUR = 4;
constexpr uint32_t K_RANK_FIVE = 5;
constexpr uint32_t K_INVALID_RANK = 999;
constexpr uint32_t K_WAIT_SHORT_MS = 100;
constexpr uint32_t K_WAIT_MS = 200;
constexpr uint32_t K_WAIT_LONG_MS = 300;
constexpr uint32_t K_WAIT_LONGER_MS = 400;
constexpr uint32_t K_WAIT_EXTRA_MS = 500;
constexpr uint32_t K_WAIT_SLOW_MS = 1500;
constexpr uint32_t K_QUERY_REQUEST_ID = 42;

class GmGroupManagerTest : public ::testing::Test {
protected:
    SmRef<SmemGroupManagerServer> gm_;
    int sendResult_{0};
    int sendCallCount_{0};                                       // 发送回调被实际调用的次数
    std::map<int8_t, int> sendCountByOp_;                        // ControlOp -> 发送次数
    std::vector<uint32_t> queryTargets_;                         // 收到 QUERY 的目标 rank
    std::vector<std::pair<uint32_t, SmemMessage>> sentMessages_; // (目标 rank, 消息)，供解析载荷
    std::vector<uint32_t> isolatedRanks_;                        // 超时隔离回调收到的 rank

    SmemGroupCommandSender MakeSender()
    {
        return [this](uint32_t targetRankId, const std::vector<uint8_t> &data) -> int {
            SmemMessage msg;
            (void)SmemMessagePacker::Unpack(data.data(), data.size(), msg);
            const int8_t op = SmemMessage::GetControlOp(msg);
            ++sendCallCount_;
            sendCountByOp_[op]++;
            if (op != CONTROL_QUERY_LINK_STATE) {
                sentMessages_.emplace_back(targetRankId, msg);
            } else {
                queryTargets_.push_back(targetRankId);
            }
            return sendResult_;
        };
    }

    void SetUp() override
    {
        sendResult_ = 0;
        sendCallCount_ = 0;
        sendCountByOp_.clear();
        queryTargets_.clear();
        sentMessages_.clear();
        gm_ = SmMakeRef<SmemGroupManagerServer>(MakeSender(), K_RANK_COUNT);
        ASSERT_NE(gm_, nullptr);
    }

    void TearDown() override
    {
        gm_->Stop();
        gm_ = nullptr;
    }

    LinkState GetLink(uint32_t src, uint32_t dst) const
    {
        return gm_->GetLinks()[src * gm_->GetMaxRanks() + dst];
    }

    RankState GetRank(uint32_t r) const
    {
        return gm_->GetStates()[r];
    }

    static RankFullInfo MakeInfo(uint32_t rankId, uint8_t protocol = SMEM_RANK_PROTOCOL_DEFAULT)
    {
        RankFullInfo info;
        info.rankId = rankId;
        info.protocol = protocol;
        std::string base = "host" + std::to_string(rankId);
        info.baseInfo.assign(base.begin(), base.end());
        info.externalInfo.push_back(Bytes{static_cast<uint8_t>(rankId)});
        return info;
    }

    /* 分离部署：带 rank 角色的 JOINREQ（默认角色即普通 BM rank） */
    static RankFullInfo MakeInfoWithRole(uint32_t rankId, uint8_t role)
    {
        RankFullInfo info = MakeInfo(rankId);
        info.role = role;
        return info;
    }
};

TEST_F(GmGroupManagerTest, CheckIn_ThenSendWorker_AddToWhitelistFails_AndDegrades)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(0)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(K_RANK_TWO)), 0);

    /* Sender always fails → send worker will retry up to max then degrade */
    sendResult_ = -1;

    gm_->Start();
    /* Allow send worker to process the queue and exhaust retries */
    std::this_thread::sleep_for(std::chrono::milliseconds(K_WAIT_MS));
    gm_->Stop();

    /* After max retries the link should be degraded to IDLE */
    EXPECT_EQ(GetLink(K_RANK_TWO, 0), LINK_IDLE);
}

TEST_F(GmGroupManagerTest, CheckIn_AddAndEstConBothSucceed_LinksReachConnected)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(0)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(K_RANK_TWO)), 0);

    EXPECT_EQ(GetLink(K_RANK_TWO, 0), LINK_EXCHANGING);

    gm_->Start();
    std::this_thread::sleep_for(std::chrono::milliseconds(K_WAIT_MS));
    gm_->Stop();

    EXPECT_EQ(GetLink(K_RANK_TWO, 0), LINK_EXCHANGING);

    gm_->OnControlAck(CONTROL_ADD_TO_WHITELIST_ACK, K_RANK_TWO, std::map<uint32_t, int32_t>{{0, 0}});
    gm_->OnControlAck(CONTROL_ADD_TO_WHITELIST_ACK, 0, std::map<uint32_t, int32_t>{{K_RANK_TWO, 0}});
    EXPECT_EQ(GetLink(K_RANK_TWO, 0), LINK_EXCHANGED);

    /* DrivePending sees EXCHANGED, enqueues ESTABLISH */
    gm_->Start();
    std::this_thread::sleep_for(std::chrono::milliseconds(K_WAIT_MS));
    gm_->Stop();

    EXPECT_EQ(GetLink(K_RANK_TWO, 0), LINK_CONNECTING);

    gm_->OnControlAck(CONTROL_ESTABLISH_CONNECTION_ACK, K_RANK_TWO, std::map<uint32_t, int32_t>{{0, 0}});
    gm_->OnControlAck(CONTROL_ESTABLISH_CONNECTION_ACK, 0, std::map<uint32_t, int32_t>{{K_RANK_TWO, 0}});
    EXPECT_EQ(GetLink(K_RANK_TWO, 0), LINK_CONNECTED);
}

TEST_F(GmGroupManagerTest, DrivePendingScansAndEnqueues_EstConFailsThenDegrades)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(0)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(K_RANK_TWO)), 0);

    /* AddToWhitelist succeeds — send worker updates timestamp, state stays EXCHANGING */
    sendResult_ = 0;
    gm_->Start();
    std::this_thread::sleep_for(std::chrono::milliseconds(K_WAIT_MS));
    gm_->Stop();
    gm_->OnControlAck(CONTROL_ADD_TO_WHITELIST_ACK, K_RANK_TWO, std::map<uint32_t, int32_t>{{0, 0}});
    gm_->OnControlAck(CONTROL_ADD_TO_WHITELIST_ACK, 0, std::map<uint32_t, int32_t>{{K_RANK_TWO, 0}});
    EXPECT_EQ(GetLink(K_RANK_TWO, 0), LINK_EXCHANGED);

    /* EstablishConnection always fails → retry → degrade */
    sendResult_ = -1;

    gm_->Start();
    std::this_thread::sleep_for(std::chrono::milliseconds(K_WAIT_LONGER_MS));
    gm_->Stop();

    /* After max retries the link should be degraded to IDLE */
    EXPECT_EQ(GetLink(K_RANK_TWO, 0), LINK_IDLE);
}

class GroupManagerTest : public ::testing::Test {
protected:
    SmRef<SmemGroupManagerServer> gm_;

    void SetUp() override
    {
        auto sender = [](uint32_t targetRankId, const std::vector<uint8_t> &data) -> int {
            (void)targetRankId;
            (void)data;
            return 0;
        };
        gm_ = SmMakeRef<SmemGroupManagerServer>(std::move(sender), K_RANK_COUNT);
        ASSERT_NE(gm_, nullptr);
    }

    void TearDown() override
    {
        gm_ = nullptr;
    }

    static RankFullInfo MakeInfo(uint32_t rankId, uint8_t protocol = SMEM_RANK_PROTOCOL_DEFAULT)
    {
        RankFullInfo info;
        info.rankId = rankId;
        info.protocol = protocol;
        std::string base = "host" + std::to_string(rankId);
        info.baseInfo.assign(base.begin(), base.end());
        info.externalInfo.push_back(Bytes{static_cast<uint8_t>(rankId)});
        return info;
    }

    LinkState GetLink(uint32_t src, uint32_t dst) const
    {
        return gm_->GetLinks()[src * gm_->GetMaxRanks() + dst];
    }

    RankState GetRank(uint32_t r) const
    {
        return gm_->GetStates()[r];
    }
};

TEST_F(GroupManagerTest, InitialStateAllIdle)
{
    for (uint32_t i = 0; i < K_RANK_COUNT; ++i) {
        EXPECT_EQ(GetRank(i), RANK_IDLE);
        for (uint32_t j = 0; j < K_RANK_COUNT; ++j) {
            if (i != j) {
                EXPECT_EQ(GetLink(i, j), LINK_IDLE);
            }
        }
    }
    EXPECT_TRUE(gm_->GetAliveRanks().empty());
}

TEST_F(GroupManagerTest, CheckInSingleRank)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(K_RANK_THREE)), 0);
    EXPECT_EQ(GetRank(K_RANK_THREE), RANK_CHECKED_IN);
}

TEST_F(GroupManagerTest, CheckInDoubleFails)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(K_RANK_THREE)), 0);
    EXPECT_EQ(gm_->CheckIn(MakeInfo(K_RANK_THREE)), -1);
}

TEST_F(GroupManagerTest, CheckInInvalidRank)
{
    EXPECT_EQ(gm_->CheckIn(MakeInfo(K_INVALID_RANK)), -1);
}

TEST_F(GroupManagerTest, CheckInCreatesExchangingLinks)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(K_RANK_THREE)), 0);
    EXPECT_EQ(GetLink(K_RANK_THREE, 1), LINK_EXCHANGING);
    EXPECT_EQ(GetLink(1, K_RANK_THREE), LINK_EXCHANGING);
}

TEST_F(GroupManagerTest, CheckInNoPeersNoLinks)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);
    for (uint32_t j = 0; j < K_RANK_COUNT; ++j) {
        if (j != 1) {
            EXPECT_EQ(GetLink(1, j), LINK_IDLE);
        }
    }
}

TEST_F(GroupManagerTest, CheckInAndGetAliveRanks)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(K_RANK_TWO)), 0);
    auto alive = gm_->GetAliveRanks();
    EXPECT_EQ(alive.size(), K_RANK_TWO);
}

TEST_F(GroupManagerTest, CheckoutSuccess)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(K_RANK_TWO)), 0);
    ASSERT_EQ(gm_->Checkout(K_RANK_TWO), 0);
    EXPECT_EQ(GetRank(K_RANK_TWO), RANK_IDLE);
}

TEST_F(GroupManagerTest, CheckoutFromIdleFails)
{
    EXPECT_EQ(gm_->Checkout(0), -1);
}

TEST_F(GroupManagerTest, CheckoutSendsRemoveFromWhitelist)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(0)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(K_RANK_FOUR)), 0);
    ASSERT_EQ(gm_->Checkout(K_RANK_FOUR), 0);
    /* Checkout transitions to IDLE directly and notifies peers via RemoveFromWhitelist */
    EXPECT_EQ(GetRank(K_RANK_FOUR), RANK_IDLE);
    EXPECT_EQ(GetLink(K_RANK_FOUR, 0), LINK_IDLE);
    EXPECT_EQ(GetLink(0, K_RANK_FOUR), LINK_IDLE);
}

TEST_F(GroupManagerTest, AckAddToWhitelistAdvancesLink)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(K_RANK_TWO)), 0);
    gm_->OnControlAck(CONTROL_ADD_TO_WHITELIST_ACK, K_RANK_TWO, std::map<uint32_t, int32_t>{{1, 0}});
    EXPECT_EQ(GetLink(K_RANK_TWO, 1), LINK_EXCHANGED);
}

TEST_F(GroupManagerTest, AckEstablishConnectionAdvancesLink)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(K_RANK_TWO)), 0);
    gm_->OnControlAck(CONTROL_ADD_TO_WHITELIST_ACK, K_RANK_TWO, std::map<uint32_t, int32_t>{{1, 0}});
    /* Drive send worker: ESTABLISH is enqueued at EXCHANGED → link becomes CONNECTING */
    gm_->Start();
    std::this_thread::sleep_for(std::chrono::milliseconds(K_WAIT_MS));
    gm_->Stop();
    EXPECT_EQ(GetLink(K_RANK_TWO, 1), LINK_CONNECTING);

    gm_->OnControlAck(CONTROL_ESTABLISH_CONNECTION_ACK, K_RANK_TWO, std::map<uint32_t, int32_t>{{1, 0}});
    EXPECT_EQ(GetLink(K_RANK_TWO, 1), LINK_CONNECTED);
}

TEST_F(GroupManagerTest, AckUnknownOpNoChange)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);
    gm_->OnControlAck(CONTROL_QUERY_LINK_STATE, 1, std::map<uint32_t, int32_t>{{0, 0}});
    EXPECT_EQ(GetRank(1), RANK_CHECKED_IN);
}

TEST_F(GroupManagerTest, AcK_INVALID_RANKIgnored)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);
    gm_->OnControlAck(CONTROL_ADD_TO_WHITELIST_ACK, 1, std::map<uint32_t, int32_t>{{K_INVALID_RANK, 0}});
    EXPECT_EQ(GetRank(1), RANK_CHECKED_IN);
}

TEST_F(GroupManagerTest, GetAliveRanksExcludesIdle)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(K_RANK_TWO)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(K_RANK_THREE)), 0);
    EXPECT_EQ(gm_->GetAliveRanks().size(), K_RANK_THREE);
}

TEST_F(GroupManagerTest, GetAliveRanksExcludesLeaving)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(K_RANK_TWO)), 0);
    ASSERT_EQ(gm_->Checkout(K_RANK_TWO), 0);
    auto alive = gm_->GetAliveRanks();
    EXPECT_EQ(alive.size(), 1);
    EXPECT_EQ(alive[0], 1);
}

TEST_F(GroupManagerTest, CheckInTriggersStateTransitions)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(K_RANK_TWO)), 0);
    EXPECT_EQ(GetLink(1, K_RANK_TWO), LINK_EXCHANGING);
    EXPECT_EQ(GetLink(K_RANK_TWO, 1), LINK_EXCHANGING);
}

TEST_F(GmGroupManagerTest, OnLinkBroken_ClearsAllLinksAndDegradedLeavingRank)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(0)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(K_RANK_TWO)), 0);

    EXPECT_EQ(GetLink(0, 1), LINK_EXCHANGING);
    EXPECT_EQ(GetLink(1, 0), LINK_EXCHANGING);
    EXPECT_EQ(GetLink(1, K_RANK_TWO), LINK_EXCHANGING);
    EXPECT_EQ(GetLink(K_RANK_TWO, 1), LINK_EXCHANGING);

    gm_->OnLinkBroken(1);

    EXPECT_EQ(GetLink(0, 1), LINK_IDLE);
    EXPECT_EQ(GetLink(1, 0), LINK_IDLE);
    EXPECT_EQ(GetLink(1, K_RANK_TWO), LINK_IDLE);
    EXPECT_EQ(GetLink(K_RANK_TWO, 1), LINK_IDLE);
    EXPECT_EQ(GetLink(0, K_RANK_TWO), LINK_EXCHANGING);
    EXPECT_EQ(GetLink(K_RANK_TWO, 0), LINK_EXCHANGING);
}

TEST_F(GmGroupManagerTest, OnLinkBroken_LeavingRankBecomesIdle)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(0)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);

    gm_->Start();
    std::this_thread::sleep_for(std::chrono::milliseconds(K_WAIT_MS));
    gm_->Stop();

    /* Checkout immediately transitions to IDLE and notifies peers via RemoveFromWhitelist */
    ASSERT_EQ(gm_->Checkout(1), 0);
    EXPECT_EQ(GetRank(1), RANK_IDLE);
    EXPECT_EQ(GetLink(1, 0), LINK_IDLE);
    EXPECT_EQ(GetLink(0, 1), LINK_IDLE);

    /* OnLinkBroken is a no-op on already-IDLE state */
    gm_->OnLinkBroken(1);
    EXPECT_EQ(GetRank(1), RANK_IDLE);
}

TEST_F(GmGroupManagerTest, OnLinkBroken_PendingConfirmRankDropsIsolateRecord)
{
    gm_->SetOnRankIsolateCallback([this](uint32_t rankId) { isolatedRanks_.push_back(rankId); });

    /* 待确认 rank（IDLE + recovering）断开后必须清掉超时记录，否则同 rank 以首次连接回来时会被旧记录到期隔离 */
    gm_->MarkRankReconnected(1);
    EXPECT_EQ(GetRank(1), RANK_IDLE);
    EXPECT_EQ(gm_->recoveringRanks_.count(1), 1U);
    gm_->recoveringRanks_[1] -= std::chrono::seconds(kPendingConfirmTimeoutS);

    gm_->OnLinkBroken(1);
    EXPECT_EQ(GetRank(1), RANK_IDLE);
    EXPECT_EQ(gm_->recoveringRanks_.count(1), 0U);

    gm_->IsolateTimedOutPendingRanks();
    EXPECT_TRUE(isolatedRanks_.empty());

    /* 同进程再次重连仍会重新登记，且从新时刻起算，不会被立即隔离 */
    gm_->MarkRankReconnected(1);
    EXPECT_EQ(gm_->recoveringRanks_.count(1), 1U);
    isolatedRanks_.clear();
    gm_->IsolateTimedOutPendingRanks();
    EXPECT_TRUE(isolatedRanks_.empty());
}

TEST_F(GmGroupManagerTest, CheckInReconnected_PromotesToActiveAndQueriesLinkState)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(0)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);

    gm_->OnControlAck(CONTROL_ADD_TO_WHITELIST_ACK, 1, std::map<uint32_t, int32_t>{{0, 0}});
    gm_->OnControlAck(CONTROL_ADD_TO_WHITELIST_ACK, 0, std::map<uint32_t, int32_t>{{1, 0}});

    gm_->Start();
    std::this_thread::sleep_for(std::chrono::milliseconds(K_WAIT_EXTRA_MS));
    /* Now links should be LINK_CONNECTING (send worker processed ESTABLISH) */
    gm_->Stop();

    gm_->OnControlAck(CONTROL_ESTABLISH_CONNECTION_ACK, 1, std::map<uint32_t, int32_t>{{0, 0}});
    gm_->OnControlAck(CONTROL_ESTABLISH_CONNECTION_ACK, 0, std::map<uint32_t, int32_t>{{1, 0}});
    EXPECT_EQ(GetLink(1, 0), LINK_CONNECTED);

    gm_->Start();
    std::this_thread::sleep_for(std::chrono::milliseconds(K_WAIT_MS));
    gm_->Stop();
    EXPECT_EQ(GetRank(0), RANK_ACTIVE);

    EXPECT_EQ(gm_->CheckIn(MakeInfo(0)), -1);
    EXPECT_EQ(GetRank(0), RANK_ACTIVE);
}

TEST_F(GmGroupManagerTest, MarkRankReconnected_NonIdleStateSkips)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(0)), 0);
    gm_->MarkRankReconnected(0);
    EXPECT_EQ(gm_->CheckIn(MakeInfo(0)), -1);
}

TEST_F(GmGroupManagerTest, CheckIn_TransOverridesNonIdleState)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(0)), 0);
    /* Simulate a reconnect having left rank 1 in pending (IDLE, base empty) */
    gm_->MarkRankReconnected(1);
    EXPECT_EQ(GetRank(1), RANK_IDLE);

    /* A Trans JOINREQ clears the pending record and re-joins cleanly */
    EXPECT_EQ(gm_->CheckIn(MakeInfo(1, SMEM_RANK_PROTOCOL_TRANS)), 0);
    EXPECT_EQ(GetRank(1), RANK_CHECKED_IN);

    /* BM JOINREQ on a non-idle rank stays rejected */
    EXPECT_EQ(gm_->CheckIn(MakeInfo(0)), -1);
}

TEST_F(GmGroupManagerTest, CheckIn_TransClearsGhostLinks)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(0)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);
    /* Stale link between rank 1 and peer 0 (e.g. written by LNKSRSP after the
       reconnect) must be cleared when the Trans entry re-joins. */
    RankFullInfo info = MakeInfo(1);
    LinkStateEntry e;
    e.dstRankId = 0;
    e.state = static_cast<uint8_t>(LINK_CONNECTED);
    gm_->OnLinkStateResponse(info, {e}, 0);
    EXPECT_EQ(GetLink(1, 0), LINK_CONNECTED);

    EXPECT_EQ(gm_->CheckIn(MakeInfo(1, SMEM_RANK_PROTOCOL_TRANS)), 0);
    /* Re-join re-arms the links as EXCHANGING for the newly-checked-in rank */
    EXPECT_EQ(GetLink(1, 0), LINK_EXCHANGING);
}

TEST_F(GmGroupManagerTest, PromoteCheckedInRanks_AllIdleLinksPromotesToActive)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(0)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(K_RANK_TWO)), 0);

    /* Inject link matrix: rank 1's link to 0 is CONNECTED, to 2 stays IDLE */
    std::vector<RankState> states(K_RANK_COUNT, RANK_IDLE);
    states[0] = RANK_CHECKED_IN;
    states[1] = RANK_CHECKED_IN;
    states[K_RANK_TWO] = RANK_CHECKED_IN;
    std::vector<LinkState> links(K_RANK_COUNT * K_RANK_COUNT, LINK_IDLE);
    links[1 * K_RANK_COUNT + 0] = LINK_CONNECTED;
    links[0 * K_RANK_COUNT + 1] = LINK_CONNECTED;
    std::unordered_set<uint32_t> alive{0, 1, K_RANK_TWO};
    gm_->RestoreState(states, links, alive);
    gm_->RebuildActiveLinks();

    /* DrivePendingTransitions → PromoteCheckedInRanks should NOT promote rank 1:
     * rank 2 is already CHECKED_IN but its link is IDLE (not connected), so a
     * synchronous join must wait until every joined peer's link is established
     * (connected == peers). Promoting early would let the upper layer issue
     * WRs to a peer whose QP is not ready (CQE 261). */
    gm_->Start();
    std::this_thread::sleep_for(std::chrono::milliseconds(K_WAIT_MS));
    gm_->Stop();
    EXPECT_EQ(GetRank(1), RANK_CHECKED_IN);
}

TEST_F(GmGroupManagerTest, PromoteCheckedInRanks_WaitsForActivePeerReverseLink)
{
    constexpr uint32_t kActiveRank = 0U;
    constexpr uint32_t kJoiningRank = 1U;
    std::vector<RankState> states(K_RANK_COUNT, RANK_IDLE);
    states[kActiveRank] = RANK_ACTIVE;
    states[kJoiningRank] = RANK_CHECKED_IN;
    std::vector<LinkState> links(K_RANK_COUNT * K_RANK_COUNT, LINK_IDLE);
    links[kJoiningRank * K_RANK_COUNT + kActiveRank] = LINK_CONNECTED;
    links[kActiveRank * K_RANK_COUNT + kJoiningRank] = LINK_CONNECTING;
    std::unordered_set<uint32_t> alive{kActiveRank, kJoiningRank};
    gm_->RestoreState(states, links, alive);
    gm_->RebuildActiveLinks();

    gm_->Start();
    std::this_thread::sleep_for(std::chrono::milliseconds(K_WAIT_MS));
    gm_->Stop();
    EXPECT_EQ(GetRank(kActiveRank), RANK_ACTIVE);
    EXPECT_EQ(GetRank(kJoiningRank), RANK_CHECKED_IN);
    EXPECT_EQ(GetLink(kActiveRank, kJoiningRank), LINK_CONNECTING);

    gm_->OnControlAck(CONTROL_ESTABLISH_CONNECTION_ACK, kActiveRank, std::map<uint32_t, int32_t>{{kJoiningRank, 0}});
    ASSERT_EQ(GetLink(kActiveRank, kJoiningRank), LINK_CONNECTED);
    gm_->Start();
    std::this_thread::sleep_for(std::chrono::milliseconds(K_WAIT_MS));
    gm_->Stop();
    EXPECT_EQ(GetRank(kActiveRank), RANK_ACTIVE);
    EXPECT_EQ(GetRank(kJoiningRank), RANK_ACTIVE);
}

TEST_F(GmGroupManagerTest, PromoteCheckedInRanks_AllPeersConnectedPromotesToActive)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(0)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(K_RANK_TWO)), 0);

    /* All peers of rank 1 connected */
    std::vector<RankState> states(K_RANK_COUNT, RANK_IDLE);
    states[0] = RANK_CHECKED_IN;
    states[1] = RANK_CHECKED_IN;
    states[K_RANK_TWO] = RANK_CHECKED_IN;
    std::vector<LinkState> links(K_RANK_COUNT * K_RANK_COUNT, LINK_IDLE);
    links[1 * K_RANK_COUNT + 0] = LINK_CONNECTED;
    links[0 * K_RANK_COUNT + 1] = LINK_CONNECTED;
    links[1 * K_RANK_COUNT + K_RANK_TWO] = LINK_CONNECTED;
    links[K_RANK_TWO * K_RANK_COUNT + 1] = LINK_CONNECTED;
    std::unordered_set<uint32_t> alive{0, 1, K_RANK_TWO};
    gm_->RestoreState(states, links, alive);
    gm_->RebuildActiveLinks();

    /* DrivePendingTransitions → PromoteCheckedInRanks should promote rank 1 */
    gm_->Start();
    std::this_thread::sleep_for(std::chrono::milliseconds(K_WAIT_MS));
    gm_->Stop();
    EXPECT_EQ(GetRank(1), RANK_ACTIVE);
}

TEST_F(GmGroupManagerTest, QueryLinkStates_WithAliveRanks)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(0)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);

    gm_->OnControlAck(CONTROL_ADD_TO_WHITELIST_ACK, 1, std::map<uint32_t, int32_t>{{0, 0}});
    gm_->OnControlAck(CONTROL_ADD_TO_WHITELIST_ACK, 0, std::map<uint32_t, int32_t>{{1, 0}});

    gm_->Start();
    std::this_thread::sleep_for(std::chrono::milliseconds(K_WAIT_EXTRA_MS));
    gm_->Stop();

    gm_->OnControlAck(CONTROL_ESTABLISH_CONNECTION_ACK, 1, std::map<uint32_t, int32_t>{{0, 0}});
    gm_->OnControlAck(CONTROL_ESTABLISH_CONNECTION_ACK, 0, std::map<uint32_t, int32_t>{{1, 0}});

    gm_->Start();
    std::this_thread::sleep_for(std::chrono::milliseconds(K_WAIT_MS));
    gm_->Stop();
    EXPECT_EQ(GetRank(0), RANK_ACTIVE);
    EXPECT_EQ(GetRank(1), RANK_ACTIVE);
}

TEST_F(GroupManagerTest, MultipleCheckoutAndCheckin_ResetRankStateClearsLinks)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(0)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(K_RANK_TWO)), 0);

    ASSERT_EQ(gm_->Checkout(1), 0);
    EXPECT_EQ(GetRank(1), RANK_IDLE);
    EXPECT_EQ(GetLink(1, 0), LINK_IDLE);
    EXPECT_EQ(GetLink(0, 1), LINK_IDLE);
    EXPECT_EQ(GetLink(1, K_RANK_TWO), LINK_IDLE);
    EXPECT_EQ(GetLink(K_RANK_TWO, 1), LINK_IDLE);

    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);
    EXPECT_EQ(GetRank(1), RANK_CHECKED_IN);
    EXPECT_EQ(GetLink(1, 0), LINK_EXCHANGING);
    EXPECT_EQ(GetLink(0, 1), LINK_EXCHANGING);
}

TEST_F(GmGroupManagerTest, MarkRankReconnected_EmptyBaseKeepsIdleAndPending)
{
    EXPECT_EQ(GetRank(0), RANK_IDLE);

    /* base 为空的重连 rank 保持 IDLE，只记 pending，不对外声称 ACTIVE、不入队查询 */
    gm_->MarkRankReconnected(0);
    EXPECT_EQ(GetRank(0), RANK_IDLE);
    EXPECT_EQ(sendCallCount_, 0);

    /* Second call on IDLE+pending rank → 不重复入队，状态仍 IDLE */
    gm_->MarkRankReconnected(0);
    EXPECT_EQ(GetRank(0), RANK_IDLE);
}

TEST_F(GmGroupManagerTest, MarkRankReconnected_WithPeers_KeepsIdleAndPending)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(0)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);

    /* Reset rank 0 to IDLE via Checkout (清空 base) */
    ASSERT_EQ(gm_->Checkout(0), 0);
    EXPECT_EQ(GetRank(0), RANK_IDLE);

    /* MarkReconnected → base 为空，保持 IDLE + pending，不产生 QUERY_LINK_STATE 任务 */
    gm_->MarkRankReconnected(0);
    EXPECT_EQ(GetRank(0), RANK_IDLE);
    EXPECT_EQ(sendCallCount_, 0);

    /* 首次有效 LNKSRSP 上报后登记为 CHECKED_IN；不在上报时建链，链路由 RetryIdleLinks 周期拉起 */
    gm_->OnLinkStateResponse(MakeInfo(0), {}, 0);
    EXPECT_EQ(GetRank(0), RANK_CHECKED_IN);
    EXPECT_EQ(GetLink(0, 1), LINK_IDLE);
    EXPECT_EQ(GetLink(1, 0), LINK_IDLE);
}

TEST_F(GmGroupManagerTest, MarkRankReconnected_EmptyBase_SendsQueryOnce)
{
    /* base 为空的重连：保持 IDLE，入队一次 QUERY 让客户端回带 base */
    gm_->MarkRankReconnected(0);
    EXPECT_EQ(GetRank(0), RANK_IDLE);

    gm_->Start();
    std::this_thread::sleep_for(std::chrono::milliseconds(K_WAIT_MS));
    gm_->Stop();
    EXPECT_GT(sendCallCount_, 0);
    EXPECT_EQ(GetRank(0), RANK_IDLE);
}

TEST_F(GmGroupManagerTest, PendingRankIsInvisibleToCheckIn)
{
    /* pending rank 保持 IDLE，CheckIn 新成员时不应把它选为建链对端 */
    gm_->MarkRankReconnected(1);
    EXPECT_EQ(GetRank(1), RANK_IDLE);

    ASSERT_EQ(gm_->CheckIn(MakeInfo(0)), 0);
    EXPECT_EQ(GetLink(0, 1), LINK_IDLE);
    EXPECT_EQ(GetLink(1, 0), LINK_IDLE);
}

TEST_F(GmGroupManagerTest, IdleRankRegistersOnValidBase)
{
    /* IDLE 的 rank 收到有效 base 即登记为 CHECKED_IN（base 回填即确认） */
    EXPECT_EQ(GetRank(0), RANK_IDLE);
    gm_->OnLinkStateResponse(MakeInfo(0), {}, 0);
    EXPECT_EQ(GetRank(0), RANK_CHECKED_IN);
}

TEST_F(GmGroupManagerTest, PendingRankExcludedFromAddPayloadOnCheckIn)
{
    /* TC-R1-K8S-01/02：base 为空的重连 rank 在待确认期间不得进入新成员的 ADD 载荷。
       修复前该 rank 被置 ACTIVE，CheckIn 会为双方各生成一条 ADD，其中一条携带空 base；
       修复后 peer 循环只看 ACTIVE/CHECKED_IN，待确认 rank 不产生任何 ADD。 */
    gm_->MarkRankReconnected(1);
    EXPECT_EQ(GetRank(1), RANK_IDLE);

    ASSERT_EQ(gm_->CheckIn(MakeInfo(0)), 0);
    gm_->Start();
    std::this_thread::sleep_for(std::chrono::milliseconds(K_WAIT_MS));
    gm_->Stop();

    EXPECT_EQ(sendCountByOp_[CONTROL_ADD_TO_WHITELIST], 0);
    EXPECT_EQ(queryTargets_, (std::vector<uint32_t>{1}));
    EXPECT_EQ(GetRank(1), RANK_IDLE);
    EXPECT_EQ(GetLink(0, 1), LINK_IDLE);
    EXPECT_EQ(GetLink(1, 0), LINK_IDLE);
}

TEST_F(GmGroupManagerTest, ConfirmedPeerAppearsInAddPayloadWithNonEmptyBase)
{
    /* TC-R1-K8S-03 延伸：base 回填后 rank 进入 CHECKED_IN，新成员 ADD 载荷里它的 base 必须非空，
       即“ACTIVE/CHECKED_IN 的 rank 一定带非空 base”这一不变式在报文层成立。 */
    gm_->MarkRankReconnected(1);
    ASSERT_EQ(GetRank(1), RANK_IDLE);
    gm_->OnLinkStateResponse(MakeInfo(1), {}, 0);
    ASSERT_EQ(GetRank(1), RANK_CHECKED_IN);

    ASSERT_EQ(gm_->CheckIn(MakeInfo(0)), 0);
    gm_->Start();
    std::this_thread::sleep_for(std::chrono::milliseconds(K_WAIT_MS));
    gm_->Stop();

    bool peerSeen = false;
    for (const auto &[targetRankId, msg] : sentMessages_) {
        if (targetRankId != 0 || SmemMessage::GetControlOp(msg) != CONTROL_ADD_TO_WHITELIST) {
            continue;
        }
        uint32_t srcRankId = 0;
        std::vector<RankFullInfo> peers;
        ASSERT_GT(SmemMessage::UnpackAddToWhitelist(msg, srcRankId, peers), 0);
        for (const auto &peer : peers) {
            if (peer.rankId != 1) {
                continue;
            }
            peerSeen = true;
            EXPECT_FALSE(peer.baseInfo.empty());
        }
    }
    EXPECT_TRUE(peerSeen);
}

TEST_F(GmGroupManagerTest, QueryLinkStates_CallsControllerForAliveRanks)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(0)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(K_RANK_TWO)), 0);

    /* Inject states: ranks 0 and 1 ACTIVE, rank 2 CHECKED_IN */
    std::vector<RankState> states(K_RANK_COUNT, RANK_IDLE);
    states[0] = RANK_ACTIVE;
    states[1] = RANK_ACTIVE;
    states[K_RANK_TWO] = RANK_CHECKED_IN;
    std::unordered_set<uint32_t> alive{0, 1, K_RANK_TWO};
    gm_->RestoreState(states, alive);

    /* Sender returns success by default */
    sendResult_ = 0;

    gm_->QueryLinkStates();
}

TEST_F(GmGroupManagerTest, OnLinkStateResponse_OutOfRangeIgnored)
{
    RankFullInfo info;
    info.rankId = K_INVALID_RANK;
    std::vector<LinkStateEntry> entries;
    gm_->OnLinkStateResponse(info, entries, 0);
    SUCCEED();
}

TEST_F(GmGroupManagerTest, OnLinkStateResponse_UpdatesLinks)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(0)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(1)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(K_RANK_TWO)), 0);

    /* Build a link state response from rank 1 to ranks 0 and K_RANK_TWO */
    RankFullInfo info = MakeInfo(1);
    LinkStateEntry e0;
    LinkStateEntry e2;
    e0.dstRankId = 0;
    e0.state = static_cast<uint8_t>(LINK_CONNECTED);
    e2.dstRankId = K_RANK_TWO;
    e2.state = static_cast<uint8_t>(LINK_CONNECTED);
    std::vector<LinkStateEntry> entries = {e0, e2};

    gm_->OnLinkStateResponse(info, entries, K_QUERY_REQUEST_ID);

    EXPECT_EQ(GetLink(1, 0), LINK_CONNECTED);
    EXPECT_EQ(GetLink(1, K_RANK_TWO), LINK_CONNECTED);
}

TEST_F(GmGroupManagerTest, OnLinkStateResponse_UnknownDstIgnored)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfo(0)), 0);

    RankFullInfo info = MakeInfo(0);
    LinkStateEntry e;
    e.dstRankId = K_INVALID_RANK;
    e.state = static_cast<uint8_t>(LINK_CONNECTED);
    std::vector<LinkStateEntry> entries = {e};

    gm_->OnLinkStateResponse(info, entries, 0);
    /* Unknown dst ignored, no crash */
    SUCCEED();
}

TEST_F(GroupManagerTest, SetRankBase_OutOfRangeNoOp)
{
    gm_->SetRankBase(K_INVALID_RANK, Bytes{0x01});
    SUCCEED();
}

TEST_F(GroupManagerTest, SetRankExternal_OutOfRangeNoOp)
{
    gm_->SetRankExternal(K_INVALID_RANK, std::vector<Bytes>{{0x01}});
    SUCCEED();
}

TEST_F(GroupManagerTest, RestoreState_WithLinksAndAlive)
{
    std::vector<RankState> states(K_RANK_COUNT, RANK_ACTIVE);
    std::vector<LinkState> links(K_RANK_COUNT * K_RANK_COUNT, LINK_CONNECTED);
    std::unordered_set<uint32_t> alive{0, K_RANK_TWO};
    gm_->RestoreState(states, links, alive);
    EXPECT_EQ(GetRank(0), RANK_ACTIVE);
    EXPECT_EQ(GetLink(0, K_RANK_TWO), LINK_CONNECTED);
}

TEST_F(GmGroupManagerTest, DelayedRemovesRetainEachDepartedInstanceAcrossRejoin)
{
    std::mutex captureMutex;
    std::condition_variable captureCond;
    std::vector<RankBaseInfo> removed;
    auto sender = [&](uint32_t, const Bytes &data) {
        SmemMessage msg;
        uint32_t target = 0;
        std::vector<RankBaseInfo> peers;
        if (SmemMessagePacker::Unpack(data.data(), data.size(), msg) >= 0 &&
            SmemMessage::UnpackRemoveFromWhitelist(msg, target, peers) >= 0) {
            std::lock_guard<std::mutex> lock(captureMutex);
            removed.insert(removed.end(), peers.begin(), peers.end());
            captureCond.notify_one();
        }
        return 0;
    };
    gm_ = SmMakeRef<SmemGroupManagerServer>(sender, K_RANK_COUNT);
    auto oldPeer = MakeInfo(K_RANK_TWO, SMEM_RANK_PROTOCOL_TRANS);
    ASSERT_EQ(gm_->CheckIn(MakeInfo(0, SMEM_RANK_PROTOCOL_TRANS)), 0);
    ASSERT_EQ(gm_->CheckIn(oldPeer), 0);
    ASSERT_EQ(gm_->Checkout(K_RANK_TWO), 0);
    auto newPeer = oldPeer;
    newPeer.baseInfo.push_back(0xFF);
    ASSERT_EQ(gm_->CheckIn(newPeer), 0);
    gm_->OnLinkBroken(K_RANK_TWO);
    gm_->Start();
    std::unique_lock<std::mutex> lock(captureMutex);
    bool received = captureCond.wait_for(lock, std::chrono::seconds(2), [&] { return removed.size() == 2U; });
    lock.unlock();
    gm_->Stop();
    ASSERT_TRUE(received);
    EXPECT_EQ(removed[0].baseInfo, oldPeer.baseInfo);
    EXPECT_EQ(removed[1].baseInfo, newPeer.baseInfo);
}

TEST_F(GroupManagerTest, RebuildActiveLinks_NoCrash)
{
    gm_->RebuildActiveLinks();
    SUCCEED();
}

/* 分离部署链路剪枝：PROXY<->PROXY 不建链，其余角色组合保持全互联 */

TEST_F(GmGroupManagerTest, ProxyProxyPair_NoLinkEstablished)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfoWithRole(0, SMEM_GROUP_RANK_ROLE_PROXY)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfoWithRole(1, SMEM_GROUP_RANK_ROLE_PROXY)), 0);

    /* 两个 PROXY 之间双向都不建链，链路保持 IDLE */
    EXPECT_EQ(GetLink(0, 1), LINK_IDLE);
    EXPECT_EQ(GetLink(1, 0), LINK_IDLE);
    /* 角色随 JOINREQ 落库，供后续重连/恢复判定使用 */
    EXPECT_EQ(gm_->GetRankRole(0), SMEM_GROUP_RANK_ROLE_PROXY);
    EXPECT_EQ(gm_->GetRankRole(1), SMEM_GROUP_RANK_ROLE_PROXY);
}

TEST_F(GmGroupManagerTest, ProxyDefaultPair_LinksEstablished)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfoWithRole(0, SMEM_GROUP_RANK_ROLE_PROXY)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfoWithRole(1, SMEM_GROUP_RANK_ROLE_PROVIDER)), 0);

    /* 只有 PROXY<->PROXY 被剪枝：PROXY<->PROVIDER 仍然双向建链 */
    EXPECT_EQ(GetLink(0, 1), LINK_EXCHANGING);
    EXPECT_EQ(GetLink(1, 0), LINK_EXCHANGING);
}

TEST_F(GmGroupManagerTest, ProxyPromotesToActive_WithoutProxyProxyLink)
{
    /* 回归：剪枝对必须从“期望链路数”里扣除，否则 PROXY rank 会因为缺少
     * PROXY<->PROXY 链路而永远停留在 CHECKED_IN，Join 超时。 */
    ASSERT_EQ(gm_->CheckIn(MakeInfoWithRole(0, SMEM_GROUP_RANK_ROLE_PROXY)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfoWithRole(1, SMEM_GROUP_RANK_ROLE_PROXY)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfoWithRole(K_RANK_TWO, SMEM_GROUP_RANK_ROLE_PROVIDER)), 0);

    std::vector<RankState> states(K_RANK_COUNT, RANK_IDLE);
    states[0] = RANK_CHECKED_IN;
    states[1] = RANK_CHECKED_IN;
    states[K_RANK_TWO] = RANK_CHECKED_IN;
    std::vector<LinkState> links(K_RANK_COUNT * K_RANK_COUNT, LINK_IDLE);
    /* rank1 与 rank0 是剪枝对（保持 IDLE）；rank1 与 rank2 已 CONNECTED */
    links[1 * K_RANK_COUNT + K_RANK_TWO] = LINK_CONNECTED;
    links[K_RANK_TWO * K_RANK_COUNT + 1] = LINK_CONNECTED;
    std::unordered_set<uint32_t> alive{0, 1, K_RANK_TWO};
    gm_->RestoreState(states, links, alive);
    gm_->RebuildActiveLinks();

    gm_->Start();
    std::this_thread::sleep_for(std::chrono::milliseconds(K_WAIT_MS));
    gm_->Stop();
    EXPECT_EQ(GetRank(1), RANK_ACTIVE);
}

TEST_F(GmGroupManagerTest, RestoreProxyPair_ForcesIdleAndStaysIdle)
{
    /* 恢复路径：即便持久化数据里存在 PROXY<->PROXY 的非 IDLE 链路，
     * 也必须被强制回 IDLE，且不进入活跃扫描表。 */
    std::vector<RankState> states(K_RANK_COUNT, RANK_IDLE);
    states[0] = RANK_ACTIVE;
    states[1] = RANK_ACTIVE;
    std::vector<LinkState> links(K_RANK_COUNT * K_RANK_COUNT, LINK_IDLE);
    links[0 * K_RANK_COUNT + 1] = LINK_EXCHANGING;
    links[1 * K_RANK_COUNT + 0] = LINK_CONNECTED;
    std::unordered_set<uint32_t> alive{0, 1};
    gm_->RestoreState(states, links, alive);
    gm_->SetRankRole(0, SMEM_GROUP_RANK_ROLE_PROXY);
    gm_->SetRankRole(1, SMEM_GROUP_RANK_ROLE_PROXY);
    gm_->RebuildActiveLinks();
    EXPECT_EQ(GetLink(0, 1), LINK_IDLE);
    EXPECT_EQ(GetLink(1, 0), LINK_IDLE);

    /* 对端上报的链路状态同样不能把剪枝对重新拉起 */
    RankFullInfo info = MakeInfoWithRole(1, SMEM_GROUP_RANK_ROLE_PROXY);
    LinkStateEntry e;
    e.dstRankId = 0;
    e.state = static_cast<uint8_t>(LINK_CONNECTED);
    gm_->OnLinkStateResponse(info, {e}, 0);
    EXPECT_EQ(GetLink(1, 0), LINK_IDLE);
}

TEST_F(GmGroupManagerTest, IdleRetry_KeepsPrunedPairIdleButArmsOtherLinks)
{
    /* 回归：30s 一次的断链重试（RetryIdleLinks）不能把剪枝对重新拉起。
     * 首次 DrivePendingTransitions 必定执行一次 idle 重试（lastIdleRetryTime_ 初值为 epoch），
     * 因此同时断言“非剪枝的 IDLE 链路被拉起”，证明这次重试确实跑过（避免断言假通过）。 */
    ASSERT_EQ(gm_->CheckIn(MakeInfoWithRole(0, SMEM_GROUP_RANK_ROLE_PROXY)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfoWithRole(1, SMEM_GROUP_RANK_ROLE_PROXY)), 0);
    ASSERT_EQ(gm_->CheckIn(MakeInfoWithRole(K_RANK_TWO, SMEM_GROUP_RANK_ROLE_PROVIDER)), 0);

    std::vector<RankState> states(K_RANK_COUNT, RANK_IDLE);
    states[0] = RANK_CHECKED_IN;
    states[1] = RANK_CHECKED_IN;
    states[K_RANK_TWO] = RANK_CHECKED_IN;
    std::vector<LinkState> links(K_RANK_COUNT * K_RANK_COUNT, LINK_IDLE);
    std::unordered_set<uint32_t> alive{0, 1, K_RANK_TWO};
    gm_->RestoreState(states, links, alive);
    gm_->RebuildActiveLinks();

    gm_->Start();
    std::this_thread::sleep_for(std::chrono::milliseconds(K_WAIT_MS));
    gm_->Stop();

    /* 剪枝对：双方都存活也不允许被重新拉起 */
    EXPECT_EQ(GetLink(0, 1), LINK_IDLE);
    EXPECT_EQ(GetLink(1, 0), LINK_IDLE);
    /* 非剪枝的 IDLE 链路（PROXY<->DEFAULT）被重试拉起 */
    EXPECT_EQ(GetLink(0, K_RANK_TWO), LINK_EXCHANGING);
}

TEST_F(GmGroupManagerTest, ShouldLink_ProxyPairPruned)
{
    gm_->SetRankRole(0, SMEM_GROUP_RANK_ROLE_PROXY);
    gm_->SetRankRole(1, SMEM_GROUP_RANK_ROLE_PROXY);
    EXPECT_FALSE(gm_->ShouldLink(0, 1));
    EXPECT_FALSE(gm_->ShouldLink(1, 0));
}

TEST_F(GmGroupManagerTest, ShouldLink_SameNodeRequiresSameNodeLayer)
{
    constexpr uint32_t kHostShm = static_cast<uint32_t>(HYBM_DOP_TYPE_HOST_SHM);
    constexpr uint32_t kDeviceUrma = static_cast<uint32_t>(HYBM_DOP_TYPE_DEVICE_URMA);
    constexpr uint32_t kSamePod = 16383U;
    constexpr uint32_t kSameServer = 4U;

    for (auto rank : {0U, 1U}) {
        gm_->rankLinkInfoValid_[rank] = true;
        gm_->rankLayerMask_[rank] = kHostShm | kDeviceUrma;
        gm_->rankSuperPodId_[rank] = kSamePod;
        gm_->rankServerId_[rank] = kSameServer;
    }
    EXPECT_TRUE(gm_->ShouldLink(0, 1));

    gm_->rankLayerMask_[1] = kDeviceUrma;
    EXPECT_FALSE(gm_->ShouldLink(0, 1));
}

TEST_F(GmGroupManagerTest, ShouldLink_RemoteNodeRequiresRemoteLayer)
{
    constexpr uint32_t kHostShm = static_cast<uint32_t>(HYBM_DOP_TYPE_HOST_SHM);
    constexpr uint32_t kDeviceUrma = static_cast<uint32_t>(HYBM_DOP_TYPE_DEVICE_URMA);
    for (auto rank : {0U, 1U}) {
        gm_->rankLinkInfoValid_[rank] = true;
        gm_->rankLayerMask_[rank] = kHostShm;
        gm_->rankSuperPodId_[rank] = 1U;
        gm_->rankServerId_[rank] = 2U;
    }
    gm_->rankSuperPodId_[1] = 3U;
    gm_->rankServerId_[1] = 4U;
    EXPECT_FALSE(gm_->ShouldLink(0, 1));

    gm_->rankLayerMask_[0] = kDeviceUrma;
    gm_->rankLayerMask_[1] = kDeviceUrma;
    EXPECT_TRUE(gm_->ShouldLink(0, 1));
}
TEST_F(GmGroupManagerTest, ShouldLink_UnlayeredRanksAreNotPruned)
{
    /* A3 独立部署不配置 tagOpInfo，两侧 layerMask 均为 0。历史上这种情况不参与分层剪枝，
     * 否则所有链路都建不起来；可达性由运行期 CanSdmaReaches / 段映射判定。 */
    for (auto rank : {0U, 1U}) {
        gm_->rankLinkInfoValid_[rank] = true;
        gm_->rankLayerMask_[rank] = 0U;
        gm_->rankSuperPodId_[rank] = 7U;
        gm_->rankServerId_[rank] = 2U;
    }
    EXPECT_TRUE(gm_->ShouldLink(0, 1));
    EXPECT_TRUE(gm_->ShouldLink(1, 0));

    /* 跨超节点也不剪枝：没有分层信息时 GM 无法判断可达性 */
    gm_->rankSuperPodId_[1] = 9U;
    EXPECT_TRUE(gm_->ShouldLink(0, 1));
}

TEST_F(GmGroupManagerTest, ShouldLink_OneSideUnlayeredIsNotPruned)
{
    constexpr uint32_t kDeviceUrma = static_cast<uint32_t>(HYBM_DOP_TYPE_DEVICE_URMA);
    for (auto rank : {0U, 1U}) {
        gm_->rankLinkInfoValid_[rank] = true;
        gm_->rankSuperPodId_[rank] = 1U;
        gm_->rankServerId_[rank] = 2U;
    }
    gm_->rankLayerMask_[0] = kDeviceUrma;
    gm_->rankLayerMask_[1] = 0U;
    EXPECT_TRUE(gm_->ShouldLink(0, 1));
}

TEST_F(GmGroupManagerTest, ShouldLink_UnlayeredFallbackKeepsProxyPairPruned)
{
    /* 未配置分层的回退只放宽"层"这一维度，角色剪枝必须仍然优先生效。 */
    gm_->SetRankRole(0, SMEM_GROUP_RANK_ROLE_PROXY);
    gm_->SetRankRole(1, SMEM_GROUP_RANK_ROLE_PROXY);
    gm_->rankLinkInfoValid_[0] = gm_->rankLinkInfoValid_[1] = true;
    gm_->rankLayerMask_[0] = gm_->rankLayerMask_[1] = 0U;
    EXPECT_FALSE(gm_->ShouldLink(0, 1));
}

TEST_F(GmGroupManagerTest, ShouldLink_SdmaLayerReachesSameSuperPodOnly)
{
    /* SDMA 的可达域是「同 server 或同 superPod」（见 MemSegment::CanSdmaReaches）：跨 server 但同 superPod
     * 时不能按“同机层”剪掉，跨 superPod 才不可达。 */
    constexpr uint32_t kSdmaLayer = 1U << 1; // kRankLayerSdma
    constexpr uint32_t kSamePod = 5U;
    for (auto rank : {0U, 1U}) {
        gm_->rankLinkInfoValid_[rank] = true;
        gm_->rankLayerMask_[rank] = kSdmaLayer;
        gm_->rankSuperPodId_[rank] = kSamePod;
    }
    gm_->rankServerId_[0] = 2U;
    gm_->rankServerId_[1] = 3U;
    EXPECT_TRUE(gm_->ShouldLink(0, 1));

    gm_->rankSuperPodId_[1] = kSamePod + 1U;
    EXPECT_FALSE(gm_->ShouldLink(0, 1));
}

TEST_F(GmGroupManagerTest, ResetRankState_ClearsRole)
{
    ASSERT_EQ(gm_->CheckIn(MakeInfoWithRole(0, SMEM_GROUP_RANK_ROLE_PROXY)), 0);
    EXPECT_EQ(gm_->GetRankRole(0), SMEM_GROUP_RANK_ROLE_PROXY);

    /* 退出后角色清为未知（不再声称其贡献内存），避免下一次以其它角色加入时沿用旧角色导致误剪枝 */
    ASSERT_EQ(gm_->Checkout(0), 0);
    EXPECT_EQ(gm_->GetRankRole(0), SMEM_GROUP_RANK_ROLE_UNKNOWN);
}

TEST_F(GmGroupManagerTest, PeriodicProbesFollowRecoveredProviderMetadata)
{
    gm_->SetSendFunc({});
    gm_->MarkRankReconnected(0);
    gm_->MarkRankReconnected(1);
    gm_->SetSendFunc(MakeSender());
    gm_->OnLinkStateResponse(MakeInfoWithRole(1, SMEM_GROUP_RANK_ROLE_PROXY), {}, 0);
    auto info = MakeInfoWithRole(0, SMEM_GROUP_RANK_ROLE_PROVIDER);
    mf::HostExportInfo exported{};
    exported.memSegType = mf::HYBM_DRAM_PROVIDER;
    info.externalInfo = {Bytes(sizeof(exported))};
    std::memcpy(info.externalInfo[0].data(), &exported, sizeof(exported));
    gm_->OnLinkStateResponse(info, {}, 0);

    gm_->lastLinkQueryTime_ = {};
    gm_->DrivePendingTransitions();
    EXPECT_NE(gm_->lastLinkQueryTime_, std::chrono::steady_clock::time_point{});
    EXPECT_TRUE(std::any_of(gm_->sendQueue_.begin(), gm_->sendQueue_.end(),
                            [](const auto &task) { return task.periodicQuery && task.srcRank == 1; }));

    EXPECT_EQ(gm_->Checkout(0), 0);
    gm_->lastLinkQueryTime_ = {};
    gm_->DrivePendingTransitions();
    EXPECT_EQ(gm_->lastLinkQueryTime_, std::chrono::steady_clock::time_point{});
    const auto sent = sendCallCount_;
    EXPECT_EQ(gm_->SendBatchQueryLinkState(1, K_QUERY_REQUEST_ID, true), 0);
    EXPECT_EQ(sendCallCount_, sent);
}

TEST_F(GmGroupManagerTest, OnLinkStateResponse_BackfillsRoleFromPeer)
{
    /* 非 etcd 模式下 meta 重启：rank 以 rec:1 重连（不发 JOINREQ），base 为空，
       先保持 IDLE + pending；角色只能靠 LNKSRSP 回带，回填后剪枝判定必须立即生效。 */
    gm_->MarkRankReconnected(0);
    gm_->MarkRankReconnected(1);
    EXPECT_EQ(GetRank(0), RANK_IDLE);
    EXPECT_EQ(GetRank(1), RANK_IDLE);
    EXPECT_EQ(gm_->GetRankRole(1), SMEM_GROUP_RANK_ROLE_UNKNOWN);

    /* rank0 先确认登记为 PROXY，作为 rank1 的剪枝对端 */
    gm_->OnLinkStateResponse(MakeInfoWithRole(0, SMEM_GROUP_RANK_ROLE_PROXY), {}, 0);
    EXPECT_EQ(GetRank(0), RANK_CHECKED_IN);
    EXPECT_EQ(gm_->GetRankRole(0), SMEM_GROUP_RANK_ROLE_PROXY);

    RankFullInfo info = MakeInfoWithRole(1, SMEM_GROUP_RANK_ROLE_PROXY);
    LinkStateEntry e;
    e.dstRankId = 0;
    e.state = static_cast<uint8_t>(LINK_CONNECTED);
    gm_->OnLinkStateResponse(info, {e}, 0);

    /* 首次有效上报：rank1 登记为 CHECKED_IN，角色回填为 PROXY */
    EXPECT_EQ(GetRank(1), RANK_CHECKED_IN);
    EXPECT_EQ(gm_->GetRankRole(1), SMEM_GROUP_RANK_ROLE_PROXY);
    /* 角色回填后，剪枝对即便对端上报 CONNECTED 也必须被强制回 IDLE，且不建链 */
    EXPECT_EQ(GetLink(1, 0), LINK_IDLE);
    EXPECT_EQ(GetLink(0, 1), LINK_IDLE);
}

TEST_F(GmGroupManagerTest, StaleFilterPassesPendingConfirmRank)
{
    /* 适配1：待确认 rank 的状态是 IDLE，其 LNKSRSP 不能被 stale 过滤按状态丢弃，否则 base 永远回填不了。
       standalone=true 且已登记同 reqId 的查询，使条件2 放行，只剩条件1 需靠待确认集合放行。 */
    gm_->providerRanks_.insert(0);
    gm_->rankRole_[1] = SMEM_GROUP_RANK_ROLE_PROVIDER;
    gm_->recoveringRanks_[1] = std::chrono::steady_clock::now();
    gm_->pendingLinkQueries_[1] = {999U, false, std::chrono::steady_clock::now()};

    /* 条件2（reqId 防过期）原封不动：reqId 不匹配的响应仍按 stale 丢弃 */
    gm_->OnLinkStateResponse(MakeInfoWithRole(1, SMEM_GROUP_RANK_ROLE_PROVIDER), {}, 998U);
    EXPECT_TRUE(gm_->rankBase_[1].empty());
    EXPECT_EQ(GetRank(1), RANK_IDLE);

    RankFullInfo info = MakeInfoWithRole(1, SMEM_GROUP_RANK_ROLE_PROVIDER);
    gm_->OnLinkStateResponse(info, {}, 999U);
    EXPECT_EQ(gm_->rankBase_[1], info.baseInfo);
    EXPECT_EQ(GetRank(1), RANK_CHECKED_IN);
    EXPECT_EQ(gm_->recoveringRanks_.count(1), 0U);
}

TEST_F(GmGroupManagerTest, QueryGatePassesPendingConfirmRank)
{
    /* 适配2：待确认 rank 的状态是 IDLE，其恢复 QUERY 不能被状态门控吞掉，否则客户端永远不会回 LNKSRSP */
    gm_->recoveringRanks_[1] = std::chrono::steady_clock::now();

    EXPECT_EQ(gm_->SendBatchQueryLinkState(1, 1U), 0);
    EXPECT_EQ(sendCallCount_, 1);
    EXPECT_EQ(queryTargets_, (std::vector<uint32_t>{1}));

    /* 门控对非待确认的 IDLE rank 仍然生效 */
    EXPECT_EQ(gm_->SendBatchQueryLinkState(K_RANK_TWO, 1U), 0);
    EXPECT_EQ(sendCallCount_, 1);
}

} // namespace smem
} // namespace ock
