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

#ifndef MEMFABRIC_HYBRID_SMEM_NET_ASYNC_GROUP_MANAGER_H
#define MEMFABRIC_HYBRID_SMEM_NET_ASYNC_GROUP_MANAGER_H

#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <functional>

#include "smem_group_manager.h"
#include "smem_async_callback_guard.h"

namespace ock::smem {

class SmemGroupCommandAsyncDispatcher {
public:
    using WhitelistCallback =
        std::function<int(uint32_t rankId, const std::vector<RankFullInfo> &others, uint64_t reqId)>;
    using ConnectionCallback =
        std::function<int(uint32_t rankId, const std::vector<RankFullInfo> &others, uint64_t reqId)>;
    using LinkStateQueryCallback = std::function<std::vector<LinkStateEntry>()>;
    using SendLinkStateFunc = std::function<void(const std::vector<LinkStateEntry> &, uint64_t)>;
    using AddSlicesCallback = std::function<int(uint32_t extendingRankId, const MultiBytes &newSlices, uint64_t reqId)>;
    using SendAckBatchFunc =
        std::function<void(ControlOp ackOp, uint32_t senderRankId, const std::vector<uint32_t> &targetRankIds,
                           const std::vector<int32_t> &results, uint64_t requestId)>;

    explicit SmemGroupCommandAsyncDispatcher(SmemGroupManager *groupMgr) noexcept;
    virtual ~SmemGroupCommandAsyncDispatcher() noexcept;

    SmemGroupCommandAsyncDispatcher(const SmemGroupCommandAsyncDispatcher &) = delete;
    SmemGroupCommandAsyncDispatcher &operator=(const SmemGroupCommandAsyncDispatcher &) = delete;

    bool Start() noexcept;
    void Stop() noexcept;

    void SetLocalRankId(uint32_t rankId) noexcept
    {
        localRankId_ = rankId;
    }

    void SetSendAckBatchFunc(SendAckBatchFunc func) noexcept
    {
        sendAckBatch_ = std::move(func);
    }

    void SetWhitelistCallback(WhitelistCallback cb) noexcept
    {
        callbackGuard_.Open();
        onAddToWhitelist_ = std::move(cb);
    }

    void SetRemoveWhitelistCallback(WhitelistCallback cb) noexcept
    {
        callbackGuard_.Open();
        onRemoveFromWhitelist_ = std::move(cb);
    }

    void SetConnectionCallback(ConnectionCallback cb) noexcept
    {
        callbackGuard_.Open();
        onEstablishConnection_ = std::move(cb);
    }

    void SetLinkStateQueryCallback(LinkStateQueryCallback cb) noexcept
    {
        callbackGuard_.Open();
        std::lock_guard<std::mutex> lock(mutex_);
        onQueryLinkState_ = std::move(cb);
    }

    bool HasLinkStateQueryCallback() noexcept
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return static_cast<bool>(onQueryLinkState_);
    }

    void SetSendLinkStateFunc(SendLinkStateFunc func) noexcept
    {
        sendLinkState_ = std::move(func);
    }

    void SetAddSlicesCallback(AddSlicesCallback cb) noexcept
    {
        callbackGuard_.Open();
        onAddSlices_ = std::move(cb);
    }

    bool DetachCallbacks(uint64_t timeoutMs) noexcept;

    void EnqueueAddToWhitelist(uint32_t rankId, std::vector<RankFullInfo> &&others, uint64_t reqId) noexcept;
    void EnqueueRemoveFromWhitelist(uint32_t rankId, std::vector<RankFullInfo> &&others, uint64_t reqId) noexcept;
    void EnqueueEstablishConnection(uint32_t rankId, std::vector<RankFullInfo> &&peers, uint64_t reqId) noexcept;
    void EnqueueQueryLinkState(uint64_t reqId) noexcept;
    void EnqueueAddSlices(uint32_t extendingRankId, MultiBytes &&newSlices, uint64_t reqId) noexcept;

private:
    struct WhitelistRequest {
        uint32_t rankId;
        std::vector<RankFullInfo> others;
        uint64_t reqId;
    };

    struct ConnEstablishRequest {
        uint32_t rankId;
        std::vector<RankFullInfo> peers;
        uint64_t reqId;
    };

    struct AddSlicesRequest {
        uint32_t extendingRankId;
        MultiBytes newSlices;
        uint64_t reqId;
    };

    // Jobs drained from the incoming queues in one background-loop iteration.
    struct DrainedJobs {
        std::vector<WhitelistRequest> addJobs;
        std::vector<WhitelistRequest> rmvJobs;
        std::vector<ConnEstablishRequest> connJobs;
        std::vector<AddSlicesRequest> slicesJobs;
        uint64_t queryReqId = 0;
        bool doQuery = false;
    };

    void BackgroundThread() noexcept;
    void DrainQueues(DrainedJobs &jobs) noexcept;
    void ProcessDrainedJobs(const DrainedJobs &jobs) noexcept;
    void BackgroundAddWhiteList(const WhitelistRequest &req, uint64_t reqId) noexcept;
    void BackgroundRmvWhiteList(const WhitelistRequest &req, uint64_t reqId) noexcept;
    void BackgroundEstablishConnection(const ConnEstablishRequest &req, uint64_t reqId) noexcept;
    void BackgroundQueryLinkState(uint64_t reqId) noexcept;
    void BackgroundAddSlices(const AddSlicesRequest &req, uint64_t reqId) noexcept;

    void SendAck(ControlOp ackOp, const std::vector<uint32_t> &targetRankIds, const std::vector<int32_t> &results,
                 uint64_t reqId) noexcept;

    SmemGroupManager *groupManager_;
    uint32_t localRankId_{0};
    std::atomic<bool> started_{false};
    std::thread backgroundThread_;
    std::mutex mutex_;
    std::condition_variable cond_;

    std::vector<WhitelistRequest> addWhitelistQueue_;
    std::vector<WhitelistRequest> removeWhitelistQueue_;
    std::deque<ConnEstablishRequest> connectionQueue_;
    std::vector<AddSlicesRequest> addSlicesQueue_;

    uint64_t queryLinkStateReqId_{0};
    bool hasQueryLinkState_{false};

    SmemAsyncCallbackGuard callbackGuard_;
    // 后台线程退出前归还本库在该线程上绑定的设备引用
    std::function<void()> resetThreadDeviceRefs_;
    WhitelistCallback onAddToWhitelist_;
    WhitelistCallback onRemoveFromWhitelist_;
    ConnectionCallback onEstablishConnection_;
    LinkStateQueryCallback onQueryLinkState_;
    AddSlicesCallback onAddSlices_;
    SendAckBatchFunc sendAckBatch_;
    SendLinkStateFunc sendLinkState_;
};

} // namespace ock::smem

#endif // MEMFABRIC_HYBRID_SMEM_NET_ASYNC_GROUP_MANAGER_H
