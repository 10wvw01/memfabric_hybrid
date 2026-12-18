/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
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

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#define protected public
#include "acc_tcp_worker.h"
#include "acc_tcp_link.h"
#include "acc_tcp_link_complex_default.h"
#undef protected
#define private   public
#define protected public
#include "acc_tcp_server.h"
#include "acc_tcp_server_default.h"
#undef private
#undef protected

namespace {
#define MOCKER_CPP(api, TT) MOCKCPP_NS::mockAPI(#api, reinterpret_cast<TT>(api))
using namespace ock::acc;

constexpr int16_t HANDSHAKE_BIZ_OP = 1;
constexpr int CLIENT_RECV_TIMEOUT_SEC = 5;

/* 绑定 0 端口取系统分配的临时端口，避免固定端口与宿主进程冲突 */
int AllocFreePort()
{
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return 0;
    }
    struct sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_port = 0;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::bind(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return 0;
    }
    socklen_t len = sizeof(addr);
    if (::getsockname(fd, reinterpret_cast<struct sockaddr *>(&addr), &len) != 0) {
        ::close(fd);
        return 0;
    }
    ::close(fd);
    return ntohs(addr.sin_port);
}

bool RecvAll(int fd, void *buf, size_t len)
{
    auto *pos = static_cast<uint8_t *>(buf);
    size_t received = 0;
    while (received < len) {
        auto ret = ::recv(fd, pos + received, len - received, 0);
        if (ret <= 0) {
            return false;
        }
        received += static_cast<size_t>(ret);
    }
    return true;
}

int OpenClient(uint16_t port)
{
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return -1;
    }
    struct timeval timeout {};
    timeout.tv_sec = CLIENT_RECV_TIMEOUT_SEC;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    struct sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

bool SendConnReq(int fd, int16_t magic, int16_t version, uint64_t rankId)
{
    AccConnReq req;
    req.magic = magic;
    req.version = version;
    req.rankId = rankId;
    return ::send(fd, &req, sizeof(req), 0) == static_cast<ssize_t>(sizeof(req));
}

bool ReadBizFrame(int fd, AccMsgHeader &header, uint32_t &payload)
{
    if (!RecvAll(fd, &header, sizeof(header))) {
        return false;
    }
    if (header.bodyLen != sizeof(payload)) {
        return false;
    }
    return RecvAll(fd, &payload, sizeof(payload));
}

class AccHandshakeOrderTest : public testing::Test {
public:
    void SetUp() override;
    void TearDown() override;

    AccTcpServerDefault *DefaultServer()
    {
        return dynamic_cast<AccTcpServerDefault *>(server_.Get());
    }

    void StartServer(uint32_t maxWorldSize);

    /* 读取 worker 当前占用的链路配额，与 WorkerSelect/WorkerLinkCntUpdate 共用同一把锁 */
    uint32_t QuotaOf(uint32_t workerIdx)
    {
        auto *srv = DefaultServer();
        if (srv == nullptr) {
            return 0;
        }
        std::lock_guard<std::mutex> guard(srv->linkCntMutex);
        const auto it = srv->workerLinkCnt_.find(workerIdx);
        return it == srv->workerLinkCnt_.end() ? 0U : it->second;
    }

    /* 建立一条握手成功的连接，返回客户端 fd；失败返回 -1 */
    int ConnectOk()
    {
        int fd = OpenClient(port_);
        AccConnResp resp{};
        if (fd < 0 || !SendConnReq(fd, 0, 0, 0) || !RecvAll(fd, &resp, sizeof(resp)) || resp.result != ACC_OK) {
            if (fd >= 0) {
                ::close(fd);
            }
            return -1;
        }
        return fd;
    }

    bool WaitFor(const std::function<bool()> &cond, int timeoutMs = 3000)
    {
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
        while (std::chrono::steady_clock::now() < deadline) {
            if (cond()) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return cond();
    }

protected:
    AccTcpServerPtr server_ = nullptr;
    uint16_t port_ = 0;
    std::atomic<int> newLinkCalls_{0};
    std::atomic<int> brokenCalls_{0};
    std::function<int(const AccConnReq &, const AccTcpLinkComplexPtr &)> onNewLink_;
};

void AccHandshakeOrderTest::SetUp()
{
    port_ = static_cast<uint16_t>(AllocFreePort());
    ASSERT_NE(port_, 0);

    server_ = AccTcpServer::Create();
    ASSERT_NE(server_, nullptr);
    onNewLink_ = [](const AccConnReq &, const AccTcpLinkComplexPtr &) { return 0; };
    server_->RegisterNewRequestHandler(HANDSHAKE_BIZ_OP, [](const AccTcpRequestContext &) { return 0; });
    server_->RegisterNewLinkHandler([this](const AccConnReq &req, const AccTcpLinkComplexPtr &link) {
        ++newLinkCalls_;
        return onNewLink_(req, link);
    });
    server_->RegisterLinkBrokenHandler([this](const AccTcpLinkComplexPtr &) {
        ++brokenCalls_;
        return 0;
    });
    StartServer(64);
}

void AccHandshakeOrderTest::StartServer(uint32_t maxWorldSize)
{
    AccTcpServerOptions opts;
    opts.enableListener = true;
    opts.listenIp = "127.0.0.1";
    opts.listenPort = port_;
    opts.reusePort = false;
    opts.workerCount = 1;
    opts.workerPollTimeoutMs = 48;
    opts.linkSendQueueSize = 128;
    opts.maxWorldSize = maxWorldSize;
    ASSERT_EQ(server_->Start(opts, AccTlsOption()), ACC_OK);
}

void AccHandshakeOrderTest::TearDown()
{
    if (server_ != nullptr) {
        server_->Stop();
        server_ = nullptr;
    }
    GlobalMockObject::verify();
}

/* UT-15-01：回调内立即发业务帧，客户端读到的首帧必须是 AccConnResp{0}，业务帧紧随其后 */
TEST_F(AccHandshakeOrderTest, FirstFrameIsConnRespBeforeBizFrames)
{
    onNewLink_ = [](const AccConnReq &, const AccTcpLinkComplexPtr &link) {
        uint32_t payload = 0xA5A5A5A5;
        auto data = AccDataBuffer::Create(&payload, sizeof(payload));
        EXPECT_NE(data, nullptr);
        /* 此链路尚未 AddLink，返回错误属预期；帧已入队，AddLink 后由 worker 冲刷 */
        (void)link->NonBlockSend(HANDSHAKE_BIZ_OP, 7, data, nullptr);
        return 0;
    };

    constexpr int ROUNDS = 50;
    for (int i = 0; i < ROUNDS; ++i) {
        int fd = OpenClient(port_);
        ASSERT_GE(fd, 0) << "round " << i;
        ASSERT_TRUE(SendConnReq(fd, 0, 0, 0));
        AccConnResp resp{};
        ASSERT_TRUE(RecvAll(fd, &resp, sizeof(resp))) << "round " << i;
        EXPECT_EQ(ACC_OK, resp.result) << "round " << i;
        AccMsgHeader header{};
        uint32_t payload = 0;
        ASSERT_TRUE(ReadBizFrame(fd, header, payload)) << "round " << i;
        EXPECT_EQ(HANDSHAKE_BIZ_OP, header.type) << "round " << i;
        EXPECT_EQ(7U, header.seqNo) << "round " << i;
        EXPECT_EQ(0xA5A5A5A5U, payload) << "round " << i;
        ::close(fd);
    }
    EXPECT_EQ(ROUNDS, newLinkCalls_.load());
}

/* UT-15-10：回调内一次发 100 帧，首帧仍是响应，100 帧按序完整到达 */
TEST_F(AccHandshakeOrderTest, HundredFramesInCallbackKeepOrder)
{
    constexpr uint32_t FRAME_COUNT = 100;
    onNewLink_ = [](const AccConnReq &, const AccTcpLinkComplexPtr &link) {
        for (uint32_t i = 0; i < FRAME_COUNT; ++i) {
            auto data = AccDataBuffer::Create(&i, sizeof(i));
            EXPECT_NE(data, nullptr);
            (void)link->NonBlockSend(HANDSHAKE_BIZ_OP, i, data, nullptr);
        }
        return 0;
    };

    int fd = OpenClient(port_);
    ASSERT_GE(fd, 0);
    ASSERT_TRUE(SendConnReq(fd, 0, 0, 0));
    AccConnResp resp{};
    ASSERT_TRUE(RecvAll(fd, &resp, sizeof(resp)));
    EXPECT_EQ(ACC_OK, resp.result);
    for (uint32_t i = 0; i < FRAME_COUNT; ++i) {
        AccMsgHeader header{};
        uint32_t payload = 0;
        ASSERT_TRUE(ReadBizFrame(fd, header, payload)) << "frame " << i;
        EXPECT_EQ(HANDSHAKE_BIZ_OP, header.type) << "frame " << i;
        EXPECT_EQ(i, header.seqNo) << "frame " << i;
        EXPECT_EQ(i, payload) << "frame " << i;
    }
    ::close(fd);
}

/* UT-15-02：业务回调返回失败，客户端收到负响应，且不进入 AddLink */
TEST_F(AccHandshakeOrderTest, CallbackFailureReturnsNegativeResp)
{
    onNewLink_ = [](const AccConnReq &, const AccTcpLinkComplexPtr &) { return static_cast<int32_t>(ACC_ERROR); };

    int fd = OpenClient(port_);
    ASSERT_GE(fd, 0);
    ASSERT_TRUE(SendConnReq(fd, 0, 0, 0));
    AccConnResp resp{};
    ASSERT_TRUE(RecvAll(fd, &resp, sizeof(resp)));
    EXPECT_EQ(ACC_ERROR, resp.result);
    /* 回调失败路径不 AddLink，链路随 listener 局部引用释放而关闭 */
    char c = 0;
    EXPECT_EQ(0, ::recv(fd, &c, 1, 0));
    EXPECT_EQ(1, newLinkCalls_.load());
    ASSERT_NE(DefaultServer(), nullptr);
    EXPECT_TRUE(DefaultServer()->connectedLinks_.empty());
    ::close(fd);
}

/* UT-15-07：magic/version 不匹配时回负响应，且业务回调不被执行 */
TEST_F(AccHandshakeOrderTest, InvalidMagicOrVersionReturnsNegativeResp)
{
    for (const auto &pair : std::vector<std::pair<int16_t, int16_t>>{{1, 0}, {0, 99}}) {
        int fd = OpenClient(port_);
        ASSERT_GE(fd, 0);
        ASSERT_TRUE(SendConnReq(fd, pair.first, pair.second, 0));
        AccConnResp resp{};
        ASSERT_TRUE(RecvAll(fd, &resp, sizeof(resp)));
        EXPECT_EQ(ACC_ERROR, resp.result) << "magic " << pair.first << " version " << pair.second;
        ::close(fd);
    }
    EXPECT_EQ(0, newLinkCalls_.load());
    ASSERT_NE(DefaultServer(), nullptr);
    EXPECT_TRUE(DefaultServer()->connectedLinks_.empty());
}

/* UT-15-04：AddLink 失败发生在成功响应之后，必须回滚并通知业务断链 */
TEST_F(AccHandshakeOrderTest, AddLinkFailureRollsBackAfterSuccessResp)
{
    MOCKER_CPP(&AccTcpWorker::AddLink, int32_t(*)(const AccTcpLinkDefaultPtr &, uint32_t))
        .stubs()
        .will(returnValue(static_cast<int32_t>(ACC_ERROR)));

    int fd = OpenClient(port_);
    ASSERT_GE(fd, 0);
    ASSERT_TRUE(SendConnReq(fd, 0, 0, 0));
    /* 响应先于 AddLink 发出，因此客户端先看到成功响应，随后链路被服务端关闭 */
    AccConnResp resp{};
    ASSERT_TRUE(RecvAll(fd, &resp, sizeof(resp)));
    EXPECT_EQ(ACC_OK, resp.result);
    char c = 0;
    EXPECT_EQ(0, ::recv(fd, &c, 1, 0));
    EXPECT_TRUE(WaitFor([this] { return brokenCalls_.load() == 1; }));
    ASSERT_NE(DefaultServer(), nullptr);
    /* 断链回调先于配额回退执行，须等回退完成再断言；配额与 connectedLinks_ 分别由 linkCntMutex / mutex_ 保护 */
    EXPECT_TRUE(WaitFor([this] { return QuotaOf(0) == 0U; }));
    {
        std::lock_guard<std::mutex> guard(DefaultServer()->mutex_);
        EXPECT_TRUE(DefaultServer()->connectedLinks_.empty());
    }
    ::close(fd);
}

/* UT-15-08：worker 配额耗尽时回负响应，不初始化链路也不回调业务 */
TEST_F(AccHandshakeOrderTest, NoAvailableWorkerReturnsNegativeResp)
{
    server_->Stop();
    StartServer(1);

    int first = OpenClient(port_);
    ASSERT_GE(first, 0);
    ASSERT_TRUE(SendConnReq(first, 0, 0, 0));
    AccConnResp firstResp{};
    ASSERT_TRUE(RecvAll(first, &firstResp, sizeof(firstResp)));
    EXPECT_EQ(ACC_OK, firstResp.result);

    int second = OpenClient(port_);
    ASSERT_GE(second, 0);
    ASSERT_TRUE(SendConnReq(second, 0, 0, 0));
    AccConnResp secondResp{};
    ASSERT_TRUE(RecvAll(second, &secondResp, sizeof(secondResp)));
    EXPECT_EQ(ACC_ERROR, secondResp.result);
    EXPECT_EQ(1, newLinkCalls_.load());

    ::close(second);
    ::close(first);
}

/* UT-15-12：多客户端并发接入，各自首帧都是响应，业务帧不串流 */
TEST_F(AccHandshakeOrderTest, ConcurrentHandshakesKeepFirstFrameOrder)
{
    onNewLink_ = [](const AccConnReq &req, const AccTcpLinkComplexPtr &link) {
        auto payload = static_cast<uint32_t>(req.rankId);
        auto data = AccDataBuffer::Create(&payload, sizeof(payload));
        EXPECT_NE(data, nullptr);
        (void)link->NonBlockSend(HANDSHAKE_BIZ_OP, payload, data, nullptr);
        return 0;
    };

    constexpr uint32_t CLIENT_COUNT = 16;
    std::vector<int> fds(CLIENT_COUNT, -1);
    std::atomic<uint32_t> connected{0};
    std::vector<std::thread> threads;
    for (uint32_t i = 0; i < CLIENT_COUNT; ++i) {
        threads.emplace_back([this, i, &fds, &connected] {
            int fd = OpenClient(port_);
            if (fd < 0) {
                return;
            }
            if (!SendConnReq(fd, 0, 0, i)) {
                ::close(fd);
                return;
            }
            fds[i] = fd;
            ++connected;
        });
    }
    for (auto &t : threads) {
        t.join();
    }
    ASSERT_EQ(CLIENT_COUNT, connected.load());

    for (uint32_t i = 0; i < CLIENT_COUNT; ++i) {
        ASSERT_GE(fds[i], 0);
        AccConnResp resp{};
        ASSERT_TRUE(RecvAll(fds[i], &resp, sizeof(resp))) << "client " << i;
        EXPECT_EQ(ACC_OK, resp.result) << "client " << i;
        AccMsgHeader header{};
        uint32_t payload = 0;
        ASSERT_TRUE(ReadBizFrame(fds[i], header, payload)) << "client " << i;
        EXPECT_EQ(HANDSHAKE_BIZ_OP, header.type) << "client " << i;
        EXPECT_EQ(i, payload) << "client " << i;
        ::close(fds[i]);
    }
    EXPECT_EQ(CLIENT_COUNT, static_cast<uint32_t>(newLinkCalls_.load()));
}

/* UT-15-13：magic 不符时尚未占用 worker 配额，回负响应后配额必须与基线一致（不能多减） */
TEST_F(AccHandshakeOrderTest, InvalidMagicKeepsQuotaUnchanged)
{
    int baseline = ConnectOk();
    ASSERT_GE(baseline, 0);
    ASSERT_EQ(1U, QuotaOf(0));

    int bad = OpenClient(port_);
    ASSERT_GE(bad, 0);
    ASSERT_TRUE(SendConnReq(bad, 1, 0, 0));
    AccConnResp resp{};
    ASSERT_TRUE(RecvAll(bad, &resp, sizeof(resp)));
    EXPECT_EQ(ACC_ERROR, resp.result);
    /* listener 释放链路引用（即 HandleNewConnection 已返回）后客户端才看到 EOF，以此同步后再查配额 */
    char c = 0;
    EXPECT_EQ(0, ::recv(bad, &c, 1, 0));
    EXPECT_EQ(1U, QuotaOf(0));
    EXPECT_EQ(0, brokenCalls_.load());
    ASSERT_NE(DefaultServer(), nullptr);
    EXPECT_EQ(1U, DefaultServer()->connectedLinks_.size());
    ::close(bad);
    ::close(baseline);
}

/* UT-15-14：成功响应写出失败（EPIPE）须完整回滚并通知断链，且配额只回退一次 */
TEST_F(AccHandshakeOrderTest, BlockSendFailureDecrementsQuotaOnce)
{
    int baseline = ConnectOk();
    ASSERT_GE(baseline, 0);
    ASSERT_EQ(1U, QuotaOf(0));

    /* 在业务回调里关掉服务端写半边，使随后的 BlockSend 真实得到 EPIPE，而链路仍是 established 状态 */
    onNewLink_ = [](const AccConnReq &, const AccTcpLinkComplexPtr &link) {
        EXPECT_EQ(0, ::shutdown(link->fd_, SHUT_WR));
        return 0;
    };

    int failed = OpenClient(port_);
    ASSERT_GE(failed, 0);
    ASSERT_TRUE(SendConnReq(failed, 0, 0, 0));
    /* 写失败发生在成功响应阶段，收尾必须走完整断链流程 */
    EXPECT_TRUE(WaitFor([this] { return brokenCalls_.load() == 1; }));
    /* 断链回调先于配额回退执行；此时配额为基线 1 + 新连接 1 = 2，等它离开 2 再断言：
       只回退一次应回到 1，若收尾与外层各减一次则会变成 0 */
    EXPECT_TRUE(WaitFor([this] { return QuotaOf(0) != 2U; }));
    EXPECT_EQ(1U, QuotaOf(0));
    ASSERT_NE(DefaultServer(), nullptr);
    EXPECT_EQ(1U, DefaultServer()->connectedLinks_.size());
    char c = 0;
    EXPECT_EQ(0, ::recv(failed, &c, 1, 0));
    ::close(failed);
    ::close(baseline);
}
} // namespace
