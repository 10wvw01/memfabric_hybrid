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

#ifndef ACC_LINKS_ACC_HTTP_SERVER_DEFAULT_H
#define ACC_LINKS_ACC_HTTP_SERVER_DEFAULT_H

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_map>

#include "acc_http_request_context.h"
#include "acc_http_server.h"
#include "acc_tcp_server_default.h"

namespace ock {
namespace acc {

/**
 * @brief HTTP server extending AccTcpServerDefault with path-based routing
 *
 * AccHttpServerDefault replaces the binary msgType dispatch with HTTP method + URI
 * route matching. On each new connection it creates AccHttpLinkDefault instances
 * (via the link factory) and registers HandleHttpRequest as
 * the worker callback. Routes are registered with RegisterHttpHandler().
 */
class AccHttpServerDefault : public AccTcpServerDefault, public AccHttpServer {
public:
    AccHttpServerDefault()
    {
        linkBlocking_ = false;
    }
    ~AccHttpServerDefault() noexcept override;

    Result Start(const AccHttpServerOptions &opt, const AccTlsOption &tlsOption) override;

    void Stop() override;
    void StopAfterFork() override;

    /**
     * @brief Register a handler for a given HTTP method and URI path
     *
     * Wildcard path "*" matches any URI for the given method, acting as a
     * fallback. Duplicate (method, path) registrations are not allowed.
     *
     * @param method  [in] HTTP method (GET, POST, etc.)
     * @param path    [in] URI path, e.g. "/api/data", or "*" for wildcard
     * @param handler [in] callback invoked when a matching request arrives
     */
    void RegisterHttpHandler(AccHttpMethod method, const std::string &path, const AccHttpReqHandler &handler) override;

protected:
    Result ValidateHandler() const override;

    Result StartListener() override;

    Result StartWorkers() override;

    Result HandleNewConnection(const AccConnReq &req, const AccTcpLinkDefaultPtr &newLink) override;
    Result HandleLinkBroken(const AccTcpLinkDefaultPtr &link) override;

private:
    Result HandleHttpRequest(const AccTcpRequestContext &context);

    bool IsPathRegistered(const std::string &path) const;

    void IdleCheckLoop();

    void StopIdleCheck();

    /* route table: key = "METHOD:/path", value = handler */
    std::unordered_map<std::string, AccHttpReqHandler> httpHandlers_;
    size_t maxBodySize_ = HTTP_DEFAULT_MAX_BODY_SIZE;

    std::unordered_map<uint32_t, AccTcpLinkDefaultPtr> httpLinks_;
    std::mutex httpLinksMutex_;
    std::thread idleCheckThread_;
    std::atomic<bool> idleCheckRunning_{false};
    std::condition_variable idleCheckCv_;
    std::mutex cvMutex_;
};

using AccHttpServerDefaultPtr = AccRef<AccHttpServerDefault>;

} // namespace acc
} // namespace ock

#endif // ACC_LINKS_ACC_HTTP_SERVER_DEFAULT_H
