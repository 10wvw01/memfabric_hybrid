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
#ifndef MEMFABRIC_HYBRID_HYBM_LOCAL_COPY_URMA_ENGINE_H
#define MEMFABRIC_HYBRID_HYBM_LOCAL_COPY_URMA_ENGINE_H

#include <mutex>
#include <vector>

#include "hybm_local_copy_define.h"
#include "hybm_local_copy_engine.h"
#include "hybm_transport_manager.h"
#include "hybm_types.h"

namespace ock {
namespace mf {

// 自建链拷贝引擎：只负责 URMA 链路与链上拷贝，选路（URMA/ACL）与降级由 wrapper 层负责。
// 单池死绑：host/device 两个 transport 绑定 config.hostAddr 区间，Init 时一次性建立，
// 生命周期与引擎相同；建链失败以错误码返回，不做内部降级。虚函数供 UT 注入替身。
class HybmLocalCopyUrmaEngine : public HybmLocalCopyEngine {
public:
    explicit HybmLocalCopyUrmaEngine(const hybm_lcopy_config_t &config);
    ~HybmLocalCopyUrmaEngine() override;

    Result Init() override;
    bool CanUseLocalCopyEngine(uint32_t direction, void **dsts, const void **srcs, const uint64_t *sizes,
                               uint32_t count) const override;
    Result BatchCopy(void **dsts, const void **srcs, const uint64_t *sizes, uint32_t count, void *stream) override;
    Result Synchronize(void *stream) override;

protected:
    virtual Result BuildLink();
    virtual void Teardown() noexcept;

private:
    uint64_t ToExportAddress(uint64_t addr) const noexcept;
    Result OpenTransports();
    Result RegisterHostMemory(transport::TransportMemoryKey &hostKey);
    Result ConnectTransports(const transport::TransportMemoryKey &hostKey);
    Result WaitPendingCopy();
    Result AllocStaging();
    Result StageBatch(void **dsts, const void **srcs, const uint64_t *sizes, uint32_t count, void *stream);
    Result SubmitBatch(uint32_t count, void *stream);
    void FreeStaging() noexcept;

    hybm_lcopy_config_t config_{};
    bool linkBuilt_{false};
    bool exportVaRegistered_{false};
    uint64_t hostBase_{0};
    uint64_t hostSize_{0};
    uint64_t exportBase_{0};
    uint64_t deviceBase_{0};
    transport::TransManagerPtr hostTransport_;
    transport::TransManagerPtr deviceTransport_;
    uint8_t *devStaging_{nullptr};
    std::vector<uint8_t> hostStaging_;
    void *pendingStream_{nullptr};
    bool pending_{false};
    std::mutex mutex_;
};

} // namespace mf
} // namespace ock

#endif // MEMFABRIC_HYBRID_HYBM_LOCAL_COPY_URMA_ENGINE_H
