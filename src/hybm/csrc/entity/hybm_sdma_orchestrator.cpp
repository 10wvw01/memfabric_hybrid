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

/* hybm_sdma_orchestrator.cpp — 310P 设备发起 SDMA 的 AICPU 编排资源管理(实现)
 * 机制档案见 docs/310p/机制档案.md(SQE 配方/CP 流/工作区/通知链)。
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE // dladdr(GNU 扩展, 构建系统可能已定义)
#endif
#include "hybm_sdma_orchestrator.h"

#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>
#include "mf_scope_guard.h"
#include <set>
#include <string>
#include <unistd.h>

#include <sys/file.h>
#include <sys/stat.h>

#include "vendor/vendor_api.h"
#include "mf_env_define.h"

namespace ock {
namespace mf {
namespace {
/* ACL_STREAM_DEVICE_USE_ONLY 的值(acl_rt.h:0x20): SQ 注册进 CP1 trs 表(AICPU 可查可投的前提) */
constexpr uint32_t HYBM_ACL_STREAM_DEVICE_USE_ONLY = 0x20U;
constexpr uint32_t HYBM_SDMA_ORCH_BLOCK_DIM = 1;       /* 单 block(kernel 状态机单线程语义) */
constexpr char HYBM_SDMA_ORCH_FUNC_NAME[] = "HybmSdmaOrchEpoch"; /* epoch 消费 kernel 入口符号 */
/* CP1 搜索路径(实测: 每卡独立设备 OS 文件系统, 须在本卡设备上部署) */
constexpr char HYBM_SDMA_ORCH_DEV_SEARCH_DIR[] = "/usr/lib64/aicpu_kernels/0/aicpu_kernels_device";
/* AICPU任务异常也可能来自system丢失退出状态，须另行确认命令实际结果。 */
constexpr int32_t HYBM_SDMA_ORCH_KFC_RESULT_UNCONFIRMED = 507018;
constexpr uint32_t HYBM_SDMA_ORCH_SUPERVISOR_MAX_ERR = 16; /* 监督线程连续失败上限(放弃后数据面停在背压) */

/* 解析每轮时长(秒): MF_SDMA_ORCH_EPOCH_BUDGET_S 显式指定;
 * 非法/未设 → 默认 15s; 4294967295 → 永不退出的专用值(诊断模式, 会阻塞全设备同步) */
uint32_t ResolveEpochBudgetS()
{
    const std::string &val = env::MF_SDMA_ORCH_EPOCH_BUDGET_S;
    if (val.empty()) {
        return HYBM_SDMA_ORCH_EPOCH_TIME_BUDGET_S;
    }
    errno = 0;
    char *end = nullptr;
    const unsigned long parsed = std::strtoul(val.c_str(), &end, 10);
    if (errno != 0 || end == nullptr || *end != '\0' || parsed > 0xFFFFFFFFUL) {
        BM_LOG_WARN("invalid MF_SDMA_ORCH_EPOCH_BUDGET_S: " << val << ", fallback to default "
                    << HYBM_SDMA_ORCH_EPOCH_TIME_BUDGET_S << "s");
        return HYBM_SDMA_ORCH_EPOCH_TIME_BUDGET_S;
    }
    if (parsed == 0) {
        return HYBM_SDMA_ORCH_EPOCH_TIME_BUDGET_S; /* 0 语义 = 默认(kernel 契约) */
    }
    return static_cast<uint32_t>(parsed);
}
} // namespace

SdmaOrchestrator &SdmaOrchestrator::GetInstance()
{
    static SdmaOrchestrator instance; // C++11 线程安全单例
    return instance;
}

bool SdmaOrchestrator::Disabled() noexcept
{
    const auto &val = env::MF_SDMA_ORCH_DISABLE;
    return val == "1" || val == "on"; // 仅 "1"/"on" 视为禁用, 其余一律启用
}

Result SdmaOrchestrator::Acquire(uint16_t devId, uint16_t producerMask)
{
    std::lock_guard<std::mutex> guard(mutex_);
    if (refCount_ > 0) {
        if (devId != devId_ || producerMask != producerMask_) {
            BM_LOG_ERROR("SDMA configuration mismatch, device: " << devId << " mask: " << producerMask
                         << " active device: " << devId_ << " active mask: " << producerMask_.load());
            return BM_INVALID_PARAM;
        }
        refCount_++;
        return BM_OK;
    }
    auto ret = InitOnce(devId);
    if (ret != BM_OK) {
        Cleanup(); /* 半初始化资源回收, 保证可重试 */
        return ret;
    }
    refCount_ = 1;
    producerMask_ = producerMask;
    ready_ = true;
    BM_LOG_INFO("310P sdma orchestrator ready: devId: " << devId_ << " sqId: " << sqId_
                                                   << " streamId: " << streamId_ << " dieId: " << dieId_
                                                   << " workspace: 0x" << std::hex << workspace_.load());
    return BM_OK;
}

void SdmaOrchestrator::Release()
{
    std::lock_guard<std::mutex> guard(mutex_);
    if (refCount_ == 0) {
        return; // 幂等(UT 覆盖)
    }
    refCount_--;
    if (refCount_ == 0) {
        Cleanup();
        ready_ = false;
        producerMask_ = 0;
    }
}

Result SdmaOrchestrator::InitOnce(uint16_t devId)
{
    devId_ = devId;
    dieId_ = static_cast<uint32_t>(devId) % 2U; /* CP1 内 HAL devId = die 号(A.3) */
    auto ret = InitCpStream(devId);
    if (ret != BM_OK) {
        return ret;
    }
    ret = AllocWorkspace();
    if (ret != BM_OK) {
        return ret;
    }
    ret = LoadOrchestratorKernel();
    if (ret != BM_OK) {
        return ret;
    }
    return BM_OK;
}

Result SdmaOrchestrator::InitCpStream(uint16_t devId)
{
    // 创建 CP 流: DEVICE_USE_ONLY 使其 SQ 注册进 CP1 进程 trs 表(X3/A.3)
    auto ret = VendorApi::Api()->CreateStreamWithConfig(&cpStream_, 0, HYBM_ACL_STREAM_DEVICE_USE_ONLY);
    if (ret != BM_OK) {
        BM_LOG_ERROR("create CP stream failed, ret: " << ret << " devId: " << devId);
        return ret;
    }
    ret = VendorApi::Api()->StreamGetId(cpStream_, &streamId_); // SQE 的 rt_stream_id 字段
    if (ret != BM_OK) {
        BM_LOG_ERROR("get CP streamId failed, ret: " << ret << " devId: " << devId);
        return ret;
    }
    ret = VendorApi::Api()->RtStreamGetSqid(cpStream_, &sqId_); // rt 私有接口, kernel 内活查询用
    if (ret != BM_OK) {
        BM_LOG_ERROR("rtStreamGetSqid failed, ret: " << ret << " devId: " << devId);
        return ret;
    }
    ret = VendorApi::Api()->CreateStream(&launchStream_); // 普通流(可提任务; CP_PROCESS_USE 流拒收本进程下发, 实测 507000)
    if (ret != BM_OK) {
        BM_LOG_ERROR("create launch stream failed, ret: " << ret << " devId: " << devId);
    }
    return ret;
}

Result SdmaOrchestrator::AllocWorkspace()
{
    void *ws = nullptr;
    auto ret = VendorApi::Api()->Malloc(&ws, HYBM_SDMA_ORCH_WS_SIZE, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != BM_OK) {
        BM_LOG_ERROR("alloc workspace failed, ret: " << ret << " devId: " << devId_
                     << " size: " << HYBM_SDMA_ORCH_WS_SIZE);
        return ret;
    }
    ret = VendorApi::Api()->Memset(ws, HYBM_SDMA_ORCH_WS_SIZE, 0, HYBM_SDMA_ORCH_WS_SIZE); // 邮箱槽初值必须为 0
    if (ret != BM_OK) {
        BM_LOG_ERROR("memset workspace failed, ret: " << ret << " devId: " << devId_);
        (void)VendorApi::Api()->Free(ws);
        return ret;
    }
    workspace_ = reinterpret_cast<uint64_t>(ws);
    return BM_OK;
}

Result SdmaOrchestrator::ValidateProducerMask(uint32_t producerMask) const
{
    if (!SmemShmSdmaProducerMaskValid(producerMask)) {
        BM_LOG_ERROR("invalid SDMA producerMask: " << producerMask << " devId: " << devId_);
        return BM_INVALID_PARAM;
    }
    if ((producerMask & ~SMEM_SHM_SDMA_DEFAULT_PRODUCER_MASK) == 0) {
        return BM_OK;
    }
    constexpr int32_t kAiCoreCountAttr = 101; // aclrtDevAttr::ACL_DEV_ATTR_AICORE_CORE_NUM
    constexpr int32_t kVectorCoreCountAttr = 201; // aclrtDevAttr::ACL_DEV_ATTR_VECTOR_CORE_NUM
    int64_t aiCores = 0;
    int64_t vectorCores = 0;
    const auto aiRet = VendorApi::Api()->GetDeviceAttribute(devId_, kAiCoreCountAttr, &aiCores);
    const auto vectorRet = VendorApi::Api()->GetDeviceAttribute(devId_, kVectorCoreCountAttr, &vectorCores);
    if (aiRet != BM_OK || vectorRet != BM_OK || aiCores != 8 || vectorCores < 1 || vectorCores > 7) {
        BM_LOG_ERROR("SDMA Vector configuration unsupported, devId: " << devId_ << " aiCores: " << aiCores
                     << " vectorCores: " << vectorCores << " aiRet: " << aiRet << " vectorRet: " << vectorRet);
        return BM_INVALID_PARAM;
    }
    const uint32_t availableMask = (1U << (8 + static_cast<uint32_t>(vectorCores))) - 1;
    if ((producerMask & ~availableMask) != 0) {
        BM_LOG_ERROR("SDMA producerMask exceeds available cores, mask: " << producerMask
                     << " availableMask: " << availableMask << " devId: " << devId_);
        return BM_INVALID_PARAM;
    }
    return BM_OK;
}

Result SdmaOrchestrator::ConfigureOrch(uint64_t ownSegGva, uint64_t physSize, uint64_t symSize, uint32_t ownRank,
                                       uint64_t poolBaseGva, uint32_t rankCount, uint32_t producerMask)
{
    std::lock_guard<std::mutex> guard(mutex_);
    if (configured_) { /* 约束: 双环一次绑定, 每进程单 SDMA 池 */
        BM_LOG_ERROR("sdma orch already configured, second pool unsupported, devId: " << devId_);
        return BM_INVALID_PARAM;
    }
    if (symSize == 0 || (symSize & (symSize - 1)) != 0) { // 2 的幂(对端段基址掩码算术依赖)
        BM_LOG_ERROR("symSize not power of two, symSize: " << symSize);
        return BM_INVALID_PARAM;
    }
    if (rankCount == 0 || rankCount > SMEM_SHM_SDMA_MAX_RANKS || ownRank >= rankCount) {
        BM_LOG_ERROR("invalid orch ranks, rank: " << ownRank << " rankCount: " << rankCount);
        return BM_INVALID_PARAM;
    }

    if (poolBaseGva == 0 || ownSegGva < poolBaseGva) { // 池窗口基址(对端 rank 路由原点)
        BM_LOG_ERROR("orch pool base invalid, poolBaseGva: 0x" << std::hex << poolBaseGva << std::dec
                                                               << " ownSegGva: 0x" << std::hex << ownSegGva);
        return BM_INVALID_PARAM;
    }
    producerMask = producerMask == 0 ? SMEM_SHM_SDMA_DEFAULT_PRODUCER_MASK : producerMask;
    const auto maskRet = ValidateProducerMask(producerMask);
    if (maskRet != BM_OK) {
        return maskRet;
    }
    BM_VALIDATE_RETURN(physSize > SMEM_SHM_SDMA_RESERVED && physSize <= symSize,
                       "invalid SDMA segment size: " << physSize << " symmetric size: " << symSize, BM_INVALID_PARAM);
    const uint64_t resBase = ownSegGva + physSize - SMEM_SHM_SDMA_RESERVED;
    // 保留区整体清零(双环/游标/戳/停止标志从零起步)
    auto ret = VendorApi::Api()->Memset(reinterpret_cast<void *>(resBase), SMEM_SHM_SDMA_RESERVED, 0,
                                     SMEM_SHM_SDMA_RESERVED);
    if (ret != BM_OK) {
        BM_LOG_ERROR("memset orch reserved failed, ret: " << ret << " resBase: 0x" << std::hex << resBase
                                                          << " size: " << SMEM_SHM_SDMA_RESERVED);
        return ret;
    }
    const uint64_t deviceMask = producerMask;
    ret = VendorApi::Api()->Memcpy(reinterpret_cast<void *>(resBase + SMEM_SHM_SDMA_RS_PRODUCER_MASK),
                                sizeof(deviceMask), &deviceMask, sizeof(deviceMask), ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != BM_OK) {
        BM_LOG_ERROR("write SDMA producerMask failed, ret: " << ret << " mask: " << producerMask
                     << " devId: " << devId_);
        return ret;
    }
    epochParam_ = HybmSdmaOrchParam{};
    epochParam_.devId = dieId_; /* CP1 内 HAL/SMMU 均用 die 号(A.3); dev0/dev1 下与 host 设备号同值 */
    epochParam_.sqId = sqId_;
    epochParam_.streamId = streamId_;
    const uint32_t budgetS = ResolveEpochBudgetS(); /* 每轮时长(默认 15s)或永不退出的专用值(诊断) */
    epochParam_.epochBudgetS = budgetS;
    epochParam_.resBase = resBase; /* 本端保留区基址(v29: 三请求环/完成戳/暂存均由此定位) */
    const uint64_t wsBase = workspace_.load();
    /* 停止标志/overflow/结果区放工作区而非段内: 销毁序安全(段先销毁也不影响停止语义) */
    epochParam_.stopAddr = wsBase + HYBM_SDMA_ORCH_WS_STOP_OFF;
    void *overflow = nullptr;
    if (VendorApi::Api()->GetFloatOverflowAddr(&overflow) != BM_OK || overflow == nullptr) {
        overflow = reinterpret_cast<void *>(wsBase + HYBM_SDMA_ORCH_WS_OVF_OFF);
    }
    epochParam_.overflowAddr = reinterpret_cast<uint64_t>(overflow);
    epochParam_.resultAddr = wsBase + HYBM_SDMA_ORCH_WS_RESULT_OFF;
    epochParam_.symSize = symSize;
    epochParam_.physSize = physSize;
    epochParam_.rank = ownRank;             /* v29: 请求环/到达环路由(本端视角) */
    epochParam_.rankCount = rankCount;
    epochParam_.producerMask = producerMask;
    epochParam_.poolBaseGva = poolBaseGva; /* v29: dstSeg → 目的 rank 的换算原点(路由复核) */
    /* 首轮内联下发: 失败立即报错(池创建失败, 调用方可重试)——监督线程只负责后续重拉,
     * 不得吞掉首轮失败造成池看似就绪实则无消费者的静默半死 */
    ret = VendorApi::Api()->CreateStream(&epochStream_);
    if (ret != BM_OK) {
        BM_LOG_ERROR("create epoch stream failed, ret: " << ret << " devId: " << devId_);
        return ret;
    }
    ret = LaunchEpoch(epochStream_);
    if (ret != BM_OK) {
        BM_LOG_ERROR("first epoch launch failed, ret: " << ret << " sqId: " << sqId_ << " devId: " << devId_);
        DestroyEpochResources();
        return ret;
    }
    epochLaunched_ = true;
    // 首轮 kernel 写入协议标识和 RUNNING 状态后才允许建池成功。
    // 最多轮询 200 次、每次间隔 10 ms，及时拒绝旧 kernel、异常退出或未启动的情况。
    HybmSdmaOrchResult capability{};
    for (uint32_t attempt = 0; attempt < 200; ++attempt) {
        ret = VendorApi::Api()->Memcpy(&capability, sizeof(capability),
            reinterpret_cast<void *>(epochParam_.resultAddr), sizeof(capability), ACL_MEMCPY_DEVICE_TO_HOST);
        if (ret != BM_OK || capability.magic != 0) { break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (ret != BM_OK || capability.magic != HYBM_SDMA_ORCH_RESULT_MAGIC ||
        capability.exitReason != HYBM_SDMA_ORCH_EXIT_RUNNING) {
        BM_LOG_ERROR("SDMA kernel protocol handshake failed, magic: " << capability.magic
            << " expected: " << HYBM_SDMA_ORCH_RESULT_MAGIC << " ret: " << ret << " devId: " << devId_);
        StopEpoch();
        return BM_ERROR;
    }
    running_ = true;
    configured_ = true; // 首轮已在设备运行
    epochLaunched_ = true;
    if (budgetS != HYBM_SDMA_ORCH_EPOCH_BUDGET_RESIDENT) {
        try {
            stopFlag_ = false;
            supervisor_ = std::thread(&SdmaOrchestrator::SupervisorLoop, this);
        } catch (const std::system_error &e) { // 资源不足: 停掉首轮保持状态一致(未置 configured_ 语义可重试)
            BM_LOG_ERROR("start supervisor thread failed, errno: " << e.code().value() << " devId: " << devId_);
            StopEpoch();
            configured_ = false;
            epochLaunched_ = false;
            return BM_ERROR;
        }
    }
    BM_LOG_INFO("sdma orch configured, devId: " << devId_ << " epochBudgetS: "
              << (budgetS == HYBM_SDMA_ORCH_EPOCH_BUDGET_RESIDENT ? std::string("resident")
                                                                   : std::to_string(budgetS))
              << " resBase: 0x" << std::hex << epochParam_.resBase << " rank: " << std::dec
              << epochParam_.rank << " poolBaseGva: 0x" << std::hex << epochParam_.poolBaseGva
              << " peerRings: " << SMEM_SHM_SDMA_MAX_PEERS
              << " arrivalDepth: " << SMEM_SHM_SDMA_RS_PEER_SLOTS);
    return BM_OK;
}

Result SdmaOrchestrator::LaunchEpoch(void *stream)
{
    if (funcHandle_ == nullptr || stream == nullptr) { // 直接检查将使用的句柄与流
        BM_LOG_ERROR("sdma orch launch precond failed, funcHandle null: " << (funcHandle_ == nullptr)
                                                                        << " stream null: " << (stream == nullptr));
        return BM_NOT_INITIALIZED;
    }
    aclrtArgsHandle argsHandle = nullptr;
    auto ret = VendorApi::Api()->KernelArgsInit(funcHandle_, &argsHandle);
    if (ret != BM_OK) {
        BM_LOG_ERROR("KernelArgsInit failed, ret: " << ret << " sqId: " << sqId_);
        return ret;
    }
    HybmSdmaOrchParam p = epochParam_; /* Append 接口非 const, 本地拷贝 */
    aclrtParamHandle paramHandle = nullptr;
    ret = VendorApi::Api()->KernelArgsAppend(argsHandle, &p, sizeof(p), &paramHandle);
    if (ret == BM_OK) {
        ret = VendorApi::Api()->KernelArgsFinalize(argsHandle); // 封包(此后不可再 Append)
    }
    if (ret != BM_OK) {
        BM_LOG_ERROR("KernelArgs Append/Finalize failed, ret: " << ret << " sqId: " << sqId_);
        return ret;
    }
    aclrtLaunchKernelAttr attr{};
    attr.id = aclrtLaunchKernelAttrId::ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
    /* 0=永不超时: 每轮时长由 kernel 读报时计数自限, 不经 attr; 任何有限 attr 值到达即把
     * 任务标记为 507017 超时(host 侧语义)导致监督线程的 sync 提前返回; attr 不可省略
     * (numAttrs=0 被 runtime 拒绝 107000, 缺省值为默认超时 ≈6.4s 同样误杀) */
    attr.value.timeout = HYBM_SDMA_ORCH_LAUNCH_TIMEOUT_NEVER_S;
    aclrtLaunchKernelCfg cfg{};
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    // 单轮下发(异步提交, kernel 跑满预算/停止标志/错误退出; 由监督线程 sync)
    ret = VendorApi::Api()->LaunchKernelWithConfig(funcHandle_, HYBM_SDMA_ORCH_BLOCK_DIM, stream, &cfg,
                                                argsHandle, nullptr);
    if (ret != BM_OK) {
        BM_LOG_ERROR("LaunchKernelWithConfig(epoch) failed, ret: " << ret << " sqId: " << sqId_);
    }
    return ret;
}

void SdmaOrchestrator::SupervisorLoop()
{
    ThreadDeviceRefsResetGuard deviceRefsGuard;
    /* ACL 上下文为线程局部: 子线程须先绑定设备(否则 launch 报 107002 上下文无效) */
    const auto setRet = VendorApi::Api()->SetDevice(devId_);
    if (setRet != BM_OK) {
        BM_LOG_ERROR("supervisor set device failed, devId: " << devId_ << " ret: " << setRet);
        running_ = false;
        return; // 放弃重拉(数据面将停在背压/超时, 日志可见)
    }
    const uint64_t hbAddr = workspace_.load() + HYBM_SDMA_ORCH_WS_HEARTBEAT_OFF;
    const uint64_t wsBase = workspace_.load();
    uint32_t errors = 0; // 连续失败计数(成功即清零)
    uint64_t heartbeat = 0;
    auto tEpoch = std::chrono::steady_clock::now(); /* 首轮起点(耗时观测) */
    while (!stopFlag_.load()) {
        /* 心跳: 每 100ms 以同步 H2D 写递增计数(同步调用返回即完成——
         * 不给任何全设备同步留 pending 任务, 这是心跳方案的关键约束) */
        std::this_thread::sleep_for(std::chrono::milliseconds(1000 / HYBM_SDMA_ORCH_HEARTBEAT_HZ));
        if (stopFlag_.load()) {
            break;
        }
        heartbeat++;
        if (VendorApi::Api()->Memcpy(reinterpret_cast<void *>(hbAddr), sizeof(uint64_t), &heartbeat,
                                  sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE) != BM_OK) {
            BM_LOG_ERROR("write heartbeat failed, hbAddr: 0x" << std::hex << hbAddr << " devId: " << devId_);
        }
        /* 轮询结果区: exitReason 离开 RUNNING 即当前轮已退出(v11 起 kernel 入口
         * 写 RUNNING+刷出, 终值=退出路径; 同步 D2H 读, 不留 pending 任务) */
        HybmSdmaOrchResult r = {};
        if (VendorApi::Api()->Memcpy(&r, sizeof(r), reinterpret_cast<void *>(wsBase), sizeof(r),
                                  ACL_MEMCPY_DEVICE_TO_HOST) != BM_OK) {
            BM_LOG_ERROR("poll result failed, devId: " << devId_);
            if (++errors > HYBM_SDMA_ORCH_SUPERVISOR_MAX_ERR) {
                BM_LOG_ERROR("poll failed " << HYBM_SDMA_ORCH_SUPERVISOR_MAX_ERR
                             << " times consecutively, supervisor exit, sqId: " << sqId_);
                running_ = false;
                return;
            }
            continue;
        }
        if (r.exitReason == HYBM_SDMA_ORCH_EXIT_RUNNING) {
            continue; // 当前轮仍在跑
        }
        /* 当前轮已退出: 耗时观测(≈预算=心跳生效; 持续远超说明异常, 影响同步等待上界) */
        const auto epochMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - tEpoch).count();
        if (r.exitReason == HYBM_SDMA_ORCH_EXIT_ERROR) {
            BM_LOG_ERROR("epoch exited with error, mainRet: " << r.mainRet << " consumed: " << r.consumed
                         << " durationMs: " << epochMs << " sqId: " << sqId_);
            if (++errors > HYBM_SDMA_ORCH_SUPERVISOR_MAX_ERR) {
                BM_LOG_ERROR("epoch errored " << HYBM_SDMA_ORCH_SUPERVISOR_MAX_ERR
                             << " times consecutively, supervisor exit, sqId: " << sqId_);
                running_ = false;
                return; // epochStream_ 留存, StopEpoch 兜底销毁
            }
        } else if (epochMs > static_cast<int64_t>(epochParam_.epochBudgetS) * 1500) {
            BM_LOG_WARN("epoch overran budget, durationMs: " << epochMs << " budgetS: "
                        << epochParam_.epochBudgetS << " exitReason: " << r.exitReason
                        << " sqId: " << sqId_);
            errors = 0;
        } else {
            errors = 0;
        }
        if (stopFlag_.load()) { // 重拉前复查(与 StopEpoch 写停止标志的竞态收口)
            break;
        }
        /* 心跳清零 + 重拉(环+游标语义, 间隙零丢失) */
        heartbeat = 0;
        const uint64_t zero = 0;
        (void)VendorApi::Api()->Memcpy(reinterpret_cast<void *>(hbAddr), sizeof(uint64_t), &zero,
                                    sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE);
        if (LaunchEpoch(epochStream_) != BM_OK) {
            BM_LOG_ERROR("epoch relaunch failed, sqId: " << sqId_);
            if (++errors > HYBM_SDMA_ORCH_SUPERVISOR_MAX_ERR) {
                BM_LOG_ERROR("epoch relaunch failed " << HYBM_SDMA_ORCH_SUPERVISOR_MAX_ERR
                             << " times consecutively, supervisor exit, sqId: " << sqId_);
                running_ = false;
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            continue;
        }
        tEpoch = std::chrono::steady_clock::now(); // 新一轮起点
        errors = 0;
    }
}

void SdmaOrchestrator::DestroyEpochResources()
{
    if (epochStream_ == nullptr) {
        return; // 幂等
    }
    /* 同步确认 kernel 退出后销毁(停止标志已生效时 ≤1ms; 监督线程异常退出场景的兜底) */
    (void)VendorApi::Api()->SynchronizeStream(epochStream_);
    (void)VendorApi::Api()->DestroyStream(epochStream_);
    epochStream_ = nullptr;
}

void SdmaOrchestrator::StopEpoch()
{
    if (!epochLaunched_ || epochParam_.stopAddr == 0) {
        return; // 未运行或已停止(幂等)
    }
    running_ = false;
    epochLaunched_ = false;
    // 先置线程退出标志再写停止标志: 竞态窗口内多拉的一轮读到停止标志即自退(≤1ms)
    stopFlag_ = true;
    // 写非零停止标志: kernel ≤100µs 轮询间隔内自退(memset 字节语义, 非零即停)
    auto ret = VendorApi::Api()->Memset(reinterpret_cast<void *>(epochParam_.stopAddr), 8, 1, 8);
    if (ret != BM_OK) {
        BM_LOG_ERROR("write stop flag failed, ret: " << ret << " sqId: " << sqId_ << " devId: " << devId_);
    }
    if (supervisor_.joinable()) { // 分轮模式: 停监督线程(其发现当前轮退出后见标志退出)
        supervisor_.join();
    }
    /* 主上下文读结果区诊断(工作区为主上下文分配, D2H 无跨上下文问题) */
    HybmSdmaOrchResult r = {};
    (void)VendorApi::Api()->Memcpy(&r, sizeof(r), reinterpret_cast<void *>(workspace_.load()), sizeof(r),
                                 ACL_MEMCPY_DEVICE_TO_HOST);
    /* epoch 流/上下文 teardown(切上下文同步销毁后还原) */
    DestroyEpochResources();
    if (ret != BM_OK || r.exitReason == HYBM_SDMA_ORCH_EXIT_ERROR) {
        /* 停止窗口内段可能先于编排器销毁, kernel 读段报错属预期; 其余为设备侧异常 */
        BM_LOG_ERROR("epoch stop abnormal, ret: " << ret << " mainRet: " << r.mainRet
                     << " exitReason: " << r.exitReason << " consumed: " << r.consumed
                     << " sqId: " << sqId_ << " devId: " << devId_);
        return;
    }
    BM_LOG_INFO("epoch stopped, exitReason: " << r.exitReason << " consumed: " << r.consumed
              << " sqId: " << sqId_);
}

void SdmaOrchestrator::Cleanup()
{
    StopEpoch(); // 先停监督线程与当前轮(占用 epochStream_, 必须先于流销毁)
    DestroyEpochResources(); // 兜底(StopEpoch 早退路径下防泄漏, 幂等)
    configured_ = false; // 复位(允许后续重配置)
    if (deviceSoOwned_ && launchStream_ != nullptr) {
        const std::string dst = std::string(HYBM_SDMA_ORCH_DEV_SEARCH_DIR) + "/" + deviceSoName_;
        // 首次校验提交失败时，SO 可能尚未真正加载；删除前先执行入口，保留可用的校验代码。
        auto ret = CheckDeploymentResult(nullptr, 0, true);
        if (ret == BM_OK) {
            ret = KfcExec("rm -f " + dst);
        }
        if (ret == BM_OK || ret == HYBM_SDMA_ORCH_KFC_RESULT_UNCONFIRMED) {
            ret = CheckDeploymentResult(nullptr, 0);
        }
        if (ret == BM_OK) {
            BM_LOG_INFO("automatic deploy file removed, devId: " << devId_ << " dst: " << dst);
        } else {
            BM_LOG_ERROR("remove deployed kernel failed, devId: " << devId_ << " dst: " << dst << " ret: " << ret);
        }
    }
    deviceSoOwned_ = false;
    deployNonce_ = 0;
    deviceSoName_.clear();
    hostPid_ = 0;
    if (cpStream_ != nullptr) {
        (void)VendorApi::Api()->DestroyStream(cpStream_); // SQ 随流注销
        cpStream_ = nullptr;
    }
    if (launchStream_ != nullptr) {
        (void)VendorApi::Api()->DestroyStream(launchStream_);
        launchStream_ = nullptr;
    }
    if (workspace_ != 0) {
        (void)VendorApi::Api()->Free(reinterpret_cast<void *>(workspace_.load()));
        workspace_ = 0;
    }
    /* binHandle_ 无对应卸载接口(VendorApi 未封装), 随进程生命周期释放 */
    binHandle_ = nullptr;
    funcHandle_ = nullptr;
    custBinHandle_ = nullptr;
    refCount_ = 0;
    sqId_ = 0;
    streamId_ = 0;
    dieId_ = 0;
}
} // namespace mf
} // namespace ock
