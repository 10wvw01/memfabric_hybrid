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

/*
 * This file derives from the xcclpp project (aicpu-aicore-310p3), which is
 * licensed under the MIT License:
 *
 * Copyright (c) xcclpp authors. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

/* hybm_sdma_orch_kernel.cc — epoch 消费 kernel(310P 设备发起 SDMA)
 *
 * 执行模型(v11 起 launch json 为 KFCKernel/type 5, 按时长分轮 + 主机报时):
 * 设备侧系统监控对 type 5 任务不计时(28s 强制结束约束解除); 但该执行环境下
 * cntvct_el0/cntfrq_el0 均不可用(v7 时代 type 2 正常, type 5 两 die 全失效,
 * 2026-10-12 实测), 每轮时长改由主机报时驱动: 监督线程每 100ms 往工作区
 * HEARTBEAT_OFF 写递增计数, kernel 主循环读之, 到 budgetS×10 跳即自退;
 * 主机报时停止更新时，由设备单调时钟限制每轮时长。Host发现退出后重新拉起新一轮。
 * 为什么不一次下发跑到停止: host 侧全设备同步(AclrtSynchronizeDevice, torch_npu 分配
 * 显存时内部触发)等所有流的全部任务且无豁免——永不退出的 kernel 必阻塞它(serve 实测死因 507017)。
 *
 * 轮转消费本端按对端和 block 划分的请求队列。
 * 每条请求按顺序构造数据传输和本端完成描述符；只写本端完成状态。
 * 暂存槽首 uint64_t 保存序号+1，前一次使用完成后才允许覆盖。
 *
 * SQE 64B 配方为 STARS V2 布局(hcomm AddOneMemcpySqeV2 逐字段比对+真机校验);
 * 配方与固件强耦合，改动须实机验证。设备加载名称由运行时自动生成。
 */

#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cerrno>
#include <sys/stat.h>
#include <unistd.h>
#include <time.h>
#include <sys/syscall.h>

#include "hybm_sdma_contract.h"

// 设备侧 HAL 弱符号 — CP1 dlopen 环境按名解析, 解析不到判 nullptr 报错
extern "C" {
__attribute__((weak)) int32_t halSqCqConfig(uint32_t devId, void *info);
__attribute__((weak)) int32_t halSqCqQuery(uint32_t devId, void *info);
__attribute__((weak)) int32_t drvMemSmmuQuery(uint32_t devId, uint32_t *ssid);
} // extern "C"

namespace {
// 常量(HAL 镜像词保持驱动侧命名)
constexpr uint32_t DRV_NORMAL_TYPE_HAL = 0;     // HAL 正常类型(查询/配置均填 0)
constexpr uint32_t DRV_SQCQ_PROP_SQ_STATUS = 0; // 属性编号: SQ 状态
constexpr uint32_t DRV_SQCQ_PROP_SQ_HEAD = 1;   // 属性编号: SQ head(TSFW 消费位置)
constexpr uint32_t DRV_SQCQ_PROP_SQ_TAIL = 2;   // 属性编号: SQ tail(提交位置)
constexpr uint32_t DRV_SQCQ_PROP_SQ_BASE = 6;   // 属性编号: SQ 环基址
constexpr uint32_t DRV_SQCQ_PROP_SQ_DEPTH = 7;  // 属性编号: SQ 环深度
constexpr uint32_t kInfoValueLen = 8;           // HAL 请求 value 数组长度(配置/查询同)
constexpr size_t kSqeSize = 64;                 // SQE 尺寸(64B = 8×u64)
constexpr uint64_t kNanosecondsPerSecond = 1000000000ULL;
// 原先 SQ 和暂存槽的累计休眠预算均约为 1 秒。保留这一容错时间，避免短暂拥塞导致通信提前退出。
constexpr uint64_t kSdmaWaitTimeoutSeconds = 1;
constexpr uint32_t kSdmaClockInterval = 64;

constexpr int32_t K_SDMA_SQ_SPACE_ERROR = 1360;
constexpr int32_t K_SDMA_SQE_RESERVE_ERROR = 1363;
constexpr int32_t K_SDMA_STAGE_WAIT_ERROR = 1366;
constexpr int32_t kSdmaDoorbellError = 1390; // 提交 SQ tail 失败，写入结果区供主机诊断

// HAL 请求结构(HAL 侧按定长 value 数组解释; 前五域为定位五元组)
struct HalConfigInfo { // SQ/CQ 配置请求(doorbell 用)
    uint32_t type, tsId, sqId, cqId, prop;
    uint32_t value[kInfoValueLen]; // 属性参数(如 newTail)
};
struct HalQueryInfo { // SQ/CQ 查询请求
    uint32_t type, tsId, sqId, cqId, prop;
    uint32_t value[kInfoValueLen]; // 查询结果(如 head/base)
};

// cache 维护原语(AICPU 与 SDMA 同 domain)
inline void cacheFlushLine(uintptr_t addr) // cvac: 脏数据写回一致性点
{
    __asm__ __volatile__("dc cvac, %0" ::"r"(addr) : "memory");
}
inline void cacheInvalidateLine(uintptr_t addr) // civac: 读侧失效取最新值
{
    __asm__ __volatile__("dc civac, %0" ::"r"(addr) : "memory");
}
inline void memBarrier() // 等待前序写入和缓存维护完成后继续执行
{
    __asm__ __volatile__("dsb ish" ::: "memory");
}

// ssid 实时查询(SQE src/dst_substreamid 必填, 失败显式记 0xFFFF 不回退 0)
uint16_t querySsid(uint32_t devId)
{
    uint32_t ssidRaw = 0;
    if (drvMemSmmuQuery == nullptr || drvMemSmmuQuery(devId, &ssidRaw) != 0) {
        ssidRaw = 0xFFFFu; // 显式失败值(勿回退 0)
    }
    return static_cast<uint16_t>(ssidRaw);
}

// doorbell: 经 HAL 写 SQ tail(TSFW 即刻可见新 SQE)
int32_t doorbellViaHal(uint32_t devId, uint32_t sqId, uint32_t newTail)
{
    if (halSqCqConfig == nullptr) { // 弱符号未解析(CP1 外环境)
        return 260;                 // 错误码: 符号缺失
    }
    HalConfigInfo cfg = {};
    cfg.type = DRV_NORMAL_TYPE_HAL;
    cfg.tsId = 0;
    cfg.sqId = sqId;
    cfg.cqId = 0;
    cfg.prop = DRV_SQCQ_PROP_SQ_TAIL;
    cfg.value[0] = newTail;
    return halSqCqConfig(devId, &cfg);
}

// SQE 构造(64B, STARS V2 SDMA 布局; 数据与戳 SQE 同构, 仅地址/长度不同)。
// 逐字段依据 hcomm AddOneMemcpySqeV2 源码与真机成功样本比对; 构造前必须整体清零。
// 310P SDMA V2 操作码由 hybm_sdma_contract.h 定义。
void buildStarsSdmaSqe(uint8_t sqe[kSqeSize], uint16_t streamId, uint16_t taskId, uint64_t src, uint64_t dst,
                       uint32_t len, uint32_t devId, uint64_t overflowAddr, uint16_t ssid,
                       uint8_t sqeOpcode = 0x00)
{
    memset(sqe, 0, kSqeSize);          // 全零打底(残留数据勿入环)
    sqe[0] = 0x09;                     // type: MEMCPY_ASYNC_SQE_V2(固件认的魔数)
    memcpy(&sqe[4], &streamId, 2);     // off4:  rt_stream_id
    memcpy(&sqe[6], &taskId, 2);       // off6:  task_id
    sqe[8] = 0x00;                     // off8-11: 全 0(固件严格校验该域)
    sqe[14] = 0xff;                    // off12-15: kernel_credit=0xff, 其余保留
    sqe[16] = sqeOpcode;               // off16: opcode(0x00=NOT_ATOMIC 搬运; reduce 由参数注入)
    sqe[17] = 0xde;
    sqe[18] = 0x0e;
    sqe[19] = 0x00;
    uint16_t smmuStreamId = (devId == 0) ? 0x7F45 : 0xBF45; // 按 die 区分(hcomm 分支)
    memcpy(&sqe[20], &smmuStreamId, 2); // off20: src_streamid
    memcpy(&sqe[22], &ssid, 2);         // off22: src_substreamid(实时查询)
    memcpy(&sqe[24], &smmuStreamId, 2); // off24: dst_streamid
    memcpy(&sqe[26], &ssid, 2);         // off26: dst_substreamid(与 src 对称)
    memcpy(&sqe[28], &len, 4);          // off28: length(字节)
    uint32_t lo = static_cast<uint32_t>(src & 0xFFFFFFFFu);
    uint32_t hi = static_cast<uint32_t>(src >> 32);
    memcpy(&sqe[32], &lo, 4);           // off32: src.lo
    memcpy(&sqe[36], &hi, 4);           // off36: src.hi
    lo = static_cast<uint32_t>(dst & 0xFFFFFFFFu);
    hi = static_cast<uint32_t>(dst >> 32);
    memcpy(&sqe[40], &lo, 4);           // off40: dst.lo
    memcpy(&sqe[44], &hi, 4);           // off44: dst.hi
    // 310P V2 的溢出地址紧跟目标地址，最后 8 字节保持为零。
    lo = static_cast<uint32_t>(overflowAddr & 0xFFFFFFFFu);
    hi = static_cast<uint32_t>(overflowAddr >> 32);
    memcpy(&sqe[48], &lo, 4);
    memcpy(&sqe[52], &hi, 4);
}

// 提交上下文: 通道元数据 + 设备号
struct SqContext {
    volatile ock::mf::HybmSdmaOrchResult *result; // 结果区(诊断)
    uint64_t sqBase;  // SQ 环基址
    uint32_t sqDepth; // SQ 环深度
    uint32_t sqHead;  // SQ head(满环时活查询刷新)
    uint32_t sqTail;  // SQ shadow tail
    uint32_t streamId; // SQE 的 rt_stream_id
    uint32_t devId;   // doorbell HAL 路径用
    uint32_t sqId;    // 目标 SQ
    uint16_t nextTaskId{0}; // 同一硬件流的所有请求队列共用，按实际入队顺序编号
    bool pendingDoorbell{false}; // SQ 中存在尚未通过 HAL 提交的描述符，提交成功后清零
    bool notifyRequest{false};   // 最近消费的请求为纯信号通知，处理后及时提交
};

int32_t cp1QueryProp(uint32_t devId, uint32_t sqId, uint32_t prop, uint32_t *v0, uint32_t *v1);

int32_t flushBatchDoorbell(const ock::mf::HybmSdmaOrchParam *p, SqContext *ctx);

int32_t readMonotonicNs(uint64_t &now);

// 首次确认资源不足时开始计时，持续等待时每 64 次轮询才读一次系统时钟。
struct SdmaWaitBudget {
    uint64_t startNs = 0;
    uint64_t polls = 0;

    bool CanRetry(uint32_t sqId, const char *resource)
    {
        if (polls++ % kSdmaClockInterval != 0) {
            return true;
        }
        uint64_t now = 0;
        if (readMonotonicNs(now) != 0) {
            fprintf(stderr, "ERROR: SDMA clock read failed: sqId=%u resource=%s\n", sqId, resource);
            return false;
        }
        if (polls == 1) {
            startNs = now;
        }
        if (now - startNs >= kSdmaWaitTimeoutSeconds * kNanosecondsPerSecond) {
            fprintf(stderr, "ERROR: SDMA wait timeout: sqId=%u resource=%s\n", sqId, resource);
            return false;
        }
        return true;
    }
};

// 两种暂时不可用的状态只在调度器内部传递，不能作为 kernel 错误码上报。
enum SdmaRetryStatus : int32_t {
    SQ_BUSY = -1,
    STAGE_BUSY = -2,
};

// SQE硬件提交队列保留一个空槽，用于区分空队列和满队列。
// 等待硬件消费前先提交已有任务，避免当前批次尚未提交而无法前进。
int32_t reserveSqeSpace(const ock::mf::HybmSdmaOrchParam *p, SqContext *c, uint32_t count)
{
    if (count >= c->sqDepth) {
        return K_SDMA_SQE_RESERVE_ERROR;
    }
    auto available = [c]() {
        const uint32_t used = (c->sqTail >= c->sqHead) ? c->sqTail - c->sqHead : c->sqDepth - c->sqHead + c->sqTail;
        return c->sqDepth - used - 1;
    };
    if (available() >= count) {
        return 0;
    }
    if (c->sqTail == 0 || flushBatchDoorbell(p, c) != 0) {
        return K_SDMA_SQE_RESERVE_ERROR;
    }
    // 每次调度只刷新一次。空间仍不足时让主循环检查停止标志和运行期限。
    const int32_t ret = cp1QueryProp(p->devId, c->sqId, DRV_SQCQ_PROP_SQ_HEAD, &c->sqHead, nullptr);
    if (ret != 0) {
        (void)fprintf(stderr, "ERROR: SDMA SQ head query failed: devId=%u sqId=%u ret=%d\n",
                      p->devId, c->sqId, ret);
        return K_SDMA_SQE_RESERVE_ERROR;
    }
    return available() >= count ? 0 : SQ_BUSY;
}

int32_t submitSqe(const ock::mf::HybmSdmaOrchParam *p, SqContext *c, const uint8_t sqe[kSqeSize])
{
    const int32_t ret = reserveSqeSpace(p, c, 1);
    if (ret != 0) {
        return ret;
    }
    volatile uint8_t *slot = reinterpret_cast<volatile uint8_t *>(c->sqBase) +
                             static_cast<uint64_t>(c->sqTail) * kSqeSize;
    const volatile uint64_t *src = reinterpret_cast<const volatile uint64_t *>(sqe);
    volatile uint64_t *dst = reinterpret_cast<volatile uint64_t *>(slot);
    for (uint32_t i = 0; i < kSqeSize / 8; i++) {
        dst[i] = src[i];
    }
    uintptr_t flushEnd = reinterpret_cast<uintptr_t>(slot) + kSqeSize;
    uintptr_t flushAddr = reinterpret_cast<uintptr_t>(slot) & ~static_cast<uintptr_t>(63);
    for (; flushAddr < flushEnd; flushAddr += 64) {
        cacheFlushLine(flushAddr); // cvac 刷出(SDMA 经一致性域读取)
    }
    // 每条 SQE 先发出缓存写回，敲铃前由 flushBatchDoorbell 统一等待写回完成。
    c->sqTail = (c->sqTail + 1) % c->sqDepth;
    ++c->nextTaskId;
    c->pendingDoorbell = true;
    return 0;
}

// HAL 单属性查询(弱符号缺失返回 9xx 段错误码; v0/v1 可空出参)
int32_t cp1QueryProp(uint32_t devId, uint32_t sqId, uint32_t prop, uint32_t *v0, uint32_t *v1)
{
    if (halSqCqQuery == nullptr) { // 弱符号缺失
        return 900 + prop;         // 错误码: 9xx 段(带属性号)
    }
    HalQueryInfo q = {};
    q.type = DRV_NORMAL_TYPE_HAL;
    q.tsId = 0;
    q.sqId = sqId;
    q.cqId = 0;
    q.prop = prop;
    int32_t r = halSqCqQuery(devId, &q);
    if (r == 0) {
        if (v0 != nullptr) {
            *v0 = q.value[0];
        }
        if (v1 != nullptr) {
            *v1 = q.value[1];
        }
    }
    return r;
}

// 活查询 + 提交上下文装配(失败码写入返回值, 语义见各 1xxx 分支)
int32_t cp1LiveQuery(const ock::mf::HybmSdmaOrchParam *p, SqContext *ctx)
{
    uint32_t lo = 0, hi = 0, status = 0, head = 0, tail = 0;
    int32_t rStatus = cp1QueryProp(p->devId, p->sqId, DRV_SQCQ_PROP_SQ_STATUS, &status, nullptr);
    int32_t rBase = cp1QueryProp(p->devId, p->sqId, DRV_SQCQ_PROP_SQ_BASE, &lo, &hi);
    int32_t rDepth = cp1QueryProp(p->devId, p->sqId, DRV_SQCQ_PROP_SQ_DEPTH, &ctx->sqDepth, nullptr);
    int32_t rHead = cp1QueryProp(p->devId, p->sqId, DRV_SQCQ_PROP_SQ_HEAD, &head, nullptr);
    int32_t rTail = cp1QueryProp(p->devId, p->sqId, DRV_SQCQ_PROP_SQ_TAIL, &tail, nullptr);
    (void)rStatus; // 状态仅诊断
    if (rTail != 0) { // TAIL 失败: sqTail 是 SQE 写入位置, 失败即退出防覆写固件未消费 SQE
        return 1400 + (rTail & 0xFF);
    }
    if (rBase != 0) {
        return 1000 + (rBase & 0xFF); // 10xx: BASE 失败
    }
    if (rHead != 0) {
        return 1300 + (rHead & 0xFF); // 13xx: HEAD 失败
    }
    if (rDepth != 0) {
        return 1100 + (rDepth & 0xFF); // 11xx: DEPTH 失败
    }
    const uint64_t base = (static_cast<uint64_t>(hi) << 32) | lo;
    if (base == 0 || ctx->sqDepth == 0) {
        return 1200; // 12xx: 无效通道
    }
    ctx->sqBase = base;
    ctx->sqHead = head;
    ctx->sqTail = tail;
    return 0;
}

int32_t initSecondaryQueue(const ock::mf::HybmSdmaOrchParam *p, SqContext &secondary)
{
    if (p->secondarySqId == p->sqId) {
        return 1;
    }
    auto binding = *p;
    binding.sqId = p->secondarySqId;
    binding.streamId = p->secondaryStreamId;
    secondary.sqId = binding.sqId;
    secondary.streamId = p->secondaryStreamId;
    secondary.devId = p->devId;
    return cp1LiveQuery(&binding, &secondary);
}

// 主机报时槽: 工作区 HEARTBEAT_OFF(resultAddr 即工作区基址, RESULT_OFF=0)。
// type 5 下 cntvct_el0/cntfrq_el0 均不可用(见文件头), 时限由 host 每 100ms 一跳驱动。
inline uint64_t LoadHeartbeat(const volatile ock::mf::HybmSdmaOrchResult *result)
{
    const uint64_t hbAddr =
        reinterpret_cast<uint64_t>(result) + ock::mf::HYBM_SDMA_ORCH_WS_HEARTBEAT_OFF;
    __asm__ __volatile__("dc civac, %0" ::"r"(hbAddr & ~static_cast<uint64_t>(63)) : "memory");
    return *reinterpret_cast<volatile uint64_t *>(hbAddr);
}

// 结果写回并刷出(host 经 D2H 可读)
void finishResult(volatile ock::mf::HybmSdmaOrchResult *result)
{
    cacheFlushLine(reinterpret_cast<uintptr_t>(result) & ~static_cast<uintptr_t>(63));
    memBarrier();
}


// 读请求游标/停止标志(AICore/SQE 写 → AICPU 读, 失效取新值)
inline uint64_t loadCell(uint64_t addr)
{
    cacheInvalidateLine(addr & ~static_cast<uintptr_t>(63));
    return *reinterpret_cast<volatile uint64_t *>(addr);
}

// 写游标并刷出(AICPU 写 → AICore 读)
inline void storeCell(uint64_t addr, uint64_t v)
{
    *reinterpret_cast<volatile uint64_t *>(addr) = v;
    cacheFlushLine(addr & ~static_cast<uintptr_t>(63));
}

// 诊断开启时记录请求及其 SQ 位置，供主机读取和排查传输问题。
#ifdef MF_SDMA_DBG_MAIL
void dbgLogMail(const ock::mf::HybmSdmaOrchParam *p, uint64_t seq, const ock::mf::HybmSdmaReqMail &mail,
                uint64_t sqTailBefore, uint64_t sqTailAfter)
{
    using namespace ock::mf;
    const uintptr_t ws = static_cast<uintptr_t>(p->resultAddr);
    const uint64_t cnt = loadCell(ws + ock::mf::HYBM_SDMA_ORCH_WS_DBG_RING_CNT_OFF);
    volatile ock::mf::HybmSdmaOrchDbgMail *e = reinterpret_cast<volatile ock::mf::HybmSdmaOrchDbgMail *>(
        ws + ock::mf::HYBM_SDMA_ORCH_WS_DBG_RING_OFF +
        (cnt % ock::mf::HYBM_SDMA_ORCH_DBG_RING_SLOTS) * sizeof(ock::mf::HybmSdmaOrchDbgMail));
    e->seq = seq;
    e->reqF0 = mail.src;
    e->reqF1 = mail.dst;
    e->reqF2 = mail.len;
    e->reqF3 = mail.imm;
    e->reserved = 0;
    e->sqTailBefore = sqTailBefore;
    e->sqTailAfter = sqTailAfter;
    cacheFlushLine(reinterpret_cast<uintptr_t>(e)); /* 64B 恰一行 */
    storeCell(ws + ock::mf::HYBM_SDMA_ORCH_WS_DBG_RING_CNT_OFF, cnt + 1);
}
#endif

// 数据传输与本端完成按 SQ FIFO 顺序执行。
int32_t issueMailSqes(const ock::mf::HybmSdmaOrchParam *p, SqContext *ctx, uint16_t ssid,
                      const ock::mf::HybmSdmaReqMail &mail, uint64_t stageSlot, uint64_t quietStampSlot,
                      uint8_t sqeOpcode, uint64_t signalDst = 0)
{
    const uint16_t streamId = static_cast<uint16_t>(ctx->streamId);
    uint8_t sqe[kSqeSize];
    // 整组预留，包含尾值回绕为零时的占位描述符。
    const uint32_t descriptors = (mail.len ? 1U : 0U) + (signalDst ? 1U : 0U) + 1U;
    const uint32_t count = ((ctx->sqTail + descriptors) % ctx->sqDepth == 0) ? descriptors + 1 : descriptors;
    if (reserveSqeSpace(p, ctx, count) != 0) {
        return K_SDMA_SQ_SPACE_ERROR;
    }
    // 固件将 doorbell 尾值 0 当作空环；插入自拷贝占位使提交尾值非零。
    if ((ctx->sqTail + descriptors) % ctx->sqDepth == 0) {
        const uint64_t pad = ctx->sqId == p->sqId ? ock::mf::HYBM_SDMA_ORCH_WS_PAD_SCRATCH_OFF :
                                                      ock::mf::HYBM_SDMA_ORCH_WS_SECONDARY_PAD_OFF;
        const uint64_t scratch = p->resultAddr + pad;
        buildStarsSdmaSqe(sqe, streamId, ctx->nextTaskId, scratch, scratch, 8,
                          p->devId, p->overflowAddr, ssid);
        int32_t padRet = submitSqe(p, ctx, sqe);
        if (padRet != 0) {
            return 1365; // 错误码: 占位 SQE 入环失败
        }
    }
    if (mail.len) {
        buildStarsSdmaSqe(sqe, streamId, ctx->nextTaskId, mail.src, mail.dst, static_cast<uint32_t>(mail.len),
                          p->devId, p->overflowAddr, ssid, sqeOpcode);
        int32_t r = submitSqe(p, ctx, sqe);
        if (r != 0) {
            return K_SDMA_SQ_SPACE_ERROR; // 错误码: SQ 持续满/查询失败
        }
    }
    if (signalDst) {
        buildStarsSdmaSqe(sqe, streamId, ctx->nextTaskId,
                          stageSlot + 8, signalDst, 8, p->devId, p->overflowAddr, ssid);
        if (submitSqe(p, ctx, sqe) != 0) {
            return 1362;
        }
    }
    buildStarsSdmaSqe(sqe, streamId, ctx->nextTaskId, stageSlot, quietStampSlot, 8,
                      p->devId, p->overflowAddr, ssid); // ③ 完成戳(源=同一暂存槽首, FIFO 序即全部到)
    if (submitSqe(p, ctx, sqe) != 0) {
        return 1362; // 错误码: 完成戳失败
    }
    return 0;
}

// 数据请求在批末统一敲铃，通知请求及时提交，减少对端等待。
// issueMailSqes 用占位描述符避开固件保留的零尾值。
int32_t flushBatchDoorbell(const ock::mf::HybmSdmaOrchParam *p, SqContext *ctx)
{
    // 通知请求可能已在批中提交，批末跳过重复的屏障和 HAL 调用。
    if (!ctx->pendingDoorbell) {
        return 0;
    }
    memBarrier(); // 本次提交统一同步此前写入的 SQE
    const int32_t r = doorbellViaHal(p->devId, ctx->sqId, ctx->sqTail);
#ifdef MF_SDMA_DBG_MAIL
    const uintptr_t ws = static_cast<uintptr_t>(p->resultAddr);
    storeCell(ws + ock::mf::HYBM_SDMA_ORCH_WS_DBG_DOORBELL_OFF, ctx->sqTail);
    storeCell(ws + ock::mf::HYBM_SDMA_ORCH_WS_DBG_DBRET_OFF, static_cast<uint64_t>(static_cast<uint32_t>(r)));
#endif
    if (r != 0) {
        fprintf(stderr, "ERROR: SDMA doorbell failed: devId=%u sqId=%u sqTail=%u ret=%d\n", p->devId, ctx->sqId,
                ctx->sqTail, r);
        return kSdmaDoorbellError;
    }
    ctx->pendingDoorbell = false;
    return 0;
}

// 前次 DMA 读完暂存槽后才能覆盖。完成戳已到达时，保留当前批次到批末再提交。
int32_t CheckStageSlot(const ock::mf::HybmSdmaOrchParam *p, SqContext *ctx, uint32_t queueIdx, uint64_t seq)
{
    if (seq < SMEM_SHM_SDMA_RS_STAGE_SLOTS) {
        return 0;
    }
    const uint64_t previous = seq - SMEM_SHM_SDMA_RS_STAGE_SLOTS;
    const uint64_t previousStamp = p->resBase + SMEM_SHM_SDMA_RS_QUIET +
        queueIdx * SMEM_SHM_SDMA_RS_QUIET_STRIDE + (previous % SMEM_SHM_SDMA_RS_QUIET_SLOTS) * 8;
    if (loadCell(previousStamp) >= previous + 1) {
        return 0;
    }
    if (!ctx->pendingDoorbell) {
        return STAGE_BUSY;
    }
    const int32_t flushRet = flushBatchDoorbell(p, ctx);
    if (flushRet != 0) {
        return flushRet;
    }
    return loadCell(previousStamp) >= previous + 1 ? 0 : STAGE_BUSY;
}

// 消费请求并推进本端游标；队列标识对端和发起 block。
int32_t consumeOneMail(const ock::mf::HybmSdmaOrchParam *p, SqContext *ctx, uint16_t ssid, uint32_t queueIdx,
                       uint64_t seq)
{
    using namespace ock::mf;
    const uint64_t reqSlot = p->resBase + SMEM_SHM_SDMA_RS_REQ_RING + queueIdx * SMEM_SHM_SDMA_RS_REQ_RING_STRIDE +
                             (seq % SMEM_SHM_SDMA_RS_REQ_SLOTS) * sizeof(HybmSdmaReqMail);
    cacheInvalidateLine(reqSlot & ~static_cast<uintptr_t>(63));
    const volatile HybmSdmaReqMail *rm = reinterpret_cast<const volatile HybmSdmaReqMail *>(reqSlot);
    HybmSdmaReqMail mail = {rm->src, rm->dst, rm->len, rm->imm}; // 快照(后续槽可复用)
    if ((mail.len & (1ULL << 63)) == 0) { return 1334; }
    if ((mail.len & 0x7FFFFFFF00000000ULL) != 0) { return 1331; }
    mail.len &= UINT32_MAX;
    if (((mail.src | mail.dst | mail.len) & 3) != 0) {
        return 1332;
    }
    const bool hasSignal = (mail.imm & SMEM_SHM_SDMA_SIGNAL_FLAG) != 0;
    mail.imm &= ~SMEM_SHM_SDMA_SIGNAL_FLAG;
    if (mail.len == 0 && !hasSignal) {
        return 1332;
    }
    uint64_t signalDst = 0, signalValue = 0;
    if (hasSignal) {
        const uint64_t off = p->resBase + SMEM_SHM_SDMA_RS_SIGNAL + queueIdx * SMEM_SHM_SDMA_RS_SIGNAL_STRIDE +
                             (seq % SMEM_SHM_SDMA_RS_REQ_SLOTS) * 16;
        cacheInvalidateLine(off & ~static_cast<uint64_t>(63));
        const auto *params = reinterpret_cast<volatile uint64_t *>(off);
        signalDst = params[0];
        signalValue = params[1];
    }
    if (mail.imm != 0 &&
        mail.imm != ((HYBM_SDMA_IMM_MAGIC << 48) | (uint64_t(HYBM_SDMA_SQE_OP_FP32_ADD) << 40)) &&
        mail.imm != ((HYBM_SDMA_IMM_MAGIC << 48) | (uint64_t(HYBM_SDMA_SQE_OP_FP16_ADD) << 40))) {
        return 1333;
    }
    const uint8_t sqeOpcode = HybmSdmaDecodeOp(mail.imm);
    /* 目的 rank/发起 block 分解与合法性(2-rank 时代单环即对端无需路由; 4-rank 须显式判定) */
    const uint32_t peerRingIdx = SmemShmSdmaQueuePeerRing(queueIdx);
    const uint32_t peerRank = SmemShmSdmaPeerRankOf(p->rank, peerRingIdx);
    const uint64_t peerSegExpect = p->poolBaseGva + static_cast<uint64_t>(peerRank) * p->symSize;
    const uint64_t srcSeg = mail.src & ~(p->symSize - 1);
    const uint64_t dstSeg = mail.dst & ~(p->symSize - 1);
    const bool isGet = srcSeg == peerSegExpect;
    const uint64_t peerSeg = isGet ? srcSeg : dstSeg;
    const uint64_t remoteAddr = isGet ? mail.src : mail.dst;
    const uint64_t usable = p->physSize - SMEM_SHM_SDMA_RESERVED;
    const uint64_t remoteOffset = remoteAddr - peerSegExpect;
    const uint64_t ownSeg = p->poolBaseGva + static_cast<uint64_t>(p->rank) * p->symSize;
    const uint64_t poolEnd = p->poolBaseGva + p->symSize * p->rankCount;
    if (peerSeg != peerSegExpect || remoteOffset >= usable || mail.len > usable - remoteOffset ||
        (isGet && !SmemShmSdmaGetDstValid(mail.dst, mail.len, p->poolBaseGva, poolEnd, ownSeg, usable)) ||
        (sqeOpcode != 0 && sqeOpcode != HYBM_SDMA_SQE_OP_FP32_ADD &&
         sqeOpcode != HYBM_SDMA_SQE_OP_FP16_ADD)) {
        return 1330;
    }
    if (hasSignal && (isGet || (signalDst & 7) || signalDst < peerSegExpect || signalDst - peerSegExpect >= usable ||
                      usable - (signalDst - peerSegExpect) < 8)) {
        return 1330;
    }
    const uint64_t stageSlot = p->resBase + SMEM_SHM_SDMA_RS_STAGE + queueIdx * SMEM_SHM_SDMA_RS_STAGE_STRIDE +
                                (seq % SMEM_SHM_SDMA_RS_STAGE_SLOTS) * sizeof(HybmSdmaReqMail);
    // 先确认私有暂存槽可复用，再为整组描述符申请共享 SQ，重试前不改写任何槽位。
    const int32_t stageRet = CheckStageSlot(p, ctx, queueIdx, seq);
    if (stageRet != 0) {
        return stageRet;
    }
    const uint32_t descriptors = (mail.len ? 1U : 0U) + (hasSignal ? 1U : 0U) + 1U;
    const uint32_t count = (ctx->sqTail + descriptors) % ctx->sqDepth == 0 ? descriptors + 1 : descriptors;
    const int32_t spaceRet = reserveSqeSpace(p, ctx, count);
    if (spaceRet != 0) {
        return spaceRet == SQ_BUSY ? SQ_BUSY : K_SDMA_SQ_SPACE_ERROR;
    }
    uint64_t *st = reinterpret_cast<uint64_t *>(stageSlot);
    if (hasSignal) { st[1] = signalValue; }
    st[0] = seq + 1; // 戳值(1 基; 0 保留为"空", 区分序号 0 与未写入槽位)，供完成描述符读取
    cacheFlushLine(stageSlot & ~static_cast<uintptr_t>(63)); // 32B 对齐单行, 刷出(SQE 可读)
    const uint64_t quietStamp = p->resBase + SMEM_SHM_SDMA_RS_QUIET + queueIdx * SMEM_SHM_SDMA_RS_QUIET_STRIDE +
                                (seq % SMEM_SHM_SDMA_RS_QUIET_SLOTS) * 8; // 本端完成戳槽(队列内)
#ifdef MF_SDMA_DBG_MAIL
    const uint64_t tailBefore = ctx->sqTail;
#endif
    auto ret =
        issueMailSqes(p, ctx, ssid, mail, stageSlot, quietStamp, sqeOpcode, signalDst);
    if (ret != 0) {
        return ret;
    }
#ifdef MF_SDMA_DBG_MAIL
    dbgLogMail(p, seq, mail, tailBefore, ctx->sqTail);
#endif
    ctx->notifyRequest = mail.len == 0 && hasSignal;
    storeCell(p->resBase + SMEM_SHM_SDMA_RS_REQ_HEAD + queueIdx * SMEM_SHM_SDMA_RS_CURSOR_STRIDE,
              seq + 1); // reqHead[q] 推进
    return 0;
}
struct ScanContext {
    uint32_t count;
    uint32_t next;
    uint64_t heads[SMEM_SHM_SDMA_QUEUE_COUNT];
    uint32_t queues[SMEM_SHM_SDMA_QUEUE_COUNT];
    SdmaWaitBudget sqSpaceWait;
    SdmaWaitBudget stageSlotWait[SMEM_SHM_SDMA_QUEUE_COUNT];

    // 其他队列提交成功时，仍保留当前队首的等待时间。
    bool CanRetryStage(uint32_t sqId, uint32_t q)
    {
        if (stageSlotWait[q].CanRetry(sqId, "stage completion")) {
            return true;
        }
        (void)fprintf(stderr, "ERROR: SDMA stage unavailable: queue=%u seq=%llu\n", q,
                      static_cast<unsigned long long>(heads[q]));
        return false;
    }
};

// 轮转消费最多 8 个请求，已观察到的积压处理完即返回，不等待凑满。
// 纯信号通知及时提交，其余描述符由调用方在批末提交。
template <typename ReadTail>
int32_t consumeBatch(const ock::mf::HybmSdmaOrchParam *p, SqContext *ctx, uint16_t ssid,
                     ScanContext &scan, uint32_t &batch, const ReadTail &readTail, SqContext *secondary = nullptr,
                     uint32_t remaining = 8)
{
    using namespace ock::mf;
    const uint32_t kDoorbellBatch = remaining < 8 ? remaining : 8;
    batch = 0;
    bool backlog = true;
    while (backlog && batch < kDoorbellBatch) {
        backlog = false;
        for (uint32_t visited = 0; visited < scan.count && batch < kDoorbellBatch; ++visited) {
            const uint32_t ordinal = scan.next;
            const uint32_t q = scan.queues[ordinal];
            scan.next = HybmSdmaNextScan(scan.next, scan.count);
            const uint64_t tail = readTail(q);
            if (scan.heads[q] == tail) {
                continue;
            }
            // 每个生产者固定一条 SQ，数据、通知和完成戳在同一条 FIFO 中顺序执行。
            auto *target = secondary != nullptr && (q & 1U) != 0 ? secondary : ctx;
            const int32_t ret = consumeOneMail(p, target, ssid, q, scan.heads[q]);
            if (ret == STAGE_BUSY && scan.CanRetryStage(target->sqId, q)) {
                continue;
            }
            if (ret == SQ_BUSY) {
                // 保留重试顺位，避免较小的请求持续抢占空位。
                scan.next = ordinal;
                return scan.sqSpaceWait.CanRetry(target->sqId, "SQ space") ? 0 : K_SDMA_SQ_SPACE_ERROR;
            }
            if (ret != 0) {
                return ret == STAGE_BUSY ? K_SDMA_STAGE_WAIT_ERROR : ret;
            }
            scan.sqSpaceWait = {};
            scan.stageSlotWait[q] = {};
            ++scan.heads[q];
            ++ctx->result->consumed;
            ++batch;
            if (target->notifyRequest) {
                const int32_t flushRet = flushBatchDoorbell(p, target);
                if (flushRet != 0) {
                    return flushRet;
                }
            }
            backlog |= scan.heads[q] < tail;
        }
    }
    return 0;
}

struct EpochBudget {
    bool resident;
    uint64_t heartbeatTicks;
    uint64_t deadlineNs;
};

int32_t readMonotonicNs(uint64_t &now)
{
    timespec ts{};
    // 使用系统调用，避免libc的VDSO路径读取当前AICPU环境不可用的计数寄存器。
    if (syscall(SYS_clock_gettime, CLOCK_MONOTONIC, &ts) != 0)
        return 1370;
    now = static_cast<uint64_t>(ts.tv_sec) * kNanosecondsPerSecond + static_cast<uint64_t>(ts.tv_nsec);
    return 0;
}

int32_t initEpochBudget(const ock::mf::HybmSdmaOrchParam *p, EpochBudget &budget)
{
    using namespace ock::mf;
    budget = {};
    budget.resident = p->epochBudgetS == HYBM_SDMA_ORCH_EPOCH_BUDGET_RESIDENT;
    if (budget.resident)
        return 0;
    const uint32_t seconds = p->epochBudgetS ? p->epochBudgetS : HYBM_SDMA_ORCH_EPOCH_TIME_BUDGET_S;
    uint64_t now = 0;
    if (readMonotonicNs(now) != 0)
        return 1370;
    budget.heartbeatTicks = static_cast<uint64_t>(seconds) * HYBM_SDMA_ORCH_HEARTBEAT_HZ;
    budget.deadlineNs = now + static_cast<uint64_t>(seconds) * kNanosecondsPerSecond;
    return 0;
}

// 返回0继续运行，1表示预算到期，负值表示时钟读取失败。
int32_t checkEpochBudget(const volatile ock::mf::HybmSdmaOrchResult *result, const EpochBudget &budget, uint64_t loop)
{
    if (budget.resident)
        return 0;
    if (LoadHeartbeat(result) >= budget.heartbeatTicks)
        return 1;
    if (loop % ock::mf::HYBM_SDMA_ORCH_EPOCH_CLOCK_INTERVAL != 0)
        return 0;
    uint64_t now = 0;
    if (readMonotonicNs(now) != 0)
        return -1370;
    return now >= budget.deadlineNs ? 1 : 0;
}

} // namespace

namespace {
uint32_t verifyDeployBytes(const ock::mf::HybmSdmaDeployCheck &p, uint64_t &compared)
{
    FILE *file = fopen(p.path, "rb");
    if (file == nullptr) {
        return 3;
    }
    uint32_t status = 0;
    alignas(64) unsigned char chunk[4096];
    while (compared < p.expectedSize) {
        const size_t want = p.expectedSize - compared < sizeof(chunk) ? p.expectedSize - compared : sizeof(chunk);
        if (fread(chunk, 1, want, file) != want) {
            status = 4;
            break;
        }
        const uintptr_t expected = p.expectedAddr + compared;
        for (uintptr_t line = expected & ~uintptr_t(63); line < expected + want; line += 64) {
            cacheInvalidateLine(line);
        }
        memBarrier();
        if (memcmp(chunk, reinterpret_cast<const void *>(expected), want) != 0) {
            status = 5;
            break;
        }
        compared += want;
    }
    if (status == 0 && (fgetc(file) != EOF || ferror(file))) {
        status = 4;
    }
    fclose(file);
    return status;
}
} // namespace

extern "C" __attribute__((visibility("default"))) uint32_t HybmSdmaVerifyDeploy(void *args)
{
    const auto &p = *static_cast<ock::mf::HybmSdmaDeployCheck *>(args);
    auto *result = reinterpret_cast<ock::mf::HybmSdmaDeployResult *>(p.resultAddr);
    result->nonce = p.nonce;
    result->compared = 0;
    result->reserved = 0;
    if (p.expectedSize == 0) {
        struct stat st {};
        errno = 0;
        bool targetGone = lstat(p.path, &st) == -1 && errno == ENOENT;
        result->status = targetGone ? 0 : 6;
    } else {
        result->status = verifyDeployBytes(p, result->compared);
    }
    cacheFlushLine(p.resultAddr & ~uintptr_t(63));
    cacheFlushLine((p.resultAddr + sizeof(*result) - 1) & ~uintptr_t(63));
    memBarrier();
    return 0;
}

// kernel 入口: 按序消费请求环邮件(诊断模式跑到停止/错误; 正常模式到点自退)。
// 返回 0 正常退出(停止); 1 错误退出(诊断见 result)。
static uint32_t runOrch(void *args, uint32_t limit)
{
    using namespace ock::mf;
    HybmSdmaOrchParam *p = static_cast<HybmSdmaOrchParam *>(args);
    volatile HybmSdmaOrchResult *result =
        reinterpret_cast<volatile HybmSdmaOrchResult *>(p->resultAddr);
    result->magic = HYBM_SDMA_ORCH_RESULT_MAGIC;
    result->mainRet = 0;
    result->consumed = 0;
    result->exitReason = HYBM_SDMA_ORCH_EXIT_RUNNING; // 运行中(host 轮询判据: 变为终值即退出)
    finishResult(result);                             // 入口状态刷出(host 立即可见 RUNNING)
    SqContext ctx = {};
    ctx.result = result;
    ctx.streamId = static_cast<uint32_t>(p->streamId);
    ctx.sqId = p->sqId;
    ctx.devId = p->devId;
    auto ret = cp1LiveQuery(p, &ctx);
    SqContext secondary{};
    const bool dual = p->secondarySqId != 0 || p->secondaryStreamId != 0;
    if (ret == 0 && dual) {
        secondary.result = result;
        ret = initSecondaryQueue(p, secondary);
    }
    if (ret != 0) {
        result->mainRet = 1300 + (ret & 0xFF); // 13xx: 活查询失败
        result->exitReason = HYBM_SDMA_ORCH_EXIT_ERROR;
        finishResult(result);
        return 1;
    }
    if (p->rankCount == 0 || p->rankCount > SMEM_SHM_SDMA_MAX_RANKS || p->rank >= p->rankCount ||
        !SmemShmSdmaProducerMaskValid(p->producerMask)) {
        result->mainRet = 1330;
        result->exitReason = HYBM_SDMA_ORCH_EXIT_ERROR;
        finishResult(result);
        return 1;
    }
    const uint64_t nextTaskAddr = p->resultAddr + HYBM_SDMA_ORCH_WS_NEXT_TASK_OFF;
    // 两条硬件流独立编号，用同一个 64 位对齐槽跨窗口保存两个计数器。
    const uint64_t nextIds = loadCell(nextTaskAddr);
    ctx.nextTaskId = static_cast<uint16_t>(nextIds);
    secondary.nextTaskId = static_cast<uint16_t>(nextIds >> 16);
    ScanContext scan{};
    scan.count = HybmSdmaBuildScanQueues(p->rankCount, p->producerMask, scan.queues);
    const uint16_t ssid = querySsid(p->devId); // ssid 实时查询(严禁硬编码)
    /* 每队列消费起点(v31: 队列按对端×block 划分, 各队列独立游标持久于保留区, 换轮零丢失) */
    for (uint32_t ordinal = 0; ordinal < scan.count; ++ordinal) {
        const uint32_t q = scan.queues[ordinal];
        scan.heads[q] = loadCell(p->resBase + SMEM_SHM_SDMA_RS_REQ_HEAD + q * SMEM_SHM_SDMA_RS_CURSOR_STRIDE);
    }
    EpochBudget budget{};
    if (initEpochBudget(p, budget) != 0) {
        result->mainRet = 1370;
        result->exitReason = HYBM_SDMA_ORCH_EXIT_ERROR;
        finishResult(result);
        return 1;
    }
    for (uint64_t loops = 0;; ++loops) {
        // 上一批的两条 SQ 均已敲铃。0 请求只验证配置，不在两次算子之间占用 AI CPU。
        if (limit != UINT32_MAX && result->consumed == limit) {
            result->exitReason = HYBM_SDMA_ORCH_EXIT_WINDOW;
            break;
        }
        const int32_t state = checkEpochBudget(result, budget, loops);
        if (state != 0) {
            result->mainRet = state < 0 ? 1370 : 0;
            result->exitReason = state < 0 ? HYBM_SDMA_ORCH_EXIT_ERROR : HYBM_SDMA_ORCH_EXIT_DEADLINE;
            break;
        }
        if (loadCell(p->stopAddr) != 0) { // 停止标志(host 析构)
            result->exitReason = HYBM_SDMA_ORCH_EXIT_STOP;
            break;
        }
        uint32_t batch = 0;
        ret = consumeBatch(p, &ctx, ssid, scan, batch, [p](uint32_t q) {
            return loadCell(p->resBase + SMEM_SHM_SDMA_RS_REQ_TAIL + q * SMEM_SHM_SDMA_RS_CURSOR_STRIDE);
        }, dual ? &secondary : nullptr, limit == UINT32_MAX ? 8U : limit - result->consumed);
        if (ret == 0 && batch == 0) {
            continue;
        }
        // 出错前已写入的描述符也需要提交。两条队列分别检查，保留首个错误。
        const int32_t mainStatus = flushBatchDoorbell(p, &ctx);
        const int32_t extraStatus = dual ? flushBatchDoorbell(p, &secondary) : 0;
        if (ret == 0) {
            ret = mainStatus == 0 ? extraStatus : mainStatus;
        }
        if (ret != 0) {
            result->mainRet = static_cast<uint32_t>(ret);
            result->exitReason = HYBM_SDMA_ORCH_EXIT_ERROR;
            break;
        }
    }
    uint32_t headA = ctx.sqHead; // head 采样初值(查询失败时兜底)
    (void)cp1QueryProp(p->devId, p->sqId, DRV_SQCQ_PROP_SQ_HEAD, &headA, nullptr); // 逐单日志: head 采样
    storeCell(nextTaskAddr, ctx.nextTaskId | (uint64_t{secondary.nextTaskId} << 16));
    result->headAfter = headA;
    finishResult(result);
    if (limit != UINT32_MAX && result->exitReason != HYBM_SDMA_ORCH_EXIT_WINDOW) {
        return 1;
    }
    return (result->exitReason == HYBM_SDMA_ORCH_EXIT_ERROR) ? 1 : 0;
}

extern "C" __attribute__((visibility("default"))) uint32_t HybmSdmaOrchEpoch(void *args)
{
    return runOrch(args, UINT32_MAX);
}

extern "C" __attribute__((visibility("default"))) uint32_t HybmSdmaOrchWindow(void *args)
{
    auto *window = static_cast<ock::mf::HybmSdmaOrchWindowParam *>(args);
    if (window == nullptr || window->requests > ock::mf::HYBM_SDMA_ORCH_MAX_REQUESTS) {
        return 1;
    }
    return runOrch(&window->base, window->requests);
}
