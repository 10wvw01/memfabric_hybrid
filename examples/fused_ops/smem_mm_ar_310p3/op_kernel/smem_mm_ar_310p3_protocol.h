// 每组 1024 行，由 8 个 Cube 核处理。组完成通知各占一个 64B 缓存行，避免跨核共享缓存行。
// 尾组可不足 1024 行；无有效切片的核仍须发送完成通知。
// 对端先发送组数据，再发送 peerRdy；依赖 orch 按发送方保序。
// 两端同步递增 epoch，仅读取与当前调度批次匹配的标记。
#ifndef SMEM_MM_AR310P3_PROTOCOL_H
#define SMEM_MM_AR310P3_PROTOCOL_H

#include <cstdint>
#include "kernel_operator.h"
#include "smem_mm_ar_310p3_tiling.h"

namespace ar310p3_kernel {

using namespace AscendC;

// ---- 几何与角色 ----
constexpr uint32_t kCores = 8;          // Cube 核数（block 0..7）
constexpr uint32_t kCommRows = 1024;    // 通信组行数（与矩阵乘组同粒度）
constexpr uint32_t kMmCoreRows = kCommRows / kCores;  // 每核每组的 128 行切片

// ---- SDMA 分包 ----
constexpr uint32_t kPacket = 1024 * 1024;             // 分包粒度 1MiB
constexpr uint64_t kGroupBytes = kCommRows * kRowBytes;  // 每组 4MiB，恰 4 包

// ---- 标志槽位 ----
constexpr uint32_t kFlagSlotBytes = 64;    // 每个标志槽 64B，独占一个缓存行
constexpr uint32_t kFlagSlotQwords = kFlagSlotBytes / sizeof(int64_t);  // 8 个 64 位字
constexpr uint32_t kGroupSeatsBytes = kCores * kFlagSlotBytes;          // 每组组完成通知 512B

// ---- 阶段号（device_tag.phase 字段取值；两端取不同值便于诊断区分）----
enum class Phase : uint32_t { READY = 1, REDUCE = 2, GATHER = 3 };

// device_tag：阶段/调度批次号/组号/包序号打包成 64 位完成通知附带数据，
// 下游据此区分"这份完成通知对应哪个组的哪个包"。
// 位宽：[63:36] phase 28b | [35:12] epoch 24b | [11:6] group 6b | [5:0] packet 6b。
// epoch 在会话层从 1000 起递增，与低位字段不重叠。
__aicore__ inline uint64_t device_tag(Phase phase, uint32_t epoch, uint32_t group, uint32_t packet)
{
    return (uint64_t{static_cast<uint32_t>(phase)} << 36) | (uint64_t{epoch} << 12) |
           (uint64_t{group} << 6) | packet;
}

// ---- 轮询预算与退避（自旋等待共用，避免轮询流量占满访存带宽）----
constexpr uint32_t kPollBudget = 100000000;  // 死等保护：超过视为协议死锁
constexpr uint32_t kBackoffStart = 32;       // 空转初始间隔
constexpr uint32_t kBackoffStep = 256;       // 每 256 轮翻倍一次（判等用 mask）
constexpr uint32_t kBackoffMax = 1024;       // 空转间隔上限

// ---- 错误码（写 statusPtr，宿主可读定位失败）----
// 只含运行期失败路径；契约类（行数/池下限）由 op_host 在 tiling 期前置校验
// 并拒绝发射，kernel 侧不重复检查。
enum class ProtocolError : uint64_t {
    SignalPostFail = 102,    // SDMA 请求投递失败（邮箱满环预算耗尽）
    MailStatusNotOk = 121,   // 完成通知状态非 OK（超时/到达环溢出）
    GroupSeatsTimeout = 131, // 组完成通知死等（超过轮询预算）
    PeerRdyTimeout = 152,    // 对端就绪标记死等
    QuietFail = 105,         // 排空（quiet）超时
};

// ---- 诊断 trace 布局（tracePtr 指向 4KiB 区）----
// [0]                        magic（kTraceMagic），标识 trace 来源
// [1, 16)                    预留
// [16 + core*16, +16)        每个 Cube 核的诊断段
// [kTraceSchedBase, +8+4g)   调度器各组"等组完成通知"的轮数（g=组数）
// [kTraceSchedBase+64+lane)  每条归约分支的总轮询次数
constexpr uint32_t kTraceBytes = 4096;
constexpr uint32_t kTraceU64 = kTraceBytes / 8;
constexpr uint64_t kTraceMagic = 0x4D325431ULL;   // "M2T1"
constexpr uint32_t kTraceHeader = 16;             // 各核段起始
constexpr uint32_t kTraceCoreStride = 16;         // 每核段 16 个 64 位字
constexpr uint32_t kTraceSchedBase = kTraceHeader + kCores * kTraceCoreStride;

}  // namespace ar310p3_kernel

#endif  // SMEM_MM_AR310P3_PROTOCOL_H
