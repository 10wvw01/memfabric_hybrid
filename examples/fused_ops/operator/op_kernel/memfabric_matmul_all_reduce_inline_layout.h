#ifndef MEMFABRIC_MATMUL_ALL_REDUCE_INLINE_LAYOUT_H
#define MEMFABRIC_MATMUL_ALL_REDUCE_INLINE_LAYOUT_H

#include "memfabric_matmul_all_reduce_tiling.h"

// 两个局部积缓冲区交替使用，随后是通知和本地序号，最后一个区接收对端局部积。
constexpr uint32_t kInlineRowsAlign = 8;  // 兼容混合步中每条 DFlash 请求的 8 行验证输入
constexpr uint32_t kInlineTileRows = 128;
constexpr uint32_t kInlineCores = 8;
constexpr uint32_t kInlineLanes = 2;
constexpr uint32_t kInlinePairs = kInlineCores / kInlineLanes;
// 至多四轮时合并相邻两个 tile 发起 GET，更长的输入每轮读取四块。
constexpr uint32_t kInlineShortRows = 4 * kInlinePairs * kInlineTileRows;
constexpr uint32_t kInlineProducerMask = 0xff;  // 每个 AICore 可以独立提交 SDMA 请求
constexpr uint64_t kInlineFlagsBytes = (kSeatsOff - kCtrlOff) / 2;
constexpr uint64_t kInlineControlBytes = kPoolFloor - kCtrlOff;
constexpr uint64_t kInlineEpochOff = kSeatsOff + kInlineCores * 64;
constexpr uint64_t kInlineDoneOff = kInlineEpochOff + kInlineCores * 64;
constexpr uint64_t kInlineRecvOff = kPoolFloor;
constexpr uint64_t kInlineUsableBytes = kInlineRecvOff + kDataBytes;
// SDMA 的队列位于物理段末端，设备侧用 SDK 的常量做编译期核对。
constexpr uint64_t kInlinePoolFloor = kInlineUsableBytes + (2ULL << 20);

// 第二组 READY 通知之后的空闲区，每核分别保留首次长等待和最终超时。
constexpr uint64_t kWaitLogOff = kCtrlOff + kInlineFlagsBytes + kInlineCores * 64;
constexpr uint64_t kWaitLogBytes = 2 * kInlineCores * 64;
static_assert(kWaitLogOff + kWaitLogBytes <= kSeatsOff, "wait logs overlap progress");

#endif
