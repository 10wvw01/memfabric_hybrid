#ifndef MEMFABRIC_MATMUL_ALL_REDUCE_TILING_H
#define MEMFABRIC_MATMUL_ALL_REDUCE_TILING_H
#include <cstdint>

constexpr uint32_t kWidth = 2048;               // K == N 固定宽
constexpr uint32_t kMaxRows = 4096;             // 单次调用最大行数
constexpr uint64_t kRowBytes = kWidth * 2ULL;   // fp16 行字节数
constexpr uint32_t kMinRows = 1024;             // 最小行数（1 个通信子组）
constexpr uint64_t kDataBytes = kMaxRows * kRowBytes;        // work 区 16MiB
constexpr uint64_t kScratchOff = kDataBytes;
constexpr uint64_t kScratchBytes = kDataBytes;               // scratch 区 16MiB
constexpr uint64_t kCtrlOff = kScratchOff + kScratchBytes;   // 32MiB 起
constexpr uint64_t kCtrlDstOff = kCtrlOff + 64;              // 对端目的控制字
constexpr uint64_t kPeerRdyOff = kCtrlOff + 512;
constexpr uint64_t kReadyOff = kCtrlOff + 1024;
constexpr uint64_t kSeatsOff = kCtrlOff + 4096;              // 组完成通知数组
constexpr uint64_t kSeatsBytes = 4096;         // 需求 4 组 × 512B，2 倍余量
constexpr uint64_t kPoolFloor = kSeatsOff + kSeatsBytes;      // 建池下限

// memfabric_matmul_all_reduce（算子类型 MemfabricMatmulAllReduce）的 tiling 数据结构。
// 字段顺序必须与 op_host TilingFunc 的属性写入顺序一致，也必须与
// PyTorch 扩展层 aclnnMemfabricMatmulAllReduce 的实参顺序一致，三者任何一处改动都要同步。
// 设备侧由 rank、gva 和 symm 计算对端地址。融合路径按实际执行次数在设备侧推进序号。
struct MemfabricMatmulAllReduceTilingData {
    uint64_t gva;        // 本端对称池在设备虚拟地址空间中的起始地址
    uint64_t symm;       // 对称池单侧字节数（两 rank 各占 symm 连续区间）
    uint64_t statusPtr;  // kernel 错误码写出地址（校验失败时写入，宿主可读）
    uint64_t tracePtr;   // 调度批次计时与诊断数据写出地址（每核一段）
    uint32_t rank;       // 本进程 rank 编号（0 或 1），决定取池的哪一侧
    uint32_t epoch;      // 调度批次编号，随每次真实调用递增，用于标记防重
    uint32_t rows;       // 本次矩阵乘的行数 M，kInlineRowsAlign 对齐且在
                         // [kMinRows, kMaxRows] 内
    uint32_t waitWindows;
};

#endif // MEMFABRIC_MATMUL_ALL_REDUCE_TILING_H
