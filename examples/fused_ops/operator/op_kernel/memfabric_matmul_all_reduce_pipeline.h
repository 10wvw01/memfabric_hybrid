#ifndef MEMFABRIC_MATMUL_ALL_REDUCE_PIPELINE_H
#define MEMFABRIC_MATMUL_ALL_REDUCE_PIPELINE_H

#include "kernel_operator.h"
#include "lib/matmul/matmul_intf.h"
#include "projection_layout.h"
#include "memfabric_matmul_all_reduce_transport.h"

namespace memfabric_fused_ops {
using namespace AscendC;

static_assert(kInlinePoolFloor == kInlineUsableBytes + SMEM_SHM_SDMA_RESERVED, "SDK layout changed");
static_assert(kInlineCores == kCores && kInlineLanes == 2 && kInlinePairs == 4, "invalid core split");
static_assert(kInlineProducerMask == (1u << kCores) - 1, "each core needs its own SDMA queue");
static_assert(kInlineDoneOff + kCores * kFlagSlotBytes <= kInlineRecvOff, "control slots overlap");
static_assert(kCores * kFlagSlotBytes <= kInlineFlagsBytes, "peer notifications exceed bank size");

// 每个本地通知和执行序号各占一个缓存行。标量写入后只回写自己的缓存行。
__aicore__ inline void publish(__gm__ uint8_t* addr, uint64_t value)
{
    *reinterpret_cast<__gm__ volatile uint64_t*>(addr) = value;
    GlobalTensor<int32_t> cell;
    cell.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(addr), 2);
    DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(cell);
}

// 同一个会话按单流顺序运行。每次实际执行都递增，图回放不依赖 host 属性变化。
__aicore__ inline uint64_t next_epoch(__gm__ uint8_t* addr)
{
    GlobalTensor<int32_t> cell;
    cell.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(addr), 2);
    DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE>(cell);
    const uint64_t value = *reinterpret_cast<__gm__ volatile uint64_t*>(addr) + 1;
    publish(addr, value);
    return value;
}

struct WaitContext {
    __gm__ uint8_t* own;
    __gm__ uint8_t* status;
    uint64_t epoch;
    uint32_t windows;
    bool moe;
};

// 正常路径只轮询信号。超过一个窗口才访问诊断区，避免其他核的后续错误覆盖首次长等待。
__aicore__ inline void record_wait(const WaitContext& ctx, __gm__ uint8_t* addr, uint64_t expected,
                                   ProtocolError code, uint32_t windows, bool terminal)
{
    const uint32_t slot = GetBlockIdx() + (terminal ? kCores : 0);
    auto log = ctx.own + kWaitLogOff + slot * kFlagSlotBytes;
    if (SdmaReadCell(log, 0) != 0) return;
    auto words = reinterpret_cast<__gm__ volatile uint64_t*>(log);
    words[1] = ctx.epoch;
    words[2] = expected;
    words[3] = SdmaReadCell(addr, 0);
    words[4] = static_cast<uint64_t>(addr - ctx.own);
    words[5] = windows;
    words[6] = ctx.moe;
    publish(log, static_cast<uint64_t>(code));
}

__aicore__ inline void wait_value(__gm__ uint8_t* addr, smem_shm_cmp_t cmp, uint64_t value,
                                 const WaitContext& ctx, ProtocolError code)
{
    auto flag = reinterpret_cast<__gm__ uint64_t*>(addr);
    // 310P 不支持 GetSystemCycle。窗口限制轮询次数，持续检查原信号，绝不重复发起 GET ADD。
    for (uint32_t window = 1; window <= ctx.windows; ++window) {
        for (uint32_t i = 0; i < (1u << 22); ++i) {
            if (smem_shm_signal_test(flag, cmp, value)) return;
        }
        if (window == 1) record_wait(ctx, addr, value, code, window, false);
    }
    if (smem_shm_signal_test(flag, cmp, value)) return;
    record_wait(ctx, addr, value, code, ctx.windows, true);
    check(false, ctx.status, code);
}


constexpr bool kTp2GetAdd = true;

__aicore__ inline bool get_packet(const smem_shm_sdma_ctx_t& ctx, GM_ADDR src, GM_ADDR dst,
                                   uint32_t bytes, bool accumulate)
{
    return smem_shm_sdma_get_nbi_at(ctx, src, dst, bytes,
                                    accumulate ? SMEM_SHM_SDMA_OP_ADD_FP16 : SMEM_SHM_SDMA_OP_COPY);
}

template <uint32_t lanesPerTile>
__aicore__ inline void matmul_tiles(const MemfabricMatmulAllReduceTilingData& td, GM_ADDR x, GM_ADDR w, GM_ADDR y)
{
    constexpr uint32_t tilesPerRound = kCores / lanesPerTile;
    static_assert(kCores % lanesPerTile == 0, "invalid projection group");
    constexpr uint32_t tileM = kInlineTileRows;
    constexpr uint32_t laneN = kWidth / lanesPerTile;
    constexpr uint32_t tileBytes = tileM * kRowBytes;
    constexpr uint32_t chunk = 4096;
    constexpr uint32_t baseN = 256;
    // 每次只保留一个 C 子块。独立接收分支仍需为旧的向量归约保留空间。
    constexpr uint32_t outElements = tileM * baseN;
    constexpr uint32_t stageBytes = (6 * chunk + outElements) * sizeof(float16_t);
    constexpr uint32_t reservedBytes = 512;
    static_assert(TOTAL_UB_SIZE > reservedBytes + stageBytes, "vector queues exceed UB");
    constexpr uint32_t mmBytes = TOTAL_UB_SIZE - reservedBytes - stageBytes;
    static_assert(kInlineRowsAlign * laneN % chunk == 0, "ragged vector tail");
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t lane = core % lanesPerTile;
    const uint32_t tileInRound = core / lanesPerTile;
    const uint32_t tiles = (td.rows + tileM - 1) / tileM;
    const uint32_t packetTiles = tp2_projection_tiles(td.rows);
    // 每包的行块数取决于总行数，每块的输出列数由同组各核平分。
    const uint32_t groupSize = packetTiles * lanesPerTile;
    const uint32_t firstCore = core - core % groupSize;
    const uint32_t firstTile = firstCore / lanesPerTile;
    const uint32_t rounds = (tiles + tilesPerRound - 1 - firstTile) / tilesPerRound;
    // 长输入在发起 GET 两轮之后由提交核公布完成标志。最后两轮仍在消费时确认。
    // 两个独立四核组的布局在消费前确认。
    constexpr uint32_t readyLag = 2;
    const uint32_t ownedRound = firstCore + groupSize - 1 - core;
    const bool early = groupSize == kCores && ownedRound + readyLag < rounds;
    const bool partialRound = groupSize == kCores && tiles % tilesPerRound != 0;
    auto pool = reinterpret_cast<__gm__ uint8_t*>(td.gva);
    auto own = pool + td.symm * td.rank;
    auto peer = pool + td.symm * (1 - td.rank);
    auto status = reinterpret_cast<__gm__ uint8_t*>(td.statusPtr);
    const uint64_t epoch = next_epoch(own + kInlineEpochOff + core * kFlagSlotBytes);
    const WaitContext waitCtx{own, status, epoch, td.waitWindows, false};
    // 源区隔次复用。对端发出 e+1 的通知前，同一条流上的 e 已完成所有 GET。
    // 本端须收到 e+1 的通知才能结束 e+1，因此进入 e+2 时对端已读完 e。
    const uint64_t sendOff = (epoch & 1) * kDataBytes;
    const uint64_t flagsOff = kCtrlOff + (epoch & 1) * kInlineFlagsBytes;
    // 不同轮写入不同行段。共享底层存储时使用独立接收区，待输入读取完成后再完成向量加法。
    const uint64_t yAddr = reinterpret_cast<uint64_t>(y);
    const uint64_t xAddr = reinterpret_cast<uint64_t>(x);
    const uint64_t wAddr = reinterpret_cast<uint64_t>(w);
    const uint64_t dataBytes = td.rows * kRowBytes;
    const bool separateX = xAddr + dataBytes <= yAddr || yAddr + dataBytes <= xAddr;
    const bool separateW = wAddr + kWidth * kRowBytes <= yAddr || yAddr + dataBytes <= wAddr;
    // Only the GET issuer can use an ordinary output tensor as the DMA destination.
    auto recv = td.rows > kInlineShortRows && separateX && separateW ? y : own + kInlineRecvOff;
    // ADD 必须先初始化独立的输出。输入和输出重叠时保留原先的接收区及 Vector 归约。
    const bool accumulate = kTp2GetAdd && separateX && separateW;
    if (accumulate) recv = y;
    auto progress = own + kSeatsOff;
    auto complete = own + kInlineDoneOff;
    auto ctx = smem_shm_sdma_ctx(pool);
    check(ctx.phys >= kInlinePoolFloor && (ctx.producerMask & kInlineProducerMask) == kInlineProducerMask,
          status, ProtocolError::SignalDataFail);

    using MvA = MatmulType<TPosition::GM, CubeFormat::ND, float16_t, false>;
    using MvB = MatmulType<TPosition::GM, CubeFormat::NZ, float16_t, true>;
    using MvC = MatmulType<TPosition::GM, CubeFormat::ND, float16_t, false>;
    using MvBias = MatmulType<TPosition::GM, CubeFormat::ND, float, false>;
    constexpr MatmulQuantParams kQuant = {false, false};
    constexpr MatmulBatchParams kBatch = {false, BatchMode::NONE};
    // The MatMul conversion workspace and the two vector queues must not overlap.
    constexpr MatmulFuncParams kFunc = {false, true, false, false, 0,
        IterateOrder::UNDEF, ScheduleType::INNER_PRODUCT, true, true};
    constexpr MatmulShapeParams kShape = {tileM, laneN, kWidth, 128, baseN, 64};
    constexpr MatmulConfig kCfg = GetMMConfig<MatmulConfigMode::CONFIG_NORM>(kShape, kQuant, kBatch, kFunc);
    constexpr static MatmulApiStaticTiling kTiling = GetMatmulApiTiling<MvA, MvB, MvC, MvBias>(kCfg, Impl::L1_SIZE);
    // CANN 9.1, MatmulLocalWorkspace::SetWorkspace, ND input and NZ weight.
    constexpr uint32_t slots = kCfg.enableUBReuse ? 2U : 4U;
    static_assert(kCfg.enVecND2NZ && kTiling.transLength > 0, "unexpected MatMul workspace layout");
    static_assert(static_cast<uint32_t>(kTiling.transLength) <= mmBytes / slots,
                  "MatMul conversion buffers overlap the vector queues");

    TPipe pipe;
    TBuf<TPosition::VECCALC> mmBuf;
    pipe.InitBuffer(mmBuf, mmBytes);
    static_assert(kTiling.baseM == tileM && kTiling.baseN == baseN && laneN % baseN == 0,
                  "unexpected projection tiling");
    TQue<TPosition::VECOUT, 1> localC;
    pipe.InitBuffer(localC, 1, outElements * sizeof(float16_t));
    // 独立接收时，一个输入队列块的前半保存本地积，后半保存对端积。
    TQue<TPosition::VECIN, 2> inputQ;
    TQue<TPosition::VECOUT, 2> outputQ;
    pipe.InitBuffer(inputQ, 2, 2 * chunk * sizeof(float16_t));
    pipe.InitBuffer(outputQ, 2, chunk * sizeof(float16_t));
    TCubeTiling runtime{};
    runtime.usedCoreNum = kCores;
    Matmul<MvA, MvB, MvC, MvBias, kTiling> mm;
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &runtime);
    mm.SetLocalWorkspace(mmBuf.Get<uint8_t>());
    GlobalTensor<float16_t> weightGm;
    // FRACTAL_NZ 的每个 N 分块含 16 列。转置权重按 N 维分给同组各核。
    weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>(w) + lane * laneN * 16, kWidth * laneN);
    for (uint32_t round = 0; round < rounds; ++round) {
        const uint32_t index = round * tilesPerRound + tileInRound;
        const uint32_t start = round * tilesPerRound + firstTile;
        const uint32_t owner = firstCore + groupSize - 1 - round;
        const uint64_t position = epoch * kCores + round + 1;
        if (index < tiles) {
            const uint64_t off = uint64_t{index} * tileBytes;
            const uint32_t valid = (index + 1 == tiles) ? td.rows - index * tileM : tileM;
            GlobalTensor<float16_t> actGm, mmOutGm;
            actGm.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>(x + off), valid * kWidth);
            mmOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>(own + sendOff + off)
                                    + lane * laneN, valid * kWidth - lane * laneN);
            mm.SetTensorA(actGm, false);
            mm.SetTensorB(weightGm, true);
            mm.SetOrgShape(tileM, kWidth, kWidth, kWidth, kWidth);
            mm.SetSingleShape(valid, laneN, kWidth);
            if (accumulate) {
                // 每次 Iterate 产生一块 [valid, 256] 的连续 ND 结果。两个目的地址
                // 都保留全局行距，对端只读取共享区，SDMA 只在本地输出上累加。
                GlobalTensor<float16_t> dst;
                dst.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>(y + off) + lane * laneN,
                                    valid * kWidth - lane * laneN);
                constexpr uint16_t blocks = baseN * sizeof(float16_t) / 32;
                constexpr uint16_t gap = (kWidth - baseN) * sizeof(float16_t) / 32;
                const DataCopyParams params{static_cast<uint16_t>(valid), blocks, 0, gap};
                uint32_t col = 0;
                while (mm.Iterate()) {
                    auto t = localC.AllocTensor<float16_t>();
                    mm.GetTensorC(t, 0, true);
                    localC.EnQue(t);
                    t = localC.DeQue<float16_t>();
                    DataCopy(mmOutGm[col], t, params);
                    DataCopy(dst[col], t, params);
                    localC.FreeTensor(t);
                    col += baseN;
                }
                mm.End();
                PipeBarrier<PIPE_ALL>();
                flush(y + off);
            } else {
                mm.IterateAll(mmOutGm);
                PipeBarrier<PIPE_ALL>();
            }
            flush(own + sendOff + off);
            if (core != owner) publish(progress + core * kFlagSlotBytes, position);
        }
        if (!accumulate && early && round == ownedRound + readyLag) {
            check(smem_shm_sdma_quiet_at(ctx), status, ProtocolError::QuietFail);
            publish(complete + core * kFlagSlotBytes, epoch);
        }
        if (core != owner) continue;
        // 只等待有效 tile 的列分块。尾包可能由本轮没有矩阵乘任务的核提交。
        const uint32_t stop = tiles < start + packetTiles ? tiles : start + packetTiles;
        const uint32_t limit = firstCore + (stop - start) * lanesPerTile;
        for (uint32_t other = firstCore; other < limit; ++other) {
            if (other == core) continue;
            wait_value(progress + other * kFlagSlotBytes, SMEM_SHM_CMP_GE, position, waitCtx,
                       ProtocolError::SchedLoopTimeout);
        }
        const uint64_t flag = flagsOff + owner * kFlagSlotBytes;
        auto mark = reinterpret_cast<__gm__ uint64_t*>(peer + flag);
        check(smem_shm_sdma_signal_set_nbi_at(ctx, mark, epoch), status, ProtocolError::SignalMarkFail);
        wait_value(own + flag, SMEM_SHM_CMP_EQ, epoch, waitCtx, ProtocolError::GdoneWaitTimeout);
        const uint64_t from = uint64_t{start} * tileBytes;
        const uint32_t count = stop == tiles ? td.rows - start * tileM : (stop - start) * tileM;
        check(get_packet(ctx, peer + sendOff + from, recv + from, count * kRowBytes, accumulate),
              status, ProtocolError::SignalDataFail);
    }

    if (accumulate) {
        // GET ADD 直接生成最终结果，仅发起 GET 的核需要确认本队列已完成。
        if (ownedRound < rounds) check(smem_shm_sdma_quiet_at(ctx), status, ProtocolError::QuietFail);
        PipeBarrier<PIPE_ALL>();
        return;
    }
    for (uint32_t round = 0; round < rounds; ++round) {
        const uint32_t owner = firstCore + groupSize - 1 - round;
        auto done = complete + owner * kFlagSlotBytes;
        if (core == owner && !early) {
            check(smem_shm_sdma_quiet_at(ctx), status, ProtocolError::QuietFail);
            publish(done, epoch);
        }
        // 尾轮缺少整块时，高编号核先完成矩阵乘。首包用后半组执行向量加法，
        // 之后每包增加一核直至全组参与。按完整向量块等分，每段恰好写一次。
        constexpr uint32_t leadCores = kCores / 2;
        const uint32_t skip = partialRound && round < leadCores ? leadCores - round : 0;
        const uint32_t slot = core - firstCore;
        if (slot < skip) continue;
        if (core != owner) wait_value(done, SMEM_SHM_CMP_EQ, epoch, waitCtx, ProtocolError::QuietFail);
        const uint32_t pos = (round * tilesPerRound + firstTile) * tileM;
        const uint32_t remain = td.rows - pos;
        const uint32_t rows = remain < packetTiles * tileM ? remain : packetTiles * tileM;
        const uint32_t parts = rows * kWidth / chunk;
        const uint32_t beginChunk = (slot - skip) * parts / (groupSize - skip);
        const uint32_t endChunk = (slot + 1 - skip) * parts / (groupSize - skip);
        const uint64_t cur = uint64_t{pos} * kRowBytes + beginChunk * chunk * sizeof(float16_t);
        const uint32_t len = (endChunk - beginChunk) * chunk;
        GlobalTensor<float16_t> local, incoming, output;
        flush(recv + cur);
        local.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>(own + sendOff + cur), len);
        incoming.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>(recv + cur), len);
        output.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>(y + cur), len);
        for (uint32_t i = 0; i < len; i += chunk) {
            auto values = inputQ.AllocTensor<float16_t>();
            DataCopy(values, local[i], chunk);
            DataCopy(values[chunk], incoming[i], chunk);
            inputQ.EnQue(values);
            values = inputQ.DeQue<float16_t>();
            auto result = outputQ.AllocTensor<float16_t>();
            Add(result, values, values[chunk], chunk);
            outputQ.EnQue(result);
            inputQ.FreeTensor(values);
            result = outputQ.DeQue<float16_t>();
            DataCopy(output[i], result, chunk);
            outputQ.FreeTensor(result);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void fused_matmul(const MemfabricMatmulAllReduceTilingData& td, GM_ADDR x, GM_ADDR w, GM_ADDR y)
{
    if (tp2_near_2048_rows(td.rows)) {
        // 每个 128 行块由四个核各算 512 列。两个行块一起发出，八轮内每核最多提交一包。
        matmul_tiles<4>(td, x, w, y);
    } else {
        matmul_tiles<kInlineLanes>(td, x, w, y);
    }
}
}  // namespace memfabric_fused_ops
#endif
