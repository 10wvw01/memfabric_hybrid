#pragma once

#include "memfabric_moe_all_reduce_tiling.h"
#include "memfabric_matmul_all_reduce_pipeline.h"

namespace memfabric_fused_ops {
__aicore__ inline uint32_t moe_packet_boundary(uint32_t i, uint32_t parts, uint32_t chunks, bool ramp)
{
    if (!ramp) return i * chunks / parts;
    // 包大小按 1, 2, ..., parts 递增，首包尽早就绪，末包覆盖所有余下的完整块。
    const uint32_t denom = parts * (parts + 1);
    return (i * (i + 1) * chunks + denom / 2) / denom;
}

// x is the routed contribution, w the shared output before multiplication.
// The caller supplies a separate output buffer used first as the SDMA destination.
__aicore__ inline void grouped_moe(const MemfabricMoeAllReduceTilingData& td, GM_ADDR x, GM_ADDR w,
                                   GM_ADDR gatePtr, GM_ADDR y)
{
    constexpr uint32_t chunk = 4096;
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t parts = td.parts;
    const bool ramp = tp2_near_2048_rows(td.rows);
    const uint32_t totalChunks = td.rows * kWidth / chunk;
    const uint32_t chunksPerCore = totalChunks / kCores;
    auto pool = reinterpret_cast<__gm__ uint8_t*>(td.gva);
    auto own = pool + td.symm * td.rank;
    auto peer = pool + td.symm * (1 - td.rank);
    auto status = reinterpret_cast<__gm__ uint8_t*>(td.status);
    const uint64_t epoch = next_epoch(own + kTailEpoch + core * kFlagSlotBytes);
    const WaitContext waitCtx{own, status, epoch, td.waitWindows, true};
    auto ctx = smem_shm_sdma_ctx(pool);
    check(parts >= 1 && parts <= kCores && parts <= chunksPerCore, status, ProtocolError::SignalDataFail);
    GlobalTensor<float16_t> gate;
    flush(gatePtr);
    gate.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>(gatePtr), td.rows);
    TPipe pipe;
    TQue<TPosition::VECIN, 2> inputQ;
    TQue<TPosition::VECOUT, 2> outputQ;
    pipe.InitBuffer(inputQ, 2, 2 * chunk * sizeof(float16_t));
    pipe.InitBuffer(outputQ, 2, chunk * sizeof(float16_t));

    // Each of the eight cores writes a contiguous subrange. Iterate over
    // packets in memory order so the owner can issue a single GET.
    // Alternate source banks. To enter epoch e+2, both ranks must have
    // entered e+1 and issued notifications after all GETs for e completed.
    constexpr uint32_t chunkBytes = chunk * sizeof(float16_t);
    constexpr uint32_t chunksToRows = chunk / kWidth;
    static_assert(kCores == 8 && kFlagSlotBytes == 64 && chunksToRows == 2, "unexpected MoE layout");
    const uint64_t sendOff = kTailBase + (epoch & 1) * kDataBytes;
    const uint64_t flags = kTailFlag + (epoch & 1) * kCores * kFlagSlotBytes;
    auto progress = own + kTailProgress;
    auto done = own + kTailDone;
    // GET ADD 直接将对端结果累加到 y，省去第二轮读取和向量相加。
    constexpr uint32_t phases = kTp2GetAdd ? 1U : 2U;
    for (uint32_t phase = 0; phase < phases; ++phase) {
        for (uint32_t p = 0; p < parts; ++p) {
            const uint32_t begin = moe_packet_boundary(p, parts, chunksPerCore, ramp);
            const uint32_t end = moe_packet_boundary(p + 1, parts, chunksPerCore, ramp);
            const uint32_t owner = kCores - 1 - p;
            // 每块对应两行。将最后不足八块的部分交给末包中的前几个核。
            const uint32_t extra = p + 1 == parts ? totalChunks % kCores : 0;
            const uint32_t len = (end - begin + (core < extra ? 1U : 0U)) * chunk;
            const uint32_t myChunk = kCores * begin + core * (end - begin) + (core < extra ? core : extra);
            const uint32_t offset = myChunk * chunkBytes;
            const uint32_t tokenBase = myChunk * chunksToRows;
            if (phase) {
                // One owner per packet. Wait only when the first vector
                // reduction of this packet is about to read the output.
                if (core == owner) {
                    check(smem_shm_sdma_quiet_at(ctx), status, ProtocolError::QuietFail);
                    publish(done + core * kFlagSlotBytes, epoch);
                } else {
                    wait_value(done + owner * kFlagSlotBytes, SMEM_SHM_CMP_EQ, epoch,
                               waitCtx, ProtocolError::QuietFail);
                }
                flush(y + offset);
            }
            GlobalTensor<float16_t> a, b, c;
            a.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>((phase ? own + sendOff : x) + offset), len);
            b.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>((phase ? y : w) + offset), len);
            c.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>((phase ? y : own + sendOff) + offset), len);
            GlobalTensor<float16_t> seed;
            if constexpr (kTp2GetAdd) {
                seed.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>(y + offset), len);
            }
            for (uint32_t i = 0; i < len; i += chunk) {
                auto values = inputQ.AllocTensor<float16_t>();
                DataCopy(values, a[i], chunk);
                DataCopy(values[chunk], b[i], chunk);
                inputQ.EnQue(values);
                values = inputQ.DeQue<float16_t>();
                auto result = outputQ.AllocTensor<float16_t>();
                if (!phase) {
                    const uint32_t token = tokenBase + i / kWidth;
                    const float16_t scale0 = gate.GetValue(token);
                    const float16_t scale1 = gate.GetValue(token + 1);
                    Muls(result, values[chunk], scale0, kWidth);
                    Muls(result[kWidth], values[chunk + kWidth], scale1, kWidth);
                    PipeBarrier<PIPE_V>();
                    Add(result, values, result, chunk);
                } else {
                    Add(result, values, values[chunk], chunk);
                }
                outputQ.EnQue(result);
                inputQ.FreeTensor(values);
                result = outputQ.DeQue<float16_t>();
                DataCopy(c[i], result, chunk);
                // 同一份 UB 结果写入对端可读的共享源和本地累加目标。
                if constexpr (kTp2GetAdd) DataCopy(seed[i], result, chunk);
                outputQ.FreeTensor(result);
            }
            if (phase) continue;
            PipeBarrier<PIPE_ALL>();
            flush(own + sendOff + offset);
            if constexpr (kTp2GetAdd) flush(y + offset);
            const uint64_t stamp = epoch * kCores + p + 1;
            if (core != owner) {
                publish(progress + core * kFlagSlotBytes, stamp);
                continue;
            }
            for (uint32_t other = 0; other < kCores; ++other) {
                if (other == core) continue;
                wait_value(progress + other * kFlagSlotBytes, SMEM_SHM_CMP_GE, stamp,
                           waitCtx, ProtocolError::SchedLoopTimeout);
            }
            const uint64_t flag = flags + owner * kFlagSlotBytes;
            auto mark = reinterpret_cast<__gm__ uint64_t*>(peer + flag);
            check(smem_shm_sdma_signal_set_nbi_at(ctx, mark, epoch), status, ProtocolError::SignalMarkFail);
            wait_value(own + flag, SMEM_SHM_CMP_EQ, epoch, waitCtx, ProtocolError::GdoneWaitTimeout);
            const uint32_t from = kCores * begin * chunkBytes;
            check(get_packet(ctx, peer + sendOff + from, y + from,
                             (kCores * (end - begin) + extra) * chunkBytes, kTp2GetAdd),
                  status, ProtocolError::SignalDataFail);
        }
    }
    if (kTp2GetAdd && kCores - 1 - core < parts) {
        check(smem_shm_sdma_quiet_at(ctx), status, ProtocolError::QuietFail);
    }
    PipeBarrier<PIPE_ALL>();
}
}  // namespace memfabric_fused_ops
