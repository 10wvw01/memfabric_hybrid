#include "memfabric_moe_all_reduce_tiling.h"
#include "memfabric_matmul_all_reduce_pipeline.h"

#include "moe_grouped.h"

namespace memfabric_fused_ops {
template <bool Prepared, uint32_t groupSize = 2>
__aicore__ inline void reduce_tail(const MemfabricMoeAllReduceTilingData& td, GM_ADDR x, GM_ADDR w,
                                   GM_ADDR gatePtr, GM_ADDR y)
{
    constexpr uint32_t chunk = 4096;
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t parts = td.parts;
    GlobalTensor<float16_t> gate;
    if constexpr (!Prepared) {
        flush(gatePtr);
        gate.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>(gatePtr), td.rows);
    }
    const uint32_t chunksPerCore = td.rows * kWidth / kCores / chunk;
    const uint64_t base = uint64_t{core} * chunksPerCore * chunk * sizeof(float16_t);
    auto pool = reinterpret_cast<__gm__ uint8_t*>(td.gva);
    auto own = pool + td.symm * td.rank;
    auto peer = pool + td.symm * (1 - td.rank);
    auto status = reinterpret_cast<__gm__ uint8_t*>(td.status);
    const uint64_t epoch = next_epoch(own + kTailEpoch + core * kFlagSlotBytes);
    const WaitContext waitCtx{own, status, epoch, td.waitWindows, true};
    const uint64_t bank = kTailBase + (epoch & 1) * kDataBytes + base;
    const uint64_t control = kTailFlag + ((epoch & 1) * kCores + core) * kFlagSlotBytes;
    auto ctx = smem_shm_sdma_ctx(pool);
    check(parts >= 1 && parts <= 8 && parts <= chunksPerCore, status, ProtocolError::SignalDataFail);
    TPipe pipe;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, 2> copyQ;
    if constexpr (Prepared) pipe.InitBuffer(copyQ, 2, chunk * sizeof(float16_t));
    TQue<TPosition::VECIN, 2> inputQ;
    TQue<TPosition::VECOUT, 2> outputQ;
    pipe.InitBuffer(inputQ, 2, 2 * chunk * sizeof(float16_t));
    pipe.InitBuffer(outputQ, 2, chunk * sizeof(float16_t));
    // A single worker stream orders this scratch region after projection
    // reads. quiet_at protects it from the next projection until SDMA finishes.
    auto tmp = own + kInlineRecvOff + base;
    for (uint32_t phase = 0; phase < 2; ++phase) {
        for (uint32_t p = 0; p < parts; ++p) {
            const uint32_t begin = p * chunksPerCore / parts;
            const uint32_t limit = (p + 1) * chunksPerCore / parts;
            const uint32_t len = (limit - begin) * chunk;
            const uint64_t off = uint64_t{begin} * chunk * sizeof(float16_t);
            const uint64_t flag = control + p * sizeof(uint64_t);
            if (phase == 1) {
                wait_value(own + flag, SMEM_SHM_CMP_EQ, epoch, waitCtx, ProtocolError::GdoneWaitTimeout);
                flush(own + bank + off);
            }
            GlobalTensor<float16_t> a, b, c;
            a.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>((phase == 0 ? x + base : tmp) + off), len);
            b.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>((phase == 0 ? w + base : own + bank) + off), len);
            c.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>((phase == 0 ? tmp : y + base) + off), len);
            const uint32_t tokenBase = (core * chunksPerCore + begin) * 2;
            for (uint32_t i = 0; i < len; i += chunk) {
                if constexpr (Prepared) {
                    // The independent AllReduce reads a completed local tensor.
                    // Stage it into the same registered send buffer as the fused path.
                    if (!phase) {
                        auto packet = copyQ.AllocTensor<float16_t>();
                        DataCopy(packet, a[i], chunk);
                        copyQ.EnQue(packet);
                        packet = copyQ.DeQue<float16_t>();
                        DataCopy(c[i], packet, chunk);
                        copyQ.FreeTensor(packet);
                        continue;
                    }
                }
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
                outputQ.FreeTensor(result);
            }
            PipeBarrier<PIPE_ALL>();
            if (!phase) {
                flush(tmp + off);
                auto mark = reinterpret_cast<__gm__ uint64_t*>(peer + flag);
                check(smem_shm_sdma_put_signal_nbi_at(ctx, tmp + off, peer + bank + off,
                                                     len * sizeof(float16_t), mark, epoch),
                    status, ProtocolError::SignalDataFail);
            }
        }
    }
    check(smem_shm_sdma_quiet_at(ctx), status, ProtocolError::QuietFail);
    PipeBarrier<PIPE_ALL>();
}
}

extern "C" __global__ __aicore__ void memfabric_moe_all_reduce(GM_ADDR routed, GM_ADDR shared, GM_ADDR gate,
                                                        GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AICORE);
    REGISTER_TILING_DEFAULT(MemfabricMoeAllReduceTilingData);
    GET_TILING_DATA(td, tiling);
#ifdef __DAV_CUBE__
    if (td.prepared) {
        memfabric_fused_ops::reduce_tail<true>(td, routed, shared, gate, y);
    } else {
        memfabric_fused_ops::grouped_moe(td, routed, shared, gate, y);
    }
#endif
}
