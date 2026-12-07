#include "kernel_operator.h"
#include "smem_shm_aicore_base_sdma.h"

extern "C" __global__ __aicore__ void threadedSdma(GM_ADDR base, GM_ADDR result,
    uint64_t symmetricSize, uint64_t physicalSize, uint32_t rank, uint32_t rounds)
{
    auto *pool = reinterpret_cast<__gm__ uint8_t *>(base);
    smem_shm_sdma_ctx_t ctx;
    ctx.symm = symmetricSize;
    ctx.phys = physicalSize;
    ctx.rank = rank;
    ctx.rankSize = 2;
    ctx.block = AscendC::GetBlockIdx();
    ctx.producerMask = 1;
    ctx.res = pool + rank * symmetricSize + physicalSize - SMEM_SHM_SDMA_RESERVED;
    auto *own = pool + rank * symmetricSize;
    auto *peer = pool + (1 - rank) * symmetricSize;
    auto *flag = reinterpret_cast<__gm__ uint64_t *>(peer + 24576);
    bool ok = true;
    for (uint32_t i = 1; i <= rounds && ok; ++i) {
        ok = smem_shm_sdma_put_signal_nbi_at(ctx, own, peer + 8192, 256, flag, i) &&
             smem_shm_sdma_get_nbi_at(ctx, peer, own + 16384, 256) &&
             smem_shm_sdma_quiet_at(ctx);
    }
    auto *status = reinterpret_cast<__gm__ uint32_t *>(result);
    status[0] = ok ? 0x5d0a1234U : 0xdead0001U;
    status[1] = rank;
}
