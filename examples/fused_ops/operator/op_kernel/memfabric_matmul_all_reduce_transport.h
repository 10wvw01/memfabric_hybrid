#ifndef MEMFABRIC_MATMUL_ALL_REDUCE_TRANSPORT_H
#define MEMFABRIC_MATMUL_ALL_REDUCE_TRANSPORT_H

#include "kernel_operator.h"
#include "memfabric_matmul_all_reduce_protocol.h"
#include "smem_shm_aicore_base_sdma.h"

namespace memfabric_fused_ops {
using namespace AscendC;

// Cube 写入共享区后维护缓存，使本核通知与 SDMA 数据保持可见顺序。
__aicore__ inline void flush(__gm__ uint8_t* valid)
{
    GlobalTensor<int32_t> fence;
    fence.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(valid), 16);
    DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE>(fence);
}

__aicore__ inline void check(bool ok, __gm__ uint8_t* status, ProtocolError code)
{
    if (ok) return;
    *reinterpret_cast<__gm__ volatile uint64_t*>(status) = static_cast<uint64_t>(code);
    flush(status);
    Trap();
}

}  // namespace memfabric_fused_ops
#endif
