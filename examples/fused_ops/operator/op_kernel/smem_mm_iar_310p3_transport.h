#ifndef SMEM_MM_IAR310P3_TRANSPORT_H
#define SMEM_MM_IAR310P3_TRANSPORT_H

#include "kernel_operator.h"
#include "smem_mm_iar_310p3_protocol.h"
#include "smem_shm_aicore_base_sdma.h"

namespace iar310p3_kernel {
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

}  // namespace iar310p3_kernel
#endif
