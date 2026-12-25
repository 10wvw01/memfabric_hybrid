#include "kernel_operator.h"
#include "smem_mm_iar_310p3_pipeline.h"

extern "C" __global__ __aicore__ void smem_mm_iar310p3(GM_ADDR x, GM_ADDR w, GM_ADDR y,
                                                      GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AICORE);
    REGISTER_TILING_DEFAULT(SmemMmIar310p3TilingData);
    GET_TILING_DATA(tilingData, tiling);
#ifdef __DAV_CUBE__
    iar310p3_kernel::fused_matmul(tilingData, x, w, y);
#endif
}
