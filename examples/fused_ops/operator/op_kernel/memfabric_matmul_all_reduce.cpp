#include "kernel_operator.h"
#include "memfabric_matmul_all_reduce_pipeline.h"

extern "C" __global__ __aicore__ void memfabric_matmul_all_reduce(GM_ADDR x, GM_ADDR w, GM_ADDR y,
                                                      GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AICORE);
    REGISTER_TILING_DEFAULT(MemfabricMatmulAllReduceTilingData);
    GET_TILING_DATA(tilingData, tiling);
#ifdef __DAV_CUBE__
    memfabric_fused_ops::fused_matmul(tilingData, x, w, y);
#endif
}
