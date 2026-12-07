# SHMEM 组合场景测试与共享辅助代码

> **硬件限定**：仅 Ascend 310P3 可运行。GM 归约组合场景测试，
> 其他 NPU 无此 AICore+AICPU SDMA 编排路径。

| 内容 | 代码 | 数据 |
|---|---|---|
| GM归约及结果消费组合场景 | [gm_collective_demo](gm_collective_demo/main.asc) | [性能细节](PERFORMANCE_DETAILS.md) |
| 通知和缓存辅助代码 | [sdma_ready.h](sdma_ready.h) | 由AllReduce及GM场景调用 |

[AllReduce测试与数据](../allreduce/README.md)；[单接口测试与数据](../api/README.md)。
