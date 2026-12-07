# SHMEM 性能基准

310P SHMEM 接口性能与归约对比的基准集合。三个子目录覆盖不同维度：

- [`collective/`](collective/README.md)：GM 归约组合场景测试与共享辅助代码
- [`allreduce/`](allreduce/README.md)：TP=2 SHMEM 与 HCCL AllReduce 对比性能
- [`api/`](api/README.md)：单 AICore SHMEM 独立接口（78 组）性能测试

各子目录均有独立的 `main.asc`、`run.sh` 和 `PERFORMANCE_DETAILS.md`，编译与运行步骤见各 README。
