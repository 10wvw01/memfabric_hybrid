# 310P Host 与对端设备内存的直接拷贝诊断

设备组合使用 TP2 同卡两个不同 die，或 TP4 两张卡且每张卡两个 die 全部参与。
进程启动后查询物理设备编号并检查拓扑，每个 rank 分配 64 MiB 的 SDMA 设备池。
Host 端分别使用 `aclrtMallocHost` 分配的 pinned 内存和普通 `std::vector` 内存。

每轮按不同偏移选择对端 rank，遍历所有有向 rank 对。
写入数据包含发送 rank、轮次和位置；目标 rank 从自己的设备池读回并检查。
读回场景直接与目标 rank 的数据比较，并检查所有 rank 的设备内容保持预期。
Host 和 Device 数据区间前后各留 64 字节，用于检测越界写入。

直接 ACL 路径从 BM 取得导入后的设备地址，分别调用同步拷贝、异步拷贝后等待、
四次异步提交后统一等待。BM 路径覆盖单次、四项批量、异步提交后调用
`smem_bm_wait` 和指定外部流四种方式。设置 `SMEM_BM_FLAG_USE_EXTERNAL_STREAM` 并传入流时，
BM 先等待流中已有任务完成，再同步执行拷贝。诊断程序保留返回后的显式流同步。
BM 同步单项和 pinned 批量项直接调用 `aclrtMemcpy`，普通 Host 批量项在同一流上提交并统一等待。
BM 显式异步请求使用 HAL 句柄。跨卡 pinned 路径同样直接拷贝，避开发起端 ACL 流的异步拷贝。
每个结果包含校验所在 rank、数据来源 peer、同卡关系、Host 类型、入口和校验错误数。
H2RD 校验 peer 写入本 rank 设备池的数据，RD2H 校验本 rank 从 peer 读回的数据。
数据不一致时收集本组剩余组合，再汇总失败结果。
进程失败、超时、数据不一致、结果缺失或重复均返回非零。

## 构建与运行

先在仓库根目录通过构建 wrapper 生成 MemFabric：

```bash
bash script/build_and_pack_run.sh --build_python OFF --build_test ON
cmake -S test/integration/bm/310p_host_direct -B build/310p-host-direct -DMF_OUTPUT="$PWD/output"
cmake --build build/310p-host-direct -j4
export LD_LIBRARY_PATH="$PWD/output/smem/lib64:$PWD/output/hybm/lib64:$ASCEND_HOME_PATH/lib64:$LD_LIBRARY_PATH"
python3 test/integration/bm/310p_host_direct/run.py \
    --binary build/310p-host-direct/host_direct --devices 6 7 \
    --log-dir /workspace/my-logs-dir/memfabric_hybrid/310p-host-direct-tp2
python3 test/integration/bm/310p_host_direct/run.py \
    --binary build/310p-host-direct/host_direct --devices 4 5 6 7 \
    --log-dir /workspace/my-logs-dir/memfabric_hybrid/310p-host-direct-tp4
```

默认使用 2 MiB、16 MiB，每种组合执行两轮。
`--backend acl` 运行直接 ACL 诊断，`--backend bm` 运行 BM 接口，默认同时运行。
可用 `--modes acl-async bm-async` 指定入口。
日志目录需使用新的目录，保留每个 rank 的输出、启动命令和完整结果。

## TP2 普通设备 DDR 回退

构建已有的分配失败注入库，将 64 MiB P2P_DDR 分配置为内存不足，
随后检查各 rank 确实分配普通设备 DDR：

```bash
cmake -S test/integration/bm/310p_pool_fallback -B build/310p-pool-fallback -DMF_OUTPUT="$PWD/output"
cmake --build build/310p-pool-fallback -j4
python3 test/integration/bm/310p_host_direct/run.py \
    --binary build/310p-host-direct/host_direct --devices 6 7 \
    --injector build/310p-pool-fallback/libp2p_oom_injector.so \
    --log-dir /workspace/my-logs-dir/memfabric_hybrid/310p-host-direct-tp2-ddr
```
