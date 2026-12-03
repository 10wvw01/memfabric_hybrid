# 310P TP2／TP4 内存拷贝矩阵

本目录分别测量独立缓冲区与 BM 内存池之间的带宽和同步调用时延。在单节点启动两个或四个 rank，每个 rank 绑定一个逻辑 Device。TP2 使用同一物理卡的两个不同 die；TP4 使用两张完整物理卡，每张卡的两个 die 全部参与。启动时查询物理设备号验证拓扑，设备可见性重映射后仍按物理编号检查。

## 内存对象与接口选择

| CSV 名称 | 分配与访问方式 | 是否属于 BM 内存池 |
| --- | --- | --- |
| HOST_PINNED | `aclrtMallocHost` 分配，本进程拥有 | 否 |
| HOST_PAGEABLE | `posix_memalign` 分配的普通 Host 内存，本进程拥有 | 否 |
| HOST_POOL | 独立 HOST_SHM 实体，通过 BM 交换的共享内存映射 | 是 |
| DEVICE_BUFFER | `aclrtMalloc` 独立分配，本进程拥有 | 否 |
| DEVICE_POOL | 独立 SDMA 实体，通过 BM 交换的 Device 池映射 | 是 |

Host 池与 Device 池是两个 BM 实体。Host 池的 GVA 本身就是当前进程内可访问的共享内存地址；Device 池通过 `smem_bm_gva_to_va` 获取当前进程可访问的 Device 地址。

每个对象分配独立的源区和目的区：源区从偏移 0 开始，目的区从偏移 `max(bandwidth_bytes, latency_bytes)` 开始。同类对象之间也会发生实际的数据拷贝。所有对象和映射在测量前建立，计时阶段复用地址。

| 源 → 目的 | Host 缓冲区 | Host 池 | Device 缓冲区 | Device 池 |
| --- | --- | --- | --- | --- |
| Host 缓冲区 | ACL_CONTROL / H2H | BM / H2G | ACL_CONTROL / H2D | BM / H2G |
| Host 池 | BM / G2H | BM / G2G | BM / G2L | BM / H2G 或 G2H |
| Device 缓冲区 | ACL_CONTROL / D2H | BM / L2G | ACL_CONTROL / D2D | BM / L2G |
| Device 池 | BM / G2H | BM / L2G 或 G2L | BM / G2L | BM / G2G |

表中的 Host 缓冲区分别展开为 pinned 与 pageable，两者都有完整的有向组合。纯缓冲区之间调用 `aclrtMemcpy`，CSV 的 `api` 标记为 `ACL_CONTROL`；涉及池的组合调用 `smem_bm_copy`，标记为 `BM`。BM 调用失败会记录错误并让程序返回非零。

同类池之间使用所属实体的 G2G。跨 Host/Device 实体的池间拷贝，根据访问方向，选择一端的 GVA 与另一端的本地 VA：写入目的池使用 H2G/L2G，读取源池使用 G2H/G2L。这里的“本地 VA”仍属于对应的池，CSV 的 `source_pool`、`destination_pool` 保留这一归属。

310P 的 pinned Host 地址具有 SVM 属性。BM 内部实际使用的 ACL copy kind，以及可能发生的 Host 中转，由所加载的 MemFabric 与 CANN 实现决定。测量包含完整 BM 调用内部的这些开销；初始化、校验使用的普通 Host 临时数据放在计时外。

## rank 范围与执行路径

每个 rank 顺序执行下列场景，所有 rank 同时测量同一个组合：

| scope | 路径 | 每 rank 数量 |
| --- | --- | --- |
| local | rank r 的五类对象 → rank r 的五类对象 | 25 |
| peer-write | rank r 的五类对象 → rank `(r+1)%rank_count` 的 Host 池或 Device 池 | 10 |
| peer-read | rank `(r+1)%rank_count` 的 Host 池或 Device 池 → rank r 的五类对象 | 10 |

默认每个 rank 输出 45 行；TP2 共 90 行，其中 18 行为 ACL 对照、72 行为 BM；TP4 共 180 行，其中 36 行为 ACL 对照、144 行为 BM。池间跨 rank 组合分别测量主动写入和主动读取。纯缓冲区对照在各 rank 内部执行；跨 rank 访问对象为已经交换、映射的池。

例如：

- `peer-write, HOST_PINNED → DEVICE_POOL`：rank r 的 pinned Host 缓冲区 → rank `(r+1)%rank_count` 的 Device **池**，BM H2G。
- `peer-read, DEVICE_POOL → HOST_PAGEABLE`：rank `(r+1)%rank_count` 的 Device **池** → rank r 的普通 Host 缓冲区，BM G2H。
- `peer-write, HOST_POOL → DEVICE_POOL`：rank r 的 Host **池**映射 → rank `(r+1)%rank_count` 的 Device **池**，BM H2G。
- `local, HOST_PAGEABLE → DEVICE_BUFFER`：rank r 的普通 Host 缓冲区 → rank r 的独立 Device 缓冲区，ACL H2D 对照。

## 测量与数据校验

每个组合先测大块带宽，再测小块时延，默认分别为 2 MiB 和 4 KiB。每个阶段先把目的区填为预期数据的按位取反值，所有 rank 同步后预热，预热全部完成后通过屏障再进入计时；所有 rank 结束计时后通过屏障，再完整读回目的区并比较数据。各阶段的错误在屏障后统一检查，任一 rank 失败时，全部 rank 跳过后续阶段并完成同步退出。源数据同时包含对象类型与 rank 的差异，可检出错读其他对象或其他 rank 的问题。

带宽为 `字节数 × 次数 / 总耗时`，单位 GB/s，按十进制计算。时延为每次同步拷贝调用的耗时，单位微秒，输出平均值、p50、p99。各 rank 分别报告结果；统计包含调用方 CPU 与库内部的同步开销。

带宽默认循环 100 次，时延默认循环 1000 次，两个阶段分别预热 10 次。分配、映射、目的区填充、屏障与数据校验均在计时外。运行脚本默认重复三轮，`summary.csv` 对每个 rank、每个组合的各项指标分别取三轮中位数；其中 p99 列表示三轮 p99 的中位数。

Host 校验使用 CPU 访问；Device 校验使用计时外的分块 ACL 读回。任一拷贝返回错误、数据不一致或初始化失败，程序返回非零；运行脚本还会检查用例完整性、API 标签、对象归属、字节数和有效指标。超时会终止本轮启动的进程组，保留运行日志。

## 构建与运行

需要 310P、CANN 环境和已构建的 MemFabric 动态库。运行库使用已合并 [PR97](https://gitcode.com/GDD_ESCC/memfabric_hybrid/pull/97) 的拓扑校验与 Host 中转实现。

在仓库根目录加载实际安装的 CANN 环境，使用已有 `output` 构建：

```bash
cmake -S benchmark/memory_copy_310p -B build/memory_copy_310p \
  -DCMAKE_BUILD_TYPE=Release -DMF_OUTPUT="$PWD/output"
cmake --build build/memory_copy_310p -j8

export LD_LIBRARY_PATH="$PWD/output/smem/lib64:$PWD/output/hybm/lib64:$PWD/output/acc_links/lib64:$LD_LIBRARY_PATH"
python3 benchmark/memory_copy_310p/run_matrix.py \
  --binary build/memory_copy_310p/memory_copy_benchmark_310p \
  --devices 0,1 --output /workspace/my-logs-dir/memfabric_hybrid/memory-copy-tp2 \
  --bandwidth-bytes 2097152 --latency-bytes 4096 --repeats 3
```

TP4 使用相同程序，例如：

```bash
python3 benchmark/memory_copy_310p/run_matrix.py \
  --binary output/smem/bin/memory_copy_benchmark_310p \
  --devices 0,1,2,3 --output /workspace/my-logs-dir/memfabric_hybrid/memory-copy-tp4 \
  --bandwidth-bytes 16777216 --latency-bytes 4096 --repeats 3
```

顶层构建打开 `BUILD_TEST=ON` 时也会生成 `memory_copy_benchmark_310p`。独立构建通过 `MF_OUTPUT` 指定运行库目录，方便比较不同运行库。

用 `--devices` 指定两个或四个逻辑 Device，例如 TP2 使用 `0,1`，TP4 使用 `0,1,2,3`；运行前确认实际硬件拓扑和占用情况。TP4 的对端为 `(rank+1)%4`，自然设备顺序下覆盖 0→1、2→3 同卡访问及 1→2、3→0 跨卡访问；纯缓冲区对照在各 rank 本地执行。

`--scope local|peer|both` 控制范围。可分别设置 `--bandwidth-iterations`、`--latency-iterations`、`--warmup`；`--endpoint tcp://127.0.0.1:<port>` 选择本机空闲协调端口；脚本的 `--timeout` 单位为秒，默认 900。使用 `--help` 查看参数。

输出目录要求尚未存在。每轮包含每个 rank 的 CSV 和 `run.log`，汇总在顶层的 `summary.csv`。CSV 同时保留两端的对象类型、rank、是否为池、实际调用 API、BM 操作类型、块大小与迭代次数，可据此还原每条性能数据的执行路径。

Host 池每个 rank 预留向上对齐到 2 MiB 的双区容量；Device 池每 rank 至少 64 MiB。使用 16 MiB 带宽块时，TP2 的 Host 池合计需要至少 64 MiB、TP4 需要至少 128 MiB 的共享内存，需为容器共享内存额外保留余量。各轮依次运行，避免与其他使用相同共享内存命名的 BM 测试并行。
