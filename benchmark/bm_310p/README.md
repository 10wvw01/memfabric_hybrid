# 310P 2-rank BM 带宽测试

使用两个独立实体创建 SDMA 设备池和 HOST_SHM 共享 DRAM 池，覆盖十个拷贝方向。
同卡测试使用 Duo 卡的两个 die，跨卡测试使用两张卡上的设备。
跨卡设备池要求各 rank 使用 P2P_DDR；普通设备 DDR 回退和旧共享描述符限于同卡共享。

## 构建

在仓库根目录加载 CANN 环境后执行：

```bash
bash script/build_and_pack_run.sh --build_python OFF --build_test ON
export LD_LIBRARY_PATH="$PWD/output/smem/lib64:$PWD/output/hybm/lib64:$PWD/output/acc_links/lib64:$LD_LIBRARY_PATH"
```

## 运行

确认两个设备空闲，且 `/dev/shm` 至少有 32MiB 可用空间。
rank i 使用 `-d+i` 对应的设备；以下命令使用同卡 dev4/dev5，跨卡可选择 dev3/dev4。

```bash
output/smem/bin/bm_perf_benchmark_310p -bw -t all -s 16777216 -cc 100 -bs 1 \
  -d 4 -ws 2 -lrs 2 -hbm-size 268435456 -dram-size 16777216 \
  -hm pinned -ip tcp://127.0.0.1:28620
```

`-t` 支持 `h2d/d2h/h2rd/h2rh/d2rd/d2rh/rh2d/rh2h/rd2d/rd2h/all`。

## 本地 Host 缓冲区的分配方式

`-hm pinned|pageable` 控制每个 rank 的本地 Host 缓冲区，默认使用 pinned。

| 配置 | 分配方式 | 内存用途 |
|---|---|---|
| `pinned` | `aclrtMallocHost` | ACL 分配的固定页 Host 缓冲区 |
| `pageable` | `posix_memalign`，4096 字节对齐 | 普通 Host 缓冲区 |

以下以当前 rank 为 i、另一个 rank 为 j，列出十个方向的实际内存端点：

| 方向 | 源 → 目的 | `-hm` 影响的端点 |
|---|---|---|
| H2D | rank i 本地 Host 缓冲区 → rank i 设备池 | 源 |
| D2H | rank i 本地设备缓冲区 → rank i HOST_SHM 池 | 两端分配保持相同 |
| H2RD | rank i 本地 Host 缓冲区 → rank j 设备池 | 源 |
| H2RH | rank i 本地 Host 缓冲区 → rank j HOST_SHM 池 | 源 |
| D2RD | rank i 本地设备缓冲区 → rank j 设备池 | 两端分配保持相同 |
| D2RH | rank i 本地设备缓冲区 → rank j HOST_SHM 池 | 两端分配保持相同 |
| RH2D | rank j HOST_SHM 池 → rank i 本地设备缓冲区 | 两端分配保持相同 |
| RH2H | rank j HOST_SHM 池 → rank i 本地 Host 缓冲区 | 目的 |
| RD2D | rank j 设备池 → rank i 本地设备缓冲区 | 两端分配保持相同 |
| RD2H | rank j 设备池 → rank i 本地 Host 缓冲区 | 目的 |

R 表示另一个 rank；本测试的两个 rank 位于同一节点，可以使用同卡的两个 die 或两张卡上的设备。
当前 310P 设备池共享路径要求各 rank 位于同一主机。
D2RD、RD2D 的两端都是设备内存，输出的 `host_mem` 记录整轮 Host 配置。

## 310P Host 内存识别与拷贝方向

310P 的 pinned Host 虚拟地址可能位于 SVM 统一地址窗口内。
当前实现通过 [`drvMemGetAttribute`](../../src/hybm/csrc/mm/hybm_va_manager.cpp)
查询实际内存类型，并按照源、目的内存的用途选择 copyType。

| 本地缓冲区与池之间的方向 | benchmark 使用的 copyType |
|---|---|
| 本地 Host → 设备池或 HOST_SHM 池 | `SMEMB_COPY_H2G` |
| 设备池或 HOST_SHM 池 → 本地 Host | `SMEMB_COPY_G2H` |
| 本地设备 → 设备池或 HOST_SHM 池 | `SMEMB_COPY_L2G` |
| 设备池或 HOST_SHM 池 → 本地设备 | `SMEMB_COPY_G2L` |

pinned 和 pageable 使用相同的 Host copyType，目标 rank 通过池地址确定。
设备池路径由 [`HostDataOpAclMemcpy`](../../src/hybm/csrc/data_operation/host/hybm_data_op_acl_memcpy.cpp)
执行，HOST_SHM 池使用独立的共享内存算子。
在本次 310P/CANN 9.1.0 环境中，pinned Host 与导入的对端设备映射直接拷贝出现数据错误；
当前路径复用普通 Host 缓冲区中转，再按 H2D 或 D2H 方向提交 ACL 拷贝并等待完成。
中转仅用于满足该条件的对端设备访问，H2RD、RD2H 的测量包含中转耗时。

## 计时与重复采集

每个方向固定预热 5 次，随后用 CPU 单调时钟计量 `-cc` 次拷贝，各 rank 独立计时。
每批拷贝等待完成，初始化、预热、校验和 rank 屏障在计时范围外；带宽按有效载荷计算，单位 GB/s。
pinned Host 访问对端设备映射时使用普通 Host 缓冲区中转，中转耗时计入测量。
拷贝失败、结果缺失或数据校验失败时程序返回非零；子进程失败后会终止本次测试的其余子进程。

固定采集脚本每次覆盖 2MiB、16MiB 和 pinned、pageable，每项运行三轮。
设备池固定为 256MiB/rank，共享 DRAM 池固定为 16MiB/rank，每轮测量 100 次。
脚本使用 coreutils 的 `timeout` 限制单轮运行时间，保存实际命令、原始日志和退出码。
同卡和跨卡测试应依次运行：

```bash
python3 benchmark/bm_310p/run_perf.py --binary output/smem/bin/bm_perf_benchmark_310p \
  --device-start 4 --log-dir /workspace/my-logs-dir/memfabric_hybrid/bm-same-card
python3 benchmark/bm_310p/run_perf.py --binary output/smem/bin/bm_perf_benchmark_310p \
  --device-start 3 --log-dir /workspace/my-logs-dir/memfabric_hybrid/bm-cross-card
```

## 本次实测带宽（2026-12-01）

硬件为 Atlas 300I Duo（Ascend310P3），运行环境为 CANN 9.1.0。
同卡使用 dev4/dev5，分别对应 rank 0/rank 1；跨卡使用 dev3/dev4，分别对应 rank 0/rank 1。
两个 rank 位于同一节点，并发执行同一方向。
使用 `run_perf.py` 的固定矩阵：2MiB、16MiB，pinned、pageable，各三轮；
每个 rank 的设备池为 256MiB，HOST_SHM 池为 16MiB，batch=1，预热 5 次后测量 100 次。

下表单位为 **GB/s**，每格为 **rank 0 / rank 1 各自三轮带宽的中位数**，保留三位小数。
数据取自每轮日志的 `BW(GB/s)` 列，两个 rank 分别统计；
带宽按 `copy_size × batch_size × copy_count / total_time_us / 1000` 计算。
D2D 对应 D2RD 和 RD2D，分别表示向对端设备写入和从对端设备读取。
两种 Host 配置下分别运行全部方向，D2H 和 D2D 的两端分配保持相同。

原始日志目录为测试环境中的
`/workspace/my-logs-dir/memfabric_hybrid/bm-2rank-tighten-20261201/perf-same-card`
和同级的 `perf-cross-card`。

### 2MiB 数据块

| 方向 | 同卡 pinned | 同卡 pageable | 跨卡 pinned | 跨卡 pageable |
|---|---|---|---|---|
| H2D | 3.757 / 3.752 | 4.022 / 3.938 | 4.395 / 4.456 | 6.103 / 4.135 |
| D2H | 3.948 / 3.953 | 3.771 / 3.776 | 6.485 / 4.029 | 6.488 / 4.074 |
| H2RD | 3.091 / 3.092 | 3.567 / 3.564 | 3.485 / 4.628 | 4.151 / 6.094 |
| H2RH | 26.326 / 24.664 | 22.511 / 24.298 | 21.426 / 21.461 | 27.547 / 28.218 |
| D2RD | 9.910 / 9.920 | 9.907 / 9.907 | 8.377 / 8.497 | 8.441 / 8.484 |
| D2RH | 3.941 / 3.941 | 3.957 / 3.960 | 6.467 / 4.046 | 6.495 / 4.111 |
| RH2D | 4.025 / 4.033 | 4.041 / 4.041 | 6.161 / 4.166 | 6.216 / 4.148 |
| RH2H | 23.888 / 23.740 | 23.780 / 22.768 | 23.250 / 23.168 | 26.333 / 26.396 |
| RD2D | 10.309 / 10.309 | 10.284 / 10.273 | 1.191 / 7.432 | 1.184 / 7.488 |
| RD2H | 0.754 / 0.754 | 3.784 / 3.772 | 0.756 / 1.581 | 4.072 / 6.343 |

### 16MiB 数据块

| 方向 | 同卡 pinned | 同卡 pageable | 跨卡 pinned | 跨卡 pageable |
|---|---|---|---|---|
| H2D | 6.535 / 6.532 | 6.594 / 6.593 | 9.692 / 9.914 | 13.286 / 12.742 |
| D2H | 3.848 / 3.841 | 3.866 / 3.868 | 8.657 / 5.225 | 8.660 / 5.264 |
| H2RD | 5.795 / 5.824 | 6.617 / 6.618 | 6.745 / 6.522 | 13.639 / 13.251 |
| H2RH | 16.206 / 16.175 | 15.489 / 15.780 | 14.649 / 14.543 | 13.925 / 13.983 |
| D2RD | 15.355 / 15.356 | 15.353 / 15.350 | 12.143 / 12.150 | 12.149 / 12.147 |
| D2RH | 3.840 / 3.840 | 3.949 / 3.936 | 8.663 / 5.243 | 8.641 / 5.219 |
| RH2D | 3.904 / 3.915 | 3.943 / 3.948 | 8.664 / 5.195 | 8.692 / 5.264 |
| RH2H | 16.062 / 16.051 | 15.370 / 15.678 | 16.132 / 16.269 | 13.990 / 14.005 |
| RD2D | 16.353 / 16.354 | 16.352 / 16.345 | 1.249 / 10.560 | 1.248 / 10.593 |
| RD2H | 2.343 / 2.343 | 6.588 / 6.589 | 2.364 / 4.371 | 12.570 / 17.011 |

## 310P 专用测试与通用 BM 测试的配置区别

以下对比当前仓库的 [`benchmark/bm`](../bm/band_width_calculator.cpp)
与 [`benchmark/bm_310p`](band_width_calculator.cpp)：

| 项目 | 通用版 `bm_perf_benchmark` | 310P 版 `bm_perf_benchmark_310p` |
|---|---|---|
| 建池方式 | 一个实体同时创建 Host 池和设备池 | 两个独立实体，分别创建设备池和 HOST_SHM 池 |
| 数据操作类型 | 通过必填的 `-ot` 选择 SDMA、RDMA、URMA 等后端 | 固定为设备池 SDMA、Host 池 HOST_SHM |
| 每 rank 池大小 | 两种池均按 `copySize × batchSize` 向上对齐到 2MiB | `-hbm-size`、`-dram-size` 分别配置，默认各 2GiB，要求 2MiB 对齐 |
| 本地 Host 缓冲区 | 使用 `posix_memalign` | `-hm` 选择 pinned 或 pageable，默认 pinned |
| 设备拓扑 | 根据后端、硬件和部署选择同节点或跨节点 | 当前测试覆盖单节点 2-rank 同卡双 die 和跨卡，跨卡设备池要求 P2P_DDR |

输出中的 `HBM` 表示设备池类别；310P 设备池实际分配的是 P2P_DDR 或普通设备 DDR。
