# bm_perf_benchmark_310p — 310P 同卡与跨卡 2-rank BM 双池带宽测试

基于 `benchmark/bm`（通用版）复制改造，**适用于 Atlas 300I Duo（Ascend310P3）同卡双 die 或跨卡两个设备的 2-rank 场景**：

- **双实体双池**（对齐 `examples/memory_pool/01_basic/07_310p_die_pair_pool`，310P 上单实体双池不可建）：
  - HBM 池：`SMEMB_DATA_OP_SDMA` op 位 → `HybmVmmBasedSegment`（HAL分配、64位NONE共享句柄及本端导入）+ `HostDataOpAclMemcpy` 算子
  - DRAM 池：`SMEMB_DATA_OP_HOST_SHM` → `HybmHostShmSegment`（同节点 POSIX 共享内存）
- 10 个方向按 **目的池类型** 路由实体：HBM 池方向（H2D/H2RD/D2RD/RD2D/RD2H）走 HBM 实体，
  DRAM 池方向（D2H/H2RH/D2RH/RH2D/RH2H）走 DRAM 实体
- HBM 物理分配支持 **MEM_P2P_DDR_TYPE → MEM_DDR_TYPE 自动回退**（310P P2P 分区上限 ~4088MB，见
  `310p-2rank-bm-bw-测试计划.md` F1/F2）

## 前置条件

- 已安装 CANN（`source /usr/local/Ascend/cann-xxx/set_env.sh`）
- 已安装 memfabric_hybrid（`source /usr/local/memfabric_hybrid/set_env.sh`），或按下方"单独编译"用源码 output 产物
- 两个空闲设备（`npu-smi info` 确认，同卡如 dev4/dev5，跨卡如 dev3/dev4）
- `/dev/shm` 可用空间 ≥ `dram-size × world-size`（DRAM 池为 host 共享内存）

## 编译

在仓库根目录加载 CANN 环境后，使用包装脚本构建核心库和测试程序：

```bash
bash script/build_and_pack_run.sh --build_python OFF --build_test ON
export LD_LIBRARY_PATH="$PWD/output/smem/lib64:$PWD/output/hybm/lib64:$PWD/output/acc_links/lib64:$LD_LIBRARY_PATH"
```

程序位于 `output/smem/bin/bm_perf_benchmark_310p`。

单独编译（需设置 `MEMFABRIC_HYBRID_HOME_PATH` 指向含 `include/` 与 `aarch64-linux/lib64/` 的安装根）：

```bash
cd benchmark/bm_310p
mkdir build && cmake . -B build && make -C build
```

或执行 `bash build_bm_perf_benchmark_310p.sh`；或随 run 包编译
（`bash script/build_and_pack_run.sh --build_test ON ...`）。

## 运行

```bash
./bm_perf_benchmark_310p -bw -t [TYPE] -s [BLOCK_SIZE] -cc [COPY_COUNT] -bs [BATCH_SIZE]
       -d [DEVICE_START] -ws [WORLD_SIZE] -lrs [LOCAL_RANK_SIZE] -ip tcp://<ip>:<port>
       -hbm-size [BYTES] -dram-size [BYTES] -hm [pinned|pageable] -wc [WARMUP_COUNT]
```

- TYPE：`h2d/d2h/h2rd/h2rh/d2rd/d2rh/rh2d/rh2h/rd2d/rd2h/all`（`all` 依次测全部 10 方向）
- 池大小默认各 2GB，要求 2MiB 对齐；`-d` 指定起始设备，rank i 用设备 `-d+i`。
- `-wc` 指定每个方向计时前的预热次数，默认 5；设为 0 可关闭预热。
- `D2RD` 测量本地设备向对端设备池写入，`RD2D` 测量对端设备池向本地设备读取。
- 跨卡设备池要求各 rank 使用 P2P_DDR；普通设备 DDR 回退保持同卡共享限制。
- 跨卡共享要求各 rank 使用带内存共享能力标记的版本。旧描述符可继续用于同卡共享。
- 拷贝失败、校验不一致或结果不完整时，主进程返回非零；某个 rank 失败后会终止本次测试的其他子进程。

示例（dev4/dev5 die 对，2MB 块 × 100 次）：

```bash
./bm_perf_benchmark_310p -bw -t all -s 2097152 -cc 100 -d 4 -ws 2 -lrs 2 -hbm-size 268435456 -dram-size 16777216 -ip tcp://127.0.0.1:28570
```

正确性冒烟（1MB × 10 次，WrongBytes(B) 列应全为 0）：

```bash
./bm_perf_benchmark_310p -bw -t all -s 1048576 -cc 10 -d 4 -ws 2 -lrs 2 -hbm-size 268435456 -dram-size 16777216 -ip tcp://127.0.0.1:28571
```

## 输出

结果表含 `Pool` 列标注该方向执行的实体（HBM/DRAM）：

```text
Type      Pool  NPU        Rank      ...
H2D       HBM   4          0         ...  BW(GB/s) ...  WrongBytes(B) 0
D2H       DRAM  4          0         ...
```

## Host 内存与计时范围

`-hm` 选择本地 Host 缓冲区的分配方式：`pinned` 使用 `aclrtMallocHost`，
`pageable` 使用 `posix_memalign`。同卡和跨卡描述两个 rank 的设备位置。
同卡两个 rank 使用同一张 Duo 卡的两个 die，跨卡两个 rank 分别使用两张卡。

| 方向 | 源与目的 | `-hm` 影响的缓冲区 |
|---|---|---|
| H2D | 本地 Host 缓冲区 → 本 rank 设备池 | 源 Host 缓冲区 |
| D2H | 本地设备缓冲区 → 本 rank 共享 DRAM 池 | 两端分配保持相同 |
| D2RD | 本地设备缓冲区 → 对端设备池 | 两端分配保持相同 |
| RD2D | 对端设备池 → 本地设备缓冲区 | 两端分配保持相同 |
| H2RD | 本地 Host 缓冲区 → 对端设备池 | 源 Host 缓冲区 |
| RD2H | 对端设备池 → 本地 Host 缓冲区 | 目的 Host 缓冲区 |

D2D 结果按设备拓扑和读写方向比较；D2H 的目标为 HOST_SHM 共享 DRAM 池。
输出中的 `host_mem` 记录整轮测试的本地 Host 缓冲区配置。
310P 通过驱动属性识别实际内存类型，Host 缓冲区使用 `H2G/G2H` 指定拷贝方向。
pinned Host 内存与对端设备映射之间的拷贝使用普通 Host 缓冲区中转，计时包含这次中转。
D2D 使用 `aclrtMemcpyAsync`，每批等待 stream 完成；初始化、预热、数据校验及 rank 屏障在计时范围外。
两个 rank 并发执行同一方向，各自使用 CPU 单调时钟计时，复用同一组拷贝地址。
带宽单位为 GB/s，即总传输字节数除以秒数再除以 10^9，每行对应一个 rank。

## 重复采集

在仓库根目录运行脚本，分别选择同卡和跨卡设备。默认每个方向预热 5 次，
测量 100 次，覆盖 2MiB、16MiB 和 pinned、pageable 两种 Host 内存，每项重复三轮。
日志目录需放在项目对应的测试日志目录下。

```bash
python3 benchmark/bm_310p/run_perf.py \
  --binary output/smem/bin/bm_perf_benchmark_310p \
  --device-start 4 --log-dir /workspace/my-logs-dir/memfabric_hybrid/bm-same-card
python3 benchmark/bm_310p/run_perf.py \
  --binary output/smem/bin/bm_perf_benchmark_310p \
  --device-start 3 --log-dir /workspace/my-logs-dir/memfabric_hybrid/bm-cross-card
```

每轮保存原始日志和包含实际命令、退出码、各方向结果的 JSON。
脚本要求每轮具有两个 rank 的全部十个方向且校验通过；超时、非零退出、结果缺失均使脚本返回非零。
并行运行会竞争设备资源和程序使用的同步端口，应逐项运行。

## 与通用版 bm_perf_benchmark 的差异

| 项 | 通用版 | 310P 版 |
|----|--------|---------|
| 实体 | 单实体双池（HBM+DRAM） | 双实体（HBM/DRAM 各一） |
| op 类型 | `-ot` 必填（sdma/rdma/urma/...） | 固定：HBM=SDMA 位，DRAM=HOST_SHM |
| 池大小 | 固定 4GB/4GB | `-hbm-size/-dram-size` 可配（默认 2GB，2M 对齐） |
| 适用 | 910B 等多卡多机 | 310P 同卡或跨卡 2-rank |
