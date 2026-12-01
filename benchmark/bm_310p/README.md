# 310P 单节点 BM 池间带宽测试

参考上游最新 BM 用例，从已经建立的池中取得本地端点。
设备池使用 SDMA 数据操作，经 310P HAL VMM 和 ACL 拷贝执行；Host 池使用 HOST_SHM，为各 rank 建立共享主机内存。
程序接受单节点 2 或 4 个 rank 的配置；本次实机测试使用 2 个 rank。

## 构建

在仓库根目录加载 CANN 环境后执行：

```bash
bash script/build_and_pack_run.sh --build_python OFF --build_test ON
export LD_LIBRARY_PATH="$PWD/output/smem/lib64:$PWD/output/hybm/lib64:$PWD/output/acc_links/lib64:$LD_LIBRARY_PATH"
```

## 运行

rank i 使用 `-d+i` 对应的设备；`-ws` 与 `-lrs` 必须同为 2 或 4，`-rs` 必须为 0。
两个池的每 rank 大小均要求 2MiB 对齐，并覆盖两倍的 `copy_size × batch_size`。
HOST_SHM 池要求可用共享内存容量大于 `rank 数 × dram-size`；16MiB 数据块、2-rank 至少需要 64MiB，并保留运行余量。

以下命令使用同卡 dev2/dev3，跨卡可选择空闲的相邻设备，例如 dev1/dev2：

```bash
output/smem/bin/bm_perf_benchmark_310p -bw -t all -s 16777216 -cc 100 -bs 1 \
  -d 2 -ws 2 -lrs 2 -hbm-size 268435456 -dram-size 33554432 \
  -ip tcp://127.0.0.1:28620
```

`-t` 支持 `h2d/d2h/h2rd/h2rh/d2rd/d2rh/rh2d/rh2h/rd2d/rd2h/all`。
`all` 包含全部十个方向；H2D、D2H 测量同一 rank 的两类池之间的拷贝。

## 池内存的分配与布局

设备池由 `smem_bm_create` 创建，跨卡共享要求各 rank 使用 P2P_DDR；
普通设备 DDR 回退和旧共享描述符限于同卡共享。
Host 池由独立的 HOST_SHM 实体创建，可以通过 CPU 访问其本地映射。

两端地址都来自池：先用 `smem_bm_ptr_by_mem_type` 获取 GVA，
再用 `smem_bm_gva_to_va` 取得本 rank 的本地 Host 或 Device 映射。
每个 rank 的两类池均按以下方式划分，令 `len = copy_size × batch_size`：

```text
池内 [0, len)       源区：建池后填入本 rank 的数据
池内 [len, 2×len)   目的区：接收本机或对端拷贝
```

源区和目的区分离，两个 rank 并发写入时保持各自源数据稳定。
初始化和校验使用的临时 Host 内存位于计时范围外。
Host 端使用建池时确定的 HOST_SHM 内存，程序按这套固定内存配置测量带宽。

## 310P 池地址映射与拷贝方向

下表中 i 表示当前 rank，j 表示 `(i+1) % rank 数`。
R 表示另一个 rank；同卡使用 Duo 卡的两个 die，跨卡使用同一节点两张卡上的设备。
输出中的 `HBM` 表示设备池类别，310P 实际分配 P2P_DDR 或普通设备 DDR。

| 方向 | 执行路径（两端均为内存池） | benchmark copyType |
|---|---|---|
| H2D | rank i【Host 池源区】→ rank i【设备池目的区】 | `SMEMB_COPY_H2G` |
| D2H | rank i【设备池源区】→ rank i【Host 池目的区】 | `SMEMB_COPY_L2G` |
| H2RD | rank i【Host 池源区】→ rank j【设备池目的区】 | `SMEMB_COPY_H2G` |
| H2RH | rank i【Host 池源区】→ rank j【Host 池目的区】 | `SMEMB_COPY_H2G` |
| D2RD | rank i【设备池源区】→ rank j【设备池目的区】 | `SMEMB_COPY_L2G` |
| D2RH | rank i【设备池源区】→ rank j【Host 池目的区】 | `SMEMB_COPY_L2G` |
| RH2D | rank j【Host 池源区】→ rank i【设备池目的区】 | `SMEMB_COPY_G2L` |
| RH2H | rank j【Host 池源区】→ rank i【Host 池目的区】 | `SMEMB_COPY_G2H` |
| RD2D | rank j【设备池源区】→ rank i【设备池目的区】 | `SMEMB_COPY_G2L` |
| RD2H | rank j【设备池源区】→ rank i【Host 池目的区】 | `SMEMB_COPY_G2H` |

copyType 中的 local 端使用池内存的本地映射，地址来源见
[`PrepareLocalMem`](band_width_calculator.cpp)。
两类池分属独立实体，按被访问的池选择句柄，沿用本地映射到池 GVA 的拷贝接口。
4-rank 按相邻 rank 环状传输；2-rank 时 j 为另一 rank。

## 计时与重复采集

每个方向固定预热 10 次，随后用 CPU 单调时钟计量 `-cc` 次批量拷贝。
每批等待完成，两个 rank 并发执行并各自计时，初始化、预热、校验和 rank 屏障在计时范围外。
带宽按 `copy_size × batch_size × copy_count / total_time_us / 1000` 计算，单位 GB/s。
拷贝失败、结果缺失或校验失败时返回非零；某个子进程失败后终止本次测试的其余子进程。

`run_perf.py` 固定覆盖 2MiB、16MiB，每项重复三轮，每轮测量 100 次。
每 rank 设备池为 256MiB，Host 池为数据块大小的两倍，batch=1。
脚本依赖 coreutils 的 `timeout`，保存命令、原始日志和退出码；同卡和跨卡依次运行：

```bash
python3 benchmark/bm_310p/run_perf.py --binary output/smem/bin/bm_perf_benchmark_310p \
  --device-start 2 --ranks 2 --log-dir /workspace/my-logs-dir/memfabric_hybrid/bm-pool-same-card
python3 benchmark/bm_310p/run_perf.py --binary output/smem/bin/bm_perf_benchmark_310p \
  --device-start 1 --ranks 2 --log-dir /workspace/my-logs-dir/memfabric_hybrid/bm-pool-cross-card
```

## 310P 专用测试与上游 BM 测试的配置区别

| 项目 | 上游最新 `benchmark/bm` | 310P 版 |
|---|---|---|
| 本地 Device 端 | 设备池的本地映射 | 设备池的本地映射 |
| 本地 Host 端 | SDMA 使用独立 pinned 内存，其他后端使用 Host 池映射 | 使用 HOST_SHM 池的本地映射 |
| 建池方式 | 一个实体创建 Host 和 Device 两类池 | 设备池 SDMA、Host 池 HOST_SHM，两个独立实体 |
| 运行范围 | 多种后端，同节点或跨节点 | 单节点 2/4-rank，设备间通过 SDMA 路径传输 |
| `-t all` | 跳过本机 H2D、D2H | 保留全部十个方向 |
| 数据布局 | 区分源、目的和校验区域 | 区分池内源区、目的区，临时校验内存置于计时范围外 |

## 本次 TP2 池间实测带宽（2026-12-01）

硬件为 Atlas 300I Duo（Ascend310P3），运行环境为 CANN 9.1.0。
同卡使用 dev2/dev3，跨卡使用 dev1/dev2，设备顺序对应 rank 0/rank 1。
每项重复三轮，batch=1，预热 10 次后测量 100 次，每 rank 设备池 256MiB、Host 池为数据块大小的两倍。
下表单位为 GB/s，每格为 rank 0 / rank 1 各自三轮带宽的中位数，保留三位小数；
每一行均执行上方路径表中的池内源区到池内目的区拷贝。

原始命令和日志保存在测试环境的
`/workspace/my-logs-dir/memfabric_hybrid/bm-pool-local-20261201/perf-2rank-same-card`
及同级的 `perf-2rank-cross-card`。

### 2MiB 数据块

| 方向 | 同卡：rank 0 / rank 1 | 跨卡：rank 0 / rank 1 |
|---|---|---|
| H2D | 5.426 / 5.434 | 6.049 / 6.468 |
| D2H | 6.006 / 6.005 | 5.967 / 6.546 |
| H2RD | 5.652 / 5.650 | 6.424 / 6.038 |
| H2RH | 21.371 / 21.705 | 21.018 / 19.839 |
| D2RD | 10.228 / 10.157 | 6.877 / 9.086 |
| D2RH | 6.004 / 6.002 | 5.966 / 6.482 |
| RH2D | 5.697 / 5.703 | 6.107 / 6.522 |
| RH2H | 21.326 / 21.395 | 18.249 / 18.349 |
| RD2D | 10.680 / 10.599 | 3.636 / 7.691 |
| RD2H | 6.111 / 6.118 | 6.358 / 5.847 |

### 16MiB 数据块

| 方向 | 同卡：rank 0 / rank 1 | 跨卡：rank 0 / rank 1 |
|---|---|---|
| H2D | 7.334 / 7.340 | 6.430 / 6.372 |
| D2H | 7.179 / 7.202 | 6.270 / 6.272 |
| H2RD | 7.246 / 7.207 | 6.809 / 6.948 |
| H2RH | 15.845 / 16.007 | 15.459 / 15.512 |
| D2RD | 15.494 / 15.446 | 9.356 / 12.635 |
| D2RH | 7.027 / 7.109 | 6.188 / 6.189 |
| RH2D | 6.753 / 6.757 | 6.556 / 6.452 |
| RH2H | 15.931 / 15.978 | 16.123 / 16.107 |
| RD2D | 16.492 / 16.453 | 4.160 / 10.544 |
| RD2H | 6.718 / 6.722 | 6.301 / 6.299 |
