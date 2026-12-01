# 310P 单节点 BM SDMA 带宽测试

按上游 BM 的 SDMA 用例选择内存端点、地址偏移和计时方式。
设备池使用 SDMA 数据操作，经 310P HAL VMM 和 ACL 拷贝执行；Host 池使用独立的 HOST_SHM 实体。
程序接受单节点 2 或 4 个 rank 的配置；本次实机验证使用 TP2。

## 构建

在仓库根目录加载 CANN 环境后执行：

```bash
bash script/build_and_pack_run.sh --build_python OFF --build_test ON
export LD_LIBRARY_PATH="$PWD/output/smem/lib64:$PWD/output/hybm/lib64:$PWD/output/acc_links/lib64:$LD_LIBRARY_PATH"
```

## 运行

rank i 使用 `-d+i` 对应的设备；`-ws` 与 `-lrs` 必须同为 2 或 4，`-rs` 必须为 0。
两类池的每 rank 大小均要求 2MiB 对齐，且覆盖两倍的 `copy_size × batch_size`。
HOST_SHM 池需要大于 `rank 数 × dram-size` 的可用共享内存容量，并保留运行余量。

```bash
output/smem/bin/bm_perf_benchmark_310p -bw -t all -s 16777216 -cc 100 -bs 1 \
  -d 6 -ws 2 -lrs 2 -hbm-size 268435456 -dram-size 33554432 \
  -ip tcp://127.0.0.1:28620
```

`-t` 支持 `h2d/d2h/h2rd/h2rh/d2rd/d2rh/rh2d/rh2h/rd2d/rd2h/all`。
与上游一致，`all` 跳过本机 H2D、D2H；这两个方向用 `-t h2d`、`-t d2h` 单独测量。

## Host 缓冲区、Host 池与 Device 内存的来源

| 对象 | 当前 SDMA 用例的分配或取址方式 | 用途 |
|---|---|---|
| Host 缓冲区（pinned） | `aclrtMallocHost` 独立分配 | 本地 Host 端点；另有独立的 pinned 校验读回缓冲区 |
| Host 缓冲区（pageable） | 普通堆内存，如临时 `std::vector` | 初始化及校验对照；310P 兼容路径也使用普通 Host 中转，中转耗时计入测量 |
| Host 内存池 | `smem_bm_create` 创建 HOST_SHM 共享内存 | 提供本机和对端 Host 池地址 |
| Device 缓冲区 | 设备池 GVA 经 `smem_bm_gva_to_va` 转换的本地映射 | 本地 Device 端点，与设备池属于同一分配对象 |
| Device 内存池 | `smem_bm_create` 创建，310P HAL 分配设备 DDR | 提供本机和对端设备池地址 |

本地 Host 端固定使用 pinned 内存，与上游 SDMA 分支一致。
本地 Device 端从设备池取址，取址实现见 [`PrepareLocalMem`](band_width_calculator.cpp)。
跨卡共享要求各 rank 使用 P2P_DDR；普通设备 DDR 回退和旧共享描述符限于同卡共享。

## SDMA 拷贝方向与地址布局

令 `len = copy_size × batch_size`，本地 Device 端使用设备池首个 batch 的映射地址。
池内 `[len, 2×len)` 为被访问的区间；本地 pinned Host 缓冲区大小为 len。

- Put：本地端点 `[0,len)` → 目标池 `[len,2×len)`，计时前恢复本地待发送数据
- Get：对端池 `[len,2×len)` → 本地端点 `[0,len)`
- Put 校验使用发送前保存的数据；Get 校验对比本地读回数据与对端对应区间

以下 i 表示当前 rank，j 表示 `(i+1) % rank 数`：

| 方向 | 执行路径 |
|---|---|
| H2D | rank i pinned Host 缓冲区 → rank i【设备内存池 len 区间】 |
| D2H | rank i【设备内存池首区间映射】→ rank i【Host 内存池 len 区间】 |
| H2RD | rank i pinned Host 缓冲区 → 普通 Host 中转 → rank j【设备内存池 len 区间】 |
| H2RH | rank i pinned Host 缓冲区 → rank j【Host 内存池 len 区间】 |
| D2RD | rank i【设备内存池首区间映射】→ rank j【设备内存池 len 区间】 |
| D2RH | rank i【设备内存池首区间映射】→ rank j【Host 内存池 len 区间】 |
| RH2D | rank j【Host 内存池 len 区间】→ rank i【设备内存池首区间映射】 |
| RH2H | rank j【Host 内存池 len 区间】→ rank i pinned Host 缓冲区 |
| RD2D | rank j【设备内存池 len 区间】→ rank i【设备内存池首区间映射】 |
| RD2H | rank j【设备内存池 len 区间】→ 普通 Host 中转 → rank i pinned Host 缓冲区 |

表中的“首区间”为 `[0,len)`，“len 区间”为 `[len,2×len)`。
R 表示另一个 rank，同卡使用 Duo 卡的两个 die，跨卡使用同节点两张卡上的设备。
输出中的 HBM 表示设备池类别，310P 实际使用 P2P_DDR 或普通设备 DDR。
310P pinned Host 访问导入的对端设备映射时，复用普通 Host 内存中转；
H2RD、RD2H 的中转耗时计入测量，中转实现见
[`HostDataOpAclMemcpy`](../../src/hybm/csrc/data_operation/host/hybm_data_op_acl_memcpy.cpp)。

## 计时与重复采集

与上游一致，前 10 次拷贝预热，随后逐次计量 `-cc` 次批量拷贝并累加微秒耗时。
每批等待完成，两个 rank 并发执行并各自计时，数据恢复、预热、校验和屏障位于计时范围外。
带宽按 `copy_size × batch_size × copy_count / total_time_us / 1000` 计算，单位 GB/s。
校验读回失败时 WrongBytes 记为 -1 并保留带宽；发生数据不一致、拷贝失败或结果缺失时返回非零。

`run_perf.py` 覆盖 2MiB、16MiB，分别运行 all、h2d、d2h，各重复三轮。
每 rank 设备池为 256MiB，Host 池为数据块大小的两倍，batch=1。
脚本依赖 coreutils 的 `timeout`，保存命令、原始日志和退出码；同卡和跨卡依次运行：

```bash
python3 benchmark/bm_310p/run_perf.py --binary output/smem/bin/bm_perf_benchmark_310p \
  --device-start 6 --ranks 2 --log-dir /workspace/my-logs-dir/memfabric_hybrid/bm-sdma-same-card
python3 benchmark/bm_310p/run_perf.py --binary output/smem/bin/bm_perf_benchmark_310p \
  --device-start 1 --ranks 2 --log-dir /workspace/my-logs-dir/memfabric_hybrid/bm-sdma-cross-card
```

## 310P 专用测试与上游 SDMA 用例的对应关系

| 项目 | 上游 SDMA 用例 | 310P 版 |
|---|---|---|
| 本地 Host 端 | 独立 pinned 内存 | 相同 |
| 本地 Device 端 | 设备池的本地映射 | 相同 |
| Put/Get 偏移 | 本地首区间与池内 len 区间 | 相同 |
| 计时 | 预热 10 次，逐次计时后累加 | 相同 |
| all 范围 | 跳过 H2D、D2H，单独指定这两个方向 | 相同 |
| 校验读回 | pinned 校验缓冲区，读回失败标记 -1 | 相同 |
| 建池后端 | 单实体 SDMA Host/Device 池 | 设备池 SDMA、Host 池 HOST_SHM，分别创建 |
| pinned 对端设备访问 | 由目标硬件后端执行 | 310P 使用普通 Host 中转兼容对端设备映射 |

## 本次 TP2 SDMA 实测带宽（2026-12-01）

硬件为 Atlas 300I Duo（Ascend310P3），运行环境为 CANN 9.1.0。
同卡使用 dev6/dev7，跨卡使用 dev1/dev2，设备顺序分别对应 rank 0/rank 1。
本地 Host 端固定为 pinned 缓冲区，本地 Device 端固定为设备池映射。
每项重复三轮，预热 10 次后测量 100 次，batch=1；每 rank 设备池 256MiB，Host 池为数据块大小的两倍。
all 与单独的 h2d、d2h 共运行 36 次，覆盖十个方向。

下表单位为 GB/s，每格为 rank 0 / rank 1 各自三轮带宽的中位数，保留三位小数。
每行执行路径见上方方向表；H2RD、RD2H 包含 310P 普通 Host 中转耗时。
原始命令和日志位于测试环境的
`/workspace/my-logs-dir/memfabric_hybrid/bm-upstream-sdma-20261201/perf-same-card`
及同级的 `perf-cross-card`。

### 2MiB 数据块

| 方向 | 同卡：rank 0 / rank 1 | 跨卡：rank 0 / rank 1 |
|---|---|---|
| H2D | 4.608 / 4.267 | 4.374 / 5.392 |
| D2H | 3.762 / 3.731 | 5.747 / 6.255 |
| H2RD | 3.206 / 3.217 | 4.723 / 4.534 |
| H2RH | 21.250 / 21.248 | 21.816 / 22.052 |
| D2RD | 9.970 / 9.822 | 6.730 / 8.888 |
| D2RH | 3.655 / 3.654 | 5.857 / 6.347 |
| RH2D | 3.460 / 3.460 | 6.074 / 6.433 |
| RH2H | 23.548 / 26.533 | 18.863 / 18.266 |
| RD2D | 10.323 / 10.265 | 3.552 / 7.553 |
| RD2H | 0.493 / 0.493 | 1.661 / 1.604 |

### 16MiB 数据块

| 方向 | 同卡：rank 0 / rank 1 | 跨卡：rank 0 / rank 1 |
|---|---|---|
| H2D | 9.809 / 9.325 | 9.675 / 15.211 |
| D2H | 3.816 / 3.816 | 6.534 / 6.554 |
| H2RD | 4.896 / 5.113 | 8.561 / 5.971 |
| H2RH | 17.012 / 14.241 | 14.017 / 14.166 |
| D2RD | 15.330 / 15.320 | 9.399 / 12.672 |
| D2RH | 4.111 / 4.119 | 6.643 / 6.748 |
| RH2D | 4.035 / 4.029 | 6.991 / 6.832 |
| RH2H | 12.274 / 14.548 | 13.801 / 13.747 |
| RD2D | 16.390 / 16.283 | 4.161 / 10.551 |
| RD2H | 1.618 / 1.619 | 4.589 / 3.993 |
