# bm_perf_benchmark_multi_rank — 单卡双 die 2-rank BM 双池带宽测试

> **硬件限定**：仅 Atlas 300I Duo（Ascend 310P3）单卡双 die 2-rank 场景可运行。

按[上游 BM](https://gitcode.com/Ascend/memfabric_hybrid/tree/master/benchmark/bm)的 SDMA 用例选择内存端点、地址偏移、批量大小和计时方式。
设备池使用 SDMA 数据操作，经 310P HAL VMM 和 ACL 拷贝执行；Host 池使用独立的 HOST_SHM 实体。
程序支持单节点的两种设备拓扑：

- TP2：一张 Duo 卡上的两个不同 die。
- TP4：两张 Duo 卡，每张卡的两个 die 均参与，共四个不同设备。

## 构建

在仓库根目录加载 CANN 环境后执行：

```bash
bash script/build_and_pack_run.sh --build_python OFF --build_test ON
export LD_LIBRARY_PATH="$PWD/output/smem/lib64:$PWD/output/hybm/lib64:$PWD/output/acc_links/lib64:$LD_LIBRARY_PATH"
```

## 运行

rank i 使用 `-d+i` 对应的逻辑设备；`-ws` 与 `-lrs` 必须同为 2 或 4，`-rs` 必须为 0。
启动后查询各逻辑设备的物理编号，按 Duo 卡的物理 die 关系检查完整卡拓扑。
设置设备可见性或调整逻辑顺序后，同样按实际物理设备检查；每个 rank 必须对应不同的 die。
`-bs` 默认值为 0，按上游规则自动取 `max(1, 128MiB / copy_size)`，整数除法向下取整。
例如 2MiB 对应 batch=64，16MiB 对应 batch=8，每次批量调用均传输 128MiB。
两类池的每 rank 大小均要求 2MiB 对齐，且覆盖两倍的 `copy_size × batch_size`。
HOST_SHM 池需要大于 `rank 数 × dram-size` 的可用共享内存容量，并保留运行余量。

```bash
output/smem/bin/bm_perf_benchmark_multi_rank -bw -t all -s 16777216 -cc 1000 \
  -d 0 -ws 2 -lrs 2 -hbm-size 268435456 -dram-size 268435456 \
  -ip tcp://127.0.0.1:28620
```

`-t` 支持 `h2d/d2h/h2rd/h2rh/d2rd/d2rh/rh2d/rh2h/rd2d/rd2h/all`。
与上游一致，`all` 跳过本机 H2D、D2H；这两个方向用 `-t h2d`、`-t d2h` 单独测量。

## Host 缓冲区、Host 池与 Device 内存的来源

| 对象 | 当前 SDMA 用例的分配或取址方式 | 用途 |
|---|---|---|
| Host 缓冲区（pinned） | `aclrtMallocHost` 独立分配 | 本地 Host 端点；另有独立的 pinned 校验读回缓冲区 |
| Host 缓冲区（pageable） | 普通堆内存，如临时 `std::vector` | 初始化及校验对照；TP4 跨卡 pinned Host 拷贝使用普通 Host 中转 |
| Host 内存池 | `smem_bm_create` 创建 HOST_SHM 共享内存 | 提供本机和对端 Host 池地址 |
| Device 缓冲区 | 设备池 GVA 经 `smem_bm_gva_to_va` 转换的本地映射 | 本地 Device 端点，与设备池属于同一分配对象 |
| Device 内存池 | `smem_bm_create` 创建，310P HAL 分配设备 DDR | 提供本机和对端设备池地址 |

本地 Host 端固定使用 pinned 内存，与上游 SDMA 分支一致。
本地 Device 端从设备池取址，取址实现见 [`PrepareLocalMem`](band_width_calculator.cpp)。
TP2 的设备池共享限于同一卡的两个 die，允许普通设备 DDR 回退和旧共享描述符。
TP4 要求两张完整的 Duo 卡，各 rank 使用 P2P_DDR，并通过共享描述符检查。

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
| H2RD | rank i pinned Host 缓冲区 → rank j【设备内存池 len 区间】，跨卡经普通 Host 中转 |
| H2RH | rank i pinned Host 缓冲区 → rank j【Host 内存池 len 区间】 |
| D2RD | rank i【设备内存池首区间映射】→ rank j【设备内存池 len 区间】 |
| D2RH | rank i【设备内存池首区间映射】→ rank j【Host 内存池 len 区间】 |
| RH2D | rank j【Host 内存池 len 区间】→ rank i【设备内存池首区间映射】 |
| RH2H | rank j【Host 内存池 len 区间】→ rank i pinned Host 缓冲区 |
| RD2D | rank j【设备内存池 len 区间】→ rank i【设备内存池首区间映射】 |
| RD2H | rank j【设备内存池 len 区间】→ rank i pinned Host 缓冲区，跨卡经普通 Host 中转 |

表中的“首区间”为 `[0,len)`，“len 区间”为 `[len,2×len)`。
R 表示另一个 rank；TP2 的对端位于同一卡的另一 die，TP4 的对端可能位于同卡或另一张卡。
例如 rank 0/1 位于卡 A、rank 2/3 位于卡 B 时，0→1 与 2→3 为同卡传输，
1→2 与 3→0 为跨卡传输。
输出中的 HBM 表示设备池类别，310P 实际使用 P2P_DDR 或普通设备 DDR。
TP2 同卡和 TP4 同卡的 pinned Host 拷贝直接使用 ACL。
TP4 跨卡的 pinned Host 拷贝复用普通 Host 中转，并等待完成；
H2RD、RD2H 的跨卡中转耗时计入测量，实现见
[`HostDataOpAclMemcpy`](../../src/hybm/csrc/data_operation/host/hybm_data_op_acl_memcpy.cpp)。

## 计时与重复采集

与上游一致，前 10 次拷贝预热，随后逐次计量 `-cc` 次批量拷贝并累加微秒耗时。
每批等待完成，各 rank 并发执行并各自计时，数据恢复、预热、校验和屏障位于计时范围外。
带宽按 `copy_size × batch_size × copy_count / total_time_us / 1000` 计算，单位 GB/s。
校验读回失败时 WrongBytes 记为 -1 并保留带宽；发生数据不一致、拷贝失败或结果缺失时返回非零。

`run_perf.py` 覆盖 2MiB、16MiB，分别运行 all、h2d、d2h，各重复三轮。
默认每个方向测量 1000 次，与上游默认值一致；每 rank 设备池为 256MiB，Host 池覆盖两倍的批量数据量。
自动 batch 下，TP2 的 Host 池合计需要 512MiB，TP4 需要 1GiB，并须保留共享内存余量。
共享内存容量受限时可显式指定 `--batch-size 1`；采集结果时应记录批量大小，以便比较相同配置。
每次启动的超时默认 600 秒，可通过 `--timeout-seconds` 调整。
脚本依赖 coreutils 的 `timeout`，保存命令、原始日志和退出码，首次失败后停止；TP2 与 TP4 分别运行：

```bash
python3 benchmark/bm_multi_rank/run_perf.py --binary output/smem/bin/bm_perf_benchmark_multi_rank \
  --device-start 6 --ranks 2 --log-dir /workspace/my-logs-dir/memfabric_hybrid/bm-sdma-tp2
python3 benchmark/bm_multi_rank/run_perf.py --binary output/smem/bin/bm_perf_benchmark_multi_rank \
  --device-start 4 --ranks 4 --log-dir /workspace/my-logs-dir/memfabric_hybrid/bm-sdma-tp4
```

## 310P 专用测试与上游 SDMA 用例的对应关系

| 项目 | 上游 SDMA 用例 | 310P 版 |
|---|---|---|
| 本地 Host 端 | 独立 pinned 内存 | 相同 |
| 本地 Device 端 | 设备池的本地映射 | 相同 |
| Put/Get 偏移 | 本地首区间与池内 len 区间 | 相同 |
| 默认 batch | `max(1, 128MiB / copy_size)` | 相同，显式 `-bs` 可覆盖 |
| 计时 | 预热 10 次，逐次计时后累加 | 相同 |
| all 范围 | 跳过 H2D、D2H，单独指定这两个方向 | 相同 |
| 校验读回 | pinned 校验缓冲区，读回失败标记 -1 | 相同 |
| 建池后端 | 单实体 SDMA Host/Device 池 | 设备池 SDMA、Host 池 HOST_SHM，分别创建 |
| pinned 对端设备访问 | 由目标硬件后端执行 | 同卡直接 ACL 拷贝；TP4 跨卡经普通 Host 中转 |

直接 ACL 与 BM 的分层诊断见 [310P Host 直接拷贝 demo](../../test/integration/310p_host_direct/README.md)。
