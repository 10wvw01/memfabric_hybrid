# 07_310p_die_pair_pool：310P Duo 单卡双 die HBM/DRAM 分池和单实体双池验证

## 场景

在 Atlas 300I Duo（Ascend310P3）的同一张卡上，使用 dev0/dev1 两个 die 分别验证 HBM 和 DRAM 内存池：

- **HBM 验证**：每 rank 贡献 32 MiB 设备内存，使用 310P HAL VMM 分配、共享句柄导出导入和映射，
  设备间拷贝由 Host 通过 `HostDataOpSDMA` 提交到 HWTS 队列；
- **DRAM 验证**：每 rank 贡献 16 MiB host 内存，使用 HOST_SHM 完成同节点共享内存访问。

`hbm` 和 `dram` 模式使用**两个独立进程组**。每个进程只创建并 Join 一个池，不要求 MemFabric 在同一进程中
维护多个 BM 成员关系，同时保留 HBM 与 DRAM 的完整功能验收。

C++ 另提供 `dual` 模式。每个 rank 通过一次 `smem_bm_create2` 和一次 `smem_bm_join`
同时管理 32 MiB HBM 和 16 MiB DRAM。使用同一个句柄按内存类型取地址，先校验各段读写，
再分两段批量读取对端 DRAM 中的 8 MiB 数据到本端 HBM，写回对端 DRAM 的另一段并逐字校验。

## 目标

- 验证 310P SoC 识别、HAL VMM 内存段和 Host 发起的 HWTS SDMA 的完整链路；
- 验证两个进程预留相同的对称 GVA 窗口，能够通过 `peer_rank_ptr` 访问对端内存；
- 验证 HBM 的 H2G、G2H、G2G 和 DRAM 的 H2GH、GH2H 数据路径；
- 验证池销毁和去初始化可以正常完成。

## 使用能力

`bm.initialize`（store 组网）→ `bm.create2`（单池）→ `peer_rank_ptr`（GVA 寻址）→
`copy_data` → `destroy`

## 规模建议

- `world_size=2`，rank0/rank1 分别绑定同一张卡的两个 die；
- 每 rank 32 MiB HBM 和 16 MiB DRAM，仅用于功能演示；通用大小限制仍以 BM API 文档为准。

## 必要条件

- Atlas 300I Duo（Ascend310P3），CANN ≥ 9.1，驱动 Innerversion V100R001C10+；
- 310P HBM 池使用 HAL 的 `MEM_HANDLE_TYPE_NONE` 共享句柄，导出后设置
  `SHR_HANDLE_NO_WLIST_ENABLE` 属性；导入和映射使用本端驱动设备编号，保持本端上下文；
- Python 版需要 memfabric_hybrid wheel 和 torch；C++ 版可直接使用源码静态库编译运行。

## 验收标准

1. HBM 和 DRAM 两个独立进程组均创建和 Join 成功，own/peer GVA 地址视角互补；
2. HBM 两阶段 8 MiB 逐字校验均为 `mismatch=0`：
   - PhaseA：H2G 写对端，随后 G2H 读回；
   - PhaseB：G2G 跨 die，从 peer 前段拷贝到 own 后段并读回；
3. DRAM 的 H2GH/GH2H 8 MiB 逐字校验为 `mismatch=0`；
4. 每个进程均正常销毁池并退出。

## 运行（Python）

分别运行 HBM 和 DRAM 两个独立进程组：

```bash
# 需先构建并安装 memfabric_hybrid wheel（含 310P 支持），并安装 torch
pip3 install <wheel 路径>/memfabric_hybrid-*.whl torch
python3 07_310p_die_pair_pool.py hbm
python3 07_310p_die_pair_pool.py dram
# 期望分别输出: "07_310p_die_pair_pool hbm ok" 和 "07_310p_die_pair_pool dram ok"
```

## 运行（C++）

```bash
# 1. 仓库根构建: cmake -B build -DXPU_TYPE=NPU -DBUILD_PYTHON=OFF && cmake --build build -j
# 2. 链接静态库编译本示例（include 路径按仓库实际结构调整）
CANN=/usr/local/Ascend/cann-9.1.0
g++ -std=c++17 -w -o /tmp/mf_310p_die_pair_pool 07_310p_die_pair_pool.cpp \
  -Wl,--start-group \
  build/src/smem/csrc/libmf_smem.a \
  build/src/hybm/csrc/libmf_hybm_core.a \
  build/src/acc_links/csrc/libacc_tcp_net.a \
  -Wl,--end-group \
  -Isrc/hybm/include -Isrc/smem/include/host -Isrc/hybm/csrc/transport \
  -Isrc/hybm/csrc -Isrc/hybm/csrc/common -Isrc/hybm/csrc/under_api -Isrc/hybm/csrc/entity \
  -Isrc/hybm/csrc/mm -Isrc/hybm/csrc/driver -Isrc/hybm/csrc/driver/userspace \
  -Isrc/hybm/csrc/driver/version -Isrc/hybm/csrc/ts_engine -Isrc/util/csrc \
  -pthread -ldl
export ASCEND_HOME_PATH=$CANN
export LD_LIBRARY_PATH=$CANN/aarch64-linux/lib64:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common

# HBM 验证
export MF_07_WORK_DIR=$(mktemp -d)
/tmp/mf_310p_die_pair_pool hbm 0 & /tmp/mf_310p_die_pair_pool hbm 1 & wait
# DRAM 验证
export MF_07_WORK_DIR=$(mktemp -d)
/tmp/mf_310p_die_pair_pool dram 0 & /tmp/mf_310p_die_pair_pool dram 1 & wait
# 单实体双池验证。每组使用独立的空目录交换同步标记。
export MF_07_WORK_DIR=$(mktemp -d)
/tmp/mf_310p_die_pair_pool dual 0 & /tmp/mf_310p_die_pair_pool dual 1 & wait
# 期望每个进程组双方均输出 "=== P5 rN DONE ==="
```

## Q&A

- **Q：为何 HBM 池 `data_op_type` 仍传 SDMA？**
  A：这是既有 BM 配置项。310P 在 SDMA 算子内部使用 HWTS 队列搬运已映射的设备数据，
  主机与设备之间同步拷贝走 VendorApi，异步拷贝在未指定外部流时使用 HAL 句柄。双池中纯 DRAM 读写由 HostShm 处理。
- **Q：为什么 HBM 和 DRAM 要分开运行？**
  A：两个池需要独立验证各自的创建、Join 和数据路径。分开后每个进程只维护一个 BM 成员关系，
  不会影响验收内容，也避免把多池成员管理问题与 310P 功能验证耦合。
- **Q：join 后为什么还要会合一次再开始拷贝？**
  A：join 为动态成员语义。先 join 的 rank 在组内只有一个成员时可以立即返回，
  对端内存的增量导入和映射要在对端 join 后才完成。双方先完成会合，再访问对端池地址。
