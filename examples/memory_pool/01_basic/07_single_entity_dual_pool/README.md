# 07_single_entity_dual_pool：310P Duo 单卡双 die 2-rank HBM+DRAM 双池

## 场景

Atlas 300I Duo（Ascend310P3）上，两个 rank 分别使用同一张卡的两个 die。
每个 rank 调用一次 `create2`，同时指定非零的 HBM 和 DRAM 容量，得到一个 BM 句柄。
该句柄只需 Join 一次，两个内存段共享同一组成员。

| 每个 rank 的容量 | 查询地址时的类型 | 内存段 | 搬运算子 |
|---|---|---|---|
| 32 MiB HBM | `DEVICE` | `HybmVmmBasedSegment` | `HostDataOpSDMA` |
| 32 MiB DRAM | `HOST` | `HybmHostShmSegment` | `HostDataOpHostShm` |

## 调用顺序

1. 两个 rank 使用相同的配置存储地址，分别初始化 BM。
2. 每个 rank 为实体 0 设置 `SDMA` 和两种内存的初始、最大容量，创建实体并 Join。
3. 等双方都入组后，在同一句柄上分别查询本端和对端的 DEVICE、HOST 地址，执行下表中的校验。
4. 等两端都完成读回，每个 rank 销毁一次句柄，最后反初始化 BM。

本例为两个段各分配 32 MiB，初始容量与最大容量相等。若要演示扩容，可以在创建双池时给两个段预留上限，
各 rank 使用相同的容量上限，再按内存类型分别扩容。独立的 `HOST_SHM` 池仍使用固定容量。
双池不支持 56 位 GVA、外部 DRAM fd 和自定义标签路由。调用者无需组合协议位。

## 必要条件

- Atlas 300I Duo（Ascend310P3）+ CANN ≥ 9.1（驱动 Innerversion V100R001C10+）
- 310P HBM 池使用 HAL 的 `MEM_HANDLE_TYPE_NONE` 共享句柄，导出后设置
  `SHR_HANDLE_NO_WLIST_ENABLE` 属性；导入和映射使用本端驱动设备编号，保持本端上下文
- Python 版需 memfabric_hybrid wheel（pybind11 构建环境）；**C++ 版可直接源码编译运行**（见下）

## 验收标准

每个阶段校验 8 MiB 数据，两个 rank 均需通过。

| 阶段 | 操作 | C++ | Python |
|---|---|---|---|
| A | H2G 写对端 HBM，G2H 读本端 HBM | 是 | 是 |
| B | G2G 从对端 HBM 拷到本端 HBM，再用 G2H 读回 | 是 | 否 |
| C | H2GH 写对端 DRAM，GH2H 读本端 DRAM | 是 | 是 |
| D | G2G 从对端 DRAM 拷到本端 HBM，再拷回对端 DRAM 的独立区域并读回 | 是 | 否 |

C++ 各阶段应输出 `mismatch=0`，Python 两端应输出 `phases ok`，所有进程正常退出。

## 运行（Python，实机已验证）

```bash
# 在仓库根目录执行，先安装包含 310P 支持的 memfabric_hybrid wheel 和 torch
export ASCEND_RT_VISIBLE_DEVICES=0,1  # 按实际情况选择同卡的两个空闲 die
python3 examples/memory_pool/01_basic/07_single_entity_dual_pool/07_single_entity_dual_pool.py
# 期望输出 "07_single_entity_dual_pool ok"
```

## 运行 C++

```bash
# 在仓库根目录执行
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0,1
cmake -S . -B build -DXPU_TYPE=NPU -DBUILD_PYTHON=OFF
cmake --build build -j8
export LD_LIBRARY_PATH="$PWD/build/src/smem/csrc:$PWD/build/src/hybm/csrc:$LD_LIBRARY_PATH"
example=examples/memory_pool/01_basic/07_single_entity_dual_pool
g++ -std=c++17 "$example/07_single_entity_dual_pool.cpp" -o build/run07 \
    -Isrc/smem/include/host -Isrc/hybm/include -Lbuild/src/smem/csrc -lmf_smem
build/run07 0 & rank0=$!
build/run07 1 & rank1=$!
wait "$rank0" && wait "$rank1"
# 期望输出 "=== P5 r0 DONE ===" 和 "=== P5 r1 DONE ==="
```

## Q&A

- **Q：为何 HBM 池 data_op_type 仍传 SDMA？**
  310P 和其他 NPU 共用 `HostDataOpSDMA`。本例中同卡双 die 的同步 G2G 由 Host 通过
  `halSqMemGet` 和 `halSqMsgSend` 提交 HWTS 数据搬运和完成标记。缺少队列接口时沿用 HAL 分块中转。
  H2G、G2H 同卡同步直拷使用 ACL，异步句柄使用 HAL。
- **Q：join 后为什么还要同步一次才开始拷贝？**
  A：join 为动态成员语义——先 join 的 rank 在组内只有一个成员时立即返回，
  peer 的内存在其 join 完成后才完成 import/映射（对称池地址按算术即时可见，但映射就绪需对端 join）。
- **共享内存空间需要多大？** 两个 rank 共使用 64 MiB DRAM。请确认共享内存目录可用空间充足，
  并且两个进程能访问同一目录。
