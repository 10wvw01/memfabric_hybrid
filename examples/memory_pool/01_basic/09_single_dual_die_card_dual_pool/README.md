# 09_single_dual_die_card_dual_pool：310P Duo 单卡双 die 2-rank HBM+DRAM 双池跨段拷贝

## 场景

Atlas 300I Duo（Ascend310P3）上，两个 rank 分别使用同一张卡的两个 die。
每个 rank 调用一次 `create2`，同时指定非零的 HBM 和 DRAM 容量，得到一个 BM 句柄。
该句柄只需 Join 一次，两个内存段共享同一组成员。

| 每个 rank 的容量 | 查询地址时的类型 | 内存段 | 搬运算子 |
|---|---|---|---|
| 32 MiB HBM | `DEVICE` | `HybmVmmBasedSegment` | `HostDataOpSDMA` |
| 32 MiB DRAM | `HOST` | `HybmHostShmSegment` | `HostDataOpHostShm` |

本例只校验跨段路径（HBM 段与 DRAM 段之间的 G2G）；池内各方向的完整覆盖见
07 号（纯 DRAM 池）与 08 号（纯 HBM 池）示例。

## 调用顺序

1. 两个 rank 使用相同的配置存储地址，分别初始化 BM。
2. 每个 rank 为实体 0 设置 `SDMA` 和两种内存的初始、最大容量，创建实体并 Join。
3. 等双方都入组后，在同一句柄上查询本端 DEVICE 地址与对端 HOST 地址，执行跨段校验流程：
   H2GH 写 pattern 到对端 DRAM 前段（数据准备，非校验对象）→ G2G 对端 DRAM → 本端
   HBM 独立区 → G2G 本端 HBM → 对端 DRAM 另一独立区 → GH2H 读回校验。
4. 等两端都完成读回，每个 rank 销毁一次句柄，最后反初始化 BM。

本例为两个段各分配 32 MiB，初始容量与最大容量相等。若要演示扩容，可以在创建双池时给两个段预留上限，
各 rank 使用相同的容量上限，再按内存类型分别扩容。独立的 `HOST_SHM` 池仍使用固定容量。
双池不支持 56 位 GVA、外部 DRAM fd 和自定义标签路由。调用者无需组合协议位。

## 必要条件

- Atlas 300I Duo（Ascend310P3）+ CANN ≥ 9.1（驱动 Innerversion V100R001C10+）
- 310P HBM 池使用 HAL 的 `MEM_HANDLE_TYPE_NONE` 共享句柄，导出后设置
  `SHR_HANDLE_NO_WLIST_ENABLE` 属性；导入和映射使用本端驱动设备编号，保持本端上下文
- 需 memfabric_hybrid wheel（pybind11 构建环境，含 310P 支持）和 torch

## 验收标准

- 跨段往返校验 8 MiB 数据，两个 rank 均需 `cross-pool DRAM<->HBM G2G roundtrip mismatch=0`
- 两个跨段方向使用不同的目标区（本端 HBM 第 3 区/对端 DRAM 第 2 区，均为本 rank 独占写入），
  第一次未真实搬运时第二次不会读到旧数据误判通过
- 所有进程正常退出，无挂死、无残留

## 运行（Python，实机已验证）

```bash
# 在仓库根目录执行，先安装包含 310P 支持的 memfabric_hybrid wheel 和 torch
export ASCEND_RT_VISIBLE_DEVICES=0,1  # 按实际情况选择同卡的两个空闲 die
python3 examples/memory_pool/01_basic/09_single_dual_die_card_dual_pool/09_single_dual_die_card_dual_pool.py
# 期望输出 "09_single_dual_die_card_dual_pool ok"
```

## Q&A

- **Q：为何 HBM 池 data_op_type 仍传 SDMA？**
  310P 和其他 NPU 共用 `HostDataOpSDMA`。本例中同卡双 die 的同步 G2G 由 Host 通过
  `halSqMemGet` 和 `halSqMsgSend` 提交 HWTS 数据搬运和完成标记。缺少队列接口时沿用 HAL 分块中转。
  H2G、G2H 同卡同步直拷使用 ACL，异步句柄使用 HAL。
- **Q：join 后为什么还要同步一次才开始拷贝？**
  A：join 为动态成员语义——先 join 的 rank 在组内只有一个成员时立即返回，
  peer 的内存在其 join 完成后才完成 import/映射（对称池地址按算术即时可见，但映射就绪需对端 join）。
- **Q：为什么对端 DRAM 的读写不需要屏障？**
  A：每个 rank 独占写对端 DRAM 的两个区域（前段与第 2 段），对端 rank 写的是另一方向的
  对端（即本端）DRAM，两个方向互不重叠；数据源为本 rank 自己写入的 pattern，同步拷贝
  返回即落地。destroy 前的屏障只为等对端完成读回后再释放共享映射。
- **共享内存空间需要多大？** 两个 rank 共使用 64 MiB DRAM。请确认共享内存目录可用空间充足，
  并且两个进程能访问同一目录。
