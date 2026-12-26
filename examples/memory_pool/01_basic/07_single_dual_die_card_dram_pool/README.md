# 07_single_dual_die_card_dram_pool：310P Duo 单卡双 die 2-rank DRAM 池（HOST_SHM）

## 场景

Atlas 300I Duo（Ascend310P3）单卡双 die（dev0/dev1）上组建 2-rank DRAM 池：

- **DRAM 池**：每 rank 贡献 32MB host 内存，走 **HOST_SHM**（同节点共享内存，纯 POSIX 链路）
- HOST_SHM 要求纯 DRAM 池且禁与其他 opType 混用，须为独立 entity
- HOST_SHM 池为固定容量（`local_dram_size` 必须等于 `max_dram_size`，不支持按内存类型扩容）；
  DRAM 段扩容是 SDMA 位双池形态的能力，见 09 号示例

## 目标

- 验证 DRAM 池 HOST_SHM 跨 rank 复用：H2GH 写对端 → GH2H 读回本校验
- 验证 join 动态成员语义与 `peer_rank_ptr` GVA 寻址

## 使用能力

`bm.initialize`（store 组网）→ `bm.create2`（HOST_SHM 池）→ `peer_rank_ptr`（GVA 寻址）→
`copy_data`（H2GH/GH2H）→ `destroy`

## 规模建议

- world_size=2 固定（dev0/dev1 die 对映射）
- DRAM 建议 ≥ 2MB 对齐（本例 32MB 仅演示）

## 必要条件

- Atlas 300I Duo（Ascend310P3）+ CANN ≥ 9.1（驱动 Innerversion V100R001C10+）
- 需构建并安装 memfabric_hybrid wheel（pybind11 构建环境，含 310P 支持），
  另需 torch（host 侧缓冲）

## 验收标准

1. 双 rank join 成功，own/peer 指针两进程视角互补一致
2. H2GH/GH2H 跨 rank 8MB 逐字校验 mismatch=0
3. `destroy`/`uninit` 干净退出（无挂死、无残留）

## 运行（实机已验证）

```bash
# 需先构建并安装 memfabric_hybrid wheel(含 310P 支持), 且需 torch(host 侧缓冲)
pip3 install <wheel 路径>/memfabric_hybrid-*.whl torch
python3 07_single_dual_die_card_dram_pool.py
# 期望输出: "07_single_dual_die_card_dram_pool ok"
```

## Q&A

- **Q：HBM 池场景在哪里？**
  A：见 `examples/memory_pool/01_basic/08_single_dual_die_card_hbm_pool`
  （HBM 池 host 侧 H2G/G2H/G2G + device 侧 L2G/G2L 全方向闭环）；
  单实体同时管理 HBM+DRAM 的双池场景见 `examples/memory_pool/01_basic/09_single_dual_die_card_dual_pool`。
- **Q：join 后为什么还要同步一次才开始拷贝？**
  A：join 为动态成员语义——先 join 的 rank 在组内只有一个成员时立即返回，
    peer 的内存在其 join 完成后才完成 import/映射（对称池地址按算术即时可见，但映射就绪需对端 join）。
- **Q：上次异常退出后重跑失败怎么办？**
  A：异常退出（如 kill/段错误）会在 `/dev/shm` 残留 HOST_SHM 段文件（`memfabric_hybrid_*`），
    该目录默认仅 64MB，残留占满会导致 DRAM 池创建失败。清理后重跑：
    `rm -f /dev/shm/memfabric_hybrid_*`。
