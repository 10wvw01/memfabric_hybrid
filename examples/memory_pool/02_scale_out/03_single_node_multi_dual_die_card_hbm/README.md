# 03_single_node_multi_dual_die_card_hbm

## 场景
单机两张 Atlas 300I Duo（dev0/dev1=card0，dev2/dev3=card1）组建 4-rank HBM 大池，跨卡全对端轮转验证数据通路。

## 目标
在单卡双 die 场景（`../../01_basic/10_single_dual_die_card_hbm_pool`）基础上扩展到跨卡拓扑，验证跨卡 peer import、P2P 映射与全对端 L2G/G2L 读写是否工作正常。

## 使用能力
- 同 [10_single_dual_die_card_hbm_pool](../../01_basic/10_single_dual_die_card_hbm_pool/README.md)

## 规模建议
- world_size=4（固定，dev0/dev1=card0，dev2/dev3=card1）
- local_hbm_size=1GB, max_hbm_size=1GB
- 单次拷贝 16MB，4 轮轮转覆盖全部 4 对 writer/target（L2G → target G2H 校验 → writer G2L 读回校验）

## 必要条件
- 单机 2 张 Atlas 300I Duo，4 个连续设备索引空闲
- 4-rank 全互联每卡需 2×(4-2)=4 个入向 P2P 槽位 ≤ 8，可行；跨卡 import 依赖 `aclrtMemAttr` ABI 修复
- 已安装 `memfabric_hybrid` wheel（含 310P 支持）、`torch`、`torch_npu`

## 验收标准
- 4 对 writer/target 的 L2G → G2H → G2L 写入读回数据逐字一致（`torch.equal`）
- 所有 rank 进程以 0 退出，无错误码残留

## 运行（Python，实机已验证）

依赖：已安装 **`memfabric_hybrid`**、torch、torch_npu。

```bash
cd examples/memory_pool/02_scale_out/03_single_node_multi_dual_die_card_hbm
python3 03_single_node_multi_dual_die_card_hbm.py
```

成功时打印 `03_single_node_multi_dual_die_card_hbm ok`。

## Q&A

- **Q：可以扩展到 8-rank（4 卡）吗？**
  A：不可以。310P3 Duo 每卡两个 die 共享 8 个入向 P2P 槽位（`ascend_hal_base.h`），
  8-rank 全互联每卡需 2×(8-2)=12 个槽位 > 8，`TopologyPreflight` 会在 join 前拒绝。
- **Q：跨机器的多节点场景在哪里？**
  A：本场景是单机双卡（一台机器内 4 进程）；跨机 DRAM 池见
  `examples/memory_pool/02_scale_out/02_multi_node_multi_device_dram`（两机分别启动、共用同一 config store）。
