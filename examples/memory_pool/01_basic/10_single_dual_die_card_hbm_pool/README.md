# 10_single_dual_die_card_hbm_pool

## 场景
Atlas 300I Duo（Ascend 310P3）单张双 die 卡（dev0/dev1）组建 2-rank HBM 大池，device 侧发起的跨 rank 读写闭环。

## 目标
验证 310P HBM 池跨 rank 数据通路是否工作正常：L2G（本端 NPU tensor 写对端 GVA）、G2L（本端 NPU tensor 读对端 GVA），G2H 仅作为读回校验原语。

## 使用能力
- `mf.initialize()` / `mf.uninitialize()`
- `bm.initialize(store_url, world_size, device_id, config)`
- `create2(id, local_hbm_size, max_hbm_size, data_op_type=SDMA)`（310P 上按 SoC 分派为 HAL VMM 段 + `aclrtMemcpyAsync` D2D 搬运）
- `BigMemory.join()` / `BigMemory.destroy()`
- `BigMemory.peer_rank_ptr(peer_rank, mem_type)`（本 rank 与对端）
- `BigMemory.copy_data(...)`（L2G / G2L / G2H）

## 规模建议
- world_size=2（固定，dev0/dev1 为同一张卡的 die 对）
- local_hbm_size=1GB, max_hbm_size=1GB
- 单次拷贝 16MB，双向各一轮（L2G → target G2H 校验 → writer G2L 读回校验）

## 必要条件
- Atlas 300I Duo 单卡，dev0/dev1 空闲
- 已安装 `memfabric_hybrid` wheel（含 310P 支持）、`torch`、`torch_npu`
- 进程可访问 config store（`tcp://ip:port`）

## 验收标准
- 两个方向的 L2G → G2H → G2L 写入读回数据逐字一致（`torch.equal`）
- 所有 rank 进程以 0 退出，无错误码残留

## 运行（Python，实机已验证）

依赖：已安装 **`memfabric_hybrid`**、torch、torch_npu。

```bash
cd examples/memory_pool/01_basic/10_single_dual_die_card_hbm_pool
python3 10_single_dual_die_card_hbm_pool.py
```

成功时打印 `10_single_dual_die_card_hbm_pool ok`。

## Q&A

- **Q：为什么 L2G/G2L 要以外部 stream 提交（flags=4 + `torch.npu.current_stream()`），G2H 却不用？**
  A：L2G/G2L 是 device 侧异步搬运，提交后需 `synchronize()` 等数据落地再跨进程校验（同 06 号示例）；
  直接以 flags=0 提交，对端 G2H 读回时数据尚未落地，校验会失败。G2H 是同步读回，flags=0 即可。
- **Q：为什么 join 后要先过 Barrier 才开始拷贝？**
  A：join 为动态成员语义——先 join 的 rank 在组内只有一个成员时立即返回，
  对端的内存在其 join 完成并 import/映射后才可见（同 07 号示例）。
- **Q：为什么不调用 `leave()`？**
  A：310P 池上 `leave()` 返回非 0，直接 `destroy()` 释放（同 07 号示例）。
- **Q：host 侧发起的 H2G/G2G 与 DRAM HOST_SHM 池场景在哪里？**
  A：见 `examples/memory_pool/01_basic/07_310p_die_pair_pool`；
  单机多张双 die 卡的 4-rank 扩展见 `../../02_scale_out/03_single_node_multi_dual_die_card_hbm`。
