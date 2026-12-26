# 08_single_dual_die_card_hbm_pool

## 场景
Atlas 300I Duo（Ascend 310P3）单张双 die 卡（dev0/dev1）组建 2-rank HBM 大池，host 侧与 device 侧发起的跨 rank 读写闭环。

## 目标
验证 310P HBM 池跨 rank 数据通路是否工作正常：
- host 侧同步方向：H2G（host→对端 GVA）、G2G（跨 die D2D，peer 前段→own 后段）
- device 侧异步方向：L2G（本端 NPU tensor 写对端 GVA）、G2L（本端 NPU tensor 读对端 GVA）
- G2H 仅作为读回校验原语

## 使用能力
- `mf.initialize()` / `mf.uninitialize()`
- `bm.initialize(store_url, world_size, device_id, config)`
- `create2(id, local_hbm_size, max_hbm_size, data_op_type=SDMA)`（310P 上按 SoC 分派为 HAL VMM 段 + `HostDataOpSDMA` 搬运，方向间按队列接口可用性选择 HWTS/ACL）
- `BigMemory.join()` / `BigMemory.destroy()`
- `BigMemory.peer_rank_ptr(peer_rank, mem_type)`（本 rank 与对端）
- `BigMemory.copy_data(...)`（H2G / G2H / G2G / L2G / G2L）

## 规模建议
- world_size=2（固定，dev0/dev1 为同一张卡的 die 对）
- local_hbm_size=1GB, max_hbm_size=1GB
- 单次拷贝 16MB：host 侧 H2G 写对端校验、G2G 跨 die 拷贝校验各一轮，
  device 侧双向各一轮（L2G → target G2H 校验 → writer G2L 读回校验）

## 必要条件
- Atlas 300I Duo 单卡，dev0/dev1 空闲
- 310P HBM 池使用 HAL 的 `MEM_HANDLE_TYPE_NONE` 共享句柄，导出后设置
  `SHR_HANDLE_NO_WLIST_ENABLE` 属性；导入和映射使用本端驱动设备编号，保持本端上下文
- 已安装 `memfabric_hybrid` wheel（含 310P 支持）、`torch`、`torch_npu`
- 进程可访问 config store（`tcp://ip:port`）

## 验收标准
- host 侧：H2G 写对端 → G2H 读回、G2G 跨 die 拷贝读回，数据逐字一致（`torch.equal`）
- device 侧：两个方向的 L2G → G2H → G2L 写入读回数据逐字一致（`torch.equal`）
- 所有 rank 进程以 0 退出，无错误码残留

## 运行（Python，实机已验证）

依赖：已安装 **`memfabric_hybrid`**、torch、torch_npu。

```bash
cd examples/memory_pool/01_basic/08_single_dual_die_card_hbm_pool
python3 08_single_dual_die_card_hbm_pool.py
```

成功时打印 `08_single_dual_die_card_hbm_pool ok`。

## Q&A

- **Q：为什么 HBM 池 data_op_type 仍传 SDMA？**
  A：310P 和其他 NPU 共用 `HostDataOpSDMA`。同卡双 die 的同步 G2G 在全局端完整映射、
  单项长度不超过 UINT32_MAX 且驱动提供队列接口时，由 Host 通过 `halSqMemGet` 和
  `halSqMsgSend` 提交 HWTS 数据搬运和完成标记；缺少队列接口时沿用 HAL 分块中转。
  H2G、G2H 同卡同步直拷使用 ACL，异步句柄使用 HAL。
- **Q：为什么 L2G/G2L 要以外部 stream 提交（flags=4 + `torch.npu.current_stream()`），H2G/G2G 却不用？**
  A：L2G/G2L 是 device 侧异步搬运，提交后需 `synchronize()` 等数据落地再跨进程校验（同 06 号示例）；
  直接以 flags=0 提交，对端 G2H 读回时数据尚未落地，校验会失败。H2G/G2G 在 310P 上为同步语义
  （内部 async + stream 同步后返回），flags=0 即可。
- **Q：为什么 join 后要先过 Barrier 才开始拷贝？**
  A：join 为动态成员语义——先 join 的 rank 在组内只有一个成员时立即返回，
  对端的内存在其 join 完成并 import/映射后才可见。
- **Q：为什么不调用 `leave()`？**
  A：310P 池上 `leave()` 返回非 0，直接 `destroy()` 释放。
- **Q：能否用一个实体同时管理 HBM 和 DRAM 池？**
  A：可以。`create2` 同时传 HBM 与 DRAM 容量并选择 `SDMA`，每个 rank 只 `join` 一次，
  通过同一句柄按 `BmMemType.DEVICE/HOST` 分别查询两段地址；共享 DRAM 段由 `HybmHostShmSegment`
  映射并以 `HostDataOpHostShm` 搬运。双池单实体的完整演示见
  `examples/memory_pool/01_basic/09_single_dual_die_card_dual_pool`；`HOST_SHM` 只支持纯 DRAM 池，
  须为独立 entity（见 07 号示例）。本示例与 07 号按池类型拆分演示。
- **Q：DRAM HOST_SHM 池场景在哪里？**
  A：见 `examples/memory_pool/01_basic/07_single_dual_die_card_dram_pool`（H2GH/GH2H 跨 rank 校验）；
  单机多张双 die 卡的 4-rank 扩展见 `../../02_scale_out/03_single_node_multi_dual_die_card_hbm`。
