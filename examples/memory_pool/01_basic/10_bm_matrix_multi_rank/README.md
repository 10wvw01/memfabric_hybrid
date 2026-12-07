# 10_bm_matrix_multi_rank：BM 内存矩阵多 rank 多方向功能验证

> **硬件限定**：仅 Ascend 310P3（Atlas 300I Duo）可运行。HBM 模式依赖 310P HAL VMM 链路
> 和 `HostDataOpAclMemcpy` 算子分派（其他 NPU 无此路径）。

## 场景

Atlas 300I Duo（Ascend 310P3）上验证 BM（Big Memory）内存矩阵的全链路功能，
覆盖三种池模式与多 rank 跨卡拓扑：

- **HBM 模式**：多 rank HBM 设备内存池，dev0+dev1 同卡或 dev0..dev3 跨卡，
  数据搬运走 SDMA（310P3 上 SDMA 位派发为 AclrtMemcpyAsync D2D）。
- **DRAM 模式**：多 rank HOST_SHM 主机内存池，走 POSIX shm 跨进程共享，
  CPU 发起 aclrtMemcpy 完成 H2D/D2H。
- **lifecycle 模式**：100 次 create→join→copy→destroy 循环，验证资源生命周期稳定性。

## 目标

- 验证 `smem_bm_create2`/`join`/`copy`/`destroy` 在 310P3 上的功能正确性。
- 覆盖全部拷贝方向：L2G、G2H、G2L、G2G、H2G、H2GH、GH2H。
- 验证 100 次建池-加入-拷贝-销毁循环无资源泄漏与残留。
- 验证 2/4 rank 跨卡拓扑与 round-robin 串行写入避免并发写竞争。

## 使用能力

`smem_bm_init`（store 组网）→ `smem_bm_create2`（按 mode 建 HBM/DRAM 池）→
`smem_bm_join`（加入池）→ `smem_bm_ptr_by_mem_type`（取本端/对端 GVA/GHA）→
`smem_bm_copy`（按 SMEMB_COPY_* 方向搬运）→ `smem_bm_wait`（同步）→
`smem_bm_destroy`/`smem_bm_uninit`（释放）。

## 规模建议

| 模式 | rankSize | 拓扑 | 说明 |
|------|----------|------|------|
| hbm | 2 | 1 卡（dev0+dev1） | 同卡双 die |
| hbm | 4 | 2 卡（dev0..dev3） | 跨卡 |
| hbm | 8 | 4 卡 | **不支持**，P2P 槽位预算超限 |
| dram | 2/4/8 | host shm | HOST_SHM 不受 P2P 槽位限制 |
| lifecycle | 2/4 | 同 hbm | 100 次循环 |

每 rank HBM 池 1GB、DRAM 池 256MB、单次拷贝 16MB。

## 必要条件

- Atlas 300I Duo（Ascend 310P3）+ CANN（`ASCEND_HOME_PATH` 指向安装根）。
- MPI 已安装（`mpirun`/`mpicxx`），编译与启动须同一套 MPI。
- HBM 8-rank 受限原因：310P3 Duo 单卡两 die 共享 8 个 inbound P2P 槽位，
  8-rank 全互联每卡需 12 个槽位，`TopologyPreflight` 在 join 前拒绝。
- DRAM 与 HBM 不能放入同一 handle，须分别 `smem_bm_create2`。
- HOST_SHM DRAM 池要求 `localDRAMSize == maxDramSize` 且 `maxHbmSize == 0`。
- BM entity id 须小于 64（`HYBM_ENTITY_ID_SEGMENT_SIZE`）。
- `smem_bm_join` 在对端 import 完成前即返回，本示例在 join 后用
  `MPI_Barrier` + `sleep(1)` 等待对端映射就绪。

## 验收标准

1. HBM 模式 2/4 rank：L2G/G2H/G2L/G2G/H2G 全方向逐字校验 mismatch=0。
2. DRAM 模式 2/4/8 rank：H2GH/GH2H 逐字校验 mismatch=0。
3. lifecycle 模式 2/4 rank：100/100 循环全部通过，0 次失败。
4. 所有 rank 输出 `ALL TESTS PASSED`，mpirun 返回 0。
5. HBM 8-rank 被 `TopologyPreflight` 拒绝（预期 FAIL，非崩溃）。

## 运行

需先构建主库与 AICPU kernel：

```bash
bash script/build_and_pack_run.sh
```

加载 CANN 环境后运行（`mode` 默认 hbm，`rank_size` 默认 2）：

```bash
# HBM 2-rank 同卡 / 4-rank 跨卡
bash examples/memory_pool/01_basic/10_bm_matrix_multi_rank/run.sh hbm 2
bash examples/memory_pool/01_basic/10_bm_matrix_multi_rank/run.sh hbm 4

# DRAM 2/4/8 rank
bash examples/memory_pool/01_basic/10_bm_matrix_multi_rank/run.sh dram 2
bash examples/memory_pool/01_basic/10_bm_matrix_multi_rank/run.sh dram 4

# lifecycle 100 次循环
bash examples/memory_pool/01_basic/10_bm_matrix_multi_rank/run.sh lifecycle 2
```

用法：`bash run.sh <mode> [rank_size] [store_ip] [store_port]`

| 参数 | 默认 | 说明 |
|------|------|------|
| mode | hbm | hbm / dram / lifecycle |
| rank_size | 2 | HBM 2/4、DRAM 2/4/8、lifecycle 2/4 |
| store_ip | 127.0.0.1 | rank0 配置存储 IP |
| store_port | 24000 | 配置存储 TCP 端口 |

`--build-only` 仅编译到 `/tmp/ex10`，`--run-only` 运行该产物。

## Q&A

- **Q：为何 HBM/lifecycle 用 round-robin 串行写入？**
  A：多 rank 同时写同一目标 GVA 会产生并发写竞争。round-robin 每轮指定单一
  writer 写单一 target，再由 target 校验，避免竞争。lifecycle 每轮
  `writer=loop%worldSize`、`target=(writer+1)%worldSize` 轮转。
- **Q：为何 H2G 用 0xB0 标签前缀，L2G 用 0xA0？**
  A：区分两种写入路径，便于 G2H 校验时判断数据来源是 L2G 还是 H2G。
