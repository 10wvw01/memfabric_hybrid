# 11_trans_mode_lifecycle：TRANS 模式注册-读写-注销全链路验证

> **硬件限定**：仅 Ascend 310P3（Atlas 300I Duo）可运行。依赖 310P TRANS 模式
> 的设备内存注册与跨 rank 虚拟地址交换（其他 NPU 无此 TRANS 路径）。

## 场景

Atlas 300I Duo（Ascend 310P3）上验证 TRANS 模式的完整链路：
register → write → read → verify → deregister。两个 rank 通过 MPI_Allgather
交换设备内存虚拟地址，write/read 的 `remoteAddr` 使用对端真实 VA，
不依赖同地址空间假设。

## 目标

- 验证 TRANS 同步 write 到 peer + 数据完整性校验（L2G）。
- 验证异步 write_submit + stream sync + 校验（L2G）。
- 验证同步 read 从 peer 读取 + 校验（G2L）。
- 验证异步 read_submit + stream sync + 校验（G2L）。
- 验证 deregister_mem 释放已注册内存。
- 验证单 rank 在初始化、创建、分配、读写各阶段失败时通过 MPI_Abort 及时退出
  （由 `test_failure_exit.py` 注入故障覆盖）。

## 使用能力

`hybm_alloc_vmm_buffer`（HAL 大页分配 + 64 位 NONE 共享句柄导出）→
`smem_trans_create`（建 TRANS 通信域，310P3 自动 TopologyPreflight 检查 P2P 槽位）→
`smem_trans_register_mem`（注册本端设备内存）→
`smem_trans_write`/`write_submit`（同步/异步写对端）→
`smem_trans_read`/`read_submit`（同步/异步读对端）→
`smem_trans_deregister_mem`（注销）。

TRANS 按本端驱动逻辑设备编号执行 HAL 导入、映射和访问权限设置；
同卡导入保持本地上下文。ACL 用于本地设备设置、stream 和数据拷贝。

## 规模建议

| rankSize | 拓扑 | 说明 |
|----------|------|------|
| 2 | 同卡 die 对（dev0/dev1） | 基础验证 |
| 4 | 跨卡（dev0..dev3） | P2P 槽位 4 ≤ 8，可行 |
| 8 | 4 卡 | `smem_trans_create` 失败，P2P 槽位预算超限 |

每 rank 注册 16MiB 设备内存，单次读写 16MiB。
测试使用 `SMEM_TRANS_BOTH` 角色，每个 rank 既是 sender 又是 receiver，
`devId = rankId`（rank0→dev0，rank1→dev1，以此类推）。

## 必要条件

- Atlas 300I Duo（Ascend 310P3）+ CANN（`ASCEND_HOME_PATH` 指向安装根）。
- MPI 已安装，编译与启动须同一套。
- 4-rank 跨卡须确保 dev0/dev1 在卡0、dev2/dev3 在卡1。
- `hybm_alloc_vmm_buffer` 在 310P 上使用 HAL 大页分配和映射，注册表导出 64 位
  NONE 共享句柄。普通非 VMM 用户内存继续使用现有 IPC 兼容分支。
- 跨卡测试需 `aclrtMemAttr` ABI 支持（驱动 Innerversion V100R001C10+）。

## 验收标准

1. 2-rank：同步/异步 write、同步/异步 read 全部逐字校验通过，输出 `ALL TESTS PASS`。
2. 4-rank：同上（P2P 槽位 4 ≤ 8）。
3. 8-rank：`smem_trans_create` 失败，日志输出 P2P 槽位预算超限。
4. `test_failure_exit.py`：注册结果不一致用例两端先完成真实注册再向选定 rank
   注入失败，单 rank 失败使 mpirun 非零退出且在等待上限内结束（默认 30 秒）。
5. 数据校验用例跳过指定方向传输并返回成功，示例在数据比较时报错并以非零退出。
6. 无故障对照用例完成八次 16MiB 全量比较，两侧输出 `ALL TESTS PASS`。

## 运行

需先构建主库与 AICPU kernel：

```bash
bash script/build_and_pack_run.sh
```

加载 CANN 环境后运行：

```bash
# 2-rank 同卡 die 对
bash examples/memory_pool/01_basic/11_trans_mode_lifecycle/run.sh 2

# 4-rank 跨卡
bash examples/memory_pool/01_basic/11_trans_mode_lifecycle/run.sh 4
```

用法：`bash run.sh [rank_size] [store_ip] [store_port]`（默认 2 127.0.0.1 24000）。

`--build-only` 仅编译到 `/tmp/ex11`，`--run-only` 运行该产物。

### 失败退出回归验证

在已加载 CANN 和本次构建库的环境中验证错误退出：

```bash
python3 examples/memory_pool/01_basic/11_trans_mode_lifecycle/test_failure_exit.py \
  --binary examples/memory_pool/01_basic/11_trans_mode_lifecycle/run.sh --build-only
# 或直接用已编译产物:
python3 examples/memory_pool/01_basic/11_trans_mode_lifecycle/test_failure_exit.py \
  --binary /tmp/ex11
```

脚本固定使用设备 0/1，执行真实注册及 16MiB 读写，通过临时预加载库注入错误。
注册结果不一致的用例先让两端完成真实注册，再仅向选定 rank 返回失败。
无故障对照使用相同的额外同步，检查正常流程仍能完成。

回归覆盖注册、各类读写、注销及初始化失败；数据校验回归分别跳过同步写、
异步写、同步读、异步读的一个方向并让接口返回成功，两个 rank 分别作为被跳过
的调用方，共覆盖八种情况。
