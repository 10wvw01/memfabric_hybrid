# TRANS 模式功能测试（全阶段读写闭环）

从仓库根目录执行，需要安装本次构建的 MemFabric Python 包，且 Python 环境可
`import acl`（随 CANN / torch_npu 环境提供）。

脚本按 rank 数各起一个进程，每个 rank 使用一块 16 MiB 的 VMM 设备内存并注册到
TRANS，串行轮转执行以下阶段，任一阶段失败即以非零退出码结束整个脚本：

| 测试项 | 说明 |
|--------|------|
| TestSyncWriteRead | 同步 write 到 peer + verify 数据完整性（L2G） |
| TestAsyncSubmit | 异步 write_submit + stream 同步 + verify（L2G） |
| TestSyncRead | 同步 read 从 peer 读取 + verify 数据完整性（G2L） |
| TestAsyncReadSubmit | 异步 read_submit + stream 同步 + verify（G2L） |
| TestDeregister | deregister_mem 释放已注册内存 |

## 内存后端

设备内存通过 `hybm_alloc_vmm_buffer` 分配（随 Python 包发布的
`libmf_hybm_core.so`，经 ctypes 调用），310P 上使用 HAL 大页分配和映射，注册表
导出 64 位 NONE 共享句柄，与原 C++ 用例保持相同语义。本端填充与校验通过
`acl.rt.memcpy` 完成，异步阶段使用 `acl.rt` 的 stream 提交和同步。

## 进程与连接模型（与原 C++ 用例的差异）

- 进程模型：mpirun 改为 multiprocessing，各 rank 间用 Barrier 完成阶段同步，
  设备内存虚拟地址经共享内存数组交换（交换后校验各 rank 地址非空，各 rank
  的 VA 可以不同，读写使用对端真实地址，不依赖同地址空间假设）。
- 每个 rank 建两个 TransferEngine：`Decode` 角色（接收端，自建配置存储并注册
  本端内存，供对端连接）与 `Prefill` 角色（发起端，按对端会话地址连接对端
  配置存储后发起读写）。两种角色搭配后，读写两个方向都可覆盖；等价的单
  存储双角色（SMEM_TRANS_BOTH）未在 Python 接口开放。
- rank i 使用 dev i，会话地址为 `127.0.0.1:13000+i`，该地址同时是本 rank
  配置存储的监听地址。

## 运行方法

### 2-rank（同卡 die 对 dev0/dev1）

```bash
python3 test/python/trans/trans_all_phase_test.py --ranks 2
```

### 4-rank（跨卡 dev0..dev3）

```bash
python3 test/python/trans/trans_all_phase_test.py --ranks 4
```

参数：

- `--ranks`：rank 数量，2 或 4，默认 2。
- `--timeout`：等待全部子进程退出的总时限（秒），默认 600。

## 预期结果

- 2-rank / 4-rank：每个 rank 输出 `ALL TESTS PASS`，脚本退出码 0。
- 任一 rank 任一阶段失败：该 rank 记录根因日志后退出，其余 rank 在阶段同步处
  中断并退出，脚本退出码非 0；超过时限仍未退出的子进程会被终止。

## 入口与退出状态回归

```bash
python3 -m unittest discover -s test/python/trans -p test_trans_entrypoint.py -v
```

覆盖子进程失败传导到主进程退出码、卡死子进程的终止、数据公式与原 C++ 用例
一致、失败路径日志包含关键参数。
