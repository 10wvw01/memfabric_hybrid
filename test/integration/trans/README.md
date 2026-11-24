# TRANS 双 rank 集成测试

本目录覆盖 `TransferEngine` 的 17 个公开方法，在 Linux Ascend A2、A3 和 A5 上使用两个健康的 NPU 设备。
PD 传输的源和目标都在 HBM 中。以发起端为本地，同步和异步写为 D2rD，读为 rD2D。
本套在单节点上验证设备侧协议，传输 flags 使用默认值。

## 目录职责

```text
trans/
├── trans_config.py       # 一次 pytest 运行的固定配置与静态校验
├── conftest.py           # 选项、延迟启动 fixture、失败状态及阶段结果
├── trans_runtime.py      # 双 worker、引擎生命周期、控制消息与原生日志审计
├── trans_helpers.py      # 对齐 buffer、注册、数据校验和 ACL stream 操作
├── batch_transfer/       # 批量同步/异步传输与批量注册，001–013
└── transfer/             # 非批量传输、单块注册及引擎生命周期，001–011
```

参照 `bm/copy_data_batch/`，每个文件一个 pytest class，采用三位编号，例如
`batch_transfer/test_batch_transfer_001.py` → `TestBatchTransfer001`。
class 实现 `setup(ctx)`、`run(ctx)`、`teardown(ctx)`，语义化测试方法调用 `trans_pool.run(type(self))`。
worker 执行这些方法；case 决定 API、方向和参数，运行时只管理通用生命周期。
配置在一次 pytest 运行内固定；共享池在首个用例执行时启动，运行结束或首次失败时关闭。
首次失败后的用例标为未执行，诊断单个接口时应另起 pytest 指定文件，保留原分组失败结果。

## 运行

环境需要当前源码构建的 MemFabric、CANN、torch、torch_npu、pytest ≥ 8。
pytest 7 会把 `setup(ctx)` 识别为旧式 setup 钩子，与 case 生命周期冲突。
从仓库根目录执行：

```bash
python3 -m pytest test/integration/trans -v -s --log-cli-level=INFO \
  --trans-protocol device_rdma --trans-devices 2 3
python3 -m pytest test/integration/trans -k async -v -s --log-cli-level=INFO \
  --trans-protocol sdma --trans-devices 2 3
```

单独运行 HBM 批量同步写：

```bash
python3 -m pytest test/integration/trans/batch_transfer/test_batch_transfer_001.py \
  -v -s --trans-protocol device_rdma --trans-devices 2 3
```

`--trans-devices` 的行为见[设备选择](../README.md#设备选择)。worker 继承启动 pytest 时的设备可见范围。
收集用例不初始化设备。
`--trans-timeout` 是有限正秒数，默认 120；禁止 pytest-xdist 并行运行。
默认协议为 A2 `device_rdma`、A3 `sdma`、A5 `device_urma`，可用 `--trans-protocol` 显式指定。
已支持场景的初始化、传输或清理失败会报错，不转为 SKIP/XFAIL。

## 用例编号与 API 覆盖

全部 24 个用例使用本次运行选定的协议。
单块注册、注销、初始化、RPC 端口、销毁和 unInitialize 均纳入 `transfer/`，不会因非传输接口而遗漏。

| 目录 | 编号 | 接口与验证场景 |
| --- | --- | --- |
| batch_transfer | [001](batch_transfer/test_batch_transfer_001.py) | batch_transfer_sync_write，D2rD，块大小为 4、8、12 KiB |
| batch_transfer | [002](batch_transfer/test_batch_transfer_002.py) | batch_transfer_sync_read，rD2D，块大小为 4、8、12 KiB |
| batch_transfer | [003](batch_transfer/test_batch_transfer_003.py) | 批量同步写向量长度不等拒绝，源和目标不变 |
| batch_transfer | [004](batch_transfer/test_batch_transfer_004.py) | 批量同步读向量长度不等拒绝，源和目标不变 |
| batch_transfer | [005](batch_transfer/test_batch_transfer_005.py) | batch_transfer_async_write_submit，HBM 与真实 stream |
| batch_transfer | [006](batch_transfer/test_batch_transfer_006.py) | batch_transfer_async_read_submit，HBM 与真实 stream |
| batch_transfer | [007](batch_transfer/test_batch_transfer_007.py) | batch_register_memory，批量注册 HBM 后执行 D2rD |
| batch_transfer | [008](batch_transfer/test_batch_transfer_008.py) | 批量异步写向量长度不等拒绝，stream 完成同步及数据不变 |
| batch_transfer | [009](batch_transfer/test_batch_transfer_009.py) | 批量异步读向量长度不等拒绝，stream 完成同步及数据不变 |
| batch_transfer | [010](batch_transfer/test_batch_transfer_010.py) | 批量注册的地址/容量向量长度不等拒绝，buffer 不变 |
| batch_transfer | [011](batch_transfer/test_batch_transfer_011.py) | batch_transfer_copy 异步批量写，D2rD，轮询到完成后校验 |
| batch_transfer | [012](batch_transfer/test_batch_transfer_012.py) | batch_transfer_copy 异步批量读，rD2D，轮询到完成后校验 |
| batch_transfer | [013](batch_transfer/test_batch_transfer_013.py) | 异步批量拷贝向量长度不等拒绝，未知 batch id 查询拒绝，源和目标不变 |
| transfer | [001](transfer/test_transfer_001.py) | transfer_sync_write，D2rD，64 KiB |
| transfer | [002](transfer/test_transfer_002.py) | transfer_sync_write，D2rD，1 MiB |
| transfer | [003](transfer/test_transfer_003.py) | transfer_sync_read，rD2D，64 KiB |
| transfer | [004](transfer/test_transfer_004.py) | transfer_sync_read，rD2D，1 MiB |
| transfer | [005](transfer/test_transfer_005.py) | transfer_async_write_submit，HBM 与真实 stream |
| transfer | [006](transfer/test_transfer_006.py) | transfer_async_read_submit，HBM 与真实 stream |
| transfer | [007](transfer/test_transfer_007.py) | register_memory / unregister_memory，注销、重注册后实际传输 |
| transfer | [008](transfer/test_transfer_008.py) | initialize / get_rpc_port，非法参数拒绝、初始化前后端口 |
| transfer | [009](transfer/test_transfer_009.py) | initialize 使用默认可选参数、真实 RPC 端口。SDMA 省略协议参数，Device RDMA 和 Device URMA 显式指定协议 |
| transfer | [010](transfer/test_transfer_010.py) | destroy / unInitialize 重复调用、destroy 后端口为 0、HBM 重建 |
| transfer | [011](transfer/test_transfer_011.py) | 引擎重建后注册同一 HBM 地址并执行 D2rD |

长度不等的拒绝路径在 Python wrapper 中检查，不将非法地址提交给 DMA。
接口存在用例不等于实机通过；报告须区分调用、数据断言、清理和未执行状态。

## 数据与资源语义

Prefill rank 0 发起读写，Decode rank 1 被动。双方先注册，再经 worker 专用 Pipe 交换真实
`127.0.0.1:get_rpc_port()` 与 payload 指针；不通过控制通道传递期望数据。
两端按 seed 和块名独立生成期望值，校验源未改变、目标数据及前后 guard。
NPU 准备完成后显式同步；异步使用真实 ACL stream，确认完成后才销毁。

每个 rank 持有一块可用容量为 8 MiB 的 HBM。每个引擎在首次传输建链前注册四个 2 MiB 对齐区间，
其中一个通过 `register_memory` 注册，另外三个通过 `batch_register_memory` 注册。后续用例从这些区间切出所需大小的 payload 和 guard。
引擎重建后在新链路建立前注册同一块 HBM。测试注销再注册的用例也在建链前运行；`unregister_memory()` 更新本地注册快照，返回成功不证明物理注册释放。
HBM 保留到最后一次 engine destroy / unInitialize 完成。无法确认异步流完成时，不显式销毁相关 engine 和 buffer，
并报告清理失败；worker 退出不代表驱动资源正常释放。

使用 `-s --log-cli-level=INFO` 在终端查看两个 rank 的原生 WARN 及以上日志和 pytest INFO 进度。
成功校验记录 `DATA_VERIFIED`，pytest 各阶段记录 `TRANS_RESULT`。
非零退出码、缺少 `cleanup_done`、强制终止及 SQ/CQ 等原生释放错误均使整次运行失败。
清理错误报告 rank 和原始错误消息，其中保留原生日志提供的返回码。
数据通过、API 失败和清理失败应分别保留，不用独立运行成功覆盖共享引擎运行失败
