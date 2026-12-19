# 310P SHMEM 通知功能测试

构建项目并加载 CANN 和 MPI 环境后，在本目录运行。用 `npu-smi info` 确认所选逻辑设备空闲。
`TEST_DEVICE_BASE` 指定连续逻辑设备的起始编号，默认为 0。测试根据物理设备 ID 检查同卡配对。

初始化 SHMEM 前，每个 rank 在本地设备上异步复制 256 字节并校验数据。同步超时时间为 5 秒。
所有 rank 通过后才开始通信。若日志出现 `stage=local-copy`，请根据 `device` 和 `step` 排查对应设备的本地复制。

## 选择双进程或四进程测试

```bash
# TP2 使用同一张 310P Duo 的两个逻辑设备
TP_SIZE=2 TEST_DEVICE_BASE=2 BLOCKS=8 ROUNDS=600 bash run.sh

# TP4 使用两张 310P Duo，先运行少量轮次
TP_SIZE=4 TEST_DEVICE_BASE=0 ROUNDS=2 bash run.sh

# 只跑指定用例，验证模式切换和重复执行
TP_SIZE=4 TEST_DEVICE_BASE=0 MODES=2,5,0,1,3,4,6,7,0 ROUNDS=2 bash run.sh
```

默认 TP2，每个 rank 启动 8 个 block，可用 `BLOCKS` 选择 1～8。TP4 每个 rank 固定 3 个 block。
`ROUNDS` 默认为每个用例 600 轮。`IDLE_MS` 指定建池后首次提交前的等待时间，范围 0～60000 毫秒。
`MPI_HOME` 可指定 MPI 目录，`STORE_URL` 可指定配置存储地址。`bash run.sh --build-only` 仅编译。

## 各模式覆盖的通信范围

`MODES` 默认为 `0,1,2,3,4,5,6,7`。每次启动 kernel 时递增 epoch，信号高 32 位记录 epoch，低 32 位记录轮次。
模式编号只选择操作。可以调整顺序或重复同一模式。

| Mode | 操作 | TP4 范围 |
|---|---|---|
| 0、1 | FP32 COPY 联合通知，同步、NBI | 全互联 |
| 2、3 | FP32 ADD 联合通知，同步、NBI | 两组同卡双向通信 |
| 4 | FP16 ADD，逐轮交替使用同步、NBI | 两组同卡双向通信 |
| 5 | 零长度 PUT 联合通知 | 全互联 |
| 6 | 独立 SET、等待及确认 | 全互联 |
| 7 | 64 次 4 字节 NBI 搬运，交替使用末次携带通知和单独零长度通知 | 全互联 |

全互联模式中每个 block 对应一个对端。远端槽位按发送 rank 在接收方对端列表中的位置计算。
例如 rank 0 的 block 1 与 rank 2 的 block 0 配对，数据、就绪信号、完成信号和消费确认使用对应槽位。
同卡模式中两个 rank 的同号 block 配对。每对 block 独立验算点对点数据，ADD 的目标初值为 3。
跨卡 Inline ADD 和多个发送方对同一地址的联合累加不在本用例覆盖范围内。

## 读取失败信息

每轮先交换就绪信号，再传输数据并逐元素校验。接收方把校验失败写入消费确认的最高位，
发送方看到失败后停止下一轮。信号等待有独立的轮询次数上限。各 rank 汇总 block 状态后决定是否继续。
`stage=payload` 可定位到错误元素的下标、期望值和实际值，`stage=peer-failed` 表示收到了对端失败确认。
`ready-wait`、`data-wait`、`ack-wait` 分别对应等待就绪、数据通知和消费确认。
若 Runtime 同步失败，Host 输出 `stream-sync`、模式、epoch 和返回码。
