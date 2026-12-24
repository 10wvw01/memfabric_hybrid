# 310P SHMEM 通知功能测试

构建项目并加载 CANN 和 MPI 环境后，在本目录运行。用 `npu-smi info` 确认所选逻辑设备空闲。
`TEST_DEVICE_BASE` 指定连续逻辑设备的起始编号，默认为 0。测试根据物理设备 ID 检查同卡配对。

## 选择双进程或四进程测试

```bash
# TP2 使用同一张 310P Duo 的两个逻辑设备
TP_SIZE=2 TEST_DEVICE_BASE=2 BLOCKS=8 ROUNDS=600 bash run.sh

# TP4 使用两张 310P Duo，先运行少量轮次
TP_SIZE=4 TEST_DEVICE_BASE=0 ROUNDS=2 bash run.sh

# 只跑指定用例，验证模式切换和重复执行
TP_SIZE=4 TEST_DEVICE_BASE=0 MODES=2,5,0,1,3,4,6,7,8,9,10,11,8,10 ROUNDS=2 bash run.sh
```

默认 TP2，每个 rank 启动 8 个 block，可用 `BLOCKS` 选择 1～8。TP4 每个 rank 固定 3 个 block。
`ROUNDS` 默认为每个用例 600 轮。`IDLE_MS` 指定建池后首次提交前的等待时间，范围 0～60000 毫秒。
`MPI_HOME` 可指定 MPI 目录，`STORE_URL` 可指定配置存储地址。`bash run.sh --build-only` 仅编译。

## 各模式覆盖的通信范围

TP2 默认执行模式 0～9，TP4 默认执行模式 0～11。用 `MODES` 指定逗号分隔的模式编号。
每次启动 kernel 时递增 epoch，信号高 32 位记录 epoch，低 32 位记录轮次。
模式编号只选择操作。可以调整顺序或重复同一模式。

| Mode | 操作 | TP4 范围 |
|---|---|---|
| 0、1 | FP32 COPY 联合通知，同步、NBI | 全互联 |
| 2、3 | FP32 ADD 联合通知，同步、NBI | 两组同卡双向通信 |
| 4 | FP16 ADD，逐轮交替使用同步、NBI | 两组同卡双向通信 |
| 5 | 零长度 PUT 联合通知 | 全互联 |
| 6 | 独立 SET、等待及确认 | 全互联 |
| 7 | 64 次 4 字节 NBI 搬运，交替使用末次携带通知和单独零长度通知 | 全互联 |
| 8、9 | FP32、FP16 GET ADD，交替使用同步和 NBI | 全互联 |
| 10、11 | FP32、FP16 两阶段 AllReduce | 同卡 PUT ADD，跨卡 GET ADD |

全互联模式中每个 block 对应一个对端。远端槽位按发送 rank 在接收方对端列表中的位置计算。
例如 rank 0 的 block 1 与 rank 2 的 block 0 配对，数据、就绪信号、完成信号和消费确认使用对应槽位。
同卡模式中两个 rank 的同号 block 配对。每对 block 独立验算点对点数据，ADD 的目标初值为 3。
模式 8、9 先发布源数据就绪信号。目标端读取对端源数据并累加到本地，校验后双方交换确认，再复用源缓冲区。

## TP4 分两阶段校验 AllReduce

模式 10、11 的每个 block 独立处理 64 个元素。第一阶段按物理卡配对，两个 rank 各自初始化部分和，
再将自己的输入通过 PUT ADD 累加到同卡对端。双方校验部分和，并保留这份数据供其他卡读取。
第二阶段把本地部分和复制到独立的输出区，使用 GET ADD 读取另一张卡的部分和，逐元素校验四个 rank 的总和。
两阶段使用不同的就绪和确认信号，避免提前覆盖对端还在读取的数据。

例如，第一阶段的同卡配对为 0↔1、2↔3 时，第二阶段配对为 0↔2、1↔3。
TP4 首轮按物理设备号核对三个对端的 FP16、FP32 PUT ADD 权限。仅解析队列，不提交跨卡归约请求。详见 [Issue #67](https://gitcode.com/GDD_ESCC/memfabric_hybrid/issues/67)。

## 读取失败信息

每轮先交换就绪信号，再传输数据并逐元素校验。接收方把校验失败写入消费确认的最高位，
发送方看到失败后停止下一轮。信号等待有独立的轮询次数上限。各 rank 汇总 block 状态后决定是否继续。
`stage=payload` 可定位到错误元素的下标、期望值和实际值，`stage=peer-failed` 表示收到了对端失败确认。
`ready-wait`、`data-wait`、`ack-wait` 分别对应等待就绪、数据通知和消费确认。
`phase=1` 表示同卡部分和阶段，`phase=2` 表示跨卡求和阶段，其他模式使用 `phase=0`。
若 Runtime 同步失败，Host 输出 `stream-sync`、模式、epoch 和返回码。
