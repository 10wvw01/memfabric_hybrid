# 原 SHMEM 接口的单进程双线程通信测试

两个固定设备线程分别调用 `smem_init`、`smem_shm_init`、`smem_shm_create`，通过真实 TCP Store
交换建池信息。设备 kernel 使用各 rank 的池布局提交双向 put、get、通知和 quiet，并检查数据。
每轮由各线程执行原有 destroy/uninit，下一轮在同一进程重新建立通信。

三个启动顺序循环为 rank 1 先、rank 0 先、同时启动；同一 Store 端点用于重复建池。
测试仅使用原有公共 Memfabric 接口。

工作线程在入口通过原有初始化参数传入固定的 rank/device 映射，库负责绑定设备并交换信息。
例如设备 2/3 对应 rank 0/1；系统线程 ID 仅作诊断。进程组织与线程组织使用相同接口，
310P 建池阶段通过 TCP Store 交换主机、进程及设备身份，自动选择适用的内部内存后端。

加载 CANN 环境，并准备包含 `lib64`、`include/smem/host`、`include/smem/device` 和
`hybm/aicpu_kernel` 的配套安装目录：

```bash
cmake -S test/integration/310p_shmem_threaded -B build-threaded-sdma \
  -DCMAKE_BUILD_TYPE=Release -DMEMFABRIC_PREFIX="$MEMFABRIC_HYBRID_HOME_PATH"
cmake --build build-threaded-sdma -j4
export MF_SDMA_ORCH_DIR="$MEMFABRIC_HYBRID_HOME_PATH/hybm/aicpu_kernel"
export LD_LIBRARY_PATH="$MEMFABRIC_HYBRID_HOME_PATH/lib64:$LD_LIBRARY_PATH"
timeout 180s build-threaded-sdma/threaded_sdma_test 2 600 3
```

参数依次为连续设备起点、每次 kernel 的通信轮数、完整会话次数。需要空闲的同卡两个 die。
设置 `STORE_URL` 可指定测试端点；默认依据测试 PID 选择本地端点。INFO 日志记录两个 rank
的独立连接，测试输出记录 PID、线程、rank、设备和数据检查状态。
