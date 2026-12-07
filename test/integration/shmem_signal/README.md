# SHMEM 通知功能测试

> **硬件限定**：仅 Ascend 310P3 可运行，需同机两张 310P 卡 + MPI。验证 SHMEM 通知
> （signal）功能，其他 NPU 无此 AICPU 通知路径。

覆盖同步/NBI联合通知、COPY、FP32/FP16归约、独立SET、零长度通知、全部比较条件、
等待失败、非法地址、8个block并发和连续轮次。NBI突发用例提交64个数据请求后再
发布通知，统一quiet，覆盖请求及暂存槽回绕。

接收方看到signal后检查完整数据，随后交换消费完成通知。API或数据检查失败时通过
MPI终止任务。日志由调用方重定向至实验记录目录。

## 环境、构建和运行

需要 Ascend 310P3、CANN、bisheng 和 MPI，编译与运行使用同一套 MPI。

1. 加载 CANN 环境，通过 `npu-smi info` 选择同卡两个空闲 die。

   ```bash
   source /usr/local/Ascend/cann-9.2.1/set_env.sh
   export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.1
   ```

2. 构建主库。

   ```bash
   bash script/build_and_pack_run.sh
   ```

3. 编译测试程序，生成 `/tmp/mf_shmem_signal`。

   ```bash
   bisheng --npu-arch=dav-2002 -O2 -std=c++17 -w \
       -x asc test/integration/shmem_signal/signal_api.asc -x none \
       -o /tmp/mf_shmem_signal -DOMPI_SKIP_MPICXX \
       -I/usr/lib/aarch64-linux-gnu/openmpi/include \
       -I"$ASCEND_HOME_PATH/include" \
       -Isrc/smem/include/host -Isrc/smem/include/device \
       -Wl,--start-group \
           build/src/smem/csrc/libmf_smem.a \
           build/src/hybm/csrc/libmf_hybm_core.a \
           build/src/acc_links/csrc/libacc_tcp_net.a \
           build/src/acc_offload/csrc/libmf_acc_offload.a \
       -Wl,--end-group \
       -L/usr/lib/aarch64-linux-gnu/openmpi/lib -lmpi \
       -L"$ASCEND_HOME_PATH/aarch64-linux/lib64" -lascendcl -lruntime \
       -ldl -pthread -lm
   ```

4. 运行测试。root 用户在 mpirun 后加 `--allow-run-as-root`。

   ```bash
   unset ASCEND_RT_VISIBLE_DEVICES
   export MF_SDMA_ORCH_DIR=build/src/hybm/ops/hybm_kernel
   export LD_LIBRARY_PATH="/usr/lib/aarch64-linux-gnu/openmpi/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
   TEST_DEVICE_BASE=0 BLOCKS=8 ROUNDS=600 \
     mpirun --stdin none -np 2 /tmp/mf_shmem_signal < /dev/null
   ```

TEST_DEVICE_BASE 指定连续设备起始编号；BLOCKS 为 1～8，默认 8；
ROUNDS 是每用例轮数，默认 600。
IDLE_MS 指定建池后、提交首个请求前的空闲时间，范围 0～60000 毫秒，默认 0。
MPI 路径以发行版 openmpi 为例；自装 openmpi 改用 `/usr/local/openmpi/{include,lib}`。
