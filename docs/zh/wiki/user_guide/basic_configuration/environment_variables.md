# 环境变量说明

本文档列出 MemFabric_Hybrid 使用的所有环境变量及其用途。

## 运行时环境变量

以下环境变量在程序运行时读取，用于控制运行时行为：

分离部署的 `host_shm:device_rdma` Provider 在默认线程内存策略下，自动将新建共享池交错分配到允许的 NUMA 内存节点，建池后恢复线程策略。已有显式 NUMA 策略及 HYBM NUMA 性能模式保持原行为；融合部署不进入该建池分支，无需额外调优开关。

| 环境变量名 | 默认值                                                | 说明                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
|-----------|----------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `MEMFABRIC_PROVIDER_PORT` | 随机可用端口 | 分离部署时 Provider 的 TCP 监听端口，可指定为 `[1, 65535]`。 |
| `CUDA_HOME` | 无（必填）                                              | GPU环境下CUDA安装路径，用于加载CUDA动态库。NPU环境无需设置。                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `ASCEND_HOME_PATH` | 无（必填）                                              | NPU环境下Ascend安装路径，用于加载CANN动态库。GPU环境无需设置。                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `MF_HYBM_USE_HCOMM_AICPU` | false                                              | 设为`true`时绕过SoC判断，在任意SoC自动安装HCOMM AICPU kernel。                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `ASCEND_RT_VISIBLE_DEVICES` | 无                                                  | 设备可见性控制，用于将物理设备ID映射为逻辑设备ID。格式如`0,1,2,3`（逗号分隔、升序，不支持`0-7`这种范围写法）。分离部署时 Provider 绑定进程可见的全部 NPU，多个 Provider 共机时通过该变量划分各自接管的 NPU。                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `HCOM_MAX_SLICE_SIZE` | NPU: 1MB<br>其他: 1GB                                | HCOM传输最大切片大小（字节），控制单次传输数据分片上限。适用于HOST_RDMA/HOST_TCP/HOST_URMA传输模式。                                                                                                                                                                                                                                                                                                                                                                                                        |
| `HCOM_RECV_DATA_SIZE` | NPU: 1MB+1KB<br>其他: 1MB+1024                       | HCOM接收数据缓冲区大小（字节）。建议设置为`HCOM_MAX_SLICE_SIZE + 1024`。                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `MEMFABRIC_HYBRID_AIV_DIRECT_SDMA_AIV_COUNT` | 4                                                   | AIV Direct SDMA 使用的 AIV 数量，范围为 1-48。仅在显式指定 `COPY_AIV_DIRECT_SDMA_FLAG` 时生效。                                                                                                                                                                                                                                                                                                                                                                                     |
| `MF_HYBM_RDMA_SWAP_SPACE_SIZE` | device_rdma: 0<br>host_rdma: 1GB(NPU/GPU),4GB(CPU) | RDMA交换空间大小（单位MB），用于host_rdma/device_rdma数据传输的中转内存。device_rdma在A5配置非0空间时固定使用 `aclrtMalloc(ACL_MEM_MALLOC_HUGE_FIRST \| ACL_MEM_TYPE_HIGH_BAND_WIDTH)` 分配HBM，并以 `REG_MR_FLAG_HBM` 注册；分配或注册失败直接报错，不回退DRAM。非A5保留HAL DRAM分配、卡侧注册及释放。空间默认0，不改变强制中转默认关闭。                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `MF_HYBM_URMA_SWAP_SPACE_SIZE` | 0                                                  | URMA交换空间大小（单位MB），用于device_urma数据传输未注册内存的中转内存。设为0时跳过交换空间分配，未注册内存路径将直接返回错误。                                                                                                                                                                                                                                                                                                                                                                                                 |
| `MF_HYBM_RDMA_FORCE_UNREGISTERED` | 0 | device_rdma 强制本地未注册内存处理，跳过直传注册检查，单条复制和各方向批量复制沿用未注册中转路径。启用强制中转时，远端 LD2GH / GH2LD 批量复制统一使用双缓冲 swap 流水，不再按交换空间的 mmap/HBM 类型门控，本地 staging 按输入条目逐段提交，不合并相邻本地地址，远端连续请求仍按槽合并；读流水先提交当前槽本地异步拷贝，再读取下一槽，与本地拷贝重叠；A5固定使用HBM swap，按输入条目调用D2D `aclrtMemcpyAsync`；非A5 DRAM swap保留 `halHostRegister(HOST_MEM_MAP_DEV)` 及解除注册；本地 staging 统一按输入顺序逐条调用 `aclrtMemcpyAsync`，不使用批量接口或描述符拆批，不合并本地地址；调用失败记录 ERROR 后排空，不重复提交可能已在途的请求，其他平台保留原未注册中转路径。每槽起始大小固定8 MiB，遇到本批更大的单段时按4 KiB向上对齐增大，实际容量不超过 swap 总量一半（向下4 KiB对齐）；小批次和正好一槽的请求也走流水。槽容量为0或任一条目超过交换池总量一半的对齐容量时，在提交搬运前记录 ERROR 并返回 `BM_INVALID_PARAM`，不拆分单条请求或退回串行路径。成功返回前等待全部复制完成；中转或远端调用失败且无法确认完成时保留本批 swap 分配至实例销毁，返回原始错误并记录 ERROR，避免后续复用仍在途的内存。默认关闭，支持旧名称 `HYBM_RDMA_FORCE_UNREGISTERED`。启用时须配置非0的 `MF_HYBM_RDMA_SWAP_SPACE_SIZE`（单位MB），否则初始化记录 ERROR 并返回 `BM_INVALID_PARAM`。 |
| `MF_HYBM_ENABLE_4K_PAGE` | 0                                                  | RMDA场景默认拦截4K页，设为非0值时，开放支持。                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `MF_HOST_SHM_USE_MEMFD` | 0                                                  | HOST_SHM段本端内存申请开关。设为`1`时优先尝试`memfd_create(MFD_HUGETLB)`申请匿名大页（容器内无需挂载`/dev/hugepages`，但跨进程import需经`/proc/<pid>/fd/<fd>`打开，要求各rank共享PID命名空间，如容器以`--pid=host`启动且运行uid一致）。 |
| `MF_DEVICE_UB_QOS` | 0                                                  | device_urma 的 HCOMM channel QoS，取值范围0-7，数值越大优先级越高；非法值回退为0。                                                                                                                                                                                                                                                                                                                                                                                                            |
| `MF_DEVICE_RDMA_QOS` | 无（未配置） | device_rdma 的 HCOMM channel QoS，取值范围 0-7，数值越大优先级越高。仅 A5（950）生效：HCOMM 会按该档位映射出 SL/TC 并覆盖 `HCCL_RDMA_TC`/`HCCL_RDMA_SL`；A2（910B）上该项会被忽略。未配置或非法值时回退使用 `HCCL_RDMA_TC`/`HCCL_RDMA_SL`。 |
| `HCCL_RDMA_TC` | 132 | device_rdma 的 RoCE Traffic Class，范围 0-255 且必须为 4 的倍数（DSCP << 2）。未配置 `MF_DEVICE_RDMA_QOS` 时生效；A2 始终使用该值。非法值告警并回退 132。native RDMA 与 HCOMM 路径共用该变量。 |
| `HCCL_RDMA_SL` | 4 | device_rdma 的 RoCE Service Level，范围 0-7。与 `HCCL_RDMA_TC` 一起生效/回退；A5 配置了 `MF_DEVICE_RDMA_QOS` 时会被 QoS 的映射结果覆盖。非法值告警并回退 4。 |
| `MF_DEVICE_URMA_ENABLE_UBOE` | 0                                                  | 控制是否在 `DEVICE_URMA` 初始化时使用 UBoE 协议（UBoE 不再是独立的 dataOp 配置项）。设为 `1` 时，若当前机型协议表包含 UBoE 则优先选择 UBoE，否则记录 WARN 并回退到机型默认协议；未设置或设为 `0` 时，按机型协议表的默认优先级选择协议。其他取值视为未开启。 |
| `MF_HYBM_RDMA_USE_HCOMM` | 0                                                  | HCOMM传输开关（仅 `DEVICE_RDMA` 路径生效）。<br>**默认关闭（0）**：无论CANN版本，`DEVICE_RDMA`一律走native RDMA传输（`RdmaTransportManager`），动态注册内存天然支持，无需中转。<br>**置1**：恢复CANN版本判断——CANN ≥ 9.1（ACL ≥ 1.17）时走HCOMM传输（`DeviceRdmaHcommTransportManager`），否则仍走native RDMA。<br>**限制**：A2（Ascend 910B）走HCOMM时，channel MR表为创建时快照（`AicpuTsRoceChannel` 不支持运行时 `UpdateMemInfo`），join后动态注册的内存（如vLLM KV cache）暂不支持直传，此时**必须同时设置 `MF_HYBM_RDMA_FORCE_UNREGISTERED=1` 走swap中转**。A5（Ascend 950）URMA通道支持动态MR更新，不受此限制。 |
| `MF_LOG_LEVEL` | 无                                                  | MemFabric日志级别，取值范围0-4（0:DEBUG, 1:INFO, 2:WARN, 3:ERROR, 4:OFF）。**仅Python接口下生效，bm/shm场景不生效。**                                                                                                                                                                                                                                                                                                                                                                              |
| `MF_CONFIG_STORE_URL` | 无（必填）                                              | MemFabric Store URL，用于Transfer Engine初始化时连接配置存储。格式如`tcp://ip:port`。                                                                                                                                                                                                                                                                                                                                                                                                       |
| `MF_CONFIG_STORE_PORT_START` | 9000                                               | Config Store可用端口范围起始值，与`MF_CONFIG_STORE_PORT_END`配合使用。TransferEngine在`session_id`未指定端口（如`ip`/`ip:0`）时自动选端口亦使用此范围。                                                                                                                                                                                                                                                                                                                                                         |
| `MF_CONFIG_STORE_PORT_END` | 65535                                              | Config Store可用端口范围结束值。                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `MF_CONFIG_STORE_HEARTBEAT_TIMEOUT_S` | 60                                                 | Config Store 服务端心跳超时（秒），范围 0～3600（1 小时）；0 表示永不超时。 |
| `MF_CONFIG_STORE_LINK_RETRY_TIMEOUT_S` | 2                                                  | Config Store 服务端链路中间态（EXCHANGING/EXCHANGED/CONNECTING）重发超时（秒），范围 1～600（10 分钟）；等待超过该时间仍未收到 ACK 则重发该链路，最多 10 次后降级为 IDLE。 |
| `MF_SOCKET_URL` | 无                                                  | 调试用的socket URL，覆盖 config store 的连接地址。                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `MF_TRANSPORT_MANAGER` | 无                                                  | 传输管理器选择，用于调试指定传输层实现。                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `MF_TRANS_THREAD_NUM` | 4                                                  | TRANS异步批量拷贝任务的后台执行线程数；取值为0或非法值时回退为默认值4。                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `MF_GROUP_JOIN_MAX_TIMEOUT` | 600                                                | 集群加入最大超时时间（秒），适用于BM和Transfer模块的Join操作。                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `MF_GROUP_RETRY_TIME` | 5                                                  | 集群更新（GroupUpdate）重试次数，适用于BM和Transfer模块。                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `MF_QP_READY_CHECK_TIMEOUT_BASE` | 100 | Device RDMA QP、Device URMA/UBOE channel 就绪检查的基础等待时间（秒）。总预算为基础时间加每个参与检查 rank 的 100ms；URMA/UBOE 的 rank 数按已有的非自身有效 channel 计算。需在进程启动前设置；超时保留连接资源供后续请求继续检查。该预算不覆盖整个 Join，也不能抢占单次底软调用。 |
| `MF_NPU_RDMA_SEND_CQ_DEPTH` | 16384                                              | Device RDMA 发送CQ（Completion Queue）深度，有效范围64-32768。                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `MF_NPU_RDMA_RECV_CQ_DEPTH` | 16384                                              | Device RDMA 接收CQ深度，有效范围64-32768。                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `MF_NPU_RDMA_MAX_SEND_WR` | 32767                                              | Device RDMA 发送WQ深度（max_send_wr），有效范围64-32767。                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `MF_NPU_RDMA_MAX_RECV_WR` | 32767                                              | Device RDMA 接收WQ深度（max_recv_wr），有效范围64-32767。                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `MF_ACC_CHECK_PERIOD_HOURS` | 168                                                | 控制路径SSL证书定期检查周期（小时），有效范围24-720。                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `MF_ACC_CERT_CHECK_AHEAD_DAYS` | 30                                                 | 证书提前检查天数，在证书过期前多少天开始告警，有效范围7-180。                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `MF_HCOM_CQ_DEPTH` | 无                                                  | HCOM完成队列深度，设置后覆盖默认值。                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `MF_HCOM_SQ_SIZE` | 无                                                  | HCOM发送队列大小，设置后覆盖默认值。                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `MF_HCOM_RQ_SIZE` | 无                                                  | HCOM接收队列大小，设置后覆盖默认值。                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `MF_HCOM_PREPOST_SIZE` | 无                                                  | HCOM预投递大小，设置后覆盖默认值。                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `MF_HCOM_MAX_SEND_RECV_DATA_CNT` | 无                                                  | HCOM最大发送接收数据计数，设置后覆盖默认值。                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `MF_HYBM_RDMA_USE_AICPU` | 1                                                  | 设置为1时，device_rdma协议使用AICPU算子下发方式进行传输，设置为0时走非AICPU传输通道。注意：当同时设置MF_HYBM_RDMA_USE_HCOMM时，优先走HCOMM传输                                                                                                                                                                                                         |
| `MF_HYBM_SDMA_AICPU_CHANNEL_COUNT` | 48 | AICPU SDMA 单批次并行使用的 STARS channel 数量上限，有效范围1-48，仅在显式指定 `COPY_AICPU_SDMA_FLAG` 时生效。实际数量按本批 SQE 数与通道环深自动选择：每通道不超过环深减 2 个 SQE，避免 kernel 内刷环等待；每通道至少分摊 8 个描述符，摊薄 doorbell 开销；且不超过本批描述符数。 |

## 构建时环境变量

以下环境变量在编译构建时读取，用于控制构建行为：

| 环境变量名 | 默认值 | 说明 |
|-----------|-------|------|
| `MEMFABRIC_VERSION` | 无（必填） | 构建版本号，用于生成whl包版本。**仅构建Python whl包时需要，C++构建不需要。** |
| `BUILD_OPEN_ABI` | OFF | 是否使用开放ABI（`_GLIBCXX_USE_CXX11_ABI`）。ON表示使用C++11 ABI。 |
| `BUILD_MODE` | RELEASE | 构建模式。可选值：RELEASE、DEBUG、ASAN。 |
| `ENABLE_PTRACER` | ON | 是否启用ptracer性能打点工具。 |
| `XPU_TYPE` | NPU | 异构设备类型。可选值：NPU、GPU、NONE。 |
| `MF_UT_BUILD_TYPE` | ASAN | `run_ut.sh` 的 UT 构建类型（即 `CMAKE_BUILD_TYPE`）。**aarch64 上 ASAN 不稳**（mockcpp `JmpCode` 钩子 + 假栈导致 `stack-use-after-return` 误报、函数入口栈插桩 SEGV），本地迭代建议 `MF_UT_BUILD_TYPE=DEBUG`（仍带 gcov 覆盖率门槛，sanitizer 留给 CI）。 |

## 安装脚本环境变量

| 环境变量名 | 说明 |
|-----------|------|
| `ASCEND_TOOLKIT_HOME` | Ascend Toolkit安装路径，安装脚本检查用。 |

## 使用示例

### NPU环境运行前设置

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit
export MF_LOG_LEVEL=1
export HCOM_MAX_SLICE_SIZE=$((128*1024))
export HCOM_RECV_DATA_SIZE=$((128*1024+128))
export MF_HYBM_RDMA_SWAP_SPACE_SIZE=$((128))
```

### GPU环境运行前设置

```bash
export CUDA_HOME=/usr/local/cuda
export MF_LOG_LEVEL=1
```

### 无卡环境（NONE）运行前设置

```bash
export MF_LOG_LEVEL=1
export HCOM_MAX_SLICE_SIZE=$((128*1024))
export HCOM_RECV_DATA_SIZE=$((128*1024+128))
export MF_HYBM_RDMA_SWAP_SPACE_SIZE=$((128))
```

## DEVICE_RDMA 传输路径选择（HCOMM vs native）

`DEVICE_RDMA` 设备侧传输路径由 `MF_HYBM_RDMA_USE_HCOMM` 开关决定，与CANN版本共同决定实际使用哪条实现：

| `MF_HYBM_RDMA_USE_HCOMM` | CANN版本 | 实际传输实现 | 动态注册内存支持 |
|--------------------------|---------|-------------|----------------|
| 0（默认） | 任意 | native RDMA（`RdmaTransportManager`） | ✅ 天然支持（实时查MR表），无需中转 |
| 1 | ≥ 9.1（ACL ≥ 1.17） | HCOMM（`DeviceRdmaHcommTransportManager`） | ❌ A2需中转（见下） |
| 1 | < 9.1 | native RDMA | ✅ 同上 |

### HCOMM 路径的限制（A2 / Ascend 910B）

- A2 的 HCOMM channel 类为 `AicpuTsRoceChannel`，MR表在channel创建时一次性快照冻结，且不支持运行时 `UpdateMemInfo`（基类空实现）；
- join 后动态注册的内存（如 vLLM 动态 KV cache）不在快照中，暂不支持直传；
- **必须同时设置**：

  ```bash
  export MF_HYBM_RDMA_USE_HCOMM=1
  export MF_HYBM_RDMA_FORCE_UNREGISTERED=1   # 强制走swap中转兜底
  export MF_HYBM_RDMA_SWAP_SPACE_SIZE=2048   # 中转所需的swap空间（MB）
  ```

- native RDMA 路径无此限制，无需设置中转相关变量。

<a id="mf-hybm-rdma-use-aicpu"></a>

### native RDMA 的 AICPU 直发开关（`MF_HYBM_RDMA_USE_AICPU`）

在 native RDMA（`RdmaTransportManager`，即 `MF_HYBM_RDMA_USE_HCOMM=0`）路径下，可用 `MF_HYBM_RDMA_USE_AICPU` 选择 QP 管理方式：

| `MF_HYBM_RDMA_USE_AICPU` | QP 管理 | 说明 |
|-------------------------|---------|------|
| 0 | `JoinableRanksQpManager` | 普通 RC QP，host 侧填 WQE + STARS 门铃 |
| 1（默认）| `AicpuJoinableRanksQpManager` | **AI QP**（`RaQpAiCreate`），队列信息（`AiQpRMAQueueInfo`）下发 device，供 AICPU kernel 直接构造 WQE 并敲 NIC 门铃 |

  ```bash
  export MF_HYBM_RDMA_USE_AICPU=1
  ```

- 仅在 `HYBM_TYPE_HOST_INITIATE`（非 `HYBM_TYPE_AI_CORE_INITIATE`）路径生效；`AI_CORE_INITIATE` 本身已使用 `FixedRanksQpManager`（同样走 AI QP）。
- 仅作用于 native RDMA；当 `MF_HYBM_RDMA_USE_HCOMM=1` 且 CANN ≥ 9.1 时，`DEVICE_RDMA` 已改走 HCOMM，本开关不生效。
- 初版状态：AI QP 创建与设备侧队列信息下发已实现；数据面（AICPU kernel 下发与完成检测）仍在推进中。

### A5（Ascend 950）URMA 通道

- A5 的 `DEVICE_URMA` 走 `DeviceUrmaTransportManager`，channel 类为 `AicpuTsUrmaChannel`，**支持运行时动态MR更新**（完整实现 `UpdateMemInfo`）；
- 不受 `MF_HYBM_RDMA_USE_HCOMM` 开关影响，无需中转。
