# C接口

## SHM接口列表

### 9. 310P设备发起SDMA协同（AICore×AICPU）

310P 上通过 `smem_shm_create` 选择 `SMEMS_DATA_OP_SDMA` 时，启用 AICore×AICPU 设备发起协同模式。
数据面由 AICore kernel 中的设备侧接口提交，AICPU 编排 kernel 完成 SDMA 下发；Host 只负责建池和查询协同就绪状态。
编排产物三件套为 `libmf_sdma_orch.so`、`libmf_sdma_orch.json` 和 `libmf_sdma_orch_launch.json`，首次建池时自动部署并校验。

#### SDMA producer配置

`smem_shm_config_init` 将 `smem_shm_config_t::sdmaProducerMask` 初始化为 `0x00FF`。
该字段选择允许提交请求的逻辑 block：bit 0～7 对应 AI Core，bit 8～14 对应 Vector field，bit 15 保留且必须为零。
合法值为 `0x7FFF` 的非零子集，并在 `smem_shm_init` 时校验；配置在一次 SHM 初始化周期内保持不变。

| 接口 | 字段或属性 | 说明 |
|---|---|---|
| C SHM | `smem_shm_config_t::sdmaProducerMask` | 默认 `0x00FF`，不得为零或设置保留位 |
| Python SHM | `ShmConfig.sdma_producer_mask` | 与 C 字段读写同步，默认值和取值范围相同 |
| HYBM | `hybm_options::sdmaProducerMask` | 位于 options 尾部；零值由协同初始化路径转换为默认 `0x00FF` |

#### smem_shm_query_support_data_operation

```c
uint32_t smem_shm_query_support_data_operation(void);
```

返回值包含 `SMEMS_DATA_OP_MTE | SMEMS_DATA_OP_SDMA`。实际建池仍要求设备、拓扑和完整编排产物满足协同模式要求。

#### smem_shm_sdma_get_workspace

查询 SDMA 协同工作区地址，兼作协同模式就绪判定。

```c
void *smem_shm_sdma_get_workspace(smem_shm_t handle);
```

|参数/返回值|含义|
|-|-|
|handle|SHM对象handle|
|返回值|协同工作区设备地址；协同未就绪或handle无效时返回NULL|

引擎层同语义查询接口为 `hybm_sdma_get_info`，其 `hybm_sdma_info_t::workspace` 非零表示协同就绪。

#### 设备侧SDMA接口

AICore kernel 包含 `smem_shm_aicore_base_sdma.h`。`gva` 是建池返回的池基址；重复传输可在 kernel
入口调用 `smem_shm_sdma_ctx(gva)`，再使用对应的 `_at(ctx, ...)` 变体，避免重复读取上下文。

| 接口 | 成功返回的含义 |
|---|---|
| `smem_shm_sdma_put_nbi(gva, src, dst, bytes, op)` | 本端 GM 到远端共享内存的请求已提交 |
| `smem_shm_sdma_get_nbi(gva, src, dst, bytes)` | 远端共享内存到本端 GM 的请求已提交 |
| `smem_shm_sdma_quiet(gva)` | 调用 block 此前提交的全部传输已完成 |
| `smem_shm_sdma_put(gva, src, dst, bytes, op)` | put 与 quiet 均完成 |
| `smem_shm_sdma_get(gva, src, dst, bytes)` | get 与 quiet 均完成 |
| `smem_shm_sdma_put_signal_nbi(...)` | 带远端64位SET通知的put请求已提交 |
| `smem_shm_sdma_put_signal(...)` | 带通知的put及quiet均完成 |
| `smem_shm_sdma_signal_set_nbi(...)` | 独立远端SET通知请求已提交 |
| `smem_shm_sdma_signal_set(...)` | 独立SET通知及quiet均完成 |
| `smem_shm_signal_test(signal, cmp, value)` | 本地通知缓存维护后，比较结果成立 |
| `smem_shm_signal_wait_until(signal, cmp, value, budget)` | 在检测次数预算内等到比较成立 |

上述传输和通知接口返回 `bool`，失败时调用方必须终止当前操作并向上层报告错误。
`op` 默认为 `SMEM_SHM_SDMA_OP_COPY`；put 还支持 `SMEM_SHM_SDMA_OP_ADD_FP16` 和
`SMEM_SHM_SDMA_OP_ADD_FP32`，按浮点逐元素执行 `dst += src`。get 仅支持 COPY。

使用约束：

- 每进程使用一个 SDMA 池；池对称段大小为 2 的幂，地址来自本次建池映射。
- 同一 block 的请求队列由一个执行主体使用，quiet 只覆盖调用 block。
- 地址和长度按4字节对齐；单条请求长度不超过 `UINT32_MAX`。
- 零长度put/get立即成功，保持请求和完成序号不变；零长度put signal只发布通知。
- 远端操作数位于对端有效共享内存中，本端操作数允许普通设备GM。
- NBI源和目标在quiet成功前保持有效；通知槽按8字节对齐并使用独立64字节缓存行。

缓存与完成顺序：

- put：本地生产完成 → 源数据缓存维护 → put → quiet → 源缓冲可复用。
- get：远端源就绪 → 目标缓存维护 → get → quiet → 目标缓存失效 → 本地消费。
- quiet保证GM传输完成；跨rank的数据就绪、消费确认和缓冲复用由应用协议协调。
- 接收方消费put数据前，先确认应用就绪状态，再完成读取前的缓存维护。

`examples/memory_pool/01_basic/08_310p_aicore_aicpu_sdma` 展示单卡双die往返与批量NBI；
`examples/memory_pool/01_basic/09_310p_aicore_aicpu_sdma_4rank` 展示两张卡、每卡两个die的四rank get AllReduce。
部署时应使用同一次构建生成的公开头、Host库和AICPU三件套。运行目录配置见 `docs/environment_variables.md`。
