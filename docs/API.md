# C接口

## SHM接口列表

### 9. 310P设备发起SDMA协同（AICore×AICPU）

SHMEM 统一调用 `smem_shm_init`。在 310P 上，将 `config.sdmaProducerMask` 设置为有效的非零值即可启用设备侧 SDMA。初始化时部署编排 kernel，建池时启动消费请求的 AICPU 任务。AICore 提交请求，AICPU 下发 SDMA。

#### 在初始化时选择 SDMA

```c
smem_shm_config_t config;
int32_t ret = smem_shm_config_init(&config);
if (ret != 0) {
    return ret;
}
config.startConfigStoreServer = (rank == 0);
config.sdmaProducerMask = 0x00FF;
ret = smem_shm_init(url, worldSize, rank, deviceId, &config);
if (ret != 0) {
    return ret;
}
void *gva = NULL;
smem_shm_t pool = smem_shm_create(0, worldSize, rank, 32ULL << 20, SMEMS_DATA_OP_SDMA, 0, &gva);
```

使用前检查 `pool` 和 `smem_shm_sdma_get_workspace(pool)` 均非空。完整的资源释放过程见示例 08。
`smem_shm_config_init` 将 `sdmaProducerMask` 初始化为 0，默认关闭设备侧 SDMA。显式请求 SDMA 时，非 310P 设备、禁用协同或缺少部署产物均返回错误。
`sdmaProducerMask` 的位 0～7 对应 AI Core，位 8～14 对应 Vector，位 15 保留。启用时允许的值为 `0x7FFF` 的非零子集，同一初始化周期内保持不变。
Python 的 `ShmConfig` 同样默认关闭设备侧 SDMA。设置 `config.sdma_producer_mask = 0x00FF` 允许逻辑 block 0～7 提交请求。

从旧版迁移时，请调用 `smem_shm_config_init` 后按字段名赋值。新增字段位于 `startConfigStoreServer` 和 `flags` 之间，按位置初始化的代码需要在 `flags` 前补入掩码。手工填充旧结构体的调用方需要使用新头文件重新编译并初始化该字段。

#### smem_shm_query_support_data_operation

```c
uint32_t smem_shm_query_support_data_operation(void);
```

默认返回 `SMEMS_DATA_OP_MTE`。显式初始化 SDMA 成功后返回 `SMEMS_DATA_OP_MTE | SMEMS_DATA_OP_SDMA`，反初始化后恢复默认值。查询特定池的状态请使用下列接口。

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

- 每进程使用一个 ID 为 0 的 SDMA 池，支持 2～4 个 rank，不能同时选择 RDMA。对称段大小须为 2 的幂。
- 每个 rank 的物理段末尾预留 2 MiB 给编排器。`localSize` 必须大于 2 MiB，可用数据区间为 `[0, localSize - 2 MiB)`。
- 编译设备代码时将 SMEM 设备头文件目录与 HYBM 头文件目录同时加入 include 路径。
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
