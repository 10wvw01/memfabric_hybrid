# 测试用例与指标说明

本目录包含 MemCache 和 Mooncake 两条接入方案。阅读结果时，先确认测试对象、模型、源码版本、设备和请求长度，再比较延迟或吞吐。
MemCache 的 vLLM 0.24 实测条件与结果见[迁移报告](memcache/docs/vllm_024_migration_results.md)，
运行方法见[部署说明](memcache/docs/vllm_deployment_flow.md)。Mooncake 的记录属于另一套历史环境，
其测试脚本的当前状态见[Mooncake 说明](mooncake/README.md)。

## 先区分测试测量了什么

| 测试类型 | 实际执行的操作 | 结果回答的问题 |
|---|---|---|
| MemCache 工作负载测试 | 直连存储 API，模拟 prefill/decode 的 KV 写入和读取，不运行模型 | 接口延迟、成功率和读写差异是多少？ |
| vLLM 集成测试 | 启动模型服务，通过 HTTP 发送推理请求 | 接入缓存后的首 token 延迟、命中来源和生成结果是否符合预期？ |

存储操作的耗时与模型请求的 TTFT 是不同的测量对象。工作负载测试即使在函数名中使用 `ttft`，
也只测模拟 KV 读写；模型集成测试还包含调度、计算和响应传输。

## 请求、缓存与并行配置

- **token**：模型处理文本的基本单位。输入 token 数决定需要处理的上下文长度，输出 token 数决定生成长度。
- **prefill（输入预处理）**：模型处理输入 token，生成后续计算需要的缓存。
- **decode（逐 token 生成）**：使用已有缓存逐步生成新 token。这里的 decode 指推理阶段，不是文本编码转换。
- **KV cache**：保存注意力计算产生的 key/value，重复输入前缀时可以复用。混合注意力模型还需要恢复对应的 Mamba 状态。
- **prefix cache（前缀缓存）**：按输入前缀查找可复用的缓存块。可复用长度受块大小、Mamba 状态保存位置等因素影响。
- **本地命中**：复用当前 vLLM 实例持有的缓存块；**外部命中**：通过 connector 从 MemCache 或 Mooncake 读取缓存。
- **TP（张量并行）**：将模型计算分到多个 worker。TP=1 使用一个设备，TP=2 使用两个设备；每个 worker 的编号称为 rank。
  在本文的 310P Duo 配置中，一张物理卡有两个 die，设备 4、5 是同卡的一组。两个设备不等于两张物理卡。
- **HBM / DRAM**：分别指设备内存和主机内存。配置中的容量是缓存池大小，还需要给模型权重、vLLM 缓存和临时计算留出空间。
- **SDMA**：设备的数据搬运机制。协议名 `device_sdma` 描述搬运方式，具体耗时还受数据量、接口调用和同步影响。

<a id="memcache-tests"></a>

## MemCache 的 vLLM 集成测试

当前主测试文件是 [`vllm_simple_test.py`](memcache/cases/python/memcache/integration/vllm_simple_test.py)。
集成测试固定 TP=2，共 2 个用例，按存储规格区分；命中率通过环境变量 `MMC_TEST_HIT_RATIO` 统一调节。
各模型和 TP 的实测完成情况见[迁移报告](memcache/docs/vllm_024_migration_results.md)。
TTFT 采样使用 4096 输入 token、生成 1 token、1 次预热和 10 次正式测量；完整启动参数以迁移报告为准。

### 两种存储规格

| 用例 | marker | 配置文件 | 协议 | HBM | DRAM | 说明 |
|---|---|---|---|---|---|---|
| `test_integration_hit_ttft` | `rank2` | `mmc-local-integration-2rank.conf` | device_sdma | 2GB | 2GB | 设备搬运通道 |
| `test_puredram_hit_ttft` | `rank2` | `mmc-local-puredram-2rank.conf` | host_shm | 0 | 10GB | 仅主机内存作为外部缓存 |

切换规格需要重启 MetaService（协议/容量变更必须重启），每个用例独立管理 MetaService 和 vLLM 生命周期。

### 命中率可调的测量方法

命中率由 `MMC_TEST_HIT_RATIO` 控制（默认 0.5 = 50%，范围 [0.0, 1.0]）：

- **0.0**：测量阶段的请求全部为新输入，对应纯 miss 基线
- **0.5（默认）**：约一半请求命中、一半未命中
- **1.0**：测量阶段的请求全部为预填输入的重发，对应 100% 命中

测量分两阶段：

1. **预填阶段**：发 `round(r·N)` 个唯一 prompt（cache miss），既为后续 hit 预热外部缓存，也记录 miss TTFT 基线样本。
2. **测量阶段**：发 N 个请求 = `round(r·N)` 个预填 prompt 的重发（hit）+ 剩余新 prompt（miss），打乱顺序后逐个发送。

N 为 `MMC_TEST_MEASURED_REQUESTS`（默认 10），r 为目标命中率。每个请求通过 `/metrics` 的本地和外部命中计数增量核对命中来源：命中请求外部增量 > 0、本地增量为 0；未命中请求两者增量为 0。测量结束后用文本输入比较写入前后的生成 token，验证读取缓存后生成结果一致。

这里的"命中"指请求可从外部 MemCache 复用缓存前缀。**miss（未命中）**表示本次没有可复用的缓存前缀，仍要处理完整输入并经过 connector 查询、缓存管理和保存调度。每个命中请求实际复用了多少 token，由外部命中计数记录；由于缓存块和 Mamba 状态需要对齐，重复 4096-token 输入时也可能只复用其可用前缀，仍需计算末尾一部分。

"响应很快"本身不用于判断命中；来源由指标增量确认，正确性由输出 token 确认。

### 本地 prefix cache 的处理

当前 vLLM 0.24 的混合注意力测试使用 Mamba `align` 模式，因此启动时开启本地 prefix cache。
每个延迟请求结束后调用 `POST /reset_prefix_cache?reset_external=false`，只重置本地缓存、保留 MemCache 数据，
确保命中来自外部缓存而非本地复用。重置和命中指标查询位于 TTFT 计时之外。
测试同时检查 HTTP 响应及引擎新增的成功重置日志。TTFT 计时不包含缓存清理、请求结束后的等待及指标查询。

### 共享前缀比例测试

[`prefix_cache_ratio_test.py`](memcache/cases/python/memcache/integration/prefix_cache_ratio_test.py) 测量不同共享前缀比例下的 TTFT，复用 `VLLMBenchmark` 基类。
三种 mode（disabled/native/memcache_dram）依次运行；数据构造、运行方式和结果说明见[共享前缀测试说明](memcache/docs/prefix_cache_ratio_35b.md)。
该脚本通过命令行显式运行，常规 pytest 收集不会触发这组长时间性能测试。

<a id="metrics"></a>

## 性能表中的指标怎么读

**TTFT（Time To First Token）**是从发送请求到收到第一个实际生成 token 的时间，单位通常为 ms。
它包括请求传输、调度、输入处理或缓存恢复，以及首 token 生成和返回。
它与整个回答生成完毕的时间不同。**平均输出 token 间隔**描述生成开始后相邻 token 的耗时，
需要多 token 的流式测量。ITL（Inter-Token Latency）记录相邻 token 的到达间隔；
TPOT（Time Per Output Token）通常用首 token 之后的生成时间除以其余输出 token 数。
生成 1 token 的 TTFT 测试不计算这两个指标。完整请求耗时则计到整个响应结束，
而端到端 TTFT 的终点是首个 token；“端到端”描述计时边界，仍需看具体终点。

**P50**是第 50 百分位数，也就是中位数。将耗时从小到大排序后，它位于样本中间。
例如 `[100, 120, 140, 1000] ms` 的 P50 为 130 ms，平均值为 340 ms。
MemCache 主集成脚本使用线性插值计算百分位数。P90/P99 分别描述较慢的 10%/1% 样本附近的耗时；
只有 10 个测量样本时，P99 接近最大值，需连同样本数一起阅读。

当前集成测试的输出列如下：

| 报告列 | 样本来自哪里 | 用途 |
|---|---|---|
| miss P50 / miss P99 | 预填阶段和测量阶段的新输入请求 | 未命中时的首 token 延迟 |
| hit P50 / hit P99 | 测量阶段重发的预填请求 | 从外部缓存读取后的首 token 延迟 |
| hit/miss 比值 | `hit P50 / miss P50` | 越小表示命中请求相对更快；10% 表示耗时约为 miss 的十分之一 |
| actual hit rate | `命中请求数 / 测量请求数` | 实际命中率，受目标比率和外部写入完成情况影响 |

若 miss P50 为 100 ms、hit P50 为 10 ms，hit/miss 比值为 10%，耗时减少 90%，加速倍数为 10 倍。
迁移报告中保留的基线 P50、MemCache miss P50、配对 miss/hit P50 等列来自早期分项测试方法，
其定义在该报告内就地说明，不与当前统一测量方法的列混用。

`avg` 表示算术平均值，`min/max` 表示最小/最大样本。`pp` 表示百分点：
例如 6.14% 到 10.95% 相差 4.81 个百分点。MB/s 使用十进制字节单位，
MiB/s 使用 `1 MiB = 1024 × 1024 bytes`，比较带宽前要统一单位。
工作负载中的 R² 表示输入数据量与耗时的线性拟合程度，越接近 1，所测样本越符合拟合直线。

<a id="other-tests"></a>

## MemCache 的工作负载测试

工作负载测试直连 `DistributedObjectStore` API（`put_from_layers`/`get_into_layers`），不经 vLLM，使用 `time.perf_counter()` + `torch_npu.npu.current_stream().synchronize()` 精确度量 NPU 异步操作完成时间。共 5 个用例，位于 [`workload/prefill_ttft_test.py`](memcache/cases/python/memcache/workload/prefill_ttft_test.py)：

| 用例 | 如何执行、检查什么 | 能说明什么 |
|---|---|---|
| 单请求 prefill 存储 | 100 次 L2G write（seq_len=4096），记录 P99 | 单次模拟 prefill 写入成本和路径稳定性 |
| 变长输入 | seq_len 512~16384 各档重复写入，计算 R² | 延迟随数据量是否线性扩展 |
| prefill/decode 生命周期 | 1 次 prefill + 256 步 decode 单块追加写入 | 连续更新时能否正确完成存储操作 |
| 缓存读取与写入对照 | 20 轮 miss（写）vs hit（读）配对 | 存储读写延迟差异；没有执行真实模型的 prefill |
| DRAM→HBM 恢复（rewarm） | 50 次 G2L 跨层级读取，先造成容量压力再读取 DRAM 数据 | 从主机内存恢复缓存的行为和耗时 |

这些用例不包含真实模型前向计算，度量的是 KV Cache 存储接口本身的延迟。性能断言在共享设备环境下只告警不中断，主要价值是采集 P50/P90/P99 数据。

<a id="mooncake-tests"></a>

## Mooncake 的测试场景

下表说明 Mooncake 历史方案中各场景的目的。当前仓库没有提交 README 引用的三个 `tests/demo_*.py`，
因此这些说明来自已有方案记录；脚本缺失情况和历史版本见 Mooncake README。

| 场景 | 做法与目的 |
|---|---|
| `single_write` / `single_read` | 两进程之间写入或读取单个缓冲区，比较发送和接收数据 |
| `batch_write` / `batch_read` | 一次传输多个缓冲区，检查每份数据 |
| `async_write` / `async_read` | 提交异步任务，再查询完成状态，确认完成后检查数据 |
| `large_buffer` | 增大缓冲区，检查较大数据量的传输 |
| `multi_segment` | 注册多个独立内存段，再分别传输，检查地址选择 |
| `probe` | 检查两端连通性，再执行传输 |
| `register_unregister` | 注册、取消注册及批量注册，检查内存注册的生命周期 |
| `vllm_baseline` | 不接入外部 KV 传输，检查模型能否加载和生成结果 |
| `vllm_kvboth_mf` | 同一个实例既发送又接收 KV，检查 connector 初始化、注册及推理 |
| `vllm_pd_disagg_mf` | 将 prefill 和 decode 放在两个服务，通过代理路由，检查 KV 交接后的生成 |
| `vllm_kv_offload_mf` | 用 Mooncake Store 保存 KV，再读取重复前缀，检查存储接入 |
| `ttft_baseline` | 不使用外部缓存，测互不重复输入的首 token 延迟 |
| `ttft_store_hit` | 先保存输入，再清本地缓存、重发相同输入，比较未命中与外部命中 |
| `ttft_offload` | 保存一段较长前缀，再发送此前缀加新后缀，观察复用前缀后仍计算后缀的耗时 |

“完全重复输入”描述输入重叠程度。实际复用 token 数还要看缓存块边界、保存状态和命中指标。
外部命中后的端到端 TTFT 仍包含查询、加载、调度及首 token 计算，不能作为单独的内存读取耗时。

## 常见术语

| 原词 | 本文采用的说法和含义 |
|---|---|
| warmup | 预热：正式统计前先执行若干请求，预热样本不计入结果 |
| pre-populate | 预先写入缓存：先执行请求并保存结果，供后续命中测试读取 |
| eviction | 缓存迁移或淘汰：容量不足时向下一存储介质搬迁，或回收条目 |
| rewarm | 从 DRAM 恢复到 HBM，以便后续复用 |
| offload | 将当前 vLLM 实例的 KV 保存到外部缓存，供以后加载 |
| watermark | 容量使用比例：如使用量达到配置比例时触发迁移 |
| key / blob | 缓存条目标识 / 实际存储的数据对象 |
| block | 缓存管理的一块数据，对应一定数量的 token；按缓存配置分配 |
| L2G / G2L | 本地缓冲区写到 MemCache / 从 MemCache 读回本地缓冲区 |
| fallback | 原路径失败后改用另一条实现，具体采用哪条路径需看日志 |
| Marker | 用于确认组件初始化或调用路径的日志标记 |

## 为什么部分 IPv6 单元用例仍会等待

IPv6 是否跳过由各用例自行判断。`smem_trans_create_success_ipv6` 等成功通信用例会检查
`IsIpv6LoopbackAvailable()`，不满足时跳过；当前的 `smem_trans_register_mem_failed_invalid_param_ipv6`
和 `smem_trans_batch_write_failed_invalid_param_ipv6` 没有同样的跳过判断，会先尝试建立配置存储连接。
本次日志中它们各等待约 127 秒后通过，成功通信类 IPv6 用例则跳过。这是用例实现的差别。
