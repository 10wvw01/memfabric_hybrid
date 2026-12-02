# vLLM TTFT 测试环境部署包

测试用例、TTFT/P50 和常用术语见[测试说明](../TEST_GUIDE.md)。

从指定上游仓库获取分支、构建安装，然后在**打包目录内**运行测试。集成测试保留在本目录。前置条件、部署与运行测试、异常排查的详细操作见 [部署流程](docs/vllm_deployment_flow.md) 和 [异常排查指南](docs/troubleshooting.md)。

## 目录结构

```
memcache/
├── README.md
├── setup.sh                 # 部署脚本：获取指定上游分支并构建安装
├── verify.sh                # 验证部署结果
├── run_test.sh              # 统一测试运行脚本（workload / integration / largecap / puredram）
├── check_env.sh             # 启动前驱动健康预检（256MB D2D 拷贝测延迟）
├── start_service.sh         # 启动 MetaService + vLLM（支持 --detach 后台模式）
├── pytest.ini               # pytest 配置（注册 marker：rank1 / rank2 / rank4 / workload）
├── source_repos.sh          # 上游仓库与分支同步
├── source_manifest.py       # 提交版本、构建产物和加载路径核对
├── cases/
│   ├── config/
│   │   ├── mmc-local-workload.conf             # MemCache 工作负载测试配置
│   │   ├── mmc-local-integration-2rank.conf          # vLLM 集成测试 2-rank 配置 (integration 规格)
│   │   ├── mmc-local-largecap-2rank.conf       # 大容量配置 (3GB HBM + 10GB DRAM, TP=2)
│   │   └── mmc-local-puredram-2rank.conf       # 纯 DRAM 配置 (0 HBM + 10GB DRAM, TP=2)
│   └── python/memcache/
│       ├── workload/                          # MemCache 工作负载测试（5 个核心场景）
│       │   ├── prefill_ttft_test.py
│       │   └── llm_workload_simulator.py
│       └── integration/
│           ├── vllm_simple_test.py       # 3 规格 TP=2 命中率可调 TTFT 功能验证（integration/largecap/puredram）
│           └── prefix_cache_ratio_test.py     # 共享前缀命中率 TTFT 脚本（复用 VLLMBenchmark）
├── aux_scripts/             # 辅助脚本（环境清理、故障复现）
│   ├── clean_stale_env.sh
│   ├── repro_207001.c / repro_207001_run.sh
│   ├── repro_store_init_207001.py
│   └── repro_sdid_207000.py / run_sdid_207000.sh
├── retest_logs/             # 复测日志和 manifest 记录
└── docs/
    ├── vllm_simple_test_report.md       # 历史测试报告
    ├── vllm_deployment_flow.md            # 部署流程
    ├── vllm_024_migration_results.md      # 310P 迁移结果
    └── troubleshooting.md                 # 异常排查指南（含历史问题记录）
```

## 基准信息

| 项目 | 基准 |
|------|------|
| memcache | `GDD_ESCC/memcache` 的 `trunk_for_escc_v1.2.1` |
| memfabric_hybrid | `GDD_ESCC/memfabric_hybrid` 的 `trunk_for_escc_v1.2.0` |
| vLLM-Ascend | `GDD_ESCC/vllm-ascend` 的 `trunk_for_escc_v24.0` |
| vLLM | `v0.24.0`（`ee0da84a`） |

## 310P 迁移验证状态

当前使用原版 vLLM 0.24，适配集中在 vLLM-Ascend、MemCache 和 MemFabric。两个模型为 `Qwen3.5-4B-W8A8-310P` 和 `Qwen3.6-35B-A3B-w8a8`。最终代码的测试结果以 [迁移报告](docs/vllm_024_migration_results.md) 为准，旧实验不计为本版本通过结果。TP=4 按用户要求暂停。

测试开启本地 prefix cache 以使用原版 vLLM 的 Mamba `align` 路径。原有三项延迟测试在请求结束后清除本地 prefix cache、保留外部 MemCache；新增缓存来源测试保留本地缓存，分别核对本地、外部和混合命中的指标增量与生成结果。原生 prefix cache 对照不接外部 connector，保留本地缓存并验证本地命中。重置操作在 TTFT 计时之外执行，测得的是串行首 token 延迟。

MemFabric 使用远端 VA 管理区，通过 HAL 远端模式预留窗口，再由 ACL 分配和映射物理页；线程执行 ACL 操作前检查设备和上下文。`host_shm` 需要足够的 `/dev/shm` 容量，运行前检查。

## 上游实现说明

### MemCache Python 绑定

| 文件 | 修改内容 |
|------|---------|
| `src/memcache/csrc/python_wrapper/pymmc.cpp` | pybind11 枚举参数 `static_cast<int32_t>` 适配 |

**为什么需要：** `pymmc.cpp` 中 10 处 `py::arg("direct") = SMEMB_COPY_G2H` 使用 C 枚举值作为 pybind11 默认参数。pybind11 在运行时 `import` 时尝试将枚举值转换为 Python 对象，但 `SMEMB_COPY_*` 所属的 C 风格 `typedef enum` 未向 pybind11 注册类型，导致 `ImportError: could not convert default argument into a Python object (type not registered yet?)`，`memcache_hybrid` 模块完全无法导入。加 `static_cast<int32_t>()` 将枚举值显式转为 `int32_t`（已注册类型），解决导入失败。

**编译影响：** 无。C++ 编译器允许枚举到 `int32_t` 的隐式转换，原默认参数也能通过 C++ 编译，问题仅在 `python3 -c "from memcache_hybrid import ..."` 时触发。

### memfabric_hybrid 子模块

MemFabric 从 `GDD_ESCC/memfabric_hybrid.git` 获取 `trunk_for_escc_v1.2.0`，并切换到该分支。窗口由地址管理器选择并精确预留，执行线程检查 ACL 上下文。构建后安装本次产物，并由 `verify.sh` 比较已安装运行库与构建文件的 SHA256。


### vLLM-Ascend 适配

| 文件 | 修改内容 |
|------|---------|
| `vllm_ascend/_310p/model_runner_310p.py` | 310P 允许 AscendStoreConnector + MemCache，保留其他 connector/backend 检查 |
| `vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py` | 使用 0.24 的 hash block size 解析；未满足 2 MiB 起始对齐时保留原区域 |
| `vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/memcache_backend.py` | 协议读取、ACL 设备初始化、缓存区域注册日志 |
| `vllm_ascend/patch/platform/patch_kv_cache_coordinator.py` | 使用包含 Mamba 状态的共同有效前缀，按缓存组返回命中 token 数 |
| `csrc/moe/chunk_fwd_o/op_kernel/arch20/compat_310p.h` | Bisheng 编译器已有 bf16 类型时避免重复定义，保留 310P 转换 shim |
| `csrc/moe/chunk_gated_delta_rule_fwd_h/op_kernel/arch20/compat_310p.h` | 同上 |
| `csrc/moe/chunk_gated_delta_rule_compute_wy/op_kernel/arch20/compat_310p.h` | 同上 |

`tests/ut/patch/platform/test_prefix_cache_cp_patches.py` 中的回归用例由 vLLM-Ascend 仓库维护。

## 测试设计

测试采用存储 API 基准、MemCache 工作负载和 vLLM 集成测试，分别验证 KV Cache 存储对 LLM 推理 TTFT 的影响：

| 测试类型 | 度量目标 | 含模型前向 | 测试目录 | --type | marker |
|------|---------|-----------|---------|--------|--------|
| MemCache 工作负载测试 | T_kv_cache 存储延迟 | 否 | `workload/` | workload | `workload` |
| vLLM 集成测试 | 全链路 TTFT | 是 | `integration/` | integration | `rank1` / `rank2` / `rank4` |
| 大容量 vLLM 集成 | 大容量全链路 TTFT | 是 | `integration/` | largecap | `rank4` |
| 纯 DRAM vLLM 集成 | 纯 DRAM 全链路 TTFT | 是 | `integration/` | puredram | `rank4` |

### 全链路 TTFT 分解

下例保留历史报告中的耗时示意；本轮两模型的实测值见迁移报告。存储接口计时与请求计时分别统计。

```
全链路 TTFT = T_network + T_prefill_compute + T_kv_cache + T_output
   (~1-5ms)    (~3400ms, 96%+)   (~4.3ms)     (~1-5ms)

MemCache 工作负载测试度量: T_kv_cache（MemCache 存储延迟，不含模型前向计算）
vLLM 集成测试度量: 全链路 TTFT（含网络 + prefill + KV Cache + output）
```

### MemCache 工作负载测试：存储延迟

`LLMWorkloadSimulator` 直连 `DistributedObjectStore` API（`put_from_layers`/`get_into_layers`），不经 vLLM，使用 `time.perf_counter()` + `torch_npu.npu.current_stream().synchronize()` 精确度量 NPU 异步操作完成时间。共列出 5 类用例，覆盖 KV 缓存写入、更新、读取和恢复：

| 测试场景 | 方法 |
|---------|------|
| 单请求 prefill TTFT | 100 次 L2G write（seq_len=4096），统计 P99 |
| 变长序列 prefill TTFT | seq_len 512~16384，验证线性扩展 |
| prefill→decode 生命周期 | 1 次 prefill + 256 步 decode |
| prefix cache hit vs miss | 20 轮 miss(写) vs hit(读) 配对 |
| DRAM→HBM rewarm TTFT | 50 次 G2L 跨层级读取 |

### vLLM 集成测试：端到端 TTFT

启动真实 vLLM serve 进程（TP=2），通过 HTTP streaming API 度量请求发送到首 token 的时间。三种运行模式对比：

| 模式 | `--enable-prefix-caching` | `--kv-transfer-config` | 说明 |
|------|--------------------------|------------------------|------|
| Baseline | 开启 | 无 | 请求后重置本地缓存，完整 prefill |
| Cache miss | 开启 | memcache | 请求后重置本地缓存，prefill + KV 写入 |
| Cache hit | 开启 | memcache | 本地缓存已重置，从 MemCache 读 KV |

| 测试 | 目的 | 方法 | marker |
|---|---------|------|--------|
| integration hit TTFT | 验证默认 device_sdma 数据通路（2GB HBM + 2GB DRAM） | 预填 + 打乱测量 hit/miss，记录 TTFT，并比较生成 token；命中率由 `MMC_TEST_HIT_RATIO` 控制 | `rank2` |
| largecap hit TTFT | 验证大容量 device_sdma 数据通路（3GB HBM + 10GB DRAM） | 同上 | `rank2` |
| puredram hit TTFT | 验证纯 DRAM（host_shm）数据通路（0 HBM + 10GB DRAM） | 同上 | `rank2` |

### 三种规格命中率可调 TTFT 功能验证

integration / largecap / puredram 三种规格已整合进 `vllm_simple_test.py`，TP=2 下命中率通过 `MMC_TEST_HIT_RATIO` 灵活指定（默认 0.5 = 50%，范围 [0.0, 1.0]）。每个规格一个用例，共 3 个；每个用例独立管理 MetaService（切换协议/容量需重启）与 vLLM 生命周期：

- integration（`test_integration_hit_ttft`）：`mmc-local-integration-2rank.conf`，device_sdma + 2GB HBM + 2GB DRAM
- largecap（`test_largecap_hit_ttft`）：`mmc-local-largecap-2rank.conf`，device_sdma + 3GB HBM + 10GB DRAM
- puredram（`test_puredram_hit_ttft`）：`mmc-local-puredram-2rank.conf`，host_shm + 0 HBM + 10GB DRAM

测量方法（预填 + 打乱测量）：预填 `round(r·N)` 个唯一 prompt（cache miss，兼作 miss 基线样本），再发 N 个请求（`round(r·N)` 个重发 hit + 剩余新 prompt miss，打乱顺序），逐个核对命中来源并记录 TTFT；最后校验命中后生成 token 与 miss 一致，验证数据通路功能正确性。

### 缓存隔离与正确性

最终方案保留原版 vLLM 0.24 的本地 prefix cache，使用 Mamba `align` 配置；vLLM 核心不打补丁。vLLM-Ascend 的混合前缀匹配包含对应 Mamba 状态，避免只恢复注意力 KV 时生成错误结果。

MemCache 的 100% 命中 TTFT 用例在每个完成请求之后调用 `POST /reset_prefix_cache?reset_external=false`，只清理本地缓存；检查 HTTP 成功及引擎新增的成功重置日志。重置发生在计时之外。

| 测试 | 缓存处理 |
|------|---------|
| 100% 命中（integration / largecap / puredram，`MMC_TEST_HIT_RATIO=1.0`） | 先写后读相同输入，等待外部保存；每请求后重置本地缓存，确保命中来自外部 MemCache |

100% 命中用例从 `/metrics` 读取 `vllm:prefix_cache_hits_total` 和 `vllm:external_prefix_cache_hits_total`，等待指标刷新并检查增量：命中请求的外部命中增量 >0、本地命中增量为 0，确认命中来自外部 MemCache 而非本地缓存。

TTFT 以首个实际 token 的 SSE 响应计时，支持仅有 token ID 的特殊 token；HTTP 错误、SSE error 和空流均失败。当前完整测试结果及限制见 [迁移报告](docs/vllm_024_migration_results.md)。

共享前缀比例测试（Qwen 35B、4K 输入、TP=1/2）的数据构造、运行方式和缓存来源检查见 [测试说明](docs/prefix_cache_ratio_35b.md)。该脚本（`prefix_cache_ratio_test.py`）已纳入 `--type integration`，随 `vllm_simple_test.py` 一起运行：

- 通过 `run_test.sh --type integration --corpus <jsonl> --result-dir <DIR>` 触发；未提供 `--corpus`/`--result-dir` 时自动跳过，仅跑 `vllm_simple_test.py`。
- 三种 mode（`disabled`/`native`/`memcache_dram`）依次运行，各自写入 `<result-dir>/<mode>/`；`memcache_dram` 复用 integration 的 `mmc-local-integration-2rank.conf`（device_sdma, 2GB+2GB）。
- `--model`/`--devices`/`--tp` 复用 integration 参数（`MMC_TEST_VLLM_MODEL_PATH` / `--device-ids` / `--rank`=2）；samples/output-tokens 默认 3/2048，可经 `MMC_TEST_PREFIX_SAMPLES`/`MMC_TEST_PREFIX_OUTPUT_TOKENS` 覆盖。
