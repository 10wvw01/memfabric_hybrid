# MemFabric + Mooncake MF Transport 测试套件

测试用例、TTFT/P50 和术语见[测试说明](../TEST_GUIDE.md)。

## 目录结构

```
mooncake/
├── patches/mooncake/
│   ├── tag_v0.3.13.patch          # Mooncake MF transport 补丁
│   ├── store_mf_protocol.patch     # store 支持 mf 协议
│   └── store_mf_host_memory.patch
├── scripts/
│   ├── run.sh                      # 一键入口脚本
│   ├── patch_vllm_hybrid_attn_backend.py   # 修复 hybrid attention 多 backend 选择
│   ├── patch_vllm_ascend_310p_connector.py # 放宽 310P connector 类型检查
│   ├── patch_vllm_mooncake_skip_linear_attn.py # 跳过 linear_attn layer 注册
│   └── patch_vllm_store_worker.py  # vLLM store/worker.py 按组段分配+重试补丁
├── aux_scripts/
│   └── clean_stale_env.sh          # 残留进程/IPC 清理（测试前后自动调用）
└── cases/                          # 测试脚本（原 tests/，因根 .gitignore 的 test* 规则重命名）
    ├── config/mooncake_config.json # mooncake 静态配置（protocol=mf, mode=embedded）
    └── python/mooncake/
        ├── workload/pd_transfer_test.py       # 10 个 PD 传输测试场景
        └── integration/
            ├── vllm_integration_test.py       # 4 个 vLLM 集成测试场景
            └── vllm_ttft_test.py               # 3 个 TTFT 基准测试场景
```

## 快速开始

```bash
# 全流程：拉取源码 → 编译 MemFabric → 打补丁 → 编译 Mooncake → 运行 10+4+3 个测试
bash scripts/run.sh /tmp/test_workdir

# 只跑 vLLM 集成测试（需已编译完成）
bash scripts/run.sh /tmp/test_workdir --only_vllm_test --vllm_device 4

# 只跑单个 PD 传输测试
bash scripts/run.sh /tmp/test_workdir --only_test --single single_write
```

## 命令参数

| 参数 | 说明 |
|------|------|
| `<工作目录>` | **必选**。源码、编译产物的根目录 |
| `--skip_build_mf` | 跳过 MemFabric 编译，复用已有产物 |
| `--skip_build_mooncake` | 跳过 Mooncake 编译 |
| `--skip_test` | 跳过 PD 传输测试 |
| `--skip_vllm_test` | 跳过 vLLM 集成测试 |
| `--skip_ttft_test` | 跳过 TTFT 基准测试 |
| `--only_test` | 只运行 PD 传输测试（跳过编译） |
| `--only_vllm_test` | 只运行 vLLM 集成测试（跳过编译） |
| `--only_ttft_test` | 只运行 TTFT 基准测试（跳过编译） |
| `--single <test_id>` | 只运行指定 PD 传输测试（如 `single_write`） |
| `--vllm_model <path>` | vLLM 测试模型路径（默认 `/home/models/Qwen3.5-2B-W8A8-310P`） |
| `--vllm_device <id>` | vLLM 测试 NPU 设备 ID（默认自动选择空闲设备） |
| `--vllm_port <port>` | vLLM 测试端口（默认 8010） |

## 流程

| 步骤 | 动作 | 说明 |
|------|------|------|
| 1 | 拉取源码 | `git clone` mooncake、memfabric_hybrid、yalantinglibs |
| 2 | 编译 MemFabric | 调用 `build_and_pack_run.sh` (RELEASE, NPU, SDMA) |
| 3 | 打补丁 | `git apply tag_v0.3.13.patch` + 修正 yalantinglibs 路径 |
| 4 | 编译 Mooncake | CMake `USE_MF=ON` + `make -j`，组装 Python 包 |
| 5 | 运行 PD 传输测试 | 10 个双进程 PD 传输场景 |
| 6 | 运行 vLLM 集成测试 | 4 个 vLLM + MooncakeConnector/MooncakeStoreConnector 场景 |
| 7 | 运行 TTFT 基准测试 | 3 个 streaming TTFT 场景（baseline / store_hit / offload） |

每个测试步骤前后自动调用 `clean_stale_env.sh` 清理残留 vLLM/mooncake_master 进程和 IPC 资源，`trap cleanup_env EXIT INT TERM` 确保异常退出也清理。

## PD 传输测试（10 个）

| # | 测试 ID | 覆盖功能 |
|---|---------|---------|
| 1 | `single_write` | `transfer_sync_write` 单缓冲区写 (4KB) |
| 2 | `batch_write` | `batch_transfer_sync_write` 多缓冲区写 (3×4KB) |
| 3 | `single_read` | `transfer_sync_read` 单缓冲区读（反向传输） |
| 4 | `batch_read` | `batch_transfer_sync_read` 多缓冲区读 |
| 5 | `async_write` | `batch_transfer_async_write` + `transfer_check_status` 轮询 |
| 6 | `async_read` | `batch_transfer_async_read` + 状态轮询 |
| 7 | `large_buffer` | 大缓冲区写 (1MB) |
| 8 | `multi_segment` | 多段注册 + `batch_transfer_sync_write` 写入 3 个独立段 |
| 9 | `probe` | `send_probe` 连通性检查 + 后续传输 |
| 10 | `register_unregister` | `register_memory`/`unregister_memory`/`batch_register_memory` 生命周期 |

每个测试启动 Sender (Prefill, rank 0) 和 Receiver (Decode, rank 1) 两个进程，通过文件协调（`/tmp/mf_pd/`），数据完整性用 `numpy.array_equal` 校验。

## vLLM 集成测试（4 个）

| # | 测试 ID | 覆盖功能 |
|---|---------|---------|
| 1 | `vllm_baseline` | vLLM serve 加载 W8A8 模型，无 KV transfer，验证推理功能 |
| 2 | `vllm_kvboth_mf` | vLLM + MooncakeConnector (`kv_both`, `protocol=mf`)，验证 TransferEngine 初始化 + KV cache 注册到 MemFabric + 推理 |
| 3 | `vllm_pd_disagg_mf` | 完整 PD 分离：prefiller (`kv_producer`) + decoder (`kv_consumer`) + proxy，验证端到端 KV transfer via MF |
| 4 | `vllm_kv_offload_mf` | KV offloading：MooncakeStoreConnector (`kv_both`, `protocol=mf`) + mooncake_master，验证 KV cache offload 到分布式存储 + 前缀缓存命中 |

流程：轮询 `/v1/models` 直到就绪（超时 360s，vLLM 崩溃时立即失败）→ 发送 chat completion 请求验证推理 → 检查日志确认 MemFabric 初始化标记 → `kill_proc` 用 psutil 清理 vLLM serve + EngineCore 子进程。

**PD 分离场景** (`vllm_pd_disagg_mf`)：prefiller 和 decoder 共用同一逻辑设备，`gpu_memory_utilization=0.5` 对称分配显存，同时启动以完成 MemFabric 两端初始化和拓扑信息交换，proxy server 协调 PD 请求路由。

**KV offload 场景** (`vllm_kv_offload_mf`)：先启动 `mooncake_master` 管理元数据，通过 `MOONCAKE_CONFIG_PATH` 指向静态配置 `cases/config/mooncake_config.json`，预加载 `libub_allocator.so` 解决 store.so 的 undefined symbol，发送两次相同前缀请求验证前缀缓存命中。

### Hybrid Attention 适配补丁

Qwen3.5-2B-W8A8-310P 是 hybrid attention 模型（`linear_attn` + `self_attn` 混合 layers），vLLM mooncake connector 原生不支持。run.sh 在 vLLM 测试前自动应用 3 个幂等补丁（已打补丁则跳过）：

| 补丁 | 修复问题 |
|------|---------|
| `patch_vllm_hybrid_attn_backend.py` | `MooncakeConnector.__init__` 用 `get_current_attn_backend` 取第一个 layer 的 backend（SSM/linear_attn），SSM backend 未实现 `get_kv_cache_shape` 触发 `NotImplementedError`。改为在调用点用 `get_current_attn_backends` 选非 SSM 且实现了 `get_kv_cache_shape` 的 backend |
| `patch_vllm_ascend_310p_connector.py` | 310P `model_runner_310p.py` 入口检查只允许 `AscendStoreConnector`+`memcache`，拒绝 `MooncakeConnector`。放宽为允许 `MooncakeConnector`/`MooncakeStoreConnector` |
| `patch_vllm_mooncake_skip_linear_attn.py` | `register_kv_caches` 要求所有 cache tensor 相同 block 数量，hybrid 模型的 `linear_attn`（SSM state）与 `self_attn`（KV cache）block 数量不同触发 `AssertionError`。跳过 `linear_attn` layers（SSM state 不需要 KV transfer） |

## TTFT 基准测试（3 个）

使用 vLLM streaming completions API 度量请求发送到首 token 的时间（TTFT）。小规模（2 warmup + 10 measured，768-token prompts），整套测试 ~15-20 分钟完成。

| # | 测试 ID | 度量目标 | 方法 |
|---|---------|---------|------|
| 1 | `ttft_baseline` | 基线 prefill TTFT | 无 KV transfer、无 prefix caching，10 次 unique prompt，统计 P50/P90/P99 |
| 2 | `ttft_store_hit` | 精确命中 vs 未命中 TTFT | Phase 1 miss（unique prompt → KV 写入 store）→ Phase 2 hit（同一 prompt 从 store 读 KV，本地缓存已由参数禁用），100% prefix 重叠 |
| 3 | `ttft_offload` | KV offloading 前缀扩展 TTFT | Phase 1 miss（768-token base prompt → KV offload）→ Phase 2 offload hit（base + 64-token suffix，base 前缀从 store 加载，仅 suffix 需要 prefill） |

缓存隔离：hit/offload 场景以 `--no-enable-prefix-caching` 参数禁用 vLLM 内部前缀缓存（memcache 测试同款做法），本地缓存不存储/复用前缀，命中只能来自 Mooncake store，无需 `POST /reset_prefix_cache`；hybrid 模型需同时传 `--mamba-block-size 640`（等于 vllm-ascend 推导的 attention block size，否则 hash 粒度退化、store 无 I/O）。对比 miss P50 vs hit P50 验证 Mooncake store prefix cache 命中降低 TTFT。

| 环境变量 | 说明 | 默认值 |
|---------|------|--------|
| `TTFT_PROMPT_TOKENS` | prompt token 长度（需 > 640） | 768 |
| `TTFT_OFFLOAD_SUFFIX` | offload 测试的 suffix token 长度 | 64 |
| `TTFT_WARMUP` | warmup 请求数 | 2 |
| `TTFT_MEASURED` | 度量请求数 | 10 |

## 输出示例

```
RESULTS
  single_write ... register_unregister     10/10 passed

VLLM RESULTS
  vllm_baseline                  PASS
  vllm_kvboth_mf                 PASS
  vllm_pd_disagg_mf              PASS
  vllm_kv_offload_mf             PASS
  4/4 passed

TTFT RESULTS
  ttft_baseline                  PASS
  ttft_store_hit                 PASS
  ttft_offload                   PASS
  3/3 passed
```

## 环境要求

- CANN/Ascend NPU 驱动已安装，`ASCEND_HOME_PATH` 已设置
- CMake >= 3.20, GCC >= 11.4, Python >= 3.8, pybind11 >= 2.10
- NPU 设备可用（`--vllm_device` 指定或自动选择空闲设备）
- 端口 8570 未被占用（MemFabric config store）
- 端口 50051 未被占用（`vllm_kv_offload_mf` 的 mooncake_master）
- vLLM + vllm-ascend（vLLM 集成测试）
- W8A8 量化模型（默认 `/home/models/Qwen3.5-2B-W8A8-310P`，310P 需要 `--dtype float16`）

## 底层调用链确认

PD 传输测试日志确认底层调用 MemFabric 而非 TCP fallback：

```
load memfabric api success                              # dlopen + 28 个 dlsym
hybm init successfully, library version: 1.2.0
smem trans initialized success
bmDataOpType: 2                                         # device_sdma (NPU SDMA 硬件搬运)
topology preflight PASS: rank:0 worldSize:2             # MemFabric 拓扑预检通过
IpcOpenMemory(...) success                              # 跨进程 NPU 设备内存 IPC 导入
AddVaInfoFromExternal: gva:0x1000002000000000           # 全局虚拟地址映射到对端 rank
```

vLLM 集成测试日志确认 MooncakeConnector 使用 MF 协议：

```
MemFabricTransport: add segment type:1 deviceId:0 segment name:127.0.0.1:16101 protocol:mf
Mooncake Bootstrap Server started at 0.0.0.0:8998
Registering KV_Caches. use_mla: False
AddVaInfo success: AllocatedGvaInfo{gva: 0x1000000000000000, size: 0x70fa00000, ...}
```
