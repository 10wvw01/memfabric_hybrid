# MemCache vLLM TTFT 性能测试报告

本文记录 MemCache 1.2.1 在 Ascend 310P3 NPU 上对接 vLLM 0.24 的 TTFT 功能验证结果。vllm_simple_test 使用 Qwen3.6-35B-A3B-w8a8 模型在 TP=2 下三种存储规格（integration / largecap / puredram）的不同命中率（0% / 50% / 100%）端到端 TTFT。测试用例与运行方式见 [README](../README.md)。

## 1. 概述

| 项 | 值 |
|---|---|
| 测试日期 | 2026-12-01 |
| MemCache 版本 | 1.2.1 / memfabric_hybrid trunk_for_escc_v1.2.0 |
| vLLM 版本 | v0.24.0 + vLLM-Ascend trunk_for_escc_v24.0 |
| 模型 | Qwen3.6-35B-A3B-w8a8 |
| TP size | 2 |
| 命中率 | 0% / 50% / 100%（由 `MMC_TEST_HIT_RATIO` 控制） |

---

## 2. 测试环境与配置

### 2.1 硬件

| 项目 | 规格 |
|------|------|
| NPU 型号 | Ascend 310P3（Atlas 300I Duo） |
| 使用设备 | dev2, dev3（同卡 die-pair, Bus 0000:41:00.0） |
| HBM 容量 | 42 GB / device |
| /dev/shm | 100 GB（largecap/puredram 各需 10 GB×2） |

### 2.2 软件

| 项目 | 版本 |
|------|------|
| 操作系统 | Ubuntu 22.04 LTS（aarch64） |
| CANN | cann-9.1.0 |
| 驱动 | npu-smi 26.1.1 |
| Python | 3.12.13 |
| MemCache | 1.2.1（commit `ae47494b29201e0df4526578630683d28b11d7d2`） |
| MemFabric | trunk_for_escc_v1.2.0（commit `5c282979ada15a43dc18d483363d3bd3437d5d88`） |
| vLLM-Ascend | trunk_for_escc_v24.0（commit `254c2222f83c838471b24d044bf38d690269c0e4`） |
| vLLM | v0.24.0（commit `ee0da84ab9e04ac7610e28580af62c365e898389`） |
| 模型 | Qwen3.6-35B-A3B-w8a8（权重 38GB，W8A8 量化） |
| `PYTORCH_NPU_ALLOC_CONF` | `expandable_segments:False` |

软件版本见 2.2 节。存储规格配置和测试参数见第 3 节。

---

## 3. vllm_simple_test（全链路端到端 TTFT）

启动真实 vLLM serve 进程（TP=2），通过 HTTP streaming API 度量请求发送到首 token 的时间。三种存储规格（integration / largecap / puredram）各自独立管理 MetaService 与 vLLM 生命周期，命中率由 `MMC_TEST_HIT_RATIO` 控制。

测量方法（预填 + 打乱测量）：

1. 预填阶段：发 `round(r·N)` 个唯一 prompt（cache miss，兼作 miss 基线样本）
2. 测量阶段：发 N 个请求 = `round(r·N)` 个重发（hit）+ 剩余新 prompt（miss），`random.Random(42)` 打乱顺序，逐个核对命中来源并记录 TTFT
3. 命中率 = 测量阶段 hit 数 / N ≈ r

每完成请求后调用 `POST /reset_prefix_cache?reset_external=false` 清理本地缓存、保留外部 MemCache 数据，重置在 TTFT 计时之外。命中来源通过 `/metrics` 的 `vllm:external_prefix_cache_hits_total` 增量校验。

**存储规格配置**（每规格独立配置，切换时重启 MetaService）：

| 规格 | 协议 | HBM / DRAM（每 rank） | 配置文件 | gpu_memory_utilization |
|------|------|----------------------|----------|----------------------|
| integration | device_sdma | 2 GB + 2 GB | `cases/config/mmc-local-integration-2rank.conf` | 0.75 |
| largecap | device_sdma | 3 GB + 10 GB | `cases/config/mmc-local-largecap-2rank.conf` | 0.75 |
| puredram | host_shm | 0 + 10 GB | `cases/config/mmc-local-puredram-2rank.conf` | 0.75 |

**测试参数**：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `MMC_TEST_PROMPT_TOKENS` | 4096 | 每次请求的 prompt token 数 |
| `MMC_TEST_DECODE_MAX_TOKENS` | 1536 | 生成 token 数（TTFT 测试用 1） |
| `MMC_TEST_WARMUP_REQUESTS` | 1 | 预热请求数（不计入测量） |
| `MMC_TEST_MEASURED_REQUESTS` | 10 | 正式测量请求数 |
| `MMC_TEST_HIT_RATIO` | 0.5 | 目标命中率（范围 [0.0, 1.0]） |
| `MMC_TEST_GPU_MEM_UTIL` | 0.80 | GPU 显存利用率（由 run_test.sh `--gpu-mem-util` 设置） |
| `MMC_TEST_KV_CACHE_MEMORY_BYTES` | 2147483648 | KV cache 字节数（2GB） |
| `MMC_TEST_MAX_USED_MEMORY_RATIO` | 0.25 | 设备已用显存允许比例 |
| `temperature` | 0 | 固定输出，消除采样随机性 |

**测试结果**（平均 TTFT，单位 ms；三档命中率，每规格 10 个测量请求）：

| 规格 | 协议 | 命中率 0%（全 miss） | 命中率 50%（混合） | 命中率 100%（全命中） |
|------|------|---:|---:|---:|
| integration | device_sdma, 2GB HBM + 2GB DRAM | 2625.26 | 1446.89 | 270.50 |
| largecap | device_sdma, 3GB HBM + 10GB DRAM | 2717.77 | 1456.60 | 1275.76 |
| puredram | host_shm, 0 HBM + 10GB DRAM | 2673.20 | 1704.37 | 286.63 |

三档命中率三规格全部 PASSED（actual 与 target 一致）。

- 命中率 0%：全部 miss，三规格平均 TTFT 2625~2718ms，差异约 3.5%（prefill 计算占主导）。
- 命中率 50%：integration/largecap hit P50 约为 miss P50 的 1/9.6，平均 TTFT 降至 1447~1457ms；puredram 因纯 DRAM 路径 hit 延迟略高，平均 1704ms。
- 命中率 100%：integration/puredram 平均 TTFT 降至 270~287ms（约为 0% 的 1/10），largecap 因 3GB HBM + 10GB DRAM 大容量路径 hit 延迟偏高（平均 1276ms）。

---

## 4. 运行命令

```bash
# === 环境准备 ===
source /usr/local/Ascend/cann-9.1.0/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.1.0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
export MMC_TEST_MAX_USED_MEMORY_RATIO=0.60
export MMC_TEST_PROMPT_TOKENS=4096
export MMC_TEST_DECODE_MAX_TOKENS=1
export MMC_TEST_VLLM_MODEL_PATH=/home/models/Qwen3.6-35B-A3B-w8a8
export MMC_TEST_VLLM_MODEL=Qwen3.6-35B-A3B
cd /home/l30023043/memfabric_hybrid/examples/vllm_test/memcache

# === 逐命中率跑三规格（0% / 50% / 100%）===
for RATIO in 0.0 0.5 1.0; do
    MMC_TEST_HIT_RATIO=$RATIO bash run_test.sh \
        --memcache-dir /tmp/memcache \
        --type integration --rank 2 --device-ids 2,3 \
        --gpu-mem-util 0.75 --skip-clean --log
done
```

---

## 5. 测试文件

| 文件 | 说明 |
|------|------|
| `cases/python/memcache/integration/vllm_simple_test.py` | 三规格 TP=2 命中率可调 TTFT 功能验证（integration/largecap/puredram 各一项）；命中率由 `MMC_TEST_HIT_RATIO` 控制 |
| `cases/config/mmc-local-integration-2rank.conf` | integration 配置（device_sdma, HBM=2GB, DRAM=2GB, world_size=2） |
| `cases/config/mmc-local-largecap-2rank.conf` | largecap 配置（device_sdma, HBM=3GB, DRAM=10GB, world_size=2） |
| `cases/config/mmc-local-puredram-2rank.conf` | puredram 配置（host_shm, HBM=0, DRAM=10GB, world_size=2） |
| `pytest.ini` | pytest 配置：注册 `rank1`、`rank2`、`rank4`、`workload` marker |
| `run_test.sh` | 测试运行脚本：预检 + manifest 校验 + 启动 MetaService + 执行 pytest；`--gpu-mem-util` 控制 GPU 显存利用率（默认 0.50） |
| `check_env.sh` | 启动前驱动健康预检：用 ACL API 做 256MB D2D 拷贝测延迟，正常 ~50ms，超 100ms 判驱动异常 |
| `source_manifest.py` | 源码版本和构建产物校验（sha256 比对，不检查工作区 clean 状态） |
