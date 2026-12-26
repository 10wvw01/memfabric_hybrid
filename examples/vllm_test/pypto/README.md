# 在 310P 上用 PyPTO 和 MemFabric 运行 Qwen3.6-35B-A3B 推理

这个示例用 vLLM-Ascend 离线推理，验证 PyPTO 在两个张量并行 rank 之间通过 MemFabric SHMEM 交换数据。
适用范围为单机 Atlas 300I Duo 同一块板上的两个 310P3 die，TP=2。跨板 TP2 和 TP4 不在本例范围内。
要验证 KV 前缀缓存命中，请使用 [MemCache 示例](../memcache/docs/vllm_deployment_flow.md)。

## 通信发生在哪里

```text
vLLM-Ascend 启动两个 worker，每个 worker 对应一个 rank
├── DFlash 草稿模型生成候选 token，沿用原生实现
└── 目标模型校验候选 token，verify_only 由 PyPTO 执行
    ├── rank 0 和 rank 1 通过同一个 TCP Store 初始化 SHMEM
    ├── PyPTO 运行时调用 smem_shm_create，建立 SDMA 对称堆
    └── 算子在设备侧跨 rank 交换数据，例如对局部结果求和
```

- **初始化**。驱动进程把同一个 Store 地址传给两个 worker。
  每个 worker 在 `utils/distributed_config.py` 中调用 `mf.initialize()` 和 `shm.initialize(...)`。
  只有 rank 0 启动 Store，用于协调初始化。设备号使用进程内可见的逻辑编号。
- **建池**。PyPTO 的 `distributed_context.cpp` 用 `SMEM_SHM_DATA_OP_SDMA` 创建对称堆并检查 SDMA 工作区。
  应用无需调用 `smem_bm_create` 或 `smem_bm_join`。
- **执行**。以 `src/ops/cross_card.py` 的 AllReduce 求和为例，每个 rank 用 `shmem_put` 累加数据，再用
  `shmem_signal` 通知对端。接收方用 `shmem_wait_until` 等齐信号后读取结果。
  这条路径只说明 PyPTO 算子的通信方式，不能据此推断整个推理进程都使用 SHMEM。

## 准备运行环境

示例参数对应 [PyPTO c9ddb8dc 的模型目录][model] 和 MemFabric `trunk_for_escc_v1.2.0` 的 `08ea96cd`。
按[模型文档][docs]中的 `build_env.md` 准备 CANN 9.1.0、PTO-ISA、第三方源码、Python 3.12、
torch 2.10.0、torch-npu 2.10.0.post2、vLLM 0.24.0 和配套的
[vLLM-Ascend 310P 版本](https://gitcode.com/GDD_ESCC/vllm-ascend/tree/trunk_for_escc_v24.0)。
准备 W8A8 目标模型及独立的 DFlash 权重。用 `npu-smi info` 核对板卡、设备编号和空闲状态。

在独立容器和虚拟环境运行。`vllm_patch/qwen3_6_35b_vllm_e2e.py` 会检查残留进程和共享内存，
运行期间还可能临时替换 Triton 后端文件。若 PyPTO 仓库有 `.venv`，启动脚本会优先激活它，请把依赖安装在同一环境中。

以下命令在同一个 Bash 会话执行。先加载 CANN 环境并激活虚拟环境，将各路径替换为实际绝对路径。
请使用独立的源码目录，构建脚本会清理已有构建产物。下例按 PyPTO 的 C++11 ABI 设置构建 MemFabric。

```bash
set -eo pipefail
MF=/path/to/memfabric_hybrid
PYPTO=/path/to/pypto
PTO=/path/to/pto-isa
THIRD=/path/to/third_party
WEIGHTS=/path/to/Qwen3.6-35B-A3B-w8a8
DRAFT=/path/to/Qwen3.6-35B-A3B-DFlash

cd "$MF"
PYTHON_HOME="$(python3 -c 'import sys; print(sys.prefix)')" bash script/build.sh RELEASE OFF ON ON ON NPU
python3 -m pip install --force-reinstall --no-deps output/memfabric_hybrid/wheel/*.whl

cd "$PYPTO"
git checkout --detach c9ddb8dcd4ca46544e0310ca099d5310bb04bb90
bash mybuild.sh --compile --frontend=python3 --3rd-path "$THIRD" \
    --pto-isa-dir "$PTO" --memfabric "$MF"
```

第一步安装 worker 导入的 Python 包。第二步通过 [`--memfabric`][build] 从同一份源码构建原生库、
头文件和 AICPU 内核，安装到 `build_out/memfabric`。只执行第二步不会安装 Python 包。
更换 MemFabric 提交后请重新执行这两步。可用以下命令检查 Python 包的动态库目录，
若指向旧环境，请检查虚拟环境和 `PYTHONPATH`。

`python3 -c 'import memfabric_hybrid as mf; print(mf.get_lib_path())'`

## 运行 TP2

在 PyPTO 根目录执行。示例使用同板的设备 `0,1`，为本次运行指定一个空闲的本机 Store 端口。
清除旧设备映射，避免环境变量覆盖 `-d`。`PTO_SUPPORT_SMEM_A1=true` 和未指定 HCCL 后端这两个条件
共同启用 PyPTO 的 310P SDMA 路径。日志和最后一轮每个请求的 token ID 写入新目录。

```bash
unset ASCEND_RT_VISIBLE_DEVICES TILE_FWK_DEVICE_ID_LIST TILE_FWK_DEVICE_ID TILE_FWK_COMM_IMPL
unset HCCL_BUFFSIZE TILE_FWK_MF_SHM_SIZE_MB
export PTO_SUPPORT_SMEM_A1=true
export MF_SDMA_ORCH_DIR="$PYPTO/build_out/memfabric/hybm/aicpu_kernel"
DEVICES=0,1
STORE=tcp://127.0.0.1:50120
RESULTS=$(mktemp -d "$PWD/qwen36-tp2.XXXXXX")
echo "$RESULTS"

run_qwen36_tp2() {
    local backend=$1
    local args="$backend,batch,2,4096,10,dflash,verify_only,$STORE,,16,40"
    bash mybuild.sh --run --frontend=python3 --all-test qwen3.6_35b_vllm \
        --memfabric "$MF" --pto-isa-dir "$PTO" --3rd-path "$THIRD" -d "$DEVICES" \
        -w "$WEIGHTS" --dflash-weights "$DRAFT" \
        --ext-args "$args,prime-fdo+perf=1+dump=$RESULTS/$backend.json" \
        2>&1 | tee "$RESULTS/$backend.log"
}

run_qwen36_tp2 pypto
```

[启动脚本][scripts] 中的 `run_python_for_qwen3.6_35b.sh` 按 `--ext-args` 中的位置传参。
字段依次为后端、模式、TP、输入长度、请求数、投机方法、接管阶段、
Store 地址、端口基数、输出长度、层数和附加选项。已指定完整地址，端口基数留空。
`batch` 默认从 GSM8K 构造约 4K token 的输入，以日志中的实际长度为准。运行完整 40 层，
每个请求最多生成 16 个 token。`prime-fdo` 在图捕获前预先执行，`perf=1` 表示预热后测一轮。

## 验收和排查

1. **检查通信路径**。先核对 `[preflight]` 中的 `HCCL_BUFFSIZE=48` 和 `TILE_FWK_MF_SHM_SIZE_MB=96`。
   两个通信窗口共用 P2P DDR，保留模型脚本的默认值。检查两个 rank 的 `shmem_init ok` 记录，
   核对 rank 为 `0/2` 和 `1/2` 且地址相同。
   查看运行时 INFO 日志中的 `hybm shm created`，并核对 `verify patch installed in workers`。
   若只看到 `E2E_DONE`，只能说明驱动执行结束。缺少建池记录时，先检查日志级别和是否误用了原生后端。
2. **确认生成**。命令应正常退出，日志出现 `E2E_DONE`。检查 10 个请求都有输出。
   如需核对数值，等上一轮退出后用同一组参数运行原生 vLLM 对照组，逐请求比较 token ID。

```bash
run_qwen36_tp2 vllm
python3 - "$RESULTS" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])


def read_tokens(backend):
    tokens = json.loads((root / f"{backend}.json").read_text())["tokens"]
    if len(tokens) != 10 or not all(tokens):
        raise SystemExit(f"{backend} 请求数量或输出异常")
    return tokens


actual, reference = read_tokens("pypto"), read_tokens("vllm")
diff = [i for i, (a, b) in enumerate(zip(actual, reference)) if a != b]
if diff:
    raise SystemExit(f"输出不同的请求索引 {diff}")
print("10 个请求的 token ID 均一致")
PY
```

如果建池失败，先核对同板设备映射和端口占用，再检查 `MF_SDMA_ORCH_DIR` 中是否有配套的
`libmf_sdma_orch.so`、`libmf_sdma_orch.json` 和 `libmf_sdma_orch_launch.json`。

输出不一致时保留两份 JSON 和日志，核对权重、输入、采样参数及第一个不同的 token。

比较性能时，两组都增加 `perf` 次数，在空闲设备上记录实际输出长度、吞吐、TTFT 和 TPOT。
若提前遇到 EOS，按实际 token 数计算吞吐。端到端吞吐不能直接换算为 SDMA 带宽。

[模型文档][docs] 中的 `test_report.md` 记录过 310P3 TP2 下 10 个请求均有输出并出现 `E2E_DONE`。
该记录只覆盖当时的启动和执行，不能证明当前版本与原生后端的输出逐 token 一致。

[model]: https://gitcode.com/GDD_ESCC/pypto/tree/c9ddb8dcd4ca46544e0310ca099d5310bb04bb90/models/qwen3_6_35b
[docs]: https://gitcode.com/GDD_ESCC/pypto/tree/c9ddb8dcd4ca46544e0310ca099d5310bb04bb90/models/qwen3_6_35b/docs
[build]: https://gitcode.com/GDD_ESCC/pypto/blob/c9ddb8dcd4ca46544e0310ca099d5310bb04bb90/scripts/build_memfabric.sh
[scripts]: https://gitcode.com/GDD_ESCC/pypto/tree/c9ddb8dcd4ca46544e0310ca099d5310bb04bb90/scripts
