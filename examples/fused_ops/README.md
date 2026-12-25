# 310P3 双 die 上的 Qwen3.6 35B Prefill 融合

本示例面向单机单卡双 die、TP=2、Qwen3.6-35B-A3B-w8a8 和 DFlash。默认比较原始计算加 HCCL 与 MemFabric 融合。离线测试固定提交 10 条请求，在线测试用于补充观察调度和排队的影响。

## 融合范围与数据依赖

| 位置 | 层数 | 每个 rank 的局部计算 | 两端最终输出 |
|---|---:|---|---|
| Full Attention 的 `self_attn.o_proj` | 10 | FP16 输入乘本端权重的转置 | 两端局部积之和 |
| GDN 的 `linear_attn.out_proj` | 30 | 同上 | 两端局部积之和 |
| MoE 专家输出合并 | 40 | `routed + gate * shared`，每行广播一个门控值 | 两端局部结果之和 |

- `operator/` 包含 Ascend C kernel、tiling、PyTorch 扩展和共享池会话。投影输入和输出均为 [M, 2048]，每端的 FP16 权重为 [2048, 2048]，按 NZ 格式存放。8 个 AICore 分成 4 对，每对计算 128 行，两个核各负责一半输出列。M 不超过 2048 时每两个行块组成一包，否则每四个行块组成一包。尾包按剩余行数发送。
- 两端都将本地结果写入交替复用的对称源区及独立的输出张量。每包就绪后通知对端，确认本包两端都就绪后发起 GET ADD，将对端数据累加到本端输出。各核等待负责的请求完成，后续算子才可读取输出。MoE 尾部用核内 Vector 做乘加，默认分 8 组。两种算子均无需额外的独立 Vector 核。
- `vllm_ascend_adapter/` 通过 `PrefillWorker` 在模型预热后安装适配，无需修改 vLLM-Ascend 源码。HCCL 对照使用同一个 Worker 选择设备，关闭融合。适配器按每条请求已计算的 token 数、prompt 长度和本步调度数定位连续 prompt。整步最多 4096 行，prompt 需为 1024 至 4096 行且按 64 行对齐。例如先有 8 行投机验证再有 1920 行 prompt，仅后 1920 行融合，前 8 行走原路径，结果按原顺序写回。纯 Decode、分散的 prompt、形状不满足要求或图捕获时沿用原路径。
- `legacy/` 仅归档本地归约和独立 AIV 旧实现，沿用旧接口，默认构建不会加载它们。请勿把旧算子包加入当前环境。

## 构建 SDK 和算子

在 aarch64 主机上加载配套的 CANN 9.1、ATB 和 Python 环境。需要 CMake、C++ 编译器、PyTorch、torch_npu、pytest、支持 DFlash 的 vLLM 及 [GDD_ESCC/vllm-ascend](https://gitcode.com/GDD_ESCC/vllm-ascend) 的 `trunk_for_escc_v24.0`。先确保原版 vLLM 可加载主模型和草稿模型。以下命令从 MemFabric 仓库根目录开始。

```bash
bash script/build_and_pack_run.sh --build_python OFF
cd examples/fused_ops
export MIXFABRIC_SDK_OUT="$(realpath ../../output)"
bash build.sh
source ./env.sh
export MODEL=/path/to/Qwen3.6-35B-A3B-w8a8
export DRAFT=/path/to/Qwen3.6-35B-A3B-DFlash
export DEVICES=0,1
mkdir -p results
```

选同一张空闲卡上的两个设备，保持设备编号可见，避免再用环境变量重映射。每个新终端都要加载相同环境。示例使用本次构建的主机库、设备头文件和 AICPU kernel。若检查不到 `hybm_sdma_submit_window`，先核对 SDK 目录，避免混用不同版本。

`env.sh` 为本示例开启按需 AICPU 服务和双 SDMA 提交队列。扩展在同一生产流上为每次算子调用提交准确的请求数，AICPU 处理到指定数量后退出。两端需保持相同调用顺序。修改分包时同时检查主机与设备的计数，否则可能出现超时。其他程序请使用独立终端，两个开关的库默认值均为关闭，详见[环境变量](../../docs/environment_variables.md)。

## 离线正确性验证

```bash
python -m pytest -q tests/test_routing.py
python tests/check_ops.py --devices "$DEVICES"
python benchmark/offline.py hccl --devices "$DEVICES" --check-only --output results/check-hccl.json
python benchmark/offline.py fused --devices "$DEVICES" --check-only \
  --reference results/check-hccl.json --output results/check-fused.json
```

先检查混合批次选择和行顺序，再用可精确表示的输入对比双 die 投影及 MoE 输出。整网对每种长度生成 10 条固定输入，使用贪心采样，逐条核对 16 个输出 token。融合进程分别检查两个 rank 的设备错误码和三处实际调用层数。输出文件必须为新文件。切换图模式时两条命令均添加 `--mode graph` 并使用新文件名。

## 离线 TTFT 对比

每种模式独立启动两个进程，保持设备、模型和调度参数一致。每次运行先做输出检查，再按模型默认采样配置对每种输入预热 3 轮、采样 5 轮。正确性检查和预热不计入统计。

```bash
for mode in eager graph; do
  python benchmark/offline.py hccl --mode "$mode" --devices "$DEVICES" \
    --output "results/$mode-hccl.json" || break
  python benchmark/offline.py fused --mode "$mode" --devices "$DEVICES" \
    --reference "results/$mode-hccl.json" --output "results/$mode-fused.json" || break
done
```

| 参数 | 两种模式的共同值 |
|---|---|
| 输入 / 输出 | 每条 2048 或 4096 个输入 token，输出 16 个，忽略 EOS |
| 调度 | 每批 10 条，最多 10 条序列，每步预算 2048 token，最大长度 8192 |
| 缓存 | 启用分块 Prefill，关闭前缀缓存和异步调度，KV 缓存 3 GiB，Mamba 状态 FP32 |
| 投机推理 | DFlash 提议 7 个 token，草稿 TP=2 |

Eager 全程即时执行。图模式设置 `FULL_DECODE_ONLY`，捕获尺寸为 80，Prefill 仍即时执行。4096 个输入 token 会跨步处理，单次投影行数由调度决定。

- `metrics` 按输入长度保存数据。每轮使用 vLLM 的 `first_token_latency` 转为毫秒。`first_ms`、`mean_ms`、`last_ms` 分别对输入顺序的首条、整批平均和末条跨轮求均值。首末条按提交位置区分。耗时降幅 `drop_pct = 100 × (1 − 融合平均 TTFT / HCCL 平均 TTFT)`。
- `samples` 保留每轮的逐请求 TTFT、输出 token 和整批生成耗时。整批耗时包括后续生成，不能用于直接推算通信时间。仅做正确性检查的文件不能用作计时参考。
- `workers` 中的 `bound` 记录已安装层数，`calls`、`mixed` 和 `skipped` 为进程累计计数。相邻快照之差对应这段调用，计时阶段的计数含预热。若更换权重、依赖、设备、推理参数或采样方式，请重新采集对照。

## 在线补充测试

在服务端运行下列命令。使用 `--dry-run` 可以只打印启动参数。一次启动一个服务，依次选择 `hccl` 和 `fused`，测试完成后关闭前一个服务再切换。图模式加 `--mode graph`。

```bash
python benchmark/online.py fused --devices "$DEVICES"
```

在加载相同模型变量的另一个终端执行客户端命令，每次使用不同的输出文件名。50 条为请求总数，同时最多 10 条在途，调度批量由服务端决定。

```bash
vllm bench serve --backend vllm --endpoint /v1/completions \
  --model qwen36 --tokenizer "$MODEL" --dataset-name random \
  --random-input-len 4096 --random-output-len 16 --num-prompts 50 \
  --max-concurrency 10 --ignore-eos --save-result \
  --result-dir results --result-filename online-fused.json
```
