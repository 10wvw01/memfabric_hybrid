# 310P3 双 die 上的 Qwen3.6 35B Prefill 融合

本示例面向单机单卡双 die、TP=2、Qwen3.6-35B-A3B-w8a8 和 DFlash。固定比较 MatMul + HCCL、CANN MC² 和 MemFabric 三条投影路径。离线测试固定提交 10 条请求，在线测试用于补充观察调度和排队的影响。

## 主方案的算子与接入目录

| 算子 | Host 注册和分块参数 | 设备入口 |
|---|---|---|
| MatMul + AllReduce | [Host](operator/op_host/memfabric_matmul_all_reduce.cpp) | [Kernel](operator/op_kernel/memfabric_matmul_all_reduce.cpp) |
| MoE Mul + Add + AllReduce | [Host](operator/op_host/memfabric_moe_all_reduce.cpp) | [Kernel](operator/op_kernel/memfabric_moe_all_reduce.cpp) |
| MoE Token Unpermute + Mul + Add + AllReduce | [Host](operator/op_host/memfabric_moe_combine.cpp) | [Kernel](operator/op_kernel/memfabric_moe_combine.cpp) |

三个算子共用 [Python 扩展](operator/torch_extension/memfabric_fused_ops/) 和 [vLLM-Ascend 适配器](vllm_ascend_adapter/)。
升级已有工作目录时，请从干净的构建目录重新执行下文的构建命令，并在新终端加载环境。
直接调用扩展时使用 `from memfabric_fused_ops import SmemSession`。离线和在线测试参数保持不变。

## 三组对照使用相同的投影层

| 命令参数 | 目标投影的执行方式 | MoE 和 Decode |
|---|---|---|
| `hccl` | 保留原版 vLLM-Ascend 的行并行投影和 HCCL AllReduce | 原路径 |
| `mc2` | `torch_npu.npu_mm_all_reduce_base`，使用 vLLM 的 TP 通信域 | 原路径 |
| `fused` | MemFabric 分包 GET ADD，使用主线 SDK 的默认 SDMA 服务 | 原路径 |

三组覆盖同一模型的 10 个完整注意力输出投影和 30 个线性注意力输出投影。两个融合组使用相同的 prompt 区间。HCCL 基线保留原始批次，因而端到端对比包含混合批次切分和结果拼接的开销。单算子回放只测相同的 prompt 行。

可额外使用 `fused-moe` 启用 40 层 MoE 尾部融合。它沿用原先同时启用三处融合的方式，单独保存结果，排除在上述投影对比之外。

## 融合范围与数据依赖

| 位置 | 层数 | 每个 rank 的局部计算 | 两端最终输出 |
|---|---:|---|---|
| Full Attention 的 `self_attn.o_proj` | 10 | FP16 输入乘本端权重的转置 | 两端局部积之和 |
| GDN 的 `linear_attn.out_proj` | 30 | 同上 | 两端局部积之和 |
| MoE 专家输出合并（可选） | 40 | `routed + gate * shared`，每行广播一个门控值 | 两端局部结果之和 |

- `operator/` 包含 Ascend C kernel、tiling、PyTorch 扩展和共享池会话。投影输入和输出均为 [M, 2048]，每端的 FP16 权重为 [2048, 2048]，MemFabric 使用 NZ，MC² 的二维接口使用 ND。模型预热后分别准备权重，避免在每次调用时重复转换。MemFabric 在 1920 ≤ M ≤ 2048 时将 8 个 AICore 分为两组，每组计算 128 行，组内每核负责 512 列。两个行块一起发出，每轮由一个核提交一包，最多八轮。其余形状分成四组，每组两个核各算 1024 列。M 不超过 2048 时每两个行块组成一包，否则每四个行块组成一包。尾包按剩余行数发送。
- 两端都将本地结果写入交替复用的对称源区及独立的输出张量。每包就绪后通知对端，确认本包两端都就绪后发起 GET ADD，将对端数据累加到本端输出。各核等待负责的请求完成，后续算子才可读取输出。MoE 尾部用核内 Vector 做乘加，默认分 8 包。1920 ≤ M ≤ 2048 时各包行数按 1 到 8 的比例递增，首包先发以便与后续计算重叠。每包按每核两行的整数倍切分，余下的每两行分配给末包中的一个核。其余形状按等分设置包边界。两种算子均无需额外的独立 Vector 核。
- `vllm_ascend_adapter/` 通过 `PrefillWorker` 在模型预热后安装适配，无需修改 vLLM-Ascend 源码。HCCL 对照使用同一个 Worker 选择设备，关闭融合。适配器按每条请求已计算的 token 数、prompt 长度和本步调度数定位连续 prompt。整步最多 4096 行，prompt 需为 1024 至 4096 行且按 64 行对齐。默认设置下，若先有 8 行投机验证再有 1920 行 prompt，仅后 1920 行融合，前 8 行走原路径，结果按原顺序写回。纯 Decode、分散的 prompt、形状不满足要求或图捕获时沿用原路径。
- [旧实现](legacy/) 仅保留算法源码，使用旧版 SDMA 接口，不参与构建。

离线运行 `fused` 或 `fused-moe` 时，添加 `--fuse-mixed` 可将符合上述条件且总行数为 8 的倍数的混合步合并处理。对应配置为 `memfabric_tp2.fuse_mixed=true`。例如 8 行验证和 1920 行 prompt 共用一次 1928 行的融合调用，投影尾块只搬运有效行，MoE 末包按两行一块分给各核。行间相互独立，两个 rank 逐元素求和，输出保持输入顺序。整步未对齐时继续拆分，纯 Decode 的路径保持不变。结果中的 `mixed` 统计命中混合步的次数，`merged` 统计其中合并执行的次数。请将此项实验另存，默认三组对比只统计 prompt 融合。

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

选同一张空闲卡上的两个设备，保持设备编号可见，避免再用环境变量重映射。每个新终端都要加载相同环境。示例使用本次构建的主机库、设备头文件和 AICPU kernel。确认原版 vLLM-Ascend 的全局投影融合与 MoE 融合开关保持关闭，以便由示例按层选择。不要混用旧的 SDK 或旧算子包。MemFabric 采用主线的 SDMA 服务和默认队列配置。会话中的算子在同一条计算流上顺序发射。测量使用计算流同步，避免等待其他流上的常驻任务。

## 配置融合算子的信号等待上限

投影和 MoE 在核内等待本地进度或对端 READY 时，每轮最多检查信号 2²² 次。信号满足后立即继续计算。设置环境变量 `MF_FUSED_WAIT_WINDOWS` 可以限制每次等待的轮数，默认 64，范围为 1 到 256。请在启动所有 rank 前统一设置，修改后重启进程以重新生成 tiling。310P 的实际轮询耗时随负载变化，轮数不能直接换算为秒。增大上限可以容忍更长的单侧阻塞，也会延迟对端失联时的报错。此设置只影响融合算子内部的信号等待，SDK 的 SDMA 队列和 quiet 沿用各自的限制。

首轮超出预算时，每个核保存本会话的第一次长等待，然后继续检查原信号，避免重复累加。耗尽全部轮数后再检查一次信号，若仍未满足则记录终止信息并触发 Trap。流同步完成后可调用 `session.wait_diagnostics()`，离线 worker 快照也包含同名字段。每条记录包含 rank、核号、算子、执行序号 epoch、信号在本端对称区中的字节偏移、期望值、采样值和轮数。155 表示等待对端通知，157 表示等待本地计算进度，105 表示等待本地搬运完成。仅有 `terminal=false` 记录时还需结合最终状态判断执行结果。发生 Trap 后设备上下文可能无法继续读回记录。

使用以下命令分别让一个 rank 晚进入投影和 MoE，核对归约结果和长等待记录。该验证包含人为延迟，单独运行。

```bash
MF_FUSED_WAIT_WINDOWS=8 python tests/check_ops.py --devices "$DEVICES" --check-wait
```

## 三组单算子正确性和性能测试

```bash
python -m pytest -q tests
python tests/check_ops.py --devices "$DEVICES"
python benchmark/projection.py --devices "$DEVICES" --output results/projection.json
```

默认构造可精确表示的 FP16 数据，测试 1024、1920、2048、3968 和 4096 行。三组共享相同的输入和权重数值。在计时前核对输出并各预热 3 次，随后轮换执行顺序采样 5 轮，每个 NPU Event 区间连续执行 20 次。每轮先将区间时间除以 20，再取较慢 rank 的时间，最后取五轮平均。输出 JSON 保存每端样本、平均耗时（微秒）和耗时降幅。创建通信域、权重准备、同步会合和输出校验在计时区间外。

可选 `--capture DIR` 回放已保存的真实混合批次。目录下需要 `{length}-{site}-mix-r{rank}.pt`，其中 length 为 2048 或 4096，site 为 `full.3` 或 `gdn.0`，rank 为 0 或 1。每个文件用 `torch.save` 保存字典，含 `name`、`length`、`rank`、`region`（prompt 首行、结束行，左闭右开）与 `inputs`（本端激活和未转置的逻辑权重）。混合步只回放连续的 prompt 区间，实际行数随结果输出。

## 离线推理与 TTFT 对比

以下命令使用三个独立进程依次运行同一模式，每个进程同时覆盖 2K 和 4K。完整测试包含正确性检查。若仅验证功能，三条推理命令都加 `--check-only`，跳过最后的计时汇总命令。输出文件必须使用新路径。

```bash
(
  set -e
  for mode in eager graph; do
    dir="results/$mode"
    python benchmark/offline.py hccl --mode "$mode" --devices "$DEVICES" --output "$dir/hccl.json"
    for case in mc2 fused; do
      python benchmark/offline.py "$case" --mode "$mode" --devices "$DEVICES" \
        --reference "$dir/hccl.json" --output "$dir/$case.json"
    done
  done
  python benchmark/compare.py results/eager results/graph
)
```

两个 rank 都要实际调用目标层。每种长度先进行一次贪心输出检查，之后单独预热 3 轮并采样 5 轮。所有请求固定贪心生成 16 个 token，计时样本也逐条核对。结果汇总前检查模型参数、执行模式、输出及层覆盖，按输入长度和组别打印首条、平均、末条 TTFT 及相对 HCCL 的降幅。既有的不同采样策略或替换范围的文件请重新采集。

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

## 将 MoE 融合范围扩展到 Token Unpermute

离线 `fused-moe` 用 `--moe-combine` 指定专家输出的合并方式。三条 Attention、GDN 和 MoE 路径共用同一份调度信息。独立 Decode、图捕获和填充步继续用框架原路径。开启 `--fuse-mixed` 后，含 prompt 且满足行数条件的混合步可以合并验证行。关闭该开关时，扩展内核只接收完整的 prompt 步，混合步仍走已有的 MoE 尾部处理。

| 模式 | 专家输出与通信 |
|---|---|
| `off`（默认） | 框架执行 Token Unpermute，MemFabric 合并门控乘加与 AllReduce |
| `hccl4` | 将同样的本地计算分成四批，在计算流依次执行，通信流收到各批输出后调用 HCCL AllReduce |
| `ordered` | 8 个 AICore 共同计算一个包，轮值核收到对端同一包的 READY 后发起单边 GET ADD |
| `ready` | 轮值核短暂检查对端信号。若当前包还不能取，继续计算后续 token，每隔几行检查一次，退出内核前等齐所有包 |

要单独衡量 MoE 的收益，给 `fused-moe` 加上 `--moe-only`。两种 Attention 的投影和归约保留框架原路径。此时 `--moe-combine hccl4` 只加载本地计算内核，所有通信都走 HCCL，两个 rank 均不启动 MemFabric 会话。可用同一份 HCCL 结果分别对比 `hccl4` 与 `ordered`。不加 `--moe-only` 时，两个投影仍使用 MemFabric。

对于 M 个 token、每个 token 选择 8 个专家的情况，两个 rank 各有一份形状为 `[8M, 2048]` 的专家分组矩阵乘输出。扩展路径保留专家路由、两次分组矩阵乘、共享专家投影和 sigmoid。先算出共享分支，让路由分支合并时可以直接读取。根据逆索引依次读出 8 行，按原来的顺序用 FP32 累加路由概率乘专家输出，舍入到 FP16，再加上 FP16 的门控乘积。每个 rank 都产生形状为 `[M, 2048]` 的 FP16 结果。

```text
rank 0 / rank 1
    shared [M,2048] × gate [M,1] ────────────────┐
    expert [8M,2048] + index [8M] + prob [M,8]  │
           └─ gather → FP32 sum → FP16 ──────── Add
                                                 ├─ 本地 y，作为 GET ADD 的初值
                                                 └─ 对称区副本，供对端读取

计算核    [包 0] [包 1] [包 2] ... [包 7]       等待本核队列完成
通信      READY0 → GET ADD 0 ──────┐
                 READY1 → GET ADD 1 ────┐
                                         └─ 所有包完成后返回 y
```

这里的通信由参与计算的 AICore 提交，实际跨 die 读取和累加使用 SDMA。轮值核先确认本包所有核的写入完成，再通知对端。两个 rank 只读取对端的副本，避免读取已经被加过一次的结果。两块发送区按执行序号交替复用，调用方应让同一会话的操作按单流顺序执行。新内核返回后跳过原有尾部的第二次归约。`combined` 按模型层号统计扩展路径的命中次数，`calls` 包含原有尾部处理。

### 用相同的混合步比较各路径

先按上文生成相同设备和配置的 `hccl.json`。采集命令只做正确性检查，分别保存 2K、4K 首次混合步中从零计数的第 17 层输入与结果。目录由命令新建。模型计时请另起进程，去掉 `--capture-moe` 和 `--check-only`，为每种模式指定不同的 `--output`。

```bash
root="$PWD"
mode=eager
dir="$root/results/$mode"
cap="$dir/moe-inputs"
python benchmark/offline.py fused-moe --mode "$mode" --devices "$DEVICES" \
  --reference "$dir/hccl.json" --output "$dir/moe-check.json" \
  --fuse-mixed --moe-combine ordered --check-only --capture-moe "$cap"

IFS=, read -r first second <<< "$DEVICES"
run=(python "$root/benchmark/moe_combine.py" --devices "$first" "$second" --capture "$cap")
"${run[@]}"
mkdir "$dir/moe-profile"
(
  set -e
  cd "$dir/moe-profile"
  "${run[@]}" --profile
  for rank in r0 r1; do
    prof=$(find "$rank" -type d -name 'PROF_*' -print -quit)
    msprof --export=on --type=text --output="$(realpath "$prof")"
  done
  python "$root/benchmark/moe_device_times.py" .
)
```

`--cases` 接受用空格分隔的路径名。默认回放 A（框架原算子和 HCCL）、T（原 MemFabric 尾部）、B（本地合并后做整块 HCCL）、C2/C4/C8（分块 HCCL）、D80（先全部计算再通信）、E80（核内逐包 GET ADD）、R80（按就绪状态尝试 GET ADD）。D/E/R 后两位分别为分包数 1 到 8 和包长策略 0 等分、1 递增、2 递减。可在新目录单独运行 `--cases "native local A B C2 C3 C4 C5 C6 C7 C8"`，此时没有 MemFabric 会话和 Proxy。native 和 local 仅测原有和合并后的本地计算。

每组预热 3 次，采集 5 次。每次取同一 rank 从第一个设备任务开始到最后一个设备任务结束的时间，再取两个 rank 中较长的时间。`samples.csv` 保留逐次任务跨度、HCCL 时间和重叠量。`summary.json` 汇总平均值、中位数和样本标准差，单位均为微秒。分块 HCCL 的归约时间与本地计算可能重叠。MemFabric 内核的任务跨度已经包含等待和收尾。整网 TTFT 使用框架的首 token 指标。

## 在线补充测试

在服务端运行下列命令。使用 `--dry-run` 可以只打印启动参数。一次启动一个服务，依次选择 `hccl`、`mc2` 和 `fused`，测试完成后关闭前一个服务再切换。图模式加 `--mode graph`。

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
