#!/bin/bash
# run_test.sh — Unified vLLM TTFT test runner
#
# Run MemCache workloads and vLLM integration tests.
#
# Usage:
#   bash run_test.sh --memcache-dir <DIR> [options]
#
# Environment variables:
#   MMC_TEST_VLLM_MODEL_PATH <PATH>          W8A8 model path (required for integration/
#                                           puredram; not needed for workload)
#
# Options:
#   --memcache-dir <DIR>                    memcache repo dir (required)
#   --type workload|integration|puredram  test type (default: workload)
#                                           integration: 2 specs (integration/puredram) TP=2
#                                           puredram: only puredram spec, TP=2
#   --rank 2                                rank count; integration uses TP=2 only (default: 2)
#   --device-ids <a,b>                      NPU device IDs, 2 devices for TP=2 (必选，同一张
#                                           Duo 卡的两个 die)
#   --filter <name>                         pytest -m marker filter (e.g. rank2)
#   --corpus <PATH>                         prefix_cache_ratio_test 语料 jsonl（integration 可选；
#                                           未提供则跳过 prefix_cache_ratio_test）
#   --result-dir <DIR>                      prefix_cache_ratio_test 结果目录（integration 可选；
#                                           各 mode 写入 <DIR>/<mode>/）
#   --test-filter <a,b>                     integration 下指定测试文件（逗号分隔，仅 integration 生效）：
#                                           vllm_simple_test, prefix_cache_ratio_test
#                                           未指定则跑全部
#   --model <PATH>                          W8A8 模型路径（integration/puredram 必填，workload 不需要）；
#                                           未指定时透传环境变量 MMC_TEST_VLLM_MODEL_PATH
#   --prefix-output-tokens <N>              prefix_cache_ratio_test 每条请求输出 token 数（默认 10，
#                                           功能验证规模；正式性能测试可传 2048）
#   --log                                   enable file logging to retest_logs/
#   --skip-clean                            skip env cleanup before tests
#   --split                                 run each integration test separately with NPU cleanup
#                                           between (recommended for 310P3)
#   --gpu-mem-util <float>                  GPU memory utilization for vLLM (default: per-spec built-in:
#                                           integration 0.80 / puredram 0.60).
#                                           指定后覆盖两规格默认值，统一使用该值。
#   --help                                  show help
#
# Examples:
#   # MemCache workload tests
#   bash run_test.sh --memcache-dir /path/to/memcache --type workload --device-ids 6,7
#
#   # 2 规格 TP=2 命中率可调 TTFT 功能验证（vllm_simple_test + prefix_cache_ratio_test）
#   bash run_test.sh --memcache-dir /path/to/memcache --type integration --rank 2 --device-ids 6,7 \
#       --corpus /path/to/prefix75.jsonl --result-dir /path/to/results --log
#
#   # 仅跑 vllm_simple_test（不提供 corpus/result-dir 自动跳过 prefix_cache_ratio_test）
#   bash run_test.sh --memcache-dir /path/to/memcache --type integration --rank 2 --device-ids 6,7 --log
#
#   # 仅跑 prefix_cache_ratio_test（跳过 vllm_simple_test，指定设备）
#   bash run_test.sh --memcache-dir /path/to/memcache --type integration \
#       --test-filter prefix_cache_ratio_test --device-ids 6,7 \
#       --corpus /path/to/prefix75.jsonl --result-dir /path/to/results --log
#
#   # 单独跑 puredram 规格
#   bash run_test.sh --memcache-dir /path/to/memcache --type puredram --device-ids 6,7 --log

set -euo pipefail

readonly PKG_DIR="$(cd "$(dirname "$0")" && pwd)"

# ============================================================================
# Parameter parsing
# ============================================================================
MEMCACHE_DIR=""
TEST_TYPE="workload"
RANK="2"
DEVICE_IDS=""
TEST_FILTER=""
CORPUS=""
RESULT_DIR_BASE=""
ENABLE_LOG=0
SKIP_CLEAN=0
SPLIT_TESTS=0
TEST_FILE_FILTER=""
# integration 两规格统一 GPU 显存利用率默认值：puredram 配 10GB DRAM，
# 需留足 headroom；35B 大模型共享设备时也按此默认。0.75 为两规格共用安全值。
GPU_MEM_UTIL=""
# W8A8 模型路径：未指定 --model 时透传环境变量 MMC_TEST_VLLM_MODEL_PATH；
# 两者均未设置时 integration 的 prefix_cache_ratio_test 与 vllm_simple_test 会跳过。
VLLM_MODEL="${MMC_TEST_VLLM_MODEL_PATH:-}"
# prefix_cache_ratio_test 每条请求输出 token 数；未指定时用脚本默认 10（功能验证规模），
# 不再沿用环境变量旧默认 2048（正式性能测试规模，耗时极长）。
PREFIX_OUTPUT_TOKENS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --memcache-dir)       MEMCACHE_DIR="$2"; shift 2 ;;
        --type)               TEST_TYPE="$2"; shift 2 ;;
        --rank)               RANK="$2"; shift 2 ;;
        --device-ids)         DEVICE_IDS="$2"; shift 2 ;;
        --filter)             TEST_FILTER="$2"; shift 2 ;;
        --corpus)             CORPUS="$2"; shift 2 ;;
        --result-dir)         RESULT_DIR_BASE="$2"; shift 2 ;;
        --gpu-mem-util)       GPU_MEM_UTIL="$2"; shift 2 ;;
        --model)              VLLM_MODEL="$2"; shift 2 ;;
        --prefix-output-tokens) PREFIX_OUTPUT_TOKENS="$2"; shift 2 ;;
        --log)                ENABLE_LOG=1; shift ;;
        --skip-clean)         SKIP_CLEAN=1; shift ;;
        --split)              SPLIT_TESTS=1; shift ;;
        --test-filter)        TEST_FILE_FILTER="$2"; shift 2 ;;
        --help|-h)            sed -n '2,40p' "$0"; exit 0 ;;
        *) echo "[ERROR] 未知参数: $1"; exit 1 ;;
    esac
done

[[ -z "$MEMCACHE_DIR" ]] && { echo "[ERROR] --memcache-dir <DIR> 是必选参数"; exit 1; }
[[ ! -d "$MEMCACHE_DIR" ]] && { echo "[ERROR] 目录不存在: $MEMCACHE_DIR"; exit 1; }

# --gpu-mem-util 指定后覆盖 integration 两规格默认显存利用率；未指定时由测试按规格内置默认。
# 通过环境变量 MMC_TEST_GPU_MEM_UTIL_OVERRIDE 透传给 vllm_simple_test.py。
if [[ -n "$GPU_MEM_UTIL" ]]; then
    export MMC_TEST_GPU_MEM_UTIL_OVERRIDE="$GPU_MEM_UTIL"
else
    unset MMC_TEST_GPU_MEM_UTIL_OVERRIDE
fi

# --model 透传给 vllm_simple_test.py 与 prefix_cache_ratio_test.py；
# integration/puredram 必填，workload 不需要（直连存储 API，不经模型）。
if [[ -n "$VLLM_MODEL" ]]; then
    export MMC_TEST_VLLM_MODEL_PATH="$VLLM_MODEL"
fi
# --prefix-output-tokens 指定后透传给 prefix_cache_ratio_test.py；未指定时用默认 10。
# 仅在 run_prefix_cache_ratio 内引用，不导出到环境变量，避免影响 vllm_simple_test.py。

case "$TEST_TYPE" in
    workload|integration|puredram) ;;
    *) echo "[ERROR] --type 只能是 workload, integration 或 puredram"; exit 1 ;;
esac

# integration/puredram 需要 W8A8 模型路径；workload 直连存储 API 不经模型，不强制。
# 用 ${VAR:-} 形式安全引用，避免 set -u 下环境变量未定义时报错。
if [[ "$TEST_TYPE" != "workload" && -z "${MMC_TEST_VLLM_MODEL_PATH:-}" ]]; then
    echo "[ERROR] --model <PATH> 是必选参数（--type=$TEST_TYPE 需要 W8A8 模型）" >&2
    exit 1
fi

if [[ -n "$RANK" && "$RANK" != "2" ]]; then
    echo "[ERROR] --rank 当前只支持 2 (TP=2); 得到: $RANK"
    exit 1
fi

# --test-filter 仅对 integration 生效；校验文件名合法性。
readonly VALID_TEST_FILES="vllm_simple_test prefix_cache_ratio_test"
if [[ -n "$TEST_FILE_FILTER" && "$TEST_TYPE" != "integration" ]]; then
    echo "[WARN] --test-filter 仅对 --type integration 生效，当前 --type=$TEST_TYPE，忽略"
    TEST_FILE_FILTER=""
fi
if [[ -n "$TEST_FILE_FILTER" ]]; then
    IFS=',' read -ra _filters <<< "$TEST_FILE_FILTER"
    for _f in "${_filters[@]}"; do
        if [[ " $VALID_TEST_FILES " != *" $_f "* ]]; then
            echo "[ERROR] --test-filter 非法文件名: $_f; 只支持: $VALID_TEST_FILES"
            exit 1
        fi
    done
fi

# Device ID count must match rank count (TP=2 → 2 devices)
DEV_COUNT=$(echo "$DEVICE_IDS" | tr ',' '\n' | wc -l)
if [[ -z "$DEVICE_IDS" ]]; then
    echo "[ERROR] --device-ids <a,b> 是必选参数（TP=2 需同一张 Duo 卡的两个 die）"
    exit 1
fi
if [[ "$DEV_COUNT" -ne "$RANK" ]]; then
    echo "[ERROR] --device-ids 设备数 ($DEV_COUNT) 与 --rank ($RANK) 不匹配"
    exit 1
fi

# ============================================================================
# Logging setup
# ============================================================================
LOG_FILE=""
if [[ "$ENABLE_LOG" -eq 1 ]]; then
    LOG_DIR="$PKG_DIR/retest_logs"
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)
    LOG_FILE="$LOG_DIR/${TEST_TYPE}_${DEVICE_IDS//,/_}_${TIMESTAMP}.log"
    mkdir -p "$LOG_DIR"
fi

log() {
    if [[ -n "$LOG_FILE" ]]; then
        echo "$@" | tee -a "$LOG_FILE"
    else
        echo "$@"
    fi
}

# ============================================================================
# Environment setup
# ============================================================================
export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}"
export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_KERNEL_META_DIR="${ASCEND_KERNEL_META_DIR:-/tmp/ascend_kernel_meta}"
mkdir -p "$ASCEND_KERNEL_META_DIR"
export LD_LIBRARY_PATH="$MEMCACHE_DIR/output/memcache/lib64:${LD_LIBRARY_PATH}"

for mod in memcache_hybrid memfabric_hybrid; do
    libdir=$(python3 -c "import $mod, os; print(os.path.dirname($mod.__file__)+'/lib')" 2>/dev/null || echo "")
    [[ -n "$libdir" && -d "$libdir" ]] && export LD_LIBRARY_PATH="$libdir:${LD_LIBRARY_PATH}"
done

MF_OUTPUT="$MEMCACHE_DIR/3rdparty/memfabric_hybrid/output"
for dir in "$MF_OUTPUT/acc_offload/lib64" "$MF_OUTPUT/hybm/lib64" "$MF_OUTPUT/smem/lib64"; do
    [[ -d "$dir" ]] && export LD_LIBRARY_PATH="$dir:$LD_LIBRARY_PATH"
done

export MMC_MEMCACHE_DIR="$MEMCACHE_DIR"
export MMC_META_CONFIG_PATH="$MEMCACHE_DIR/config/mmc-meta.conf"

# ============================================================================
# Config selection + protocol switch
# ============================================================================
resize_shm_for_dram() {
    local min_gb="${1:-50}"
    local target_gb="${2:-100}"
    local SHM_SIZE SHM_SIZE_GB
    SHM_SIZE=$(df --output=size -B1 /dev/shm | tail -1)
    SHM_SIZE_GB=$((SHM_SIZE / 1024 / 1024 / 1024))
    if [[ "$SHM_SIZE_GB" -lt "$min_gb" ]]; then
        log "[WARN] /dev/shm is ${SHM_SIZE_GB}GB, need >= ${min_gb}GB for 4 ranks x 10GB DRAM"
        log "[INFO] Resizing /dev/shm to ${target_gb}GB..."
        mount -o remount,size=${target_gb}G /dev/shm
        SHM_SIZE_GB=$(df --output=size -B1 /dev/shm | tail -1 | awk '{printf "%d", $1/1024/1024/1024}')
    fi
    log "[INFO] /dev/shm size: ${SHM_SIZE_GB}GB"
}

case "$TEST_TYPE" in
    workload)
        export MMC_LOCAL_CONFIG_PATH="$PKG_DIR/cases/config/mmc-local-workload.conf"
        ;;
    integration|puredram)
        # 两种规格的 100% 命中 TTFT 功能验证用例各自管理 MetaService 与配置，
        # shell 层只设置 TP=2 和设备号；/dev/shm 需容纳 puredram 的 10GB×2。
        resize_shm_for_dram 30 100
        export MMC_TEST_TENSOR_PARALLEL_SIZE="$RANK"
        ;;
esac

# Device IDs
export MMC_TEST_DEVICE_IDS="$DEVICE_IDS"
IFS=',' read -ra _devs <<< "$DEVICE_IDS"
export MMC_TEST_DEVICE_ID="${_devs[0]}"
export MMC_TEST_DEVICE_ID_2="${_devs[1]:-${_devs[0]}}"
export MMC_TEST_DEVICE_ID_3="${_devs[2]:-${_devs[1]:-${_devs[0]}}}"
export MMC_TEST_DEVICE_ID_4="${_devs[3]:-${_devs[2]:-${_devs[1]:-${_devs[0]}}}}"

# ============================================================================
# Print info
# ============================================================================
log "[INFO] === vLLM TTFT test runner ==="
log "[INFO]   PKG_DIR          = $PKG_DIR"
log "[INFO]   MEMCACHE_DIR     = $MEMCACHE_DIR"
log "[INFO]   TEST_TYPE        = $TEST_TYPE"
log "[INFO]   RANK             = ${RANK:-<n/a>}"
log "[INFO]   DEVICE_IDS       = $DEVICE_IDS"
log "[INFO]   FILTER           = ${TEST_FILTER:-<none>}"
log "[INFO]   TEST_FILE_FILTER = ${TEST_FILE_FILTER:-<all>}"
log "[INFO]   TP               = ${MMC_TEST_TENSOR_PARALLEL_SIZE:-<auto>}"
log "[INFO]   GPU_MEM_UTIL     = ${GPU_MEM_UTIL:-<per-spec default>}"
log "[INFO]   VLLM_MODEL       = ${MMC_TEST_VLLM_MODEL_PATH:-<unset>}"
log "[INFO]   PREFIX_OUT_TOKENS= ${PREFIX_OUTPUT_TOKENS:-<default 10>}"
log "[INFO]   ASCEND_HOME_PATH = ${ASCEND_HOME_PATH:-<unset>}"
[[ -n "$LOG_FILE" ]] && log "[INFO]   LOG_FILE         = $LOG_FILE"
log ""

# ============================================================================
# NPU detection
# ============================================================================
check_npu() {
    local total
    total=$(ls -d /dev/davinci[0-9]* 2>/dev/null | wc -l || true)
    [[ "$total" -eq 0 ]] && return 1
    # 不用 npu-smi info：驱动异常时该命令会卡死。设备文件存在即认为 NPU 存在，
    # 设备健康度由后续 check_env.sh 预检判断。
    return 0
}
if ! check_npu; then
    log "[SKIP] No NPU detected"
    exit 0
fi
log "[INFO] NPU detected"

# ============================================================================
# Pre-flight: 驱动健康预检
# 驱动异常时 put_from_layers 的 ioctl 退化数千倍，导致 workload 单次 prefill
# 从 ~4ms 退化到 ~27s。提前做一次 256MB D2D 拷贝，超 50ms 即中止，避免浪费时间。
# ============================================================================
log "[INFO] 预检目标设备驱动健康: $DEVICE_IDS"
if ! bash "$PKG_DIR/check_env.sh" --device-ids "$DEVICE_IDS" 2>&1 | while IFS= read -r line; do log "$line"; done; then
    log "[ERROR] 预检失败，中止测试。排查: dmesg | grep 'devmm.*Map address failed'"
    exit 1
fi

# Verify the repository revisions and runtime packages before starting tests.
VERIFY_ARGS=(verify --memcache-dir "$MEMCACHE_DIR")
if [[ "$TEST_TYPE" == integration || "$TEST_TYPE" == puredram ]]; then
    VERIFY_ARGS+=(--require-vllm)
fi
python3 "$PKG_DIR/source_manifest.py" "${VERIFY_ARGS[@]}"

# ============================================================================
# Clean stale environment
# ============================================================================
CLEAN_SCRIPT="$MEMCACHE_DIR/debug/test/clean_stale_env.sh"
if [[ "$SKIP_CLEAN" -eq 1 || "$TEST_TYPE" == "integration" ]]; then
    log "[INFO] 跳过全局环境清理"
elif [[ -f "$CLEAN_SCRIPT" ]]; then
    log "[INFO] 清理残留进程和 IPC 资源..."
    if [[ -n "$LOG_FILE" ]]; then
        bash "$CLEAN_SCRIPT" 2>&1 | tee -a "$LOG_FILE"
    else
        bash "$CLEAN_SCRIPT"
    fi
else
    log "[WARN] clean_stale_env.sh 未找到: $CLEAN_SCRIPT"
    log "[WARN] 建议手动清理: pkill -9 -f 'mmc_meta_service|VLLM::'; rm -f /dev/shm/mf_dram_*"
fi
log ""

# ============================================================================
# MetaService management
# ============================================================================
readonly META_SERVICE_PORT=5000
readonly META_BOOTSTRAP_SECONDS=3
META_PID=""
META_STARTED_BY_US=false

is_port_listening() {
    local port="$1"
    if command -v ss &>/dev/null; then
        ss -tlnp 2>/dev/null | grep -q ":$port " && return 0
    elif command -v netstat &>/dev/null; then
        netstat -tlnp 2>/dev/null | grep -q ":$port " && return 0
    else
        timeout 2 bash -c "echo >/dev/tcp/127.0.0.1/$port" 2>/dev/null && return 0
    fi
    return 1
}

start_meta_service() {
    log "[INFO] Starting MetaService..."
    local meta_bin="$MEMCACHE_DIR/output/memcache/bin/mmc_meta_service"
    if [[ -f "$meta_bin" ]]; then
        "$meta_bin" &
    else
        python3 -c "from memcache_hybrid import MetaService; MetaService.main()" &
    fi
    META_PID=$!
    META_STARTED_BY_US=true
    sleep "$META_BOOTSTRAP_SECONDS"
    if kill -0 "$META_PID" 2>/dev/null; then
        log "[INFO] MetaService started (PID: $META_PID)"
        return 0
    else
        log "[ERROR] MetaService failed to start"
        return 1
    fi
}

stop_meta_service() {
    if $META_STARTED_BY_US && [[ -n "$META_PID" ]] && kill -0 "$META_PID" 2>/dev/null; then
        log "[INFO] Stopping MetaService (PID: $META_PID)..."
        kill "$META_PID" 2>/dev/null || true
        wait "$META_PID" 2>/dev/null || true
        META_STARTED_BY_US=false
    fi
}

cleanup_meta() {
    stop_meta_service
    if [[ "$TEST_TYPE" != "integration" ]]; then
        pkill -9 -f 'VLLM::' 2>/dev/null || true
    fi
}
trap cleanup_meta EXIT

ensure_meta_service() {
    if is_port_listening "$META_SERVICE_PORT"; then
        log "[INFO] MetaService already running on port $META_SERVICE_PORT"
    else
        start_meta_service || { log "[ERROR] MetaService failed to start"; exit 1; }
    fi
}

# ============================================================================
# Run pytest (continue on failure to collect all errors)
# ============================================================================
run_pytest() {
    log "[INFO] pytest $*"
    cd "$PKG_DIR"
    set +e
    if [[ -n "$LOG_FILE" ]]; then
        python3 -m pytest "$@" 2>&1 | tee -a "$LOG_FILE"
    else
        python3 -m pytest "$@"
    fi
    local exit_code=$?
    set -e
    log "[INFO] pytest exit code: $exit_code"
    return $exit_code
}

# ============================================================================
# Test type implementations
# ============================================================================

# Shared cleanup between split tests: kill stale processes + restart MetaService.
cleanup_between_tests() {
    if [[ "$TEST_TYPE" == "integration" ]]; then
        return
    fi
    if [[ -f "$CLEAN_SCRIPT" ]]; then
        log "[INFO] Cleaning NPU between split tests..."
        if [[ -n "$LOG_FILE" ]]; then
            bash "$CLEAN_SCRIPT" 2>&1 | tee -a "$LOG_FILE"
        else
            bash "$CLEAN_SCRIPT"
        fi
    fi
    stop_meta_service
    sleep 10
    ensure_meta_service
}

# Run pytest tests one-by-one with NPU cleanup between each.
# Args: test_file test_name1 test_name2 ...
run_pytest_split() {
    local test_file="$1"; shift
    local -a test_names=("$@")
    local overall=0
    for tname in "${test_names[@]}"; do
        log ""
        log "[INFO] === Split run: $tname ==="
        run_pytest "$test_file" -v -s -k "$tname"
        local rc=$?
        [[ $rc -ne 0 ]] && overall=$rc
        cleanup_between_tests
    done
    return $overall
}

run_workload() {
    ensure_meta_service
    local test_dir="$PKG_DIR/cases/python/memcache/workload/"
    if [[ -n "$TEST_FILTER" ]]; then
        run_pytest "$test_dir" -v -s -m "$TEST_FILTER"
    else
        run_pytest "$test_dir" -v -s -m workload
    fi
}

run_prefix_cache_ratio() {
    # prefix_cache_ratio_test 是 CLI 脚本（非 pytest），需要 --corpus/--result-dir/--model。
    # 未提供 --corpus/--result-dir 或 MMC_TEST_VLLM_MODEL_PATH 时跳过，不影响 integration 主体。
    if [[ -z "$CORPUS" || -z "$RESULT_DIR_BASE" ]]; then
        log "[SKIP] prefix_cache_ratio_test: 需要 --corpus 和 --result-dir；未提供，跳过"
        return 0
    fi
    if [[ -z "${MMC_TEST_VLLM_MODEL_PATH:-}" ]]; then
        log "[SKIP] prefix_cache_ratio_test: MMC_TEST_VLLM_MODEL_PATH 未设置，跳过"
        return 0
    fi

    local test_file="$PKG_DIR/cases/python/memcache/integration/prefix_cache_ratio_test.py"
    local samples="${MMC_TEST_PREFIX_SAMPLES:-3}"
    # output_tokens 优先级：--prefix-output-tokens > 环境变量 MMC_TEST_PREFIX_OUTPUT_TOKENS > 默认 10。
    # 默认 10 与 prefix_cache_ratio_test.py 自身默认一致，用于功能验证；
    # 正式性能测试显式传更大值（如 2048）。
    local output_tokens="${PREFIX_OUTPUT_TOKENS:-${MMC_TEST_PREFIX_OUTPUT_TOKENS:-10}}"
    # prefix_cache_ratio_test 的 memcache_dram 模式专用配置：
    # device_sdma + 2GB DRAM + 0 HBM，与 docs/prefix_cache_ratio_35b.md line 60/114 的测试条件一致。
    # HBM=0 使 100% 共享场景恢复 3072 tokens（而非 HBM=2GB 时的 4095），首 token 与 seed 一致。
    # disabled/native 模式不接 MetaService，MMC_LOCAL_CONFIG_PATH 对它们无影响。
    # 见 docs/prefix_cache_ratio_35b.md。--gpu-mem-util 指定时优先使用，其次 MMC_TEST_GPU_MEM_UTIL。
    export MMC_LOCAL_CONFIG_PATH="$PKG_DIR/cases/config/mmc-local-prefix-ratio-2rank.conf"
    if [[ -n "${MMC_TEST_GPU_MEM_UTIL_OVERRIDE:-}" ]]; then
        export MMC_TEST_GPU_MEM_UTIL="$MMC_TEST_GPU_MEM_UTIL_OVERRIDE"
    else
        export MMC_TEST_GPU_MEM_UTIL="${MMC_TEST_GPU_MEM_UTIL:-0.75}"
    fi

    log ""
    log "[INFO] === prefix_cache_ratio_test (3 modes, samples=$samples, output_tokens=$output_tokens) ==="
    local overall=0
    for mode in disabled native memcache_dram; do
        log ""
        log "[INFO] --- prefix_cache_ratio_test mode=$mode ---"
        if [[ "$mode" == "memcache_dram" ]]; then
            # memcache_dram 接外部 connector，需 MetaService 以 device_sdma 配置运行。
            ensure_meta_service
        fi
        local mode_dir="$RESULT_DIR_BASE/$mode"
        mkdir -p "$mode_dir"
        set +e
        if [[ -n "$LOG_FILE" ]]; then
            python3 "$test_file" \
                --model "$MMC_TEST_VLLM_MODEL_PATH" \
                --corpus "$CORPUS" \
                --result-dir "$mode_dir" \
                --mode "$mode" \
                --tp "$RANK" \
                --devices "$DEVICE_IDS" \
                --samples "$samples" \
                --output-tokens "$output_tokens" 2>&1 | tee -a "$LOG_FILE"
        else
            python3 "$test_file" \
                --model "$MMC_TEST_VLLM_MODEL_PATH" \
                --corpus "$CORPUS" \
                --result-dir "$mode_dir" \
                --mode "$mode" \
                --tp "$RANK" \
                --devices "$DEVICE_IDS" \
                --samples "$samples" \
                --output-tokens "$output_tokens"
        fi
        local rc=$?
        set -e
        log "[INFO] mode=$mode exit code: $rc"
        [[ $rc -ne 0 ]] && overall=$rc
        # 清理 vLLM 进程，避免下一 mode 端口/显存残留。
        pkill -9 -f "vllm serve" 2>/dev/null || true
        sleep 3
        pkill -9 -f "VLLM::" 2>/dev/null || true
    done
    return $overall
}

run_integration() {
    if ! python3 -c "import vllm" 2>/dev/null; then
        log "[SKIP] vLLM not available, skipping integration tests"
        exit 0
    fi

    # --test-filter 指定时只跑指定文件；未指定则跑全部（向后兼容）。
    local run_simple=1 run_prefix=1
    if [[ -n "$TEST_FILE_FILTER" ]]; then
        run_simple=0
        run_prefix=0
        IFS=',' read -ra _filters <<< "$TEST_FILE_FILTER"
        for _f in "${_filters[@]}"; do
            case "$_f" in
                vllm_simple_test)        run_simple=1 ;;
                prefix_cache_ratio_test) run_prefix=1 ;;
            esac
        done
    fi

    # 1) vllm_simple_test: 2 规格 TP=2 命中率可调 TTFT 功能验证
    local pytest_rc=0
    if [[ "$run_simple" -eq 1 ]]; then
        local test_file="$PKG_DIR/cases/python/memcache/integration/vllm_simple_test.py"
        if [[ -n "$TEST_FILTER" ]]; then
            run_pytest "$test_file" -v -s -m "$TEST_FILTER"
        elif [[ "$SPLIT_TESTS" -eq 1 ]]; then
            # 每个规格单独跑，中间做 NPU 清理（310P3 vLLM 退出会遗留 NPU context）。
            run_pytest_split "$test_file" \
                "test_integration_hit_ttft" \
                "test_puredram_hit_ttft"
        else
            # 2 个规格（integration/puredram）TP=2 命中率可调 TTFT 功能验证。
            # 命中率由 MMC_TEST_HIT_RATIO 控制（默认 0.5 = 50%）。
            run_pytest "$test_file" -v -s -m rank2
        fi
        pytest_rc=$?
    else
        log "[INFO] --test-filter 跳过 vllm_simple_test"
    fi

    # 2) prefix_cache_ratio_test: disabled/native/memcache_dram 三 mode 共享前缀 TTFT
    #    未提供 --corpus/--result-dir 时自动跳过。
    local prefix_rc=0
    if [[ "$run_prefix" -eq 1 ]]; then
        run_prefix_cache_ratio || prefix_rc=$?
    else
        log "[INFO] --test-filter 跳过 prefix_cache_ratio_test"
    fi

    # 任一阶段失败则整体失败。
    [[ $pytest_rc -ne 0 ]] && return $pytest_rc
    return $prefix_rc
}

run_puredram() {
    if ! python3 -c "import vllm" 2>/dev/null; then
        log "[SKIP] vLLM not available, skipping pure-DRAM tests"
        exit 0
    fi
    ensure_meta_service
    local test_file="$PKG_DIR/cases/python/memcache/integration/vllm_simple_test.py"
    log "[INFO] Starting pure-DRAM spec (host_shm, 0 HBM, 10GB DRAM, TP=2)..."
    run_pytest "$test_file" -v -s -k "test_puredram_hit_ttft"
}

# ============================================================================
# Main dispatch
# ============================================================================
OVERALL_EXIT=0

case "$TEST_TYPE" in
    workload)
        run_workload || OVERALL_EXIT=$?
        ;;
    integration)
        run_integration || OVERALL_EXIT=$?
        ;;
    puredram)
        run_puredram || OVERALL_EXIT=$?
        # Cleanup vLLM processes after pure-DRAM tests
        pkill -9 -f "vllm serve" 2>/dev/null || true
        sleep 3
        pkill -9 -f "VLLM::" 2>/dev/null || true
        ;;
esac

log "[INFO] Done. Exit code: $OVERALL_EXIT"
[[ -n "$LOG_FILE" ]] && log "[INFO] Full log: $LOG_FILE"
exit $OVERALL_EXIT
