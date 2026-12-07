#!/usr/bin/env bash
# 编译并运行310P AICPU首次自动部署回归。
#
# 用法：
#   DEVICE_BASE=2 bash run.sh                 # 编译后使用设备2/3运行
#   BYTES=131072 ROUNDS=100 bash run.sh       # 调整双向传输数据量和轮数
#   LOG_DIR=/path/to/logs bash run.sh         # 指定日志目录
#
# 编译和运行使用同一套CANN环境。详细说明见README.md。

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"

# ---------- 查找CANN安装路径 ----------
if [ -z "${ASCEND_HOME_PATH:-}" ]; then
    for cand in /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/cann*; do
        if [ -d "$cand" ]; then
            ASCEND_HOME_PATH="$cand"
            break
        fi
    done
fi
if [ -z "${ASCEND_HOME_PATH:-}" ]; then
    echo "ERROR: 未设置 ASCEND_HOME_PATH(例: /usr/local/Ascend/cann-9.1.0)"
    exit 1
fi
CANN_INC="$ASCEND_HOME_PATH/include"
CANN_LIB="$ASCEND_HOME_PATH/aarch64-linux/lib64"

# 主库四个静态库(主构建产物; 链接顺序由 --start-group/--end-group 包容环依赖)
MAIN_LIBS=(
    "$ROOT/build/src/smem/csrc/libmf_smem.a"
    "$ROOT/build/src/hybm/csrc/libmf_hybm_core.a"
    "$ROOT/build/src/acc_links/csrc/libacc_tcp_net.a"
    "$ROOT/build/src/acc_offload/csrc/libmf_acc_offload.a"
)

# ---------- 静态库缺失时先构建主库 ----------
ensure_main_build()
{
    local lib
    for lib in "${MAIN_LIBS[@]}"; do
        if [ ! -f "$lib" ]; then
            echo "[run.sh] 静态库不存在: $lib；开始构建(XPU_TYPE=NPU, BUILD_PYTHON=OFF)"
            cmake -S "$ROOT" -B "$ROOT/build" -DXPU_TYPE=NPU -DBUILD_PYTHON=OFF
            cmake --build "$ROOT/build" -j
            return 0
        fi
    done
}
ensure_main_build

LOG_DIR="${LOG_DIR:-/workspace/my-logs-dir/aicpu-deploy/$(date +%Y%m%d-%H%M%S-%N)}"
mkdir -p "$LOG_DIR"
export LD_LIBRARY_PATH="$CANN_LIB:${LD_LIBRARY_PATH:-}"
export MF_SDMA_ORCH_DIR="${MF_SDMA_ORCH_DIR:-$ROOT/build/src/hybm/ops/hybm_kernel}"
export MF_LOG_LEVEL=1
# 设备侧部署 SO 路径正则(自动部署校验用)
deploy_re='^/usr/lib64/aicpu_kernels/0/aicpu_kernels_device/libmf_sdma_orch_[0-9]+_[a-zA-Z0-9]+\.so$'

# ---------- 编译测试程序(main.asc 用 bisheng + 静态库; inspect.cpp 用 g++) ----------
bisheng --npu-arch=dav-2002 -O2 -std=c++17 -x asc "$ROOT/test/integration/aicpu_deploy/main.asc" \
 -o "$LOG_DIR/shmem_d2d" -I"$CANN_INC" -I"$ROOT/src/smem/include/host" \
 -I"$ROOT/src/smem/include/device" \
 -Wl,--start-group "${MAIN_LIBS[@]}" -Wl,--end-group \
 -L"$CANN_LIB" -lascendcl -lruntime -ldl -pthread -lm
g++ -O2 -std=c++17 "$ROOT/test/integration/aicpu_deploy/inspect.cpp" -o "$LOG_DIR/inspect" \
 -I"$CANN_INC" -I"$ROOT/tools/aicpu_kernel_deploy" \
 -I"$ROOT/src/hybm/ops/hybm_kernel" -I"$ROOT/src/smem/include/device" \
 -L"$CANN_LIB" -lascendcl -lruntime

export DEPLOY_INSPECT_SECONDS="${DEPLOY_INSPECT_SECONDS:-15}"
pids=()
coproc INSPECTOR { timeout --kill-after=10s 300s "$LOG_DIR/inspect" "${DEVICE_BASE:-2}" \
    "$MF_SDMA_ORCH_DIR/libmf_sdma_orch.so" 2> "$LOG_DIR/inspect.log"; }
inspector_pid=$INSPECTOR_PID
trap 'for pid in "${pids[@]}" "$inspector_pid"; do kill "$pid" 2>/dev/null || true; done' EXIT
read -r -t 45 reply <&"${INSPECTOR[0]}"
if [[ "$reply" != READY ]]; then echo "ERROR inspector not ready"; exit 1; fi
probe()
{
    printf '%s\n' "$1" >&"${INSPECTOR[1]}"
    read -r -t 45 reply <&"${INSPECTOR[0]}"
    if [[ "$reply" != 0 ]]; then echo "ERROR device inspection failed: $1 ret=$reply"; exit 1; fi
}
for run in 1 2; do
    pids=()
    for rank in 0 1; do
        timeout --kill-after=10s 180s "$LOG_DIR/shmem_d2d" "$rank" "$((${DEVICE_BASE:-2} + rank))" \
          "${STORE_URL:-tcp://127.0.0.1:18792}" "${BYTES:-131072}" "${ROUNDS:-100}" \
          > "$LOG_DIR/run$run-rank$rank.log" 2>&1 &
        pids+=("$!")
    done
    for rank in 0 1; do
        log="$LOG_DIR/run$run-rank$rank.log"
        for attempt in $(seq 1 60); do
            if grep -q 'kernel deployed to CP1 search path' "$log"; then break; fi
            sleep 1
        done
        path="$(sed -n 's/.*kernel deployed to CP1 search path.* dst: //p' "$log" | head -1)"
        if [[ ! "$path" =~ $deploy_re ]]; then
            echo "ERROR invalid deployed path: $path"; exit 1
        fi
        nonce="$(sed -n 's/.*kernel deployed to CP1 search path.* nonce: \([0-9]*\).*/\1/p' "$log" | head -1)"
        probe "present $path $nonce"
    done
    ret=0
    for pid in "${pids[@]}"; do wait "$pid" || ret=1; done
    if ((ret)); then cat "$LOG_DIR"/run"$run"-rank*.log; exit 1; fi
    for rank in 0 1; do
        log="$LOG_DIR/run$run-rank$rank.log"
        for text in 'automatic deploy begin' 'kernel deployed to CP1 search path' \
                    'deployment files absence verified' 'automatic deploy file removed' \
                    'full_payload_checked=1' 'cleanup_complete=1'; do
            if ! grep -q "$text" "$log"; then echo "ERROR missing $text in $log"; exit 1; fi
        done
        path="$(sed -n 's/.*kernel deployed to CP1 search path.* dst: //p' "$log" | head -1)"
        nonce="$(sed -n 's/.*kernel deployed to CP1 search path.* nonce: \([0-9]*\).*/\1/p' "$log" | head -1)"
        probe "absent $path $nonce"
        grep -E 'automatic deploy|byte-for-byte verified|absence verified|PASS' "$log"
    done
done
printf 'exit\n' >&"${INSPECTOR[1]}"
wait "$inspector_pid"
echo "Logs: $LOG_DIR"
