#!/usr/bin/env bash
# 编译并运行310P GM归约及结果消费组合场景测试。
#
# 用法：
#   DEVICE_BASE=6 bash run.sh            # 编译后使用设备6/7运行
#   bash run.sh --build-only             # 仅编译，输出 /tmp/mf_gm_collective_demo
#   DEVICE_BASE=6 bash run.sh --run-only  # 使用已有程序运行
#
# DEVICE_BASE指定起始设备索引，默认6。SCENARIO指定场景(默认moe)，ROWS指定行数(默认80)。
# BACKEND指定后端(默认tiled-sync bulk-sync bulk-fused bulk-owned hccl)。
# PROFILE=1 启用 msprof 采样。编译和运行使用同一套CANN环境。详细说明见上级 README.md。

set -euo pipefail

# ---------- 构建路径 ----------
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)" # benchmark/shmem/collective/<本目录> 上溯四级即仓库根
KERNEL_DIR="$ROOT/build/src/hybm/ops/hybm_kernel"
EX_SRC="$SCRIPT_DIR/main.asc"
EX_BIN="/tmp/mf_gm_collective_demo"
BUILD_ONLY=0
RUN_ONLY=0

# 主库静态库(主构建产物; 链接顺序由 --start-group/--end-group 包容环依赖)
MAIN_LIBS=(
    "$ROOT/build/src/smem/csrc/libmf_smem.a"
    "$ROOT/build/src/hybm/csrc/libmf_hybm_core.a"
    "$ROOT/build/src/acc_links/csrc/libacc_tcp_net.a"
    "$ROOT/build/src/acc_offload/csrc/libmf_acc_offload.a"
)

# ---------- 运行模式 ----------
for arg in "$@"; do
    case "$arg" in
        --build-only) BUILD_ONLY=1 ;;
        --run-only) RUN_ONLY=1 ;;
        *) echo "ERROR: 未知参数: $arg (支持 --build-only / --run-only)"; exit 1 ;;
    esac
done
if [ "$BUILD_ONLY" -eq 1 ] && [ "$RUN_ONLY" -eq 1 ]; then
    echo "ERROR: --build-only 与 --run-only 互斥"
    exit 1
fi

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

# ---------- 检查编译器 ----------
if ! command -v bisheng >/dev/null 2>&1; then
    echo "ERROR: bisheng 不在 PATH(CANN 工具链 bin 下)"
    exit 1
fi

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

# ---------- 编译测试程序(.asc 用 bisheng + 静态库 + HCCL) ----------
build_test()
{
    echo "[run.sh] 编译测试程序: $EX_SRC -> $EX_BIN"
    bisheng --npu-arch=dav-2002 -O2 -std=c++17 -w \
        -x asc "$EX_SRC" -x none -o "$EX_BIN" \
        -I"$CANN_INC" \
        -I"$ROOT/src/smem/include/host" -I"$ROOT/src/smem/include/device" \
        -Wl,--start-group "${MAIN_LIBS[@]}" -Wl,--end-group \
        -L"$CANN_LIB" -lhccl -lascendcl -lruntime \
        -ldl -pthread -lm
    echo "[run.sh] 编译完成: $EX_BIN"
}

# ---------- 运行 ----------
run_test()
{
    if [ ! -x "$EX_BIN" ]; then
        echo "ERROR: 测试程序未编译(先跑 bash run.sh --build-only): $EX_BIN"
        exit 1
    fi
    export MF_SDMA_ORCH_DIR="${MF_SDMA_ORCH_DIR:-$KERNEL_DIR}"
    export LD_LIBRARY_PATH="$CANN_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-64}"
    export HCCL_INTRA_PCIE_ENABLE=1
    export HCCL_INTRA_ROCE_ENABLE=0
    local base="${DEVICE_BASE:-6}"
    LOG_DIR="${LOG_DIR:-/workspace/my-logs-dir/gm-collective-demo/$(date +%Y%m%d-%H%M%S-%N)}"
    mkdir -p "$LOG_DIR"
    export SCENARIO="${SCENARIO:-moe}" ROWS="${ROWS:-80}"
    echo "[run.sh] 运行: device=$base/$((base + 1)) scenario=$SCENARIO rows=$ROWS kernel_dir=$MF_SDMA_ORCH_DIR"
    backends="${BACKEND:-tiled-sync bulk-sync bulk-fused bulk-owned hccl}"
    if [[ "$backends" == both ]]; then
        backends="tiled-sync bulk-sync bulk-fused bulk-owned hccl"
    elif [[ "$backends" == all ]]; then
        backends="tiled-sync bulk-sync bulk-fused bulk-owned hccl"
    fi
    profile=()
    if [[ "${PROFILE:-0}" == 1 ]]; then
        profile=(msprof --output="$LOG_DIR/profile" --ascendcl=on --runtime-api=on \
            --task-time=l2 --aicpu=on --hccl=on --ai-core=on)
    fi
    for backend in $backends; do
        mkdir -p "$LOG_DIR/$backend"
        timeout --kill-after=10s "${TIMEOUT:-600}s" "${profile[@]}" "$EX_BIN" "$backend" "$base" \
            "$LOG_DIR/$backend" "${WARMUP:-10}" "${ROUNDS:-100}" \
            "${STORE_URL:-tcp://127.0.0.1:18881}" \
            > "$LOG_DIR/$backend/launcher.log" 2>&1
    done
    python3 "$SCRIPT_DIR/summarize.py" "$LOG_DIR"
}

# ---------- 根据运行模式选择编译或执行 ----------
if [ "$RUN_ONLY" -eq 0 ]; then
    ensure_main_build
    build_test
fi
if [ "$BUILD_ONLY" -eq 0 ]; then
    run_test
fi
