#!/usr/bin/env bash
# 编译并运行310P AICPU部署失败后重新启动测试。
#
# 用法：
#   DEVICE_BASE=4 bash run_retry.sh              # 使用设备4/5运行
#   STORE_URL=tcp://127.0.0.1:18821 bash run_retry.sh
#   LOG_DIR=/path/to/logs bash run_retry.sh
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
            echo "[run_retry.sh] 静态库不存在: $lib；开始构建(XPU_TYPE=NPU, BUILD_PYTHON=OFF)"
            cmake -S "$ROOT" -B "$ROOT/build" -DXPU_TYPE=NPU -DBUILD_PYTHON=OFF
            cmake --build "$ROOT/build" -j
            return 0
        fi
    done
}
ensure_main_build

LOG_DIR="${LOG_DIR:-/workspace/my-logs-dir/aicpu-retry/$(date +%Y%m%d-%H%M%S-%N)}"
mkdir -p "$LOG_DIR"
LOG_DIR="$(realpath "$LOG_DIR")"
KERNEL_DIR="$ROOT/build/src/hybm/ops/hybm_kernel"
export LD_LIBRARY_PATH="$CANN_LIB:${LD_LIBRARY_PATH:-}"
unset ASCEND_RT_VISIBLE_DEVICES
read -r -a mpi_compile <<< "$("${MPI_CXX:-mpicxx}" --showme:compile)"
read -r -a mpi_link <<< "$("${MPI_CXX:-mpicxx}" --showme:link)"
cd "$LOG_DIR"
# ---------- 编译测试程序(retry.asc 用 bisheng + 静态库; retry_inject.c 用 cc) ----------
bisheng --npu-arch=dav-2002 -O2 -std=c++17 -DOMPI_SKIP_MPICXX -x asc \
 "$ROOT/test/integration/aicpu_deploy/retry.asc" -x none -o "$LOG_DIR/retry" \
 "${mpi_compile[@]}" "${mpi_link[@]}" -I"$CANN_INC" \
 -I"$ROOT/src/smem/include/host" -I"$ROOT/src/smem/include/device" \
 -Wl,--start-group "${MAIN_LIBS[@]}" -Wl,--end-group \
 -L"$CANN_LIB" -lascendcl -lruntime -ldl -pthread -lm
cc -shared -fPIC "$ROOT/test/integration/aicpu_deploy/retry_inject.c" -o "$LOG_DIR/channel-fail.so" -ldl
mpi_run=("${MPI_RUN:-mpirun}")
if [[ "$(id -u)" == 0 ]]; then mpi_run+=(--allow-run-as-root); fi
export RETRY_BINARY="$LOG_DIR/retry" RETRY_KERNEL_DIR="$KERNEL_DIR"
export RETRY_BASE="${DEVICE_BASE:-4}" RETRY_STORE="${STORE_URL:-tcp://127.0.0.1:18821}"
export RETRY_INJECTOR="$LOG_DIR/channel-fail.so"
for mode in missing-so invalid-json channel verify; do
    export TEST_CASE_DIR="$LOG_DIR/$mode" TEST_CASE_MODE="$mode"
    mkdir -p "$TEST_CASE_DIR"/{rank0,rank1}
    for rank in 0 1; do
        for asset in libmf_sdma_orch.so libmf_sdma_orch.json libmf_sdma_orch_launch.json; do
            cp "$KERNEL_DIR/$asset" "$TEST_CASE_DIR/rank$rank/"
        done
    done
    if [[ "$mode" == missing-so ]]; then rm "$TEST_CASE_DIR/rank0/libmf_sdma_orch.so"; fi
    if [[ "$mode" == invalid-json ]]; then
        echo '{"kernelSo":"../invalid.so"}' > "$TEST_CASE_DIR/rank0/libmf_sdma_orch_launch.json"
    fi
    export EXPECT_FAILURE=1
    launch_task()
    {
        timeout --kill-after=10s 180s "${mpi_run[@]}" -np 2 bash -c '
            export MF_SDMA_ORCH_DIR="$TEST_CASE_DIR/rank$OMPI_COMM_WORLD_RANK"
            if [[ ( "$TEST_CASE_MODE" == channel || "$TEST_CASE_MODE" == verify ) && "$EXPECT_FAILURE" == 1 ]]; then
                export LD_PRELOAD="$RETRY_INJECTOR${LD_PRELOAD:+:$LD_PRELOAD}"
                if [[ "$OMPI_COMM_WORLD_RANK" == 0 ]]; then
                    if [[ "$TEST_CASE_MODE" == channel ]]; then export TEST_DEPLOY_CHANNEL_FAIL=1;
                    else export TEST_DEPLOY_VERIFY_FAIL=1; fi
                fi
            fi
            exec "$RETRY_BINARY" "$RETRY_KERNEL_DIR" "$RETRY_STORE" "$RETRY_BASE" "$EXPECT_FAILURE"
        '
    }
    ret=0
    launch_task > "$LOG_DIR/$mode-failure.log" 2>&1 || ret=$?
    if [[ "$ret" != 2 ]]; then
        echo "ERROR expected creation failure, actual task exit=$ret"; exit 1
    fi
    for rank in 0 1; do
        grep -q "EXPECTED_FAILURE rank=$rank failed=1 allfailed=2" "$LOG_DIR/$mode-failure.log"
        for asset in libmf_sdma_orch.so libmf_sdma_orch.json libmf_sdma_orch_launch.json; do
            cp "$KERNEL_DIR/$asset" "$TEST_CASE_DIR/rank$rank/"
        done
    done
    if [[ "$mode" == verify ]]; then
        grep -q 'deployment load or verification failed' "$LOG_DIR/$mode-failure.log"
        grep -q 'automatic deploy file removed' "$LOG_DIR/$mode-failure.log"
        [[ $(grep -c 'INJECT KFC launch failure' "$LOG_DIR/$mode-failure.log") == 1 ]]
    fi
    export EXPECT_FAILURE=0
    launch_task > "$LOG_DIR/$mode-restart.log" 2>&1
    for rank in 0 1; do
        grep -q "PASS rank=$rank restart_success=1" "$LOG_DIR/$mode-restart.log"
    done
    echo "PASS $mode"
done
echo "Logs: $LOG_DIR"
