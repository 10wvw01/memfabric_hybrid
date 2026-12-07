#!/usr/bin/env bash
# run.sh — 10 示例一键编译与运行(g++ 编 .cpp + MPI 探测 + 可变 rank/mode)
#
# 用法:
#   bash run.sh [mode] [rank_size] [store_ip] [store_port]   # 编译并运行(默认 hbm 2)
#   bash run.sh --build-only                                 # 仅编译(产物 /tmp/ex10)
#   bash run.sh --run-only [mode] [rank_size] ...            # 仅运行
#
# 依赖(任一缺失脚本会报错并给出定位提示):
#   - CANN: 环境变量 ASCEND_HOME_PATH 指向安装根(未设时按常见路径兜底探测)
#   - MPI: 自动探测 /usr/local/openmpi(自装) 或发行版 openmpi 两套之一
#          (编译与启动强制同源, 混用会段错误)
#
# 拓扑要求: HBM 2-rank 同卡双 die; 4-rank 跨卡(2 张 Atlas 300I Duo)。
#          8-rank 因 P2P 槽位预算超限会被库内 TopologyPreflight 拒绝。

set -euo pipefail

# ---------- 全局路径常量 ----------
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"          # 脚本所在目录(即示例目录)
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"        # 仓库根(示例目录上溯四级)
EX_SRC="$SCRIPT_DIR/10_bm_matrix_multi_rank.cpp"           # 示例源文件
EX_BIN="/tmp/ex10"                                    # 示例可执行产物路径
BUILD_ONLY=0                                          # 仅编译模式标志
RUN_ONLY=0                                            # 仅运行模式标志
MODE="hbm"                                            # 测试模式 hbm/dram/lifecycle
RANK_SIZE="2"                                         # rank 数量
STORE_IP="127.0.0.1"                                  # 配置存储 IP
STORE_PORT="24000"                                    # 配置存储端口

# 主库四个静态库(主构建产物; 链接顺序由 --start-group/--end-group 包容环依赖)
MAIN_LIBS=(
    "$ROOT/build/src/smem/csrc/libmf_smem.a"
    "$ROOT/build/src/hybm/csrc/libmf_hybm_core.a"
    "$ROOT/build/src/acc_links/csrc/libacc_tcp_net.a"
    "$ROOT/build/src/acc_offload/csrc/libmf_acc_offload.a"
)

# ---------- 参数解析 ----------
for arg in "$@"; do
    case "$arg" in
        --build-only) BUILD_ONLY=1 ;;
        --run-only) RUN_ONLY=1 ;;
        hbm|dram|lifecycle) MODE="$arg" ;;
        *) ;;
    esac
done
# 位置参数: mode rank_size store_ip store_port (跳过已知 flag)
pos=()
for arg in "$@"; do
    case "$arg" in
        --build-only|--run-only|hbm|dram|lifecycle) ;;
        *) pos+=("$arg") ;;
    esac
done
if [ "${#pos[@]}" -ge 1 ]; then MODE="${pos[0]}"; fi
if [ "${#pos[@]}" -ge 2 ]; then RANK_SIZE="${pos[1]}"; fi
if [ "${#pos[@]}" -ge 3 ]; then STORE_IP="${pos[2]}"; fi
if [ "${#pos[@]}" -ge 4 ]; then STORE_PORT="${pos[3]}"; fi
if [ "$BUILD_ONLY" -eq 1 ] && [ "$RUN_ONLY" -eq 1 ]; then
    echo "FAIL: --build-only 与 --run-only 互斥"; exit 1
fi

# ---------- 环境自检: CANN(未设时常见路径兜底) ----------
if [ -z "${ASCEND_HOME_PATH:-}" ]; then
    for cand in /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/cann*; do
        if [ -d "$cand" ]; then
            ASCEND_HOME_PATH="$cand" # 命中常见安装路径, 自动注入
            break
        fi
    done
fi
if [ -z "${ASCEND_HOME_PATH:-}" ]; then
    echo "FAIL: 未设置 ASCEND_HOME_PATH(CANN 安装根, 例: /usr/local/Ascend/cann-9.1.0)"
    exit 1
fi
CANN_INC="$ASCEND_HOME_PATH/include"              # CANN 头文件目录
CANN_LIB="$ASCEND_HOME_PATH/aarch64-linux/lib64"  # CANN 库目录(ascendcl/runtime)

# ---------- MPI 探测(自装优先, 发行版兜底; 编译与启动同源) ----------
if [ -x /usr/local/openmpi/bin/mpirun ]; then
    MPI_INC="/usr/local/openmpi/include"     # 自装 OpenMPI 头目录
    MPI_LIB="/usr/local/openmpi/lib"         # 自装 OpenMPI 库目录
    MPI_RUN="/usr/local/openmpi/bin/mpirun"  # 自装启动器
elif [ -x /usr/bin/mpirun ] && [ -d /usr/lib/aarch64-linux-gnu/openmpi ]; then
    MPI_INC="/usr/lib/aarch64-linux-gnu/openmpi/include" # 发行版头目录
    MPI_LIB="/usr/lib/aarch64-linux-gnu/openmpi/lib"     # 发行版库目录
    MPI_RUN="/usr/bin/mpirun"                            # 发行版启动器
else
    echo "FAIL: 未找到可用的 MPI(期望 /usr/local/openmpi 或发行版 openmpi)"
    exit 1
fi

# ---------- 主构建检查: 任一静态库缺失则自动触发主构建 ----------
ensure_main_build()
{
    local lib    # 遍历变量
    for lib in "${MAIN_LIBS[@]}"; do
        if [ ! -f "$lib" ]; then
            echo "[run.sh] 主库静态库缺失($lib), 自动触发主构建(XPU_TYPE=NPU, BUILD_PYTHON=OFF)..."
            cmake -S "$ROOT" -B "$ROOT/build" -DXPU_TYPE=NPU -DBUILD_PYTHON=OFF
            cmake --build "$ROOT/build" -j
            return 0
        fi
    done
}

# ---------- 编译示例(g++ 链接主库静态库 + MPI + ACL) ----------
build_example()
{
    echo "[run.sh] 编译示例: $EX_SRC -> $EX_BIN"
    g++ -O2 -std=c++17 -w -o "$EX_BIN" "$EX_SRC" \
        -DOMPI_SKIP_MPICXX \
        -I"$MPI_INC" -I"$CANN_INC" \
        -I"$ROOT/src/smem/include/host" -I"$ROOT/src/hybm/include" \
        -Wl,--start-group "${MAIN_LIBS[@]}" -Wl,--end-group \
        -L"$MPI_LIB" -lmpi -L"$CANN_LIB" -lascendcl -lruntime \
        -ldl -pthread -lm
    echo "[run.sh] 编译完成: $EX_BIN"
}

# ---------- 运行(mpirun 拉起所有 rank; deviceId 默认等于 mpi rank) ----------
run_example()
{
    if [ ! -x "$EX_BIN" ]; then
        echo "FAIL: 示例未编译(先跑 bash run.sh 或 bash run.sh --build-only): $EX_BIN"
        exit 1
    fi
    local store_url="tcp://${STORE_IP}:${STORE_PORT}"
    export LD_LIBRARY_PATH="$CANN_LIB:$MPI_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    echo "[run.sh] 运行: mode=$MODE rankSize=$RANK_SIZE storeUrl=$store_url"
    if [ "$(id -u)" -eq 0 ]; then # root 用户需显式放行
        exec "$MPI_RUN" --allow-run-as-root -np "$RANK_SIZE" \
            -x LD_LIBRARY_PATH "$EX_BIN" "$store_url" "$MODE"
    fi
    exec "$MPI_RUN" -np "$RANK_SIZE" -x LD_LIBRARY_PATH "$EX_BIN" "$store_url" "$MODE"
}

# ---------- 主流程 ----------
if [ "$RUN_ONLY" -eq 0 ]; then # 非仅运行: 先确保主构建, 再编译示例
    ensure_main_build
    build_example
fi
if [ "$BUILD_ONLY" -eq 0 ]; then # 非仅编译: 运行
    run_example
fi
