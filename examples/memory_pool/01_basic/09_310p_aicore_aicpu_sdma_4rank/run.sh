#!/usr/bin/env bash
# run.sh — 09 示例一键编译与运行(封装 bisheng 长命令/环境自检/MPI 探测/4 rank 拉起)
#
# 用法:
#   bash run.sh                # 编译示例并 mpirun -np 4 运行(默认)
#   bash run.sh --build-only   # 仅编译(产物 /tmp/ex09, 不运行)
#   bash run.sh --run-only     # 仅运行(要求 /tmp/ex09 已编译)
#
# 依赖(任一缺失脚本会报错并给出定位提示):
#   - CANN >= 9.1: 环境变量 ASCEND_HOME_PATH 指向安装根(未设时按常见路径兜底探测)
#   - bisheng 编译器: 在 PATH 中(支持 --npu-arch=dav-2002, CANN 工具链自带)
#   - MPI: 自动探测 /usr/local/openmpi(自装) 或发行版 openmpi 两套之一
#          (编译与启动强制同源, 混用会段错误——见 README 必要条件)
#
# 拓扑要求: 2 张 Atlas 300I Duo(dev0/1 + dev2/3)或 4 卡各 1 die; 建池时库内
# 拓扑预检(P2P 槽位预算)超限会显式拒绝。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"        # 脚本所在目录(即示例目录)
EX_SRC="$SCRIPT_DIR/09_310p_aicore_aicpu_sdma_4rank.asc" # 示例源文件(host+AICore 单源)
EX_BIN="/tmp/ex09"                                 # 示例可执行产物路径
RANKS=4

source "$SCRIPT_DIR/../run_310p_sdma_common.sh"
