#!/usr/bin/env bash
# rdma_health.sh — host_rdma 环境自检（驱动层 + MF 层）
# 用法: bash rdma_health.sh
# 退出码: 0 = 驱动层全 PASS 且 MF 层无 FAIL; 1 = 存在 FAIL

set -uo pipefail

KVER=$(uname -r)
PASS=0
FAIL=0
SKIP=0

has() {
    command -v "$1" >/dev/null 2>&1
}

# grep -q 命中即退出会让上游收到 SIGPIPE（141），在 pipefail 下会被误判成检查失败，
# 因此每条检查都在关掉 pipefail 的子 shell 里执行。
run_check() {
    ( set +o pipefail; eval "$1" ) >/dev/null 2>&1
}

chk() {
    if run_check "$2"; then
        echo "  ✅ $1"
        PASS=$((PASS + 1))
    else
        echo "  ❌ $1"
        FAIL=$((FAIL + 1))
    fi
}

chk_soft() {
    if run_check "$2"; then
        echo "  ✅ $1"
        PASS=$((PASS + 1))
    else
        echo "  ⚠️  $1（未安装或未部署，非驱动层问题）"
        SKIP=$((SKIP + 1))
    fi
}

# 依赖外部工具时先确认工具存在：缺失记为 SKIP，避免把「没装工具」误报成环境故障。
chk_tool() {
    if ! has "$2"; then
        echo "  ⏭  $1（缺少 $2，跳过）"
        SKIP=$((SKIP + 1))
        return
    fi
    chk "$1" "$3"
}

echo "=== 系统 ==="
echo "  kernel: $KVER"
echo "  os: $(grep PRETTY_NAME /etc/os-release | cut -d'"' -f2)"

echo "=== 内核 ↔ OFED 版本匹配（最关键） ==="
case "$KVER" in
    *oe2403*) EXPECT=openeuler2403 ;;
    *oe2203*) EXPECT=openeuler2203 ;;
    *) EXPECT=unknown ;;
esac
echo "  应选 DOCA 包后缀: $EXPECT"
if [ "$EXPECT" = "unknown" ]; then
    echo "  ⚠️  未知内核串，按 https://developer.nvidia.com/doca-downloads 人工确认"
    SKIP=$((SKIP + 1))
fi

# 注意: ofa_kernel/default 只反映「编译 peermem 时取 symvers」的来源，
# 可能仍指向旧内核，不代表运行时失效。判断 OFED 是否生效看模块实际加载路径。
chk_tool "ib_core 从当前内核 extra/ 加载" modinfo \
    "modinfo ib_core | grep -q '/lib/modules/$KVER/extra/mlnx-ofa_kernel/'"
chk_tool "mlx5_ib 从当前内核 extra/ 加载" modinfo \
    "modinfo mlx5_ib | grep -q '/lib/modules/$KVER/extra/mlnx-ofa_kernel/'"
chk "当前内核 extra/ 有 OFED 模块" \
    "ls /lib/modules/$KVER/extra/mlnx-ofa_kernel/drivers/infiniband/core/ib_core.ko*"
chk "peer_memory 符号来自 ib_core" \
    "grep ib_register_peer_memory_client /proc/kallsyms | grep -q '\[ib_core\]'"

echo "=== RDMA 设备 ==="
chk "mlx5_0 存在"      "ls /sys/class/infiniband/mlx5_0"
chk_tool "链路 ACTIVE" ibv_devinfo \
    "grep -q 'state = 4: ACTIVE\|PORT_ACTIVE' <(ibv_devinfo -d mlx5_0)"
chk_tool "ibv_devices 非空" ibv_devices "ibv_devices | grep -q mlx5"
chk "peer_memory 符号 >=10" "[ \$(grep -c peer_memory /proc/kallsyms) -ge 10 ]"

echo "=== npu_peermem ==="
chk "模块已加载"       "grep -q npu_peermem /proc/modules"
chk "ib_uverbs 引用它" "lsmod | grep ib_uverbs | grep -q npu_peermem"
chk_tool "ko 文件 >50KB" stat \
    "[ \$(stat -c%s /lib/modules/$KVER/updates/npu_peermem.ko.xz 2>/dev/null || echo 0) -gt 50000 ]"

echo "=== 设备节点 ==="
chk "uverbs0" "ls /dev/infiniband/uverbs0"
chk "umad0"   "ls /dev/infiniband/umad0"

echo "=== MF 层（可选） ==="
chk_soft "libhcom.so 可见"        "ldconfig -p | grep -q libhcom"
chk_soft "libmf_smem.so 可见"     "ldconfig -p | grep -q libmf_smem"
chk_soft "python 可 import"       "python3 -c 'import memfabric_hybrid'"

echo
echo "结果: PASS=$PASS FAIL=$FAIL SKIP=$SKIP"
if [ "$FAIL" -eq 0 ]; then
    echo "驱动层就绪；MF 层仍需按 references/mf-config.md §3 跑一次跨机 RESULT: PASS。"
    exit 0
fi
echo "存在 FAIL，按 SKILL.md 阶段 1-4 逐项处置；驱动层未过时不要继续调 nic。"
exit 1
