#!/usr/bin/env bash
set -eo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$dir/../.." && pwd)
source /usr/local/Ascend/cann-9.1.0/set_env.sh
unset ASCEND_RT_VISIBLE_DEVICES
export ASCEND_CUSTOM_OPP_PATH="$dir/build_out/_CPack_Packages/Linux/External/custom_opp_ubuntu_aarch64.run/packages/vendors/smem_mm_iar_310p3"
test -d "$ASCEND_CUSTOM_OPP_PATH/op_api/lib"
export MIXFABRIC_SDK_OUT="$root/memfabric_hybrid/output"
export MEMFABRIC_HYBRID_HOME_PATH="$MIXFABRIC_SDK_OUT"
export MEMFABRIC_HYBRID_EXTEND_LIB_PATH="$MIXFABRIC_SDK_OUT/hybm/lib64"
export MF_SDMA_ORCH_DEPLOY_HELPER="$root/memfabric_hybrid/tools/aicpu_kernel_deploy/orch_deploy_helper"
export MF_SDMA_ORCH_JSON="$MIXFABRIC_SDK_OUT/hybm/aicpu_kernel/libmf_sdma_orch_v28.json"
export LD_LIBRARY_PATH="$MIXFABRIC_SDK_OUT/smem/lib64:$MEMFABRIC_HYBRID_EXTEND_LIB_PATH:$MIXFABRIC_SDK_OUT/acc_links/lib64:$ASCEND_CUSTOM_OPP_PATH/op_api/lib:${LD_LIBRARY_PATH:-}"
out=${OUTDIR:-$root/out/t073_b_m2}
mkdir -p "$out"
: "${DEVICES:?Set DEVICES to an approved same-card die pair}"
failed=0
for m in ${MS:-1280 3840 4096}; do
    args=("${M2_SCRIPT:-$dir/../benchmark/functional/m2_xops_test.py}" --op iar --devices "$DEVICES"
          --m "$m" --store-url "tcp://127.0.0.1:${PORT:-18739}")
    RANK=0 timeout -k 5s 100s "${PYTHON:-python3}" "${args[@]}" >"$out/m${m}_rank0.log" 2>&1 &
    p0=$!
    RANK=1 timeout -k 5s 100s "${PYTHON:-python3}" "${args[@]}" >"$out/m${m}_rank1.log" 2>&1 &
    p1=$!
    rc0=0; wait "$p0" || rc0=$?
    rc1=0; wait "$p1" || rc1=$?
    echo "M=$m rank0=$rc0 rank1=$rc1"
    if (( rc0 || rc1 )); then failed=1; fi
done
exit "$failed"
