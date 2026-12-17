#!/usr/bin/env bash
set -eo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$dir/../.." && pwd)
source /usr/local/Ascend/cann-9.1.0/set_env.sh
unset ASCEND_RT_VISIBLE_DEVICES
export MIXFABRIC_SDK_OUT="$root/memfabric_hybrid/output"
export MEMFABRIC_HYBRID_HOME_PATH="$MIXFABRIC_SDK_OUT"
export MEMFABRIC_HYBRID_EXTEND_LIB_PATH="$MIXFABRIC_SDK_OUT/hybm/lib64"
export MF_SDMA_ORCH_DEPLOY_HELPER="$root/memfabric_hybrid/tools/aicpu_kernel_deploy/orch_deploy_helper"
export MF_SDMA_ORCH_JSON="$MIXFABRIC_SDK_OUT/hybm/aicpu_kernel/libmf_sdma_orch_v28.json"
base_lib="$MIXFABRIC_SDK_OUT/smem/lib64:$MEMFABRIC_HYBRID_EXTEND_LIB_PATH:$MIXFABRIC_SDK_OUT/acc_links/lib64:${LD_LIBRARY_PATH:-}"
: "${DEVICES:?Set DEVICES to the approved die pair}"
out=${OUTROOT:-$root/benchmark/results/t073_ab}
port=${BASE_PORT:-18800}
for round in ${ROUNDS:-1 2}; do
    order="A B"
    if (( round % 2 == 0 )); then order="B A"; fi
    for m in ${MS:-1280 3840 4096}; do
        for arm in $order; do
            src="$dir"
            if [[ $arm == A ]]; then src="$dir/../smem_mm_iar_310p3"; fi
            export ASCEND_CUSTOM_OPP_PATH="$src/build_out/_CPack_Packages/Linux/External/custom_opp_ubuntu_aarch64.run/packages/vendors/smem_mm_iar_310p3"
            test -d "$ASCEND_CUSTOM_OPP_PATH/op_api/lib"
            export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$base_lib"
            cell="$out/r${round}/${arm}_m${m}"
            mkdir -p "$cell"
            printf '%s\n' "$(realpath "$ASCEND_CUSTOM_OPP_PATH")" > "$cell/vendor.txt"
            args=("$dir/../benchmark/op_perf/op_bench.py" --device-only --path iar --devices "$DEVICES" --m "$m"
                  --iters "${ITERS:-30}" --reps "${REPS:-3}" --outdir "$cell"
                  --dist-port "$port" --store-url "tcp://127.0.0.1:$((port+100))")
            RANK=0 timeout -k 5s 150s "${PYTHON:-python3}" "${args[@]}" >"$cell/rank0.log" 2>&1 &
            p0=$!
            RANK=1 timeout -k 5s 150s "${PYTHON:-python3}" "${args[@]}" >"$cell/rank1.log" 2>&1 &
            p1=$!
            rc0=0; wait "$p0" || rc0=$?
            rc1=0; wait "$p1" || rc1=$?
            echo "round=$round M=$m arm=$arm rank0=$rc0 rank1=$rc1"
            if (( rc0 || rc1 )); then exit 1; fi
            port=$((port+2))
        done
    done
done
