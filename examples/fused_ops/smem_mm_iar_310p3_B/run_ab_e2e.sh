#!/usr/bin/env bash
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$dir/../.." && pwd)
e2e="$dir/../benchmark/e2e_perf"
out=${OUTROOT:-$root/benchmark/results/t073_e2e}
port=${SERVE_PORT:-18900}
offset=${VLLM_ASCEND_DEVICE_OFFSET:-6}
base="http://127.0.0.1:$port"
pid=
stop() {
    [[ -n $pid ]] || return 0
    kill -TERM -- "-$pid" 2>/dev/null || true
    for ((i=0; i<20; ++i)); do
        kill -0 -- "-$pid" 2>/dev/null || break
        sleep 1
    done
    kill -KILL -- "-$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    pid=
}
trap stop EXIT
trap 'exit 130' INT TERM
mkdir -p "$out"
for df in ${DFLASH_MODES:-1 0}; do
    for round in ${ROUNDS:-1 2}; do
        order="A B"
        if (( round % 2 == 0 )); then order="B A"; fi
        for arm in $order; do
            if curl -s --max-time 2 "$base/health" >/dev/null; then
                echo "Port $port already serves HTTP; refusing to start" >&2
                exit 1
            fi
            cell="$out/df${df}/r${round}/$arm"
            mkdir -p "$cell/profile"
            src="$dir"
            if [[ $arm == A ]]; then src="$dir/../smem_mm_iar_310p3"; fi
            pkg=$(realpath "$src/build_out/_CPack_Packages/Linux/External/custom_opp_ubuntu_aarch64.run/packages/vendors/smem_mm_iar_310p3")
            printf '%s\n' "$pkg" > "$cell/vendor.txt"
            SMEM_OP=iar SMEM_OPP_OVERRIDE="$pkg" DFLASH="$df" VLLM_ASCEND_DEVICE_OFFSET="$offset" \
                SERVE_HOST=127.0.0.1 SERVE_PORT="$port" SMEM_PROFILE_DIR="$cell/profile" \
                setsid bash "$e2e/vllm_serve_smem.sh" >"$cell/serve.log" 2>&1 &
            pid=$!
            healthy=0
            for ((i=0; i<180; ++i)); do
                kill -0 "$pid" 2>/dev/null || break
                if curl -fs --max-time 2 "$base/health" >/dev/null; then healthy=1; break; fi
                sleep 5
            done
            if (( ! healthy )); then tail -25 "$cell/serve.log" >&2; exit 1; fi
            python3 "$e2e/ttft_bench.py" --base "$base" --input-len 4096 --requests "${REQUESTS:-10}" \
                --seed-base 100 --out "$cell/ttft.json"
            for marker in 'session up' 'installed on 40' 'verified bit-exact'; do
                [[ $(grep -cF "$marker" "$cell/serve.log" || true) -ge 2 ]] || {
                    echo "Missing fusion marker: $marker ($cell)" >&2; exit 1;
                }
            done
            if [[ ${E2E_PROFILE:-1} == 1 ]] && (( round == 1 )); then
                python3 "$e2e/profile_e2e.py" --base "$base" --input-len 4096 --out "$cell/profile.json"
            fi
            grep -E 'session up|installed on 40|verified bit-exact|FALLBACK to native' "$cell/serve.log" > "$cell/takeover.log"
            stop
        done
    done
done
