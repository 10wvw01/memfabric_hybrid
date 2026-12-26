#!/usr/bin/env bash
set -euo pipefail
GET_SUM_ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
GET_SUM_BUILD="${GET_SUM_BUILD:-$GET_SUM_ROOT/build}"
GET_SUM_BINARY="$GET_SUM_BUILD/get_sum"
: "${ASCEND_HOME_PATH:?Load the matching CANN environment first}"
if [[ -z "${GET_SUM_MPI_ROOT:-}" ]]; then
    if [[ -d /usr/local/openmpi/include ]]; then
        GET_SUM_MPI_ROOT=/usr/local/openmpi
    else
        GET_SUM_MPI_ROOT=/usr/lib/aarch64-linux-gnu/openmpi
    fi
fi
if [[ -x "$GET_SUM_MPI_ROOT/bin/mpirun" ]]; then
    GET_SUM_MPI_RUN="$GET_SUM_MPI_ROOT/bin/mpirun"
else
    GET_SUM_MPI_RUN=$(command -v mpirun)
fi
if [[ "${1:---build-only}" == --build-only ]]; then
    bisheng --npu-arch=dav-2002 -O2 -std=c++17 -x asc "$GET_SUM_ROOT/test/integration/aicpu_sdma/get_sum/main.asc" \
        -x none -o "$GET_SUM_BINARY" -DOMPI_SKIP_MPICXX \
        -I"$GET_SUM_MPI_ROOT/include" -I"$ASCEND_HOME_PATH/include" \
        -I"$GET_SUM_ROOT/src/smem/include/host" -I"$GET_SUM_ROOT/src/smem/include/device" \
        -Wl,--start-group "$GET_SUM_BUILD/src/smem/csrc/libmf_smem.a" \
        "$GET_SUM_BUILD/src/hybm/csrc/libmf_hybm_core.a" "$GET_SUM_BUILD/src/acc_links/csrc/libacc_tcp_net.a" \
        "$GET_SUM_BUILD/src/acc_offload/csrc/libmf_acc_offload.a" -Wl,--end-group \
        -L"$GET_SUM_MPI_ROOT/lib" -lmpi -L"$ASCEND_HOME_PATH/aarch64-linux/lib64" \
        -lascendcl -lruntime -ldl -pthread -lm
elif [[ "$1" == --run-only ]]; then
    : "${DEVICE_BASE:?Set the first device of an idle same-board pair}"
    if [[ ! "$DEVICE_BASE" =~ ^[0-9]+$ ]]; then
        echo "DEVICE_BASE must be a nonnegative device index" >&2
        exit 2
    fi
    : "${STORE_URL:?Set a unique TCP store address}"
    export MF_SDMA_ORCH_DIR="$GET_SUM_BUILD/src/hybm/ops/hybm_kernel"
    GET_SUM_LIBRARY_PATH="$GET_SUM_MPI_ROOT/lib:$ASCEND_HOME_PATH/aarch64-linux/lib64"
    export LD_LIBRARY_PATH="$GET_SUM_LIBRARY_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    exec "$GET_SUM_MPI_RUN" --allow-run-as-root -np 2 "$GET_SUM_BINARY"
else
    echo "Usage: $0 --build-only|--run-only" >&2
    exit 2
fi
