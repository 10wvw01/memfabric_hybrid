#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
: "${ASCEND_HOME_PATH:?Source the CANN environment first}"
export MEMFABRIC_SDK_INC="${MIXFABRIC_SDK_OUT:-$(realpath ../..)/output}/smem/include/device"
test -s "$MEMFABRIC_SDK_INC/smem_shm_aicore_base_sdma.h" || { echo "Missing SDK at $MEMFABRIC_SDK_INC" >&2; exit 1; }
cd operator
cmake --preset=default -S . -B build_out
cmake --build build_out --target binary package -j "${MF_BUILD_JOBS:-8}"
cd torch_extension
MAX_JOBS=${MAX_JOBS:-3} python3 setup.py build_ext --inplace
