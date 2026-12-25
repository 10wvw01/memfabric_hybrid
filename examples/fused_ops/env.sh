# Source after activating CANN and the Python environment.
_fused_root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export MIXFABRIC_SDK_OUT="${MIXFABRIC_SDK_OUT:-$(realpath "$_fused_root/../..")/output}"
export MEMFABRIC_HYBRID_HOME_PATH="$MIXFABRIC_SDK_OUT"
export MEMFABRIC_HYBRID_EXTEND_LIB_PATH="$MIXFABRIC_SDK_OUT/hybm/lib64"
export MF_SDMA_ORCH_DIR="$MIXFABRIC_SDK_OUT/hybm/aicpu_kernel"
export MF_SDMA_ORCH_ON_DEMAND=1 MF_SDMA_ORCH_DUAL_SQ=1
export LD_LIBRARY_PATH="$MIXFABRIC_SDK_OUT/smem/lib64:$MEMFABRIC_HYBRID_EXTEND_LIB_PATH:$MIXFABRIC_SDK_OUT/acc_links/lib64:${LD_LIBRARY_PATH:-}"
_fused_vendor="$_fused_root/operator/build_out/_CPack_Packages/Linux/External/custom_opp_ubuntu_aarch64.run/packages/vendors/smem_mm_iar_310p3"
if [[ ! -s "$_fused_vendor/op_api/lib/libcust_opapi.so" || ! -s "$MF_SDMA_ORCH_DIR/libmf_sdma_orch.so" ]] ||
    ! nm -D "$MEMFABRIC_HYBRID_EXTEND_LIB_PATH/libmf_hybm_core.so" | grep -F ' T hybm_sdma_submit_window' >/dev/null; then
    echo "Build the MemFabric SDK and fused operators first" >&2
    return 1
fi
export ASCEND_CUSTOM_OPP_PATH="$_fused_vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export PYTHONPATH="$_fused_root:$_fused_root/operator/xops:$_fused_root/benchmark${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TASK_QUEUE_ENABLE=1 OMP_NUM_THREADS=1
export HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_HOST_SOCKET_PORT_RANGE=auto
export HCCL_BUFFSIZE=64 HCCL_INTRA_PCIE_ENABLE=1 HCCL_INTRA_ROCE_ENABLE=0
unset _fused_root _fused_vendor
