# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

# added very strict compile options here, but other modules maybe not need these
add_compile_options(-Wunused-variable -Wunused-value -Wcast-align)
add_compile_options(-fpermissive -Wno-error)
add_compile_options(-Wcast-qual -Winvalid-pch -Wwrite-strings -Wsign-compare -Wfloat-equal -Wextra -Wno-deprecated-declarations)

add_subdirectory(acc_links/csrc)
add_subdirectory(util/csrc/ptracer)
add_subdirectory(smem/csrc/config_store)
add_subdirectory(smem/csrc)
add_subdirectory(hybm/csrc)
add_subdirectory(acc_offload/csrc)

# Build the 310P AICPU orchestration kernel with the main project when the CANN cross-compiler is available.
# Artifacts are generated under build/src/hybm/ops/hybm_kernel and installed to hybm/aicpu_kernel.
if(NOT DEFINED ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
endif()
if(XPU_TYPE STREQUAL "NPU"
        AND EXISTS "${ASCEND_HOME_PATH}/toolkit/toolchain/hcc/bin/aarch64-target-linux-gnu-g++")
    add_subdirectory(hybm/ops)
elseif(XPU_TYPE STREQUAL "NPU")
    message(STATUS "[src] skip hybm/ops: hcc toolchain not found (export ASCEND_HOME_PATH to enable)")
endif()
