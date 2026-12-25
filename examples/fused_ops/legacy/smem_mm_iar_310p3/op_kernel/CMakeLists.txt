# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

if ("${CMAKE_BUILD_TYPE}x" STREQUAL "Debugx")
    # Debug 构建关闭优化并带调试信息。
    npu_op_kernel_options(ascendc_kernels ALL OPTIONS -g -O0)
endif()

# memfabric_hybrid 设备侧 SDK 头文件（smem_shm_aicore_base_sdma.h 等）的
# include 路径。默认指向本工作区已安装位置；如 SDK 安装在别处，构建前
# 设置环境变量 MEMFABRIC_SDK_INC 指向 <memfabric output>/include/smem/device
# 的同级目录即可覆盖。
if(DEFINED ENV{MEMFABRIC_SDK_INC})
    set(SMEM_SDK_INC $ENV{MEMFABRIC_SDK_INC})
else()
    set(SMEM_SDK_INC "${CMAKE_CURRENT_LIST_DIR}/../../../memfabric_hybrid/output/include/smem/device")
endif()

# 把 include 路径传给内核编译。
npu_op_kernel_options(ascendc_kernels ALL OPTIONS
    -I${SMEM_SDK_INC})

# 内核源码在当前目录（op_kernel/），tiling 结构来自 op_host 的库。
npu_op_kernel_sources(ascendc_kernels
    KERNEL_DIR ./
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}/
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
