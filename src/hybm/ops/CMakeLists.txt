cmake_minimum_required(VERSION 3.12.0)

get_filename_component(_OPS_DIR "${CMAKE_CURRENT_SOURCE_DIR}" REALPATH)
get_filename_component(_REPO_ROOT "${_OPS_DIR}/../../.." REALPATH)

if(NOT DEFINED ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
endif()
if("${ASCEND_HOME_PATH}" STREQUAL "")
    message(FATAL_ERROR "[hybm_ops] ASCEND_HOME_PATH not set (pass -DASCEND_HOME_PATH=<cann-dir> or export it)")
endif()

if(NOT DEFINED HYBM_KERNEL_PROJECT_ROOT)
    set(HYBM_KERNEL_PROJECT_ROOT "${_REPO_ROOT}")
endif()
if(NOT DEFINED PROJECT_HYBM_SRC_BASE)
    set(PROJECT_HYBM_SRC_BASE "${_REPO_ROOT}/src/hybm")
endif()
if(NOT DEFINED PROJECT_UTIL_SRC_BASE)
    set(PROJECT_UTIL_SRC_BASE "${_REPO_ROOT}/src/util/csrc")
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(HYBM_OPS_STANDALONE ON)
    project(hybm_ops LANGUAGES C CXX)

    set(HYBM_KERNEL_PROJECT_ROOT "${_REPO_ROOT}" CACHE PATH "Repo root for hybm kernel build")
    set(PROJECT_HYBM_SRC_BASE "${_REPO_ROOT}/src/hybm" CACHE PATH "hybm src base")
    set(PROJECT_UTIL_SRC_BASE "${_REPO_ROOT}/src/util/csrc" CACHE PATH "util src base")
    if(NOT TARGET_INSTALL_DIR)
        set(TARGET_INSTALL_DIR "${_REPO_ROOT}/output" CACHE PATH "Install destination")
    endif()
    set(CMAKE_INSTALL_PREFIX "${TARGET_INSTALL_DIR}")

    set(AICPU_KERNEL_SRC
        "${CMAKE_CURRENT_SOURCE_DIR}/hybm_kernel/hybm_batch_transfer.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/hybm_kernel/hybm_rdma_aicpu.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/hybm_kernel/hybm_sdma_aicpu.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/hybm_kernel/hybm_sdma_device_copy.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/hybm_kernel/hybm_urma_device_copy.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/hybm_kernel/hybm_urma_entry_gather.cc"
        CACHE STRING "Source files for AICPU kernel cross-compilation")

    message(STATUS "[hybm_ops] Standalone build")
    message(STATUS "[hybm_ops] HYBM_KERNEL_PROJECT_ROOT = ${HYBM_KERNEL_PROJECT_ROOT}")
    message(STATUS "[hybm_ops] TARGET_INSTALL_DIR       = ${TARGET_INSTALL_DIR}")
else()
    set(HYBM_OPS_STANDALONE OFF)
endif()

if(EXISTS "${HYBM_KERNEL_PROJECT_ROOT}/cmake/kernel/config_slog.cmake")
    include("${HYBM_KERNEL_PROJECT_ROOT}/cmake/kernel/config_slog.cmake")
endif()

add_subdirectory(hybm_kernel)
