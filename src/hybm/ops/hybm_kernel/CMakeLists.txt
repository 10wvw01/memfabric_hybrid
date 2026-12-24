set(CMAKE_SKIP_RPATH TRUE)

if(NOT DEFINED HYBM_KERNEL_PROJECT_ROOT)
  set(HYBM_KERNEL_PROJECT_ROOT "${PROJECT_SOURCE_DIR}")
endif()
set(HYBM_AICPU_PACKAGE_NAME cann-hybm-compat.tar.gz)
set(AICPU_COMPILER "${ASCEND_HOME_PATH}/toolkit/toolchain/hcc/bin/aarch64-target-linux-gnu-g++")
set(_ASCEND_INC_DIR "${ASCEND_HOME_PATH}/pkg_inc/base")

set(AICPU_SO_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/libcann_hybm_kernel.so")
set(AICPU_JSON_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/libcann_hybm_kernel.json")
set(AICPU_TAR_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${HYBM_AICPU_PACKAGE_NAME}")

set(AICPU_INCLUDE_DIRS
    ${PROJECT_HYBM_SRC_BASE}/include
    ${PROJECT_HYBM_SRC_BASE}/csrc/common
    ${PROJECT_HYBM_SRC_BASE}/csrc/under_api
    ${_ASCEND_INC_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}
)

message("==================hybm ai cpu ops compile====================================")

set(AICPU_INC_FLAGS)
foreach(INC_DIR ${AICPU_INCLUDE_DIRS})
  list(APPEND AICPU_INC_FLAGS "-I${INC_DIR}")
endforeach()

if(NOT DEFINED AICPU_KERNEL_SRC)
  set(AICPU_KERNEL_SRC
      "${CMAKE_CURRENT_SOURCE_DIR}/hybm_batch_transfer.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/hybm_rdma_aicpu.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/hybm_sdma_aicpu.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/hybm_sdma_device_copy.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/hybm_urma_device_copy.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/hybm_urma_entry_gather.cc"
  )
endif()

set(AICPU_LINK_FLAGS "-ldl")

add_custom_command(
    OUTPUT ${AICPU_JSON_OUTPUT}
    COMMAND ${CMAKE_COMMAND} -E copy
            ${CMAKE_CURRENT_SOURCE_DIR}/libcann_hybm_kernel.json
            ${AICPU_JSON_OUTPUT}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/libcann_hybm_kernel.json
)

set(AICPU_KERNEL_DEPS
    ${CMAKE_CURRENT_SOURCE_DIR}/hybm_device_copy_common.h
    ${CMAKE_CURRENT_SOURCE_DIR}/hybm_batch_transfer.h
    ${CMAKE_CURRENT_SOURCE_DIR}/hybm_sdma_device_copy.h
    ${CMAKE_CURRENT_SOURCE_DIR}/hybm_urma_device_copy.h
    ${CMAKE_CURRENT_SOURCE_DIR}/hybm_urma_entry_gather.h
    ${CMAKE_CURRENT_SOURCE_DIR}/hybm_rdma_aicpu.h
    ${CMAKE_CURRENT_SOURCE_DIR}/hybm_sdma_aicpu.h
    ${CMAKE_CURRENT_SOURCE_DIR}/hybm_kernel_log.h
    ${PROJECT_HYBM_SRC_BASE}/include/hybm_def.h
)

add_custom_command(
    OUTPUT ${AICPU_SO_OUTPUT}
    COMMAND ${AICPU_COMPILER}
        -shared -O2 -std=c++17 -fPIC
        ${AICPU_INC_FLAGS}
        ${AICPU_LINK_FLAGS}
        -o ${AICPU_SO_OUTPUT}
        ${AICPU_KERNEL_SRC}
    DEPENDS ${AICPU_KERNEL_SRC} ${AICPU_KERNEL_DEPS}
    COMMENT "Compiling AICPU kernel shared library with aarch64 cross-compiler"
)

set(AICPU_TAR_ROOT "aicpu_kernels_device")
set(AICPU_STAGING_DIR "${CMAKE_CURRENT_BINARY_DIR}/tar_staging")

add_custom_command(
    OUTPUT ${AICPU_TAR_OUTPUT}
    COMMAND ${CMAKE_COMMAND} -E rm -rf "${AICPU_STAGING_DIR}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${AICPU_STAGING_DIR}/${AICPU_TAR_ROOT}"
    COMMAND ${CMAKE_COMMAND} -E copy "${AICPU_SO_OUTPUT}" "${AICPU_STAGING_DIR}/${AICPU_TAR_ROOT}/"
    COMMAND tar czf "${AICPU_TAR_OUTPUT}" -C "${AICPU_STAGING_DIR}" "${AICPU_TAR_ROOT}"
    DEPENDS ${AICPU_SO_OUTPUT}
    COMMENT "Packaging AICPU kernel into tar.gz (TAR_ROOT_DIR=${AICPU_TAR_ROOT})"
)

message("==================hybm ai cpu ops compile done====================================")

add_custom_target(cann_hybm_kernel ALL DEPENDS ${AICPU_SO_OUTPUT} ${AICPU_JSON_OUTPUT} ${AICPU_TAR_OUTPUT})

option(MF_BUILD_310P_SDMA "Build the 310P SHM SDMA orchestration kernel" OFF)
if(MF_BUILD_310P_SDMA)
    if(NOT EXISTS "${AICPU_COMPILER}")
        message(FATAL_ERROR "310P SDMA requires ${AICPU_COMPILER}")
    endif()
    set(SDMA_ORCH_SO_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/libmf_sdma_orch.so")
    set(SDMA_ORCH_JSON_CUST_SRC "${CMAKE_CURRENT_SOURCE_DIR}/libmf_sdma_orch.json")
    set(SDMA_ORCH_JSON_CUST_OUT "${CMAKE_CURRENT_BINARY_DIR}/libmf_sdma_orch.json")
    set(SDMA_ORCH_JSON_LAUNCH_OUT "${CMAKE_CURRENT_BINARY_DIR}/libmf_sdma_orch_launch.json")
    set(SDMA_ORCH_JSON_LAUNCH_TEMPLATE "${CMAKE_CURRENT_BINARY_DIR}/libmf_sdma_orch_launch.json.in")

    if(DEFINED ENV{MF_SDMA_DBG_MAIL})
        set(MF_SDMA_DBG_MAIL "$ENV{MF_SDMA_DBG_MAIL}" CACHE BOOL "Enable SDMA request diagnostics" FORCE)
    else()
        option(MF_SDMA_DBG_MAIL "Enable SDMA request diagnostics" OFF)
    endif()
    set(SDMA_ORCH_DEBUG_FLAGS)
    if(MF_SDMA_DBG_MAIL)
        list(APPEND SDMA_ORCH_DEBUG_FLAGS -DMF_SDMA_DBG_MAIL)
    endif()
    set(SDMA_ORCH_DEBUG_CONFIG "${CMAKE_CURRENT_BINARY_DIR}/sdma_debug_flags.txt")
    file(GENERATE OUTPUT "${SDMA_ORCH_DEBUG_CONFIG}" CONTENT "MF_SDMA_DBG_MAIL=${MF_SDMA_DBG_MAIL}\n")

    add_custom_command(
        OUTPUT ${SDMA_ORCH_SO_OUTPUT}
        COMMAND ${AICPU_COMPILER}
            -shared -O2 -std=c++17 -fPIC
            ${AICPU_INC_FLAGS}
            -o ${SDMA_ORCH_SO_OUTPUT}
            ${SDMA_ORCH_DEBUG_FLAGS}
            ${CMAKE_CURRENT_SOURCE_DIR}/hybm_sdma_orch_kernel.cc
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/hybm_sdma_orch_kernel.cc
                ${CMAKE_CURRENT_SOURCE_DIR}/hybm_sdma_contract.h
                ${PROJECT_HYBM_SRC_BASE}/include/hybm_sdma_layout.h
                ${SDMA_ORCH_DEBUG_CONFIG}
        COMMENT "Compiling 310P sdma orchestrator kernel (libmf_sdma_orch.so)"
    )

    add_custom_command(
        OUTPUT ${SDMA_ORCH_JSON_CUST_OUT}
        COMMAND ${CMAKE_COMMAND} -E copy ${SDMA_ORCH_JSON_CUST_SRC} ${SDMA_ORCH_JSON_CUST_OUT}
        DEPENDS ${SDMA_ORCH_JSON_CUST_SRC}
        COMMENT "Copying sdma orchestrator CUST json"
    )

    file(WRITE "${SDMA_ORCH_JSON_LAUNCH_TEMPLATE}"
"{
    \"HybmSdmaOrchEpoch\": {
        \"opInfo\": {
            \"opKernelLib\": \"KFCKernel\",
            \"kernelSo\": \"libmf_sdma_orch.so\",
            \"functionName\": \"HybmSdmaOrchEpoch\"
        }
    }
}
")
    add_custom_command(
        OUTPUT ${SDMA_ORCH_JSON_LAUNCH_OUT}
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${SDMA_ORCH_JSON_LAUNCH_TEMPLATE} ${SDMA_ORCH_JSON_LAUNCH_OUT}
        DEPENDS ${SDMA_ORCH_SO_OUTPUT} ${SDMA_ORCH_JSON_LAUNCH_TEMPLATE}
        COMMENT "Generating sdma orchestrator launch json"
    )

    add_custom_target(mf_sdma_orch_kernel ALL
        DEPENDS ${SDMA_ORCH_SO_OUTPUT} ${SDMA_ORCH_JSON_CUST_OUT} ${SDMA_ORCH_JSON_LAUNCH_OUT})

    install(FILES ${SDMA_ORCH_SO_OUTPUT}
            DESTINATION ${TARGET_INSTALL_DIR}/hybm/aicpu_kernel
            PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)

    install(FILES ${SDMA_ORCH_JSON_CUST_OUT} ${SDMA_ORCH_JSON_LAUNCH_OUT}
            DESTINATION ${TARGET_INSTALL_DIR}/hybm/aicpu_kernel
            PERMISSIONS OWNER_READ OWNER_WRITE GROUP_READ WORLD_READ)
endif()

install(FILES ${AICPU_JSON_OUTPUT}
        DESTINATION ${TARGET_INSTALL_DIR}/hybm/aicpu_kernel
        PERMISSIONS OWNER_READ OWNER_WRITE GROUP_READ WORLD_READ)

install(FILES ${AICPU_TAR_OUTPUT}
        DESTINATION ${TARGET_INSTALL_DIR}/hybm/aicpu_kernel
        PERMISSIONS OWNER_READ OWNER_WRITE GROUP_READ WORLD_READ)

install(PROGRAMS ${HYBM_KERNEL_PROJECT_ROOT}/script/kernel/hybm/install.sh
        DESTINATION ${TARGET_INSTALL_DIR}/hybm/aicpu_kernel
        RENAME install.sh
        PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
