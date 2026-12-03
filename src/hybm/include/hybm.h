/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
*/
#ifndef MEM_FABRIC_HYBRID_HYBM_H
#define MEM_FABRIC_HYBRID_HYBM_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Initialize hybrid big memory library
 *
 * @param deviceId         [in] npu device id
 * @param flags            [in] optional flags
 * @return 0 if successful
 */
int32_t hybm_init(uint16_t deviceId, uint64_t flags);

/**
 * @brief UnInitialize hybrid big memory library
 */
void hybm_uninit(void);

/**
 * @brief Release all devices referenced by the calling thread through this library.
 *
 * aclrtSetDevice/aclrtResetDevice are thread-scoped. Library-owned threads must call this
 * before exiting so that a process which keeps running after a startup failure no longer
 * holds NPU devices. It only releases references added by this library on the current thread.
 */
void hybm_reset_owned_devices(void);

/**
 * @brief Allocate CPU-accessible Fabric Host memory on A3
 *
 * @param deviceId         [in] device ID, the caller must have an ACL context on this device
 * @param size             [in] usable memory size in bytes, must be greater than zero
 * @param flags            [in] reserved, must be zero
 * @param address          [out] allocated memory address, NULL on failure
 * @return 0 if successful, error code otherwise
 */
int32_t hybm_alloc_host_memory(uint16_t deviceId, uint64_t size, uint32_t flags, void **address);

/**
 * @brief Release Fabric Host memory allocated by hybm_alloc_host_memory
 *
 * Registered backing memory is retained until HYBM entity teardown completes.
 * Stop remote access and wait for pending requests before calling this API.
 *
 * @param address          [in] allocation base address or NULL, must not be used after release
 * @return 0 if successful, error code otherwise
 */
int32_t hybm_free_host_memory(void *address);

/**
 * @brief Set external log function, if not set, log message will be instdout
 *
 * @param logger           [in] logger function
 * @return 0 if successful
 */
void hybm_set_extern_logger(void (*logger)(int level, const char *msg));

/**
 * @brief Set alarm log function, user can set customized logger function
 *
 * @param alarm             [in] alarm logger function
 * @param resume            [in] resume logger function
 */
void hybm_set_extern_alarm(void (*alarm)(uint16_t code, const char *msg), void (*resume)(uint16_t code));

/**
 * @brief Set log print level
 *
 * @param level           [in] log level, 0:debug 1:info 2:warn 3:error
 * @return 0 if successful
 */
int32_t hybm_set_log_level(int level);

/**
 * @brief Get error message by error code
 *
 * @param errCode          [in] error number returned by other functions
 * @return error string if the error code exists, null if the error is invalid
 */
const char *hybm_get_error_string(int32_t errCode);

#ifdef __cplusplus
}
#endif

#endif // MEM_FABRIC_HYBRID_HYBM_H
