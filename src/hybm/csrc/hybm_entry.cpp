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

#include <exception>
#include <fstream>
#include <mutex>
#include <string>
#include "hybm.h"
#include "hybm_ptracer.h"
#include "hybm_common_include.h"
#include "mf_env_define.h"
#include "hybm_gva.h"
#include "hybm_mem_segment.h"
#include "hybm_version.h"
#include "hybm_stream_manager.h"
#include "hybm_va_manager.h"
#include "dl_api.h"
#include "vendor/vendor_api.h"
#include "vendor/ascend/dl_hal_api.h"
#include "device_urma_transport_manager.h"
#include "device_rdma_transport_manager.h"

using namespace ock::mf;

namespace {

uint64_t g_baseAddr = 0ULL;
int64_t initialized = 0;
int32_t initedDeviceId = -1;
void *g_allocHandle = nullptr;

std::mutex initMutex;
} // namespace

int32_t HybmGetInitDeviceId()
{
    return initedDeviceId; // userDeviceId
}

bool HybmHasInited()
{
    return initialized > 0;
}

static inline Result hybm_load_library()
{
#if defined(ASCEND_NPU)
    BM_VALIDATE_RETURN(!env::ASCEND_HOME_PATH.empty(), "Environment ASCEND_HOME_PATH is not set.", BM_ERROR);
#elif defined(NVIDIA_GPU)
    BM_VALIDATE_RETURN(!env::CUDA_HOME.empty(), "Environment CUDA_HOME is not set.", BM_ERROR);
#endif

    auto ret = DlApi::LoadLibrary(HybmGetGvaVersion());
    BM_LOG_ERROR_RETURN_IT_IF_NOT_OK(ret, "load library failed: " << ret);
    return BM_OK;
}

HYBM_API int32_t hybm_init(uint16_t deviceId, uint64_t flags)
{
    std::unique_lock<std::mutex> lockGuard{initMutex};
    if (initialized > 0) {
        if (initedDeviceId != deviceId) {
            BM_LOG_ERROR("this deviceId(" << deviceId << ") is not equal to the deviceId(" << initedDeviceId
                                          << ") of other module!");
            return BM_ERROR;
        }
        BM_LOG_ERROR_RETURN_IT_IF_NOT_OK(hybm_load_library(), "load library failed");
        if (g_baseAddr == 0) {
            auto ret = hybm_init_hbm_gva(deviceId, flags, g_baseAddr, VendorApi::Api()->GetSocName(), &g_allocHandle);
            BM_LOG_ERROR_RETURN_IT_IF_NOT_OK(ret, "init shm meta failed");
        }

        initialized++;
        return 0;
    }

    HybmVaManager::InitDirectionLut();
    BM_LOG_ERROR_RETURN_IT_IF_NOT_OK(HalGvaPrecheck(), "the current version of ascend driver does not support mf!");
    BM_LOG_ERROR_RETURN_IT_IF_NOT_OK(hybm_load_library(), "load library failed");
    ptracer_config_t config{.tracerType = 1, .dumpFilePath = "/var/log/memfabric_hybrid"};
    auto ret = ptracer_init(&config);
    if (ret != BM_OK) {
        BM_LOG_WARN("init ptracer module not successful, result: " << ret << ", msg: " << ptracer_get_last_err_msg());
    }

    ret = hybm_init_hbm_gva(deviceId, flags, g_baseAddr, VendorApi::Api()->GetSocName(), &g_allocHandle);
    if (ret != BM_OK) {
        // 首次初始化失败：initialized 仍为 0，hybm_uninit 不会执行，必须在此归还本次绑定的设备
        VendorApi::Api()->ResetOwnedDevices();
        ptracer_uninit();
        DlApi::CleanupLibrary();
        BM_LOG_ERROR("hybm_init_hbm_gva failed, deviceId: " << deviceId << " flags: 0x" << std::hex << flags
                                                            << " ret: " << ret);
        return BM_ERROR;
    }

    initedDeviceId = deviceId;
    initialized = 1L;
    BM_LOG_TRACE("hybm init successfully, " << LIB_VERSION << ", deviceId: " << deviceId);
    return 0;
}

HYBM_API void hybm_uninit()
{
    std::unique_lock<std::mutex> lockGuard{initMutex};
    if (initialized <= 0L) {
        BM_LOG_WARN("hybm not initialized.");
        return;
    }

    if (--initialized > 0L) {
        return;
    }

    ptracer_uninit();
    if (g_baseAddr != 0) {
        auto ret = DlHalApi::HalMemUnmap(reinterpret_cast<void *>(g_baseAddr));
        BM_LOG_TRACE("unmap meta info res: " << ret);
        if (g_allocHandle != nullptr) {
            ret = DlHalApi::HalMemRelease((drv_mem_handle_t *)g_allocHandle);
            g_allocHandle = nullptr;
            BM_LOG_TRACE("release meta memory handle res: " << ret);
        }
        ret = DlHalApi::HalMemAddressFree(reinterpret_cast<void *>(g_baseAddr));
        BM_LOG_TRACE("free meta memory res: " << ret);
    }

    transport::device::RdmaTransportManager::ReleaseThreadLocalNotify();
    transport::device::DeviceUrmaTransportManager::ReleaseThreadLocalBuffers();
    HybmStreamManager::ExplicitDestroyAllThreadHybmStream();
    // stream 销毁之后再归还本线程的设备引用，最后才清理 ACL 函数指针
    VendorApi::Api()->ResetOwnedDevices();
    auto outstanding = VendorApi::Api()->OutstandingDeviceRefs();
    if (outstanding != 0) {
        BM_LOG_ERROR("hybm uninit finished with outstanding device refs: " << outstanding
                                                                           << ", tid: " << Func::GetCurTid());
    }
    DlApi::CleanupLibrary();
    initialized = 0;
}

HYBM_API void hybm_reset_owned_devices(void)
{
    VendorApi::Api()->ResetOwnedDevices();
}

HYBM_API int32_t hybm_alloc_host_memory(uint16_t deviceId, uint64_t size, uint32_t flags, void **address)
{
    if (address != nullptr) {
        *address = nullptr;
    }
    BM_VALIDATE_RETURN(flags == 0, "Invalid Fabric Host allocation flags: " << flags, BM_INVALID_PARAM);
    try {
        return MemSegment::AllocateHostMemory(deviceId, size, address);
    } catch (const std::exception &error) {
        BM_LOG_ERROR("Fabric Host allocation failed, deviceId: " << deviceId << " size_bytes: " << size
                                                                 << " reason: " << error.what());
        return BM_MALLOC_FAILED;
    }
}

HYBM_API int32_t hybm_free_host_memory(void *address)
{
    try {
        return MemSegment::FreeHostMemory(address);
    } catch (const std::exception &error) {
        BM_LOG_ERROR("Fabric Host release failed, address: " << address << " reason: " << error.what());
        return BM_ERROR;
    }
}

HYBM_API void hybm_set_extern_logger(void (*logger)(int level, const char *msg))
{
    if (logger == nullptr) {
        return;
    }

    if (ock::mf::OutLogger::Instance().GetExternalLogFunction() != nullptr) {
        BM_LOG_WARN("External log function has already been set, which will be override with new log function");
    }
    ock::mf::OutLogger::Instance().SetExternalLogFunction(logger, true);
}

HYBM_API void hybm_set_extern_alarm(void (*alarm)(uint16_t code, const char *msg), void (*resume)(uint16_t code))
{
    if (alarm == nullptr) {
        return;
    }

    if (ock::mf::OutLogger::Instance().GetAlarmLogFunction() != nullptr) {
        BM_LOG_WARN("Alarm log function has already been set, which will be override with new log function");
    }
    ock::mf::OutLogger::Instance().SetAlarmLogFunction(alarm, resume, true);
}

HYBM_API int32_t hybm_set_log_level(int level)
{
    BM_VALIDATE_RETURN(ock::mf::OutLogger::ValidateLevel(level),
                       "set log level failed, invalid param, level should be 0~5", -1);
    ock::mf::OutLogger::Instance().SetLogLevel(static_cast<ock::mf::LogLevel>(level));
    return 0;
}

HYBM_API const char *hybm_get_error_string(int32_t errCode)
{
    static thread_local std::string info = std::string("error(").append(std::to_string(errCode)).append(")");
    return info.c_str();
}

HYBM_API int32_t hybm_gva_to_va(uint64_t gva, hybm_mem_type vaMemType, uint64_t *va)
{
    if (va == nullptr) {
        BM_LOG_ERROR("input va is null.");
        return BM_ERROR;
    }

    if (!HybmHasInited()) {
        BM_LOG_ERROR("hybm not initialized.");
        return BM_ERROR;
    }

    // Validate memory type
    if (vaMemType >= HYBM_MEM_TYPE_BUTT) {
        BM_LOG_ERROR("invalid memory type: " << vaMemType);
        return BM_ERROR;
    }
    // Determine output VA type based on memory type
    uint32_t outputType = vaMemType == HYBM_MEM_TYPE_DEVICE ? HVM_DVA : HVM_HVA;
    uint64_t convertedVa = HybmVaManager::GetInstance().TransformVa(gva, HVM_GVA, outputType);
    if (convertedVa == HVM_INVALID_VA) {
        BM_LOG_ERROR("GVA registration not found: gva=" << VaToStr(gva) << " outputType=" << outputType);
        return BM_GVA_NOT_FOUND;
    }
    if (convertedVa == 0) {
        BM_LOG_ERROR("GVA to VA conversion failed for address: 0x" << std::hex << gva);
        return BM_ERROR;
    }

    *va = convertedVa;
    return BM_OK;
}
