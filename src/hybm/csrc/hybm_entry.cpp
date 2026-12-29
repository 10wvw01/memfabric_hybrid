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
#include "vendor/vendor_api.h"
#include "vendor/ascend/acl_rt_def.h"
#include "vendor/ascend/dl_hal_api.h"
#include "device_urma_transport_manager.h"
#include "device_rdma_transport_manager.h"

#include "hybm.h"
#include "hybm_sdma_orchestrator.h"
#include "hybm_ptracer.h"
#include "hybm_common_include.h"
#include "mf_env_define.h"
#include "hybm_vmm_handle_registry.h"
#include "hybm_gva.h"
#include "hybm_mem_segment.h"

#include "hybm_version.h"
#include "hybm_stream_manager.h"
#include "hybm_va_manager.h"
#include "dl_api.h"

using namespace ock::mf;

namespace {

uint64_t g_baseAddr = 0ULL;
int64_t initialized = 0;
bool g_sdmaInitHeld = false;
int32_t initedDeviceId = -1;
void *g_allocHandle = nullptr;
HalVmmBuffer g_metaHalBuffer;
bool g_metaCleanupPending = false;

std::mutex initMutex;
} // namespace

int32_t HybmGetInitDeviceId()
{
    return initedDeviceId;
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

static void hybm_release_init_sdma()
{
    if (g_sdmaInitHeld) {
        SdmaOrchestrator::GetInstance().Release();
        g_sdmaInitHeld = false;
    }
}

static Result hybm_prepare_init_sdma(uint16_t deviceId, uint16_t producerMask)
{
    if (producerMask == 0) {
        return BM_OK;
    }
    if (VendorApi::Api()->GetSocName() != AscendSocType::ASCEND_310P || SdmaOrchestrator::Disabled()) {
        BM_LOG_ERROR("310P SHM SDMA unavailable, deviceId: " << deviceId);
        return BM_INVALID_PARAM;
    }
    auto &orch = SdmaOrchestrator::GetInstance();
    if (g_sdmaInitHeld) {
        BM_VALIDATE_RETURN(orch.ProducerMask() == producerMask, "SDMA mask changed during initialization: "
                           << producerMask, BM_INVALID_PARAM);
        return BM_OK;
    }
    auto ret = VendorApi::Api()->SetDevice(deviceId);
    BM_LOG_ERROR_RETURN_IT_IF_NOT_OK(ret, "set SDMA init device failed, deviceId: " << deviceId);
    ret = orch.Acquire(deviceId, producerMask);
    BM_LOG_ERROR_RETURN_IT_IF_NOT_OK(ret, "prepare SDMA during init failed, deviceId: " << deviceId);
    g_sdmaInitHeld = true;
    return BM_OK;
}

static int32_t HybmInit(uint16_t deviceId, uint64_t flags, uint16_t producerMask)
{
    std::unique_lock<std::mutex> lockGuard{initMutex};
    if (g_metaCleanupPending) {
        BM_LOG_ERROR("310P元数据清理尚未完成，请先重试hybm_uninit");
        return BM_ERROR;
    }
    if (initialized > 0) {
        if (initedDeviceId != deviceId) {
            BM_LOG_ERROR("this deviceId(" << deviceId << ") is not equal to the deviceId(" << initedDeviceId
                                          << ") of other module!");
            return BM_ERROR;
        }
        BM_LOG_ERROR_RETURN_IT_IF_NOT_OK(hybm_load_library(), "load library failed");
        const bool hadSdmaInit = g_sdmaInitHeld;
        BM_LOG_ERROR_RETURN_IT_IF_NOT_OK(hybm_prepare_init_sdma(deviceId, producerMask), "prepare SHMEM SDMA failed");
        if (g_baseAddr == 0) {
            auto ret = hybm_init_hbm_gva(deviceId, flags, g_baseAddr, VendorApi::Api()->GetSocName(), &g_allocHandle);
            if (ret != BM_OK) {
                if (!hadSdmaInit) {
                    hybm_release_init_sdma();
                }
                BM_LOG_ERROR("init shm meta failed, deviceId: " << deviceId << " ret: " << ret);
                return ret;
            }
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

    ret = hybm_prepare_init_sdma(deviceId, producerMask);
    if (ret == BM_OK) {
        ret = hybm_init_hbm_gva(deviceId, flags, g_baseAddr, VendorApi::Api()->GetSocName(), &g_allocHandle);
    }
    if (ret != BM_OK) {
        hybm_release_init_sdma();
        // 首次初始化失败：initialized 仍为 0，hybm_uninit 不会执行，必须在此归还本次绑定的设备
        VendorApi::Api()->ResetOwnedDevices();
        ptracer_uninit();
        DlApi::CleanupLibrary();
        BM_LOG_ERROR("hybm initialization failed, deviceId: " << deviceId << " flags: 0x" << std::hex << flags
                                                            << " ret: " << ret);
        return BM_ERROR;
    }

    initedDeviceId = deviceId;
    initialized = 1L;
    BM_LOG_TRACE("hybm init successfully, " << LIB_VERSION << ", deviceId: " << deviceId);
    return 0;
}

HYBM_API int32_t hybm_init(uint16_t deviceId, uint64_t flags)
{
    return HybmInit(deviceId, flags, 0);
}

HYBM_API int32_t hybm_init_sdma(uint16_t deviceId, uint64_t flags, uint16_t producerMask)
{
    BM_VALIDATE_RETURN(SmemShmSdmaProducerMaskValid(producerMask) && (flags & HYBM_FLAG_INIT_SHMEM_META),
                       "invalid SHM SDMA mask or flags, mask: " << producerMask, BM_INVALID_PARAM);
    return HybmInit(deviceId, flags, producerMask);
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
    hybm_release_init_sdma();

    if (!g_metaCleanupPending) {
        ptracer_uninit();
    }
    auto socType = VendorApi::Api()->GetSocName();
    if (socType == AscendSocType::ASCEND_310P) {
        if (g_baseAddr != 0) {
            if (g_metaHalBuffer.address == nullptr) {
                g_metaHalBuffer = {reinterpret_cast<void *>(g_baseAddr),
                                   reinterpret_cast<drv_mem_handle_t *>(g_allocHandle), HYBM_DEVICE_INFO_SIZE, true};
            }
            auto ret = ReleaseHalVmm(g_metaHalBuffer);
            g_baseAddr = reinterpret_cast<uint64_t>(g_metaHalBuffer.address);
            g_allocHandle = g_metaHalBuffer.handle;
            if (ret != BM_OK) {
                BM_LOG_ERROR("310P HAL metadata release failed ret:" << ret);
                g_metaCleanupPending = true;
                initialized = 1;
                return;
            }
        }
        g_metaCleanupPending = false;
    } else if (g_baseAddr != 0) {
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

HYBM_API int32_t hybm_get_soc_type(void)
{
    return static_cast<int32_t>(VendorApi::Api()->GetSocName());
}

HYBM_API int32_t hybm_get_phy_chip_id(uint32_t deviceId)
{
    int64_t val = 0;
    auto ret = VendorApi::Api()->GetDeviceInfo(deviceId, 0, INFO_TYPE_PHY_CHIP_ID, &val);
    if (ret != BM_OK) {
        return -1;
    }
    return static_cast<int32_t>(val);
}

HYBM_API int32_t hybm_enable_peer_access(uint32_t localDeviceId, uint32_t peerDeviceId)
{
    if (localDeviceId == peerDeviceId) {
        return 0;
    }
    if (IsSamePhysicalCard(localDeviceId, peerDeviceId)) {
        BM_LOG_INFO("hybm_enable_peer_access: same card by deviceId/2, local:" << localDeviceId
                                                                               << " peer:" << peerDeviceId);
        return 0;
    }
    auto ret = VendorApi::Api()->DeviceEnablePeerAccess(static_cast<int32_t>(peerDeviceId), 0);
    if (ret != 0) {
        BM_LOG_ERROR("hybm_enable_peer_access failed:" << ret << " local:" << localDeviceId
                                                       << " peer:" << peerDeviceId);
        return ret;
    }
    BM_LOG_INFO("hybm_enable_peer_access: local:" << localDeviceId << " peer:" << peerDeviceId << " ret:" << ret);
    return 0;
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

    if (vaMemType >= HYBM_MEM_TYPE_BUTT) {
        BM_LOG_ERROR("invalid memory type: " << vaMemType);
        return BM_ERROR;
    }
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

HYBM_API void *hybm_alloc_vmm_buffer(uint32_t deviceId, uint32_t worldSize, size_t size)
{
    auto setRet = VendorApi::Api()->SetDevice(static_cast<int32_t>(deviceId), true);
    if (setRet != 0) {
        BM_LOG_ERROR("AclrtSetDevice failed, ret:" << setRet << " deviceId:" << deviceId);
        return nullptr;
    }

    if (VendorApi::Api()->GetSocName() == AscendSocType::ASCEND_310P) {
        uint32_t driverDeviceId = 0;
        if (GetHalDeviceId(deviceId, driverDeviceId) != BM_OK) {
            return nullptr;
        }
        HalVmmBuffer buffer;
        if (AllocateHalVmm(driverDeviceId, size, nullptr, buffer, worldSize <= DIES_PER_CARD) != BM_OK) {
            return nullptr;
        }
        VmmHandleRegistry::RegisterHal(buffer, deviceId);
        BM_LOG_INFO("310P HAL TRANS buffer ready user:" << deviceId << " driver:" << driverDeviceId
                                                        << " address:" << buffer.address << " size:" << buffer.size);
        return buffer.address;
    }
    aclrtPhysicalMemProp prop{};
    prop.handleType = aclrtMemHandleType::ACL_MEM_HANDLE_TYPE_NONE;
    prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
    prop.memAttr = static_cast<uint32_t>(aclrtMemAttr::ACL_MEM_P2P_HUGE);
    prop.location.id = deviceId;
    prop.location.type = aclrtMemLocationType::ACL_MEM_LOCATION_TYPE_DEVICE;
    prop.reserve = 0ULL;

    size_t granularity = 0;
    auto ret = VendorApi::Api()->MemGetAllocationGranularity(&prop, 1U, &granularity);
    if (ret != 0 || granularity == 0) {
        BM_LOG_ERROR("AclrtMemGetAllocationGranularity failed, ret:" << ret << " deviceId:" << deviceId);
        return nullptr;
    }
    size_t alignedSize = (size + granularity - 1) & ~(granularity - 1);

    aclrtDrvMemHandle handle = nullptr;
    ret = VendorApi::Api()->MallocPhysical(&handle, alignedSize, &prop, 0);
    if (ret != 0 || handle == nullptr) {
        BM_LOG_ERROR("AclrtMallocPhysical failed, ret:" << ret << " deviceId:" << deviceId << " size:" << alignedSize);
        return nullptr;
    }

    void *va = nullptr;
    ret = VendorApi::Api()->ReserveMemAddress(&va, alignedSize, 0, nullptr, 0);
    if (ret != 0 || va == nullptr) {
        BM_LOG_ERROR("AclrtReserveMemAddress failed, ret:" << ret << " deviceId:" << deviceId
                                                           << " size:" << alignedSize);
        VendorApi::Api()->FreePhysical(handle);
        return nullptr;
    }

    ret = VendorApi::Api()->MapMem(va, alignedSize, 0, handle, 0);
    if (ret != 0) {
        BM_LOG_ERROR("AclrtMapMem failed, ret:" << ret << " deviceId:" << deviceId << " va:" << va);
        VendorApi::Api()->ReleaseMemAddress(va);
        VendorApi::Api()->FreePhysical(handle);
        return nullptr;
    }

    aclrtMemAccessDesc localDesc{
        ACL_RT_MEM_ACCESS_FLAGS_READWRITE, {deviceId, aclrtMemLocationType::ACL_MEM_LOCATION_TYPE_DEVICE}, {}};
    auto localAccessRet = VendorApi::Api()->MemSetAccess(va, alignedSize, &localDesc, 1);
    if (localAccessRet != 0) {
        BM_LOG_ERROR("AclrtMemSetAccess(local) failed, ret:" << localAccessRet << " deviceId:" << deviceId
                                                              << " va:" << va << " size:" << alignedSize);
        VendorApi::Api()->UnmapMem(va);
        VendorApi::Api()->ReleaseMemAddress(va);
        VendorApi::Api()->FreePhysical(handle);
        return nullptr;
    }

    for (uint32_t d = 0; d < worldSize; d++) {
        if (d == deviceId) {
            continue;
        }
        if (IsSamePhysicalCard(d, deviceId)) {
            continue;
        }
        aclrtMemAccessDesc desc{
            ACL_RT_MEM_ACCESS_FLAGS_READWRITE, {d, aclrtMemLocationType::ACL_MEM_LOCATION_TYPE_DEVICE}, {}};
        auto r = VendorApi::Api()->MemSetAccess(va, alignedSize, &desc, 1);
        if (r != 0) {
            BM_LOG_WARN("AclrtMemSetAccess for dev:" << d << " failed:" << r << " (non-fatal, may be set later)");
        }
    }

    VmmHandleRegistry::Register(va, handle, deviceId);

    BM_LOG_INFO("hybm_alloc_vmm_buffer success, deviceId:" << deviceId << " va:" << va << " size:" << alignedSize
                                                           << " handle:" << handle);
    return va;
}

HYBM_API void hybm_free_vmm_buffer(void *addr, size_t size)
{
    (void)size;
    if (addr == nullptr) {
        return;
    }

    auto ret = VmmHandleRegistry::Release(addr);
    if (ret != BM_OK) {
        BM_LOG_ERROR("VMM缓冲区释放失败 address:" << addr << " ret:" << ret);
    }
}
