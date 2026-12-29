/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
*/

#include <dlfcn.h>

#include <map>
#include <mutex>

#include "ascend_api_impl.h"
#include "../vendor_api.h"
#include "hybm_functions.h"
#include "mf_env_define.h"

namespace ock {
namespace mf {
namespace {
constexpr const char *ASCEND_ACL_LIB_NAME = "libascendcl.so";
constexpr const char *RUNTIME_LIB_NAME = "libruntime.so";
// 每线程一张账本：deviceId -> 本线程 Set 成功且尚未归还的次数。
// thread_local 的析构只释放堆内存，不触达 ACL，不属于兜底释放。
thread_local std::map<int32_t, int32_t> tlsDeviceRefs;
} // namespace

Result AscendApiImpl::LoadLibrary()
{
    std::lock_guard<std::mutex> guard(mutex_);
    if (loaded_) {
        return BM_OK;
    }

    std::string realPath = ASCEND_ACL_LIB_NAME;
    if (!env::ASCEND_HOME_PATH.empty()) {
        const std::string libDirPath = env::ASCEND_HOME_PATH + "/lib64";
        if (!FileUtil::LibraryRealPath(libDirPath, std::string(ASCEND_ACL_LIB_NAME), realPath)) {
            BM_LOG_ERROR("get lib path failed, libDir: " << libDirPath << " libName: " << ASCEND_ACL_LIB_NAME);
            return BM_ERROR;
        }
    }

    rtHandle_ = dlopen(realPath.c_str(), RTLD_NOW | RTLD_NODELETE);
    if (rtHandle_ == nullptr) {
        BM_LOG_ERROR("Failed to open library [" << realPath << "], error: " << dlerror());
        return BM_DL_FUNCTION_FAILED;
    }

    DL_LOAD_SYM(pAclrtGetDevice_, aclrtGetDeviceFunc, rtHandle_, "aclrtGetDevice");
    DL_LOAD_SYM_OPTIONAL(pAclrtGetDeviceCount_, aclrtGetDeviceCountFunc, rtHandle_, "aclrtGetDeviceCount");
    DL_LOAD_SYM_OPTIONAL(pAclrtGetDeviceInfo_, aclrtGetDeviceInfoFunc, rtHandle_, "aclrtGetDeviceInfo");
    DL_LOAD_SYM(pAclrtSetDevice_, aclrtSetDeviceFunc, rtHandle_, "aclrtSetDevice");
    DL_LOAD_SYM_OPTIONAL(pAclrtResetDevice_, aclrtResetDeviceFunc, rtHandle_, "aclrtResetDevice");
    DL_LOAD_SYM(pRtDeviceGetBareTgid_, rtDeviceGetBareTgidFunc, rtHandle_, "rtDeviceGetBareTgid");
    DL_LOAD_SYM(pRtGetDeviceInfo_, rtGetDeviceInfoFunc, rtHandle_, "rtGetDeviceInfo");
    DL_LOAD_SYM(pAclrtCreateStream_, aclrtCreateStreamFunc, rtHandle_, "aclrtCreateStream");
    DL_LOAD_SYM(pAclrtCreateStreamWithConfig_, aclrtCreateStreamWithConfigFunc, rtHandle_,
                "aclrtCreateStreamWithConfig");
    DL_LOAD_SYM(pAclrtStreamGetId_, aclrtStreamGetIdFunc, rtHandle_, "aclrtStreamGetId");
    DL_LOAD_SYM_OPTIONAL(getFloatOverflowAddr_, decltype(getFloatOverflowAddr_), rtHandle_,
                         "aclrtCtxGetFloatOverflowAddr");
    DL_LOAD_SYM_OPTIONAL(pRtStreamGetSqid_, rtStreamGetSqidFunc, rtHandle_, "rtStreamGetSqid");
    DL_LOAD_SYM_OPTIONAL(pRtStreamGetCqid_, rtStreamGetCqidFunc, rtHandle_, "rtStreamGetCqid");
    DL_LOAD_SYM(pAclrtCreateNotify_, aclrtCreateNotifyFunc, rtHandle_, "aclrtCreateNotify");
    DL_LOAD_SYM(pAclrtGetNotifyId_, aclrtGetNotifyIdFunc, rtHandle_, "aclrtGetNotifyId");
    DL_LOAD_SYM(pAclrtDestroyNotify_, aclrtDestroyNotifyFunc, rtHandle_, "aclrtDestroyNotify");
    DL_LOAD_SYM(pAclrtWaitAndResetNotify_, aclrtWaitAndResetNotifyFunc, rtHandle_, "aclrtWaitAndResetNotify");
    DL_LOAD_SYM(pAclrtGetCurrentContext_, aclrtGetCurrentContextFunc, rtHandle_, "aclrtGetCurrentContext");
    DL_LOAD_SYM_OPTIONAL(pAclrtCreateContext_, aclrtCreateContextFunc, rtHandle_, "aclrtCreateContext");
    DL_LOAD_SYM(pAclrtSetCurrentContext_, aclrtSetCurrentContextFunc, rtHandle_, "aclrtSetCurrentContext");
    DL_LOAD_SYM_OPTIONAL(pAclrtDestroyContext_, aclrtDestroyContextFunc, rtHandle_, "aclrtDestroyContext");
    DL_LOAD_SYM(pAclrtSetStreamAttribute_, aclrtSetStreamAttributeFunc, rtHandle_, "aclrtSetStreamAttribute");
    DL_LOAD_SYM(pAclrtDestroyStream_, aclrtDestroyStreamFunc, rtHandle_, "aclrtDestroyStream");
    DL_LOAD_SYM(pAclrtSynchronizeStream_, aclrtSynchronizeStreamFunc, rtHandle_, "aclrtSynchronizeStream");
    DL_LOAD_SYM_OPTIONAL(pAclrtStreamAbort_, aclrtStreamAbortFunc, rtHandle_, "aclrtStreamAbort");
    DL_LOAD_SYM(pAclrtMalloc_, aclrtMallocFunc, rtHandle_, "aclrtMalloc");
    DL_LOAD_SYM(pAclrtFree_, aclrtFreeFunc, rtHandle_, "aclrtFree");
    DL_LOAD_SYM(pAclrtMallocHost_, aclrtMallocHostFunc, rtHandle_, "aclrtMallocHost");
    DL_LOAD_SYM(pAclrtFreeHost_, aclrtFreeHostFunc, rtHandle_, "aclrtFreeHost");
    DL_LOAD_SYM_OPTIONAL(pAclrtMallocPhysical_, aclrtMallocPhysicalFunc, rtHandle_, "aclrtMallocPhysical");
    DL_LOAD_SYM_OPTIONAL(pAclrtFreePhysical_, aclrtFreePhysicalFunc, rtHandle_, "aclrtFreePhysical");
    DL_LOAD_SYM_OPTIONAL(pAclrtReserveMemAddress_, aclrtReserveMemAddressFunc, rtHandle_, "aclrtReserveMemAddress");
    DL_LOAD_SYM_OPTIONAL(pAclrtReleaseMemAddress_, aclrtReleaseMemAddressFunc, rtHandle_, "aclrtReleaseMemAddress");
    DL_LOAD_SYM_OPTIONAL(pAclrtMapMem_, aclrtMapMemFunc, rtHandle_, "aclrtMapMem");
    DL_LOAD_SYM_OPTIONAL(pAclrtUnmapMem_, aclrtUnmapMemFunc, rtHandle_, "aclrtUnmapMem");
    DL_LOAD_SYM_OPTIONAL(pAclrtMemSetAccess_, aclrtMemSetAccessFunc, rtHandle_, "aclrtMemSetAccess");
    DL_LOAD_SYM_OPTIONAL(pAclrtMemGetAllocationGranularity_, aclrtMemGetAllocationGranularityFunc, rtHandle_,
                         "aclrtMemGetAllocationGranularity");
    DL_LOAD_SYM_OPTIONAL(pAclrtMemExportToShareableHandle_, aclrtMemExportToShareableHandleFunc, rtHandle_,
                         "aclrtMemExportToShareableHandle");
    DL_LOAD_SYM_OPTIONAL(pAclrtMemImportFromShareableHandle_, aclrtMemImportFromShareableHandleFunc, rtHandle_,
                         "aclrtMemImportFromShareableHandle");
    DL_LOAD_SYM(pAclrtMemcpy_, aclrtMemcpyFunc, rtHandle_, "aclrtMemcpy");
    DL_LOAD_SYM(pAclrtMemcpyAsync_, aclrtMemcpyAsyncFunc, rtHandle_, "aclrtMemcpyAsync");
    DL_LOAD_SYM(pAclrtMemset_, aclrtMemsetFunc, rtHandle_, "aclrtMemset");
    DL_LOAD_SYM(pRtIpcSetMemoryName_, rtIpcSetMemoryNameFunc, rtHandle_, "rtIpcSetMemoryName");
    DL_LOAD_SYM(pRtIpcOpenMemory_, rtIpcOpenMemoryFunc, rtHandle_, "rtIpcOpenMemory");
    DL_LOAD_SYM(pRtIpcCloseMemory_, rtIpcCloseMemoryFunc, rtHandle_, "rtIpcCloseMemory");
    DL_LOAD_SYM(pRtIpcDestroyMemoryName_, rtIpcDestroyMemoryNameFunc, rtHandle_, "rtIpcDestroyMemoryName");
    DL_LOAD_SYM(pRtSetIpcMemorySuperPodPid_, rtSetIpcMemorySuperPodPidFunc, rtHandle_, "rtSetIpcMemorySuperPodPid");
    DL_LOAD_SYM(pAclrtGetSocName_, aclrtGetSocNameFunc, rtHandle_, "aclrtGetSocName");
    DL_LOAD_SYM(pRtEnableP2P_, rtEnableP2PFunc, rtHandle_, "rtEnableP2P");
    DL_LOAD_SYM(pRtDisableP2P_, rtDisableP2PFunc, rtHandle_, "rtDisableP2P");
    DL_LOAD_SYM_OPTIONAL(pAclrtDeviceEnablePeerAccess_, aclrtDeviceEnablePeerAccessFunc, rtHandle_,
                         "aclrtDeviceEnablePeerAccess");
    DL_LOAD_SYM_OPTIONAL(pAclrtDeviceDisablePeerAccess_, aclrtDeviceDisablePeerAccessFunc, rtHandle_,
                         "aclrtDeviceDisablePeerAccess");
    DL_LOAD_SYM(pRtMemcpyAsync_, rtMemcpyAsyncFunc, rtHandle_, "rtMemcpyAsyncWithoutCheckKind");

    DL_LOAD_SYM_OPTIONAL(pAclrtBinaryLoadFromFile_, aclrtBinaryLoadFromFileFunc, rtHandle_, "aclrtBinaryLoadFromFile");
    DL_LOAD_SYM_OPTIONAL(pAclrtBinaryGetFunction_, aclrtBinaryGetFunctionFunc, rtHandle_, "aclrtBinaryGetFunction");
    DL_LOAD_SYM_OPTIONAL(pAclrtLaunchKernelWithConfig_, aclrtLaunchKernelWithConfigFunc, rtHandle_,
                         "aclrtLaunchKernelWithConfig");
    DL_LOAD_SYM_OPTIONAL(pAclrtLaunchKernelWithHostArgs_, aclrtLaunchKernelWithHostArgsFunc, rtHandle_,
                         "aclrtLaunchKernelWithHostArgs");
    DL_LOAD_SYM_OPTIONAL(pAclrtGetLastError_, aclrtGetLastErrorFunc, rtHandle_, "aclrtGetLastError");
    DL_LOAD_SYM_OPTIONAL(pAclrtKernelArgsInit_, aclrtKernelArgsInitFunc, rtHandle_, "aclrtKernelArgsInit");
    DL_LOAD_SYM_OPTIONAL(pAclrtKernelArgsAppend_, aclrtKernelArgsAppendFunc, rtHandle_, "aclrtKernelArgsAppend");
    DL_LOAD_SYM_OPTIONAL(pAclrtKernelArgsFinalize_, aclrtKernelArgsFinalizeFunc, rtHandle_, "aclrtKernelArgsFinalize");
    DL_LOAD_SYM_OPTIONAL(pAclrtMemcpyBatch_, aclrtMemcpyBatchFunc, rtHandle_, "aclrtMemcpyBatch");
    DL_LOAD_SYM_OPTIONAL(pAclrtGetVersion_, aclrtGetVersionFunc, rtHandle_, "aclrtGetVersion");
    DL_LOAD_SYM_OPTIONAL(pAclsysGetVersionStr_, aclsysGetVersionStrFunc, rtHandle_, "aclsysGetVersionStr");
    DL_LOAD_SYM_OPTIONAL(pAclrtGetPhyDevIdByLogicDevId_, aclrtGetPhyDevIdByLogicDevIdFunc, rtHandle_,
                         "aclrtGetPhyDevIdByLogicDevId");
    DL_LOAD_SYM_OPTIONAL(pAclrtGetLogicDevIdByPhyDevId_, aclrtGetLogicDevIdByPhyDevIdFunc, rtHandle_,
                         "aclrtGetLogicDevIdByPhyDevId");
    DL_LOAD_SYM(pRtGetLogicDevIdByUserDevId_, rtGetLogicDevIdByUserDevIdFunc, rtHandle_, "rtGetLogicDevIdByUserDevId");
    DL_LOAD_SYM_OPTIONAL(pRtGetP2PStatus_, rtGetP2PStatusFunc, rtHandle_, "rtGetP2PStatus");
    DL_LOAD_SYM_OPTIONAL(pRtGetDevResAddress_, rtGetDevResAddressFunc, rtHandle_, "rtGetDevResAddress");

    runtimeHandle_ = dlopen(RUNTIME_LIB_NAME, RTLD_NOW);
    if (runtimeHandle_ != nullptr) {
        DL_LOAD_SYM_OPTIONAL(pRtOpenNetService_, rtOpenNetServiceFunc, runtimeHandle_, "rtOpenNetService");
        DL_LOAD_SYM_OPTIONAL(pRtCloseNetService_, rtCloseNetServiceFunc, runtimeHandle_, "rtCloseNetService");
        DL_LOAD_SYM_OPTIONAL(pRtRDMADBSend_, rtRDMADBSendFunc, runtimeHandle_, "rtRDMADBSend");
    } else {
        BM_LOG_WARN("Failed to open library [" << RUNTIME_LIB_NAME << "], error: " << dlerror());
    }

    loaded_ = true;
    return BM_OK;
}

void AscendApiImpl::CleanupLibrary()
{
    std::lock_guard<std::mutex> guard(mutex_);
    if (!loaded_) {
        return;
    }

    pAclrtGetDevice_ = nullptr;
    pAclrtGetDeviceCount_ = nullptr;
    pAclrtGetDeviceInfo_ = nullptr;
    pAclrtSetDevice_ = nullptr;
    pAclrtResetDevice_ = nullptr;
    pRtDeviceGetBareTgid_ = nullptr;
    pRtGetDeviceInfo_ = nullptr;
    pAclrtCreateStream_ = nullptr;
    pAclrtCreateStreamWithConfig_ = nullptr;
    pAclrtStreamGetId_ = nullptr;
    getFloatOverflowAddr_ = nullptr;
    pRtStreamGetSqid_ = nullptr;
    pRtStreamGetCqid_ = nullptr;
    pAclrtSetStreamAttribute_ = nullptr;
    pAclrtDestroyStream_ = nullptr;
    pAclrtSynchronizeStream_ = nullptr;
    pAclrtStreamAbort_ = nullptr;
    pAclrtCreateNotify_ = nullptr;
    pAclrtGetNotifyId_ = nullptr;
    pAclrtDestroyNotify_ = nullptr;
    pAclrtWaitAndResetNotify_ = nullptr;
    pAclrtGetCurrentContext_ = nullptr;
    pAclrtCreateContext_ = nullptr;
    pAclrtSetCurrentContext_ = nullptr;
    pAclrtDestroyContext_ = nullptr;
    pAclrtBinaryLoadFromFile_ = nullptr;
    pAclrtBinaryGetFunction_ = nullptr;
    pAclrtLaunchKernelWithConfig_ = nullptr;
    pAclrtLaunchKernelWithHostArgs_ = nullptr;
    pAclrtGetLastError_ = nullptr;
    pAclrtKernelArgsInit_ = nullptr;
    pAclrtKernelArgsAppend_ = nullptr;
    pAclrtKernelArgsFinalize_ = nullptr;
    pAclrtMalloc_ = nullptr;
    pAclrtFree_ = nullptr;
    pAclrtMallocHost_ = nullptr;
    pAclrtFreeHost_ = nullptr;
    pAclrtMallocPhysical_ = nullptr;
    pAclrtFreePhysical_ = nullptr;
    pAclrtReserveMemAddress_ = nullptr;
    pAclrtReleaseMemAddress_ = nullptr;
    pAclrtMapMem_ = nullptr;
    pAclrtUnmapMem_ = nullptr;
    pAclrtMemSetAccess_ = nullptr;
    pAclrtMemGetAllocationGranularity_ = nullptr;
    pAclrtMemExportToShareableHandle_ = nullptr;
    pAclrtMemImportFromShareableHandle_ = nullptr;
    pAclrtMemcpy_ = nullptr;
    pAclrtMemcpyAsync_ = nullptr;
    pRtMemcpyAsync_ = nullptr;
    pAclrtMemcpyBatch_ = nullptr;
    pAclrtMemset_ = nullptr;
    pRtIpcSetMemoryName_ = nullptr;
    pRtIpcOpenMemory_ = nullptr;
    pRtIpcCloseMemory_ = nullptr;
    pRtIpcDestroyMemoryName_ = nullptr;
    pRtSetIpcMemorySuperPodPid_ = nullptr;
    pRtEnableP2P_ = nullptr;
    pRtDisableP2P_ = nullptr;
    pAclrtDeviceEnablePeerAccess_ = nullptr;
    pAclrtDeviceDisablePeerAccess_ = nullptr;
    pRtGetP2PStatus_ = nullptr;
    pRtGetDevResAddress_ = nullptr;
    pRtOpenNetService_ = nullptr;
    pRtCloseNetService_ = nullptr;
    pRtRDMADBSend_ = nullptr;
    pAclrtGetSocName_ = nullptr;
    pAclrtGetVersion_ = nullptr;
    pAclsysGetVersionStr_ = nullptr;
    pAclrtGetPhyDevIdByLogicDevId_ = nullptr;
    pAclrtGetLogicDevIdByPhyDevId_ = nullptr;
    pRtGetLogicDevIdByUserDevId_ = nullptr;

    if (runtimeHandle_ != nullptr) {
        dlclose(runtimeHandle_);
        runtimeHandle_ = nullptr;
    }
    if (rtHandle_ != nullptr) {
        dlclose(rtHandle_);
        rtHandle_ = nullptr;
    }
    loaded_ = false;
}

Result AscendApiImpl::SetDevice(int32_t deviceId, bool force)
{
    if (pAclrtSetDevice_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    if (force) {
        auto ret = pAclrtSetDevice_(deviceId);
        if (ret == BM_OK) {
            TrackDeviceRef(deviceId);
        }
        return ret;
    }
    int32_t nowDeviceId = -1;
    if (GetDevice(&nowDeviceId) == 0 && nowDeviceId == deviceId) {
        return BM_OK;
    }
    auto ret = pAclrtSetDevice_(deviceId);
    if (ret == BM_OK) {
        TrackDeviceRef(deviceId);
    }
    return ret;
}

void AscendApiImpl::TrackDeviceRef(int32_t deviceId)
{
    ++tlsDeviceRefs[deviceId];
    ++outstanding_;
}

Result AscendApiImpl::ResetDevice(int32_t deviceId)
{
    if (pAclrtResetDevice_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }

    auto it = tlsDeviceRefs.find(deviceId);
    if (it == tlsDeviceRefs.end() || it->second <= 0) {
        BM_LOG_ERROR("reset device ref underflow, deviceId: " << deviceId << " tid: " << Func::GetCurTid());
        if (it != tlsDeviceRefs.end()) {
            it->second = 0;
            tlsDeviceRefs.erase(it);
        }
        return BM_ERROR;
    }

    auto ret = pAclrtResetDevice_(deviceId);
    if (ret != BM_OK) {
        BM_LOG_ERROR("aclrtResetDevice failed, deviceId: " << deviceId << " ret: " << ret
                                                           << " tid: " << Func::GetCurTid());
    } else {
        BM_LOG_TRACE("aclrtResetDevice deviceId: " << deviceId << " tid: " << Func::GetCurTid()
                                                   << " remain: " << (it->second - 1));
    }
    // Reset 失败也按已归还处理，避免反复重试
    --it->second;
    --outstanding_;
    if (it->second <= 0) {
        tlsDeviceRefs.erase(it);
    }
    return ret == BM_OK ? BM_OK : BM_ERROR;
}

void AscendApiImpl::ResetOwnedDevices()
{
    if (pAclrtResetDevice_ == nullptr || tlsDeviceRefs.empty()) {
        return;
    }

    for (auto &entry : tlsDeviceRefs) {
        while (entry.second > 0) {
            auto ret = pAclrtResetDevice_(entry.first);
            if (ret != BM_OK) {
                BM_LOG_ERROR("aclrtResetDevice failed, deviceId: " << entry.first << " ret: " << ret
                                                                   << " tid: " << Func::GetCurTid());
            } else {
                BM_LOG_TRACE("aclrtResetDevice deviceId: " << entry.first << " tid: " << Func::GetCurTid()
                                                           << " remain: " << (entry.second - 1));
            }
            --entry.second;
            --outstanding_;
        }
    }
    tlsDeviceRefs.clear();
}

int64_t AscendApiImpl::OutstandingDeviceRefs() const noexcept
{
    return outstanding_.load();
}

Result AscendApiImpl::GetDevice(int32_t *deviceId)
{
    if (pAclrtGetDevice_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtGetDevice_(deviceId);
}

Result AscendApiImpl::GetDeviceCount(uint32_t *count)
{
    if (pAclrtGetDeviceCount_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtGetDeviceCount_(count);
}

Result AscendApiImpl::GetDeviceInfo(uint32_t deviceId, int32_t moduleType, int32_t infoType, int64_t *val)
{
    if (pRtGetDeviceInfo_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pRtGetDeviceInfo_(deviceId, moduleType, infoType, val);
}

Result AscendApiImpl::GetDeviceAttribute(uint32_t deviceId, int32_t attr, int64_t *value)
{
    if (pAclrtGetDeviceInfo_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtGetDeviceInfo_(deviceId, attr, value);
}

Result AscendApiImpl::DeviceGetBareTgid(uint32_t *pid)
{
    if (pRtDeviceGetBareTgid_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pRtDeviceGetBareTgid_(pid);
}

Result AscendApiImpl::CreateStream(void **stream)
{
    if (pAclrtCreateStream_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtCreateStream_(stream);
}

Result AscendApiImpl::CreateStreamWithConfig(void **stream, uint32_t prot, uint32_t config)
{
    if (pAclrtCreateStreamWithConfig_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtCreateStreamWithConfig_(stream, static_cast<int32_t>(prot), config);
}

Result AscendApiImpl::StreamGetId(void *stream, int32_t *streamId)
{
    if (pAclrtStreamGetId_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtStreamGetId_(stream, streamId);
}

Result AscendApiImpl::GetFloatOverflowAddr(void **addr)
{
    return getFloatOverflowAddr_ == nullptr ? BM_NOT_SUPPORTED : getFloatOverflowAddr_(addr);
}

Result AscendApiImpl::RtStreamGetSqid(const void *stream, uint32_t *sqId)
{
    if (pRtStreamGetSqid_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pRtStreamGetSqid_(stream, sqId);
}

Result AscendApiImpl::RtStreamGetCqid(const void *stream, uint32_t *cqId, uint32_t *logicCqId)
{
    if (pRtStreamGetCqid_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pRtStreamGetCqid_(stream, cqId, logicCqId);
}

Result AscendApiImpl::DestroyStream(void *stream)
{
    if (pAclrtDestroyStream_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtDestroyStream_(stream);
}

Result AscendApiImpl::SynchronizeStream(void *stream)
{
    if (pAclrtSynchronizeStream_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtSynchronizeStream_(stream);
}

Result AscendApiImpl::StreamAbort(void *stream)
{
    if (pAclrtStreamAbort_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtStreamAbort_(stream);
}

Result AscendApiImpl::SetStreamAttribute(void *stream, int32_t attrType, void *attrValue)
{
    if (pAclrtSetStreamAttribute_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtSetStreamAttribute_(stream, static_cast<aclrtStreamAttr>(attrType),
                                     static_cast<aclrtStreamAttrValue *>(attrValue));
}

Result AscendApiImpl::CreateNotify(void **notify, uint64_t flag)
{
    if (pAclrtCreateNotify_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtCreateNotify_(notify, flag);
}

Result AscendApiImpl::GetNotifyId(void *notify, uint32_t *notifyId)
{
    if (pAclrtGetNotifyId_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtGetNotifyId_(notify, notifyId);
}

Result AscendApiImpl::DestroyNotify(void *notify)
{
    if (pAclrtDestroyNotify_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtDestroyNotify_(notify);
}

Result AscendApiImpl::WaitAndResetNotify(void *notify, void *stream, uint32_t timeout)
{
    if (pAclrtWaitAndResetNotify_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtWaitAndResetNotify_(notify, stream, timeout);
}

Result AscendApiImpl::RtGetDevResAddress(void *resInfo, void *addrInfo)
{
    if (pRtGetDevResAddress_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pRtGetDevResAddress_(static_cast<rtDevResInfo *>(resInfo), static_cast<rtDevResAddrInfo *>(addrInfo));
}

Result AscendApiImpl::OpenNetService(void *args)
{
    if (pRtOpenNetService_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pRtOpenNetService_(static_cast<const RtNetServiceOpenArgs *>(args));
}

Result AscendApiImpl::CloseNetService()
{
    if (pRtCloseNetService_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pRtCloseNetService_();
}

Result AscendApiImpl::RDMADBSend(uint32_t dbIndex, uint64_t dbInfo, void *stream)
{
    if (pRtRDMADBSend_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pRtRDMADBSend_(dbIndex, dbInfo, stream);
}

Result AscendApiImpl::GetCurrentContext(void **context)
{
    if (pAclrtGetCurrentContext_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtGetCurrentContext_(context);
}

Result AscendApiImpl::CreateContext(void **context, int32_t deviceId)
{
    if (pAclrtCreateContext_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtCreateContext_(context, deviceId);
}

Result AscendApiImpl::SetCurrentContext(void *context)
{
    if (pAclrtSetCurrentContext_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtSetCurrentContext_(context);
}

Result AscendApiImpl::DestroyContext(void *context)
{
    if (pAclrtDestroyContext_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtDestroyContext_(context);
}

Result AscendApiImpl::BinaryLoadFromFile(const char *binPath, void *options, void **binHandle)
{
    if (pAclrtBinaryLoadFromFile_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtBinaryLoadFromFile_(binPath, static_cast<aclrtBinaryLoadOptions *>(options),
                                     static_cast<aclrtBinHandle *>(binHandle));
}

Result AscendApiImpl::BinaryGetFunction(void *binHandle, const char *kernelName, void **funcHandle)
{
    if (pAclrtBinaryGetFunction_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtBinaryGetFunction_(static_cast<aclrtBinHandle>(binHandle), kernelName,
                                    static_cast<aclrtFuncHandle *>(funcHandle));
}

Result AscendApiImpl::LaunchKernelWithConfig(void *funcHandle, uint32_t blockDim, void *stream, void *cfg,
                                             void *argsHandle, void *reserved)
{
    if (pAclrtLaunchKernelWithConfig_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtLaunchKernelWithConfig_(static_cast<aclrtFuncHandle>(funcHandle), blockDim, stream,
                                         static_cast<aclrtLaunchKernelCfg *>(cfg),
                                         static_cast<aclrtArgsHandle>(argsHandle), reserved);
}

Result AscendApiImpl::LaunchKernelWithHostArgs(void *funcHandle, uint32_t blockDim, void *stream, void *cfg,
                                               void *hostArgs, size_t hostArgsSize, void *placeHolderArray,
                                               size_t placeHolderNum)
{
    if (pAclrtLaunchKernelWithHostArgs_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtLaunchKernelWithHostArgs_(static_cast<aclrtFuncHandle>(funcHandle), blockDim, stream,
                                           static_cast<aclrtLaunchKernelCfg *>(cfg), hostArgs, hostArgsSize,
                                           placeHolderArray, placeHolderNum);
}

Result AscendApiImpl::GetLastError(int32_t level)
{
    if (pAclrtGetLastError_ == nullptr) {
        BM_LOG_ERROR("aclrtGetLastError unavailable, level: " << level);
        return BM_DL_FUNCTION_FAILED;
    }
    return pAclrtGetLastError_(level);
}

Result AscendApiImpl::KernelArgsInit(void *funcHandle, void **argsHandle)
{
    if (pAclrtKernelArgsInit_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtKernelArgsInit_(static_cast<aclrtFuncHandle>(funcHandle), static_cast<aclrtArgsHandle *>(argsHandle));
}

Result AscendApiImpl::KernelArgsAppend(void *argsHandle, void *param, size_t paramSize, void **paramHandle)
{
    if (pAclrtKernelArgsAppend_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtKernelArgsAppend_(static_cast<aclrtArgsHandle>(argsHandle), param, paramSize,
                                   static_cast<aclrtParamHandle *>(paramHandle));
}

Result AscendApiImpl::KernelArgsFinalize(void *argsHandle)
{
    if (pAclrtKernelArgsFinalize_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtKernelArgsFinalize_(static_cast<aclrtArgsHandle>(argsHandle));
}

Result AscendApiImpl::Malloc(void **ptr, size_t size, uint32_t type)
{
    if (pAclrtMalloc_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtMalloc_(ptr, size, type);
}

Result AscendApiImpl::Free(void *ptr)
{
    if (pAclrtFree_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtFree_(ptr);
}

Result AscendApiImpl::MallocHost(void **ptr, size_t size)
{
    if (pAclrtMallocHost_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtMallocHost_(ptr, size);
}

Result AscendApiImpl::FreeHost(void *ptr)
{
    if (pAclrtFreeHost_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtFreeHost_(ptr);
}

Result AscendApiImpl::MallocPhysical(void **handle, size_t size, const void *prop, uint64_t flags)
{
    if (pAclrtMallocPhysical_ == nullptr)
    {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtMallocPhysical_(static_cast<aclrtDrvMemHandle *>(handle), size,
                                 static_cast<const aclrtPhysicalMemProp *>(prop), flags);
}

Result AscendApiImpl::FreePhysical(void *handle)
{
    if (pAclrtFreePhysical_ == nullptr)
    {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtFreePhysical_(static_cast<aclrtDrvMemHandle>(handle));
}

Result AscendApiImpl::ReserveMemAddress(void **virPtr, size_t size, size_t alignment, void *expectPtr, uint64_t flags)
{
    if (pAclrtReserveMemAddress_ == nullptr)
    {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtReserveMemAddress_(virPtr, size, alignment, expectPtr, flags);
}

Result AscendApiImpl::ReleaseMemAddress(void *virPtr)
{
    if (pAclrtReleaseMemAddress_ == nullptr)
    {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtReleaseMemAddress_(virPtr);
}

Result AscendApiImpl::MapMem(void *virPtr, size_t size, size_t offset, void *handle, uint64_t flags)
{
    if (pAclrtMapMem_ == nullptr)
    {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtMapMem_(virPtr, size, offset, static_cast<aclrtDrvMemHandle>(handle), flags);
}

Result AscendApiImpl::UnmapMem(void *virPtr)
{
    if (pAclrtUnmapMem_ == nullptr)
    {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtUnmapMem_(virPtr);
}

Result AscendApiImpl::MemSetAccess(void *virPtr, size_t size, void *desc, size_t count)
{
    if (pAclrtMemSetAccess_ == nullptr)
    {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtMemSetAccess_(virPtr, size, static_cast<aclrtMemAccessDesc *>(desc), count);
}

Result AscendApiImpl::MemGetAllocationGranularity(const void *prop, uint32_t option, size_t *granularity)
{
    if (pAclrtMemGetAllocationGranularity_ == nullptr)
    {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtMemGetAllocationGranularity_(static_cast<const aclrtPhysicalMemProp *>(prop), option, granularity);
}

Result AscendApiImpl::MemExportToShareableHandle(void *handle, uint32_t handleType, uint64_t flags,
                                                 uint64_t *shareableHandle)
{
    if (pAclrtMemExportToShareableHandle_ == nullptr)
    {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtMemExportToShareableHandle_(static_cast<aclrtDrvMemHandle>(handle),
                                             static_cast<aclrtMemHandleType>(handleType), flags, shareableHandle);
}

Result AscendApiImpl::MemImportFromShareableHandle(uint64_t shareableHandle, int32_t deviceId, void **handle)
{
    if (pAclrtMemImportFromShareableHandle_ == nullptr)
    {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtMemImportFromShareableHandle_(shareableHandle, deviceId, static_cast<aclrtDrvMemHandle *>(handle));
}

Result AscendApiImpl::Memcpy(void *dst, size_t destMax, const void *src, size_t count, uint32_t kind)
{
    if (pAclrtMemcpy_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtMemcpy_(dst, destMax, src, count, kind);
}

Result AscendApiImpl::MemcpyAsync(void *dst, size_t destMax, const void *src, size_t count, uint32_t kind, void *stream)
{
    if (pAclrtMemcpyAsync_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtMemcpyAsync_(dst, destMax, src, count, kind, stream);
}

Result AscendApiImpl::MemcpyAsyncWithoutCheckKind(void *dst, size_t destMax, const void *src, size_t count,
                                                  uint32_t kind, void *stream)
{
    if (pRtMemcpyAsync_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pRtMemcpyAsync_(dst, destMax, src, count, kind, stream);
}

Result AscendApiImpl::MemcpyBatch(void **dsts, size_t *destMax, void **srcs, size_t *sizes, size_t numBatches,
                                  void *attrs, size_t *attrsIndexes, size_t numAttrs, size_t *failIndex)
{
    if (pAclrtMemcpyBatch_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtMemcpyBatch_(dsts, destMax, srcs, sizes, numBatches, static_cast<aclrtMemcpyBatchAttr *>(attrs),
                              attrsIndexes, numAttrs, failIndex);
}

Result AscendApiImpl::Memset(void *dst, size_t destMax, int32_t value, size_t count)
{
    if (pAclrtMemset_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtMemset_(dst, destMax, value, count);
}

Result AscendApiImpl::IpcSetMemoryName(const void *ptr, uint64_t byteCount, char *name, uint32_t len)
{
    if (pRtIpcSetMemoryName_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pRtIpcSetMemoryName_(ptr, byteCount, name, len);
}

Result AscendApiImpl::IpcOpenMemory(void **ptr, const char *name)
{
    if (pRtIpcOpenMemory_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pRtIpcOpenMemory_(ptr, name);
}

Result AscendApiImpl::IpcCloseMemory(const void *ptr)
{
    if (pRtIpcCloseMemory_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pRtIpcCloseMemory_(ptr);
}

Result AscendApiImpl::IpcDestroyMemoryName(const char *name)
{
    if (pRtIpcDestroyMemoryName_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pRtIpcDestroyMemoryName_(name);
}

Result AscendApiImpl::IpcSetMemorySuperPodPid(const char *name, uint32_t sdid, int32_t *pid, int32_t num)
{
    if (pRtSetIpcMemorySuperPodPid_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pRtSetIpcMemorySuperPodPid_(name, sdid, pid, num);
}

Result AscendApiImpl::EnableP2P(uint32_t devIdDes, uint32_t phyIdSrc, uint32_t flag)
{
    if (pRtEnableP2P_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pRtEnableP2P_(devIdDes, phyIdSrc, flag);
}

Result AscendApiImpl::DisableP2P(uint32_t devIdDes, uint32_t phyIdSrc)
{
    if (pRtDisableP2P_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pRtDisableP2P_(devIdDes, phyIdSrc);
}

Result AscendApiImpl::DeviceEnablePeerAccess(int32_t peerDeviceId, uint32_t flags)
{
    if (pAclrtDeviceEnablePeerAccess_ == nullptr)
    {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtDeviceEnablePeerAccess_(peerDeviceId, flags);
}

Result AscendApiImpl::DeviceDisablePeerAccess(int32_t peerDeviceId, uint32_t flags)
{
    if (pAclrtDeviceDisablePeerAccess_ == nullptr)
    {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtDeviceDisablePeerAccess_(peerDeviceId, flags);
}

Result AscendApiImpl::GetP2PStatus(uint32_t devId, uint32_t peerDevId, uint32_t &status)
{
    if (pRtGetP2PStatus_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pRtGetP2PStatus_(devId, peerDevId, &status);
}

AscendSocType AscendApiImpl::GetSocName()
{
    if (pAclrtGetSocName_ == nullptr) {
        return ASCEND_UNKNOWN;
    }
    const char *socName = pAclrtGetSocName_();
    if (socName == nullptr) {
        return ASCEND_UNKNOWN;
    }
    const std::string name{socName};
    if (name.find("Ascend910B") != std::string::npos) {
        return ASCEND_910B;
    }
    if (name.find("Ascend910_93") != std::string::npos) {
        return ASCEND_910C;
    }
    if (name.find("Ascend910_95") != std::string::npos || name.find("Ascend950") != std::string::npos) {
        return ASCEND_950;
    }
    if (name.find("Ascend310P") != std::string::npos || name.find("Ascend_310P") != std::string::npos)
    {
        return ASCEND_310P;
    }
    return ASCEND_UNKNOWN;
}

Result AscendApiImpl::GetVersion(int32_t *major, int32_t *minor, int32_t *patch)
{
    if (pAclrtGetVersion_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtGetVersion_(major, minor, patch);
}

Result AscendApiImpl::GetSysVersionStr(char *pkgName, char *versionStr)
{
    if (pAclsysGetVersionStr_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclsysGetVersionStr_(pkgName, versionStr);
}

Result AscendApiImpl::GetPhyDevIdByLogicDevId(int32_t logicDevId, int32_t *phyDevId)
{
    if (pAclrtGetPhyDevIdByLogicDevId_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtGetPhyDevIdByLogicDevId_(logicDevId, phyDevId);
}

Result AscendApiImpl::GetLogicDevIdByPhyDevId(int32_t phyDevId, int32_t *logicDevId)
{
    if (pAclrtGetLogicDevIdByPhyDevId_ == nullptr)
    {
        return BM_UNDER_API_UNLOAD;
    }
    return pAclrtGetLogicDevIdByPhyDevId_(phyDevId, logicDevId);
}

Result AscendApiImpl::GetLogicDevIdByUserDevId(int32_t userDevId, int32_t *logicDevId)
{
    if (pRtGetLogicDevIdByUserDevId_ == nullptr) {
        return BM_UNDER_API_UNLOAD;
    }
    return pRtGetLogicDevIdByUserDevId_(userDevId, logicDevId);
}

} // namespace mf
} // namespace ock
