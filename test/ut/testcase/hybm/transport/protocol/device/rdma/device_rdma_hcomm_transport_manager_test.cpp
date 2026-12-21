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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include <gtest/gtest.h>
#include <mockcpp/mockcpp.hpp>

#define private   public
#define protected public
#include "device_rdma_hcomm_transport_manager.h"
#include "vendor/vendor_api.h"
#undef private
#undef protected

#define MOCKER_CPP(api, TT) MOCKCPP_NS::mockAPI(#api, reinterpret_cast<TT>(api))

using namespace ock::mf;

namespace {
static AscendApiImpl &AscendRtApi()
{
    return *static_cast<AscendApiImpl *>(VendorApi::Api());
}
} // namespace

using namespace ock::mf::transport;
using namespace ock::mf::transport::device;

// CompletionContext 是 DeviceRdmaHcommTransportManager 的私有嵌套类型，上面的
// #define private public 已放开访问；起个别名，用例里不用重复写全限定名。
using CompletionContext = DeviceRdmaHcommTransportManager::CompletionContext;

namespace {
const EndpointHandle MOCK_ENDPOINT = reinterpret_cast<EndpointHandle>(0xA001UL);
const HcommMemHandle MOCK_MEM_HANDLE = reinterpret_cast<HcommMemHandle>(0xA002UL);
constexpr uint64_t MOCK_LOCAL_ADDR = 0x100000UL;
constexpr uint64_t MOCK_SIZE = 0x1000UL;
constexpr ChannelHandle MOCK_CHANNEL = 0xA003UL;
constexpr ThreadHandle MOCK_THREAD = 0xA004UL;
constexpr uint32_t MOCK_PORT = 5000U;

// ── AscendApiImpl function pointer guard ──
// AscendApiImpl methods call through function pointers (pAclrtGetDevice_ etc).
// We set them directly (private→public makes them accessible).
struct AclFnGuard {
    aclrtGetDeviceFunc oldGetDevice{AscendRtApi().pAclrtGetDevice_};
    aclrtGetPhyDevIdByLogicDevIdFunc oldGetPhyDev{AscendRtApi().pAclrtGetPhyDevIdByLogicDevId_};
    rtGetDeviceInfoFunc oldGetDeviceInfo{AscendRtApi().pRtGetDeviceInfo_};
    aclrtGetVersionFunc oldGetVersion{AscendRtApi().pAclrtGetVersion_};
    aclrtMallocFunc oldMalloc{AscendRtApi().pAclrtMalloc_};
    aclrtFreeFunc oldFree{AscendRtApi().pAclrtFree_};
    aclrtMemcpyFunc oldMemcpy{AscendRtApi().pAclrtMemcpy_};
    aclrtDestroyStreamFunc oldDestroyStream{AscendRtApi().pAclrtDestroyStream_};
    aclrtCreateNotifyFunc oldCreateNotify{AscendRtApi().pAclrtCreateNotify_};
    aclrtGetNotifyIdFunc oldGetNotifyId{AscendRtApi().pAclrtGetNotifyId_};
    aclrtDestroyNotifyFunc oldDestroyNotify{AscendRtApi().pAclrtDestroyNotify_};
    aclrtWaitAndResetNotifyFunc oldWaitAndResetNotify{AscendRtApi().pAclrtWaitAndResetNotify_};

    ~AclFnGuard()
    {
        AscendRtApi().pAclrtGetDevice_ = oldGetDevice;
        AscendRtApi().pAclrtGetPhyDevIdByLogicDevId_ = oldGetPhyDev;
        AscendRtApi().pRtGetDeviceInfo_ = oldGetDeviceInfo;
        AscendRtApi().pAclrtGetVersion_ = oldGetVersion;
        AscendRtApi().pAclrtMalloc_ = oldMalloc;
        AscendRtApi().pAclrtFree_ = oldFree;
        AscendRtApi().pAclrtMemcpy_ = oldMemcpy;
        AscendRtApi().pAclrtDestroyStream_ = oldDestroyStream;
        AscendRtApi().pAclrtCreateNotify_ = oldCreateNotify;
        AscendRtApi().pAclrtGetNotifyId_ = oldGetNotifyId;
        AscendRtApi().pAclrtDestroyNotify_ = oldDestroyNotify;
        AscendRtApi().pAclrtWaitAndResetNotify_ = oldWaitAndResetNotify;
    }
};

// Default HCOMM mocks used by all DeviceRdmaHcommTransportManagerTest tests
int32_t StubHcommEndpointCreate(const EndpointDesc *, EndpointHandle *handle)
{
    *handle = reinterpret_cast<EndpointHandle>(0xA001UL);
    return 0;
}
int32_t StubHcommMemReg(EndpointHandle, const char *, const HcommCommMem *, HcommMemHandle *handle)
{
    *handle = reinterpret_cast<HcommMemHandle>(0xB001UL);
    return 0;
}
int32_t StubHcommMemUnreg(EndpointHandle, HcommMemHandle)
{
    return 0;
}
int32_t StubHcommMemExport(EndpointHandle, HcommMemHandle, void **desc, uint32_t *descLen)
{
    static uint8_t stubDesc[16]{};
    *desc = stubDesc;
    *descLen = sizeof(stubDesc);
    return 0;
}
int32_t StubHcommMemImport(EndpointHandle, const void *, uint32_t, HcommCommMem *outMem)
{
    outMem->type = COMM_MEM_TYPE_DEVICE;
    outMem->addr = reinterpret_cast<void *>(0xC001UL);
    outMem->size = 0x1000UL;
    return 0;
}
int32_t StubHcommMemUnimport(EndpointHandle, const void *, uint32_t)
{
    return 0;
}
int32_t StubHcommChannelCreate(EndpointHandle, CommEngine, HcommChannelDesc *, uint32_t, ChannelHandle *ch)
{
    *ch = 0xA003UL;
    return 0;
}
int32_t StubHcommChannelDestroy(const ChannelHandle *, uint32_t)
{
    return 0;
}
int32_t StubHcommChannelGetStatus(const ChannelHandle *, uint32_t, int32_t *status)
{
    *status = 0;
    return 0;
}
int32_t StubHcommThreadAlloc(CommEngine, uint32_t, const uint32_t *, ThreadHandle *thread)
{
    *thread = 0xA004UL;
    return 0;
}
int32_t StubHcommThreadFree(const ThreadHandle *, uint32_t)
{
    return 0;
}
int32_t StubHcommEndpointDestroy(EndpointHandle)
{
    return 0;
}

void SetupDefaultHcommMocks()
{
    DlHcommApi::gHcommEndpointCreate = StubHcommEndpointCreate;
    DlHcommApi::gHcommEndpointDestroy = StubHcommEndpointDestroy;
    DlHcommApi::gHcommMemReg = StubHcommMemReg;
    DlHcommApi::gHcommMemUnreg = StubHcommMemUnreg;
    DlHcommApi::gHcommMemExport = StubHcommMemExport;
    DlHcommApi::gHcommMemImport = StubHcommMemImport;
    DlHcommApi::gHcommMemUnimport = StubHcommMemUnimport;
    DlHcommApi::gHcommChannelCreate = StubHcommChannelCreate;
    DlHcommApi::gHcommChannelDestroy = StubHcommChannelDestroy;
    DlHcommApi::gHcommChannelGetStatus = StubHcommChannelGetStatus;
    DlHcommApi::gHcommThreadAlloc = StubHcommThreadAlloc;
    DlHcommApi::gHcommThreadFree = StubHcommThreadFree;
}

// ── Hcomm API function pointer guard (saves/restores all HCOMM state) ──
struct DlHcommApiFnGuard {
    bool oldLoaded{DlHcommApi::gLoaded};
    hcommEndpointCreateFunc oldEndpointCreate{DlHcommApi::gHcommEndpointCreate};
    hcommEndpointDestroyFunc oldEndpointDestroy{DlHcommApi::gHcommEndpointDestroy};
    hcommMemRegFunc oldMemReg{DlHcommApi::gHcommMemReg};
    hcommMemUnregFunc oldMemUnreg{DlHcommApi::gHcommMemUnreg};
    hcommMemExportFunc oldMemExport{DlHcommApi::gHcommMemExport};
    hcommMemImportFunc oldMemImport{DlHcommApi::gHcommMemImport};
    hcommMemUnimportFunc oldMemUnimport{DlHcommApi::gHcommMemUnimport};
    hcommChannelCreateFunc oldChannelCreate{DlHcommApi::gHcommChannelCreate};
    hcommChannelDestroyFunc oldChannelDestroy{DlHcommApi::gHcommChannelDestroy};
    hcommChannelGetStatusFunc oldChannelGetStatus{DlHcommApi::gHcommChannelGetStatus};
    hcommThreadAllocFunc oldThreadAlloc{DlHcommApi::gHcommThreadAlloc};
    hcommThreadFreeFunc oldThreadFree{DlHcommApi::gHcommThreadFree};
    hcommReadOnThreadFunc oldReadOnThread{DlHcommApi::gHcommReadOnThread};
    hcommWriteOnThreadFunc oldWriteOnThread{DlHcommApi::gHcommWriteOnThread};
    hcommBatchTransferOnThreadFunc oldBatchTransferOnThread{DlHcommApi::gHcommBatchTransferOnThread};
    hcommReadNbiOnThreadFunc oldReadNbiOnThread{DlHcommApi::gHcommReadNbiOnThread};
    hcommWriteNbiOnThreadFunc oldWriteNbiOnThread{DlHcommApi::gHcommWriteNbiOnThread};
    hcommChannelFenceOnThreadFunc oldChannelFenceOnThread{DlHcommApi::gHcommChannelFenceOnThread};

    ~DlHcommApiFnGuard()
    {
        DlHcommApi::gLoaded = oldLoaded;
        DlHcommApi::gHcommEndpointCreate = oldEndpointCreate;
        DlHcommApi::gHcommEndpointDestroy = oldEndpointDestroy;
        DlHcommApi::gHcommMemReg = oldMemReg;
        DlHcommApi::gHcommMemUnreg = oldMemUnreg;
        DlHcommApi::gHcommMemExport = oldMemExport;
        DlHcommApi::gHcommMemImport = oldMemImport;
        DlHcommApi::gHcommMemUnimport = oldMemUnimport;
        DlHcommApi::gHcommChannelCreate = oldChannelCreate;
        DlHcommApi::gHcommChannelDestroy = oldChannelDestroy;
        DlHcommApi::gHcommChannelGetStatus = oldChannelGetStatus;
        DlHcommApi::gHcommThreadAlloc = oldThreadAlloc;
        DlHcommApi::gHcommThreadFree = oldThreadFree;
        DlHcommApi::gHcommReadOnThread = oldReadOnThread;
        DlHcommApi::gHcommWriteOnThread = oldWriteOnThread;
        DlHcommApi::gHcommBatchTransferOnThread = oldBatchTransferOnThread;
        DlHcommApi::gHcommReadNbiOnThread = oldReadNbiOnThread;
        DlHcommApi::gHcommWriteNbiOnThread = oldWriteNbiOnThread;
        DlHcommApi::gHcommChannelFenceOnThread = oldChannelFenceOnThread;
    }
};

TransportOptions MakeOptions()
{
    TransportOptions opts{};
    opts.rankId = 0;
    opts.rankCount = 2; // 2
    opts.protocol = HYBM_DOP_TYPE_DEVICE_RDMA;
    opts.initialType = HYBM_TYPE_AICPU_INITIATE;
    opts.nic = "192.168.1.1:5000";
    return opts;
}

class DeviceRdmaHcommTransportManagerTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        SetupDlAclMocks();
        guard_ = std::make_unique<DlHcommApiFnGuard>();
        DlHcommApi::gLoaded = true; // bypass dlopen(libhcomm.so)
        SetupDefaultHcommMocks();
        // Set up fake EID file so BuildLocalEndpointDesc can find NPU IP
        SetupEidFile();
    }

    void TearDown() override
    {
        guard_.reset();
        aclGuard_.reset();
        TeardownEidFile();
        // RoCE channel 优先级相关的环境变量由各用例自行设置，这里统一清理，避免用例间串扰
        unsetenv("HCCL_RDMA_TC");
        unsetenv("HCCL_RDMA_SL");
        unsetenv("MF_DEVICE_RDMA_QOS");
    }

    void SetupEidFile()
    {
        // Pipe-based EID: no disk write, works everywhere /proc is mounted
        int pipeFds[2];
        if (pipe(pipeFds) == 0) {
            std::string content = "0:192.168.1.100\n";
            write(pipeFds[1], content.data(), content.size());
            close(pipeFds[1]);
            eidFdPath_ = "/proc/self/fd/" + std::to_string(pipeFds[0]);
            eidPipeRd_ = pipeFds[0];
            oldEidEnv_ = std::getenv("MF_DEVICE_URMA_EID_FILE");
            setenv("MF_DEVICE_URMA_EID_FILE", eidFdPath_.c_str(), 1);
        }
    }

    void TeardownEidFile()
    {
        if (eidPipeRd_ >= 0) {
            close(eidPipeRd_);
            eidPipeRd_ = -1;
        }
        if (oldEidEnv_) {
            setenv("MF_DEVICE_URMA_EID_FILE", oldEidEnv_, 1);
        } else {
            unsetenv("MF_DEVICE_URMA_EID_FILE");
        }
    }

    void SetupDlAclMocks()
    {
        aclGuard_ = std::make_unique<AclFnGuard>();

        AscendRtApi().pAclrtGetDevice_ = [](int32_t *deviceId) -> int32_t {
            *deviceId = 0;
            return 0;
        };
        AscendRtApi().pAclrtGetPhyDevIdByLogicDevId_ = [](int32_t, int32_t *phyId) -> int32_t {
            *phyId = 0;
            return 0;
        };
        AscendRtApi().pRtGetDeviceInfo_ = [](uint32_t, int32_t, int32_t infoType, int64_t *value) -> int32_t {
            if (infoType == INFO_TYPE_SDID || infoType == INFO_TYPE_SERVER_ID || infoType == INFO_TYPE_SUPER_POD_ID) {
                *value = 0;
            }
            return 0;
        };
        AscendRtApi().pAclrtGetVersion_ = [](int32_t *major, int32_t *minor, int32_t *patch) -> int32_t {
            *major = 9; // 9
            *minor = 1; // 1
            *patch = 0; // 0
            return 0;
        };
        AscendRtApi().pAclrtMalloc_ = [](void **ptr, size_t, uint32_t) -> int32_t {
            *ptr = reinterpret_cast<void *>(0xD001UL);
            return 0;
        };
        AscendRtApi().pAclrtMemcpy_ = [](void *, size_t, const void *, size_t, uint32_t) -> int32_t { return 0; };
        AscendRtApi().pAclrtFree_ = [](void *) -> int32_t { return 0; };
        AscendRtApi().pAclrtDestroyStream_ = [](void *) -> int32_t { return 0; };
        AscendRtApi().pAclrtCreateNotify_ = [](void **notify, uint64_t) -> int32_t {
            *notify = reinterpret_cast<void *>(0xE002UL);
            return 0;
        };
        AscendRtApi().pAclrtGetNotifyId_ = [](void *, uint32_t *notifyId) -> int32_t {
            *notifyId = 7U;
            return 0;
        };
        AscendRtApi().pAclrtDestroyNotify_ = [](void *) -> int32_t { return 0; };
        AscendRtApi().pAclrtWaitAndResetNotify_ = [](void *, void *, uint32_t) -> int32_t { return 0; };
    }

    std::unique_ptr<AclFnGuard> aclGuard_;
    std::unique_ptr<DlHcommApiFnGuard> guard_;
    int eidPipeRd_{-1};
    std::string eidFdPath_{};
    const char *oldEidEnv_{nullptr};
};

inline std::shared_ptr<DeviceRdmaHcommTransportManager> CreateHcommMgr()
{
    auto mgr = std::make_shared<DeviceRdmaHcommTransportManager>();
    mgr->deviceFuncHandles_.batchTransfer = reinterpret_cast<aclrtFuncHandle>(0x1001UL);
    return mgr;
}

bool gEndpointDestroyed = false;
int32_t StubEndpointDestroy(EndpointHandle)
{
    gEndpointDestroyed = true;
    return 0;
}

} // namespace

TEST_F(DeviceRdmaHcommTransportManagerTest, OpenDevice_Success)
{
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };

    auto mgr = CreateHcommMgr();
    auto opts = MakeOptions();
    auto ret = mgr->OpenDevice(opts);
    ASSERT_EQ(ret, BM_OK);
    ASSERT_EQ(mgr->localEndpoint_, MOCK_ENDPOINT);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, OpenDevice_A5HostRocePathUsesGetifaddrs)
{
    // A5(950)：hostRocePath_ = true，BuildLocalEndpointDesc 先按 ens<phyId/2>f<phyId%2>
    // 命名规则用 getifaddrs 取 device 网口 IP（取不到再走 EID 兜底）。
    MOCKER_CPP(&ock::mf::AscendApiImpl::GetSocName, ock::mf::AscendSocType(*)(ock::mf::AscendApiImpl *))
        .stubs()
        .will(returnValue(ock::mf::AscendSocType::ASCEND_950));
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };

    auto mgr = CreateHcommMgr();
    auto opts = MakeOptions();
    auto ret = mgr->OpenDevice(opts);
    ASSERT_EQ(ret, BM_OK);
    ASSERT_TRUE(mgr->hostRocePath_);
    ASSERT_EQ(mgr->localEndpoint_, MOCK_ENDPOINT);

    GlobalMockObject::verify();
    GlobalMockObject::reset();
}

TEST_F(DeviceRdmaHcommTransportManagerTest, OpenDevice_Fail_EndpointCreate)
{
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *) -> int32_t { return -1; };

    auto mgr = CreateHcommMgr();
    auto ret = mgr->OpenDevice(MakeOptions());
    ASSERT_EQ(ret, BM_DL_FUNCTION_FAILED);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, RegisterAndUnregisterMemory)
{
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };
    DlHcommApi::gHcommMemReg = [](EndpointHandle, const char *, const HcommCommMem *,
                                  HcommMemHandle *handle) -> int32_t {
        *handle = MOCK_MEM_HANDLE;
        return 0;
    };
    DlHcommApi::gHcommMemUnreg = [](EndpointHandle, HcommMemHandle) -> int32_t { return 0; };

    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);

    TransportMemoryRegion mr{};
    mr.addr = MOCK_LOCAL_ADDR;
    mr.size = MOCK_SIZE;
    mr.flags = REG_MR_FLAG_HBM;

    auto ret = mgr->RegisterMemoryRegion(mr);
    ASSERT_EQ(ret, BM_OK);

    ret = mgr->UnregisterMemoryRegion(MOCK_LOCAL_ADDR);
    ASSERT_EQ(ret, BM_OK);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, GetPrivateData)
{
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };

    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);

    auto priv = mgr->GetPrivateData();
    RdmaHcommPrivateData parsed{};
    std::memcpy(&parsed, priv.key.ByteData(), sizeof(parsed));
    ASSERT_EQ(parsed.magic, RDMA_HCOMM_PRIVATE_DATA_MAGIC);
    ASSERT_EQ(parsed.version, RDMA_HCOMM_PRIVATE_DATA_VERSION);
    ASSERT_EQ(parsed.protocol, COMM_PROTOCOL_ROCE);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, CloseDevice)
{
    gEndpointDestroyed = false;
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };
    DlHcommApi::gHcommEndpointDestroy = StubEndpointDestroy;

    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);
    auto ret = mgr->CloseDevice();
    ASSERT_EQ(ret, BM_OK);
    ASSERT_TRUE(gEndpointDestroyed);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, CloseDevice_WithResources)
{
    gEndpointDestroyed = false;
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };
    DlHcommApi::gHcommEndpointDestroy = StubEndpointDestroy;
    DlHcommApi::gHcommMemReg = [](EndpointHandle, const char *, const HcommCommMem *,
                                  HcommMemHandle *handle) -> int32_t {
        *handle = reinterpret_cast<HcommMemHandle>(0xB002UL);
        return 0;
    };
    DlHcommApi::gHcommMemUnreg = [](EndpointHandle, HcommMemHandle) -> int32_t { return 0; };

    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);

    TransportMemoryRegion mr{};
    mr.addr = MOCK_LOCAL_ADDR;
    mr.size = MOCK_SIZE;
    mr.flags = REG_MR_FLAG_HBM;
    ASSERT_EQ(mgr->RegisterMemoryRegion(mr), BM_OK);

    auto ctx = std::make_shared<DeviceRdmaHcommTransportManager::CompletionContext>();
    ctx->notify = reinterpret_cast<void *>(0xE002UL);
    ctx->notifyId = 42U;
    ctx->notifyAddr = 0x3000UL;
    ctx->notifyLen = 0x100UL;
    ctx->notifyHcommHandle = reinterpret_cast<HcommMemHandle>(0xB003UL);
    ctx->stream = reinterpret_cast<void *>(0xE001UL);
    ctx->pendingTransfers.emplace_back();
    ctx->pendingTransfers.back().rankId = 1;
    mgr->registry_.push_back(ctx);

    auto ret = mgr->CloseDevice();
    ASSERT_EQ(ret, BM_OK);
    ASSERT_TRUE(gEndpointDestroyed);
    ASSERT_TRUE(mgr->registry_.empty());
    ASSERT_TRUE(mgr->localRegistrations_.empty());
}

TEST_F(DeviceRdmaHcommTransportManagerTest, OpenDevice_RejectInvalidOptions)
{
    auto mgr = CreateHcommMgr();
    auto opts = MakeOptions();
    opts.rankCount = 0; // 0
    auto ret = mgr->OpenDevice(opts);
    ASSERT_EQ(ret, BM_INVALID_PARAM);

    opts.rankCount = 2; // 2
    opts.rankId = 5;    // 5
    ret = mgr->OpenDevice(opts);
    ASSERT_EQ(ret, BM_INVALID_PARAM);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, ConvertGvaToDva_UnregisteredAddr)
{
    auto mgr = CreateHcommMgr();
    uint64_t dva = mgr->ConvertGvaToDva(0xDEAD0000UL);
    ASSERT_EQ(dva, 0xDEAD0000UL);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, ImportPeerMems_EmptyKeys)
{
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };
    DlHcommApi::gHcommEndpointDestroy = [](EndpointHandle) -> int32_t { return 0; };

    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);

    auto ret = mgr->ImportPeerMems(1, {});
    ASSERT_EQ(ret, BM_OK);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, ImportPeerMems_MultipleRegionsKeepAllMappings)
{
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };
    DlHcommApi::gHcommEndpointDestroy = [](EndpointHandle) -> int32_t { return 0; };
    // Return a DVA derived from the descriptor marker so the two regions differ.
    DlHcommApi::gHcommMemImport = [](EndpointHandle, const void *desc, uint32_t, HcommCommMem *outMem) -> int32_t {
        const uint64_t marker = *static_cast<const uint64_t *>(desc);
        outMem->type = COMM_MEM_TYPE_DEVICE;
        outMem->addr = reinterpret_cast<void *>(0x2000UL + marker);
        outMem->size = 0x1000UL;
        return 0;
    };

    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);

    auto MakeKey = [](uint64_t descMarker, uint64_t gvaBase) {
        TransportMemoryKey key{};
        key.ResizeWords(TRANS_KEY_DEV_SLOT2 + KEY_SIZE);
        key.keys[0] = descMarker;
        auto &meta = HcommKeyMetaAt(key);
        meta.addr = 0x5000UL;
        meta.size = 0x1000UL;
        meta.descLen = sizeof(uint64_t);
        meta.gvaBase = gvaBase;
        return key;
    };
    const uint64_t dramGva = 0x1000a0000000000UL;
    const uint64_t hbmGva = 0x100000000000000UL;
    const TransportMemoryKey dramKey = MakeKey(0x10UL, dramGva);
    const TransportMemoryKey hbmKey = MakeKey(0x20UL, hbmGva);

    ASSERT_EQ(mgr->ImportPeerMems(1, {dramKey, hbmKey}), BM_OK);
    auto &state = mgr->remoteRanks_[1];
    ASSERT_EQ(state.peerMemRanges.size(), 2U);

    // Both regions must stay addressable regardless of import order.
    ASSERT_EQ(mgr->ConvertRemoteGvaToDva(state, dramGva + 0x100UL), 0x2010UL + 0x100UL);
    ASSERT_EQ(mgr->ConvertRemoteGvaToDva(state, hbmGva + 0x200UL), 0x2020UL + 0x200UL);

    // Re-import (e.g. UpdateRankOptions) must not duplicate the ranges.
    ASSERT_EQ(mgr->ImportPeerMems(1, {dramKey, hbmKey}), BM_OK);
    ASSERT_EQ(state.peerMemRanges.size(), 2U);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, ExpandRemoteIo_SplitsAtPeerRegionBoundary)
{
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };
    DlHcommApi::gHcommEndpointDestroy = [](EndpointHandle) -> int32_t { return 0; };
    DlHcommApi::gHcommMemImport = [](EndpointHandle, const void *desc, uint32_t, HcommCommMem *outMem) -> int32_t {
        const uint64_t marker = *static_cast<const uint64_t *>(desc);
        outMem->type = COMM_MEM_TYPE_DEVICE;
        outMem->addr = reinterpret_cast<void *>(0x2000UL + marker);
        outMem->size = 0x1000UL;
        return 0;
    };

    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);

    auto MakeKey = [](uint64_t descMarker, uint64_t gvaBase) {
        TransportMemoryKey key{};
        key.ResizeWords(TRANS_KEY_DEV_SLOT2 + KEY_SIZE);
        key.keys[0] = descMarker;
        auto &meta = HcommKeyMetaAt(key);
        meta.addr = 0x5000UL;
        meta.size = 0x1000UL;
        meta.descLen = sizeof(uint64_t);
        meta.gvaBase = gvaBase;
        return key;
    };
    // Two slices contiguous in GVA but mapped to non-contiguous DVAs.
    const uint64_t slice0Gva = 0x1000a0000000000UL;
    const uint64_t slice1Gva = slice0Gva + 0x1000UL;
    ASSERT_EQ(mgr->ImportPeerMems(1, {MakeKey(0x10UL, slice0Gva), MakeKey(0x20UL, slice1Gva)}), BM_OK);
    auto &state = mgr->remoteRanks_[1];

    // One request starts in slice0 and crosses into slice1.
    std::vector<uint64_t> localVec;
    std::vector<uint64_t> remoteVec;
    std::vector<uint64_t> sizeVec;
    const uint64_t lGva = 0x5000UL;
    ASSERT_EQ(mgr->ExpandRemoteIoSegments(state, lGva, slice0Gva + 0x800UL, 0x1000UL, localVec, remoteVec, sizeVec),
              BM_OK);
    ASSERT_EQ(sizeVec.size(), 2U);
    ASSERT_EQ(sizeVec[0], 0x800UL);
    ASSERT_EQ(sizeVec[1], 0x800UL);
    ASSERT_EQ(remoteVec[0], 0x2010UL + 0x800UL);
    ASSERT_EQ(remoteVec[1], 0x2020UL);
    ASSERT_EQ(localVec[0], lGva);
    ASSERT_EQ(localVec[1], lGva + 0x800UL);

    // A request fully inside one slice stays a single segment.
    localVec.clear();
    remoteVec.clear();
    sizeVec.clear();
    ASSERT_EQ(mgr->ExpandRemoteIoSegments(state, lGva, slice1Gva, 0x1000UL, localVec, remoteVec, sizeVec), BM_OK);
    ASSERT_EQ(sizeVec.size(), 1U);
    ASSERT_EQ(remoteVec[0], 0x2020UL);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, EnsureContextInit_CreatesNotifyWithId)
{
    auto mgr = CreateHcommMgr();
    CompletionContext ctx{};

    ASSERT_EQ(mgr->EnsureContextInitLocked(ctx), BM_OK);
    ASSERT_TRUE(ctx.initialized);
    ASSERT_NE(ctx.notify, nullptr);
    // host 侧 AclrtWaitAndResetNotify 依赖该 id，必须真的从设备侧取到
    ASSERT_EQ(ctx.notifyId, 7U);

    // 重复调用不应重建 notify（否则会泄漏，且 host 侧等待会换到另一个 id 上）
    const auto notifyBefore = ctx.notify;
    ASSERT_EQ(mgr->EnsureContextInitLocked(ctx), BM_OK);
    ASSERT_EQ(ctx.notify, notifyBefore);
    ASSERT_EQ(ctx.notifyId, 7U);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, EnsureContextInit_GetNotifyIdFails)
{
    AscendRtApi().pAclrtGetNotifyId_ = [](void *, uint32_t *) -> int32_t { return -1; };

    auto mgr = CreateHcommMgr();
    CompletionContext ctx{};

    ASSERT_NE(mgr->EnsureContextInitLocked(ctx), BM_OK);
    ASSERT_FALSE(ctx.initialized);
    ASSERT_EQ(ctx.notify, nullptr);
    ASSERT_EQ(ctx.notifyId, 0U);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, ReadWriteAsync_NotOpened_Fails)
{
    auto mgr = CreateHcommMgr();
    constexpr uint64_t SZ = 1024;
    ASSERT_EQ(mgr->ReadRemoteAsync(0, 0, 0, SZ), BM_NOT_CONNECTED);
    ASSERT_EQ(mgr->WriteRemoteAsync(0, 0, 0, SZ), BM_NOT_CONNECTED);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, UnregisterMemoryUnknownAddr)
{
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };
    DlHcommApi::gHcommEndpointDestroy = [](EndpointHandle) -> int32_t { return 0; };

    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);

    auto ret = mgr->UnregisterMemoryRegion(0xCAFE0000UL);
    ASSERT_EQ(ret, BM_OK);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, RemoteIoZeroSizeReturnsOk)
{
    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->ReadRemoteAsync(1, 0x1000, 0x2000, 0), BM_OK);
    ASSERT_EQ(mgr->WriteRemoteAsync(1, 0x1000, 0x2000, 0), BM_OK);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, QueryMemoryKeyBeforeRegister)
{
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };
    DlHcommApi::gHcommEndpointDestroy = [](EndpointHandle) -> int32_t { return 0; };

    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);

    TransportMemoryKey key{};
    auto ret = mgr->QueryMemoryKey(0xCAFE0000UL, key);
    ASSERT_NE(ret, BM_OK);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, CloseDeviceWithoutOpen)
{
    auto mgr = CreateHcommMgr();
    auto ret = mgr->CloseDevice();
    ASSERT_EQ(ret, BM_OK);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, GetPrivateDataWithoutOpen)
{
    auto mgr = CreateHcommMgr();
    auto ret = mgr->GetPrivateData();
    ASSERT_TRUE(ret.key.keys.empty());
}

TEST_F(DeviceRdmaHcommTransportManagerTest, RegisterMemoryDramFallback)
{
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };
    DlHcommApi::gHcommMemReg = [](EndpointHandle, const char *, const HcommCommMem *,
                                  HcommMemHandle *handle) -> int32_t {
        *handle = MOCK_MEM_HANDLE;
        return 0;
    };
    DlHcommApi::gHcommMemUnreg = [](EndpointHandle, HcommMemHandle) -> int32_t { return 0; };

    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);

    // DRAM flag - should try DVA mapping, fallback to HVA if no DVA available
    // MOCK_LOCAL_ADDR = 0x100000, no DVA mapping exists in mock → should use HVA
    TransportMemoryRegion mr{};
    mr.addr = MOCK_LOCAL_ADDR;
    mr.size = MOCK_SIZE;
    mr.flags = REG_MR_FLAG_DRAM;
    auto ret = mgr->RegisterMemoryRegion(mr);
    ASSERT_EQ(ret, BM_OK);

    ret = mgr->UnregisterMemoryRegion(MOCK_LOCAL_ADDR);
    ASSERT_EQ(ret, BM_OK);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, RegisterEndpointWithHbm)
{
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };
    DlHcommApi::gHcommMemReg = [](EndpointHandle, const char *, const HcommCommMem *,
                                  HcommMemHandle *handle) -> int32_t {
        *handle = reinterpret_cast<HcommMemHandle>(0xB002UL);
        return 0;
    };
    DlHcommApi::gHcommMemUnreg = [](EndpointHandle, HcommMemHandle) -> int32_t { return 0; };

    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);

    // HBM memory type → should register on HBM address directly
    TransportMemoryRegion mr{};
    mr.addr = 0x2000000000UL;
    mr.size = 0x100000UL;
    mr.flags = REG_MR_FLAG_HBM;
    auto ret = mgr->RegisterMemoryRegion(mr);
    ASSERT_EQ(ret, BM_OK);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, RegisterMemoryRegionZeroSize)
{
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };

    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);

    TransportMemoryRegion mr{};
    mr.addr = MOCK_LOCAL_ADDR;
    mr.size = 0;
    mr.flags = REG_MR_FLAG_HBM;
    auto ret = mgr->RegisterMemoryRegion(mr);
    ASSERT_NE(ret, BM_OK);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, OpenDeviceCreatesDevStreamAndNotify)
{
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };
    DlHcommApi::gHcommEndpointDestroy = [](EndpointHandle) -> int32_t { return 0; };

    auto mgr = CreateHcommMgr();
    auto ret = mgr->OpenDevice(MakeOptions());
    ASSERT_EQ(ret, BM_OK);
    // OpenDevice should create kernel stream, transfer flag buffer, and generate
    ASSERT_NE(mgr->openGeneration_, nullptr);
    ASSERT_EQ(mgr->openGeneration_->id, 1U);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, RegisterAndQueryMemoryHbm)
{
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };
    DlHcommApi::gHcommMemReg = [](EndpointHandle, const char *, const HcommCommMem *,
                                  HcommMemHandle *handle) -> int32_t {
        *handle = MOCK_MEM_HANDLE;
        return 0;
    };
    DlHcommApi::gHcommMemUnreg = [](EndpointHandle, HcommMemHandle) -> int32_t { return 0; };

    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);

    TransportMemoryRegion mr{};
    mr.addr = MOCK_LOCAL_ADDR;
    mr.size = MOCK_SIZE;
    mr.flags = REG_MR_FLAG_HBM;
    ASSERT_EQ(mgr->RegisterMemoryRegion(mr), BM_OK);

    auto &registration = mgr->localRegistrations_[MOCK_LOCAL_ADDR];
    ASSERT_NE(registration.handle, nullptr);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, SynchronizeRankNoState)
{
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };
    DlHcommApi::gHcommEndpointDestroy = [](EndpointHandle) -> int32_t { return 0; };

    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);

    auto ret = mgr->Synchronize(99);
    ASSERT_EQ(ret, BM_NOT_CONNECTED);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, RemoteIoOnlyWithSizeZero)
{
    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->ReadRemoteAsync(1, 0x1000, 0x2000, 0), BM_OK);
    ASSERT_EQ(mgr->WriteRemoteAsync(1, 0x1000, 0x2000, 0), BM_OK);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, OpenDeviceAclrtGetVersionFails)
{
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };
    DlHcommApi::gHcommEndpointDestroy = [](EndpointHandle) -> int32_t { return 0; };
    // AclrtGetVersion returns error → OpenDevice should still succeed (native fallback)
    AscendRtApi().pAclrtGetVersion_ = [](int32_t *, int32_t *, int32_t *) -> int32_t { return -1; };

    auto mgr = CreateHcommMgr();
    auto opts = MakeOptions();
    opts.protocol = HYBM_DOP_TYPE_DEVICE_RDMA;
    auto ret = mgr->OpenDevice(opts);
    ASSERT_EQ(ret, BM_OK);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, CloseDeviceTwice)
{
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };
    DlHcommApi::gHcommEndpointDestroy = [](EndpointHandle) -> int32_t { return 0; };

    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);
    ASSERT_EQ(mgr->CloseDevice(), BM_OK);
    ASSERT_EQ(mgr->CloseDevice(), BM_OK);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, OpenDeviceNullProtocol)
{
    auto mgr = CreateHcommMgr();
    auto opts = MakeOptions();
    opts.protocol = 0;
    auto ret = mgr->OpenDevice(opts);
    ASSERT_EQ(ret, BM_OK);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, ReadWrite_NotConnected)
{
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };
    DlHcommApi::gHcommEndpointDestroy = [](EndpointHandle) -> int32_t { return 0; };

    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);
    constexpr uint64_t SZ = 1024;

    ASSERT_EQ(mgr->ReadRemote(1, 0x1000, 0x2000, SZ), BM_NOT_CONNECTED);
    ASSERT_EQ(mgr->WriteRemote(1, 0x1000, 0x2000, SZ), BM_NOT_CONNECTED);
    ASSERT_EQ(mgr->ReadRemoteAsync(1, 0x1000, 0x2000, SZ), BM_NOT_CONNECTED);
    ASSERT_EQ(mgr->WriteRemoteAsync(1, 0x1000, 0x2000, SZ), BM_NOT_CONNECTED);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, QueryHasRegisteredEmpty)
{
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };
    DlHcommApi::gHcommEndpointDestroy = [](EndpointHandle) -> int32_t { return 0; };

    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);

    bool hasReg = mgr->QueryHasRegistered(0x1000, 0x100);
    ASSERT_FALSE(hasReg);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, UpdateMemoryKey)
{
    auto mgr = CreateHcommMgr();
    TransportMemoryKey key{};
    void *newAddr = reinterpret_cast<void *>(0x12345678UL);
    mgr->UpdateMemoryKey(key, newAddr);
    auto &meta = HcommKeyMetaAt(key);
    ASSERT_EQ(meta.addr, 0x12345678UL);
    // gvaBase shares its origin with addr and must be rewritten together; otherwise the offset base of
    // ConvertRemoteGvaToDva (rGva - peerGva)
    // would stay on the owner GVA obtained by QueryMemoryKey's reverse HVA lookup, which does not share
    // its origin with the data-plane address.
    ASSERT_EQ(meta.gvaBase, 0x12345678UL);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, UpdateMemoryKeyNullAddr)
{
    auto mgr = CreateHcommMgr();
    TransportMemoryKey key{};
    key.ResizeWords(TRANS_KEY_DEV_SLOT2 + KEY_SIZE);
    HcommKeyMetaAt(key).gvaBase = 0xABCDUL;
    mgr->UpdateMemoryKey(key, nullptr);
    ASSERT_EQ(HcommKeyMetaAt(key).addr, 0UL);
    ASSERT_EQ(HcommKeyMetaAt(key).gvaBase, 0xABCDUL);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, GetPrivateDataAfterOpen)
{
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };
    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);

    auto priv = mgr->GetPrivateData();
    auto *parsed = reinterpret_cast<const RdmaHcommPrivateData *>(priv.key.ByteData());
    ASSERT_EQ(parsed->magic, RDMA_HCOMM_PRIVATE_DATA_MAGIC);
    ASSERT_EQ(parsed->version, RDMA_HCOMM_PRIVATE_DATA_VERSION);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, OpenDeviceTransferFlagBuffer)
{
    DlHcommApi::gHcommEndpointCreate = [](const EndpointDesc *, EndpointHandle *handle) -> int32_t {
        *handle = MOCK_ENDPOINT;
        return 0;
    };
    DlHcommApi::gHcommEndpointDestroy = [](EndpointHandle) -> int32_t { return 0; };
    DlHcommApi::gHcommMemReg = [](EndpointHandle, const char *, const HcommCommMem *,
                                  HcommMemHandle *handle) -> int32_t {
        *handle = reinterpret_cast<HcommMemHandle>(0xB002UL);
        return 0;
    };

    auto mgr = CreateHcommMgr();
    auto ret = mgr->OpenDevice(MakeOptions());
    ASSERT_EQ(ret, BM_OK);
    // openGeneration_ should be valid after OpenDevice success
    ASSERT_NE(mgr->openGeneration_, nullptr);
}

TEST_F(DeviceRdmaHcommTransportManagerTest, ConvertGvaToDva_KnownAddr)
{
    auto mgr = CreateHcommMgr();
    uint64_t result = mgr->ConvertGvaToDva(0xABCD0000UL);
    ASSERT_EQ(result, 0xABCD0000UL);
}

// ── RoCE channel 的 QoS / TC / SL 环境变量 ──

namespace {
HcommChannelDesc gLastChannelDesc{};
bool gLastChannelDescValid = false;

int32_t CaptureChannelDescCreate(EndpointHandle, CommEngine, HcommChannelDesc *desc, uint32_t, ChannelHandle *ch)
{
    if (desc != nullptr) {
        gLastChannelDesc = *desc;
        gLastChannelDescValid = true;
    }
    *ch = MOCK_CHANNEL;
    return 0;
}

// 三个变量分别传 nullptr 表示 unsetenv
void SetChannelQosEnv(const char *tc, const char *sl, const char *qos)
{
    if (tc != nullptr) {
        setenv("HCCL_RDMA_TC", tc, 1);
    } else {
        unsetenv("HCCL_RDMA_TC");
    }
    if (sl != nullptr) {
        setenv("HCCL_RDMA_SL", sl, 1);
    } else {
        unsetenv("HCCL_RDMA_SL");
    }
    if (qos != nullptr) {
        setenv("MF_DEVICE_RDMA_QOS", qos, 1);
    } else {
        unsetenv("MF_DEVICE_RDMA_QOS");
    }
}

int32_t StubEndpointCreateForQos(const EndpointDesc *, EndpointHandle *handle)
{
    *handle = MOCK_ENDPOINT;
    return 0;
}

RdmaHcommPeerPrivateInfo MakePeerPrivateInfoForQos()
{
    RdmaHcommPeerPrivateInfo info{};
    info.devPhyId = 0U;
    info.sdid = 0U;
    info.listenPort = MOCK_PORT;
    return info;
}
} // namespace

// A2(910B)：HCOMM 不做 qos 映射，tc/sl 由环境变量决定，qos 显式 unset
TEST_F(DeviceRdmaHcommTransportManagerTest, ChannelQos_A2DevicePathUsesTcSlEnv)
{
    SetChannelQosEnv("160", "2", "4");
    gLastChannelDescValid = false;
    DlHcommApi::gHcommEndpointCreate = StubEndpointCreateForQos;
    DlHcommApi::gHcommChannelCreate = CaptureChannelDescCreate;

    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);
    ASSERT_FALSE(mgr->hostRocePath_);
    EXPECT_EQ(mgr->channelTc_, 160U);
    EXPECT_EQ(mgr->channelSl_, 2U);
    EXPECT_EQ(mgr->channelQos_, 4U);

    auto peer = MakePeerPrivateInfoForQos();
    ASSERT_EQ(mgr->CreatePeerResources(1U, peer), BM_OK);
    ASSERT_TRUE(gLastChannelDescValid);
    EXPECT_EQ(gLastChannelDesc.qos, 0xFFFFFFFFU);
    EXPECT_EQ(gLastChannelDesc.roceAttr.tc, 160U);
    EXPECT_EQ(gLastChannelDesc.roceAttr.sl, 2U);
}

// A5(950)：qos 已配置时优先，desc 里透传 qos（tc/sl 同时写入，但会被 HCOMM 覆盖）
TEST_F(DeviceRdmaHcommTransportManagerTest, ChannelQos_A5HostPathQosTakesPrecedence)
{
    SetChannelQosEnv("160", "2", "4");
    gLastChannelDescValid = false;
    MOCKER_CPP(&ock::mf::AscendApiImpl::GetSocName, ock::mf::AscendSocType(*)(ock::mf::AscendApiImpl *))
        .stubs()
        .will(returnValue(ock::mf::AscendSocType::ASCEND_950));
    DlHcommApi::gHcommEndpointCreate = StubEndpointCreateForQos;
    DlHcommApi::gHcommChannelCreate = CaptureChannelDescCreate;

    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);
    ASSERT_TRUE(mgr->hostRocePath_);

    auto peer = MakePeerPrivateInfoForQos();
    ASSERT_EQ(mgr->CreatePeerResources(1U, peer), BM_OK);
    ASSERT_TRUE(gLastChannelDescValid);
    EXPECT_EQ(gLastChannelDesc.qos, 4U);
    // qos 生效时不再读 tc/sl 环境变量，desc 里填默认值占位（最终由 HCOMM 按 qos 覆盖）
    EXPECT_EQ(gLastChannelDesc.roceAttr.tc, 132U);
    EXPECT_EQ(gLastChannelDesc.roceAttr.sl, 4U);

    GlobalMockObject::verify();
    GlobalMockObject::reset();
}

// A5(950)：未配置 qos 时回退 tc/sl
TEST_F(DeviceRdmaHcommTransportManagerTest, ChannelQos_A5HostPathWithoutQosUsesTcSl)
{
    SetChannelQosEnv("160", "2", nullptr);
    gLastChannelDescValid = false;
    MOCKER_CPP(&ock::mf::AscendApiImpl::GetSocName, ock::mf::AscendSocType(*)(ock::mf::AscendApiImpl *))
        .stubs()
        .will(returnValue(ock::mf::AscendSocType::ASCEND_950));
    DlHcommApi::gHcommEndpointCreate = StubEndpointCreateForQos;
    DlHcommApi::gHcommChannelCreate = CaptureChannelDescCreate;

    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);
    ASSERT_TRUE(mgr->hostRocePath_);
    EXPECT_EQ(mgr->channelQos_, 0xFFFFFFFFU);

    auto peer = MakePeerPrivateInfoForQos();
    ASSERT_EQ(mgr->CreatePeerResources(1U, peer), BM_OK);
    ASSERT_TRUE(gLastChannelDescValid);
    EXPECT_EQ(gLastChannelDesc.qos, 0xFFFFFFFFU);
    EXPECT_EQ(gLastChannelDesc.roceAttr.tc, 160U);
    EXPECT_EQ(gLastChannelDesc.roceAttr.sl, 2U);

    GlobalMockObject::verify();
    GlobalMockObject::reset();
}

// 非法值（qos>7、tc 非 4 的倍数、sl>7）一律告警并回退默认值
TEST_F(DeviceRdmaHcommTransportManagerTest, ChannelQos_InvalidValuesFallBackToDefaults)
{
    SetChannelQosEnv("999", "9", "9");
    DlHcommApi::gHcommEndpointCreate = StubEndpointCreateForQos;

    auto mgr = CreateHcommMgr();
    ASSERT_EQ(mgr->OpenDevice(MakeOptions()), BM_OK);
    EXPECT_EQ(mgr->channelTc_, 132U);
    EXPECT_EQ(mgr->channelSl_, 4U);
    EXPECT_EQ(mgr->channelQos_, 0xFFFFFFFFU);
}

namespace {
constexpr size_t kProbeSegments = 32;
constexpr size_t kProbeWrPerBatch = 1;
constexpr size_t kProbeEventsPerBatch = 2U * kProbeSegments;

struct BatchLockProbe {
    std::mutex mutex;
    std::vector<std::pair<std::thread::id, int>> events; // 0: nbi submit, 1: channel fence
    std::vector<int> unfenced{0, 0, 0, 0};
    int maxUnfenced{0};
    std::atomic<uint64_t> writeCount{0};
    std::atomic<bool> firstSubmitted{false};
    std::atomic<bool> gapObserved{false};
};

BatchLockProbe *gBatchLockProbe = nullptr;

size_t ProbeChannelIndex(ChannelHandle channel)
{
    return static_cast<size_t>(reinterpret_cast<uintptr_t>(channel) & 0x3UL);
}

int32_t ProbeWriteNbi(ThreadHandle, ChannelHandle channel, void *, const void *, uint64_t)
{
    auto *probe = gBatchLockProbe;
    const auto idx = ProbeChannelIndex(channel);
    {
        std::lock_guard<std::mutex> lock(probe->mutex);
        probe->events.emplace_back(std::this_thread::get_id(), 0);
        probe->unfenced[idx]++;
        probe->maxUnfenced = std::max(probe->maxUnfenced, probe->unfenced[idx]);
    }
    if (probe->writeCount.fetch_add(1) == 0) {
        probe->firstSubmitted.store(true);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    } else {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return 0;
}

int32_t ProbeReadNbi(ThreadHandle thread, ChannelHandle channel, void *dst, const void *src, uint64_t len)
{
    return ProbeWriteNbi(thread, channel, dst, src, len);
}

int32_t ProbeChannelFence(ThreadHandle, ChannelHandle channel)
{
    auto *probe = gBatchLockProbe;
    const auto idx = ProbeChannelIndex(channel);
    std::lock_guard<std::mutex> lock(probe->mutex);
    probe->events.emplace_back(std::this_thread::get_id(), 1);
    probe->unfenced[idx] = 0;
    return 0;
}

DeviceRdmaHcommTransportManager::BatchIoContext MakeProbeBatchIo(CompletionContext &ctx, RemoteRankState &state)
{
    DeviceRdmaHcommTransportManager::BatchIoContext io{};
    io.ctx = &ctx;
    io.state = &state;
    io.isRead = false;
    io.rankId = 1;
    io.wrPerBatch = kProbeWrPerBatch;
    io.local.reserve(kProbeSegments);
    io.remote.reserve(kProbeSegments);
    io.counts.reserve(kProbeSegments);
    for (size_t i = 0; i < kProbeSegments; ++i) {
        io.local.push_back(0x100000UL + i * 0x1000UL);
        io.remote.push_back(0x200000UL + i * 0x1000UL);
        io.counts.push_back(0x1000UL);
    }
    return io;
}
} // namespace

TEST_F(DeviceRdmaHcommTransportManagerTest, BatchMultiChannel_ConcurrentBatchesDoNotInterleaveSubmitAndFence)
{
    BatchLockProbe probe;
    gBatchLockProbe = &probe;
    DlHcommApi::gHcommWriteNbiOnThread = ProbeWriteNbi;
    DlHcommApi::gHcommReadNbiOnThread = ProbeReadNbi;
    DlHcommApi::gHcommChannelFenceOnThread = ProbeChannelFence;

    auto mgr = CreateHcommMgr();
    mgr->hostRocePath_ = true;

    RemoteRankState state;
    state.channels = {
        reinterpret_cast<ChannelHandle>(0x2000UL),
        reinterpret_cast<ChannelHandle>(0x2001UL),
        reinterpret_cast<ChannelHandle>(0x2002UL),
        reinterpret_cast<ChannelHandle>(0x2003UL),
    };
    state.channel = state.channels[0];
    state.wrPerBatch = kProbeWrPerBatch;

    CompletionContext ctxA{};
    CompletionContext ctxB{};
    auto ioA = MakeProbeBatchIo(ctxA, state);
    auto ioB = MakeProbeBatchIo(ctxB, state);

    std::atomic<bool> stopObserver{false};
    auto observer = [&]() {
        while (!stopObserver.load(std::memory_order_relaxed)) {
            if (state.rankMutex.try_lock()) {
                size_t eventCount = 0;
                {
                    std::lock_guard<std::mutex> lock(probe.mutex);
                    eventCount = probe.events.size();
                }
                state.rankMutex.unlock();
                if ((eventCount % kProbeEventsPerBatch) != 0) {
                    probe.gapObserved.store(true, std::memory_order_relaxed);
                    return;
                }
            } else {
                std::this_thread::yield();
            }
        }
    };

    int32_t retA = BM_ERROR;
    int32_t retB = BM_ERROR;
    std::thread workerA([&]() { retA = mgr->BatchMultiChannel(ioA, ioA.counts.size()); });
    while (!probe.firstSubmitted.load()) {
        std::this_thread::yield();
    }
    std::thread observerA(observer);
    std::thread observerB(observer);
    const auto idA = workerA.get_id();
    std::thread workerB([&]() { retB = mgr->BatchMultiChannel(ioB, ioB.counts.size()); });
    const auto idB = workerB.get_id();
    workerA.join();
    workerB.join();
    stopObserver.store(true);
    observerA.join();
    observerB.join();
    gBatchLockProbe = nullptr;

    ASSERT_EQ(retA, BM_OK);
    ASSERT_EQ(retB, BM_OK);
    EXPECT_TRUE(ioA.lockHeld);
    EXPECT_TRUE(ioB.lockHeld);

    // Whole-batch lock: a channel must never have unfenced WRs from two concurrent batches (1 per chunk).
    EXPECT_LE(probe.maxUnfenced, 1);
    EXPECT_FALSE(probe.gapObserved.load());

    // Events from the two batches must not interleave.
    int lastBatch = -1;
    int switches = 0;
    for (const auto &event : probe.events) {
        const int batch = event.first == idA ? 0 : (event.first == idB ? 1 : -1);
        ASSERT_GE(batch, 0);
        if (batch != lastBatch) {
            if (lastBatch != -1) {
                ++switches;
            }
            lastBatch = batch;
        }
    }
    EXPECT_EQ(switches, 1);
    EXPECT_EQ(probe.events.size(), 2U * kProbeEventsPerBatch);
}
