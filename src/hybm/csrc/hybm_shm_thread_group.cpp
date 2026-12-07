#include "hybm_shm_thread_group.h"
#include "hybm_common_include.h"
#include "hybm_gva.h"
#include "hybm_va_manager.h"
#include "hybm_sdma_orchestrator.h"
#include "dl_acl_api.h"
#include "dl_hal_api.h"
#include "dl_rt_api.h"
#include "devmm_svm_gva.h"

#include <array>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <dlfcn.h>
#include <unordered_map>

using namespace ock::mf;

namespace {
constexpr uint64_t LOCAL_GROUP_GIB = 1ULL << 30;
constexpr uint64_t LOCAL_GROUP_PAGE = 2ULL << 20;

struct LocalRank {
    HybmShmRankInfo info{};
    drv_mem_handle_t *handle{nullptr};
    uint32_t driverDevice{0};
    int32_t physicalDevice{-1};
    void *context{nullptr};
    bool mapped{false};
    bool acquired{false};
};

struct LocalGroup {
    void *base{nullptr};
    uint64_t reserveSize{0};
    uint64_t reservedVa{0};
    std::array<LocalRank, 2> ranks{};
};

Result LoadLocalLibraries()
{
    static std::mutex mutex;
    std::lock_guard<std::mutex> guard(mutex);
    const char *home = std::getenv("ASCEND_HOME_PATH");
    if (home == nullptr) {
        BM_LOG_ERROR("local SHMEM requires ASCEND_HOME_PATH");
        return BM_INVALID_PARAM;
    }
    auto ret = DlAclApi::LoadLibrary(std::string(home) + "/lib64");
    if (ret == BM_OK) { ret = HalGvaPrecheck(); }
    if (ret == BM_OK) { ret = DlHalApi::LoadLibrary(HybmGetGvaVersion()); }
    if (ret == BM_OK) { ret = DlRtApi::LoadLibrary(); }
    if (ret == BM_OK) { ret = HybmVaManager::GetInstance().Initialize(DlAclApi::GetAscendSocType()); }
    if (ret != BM_OK) {
        BM_LOG_ERROR("local SHMEM load libraries failed ret:" << ret);
    }
    return ret;
}

struct ContextRestore {
    void *previous{nullptr};
    ContextRestore() { (void)DlAclApi::AclrtGetCurrentContext(&previous); }
    ~ContextRestore()
    {
        if (previous != nullptr) {
            const auto ret = DlAclApi::AclrtSetCurrentContext(previous);
            if (ret != BM_OK) { BM_LOG_ERROR("local SHMEM restore caller context failed ret:" << ret); }
        }
    }
};

Result OpenRankDevices(LocalGroup &group, const uint16_t *devices, uint32_t producerMask)
{
    for (uint32_t index = 0; index < 2; ++index) {
        auto &rank = group.ranks[index];
        rank.info.rank = index;
        rank.info.rankSize = 2;
        rank.info.deviceId = devices[index];
        rank.info.producerMask = producerMask;
        auto ret = DlAclApi::AclrtSetDevice(devices[index]);
        if (ret == BM_OK) { ret = DlAclApi::AclrtGetCurrentContext(&rank.context); }
        if (ret == BM_OK) { ret = GetHalDeviceId(devices[index], rank.driverDevice); }
        if (ret == BM_OK) {
            ret = DlAclApi::AclrtGetPhyDevIdByLogicDevId(static_cast<int32_t>(rank.driverDevice), &rank.physicalDevice);
        }
        if (ret != BM_OK || rank.context == nullptr || rank.physicalDevice < 0) {
            BM_LOG_ERROR("local SHMEM open device failed rank:" << index << " device:" << devices[index]
                         << " ret:" << ret);
            return ret != BM_OK ? ret : BM_ERROR;
        }
    }
    const auto physical0 = group.ranks[0].physicalDevice;
    const auto physical1 = group.ranks[1].physicalDevice;
    if (physical0 == physical1 || physical0 / 2 != physical1 / 2) {
        BM_LOG_ERROR("local SHMEM requires same-card distinct dies physical0:" << physical0
                     << " physical1:" << physical1);
        return BM_INVALID_PARAM;
    }
    BM_LOG_INFO("local SHMEM physical topology user0:" << devices[0] << " physical0:" << physical0
                << " user1:" << devices[1] << " physical1:" << physical1);
    return BM_OK;
}

Result ReserveGroup(LocalGroup &group, uint64_t localSize)
{
    const auto physical = (localSize + LOCAL_GROUP_PAGE - 1) & ~(LOCAL_GROUP_PAGE - 1);
    uint64_t symmetric = LOCAL_GROUP_GIB;
    while (symmetric < physical) { symmetric *= 2; }
    group.reserveSize = ((symmetric * 2 + LOCAL_GROUP_GIB - 1) / LOCAL_GROUP_GIB) * LOCAL_GROUP_GIB;
    auto &manager = HybmVaManager::GetInstance();
    const auto lease = manager.AllocReserveGva(0, group.reserveSize, group.reserveSize, HYBM_MEM_TYPE_DEVICE, false);
    group.reservedVa = lease.va[HVM_GVA];
    if (group.reservedVa == 0) {
        BM_LOG_ERROR("local SHMEM VA lease allocation failed size:" << group.reserveSize);
        return BM_MALLOC_FAILED;
    }
    auto expected = reinterpret_cast<void *>(lease.va[HVM_DVA]);
    auto ret = DlHalApi::HalMemAddressReserve(&group.base, group.reserveSize, 0, expected, MEM_RSV_TYPE_REMOTE_MAP);
    if (ret != BM_OK || group.base != expected || reinterpret_cast<uint64_t>(group.base) % symmetric != 0) {
        BM_LOG_ERROR("local SHMEM reserve failed size:" << group.reserveSize << " base:" << group.base
                     << " ret:" << ret);
        return ret != BM_OK ? ret : BM_MALLOC_FAILED;
    }
    for (auto &rank : group.ranks) {
        rank.info.poolBase = reinterpret_cast<uint64_t>(group.base);
        rank.info.symmetricSize = symmetric;
        rank.info.physicalSize = physical;
    }
    return BM_OK;
}

Result AllocateRank(LocalGroup &group, uint32_t index)
{
    auto &rank = group.ranks[index];
    auto ret = DlAclApi::AclrtSetCurrentContext(rank.context);
    if (ret == BM_OK) { ret = CreateHalMemory(rank.driverDevice, rank.info.physicalSize, &rank.handle); }
    auto address = reinterpret_cast<void *>(rank.info.poolBase + index * rank.info.symmetricSize);
    if (ret == BM_OK) {
        ret = DlHalApi::HalMemMap(address, rank.info.physicalSize, 0, rank.handle, 0);
        rank.mapped = ret == BM_OK;
    }
    if (ret != BM_OK) {
        BM_LOG_ERROR("local SHMEM allocate failed rank:" << index << " device:" << rank.info.deviceId
                     << " ret:" << ret);
    }
    return ret;
}

Result GrantGroupAccess(LocalGroup &group)
{
    for (auto &source : group.ranks) {
        auto address = reinterpret_cast<void *>(source.info.poolBase + source.info.rank * source.info.symmetricSize);
        drv_mem_access_desc access[2]{};
        for (uint32_t i = 0; i < 2; ++i) {
            access[i].type = MEM_ACCESS_TYPE_READWRITE;
            access[i].location.side = MEM_DEV_SIDE;
            access[i].location.id = group.ranks[i].driverDevice;
        }
        auto ret = DlHalApi::HalMemSetAccess(address, source.info.physicalSize, access, 2);
        if (ret != BM_OK) {
            BM_LOG_ERROR("local SHMEM grant access failed rank:" << source.info.rank << " ret:" << ret);
            return ret;
        }
    }
    return BM_OK;
}

Result ConfigureRank(LocalRank &rank)
{
    auto ret = DlAclApi::AclrtSetCurrentContext(rank.context);
    auto &orch = SdmaOrchestrator::GetForDevice(rank.info.deviceId, static_cast<uint32_t>(rank.physicalDevice) % 2);
    if (ret == BM_OK) {
        ret = orch.Acquire(rank.info.deviceId);
        rank.acquired = ret == BM_OK;
    }
    if (ret == BM_OK) {
        const auto &info = rank.info;
        ret = orch.ConfigureOrch(info.poolBase + info.rank * info.symmetricSize, info.physicalSize,
                                 info.symmetricSize, info.rank, info.poolBase, info.rankSize, info.producerMask);
        rank.info.workspace = orch.GetWorkspace();
    }
    if (ret != BM_OK) {
        BM_LOG_ERROR("local SHMEM configure failed rank:" << rank.info.rank << " device:" << rank.info.deviceId
                                                          << " ret:" << ret);
    }
    return ret;
}

Result ReleaseGroup(LocalGroup &group)
{
    for (auto &rank : group.ranks) {
        if (rank.acquired) {
            auto ret = DlAclApi::AclrtSetCurrentContext(rank.context);
            if (ret != BM_OK) {
                BM_LOG_ERROR("local SHMEM release select device failed device:" << rank.info.deviceId
                             << " ret:" << ret);
                return ret;
            }
            SdmaOrchestrator::GetForDevice(rank.info.deviceId, static_cast<uint32_t>(rank.physicalDevice) % 2)
                .Release();
            rank.acquired = false;
        }
    }
    for (auto &rank : group.ranks) {
        auto address = reinterpret_cast<void *>(rank.info.poolBase + rank.info.rank * rank.info.symmetricSize);
        auto ret = rank.mapped ? DlHalApi::HalMemUnmap(address) : BM_OK;
        if (ret == BM_OK) { rank.mapped = false; }
        if (ret == BM_OK && rank.handle != nullptr) {
            ret = DlHalApi::HalMemRelease(rank.handle);
            if (ret == BM_OK) { rank.handle = nullptr; }
        }
        if (ret != BM_OK) {
            BM_LOG_ERROR("local SHMEM release mapping failed rank:" << rank.info.rank << " ret:" << ret);
            return ret;
        }
    }
    auto ret = group.base != nullptr ? DlHalApi::HalMemAddressFree(group.base) : BM_OK;
    if (ret == BM_OK) {
        group.base = nullptr;
        if (group.reservedVa != 0) { HybmVaManager::GetInstance().FreeReserveGva(group.reservedVa); }
        group.reservedVa = 0;
    } else {
        BM_LOG_ERROR("local SHMEM free VA failed base:" << group.base << " ret:" << ret);
    }
    return ret;
}
} // namespace

namespace ock {
namespace mf {
Result HybmPrepareShmRuntime(uint16_t deviceId, bool &deferred, void *&context)
{
    deferred = false;
    context = nullptr;
#if defined(ASCEND_NPU)
    const char *home = std::getenv("ASCEND_HOME_PATH");
    if (home == nullptr) {
        BM_LOG_ERROR("SHMEM requires ASCEND_HOME_PATH");
        return BM_INVALID_PARAM;
    }
    auto ret = DlAclApi::LoadLibrary(std::string(home) + "/lib64");
    if (ret == BM_OK) { ret = DlAclApi::AclrtSetDevice(deviceId); }
    if (ret == BM_OK) { ret = DlAclApi::AclrtGetCurrentContext(&context); }
    if (ret != BM_OK) {
        BM_LOG_ERROR("SHMEM prepare device failed device:" << deviceId << " ret:" << ret);
        return ret;
    }
    deferred = DlAclApi::GetAscendSocType() == AscendSocType::ASCEND_310P;
    if (deferred) { return LoadLocalLibraries(); }
#else
    (void)deviceId;
#endif
    return BM_OK;
}

HybmShmContextGuard::HybmShmContextGuard(void *context)
{
#if defined(ASCEND_NPU)
    if (context == nullptr) { return; }
    auto ret = DlAclApi::AclrtGetCurrentContext(&previous_);
    if (ret == BM_OK && previous_ == context) { return; }
    const char *home = std::getenv("ASCEND_HOME_PATH");
    if (home != nullptr) {
        libraryPin_ = dlopen((std::string(home) + "/lib64/libascendcl.so").c_str(), RTLD_NOW | RTLD_NOLOAD);
    }
    if (libraryPin_ != nullptr) {
        restoreContext_ = reinterpret_cast<int32_t (*)(void *)>(dlsym(libraryPin_, "aclrtSetCurrentContext"));
    }
    if (restoreContext_ == nullptr) {
        BM_LOG_ERROR("SHMEM could not retain ACL context restore function");
        ready_ = false;
        return;
    }
    ret = DlAclApi::AclrtSetCurrentContext(context);
    ready_ = ret == BM_OK;
    switched_ = ready_;
    if (!ready_) { BM_LOG_ERROR("SHMEM select owning context failed ret:" << ret); }
#else
    (void)context;
#endif
}

HybmShmContextGuard::~HybmShmContextGuard()
{
#if defined(ASCEND_NPU)
    if (switched_) {
        auto ret = restoreContext_(previous_);
        if (ret != BM_OK) { BM_LOG_ERROR("SHMEM restore caller context failed ret:" << ret); }
    }
    if (libraryPin_ != nullptr) { (void)dlclose(libraryPin_); }
#endif
}

Result HybmShmBarePid(uint32_t &pid)
{
    auto ret = DlAclApi::RtDeviceGetBareTgid(&pid);
    if (ret != BM_OK || pid == 0) {
        BM_LOG_ERROR("SHMEM read bare process id failed ret:" << ret << " pid:" << pid);
        return ret != BM_OK ? ret : BM_ERROR;
    }
    return BM_OK;
}

struct HybmShmThreadGroup {
    std::mutex mutex;
    std::condition_variable ready;
    bool finished{false};
    int32_t result{BM_ERROR};
    std::unique_ptr<LocalGroup> resources;
    ~HybmShmThreadGroup()
    {
        if (resources) {
            ContextRestore restore;
            auto ret = ReleaseGroup(*resources);
            if (ret != BM_OK) { BM_LOG_ERROR("SHMEM thread group cleanup failed ret:" << ret); }
        }
    }
};

static Result BuildThreadGroup(const std::array<uint16_t, 2> &devices, uint64_t localSize, uint32_t mask,
                                std::unique_ptr<LocalGroup> &group)
{
    if (localSize <= SMEM_SHM_SDMA_RESERVED || localSize % LOCAL_GROUP_PAGE != 0 ||
        localSize > UINT64_MAX / 4 || SdmaOrchestrator::Disabled()) {
        BM_LOG_ERROR("invalid SHMEM thread group size:" << localSize << " mask:" << mask);
        return BM_INVALID_PARAM;
    }
    group = std::make_unique<LocalGroup>();
    ContextRestore restore;
    auto ret = OpenRankDevices(*group, devices.data(), mask);
    if (ret == BM_OK) { ret = ReserveGroup(*group, localSize); }
    for (uint32_t rank = 0; rank < 2 && ret == BM_OK; ++rank) { ret = AllocateRank(*group, rank); }
    if (ret == BM_OK) { ret = GrantGroupAccess(*group); }
    for (auto &rank : group->ranks) { if (ret == BM_OK) { ret = ConfigureRank(rank); } }
    if (ret != BM_OK) {
        (void)ReleaseGroup(*group);
        group.reset();
    }
    return ret;
}

Result HybmAcquireShmThreadGroup(const std::string &key, const std::array<uint16_t, 2> &devices,
    uint64_t localSize, uint32_t producerMask, uint32_t rank, uint64_t timeoutMs,
    HybmShmThreadGroupPtr &output, HybmShmRankInfo &info)
{
    static std::mutex registryMutex;
    static std::unordered_map<std::string, std::weak_ptr<HybmShmThreadGroup>> registry;
    {
        std::lock_guard<std::mutex> lock(registryMutex);
        output = registry[key].lock();
        if (!output) {
            output = std::make_shared<HybmShmThreadGroup>();
            registry[key] = output;
        }
    }
    if (rank == 0) {
        auto ret = BuildThreadGroup(devices, localSize, producerMask, output->resources);
        {
            std::lock_guard<std::mutex> lock(output->mutex);
            output->result = ret;
            output->finished = true;
        }
        output->ready.notify_all();
    }
    std::unique_lock<std::mutex> lock(output->mutex);
    if (!output->ready.wait_for(lock, std::chrono::milliseconds(timeoutMs), [&] { return output->finished; })) {
        BM_LOG_ERROR("SHMEM thread group wait timeout rank:" << rank << " key:" << key);
        return BM_ERROR;
    }
    if (output->result != BM_OK) { return output->result; }
    info = output->resources->ranks[rank].info;
    return BM_OK;
}
} // namespace mf
} // namespace ock
