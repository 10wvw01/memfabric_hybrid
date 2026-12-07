#include "smem_shm_entry.h"
#include "smem_shm_entry_manager.h"
#include "smem_common_includes.h"

#include <array>
#include <cstring>
#include <fstream>
#include <unistd.h>

namespace ock {
namespace smem {
namespace {
constexpr uint64_t SHM_PARTICIPANT_MAGIC = 0x53484D5448524431ULL;
struct ShmParticipant {
    uint64_t magic;
    uint64_t generation{0};
    uint64_t localSize{0};
    uint32_t barePid{0};
    uint32_t namespacePid{0};
    uint32_t device{0};
    uint32_t rank{0};
    uint32_t worldSize{0};
    uint32_t producerMask{0};
    uint32_t dataOp{0};
    char bootId[40]{};
    char pidNamespace[64]{};
};

Result FillParticipant(const hybm_options &options, uint64_t generation, ShmParticipant &identity)
{
    identity.magic = SHM_PARTICIPANT_MAGIC;
    identity.generation = generation;
    identity.localSize = options.deviceVASpace;
    identity.namespacePid = static_cast<uint32_t>(getpid());
    identity.device = options.devId;
    identity.rank = options.rankId;
    identity.worldSize = options.rankCount;
    identity.producerMask = options.sdmaProducerMask;
    identity.dataOp = options.bmDataOpType;
    auto ret = mf::HybmShmBarePid(identity.barePid);
    if (ret != SM_OK) { return ret; }
    std::ifstream boot("/proc/sys/kernel/random/boot_id");
    std::string value;
    if (!std::getline(boot, value) || value.empty() || value.size() >= sizeof(identity.bootId)) {
        SM_LOG_ERROR("SHMEM read host boot identity failed");
        return SM_ERROR;
    }
    std::memcpy(identity.bootId, value.data(), value.size());
    auto count = readlink("/proc/self/ns/pid", identity.pidNamespace, sizeof(identity.pidNamespace) - 1);
    if (count <= 0) {
        SM_LOG_ERROR("SHMEM read process namespace failed errno:" << errno);
        return SM_ERROR;
    }
    return SM_OK;
}

bool SameProcess(const ShmParticipant &left, const ShmParticipant &right)
{
    return left.barePid == right.barePid && left.namespacePid == right.namespacePid &&
        std::memcmp(left.bootId, right.bootId, sizeof(left.bootId)) == 0 &&
        std::memcmp(left.pidNamespace, right.pidNamespace, sizeof(left.pidNamespace)) == 0;
}

Result CheckParticipants(const ShmParticipant &local, const std::vector<ShmParticipant> &all, bool &selected)
{
    bool anySameProcess = false;
    selected = true;
    for (uint32_t rank = 0; rank < all.size(); ++rank) {
        const auto &peer = all[rank];
        if (peer.magic != SHM_PARTICIPANT_MAGIC || peer.rank != rank || peer.worldSize != local.worldSize ||
            peer.localSize != local.localSize || peer.generation != local.generation ||
            peer.producerMask != local.producerMask || peer.dataOp != local.dataOp || peer.barePid == 0) {
            SM_LOG_ERROR("SHMEM participant configuration mismatch rank:" << rank);
            return SM_INVALID_PARAM;
        }
        selected = selected && SameProcess(local, peer);
        for (uint32_t earlier = 0; earlier < rank; ++earlier) {
            anySameProcess = anySameProcess || SameProcess(peer, all[earlier]);
        }
    }
    if (anySameProcess && (!selected || all.size() != 2)) {
        SM_LOG_ERROR("SHMEM thread ranks require a single-process two-rank group worldSize:" << all.size());
        return SM_INVALID_PARAM;
    }
    return SM_OK;
}
} // namespace

Result SmemShmEntry::InitializeThreadPool(bool &selected)
{
    selected = false;
    if (options_.rankCount < 2 || (options_.bmDataOpType & HYBM_DOP_TYPE_AIV_SDMA) == 0) { return SM_OK; }
    ShmParticipant local{};
    auto ret = FillParticipant(options_, generation_, local);
    if (ret != SM_OK) { return ret; }
    std::vector<ShmParticipant> all(options_.rankCount);
    ret = globalGroup_->GroupAllGather(reinterpret_cast<const char *>(&local), sizeof(local),
        reinterpret_cast<char *>(all.data()), sizeof(local) * all.size());
    if (ret != SM_OK) { return ret; }
    ret = CheckParticipants(local, all, selected);
    if (ret != SM_OK || !selected) { return ret; }
    const std::array<uint16_t, 2> devices{static_cast<uint16_t>(all[0].device), static_cast<uint16_t>(all[1].device)};
    const auto key = SmemShmEntryManager::Instance().StoreUrl() + "/SHM_" + std::to_string(id_) +
        "/" + std::to_string(generation_) + "/" + std::to_string(local.barePid);
    ret = mf::HybmAcquireShmThreadGroup(key, devices, options_.deviceVASpace, extraConfig_.sdmaProducerMask,
        localRank_, static_cast<uint64_t>(extraConfig_.shmCreateTimeout) * SECOND_TO_MILLSEC,
        threadGroup_, threadInfo_);
    std::vector<std::pair<int, int>> errors;
    auto status = globalGroup_->GroupGatherResult(ret, errors);
    if (status != SM_OK || !errors.empty()) {
        SM_LOG_ERROR("SHMEM thread group creation failed rank:" << localRank_ << " localRet:" << ret);
        return status != SM_OK ? status : SM_ERROR;
    }
    gva_ = reinterpret_cast<void *>(threadInfo_.poolBase);
    options_.maxHBMSize = threadInfo_.symmetricSize;
    SM_LOG_INFO("SHMEM TCP group uses thread ranks barePid:" << local.barePid << " rank:" << localRank_
                << " device:" << options_.devId << " poolBase:" << gva_);
    return SM_OK;
}
} // namespace smem
} // namespace ock
