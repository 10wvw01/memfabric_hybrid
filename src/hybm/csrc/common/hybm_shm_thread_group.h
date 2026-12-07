#ifndef MEMFABRIC_HYBM_SHM_THREAD_GROUP_H
#define MEMFABRIC_HYBM_SHM_THREAD_GROUP_H

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include "hybm_define.h"

namespace ock {
namespace mf {
struct HybmShmRankInfo {
    uint64_t poolBase;
    uint64_t symmetricSize;
    uint64_t physicalSize;
    uint64_t workspace;
    uint32_t rank;
    uint32_t rankSize;
    uint32_t deviceId;
    uint32_t producerMask;
};
class HYBM_API HybmShmContextGuard {
public:
    explicit HybmShmContextGuard(void *context);
    ~HybmShmContextGuard();
    bool Ready() const { return ready_; }
private:
    void *previous_{nullptr};
    bool switched_{false};
    void *libraryPin_{nullptr};
    int32_t (*restoreContext_)(void *){nullptr};
    bool ready_{true};
};
struct HybmShmThreadGroup;
using HybmShmThreadGroupPtr = std::shared_ptr<HybmShmThreadGroup>;

HYBM_API int32_t HybmPrepareShmRuntime(uint16_t deviceId, bool &deferred, void *&context);
HYBM_API int32_t HybmShmBarePid(uint32_t &pid);
HYBM_API int32_t HybmAcquireShmThreadGroup(const std::string &key, const std::array<uint16_t, 2> &devices,
    uint64_t localSize, uint32_t producerMask, uint32_t rank, uint64_t timeoutMs,
    HybmShmThreadGroupPtr &group, HybmShmRankInfo &info);
} // namespace mf
} // namespace ock
#endif
