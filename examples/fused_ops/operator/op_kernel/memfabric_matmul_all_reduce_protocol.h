#ifndef MEMFABRIC_MATMUL_ALL_REDUCE_PROTOCOL_H
#define MEMFABRIC_MATMUL_ALL_REDUCE_PROTOCOL_H

#include <cstdint>
#include "kernel_operator.h"
#include "memfabric_matmul_all_reduce_tiling.h"

namespace memfabric_fused_ops {

using namespace AscendC;

constexpr uint32_t kCores = 8;
constexpr uint32_t kFlagSlotBytes = 64;

enum class ProtocolError : uint64_t {
    SignalMarkFail = 101,
    SignalDataFail = 102,
    QuietFail = 105,
    GdoneWaitTimeout = 155,
    SchedLoopTimeout = 157,
};

}  // namespace memfabric_fused_ops
#endif
