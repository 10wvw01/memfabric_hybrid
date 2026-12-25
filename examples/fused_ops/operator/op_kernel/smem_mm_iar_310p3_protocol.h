#ifndef SMEM_MM_IAR310P3_PROTOCOL_H
#define SMEM_MM_IAR310P3_PROTOCOL_H

#include <cstdint>
#include "kernel_operator.h"
#include "smem_mm_iar_310p3_tiling.h"

namespace iar310p3_kernel {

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

}  // namespace iar310p3_kernel
#endif
