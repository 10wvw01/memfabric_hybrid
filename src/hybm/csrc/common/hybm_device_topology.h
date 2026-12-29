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
#ifndef MEM_FABRIC_HYBRID_DEVICE_TOPOLOGY_H
#define MEM_FABRIC_HYBRID_DEVICE_TOPOLOGY_H

#include <map>
#include <set>
#include "hybm_define.h"

namespace ock {
namespace mf {
constexpr uint32_t P2P_SLOTS_PER_CARD = 8U;

constexpr bool RequiresDiePairs(uint32_t rankCount) noexcept
{
    constexpr uint32_t twoCardRanks = DIES_PER_CARD * 2U;
    return rankCount == DIES_PER_CARD || rankCount == twoCardRanks;
}

// BM 在 Join 前检查完整组，VMM 增量导入时只检查已知的 rank。
// 每卡只有两个 die，因此设备不重复且卡数不超限时，完整组必然成对。
inline bool IsValidDiePairTopology(uint32_t rankCount, const std::map<uint32_t, uint32_t> &rankDevices)
{
    std::set<uint32_t> devices;
    std::set<uint32_t> cards;
    for (const auto &[rank, device] : rankDevices) {
        if (rank >= rankCount || !devices.insert(device).second) {
            return false;
        }
        cards.insert(PhysicalCardId(device));
    }
    return cards.size() <= rankCount / DIES_PER_CARD;
}
} // namespace mf
} // namespace ock

#endif // MEM_FABRIC_HYBRID_DEVICE_TOPOLOGY_H
