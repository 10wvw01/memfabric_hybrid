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

#ifndef MEM_FABRIC_HYBRID_HYBM_NETWORKS_COMMON_H
#define MEM_FABRIC_HYBRID_HYBM_NETWORKS_COMMON_H

#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

namespace ock {
namespace mf {

// Node identity used to distinguish provider pools: reachable local IP for the cluster plus the meta IP.
// Addresses are stored in network byte order; IPv4 uses the first word, IPv6 fills all four.
struct NodeIdentity {
    uint32_t localIp[4]{};
    uint32_t metaIp[4]{};

    bool operator==(const NodeIdentity &other) const noexcept;
    bool operator!=(const NodeIdentity &other) const noexcept;

    friend std::ostream &operator<<(std::ostream &output, const NodeIdentity &identity);
};

static_assert(sizeof(NodeIdentity) == 32U, "NodeIdentity must be 32 bytes for stable hashing");

// Print the dotted IPv4 form (or the IPv6 form when the upper words are used).
std::string IpToString(const uint32_t ip[4]);

// Both addresses must be non-zero.
bool IsIdentityValid(const NodeIdentity &identity) noexcept;

// FNV-1a 64 over the 32 identity bytes.
uint64_t IdentityHash(const NodeIdentity &identity) noexcept;

// Return usable IPv4 addresses in host byte order, sorted ascending.
// Place the default-route interface first when available.
std::vector<uint32_t> NetworkGetIpAddresses() noexcept;
} // namespace mf
} // namespace ock

#endif // MEM_FABRIC_HYBRID_HYBM_NETWORKS_COMMON_H
