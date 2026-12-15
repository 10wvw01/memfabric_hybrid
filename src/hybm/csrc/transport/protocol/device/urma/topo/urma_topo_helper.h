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

#ifndef MF_HYBM_URMA_TOPO_HELPER_H
#define MF_HYBM_URMA_TOPO_HELPER_H

#include <cstdint>
#include <array>
#include <string>

#include "vendor/ascend/dl_hcomm_api.h"
#include "hybm_types.h"

namespace ock {
namespace mf {
namespace transport {
namespace device {

// Get the local peer2net EID with the most total ports among addresses sharing a port with a matching topo edge.
Result GetPeer2NetEid(CommProtocol protocol, std::array<uint8_t, COMM_ADDR_EID_LEN> &eidData);

Result GetDeviceUBoEIpAddr(uint32_t phyDeviceId, uint32_t rankId, CommAddrType &addrType,
                           std::array<uint8_t, URMA_ENDPOINT_RAW_LEN> &addrData);

// Read-only half of GetDeviceUBoEIpAddr: parse the phyId -> IP mapping purely from /etc/hccn.conf,
// without forking hccn_tool. Host-RoCE callers use this as the authoritative first source.
Result GetDeviceIpFromHccnConf(uint32_t phyDeviceId, uint32_t rankId, CommAddrType &addrType,
                               std::array<uint8_t, URMA_ENDPOINT_RAW_LEN> &addrData);

#ifdef UT_ENABLED
Result GetDeviceUBoEIpAddrFromSources(const std::string &toolPath, const std::string &configPath, uint32_t phyDeviceId,
                                      uint32_t rankId, CommAddrType &addrType,
                                      std::array<uint8_t, URMA_ENDPOINT_RAW_LEN> &addrData);
#endif

} // namespace device
} // namespace transport
} // namespace mf
} // namespace ock

#endif // MF_HYBM_URMA_TOPO_HELPER_H
