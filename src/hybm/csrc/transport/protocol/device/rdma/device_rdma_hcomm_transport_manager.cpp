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

#include "device_rdma_hcomm_transport_manager.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>
#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>

#include "vendor/vendor_api.h"
#include "vendor/ascend/dl_hccp_api.h"
#include "hybm_logger.h"
#include "hybm_define.h"
#include "hybm_ptracer.h"
#include "mf_env_define.h"
#include "mf_env_util.h"
#include "hybm_stream_manager.h"
#include "hybm_va_manager.h"
#include "mf_env_util.h"
#include "urma_topo_helper.h"
#include "hybm_batch_transfer.h"

namespace ock {
namespace mf {
namespace transport {
namespace device {

namespace {

constexpr int32_t CHANNEL_STATUS_POLL_INTERVAL_MS = 1;
constexpr int32_t CHANNEL_CONNECT_TIMEOUT_MS = 30000;
// Prepare 内建完本轮 channel 后统一等待就绪。逐 peer 就地等会让多 rank 同时建链时
// 互相等对方尚未创建的 channel，形成环。
const auto CHANNEL_READY_TIMEOUT_BASE =
    std::chrono::seconds(MfEnvUtil::GetOptionalUintOrDefault(mf::env::MF_QP_READY_CHECK_TIMEOUT_BASE, 100));
// 每多一个待等 peer，等待预算增加 100ms
constexpr auto CHANNEL_READY_TIMEOUT_PER_RANK = std::chrono::milliseconds(100);
// host 侧等待 kernel 末尾 NotifyRecord 的超时（秒）；与 device_urma 的 kernel 超时保持一致
constexpr uint32_t NOTIFY_WAIT_TIMEOUT_S = 60U;
constexpr const char *HYBM_DEVICE_FUNC_TRANSFER = "HybmBatchTransfer";
// trans 双 entity 类型：recvEntity 的 rank 为 0，sendEntity 的 rank 为 rankCount-1
constexpr uint32_t TRANS_ENTITY_RECV = 0U;
constexpr uint32_t TRANS_ENTITY_SEND = 1U;

// A5(950) host RoCE 专用：把 channel desc 升到 HCOMM ABI v4 并归零 v4 新增字段
// （srcPortList 若保持 memset 的 0xFF 即野指针）。v4 新字段都在 union raw 区内，
// sizeof/偏移与 v3 完全一致，因此这里只改 version，不影响 DEVICE/URMA 等其它场景。
void UpgradeChannelDescToV4(HcommChannelDesc &chDesc)
{
    chDesc.header.version = HCOMM_CHANNEL_VERSION_V4;
    chDesc.roceAttr.qpThreshold = 0U;
    chDesc.roceAttr.cqAttrFlags = 0U;
    chDesc.roceAttr.srcPortList = nullptr;
    chDesc.roceAttr.sqDepth = 0U;
    chDesc.roceAttr.scqDepth = 0U;
}

bool IsValidMem(const TransportMemoryRegion &mr)
{
    return mr.addr != 0 && mr.size != 0;
}

// 读取 RoCE channel 的 qos（0-7）。未设置或非法返回 UNSET，表示改用 tc/sl。
uint32_t ResolveChannelQos()
{
    const char *rawValue = std::getenv(DEVICE_RDMA_QOS_ENV);
    if (rawValue == nullptr || rawValue[0] == '\0') {
        return DEVICE_RDMA_HCOMM_QOS_UNSET;
    }
    uint32_t qos = 0;
    if (!MfEnvUtil::GetOptionalUint(std::string(rawValue), qos) || qos > DEVICE_RDMA_HCOMM_QOS_MAX) {
        BM_LOG_WARN("environment variable " << DEVICE_RDMA_QOS_ENV << " has invalid value '" << rawValue
                                            << "', valid range [0, " << DEVICE_RDMA_HCOMM_QOS_MAX
                                            << "], fallback to tc/sl");
        return DEVICE_RDMA_HCOMM_QOS_UNSET;
    }
    return qos;
}

// 读取 RoCE channel 的 tc/sl。未设置用默认值；非法值告警并回退默认。
void ResolveChannelTcSl(uint32_t &tc, uint32_t &sl)
{
    const char *rawTc = std::getenv(DEVICE_RDMA_TC_ENV);
    const char *rawSl = std::getenv(DEVICE_RDMA_SL_ENV);
    tc = (rawTc == nullptr || rawTc[0] == '\0')
             ? DEVICE_RDMA_HCOMM_DEFAULT_TC
             : MfEnvUtil::GetOptionalUintOrDefault(std::string(rawTc), DEVICE_RDMA_HCOMM_DEFAULT_TC);
    sl = (rawSl == nullptr || rawSl[0] == '\0')
             ? DEVICE_RDMA_HCOMM_DEFAULT_SL
             : MfEnvUtil::GetOptionalUintOrDefault(std::string(rawSl), DEVICE_RDMA_HCOMM_DEFAULT_SL);
    // tc 是 RoCE Traffic Class，必须是 4 的倍数（DSCP << 2）
    if (tc > HCCL_RDMA_TC_MAX || tc % HCCL_RDMA_TC_BASE != 0U) {
        BM_LOG_WARN("environment variable " << DEVICE_RDMA_TC_ENV << " is invalid: " << tc << ", fallback to default "
                                            << DEVICE_RDMA_HCOMM_DEFAULT_TC);
        tc = DEVICE_RDMA_HCOMM_DEFAULT_TC;
    }
    if (sl > HCCL_RDMA_SL_MAX) {
        BM_LOG_WARN("environment variable " << DEVICE_RDMA_SL_ENV << " is invalid: " << sl << ", fallback to default "
                                            << DEVICE_RDMA_HCOMM_DEFAULT_SL);
        sl = DEVICE_RDMA_HCOMM_DEFAULT_SL;
    }
}

// Read NPU IP from EID file (devPhyId:IP format, one per line).
// This matches the old MF_DEVICE_URMA_EID_FILE format used before develop0717.
static Result GetDeviceUrmaIpAddrFromFile(uint32_t phyDeviceId, uint32_t rankId, const char *eidPath, char *ipBuf,
                                          size_t ipBufLen)
{
    std::ifstream eidFile(eidPath);
    if (!eidFile.is_open()) {
        BM_LOG_ERROR("cannot open EID file: " << eidPath);
        return BM_ERROR;
    }
    std::string line;
    while (std::getline(eidFile, line)) {
        if (line.empty()) {
            continue;
        }
        auto colonPos = line.find(':');
        if (colonPos == std::string::npos) {
            continue;
        }
        auto idStr = line.substr(0, colonPos);
        char *end = nullptr;
        auto devId = static_cast<uint32_t>(std::strtoul(idStr.c_str(), &end, 10));
        if (*end != '\0') {
            continue;
        }
        if (devId != phyDeviceId) {
            continue;
        }
        std::string ipStr = line.substr(colonPos + 1);
        auto trimLeft = ipStr.find_first_not_of(" \t");
        if (trimLeft != std::string::npos) {
            ipStr = ipStr.substr(trimLeft);
        }
        auto trimRight = ipStr.find_last_not_of(" \t\r\n");
        if (trimRight != std::string::npos) {
            ipStr = ipStr.substr(0, trimRight + 1);
        }
        if (ipStr.length() >= ipBufLen) {
            return BM_ERROR;
        }
        std::memcpy(ipBuf, ipStr.c_str(), ipStr.length() + 1);
        BM_LOG_DEBUG("NPU IP from EID file: phyId=" << phyDeviceId << " ip=" << ipBuf);
        return BM_OK;
    }
    BM_LOG_ERROR("devPhyId " << phyDeviceId << " not found in EID file: " << eidPath);
    return BM_INVALID_PARAM;
}

// Query NPU device IP via hccn_tool with 910B3-compatible syntax:
//   hccn_tool -i <devId> -ip -g
// This is different from the A5 syntax used in GetDeviceUBoEIpAddr.
static Result GetDeviceIpViaHccnTool(uint32_t phyDeviceId, struct in_addr &addr)
{
    // Find hccn_tool path
    std::string toolPath;
    if (access("/usr/local/Ascend/driver/tools/hccn_tool", X_OK) == 0) {
        toolPath = "/usr/local/Ascend/driver/tools/hccn_tool";
    } else {
        toolPath = "hccn_tool";
    }

    const std::string cmd = toolPath + " -i " + std::to_string(phyDeviceId) + " -ip -g";
    FILE *pipe = popen(cmd.c_str(), "r");
    if (pipe == nullptr) {
        return BM_ERROR;
    }

    // Parse output like: "ipaddr: 10.20.0.6 netmask: 255.255.255.0"
    static constexpr size_t LINE_BUF_SIZE = 256;
    char buf[LINE_BUF_SIZE];
    while (fgets(buf, static_cast<int>(sizeof(buf)), pipe) != nullptr) {
        const std::string line(buf);
        auto pos = line.find("ipaddr:");
        if (pos == std::string::npos) {
            continue;
        }
        std::string ipStr = line.substr(pos + 7); // skip "ipaddr:"
        auto trimLeft = ipStr.find_first_not_of(" \t");
        if (trimLeft != std::string::npos) {
            ipStr = ipStr.substr(trimLeft);
        }
        auto trimRight = ipStr.find_last_not_of(" \t\r\n");
        if (trimRight != std::string::npos) {
            ipStr = ipStr.substr(0, trimRight + 1);
        }
        if (inet_pton(AF_INET, ipStr.c_str(), &addr) == 1) {
            pclose(pipe);
            BM_LOG_DEBUG("NPU IP via hccn_tool(910B3): dev=" << phyDeviceId << " ip=" << ipStr);
            return BM_OK;
        }
    }
    pclose(pipe);
    return BM_ERROR;
}

// 解析 "ens<slot>f<port>"，其它命名返回 false。
static bool ParseEnsIfName(const char *name, unsigned &slot, unsigned &port)
{
    constexpr unsigned MAX_IDX = 255U;
    if (name == nullptr || std::strncmp(name, "ens", 3) != 0) {
        return false;
    }
    const char *p = name + 3;
    char *end = nullptr;
    const unsigned long s = std::strtoul(p, &end, 10);
    if (end == p || *end != 'f' || s > MAX_IDX) {
        return false;
    }
    p = end + 1;
    const unsigned long f = std::strtoul(p, &end, 10);
    if (end == p || *end != '\0' || f > MAX_IDX) {
        return false;
    }
    slot = static_cast<unsigned>(s);
    port = static_cast<unsigned>(f);
    return true;
}

// A5(950) host RoCE：用 getifaddrs 取「本 device 对应网口」的 IPv4，不依赖 /etc/hccn.conf
// （后者 / hccn_tool 仍作为后续兜底保留）。
//
// 网口命名 ens<slot>f<port> 固定，但「每 slot 几个 func」因机型而异（2 卡各 4 口 / 4 卡各 2 口），
// 写死任何一种都会在另一类机型上选错口（如 4 卡各 2 口机型上 phyId=4 会被算成 ens1f0，实际是 ens2f0）。
// 因此这里从本机实际存在的网口反推：每 slot 口数 = port 最大值 + 1，再按 phyId 顺序切分 slot/port。
static Result GetIpViaGetifaddrs(uint32_t phyDeviceId, struct in_addr &addr)
{
    const char *forced = std::getenv("MF_HOST_ROCE_IFNAME");
    std::vector<std::string> candidates;
    if (forced != nullptr && forced[0] != '\0') {
        candidates.emplace_back(forced);
    }

    struct ifaddrs *ifap = nullptr;
    if (getifaddrs(&ifap) != 0) {
        BM_LOG_ERROR("GetIpViaGetifaddrs: getifaddrs failed, errno=" << errno);
        return BM_ERROR;
    }

    unsigned maxPort = 0;
    bool sawEns = false;
    for (auto *p = ifap; p != nullptr; p = p->ifa_next) {
        unsigned slot = 0;
        unsigned port = 0;
        if (!ParseEnsIfName(p->ifa_name, slot, port)) {
            continue;
        }
        sawEns = true;
        maxPort = std::max(maxPort, port);
    }
    if (sawEns) {
        const unsigned portsPerSlot = maxPort + 1U;
        char ifName[IFNAMSIZ]{};
        (void)snprintf(ifName, sizeof(ifName), "ens%uf%u", phyDeviceId / portsPerSlot, phyDeviceId % portsPerSlot);
        candidates.emplace_back(ifName);
    }

    Result ret = BM_INVALID_PARAM;
    for (const auto &want : candidates) {
        for (auto *p = ifap; p != nullptr; p = p->ifa_next) {
            if (p->ifa_name == nullptr || p->ifa_addr == nullptr) {
                continue;
            }
            if (want != p->ifa_name || p->ifa_addr->sa_family != AF_INET) {
                continue;
            }
            addr = reinterpret_cast<struct sockaddr_in *>(p->ifa_addr)->sin_addr;
            char ipStr[INET_ADDRSTRLEN]{};
            (void)inet_ntop(AF_INET, &addr, ipStr, sizeof(ipStr));
            BM_LOG_INFO("GetIpViaGetifaddrs: phyId=" << phyDeviceId << " ifname=" << want << " ip=" << ipStr);
            ret = BM_OK;
            break;
        }
        if (ret == BM_OK) {
            break;
        }
    }
    if (ret != BM_OK) {
        const std::string first = candidates.empty() ? std::string("(none)") : candidates[0];
        BM_LOG_WARN("GetIpViaGetifaddrs: no AF_INET for phyId=" << phyDeviceId << " (tried " << candidates.size()
                                                                << " ifname(s), e.g. " << first << ")");
    }
    freeifaddrs(ifap);
    return ret;
}

} // namespace

DeviceRdmaHcommTransportManager::~DeviceRdmaHcommTransportManager()
{
    (void)CloseDevice();
}

// ============================================================================
// AICPU kernel loading
// ============================================================================

Result DeviceRdmaHcommTransportManager::LoadDeviceKernel()
{
    std::lock_guard<std::mutex> guard(deviceKernelMutex_);
    if (deviceFuncHandles_.batchTransfer != nullptr) {
        return BM_OK;
    }
    DeviceKernelNames names{};
    names.funcTransfer = HYBM_DEVICE_FUNC_TRANSFER;
    return LoadDeviceKernelAndGetHandles(names, deviceKernelHandle_, deviceFuncHandles_);
}

// ============================================================================
// Endpoint helpers
// ============================================================================

Result DeviceRdmaHcommTransportManager::BuildLocalEndpointDesc(EndpointDesc &desc) const
{
    desc.protocol = COMM_PROTOCOL_ROCE;
    if (hostRocePath_) {
        // A5(950) 上 ROCE 只有 HOST 形态可用：ROCE + DEVICE 会落到 AicpuTsRoceEndpoint，
        // 该类只允许 910B/910_93；ROCE + HOST 落到 CpuRoceEndpoint，明确支持 950/960，
        // 且内部走 HccpPeerManager(PEER 模式)，直接用主机侧的 RoCE 网口（无需 NPU 侧地址）。
        desc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
        // 注意：EndpointLoc 里 device/host 是 union，共用同一段内存。
        // HOST 形态只能填 host.id（CpuRoceEndpoint 内部是 kHostResourceId=0），
        // 填 device.* 会覆盖成 host.id = phyDeviceId，导致两端 host id 不一致。
        desc.loc.host.id = 0;
    } else {
        desc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
        desc.loc.device.devPhyId = phyDeviceId_;
        desc.loc.device.superDevId = sdid_;
        desc.loc.device.serverIdx = serverId_;
        desc.loc.device.superPodIdx = superPodId_;
    }

    // Get NPU-side IP address for HCOMM endpoint creation.
    {
        // 0) A5(950) host RoCE：先读 /etc/hccn.conf 拿 phyId->IP 的权威映射（不依赖网口命名，
        //    也不 fork hccn_tool）；读不到再按 MF_HOST_ROCE_IFNAME / 本机网口拓扑推算 ens<slot>f<port>；
        //    都失败则继续走下面的原有链路（hccn_tool 等兜底保留）。
        if (hostRocePath_) {
            CommAddrType confAddrType = COMM_ADDR_TYPE_RESERVED;
            std::array<uint8_t, URMA_ENDPOINT_RAW_LEN> confAddrBytes{};
            if (GetDeviceIpFromHccnConf(phyDeviceId_, rankId_, confAddrType, confAddrBytes) == BM_OK) {
                desc.commAddr.type = confAddrType;
                std::memcpy(desc.commAddr.raws, confAddrBytes.data(), sizeof(desc.commAddr.raws));
                return BM_OK;
            }

            struct in_addr nicIpv4 {};
            if (GetIpViaGetifaddrs(phyDeviceId_, nicIpv4) == BM_OK) {
                desc.commAddr.type = COMM_ADDR_TYPE_IP_V4;
                desc.commAddr.addr = nicIpv4;
                return BM_OK;
            }
        }

        // 1) Try GetDeviceUBoEIpAddr (A5 hccn_tool syntax: -g -ip -i <dev> -d bond<dev>)
        CommAddrType addrType = COMM_ADDR_TYPE_RESERVED;
        std::array<uint8_t, URMA_ENDPOINT_RAW_LEN> addrBytes{};
        if (GetDeviceUBoEIpAddr(phyDeviceId_, rankId_, addrType, addrBytes) == BM_OK) {
            desc.commAddr.type = addrType;
            std::memcpy(desc.commAddr.raws, addrBytes.data(), sizeof(desc.commAddr.raws));
            return BM_OK;
        }

        // 2) Try hccn_tool with 910B3-compatible syntax: hccn_tool -i <dev> -ip -g
        struct in_addr ipv4 {};
        if (GetDeviceIpViaHccnTool(phyDeviceId_, ipv4) == BM_OK) {
            desc.commAddr.type = COMM_ADDR_TYPE_IP_V4;
            desc.commAddr.addr = ipv4;
            return BM_OK;
        }

        // 3) Last resort: MF_DEVICE_URMA_EID_FILE (devPhyId:IP per line)
        const char *eidPath = std::getenv("MF_DEVICE_URMA_EID_FILE");
        if (eidPath != nullptr && eidPath[0] != '\0') {
            char ipBuf[INET_ADDRSTRLEN]{};
            if (GetDeviceUrmaIpAddrFromFile(phyDeviceId_, rankId_, eidPath, ipBuf, sizeof(ipBuf)) == BM_OK) {
                if (inet_pton(AF_INET, ipBuf, &desc.commAddr.addr) == 1) {
                    desc.commAddr.type = COMM_ADDR_TYPE_IP_V4;
                    return BM_OK;
                }
            }
        }
    }

    BM_LOG_ERROR("cannot determine NPU-side IP for phyDeviceId=" << phyDeviceId_);
    return BM_INVALID_PARAM;
}

// ============================================================================
// OpenDevice / CloseDevice
// ============================================================================

Result DeviceRdmaHcommTransportManager::OpenDevice(const TransportOptions &options)
{
    std::lock_guard<std::mutex> guard(mutex_);
    if (opened_) {
        return BM_OK;
    }
    if (options.rankCount == 0 || options.rankId >= options.rankCount) {
        BM_LOG_ERROR("invalid rankCount or rankId");
        return BM_INVALID_PARAM;
    }

    // Ensure HCOMM library is loaded
    auto loadRet = HcommApiWrapper::LoadHcomm();
    if (loadRet != BM_OK) {
        BM_LOG_ERROR("DlHcommApi::LoadLibrary failed, ret: " << loadRet);
        return loadRet;
    }

    rankId_ = options.rankId;
    rankCount_ = options.rankCount;
    localNic_ = options.nic;
    scene_ = options.scene;
    // trans 的 recvEntity 用 rank 0、sendEntity 用 rankCount-1，据此判定本 entity 类型
    entityKind_ = (rankId_ == 0U) ? TRANS_ENTITY_RECV : TRANS_ENTITY_SEND;
    // 本 entity 的唯一实例号：sdid/devPhyId 在两端同号设备上取值相同、IP 也可能重复，
    // 只有实例号能唯一标识一次运行中的 entity，供 trans 场景拼 channel tag
    std::random_device rd;
    instanceId_ = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    instanceId_ ^= static_cast<uint64_t>(getpid()) << 16;
    instanceId_ ^= static_cast<uint64_t>(std::chrono::system_clock::now().time_since_epoch().count());

    // A5(950) 的 ROCE 没有 DEVICE 形态端点（AicpuTsRoceEndpoint 只支持 910B/910_93），走主机侧
    // RoCE：HOST 端点 + COMM_ENGINE_CPU + 主机侧 Nbi 提交（不下发 AICPU 算子）；其它 SoC 保持
    // 原有 DEVICE 形态实现，行为不变。
    hostRocePath_ = (VendorApi::Api()->GetSocName() == AscendSocType::ASCEND_950);

    const auto cfgRet = ResolveRoceChannelConfig();
    if (cfgRet != BM_OK) {
        return cfgRet;
    }

    // Get local device info
    auto ret = InitLocalDeviceInfo(phyDeviceId_, sdid_, serverId_, superPodId_);
    if (ret != BM_OK) {
        BM_LOG_ERROR("InitLocalDeviceInfo failed, rank=" << rankId_);
        return ret;
    }

    // Build local EndpointDesc and create HCOMM endpoint (always RoCE)
    EndpointDesc desc{};
    ret = BuildLocalEndpointDesc(desc);
    if (ret != BM_OK) {
        return ret;
    }
    EndpointHandle handle = nullptr;
    ret = hcommApi_.CreateEndpoint(desc, handle);
    if (ret != 0) {
        BM_LOG_ERROR("HcommEndpointCreate failed, ret: " << ret);
        return BM_DL_FUNCTION_FAILED;
    }
    localEndpoint_ = handle;
    localEndpointDesc_ = desc;
    BM_LOG_INFO("HcommEndpointCreate success, handle=" << handle << " protocol=ROCE addrType=" << desc.commAddr.type);

    if (hostRocePath_) {
        // 取本端监听端口，随 private data 交换给对端建 channel 用；
        // libhcomm 未提供该符号时回退为 0（DEVICE 形态不需要端口交换）。
        ResolveLocalListenPort();
    }

    // Load AICPU kernel (仅 DEVICE 形态的 launch 需要；A5 host RoCE 数据面走主机侧 Nbi，不用算子，
    // 因此这里缺 kernel 文件/加载失败时不应阻塞 host 路径)
    ret = LoadDeviceKernel();
    if (ret != BM_OK) {
        if (hostRocePath_) {
            BM_LOG_WARN("LoadDeviceKernel failed, ret: " << ret
                                                         << ", but A5 host RoCE path does not use the AICPU kernel,"
                                                            " continue.");
        } else {
            BM_LOG_ERROR("LoadDeviceKernel failed, ret: " << ret);
            (void)hcommApi_.DestroyEndpoint(localEndpoint_);
            localEndpoint_ = nullptr;
            return ret;
        }
    }

    openGeneration_ = std::make_shared<OpenGeneration>();
    openGeneration_->id = 1;
    opened_ = true;
    BM_LOG_INFO("DeviceRdmaHcommTransportManager OpenDevice success, rank: "
                << rankId_ << " rankCount: " << rankCount_ << " protocol: ROCE" << " nic: " << localNic_);
    return BM_OK;
}

Result DeviceRdmaHcommTransportManager::ResolveRoceChannelConfig()
{
    if (hostRocePath_) {
        channelNum_ = MfEnvUtil::GetOptionalUintOrDefault(env::MF_HYBM_RDMA_CHANNEL_NUM, 4u);
        if (channelNum_ == 0 || channelNum_ > DEVICE_RDMA_HCOMM_MAX_CHANNEL_NUM) {
            BM_LOG_ERROR("invalid MF_HYBM_RDMA_CHANNEL_NUM: " << channelNum_ << ", expected 1.."
                                                              << DEVICE_RDMA_HCOMM_MAX_CHANNEL_NUM
                                                              << " (must match on both peers)");
            return BM_INVALID_PARAM;
        }
        if (channelNum_ > 1) {
            BM_LOG_INFO("A5 host RoCE multi-channel enabled, channels per peer: " << channelNum_);
        }
    } else {
        channelNum_ = 1;
    }

    // RoCE channel 优先级参数只解析一次：qos 有效时不再读 tc/sl 环境变量（避免两套配置同时下发）；
    // A2 上 HCOMM 不做 qos 映射，qos 无意义，仍按 tc/sl 处理。
    channelQos_ = ResolveChannelQos();
    if (hostRocePath_ && channelQos_ != DEVICE_RDMA_HCOMM_QOS_UNSET) {
        // desc 里仍填默认 tc/sl 占位（HCOMM 会按 qos 覆盖），不读 HCCL_RDMA_TC/SL
        channelTc_ = DEVICE_RDMA_HCOMM_DEFAULT_TC;
        channelSl_ = DEVICE_RDMA_HCOMM_DEFAULT_SL;
        BM_LOG_INFO("RoCE channel qos: " << channelQos_
                                         << " (overrides tc/sl on 950/960), hostRoce: " << hostRocePath_);
        return BM_OK;
    }
    if (channelQos_ != DEVICE_RDMA_HCOMM_QOS_UNSET) {
        BM_LOG_WARN("environment variable "
                    << DEVICE_RDMA_QOS_ENV << " is not supported on current device, ignored; use " << DEVICE_RDMA_TC_ENV
                    << "/" << DEVICE_RDMA_SL_ENV << " instead");
    }
    ResolveChannelTcSl(channelTc_, channelSl_);
    BM_LOG_INFO("RoCE channel tc: " << channelTc_ << ", sl: " << channelSl_ << ", hostRoce: " << hostRocePath_);
    return BM_OK;
}

void DeviceRdmaHcommTransportManager::ResolveLocalListenPort()
{
    uint32_t listenPort = 0;
    auto portRet = DlHcommApi::HcommEndpointGetListenPort(localEndpoint_, &listenPort);
    if (portRet == 0) {
        localListenPort_ = listenPort;
        BM_LOG_INFO("local endpoint listen port: " << localListenPort_);
        return;
    }
    BM_LOG_WARN("HcommEndpointGetListenPort unavailable, ret=" << portRet << ", fallback to port 0");
}

void DeviceRdmaHcommTransportManager::ReleaseDeviceTransferBuffers(DeviceTransferBuffers &buffers)
{
    if (buffers.dstList != nullptr) {
        (void)VendorApi::Api()->Free(buffers.dstList);
    }
    buffers.dstList = nullptr;
    buffers.srcList = nullptr;
    buffers.lenList = nullptr;
}

// ============================================================================
// CloseDevice
// ============================================================================

Result DeviceRdmaHcommTransportManager::CloseDevice()
{
    std::lock_guard<std::mutex> guard(mutex_);
    if (!opened_) {
        return BM_OK;
    }
    Result finalRet = BM_OK;

    // Destroy all peer resources
    for (auto &item : remoteRanks_) {
        // Unimport peer descriptors from the HCOMM endpoint before tearing down,
        // so the endpoint table does not carry stale entries across reopen.
        for (const auto &desc : item.second.importedDescs) {
            if (desc.empty()) {
                continue;
            }
            (void)hcommApi_.RawMemUnimport(localEndpoint_, desc.data(), static_cast<uint32_t>(desc.size()));
        }
        auto ret = DestroyPeerResources(item.first);
        if (ret != BM_OK && finalRet == BM_OK) {
            finalRet = ret;
        }
    }
    remoteRanks_.clear();

    // Unregister local memory
    for (auto &item : localRegistrations_) {
        if (item.second.handle != nullptr) {
            auto ret = hcommApi_.RawMemUnreg(localEndpoint_, item.second.handle);
            if (ret != 0 && finalRet == BM_OK) {
                finalRet = BM_DL_FUNCTION_FAILED;
            }
        }
    }
    localRegistrations_.clear();

    // Clean up all CompletionContexts (notify/stream/pending)
    for (auto &ctx : registry_) {
        if (ctx == nullptr) {
            continue;
        }
        if (ctx->notifyHcommHandle != nullptr) {
            (void)hcommApi_.RawMemUnreg(localEndpoint_, ctx->notifyHcommHandle);
            ctx->notifyHcommHandle = nullptr;
        }
        for (auto &pt : ctx->pendingTransfers) {
            ReleaseDeviceTransferBuffers(pt.buffers);
        }
        ctx->pendingTransfers.clear();
        if (ctx->notify != nullptr) {
            (void)VendorApi::Api()->DestroyNotify(ctx->notify);
            ctx->notify = nullptr;
        }
        // ctx->stream is a thread-local shared FAST stream owned by HybmStreamManager;
        // it must NOT be destroyed here (device_urma does the same).
        ctx->stream = nullptr;
    }
    registry_.clear();
    openGeneration_.reset();

    // Destroy local endpoint
    if (localEndpoint_ != nullptr) {
        auto ret = hcommApi_.DestroyEndpoint(localEndpoint_);
        if (ret != 0 && finalRet == BM_OK) {
            finalRet = BM_DL_FUNCTION_FAILED;
        }
        localEndpoint_ = nullptr;
    }

    deviceKernelHandle_ = nullptr;
    deviceFuncHandles_ = DeviceFuncHandles{};
    opened_ = false;
    BM_LOG_INFO("DeviceRdmaHcommTransportManager CloseDevice");
    return finalRet;
}

// ============================================================================
// Memory registration
// ============================================================================

Result DeviceRdmaHcommTransportManager::RegisterMemoryRegion(const TransportMemoryRegion &mr)
{
    std::lock_guard<std::mutex> guard(mutex_);
    if (!opened_) {
        BM_LOG_ERROR("transport not opened");
        return BM_ERROR;
    }
    if (!IsValidMem(mr)) {
        BM_LOG_ERROR("invalid memory region");
        return BM_INVALID_PARAM;
    }

    auto it = localRegistrations_.find(mr.addr);
    if (it != localRegistrations_.end()) {
        it->second.refCount++;
        return BM_OK;
    }

    uint64_t regAddr = 0;
    CommMemType memType = COMM_MEM_TYPE_INVALID;
    ResolveRegMemTarget(mr, regAddr, memType);

    HcommCommMem hcommMem{};
    hcommMem.type = memType;
    hcommMem.addr = reinterpret_cast<void *>(regAddr);
    hcommMem.size = mr.size;

    HcommMemHandle handle = nullptr;
    auto ret = hcommApi_.RawMemReg(localEndpoint_, std::to_string(mr.addr).c_str(), hcommMem, handle);
    if (ret != 0) {
        BM_LOG_ERROR("HcommMemReg failed, addr: 0x" << std::hex << regAddr << " ret: " << ret);
        return BM_DL_FUNCTION_FAILED;
    }

    LocalMemEntry entry{};
    entry.handle = handle;
    entry.addr = regAddr;
    entry.size = mr.size;
    entry.refCount = 1;
    localRegistrations_.emplace(mr.addr, entry);

    BM_LOG_INFO("HcommMemReg success, addr: 0x" << std::hex << regAddr << " handle: " << handle);
    return BM_OK;
}

void DeviceRdmaHcommTransportManager::ResolveRegMemTarget(const TransportMemoryRegion &mr, uint64_t &regAddr,
                                                          CommMemType &memType) const
{
    // Follow device_urma pattern: convert HVA to DVA for DRAM memory.
    // host RoCE 形态不走这个转换：DRAM/ACL_DRAM 就是主机内存，直接用 HVA + COMM_MEM_TYPE_HOST 注册，
    // HCOMM/HCCP 内部自己做 HVA->设备地址转换；传 HalHostRegister 的 DVA 反而会注册失败。
    regAddr = mr.addr;
    memType = (mr.flags & REG_MR_FLAG_HBM) ? COMM_MEM_TYPE_DEVICE : COMM_MEM_TYPE_HOST;
    if (hostRocePath_ || (mr.flags & (REG_MR_FLAG_DRAM | REG_MR_FLAG_ACL_DRAM)) == 0) {
        return;
    }
    const uint64_t dva = HybmVaManager::GetInstance().TransformVa(mr.addr, HVM_HVA, HVM_DVA);
    if (dva == 0 || dva == HVM_INVALID_VA) {
        BM_LOG_WARN("DRAM addr 0x" << std::hex << mr.addr << " has no DVA mapping, using HVA");
        return;
    }
    regAddr = dva;
    memType = COMM_MEM_TYPE_DEVICE;
    BM_LOG_INFO("DRAM addr 0x" << std::hex << mr.addr << " mapped to DVA 0x" << dva << std::dec);
}

Result DeviceRdmaHcommTransportManager::UnregisterMemoryRegion(uint64_t addr)
{
    std::lock_guard<std::mutex> guard(mutex_);
    auto it = localRegistrations_.find(addr);
    if (it == localRegistrations_.end()) {
        BM_LOG_WARN("addr not registered: " << std::hex << addr);
        return BM_OK;
    }
    if (it->second.refCount > 1) {
        it->second.refCount--;
        return BM_OK;
    }

    auto ret = hcommApi_.RawMemUnreg(localEndpoint_, it->second.handle);
    if (ret != 0) {
        BM_LOG_ERROR("HcommMemUnreg failed, addr: " << std::hex << addr << " ret: " << ret);
        return BM_DL_FUNCTION_FAILED;
    }
    localRegistrations_.erase(it);
    return BM_OK;
}

bool DeviceRdmaHcommTransportManager::QueryHasRegistered(uint64_t addr, uint64_t size)
{
    std::lock_guard<std::mutex> guard(mutex_);
    // Range match (consistent with legacy native RDMA / URMA / host_hcom):
    // a sub-range inside a registered region counts as registered.
    for (const auto &[regAddr, entry] : localRegistrations_) {
        if (addr >= regAddr && (addr - regAddr) <= entry.size && size <= entry.size - (addr - regAddr)) {
            return true;
        }
    }
    return false;
}

Result DeviceRdmaHcommTransportManager::QueryMemoryKey(uint64_t addr, TransportMemoryKey &key)
{
    std::lock_guard<std::mutex> guard(mutex_);
    auto it = localRegistrations_.find(addr);
    if (it == localRegistrations_.end()) {
        BM_LOG_ERROR("addr not registered: " << std::hex << addr);
        return BM_INVALID_PARAM;
    }

    void *memDesc = nullptr;
    uint32_t descLen = 0;
    auto ret = hcommApi_.RawMemExport(localEndpoint_, it->second.handle, memDesc, descLen);
    if (ret != 0) {
        BM_LOG_ERROR("HcommMemExport failed, addr: " << std::hex << addr << " ret: " << ret);
        return BM_DL_FUNCTION_FAILED;
    }

    // HCOMM mem descriptor lives in slots [0, TRANS_KEY_DEV_SLOT2); slot 2 holds metadata; slot 3+ holds flag data.
    constexpr uint32_t maxDescBytes = TRANS_KEY_DEV_SLOT2 * sizeof(uint64_t);
    if (descLen > maxDescBytes) {
        BM_LOG_ERROR("HcommMemExport descriptor too large, addr: " << std::hex << addr << " descLen: " << descLen
                                                                   << " max: " << maxDescBytes);
        return BM_ERROR;
    }
    key.ResizeWords(TRANS_KEY_DEV_SLOT3);
    std::memcpy(key.ByteData(), memDesc, descLen);
    // Store metadata in slot 2 via HcommKeyMeta struct (device_urma-compatible pattern)
    auto &meta = HcommKeyMetaAt(key);
    meta.addr = it->second.addr;
    meta.size = it->second.size;
    meta.descLen = static_cast<uint64_t>(descLen);
    // gvaBase must be the peer's GVA base (not HVA). addr here is the HVA
    // (realSlice->vAddress_), so translate HVA->GVA; in the HBM model GVA==HVA
    // and TransformVa returns the original value.
    const uint64_t peerGva = HybmVaManager::GetInstance().TransformVa(addr, HVM_HVA, HVM_GVA);
    meta.gvaBase = (peerGva != 0 && peerGva != HVM_INVALID_VA) ? peerGva : addr;

    BM_LOG_DEBUG("QueryMemoryKey addr=0x" << std::hex << addr << " export descLen=" << descLen << std::dec);
    return BM_OK;
}

void DeviceRdmaHcommTransportManager::UpdateMemoryKey(TransportMemoryKey &key, void *addr)
{
    if (addr != nullptr) {
        EnsureHcommKeyMeta(key);
        auto &meta = HcommKeyMetaAt(key);
        meta.addr = reinterpret_cast<uint64_t>(addr);
        // gvaBase shares its origin with addr: QueryMemoryKey derives it from the reverse HVA lookup (the owner GVA
        // under multiple entities), so it has to be rewritten as well; otherwise the offset base of
        // ConvertRemoteGvaToDva (rGva - peerGva) would not match the data-plane address.
        meta.gvaBase = reinterpret_cast<uint64_t>(addr);
    }
}

// ============================================================================
// Connection prepare
// ============================================================================

Result DeviceRdmaHcommTransportManager::Prepare(const HybmTransPrepareOptions &options)
{
    std::lock_guard<std::mutex> guard(mutex_);
    if (!opened_) {
        BM_LOG_ERROR("transport not opened");
        return BM_ERROR;
    }

    std::vector<HcommChannelReadyPeer> createdChannels;
    std::set<uint32_t> pendingCreatedPeerRanks;

    for (const auto &item : options.options) {
        const uint32_t peerRank = item.first;
        if (peerRank >= rankCount_) {
            BM_LOG_ERROR("invalid peerRank: " << peerRank);
            return BM_INVALID_PARAM;
        }
        if (peerRank == rankId_) {
            continue;
        }

        // 私有数据按形态分流：DEVICE 用 v1（与 master 一致），A5 host RoCE 用 v2。
        RdmaHcommPeerPrivateInfo peerData{};
        const auto parseRet = ParsePeerPrivateData(peerRank, item.second.privateData.key, peerData);
        if (parseRet != BM_OK) {
            return parseRet;
        }

        // trans 的 self connection（连接本地 store server 的控制面连接）：对端实例号即本端，
        // 两端 tag 必然对不上，建 RDMA channel 只会等到超时，直接跳过。
        if (scene_ == HYBM_SCENE_TRANS && peerData.instanceId == instanceId_) {
            BM_LOG_INFO("Prepare: skip self peer rank=" << peerRank);
            continue;
        }

        // 如果有远端内存 key，先 import，再创建通道
        // 如果没有（对端尚未注册内存），等 UpdateRankOptions 带 memKeys 后再处理
        if (!item.second.memKeys.empty()) {
            auto ret = ImportPeerMems(peerRank, item.second.memKeys);
            if (ret != BM_OK) {
                BM_LOG_ERROR("ImportPeerMems failed for peer: " << peerRank << " ret: " << ret);
                (void)RollbackPendingPrepareResourcesLocked(pendingCreatedPeerRanks);
                return ret;
            }
            BM_LOG_DEBUG("Prepare has memKeys for rank=" << peerRank << ", creating channel now");
            // 复用已有 channel/thread 不算本轮新建，避免失败回滚误拆已连通的 peer
            auto preIt = remoteRanks_.find(peerRank);
            const bool createdNow =
                preIt == remoteRanks_.end() || (preIt->second.channel == 0 && preIt->second.thread == 0);
            ret = CreatePeerResources(peerRank, peerData);
            if (ret != BM_OK) {
                BM_LOG_ERROR("CreatePeerResources failed for peer: " << peerRank);
                (void)RollbackPendingPrepareResourcesLocked(pendingCreatedPeerRanks);
                return ret;
            }
            if (createdNow) {
                pendingCreatedPeerRanks.insert(peerRank);
                AppendPeerChannels(peerRank, createdChannels);
            }
        }
    }
    // 本轮新建的 channel 建完后统一等 ready，再返回
    if (!createdChannels.empty()) {
        auto waitRet = HcommApiWrapper::WaitForChannelsReady(createdChannels, CHANNEL_READY_TIMEOUT_BASE, rankId_);
        if (waitRet != BM_OK) {
            BM_LOG_ERROR("Prepare unified WaitForChannelsReady failed, rank: "
                         << rankId_ << " channels: " << createdChannels.size() << " ret: " << waitRet);
            (void)RollbackPendingPrepareResourcesLocked(pendingCreatedPeerRanks);
            return waitRet;
        }
    }
    return BM_OK;
}

Result DeviceRdmaHcommTransportManager::ParsePeerPrivateData(uint32_t peerRank, const TransportMemoryKey &privKey,
                                                             RdmaHcommPeerPrivateInfo &peerData) const
{
    if (hostRocePath_) {
        RdmaHcommPrivateDataHost hostData{};
        if (!ReadStructFromKey(privKey, hostData) || hostData.magic != RDMA_HCOMM_PRIVATE_DATA_MAGIC ||
            hostData.version != RDMA_HCOMM_PRIVATE_DATA_VERSION_HOST) {
            BM_LOG_ERROR("invalid host private data from peer: " << peerRank << " bytes: " << privKey.ByteSize());
            return BM_INVALID_PARAM;
        }
        peerData.addrType = hostData.addrType;
        std::memcpy(peerData.addrBytes, hostData.addrBytes, sizeof(peerData.addrBytes));
        peerData.devPhyId = hostData.devPhyId;
        peerData.sdid = hostData.sdid;
        peerData.listenPort = hostData.listenPort;
        peerData.entityKind = hostData.entityKind;
        peerData.instanceId = hostData.instanceId;
        return BM_OK;
    }
    RdmaHcommPrivateData devData{};
    if (!ReadStructFromKey(privKey, devData) || devData.magic != RDMA_HCOMM_PRIVATE_DATA_MAGIC ||
        devData.version != RDMA_HCOMM_PRIVATE_DATA_VERSION) {
        BM_LOG_ERROR("invalid private data from peer: " << peerRank << " bytes: " << privKey.ByteSize());
        return BM_INVALID_PARAM;
    }
    peerData.addrType = devData.addrType;
    std::memcpy(peerData.addrBytes, devData.addrBytes, sizeof(peerData.addrBytes));
    peerData.devPhyId = devData.devPhyId;
    peerData.sdid = devData.sdid;
    peerData.entityKind = devData.entityKind;
    peerData.instanceId = devData.instanceId;
    return BM_OK;
}

void DeviceRdmaHcommTransportManager::AppendPeerChannels(uint32_t peerRank,
                                                         std::vector<HcommChannelReadyPeer> &peers) const
{
    auto it = remoteRanks_.find(peerRank);
    if (it == remoteRanks_.end() || it->second.channel == 0) {
        return;
    }
    if (it->second.channels.empty()) {
        peers.push_back({it->second.channel, peerRank});
        return;
    }
    for (auto handle : it->second.channels) {
        peers.push_back({handle, peerRank});
    }
}

void DeviceRdmaHcommTransportManager::CollectReadyChannels(std::vector<HcommChannelReadyPeer> &peers,
                                                           uint32_t excludeRank) const
{
    peers.clear();
    peers.reserve(remoteRanks_.size());
    for (const auto &item : remoteRanks_) {
        if (item.first == excludeRank) {
            continue;
        }
        AppendPeerChannels(item.first, peers);
    }
}

Result DeviceRdmaHcommTransportManager::BuildRemoteEndpointDesc(const RdmaHcommPeerPrivateInfo &peerData,
                                                                EndpointDesc &remoteDesc) const
{
    remoteDesc = {};
    remoteDesc.protocol = COMM_PROTOCOL_ROCE;
    remoteDesc.commAddr.type = peerData.addrType;
    std::memcpy(remoteDesc.commAddr.raws, peerData.addrBytes, sizeof(remoteDesc.commAddr.raws));
    if (hostRocePath_) {
        remoteDesc.loc.locType = ENDPOINT_LOC_TYPE_HOST;
        remoteDesc.loc.host.id = 0; // 同本端：HOST 形态不写 device.*（union 会覆盖 host.id）
        return BM_OK;
    }
    remoteDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    remoteDesc.loc.device.devPhyId = peerData.devPhyId;
    remoteDesc.loc.device.superDevId = peerData.sdid;
    remoteDesc.loc.device.serverIdx = serverId_;
    remoteDesc.loc.device.superPodIdx = superPodId_;
    return BM_OK;
}

Result DeviceRdmaHcommTransportManager::CreatePeerResources(uint32_t peerRank, const RdmaHcommPeerPrivateInfo &peerData)
{
    auto &state = remoteRanks_[peerRank];

    EndpointDesc remoteDesc{};
    auto ret = BuildRemoteEndpointDesc(peerData, remoteDesc);
    if (ret != BM_OK) {
        return ret;
    }

    // 重复 Prepare 时校验对端 endpoint 是否变化，不支持热替换
    if (state.channel != 0 || state.thread != 0) {
        if (std::memcmp(&state.remoteEndpointDesc, &remoteDesc, sizeof(EndpointDesc)) != 0) {
            BM_LOG_ERROR("Prepare peer endpoint desc changed but hot-replace not supported, localRank: "
                         << rankId_ << " peer: " << peerRank);
            return BM_INVALID_PARAM;
        }
        BM_LOG_DEBUG("Prepare reusing existing channel/thread for peer: " << peerRank);
        return BM_OK;
    }
    state.remoteEndpointDesc = remoteDesc;

    // Allocate thread
    ThreadHandle threadHandle = 0;
    // HOST 形态的 endpoint 必须搭配 COMM_ENGINE_CPU：channel 层据此选 HostCpuRoceChannel
    const CommEngine threadEngine = hostRocePath_ ? COMM_ENGINE_CPU : COMM_ENGINE_AICPU_TS;
    ret = HcommApiWrapper::AllocThread(threadEngine, DEFAULT_NOTIFY_NUM, threadHandle);
    if (ret != 0) {
        BM_LOG_ERROR("HcommThreadAlloc failed for peer: " << peerRank << " ret: " << ret);
        return BM_DL_FUNCTION_FAILED;
    }
    state.thread = threadHandle;

    // channelName 是 HCOMM 的 socket 配对 tag：两端必须一致，且同一对端的多条 channel 不能重名。
    const std::string channelNameBase = BuildPeerChannelName(peerRank, peerData);
    HcommChannelDesc chDesc = BuildPeerChannelDesc(peerRank, peerData, remoteDesc, channelNameBase);

    ret = CreatePeerChannelSet(state, peerRank, chDesc, channelNameBase, threadHandle);
    if (ret != BM_OK) {
        return ret;
    }

    // 这里只创建 channel，不等 ready；ready 由 ConnectRank(peerRank) 单独等待。
    BM_LOG_INFO("CreatePeerResources created channels for peer: "
                << peerRank << " thread: " << threadHandle << " count: " << state.channels.size()
                << " first: " << state.channel << " tag: " << channelNameBase << " role: "
                << (chDesc.role == HCOMM_SOCKET_ROLE_CLIENT ? "CLIENT" : "SERVER") << " port: " << chDesc.port);
    return BM_OK;
}

std::string DeviceRdmaHcommTransportManager::BuildPeerChannelName(uint32_t peerRank,
                                                                  const RdmaHcommPeerPrivateInfo &peerData) const
{
    // trans 的本地 rank 是 0/1023 不对称，改用两端交换的实例号排序 + 较小一侧的 entity 类型拼名。
    if (scene_ == HYBM_SCENE_TRANS) {
        const bool localIsLower = instanceId_ <= peerData.instanceId;
        const uint64_t lowerId = localIsLower ? instanceId_ : peerData.instanceId;
        const uint64_t higherId = localIsLower ? peerData.instanceId : instanceId_;
        const uint32_t lowerKind = localIsLower ? entityKind_ : peerData.entityKind;
        const std::string name = "hybm_" + std::to_string(lowerId) + "_" + std::to_string(higherId) +
                                 (lowerKind == TRANS_ENTITY_RECV ? "_recv" : "_send");
        BM_LOG_INFO("CreatePeerResources: trans channel tag=" << name << " for peer rank=" << peerRank);
        return name;
    }
    const uint32_t lowerRank = (rankId_ < peerRank) ? rankId_ : peerRank;
    const uint32_t higherRank = (rankId_ < peerRank) ? peerRank : rankId_;
    return "hybm_" + std::to_string(lowerRank) + "_" + std::to_string(higherRank);
}

HcommChannelDesc DeviceRdmaHcommTransportManager::BuildPeerChannelDesc(uint32_t peerRank,
                                                                       const RdmaHcommPeerPrivateInfo &peerData,
                                                                       const EndpointDesc &remoteDesc,
                                                                       const std::string &channelName) const
{
    HcommChannelDesc chDesc{};
    HcommChannelDescInit(&chDesc, 1);
    chDesc.role = (rankId_ > peerRank) ? HCOMM_SOCKET_ROLE_CLIENT : HCOMM_SOCKET_ROLE_SERVER;
    chDesc.remoteEndpoint = remoteDesc;
    chDesc.notifyNum = 1;
    chDesc.exchangeAllMems = true;
    chDesc.channelName = channelName.c_str();
    chDesc.roceAttr.tc = static_cast<uint8_t>(channelTc_);
    chDesc.roceAttr.sl = static_cast<uint8_t>(channelSl_);
    chDesc.roceAttr.queueNum = 1;

    if (hostRocePath_) {
        // A5 host RoCE：channel desc 升到 ABI v4（仅该路径）
        UpgradeChannelDescToV4(chDesc);
        // 显式设置重传参数，不设会留下 0xFF 的脏值
        chDesc.roceAttr.retryCnt = DEVICE_RDMA_HCOMM_DEFAULT_RETRY_CNT;
        chDesc.roceAttr.retryInterval = DEVICE_RDMA_HCOMM_DEFAULT_RETRY_INTERVAL_MS;
        // A5/950：qos 已配置时由 HCOMM 换算成 sl/tc 并覆盖上面的 roceAttr；未配置则沿用 tc/sl
        chDesc.qos = channelQos_;
        // port 语义是「监听端口或目标端口」：SERVER 用本端监听端口，CLIENT 用对端监听端口
        chDesc.port =
            static_cast<uint16_t>(chDesc.role == HCOMM_SOCKET_ROLE_SERVER ? localListenPort_ : peerData.listenPort);
        BM_LOG_INFO("CreatePeerResources: role=" << (chDesc.role == HCOMM_SOCKET_ROLE_SERVER ? "SERVER" : "CLIENT")
                                                 << " localPort=" << localListenPort_ << " peerListenPort="
                                                 << peerData.listenPort << " for peer rank=" << peerRank);
        return chDesc;
    }
    // A2/910B：HCOMM 不做 qos→sl/tc 映射，qos 无意义；显式置 unset，优先级完全由 tc/sl 决定
    chDesc.qos = DEVICE_RDMA_HCOMM_QOS_UNSET;
    // Set port from peer's listen port (critical for QP to enter RTS state)
    chDesc.port = static_cast<uint16_t>(peerData.listenPort);
    return chDesc;
}

Result DeviceRdmaHcommTransportManager::CreatePeerChannelSet(RemoteRankState &state, uint32_t peerRank,
                                                             HcommChannelDesc chDesc,
                                                             const std::string &channelNameBase,
                                                             ThreadHandle threadHandle)
{
    // HOST 形态的 channel 必须用 COMM_ENGINE_CPU，DEVICE 形态用 COMM_ENGINE_AICPU
    const CommEngine channelEngine = hostRocePath_ ? COMM_ENGINE_CPU : COMM_ENGINE_AICPU;
    state.channels.clear();
    state.channelNames.clear();
    state.channels.reserve(channelNum_);
    state.channelNames.reserve(channelNum_);
    for (uint32_t lane = 0; lane < channelNum_; ++lane) {
        state.channelNames.push_back(lane == 0 ? channelNameBase : channelNameBase + "-" + std::to_string(lane));
        HcommChannelDesc laneDesc = chDesc;
        laneDesc.channelName = state.channelNames.back().c_str();
        ChannelHandle channelHandle = 0;
        const auto createRet = hcommApi_.CreateChannel(localEndpoint_, channelEngine, laneDesc, channelHandle);
        if (createRet == BM_OK && channelHandle != 0) {
            state.channels.push_back(channelHandle);
            continue;
        }
        BM_LOG_ERROR("HcommChannelCreate failed for peer: "
                     << peerRank << " lane: " << lane << " ret: " << createRet << " tag: " << state.channelNames.back()
                     << " channelNum: " << channelNum_ << " role: "
                     << (chDesc.role == HCOMM_SOCKET_ROLE_CLIENT ? "CLIENT" : "SERVER") << " port: " << chDesc.port);
        for (auto handle : state.channels) {
            (void)hcommApi_.DestroyChannel(handle);
        }
        state.channels.clear();
        state.channelNames.clear();
        state.channel = 0;
        (void)HcommApiWrapper::FreeThread(threadHandle);
        state.thread = 0;
        return BM_DL_FUNCTION_FAILED;
    }
    if (state.channels.empty()) {
        BM_LOG_ERROR("HcommChannelCreate returned no channel for peer: " << peerRank);
        (void)HcommApiWrapper::FreeThread(threadHandle);
        state.thread = 0;
        return BM_DL_FUNCTION_FAILED;
    }
    state.channel = state.channels[0];
    return BM_OK;
}

Result DeviceRdmaHcommTransportManager::RollbackPendingPrepareResourcesLocked(const std::set<uint32_t> &peerRanks)
{
    for (auto peerRank : peerRanks) {
        auto it = remoteRanks_.find(peerRank);
        if (it == remoteRanks_.end()) {
            continue;
        }
        for (const auto &desc : it->second.importedDescs) {
            if (desc.empty()) {
                continue;
            }
            auto ret = hcommApi_.RawMemUnimport(localEndpoint_, desc.data(), static_cast<uint32_t>(desc.size()));
            if (ret != BM_OK) {
                BM_LOG_WARN("Prepare rollback RawMemUnimport failed for peer: " << peerRank << " ret: " << ret);
            }
        }
        auto ret = DestroyPeerResources(peerRank);
        if (ret != BM_OK) {
            BM_LOG_ERROR("Prepare rollback destroy peer resources failed, rank: " << rankId_ << " peer: " << peerRank
                                                                                  << " ret: " << ret);
            continue;
        }
        remoteRanks_.erase(peerRank);
    }
    return BM_OK;
}

Result DeviceRdmaHcommTransportManager::ConnectRank(uint32_t rankId)
{
    std::lock_guard<std::mutex> guard(mutex_);
    if (!opened_) {
        BM_LOG_ERROR("device_rdma ConnectRank failed: transport not opened");
        return BM_ERROR;
    }
    if (rankId >= rankCount_) {
        BM_LOG_ERROR("device_rdma ConnectRank rank out of range: " << rankId << " rankCount: " << rankCount_);
        return BM_INVALID_PARAM;
    }

    // 等当前已创建的全部 peer channel。
    // 每轮轮询所有 pending channel，避免只阻塞一条时两端选到不同首条 channel 形成环。
    std::vector<HcommChannelReadyPeer> channelPeers;
    CollectReadyChannels(channelPeers, rankId_);
    if (channelPeers.empty()) {
        return BM_OK;
    }
    const auto timeout = CHANNEL_READY_TIMEOUT_BASE + CHANNEL_READY_TIMEOUT_PER_RANK * channelPeers.size();
    return HcommApiWrapper::WaitForChannelsReady(channelPeers, timeout, rankId_);
}

Result DeviceRdmaHcommTransportManager::DestroyPeerResources(uint32_t peerRank)
{
    auto it = remoteRanks_.find(peerRank);
    if (it == remoteRanks_.end()) {
        return BM_OK;
    }
    auto &state = it->second;

    // stream/notify/context are per-thread (CompletionContext), not per-peer.
    // They are destroyed in CloseDevice via registry_ cleanup.
    DestroyPeerChannels(state);
    if (state.thread != 0) {
        (void)HcommApiWrapper::FreeThread(state.thread);
        state.thread = 0;
    }
    return BM_OK;
}

void DeviceRdmaHcommTransportManager::DestroyPeerChannels(RemoteRankState &state)
{
    if (!state.channels.empty()) {
        for (auto handle : state.channels) {
            (void)hcommApi_.DestroyChannel(handle);
        }
        state.channels.clear();
        state.channelNames.clear();
        state.channel = 0;
        return;
    }
    if (state.channel != 0) {
        (void)hcommApi_.DestroyChannel(state.channel);
        state.channel = 0;
    }
}

Result DeviceRdmaHcommTransportManager::ImportPeerMems(uint32_t peerRank,
                                                       const std::vector<TransportMemoryKey> &memKeys)
{
    // 幂等按「已导入区间」判断：一个 peer 可能导出多块内存（如 DRAM + HBM），
    auto &state = remoteRanks_[peerRank];

    for (const auto &key : memKeys) {
        if (key.keys.size() < TRANS_KEY_DEV_SLOT2 + KEY_SIZE) {
            BM_LOG_DEBUG("ImportPeerMems skip rank=" << peerRank << " key too small: " << key.keys.size());
            continue;
        }
        // Read metadata from slot 2 via HcommKeyMeta struct; fall back to the legacy slot index if empty
        const auto &meta = HcommKeyMetaAt(key);
        uint64_t peerAddr = meta.addr;
        uint64_t peerSize = meta.size;
        if (peerAddr == 0 || peerSize == 0) {
            if (HCOMM_KEY_LEGACY_ADDR_IDX < key.keys.size() && HCOMM_KEY_LEGACY_SIZE_IDX < key.keys.size()) {
                peerAddr = key.keys[HCOMM_KEY_LEGACY_ADDR_IDX];
                peerSize = key.keys[HCOMM_KEY_LEGACY_SIZE_IDX];
            }
            if (peerAddr == 0 || peerSize == 0) {
                continue;
            }
        }
        const uint64_t descLen = meta.descLen;
        const uint64_t gvaBase = meta.gvaBase;
        BM_LOG_DEBUG("ImportPeerMems rank=" << peerRank << " peerAddr=0x" << std::hex << peerAddr << " peerSize=0x"
                                            << peerSize << " descLen=" << std::dec << descLen);

        if (peerAddr == 0 || peerSize == 0 || descLen == 0) {
            BM_LOG_DEBUG("ImportPeerMems skip rank=" << peerRank << " (no valid HCOMM descriptor in memKeys)");
            continue;
        }
        if (descLen > key.ByteSize()) {
            BM_LOG_ERROR("ImportPeerMems rank=" << peerRank << " descLen: " << descLen
                                                << " exceeds key bytes: " << key.ByteSize());
            return BM_INVALID_PARAM;
        }

        const void *memDesc = key.ByteData();
        const auto *descBegin = static_cast<const uint8_t *>(memDesc);
        // importedDescs 已保存每份已导入 desc 的字节，直接复用它做去重。
        const bool descImported =
            std::any_of(state.importedDescs.begin(), state.importedDescs.end(),
                        [descBegin, descLen](const std::vector<uint8_t> &imported) {
                            return imported.size() == descLen && std::memcmp(imported.data(), descBegin, descLen) == 0;
                        });
        if (descImported) {
            continue;
        }

        BM_LOG_DEBUG("ImportPeerMems descLen=" << descLen << " meta={addr=0x" << std::hex << meta.addr << " size=0x"
                                               << meta.size << " descLen=" << std::dec << meta.descLen << " gvaBase=0x"
                                               << std::hex << meta.gvaBase << std::dec << "}");

        HcommCommMem outMem{};
        auto ret = RawMemImportWithRetry(localEndpoint_, memDesc, static_cast<uint32_t>(descLen), peerRank, outMem);
        if (ret != 0) {
            BM_LOG_ERROR("HcommMemImport failed for peer: " << peerRank << " ret: " << ret);
            return BM_DL_FUNCTION_FAILED;
        }
        BM_LOG_DEBUG("ImportPeerMems success for rank=" << peerRank << " outMem addr=0x" << std::hex << outMem.addr
                                                        << " size=0x" << outMem.size << std::dec
                                                        << " type=" << outMem.type);

        state.peerMemRanges.push_back(
            RemotePeerMemRange{gvaBase, reinterpret_cast<uint64_t>(outMem.addr), outMem.size});
        // Save the imported descriptor so RemoveRanks can Unimport it and keep the
        // HCOMM endpoint table in sync (avoid "memDesc already imported" on re-join).
        state.importedDescs.emplace_back(static_cast<const uint8_t *>(memDesc),
                                         static_cast<const uint8_t *>(memDesc) + descLen);
        BM_LOG_INFO("ImportPeerMems stored peer rank=" << peerRank << " peerDva=0x" << std::hex << outMem.addr
                                                       << " peerGva=0x" << gvaBase << " peerSize=0x" << outMem.size
                                                       << std::dec);
    }
    return BM_OK;
}

int32_t DeviceRdmaHcommTransportManager::RawMemImportWithRetry(HcommEndpointHandle endpoint, const void *desc,
                                                               uint32_t descLen, uint32_t peerRank,
                                                               HcommCommMem &outMem) const
{
    constexpr int IMPORT_MAX_RETRY = 10;
    constexpr int IMPORT_RETRY_SLEEP_US = 1000;
    constexpr int32_t CONST_HCCL_E_AGAIN = 20; // HCCL_E_AGAIN：资源暂不可用（并发 import 冲突）
    for (int attempt = 0; attempt < IMPORT_MAX_RETRY; ++attempt) {
        auto ret = hcommApi_.RawMemImport(endpoint, desc, descLen, outMem);
        if (ret == 0) {
            return ret;
        }
        if (ret != CONST_HCCL_E_AGAIN) {
            return ret;
        }
        // HCCL_E_AGAIN：并发 join 时多进程对同一对端 import 的瞬时冲突，重试可成功
        BM_LOG_WARN("HcommMemImport AGAIN, retry attempt=" << (attempt + 1) << "/" << IMPORT_MAX_RETRY
                                                           << " peer: " << peerRank << " ret: " << ret);
        usleep(IMPORT_RETRY_SLEEP_US);
    }
    return CONST_HCCL_E_AGAIN;
}

// ============================================================================
// Remove ranks
// ============================================================================

Result DeviceRdmaHcommTransportManager::RemoveRanks(const std::vector<uint32_t> &removedRanks)
{
    std::lock_guard<std::mutex> guard(mutex_);
    for (auto rankId : removedRanks) {
        auto it = remoteRanks_.find(rankId);
        if (it != remoteRanks_.end()) {
            // Unimport peer memDesc/flagDesc from the HCOMM endpoint BEFORE dropping
            // local state, otherwise a later re-import (e.g. join retry after a rank
            // reconnect) hits "memDesc already imported" (HCCL_E_AGAIN) forever.
            for (const auto &desc : it->second.importedDescs) {
                if (desc.empty()) {
                    continue;
                }
                auto ret = hcommApi_.RawMemUnimport(localEndpoint_, desc.data(), static_cast<uint32_t>(desc.size()));
                if (ret != BM_OK) {
                    BM_LOG_WARN("RemoveRanks RawMemUnimport failed for peer: " << rankId << " ret: " << ret);
                }
            }
        }
        DestroyPeerResources(rankId);
        remoteRanks_.erase(rankId);
    }
    return BM_OK;
}

Result DeviceRdmaHcommTransportManager::UpdateRankOptions(const HybmTransPrepareOptions &options)
{
    return Prepare(options);
}

const std::string &DeviceRdmaHcommTransportManager::GetNic() const
{
    return localNic_;
}

const TransportPrivateData DeviceRdmaHcommTransportManager::GetPrivateData() const
{
    TransportPrivateData data{};
    if (localEndpoint_ == nullptr) {
        return data;
    }

    if (hostRocePath_) {
        // A5 host RoCE（v2）：对端建 channel 需要本端监听端口
        RdmaHcommPrivateDataHost priv{};
        priv.protocol = COMM_PROTOCOL_ROCE;
        priv.addrType = localEndpointDesc_.commAddr.type;
        std::memcpy(priv.addrBytes, localEndpointDesc_.commAddr.raws, sizeof(priv.addrBytes));
        priv.devPhyId = phyDeviceId_;
        priv.sdid = sdid_;
        priv.listenPort = localListenPort_;
        if (scene_ == HYBM_SCENE_TRANS) {
            priv.entityKind = entityKind_;
            priv.instanceId = instanceId_;
        }
        WriteStructToKey(priv, data.key);
        return data;
    }

    // DEVICE 形态（v1，与 master 一致）：bm 只需 channelName 即可配对；
    // trans 还需交换本 entity 类型（recv/send），供两端拼出同一 channel tag。
    RdmaHcommPrivateData priv{};
    priv.protocol = COMM_PROTOCOL_ROCE;
    priv.addrType = localEndpointDesc_.commAddr.type;
    std::memcpy(priv.addrBytes, localEndpointDesc_.commAddr.raws, sizeof(priv.addrBytes));
    priv.devPhyId = phyDeviceId_;
    priv.sdid = sdid_;
    if (scene_ == HYBM_SCENE_TRANS) {
        priv.entityKind = entityKind_;
        priv.instanceId = instanceId_;
    }

    WriteStructToKey(priv, data.key);
    return data;
}

// ============================================================================
// AICPU kernel launch
// ============================================================================

// ============================================================================
// GVA → DVA address conversion for HCOMM RDMA writes/reads
// HCOMM registers DVA addresses, but the framework passes GVA.
// ============================================================================

uint64_t DeviceRdmaHcommTransportManager::ConvertGvaToDva(uint64_t gva) const
{
    // localRegistrations_ is keyed by HVA (mr.addr), while callers pass GVA.
    // In HBM model GVA == HVA so the direct lookup works; in DRAM + 56-bit GVA
    // model GVA (0x1000...) differs from HVA (0x2800...), so translate GVA→HVA
    // first before looking up the registered range.
    const uint64_t hva = HybmVaManager::GetInstance().TransformVa(gva, HVM_GVA, HVM_HVA);
    const uint64_t lookupKey = (hva != 0 && hva != HVM_INVALID_VA) ? hva : gva;
    BM_LOG_DEBUG("ConvertGvaToDva gva=0x" << std::hex << gva << " -> hva=0x" << hva << std::dec);

    // Look up in localRegistrations_ (keyed by HVA, value stores DVA)
    auto it = localRegistrations_.find(lookupKey);
    if (it != localRegistrations_.end()) {
        return it->second.addr + (lookupKey - it->first);
    }
    // Fallback: linear scan for offset within a registered range
    for (const auto &[regGva, entry] : localRegistrations_) {
        if (lookupKey >= regGva && lookupKey < regGva + entry.size) {
            return entry.addr + (lookupKey - regGva);
        }
    }
    BM_LOG_WARN("ConvertGvaToDva: no mapping for GVA=0x" << std::hex << gva << std::dec
                                                         << ", using raw value (may fail if HOST DRAM)");
    return gva;
}

uint64_t DeviceRdmaHcommTransportManager::ConvertRemoteGvaToDva(const RemoteRankState &state, uint64_t rGva) const
{
    // Local memory with an existing GVA->DVA mapping (e.g. HBM, or imported
    // memory the VaManager registered with a DVA).
    const uint64_t dvaViaMgr = HybmVaManager::GetInstance().TransformVa(rGva, HVM_GVA, HVM_DVA);
    if (dvaViaMgr != 0 && dvaViaMgr != HVM_INVALID_VA) {
        return dvaViaMgr;
    }

    // Remote peer memory: find the exported region that contains rGva.
    for (const auto &range : state.peerMemRanges) {
        if (rGva < range.gvaBase) {
            continue;
        }
        const uint64_t offset = rGva - range.gvaBase;
        if (offset < range.size) {
            return range.dva + offset;
        }
    }

    if (!hostRocePath_ && !state.peerMemRanges.empty()) {
        BM_LOG_WARN("ConvertRemoteGvaToDva: no peer range matches rGva=0x"
                    << std::hex << rGva << std::dec << ", imported ranges: " << state.peerMemRanges.size());
    }
    return rGva;
}

// ============================================================================
// TLS binding & per-thread CompletionContext
// ============================================================================

std::vector<DeviceRdmaHcommTransportManager::ContextBinding> &DeviceRdmaHcommTransportManager::GetTlsBindings()
{
    static thread_local std::vector<ContextBinding> bindings;
    return bindings;
}

DeviceRdmaHcommTransportManager::CompletionContext *DeviceRdmaHcommTransportManager::FindCurrentContextLocked() const
{
    auto &bindings = GetTlsBindings();
    for (auto &b : bindings) {
        if (!b.owner.expired()) {
            auto ctx = b.ctx.lock();
            if (ctx != nullptr) {
                return ctx.get();
            }
        }
    }
    return nullptr;
}

DeviceRdmaHcommTransportManager::CompletionContext *DeviceRdmaHcommTransportManager::LookupOrCreateContextLocked()
{
    auto existing = FindCurrentContextLocked();
    if (existing != nullptr) {
        return existing;
    }
    auto ctx = std::make_shared<CompletionContext>();
    auto ret = CreateAndPublishContextLocked(ctx);
    if (ret != BM_OK) {
        return nullptr;
    }
    return ctx.get();
}

Result DeviceRdmaHcommTransportManager::CreateAndPublishContextLocked(std::shared_ptr<CompletionContext> &ctx)
{
    // AICPU kernel launch requires a FAST_LAUNCH | FAST_SYNC stream (same as device_urma).
    void *stream = HybmStreamManager::GetThreadAclStream();
    if (stream == nullptr) {
        BM_LOG_ERROR("CreateAndPublishContextLocked GetThreadAclStream failed");
        return BM_DL_FUNCTION_FAILED;
    }
    ctx->stream = stream;

    auto ret = EnsureContextInitLocked(*ctx);
    if (ret != BM_OK) {
        ctx->stream = nullptr;
        return ret;
    }

    auto &bindings = GetTlsBindings();
    ContextBinding binding{};
    binding.owner = openGeneration_;
    binding.ctx = ctx;
    bindings.push_back(binding);
    {
        std::lock_guard<std::mutex> regGuard(mutex_);
        registry_.push_back(ctx);
    }

    BM_LOG_INFO("CreateAndPublishContextLocked success, notifyId=" << ctx->notifyId);
    return BM_OK;
}

Result DeviceRdmaHcommTransportManager::EnsureContextInitLocked(CompletionContext &ctx)
{
    if (ctx.initialized) {
        return BM_OK;
    }

    void *notify = nullptr;
    auto ret = VendorApi::Api()->CreateNotify(&notify, ACL_NOTIFY_FLAG_DEVICE_ONLY);
    if (ret != BM_OK) {
        BM_LOG_ERROR("EnsureContextInitLocked AclrtCreateNotify failed, ret=" << ret);
        return ret;
    }
    ctx.notify = notify;

    uint32_t notifyId = 0;
    ret = VendorApi::Api()->GetNotifyId(notify, &notifyId);
    if (ret != BM_OK) {
        BM_LOG_ERROR("EnsureContextInitLocked AclrtGetNotifyId failed, ret=" << ret);
        (void)VendorApi::Api()->DestroyNotify(notify);
        ctx.notify = nullptr;
        return ret;
    }
    ctx.notifyId = notifyId;
    // RtGetDevResAddress is STARS-only (A5), not available on A2.
    // notifyAddr/notifyLen stay 0; notify works via notifyId (use_notify_record=1).
    // notifyHcommHandle stays nullptr; CloseDevice skips unregistration.

    ctx.initialized = true;
    BM_LOG_INFO("EnsureContextInitLocked success, notifyId=" << notifyId);
    return BM_OK;
}

// ============================================================================
// Pending transfer management
// ============================================================================

void DeviceRdmaHcommTransportManager::ExtractRankPending(std::vector<PendingTransfer> &src, uint32_t rankId,
                                                         std::vector<PendingTransfer> &dst)
{
    auto it = src.begin();
    while (it != src.end()) {
        if (it->rankId == rankId) {
            dst.push_back(std::move(*it));
            it = src.erase(it);
        } else {
            ++it;
        }
    }
}

void DeviceRdmaHcommTransportManager::RestoreRankPending(std::vector<PendingTransfer> &src,
                                                         std::vector<PendingTransfer> &dst)
{
    for (auto &p : src) {
        dst.push_back(std::move(p));
    }
    src.clear();
}

Result DeviceRdmaHcommTransportManager::SynchronizeContextLocked(void * /* notify */, void *stream,
                                                                 std::vector<PendingTransfer> &pendingTransfers)
{
    auto syncRet = VendorApi::Api()->SynchronizeStream(stream);
    if (syncRet != BM_OK) {
        BM_LOG_WARN("SynchronizeContextLocked AclrtSynchronizeStream failed, ret=" << syncRet);
    }
    for (auto &pt : pendingTransfers) {
        device::ReleaseDeviceTransferBuffers(pt.buffers);
    }
    pendingTransfers.clear();
    return BM_OK;
}

Result DeviceRdmaHcommTransportManager::SynchronizeRankPendingLocked(CompletionContext &ctx, RemoteRankState &state,
                                                                     uint32_t rankId, bool hasInFlight)
{
    std::vector<PendingTransfer> rankPending{};
    std::lock_guard<std::mutex> rankLock(state.rankMutex);
    ExtractRankPending(ctx.pendingTransfers, rankId, rankPending);

    auto syncRet = SynchronizeContextLocked(ctx.notify, ctx.stream, rankPending);
    if (syncRet != BM_OK) {
        RestoreRankPending(rankPending, ctx.pendingTransfers);
    }
    return syncRet;
}

// ============================================================================
// Transfer staging
// ============================================================================

Result DeviceRdmaHcommTransportManager::StageAndLaunchTransfer(CompletionContext &ctx, RemoteRankState &state,
                                                               bool isRead, const std::vector<uint64_t> &localVec,
                                                               const std::vector<uint64_t> &remoteVec,
                                                               const std::vector<uint64_t> &sizeVec, uint32_t rankId,
                                                               uint32_t channelIdx, bool doFence, size_t *sqFullAt)
{
    std::lock_guard<std::mutex> rankLock(state.rankMutex);
    const ChannelHandle channel = state.ChannelAt(channelIdx);

    if (hostRocePath_) {
        // HOST 形态的 RoCE endpoint 走主机侧提交：不下发 AICPU 算子。
        // 用 Nbi 变体提交（thread 传 0）：
        // cpu_primitives_c_adpt 里阻塞版 *OnThread 会先判 IS_PLUGIN_HANDLE，非插件 channel 退回 legacy 路径
        const auto submitResult = SubmitHostRoceBatch(channel, isRead, localVec, remoteVec, sizeVec, rankId, sqFullAt);
        if (submitResult != BM_OK) {
            return submitResult;
        }
        if (doFence) {
            const int32_t fenceRet = DlHcommApi::HcommChannelFenceOnThread(0, channel);
            if (fenceRet != 0) {
                BM_LOG_ERROR("StageAndLaunchTransfer HcommChannelFenceOnThread failed, rank: " << rankId
                                                                                               << " ret: " << fenceRet);
                return BM_DL_FUNCTION_FAILED;
            }
        }

        // 完成性判定只依赖 fence：HcommChannelFenceOnThread 会忙等本端 sendCq，直到本次提交的
        // 所有 WR 都拿到 CQE（RC QP 下即对端已 ACK、数据已落地）。原先在 fence 之后又读一次
        // 对端 flag 属于二次确认，多一个 RDMA READ 往返，去掉以降低每笔延迟。
        return BM_OK;
    }

    return LaunchBatchKernel(ctx, state, isRead, localVec, remoteVec, sizeVec, rankId, channel);
}

Result DeviceRdmaHcommTransportManager::SubmitHostRoceBatch(ChannelHandle channel, bool isRead,
                                                            const std::vector<uint64_t> &localVec,
                                                            const std::vector<uint64_t> &remoteVec,
                                                            const std::vector<uint64_t> &sizeVec, uint32_t rankId,
                                                            size_t *sqFullAt)
{
    constexpr int64_t SUBMIT_RETRY_TIMEOUT_MS = 60 * 1000;
    const auto submitRetryDeadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(SUBMIT_RETRY_TIMEOUT_MS);
    int32_t submitRet = 0;
    for (size_t i = 0; i < localVec.size(); ++i) {
        submitRet = SubmitOneWr(channel, isRead, localVec[i], remoteVec[i], sizeVec[i], rankId, i, sqFullAt,
                                submitRetryDeadline);
        if (submitRet != 0) {
            BM_LOG_ERROR("SubmitHostRoceBatch " << (isRead ? "read" : "write") << " submit failed, rank: " << rankId
                                                << " idx: " << i << " size: " << sizeVec[i] << " ret: " << submitRet);
            break;
        }
    }
    return submitRet == 0 ? BM_OK : BM_DL_FUNCTION_FAILED;
}

int32_t DeviceRdmaHcommTransportManager::SubmitOneWr(ChannelHandle channel, bool isRead, uint64_t localAddr,
                                                     uint64_t remoteAddr, uint64_t size, uint32_t rankId, size_t index,
                                                     size_t *sqFullAt, std::chrono::steady_clock::time_point deadline)
{
    constexpr int32_t CONST_HCCL_E_AGAIN = 20; // HCCL_E_AGAIN：队列暂不可用，排空后可重试
    int32_t submitRet = 0;
    while (true) {
        if (isRead) {
            submitRet = DlHcommApi::HcommReadNbiOnThread(0, channel, reinterpret_cast<void *>(localAddr),
                                                         reinterpret_cast<const void *>(remoteAddr), size);
        } else {
            submitRet = DlHcommApi::HcommWriteNbiOnThread(0, channel, reinterpret_cast<void *>(remoteAddr),
                                                          reinterpret_cast<const void *>(localAddr), size);
        }
        if (submitRet != CONST_HCCL_E_AGAIN) {
            return submitRet;
        }
        if (sqFullAt != nullptr && *sqFullAt == 0) {
            *sqFullAt = index;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            BM_LOG_ERROR("SubmitOneWr submit retry timeout, rank: " << rankId << " idx: " << index);
            return submitRet;
        }
        const int32_t drainRet = DlHcommApi::HcommChannelFenceOnThread(0, channel);
        if (drainRet != 0) {
            BM_LOG_ERROR("SubmitOneWr fence-before-retry failed, rank: " << rankId << " ret: " << drainRet);
            return drainRet;
        }
    }
}

Result DeviceRdmaHcommTransportManager::LaunchBatchKernel(CompletionContext &ctx, RemoteRankState &state, bool isRead,
                                                          const std::vector<uint64_t> &localVec,
                                                          const std::vector<uint64_t> &remoteVec,
                                                          const std::vector<uint64_t> &sizeVec, uint32_t rankId,
                                                          ChannelHandle channel)
{
    DeviceTransferBuffers buffers{};
    auto ret = device::LaunchDeviceKernel(KernelLaunchConfig{deviceFuncHandles_.batchTransfer, state.thread, channel,
                                                             ctx.stream, isRead, static_cast<uint32_t>(localVec.size()),
                                                             localVec.data(), remoteVec.data(), sizeVec.data(),
                                                             ctx.notifyId, rankId},
                                          buffers);
    if (ret != BM_OK) {
        return ret;
    }

    Result waitRet = BM_OK;
    if (ctx.notify != nullptr && ctx.notifyId != 0U) {
        waitRet = VendorApi::Api()->WaitAndResetNotify(ctx.notify, ctx.stream, NOTIFY_WAIT_TIMEOUT_S);
        if (waitRet != BM_OK) {
            BM_LOG_ERROR("LaunchBatchKernel wait notify failed, rank: " << rankId << " notifyId: " << ctx.notifyId
                                                                        << " ret: " << waitRet);
        }
    }
    const auto syncRet = VendorApi::Api()->SynchronizeStream(ctx.stream);
    device::ReleaseDeviceTransferBuffers(buffers);
    if (syncRet != BM_OK) {
        BM_LOG_ERROR("LaunchBatchKernel AclrtSynchronizeStream failed, rank: " << rankId << " ret: " << syncRet);
        return syncRet;
    }
    return waitRet;
}

// ============================================================================
// Data transfer
// ============================================================================

Result DeviceRdmaHcommTransportManager::ExpandRemoteIoSegments(const RemoteRankState &state, uint64_t lGva,
                                                               uint64_t rGva, uint64_t size,
                                                               std::vector<uint64_t> &localVec,
                                                               std::vector<uint64_t> &remoteVec,
                                                               std::vector<uint64_t> &sizeVec) const
{
    // host RoCE 形态不做区间切分，保持原来的单笔转换语义。
    if (hostRocePath_ || state.peerMemRanges.empty()) {
        localVec.push_back(ConvertGvaToDva(lGva));
        remoteVec.push_back(ConvertRemoteGvaToDva(state, rGva));
        sizeVec.push_back(size);
        return BM_OK;
    }

    uint64_t curLocal = lGva;
    uint64_t curRemote = rGva;
    uint64_t remain = size;
    while (remain > 0) {
        const RemotePeerMemRange *hit = nullptr;
        for (const auto &range : state.peerMemRanges) {
            if (curRemote >= range.gvaBase && (curRemote - range.gvaBase) < range.size) {
                hit = &range;
                break;
            }
        }
        if (hit == nullptr) {
            BM_LOG_ERROR("RemoteIo remote GVA 0x"
                         << std::hex << curRemote << std::dec
                         << " not in any imported peer range, imported: " << state.peerMemRanges.size());
            return BM_INVALID_PARAM;
        }
        const uint64_t offset = curRemote - hit->gvaBase;
        const uint64_t seg = std::min(remain, hit->size - offset);
        localVec.push_back(ConvertGvaToDva(curLocal));
        remoteVec.push_back(hit->dva + offset);
        sizeVec.push_back(seg);
        if (seg < remain) {
            BM_LOG_DEBUG("RemoteIo split at peer region boundary, remoteGva=0x"
                         << std::hex << curRemote << " seg=0x" << seg << " remain=0x" << remain << std::dec);
        }
        curLocal += seg;
        curRemote += seg;
        remain -= seg;
    }
    return BM_OK;
}

Result DeviceRdmaHcommTransportManager::RemoteIo(uint32_t rankId, uint64_t lAddr, uint64_t rAddr, uint64_t size,
                                                 bool isRead)
{
    if (size == 0) {
        return BM_OK;
    }
    auto it = remoteRanks_.find(rankId);
    if (it == remoteRanks_.end()) {
        BM_LOG_ERROR("rank not connected: " << rankId);
        return BM_NOT_CONNECTED;
    }
    auto &state = it->second;
    if (state.channel == 0 || state.thread == 0) {
        BM_LOG_ERROR("peer resources not ready for rank: " << rankId);
        return BM_NOT_INITIALIZED;
    }

    BM_LOG_DEBUG("RemoteIo rank=" << rankId << (isRead ? " READ" : " WRITE") << " lGVA=0x" << std::hex << lAddr
                                  << " rGVA=0x" << rAddr << " size=0x" << size << std::dec);

    // TLS: look up or create per-thread CompletionContext
    CompletionContext *ctx = LookupOrCreateContextLocked();
    if (ctx == nullptr) {
        BM_LOG_ERROR("RemoteIo LookupOrCreateContextLocked failed");
        return BM_MALLOC_FAILED;
    }

    // 对端内存切片在 GVA 上连续、DVA 上不连续，跨切片的单笔请求要拆成多段。
    std::vector<uint64_t> localVec;
    std::vector<uint64_t> remoteVec;
    std::vector<uint64_t> sizeVec;
    auto ret = ExpandRemoteIoSegments(state, lAddr, rAddr, size, localVec, remoteVec, sizeVec);
    if (ret != BM_OK) {
        return ret;
    }
    return StageAndLaunchTransfer(*ctx, state, isRead, localVec, remoteVec, sizeVec, rankId);
}

Result DeviceRdmaHcommTransportManager::RemoteIoBatch(uint32_t rankId, const CopyDescriptor &descriptor, bool isRead)
{
    if (descriptor.counts.empty()) {
        return BM_OK;
    }
    auto it = remoteRanks_.find(rankId);
    if (it == remoteRanks_.end()) {
        BM_LOG_ERROR("rank not connected: " << rankId);
        return BM_NOT_CONNECTED;
    }
    auto &state = it->second;
    if (state.channel == 0 || state.thread == 0) {
        BM_LOG_ERROR("peer resources not ready for rank: " << rankId);
        return BM_NOT_INITIALIZED;
    }

    CompletionContext *ctx = LookupOrCreateContextLocked();
    if (ctx == nullptr) {
        BM_LOG_ERROR("RemoteIoBatch LookupOrCreateContextLocked failed");
        return BM_MALLOC_FAILED;
    }

    constexpr size_t DEFAULT_WR_PER_BATCH = 1024U;
    if (state.wrPerBatch == 0) {
        state.wrPerBatch = DEFAULT_WR_PER_BATCH;
    }
    BatchIoContext io{};
    io.ctx = ctx;
    io.state = &state;
    io.isRead = isRead;
    io.rankId = rankId;
    io.wrPerBatch = state.wrPerBatch;
    const auto expandRet = ExpandBatchSegments(state, descriptor, io.local, io.remote, io.counts);
    if (expandRet != BM_OK) {
        return expandRet;
    }
    return RunBatch(io, state.channels.size());
}

Result DeviceRdmaHcommTransportManager::RunBatch(BatchIoContext &io, size_t laneCount)
{
    if (laneCount <= 1U) {
        return BatchSingleChannel(io, io.counts.size());
    }
    SplitSegmentsForLanes(laneCount, io.local, io.remote, io.counts);
    return BatchMultiChannel(io, io.counts.size());
}

void DeviceRdmaHcommTransportManager::SplitSegmentsForLanes(size_t laneCount, std::vector<uint64_t> &localVec,
                                                            std::vector<uint64_t> &remoteVec,
                                                            std::vector<uint64_t> &counts) const
{
    constexpr uint64_t MIN_SPLIT_BYTES = 1024ULL * 1024ULL;
    constexpr uint64_t MIN_PIECE_BYTES = 1024ULL * 1024ULL;
    constexpr uint64_t PIECE_ALIGN = 4096ULL;
    const size_t expanded = counts.size();
    if (expanded == 0 || expanded >= laneCount) {
        return;
    }
    const size_t parts = (laneCount + expanded - 1U) / expanded;
    std::vector<uint64_t> splitLocal;
    std::vector<uint64_t> splitRemote;
    std::vector<uint64_t> splitCounts;
    splitLocal.reserve(laneCount);
    splitRemote.reserve(laneCount);
    splitCounts.reserve(laneCount);
    for (size_t i = 0; i < expanded; ++i) {
        const uint64_t size = counts[i];
        uint64_t piece = 0;
        if (size >= MIN_SPLIT_BYTES) {
            piece = (size / parts + PIECE_ALIGN - 1U) / PIECE_ALIGN * PIECE_ALIGN;
            if (piece == 0 || piece * (parts - 1U) >= size || size - piece * (parts - 1U) < MIN_PIECE_BYTES) {
                piece = 0;
            }
        }
        if (piece == 0) {
            splitLocal.push_back(localVec[i]);
            splitRemote.push_back(remoteVec[i]);
            splitCounts.push_back(size);
            continue;
        }
        for (uint64_t offset = 0; offset < size; offset += piece) {
            const uint64_t len = std::min(piece, size - offset);
            splitLocal.push_back(localVec[i] + offset);
            splitRemote.push_back(remoteVec[i] + offset);
            splitCounts.push_back(len);
        }
    }
    localVec.swap(splitLocal);
    remoteVec.swap(splitRemote);
    counts.swap(splitCounts);
}

Result DeviceRdmaHcommTransportManager::ExpandBatchSegments(const RemoteRankState &state,
                                                            const CopyDescriptor &descriptor,
                                                            std::vector<uint64_t> &localVec,
                                                            std::vector<uint64_t> &remoteVec,
                                                            std::vector<uint64_t> &counts) const
{
    // 先把每笔请求按对端区间展开（跨切片的会拆成多段），再按上限分片提交。
    const size_t total = descriptor.counts.size();
    for (size_t i = 0; i < total; ++i) {
        const auto ret = ExpandRemoteIoSegments(state, reinterpret_cast<uint64_t>(descriptor.localAddrs[i]),
                                                reinterpret_cast<uint64_t>(descriptor.globalAddrs[i]),
                                                descriptor.counts[i], localVec, remoteVec, counts);
        if (ret != BM_OK) {
            BM_LOG_ERROR("RemoteIoBatch expand failed, idx: " << i << " ret: " << ret);
            return ret;
        }
    }
    return BM_OK;
}

void DeviceRdmaHcommTransportManager::AdaptWrPerBatch(RemoteRankState &state, size_t hit, size_t &wrPerBatch) const
{
    if (hit == 0) {
        return;
    }
    state.sqDepthUpper = state.sqDepthUpper == 0 ? hit : std::min(state.sqDepthUpper, hit);
    const size_t next = std::max<size_t>(256, state.sqDepthUpper * 3 / 4);
    if (next != wrPerBatch) {
        state.wrPerBatch = next;
    }
    wrPerBatch = next;
}

Result DeviceRdmaHcommTransportManager::SubmitBatchChunk(BatchIoContext &io, size_t channelIdx, size_t begin, size_t n,
                                                         bool doFence, size_t &hit)
{
    std::vector<uint64_t> chunkLocal(io.local.begin() + begin, io.local.begin() + begin + n);
    std::vector<uint64_t> chunkRemote(io.remote.begin() + begin, io.remote.begin() + begin + n);
    std::vector<uint64_t> chunkCounts(io.counts.begin() + begin, io.counts.begin() + begin + n);
    return StageAndLaunchTransfer(*io.ctx, *io.state, io.isRead, chunkLocal, chunkRemote, chunkCounts, io.rankId,
                                  static_cast<uint32_t>(channelIdx), doFence, &hit);
}

Result DeviceRdmaHcommTransportManager::SubmitLaneChunk(BatchIoContext &io, size_t channelIdx)
{
    const size_t segBeg = io.laneCursor[channelIdx];
    const size_t n = std::min(io.wrPerBatch, io.laneBegin[channelIdx + 1U] - segBeg);
    size_t hit = 0;
    auto ret = SubmitBatchChunk(io, channelIdx, segBeg, n, false, hit);
    if (ret == BM_OK) {
        if (hit != 0) {
            io.roundHit = io.roundHit == 0 ? hit : std::min(io.roundHit, hit);
        }
        io.laneCursor[channelIdx] = segBeg + n;
        return BM_OK;
    }
    if (channelIdx == 0) {
        BM_LOG_ERROR("RemoteIoBatch submit failed, rank: " << io.rankId << " beg: " << segBeg << " n: " << n
                                                           << " ret: " << ret);
        return ret;
    }
    BM_LOG_WARN("RemoteIoBatch fallback to channel 0, rank: " << io.rankId << " ch: " << channelIdx << " ret: " << ret);
    ret = SubmitBatchChunk(io, 0, segBeg, n, false, hit);
    if (ret != BM_OK) {
        BM_LOG_ERROR("RemoteIoBatch fallback submit failed, rank: " << io.rankId << " beg: " << segBeg << " n: " << n
                                                                    << " ret: " << ret);
        return ret;
    }
    io.pending[0] = true;
    io.laneCursor[channelIdx] = segBeg + n;
    return BM_OK;
}

Result DeviceRdmaHcommTransportManager::FenceChannelGroup(BatchIoContext &io, size_t group)
{
    std::lock_guard<std::mutex> rankLock(io.state->rankMutex);
    int32_t fenceRet = 0;
    for (size_t ch = group; ch < io.laneCursor.size(); ch += 2) {
        fenceRet = DlHcommApi::HcommChannelFenceOnThread(0, io.state->ChannelAt(ch));
        if (fenceRet != 0) {
            BM_LOG_ERROR("RemoteIoBatch pipeline fence failed, rank: " << io.rankId << " ch: " << ch
                                                                       << " ret: " << fenceRet);
            break;
        }
    }
    return fenceRet == 0 ? BM_OK : BM_DL_FUNCTION_FAILED;
}

void DeviceRdmaHcommTransportManager::DrainAllChannels(BatchIoContext &io)
{
    std::lock_guard<std::mutex> rankLock(io.state->rankMutex);
    for (size_t ch = 0; ch < io.laneCursor.size(); ++ch) {
        (void)DlHcommApi::HcommChannelFenceOnThread(0, io.state->ChannelAt(ch));
    }
}

bool DeviceRdmaHcommTransportManager::HasRemainingLanes(const BatchIoContext &io) const
{
    for (size_t ch = 0; ch < io.laneCursor.size(); ++ch) {
        if (io.laneCursor[ch] < io.laneBegin[ch + 1U]) {
            return true;
        }
    }
    return false;
}

Result DeviceRdmaHcommTransportManager::RunMultiChannelRound(BatchIoContext &io, size_t group)
{
    bool submitted = false;
    io.roundHit = 0;
    for (size_t ch = group; ch < io.laneCursor.size(); ch += 2) {
        if (io.laneCursor[ch] >= io.laneBegin[ch + 1U]) {
            continue;
        }
        const auto ret = SubmitLaneChunk(io, ch);
        if (ret != BM_OK) {
            DrainAllChannels(io);
            return ret;
        }
        submitted = true;
    }
    if (submitted) {
        io.pending[group] = true;
        AdaptWrPerBatch(*io.state, io.roundHit, io.wrPerBatch);
    }
    const size_t other = 1U - group;
    if (!io.pending[other]) {
        return BM_OK;
    }
    if (FenceChannelGroup(io, other) != 0) {
        return BM_DL_FUNCTION_FAILED;
    }
    io.pending[other] = false;
    return BM_OK;
}

Result DeviceRdmaHcommTransportManager::BatchSingleChannel(BatchIoContext &io, size_t expanded)
{
    for (size_t beg = 0; beg < expanded;) {
        const size_t n = std::min(io.wrPerBatch, expanded - beg);
        size_t hit = 0;
        const auto ret = SubmitBatchChunk(io, 0, beg, n, true, hit);
        AdaptWrPerBatch(*io.state, hit, io.wrPerBatch);
        if (ret != BM_OK) {
            BM_LOG_ERROR("RemoteIoBatch chunk failed, rank: " << io.rankId << " beg: " << beg << " n: " << n
                                                              << " ret: " << ret);
            (void)DlHcommApi::HcommChannelFenceOnThread(0, io.state->ChannelAt(0));
            return ret;
        }
        beg += n;
    }
    return BM_OK;
}

Result DeviceRdmaHcommTransportManager::BatchMultiChannel(BatchIoContext &io, size_t expanded)
{
    const size_t chCount = io.state->channels.size();
    io.laneBegin.assign(chCount + 1U, 0U);
    for (size_t i = 0; i <= chCount; ++i) {
        io.laneBegin[i] = expanded * i / chCount;
    }
    io.laneCursor.assign(io.laneBegin.begin(), io.laneBegin.end() - 1);

    for (size_t round = 0;; ++round) {
        const auto ret = RunMultiChannelRound(io, round % 2U);
        if (ret != BM_OK) {
            return ret;
        }
        if (!HasRemainingLanes(io) && !io.pending[0] && !io.pending[1]) {
            break;
        }
    }
    return BM_OK;
}

// ============================================================================
// Data transfer public API (overrides from TransportManager)
// ============================================================================

Result DeviceRdmaHcommTransportManager::ReadRemote(uint32_t rankId, uint64_t lAddr, uint64_t rAddr, uint64_t size)
{
    auto ret = RemoteIo(rankId, lAddr, rAddr, size, true);
    if (ret == BM_OK) {
        ret = Synchronize(rankId);
    }
    return ret;
}

Result DeviceRdmaHcommTransportManager::WriteRemote(uint32_t rankId, uint64_t lAddr, uint64_t rAddr, uint64_t size)
{
    auto ret = RemoteIo(rankId, lAddr, rAddr, size, false);
    if (ret == BM_OK) {
        ret = Synchronize(rankId);
    }
    return ret;
}

Result DeviceRdmaHcommTransportManager::ReadRemoteAsync(uint32_t rankId, uint64_t lAddr, uint64_t rAddr, uint64_t size)
{
    return RemoteIo(rankId, lAddr, rAddr, size, true);
}

Result DeviceRdmaHcommTransportManager::WriteRemoteAsync(uint32_t rankId, uint64_t lAddr, uint64_t rAddr, uint64_t size)
{
    return RemoteIo(rankId, lAddr, rAddr, size, false);
}

Result DeviceRdmaHcommTransportManager::Synchronize(uint32_t rankId)
{
    auto it = remoteRanks_.find(rankId);
    if (it == remoteRanks_.end()) {
        BM_LOG_ERROR("rank not connected: " << rankId);
        return BM_NOT_CONNECTED;
    }
    auto &state = it->second;
    if (state.channel == 0) {
        BM_LOG_ERROR("peer resources not ready for rank: " << rankId);
        return BM_NOT_INITIALIZED;
    }

    std::lock_guard<std::mutex> guard(mutex_);
    CompletionContext *currentCtx = FindCurrentContextLocked();
    if (currentCtx == nullptr) {
        // No TLS context for current thread; warn if rank has pending in other contexts
        bool otherCtxHasPending = false;
        for (const auto &ctxSp : registry_) {
            if (!ctxSp) {
                continue;
            }
            for (const auto &pt : ctxSp->pendingTransfers) {
                if (pt.rankId == rankId) {
                    otherCtxHasPending = true;
                    break;
                }
            }
        }
        if (otherCtxHasPending) {
            BM_LOG_ERROR("Synchronize: rank " << rankId << " has pending in another context");
            return BM_ERROR;
        }
        return BM_OK;
    }

    // Check if current context has pending for target rank
    bool needSync = false;
    for (const auto &pt : currentCtx->pendingTransfers) {
        if (pt.rankId == rankId) {
            needSync = true;
            break;
        }
    }
    if (needSync) {
        return SynchronizeRankPendingLocked(*currentCtx, state, rankId, false);
    }

    // No pending in current context. Check other contexts.
    for (const auto &ctxSp : registry_) {
        if (!ctxSp || ctxSp.get() == currentCtx) {
            continue;
        }
        for (const auto &pt : ctxSp->pendingTransfers) {
            if (pt.rankId == rankId) {
                BM_LOG_ERROR("Synchronize: rank " << rankId << " has pending in another context");
                return BM_ERROR;
            }
        }
    }
    return BM_OK;
}

Result DeviceRdmaHcommTransportManager::WriteRemoteBatchAsync(uint32_t rankId, const CopyDescriptor &descriptor)
{
    return RemoteIoBatch(rankId, descriptor, false);
}

Result DeviceRdmaHcommTransportManager::ReadRemoteBatchAsync(uint32_t rankId, const CopyDescriptor &descriptor)
{
    return RemoteIoBatch(rankId, descriptor, true);
}

} // namespace device
} // namespace transport
} // namespace mf
} // namespace ock
