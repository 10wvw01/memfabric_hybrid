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

#include "hybm_numa_util.h"

#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <bitset>
#include <cerrno>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "vendor/vendor_api.h"
#include "vendor/ascend/dl_hal_api.h"
#include "hybm_define.h"
#include "hybm_logger.h"
#include "mf_num_util.h"

namespace ock {
namespace mf {

namespace {

constexpr const char *CPU_SYSFS_ROOT = "/sys/devices/system/cpu";
constexpr const char *NODE_SYSFS_ROOT = "/sys/devices/system/node";

bool ReadFirstLineImpl(const std::string &path, std::string &value)
{
    std::ifstream file(path);
    if (!file.is_open()) {
        BM_LOG_WARN("Open sysfs file failed, path=" << path);
        return false;
    }

    std::getline(file, value);
    if (value.empty()) {
        BM_LOG_WARN("Read empty sysfs value, path=" << path);
        return false;
    }
    return true;
}

bool ParseCpuListImpl(const std::string &cpuList, std::vector<int32_t> &cpus)
{
    cpus.clear();

    try {
        std::stringstream stream(cpuList);
        std::string token;
        while (std::getline(stream, token, ',')) {
            if (token.empty()) {
                continue;
            }

            const size_t dashPos = token.find('-');
            const int32_t firstCpu = std::stoi(dashPos == std::string::npos ? token : token.substr(0, dashPos));
            const int32_t lastCpu = dashPos == std::string::npos ? firstCpu : std::stoi(token.substr(dashPos + 1));
            if (firstCpu < 0 || lastCpu < firstCpu) {
                BM_LOG_WARN("Invalid CPU range, token=" << token << ", cpulist=" << cpuList);
                return false;
            }

            for (int64_t cpu = firstCpu; cpu <= static_cast<int64_t>(lastCpu); ++cpu) {
                cpus.emplace_back(static_cast<int32_t>(cpu));
            }
        }
    } catch (const std::exception &e) {
        BM_LOG_WARN("Parse CPU list failed, cpulist=" << cpuList << ", error=" << e.what());
        cpus.clear();
        return false;
    }

    std::sort(cpus.begin(), cpus.end());
    cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
    return !cpus.empty();
}

bool ReadCpuListFileImpl(const std::string &path, std::vector<int32_t> &cpus)
{
    std::string cpuList;
    return ReadFirstLineImpl(path, cpuList) && ParseCpuListImpl(cpuList, cpus);
}

bool ReadSocketIdImpl(int32_t cpu, int32_t &socketId)
{
    const std::string path =
        std::string(CPU_SYSFS_ROOT) + "/cpu" + std::to_string(cpu) + "/topology/physical_package_id";
    std::string value;
    if (!ReadFirstLineImpl(path, value)) {
        return false;
    }

    try {
        socketId = std::stoi(value);
        return socketId >= 0;
    } catch (const std::exception &e) {
        BM_LOG_WARN("Parse socket id failed, cpu=" << cpu << ", value=" << value << ", error=" << e.what());
        return false;
    }
}

bool GetNumaCpuListImpl(uint32_t numaIndex, std::vector<int32_t> &cpus)
{
    const std::string path = std::string(NODE_SYSFS_ROOT) + "/node" + std::to_string(numaIndex) + "/cpulist";
    if (!ReadCpuListFileImpl(path, cpus)) {
        BM_LOG_WARN("Get NUMA CPU list failed, numaIndex=" << numaIndex << ", path=" << path);
        return false;
    }
    return true;
}

bool GetDeviceAffinityCpuListImpl(int32_t deviceId, std::vector<int32_t> &cpus)
{
    std::string cpuList;
    const int32_t ret = DlHalApi::DcmiGetAffinityCpuInfo(deviceId, cpuList);
    if (ret != 0) {
        BM_LOG_ERROR("Call api:DcmiGetAffinityCpuInfo failed, ret=" << ret << ", deviceId=" << deviceId);
        return false;
    }

    if (!ParseCpuListImpl(cpuList, cpus)) {
        BM_LOG_WARN("Parse device affinity CPU list failed, deviceId=" << deviceId << ", cpulist=" << cpuList);
        return false;
    }
    return true;
}

bool ExpandToSocketCpuListImpl(const std::vector<int32_t> &seedCpus, std::vector<int32_t> &socketCpus)
{
    std::set<int32_t> socketIds;
    for (const int32_t cpu : seedCpus) {
        int32_t socketId = -1;
        if (!ReadSocketIdImpl(cpu, socketId)) {
            BM_LOG_WARN("Resolve socket from seed CPU failed, cpu=" << cpu);
            return false;
        }
        socketIds.insert(socketId);
    }

    std::vector<int32_t> onlineCpus;
    const std::string onlinePath = std::string(CPU_SYSFS_ROOT) + "/online";
    if (!ReadCpuListFileImpl(onlinePath, onlineCpus)) {
        BM_LOG_WARN("Get online CPU list failed, path=" << onlinePath);
        return false;
    }

    socketCpus.clear();
    for (const int32_t cpu : onlineCpus) {
        int32_t socketId = -1;
        if (!ReadSocketIdImpl(cpu, socketId)) {
            return false;
        }
        if (socketIds.count(socketId) != 0U) {
            socketCpus.emplace_back(cpu);
        }
    }

    return !socketCpus.empty();
}

bool ResolveSocketCpuListImpl(NumaBindPolicy policy, uint32_t numaIndex, int32_t deviceId,
                              std::vector<int32_t> &socketCpus, std::vector<int32_t> &numaCpus)
{
    numaCpus.clear();
    const bool resolved = policy == NumaBindPolicy::AUTO ? GetDeviceAffinityCpuListImpl(deviceId, numaCpus)
                                                         : GetNumaCpuListImpl(numaIndex, numaCpus);
    if (!resolved) {
        return false;
    }

    return ExpandToSocketCpuListImpl(numaCpus, socketCpus);
}

bool BuildCpuMaskImpl(const std::vector<int32_t> &cpus, const cpu_set_t &allowedMask, cpu_set_t &mask)
{
    CPU_ZERO(&mask);
    bool hasCpu = false;

    for (const int32_t cpu : cpus) {
        if (cpu < 0 || cpu >= CPU_SETSIZE) {
            BM_LOG_WARN("CPU id exceeds cpu_set_t capacity, cpu=" << cpu << ", CPU_SETSIZE=" << CPU_SETSIZE);
            return false;
        }

        // 只保留当前线程在 cgroup、cpuset 或 taskset 限制下允许使用的 CPU。
        if (CPU_ISSET(cpu, &allowedMask)) {
            CPU_SET(cpu, &mask);
            hasCpu = true;
        }
    }

    if (!hasCpu) {
        BM_LOG_WARN("Resolved socket CPU list has no intersection with current allowed CPU mask");
    }
    return hasCpu;
}

std::string FormatCpuListImpl(const std::vector<int32_t> &cpus)
{
    if (cpus.empty()) {
        return "";
    }

    std::ostringstream oss;
    int32_t rangeStart = cpus[0];
    int32_t rangeEnd = rangeStart;

    for (size_t i = 1; i < cpus.size(); ++i) {
        if (cpus[i] == rangeEnd + 1) {
            rangeEnd = cpus[i];
        } else {
            if (rangeStart == rangeEnd) {
                oss << rangeStart << ",";
            } else {
                oss << rangeStart << "-" << rangeEnd << ",";
            }
            rangeStart = cpus[i];
            rangeEnd = rangeStart;
        }
    }

    if (rangeStart == rangeEnd) {
        oss << rangeStart;
    } else {
        oss << rangeStart << "-" << rangeEnd;
    }

    return oss.str();
}

} // namespace

NumaBindPolicyInfo HybmNumaUtil::GetNumaBindPolicyInfo(uint32_t flags, int32_t deviceId)
{
    NumaBindPolicyInfo info{};

    const uint32_t performance =
        NumUtil::ExtractBits(flags, HYBM_PERFORMANCE_MODE_FLAG_INDEX, HYBM_PERFORMANCE_MODE_FLAG_LEN);
    if (performance == UINT32_MAX) {
        BM_LOG_WARN("Invalid performance flag bits: " << std::bitset<UINT32_WIDTH>(flags)
                                                      << " start index:" << HYBM_PERFORMANCE_MODE_FLAG_INDEX
                                                      << " flag len:" << HYBM_PERFORMANCE_MODE_FLAG_LEN);
        info.valid = false;
        return info;
    }
    if (performance == 0U) {
        return info;
    }

    const uint32_t bindNuma = NumUtil::ExtractBits(flags, HYBM_BIND_NUMA_FLAG_INDEX, HYBM_BIND_NUMA_FLAG_LEN);
    if (bindNuma == UINT32_MAX) {
        BM_LOG_WARN("Invalid numa bind flag bits: " << std::bitset<UINT32_WIDTH>(flags)
                                                    << " start index:" << HYBM_BIND_NUMA_FLAG_INDEX
                                                    << " flag len:" << HYBM_BIND_NUMA_FLAG_LEN);
        info.valid = false;
        return info;
    }

    info.numaIndex = bindNuma;
    info.policy = bindNuma == HYBM_BIND_NUMA_AUTO_AFFINITY_FLAG ? NumaBindPolicy::AUTO : NumaBindPolicy::MANUAL;

    // 非 A5 仅保留 NUMA 内存分配策略，不解析 CPU/socket 亲和信息。
    if (VendorApi::Api()->GetSocName() != AscendSocType::ASCEND_950) {
        BM_LOG_DEBUG("Skip NUMA CPU affinity resolution on non-A5 SOC");
        return info;
    }

    if (!ResolveSocketCpuListImpl(info.policy, info.numaIndex, deviceId, info.socketCpus, info.numaCpus)) {
        BM_LOG_WARN("Resolve socket CPU list failed, policy=" << static_cast<int32_t>(info.policy) << ", deviceId="
                                                              << deviceId << ", numaIndex=" << info.numaIndex);
        info.policy = NumaBindPolicy::OFF;
        info.valid = false;
        info.socketCpus.clear();
        info.numaCpus.clear();
    }

    return info;
}

CpuAffinityGuard::CpuAffinityGuard(const NumaBindPolicyInfo &policyInfo)
{
    const auto &socketCpus = policyInfo.socketCpus;
    if (socketCpus.empty()) {
        BM_LOG_INFO("CpuAffinityGuard disabled, empty socket CPU list");
        return;
    }

    if (sched_getaffinity(0, sizeof(oldMask_), &oldMask_) != 0) {
        BM_LOG_WARN("CpuAffinityGuard: getaffinity failed, errno=" << errno << ", strerror=" << strerror(errno));
        return;
    }

    cpu_set_t newMask;
    if (!BuildCpuMaskImpl(socketCpus, oldMask_, newMask)) {
        BM_LOG_WARN("CpuAffinityGuard: build CPU mask failed");
        return;
    }

    if (sched_setaffinity(0, sizeof(newMask), &newMask) != 0) {
        BM_LOG_WARN("CpuAffinityGuard: setaffinity failed, errno=" << errno << ", strerror=" << strerror(errno));
        return;
    }

    enabled_ = true;
    BM_LOG_INFO("CpuAffinityGuard enabled, policy="
                << static_cast<int32_t>(policyInfo.policy) << ", numaIndex=" << policyInfo.numaIndex
                << ", numaCpus=" << FormatCpuListImpl(policyInfo.numaCpus)
                << ", socketCpus=" << FormatCpuListImpl(socketCpus) << ", cpuCount=" << CPU_COUNT(&newMask));
}

CpuAffinityGuard::~CpuAffinityGuard()
{
    if (!enabled_) {
        return;
    }

    if (sched_setaffinity(0, sizeof(oldMask_), &oldMask_) != 0) {
        BM_LOG_WARN("CpuAffinityGuard: restore affinity failed, errno=" << errno << ", strerror=" << strerror(errno));
    }
}

bool CpuAffinityGuard::Enabled() const
{
    return enabled_;
}

} // namespace mf
} // namespace ock
