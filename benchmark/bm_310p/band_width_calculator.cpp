/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */
#include <iostream>
#include <algorithm>
#include <array>
#include <vector>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/wait.h>
#include <cerrno>
#include <cstring>
#include <string>
#include <cstdio>
#include <set>
#include <map>
#include <signal.h>
#include "band_width_calculator.h"

const uint32_t POOL_ALIGN_SIZE = 2UL * 1024UL * 1024UL; // HAL VMM 段要求 2M 对齐
const uint16_t BARRIOR_PORT = 21666U;
constexpr int32_t DIRECTION_TYPE_NUM_MAX = static_cast<int32_t>(CopyType::ALL_DIRECTION);
constexpr uint32_t WARMUP_COUNT = 10;

using OptFunc = void (BandWidthCalculator::*)(BarrierUtil *, uint32_t, uint32_t, BwTestResult *);

constexpr uint64_t kDevCopyChunkBytes = 64 * 1024;
constexpr int32_t kDevCopyMaxRetry = 5;

// dst/src 都按 off 推进（两侧都是完整缓冲）。失败按块重试。
static int32_t CopyDevMemInChunks(void *dst, const void *src, uint64_t len, aclrtMemcpyKind kind)
{
    auto *d = static_cast<uint8_t *>(dst);
    const auto *s = static_cast<const uint8_t *>(src);
    for (uint64_t off = 0; off < len; off += kDevCopyChunkBytes) {
        const uint64_t n = std::min(kDevCopyChunkBytes, len - off);
        int32_t ret = 0;
        for (int32_t attempt = 0; attempt < kDevCopyMaxRetry; ++attempt) {
            ret = aclrtMemcpy(d + off, n, s + off, n, kind);
            if (ret == 0) {
                break;
            }
        }
        if (ret != 0) {
            LOG_ERROR("aclrtMemcpy chunk failed, ret:" << ret << " off:" << off << " size:" << n);
            return ret;
        }
    }
    return 0;
}

static inline uint64_t TimeNs()
{
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000UL + static_cast<uint64_t>(ts.tv_nsec);
}

void GenerateData(void *ptr, int32_t rank, uint32_t len)
{
    if (ptr == nullptr) {
        return;
    }
    int32_t *arr = (int32_t *)ptr;
    static int32_t mod = INT16_MAX;
    int32_t base = rank;
    for (uint32_t i = 0; i < len / sizeof(int); i++) {
        base = (base * 23 + 17) % mod;
        if ((i + rank) % 3 == 0) {
            arr[i] = -base; // 构造三分之一的负数
        } else {
            arr[i] = base;
        }
    }
}

int64_t CheckData(void *base, void *ptr, uint32_t len)
{
    int64_t wrongNum = 0;
    if (base == nullptr || ptr == nullptr) {
        return wrongNum;
    }
    int32_t *arr1 = (int32_t *)base;
    int32_t *arr2 = (int32_t *)ptr;
    for (uint32_t i = 0; i < len / sizeof(int); i++) {
        if (arr1[i] != arr2[i]) {
            wrongNum++;
        }
    }
    return wrongNum;
}

std::string ReplacePort(const std::string &input, uint16_t newPort)
{
    size_t colonPos = input.rfind(':');
    if (colonPos == std::string::npos) {
        return input;
    }
    return input.substr(0, colonPos + 1) + std::to_string(newPort);
}

std::string CopyType2Str(CopyType type)
{
    switch (type) {
        case CopyType::HOST_TO_DEVICE:
            return "H2D";
        case CopyType::DEVICE_TO_HOST:
            return "D2H";
        case CopyType::HOST_TO_REMOTE_DEVICE:
            return "H2RD";
        case CopyType::HOST_TO_REMOTE_HOST:
            return "H2RH";
        case CopyType::DEVICE_TO_REMOTE_DEVICE:
            return "D2RD";
        case CopyType::DEVICE_TO_REMOTE_HOST:
            return "D2RH";
        case CopyType::REMOTE_HOST_TO_DEVICE:
            return "RH2D";
        case CopyType::REMOTE_HOST_TO_HOST:
            return "RH2H";
        case CopyType::REMOTE_DEVICE_TO_DEVICE:
            return "RD2D";
        case CopyType::REMOTE_DEVICE_TO_HOST:
            return "RD2H";
        default:
            return "UNKNOWN";
    }
    return "UNKNOWN";
}

const char *PoolNameOfDirection(CopyType type)
{
    // 被访问的池决定执行实体: DEVICE 池 -> HBM 实体(SDMA op 位), HOST 池 -> DRAM 实体(HOST_SHM)
    switch (type) {
        case CopyType::DEVICE_TO_HOST:
        case CopyType::HOST_TO_REMOTE_HOST:
        case CopyType::DEVICE_TO_REMOTE_HOST:
        case CopyType::REMOTE_HOST_TO_DEVICE:
        case CopyType::REMOTE_HOST_TO_HOST:
            return "DRAM";
        default:
            return "HBM";
    }
}

uint32_t GenRmtRankId(uint32_t rankId, uint32_t localRankSize, uint32_t worldSize)
{
    if (localRankSize == worldSize) {
        return (rankId + 1) % worldSize;
    } else {
        return (rankId + localRankSize) % worldSize;
    }
}

BandWidthCalculator::BandWidthCalculator(BwTestParam &param)
{
    cmdParam_ = param;
    if (param.localRankStart == 0) {
        isMaster_ = true;
    }
}

int32_t BandWidthCalculator::MultiProcessExecute()
{
    std::vector<pid_t> pids(cmdParam_.localRankSize);
    std::vector<std::array<int, 2>> pipes(cmdParam_.localRankSize);
    auto ret = ForkSubProcesses(pids, pipes);
    if (ret != 0) {
        return ret;
    }
    return CollectSubProcessResults(pids, pipes);
}

int32_t BandWidthCalculator::ForkSubProcesses(std::vector<pid_t> &pids, std::vector<std::array<int, 2>> &pipes)
{
    for (uint32_t i = 0; i < cmdParam_.localRankSize; ++i) {
        if (pipe(pipes[i].data()) == -1) {
            LOG_ERROR("pipe failed, subProcess:" << i);
            return -1;
        }
        pids[i] = fork();
        if (pids[i] < 0) {
            LOG_ERROR("fork failed, pid:" << pids[i] << " subProcess:" << i);
            return -1;
        }
        if (pids[i] == 0) {
            close(pipes[i][0]);
            RunSubProcess(i, pipes[i][1]);
        }
        close(pipes[i][1]);
    }
    return 0;
}

void BandWidthCalculator::RunSubProcess(uint32_t idx, int32_t pipeFdWrite)
{
    LOG_INFO("subprocess (" << idx << ") start.");
    auto ret = Execute(idx + cmdParam_.deviceId, idx + cmdParam_.localRankStart, cmdParam_.localRankSize,
                       cmdParam_.worldRankSize, pipeFdWrite);
    LOG_INFO("subprocess (" << idx << ") exited" << (ret != 0 ? " with error" : "") << ".");
    std::exit(ret != 0 ? 1 : 0);
}

int32_t BandWidthCalculator::WaitSubProcesses(const std::vector<pid_t> &pids)
{
    std::set<pid_t> remaining(pids.begin(), pids.end());
    while (!remaining.empty()) {
        int status = 0;
        auto child = waitpid(-1, &status, 0);
        if (child < 0 && errno == EINTR) {
            continue;
        }
        if (child > 0) {
            remaining.erase(child);
            if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
                continue;
            }
            LOG_ERROR("subprocess failed, pid:" << child
                                                << " exitCode=" << (WIFEXITED(status) ? WEXITSTATUS(status) : -1)
                                                << " signal=" << (WIFSIGNALED(status) ? WTERMSIG(status) : 0));
        } else {
            LOG_ERROR("waitpid failed, errno:" << errno);
        }
        for (auto pid : remaining) {
            kill(pid, SIGKILL);
        }
        for (auto pid : remaining) {
            while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
        }
        return -1;
    }
    return 0;
}

int32_t BandWidthCalculator::CollectSubProcessResults(std::vector<pid_t> &pids, std::vector<std::array<int, 2>> &pipes)
{
    auto ret = WaitSubProcesses(pids);
    if (ret != 0) {
        for (const auto &pipe : pipes) {
            close(pipe[0]);
        }
        return ret;
    }
    std::vector<BwTestResult> resultVec;
    for (uint32_t i = 0; i < cmdParam_.localRankSize; ++i) {
        ReadPipeResult(pipes[i][0], resultVec);
        close(pipes[i][0]);
    }
    PrintResult(resultVec);
    const size_t directions = cmdParam_.type == CopyType::ALL_DIRECTION ? DIRECTION_TYPE_NUM_MAX - 2 : 1;
    if (resultVec.size() != directions * cmdParam_.localRankSize) {
        LOG_ERROR("incomplete results, received:" << resultVec.size()
                                                  << " expected:" << directions * cmdParam_.localRankSize);
        return -1;
    }
    for (const auto &result : resultVec) {
        if (result.wrongNum > 0) {
            LOG_ERROR("data check failed, rank:" << result.rankId << " wrongNum:" << result.wrongNum);
            return -1;
        }
    }
    return 0;
}

void BandWidthCalculator::ReadPipeResult(int32_t fd, std::vector<BwTestResult> &resultVec)
{
    BwTestResult results[DIRECTION_TYPE_NUM_MAX];
    auto len = sizeof(BwTestResult) * DIRECTION_TYPE_NUM_MAX;
    auto n = read(fd, &results, len);
    if (n == 0) {
        LOG_WARN("pipe " << fd << " no data received");
        return;
    }
    if (n < 0) {
        LOG_ERROR("pipe read failed, fd:" << fd << " errno:" << errno);
        return;
    }
    if (n < len) {
        LOG_WARN("pipe partial data received: " << n << " bytes, fd:" << fd);
        return;
    }
    for (int32_t j = 0; j < DIRECTION_TYPE_NUM_MAX; ++j) {
        if (results[j].flag >= 0) {
            resultVec.push_back(results[j]);
        }
    }
}

int32_t BandWidthCalculator::ValidateDeviceTopology()
{
    uint32_t deviceCount = 0;
    auto ret = aclrtGetDeviceCount(&deviceCount);
    if (ret != 0 || cmdParam_.deviceId >= deviceCount || cmdParam_.localRankSize > deviceCount - cmdParam_.deviceId) {
        LOG_ERROR("invalid device range, device:" << cmdParam_.deviceId << " ranks:" << cmdParam_.localRankSize
                                                  << " deviceCount:" << deviceCount << " ret:" << ret);
        return -1;
    }
    std::set<int32_t> devices;
    std::map<uint32_t, uint32_t> cards;
    for (uint32_t i = 0; i < cmdParam_.localRankSize; ++i) {
        int32_t physical = -1;
        const auto logical = cmdParam_.deviceId + i;
        ret = aclrtGetPhyDevIdByLogicDevId(static_cast<int32_t>(logical), &physical);
        if (ret != 0 || physical < 0 || !devices.insert(physical).second) {
            LOG_ERROR("invalid physical device, logical:" << logical << " physical:" << physical << " ret:" << ret);
            return -1;
        }
        cards[static_cast<uint32_t>(physical) / 2U]++;
    }
    if (cards.size() != cmdParam_.worldRankSize / 2 ||
        std::any_of(cards.begin(), cards.end(), [](const auto &card) { return card.second != 2; })) {
        LOG_ERROR("310P topology requires TP2 on one card with two dies, "
                  "or TP4 on two cards with two dies each; ranks:"
                  << cmdParam_.worldRankSize << " cards:" << cards.size());
        return -1;
    }
    return 0;
}

int32_t BandWidthCalculator::PreInit(uint32_t deviceId, BarrierUtil *&barrier, uint32_t rankId, uint32_t rkSize,
                                     aclrtStream *stream)
{
    CHECK_RET_ERR(barrier != nullptr, "barrier is not nullptr, rank:" << rankId);
    auto ret = aclInit(nullptr);
    CHECK_RET_ERR(ret, "acl init failed, ret:" << ret << " rank:" << rankId);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET_ERR(ret, "acl set device failed, ret:" << ret << " deviceId:" << deviceId << " rank:" << rankId);
    ret = ValidateDeviceTopology();
    CHECK_RET_ERR(ret, "device topology validation failed, ret:" << ret << " rank:" << rankId);

    aclrtStream ss = nullptr;
    ret = aclrtCreateStream(&ss);
    CHECK_RET_ERR(ret, "acl create stream failed, ret:" << ret << " rank:" << rankId);

    ret = smem_init(0);
    CHECK_RET_ERR(ret, "smem init failed, ret:" << ret << " rank:" << rankId);

    smem_set_log_level(2);

    smem_bm_config_t config;
    (void)smem_bm_config_init(&config);
    config.autoRanking = false;
    config.rankId = rankId;
    if (rankId != 0) {
        config.startConfigStoreServer = false;
    }
    ret = smem_bm_init(cmdParam_.ipPort.c_str(), rkSize, deviceId, &config);
    CHECK_RET_ERR(ret, "smem bm init failed, ret:" << ret << " rank:" << rankId);

    barrier = new (std::nothrow) BarrierUtil;
    CHECK_RET_ERR((barrier == nullptr), "malloc barrier failed, rank:" << rankId);
    ret = barrier->Init(deviceId, rankId, rkSize, ReplacePort(cmdParam_.ipPort, BARRIOR_PORT));
    CHECK_RET_ERR(ret, "barrier init failed, ret:" << ret << " rank:" << rankId << " " << errno);

    *stream = ss;
    LOG_INFO(" ==================== [TEST] init, rank:" << rankId << " devId:" << deviceId);
    return 0;
}

void BandWidthCalculator::FinalizeAll(uint32_t deviceId, BarrierUtil *&barrier, aclrtStream *stream)
{
    if (readbackScratch_ != nullptr) {
        (void)aclrtFreeHost(readbackScratch_);
        readbackScratch_ = nullptr;
    }
    if (localDram_ != nullptr) {
        (void)aclrtFreeHost(localDram_);
        localDram_ = nullptr;
    }
    if (barrier != nullptr) {
        delete barrier;
        barrier = nullptr;
    }
    localHbm_ = nullptr;
    localDram_ = nullptr;
    smem_bm_uninit(0);
    if (stream != nullptr) {
        aclrtDestroyStream(*stream);
    }
    aclrtResetDevice(deviceId);
    aclFinalize();
}

int32_t BandWidthCalculator::CreateAndJoinPools(uint32_t rankId)
{
    // HBM 池: SDMA op 位 -> 310P HAL VMM 段 + aclrtMemcpy 算子(DRAM 参数必须为 0)
    hbmHandle_ = smem_bm_create(0, 0, SMEMB_DATA_OP_SDMA, 0, cmdParam_.hbmPoolSize, 0);
    CHECK_RET_ERR((hbmHandle_ == nullptr), "smem_bm_create(HBM) failed, rank:" << rankId
                                                                          << " hbmPoolSize:" << cmdParam_.hbmPoolSize);
    auto ret = smem_bm_join(hbmHandle_, 0);
    CHECK_RET_ERR(ret, "smem_bm_join(HBM) failed, ret:" << ret << " rank:" << rankId);

    // DRAM 池: HOST_SHM, 禁止与 HBM 同实体(smem_bm 层强校验), 必须独立 entity
    dramHandle_ = smem_bm_create(1, 0, SMEMB_DATA_OP_HOST_SHM, cmdParam_.dramPoolSize, 0, 0);
    CHECK_RET_ERR((dramHandle_ == nullptr), "smem_bm_create(DRAM) failed, rank:" << rankId
                                                                           << " dramPoolSize:" << cmdParam_.dramPoolSize);
    ret = smem_bm_join(dramHandle_, 0);
    CHECK_RET_ERR(ret, "smem_bm_join(DRAM) failed, ret:" << ret << " rank:" << rankId);
    LOG_INFO("smem_bm_join(HBM+DRAM) ok, rank:" << rankId);
    return 0;
}

void BandWidthCalculator::DestroyPools()
{
    // 逆序销毁: DRAM 后建先毁(对齐 07 示例)
    if (dramHandle_ != nullptr) {
        smem_bm_destroy(dramHandle_);
        dramHandle_ = nullptr;
    }
    if (hbmHandle_ != nullptr) {
        smem_bm_destroy(hbmHandle_);
        hbmHandle_ = nullptr;
    }
}

smem_bm_t BandWidthCalculator::HandleForRmt(smem_bm_mem_type rmtMemType) const
{
    return (rmtMemType == SMEM_MEM_TYPE_DEVICE) ? hbmHandle_ : dramHandle_;
}

int32_t BandWidthCalculator::PrepareLocalMem(uint32_t rankId)
{
    const uint64_t len = cmdParam_.batchSize * cmdParam_.copySize;
    void *deviceGva = smem_bm_ptr_by_mem_type(hbmHandle_, SMEM_MEM_TYPE_DEVICE, rankId);
    CHECK_RET_ERR(deviceGva == nullptr, "get local device pool address failed, rank:" << rankId);
    auto ret = smem_bm_gva_to_va(hbmHandle_, deviceGva, SMEM_MEM_TYPE_LOCAL_DEVICE, &localHbm_);
    CHECK_RET_ERR(ret != 0 || localHbm_ == nullptr, "map local device pool failed, rank:" << rankId << " ret:" << ret);
    ret = aclrtMallocHost(&localDram_, len);
    CHECK_RET_ERR(ret != 0 || localDram_ == nullptr, "allocate pinned host buffer failed, ret:" << ret);
    ret = aclrtMallocHost(&readbackScratch_, len);
    CHECK_RET_ERR(ret != 0 || readbackScratch_ == nullptr, "allocate pinned readback buffer failed, ret:" << ret);
    expected_.resize(len);
    GenerateData(expected_.data(), static_cast<int32_t>(rankId), len);
    ret = CopyDevMemInChunks(localHbm_, expected_.data(), len, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET_ERR(ret, "initialize device pool failed, rank:" << rankId << " ret:" << ret);
    std::memcpy(localDram_, expected_.data(), len);
    return 0;
}

int32_t BandWidthCalculator::RestoreLocalPayload(smem_bm_mem_type localMemType)
{
    const uint64_t len = cmdParam_.batchSize * cmdParam_.copySize;
    if (localMemType == SMEM_MEM_TYPE_LOCAL_DEVICE) {
        auto ret = CopyDevMemInChunks(localHbm_, expected_.data(), len, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET_ERR(ret, "restore device payload failed, ret:" << ret);
    } else if (localMemType == SMEM_MEM_TYPE_LOCAL_HOST) {
        std::memcpy(localDram_, expected_.data(), len);
    } else {
        LOG_ERROR("invalid local memory type:" << localMemType);
        return -1;
    }
    return 0;
}

int32_t BandWidthCalculator::PrepareCopyParam(smem_bm_mem_type localMemType, smem_bm_mem_type rmtMemType,
                                              uint32_t gvaRankId, smem_bm_t handle, BatchCopyParam &param)
{
    if (rmtMemType != SMEM_MEM_TYPE_DEVICE && rmtMemType != SMEM_MEM_TYPE_HOST) {
        LOG_ERROR("rmtMemType type error, localMemType:" << localMemType << " rmtMemType:" << rmtMemType);
        return -1;
    }
    void *localPtr = nullptr;
    if (localMemType == SMEM_MEM_TYPE_LOCAL_DEVICE) {
        localPtr = localHbm_;
    } else if (localMemType == SMEM_MEM_TYPE_LOCAL_HOST) {
        localPtr = localDram_;
    }
    CHECK_RET_ERR((localPtr == nullptr), "localPtr is nullptr, localMemType:" << localMemType);
    uint64_t gva = (uint64_t)smem_bm_ptr_by_mem_type(handle, rmtMemType, gvaRankId);
    CHECK_RET_ERR((gva == 0), "get pool gva failed, rmtMemType:" << rmtMemType << " gvaRankId:" << gvaRankId);
    // 与上游一致：本地端位于首个 batch，对端池地址后移一个 batch。
    uint64_t offset = cmdParam_.copySize * cmdParam_.batchSize;
    for (uint32_t i = 0; i < param.batchSize; i++) {
        param.localAddrs[i] = reinterpret_cast<void *>((uintptr_t)localPtr + i * cmdParam_.copySize);
        param.globalAddrs[i] = reinterpret_cast<void *>(gva + offset);
        param.dataSizes[i] = cmdParam_.copySize;
        offset += cmdParam_.copySize;
    }
    return 0;
}

int64_t BandWidthCalculator::CheckCopyResult(smem_bm_mem_type localMemType, smem_bm_mem_type rmtMemType,
                                             uint32_t gvaRankId, smem_bm_t handle, bool isPut)
{
    const uint64_t len = cmdParam_.copySize * cmdParam_.batchSize;
    std::vector<uint8_t> localBuf(len);
    int ret = 0;
    if (localMemType == SMEM_MEM_TYPE_LOCAL_DEVICE) {
        ret = CopyDevMemInChunks(readbackScratch_, localHbm_, len, ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET_ERR(ret, "read local device memory failed, ret:" << ret);
        std::memcpy(localBuf.data(), readbackScratch_, len);
    } else {
        std::memcpy(localBuf.data(), localDram_, len);
    }
    void *gva = smem_bm_ptr_by_mem_type(handle, rmtMemType, gvaRankId);
    CHECK_RET_ERR(gva == nullptr, "get pool check address failed, rank:" << gvaRankId);
    smem_copy_params params{};
    params.src = static_cast<uint8_t *>(gva) + len;
    params.dest = readbackScratch_;
    params.dataSize = len;
    ret = smem_bm_copy(handle, &params, SMEMB_COPY_G2H, 0);
    CHECK_RET_ERR(ret, "read pool result failed, rank:" << gvaRankId << " ret:" << ret);
    auto expected = isPut ? expected_.data() : localBuf.data();
    auto wrongNum = CheckData(expected, readbackScratch_, len);
    if (wrongNum != 0) {
        LOG_ERROR("data check failed, rank:" << gvaRankId << " wrongNum:" << wrongNum);
    }
    return wrongNum;
}

void BandWidthCalculator::PrintResult(std::vector<BwTestResult> &results)
{
    if (results.empty()) {
        LOG_INFO("No bandwidth test results available.");
        return;
    }

    std::vector<BwTestResult> sortedResults = results;
    std::sort(sortedResults.begin(), sortedResults.end(), [](const BwTestResult &a, const BwTestResult &b) {
        if (a.flag != b.flag) {
            return a.flag < b.flag;
        }
        return a.devId < b.devId;
    });

    std::cout << std::endl
              << "  copy_size:" << results[0].copySize << "  copy_count:" << results[0].copyCount
              << "  warmup_count:" << WARMUP_COUNT << "  batch_size:" << results[0].batchSize
              << "  host_mem:pinned  device_mem:pool" << std::endl;
    std::cout << "----------------------------------------------------------"
                 "Band Width Test(310P dual pool)----------------------------------------------------------\n";
    const int32_t DIGIT_WIDTH = 10;
    std::cout << std::left << std::setw(DIGIT_WIDTH) << "Type" << std::setw(6) << "Pool" << std::setw(DIGIT_WIDTH)
              << "NPU" << std::setw(DIGIT_WIDTH) << "Rank" << std::setw(20) << "TotalSize(KB)" << std::setw(20)
              << "TotalTime(us)" << std::setw(20) << "AvgTime(us)" << std::setw(20) << "BW(GB/s)"
              << std::setw(DIGIT_WIDTH) << "WrongBytes(B)" << std::endl;

    for (const auto &r : sortedResults) {
        if (r.flag < 0) {
            continue;
        }
        uint64_t totalKB = r.copySize * r.copyCount * r.batchSize / 1024;
        uint64_t avgTimeUs = r.totalTimeUs / r.copyCount;
        auto bandwidthGBps = totalKB * 1024.0 / r.totalTimeUs / 1000.0;

        std::cout << std::left << std::setw(DIGIT_WIDTH) << r.typeName << std::setw(6)
                  << PoolNameOfDirection(static_cast<CopyType>(r.flag)) << std::setw(DIGIT_WIDTH) << r.devId
                  << std::setw(DIGIT_WIDTH) << r.rankId << std::setw(20) << totalKB << std::setw(20) << r.totalTimeUs
                  << std::setw(20) << std::fixed << std::setprecision(0) << avgTimeUs << std::setw(20) << std::fixed
                  << std::setprecision(3) << bandwidthGBps << std::setw(DIGIT_WIDTH) << r.wrongNum << std::endl;
    }
    std::cout << std::endl;
}

void BandWidthCalculator::SendResult(BwTestResult *results, int32_t pipeFdWrite)
{
    if (pipeFdWrite == 0) {
        return;
    }
    auto len = sizeof(BwTestResult) * DIRECTION_TYPE_NUM_MAX;
    auto ret = write(pipeFdWrite, results, len);
    if (ret != len) {
        LOG_ERROR("pipe write failed, errno:" << errno);
    }
    close(pipeFdWrite);
}

int32_t BandWidthCalculator::Execute(uint32_t deviceId, uint32_t rankId, uint32_t localRankNum, uint32_t rkSize,
                                     int32_t pipeFdWrite)
{
    aclrtStream stream;
    BarrierUtil *barrier = nullptr;
    auto ret = PreInit(deviceId, barrier, rankId, rkSize, &stream);
    CHECK_RET_ERR(ret, "pre init failed, ret:" << ret << " rank:" << rankId);

    ret = CreateAndJoinPools(rankId); // 根因错误已记录
    if (ret == 0) {
        ret = barrier->Barrier();
        if (ret != 0) {
            LOG_ERROR("barrier failed after pools join, ret:" << ret << " rank:" << rankId);
        }
    }
    if (ret == 0) {
        ret = PrepareLocalMem(rankId); // 根因错误已记录
    }
    if (ret == 0) {
        ret = barrier->Barrier();
        if (ret != 0) {
            LOG_ERROR("barrier failed after prepare local mem, ret:" << ret << " rank:" << rankId);
        }
    }
    if (ret != 0) {
        DestroyPools();
        FinalizeAll(deviceId, barrier, &stream);
        return -1;
    }
    LOG_INFO(" ==================== [TEST] bm init ok, rank:" << rankId);

    BwTestResult testResults[DIRECTION_TYPE_NUM_MAX];
    for (auto i = 0; i < DIRECTION_TYPE_NUM_MAX; ++i) {
        testResults[i].flag = -1;
        testResults[i].devId = deviceId;
        testResults[i].rankId = rankId;
    }
    ret = BandWidthCalculation(barrier, rankId, GenRmtRankId(rankId, localRankNum, cmdParam_.worldRankSize),
                               testResults);
    if (ret == 0) {
        SendResult(testResults, pipeFdWrite);
    }
    DestroyPools();
    FinalizeAll(deviceId, barrier, &stream);
    return ret;
}

int32_t BandWidthCalculator::BandWidthCalculation(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId,
                                                  BwTestResult *results)
{
    static const OptFunc OPT_FUNC_MAP[DIRECTION_TYPE_NUM_MAX] = {
        &BandWidthCalculator::H2D,  &BandWidthCalculator::D2H,  &BandWidthCalculator::H2RD, &BandWidthCalculator::H2RH,
        &BandWidthCalculator::D2RD, &BandWidthCalculator::D2RH, &BandWidthCalculator::RH2D, &BandWidthCalculator::RH2H,
        &BandWidthCalculator::RD2D, &BandWidthCalculator::RD2H,
    };
    if (static_cast<int32_t>(cmdParam_.type) > DIRECTION_TYPE_NUM_MAX || static_cast<int32_t>(cmdParam_.type) < 0) {
        LOG_ERROR("copy type error" << static_cast<int32_t>(cmdParam_.type));
        return -1;
    }
    if (cmdParam_.type != CopyType::ALL_DIRECTION) {
        if (!isMaster_) {
            barrier->Barrier();
        }
        (this->*OPT_FUNC_MAP[static_cast<int32_t>(cmdParam_.type)])(barrier, rankId, remoteRankId, results);
        if (isMaster_) {
            barrier->Barrier();
        }
        return 0;
    }
    for (auto i = 0; i < DIRECTION_TYPE_NUM_MAX; ++i) {
        if (i == static_cast<int32_t>(CopyType::HOST_TO_DEVICE) ||
            i == static_cast<int32_t>(CopyType::DEVICE_TO_HOST)) {
            continue;
        }
        if (!isMaster_) {
            barrier->Barrier();
        }
        (this->*OPT_FUNC_MAP[i])(barrier, rankId, remoteRankId, results);
        if (isMaster_) {
            barrier->Barrier();
        }
    }
    return 0;
}

void BandWidthCalculator::BatchCopyPut(smem_bm_mem_type localMemType, smem_bm_mem_type rmtMemType, uint32_t gvaRankId,
                                       smem_bm_t handle, CopyType type, BwTestResult &result)
{
    void *localAddrs[cmdParam_.batchSize];
    void *globalAddrs[cmdParam_.batchSize];
    uint64_t sizeList[cmdParam_.batchSize];
    BatchCopyParam tmpParam = {(void **)localAddrs, globalAddrs, sizeList, static_cast<uint32_t>(cmdParam_.batchSize)};
    int ret = RestoreLocalPayload(localMemType);
    CHECK_RET_VOID(ret, "restore local payload failed, ret:" << ret);
    ret = PrepareCopyParam(localMemType, rmtMemType, gvaRankId, handle, tmpParam);
    CHECK_RET_VOID(ret, "prepare local failed, ret:" << ret << " rank:" << gvaRankId);

    smem_batch_copy_params param = {};
    param.sources = tmpParam.localAddrs;
    param.destinations = tmpParam.globalAddrs;
    param.dataSizes = tmpParam.dataSizes;
    param.batchSize = tmpParam.batchSize;

    smem_bm_copy_type copyType = SMEMB_COPY_L2G;
    if (localMemType == SMEM_MEM_TYPE_LOCAL_DEVICE) {
        copyType = SMEMB_COPY_L2G;
    } else if (localMemType == SMEM_MEM_TYPE_LOCAL_HOST) {
        copyType = SMEMB_COPY_H2G;
    } else {
        LOG_ERROR("localMemType type error, localMemType:" << localMemType << " rmtMemType:" << rmtMemType);
        return;
    }
    uint64_t totalTimeUs = 0;
    for (uint64_t i = 0; i < cmdParam_.copyCount + WARMUP_COUNT; ++i) {
        const uint64_t start = TimeNs();
        ret = smem_bm_copy_batch(handle, &param, copyType, 0);
        CHECK_RET_VOID(ret, "copy failed, ret:" << ret << " rank:" << gvaRankId);
        const uint64_t elapsed = (TimeNs() - start) / 1000;
        if (i >= WARMUP_COUNT) {
            totalTimeUs += elapsed;
        }
    }
    auto direction = CopyType2Str(type);
    result.wrongNum = CheckCopyResult(localMemType, rmtMemType, gvaRankId, handle, true);
    if (result.wrongNum == -1) {
        LOG_WARN(direction << " readback unavailable, rank:" << gvaRankId);
    } else if (result.wrongNum > 0) {
        LOG_WARN(direction << " check data wrong num:" << result.wrongNum << ", rank:" << gvaRankId);
    }
    result.totalTimeUs = totalTimeUs;
    result.copySize = cmdParam_.copySize;
    result.batchSize = cmdParam_.batchSize;
    result.copyCount = cmdParam_.copyCount;
    result.flag = static_cast<int32_t>(type);
    std::fill_n(result.typeName, sizeof(result.typeName), 0);
    std::copy_n(direction.begin(), std::min(direction.size(), sizeof(result.typeName) - 1), result.typeName);
    LOG_INFO(direction << " finished. rank: " << gvaRankId << ", flag:" << result.flag);
}

void BandWidthCalculator::BatchCopyGet(smem_bm_mem_type localMemType, smem_bm_mem_type rmtMemType, uint32_t gvaRankId,
                                       smem_bm_t handle, CopyType type, BwTestResult &result)
{
    void *localAddrs[cmdParam_.batchSize];
    void *globalAddrs[cmdParam_.batchSize];
    uint64_t sizeList[cmdParam_.batchSize];
    BatchCopyParam tmpParam = {(void **)localAddrs, globalAddrs, sizeList, static_cast<uint32_t>(cmdParam_.batchSize)};
    int ret = PrepareCopyParam(localMemType, rmtMemType, gvaRankId, handle, tmpParam);
    CHECK_RET_VOID(ret, "prepare local failed, ret:" << ret << " rank:" << gvaRankId);

    smem_batch_copy_params param = {};
    param.sources = tmpParam.globalAddrs;
    param.destinations = tmpParam.localAddrs;
    param.dataSizes = tmpParam.dataSizes;
    param.batchSize = tmpParam.batchSize;

    smem_bm_copy_type copyType = SMEMB_COPY_G2L;
    if (localMemType == SMEM_MEM_TYPE_LOCAL_DEVICE) {
        copyType = SMEMB_COPY_G2L;
    } else if (localMemType == SMEM_MEM_TYPE_LOCAL_HOST) {
        copyType = SMEMB_COPY_G2H;
    } else {
        LOG_ERROR("localMemType type error, localMemType:" << localMemType << " rmtMemType:" << rmtMemType);
        return;
    }
    uint64_t totalTimeUs = 0;
    for (uint64_t i = 0; i < cmdParam_.copyCount + WARMUP_COUNT; ++i) {
        const uint64_t start = TimeNs();
        ret = smem_bm_copy_batch(handle, &param, copyType, 0);
        CHECK_RET_VOID(ret, "copy failed, ret:" << ret << " rank:" << gvaRankId);
        const uint64_t elapsed = (TimeNs() - start) / 1000;
        if (i >= WARMUP_COUNT) {
            totalTimeUs += elapsed;
        }
    }
    auto direction = CopyType2Str(type);
    result.wrongNum = CheckCopyResult(localMemType, rmtMemType, gvaRankId, handle, false);
    if (result.wrongNum == -1) {
        LOG_WARN(direction << " readback unavailable, rank:" << gvaRankId);
    } else if (result.wrongNum > 0) {
        LOG_ERROR(direction << " check data wrong num:" << result.wrongNum << ", rank:" << gvaRankId);
    }
    result.totalTimeUs = totalTimeUs;
    result.copySize = cmdParam_.copySize;
    result.batchSize = cmdParam_.batchSize;
    result.copyCount = cmdParam_.copyCount;
    result.flag = static_cast<int32_t>(type);
    std::fill_n(result.typeName, sizeof(result.typeName), 0);
    std::copy_n(direction.begin(), std::min(direction.size(), sizeof(result.typeName) - 1), result.typeName);
    LOG_INFO(direction << " finished. rank: " << gvaRankId << ", flag:" << result.flag);
}

void BandWidthCalculator::H2D(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId, BwTestResult *results)
{
    BatchCopyPut(SMEM_MEM_TYPE_LOCAL_HOST, SMEM_MEM_TYPE_DEVICE, rankId, HandleForRmt(SMEM_MEM_TYPE_DEVICE),
                 CopyType::HOST_TO_DEVICE, results[static_cast<int32_t>(CopyType::HOST_TO_DEVICE)]);
    auto ret = barrier->Barrier();
    CHECK_RET_VOID(ret, "barrier failed after H2D, ret:" << ret << " rank:" << rankId);
}

void BandWidthCalculator::D2H(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId, BwTestResult *results)
{
    BatchCopyPut(SMEM_MEM_TYPE_LOCAL_DEVICE, SMEM_MEM_TYPE_HOST, rankId, HandleForRmt(SMEM_MEM_TYPE_HOST),
                 CopyType::DEVICE_TO_HOST, results[static_cast<int32_t>(CopyType::DEVICE_TO_HOST)]);
    auto ret = barrier->Barrier();
    CHECK_RET_VOID(ret, "barrier failed after D2H, ret:" << ret << " rank:" << rankId);
}

void BandWidthCalculator::H2RD(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId, BwTestResult *results)
{
    BatchCopyPut(SMEM_MEM_TYPE_LOCAL_HOST, SMEM_MEM_TYPE_DEVICE, remoteRankId, HandleForRmt(SMEM_MEM_TYPE_DEVICE),
                 CopyType::HOST_TO_REMOTE_DEVICE, results[static_cast<int32_t>(CopyType::HOST_TO_REMOTE_DEVICE)]);
    auto ret = barrier->Barrier();
    CHECK_RET_VOID(ret, "barrier failed after H2RD, ret:" << ret << " rank:" << rankId);
}

void BandWidthCalculator::H2RH(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId, BwTestResult *results)
{
    BatchCopyPut(SMEM_MEM_TYPE_LOCAL_HOST, SMEM_MEM_TYPE_HOST, remoteRankId, HandleForRmt(SMEM_MEM_TYPE_HOST),
                 CopyType::HOST_TO_REMOTE_HOST, results[static_cast<int32_t>(CopyType::HOST_TO_REMOTE_HOST)]);
    auto ret = barrier->Barrier();
    CHECK_RET_VOID(ret, "barrier failed after H2RH, ret:" << ret << " rank:" << rankId);
}

void BandWidthCalculator::D2RD(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId, BwTestResult *results)
{
    BatchCopyPut(SMEM_MEM_TYPE_LOCAL_DEVICE, SMEM_MEM_TYPE_DEVICE, remoteRankId, HandleForRmt(SMEM_MEM_TYPE_DEVICE),
                 CopyType::DEVICE_TO_REMOTE_DEVICE, results[static_cast<int32_t>(CopyType::DEVICE_TO_REMOTE_DEVICE)]);
    auto ret = barrier->Barrier();
    CHECK_RET_VOID(ret, "barrier failed after D2RD, ret:" << ret << " rank:" << rankId);
}

void BandWidthCalculator::D2RH(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId, BwTestResult *results)
{
    BatchCopyPut(SMEM_MEM_TYPE_LOCAL_DEVICE, SMEM_MEM_TYPE_HOST, remoteRankId, HandleForRmt(SMEM_MEM_TYPE_HOST),
                 CopyType::DEVICE_TO_REMOTE_HOST, results[static_cast<int32_t>(CopyType::DEVICE_TO_REMOTE_HOST)]);
    auto ret = barrier->Barrier();
    CHECK_RET_VOID(ret, "barrier failed after D2RH, ret:" << ret << " rank:" << rankId);
}

void BandWidthCalculator::RH2D(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId, BwTestResult *results)
{
    BatchCopyGet(SMEM_MEM_TYPE_LOCAL_DEVICE, SMEM_MEM_TYPE_HOST, remoteRankId, HandleForRmt(SMEM_MEM_TYPE_HOST),
                 CopyType::REMOTE_HOST_TO_DEVICE, results[static_cast<int32_t>(CopyType::REMOTE_HOST_TO_DEVICE)]);
    auto ret = barrier->Barrier();
    CHECK_RET_VOID(ret, "barrier failed after RH2D, ret:" << ret << " rank:" << rankId);
}

void BandWidthCalculator::RH2H(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId, BwTestResult *results)
{
    BatchCopyGet(SMEM_MEM_TYPE_LOCAL_HOST, SMEM_MEM_TYPE_HOST, remoteRankId, HandleForRmt(SMEM_MEM_TYPE_HOST),
                 CopyType::REMOTE_HOST_TO_HOST, results[static_cast<int32_t>(CopyType::REMOTE_HOST_TO_HOST)]);
    auto ret = barrier->Barrier();
    CHECK_RET_VOID(ret, "barrier failed after RH2H, ret:" << ret << " rank:" << rankId);
}

void BandWidthCalculator::RD2D(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId, BwTestResult *results)
{
    BatchCopyGet(SMEM_MEM_TYPE_LOCAL_DEVICE, SMEM_MEM_TYPE_DEVICE, remoteRankId, HandleForRmt(SMEM_MEM_TYPE_DEVICE),
                 CopyType::REMOTE_DEVICE_TO_DEVICE, results[static_cast<int32_t>(CopyType::REMOTE_DEVICE_TO_DEVICE)]);
    auto ret = barrier->Barrier();
    CHECK_RET_VOID(ret, "barrier failed after RD2D, ret:" << ret << " rank:" << rankId);
}

void BandWidthCalculator::RD2H(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId, BwTestResult *results)
{
    BatchCopyGet(SMEM_MEM_TYPE_LOCAL_HOST, SMEM_MEM_TYPE_DEVICE, remoteRankId, HandleForRmt(SMEM_MEM_TYPE_DEVICE),
                 CopyType::REMOTE_DEVICE_TO_HOST, results[static_cast<int32_t>(CopyType::REMOTE_DEVICE_TO_HOST)]);
    auto ret = barrier->Barrier();
    CHECK_RET_VOID(ret, "barrier failed after RD2H, ret:" << ret << " rank:" << rankId);
}
