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
#ifndef BAND_WIDTH_CALCULATOR_H
#define BAND_WIDTH_CALCULATOR_H

#include <string>
#include <vector>
#include <array>
#include <unistd.h>
#include <cstdint>
#include <sstream>
#include "barrier_util.h"
#include "common_def.h"
#include "acl/acl.h"
#include "smem.h"
#include "smem_bm.h"

/* 310P BM：TP2使用同卡两个die，TP4使用两张卡且每卡两个die。 */
enum class CopyType {
    HOST_TO_DEVICE = 0,
    DEVICE_TO_HOST,
    HOST_TO_REMOTE_DEVICE,
    HOST_TO_REMOTE_HOST,
    DEVICE_TO_REMOTE_DEVICE,
    DEVICE_TO_REMOTE_HOST,
    REMOTE_HOST_TO_DEVICE,
    REMOTE_HOST_TO_HOST,
    REMOTE_DEVICE_TO_DEVICE,
    REMOTE_DEVICE_TO_HOST,
    ALL_DIRECTION
};

typedef struct {
    void **localAddrs;
    void **globalAddrs;
    uint64_t *dataSizes;
    uint32_t batchSize;
} BatchCopyParam;

typedef struct {
    CopyType type{CopyType::ALL_DIRECTION};
    std::string ipPort{};
    uint32_t worldRankSize{2};
    uint32_t localRankSize{2};
    uint32_t localRankStart{0};
    uint64_t copyCount{1000};
    uint64_t copySize{1024};
    uint64_t batchSize{0}; // 0 follows upstream: max(1, 128MiB / copySize).
    uint32_t deviceId{0};
    uint64_t hbmPoolSize{2ULL << 30};
    uint64_t dramPoolSize{2ULL << 30};
} BwTestParam;

typedef struct {
    int32_t flag;
    char typeName[32];
    uint32_t devId;
    uint32_t rankId;
    uint64_t totalTimeUs;
    uint64_t copySize;
    uint64_t batchSize;
    uint64_t copyCount;
    int64_t wrongNum;
} BwTestResult;

class BandWidthCalculator {
public:
    BandWidthCalculator() = default;
    explicit BandWidthCalculator(BwTestParam &param);
    ~BandWidthCalculator() = default;

    int32_t MultiProcessExecute();
    int32_t MultiThreadExecute();

private:
    int32_t PreInit(uint32_t deviceId, BarrierUtil *&barrier, uint32_t rankId, uint32_t rkSize, aclrtStream *stream);
    void FinalizeAll(uint32_t deviceId, BarrierUtil *&barrier, aclrtStream *stream);

    int32_t ForkSubProcesses(std::vector<pid_t> &pids, std::vector<std::array<int, 2>> &pipes);
    void RunSubProcess(uint32_t idx, int32_t pipeFdWrite);
    int32_t WaitSubProcesses(const std::vector<pid_t> &pids);
    int32_t CollectSubProcessResults(std::vector<pid_t> &pids, std::vector<std::array<int, 2>> &pipes);
    void ReadPipeResult(int32_t fd, std::vector<BwTestResult> &resultVec);

    int32_t CreateAndJoinPools(uint32_t rankId);
    void DestroyPools();
    smem_bm_t HandleForRmt(smem_bm_mem_type rmtMemType) const;

    int32_t ValidateDeviceTopology();
    int32_t PrepareLocalMem(uint32_t rankId);
    int32_t RestoreLocalPayload(smem_bm_mem_type localMemType);
    int32_t PrepareCopyParam(smem_bm_mem_type localMemType, smem_bm_mem_type rmtMemType, uint32_t gvaRankId,
                             smem_bm_t handle, BatchCopyParam &param);
    int64_t CheckCopyResult(smem_bm_mem_type localMemType, smem_bm_mem_type rmtMemType, uint32_t gvaRankId,
                            smem_bm_t handle, bool isPut);

    void PrintResult(std::vector<BwTestResult> &results);
    void SendResult(BwTestResult *results, int32_t pipeFdWrite);

    int32_t Execute(uint32_t deviceId, uint32_t rankId, uint32_t localRankNum, uint32_t rkSize, int32_t pipeFdWrite);

    int32_t BandWidthCalculation(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId,
                                 BwTestResult *results);

    void BatchCopyPut(smem_bm_mem_type localMemType, smem_bm_mem_type rmtMemType, uint32_t gvaRankId,
                      smem_bm_t handle, CopyType type, BwTestResult &result);
    void BatchCopyGet(smem_bm_mem_type localMemType, smem_bm_mem_type rmtMemType, uint32_t gvaRankId,
                      smem_bm_t handle, CopyType type, BwTestResult &result);

    void H2D(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId, BwTestResult *results);
    void D2H(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId, BwTestResult *results);
    void H2RD(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId, BwTestResult *results);
    void H2RH(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId, BwTestResult *results);
    void D2RD(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId, BwTestResult *results);
    void D2RH(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId, BwTestResult *results);
    void RH2D(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId, BwTestResult *results);
    void RH2H(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId, BwTestResult *results);
    void RD2D(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId, BwTestResult *results);
    void RD2H(BarrierUtil *barrier, uint32_t rankId, uint32_t remoteRankId, BwTestResult *results);

private:
    BwTestParam cmdParam_{};
    bool isMaster_ = false;
    void *localDram_ = nullptr;
    void *localHbm_ = nullptr;
    void *readbackScratch_ = nullptr;
    smem_bm_t hbmHandle_ = nullptr;   // entity 0: HBM 池(SDMA op 位, 310P HAL VMM 链路)
    smem_bm_t dramHandle_ = nullptr;  // entity 1: DRAM 池(HOST_SHM, 独立 entity)
    std::vector<uint8_t> expected_;
};

#endif
