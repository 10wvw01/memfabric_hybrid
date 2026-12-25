#if defined(__aarch64__)
#include <gtest/gtest.h>
#include <array>
#include <cstring>
#include <vector>
#include <unistd.h>
#include <cstdarg>
#include <ctime>

extern "C" int SdmaCapacitySleep(useconds_t);
extern "C" long SdmaCapacityClock(long, ...);
#define halSqCqQuery  SdmaCapacityQuery
#define halSqCqConfig SdmaCapacityConfig
#define usleep        SdmaCapacitySleep
#define syscall       SdmaCapacityClock
#include "../../../../src/hybm/ops/hybm_kernel/hybm_sdma_orch_kernel.cc"
#undef syscall
#undef usleep
#undef halSqCqConfig
#undef halSqCqQuery

namespace {
uint32_t queryCount, configCount, sleepCount, nextHead, publishedTail;
uint64_t clockNowNs, clockStepNs;
uint32_t clockCalls;
bool clockFailure;
int configResult, queryResult;
uint64_t stopOnRefresh;
uint32_t headQueries;
bool replayHardware;
SqContext *hardwareContext;
uint32_t hardwareHead;
std::vector<uint16_t> executedTasks;
} // namespace
extern "C" int SdmaCapacitySleep(useconds_t)
{
    ++sleepCount;
    return 0;
}
extern "C" int32_t SdmaCapacityQuery(uint32_t, void *info)
{
    ++queryCount;
    auto *query = static_cast<HalQueryInfo *>(info);
    query->value[0] = nextHead;
    if (stopOnRefresh != 0) {
        if (query->prop == DRV_SQCQ_PROP_SQ_BASE) {
            query->value[0] = static_cast<uint32_t>(hardwareContext->sqBase);
            query->value[1] = hardwareContext->sqBase >> 32;
        } else if (query->prop == DRV_SQCQ_PROP_SQ_DEPTH) {
            query->value[0] = hardwareContext->sqDepth;
        } else if (query->prop == DRV_SQCQ_PROP_SQ_TAIL) {
            query->value[0] = hardwareContext->sqTail;
        } else if (query->prop == DRV_SQCQ_PROP_SQ_HEAD && ++headQueries == 2) {
            storeCell(stopOnRefresh, 1);
        }
    }
    return queryResult;
}
extern "C" int32_t SdmaCapacityConfig(uint32_t, void *info)
{
    ++configCount;
    publishedTail = static_cast<HalConfigInfo *>(info)->value[0];
    if (replayHardware && configResult == 0 && publishedTail != 0) {
        while (hardwareHead != publishedTail) {
            uint16_t task = 0;
            std::memcpy(&task, reinterpret_cast<void *>(hardwareContext->sqBase + hardwareHead * kSqeSize + 6), 2);
            executedTasks.push_back(task);
            hardwareHead = (hardwareHead + 1) % hardwareContext->sqDepth;
        }
        nextHead = hardwareHead;
    }
    return configResult;
}

extern "C" long SdmaCapacityClock(long number, ...)
{
    ++clockCalls;
    if (clockFailure)
        return -1;
    va_list args;
    va_start(args, number);
    (void)va_arg(args, int);
    auto *ts = va_arg(args, timespec *);
    ts->tv_sec = clockNowNs / 1000000000ULL;
    ts->tv_nsec = clockNowNs % 1000000000ULL;
    clockNowNs += clockStepNs;
    va_end(args);
    return 0;
}

class SdmaSqCapacityTest : public testing::Test {
protected:
    alignas(64) std::array<uint8_t, 8 * kSqeSize> ring{};
    alignas(64) std::array<uint8_t, 8192> workspace{};
    ock::mf::HybmSdmaOrchParam param{};
    SqContext context{};
    alignas(8) uint8_t sqe[kSqeSize]{};
    void SetUp() override
    {
        queryCount = configCount = sleepCount = 0;
        clockNowNs = 1000000000ULL;
        clockStepNs = 0;
        clockCalls = 0;
        clockFailure = false;
        nextHead = 2;
        configResult = queryResult = 0;
        stopOnRefresh = 0;
        headQueries = 0;
        replayHardware = false;
        hardwareContext = &context;
        hardwareHead = 0;
        executedTasks.clear();
        param.resultAddr = reinterpret_cast<uint64_t>(workspace.data());
        context.sqBase = reinterpret_cast<uint64_t>(ring.data());
        context.sqDepth = 8;
        context.sqHead = 0;
        context.sqTail = 7;
        context.pendingDoorbell = true;
        std::memset(ring.data(), 0xA5, ring.size());
        std::memset(sqe, 0x3C, sizeof(sqe));
    }
};

TEST_F(SdmaSqCapacityTest, PollingBudgetUsesElapsedTimeInsteadOfScanCount)
{
    EpochBudget budget{};
    param.epochBudgetS = 2;
    ASSERT_EQ(initEpochBudget(&param, budget), 0);
    auto *result = reinterpret_cast<ock::mf::HybmSdmaOrchResult *>(workspace.data());
    EXPECT_EQ(checkEpochBudget(result, budget, 220032), 0);
    clockNowNs = 3000000000ULL;
    EXPECT_EQ(checkEpochBudget(result, budget, 220096), 1);
    EXPECT_EQ(sleepCount, 0U);
}

TEST_F(SdmaSqCapacityTest, PollingClockIsSampledAndHeartbeatStillExpires)
{
    EpochBudget budget{};
    param.epochBudgetS = 2;
    ASSERT_EQ(initEpochBudget(&param, budget), 0);
    auto *result = reinterpret_cast<ock::mf::HybmSdmaOrchResult *>(workspace.data());
    EXPECT_EQ(checkEpochBudget(result, budget, 1), 0);
    EXPECT_EQ(clockCalls, 1U);
    auto *heartbeat = reinterpret_cast<uint64_t *>(workspace.data() + ock::mf::HYBM_SDMA_ORCH_WS_HEARTBEAT_OFF);
    *heartbeat = 20;
    EXPECT_EQ(checkEpochBudget(result, budget, 2), 1);
    EXPECT_EQ(clockCalls, 1U);
}

TEST_F(SdmaSqCapacityTest, PollingClockErrorsAreReported)
{
    EpochBudget budget{};
    clockFailure = true;
    EXPECT_EQ(initEpochBudget(&param, budget), 1370);
    clockFailure = false;
    ASSERT_EQ(initEpochBudget(&param, budget), 0);
    clockFailure = true;
    auto *result = reinterpret_cast<ock::mf::HybmSdmaOrchResult *>(workspace.data());
    EXPECT_EQ(checkEpochBudget(result, budget, 0), -1370);
}

TEST_F(SdmaSqCapacityTest, ResidentPollingDoesNotRequireClockOrHeartbeat)
{
    EpochBudget budget{};
    param.epochBudgetS = ock::mf::HYBM_SDMA_ORCH_EPOCH_BUDGET_RESIDENT;
    clockFailure = true;
    ASSERT_EQ(initEpochBudget(&param, budget), 0);
    auto *result = reinterpret_cast<ock::mf::HybmSdmaOrchResult *>(workspace.data());
    EXPECT_EQ(checkEpochBudget(result, budget, 0), 0);
    EXPECT_EQ(clockCalls, 0U);
}

TEST_F(SdmaSqCapacityTest, FullQueuePublishesPendingTasksAndRefreshesHead)
{
    EXPECT_EQ(submitSqe(&param, &context, sqe), 0);
    EXPECT_EQ(configCount, 1U);
    EXPECT_EQ(queryCount, 1U);
    EXPECT_EQ(clockCalls, 0U);
    EXPECT_EQ(sleepCount, 0U);
    EXPECT_EQ(context.sqHead, 2U);
    EXPECT_EQ(context.sqTail, 0U);
    EXPECT_EQ(ring[0], 0xA5);
}

TEST_F(SdmaSqCapacityTest, WrappedFullQueueAlsoWaitsForConsumption)
{
    context.sqTail = 1;
    context.sqHead = 2;
    nextHead = 4;
    EXPECT_EQ(submitSqe(&param, &context, sqe), 0);
    EXPECT_EQ(configCount, 1U);
    EXPECT_EQ(queryCount, 1U);
    EXPECT_EQ(context.sqHead, 4U);
}

TEST_F(SdmaSqCapacityTest, FullQueueResumesOnNextScan)
{
    nextHead = 0;
    ASSERT_EQ(submitSqe(&param, &context, sqe), SQ_BUSY);
    nextHead = 2;
    EXPECT_EQ(submitSqe(&param, &context, sqe), 0);
    EXPECT_EQ(queryCount, 2U);
    EXPECT_EQ(sleepCount, 0U);
    EXPECT_EQ(context.sqTail, 0U);
}

TEST_F(SdmaSqCapacityTest, StalledConsumerDoesNotChangeQueueOrTail)
{
    nextHead = 0;
    EXPECT_EQ(submitSqe(&param, &context, sqe), SQ_BUSY);
    EXPECT_EQ(context.sqTail, 7U);
    EXPECT_EQ(ring[7 * kSqeSize], 0xA5);
    EXPECT_EQ(queryCount, 1U);
    EXPECT_EQ(clockCalls, 0U);
    EXPECT_EQ(sleepCount, 0U);
}

TEST_F(SdmaSqCapacityTest, DoorbellFailureDoesNotWriteAnotherDescriptor)
{
    configResult = 1;
    EXPECT_NE(submitSqe(&param, &context, sqe), 0);
    EXPECT_EQ(context.sqTail, 7U);
    EXPECT_EQ(ring[7 * kSqeSize], 0xA5);
}

TEST_F(SdmaSqCapacityTest, EmptyFlushDoesNotRingDoorbell)
{
    context.pendingDoorbell = false;
    ASSERT_EQ(flushBatchDoorbell(&param, &context), 0);
    EXPECT_EQ(configCount, 0U);
}

TEST_F(SdmaSqCapacityTest, SuccessfulFlushSubmitsEachTailOnce)
{
    ASSERT_EQ(flushBatchDoorbell(&param, &context), 0);
    EXPECT_EQ(publishedTail, 7U);
    EXPECT_FALSE(context.pendingDoorbell);
    ASSERT_EQ(flushBatchDoorbell(&param, &context), 0);
    EXPECT_EQ(configCount, 1U);
}

TEST_F(SdmaSqCapacityTest, FailedFlushKeepsDescriptorsPendingForRetry)
{
    configResult = 1;
    ASSERT_EQ(flushBatchDoorbell(&param, &context), 1390);
    EXPECT_TRUE(context.pendingDoorbell);
    configResult = 0;
    ASSERT_EQ(flushBatchDoorbell(&param, &context), 0);
    EXPECT_EQ(configCount, 2U);
    EXPECT_EQ(publishedTail, 7U);
    EXPECT_FALSE(context.pendingDoorbell);
}

TEST_F(SdmaSqCapacityTest, QueueWithSpaceDoesNotPublishEarly)
{
    context.sqTail = 6;
    EXPECT_EQ(submitSqe(&param, &context, sqe), 0);
    EXPECT_EQ(configCount, 0U);
    EXPECT_EQ(queryCount, 0U);
    EXPECT_EQ(context.sqTail, 7U);
}

TEST_F(SdmaSqCapacityTest, WholeTransferReservesSpaceBeforeWritingDescriptors)
{
    context.sqTail = 6;
    nextHead = 6;
    ock::mf::HybmSdmaReqMail mail{0, 0, 4, 0};
    EXPECT_EQ(issueMailSqes(&param, &context, 0, mail, 0, 0, 0), 0);
    EXPECT_EQ(configCount, 1U);
    EXPECT_EQ(publishedTail, 6U);
    EXPECT_EQ(queryCount, 1U);
    EXPECT_EQ(context.sqTail, 1U);
}

TEST_F(SdmaSqCapacityTest, PendingTransfersSurviveQueueWrap)
{
    replayHardware = true;
    context.sqTail = 6;
    context.nextTaskId = 6;
    for (uint16_t task = 0; task < 6; ++task)
        std::memcpy(ring.data() + task * kSqeSize + 6, &task, 2);
    ock::mf::HybmSdmaReqMail mail{0, 0, 4, 0};
    ASSERT_EQ(issueMailSqes(&param, &context, 0, mail, 0, 0, 0), 0);
    ASSERT_EQ(flushBatchDoorbell(&param, &context), 0);
    EXPECT_EQ(executedTasks, (std::vector<uint16_t>{0, 1, 2, 3, 4, 5, 6, 7, 8}));
}

TEST_F(SdmaSqCapacityTest, TaskIdsWrapAcrossSignalCompletionAndNextTransfer)
{
    context.sqTail = 0;
    context.nextTaskId = UINT16_MAX - 1;
    replayHardware = true;
    ock::mf::HybmSdmaReqMail mail{0x1000, 0x2000, 4, 0};
    ASSERT_EQ(issueMailSqes(&param, &context, 0, mail, 0x3000, 0x4000, 0, 0x5000), 0);
    ASSERT_EQ(issueMailSqes(&param, &context, 0, mail, 0x3000, 0x4000, 0), 0);
    ASSERT_EQ(flushBatchDoorbell(&param, &context), 0);
    EXPECT_EQ(executedTasks, (std::vector<uint16_t>{65534, 65535, 0, 1, 2}));
}

class SdmaDirectionTest : public SdmaSqCapacityTest {
protected:
    std::vector<uint64_t> reserved = std::vector<uint64_t>(SMEM_SHM_SDMA_RESERVED / sizeof(uint64_t), 0);
    void SetUp() override
    {
        SdmaSqCapacityTest::SetUp();
        param.rank = 0;
        param.rankCount = 2;
        param.symSize = 64UL * 1024UL * 1024UL;
        param.physSize = param.symSize;
        param.poolBaseGva = 0x100000000ULL;
        param.resBase = reinterpret_cast<uint64_t>(reserved.data());
        context.sqTail = 0;
        context.sqHead = 0;
        context.pendingDoorbell = false;
    }

    void SetMail(bool isGet, uint64_t imm = 0)
    {
        auto *mail = reinterpret_cast<ock::mf::HybmSdmaReqMail *>(
            param.resBase + SMEM_SHM_SDMA_RS_REQ_RING);
        const uint64_t local = param.poolBaseGva + 4096;
        const uint64_t remote = param.poolBaseGva + param.symSize + 8192;
        *mail = {isGet ? remote : local, isGet ? local : remote, (80 * 1024) | (1ULL << 63), imm};
    }

    uint64_t DescriptorAddress(uint32_t descriptor, uint32_t offset)
    {
        uint64_t value = 0;
        std::memcpy(&value, ring.data() + descriptor * kSqeSize + offset, sizeof(value));
        return value;
    }
};

TEST_F(SdmaDirectionTest, DisabledDiagnosticsLeaveWorkspaceUntouched)
{
    workspace.fill(0xA5);
    const auto snapshot = workspace;
    SetMail(false);
    ASSERT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 0);
    ASSERT_EQ(flushBatchDoorbell(&param, &context), 0);
    EXPECT_EQ(workspace, snapshot);
    EXPECT_EQ(context.sqTail, 2U);
    EXPECT_EQ(loadCell(param.resBase + SMEM_SHM_SDMA_RS_REQ_HEAD), 1U);
}

TEST_F(SdmaDirectionTest, GetUsesRemoteSourceAndLocalCompletion)
{
    SetMail(true);
    ASSERT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 0);
    EXPECT_EQ(context.sqTail, 2U);
    EXPECT_EQ(DescriptorAddress(0, 32), param.poolBaseGva + param.symSize + 8192);
    EXPECT_EQ(DescriptorAddress(0, 40), param.poolBaseGva + 4096);
    EXPECT_EQ(DescriptorAddress(1, 40), param.resBase + SMEM_SHM_SDMA_RS_QUIET);
    EXPECT_EQ(loadCell(param.resBase + SMEM_SHM_SDMA_RS_REQ_HEAD), 1U);
}

TEST_F(SdmaDirectionTest, SdmaV2UsesOverflowAddressAtByte48AndClearsTrailingBytes)
{
    param.overflowAddr = 0x123456789ac0ULL;
    SetMail(false, (0x5244ULL << 48) | (0x02ULL << 40));
    ASSERT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 0);
    ASSERT_EQ(context.sqTail, 2U);
    // 数据 ADD 和本地完成 COPY 共用 310P V2 的溢出地址字段。
    for (uint32_t index = 0; index < context.sqTail; ++index) {
        EXPECT_EQ(DescriptorAddress(index, 48), param.overflowAddr);
        EXPECT_EQ(DescriptorAddress(index, 56), 0U);
    }
}

TEST_F(SdmaDirectionTest, PutRetainsRemoteDestinationAndAddOpcode)
{
    SetMail(false, (0x5244ULL << 48) | (0x02ULL << 40));
    ASSERT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 0);
    EXPECT_EQ(DescriptorAddress(0, 32), param.poolBaseGva + 4096);
    EXPECT_EQ(DescriptorAddress(0, 40), param.poolBaseGva + param.symSize + 8192);
    EXPECT_EQ(ring[16], 0x02);
    EXPECT_EQ(context.sqTail, 2U);
}

TEST_F(SdmaDirectionTest, GetSupportsOrdinaryLocalDeviceMemory)
{
    SetMail(true);
    auto *mail = reinterpret_cast<ock::mf::HybmSdmaReqMail *>(param.resBase + SMEM_SHM_SDMA_RS_REQ_RING);
    mail->dst = 0x200000000ULL;
    ASSERT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 0);
    EXPECT_EQ(DescriptorAddress(0, 40), 0x200000000ULL);
}

TEST_F(SdmaDirectionTest, PutSupportsOrdinaryLocalDeviceMemory)
{
    SetMail(false);
    auto *mail = reinterpret_cast<ock::mf::HybmSdmaReqMail *>(param.resBase + SMEM_SHM_SDMA_RS_REQ_RING);
    mail->src = 0x200000000ULL;
    ASSERT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 0);
    EXPECT_EQ(DescriptorAddress(0, 32), 0x200000000ULL);
}

TEST_F(SdmaDirectionTest, GetAddReducesRemoteSourceIntoLocalDestination)
{
    SetMail(true, (0x5244ULL << 48) | (0x02ULL << 40));
    ASSERT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 0);
    EXPECT_EQ(context.sqTail, 2U);
    EXPECT_EQ(DescriptorAddress(0, 32), param.poolBaseGva + param.symSize + 8192);
    EXPECT_EQ(DescriptorAddress(0, 40), param.poolBaseGva + 4096);
    EXPECT_EQ(ring[16], 0x02);
    EXPECT_EQ(ring[kSqeSize + 16], 0);
    EXPECT_EQ(DescriptorAddress(1, 40), param.resBase + SMEM_SHM_SDMA_RS_QUIET);
    EXPECT_EQ(loadCell(param.resBase + SMEM_SHM_SDMA_RS_REQ_HEAD), 1U);
}

TEST_F(SdmaDirectionTest, GetAddsFp16IntoOrdinaryDeviceMemory)
{
    SetMail(true, (0x5244ULL << 48) | (0x03ULL << 40));
    auto *mail = reinterpret_cast<ock::mf::HybmSdmaReqMail *>(param.resBase + SMEM_SHM_SDMA_RS_REQ_RING);
    mail->dst = 0x200000000ULL;
    ASSERT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 0);
    EXPECT_EQ(context.sqTail, 2U);
    EXPECT_EQ(DescriptorAddress(0, 32), mail->src);
    EXPECT_EQ(DescriptorAddress(0, 40), mail->dst);
    EXPECT_EQ(ring[16], 0x03);
    EXPECT_EQ(DescriptorAddress(1, 40), param.resBase + SMEM_SHM_SDMA_RS_QUIET);
}

TEST_F(SdmaDirectionTest, GetAddRejectsRemoteDestination)
{
    for (const uint64_t opcode : {0x02ULL, 0x03ULL}) {
        SetMail(true, (0x5244ULL << 48) | (opcode << 40));
        auto *mail = reinterpret_cast<ock::mf::HybmSdmaReqMail *>(param.resBase + SMEM_SHM_SDMA_RS_REQ_RING);
        mail->dst = mail->src + 4096;
        EXPECT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 1330);
        EXPECT_EQ(context.sqTail, 0U);
        EXPECT_EQ(loadCell(param.resBase + SMEM_SHM_SDMA_RS_REQ_HEAD), 0U);
    }
}

TEST_F(SdmaDirectionTest, GetRejectsAnotherPeerDestinationInFourRankPool)
{
    param.rankCount = 4;
    for (const uint64_t op : {0ULL, (0x5244ULL << 48) | (0x02ULL << 40),
                              (0x5244ULL << 48) | (0x03ULL << 40)}) {
        SetMail(true, op);
        auto *mail = reinterpret_cast<ock::mf::HybmSdmaReqMail *>(param.resBase + SMEM_SHM_SDMA_RS_REQ_RING);
        mail->dst = param.poolBaseGva + 2 * param.symSize + 4096;
        EXPECT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 1330);
        EXPECT_EQ(context.sqTail, 0U);
        EXPECT_EQ(loadCell(param.resBase + SMEM_SHM_SDMA_RS_REQ_HEAD), 0U);
    }
}

TEST_F(SdmaDirectionTest, GetRejectsRangesOverlappingReservedOrOtherSegments)
{
    param.rankCount = 4;
    param.physSize = param.symSize / 2;
    const uint64_t end = param.poolBaseGva + param.physSize - SMEM_SHM_SDMA_RESERVED;
    const uint64_t next = param.poolBaseGva + param.symSize;
    auto *mail = reinterpret_cast<ock::mf::HybmSdmaReqMail *>(param.resBase + SMEM_SHM_SDMA_RS_REQ_RING);
    for (const uint64_t op : {0ULL, (0x5244ULL << 48) | (0x02ULL << 40),
                              (0x5244ULL << 48) | (0x03ULL << 40)}) {
        for (uint64_t dst : {end - 4, end, next - 4, param.poolBaseGva - 4, UINT64_MAX - 3}) {
            SetMail(true, op);
            mail->dst = dst;
            EXPECT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 1330);
            EXPECT_EQ(context.sqTail, 0U);
            EXPECT_EQ(loadCell(param.resBase + SMEM_SHM_SDMA_RS_REQ_HEAD), 0U);
        }
    }
}

TEST_F(SdmaDirectionTest, GetAcceptsRangeEndingExactlyAtReservedArea)
{
    SetMail(true);
    auto *mail = reinterpret_cast<ock::mf::HybmSdmaReqMail *>(param.resBase + SMEM_SHM_SDMA_RS_REQ_RING);
    mail->dst = param.poolBaseGva + param.physSize - SMEM_SHM_SDMA_RESERVED - 80 * 1024;
    ASSERT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 0);
    EXPECT_EQ(DescriptorAddress(0, 40), mail->dst);
    EXPECT_EQ(context.sqTail, 2U);
}

TEST_F(SdmaDirectionTest, GetRejectsUnsupportedReductionEncoding)
{
    SetMail(true, (0x5244ULL << 48) | (0x04ULL << 40));
    EXPECT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 1333);
    EXPECT_EQ(context.sqTail, 0U);
    EXPECT_EQ(loadCell(param.resBase + SMEM_SHM_SDMA_RS_REQ_HEAD), 0U);
}

TEST_F(SdmaDirectionTest, RejectsRequestsWhoseEndpointsDoNotMatchTheQueue)
{
    SetMail(false);
    auto *mail = reinterpret_cast<ock::mf::HybmSdmaReqMail *>(param.resBase + SMEM_SHM_SDMA_RS_REQ_RING);
    mail->src += param.symSize;
    EXPECT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 1330);
    EXPECT_EQ(context.sqTail, 0U);
}

TEST_F(SdmaDirectionTest, TransferPutUsesTwoDescriptorsAndNoArrival)
{
    SetMail(false);
    auto *mail = reinterpret_cast<ock::mf::HybmSdmaReqMail *>(param.resBase + SMEM_SHM_SDMA_RS_REQ_RING);
    mail->len |= 1ULL << 63;
    ASSERT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 0);
    EXPECT_EQ(context.sqTail, 2U);
    EXPECT_EQ(DescriptorAddress(1, 40), param.resBase + SMEM_SHM_SDMA_RS_QUIET);
}

TEST_F(SdmaDirectionTest, RejectsUndefinedLengthBitsAndReservedRange)
{
    SetMail(true);
    auto *mail = reinterpret_cast<ock::mf::HybmSdmaReqMail *>(param.resBase + SMEM_SHM_SDMA_RS_REQ_RING);
    mail->len |= 1ULL << 40;
    EXPECT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 1331);
    SetMail(true);
    mail->src = param.poolBaseGva + param.symSize + param.physSize - SMEM_SHM_SDMA_RESERVED;
    EXPECT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 1330);
    EXPECT_EQ(context.sqTail, 0U);
}

TEST_F(SdmaDirectionTest, UnmarkedRequestsRejected)
{
    SetMail(true);
    auto *mail = reinterpret_cast<ock::mf::HybmSdmaReqMail *>(param.resBase + SMEM_SHM_SDMA_RS_REQ_RING);
    mail->len &= UINT32_MAX;
    EXPECT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 1334);
    SetMail(false);
    mail->len &= UINT32_MAX;
    EXPECT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 1334);
    EXPECT_EQ(context.sqTail, 0U);
}

TEST_F(SdmaSqCapacityTest, TransferPairPadsZeroTailAndKeepsCompletionLast)
{
    context.sqTail = 6;
    context.sqHead = 5;
    ock::mf::HybmSdmaReqMail mail{0x1000, 0x2000, 4, 0};
    ASSERT_EQ(issueMailSqes(&param, &context, 0, mail, 0x3000, 0x4000, 0), 0);
    EXPECT_EQ(context.sqTail, 1U);
    uint64_t target = 0;
    std::memcpy(&target, ring.data() + 40, 8);
    EXPECT_EQ(target, 0x4000U);
}

TEST_F(SdmaDirectionTest, CompletedTransferAllowsImmediateStageReuse)
{
    const uint64_t seq = SMEM_SHM_SDMA_RS_STAGE_SLOTS;
    auto *mail = reinterpret_cast<ock::mf::HybmSdmaReqMail *>(param.resBase + SMEM_SHM_SDMA_RS_REQ_RING +
        (seq % SMEM_SHM_SDMA_RS_REQ_SLOTS) * sizeof(ock::mf::HybmSdmaReqMail));
    *mail = {param.poolBaseGva + 4096, param.poolBaseGva + param.symSize + 8192, (1ULL << 63) | 4, 0};
    ASSERT_EQ(submitSqe(&param, &context, sqe), 0);
    storeCell(param.resBase + SMEM_SHM_SDMA_RS_QUIET, 1);
    ASSERT_EQ(consumeOneMail(&param, &context, 0, 0, seq), 0);
    EXPECT_EQ(loadCell(param.resBase + SMEM_SHM_SDMA_RS_STAGE), seq + 1);
    EXPECT_EQ(configCount, 0U);
    EXPECT_TRUE(context.pendingDoorbell);
    EXPECT_EQ(clockCalls, 0U);
    EXPECT_EQ(sleepCount, 0U);
}

TEST_F(SdmaDirectionTest, UnfinishedPreviousTransferPreventsStageOverwrite)
{
    const uint64_t seq = SMEM_SHM_SDMA_RS_STAGE_SLOTS;
    auto *mail = reinterpret_cast<ock::mf::HybmSdmaReqMail *>(param.resBase + SMEM_SHM_SDMA_RS_REQ_RING +
        (seq % SMEM_SHM_SDMA_RS_REQ_SLOTS) * sizeof(ock::mf::HybmSdmaReqMail));
    *mail = {param.poolBaseGva + 4096, param.poolBaseGva + param.symSize + 8192, (1ULL << 63) | 4, 0};
    const uint64_t stage = param.resBase + SMEM_SHM_SDMA_RS_STAGE;
    ASSERT_EQ(submitSqe(&param, &context, sqe), 0);
    storeCell(stage, 99);
    EXPECT_EQ(consumeOneMail(&param, &context, 0, 0, seq), STAGE_BUSY);
    EXPECT_EQ(clockCalls, 0U);
    EXPECT_EQ(sleepCount, 0U);
    EXPECT_EQ(loadCell(stage), 99U);
    EXPECT_EQ(configCount, 1U);
    EXPECT_EQ(context.sqTail, 1U);
}

class SdmaBatchTest : public SdmaDirectionTest {
protected:
    alignas(64) std::array<uint8_t, 128 * kSqeSize> batchRing{};
    ScanContext scan{};
    uint32_t batch = 0;
    uint32_t reads = 0;
    bool publishAfterSnapshot = false;

    void SetUp() override
    {
        SdmaDirectionTest::SetUp();
        context.sqBase = reinterpret_cast<uint64_t>(batchRing.data());
        context.sqDepth = 128;
        context.result = reinterpret_cast<ock::mf::HybmSdmaOrchResult *>(workspace.data());
        scan.count = ock::mf::HybmSdmaBuildScanQueues(2, 0xFF, scan.queues);
        param.rankCount = 2;
    }

    void Publish(uint32_t queue, uint32_t count)
    {
        const uint64_t peer = SmemShmSdmaQueuePeerRing(queue) + 1;
        for (uint32_t seq = 0; seq < count; ++seq) {
            auto *mail = reinterpret_cast<ock::mf::HybmSdmaReqMail *>(
                param.resBase + SMEM_SHM_SDMA_RS_REQ_RING + queue * SMEM_SHM_SDMA_RS_REQ_RING_STRIDE +
                seq * sizeof(ock::mf::HybmSdmaReqMail));
            *mail = {param.poolBaseGva + 4096 + seq * 4, param.poolBaseGva + peer * param.symSize + 8192,
                     (1ULL << 63) | 4, 0};
        }
        storeCell(param.resBase + SMEM_SHM_SDMA_RS_REQ_TAIL + queue * SMEM_SHM_SDMA_RS_CURSOR_STRIDE, count);
    }

    void PublishWrapped(uint32_t queue, uint32_t count)
    {
        Publish(queue, count);
        scan.heads[queue] = SMEM_SHM_SDMA_RS_STAGE_SLOTS;
        const uint64_t offset = queue * SMEM_SHM_SDMA_RS_CURSOR_STRIDE;
        storeCell(param.resBase + SMEM_SHM_SDMA_RS_REQ_HEAD + offset, scan.heads[queue]);
        storeCell(param.resBase + SMEM_SHM_SDMA_RS_REQ_TAIL + offset, scan.heads[queue] + count);
    }

    void PublishNotify(uint32_t queue)
    {
        Publish(queue, 1);
        auto *mail = reinterpret_cast<ock::mf::HybmSdmaReqMail *>(param.resBase + SMEM_SHM_SDMA_RS_REQ_RING +
                                                                  queue * SMEM_SHM_SDMA_RS_REQ_RING_STRIDE);
        mail->len = 1ULL << 63;
        mail->imm = SMEM_SHM_SDMA_SIGNAL_FLAG;
        const uint64_t params = param.resBase + SMEM_SHM_SDMA_RS_SIGNAL + queue * SMEM_SHM_SDMA_RS_SIGNAL_STRIDE;
        storeCell(params, mail->dst + 128);
        storeCell(params + 8, 1);
    }

    int32_t Run(SqContext *secondary = nullptr, uint32_t remaining = 8)
    {
        return consumeBatch(&param, &context, 0, scan, batch, [this](uint32_t queue) {
            ++reads;
            const uint64_t tail =
                loadCell(param.resBase + SMEM_SHM_SDMA_RS_REQ_TAIL + queue * SMEM_SHM_SDMA_RS_CURSOR_STRIDE);
            if (publishAfterSnapshot && queue == 7) {
                Publish(0, 2);
                publishAfterSnapshot = false;
            }
            return tail;
        }, secondary, remaining);
    }
};

TEST_F(SdmaBatchTest, BusyStagePreservesFifoAndLetsOtherQueuesSubmit)
{
    const uint64_t seq = SMEM_SHM_SDMA_RS_STAGE_SLOTS;
    PublishWrapped(0, 2);
    storeCell(param.resBase + SMEM_SHM_SDMA_RS_QUIET + 8, 2);
    PublishNotify(1);
    ASSERT_EQ(Run(), 0);
    EXPECT_EQ(batch, 1U);
    EXPECT_EQ(publishedTail, 2U);
    EXPECT_EQ(scan.heads[1], 1U);
    EXPECT_EQ(scan.heads[0], seq);
    EXPECT_EQ(loadCell(param.resBase + SMEM_SHM_SDMA_RS_REQ_HEAD), seq);
    EXPECT_EQ(context.result->consumed, 1U);

    storeCell(param.resBase + SMEM_SHM_SDMA_RS_QUIET, 1);
    ASSERT_EQ(Run(), 0);
    EXPECT_EQ(batch, 2U);
    EXPECT_EQ(scan.heads[0], seq + 2);
    EXPECT_EQ(loadCell(param.resBase + SMEM_SHM_SDMA_RS_REQ_HEAD), seq + 2);
    EXPECT_EQ(context.result->consumed, 3U);
    EXPECT_EQ(scan.stageSlotWait[0].polls, 0U);
    EXPECT_EQ(scan.stageSlotWait[0].startNs, 0U);
}

TEST_F(SdmaBatchTest, BlockedQueuesResumeIndependentlyWithoutSpinning)
{
    PublishWrapped(0, 1);
    PublishWrapped(1, 1);
    ASSERT_EQ(Run(), 0);
    EXPECT_EQ(batch, 0U);
    EXPECT_EQ(reads, scan.count);
    EXPECT_EQ(queryCount, 0U);
    EXPECT_EQ(configCount, 0U);
    EXPECT_EQ(clockCalls, 2U);
    storeCell(param.resBase + SMEM_SHM_SDMA_RS_QUIET + SMEM_SHM_SDMA_RS_QUIET_STRIDE, 1);
    ASSERT_EQ(Run(), 0);
    EXPECT_EQ(batch, 1U);
    EXPECT_EQ(scan.heads[0], SMEM_SHM_SDMA_RS_STAGE_SLOTS);
    EXPECT_EQ(scan.heads[1], SMEM_SHM_SDMA_RS_STAGE_SLOTS + 1);
    EXPECT_EQ(scan.stageSlotWait[0].polls, 2U);
    EXPECT_EQ(scan.stageSlotWait[1].polls, 0U);
}

TEST_F(SdmaBatchTest, StageTimeoutSurvivesProgressOnAnotherQueue)
{
    PublishWrapped(0, 1);
    clockStepNs = 1000000000ULL;
    for (uint32_t i = 0; i < 64; ++i) {
        Publish(1, i + 1);
        nextHead = context.sqTail;
        ASSERT_EQ(Run(), 0);
        ASSERT_EQ(batch, 1U);
        ASSERT_EQ(flushBatchDoorbell(&param, &context), 0);
    }
    EXPECT_EQ(Run(), 1366);
    EXPECT_EQ(scan.heads[0], SMEM_SHM_SDMA_RS_STAGE_SLOTS);
    EXPECT_EQ(context.result->consumed, 64U);
    EXPECT_EQ(clockCalls, 2U);
}

TEST_F(SdmaBatchTest, FullSqYieldsAndResumesAtBlockedQueue)
{
    Publish(0, 1);
    Publish(1, 1);
    Publish(2, 1);
    context.sqTail = 125;
    nextHead = 0;
    ASSERT_EQ(Run(), 0);
    EXPECT_EQ(batch, 1U);
    EXPECT_EQ(publishedTail, 127U);
    EXPECT_EQ(scan.next, 1U);
    EXPECT_EQ(scan.heads[1], 0U);
    EXPECT_EQ(queryCount, 1U);
    nextHead = 127;
    ASSERT_EQ(Run(), 0);
    EXPECT_EQ(batch, 2U);
    EXPECT_EQ(scan.heads[1], 1U);
    EXPECT_EQ(scan.heads[2], 1U);
    EXPECT_EQ(context.result->consumed, 3U);
    EXPECT_EQ(scan.sqSpaceWait.polls, 0U);
    EXPECT_EQ(scan.sqSpaceWait.startNs, 0U);
}

TEST_F(SdmaBatchTest, SharedSqTimeoutSurvivesSchedulerPasses)
{
    Publish(0, 1);
    context.sqTail = 127;
    nextHead = 0;
    clockStepNs = 500000000ULL;
    for (uint32_t i = 0; i < 128; ++i) {
        ASSERT_EQ(Run(), 0);
        ASSERT_EQ(batch, 0U);
    }
    EXPECT_EQ(Run(), 1360);
    EXPECT_EQ(queryCount, 129U);
    EXPECT_EQ(clockCalls, 3U);
    EXPECT_EQ(context.sqTail, 127U);
    EXPECT_EQ(scan.heads[0], 0U);
}

TEST_F(SdmaBatchTest, QueryAndClockFailuresDoNotRetry)
{
    Publish(0, 1);
    context.sqTail = 127;
    nextHead = 0;
    queryResult = 1;
    EXPECT_EQ(Run(), 1360);
    EXPECT_EQ(clockCalls, 0U);
    queryResult = 0;
    clockFailure = true;
    EXPECT_EQ(Run(), 1360);
    EXPECT_EQ(clockCalls, 1U);
    EXPECT_EQ(scan.heads[0], 0U);
}

TEST_F(SdmaBatchTest, FullSqReturnsToEpochStopCheck)
{
    alignas(64) uint64_t stop = 0;
    param.stopAddr = reinterpret_cast<uint64_t>(&stop);
    stopOnRefresh = param.stopAddr;
    param.producerMask = 1;
    param.epochBudgetS = ock::mf::HYBM_SDMA_ORCH_EPOCH_BUDGET_RESIDENT;
    context.sqTail = 127;
    nextHead = 0;
    clockStepNs = 1000000000ULL;
    Publish(0, 1);
    EXPECT_EQ(HybmSdmaOrchEpoch(&param), 0U);
    EXPECT_EQ(context.result->exitReason, ock::mf::HYBM_SDMA_ORCH_EXIT_STOP);
    EXPECT_EQ(context.result->consumed, 0U);
    EXPECT_EQ(loadCell(param.resBase + SMEM_SHM_SDMA_RS_REQ_HEAD), 0U);
}

TEST_F(SdmaBatchTest, WindowLimitPreservesFollowingRequests)
{
    Publish(0, 6);
    ASSERT_EQ(Run(nullptr, 0), 0);
    EXPECT_EQ(batch, 0U);
    ASSERT_EQ(Run(nullptr, 3), 0);
    EXPECT_EQ(batch, 3U);
    EXPECT_EQ(scan.heads[0], 3U);
    EXPECT_EQ(context.result->consumed, 3U);
    ASSERT_EQ(Run(), 0);
    EXPECT_EQ(batch, 3U);
    EXPECT_EQ(scan.heads[0], 6U);
    EXPECT_EQ(context.result->consumed, 6U);
}

TEST_F(SdmaBatchTest, LimitSharedByBothSubmissionQueues)
{
    alignas(64) std::array<uint8_t, 128 * kSqeSize> otherRing{};
    auto secondary = context;
    secondary.sqBase = reinterpret_cast<uint64_t>(otherRing.data());
    secondary.sqId = 7;
    Publish(0, 2);
    Publish(1, 2);
    ASSERT_EQ(Run(&secondary, 2), 0);
    EXPECT_EQ(batch, 2U);
    EXPECT_EQ(context.result->consumed, 2U);
    EXPECT_EQ(context.sqTail, 2U);
    EXPECT_EQ(secondary.sqTail, 2U);
    ASSERT_EQ(Run(&secondary, 20), 0);
    EXPECT_EQ(batch, 2U);
    EXPECT_EQ(context.result->consumed, 4U);
}

TEST(SdmaWindowKernelTest, RejectInvalidRequestLimitWithoutTouchingWorkspace)
{
    EXPECT_EQ(HybmSdmaOrchWindow(nullptr), 1U);
    ock::mf::HybmSdmaOrchWindowParam arg{};
    arg.requests = ock::mf::HYBM_SDMA_ORCH_MAX_REQUESTS + 1;
    EXPECT_EQ(HybmSdmaOrchWindow(&arg), 1U);
}

TEST_F(SdmaBatchTest, SecondaryQueueKeepsEachProducerOnOneStream)
{
    alignas(64) std::array<uint8_t, 128 * kSqeSize> otherRing{};
    auto secondary = context;
    secondary.sqBase = reinterpret_cast<uint64_t>(otherRing.data());
    secondary.sqId = 7;
    Publish(0, 1);
    Publish(1, 2);
    Publish(3, 1);
    ASSERT_EQ(Run(&secondary), 0);
    EXPECT_EQ(batch, 4U);
    EXPECT_EQ(context.sqTail, 2U);
    EXPECT_EQ(secondary.sqTail, 6U);
    EXPECT_EQ(scan.heads[1], 2U);
    EXPECT_EQ(scan.heads[3], 1U);
    EXPECT_EQ(context.result->consumed, 4U);
    EXPECT_TRUE(context.pendingDoorbell);
    EXPECT_TRUE(secondary.pendingDoorbell);
}

TEST_F(SdmaBatchTest, SecondaryQueueFlushesItsNotificationImmediately)
{
    alignas(64) std::array<uint8_t, 128 * kSqeSize> otherRing{};
    auto secondary = context;
    secondary.sqBase = reinterpret_cast<uint64_t>(otherRing.data());
    secondary.sqId = 7;
    Publish(0, 1);
    PublishNotify(1);
    ASSERT_EQ(Run(&secondary), 0);
    EXPECT_TRUE(context.pendingDoorbell);
    EXPECT_FALSE(secondary.pendingDoorbell);
    EXPECT_EQ(configCount, 1U);
    EXPECT_EQ(publishedTail, secondary.sqTail);
}

TEST_F(SdmaBatchTest, SecondaryQueueRejectsReusedPrimaryBinding)
{
    param.secondarySqId = param.sqId;
    param.secondaryStreamId = 15;
    SqContext secondary{};
    EXPECT_NE(initSecondaryQueue(&param, secondary), 0);
    EXPECT_EQ(queryCount, 0U);
}

TEST_F(SdmaBatchTest, SecondaryQueueFailureDoesNotAcknowledgeMailbox)
{
    alignas(64) std::array<uint8_t, 128 * kSqeSize> otherRing{};
    auto secondary = context;
    secondary.sqBase = reinterpret_cast<uint64_t>(otherRing.data());
    secondary.sqId = 7;
    secondary.sqDepth = 2;
    Publish(1, 1);
    EXPECT_NE(Run(&secondary), 0);
    EXPECT_EQ(scan.heads[1], 0U);
    EXPECT_EQ(context.sqTail, 0U);
}

TEST_F(SdmaBatchTest, EmptyPassDoesNotSubmitRequests)
{
    ASSERT_EQ(Run(), 0);
    EXPECT_EQ(batch, 0U);
    EXPECT_EQ(reads, 8U);
    EXPECT_EQ(context.sqTail, 0U);
    EXPECT_EQ(configCount, 0U);
}

TEST_F(SdmaBatchTest, NotifyIsSubmittedBeforeScanningNextQueue)
{
    PublishNotify(0);
    ASSERT_EQ(consumeBatch(&param, &context, 0, scan, batch,
                           [this](uint32_t queue) {
                               if (queue == 1) {
                                   EXPECT_EQ(configCount, 1U);
                                   EXPECT_EQ(publishedTail, 2U);
                               }
                               return loadCell(param.resBase + SMEM_SHM_SDMA_RS_REQ_TAIL +
                                               queue * SMEM_SHM_SDMA_RS_CURSOR_STRIDE);
                           }),
              0);
    EXPECT_EQ(batch, 1U);
    EXPECT_FALSE(context.pendingDoorbell);
    ASSERT_EQ(flushBatchDoorbell(&param, &context), 0);
    EXPECT_EQ(configCount, 1U);
}

TEST_F(SdmaBatchTest, PayloadAfterNotifyIsSubmittedAtBatchEnd)
{
    PublishNotify(0);
    Publish(1, 1);
    ASSERT_EQ(Run(), 0);
    EXPECT_EQ(batch, 2U);
    EXPECT_EQ(configCount, 1U);
    EXPECT_EQ(publishedTail, 2U);
    EXPECT_EQ(context.sqTail, 4U);
    EXPECT_TRUE(context.pendingDoorbell);
    ASSERT_EQ(flushBatchDoorbell(&param, &context), 0);
    EXPECT_EQ(configCount, 2U);
    EXPECT_EQ(publishedTail, 4U);
}

TEST_F(SdmaBatchTest, NotifyDoorbellFailureStopsTheBatch)
{
    PublishNotify(0);
    Publish(1, 1);
    configResult = 1;
    EXPECT_EQ(Run(), 1390);
    EXPECT_EQ(configCount, 1U);
    EXPECT_EQ(batch, 1U);
    EXPECT_EQ(scan.heads[0], 1U);
    EXPECT_EQ(scan.heads[1], 0U);
    EXPECT_TRUE(context.pendingDoorbell);
}

TEST_F(SdmaBatchTest, SingleLowQueueNeedsOnePass)
{
    Publish(0, 1);
    ASSERT_EQ(Run(), 0);
    EXPECT_EQ(batch, 1U);
    EXPECT_EQ(reads, 8U);
    EXPECT_EQ(scan.heads[0], 1U);
    EXPECT_EQ(context.result->consumed, 1U);
}

TEST_F(SdmaBatchTest, SingleHighQueueNeedsOnePass)
{
    Publish(7, 1);
    ASSERT_EQ(Run(), 0);
    EXPECT_EQ(batch, 1U);
    EXPECT_EQ(reads, 8U);
    EXPECT_EQ(scan.heads[7], 1U);
}

TEST_F(SdmaBatchTest, SingleLastPeerQueueNeedsOnePass)
{
    scan.count = ock::mf::HybmSdmaBuildScanQueues(4, 0xFF, scan.queues);
    param.rankCount = 4;
    Publish(39, 1);
    ASSERT_EQ(Run(), 0);
    EXPECT_EQ(batch, 1U);
    EXPECT_EQ(reads, 24U);
    EXPECT_EQ(scan.heads[39], 1U);
}

TEST_F(SdmaBatchTest, ObservedBacklogFillsBatchAndPreservesFifo)
{
    Publish(0, 8);
    ASSERT_EQ(Run(), 0);
    EXPECT_EQ(batch, 8U);
    EXPECT_EQ(reads, 57U);
    EXPECT_EQ(scan.next, 1U);
    EXPECT_EQ(scan.heads[0], 8U);
    for (uint32_t seq = 0; seq < 8; ++seq) {
        uint64_t source = 0;
        std::memcpy(&source, batchRing.data() + seq * 2 * kSqeSize + 32, 8);
        EXPECT_EQ(source, param.poolBaseGva + 4096 + seq * 4);
    }
}

TEST_F(SdmaBatchTest, PartialBatchStopsAfterObservedRequestsDrain)
{
    Publish(0, 3);
    Publish(7, 2);
    ASSERT_EQ(Run(), 0);
    EXPECT_EQ(batch, 5U);
    EXPECT_EQ(reads, 24U);
    EXPECT_EQ(scan.heads[0], 3U);
    EXPECT_EQ(scan.heads[7], 2U);
}

TEST_F(SdmaBatchTest, RequestsPublishedAfterSnapshotRemainForNextBatch)
{
    Publish(0, 1);
    publishAfterSnapshot = true;
    ASSERT_EQ(Run(), 0);
    EXPECT_EQ(batch, 1U);
    EXPECT_EQ(reads, 8U);
    EXPECT_EQ(scan.heads[0], 1U);
    ASSERT_EQ(Run(), 0);
    EXPECT_EQ(batch, 1U);
    EXPECT_EQ(reads, 16U);
    EXPECT_EQ(scan.heads[0], 2U);
}

TEST_F(SdmaBatchTest, BackloggedLowQueuesDoNotBlockLastPeer)
{
    scan.count = ock::mf::HybmSdmaBuildScanQueues(4, 0xFF, scan.queues);
    param.rankCount = 4;
    for (uint32_t queue = 0; queue < 8; ++queue) {
        Publish(queue, 2);
    }
    ASSERT_EQ(Run(), 0);
    EXPECT_EQ(batch, 8U);
    EXPECT_EQ(scan.next, 8U);
    Publish(39, 1);
    ASSERT_EQ(Run(), 0);
    EXPECT_EQ(batch, 8U);
    EXPECT_EQ(scan.heads[39], 1U);
    EXPECT_EQ(scan.next, 7U);
}

TEST_F(SdmaBatchTest, FullBatchesContinueAcrossAllPeers)
{
    scan.count = ock::mf::HybmSdmaBuildScanQueues(4, 0xFF, scan.queues);
    param.rankCount = 4;
    for (uint32_t ordinal = 0; ordinal < scan.count; ++ordinal) {
        Publish(scan.queues[ordinal], 1);
    }
    for (uint32_t iteration = 0; iteration < 3; ++iteration) {
        ASSERT_EQ(Run(), 0);
        EXPECT_EQ(batch, 8U);
    }
    EXPECT_EQ(reads, 24U);
    EXPECT_EQ(scan.next, 0U);
    for (uint32_t ordinal = 0; ordinal < scan.count; ++ordinal) {
        EXPECT_EQ(scan.heads[scan.queues[ordinal]], 1U);
    }
}

TEST_F(SdmaBatchTest, FailedRequestRetainsHeadAndAlreadyPreparedRequests)
{
    Publish(0, 1);
    Publish(1, 1);
    auto *invalid = reinterpret_cast<ock::mf::HybmSdmaReqMail *>(
        param.resBase + SMEM_SHM_SDMA_RS_REQ_RING + SMEM_SHM_SDMA_RS_REQ_RING_STRIDE);
    invalid->len &= UINT32_MAX;
    EXPECT_EQ(Run(), 1334);
    EXPECT_EQ(batch, 1U);
    EXPECT_EQ(scan.heads[0], 1U);
    EXPECT_EQ(scan.heads[1], 0U);
    EXPECT_EQ(context.sqTail, 2U);
    EXPECT_EQ(flushBatchDoorbell(&param, &context), 0);
    EXPECT_EQ(publishedTail, 2U);
}

TEST_F(SdmaBatchTest, VectorOnlyQueuesAreConsumedAndDisabledQueuesRetainHead)
{
    scan.count = ock::mf::HybmSdmaBuildScanQueues(2, 0x7F00, scan.queues);
    Publish(0, 1);
    Publish(14, 1);
    ASSERT_EQ(Run(), 0);
    EXPECT_EQ(batch, 1U);
    EXPECT_EQ(reads, 7U);
    EXPECT_EQ(scan.heads[0], 0U);
    EXPECT_EQ(scan.heads[14], 1U);
}

TEST_F(SdmaBatchTest, MixedFullBatchesServeAllFortyFiveQueues)
{
    param.rankCount = 4;
    scan.count = ock::mf::HybmSdmaBuildScanQueues(4, 0x7FFF, scan.queues);
    ASSERT_EQ(scan.count, 45U);
    for (uint32_t i = 0; i < scan.count; ++i) {
        Publish(scan.queues[i], 1);
    }
    for (uint32_t i = 0; i < 6; ++i) {
        ASSERT_EQ(Run(), 0);
        EXPECT_EQ(batch, i < 5 ? 8U : 5U);
    }
    for (uint32_t i = 0; i < scan.count; ++i) {
        EXPECT_EQ(scan.heads[scan.queues[i]], 1U);
    }
    EXPECT_EQ(scan.heads[15], 0U);
    EXPECT_EQ(scan.heads[31], 0U);
    EXPECT_EQ(scan.heads[47], 0U);
}

TEST_F(SdmaBatchTest, SparseHighVectorQueueContinuesAfterSaturatedAiQueues)
{
    scan.count = ock::mf::HybmSdmaBuildScanQueues(2, 0x7FFF, scan.queues);
    for (uint32_t q = 0; q < 8; ++q) {
        Publish(q, 2);
    }
    ASSERT_EQ(Run(), 0);
    Publish(14, 1);
    ASSERT_EQ(Run(), 0);
    EXPECT_EQ(batch, 8U);
    EXPECT_EQ(scan.heads[14], 1U);
}

class SdmaDeployVerifyTest : public testing::Test {
protected:
    std::array<unsigned char, 8192> bytes{};
    alignas(64) ock::mf::HybmSdmaDeployResult result{};
    ock::mf::HybmSdmaDeployCheck param{};
    std::string path;
    void SetUp() override
    {
        char name[] = "/tmp/mf_deploy_verify_XXXXXX";
        int fd = mkstemp(name);
        ASSERT_GE(fd, 0);
        path = name;
        for (size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = i % 251;
        }
        ASSERT_EQ(write(fd, bytes.data(), bytes.size()), static_cast<ssize_t>(bytes.size()));
        close(fd);
        param.expectedAddr = reinterpret_cast<uint64_t>(bytes.data());
        param.expectedSize = bytes.size();
        param.resultAddr = reinterpret_cast<uint64_t>(&result);
        param.nonce = 2468;
        memcpy(param.path, path.c_str(), path.size() + 1);
    }
    void TearDown() override
    {
        unlink(path.c_str());
    }
};

TEST_F(SdmaDeployVerifyTest, ExactBytesAndRequestNonceAreReturned)
{
    ASSERT_EQ(HybmSdmaVerifyDeploy(&param), 0U);
    EXPECT_EQ(result.status, 0U);
    EXPECT_EQ(result.nonce, 2468U);
    EXPECT_EQ(result.compared, bytes.size());
}

TEST_F(SdmaDeployVerifyTest, SameSizeCorruptedFileIsRejected)
{
    FILE *file = fopen(path.c_str(), "r+b");
    ASSERT_NE(file, nullptr);
    fputc(255, file);
    fclose(file);
    ASSERT_EQ(HybmSdmaVerifyDeploy(&param), 0U);
    EXPECT_EQ(result.status, 5U);
}

TEST_F(SdmaDeployVerifyTest, DifferentRequestNonceIsReturnedWithMatchingBytes)
{
    param.nonce = 1357;
    ASSERT_EQ(HybmSdmaVerifyDeploy(&param), 0U);
    EXPECT_EQ(result.status, 0U);
    EXPECT_EQ(result.nonce, 1357U);
    EXPECT_EQ(result.compared, bytes.size());
}

TEST_F(SdmaDeployVerifyTest, ExtraBytesAreRejected)
{
    FILE *file = fopen(path.c_str(), "ab");
    ASSERT_NE(file, nullptr);
    fputc(0, file);
    fclose(file);
    ASSERT_EQ(HybmSdmaVerifyDeploy(&param), 0U);
    EXPECT_EQ(result.status, 4U);
}

TEST_F(SdmaDeployVerifyTest, TruncatedFileIsRejected)
{
    ASSERT_EQ(truncate(path.c_str(), bytes.size() - 1), 0);
    ASSERT_EQ(HybmSdmaVerifyDeploy(&param), 0U);
    EXPECT_EQ(result.status, 4U);
}

TEST_F(SdmaDeployVerifyTest, MissingTargetIsRejected)
{
    unlink(path.c_str());
    ASSERT_EQ(HybmSdmaVerifyDeploy(&param), 0U);
    EXPECT_EQ(result.status, 3U);
}

TEST_F(SdmaDeployVerifyTest, CleanupRequiresTargetToBeAbsent)
{
    param.expectedSize = 0;
    ASSERT_EQ(HybmSdmaVerifyDeploy(&param), 0U);
    EXPECT_EQ(result.status, 6U);
    unlink(path.c_str());
    ASSERT_EQ(HybmSdmaVerifyDeploy(&param), 0U);
    EXPECT_EQ(result.status, 0U);
    EXPECT_EQ(result.nonce, param.nonce);
}

TEST_F(SdmaDirectionTest, PutSignalOrdersDataNotificationAndCompletion)
{
    SetMail(false, SMEM_SHM_SDMA_SIGNAL_FLAG);
    auto *signal = reinterpret_cast<uint64_t *>(param.resBase + SMEM_SHM_SDMA_RS_SIGNAL);
    signal[0] = param.poolBaseGva + param.symSize + 16384;
    signal[1] = 1234567;
    ASSERT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 0);
    EXPECT_EQ(context.sqTail, 3U);
    EXPECT_EQ(DescriptorAddress(0, 40), param.poolBaseGva + param.symSize + 8192);
    EXPECT_EQ(DescriptorAddress(1, 40), signal[0]);
    EXPECT_EQ(DescriptorAddress(2, 40), param.resBase + SMEM_SHM_SDMA_RS_QUIET);
    const uint64_t source = DescriptorAddress(1, 32);
    EXPECT_EQ(*reinterpret_cast<uint64_t *>(source), 1234567U);
    signal[1] = 9;
    EXPECT_EQ(*reinterpret_cast<uint64_t *>(source), 1234567U);
}

TEST_F(SdmaDirectionTest, StandaloneSignalHasNoDataDescriptor)
{
    SetMail(false, SMEM_SHM_SDMA_SIGNAL_FLAG);
    auto *mail = reinterpret_cast<ock::mf::HybmSdmaReqMail *>(param.resBase);
    mail->src = 0;
    mail->len = 1ULL << 63;
    auto *signal = reinterpret_cast<uint64_t *>(param.resBase + SMEM_SHM_SDMA_RS_SIGNAL);
    signal[0] = mail->dst;
    signal[1] = 88;
    ASSERT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 0);
    EXPECT_EQ(context.sqTail, 2U);
    EXPECT_EQ(DescriptorAddress(0, 40), mail->dst);
    EXPECT_EQ(DescriptorAddress(1, 40), param.resBase + SMEM_SHM_SDMA_RS_QUIET);
}

TEST_F(SdmaDirectionTest, RejectsUnalignedOrWrongPeerSignal)
{
    SetMail(false, SMEM_SHM_SDMA_SIGNAL_FLAG);
    auto *signal = reinterpret_cast<uint64_t *>(param.resBase + SMEM_SHM_SDMA_RS_SIGNAL);
    for (uint64_t addr :
         {param.poolBaseGva + param.symSize + 3, param.poolBaseGva + 64, param.poolBaseGva + 2 * param.symSize - 4}) {
        signal[0] = addr;
        EXPECT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 1330);
        EXPECT_EQ(context.sqTail, 0U);
    }
}

TEST_F(SdmaDirectionTest, GetSignalIsRejected)
{
    for (const uint64_t op : {0ULL, (0x5244ULL << 48) | (0x02ULL << 40),
                              (0x5244ULL << 48) | (0x03ULL << 40)}) {
        SetMail(true, SMEM_SHM_SDMA_SIGNAL_FLAG | op);
        auto *signal = reinterpret_cast<uint64_t *>(param.resBase + SMEM_SHM_SDMA_RS_SIGNAL);
        signal[0] = param.poolBaseGva + param.symSize + 64;
        EXPECT_EQ(consumeOneMail(&param, &context, 0, 0, 0), 1330);
        EXPECT_EQ(context.sqTail, 0U);
    }
}

TEST_F(SdmaSqCapacityTest, SignalGroupPreservesNonzeroDoorbellOnWrap)
{
    context.sqTail = 5;
    context.sqHead = 4;
    ock::mf::HybmSdmaReqMail mail{0x1000, 0x2000, 4, 0};
    ASSERT_EQ(issueMailSqes(&param, &context, 0, mail, 0x3000, 0x4000, 0, 0x5000), 0);
    EXPECT_EQ(context.sqTail, 1U);
    ASSERT_EQ(flushBatchDoorbell(&param, &context), 0);
    EXPECT_EQ(publishedTail, 1U);
}

#else
#include <gtest/gtest.h>
TEST(SdmaSqCapacityTest, RequiresAarch64CacheInstructions)
{
    GTEST_SKIP() << "AICPU cache instructions require AArch64";
}

#endif
