#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <sys/syscall.h>
#include "acl/acl.h"
#include "smem.h"
#include "smem_shm.h"
#include "aclrtlaunch_threadedSdma.h"

static void Check(const char *operation, int result)
{
    if (result != 0) {
        throw std::runtime_error(std::string(operation) + " ret=" + std::to_string(result));
    }
}

struct Rendezvous {
    std::mutex mutex;
    std::condition_variable changed;
    int arrived = 0;
    bool aborted = false;
    void Wait()
    {
        std::unique_lock<std::mutex> lock(mutex);
        ++arrived;
        changed.notify_all();
        changed.wait(lock, [&] { return arrived == 2 || aborted; });
        if (aborted) { throw std::runtime_error("peer thread failed"); }
    }
    void Abort()
    {
        std::lock_guard<std::mutex> lock(mutex);
        aborted = true;
        changed.notify_all();
    }
};

struct RankInfo {
    uint64_t poolBase = 0;
    uint64_t symmetricSize = 0;
    uint64_t physicalSize = 32UL << 20;
    uint32_t rank = 0;
    uint32_t deviceId = 0;
};

struct RankState {
    RankInfo info;
    smem_shm_t pool = nullptr;
    aclrtStream stream = nullptr;
    void *status = nullptr;
    std::string error;
    bool drained = true;
};

static void InitializeRank(RankState &state, const std::string &storeUrl)
{
    Check("set device", aclrtSetDevice(state.info.deviceId));
    Check("smem init", smem_init(0));
    Check("log level", smem_set_log_level(1));
    smem_shm_config_t config{};
    Check("shm config", smem_shm_config_init(&config));
    config.startConfigStoreServer = state.info.rank == 0;
    config.sdmaProducerMask = 1;
    config.shmInitTimeout = 30;
    config.shmCreateTimeout = 30;
    config.controlOperationTimeout = 30;
    Check("shm init", smem_shm_init(storeUrl.c_str(), 2, state.info.rank, state.info.deviceId, &config));
    void *base = nullptr;
    state.pool = smem_shm_create(0, 2, state.info.rank, state.info.physicalSize, SMEMS_DATA_OP_SDMA, 0, &base);
    Check("shm create", state.pool && base ? 0 : -1);
    state.info.poolBase = reinterpret_cast<uint64_t>(base);
    state.info.symmetricSize = smem_shm_get_symmetric_size(state.pool);
    Check("rank identity", smem_shm_get_global_rank(state.pool) == state.info.rank ? 0 : -1);
    Check("world size", smem_shm_get_global_rank_size(state.pool) == 2 ? 0 : -1);
    Check("workspace", smem_shm_sdma_get_workspace(state.pool) ? 0 : -1);
    int32_t current = -1;
    Check("current device", aclrtGetDevice(&current));
    Check("device binding", current == static_cast<int32_t>(state.info.deviceId) ? 0 : -1);
}

static void Prepare(RankState &state)
{
    Check("set device", aclrtSetDevice(state.info.deviceId));
    Check("create stream", aclrtCreateStream(&state.stream));
    Check("status malloc", aclrtMalloc(&state.status, 32, ACL_MEM_MALLOC_NORMAL_ONLY));
    auto *own = reinterpret_cast<uint8_t *>(state.info.poolBase) + state.info.rank * state.info.symmetricSize;
    Check("clear payload", aclrtMemset(own, 32768, 0, 32768));
    std::array<uint32_t, 64> source{};
    for (uint32_t i = 0; i < source.size(); ++i) { source[i] = (state.info.rank + 1) * 10000 + i; }
    Check("fill source", aclrtMemcpy(own, sizeof(source), source.data(), sizeof(source),
                                    ACL_MEMCPY_HOST_TO_DEVICE));
}

static void Verify(RankState &state, uint32_t rounds)
{
    std::array<uint32_t, 2> status{};
    Check("read status", aclrtMemcpy(status.data(), sizeof(status), state.status, sizeof(status),
                                    ACL_MEMCPY_DEVICE_TO_HOST));
    Check("kernel result", status[0] == 0x5d0a1234U && status[1] == state.info.rank ? 0 : -1);
    auto *own = reinterpret_cast<uint8_t *>(state.info.poolBase) + state.info.rank * state.info.symmetricSize;
    for (size_t offset : {8192UL, 16384UL}) {
        std::array<uint32_t, 64> data{};
        Check("read payload", aclrtMemcpy(data.data(), sizeof(data), own + offset, sizeof(data),
                                         ACL_MEMCPY_DEVICE_TO_HOST));
        for (uint32_t i = 0; i < data.size(); ++i) {
            Check("payload value", data[i] == (2 - state.info.rank) * 10000 + i ? 0 : -1);
        }
    }
    uint64_t signal = 0;
    Check("read signal", aclrtMemcpy(&signal, sizeof(signal), own + 24576, sizeof(signal), ACL_MEMCPY_DEVICE_TO_HOST));
    Check("signal value", signal == rounds ? 0 : -1);
    printf("PASS pid=%d tid=%ld rank=%u device=%u rounds=%u put_get_signal_quiet=PASS\n", getpid(),
           syscall(SYS_gettid), state.info.rank, state.info.deviceId, rounds);
    fflush(stdout);
}

static void RunRank(RankState &state, Rendezvous &ready, Rendezvous &finished,
                    uint32_t rounds, const std::string &storeUrl)
{
    try {
        InitializeRank(state, storeUrl);
        Prepare(state);
        ready.Wait();
        state.drained = false;
        Check("launch", ACLRT_LAUNCH_KERNEL(threadedSdma)(1, state.stream,
            reinterpret_cast<void *>(state.info.poolBase), state.status, state.info.symmetricSize,
            state.info.physicalSize, state.info.rank, rounds));
        Check("synchronize", aclrtSynchronizeStream(state.stream));
        state.drained = true;
        finished.Wait();
        Verify(state, rounds);
    } catch (const std::exception &error) {
        state.error = error.what();
        fprintf(stderr, "ERROR rank=%u %s\n", state.info.rank, error.what());
        ready.Abort();
        finished.Abort();
        if (state.stream) { state.drained = aclrtSynchronizeStream(state.stream) == ACL_SUCCESS; }
    }
    if (!state.drained) { return; }
    if (state.stream) { (void)aclrtDestroyStream(state.stream); }
    if (state.status) { (void)aclrtFree(state.status); }
    if (state.pool) { (void)smem_shm_destroy(state.pool, 0); }
    smem_shm_uninit(0);
    smem_uninit();
}

struct CallerContext {
    aclrtContext context = nullptr;
    aclError status = ACL_SUCCESS;
    CallerContext() { status = aclrtGetCurrentContext(&context); }
    void Verify() const
    {
        aclrtContext current = nullptr;
        const auto result = aclrtGetCurrentContext(&current);
        Check("caller context restored", current == context && result == status ? 0 : -1);
    }
};

static void CreatePersistentPools(std::array<RankState, 2> &ranks, const std::string &storeUrl)
{
    auto initialize = [&](uint32_t rank) {
        try {
            InitializeRank(ranks[rank], storeUrl);
        } catch (const std::exception &error) {
            ranks[rank].error = error.what();
        }
    };
    std::thread rank1(initialize, 1);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    std::thread rank0(initialize, 0);
    rank1.join();
    rank0.join();
    Check("persistent pool initialization", ranks[0].error.empty() && ranks[1].error.empty() ? 0 : -1);
}

static void QueryPersistentPool(const RankState &state)
{
    const CallerContext caller;
    Check("persistent symmetric size", smem_shm_get_symmetric_size(state.pool) == state.info.symmetricSize ? 0 : -1);
    Check("persistent rank", smem_shm_get_global_rank(state.pool) == state.info.rank ? 0 : -1);
    Check("persistent rank size", smem_shm_get_global_rank_size(state.pool) == 2 ? 0 : -1);
    Check("persistent workspace", smem_shm_sdma_get_workspace(state.pool) ? 0 : -1);
    caller.Verify();
}

static void TestHandleLifetime(uint16_t baseDevice, const std::string &storeUrl)
{
    std::array<RankState, 2> ranks{};
    for (uint32_t rank = 0; rank < 2; ++rank) {
        ranks[rank].info.rank = rank;
        ranks[rank].info.deviceId = baseDevice + rank;
    }
    const CallerContext initial;
    CreatePersistentPools(ranks, storeUrl);
    initial.Verify();
    QueryPersistentPool(ranks[0]);
    printf("PASS handle_query_without_rank_init pid=%d caller_context=%p\n", getpid(), initial.context);
    for (uint32_t rank = 0; rank < 2; ++rank) {
        Check("select opposite device", aclrtSetDevice(baseDevice + 1 - rank));
        QueryPersistentPool(ranks[rank]);
        const CallerContext caller;
        Check("destroy persistent pool", smem_shm_destroy(ranks[rank].pool, 0));
        ranks[rank].pool = nullptr;
        caller.Verify();
        printf("PASS handle_cross_thread_destroy rank=%u caller_device=%u pid=%d\n",
               rank, baseDevice + 1 - rank, getpid());
    }
}

int main(int argc, char **argv)
{
    const uint16_t baseDevice = argc > 1 ? static_cast<uint16_t>(std::stoul(argv[1])) : 2;
    const uint32_t rounds = argc > 2 ? static_cast<uint32_t>(std::stoul(argv[2])) : 16;
    const uint32_t cycles = argc > 3 ? static_cast<uint32_t>(std::stoul(argv[3])) : 3;
    const char *endpoint = std::getenv("STORE_URL");
    const std::string storeUrl = endpoint ? endpoint :
        "tcp://127.0.0.1:" + std::to_string(20000 + getpid() % 20000);
    int result = 0;
    bool releaseSafe = true;
    try {
        Check("aclInit", aclInit(nullptr));
        TestHandleLifetime(baseDevice, storeUrl);
        for (uint32_t cycle = 0; cycle < cycles; ++cycle) {
            std::array<RankState, 2> ranks{};
            for (uint32_t rank = 0; rank < 2; ++rank) {
                ranks[rank].info.rank = rank;
                ranks[rank].info.deviceId = baseDevice + rank;
            }
            Rendezvous ready, finished;
            const uint32_t first = cycle % 3 == 0 ? 1 : 0;
            std::thread firstWorker(RunRank, std::ref(ranks[first]), std::ref(ready),
                                    std::ref(finished), rounds, std::cref(storeUrl));
            if (cycle % 3 != 2) { std::this_thread::sleep_for(std::chrono::milliseconds(50)); }
            std::thread secondWorker(RunRank, std::ref(ranks[1-first]), std::ref(ready),
                                     std::ref(finished), rounds, std::cref(storeUrl));
            firstWorker.join();
            secondWorker.join();
            releaseSafe = ranks[0].drained && ranks[1].drained;
            Check("rank errors", ranks[0].error.empty() && ranks[1].error.empty() ? 0 : -1);
            Check("shared window", ranks[0].info.poolBase == ranks[1].info.poolBase ? 0 : -1);
            printf("CYCLE %u PASS first_rank=%u pid=%d\n", cycle, first, getpid());
        }
    } catch (const std::exception &error) {
        fprintf(stderr, "ERROR %s\n", error.what());
        result = 1;
    }
    if (!releaseSafe) { return result != 0 ? result : 1; }
    for (int offset = 0; offset < 2; ++offset) { (void)aclrtResetDevice(baseDevice + offset); }
    (void)aclFinalize();
    return result;
}
