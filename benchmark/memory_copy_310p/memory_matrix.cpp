#include "memory_matrix.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <set>

void Require(int result, const std::string &operation)
{
    if (result != 0) {
        throw ApiError(result, operation);
    }
}

bool IsPool(Kind kind)
{
    return kind == Kind::HostPool || kind == Kind::DevicePool;
}
bool IsDevice(Kind kind)
{
    return kind == Kind::DeviceBuffer || kind == Kind::DevicePool;
}

const char *Name(Kind kind)
{
    static const char *names[] = {"HOST_PINNED", "HOST_PAGEABLE", "HOST_POOL", "DEVICE_BUFFER", "DEVICE_POOL"};
    return names[static_cast<size_t>(kind)];
}

const char *Name(Scope scope)
{
    static const char *names[] = {"local", "peer-write", "peer-read"};
    return names[static_cast<size_t>(scope)];
}

std::vector<CaseSpec> Cases(const std::string &scope)
{
    std::vector<CaseSpec> cases;
    for (int source = 0; source < static_cast<int>(Kind::Count); ++source) {
        for (int destination = 0; destination < static_cast<int>(Kind::Count); ++destination) {
            auto src = static_cast<Kind>(source);
            auto dst = static_cast<Kind>(destination);
            if (scope != "peer") {
                cases.push_back({src, dst, Scope::Local});
            }
            if (scope != "local" && IsPool(dst)) {
                cases.push_back({src, dst, Scope::PeerWrite});
            }
            if (scope != "local" && IsPool(src)) {
                cases.push_back({src, dst, Scope::PeerRead});
            }
        }
    }
    return cases;
}

static uint64_t TimeNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

static std::vector<uint8_t> Pattern(Kind kind, uint32_t rank, uint64_t bytes)
{
    std::vector<uint8_t> data(bytes);
    for (uint64_t i = 0; i < bytes; ++i) {
        data[i] = static_cast<uint8_t>(i * 131 + static_cast<uint32_t>(kind) * 17 + rank * 73 + 19);
    }
    return data;
}

// 初始化和校验均在计时外；分块访问设备地址以兼容运行库的搬运长度限制。
static void HostAccess(const Endpoint &endpoint, void *host, uint64_t bytes, bool write)
{
    if (!IsDevice(endpoint.kind)) {
        if (write) {
            std::memcpy(endpoint.va, host, bytes);
        } else {
            std::memcpy(host, endpoint.va, bytes);
        }
        return;
    }
    constexpr uint64_t chunk = 64 * 1024;
    for (uint64_t offset = 0; offset < bytes; offset += chunk) {
        auto size = std::min(chunk, bytes - offset);
        auto memory = static_cast<uint8_t *>(endpoint.va) + offset;
        auto buffer = static_cast<uint8_t *>(host) + offset;
        auto kind = write ? ACL_MEMCPY_HOST_TO_DEVICE : ACL_MEMCPY_DEVICE_TO_HOST;
        Require(aclrtMemcpy(write ? memory : buffer, size, write ? buffer : memory, size, kind),
                write ? "initialize device destination" : "read device result");
    }
}

Session::Session(const Options &options, uint32_t rank, Shared *shared)
    : options_(options), rank_(rank), shared_(shared), stride_(std::max(options.bandwidthBytes, options.latencyBytes))
{}

Session::~Session()
{
    if (buffers_[0] != nullptr)
        aclrtFreeHost(buffers_[0]);
    std::free(buffers_[1]);
    if (buffers_[3] != nullptr)
        aclrtFree(buffers_[3]);
    for (auto pool : pools_) {
        if (pool != nullptr)
            smem_bm_destroy(pool);
    }
    if (bmReady_)
        smem_bm_uninit(0);
    if (smemReady_)
        smem_uninit();
    if (deviceReady_)
        aclrtResetDevice(options_.devices[rank_]);
    if (aclReady_)
        aclFinalize();
}

void Session::Barrier()
{
    int result = pthread_barrier_wait(&shared_->barrier);
    Require(result == PTHREAD_BARRIER_SERIAL_THREAD ? 0 : result, "pthread_barrier_wait");
}

void Session::ValidateTopology()
{
    uint32_t deviceCount = 0;
    Require(aclrtGetDeviceCount(&deviceCount), "aclrtGetDeviceCount");
    std::set<int32_t> physicalDevices;
    std::map<uint32_t, uint32_t> cards;
    for (auto device : options_.devices) {
        if (device >= deviceCount) {
            throw ApiError(-1, "logical device ID exceeds visible device count");
        }
        int32_t physical = -1;
        Require(aclrtGetPhyDevIdByLogicDevId(device, &physical), "aclrtGetPhyDevIdByLogicDevId");
        if (physical < 0 || !physicalDevices.insert(physical).second) {
            throw ApiError(-1, "ranks require distinct physical dies");
        }
        ++cards[static_cast<uint32_t>(physical) / 2U];
        std::cout << "TOPOLOGY rank=" << rank_ << " logical=" << device << " physical=" << physical << std::endl;
    }
    if (cards.size() != options_.devices.size() / 2 ||
        std::any_of(cards.begin(), cards.end(), [](const auto &card) { return card.second != 2; })) {
        throw ApiError(-1, "TP2 requires both dies of one card; TP4 requires both dies of two cards");
    }
}

int Session::SharedError() const
{
    for (size_t rank = 0; rank < options_.devices.size(); ++rank) {
        if (shared_->errors[rank] != 0) {
            return shared_->errors[rank];
        }
    }
    return 0;
}

void Session::Initialize()
{
    Require(aclInit(nullptr), "aclInit");
    aclReady_ = true;
    Require(aclrtSetDevice(options_.devices[rank_]), "aclrtSetDevice");
    deviceReady_ = true;
    ValidateTopology();
    Require(smem_init(0), "smem_init");
    smemReady_ = true;
    smem_set_log_level(2);
    smem_bm_config_t config{};
    Require(smem_bm_config_init(&config), "smem_bm_config_init");
    config.autoRanking = false;
    config.rankId = rank_;
    config.startConfigStoreServer = rank_ == 0;
    Require(smem_bm_init(options_.endpoint.c_str(), options_.devices.size(), options_.devices[rank_], &config),
            "smem_bm_init");
    bmReady_ = true;
    CreatePools();
    CreateBuffers();
    InitializeSources();
    Barrier();
}

void Session::CreatePools()
{
    constexpr uint64_t alignment = 2ULL << 20;
    uint64_t poolBytes = (2 * stride_ + alignment - 1) / alignment * alignment;
    // 沿用 310P 示例的预留顺序，先创建设备池，再创建 Host 共享池。
    pools_[1] = smem_bm_create(11, 0, SMEMB_DATA_OP_SDMA, 0, std::max<uint64_t>(poolBytes, 64ULL << 20), 0);
    if (pools_[1] == nullptr)
        throw ApiError(-1, "create SDMA pool");
    Require(smem_bm_join(pools_[1], 0), "join SDMA pool");
    pools_[0] = smem_bm_create(10, 0, SMEMB_DATA_OP_HOST_SHM, poolBytes, 0, 0);
    if (pools_[0] == nullptr)
        throw ApiError(-1, "create HOST_SHM pool");
    Require(smem_bm_join(pools_[0], 0), "join HOST_SHM pool");
}

void Session::CreateBuffers()
{
    Require(aclrtMallocHost(&buffers_[0], 2 * stride_), "allocate pinned Host buffer");
    Require(posix_memalign(&buffers_[1], 4096, 2 * stride_), "allocate pageable Host buffer");
    Require(aclrtMalloc(&buffers_[3], 2 * stride_, ACL_MEM_MALLOC_HUGE_FIRST), "allocate independent Device buffer");
}

Endpoint Session::Resolve(Kind kind, uint32_t owner, bool destination)
{
    Endpoint endpoint{kind, owner};
    uint64_t offset = destination ? stride_ : 0;
    if (!IsPool(kind)) {
        if (owner != rank_)
            throw ApiError(-1, "private buffer requires its owning rank");
        endpoint.va = static_cast<uint8_t *>(buffers_[static_cast<size_t>(kind)]) + offset;
        return endpoint;
    }
    endpoint.handle = pools_[kind == Kind::HostPool ? 0 : 1];
    auto type = kind == Kind::HostPool ? SMEM_MEM_TYPE_HOST : SMEM_MEM_TYPE_DEVICE;
    void *base = smem_bm_ptr_by_mem_type(endpoint.handle, type, owner);
    if (base == nullptr)
        throw ApiError(-1, "get pool GVA");
    endpoint.gva = static_cast<uint8_t *>(base) + offset;
    if (kind == Kind::HostPool) {
        // HOST_SHM 的 GVA 本身就是本进程内可访问的共享内存映射。
        endpoint.va = endpoint.gva;
    } else {
        Require(smem_bm_gva_to_va(endpoint.handle, endpoint.gva, SMEM_MEM_TYPE_LOCAL_DEVICE, &endpoint.va),
                "map Device pool address");
    }
    return endpoint;
}

void Session::InitializeSources()
{
    for (int index = 0; index < static_cast<int>(Kind::Count); ++index) {
        auto kind = static_cast<Kind>(index);
        auto endpoint = Resolve(kind, rank_, false);
        auto data = Pattern(kind, rank_, stride_);
        HostAccess(endpoint, data.data(), stride_, true);
    }
}

Transfer Session::Prepare(const CaseSpec &spec)
{
    uint32_t sourceRank = spec.scope == Scope::PeerRead ? (rank_ + 1) % options_.devices.size() : rank_;
    uint32_t destinationRank = spec.scope == Scope::PeerWrite ? (rank_ + 1) % options_.devices.size() : rank_;
    Transfer transfer{};
    transfer.source = Resolve(spec.source, sourceRank, false);
    transfer.destination = Resolve(spec.destination, destinationRank, true);
    bool sourcePool = IsPool(spec.source), destinationPool = IsPool(spec.destination);
    if (!sourcePool && !destinationPool) {
        transfer.api = "ACL_CONTROL";
        transfer.aclKind = IsDevice(spec.source)
                               ? (IsDevice(spec.destination) ? ACL_MEMCPY_DEVICE_TO_DEVICE : ACL_MEMCPY_DEVICE_TO_HOST)
                               : (IsDevice(spec.destination) ? ACL_MEMCPY_HOST_TO_DEVICE : ACL_MEMCPY_HOST_TO_HOST);
        static const char *directions[] = {"ACL_H2H", "ACL_H2D", "ACL_D2H", "ACL_D2D"};
        transfer.operation = directions[(IsDevice(spec.source) ? 2 : 0) + (IsDevice(spec.destination) ? 1 : 0)];
    } else if (sourcePool && destinationPool && transfer.source.handle == transfer.destination.handle) {
        transfer.handle = transfer.source.handle;
        transfer.operation = "G2G";
    } else if (destinationPool && sourceRank == rank_) {
        transfer.handle = transfer.destination.handle;
        transfer.copyType = IsDevice(spec.source) ? SMEMB_COPY_L2G : SMEMB_COPY_H2G;
        transfer.operation = IsDevice(spec.source) ? "L2G" : "H2G";
    } else {
        transfer.handle = transfer.source.handle;
        transfer.copyType = IsDevice(spec.destination) ? SMEMB_COPY_G2L : SMEMB_COPY_G2H;
        transfer.operation = IsDevice(spec.destination) ? "G2L" : "G2H";
    }
    if (transfer.handle != nullptr)
        transfer.api = "BM";
    return transfer;
}

int Transfer::Copy(uint64_t bytes) const
{
    if (handle == nullptr) {
        return aclrtMemcpy(destination.va, bytes, source.va, bytes, aclKind);
    }
    smem_copy_params_t params{};
    params.src =
        copyType == SMEMB_COPY_G2G || copyType == SMEMB_COPY_G2H || copyType == SMEMB_COPY_G2L ? source.gva : source.va;
    params.dest = copyType == SMEMB_COPY_G2G || copyType == SMEMB_COPY_H2G || copyType == SMEMB_COPY_L2G
                      ? destination.gva
                      : destination.va;
    params.dataSize = bytes;
    return smem_bm_copy(handle, &params, copyType, 0);
}

void Session::CheckDestination(const Transfer &transfer, uint64_t bytes)
{
    auto expected = Pattern(transfer.source.kind, transfer.source.rank, bytes);
    std::vector<uint8_t> actual(bytes);
    HostAccess(transfer.destination, actual.data(), bytes, false);
    if (actual != expected) {
        throw ApiError(-1, "data mismatch " + std::string(Name(transfer.source.kind)) + " to " +
                               Name(transfer.destination.kind));
    }
}

void Session::Measure(const Transfer &transfer, uint64_t bytes, uint32_t count, bool latency, Result &result)
{
    std::vector<double> samples;
    if (latency)
        samples.reserve(count);
    uint64_t begin = TimeNs();
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t start = latency ? TimeNs() : 0;
        int code = transfer.Copy(bytes);
        uint64_t end = latency ? TimeNs() : 0;
        if (code != 0)
            throw ApiError(code, transfer.api + ":" + transfer.operation);
        if (latency)
            samples.push_back((end - start) / 1000.0);
    }
    uint64_t elapsed = TimeNs() - begin;
    if (latency) {
        std::sort(samples.begin(), samples.end());
        result.latencyMean = std::accumulate(samples.begin(), samples.end(), 0.0) / count;
        result.latencyP50 = samples[(samples.size() - 1) / 2];
        result.latencyP99 = samples[(samples.size() * 99 + 99) / 100 - 1];
    } else {
        result.bandwidth = static_cast<double>(bytes) * count / elapsed;
    }
}

void Session::RunStage(const Transfer &transfer, bool latency, uint32_t stage, Result &result)
{
    const uint64_t bytes = latency ? options_.latencyBytes : options_.bandwidthBytes;
    switch (stage) {
        case 0: {
            result.phase = latency ? "setup_latency" : "setup_bandwidth";
            auto poison = Pattern(transfer.source.kind, transfer.source.rank, bytes);
            for (auto &value : poison)
                value = static_cast<uint8_t>(~value);
            HostAccess(transfer.destination, poison.data(), bytes, true);
            break;
        }
        case 1:
            result.phase = latency ? "warmup_latency" : "warmup_bandwidth";
            for (uint32_t i = 0; i < options_.warmup; ++i)
                Require(transfer.Copy(bytes), "warmup " + transfer.operation);
            break;
        case 2:
            result.phase = latency ? "latency" : "bandwidth";
            Measure(transfer, bytes, latency ? options_.latencyIterations : options_.bandwidthIterations,
                    latency, result);
            break;
        case 3:
            CheckDestination(transfer, bytes);
            break;
        default:
            throw ApiError(-1, "invalid measurement stage");
    }
}

bool Session::Phase(const Transfer &transfer, bool latency, Result &result)
{
    shared_->errors[rank_] = 0;
    Barrier();
    // 各阶段结束后统一同步，防止预热、计时和校验互相干扰。
    for (uint32_t stage = 0; stage < 4; ++stage) {
        const bool ready = SharedError() == 0;
        // 所有rank先读取上一阶段错误，再允许本阶段写入错误状态。
        Barrier();
        if (ready) {
            try {
                RunStage(transfer, latency, stage, result);
            } catch (const ApiError &error) {
                shared_->errors[rank_] = error.code;
                std::cerr << "ERROR rank=" << rank_ << " phase=" << result.phase
                          << " " << transfer.api << ":" << transfer.operation
                          << " source=" << Name(transfer.source.kind) << " source_rank=" << transfer.source.rank
                          << " destination=" << Name(transfer.destination.kind)
                          << " destination_rank=" << transfer.destination.rank << " " << error.what() << std::endl;
            }
        }
        Barrier();
    }
    result.error = SharedError();
    Barrier();
    return result.error == 0;
}

void Session::WriteRow(std::ofstream &output, const CaseSpec &spec, const Transfer &transfer, const Result &result)
{
    output << rank_ << ',' << options_.devices[rank_] << ',' << options_.devices[(rank_ + 1) % options_.devices.size()]
           << ',' << Name(spec.scope)
           << ',' << Name(spec.source) << ',' << transfer.source.rank << ',' << IsPool(spec.source) << ','
           << Name(spec.destination) << ',' << transfer.destination.rank << ',' << IsPool(spec.destination) << ','
           << transfer.api << ',' << transfer.operation << ',' << options_.bandwidthBytes << ','
           << options_.bandwidthIterations << ',' << std::fixed << std::setprecision(6) << result.bandwidth << ','
           << options_.latencyBytes << ',' << options_.latencyIterations << ',' << result.latencyMean << ','
           << result.latencyP50 << ',' << result.latencyP99 << ',' << (result.error == 0 ? "PASS" : "ERROR") << ','
           << result.error << ',' << result.phase << std::endl;
    if (!output)
        throw ApiError(-1, "write result CSV");
}

bool Session::Run()
{
    std::ofstream output(options_.output + "/rank-" + std::to_string(rank_) + ".csv");
    if (!output)
        throw ApiError(-1, "open result CSV");
    output << "rank,device,peer_device,scope,source,source_rank,source_pool,destination,destination_rank,"
              "destination_pool,api,operation,bandwidth_bytes,bandwidth_iterations,bandwidth_GBps,"
              "latency_bytes,latency_iterations,latency_mean_us,latency_p50_us,latency_p99_us,status,error,phase\n";
    bool success = true;
    for (const auto &spec : Cases(options_.scope)) {
        auto transfer = Prepare(spec);
        Result result;
        if (Phase(transfer, false, result))
            Phase(transfer, true, result);
        WriteRow(output, spec, transfer, result);
        success = success && result.error == 0;
        Barrier();
    }
    return success;
}
