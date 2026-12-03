#pragma once

#include <array>
#include <cstdint>
#include <fstream>
#include <pthread.h>
#include <stdexcept>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "smem.h"
#include "smem_bm.h"

enum class Kind { HostPinned, HostPageable, HostPool, DeviceBuffer, DevicePool, Count };
enum class Scope { Local, PeerWrite, PeerRead };

struct Options {
    std::vector<uint32_t> devices{0, 1};
    uint64_t bandwidthBytes = 2ULL << 20;
    uint64_t latencyBytes = 4096;
    uint32_t bandwidthIterations = 100;
    uint32_t latencyIterations = 1000;
    uint32_t warmup = 10;
    std::string scope = "both";
    std::string endpoint = "tcp://127.0.0.1:28820";
    std::string output;
};

struct Shared {
    pthread_barrier_t barrier;
    int errors[4]{};
};

struct ApiError : std::runtime_error {
    int code;
    ApiError(int value, const std::string &operation)
        : std::runtime_error(operation + " ret=" + std::to_string(value)), code(value)
    {}
};

void Require(int result, const std::string &operation);
bool IsPool(Kind kind);
bool IsDevice(Kind kind);
const char *Name(Kind kind);
const char *Name(Scope scope);

struct CaseSpec {
    Kind source;
    Kind destination;
    Scope scope;
};

std::vector<CaseSpec> Cases(const std::string &scope);

struct Endpoint {
    Kind kind;
    uint32_t rank;
    void *gva = nullptr;
    void *va = nullptr;
    smem_bm_t handle = nullptr;
};

struct Transfer {
    Endpoint source;
    Endpoint destination;
    smem_bm_t handle = nullptr;
    smem_bm_copy_type copyType = SMEMB_COPY_G2G;
    aclrtMemcpyKind aclKind = ACL_MEMCPY_HOST_TO_HOST;
    std::string api;
    std::string operation;
    int Copy(uint64_t bytes) const;
};

struct Result {
    double bandwidth = 0;
    double latencyMean = 0;
    double latencyP50 = 0;
    double latencyP99 = 0;
    int error = 0;
    std::string phase;
};

class Session {
public:
    Session(const Options &options, uint32_t rank, Shared *shared);
    ~Session();
    void Initialize();
    bool Run();

private:
    void ValidateTopology();
    int SharedError() const;
    void CreatePools();
    void CreateBuffers();
    void InitializeSources();
    void Barrier();
    Endpoint Resolve(Kind kind, uint32_t owner, bool destination);
    Transfer Prepare(const CaseSpec &spec);
    void Measure(const Transfer &transfer, uint64_t bytes, uint32_t count, bool latency, Result &result);
    void RunStage(const Transfer &transfer, bool latency, uint32_t stage, Result &result);
    bool Phase(const Transfer &transfer, bool latency, Result &result);
    void CheckDestination(const Transfer &transfer, uint64_t bytes);
    void WriteRow(std::ofstream &output, const CaseSpec &spec, const Transfer &transfer, const Result &result);
    Options options_;
    uint32_t rank_;
    Shared *shared_;
    uint64_t stride_;
    std::array<smem_bm_t, 2> pools_{};
    std::array<void *, 5> buffers_{};
    bool aclReady_ = false;
    bool deviceReady_ = false;
    bool smemReady_ = false;
    bool bmReady_ = false;
};
