#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <execinfo.h>
#include <csignal>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <unistd.h>
#include "acl/acl.h"
#include "smem.h"
#include "smem_bm.h"

namespace {
constexpr size_t GUARD_WORDS = 8;
constexpr uint64_t POOL_BYTES = 64ULL << 20;
constexpr size_t LOCAL_COPY_BYTES = 64ULL << 10;
constexpr uint32_t BATCH_SIZE = 4;
const std::array<std::string, 7> MODES{"acl-sync", "acl-async", "acl-batch", "bm-single",
                                       "bm-batch", "bm-async",  "bm-stream"};
uint32_t rankId = 0;

void Require(bool condition, const std::string &message)
{
    if (!condition) {
        std::fprintf(stderr, "ERROR rank=%u %s\n", rankId, message.c_str());
        throw std::runtime_error(message);
    }
}

void Check(int ret, const std::string &operation)
{
    Require(ret == 0, operation + " ret=" + std::to_string(ret));
}

void DumpStack(int signal)
{
    std::fprintf(stderr, "ERROR rank=%u signal=%d\n", rankId, signal);
    void *frames[24];
    const auto count = backtrace(frames, 24);
    backtrace_symbols_fd(frames, count, STDERR_FILENO);
    _exit(128 + signal);
}

struct Options {
    std::vector<int32_t> devices;
    std::vector<int32_t> physical;
    size_t bytes{0};
    std::string store;
    std::string directory;
    uint32_t iterations{0};
    std::string backend;
    std::string modes;
};

std::vector<int32_t> ParseDevices(const std::string &text)
{
    std::vector<int32_t> devices;
    std::istringstream input(text);
    std::string item;
    while (std::getline(input, item, ',')) {
        auto device = std::stoi(item);
        Require(device >= 0, "negative device id");
        devices.push_back(device);
    }
    return devices;
}

void ValidateTopology(Options &options)
{
    std::map<int32_t, uint32_t> cards;
    std::vector<int32_t> seen;
    for (auto device : options.devices) {
        int32_t physical = -1;
        Check(aclrtGetPhyDevIdByLogicDevId(device, &physical), "aclrtGetPhyDevIdByLogicDevId");
        Require(physical >= 0 && std::find(seen.begin(), seen.end(), physical) == seen.end(),
                "invalid or duplicate physical device");
        seen.push_back(physical);
        options.physical.push_back(physical);
        ++cards[physical / 2];
    }
    Require(cards.size() == options.devices.size() / 2 &&
                std::all_of(cards.begin(), cards.end(), [](const auto &card) { return card.second == 2; }),
            "TP2 requires one card with both dies; TP4 requires two cards with both dies each");
}

class Worker {
public:
    explicit Worker(Options options) : options_(std::move(options)) {}
    ~Worker()
    {
        if (pinned_ != nullptr) {
            (void)aclrtFreeHost(pinned_);
        }
        if (pool_ != nullptr) {
            smem_bm_destroy(pool_);
        }
        if (bmInited_) {
            smem_bm_uninit(0);
        }
        if (stream_ != nullptr) {
            (void)aclrtDestroyStream(stream_);
        }
        if (aclInited_) {
            (void)aclrtResetDevice(options_.devices[rankId]);
            (void)aclFinalize();
        }
    }

    void Run()
    {
        Initialize();
        std::signal(SIGSEGV, DumpStack);
        for (const auto &mode : MODES) {
            if ((options_.backend != "all" && mode.substr(0, options_.backend.size()) != options_.backend) ||
                (options_.modes != "all" && ("," + options_.modes + ",").find("," + mode + ",") == std::string::npos)) {
                continue;
            }
            for (bool pinned : {false, true}) {
                for (uint32_t iteration = 0; iteration < options_.iterations; ++iteration) {
                    for (uint32_t delta = 1; delta < options_.devices.size(); ++delta) {
                        Transfer(mode, pinned, iteration, delta, true);
                        Transfer(mode, pinned, iteration, delta, false);
                    }
                }
            }
        }
        Barrier();
        Require(failures_ == 0, "data verification failed cases=" + std::to_string(failures_));
    }

private:
    void Initialize()
    {
        Check(aclInit(nullptr), "aclInit");
        aclInited_ = true;
        Check(aclrtSetDevice(options_.devices[rankId]), "aclrtSetDevice");
        ValidateTopology(options_);
        Check(aclrtCreateStream(&stream_), "aclrtCreateStream");
        Check(smem_init(0), "smem_init");
        smem_set_log_level(2);
        smem_bm_config_t config{};
        Check(smem_bm_config_init(&config), "smem_bm_config_init");
        config.rankId = rankId;
        config.autoRanking = false;
        config.startConfigStoreServer = rankId == 0;
        config.initTimeout = config.createTimeout = config.controlOperationTimeout = 30;
        Check(smem_bm_init(options_.store.c_str(), options_.devices.size(), options_.devices[rankId], &config),
              "smem_bm_init");
        bmInited_ = true;
        pool_ = smem_bm_create(0, options_.devices.size(), SMEMB_DATA_OP_SDMA, 0, POOL_BYTES, 0);
        Require(pool_ != nullptr, "smem_bm_create failed");
        Check(smem_bm_join(pool_, 0), "smem_bm_join");
        Barrier();
        MapAddresses();
        Check(aclrtMallocHost(&pinned_, FrameBytes()), "aclrtMallocHost");
        pageable_.resize(FrameWords());
        std::printf("SETUP rank=%u device=%d physical=%d bytes=%zu pinned=%p pageable=%p local=%p\n", rankId,
                    options_.devices[rankId], options_.physical[rankId], options_.bytes, pinned_, pageable_.data(),
                    device_[rankId]);
        std::fflush(stdout);
        Barrier();
    }

    void MapAddresses()
    {
        for (uint32_t peer = 0; peer < options_.devices.size(); ++peer) {
            auto gva = smem_bm_ptr_by_mem_type(pool_, SMEM_MEM_TYPE_DEVICE, peer);
            Require(gva != nullptr, "missing GVA for peer=" + std::to_string(peer));
            void *device = nullptr;
            Check(smem_bm_gva_to_va(pool_, gva, SMEM_MEM_TYPE_LOCAL_DEVICE, &device), "smem_bm_gva_to_va");
            Require(device != nullptr, "missing device mapping for peer=" + std::to_string(peer));
            global_.push_back(static_cast<uint8_t *>(gva));
            device_.push_back(static_cast<uint8_t *>(device));
        }
    }

    void Barrier()
    {
        const auto prefix = options_.directory + "/" + std::to_string(phase_++) + "-";
        {
            std::ofstream ready(prefix + std::to_string(rankId));
            ready.put('1');
            Require(ready.good(), "cannot create barrier file");
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (std::chrono::steady_clock::now() < deadline) {
            bool ready = true;
            for (uint32_t peer = 0; peer < options_.devices.size(); ++peer) {
                ready = ready && access((prefix + std::to_string(peer)).c_str(), F_OK) == 0;
            }
            if (ready) {
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        Require(false, "barrier timeout phase=" + std::to_string(phase_ - 1));
    }

    size_t FrameWords() const
    {
        return options_.bytes / sizeof(uint64_t) + 2 * GUARD_WORDS;
    }
    size_t FrameBytes() const
    {
        return FrameWords() * sizeof(uint64_t);
    }

    std::vector<uint64_t> MakeFrame(uint32_t owner, uint64_t seed) const
    {
        std::vector<uint64_t> frame(FrameWords(), 0xf00df00d12345678ULL ^ owner);
        for (size_t word = 0; word < options_.bytes / sizeof(uint64_t); ++word) {
            frame[GUARD_WORDS + word] =
                0x9e3779b97f4a7c15ULL * (word + 1) ^ (static_cast<uint64_t>(owner + 1) << 48) ^ seed;
        }
        return frame;
    }

    void LocalCopy(void *destination, const void *source, aclrtMemcpyKind kind)
    {
        for (size_t offset = 0; offset < FrameBytes(); offset += LOCAL_COPY_BYTES) {
            auto length = std::min(LOCAL_COPY_BYTES, FrameBytes() - offset);
            Check(aclrtMemcpy(static_cast<uint8_t *>(destination) + offset, length,
                              static_cast<const uint8_t *>(source) + offset, length, kind),
                  "local aclrtMemcpy");
        }
    }

    void CopyAcl(void *destination, const void *source, const std::string &mode, bool put)
    {
        const auto kind = put ? ACL_MEMCPY_HOST_TO_DEVICE : ACL_MEMCPY_DEVICE_TO_HOST;
        if (mode == "acl-sync") {
            Check(aclrtMemcpy(destination, options_.bytes, source, options_.bytes, kind), mode);
            return;
        }
        const auto count = mode == "acl-batch" ? BATCH_SIZE : 1U;
        const auto length = options_.bytes / count;
        for (uint32_t item = 0; item < count; ++item) {
            Check(aclrtMemcpyAsync(static_cast<uint8_t *>(destination) + item * length, length,
                                   static_cast<const uint8_t *>(source) + item * length, length, kind, stream_),
                  mode);
        }
        Check(aclrtSynchronizeStream(stream_), mode + " synchronize");
    }

    void CopyBm(void *destination, const void *source, const std::string &mode, bool put)
    {
        const auto kind = put ? SMEMB_COPY_H2G : SMEMB_COPY_G2H;
        if (mode == "bm-batch") {
            std::array<void *, BATCH_SIZE> sources{}, destinations{};
            std::array<uint64_t, BATCH_SIZE> sizes{};
            for (uint32_t item = 0; item < BATCH_SIZE; ++item) {
                const auto offset = item * options_.bytes / BATCH_SIZE;
                sources[item] = const_cast<uint8_t *>(static_cast<const uint8_t *>(source)) + offset;
                destinations[item] = static_cast<uint8_t *>(destination) + offset;
                sizes[item] = options_.bytes / BATCH_SIZE;
            }
            smem_batch_copy_params_t params{sources.data(), destinations.data(), sizes.data(), BATCH_SIZE, nullptr};
            Check(smem_bm_copy_batch(pool_, &params, kind, 0), mode);
            return;
        }
        auto external = mode == "bm-stream" ? stream_ : nullptr;
        smem_copy_params_t params{source, destination, options_.bytes, external};
        uint32_t flags = mode == "bm-async" || external != nullptr ? ASYNC_COPY_FLAG : 0;
        if (external != nullptr) {
            flags |= SMEM_BM_FLAG_USE_EXTERNAL_STREAM;
        }
        Check(smem_bm_copy(pool_, &params, kind, flags), mode);
        if (external != nullptr) {
            Check(aclrtSynchronizeStream(stream_), mode + " synchronize");
        } else if (flags != 0) {
            Check(smem_bm_wait(pool_), mode + " wait");
        }
    }

    void Transfer(const std::string &mode, bool pinned, uint32_t iteration, uint32_t delta, bool put)
    {
        const auto world = static_cast<uint32_t>(options_.devices.size());
        const auto peer = (rankId + delta) % world;
        const uint64_t seed = (static_cast<uint64_t>(phase_) << 16) ^ iteration;
        auto deviceFrame = MakeFrame(rankId, seed);
        auto hostFrame = MakeFrame(rankId, seed ^ 0xabcddcbaULL);
        auto host = pinned ? static_cast<uint64_t *>(pinned_) : pageable_.data();
        std::memcpy(host, hostFrame.data(), FrameBytes());
        LocalCopy(device_[rankId], deviceFrame.data(), ACL_MEMCPY_HOST_TO_DEVICE);
        Barrier();
        const auto guardBytes = GUARD_WORDS * sizeof(uint64_t);
        auto remote = (mode.substr(0, 3) == "acl" ? device_[peer] : global_[peer]) + guardBytes;
        void *destination = put ? static_cast<void *>(remote) : host + GUARD_WORDS;
        const void *source = put ? host + GUARD_WORDS : static_cast<void *>(remote);
        if (mode.substr(0, 3) == "acl") {
            CopyAcl(destination, source, mode, put);
        } else {
            CopyBm(destination, source, mode, put);
        }
        Barrier();
        if (put) {
            const auto writer = (rankId + world - delta) % world;
            auto sent = MakeFrame(writer, seed ^ 0xabcddcbaULL);
            std::copy_n(sent.data() + GUARD_WORDS, options_.bytes / sizeof(uint64_t), deviceFrame.data() + GUARD_WORDS);
        } else {
            auto remoteFrame = MakeFrame(peer, seed);
            std::copy_n(remoteFrame.data() + GUARD_WORDS, options_.bytes / sizeof(uint64_t),
                        hostFrame.data() + GUARD_WORDS);
        }
        std::vector<uint64_t> observed(FrameWords());
        LocalCopy(observed.data(), device_[rankId], ACL_MEMCPY_DEVICE_TO_HOST);
        auto wrong = CountWrong(observed.data(), deviceFrame) + CountWrong(host, hostFrame);
        const auto checkedPeer = put ? (rankId + world - delta) % world : peer;
        std::printf("RESULT rank=%u peer=%u same_card=%d host=%s mode=%s direction=%s bytes=%zu iteration=%u "
                    "wrong_words=%zu\n",
                    rankId, checkedPeer, options_.physical[rankId] / 2 == options_.physical[checkedPeer] / 2,
                    pinned ? "pinned" : "pageable", mode.c_str(), put ? "H2RD" : "RD2H", options_.bytes, iteration,
                    wrong);
        std::fflush(stdout);
        failures_ += wrong != 0;
        Barrier();
    }

    size_t CountWrong(const uint64_t *actual, const std::vector<uint64_t> &expected) const
    {
        size_t wrong = 0;
        for (size_t word = 0; word < expected.size(); ++word) {
            if (actual[word] != expected[word]) {
                if (wrong == 0) {
                    std::fprintf(stderr, "ERROR rank=%u mismatch word=%zu expected=%016lx actual=%016lx\n", rankId,
                                 word, expected[word], actual[word]);
                }
                ++wrong;
            }
        }
        return wrong;
    }

    Options options_;
    uint32_t phase_{0};
    uint32_t failures_{0};
    bool aclInited_{false};
    bool bmInited_{false};
    aclrtStream stream_{nullptr};
    smem_bm_t pool_{nullptr};
    void *pinned_{nullptr};
    std::vector<uint64_t> pageable_;
    std::vector<uint8_t *> global_;
    std::vector<uint8_t *> device_;
};

int Run(int argc, char **argv)
{
    Require(argc == 9, "usage: host_direct rank devices bytes store barrier-directory iterations acl|bm|all modes");
    rankId = std::stoul(argv[1]);
    Options options;
    options.devices = ParseDevices(argv[2]);
    options.bytes = std::stoull(argv[3]);
    options.store = argv[4];
    options.directory = argv[5];
    options.iterations = std::stoul(argv[6]);
    options.backend = argv[7];
    options.modes = argv[8];
    Require((options.devices.size() == 2 || options.devices.size() == 4) && rankId < options.devices.size(),
            "expected TP2 or TP4 and a valid rank");
    Require(options.bytes > 0 && options.bytes <= (32ULL << 20) && options.bytes % 256 == 0,
            "bytes must be a multiple of 256 and at most 32 MiB");
    Require(options.iterations > 0 && (options.backend == "acl" || options.backend == "bm" || options.backend == "all"),
            "invalid iterations or backend");
    Worker(std::move(options)).Run();
    return 0;
}
} // namespace

int main(int argc, char **argv)
{
    int result = 1;
    try {
        result = Run(argc, argv);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "ERROR rank=%u %s\n", rankId, error.what());
    }
    std::fflush(nullptr);
    _exit(result);
}
