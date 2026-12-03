#include "memory_matrix.h"
#include <cerrno>
#include <csignal>
#include <filesystem>
#include <iostream>
#include <set>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

static uint64_t Number(const std::string &text, uint64_t maximum)
{
    size_t used = 0;
    if (text.empty() || text[0] == '-') {
        throw std::invalid_argument("invalid unsigned number: " + text);
    }
    uint64_t value = std::stoull(text, &used);
    if (used != text.size() || value > maximum) {
        throw std::invalid_argument("number out of range: " + text);
    }
    return value;
}

static void SetOption(Options &options, const std::string &key, const std::string &value)
{
    if (key == "--devices") {
        options.devices.clear();
        size_t begin = 0;
        do {
            auto comma = value.find(',', begin);
            options.devices.push_back(static_cast<uint32_t>(Number(value.substr(begin, comma - begin), UINT32_MAX)));
            if (comma == std::string::npos) {
                break;
            }
            begin = comma + 1;
        } while (true);
    } else if (key == "--bandwidth-bytes") {
        options.bandwidthBytes = Number(value, 1ULL << 30);
    } else if (key == "--latency-bytes") {
        options.latencyBytes = Number(value, 1ULL << 30);
    } else if (key == "--bandwidth-iterations") {
        options.bandwidthIterations = Number(value, UINT32_MAX);
    } else if (key == "--latency-iterations") {
        options.latencyIterations = Number(value, UINT32_MAX);
    } else if (key == "--warmup") {
        options.warmup = Number(value, UINT32_MAX);
    } else if (key == "--scope") {
        options.scope = value;
    } else if (key == "--endpoint") {
        options.endpoint = value;
    } else if (key == "--output") {
        options.output = value;
    } else {
        throw std::invalid_argument("unknown option: " + key);
    }
}

static Options Parse(int argc, char **argv)
{
    Options options;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc) {
            throw std::invalid_argument("missing value for " + std::string(argv[i]));
        }
        SetOption(options, argv[i], argv[i + 1]);
    }
    if ((options.devices.size() != 2 && options.devices.size() != 4) ||
        std::set<uint32_t>(options.devices.begin(), options.devices.end()).size() != options.devices.size() ||
        options.output.empty() || options.bandwidthBytes == 0 ||
        options.latencyBytes == 0 || options.bandwidthIterations == 0 || options.latencyIterations == 0) {
        throw std::invalid_argument(
            "2 or 4 distinct devices, output, positive sizes and iteration counts are required");
    }
    if (options.scope != "local" && options.scope != "peer" && options.scope != "both") {
        throw std::invalid_argument("--scope must be local, peer or both");
    }
    if (options.endpoint.rfind("tcp://127.0.0.1:", 0) != 0) {
        throw std::invalid_argument("--endpoint must use tcp://127.0.0.1:<port> for this single-node test");
    }
    auto port = Number(options.endpoint.substr(16), 65535);
    if (port == 0)
        throw std::invalid_argument("endpoint port must be between 1 and 65535");
    return options;
}

static Shared *CreateShared(uint32_t ranks)
{
    void *memory = mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (memory == MAP_FAILED) {
        throw ApiError(errno, "mmap shared barrier");
    }
    auto shared = new (memory) Shared{};
    pthread_barrierattr_t attributes;
    Require(pthread_barrierattr_init(&attributes), "pthread_barrierattr_init");
    Require(pthread_barrierattr_setpshared(&attributes, PTHREAD_PROCESS_SHARED), "pthread_barrierattr_setpshared");
    Require(pthread_barrier_init(&shared->barrier, &attributes, ranks), "pthread_barrier_init");
    pthread_barrierattr_destroy(&attributes);
    return shared;
}

static int Child(const Options &options, uint32_t rank, Shared *shared)
{
    try {
        Session session(options, rank, shared);
        session.Initialize();
        return session.Run() ? 0 : 1;
    } catch (const std::exception &error) {
        std::cerr << "ERROR rank=" << rank << " device=" << options.devices[rank] << " " << error.what() << std::endl;
        return 1;
    }
}

static void StopChildren(const std::set<pid_t> &children)
{
    for (auto pid : children) {
        kill(pid, SIGKILL);
    }
    for (auto pid : children) {
        while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
    }
}

static int Execute(const Options &options)
{
    std::filesystem::create_directories(options.output);
    auto shared = CreateShared(options.devices.size());
    std::set<pid_t> children;
    for (uint32_t rank = 0; rank < options.devices.size(); ++rank) {
        pid_t child = fork();
        if (child == 0) {
            _exit(Child(options, rank, shared));
        }
        if (child < 0) {
            StopChildren(children);
            throw ApiError(errno, "fork");
        }
        children.insert(child);
    }
    int result = 0;
    while (!children.empty()) {
        int status = 0;
        pid_t child = waitpid(-1, &status, 0);
        if (child < 0 && errno == EINTR) {
            continue;
        }
        children.erase(child);
        if (child < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            std::cerr << "ERROR worker failed pid=" << child << " status=" << status << " errno=" << errno << std::endl;
            StopChildren(children);
            result = 1;
            break;
        }
    }
    pthread_barrier_destroy(&shared->barrier);
    munmap(shared, sizeof(Shared));
    return result;
}

int main(int argc, char **argv)
{
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << "memory_copy_benchmark_310p --devices D0,D1[,D2,D3] --output DIR\n"
                     "  TP2: both dies of one card; TP4: both dies of two cards\n"
                     "  --bandwidth-bytes N        default 2097152\n"
                     "  --latency-bytes N          default 4096\n"
                     "  --bandwidth-iterations N   default 100\n"
                     "  --latency-iterations N     default 1000\n"
                     "  --warmup N                 default 10\n"
                     "  --scope local|peer|both    default both\n"
                     "  --endpoint tcp://127.0.0.1:PORT   default port 28820\n";
        return 0;
    }
    try {
        return Execute(Parse(argc, argv));
    } catch (const std::exception &error) {
        std::cerr << "ERROR " << error.what() << std::endl;
        return 1;
    }
}
