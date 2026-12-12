#ifndef MF_HYBRID_DEVICE_RDMA_HCOMM_TRANSPORT_MANAGER_H
#define MF_HYBRID_DEVICE_RDMA_HCOMM_TRANSPORT_MANAGER_H

#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "vendor/ascend/acl_rt_def.h"
#include "device_kernel_helper.h"
#include "hybm_transport_manager.h"
#include "hybm_types.h"
#include "hybm_kernel_hepler.h"
#include "hcomm_api_wrapper.h"

namespace ock {
namespace mf {
namespace transport {
namespace device {

constexpr uint32_t DEVICE_RDMA_HCOMM_DEFAULT_TC = 132;
constexpr uint32_t DEVICE_RDMA_HCOMM_DEFAULT_SL = 4;
// RoCE channel 的 qos 档位（0-7）：仅 950/960 上由 HCOMM 映射成 sl/tc 并覆盖 roceAttr；
// A2(910B) 不做该映射，qos 会被忽略。0xFFFFFFFF 表示未配置，此时使用 roceAttr.tc/sl。
constexpr uint32_t DEVICE_RDMA_HCOMM_QOS_UNSET = 0xFFFFFFFFU;
constexpr uint32_t DEVICE_RDMA_HCOMM_QOS_MAX = 7U;
// tc/sl 复用 native RDMA 的环境变量名，避免同一张卡上两条路径配置不一致
constexpr const char *DEVICE_RDMA_TC_ENV = "HCCL_RDMA_TC";
constexpr const char *DEVICE_RDMA_SL_ENV = "HCCL_RDMA_SL";
constexpr const char *DEVICE_RDMA_QOS_ENV = "MF_DEVICE_RDMA_QOS";
// 显式设置重传参数；不设会留下 0xFF 的脏值
constexpr uint32_t DEVICE_RDMA_HCOMM_DEFAULT_RETRY_CNT = 7;
constexpr uint32_t DEVICE_RDMA_HCOMM_DEFAULT_RETRY_INTERVAL_MS = 20;
constexpr uint32_t DEFAULT_NOTIFY_NUM = 0;
constexpr uint32_t DEVICE_RDMA_HCOMM_MAX_CHANNEL_NUM = 8;
constexpr uint32_t HYBM_DEVICE_KERNEL_BLOCK_DIM = 1;
constexpr uint32_t HYBM_NOTIFY_DEFAULT_WAIT_TIME_S = 600;
constexpr uint32_t HCOMM_KERNEL_BATCH_TIMEOUT_US = 600000000;

constexpr uint32_t RDMA_HCOMM_PRIVATE_DATA_MAGIC = 0xA5FAD001U;
// DEVICE 形态保持 master 的 v1；A5(950) host RoCE 用 v2（多一个 listenPort 语义），两者互不影响。
constexpr uint16_t RDMA_HCOMM_PRIVATE_DATA_VERSION = 1U;
constexpr uint16_t RDMA_HCOMM_PRIVATE_DATA_VERSION_HOST = 2U;

// TransportMemoryKey slot 2 metadata layout (like device_urma's UrmaExportDesc):
// keys[TRANS_KEY_DEV_SLOT2 .. TRANS_KEY_DEV_SLOT3-1] accessed via HcommKeyMeta struct
// Writing: auto &meta = HcommKeyMetaAt(key); meta.addr = ...;
// Reading: const auto &meta = HcommKeyMetaAt(key); ... = meta.addr;
struct HcommKeyMeta {
    uint64_t unused{0};  // +0 (reserved)
    uint64_t addr{0};    // +1 peer DVA
    uint64_t size{0};    // +2 peer size
    uint64_t descLen{0}; // +3 HCOMM desc length
    uint64_t gvaBase{0}; // +4 GVA base
};
static_assert(sizeof(HcommKeyMeta) <= KEY_SIZE * sizeof(uint64_t), "HcommKeyMeta must fit in one slot");

inline HcommKeyMeta &HcommKeyMetaAt(TransportMemoryKey &key)
{
    return *reinterpret_cast<HcommKeyMeta *>(&key.keys[TRANS_KEY_DEV_SLOT2]);
}
inline const HcommKeyMeta &HcommKeyMetaAt(const TransportMemoryKey &key)
{
    return *reinterpret_cast<const HcommKeyMeta *>(&key.keys[TRANS_KEY_DEV_SLOT2]);
}
// Guarantee the payload is large enough for the slot-2 metadata (HcommKeyMetaAt reads at TRANS_KEY_DEV_SLOT2).
inline void EnsureHcommKeyMeta(TransportMemoryKey &key)
{
    if (key.keys.size() < TRANS_KEY_DEV_SLOT2 + KEY_SIZE) {
        key.ResizeWords(TRANS_KEY_DEV_SLOT2 + KEY_SIZE);
    }
}

// Fallback positions in other slots (backward compat with older transport layouts)
constexpr uint32_t HCOMM_KEY_LEGACY_ADDR_IDX = TRANS_KEY_DEV_SLOT1 + (KEY_SIZE - 3);
constexpr uint32_t HCOMM_KEY_LEGACY_SIZE_IDX = TRANS_KEY_DEV_SLOT1 + (KEY_SIZE - 2);
constexpr uint32_t HCOMM_KEY_HOST_ADDR_IDX = TRANS_KEY_HOST_SLOT;
constexpr uint32_t HCOMM_KEY_HOST_SIZE_IDX = TRANS_KEY_HOST_SLOT + 1;

struct RdmaHcommPrivateData {
    uint32_t magic{RDMA_HCOMM_PRIVATE_DATA_MAGIC};
    uint16_t version{RDMA_HCOMM_PRIVATE_DATA_VERSION};
    uint16_t payloadLen{0};
    CommProtocol protocol{COMM_PROTOCOL_RESERVED};
    CommAddrType addrType{COMM_ADDR_TYPE_RESERVED};
    uint8_t addrBytes[36]{};
    uint32_t devPhyId{0};
    uint32_t sdid{0};
    // trans 场景专用：本 entity 的类型（0=recvEntity，1=sendEntity），用于两端拼出同一 channel tag
    uint32_t entityKind{0};
    // 本 entity 的唯一实例号（进程启动时生成）：sdid/devPhyId 在两端同号设备上取值相同，IP 也可能重复，
    // 只有它能保证两端拼出的 channel tag 不会把不同实例混为一谈
    uint64_t instanceId{0};
};
static_assert(std::is_trivially_copyable<RdmaHcommPrivateData>::value,
              "RdmaHcommPrivateData must be trivially copyable for byte serialization");

// A5(950) host RoCE 专用私有数据（v2）：v1 基础上 listenPort 语义不同（本端监听端口，对端据此建 channel）。
struct RdmaHcommPrivateDataHost {
    uint32_t magic{RDMA_HCOMM_PRIVATE_DATA_MAGIC};
    uint16_t version{RDMA_HCOMM_PRIVATE_DATA_VERSION_HOST};
    uint16_t payloadLen{0};
    CommProtocol protocol{COMM_PROTOCOL_RESERVED};
    CommAddrType addrType{COMM_ADDR_TYPE_RESERVED};
    uint8_t addrBytes[36]{};
    uint32_t devPhyId{0};
    uint32_t sdid{0};
    uint32_t listenPort{0};
    uint32_t entityKind{0};
    uint64_t instanceId{0};
};
static_assert(std::is_trivially_copyable<RdmaHcommPrivateDataHost>::value,
              "RdmaHcommPrivateDataHost must be trivially copyable for byte serialization");

// v1/v2 归一化后的对端私有信息，供 CreatePeerResources 使用。
struct RdmaHcommPeerPrivateInfo {
    CommAddrType addrType{COMM_ADDR_TYPE_RESERVED};
    uint8_t addrBytes[36]{};
    uint32_t devPhyId{0};
    uint32_t sdid{0};
    uint32_t listenPort{0};
    uint32_t entityKind{0}; // trans 场景：对端 entity 类型（0=recv，1=send）
    uint64_t instanceId{0}; // trans 场景：对端 entity 的唯一实例号
};

struct RemotePeerMemRange {
    uint64_t gvaBase{0};
    uint64_t dva{0};
    uint64_t size{0};
};

struct RemoteRankState {
    ChannelHandle channel{0};
    std::vector<ChannelHandle> channels{};
    std::vector<std::string> channelNames{};
    ThreadHandle thread{0};
    EndpointDesc remoteEndpointDesc{};
    bool hasEndpointDesc{false};

    // Imported peer memory ranges (one entry per exported region).
    std::vector<RemotePeerMemRange> peerMemRanges{};
    // Imported HCOMM descriptors for Unimport on RemoveRanks, keeping the HCOMM endpoint table
    // in sync so a later re-import (after join retry) does not hit "memDesc already imported"
    // (HCCL_E_AGAIN).
    std::vector<std::vector<uint8_t>> importedDescs{};
    std::mutex rankMutex{}; // serialize per-rank WQE submission (multi-thread safety)

    size_t wrPerBatch{0};
    size_t sqDepthUpper{0};

    ChannelHandle ChannelAt(size_t idx) const
    {
        if (!channels.empty()) {
            return channels[idx % channels.size()];
        }
        return channel;
    }
};

struct LocalMemEntry {
    HcommMemHandle handle{nullptr};
    uint64_t addr{0};
    uint64_t size{0};
    uint32_t refCount{0};
};

class DeviceRdmaHcommTransportManager final : public TransportManager {
public:
    DeviceRdmaHcommTransportManager() = default;
    ~DeviceRdmaHcommTransportManager() override;

    Result OpenDevice(const TransportOptions &options) override;
    Result CloseDevice() override;

    Result RegisterMemoryRegion(const TransportMemoryRegion &mr) override;
    Result UnregisterMemoryRegion(uint64_t addr) override;
    bool QueryHasRegistered(uint64_t addr, uint64_t size) override;
    Result QueryMemoryKey(uint64_t addr, TransportMemoryKey &key) override;
    void UpdateMemoryKey(TransportMemoryKey &key, void *addr) override;

    Result Prepare(const HybmTransPrepareOptions &options) override;
    Result ConnectRank(uint32_t rankId) override;
    Result RollbackPendingPrepareResourcesLocked(const std::set<uint32_t> &peerRanks);
    Result RemoveRanks(const std::vector<uint32_t> &removedRanks) override;

    Result UpdateRankOptions(const HybmTransPrepareOptions &options) override;
    const std::string &GetNic() const override;
    const TransportPrivateData GetPrivateData() const override;

    Result ReadRemote(uint32_t rankId, uint64_t lAddr, uint64_t rAddr, uint64_t size) override;
    Result WriteRemote(uint32_t rankId, uint64_t lAddr, uint64_t rAddr, uint64_t size) override;
    Result ReadRemoteAsync(uint32_t rankId, uint64_t lAddr, uint64_t rAddr, uint64_t size) override;
    Result WriteRemoteAsync(uint32_t rankId, uint64_t lAddr, uint64_t rAddr, uint64_t size) override;
    Result Synchronize(uint32_t rankId) override;
    Result ReadRemoteBatchAsync(uint32_t rankId, const CopyDescriptor &descriptor) override;
    Result WriteRemoteBatchAsync(uint32_t rankId, const CopyDescriptor &descriptor) override;

private:
    // ── CompletionContext (per-thread async context, matched to device_urma) ──
    struct PendingTransfer {
        uint32_t rankId{0};
        DeviceTransferBuffers buffers{};
        bool inFlight{false};
    };

    struct CompletionContext {
        void *stream{nullptr}; // per-thread stream
        void *notify{nullptr}; // per-thread notify
        uint32_t notifyId{0};
        uint64_t notifyAddr{0}; // notify record address (for kernel launch args)
        uint64_t notifyLen{0};
        HcommMemHandle notifyHcommHandle{nullptr};
        bool initialized{false};
        std::vector<PendingTransfer> pendingTransfers{};
    };

    struct OpenGeneration {
        uint64_t id{0};
    };

    struct ContextBinding {
        std::weak_ptr<OpenGeneration> owner;
        std::weak_ptr<CompletionContext> ctx;
    };

    struct BatchIoContext {
        CompletionContext *ctx{nullptr};
        RemoteRankState *state{nullptr};
        bool isRead{false};
        uint32_t rankId{0};
        std::vector<uint64_t> local{};
        std::vector<uint64_t> remote{};
        std::vector<uint64_t> counts{};
        std::vector<size_t> laneBegin{};  // 大小 laneCount + 1
        std::vector<size_t> laneCursor{}; // 大小 laneCount
        size_t wrPerBatch{0};
        size_t roundHit{0};
        bool pending[2]{false, false};
    };

    // Endpoint/peer lifecycle
    Result BuildLocalEndpointDesc(EndpointDesc &desc) const;
    Result ResolveRoceChannelConfig();
    void ResolveLocalListenPort();
    void ResolveRegMemTarget(const TransportMemoryRegion &mr, uint64_t &regAddr, CommMemType &memType) const;
    Result ParsePeerPrivateData(uint32_t peerRank, const TransportMemoryKey &privKey,
                                RdmaHcommPeerPrivateInfo &peerData) const;
    void AppendPeerChannels(uint32_t peerRank, std::vector<HcommChannelReadyPeer> &peers) const;
    void CollectReadyChannels(std::vector<HcommChannelReadyPeer> &peers, uint32_t excludeRank) const;
    Result BuildRemoteEndpointDesc(const RdmaHcommPeerPrivateInfo &peerData, EndpointDesc &remoteDesc) const;
    std::string BuildPeerChannelName(uint32_t peerRank, const RdmaHcommPeerPrivateInfo &peerData) const;
    HcommChannelDesc BuildPeerChannelDesc(uint32_t peerRank, const RdmaHcommPeerPrivateInfo &peerData,
                                          const EndpointDesc &remoteDesc, const std::string &channelName) const;
    Result CreatePeerChannelSet(RemoteRankState &state, uint32_t peerRank, HcommChannelDesc chDesc,
                                const std::string &channelNameBase, ThreadHandle threadHandle);
    void DestroyPeerChannels(RemoteRankState &state);
    Result CreatePeerResources(uint32_t peerRank, const RdmaHcommPeerPrivateInfo &peerData);
    Result DestroyPeerResources(uint32_t peerRank);
    Result ImportPeerMems(uint32_t peerRank, const std::vector<TransportMemoryKey> &memKeys);
    Result ExpandRemoteIoSegments(const RemoteRankState &state, uint64_t lGva, uint64_t rGva, uint64_t size,
                                  std::vector<uint64_t> &localVec, std::vector<uint64_t> &remoteVec,
                                  std::vector<uint64_t> &sizeVec) const;
    // 并发 join 时多进程对同一对端 HcommMemImport 会返回 HCCL_E_AGAIN(20)（HCOMM 内部
    // memDescMap/remoteRmaBufferMgr 无锁并发冲突），需重试；其他错误码直接失败。
    int32_t RawMemImportWithRetry(HcommEndpointHandle endpoint, const void *desc, uint32_t descLen, uint32_t peerRank,
                                  HcommCommMem &outMem) const;

    // Data transfer
    Result RemoteIo(uint32_t rankId, uint64_t lAddr, uint64_t rAddr, uint64_t size, bool isRead);
    Result RemoteIoBatch(uint32_t rankId, const CopyDescriptor &descriptor, bool isRead);
    uint64_t ConvertGvaToDva(uint64_t gva) const;
    uint64_t ConvertRemoteGvaToDva(const RemoteRankState &state, uint64_t rGva) const;

    // Kernel loading / launch
    Result LoadDeviceKernel();
    void ReleaseDeviceTransferBuffers(DeviceTransferBuffers &buffers);

    // ── TLS binding & per-thread CompletionContext ──
    static std::vector<ContextBinding> &GetTlsBindings();
    CompletionContext *LookupOrCreateContextLocked();
    CompletionContext *FindCurrentContextLocked() const;
    Result CreateAndPublishContextLocked(std::shared_ptr<CompletionContext> &ctx);
    Result EnsureContextInitLocked(CompletionContext &ctx);

    // ── Transfer staging & per-rank pending management ──
    Result StageAndLaunchTransfer(CompletionContext &ctx, RemoteRankState &state, bool isRead,
                                  const std::vector<uint64_t> &localVec, const std::vector<uint64_t> &remoteVec,
                                  const std::vector<uint64_t> &sizeVec, uint32_t rankId, uint32_t channelIdx = 0,
                                  bool doFence = true, size_t *sqFullAt = nullptr);
    Result SubmitHostRoceBatch(ChannelHandle channel, bool isRead, const std::vector<uint64_t> &localVec,
                               const std::vector<uint64_t> &remoteVec, const std::vector<uint64_t> &sizeVec,
                               uint32_t rankId, size_t *sqFullAt);
    int32_t SubmitOneWr(ChannelHandle channel, bool isRead, uint64_t localAddr, uint64_t remoteAddr, uint64_t size,
                        uint32_t rankId, size_t index, size_t *sqFullAt,
                        std::chrono::steady_clock::time_point deadline);
    Result LaunchBatchKernel(CompletionContext &ctx, RemoteRankState &state, bool isRead,
                             const std::vector<uint64_t> &localVec, const std::vector<uint64_t> &remoteVec,
                             const std::vector<uint64_t> &sizeVec, uint32_t rankId, ChannelHandle channel);

    Result ExpandBatchSegments(const RemoteRankState &state, const CopyDescriptor &descriptor,
                               std::vector<uint64_t> &localVec, std::vector<uint64_t> &remoteVec,
                               std::vector<uint64_t> &counts) const;
    void SplitSegmentsForLanes(size_t laneCount, std::vector<uint64_t> &localVec, std::vector<uint64_t> &remoteVec,
                               std::vector<uint64_t> &counts) const;
    Result RunBatch(BatchIoContext &io, size_t laneCount);
    void AdaptWrPerBatch(RemoteRankState &state, size_t hit, size_t &wrPerBatch) const;
    Result SubmitBatchChunk(BatchIoContext &io, size_t channelIdx, size_t begin, size_t n, bool doFence, size_t &hit);
    Result SubmitLaneChunk(BatchIoContext &io, size_t channelIdx);
    Result RunMultiChannelRound(BatchIoContext &io, size_t group);
    Result FenceChannelGroup(BatchIoContext &io, size_t group);
    void DrainAllChannels(BatchIoContext &io);
    bool HasRemainingLanes(const BatchIoContext &io) const;
    Result BatchSingleChannel(BatchIoContext &io, size_t expanded);
    Result BatchMultiChannel(BatchIoContext &io, size_t expanded);
    static void ExtractRankPending(std::vector<PendingTransfer> &src, uint32_t rankId,
                                   std::vector<PendingTransfer> &dst);
    static void RestoreRankPending(std::vector<PendingTransfer> &src, std::vector<PendingTransfer> &dst);
    static Result SynchronizeContextLocked(void *notify, void *stream, std::vector<PendingTransfer> &pendingTransfers);
    Result SynchronizeRankPendingLocked(CompletionContext &ctx, RemoteRankState &state, uint32_t rankId,
                                        bool hasInFlight);

    mutable std::mutex mutex_;
    bool opened_{false};
    // A5(950) 走主机侧 RoCE（ROCE + HOST 端点 + 主机侧 Nbi 提交，不下发 AICPU 算子），
    // 其它 SoC 保持原有 DEVICE 形态实现（各分支点在 cpp 里以 hostRocePath_ 区分）。
    bool hostRocePath_{false};
    // RoCE channel 的优先级参数：OpenDevice 时解析一次。
    // A5(950/960)：qos 已配置时优先（HCOMM 映射成 sl/tc）；否则用 tc/sl。
    // A2(910B)：HCOMM 忽略 qos，只用 tc/sl。
    uint32_t channelQos_{DEVICE_RDMA_HCOMM_QOS_UNSET};
    uint32_t channelTc_{DEVICE_RDMA_HCOMM_DEFAULT_TC};
    uint32_t channelSl_{DEVICE_RDMA_HCOMM_DEFAULT_SL};
    uint32_t channelNum_{1};
    // trans 场景（双 entity，本地 rank 为 0/1023）两端无法拼出一致的 channel 名，
    // 需要结合 entity 类型（0=recv，1=send）拼 tag。
    hybm_scene scene_{HYBM_SCENE_DEFAULT};
    uint32_t entityKind_{0};
    // 本 entity 的唯一实例号，OpenDevice 时生成一次，随私有数据交换
    uint64_t instanceId_{0};

    uint32_t rankId_{0};
    uint32_t rankCount_{0};
    uint32_t phyDeviceId_{0};
    uint32_t sdid_{0};
    uint32_t serverId_{0};
    uint32_t superPodId_{0};
    EndpointHandle localEndpoint_{nullptr};
    EndpointDesc localEndpointDesc_{};
    // 本端 endpoint 的监听端口（HcommEndpointGetListenPort），host RoCE 形态需交换给对端建 channel
    uint32_t localListenPort_{0};
    std::string localNic_{};

    std::unordered_map<uint32_t, RemoteRankState> remoteRanks_;
    std::unordered_map<uint64_t, LocalMemEntry> localRegistrations_;
    HcommApiWrapper hcommApi_;

    aclrtBinHandle deviceKernelHandle_{nullptr};
    DeviceFuncHandles deviceFuncHandles_{};
    std::mutex deviceKernelMutex_{};

    std::vector<std::shared_ptr<CompletionContext>> registry_{};
    std::shared_ptr<OpenGeneration> openGeneration_{};
};

} // namespace device
} // namespace transport
} // namespace mf
} // namespace ock

#endif
