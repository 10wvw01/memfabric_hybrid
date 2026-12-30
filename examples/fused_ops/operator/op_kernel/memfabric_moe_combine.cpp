#include "memfabric_moe_combine_tiling.h"
#include "memfabric_matmul_all_reduce_pipeline.h"

namespace memfabric_fused_ops {
namespace {
using Data = MemfabricMoeCombineTilingData;
constexpr uint32_t kLocalRows = kMaxRows / kCores;
constexpr uint32_t kReadAhead = 2;
constexpr uint32_t kInitialPolls = 512;
constexpr uint32_t kRetryRows = 4;

// 每个包只有一个核发起 GET。第 p 个包由核 7-p 负责，任意时刻每核最多有一个包在等待对端。
class CombineTransfer {
public:
    __aicore__ inline void Init(const Data &td, GM_ADDR y)
    {
        core_ = GetBlockIdx();
        auto pool = reinterpret_cast<__gm__ uint8_t *>(td.gva);
        auto own = pool + td.symm * td.rank;
        peer_ = pool + td.symm * (1 - td.rank);
        const auto epoch = next_epoch(own + kTailEpoch + core_ * kFlagSlotBytes);
        wait_ = {own, reinterpret_cast<__gm__ uint8_t *>(td.status), epoch, td.waitWindows, true};
        ctx_ = smem_shm_sdma_ctx(pool);
        // 必须等两端都进入下一轮后才能复用同一侧的发送区。所有 GET 在 kernel 返回前完成。
        bank_ = kTailBase + (epoch & 1) * kDataBytes;
        flag_ = kTailFlag + ((epoch & 1) * kCores + core_) * kFlagSlotBytes;
        y_ = y;
        pending_ = false;
        issued_ = false;
    }

    __aicore__ inline GM_ADDR Source() const
    {
        return wait_.own + bank_;
    }

    __aicore__ inline void Publish(uint32_t p, uint32_t first, uint32_t end, bool defer)
    {
        const uint64_t stamp = wait_.epoch * kCores + p + 1;
        auto progress = wait_.own + kTailProgress;
        if (core_ + p + 1 != kCores) {
            publish(progress + core_ * kFlagSlotBytes, stamp);
            return;
        }
        for (uint32_t other = 0; other < kCores; ++other) {
            if (other == core_)
                continue;
            wait_value(progress + other * kFlagSlotBytes, SMEM_SHM_CMP_GE, stamp, wait_,
                       ProtocolError::SchedLoopTimeout);
        }
        auto mark = reinterpret_cast<__gm__ uint64_t *>(peer_ + flag_);
        check(smem_shm_sdma_signal_set_nbi_at(ctx_, mark, wait_.epoch), wait_.status, ProtocolError::SignalMarkFail);
        offset_ = first * kRowBytes;
        bytes_ = (end - first) * kRowBytes;
        pending_ = true;
        // 短暂轮询比固定推迟到下一批行更及时，迟到的包留到计算下一包时重试。
        if (defer) {
            for (uint32_t i = 0; i < kInitialPolls && pending_; ++i)
                TryGet(false);
        } else {
            TryGet(true);
        }
    }

    __aicore__ inline void TryGet(bool drain)
    {
        if (!pending_)
            return;
        auto addr = wait_.own + flag_;
        if (drain) {
            wait_value(addr, SMEM_SHM_CMP_EQ, wait_.epoch, wait_, ProtocolError::GdoneWaitTimeout);
        } else if (!smem_shm_signal_test(reinterpret_cast<__gm__ uint64_t *>(addr), SMEM_SHM_CMP_EQ, wait_.epoch)) {
            return;
        }
        check(get_packet(ctx_, peer_ + bank_ + offset_, y_ + offset_, bytes_, true), wait_.status,
              ProtocolError::SignalDataFail);
        pending_ = false;
        issued_ = true;
    }

    __aicore__ inline void Finish()
    {
        TryGet(true);
        if (issued_)
            check(smem_shm_sdma_quiet_at(ctx_), wait_.status, ProtocolError::QuietFail);
        PipeBarrier<PIPE_ALL>();
    }

private:
    uint32_t core_, offset_, bytes_;
    uint64_t flag_, bank_;
    GM_ADDR peer_;
    GM_ADDR y_;
    bool pending_, issued_;
    WaitContext wait_;
    smem_shm_sdma_ctx_t ctx_;
};

class CombineRows {
public:
    __aicore__ inline void Init(TPipe &pipe, GM_ADDR down, GM_ADDR shared, GM_ADDR gate, GM_ADDR inverse, GM_ADDR probs,
                                GM_ADDR y)
    {
        pipe.InitBuffer(input_, kReadAhead + 1, (kTopK + 1) * kWidth * sizeof(half));
        pipe.InitBuffer(output_, 2, kWidth * sizeof(half));
        pipe.InitBuffer(calc_, kWidth * (sizeof(float) + sizeof(half)));
        pipe.InitBuffer(meta_, kLocalRows * kTopK * (sizeof(int32_t) + sizeof(half)));
        index_ = meta_.Get<int32_t>();
        weight_ = meta_.Get<half>()[kLocalRows * kTopK * 2];
        down_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(down));
        shared_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(shared));
        flush(gate);
        gate_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gate));
        inverse_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(inverse));
        probs_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(probs));
        out_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y));
    }

    __aicore__ inline void Run(const Data &td, GM_ADDR y)
    {
        if (td.mode == kLocalOnly) {
            Produce<false>(0, td.rows, td.expertRows);
            PipeBarrier<PIPE_ALL>();
            return;
        }
        transfer_.Init(td, y);
        send_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(transfer_.Source()));
        for (uint32_t p = 0; p < td.parts; ++p) {
            auto first = CombineBoundary(p, td.parts, td.rows, td.layout);
            auto end = CombineBoundary(p + 1, td.parts, td.rows, td.layout);
            Produce<true>(first, end, td.expertRows);
            // MTE3 同时写本地累加目标和对端读取的副本，二者都完成后才允许发 READY。
            PipeBarrier<PIPE_ALL>();
            flush(transfer_.Source() + first * kRowBytes);
            if (td.mode != kAfterCompute)
                transfer_.Publish(p, first, end, td.mode == kReadyGet);
        }
        if (td.mode == kAfterCompute) {
            for (uint32_t p = 0; p < td.parts; ++p) {
                auto first = CombineBoundary(p, td.parts, td.rows, td.layout);
                auto end = CombineBoundary(p + 1, td.parts, td.rows, td.layout);
                transfer_.Publish(p, first, end, false);
            }
        }
        transfer_.Finish();
    }

private:
    template<bool communicate>
    __aicore__ inline void Produce(uint32_t first, uint32_t end, uint32_t expertRows)
    {
        // 每两行共有 16 个 FP16 权重，按 32 B 对齐读取，不需要在张量尾部补零。
        const uint32_t core = GetBlockIdx();
        const uint32_t start = CombineCoreBoundary(first, end, core);
        const uint32_t count = CombineCoreBoundary(first, end, core + 1) - start;
        if (count == 0)
            return;
        DataCopy(index_, inverse_[start * kTopK], count * kTopK);
        DataCopy(weight_, probs_[start * kTopK], count * kTopK);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0; i < kReadAhead && i < count; ++i)
            Load(i, start, expertRows);
        for (uint32_t i = 0; i < count; ++i) {
            if (i + kReadAhead < count)
                Load(i + kReadAhead, start, expertRows);
            Combine<communicate>(i, start + i);
            if constexpr (communicate) {
                if ((i + 1) % kRetryRows == 0)
                    transfer_.TryGet(false);
            }
        }
    }

    __aicore__ inline void Load(uint32_t i, uint32_t start, uint32_t expertRows)
    {
        auto src = input_.AllocTensor<half>();
#pragma unroll
        for (uint32_t j = 0; j < kTopK; ++j) {
            const int32_t raw = index_.GetValue(i * kTopK + j);
            const uint32_t idx = raw < 0 ? 0U - static_cast<uint32_t>(raw) : static_cast<uint32_t>(raw);
            // 无效索引不能越界访问。掩码位置的权重为零，后续跳过该行。
            DataCopy(src[j * kWidth], down_[(idx < expertRows ? idx : 0) * kWidth], kWidth);
        }
        DataCopy(src[kTopK * kWidth], shared_[(start + i) * kWidth], kWidth);
        input_.EnQue(src);
    }

    template<bool communicate>
    __aicore__ inline void Combine(uint32_t i, uint32_t row)
    {
        auto src = input_.DeQue<half>();
        auto sum = calc_.Get<float>();
        auto routed = calc_.Get<half>()[2 * kWidth];
        auto result = output_.AllocTensor<half>();
        Duplicate(sum, 0.0f, kWidth);
        Muls(result, src[kTopK * kWidth], gate_.GetValue(row), kWidth);
        PipeBarrier<PIPE_V>();
        // 保留原算子按 top-k 顺序进行的 FP32 累加，之后才将路由专家输出舍入到 FP16。
        AscendCUtils::SetMask<float>(64);
#pragma unroll
        for (uint32_t j = 0; j < kTopK; ++j) {
            const half prob = weight_.GetValue(i * kTopK + j);
            if (static_cast<float>(prob) != 0.0f) {
                Axpy<float, half, false>(sum, src[j * kWidth], prob, 64, kWidth / 64, {1, 1, 8, 4});
                PipeBarrier<PIPE_V>();
            }
        }
        ResetMask();
        Cast(routed, sum, RoundMode::CAST_NONE, kWidth);
        PipeBarrier<PIPE_V>();
        Add(result, routed, result, kWidth);
        output_.EnQue(result);
        input_.FreeTensor(src);
        result = output_.DeQue<half>();
        DataCopy(out_[row * kWidth], result, kWidth);
        if constexpr (communicate)
            DataCopy(send_[row * kWidth], result, kWidth);
        output_.FreeTensor(result);
    }

    CombineTransfer transfer_;
    TQue<TPosition::VECIN, kReadAhead + 1> input_;
    TQue<TPosition::VECOUT, 2> output_;
    TBuf<TPosition::VECCALC> calc_, meta_;
    GlobalTensor<half> down_, shared_, gate_, probs_, out_, send_;
    GlobalTensor<int32_t> inverse_;
    LocalTensor<int32_t> index_;
    LocalTensor<half> weight_;
};
} // namespace
} // namespace memfabric_fused_ops

extern "C" __global__ __aicore__ void memfabric_moe_combine(GM_ADDR down, GM_ADDR shared, GM_ADDR gate, GM_ADDR inverse,
                                                            GM_ADDR probs, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AICORE);
    REGISTER_TILING_DEFAULT(MemfabricMoeCombineTilingData);
    GET_TILING_DATA(td, tiling);
#ifdef __DAV_CUBE__
    AscendC::TPipe pipe;
    memfabric_fused_ops::CombineRows op;
    op.Init(pipe, down, shared, gate, inverse, probs, y);
    op.Run(td, y);
#endif
}
