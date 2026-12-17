#pragma once
#include "smem_mm_iar_310p3_transport.h"

namespace iar310p3_kernel {
class Roles {
public:
    __aicore__ void Init(TPipe& pipe, const SmemMmIar310p3TilingData& td, GM_ADDR y, uint32_t core)
    {
        this->core = core;
        dst = y;
        rank = td.rank;
        epoch = td.epoch;
        rows = td.rows;
        groups = (rows + kSubRows - 1) / kSubRows;
        auto pool = reinterpret_cast<__gm__ uint8_t*>(td.gva);
        work = pool + td.symm * rank;
        peer = pool + td.symm * (1 - rank);
        status = reinterpret_cast<__gm__ uint8_t*>(td.statusPtr);
        res = smem_shm_sdma_reserved(pool);
        if (core == 0) pipe.InitBuffer(flags, kGroupSeatsBytes);
        if (IsCopy()) pipe.InitBuffer(flags, kFlagSlotBytes);
        if (IsCopy()) pipe.InitBuffer(copy, 2 * kCopyBytes);
        if (core == 0) {
            auto ub = flags.Get<int64_t>();
            ub.SetValue(0, epoch);
            GlobalTensor<int64_t> gm;
            gm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(work + kCtrlOff), kFlagSlotQwords);
            DataCopy(gm, ub, kFlagSlotQwords);
            PipeBarrier<PIPE_ALL>();
        }
        if (core == 5) {
            for (uint32_t i = 0; i < groups; ++i) expected += 2 * Packets(i) + 3;
        }
    }

    __aicore__ bool Step()
    {
        if (core == 0) return Submit();
        if (IsCopy()) return CopyOut();
        if (core == 5) return Consume();
        return false;
    }

    __aicore__ void Finish()
    {
        uint32_t idle = 0;
        while (!Done()) {
            if (Step()) idle = 0;
            else check(++idle < kPollBudget, status, ProtocolError::SchedLoopTimeout);
        }
        if (core == 0) check(smem_shm_sdma_quiet_at(res), status, ProtocolError::QuietFail);
    }

private:
    static constexpr uint64_t kBytes = uint64_t{kSubRows} * kRowBytes;
    static constexpr uint32_t kCopyBytes = 16 * 1024;
    __aicore__ bool IsCopy() const { return core >= 1 && core <= 4; }
    __aicore__ bool Done() const
    {
        if (core == 0) return c == groups;
        if (IsCopy()) return outGroup == groups;
        return core != 5 || consumed == expected;
    }
    __aicore__ uint32_t Packets(uint32_t g) const
    {
        return (sub_bytes_of(rows, kBytes, g) / 2 + kPacket - 1) / kPacket;
    }
    __aicore__ bool Room(uint32_t n) const
    {
        const auto tail = SdmaReadCell(res, SMEM_SHM_SDMA_RS_REQ_TAIL);
        const auto head = SdmaReadCell(res, SMEM_SHM_SDMA_RS_REQ_HEAD);
        return tail - head <= SMEM_SHM_SDMA_RS_REQ_SLOTS - n;
    }
    __aicore__ bool Submit()
    {
        bool progress = false;
        auto poll = flags.Get<int64_t>();
        if (a < groups && Room(1) && probe_seats(poll, work + kSeatsOff, a, 0, kCores, epoch) == kCores) {
            check(smem_shm_sdma_signal_at(res, work + kCtrlOff,
                peer + kReadyOff + kSeatUpOff + uint64_t{a} * kFlagSlotBytes,
                8, device_tag(SEATUP, epoch, a, 0)), status, ProtocolError::SignalMarkFail);
            ++a;
            progress = true;
        }
        if (b < a && Room(Packets(b) + 1) &&
            probe_flag(poll, work + kReadyOff + kSeatUpOff + uint64_t{b} * kFlagSlotBytes, epoch)) {
            issue_reduce_leg(res, work, peer, status, b, kBytes, sub_bytes_of(rows, kBytes, b), kPacket, rank, epoch);
            ++b;
            progress = true;
        }
        if (c < b && Room(Packets(c) + 1) &&
            probe_flag(poll, work + kPeerRdyOff + uint64_t{c} * kFlagSlotBytes, epoch)) {
            issue_gather_leg(res, work, peer, status, c, kBytes, sub_bytes_of(rows, kBytes, c), kPacket, rank, epoch);
            ++c;
            progress = true;
        }
        return progress;
    }
    __aicore__ bool CopyOut()
    {
        auto poll = flags.Get<int64_t>();
        if (outGroup == groups || (outOffset == 0 && !probe_flag(poll,
            work + kReadyOff + uint64_t{outGroup} * kFlagSlotBytes, epoch))) return false;
        const auto len = sub_bytes_of(rows, kBytes, outGroup) / 4;
        const auto offset = outGroup * kBytes + (core - 1) * len + outOffset;
        GlobalTensor<float16_t> src, to;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>(work + offset), kCopyBytes / 2);
        to.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>(dst + offset), kCopyBytes / 2);
        auto input = copy.Get<float16_t>();
        auto output = input[kCopyBytes / 2];
        DataCopy(input, src, kCopyBytes / 2);
        PipeBarrier<PIPE_ALL>();
        Adds(output, input, static_cast<float16_t>(0), kCopyBytes / 2);
        PipeBarrier<PIPE_ALL>();
        DataCopy(to, output, kCopyBytes / 2);
        PipeBarrier<PIPE_ALL>();
        outOffset += kCopyBytes;
        if (outOffset == len) { ++outGroup; outOffset = 0; }
        return true;
    }
    __aicore__ bool Consume()
    {
        bool progress = false;
        for (uint32_t i = 0; i < 8 && consumed < expected; ++i) {
            const auto head = SdmaReadCell(res, SMEM_SHM_SDMA_RS_ARR_HEAD);
            const auto slot = head % SMEM_SHM_SDMA_RS_ARR_SLOTS;
            const auto stamp = SdmaReadCell(res, SMEM_SHM_SDMA_RS_ARR_STAMP + slot * 8);
            check(stamp <= head + 1, status, ProtocolError::MailStatusNotOk);
            if (stamp != head + 1) break;
            uint64_t seq{}, dstAddr{}, len{}, tag{};
            SdmaReadMail(res + SMEM_SHM_SDMA_RS_ARR_MAIL + slot * 32, &seq, &dstAddr, &len, &tag);
            check(seq == head + 1, status, ProtocolError::MailStatusNotOk);
            SdmaWriteCell(res, SMEM_SHM_SDMA_RS_ARR_HEAD, head + 1);
            ++consumed;
            progress = true;
        }
        return progress;
    }
    __gm__ uint8_t *work{}, *peer{}, *res{}, *status{}, *dst{};
    TBuf<TPosition::VECCALC> flags, copy;
    uint32_t core{}, rank{}, epoch{}, rows{}, groups{}, a{}, b{}, c{};
    uint32_t outGroup{}, outOffset{}, expected{}, consumed{};
};
}
