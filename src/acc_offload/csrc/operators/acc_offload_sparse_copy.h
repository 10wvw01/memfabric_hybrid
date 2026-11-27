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

#ifndef ACC_OFFLOAD_SPARSE_COPY_H
#define ACC_OFFLOAD_SPARSE_COPY_H

#include "kernel_operator.h"

#define HYBM_AICORE_KERNEL __attribute__((always_inline)) __aicore__ __inline__

constexpr int64_t UB_ONCE_SIZE = 176 * 1024;

template<typename T>
class OffloadMoeSparseCopyKernel {
public:
    HYBM_AICORE_KERNEL OffloadMoeSparseCopyKernel() {}

    HYBM_AICORE_KERNEL void Init(AscendC::TPipe *pipe, GM_ADDR inputs, GM_ADDR outputs, GM_ADDR lens, GM_ADDR size)
    {
        pipe_ = pipe;
        aivNum_ = AscendC::GetBlockNum();
        aivIndex_ = AscendC::GetBlockIdx();
        size_ = *(reinterpret_cast<__gm__ uint32_t *>(size));
        inputs_ = reinterpret_cast<__gm__ uint64_t *>(inputs);
        outputs_ = reinterpret_cast<__gm__ uint64_t *>(outputs);
        lens_ = reinterpret_cast<__gm__ uint32_t *>(lens);
        pipe_->InitBuffer(bindQueue_, 1, UB_ONCE_SIZE);
    }

    HYBM_AICORE_KERNEL void Process()
    {
        uint64_t totalBytes = 0;
        for (uint32_t i = 0; i < size_; i++) {
            totalBytes += static_cast<uint64_t>(lens_[i]) * sizeof(T);
        }
        uint64_t base = totalBytes / aivNum_;
        uint64_t rem = totalBytes % aivNum_;
        uint64_t sliceBytes = base + (aivIndex_ < rem ? 1 : 0);
        if (sliceBytes == 0) {
            return;
        }
        uint64_t startByte = aivIndex_ * base + (aivIndex_ < rem ? aivIndex_ : rem);
        uint64_t endByte = startByte + sliceBytes;

        uint64_t curByte = 0;
        for (uint32_t i = 0; i < size_; i++) {
            uint64_t entryBytes = static_cast<uint64_t>(lens_[i]) * sizeof(T);
            uint64_t entryEnd = curByte + entryBytes;
            if (entryEnd > startByte && curByte < endByte) {
                uint64_t ovStart = (curByte > startByte) ? curByte : startByte;
                uint64_t ovEnd = (entryEnd < endByte) ? entryEnd : endByte;
                uint32_t offsetElems = static_cast<uint32_t>(ovStart - curByte) / sizeof(T);
                uint32_t copyElems = static_cast<uint32_t>(ovEnd - ovStart) / sizeof(T);
                auto inputPtr = reinterpret_cast<__gm__ T *>(inputs_[i]);
                auto outputPtr = reinterpret_cast<__gm__ T *>(outputs_[i]);
                inputGm_.SetGlobalBuffer(inputPtr, lens_[i]);
                outputGm_.SetGlobalBuffer(outputPtr, lens_[i]);
                CpGM2GM(copyElems, offsetElems);
            }
            curByte = entryEnd;
            if (curByte >= endByte) {
                break;
            }
        }
    }

private:
    HYBM_AICORE_KERNEL void CpGM2GM(uint32_t lenElems, uint32_t offsetElems)
    {
        uint32_t leftBytes = lenElems * sizeof(T);
        uint32_t times = 0;
        uint32_t preCopyNum = UB_ONCE_SIZE / sizeof(T);
        AscendC::DataCopyPadExtParams<T> padParams;
        while (leftBytes > 0) {
            uint32_t curCopyBytes = (leftBytes > UB_ONCE_SIZE) ? UB_ONCE_SIZE : leftBytes;
            AscendC::LocalTensor<T> local = bindQueue_.AllocTensor<T>();
            AscendC::DataCopyExtParams dataCopyParams(1, curCopyBytes, 0, 0, 0);
            AscendC::DataCopyPad(local, inputGm_[offsetElems + times * preCopyNum], dataCopyParams, padParams);
            bindQueue_.EnQue(local);
            local = bindQueue_.DeQue<T>();
            AscendC::DataCopyPad(outputGm_[offsetElems + times * preCopyNum], local, dataCopyParams);
            bindQueue_.FreeTensor(local);
            leftBytes = (leftBytes > UB_ONCE_SIZE) ? leftBytes - UB_ONCE_SIZE : 0;
            times++;
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    AscendC::TPipe *pipe_;
    AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, 1> bindQueue_;
    AscendC::GlobalTensor<T> inputGm_;
    AscendC::GlobalTensor<T> outputGm_;
    uint32_t aivNum_;
    uint32_t aivIndex_;
    uint32_t size_;
    __gm__ uint64_t *inputs_;
    __gm__ uint64_t *outputs_;
    __gm__ uint32_t *lens_;
};

template<typename T>
class OffloadKVSparseCopyKernel {
public:
    HYBM_AICORE_KERNEL OffloadKVSparseCopyKernel() {}

    HYBM_AICORE_KERNEL void Init(AscendC::TPipe *pipe, GM_ADDR inputs, GM_ADDR outputs, GM_ADDR lens, GM_ADDR size)
    {
        aivNum_ = AscendC::GetBlockNum();
        aivIndex_ = AscendC::GetBlockIdx();

        size_ = *(reinterpret_cast<__gm__ uint32_t *>(size));
        inputs_ = reinterpret_cast<__gm__ uint64_t *>(inputs);
        outputs_ = reinterpret_cast<__gm__ uint64_t *>(outputs);
        lens_ = reinterpret_cast<__gm__ uint32_t *>(lens);

        pipe->InitBuffer(bindQueue_, BUFFER_COUNT, SLOT_BYTES);
    }

    HYBM_AICORE_KERNEL void Process()
    {
        uint32_t pairs = size_ / 2;
        uint32_t pairsPerCore = (pairs + aivNum_ - 1) / aivNum_;
        uint32_t begin = aivIndex_ * pairsPerCore;
        uint32_t end = begin + pairsPerCore < pairs ? begin + pairsPerCore : pairs;
        for (uint32_t i = begin; i < end;) {
            auto k = LoadEntry(i);
            auto v = LoadEntry(i + pairs);
            uint16_t rows = BatchRows(i, end, pairs, k, v);
            CopyPair(k, v, rows);
            i += rows;
        }
        if ((size_ & 1) && aivIndex_ == 0) {
            CopyPair(LoadEntry(size_ - 1), {}, 1);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    struct Entry {
        uint64_t src;
        uint64_t dst;
        uint32_t remaining;
        uint32_t srcGap = 0;
        uint32_t dstGap = 0;

        HYBM_AICORE_KERNEL bool SetStrides(const Entry &next)
        {
            uint64_t bytes = static_cast<uint64_t>(remaining) * sizeof(T);
            uint64_t readGap = next.src - src - bytes;
            uint64_t writeGap = next.dst - dst - bytes;
            if (next.remaining != remaining || readGap > UINT32_MAX || writeGap > UINT32_MAX) {
                return false;
            }
            srcGap = static_cast<uint32_t>(readGap);
            dstGap = static_cast<uint32_t>(writeGap);
            return true;
        }

        HYBM_AICORE_KERNEL bool MatchesRow(const Entry &next, uint32_t row) const
        {
            uint64_t bytes = static_cast<uint64_t>(remaining) * sizeof(T);
            return next.remaining == remaining && next.src == src + row * (bytes + srcGap) &&
                   next.dst == dst + row * (bytes + dstGap);
        }

        HYBM_AICORE_KERNEL void Advance(uint32_t count)
        {
            src += count * sizeof(T);
            dst += count * sizeof(T);
            remaining -= count;
        }
    };

    HYBM_AICORE_KERNEL Entry LoadEntry(uint32_t index)
    {
        return {inputs_[index], outputs_[index], lens_[index]};
    }

    HYBM_AICORE_KERNEL static uint64_t AlignedElements(uint32_t count)
    {
        constexpr uint32_t elementsPerBlock = BLOCK_BYTES / sizeof(T);
        return (static_cast<uint64_t>(count) + elementsPerBlock - 1) / elementsPerBlock * elementsPerBlock;
    }

    HYBM_AICORE_KERNEL uint16_t BatchRows(uint32_t i, uint32_t end, uint32_t pairs, Entry &k, Entry &v)
    {
        if (end - i < 2 || !k.remaining || !v.remaining) {
            return 1;
        }
        uint64_t rowBytes = (AlignedElements(k.remaining) + AlignedElements(v.remaining)) * sizeof(T);
        uint32_t limit = SLOT_BYTES / rowBytes;
        if (limit < 2 || !k.SetStrides(LoadEntry(i + 1)) || !v.SetStrides(LoadEntry(i + pairs + 1))) {
            return 1;
        }
        uint16_t rows = 2;
        while (rows < limit && rows < end - i && k.MatchesRow(LoadEntry(i + rows), rows) &&
               v.MatchesRow(LoadEntry(i + pairs + rows), rows)) {
            ++rows;
        }
        return rows;
    }

    HYBM_AICORE_KERNEL void CopyPair(Entry k, Entry v, uint16_t rows)
    {
        while (k.remaining || v.remaining) {
            auto local = bindQueue_.AllocTensor<T>();
            uint32_t capacity = local.GetSize();
            uint32_t kCount = k.remaining < capacity ? k.remaining : capacity;
            uint32_t vOffset = AlignedElements(kCount) * rows;
            uint32_t vCount = v.remaining < capacity - vOffset ? v.remaining : capacity - vOffset;
            bool packed = vOffset == kCount && kCount && vCount;
            bool readTogether = packed && k.src + kCount * sizeof(T) == v.src;
            bool writeTogether = packed && k.dst + kCount * sizeof(T) == v.dst;

            if (kCount) {
                CopyIn(local, k, rows, readTogether ? kCount + vCount : kCount);
            }
            if (vCount && !readTogether) {
                CopyIn(local[vOffset], v, rows, vCount);
            }
            bindQueue_.EnQue(local);
            local = bindQueue_.DeQue<T>();
            if (kCount) {
                CopyOut(local, k, rows, writeTogether ? kCount + vCount : kCount);
            }
            if (vCount && !writeTogether) {
                CopyOut(local[vOffset], v, rows, vCount);
            }
            bindQueue_.FreeTensor(local);
            k.Advance(kCount);
            v.Advance(vCount);
        }
    }

    HYBM_AICORE_KERNEL void CopyIn(AscendC::LocalTensor<T> local, const Entry &entry, uint16_t rows, uint32_t count)
    {
        AscendC::GlobalTensor<T> input;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(entry.src));
        AscendC::DataCopyExtParams params(rows, count * sizeof(T), entry.srcGap, 0, 0);
        AscendC::DataCopyPadExtParams<T> pad{};
        AscendC::DataCopyPad(local, input, params, pad);
    }

    HYBM_AICORE_KERNEL void CopyOut(AscendC::LocalTensor<T> local, const Entry &entry, uint16_t rows, uint32_t count)
    {
        AscendC::GlobalTensor<T> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(entry.dst));
        AscendC::DataCopyExtParams params(rows, count * sizeof(T), 0, entry.dstGap, 0);
        AscendC::DataCopyPad(output, local, params);
    }

private:
    static constexpr uint32_t BUFFER_COUNT = 2;
    static constexpr uint32_t SLOT_BYTES = UB_ONCE_SIZE / BUFFER_COUNT;
    static constexpr uint32_t BLOCK_BYTES = 32;
    static constexpr uint16_t MAX_DMA_ROWS = 4095;
    static_assert(SLOT_BYTES / (2 * BLOCK_BYTES) <= MAX_DMA_ROWS, "K/V rows in one UB slot must fit one DMA batch");
    AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, BUFFER_COUNT> bindQueue_;
    uint32_t aivIndex_;
    uint32_t aivNum_;
    uint32_t size_;
    __gm__ uint64_t *inputs_;
    __gm__ uint64_t *outputs_;
    __gm__ uint32_t *lens_;
};

template<typename T>
class OffloadSparseCopyKernel {
public:
    HYBM_AICORE_KERNEL OffloadSparseCopyKernel() {}

    HYBM_AICORE_KERNEL void Init(AscendC::TPipe *pipe, GM_ADDR inputs, GM_ADDR outputs, GM_ADDR lens, GM_ADDR size)
    {
        aivNum_ = AscendC::GetBlockNum();
        size_ = *(reinterpret_cast<__gm__ uint32_t *>(size));
        if (size_ >= aivNum_) {
            kvCopy_.Init(pipe, inputs, outputs, lens, size);
        } else {
            moeCopy_.Init(pipe, inputs, outputs, lens, size);
        }
    }

    HYBM_AICORE_KERNEL void Process()
    {
        if (size_ >= aivNum_) {
            kvCopy_.Process();
        } else {
            moeCopy_.Process();
        }
    }

private:
    uint32_t size_;
    uint32_t aivNum_;
    OffloadKVSparseCopyKernel<T> kvCopy_;
    OffloadMoeSparseCopyKernel<T> moeCopy_;
};

#endif // ACC_OFFLOAD_SPARSE_COPY_H
