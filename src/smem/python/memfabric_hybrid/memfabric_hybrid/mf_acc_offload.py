#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import ctypes
from _pymf_acc_offload import offload

sparse_copy_impl = offload.sparse_copy
group_pack_copy_impl = offload.group_pack_copy
kv_exchange_copy_impl = offload.kv_exchange_copy
entry_gather_impl = offload.entry_gather


def empty(sizes, dtype=None, pin_memory=False):
    return _empty(offload, sizes, dtype, pin_memory)


def _empty(allocator, sizes, dtype, pin_memory):
    import torch

    if dtype is None:
        dtype = torch.bfloat16

    numel = 1
    for size in sizes:
        numel *= size
    element_size = numel * torch.tensor([], dtype=dtype).element_size()
    ptr = allocator.malloc(element_size)
    if ptr == 0:
        raise Exception("malloc failed")
    buf = (ctypes.c_int8 * element_size).from_address(ptr)
    buf._offload_owner = allocator
    return torch.frombuffer(buf, dtype=dtype).reshape(sizes)


def sparse_copy(srcPtrs, dstPtrs, lenPtrs, sizePtr, deviceId):
    return sparse_copy_impl(
        srcPtrs.data_ptr(), dstPtrs.data_ptr(), lenPtrs.data_ptr(), sizePtr.data_ptr(), deviceId.index
    )


def group_pack_copy(srcPtrs, dstPtrs, lenPtrs, numLocalExpertPtr, groupList, packedGroupList, deviceId):
    return group_pack_copy_impl(
        srcPtrs.data_ptr(),
        dstPtrs.data_ptr(),
        lenPtrs.data_ptr(),
        numLocalExpertPtr.data_ptr(),
        groupList.data_ptr(),
        packedGroupList.data_ptr(),
        deviceId.index,
    )


def kv_exchange_copy(metaPtr, deviceId):
    return kv_exchange_copy_impl(metaPtr.data_ptr(), deviceId.index)


def _entry_gather_args(dst, ids, count, device):
    import torch

    if any(t.device != device or not t.is_contiguous() for t in (ids, count)):
        raise ValueError("entry_gather metadata must be contiguous tensors on the selected NPU")
    if ids.dtype != torch.int64 or count.dtype != torch.int32 or ids.numel() == 0 or count.numel() != 1:
        raise ValueError("entry_gather requires nonempty int64 ids and one int32 count element")
    if hasattr(dst, "data_ptr") and (dst.device != device or not dst.is_contiguous()):
        raise ValueError("entry_gather output must be contiguous on the selected NPU")
    dst_addr = dst.data_ptr() if hasattr(dst, "data_ptr") else int(dst)
    return (
        dst_addr,
        ids.data_ptr(),
        count.data_ptr(),
        device.index,
    )


def entry_gather(dst, ids, count, deviceId):
    return entry_gather_impl(*_entry_gather_args(dst, ids, count, deviceId))


class Offload(offload._Offload):
    OffloadConfig = offload.OffloadConfig
    Scene = offload.Scene
    Executor = offload.Executor
    OFFLOAD_FLAG_GIANT_PAGE = offload.OFFLOAD_FLAG_GIANT_PAGE
    OFFLOAD_FLAG_HOST_SHM = offload.OFFLOAD_FLAG_HOST_SHM

    def empty(self, sizes, dtype=None, pin_memory=False):
        return _empty(self, sizes, dtype, pin_memory)

    def sparse_copy(self, srcPtrs, dstPtrs, lenPtrs, sizePtr, deviceId):
        return super().sparse_copy(
            srcPtrs.data_ptr(), dstPtrs.data_ptr(), lenPtrs.data_ptr(), sizePtr.data_ptr(), deviceId.index
        )

    def group_pack_copy(self, srcPtrs, dstPtrs, lenPtrs, numLocalExpertPtr, groupList, packedGroupList, deviceId):
        return super().group_pack_copy(
            srcPtrs.data_ptr(),
            dstPtrs.data_ptr(),
            lenPtrs.data_ptr(),
            numLocalExpertPtr.data_ptr(),
            groupList.data_ptr(),
            packedGroupList.data_ptr(),
            deviceId.index,
        )

    def kv_exchange_copy(self, metaPtr, deviceId):
        return super().kv_exchange_copy(metaPtr.data_ptr(), deviceId.index)

    def entry_gather(self, dst, ids, count, deviceId):
        return super().entry_gather(*_entry_gather_args(dst, ids, count, deviceId))
