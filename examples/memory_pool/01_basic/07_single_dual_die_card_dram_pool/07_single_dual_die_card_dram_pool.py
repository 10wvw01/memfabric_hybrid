#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright: (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""310P Duo 单卡双 die 2-rank DRAM(HOST_SHM)池示例(需 memfabric_hybrid wheel)

跨 rank 8MB 逐字校验(mismatch=0): H2GH 写对端 -> GH2H 读回本校验。
DRAM 池走 HOST_SHM(同节点共享内存, 纯 POSIX 链路); HOST_SHM 要求纯 DRAM
池且禁与其他 opType 混用, 须为独立 entity。
HBM 池场景(host 侧 H2G/G2H/G2G + device 侧 L2G/G2L)见 08 号示例。
"""

import os
import multiprocessing as mp

import torch

import memfabric_hybrid as mf
from memfabric_hybrid import bm

STORE_URL = "tcp://127.0.0.1:8576"
WORLD_SIZE = 2
RANK_DEV = {0: 0, 1: 1}  # rank0=dev0, rank1=dev1(同卡 die 对)
DRAM_POOL_SIZE = 32 * 1024 * 1024
TEST_LEN = 8 * 1024 * 1024
JOIN_TIMEOUT = 120  # 秒, 对齐 BmConfig 默认 init_timeout
TAG_DRAM = 0xA55A5AA500000000


def _rank_main(rank: int, joined: mp.Barrier, written: mp.Barrier):
    dev = RANK_DEV[rank]
    mf.initialize()
    cfg = bm.BmConfig()
    cfg.auto_ranking = False
    cfg.rank_id = rank
    cfg.start_store = rank == 0
    bm.initialize(STORE_URL, WORLD_SIZE, dev, cfg)

    # DRAM 池: HOST_SHM(同节点共享内存, 纯 POSIX 链路, 须为纯 DRAM 池)
    dram = bm.create2(
        id=0,
        local_dram_size=DRAM_POOL_SIZE,
        max_dram_size=DRAM_POOL_SIZE,
        local_hbm_size=0,
        max_hbm_size=0,
        data_op_type=bm.BmDataOpType.HOST_SHM,
    )
    assert dram.join() == 0, "DRAM join failed"
    own_dram = dram.peer_rank_ptr(rank, bm.BmMemType.HOST)
    peer_dram = dram.peer_rank_ptr(1 - rank, bm.BmMemType.HOST)

    # join 为动态成员语义: 先 join 者需等后 join 者完成 join 且增量导入生效后,
    # 对端池地址才在本端 allocatedMap_ 中(否则 copy_data 方向校验失败)
    joined.wait(timeout=JOIN_TIMEOUT)
    _phase_check(dram, own_dram, peer_dram, TAG_DRAM, rank, written)

    dram.destroy()
    bm.uninitialize(dev)
    mf.uninitialize()
    print(f"[rank{rank}] 07_single_dual_die_card_dram_pool phase ok")


def _phase_check(handle, own_gva, peer_gva, tag, rank, written):
    """跨 rank 写对端 + 读回本校验(H2GH -> GH2H)

    copy_data 的 src/dst 均为整型地址(池 GVA 或 host 指针), host 侧缓冲
    用 torch tensor 提供连续内存并取 data_ptr()(对齐 01 号示例惯例)。
    """
    n_words = TEST_LEN // 8
    src = torch.arange(n_words, dtype=torch.int64) + (tag + rank * 0x10000)
    dst = torch.empty(n_words, dtype=torch.int64)
    # 写对端池内存
    assert handle.copy_data(src.data_ptr(), peer_gva, TEST_LEN, bm.BmCopyType.H2GH, 0) == 0, "H2GH failed"
    written.wait(timeout=JOIN_TIMEOUT)  # 双方都写完
    # 读本校验(对端写入的 pattern)
    assert handle.copy_data(own_gva, dst.data_ptr(), TEST_LEN, bm.BmCopyType.GH2H, 0) == 0, "GH2H failed"
    expect = torch.arange(n_words, dtype=torch.int64) + (tag + (1 - rank) * 0x10000)
    mismatch = int((dst != expect).sum())
    if mismatch != 0:
        raise RuntimeError(f"DRAM pool cross check mismatch={mismatch}")


def main():
    ctx = mp.get_context("spawn")
    # Barrier 须由父进程创建并经 Process args 传递, 在子进程内各自创建不是共享对象
    joined = ctx.Barrier(WORLD_SIZE)
    written = ctx.Barrier(WORLD_SIZE)
    procs = [ctx.Process(target=_rank_main, args=(r, joined, written)) for r in range(WORLD_SIZE)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    assert all(p.exitcode == 0 for p in procs), "rank process failed"
    print("07_single_dual_die_card_dram_pool ok")


if __name__ == "__main__":
    os.environ.setdefault("ASCEND_MF_STORE_URL", STORE_URL)
    main()
