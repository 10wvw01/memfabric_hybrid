#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright: (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""310P Duo 单卡双 die 2-rank 单实体双池跨段拷贝示例(需 memfabric_hybrid wheel)

一个 BM 实体一次 create2 同时指定 HBM 与 DRAM 容量, 每个 rank 只 Join 一次,
通过同一句柄按 BmMemType.DEVICE/HOST 分别查询两段地址。

定位: 池内各方向的完整覆盖见 07 号(纯 DRAM)与 08 号(纯 HBM)示例, 本例只校验
跨段路径——H2GH 写入对端 DRAM 仅作数据准备(非校验对象), 随后两次跨段 G2G
(对端 DRAM -> 本端 HBM -> 对端 DRAM 独立区)做往返, GH2H 读回校验数据完整性。
"""

import multiprocessing as mp
import os

import torch

import memfabric_hybrid as mf
from memfabric_hybrid import bm

STORE_URL = "tcp://127.0.0.1:8576"
WORLD_SIZE = 2
RANK_DEV = {0: 0, 1: 1}  # rank0=dev0, rank1=dev1(同卡 die 对)
HBM_POOL_SIZE = 32 * 1024 * 1024
DRAM_POOL_SIZE = 32 * 1024 * 1024
TEST_LEN = 8 * 1024 * 1024
JOIN_TIMEOUT = 120  # 秒, 对齐 BmConfig 默认 init_timeout
TAG_DRAM = 0xA55A5AA500000000


def _rank_main(rank: int, joined: mp.Barrier, verified: mp.Barrier):
    dev = RANK_DEV[rank]
    mf.initialize()
    cfg = bm.BmConfig()
    cfg.auto_ranking = False
    cfg.rank_id = rank
    cfg.start_store = rank == 0
    bm.initialize(STORE_URL, WORLD_SIZE, dev, cfg)

    pool = bm.create2(
        id=0,
        local_dram_size=DRAM_POOL_SIZE,
        max_dram_size=DRAM_POOL_SIZE,
        local_hbm_size=HBM_POOL_SIZE,
        max_hbm_size=HBM_POOL_SIZE,
        data_op_type=bm.BmDataOpType.SDMA,
    )
    if pool.join() != 0:
        raise RuntimeError("HBM + DRAM join failed")
    # 两个 rank 都完成 Join 后，对端映射才可用。
    joined.wait(timeout=JOIN_TIMEOUT)
    own_hbm = pool.peer_rank_ptr(rank, bm.BmMemType.DEVICE)
    peer_dram = pool.peer_rank_ptr(1 - rank, bm.BmMemType.HOST)
    _cross_pool_phase(pool, own_hbm, peer_dram, rank)

    verified.wait(timeout=JOIN_TIMEOUT)  # 两端读回后再释放映射。
    pool.destroy()
    bm.uninitialize(dev)
    mf.uninitialize()
    print(f"[rank{rank}] 09_single_dual_die_card_dual_pool phase ok")


def _cross_pool_phase(handle, own_hbm_gva, peer_dram_gva, rank):
    """跨段 G2G 往返: 数据准备 -> 对端 DRAM 前段拷到本端 HBM 独立区 -> 拷回对端
    DRAM 另一独立区, GH2H 读回校验两次跨段 G2G 的数据完整性。

    数据准备为 H2GH 写 pattern 到对端 DRAM 前段(写入非校验对象, 单池各方向
    完整覆盖见 07/08 号); 两个跨段方向使用不同目标区(own HBM 第 3 区/peer
    DRAM 第 2 区, 均为本 rank 独占写入), 第一次未真实搬运时第二次不会读到
    旧数据误判通过(沿 C++ 版 VerifyMixedCopies 的防误判设计)。
    """
    n_words = TEST_LEN // 8
    pattern = torch.arange(n_words, dtype=torch.int64) + (TAG_DRAM + rank * 0x10000)
    if handle.copy_data(pattern.data_ptr(), peer_dram_gva, TEST_LEN, bm.BmCopyType.H2GH, 0) != 0:
        raise RuntimeError(f"rank {rank} H2GH seed peer DRAM failed")
    device_region = own_hbm_gva + 2 * TEST_LEN
    host_region = peer_dram_gva + TEST_LEN
    dst = torch.empty(n_words, dtype=torch.int64)
    if handle.copy_data(peer_dram_gva, device_region, TEST_LEN, bm.BmCopyType.G2G, 0) != 0:
        raise RuntimeError(f"rank {rank} G2G peer DRAM -> own HBM failed")
    if handle.copy_data(device_region, host_region, TEST_LEN, bm.BmCopyType.G2G, 0) != 0:
        raise RuntimeError(f"rank {rank} G2G own HBM -> peer DRAM failed")
    if handle.copy_data(host_region, dst.data_ptr(), TEST_LEN, bm.BmCopyType.GH2H, 0) != 0:
        raise RuntimeError(f"rank {rank} GH2H read peer DRAM failed")
    mismatch = int((dst != pattern).sum())
    if mismatch != 0:
        raise RuntimeError(f"cross-pool G2G roundtrip mismatch={mismatch}")
    print(f"[rank{rank}] cross-pool DRAM<->HBM G2G roundtrip mismatch=0", flush=True)


def main():
    ctx = mp.get_context("spawn")
    # Barrier 须由父进程创建并经 Process args 传递, 在子进程内各自创建不是共享对象
    joined = ctx.Barrier(WORLD_SIZE)
    verified = ctx.Barrier(WORLD_SIZE)
    procs = [ctx.Process(target=_rank_main, args=(r, joined, verified)) for r in range(WORLD_SIZE)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    if any(p.exitcode != 0 for p in procs):
        raise RuntimeError("rank process failed")
    print("09_single_dual_die_card_dual_pool ok")


if __name__ == "__main__":
    os.environ.setdefault("ASCEND_MF_STORE_URL", STORE_URL)
    main()
