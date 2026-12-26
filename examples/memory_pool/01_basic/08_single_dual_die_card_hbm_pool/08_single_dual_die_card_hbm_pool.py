#!/usr/bin/env python3
# Copyright: (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""单张双 die 卡（dev0/dev1）2-rank HBM 池：host 侧与 device 侧发起的跨 rank 读写闭环。

host 侧同步方向：H2G 写对端 -> G2H 读回校验；G2G 跨 die（peer 前段 -> own 后段）。
device 侧异步方向：每轮指定 writer 用本端 NPU tensor 经 L2G 写对端、G2L 读对端，
均以外部 stream 提交并同步落地后再跨进程校验。G2H 仅作为读回校验原语。
"""

import multiprocessing as mp
import os

import torch
import torch_npu

import memfabric_hybrid as mf
from memfabric_hybrid import bm

STORE_URL = "tcp://127.0.0.1:8570"
WORLD_SIZE = 2
RANK_DEV = {0: 0, 1: 1}  # rank0=dev0, rank1=dev1，同一张卡的两个 die
HBM_POOL_SIZE = 1 << 30  # 1GB
COPY_BYTES = 16 << 20  # 16MB
N_WORDS = COPY_BYTES // 4
SYNC_TIMEOUT = 120  # 秒
# L2G/G2L 是 device 侧异步搬运：提交到本 rank 当前 stream，
# 同步落地后再跨进程校验（同 06 号示例）
USE_EXTERNAL_STREAM_FLAG = 4
# G2G 阶段 pattern 叠加该偏移, 与 H2G 阶段的写入区分, 避免残留数据误判通过
G2G_PATTERN_OFFSET = 0x55550000


def _host_phase(handle, rank, phase: mp.Barrier):
    """host 侧同步方向: H2G 写对端 GVA, 屏障后 G2H 读回本校验对端 pattern。"""
    peer_gva = handle.peer_rank_ptr(1 - rank, bm.BmMemType.DEVICE)
    own_gva = handle.peer_rank_ptr(rank, bm.BmMemType.DEVICE)
    src = torch.arange(N_WORDS, dtype=torch.int32) + rank * 0x10000
    dst = torch.empty(N_WORDS, dtype=torch.int32)
    assert handle.copy_data(src.data_ptr(), peer_gva, COPY_BYTES, bm.BmCopyType.H2G, 0) == 0, "H2G failed"
    phase.wait(timeout=SYNC_TIMEOUT)  # 双方都写完对端
    assert handle.copy_data(own_gva, dst.data_ptr(), COPY_BYTES, bm.BmCopyType.G2H, 0) == 0, "G2H failed"
    expected = torch.arange(N_WORDS, dtype=torch.int32) + (1 - rank) * 0x10000
    assert torch.equal(dst, expected), "H2G/G2H verify mismatch"
    print(f"[rank{rank}] H2G->G2H cross-rank verify OK", flush=True)


def _g2g_phase(handle, rank, phase: mp.Barrier):
    """G2G 跨 die: 双方各写 own 前段, G2G 把 peer 前段拷到 own 后段, G2H 读回校验。

    own 后段(池偏移 COPY_BYTES 处)是各阶段未触碰的区域, 专用作 G2G 目的;
    若 G2G 未真实搬运, 后段内容与带偏移的对端 pattern 不符, 校验必然失败。
    """
    peer_gva = handle.peer_rank_ptr(1 - rank, bm.BmMemType.DEVICE)
    own_gva = handle.peer_rank_ptr(rank, bm.BmMemType.DEVICE)
    src = torch.arange(N_WORDS, dtype=torch.int32) + rank * 0x10000 + G2G_PATTERN_OFFSET
    dst = torch.empty(N_WORDS, dtype=torch.int32)
    # pattern 写 own 前段(H2G 同步搬运, 返回即已落地)
    assert handle.copy_data(src.data_ptr(), own_gva, COPY_BYTES, bm.BmCopyType.H2G, 0) == 0, "H2G write own failed"
    phase.wait(timeout=SYNC_TIMEOUT)  # 双方都写完 own 前段, G2G 源数据才就绪
    # G2G: peer 前段 -> own 后段(跨 die D2D, 同步语义)
    own_tail = own_gva + COPY_BYTES
    assert handle.copy_data(peer_gva, own_tail, COPY_BYTES, bm.BmCopyType.G2G, 0) == 0, "G2G failed"
    assert handle.copy_data(own_tail, dst.data_ptr(), COPY_BYTES, bm.BmCopyType.G2H, 0) == 0, "G2H read tail failed"
    expected = torch.arange(N_WORDS, dtype=torch.int32) + (1 - rank) * 0x10000 + G2G_PATTERN_OFFSET
    assert torch.equal(dst, expected), "G2G verify mismatch"
    print(f"[rank{rank}] G2G cross-die verify OK", flush=True)


def _round(handle, rank, writer, target, phase: mp.Barrier):
    """一轮 L2G 写 -> target G2H 校验 -> writer G2L 读回校验；屏障隔离三个阶段。"""
    expected = torch.arange(N_WORDS, dtype=torch.int32) + writer * 0x10000
    if rank == writer:
        target_gva = handle.peer_rank_ptr(target, bm.BmMemType.DEVICE)
        src_npu = torch.arange(N_WORDS, dtype=torch.int32, device="npu") + writer * 0x10000
        ret = handle.copy_data(
            src_npu.data_ptr(),
            target_gva,
            COPY_BYTES,
            bm.BmCopyType.L2G,
            USE_EXTERNAL_STREAM_FLAG,
            torch.npu.current_stream().npu_stream,
        )
        assert ret == 0, "L2G failed"
        torch.npu.current_stream().synchronize()
    phase.wait(timeout=SYNC_TIMEOUT)

    if rank == target:
        own_gva = handle.peer_rank_ptr(rank, bm.BmMemType.DEVICE)
        got = torch.empty(N_WORDS, dtype=torch.int32)
        assert handle.copy_data(own_gva, got.data_ptr(), COPY_BYTES, bm.BmCopyType.G2H, 0) == 0, "G2H failed"
        assert torch.equal(got, expected), "G2H verify mismatch"
        print(f"[rank{rank}] G2H(writer {writer}) verify OK", flush=True)
    phase.wait(timeout=SYNC_TIMEOUT)

    if rank == writer:
        target_gva = handle.peer_rank_ptr(target, bm.BmMemType.DEVICE)
        dst_npu = torch.empty(N_WORDS, dtype=torch.int32, device="npu")
        ret = handle.copy_data(
            target_gva,
            dst_npu.data_ptr(),
            COPY_BYTES,
            bm.BmCopyType.G2L,
            USE_EXTERNAL_STREAM_FLAG,
            torch.npu.current_stream().npu_stream,
        )
        assert ret == 0, "G2L failed"
        torch.npu.current_stream().synchronize()
        assert torch.equal(dst_npu.cpu(), expected), "G2L verify mismatch"
        print(f"[rank{rank}] G2L(target {target}) verify OK", flush=True)
    phase.wait(timeout=SYNC_TIMEOUT)


def _rank_main(rank: int, joined: mp.Barrier, phase: mp.Barrier):
    dev = RANK_DEV[rank]
    torch.npu.set_device(dev)
    mf.set_log_level(1)
    assert mf.initialize() == 0, "mf.initialize failed"
    cfg = bm.BmConfig()
    cfg.auto_ranking = False
    cfg.rank_id = rank
    cfg.start_store = rank == 0
    assert bm.initialize(STORE_URL, WORLD_SIZE, dev, cfg) == 0, "bm.initialize failed"

    # SDMA 位在 310P 上分派为 HAL VMM 段 + HostDataOpSDMA 搬运(同步 G2G 优先 HWTS 直发)
    handle = bm.create2(
        id=0,
        local_dram_size=0,
        max_dram_size=0,
        local_hbm_size=HBM_POOL_SIZE,
        max_hbm_size=HBM_POOL_SIZE,
        data_op_type=bm.BmDataOpType.SDMA,
    )
    assert handle.join() == 0, "join failed"
    # join 为动态成员语义：两端 join 完成且对端导入生效后才能拷贝
    joined.wait(timeout=SYNC_TIMEOUT)

    # host 侧同步方向: H2G 写对端 + G2G 跨 die
    _host_phase(handle, rank, phase)
    _g2g_phase(handle, rank, phase)

    for target in range(WORLD_SIZE):
        writer = (target + 1) % WORLD_SIZE
        _round(handle, rank, writer, target, phase)

    # 310P 池上 leave 返回非 0，直接 destroy 释放
    handle.destroy()
    bm.uninitialize(dev)
    mf.uninitialize()
    print(f"[rank{rank}] phases ok", flush=True)


def main():
    ctx = mp.get_context("spawn")
    joined = ctx.Barrier(WORLD_SIZE)
    phase = ctx.Barrier(WORLD_SIZE)
    procs = [ctx.Process(target=_rank_main, args=(r, joined, phase)) for r in range(WORLD_SIZE)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    assert all(p.exitcode == 0 for p in procs), "rank process failed"
    print("08_single_dual_die_card_hbm_pool ok")


if __name__ == "__main__":
    os.environ.setdefault("ASCEND_MF_STORE_URL", STORE_URL)
    main()
