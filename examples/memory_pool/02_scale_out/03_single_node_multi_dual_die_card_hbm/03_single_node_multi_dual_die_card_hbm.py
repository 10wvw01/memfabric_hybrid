#!/usr/bin/env python3
# Copyright: (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""单机多张双 die 卡（dev0-3，两张 Atlas 300I Duo）4-rank HBM 池：跨卡全对端轮转。

每轮指定 writer 写 target：writer 用本端 NPU tensor 经 L2G 写对端 GVA，
target 用 G2H 读回校验，writer 再用 G2L 读对端到本端 NPU tensor 校验；
4 轮轮转覆盖全部 writer/target 对，验证跨卡 peer import 与 P2P 映射。
"""

import multiprocessing as mp
import os

import torch
import torch_npu

import memfabric_hybrid as mf
from memfabric_hybrid import bm

STORE_URL = "tcp://127.0.0.1:8571"
WORLD_SIZE = 4
RANK_DEV = {0: 0, 1: 1, 2: 2, 3: 3}  # dev0/dev1=card0，dev2/dev3=card1
HBM_POOL_SIZE = 1 << 30  # 1GB
COPY_BYTES = 16 << 20  # 16MB
N_WORDS = COPY_BYTES // 4
SYNC_TIMEOUT = 120  # 秒
# L2G/G2L 是 device 侧异步搬运：提交到本 rank 当前 stream，
# 同步落地后再跨进程校验（同 06 号示例）
USE_EXTERNAL_STREAM_FLAG = 4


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

    # SDMA 位在 310P 上按 SoC 分派为 HAL VMM 段 + aclrtMemcpyAsync D2D 搬运
    handle = bm.create2(
        id=0,
        local_dram_size=0,
        max_dram_size=0,
        local_hbm_size=HBM_POOL_SIZE,
        max_hbm_size=HBM_POOL_SIZE,
        data_op_type=bm.BmDataOpType.SDMA,
    )
    assert handle.join() == 0, "join failed"
    # join 为动态成员语义：全部 rank join 完成且对端导入生效后才能拷贝
    joined.wait(timeout=SYNC_TIMEOUT)

    for target in range(WORLD_SIZE):
        writer = (target + 1) % WORLD_SIZE
        _round(handle, rank, writer, target, phase)

    # 310P 池上 leave 返回非 0（同 07 号示例），直接 destroy 释放
    handle.destroy()
    bm.uninitialize(dev)
    mf.uninitialize()
    print(f"[rank{rank}] rounds ok", flush=True)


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
    print("03_single_node_multi_dual_die_card_hbm ok")


if __name__ == "__main__":
    os.environ.setdefault("ASCEND_MF_STORE_URL", STORE_URL)
    main()
