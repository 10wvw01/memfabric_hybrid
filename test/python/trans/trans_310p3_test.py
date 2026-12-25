#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You can obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""310P3 TRANS 模式功能验证。

每个 rank 分配一块 16 MiB 的 VMM 设备内存并注册到 TRANS，按阶段执行同步写、
异步写、同步读、异步读和注销，每个阶段完成后校验数据一致性。各 rank 为独立
进程，阶段之间用 Barrier 同步；设备内存虚拟地址经共享内存数组交换，读写使用
对端真实地址，不依赖同地址空间假设（交换后校验各 rank 地址一致）。
"""

import argparse
import ctypes
import logging
import multiprocessing
import os
import sys
import time

import acl
import memfabric_hybrid as mf_hybrid
import numpy as np

MB = 1024 * 1024
ALLOC_SIZE = 16 * MB
COPY_SIZE = 16 * MB
WORD = 4
# 标签先乘奇数常量再异或元素位置，同一位置上不同标签生成不同数据，避免高位标签左移后被截断。
PATTERN_MULT = 0x9E3779B1
SOC_TYPE_310P = 4
SESSION_PORT_BASE = 13000
ROLE_STORE_SERVER = "Decode"  # 接收端角色，同时自建配置存储供对端连接
ROLE_SENDER = "Prefill"  # 发起端角色，按对端会话地址连接对端配置存储
BARRIER_TIMEOUT = 300.0
RANK_COUNT = 2
JOIN_TIMEOUT = 600

# acl Python 模块未导出 aclrtMemcpyKind 常量名，此处沿用 C 接口的数值定义。
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2


def session_id(rank: int) -> str:
    return f"127.0.0.1:{SESSION_PORT_BASE + rank}"


def make_pattern(tag: int, count: int) -> np.ndarray:
    base = np.uint32((tag * PATTERN_MULT) & 0xFFFFFFFF)
    return base ^ np.arange(count, dtype=np.uint32)


def raise_failure(rank: int, stage: str, ret: int, **params):
    """记录根因日志并终止本 rank：stage 为失败阶段，params 为关键定位参数。"""
    detail = " ".join(f"{key}:{value}" for key, value in params.items())
    logging.error(f"[rank {rank}] {stage} failed: ret={ret} {detail}")
    raise RuntimeError(f"{stage} failed: ret={ret} {detail}")


def load_hybm_library():
    """加载随 Python 包发布的 libmf_hybm_core.so，用于 VMM 分配和 SoC 查询。"""
    lib = ctypes.CDLL(os.path.join(mf_hybrid.get_lib_path(), "libmf_hybm_core.so"), mode=ctypes.RTLD_GLOBAL)
    lib.hybm_get_soc_type.restype = ctypes.c_int32
    lib.hybm_alloc_vmm_buffer.restype = ctypes.c_void_p
    lib.hybm_alloc_vmm_buffer.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_size_t]
    lib.hybm_free_vmm_buffer.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    return lib


def alloc_vmm_buffer(hybm, rank: int, device_id: int, world_size: int) -> int:
    """310P 上按 HAL 大页分配 VMM 设备内存，注册到 TRANS 后可跨卡共享句柄。"""
    va = hybm.hybm_alloc_vmm_buffer(device_id, world_size, ALLOC_SIZE)
    if not va:
        raise_failure(rank, "hybm_alloc_vmm_buffer", -1, deviceId=device_id, worldSize=world_size, size=ALLOC_SIZE)
    logging.info(f"[rank {rank}] hybm_alloc_vmm_buffer OK addr:{va:#x} size:{ALLOC_SIZE}")
    return va


def create_receiver_engine(rank: int, device_id: int):
    """本 rank 的接收端引擎：自建配置存储并注册本端内存，供对端发起连接。"""
    own_session = session_id(rank)
    store_url = "tcp://" + own_session
    engine = mf_hybrid.TransferEngine()
    ret = engine.initialize(
        store_url=store_url,
        session_id=own_session,
        role=ROLE_STORE_SERVER,
        device_id=device_id,
        data_op_type=mf_hybrid.TransferEngine.TransDataOpType.SDMA,
        store_server_role=ROLE_STORE_SERVER,
    )
    if ret != 0:
        raise_failure(rank, "receiver engine initialize", ret, storeUrl=store_url, deviceId=device_id)
    logging.info(f"[rank {rank}] receiver engine OK storeUrl:{store_url} deviceId:{device_id}")
    return engine


def create_sender_engine(rank: int, device_id: int):
    """本 rank 的发起端引擎：不建存储，首次传输时按对端会话地址连接对端配置存储。"""
    own_session = session_id(rank)
    store_url = "tcp://" + own_session  # 只取协议部分，实际连接目标由每次传输的目的会话决定
    engine = mf_hybrid.TransferEngine()
    ret = engine.initialize(
        store_url=store_url,
        session_id=own_session,
        role=ROLE_SENDER,
        device_id=device_id,
        data_op_type=mf_hybrid.TransferEngine.TransDataOpType.SDMA,
        store_server_role=ROLE_STORE_SERVER,
    )
    if ret != 0:
        raise_failure(rank, "sender engine initialize", ret, storeUrl=store_url, deviceId=device_id)
    logging.info(f"[rank {rank}] sender engine OK deviceId:{device_id}")
    return engine


def fill_dev_mem(rank: int, dev_va: int, tag: int):
    """按标签生成数据并写入设备内存。"""
    host = make_pattern(tag, COPY_SIZE // WORD)
    ret = acl.rt.memcpy(dev_va, COPY_SIZE, host.ctypes.data, host.nbytes, ACL_MEMCPY_HOST_TO_DEVICE)
    if ret != 0:
        raise_failure(rank, "aclrtMemcpy H2D", ret, dst=hex(dev_va), size=COPY_SIZE, tag=tag)


def verify_dev_mem(rank: int, dev_va: int, expected_tag: int):
    """读回设备内存并逐字校验，失败时记录首个不一致位置和总数。"""
    host = np.zeros(COPY_SIZE // WORD, dtype=np.uint32)
    ret = acl.rt.memcpy(host.ctypes.data, host.nbytes, dev_va, COPY_SIZE, ACL_MEMCPY_DEVICE_TO_HOST)
    if ret != 0:
        raise_failure(rank, "aclrtMemcpy D2H", ret, src=hex(dev_va), size=COPY_SIZE)
    expected = make_pattern(expected_tag, len(host))
    mismatch = host != expected
    total = int(np.count_nonzero(mismatch))
    if total > 0:
        first = int(np.flatnonzero(mismatch)[0])
        raise_failure(
            rank,
            "verify",
            -1,
            total_errors=total,
            expected_tag=expected_tag,
            first_idx=first,
            got=hex(int(host[first])),
            expected_value=hex(int(expected[first])),
        )
    logging.info(f"[rank {rank}] verify PASS expectedTag:{expected_tag}")


def create_stream(rank: int):
    stream, ret = acl.rt.create_stream()
    if ret != 0:
        raise_failure(rank, "aclrtCreateStream", ret)
    return stream


def sync_stream(rank: int, stream):
    ret = acl.rt.synchronize_stream(stream)
    if ret != 0:
        raise_failure(rank, "aclrtSynchronizeStream", ret)


def destroy_stream(rank: int, stream):
    ret = acl.rt.destroy_stream(stream)
    if ret != 0:
        raise_failure(rank, "aclrtDestroyStream", ret)


class Trans310P3Test:
    def __init__(self, rank_count: int):
        self.rank_count = rank_count
        self.barrier = multiprocessing.Barrier(rank_count)
        # 用共享内存数组交换 VA：CANN 运行库在子进程内创建大量后台线程，
        # 队列的管道写入线程可能得不到调度，共享数组无此依赖。
        self.va_array = multiprocessing.Array(ctypes.c_uint64, rank_count, lock=False)

    def barrier_wait(self, rank: int, stage: str):
        """阶段间同步；任一 rank 失败或超时后屏障中断，其余 rank 同步失败退出。"""
        try:
            self.barrier.wait(timeout=BARRIER_TIMEOUT)
        except Exception as error:
            reason = f"{type(error).__name__}: {error}" if str(error) else type(error).__name__
            raise_failure(rank, "barrier wait", -1, barrier_stage=stage, timeout=BARRIER_TIMEOUT, error=reason)

    def exchange_dev_mem_addrs(self, rank: int, dev_va: int):
        """交换各 rank 的设备内存虚拟地址，并校验所有 rank 地址一致。"""
        self.va_array[rank] = dev_va
        self.barrier_wait(rank, "VA exchange")
        addrs = {other_rank: int(self.va_array[other_rank]) for other_rank in range(self.rank_count)}
        for other_rank, other_va in addrs.items():
            if other_va != dev_va:
                raise_failure(
                    rank,
                    "VA exchange check",
                    -1,
                    remote_rank=other_rank,
                    remote_va=hex(other_va),
                    local_va=hex(dev_va),
                    reason="remote VA differs from local VA",
                )
        logging.info(f"[rank {rank}] VA exchange OK all ranks share VA:{dev_va:#x}")
        return addrs

    def run_rank(self, rank: int):
        try:
            self.execute(rank, rank)
        except Exception as error:
            logging.error(f"[rank {rank}] 测试失败，本进程退出: {error}")
            raise SystemExit(1) from error

    def execute(self, rank: int, device_id: int):
        ret = acl.rt.set_device(device_id)
        if ret != 0:
            raise_failure(rank, "aclrtSetDevice", ret, deviceId=device_id)
        mf_hybrid.set_log_level(1)
        ret = mf_hybrid.initialize()
        if ret != 0:
            raise_failure(rank, "mf_hybrid.initialize", ret)
        hybm = load_hybm_library()
        engine_rx = create_receiver_engine(rank, device_id)
        soc_type = hybm.hybm_get_soc_type()
        if soc_type != SOC_TYPE_310P:
            raise_failure(rank, "soc type check", -1, socType=soc_type, expected=SOC_TYPE_310P)
        logging.info(f"[rank {rank}] smem_trans_init OK socType={soc_type} devId={device_id}")
        self.barrier_wait(rank, "engine init")
        time.sleep(1)  # 等待对端接收端完成加入后再分配内存
        engine_tx = create_sender_engine(rank, device_id)
        dev_va = alloc_vmm_buffer(hybm, rank, device_id, self.rank_count)
        peer_vas = self.exchange_dev_mem_addrs(rank, dev_va)
        ret = engine_rx.register_memory(dev_va, ALLOC_SIZE)
        if ret != 0:
            raise_failure(rank, "register_memory", ret, addr=hex(dev_va), size=ALLOC_SIZE)
        logging.info(f"[rank {rank}] register_mem OK addr:{dev_va:#x} size:{ALLOC_SIZE}")
        self.barrier_wait(rank, "register")

        self.test_sync_write_read(rank, engine_tx, dev_va, peer_vas)
        self.test_async_write_submit(rank, engine_tx, dev_va, peer_vas)
        self.test_sync_read(rank, engine_tx, dev_va, peer_vas)
        self.test_async_read_submit(rank, engine_tx, dev_va, peer_vas)
        self.test_deregister(rank, engine_rx, dev_va)
        logging.info(f"[rank {rank}] ALL TESTS PASS")

        self.cleanup(rank, engine_rx, engine_tx, hybm, dev_va)

    def test_sync_write_read(self, rank: int, engine, dev_va: int, peer_vas: dict):
        """同步写对端并校验（L2G），按 writer 串行轮转避免并发写竞争。"""
        logging.info(f"[rank {rank}] === TestSyncWriteRead ===")
        my_tag = (rank + 1) << 4
        fill_dev_mem(rank, dev_va, my_tag)
        self.barrier_wait(rank, "TestSyncWriteRead prepare")
        for writer in range(self.rank_count):
            receiver = (writer + 1) % self.rank_count
            if rank == writer:
                fill_dev_mem(rank, dev_va, my_tag)
                dest = session_id(receiver)
                ret = engine.transfer_sync_write(dest, dev_va, peer_vas[receiver], COPY_SIZE)
                if ret != 0:
                    raise_failure(rank, "transfer_sync_write", ret, destSession=dest, size=COPY_SIZE)
            self.barrier_wait(rank, "TestSyncWriteRead write")
            if rank == receiver:
                verify_dev_mem(rank, dev_va, (writer + 1) << 4)
            self.barrier_wait(rank, "TestSyncWriteRead verify")

    def test_async_write_submit(self, rank: int, engine, dev_va: int, peer_vas: dict):
        """异步写对端，stream 同步后校验（L2G）。"""
        logging.info(f"[rank {rank}] === TestAsyncSubmit ===")
        my_tag = (rank + 1) << 8
        fill_dev_mem(rank, dev_va, my_tag)
        self.barrier_wait(rank, "TestAsyncSubmit prepare")
        stream = create_stream(rank)
        for writer in range(self.rank_count):
            receiver = (writer + 1) % self.rank_count
            if rank == writer:
                fill_dev_mem(rank, dev_va, my_tag)
                dest = session_id(receiver)
                ret = engine.transfer_async_write_submit(dest, dev_va, peer_vas[receiver], COPY_SIZE, stream)
                if ret != 0:
                    raise_failure(rank, "transfer_async_write_submit", ret, destSession=dest, size=COPY_SIZE)
                sync_stream(rank, stream)
            self.barrier_wait(rank, "TestAsyncSubmit write")
            if rank == receiver:
                verify_dev_mem(rank, dev_va, (writer + 1) << 8)
            self.barrier_wait(rank, "TestAsyncSubmit verify")
        destroy_stream(rank, stream)

    def test_sync_read(self, rank: int, engine, dev_va: int, peer_vas: dict):
        """同步从对端读取并校验（G2G 方向中的 receiver 主动读取）。"""
        logging.info(f"[rank {rank}] === TestSyncRead ===")
        my_tag = (rank + 1) << 12
        fill_dev_mem(rank, dev_va, my_tag)
        self.barrier_wait(rank, "TestSyncRead prepare")
        for writer in range(self.rank_count):
            receiver = (writer + 1) % self.rank_count
            if rank == writer:
                fill_dev_mem(rank, dev_va, my_tag)
            self.barrier_wait(rank, "TestSyncRead fill")
            if rank == receiver:
                dest = session_id(writer)
                ret = engine.transfer_sync_read(dest, dev_va, peer_vas[writer], COPY_SIZE)
                if ret != 0:
                    raise_failure(rank, "transfer_sync_read", ret, destSession=dest, size=COPY_SIZE)
                verify_dev_mem(rank, dev_va, (writer + 1) << 12)
            self.barrier_wait(rank, "TestSyncRead read")

    def test_async_read_submit(self, rank: int, engine, dev_va: int, peer_vas: dict):
        """异步从对端读取，stream 同步后校验。"""
        logging.info(f"[rank {rank}] === TestAsyncReadSubmit ===")
        my_tag = (rank + 1) << 16
        fill_dev_mem(rank, dev_va, my_tag)
        self.barrier_wait(rank, "TestAsyncReadSubmit prepare")
        stream = create_stream(rank)
        for writer in range(self.rank_count):
            receiver = (writer + 1) % self.rank_count
            if rank == writer:
                fill_dev_mem(rank, dev_va, my_tag)
            self.barrier_wait(rank, "TestAsyncReadSubmit fill")
            if rank == receiver:
                dest = session_id(writer)
                ret = engine.transfer_async_read_submit(dest, dev_va, peer_vas[writer], COPY_SIZE, stream)
                if ret != 0:
                    raise_failure(rank, "transfer_async_read_submit", ret, destSession=dest, size=COPY_SIZE)
                sync_stream(rank, stream)
                verify_dev_mem(rank, dev_va, (writer + 1) << 16)
            self.barrier_wait(rank, "TestAsyncReadSubmit read")
        destroy_stream(rank, stream)

    def test_deregister(self, rank: int, engine_rx, dev_va: int):
        """注销已注册的设备内存。"""
        logging.info(f"[rank {rank}] === TestDeregister ===")
        ret = engine_rx.unregister_memory(dev_va)
        if ret != 0:
            raise_failure(rank, "unregister_memory", ret, addr=hex(dev_va))
        logging.info(f"[rank {rank}] deregister_mem OK addr:{dev_va:#x}")

    def cleanup(self, rank: int, engine_rx, engine_tx, hybm, dev_va: int):
        """等待全部 rank 完成后释放本端资源：先断开引擎，再释放底层库状态。"""
        self.barrier_wait(rank, "tests finished")
        hybm.hybm_free_vmm_buffer(dev_va, ALLOC_SIZE)
        engine_tx.destroy()
        engine_rx.destroy()
        engine_rx.unInitialize()
        mf_hybrid.uninitialize()
        logging.info(f"[rank {rank}] resources released")


def stop_stuck_children(children, budget: float):
    """在总时限内等待全部子进程退出；超时仍存活的子进程依次终止和强杀。"""
    deadline = time.monotonic() + budget
    for child in children:
        child.join(timeout=max(1.0, deadline - time.monotonic()))
    alive = [child for child in children if child.is_alive()]
    for child in alive:
        logging.error(f"child {child.name} exitcode:{child.exitcode} still alive after {budget}s, terminating")
        child.terminate()
    for child in alive:
        child.join(timeout=10)
    for child in (child for child in alive if child.is_alive()):
        child.kill()
        child.join(timeout=5)


def main_process():
    logging.info("main process start ...")

    test = Trans310P3Test(RANK_COUNT)

    children = [
        multiprocessing.Process(name=f"Trans-Rank-{rank}", target=test.run_rank, args=(rank,))
        for rank in range(RANK_COUNT)
    ]

    [child.start() for child in children]
    stop_stuck_children(children, JOIN_TIMEOUT)

    logging.info("main process exit.")
    return 1 if any(child.exitcode != 0 for child in children) else 0


if __name__ == "__main__":
    # 配置日志，将默认日志输出到标准输出
    logging.basicConfig(
        level=logging.DEBUG,  # 设置日志级别
        format="\033[33m%(asctime)s - %(processName)s - %(levelname)s - [PID: %(process)d] - %(message)s\033[0m",
        datefmt="%Y-%m-%d %H:%M:%S",  # 设置时间戳格式
        stream=sys.stdout,  # 指定输出流
    )
    parser = argparse.ArgumentParser(description="310P3 TRANS 模式功能验证")
    parser.add_argument(
        "--ranks",
        type=int,
        choices=(2, 4),
        default=2,
        help="rank 数量，默认 2（同卡 die 对 dev0/dev1）；4 为跨卡 dev0..dev3",
    )
    parser.add_argument("--timeout", type=int, default=600, help="等待全部子进程退出的总时限（秒）")
    args = parser.parse_args()
    RANK_COUNT = args.ranks
    JOIN_TIMEOUT = args.timeout
    sys.exit(main_process())
