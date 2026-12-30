"""Check both FP16 kernels against PyTorch + HCCL on one pair of physical dies."""

import argparse
import socket
import time
from datetime import timedelta

import torch
import torch.distributed as dist
import torch_npu
from memfabric_fused_ops import SmemSession


def endpoint():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"tcp://127.0.0.1:{sock.getsockname()[1]}"


def check_delayed_peer(session, rank, x, packed, shared, gate):
    """两个方向各延迟一次，分别覆盖两个算子并核对恢复后的输出。"""
    stream = torch.npu.current_stream()
    result = torch.empty_like(x)
    for slow_rank, op in enumerate(("matmul", "moe")):
        ref = torch.nn.functional.linear(x, packed) if op == "matmul" else x + gate * shared
        dist.all_reduce(ref)
        stream.synchronize()
        session.barrier()
        if rank == slow_rank:
            time.sleep(1)
        if op == "matmul":
            session.launch(x, packed, len(x), out=result)
        else:
            torch.ops.custom.memfabric_moe_all_reduce(
                x, shared, gate, result, session.gva, session.symm, session.status.data_ptr(), rank, 8, False
            )
        stream.synchronize()
        torch.testing.assert_close(result, ref, atol=0, rtol=0)
        records = session.wait_diagnostics()
        if any(session.status.cpu().tolist()) or any(row["terminal"] for row in records):
            raise RuntimeError(f"rank={rank} {op} failed, waits={records}")
        if rank != slow_rank and not any(row["op"] == op and row["code"] == 155 for row in records):
            raise RuntimeError(f"rank={rank} missing delayed READY for {op}, waits={records}")
        print(f"rank={rank} delayed {op} exact, diagnostic cores={len(records)}", flush=True)


def check(rank, devices, pg, store, check_wait):
    device = int(devices.split(",")[rank])
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(17 + rank)
    dist.init_process_group("hccl", init_method=pg, world_size=2, rank=rank, timeout=timedelta(seconds=120))
    target = f"npu:{device}"
    dist.all_reduce(torch.zeros(64, device=target))
    torch.npu.synchronize()
    comm = dist.group.WORLD._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    session = SmemSession(device, rank, 2, store_url=store, pool_bytes=96 << 20)
    try:

        def data(n, width=2048):
            return torch.randint(-2, 3, (n, width)).half().to(target)

        weight = data(2048)
        packed = torch_npu.npu_format_cast(weight, 29)
        for n in (4096, 3976, 3968, 2048, 1984, 1920, 1928, 1936, 1944, 1952, 1032, 1024, 1920):
            x, shared, gate = data(n), data(n), data(n, 1) * 0.25
            ref = torch.nn.functional.linear(x, packed)
            dist.all_reduce(ref)
            mc2 = torch_npu.npu_mm_all_reduce_base(x, weight.t(), comm)
            torch.testing.assert_close(mc2, ref, atol=0, rtol=0)
            # 用首尾保护行检查非整块的输出边界。
            guarded = torch.full((n + 2, 2048), 31, dtype=x.dtype, device=target)
            actual = session.launch(x, packed, n, out=guarded[1:-1])
            torch.testing.assert_close(actual, ref, atol=0, rtol=0)
            torch.testing.assert_close(guarded[0], torch.full_like(guarded[0], 31), rtol=0, atol=0)
            torch.testing.assert_close(guarded[-1], torch.full_like(guarded[-1], 31), rtol=0, atol=0)
            ref = x + gate * shared
            dist.all_reduce(ref)
            result = guarded[1:-1]
            torch.ops.custom.memfabric_moe_all_reduce(
                x, shared, gate, result, session.gva, session.symm, session.status.data_ptr(), rank, 8, False
            )
            torch.testing.assert_close(result, ref, atol=0, rtol=0)
            torch.testing.assert_close(guarded[0], torch.full_like(guarded[0], 31), rtol=0, atol=0)
            torch.testing.assert_close(guarded[-1], torch.full_like(guarded[-1], 31), rtol=0, atol=0)
            if any(session.status.cpu().tolist()):
                raise RuntimeError(f"device error rank={rank} rows={n}")
            print(f"rank={rank} rows={n} MC2, projection and MoE exact", flush=True)
        if check_wait:
            check_delayed_peer(session, rank, x, packed, shared, gate)
    finally:
        session.teardown()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--check-wait", action="store_true", help="Delay each rank once before a fused call")
    args = parser.parse_args()
    pg, store = endpoint(), endpoint()
    while store == pg:
        store = endpoint()
    torch.multiprocessing.spawn(check, args=(args.devices, pg, store, args.check_wait), nprocs=2)
