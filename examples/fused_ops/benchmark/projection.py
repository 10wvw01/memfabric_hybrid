"""TP=2 FP16 projection benchmark. All three implementations use identical rank-local tensors."""

import argparse
import json
import socket
from datetime import timedelta
from pathlib import Path
from statistics import mean

import torch
import torch.distributed as dist
import torch_npu
from torch_npu.npu._format import Format
from memfabric_fused_ops import SmemSession

REPEATS = 20
CASES = ("hccl", "mc2", "fused")


def endpoint():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"tcp://127.0.0.1:{sock.getsockname()[1]}"


def inputs(args, rank, device):
    if args.capture:
        for site in ("full.3", "gdn.0"):
            for length in (2048, 4096):
                path = args.capture / f"{length}-{site}-mix-r{rank}.pt"
                with torch.serialization.safe_globals([Format]):
                    raw = torch.load(path, weights_only=True, map_location="cpu")
                if raw["name"] != site or raw["rank"] != rank or int(raw["length"]) != length:
                    raise ValueError(f"Wrong capture in {path}")
                a, b = raw["region"][:2]
                x, w = raw["inputs"]
                yield f"{site}/{length}", x[a:b].contiguous().to(device), w.to(device)
    else:
        torch.manual_seed(17 + rank)
        w = torch.randint(-2, 3, (2048, 2048)).half().to(device)
        for n in (1024, 1920, 2048, 3968, 4096):
            yield f"synthetic/{n}", torch.randint(-2, 3, (n, 2048)).half().to(device), w


def timed(fn, session):
    begin, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    torch.npu.current_stream().synchronize()
    session.barrier()
    begin.record()
    for _ in range(REPEATS):
        out = fn()
    end.record()
    end.synchronize()
    us = begin.elapsed_time(end) * 1000 / REPEATS
    if not 0 < us < float("inf"):
        raise RuntimeError(f"Invalid NPU event duration {us}")
    return us, out


def compare(x, weight, comm, session):
    w = torch_npu.npu_format_cast(weight, 29)
    nd = torch_npu.npu_format_cast(weight, 2)

    def hccl():
        y = torch.nn.functional.linear(x, w)
        dist.all_reduce(y)
        return y

    ops = {
        "hccl": hccl,
        "mc2": lambda: torch_npu.npu_mm_all_reduce_base(x, nd.t(), comm),
        "fused": lambda: session.launch(x, w, len(x)),
    }
    ref = hccl()
    times = {key: [] for key in CASES}
    for fn in ops.values():
        torch.testing.assert_close(fn(), ref, rtol=0, atol=0)
        for _ in range(3):
            fn()
    for i in range(5):
        offset = i % len(CASES)
        for key in CASES[offset:] + CASES[:offset]:
            elapsed, out = timed(ops[key], session)
            times[key].append(elapsed)
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
    if any(session.status.cpu().tolist()):
        raise RuntimeError("MemFabric device error")
    return times


def report(name, rows, ranks):
    if any((n, m) != (name, rows) for n, m, _ in ranks):
        raise ValueError("Ranks replayed different cases")
    avg = {}
    for key in CASES:
        samples = zip(*(v[key] for _, _, v in ranks), strict=True)
        avg[key] = mean(max(pair) for pair in samples)
    return {
        "name": name,
        "rows": rows,
        "mean_us": avg,
        "rank_us": [v for _, _, v in ranks],
        "drop_vs_hccl_pct": {k: 100 * (1 - avg[k] / avg["hccl"]) for k in CASES[1:]},
        "fused_drop_vs_mc2_pct": 100 * (1 - avg["fused"] / avg["mc2"]),
    }


def worker(rank, args, pg, store):
    device = args.devices[rank]
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    dist.init_process_group("hccl", init_method=pg, rank=rank, world_size=2, timeout=timedelta(seconds=180))
    target = f"npu:{device}"
    dist.all_reduce(torch.zeros(64, device=target))
    torch.npu.synchronize()
    comm = dist.group.WORLD._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    session = SmemSession(device, rank, 2, store_url=store, pool_bytes=96 << 20)
    samples = []
    try:
        for name, x, w in inputs(args, rank, target):
            data = compare(x, w, comm, session)
            samples.append((name, len(x), data))
            if rank == 0:
                print("measured", name, len(x), flush=True)
    finally:
        session.teardown()
    try:
        ranks = [None, None]
        dist.all_gather_object(ranks, samples)
        results = [report(pair[0][0], pair[0][1], pair) for pair in zip(*ranks, strict=True)]
    finally:
        dist.destroy_process_group()
    if rank == 0:
        with args.output.open("x") as f:
            json.dump({"devices": args.devices, "repeats": REPEATS, "results": results}, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.devices = list(map(int, args.devices.split(",")))
    if len(args.devices) != 2 or len(set(args.devices)) != 2 or args.output.exists():
        parser.error("Choose two distinct dies and a new output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pg, store = endpoint(), endpoint()
    while store == pg:
        store = endpoint()
    torch.multiprocessing.spawn(worker, args=(args, pg, store), nprocs=2)
