"""Replay a TP=2 MoE layer on Ascend 310P, using the same inputs for all communication paths."""

import argparse
import json
import random
import re
import socket
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu
import torch_npu.profiler as prof
from memfabric_fused_ops import SmemSession
from vllm_ascend_adapter.moe_hccl import chunked_hccl

WIDTH = 2048
DEFAULT_CASES = "A T B C2 C4 C8 D80 E80 R80"


def endpoint():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"tcp://127.0.0.1:{sock.getsockname()[1]}"


def replay_inputs(path, length, rank, device):
    saved = torch.load(path / f"moe-{length}-r{rank}.pt", map_location="cpu", weights_only=True)
    if saved["rank"] != rank or saved["input"] != length:
        raise ValueError("Wrong MoE capture")
    down, shared, gate, inverse, probs = [saved[k].to(device) for k in ("down", "shared", "gate", "inverse", "probs")]
    if "weight" in saved:
        weight = torch_npu.npu_format_cast(saved["weight"].to(device), 29)
        shared = torch.nn.functional.linear(shared, weight).contiguous()
    return (down, shared, gate.view(-1, 1), inverse.flatten(), probs), saved.get("out")


def synthetic(rows, rank, device):
    gen = torch.Generator().manual_seed(403 + rank + rows)
    down = torch.randn(rows * 8, WIDTH, generator=gen).half()
    shared = torch.randn(rows, WIDTH, generator=gen).half()
    gate = torch.rand(rows, 1, generator=gen).half()
    inv = torch.randperm(rows * 8, dtype=torch.int32, generator=gen)
    inv[::13].neg_()
    probs = torch.randn(rows, 8, generator=gen).softmax(-1).half()
    probs[::29, 1] = 0
    return tuple(t.to(device) for t in (down, shared, gate, inv, probs))


class MoEReplay:
    def __init__(self, inputs, rank, session):
        self.down, self.shared, self.gate, self.inv, self.probs = inputs
        self.session = session
        self.rows = len(self.shared)
        self.guard = self.shared.new_full((self.rows + 2, WIDTH), 31)
        self.out = self.guard[1:-1]
        self.comm = (session.gva, session.symm, session.status.data_ptr(), rank) if session else (0, 0, 0, rank)

    def routed(self):
        return torch_npu.npu_moe_token_unpermute(
            permuted_tokens=self.down, sorted_indices=self.inv.abs(), probs=self.probs
        )

    def local(self, a, b):
        torch.ops.custom.memfabric_moe_combine(
            self.down,
            self.shared[a:b],
            self.gate[a:b],
            self.inv[8 * a : 8 * b],
            self.probs[a:b],
            self.out[a:b],
            0,
            0,
            0,
            0,
            1,
            0,
            0,
        )

    def run(self, case):
        if case in ("A", "native"):
            out = self.routed() + self.gate * self.shared
            if case == "A":
                dist.all_reduce(out)
            return out
        if case == "T":
            torch.ops.custom.memfabric_moe_all_reduce(
                self.routed(), self.shared, self.gate, self.out, *self.comm, 8, False
            )
        elif case in ("B", "local"):
            self.local(0, self.rows)
            if case == "B":
                dist.all_reduce(self.out)
        elif case.startswith("C"):
            return chunked_hccl(self.down, self.shared, self.gate, self.inv, self.probs, self.out, int(case[1:]))
        else:
            mode = {"D": 1, "E": 2, "R": 3}[case[0]]
            parts, layout = map(int, case[1:])
            torch.ops.custom.memfabric_moe_combine(
                self.down, self.shared, self.gate, self.inv, self.probs, self.out, *self.comm, parts, mode, layout
            )
        return self.out

    def validate(self, cases, captured=None):
        local = self.run("native").cpu()
        ref = self.run("A").cpu()
        if captured is not None:
            torch.testing.assert_close(ref, captured, atol=0, rtol=0)
        for case in ["local", *cases]:
            self.out.fill_(float("nan"))
            actual = self.run(case).cpu()
            expect = local if case in ("native", "local") else ref
            if not torch.equal(actual, expect):
                print("mismatch", self.rows, case, int((actual != expect).sum()), flush=True)
                torch.testing.assert_close(actual, expect, atol=0, rtol=0)
            if not (self.guard.cpu()[[0, -1]] == 31).all():
                raise RuntimeError(f"Output guard overwritten for {case}")
            if self.session is not None and any(self.session.status.cpu().tolist()):
                raise RuntimeError(f"Device error in {case}")


def profile(ops, rank, session, device):
    marker = torch.zeros(131072, dtype=torch.float16, device=device)
    dest = torch.empty_like(marker)
    sync = torch.npu.current_stream().synchronize
    sync()
    barrier = session.barrier if session else dist.barrier
    barrier()
    order = []
    with prof.profile(
        activities=[prof.ProfilerActivity.NPU],
        schedule=prof.schedule(wait=0, warmup=0, active=1, repeat=1),
        experimental_config=prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level1),
        on_trace_ready=prof.tensorboard_trace_handler(str(Path(f"r{rank}").absolute()), analyse_flag=False),
    ) as profiler:
        keys = list(ops)
        random.Random(743).shuffle(keys)
        for key in keys:
            replay, case = ops[key]
            n = 50000 + len(order) * 16
            sync()
            barrier()
            dest[:n].copy_(marker[:n])
            for _ in range(3 + 5):
                replay.run(case)
            dest[: n + 8].copy_(marker[: n + 8])
            order.append([n, key, 3, 5])
        sync()
        profiler.step()
    Path(f"tasks{rank}.json").write_text(json.dumps(order))


def worker(rank, args, pg, store):
    dev = args.devices[rank]
    torch.npu.set_device(dev)
    torch.npu.set_compile_mode(jit_compile=False)
    d = f"npu:{dev}"
    dist.init_process_group("hccl", init_method=pg, rank=rank, world_size=2, timeout=timedelta(seconds=120))
    dist.all_reduce(torch.zeros(64, device=d))
    torch.npu.current_stream().synchronize()
    session = None
    cases = args.cases.split()
    try:
        if any(key[0] in "TDER" for key in cases):
            session = SmemSession(dev, rank, 2, store_url=store, pool_bytes=96 << 20)
            session.barrier()
        with torch.inference_mode():
            ops = {}
            for length in args.lengths:
                if args.capture:
                    inputs, captured = replay_inputs(args.capture, length, rank, d)
                else:
                    inputs, captured = synthetic(length, rank, d), None
                replay = MoEReplay(inputs, rank, session)
                print("loaded", rank, length, replay.rows, flush=True)
                if not args.profile:
                    replay.validate(cases, captured)
                    print("exact", rank, length, replay.rows, cases, flush=True)
                for case in cases:
                    ops[f"{length}/{case}"] = (replay, case)
            if args.profile:
                profile(ops, rank, session, d)
        torch.npu.current_stream().synchronize()
        if session:
            if any(session.status.cpu().tolist()):
                raise RuntimeError(f"MemFabric status {session.status.cpu().tolist()}")
            print("waits", rank, session.wait_diagnostics()[:1], flush=True)
            session.barrier()
    finally:
        if session:
            session.teardown()
        dist.destroy_process_group()
    print("done", rank, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", type=int, nargs=2, required=True)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--lengths", type=int, nargs="+", default=[4096, 2048])
    parser.add_argument("--cases", default=DEFAULT_CASES)
    parser.add_argument("--profile", action="store_true")
    options = parser.parse_args()
    cases = options.cases.split()
    if options.devices[0] == options.devices[1]:
        parser.error("TP=2 requires two distinct devices")
    if (
        not cases
        or len(set(cases)) != len(cases)
        or any(not re.fullmatch(r"native|local|[ATB]|C[2-8]|[DER][1-8][0-2]", c) for c in cases)
    ):
        parser.error("Expected distinct cases: native local A T B C2..C8 or D/E/R followed by parts and layout")
    if len(set(options.lengths)) != len(options.lengths):
        parser.error("Lengths must be distinct")
    if not options.capture and any(n < 1024 or n > 4096 or n % 8 for n in options.lengths):
        parser.error("Synthetic replay needs a multiple of 8 rows in [1024,4096]")
    if options.profile and any(Path(f"r{rank}").exists() for rank in range(2)):
        parser.error("Choose an empty profiling directory for a fresh run")
    pg, store = endpoint(), endpoint()
    while pg == store:
        store = endpoint()
    torch.multiprocessing.spawn(worker, args=(options, pg, store), nprocs=2)
