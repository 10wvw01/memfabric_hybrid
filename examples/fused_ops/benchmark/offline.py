"""Run one implementation in a fresh process. Compare generated tokens before timing."""

import argparse
import json
import os
import socket
import time
from pathlib import Path
from statistics import mean


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["hccl", "mc2", "fused", "fused-moe"])
    parser.add_argument("--mode", choices=["eager", "graph"], default="eager")
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--fuse-mixed", action="store_true", help="Include verification rows in eligible mixed batches")
    parser.add_argument("--moe-only", action="store_true", help="Keep both attention projections on native HCCL")
    parser.add_argument("--moe-combine", choices=("off", "hccl4", "ordered", "ready"), default="off")
    parser.add_argument("--capture-moe", type=Path, help="Save both rank inputs at layer 17, only during checks")
    args = parser.parse_args()
    if args.capture_moe and (not args.check_only or not args.fuse_mixed or args.moe_combine == "off"):
        parser.error("--capture-moe requires --check-only, --fuse-mixed and an active --moe-combine mode")
    if args.capture_moe and args.capture_moe.exists():
        parser.error("Choose a fresh directory for --capture-moe")
    if args.moe_only and args.case != "fused-moe":
        parser.error("--moe-only requires fused-moe")
    if args.moe_combine != "off" and args.case != "fused-moe":
        parser.error("--moe-combine requires fused-moe")
    if args.fuse_mixed and args.case not in ("fused", "fused-moe"):
        parser.error("--fuse-mixed requires fused or fused-moe")
    if (args.case != "hccl") != bool(args.reference):
        parser.error("All non-HCCL runs require --reference pointing to HCCL JSON")
    if args.output.exists():
        parser.error("Choose a fresh output file")
    return args


def enable_fusion(cfg, case, *, moe_only=False, moe_combine="off"):
    if case == "hccl":
        return
    options = {"enabled": True, "backend": "mc2" if case == "mc2" else "fused", "sites": ["full", "gdn"]}
    if case == "fused-moe":
        options["sites"] = ["moe"] if moe_only else ["full", "gdn", "moe"]
        options["moe_combine"] = moe_combine
        if moe_only and moe_combine == "hccl4":
            options["backend"] = "hccl"
    if options["backend"] == "fused":
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            options["store_url"] = f"tcp://127.0.0.1:{sock.getsockname()[1]}"
    cfg["additional_config"]["memfabric_tp2"] = options


def config(args):
    eager = args.mode == "eager"
    extra = {"enable_cpu_binding": False, "benchmark_physical_devices": list(map(int, args.devices.split(",")))}
    spec = {
        "method": "dflash",
        "model": os.environ["DRAFT"],
        "num_speculative_tokens": 7,
        "draft_tensor_parallel_size": 2,
        "quantization": None,
        "enforce_eager": eager,
    }
    cfg = {
        "model": os.environ["MODEL"],
        "tensor_parallel_size": 2,
        "dtype": "float16",
        "quantization": "ascend",
        "worker_cls": "vllm_ascend_adapter.worker.PrefillWorker",
        "max_model_len": 8192,
        "max_num_seqs": 10,
        "max_num_batched_tokens": 2048,
        "enable_chunked_prefill": True,
        "enable_prefix_caching": False,
        "async_scheduling": False,
        "gpu_memory_utilization": 0.9,
        "kv_cache_memory_bytes": 3221225472,
        "mamba_ssm_cache_dtype": "float32",
        "limit_mm_per_prompt": {"image": 0, "video": 0},
        "speculative_config": spec,
        "enforce_eager": eager,
        "additional_config": extra,
        "seed": 0,
        "disable_log_stats": False,
    }
    if not eager:
        cfg["compilation_config"] = {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [80]}
    return cfg


def prompts(tokenizer, length):
    batch = []
    for index in range(10):
        text = f"Sequence {index}. Explain attention output projection and tensor parallel AllReduce. "
        ids = tokenizer.encode(text, add_special_tokens=False)
        batch.append({"prompt_token_ids": (ids * (length // len(ids) + 1))[:length]})
    return batch


def generate(llm, inputs, params):
    start = time.perf_counter()
    outputs = llm.generate(inputs, params, use_tqdm=False)
    elapsed = time.perf_counter() - start
    times, tokens = [], []
    for item, output in zip(inputs, outputs, strict=True):
        ids = list(output.outputs[0].token_ids)
        if list(output.prompt_token_ids) != item["prompt_token_ids"] or len(ids) != 16:
            raise ValueError("Unexpected request order or output length")
        if not output.metrics or not output.metrics.first_token_latency > 0:
            raise ValueError("TTFT unavailable")
        times.append(output.metrics.first_token_latency * 1000)
        tokens.append(ids)
    return {"ttft_ms": times, "elapsed_s": elapsed, "tokens": tokens}


def verify_tokens(expected, actual, context):
    for request, (ref, got) in enumerate(zip(expected, actual, strict=True), start=1):
        for token, (left, right) in enumerate(zip(ref, got, strict=True), start=1):
            if left != right:
                raise ValueError(f"{context} request={request} token={token} expected_id={left} actual_id={right}")


def measure(llm, inputs, params):
    for _ in range(3):
        generate(llm, inputs, params)
    samples = [generate(llm, inputs, params) for _ in range(5)]
    times = [batch["ttft_ms"] for batch in samples]
    return {
        "first_ms": mean(t[0] for t in times),
        "mean_ms": mean(map(mean, times)),
        "last_ms": mean(t[-1] for t in times),
        "samples": samples,
    }


def verify_coverage(state, previous, case, *, moe_only=False, moe_combine="off"):
    if len(state) != 2 or {r["rank"] for r in state} != {0, 1}:
        raise RuntimeError("Missing TP workers")
    expected = "mc2" if case == "mc2" else "fused"
    if moe_only and moe_combine == "hccl4":
        expected = "hccl"
    layers = {"full": 0 if moe_only else 10, "gdn": 0 if moe_only else 30, "moe": 40 if case == "fused-moe" else 0}
    for rank in state:
        if rank["backend"] != expected or bool(rank["status"]) != (expected == "fused"):
            raise RuntimeError("Missing or incorrect backend or MemFabric session")
        if moe_only and rank["bound"] != {"moe": 40}:
            raise RuntimeError("Expected exactly 40 MoE layers and no projection replacements")
        if any(rank["status"]):
            raise RuntimeError(f"MemFabric device status {rank['status']}")
        old = previous.get(rank["rank"], {})
        for site, count in layers.items():
            active = sum(k.startswith(site + ".") and v > old.get(k, 0) for k, v in rank["calls"].items())
            if active != count:
                raise RuntimeError(f"{site} active layers {active}/{count}")


def main():
    args = arguments()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    cfg = config(args)
    result = {"case": args.case, "mode": args.mode, "config": json.loads(json.dumps(cfg)), "checks": {}, "metrics": {}}
    if args.reference:
        ref = json.loads(args.reference.read_text())
        if ref["case"] != "hccl" or ref["config"] != result["config"] or not ref.get("complete"):
            raise ValueError("Supply a completed, matching HCCL run")
        if not args.check_only and not all(n in ref["metrics"] for n in ("2048", "4096")):
            raise ValueError("Performance comparison requires a timed HCCL reference")
        enable_fusion(cfg, args.case, moe_only=args.moe_only, moe_combine=args.moe_combine)
        result["moe_only"] = args.moe_only
        result["fuse_mixed"] = args.fuse_mixed
        result["moe_combine"] = args.moe_combine
        cfg["additional_config"]["memfabric_tp2"]["fuse_mixed"] = args.fuse_mixed
    if args.capture_moe:
        args.capture_moe.mkdir(parents=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    llm = LLM(**cfg)
    previous = {}
    combined = {}

    def snapshot(length):
        state = llm.collective_rpc("fusion_state", timeout=60)
        verify_coverage(state, previous, args.case, moe_only=args.moe_only, moe_combine=args.moe_combine)
        previous.update({r["rank"]: r["calls"] for r in state})
        if args.moe_combine != "off":
            for worker in state:
                counts = worker["combined"]
                before = combined.get(worker["rank"], {})
                if worker["moe_combine"] != args.moe_combine or any(
                    counts.get(f"moe.{i}", 0) <= before.get(f"moe.{i}", 0) for i in range(40)
                ):
                    raise RuntimeError(f"Missing MoE combine calls on rank {worker['rank']} for {length}")
                combined[worker["rank"]] = counts
        result.setdefault("workers", {})[length] = state

    try:
        greedy = SamplingParams(temperature=0, seed=0, ignore_eos=True, max_tokens=16)
        for n in ("2048", "4096"):
            if args.capture_moe:
                llm.collective_rpc("capture_moe", args=(str(args.capture_moe.resolve()), int(n)), timeout=60)
            batch = generate(llm, prompts(tokenizer, int(n)), greedy)
            if args.capture_moe and not all((args.capture_moe / f"moe-{n}-r{r}.pt").exists() for r in (0, 1)):
                raise RuntimeError(f"Missing mixed MoE inputs for {n}")
            result["checks"][n] = batch["tokens"]
            if args.reference:
                verify_tokens(ref["checks"][n], batch["tokens"], f"{args.case} {args.mode} {n} check")
            print("checked", args.case, n, flush=True)
            if args.reference:
                snapshot("check_" + n)
        if not args.check_only:
            for n in ("2048", "4096"):
                data = measure(llm, prompts(tokenizer, int(n)), greedy)
                for index, sample in enumerate(data["samples"], start=1):
                    verify_tokens(result["checks"][n], sample["tokens"], f"{args.case} {args.mode} {n} sample={index}")
                result["metrics"][n] = data
                if args.reference:
                    data["drop_pct"] = 100 * (1 - data["mean_ms"] / ref["metrics"][n]["mean_ms"])
                print(n, {k: v for k, v in data.items() if k != "samples"}, flush=True)
                if args.reference:
                    snapshot("timed_" + n)
        result["complete"] = True
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as output:
            json.dump(result, output, indent=2)
    finally:
        llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
