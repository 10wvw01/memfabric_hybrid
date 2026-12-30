"""Compare one complete HCCL/MC2/MemFabric offline suite per execution mode."""

import argparse
import json
from pathlib import Path
from statistics import mean


def summary(directory):
    files = ("hccl", "mc2", "fused")
    base, mc2, fused = runs = [json.loads((directory / f"{case}.json").read_text()) for case in files]
    for case, run in zip(files, runs, strict=True):
        if (
            not run["complete"]
            or run.get("fuse_mixed", False)
            or run["case"] != case
            or run["mode"] != base["mode"]
            or run["config"] != base["config"]
            or run["checks"] != base["checks"]
        ):
            raise ValueError(f"Mismatched {case} results in {directory}")
    for n in ("2048", "4096"):
        for run in runs:
            samples = run["metrics"][n]["samples"]
            if len(samples) != 5 or any(len(s["ttft_ms"]) != 10 or s["tokens"] != base["checks"][n] for s in samples):
                raise ValueError(f"Invalid timed output in {run['case']} at {n}")
        for run in (mc2, fused):
            state = run["workers"]["timed_" + n]
            if len(state) != 2 or any(r["bound"] != {"full": 10, "gdn": 30} or any(r["status"]) for r in state):
                raise ValueError(f"Unexpected projection coverage at {n}")
        for run in runs:
            samples = [s["ttft_ms"] for s in run["metrics"][n]["samples"]]
            first = mean(s[0] for s in samples)
            last = mean(s[-1] for s in samples)
            avg = mean(map(mean, samples))
            if abs(avg - run["metrics"][n]["mean_ms"]) > 1e-6:
                raise ValueError("Stored mean TTFT does not match samples")
            drop = 100 * (1 - avg / base["metrics"][n]["mean_ms"])
            yield run["mode"], n, run["case"], first, avg, last, drop


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args()
    print("mode,input,backend,first_ms,mean_ms,last_ms,drop_vs_hccl_pct")
    for directory in args.directories:
        for mode, length, case, first, avg, last, drop in summary(directory):
            print(f"{mode},{length},{case},{first:.2f},{avg:.2f},{last:.2f},{drop:.2f}")
