#!/usr/bin/env python3
"""Run the fixed single-node BM pool-copy matrix and retain each command, log and exit status."""

import argparse
import itertools
import json
from pathlib import Path
import subprocess

COMMON_ARGS = ("-bw -hbm-size 268435456 -ip tcp://127.0.0.1:28620").split()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--device-start", type=int, required=True, help="First logical device in the selected topology")
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument(
        "--ranks",
        type=int,
        choices=(2, 4),
        default=2,
        help="TP2 selects both dies of one card; TP4 selects both dies of each of two cards",
    )
    parser.add_argument("--copy-count", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=0, help="0 uses upstream auto batch: max(1, 128MiB / size)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout-seconds", type=int, default=600, help="Time limit for each benchmark process")
    args = parser.parse_args()
    if args.copy_count <= 0 or args.batch_size < 0 or args.repeats <= 0 or args.timeout_seconds <= 0:
        parser.error("copy-count, repeats and timeout-seconds must be positive; batch-size must be non-negative")
    if any(
        size * (args.batch_size or max(1, (128 << 20) // size)) > (128 << 20)
        for size in (2097152, 16777216)
    ):
        parser.error("batch-size exceeds the 256MiB pool capacity for separate source and destination regions")
    return args


def main():
    args = parse_args()
    binary = args.binary.resolve(strict=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for size, kind, repeat in itertools.product((2097152, 16777216), ("all", "h2d", "d2h"), range(1, args.repeats + 1)):
        batch_size = args.batch_size or max(1, (128 << 20) // size)
        pool_size = ((2 * batch_size * size + (2 << 20) - 1) // (2 << 20)) * (2 << 20)
        name = f"size-{size}-{kind}-repeat-{repeat}"
        command = [
            str(binary),
            *COMMON_ARGS,
            "-cc",
            str(args.copy_count),
            "-bs",
            str(args.batch_size),
            "-t",
            kind,
            "-s",
            str(size),
            "-d",
            str(args.device_start),
            "-ws",
            str(args.ranks),
            "-lrs",
            str(args.ranks),
            "-dram-size",
            str(pool_size),
        ]
        log = args.log_dir / f"{name}.log"
        with log.open("w") as output:
            result = subprocess.run(
                ["timeout", "--kill-after=5s", f"{args.timeout_seconds}s", *command], stdout=output, stderr=subprocess.STDOUT
            )
        records.append({"command": command, "exit": result.returncode, "log": str(log)})
        print(f"{'PASS' if result.returncode == 0 else 'FAIL'} {name}: {log}", flush=True)
        if result.returncode != 0:
            break
    (args.log_dir / "results.json").write_text(json.dumps(records, indent=2) + "\n")
    return int(any(record["exit"] != 0 for record in records))


if __name__ == "__main__":
    raise SystemExit(main())
