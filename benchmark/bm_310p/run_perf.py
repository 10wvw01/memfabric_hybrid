#!/usr/bin/env python3
"""Run the fixed single-node BM pool-copy matrix and retain each command, log and exit status."""

import argparse
import itertools
import json
from pathlib import Path
import subprocess

COMMON_ARGS = ("-bw -cc 100 -bs 1 -hbm-size 268435456 -ip tcp://127.0.0.1:28620").split()


def main():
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
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for size, kind, repeat in itertools.product((2097152, 16777216), ("all", "h2d", "d2h"), range(1, 4)):
        name = f"size-{size}-{kind}-repeat-{repeat}"
        command = [
            str(binary),
            *COMMON_ARGS,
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
            str(2 * size),
        ]
        log = args.log_dir / f"{name}.log"
        with log.open("w") as output:
            result = subprocess.run(
                ["timeout", "--kill-after=5s", "120s", *command], stdout=output, stderr=subprocess.STDOUT
            )
        records.append({"command": command, "exit": result.returncode, "log": str(log)})
        print(f"{'PASS' if result.returncode == 0 else 'FAIL'} {name}: {log}", flush=True)
    (args.log_dir / "results.json").write_text(json.dumps(records, indent=2) + "\n")
    return int(any(record["exit"] != 0 for record in records))


if __name__ == "__main__":
    raise SystemExit(main())
