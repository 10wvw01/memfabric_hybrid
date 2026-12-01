#!/usr/bin/env python3
"""Run the fixed two-rank BM matrix and retain each command, log and exit status."""

import argparse
import itertools
import json
from pathlib import Path
import subprocess

COMMON_ARGS = (
    "-bw -t all -cc 100 -bs 1 -ws 2 -lrs 2 -hbm-size 268435456 -dram-size 16777216 -ip tcp://127.0.0.1:28620"
).split()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--device-start", type=int, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for size, host, repeat in itertools.product((2097152, 16777216), ("pinned", "pageable"), range(1, 4)):
        name = f"size-{size}-{host}-repeat-{repeat}"
        command = [str(binary), *COMMON_ARGS, "-s", str(size), "-hm", host, "-d", str(args.device_start)]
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
