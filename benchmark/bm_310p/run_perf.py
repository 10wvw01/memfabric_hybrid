#!/usr/bin/env python3
"""Run two-rank BM bandwidth cases and save commands, raw logs and validated results."""

import argparse
import itertools
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

DIRECTIONS = {"H2D", "D2H", "H2RD", "H2RH", "D2RD", "D2RH", "RH2D", "RH2H", "RD2D", "RD2H"}


def parse_results(output, device_start):
    rows = []
    for line in output.splitlines():
        fields = line.split()
        if not fields or fields[0] not in DIRECTIONS:
            continue
        if len(fields) != 9:
            raise ValueError(f"invalid result row: {line}")
        kind, pool, device, rank, total_kib, total_us, _, bandwidth, mismatches = fields
        row = {
            "direction": kind,
            "pool": pool,
            "device": int(device),
            "rank": int(rank),
            "total_kib": int(total_kib),
            "total_us": int(total_us),
            "bandwidth_gb_s": float(bandwidth),
            "mismatches": int(mismatches),
        }
        if row["mismatches"] != 0 or row["total_us"] <= 0:
            raise ValueError(f"data or timing check failed: {line}")
        if row["device"] != device_start + row["rank"]:
            raise ValueError(f"unexpected device: {line}")
        rows.append(row)
    expected = {(direction, rank) for direction in DIRECTIONS for rank in range(2)}
    if len(rows) != 20 or {(row["direction"], row["rank"]) for row in rows} != expected:
        raise ValueError(f"expected 20 distinct direction/rank rows, received {len(rows)}")
    return rows


def run_case(args, size, host_mem, repeat):
    name = f"size-{size}-{host_mem}-repeat-{repeat}"
    command = [
        str(args.binary),
        "-bw",
        "-t",
        "all",
        "-s",
        str(size),
        "-cc",
        str(args.copy_count),
        "-wc",
        str(args.warmup_count),
        "-bs",
        "1",
        "-d",
        str(args.device_start),
        "-ws",
        "2",
        "-lrs",
        "2",
        "-hbm-size",
        str(args.hbm_size),
        "-dram-size",
        str(args.dram_size),
        "-hm",
        host_mem,
        "-ip",
        f"tcp://127.0.0.1:{args.port}",
    ]
    record = {"command": command, "size": size, "host_mem": host_mem, "repeat": repeat}
    log = args.log_dir / f"{name}.log"
    with log.open("w") as output:
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            record["exit"] = process.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            record["exit"] = process.returncode
            record["error"] = f"timed out after {args.timeout}s"
    if record["exit"] == 0:
        try:
            record["rows"] = parse_results(log.read_text(), args.device_start)
        except ValueError as error:
            record["error"] = str(error)
    else:
        record.setdefault("error", f"benchmark exited with {record['exit']}")
    (args.log_dir / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{'FAIL' if 'error' in record else 'PASS'} {name}: {log}", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--device-start", type=int, required=True, help="ranks use this device and the next device")
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", type=int, default=[2097152, 16777216])
    parser.add_argument("--host-mem", nargs="+", choices=["pinned", "pageable"], default=["pinned", "pageable"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--copy-count", type=int, default=100)
    parser.add_argument("--warmup-count", type=int, default=5)
    parser.add_argument("--hbm-size", type=int, default=268435456)
    parser.add_argument("--dram-size", type=int, default=16777216)
    parser.add_argument("--port", type=int, default=28620)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    args.binary = args.binary.resolve(strict=True)
    if min(args.repeats, args.copy_count, *args.sizes) <= 0 or args.warmup_count < 0:
        parser.error("repeats, copy-count and sizes must be positive; warmup-count must be nonnegative")
    if max(args.sizes) > min(args.hbm_size, args.dram_size):
        parser.error("pool sizes must cover the largest transfer")
    if shutil.disk_usage("/dev/shm").free < args.dram_size * 2:
        parser.error("/dev/shm has insufficient space for both DRAM pools")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    records = [
        run_case(args, size, host, repeat)
        for size, host, repeat in itertools.product(args.sizes, args.host_mem, range(1, args.repeats + 1))
    ]
    (args.log_dir / "results.json").write_text(json.dumps(records, indent=2) + "\n")
    return int(any("error" in record for record in records))


if __name__ == "__main__":
    sys.exit(main())
