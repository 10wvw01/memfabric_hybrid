"""Run the 310P TP2/TP4 matrix and validate complete, successful CSV output."""

import argparse
import csv
import math
import os
from pathlib import Path
import signal
import shlex
import statistics
import subprocess

KINDS = ("HOST_PINNED", "HOST_PAGEABLE", "HOST_POOL", "DEVICE_BUFFER", "DEVICE_POOL")
POOLS = {"HOST_POOL", "DEVICE_POOL"}
METRICS = ("bandwidth_GBps", "latency_mean_us", "latency_p50_us", "latency_p99_us")


def expected_cases(scope):
    cases = set()
    for source in KINDS:
        for destination in KINDS:
            if scope != "peer":
                cases.add(("local", source, destination))
            if scope != "local" and destination in POOLS:
                cases.add(("peer-write", source, destination))
            if scope != "local" and source in POOLS:
                cases.add(("peer-read", source, destination))
    return cases


def validate_row(row, rank, devices, args):
    scope, source, destination = row["scope"], row["source"], row["destination"]
    expected_source = (rank + 1) % len(devices) if scope == "peer-read" else rank
    expected_destination = (rank + 1) % len(devices) if scope == "peer-write" else rank
    expected_api = "BM" if source in POOLS or destination in POOLS else "ACL_CONTROL"
    expected = {
        "rank": rank, "device": devices[rank], "peer_device": devices[(rank + 1) % len(devices)],
        "source_rank": expected_source, "destination_rank": expected_destination,
        "source_pool": int(source in POOLS), "destination_pool": int(destination in POOLS),
        "bandwidth_bytes": args.bandwidth_bytes, "latency_bytes": args.latency_bytes,
        "bandwidth_iterations": args.bandwidth_iterations, "latency_iterations": args.latency_iterations,
        "api": expected_api, "status": "PASS", "error": 0, "phase": "latency",
    }
    for key, value in expected.items():
        if row[key] != str(value):
            raise ValueError(f"rank {rank} {scope} {source}->{destination}: {key}={row[key]}, expected {value}")
    for key in METRICS:
        value = float(row[key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"invalid {key}: {row}")
    if float(row["latency_p50_us"]) > float(row["latency_p99_us"]):
        raise ValueError(f"p50 exceeds p99: {row}")


def read_results(directory, devices, args):
    rows = []
    for rank in range(len(devices)):
        with (directory / f"rank-{rank}.csv").open(newline="") as stream:
            current = list(csv.DictReader(stream))
        actual = [(row["scope"], row["source"], row["destination"]) for row in current]
        if len(actual) != len(set(actual)) or set(actual) != expected_cases(args.scope):
            raise ValueError(f"rank {rank}: incomplete or duplicate case matrix")
        for row in current:
            validate_row(row, rank, devices, args)
        rows.extend(current)
    return rows


def run_once(binary, directory, args):
    directory.mkdir()
    command = [str(binary), "--output", str(directory)]
    for key in ("devices", "scope", "endpoint", "bandwidth_bytes", "latency_bytes",
                "bandwidth_iterations", "latency_iterations", "warmup"):
        command.extend(("--" + key.replace("_", "-"), str(getattr(args, key))))
    with (directory / "run.log").open("w") as log:
        log.write("command: " + shlex.join(command) + "\n")
        log.flush()
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True) as process:
            try:
                code = process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise RuntimeError(f"timeout: {directory / 'run.log'}") from None
    if code:
        raise RuntimeError(f"benchmark exited {code}: {directory / 'run.log'}")


def write_summary(directory, runs):
    with (directory / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*runs[0][0], "repeats"])
        writer.writeheader()
        for index, first in enumerate(runs[0]):
            row = dict(first)
            for key in METRICS:
                row[key] = f"{statistics.median(float(run[index][key]) for run in runs):.6f}"
            row["repeats"] = len(runs)
            writer.writerow(row)


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--scope", choices=("local", "peer", "both"), default="both")
    parser.add_argument("--endpoint", default="tcp://127.0.0.1:28820")
    parser.add_argument("--bandwidth-bytes", type=int, default=2097152)
    parser.add_argument("--latency-bytes", type=int, default=4096)
    parser.add_argument("--bandwidth-iterations", type=int, default=100)
    parser.add_argument("--latency-iterations", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    if args.repeats <= 0 or args.timeout <= 0:
        parser.error("repeats and timeout must be positive")
    return args


def main():
    args = parse()
    devices = [int(device) for device in args.devices.split(",")]
    if len(devices) not in (2, 4) or len(set(devices)) != len(devices) or any(d < 0 for d in devices):
        raise ValueError("--devices requires 2 or 4 distinct non-negative device IDs")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    runs = []
    for repeat in range(args.repeats):
        directory = args.output / f"run-{repeat + 1}"
        run_once(args.binary.resolve(), directory, args)
        rows = read_results(directory, devices, args)
        runs.append(rows)
        print(f"PASS run={repeat + 1} rows={len(rows)}", flush=True)
    write_summary(args.output, runs)
    print(f"summary={args.output / 'summary.csv'} (median across runs)", flush=True)


if __name__ == "__main__":
    main()
