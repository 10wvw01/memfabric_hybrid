import argparse
from contextlib import ExitStack
import itertools
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time

MODES = ("acl-sync", "acl-async", "acl-batch", "bm-single", "bm-batch", "bm-async", "bm-stream")


def arguments():
    parser = argparse.ArgumentParser(description="310P pinned/pageable Host 与导入设备池的直接拷贝诊断")
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--devices", type=int, nargs="+", required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[2 << 20, 16 << 20])
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--modes", nargs="+", choices=MODES)
    parser.add_argument("--backend", choices=("acl", "bm", "all"), default="all")
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--injector", type=Path, help="使用 310p_pool_fallback 的分配失败注入库验证 TP2 普通 DDR")
    args = parser.parse_args()
    if args.modes and args.backend != "all" and any(not mode.startswith(args.backend) for mode in args.modes):
        parser.error("--modes 需要属于所选 backend")
    if len(args.devices) not in (2, 4) or len(set(args.devices)) != len(args.devices):
        parser.error("--devices 需要两个或四个不同设备")
    if args.injector and len(args.devices) != 2:
        parser.error("普通 DDR 回退诊断使用 TP2 同卡双 die")
    if args.iterations < 1 or any(size <= 0 or size > 32 << 20 or size % 256 for size in args.sizes):
        parser.error("iterations 需要大于零，size 需要是 256 的倍数且至多 32 MiB")
    args.binary = args.binary.resolve(strict=True)
    if args.injector:
        args.injector = args.injector.resolve(strict=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    return args


def wait_workers(processes, directory):
    deadline = time.monotonic() + 240
    while any(process.poll() is None for process in processes):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"rank 进程超时，日志：{directory}")
        time.sleep(0.05)


def execute(args, size, directory, barrier):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        store = f"tcp://127.0.0.1:{listener.getsockname()[1]}"
    environment = dict(os.environ, MF_GROUP_JOIN_MAX_TIMEOUT="30")
    environment.pop("MF_TEST_P2P_OOM_DEVICE", None)
    if args.injector:
        environment.update(LD_PRELOAD=str(args.injector), MF_TEST_P2P_OOM_DEVICE="all")
    commands, processes = [], []
    with ExitStack() as outputs:
        try:
            for rank in range(len(args.devices)):
                command = [
                    str(args.binary),
                    str(rank),
                    ",".join(map(str, args.devices)),
                    str(size),
                    store,
                    str(barrier),
                    str(args.iterations),
                    args.backend,
                    ",".join(args.modes or ["all"]),
                ]
                commands.append(command)
                output = outputs.enter_context((directory / f"rank-{rank}.log").open("w"))
                processes.append(
                    subprocess.Popen(
                        command, stdout=output, stderr=subprocess.STDOUT, env=environment, start_new_session=True
                    )
                )
            wait_workers(processes, directory)
        finally:
            for process in processes:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            (directory / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
    return [process.returncode for process in processes]


def read_results(args, size, directory):
    records = []
    for rank in range(len(args.devices)):
        text = (directory / f"rank-{rank}.log").read_text()
        if args.injector and ("INJECT_P2P_OOM" not in text or "type=1 ret=0" not in text):
            raise RuntimeError(f"rank {rank} 缺少普通 DDR 回退记录：{directory}")
        for line in text.splitlines():
            if line.startswith("RESULT "):
                records.append(dict(item.split("=", 1) for item in line.split()[1:]))
    fields = ("rank", "peer", "host", "mode", "direction", "iteration")
    actual = {tuple(row[field] for field in fields) for row in records}
    modes = [
        mode
        for mode in MODES
        if (args.backend == "all" or mode.startswith(args.backend)) and (args.modes is None or mode in args.modes)
    ]
    pairs = ((rank, peer) for rank in range(len(args.devices)) for peer in range(len(args.devices)) if rank != peer)
    expected = {
        tuple(map(str, (rank, peer, host, mode, direction, iteration)))
        for (rank, peer), host, mode, direction, iteration in itertools.product(
            pairs, ("pageable", "pinned"), modes, ("H2RD", "RD2H"), range(args.iterations)
        )
    }
    if actual != expected or len(actual) != len(records):
        raise RuntimeError(f"结果缺失或重复：{len(records)}，预期 {len(expected)}，日志：{directory}")
    if any(int(row["bytes"]) != size for row in records):
        raise RuntimeError(f"数据校验失败：{directory}")
    return records


def main():
    args = arguments()
    results = []
    for size in args.sizes:
        directory = args.log_dir / f"bytes-{size}"
        directory.mkdir(exist_ok=False)
        result = {"bytes": size, "devices": args.devices, "backend": args.backend, "passed": False}
        results.append(result)
        try:
            with tempfile.TemporaryDirectory(prefix="barriers-", dir=directory) as barrier:
                result["exits"] = execute(args, size, directory, Path(barrier))
            result["records"] = read_results(args, size, directory)
            result["passed"] = all(code == 0 for code in result["exits"]) and all(
                row["wrong_words"] == "0" for row in result["records"]
            )
            status = "PASS" if result["passed"] else "FAIL"
            print(f"{status} devices={args.devices} bytes={size} records={len(result['records'])}", flush=True)
        except (RuntimeError, TimeoutError) as error:
            result["error"] = str(error)
            print(f"FAIL {error}", flush=True)
        finally:
            (args.log_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    return 0 if all(result["passed"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
