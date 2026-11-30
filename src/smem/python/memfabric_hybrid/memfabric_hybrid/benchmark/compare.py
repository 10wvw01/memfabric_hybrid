# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CLI for offline comparison and single-host benchmark replay."""

import argparse
import sys
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .common.result import BenchmarkResult


def parse_args(argv, *, parse_benchmark):
    """Parse compare options. Fresh runs use the parent CLI's benchmark parser."""
    parser = argparse.ArgumentParser(prog="mfcli benchmark compare")
    parser.add_argument("--base", type=Path, required=True, help="reference benchmark JSON")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--current", type=Path, help="compare an existing result offline")
    source.add_argument("--result", type=Path, help="save the fresh benchmark result")
    parser.add_argument("--device", help="local device selection for a fresh run")
    parser.add_argument("--nic", help="local NIC endpoint for a fresh run")
    parser.add_argument("--local-ip", help="local Trans control address for a fresh run")
    parser.add_argument("--threshold", default="5", help="regression threshold in percent (default: 5)")
    parser.add_argument("--display", choices=("percent", "delta", "both"), default="percent")
    args = parser.parse_args(argv)
    try:
        args.threshold = Decimal(args.threshold)
    except InvalidOperation:
        parser.error("--threshold must be a decimal number")
    if not args.threshold.is_finite() or not 0 < args.threshold <= 100:
        parser.error("--threshold must be greater than 0 and at most 100")
    if args.current and any(value is not None for value in (args.device, args.nic, args.local_ip)):
        parser.error("--device, --nic and --local-ip apply only to fresh runs")
    args.parse_benchmark = parse_benchmark
    args.handler = run
    return args


def run(args) -> int:
    try:
        base = BenchmarkResult.load(args.base)
        if args.current:
            return base.compare(BenchmarkResult.load(args.current), args.display, args.threshold)
        from .benchmark import run as run_benchmark

        if args.result and (
            args.result.resolve() == args.base.resolve() or (args.result.exists() and args.result.samefile(args.base))
        ):
            raise ValueError("--result must differ from --base")
        if args.result and (not args.result.parent.is_dir() or args.result.is_dir()):
            raise ValueError("--result must name a file in an existing directory")
        options = base.replay_options(device=args.device, nic=args.nic, local_ip=args.local_ip)
        with tempfile.TemporaryDirectory() as directory:
            current = args.result or Path(directory) / "current.json"
            replay = args.parse_benchmark(options + ["--result", str(current)])
            if run_benchmark(replay, baseline=base):
                print("[compare] benchmark execution failed", file=sys.stderr)
                return 2
            return base.compare(BenchmarkResult.load(current), args.display, args.threshold)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, InvalidOperation) as error:
        print(f"[compare] {error}", file=sys.stderr)
        return 2
