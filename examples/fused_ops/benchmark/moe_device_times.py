"""Compute paired MoE durations from CANN op_summary CSVs without double-counting two streams."""

import argparse
import csv
import gzip
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import mean, median, stdev


def read_tasks(path):
    compact = path / "device.csv.gz"
    if not compact.exists():
        sources = list(path.glob("**/op_summary*.csv"))
        if len(sources) != 1:
            raise ValueError(f"Expected one exported op_summary in {path}, found {sources}")
        with sources[0].open(encoding="utf-8-sig") as src, gzip.open(compact.with_suffix(".tmp"), "wt") as dst:
            writer = csv.writer(dst)
            for row in csv.DictReader(src):
                writer.writerow(
                    [
                        row[k].strip().strip('"')
                        for k in (
                            "Task Start Time(us)",
                            "Task Duration(us)",
                            "OP Type",
                            "Stream ID",
                            "Output Shapes",
                            "Task Type",
                            "Task ID",
                            "Input Shapes",
                        )
                    ]
                )
        compact.with_suffix(".tmp").rename(compact)
    with gzip.open(compact, "rt") as fp:
        rows = sorted(
            (Decimal(t), float(d), name, sid, shape, kind, task)
            for t, d, name, sid, shape, kind, task, _ in csv.reader(fp)
            if t not in ("N/A", "") and d not in ("N/A", "") and not name.startswith("Hybm")
        )
    return [(float(t - rows[0][0]), *rest) for t, *rest in rows]


def measure(ops):
    ar = [x for x in ops if x[2].lower() == "hcom_allreduce_"]
    calc = [x for x in ops if x[2] == "MemfabricMoeCombine"]
    overlap = sum(max(0, min(a[0] + a[1], b[0] + b[1]) - max(a[0], b[0])) for a in ar for b in calc)
    return {
        "span": max(t + duration for t, duration, *_ in ops) - min(x[0] for x in ops),
        "ar": sum(x[1] for x in ar),
        "compute": sum(x[1] for x in calc),
        "overlap": overlap,
        "unpermute": sum(x[1] for x in ops if x[2] == "MoeTokenUnpermute"),
        "mul_add": sum(x[1] for x in ops if x[2] in ("Mul", "Add")),
        "tail": sum(x[1] for x in ops if x[2] == "MemfabricMoeAllReduce"),
    }


def verify_tasks(case, ops):
    counts = Counter(x[2] for x in ops)
    calls = int(case[1:]) if case[0] == "C" else 1
    ar = sum(count for key, count in counts.items() if key.lower() == "hcom_allreduce_")
    if ar != (calls if case[0] in "ABC" else 0):
        raise ValueError((case, counts))
    if counts["MemfabricMoeCombine"] != (0 if case in ("A", "T", "native") else calls):
        raise ValueError((case, counts))
    if counts["MoeTokenUnpermute"] != int(case in ("A", "T", "native")):
        raise ValueError((case, counts))
    if counts["MemfabricMoeAllReduce"] != int(case == "T"):
        raise ValueError((case, counts))


def read_rank(path, rank):
    order = json.loads((path / f"tasks{rank}.json").read_text())
    rows = read_tasks(path / f"r{rank}")
    positions = {
        int(x[4]): i
        for i, x in enumerate(rows)
        if x[2] == "TensorMove" and x[4].isdigit() and 50000 <= int(x[4]) < 131072
    }
    samples = {}
    for size, key, start, count in order:
        grouped = start == 3 and count == 5
        block = rows[positions[size] + 1 : positions[size + 8]]
        if not block or len(block) % (count + 3):
            raise ValueError((key, start, count, Counter(x[2] for x in block)))
        stride = len(block) // (count + 3)
        for j in range(3, 3 + count):
            ops = block[j * stride : (j + 1) * stride]
            verify_tasks(key.split("/")[-1], ops)
            sample = (key, j - 3, 0) if grouped else (key, start, j - 3)
            if sample in samples:
                raise ValueError(f"Duplicate sample {sample}")
            samples[sample] = measure(ops)
    return samples


def summarize(path, ranks):
    if len(ranks) == 2 and ranks[0].keys() != ranks[1].keys():
        raise ValueError("Different sampling order or cases on the two ranks")
    data = {}
    detail = []
    for k in ranks[0]:
        rank = max(range(len(ranks)), key=lambda i: ranks[i][k]["span"])
        detail.append(dict(key=k[0], iteration=k[1], repeat=k[2], rank=rank, **ranks[rank][k]))
    with (path / "samples.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=detail[0].keys())
        writer.writeheader()
        writer.writerows(detail)
    for key in sorted({v["key"] for v in detail}, reverse=True):
        samples = [v for v in detail if v["key"] == key]
        rounds = [mean(v["span"] for v in samples if v["iteration"] == i) for i in range(5)]
        data[key] = {k: mean(v[k] for v in samples) for k in list(samples[0])[4:]}
        data[key].update(sd=stdev(rounds), median=median(rounds), rounds=rounds)
        v = data[key]
        print(f"{key:15s} {v['span']:8.2f} ± {v['sd']:6.2f}  HCCL={v['ar']:.2f}  overlap={v['overlap']:.2f}")
    (path / "summary.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    summarize(args.path, [read_rank(args.path, r) for r in range(1 if args.single else 2)])
