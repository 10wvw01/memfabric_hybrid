# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Versioned bandwidth report shared by BM and Trans."""

import dataclasses
import json
import os
import platform
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from memfabric_hybrid.env_utils import get_ascend_home, get_benchmark_soc

SCHEMA_VERSION = 5


def requested_options(args):
    requested = {
        key: getattr(args, key)
        for key in (
            "backend",
            "direction",
            "device",
            "protocol",
            "block_size",
            "transfer_size",
            "batch_size",
            "copy_count",
            "warmup_count",
            "log",
        )
    }
    for key in ("ip", "nic"):
        endpoint = urlsplit(getattr(args, key))
        requested[key] = {"scheme": endpoint.scheme, "port": endpoint.port}
    requested["local_ip"] = "configured" if args.local_ip else "auto"
    return requested


def _fields(path):
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return {}
    fields = {}
    for line in lines:
        match = re.fullmatch(r"\s*([^:=]+?)\s*[:=]\s*(.+?)\s*", line)
        if match:
            fields[match[1].lower()] = match[2]
    return fields


def collect_environment():
    soc, generation = get_benchmark_soc()
    driver = _fields(Path("/usr/local/Ascend/driver/version.info"))
    cann_root = Path(get_ascend_home())
    cann_version = None
    for filename in (
        f"{platform.machine()}-linux/ascend_toolkit_install.info",
        "ascend_toolkit_install.info",
        "version.cfg",
        "version.info",
    ):
        cann_version = _fields(cann_root / filename).get("version")
        if cann_version:
            break
    mf = _fields(Path(__file__).resolve().parents[2] / "VERSION")
    commit = mf.get("git", "")
    return {
        "soc": soc,
        "generation": generation,
        "hdk_version": driver.get("package_version") or driver.get("version"),
        "cann_version": cann_version,
        "mf_version": mf.get("mf version"),
        "source_sha": commit if re.fullmatch(r"[0-9a-fA-F]{40}", commit) else None,
    }


def write_result(path, params, requested, matrix):
    path = Path(path)
    parameters = dataclasses.asdict(params)
    for field in ("store_url", "nic", "sync_host", "local_ip", "rank_start", "group", "device_indices", "devices"):
        del parameters[field]
    parameters["pair_count"] = params.group_size
    parameters["phases"] = [phase.name for phase in params.phases]
    parameters["batches"] = [
        {"block_size_bytes": size, "batch_size": params.batch_for(size)} for size in params.block_sizes
    ]

    report = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "environment": collect_environment(),
        "requested": requested,
        "parameters": parameters,
        "matrix": matrix,
    }
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / "report.json"
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
