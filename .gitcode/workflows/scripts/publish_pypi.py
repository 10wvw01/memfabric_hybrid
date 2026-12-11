#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from sync_ascend_artifacts import SyncError, sha256
from wheel_version import release_version


def published_hashes(version):
    try:
        with urlopen(f"https://pypi.org/pypi/memfabric-hybrid/{version}/json", timeout=30) as response:
            files = json.load(response)["urls"]
    except HTTPError as exc:
        if exc.code == 404:
            return {}
        raise
    return {item["filename"]: item["digests"]["sha256"] for item in files}


def missing_wheels(version, expected):
    published = published_hashes(version)
    missing = []
    for wheel, digest in expected.items():
        existing = published.get(wheel.name)
        if existing is None:
            missing.append(wheel)
        elif existing != digest:
            raise SyncError(f"PyPI already has a different file named {wheel.name}")
    return missing


def publish(tag):
    version = release_version(tag)
    wheels = []
    for arch in ("arm", "x86"):
        root = Path("BeiMing_output") / arch
        matches = sorted(root.glob(f"memfabric_hybrid-{version}-*.whl"))
        if not matches:
            raise SyncError(f"No memfabric-hybrid {version} wheels in {root}")
        wheels.extend(matches)

    subprocess.run([sys.executable, "-m", "twine", "check", *wheels], check=True)
    expected = {wheel: sha256(wheel) for wheel in wheels}
    pending = missing_wheels(version, expected)
    # PyPI may briefly return a partial file list just after an upload.
    if pending and len(pending) < len(wheels):
        time.sleep(5)
        pending = missing_wheels(version, expected)
    if not pending:
        print(f"All {len(wheels)} wheels already published with matching SHA-256.")
        return

    subprocess.run(
        [
            sys.executable,
            "-m",
            "twine",
            "upload",
            "--non-interactive",
            "--skip-existing",
            "--repository-url",
            "https://upload.pypi.org/legacy/",
            *pending,
        ],
        check=True,
    )

    # A skipped filename is safe only after its published digest matches.
    for attempt in range(12):
        if attempt:
            time.sleep(5)
        missing = missing_wheels(version, expected)
        if not missing:
            print(f"Verified SHA-256 for all {len(wheels)} published wheels.")
            return
    raise SyncError(f"Missing wheels on PyPI after upload: {[wheel.name for wheel in missing]}")


if __name__ == "__main__":
    try:
        publish(sys.argv[1])
    except (OSError, ValueError, SyncError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
