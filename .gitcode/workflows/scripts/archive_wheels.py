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

"""Archive the same wheels to OBS and the Ascend community artifact repository."""

import os
from pathlib import Path
import subprocess
import sys

from sync_ascend_artifacts import AscendArtifactRepository, SyncError, find_wheels
from wheel_version import release_version


def upload_obs(files, bucket, endpoint, access_key, secret_key):
    config = subprocess.run(
        ["obsutil", "config", f"-i={access_key}", f"-k={secret_key}", f"-e={endpoint}"],
        capture_output=True,
    )
    if config.returncode:
        raise SyncError(f"obsutil config failed for {bucket} (exit {config.returncode})")
    for relative, wheel in files.items():
        target = f"obs://{bucket}/pypi/packages/ascend/repos/pypi/{relative.as_posix()}"
        subprocess.run(["obsutil", "cp", str(wheel), target], check=True)


def main():
    tag = os.environ.get("RELEASE_TAG")
    version = release_version(tag) if tag else Path("VERSION").read_text(encoding="utf-8").strip()
    files = {}
    for component in ("memfabric-hybrid", "memfabric-hybrid-cpu"):
        root = Path("BeiMing_output") / component
        files.update(find_wheels(root, component, version, nightly=not tag))

    versions = {wheel.name.split("-")[1] for wheel in files.values()}
    if len(versions) != 1:
        raise SyncError(f"Expected one wheel version per build, found {sorted(versions)}")

    repository = AscendArtifactRepository()
    pending = repository.check(files)
    upload_obs(
        files,
        "ascend-ci-artifacts-staging",
        "obs.cn-southwest-2.myhuaweicloud.com",
        os.environ["AK_ASCEND"],
        os.environ["SK_ASCEND"],
    )
    upload_obs(
        files,
        "ascend-artifcat-packages",
        "obs.cn-north-4.myhuaweicloud.com",
        os.environ["AK_MIRRORS"],
        os.environ["SK_MIRRORS"],
    )
    repository.upload(files, pending)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError, SyncError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Error: {exc}")
