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

"""Sync local wheels to the Ascend community artifact repository using the OBS directory layout."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import quote, urlsplit


PUBLIC = "https://ascend.devcloud.huaweicloud.com/pypi/"
DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "BeiMing_output"
COMPONENTS = ("memcache-hybrid", "memfabric-hybrid", "memfabric-hybrid-cpu")
MANAGEMENT_URL_ENV = "ASCEND_DEVCLOUD_PYPI_MANAGEMENT_URL"
USER_ENV = "ASCEND_DEVCLOUD_PYPI_USERNAME"
PASSWORD_ENV = "ASCEND_DEVCLOUD_PYPI_PASSWORD"


class SyncError(Exception):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def management_url():
    value = os.environ.get(MANAGEMENT_URL_ENV)
    if not value:
        raise SyncError(f"请配置 GitCode Actions 变量 {MANAGEMENT_URL_ENV}。")
    try:
        parsed = urlsplit(value)
    except ValueError:
        parsed = None
    if (
        parsed is None
        or parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or re.search(r'[\s\x00-\x1f\x7f"\\?#]', value)
    ):
        raise SyncError(f"{MANAGEMENT_URL_ENV} 须为不带凭据、查询参数或片段的 HTTPS 仓库地址。")
    return value.rstrip("/") + "/"


def curl_config(username, password):
    value = username + ":" + password
    if any(c in value for c in "\r\n\x00") or ":" in username:
        raise SyncError("用户名或密码包含不支持的字符。")
    # curl config is passed through stdin, never in the command line or a file.
    return 'user = "' + value.replace("\\", "\\\\").replace('"', '\\"') + '"\n'


def make_url(base, relative):
    return base + quote(relative.as_posix(), safe="/")


def curl_base(curl):
    return [curl, "--disable", "--silent", "--show-error", "--connect-timeout", "30", "--max-time", "900"]


def child_environment():
    return {key: value for key, value in os.environ.items() if key not in (MANAGEMENT_URL_ENV, USER_ENV, PASSWORD_ENV)}


def management_request(curl, auth, url, upload=None):
    args = curl_base(curl) + [
        "--config",
        "-",
        "--proto",
        "=https",
        "--globoff",
        "--write-out",
        "\nCODEX_HTTP_STATUS:%{http_code}",
    ]
    if upload is None:
        args.append("--head")
    else:
        args += ["--upload-file", str(upload)]
    config = f'{auth}url = "{url}"\n'
    result = subprocess.run(
        args, input=config, text=True, capture_output=True, encoding="utf-8", errors="replace", env=child_environment()
    )
    if result.returncode:
        raise SyncError(f"管理仓请求失败（curl {result.returncode}）。")
    body, marker, status = result.stdout.rpartition("\nCODEX_HTTP_STATUS:")
    if not marker or not status.isdigit():
        raise SyncError("管理仓返回了无法解析的状态。")
    return int(status), body


def remote_checksum(headers):
    # Only inspect the last HTTP response, after a possible proxy CONNECT.
    parts = re.split(r"(?im)^HTTP/\S+\s+\d+[^\r\n]*\r?\n", headers)
    for line in parts[-1].splitlines():
        name, sep, value = line.partition(":")
        if sep and name.lower() == "x-checksum-sha256":
            return value.strip().lower()
    return None


def verify_public(curl, url, expected):
    args = curl_base(curl) + ["--fail", "--location", "--proto", "=https", "--proto-redir", "=https", url]
    digest = hashlib.sha256()
    with tempfile.TemporaryFile() as error_file:
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=error_file, env=child_environment()) as proc:
            for block in iter(lambda: proc.stdout.read(1024 * 1024), b""):
                digest.update(block)
            code = proc.wait()
        error_file.seek(0)
        error = error_file.read().decode("utf-8", "replace").strip()
    if code:
        raise SyncError(f"公开地址下载失败（curl {code}）：{error}")
    if digest.hexdigest() != expected:
        raise SyncError("公开地址下载内容的 SHA-256 与本地文件不一致。")


def find_wheels(root, component, version, *, nightly=False, build=None):
    version_format = r"[0-9]+(?:\.[0-9]+)*"
    if not nightly and build is None:
        version_format += r"(?:rc[0-9]+)?"
    if not re.fullmatch(version_format, version):
        raise SyncError(f"无效的版本号：{version!r}")

    destination = Path(component) / version
    version_pattern = re.escape(version)
    if nightly:
        destination = Path("nightly") / component
        version_pattern += r"\.dev[0-9]+"
    elif build is not None:
        if not re.fullmatch(r"b[0-9]+", build):
            raise SyncError(f"无效的内测包构建号：{build!r}")
        version_pattern += re.escape("+" + build)

    distribution = component.replace("-", "_")
    wheel_prefix = re.compile(rf"{distribution}-{version_pattern}-")
    root = root.resolve()
    files = sorted(
        path for path in root.glob(f"{distribution}-*.whl") if path.is_file() and wheel_prefix.match(path.name)
    )
    if not files:
        raise SyncError(f"在 {root} 中未找到 {component} {version} 对应的 wheel，目标目录为 {destination}。")
    return {destination / path.name: path for path in files}


class AscendArtifactRepository:
    def __init__(self):
        self.management = management_url()
        username = os.environ.get(USER_ENV)
        password = os.environ.get(PASSWORD_ENV)
        if not username or not password:
            raise SyncError(f"请配置 GitCode Action 密钥 {USER_ENV} 和 {PASSWORD_ENV}。")
        self.curl = shutil.which("curl")
        if not self.curl:
            raise SyncError("找不到 curl，请先安装或将其加入 PATH。")
        self.auth = curl_config(username, password)

    def check(self, files):
        pending = []
        conflicts = []
        for rel, path in files.items():
            checksum = sha256(path)
            status, headers = management_request(self.curl, self.auth, make_url(self.management, rel))
            if status == 404:
                state = "待上传"
                pending.append((path, rel, checksum))
            elif status == 200:
                remote = remote_checksum(headers)
                if remote != checksum:
                    conflicts.append(rel)
                    state = "冲突或缺少远端 SHA-256"
                else:
                    state = "已存在且校验一致"
            else:
                raise SyncError(f"检查 {rel.as_posix()} 时返回 HTTP {status}，停止操作。")
            print(f"{state}: {rel.as_posix()}", flush=True)
        if conflicts:
            raise SyncError(f"发现 {len(conflicts)} 个同名冲突或无法校验的文件，未上传任何文件。")
        return pending

    def upload(self, files, pending):
        for path, rel, checksum in pending:
            status, body = management_request(self.curl, self.auth, make_url(self.management, rel), upload=path)
            if status not in (200, 201):
                raise SyncError(f"上传 {rel.as_posix()} 返回 HTTP {status}；请重新检查目标状态后再重试。")
            try:
                remote = json.loads(body).get("checksums", {}).get("sha256", "").lower()
            except (ValueError, AttributeError):
                remote = ""
            if remote != checksum:
                raise SyncError(f"上传 {rel.as_posix()} 后管理仓 SHA-256 缺失或不匹配。")
            print(f"上传并校验成功: {rel.as_posix()}", flush=True)
        for rel, path in files.items():
            verify_public(self.curl, make_url(PUBLIC, rel), sha256(path))
            print(f"公开下载校验成功: {rel.as_posix()}", flush=True)
        print(f"完成：新上传 {len(pending)} 个，公开下载校验通过 {len(files)} 个。")


def main():
    parser = argparse.ArgumentParser(description="按 OBS 相对目录将本地 wheel 同步到 Ascend 社区制品仓。")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="本次构建归档到 OBS 的 wheel 所在目录")
    parser.add_argument("--component", choices=COMPONENTS, required=True, help="当前仓库对应的 PyPI 包名")
    parser.add_argument("--version", required=True, help="基础版本号或正式发布版本号，例如 1.5.0")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", type=str.lower, help="内测包构建号，例如 b013")
    mode.add_argument("--nightly", action="store_true", help="同步 daily 构建生成的开发版本包")
    mode.add_argument("--release", action="store_true", help="同步 Git tag 对应的发布版本包")
    parser.add_argument("--apply", action="store_true", help="上传缺失文件并从公开地址下载校验，默认只检查")
    args = parser.parse_args()
    files = find_wheels(args.root, args.component, args.version, nightly=args.nightly, build=args.build)
    repository = AscendArtifactRepository()
    pending = repository.check(files)
    if args.apply:
        repository.upload(files, pending)
    else:
        print(f"检查完成：{len(pending)} 个待上传。添加 --apply 执行上传和公开下载校验。")


if __name__ == "__main__":
    try:
        main()
    except (SyncError, OSError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        sys.exit(1)
