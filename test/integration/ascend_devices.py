# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Ascend device discovery and selection shared by BM and Trans integration tests."""

import logging
import os
import re
import subprocess
from contextlib import contextmanager
from pathlib import Path

LOG = logging.getLogger(__name__)
_CHIP_RULES = (("A2", ("Ascend910B",)), ("A3", ("Ascend910_93",)), ("A5", ("Ascend910_95", "Ascend950")))
_PROC_MEM_RE = re.compile(r"Process memory\(MB\):\s*(\d+)")
_HBM_USAGE_RE = re.compile(r"(\d+)\s*/\s*(\d+)\s*$")
_HCCP_PROCESS_RE = re.compile(r"device\s+hccp\s+process\s*:\s*(not\s+exist|exist)\b", re.IGNORECASE)
_HCCN_TOOL = Path("/usr/local/Ascend/driver/tools/hccn_tool")


@contextmanager
def _acl_runtime():
    import acl

    ret = acl.init()
    if ret != 0:
        raise RuntimeError(f"acl.init failed, ret={ret}")
    try:
        yield acl
    finally:
        ret = acl.finalize()
        if ret not in (None, 0):
            raise RuntimeError(f"acl.finalize failed, ret={ret}")


def detect_chip():
    with _acl_runtime() as acl:
        soc = acl.get_soc_name()
    return next((chip for chip, markers in _CHIP_RULES if any(marker in soc for marker in markers)), None)


def select_devices(chip, requested=None, *, count):
    """Return device indices in the process's current visibility order."""
    if count < 1:
        raise ValueError(f"Device count must be positive, got {count}")

    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if visible is not None:
        entries = visible.split(",")
        if not all(entry.isdecimal() for entry in entries) or len(set(map(int, entries))) != len(entries):
            raise ValueError(f"Invalid ASCEND_RT_VISIBLE_DEVICES={visible!r}; expected distinct device IDs")
        devices = list(range(count)) if requested is None else requested
        if max(devices) >= len(entries):
            raise ValueError(f"Device indices {devices} are out of range for ASCEND_RT_VISIBLE_DEVICES={visible!r}")
        return devices
    if requested is not None:
        return requested

    addresses = _device_addresses()
    status = _device_status(chip)
    idle, occupied = [], []
    for device, (card, chip_id, physical_id) in sorted(addresses.items()):
        healthy, hbm_used = status.get((card, chip_id), (False, None))
        if not healthy:
            LOG.warning("Ascend device is unhealthy or health is unknown, logical device=%d", device)
            continue
        query = ["-i", str(card)]
        if chip == "A3":
            query.extend(["-c", str(chip_id)])
        output = _command_output(["npu-smi", "info", "-t", "proc-mem", *query])
        if output is None:
            continue
        if _PROC_MEM_RE.search(output):
            is_idle = False
        elif "No process in device." in output:
            is_idle = _hccp_idle(physical_id)
        else:
            LOG.error("Cannot determine Ascend device occupancy, logical device=%d", device)
            continue
        if is_idle:
            idle.append(device)
            if len(idle) == count:
                return idle
        elif is_idle is False and hbm_used is not None:
            occupied.append((hbm_used, device))

    fallback = sorted(occupied)[: count - len(idle)]
    selected = idle + [device for _, device in fallback]
    if len(selected) < count:
        LOG.error(
            "Cannot select %d Ascend devices, chip=%s, idle=%s, occupied HBM (MB)=%s",
            count,
            chip,
            idle,
            sorted(occupied),
        )
        return None
    LOG.info("Selected occupied Ascend devices by HBM usage (MB, logical device): %s", fallback)
    return selected


def _device_status(chip):
    output = _command_output(["npu-smi", "info"])
    if output is None:
        return {}
    _, header, rows = output.partition("HBM-Usage(MB)")
    if not header:
        LOG.error("npu-smi info is missing the HBM usage table")
        return {}

    status = {}
    card = None
    for line in rows.splitlines():
        if "Process memory(MB)" in line:
            break
        if line.startswith("+"):
            card = None
            continue
        columns = [part.strip() for part in line.strip().strip("|").split("|")]
        if len(columns) < 3:
            continue
        address = columns[0].split(maxsplit=1)
        # npu-smi prints a card's health and each chip's HBM usage on consecutive rows.
        if card is None:
            if address and address[0].isdecimal():
                card = int(address[0])
                healthy = columns[-2] == "OK"
            continue
        if chip != "A3" or (address and address[0].isdecimal()):
            chip_id = int(address[0]) if chip == "A3" else 0
            usage = _HBM_USAGE_RE.search(columns[-1])
            hbm_used = int(usage[1]) if usage and int(usage[2]) > 0 else None
            status[card, chip_id] = (healthy, hbm_used)
        card = None
    if not status:
        LOG.error("Cannot read Ascend health and HBM usage, chip=%s", chip)
    return status


def _device_addresses():
    output = _command_output(["npu-smi", "info", "-m"])
    if output is None:
        return {}
    rows = (re.split(r"\s{2,}|\t", line.strip()) for line in output.splitlines() if line.strip())
    columns = ("NPU ID", "Chip ID")
    header = next((row for row in rows if all(column in row for column in columns)), None)
    if header is None:
        LOG.error("Ascend device mapping is missing NPU or chip IDs")
        return {}
    card_col, chip_col = (header.index(column) for column in columns)
    physical_col = header.index("Chip Phy-ID") if "Chip Phy-ID" in header else card_col
    logical_col = header.index("Chip Logic ID") if "Chip Logic ID" in header else None
    logical_ids = _logical_ids_by_physical() if logical_col is None else {}
    addresses = {}
    for row in rows:
        if len(row) != len(header):
            continue
        ids = (row[card_col], row[chip_col], row[physical_col])
        if not all(value.isdecimal() for value in ids):
            continue
        card, chip_id, physical_id = map(int, ids)
        if logical_col is None:
            device = logical_ids.get(physical_id)
        else:
            device = int(row[logical_col]) if row[logical_col].isdecimal() else None
        if device is not None and Path(f"/dev/davinci{physical_id}").is_char_device():
            addresses[device] = (card, chip_id, physical_id)
    if not addresses:
        LOG.error("No usable Ascend devices could be mapped")
    return addresses


def _logical_ids_by_physical():
    logical_ids = {}
    with _acl_runtime() as acl:
        count, ret = acl.rt.get_device_count()
        if ret != 0:
            raise RuntimeError(f"acl.rt.get_device_count failed, ret={ret}")
        for device in range(count):
            physical_id, ret = acl.rt.get_phy_dev_id_by_logic_dev_id(device)
            if ret != 0:
                raise RuntimeError(f"Cannot map Ascend logical device {device} to a physical ID, ret={ret}")
            logical_ids[physical_id] = device
    return logical_ids


def _hccp_idle(physical_id):
    if not _HCCN_TOOL.is_file():
        LOG.warning("hccn_tool is unavailable in this environment; check HCCP occupancy on the host")
        return True
    tool = str(_HCCN_TOOL)
    card = str(physical_id)
    output = _command_output([tool, "-i", card, "-process", "-g"])
    if output is None:
        output = _command_output([tool, "-g", "-process", "-i", card])
    process = _HCCP_PROCESS_RE.search(output) if output is not None else None
    if process is None:
        LOG.error("Cannot determine HCCP occupancy, physical ID=%d", physical_id)
        return None
    return process[1].lower().startswith("not")


def _command_output(command):
    try:
        result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as exc:
        LOG.error("Device probe failed, command=%s error=%s", command, exc)
        return None
    if result.returncode:
        LOG.error(
            "Device probe failed, command=%s returncode=%d stderr=%s",
            command,
            result.returncode,
            result.stderr.strip()[:400],
        )
        return None
    return result.stdout
