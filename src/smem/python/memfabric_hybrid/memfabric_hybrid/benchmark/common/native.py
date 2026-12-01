# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Native logging and return-code checks shared by benchmark backends."""

import logging
import sys
import time

import memfabric_hybrid as mf

from . import PYTHON_LOG_LEVELS

_QUIET_LEVELS = {3: "ERROR", 4: "FATAL"}


def _quiet_native_log(level, message):
    # Native TRACE (5) passes the numeric ERROR threshold.
    name = _QUIET_LEVELS.get(level)
    if name is not None:
        sys.stdout.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {name} {message}\n")
        sys.stdout.flush()


def configure_native_logging(log_level):
    """Call before mf.initialize() so that initialization output is filtered too."""
    require_ok(mf.set_log_level(3 if log_level is None else log_level), "mf.set_log_level")
    if log_level is None:
        require_ok(mf.set_extern_logger(_quiet_native_log), "mf.set_extern_logger")


def configure_worker_logging(log_level):
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger().setLevel(PYTHON_LOG_LEVELS[log_level])


def require_ok(ret, operation):
    if ret != 0:
        raise RuntimeError(f"{operation} failed, ret={ret}, detail={mf.get_last_err_msg()}")
