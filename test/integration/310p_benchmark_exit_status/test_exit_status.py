#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
# http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""检查310P benchmark的主进程退出码。

用法：python3 test_exit_status.py --binary /path/to/bm_perf_benchmark_310p
需要C编译器及benchmark依赖库。--hardware额外检查拷贝失败和数据不一致，可用--device-start选择设备。
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

INJECTOR_SOURCE = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <stdbool.h>
#include "smem_bm_def.h"

int aclInit(const char *config)
{
    (void)config;
    if (strcmp(getenv("MF_BM_TEST_MODE"), "signal") == 0) {
        raise(SIGTERM);
    }
    const char *mode = getenv("MF_BM_TEST_MODE");
    if (strcmp(mode, "peer_wait") == 0) return 0;
    if (strcmp(mode, "copy_error") == 0 || strcmp(mode, "data_error") == 0) {
        int (*real_init)(const char *) = dlsym(RTLD_NEXT, "aclInit");
        return real_init(config);
    }
    return 107001;
}

int aclrtSetDevice(int device)
{
    if (strcmp(getenv("MF_BM_TEST_MODE"), "peer_wait") == 0) {
        if (device == atoi(getenv("MF_BM_DEVICE_START"))) return 107001;
        for (;;) pause();
    }
    int (*real_set)(int) = dlsym(RTLD_NEXT, "aclrtSetDevice");
    return real_set(device);
}

int32_t smem_bm_copy_batch(smem_bm_t handle, smem_batch_copy_params_t *params,
                          smem_bm_copy_type_t type, uint32_t flags)
{
    if (strcmp(getenv("MF_BM_TEST_MODE"), "copy_error") == 0) return -1;
    int32_t (*real_copy)(smem_bm_t, smem_batch_copy_params_t *, smem_bm_copy_type_t, uint32_t) =
        dlsym(RTLD_NEXT, "smem_bm_copy_batch");
    return real_copy(handle, params, type, flags);
}

int32_t smem_bm_copy(smem_bm_t handle, smem_copy_params_t *params, smem_bm_copy_type_t type, uint32_t flags)
{
    int32_t (*real_copy)(smem_bm_t, smem_copy_params_t *, smem_bm_copy_type_t, uint32_t) =
        dlsym(RTLD_NEXT, "smem_bm_copy");
    int32_t result = real_copy(handle, params, type, flags);
    if (result == 0 && strcmp(getenv("MF_BM_TEST_MODE"), "data_error") == 0) {
        ((unsigned char *)params->dest)[0] ^= 1;
    }
    return result;
}

pid_t waitpid(pid_t pid, int *status, int options)
{
    static int interrupted = 0;
    const char *mode = getenv("MF_BM_TEST_MODE");
    if (strcmp(mode, "eintr") == 0 && !interrupted) {
        interrupted = 1;
        errno = EINTR;
        return -1;
    }
    pid_t (*real_waitpid)(pid_t, int *, int) = dlsym(RTLD_NEXT, "waitpid");
    pid_t result = real_waitpid(pid, status, options);
    if (strcmp(mode, "wait_error") == 0 && result > 0) {
        errno = ECHILD;
        return -1;
    }
    return result;
}
"""


class BenchmarkExitStatusTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="bm-310p-exit-")
        cls.injector = Path(cls.temp.name) / "injector.so"
        subprocess.run(
            [
                "cc",
                "-shared",
                "-fPIC",
                "-I",
                str(Path(__file__).resolve().parents[3] / "src/smem/include/host"),
                "-x",
                "c",
                "-",
                "-o",
                str(cls.injector),
                "-ldl",
            ],
            input=INJECTOR_SOURCE,
            text=True,
            check=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def run_failure(self, mode, hardware=False):
        env = os.environ.copy()
        env["MF_BM_TEST_MODE"] = mode
        env["MF_BM_DEVICE_START"] = str(ARGS.device_start)
        env["LD_PRELOAD"] = str(self.injector) + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
        command = [
            str(ARGS.binary),
            "-bw",
            "-t",
            "h2d" if hardware else "all",
            "-s",
            "4096",
            "-cc",
            "1",
            "-d",
            str(ARGS.device_start),
            "-ws",
            "2",
            "-lrs",
            "2",
            "-ip",
            "tcp://127.0.0.1:29731",
            "-hbm-size",
            "268435456",
            "-dram-size",
            "2097152",
        ]
        result = subprocess.run(command, env=env, text=True, capture_output=True, timeout=30)
        output = result.stdout + result.stderr
        if ARGS.log_dir:
            (ARGS.log_dir / (mode + ".log")).write_text(output)
            (ARGS.log_dir / (mode + ".json")).write_text(
                json.dumps({"command": command, "exit": result.returncode}, indent=2)
            )
        self.assertGreater(result.returncode, 0, output)
        return output

    def test_initialization_failure(self):
        output = self.run_failure("init_error")
        self.assertIn("acl init failed", output)

    def test_child_terminated_by_signal(self):
        output = self.run_failure("signal")
        self.assertIn("signal", output)

    def test_waitpid_retries_interruption(self):
        output = self.run_failure("eintr")
        self.assertIn("exitCode=1", output)
        self.assertNotIn("waitpid failed", output)

    def test_waitpid_failure(self):
        output = self.run_failure("wait_error")
        self.assertIn("waitpid failed", output)

    def test_failed_rank_terminates_waiting_peer(self):
        self.run_failure("peer_wait")

    def test_copy_failure_rejects_incomplete_results(self):
        if not ARGS.hardware:
            self.skipTest("requires --hardware")
        output = self.run_failure("copy_error", hardware=True)
        self.assertIn("incomplete results", output)

    def test_data_mismatch_fails(self):
        if not ARGS.hardware:
            self.skipTest("requires --hardware")
        output = self.run_failure("data_error", hardware=True)
        self.assertIn("data check failed", output)

    def test_help_succeeds(self):
        result = subprocess.run([str(ARGS.binary), "--help"], text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--device-start", type=int, default=0)
    parser.add_argument("--hardware", action="store_true")
    ARGS = parser.parse_args()
    ARGS.binary = ARGS.binary.resolve(strict=True)
    if ARGS.log_dir:
        ARGS.log_dir.mkdir(parents=True, exist_ok=True)
    unittest.main(argv=[__file__], verbosity=2)
