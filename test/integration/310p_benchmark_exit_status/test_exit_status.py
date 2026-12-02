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
    if (strcmp(mode, "peer_wait") == 0 || strcmp(mode, "topology") == 0) return 0;
    if (strcmp(mode, "copy_error") == 0 || strcmp(mode, "data_error") == 0 || strcmp(mode, "sdma_paths") == 0 || strcmp(mode, "readback_error") == 0) {
        int (*real_init)(const char *) = dlsym(RTLD_NEXT, "aclInit");
        return real_init(config);
    }
    return 107001;
}

int aclrtSetDevice(int device)
{
    if (strcmp(getenv("MF_BM_TEST_MODE"), "topology") == 0) return 0;
    if (strcmp(getenv("MF_BM_TEST_MODE"), "peer_wait") == 0) {
        if (device == atoi(getenv("MF_BM_DEVICE_START"))) return 107001;
        for (;;) pause();
    }
    int (*real_set)(int) = dlsym(RTLD_NEXT, "aclrtSetDevice");
    return real_set(device);
}

int aclrtGetDeviceCount(uint32_t *count)
{
    if (strcmp(getenv("MF_BM_TEST_MODE"), "topology") == 0) {
        *count = 1;
        for (const char *p = getenv("MF_BM_TEST_DEVICES"); *p != '\0'; ++p) {
            if (*p == ',') ++*count;
        }
        return 0;
    }
    int (*real_count)(uint32_t *) = dlsym(RTLD_NEXT, "aclrtGetDeviceCount");
    return real_count(count);
}

int aclrtGetPhyDevIdByLogicDevId(int32_t logical, int32_t *physical)
{
    if (strcmp(getenv("MF_BM_TEST_MODE"), "topology") == 0) {
        const char *p = getenv("MF_BM_TEST_DEVICES");
        for (int32_t i = 0; i < logical; ++i) {
            p = strchr(p, ',');
            if (p == NULL) return 107001;
            ++p;
        }
        *physical = atoi(p);
        return 0;
    }
    int (*real_map)(int32_t, int32_t *) = dlsym(RTLD_NEXT, "aclrtGetPhyDevIdByLogicDevId");
    return real_map(logical, physical);
}

int aclrtCreateStream(void **stream)
{
    if (strcmp(getenv("MF_BM_TEST_MODE"), "topology") == 0) return 107001;
    int (*real_create)(void **) = dlsym(RTLD_NEXT, "aclrtCreateStream");
    return real_create(stream);
}

static unsigned char *host_buffer = NULL;
static unsigned char *device_pool = NULL;

int aclrtMallocHost(void **ptr, size_t size)
{
    int (*real_malloc)(void **, size_t) = dlsym(RTLD_NEXT, "aclrtMallocHost");
    int result = real_malloc(ptr, size);
    if (result == 0 && strcmp(getenv("MF_BM_TEST_MODE"), "sdma_paths") == 0 && host_buffer == NULL) {
        host_buffer = *ptr;
    }
    return result;
}

int32_t smem_bm_gva_to_va(smem_bm_t handle, void *gva, smem_bm_mem_type_t mem_type, void **va)
{
    int32_t (*real_map)(smem_bm_t, void *, smem_bm_mem_type_t, void **) =
        dlsym(RTLD_NEXT, "smem_bm_gva_to_va");
    int32_t result = real_map(handle, gva, mem_type, va);
    if (result == 0 && strcmp(getenv("MF_BM_TEST_MODE"), "sdma_paths") == 0) {
        if (mem_type == SMEM_MEM_TYPE_LOCAL_DEVICE) device_pool = *va;
    }
    return result;
}

int32_t smem_bm_copy_batch(smem_bm_t handle, smem_batch_copy_params_t *params,
                          smem_bm_copy_type_t type, uint32_t flags)
{
    if (strcmp(getenv("MF_BM_TEST_MODE"), "copy_error") == 0) return -1;
    if (strcmp(getenv("MF_BM_TEST_MODE"), "sdma_paths") == 0) {
        bool is_put = type == SMEMB_COPY_H2G || type == SMEMB_COPY_L2G;
        unsigned char *base = type == SMEMB_COPY_L2G || type == SMEMB_COPY_G2L ? device_pool : host_buffer;
        if (base == NULL) return -1;
        for (uint32_t i = 0; i < params->batchSize; ++i) {
            void *local = is_put ? params->sources[i] : params->destinations[i];
            if (local != base + i * params->dataSizes[i]) return -1;
        }
    }
    int32_t (*real_copy)(smem_bm_t, smem_batch_copy_params_t *, smem_bm_copy_type_t, uint32_t) =
        dlsym(RTLD_NEXT, "smem_bm_copy_batch");
    return real_copy(handle, params, type, flags);
}

int32_t smem_bm_copy(smem_bm_t handle, smem_copy_params_t *params, smem_bm_copy_type_t type, uint32_t flags)
{
    if (strcmp(getenv("MF_BM_TEST_MODE"), "readback_error") == 0) return -1;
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

    def run_case(self, mode, hardware=False):
        env = os.environ.copy()
        env["MF_BM_TEST_MODE"] = mode
        env["MF_BM_DEVICE_START"] = str(ARGS.device_start)
        env["LD_PRELOAD"] = str(self.injector) + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
        command = [
            str(ARGS.binary),
            "-bw",
            "-t",
            "h2d" if hardware and mode != "sdma_paths" else "all",
            "-s",
            "4096",
            "-cc",
            "2",
            "-bs",
            "3",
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
        if mode in ("sdma_paths", "readback_error"):
            self.assertEqual(result.returncode, 0, output)
            self.assertIn("host_mem:pinned  device_mem:pool", output)
            directions = {"H2D", "D2H", "H2RD", "H2RH", "D2RD", "D2RH", "RH2D", "RH2H", "RD2D", "RD2H"}
            rows = [line.split() for line in output.splitlines() if line.split() and line.split()[0] in directions]
            self.assertEqual(len(rows), 16 if mode == "sdma_paths" else 2, output)
            expected = "0" if mode == "sdma_paths" else "-1"
            self.assertTrue(all(row[-1] == expected for row in rows), output)
        else:
            self.assertGreater(result.returncode, 0, output)
        return output

    def run_topology_case(self, physical_devices, size="4096", batch="1", pool="2097152"):
        env = os.environ.copy()
        env["MF_BM_TEST_MODE"] = "topology"
        env["MF_BM_TEST_DEVICES"] = ",".join(map(str, physical_devices))
        env["LD_PRELOAD"] = str(self.injector) + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
        command = [
            str(ARGS.binary),
            "-bw",
            "-t",
            "all",
            "-s",
            str(size),
            "-cc",
            "1",
            "-d",
            "0",
            "-ws",
            str(len(physical_devices)),
            "-lrs",
            str(len(physical_devices)),
            "-hbm-size",
            str(pool),
            "-dram-size",
            str(pool),
        ]
        if batch is not None:
            command.extend(["-bs", batch])
        result = subprocess.run(command, env=env, text=True, capture_output=True, timeout=10)
        output = result.stdout + result.stderr
        if ARGS.log_dir:
            name = "topology-" + "-".join(map(str, physical_devices)) + f"-size-{size}-batch-{batch}-pool-{pool}"
            (ARGS.log_dir / (name + ".log")).write_text(output)
            (ARGS.log_dir / (name + ".json")).write_text(
                json.dumps({"command": command, "devices": physical_devices, "exit": result.returncode}, indent=2)
            )
        self.assertEqual(result.returncode, 1, output)
        return output

    def test_complete_card_topologies_reach_stream_creation(self):
        for devices in [(4, 5), (4, 5, 6, 7), (0, 1, 6, 7), (7, 4, 6, 5)]:
            with self.subTest(devices=devices):
                output = self.run_topology_case(devices)
                self.assertIn("acl create stream failed", output)
                self.assertNotIn("device topology validation failed", output)

    def test_rejects_partial_cards_in_tp2_and_tp4(self):
        for devices in [(4, 6), (4, 5, 6, 8), (4, 6, 8, 10)]:
            with self.subTest(devices=devices):
                output = self.run_topology_case(devices)
                self.assertIn("topology requires TP2 on one card", output)
                self.assertNotIn("acl create stream failed", output)

    def test_rejects_duplicate_physical_die(self):
        output = self.run_topology_case((4, 5, 6, 6))
        self.assertIn("invalid physical device", output)
        self.assertNotIn("acl create stream failed", output)

    def test_auto_batch_uses_128mib_and_separate_pool_regions(self):
        for size in (2097152, 16777216):
            for batch in (None, "0"):
                with self.subTest(size=size, batch=batch):
                    output = self.run_topology_case((4, 5), size, batch, 268435456)
                    self.assertIn("acl create stream failed", output)
                    output = self.run_topology_case((4, 5), size, batch, 266338304)
                    self.assertIn("separate source and destination", output)
                    self.assertNotIn("acl create stream failed", output)

    def test_auto_batch_keeps_one_block_above_128mib(self):
        output = self.run_topology_case((4, 5), 268435456, None, 536870912)
        self.assertIn("acl create stream failed", output)
        output = self.run_topology_case((4, 5), 268435456, None, 534773760)
        self.assertIn("separate source and destination", output)

    def test_initialization_failure(self):
        output = self.run_case("init_error")
        self.assertIn("acl init failed", output)

    def test_child_terminated_by_signal(self):
        output = self.run_case("signal")
        self.assertIn("signal", output)

    def test_waitpid_retries_interruption(self):
        output = self.run_case("eintr")
        self.assertIn("exitCode=1", output)
        self.assertNotIn("waitpid failed", output)

    def test_waitpid_failure(self):
        output = self.run_case("wait_error")
        self.assertIn("waitpid failed", output)

    def test_failed_rank_terminates_waiting_peer(self):
        self.run_case("peer_wait")

    def test_copy_failure_rejects_incomplete_results(self):
        if not ARGS.hardware:
            self.skipTest("requires --hardware")
        output = self.run_case("copy_error", hardware=True)
        self.assertIn("incomplete results", output)

    def test_data_mismatch_fails(self):
        if not ARGS.hardware:
            self.skipTest("requires --hardware")
        output = self.run_case("data_error", hardware=True)
        self.assertIn("data check failed", output)

    def test_sdma_buffer_origins_and_layout(self):
        if not ARGS.hardware:
            self.skipTest("requires --hardware")
        self.run_case("sdma_paths", hardware=True)

    def test_readback_failure_retains_bandwidth(self):
        if not ARGS.hardware:
            self.skipTest("requires --hardware")
        self.run_case("readback_error", hardware=True)

    def test_rejects_nonlocal_or_unsupported_rank_configuration(self):
        for extra in [("-ws", "1", "-lrs", "1"), ("-ws", "8", "-lrs", "8"), ("-ws", "4", "-lrs", "2"), ("-rs", "1")]:
            with self.subTest(extra=extra):
                result = subprocess.run(
                    [str(ARGS.binary), "-bw", "-t", "all", *extra], text=True, capture_output=True, timeout=10
                )
                self.assertEqual(result.returncode, 1)
                self.assertIn("single node with 2 or 4 ranks", result.stderr)

    def test_pool_must_cover_source_and_destination(self):
        for size, batch in [("2097152", "1"), ("4096", "18446744073709551615")]:
            with self.subTest(size=size, batch=batch):
                result = subprocess.run(
                    [
                        str(ARGS.binary),
                        "-bw",
                        "-t",
                        "all",
                        "-s",
                        size,
                        "-bs",
                        batch,
                        "-hbm-size",
                        "2097152",
                        "-dram-size",
                        "2097152",
                    ],
                    text=True,
                    capture_output=True,
                    timeout=10,
                )
                self.assertEqual(result.returncode, 1)
                self.assertIn("separate source and destination", result.stderr)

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
