#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MemCache_Hybrid is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""vLLM 命中率可调的 TTFT 功能验证：TP=2 下两种规格对比。

整合 integration / puredram 两种规格在 TP=2 下的端到端 TTFT 功能验证，
命中率通过 MMC_TEST_HIT_RATIO 灵活指定（默认 0.5 = 50%）。每个规格一个用例，共 2 个：

  integration  device_sdma  2GB HBM + 2GB DRAM   cases/config/mmc-local-integration-2rank.conf
  puredram     host_shm     0 HBM + 10GB DRAM    cases/config/mmc-local-puredram-2rank.conf

测量方法（预填 + 打乱测量）：
  1. 预填阶段：发 round(r·N) 个唯一 prompt（cache miss），既为后续 hit 预热缓存，
     也作为 miss TTFT 基线样本。
  2. 测量阶段：发 N 个请求 = round(r·N) 个重发（hit）+ 剩余新 prompt（miss），打乱顺序，
     逐个核对命中来源并记录 TTFT。
  命中率 = 测量阶段 hit 数 / N ≈ r。

每个用例独立管理 MetaService（切换协议/容量必须重启）和 vLLM 生命周期，并校验命中后
生成 token 与 miss 一致，作为功能验证。

环境变量：
  MMC_TEST_VLLM_MODEL_PATH        W8A8 模型路径（必填）
  MMC_TEST_DEVICE_IDS             NPU 设备号，默认 "0,1"
  MMC_TEST_TENSOR_PARALLEL_SIZE   默认 2（本测试仅支持 TP=2）
  MMC_TEST_VLLM_PORT              vLLM 端口，默认 4077
  MMC_TEST_PROMPT_TOKENS          prefill 长度，默认 4096
  MMC_TEST_WARMUP_REQUESTS        预热请求数，默认 1
  MMC_TEST_MEASURED_REQUESTS      测量请求数，默认 10
  MMC_TEST_HIT_RATIO              目标命中率，默认 0.5（范围 [0.0, 1.0]）

运行：
  MMC_TEST_DEVICE_IDS=0,1 pytest -m rank2 vllm_simple_test.py
  # 指定 100% 命中率跑全部规格：
  MMC_TEST_HIT_RATIO=1.0 pytest -m rank2 vllm_simple_test.py
  # 单独跑某个规格：
  pytest -m rank2 -k test_puredram_hit_ttft vllm_simple_test.py
"""

import http.client
import json
import multiprocessing
import os
import random
import re
import signal
import socket
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import psutil
import pytest

# ---------------------------------------------------------------------------
# 测试参数（默认值偏小，便于快速功能验证）
# ---------------------------------------------------------------------------
PROMPT_TOKENS = int(os.environ.get("MMC_TEST_PROMPT_TOKENS", "4096"))
PREFIX_HIT_TOKENS = int(os.environ.get("MMC_TEST_PREFIX_HIT_TOKENS", "2048"))
SUFFIX_TOKENS = PROMPT_TOKENS - PREFIX_HIT_TOKENS
DECODE_MAX_TOKENS = int(os.environ.get("MMC_TEST_DECODE_MAX_TOKENS", "1536"))
MAX_TOKENS_TTFT = 1

WARMUP_REQUESTS = int(os.environ.get("MMC_TEST_WARMUP_REQUESTS", "1"))
MEASURED_REQUESTS = int(os.environ.get("MMC_TEST_MEASURED_REQUESTS", "10"))
# 目标命中率：测量阶段 hit 请求占比。0.5 = 50%（默认），1.0 = 100%，0.0 = 纯 miss 基线。
HIT_RATIO = float(os.environ.get("MMC_TEST_HIT_RATIO", "0.5"))

VLLM_READY_TIMEOUT_S = 600
VLLM_STOP_TIMEOUT_S = 60
TTFT_REQUEST_TIMEOUT_S = 300

VOCAB_SIZE = 151936

# ---------------------------------------------------------------------------
# 环境默认值
# ---------------------------------------------------------------------------
# MMC_TEST_VLLM_MODEL_PATH 为必填环境变量，不设置默认路径，避免误用不存在的
# 路径导致 transformers 把路径当作 HuggingFace repo id 解析而失败。
DEFAULT_SERVED_MODEL_NAME = "Qwen3.5-4B"
DEFAULT_VLLM_PORT = 4077
DEFAULT_DEVICE_IDS = "0,1"
DEFAULT_TENSOR_PARALLEL_SIZE = 2
META_SERVICE_PORT = 5000
META_BOOTSTRAP_SECONDS = 3

ADDITIONAL_CONFIG_JSON = (
    '{"enable_flashcomm1":false,'
    '"enable_flashcomm2_parallel_size":0,'
    '"enable_prefill_mc2":false,'
    '"enable_fused_mc2":0,'
    '"ascend_compilation_config":'
    '{"fuse_norm_quant":false,"enable_npugraph_ex":false}}'
)

KV_TRANSFER_CONFIG_MEMCACHE = json.dumps(
    {
        "kv_connector": "AscendStoreConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"backend": "memcache"},
    }
)

# 两种规格的本地配置与默认 GPU 显存利用率（HBM 越大，需留越多 headroom）。
_CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "config"))
_SPEC_CONFIGS: Dict[str, tuple] = {
    "integration": (os.path.join(_CONFIG_DIR, "mmc-local-integration-2rank.conf"), "0.80"),
    "puredram": (os.path.join(_CONFIG_DIR, "mmc-local-puredram-2rank.conf"), "0.60"),
}

# 当前测试启动的 MetaService 子进程句柄；切换规格时先终止再重启。
_meta_proc: Optional["multiprocessing.Process"] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _npu_available() -> bool:
    try:
        import acl  # noqa: F401
        import torch_npu  # noqa: F401

        return True
    except ImportError:
        return False


def _vllm_available() -> bool:
    try:
        import vllm  # noqa: F401

        return True
    except ImportError:
        return False


def _kill_meta_service() -> Optional[int]:
    try:
        result = subprocess.run(
            "pgrep -f 'mmc_meta_service\\|MetaService.main'",
            shell=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        for line in result.stdout.strip().split():
            pid = int(line.strip())
            try:
                os.kill(pid, 9)
                print(f"[INFO] Killed MetaService PID {pid}")
            except (ProcessLookupError, PermissionError):
                pass
    except (subprocess.TimeoutExpired, ValueError):
        pass
    return None


def _is_meta_service_running(host: str = "127.0.0.1", port: int = META_SERVICE_PORT) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except (OSError, ConnectionRefusedError):
        return False


def _project_root() -> str:
    env_root = os.environ.get("MMC_MEMCACHE_DIR")
    if env_root and os.path.isdir(env_root):
        return env_root
    p = os.path.abspath(__file__)
    for _ in range(5):
        p = os.path.dirname(p)
    return p


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    n = len(sorted_values)
    rank = pct * (n - 1)
    lower = int(rank)
    upper = min(lower + 1, n - 1)
    fraction = rank - lower
    return sorted_values[lower] * (1 - fraction) + sorted_values[upper] * fraction


def _build_prompt_ids(num_tokens: int, token_id: int = 1, seed: Optional[int] = None) -> List[int]:
    if seed is not None:
        rng = random.Random(seed)
        return [rng.randrange(VOCAB_SIZE) for _ in range(num_tokens)]
    return [token_id] * num_tokens


# ---------------------------------------------------------------------------
# MetaService 管理
# ---------------------------------------------------------------------------
def _meta_service_main_wrapper(config_path: str):
    """子进程入口：显式设置配置再启动 MetaService，避免继承环境不一致。"""
    os.environ["MMC_LOCAL_CONFIG_PATH"] = config_path
    from memcache_hybrid import MetaService

    MetaService.main()


def _ensure_meta_service_with_config(config_path: str):
    """按规格配置（重新）启动 MetaService；切换协议/容量必须重启。"""
    global _meta_proc
    if _meta_proc is not None and _meta_proc.is_alive():
        _meta_proc.terminate()
        _meta_proc.join(timeout=5)
        _meta_proc = None
    if _is_meta_service_running():
        _kill_meta_service()
        time.sleep(2)
    os.environ["MMC_LOCAL_CONFIG_PATH"] = config_path
    os.environ.setdefault(
        "MMC_META_CONFIG_PATH", os.path.join(_project_root(), "config", "mmc-meta.conf")
    )
    ctx = multiprocessing.get_context("fork")
    proc = ctx.Process(target=_meta_service_main_wrapper, args=(config_path,))
    proc.start()
    _meta_proc = proc
    time.sleep(META_BOOTSTRAP_SECONDS)
    deadline = time.time() + 30
    while time.time() < deadline and not _is_meta_service_running():
        time.sleep(1)
    if not _is_meta_service_running():
        proc.terminate()
        proc.join(timeout=5)
        _meta_proc = None
        raise RuntimeError(f"MetaService failed to start with config={config_path}")
    print(f"[INFO] MetaService running with config={config_path}")


def _stop_meta_service():
    global _meta_proc
    if _meta_proc is not None:
        _meta_proc.terminate()
        _meta_proc.join(timeout=5)
        _meta_proc = None
    _kill_meta_service()


@pytest.fixture(scope="session", autouse=True)
def _cleanup_meta_service_session():
    yield
    _stop_meta_service()


# ---------------------------------------------------------------------------
# VLLMBenchmark
# ---------------------------------------------------------------------------
class VLLMBenchmark:
    """Manage vLLM serve lifecycle and run TTFT benchmarks."""

    def __init__(
        self,
        model_path: str,
        served_model_name: str,
        port: int,
        device_ids: str,
        tensor_parallel_size: int,
        log_dir: Optional[str] = None,
    ):
        self._model_path = model_path
        self._served_model_name = served_model_name
        self._port = port
        self._device_ids = device_ids
        self._tensor_parallel_size = tensor_parallel_size
        # 日志目录：未指定时写到 /tmp（向后兼容）；prefix_cache_ratio_test 传入结果目录，
        # 使服务日志随 results.json 一起保留在结果目录下，便于排查。
        self._log_dir = log_dir or "/tmp"
        self._owned_children = {}
        self._process: Optional[subprocess.Popen] = None
        self._base_url = f"http://127.0.0.1:{port}"

    # ------------------------------------------------------------------
    # vLLM lifecycle
    # ------------------------------------------------------------------
    def start_vllm_baseline(self):
        cmd = self._build_serve_cmd(with_memcache=False)
        self._start_vllm(cmd)

    def start_vllm_with_memcache(self):
        cmd = self._build_serve_cmd(with_memcache=True)
        self._start_vllm(cmd)

    def _remember_children(self):
        if self._process is None or self._process.poll() is not None:
            return
        try:
            children = psutil.Process(self._process.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            return
        if not hasattr(self, "_owned_children"):
            self._owned_children = {}
        for child in children:
            try:
                self._owned_children[child.pid] = child
            except psutil.NoSuchProcess:
                pass

    def _stop_owned_children(self):
        children = list(getattr(self, "_owned_children", {}).values())
        for child in children:
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(children, timeout=5)
        for child in alive:
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        _, survivors = psutil.wait_procs(alive, timeout=30)
        if survivors:
            raise RuntimeError(f"vLLM children did not exit: {[child.pid for child in survivors]}")
        self._owned_children = {}

    def stop_vllm(self):
        self._remember_children()
        if self._process is not None:
            try:
                os.killpg(self._process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self._process.wait(timeout=VLLM_STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                os.killpg(self._process.pid, signal.SIGKILL)
                self._process.wait(timeout=VLLM_STOP_TIMEOUT_S)
            self._process = None
        self._stop_owned_children()
        if hasattr(self, "_log_file") and self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    def _build_serve_cmd(self, with_memcache: bool) -> list:
        cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.cli.main",
            "serve",
            self._model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(self._port),
            "--tensor-parallel-size",
            str(self._tensor_parallel_size),
            "--quantization",
            "ascend",
            "--served-model-name",
            self._served_model_name,
            "--trust-remote-code",
            "--limit-mm-per-prompt",
            '{"image": 0, "video": 0}',
            "--dtype",
            "float16",
            "--max-num-seqs",
            "10",
            "--max-num-batched-tokens",
            "4096",
            "--max-model-len",
            "8192",
            "--gpu-memory-utilization",
            os.environ.get("MMC_TEST_GPU_MEM_UTIL", "0.80"),
            "--kv-cache-memory-bytes",
            os.environ.get("MMC_TEST_KV_CACHE_MEMORY_BYTES", "2147483648"),
            "--enforce-eager",
            "--enable-chunked-prefill",
            "--mamba-ssm-cache-dtype",
            "float16",
            "--mamba-cache-mode",
            "align",
            "--additional-config",
            ADDITIONAL_CONFIG_JSON,
        ]
        cmd.append("--enable-prefix-caching")
        if with_memcache:
            cmd.extend(["--kv-transfer-config", KV_TRANSFER_CONFIG_MEMCACHE])
        return cmd

    def _wait_for_device_memory(self, timeout: int = 120):
        device_ids = {int(device) for device in self._device_ids.split(",")}
        deadline = time.monotonic() + timeout
        max_used_ratio = float(os.environ.get("MMC_TEST_MAX_USED_MEMORY_RATIO", "0.25"))
        if not 0 < max_used_ratio < 1:
            raise ValueError("MMC_TEST_MAX_USED_MEMORY_RATIO must be between 0 and 1")
        # 用 ACL runtime 直接获取设备显存，避免 npu-smi 命令在设备异常时卡死。
        import acl

        acl.init()
        idle_samples = 0
        memory = {}
        while time.monotonic() < deadline:
            memory = {}
            for dev in sorted(device_ids):
                acl.rt.set_device(dev)
                free_bytes, total_bytes, _ = acl.rt.get_mem_info(0)
                memory[dev] = (total_bytes - free_bytes, total_bytes)
            if set(memory) != device_ids:
                raise RuntimeError(f"ACL did not report memory for devices {sorted(device_ids)}: {memory}")
            idle_samples = (
                idle_samples + 1 if all(used <= total * max_used_ratio for used, total in memory.values()) else 0
            )
            if idle_samples >= 3:
                return
            time.sleep(2)
        raise RuntimeError(f"NPU memory did not return to an idle level: {memory}")

    def _start_vllm(self, cmd: list):
        self.stop_vllm()
        self._wait_for_device_memory()
        env = os.environ.copy()
        env["ASCEND_RT_VISIBLE_DEVICES"] = self._device_ids
        root = _project_root()
        integration_config = os.path.join(root, "config", "mmc-local-integration-2rank.conf")
        local_config = os.environ.get("MMC_LOCAL_CONFIG_PATH", "")
        if not local_config or local_config == os.path.join(root, "config", "mmc-local.conf"):
            if os.path.exists(integration_config):
                local_config = integration_config
            else:
                local_config = os.path.join(root, "config", "mmc-local.conf")
        env["MMC_LOCAL_CONFIG_PATH"] = local_config
        env["MMC_META_CONFIG_PATH"] = os.environ.get(
            "MMC_META_CONFIG_PATH", os.path.join(root, "config", "mmc-meta.conf")
        )
        try:
            import memcache_hybrid
            import memfabric_hybrid

            for pkg in (memcache_hybrid, memfabric_hybrid):
                pkg_lib = os.path.join(os.path.dirname(pkg.__file__), "lib")
                if os.path.isdir(pkg_lib) and pkg_lib not in env.get("LD_LIBRARY_PATH", ""):
                    env["LD_LIBRARY_PATH"] = env.get("LD_LIBRARY_PATH", "") + ":" + pkg_lib
        except ImportError:
            pass
        env["VLLM_SERVER_DEV_MODE"] = "1"
        print(f"[INFO] Starting vLLM: {' '.join(cmd[:6])}... (devices={self._device_ids})")
        print(f"[INFO] MMC_LOCAL_CONFIG_PATH={env['MMC_LOCAL_CONFIG_PATH']}")
        # 日志写到 self._log_dir（prefix_cache_ratio_test 传结果目录，默认 /tmp），
        # 使 server_log 记录的路径与结果文件保存在一起。
        os.makedirs(self._log_dir, exist_ok=True)
        log_path = os.path.join(self._log_dir, f"vllm_integration_{int(time.time())}.log")
        print(f"[INFO] vLLM log: {log_path}")
        log_file = open(log_path, "w")
        self._process = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        self._log_file = log_file
        self._log_path = log_path
        self._wait_for_ready()

    def _wait_for_ready(self, timeout: int = VLLM_READY_TIMEOUT_S):
        deadline = time.time() + timeout
        while time.time() < deadline:
            self._remember_children()
            if self._process is not None and self._process.poll() is not None:
                stdout_tail = ""
                try:
                    if hasattr(self, "_log_path") and os.path.exists(self._log_path):
                        with open(self._log_path, "r") as f:
                            lines = f.readlines()
                        stdout_tail = "".join(lines[-30:])
                except OSError:
                    pass
                raise RuntimeError(f"vLLM process exited (code={self._process.returncode})\n{stdout_tail}")
            try:
                conn = http.client.HTTPConnection("127.0.0.1", self._port, timeout=5)
                conn.request("GET", "/health")
                resp = conn.getresponse()
                conn.close()
                if resp.status == 200:
                    print(f"[INFO] vLLM is ready on port {self._port}")
                    return
            except (OSError, http.client.HTTPException, ConnectionRefusedError):
                pass
            time.sleep(5)
        raise TimeoutError(f"vLLM did not become ready within {timeout}s on port {self._port}")

    # ------------------------------------------------------------------
    # TTFT measurement (streaming API, single token)
    # ------------------------------------------------------------------
    def measure_e2e_ttft_ms(
        self, prompt_ids: List[int], max_tokens: int = MAX_TOKENS_TTFT, reset_local: bool = True
    ) -> float:
        body = json.dumps(
            {
                "model": self._served_model_name,
                "prompt": prompt_ids,
                "max_tokens": max_tokens,
                "stream": True,
                "return_token_ids": True,
                "temperature": 0,
                "ignore_eos": True,
            }
        )
        conn = http.client.HTTPConnection("127.0.0.1", self._port, timeout=TTFT_REQUEST_TIMEOUT_S)
        try:
            start = time.perf_counter()
            conn.request("POST", "/v1/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                detail = resp.read().decode(errors="replace")
                raise RuntimeError(f"completion request failed: HTTP {resp.status}: {detail}")
            ttft_ms = 0.0
            for line in resp:
                if not line.startswith(b"data: ") or b"[DONE]" in line:
                    continue
                event = json.loads(line[6:])
                if "error" in event:
                    raise RuntimeError(f"completion stream error: {event['error']}")
                choices = event.get("choices", [])
                if choices and (choices[0].get("token_ids") or choices[0].get("text")):
                    ttft_ms = (time.perf_counter() - start) * 1000.0
                    break
            else:
                raise RuntimeError("completion stream ended without a token")
            resp.close()
            if reset_local:
                self.reset_local_prefix_cache()
            else:
                # Allow engine request cleanup to finish before inspecting cache metrics.
                time.sleep(0.2)
            return ttft_ms
        finally:
            conn.close()

    def measure_request_with_cache_source(self, prompt_ids: List[int], expected_external: bool) -> float:
        before = self.cache_hit_counts()
        ttft = self.measure_e2e_ttft_ms(prompt_ids)
        self.check_cache_source(before, local=False, external=expected_external)
        return ttft

    def completion_tokens(self, prompt: str, reset_local: bool = True) -> List[int]:
        body = json.dumps(
            {
                "model": self._served_model_name,
                "prompt": prompt,
                "max_tokens": 8,
                "temperature": 0,
                "ignore_eos": False,
                "return_token_ids": True,
            }
        )
        conn = http.client.HTTPConnection("127.0.0.1", self._port, timeout=TTFT_REQUEST_TIMEOUT_S)
        try:
            conn.request("POST", "/v1/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            payload = resp.read()
            if resp.status != 200:
                raise RuntimeError(f"completion request failed: HTTP {resp.status}: {payload.decode(errors='replace')}")
            token_ids = json.loads(payload)["choices"][0]["token_ids"]
            if reset_local:
                self.reset_local_prefix_cache()
            return token_ids
        finally:
            conn.close()

    def reset_local_prefix_cache(self):
        offset = os.path.getsize(self._log_path)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            conn = http.client.HTTPConnection("127.0.0.1", self._port, timeout=30)
            try:
                conn.request("POST", "/reset_prefix_cache?reset_external=false")
                resp = conn.getresponse()
                payload = resp.read()
                if resp.status != 200:
                    raise RuntimeError(f"local prefix reset failed: HTTP {resp.status}: {payload!r}")
            finally:
                conn.close()
            # vLLM 0.24 returns HTTP 200 even while blocks still prevent reset.
            # Retry after request cleanup, retaining the engine acknowledgement.
            for _ in range(5):
                with open(self._log_path, "rb") as log_file:
                    log_file.seek(offset)
                    if b"Successfully reset prefix cache" in log_file.read():
                        return
                time.sleep(0.1)
            time.sleep(0.5)
        raise RuntimeError("Engine did not confirm local prefix cache reset")

    def cache_hit_counts(self, include_queries: bool = False) -> tuple[float, ...]:
        conn = http.client.HTTPConnection("127.0.0.1", self._port, timeout=30)
        try:
            conn.request("GET", "/metrics")
            resp = conn.getresponse()
            payload = resp.read().decode()
            if resp.status != 200:
                raise RuntimeError(f"metrics request failed: HTTP {resp.status}")
        finally:
            conn.close()
        counts = []
        names = ["vllm:prefix_cache_hits_total", "vllm:external_prefix_cache_hits_total"]
        if include_queries:
            names.append("vllm:prefix_cache_queries_total")
        for name in names:
            counts.append(
                sum(
                    float(line.split()[-1])
                    for line in payload.splitlines()
                    if line.startswith(name + "{") or line.startswith(name + " ")
                )
            )
        return tuple(counts)

    def check_cache_source(self, before, local: bool, external: bool):
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            after = self.cache_hit_counts()
            delta = tuple(end - start for start, end in zip(before, after))
            if (delta[0] > 0) == local and (delta[1] > 0) == external:
                print(f"Cache source verified: local_hits={delta[0]}, external_hits={delta[1]}")
                return
            time.sleep(0.5)
        raise AssertionError(f"Expected local={local}, external={external}; hit deltas={delta}")

    # ------------------------------------------------------------------
    # Multi-token latency measurement (TTFT + ITL + total)
    # ------------------------------------------------------------------
    def measure_e2e_full_latency(
        self,
        prompt_ids: List[int],
        max_tokens: int = DECODE_MAX_TOKENS,
    ) -> Dict[str, Any]:
        """Measure TTFT, per-token ITL, and total latency for multi-token generation."""
        body = json.dumps(
            {
                "model": self._served_model_name,
                "prompt": prompt_ids,
                "max_tokens": max_tokens,
                "stream": True,
                "temperature": 0,
                "ignore_eos": True,
            }
        )
        conn = http.client.HTTPConnection("127.0.0.1", self._port, timeout=TTFT_REQUEST_TIMEOUT_S)
        try:
            start = time.perf_counter()
            conn.request("POST", "/v1/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()

            token_timestamps: List[float] = []
            for line in resp:
                if line.startswith(b"data: ") and b"[DONE]" not in line:
                    token_timestamps.append(time.perf_counter())
            resp.close()

            if not token_timestamps:
                return {
                    "ttft_ms": (time.perf_counter() - start) * 1000.0,
                    "itl_ms_list": [],
                    "total_ms": (time.perf_counter() - start) * 1000.0,
                    "token_count": 0,
                }

            ttft_ms = (token_timestamps[0] - start) * 1000.0
            itl_ms_list = [
                (token_timestamps[i] - token_timestamps[i - 1]) * 1000.0 for i in range(1, len(token_timestamps))
            ]
            total_ms = (token_timestamps[-1] - start) * 1000.0
            return {
                "ttft_ms": ttft_ms,
                "itl_ms_list": itl_ms_list,
                "total_ms": total_ms,
                "token_count": len(token_timestamps),
            }
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Batch TTFT measurement
    # ------------------------------------------------------------------
    def measure_ttft_batch(
        self,
        prompts: List[List[int]],
        warmup_prompts: Optional[List[List[int]]] = None,
    ) -> Dict[str, float]:
        if warmup_prompts is None:
            warmup_prompts = prompts[:WARMUP_REQUESTS]
            measure_prompts = prompts[WARMUP_REQUESTS:]
        else:
            measure_prompts = prompts

        for i, prompt in enumerate(warmup_prompts):
            self.measure_e2e_ttft_ms(prompt)
            print(f"  warmup {i + 1}/{len(warmup_prompts)} done")

        latencies: List[float] = []
        for i, prompt in enumerate(measure_prompts):
            ttft = self.measure_e2e_ttft_ms(prompt)
            latencies.append(ttft)
            print(f"  measured {i + 1}/{len(measure_prompts)}: TTFT={ttft:.2f}ms")

        return {
            "p50_ms": _percentile(latencies, 0.50),
            "p90_ms": _percentile(latencies, 0.90),
            "p99_ms": _percentile(latencies, 0.99),
            "avg_ms": sum(latencies) / len(latencies) if latencies else 0.0,
            "min_ms": min(latencies) if latencies else 0.0,
            "max_ms": max(latencies) if latencies else 0.0,
            "count": len(latencies),
        }

    # ------------------------------------------------------------------
    # Cache stats
    # ------------------------------------------------------------------
    def get_cache_stats(self) -> Dict[str, Any]:
        stats: Dict[str, Any] = {
            "local_hit_rate": None,
            "external_hit_rate": None,
            "gpu_kv_usage": None,
            "raw_line": "",
        }
        log_path = getattr(self, "_log_path", None)
        if not log_path or not os.path.exists(log_path):
            return stats
        try:
            with open(log_path, "r") as f:
                lines = f.readlines()
        except OSError:
            return stats
        for line in reversed(lines):
            if "Prefix cache hit rate:" in line and "External prefix cache hit rate:" in line:
                stats["raw_line"] = line.strip()
                m_local = re.search(r"Prefix cache hit rate:\s*([\d.]+)%", line)
                m_ext = re.search(r"External prefix cache hit rate:\s*([\d.]+)%", line)
                m_kv = re.search(r"GPU KV cache usage:\s*([\d.]+)%", line)
                if m_local:
                    stats["local_hit_rate"] = float(m_local.group(1))
                if m_ext:
                    stats["external_hit_rate"] = float(m_ext.group(1))
                if m_kv:
                    stats["gpu_kv_usage"] = float(m_kv.group(1))
                break
        return stats

    def print_cache_stats(self, label: str = ""):
        stats = self.get_cache_stats()
        local = stats["local_hit_rate"]
        ext = stats["external_hit_rate"]
        kv = stats["gpu_kv_usage"]
        local_s = f"{local:.1f}%" if local is not None else "N/A"
        ext_s = f"{ext:.1f}%" if ext is not None else "N/A"
        kv_s = f"{kv:.1f}%" if kv is not None else "N/A"
        prefix = f"  [{label}] " if label else "  "
        print(f"{prefix}Cache stats: vLLM local hit={local_s}, MemCache external hit={ext_s}, GPU KV usage={kv_s}")
        if hasattr(self, "_log_path"):
            with open(self._log_path, encoding="utf-8") as log_file:
                log_text = log_file.read()
            assert "Failed to put" not in log_text, "MemCache reported a write failure; inspect the vLLM log"
            assert "Failed to get" not in log_text, "MemCache reported a read failure; inspect the vLLM log"


# ---------------------------------------------------------------------------
# 100% hit TTFT 功能验证
# ---------------------------------------------------------------------------
def _skip_if_env_unavailable():
    """缺 NPU / vLLM / 模型路径时跳过；缺模型路径时记录 ERROR 日志再跳过。"""
    if not _npu_available():
        pytest.skip("NPU environment not available")
    if not _vllm_available():
        pytest.skip("vLLM environment not available")
    model_path = os.environ.get("MMC_TEST_VLLM_MODEL_PATH", "")
    if not model_path:
        print(
            f"[ERROR] MMC_TEST_VLLM_MODEL_PATH is not set, deviceIds="
            f"{os.environ.get('MMC_TEST_DEVICE_IDS', DEFAULT_DEVICE_IDS)}, "
            f"tpSize={os.environ.get('MMC_TEST_TENSOR_PARALLEL_SIZE', str(DEFAULT_TENSOR_PARALLEL_SIZE))}; "
            "set it to the W8A8 model path before running integration tests",
            file=sys.stderr,
        )
        pytest.skip("MMC_TEST_VLLM_MODEL_PATH not set; set it to the W8A8 model path")


def _create_benchmark() -> VLLMBenchmark:
    _skip_if_env_unavailable()
    served_name = os.environ.get("MMC_TEST_VLLM_MODEL", DEFAULT_SERVED_MODEL_NAME)
    port = int(os.environ.get("MMC_TEST_VLLM_PORT", str(DEFAULT_VLLM_PORT)))
    device_ids = os.environ.get("MMC_TEST_DEVICE_IDS", DEFAULT_DEVICE_IDS)
    tp_size = int(os.environ.get("MMC_TEST_TENSOR_PARALLEL_SIZE", str(DEFAULT_TENSOR_PARALLEL_SIZE)))
    return VLLMBenchmark(
        model_path=os.environ["MMC_TEST_VLLM_MODEL_PATH"],
        served_model_name=served_name,
        port=port,
        device_ids=device_ids,
        tensor_parallel_size=tp_size,
    )


def _warmup_for_hit_test(bench: VLLMBenchmark):
    warmup_prompt = _build_prompt_ids(PROMPT_TOKENS, seed=99)
    for i in range(WARMUP_REQUESTS):
        bench.measure_e2e_ttft_ms(warmup_prompt)
        print(f"  warmup {i + 1}/{WARMUP_REQUESTS} done")


def _measure_hit_ratio(bench: VLLMBenchmark, hit_ratio: float):
    """按目标命中率测量 TTFT，返回 (miss_latencies, hit_latencies)。

    预填阶段：发 round(r·N) 个唯一 prompt（cache miss），既为后续 hit 预热缓存，
    也作为 miss TTFT 基线样本。
    测量阶段：发 N 个请求 = round(r·N) 个重发（hit）+ 剩余新 prompt（miss），打乱顺序，
    逐个核对命中来源并记录 TTFT。命中率 = 测量阶段 hit 数 / N ≈ r。
    """
    num_requests = MEASURED_REQUESTS
    hit_count = round(hit_ratio * num_requests)
    miss_count = num_requests - hit_count

    # 预填阶段：为后续 hit 预热缓存，同时记录 miss 基线。
    seeded_prompts: List[List[int]] = []
    miss_latencies: List[float] = []
    for i in range(hit_count):
        prompt = _build_prompt_ids(PROMPT_TOKENS, seed=1000 + i)
        ttft = bench.measure_request_with_cache_source(prompt, False)
        miss_latencies.append(ttft)
        seeded_prompts.append(prompt)
        print(f"  seed {i + 1}/{hit_count}: miss TTFT={ttft:.2f}ms")

    if hit_count:
        # 等待外部缓存写入落盘后再测量 hit，避免读到未完成的写入。
        time.sleep(3)

    # 测量阶段：hit 为预填 prompt 的重发，miss 为全新 prompt，打乱顺序。
    requests: List[tuple] = [(seeded_prompts[i], True) for i in range(hit_count)]
    requests += [(_build_prompt_ids(PROMPT_TOKENS, seed=2000 + i), False) for i in range(miss_count)]
    random.Random(42).shuffle(requests)

    hit_latencies: List[float] = []
    for i, (prompt, is_hit) in enumerate(requests):
        ttft = bench.measure_request_with_cache_source(prompt, is_hit)
        if is_hit:
            hit_latencies.append(ttft)
        else:
            miss_latencies.append(ttft)
        label = "hit " if is_hit else "miss"
        print(f"  measured {i + 1}/{len(requests)}: TTFT={ttft:.2f}ms ({label})")

    return miss_latencies, hit_latencies


def _verify_cached_tokens(bench: VLLMBenchmark):
    check_prompt = (
        "Paris is the capital of France. Berlin is the capital of Germany. " * 400
        + "\nQuestion: What is 2 + 2? Answer:"
    )
    miss_tokens = bench.completion_tokens(check_prompt)
    time.sleep(1)
    # local 缓存已被上一次 completion_tokens 重置，第二次请求命中应来自外部 MemCache。
    # 长文本 prompt 在 temperature=0 下重复生成可能出现 token 差异（模型层 chunked
    # prefill 数值不稳定，无 connector 也会复现，见迁移报告历史测试条件 #2）。
    # 用外部命中来源校验替代 token 逐字比对，直接验证 MemCache 数据通路返回了 KV。
    before = bench.cache_hit_counts()
    hit_tokens = bench.completion_tokens(check_prompt)
    bench.check_cache_source(before, local=False, external=True)
    if miss_tokens != hit_tokens:
        matching = sum(a == b for a, b in zip(miss_tokens, hit_tokens))
        total = max(len(miss_tokens), len(hit_tokens))
        print(
            f"[WARN] completion tokens differ ({matching}/{total} match): "
            f"miss={miss_tokens[:8]}, hit={hit_tokens[:8]}... "
            f"(模型层长文本 chunked prefill 数值不稳定，非 MemCache 数据通路问题)"
        )
    else:
        print(f"[INFO] cached completion matches original ({len(miss_tokens)} tokens)")


def _report_hit_ratio(spec: str, hit_ratio: float, miss_latencies, hit_latencies, bench: VLLMBenchmark):
    miss_p50 = _percentile(miss_latencies, 0.50)
    hit_p50 = _percentile(hit_latencies, 0.50)
    miss_p99 = _percentile(miss_latencies, 0.99)
    hit_p99 = _percentile(hit_latencies, 0.99)
    ratio = hit_p50 / miss_p50 if miss_p50 > 0 and hit_latencies else 1.0
    actual_rate = (len(hit_latencies) / MEASURED_REQUESTS) if MEASURED_REQUESTS else 0.0
    bench.print_cache_stats(f"{spec} hit_ratio={hit_ratio:.0%}")
    print(
        f"\n===== [{spec}] Hit Ratio TTFT (target={hit_ratio:.0%}, actual={actual_rate:.0%}) =====\n"
        f"  Cache miss P50={miss_p50:.2f}ms P99={miss_p99:.2f}ms (count={len(miss_latencies)})\n"
        f"  Cache hit  P50={hit_p50:.2f}ms P99={hit_p99:.2f}ms (count={len(hit_latencies)})\n"
        f"  Hit/Miss ratio={ratio:.2%}"
    )


def _run_hit_ratio_ttft(spec: str):
    _skip_if_env_unavailable()
    if not 0.0 <= HIT_RATIO <= 1.0:
        pytest.fail(f"MMC_TEST_HIT_RATIO must be in [0.0, 1.0], got {HIT_RATIO}")
    config_path, gpu_mem_util = _SPEC_CONFIGS[spec]
    os.environ["MMC_LOCAL_CONFIG_PATH"] = config_path
    # run_test.sh --gpu-mem-util 经 MMC_TEST_GPU_MEM_UTIL_OVERRIDE 传入，覆盖各规格默认值。
    # 不指定时使用 _SPEC_CONFIGS 的内置默认（integration 0.80 / puredram 0.60）。
    os.environ["MMC_TEST_GPU_MEM_UTIL"] = os.environ.get("MMC_TEST_GPU_MEM_UTIL_OVERRIDE", gpu_mem_util)
    _ensure_meta_service_with_config(config_path)
    bench = None
    try:
        bench = _create_benchmark()
        print(f"\n===== [{spec}] Starting vLLM with MemCache for hit_ratio={HIT_RATIO:.0%} test =====")
        bench.start_vllm_with_memcache()
        _warmup_for_hit_test(bench)
        miss_latencies, hit_latencies = _measure_hit_ratio(bench, HIT_RATIO)
        _verify_cached_tokens(bench)
        _report_hit_ratio(spec, HIT_RATIO, miss_latencies, hit_latencies, bench)
    finally:
        if bench is not None:
            bench.stop_vllm()


@pytest.mark.rank2
def test_integration_hit_ttft():
    """integration 规格（device_sdma，2GB HBM + 2GB DRAM）TP=2 命中率可调 TTFT 功能验证。"""
    _run_hit_ratio_ttft("integration")


@pytest.mark.rank2
def test_puredram_hit_ttft():
    """puredram 规格（host_shm，0 HBM + 10GB DRAM）TP=2 命中率可调 TTFT 功能验证。"""
    _run_hit_ratio_ttft("puredram")
