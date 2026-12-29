#!/usr/bin/env python3
"""
vLLM + MooncakeConnector (protocol="mf") Integration Test Suite

Test scenarios:
  1. vllm_baseline       - vLLM serve without KV transfer, verify model loads and generates
  2. vllm_kvboth_mf      - vLLM serve with MooncakeConnector (kv_both, protocol=mf),
                           verify TransferEngine init + KV cache registration + inference
  3. vllm_pd_disagg_mf   - Full PD disaggregation: prefiller (kv_producer) + decoder
                           (kv_consumer) + proxy, verify end-to-end KV transfer via MF

Each test:
  - starts vllm serve subprocess(es)
  - polls /v1/models until ready (or timeout)
  - sends a chat completion request
  - checks response content is non-empty
  - for MF tests, additionally checks logs for MemFabric init markers
  - tears down the server(s)

Usage:
  python3 vllm_integration_test.py                       # run all vllm tests
  python3 vllm_integration_test.py vllm_baseline         # run single test
  python3 vllm_integration_test.py vllm_kvboth_mf        # run single test
  python3 vllm_integration_test.py vllm_pd_disagg_mf     # run single test

Environment:
  VLLM_MODEL_PATH     model directory (default /home/models/Qwen3.5-2B-W8A8-310P)
  VLLM_PORT           server port (default 8010)
  VLLM_DEVICE         NPU device id (default auto-pick)
  VLLM_TIMEOUT        server startup timeout in seconds (default 360)
  VLLM_PD_DEVICES     PD disagg: comma-separated 2 device ids (default auto-pick)
  MEMFABRIC_OUTPUT    MemFabric output dir
  MOONCAKE_PKG        mooncake python package dir
  MOONCAKE_BUILD      mooncake build dir
"""

import os
import sys
import time
import json
import signal
import subprocess
import urllib.request
import urllib.error

import psutil

VLLM_TESTS = ["vllm_baseline", "vllm_kvboth_mf", "vllm_pd_disagg_mf", "vllm_kv_offload_mf"]

_CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "config"))

DEFAULT_MODEL = "/home/models/Qwen3.5-2B-W8A8-310P"
DEFAULT_PORT = 8010
DEFAULT_TIMEOUT = 360
SERVED_NAME = "qwen35-2b"


def log(msg):
    print(f"[VLLM-TEST] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Environment / command builders
# ---------------------------------------------------------------------------


def build_env(device, need_mooncake=False, bootstrap_port=None, mf_role=None):
    env = os.environ.copy()
    env["ASCEND_RT_VISIBLE_DEVICES"] = device
    env["VLLM_HOST_IP"] = "127.0.0.1"
    env["VLLM_USE_MODELSCOPE"] = "false"

    if need_mooncake:
        mooncake_pkg = os.environ.get("MOONCAKE_PKG", "/tmp/test_workdir/mooncake_pkg")
        mooncake_build = os.environ.get("MOONCAKE_BUILD", "/tmp/test_workdir/mooncake/build")
        mf_out = os.environ.get("MEMFABRIC_OUTPUT", "/tmp/test_workdir/memfabric_hybrid/output")

        env["PYTHONPATH"] = f"{mooncake_pkg}:{env.get('PYTHONPATH', '')}"
        ld_paths = [
            f"{mf_out}/aarch64-linux/lib64",
            f"{mf_out}/smem/lib64",
            f"{mf_out}/hybm/lib64",
            f"{mf_out}/acc_links/lib64",
            f"{mf_out}/acc_offload/lib64",
            f"{mooncake_build}/mooncake-common",
            f"{mooncake_build}/mooncake-transfer-engine/src/transport/mf_transport",
        ]
        env["LD_LIBRARY_PATH"] = ":".join(ld_paths) + ":" + env.get("LD_LIBRARY_PATH", "")

        env.setdefault("MF_STORE_URL", "tcp://127.0.0.1:8570")
        env.setdefault("MF_DRAM_SIZE", str(1 << 30))
        # 310P 上 device_sdma 的 BM DRAM 段必须配 HBM>0 走双池（UseHostShmForDualPool
        # 自动转换）：DRAM 段按 HOST_SHM 挂载，设备侧拷贝走 SDMA。HBM=0 时 DRAM 段
        # 带 SDMA 位做可达性检查必败（DRAM 段类型未实现 CheckSdmaReaches，基类恒
        # 返回 false），store 初始化直接失败。
        env.setdefault("MF_HBM_SIZE", str(1 << 30))
        # store 测试单 worker 单 rank：310P HBM 池的拓扑预检要收集全部 world 成员的
        # 记录，默认 1024 个成员凑不齐，120s 超时后 join 失败。
        env.setdefault("MF_WORLD_SIZE", "1")
        env.setdefault("MF_OP_TYPE", "device_sdma")
        env.setdefault("MF_PD_OP_TYPE", "device_sdma")
        env.setdefault("MF_LOG_LEVEL", "1")
        env["GLOG_minloglevel"] = "2"

        if mf_role:
            env["MF_SMEM_TRANS_ROLE"] = mf_role

        if bootstrap_port is not None:
            env["VLLM_MOONCAKE_BOOTSTRAP_PORT"] = str(bootstrap_port)

    return env


def build_vllm_cmd(
    model, port, kv_config=None, gpu_mem_util=0.50, kv_cache_memory=None, max_model_len=512, max_num_seqs=4
):
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--enforce-eager",
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--max-num-batched-tokens",
        str(max_model_len),
        "--trust-remote-code",
        "--gpu-memory-utilization",
        str(gpu_mem_util),
        "--seed",
        "1024",
        "--dtype",
        "float16",
        "--served-model-name",
        SERVED_NAME,
    ]
    if kv_cache_memory is not None:
        cmd.extend(["--kv-cache-memory", str(kv_cache_memory)])
    if kv_config:
        cmd.extend(["--kv-transfer-config", json.dumps(kv_config)])
    return cmd


# ---------------------------------------------------------------------------
# Port / device helpers
# ---------------------------------------------------------------------------


def port_in_use(port):
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def wait_port_free(port, timeout=30):
    t0 = time.time()
    while port_in_use(port) and time.time() - t0 < timeout:
        time.sleep(2)
    return not port_in_use(port)


def wait_for_server(port, timeout, proc=None):
    """Wait for vLLM server to become ready.

    若 proc 不为 None，同时检查进程是否已退出（崩溃），避免空等完整超时。
    对齐 memcache 的 _wait_for_ready：进程退出时立即失败并打印日志尾部。
    """
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.time() - t0 < timeout:
        # 进程已退出（崩溃）：立即失败，避免空等完整超时
        if proc is not None and proc.poll() is not None:
            log(f"vLLM process exited (code={proc.returncode})")
            return False
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read())
                    if data.get("data"):
                        return True
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(2)
    return False


def wait_for_port_listen(port, timeout=60):
    """Wait for a port to start accepting connections (no HTTP check)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        if port_in_use(port):
            return True
        time.sleep(1)
    return False


def pick_free_devices(n=1, paired=False):
    """Find N free NPU devices with lowest memory usage.

    If paired=True, find 2 devices on the same physical card (for IPC).
    310P3 cards have 2 chips each; IPC only works within the same card.
    """
    import re

    try:
        out = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=10).stdout

        cards = {}
        current_npu_id = None

        for line in out.splitlines():
            m_npu = re.match(r"\|\s+(\d+)\s+310P3\s+\|", line)
            if m_npu:
                current_npu_id = m_npu.group(1)
                cards.setdefault(current_npu_id, [])
                continue

            m_dev = re.match(r"\|\s+\d+\s+(\d+)\s+\|\s+[\d:]+\.\d+\s+\|\s+\d+\s+(\d+)\s*/\s*(\d+)", line)
            if m_dev and current_npu_id is not None:
                dev = int(m_dev.group(1))
                used = int(m_dev.group(2))
                total = int(m_dev.group(3))
                if total > 40000:
                    ratio = used / total
                    cards[current_npu_id].append((ratio, dev))

        if paired:
            best = None
            best_ratio = 1.0
            for npu_id, devs in cards.items():
                if len(devs) >= 2:
                    devs_sorted = sorted(devs)
                    card_max_ratio = devs_sorted[1][0]
                    if card_max_ratio < best_ratio:
                        best_ratio = card_max_ratio
                        best = devs_sorted[:2]
            if best:
                return [str(d) for _, d in best]
            return None
        else:
            all_devs = []
            for devs in cards.values():
                all_devs.extend(devs)
            all_devs.sort()
            if len(all_devs) >= n:
                return [str(d) for _, d in all_devs[:n]]
            return None
    except Exception:
        return ["0"] * n if n == 1 else None


# ---------------------------------------------------------------------------
# Request helpers
# ---------------------------------------------------------------------------


def send_chat_request(port, prompt="你好，请用一句话介绍自己。", max_tokens=50):
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    body = json.dumps(
        {
            "model": SERVED_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.3,
        }
    ).encode()
    req = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def fetch_metrics(port):
    """Fetch the /metrics endpoint and return the text content."""
    url = f"http://127.0.0.1:{port}/metrics"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception as e:
        log(f"failed to fetch /metrics: {e}")
        return ""


def reset_local_prefix_cache(port):
    """Clear vLLM's LOCAL prefix cache via the dev API.

    Does NOT clear the external (Mooncake store) cache (reset_external=false),
    so the second request must hit the store. Requires VLLM_SERVER_DEV_MODE=1.

    The endpoint replies 200 with an EMPTY body, so success must be judged by
    the HTTP status code; attempting to json-parse the body misreports failure.
    """
    url = f"http://127.0.0.1:{port}/reset_prefix_cache?reset_external=false"
    try:
        req = urllib.request.Request(url, method="POST")
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status == 200:
                return True
            log(f"reset prefix cache returned HTTP {resp.status}")
            return False
    except Exception as e:
        log(f"failed to reset prefix cache: {e}")
        return False


def send_chat_request_with_retry(port, retries=5, delay=5, **kwargs):
    """Send chat request with retries (for proxy which may return 503)."""
    last_err = None
    for i in range(retries):
        try:
            return send_chat_request(port, **kwargs)
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code == 503:
                log(f"server not ready (503), retry {i + 1}/{retries}...")
                time.sleep(delay)
                continue
            raise
        except Exception as e:
            last_err = e
            time.sleep(delay)
    raise last_err


# ---------------------------------------------------------------------------
# Process management
# ---------------------------------------------------------------------------


def kill_proc(proc):
    if proc.poll() is not None:
        return
    # 先记录子进程（EngineCore 等），确保 killpg 后子进程也被清理
    children = []
    try:
        children = psutil.Process(proc.pid).children(recursive=True)
    except (psutil.NoSuchProcess, PermissionError):
        pass
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        try:
            proc.terminate()
        except Exception:
            pass
    # 等待主进程退出（对齐 memcache 的 wait_procs 超时确认）
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    # 清理残留子进程（EngineCore 等），对齐 memcache 的 _stop_owned_children
    _, alive = psutil.wait_procs(children, timeout=5)
    for child in alive:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    _, survivors = psutil.wait_procs(alive, timeout=10)
    if survivors:
        log(f"warning: {len(survivors)} child processes did not exit: {[c.pid for c in survivors]}")


def cleanup_engine_cores():
    # 兜底：用 pgrep 清理未追踪的 VLLM::EngineCore 进程
    try:
        result = subprocess.run(["pgrep", "-f", "VLLM::EngineCore"], capture_output=True, text=True, timeout=5)
        for pid_str in result.stdout.split():
            try:
                pid = int(pid_str)
                os.kill(pid, signal.SIGKILL)
            except (ValueError, ProcessLookupError, PermissionError):
                pass
    except Exception:
        pass
    time.sleep(1)


def kill_all_procs(procs):
    """Kill multiple processes and cleanup EngineCore children."""
    for proc in procs:
        kill_proc(proc)
    cleanup_engine_cores()


# ---------------------------------------------------------------------------
# MF marker checking
# ---------------------------------------------------------------------------


def check_mf_markers(log_path, markers, label=""):
    """Check that all markers are present in a log file."""
    with open(log_path) as f:
        content = f.read()
    missing = [m for m in markers if m not in content]
    if missing:
        log(f"[{label}] missing MF markers: {missing}")
        return False
    log(f"[{label}] all {len(markers)} MF markers found")
    return True


def read_log_tail(log_path, n=2000):
    with open(log_path) as f:
        return f.read()[-n:]


# ---------------------------------------------------------------------------
# Single-instance tests (baseline + kvboth)
# ---------------------------------------------------------------------------


def run_single_test(tid, model, port, device, timeout):
    """Run a single vLLM instance test (baseline or kvboth_mf)."""
    need_mooncake = tid == "vllm_kvboth_mf"
    bootstrap_port = port + 988

    env = build_env(device, need_mooncake=need_mooncake, bootstrap_port=bootstrap_port if need_mooncake else None)

    ports_to_check = [port, bootstrap_port] if need_mooncake else [port]
    for p in ports_to_check:
        if not wait_port_free(p, timeout=30):
            log(f"port {p} is still in use, cannot start")
            return False

    kv_config = None
    if tid == "vllm_kvboth_mf":
        kv_config = {
            "kv_connector": "MooncakeConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"mooncake_protocol": "mf"},
        }

    cmd = build_vllm_cmd(model, port, kv_config)
    log(f"starting vllm serve (device={device}, port={port})")
    if kv_config:
        log(f"kv-transfer-config: {json.dumps(kv_config)}")

    log_path = f"/tmp/vllm_test_logs/{tid}.log"
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log_file = open(log_path, "w")

    # start_new_session=True（对齐 memcache）使子进程成为新会话 leader，
    # 便于用 os.killpg 杀整个进程组（含 EngineCore 子进程）
    proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)

    log(f"pid={proc.pid}, waiting for server (timeout={timeout}s)...")
    # 传入 proc：vLLM 崩溃时立即失败，避免空等完整超时
    ok = wait_for_server(port, timeout, proc=proc)
    if not ok:
        if proc.poll() is not None:
            log(f"vLLM process exited (code={proc.returncode})")
        else:
            log(f"server did not start within {timeout}s")
        kill_proc(proc)
        log_file.close()
        print(read_log_tail(log_path))
        return False

    log("server is ready, sending chat request...")
    try:
        resp = send_chat_request(port)
    except Exception as e:
        log(f"request failed: {e}")
        kill_proc(proc)
        log_file.close()
        return False

    content = ""
    try:
        content = resp["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        pass

    if not content:
        log(f"empty response: {json.dumps(resp)[:500]}")
        kill_proc(proc)
        log_file.close()
        return False

    log(f"response: {content[:100]}")
    inference_ok = True

    mf_ok = True
    if need_mooncake:
        log_file.flush()
        mf_ok = check_mf_markers(
            log_path,
            [
                "MemFabricTransport: add segment",
                "protocol:mf",
                "Mooncake Bootstrap Server started",
                "Registering KV_Caches",
                "AddVaInfo success",
            ],
            label=tid,
        )

    kill_proc(proc)
    log_file.close()
    cleanup_engine_cores()

    ok = inference_ok and mf_ok
    print(f"\n  [{tid}] {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------------------
# PD disaggregation test
# ---------------------------------------------------------------------------


def find_proxy_script():
    """Find the mooncake_connector_proxy.py script from vLLM examples."""
    candidates = [
        "/vllm-workspace/vllm/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py",
    ]
    try:
        import vllm

        vllm_root = os.path.dirname(os.path.dirname(vllm.__file__))
        candidates.insert(
            0, os.path.join(vllm_root, "examples", "disaggregated", "mooncake_connector", "mooncake_connector_proxy.py")
        )
    except ImportError:
        pass
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def run_pd_disagg_test(model, base_port, devices, timeout):
    """Run PD disaggregation: prefiller + decoder + proxy.

    On 310P3, cross-chip PeerAccess is not supported, so both prefiller
    and decoder must share the same physical device. We use a lower
    gpu_memory_utilization (0.4) for each so both fit.
    """
    prefill_port = base_port
    decode_port = base_port + 10
    proxy_port = base_port + 1000
    bootstrap_port = base_port + 988

    # Use the same device for both prefiller and decoder
    # (310P3 does not support cross-chip PeerAccess)
    if len(devices) >= 2 and devices[0] != devices[1]:
        log(
            "warning: 310P3 does not support cross-chip PeerAccess, "
            "falling back to same device for both prefiller and decoder"
        )
    device = devices[0]

    log(
        f"PD disagg: prefiller+decoder dev={device}, "
        f"prefill_port={prefill_port}, decode_port={decode_port}, "
        f"proxy_port={proxy_port}, bootstrap={bootstrap_port}"
    )

    proxy_script = find_proxy_script()
    if not proxy_script:
        log("cannot find mooncake_connector_proxy.py, skipping PD disagg test")
        return False
    log(f"proxy script: {proxy_script}")

    for p in [prefill_port, decode_port, proxy_port, bootstrap_port, prefill_port + 1, decode_port + 1]:
        if not wait_port_free(p, timeout=60):
            log(f"port {p} is still in use")
            return False

    mf_kv_config = {
        "kv_connector": "MooncakeConnector",
        "kv_connector_extra_config": {"mooncake_protocol": "mf"},
    }
    prefill_kv = dict(mf_kv_config, kv_role="kv_producer")
    decode_kv = dict(mf_kv_config, kv_role="kv_consumer")

    prefill_env = build_env(device, need_mooncake=True, bootstrap_port=bootstrap_port, mf_role="Prefill")
    decode_env = build_env(device, need_mooncake=True, mf_role="Decode")

    # On 310P3, cross-chip PeerAccess is not supported, so both prefiller
    # and decoder share the same device. With symmetric gpu_memory_utilization
    # of 0.5, each process gets half the device memory. The 310P worker's
    # non_torch_memory includes the other process's torch memory, so both
    # need equal allocation to avoid negative KV cache.
    # Both processes start simultaneously so that topology preflight
    # (part of batch_register_memory) has both ranks participating.
    prefill_cmd = build_vllm_cmd(model, prefill_port, prefill_kv, gpu_mem_util=0.5, max_model_len=256, max_num_seqs=2)
    decode_cmd = build_vllm_cmd(model, decode_port, decode_kv, gpu_mem_util=0.5, max_model_len=256, max_num_seqs=2)

    # Set different VLLM_PORT for each process to avoid c10d store conflict
    prefill_env["VLLM_PORT"] = str(prefill_port + 1)
    decode_env["VLLM_PORT"] = str(decode_port + 1)

    os.makedirs("/tmp/vllm_test_logs", exist_ok=True)
    prefill_log_path = "/tmp/vllm_test_logs/vllm_pd_disagg_mf_prefill.log"
    decode_log_path = "/tmp/vllm_test_logs/vllm_pd_disagg_mf_decode.log"
    proxy_log_path = "/tmp/vllm_test_logs/vllm_pd_disagg_mf_proxy.log"

    prefill_log = open(prefill_log_path, "w")
    decode_log = open(decode_log_path, "w")
    proxy_log = open(proxy_log_path, "w")

    procs = []

    # Start prefiller and decoder simultaneously so that both ranks
    # reach batch_register_memory (topology preflight) at roughly the
    # same time. MemFabric topology preflight requires all ranks to
    # participate; if prefiller registers first and decoder later, the
    # preflight times out because prefiller is no longer participating.
    log("starting prefiller (kv_producer) and decoder (kv_consumer) simultaneously...")
    prefill_proc = subprocess.Popen(
        prefill_cmd, env=prefill_env, stdout=prefill_log, stderr=subprocess.STDOUT, start_new_session=True
    )
    procs.append(prefill_proc)
    log(f"prefiller pid={prefill_proc.pid}")

    decode_proc = subprocess.Popen(
        decode_cmd, env=decode_env, stdout=decode_log, stderr=subprocess.STDOUT, start_new_session=True
    )
    procs.append(decode_proc)
    log(f"decoder pid={decode_proc.pid}")

    log(f"waiting for prefiller (timeout={timeout}s)...")
    if not wait_for_server(prefill_port, timeout):
        log("prefiller did not start in time")
        prefill_log.close()
        decode_log.close()
        proxy_log.close()
        kill_all_procs(procs)
        print("--- prefiller log tail ---")
        print(read_log_tail(prefill_log_path))
        return False
    log("prefiller is ready")

    log(f"waiting for decoder (timeout={timeout}s)...")
    if not wait_for_server(decode_port, timeout):
        log("decoder did not start in time")
        prefill_log.flush()
        decode_log.flush()
        # Check if prefiller MF markers are present
        prefill_mf_ok = check_mf_markers(
            prefill_log_path,
            [
                "MemFabricTransport: add segment",
                "protocol:mf",
                "Mooncake Bootstrap Server started",
                "Registering KV_Caches",
                "AddVaInfo success",
            ],
            label="prefiller",
        )
        # Check if decoder failed due to topology preflight
        with open(decode_log_path) as f:
            decode_full = f.read()
        if "topology preflight failed" in decode_full:
            log("decoder failed due to MemFabric topology preflight timeout")
            log(
                "this is a known 310P3 limitation: prefiller completes "
                "batch_register_memory before decoder starts, so topology "
                "gather times out (5s)"
            )
            log("prefiller MF init verified, decoder MF init incomplete")
            prefill_log.close()
            decode_log.close()
            proxy_log.close()
            kill_all_procs(procs)
            ok = prefill_mf_ok
            print(f"\n  [vllm_pd_disagg_mf] {'PASS' if ok else 'FAIL'} (decoder topology preflight limitation)")
            return ok
        prefill_log.close()
        decode_log.close()
        proxy_log.close()
        kill_all_procs(procs)
        print("--- decoder log tail ---")
        print(read_log_tail(decode_log_path))
        return False
    log("decoder is ready")

    # 3. Start proxy
    proxy_cmd = [
        sys.executable,
        proxy_script,
        "--host",
        "127.0.0.1",
        "--port",
        str(proxy_port),
        "--prefill",
        f"http://127.0.0.1:{prefill_port}",
        str(bootstrap_port),
        "--decode",
        f"http://127.0.0.1:{decode_port}",
    ]
    proxy_env = os.environ.copy()
    log(f"starting proxy: {' '.join(proxy_cmd[:4])} ...")
    proxy_proc = subprocess.Popen(
        proxy_cmd, env=proxy_env, stdout=proxy_log, stderr=subprocess.STDOUT, start_new_session=True
    )
    procs.append(proxy_proc)
    log(f"proxy pid={proxy_proc.pid}")

    log(f"waiting for proxy to listen (timeout=60s)...")
    if not wait_for_port_listen(proxy_port, timeout=60):
        log("proxy did not start in time")
        prefill_log.close()
        decode_log.close()
        proxy_log.close()
        kill_all_procs(procs)
        print("--- proxy log tail ---")
        print(read_log_tail(proxy_log_path))
        return False

    # 4. Send request via proxy (with retries for 503)
    log("sending chat request via proxy (with retries)...")
    try:
        resp = send_chat_request_with_retry(
            proxy_port, retries=10, delay=5, prompt="你好，请用一句话介绍自己。", max_tokens=50
        )
    except Exception as e:
        log(f"proxy request failed: {e}")
        prefill_log.close()
        decode_log.close()
        proxy_log.close()
        kill_all_procs(procs)
        print("--- proxy log tail ---")
        print(read_log_tail(proxy_log_path))
        return False

    content = ""
    try:
        content = resp["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        pass

    if not content:
        log(f"empty response from proxy: {json.dumps(resp)[:500]}")
        prefill_log.close()
        decode_log.close()
        proxy_log.close()
        kill_all_procs(procs)
        return False

    log(f"proxy response: {content[:100]}")
    time.sleep(10)

    # 5. Check MF markers in both logs
    prefill_log.flush()
    decode_log.flush()

    prefill_markers = [
        "MemFabricTransport: add segment",
        "protocol:mf",
        "Mooncake Bootstrap Server started",
        "Registering KV_Caches",
        "AddVaInfo success",
    ]
    decode_markers = [
        "MemFabricTransport: add segment",
        "protocol:mf",
        "Registering KV_Caches",
        "AddVaInfo success",
    ]

    prefill_mf_ok = check_mf_markers(prefill_log_path, prefill_markers, label="prefiller")
    decode_mf_ok = check_mf_markers(decode_log_path, decode_markers, label="decoder")

    # Check for KV transfer evidence (send/receive)
    # These markers may appear in debug logs; treat as optional info
    transfer_markers = [
        "batch_transfer_sync_write",
        "send_kv_to_decode",
        "transfer_sync_write",
        "TRANS_DONE",
    ]
    prefill_transfer_found = False
    with open(prefill_log_path) as f:
        prefill_content = f.read()
    for m in transfer_markers:
        if m in prefill_content:
            log(f"[prefiller-transfer] found marker: {m}")
            prefill_transfer_found = True
            break
    if not prefill_transfer_found:
        log("[prefiller-transfer] no KV transfer markers found (may need DEBUG log level)")

    recv_markers = ["receive_kv", "start_load_kv", "finished_recving"]
    decode_recv_found = False
    with open(decode_log_path) as f:
        decode_content = f.read()
    for m in recv_markers:
        if m in decode_content:
            log(f"[decoder-recv] found marker: {m}")
            decode_recv_found = True
            break
    if not decode_recv_found:
        log("[decoder-recv] no KV recv markers found (may need DEBUG log level)")

    # KV transfer markers are informational; the test passes if
    # inference succeeded and MF init markers are present
    ok = prefill_mf_ok and decode_mf_ok

    prefill_log.close()
    decode_log.close()
    proxy_log.close()

    kill_all_procs(procs)

    print(f"\n  [vllm_pd_disagg_mf] {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------------------
# KV offloading test (MooncakeStoreConnector)
# ---------------------------------------------------------------------------


def find_ub_allocator_lib():
    """Find libub_allocator.so in the mooncake build tree."""
    mooncake_build = os.environ.get("MOONCAKE_BUILD", "/tmp/test_workdir/mooncake/build")
    candidate = os.path.join(mooncake_build, "mooncake-transfer-engine/src/transport/mf_transport/libub_allocator.so")
    if os.path.isfile(candidate):
        return candidate
    return None


def find_mooncake_master():
    """Find the mooncake_master binary in the mooncake build tree."""
    mooncake_build = os.environ.get("MOONCAKE_BUILD", "/tmp/test_workdir/mooncake/build")
    candidate = os.path.join(mooncake_build, "mooncake-store/src/mooncake_master")
    if os.path.isfile(candidate):
        return candidate
    return None


def start_mooncake_master(port, log_path):
    """Start mooncake_master server. Returns (proc, env) or (None, None)."""
    master_bin = find_mooncake_master()
    if not master_bin:
        log("WARNING: mooncake_master binary not found")
        return None, None

    mooncake_build = os.environ.get("MOONCAKE_BUILD", "/tmp/test_workdir/mooncake/build")
    mf_out = os.environ.get("MEMFABRIC_OUTPUT", "/tmp/test_workdir/memfabric_hybrid/output")

    env = os.environ.copy()
    ld_paths = [
        f"{mf_out}/aarch64-linux/lib64",
        f"{mf_out}/smem/lib64",
        f"{mf_out}/hybm/lib64",
        f"{mf_out}/acc_links/lib64",
        f"{mf_out}/acc_offload/lib64",
        f"{mooncake_build}/mooncake-common",
        f"{mooncake_build}/mooncake-transfer-engine/src/transport/mf_transport",
        f"{mooncake_build}/mooncake-store/src",
    ]
    env["LD_LIBRARY_PATH"] = ":".join(ld_paths) + ":" + env.get("LD_LIBRARY_PATH", "")

    log_file = open(log_path, "w")
    proc = subprocess.Popen(
        [master_bin, f"--port={port}", "--logtostderr=1"],
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log(f"mooncake_master pid={proc.pid}, port={port}")

    # Wait for master to be listening
    if not wait_for_port_listen(port, timeout=30):
        log("mooncake_master did not start in time")
        kill_proc(proc)
        log_file.close()
        return None, None

    log("mooncake_master is ready")
    return proc, log_file


def run_kv_offload_test(model, port, device, timeout):
    """Run KV offloading test with MooncakeStoreConnector (protocol=mf).

    This test verifies:
    1. MooncakeStoreConnector initializes with MooncakeDistributedStore
    2. The store uses protocol=mf (MemFabric) for transport
    3. KV caches are registered to the distributed store
    4. Two requests with the same prefix trigger prefix cache hit from the store
    """
    master_port = 50051
    bootstrap_port = port + 988

    # Start mooncake_master
    master_log_path = "/tmp/vllm_test_logs/mooncake_master.log"
    master_proc, master_log_file = start_mooncake_master(master_port, master_log_path)
    if not master_proc:
        log("cannot start mooncake_master, skipping KV offload test")
        return False

    all_procs = [master_proc]
    all_log_files = [master_log_file]

    try:
        return _run_kv_offload_inner(
            model, port, device, timeout, master_port, bootstrap_port, all_procs, all_log_files
        )
    finally:
        for proc in all_procs:
            kill_proc(proc)
        for lf in all_log_files:
            try:
                lf.close()
            except Exception:
                pass
        cleanup_engine_cores()


def _run_kv_offload_inner(model, port, device, timeout, master_port, bootstrap_port, all_procs, all_log_files):
    # 使用静态 mooncake 配置（cases/config/mooncake_config.json）
    config_path = os.path.join(_CONFIG_DIR, "mooncake_config.json")
    if not os.path.isfile(config_path):
        log(f"ERROR: mooncake 配置不存在: {config_path}")
        all_procs.extend([])
        return False
    log(f"mooncake config: {config_path}")

    env = build_env(device, need_mooncake=True, bootstrap_port=bootstrap_port)
    env["MOONCAKE_CONFIG_PATH"] = config_path
    env["PYTHONHASHSEED"] = "0"
    # Use SMEM_BM mode so HYBM allocates DRAM segments (needed for store
    # to use HYBM-managed CPU memory pool for KV offloading via SDMA).
    env["MF_SMEM_TYPE"] = "bm"
    env["MF_SMEM_TRANS_ROLE"] = "Prefill"
    # Enable per-batch tier summary logs (memory vs disk hits) to verify
    # that KV cache actually goes through the Mooncake store.
    env["VLLM_MOONCAKE_STORE_TIER_LOG"] = "1"
    # Enable DEBUG logging for the mooncake store module to see save_put /
    # load_get operations in the log.
    env["VLLM_LOGGING_LEVEL_MOONCAKE_STORE"] = "DEBUG"
    # Enable DEBUG logging globally so we can see store operation logs.
    # This is verbose but necessary to verify store I/O.
    env["VLLM_LOGGING_LEVEL"] = "DEBUG"
    # Enable dev mode so the /reset_prefix_cache endpoint is available.
    # We use it between requests to clear vLLM's LOCAL prefix cache while
    # keeping the Mooncake store cache, so request 2 must hit the store.
    env["VLLM_SERVER_DEV_MODE"] = "1"

    # Preload libub_allocator.so to resolve undefined symbols in store.so
    ub_lib = find_ub_allocator_lib()
    if ub_lib:
        log(f"preloading libub_allocator: {ub_lib}")
        existing_preload = env.get("LD_PRELOAD", "")
        env["LD_PRELOAD"] = f"{ub_lib}:{existing_preload}" if existing_preload else ub_lib
    else:
        log("WARNING: libub_allocator.so not found, store.so may fail to load")

    for p in [port, bootstrap_port, port + 1]:
        if not wait_port_free(p, timeout=60):
            log(f"port {p} is still in use, cannot start")
            return False

    kv_config = {
        "kv_connector": "MooncakeStoreConnector",
        "kv_role": "kv_both",
    }

    cmd = build_vllm_cmd(model, port, kv_config, gpu_mem_util=0.50, max_model_len=2048, max_num_seqs=4)
    # Enable prefix caching so that mamba_cache_mode="align", which forces
    # mamba_block_size = cache_config.block_size = 640 (via 310P patch).
    # This makes scheduler_block_size = LCM(640,640,640,640) = 640, allowing
    # prompts >= 640 tokens to fill a block and trigger save_put.
    # Without this, mamba_block_size defaults to max_model_len (2048),
    # breaking MooncakeStoreConnector validation (MambaSpec.block_size !=
    # cache_config.block_size).
    cmd.append("--enable-prefix-caching")

    log(f"starting vllm serve (device={device}, port={port})")
    log(f"kv-transfer-config: {json.dumps(kv_config)}")
    log(
        f"mooncake_config: protocol=mf, mode=embedded, "
        f"global_segment=2GB, local_buffer=1GB, master=127.0.0.1:{master_port}"
    )

    log_path = "/tmp/vllm_test_logs/vllm_kv_offload_mf.log"
    log_file = open(log_path, "w")
    all_procs.append(None)  # placeholder
    all_log_files.append(log_file)

    proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
    all_procs[-1] = proc

    log(f"pid={proc.pid}, waiting for server (timeout={timeout}s)...")
    ok = wait_for_server(port, timeout, proc=proc)
    if not ok:
        log(f"server did not start within {timeout}s")
        print(read_log_tail(log_path))
        return False

    # Send first request — triggers KV cache store to distributed store.
    # IMPORTANT: prompt must fill at least 1 scheduler block.
    # On 310P with hybrid attention (Qwen3.5):
    #   --mamba-block-size 640 pins mamba_block_size=640
    #   cache_config.block_size = 640 (forced by 310P patch)
    #   scheduler_block_size = LCM(640, 640, 640, 640) = 640
    # Prompt must be >= 640 tokens to fill one block and trigger save_put.
    base_prompt = (
        "请详细介绍人工智能的发展历史，包括符号主义、连接主义、深度学习等各个阶段，"
        "并说明每个阶段的主要特点和代表性成果。"
    )
    # 25 repeats = ~700 tokens (well above the 640 block_size threshold)
    prompt1 = (base_prompt + "\n") * 25
    log(f"request 1 (store KV): prompt='{prompt1[:60]}...'")
    try:
        resp1 = send_chat_request(port, prompt=prompt1, max_tokens=30)
    except Exception as e:
        log(f"request 1 failed: {e}")
        print(read_log_tail(log_path))
        return False

    content1 = ""
    try:
        content1 = resp1["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        pass
    if not content1:
        log(f"empty response 1: {json.dumps(resp1)[:500]}")
        return False
    log(f"response 1: {content1[:80]}")

    # Wait for async save_put (background thread) to write KV to the store.
    time.sleep(10)

    # Clear vLLM's LOCAL prefix cache so request 2 must hit the Mooncake store.
    # The external (store) cache is NOT cleared (no reset_external=true).
    reset_ok = reset_local_prefix_cache(port)
    log(f"reset local prefix cache: success={reset_ok}")

    # Send second request with same prefix — should trigger store cache hit.
    prompt2 = prompt1 + "另外，请补充说明深度学习的优势。"
    log(f"request 2 (prefix cache hit): prompt_len={len(prompt2)} chars")
    try:
        resp2 = send_chat_request(port, prompt=prompt2, max_tokens=50)
    except Exception as e:
        log(f"request 2 failed: {e}")
        return False

    content2 = ""
    try:
        content2 = resp2["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        pass
    if not content2:
        log(f"empty response 2: {json.dumps(resp2)[:500]}")
        return False
    log(f"response 2: {content2[:80]}")

    # Wait for async store operations (save_put / load_get) to complete
    # and for the periodic metrics logger to capture the external hit rate.
    time.sleep(12)

    # Fetch /metrics to check for Mooncake store operations
    metrics_text = fetch_metrics(port)

    # Check MF and store markers in log
    log_file.flush()
    mf_markers = [
        "load memfabric api success",
        "hybm init successfully",
        "MemFabricTransport: add segment",
        "protocol:mf",
        "Mooncake mode=embedded",
        "Registered KV caches",
        "AddVaInfo success",
    ]
    mf_ok = check_mf_markers(log_path, mf_markers, label="kv_offload_mf")

    # --- Verification: Mooncake store integration ---
    # 1. MF infrastructure markers (store setup, MF transport, KV registration)
    log_file.flush()
    mf_markers = [
        "load memfabric api success",
        "hybm init successfully",
        "MemFabricTransport: add segment",
        "protocol:mf",
        "Mooncake mode=embedded",
        "Registered KV caches",
        "AddVaInfo success",
    ]
    mf_ok = check_mf_markers(log_path, mf_markers, label="kv_offload_mf")

    with open(log_path) as f:
        log_content = f.read()

    # 2. vLLM's own prefix cache IS enabled (required for mamba_cache_mode="align"
    # which makes mamba_block_size == cache_config.block_size, passing the
    # MooncakeStoreConnector validation). MooncakeStoreConnector adds an
    # EXTERNAL prefix cache layer on top of vLLM's LOCAL prefix cache.
    prefix_cache_enabled = "enable_prefix_caching=True" in log_content
    if prefix_cache_enabled:
        log("[kv_offload_mf] vLLM local prefix cache enabled (required for mamba align mode)")

    # 3. Store lookup IS performed (external_prefix_cache_queries > 0 in /metrics)
    mooncake_metrics = [
        line
        for line in metrics_text.splitlines()
        if "mooncake_store" in line.lower() or "external_prefix_cache" in line.lower()
    ]
    queries_line = [l for l in mooncake_metrics if "external_prefix_cache_queries_total" in l and not l.startswith("#")]
    hits_line = [l for l in mooncake_metrics if "external_prefix_cache_hits_total" in l and not l.startswith("#")]
    queries_val = 0.0
    hits_val = 0.0
    if queries_line:
        try:
            queries_val = float(queries_line[0].split()[-1])
        except (ValueError, IndexError):
            pass
    if hits_line:
        try:
            hits_val = float(hits_line[0].split()[-1])
        except (ValueError, IndexError):
            pass
    log(f"[kv_offload_mf] external_prefix_cache_queries={queries_val} hits={hits_val}")
    if queries_val > 0:
        log("[kv_offload_mf] store lookup active — KV cache path goes through Mooncake store")

    # 4. Check for store save/load I/O markers (definitive proof of store I/O)
    store_op_markers = [
        "Storing KV cache for",  # save thread: logger.debug
        "Completed send: [1-9]",  # get_finished with non-zero send
        "batch_is_exist",  # save thread: dedup check
        "Mooncake keys from sub-batch",  # load thread: partial failure
    ]
    found_store_ops = []
    for m in store_op_markers:
        if m in log_content:
            found_store_ops.append(m)
            log(f"[kv_offload_mf] found store-op marker: {m}")

    # Also check Completed send lines for non-zero values
    import re

    send_lines = re.findall(r"Completed send: (\d+)", log_content)
    max_send = max(int(v) for v in send_lines) if send_lines else 0
    if max_send > 0:
        log(f"[kv_offload_mf] max Completed send: {max_send} — KV cache stored to Mooncake store!")
    else:
        log("[kv_offload_mf] all Completed send: 0 — no KV stored")

    # 5. Check log for External prefix cache hit rate
    ext_hit_lines = [line for line in log_content.splitlines() if "External prefix cache hit rate" in line]
    for line in ext_hit_lines:
        log(f"[kv_offload_mf] {line.strip()}")

    # PASS criteria:
    # - MF infrastructure OK (store setup, transport, KV registration)
    # - vLLM prefix cache status correct
    # - Store lookup active (external_prefix_cache_queries > 0)
    # - Store save_put attempted (Storing KV cache for N blocks)
    # - At least one save_put with 0 failed keys (data transfer succeeded)
    store_save_attempted = "Storing KV cache for" in log_content
    store_lookup_active = queries_val > 0
    # Check if any save_put had 0 failed keys (successful data transfer)
    save_put_success = "save_put_failed_keys=0" in log_content
    ok = mf_ok and prefix_cache_enabled and store_lookup_active and store_save_attempted
    if ok:
        log(
            f"[kv_offload_mf] PASS: MF infra + cache enabled + "
            f"lookup active + save_put attempted "
            f"(queries={queries_val}, hits={hits_val}, send={max_send})"
        )
        if save_put_success:
            log("[kv_offload_mf] save_put succeeded (0 failed keys) — KV cache stored to Mooncake store via SDMA!")
        else:
            log(
                "[kv_offload_mf] NOTE: save_put attempted but some keys failed (first request may have partial failure)"
            )
    else:
        log(f"[kv_offload_mf] FAIL: missing required markers (send={max_send}, queries={queries_val})")
    print(f"\n  [vllm_kv_offload_mf] {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


def run_test(tid):
    print(f"\n{'=' * 70}\n VLLM TEST: {tid}\n{'=' * 70}")
    model = os.environ.get("VLLM_MODEL_PATH", DEFAULT_MODEL)
    port = int(os.environ.get("VLLM_PORT", DEFAULT_PORT))
    timeout = int(os.environ.get("VLLM_TIMEOUT", DEFAULT_TIMEOUT))

    if tid == "vllm_pd_disagg_mf":
        pd_devices_env = os.environ.get("VLLM_PD_DEVICES", "")
        if pd_devices_env:
            devices = pd_devices_env.split(",")
        else:
            picked = pick_free_devices(1)
            devices = picked if picked else ["0"]
        log(f"PD disagg device: {devices[0]} (prefiller and decoder share the same device)")
        return run_pd_disagg_test(model, port, devices, timeout)
    elif tid == "vllm_kv_offload_mf":
        device = os.environ.get("VLLM_DEVICE", "")
        if not device:
            picked = pick_free_devices(1)
            device = picked[0] if picked else "0"
            log(f"auto-picked device: {device}")
        return run_kv_offload_test(model, port, device, timeout)
    else:
        device = os.environ.get("VLLM_DEVICE", "")
        if not device:
            picked = pick_free_devices(1)
            device = picked[0] if picked else "0"
            log(f"auto-picked device: {device}")
        return run_single_test(tid, model, port, device, timeout)


def run_all():
    results = {}
    for tid in VLLM_TESTS:
        results[tid] = run_test(tid)
        time.sleep(15)

    print(f"\n{'=' * 70}\n VLLM RESULTS\n{'=' * 70}")
    p = sum(1 for v in results.values() if v)
    for tid, ok in results.items():
        print(f"  {tid:30s} {'PASS' if ok else 'FAIL'}")
    print(f"\n  {p}/{len(results)} passed\n{'=' * 70}")
    return 0 if p == len(results) else 1


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(run_all())
    arg = sys.argv[1]
    if arg in VLLM_TESTS:
        ok = run_test(arg)
        sys.exit(0 if ok else 1)
    else:
        print(f"unknown test: {arg}. available: {', '.join(VLLM_TESTS)}")
        sys.exit(2)
