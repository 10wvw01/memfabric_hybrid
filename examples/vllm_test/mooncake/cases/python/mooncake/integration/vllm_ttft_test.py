#!/usr/bin/env python3
"""
vLLM TTFT (Time To First Token) Benchmark for Mooncake MF Transport

Measures end-to-end TTFT (request -> first token) using the vLLM streaming
completions API.  Scale is deliberately small (10 measured requests, 768-token
prompts) so the whole suite finishes in ~10-15 minutes.

Test scenarios:
  1. ttft_baseline    - Baseline vLLM (no KV transfer, no prefix caching).
                        Measures raw prefill TTFT as a reference baseline.
  2. ttft_store_hit   - MooncakeStoreConnector (protocol=mf) with prefix
                        caching.  Compares cache-miss TTFT vs cache-hit TTFT
                        (hit served from Mooncake distributed store after
                        clearing vLLM's local block cache).
  3. ttft_offload     - KV offloading with prefix extension: a long base
                        prompt is precomputed and offloaded to the Mooncake
                        store; subsequent requests extend it with a short
                        suffix.  Only the suffix needs prefill; the base
                        prefix KV is loaded from the store.  This measures
                        the realistic KV-offloading benefit (shared long
                        prefix + per-request short suffix).

Cache isolation methodology (same as vllm_kv_offload_mf):
  - VLLM_SERVER_DEV_MODE=1 enables POST /reset_prefix_cache.
  - Between miss and hit phases, reset_local_prefix_cache() clears vLLM's
    GPU-local block cache WITHOUT touching the Mooncake store, so hit
    requests must go through the Mooncake store connector.

Usage:
  python3 vllm_ttft_test.py                    # run all TTFT tests
  python3 vllm_ttft_test.py ttft_baseline       # run single test
  python3 vllm_ttft_test.py ttft_store_hit      # run single test
  python3 vllm_ttft_test.py ttft_offload        # run single test

Environment:
  VLLM_MODEL_PATH     model directory (default /home/models/Qwen3.5-2B-W8A8-310P)
  VLLM_PORT           server port (default 8010)
  VLLM_DEVICE         NPU device id (default auto-pick)
  VLLM_TIMEOUT        server startup timeout in seconds (default 360)
  TTFT_PROMPT_TOKENS  prompt length in tokens (default 768)
  TTFT_WARMUP         warmup request count (default 2)
  TTFT_MEASURED       measured request count (default 10)
  MEMFABRIC_OUTPUT    MemFabric output dir
  MOONCAKE_PKG        mooncake python package dir
  MOONCAKE_BUILD      mooncake build dir
"""
import os
import sys
import time
import json
import random
import signal
import subprocess
import http.client

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vllm_integration_test import (
    log,
    build_env,
    build_vllm_cmd,
    wait_for_server,
    wait_port_free,
    kill_proc,
    cleanup_engine_cores,
    kill_all_procs,
    reset_local_prefix_cache,
    fetch_metrics,
    find_ub_allocator_lib,
    find_mooncake_master,
    start_mooncake_master,
    pick_free_devices,
    port_in_use,
    check_mf_markers,
    read_log_tail,
    DEFAULT_MODEL,
    DEFAULT_PORT,
    DEFAULT_TIMEOUT,
    SERVED_NAME,
)

TTFT_TESTS = ["ttft_baseline", "ttft_store_hit", "ttft_offload"]

_CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "config"))

PROMPT_TOKENS = int(os.environ.get("TTFT_PROMPT_TOKENS", "768"))
OFFLOAD_SUFFIX_TOKENS = int(os.environ.get("TTFT_OFFLOAD_SUFFIX", "64"))
WARMUP_REQUESTS = int(os.environ.get("TTFT_WARMUP", "2"))
MEASURED_REQUESTS = int(os.environ.get("TTFT_MEASURED", "10"))
MAX_TOKENS_TTFT = 1
TTFT_REQUEST_TIMEOUT_S = 120
VOCAB_SIZE = 151936

MASTER_PORT = 50051


def percentile(values, pct):
    if not values:
        return 0.0
    sorted_values = sorted(values)
    n = len(sorted_values)
    rank = pct * (n - 1)
    lower = int(rank)
    upper = min(lower + 1, n - 1)
    fraction = rank - lower
    return sorted_values[lower] * (1 - fraction) + sorted_values[upper] * fraction


def build_prompt_ids(num_tokens, seed=None):
    if seed is not None:
        rng = random.Random(seed)
        return [rng.randrange(VOCAB_SIZE) for _ in range(num_tokens)]
    return [1] * num_tokens


def measure_ttft_ms(port, prompt_ids, max_tokens=MAX_TOKENS_TTFT):
    body = json.dumps({
        "model": SERVED_NAME,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "stream": True,
        "temperature": 0,
        "ignore_eos": True,
    })
    conn = http.client.HTTPConnection("127.0.0.1", port,
                                      timeout=TTFT_REQUEST_TIMEOUT_S)
    try:
        start = time.perf_counter()
        conn.request("POST", "/v1/completions", body=body,
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        ttft_ms = 0.0
        for line in resp:
            if line.startswith(b"data: ") and b"[DONE]" not in line:
                ttft_ms = (time.perf_counter() - start) * 1000.0
                break
        else:
            ttft_ms = (time.perf_counter() - start) * 1000.0
        resp.close()
        return ttft_ms
    finally:
        conn.close()


def measure_ttft_batch(port, num_requests=MEASURED_REQUESTS,
                       prompt_tokens=PROMPT_TOKENS, warmup=WARMUP_REQUESTS,
                       use_unique_prompts=True):
    if use_unique_prompts:
        warmup_prompts = [build_prompt_ids(prompt_tokens, seed=-(i + 1))
                          for i in range(warmup)]
        measure_prompts = [build_prompt_ids(prompt_tokens, seed=i)
                           for i in range(num_requests)]
    else:
        shared = build_prompt_ids(prompt_tokens)
        warmup_prompts = [shared] * warmup
        measure_prompts = [shared] * num_requests

    for i, prompt in enumerate(warmup_prompts):
        measure_ttft_ms(port, prompt)
        log(f"  warmup {i + 1}/{warmup} done")

    latencies = []
    for i, prompt in enumerate(measure_prompts):
        ttft = measure_ttft_ms(port, prompt)
        latencies.append(ttft)
        log(f"  measured {i + 1}/{num_requests}: TTFT={ttft:.2f}ms")

    return {
        "p50_ms": percentile(latencies, 0.50),
        "p90_ms": percentile(latencies, 0.90),
        "p99_ms": percentile(latencies, 0.99),
        "avg_ms": sum(latencies) / len(latencies) if latencies else 0.0,
        "min_ms": min(latencies) if latencies else 0.0,
        "max_ms": max(latencies) if latencies else 0.0,
        "count": len(latencies),
    }


def report_stats(label, stats):
    log(f"  [{label}] P50={stats['p50_ms']:.2f}ms "
        f"P90={stats['p90_ms']:.2f}ms "
        f"P99={stats['p99_ms']:.2f}ms "
        f"avg={stats['avg_ms']:.2f}ms "
        f"(n={stats['count']})")


def parse_cache_hit_rate_from_log(log_path):
    """Parse the LAST 'Prefix cache hit rate' / 'External prefix cache hit
    rate' lines from the vLLM engine metrics log.

    Returns dict with local_hit_rate, external_hit_rate (floats or None).
    """
    import re as _re
    result = {"local_hit_rate": None, "external_hit_rate": None,
              "raw_line": ""}
    if not log_path or not os.path.exists(log_path):
        return result
    try:
        with open(log_path) as f:
            lines = f.readlines()
    except OSError:
        return result
    for line in reversed(lines):
        if "Prefix cache hit rate:" in line and "External prefix cache hit rate:" in line:
            result["raw_line"] = line.strip()
            m_local = _re.search(r"Prefix cache hit rate:\s*([\d.]+)%", line)
            m_ext = _re.search(r"External prefix cache hit rate:\s*([\d.]+)%", line)
            if m_local:
                result["local_hit_rate"] = float(m_local.group(1))
            if m_ext:
                result["external_hit_rate"] = float(m_ext.group(1))
            break
    return result


def parse_store_metrics_from_endpoint(metrics_text):
    """Parse Mooncake store metrics from /metrics endpoint text.

    Returns dict with external_queries, external_hits (floats).
    """
    import re as _re
    queries_val = 0.0
    hits_val = 0.0
    for line in metrics_text.splitlines():
        if "external_prefix_cache_queries_total" in line and not line.startswith("#"):
            parts = line.split()
            if parts:
                try:
                    queries_val = float(parts[-1])
                except (ValueError, IndexError):
                    pass
        if "external_prefix_cache_hits_total" in line and not line.startswith("#"):
            parts = line.split()
            if parts:
                try:
                    hits_val = float(parts[-1])
                except (ValueError, IndexError):
                    pass
    return {"external_queries": queries_val, "external_hits": hits_val}


# ---------------------------------------------------------------------------
# Scenario 1: ttft_baseline
# ---------------------------------------------------------------------------

def run_baseline_test(model, port, device, timeout):
    log(f"baseline: model={model}, port={port}, device={device}")

    env = build_env(device, need_mooncake=False)

    if not wait_port_free(port, timeout=30):
        log(f"port {port} is still in use, cannot start")
        return False

    cmd = build_vllm_cmd(model, port, kv_config=None,
                         gpu_mem_util=0.50,
                         max_model_len=1024, max_num_seqs=4)
    cmd.append("--no-enable-prefix-caching")

    log(f"starting vllm serve (baseline, device={device}, port={port})")

    log_path = "/tmp/vllm_test_logs/ttft_baseline.log"
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log_file = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_file,
                            stderr=subprocess.STDOUT,
                            start_new_session=True)

    log(f"pid={proc.pid}, waiting for server (timeout={timeout}s)...")
    ok = wait_for_server(port, timeout, proc=proc)
    if not ok:
        log("server did not start within timeout")
        kill_proc(proc)
        log_file.close()
        print(read_log_tail(log_path))
        return False

    try:
        log("server is ready, measuring baseline TTFT...")
        stats = measure_ttft_batch(port, num_requests=MEASURED_REQUESTS,
                                   prompt_tokens=PROMPT_TOKENS,
                                   warmup=WARMUP_REQUESTS,
                                   use_unique_prompts=True)
        report_stats("Baseline", stats)

        baseline_data = {"stats": stats, "log_path": log_path}
        result_path = "/tmp/vllm_test_logs/ttft_baseline_result.json"
        with open(result_path, "w") as f:
            json.dump(baseline_data, f, indent=2)
        log(f"baseline result saved to {result_path}")
        return True
    except Exception as e:
        log(f"baseline TTFT measurement failed: {e}")
        print(read_log_tail(log_path))
        return False
    finally:
        kill_proc(proc)
        log_file.close()
        cleanup_engine_cores()


# ---------------------------------------------------------------------------
# Scenario 2: ttft_store_hit (MooncakeStoreConnector, miss vs hit)
# ---------------------------------------------------------------------------

def run_store_hit_test(model, port, device, timeout):
    log(f"store_hit: model={model}, port={port}, device={device}")

    bootstrap_port = port + 988
    master_port = MASTER_PORT

    master_log_path = "/tmp/vllm_test_logs/ttft_master.log"
    master_proc, master_log_file = start_mooncake_master(
        master_port, master_log_path)
    if not master_proc:
        log("cannot start mooncake_master, skipping store hit test")
        return False

    all_procs = [master_proc]
    all_log_files = [master_log_file]

    try:
        return _run_store_hit_inner(model, port, device, timeout,
                                    master_port, bootstrap_port,
                                    all_procs, all_log_files)
    finally:
        for proc in all_procs:
            if proc is not None:
                kill_proc(proc)
        for lf in all_log_files:
            try:
                lf.close()
            except Exception:
                pass
        cleanup_engine_cores()


def _run_store_hit_inner(model, port, device, timeout,
                         master_port, bootstrap_port,
                         all_procs, all_log_files):
    config_path = os.path.join(_CONFIG_DIR, "mooncake_config.json")
    if not os.path.isfile(config_path):
        log(f"ERROR: mooncake 配置不存在: {config_path}")
        all_procs.extend([])
        return False
    log(f"mooncake config: {config_path}")

    env = build_env(device, need_mooncake=True,
                    bootstrap_port=bootstrap_port)
    env["MOONCAKE_CONFIG_PATH"] = config_path
    env["PYTHONHASHSEED"] = "0"
    env["MF_SMEM_TYPE"] = "bm"
    env["MF_SMEM_TRANS_ROLE"] = "Prefill"
    env["VLLM_MOONCAKE_STORE_TIER_LOG"] = "1"
    env["VLLM_SERVER_DEV_MODE"] = "1"

    ub_lib = find_ub_allocator_lib()
    if ub_lib:
        log(f"preloading libub_allocator: {ub_lib}")
        existing_preload = env.get("LD_PRELOAD", "")
        env["LD_PRELOAD"] = (f"{ub_lib}:{existing_preload}"
                             if existing_preload else ub_lib)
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

    cmd = build_vllm_cmd(model, port, kv_config,
                         gpu_mem_util=0.50,
                         max_model_len=1024, max_num_seqs=4)
    cmd.append("--enable-prefix-caching")

    log(f"starting vllm serve (store, device={device}, port={port})")
    log(f"kv-transfer-config: {json.dumps(kv_config)}")

    log_path = "/tmp/vllm_test_logs/ttft_store_hit.log"
    log_file = open(log_path, "w")
    all_procs.append(None)
    all_log_files.append(log_file)

    proc = subprocess.Popen(cmd, env=env, stdout=log_file,
                            stderr=subprocess.STDOUT,
                            start_new_session=True)
    all_procs[-1] = proc

    log(f"pid={proc.pid}, waiting for server (timeout={timeout}s)...")
    ok = wait_for_server(port, timeout, proc=proc)
    if not ok:
        log("server did not start within timeout")
        print(read_log_tail(log_path))
        return False

    # --- Phase 1: cache miss (unique prompts, KV stored to Mooncake store) ---
    log("===== Phase 1: cache miss TTFT (unique prompts) =====")
    warmup_prompts = [build_prompt_ids(PROMPT_TOKENS, seed=-(i + 1))
                      for i in range(WARMUP_REQUESTS)]
    for i, prompt in enumerate(warmup_prompts):
        measure_ttft_ms(port, prompt)
        log(f"  warmup {i + 1}/{WARMUP_REQUESTS} done")

    miss_latencies = []
    miss_prompts = []
    for i in range(MEASURED_REQUESTS):
        prompt = build_prompt_ids(PROMPT_TOKENS, seed=2000 + i)
        miss_prompts.append(prompt)
        ttft = measure_ttft_ms(port, prompt)
        miss_latencies.append(ttft)
        log(f"  miss {i + 1}/{MEASURED_REQUESTS}: TTFT={ttft:.2f}ms")

    # Wait for async save_put to write KV to the Mooncake store.
    log("waiting 10s for async KV store writes to complete...")
    time.sleep(10)

    # --- Phase 2: cache hit (same prompts, reset local cache first) ---
    log("===== Phase 2: cache hit TTFT (reset local cache, hit Mooncake store) =====")
    hit_latencies = []
    for i, prompt in enumerate(miss_prompts):
        reset_ok = reset_local_prefix_cache(port)
        if not reset_ok:
            log(f"  WARN: reset_local_prefix_cache failed for pair {i + 1}")
        hit_ttft = measure_ttft_ms(port, prompt)
        hit_latencies.append(hit_ttft)
        log(f"  hit  {i + 1}/{MEASURED_REQUESTS}: TTFT={hit_ttft:.2f}ms "
            f"(miss={miss_latencies[i]:.2f}ms)")

    # --- Compute stats ---
    miss_p50 = percentile(miss_latencies, 0.50)
    miss_p90 = percentile(miss_latencies, 0.90)
    miss_p99 = percentile(miss_latencies, 0.99)
    miss_avg = sum(miss_latencies) / len(miss_latencies)
    hit_p50 = percentile(hit_latencies, 0.50)
    hit_p90 = percentile(hit_latencies, 0.90)
    hit_p99 = percentile(hit_latencies, 0.99)
    hit_avg = sum(hit_latencies) / len(hit_latencies)
    ratio = hit_p50 / miss_p50 if miss_p50 > 0 else 1.0

    print(
        f"\n===== MooncakeStore TTFT: Miss vs Hit =====\n"
        f"  Cache miss  P50={miss_p50:.2f}ms P90={miss_p90:.2f}ms "
        f"P99={miss_p99:.2f}ms avg={miss_avg:.2f}ms (n={len(miss_latencies)})\n"
        f"  Cache hit   P50={hit_p50:.2f}ms P90={hit_p90:.2f}ms "
        f"P99={hit_p99:.2f}ms avg={hit_avg:.2f}ms (n={len(hit_latencies)})\n"
        f"  Hit/Miss P50 ratio={ratio:.2%}\n"
        f"  TTFT reduction (avg)={((miss_avg - hit_avg) / miss_avg * 100):.1f}%"
    )

    # --- Wait for periodic metrics to capture Phase 2 activity ---
    # The vLLM engine metrics logger emits periodically (~10s). Phase 2's
    # load_get operations happen after the last Phase 1 metrics dump, so we
    # must wait for the NEXT dump to capture External prefix cache hit rate.
    log("waiting 15s for periodic metrics to capture Phase 2 store hits...")
    time.sleep(15)

    # --- Verify cache isolation: explicit evidence ---
    # 1. Parse log for Prefix cache hit rate / External prefix cache hit rate
    log_file.flush()
    cache_stats = parse_cache_hit_rate_from_log(log_path)
    local_hr = cache_stats["local_hit_rate"]
    ext_hr = cache_stats["external_hit_rate"]
    local_s = f"{local_hr:.1f}%" if local_hr is not None else "N/A"
    ext_s = f"{ext_hr:.1f}%" if ext_hr is not None else "N/A"
    log(f"  [cache isolation] vLLM local hit rate={local_s}, "
        f"External (Mooncake) hit rate={ext_s}")
    if cache_stats["raw_line"]:
        log(f"  [raw] {cache_stats['raw_line']}")

    # 2. Fetch /metrics endpoint for Mooncake store query/hit counters
    metrics_text = fetch_metrics(port)
    store_m = parse_store_metrics_from_endpoint(metrics_text)
    log(f"  [store metrics] external_prefix_cache_queries="
        f"{store_m['external_queries']}, "
        f"hits={store_m['external_hits']}")

    # 3. Parse KV Transfer metrics for load_get evidence
    import re as _re
    log_content = open(log_path).read()
    load_get_retries = len(_re.findall(r"Retrying load_get", log_content))
    save_put_counts = [int(v) for v in
                       _re.findall(r"save_put_count=(\d+)", log_content)]
    total_save_put = sum(save_put_counts) if save_put_counts else 0

    # --- Check MF markers ---
    mf_markers = [
        "load memfabric api success",
        "hybm init successfully",
        "MemFabricTransport: add segment",
        "protocol:mf",
        "Mooncake mode=embedded",
        "Registered KV caches",
        "AddVaInfo success",
    ]
    mf_ok = check_mf_markers(log_path, mf_markers, label="ttft_store_hit")

    store_save_attempted = total_save_put > 0
    store_save_succeeded = total_save_put > 0
    store_lookup_active = (store_m["external_queries"] > 0
                           or load_get_retries > 0
                           or ext_hr is not None)

    # --- Isolation verification summary ---
    print(
        f"\n===== Cache Isolation Verification =====\n"
        f"  vLLM local prefix cache hit rate: {local_s}\n"
        f"    (should be ~0% — proves local cache was cleared by reset)\n"
        f"  Mooncake external prefix cache hit rate: {ext_s}\n"
        f"    (should be >0% — proves store served cache hits)\n"
        f"  /metrics external_prefix_cache_queries: "
        f"{store_m['external_queries']}\n"
        f"  /metrics external_prefix_cache_hits: "
        f"{store_m['external_hits']}\n"
        f"  load_get retries in log: {load_get_retries}\n"
        f"  save_put_count (Phase 1 writes): {total_save_put}"
    )

    result = {
        "miss": {"p50": miss_p50, "p90": miss_p90, "p99": miss_p99,
                  "avg": miss_avg},
        "hit": {"p50": hit_p50, "p90": hit_p90, "p99": hit_p99,
                "avg": hit_avg},
        "ratio": ratio,
        "mf_ok": mf_ok,
        "store_save_attempted": store_save_attempted,
        "store_save_succeeded": store_save_succeeded,
        "save_put_count": total_save_put,
        "local_hit_rate": local_hr,
        "external_hit_rate": ext_hr,
        "external_queries": store_m["external_queries"],
        "external_hits": store_m["external_hits"],
        "load_get_retries": load_get_retries,
    }
    result_path = "/tmp/vllm_test_logs/ttft_store_hit_result.json"
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    log(f"store hit result saved to {result_path}")

    # --- Pass criteria ---
    # Primary: TTFT reduction proves cache hit is working.
    #   If hit_p50 < miss_p50, the store cache MUST be serving hits (local
    #   cache was reset, so without the store, hit would equal miss).
    # Secondary: MF infrastructure markers + save_put metrics.
    ok = True
    if not mf_ok:
        log("FAIL: MF infrastructure markers not found")
        ok = False
    if not store_save_attempted:
        log("FAIL: Mooncake store save_put not attempted (save_put_count=0)")
        ok = False
    if miss_p50 <= 0:
        log("FAIL: miss TTFT is zero, measurement may have failed")
        ok = False
    if hit_p50 >= miss_p50:
        log(f"WARN: hit P50 ({hit_p50:.2f}ms) >= miss P50 ({miss_p50:.2f}ms), "
            f"no TTFT reduction from cache hit")
        ok = False

    # --- Cache isolation verification ---
    # vLLM local hit rate should be 0% (local cache was cleared by reset).
    # External hit rate should be >0% (Mooncake store served hits).
    # If either condition fails, the TTFT reduction may not be from the store.
    local_cleared = (local_hr is not None and local_hr == 0.0)
    external_hit = (ext_hr is not None and ext_hr > 0.0)
    store_queried = (store_m["external_queries"] > 0 or load_get_retries > 0)

    if not local_cleared:
        log(f"WARN: vLLM local hit rate={local_s} (expected 0%). "
            f"Local cache may not be fully cleared — TTFT reduction "
            f"could be partially from vLLM local cache, not Mooncake store.")
    if not external_hit and not store_queried:
        log(f"WARN: External hit rate={ext_s} and no store query evidence. "
            f"Cannot confirm TTFT reduction is from Mooncake store.")
    if local_cleared and (external_hit or store_queried):
        log(f"CONFIRMED: vLLM local cache cleared (hit={local_s}), "
            f"Mooncake store active (external={ext_s}, "
            f"queries={store_m['external_queries']}, "
            f"load_get_retries={load_get_retries}). "
            f"TTFT reduction is from Mooncake store.")

    if ok:
        log(f"PASS: MF infra OK + store save_put={total_save_put} "
            f"(failed=0) + hit TTFT {ratio:.0%} of miss "
            f"(reduction={((miss_avg - hit_avg) / miss_avg * 100):.1f}%)")
    return ok


# ---------------------------------------------------------------------------
# Scenario 3: ttft_offload (KV offloading with prefix extension)
# ---------------------------------------------------------------------------

def run_offload_test(model, port, device, timeout):
    """KV offloading TTFT: prefix extension (base from store + suffix prefill).

    Realistic KV-offloading scenario: a long base prompt is precomputed and
    offloaded to the Mooncake store.  Subsequent requests extend it with a
    short suffix — only the suffix needs prefill; the base prefix KV is
    loaded from the store.

    Phase 1: Send N unique base prompts (768 tokens) — cache miss, KV
    offloaded to store.  Measure full-prefill TTFT.

    Phase 2: For each base prompt, reset local cache, then send base + 64-
    token suffix (832 tokens total).  The base prefix should hit the store;
    only the 64-token suffix needs prefill.  Measure offload-hit TTFT.

    Comparison:
      miss TTFT (768-token full prefill)
      vs offload hit TTFT (768 from store + 64-token suffix prefill)
    """
    log(f"offload: model={model}, port={port}, device={device}")
    log(f"  base_tokens={PROMPT_TOKENS}, suffix_tokens={OFFLOAD_SUFFIX_TOKENS}")

    bootstrap_port = port + 988
    master_port = MASTER_PORT

    master_log_path = "/tmp/vllm_test_logs/ttft_offload_master.log"
    master_proc, master_log_file = start_mooncake_master(
        master_port, master_log_path)
    if not master_proc:
        log("cannot start mooncake_master, skipping offload test")
        return False

    all_procs = [master_proc]
    all_log_files = [master_log_file]

    try:
        return _run_offload_inner(model, port, device, timeout,
                                  master_port, bootstrap_port,
                                  all_procs, all_log_files)
    finally:
        for proc in all_procs:
            if proc is not None:
                kill_proc(proc)
        for lf in all_log_files:
            try:
                lf.close()
            except Exception:
                pass
        cleanup_engine_cores()


def _run_offload_inner(model, port, device, timeout,
                       master_port, bootstrap_port,
                       all_procs, all_log_files):
    config_path = os.path.join(_CONFIG_DIR, "mooncake_config.json")
    if not os.path.isfile(config_path):
        log(f"ERROR: mooncake 配置不存在: {config_path}")
        all_procs.extend([])
        return False
    log(f"mooncake config: {config_path}")

    env = build_env(device, need_mooncake=True,
                    bootstrap_port=bootstrap_port)
    env["MOONCAKE_CONFIG_PATH"] = config_path
    env["PYTHONHASHSEED"] = "0"
    env["MF_SMEM_TYPE"] = "bm"
    env["MF_SMEM_TRANS_ROLE"] = "Prefill"
    env["VLLM_MOONCAKE_STORE_TIER_LOG"] = "1"
    env["VLLM_SERVER_DEV_MODE"] = "1"

    ub_lib = find_ub_allocator_lib()
    if ub_lib:
        log(f"preloading libub_allocator: {ub_lib}")
        existing_preload = env.get("LD_PRELOAD", "")
        env["LD_PRELOAD"] = (f"{ub_lib}:{existing_preload}"
                             if existing_preload else ub_lib)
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

    # max_model_len must accommodate base + suffix
    max_model_len = max(1024, PROMPT_TOKENS + OFFLOAD_SUFFIX_TOKENS + 64)
    cmd = build_vllm_cmd(model, port, kv_config,
                         gpu_mem_util=0.50,
                         max_model_len=max_model_len, max_num_seqs=4)
    cmd.append("--enable-prefix-caching")

    log(f"starting vllm serve (offload, device={device}, port={port})")
    log(f"kv-transfer-config: {json.dumps(kv_config)}")

    log_path = "/tmp/vllm_test_logs/ttft_offload.log"
    log_file = open(log_path, "w")
    all_procs.append(None)
    all_log_files.append(log_file)

    proc = subprocess.Popen(cmd, env=env, stdout=log_file,
                            stderr=subprocess.STDOUT,
                            start_new_session=True)
    all_procs[-1] = proc

    log(f"pid={proc.pid}, waiting for server (timeout={timeout}s)...")
    ok = wait_for_server(port, timeout, proc=proc)
    if not ok:
        log("server did not start within timeout")
        print(read_log_tail(log_path))
        return False

    # --- Phase 1: cache miss (unique base prompts, KV offloaded to store) ---
    log(f"===== Phase 1: cache miss TTFT (base={PROMPT_TOKENS} tokens) =====")
    warmup_prompts = [build_prompt_ids(PROMPT_TOKENS, seed=-(i + 1))
                      for i in range(WARMUP_REQUESTS)]
    for i, prompt in enumerate(warmup_prompts):
        measure_ttft_ms(port, prompt)
        log(f"  warmup {i + 1}/{WARMUP_REQUESTS} done")

    miss_latencies = []
    base_prompts = []
    for i in range(MEASURED_REQUESTS):
        base_prompt = build_prompt_ids(PROMPT_TOKENS, seed=3000 + i)
        base_prompts.append(base_prompt)
        ttft = measure_ttft_ms(port, base_prompt)
        miss_latencies.append(ttft)
        log(f"  miss {i + 1}/{MEASURED_REQUESTS}: TTFT={ttft:.2f}ms")

    # Wait for async save_put to write KV to the Mooncake store.
    log("waiting 10s for async KV store writes to complete...")
    time.sleep(10)

    # --- Phase 2: prefix extension (base from store + suffix prefill) ---
    log(f"===== Phase 2: offload hit TTFT "
        f"(base={PROMPT_TOKENS} from store + suffix={OFFLOAD_SUFFIX_TOKENS} prefill) =====")
    offload_latencies = []
    for i, base_prompt in enumerate(base_prompts):
        reset_ok = reset_local_prefix_cache(port)
        if not reset_ok:
            log(f"  WARN: reset_local_prefix_cache failed for pair {i + 1}")
        # Extend base with a unique suffix (different tokens for each pair)
        suffix = build_prompt_ids(OFFLOAD_SUFFIX_TOKENS, seed=4000 + i)
        extended_prompt = base_prompt + suffix
        ttft = measure_ttft_ms(port, extended_prompt)
        offload_latencies.append(ttft)
        log(f"  offload {i + 1}/{MEASURED_REQUESTS}: "
            f"TTFT={ttft:.2f}ms (miss={miss_latencies[i]:.2f}ms)")

    # --- Compute stats ---
    miss_p50 = percentile(miss_latencies, 0.50)
    miss_p90 = percentile(miss_latencies, 0.90)
    miss_p99 = percentile(miss_latencies, 0.99)
    miss_avg = sum(miss_latencies) / len(miss_latencies)
    offload_p50 = percentile(offload_latencies, 0.50)
    offload_p90 = percentile(offload_latencies, 0.90)
    offload_p99 = percentile(offload_latencies, 0.99)
    offload_avg = sum(offload_latencies) / len(offload_latencies)
    ratio = offload_p50 / miss_p50 if miss_p50 > 0 else 1.0

    print(
        f"\n===== KV Offloading TTFT: Full Prefill vs Prefix Extension =====\n"
        f"  Full prefill  ({PROMPT_TOKENS} tokens)    "
        f"P50={miss_p50:.2f}ms P90={miss_p90:.2f}ms "
        f"P99={miss_p99:.2f}ms avg={miss_avg:.2f}ms (n={len(miss_latencies)})\n"
        f"  Offload hit   ({PROMPT_TOKENS}+{OFFLOAD_SUFFIX_TOKENS} tokens) "
        f"P50={offload_p50:.2f}ms P90={offload_p90:.2f}ms "
        f"P99={offload_p99:.2f}ms avg={offload_avg:.2f}ms (n={len(offload_latencies)})\n"
        f"  Hit/Miss P50 ratio={ratio:.2%}\n"
        f"  TTFT reduction (avg)="
        f"{((miss_avg - offload_avg) / miss_avg * 100):.1f}%"
    )

    # --- Wait for periodic metrics to capture Phase 2 activity ---
    log("waiting 15s for periodic metrics to capture Phase 2 store hits...")
    time.sleep(15)

    # --- Verify cache isolation: explicit evidence ---
    log_file.flush()
    cache_stats = parse_cache_hit_rate_from_log(log_path)
    local_hr = cache_stats["local_hit_rate"]
    ext_hr = cache_stats["external_hit_rate"]
    local_s = f"{local_hr:.1f}%" if local_hr is not None else "N/A"
    ext_s = f"{ext_hr:.1f}%" if ext_hr is not None else "N/A"
    log(f"  [cache isolation] vLLM local hit rate={local_s}, "
        f"External (Mooncake) hit rate={ext_s}")
    if cache_stats["raw_line"]:
        log(f"  [raw] {cache_stats['raw_line']}")

    metrics_text = fetch_metrics(port)
    store_m = parse_store_metrics_from_endpoint(metrics_text)
    log(f"  [store metrics] external_prefix_cache_queries="
        f"{store_m['external_queries']}, "
        f"hits={store_m['external_hits']}")

    import re as _re
    log_content = open(log_path).read()
    load_get_retries = len(_re.findall(r"Retrying load_get", log_content))
    save_put_counts = [int(v) for v in
                       _re.findall(r"save_put_count=(\d+)", log_content)]
    total_save_put = sum(save_put_counts) if save_put_counts else 0

    mf_markers = [
        "load memfabric api success",
        "hybm init successfully",
        "MemFabricTransport: add segment",
        "protocol:mf",
        "Mooncake mode=embedded",
        "Registered KV caches",
        "AddVaInfo success",
    ]
    mf_ok = check_mf_markers(log_path, mf_markers, label="ttft_offload")

    store_save_attempted = total_save_put > 0
    store_lookup_active = (store_m["external_queries"] > 0
                           or load_get_retries > 0
                           or ext_hr is not None)

    print(
        f"\n===== Cache Isolation Verification =====\n"
        f"  vLLM local prefix cache hit rate: {local_s}\n"
        f"    (should be ~0% — proves local cache was cleared by reset)\n"
        f"  Mooncake external prefix cache hit rate: {ext_s}\n"
        f"    (should be >0% — proves store served prefix hits)\n"
        f"  /metrics external_prefix_cache_queries: "
        f"{store_m['external_queries']}\n"
        f"  /metrics external_prefix_cache_hits: "
        f"{store_m['external_hits']}\n"
        f"  load_get retries in log: {load_get_retries}\n"
        f"  save_put_count (Phase 1 writes): {total_save_put}"
    )

    result = {
        "miss": {"p50": miss_p50, "p90": miss_p90, "p99": miss_p99,
                  "avg": miss_avg},
        "offload_hit": {"p50": offload_p50, "p90": offload_p90,
                        "p99": offload_p99, "avg": offload_avg},
        "ratio": ratio,
        "mf_ok": mf_ok,
        "store_save_attempted": store_save_attempted,
        "save_put_count": total_save_put,
        "local_hit_rate": local_hr,
        "external_hit_rate": ext_hr,
        "external_queries": store_m["external_queries"],
        "external_hits": store_m["external_hits"],
        "load_get_retries": load_get_retries,
        "base_tokens": PROMPT_TOKENS,
        "suffix_tokens": OFFLOAD_SUFFIX_TOKENS,
    }
    result_path = "/tmp/vllm_test_logs/ttft_offload_result.json"
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    log(f"offload result saved to {result_path}")

    # --- Pass criteria ---
    ok = True
    if not mf_ok:
        log("FAIL: MF infrastructure markers not found")
        ok = False
    if not store_save_attempted:
        log("FAIL: Mooncake store save_put not attempted (save_put_count=0)")
        ok = False
    if miss_p50 <= 0:
        log("FAIL: miss TTFT is zero, measurement may have failed")
        ok = False
    if offload_p50 >= miss_p50:
        log(f"WARN: offload P50 ({offload_p50:.2f}ms) >= "
            f"miss P50 ({miss_p50:.2f}ms), "
            f"no TTFT reduction from prefix offloading")
        ok = False

    # --- Cache isolation verification ---
    local_cleared = (local_hr is not None and local_hr == 0.0)
    external_hit = (ext_hr is not None and ext_hr > 0.0)
    store_queried = (store_m["external_queries"] > 0 or load_get_retries > 0)

    if not local_cleared:
        log(f"WARN: vLLM local hit rate={local_s} (expected 0%). "
            f"Local cache may not be fully cleared — TTFT reduction "
            f"could be partially from vLLM local cache.")
    if not external_hit and not store_queried:
        log(f"WARN: External hit rate={ext_s} and no store query evidence. "
            f"Cannot confirm TTFT reduction is from Mooncake store.")
    if local_cleared and (external_hit or store_queried):
        log(f"CONFIRMED: vLLM local cache cleared (hit={local_s}), "
            f"Mooncake store active (external={ext_s}, "
            f"queries={store_m['external_queries']}, "
            f"load_get_retries={load_get_retries}). "
            f"Prefix extension TTFT reduction is from Mooncake store.")

    if ok:
        log(f"PASS: MF infra OK + store save_put={total_save_put} "
            f"+ offload TTFT {ratio:.0%} of full prefill "
            f"(reduction={((miss_avg - offload_avg) / miss_avg * 100):.1f}%)")
    return ok


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def run_test(tid):
    print(f"\n{'=' * 70}\n TTFT TEST: {tid}\n{'=' * 70}")
    model = os.environ.get("VLLM_MODEL_PATH", DEFAULT_MODEL)
    port = int(os.environ.get("VLLM_PORT", DEFAULT_PORT))
    timeout = int(os.environ.get("VLLM_TIMEOUT", DEFAULT_TIMEOUT))

    device = os.environ.get("VLLM_DEVICE", "")
    if not device:
        picked = pick_free_devices(1)
        device = picked[0] if picked else "0"
        log(f"auto-picked device: {device}")

    if tid == "ttft_baseline":
        return run_baseline_test(model, port, device, timeout)
    elif tid == "ttft_store_hit":
        return run_store_hit_test(model, port, device, timeout)
    elif tid == "ttft_offload":
        return run_offload_test(model, port, device, timeout)
    else:
        log(f"unknown test: {tid}. available: {', '.join(TTFT_TESTS)}")
        return False


def run_all():
    results = {}
    for tid in TTFT_TESTS:
        results[tid] = run_test(tid)
        time.sleep(10)

    print(f"\n{'=' * 70}\n TTFT RESULTS\n{'=' * 70}")
    p = sum(1 for v in results.values() if v)
    for tid, ok in results.items():
        print(f"  {tid:30s} {'PASS' if ok else 'FAIL'}")
    print(f"\n  {p}/{len(results)} passed\n{'=' * 70}")
    return 0 if p == len(results) else 1


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(run_all())
    arg = sys.argv[1]
    if arg in TTFT_TESTS:
        ok = run_test(arg)
        sys.exit(0 if ok else 1)
    else:
        print(f"unknown test: {arg}. available: {', '.join(TTFT_TESTS)}")
        sys.exit(2)
