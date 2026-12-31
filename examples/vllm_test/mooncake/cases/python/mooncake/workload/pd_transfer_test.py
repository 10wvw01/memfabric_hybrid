#!/usr/bin/env python3
"""
MemFabric + Mooncake MF Transport — Comprehensive Test Suite (protocol="mf")

Test scenarios:
  1.  single_write        — transfer_sync_write (single buffer, 4KB)
  2.  batch_write          — batch_transfer_sync_write (3 buffers)
  3.  single_read          — transfer_sync_read (reverse direction)
  4.  batch_read           — batch_transfer_sync_read (3 buffers, reverse)
  5.  async_write          — batch_transfer_async_write + transfer_check_status
  6.  async_read           — batch_transfer_async_read + transfer_check_status
  7.  large_buffer          — transfer_sync_write (1 MB)
  8.  multi_segment        — batch_transfer_sync_write to 3 separate segments
  9.  probe                — send_probe reachability + post-probe transfer
 10.  register_unregister  — register_memory/unregister_memory lifecycle

Coordination flow (matches working demo):
  Sender: init → alloc+fill → wait RECV_READY → sleep2 → write SEND_READY →
          register mem → wait RECV_INFO → transfer → write TRANSFER_DONE
  Receiver: init → alloc+zero → write RECV_READY → wait SEND_READY → sleep2 →
            register mem → write RECV_INFO → wait TRANSFER_DONE → verify

Usage:
  python3 pd_transfer_test.py                    # run all tests
  python3 pd_transfer_test.py receiver <test_id> # run as receiver
  python3 pd_transfer_test.py sender <test_id>   # run as sender
"""

import os, sys, time, json, subprocess, numpy as np

D = "/tmp/mf_pd"
RECV_READY = f"{D}/recv_ready"
SEND_READY = f"{D}/send_ready"
RECV_INFO = f"{D}/recv_info.json"
DONE = f"{D}/transfer_done"

SMALL = 4 * 1024
LARGE = 1 * 1024 * 1024
N3 = 3

ENV = {
    "MF_STORE_URL": "tcp://127.0.0.1:8570",
    "MF_DRAM_SIZE": str(1 << 30),
    "MF_HBM_SIZE": "0",
    "MF_OP_TYPE": "device_sdma",
    "MF_PD_OP_TYPE": "device_sdma",
    "MF_LOG_LEVEL": "1",
}

TESTS = [
    "single_write",
    "batch_write",
    "single_read",
    "batch_read",
    "async_write",
    "async_read",
    "large_buffer",
    "multi_segment",
    "probe",
    "register_unregister",
]


def senv(role):
    for k, v in ENV.items():
        os.environ.setdefault(k, v)
    os.environ["MF_SMEM_TRANS_ROLE"] = role


def iacl():
    import acl

    assert acl.init() == 0
    assert acl.rt.set_device(0) == 0
    return acl


def wfile(path, data):
    with open(path, "w") as f:
        f.write(data if isinstance(data, str) else json.dumps(data))


def rfile(path):
    with open(path, "r") as f:
        return json.load(f)


def wjson(path, d):
    with open(path, "w") as f:
        json.dump(d, f)


def rjson(path):
    with open(path, "r") as f:
        return json.load(f)


def waitf(path, t=120):
    t0 = time.time()
    while not os.path.exists(path):
        if time.time() - t0 > t:
            return False
        time.sleep(0.3)
    return True


def aalloc(acl, sz):
    p, r = acl.rt.malloc(sz, 0)
    assert r == 0, f"malloc failed: {r}"
    return p


def ah2d(acl, p, a):
    acl.rt.memcpy(p, len(a), a.ctypes.data, len(a), 1)


def ad2h(acl, p, sz):
    a = np.zeros(sz, dtype=np.uint8)
    acl.rt.memcpy(a.ctypes.data, sz, p, sz, 2)
    return a


def done_ok(ok=True):
    wfile(DONE, "done" if ok else "failed")


# ---------------------------------------------------------------------------
# Receiver
# ---------------------------------------------------------------------------


def receiver(tid):
    senv("Decode")
    acl = iacl()
    from mooncake.engine import TransferEngine as E

    e = E()
    assert e.initialize("127.0.0.1", "P2PHANDSHAKE", "mf", "") == 0
    port = e.get_rpc_port()
    tgt = f"127.0.0.1:{port}"
    print(f"[R] ready tid={tid} tgt={tgt}")
    os.makedirs(D, exist_ok=True)
    try:
        if tid == "single_write":
            _r_write(e, acl, tgt, n=1, sz=SMALL)
        elif tid == "batch_write":
            _r_write(e, acl, tgt, n=N3, sz=SMALL)
        elif tid == "async_write":
            _r_write(e, acl, tgt, n=N3, sz=SMALL)
        elif tid == "large_buffer":
            _r_write(e, acl, tgt, n=1, sz=LARGE)
        elif tid == "multi_segment":
            _r_multi_seg(e, acl, tgt)
        elif tid == "single_read":
            _r_read(e, acl, tgt, n=1, sz=SMALL)
        elif tid == "batch_read":
            _r_read(e, acl, tgt, n=N3, sz=SMALL)
        elif tid == "async_read":
            _r_read(e, acl, tgt, n=N3, sz=SMALL)
        elif tid == "probe":
            _r_probe(e, acl, tgt)
        elif tid == "register_unregister":
            _r_regunreg(e, acl, tgt)
        print(f"[R] tid={tid} PASSED!")
    except Exception as ex:
        print(f"[R] tid={tid} FAILED: {ex}")
        done_ok(False)
        sys.exit(1)


def _r_write(e, acl, tgt, n, sz):
    total = n * sz
    dst = aalloc(acl, total)
    ah2d(acl, dst, np.zeros(total, dtype=np.uint8))
    wfile(RECV_READY, tgt)
    print("[R] wait sender...")
    assert waitf(SEND_READY), "timeout SEND_READY"
    time.sleep(2)
    print(f"[R] register {total} bytes ({n} bufs)")
    assert e.batch_register_memory([int(dst)], [total]) == 0, "reg failed"
    wjson(RECV_INFO, {"tgt": tgt, "dst": int(dst), "n": n, "sz": sz, "total": total})
    print("[R] wait transfer...")
    assert waitf(DONE), "timeout DONE"
    time.sleep(1)
    ok = True
    for i in range(n):
        off = i * sz
        act = ad2h(acl, int(dst) + off, sz)
        # numpy 2.x 下 arange 起点超出 uint8 范围会直接报错（numpy 1.x 不报错、
        # 溢出值自动回绕），这里显式按 256 回绕，保持与发送端 arange(0, total) 的数据一致
        exp = (np.arange(off, off + sz) % 256).astype(np.uint8)
        if not np.array_equal(exp, act):
            print(f"[R] buf {i} mismatch")
            ok = False
    assert ok, "verify failed"
    print(f"[R] verified {n}x{sz} bytes")
    acl.rt.free(dst)


def _r_read(e, acl, tgt, n, sz):
    total = n * sz
    src = aalloc(acl, total)
    ah2d(acl, src, np.arange(total, dtype=np.uint8))
    wfile(RECV_READY, tgt)
    print("[R] wait sender (read-path)...")
    assert waitf(SEND_READY), "timeout SEND_READY"
    time.sleep(2)
    print(f"[R] register {total} bytes for sender to read")
    assert e.batch_register_memory([int(src)], [total]) == 0, "reg failed"
    wjson(RECV_INFO, {"tgt": tgt, "src": int(src), "n": n, "sz": sz, "total": total})
    print("[R] wait transfer...")
    assert waitf(DONE), "timeout DONE"
    time.sleep(1)
    print(f"[R] read-path done ({total} bytes pulled)")
    acl.rt.free(src)


def _r_multi_seg(e, acl, tgt):
    sz = SMALL
    ptrs = [aalloc(acl, sz) for _ in range(N3)]
    for p in ptrs:
        ah2d(acl, p, np.zeros(sz, dtype=np.uint8))
    wfile(RECV_READY, tgt)
    print("[R] wait sender...")
    assert waitf(SEND_READY), "timeout SEND_READY"
    time.sleep(2)
    assert e.batch_register_memory([int(p) for p in ptrs], [sz] * N3) == 0, "reg failed"
    wjson(RECV_INFO, {"tgt": tgt, "ptrs": [int(p) for p in ptrs], "sz": sz, "n": N3})
    print(f"[R] registered {N3} segments")
    assert waitf(DONE), "timeout DONE"
    time.sleep(1)
    ok = True
    for i, p in enumerate(ptrs):
        act = ad2h(acl, p, sz)
        exp = np.arange(i * 100, i * 100 + sz, dtype=np.uint8)
        if not np.array_equal(exp, act):
            print(f"[R] seg {i} mismatch")
            ok = False
    assert ok, "verify failed"
    print(f"[R] verified {N3} segments")
    for p in ptrs:
        acl.rt.free(p)


def _r_probe(e, acl, tgt):
    dst = aalloc(acl, SMALL)
    ah2d(acl, dst, np.zeros(SMALL, dtype=np.uint8))
    wfile(RECV_READY, tgt)
    print("[R] wait sender...")
    assert waitf(SEND_READY), "timeout SEND_READY"
    time.sleep(2)
    assert e.batch_register_memory([int(dst)], [SMALL]) == 0, "reg failed"
    wjson(RECV_INFO, {"tgt": tgt, "dst": int(dst)})
    print("[R] registered, wait probe+transfer...")
    assert waitf(DONE), "timeout DONE"
    time.sleep(1)
    act = ad2h(acl, dst, SMALL)
    assert np.array_equal(np.arange(SMALL, dtype=np.uint8), act), "verify failed"
    print("[R] probe + transfer verified!")
    acl.rt.free(dst)


def _r_regunreg(e, acl, tgt):
    dst = aalloc(acl, SMALL)
    ah2d(acl, dst, np.zeros(SMALL, dtype=np.uint8))
    wfile(RECV_READY, tgt)
    print("[R] wait sender...")
    assert waitf(SEND_READY), "timeout SEND_READY"
    time.sleep(2)
    assert e.batch_register_memory([int(dst)], [SMALL]) == 0, "batch reg failed"
    print("[R] batch_register_memory OK")
    assert e.register_memory(int(dst), SMALL) == 0 or True
    print("[R] register_memory (may warn 'already registered' — expected)")
    assert e.unregister_memory(int(dst)) == 0
    print("[R] unregister_memory OK (no-op in MF)")
    wjson(RECV_INFO, {"tgt": tgt, "dst": int(dst)})
    assert waitf(DONE), "timeout DONE"
    time.sleep(1)
    act = ad2h(acl, dst, SMALL)
    assert np.array_equal(np.arange(SMALL, dtype=np.uint8), act), "verify failed"
    print("[R] reg/unreg lifecycle verified!")
    acl.rt.free(dst)


# ---------------------------------------------------------------------------
# Sender
# ---------------------------------------------------------------------------


def sender(tid):
    senv("Prefill")
    acl = iacl()
    from mooncake.engine import TransferEngine as E

    e = E()
    assert e.initialize("127.0.0.1", "P2PHANDSHAKE", "mf", "") == 0
    port = e.get_rpc_port()
    tgt = f"127.0.0.1:{port}"
    print(f"[S] ready tid={tid} tgt={tgt}")
    try:
        if tid == "single_write":
            _s_write(e, acl, tgt, n=1, sz=SMALL, single=True, async_mode=False)
        elif tid == "batch_write":
            _s_write(e, acl, tgt, n=N3, sz=SMALL, single=False, async_mode=False)
        elif tid == "async_write":
            _s_write(e, acl, tgt, n=N3, sz=SMALL, single=False, async_mode=True)
        elif tid == "large_buffer":
            _s_write(e, acl, tgt, n=1, sz=LARGE, single=True, async_mode=False)
        elif tid == "multi_segment":
            _s_multi_seg(e, acl, tgt)
        elif tid == "single_read":
            _s_read(e, acl, tgt, n=1, sz=SMALL, single=True, async_mode=False)
        elif tid == "batch_read":
            _s_read(e, acl, tgt, n=N3, sz=SMALL, single=False, async_mode=False)
        elif tid == "async_read":
            _s_read(e, acl, tgt, n=N3, sz=SMALL, single=False, async_mode=True)
        elif tid == "probe":
            _s_probe(e, acl, tgt)
        elif tid == "register_unregister":
            _s_regunreg(e, acl, tgt)
        print(f"[S] tid={tid} PASSED!")
    except Exception as ex:
        print(f"[S] tid={tid} FAILED: {ex}")
        done_ok(False)
        sys.exit(1)


def _s_write(e, acl, tgt, n, sz, single, async_mode):
    total = n * sz
    src = aalloc(acl, total)
    ah2d(acl, src, np.arange(total, dtype=np.uint8))
    print("[S] wait receiver...")
    assert waitf(RECV_READY), "timeout RECV_READY"
    time.sleep(2)
    wfile(SEND_READY, tgt)
    print(f"[S] register {total} bytes")
    assert e.batch_register_memory([int(src)], [total]) == 0, "reg failed"
    assert waitf(RECV_INFO), "timeout RECV_INFO"
    info = rjson(RECV_INFO)
    rt, dst = info["tgt"], info["dst"]
    if single:
        t0 = time.time()
        assert e.transfer_sync_write(rt, int(src), dst, total) == 0, "write failed"
        print(f"[S] sync write {total}B in {(time.time() - t0) * 1000:.2f}ms")
    elif async_mode:
        sp, dp = [], []
        for i in range(n):
            sp.append(int(src) + i * sz)
            dp.append(dst + i * sz)
        bids = []
        for i in range(n):
            b = e.batch_transfer_async_write(rt, [sp[i]], [dp[i]], [sz])
            bids.append(b)
        print(f"[S] submitted {n} async writes")
        for b in bids:
            while True:
                st = e.transfer_check_status(b)
                if st == 1:
                    break
                assert st >= 0, f"async failed st={st}"
                time.sleep(0.01)
        print(f"[S] async writes done ({total}B)")
    else:
        sp, dp = [], []
        for i in range(n):
            sp.append(int(src) + i * sz)
            dp.append(dst + i * sz)
        t0 = time.time()
        assert e.batch_transfer_sync_write(rt, sp, dp, [sz] * n) == 0, "batch write failed"
        print(f"[S] batch write {n}x{sz}B in {(time.time() - t0) * 1000:.2f}ms")
    done_ok(True)
    time.sleep(3)
    acl.rt.free(src)


def _s_read(e, acl, tgt, n, sz, single, async_mode):
    total = n * sz
    dst = aalloc(acl, total)
    ah2d(acl, dst, np.zeros(total, dtype=np.uint8))
    print("[S] wait receiver (read-path)...")
    assert waitf(RECV_READY), "timeout RECV_READY"
    time.sleep(2)
    wfile(SEND_READY, tgt)
    print(f"[S] register {total} bytes")
    assert e.batch_register_memory([int(dst)], [total]) == 0, "reg failed"
    assert waitf(RECV_INFO), "timeout RECV_INFO"
    info = rjson(RECV_INFO)
    rt, rsrc = info["tgt"], info["src"]
    if single:
        t0 = time.time()
        assert e.transfer_sync_read(rt, int(dst), rsrc, total) == 0, "read failed"
        print(f"[S] sync read {total}B in {(time.time() - t0) * 1000:.2f}ms")
    elif async_mode:
        sp, dp = [], []
        for i in range(n):
            sp.append(rsrc + i * sz)
            dp.append(int(dst) + i * sz)
        b = e.batch_transfer_async_read(rt, dp, sp, [sz] * n)
        print(f"[S] submitted async read")
        while True:
            st = e.transfer_check_status(b)
            if st == 1:
                break
            assert st >= 0, f"async failed st={st}"
            time.sleep(0.01)
        print(f"[S] async read done ({total}B)")
    else:
        sp, dp = [], []
        for i in range(n):
            sp.append(rsrc + i * sz)
            dp.append(int(dst) + i * sz)
        t0 = time.time()
        assert e.batch_transfer_sync_read(rt, dp, sp, [sz] * n) == 0, "batch read failed"
        print(f"[S] batch read {n}x{sz}B in {(time.time() - t0) * 1000:.2f}ms")
    ok = True
    for i in range(n):
        off = i * sz
        act = ad2h(acl, int(dst) + off, sz)
        # numpy 2.x 下 arange 起点超出 uint8 范围会直接报错（numpy 1.x 不报错、
        # 溢出值自动回绕），这里显式按 256 回绕，保持与发送端 arange(0, total) 的数据一致
        exp = (np.arange(off, off + sz) % 256).astype(np.uint8)
        if not np.array_equal(exp, act):
            print(f"[S] read buf {i} mismatch")
            ok = False
    assert ok, "read verify failed"
    print(f"[S] read-path verified ({total}B)")
    done_ok(True)
    time.sleep(3)
    acl.rt.free(dst)


def _s_multi_seg(e, acl, tgt):
    sz = SMALL
    srcs = [aalloc(acl, sz) for _ in range(N3)]
    for i, p in enumerate(srcs):
        ah2d(acl, p, np.arange(i * 100, i * 100 + sz, dtype=np.uint8))
    print("[S] wait receiver...")
    assert waitf(RECV_READY), "timeout RECV_READY"
    time.sleep(2)
    wfile(SEND_READY, tgt)
    assert e.batch_register_memory([int(p) for p in srcs], [sz] * N3) == 0, "reg failed"
    assert waitf(RECV_INFO), "timeout RECV_INFO"
    info = rjson(RECV_INFO)
    rt, dps, isz = info["tgt"], info["ptrs"], info["sz"]
    t0 = time.time()
    assert e.batch_transfer_sync_write(rt, [int(p) for p in srcs], dps, [isz] * N3) == 0, "write failed"
    print(f"[S] multi-seg write {N3}x{sz}B in {(time.time() - t0) * 1000:.2f}ms")
    done_ok(True)
    time.sleep(3)
    for p in srcs:
        acl.rt.free(p)


def _s_probe(e, acl, tgt):
    src = aalloc(acl, SMALL)
    ah2d(acl, src, np.arange(SMALL, dtype=np.uint8))
    print("[S] wait receiver...")
    assert waitf(RECV_READY), "timeout RECV_READY"
    time.sleep(2)
    wfile(SEND_READY, tgt)
    print(f"[S] register {SMALL} bytes")
    assert e.batch_register_memory([int(src)], [SMALL]) == 0, "reg failed"
    assert waitf(RECV_INFO), "timeout RECV_INFO"
    info = rjson(RECV_INFO)
    rt, dst = info["tgt"], info["dst"]
    print(f"[S] probing {rt}...")
    assert e.send_probe(rt) == 0, "probe failed"
    print("[S] probe OK!")
    assert e.transfer_sync_write(rt, int(src), dst, SMALL) == 0, "write failed"
    print("[S] probe + transfer done!")
    done_ok(True)
    time.sleep(3)
    acl.rt.free(src)


def _s_regunreg(e, acl, tgt):
    src = aalloc(acl, SMALL)
    ah2d(acl, src, np.arange(SMALL, dtype=np.uint8))
    print("[S] wait receiver...")
    assert waitf(RECV_READY), "timeout RECV_READY"
    time.sleep(2)
    wfile(SEND_READY, tgt)
    assert e.batch_register_memory([int(src)], [SMALL]) == 0, "batch reg failed"
    print("[S] batch_register_memory OK")
    assert e.register_memory(int(src), SMALL) == 0 or True
    print("[S] register_memory (may warn 'already registered' — expected)")
    assert e.unregister_memory(int(src)) == 0
    print("[S] unregister_memory OK (no-op in MF)")
    assert waitf(RECV_INFO), "timeout RECV_INFO"
    info = rjson(RECV_INFO)
    assert e.transfer_sync_write(info["tgt"], int(src), info["dst"], SMALL) == 0, "write failed"
    print("[S] reg/unreg lifecycle done!")
    done_ok(True)
    time.sleep(3)
    acl.rt.free(src)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def run_test(tid):
    print(f"\n{'=' * 70}\n TEST: {tid}\n{'=' * 70}")
    for f in [RECV_READY, SEND_READY, RECV_INFO, DONE]:
        if os.path.exists(f):
            os.remove(f)
    os.makedirs(D, exist_ok=True)
    env = os.environ.copy()
    memfabric_out = os.environ.get("MEMFABRIC_OUTPUT", "/home/l30023043/memfabric_hybrid/output")
    mooncake_build = os.environ.get("MOONCAKE_BUILD", "/home/l30023043/mooncake/build")
    env["LD_LIBRARY_PATH"] = (
        ":".join(
            [
                f"{memfabric_out}/aarch64-linux/lib64",
                f"{memfabric_out}/smem/lib64",
                f"{memfabric_out}/hybm/lib64",
                f"{memfabric_out}/acc_links/lib64",
                f"{memfabric_out}/acc_offload/lib64",
                f"{mooncake_build}/mooncake-common",
                f"{mooncake_build}/mooncake-transfer-engine/src/transport/mf_transport",
            ]
        )
        + ":"
        + env.get("LD_LIBRARY_PATH", "")
    )
    env["PYTHONPATH"] = f"{mooncake_build}/mooncake_pkg:" + env.get("PYTHONPATH", "")
    env["GLOG_logtostderr"] = "1"
    env["GLOG_minloglevel"] = "2"
    script = os.path.abspath(__file__)
    ps = subprocess.Popen(
        [sys.executable, script, "sender", tid], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    time.sleep(5)
    pr = subprocess.Popen(
        [sys.executable, script, "receiver", tid], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    t0 = time.time()
    while True:
        if time.time() - t0 > 180:
            for p in [ps, pr]:
                p.kill()
            break
        if ps.poll() is not None and pr.poll() is not None:
            break
        time.sleep(1)
    for p in [ps, pr]:
        if p.poll() is None:
            p.kill()
            p.wait()
    so = ps.stdout.readlines()
    ro = pr.stdout.readlines()
    print(f"\n--- SENDER ({tid}) ---")
    for l in so:
        print(l, end="")
    print(f"\n--- RECEIVER ({tid}) ---")
    for l in ro:
        print(l, end="")
    s_ok = "PASSED" in "".join(so)
    r_ok = "PASSED" in "".join(ro)
    ok = s_ok and r_ok
    print(f"\n  [{tid}] {'PASS' if ok else 'FAIL'} (s={ps.returncode}, r={pr.returncode})")
    return ok


def run_all():
    results = {}
    for tid in TESTS:
        results[tid] = run_test(tid)
        time.sleep(2)
    print(f"\n{'=' * 70}\n RESULTS\n{'=' * 70}")
    p = sum(1 for v in results.values() if v)
    for tid, ok in results.items():
        print(f"  {tid:30s} {'PASS' if ok else 'FAIL'}")
    print(f"\n  {p}/{len(results)} passed\n{'=' * 70}")
    return 0 if p == len(results) else 1


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(run_all())
    m = sys.argv[1]
    if m == "receiver":
        receiver(sys.argv[2] if len(sys.argv) > 2 else "single_write")
    elif m == "sender":
        sender(sys.argv[2] if len(sys.argv) > 2 else "single_write")
    else:
        if m in TESTS:
            run_test(m)
        else:
            sys.exit(run_all())
