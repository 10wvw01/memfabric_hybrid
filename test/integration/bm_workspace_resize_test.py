"""Run against a built _pymf_hybrid on idle 310P devices; world size 1 or 2."""
import argparse
import ctypes
import multiprocessing as mp
import socket

MIB = 1 << 20


def worker(rank, world, port, barrier):
    import _pymf_hybrid as mf
    bm = mf.bm
    assert mf.initialize(0) == 0
    config = bm.BmConfig()
    config.auto_ranking = False
    config.rank_id = rank
    config.start_store = rank == 0
    config.operation_timeout = 20
    assert bm.initialize(f"tcp://127.0.0.1:{port}", world, rank, config) == 0
    pool = bm.create2(0, 0, 0, local_hbm_size=0, max_hbm_size=16 * MIB)
    assert pool is not None
    assert pool.join() == 0
    barrier.wait(30)
    device = bm.BmMemType.DEVICE
    assert pool.get_local_mem_extents(device) == []
    first_address = None
    acl = ctypes.CDLL("libascendcl.so")
    released_deltas = []
    for cycle in range(3):
        for target in (2 * MIB, 6 * MIB):
            ret = pool.resize_local_mem(device, target)
            assert ret == 0, (rank, cycle, target, ret)
        extents = pool.get_local_mem_extents(device)
        # A collective validation failure must leave all mappings usable.
        assert pool.resize_local_mem(device, 4 * MIB) != 0
        assert pool.get_local_mem_extents(device) == extents
        assert [item["size"] for item in extents] == [2 * MIB, 4 * MIB], extents
        base = extents[0]["local_device_addr"]
        if first_address is None:
            first_address = base
        assert base == first_address
        assert extents[1]["local_device_addr"] == base + 2 * MIB
        # A four MiB transfer spans the independently created handles.
        data = (ctypes.c_ubyte * (4 * MIB))(*([0x31 + rank] * (4 * MIB)))
        output = (ctypes.c_ubyte * (4 * MIB))()
        gva = pool.peer_rank_ptr(rank)
        assert pool.copy_data(ctypes.addressof(data), gva + MIB, 4 * MIB, bm.BmCopyType.H2G) == 0
        assert pool.copy_data(gva + MIB, ctypes.addressof(output), 4 * MIB, bm.BmCopyType.G2H) == 0
        assert bytes(data) == bytes(output)
        barrier.wait(30)
        if world > 1:
            peer = pool.peer_rank_ptr(1 - rank)
            assert pool.copy_data(ctypes.addressof(data), peer + MIB, 4 * MIB, bm.BmCopyType.H2G) == 0
            barrier.wait(30)
            assert pool.copy_data(gva + MIB, ctypes.addressof(output), 4 * MIB, bm.BmCopyType.G2H) == 0
            assert bytes(output) == bytes([0x31 + 1 - rank]) * (4 * MIB)
        barrier.wait(30)
        before_free, total = ctypes.c_size_t(), ctypes.c_size_t()
        info_before = acl.aclrtGetMemInfo(0, ctypes.byref(before_free), ctypes.byref(total))
        assert pool.resize_local_mem(device, 2 * MIB) == 0
        assert pool.get_local_mem_extents(device) == [extents[0]]
        assert pool.resize_local_mem(device, 0) == 0
        assert pool.get_local_mem_extents(device) == []
        after_free = ctypes.c_size_t()
        info_after = acl.aclrtGetMemInfo(0, ctypes.byref(after_free), ctypes.byref(total))
        if info_before == info_after == 0:
            print(f"rank={rank} cycle={cycle} device_free_before_trim={before_free.value} "
                  f"device_free_after_trim={after_free.value}", flush=True)
            released_deltas.append(after_free.value - before_free.value)
        # The released capacity is available to a separate ACL allocation.
        independent = ctypes.c_void_p()
        assert acl.aclrtMalloc(ctypes.byref(independent), ctypes.c_size_t(6 * MIB), 0) == 0
        assert acl.aclrtFree(independent) == 0
    if released_deltas:
        # Driver free-memory counters include background runtime allocations.
        assert max(released_deltas) >= 6 * MIB, released_deltas
    barrier.wait(30)
    pool.destroy()
    bm.uninitialize()
    mf.uninitialize()
    print(f"rank={rank} grow/cross-extent-copy/trim/regrow PASS", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-size", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    context = mp.get_context("spawn")
    barrier = context.Barrier(args.world_size)
    workers = [context.Process(target=worker, args=(rank, args.world_size, port, barrier))
               for rank in range(args.world_size)]
    for process in workers:
        process.start()
    for process in workers:
        process.join(180)
    for process in workers:
        if process.is_alive():
            process.terminate()
        assert process.exitcode == 0, process.exitcode


if __name__ == "__main__":
    main()
