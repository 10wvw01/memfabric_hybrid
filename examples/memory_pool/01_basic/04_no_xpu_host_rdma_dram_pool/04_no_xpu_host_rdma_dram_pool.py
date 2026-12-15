# Copyright: (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
#
# Prerequisite: build with `--build_hcom ON` (HOST_RDMA loads libhcom via dlopen).
# Tunable env vars (all optional, sensible defaults are applied when unset):
#   HCOM_RECV_DATA_SIZE, MF_HYBM_RDMA_SWAP_SPACE_SIZE
import logging

import torch
import memfabric_hybrid as mf
from memfabric_hybrid import bm

logging.basicConfig(level=logging.INFO, format="%(message)s")

ONE_GIB = 1 << 30  # 1 GB
COPY_BYTES = (4 * 1024, 64 * 1024, 1024 * 1024)  # 4 KB, 64 KB, 1 MB
STORE_URL = "tcp://127.0.0.1:8570"
WORLD_SIZE = 1
DEVICE_ID = 0


def main():
    mf.set_log_level(1)  # set log level to info.
    assert mf.initialize() == 0, "mf.initialize failed"
    bm_inited = False
    try:
        cfg = bm.BmConfig()
        assert bm.initialize(STORE_URL, WORLD_SIZE, DEVICE_ID, cfg) == 0, "bm.initialize failed"
        bm_inited = True
        # register DRAM in the big memory pool using HOST_RDMA protocol.
        handle = bm.create2(
            id=0,
            local_dram_size=ONE_GIB,
            max_dram_size=ONE_GIB,
            data_op_type=bm.BmDataOpType.HOST_RDMA,
        )
        assert handle.join() == 0, "join failed"
        host_gva = handle.peer_rank_ptr(0, bm.BmMemType.HOST)
        assert host_gva != 0, "peer_rank_ptr(HOST) returned 0"
        for n in COPY_BYTES:
            src = torch.arange(n // 4, dtype=torch.int32).contiguous()
            dst = torch.empty(n // 4, dtype=torch.int32)
            assert handle.copy_data(src.data_ptr(), host_gva, n, bm.BmCopyType.H2G, 0) == 0, "copy_data H2G failed"
            assert handle.copy_data(host_gva, dst.data_ptr(), n, bm.BmCopyType.G2H, 0) == 0, "copy_data G2H failed"
            assert torch.equal(dst, src), "copy round-trip mismatch"
        assert handle.leave() == 0, "leave failed"
        assert mf.get_last_err_msg() == "", mf.get_last_err_msg()
        handle.destroy()
    finally:
        if bm_inited:
            bm.uninitialize(0)
        mf.uninitialize()
    logging.info("04_no_xpu_host_rdma_dram_pool ok")


if __name__ == "__main__":
    main()
