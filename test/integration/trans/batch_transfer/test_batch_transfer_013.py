# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.

from ..trans_helpers import CopyLayout, prepare_copy, verify_rejected

SMALL_BLOCK_BYTES = 4 << 10
MEDIUM_BLOCK_BYTES = 8 << 10
LARGE_BLOCK_BYTES = 12 << 10
REJECTED_RET = -1
UNKNOWN_BATCH_ID = 0

LAYOUT = (
    CopyLayout("async_copy_rejected_4k", "hbm", "hbm", SMALL_BLOCK_BYTES),
    CopyLayout("async_copy_rejected_8k", "hbm", "hbm", MEDIUM_BLOCK_BYTES),
    CopyLayout("async_copy_rejected_12k", "hbm", "hbm", LARGE_BLOCK_BYTES),
)


class TestBatchTransfer013:
    """
    单节点双进程，由 rank0 调用 batch_transfer_copy 的批量参数异常路径，源在 rank0。
    准备 3 个已批量注册的 HBM 块：4 KiB、8 KiB、12 KiB。
    先传入少一个长度的 lengths，再传入少一个目标地址的 peer_buffers，两次都必须返回 -1。
    随后用从未签发的 batch id（0）调用 batch_transfer_status_query，必须返回查询错误且不带拷贝结果，
    不能返回“仍在执行”。
    失败后逐块校验源、目标和两端 guard 均保持预置值，未发生部分拷贝。
    """

    APIS = ("batch_transfer_copy", "batch_transfer_status_query", "batch_register_memory")
    PROTOCOLS = ("sdma",)
    SOURCE_RANK = 0
    SEED = 213

    def test_async_batch_copy_rejected(self, trans_pool):
        trans_pool.run(type(self))

    def setup(self, ctx):
        self.buffers = prepare_copy(ctx, LAYOUT, self.SOURCE_RANK, self.SEED, registration="batch")

    def run(self, ctx):
        from memfabric_hybrid import TransferOpcode

        if ctx.rank == self.SOURCE_RANK:
            for label, peer_ptrs, lengths in (
                ("lengths", self.buffers.peer_ptrs(), self.buffers.lengths()[:-1]),
                ("peer_buffers", self.buffers.peer_ptrs()[:-1], self.buffers.lengths()),
            ):
                ret = ctx.engine.batch_transfer_copy(
                    self.buffers.peer["session"],
                    self.buffers.local_ptrs(),
                    peer_ptrs,
                    lengths,
                    TransferOpcode.Write,
                )
                if ret != REJECTED_RET:
                    raise AssertionError(
                        f"batch_transfer_copy {label} mismatch returned {ret}, expected {REJECTED_RET}"
                    )
            query_rc, copy_rc = ctx.engine.batch_transfer_status_query(UNKNOWN_BATCH_ID)
            if query_rc >= 0 or copy_rc is not None:
                raise AssertionError(
                    f"unknown batch id returned ({query_rc}, {copy_rc}), expected a query error and no copy result"
                )
        verify_rejected(ctx, self.buffers, "async_batch_copy_rejected")

    def teardown(self, ctx):
        pass
