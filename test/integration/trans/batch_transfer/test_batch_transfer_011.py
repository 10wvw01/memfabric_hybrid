# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.

from ..trans_helpers import CopyLayout, prepare_copy, verify_copy, wait_batch_copy

SMALL_BLOCK_BYTES = 4 << 10
MEDIUM_BLOCK_BYTES = 8 << 10
LARGE_BLOCK_BYTES = 12 << 10

LAYOUT = (
    CopyLayout("async_copy_4k", "hbm", "hbm", SMALL_BLOCK_BYTES),
    CopyLayout("async_copy_8k", "hbm", "hbm", MEDIUM_BLOCK_BYTES),
    CopyLayout("async_copy_12k", "hbm", "hbm", LARGE_BLOCK_BYTES),
)


class TestBatchTransfer011:
    """
    单节点双进程，由 rank0 以 batch_transfer_copy 提交异步批量写任务。
    将 rank0 HBM 的 3 个块写入 rank1 HBM：4 KiB、8 KiB、12 KiB，合计 24 KiB。
    两端以 batch_register_memory 注册全部区间；源预置数据、目标填充不同数据并保留 guard。
    提交返回 batch id 后由 batch_transfer_status_query 轮询到完成，再逐块校验目标数据、
    源数据与两端 guard 均正确。
    """

    APIS = ("batch_transfer_copy", "batch_transfer_status_query", "batch_register_memory")
    PROTOCOLS = ("sdma",)
    SOURCE_RANK = 0
    SEED = 211

    def test_async_batch_copy_write(self, trans_pool):
        trans_pool.run(type(self))

    def setup(self, ctx):
        self.buffers = prepare_copy(ctx, LAYOUT, self.SOURCE_RANK, self.SEED, registration="batch")

    def run(self, ctx):
        from memfabric_hybrid import TransferOpcode

        if ctx.rank == 0:
            batch_id = ctx.engine.batch_transfer_copy(
                self.buffers.peer["session"],
                self.buffers.local_ptrs(),
                self.buffers.peer_ptrs(),
                self.buffers.lengths(),
                TransferOpcode.Write,
            )
            if batch_id <= 0:
                raise RuntimeError(f"batch_transfer_copy failed, ret={batch_id}")
            ctx.step(f"API_CALL method=batch_transfer_copy result={batch_id}")
            wait_batch_copy(ctx, batch_id)
        verify_copy(ctx, self.buffers, "async_batch_copy_write")

    def teardown(self, ctx):
        pass
