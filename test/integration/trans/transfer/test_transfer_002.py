# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.

from ..trans_helpers import CopyLayout, checked, prepare_copy, verify_copy


class TestTransfer002:
    """
    单节点双进程，由 rank0 发起 transfer_sync_write 单块同步写。
    将 rank0 本地 1 个 1 MiB HBM 块写入 rank1 对端 1 个 1 MiB HBM 块。
    两端以 register_memory 注册区间；源预置数据、目标填充不同数据并保留 guard。
    写入后校验目标数据、源数据与两端 guard 均正确。
    """

    SOURCE_RANK = 0
    SEED = 102
    BLOCK_BYTES = 1 << 20

    def test_sync_single_write_hbm_1mib(self, trans_pool):
        trans_pool.run(type(self))

    def setup(self, ctx):
        self.buffers = prepare_copy(ctx, (CopyLayout("write_hbm_1mib", self.BLOCK_BYTES),), self.SOURCE_RANK, self.SEED)

    def run(self, ctx):
        if ctx.rank == 0:
            checked(
                "transfer_sync_write",
                ctx.engine.transfer_sync_write(
                    self.buffers.peer["session"],
                    self.buffers.local_ptrs()[0],
                    self.buffers.peer_ptrs()[0],
                    self.BLOCK_BYTES,
                ),
            )
        ctx.sync()
        verify_copy(ctx, self.buffers, "sync_single_write_hbm_1mib")

    def teardown(self, ctx):
        pass
