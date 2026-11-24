# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.


class TestTransfer009:
    """
    单节点双进程，验证使用默认可选参数初始化引擎并取得 RPC 端口，不发起传输。
    SDMA 省略协议参数，Device RDMA 和 Device URMA 显式指定协议。均使用默认的 store_server_role 和 nic。
    校验两个 rank 的会话端口均非 0，并通过双进程同步确认初始化完成。
    用例不分配或注册数据块，因此不涉及数据和 guard 校验。
    """

    def test_initialize_with_default_options(self, trans_pool):
        trans_pool.run(type(self))

    def setup(self, ctx):
        ctx.close_engine()

    def run(self, ctx):
        ctx.start_engine(use_defaults=ctx.config["protocol"] == "sdma")
        ctx.session()
        ctx.sync()

    def teardown(self, ctx):
        pass
