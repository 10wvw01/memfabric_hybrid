/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
*/
#include <gtest/gtest.h>

#define private   public
#define protected public

#include "hybm_entity_tag_info.h"
#include "hybm_mem_segment.h"

#undef private
#undef protected

namespace ock {
namespace mf {
namespace {
/* 可达性判定依赖 MemSegment 的进程级物理信息；UT 无法初始化 NPU，需显式设置并还原。 */
struct LocalPhysicalInfoGuard {
    uint32_t superPodId{MemSegment::superPodId_};
    uint32_t serverId{MemSegment::serverId_};
    int devicePhyId{MemSegment::devicePhyId_};

    LocalPhysicalInfoGuard(uint32_t superPod, uint32_t server, int devicePhy)
    {
        MemSegment::superPodId_ = superPod;
        MemSegment::serverId_ = server;
        MemSegment::devicePhyId_ = devicePhy;
    }

    ~LocalPhysicalInfoGuard()
    {
        MemSegment::superPodId_ = superPodId;
        MemSegment::serverId_ = serverId;
        MemSegment::devicePhyId_ = devicePhyId;
    }
};

void InitSdmaLayers(HybmEntityTagInfo &info, uint32_t localRank)
{
    hybm_options options{};
    options.rankId = localRank;
    options.bmDataOpType = static_cast<hybm_data_op_type>(HYBM_DOP_TYPE_SDMA);
    ASSERT_EQ(info.TagInfoInit(options), BM_OK);
    ASSERT_EQ(info.AddRankLayers(0, {HYBM_DOP_TYPE_SDMA}), BM_OK);
    ASSERT_EQ(info.AddRankLayers(1, {HYBM_DOP_TYPE_SDMA}), BM_OK);
}
} // namespace

class HybmEntityTagInfoReachabilityTest : public ::testing::Test {};

TEST_F(HybmEntityTagInfoReachabilityTest, SameNodeKeepsSdmaForBothDirections)
{
    HybmEntityTagInfo info;
    InitSdmaLayers(info, 0);
    info.SetRankTopology(0, 7, 2, 0);
    info.SetRankTopology(1, 7, 2, 1);
    LocalPhysicalInfoGuard localInfo(7, 2, 0);

    EXPECT_EQ(info.ResolvePeerProtocols({0, 1}), std::vector<hybm_data_op_type>{HYBM_DOP_TYPE_SDMA});
    EXPECT_EQ(info.ResolvePeerProtocols({1, 0}), std::vector<hybm_data_op_type>{HYBM_DOP_TYPE_SDMA});
}

TEST_F(HybmEntityTagInfoReachabilityTest, SameSuperPodCrossServerKeepsSdma)
{
    HybmEntityTagInfo info;
    InitSdmaLayers(info, 0);
    info.SetRankTopology(0, 7, 2, 0);
    info.SetRankTopology(1, 7, 3, 1);
    LocalPhysicalInfoGuard localInfo(7, 2, 0);

    EXPECT_EQ(info.ResolvePeerProtocols({0, 1}), std::vector<hybm_data_op_type>{HYBM_DOP_TYPE_SDMA});
    EXPECT_EQ(info.ResolvePeerProtocols({1, 0}), std::vector<hybm_data_op_type>{HYBM_DOP_TYPE_SDMA});
}

TEST_F(HybmEntityTagInfoReachabilityTest, CrossSuperPodDropsSdma)
{
    HybmEntityTagInfo info;
    InitSdmaLayers(info, 0);
    info.SetRankTopology(0, 7, 2, 0);
    info.SetRankTopology(1, 9, 3, 1);
    LocalPhysicalInfoGuard localInfo(7, 2, 0);

    EXPECT_TRUE(info.ResolvePeerProtocols({0, 1}).empty());
}

TEST_F(HybmEntityTagInfoReachabilityTest, UnknownPeerTopologyKeepsDeclaredLayers)
{
    HybmEntityTagInfo info;
    InitSdmaLayers(info, 0);
    LocalPhysicalInfoGuard localInfo(7, 2, 0);

    EXPECT_EQ(info.ResolvePeerProtocols({0, 1}), std::vector<hybm_data_op_type>{HYBM_DOP_TYPE_SDMA});
}

TEST_F(HybmEntityTagInfoReachabilityTest, UnknownLocalInfoFallsBackToTopology)
{
    HybmEntityTagInfo info;
    InitSdmaLayers(info, 0);
    info.SetRankTopology(0, 7, 2, 0);
    info.SetRankTopology(1, 7, 3, 1);
    LocalPhysicalInfoGuard localInfo(0, 0, -1);

    EXPECT_EQ(info.ResolvePeerProtocols({0, 1}), std::vector<hybm_data_op_type>{HYBM_DOP_TYPE_SDMA});

    info.SetRankTopology(1, 9, 3, 1);
    EXPECT_TRUE(info.ResolvePeerProtocols({0, 1}).empty());
}

TEST_F(HybmEntityTagInfoReachabilityTest, PeerRankProtocolResolvesPeerFromEitherOrder)
{
    HybmEntityTagInfo info;
    InitSdmaLayers(info, 1);
    info.SetRankTopology(0, 7, 2, 0);
    info.SetRankTopology(1, 7, 2, 1);
    LocalPhysicalInfoGuard localInfo(7, 2, 1);

    EXPECT_TRUE(info.PeerRankProtocolIsOK(0, 1, HYBM_DOP_TYPE_SDMA));
    EXPECT_TRUE(info.PeerRankProtocolIsOK(1, 0, HYBM_DOP_TYPE_SDMA));
    EXPECT_TRUE(info.PeerRankProtocolIsOK(1, 1, HYBM_DOP_TYPE_SDMA));
    EXPECT_TRUE(info.PeerRankProtocolIsOK(0, 1, HYBM_DOP_TYPE_DEVICE_RDMA));
}

} // namespace mf
} // namespace ock
