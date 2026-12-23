#include <gtest/gtest.h>
#include <mockcpp/mockcpp.hpp>

#include "hybm.h"
#include "smem.h"
#include "smem_store_factory.h"
#include "topology_preflight.h"

#define private public
#include "smem_bm_entry.h"
#undef private

using namespace ock::smem;

class TopologyPreflightTest : public testing::Test {
protected:
    void SetUp() override
    {
        GlobalMockObject::reset();
        smem_tls_config tls{};
        tls.tlsEnable = false;
        StoreFactory::SetTlsInfo(tls);
        store_ = StoreFactory::CreateStoreByUrl(url_, ConfigStoreModel::CSM_BOTH);
        ASSERT_NE(store_, nullptr);
    }

    void TearDown() override
    {
        store_ = nullptr;
        StoreFactory::DestroyStore(url_);
        GlobalMockObject::verify();
        GlobalMockObject::reset();
    }

    const std::string url_{"tcp://127.0.0.1:29819"};
    StorePtr store_;
};

TEST_F(TopologyPreflightTest, PublishSenderWithoutRegisteringMemory)
{
    ASSERT_EQ(PublishTopologyRecord(store_, 0, 0, "TRANS"), SM_OK);
    std::string record;
    ASSERT_EQ(store_->Get("TOPO_0", record, 1000), SM_OK);
    EXPECT_EQ(record, "0:0");
}

TEST_F(TopologyPreflightTest, ReceiverChecksPreviouslyPublishedSender)
{
    ASSERT_EQ(PublishTopologyRecord(store_, 0, 0, "TRANS"), SM_OK);
    EXPECT_EQ(CheckTopologyP2PSlots(store_, 1, 1, 2, 1000, "TRANS"), SM_OK);
}

TEST_F(TopologyPreflightTest, RejectsTopologyExceedingP2PSlotsWithPublicError)
{
    const uint32_t deviceIds[] = {0, 1, 0, 2, 3};
    for (uint32_t rank = 0; rank < 5U; ++rank) {
        ASSERT_EQ(PublishTopologyRecord(store_, rank, deviceIds[rank], "TRANS"), SM_OK);
    }

    EXPECT_EQ(CheckTopologyP2PSlots(store_, 5, 2, 6, 1000, "TRANS"), SMEM_NO_RESOURCES);
}

TEST_F(TopologyPreflightTest, Non310PSkipsTopologyCheck)
{
    SmemBmEntryOptions options{};
    options.rank = 5;
    options.rankSize = 6;
    SmemBmEntry entry(options, store_);
    entry.coreOptions_.devId = 2;
    entry.coreOptions_.bmDataOpType = HYBM_DOP_TYPE_SDMA;
    entry.coreOptions_.maxHBMSize = 1;
    MOCKER(hybm_get_soc_type).stubs().will(returnValue(HYBM_SOC_TYPE_910B));
    MOCKER(CheckTopologyP2PSlots).expects(never());

    EXPECT_EQ(entry.TopologyPreflight(), SM_OK);
}
