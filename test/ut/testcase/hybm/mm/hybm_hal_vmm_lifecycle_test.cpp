#include <gtest/gtest.h>
#include <mockcpp/mockcpp.hpp>
#include <limits>
#include <vector>
#include "hybm_gva.h"
#include "hybm.h"
#include "hybm_common_include.h"
#include "hybm_ptracer.h"
#include "hybm_stream_manager.h"
#include "dl_api.h"
#include "vendor/vendor_api.h"

#define private   public
#define protected public
#include "hybm_vmm_handle_registry.h"
#undef private
#undef protected

#define MOCK_API(api)       MOCKCPP_NS::mockAPI(#api, reinterpret_cast<decltype(&api)>(&api))
#define MOCKER_CPP(api, TT) MOCKCPP_NS::mockAPI(#api, reinterpret_cast<TT>(api))

namespace ock {
namespace mf {
int32_t HybmModernInitMetaGva(uint32_t, void **, size_t, void **);
} // namespace mf
} // namespace ock

using namespace ock::mf;

namespace {
constexpr uintptr_t ADDRESS = 0x280000000000;
constexpr uint64_t SHARED = 0x123456789ABCDEULL;
drv_mem_handle_t *const HANDLE = reinterpret_cast<drv_mem_handle_t *>(0x1234);

AscendSocType testSoc = ASCEND_310P;
AscendSocType TestSoc(AscendApiImpl *)
{
    return testSoc;
}

struct HalState {
    int translate{0}, reserve{0}, create{0}, fallback{0}, map{0}, access{0};
    int exportHandle{0}, attribute{0}, unmap{0}, release{0}, free{0};
    int creates{0}, reserves{0};
    int32_t driver{7};
    bool nullHandle{false}, wrongAddress{false};
    std::vector<std::string> order;
    std::vector<uint32_t> memoryTypes;
    std::vector<int32_t> contexts;
} hal;

ock::mf::Result Translate(AscendApiImpl *, int32_t user, int32_t *driver)
{
    EXPECT_EQ(user, 0);
    *driver = hal.driver;
    return hal.translate;
}

ock::mf::Result Context(AscendApiImpl *, int32_t user, bool)
{
    hal.contexts.push_back(user);
    return BM_OK;
}

int Reserve(void **address, size_t size, size_t, void *expected, uint64_t)
{
    hal.order.push_back("reserve");
    EXPECT_EQ(size % HYBM_LARGE_PAGE_SIZE, 0U);
    *address = expected && !hal.wrongAddress ? expected
                                             : reinterpret_cast<void *>(ADDRESS + hal.reserves * HYBM_LARGE_PAGE_SIZE);
    ++hal.reserves;
    return hal.reserve;
}

int Create(drv_mem_handle_t **handle, size_t, drv_mem_prop *prop, uint64_t)
{
    hal.order.push_back("create");
    EXPECT_EQ(prop->devid, static_cast<uint32_t>(hal.driver));
    EXPECT_EQ(prop->side, MEM_DEV_SIDE);
    hal.memoryTypes.push_back(prop->mem_type);
    int ret = ++hal.creates == 1 ? hal.create : hal.fallback;
    *handle = ret == 0 && !hal.nullHandle ? HANDLE : nullptr;
    return ret;
}

int Map(void *, size_t, size_t, drv_mem_handle_t *handle, uint64_t)
{
    hal.order.push_back("map");
    EXPECT_EQ(handle, HANDLE);
    return hal.map;
}

int Access(void *, size_t, drv_mem_access_desc *desc, size_t count)
{
    hal.order.push_back("access");
    EXPECT_EQ(count, 1U);
    EXPECT_EQ(desc->location.id, static_cast<uint32_t>(hal.driver));
    EXPECT_EQ(desc->location.side, MEM_DEV_SIDE);
    return hal.access;
}

int Export(drv_mem_handle_t *handle, uint64_t *shared)
{
    hal.order.push_back("export");
    EXPECT_EQ(handle, HANDLE);
    *shared = SHARED;
    return hal.exportHandle;
}

int Attribute(uint64_t shared, ShareHandleAttrType type, ShareHandleAttr attr)
{
    hal.order.push_back("attribute");
    EXPECT_EQ(shared, SHARED);
    EXPECT_EQ(type, SHR_HANDLE_ATTR_NO_WLIST_IN_SERVER);
    EXPECT_EQ(attr.enableFlag, SHR_HANDLE_NO_WLIST_ENABLE);
    return hal.attribute;
}

int Unmap(void *)
{
    hal.order.push_back("unmap");
    return hal.unmap;
}

int Release(drv_mem_handle_t *)
{
    hal.order.push_back("release");
    return hal.release;
}

int FreeAddress(void *)
{
    hal.order.push_back("free");
    return hal.free;
}

int32_t FakeMetaInit(uint16_t, uint64_t, uint64_t &base, AscendSocType, void **handle)
{
    base = HYBM_DEVICE_META_ADDR;
    *handle = HANDLE;
    return BM_OK;
}

} // namespace

class HybmHalVmmLifecycleTest : public testing::Test {
protected:
    void SetUp() override
    {
        GlobalMockObject::reset();
        hal = {};
        testSoc = ASCEND_310P;
        MOCKER_CPP(&AscendApiImpl::GetSocName, AscendSocType(*)(AscendApiImpl *)).stubs().will(invoke(TestSoc));
        VmmHandleRegistry::map_.clear();
        MOCKER_CPP(&AscendApiImpl::GetLogicDevIdByUserDevId, ock::mf::Result(*)(AscendApiImpl *, int32_t, int32_t *))
            .stubs()
            .will(invoke(Translate));
        MOCKER_CPP(&AscendApiImpl::SetDevice, ock::mf::Result(*)(AscendApiImpl *, int32_t, bool))
            .stubs()
            .will(invoke(Context));
        MOCK_API(DlHalApi::HalMemAddressReserve).stubs().will(invoke(Reserve));
        MOCK_API(DlHalApi::HalMemCreate).stubs().will(invoke(Create));
        MOCK_API(DlHalApi::HalMemMap).stubs().will(invoke(Map));
        MOCK_API(DlHalApi::HalMemSetAccess).stubs().will(invoke(Access));
        MOCK_API(DlHalApi::HalMemExportToShareableHandle).stubs().will(invoke(Export));
        MOCK_API(DlHalApi::HalMemShareHandleSetAttribute).stubs().will(invoke(Attribute));
        MOCK_API(DlHalApi::HalMemUnmap).stubs().will(invoke(Unmap));
        MOCK_API(DlHalApi::HalMemRelease).stubs().will(invoke(Release));
        MOCK_API(DlHalApi::HalMemAddressFree).stubs().will(invoke(FreeAddress));
        MOCKER_CPP(&AscendApiImpl::MallocPhysical,
                   ock::mf::Result(*)(AscendApiImpl *, void **, size_t, const void *, uint64_t))
            .expects(never());
        MOCKER_CPP(&AscendApiImpl::FreePhysical, ock::mf::Result(*)(AscendApiImpl *, void *)).expects(never());
        MOCKER_CPP(&AscendApiImpl::ReserveMemAddress,
                   ock::mf::Result(*)(AscendApiImpl *, void **, size_t, size_t, void *, uint64_t))
            .expects(never());
        MOCKER_CPP(&AscendApiImpl::ReleaseMemAddress, ock::mf::Result(*)(AscendApiImpl *, void *)).expects(never());
        MOCKER_CPP(&AscendApiImpl::MapMem,
                   ock::mf::Result(*)(AscendApiImpl *, void *, size_t, size_t, void *, uint64_t))
            .expects(never());
        MOCKER_CPP(&AscendApiImpl::UnmapMem, ock::mf::Result(*)(AscendApiImpl *, void *)).expects(never());
        MOCKER_CPP(&AscendApiImpl::MemSetAccess, ock::mf::Result(*)(AscendApiImpl *, void *, size_t, void *, size_t))
            .expects(never());
        MOCKER_CPP(&AscendApiImpl::MemImportFromShareableHandle,
                   ock::mf::Result(*)(AscendApiImpl *, uint64_t, int32_t, void **))
            .expects(never());
        MOCKER_CPP(&AscendApiImpl::MemExportToShareableHandle,
                   ock::mf::Result(*)(AscendApiImpl *, void *, uint32_t, uint64_t, uint64_t *))
            .expects(never());
    }

    void TearDown() override
    {
        VmmHandleRegistry::map_.clear();
        GlobalMockObject::verify();
        GlobalMockObject::reset();
    }

    HalVmmBuffer Registered()
    {
        HalVmmBuffer buffer{reinterpret_cast<void *>(ADDRESS), HANDLE, HYBM_LARGE_PAGE_SIZE, true};
        VmmHandleRegistry::RegisterHal(buffer, 0);
        return buffer;
    }
};

TEST_F(HybmHalVmmLifecycleTest, AllocateAndFreeUseOnlyHalAndDriverDevice)
{
    HalVmmBuffer buffer;
    ASSERT_EQ(AllocateHalVmm(7, 1, nullptr, buffer), BM_OK);
    EXPECT_EQ(buffer.size, HYBM_LARGE_PAGE_SIZE);
    EXPECT_EQ(ReleaseHalVmm(buffer), BM_OK);
    EXPECT_EQ(hal.order, (std::vector<std::string>{"reserve", "create", "map", "access", "unmap", "release", "free"}));
    EXPECT_TRUE(hal.contexts.empty());
    EXPECT_EQ(buffer.address, nullptr);
}

TEST_F(HybmHalVmmLifecycleTest, OnlyOutOfMemoryFallsBackToDdr)
{
    hal.create = HAL_OUT_OF_MEMORY_ERROR;
    HalVmmBuffer buffer;
    ASSERT_EQ(AllocateHalVmm(7, HYBM_LARGE_PAGE_SIZE, nullptr, buffer), BM_OK);
    EXPECT_EQ(hal.memoryTypes, (std::vector<uint32_t>{MEM_P2P_DDR_TYPE, MEM_DDR_TYPE}));
    EXPECT_EQ(ReleaseHalVmm(buffer), BM_OK);
}

TEST_F(HybmHalVmmLifecycleTest, CrossCardBufferRequiresP2pDdr)
{
    hal.create = HAL_OUT_OF_MEMORY_ERROR;
    HalVmmBuffer buffer;
    EXPECT_NE(AllocateHalVmm(7, HYBM_LARGE_PAGE_SIZE, nullptr, buffer, false), BM_OK);
    EXPECT_EQ(hal.memoryTypes, (std::vector<uint32_t>{MEM_P2P_DDR_TYPE}));
}

TEST_F(HybmHalVmmLifecycleTest, OtherCreateErrorsDoNotRetry)
{
    hal.create = 8;
    HalVmmBuffer buffer;
    EXPECT_EQ(AllocateHalVmm(7, HYBM_LARGE_PAGE_SIZE, nullptr, buffer), 8);
    EXPECT_EQ(hal.creates, 1);
    EXPECT_EQ(hal.order.back(), "free");
}

TEST_F(HybmHalVmmLifecycleTest, BothAllocationTypesFailAndFreeReservedAddress)
{
    hal.create = hal.fallback = HAL_OUT_OF_MEMORY_ERROR;
    HalVmmBuffer buffer;
    EXPECT_EQ(AllocateHalVmm(7, HYBM_LARGE_PAGE_SIZE, nullptr, buffer), HAL_OUT_OF_MEMORY_ERROR);
    EXPECT_EQ(hal.creates, 2);
    EXPECT_EQ(hal.order.back(), "free");
    EXPECT_EQ(buffer.address, nullptr);
}

TEST_F(HybmHalVmmLifecycleTest, InvalidSizeStopsBeforeReserve)
{
    HalVmmBuffer buffer;
    EXPECT_EQ(AllocateHalVmm(7, 0, nullptr, buffer), BM_INVALID_PARAM);
    EXPECT_EQ(AllocateHalVmm(7, std::numeric_limits<size_t>::max(), nullptr, buffer), BM_INVALID_PARAM);
    EXPECT_TRUE(hal.order.empty());
}

TEST_F(HybmHalVmmLifecycleTest, ReserveFailureDoesNotReleaseUnownedAddress)
{
    hal.reserve = BM_ERROR;
    HalVmmBuffer buffer;
    EXPECT_NE(AllocateHalVmm(7, 1, nullptr, buffer), BM_OK);
    EXPECT_EQ(hal.order, (std::vector<std::string>{"reserve"}));
}

TEST_F(HybmHalVmmLifecycleTest, ExpectedMetadataAddressMustMatch)
{
    hal.wrongAddress = true;
    HalVmmBuffer buffer;
    EXPECT_NE(AllocateHalVmm(7, 1, reinterpret_cast<void *>(HYBM_DEVICE_META_ADDR), buffer), BM_OK);
    EXPECT_EQ(hal.order, (std::vector<std::string>{"reserve", "free"}));
}

TEST_F(HybmHalVmmLifecycleTest, MapFailureReleasesHandleThenAddress)
{
    hal.map = BM_ERROR;
    HalVmmBuffer buffer;
    EXPECT_NE(AllocateHalVmm(7, 1, nullptr, buffer), BM_OK);
    EXPECT_EQ(hal.order, (std::vector<std::string>{"reserve", "create", "map", "release", "free"}));
}

TEST_F(HybmHalVmmLifecycleTest, AccessFailureUnmapsBeforeReleasingHandle)
{
    hal.access = BM_ERROR;
    HalVmmBuffer buffer;
    EXPECT_NE(AllocateHalVmm(7, 1, nullptr, buffer), BM_OK);
    EXPECT_EQ(hal.order, (std::vector<std::string>{"reserve", "create", "map", "access", "unmap", "release", "free"}));
}

TEST_F(HybmHalVmmLifecycleTest, ReleaseFailureRetriesFromOwnedStage)
{
    auto buffer = Registered();
    hal.release = BM_ERROR;
    EXPECT_EQ(VmmHandleRegistry::Release(buffer.address), BM_ERROR);
    EXPECT_EQ(VmmHandleRegistry::map_.size(), 1U);
    hal.release = BM_OK;
    EXPECT_EQ(VmmHandleRegistry::Release(buffer.address), BM_OK);
    EXPECT_EQ(hal.order, (std::vector<std::string>{"unmap", "release", "release", "free"}));
    EXPECT_TRUE(VmmHandleRegistry::map_.empty());
}

TEST_F(HybmHalVmmLifecycleTest, UnmapFailureKeepsPhysicalHandle)
{
    auto buffer = Registered();
    hal.unmap = BM_ERROR;
    EXPECT_EQ(VmmHandleRegistry::Release(buffer.address), BM_ERROR);
    EXPECT_EQ(hal.order, (std::vector<std::string>{"unmap"}));
    EXPECT_EQ(VmmHandleRegistry::map_.size(), 1U);
    hal.unmap = BM_OK;
    EXPECT_EQ(VmmHandleRegistry::Release(buffer.address), BM_OK);
}

TEST_F(HybmHalVmmLifecycleTest, AddressFreeFailureDoesNotReleaseHandleTwice)
{
    auto buffer = Registered();
    hal.free = BM_ERROR;
    EXPECT_EQ(VmmHandleRegistry::Release(buffer.address), BM_ERROR);
    hal.free = BM_OK;
    EXPECT_EQ(VmmHandleRegistry::Release(buffer.address), BM_OK);
    EXPECT_EQ(hal.order, (std::vector<std::string>{"unmap", "release", "free", "free"}));
}

TEST_F(HybmHalVmmLifecycleTest, ShareHandleUses64BitNoneAndSharingAttribute)
{
    auto buffer = Registered();
    uint64_t shared = 0;
    EXPECT_EQ(VmmHandleRegistry::ExportShareableHandle(buffer.address, &shared, buffer.size), BM_OK);
    EXPECT_EQ(shared, SHARED);
    EXPECT_EQ(hal.order, (std::vector<std::string>{"export", "attribute"}));
}

TEST_F(HybmHalVmmLifecycleTest, ExportFailureIsDifferentFromUnregisteredAddress)
{
    auto buffer = Registered();
    uint64_t shared = 0;
    hal.exportHandle = BM_ERROR;
    EXPECT_EQ(VmmHandleRegistry::ExportShareableHandle(buffer.address, &shared), BM_DL_FUNCTION_FAILED);
    EXPECT_EQ(VmmHandleRegistry::ExportShareableHandle(reinterpret_cast<void *>(ADDRESS + 1), &shared), -1);
}

TEST_F(HybmHalVmmLifecycleTest, SharingAttributeFailureDoesNotPublishHandle)
{
    auto buffer = Registered();
    uint64_t shared = 0;
    hal.attribute = BM_ERROR;
    EXPECT_EQ(VmmHandleRegistry::ExportShareableHandle(buffer.address, &shared), BM_DL_FUNCTION_FAILED);
    EXPECT_EQ(shared, 0U);
}

TEST_F(HybmHalVmmLifecycleTest, OversizedRegistrationStopsBeforeExport)
{
    auto buffer = Registered();
    uint64_t shared = 0;
    EXPECT_EQ(VmmHandleRegistry::ExportShareableHandle(buffer.address, &shared, buffer.size + 1),
              BM_DL_FUNCTION_FAILED);
    EXPECT_TRUE(hal.order.empty());
}

TEST_F(HybmHalVmmLifecycleTest, MetadataUsesFixedAddressAndDriverPermissions)
{
    void *address = nullptr, *handle = nullptr;
    EXPECT_EQ(HybmModernInitMetaGva(7, &address, HYBM_DEVICE_INFO_SIZE, &handle), BM_OK);
    EXPECT_EQ(address, reinterpret_cast<void *>(HYBM_DEVICE_META_ADDR));
    EXPECT_EQ(handle, HANDLE);
    EXPECT_TRUE(hal.contexts.empty());
}

TEST_F(HybmHalVmmLifecycleTest, PublicBufferAllocatorSelectsHalFor310P)
{
    void *address = hybm_alloc_vmm_buffer(0, 4, 4096);
    ASSERT_NE(address, nullptr);
    EXPECT_EQ(hal.contexts, (std::vector<int32_t>{0}));
    EXPECT_EQ(VmmHandleRegistry::map_.size(), 1U);
    hybm_free_vmm_buffer(address, 4096);
    EXPECT_TRUE(VmmHandleRegistry::map_.empty());
}

TEST_F(HybmHalVmmLifecycleTest, PublicBufferAllocatorStopsBeforeReserveWhenTranslationFails)
{
    hal.translate = BM_ERROR;
    EXPECT_EQ(hybm_alloc_vmm_buffer(0, 4, 4096), nullptr);
    EXPECT_TRUE(hal.order.empty());
}

TEST_F(HybmHalVmmLifecycleTest, PublicBufferAllocatorRejectsNegativeDriverDevice)
{
    hal.driver = -1;
    EXPECT_EQ(hybm_alloc_vmm_buffer(0, 4, 4096), nullptr);
    EXPECT_TRUE(hal.order.empty());
}

TEST_F(HybmHalVmmLifecycleTest, NullCreatedHandleDoesNotReturnSuccess)
{
    hal.nullHandle = true;
    HalVmmBuffer buffer;
    EXPECT_NE(AllocateHalVmm(7, 1, nullptr, buffer), BM_OK);
    EXPECT_EQ(hal.order, (std::vector<std::string>{"reserve", "create", "free"}));
}

TEST_F(HybmHalVmmLifecycleTest, LegacyRegisteredBufferStillUsesAclRelease)
{
    GlobalMockObject::reset();
    MOCKER_CPP(&AscendApiImpl::SetDevice, ock::mf::Result(*)(AscendApiImpl *, int32_t, bool))
        .expects(once())
        .will(returnValue(BM_OK));
    MOCKER_CPP(&AscendApiImpl::UnmapMem, ock::mf::Result(*)(AscendApiImpl *, void *))
        .expects(once())
        .will(returnValue(BM_OK));
    MOCKER_CPP(&AscendApiImpl::ReleaseMemAddress, ock::mf::Result(*)(AscendApiImpl *, void *))
        .expects(once())
        .will(returnValue(BM_OK));
    MOCKER_CPP(&AscendApiImpl::FreePhysical, ock::mf::Result(*)(AscendApiImpl *, void *))
        .expects(once())
        .will(returnValue(BM_OK));
    MOCK_API(DlHalApi::HalMemRelease).expects(never());
    VmmHandleRegistry::Register(reinterpret_cast<void *>(ADDRESS), reinterpret_cast<void *>(HANDLE), 0);
    EXPECT_EQ(VmmHandleRegistry::Release(reinterpret_cast<void *>(ADDRESS)), BM_OK);
    EXPECT_TRUE(VmmHandleRegistry::map_.empty());
}

TEST_F(HybmHalVmmLifecycleTest, MetadataReleaseFailureCanRetryWithoutDoubleUnmap)
{
    MOCK_API(HalGvaPrecheck).stubs().will(returnValue(BM_OK));
    MOCK_API(DlApi::LoadLibrary).stubs().will(returnValue(BM_OK));
    MOCK_API(ptracer_init).stubs().will(returnValue(BM_OK));
    MOCK_API(ptracer_uninit).stubs();
    MOCK_API(hybm_init_hbm_gva).stubs().will(invoke(FakeMetaInit));
    MOCK_API(HybmStreamManager::ExplicitDestroyAllThreadHybmStream).stubs();
    MOCK_API(DlApi::CleanupLibrary).expects(once());
    ASSERT_EQ(hybm_init(0, 0), BM_OK);
    hal.release = BM_ERROR;
    hybm_uninit();
    EXPECT_TRUE(HybmHasInited());
    EXPECT_EQ(hybm_init(0, 0), BM_ERROR);
    hal.release = BM_OK;
    hybm_uninit();
    EXPECT_FALSE(HybmHasInited());
    EXPECT_EQ(hal.order, (std::vector<std::string>{"unmap", "release", "release", "free"}));
}

TEST_F(HybmHalVmmLifecycleTest, SharedDeviceAllocationUsesHbmOn910B)
{
    testSoc = ASCEND_910B;
    drv_mem_handle_t *handle = nullptr;
    EXPECT_EQ(CreateHalMemory(7, HYBM_LARGE_PAGE_SIZE, &handle), BM_OK);
    EXPECT_EQ(hal.memoryTypes, (std::vector<uint32_t>{MEM_HBM_TYPE}));
    EXPECT_EQ(handle, HANDLE);
}

TEST_F(HybmHalVmmLifecycleTest, SharedDeviceAllocationDoesNotFallbackOn910B)
{
    testSoc = ASCEND_910B;
    hal.create = HAL_OUT_OF_MEMORY_ERROR;
    drv_mem_handle_t *handle = nullptr;
    EXPECT_EQ(CreateHalMemory(7, HYBM_LARGE_PAGE_SIZE, &handle), HAL_OUT_OF_MEMORY_ERROR);
    EXPECT_EQ(hal.creates, 1);
    EXPECT_EQ(hal.memoryTypes, (std::vector<uint32_t>{MEM_HBM_TYPE}));
}

TEST_F(HybmHalVmmLifecycleTest, Non310PMetadataKeepsOriginalReserveAddressHandling)
{
    testSoc = ASCEND_910B;
    hal.wrongAddress = true;
    void *address = nullptr, *handle = nullptr;
    EXPECT_EQ(HybmModernInitMetaGva(7, &address, HYBM_DEVICE_INFO_SIZE, &handle), BM_OK);
    EXPECT_NE(address, reinterpret_cast<void *>(SVM_END_ADDR - GB));
    EXPECT_EQ(hal.order, (std::vector<std::string>{"reserve", "create", "map"}));
}

TEST_F(HybmHalVmmLifecycleTest, Non310PMetadataCreateFailureKeepsOriginalCleanup)
{
    testSoc = ASCEND_910B;
    hal.create = 8;
    void *address = nullptr, *handle = nullptr;
    EXPECT_EQ(HybmModernInitMetaGva(7, &address, HYBM_DEVICE_INFO_SIZE, &handle), BM_ERROR);
    EXPECT_NE(address, nullptr);
    EXPECT_EQ(hal.order, (std::vector<std::string>{"reserve", "create"}));
}

TEST_F(HybmHalVmmLifecycleTest, Non310PMetadataMapFailureReleasesOnlyPhysicalHandle)
{
    testSoc = ASCEND_910B;
    hal.map = 8;
    void *address = nullptr, *handle = nullptr;
    EXPECT_EQ(HybmModernInitMetaGva(7, &address, HYBM_DEVICE_INFO_SIZE, &handle), BM_ERROR);
    EXPECT_NE(address, nullptr);
    EXPECT_EQ(handle, HANDLE);
    EXPECT_EQ(hal.order, (std::vector<std::string>{"reserve", "create", "map", "release"}));
}
