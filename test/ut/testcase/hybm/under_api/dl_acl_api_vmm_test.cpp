/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 * You may use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>

#define private public
#include "vendor/ascend/ascend_api_impl.h"
#undef private

namespace ock {
namespace mf {
namespace {
constexpr size_t VMM_SIZE = 2UL * 1024UL * 1024UL;
}

TEST(AscendApiVmmTest, Maps310PSocNameSpellings)
{
    AscendApiImpl api;
    api.pAclrtGetSocName_ = []() -> const char * { return "Ascend310P"; };
    EXPECT_EQ(api.GetSocName(), ASCEND_310P);

    api.pAclrtGetSocName_ = []() -> const char * { return "Ascend_310P"; };
    EXPECT_EQ(api.GetSocName(), ASCEND_310P);
}

TEST(AscendApiVmmTest, MissingSocNameReturnsUnknown)
{
    AscendApiImpl api;
    EXPECT_EQ(api.GetSocName(), ASCEND_UNKNOWN);
}

TEST(AscendApiVmmTest, UnloadedVmmWrappersReturnUnload)
{
    AscendApiImpl api;
    aclrtPhysicalMemProp prop{};
    aclrtMemAccessDesc access{};
    void *handle = nullptr;
    void *address = nullptr;
    size_t granularity = 0;
    uint64_t shareableHandle = 0;

    EXPECT_EQ(api.MallocPhysical(&handle, VMM_SIZE, &prop, 0), BM_UNDER_API_UNLOAD);
    EXPECT_EQ(api.FreePhysical(handle), BM_UNDER_API_UNLOAD);
    EXPECT_EQ(api.ReserveMemAddress(&address, VMM_SIZE, 0, nullptr, 0), BM_UNDER_API_UNLOAD);
    EXPECT_EQ(api.ReleaseMemAddress(address), BM_UNDER_API_UNLOAD);
    EXPECT_EQ(api.MapMem(address, VMM_SIZE, 0, handle, 0), BM_UNDER_API_UNLOAD);
    EXPECT_EQ(api.UnmapMem(address), BM_UNDER_API_UNLOAD);
    EXPECT_EQ(api.MemSetAccess(address, VMM_SIZE, &access, 1), BM_UNDER_API_UNLOAD);
    EXPECT_EQ(api.MemGetAllocationGranularity(&prop, 1, &granularity), BM_UNDER_API_UNLOAD);
    EXPECT_EQ(api.MemExportToShareableHandle(handle,
                                             static_cast<uint32_t>(aclrtMemHandleType::ACL_MEM_HANDLE_TYPE_NONE),
                                             ACL_RT_VMM_EXPORT_FLAG_DISABLE_PID_VALIDATION, &shareableHandle),
              BM_UNDER_API_UNLOAD);
    EXPECT_EQ(api.MemImportFromShareableHandle(shareableHandle, 0, &handle), BM_UNDER_API_UNLOAD);
}

TEST(AscendApiVmmTest, UnloadedPeerAndDeviceIdWrappersReturnUnload)
{
    AscendApiImpl api;
    int32_t logicDeviceId = -1;
    EXPECT_EQ(api.DeviceEnablePeerAccess(1, 0), BM_UNDER_API_UNLOAD);
    EXPECT_EQ(api.DeviceDisablePeerAccess(1, 0), BM_UNDER_API_UNLOAD);
    EXPECT_EQ(api.GetLogicDevIdByPhyDevId(1, &logicDeviceId), BM_UNDER_API_UNLOAD);
    EXPECT_EQ(logicDeviceId, -1);
}

} // namespace mf
} // namespace ock
