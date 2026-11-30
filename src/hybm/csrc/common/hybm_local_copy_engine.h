/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */
#ifndef MEMFABRIC_HYBRID_HYBM_LOCAL_COPY_ENGINE_H
#define MEMFABRIC_HYBRID_HYBM_LOCAL_COPY_ENGINE_H

#include <cstdint>

#include "hybm_types.h"

namespace ock {
namespace mf {

class HybmLocalCopyEngine {
public:
    virtual ~HybmLocalCopyEngine() = default;

    virtual Result Init() = 0;
    virtual bool CanUseLocalCopyEngine(uint32_t direction, void **dsts, const void **srcs, const uint64_t *sizes,
                                       uint32_t count) const = 0;
    virtual Result BatchCopy(void **dsts, const void **srcs, const uint64_t *sizes, uint32_t count, void *stream) = 0;
    virtual Result Synchronize(void *stream) = 0;
};

} // namespace mf
} // namespace ock

#endif // MEMFABRIC_HYBRID_HYBM_LOCAL_COPY_ENGINE_H
