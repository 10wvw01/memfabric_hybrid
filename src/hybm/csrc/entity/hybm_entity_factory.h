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
#ifndef MEM_FABRIC_HYBRID_HYBM_ENGINE_FACTORY_H
#define MEM_FABRIC_HYBRID_HYBM_ENGINE_FACTORY_H

#include "hybm_entity.h"
#include "hybm_entity_default.h"
#include "hybm_va_manager.h"

namespace ock {
namespace mf {
class MemEntityFactory {
public:
    static MemEntityFactory &Instance()
    {
        static MemEntityFactory INSTANCE;
        return INSTANCE;
    }

public:
    MemEntityFactory()
    {
        // 工厂析构时仍需注销遗留实体的地址，地址管理器必须先于工厂完成构造。
        (void)HybmVaManager::GetInstance();
    }
    ~MemEntityFactory();

    template<typename T = MemEntityDefault>
    EngineImplPtr GetOrCreateEngine(uint16_t id, uint32_t flags)
    {
        static_assert(std::is_base_of_v<MemEntityDefault, T>, "T must derive from MemEntityDefault");
        std::lock_guard<std::mutex> guard(enginesMutex_);
        auto iter = engines_.find(id);
        if (iter != engines_.end()) {
            if (!iter->second->IsReleasePending()) {
                return iter->second;
            }
            // 销毁失败后，调用方只保留 ID。确认旧任务完成后，在本次创建中替换旧实体。
            iter->second->UnInitialize();
            if (iter->second->IsReleasePending()) {
                return nullptr;
            }
            enginesFromAddress_.erase(iter->second.get());
            engines_.erase(iter);
        }

        /* create new engine */
        auto engine = std::make_shared<T>(id);
        engines_.emplace(id, engine);
        enginesFromAddress_.emplace(engine.get(), id);
        return engine;
    }
    EngineImplPtr FindEngineByPtr(hybm_entity_t entity);
    bool RemoveEngine(hybm_entity_t entity);

public:
    std::map<uint16_t, EngineImplPtr> engines_;
    std::map<hybm_entity_t, uint16_t> enginesFromAddress_;
    std::mutex enginesMutex_;
};
} // namespace mf
} // namespace ock

#endif // MEM_FABRIC_HYBRID_HYBM_ENGINE_FACTORY_H
