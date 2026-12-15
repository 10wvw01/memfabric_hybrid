/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * ZBAL is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#ifndef ZBAL_COMM_OP_TILINE_H
#define ZBAL_COMM_OP_TILINE_H

#include <map>
#include <memory>
#include <string>

namespace zbal {
namespace operators {

class OpTilingBase {
public:
    virtual ~OpTilingBase() = default;
};

class OpTilingStore {
public:
    OpTilingStore() = default;
    ~OpTilingStore() = default;

    // Non-copyable, non-movable (states hold device pointers that shouldn't
    // be aliased).
    OpTilingStore(const OpTilingStore &) = delete;
    OpTilingStore &operator=(const OpTilingStore &) = delete;
    OpTilingStore(OpTilingStore &&) = delete;
    OpTilingStore &operator=(OpTilingStore &&) = delete;

    template<typename T, typename... Args>
    T &GetOrCreate(const std::string &key, Args &&...args)
    {
        auto it = tilings_.find(key);
        if (it != tilings_.end()) {
            return *static_cast<T *>(it->second.get());
        }
        auto state = std::make_unique<T>(std::forward<Args>(args)...);
        T *ptr = state.get();
        tilings_.emplace(key, std::move(state));
        return *ptr;
    }

    bool Has(const std::string &key) const
    {
        return tilings_.find(key) != tilings_.end();
    }

    // Explicitly remove state for `key` (invokes destructor immediately).
    void Remove(const std::string &key)
    {
        tilings_.erase(key);
    }

    void Clear()
    {
        tilings_.clear();
    }

private:
    std::map<std::string, std::unique_ptr<OpTilingBase>> tilings_;
};

} // namespace operators
} // namespace zbal

#endif // ZBAL_COMM_OP_TILINE_H
