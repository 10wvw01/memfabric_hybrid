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

#ifndef LATENCY_STATS_TLS_AGGREGATOR_H
#define LATENCY_STATS_TLS_AGGREGATOR_H

#include <mutex>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <unordered_map>
#include "percentile.h"

namespace ock {
namespace mf {

struct AvgSample {
    int64_t sum;
    int64_t count;
    AvgSample() : sum(0), count(0) {}
    void Add(int64_t val)
    {
        sum += val;
        ++count;
    }
    int64_t Average() const
    {
        return count > 0 ? sum / count : 0;
    }
    AvgSample Diff(const AvgSample &older) const
    {
        AvgSample r;
        r.sum = sum - older.sum;
        r.count = count - older.count;
        return r;
    }
};

struct MaxSample {
    int64_t maxVal;
    MaxSample() : maxVal(0) {}
    void Update(int64_t val)
    {
        if (val > maxVal) {
            maxVal = val;
        }
    }
};

class TlsAvgAggregator {
public:
    TlsAvgAggregator() : globalSum_(0), globalCount_(0) {}
    ~TlsAvgAggregator()
    {
        std::lock_guard<std::mutex> guard(mutex_);
        for (auto *ptr : tlsPtrs_) {
            delete ptr;
        }
    }

    AvgSample *GetTlsPtr()
    {
        struct Entry {
            AvgSample *data;
            TlsAvgAggregator *owner;
        };
        struct Registry {
            std::unordered_map<TlsAvgAggregator *, Entry> entries;
            ~Registry()
            {
                for (auto &[_, e] : entries) {
                    if (e.owner && e.data) {
                        e.owner->Reclaim(e.data);
                    }
                }
            }
        };
        static thread_local Registry registry;
        auto it = registry.entries.find(this);
        if (it != registry.entries.end()) {
            return it->second.data;
        }
        auto *data = new AvgSample();
        registry.entries[this] = {data, this};
        std::lock_guard<std::mutex> guard(mutex_);
        tlsPtrs_.push_back(data);
        return data;
    }

    AvgSample SnapshotAll()
    {
        std::lock_guard<std::mutex> guard(mutex_);
        AvgSample total;
        total.sum = globalSum_;
        total.count = globalCount_;
        for (auto *ptr : tlsPtrs_) {
            total.sum += ptr->sum;
            total.count += ptr->count;
        }
        return total;
    }

    AvgSample SnapshotAndReset()
    {
        std::lock_guard<std::mutex> guard(mutex_);
        AvgSample total;
        total.sum = globalSum_;
        total.count = globalCount_;
        for (auto *ptr : tlsPtrs_) {
            total.sum += ptr->sum;
            total.count += ptr->count;
            ptr->sum = 0;
            ptr->count = 0;
        }
        globalSum_ = 0;
        globalCount_ = 0;
        return total;
    }

    void Reclaim(AvgSample *ptr)
    {
        std::lock_guard<std::mutex> guard(mutex_);
        globalSum_ += ptr->sum;
        globalCount_ += ptr->count;
        auto it = std::find(tlsPtrs_.begin(), tlsPtrs_.end(), ptr);
        if (it != tlsPtrs_.end()) {
            tlsPtrs_.erase(it);
        }
        delete ptr;
    }

private:
    std::mutex mutex_; /* protects tlsPtrs_ and global residuals */
    std::vector<AvgSample *> tlsPtrs_;
    int64_t globalSum_;   /* residual sum from exited threads */
    int64_t globalCount_; /* residual count from exited threads */
};

class TlsMaxAggregator {
public:
    TlsMaxAggregator() : globalMax_(0) {}
    ~TlsMaxAggregator()
    {
        std::lock_guard<std::mutex> guard(mutex_);
        for (auto *ptr : tlsPtrs_) {
            delete ptr;
        }
    }

    int64_t *GetTlsPtr()
    {
        struct Entry {
            int64_t *data;
            TlsMaxAggregator *owner;
        };
        struct Registry {
            std::unordered_map<TlsMaxAggregator *, Entry> entries;
            ~Registry()
            {
                for (auto &[_, e] : entries) {
                    if (e.owner && e.data) {
                        e.owner->Reclaim(e.data);
                    }
                }
            }
        };
        static thread_local Registry registry;
        auto it = registry.entries.find(this);
        if (it != registry.entries.end()) {
            return it->second.data;
        }
        auto *data = new int64_t(0);
        registry.entries[this] = {data, this};
        std::lock_guard<std::mutex> guard(mutex_);
        tlsPtrs_.push_back(data);
        return data;
    }

    int64_t SnapshotAll()
    {
        std::lock_guard<std::mutex> guard(mutex_);
        int64_t totalMax = globalMax_;
        for (auto *ptr : tlsPtrs_) {
            if (*ptr > totalMax) {
                totalMax = *ptr;
            }
        }
        return totalMax;
    }

    int64_t SnapshotAndReset()
    {
        std::lock_guard<std::mutex> guard(mutex_);
        int64_t totalMax = globalMax_;
        for (auto *ptr : tlsPtrs_) {
            if (*ptr > totalMax) {
                totalMax = *ptr;
            }
            *ptr = 0;
        }
        globalMax_ = 0;
        return totalMax;
    }

    void Reclaim(int64_t *ptr)
    {
        std::lock_guard<std::mutex> guard(mutex_);
        if (*ptr > globalMax_) {
            globalMax_ = *ptr;
        }
        auto it = std::find(tlsPtrs_.begin(), tlsPtrs_.end(), ptr);
        if (it != tlsPtrs_.end()) {
            tlsPtrs_.erase(it);
        }
        delete ptr;
    }

private:
    std::mutex mutex_;
    std::vector<int64_t *> tlsPtrs_;
    int64_t globalMax_; /* residual max from exited threads */
};

class TlsPercentileAggregator {
public:
    TlsPercentileAggregator() {}
    ~TlsPercentileAggregator()
    {
        std::lock_guard<std::mutex> guard(mutex_);
        for (auto *ptr : tlsPtrs_) {
            delete ptr;
        }
    }

    TlsPercentile *GetTlsPtr()
    {
        struct Entry {
            TlsPercentile *data;
            TlsPercentileAggregator *owner;
        };
        struct Registry {
            std::unordered_map<TlsPercentileAggregator *, Entry> entries;
            ~Registry()
            {
                for (auto &[_, e] : entries) {
                    if (e.owner && e.data) {
                        e.owner->Reclaim(e.data);
                    }
                }
            }
        };
        static thread_local Registry registry;
        auto it = registry.entries.find(this);
        if (it != registry.entries.end()) {
            return it->second.data;
        }
        auto *data = new TlsPercentile();
        registry.entries[this] = {data, this};
        std::lock_guard<std::mutex> guard(mutex_);
        tlsPtrs_.push_back(data);
        return data;
    }

    void FlushTlsToGlobal(TlsPercentile *tls)
    {
        std::lock_guard<std::mutex> guard(mutex_);
        global_.MergeFromTls(*tls);
        tls->Clear();
    }

    /* Merge global bucket only (safe when TLS pointers may be dangling). */
    GlobalPercentile MergeGlobalOnly()
    {
        std::lock_guard<std::mutex> guard(mutex_);
        GlobalPercentile result;
        result.MergeFromSame(global_);
        return result;
    }

    GlobalPercentile FlushAllToGlobal()
    {
        std::lock_guard<std::mutex> guard(mutex_);
        for (auto *ptr : tlsPtrs_) {
            global_.MergeFromTls(*ptr);
            ptr->Clear();
        }
        GlobalPercentile result;
        result.MergeFromSame(global_);
        global_.Clear();
        return result;
    }

    void Reclaim(TlsPercentile *ptr)
    {
        std::lock_guard<std::mutex> guard(mutex_);
        global_.MergeFromTls(*ptr);
        auto it = std::find(tlsPtrs_.begin(), tlsPtrs_.end(), ptr);
        if (it != tlsPtrs_.end()) {
            tlsPtrs_.erase(it);
        }
        delete ptr;
    }

private:
    std::mutex mutex_;
    std::vector<TlsPercentile *> tlsPtrs_;
    GlobalPercentile global_;
};

} /* namespace mf */
} /* namespace ock */

#endif /* LATENCY_STATS_TLS_AGGREGATOR_H */
