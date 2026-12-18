/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 */
#ifndef MF_HYBRID_MF_RWLOCK_H
#define MF_HYBRID_MF_RWLOCK_H

#include <pthread.h>

namespace ock {
namespace mf {
class ReadWriteLock {
public:
    enum class Policy {
        DEFAULT,
        PREFER_WRITER, // Do not acquire a read lock recursively under this policy.
    };

    explicit ReadWriteLock(Policy policy = Policy::DEFAULT)
    {
        if (policy == Policy::DEFAULT) {
            pthread_rwlock_init(&mLock, nullptr);
            return;
        }

        pthread_rwlockattr_t attr;
        pthread_rwlockattr_init(&attr);
        pthread_rwlockattr_setkind_np(&attr, PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP);
        pthread_rwlock_init(&mLock, &attr);
        pthread_rwlockattr_destroy(&attr);
    }

    ~ReadWriteLock()
    {
        pthread_rwlock_destroy(&mLock);
    }

    ReadWriteLock(const ReadWriteLock &) = delete;
    ReadWriteLock &operator=(const ReadWriteLock &) = delete;
    ReadWriteLock(ReadWriteLock &&) = delete;
    ReadWriteLock &operator=(ReadWriteLock &&) = delete;

    void lock()
    {
        pthread_rwlock_wrlock(&mLock);
    }

    void unlock()
    {
        pthread_rwlock_unlock(&mLock);
    }

    void lock_shared()
    {
        pthread_rwlock_rdlock(&mLock);
    }

    void unlock_shared()
    {
        pthread_rwlock_unlock(&mLock);
    }

private:
    pthread_rwlock_t mLock{};
};

class WriteGuard {
public:
    WriteGuard(ReadWriteLock &lock) : lock_(lock)
    {
        lock_.lock();
    }

    ~WriteGuard()
    {
        lock_.unlock();
    }

    WriteGuard(const WriteGuard &) = delete;
    WriteGuard &operator=(const WriteGuard &) = delete;
    WriteGuard(WriteGuard &&) = delete;
    WriteGuard &operator=(WriteGuard &&) = delete;

private:
    ReadWriteLock &lock_;
};

class ReadGuard {
public:
    ReadGuard(ReadWriteLock &lock) : lock_(lock)
    {
        lock_.lock_shared();
    }

    ~ReadGuard()
    {
        lock_.unlock_shared();
    }

    ReadGuard(const ReadGuard &) = delete;
    ReadGuard &operator=(const ReadGuard &) = delete;
    ReadGuard(ReadGuard &&) = delete;
    ReadGuard &operator=(ReadGuard &&) = delete;

private:
    ReadWriteLock &lock_;
};
} // namespace mf
} // namespace ock

#endif // MF_HYBRID_MF_RWLOCK_H
