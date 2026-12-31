#include "kvmem/host_kv_storage.hpp"
#include "kvmem/memory_contract.hpp"
#include "kvmem/spill_io.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <list>
#include <mutex>
#include <new>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace kvmem {
namespace detail {
struct HostKvAccount {
    static constexpr uint64_t write_batch_bytes = 256 * 1024;
    HostKvAccount(uint64_t capacity, std::shared_ptr<SpillFile> spill)
        : capacity(capacity), spill(std::move(spill)) {}
    std::mutex mutex;
    const uint64_t capacity;
    uint64_t charged = 0;
    const std::shared_ptr<SpillFile> spill;
    // Catalog selection never waits on a busy record. Physical writes hold only
    // their record lock, so unrelated resident lanes and reservations can run.
    // RAM-only operations never acquire policy/record locks or populate this list.
    std::mutex policy;
    std::condition_variable relocation_finished;
    size_t relocating = 0;
    std::list<std::weak_ptr<HostKvAllocation>> residents;
    unsigned registrations = 0;
    void register_resident(const std::shared_ptr<HostKvAllocation> & record) {
        if (++registrations == 64) {
            residents.remove_if([](const auto & item) { return item.expired(); });
            registrations = 0;
        }
        residents.push_back(record);
    }
    void release(uint64_t bytes) noexcept {
        std::lock_guard<std::mutex> lock(mutex);
        charged -= bytes;
    }
    bool try_charge(uint64_t bytes, uint64_t headroom = 0) {
        std::lock_guard<std::mutex> lock(mutex);
        if (bytes > capacity - charged || headroom > capacity - charged - bytes) return false;
        charged += bytes;
        return true;
    }
    uint64_t usage() {
        std::lock_guard<std::mutex> lock(mutex); return charged;
    }
    bool evict_batch(std::unique_lock<std::mutex> & policy_lock, const HostKvAllocation * exclude,
                     const HostKvAllocation * only = nullptr);
    void reserve_locked(std::unique_lock<std::mutex> & policy_lock, uint64_t bytes,
                        const HostKvAllocation * exclude = nullptr) {
        if (bytes > capacity)
            throw MemoryError(MemoryErrorCode::BudgetExceeded, "native KV allocation exceeds RAM capacity");
        // Prefer room for one bounded packing buffer. This is not a hard
        // reduction of H: mutable/pinned records and large reservations may
        // use the full budget and fall back to single-record writes.
        const auto headroom = capacity >= 2 * write_batch_bytes && bytes <= capacity - write_batch_bytes
            ? write_batch_bytes : 0;
        while (!try_charge(bytes, headroom)) {
            bool evicted;
            try { evicted = evict_batch(policy_lock, exclude); }
            catch (const MemoryError & error) {
                if (error.code() == MemoryErrorCode::BudgetExceeded && try_charge(bytes)) return;
                throw;
            }
            if (!evicted) {
                if (try_charge(bytes)) return;
                // Another CPU worker is releasing H. Wait without owning the
                // catalog lock; its completed I/O will wake this reservation.
                if (relocating) { relocation_finished.wait(policy_lock); continue; }
                throw MemoryError(MemoryErrorCode::BudgetExceeded, "native KV RAM is held by mutable records/leases");
            }
        }
    }
};

#if defined(__linux__)
inline std::atomic<size_t> & global_mlocked_slab_bytes() noexcept {
    static std::atomic<size_t> counter{0};
    return counter;
}
#endif

class HostSlabBuf {
public:
    HostSlabBuf() = default;
    HostSlabBuf(uint8_t * ptr, size_t cap, bool is_mmap, bool is_mlocked) noexcept
        : ptr_(ptr), cap_(cap), is_mmap_(is_mmap), is_mlocked_(is_mlocked) {}
    HostSlabBuf(const HostSlabBuf &) = delete;
    HostSlabBuf & operator=(const HostSlabBuf &) = delete;
    HostSlabBuf(HostSlabBuf && other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          cap_(std::exchange(other.cap_, 0)),
          is_mmap_(std::exchange(other.is_mmap_, false)),
          is_mlocked_(std::exchange(other.is_mlocked_, false)) {}
    HostSlabBuf & operator=(HostSlabBuf && other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
            cap_ = std::exchange(other.cap_, 0);
            is_mmap_ = std::exchange(other.is_mmap_, false);
            is_mlocked_ = std::exchange(other.is_mlocked_, false);
        }
        return *this;
    }
    ~HostSlabBuf() { reset(); }

    uint8_t * get() const noexcept { return ptr_; }
    size_t capacity() const noexcept { return cap_; }
    bool is_mlocked() const noexcept { return is_mlocked_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

    void reset() noexcept {
        if (!ptr_) return;
#if defined(__linux__)
        if (is_mmap_) {
            if (is_mlocked_) {
                (void)::munlock(ptr_, cap_);
                global_mlocked_slab_bytes().fetch_sub(cap_, std::memory_order_relaxed);
            }
            (void)::munmap(ptr_, cap_);
        } else {
            delete[] ptr_;
        }
#else
        delete[] ptr_;
#endif
        ptr_ = nullptr;
        cap_ = 0;
        is_mmap_ = false;
        is_mlocked_ = false;
    }

private:
    uint8_t * ptr_ = nullptr;
    size_t cap_ = 0;
    bool is_mmap_ = false;
    bool is_mlocked_ = false;
};

class LargeHostSlabPool {
public:
    static constexpr size_t kMinBytes = size_t(1) << 20;    // 1 MiB minimum for reuse, not for locking
    static constexpr size_t kMaxSlabs = 16;
    static constexpr size_t kBucketBytes = size_t(4) << 20; // 4 MiB granularity for best-fit reuse

    static LargeHostSlabPool & instance() {
        static LargeHostSlabPool pool;
        return pool;
    }

    HostSlabBuf acquire(size_t bytes, bool zero_init) {
        if (bytes >= kMinBytes) {
            HostSlabBuf reused;
            {
                std::lock_guard<std::mutex> lock(mu_);
                // Best-fit reuse: exact match by default; when opt-in mlock is enabled,
                // accept the smallest pooled slab within +25% (min +8 MiB) so growing
                // multi-turn KV slabs stay on hot locked pages without mmap/TLB churn.
                const size_t max_accept = mlock_enabled_
                    ? (bytes + std::max<size_t>(bytes >> 2, size_t(8) << 20))
                    : bytes;
                auto best = free_.end();
                for (auto it = free_.begin(); it != free_.end(); ++it) {
                    if (it->first >= bytes && it->first <= max_accept) {
                        if (best == free_.end() || it->first < best->first) best = it;
                    }
                }
                if (best != free_.end()) {
                    reused = std::move(best->second);
                    free_.erase(best);
                }
            }
            if (reused) {
#if defined(__linux__)
                if (mlock_enabled_) maybe_lock_process_anon_vmas();
#endif
                if (zero_init) std::memset(reused.get(), 0, bytes);
                return reused;
            }
        }
#if defined(__linux__)
        if (mlock_enabled_ && bytes) {
            auto mapped = map_slab(bytes);
            if (mapped) return mapped;
        }
#endif
        return HostSlabBuf(zero_init ? new uint8_t[bytes]() : new uint8_t[bytes], bytes, false, false);
    }

    void release(HostSlabBuf buf, size_t bytes) noexcept {
        if (!buf || bytes < kMinBytes) return;
        const size_t cap = std::max(buf.capacity(), bytes);
        try {
            std::lock_guard<std::mutex> lock(mu_);
            if (free_.size() < kMaxSlabs) {
                free_.emplace_back(cap, std::move(buf));
            }
        } catch (...) {
        }
    }

private:
    LargeHostSlabPool() {
#if defined(__linux__)
        const long ps = ::sysconf(_SC_PAGESIZE);
        page_size_ = (ps > 0) ? size_t(ps) : 4096;
        const char * env = std::getenv("KVMEM_MLOCK_HOST_SLAB");
        if (env && std::strcmp(env, "1") == 0) {
            mlock_enabled_ = true;
            constexpr size_t kCudaPinHeadroom = size_t(256) << 20;
            struct rlimit rl{};
            size_t cap = 0;
            double rlimit_mib = -1.0;
            if (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
                if (rl.rlim_cur == RLIM_INFINITY) {
                    cap = ~size_t(0);
                    rlimit_mib = -1.0;
                } else {
                    rlimit_mib = double(rl.rlim_cur) / double(size_t(1) << 20);
                    cap = (rl.rlim_cur > kCudaPinHeadroom) ? (size_t(rl.rlim_cur) - kCudaPinHeadroom) : 0;
                }
            }
            if (const char * cap_env = std::getenv("KVMEM_MLOCK_HOST_SLAB_MIB"); cap_env && *cap_env) {
                const long long req_mib = std::atoll(cap_env);
                if (req_mib > 0) {
                    const size_t req_bytes = size_t(req_mib) << 20;
                    cap = std::min(cap, req_bytes);
                }
            }
            mlock_cap_ = cap;
            std::fprintf(stderr,
                         "kvmem: host KV slab mlock2(MLOCK_ONFAULT) enabled (cap=%.1f MiB, rlimit=%.1f MiB)\n",
                         (mlock_cap_ == ~size_t(0)) ? -1.0 : double(mlock_cap_) / double(size_t(1) << 20),
                         rlimit_mib);
        }
#endif
    }

#if defined(__linux__)
    HostSlabBuf map_slab(size_t bytes) {
        // Small records own their pages until the last lease drops. Never round
        // a single KV block up to the 4 MiB pool bucket or lock a shared heap page.
        const bool pooled = bytes >= kMinBytes;
        const size_t align = pooled ? std::max(page_size_, kBucketBytes) : page_size_;
        if (bytes > SIZE_MAX - (align - 1)) throw std::bad_alloc();
        const size_t map_size = ((bytes + align - 1) / align) * align;
        bool reserved = try_reserve_mlock(map_size);
        if (!reserved && map_size <= mlock_cap_) {
            evict_idle_for_mlock(map_size);
            reserved = try_reserve_mlock(map_size);
        }
        // Over-budget small records stay on the ordinary allocation path.
        if (!reserved && !pooled) return {};
        void * p = ::mmap(nullptr, map_size, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            if (reserved) global_mlocked_slab_bytes().fetch_sub(map_size, std::memory_order_relaxed);
            return {};
        }
        bool locked = false;
        if (reserved) {
#ifdef MLOCK_ONFAULT
            const int rc = ::mlock2(p, map_size, MLOCK_ONFAULT);
#else
            const int rc = ::mlock(p, map_size);
#endif
            locked = rc == 0;
            if (!locked) {
                const int err = errno;
                global_mlocked_slab_bytes().fetch_sub(map_size, std::memory_order_relaxed);
                if (!mlock_warned_.exchange(true, std::memory_order_relaxed)) {
                    std::fprintf(stderr, "kvmem: locking %.1f MiB failed (errno=%d: %s), continuing unlocked\n",
                                 double(map_size) / double(size_t(1) << 20), err, std::strerror(err));
                }
            }
        }
        // Do not trigger a process-wide anonymous sweep on the small-block path.
        if (pooled) maybe_lock_process_anon_vmas();
        return HostSlabBuf(static_cast<uint8_t *>(p), map_size, true, locked);
    }

    bool try_reserve_mlock(size_t bytes) noexcept {
        if (mlock_cap_ == 0 || bytes > mlock_cap_) return false;
        auto & cur = global_mlocked_slab_bytes();
        size_t expected = cur.load(std::memory_order_relaxed);
        while (expected <= mlock_cap_ - bytes) {
            if (cur.compare_exchange_weak(expected, expected + bytes, std::memory_order_relaxed)) {
                return true;
            }
        }
        return false;
    }

    void evict_idle_for_mlock(size_t needed) noexcept {
        if (mlock_cap_ == 0 || needed > mlock_cap_) return;
        std::vector<HostSlabBuf> to_drop;
        {
            std::lock_guard<std::mutex> lock(mu_);
            size_t avail = mlock_cap_ - std::min(mlock_cap_, global_mlocked_slab_bytes().load(std::memory_order_relaxed));
            for (auto it = free_.begin(); it != free_.end() && avail < needed; ) {
                if (it->second.is_mlocked()) {
                    avail += it->second.capacity();
                    to_drop.push_back(std::move(it->second));
                    it = free_.erase(it);
                } else {
                    ++it;
                }
            }
        }
        // Destroy outside lock (triggers munlock + munmap).
    }

    static size_t read_current_vmlck_bytes() noexcept {
        std::ifstream f("/proc/self/status");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("VmLck:", 0) == 0) {
                const char * p = line.c_str() + 6;
                char * end = nullptr;
                unsigned long long kb = std::strtoull(p, &end, 10);
                return size_t(kb) << 10;
            }
        }
        return 0;
    }

    // Lock resident private anonymous VMAs ([heap] + KV metadata / Conversations) using MLOCK_ONFAULT
    // so kswapd cannot selectively evict random-access heap/index pages when LargeHostSlabPool is locked.
    void maybe_lock_process_anon_vmas() noexcept {
        if (!mlock_enabled_ || mlock_cap_ == 0) return;
        const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        int64_t prev = last_anon_sweep_ms_.load(std::memory_order_relaxed);
        if (now_ms - prev < 5000) return;
        if (!last_anon_sweep_ms_.compare_exchange_strong(prev, now_ms, std::memory_order_relaxed)) return;

        size_t cur_lck = read_current_vmlck_bytes();
        if (cur_lck >= mlock_cap_) return;

        std::ifstream f("/proc/self/smaps");
        if (!f) return;
        std::string line;
        uintptr_t start = 0, end = 0;
        bool cand = false;
        size_t vma_rss = 0, vma_lck = 0;

        auto flush_vma = [&]() {
            if (!cand || vma_rss == 0 || vma_lck >= vma_rss) return;
            const size_t len = size_t(end - start);
            constexpr size_t kMaxAnonVma = size_t(1024) << 20; // skip huge 0-RSS CUDA virtual arenas
            if (len == 0 || len > kMaxAnonVma) return;
            if (cur_lck + len > mlock_cap_) return;
#ifdef MLOCK_ONFAULT
            if (::mlock2(reinterpret_cast<void *>(start), len, MLOCK_ONFAULT) == 0) {
                cur_lck += len;
            }
#else
            if (::mlock(reinterpret_cast<void *>(start), len) == 0) {
                cur_lck += len;
            }
#endif
        };

        while (std::getline(f, line)) {
            const size_t dash = line.find('-');
            if (dash != std::string::npos && dash <= 16 && line.find(' ') != std::string::npos) {
                flush_vma();
                cand = false;
                vma_rss = vma_lck = 0;
                // Parse "start-end perms offset dev inode [pathname]"
                char * p1 = nullptr;
                char * p2 = nullptr;
                start = uintptr_t(std::strtoull(line.c_str(), &p1, 16));
                if (!p1 || *p1 != '-') continue;
                end = uintptr_t(std::strtoull(p1 + 1, &p2, 16));
                if (!p2 || *p2 != ' ') continue;
                const char * perms = p2 + 1;
                if (std::strncmp(perms, "rw-p", 4) != 0) continue;
                // Check pathname (6th column): empty (unnamed anon) or "[heap]"
                const char * rest = perms + 4;
                int fields = 0;
                while (*rest) {
                    while (*rest == ' ') ++rest;
                    if (!*rest) break;
                    ++fields;
                    if (fields == 4) break;
                    while (*rest && *rest != ' ') ++rest;
                }
                if (fields < 4 || !*rest || std::strcmp(rest, "[heap]") == 0) {
                    cand = true;
                }
            } else if (cand) {
                if (line.rfind("Rss:", 0) == 0) vma_rss = size_t(std::strtoull(line.c_str() + 4, nullptr, 10)) << 10;
                else if (line.rfind("Locked:", 0) == 0) vma_lck = size_t(std::strtoull(line.c_str() + 7, nullptr, 10)) << 10;
            }
        }
        flush_vma();
    }

    size_t page_size_ = 4096;
    size_t mlock_cap_ = 0;
    std::atomic<bool> mlock_warned_{false};
    std::atomic<int64_t> last_anon_sweep_ms_{-5000};
#endif
    bool mlock_enabled_ = false;
    std::mutex mu_;
    std::vector<std::pair<size_t, HostSlabBuf>> free_;
};

struct HostKvAllocation {
    std::shared_ptr<HostKvAccount> account;
    HostSlabBuf bytes;
    size_t size = 0;
    std::mutex mutex;
    std::atomic<uint32_t> pins{0};
    std::atomic<uint32_t> readers{0};
    std::atomic<bool> sealed{false};
    std::atomic<bool> forked{false};
    std::atomic<size_t> resident_size{0};
    bool relocating = false; // protected by account policy
    SpillExtent disk;
    ~HostKvAllocation() {
        const bool resident = bool(bytes);
        if (resident) LargeHostSlabPool::instance().release(std::move(bytes), size);
        if (account && resident) account->release(size);
    }
};
bool HostKvAccount::evict_batch(std::unique_lock<std::mutex> & policy_lock, const HostKvAllocation * exclude,
                               const HostKvAllocation * only) {
    if (!spill) return false;
    struct Candidate {
        std::shared_ptr<HostKvAllocation> record;
        std::unique_lock<std::mutex> lock;
        std::list<std::weak_ptr<HostKvAllocation>>::iterator position;
    };
    const uint64_t scratch_limit = std::min(write_batch_bytes, capacity - usage());
    std::vector<Candidate> batch;
    std::vector<SpillExtent> destinations;
    size_t total = 0;
    const size_t attempts = residents.size();
    std::exception_ptr capacity_error;
    for (size_t i = 0; i < attempts; ++i) {
        auto position = residents.begin();
        auto record = position->lock();
        if (!record) { residents.erase(position); continue; }
        if (record.get() == exclude || (only && record.get() != only) || record->relocating) {
            residents.splice(residents.end(), residents, position); continue;
        }
        std::unique_lock<std::mutex> lock(record->mutex, std::try_to_lock);
        if (!lock) { residents.splice(residents.end(), residents, position); continue; }
        if (!record->bytes) { residents.erase(position); continue; }
        if (!record->sealed || record->pins.load(std::memory_order_acquire)) {
            residents.splice(residents.end(), residents, position); continue;
        }
        if (!batch.empty() && record->size > scratch_limit - total) break;
        // Destination is private/unpublished until the whole write succeeds.
        // Any quota/allocation/I/O exception leaves the sole valid RAM copy intact.
        SpillExtent destination;
        try { destination = spill->reserve(record->size); }
        catch (const MemoryError & error) {
            if (error.code() != MemoryErrorCode::BudgetExceeded) throw;
            capacity_error = std::current_exception();
            residents.splice(residents.end(), residents, position);
            continue; // A smaller record may still fit the remaining extent.
        }
        total += record->size;
        destinations.push_back(std::move(destination));
        batch.push_back({std::move(record), std::move(lock), position});
        residents.splice(residents.end(), residents, position);
        // A large record or exhausted scratch space keeps the existing direct
        // write path. Also bound the number of simultaneously held record locks.
        if (only || total >= scratch_limit || batch.size() == 64) break;
    }
    if (batch.empty()) {
        if (capacity_error && !relocating) std::rethrow_exception(capacity_error);
        return false;
    }
    const bool packed = batch.size() > 1;
    if (packed && !try_charge(total))
        throw MemoryError(MemoryErrorCode::BudgetExceeded, "KV batch staging exceeds RAM capacity");
    for (auto & item : batch) item.record->relocating = true;
    relocating += batch.size();
    policy_lock.unlock();
    try {
        if (packed) {
            // The source remains authoritative and charged until every write
            // completes. Packing memory is charged to the same H account.
            auto scratch = std::unique_ptr<uint8_t[]>(new uint8_t[total]);
            size_t offset = 0;
            for (const auto & item : batch) {
                std::memcpy(scratch.get() + offset, item.record->bytes.get(), item.record->size);
                offset += item.record->size;
            }
            spill->write_batch(destinations, scratch.get(), total);
        } else {
            destinations.front().write(0, batch.front().record->bytes.get(), total);
        }
    } catch (...) {
        if (packed) release(total);
        policy_lock.lock();
        for (auto & item : batch) item.record->relocating = false;
        relocating -= batch.size();
        relocation_finished.notify_all();
        throw;
    }
    if (packed) release(total);
    policy_lock.lock();
    for (size_t i = 0; i < batch.size(); ++i) {
        auto & item = batch[i];
        item.record->relocating = false;
        item.record->disk = std::move(destinations[i]);
        if (item.record->bytes) {
            LargeHostSlabPool::instance().release(std::move(item.record->bytes), item.record->size);
        }
        item.record->resident_size.store(0, std::memory_order_release);
        release(item.record->size);
        residents.erase(item.position);
    }
    relocating -= batch.size();
    relocation_finished.notify_all();
    return true;
}
} // namespace detail
namespace {
void check_range(size_t size, size_t offset, const void * pointer, size_t bytes) {
    if (offset > size || bytes > size - offset || (bytes && !pointer))
        throw MemoryError(MemoryErrorCode::InvalidPlan, "native KV byte range is invalid");
}
void unpin(std::shared_ptr<detail::HostKvAllocation> & allocation) noexcept {
    if (allocation) allocation->pins.fetch_sub(1, std::memory_order_release);
    allocation.reset();
}
void release_source(std::shared_ptr<detail::HostKvAllocation> & allocation) noexcept {
    if (allocation) allocation->readers.fetch_sub(1, std::memory_order_release);
    allocation.reset();
}
} // namespace

HostKvLease::HostKvLease(std::shared_ptr<detail::HostKvAllocation> allocation)
    : allocation_(std::move(allocation)) {
    if (allocation_) allocation_->pins.fetch_add(1, std::memory_order_relaxed);
}
HostKvLease::HostKvLease(const HostKvLease & other) : HostKvLease(other.allocation_) {}
HostKvLease & HostKvLease::operator=(const HostKvLease & other) {
    if (this != &other) { HostKvLease copy(other); *this = std::move(copy); }
    return *this;
}
HostKvLease::HostKvLease(HostKvLease && other) noexcept : allocation_(std::move(other.allocation_)) {}
HostKvLease & HostKvLease::operator=(HostKvLease && other) noexcept {
    if (this != &other) { unpin(allocation_); allocation_ = std::move(other.allocation_); }
    return *this;
}
HostKvLease::~HostKvLease() { unpin(allocation_); }
HostKvSource::HostKvSource(std::shared_ptr<detail::HostKvAllocation> allocation)
    : allocation_(std::move(allocation)) {
    if (allocation_) allocation_->readers.fetch_add(1, std::memory_order_relaxed);
}
HostKvSource::HostKvSource(const HostKvSource & other) : HostKvSource(other.allocation_) {}
HostKvSource & HostKvSource::operator=(const HostKvSource & other) {
    if (this != &other) { HostKvSource copy(other); *this = std::move(copy); }
    return *this;
}
HostKvSource::HostKvSource(HostKvSource && other) noexcept : allocation_(std::move(other.allocation_)) {}
HostKvSource & HostKvSource::operator=(HostKvSource && other) noexcept {
    if (this != &other) { release_source(allocation_); allocation_ = std::move(other.allocation_); }
    return *this;
}
HostKvSource::~HostKvSource() { release_source(allocation_); }
size_t HostKvSource::size() const noexcept { return allocation_ ? allocation_->size : 0; }
HostKvLease HostKvSource::lease() const {
    if (allocation_ && allocation_->account->spill) {
        std::lock_guard<std::mutex> lock(allocation_->mutex);
        return HostKvLease(allocation_);
    }
    return HostKvLease(allocation_);
}
void HostKvSource::read(size_t offset, void * destination, size_t bytes) const {
    lease().read(offset, destination, bytes);
}
const uint8_t * HostKvLease::data() const noexcept {
    return allocation_ ? allocation_->bytes.get() : nullptr;
}
size_t HostKvLease::size() const noexcept { return allocation_ ? allocation_->size : 0; }
void HostKvLease::read(size_t offset, void * destination, size_t bytes) const {
    check_range(size(), offset, destination, bytes);
    if (!bytes) return;
    if (data()) std::memcpy(destination, data() + offset, bytes);
    else allocation_->disk.read(offset, destination, bytes);
}
HostKvRecord::HostKvRecord(std::shared_ptr<detail::HostKvAllocation> allocation)
    : allocation_(std::move(allocation)) {}
size_t HostKvRecord::size() const noexcept { return allocation_ ? allocation_->size : 0; }
HostKvLease HostKvRecord::lease() const {
    if (allocation_ && allocation_->account->spill) {
        std::lock_guard<std::mutex> lock(allocation_->mutex);
        return HostKvLease(allocation_);
    }
    return HostKvLease(allocation_);
}
HostKvSource HostKvRecord::source() const {
    if (allocation_ && allocation_->account->spill) {
        // The record owner serializes source creation with writes. Relocation
        // only changes the tier, so retaining immutable content need not wait
        // for the tier mutex held during a disk write.
        if (!allocation_->sealed.load(std::memory_order_acquire))
            throw MemoryError(MemoryErrorCode::Pending, "deferred KV source must be sealed");
        return HostKvSource(allocation_);
    }
    return HostKvSource(allocation_);
}
const uint8_t * HostKvRecord::data() const {
    if (allocation_ && allocation_->account->spill)
        throw MemoryError(MemoryErrorCode::InvalidPlan, "tiered KV reads require a lease or read()");
    return allocation_ ? allocation_->bytes.get() : nullptr;
}
bool HostKvRecord::mutable_resident() const noexcept {
    return allocation_ && (!allocation_->forked.load(std::memory_order_acquire) || allocation_.use_count()==1) && (!allocation_->account->spill ||
        !allocation_->sealed.load(std::memory_order_acquire));
}
HostKvRecord HostKvRecord::fork() const {
    if (!allocation_) return {};
    if (!allocation_->sealed.load(std::memory_order_acquire))
        throw MemoryError(MemoryErrorCode::Pending, "fork requires a sealed native KV record");
    allocation_->forked.store(true, std::memory_order_release);
    return HostKvRecord(allocation_);
}
uint8_t * HostKvRecord::writable_data() {
    if (!allocation_) return nullptr;
    // Owner operations are serialized. A sole strong reference excludes both
    // another branch and outstanding read leases/sources. An expired branch
    // must not force the survivor to reserve a second page forever.
    if (allocation_.use_count()==1)
        allocation_->forked.store(false, std::memory_order_release);
    if (allocation_->forked.load(std::memory_order_acquire)) {
        // A deferred source lets allocation spill the original if RAM is tight.
        // Publish this owner's detached record only after the copy succeeds.
        auto original = source();
        HostKvStorage storage(allocation_->account);
        auto detached = storage.allocate(size());
        original.read(0, detached.writable_data(), detached.size());
        allocation_ = std::move(detached.allocation_);
    }
    auto & record = *allocation_;
    auto & account = *record.account;
    if (!account.spill) {
        if (allocation_.use_count() != 1)
            throw MemoryError(MemoryErrorCode::Pending, "native KV record has outstanding read leases");
        record.sealed.store(false, std::memory_order_release);
        return record.bytes.get();
    }
    {
        std::lock_guard<std::mutex> lock(record.mutex);
        if (record.pins.load(std::memory_order_acquire) || record.readers.load(std::memory_order_acquire))
            throw MemoryError(MemoryErrorCode::Pending, "native KV record has outstanding readers");
        // The engine owns a mutable resident buffer already. It cannot be
        // evicted, so a different lane's disk write must not make this borrow
        // wait on the global eviction policy lock.
        if (record.bytes && !record.sealed) return record.bytes.get();
    }
    std::unique_lock<std::mutex> policy(account.policy, std::defer_lock);
    std::unique_lock<std::mutex> lock(record.mutex, std::defer_lock);
    std::lock(policy, lock);
    if (record.pins.load(std::memory_order_acquire) || record.readers.load(std::memory_order_acquire))
        throw MemoryError(MemoryErrorCode::Pending, "native KV record has outstanding read leases");
    if (!record.bytes) {
        account.reserve_locked(policy, record.size, &record);
        try {
            // H is already reserved and this record is exclusively locked.
            // A cold rewrite must not hold the catalog across a physical read;
            // independent lanes may still allocate or relocate other records.
            policy.unlock();
            auto bytes = detail::LargeHostSlabPool::instance().acquire(record.size, false);
            record.disk.read(0, bytes.get(), record.size);
            policy.lock();
            account.register_resident(allocation_);
            record.bytes = std::move(bytes);
            record.resident_size.store(record.size, std::memory_order_release);
        } catch (...) { account.release(record.size); throw; }
    }
    // A writable borrow cannot be evicted until the adapter seals its completed
    // write/DMA. Never invalidate disk before RAM materialization succeeds.
    record.disk.reset();
    record.sealed = false;
    return record.bytes.get();
}
void HostKvRecord::read(size_t offset, void * destination, size_t bytes) const {
    check_range(size(), offset, destination, bytes);
    if (!bytes) return;
    if (allocation_->account->spill) lease().read(offset, destination, bytes);
    else std::memcpy(destination, allocation_->bytes.get() + offset, bytes);
}
void HostKvRecord::write(size_t offset, const void * source, size_t bytes) {
    check_range(size(), offset, source, bytes);
    if (!bytes) return;
    if (bytes == size() && allocation_->forked.load(std::memory_order_acquire)
        && allocation_.use_count() > 1) {
        // A full replacement needs none of the old payload. Keep the original
        // owner until the new bytes have been admitted and initialized.
        HostKvStorage storage(allocation_->account);
        auto replacement = storage.allocate(bytes, source);
        allocation_ = std::move(replacement.allocation_);
        return;
    }
    std::memcpy(writable_data() + offset, source, bytes);
}
void HostKvRecord::seal() {
    if (!allocation_) return;
    // Publication follows the owner's completed write/DMA. Relocation observes
    // this release before reading the bytes; repeated sealing needs no I/O lock.
    allocation_->sealed.store(true, std::memory_order_release);
}
uint64_t HostKvRecord::resident_bytes() const {
    if (!allocation_) return 0;
    if (!allocation_->account->spill) return allocation_->size;
    return allocation_->resident_size.load(std::memory_order_acquire);
}
HostKvReservation::HostKvReservation(std::shared_ptr<detail::HostKvAccount> account, uint64_t bytes)
    : account_(std::move(account)), remaining_(bytes) {}
HostKvReservation::HostKvReservation(HostKvReservation && other) noexcept
    : account_(std::move(other.account_)), remaining_(std::exchange(other.remaining_, 0)) {}
HostKvReservation & HostKvReservation::operator=(HostKvReservation && other) noexcept {
    if (this != &other) {
        release(); account_ = std::move(other.account_);
        remaining_ = std::exchange(other.remaining_, 0);
    }
    return *this;
}
HostKvReservation::~HostKvReservation() { release(); }
void HostKvReservation::release() noexcept {
    if (account_) account_->release(std::exchange(remaining_, 0));
}
HostKvRecord HostKvReservation::allocate(size_t bytes, const void * source) {
    return allocate_impl(bytes, source, nullptr);
}
HostKvRecord HostKvStorage::allocate_filled(size_t bytes, const std::function<void(uint8_t *, size_t)> & writer) {
    if (!writer) throw MemoryError(MemoryErrorCode::InvalidPlan, "missing native KV writer");
    return reserve(bytes).allocate_impl(bytes, nullptr, &writer);
}
HostKvRecord HostKvReservation::allocate_impl(size_t bytes, const void * source, const Writer * writer) {
    if (!account_ || bytes > remaining_)
        throw MemoryError(MemoryErrorCode::BudgetExceeded, "native KV reservation is too small");
    if (!bytes) return {};
    auto allocation = std::make_shared<detail::HostKvAllocation>();
    allocation->bytes = detail::LargeHostSlabPool::instance().acquire(bytes, !(source || writer));
    if (writer) (*writer)(allocation->bytes.get(), bytes);
    if (source) std::memcpy(allocation->bytes.get(), source, bytes);
    if (account_->spill) {
        std::lock_guard<std::mutex> policy(account_->policy);
        account_->register_resident(allocation);
    }
    allocation->size = bytes;
    allocation->resident_size.store(bytes, std::memory_order_relaxed);
    allocation->account = account_;
    remaining_ -= bytes;
    return HostKvRecord(std::move(allocation));
}
HostKvStorage::HostKvStorage(uint64_t capacity_bytes) : HostKvStorage(capacity_bytes, {}) {}
HostKvStorage::HostKvStorage(std::shared_ptr<detail::HostKvAccount> account) : account_(std::move(account)) {}
HostKvStorage::HostKvStorage(uint64_t capacity_bytes, std::shared_ptr<SpillFile> spill)
    : account_(std::make_shared<detail::HostKvAccount>(capacity_bytes, std::move(spill))) {}
HostKvReservation HostKvStorage::reserve(uint64_t bytes) {
    if (account_->spill) {
        std::unique_lock<std::mutex> policy(account_->policy);
        account_->reserve_locked(policy, bytes);
    } else if (!account_->try_charge(bytes)) {
        throw MemoryError(MemoryErrorCode::BudgetExceeded, "native KV RAM capacity exhausted");
    }
    return HostKvReservation(account_, bytes);
}
HostKvRecord HostKvStorage::allocate(size_t bytes, const void * source) {
    return reserve(bytes).allocate(bytes, source);
}
uint64_t HostKvStorage::charged_bytes() const { return account_->usage(); }
bool HostKvStorage::owns(const HostKvRecord & record) const noexcept {
    return record.allocation_ && record.allocation_->account == account_;
}
uint64_t HostKvStorage::capacity_bytes() const noexcept { return account_->capacity; }
uint64_t HostKvStorage::disk_bytes() const { return account_->spill ? account_->spill->charged_bytes() : 0; }
uint64_t HostKvStorage::disk_capacity_bytes() const noexcept {
    return account_->spill ? account_->spill->capacity_bytes() : 0;
}
SpillIoStats HostKvStorage::io_stats() const noexcept {
    return account_->spill ? account_->spill->stats() : SpillIoStats{};
}
std::shared_ptr<SpillFile> HostKvStorage::spill_file() const noexcept { return account_->spill; }
bool HostKvStorage::demote(const HostKvRecord & record) {
    if (!owns(record))
        throw MemoryError(MemoryErrorCode::InvalidPlan, "cannot demote a foreign or empty KV record");
    if (!account_->spill) return false;
    std::unique_lock<std::mutex> policy(account_->policy);
    if (!record.resident_bytes()) return true;
    return account_->evict_batch(policy, nullptr, record.allocation_.get());
}
void HostKvStorage::trim(uint64_t resident_target) {
    if (!account_->spill) return;
    std::unique_lock<std::mutex> policy(account_->policy);
    while (account_->usage() > resident_target && account_->evict_batch(policy, nullptr)) {}
}
} // namespace kvmem
