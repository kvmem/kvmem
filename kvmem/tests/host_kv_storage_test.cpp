#include "memory_test_support.hpp"
#include "kvmem/host_kv_storage.hpp"
#include <array>
#include <cstring>
#include <thread>
#if defined(__linux__)
#include <fstream>
#include <string>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

static size_t locked_kib() {
    std::ifstream status("/proc/self/status");
    std::string key;
    while (status >> key) {
        if (key == "VmLck:") {
            size_t kib = 0;
            CHECK(status >> kib);
            return kib;
        }
        std::getline(status, key);
    }
    CHECK(false);
    return 0;
}

static void test_small_record_locks() {
    // Run before the process-wide pool reads its environment. Leave the parent
    // free to exercise the normal suite with the caller's own settings.
    const pid_t child = fork();
    CHECK(child >= 0);
    if (child == 0) {
        CHECK(setenv("KVMEM_MLOCK_HOST_SLAB", "1", 1) == 0);
        CHECK(setenv("KVMEM_MLOCK_HOST_SLAB_MIB", "1", 1) == 0);
        struct rlimit limit{};
        CHECK(getrlimit(RLIMIT_MEMLOCK, &limit) == 0);
        const bool enabled = limit.rlim_cur >= (size_t(257) << 20);
        if (!enabled) {
            // Exercise the zero-budget path even if the soft limit happens to
            // leave a fraction of a MiB after the CUDA reservation.
            limit.rlim_cur = 0;
            CHECK(setrlimit(RLIMIT_MEMLOCK, &limit) == 0);
        }
        const size_t base = locked_kib();
        const size_t per_record = enabled ? 512 : 0;
        constexpr size_t bytes = (512 << 10) - 1;
        HostKvStorage storage(2 * bytes + 1);
        {
            auto first = storage.allocate(bytes);
            CHECK(first.data()[bytes - 1] == 0 && locked_kib() == base + per_record);
            auto lease = first.lease();
            first.reset();
            CHECK(locked_kib() == base + per_record);
            auto second = storage.allocate(bytes);
            CHECK(locked_kib() == base + 2 * per_record);
            // Even one more byte would require a third mapping beyond the cap.
            auto excess = storage.allocate(1);
            CHECK(excess.data()[0] == 0 && locked_kib() == base + 2 * per_record);
            CHECK(storage.charged_bytes() == 2 * bytes + 1);
        }
        CHECK(storage.charged_bytes() == 0 && locked_kib() == base);
        auto again = storage.allocate(bytes);
        CHECK(locked_kib() == base + per_record);
        std::fprintf(stderr, "small KV records: %s passed\n", enabled ? "page locking" : "unlocked fallback");
        _exit(0);
    }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}
#endif

int main() {
#if defined(__linux__)
    test_small_record_locks();
#endif
    HostKvStorage storage(16);
    std::array<uint8_t, 8> bytes{{1, 2, 3, 4, 5, 6, 7, 8}}, copy{};
    {
        HostKvStorage r(8);
        rejects(MemoryErrorCode::InvalidPlan, [&] { r.allocate_filled(8, {}); });
        rejects(MemoryErrorCode::BudgetExceeded, [&] {
            r.allocate_filled(9, [](uint8_t *, size_t) { CHECK(false); });
        });
        rejects(MemoryErrorCode::Pending, [&] {
            r.allocate_filled(8, [](uint8_t *, size_t) {
                throw MemoryError(MemoryErrorCode::Pending, "incomplete capture");
            });
        });
        CHECK(r.charged_bytes() == 0);
        auto image = r.allocate_filled(8, [&](uint8_t * dst, size_t n) {
            CHECK(n == bytes.size());
            rejects(MemoryErrorCode::BudgetExceeded, [&] { r.allocate(1); });
            std::memcpy(dst, bytes.data(), n);
        });
        image.seal();
        CHECK(r.charged_bytes() == 8);
        image.read(0, copy.data(), copy.size());
        CHECK(copy == bytes);
    }
    CHECK(storage.charged_bytes() == 0);
    {
        auto reserved = storage.reserve(16);
        rejects(MemoryErrorCode::BudgetExceeded, [&] { storage.reserve(1); });
        auto first = reserved.allocate(8, bytes.data());
        CHECK(reserved.remaining() == 8 && storage.charged_bytes() == 16);
        rejects(MemoryErrorCode::BudgetExceeded, [&] { reserved.allocate(9); });
        CHECK(reserved.remaining() == 8);
        auto second = reserved.allocate(8);
        second.read(0, copy.data(), copy.size());
        CHECK((copy == std::array<uint8_t, 8>{}));
        {
            auto lease = first.lease();
            rejects(MemoryErrorCode::Pending, [&] { first.write(0, bytes.data(), 1); });
            auto moved = std::move(first);
            CHECK(first.empty());
            moved.reset();
            CHECK(storage.charged_bytes() == 16);
            CHECK(lease.size() == 8 && std::memcmp(lease.data(), bytes.data(), 8) == 0);
        }
        CHECK(storage.charged_bytes() == 8);
        second.write(2, bytes.data(), 4);
        second.read(0, copy.data(), 8);
        CHECK((copy == std::array<uint8_t, 8>{{0, 0, 1, 2, 3, 4, 0, 0}}));
        rejects(MemoryErrorCode::InvalidPlan, [&] { second.read(SIZE_MAX, copy.data(), 1); });
        rejects(MemoryErrorCode::InvalidPlan, [&] { second.write(7, bytes.data(), 2); });
    }
    CHECK(storage.charged_bytes() == 0);
    {
        HostKvStorage branches(24);
        auto parent=branches.allocate(8,bytes.data());
        rejects(MemoryErrorCode::Pending,[&] { parent.fork(); });
        parent.seal();
        parent.write(0,bytes.data(),1);
        rejects(MemoryErrorCode::Pending,[&] { parent.fork(); });
        parent.seal();
        auto child=parent.fork();
        CHECK(parent.storage_identity()==child.storage_identity());
        CHECK(branches.charged_bytes()==8);
        uint8_t value=99;
        child.write(0,&value,1);
        CHECK(branches.charged_bytes()==16);
        CHECK(parent.data()[0]==1 && child.data()[0]==99);
        value=77; parent.write(1,&value,1);
        CHECK(parent.data()[1]==77 && child.data()[1]==2);
        parent.reset();
        CHECK(child.data()[0]==99 && branches.charged_bytes()==8);
    }
    {
        HostKvStorage tight(8);
        auto parent=tight.allocate(8,bytes.data()); parent.seal();
        auto child=parent.fork();
        rejects(MemoryErrorCode::BudgetExceeded,[&] { child.write(0,bytes.data(),1); });
        CHECK(parent.storage_identity()==child.storage_identity() && tight.charged_bytes()==8);
        CHECK(std::memcmp(parent.data(),bytes.data(),8)==0);
    }
    {
        // Once the other owner is gone, writing the survivor must not need a
        // second page: the entire hard RAM budget is already this one page.
        HostKvStorage tight(8);
        auto parent=tight.allocate(8,bytes.data()); parent.seal();
        auto survivor=parent.fork(); parent.reset();
        CHECK(survivor.mutable_resident());
        uint8_t changed=42;
        try { survivor.write(0,&changed,1); }
        catch(const MemoryError& error) {
            std::fprintf(stderr,"surviving owner cannot reuse its page: %s\n",error.what());
            return 1;
        }
        CHECK(survivor.data()[0]==42 && tight.charged_bytes()==8);
    }
    {
        HostKvStorage tight(8);
        auto parent=tight.allocate(8,bytes.data()); parent.seal();
        auto survivor=parent.fork(); auto reader=parent.source(); parent.reset();
        uint8_t changed=42;
        // Read sources count too: do not mutate data held by an in-flight read
        // just because the other branch's record was deleted.
        rejects(MemoryErrorCode::BudgetExceeded,[&] { survivor.write(0,&changed,1); });
        reader.read(0,copy.data(),copy.size()); CHECK(copy==bytes);
        auto lease=survivor.lease(); reader={};
        rejects(MemoryErrorCode::BudgetExceeded,[&] { survivor.write(0,&changed,1); });
        lease.read(0,copy.data(),copy.size()); CHECK(copy==bytes);
        lease={}; survivor.write(0,&changed,1);
        CHECK(survivor.data()[0]==42 && tight.charged_bytes()==8);
    }
    {
        auto first = storage.reserve(8), second = storage.reserve(8);
        first = std::move(second);
        CHECK(storage.charged_bytes() == 8 && second.remaining() == 0);
        rejects(MemoryErrorCode::BudgetExceeded, [&] { second.allocate(1); });
    }
    CHECK(storage.charged_bytes() == 0);
    // Separate engine owners share one hard bound, while record contents are private.
    HostKvStorage shared(8 * 4);
    std::vector<std::thread> workers;
    for (int i = 0; i < 4; ++i) workers.emplace_back([&] {
        for (int j = 0; j < 1000; ++j) {
            auto record = shared.allocate(8, bytes.data());
            CHECK(record.lease().size() == 8);
        }
    });
    for (auto & worker : workers) worker.join();
    CHECK(shared.charged_bytes() == 0);
    // Leases also outlive the storage facade, as required by cancellation cleanup.
    auto survivor = [] {
        HostKvStorage temporary(8);
        auto record = temporary.allocate(8);
        return record.lease();
    }();
    CHECK(survivor.size() == 8 && survivor.data()[0] == 0);
    // Large (>=1 MiB) slabs route through LargeHostSlabPool: verify byte preservation,
    // zero-initialization on slab reuse, COW fork isolation, and clean budget release.
    {
        constexpr size_t kLargeBytes = (size_t(1) << 20) + 4096;
        HostKvStorage large(kLargeBytes * 3);
        std::vector<uint8_t> pattern(kLargeBytes, 0xA5);
        pattern[0] = 0x11;
        pattern[kLargeBytes - 1] = 0xEE;
        {
            auto first = large.allocate(kLargeBytes, pattern.data());
            first.seal();
            auto forked = first.fork();
            uint8_t mutated = 0x5A;
            forked.write(0, &mutated, 1);
            CHECK(first.data()[0] == 0x11 && forked.data()[0] == 0x5A);
            CHECK(first.data()[kLargeBytes - 1] == 0xEE && forked.data()[kLargeBytes - 1] == 0xEE);
            CHECK(large.charged_bytes() == kLargeBytes * 2);
        }
        CHECK(large.charged_bytes() == 0);
        // Re-acquiring the same size with zero-initialization must clear reused slab bytes.
        auto zeroed = large.allocate(kLargeBytes);
        CHECK(zeroed.data()[0] == 0 && zeroed.data()[4096] == 0 && zeroed.data()[kLargeBytes - 1] == 0);
        // Slightly larger allocation exercises best-fit or fresh slab path cleanly.
        constexpr size_t kLargerBytes = (size_t(2) << 20) + 128;
        auto filled = large.allocate_filled(kLargerBytes, [](uint8_t * dst, size_t n) {
            std::memset(dst, 0x3C, n);
        });
        CHECK(filled.data()[0] == 0x3C && filled.data()[kLargerBytes - 1] == 0x3C);
    }
    std::puts("host KV storage: byte preservation, reservations, leases and shared limits passed");
}
