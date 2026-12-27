#pragma once

#include "httplib.h"
#include "kvmem-lane-pool.h"
#include <atomic>
#include <chrono>
#include <stdexcept>

#if defined(__GLIBC__)
#include <malloc.h>
#if __GLIBC_PREREQ(2, 33)
// The listener's idle callback runs outside request handling. A quiet socket
// alone isn't enough: a streaming client may still own an inference lane.
class kvmem_idle_http_pool final : public httplib::TaskQueue {
    using clock = std::chrono::steady_clock;
    httplib::ThreadPool workers_;
    kvmem_lane_pool & lanes_;
    std::atomic<bool> pending_{false};
    clock::time_point checked_{}, next_{};
public:
    kvmem_idle_http_pool(size_t workers, kvmem_lane_pool & lanes)
        : workers_(workers, workers), lanes_(lanes) {}
    bool enqueue(std::function<void()> fn) override { return workers_.enqueue(std::move(fn)); }
    void shutdown() override { workers_.shutdown(); }
    void on_idle() override {
        // Only the listener schedules work. The outstanding job owns the
        // timestamps until it clears pending_. Never trim on the accept thread.
        if (pending_ || clock::now() < next_) return;
        const auto idle = lanes_.idle_since();
        // Let short gaps between tool calls reuse hot pages. Re-faulting a
        // document-sized allocation immediately after trim can be costly.
        if (idle <= checked_ || clock::now() - idle < std::chrono::seconds(2)) return;
        pending_ = true;
        if (!workers_.enqueue([this, idle] {
            // The job may have waited behind keep-alive connections.
            if (lanes_.idle_since() == idle) {
                checked_ = idle;
                // Free arena bytes remain visible after trimming. Only scan
                // once per completion, even with frequent health checks.
                if (mallinfo2().fordblks >= 64 * 1024 * 1024) {
                    malloc_trim(0);
                    next_ = clock::now() + std::chrono::seconds(5);
                }
            }
            pending_ = false;
        })) pending_ = false;
    }
};
#endif
#endif

// Inference executes on HTTP workers. A hardware-sized or expanding pool can
// spread successive host-KV allocations over many allocator arenas, retaining
// a document-sized high-water mark in each. Keep a fixed pool with at least
// four workers so a single lane can serve monitoring during generation.
inline int kvmem_configure_http_pool(httplib::Server & server, int parallel, int requested = -1,
                                     kvmem_lane_pool * lanes = nullptr) {
    if (parallel < 1 || parallel > 8) throw std::invalid_argument("HTTP pool requires 1..8 inference lanes");
    const int automatic = parallel == 1 ? 4 : 2 * parallel;
    const int workers = requested > 0 ? requested : automatic;
    server.set_idle_interval(0, 100000);
#if defined(__GLIBC__)
#if __GLIBC_PREREQ(2, 33)
    if (lanes) {
        server.new_task_queue = [workers, lanes] {
            return new kvmem_idle_http_pool(static_cast<size_t>(workers), *lanes);
        };
        return workers;
    }
#endif
#endif
    (void) lanes;
    server.new_task_queue = [workers] {
        return new httplib::ThreadPool(static_cast<size_t>(workers), static_cast<size_t>(workers));
    };
    return workers;
}
