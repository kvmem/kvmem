// Adapted from kvmem/kvmem-vllm 3e318906f02cbd60477efe2fe9266d442a189154, third_party/qw3/tests/kvmem_repository_gc_test.cpp
// Apache-2.0. Portable subset in namespace kvmem. See third_party/kvmem-vllm/README.md.
#include "kvmem/kvmem_repository_gc.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>

using namespace kvmem;
using Mode = KvMemRepositoryGc::Mode;
constexpr uint32_t backed = KvMemGc::Sealed | KvMemGc::RawBacked |
                            KvMemGc::ValueBacked | KvMemRepositoryGc::Indexed;
static void check(bool value, const char *why) { if (!value) throw std::runtime_error(why); }
static KvMemRepositoryGc::Config config(uint32_t ready, Mode mode = Mode::Delete) {
    KvMemRepositoryGc::Config c;
    c.ready_low = c.ready_high = ready;
    c.mode = mode; c.background = false; c.tick_budget_us = 100000;
    c.policy.scan_blocks = 64; c.policy.batch_blocks = 64;
    c.policy.poll_ms = 1; c.policy.grace_steps = 2; c.policy.candidate_steps = 1;
    return c;
}
static void advance(KvMemRepositoryGc &gc, uint32_t steps) {
    for (uint32_t i = 0; i < steps; ++i) gc.begin_step();
}

static void protected_blocks_and_watermarks() {
    auto repo = std::make_shared<KvMemRepository>(KvMemRepository::Config{8, 32});
    auto c = config(3); c.recent_tokens = 32;
    std::vector<KvMemBlockHandle> freed, handles;
    KvMemRepositoryGc gc(c, repo, [&](const auto &r) { freed.push_back(r.handle); return true; });
    gc.begin_step();
    KvMemRepository::Lease checkpoint;
    for (uint32_t i = 0; i < 8; ++i) {
        auto l = repo->try_reserve(i * 32, 32).commit();
        handles.push_back(l.handle());
        uint32_t flags = backed;
        if (i == 0) flags |= KvMemGc::Mandatory;
        if (i == 1) flags |= KvMemGc::Io;
        if (i == 2) flags &= ~KvMemRepositoryGc::Indexed;
        if (i == 3) checkpoint = l.clone();
        gc.publish(l, flags);
    }
    gc.set_history_end(256);
    advance(gc, 10); gc.poll();
    check(freed.empty(), "candidate delay was skipped");
    gc.begin_step(); gc.poll();
    check(repo->ready_slots() == 3, "worker did not replenish the ready watermark");
    check(freed.size() == 3 && gc.stats().reclaimed == 3, "wrong number of reclaimed bundles");
    for (const auto h : freed) check(h.slot >= 4 && h.slot <= 6, "worker deleted protected history");
    advance(gc, 10); gc.poll();
    check(freed.size() == 3, "worker reclaimed beyond its high watermark");
    check(bool(repo->try_pin(handles[3])), "checkpoint block was hidden while pinned");
}

static void candidates_mature_before_pressure() {
    auto repo = std::make_shared<KvMemRepository>(KvMemRepository::Config{8, 32});
    auto c = config(2); c.policy.candidate_steps = 3;
    KvMemRepositoryGc gc(c, repo, [](const auto &) { return true; });
    gc.begin_step();
    for (uint32_t i = 0; i < 4; ++i) {
        auto lease = repo->try_reserve(i * 32, 32).commit();
        gc.publish(lease, backed);
    }
    advance(gc, 5); gc.poll();
    advance(gc, 3); gc.poll();
    check(repo->ready_slots() == 4 && gc.stats().retired == 0,
          "candidate observation deleted above the watermark");
    for (uint32_t i = 4; i < 7; ++i) {
        auto lease = repo->try_reserve(i * 32, 32).commit();
        gc.publish(lease, backed | KvMemGc::Mandatory);
    }
    gc.poll(); // no additional request steps after pressure first appeared
    check(repo->ready_slots() == 2 && gc.stats().reclaimed == 1,
          "pressure incorrectly restarted the already-observed candidate delay");
}

static void hot_history_still_has_a_finite_capacity() {
    auto repo = std::make_shared<KvMemRepository>(KvMemRepository::Config{8, 32});
    auto c = config(2);
    std::vector<KvMemBlockHandle> handles;
    KvMemRepositoryGc gc(c, repo, [](const auto &) { return true; });
    gc.begin_step();
    for (uint32_t i = 0; i < 8; ++i) {
        auto lease = repo->try_reserve(i * 32, 32).commit();
        handles.push_back(lease.handle());
        gc.publish(lease, backed | KvMemGc::Mandatory);
    }
    for (uint32_t i = 0; i < 10; ++i) {
        gc.begin_step();
        for (auto h : handles) gc.publish(repo->try_pin(h), backed | KvMemGc::Mandatory, true);
        gc.poll();
    }
    for (uint32_t i = 2; i < 8; ++i) gc.publish(repo->try_pin(handles[i]), backed);
    gc.poll(); advance(gc, 1); gc.poll();
    check(repo->ready_slots() == 2 && gc.stats().policy_fallback_retired == 2,
          "soft frequency preference deadlocked the finite repository");
    check(bool(repo->try_pin(handles[0])) && bool(repo->try_pin(handles[1])),
          "capacity fallback removed a mandatory block");
}

static void one_request_ingest_grace_and_protection() {
    auto repo = std::make_shared<KvMemRepository>(KvMemRepository::Config{8, 32});
    auto c = config(2); c.candidate_ingest_tokens = 64;
    c.recent_tokens = 32; c.policy.candidate_steps = 100;
    KvMemRepositoryGc gc(c, repo, [](const auto &) { return true; });
    // Also exercise step zero: candidate observation cannot use step=0 as an
    // unset sentinel, since no subsequent request is needed for long ingest.
    std::vector<KvMemBlockHandle> handles;
    KvMemRepository::Lease checkpoint;
    for (uint32_t i = 0; i < 5; ++i) {
        auto l = repo->try_reserve(i * 32, 32).commit(); handles.push_back(l.handle());
        if (i == 1) checkpoint = l.clone();
        gc.publish(l, backed | (i == 0 ? KvMemGc::Mandatory : 0u));
    }
    gc.set_history_end(160); gc.poll();
    for (uint32_t i = 5; i < 8; ++i) {
        auto l = repo->try_reserve(i * 32, 32).commit(); handles.push_back(l.handle());
        gc.publish(l, backed | KvMemGc::Io);
        gc.set_history_end((i + 1) * 32);
        if (i == 5) {
            gc.poll();
            check(gc.stats().retired == 0, "single-request candidates matured too early");
            // A use resets candidate grace despite later history progress.
            gc.publish(repo->try_pin(handles[3]), backed, true);
        }
    }
    gc.poll();
    check(gc.step() == 0 && repo->ready_slots() == 2,
          "single-request history did not replenish the reserve");
    check(bool(repo->try_pin(handles[0])) && bool(repo->try_pin(handles[1])),
          "ingest grace bypassed mandatory/checkpoint protection");
    for (uint32_t i = 5; i < 8; ++i)
        check(bool(repo->try_pin(handles[i])), "ingest grace bypassed IO protection");
    check(gc.stats().policy_fallback_retired == 2,
          "same-request age must remain a soft preference, not fabricated old heat");
}

static void released_reader_notifies_the_worker() {
    auto repo = std::make_shared<KvMemRepository>(KvMemRepository::Config{2, 32});
    auto c = config(1); c.background = true; c.policy.poll_ms = 60000;
    c.policy.candidate_steps = 0;
    KvMemRepositoryGc gc(c, repo, [](const auto &) { return true; });
    gc.begin_step();
    auto pinned = repo->try_reserve(0, 32).commit();
    auto other = repo->try_reserve(32, 32).commit();
    gc.publish(pinned, backed); gc.publish(other, backed | KvMemGc::Mandatory);
    other.reset(); advance(gc, 10);
    const auto wait = [&](auto ready) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!ready() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        check(ready(), "CPU worker ignored released-reader notification");
    };
    const auto ticks = gc.stats().ticks;
    gc.notify_progress(); wait([&] { return gc.stats().ticks > ticks; });
    check(repo->ready_slots() == 0, "notified GC retired a pinned reader");
    pinned.reset(); gc.notify_progress();
    wait([&] { return repo->ready_slots() == 1; });
}

static void semantic_low_scores_and_generation_reset() {
    auto repo = std::make_shared<KvMemRepository>(KvMemRepository::Config{6, 32});
    auto c = config(1); c.policy.candidate_steps = 0;
    std::vector<KvMemBlockHandle> handles, freed;
    KvMemRepositoryGc gc(c, repo, [&](const auto &r) { freed.push_back(r.handle); return true; });
    gc.begin_step();
    for (uint32_t i = 0; i < 6; ++i) {
        auto l = repo->try_reserve(i * 32, 32).commit();
        handles.push_back(l.handle()); gc.publish(l, backed | KvMemGc::Mandatory);
    }
    gc.set_history_end(192); advance(gc, 4);
    for (uint64_t seq = 1; seq <= 3; ++seq) {
        gc.begin_step();
        auto scores = std::make_shared<KvMemRepositoryGc::Scores>();
        scores->step = gc.step(); scores->sequence = seq;
        for (uint32_t i = 0; i < 6; ++i) scores->entries.push_back({handles[i], double(i), i == 5});
        gc.submit_scores(scores); gc.poll();
    }
    for (const auto h : handles) gc.publish(repo->try_pin(h), backed);
    gc.poll();
    check(freed.size() == 1 && freed.front() == handles.front(), "sustained low-score block was not preferred");
    auto replacement = repo->try_reserve(192, 32).commit();
    check(replacement.handle().slot == handles.front().slot, "victim slot was not reused");
    const auto fresh = replacement.handle();
    gc.publish(replacement, backed | KvMemGc::Anchor);
    replacement.reset();
    auto stale = std::make_shared<KvMemRepositoryGc::Scores>();
    stale->sequence = 5; stale->step = gc.step(); stale->entries.push_back({handles[0], -100, false});
    gc.submit_scores(stale); gc.poll();
    check(gc.stats().score_gaps == 1 && gc.stats().stale_scores == 1, "lost/stale score evidence was accepted");
    check(bool(repo->try_pin(fresh)), "old score/candidate deleted replacement anchor");
}

static void cancelled_io_and_partial_cleanup() {
    auto repo = std::make_shared<KvMemRepository>(KvMemRepository::Config{2, 32});
    uint32_t calls = 0;
    KvMemRepositoryGc gc(config(1, Mode::Off), repo, [&](const auto &) {
        ++calls;
        if (calls == 1) return false;
        if (calls == 2) throw std::runtime_error("injected allocator busy/failure");
        return true;
    });
    auto reservation = repo->try_reserve(0, 32);
    auto io = reservation.lease();
    reservation.cancel();
    gc.poll();
    check(!calls && repo->ready_slots() == 1, "cancelled in-flight IO was reclaimed");
    io.reset(); gc.poll();
    check(calls == 1 && repo->stats().releasing == 1, "partial cleanup was published as free");
    gc.poll();
    check(calls == 2 && gc.stats().failures == 1, "cleanup exception lost retry state");
    gc.poll();
    check(calls == 3 && repo->ready_slots() == 2, "cancelled bundle was not reclaimed with GC policy off");
}

static void shadow_and_off_do_not_delete() {
    for (auto mode : {Mode::Shadow, Mode::Off}) {
        auto repo = std::make_shared<KvMemRepository>(KvMemRepository::Config{4, 32});
        auto c = config(1, mode); c.policy.candidate_steps = 0;
        uint32_t callbacks = 0;
        KvMemRepositoryGc gc(c, repo, [&](const auto &) { ++callbacks; return true; });
        std::vector<KvMemBlockHandle> handles;
        gc.begin_step();
        for (uint32_t i = 0; i < 4; ++i) {
            auto l = repo->try_reserve(i * 32, 32).commit();
            handles.push_back(l.handle()); gc.publish(l, backed);
        }
        advance(gc, 5); gc.poll();
        check(callbacks == 0 && repo->stats().live == 4, "nondelete mode deleted live blocks");
        if (mode == Mode::Shadow) {
            check(gc.stats().shadow_candidates > 0, "shadow mode did not record candidates");
            gc.begin_step(); gc.publish(repo->try_pin(handles[0]), backed, true); gc.poll();
            check(gc.stats().shadow_reuses == 1, "shadow counter missed a later reuse");
        }
    }
}

int main() {
    try {
        protected_blocks_and_watermarks();
        candidates_mature_before_pressure();
        hot_history_still_has_a_finite_capacity();
        one_request_ingest_grace_and_protection();
        released_reader_notifies_the_worker();
        semantic_low_scores_and_generation_reset();
        cancelled_io_and_partial_cleanup();
        shadow_and_off_do_not_delete();
        std::cout << "OK\n";
        return 0;
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
