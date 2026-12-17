#include "kvmem/graph_recall.hpp"
#include "memory_test_support.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <future>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
using namespace std::chrono_literals;
using Capture = MemorySession::Capture;
using Writer = NativeKvArchive::Writer;
constexpr size_t graph_budget = 1u << 20;

template<class Error, class F> void expect_failure(F f) {
    try { f(); } catch (const Error &) { return; }
    CHECK(false);
}

// Same confirmed prefixes as compare_vllm_capture.py. The history is read from
// the published graph, never from a counter advanced by the producer.
std::string publication_trace() {
    auto queue = Capture::make_queue(5);
    std::atomic<bool> ready{false};
    std::ostringstream trace;
    struct Owner {
        char name;
        RawKvStore store{{2, 2, 0, 4, 0, 0, 0, {}}};
        GraphSnapshot graph;
        std::atomic<uint64_t> published{0};
        Capture request;
        Owner(char name, Capture::Queue queue) : name(name), request(queue) {
            graph.block_tokens = 4;
        }
    } a('A', queue), b('B', queue);

    // vLLM fixture: two BF16 key planes followed by two byte value planes.
    HostKvStorage storage(48);
    uint8_t staging[5 * 48]{};
    Writer archive(queue, storage, {"fixture", 1, 4, 48, 1, {
        {0, PayloadPlaneKind::Key, 0, 16, 1, 4}, {1, PayloadPlaneKind::Key, 16, 16, 1, 4},
        {0, PayloadPlaneKind::Value, 32, 8, 1, 2}, {1, PayloadPlaneKind::Value, 40, 8, 1, 2}}});
    auto submit = [&](Owner & owner, uint32_t begin, uint32_t rows, uint32_t accepted, bool wait) {
        if (&owner == &a) {
            CHECK(archive.capture({4 + begin, 4 + begin + accepted, 1, 1, 0},
                [](uint64_t id) { return BlockDescriptor{{1, 1}, id, 4 * id, 0, 1, 1}; },
                staging, 48, 5, [&](uint32_t slot, uint64_t at, uint32_t n, size_t bytes) {
                    CHECK(at == 4 + begin && n == accepted && bytes == 12 * n);
                    auto * dst = staging + 48 * slot;
                    for (uint32_t i = 0; i < 4 * n; ++i) {
                        // Flatten [layer, token, dim]. These integers fit BF16 exactly.
                        float key = float(4 * (at + (i / 2) % n) + 2 * (i / (2 * n)) + i % 2);
                        uint32_t bits;
                        std::memcpy(&bits, &key, sizeof(bits));
                        dst[2 * i] = uint8_t(bits >> 16);
                        dst[2 * i + 1] = uint8_t(bits >> 24);
                        dst[8 * n + i] = uint8_t(key);
                    }
                    return [&, wait] { return !wait || ready.load(); };
                }));
        }
        owner.request.submit(begin, accepted, [&](uint32_t) {
            return Capture::Work{[&, wait] { return !wait || ready.load(); }, [&, begin, rows, accepted] {
                // Match test_authority.payload after the fixture's four-token
                // prefix. Input includes the rejected rows, in layer-major order.
                std::vector<float> keys(4 * rows);
                for (uint32_t layer = 0; layer < 2; ++layer)
                    for (uint32_t r = 0; r < rows; ++r)
                        for (uint32_t d = 0; d < 2; ++d)
                            keys[(layer * rows + r) * 2 + d] = 4 * (4 + begin + r) + 2 * layer + d;
                owner.graph.accept(owner.store, begin, accepted, 0, {}, keys.data(), 2 * rows, rows, graph_budget);
                owner.published = owner.graph.accepted_through;
                trace << "publish " << owner.name << ' ' << begin << ' '
                      << owner.graph.accepted_through - begin << '\n';
            }};
        });
    };
    auto history = [&] {
        trace << "history " << a.published.load() << ' ' << b.published.load() << '\n';
    };
    submit(a, 0, 4, 2, true);
    submit(a, 2, 3, 1, false);
    submit(b, 0, 3, 2, false);
    b.request.drain();
    CHECK(a.request.pending() && a.published == 0 && b.published == 2);
    history();
    ready = true;
    a.request.drain();
    CHECK(!a.request.pending() && a.published == 3 && b.published == 2);
    history();
    for (const auto * owner : {&a, &b}) {
        trace << "mean " << owner->name << std::setprecision(9);
        for (uint32_t layer = 0; layer < 2; ++layer) {
            float mean[2];
            owner->store.mean_k(0, layer, mean);
            trace << ' ' << mean[0] << ' ' << mean[1];
        }
        trace << '\n';
    }
    submit(a, 3, 3, 1, false);
    a.request.drain();
    auto pages = archive.take({true, {1, 1}, 1, 1, 8, 1}, {1, 1});
    CHECK(pages.size() == 1 && pages[0].id == 1 && pages[0].record.size() == 48);
    trace << "archive A " << std::hex << std::setfill('0');
    for (size_t i = 0; i < 48; ++i) {
        if (i == 32) trace << ' ';
        trace << std::setw(2) << unsigned(pages[0].record.data()[i]);
    }
    ExecutionView next;
    for (uint64_t id : {0, 2, 3}) {
        next.blocks.push_back({{{}, id, 32 * id, id == 3 ? 7u : 32u, 1, 1}, next.visible_tokens});
        next.visible_tokens += next.blocks.back().block.valid_tokens;
    }
    auto plan = next.plan_restore({0, 1, 2, 3}, 32);
    CHECK(plan);
    trace << "\nreuse V" << std::dec;
    for (const auto & block : next.blocks)
        if (std::none_of(plan->reads.begin(), plan->reads.end(), [&](auto r) { return r.id == block.block.id; }))
            trace << ' ' << block.block.id;
    trace << '\n';
    return trace.str();
}

void bounded_slot_lifetime() {
    auto queue = Capture::make_queue(1);
    Capture owner(queue);
    std::promise<void> publishing, release, submitting;
    auto gate = release.get_future();
    std::atomic<int> published{0};
    owner.submit(0, 0, {}); // All drafts rejected, no staging slot needed.
    CHECK(!owner.pending());
    CHECK(owner.inline_scatter(127) && !owner.inline_scatter(128));
    expect_failure<std::overflow_error>([&] { owner.submit(UINT64_MAX, 1, {}); });
    owner.submit(0, 1, [&](uint32_t slot) {
        CHECK(slot == 0);
        return Capture::Work{{}, [&] { publishing.set_value(); gate.wait(); ++published; }};
    });
    publishing.get_future().wait();
    CHECK(owner.pending() && !owner.inline_scatter(1));
    auto next = std::async(std::launch::async, [&] {
        submitting.set_value();
        owner.submit(1, 1, [&](uint32_t slot) {
            CHECK(slot == 0 && published == 1);
            return Capture::Work{{}, [&] { ++published; }};
        });
    });
    submitting.get_future().wait();
    CHECK(next.wait_for(20ms) == std::future_status::timeout);
    release.set_value();
    next.get();
    owner.drain();
    CHECK(published == 2);
}

void reset_fences_cancelled_transfers() {
    auto queue = Capture::make_queue(2);
    Capture owner(queue);
    std::atomic<bool> transferred{false};
    int published = 0;
    owner.submit(0, 2, [&](uint32_t) {
        return Capture::Work{[&] { return transferred.load(); }, [&] { ++published; }};
    });
    owner.submit(2, 1, [&](uint32_t) { return Capture::Work{{}, [&] { ++published; }}; });
    std::promise<void> resetting;
    auto reset = std::async(std::launch::async, [&] { resetting.set_value(); owner.reset(); });
    resetting.get_future().wait();
    CHECK(reset.wait_for(20ms) == std::future_status::timeout);
    transferred = true;
    reset.get();
    CHECK(!owner.pending() && published == 0);
    owner.submit(0, 1, [&](uint32_t) { return Capture::Work{{}, [&] { ++published; }}; });
    owner.drain();
    CHECK(published == 1);
}

void failures_are_request_local() {
    auto queue = Capture::make_queue(2);
    Capture owner(queue), peer(queue);
    std::atomic<bool> ready{false};
    int calls = 0;
    auto count = [&](uint32_t) { return Capture::Work{{}, [&] { ++calls; }}; };
    owner.submit(0, 1, [&](uint32_t) {
        return Capture::Work{[&] { return ready.load(); }, [] { throw std::runtime_error("publish"); }};
    });
    owner.submit(1, 1, count);
    ready = true;
    expect_failure<std::runtime_error>([&] { owner.drain(); });
    CHECK(calls == 0); // No later prefix after a failed publication.
    expect_failure<std::runtime_error>([&] { owner.pending(); });
    expect_failure<std::runtime_error>([&] { owner.submit(2, 1, count); });
    peer.submit(0, 1, count);
    peer.drain();
    CHECK(calls == 1);
    owner.reset();

    expect_failure<std::runtime_error>([&] {
        owner.submit(0, 1, [](uint32_t) -> Capture::Work { throw std::runtime_error("stage"); });
    });
    expect_failure<std::runtime_error>([&] { owner.drain(); });
    owner.reset();
    owner.submit(0, 1, [&](uint32_t) {
        return Capture::Work{[]() -> bool { throw std::runtime_error("fence"); }, [&] { ++calls; }};
    });
    expect_failure<std::runtime_error>([&] { owner.drain(); });
    owner.reset();
    owner.submit(0, 1, count);
    owner.drain();
    CHECK(calls == 2);
}

// As in vLLM test_capture_dma_isolation, a stalled bulk download must
// not consume decode credits. Also test padding, partial pages and fences.
void block_download() {
    constexpr uint32_t slots = 2;
    constexpr size_t slot_bytes = 16;
    auto bulk = Capture::make_queue(slots);
    auto decode = Capture::make_queue(1);
    Capture small(decode);
    PayloadLayout layout{"scaled", 1, 2, 10, 1,
        {{3, PayloadPlaneKind::Key, 0, 4, 1, 2}, {3, PayloadPlaneKind::Value, 5, 2, 1, 1},
         {3, PayloadPlaneKind::KeyScale, 8, 2, 1, 1}}};
    HostKvStorage host(20);
    const BlockDescriptor a{{11, 1}, 4, 8, 2, 5, 5}, b{{11, 1}, 5, 10, 2, 7, 7};
    const BlockDescriptor a_tail{{11, 1}, 4, 8, 1, 4, 4}, b_tail{{11, 1}, 5, 10, 1, 6, 6};
    const MemoryStamp stamp{true, {11, 1}, 8, 3, 12, 7};
    const std::vector<uint64_t> versions{1, 1, 1, 1, 5, 7, 1};
    uint8_t staging[slots * slot_bytes]{};
    std::atomic<bool> ready{false};
    Writer request(bulk, host, layout);

    // Each packet packs just the newly accepted rows, plane by plane.
    // Its slot stays leased until both the DMA fence and CPU scatter finish.
    auto packet = [&](size_t first, size_t rows, bool wait = false) {
        return [&, first, rows, wait](uint32_t slot, size_t bytes) {
            CHECK(slot < slots && bytes == 4 * rows);
            auto* dst = staging + slot * slot_bytes;
            for (size_t i = 0; i < rows; ++i) {
                dst[2*i] = uint8_t(1 + 2*(first+i));
                dst[2*i+1] = uint8_t(2 + 2*(first+i));
                dst[2*rows+i] = uint8_t(9 + first+i);
                dst[3*rows+i] = uint8_t(13 + first+i);
            }
            return [&, wait] { return !wait || ready.load(); };
        };
    };
    auto check_pages = [](const std::vector<Writer::Page>& output, bool partial) {
        CHECK(output.size() == 2 && output[0].id == 4 && output[1].id == 5);
        CHECK(output[0].version == 5 && output[1].version == (partial ? 6u : 7u));
        uint8_t expected[2][10] = {{1,2,3,4,0,9,10,0,13,14}, {5,6,7,8,0,11,12,0,15,16}};
        if (partial) expected[1][2] = expected[1][3] = expected[1][6] = expected[1][9] = 0;
        for (size_t i = 0; i < 2; ++i) {
            const auto& rec = output[i].record;
            CHECK(rec.size() == 10 && rec.fork().storage_identity() == rec.storage_identity());
            for (size_t j = 0; j < 10; ++j) CHECK(rec.data()[j] == expected[i][j]);
        }
    };

    request.append({a_tail}, staging, slot_bytes, slots, packet(0, 1, true));
    CHECK(request.pending() && request.frontier() == 9 && host.charged_bytes() == 10);
    request.append({a, b_tail}, staging, slot_bytes, slots, packet(1, 2));
    CHECK(request.pending() && request.frontier() == 11 && host.charged_bytes() == 20);
    bool done = false;
    small.submit(0, 1, [&](uint32_t) { return Capture::Work{{}, [&] { done = true; }}; });
    small.drain();
    CHECK(done && request.pending());
    ready = true;
    request.append({b}, staging, slot_bytes, slots, packet(3, 1));
    CHECK(request.frontier() == 12);
    auto later = stamp;
    ++later.frontier; // A later append must not invalidate already complete pages.
    check_pages(request.take(later, versions), false);
    CHECK(!request.pending() && request.frontier() == 0 && host.charged_bytes() == 0);

    auto partial = stamp;
    partial.frontier = 11;
    auto partial_versions = versions;
    partial_versions[5] = 6;
    request.append({a, b_tail}, staging, slot_bytes, slots, packet(0, 3));
    check_pages(request.take(partial, partial_versions), true);
    CHECK(request.frontier() == 0 && host.charged_bytes() == 0);

    auto stale = [&](MemoryStamp current, const std::vector<uint64_t>& current_versions) {
        request.append({a, b}, staging, slot_bytes, slots, packet(0, 4));
        rejects(MemoryErrorCode::Stale, [&] { (void)request.take(current, current_versions); });
        request.reset();
        CHECK(!request.pending() && !request.frontier() && !host.charged_bytes());
    };
    auto wrong = stamp;
    wrong.valid = false;
    stale(wrong, versions);
    wrong = stamp;
    ++wrong.session.incarnation;
    stale(wrong, versions);
    stale(partial, versions); // Frontier precedes a completed page.
    stale(stamp, partial_versions);
    request.append({a, b_tail}, staging, slot_bytes, slots, packet(0, 3));
    rejects(MemoryErrorCode::Stale, [&] { (void)request.take(stamp, partial_versions); });
    request.reset();

    // A rejected append must never launch DMA.
    int calls = 0;
    auto unused = [&](uint32_t, size_t) { ++calls; return std::function<bool()>{}; };
    auto invalid = [&](const std::vector<BlockDescriptor>& blocks, size_t bytes = 16) {
        expect_failure<std::invalid_argument>([&] { request.append(blocks, staging, bytes, slots, unused); });
        request.reset();
        CHECK(calls == 0 && !host.charged_bytes());
    };
    auto bad = a;
    ++bad.original_start;
    invalid({bad});
    invalid({a, b}, slot_bytes - 1);
    invalid({a_tail, b});
    bad = b;
    ++bad.session.id;
    invalid({a, bad});
    bad = b;
    ++bad.id;
    bad.original_start += 2;
    invalid({a, bad});
    request.append({a_tail}, staging, slot_bytes, slots, packet(0, 1));
    invalid({b}); // The second row of page 4 cannot be skipped.
    request.append({a_tail}, staging, slot_bytes, slots, packet(0, 1));
    bad = a;
    ++bad.session.incarnation;
    invalid({bad});
    {
        HostKvStorage limited(19);
        Writer tight(bulk, limited, layout);
        rejects(MemoryErrorCode::BudgetExceeded, [&] { tight.append({a, b}, staging, slot_bytes, slots, unused); });
        tight.reset();
        CHECK(calls == 0 && !limited.charged_bytes());
    }

    ready = false;
    request.append({a}, staging, slot_bytes, slots, packet(0, 2, true));
    auto cancel = std::async(std::launch::async, [&] { request.reset(); });
    CHECK(cancel.wait_for(20ms) == std::future_status::timeout);
    CHECK(host.charged_bytes() == 10);
    ready = true;
    cancel.get();
    CHECK(!request.pending() && !request.frontier() && !host.charged_bytes());

    expect_failure<std::runtime_error>([&] {
        request.append({a}, staging, slot_bytes, slots,
            [](uint32_t, size_t) -> std::function<bool()> { throw std::runtime_error("DMA submission failed"); });
    });
    request.reset();
    CHECK(!host.charged_bytes());
    expect_failure<std::runtime_error>([&] {
        request.append({a}, staging, slot_bytes, slots,
            [](uint32_t, size_t) { return []() -> bool { throw std::runtime_error("fence failed"); }; });
        (void)request.take(stamp, versions);
    });
    request.reset();
    CHECK(!host.charged_bytes());
    request.append({a, b}, staging, slot_bytes, slots, packet(0, 4));
    check_pages(request.take(stamp, versions), false);
    CHECK(!host.charged_bytes());
}

void continuous_prefix() {
    auto queue = Capture::make_queue(2);
    PayloadLayout layout{"rows", 1, 4, 8, 1, {{0, PayloadPlaneKind::Key, 0, 4, 1, 1},
        {0, PayloadPlaneKind::Value, 4, 4, 1, 1}}};
    HostKvStorage storage(32);
    Writer capture(queue, storage, layout);
    uint8_t pinned[16]{};
    unsigned calls = 0;
    auto describe = [](uint64_t id) { return BlockDescriptor{{3,4}, id, 4*id, 0, 1, 1}; };
    auto submit = [&](Writer::Range range) {
        return capture.capture(range, describe, pinned, 8, 2,
            [&](uint32_t slot, uint64_t at, uint32_t rows, size_t n) {
                CHECK(n == rows * 2 && rows <= 4);
                ++calls;
                for (uint32_t i = 0; i < rows; ++i) pinned[slot*8+i] = pinned[slot*8+rows+i] = uint8_t(at+i);
                return std::function<bool()>{};
            });
    };
    CHECK(submit({0, 3, 2, 4, 4}) && !calls);
    CHECK(submit({0, 7, 2, 4, 4}) && calls == 2 && capture.frontier() == 6);
    CHECK(submit({0, 9, 2, 1, 4}) && calls == 3 && capture.frontier() == 8);
    CHECK(submit({9, 9, 1, 1, 4}) && calls == 4 && capture.reserved_bytes() == 24);
    const MemoryStamp stamp{true, {3,4}, 1, 1, 9, 1};
    auto pages = capture.take(stamp, {1,1,1});
    CHECK(pages.size() == 3 && capture.reserved_bytes() == 0);
    for (size_t i = 0; i < 12; ++i)
        CHECK(pages[i/4].record.data()[i%4] == (i < 9 ? i : 0));
    pages.clear();
    CHECK(submit({0, 4, 1, 1, 4}));
    CHECK(!submit({4, 16, 1, 1, 8}) && !capture.frontier() && !storage.charged_bytes());
    expect_failure<std::invalid_argument>([&] { submit({0, 4, 3, 1, 0}); });
    auto full = describe(0);
    full.valid_tokens = 4;
    capture.append({full}, pinned, 8, 2, [](uint32_t, size_t) {
        return []() -> bool { throw std::runtime_error("async fence"); };
    });
    expect_failure<std::runtime_error>([&] { capture.discard(); });
    capture.reset();
}

void resident_restore() {
    constexpr uint32_t width = 4;
    using Ids = std::vector<uint64_t>;
    auto view = [&](const Ids & ids, uint32_t tail) {
        ExecutionView v;
        for (auto id : ids) {
            auto rows = id == ids.back() ? tail : width;
            v.blocks.push_back({{{}, id, id * width, rows, 1, 1}, v.visible_tokens});
            v.visible_tokens += rows;
        }
        return v;
    };
    auto check = [&](const Ids & old, const Ids & ids, uint32_t tail) {
        auto next = view(ids, tail);
        auto plan = next.plan_restore(old, width);
        CHECK(plan);
        Ids gpu((old.size() + ids.size()) * width, UINT64_MAX);
        for (size_t i = 0; i < old.size() * width; ++i) gpu[i] = old[i/width] * width + i%width;
        for (auto m : plan->moves) {
            CHECK(m.rows && m.src + m.rows <= old.size() * width && m.dst + m.rows <= next.visible_tokens);
            CHECK(m.src + m.rows <= m.dst || m.dst + m.rows <= m.src);
            for (uint32_t i = 0; i < m.rows; ++i) gpu[m.dst+i] = gpu[m.src+i];
        }
        size_t reads = 0;
        for (const auto & b : next.blocks) {
            bool hit = false;
            for (auto id : old) hit |= id == b.block.id;
            reads += !hit || b.block.valid_tokens < width;
        }
        CHECK(plan->reads.size() == reads);
        for (auto r : plan->reads) {
            CHECK(r.rows && r.dst + r.rows <= next.visible_tokens);
            for (uint32_t i = 0; i < r.rows; ++i) gpu[r.dst+i] = r.id * width + i;
        }
        for (size_t i = 0; i < next.visible_tokens; ++i) CHECK(gpu[i] == ids[i/width] * width + i%width);
    };
    check({2,3,4,5,6,7,8,9}, {1,2,3,6,7,9,10}, width); // Both directions with dependent moves.
    check({1,2,3}, {1,2,3}, 2);
    check({}, {}, width);
    uint32_t seed = 3127;
    for (int trial = 0; trial < 500; ++trial) {
        Ids old, ids;
        for (uint64_t id = 0; id < 32; ++id) {
            seed = seed * 1664525u + 1013904223u;
            if (seed & (1u << 31)) old.push_back(id);
            if (seed & (1u << 30)) ids.push_back(id);
        }
        check(old, ids, 1 + (seed >> 16) % width);
    }
    auto bad = view({1,2}, width);
    CHECK(!bad.plan_restore({2,1}, width));
    CHECK(!bad.plan_restore({}, 0));
    CHECK(!view({1,1}, width).plan_restore({}, width));
    ++bad.blocks.back().compact_start;
    CHECK(!bad.plan_restore({}, width));
    bad.blocks.front().block.valid_tokens = 3;
    bad.blocks.back().compact_start = 3;
    bad.visible_tokens = 7;
    CHECK(!bad.plan_restore({}, width));
}
} // namespace

int main(int argc, char ** argv) {
    const auto trace = publication_trace();
    if (argc == 2 && std::string(argv[1]) == "--trace") {
        std::cout << trace;
        return 0;
    }
    bounded_slot_lifetime();
    reset_fences_cancelled_transfers();
    failures_are_request_local();
    block_download();
    continuous_prefix();
    resident_restore();
}
