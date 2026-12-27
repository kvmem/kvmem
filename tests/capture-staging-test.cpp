#ifdef NDEBUG
#undef NDEBUG
#endif

#include "llama-memory-kvmem-staging.h"
#include <cassert>
#include <initializer_list>

namespace {
constexpr std::size_t mib = 1024 * 1024;

struct Slot {
    std::size_t cap = 0;
    bool inflight = false;
    void release() {
        assert(!inflight);
        cap = 0;
    }
};
} // namespace

int main() {
    using namespace kvmem_capture_staging;
    Slot slots[2] = {};
    ReclaimWindow window;
    int next = 0;
    unsigned allocations = 0;
    auto submit = [&](std::size_t bytes) {
        int i = choose(slots, next, bytes);
        assert(i >= 0 && !slots[i].inflight);
        if (slots[i].cap < bytes) {
            slots[i].cap = bytes;
            ++allocations;
        }
        next = 1 - i;
        window.observe(bytes);
        return i;
    };

    // Five captures shift the old round-robin assignment on every turn.
    for (int turn = 0; turn < 100; ++turn) {
        for (int m : {3, 4, 6, 32, 224}) submit(m * mib);
        window.finish_turn(slots);
        assert(slots[0].cap == 224 * mib && slots[1].cap == 32 * mib);
        assert(allocations == 5);
    }
    assert(submit(mib) == 1);
    assert(submit(mib) == 1);
    assert(submit(224 * mib) == 0);
    window.finish_turn(slots);

    // Publish the selected index, never borrow an in-flight buffer and
    // request backpressure only when both slots are occupied.
    slots[0].inflight = true;
    assert(choose(slots, 0, 224 * mib) == 1);
    assert(choose(slots, 1, 224 * mib) == 1);
    slots[1].inflight = true;
    assert(choose(slots, 0, mib) == -1 && choose(slots, 1, mib) == -1);
    slots[0].inflight = false;
    assert(choose(slots, 1, mib) == 0);
    slots[1].inflight = false;

    // Repeated empty boundaries and a long decode are not small turns.
    for (int i = 0; i < 1000; ++i) submit(mib);
    for (int i = 0; i < 20; ++i) window.finish_turn(slots);
    assert(window.quiet[0] == 1);
    // A single large capture among small ones resets the grace period.
    submit(57 * mib);
    submit(mib);
    window.finish_turn(slots);
    assert(window.quiet[0] == 0);
    for (unsigned i = 1; i < ReclaimWindow::grace_turns; ++i) {
        submit(mib);
        window.finish_turn(slots);
        assert(slots[0].cap == 224 * mib);
    }
    submit(56 * mib);
    slots[1].inflight = true;
    window.finish_turn(slots);
    assert(slots[0].cap == 224 * mib);
    slots[1].inflight = false;
    window.finish_turn(slots);
    assert(slots[0].cap == 0 && slots[1].cap == 32 * mib);
    assert(submit(mib) == 1 && allocations == 5);
    assert(submit(224 * mib) == 0 && allocations == 6);
    return 0;
}
