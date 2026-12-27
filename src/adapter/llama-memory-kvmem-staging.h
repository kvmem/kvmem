#pragma once

#include <cstddef>

namespace kvmem_capture_staging {

// Caller owns the producer and holds the harvest mutex while a worker is active.
// Keep the round-robin cursor for ties, but never wait for a busy slot if its
// peer is available. Prefer the smallest buffer that already fits.
template<class Slot>
int choose(const Slot (&slots)[2], int next, std::size_t bytes) {
    const int other = 1 - next;
    const auto & a = slots[next];
    const auto & b = slots[other];
    if (a.inflight) return b.inflight ? -1 : other;
    if (!b.inflight && b.cap >= bytes && (a.cap < bytes || b.cap < a.cap)) return other;
    return next;
}

// Sample the largest successful submission in a whole turn. Only retire
// expensive buffers after sustained low demand, never on a decode/flush or
// between small and large ubatches of one prompt.
struct ReclaimWindow {
    static constexpr std::size_t min_capacity = 64u * 1024 * 1024;
    static constexpr unsigned grace_turns = 8;
    std::size_t peak = 0;
    unsigned quiet[2] = {};

    void observe(std::size_t bytes) {
        if (bytes > peak) peak = bytes;
    }

    // Called only after harvest_flush() at a turn boundary. A clear followed
    // by another boundary without any captures counts as one turn.
    template<class Slot>
    void finish_turn(Slot (&slots)[2]) {
        if (!peak || slots[0].inflight || slots[1].inflight) return;
        for (int i = 0; i < 2; ++i) {
            auto & slot = slots[i];
            if (slot.cap < min_capacity || peak > slot.cap / 4) {
                quiet[i] = 0;
            } else if (++quiet[i] == grace_turns) {
                slot.release();
                quiet[i] = 0;
            }
        }
        peak = 0;
    }
};

} // namespace kvmem_capture_staging
