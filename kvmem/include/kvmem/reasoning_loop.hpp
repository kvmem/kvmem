#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace kvmem {

// Conservative, model- and language-agnostic periodic-tail loop breaker for
// generated thinking tokens (opt-in via --reasoning-loop-guard or
// kvmem.reasoning_loop_guard=true). Uses a fixed-size ring buffer so memory
// and per-check cost stay strictly O(1) regardless of prompt or thinking length.
class ReasoningLoopDetector {
public:
    static constexpr std::size_t kTailBufferCapacity = 512;
    static constexpr std::size_t kTailMinTokens      = 256;
    static constexpr std::size_t kTailMaxPeriod      = 128;
    static constexpr std::size_t kTailMinCycles      = 4;
    static constexpr std::size_t kCheckInterval      = 16;

    static_assert(kTailBufferCapacity >= kTailMinTokens,
                  "tail buffer must cover minimum periodic span");
    static_assert(kTailBufferCapacity >= kTailMaxPeriod * kTailMinCycles,
                  "tail buffer must cover maximum period * minimum cycles");

    void reset_thinking() noexcept {
        total_tokens_ = 0;
        triggered_ = false;
        reason_ = nullptr;
    }

    // Feed one accepted token generated inside a thinking block.
    // Returns true on the step where an exact periodic tail loop is detected.
    bool push(int32_t token) noexcept {
        if (triggered_) {
            return false;
        }
        ring_[total_tokens_ % kTailBufferCapacity] = token;
        ++total_tokens_;
        if (total_tokens_ < kTailMinTokens || (total_tokens_ % kCheckInterval) != 0) {
            return false;
        }
        if (detect_periodic_tail()) {
            triggered_ = true;
            reason_ = "periodic_tail";
            return true;
        }
        return false;
    }

    bool triggered() const noexcept { return triggered_; }
    const char * reason() const noexcept { return reason_ ? reason_ : ""; }
    std::size_t thinking_tokens() const noexcept { return total_tokens_; }

private:
    bool detect_periodic_tail() const noexcept {
        const std::size_t window = std::min(total_tokens_, kTailBufferCapacity);
        for (std::size_t p = 1; p <= kTailMaxPeriod; ++p) {
            const std::size_t span = std::max(kTailMinTokens, p * kTailMinCycles);
            if (span > window) {
                continue;
            }
            bool match = true;
            const std::size_t checks = span - p;
            for (std::size_t off = 0; off < checks; ++off) {
                const std::size_t a = (total_tokens_ - 1 - off) % kTailBufferCapacity;
                const std::size_t b = (total_tokens_ - 1 - off - p) % kTailBufferCapacity;
                if (ring_[a] != ring_[b]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                return true;
            }
        }
        return false;
    }

    std::array<int32_t, kTailBufferCapacity> ring_{};
    std::size_t total_tokens_ = 0;
    bool triggered_ = false;
    const char * reason_ = nullptr;
};

} // namespace kvmem
