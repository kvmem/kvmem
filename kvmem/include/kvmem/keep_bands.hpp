#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace kvmem {

enum class KvMemKeepSource : uint8_t {
    Auto = 0,
    Tokens = 1,
    Blocks = 2,
};

struct KvMemKeepAllocation {
    uint32_t sink_target_tokens = 0;
    uint32_t recent_target_tokens = 0;
    uint32_t sink_blocks = 0;
    uint32_t recent_blocks = 0;
    uint32_t sink_effective_tokens = 0;
    uint32_t recent_effective_tokens = 0;
    KvMemKeepSource sink_source = KvMemKeepSource::Auto;
    KvMemKeepSource recent_source = KvMemKeepSource::Auto;
};

namespace detail {

inline uint32_t keep_ceil_div_u32(uint32_t value, uint32_t divisor) {
    if (value == 0) return 0;
    return static_cast<uint32_t>(
        (static_cast<uint64_t>(value) + divisor - 1) / divisor);
}

inline uint32_t keep_clamp_u32(uint32_t value, uint32_t lo, uint32_t hi) {
    return std::min(std::max(value, lo), hi);
}

inline uint32_t keep_ceil_percent(uint32_t value, uint32_t percent) {
    return static_cast<uint32_t>(
        (static_cast<uint64_t>(value) * percent + 99u) / 100u);
}

} // namespace detail

// Unified keep-band resolution shared by all backends, recall strategies, and
// client launchers:
//   - Requires block_tokens > 0 and select_budget >= 2 * block_tokens so both
//     sink and recent always retain at least one block.
//   - Any nonpositive input (<= 0, i.e. omitted, auto, or 0) selects the
//     symmetric auto formula for both sink and recent:
//       target_tokens = clamp(ceil(1% * select_budget), 1024, 2048)
//       auto_blocks   = min(ceil_div(target_tokens, block_tokens),
//                           max(1, budget_blocks / 4))
//     For all budgets >= 4096 this equals ceil_div(clamp(1%, 1024, 2048), block).
//     For smaller budgets it scales smoothly to budget_blocks / 4 (>= 1 block)
//     so at least half of the budget remains selectable whenever budget_blocks >= 4.
//   - Any positive explicit token value rounds upward to whole blocks (>= 1).
//   - Explicit token and block arguments remain mutually exclusive per band.
inline KvMemKeepAllocation resolve_unified_keep_allocation(
        uint32_t block_tokens,
        uint32_t select_budget,
        int64_t sink_blocks,
        int64_t recent_blocks,
        int64_t sink_tokens,
        int64_t recent_tokens) {
    if (block_tokens == 0) {
        throw std::runtime_error(
            "KVMem keep allocation requires block_tokens > 0");
    }
    const uint32_t budget_blocks = select_budget / block_tokens;
    if (budget_blocks < 2) {
        throw std::runtime_error(
            "KVMem selection budget must contain at least two blocks");
    }
    if (sink_blocks >= 0 && sink_tokens >= 0) {
        throw std::runtime_error(
            "KVMem sink allocation cannot specify both blocks and tokens");
    }
    if (recent_blocks >= 0 && recent_tokens >= 0) {
        throw std::runtime_error(
            "KVMem recent allocation cannot specify both blocks and tokens");
    }

    const uint32_t raw_auto_tokens =
        detail::keep_clamp_u32(detail::keep_ceil_percent(select_budget, 1u), 1024u, 2048u);
    const uint32_t raw_auto_blocks = detail::keep_ceil_div_u32(raw_auto_tokens, block_tokens);
    const uint32_t cap_blocks = std::max<uint32_t>(1u, budget_blocks / 4u);
    const uint32_t auto_blocks = std::min(raw_auto_blocks, cap_blocks);
    const uint32_t auto_target_tokens =
        raw_auto_blocks <= cap_blocks ? raw_auto_tokens : auto_blocks * block_tokens;
    const uint32_t auto_effective_tokens = auto_blocks * block_tokens;

    KvMemKeepAllocation out;
    auto resolve_band = [&](int64_t explicit_blocks,
                            int64_t explicit_tokens,
                            const char * name,
                            uint32_t & target_tokens,
                            uint32_t & blocks,
                            uint32_t & effective_tokens,
                            KvMemKeepSource & source) {
        if (explicit_blocks > 0) {
            if (static_cast<uint64_t>(explicit_blocks) >
                std::numeric_limits<uint32_t>::max()) {
                throw std::runtime_error(
                    std::string("KVMem ") + name + " block allocation is too large");
            }
            blocks = static_cast<uint32_t>(explicit_blocks);
            const uint64_t tokens = static_cast<uint64_t>(blocks) * block_tokens;
            if (tokens > std::numeric_limits<uint32_t>::max()) {
                throw std::runtime_error(
                    std::string("KVMem ") + name +
                    " block allocation overflows token accounting");
            }
            target_tokens = static_cast<uint32_t>(tokens);
            effective_tokens = target_tokens;
            source = KvMemKeepSource::Blocks;
            return;
        }
        if (explicit_tokens > 0) {
            if (static_cast<uint64_t>(explicit_tokens) >
                std::numeric_limits<uint32_t>::max()) {
                throw std::runtime_error(
                    std::string("KVMem ") + name + " token allocation is too large");
            }
            target_tokens = static_cast<uint32_t>(explicit_tokens);
            blocks = detail::keep_ceil_div_u32(target_tokens, block_tokens);
            const uint64_t rounded_tokens = static_cast<uint64_t>(blocks) * block_tokens;
            if (rounded_tokens > std::numeric_limits<uint32_t>::max()) {
                throw std::runtime_error(
                    std::string("KVMem ") + name +
                    " rounded token allocation overflows accounting");
            }
            effective_tokens = static_cast<uint32_t>(rounded_tokens);
            source = KvMemKeepSource::Tokens;
            return;
        }
        target_tokens = auto_target_tokens;
        blocks = auto_blocks;
        effective_tokens = auto_effective_tokens;
        source = KvMemKeepSource::Auto;
    };

    resolve_band(
        sink_blocks, sink_tokens, "sink",
        out.sink_target_tokens, out.sink_blocks,
        out.sink_effective_tokens, out.sink_source);
    resolve_band(
        recent_blocks, recent_tokens, "recent",
        out.recent_target_tokens, out.recent_blocks,
        out.recent_effective_tokens, out.recent_source);

    if (out.sink_blocks > budget_blocks ||
        out.recent_blocks > budget_blocks ||
        static_cast<uint64_t>(out.sink_blocks) + out.recent_blocks > budget_blocks) {
        throw std::runtime_error(
            "KVMem sink + recent allocation exceeds the selection budget");
    }
    return out;
}

inline const char * keep_source_name(KvMemKeepSource source) {
    return source == KvMemKeepSource::Auto ? "auto" : "explicit";
}

// Smallest block-aligned selection budget >= max(2 * block_tokens, min_floor)
// for which resolve_unified_keep_allocation(block, B, -1, -1, sink, recent) fits.
inline uint32_t minimum_budget_for_keep_bands(
        uint32_t block_tokens,
        int64_t requested_sink_tokens,
        int64_t requested_recent_tokens,
        uint32_t min_floor_tokens = 0) {
    if (block_tokens == 0) {
        throw std::runtime_error("KVMem keep allocation requires block_tokens > 0");
    }
    auto explicit_aligned = [&](int64_t value, const char * name) -> uint64_t {
        if (value <= 0) return 0;
        if (static_cast<uint64_t>(value) > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error(std::string("KVMem ") + name + " token allocation is too large");
        }
        return static_cast<uint64_t>(detail::keep_ceil_div_u32(static_cast<uint32_t>(value), block_tokens)) * block_tokens;
    };
    const uint64_t exp_sink = explicit_aligned(requested_sink_tokens, "sink");
    const uint64_t exp_recent = explicit_aligned(requested_recent_tokens, "recent");
    const uint64_t floor_aligned = min_floor_tokens > 0
        ? static_cast<uint64_t>(detail::keep_ceil_div_u32(min_floor_tokens, block_tokens)) * block_tokens
        : 0;
    uint64_t budget = std::max<uint64_t>(
        static_cast<uint64_t>(2u) * block_tokens,
        std::max<uint64_t>(floor_aligned, exp_sink + exp_recent));
    for (int iter = 0; iter < 8; ++iter) {
        if (budget > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("KVMem minimum budget overflows uint32");
        }
        const uint32_t b32 = static_cast<uint32_t>(budget);
        const uint32_t budget_blocks = b32 / block_tokens;
        const uint32_t raw_auto_tokens =
            detail::keep_clamp_u32(detail::keep_ceil_percent(b32, 1u), 1024u, 2048u);
        const uint32_t raw_auto_blocks = detail::keep_ceil_div_u32(raw_auto_tokens, block_tokens);
        const uint32_t cap_blocks = std::max<uint32_t>(1u, budget_blocks / 4u);
        const uint64_t auto_tokens = static_cast<uint64_t>(std::min(raw_auto_blocks, cap_blocks)) * block_tokens;
        const uint64_t needed = (exp_sink > 0 ? exp_sink : auto_tokens)
                              + (exp_recent > 0 ? exp_recent : auto_tokens);
        if (needed <= budget) {
            return b32;
        }
        budget = needed;
    }
    throw std::runtime_error("KVMem minimum budget failed to converge");
}

} // namespace kvmem
