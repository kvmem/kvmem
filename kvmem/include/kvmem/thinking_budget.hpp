#pragma once

#include <algorithm>
#include <cstdint>

namespace kvmem {

// Default minimum answer tokens preserved inside a bounded max_tokens limit
// when thinking is active. Matches ninfer's reserved_thinking_budget contract.
inline constexpr int kDefaultThinkingAnswerReserve = 512;

// Minimum effective max_tokens before automatic answer-reserve clamping activates.
// Avoids interfering with tiny smoke/canary probes (e.g. max_tokens=4..16) unless
// an explicit thinking budget was requested.
inline constexpr int kMinAutoReserveMaxTokens = 32;

// Resolves the effective thinking token budget for a single request.
//
// Parameters:
//   requested_budget:    -1 = no explicit budget, 0 = close immediately, >0 = explicit cap.
//   max_tokens:          effective output limit for the request (> 0).
//   forced_tokens:       number of tokens in the forced thinking-close sequence (> 0).
//   answer_reserve:      target answer tokens to preserve (0 disables automatic reserve).
//   min_auto_max_tokens: smallest max_tokens for automatic reserve when requested_budget < 0.
//
// Invariants:
//   - requested_budget == 0 always returns 0.
//   - When answer_reserve > 0 and max_tokens >= min_auto_max_tokens, thinking is capped
//     so at least min(answer_reserve, max(min(64, max_tokens/2), max_tokens/3)) tokens
//     remain for the final response after the forced close sequence.
//   - An explicit budget larger than max_tokens is also clamped so it cannot starve
//     the forced close sequence and answer.
inline int resolve_effective_thinking_budget(
        int requested_budget,
        int max_tokens,
        int forced_tokens,
        int answer_reserve = kDefaultThinkingAnswerReserve,
        int min_auto_max_tokens = kMinAutoReserveMaxTokens) noexcept {
    if (requested_budget == 0) {
        return 0;
    }
    if (max_tokens <= 0 || forced_tokens <= 0) {
        return requested_budget;
    }

    int effective = requested_budget;
    if (answer_reserve > 0 && max_tokens >= min_auto_max_tokens) {
        const int target_reserve = std::max(std::min(64, max_tokens / 2), max_tokens / 3);
        const int reserve = std::min(answer_reserve, target_reserve);
        if (max_tokens > reserve + forced_tokens) {
            const int reserved_cap = max_tokens - reserve - forced_tokens;
            if (effective < 0 || reserved_cap < effective) {
                effective = reserved_cap;
            }
        }
    }

    if (effective > 0 && max_tokens > forced_tokens + 1) {
        const int hard_cap = max_tokens - forced_tokens - 1;
        if (effective > hard_cap) {
            effective = hard_cap;
        }
    }
    return effective;
}

} // namespace kvmem
