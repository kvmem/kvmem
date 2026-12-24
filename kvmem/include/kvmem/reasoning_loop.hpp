#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace kvmem {

// Model- and language-agnostic loop detector for generated thinking tokens.
// Operates directly on token IDs so it covers English, CJK, JSON, and code
// uniformly without word-splitting assumptions.
class ReasoningLoopDetector {
public:
    static constexpr std::size_t kTailMinTokens      = 48;
    static constexpr std::size_t kTailMaxPeriod      = 128;
    static constexpr std::size_t kTailMinCycles      = 3;

    static constexpr std::size_t kPassageWindow      = 192;
    static constexpr std::size_t kPassageLen         = 12;
    static constexpr std::uint32_t kPassageMinRepeats = 3;
    static constexpr double kPassageCoverage         = 0.60;

    static constexpr std::size_t kPromptShingleLen   = 16;
    static constexpr std::size_t kPromptCopyWindow   = 192;
    static constexpr double kPromptCopyThreshold     = 0.85;
    static constexpr std::size_t kCheckInterval      = 16;

    void index_prompt(const int32_t * tokens, std::size_t count) {
        prompt_shingles_.clear();
        if (!tokens || count < kPromptShingleLen * 4) {
            return;
        }
        const std::size_t n_shingles = count - kPromptShingleLen + 1;
        prompt_shingles_.reserve(n_shingles);
        const std::uint64_t top = pow_base(kPromptShingleLen - 1);
        std::uint64_t h = 0;
        for (std::size_t i = 0; i < kPromptShingleLen; ++i) {
            h = h * kBase + mix(tokens[i]);
        }
        prompt_shingles_.insert(h);
        for (std::size_t i = 1; i < n_shingles; ++i) {
            h = (h - mix(tokens[i - 1]) * top) * kBase + mix(tokens[i + kPromptShingleLen - 1]);
            prompt_shingles_.insert(h);
        }
    }

    void reset_thinking() {
        tokens_.clear();
        triggered_ = false;
        reason_ = nullptr;
    }

    // Feed one accepted token generated inside a thinking block.
    // Returns true on the step where a degenerate loop or long prompt copy is detected.
    bool push(int32_t token) {
        if (triggered_) {
            return false;
        }
        tokens_.push_back(token);
        const std::size_t n = tokens_.size();
        if (n < kTailMinTokens || (n % kCheckInterval) != 0) {
            return false;
        }
        if (detect_periodic_tail()) {
            triggered_ = true;
            reason_ = "periodic_tail";
            return true;
        }
        if (n >= kPassageWindow && detect_repeated_passage()) {
            triggered_ = true;
            reason_ = "repeated_passage";
            return true;
        }
        if (n >= kPromptCopyWindow && !prompt_shingles_.empty() && detect_prompt_copy()) {
            triggered_ = true;
            reason_ = "prompt_copy";
            return true;
        }
        return false;
    }

    bool triggered() const noexcept { return triggered_; }
    const char * reason() const noexcept { return reason_ ? reason_ : ""; }
    std::size_t thinking_tokens() const noexcept { return tokens_.size(); }

private:
    static constexpr std::uint64_t kBase = 0x9E3779B97F4A7C15ULL;

    static constexpr std::uint64_t mix(int32_t token) noexcept {
        std::uint64_t x = static_cast<std::uint64_t>(static_cast<std::uint32_t>(token)) + 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }

    static constexpr std::uint64_t pow_base(std::size_t exp) noexcept {
        std::uint64_t out = 1;
        for (std::size_t i = 0; i < exp; ++i) {
            out *= kBase;
        }
        return out;
    }

    bool detect_periodic_tail() const {
        const std::size_t n = tokens_.size();
        for (std::size_t p = 1; p <= kTailMaxPeriod; ++p) {
            const std::size_t span = std::max(kTailMinTokens, p * kTailMinCycles);
            if (span > n) {
                continue;
            }
            const std::size_t start = n - span;
            bool match = true;
            for (std::size_t i = start + p; i < n; ++i) {
                if (tokens_[i] != tokens_[i - p]) {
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

    bool detect_repeated_passage() const {
        const std::size_t n = tokens_.size();
        if (n < kPassageWindow || n < kPassageLen) {
            return false;
        }
        const std::uint64_t top = pow_base(kPassageLen - 1);
        const std::size_t passages = n - kPassageLen + 1;
        std::vector<std::uint64_t> hashes(passages);
        std::uint64_t h = 0;
        for (std::size_t i = 0; i < kPassageLen; ++i) {
            h = h * kBase + mix(tokens_[i]);
        }
        hashes[0] = h;
        for (std::size_t i = 1; i < passages; ++i) {
            h = (h - mix(tokens_[i - 1]) * top) * kBase + mix(tokens_[i + kPassageLen - 1]);
            hashes[i] = h;
        }

        std::unordered_map<std::uint64_t, std::uint32_t> counts;
        counts.reserve(passages);
        for (const std::uint64_t hash : hashes) {
            ++counts[hash];
        }

        const std::size_t window_start = n - kPassageWindow;
        std::vector<int> delta(kPassageWindow + 1, 0);
        const std::size_t first = window_start >= kPassageLen - 1 ? window_start - (kPassageLen - 1) : 0;
        for (std::size_t i = first; i < passages; ++i) {
            if (counts[hashes[i]] < kPassageMinRepeats) {
                continue;
            }
            const std::size_t b = std::max(i, window_start) - window_start;
            const std::size_t e = std::min(i + kPassageLen, n) - window_start;
            ++delta[b];
            --delta[e];
        }
        std::size_t covered = 0;
        int depth = 0;
        for (std::size_t i = 0; i < kPassageWindow; ++i) {
            depth += delta[i];
            if (depth > 0) {
                ++covered;
            }
        }
        return static_cast<double>(covered) >= kPassageCoverage * static_cast<double>(kPassageWindow);
    }

    bool detect_prompt_copy() const {
        const std::size_t n = tokens_.size();
        if (n < kPromptCopyWindow || n < kPromptShingleLen) {
            return false;
        }
        const std::size_t window_start = n - kPromptCopyWindow;
        const std::size_t shingles = kPromptCopyWindow - kPromptShingleLen + 1;
        const std::uint64_t top = pow_base(kPromptShingleLen - 1);
        std::uint64_t h = 0;
        for (std::size_t i = 0; i < kPromptShingleLen; ++i) {
            h = h * kBase + mix(tokens_[window_start + i]);
        }
        std::size_t matched = prompt_shingles_.count(h) ? 1 : 0;
        for (std::size_t i = 1; i < shingles; ++i) {
            h = (h - mix(tokens_[window_start + i - 1]) * top) * kBase +
                mix(tokens_[window_start + i + kPromptShingleLen - 1]);
            if (prompt_shingles_.count(h)) {
                ++matched;
            }
        }
        return static_cast<double>(matched) >= kPromptCopyThreshold * static_cast<double>(shingles);
    }

    std::unordered_set<std::uint64_t> prompt_shingles_;
    std::vector<int32_t> tokens_;
    bool triggered_ = false;
    const char * reason_ = nullptr;
};

} // namespace kvmem
