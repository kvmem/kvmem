#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace kvmem {

enum class ToolRefreshMode : uint8_t {
    Off = 0,
    Prefill = 1,
    Full = 2,
};

inline const char* tool_refresh_mode_name(ToolRefreshMode mode) noexcept {
    switch (mode) {
    case ToolRefreshMode::Prefill: return "prefill";
    case ToolRefreshMode::Full: return "full";
    case ToolRefreshMode::Off:
    default: return "off";
    }
}

inline ToolRefreshMode parse_tool_refresh_mode(const char* raw,
                                               ToolRefreshMode default_mode = ToolRefreshMode::Off) noexcept {
    if (!raw || !*raw) return default_mode;
    std::string s(raw);
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    }
    if (s == "0" || s == "off" || s == "false" || s == "none") return ToolRefreshMode::Off;
    if (s == "1" || s == "prefill" || s == "arm1") return ToolRefreshMode::Prefill;
    if (s == "2" || s == "full" || s == "arm2" || s == "on" || s == "true") return ToolRefreshMode::Full;
    return default_mode;
}

constexpr uint32_t default_tool_replay_tokens = 96;

// The refresh already selected the view at end. While replay appends the
// suffix, protect only the intersection of that Recent window and the prefix.
// Both counts include a partially filled last page.
inline uint32_t tool_replay_recent_pages(uint32_t begin_pages, uint32_t end_pages,
                                         uint32_t recent_pages) noexcept {
    const auto fixed_start = end_pages - std::min(end_pages, recent_pages);
    return begin_pages > fixed_start ? begin_pages - fixed_start : 0;
}

// A partially filled checkpoint page belongs to both ranges. Check the
// append range first so a hole there still diagnoses a suffix gap.
inline const char* tool_replay_gap(const std::vector<uint64_t>& resident,
                                   const std::vector<uint64_t>& required,
                                   uint64_t first_suffix_page, uint64_t end_pages) noexcept {
    for (auto id = first_suffix_page; id < end_pages; ++id)
        if (!std::binary_search(resident.begin(), resident.end(), id)) return "suffix_gap";
    if (!std::includes(resident.begin(), resident.end(), required.begin(), required.end()))
        return "prefix_gap";
    return nullptr;
}

struct ToolRefreshConfig {
    ToolRefreshMode mode = ToolRefreshMode::Prefill;
    uint32_t stride_tokens = 256;
    uint32_t input_trigger_tokens = 24;
    uint32_t max_skip_turns = 1;
    uint32_t tail_max_tokens = 96;
    uint32_t user_max_tokens = 64;
    uint32_t user_short_keep_tokens = 8;
    uint32_t user_replace_min_tokens = 24;
    uint32_t user_max_candidates = 3;
    uint32_t user_candidate_max_tokens = 32;
    uint32_t user_promote_wins = 3;
    uint32_t user_settle_wins = 2;
    uint32_t user_expire_losses = 3;
    uint32_t user_candidate_max_evals = 10;
    uint32_t user_warmup_protect_tokens = 1024;
    double user_align_margin = 1.15;
    double user_candidate_min_weight = 0.15;
    double user_candidate_max_weight = 0.75;
    uint32_t output_ring_max_rows = 32;
    uint32_t min_swap_pages = 4;
    uint32_t short_tool_threshold = 64;
    double min_short_tool_scale = 0.15;
    double weight_tool = 0.50;
    double weight_user = 0.25;
    double weight_asst = 0.25;

    bool enabled() const noexcept { return mode != ToolRefreshMode::Off; }
    bool captures_output_q() const noexcept { return mode == ToolRefreshMode::Full; }

    static ToolRefreshConfig from_env() noexcept {
        ToolRefreshConfig cfg;
        cfg.mode = parse_tool_refresh_mode(std::getenv("KVMEM_POLY_TOOL_REFRESH"), ToolRefreshMode::Prefill);
        const auto read_u32 = [](const char* name, uint32_t fallback, uint32_t lo, uint32_t hi) -> uint32_t {
            const char* v = std::getenv(name);
            if (!v || !*v) return fallback;
            char* end = nullptr;
            const unsigned long parsed = std::strtoul(v, &end, 10);
            if (!end || end == v || *end != '\0') return fallback;
            if (parsed < lo) return lo;
            if (parsed > hi) return hi;
            return uint32_t(parsed);
        };
        const auto read_f64 = [](const char* name, double fallback, double lo, double hi) -> double {
            const char* v = std::getenv(name);
            if (!v || !*v) return fallback;
            char* end = nullptr;
            const double parsed = std::strtod(v, &end);
            if (!end || end == v || *end != '\0' || !std::isfinite(parsed)) return fallback;
            return std::clamp(parsed, lo, hi);
        };
        cfg.stride_tokens = read_u32("KVMEM_POLY_TOOL_REFRESH_STRIDE", cfg.stride_tokens, 0, 1u << 24);
        cfg.input_trigger_tokens = read_u32("KVMEM_POLY_TOOL_REFRESH_INPUT_TRIGGER", cfg.input_trigger_tokens, 0, 1u << 24);
        cfg.max_skip_turns = read_u32("KVMEM_POLY_TOOL_REFRESH_MAX_SKIP", cfg.max_skip_turns, 0, 1024);
        cfg.tail_max_tokens = read_u32("KVMEM_POLY_TOOL_REFRESH_TAIL", cfg.tail_max_tokens, 1, 2048);
        cfg.user_max_tokens = read_u32("KVMEM_POLY_TOOL_REFRESH_USER_ROWS", cfg.user_max_tokens, 1, 2048);
        cfg.user_short_keep_tokens = read_u32("KVMEM_POLY_TOOL_REFRESH_USER_KEEP_SHORT", cfg.user_short_keep_tokens, 0, 2048);
        cfg.user_replace_min_tokens = read_u32("KVMEM_POLY_TOOL_REFRESH_USER_REPLACE_MIN", cfg.user_replace_min_tokens, 0, 2048);
        cfg.user_max_candidates = read_u32("KVMEM_POLY_TOOL_REFRESH_USER_CANDIDATES", cfg.user_max_candidates, 0, 8);
        cfg.user_candidate_max_tokens = read_u32("KVMEM_POLY_TOOL_REFRESH_USER_CANDIDATE_ROWS", cfg.user_candidate_max_tokens, 1, 2048);
        cfg.user_promote_wins = read_u32("KVMEM_POLY_TOOL_REFRESH_USER_PROMOTE_WINS", cfg.user_promote_wins, 1, 16);
        cfg.user_settle_wins = read_u32("KVMEM_POLY_TOOL_REFRESH_USER_SETTLE_WINS", cfg.user_settle_wins, 1, 16);
        if (cfg.user_settle_wins > cfg.user_promote_wins) cfg.user_settle_wins = cfg.user_promote_wins;
        cfg.user_expire_losses = read_u32("KVMEM_POLY_TOOL_REFRESH_USER_EXPIRE_LOSSES", cfg.user_expire_losses, 1, 32);
        cfg.user_candidate_max_evals = read_u32("KVMEM_POLY_TOOL_REFRESH_USER_CANDIDATE_MAX_EVALS", cfg.user_candidate_max_evals, 1, 128);
        cfg.user_warmup_protect_tokens = read_u32("KVMEM_POLY_TOOL_REFRESH_USER_WARMUP_PROTECT_TOKENS", cfg.user_warmup_protect_tokens, 0, 1u << 24);
        cfg.user_align_margin = read_f64("KVMEM_POLY_TOOL_REFRESH_USER_ALIGN_MARGIN", cfg.user_align_margin, 1.0, 10.0);
        cfg.user_candidate_min_weight = read_f64("KVMEM_POLY_TOOL_REFRESH_USER_CAND_MIN_W", cfg.user_candidate_min_weight, 0.0, 0.5);
        cfg.user_candidate_max_weight = read_f64("KVMEM_POLY_TOOL_REFRESH_USER_CAND_MAX_W", cfg.user_candidate_max_weight, 0.25, 0.95);
        if (cfg.user_candidate_min_weight > cfg.user_candidate_max_weight) {
            cfg.user_candidate_min_weight = cfg.user_candidate_max_weight;
        }
        cfg.output_ring_max_rows = read_u32("KVMEM_POLY_TOOL_REFRESH_ASST_ROWS", cfg.output_ring_max_rows, 1, 512);
        cfg.min_swap_pages = read_u32("KVMEM_POLY_TOOL_REFRESH_MIN_SWAP", cfg.min_swap_pages, 0, 1u << 20);
        cfg.short_tool_threshold = read_u32("KVMEM_POLY_TOOL_REFRESH_SHORT_TOOL", cfg.short_tool_threshold, 1, 2048);
        cfg.weight_tool = read_f64("KVMEM_POLY_TOOL_REFRESH_W_TOOL", cfg.weight_tool, 0.0, 10.0);
        cfg.weight_user = read_f64("KVMEM_POLY_TOOL_REFRESH_W_USER", cfg.weight_user, 0.0, 10.0);
        cfg.weight_asst = read_f64("KVMEM_POLY_TOOL_REFRESH_W_ASST", cfg.weight_asst, 0.0, 10.0);
        return cfg;
    }
};

struct ToolRefreshTriggerInput {
    bool has_query = false;
    bool complete_prefix = false;
    uint64_t frontier = 0;
    uint64_t last_recall_frontier = 0;
    uint64_t new_input_tokens = 0;
    uint32_t skipped_turns = 0;
};

struct ToolRefreshTriggerDecision {
    bool trigger = false;
    const char* reason = "disabled";
};

inline ToolRefreshTriggerDecision should_trigger_tool_refresh(
    const ToolRefreshConfig& cfg,
    const ToolRefreshTriggerInput& in) noexcept {
    if (!cfg.enabled()) return {false, "disabled"};
    if (in.has_query) return {false, "has_query"};
    if (in.complete_prefix) return {false, "complete_prefix"};
    if (in.frontier == 0) return {false, "empty_prefix"};
    const uint64_t delta = in.frontier >= in.last_recall_frontier
        ? (in.frontier - in.last_recall_frontier)
        : in.frontier;
    if (delta >= cfg.stride_tokens) return {true, "stride"};
    if (in.new_input_tokens >= cfg.input_trigger_tokens) return {true, "input_delta"};
    if (in.skipped_turns >= cfg.max_skip_turns) return {true, "max_skip"};
    return {false, "gated"};
}

inline std::vector<double> normalize_positive_scores(const std::vector<double>& raw) {
    std::vector<double> out(raw.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < raw.size(); ++i) {
        if (std::isfinite(raw[i]) && raw[i] > 0.0) {
            out[i] = raw[i];
            sum += raw[i];
        }
    }
    if (sum > 0.0 && std::isfinite(sum)) {
        const double inv = 1.0 / sum;
        for (double& v : out) v *= inv;
    } else {
        std::fill(out.begin(), out.end(), 0.0);
    }
    return out;
}

struct ToolRefreshBlendResult {
    std::vector<double> scores;
    double eff_tool = 0.0;
    double eff_user = 0.0;
    double eff_asst = 0.0;
    bool has_signal = false;
};

inline ToolRefreshBlendResult blend_tool_refresh_scores(
    size_t page_count,
    const std::vector<double>& tool_raw, uint32_t tool_rows,
    const std::vector<double>& user_raw, uint32_t user_rows,
    const std::vector<double>& asst_raw, uint32_t asst_rows,
    const ToolRefreshConfig& cfg) {
    ToolRefreshBlendResult res;
    res.scores.assign(page_count, 0.0);
    if (page_count == 0) return res;

    const auto has_mass = [](const std::vector<double>& v) -> bool {
        for (double x : v) {
            if (x > 0.0) return true;
        }
        return false;
    };

    std::vector<double> norm_tool, norm_user, norm_asst;
    double w_tool = 0.0, w_user = 0.0, w_asst = 0.0;

    if (tool_rows > 0 && tool_raw.size() == page_count && cfg.weight_tool > 0.0) {
        norm_tool = normalize_positive_scores(tool_raw);
        if (has_mass(norm_tool)) {
            double scale = 1.0;
            if (cfg.short_tool_threshold > 0 && tool_rows < cfg.short_tool_threshold) {
                scale = std::clamp(double(tool_rows) / double(cfg.short_tool_threshold),
                                   cfg.min_short_tool_scale, 1.0);
            }
            w_tool = cfg.weight_tool * scale;
        }
    }
    if (user_rows > 0 && user_raw.size() == page_count && cfg.weight_user > 0.0) {
        norm_user = normalize_positive_scores(user_raw);
        if (has_mass(norm_user)) w_user = cfg.weight_user;
    }
    if (cfg.captures_output_q() && asst_rows > 0 && asst_raw.size() == page_count && cfg.weight_asst > 0.0) {
        norm_asst = normalize_positive_scores(asst_raw);
        if (has_mass(norm_asst)) w_asst = cfg.weight_asst;
    }

    const double total_w = w_tool + w_user + w_asst;
    if (total_w <= 0.0 || !std::isfinite(total_w)) return res;

    res.eff_tool = w_tool / total_w;
    res.eff_user = w_user / total_w;
    res.eff_asst = w_asst / total_w;
    res.has_signal = true;

    for (size_t i = 0; i < page_count; ++i) {
        double acc = 0.0;
        if (res.eff_tool > 0.0) acc += res.eff_tool * norm_tool[i];
        if (res.eff_user > 0.0) acc += res.eff_user * norm_user[i];
        if (res.eff_asst > 0.0) acc += res.eff_asst * norm_asst[i];
        res.scores[i] = acc;
    }
    return res;
}

struct WorkingSetDiff {
    uint32_t swapped_in = 0;
    uint32_t swapped_out = 0;
};

inline WorkingSetDiff diff_working_set(
    const std::vector<uint64_t>& current_sorted,
    const std::vector<uint64_t>& proposed_sorted) noexcept {
    WorkingSetDiff diff;
    size_t i = 0, j = 0;
    while (i < current_sorted.size() && j < proposed_sorted.size()) {
        if (current_sorted[i] == proposed_sorted[j]) {
            ++i;
            ++j;
        } else if (current_sorted[i] < proposed_sorted[j]) {
            ++diff.swapped_out;
            ++i;
        } else {
            ++diff.swapped_in;
            ++j;
        }
    }
    diff.swapped_out += uint32_t(current_sorted.size() - i);
    diff.swapped_in += uint32_t(proposed_sorted.size() - j);
    return diff;
}

inline std::vector<uint32_t> subsample_row_indices(uint32_t total_rows, uint32_t max_rows) {
    std::vector<uint32_t> idx;
    if (total_rows == 0 || max_rows == 0) return idx;
    if (total_rows <= max_rows) {
        idx.reserve(total_rows);
        for (uint32_t i = 0; i < total_rows; ++i) idx.push_back(i);
        return idx;
    }
    if (max_rows == 1) {
        idx.push_back(total_rows - 1);
        return idx;
    }
    idx.reserve(max_rows);
    for (uint32_t k = 0; k < max_rows; ++k) {
        const uint32_t pos = uint32_t((uint64_t(k) * uint64_t(total_rows - 1)) / uint64_t(max_rows - 1));
        if (idx.empty() || pos > idx.back()) idx.push_back(pos);
    }
    return idx;
}

enum class UserAnchorAction : uint8_t {
    Skip = 0,
    Keep = 1,
    Merge = 2,
    Replace = 3,
    UpgradeDemote = 4,
    StageCandidate = 5,
    SettleAndStage = 6,
};

inline const char* user_anchor_action_name(UserAnchorAction action) noexcept {
    switch (action) {
    case UserAnchorAction::Keep: return "keep";
    case UserAnchorAction::Merge: return "merge";
    case UserAnchorAction::Replace: return "replace";
    case UserAnchorAction::UpgradeDemote: return "upgrade_demote";
    case UserAnchorAction::StageCandidate: return "stage_candidate";
    case UserAnchorAction::SettleAndStage: return "settle_and_stage";
    case UserAnchorAction::Skip:
    default: return "skip";
    }
}

struct UserAnchorDecision {
    UserAnchorAction action = UserAnchorAction::Skip;
    const char* reason = "disabled";
    uint32_t keep_old_rows = 0;
    uint32_t take_new_rows = 0;
};

inline UserAnchorDecision decide_user_anchor_update(
    const ToolRefreshConfig& cfg,
    bool allow_anchor,
    uint32_t new_total_rows,
    uint32_t existing_rows) noexcept {
    if (!cfg.enabled()) return {UserAnchorAction::Skip, "disabled", existing_rows, 0};
    if (!allow_anchor) {
        return {existing_rows > 0 ? UserAnchorAction::Keep : UserAnchorAction::Skip,
                "synthetic_user_message", existing_rows, 0};
    }
    if (new_total_rows == 0) {
        return {existing_rows > 0 ? UserAnchorAction::Keep : UserAnchorAction::Skip,
                "empty_query", existing_rows, 0};
    }
    const uint32_t max_rows = std::max<uint32_t>(1u, cfg.user_max_tokens);
    if (existing_rows == 0) {
        return {UserAnchorAction::Replace, "initial_anchor", 0, std::min(new_total_rows, max_rows)};
    }
    if (cfg.user_short_keep_tokens > 0 && new_total_rows <= cfg.user_short_keep_tokens) {
        return {UserAnchorAction::Keep, "short_user_turn", existing_rows, 0};
    }
    if (cfg.user_replace_min_tokens > 0 && new_total_rows < cfg.user_replace_min_tokens) {
        const uint32_t max_new = std::max<uint32_t>(1u, max_rows / 3);
        const uint32_t take_new = std::min(new_total_rows, max_new);
        const uint32_t keep_old = std::min(existing_rows, max_rows > take_new ? max_rows - take_new : 0u);
        if (keep_old == 0) {
            return {UserAnchorAction::Replace, "short_followup_replace", 0, std::min(new_total_rows, max_rows)};
        }
        return {UserAnchorAction::Merge, "short_followup_merge", keep_old, take_new};
    }
    return {UserAnchorAction::Replace, "new_user_task", 0, std::min(new_total_rows, max_rows)};
}

struct UserAnchorPrimaryMeta {
    uint32_t source_tokens = 0;
    uint32_t rows = 0;
    uint32_t eval_count = 0;
    uint64_t created_frontier = 0;
    bool from_fallback = false;
};

struct UserAnchorCandidateMeta {
    uint32_t source_tokens = 0;
    uint32_t rows = 0;
    uint32_t win_streak = 0;
    uint32_t lose_streak = 0;
    uint32_t eval_count = 0;
    uint64_t created_frontier = 0;
    uint64_t created_seq = 0;
};

struct UserAnchorSlotDecision {
    UserAnchorAction action = UserAnchorAction::Skip;
    const char* reason = "disabled";
    uint32_t keep_old_rows = 0;
    uint32_t take_new_rows = 0;
    uint32_t demote_old_rows = 0;
    int32_t settle_candidate_idx = -1;
    int32_t evict_candidate_idx = -1;
};

inline int32_t pick_worst_user_candidate(const std::vector<UserAnchorCandidateMeta>& candidates) noexcept {
    if (candidates.empty()) return -1;
    int32_t worst = 0;
    for (size_t i = 1; i < candidates.size(); ++i) {
        const auto& c = candidates[i];
        const auto& w = candidates[size_t(worst)];
        if (c.lose_streak != w.lose_streak) {
            if (c.lose_streak > w.lose_streak) worst = int32_t(i);
            continue;
        }
        if (c.win_streak != w.win_streak) {
            if (c.win_streak < w.win_streak) worst = int32_t(i);
            continue;
        }
        if (c.created_seq < w.created_seq) worst = int32_t(i);
    }
    return worst;
}

inline int32_t pick_settle_user_candidate(const std::vector<UserAnchorCandidateMeta>& candidates,
                                          uint32_t settle_wins) noexcept {
    if (candidates.empty() || settle_wins == 0) return -1;
    int32_t best = -1;
    for (size_t i = 0; i < candidates.size(); ++i) {
        const auto& c = candidates[i];
        if (c.win_streak < settle_wins || c.win_streak <= c.lose_streak) continue;
        if (best < 0) {
            best = int32_t(i);
            continue;
        }
        const auto& b = candidates[size_t(best)];
        if (c.win_streak != b.win_streak) {
            if (c.win_streak > b.win_streak) best = int32_t(i);
            continue;
        }
        if (c.lose_streak != b.lose_streak) {
            if (c.lose_streak < b.lose_streak) best = int32_t(i);
            continue;
        }
        if (c.eval_count != b.eval_count) {
            if (c.eval_count > b.eval_count) best = int32_t(i);
            continue;
        }
        if (c.created_seq > b.created_seq) best = int32_t(i);
    }
    return best;
}

inline bool is_primary_anchor_established(const ToolRefreshConfig& cfg,
                                          const UserAnchorPrimaryMeta& primary,
                                          uint64_t current_frontier) noexcept {
    if (primary.rows == 0) return false;
    if (cfg.user_short_keep_tokens > 0 && primary.source_tokens > 0 &&
        primary.source_tokens <= cfg.user_short_keep_tokens) {
        return false;
    }
    if (primary.from_fallback || primary.eval_count > 0) return true;
    const uint64_t advance = current_frontier >= primary.created_frontier
        ? (current_frontier - primary.created_frontier)
        : 0u;
    return cfg.user_warmup_protect_tokens > 0 && advance >= cfg.user_warmup_protect_tokens;
}

inline UserAnchorSlotDecision decide_user_anchor_slot_update(
    const ToolRefreshConfig& cfg,
    bool allow_anchor,
    uint32_t new_total_rows,
    uint64_t current_frontier,
    const UserAnchorPrimaryMeta& primary,
    const std::vector<UserAnchorCandidateMeta>& candidates) noexcept {
    UserAnchorSlotDecision d;
    if (!cfg.enabled()) {
        d.action = UserAnchorAction::Skip;
        d.reason = "disabled";
        d.keep_old_rows = primary.rows;
        return d;
    }
    if (!allow_anchor) {
        d.action = primary.rows > 0 ? UserAnchorAction::Keep : UserAnchorAction::Skip;
        d.reason = "synthetic_user_message";
        d.keep_old_rows = primary.rows;
        return d;
    }
    if (new_total_rows == 0) {
        d.action = primary.rows > 0 ? UserAnchorAction::Keep : UserAnchorAction::Skip;
        d.reason = "empty_query";
        d.keep_old_rows = primary.rows;
        return d;
    }
    const uint32_t max_rows = std::max<uint32_t>(1u, cfg.user_max_tokens);
    if (primary.rows == 0) {
        d.action = UserAnchorAction::Replace;
        d.reason = "initial_anchor";
        d.take_new_rows = std::min(new_total_rows, max_rows);
        return d;
    }
    const bool established = is_primary_anchor_established(cfg, primary, current_frontier);
    if (cfg.user_short_keep_tokens > 0 && new_total_rows <= cfg.user_short_keep_tokens) {
        d.action = UserAnchorAction::Keep;
        d.reason = "short_user_turn";
        d.keep_old_rows = primary.rows;
        return d;
    }
    if (cfg.user_replace_min_tokens > 0 && new_total_rows < cfg.user_replace_min_tokens) {
        if (!established && primary.source_tokens > 0 && primary.source_tokens <= cfg.user_short_keep_tokens) {
            d.action = UserAnchorAction::Replace;
            d.reason = "warmup_short_replace";
            d.take_new_rows = std::min(new_total_rows, max_rows);
            return d;
        }
        const uint32_t max_new = std::max<uint32_t>(1u, max_rows / 3);
        const uint32_t take_new = std::min(new_total_rows, max_new);
        const uint32_t keep_old = std::min(primary.rows, max_rows > take_new ? max_rows - take_new : 0u);
        if (keep_old == 0) {
            d.action = UserAnchorAction::Replace;
            d.reason = "short_followup_replace";
            d.take_new_rows = std::min(new_total_rows, max_rows);
            return d;
        }
        d.action = UserAnchorAction::Merge;
        d.reason = "short_followup_merge";
        d.keep_old_rows = keep_old;
        d.take_new_rows = take_new;
        return d;
    }
    // Substantial new user turn (>= user_replace_min_tokens).
    if (cfg.user_max_candidates == 0) {
        d.action = UserAnchorAction::Replace;
        d.reason = "new_user_task";
        d.take_new_rows = std::min(new_total_rows, max_rows);
        return d;
    }
    if (!established && primary.source_tokens < cfg.user_replace_min_tokens) {
        d.action = UserAnchorAction::Replace;
        d.reason = "warmup_short_replace";
        d.take_new_rows = std::min(new_total_rows, max_rows);
        return d;
    }
    const uint32_t cand_cap = std::min(max_rows, std::max<uint32_t>(1u, cfg.user_candidate_max_tokens));
    if (!established && primary.source_tokens > 0 &&
        uint64_t(new_total_rows) >= uint64_t(primary.source_tokens) * 2u &&
        new_total_rows >= max_rows) {
        d.action = UserAnchorAction::UpgradeDemote;
        d.reason = "warmup_scale_upgrade";
        d.take_new_rows = std::min(new_total_rows, max_rows);
        d.demote_old_rows = std::min(primary.rows, cand_cap);
        if (candidates.size() >= cfg.user_max_candidates) {
            d.evict_candidate_idx = pick_worst_user_candidate(candidates);
        }
        return d;
    }
    const uint32_t take_cand = std::min(new_total_rows, cand_cap);
    if (candidates.size() < cfg.user_max_candidates) {
        d.action = UserAnchorAction::StageCandidate;
        d.reason = "stage_candidate";
        d.keep_old_rows = primary.rows;
        d.take_new_rows = take_cand;
        return d;
    }
    const uint32_t settle_wins = std::min(
        std::max<uint32_t>(1u, cfg.user_settle_wins),
        std::max<uint32_t>(1u, cfg.user_promote_wins));
    const int32_t settle_idx = pick_settle_user_candidate(candidates, settle_wins);
    if (settle_idx >= 0) {
        d.action = UserAnchorAction::SettleAndStage;
        d.reason = "settle_candidate_and_stage";
        d.keep_old_rows = candidates[size_t(settle_idx)].rows;
        d.take_new_rows = take_cand;
        d.settle_candidate_idx = settle_idx;
        return d;
    }
    d.action = UserAnchorAction::StageCandidate;
    d.reason = "stage_candidate_evict";
    d.keep_old_rows = primary.rows;
    d.take_new_rows = take_cand;
    d.evict_candidate_idx = pick_worst_user_candidate(candidates);
    return d;
}

inline double masked_positive_cosine(const std::vector<double>& a,
                                     const std::vector<double>& b,
                                     const std::vector<uint8_t>& score_mask) noexcept {
    if (a.size() != b.size() || a.empty()) return 0.0;
    const bool use_mask = score_mask.size() == a.size();
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (use_mask && !score_mask[i]) continue;
        const double va = (std::isfinite(a[i]) && a[i] > 0.0) ? a[i] : 0.0;
        const double vb = (std::isfinite(b[i]) && b[i] > 0.0) ? b[i] : 0.0;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    if (na <= 0.0 || nb <= 0.0 || !std::isfinite(dot)) return 0.0;
    const double denom = std::sqrt(na) * std::sqrt(nb);
    if (denom <= 0.0 || !std::isfinite(denom)) return 0.0;
    return std::clamp(dot / denom, 0.0, 1.0);
}

inline bool has_masked_positive_mass(const std::vector<double>& v,
                                     const std::vector<uint8_t>& score_mask) noexcept {
    if (v.empty()) return false;
    const bool use_mask = score_mask.size() == v.size();
    for (size_t i = 0; i < v.size(); ++i) {
        if (use_mask && !score_mask[i]) continue;
        if (std::isfinite(v[i]) && v[i] > 0.0) return true;
    }
    return false;
}

struct UserAnchorEvalResult {
    std::vector<double> blended_user_scores;
    double align_primary = 0.0;
    std::vector<double> align_candidates;
    int32_t active_candidate_idx = -1;
    double candidate_weight = 0.0;
    bool evaluated = false;
    int32_t promote_idx = -1;
    int32_t fold_idx = -1;
    std::vector<uint32_t> expire_indices;
    std::vector<const char*> expire_reasons;
};

inline UserAnchorEvalResult evaluate_user_anchor_candidates(
    size_t page_count,
    const std::vector<uint8_t>& score_mask,
    const std::vector<double>& tool_raw,
    const std::vector<double>& primary_raw,
    const std::vector<std::vector<double>>& candidate_raws,
    std::vector<UserAnchorCandidateMeta>& candidates,
    const ToolRefreshConfig& cfg) {
    UserAnchorEvalResult res;
    if (page_count == 0 || primary_raw.size() != page_count) return res;

    const auto norm_primary = normalize_positive_scores(primary_raw);
    const auto has_mass = [](const std::vector<double>& v) -> bool {
        for (double x : v) {
            if (x > 0.0) return true;
        }
        return false;
    };
    const bool primary_has_mass = has_mass(norm_primary);
    if (candidates.empty() || candidate_raws.size() != candidates.size()) {
        res.blended_user_scores = norm_primary;
        return res;
    }

    res.align_candidates.assign(candidates.size(), 0.0);
    const double min_w = std::clamp(cfg.user_candidate_min_weight, 0.0, 0.5);
    const double max_w = std::clamp(cfg.user_candidate_max_weight, min_w, 0.95);
    const bool has_tool = tool_raw.size() == page_count && has_masked_positive_mass(tool_raw, score_mask);

    if (!has_tool) {
        // Without a tool_tail reference, blend conservatively with newest valid candidate and do not mutate streaks.
        int32_t newest = -1;
        for (size_t j = 0; j < candidates.size(); ++j) {
            if (candidate_raws[j].size() != page_count) continue;
            if (newest < 0 || candidates[j].created_seq > candidates[size_t(newest)].created_seq) {
                newest = int32_t(j);
            }
        }
        if (newest >= 0) {
            const auto norm_c = normalize_positive_scores(candidate_raws[size_t(newest)]);
            if (has_mass(norm_c)) {
                const double w_c = primary_has_mass ? std::min(0.25, max_w) : 1.0;
                res.active_candidate_idx = newest;
                res.candidate_weight = w_c;
                res.blended_user_scores.assign(page_count, 0.0);
                for (size_t i = 0; i < page_count; ++i) {
                    res.blended_user_scores[i] = (1.0 - w_c) * norm_primary[i] + w_c * norm_c[i];
                }
                return res;
            }
        }
        res.blended_user_scores = norm_primary;
        return res;
    }

    res.align_primary = masked_positive_cosine(tool_raw, primary_raw, score_mask);
    int32_t best_c = -1;
    bool any_cand_align = false;
    for (size_t j = 0; j < candidates.size(); ++j) {
        if (candidate_raws[j].size() != page_count) continue;
        const double ac = masked_positive_cosine(tool_raw, candidate_raws[j], score_mask);
        res.align_candidates[j] = ac;
        if (ac > 1e-6) any_cand_align = true;
        if (best_c < 0) {
            best_c = int32_t(j);
        } else {
            const double ab = res.align_candidates[size_t(best_c)];
            if (ac > ab + 1e-9 ||
                (std::abs(ac - ab) <= 1e-9 &&
                 (candidates[j].win_streak > candidates[size_t(best_c)].win_streak ||
                  (candidates[j].win_streak == candidates[size_t(best_c)].win_streak &&
                   candidates[j].created_seq > candidates[size_t(best_c)].created_seq)))) {
                best_c = int32_t(j);
            }
        }
    }

    // Blend primary with ONLY the best-aligned candidate so noisy candidates never dilute recall.
    res.blended_user_scores = norm_primary;
    if (best_c >= 0) {
        const auto norm_c = normalize_positive_scores(candidate_raws[size_t(best_c)]);
        if (has_mass(norm_c)) {
            const double ap = res.align_primary;
            const double ac = res.align_candidates[size_t(best_c)];
            double w_c = 0.0;
            if (!primary_has_mass) {
                w_c = 1.0;
            } else if (ac <= 1e-6 && ap > 1e-6) {
                w_c = 0.0;
            } else if (ap <= 1e-6 && ac > 1e-6) {
                w_c = max_w;
            } else if (ap + ac > 1e-9) {
                w_c = std::clamp(ac / (ap + ac), min_w, max_w);
            } else {
                w_c = std::min(0.25, max_w);
            }
            if (w_c > 0.0) {
                res.active_candidate_idx = best_c;
                res.candidate_weight = w_c;
                res.blended_user_scores.assign(page_count, 0.0);
                for (size_t i = 0; i < page_count; ++i) {
                    res.blended_user_scores[i] = (1.0 - w_c) * norm_primary[i] + w_c * norm_c[i];
                }
            }
        }
    }

    // Update symmetric hysteresis streaks only when at least one anchor aligns with tool_tail.
    if (res.align_primary <= 1e-6 && !any_cand_align) {
        return res;
    }
    res.evaluated = true;
    const double margin = std::max(1.0, cfg.user_align_margin);
    constexpr double kEps = 1e-4;
    for (size_t j = 0; j < candidates.size(); ++j) {
        if (candidate_raws[j].size() != page_count) continue;
        auto& meta = candidates[j];
        ++meta.eval_count;
        const double ac = res.align_candidates[j];
        const double ap = res.align_primary;
        if (ac > ap * margin && (ac - ap) > kEps) {
            ++meta.win_streak;
            meta.lose_streak = 0;
        } else if (ap > ac * margin && (ap - ac) > kEps) {
            ++meta.lose_streak;
            meta.win_streak = 0;
        }
    }

    // Promotion check (at most one winner per ToolRefresh).
    const uint32_t promote_wins = std::max<uint32_t>(1u, cfg.user_promote_wins);
    int32_t winner = -1;
    for (size_t j = 0; j < candidates.size(); ++j) {
        const auto& meta = candidates[j];
        if (meta.win_streak < promote_wins) continue;
        if (winner < 0) {
            winner = int32_t(j);
        } else {
            const double aj = res.align_candidates[j];
            const double aw = res.align_candidates[size_t(winner)];
            if (aj > aw + 1e-9 ||
                (std::abs(aj - aw) <= 1e-9 &&
                 (meta.win_streak > candidates[size_t(winner)].win_streak ||
                  (meta.win_streak == candidates[size_t(winner)].win_streak &&
                   meta.created_seq > candidates[size_t(winner)].created_seq)))) {
                winner = int32_t(j);
            }
        }
    }
    if (winner >= 0) {
        res.promote_idx = winner;
        return res;
    }

    // Expiration / high-alignment tie fold check.
    const uint32_t expire_losses = std::max<uint32_t>(1u, cfg.user_expire_losses);
    const uint32_t max_evals = std::max<uint32_t>(1u, cfg.user_candidate_max_evals);
    for (size_t j = 0; j < candidates.size(); ++j) {
        const auto& meta = candidates[j];
        if (meta.lose_streak >= expire_losses) {
            res.expire_indices.push_back(uint32_t(j));
            res.expire_reasons.push_back("candidate_lost");
        } else if (meta.eval_count >= max_evals) {
            const double ac = res.align_candidates[j];
            if (res.fold_idx < 0 && meta.lose_streak == 0 &&
                ac >= res.align_primary * 0.85 && ac > 0.05) {
                res.fold_idx = int32_t(j);
            } else {
                res.expire_indices.push_back(uint32_t(j));
                res.expire_reasons.push_back("candidate_max_evals");
            }
        }
    }
    return res;
}

struct TokenInterval {
    int64_t begin = 0;
    int64_t end = 0;
};

enum class PassiveCaptureRole : uint8_t {
    None = 0,
    UserTask = 1,
    ToolTail = 2,
    FallbackUserAnchor = 3,
    FallbackUserAnchorHead = 4,
    FallbackUserAnchorTail = 5,
};

struct PassiveCaptureSegment {
    int64_t begin = -1;
    int64_t end = -1;
    PassiveCaptureRole role = PassiveCaptureRole::None;
};

// The probe always scores the original tail. Replay only its requested suffix,
// reserving one more position for the last prompt token under the query cap.
inline int64_t tool_replay_checkpoint(const PassiveCaptureSegment& segment, int64_t prompt_end,
                                      uint32_t requested, uint32_t replay_limit) noexcept {
    if (!requested || segment.role != PassiveCaptureRole::ToolTail || segment.begin < 0 ||
        segment.end <= segment.begin || prompt_end <= 0 || segment.end != prompt_end - 1)
        return -1;
    const auto rows = std::min<int64_t>(requested, segment.end - segment.begin);
    return rows < replay_limit ? segment.end - rows : -1;
}

// Only the two Legacy execution optimizations default to automatic use.
// An explicit 1 still needs all the worker's eligibility checks. Preserve
// the old fail-closed behavior for empty and unrecognized values.
inline bool tool_optimization_allowed(const char* value) noexcept {
    return !value || std::strcmp(value, "1") == 0;
}

// Keep the larger of the configured device reserve and the transient buffer floor.
// Too little room simply leaves every expert read on the host mirror.
inline size_t tool_expert_reserve_bytes(int reserve_mib) noexcept {
    return size_t(std::max(640, reserve_mib)) << 20;
}

inline size_t tool_expert_scratch_bytes(size_t free_bytes, size_t reserve_bytes) noexcept {
    const size_t room = free_bytes > reserve_bytes ? free_bytes - reserve_bytes : 0;
    return room < (size_t(8) << 20) ? 0 : std::min(size_t(192) << 20, room);
}

// Keep the exact two logical appends. An eviction before the first
// append is fine (it leaves at least reserve rows). Never combine across
// an eviction that would occur only before the second append.
inline bool tool_pack_fits(uint64_t visible, uint64_t capacity, uint32_t reserve,
                           uint32_t first, uint32_t tail) noexcept {
    if (!first || !tail || visible > capacity || reserve > capacity ||
        first > reserve || tail > reserve - first) return false;
    const auto room = capacity - visible;
    return first > room || uint64_t(first) + tail <= room;
}

inline uint32_t effective_text_tokens_in_span(
    int64_t begin,
    int64_t end,
    const std::vector<TokenInterval>& avoid_intervals) {
    if (end <= begin) return 0u;
    if (avoid_intervals.empty()) return uint32_t(end - begin);
    std::vector<TokenInterval> clipped;
    clipped.reserve(avoid_intervals.size());
    for (const auto& iv : avoid_intervals) {
        const int64_t a = std::max(begin, iv.begin);
        const int64_t b = std::min(end, iv.end);
        if (b > a) clipped.push_back({a, b});
    }
    if (clipped.empty()) return uint32_t(end - begin);
    std::sort(clipped.begin(), clipped.end(), [](const TokenInterval& x, const TokenInterval& y) {
        return x.begin < y.begin || (x.begin == y.begin && x.end < y.end);
    });
    int64_t avoided = 0;
    int64_t cur_a = clipped[0].begin;
    int64_t cur_b = clipped[0].end;
    for (size_t i = 1; i < clipped.size(); ++i) {
        if (clipped[i].begin <= cur_b) {
            cur_b = std::max(cur_b, clipped[i].end);
        } else {
            avoided += (cur_b - cur_a);
            cur_a = clipped[i].begin;
            cur_b = clipped[i].end;
        }
    }
    avoided += (cur_b - cur_a);
    const int64_t rem = (end - begin) - avoided;
    return rem > 0 ? uint32_t(rem) : 0u;
}

struct FallbackUserAnchorPlanInput {
    bool has_query = false;
    bool tool_refresh_enabled = false;
    bool has_saved_user_query = false;
    int64_t resume = 0;
    int64_t prompt_len = 0;
    int64_t query_begin = -1;
    int64_t user_anchor_begin = -1;
    int64_t user_anchor_end = -1;
    std::vector<TokenInterval> user_anchor_spans;
    int64_t tool_tail_begin = -1;
    int64_t tool_tail_end = -1;
    uint32_t query_max_tokens = 512;
    uint32_t user_max_tokens = 64;
    uint32_t max_anchor_spans = 4;
    std::vector<TokenInterval> avoid_intervals;
};

struct FallbackUserAnchorPlan {
    std::vector<PassiveCaptureSegment> segments;
    bool skipped = false;
    const char* skip_reason = nullptr;
};

inline FallbackUserAnchorPlan plan_tool_turn_passive_captures(const FallbackUserAnchorPlanInput& in) {
    FallbackUserAnchorPlan plan;
    const int64_t max_end = std::max<int64_t>(0, in.prompt_len - 1);
    const bool has_tool_tail = !in.has_query &&
        in.tool_tail_begin >= 0 && in.tool_tail_end > in.tool_tail_begin && in.tool_tail_end <= max_end;
    const auto append_tool_tail = [&]() {
        if (has_tool_tail) {
            plan.segments.push_back({in.tool_tail_begin, in.tool_tail_end, PassiveCaptureRole::ToolTail});
        }
    };

    if (!in.tool_refresh_enabled || in.has_saved_user_query) {
        append_tool_tail();
        return plan;
    }

    std::vector<TokenInterval> raw_spans = in.user_anchor_spans;
    if (raw_spans.empty() && in.user_anchor_begin >= 0 && in.user_anchor_end > in.user_anchor_begin) {
        raw_spans.push_back({in.user_anchor_begin, in.user_anchor_end});
    }
    if (raw_spans.empty()) {
        append_tool_tail();
        return plan;
    }

    int64_t limit_end = max_end;
    if (in.has_query) {
        if (in.query_begin < 0) {
            append_tool_tail();
            return plan;
        }
        limit_end = std::min<int64_t>(max_end, in.query_begin);
    } else if (has_tool_tail) {
        limit_end = std::min<int64_t>(max_end, in.tool_tail_begin);
    }

    std::vector<TokenInterval> avoid;
    avoid.reserve(in.avoid_intervals.size());
    for (const auto& iv : in.avoid_intervals) {
        if (iv.end > iv.begin) avoid.push_back(iv);
    }
    std::sort(avoid.begin(), avoid.end(), [](const TokenInterval& x, const TokenInterval& y) {
        return x.begin < y.begin || (x.begin == y.begin && x.end < y.end);
    });

    std::sort(raw_spans.begin(), raw_spans.end(), [](const TokenInterval& x, const TokenInterval& y) {
        return x.begin < y.begin || (x.begin == y.begin && x.end < y.end);
    });

    const int64_t qmax = std::max<int64_t>(1, int64_t(in.query_max_tokens));
    const int64_t half = std::max<int64_t>(1, qmax / 2);
    const bool can_split = qmax >= 2 && in.user_max_tokens >= 2;
    const uint32_t max_spans = std::max<uint32_t>(1u, in.max_anchor_spans);

    int64_t floor_pos = in.resume;
    uint32_t planned_spans = 0;
    bool saw_valid_input = false;
    const char* last_skip_reason = nullptr;

    for (const auto& sp : raw_spans) {
        if (planned_spans >= max_spans) break;
        if (sp.begin < 0 || sp.end <= sp.begin || sp.begin >= in.prompt_len || sp.end > in.prompt_len) {
            continue;
        }
        saw_valid_input = true;
        if (sp.end <= in.resume) {
            last_skip_reason = "before_resume";
            continue;
        }

        const int64_t a = std::max<int64_t>(floor_pos, sp.begin);
        const int64_t b = std::min<int64_t>(sp.end, limit_end);
        if (a >= b) {
            if (in.has_query && sp.begin < max_end && a >= in.query_begin) {
                last_skip_reason = "overlapped_query";
            } else if (has_tool_tail && sp.begin < max_end && a >= in.tool_tail_begin) {
                last_skip_reason = "overlapped_tool_tail";
            } else {
                last_skip_reason = "empty_after_clip";
            }
            continue;
        }

        std::vector<TokenInterval> text_spans;
        int64_t cursor = a;
        for (const auto& av : avoid) {
            if (av.end <= cursor) continue;
            if (av.begin >= b) break;
            if (av.begin > cursor) {
                text_spans.push_back({cursor, std::min(av.begin, b)});
            }
            cursor = std::max(cursor, std::min(av.end, b));
            if (cursor >= b) break;
        }
        if (cursor < b) {
            text_spans.push_back({cursor, b});
        }
        if (text_spans.empty()) {
            last_skip_reason = "empty_after_image_clip";
            continue;
        }

        if (text_spans.size() == 1) {
            const auto& s0 = text_spans[0];
            const int64_t len = s0.end - s0.begin;
            if (len <= qmax || !can_split) {
                plan.segments.push_back({s0.begin, std::min(s0.end, s0.begin + qmax), PassiveCaptureRole::FallbackUserAnchor});
            } else {
                plan.segments.push_back({s0.begin, s0.begin + half, PassiveCaptureRole::FallbackUserAnchorHead});
                plan.segments.push_back({s0.end - half, s0.end, PassiveCaptureRole::FallbackUserAnchorTail});
            }
        } else {
            const auto& first_span = text_spans.front();
            const auto& last_span = text_spans.back();
            const int64_t head_end = std::min(first_span.end, first_span.begin + (can_split ? half : qmax));
            if (can_split) {
                const int64_t tail_begin = std::max(last_span.begin, last_span.end - half);
                plan.segments.push_back({first_span.begin, head_end, PassiveCaptureRole::FallbackUserAnchorHead});
                plan.segments.push_back({tail_begin, last_span.end, PassiveCaptureRole::FallbackUserAnchorTail});
            } else {
                plan.segments.push_back({first_span.begin, head_end, PassiveCaptureRole::FallbackUserAnchor});
            }
        }
        floor_pos = plan.segments.back().end;
        ++planned_spans;
    }

    if (planned_spans == 0 && saw_valid_input && last_skip_reason) {
        plan.skipped = true;
        plan.skip_reason = last_skip_reason;
    }
    append_tool_tail();
    return plan;
}

struct FallbackAnchorRowBudget {
    uint32_t head_target = 0;
    uint32_t tail_target = 0;
};

inline FallbackAnchorRowBudget fallback_head_tail_row_budget(
    uint32_t user_max_tokens,
    uint32_t head_captured_rows = 0) noexcept {
    const uint32_t max_rows = std::max<uint32_t>(1u, user_max_tokens);
    const uint32_t head_target = std::max<uint32_t>(1u, max_rows / 2u);
    const uint32_t used_head = std::min(head_captured_rows, max_rows);
    const uint32_t tail_target = max_rows > used_head ? (max_rows - used_head) : 0u;
    return {head_target, tail_target};
}

inline std::vector<float> concat_layer_query_rows(
    uint32_t layers,
    uint32_t width,
    const float* first_data, uint32_t first_rows, const std::vector<uint32_t>& first_idx,
    const float* second_data, uint32_t second_rows, const std::vector<uint32_t>& second_idx) {
    const uint32_t kept = first_data ? uint32_t(first_idx.size()) : 0u;
    const uint32_t added = second_data ? uint32_t(second_idx.size()) : 0u;
    const uint32_t total = kept + added;
    std::vector<float> out(size_t(layers) * size_t(total) * size_t(width), 0.0f);
    if (layers == 0 || width == 0 || total == 0) return out;
    for (uint32_t layer = 0; layer < layers; ++layer) {
        float* dst_layer = out.data() + size_t(layer) * size_t(total) * size_t(width);
        if (kept > 0) {
            const float* src1 = first_data + size_t(layer) * size_t(first_rows) * size_t(width);
            for (uint32_t k = 0; k < kept; ++k) {
                std::memcpy(dst_layer + size_t(k) * size_t(width),
                            src1 + size_t(first_idx[k]) * size_t(width),
                            size_t(width) * sizeof(float));
            }
        }
        if (added > 0) {
            const float* src2 = second_data + size_t(layer) * size_t(second_rows) * size_t(width);
            for (uint32_t k = 0; k < added; ++k) {
                std::memcpy(dst_layer + size_t(kept + k) * size_t(width),
                            src2 + size_t(second_idx[k]) * size_t(width),
                            size_t(width) * sizeof(float));
            }
        }
    }
    return out;
}

} // namespace kvmem
