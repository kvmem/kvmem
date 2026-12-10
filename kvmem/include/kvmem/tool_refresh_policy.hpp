#pragma once

#include <algorithm>
#include <cmath>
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

struct ToolRefreshConfig {
    ToolRefreshMode mode = ToolRefreshMode::Prefill;
    uint32_t stride_tokens = 256;
    uint32_t input_trigger_tokens = 24;
    uint32_t max_skip_turns = 1;
    uint32_t tail_max_tokens = 96;
    uint32_t user_max_tokens = 64;
    uint32_t user_short_keep_tokens = 8;
    uint32_t user_replace_min_tokens = 24;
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
};

inline const char* user_anchor_action_name(UserAnchorAction action) noexcept {
    switch (action) {
    case UserAnchorAction::Keep: return "keep";
    case UserAnchorAction::Merge: return "merge";
    case UserAnchorAction::Replace: return "replace";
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

} // namespace kvmem
