#include "kvmem/tool_refresh_policy.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

bool approx(double a, double b, double eps = 1e-9) {
    return std::abs(a - b) <= eps;
}

void test_mode_parsing() {
    check(kvmem::parse_tool_refresh_mode(nullptr) == kvmem::ToolRefreshMode::Off, "null mode");
    check(kvmem::parse_tool_refresh_mode("") == kvmem::ToolRefreshMode::Off, "empty mode");
    check(kvmem::parse_tool_refresh_mode("0") == kvmem::ToolRefreshMode::Off, "0 mode");
    check(kvmem::parse_tool_refresh_mode("off") == kvmem::ToolRefreshMode::Off, "off mode");
    check(kvmem::parse_tool_refresh_mode("prefill") == kvmem::ToolRefreshMode::Prefill, "prefill mode");
    check(kvmem::parse_tool_refresh_mode("PREFILL") == kvmem::ToolRefreshMode::Prefill, "PREFILL mode");
    check(kvmem::parse_tool_refresh_mode("1") == kvmem::ToolRefreshMode::Prefill, "1 mode");
    check(kvmem::parse_tool_refresh_mode("full") == kvmem::ToolRefreshMode::Full, "full mode");
    check(kvmem::parse_tool_refresh_mode("2") == kvmem::ToolRefreshMode::Full, "2 mode");
    check(kvmem::parse_tool_refresh_mode("arm2") == kvmem::ToolRefreshMode::Full, "arm2 mode");
    check(std::string(kvmem::tool_refresh_mode_name(kvmem::ToolRefreshMode::Off)) == "off", "name off");
    check(std::string(kvmem::tool_refresh_mode_name(kvmem::ToolRefreshMode::Prefill)) == "prefill", "name prefill");
    check(std::string(kvmem::tool_refresh_mode_name(kvmem::ToolRefreshMode::Full)) == "full", "name full");
}

void test_trigger_gating() {
    kvmem::ToolRefreshConfig cfg;
    cfg.mode = kvmem::ToolRefreshMode::Off;
    kvmem::ToolRefreshTriggerInput in;
    in.has_query = false;
    in.complete_prefix = false;
    in.frontier = 50000;
    in.last_recall_frontier = 20000;
    in.new_input_tokens = 2000;
    check(!kvmem::should_trigger_tool_refresh(cfg, in).trigger, "off must not trigger");

    cfg.mode = kvmem::ToolRefreshMode::Prefill;
    cfg.stride_tokens = 1024;
    cfg.input_trigger_tokens = 512;
    cfg.max_skip_turns = 2;
    in.has_query = true;
    check(!kvmem::should_trigger_tool_refresh(cfg, in).trigger, "user query must not trigger tool refresh");

    in.has_query = false;
    in.complete_prefix = true;
    check(!kvmem::should_trigger_tool_refresh(cfg, in).trigger, "complete prefix must not trigger");

    in.complete_prefix = false;
    in.frontier = 40500;
    in.last_recall_frontier = 40000; // delta=500 < 1024
    in.new_input_tokens = 30;        // < 512
    in.skipped_turns = 1;            // < 2
    auto d = kvmem::should_trigger_tool_refresh(cfg, in);
    check(!d.trigger && std::string(d.reason) == "gated", "small delta must be gated");

    in.skipped_turns = 2;
    d = kvmem::should_trigger_tool_refresh(cfg, in);
    check(d.trigger && std::string(d.reason) == "max_skip", "max_skip must trigger");

    in.skipped_turns = 0;
    in.new_input_tokens = 512;
    d = kvmem::should_trigger_tool_refresh(cfg, in);
    check(d.trigger && std::string(d.reason) == "input_delta", "input_delta must trigger");

    in.new_input_tokens = 25;
    in.frontier = 41024;
    d = kvmem::should_trigger_tool_refresh(cfg, in);
    check(d.trigger && std::string(d.reason) == "stride", "stride must trigger");
}

void test_score_blending_and_short_tool_downweight() {
    kvmem::ToolRefreshConfig cfg;
    cfg.mode = kvmem::ToolRefreshMode::Full;
    cfg.weight_tool = 0.50;
    cfg.weight_user = 0.25;
    cfg.weight_asst = 0.25;
    cfg.short_tool_threshold = 64;

    // Different unnormalized raw scales (e.g., 256 rows vs 128 rows vs 32 rows)
    // must normalize to sum=1.0 before weighting.
    const std::vector<double> tool_raw = {0.0, 200.0, 56.0, 0.0};
    const std::vector<double> user_raw = {128.0, 0.0, 0.0, 0.0};
    const std::vector<double> asst_raw = {0.0, 0.0, 0.0, 32.0};

    // Long tool output (>= 64 rows): exact 0.50 / 0.25 / 0.25 weights.
    const auto long_res = kvmem::blend_tool_refresh_scores(
        4, tool_raw, 256, user_raw, 128, asst_raw, 32, cfg);
    check(long_res.has_signal, "long blend has signal");
    check(approx(long_res.eff_tool, 0.50), "long eff_tool");
    check(approx(long_res.eff_user, 0.25), "long eff_user");
    check(approx(long_res.eff_asst, 0.25), "long eff_asst");
    check(approx(long_res.scores[0], 0.25), "user page score");
    check(approx(long_res.scores[1], 0.50 * (200.0 / 256.0)), "tool page 1 score");
    check(approx(long_res.scores[3], 0.25), "asst page score");

    // Ultra-short tool output ("File created successfully", 16 rows < 64):
    // tool weight scales down by 16/64 = 0.25 => raw weights (0.125, 0.25, 0.25)
    // => renormalized (0.20, 0.40, 0.40).
    const auto short_res = kvmem::blend_tool_refresh_scores(
        4, tool_raw, 16, user_raw, 128, asst_raw, 32, cfg);
    check(short_res.has_signal, "short blend has signal");
    check(approx(short_res.eff_tool, 0.20), "short eff_tool downweighted");
    check(approx(short_res.eff_user, 0.40), "short eff_user boosted");
    check(approx(short_res.eff_asst, 0.40), "short eff_asst boosted");
    check(short_res.scores[0] > short_res.scores[1], "user+asst outrank noisy short tool");

    // Prefill-only mode must ignore assistant signal even if passed.
    cfg.mode = kvmem::ToolRefreshMode::Prefill;
    const auto prefill_res = kvmem::blend_tool_refresh_scores(
        4, tool_raw, 256, user_raw, 128, asst_raw, 32, cfg);
    check(approx(prefill_res.eff_asst, 0.0), "prefill ignores asst");
    check(approx(prefill_res.eff_tool, 2.0 / 3.0), "prefill tool renorm");
    check(approx(prefill_res.eff_user, 1.0 / 3.0), "prefill user renorm");
    check(approx(prefill_res.scores[3], 0.0), "prefill asst page zero");

    // Zero tool rows (e.g. 1-token continuation): falls back cleanly to user + asst.
    cfg.mode = kvmem::ToolRefreshMode::Full;
    const auto no_tool = kvmem::blend_tool_refresh_scores(
        4, {}, 0, user_raw, 128, asst_raw, 32, cfg);
    check(no_tool.has_signal, "no_tool still has signal");
    check(approx(no_tool.eff_tool, 0.0), "no_tool eff_tool=0");
    check(approx(no_tool.eff_user, 0.50), "no_tool eff_user=0.5");
    check(approx(no_tool.eff_asst, 0.50), "no_tool eff_asst=0.5");
}

void test_diff_and_subsample() {
    const std::vector<uint64_t> cur = {0, 1, 2, 10, 11, 20};
    const std::vector<uint64_t> prop = {0, 1, 5, 6, 10, 20, 21};
    const auto diff = kvmem::diff_working_set(cur, prop);
    check(diff.swapped_in == 3, "swapped_in must be 3 (5,6,21)");
    check(diff.swapped_out == 2, "swapped_out must be 2 (2,11)");

    const auto same = kvmem::diff_working_set(cur, cur);
    check(same.swapped_in == 0 && same.swapped_out == 0, "identical sets have 0 swaps");

    const auto idx_small = kvmem::subsample_row_indices(10, 128);
    check(idx_small.size() == 10 && idx_small.front() == 0 && idx_small.back() == 9, "small passthrough");

    const auto idx_sub = kvmem::subsample_row_indices(512, 128);
    check(idx_sub.size() == 128 && idx_sub.front() == 0 && idx_sub.back() == 511, "subsampled bounds");
    for (size_t i = 1; i < idx_sub.size(); ++i) {
        check(idx_sub[i] > idx_sub[i - 1], "strictly increasing subsample indices");
    }
}

} // namespace

int main() {
    test_mode_parsing();
    test_trigger_gating();
    test_score_blending_and_short_tool_downweight();
    test_diff_and_subsample();
    std::cout << "tool_refresh_policy_test: ok\n";
    return 0;
}
