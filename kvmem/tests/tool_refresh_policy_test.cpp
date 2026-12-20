#include "kvmem/tool_refresh_policy.hpp"
#include "kvmem/query_policy.hpp"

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

void test_tool_replay_checkpoint() {
    using kvmem::PassiveCaptureRole;
    using kvmem::PassiveCaptureSegment;
    using kvmem::tool_replay_checkpoint;
    const PassiveCaptureSegment tail{16946, 17042, PassiveCaptureRole::ToolTail};
    check(kvmem::default_tool_replay_tokens == 96, "default tool replay");
    check(tool_replay_checkpoint(tail, 17043, kvmem::default_tool_replay_tokens, 2048) == 16946,
          "page-unaligned tail covers both mentions");
    check(tool_replay_checkpoint(tail, 17043, 32, 2048) == 17010, "shorter suffix within the original probe");
    check(tool_replay_checkpoint(tail, 17043, 256, 2048) == 16946, "cannot replay before capture");
    check(tool_replay_checkpoint(tail, 17043, 0, 2048) == -1, "disabled");
    check(tool_replay_checkpoint(tail, 17043, 96, 96) == -1, "reserve the last token");
    check(tool_replay_checkpoint(tail, 17043, 96, 97) == 16946, "exact replay limit");
    check(tool_replay_checkpoint(tail, 17044, 96, 2048) == -1, "not at prompt end");
    check(tool_replay_checkpoint({15, 16, PassiveCaptureRole::ToolTail}, 17, 96, 2048) == 15, "short tail");
    check(tool_replay_checkpoint({15, 16, PassiveCaptureRole::UserTask}, 17, 96, 2048) == -1, "user task");
    check(tool_replay_checkpoint({}, 17, 96, 2048) == -1, "no captured tail");
}

void test_tool_optimization_defaults() {
    using kvmem::tool_optimization_allowed;
    check(tool_optimization_allowed(nullptr), "unset permits eligible tool reads");
    check(tool_optimization_allowed("1"), "explicit opt-in");
    for (const char* value : {"0", "", "false", "true", "01", "1 ", "2"})
        check(!tool_optimization_allowed(value), "explicit opt-out or invalid override");

    using kvmem::tool_expert_reserve_bytes;
    using kvmem::tool_expert_scratch_bytes;
    constexpr size_t mib = 1u << 20;
    const auto reserve = tool_expert_reserve_bytes(0);
    check(reserve == 640 * mib, "keep device headroom");
    check(tool_expert_reserve_bytes(1024) == 1024 * mib, "larger user reserve");
    check(!tool_expert_scratch_bytes(0, reserve), "no unsigned underflow");
    check(!tool_expert_scratch_bytes(reserve, reserve), "no spare memory");
    check(!tool_expert_scratch_bytes(reserve + 8 * mib - 1, reserve), "host mirror below minimum");
    check(tool_expert_scratch_bytes(reserve + 8 * mib, reserve) == 8 * mib, "exact minimum");
    check(tool_expert_scratch_bytes(reserve + 132 * mib, reserve) == 132 * mib, "partial cache");
    check(tool_expert_scratch_bytes(reserve + 256 * mib, reserve) == 192 * mib, "bounded cache");
}

void test_tool_pack_fits() {
    using kvmem::tool_pack_fits;
    check(tool_pack_fits(2048,3072,1024,923,96), "one resident span");
    check(tool_pack_fits(2053,3072,1024,923,96), "exact fit");
    check(!tool_pack_fits(2054,3072,1024,923,96), "tail needs its own eviction");
    check(!tool_pack_fits(2149,3072,1024,923,96), "first ends at capacity");
    check(tool_pack_fits(2150,3072,1024,923,96), "pressure before first pack");
    check(!tool_pack_fits(3000,3072,1024,1024,96), "never borrow additional reserve");
    check(!tool_pack_fits(0,3072,1024,0,96) && !tool_pack_fits(0,3072,1024,96,0), "empty pack");
    check(!tool_pack_fits(0,UINT64_MAX,UINT32_MAX,UINT32_MAX,1), "safe addition");
    for (uint32_t v = 0; v <= 3072; ++v) {
        for (auto first : {32u, 923u, 928u, 1019u, 1024u}) {
            const auto before = v + first > 3072 ? 2048u : v;
            check(tool_pack_fits(v,3072,1024,first,96) ==
                  (first+96<=1024 && before+first+96<=3072), "no intermediate pressure");
        }
    }
}

void test_tool_replay_recent() {
    using namespace kvmem;
    using Pages = std::vector<uint64_t>;
    const auto count = [](uint32_t n) { return n / 32 + (n % 32 != 0); };
    const auto required = [&](uint32_t begin, uint32_t end, uint32_t recent) {
        const auto r = tool_replay_recent_pages(count(begin), count(end), recent);
        const auto ids = query_prefix_required(begin, 32, 1, r, {17});
        return Pages(ids.begin(), ids.end());
    };
    constexpr uint32_t begin = 97 * 32, end = 100 * 32;
    const auto keep = required(begin, end, 8);
    check(keep == Pages{0,17,92,93,94,95,96}, "same Recent start after rewind");
    for (uint32_t missing = 0; missing <= 3; ++missing) {
        Pages selected{0,17,36};
        for (auto id = 89 + missing; id < 100; ++id) selected.push_back(id);
        check(!tool_replay_gap(selected, keep, 97, 100), "older Recent slots are optional");
        const auto old = required(begin, begin, 8);
        check(bool(tool_replay_gap(selected, old, 97, 100)) == (missing != 0), "original gap reproduced");
        Pages view(selected.begin(), std::lower_bound(selected.begin(), selected.end(), 97));
        for (auto id : keep) check(std::binary_search(view.begin(), view.end(), id), "protected prefix");
        for (uint32_t id = 97; id < 100; ++id) view.push_back(id);
        check(view == selected, "append restores exactly the selected view");
        for (uint32_t id : {0,17,92,96,97,99}) {
            auto broken = selected;
            broken.erase(std::lower_bound(broken.begin(), broken.end(), id));
            const auto gap = tool_replay_gap(broken, keep, 97, 100);
            check(gap && std::string(gap) == (id < 97 ? "prefix_gap" : "suffix_gap"), "real hole rejected");
        }
    }
    check(required(16946,17042,8) == Pages{0,17,525,526,527,528,529}, "unaligned 96-token rewind");
    check(required(3103,3105,2) == Pages{0,17,96}, "two tokens crossing page boundary");
    check(required(3102,3103,2) == Pages{0,17,95,96}, "within one page");
    check(required(begin,end,2) == Pages{0,17}, "suffix longer than Recent");
    check(required(begin-1,end,2) == Pages{0,17,96}, "partial append page survives zero Recent");
    const auto hole = tool_replay_gap({0,17,97,98,99}, {0,17,96}, 96, 100);
    check(hole && std::string(hole) == "suffix_gap", "shared partial page is checked first");
    // The final prompt token needs a fourth append page. MTP may need a fifth.
    const auto plan = [&](uint32_t capacity, uint32_t workspace) {
        return query_replay_plan({begin,end}, begin, end+1, 97, 32, 61, capacity, workspace);
    };
    check(!plan(64,0).admitted && plan(65,0).admitted, "reserve final prompt page");
    check(!plan(65,32).admitted && plan(66,32).admitted, "reserve MTP workspace");
    check(required(0,1,8).empty(), "empty prefix");
    check(tool_replay_recent_pages(UINT32_MAX-3,UINT32_MAX,8) == 5, "safe at page count limit");
    // Independent oracle: clip end protection at the actual checkpoint,
    // keeping its unfinished page even when it predates the fixed boundary.
    for (uint32_t b = 0; b < 130; ++b) for (uint32_t e = b; e <= 195; ++e)
        for (uint32_t recent : {0u,1u,3u,8u}) {
            Pages expected;
            for (uint32_t id = 0; id < count(b); ++id)
                if (id == 0 || id + recent >= count(e) || (b % 32 && id == b / 32))
                    expected.push_back(id);
            check(required(b,e,recent) == expected, "fixed protection intersection");
        }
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

void test_user_anchor_update_policy() {
    kvmem::ToolRefreshConfig cfg;
    cfg.mode = kvmem::ToolRefreshMode::Off;
    auto d = kvmem::decide_user_anchor_update(cfg, true, 64, 0);
    check(d.action == kvmem::UserAnchorAction::Skip && std::string(d.reason) == "disabled", "off skips anchor");

    cfg.mode = kvmem::ToolRefreshMode::Prefill;
    cfg.user_max_tokens = 64;
    cfg.user_short_keep_tokens = 8;
    cfg.user_replace_min_tokens = 24;

    // Synthetic notification (e.g. <task-notification> 219 tokens) must never overwrite existing anchor,
    // and must not seed an empty anchor either.
    d = kvmem::decide_user_anchor_update(cfg, false, 219, 64);
    check(d.action == kvmem::UserAnchorAction::Keep && d.keep_old_rows == 64 && d.take_new_rows == 0 &&
          std::string(d.reason) == "synthetic_user_message", "synthetic keeps existing anchor");
    d = kvmem::decide_user_anchor_update(cfg, false, 219, 0);
    check(d.action == kvmem::UserAnchorAction::Skip && d.keep_old_rows == 0 && d.take_new_rows == 0 &&
          std::string(d.reason) == "synthetic_user_message", "synthetic skips empty anchor");

    // Initial real user turn always seeds anchor even if short.
    d = kvmem::decide_user_anchor_update(cfg, true, 4, 0);
    check(d.action == kvmem::UserAnchorAction::Replace && d.take_new_rows == 4 &&
          std::string(d.reason) == "initial_anchor", "initial short real user seeds anchor");

    // Ultra-short confirmations ("继续", "ok", 1..8 tokens) preserve existing anchor intact.
    for (uint32_t n : {1u, 4u, 8u}) {
        d = kvmem::decide_user_anchor_update(cfg, true, n, 64);
        check(d.action == kvmem::UserAnchorAction::Keep && d.keep_old_rows == 64 && d.take_new_rows == 0 &&
              std::string(d.reason) == "short_user_turn", "short confirmation keeps existing anchor");
    }

    // Short follow-ups (9..23 tokens) merge with existing anchor, keeping >= 67% of original rows.
    d = kvmem::decide_user_anchor_update(cfg, true, 16, 64);
    check(d.action == kvmem::UserAnchorAction::Merge && d.keep_old_rows == 48 && d.take_new_rows == 16 &&
          std::string(d.reason) == "short_followup_merge", "short follow-up merges 48+16");
    d = kvmem::decide_user_anchor_update(cfg, true, 23, 64);
    check(d.action == kvmem::UserAnchorAction::Merge && d.take_new_rows == 21 && d.keep_old_rows == 43 &&
          d.keep_old_rows + d.take_new_rows == 64, "short follow-up caps new share to <= 1/3");

    // Substantial new user task (>= 24 tokens) replaces anchor cleanly.
    d = kvmem::decide_user_anchor_update(cfg, true, 24, 64);
    check(d.action == kvmem::UserAnchorAction::Replace && d.take_new_rows == 24 &&
          std::string(d.reason) == "new_user_task", "substantial task replaces anchor");
    d = kvmem::decide_user_anchor_update(cfg, true, 512, 64);
    check(d.action == kvmem::UserAnchorAction::Replace && d.take_new_rows == 64 &&
          std::string(d.reason) == "new_user_task", "long task caps to user_max_tokens");

    // Empty query never wipes existing anchor.
    d = kvmem::decide_user_anchor_update(cfg, true, 0, 64);
    check(d.action == kvmem::UserAnchorAction::Keep && d.keep_old_rows == 64, "empty query keeps anchor");
}

void test_fallback_user_anchor_planning_and_head_tail_merge() {
    // 1. Long compacted summary (e.g. 3500 tokens > query_max_tokens=512) during cold prefill
    //    with ToolTail planned -> splits into ordered, non-overlapping Head(256) -> Tail(256) -> ToolTail(96).
    kvmem::FallbackUserAnchorPlanInput in;
    in.has_query = false;
    in.tool_refresh_enabled = true;
    in.has_saved_user_query = false;
    in.resume = 0;
    in.prompt_len = 5000;
    in.user_anchor_begin = 120;
    in.user_anchor_end = 3620; // 3500 tokens
    in.tool_tail_begin = 4903;
    in.tool_tail_end = 4999;   // 96 tokens
    in.query_max_tokens = 512;
    in.user_max_tokens = 64;

    auto plan = kvmem::plan_tool_turn_passive_captures(in);
    check(!plan.skipped && plan.segments.size() == 3, "long summary must emit 3 segments (Head, Tail, ToolTail)");
    check(plan.segments[0].role == kvmem::PassiveCaptureRole::FallbackUserAnchorHead &&
          plan.segments[0].begin == 120 && plan.segments[0].end == 376,
          "head segment must be [120, 376) (256 tokens)");
    check(plan.segments[1].role == kvmem::PassiveCaptureRole::FallbackUserAnchorTail &&
          plan.segments[1].begin == 3364 && plan.segments[1].end == 3620,
          "tail segment must be [3364, 3620) (256 tokens)");
    check(plan.segments[2].role == kvmem::PassiveCaptureRole::ToolTail &&
          plan.segments[2].begin == 4903 && plan.segments[2].end == 4999,
          "tool tail segment must stay intact at [4903, 4999)");
    for (size_t i = 1; i < plan.segments.size(); ++i) {
        check(plan.segments[i - 1].begin < plan.segments[i - 1].end &&
              plan.segments[i - 1].end <= plan.segments[i].begin,
              "passive capture segments must be strictly ordered and non-overlapping");
    }

    // Verify Head(256) + Tail(256) subsampling and explicit concatenation produces 32 + 32 = 64 rows
    // with Head rows preserved verbatim (never overwritten by user_replace_min=24) and Tail rows appended.
    const uint32_t layers = 2, width = 4, seg_rows = 256;
    std::vector<float> head_src(size_t(layers) * seg_rows * width);
    std::vector<float> tail_src(size_t(layers) * seg_rows * width);
    for (uint32_t l = 0; l < layers; ++l) {
        for (uint32_t r = 0; r < seg_rows; ++r) {
            for (uint32_t w = 0; w < width; ++w) {
                head_src[(size_t(l) * seg_rows + r) * width + w] = float(1000 * (l + 1) + r);
                tail_src[(size_t(l) * seg_rows + r) * width + w] = float(2000 * (l + 1) + r);
            }
        }
    }
    const auto b_head = kvmem::fallback_head_tail_row_budget(64, 0);
    check(b_head.head_target == 32, "head target must be 32");
    const auto head_idx = kvmem::subsample_row_indices(seg_rows, b_head.head_target);
    check(head_idx.size() == 32 && head_idx.front() == 0 && head_idx.back() == 255, "head subsample 32 rows");
    const auto head_staged = kvmem::concat_layer_query_rows(
        layers, width, nullptr, 0, {}, head_src.data(), seg_rows, head_idx);

    const auto b_tail = kvmem::fallback_head_tail_row_budget(64, uint32_t(head_idx.size()));
    check(b_tail.tail_target == 32, "tail target must be remaining 32 rows");
    const auto tail_idx = kvmem::subsample_row_indices(seg_rows, b_tail.tail_target);
    check(tail_idx.size() == 32 && tail_idx.front() == 0 && tail_idx.back() == 255, "tail subsample 32 rows");
    std::vector<uint32_t> keep_all_head(head_idx.size());
    for (uint32_t i = 0; i < head_idx.size(); ++i) keep_all_head[i] = i;
    const auto merged = kvmem::concat_layer_query_rows(
        layers, width,
        head_staged.data(), uint32_t(head_idx.size()), keep_all_head,
        tail_src.data(), seg_rows, tail_idx);
    check(merged.size() == size_t(layers) * 64 * width, "merged tensor must have 64 rows per layer");
    for (uint32_t l = 0; l < layers; ++l) {
        // First 32 rows must come from head_src (values in [1000*(l+1), 1000*(l+1)+255]).
        check(approx(merged[(size_t(l) * 64 + 0) * width], float(1000 * (l + 1) + 0)), "head row 0 preserved");
        check(approx(merged[(size_t(l) * 64 + 31) * width], float(1000 * (l + 1) + 255)), "head row 31 preserved");
        // Next 32 rows must come from tail_src (values in [2000*(l+1), 2000*(l+1)+255]).
        check(approx(merged[(size_t(l) * 64 + 32) * width], float(2000 * (l + 1) + 0)), "tail row 0 appended");
        check(approx(merged[(size_t(l) * 64 + 63) * width], float(2000 * (l + 1) + 255)), "tail row 31 appended");
    }

    // 2. Short/medium anchor (<= query_max_tokens=512) uses a single FallbackUserAnchor segment.
    auto short_in = in;
    short_in.user_anchor_begin = 100;
    short_in.user_anchor_end = 612; // exact 512 tokens
    plan = kvmem::plan_tool_turn_passive_captures(short_in);
    check(!plan.skipped && plan.segments.size() == 2, "512-token anchor must be single segment + ToolTail");
    check(plan.segments[0].role == kvmem::PassiveCaptureRole::FallbackUserAnchor &&
          plan.segments[0].begin == 100 && plan.segments[0].end == 612,
          "single fallback segment bounds");
    check(plan.segments[1].role == kvmem::PassiveCaptureRole::ToolTail, "second segment is ToolTail");

    // 3. Existing saved_user_query_ ignores fallback completely (zero overwrite, zero cross-session pollution).
    auto existing_in = in;
    existing_in.has_saved_user_query = true;
    plan = kvmem::plan_tool_turn_passive_captures(existing_in);
    check(!plan.skipped && plan.segments.size() == 1 &&
          plan.segments[0].role == kvmem::PassiveCaptureRole::ToolTail,
          "existing saved_user_query must ignore fallback and keep only ToolTail");

    // 4. user_anchor_end <= resume skips with reason=before_resume.
    auto before_in = in;
    before_in.resume = 4000;
    plan = kvmem::plan_tool_turn_passive_captures(before_in);
    check(plan.skipped && std::string(plan.skip_reason) == "before_resume", "anchor before resume must skip");
    check(plan.segments.size() == 1 && plan.segments[0].role == kvmem::PassiveCaptureRole::ToolTail,
          "before_resume skip still keeps ToolTail");

    // 5. Overlap with ToolTail clips user_anchor cleanly so segments never overlap.
    auto overlap_in = in;
    overlap_in.user_anchor_begin = 4600;
    overlap_in.user_anchor_end = 4950;
    overlap_in.tool_tail_begin = 4903;
    overlap_in.tool_tail_end = 4999;
    plan = kvmem::plan_tool_turn_passive_captures(overlap_in);
    check(!plan.skipped && plan.segments.size() == 2, "clipped overlap keeps anchor + ToolTail");
    check(plan.segments[0].role == kvmem::PassiveCaptureRole::FallbackUserAnchor &&
          plan.segments[0].begin == 4600 && plan.segments[0].end == 4903,
          "anchor end must clip at tool_tail_begin");
    check(plan.segments[1].begin == 4903 && plan.segments[1].end == 4999, "ToolTail preserved");

    // 6. Image intervals inside or bordering user_anchor are strictly avoided.
    auto img_in = in;
    img_in.user_anchor_begin = 100;
    img_in.user_anchor_end = 1500;
    img_in.avoid_intervals = {{80, 150}, {400, 600}, {1450, 1520}};
    plan = kvmem::plan_tool_turn_passive_captures(img_in);
    check(!plan.skipped && plan.segments.size() == 3, "image-avoiding long anchor emits Head, Tail, ToolTail");
    check(plan.segments[0].role == kvmem::PassiveCaptureRole::FallbackUserAnchorHead &&
          plan.segments[0].begin == 150 && plan.segments[0].end == 400,
          "head avoids leading/interior images");
    check(plan.segments[1].role == kvmem::PassiveCaptureRole::FallbackUserAnchorTail &&
          plan.segments[1].begin == 1194 && plan.segments[1].end == 1450,
          "tail avoids trailing image");

    // 7. Complete prefix (no ToolTail planned) still captures fallback user anchor so later turns have it.
    auto no_tool_in = in;
    no_tool_in.tool_tail_begin = -1;
    no_tool_in.tool_tail_end = -1;
    plan = kvmem::plan_tool_turn_passive_captures(no_tool_in);
    check(!plan.skipped && plan.segments.size() == 2 &&
          plan.segments[0].role == kvmem::PassiveCaptureRole::FallbackUserAnchorHead &&
          plan.segments[1].role == kvmem::PassiveCaptureRole::FallbackUserAnchorTail,
          "complete-prefix cold prefill still captures fallback Head+Tail");

    // 8. Cold rebuild with has_query == true (trailing synthetic/short/unknown user turn)
    //    must still capture prior user_anchor_spans strictly before query_begin, supporting multiple spans.
    kvmem::FallbackUserAnchorPlanInput q_in;
    q_in.has_query = true;
    q_in.tool_refresh_enabled = true;
    q_in.has_saved_user_query = false;
    q_in.resume = 0;
    q_in.prompt_len = 5000;
    q_in.query_begin = 4900;
    q_in.query_max_tokens = 512;
    q_in.user_max_tokens = 64;
    q_in.max_anchor_spans = 4;
    q_in.user_anchor_spans = {{100, 1400}, {1800, 2100}, {4850, 4960}};
    plan = kvmem::plan_tool_turn_passive_captures(q_in);
    check(!plan.skipped && plan.segments.size() == 4,
          "has_query cold rebuild emits Head+Tail for long summary + 2 single segments");
    check(plan.segments[0].role == kvmem::PassiveCaptureRole::FallbackUserAnchorHead &&
          plan.segments[0].begin == 100 && plan.segments[0].end == 356, "first span head");
    check(plan.segments[1].role == kvmem::PassiveCaptureRole::FallbackUserAnchorTail &&
          plan.segments[1].begin == 1144 && plan.segments[1].end == 1400, "first span tail");
    check(plan.segments[2].role == kvmem::PassiveCaptureRole::FallbackUserAnchor &&
          plan.segments[2].begin == 1800 && plan.segments[2].end == 2100, "second span single");
    check(plan.segments[3].role == kvmem::PassiveCaptureRole::FallbackUserAnchor &&
          plan.segments[3].begin == 4850 && plan.segments[3].end == 4900,
          "third span clips strictly at query_begin");
    for (size_t i = 0; i < plan.segments.size(); ++i) {
        check(plan.segments[i].end <= q_in.query_begin, "all fallback segments end <= query_begin");
        if (i > 0) {
            check(plan.segments[i - 1].end <= plan.segments[i].begin, "multi-anchor segments stay non-overlapping");
        }
    }

    // Existing saved_user_query skips all fallback spans even when has_query == true.
    auto q_existing = q_in;
    q_existing.has_saved_user_query = true;
    plan = kvmem::plan_tool_turn_passive_captures(q_existing);
    check(!plan.skipped && plan.segments.empty(), "has_query with existing primary skips fallback completely");

    // Span starting at/after query_begin skips with overlapped_query.
    auto q_overlap = q_in;
    q_overlap.user_anchor_spans = {{4900, 4950}};
    plan = kvmem::plan_tool_turn_passive_captures(q_overlap);
    check(plan.skipped && std::string(plan.skip_reason) == "overlapped_query" && plan.segments.empty(),
          "span overlapping query_begin reports overlapped_query");

    // Effective text tokens helper strips embedded/overlapping image intervals accurately.
    check(kvmem::effective_text_tokens_in_span(100, 364, {{104, 360}}) == 8u,
          "8 text tokens + 256 embedded image tokens must yield 8 effective text tokens");
    check(kvmem::effective_text_tokens_in_span(100, 200, {{80, 120}, {110, 150}, {190, 220}}) == 40u,
          "overlapping image intervals deduplicate cleanly");
}

void test_multi_candidate_user_anchor_slot_policy() {
    kvmem::ToolRefreshConfig cfg;
    cfg.mode = kvmem::ToolRefreshMode::Prefill;
    cfg.user_max_tokens = 64;
    cfg.user_short_keep_tokens = 8;
    cfg.user_replace_min_tokens = 24;
    cfg.user_max_candidates = 2;
    cfg.user_candidate_max_tokens = 32;
    cfg.user_promote_wins = 3;
    cfg.user_settle_wins = 2;
    cfg.user_expire_losses = 3;
    cfg.user_candidate_max_evals = 10;
    cfg.user_warmup_protect_tokens = 1024;

    kvmem::UserAnchorPrimaryMeta empty_p;
    std::vector<kvmem::UserAnchorCandidateMeta> empty_c;

    // 1. Initial greeting ("你好", 3 tok) seeds unestablished primary; substantial task replaces it immediately.
    auto d = kvmem::decide_user_anchor_slot_update(cfg, true, 3, 20, empty_p, empty_c);
    check(d.action == kvmem::UserAnchorAction::Replace && std::string(d.reason) == "initial_anchor" &&
          d.take_new_rows == 3, "greeting seeds initial primary");
    kvmem::UserAnchorPrimaryMeta greeting_p{3, 3, 0, 20, false};
    d = kvmem::decide_user_anchor_slot_update(cfg, true, 16, 60, greeting_p, empty_c);
    check(d.action == kvmem::UserAnchorAction::Replace && std::string(d.reason) == "warmup_short_replace" &&
          d.take_new_rows == 16, "medium task replaces unestablished ultra-short greeting");
    d = kvmem::decide_user_anchor_slot_update(cfg, true, 120, 80, greeting_p, empty_c);
    check(d.action == kvmem::UserAnchorAction::Replace && std::string(d.reason) == "warmup_short_replace" &&
          d.take_new_rows == 64, "large task replaces unestablished greeting");

    // 2. Warmup file analysis (40 tok, unestablished, frontier advance < 1024) followed by 300-tok formal task
    //    upgrades formal task to primary and demotes warmup into candidate pool.
    kvmem::UserAnchorPrimaryMeta warmup_p{40, 40, 0, 200, false};
    d = kvmem::decide_user_anchor_slot_update(cfg, true, 300, 500, warmup_p, empty_c);
    check(d.action == kvmem::UserAnchorAction::UpgradeDemote && std::string(d.reason) == "warmup_scale_upgrade" &&
          d.take_new_rows == 64 && d.demote_old_rows == 32 && d.evict_candidate_idx == -1,
          "large formal task upgrades over unestablished warmup and demotes warmup");

    // Same-size new task after warmup enters candidate pool (does not discard warmup prematurely).
    d = kvmem::decide_user_anchor_slot_update(cfg, true, 48, 500, warmup_p, empty_c);
    check(d.action == kvmem::UserAnchorAction::StageCandidate && std::string(d.reason) == "stage_candidate" &&
          d.keep_old_rows == 40 && d.take_new_rows == 32 && d.evict_candidate_idx == -1,
          "same-size task stages as candidate");

    // 3. Once primary is established (eval_count > 0 or frontier_advance >= 1024 or from_fallback),
    //    even a 2x+ larger unrecognized message CANNOT overwrite primary directly -> enters candidate pool.
    kvmem::UserAnchorPrimaryMeta est_eval_p{40, 40, 1, 200, false};
    d = kvmem::decide_user_anchor_slot_update(cfg, true, 230, 500, est_eval_p, empty_c);
    check(d.action == kvmem::UserAnchorAction::StageCandidate && std::string(d.reason) == "stage_candidate" &&
          d.take_new_rows == 32, "established primary (eval_count>0) protects against 230-tok stray notification");

    kvmem::UserAnchorPrimaryMeta est_adv_p{40, 40, 0, 200, false};
    d = kvmem::decide_user_anchor_slot_update(cfg, true, 230, 1400, est_adv_p, empty_c);
    check(d.action == kvmem::UserAnchorAction::StageCandidate && std::string(d.reason) == "stage_candidate",
          "established primary (frontier advance >= 1024) protects against stray notification");

    kvmem::UserAnchorPrimaryMeta fallback_p{40, 40, 0, 200, true};
    d = kvmem::decide_user_anchor_slot_update(cfg, true, 230, 260, fallback_p, empty_c);
    check(d.action == kvmem::UserAnchorAction::StageCandidate && std::string(d.reason) == "stage_candidate",
          "fallback compacted anchor is immediately established");

    // 4. Candidate pool capacity = 2: 2nd challenger fits without evicting 1st candidate.
    std::vector<kvmem::UserAnchorCandidateMeta> one_c = {
        {120, 32, 1, 0, 1, 600, 1},
    };
    d = kvmem::decide_user_anchor_slot_update(cfg, true, 200, 900, est_eval_p, one_c);
    check(d.action == kvmem::UserAnchorAction::StageCandidate && std::string(d.reason) == "stage_candidate" &&
          d.evict_candidate_idx == -1, "2nd challenger uses 2nd candidate slot without evicting 1st");

    // 5. Pool full (2 candidates): if candidate[0] only has 1 win (e.g. single-turn read_file),
    //    do NOT settle; evict worst candidate (highest lose_streak / lowest win_streak / oldest).
    std::vector<kvmem::UserAnchorCandidateMeta> full_no_settle = {
        {120, 32, 1, 0, 1, 600, 1},
        {90, 32, 0, 2, 2, 700, 2},
    };
    d = kvmem::decide_user_anchor_slot_update(cfg, true, 80, 1000, est_eval_p, full_no_settle);
    check(d.action == kvmem::UserAnchorAction::StageCandidate && std::string(d.reason) == "stage_candidate_evict" &&
          d.evict_candidate_idx == 1, "full pool without 2-win candidate evicts worst losing candidate");

    // 6. Pool full with 2-win candidate (win_streak >= user_settle_wins=2): SettleAndStage promotes it to primary!
    std::vector<kvmem::UserAnchorCandidateMeta> full_settle = {
        {120, 32, 2, 0, 2, 600, 1},
        {90, 32, 0, 1, 1, 700, 2},
    };
    d = kvmem::decide_user_anchor_slot_update(cfg, true, 80, 1000, est_eval_p, full_settle);
    check(d.action == kvmem::UserAnchorAction::SettleAndStage &&
          std::string(d.reason) == "settle_candidate_and_stage" &&
          d.settle_candidate_idx == 0 && d.take_new_rows == 32,
          "full pool settles 2-win candidate into primary instead of evicting it");

    // 7. Ablation knob user_max_candidates = 0 degrades cleanly to legacy single-slot Replace.
    auto legacy_cfg = cfg;
    legacy_cfg.user_max_candidates = 0;
    d = kvmem::decide_user_anchor_slot_update(legacy_cfg, true, 48, 2000, est_eval_p, empty_c);
    check(d.action == kvmem::UserAnchorAction::Replace && std::string(d.reason) == "new_user_task" &&
          d.take_new_rows == 48, "user_max_candidates=0 preserves legacy single-slot Replace");

    // Default config exposes 3 candidate slots (total 4 slots: 1 primary + 3 candidates).
    {
        kvmem::ToolRefreshConfig default_cfg;
        check(default_cfg.user_max_candidates == 3, "default user_max_candidates must be 3");
    }

    // Ultra-short primary (<= user_short_keep_tokens, e.g. 8-token ViewImage wrapper) must NEVER lock as
    // established even after eval_count > 0 or from_fallback=true, so a substantial task can immediately replace it.
    {
        kvmem::UserAnchorPrimaryMeta short_eval_p{8, 8, 2, 200, false};
        check(!kvmem::is_primary_anchor_established(cfg, short_eval_p, 5000),
              "8-token primary stays unestablished even with eval_count>0 and large frontier advance");
        auto sd = kvmem::decide_user_anchor_slot_update(cfg, true, 120, 5000, short_eval_p, empty_c);
        check(sd.action == kvmem::UserAnchorAction::Replace && std::string(sd.reason) == "warmup_short_replace" &&
              sd.take_new_rows == 64, "substantial task replaces 8-token primary even after eval_count>0");

        kvmem::UserAnchorPrimaryMeta short_fb_p{4, 4, 0, 200, true};
        check(!kvmem::is_primary_anchor_established(cfg, short_fb_p, 250),
              "ultra-short fallback primary stays unestablished");
        sd = kvmem::decide_user_anchor_slot_update(cfg, true, 16, 250, short_fb_p, empty_c);
        check(sd.action == kvmem::UserAnchorAction::Replace && std::string(sd.reason) == "warmup_short_replace",
              "medium task replaces ultra-short fallback primary");
    }

    // Custom user_max_candidates = 3 allows staging 3rd candidate without eviction.
    auto three_cfg = cfg;
    three_cfg.user_max_candidates = 3;
    d = kvmem::decide_user_anchor_slot_update(three_cfg, true, 80, 1000, est_eval_p, full_no_settle);
    check(d.action == kvmem::UserAnchorAction::StageCandidate && std::string(d.reason) == "stage_candidate" &&
          d.evict_candidate_idx == -1, "user_max_candidates=3 admits 3rd candidate without eviction");
}

void test_candidate_evaluation_hysteresis_promote_expire_and_fold() {
    kvmem::ToolRefreshConfig cfg;
    cfg.mode = kvmem::ToolRefreshMode::Prefill;
    cfg.user_max_candidates = 2;
    cfg.user_promote_wins = 3;
    cfg.user_expire_losses = 3;
    cfg.user_candidate_max_evals = 6;
    cfg.user_align_margin = 1.15;
    cfg.user_candidate_min_weight = 0.15;
    cfg.user_candidate_max_weight = 0.75;

    // 6 pages: page 0 is sink (mask=0), pages 1..4 are evictable history (mask=1), page 5 is recent (mask=0).
    const std::vector<uint8_t> mask = {0, 1, 1, 1, 1, 0};

    // A. Noise candidate (zero overlap with tool_tail on evictable pages, even with high score on recent page 5!)
    //    must get weight 0.0 and expire after 3 losses.
    {
        const std::vector<double> tool = {50.0, 10.0, 8.0, 0.0, 0.0, 99.0};
        const std::vector<double> primary = {1.0, 10.0, 8.0, 0.0, 0.0, 0.0};
        const std::vector<double> noise = {1.0, 0.0, 0.0, 0.0, 10.0, 99.0}; // huge score on masked-out recent page 5
        std::vector<kvmem::UserAnchorCandidateMeta> cands = {{200, 32, 0, 0, 0, 1000, 1}};
        for (int round = 1; round <= 3; ++round) {
            auto r = kvmem::evaluate_user_anchor_candidates(6, mask, tool, primary, {noise}, cands, cfg);
            check(r.evaluated, "noise round evaluated");
            check(approx(r.align_primary, 1.0, 1e-6), "primary aligns with tool on evictable pages");
            check(approx(r.align_candidates[0], 0.0, 1e-6), "noise alignment ignores masked recent page");
            check(r.active_candidate_idx == -1 && approx(r.candidate_weight, 0.0), "zero-align noise gets 0 weight");
            check(r.promote_idx == -1, "noise never promotes");
            if (round < 3) {
                check(r.expire_indices.empty() && cands[0].lose_streak == uint32_t(round), "noise lose_streak increments");
            } else {
                check(r.expire_indices.size() == 1 && r.expire_indices[0] == 0 &&
                      std::string(r.expire_reasons[0]) == "candidate_lost",
                      "noise expires on 3rd consecutive loss");
            }
        }
    }

    // B. Single-turn read_file blip (1 win for notification, then 3 wins for primary) resets win_streak and expires!
    {
        const std::vector<double> tool_read_out = {0.0, 0.0, 0.0, 9.0, 1.0, 0.0};
        const std::vector<double> tool_main = {0.0, 9.0, 1.0, 0.0, 0.0, 0.0};
        const std::vector<double> primary = {0.0, 9.0, 1.0, 0.0, 0.0, 0.0};
        const std::vector<double> notif = {0.0, 0.0, 0.0, 9.0, 1.0, 0.0};
        std::vector<kvmem::UserAnchorCandidateMeta> cands = {{230, 32, 0, 0, 0, 1000, 1}};
        auto r1 = kvmem::evaluate_user_anchor_candidates(6, mask, tool_read_out, primary, {notif}, cands, cfg);
        check(r1.evaluated && cands[0].win_streak == 1 && cands[0].lose_streak == 0 && r1.promote_idx == -1,
              "single read_file turn gives only 1 win");
        for (int round = 1; round <= 3; ++round) {
            auto r = kvmem::evaluate_user_anchor_candidates(6, mask, tool_main, primary, {notif}, cands, cfg);
            check(cands[0].win_streak == 0 && cands[0].lose_streak == uint32_t(round), "returning to main resets win_streak");
            if (round == 3) {
                check(r.expire_indices.size() == 1 && r.expire_indices[0] == 0, "blip notification expires after 3 losses");
            }
        }
    }

    // C. Real new task in cand[0] + stray noise in cand[1]:
    //    Only cand[0] blends into user_scores (up to max_weight=0.75), promotes on 3rd win; noise cand[1] does not dilute.
    {
        const std::vector<double> tool_new = {0.0, 0.0, 0.0, 10.0, 4.0, 0.0};
        const std::vector<double> primary_old = {0.0, 10.0, 2.0, 0.0, 0.0, 0.0};
        const std::vector<double> cand_real = {0.0, 0.0, 0.0, 10.0, 4.0, 0.0};
        const std::vector<double> cand_noise = {0.0, 0.0, 10.0, 0.0, 0.0, 0.0};
        std::vector<kvmem::UserAnchorCandidateMeta> cands = {
            {150, 32, 0, 0, 0, 1000, 1},
            {200, 32, 0, 0, 0, 1100, 2},
        };
        for (int round = 1; round <= 3; ++round) {
            auto r = kvmem::evaluate_user_anchor_candidates(
                6, mask, tool_new, primary_old, {cand_real, cand_noise}, cands, cfg);
            check(r.evaluated && r.active_candidate_idx == 0 && approx(r.candidate_weight, 0.75),
                  "best-aligned cand[0] gets max adaptive weight 0.75");
            check(r.blended_user_scores[3] > r.blended_user_scores[1],
                  "blended user scores immediately favor new task pages");
            if (round < 3) {
                check(r.promote_idx == -1 && cands[0].win_streak == uint32_t(round), "cand[0] accumulates wins");
            } else {
                check(r.promote_idx == 0, "cand[0] promotes on 3rd consecutive win");
            }
        }
    }

    // D. High-alignment persistent tie hits user_candidate_max_evals -> fold_idx triggers cleanly.
    {
        const std::vector<double> tool_shared = {0.0, 8.0, 6.0, 0.0, 0.0, 0.0};
        const std::vector<double> primary = {0.0, 8.0, 6.0, 0.0, 0.0, 0.0};
        const std::vector<double> tie_cand = {0.0, 7.5, 6.5, 0.0, 0.0, 0.0};
        std::vector<kvmem::UserAnchorCandidateMeta> cands = {{80, 32, 0, 0, 0, 1000, 1}};
        for (uint32_t round = 1; round <= cfg.user_candidate_max_evals; ++round) {
            auto r = kvmem::evaluate_user_anchor_candidates(6, mask, tool_shared, primary, {tie_cand}, cands, cfg);
            check(r.promote_idx == -1 && r.expire_indices.empty(), "high-alignment tie neither promotes nor loses");
            if (round < cfg.user_candidate_max_evals) {
                check(r.fold_idx == -1, "tie waits until max_evals before folding");
            } else {
                check(r.fold_idx == 0, "persistent high-alignment tie folds into primary at max_evals");
            }
        }
    }

    // E. Missing tool_raw never mutates candidate streaks.
    {
        const std::vector<double> primary = {0.0, 8.0, 2.0, 0.0, 0.0, 0.0};
        const std::vector<double> cand = {0.0, 0.0, 0.0, 8.0, 2.0, 0.0};
        std::vector<kvmem::UserAnchorCandidateMeta> cands = {{80, 32, 1, 0, 1, 1000, 1}};
        auto r = kvmem::evaluate_user_anchor_candidates(6, mask, {}, primary, {cand}, cands, cfg);
        check(!r.evaluated && cands[0].win_streak == 1 && cands[0].eval_count == 1 &&
              r.promote_idx == -1 && r.expire_indices.empty(),
              "empty tool_tail preserves streaks without blind transitions");
    }
}

} // namespace

int main() {
    test_tool_replay_checkpoint();
    test_tool_replay_recent();
    test_tool_optimization_defaults();
    test_tool_pack_fits();
    test_mode_parsing();
    test_trigger_gating();
    test_score_blending_and_short_tool_downweight();
    test_diff_and_subsample();
    test_user_anchor_update_policy();
    test_fallback_user_anchor_planning_and_head_tail_merge();
    test_multi_candidate_user_anchor_slot_policy();
    test_candidate_evaluation_hysteresis_promote_expire_and_fold();
    std::cout << "tool_refresh_policy_test: ok\n";
    return 0;
}
