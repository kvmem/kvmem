#include "kvmem-chat-sampling.h"
#include "kvmem-spec.h"
#include "kvmem/thinking_budget.hpp"
#include "kvmem/reasoning_loop.hpp"
#include "reasoning-budget.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

static llama_token forced_token(llama_sampler * sampler) {
    llama_token_data data[] = {{10, 1, 0}, {11, 1, 0}, {12, 1, 0}, {13, 1, 0}, {20, 1, 0}};
    llama_token_data_array cur{data, 5, -1, false};
    llama_sampler_apply(sampler, &cur);
    llama_token result = -1;
    int n = 0;
    for (const auto & x : data) if (std::isfinite(x.logit)) { result = x.id; ++n; }
    return n == 1 ? result : -1;
}

static void test_prefill_and_rollback() {
    for (int budget : {0, 1, 128}) {
        auto * sampler = common_reasoning_budget_init(nullptr, {{10}}, {{11, 12}}, {13, 11, 12}, budget);
        common_reasoning_budget_accept_prefill(sampler, 10);
        // Template whitespace and assistant continuation may exhaust the budget.
        // They must not consume any of the forced output, even if its message matches.
        for (int i = 0; i < budget + 3; ++i) common_reasoning_budget_accept_prefill(sampler, 13);
        CHECK(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_FORCING);
        CHECK(forced_token(sampler) == 13);
        auto * checkpoint = llama_sampler_clone(sampler);
        // Only generated, accepted tokens advance the forced sequence.
        llama_sampler_accept(sampler, 13);
        CHECK(forced_token(sampler) == 11);
        auto * rejected = llama_sampler_clone(sampler);
        llama_sampler_accept(rejected, 11);
        llama_sampler_accept(rejected, 12);
        CHECK(common_reasoning_budget_get_state(rejected) == REASONING_BUDGET_DONE);
        CHECK(forced_token(sampler) == 11);
        CHECK(forced_token(checkpoint) == 13);
        llama_sampler_free(rejected);
        llama_sampler_free(sampler);
        sampler = checkpoint;
        for (llama_token t : {13, 11, 12}) {
            CHECK(forced_token(sampler) == t);
            llama_sampler_accept(sampler, t);
        }
        CHECK(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_DONE);
        CHECK(forced_token(sampler) == -1);
        llama_sampler_free(sampler);

        // An already closed thinking block in the prompt needs no forced output.
        sampler = common_reasoning_budget_init(nullptr, {{10}}, {{11, 12}}, {11, 12}, budget);
        for (llama_token t : {10, 20, 11, 12, 20}) common_reasoning_budget_accept_prefill(sampler, t);
        CHECK(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_DONE);
        CHECK(forced_token(sampler) == -1);
        llama_sampler_free(sampler);
    }
    auto * sampler = common_reasoning_budget_init(nullptr, {{10}}, {{11}}, {11}, 128);
    common_reasoning_budget_accept_prefill(sampler, 10);
    common_reasoning_budget_accept_prefill(sampler, 20); // existing template prefix consumes one
    for (int i = 0; i < 126; ++i) {
        CHECK(forced_token(sampler) == -1);
        llama_sampler_accept(sampler, 20);
    }
    CHECK(forced_token(sampler) == -1);
    llama_sampler_accept(sampler, 20);
    CHECK(forced_token(sampler) == 11);
    llama_sampler_free(sampler);
}

static void test_request_validation() {
    using json = nlohmann::json;
    std::string err;
    for (const char * key : {"reasoning_budget_tokens", "thinking_budget_tokens"}) {
        for (int value : {0, 1, 128, INT_MAX}) {
            int budget = 4096;
            CHECK(kvmem_chat_reasoning_budget_override({{key, value}}, budget, err));
            CHECK(budget == value);
        }
        for (const json value : {json(-1), json(nullptr)}) {
            int budget = 4096;
            CHECK(kvmem_chat_reasoning_budget_override({{key, value}}, budget, err));
            CHECK(budget == 4096);
        }
        for (const json value : {json("128"), json(1.5), json(true), json(-2),
                                json(uint64_t(INT_MAX) + 1), json(UINT64_MAX)}) {
            int budget = 4096;
            CHECK(!kvmem_chat_reasoning_budget_override({{key, value}}, budget, err));
            CHECK(budget == 4096 && !err.empty());
        }
    }
    int budget = 4096;
    CHECK(kvmem_chat_reasoning_budget_override(json::object(), budget, err) && budget == 4096);
    CHECK(kvmem_chat_reasoning_budget_override({{"reasoning_budget_tokens", 1}, {"thinking_budget_tokens", 128}}, budget, err));
    CHECK(budget == 1); // canonical field takes precedence
    common_params_sampling sp;
    sp.reasoning_budget_tokens = 0;
    CHECK(!kvmem_chat_reasoning_budget_supported(sp, true, err));
    CHECK(kvmem_chat_reasoning_budget_supported(sp, false, err));
    sp.reasoning_budget_start = {10}; sp.reasoning_budget_end = {{11}}; sp.reasoning_budget_forced = {11};
    CHECK(kvmem_chat_reasoning_budget_supported(sp, true, err));

    // Per-request kvmem.reasoning_loop_guard override (default OFF unless enabled).
    for (bool initial : {false, true}) {
        bool enabled = initial;
        err.clear();
        CHECK(kvmem_chat_reasoning_loop_guard_override(json::object(), enabled, err) && enabled == initial);
        CHECK(kvmem_chat_reasoning_loop_guard_override({{"reasoning_loop_guard", nullptr}}, enabled, err) && enabled == initial);
        CHECK(kvmem_chat_reasoning_loop_guard_override({{"reasoning_loop_guard", true}}, enabled, err) && enabled);
        CHECK(kvmem_chat_reasoning_loop_guard_override({{"reasoning_loop_guard", false}}, enabled, err) && !enabled);
        for (const json bad : {json(1), json(0), json("true"), json::array(), json::object()}) {
            bool keep = initial;
            err.clear();
            CHECK(!kvmem_chat_reasoning_loop_guard_override({{"reasoning_loop_guard", bad}}, keep, err));
            CHECK(keep == initial && !err.empty());
        }
    }
}

static void test_transition_forced_sequence_and_total_budget() {
    // Multi-token forced transition sequence where end_tag (11) occurs BEFORE
    // the next-channel header tokens (14, 15, 16) — e.g. "<|eom|><|start|>assistant to=user<|message|>".
    // Must emit EVERY token in forced_tokens, never short-circuiting on token 11!
    auto * sampler = common_reasoning_budget_init(nullptr, {{10}}, {{11}}, {11, 14, 15, 16}, 2);
    llama_sampler_accept(sampler, 10); // start thinking
    llama_sampler_accept(sampler, 20); // token 1
    llama_sampler_accept(sampler, 20); // token 2 -> budget exhausted -> FORCING
    CHECK(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_FORCING);

    for (llama_token expected : {11, 14, 15, 16}) {
        // Check that only expected is unmasked (use a wide candidate set containing 11,14,15,16,20).
        llama_token_data data[] = {{10, 1, 0}, {11, 1, 0}, {14, 1, 0}, {15, 1, 0}, {16, 1, 0}, {20, 1, 0}};
        llama_token_data_array cur{data, 6, -1, false};
        llama_sampler_apply(sampler, &cur);
        llama_token got = -1;
        int n = 0;
        for (const auto & x : data) if (std::isfinite(x.logit)) { got = x.id; ++n; }
        CHECK(n == 1 && got == expected);
        llama_sampler_accept(sampler, expected);
    }
    CHECK(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_DONE);

    // Re-opening thinking after total budget exhaustion must immediately force closure
    // (must NOT reset remaining = budget and grant another 2 tokens!).
    llama_sampler_accept(sampler, 10);
    CHECK(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_FORCING);
    llama_sampler_free(sampler);

    // Manual force (loop breaker) must exhaust remaining budget so re-arm cannot loop again.
    sampler = common_reasoning_budget_init(nullptr, {{10}}, {{11}}, {11, 14}, 500);
    llama_sampler_accept(sampler, 10);
    llama_sampler_accept(sampler, 20);
    CHECK(common_reasoning_budget_force(sampler));
    CHECK(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_FORCING);
    llama_sampler_accept(sampler, 11);
    CHECK(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_FORCING);
    llama_sampler_accept(sampler, 14);
    CHECK(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_DONE);
    llama_sampler_accept(sampler, 10);
    CHECK(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_FORCING);
    llama_sampler_free(sampler);
}

static void test_effective_budget_and_loop_detector() {
    // 1. Auto answer-reserve contract across max_tokens scales.
    CHECK(kvmem::resolve_effective_thinking_budget(0, 900, 6, 512) == 0);
    CHECK(kvmem::resolve_effective_thinking_budget(-1, 900, 6, 512) == 594);   // reserves 300 for answer
    CHECK(kvmem::resolve_effective_thinking_budget(16384, 900, 6, 512) == 594); // clamps huge console default
    CHECK(kvmem::resolve_effective_thinking_budget(100, 900, 6, 512) == 100);   // honors smaller explicit budget
    CHECK(kvmem::resolve_effective_thinking_budget(-1, 120, 6, 512) == 54);    // reserves 60 for short JSON
    CHECK(kvmem::resolve_effective_thinking_budget(-1, 90, 6, 512) == 39);     // reserves 45 for tiny JSON
    CHECK(kvmem::resolve_effective_thinking_budget(-1, 4096, 6, 512) == 3578); // reserves 512 cap
    CHECK(kvmem::resolve_effective_thinking_budget(-1, 16, 1, 512) == -1);     // skips tiny 16-token probe
    CHECK(kvmem::resolve_effective_thinking_budget(-1, 900, 6, 0) == -1);      // opt-out disables auto-reserve

    // 2. Bounded O(1) conservative periodic-tail loop detector.
    static_assert(sizeof(kvmem::ReasoningLoopDetector) <= 4096,
                  "ReasoningLoopDetector must remain fixed-size O(1) memory");
    CHECK(kvmem::ReasoningLoopDetector::kTailBufferCapacity == 512);
    CHECK(kvmem::ReasoningLoopDetector::kTailMinTokens == 256);
    CHECK(kvmem::ReasoningLoopDetector::kTailMaxPeriod == 128);
    CHECK(kvmem::ReasoningLoopDetector::kTailMinCycles == 4);

    // 2a. Negative cases: long verbatim prompt quotes (translation/code review),
    // repeated 116-token passages with interleaved analysis, and structured tables
    // must NEVER trigger false positives.
    {
        kvmem::ReasoningLoopDetector det;
        // 4096-token verbatim prompt quote (unique tokens).
        for (int32_t i = 0; i < 4096; ++i) {
            CHECK(!det.push(10000 + i));
        }
        CHECK(!det.triggered() && det.thinking_tokens() == 4096);

        // 3x repeated 116-token passage interleaved with 76-token unique analysis.
        det.reset_thinking();
        CHECK(det.thinking_tokens() == 0 && !det.triggered());
        for (int rep = 0; rep < 3; ++rep) {
            for (int32_t i = 0; i < 116; ++i) CHECK(!det.push(2000 + i));
            for (int32_t i = 0; i < 76; ++i) CHECK(!det.push(3000 + rep * 1000 + i));
        }
        CHECK(!det.triggered());

        // Structured table / JSON list with repeated boilerplate & incrementing IDs.
        det.reset_thinking();
        for (int32_t row = 0; row < 40; ++row) {
            for (int32_t tok : {501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514}) {
                CHECK(!det.push(tok));
            }
            CHECK(!det.push(90000 + row)); // unique row identifier
        }
        CHECK(!det.triggered());

        // Exact repetition with period > kTailMaxPeriod (p = 129) must NOT trigger.
        det.reset_thinking();
        for (int rep = 0; rep < 5; ++rep) {
            for (int32_t i = 0; i < 129; ++i) CHECK(!det.push(4000 + i));
        }
        CHECK(!det.triggered());
    }

    // 2b. Positive cases across periods 1, 2, 6, 16, 64, 128: must NOT fire before
    // span = max(256, 4 * p), and MUST fire cleanly at the first check interval >= span.
    for (std::size_t p : {std::size_t(1), std::size_t(2), std::size_t(6),
                          std::size_t(16), std::size_t(64), std::size_t(128)}) {
        kvmem::ReasoningLoopDetector det;
        const std::size_t span = std::max(kvmem::ReasoningLoopDetector::kTailMinTokens,
                                          p * kvmem::ReasoningLoopDetector::kTailMinCycles);
        const std::size_t expected_fire =
            ((span + kvmem::ReasoningLoopDetector::kCheckInterval - 1) /
             kvmem::ReasoningLoopDetector::kCheckInterval) *
            kvmem::ReasoningLoopDetector::kCheckInterval;
        bool fired = false;
        std::size_t fired_at = 0;
        for (std::size_t step = 1; step <= expected_fire + 32; ++step) {
            const int32_t tok = static_cast<int32_t>(7000 + ((step - 1) % p));
            if (det.push(tok)) {
                fired = true;
                fired_at = step;
                break;
            }
        }
        CHECK(fired && fired_at == expected_fire);
        CHECK(det.triggered() && std::string(det.reason()) == "periodic_tail");
        CHECK(det.thinking_tokens() == expected_fire);
        // Subsequent pushes after trigger stay latched and return false.
        CHECK(!det.push(7000));
    }

    // 2c. Ring-buffer wrap-around past 512 tokens + reset_thinking() isolation.
    {
        kvmem::ReasoningLoopDetector det;
        for (int32_t i = 0; i < 1000; ++i) CHECK(!det.push(50000 + i));
        bool fired = false;
        for (std::size_t i = 0; i < 600 && !fired; ++i) {
            if (det.push(static_cast<int32_t>(8000 + (i % 128)))) fired = true;
        }
        CHECK(fired && std::string(det.reason()) == "periodic_tail");
        CHECK(det.thinking_tokens() >= 1000 + 512);

        // Resetting clears stale periodic tail so a fresh short block never false-fires.
        det.reset_thinking();
        CHECK(!det.triggered() && det.thinking_tokens() == 0 && std::string(det.reason()).empty());
        for (int i = 0; i < 240; ++i) CHECK(!det.push(8000)); // < 256 threshold
        CHECK(!det.triggered());
    }

    // 2d. 64K non-repeating thinking tokens stay O(1) memory and never trigger.
    {
        kvmem::ReasoningLoopDetector det;
        for (int32_t i = 0; i < 65536; ++i) {
            CHECK(!det.push(100000 + i));
        }
        CHECK(!det.triggered() && det.thinking_tokens() == 65536);
    }
}

static void test_spec_restore_replay_plan() {
    // 1. Drafting predicate: only draft when draft is empty AND not replaying.
    CHECK(kvmem_spec_should_draft(true, false));
    CHECK(!kvmem_spec_should_draft(true, true));
    CHECK(!kvmem_spec_should_draft(false, false));
    CHECK(!kvmem_spec_should_draft(false, true));

    // 2. Normal rejection (non-EOG): replay draft keeps all ids including bonus;
    //    replay_eog_ids remains empty so the replay round re-verifies normally.
    {
        std::vector<llama_token> ids = {101, 202};
        std::vector<llama_token> draft;
        std::vector<llama_token> replay_eog_ids = {999};
        const bool replay_has_bonus = kvmem_spec_prepare_restore_replay(ids, false, draft, replay_eog_ids);
        CHECK(replay_has_bonus);
        CHECK(replay_eog_ids.empty());
        CHECK(draft.size() == 2 && draft[0] == 101 && draft[1] == 202);
        CHECK(!kvmem_spec_should_draft(draft.empty(), true));
    }

    // 3. Single EOG on non-empty draft (e.g. draft=[X], rejection-sampled=[EOG]):
    //    must preserve [EOG] in replay_eog_ids, set replay_draft=[], skip both
    //    re-drafting and re-sampling on replay (even if a plain sampler would emit
    //    a non-EOG token), and terminate cleanly in 2 rounds with uncommitted==0.
    {
        constexpr llama_token kEog = 2;
        std::vector<llama_token> draft = {99};
        std::vector<llama_token> replay_eog_ids;
        bool replaying = false;
        bool replay_has_bonus = false;
        bool has_eos = false;
        int rounds = 0, restores = 0, fallback_rounds = 0, verify_steps = 0, sampler_calls = 0;
        std::size_t accepted_tokens = 0;
        std::vector<llama_token> committed;

        while (!has_eos && rounds < 4) {
            if (kvmem_spec_should_draft(draft.empty(), replaying)) {
                draft = {99};
            }
            const std::size_t n_draft = draft.size();
            std::vector<llama_token> ids;
            if (!replay_eog_ids.empty()) {
                ids = std::move(replay_eog_ids);
                replay_eog_ids.clear();
            } else {
                ++sampler_calls;
                // Round 1 (rejection sampler) yields [EOG]; if called a second time
                // on replay, return a non-EOG token to prove replay never re-samples.
                ids = (sampler_calls == 1) ? std::vector<llama_token>{kEog}
                                           : std::vector<llama_token>{555};
            }
            ++rounds;
            if (draft.empty()) ++fallback_rounds;
            const bool trailing_eog = !ids.empty() && ids.back() == kEog;
            const bool restore = !ids.empty() && (ids.size() - 1 < n_draft);
            if (restore) {
                ++restores;
                replaying = true;
                replay_has_bonus = kvmem_spec_prepare_restore_replay(ids, trailing_eog, draft, replay_eog_ids);
                CHECK(!replay_has_bonus && draft.empty());
                CHECK(replay_eog_ids.size() == 1 && replay_eog_ids[0] == kEog);
                continue;
            }
            CHECK(ids.size() == n_draft + 1);
            const std::size_t accepted = ids.size() - 1 - (replay_has_bonus && ids.size() > 1 ? 1 : 0);
            accepted_tokens += accepted;
            if (n_draft > 0) ++verify_steps;
            replaying = false;
            replay_has_bonus = false;
            committed = ids;
            has_eos = trailing_eog;
            draft.clear();
        }
        CHECK(has_eos && rounds == 2 && restores == 1 && fallback_rounds == 1 && verify_steps == 0);
        CHECK(sampler_calls == 1);
        CHECK(committed.size() == 1 && committed[0] == kEog);
        CHECK(accepted_tokens == 0);
        CHECK(rounds - verify_steps - fallback_rounds - restores == 0);
    }

    // 4. Multi-token accept + trailing EOG (draft=[D0, D1, D2], rejection-sampled=[D0, EOG]):
    //    must preserve [D0, EOG] in replay_eog_ids, replay_draft=[D0], skip re-sampling
    //    on replay, commit [D0, EOG] with exact accepted_tokens=1 and uncommitted==0.
    {
        constexpr llama_token kEog = 2;
        std::vector<llama_token> draft = {10, 20, 30};
        std::vector<llama_token> replay_eog_ids;
        bool replaying = false;
        bool replay_has_bonus = false;
        bool has_eos = false;
        int rounds = 0, restores = 0, fallback_rounds = 0, verify_steps = 0, sampler_calls = 0;
        std::size_t accepted_tokens = 0;
        std::vector<llama_token> committed;

        while (!has_eos && rounds < 4) {
            CHECK(!kvmem_spec_should_draft(draft.empty(), replaying));
            const std::size_t n_draft = draft.size();
            std::vector<llama_token> ids;
            if (!replay_eog_ids.empty()) {
                ids = std::move(replay_eog_ids);
                replay_eog_ids.clear();
            } else {
                ++sampler_calls;
                ids = (sampler_calls == 1) ? std::vector<llama_token>{10, kEog}
                                           : std::vector<llama_token>{10, 777};
            }
            ++rounds;
            if (draft.empty()) ++fallback_rounds;
            const bool trailing_eog = !ids.empty() && ids.back() == kEog;
            const bool restore = !ids.empty() && (ids.size() - 1 < n_draft);
            if (restore) {
                ++restores;
                replaying = true;
                replay_has_bonus = kvmem_spec_prepare_restore_replay(ids, trailing_eog, draft, replay_eog_ids);
                CHECK(!replay_has_bonus && draft.size() == 1 && draft[0] == 10);
                CHECK(replay_eog_ids.size() == 2 && replay_eog_ids[0] == 10 && replay_eog_ids[1] == kEog);
                continue;
            }
            CHECK(ids.size() == n_draft + 1);
            const std::size_t accepted = ids.size() - 1 - (replay_has_bonus && ids.size() > 1 ? 1 : 0);
            accepted_tokens += accepted;
            if (n_draft > 0) ++verify_steps;
            replaying = false;
            replay_has_bonus = false;
            committed = ids;
            has_eos = trailing_eog;
            draft.clear();
        }
        CHECK(has_eos && rounds == 2 && restores == 1 && fallback_rounds == 0 && verify_steps == 1);
        CHECK(sampler_calls == 1);
        CHECK(committed.size() == 2 && committed[0] == 10 && committed[1] == kEog);
        CHECK(accepted_tokens == 1);
        CHECK(rounds - verify_steps - fallback_rounds - restores == 0);
    }
}

int main() {
    test_request_validation();
    test_prefill_and_rollback();
    test_transition_forced_sequence_and_total_budget();
    test_effective_budget_and_loop_detector();
    test_spec_restore_replay_plan();
    std::puts("reasoning budget, transition forcing, auto-reserve and loop detector tests PASS");
}
