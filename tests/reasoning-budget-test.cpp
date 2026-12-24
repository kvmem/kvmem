#include "kvmem-chat-sampling.h"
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

    // 2. Periodic tail loop detection.
    {
        kvmem::ReasoningLoopDetector det;
        bool fired = false;
        for (int rep = 0; rep < 20 && !fired; ++rep) {
            for (int32_t tok : {101, 102, 103, 104, 105, 106}) {
                if (det.push(tok)) { fired = true; break; }
            }
        }
        CHECK(fired && std::string(det.reason()) == "periodic_tail");
    }

    // 3. Verbatim prompt-copy detection inside thinking.
    {
        std::vector<int32_t> prompt;
        for (int32_t i = 0; i < 400; ++i) prompt.push_back(1000 + i);
        kvmem::ReasoningLoopDetector det;
        det.index_prompt(prompt.data(), prompt.size());
        // Short 32-token quote must NOT trigger.
        for (int i = 0; i < 32; ++i) CHECK(!det.push(prompt[i]));
        // Normal unique thinking must NOT trigger.
        for (int i = 0; i < 200; ++i) CHECK(!det.push(5000 + i));
        // Long verbatim copy of 224 prompt tokens MUST trigger.
        bool fired = false;
        for (int i = 0; i < 224 && !fired; ++i) {
            if (det.push(prompt[50 + i])) fired = true;
        }
        CHECK(fired && std::string(det.reason()) == "prompt_copy");
    }
}

int main() {
    test_request_validation();
    test_prefill_and_rollback();
    test_transition_forced_sequence_and_total_budget();
    test_effective_budget_and_loop_detector();
    std::puts("reasoning budget, transition forcing, auto-reserve and loop detector tests PASS");
}
