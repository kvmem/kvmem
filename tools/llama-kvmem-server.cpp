#include "ggml.h"
#include "ggml-sealkv.h"
#include "kvmem/speculative.hpp"
#include <cstdint>
#include <string>

inline constexpr uint32_t kvmem_server_mtp_max_draft_tokens = 5;
inline constexpr uint32_t kvmem_server_dflash2_max_draft_tokens = 15;

inline bool kvmem_server_validate_spec_options(
        kvmem::SpeculativeAlgorithm algorithm,
        bool kvmem_enabled,
        int mtp_state,
        int spec_n_max,
        std::string & error) {
    if (algorithm == kvmem::SpeculativeAlgorithm::Mtp &&
            kvmem_enabled && mtp_state == 2 &&
            (spec_n_max < 1 || spec_n_max > (int) kvmem_server_mtp_max_draft_tokens)) {
        error = "ReplaySSM requires --spec-draft-n-max in 1..5";
        return false;
    }
    if (algorithm == kvmem::SpeculativeAlgorithm::DFlash2 &&
            (spec_n_max < 1 || spec_n_max > (int) kvmem_server_dflash2_max_draft_tokens)) {
        error = "DFlash2 requires --spec-draft-n-max in 1..15";
        return false;
    }
    return true;
}

inline ggml_type kvmem_server_resolve_spec_cache_type(
        kvmem::SpeculativeAlgorithm algorithm,
        bool spec_cache_type_set,
        ggml_type spec_cache_type) {
    if (!spec_cache_type_set && algorithm == kvmem::SpeculativeAlgorithm::DFlash2) {
        return GGML_TYPE_COUNT;
    }
    return spec_cache_type;
}

#ifndef KVMEM_SERVER_SPEC_HELPERS_ONLY

#include "llama-kvmem-diag.h"
#include "llama.h"
#include "llama-ext.h"
#include "llama-kvmem-hooks.h"
#include "llama-kvmem-snapshot-stats.h"
#include "llama-kvmem-execution.h"
#include "kvmem/retrieval_options.hpp"
#include "kvmem/launch_contract.hpp"
#include "kvmem/cache_owner.hpp"
#include "kvmem/generated_history.hpp"
#include "kvmem/token_options.hpp"
#include "kvmem/thinking_budget.hpp"
#include "kvmem/reasoning_loop.hpp"
#include "kvmem-spec.h"
#include "kvmem-chat-sampling.h"
#include "kvmem-chat-template.h"
#include "kvmem-chat-id.h"
#include "kvmem-webui.h"
#include "kvmem-server-options.h"
#include "kvmem-server-auth.h"
#include "kvmem-server-mcp.h"
#include "kvmem-server-progress.h"
#include "kvmem-server-metrics.h"
#include "kvmem/monitor.hpp"
#include "kvmem/monitor_hardware.hpp"
#include "kvmem-lane-pool.h"
#include "kvmem-http-pool.h"
#include "kvmem-execution-scope.h"
#include <atomic>
#include "kvmem-server-devices.h"
#include "kvmem-server-env.h"
#include "kvmem-vision.h"
#include "kvmem-vision-preencode.h"
#include "llama-kvmem-driver.h"
#include "kvmem-conversation-store.h"
#include "kvmem-session-files.h"
#include "kvmem-session-transfer.h"
#include "kvmem/session_memory.hpp"

#include "chat.h"
#include "kvmem-responses.h"
#include "kvmem-responses-stream.h"
#include "common.h"
#include "log.h"
#include "kvmem-server-log.h"
#include "mtmd-helper.h"
#include "arg.h"
#include "json.h"
#include "build-info.h"
#include "sampling.h"

#include "httplib.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;

static bool eq(const char * a, const char * b) {
    return std::strcmp(a, b) == 0;
}

static void print_usage(const char * argv0) {
    fprintf(stderr,
            "usage: %s -m model.gguf [options]\n"
            "\n"
            "  Independent OpenAI-compatible server with up to eight inference lanes. Does not patch llama-server.\n"
            "  Endpoints: /v1/chat/completions, /v1/responses (streaming and non-streaming),\n"
            "             /v1/models, /props, /slots, /health, plus the bundled chat UI.\n"
            "\n"
            "  -m, --model PATH           GGUF path\n"
            "  --lora PATH                load one fixed GGUF LoRA on every target context\n"
            "  --mcp-servers-config PATH  expose configured stdio MCP tools at GET/POST /tools\n"
            "  --lora-scale N             adapter strength (default: 1)\n"
            "  --mmproj PATH              vision projector GGUF\n"
            "  --mmproj-offload           place vision encoder on GPU (default)\n"
            "  --no-mmproj-offload        place vision encoder on CPU\n"
            "  --mmproj-dynamic           load vision encoder onto GPU on demand and offload immediately after encoding (0 GiB idle VRAM)\n"
            "  --vision MODE              vision residency: gpu, cpu, or dynamic (alias: --vision-residency)\n"
            "  -mmdev, --mmproj-device DEVICE  select vision device, e.g. CUDA1 or Vulkan0 (none = CPU)\n"
            "  --image-min-tokens N       native minimum image token count\n"
            "  --image-max-tokens N       native maximum image token count\n"
            "  --video-fps F              video sampling fps for video input (default 2.0; <=0 uses the video's native fps)\n"
            "  -lv, --verbosity N         log level: 0 silent, 1 error, 2 warn, 3 info (default), 4 trace, 5 debug\n"
            "  --log-verbosity N          alias of --verbosity\n"
            "  --kvmem-trace              raw KVMEM_* diagnostics (or KVMEM_TRACE=1)\n"
            "  --no-kvmem-trace           disable diagnostics, overriding the environment\n"
            "  --host HOST                bind address (default 127.0.0.1)\n"
            "  --port N                   port (default 8080)\n"
            "  --threads-http N           fixed HTTP workers (auto: at least 4, or 2 per lane)\n"
            "  --ui-dir PATH              serve static chat UI from PATH\n"
            "  --no-ui                    disable bundled chat UI\n"
            "  -c, --ctx-size N           context size (default 2048)\n"
            "  -n, --n-predict N          default max_tokens (-1 = no extra cap, default -1)\n"
            "  -b, --batch-size N         logical batch (default 512)\n"
            "  -ngl, --n-gpu-layers N     GPU layers (default 99)\n"
            "  --gpu-layers N             alias of --n-gpu-layers; all supported, auto unsupported\n"
            "  -t, --threads N            CPU generation threads; <=0 = hardware concurrency\n"
            "  -tb, --threads-batch N     CPU batch threads (defaults to --threads)\n"
            "  -ub, --ubatch-size N       physical batch size (defaults to --batch-size)\n"
            "  -fa, --flash-attn MODE     on | off | auto\n"
            "  -a, --alias NAME           model name exposed by the API\n"
            "  --api-key KEY[,KEY...]     allowed API keys\n"
            "  --api-key-file PATH        one key per line; blank/# lines ignored\n"
            "  -np, --parallel N          1..8 independent inference lanes (default: 1)\n"
            "                            context and KV budgets are per lane\n"
            "  -lm, --load-mode MODE      auto | none | mmap | mlock | mmap+mlock | dio\n"
            "  --mmap / --no-mmap         legacy aliases for load-mode mmap / none\n"
            "  --mlock                   legacy alias for load-mode mlock\n"
            "  --timeout, -to N          HTTP read/write timeout seconds (default 1800)\n"
            "  --threads-http N          HTTP worker threads; <=0 = automatic\n"
            "  --device, -dev NAMES      offload devices, e.g. CUDA0,CUDA1; none = CPU\n"
            "  --list-devices            list available offload devices and exit\n"
            "  --main-gpu, -mg N         main device index (default 0)\n"
            "  --split-mode, -sm MODE    none | layer | tensor (multi-GPU requires layer or tensor)\n"
            "  --tensor-split, -ts N,... proportions, one per selected GPU\n"
            "  --metrics                   enable native Prometheus metrics\n"
            "  Aliases: --usage, --predict, -s, -mm, --no-webui, --path\n"
            "  Environment: supported LLAMA_ARG_* settings apply before CLI; API keys append.\n"
            "  --ui / --webui            enable UI (overrides LLAMA_ARG_UI=0)\n"
            "  Sampling defaults: Qwen3.8-27B Thinking / non-Thinking, selected per request.\n"
            "  --temp, --temperature T    temperature [0,2] (1.0 / 0.7); 0 = greedy\n"
            "  --top-p P                  nucleus threshold [0,1] (0.95 / 0.80)\n"
            "  --top-k K                  integer >= 0; 0 disables (20)\n"
            "  --min-p P                  minimum relative probability [0,1] (0)\n"
            "  --presence-penalty P       presence penalty [-2,2] (0 / 1.5)\n"
            "  --frequency-penalty P      frequency penalty [-2,2] (0)\n"
            "  --repeat-penalty P         repetition penalty > 0 (1); --repetition-penalty alias\n"
            "  --seed N                   uint32 seed (default random)\n"
            "                            request fields override these process defaults\n"
            "  --kvmem / --no-kvmem       enable/disable KVMem (default off; positive B enables)\n"
            "  --kvmem-budget N           positive selected-history budget B (default 32768)\n"
            "  --kvmem-block-tokens N     block size (default 32)\n"
            "  --kvmem-sink-tokens N      always-kept prefix; 0/auto/omitted = unified auto (1%% B in [1024,2048], <= B/4, >= 1 block); positive rounds up\n"
            "  --kvmem-gen-reserve N      positive append workspace R (default 1024; not an output limit)\n"
            "  --kvmem-recent-tokens N    always-kept newest suffix in B; 0/auto/omitted = unified auto (symmetric with sink); positive rounds up\n"
            "  --kvmem-method NAME        recency | retrieval (default retrieval)\n"
            "  --kvmem-query-last N       fallback query-last if last-user span missing (default 64)\n"
            "  --kvmem-query-scorer NAME    page-softmax (default) | meanq-cosine\n"
            "  --kvmem-score-agg MODE       mean | max (default: page-softmax mean, cosine max)\n"
            "  --kvmem-lrfu / --no-kvmem-lrfu  Query history (default on only for cosine)\n"
            "  --kvmem-lrfu-lambda X        history decay in [0,1] (default 0.5)\n"
            "  --kvmem-lrfu-top-frac X      history hit fraction in (0,1] (default 0.9)\n"
            "  --kvmem-graph-alpha X        Query propagation in [0,1] (default: page-softmax 0.2; cosine 0)\n"
            "  --kvmem-capabilities         Print model-free console capability JSON and exit\n"
            "  --kvmem-query-max-tokens N cap last-user retrieval query to this many tokens\n"
            "  --kvmem-query-replay-max-tokens N bound the complete Query replay suffix (default 2048)\n"
            "                            from the end of the span (default 512; qw3-style)\n"
            "  --kvmem-query-replay MODE  legacy or auto (default auto)\n"
            "  --kvmem-query-policy MODE  user only (compatibility option; default user)\n"
            "  --kvmem-mtp-state MODE     snapshots, auto or replay (default replay with MTP)\n"
            "  --kvmem-gpu-ratio R        cap slot pool at this fraction of GPU VRAM (default 0.50)\n"
            "  --kvmem-cpu-gb GB          per-runtime CPU spill arena in GiB (separate commitment quota; 0 = off)\n"
            "  --kvmem-host-mib MIB      positive shared native K/V RAM quota (default 16384 MiB)\n"
            "  --kvmem-disk-mib MIB      shared native K/V + checkpoint SSD quota; 0 = off (default)\n"
            "  --kvmem-disk-path PATH    process-local native K/V spill directory\n"
            "  --kvmem-harvest-v          optional prefill D2H V capture (default off)\n"
            "  --kvmem-sessions N         internal content retention groups (default 4), independent of client keys\n"
            "  --kvmem-cache-min-tokens N minimum complete restorable history to retain (default 0: disabled)\n"
            "                            snapshot records <= max(2*N, parallel lanes); active native leases survive eviction\n"
            "  --kvmem-conversations N    deprecated spelling for the retention group limit\n"
            "                            incompatible with --kvmem-sessions; no same-value alias\n"
            "  --kvmem-conversations-gb GB soft cap on total active + idle session RAM, moving\n"
            "                            idle KV by LRU (0 = unlimited; active may exceed cap)\n"
            "  --kvmem-session-ram-gb GB  alias for the RAM soft cap\n"
            "                            LRU RAM -> disk -> discard; active session must fit RAM\n"
            "  KVMEM_CHECKPOINT_HOST_MIB sets native checkpoint RAM per lane, separately from K/V H\n"
            "                            cold checkpoint images share the configured SSD D account\n"
            "  --kv-dtype NAME            GPU KV cache type for K and V: f16 | f32 | q8_0 | q5_0 | q4_0 | sk4v4 | sk4v2 | sk2v2 (default q8_0)\n"
            "  --sealkv MODE              SealKV CUDA SM80+ compressed KV cache: none | sk4v4 | sk4v2 | sk2v2 (default none)\n"
            "  -ctk, --cache-type-k TYPE  GPU K cache type (llama.cpp name; default q8_0)\n"
            "  -ctv, --cache-type-v TYPE  GPU V cache type (quantized: independently q8_0 | q5_0 | q4_0)\n"
            "  --spec-type TYPE           none | draft-mtp | draft-dflash (default none)\n"
            "  --spec-kv-dtype TYPE       draft K/V type (default: f16 for MTP, inherit target for DFlash2)\n"
            "  --spec-draft-n-max N       draft tokens (default 3)\n"
            "  --spec-draft-p-min P       min draft probability (default 0)\n"
            "  --spec-draft-model PATH    DFlash2 draft GGUF; optional sidecar for MTP\n"
            "  --spec-draft-ngl, -ngld N  GPU layers for draft model (default: same as target)\n"
            "  --jinja                    native Jinja rendering (always enabled)\n"
            "  --chat-template TEMPLATE   override model chat template (Jinja text)\n"
            "  --chat-template-file PATH  load a Jinja template file\n"
            "  --chat-template-kwargs JSON  default template arguments\n"
            "  --reasoning-effort LEVEL   template effort; default uses template default, none disables thinking\n"
            "  --reasoning-summary on|off  mirror reasoning into Responses summaries (default on)\n"
            "  --enable-thinking          Qwen thinking on (default off; request can override)\n"
            "  --no-think                 force thinking off\n"
            "  --reasoning-budget N       thinking token budget: -1 unlimited, 0 end immediately,\n"
            "                            N>0 force </think> after N think tokens (default -1)\n"
            "  --reasoning-budget-message MSG  injected before forced </think> (default none)\n"
            "  --thinking-answer-reserve N  min tokens reserved for answer inside max_tokens (default 512; 0 disables)\n"
            "  --no-reasoning-loop-guard  disable thinking repetition/prompt-copy loop breaker\n"
            "  --webui                    serve bundled chat UI (default on)\n",
            argv0);
}

static std::string token_piece(const llama_vocab * vocab, llama_token id) {
    char buf[256];
    const int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
    if (n <= 0) {
        return {};
    }
    return std::string(buf, (size_t) n);
}

static int force_pos_from_substr(const llama_vocab * vocab, const std::vector<llama_token> & toks,
                                 const std::string & needle) {
    if (needle.empty()) {
        return -1;
    }
    std::string acc;
    for (int i = 0; i < (int) toks.size(); ++i) {
        if (toks[(size_t) i] == LLAMA_TOKEN_NULL) continue;
        acc += token_piece(vocab, toks[(size_t) i]);
        if (acc.find(needle) != std::string::npos) {
            return i;
        }
    }
    return -1;
}

struct ServerState : LlamaEngineState {
    std::mutex mu;
    kvmem_server_progress progress;
    kvmem_server_log log;
    int n_predict_default = -1;
    json sampling_overrides = json::object();
    kvmem_model_sampling_defaults model_sampling_defaults;
    std::string model_name = "kvmem";
    bool enable_thinking_default = false;
    std::map<std::string, std::string> template_kwargs;
    int reasoning_budget_default = -1;
    std::string reasoning_budget_message;
    int thinking_answer_reserve_default = kvmem::kDefaultThinkingAnswerReserve;
    bool reasoning_loop_guard_default = true;
};

struct StreamIo;
static bool stream_heartbeat(StreamIo * io);

struct StreamIo : kvmem::RequestControl {
    StreamIo() { keep_alive = [this]() { return stream_heartbeat(this); }; }
    StreamIo(const StreamIo &) = delete;
    StreamIo & operator=(const StreamIo &) = delete;
    httplib::DataSink * sink = nullptr;
    const httplib::Request * req = nullptr;
    std::chrono::steady_clock::time_point last_beat{};
};

static bool stream_peer_gone(const StreamIo * io) {
    if (!io) {
        return false;
    }
    if (io->req && io->req->is_connection_closed && io->req->is_connection_closed()) {
        return true;
    }
    if (io->sink && io->sink->is_writable && !io->sink->is_writable()) {
        return true;
    }
    return false;
}

static bool stream_heartbeat(StreamIo * io) {
    if (!io) {
        return true;
    }
    if (stream_peer_gone(io)) {
        io->aborted = true;
        return false;
    }
    if (!io->sink || !io->sink->write) {
        return true;
    }
    const auto now = std::chrono::steady_clock::now();
    if (io->last_beat.time_since_epoch().count() == 0) {
        io->last_beat = now;
        return true;
    }
    if (now - io->last_beat < std::chrono::seconds(10)) {
        return true;
    }
    static const char beat[] = ": keepalive\n\n";
    if (!io->sink->write(beat, sizeof(beat) - 1)) {
        io->aborted = true;
        return false;
    }
    io->last_beat = now;
    return true;
}

#include "kvmem-lane-conversations.h"

struct ChatRequest {
    std::vector<common_chat_msg> msgs;
    std::vector<common_chat_tool> tools;
    common_chat_tool_choice tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;
    bool parallel_tool_calls = false;
    bool parallel_tool_calls_set = false;
    std::string json_schema;
    std::string grammar;
    std::vector<std::string> stop;
    std::string last_user;
    int max_tokens = 128;
    common_params_sampling sampling;
    bool stream = false;
    int query_begin = -1;
    int query_end = -1;
    std::string force_substr;
    std::string conversation_id;
    bool enable_thinking = false;
    std::map<std::string, std::string> template_kwargs;
    int reasoning_budget_tokens = -1;
    std::string reasoning_budget_message;
    int answer_reserve_tokens = kvmem::kDefaultThinkingAnswerReserve;
    bool reasoning_loop_guard = true;
};

static common_json nlohmann_to_common(const json & j) {
    return common_json::parse(j.dump());
}

static const char * tool_choice_cstr(common_chat_tool_choice c) {
    switch (c) {
        case COMMON_CHAT_TOOL_CHOICE_NONE:     return "none";
        case COMMON_CHAT_TOOL_CHOICE_REQUIRED: return "required";
        default:                               return "auto";
    }
}

static const char * grammar_type_cstr(common_grammar_type t) {
    switch (t) {
        case COMMON_GRAMMAR_TYPE_TOOL_CALLS:    return "tool_calls";
        case COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT: return "output_format";
        case COMMON_GRAMMAR_TYPE_USER:          return "user";
        default:                                return "none";
    }
}

static common_params_sampling make_chat_sampling(
        const llama_vocab * vocab,
        const common_chat_params & chat,
        const ChatRequest & cr,
        const json & chat_template_caps) {
    common_params_sampling sp = cr.sampling;
    kvmem_chat_sampling_normalize(sp);
    std::string g = chat.grammar.empty() ? cr.grammar : chat.grammar;
    if (!g.empty()) {
        common_grammar_type ty = COMMON_GRAMMAR_TYPE_USER;
        if (!cr.tools.empty() && cr.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE) {
            ty = COMMON_GRAMMAR_TYPE_TOOL_CALLS;
        } else if (!cr.json_schema.empty()) {
            ty = COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT;
        }
        sp.grammar = {ty, std::move(g)};
    }
    sp.grammar_lazy = chat.grammar_lazy;
    sp.generation_prompt = chat.generation_prompt;
    if (vocab) {
        for (const auto & t : chat.preserved_tokens) {
            const auto ids = common_tokenize(vocab, t, false, true);
            if (ids.size() == 1) {
                sp.preserved_tokens.insert(ids[0]);
            }
        }
        for (const auto & trigger : chat.grammar_triggers) {
            if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
                const auto ids = common_tokenize(vocab, trigger.value, false, true);
                if (ids.size() == 1) {
                    common_grammar_trigger tr;
                    tr.type = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
                    tr.value = trigger.value;
                    tr.token = ids[0];
                    sp.grammar_triggers.push_back(std::move(tr));
                    continue;
                }
            }
            sp.grammar_triggers.push_back(trigger);
        }
    } else {
        sp.grammar_triggers = chat.grammar_triggers;
    }
    sp.reasoning_budget_tokens = cr.reasoning_budget_tokens;
    sp.reasoning_budget_message = cr.reasoning_budget_message;
    if (vocab && !chat.thinking_end_tags.empty()) {
        if (!chat.thinking_start_tag.empty()) {
            sp.reasoning_budget_start = common_tokenize(vocab, chat.thinking_start_tag, false, true);
        }
        for (const auto & tag : chat.thinking_end_tags) {
            if (tag.empty()) {
                continue;
            }
            auto ids = common_tokenize(vocab, tag, false, true);
            if (!ids.empty()) {
                sp.reasoning_budget_end.push_back(std::move(ids));
            }
        }
        if (!sp.reasoning_budget_end.empty()) {
            llama_tokens forced = !chat.thinking_close_sequence.empty()
                ? common_tokenize(vocab, chat.thinking_close_sequence, false, true)
                : sp.reasoning_budget_end.front();
            if (forced.empty()) {
                forced = sp.reasoning_budget_end.front();
            }
            if (!cr.reasoning_budget_message.empty()) {
                auto msg = common_tokenize(vocab, cr.reasoning_budget_message, false, true);
                forced.insert(forced.begin(), msg.begin(), msg.end());
            }
            sp.reasoning_budget_forced = std::move(forced);
        }
    }
    const bool has_budget_markers = !sp.reasoning_budget_start.empty() &&
                                    !sp.reasoning_budget_end.empty() &&
                                    !sp.reasoning_budget_forced.empty();
    if (has_budget_markers) {
        if (!cr.enable_thinking && !chat_template_caps.value("supports_enable_thinking", false)) {
            // Belt-and-suspenders: if the model re-opens a thinking block when thinking is
            // disabled on a template without a native switch, close it immediately.
            sp.reasoning_budget_tokens = 0;
        } else if (cr.enable_thinking) {
            sp.reasoning_budget_tokens = kvmem::resolve_effective_thinking_budget(
                cr.reasoning_budget_tokens,
                cr.max_tokens,
                static_cast<int>(sp.reasoning_budget_forced.size()),
                cr.answer_reserve_tokens);
            if (cr.reasoning_loop_guard) {
                sp.reasoning_control = true;
            }
        }
    }
    return sp;
}

static common_chat_msg parse_assistant_output(
        const std::string & content,
        const common_chat_params & chat) {
    try {
        common_chat_parser_params pp(chat);
        if (!chat.parser.empty()) {
            pp.parser = chat.parser;
        }
        common_chat_msg msg = common_chat_parse(common_chat_input(content), false, pp);
        if (msg.role.empty()) {
            msg.role = "assistant";
        }
        return msg;
    } catch (const std::exception & e) {
        LOG_WRN("srv    KVMEM_TRACE chat_out_parse_fail %s\n", e.what());
        common_chat_msg msg;
        msg.role = "assistant";
        msg.content = content;
        return msg;
    }
}

static json message_to_nlohmann(const common_chat_msg & msg) {
    return json::parse(msg.to_json_oaicompat().dump());
}

static std::string history_message(const common_chat_msg & msg,
        const std::vector<std::string> * media_identities = nullptr, size_t * next_media = nullptr,
        std::string_view marker = {}) {
    // Responses echoes even a single output string as one typed text part.
    const bool single_text = msg.content_parts.size() == 1 && msg.content_parts.front().type == "text";
    std::string out = json::parse(msg.to_json_oaicompat(single_text).dump()).dump();
    if (media_identities && next_media && !marker.empty() && !media_identities->empty()) {
        auto count_markers = [&](const std::string & s) -> size_t {
            size_t count = 0;
            for (size_t pos = s.find(marker); pos != std::string::npos; pos = s.find(marker, pos + marker.size())) {
                ++count;
            }
            return count;
        };
        size_t n = msg.content_parts.empty() ? count_markers(msg.content) : 0;
        for (const auto & part : msg.content_parts) n += count_markers(part.text);
        if (n > 0) {
            out += "|media:";
            for (size_t i = 0; i < n && *next_media < media_identities->size(); ++i) {
                kvmem::append_history_field(out, (*media_identities)[(*next_media)++]);
            }
        }
    }
    out += "\n";
    return out;
}

static bool history_seam_part_limit(const common_chat_params & formatted, size_t seam, size_t & limit) {
    size_t begin = 0;
    for (const auto & part : formatted.prompt.parts) {
        const size_t end = begin + part.text.size();
        if (seam < end) {
            if (part.is_input) return false;
            limit = end - seam;
            return true;
        }
        begin = end;
    }
    return false;
}

// End a splice only at a template-owned, indivisible end-of-turn token.
static bool history_suffix(const llama_vocab * vocab, const common_chat_params & formatted,
        const std::string & prompt, const std::string & prefix, std::vector<llama_token> & suffix) {
    const size_t seam = prefix.size();
    if (seam >= prompt.size() || prompt.compare(0, seam, prefix) != 0) return false;
    size_t part_limit = 0;
    if (!history_seam_part_limit(formatted, seam, part_limit)) return false;
    suffix = llama_driver_tokenize(vocab, prompt.substr(seam), false);
    if (suffix.empty() || !llama_vocab_is_eog(vocab, suffix.front())) return false;
    size_t offset = seam;
    for (const auto id : suffix) {
        const auto piece = common_token_to_piece(vocab, id, true);
        if (piece.empty() || prompt.compare(offset, piece.size(), piece) != 0) return false;
        if (offset == seam && piece.size() > part_limit) return false;
        offset += piece.size();
    }
    return offset == prompt.size();
}

// OpenAI Responses "output" items for one assistant message. Kept as a free
// function so a future streaming path can emit the same items incrementally.
// call_id reuses the chat tool_call id verbatim so the client echoes it back
// unchanged in a function_call_output item.
static std::vector<json> responses_output_items(
        const common_chat_msg & msg,
        const std::string & request_id,
        bool reasoning_summary) {
    std::vector<json> output;
    if (!msg.reasoning_content.empty()) {
        auto item = kvmem_responses_reasoning_item(request_id, msg.reasoning_content, reasoning_summary);
        item["status"] = "completed";
        output.push_back(std::move(item));
    }
    if (!msg.content.empty()) {
        output.push_back(json {
            {"content", json::array({json{
                {"type", "output_text"},
                {"annotations", json::array()},
                {"logprobs", json::array()},
                {"text", msg.content},
            }})},
            {"id", "msg_" + request_id},
            {"role", msg.role.empty() ? std::string("assistant") : msg.role},
            {"status", "completed"},
            {"type", "message"},
        });
    }
    for (const common_chat_tool_call & tool_call : msg.tool_calls) {
        output.push_back(json {
            {"id", "fc_" + tool_call.id},
            {"type", "function_call"},
            {"status", "completed"},
            {"arguments", tool_call.arguments},
            {"call_id", tool_call.id},
            {"name", tool_call.name},
        });
    }
    return output;
}

static json chat_diff_to_delta(const common_chat_msg_diff & diff) {
    json delta = json::object();
    if (!diff.reasoning_content_delta.empty()) {
        delta["reasoning_content"] = diff.reasoning_content_delta;
    }
    if (!diff.content_delta.empty()) {
        delta["content"] = diff.content_delta;
    }
    if (diff.tool_call_index != std::string::npos) {
        json tool_call;
        tool_call["index"] = diff.tool_call_index;
        if (!diff.tool_call_delta.id.empty()) {
            tool_call["id"] = diff.tool_call_delta.id;
            tool_call["type"] = "function";
        }
        if (!diff.tool_call_delta.name.empty() || !diff.tool_call_delta.arguments.empty()) {
            json function = json::object();
            if (!diff.tool_call_delta.name.empty()) {
                function["name"] = diff.tool_call_delta.name;
            }
            if (!diff.tool_call_delta.arguments.empty()) {
                function["arguments"] = diff.tool_call_delta.arguments;
            }
            tool_call["function"] = function;
        }
        delta["tool_calls"] = json::array({std::move(tool_call)});
    }
    return delta;
}

// Adapts Responses SSE events to the Chat Completions helpers below. The
// Responses path reuses StreamChatOut for delta computation and rendering state
// (set_text / finish_reason), so one server loop drives both wire formats.
// `json` here is the server's nlohmann type, not upstream common_json.
struct ResponsesStreamOut {
    common_chat_msg prev;
    std::string acc;
    std::vector<std::string> tc_ids;
    std::string request_id;
    KvMemResponsesStreamState state;
    int n_id = 0;

    common_chat_parser_params pp;

    ResponsesStreamOut(const common_chat_params & chat, const std::string & id)
        : request_id(id) {
        pp = common_chat_parser_params(chat);
        if (!chat.parser.empty()) {
            pp.parser = chat.parser;
        }
    }

    std::vector<std::string> set_text(const std::string & text, bool partial) {
        acc = text;
        std::vector<std::string> events;
        try {
            common_chat_msg msg = common_chat_parse(common_chat_input(acc), partial, pp);
            if (msg.empty() && partial) {
                return events;
            }
            if (msg.role.empty()) {
                msg.role = "assistant";
            }
            msg.set_tool_call_ids(tc_ids, [this]() {
                return kvmem_chat_tool_id(request_id, ++n_id);
            });
            const auto diffs = common_chat_msg_diff::compute_diffs(prev, msg);
            prev = std::move(msg);
            for (const auto & d : diffs) {
                for (std::string & ev : kvmem_responses_stream_events(state, d, request_id)) {
                    events.push_back(std::move(ev));
                }
            }
        } catch (const std::exception & e) {
            if (!partial) {
                LOG_WRN("srv    KVMEM_TRACE responses_stream_parse_fail %s\n", e.what());
            }
        }
        return events;
    }
};

struct StreamChatOut {
    common_chat_parser_params pp;
    common_chat_msg prev;
    std::string acc;
    std::vector<std::string> tc_ids;
    std::string request_id;
    int n_id = 0;
    int n_tc_delta = 0;

    StreamChatOut(const common_chat_params & chat, const std::string & id) : request_id(id) {
        pp = common_chat_parser_params(chat);
        if (!chat.parser.empty()) {
            pp.parser = chat.parser;
        }
    }

    std::vector<json> set_text(const std::string & text, bool partial) {
        acc = text;
        std::vector<json> chunks;
        try {
            common_chat_msg msg = common_chat_parse(common_chat_input(acc), partial, pp);
            if (msg.empty() && partial) {
                return chunks;
            }
            if (msg.role.empty()) {
                msg.role = "assistant";
            }
            msg.set_tool_call_ids(tc_ids, [this]() {
                return kvmem_chat_tool_id(request_id, ++n_id);
            });
            const auto diffs = common_chat_msg_diff::compute_diffs(prev, msg);
            prev = std::move(msg);
            for (const auto & d : diffs) {
                json delta = chat_diff_to_delta(d);
                if (delta.empty()) {
                    continue;
                }
                if (d.tool_call_index != std::string::npos) {
                    n_tc_delta++;
                }
                chunks.push_back(std::move(delta));
            }
        } catch (const std::exception & e) {
            if (!partial) {
                LOG_WRN("srv    KVMEM_TRACE chat_stream_parse_fail %s\n", e.what());
            }
        }
        return chunks;
    }

    const char * finish_reason(bool hit_limit) const {
        if (!prev.tool_calls.empty()) {
            return "tool_calls";
        }
        if (hit_limit) {
            return "length";
        }
        return "stop";
    }
};

static json stream_choice_chunk(const std::string & cid, const std::string & model, std::time_t created, const json & delta, const char * finish, const json * timings = nullptr) {
    json choice = {
        {"index", 0},
        {"delta", delta},
        {"finish_reason", finish ? json(finish) : json(nullptr)},
    };
    // 1:1 upstream: {choices, created, id, model, system_fingerprint, object} (server-task.cpp to_json_oaicompat_chat)
    // 中文：逐字段对齐上游 OpenAI 流式 chunk 结构，客户端可无差别解析
    json chunk = {
        {"choices", json::array({std::move(choice)})},
        {"created", created},
        {"id", cid},
        {"model", model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object", "chat.completion.chunk"},
    };
    if (timings != nullptr) {
        chunk["timings"] = *timings;
        if(timings->contains("cache_reuse"))chunk["kvmem"]["cache_reuse"]=timings->at("cache_reuse");
    }
    return chunk;
}

// DeepSeek Chat Completions usage: prompt_tokens = hit + miss.
// Hit = reused prefix (n_past / LCP). Do not also emit OpenAI
// prompt_tokens_details.cached_tokens — OpenCode isOverflow would
// double-count cache.read against the context window.
static json usage_json(int n_prompt, int n_gen, int n_cache_hit) {
    if (n_prompt < 0) {
        n_prompt = 0;
    }
    if (n_gen < 0) {
        n_gen = 0;
    }
    if (n_cache_hit < 0) {
        n_cache_hit = 0;
    }
    if (n_cache_hit > n_prompt) {
        n_cache_hit = n_prompt;
    }
    return json{
        {"prompt_tokens", n_prompt},
        {"completion_tokens", n_gen},
        {"total_tokens", n_prompt + n_gen},
        {"prompt_cache_hit_tokens", n_cache_hit},
        {"prompt_cache_miss_tokens", n_prompt - n_cache_hit},
    };
}

// OpenAI: last stream chunk has empty choices + usage, no finish_reason.
// 1:1 upstream final usage chunk: {choices, created, id, model, system_fingerprint, object, usage}
// 中文：流式结尾的 usage 块——choices 为空、无 finish_reason，携带 usage 统计
static json stream_usage_chunk(const std::string & cid, const std::string & model, std::time_t created, int n_prompt, int n_gen, int n_cache_hit) {
    return json{
        {"created", created},
        {"id", cid},
        {"object", "chat.completion.chunk"},
        {"system_fingerprint", std::string(llama_build_info())},
        {"model", model},
        {"choices", json::array()},
        {"usage", usage_json(n_prompt, n_gen, n_cache_hit)},
    };
}

static bool strip_stop(std::string & content, const std::vector<std::string> & stops) {
    for (const auto & s : stops) {
        if (s.empty() || content.size() < s.size()) {
            continue;
        }
        if (content.compare(content.size() - s.size(), s.size(), s) == 0) {
            content.resize(content.size() - s.size());
            return true;
        }
    }
    return false;
}

static bool parse_chat_request(const json & body, ChatRequest & out, std::string & err) {
    if (body.contains("lora")) {
        err = "LoRA is fixed at startup; per-request adapter selection is unsupported";
        return false;
    }
    if (!body.is_object()) {
        err = "request must be a JSON object";
        return false;
    }
    if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
        err = "messages array required";
        return false;
    }
    try {
        out.msgs = common_chat_msgs_parse_oaicompat(nlohmann_to_common(body.at("messages")));
    } catch (const std::exception & e) {
        err = e.what();
        return false;
    }
    if (out.msgs.empty()) {
        err = "messages array required";
        return false;
    }
    for (auto it = out.msgs.rbegin(); it != out.msgs.rend(); ++it) {
        if (it->role == "user") {
            out.last_user = it->content.empty() ? it->render_content() : it->content;
            break;
        }
    }
    if (body.contains("tools") && !body["tools"].is_null()) {
        try {
            out.tools = common_chat_tools_parse_oaicompat(nlohmann_to_common(body.at("tools")));
        } catch (const std::exception & e) {
            err = e.what();
            return false;
        }
    }
    if (body.contains("tool_choice") && !body["tool_choice"].is_null()) {
        const auto & tc = body.at("tool_choice");
        try {
            if (tc.is_string()) {
                out.tool_choice = common_chat_tool_choice_parse_oaicompat(tc.get<std::string>());
            } else if (tc.is_object()) {
                // OpenAI named-function form → required (template/grammar in T2).
                out.tool_choice = COMMON_CHAT_TOOL_CHOICE_REQUIRED;
            } else {
                err = "tool_choice must be a string or object";
                return false;
            }
        } catch (const std::exception & e) {
            err = e.what();
            return false;
        }
    }
    if (body.contains("parallel_tool_calls") && body["parallel_tool_calls"].is_boolean()) {
        out.parallel_tool_calls = body["parallel_tool_calls"].get<bool>();
        out.parallel_tool_calls_set = true;
    }
    if (body.contains("grammar") && body["grammar"].is_string()) {
        out.grammar = body["grammar"].get<std::string>();
    }
    if (body.contains("json_schema") && !body["json_schema"].is_null()) {
        out.json_schema = body["json_schema"].dump();
    }
    if (body.contains("response_format") && body["response_format"].is_object()) {
        const auto & rf = body["response_format"];
        const std::string rtype = rf.value("type", "");
        if (rtype == "json_object") {
            if (out.json_schema.empty()) {
                out.json_schema = rf.contains("schema") ? rf["schema"].dump() : "{}";
            }
        } else if (rtype == "json_schema") {
            const auto schema_wrapper = rf.value("json_schema", json::object());
            if (schema_wrapper.contains("schema")) {
                out.json_schema = schema_wrapper["schema"].dump();
            }
        } else if (!rtype.empty() && rtype != "text") {
            err = "response_format type must be text, json_object, or json_schema";
            return false;
        }
    }
    if (!out.tools.empty() && !out.grammar.empty()) {
        err = "Cannot use custom grammar constraints with tools.";
        return false;
    }
    if (body.contains("stop")) {
        const auto & stop = body.at("stop");
        if (stop.is_string()) {
            out.stop.push_back(stop.get<std::string>());
        } else if (stop.is_array()) {
            for (const auto & s : stop) {
                if (s.is_string()) {
                    out.stop.push_back(s.get<std::string>());
                }
            }
        }
    }
    out.stream = body.value("stream", false);
    if (body.contains("kvmem") && body["kvmem"].is_object()) {
        const auto & k = body["kvmem"];
        if (k.contains("query_begin")) {
            out.query_begin = k["query_begin"].get<int>();
        }
        if (k.contains("query_end")) {
            out.query_end = k["query_end"].get<int>();
        }
        if (k.contains("force_substr") && k["force_substr"].is_string()) {
            out.force_substr = k["force_substr"].get<std::string>();
        }
        if (k.contains("pin")) {
            if (k["pin"].is_string()) {
                out.force_substr = k["pin"].get<std::string>();
            } else if (k["pin"].is_array() && !k["pin"].empty() && k["pin"][0].is_string()) {
                out.force_substr = k["pin"][0].get<std::string>();
            }
        }
        if (k.contains("answer_reserve_tokens") && !k["answer_reserve_tokens"].is_null()) {
            if (!k["answer_reserve_tokens"].is_number_integer()) {
                err = "kvmem.answer_reserve_tokens must be a non-negative integer";
                return false;
            }
            const double val = k["answer_reserve_tokens"].get<double>();
            if (val < 0 || val > std::numeric_limits<int32_t>::max()) {
                err = "kvmem.answer_reserve_tokens must be between 0 and 2147483647";
                return false;
            }
            out.answer_reserve_tokens = static_cast<int>(val);
        }
        if (k.contains("reasoning_loop_guard") && !k["reasoning_loop_guard"].is_null()) {
            if (!k["reasoning_loop_guard"].is_boolean()) {
                err = "kvmem.reasoning_loop_guard must be a boolean";
                return false;
            }
            out.reasoning_loop_guard = k["reasoning_loop_guard"].get<bool>();
        }
    }
    try {
        kvmem::CacheOwnerHints hints;
        auto read = [&](const json& object, const char* field, std::optional<std::string>& target) {
            if (!object.contains(field) || object[field].is_null()) return;
            if (!object[field].is_string()) throw std::invalid_argument(std::string(field) + " must be a string");
            target = object[field].get<std::string>();
        };
        read(body, "prompt_cache_key", hints.prompt); read(body, "promptCacheKey", hints.sdk_prompt);
        if (body.contains("kvmem")) {
            if (!body["kvmem"].is_object()) throw std::invalid_argument("kvmem must be an object");
            read(body["kvmem"], "conversation_id", hints.conversation);
        }
        out.conversation_id = kvmem::resolve_cache_owner(hints).value_or("");
    } catch (const std::exception& e) { err = e.what(); return false; }
    if (!kvmem_chat_template_override(body, out.enable_thinking, out.template_kwargs, err)) {
        return false;
    }
    if (!kvmem_chat_reasoning_budget_override(body, out.reasoning_budget_tokens, err)) {
        return false;
    }
    if (body.contains("reasoning_budget_message") && body["reasoning_budget_message"].is_string()) {
        out.reasoning_budget_message = body["reasoning_budget_message"].get<std::string>();
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--kvmem-capabilities") {
        auto contract = json::parse(kvmem::launch_capabilities("llamacpp"));
        contract["fixed_lora"] = true;
#ifdef LLAMA_SUBPROCESS
        contract["mcp_stdio"] = true;
#endif
        puts(contract.dump().c_str());
        return 0;
    }
    // Flush asynchronous common logs on every exit, including startup errors.
    struct log_flush_guard { ~log_flush_guard() { common_log_flush(common_log_main()); } } flush_logs;
    std::string ui_dir;
    bool no_ui = false;
    std::string model_path, lora_path;
    std::string mcp_config;
    float lora_scale = 1.0f;
    bool lora_scale_set = false;
    std::string mmproj_path;
    std::string mmproj_device_name;
    std::string chat_template;
    bool template_set = false;
    std::string template_source;
    json template_defaults = json::object();
    bool mmproj_device_explicit = false;
    int image_min_tokens = -1, image_max_tokens = -1;
    float video_fps = 2.0f;
    std::string host = "127.0.0.1";
    int port = 8080;
    int n_ctx = 2048;
    int ngl = 99;
    int draft_ngl = -1;
    kvmem_server_devices device_config;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> shared_model(nullptr, llama_model_free);
    std::unique_ptr<llama_adapter_lora, decltype(&llama_adapter_lora_free)> adapter(nullptr, llama_adapter_lora_free);
    ServerState st;
    kvmem_execution_scope startup_execution(st.execution.get());
    kvmem_server_options options;
    int requested_conversations = 1;
    bool mtp_state_set = false;
    bool spec_cache_type_set = false;
    st.kparams.mtp_state = 2; // ReplaySSM by default when MTP is enabled.
    st.kparams.block_tokens = 32;
    st.kparams.recent_tokens = 0;
    st.kparams.method = 1;
    st.kparams.query_begin = -1;
    st.kparams.query_end = -1;
    st.kparams.force_pos = -1;
    const char * sink_source = "auto";
    const char * recent_source = "auto";

    json config_sources = json::object();
    kvmem_cache_options cache_options;
    std::vector<std::pair<std::string, std::string>> config_inputs;
    std::string argument_source = "environment";
    try {
    kvmem_check_environment(kvmem_process_environment());
    auto arguments = kvmem_environment_args([](const char * name) { return std::getenv(name); });
    for (int i = 1; i < argc; ++i) arguments.push_back({argv[i], "cli"});
    for (size_t i = 0; i < arguments.size(); ++i) {
        argument_source = arguments[i].source;
        const char * arg = kvmem_server_arg_alias(arguments[i].value.c_str());
        if (argument_source != "cli") config_inputs.emplace_back(arg, argument_source);
        const auto config_key = kvmem_config_key(arg);
        if (eq(arg, "--api-key") || eq(arg, "--api-key-file")) {
            if (!config_sources.contains(config_key)) config_sources[config_key] = json::array();
            config_sources[config_key].push_back(argument_source);
        } else {
            config_sources[config_key] = argument_source;
        }
        auto need = [&](const char * name) -> const char * {
            if (i + 1 >= arguments.size()) throw std::invalid_argument(std::string("missing value for ") + name);
            return arguments[++i].value.c_str();
        };
        if (options.parse(arg, need)) {
            continue;
        } else if (eq(arg, "-h") || eq(arg, "--help")) {
            print_usage(argv[0]);
            return 0;
        } else if (eq(arg, "-m") || eq(arg, "--model")) {
            model_path = need(arg);
        } else if (eq(arg, "--lora")) {
            if (!lora_path.empty()) throw std::invalid_argument("only one --lora is supported");
            lora_path = need(arg);
            if (lora_path.empty()) throw std::invalid_argument("--lora requires a GGUF path");
        } else if (eq(arg, "--mcp-servers-config")) {
#ifndef LLAMA_SUBPROCESS
            throw std::invalid_argument("stdio MCP requires a worker built with LLAMA_SUBPROCESS");
#endif
            if (!mcp_config.empty()) throw std::invalid_argument("duplicate --mcp-servers-config");
            mcp_config = need(arg);
            if (mcp_config.empty()) throw std::invalid_argument("--mcp-servers-config requires a file");
        } else if (eq(arg, "--lora-scale")) {
            const char * value = need(arg);
            char * end = nullptr;
            const double parsed = std::strtod(value, &end);
            if (!*value || end == value || *end || !std::isfinite(parsed) ||
                    std::abs(parsed) > std::numeric_limits<float>::max() ||
                    std::isspace(static_cast<unsigned char>(*value)))
                throw std::invalid_argument("--lora-scale requires a finite float");
            // Match numeric launcher inputs: smaller magnitudes round to zero.
            lora_scale = static_cast<float>(parsed);
            lora_scale_set = true;
        } else if (eq(arg, "--mmproj")) {
            mmproj_path = need(arg);
        } else if (eq(arg, "--mmproj-device") || eq(arg, "-mmdev")) {
            mmproj_device_name = need(arg);
            if (mmproj_device_name == "none") {
                mmproj_device_name.clear();
                options.vision_residency = kvmem_vision_residency::cpu;
                mmproj_device_explicit = false;
            } else if (mmproj_device_name.empty()) {
                throw std::invalid_argument("--mmproj-device requires a device name or none");
            } else {
                mmproj_device_explicit = true;
                if (options.vision_residency == kvmem_vision_residency::cpu) {
                    options.vision_residency = kvmem_vision_residency::gpu;
                }
            }
        } else if (eq(arg, "--image-min-tokens") || eq(arg, "--image-max-tokens")) {
            const std::string value = need(arg);
            try {
                size_t used = 0;
                const int n = std::stoi(value, &used);
                if (used != value.size() || n <= 0) throw std::invalid_argument("positive integer required");
                (eq(arg, "--image-min-tokens") ? image_min_tokens : image_max_tokens) = n;
            } catch (...) {
                fprintf(stderr, "%s requires a positive integer\n", arg);
                return 1;
            }
        } else if (eq(arg, "--video-fps")) {
            const std::string value = need(arg);
            try {
                size_t used = 0;
                const float f = std::stof(value, &used);
                if (used != value.size() || !std::isfinite(f)) throw std::invalid_argument("finite number required");
                video_fps = f;
            } catch (...) {
                fprintf(stderr, "%s requires a finite number (<=0 uses the video's native fps)\n", arg);
                return 1;
            }
        } else if (eq(arg, "--ui-dir")) {
            ui_dir = need(arg);
        } else if (eq(arg, "--no-ui")) {
            no_ui = true;
        } else if (eq(arg, "--ui") || eq(arg, "--webui")) {
            no_ui = false;
        } else if (eq(arg, "--host")) {
            host = need(arg);
        } else if (eq(arg, "--port")) {
            port = kvmem_cli_int(arg, need(arg), 1, 65535);
        } else if (eq(arg, "-c") || eq(arg, "--ctx-size")) {
            n_ctx = kvmem_cli_int(arg, need(arg), 1);
        } else if (eq(arg, "-n") || eq(arg, "--n-predict")) {
            st.n_predict_default = kvmem_cli_int(arg, need(arg), -1);
            if (st.n_predict_default == 0) throw std::invalid_argument("--n-predict requires -1 or a positive integer");
        } else if (eq(arg, "-b") || eq(arg, "--batch-size")) {
            st.n_batch = kvmem_cli_int(arg, need(arg), 1);
        } else if (eq(arg, "-ngl") || eq(arg, "--n-gpu-layers") || eq(arg, "--gpu-layers")) {
            ngl = kvmem_cli_gpu_layers(arg, need(arg));
        } else if (!kvmem_chat_sampling_cli_key(arg).empty()) {
            const auto key = kvmem_chat_sampling_cli_key(arg);
            const char * value = need(arg);
            std::string err;
            try {
                auto parsed = json::parse(value);
                if (!parsed.is_number()) {
                    throw std::runtime_error("expected a number");
                }
                auto sp = kvmem_chat_sampling_defaults(true);
                if (!kvmem_chat_sampling_override(json{{key, parsed}}, sp, err)) {
                    throw std::runtime_error(err);
                }
                st.sampling_overrides[key] = parsed;
            } catch (const std::exception & e) {
                fprintf(stderr, "invalid %s: %s\n", arg, e.what());
                return 1;
            }
        } else if (eq(arg, "--kvmem-block-tokens")) {
            st.kparams.block_tokens = (uint32_t) kvmem_cli_int(arg, need(arg), 1);
        } else if (eq(arg, "--kvmem-method")) {
            const char * m = need(arg);
            st.kparams.method = (eq(m, "retrieval") || eq(m, "retrieve")) ? 1 : 0;
        } else if (eq(arg, "--kvmem-query-last")) {
            st.query_last_fallback = kvmem_cli_int(arg, need(arg));
        } else if (eq(arg, "--kvmem-query-replay")) {
            const std::string mode = need(arg);
            if (mode != "legacy" && mode != "auto") { fprintf(stderr, "invalid query replay mode\n"); return 1; }
            st.query_replay_auto = mode == "auto";
        } else if (eq(arg, "--kvmem-query-policy")) {
            const std::string mode = need(arg);
            if (mode == "legacy") {
                fprintf(stderr, "--kvmem-query-policy legacy has been removed; remove this option or use user\n");
                return 1;
            }
            if (mode != "user") { fprintf(stderr, "invalid query policy: only user is supported\n"); return 1; }
        } else if (eq(arg, "--kvmem-mtp-state")) {
            const std::string mode = need(arg);
            if (mode != "snapshots" && mode != "auto" && mode != "replay") {
                fprintf(stderr, "invalid MTP state mode\n");
                return 1;
            }
            st.kparams.mtp_state = mode == "replay" ? 2 : mode == "auto" ? 1 : 0;
            mtp_state_set = true;
        } else if (eq(arg, "--kvmem-query-replay-max-tokens")) {
            st.query_replay_max_tokens = kvmem_cli_int(arg, need(arg));
            if (st.query_replay_max_tokens <= 0) throw std::invalid_argument("--kvmem-query-replay-max-tokens must be positive");
        } else if (eq(arg, "--kvmem-query-max-tokens")) {
            st.query_max_tokens = kvmem_cli_int(arg, need(arg));
            if (st.query_max_tokens <= 0) {
                fprintf(stderr, "invalid --kvmem-query-max-tokens (want > 0)\n");
                return 1;
            }
        } else if (eq(arg, "--kvmem-gpu-ratio")) {
            st.kparams.gpu_memory_ratio = static_cast<float>(kvmem_cli_real(arg, need(arg), 0, 1));
        } else if (eq(arg, "--kvmem-cpu-gb")) {
            const double gb = kvmem_cli_real(arg, need(arg), 0, 1048576);
            st.kparams.cpu_bytes = gb <= 0.0 ? 0
                : static_cast<uint64_t>(gb * 1024.0 * 1024.0 * 1024.0);
        } else if (eq(arg, "--kvmem-harvest-v")) {
            st.kparams.harvest_v = true;
        } else if (eq(arg, "--sealkv") || eq(arg, "--kv-dtype") || eq(arg, "-ctk") ||
                   eq(arg, "--cache-type-k") || eq(arg, "-ctv") || eq(arg, "--cache-type-v")) {
            if (!cache_options.parse(arg, need(arg), st.cache_type_k, st.cache_type_v)) {
                return 1;
            }
            if (eq(arg, "--kv-dtype")) {
                config_sources["--cache-type-k"] = argument_source;
                config_sources["--cache-type-v"] = argument_source;
            }
        } else if (eq(arg, "--spec-kv-dtype")) {
            bool ok = false;
            st.spec_cache_type = kvmem_parse_cache_type(need(arg), &ok);
            if (!ok) {
                fprintf(stderr, "unsupported MTP cache type (want f16|q8_0|q5_0|q4_0|f32)\n");
                return 1;
            }
            spec_cache_type_set = true;
        } else if (eq(arg, "--spec-type")) {
            const char * t = need(arg);
            if (eq(t, "draft-mtp") || eq(t, "mtp")) {
                st.spec_algorithm = kvmem::SpeculativeAlgorithm::Mtp;
            } else if (eq(t, "draft-dflash") || eq(t, "dflash2")) {
                st.spec_algorithm = kvmem::SpeculativeAlgorithm::DFlash2;
            } else if (eq(t, "none")) {
                st.spec_algorithm = kvmem::SpeculativeAlgorithm::None;
            } else {
                fprintf(stderr, "unsupported --spec-type %s (none|draft-mtp|draft-dflash)\n", t);
                return 1;
            }
            st.spec_enabled = st.spec_algorithm != kvmem::SpeculativeAlgorithm::None;
        } else if (eq(arg, "--spec-draft-ngl") || eq(arg, "-ngld") || eq(arg, "--n-gpu-layers-draft")) {
            draft_ngl = kvmem_cli_int(arg, need(arg));
        } else if (eq(arg, "--spec-draft-model") || eq(arg, "-md")) {
            st.spec_draft_model = need(arg);
        } else if (eq(arg, "--spec-draft-n-max")) {
            st.spec_n_max = kvmem_cli_int(arg, need(arg));
        } else if (eq(arg, "--spec-draft-p-min")) {
            st.spec_p_min = static_cast<float>(kvmem_cli_real(arg, need(arg), 0, 1));
        } else if (eq(arg, "--jinja")) {
            // Native Jinja rendering is always enabled in this server.
        } else if (eq(arg, "--no-jinja")) {
            throw std::invalid_argument("Jinja is required by this server; --no-jinja / LLAMA_ARG_JINJA=false is unsupported");
        } else if (eq(arg, "--chat-template") || eq(arg, "--chat-template-file")) {
            if (template_set && !(argument_source == "cli" && template_source != "cli")) {
                fprintf(stderr, "choose only one --chat-template or --chat-template-file\n");
                return 1;
            }
            template_set = true;
            template_source = argument_source;
            const std::string value = need(arg);
            if (eq(arg, "--chat-template-file")) {
                std::ifstream file(value);
                if (!file) { fprintf(stderr, "cannot read chat template: %s\n", value.c_str()); return 1; }
                chat_template.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
            } else {
                chat_template = value;
            }
            if (chat_template.empty()) { fprintf(stderr, "chat template must not be empty\n"); return 1; }
        } else if (eq(arg, "--chat-template-kwargs")) {
            const auto kw = json::parse(need(arg), nullptr, false);
            if (!kw.is_object()) { fprintf(stderr, "--chat-template-kwargs requires a JSON object\n"); return 1; }
            template_defaults["chat_template_kwargs"] = kw;
        } else if (eq(arg, "--reasoning-effort")) {
            template_defaults["reasoning_effort"] = need(arg);
        } else if (eq(arg, "--enable-thinking")) {
            st.enable_thinking_default = true;
        } else if (eq(arg, "--no-think")) {
            st.enable_thinking_default = false;
        } else if (eq(arg, "--reasoning-budget")) {
            const char * value = need(arg);
            std::string err;
            const auto parsed = json::parse(value, nullptr, false);
            int budget = -1;
            if (parsed.is_discarded() || parsed.is_null() ||
                    !kvmem_chat_reasoning_budget_override({{"reasoning_budget_tokens", parsed}}, budget, err)) {
                fprintf(stderr, "invalid --reasoning-budget: %s\n", err.empty() ? "expected an integer >= -1" : err.c_str());
                return 1;
            }
            st.reasoning_budget_default = budget;
        } else if (eq(arg, "--reasoning-budget-message")) {
            st.reasoning_budget_message = need(arg);
        } else if (eq(arg, "--thinking-answer-reserve")) {
            st.thinking_answer_reserve_default = kvmem_cli_int(arg, need(arg), 0);
        } else if (eq(arg, "--no-reasoning-loop-guard")) {
            st.reasoning_loop_guard_default = false;
        } else {
            fprintf(stderr, "unknown flag: %s\n", arg);
            print_usage(argv[0]);
            return 1;
        }
    }
    if (!cache_options.resolve(st.sealkv_mode, st.cache_type_k, st.cache_type_v)) {
        return 1;
    }
    options.resolve();
    if (st.sealkv_mode != GGML_SEALKV_NONE) {
        if (options.enabled) {
            fprintf(stderr, "KVMEM_CONFIG SealKV uses the native KV cache, disabling KVMem retrieval\n");
            options.enabled = false;
        }
    }
    if (!mcp_config.empty() && options.api_keys.empty() && host != "127.0.0.1" && host != "::1" && host != "localhost")
        throw std::invalid_argument("MCP on a non-loopback listener requires --api-key");
    sink_source = options.sink_tokens > 0 ? "explicit" : "auto";
    recent_source = options.recent_tokens > 0 ? "explicit" : "auto";
    if (options.enabled) kvmem::normalize_memory_tokens(options.budget, options.gen_reserve,
        options.sink_tokens, options.recent_tokens, st.kparams.block_tokens, true, false);
    st.kparams.enabled = options.enabled;
    st.kparams.budget = options.budget;
    st.kparams.gen_reserve = options.gen_reserve;
    st.kparams.recent_tokens = options.recent_tokens;
    st.kparams.lrfu = options.lrfu;
    st.kparams.lrfu_lambda = options.lrfu_lambda;
    st.kparams.lrfu_top_fraction = options.lrfu_top_fraction;
    st.kparams.score_agg = options.score_agg;
    st.kparams.query_meanq_cosine = options.query_scorer == kvmem::QueryScorer::MeanQCosine;
    st.kparams.graph_alpha = options.graph_alpha;
    st.kparams.layerwise = options.recall_strategy == kvmem::RecallStrategy::Layerwise;
    if (options.enabled) fprintf(stderr,"KVMEM_SCORING scorer=%s agg=%s lrfu=%d lambda=%.17g top_frac=%.17g graph_alpha=%.17g\n",
        kvmem::query_scorer_name(options.query_scorer), options.score_agg ? "max" : "mean",
        int(options.lrfu),options.lrfu_lambda,options.lrfu_top_fraction,options.graph_alpha);
    if (options.enabled) fprintf(stderr,"KVMEM_LIMITS query_max_tokens=%d query_replay_max_tokens=%d\n",
        st.query_max_tokens,st.query_replay_max_tokens);
    if (options.enabled) fprintf(stderr,"KVMEM_KEEP sink_tokens=%u recent_tokens=%u sink_source=%s recent_source=%s\n",
        options.sink_tokens, options.recent_tokens, sink_source, recent_source);
    if (options.sessions_set && options.legacy_conversations)
        throw std::invalid_argument("--kvmem-sessions counts internal retention groups; do not combine it with deprecated --kvmem-conversations");
    if (options.legacy_conversations)
        fprintf(stderr, "KVMEM_CONFIG deprecated --kvmem-conversations now limits internal content groups; use --kvmem-sessions; snapshot records <= max(2*N, lanes), not client IDs\n");
    if (options.enabled && !options.legacy_conversations &&
        options.conversation_bytes)
        throw std::invalid_argument("legacy session budgets require explicit --kvmem-conversations; use --kvmem-host-mib/--kvmem-disk-mib for the shared payload budget");
    if (options.enabled && uint64_t(options.budget) + options.gen_reserve > uint64_t(n_ctx))
        throw std::invalid_argument("KVMem B+R must fit --ctx-size; set explicit --kvmem-budget/--kvmem-gen-reserve or increase context");
    requested_conversations = options.conversations;
    if (options.legacy_conversations) options.conversations = std::max(options.conversations, options.parallel);
    st.kparams.sink_tokens = static_cast<uint32_t>(options.sink_tokens);
    st.kparams.payload_host_bytes = options.payload_host_bytes;
    st.kparams.payload_disk_bytes = options.payload_disk_bytes;
    st.kparams.payload_disk_dir = options.payload_disk_dir.empty() ? nullptr : options.payload_disk_dir.c_str();
    if (options.payload_disk_dir.empty() != (options.payload_disk_bytes == 0))
        throw std::invalid_argument("--kvmem-disk-path and --kvmem-disk-mib must be provided together");
    if (options.payload_disk_bytes && (!options.payload_host_bytes || !st.kparams.enabled))
        throw std::invalid_argument("KVMem SSD requires --kvmem-host-mib and KVMem enabled");
    if (options.payload_disk_bytes && st.kparams.cpu_bytes)
        throw std::invalid_argument("shared KV SSD cannot be combined with the legacy CPU spill arena");
    // Legacy total-store and soft-budget compatibility checks. These are not
    // aliases for the public inactive-history count or payload hard budget.
    if (options.conversations > 1 && !st.kparams.enabled) {
        throw std::invalid_argument("--kvmem-conversations > 1 requires KVMem; drop --no-kvmem");
    }
    if (options.conversation_bytes != 0 && options.conversations <= 1) {
        throw std::invalid_argument("--kvmem-conversations-gb caps the host stores that "
                                    "--kvmem-conversations N creates; pass N > 1 or drop the cap");
    }
    // Some pinned llama.cpp trace sites test presence rather than the value.
    // Normalize "0"/empty and CLI-off to an absent variable before loading models.
    const bool trace = options.trace == -1 ? kvmem_diag_enabled() : options.trace != 0;
#ifdef _WIN32
    if (_putenv_s("KVMEM_TRACE", trace ? "1" : "") != 0)
#else
    if ((trace ? setenv("KVMEM_TRACE", "1", 1) : unsetenv("KVMEM_TRACE")) != 0)
#endif
        throw std::runtime_error("cannot configure KVMEM_TRACE");
    kvmem_diag_set(trace);
    common_log_set_verbosity_thold(options.verbosity);
    for (const auto & input : config_inputs) {
        // Only option names and sources, never values (which may contain API keys).
        kvmem_diag("KVMEM_CONFIG input=%s source=%s\n", input.first.c_str(), input.second.c_str());
    }
    } catch (const std::exception & e) {
        fprintf(stderr, "invalid arguments (source=%s): %s\n", argument_source.c_str(), e.what());
        return 1;
    }
    if (!kvmem_cache_types_ok(st.cache_type_k, st.cache_type_v)) {
        fprintf(stderr, "incompatible KV cache types: K=%s, V=%s; quantized K/V must both use q8_0, q5_0 or q4_0; "
                "set both -ctk and -ctv, or use --kv-dtype TYPE to set both\n",
                ggml_type_name(st.cache_type_k), ggml_type_name(st.cache_type_v));
        return 1;
    }
    if (options.list_devices) {
        common_print_available_devices();
        return 0;
    }
    if (lora_scale_set && lora_path.empty()) {
        fprintf(stderr, "--lora-scale requires --lora\n");
        return 1;
    }
    if (model_path.empty()) {
        fprintf(stderr, "KVMEM_STARTUP_ERROR missing model; set --model PATH or LLAMA_ARG_MODEL\n");
        print_usage(argv[0]);
        return 1;
    }
    {
        std::string err;
        if (!kvmem_chat_template_override(template_defaults, st.enable_thinking_default, st.template_kwargs, err)) {
            fprintf(stderr, "invalid template defaults: %s\n", err.c_str());
            return 1;
        }
    }
    {
        const auto slash = model_path.find_last_of("/\\");
        st.model_name = slash == std::string::npos ? model_path : model_path.substr(slash + 1);
    }

    if (!options.alias.empty()) st.model_name = options.alias;

    if (image_min_tokens > 0 && image_max_tokens > 0 && image_min_tokens > image_max_tokens) {
        fprintf(stderr, "KVMEM_STARTUP_ERROR --image-min-tokens exceeds --image-max-tokens\n");
        return 1;
    }
    if (st.kparams.enabled && st.kparams.block_tokens == 0) {
        fprintf(stderr, "KVMEM_STARTUP_ERROR --kvmem-block-tokens must be positive\n");
        return 1;
    }
    // ReplaySSM is the default only for MTP; DFlash2 and non-speculative runs
    // default to snapshots (0) unless --kvmem-mtp-state was explicitly set.
    if (!mtp_state_set && st.spec_algorithm != kvmem::SpeculativeAlgorithm::Mtp) {
        st.kparams.mtp_state = 0;
    }
    st.spec_cache_type = kvmem_server_resolve_spec_cache_type(
            st.spec_algorithm, spec_cache_type_set, st.spec_cache_type);
    {
        std::string spec_err;
        if (!kvmem_server_validate_spec_options(
                st.spec_algorithm, st.kparams.enabled, st.kparams.mtp_state, st.spec_n_max, spec_err)) {
            fprintf(stderr, "KVMEM_STARTUP_ERROR %s\n", spec_err.c_str());
            return 1;
        }
    }

    setvbuf(stderr, nullptr, _IONBF, 0);
    setvbuf(stdout, nullptr, _IONBF, 0);

    common_init();
    mtmd_helper_log_set(common_log_default_callback, nullptr);
    ggml_backend_load_all();
    const bool mmproj_dynamic = options.vision_residency == kvmem_vision_residency::dynamic;
    const bool mmproj_gpu = options.vision_residency != kvmem_vision_residency::cpu;
    ggml_backend_dev_t mmproj_device = nullptr;
    if (mmproj_gpu && mmproj_device_explicit && !mmproj_device_name.empty()) {
        mmproj_device = ggml_backend_dev_by_name(mmproj_device_name.c_str());
        const auto type = mmproj_device ? ggml_backend_dev_type(mmproj_device) : GGML_BACKEND_DEVICE_TYPE_CPU;
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            fprintf(stderr, "KVMEM_STARTUP_ERROR invalid --mmproj-device %s; use --list-devices\n",
                    mmproj_device_name.c_str());
            return 1;
        }
    }

    // No speculative rollback state is needed without drafts.
    if (!st.spec_enabled) st.kparams.mtp_state = 0;
    if (st.kparams.enabled) {
        llama_kvmem_set_params(&st.kparams);
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    mparams.load_mtp = st.spec_algorithm == kvmem::SpeculativeAlgorithm::Mtp;
    mparams.load_mode = options.load_mode;
    try {
        device_config.apply(options, mparams);
    } catch (const std::exception & e) {
        fprintf(stderr, "invalid GPU configuration: %s\n", e.what());
        return 1;
    }
    if (st.spec_algorithm == kvmem::SpeculativeAlgorithm::DFlash2 &&
            (st.spec_draft_model.empty() || device_config.devices.size() > 2 ||
             mparams.split_mode == LLAMA_SPLIT_MODE_TENSOR)) {
        fprintf(stderr, "KVMEM_STARTUP_ERROR DFlash2 requires --spec-draft-model and one GPU\n");
        return 1;
    }
    if (mparams.split_mode == LLAMA_SPLIT_MODE_TENSOR && st.spec_enabled && st.kparams.enabled && st.kparams.mtp_state != 0) {
        fprintf(stderr, "KVMEM_STARTUP_ERROR tensor KVMem currently supports MTP snapshots only; use --kvmem-mtp-state snapshots\n");
        return 1;
    }
    if (device_config.devices.size() > 2 && st.spec_enabled && mparams.split_mode != LLAMA_SPLIT_MODE_TENSOR &&
            (!st.kparams.enabled || st.kparams.mtp_state == 1 ||
             (st.kparams.mtp_state == 2 && !config_sources.contains("--kvmem-mtp-state")))) {
        fprintf(stderr, "KVMEM_STARTUP_ERROR multi-GPU MTP requires --kvmem and explicit --kvmem-mtp-state snapshots|replay (auto is not supported yet)\n");
        return 1;
    }
    if (requested_conversations != options.conversations) {
        LOG_INF("srv    KVMEM conversations adjusted requested=%d effective=%d parallel=%d\n",
                requested_conversations, options.conversations, options.parallel);
    }
    if (options.parallel > 1 && ((!st.kparams.enabled && st.sealkv_mode == GGML_SEALKV_NONE) ||
            options.device_names == "none" || mparams.n_gpu_layers == 0 ||
            device_config.devices.size() > 2 || mparams.split_mode == LLAMA_SPLIT_MODE_TENSOR ||
            (options.threads_http > 0 && options.threads_http < 2 * options.parallel))) {
        fprintf(stderr, "KVMEM_STARTUP_ERROR --parallel %d requires KVMem or SealKV, one target GPU, "
                "and at least %d HTTP workers\n",
                options.parallel, 2 * options.parallel);
        return 1;
    }
    // Check resources before spending time/VRAM on loading model weights.
    auto readable = [](const std::string & path) {
        std::error_code ec;
        return std::filesystem::is_regular_file(path, ec) && std::ifstream(path, std::ios::binary).good();
    };
    if (!readable(model_path)) {
        fprintf(stderr, "KVMEM_STARTUP_ERROR failed to load model: --model file is missing or unreadable: %s\n", model_path.c_str());
        return 1;
    }
    if (!st.spec_draft_model.empty() && !readable(st.spec_draft_model)) {
        fprintf(stderr, "KVMEM_STARTUP_ERROR --spec-draft-model file is missing or unreadable\n");
        return 1;
    }
    if (!lora_path.empty() && !readable(lora_path)) {
        fprintf(stderr, "KVMEM_STARTUP_ERROR --lora file is missing or unreadable: %s\n", lora_path.c_str());
        return 1;
    }
    if (!mmproj_path.empty() && !readable(mmproj_path)) {
        fprintf(stderr, "KVMEM_STARTUP_ERROR --mmproj file is missing or unreadable: %s\n", mmproj_path.c_str());
        return 1;
    }
    if (!no_ui && !ui_dir.empty() && !readable((std::filesystem::path(ui_dir) / "index.html").string())) {
        fprintf(stderr, "KVMEM_STARTUP_ERROR --ui-dir/--path must contain a readable index.html\n");
        return 1;
    }
    json startup = {
        {"model", model_path}, {"alias", st.model_name},
        {"lora", lora_path.empty() ? json(nullptr) : json{{"path", lora_path}, {"scale", lora_scale}}},
        {"gpu", {{"device_requested", options.device_names.empty() ? "auto" : options.device_names},
                  {"main_gpu", mparams.main_gpu}, {"split_mode", mparams.split_mode == LLAMA_SPLIT_MODE_NONE ? "none" :
                      mparams.split_mode == LLAMA_SPLIT_MODE_TENSOR ? "tensor" : "layer"},
                  {"layers_requested", ngl}}},
        {"context_requested", n_ctx}, {"batch_requested", st.n_batch},
        {"n_predict", st.n_predict_default},
        {"kv", {{"k", st.sealkv_mode ? ggml_sealkv_mode_name(st.sealkv_mode) : ggml_type_name(st.cache_type_k)},
                {"v", st.sealkv_mode ? ggml_sealkv_mode_name(st.sealkv_mode) : ggml_type_name(st.cache_type_v)},
                {"sealkv", ggml_sealkv_mode_name(st.sealkv_mode)}}},
        {"kvmem", {{"enabled", st.kparams.enabled}, {"budget", st.kparams.budget}, {"gen_reserve", st.kparams.gen_reserve},
                   {"recall_strategy", kvmem::recall_strategy_name(options.recall_strategy)},
                   {"sink_tokens", st.kparams.sink_tokens}, {"recent_tokens", st.kparams.recent_tokens},
                   {"sink_source", sink_source}, {"recent_source", recent_source},
                   {"block_tokens", st.kparams.block_tokens}}},
        {"spec_type", kvmem::speculative_name(st.spec_algorithm)},
        {"vision", {{"enabled", !mmproj_path.empty()}, {"projector", mmproj_path}, {"gpu", mmproj_gpu},
                    {"dynamic", mmproj_dynamic},
                    {"residency", kvmem_vision_residency_name(options.vision_residency)},
                    {"device", mmproj_gpu ? (mmproj_device_name.empty() ? "auto" : mmproj_device_name) : "CPU"},
                    {"video_fps", video_fps}}},
        {"http", {{"host", host}, {"port", port}, {"timeout", options.timeout}, {"slots", options.parallel}}},
        {"auth", {{"enabled", !options.api_keys.empty()}, {"key_count", options.api_keys.size()}}},
        {"sources", config_sources}, {"unlisted_sources", "default"}
    };
    kvmem_diag("KVMEM_STARTUP requested=%s\n", startup.dump(-1, ' ', false, json::error_handler_t::replace).c_str());
    LOG_INF("srv    loading model %s\n", model_path.c_str());
    shared_model.reset(llama_model_load_from_file(model_path.c_str(), mparams));
    st.model = shared_model.get();
    if (!st.model) {
        fprintf(stderr, "failed to load model\n");
        return 1;
    }
    if (st.spec_algorithm == kvmem::SpeculativeAlgorithm::DFlash2 && llama_model_n_devices(st.model) > 1) {
        fprintf(stderr, "KVMEM_STARTUP_ERROR DFlash2 requires a single target GPU; select one device\n");
        return 1;
    }
    if (!lora_path.empty()) {
        adapter.reset(llama_adapter_lora_init(st.model, lora_path.c_str()));
        if (!adapter) return 1;
        if (llama_adapter_get_alora_n_invocation_tokens(adapter.get())) {
            fprintf(stderr, "activated LoRA requires per-request invocation handling; use a standard LoRA\n");
            return 1;
        }
    }
    st.vocab = llama_model_get_vocab(st.model);
    st.model_sampling_defaults = kvmem_load_model_sampling_defaults(st.model);
    if (st.model_sampling_defaults.has_metadata) {
        const auto & ms = st.model_sampling_defaults.params;
        LOG_INF("srv    GGUF sampling defaults: temp=%.4g top_p=%.4g top_k=%d min_p=%.4g repeat=%.4g present=%.4g freq=%.4g\n",
                ms.temp, ms.top_p, ms.top_k, ms.min_p, ms.penalty_repeat, ms.penalty_present, ms.penalty_freq);
    }
    json chat_template_caps = json::object();
    try {
        st.tmpls = common_chat_templates_init(st.model, chat_template);
        if (st.tmpls) {
            chat_template_caps = json::parse(common_chat_templates_get_caps(st.tmpls.get()).dump());
            kvmem_resolve_default_effort(chat_template_caps, st.template_kwargs);
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "invalid chat template: %s\n", e.what());
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t) n_ctx;
    cparams.n_batch = (uint32_t) st.n_batch;
    cparams.n_ubatch = options.ubatch > 0 ? options.ubatch : st.n_batch;
    if (options.threads > 0) cparams.n_threads = options.threads;
    if (options.threads_batch > 0) cparams.n_threads_batch = options.threads_batch;
    else if (options.threads > 0) cparams.n_threads_batch = options.threads;
    if (options.flash_attn_set) cparams.flash_attn_type = options.flash_attn;
    cparams.n_seq_max = 1;
    cparams.type_k = st.cache_type_k;
    cparams.type_v = st.cache_type_v;
    cparams.sealkv_mode = st.sealkv_mode;
    if (st.sealkv_mode != GGML_SEALKV_NONE) {
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    // Each server lane requests one logit row per batch without speculation.
    cparams.n_outputs_max = 1;
    if (st.spec_enabled) {
        const uint32_t n_out = (uint32_t) (1 + std::max(0, st.spec_n_max));
        cparams.n_outputs_max = n_out;
        cparams.n_outputs_max_per_seq = n_out;
        cparams.n_rs_seq = (uint32_t) std::max(0, st.spec_n_max);
    }
    std::shared_ptr<kvmem::HostKvStorage> shared_payload_storage;
    auto shared_graph_budget=std::make_shared<kvmem::GraphStatisticsBudget>(256u<<20);
    std::shared_ptr<llama_model> shared_draft_model;
    auto initialize_lane = [&](ServerState & st) {
        kvmem_execution_scope scope(st.execution.get());
        st.execution->graph_budget=shared_graph_budget;
        llama_kvmem_set_params(&st.kparams);
        // Retained packed checkpoints can move between lanes. With admission
        // enabled, RAM-only snapshots need the same account just like SSD
        // snapshots; otherwise a parked source fails native import on another lane.
        if (options.payload_disk_bytes || options.cache_min_tokens) {
            st.execution->payload_domains = options.parallel;
            st.execution->payload_storage = shared_payload_storage;
        }
        st.ctx = llama_init_from_model(st.model, cparams);
        if (!st.ctx) {
            fprintf(stderr, "KVMEM_STARTUP_ERROR failed to create context; check --ctx-size, KV types, --flash-attn and available memory\n");
            return false;
        }
        if (adapter) {
            auto * handle = adapter.get();
            if (llama_set_adapters_lora(st.ctx, &handle, 1, &lora_scale) != 0) {
                fprintf(stderr, "failed to apply LoRA to target context\n");
                return false;
            }
        }
        kvmem_diag("KVMEM_CONTEXT target threads=%d threads_batch=%d ubatch=%u flash_attn_requested=%s\n",
                llama_n_threads(st.ctx), llama_n_threads_batch(st.ctx), llama_n_ubatch(st.ctx),
                llama_flash_attn_type_name(cparams.flash_attn_type));
        if (st.spec_enabled) {
            kvmem_spec_opts sopts;
            sopts.algorithm = st.spec_algorithm;
            sopts.draft_model = st.spec_draft_model;
            sopts.n_max = st.spec_n_max;
            sopts.p_min = st.spec_p_min;
            sopts.n_gpu_layers = ngl;
            sopts.draft_gpu_layers = draft_ngl;
            sopts.n_ctx = n_ctx;
            sopts.n_batch = st.n_batch;
            sopts.n_ubatch = cparams.n_ubatch;
            sopts.n_threads = options.threads;
            sopts.n_threads_batch = options.threads_batch > 0 ? options.threads_batch : options.threads;
            if (options.flash_attn_set) sopts.flash_attn = options.flash_attn;
            sopts.kvmem_enabled = st.kparams.enabled;
            sopts.type_k = st.cache_type_k;
            sopts.type_v = st.cache_type_v;
            sopts.draft_type = st.spec_cache_type;
            if (!kvmem_spec_start(st.spec, st.model, st.ctx, sopts, shared_draft_model)) {
                return false;
            }
            if (st.spec_algorithm == kvmem::SpeculativeAlgorithm::DFlash2 && !shared_draft_model) {
                shared_draft_model = st.spec.init->shared_model();
            }
        }

        if ((st.kparams.payload_disk_bytes || options.cache_min_tokens) && !shared_payload_storage)
            shared_payload_storage = st.execution->payload_storage;
        if (st.kparams.payload_disk_bytes && !llama_kvmem_payload_budget()) {
            LOG_ERR("srv    KVMEM SSD RAM quota must hold a native working window including MTP\n");
            return false;
        }
        return true;
    };
    if (!initialize_lane(st)) return 1;
    std::vector<std::unique_ptr<ServerState>> additional_lanes;
    std::vector<ServerState *> lanes{&st};
    for (int lane = 1; lane < options.parallel; ++lane) {
        auto next = std::make_unique<ServerState>();
        next->model = st.model;
        next->vocab = st.vocab;
        next->kparams = st.kparams;
        next->n_batch = st.n_batch;
        next->n_predict_default = st.n_predict_default;
        next->sampling_overrides = st.sampling_overrides;
        next->model_sampling_defaults = st.model_sampling_defaults;
        next->query_last_fallback = st.query_last_fallback;
        next->query_max_tokens = st.query_max_tokens;
        next->query_replay_max_tokens = st.query_replay_max_tokens;
        next->query_replay_auto = st.query_replay_auto;
        next->model_name = st.model_name;
        next->cache_type_k = st.cache_type_k;
        next->cache_type_v = st.cache_type_v;
        next->sealkv_mode  = st.sealkv_mode;
        next->spec_cache_type = st.spec_cache_type;
        next->spec_enabled = st.spec_enabled;
        next->spec_algorithm = st.spec_algorithm;
        next->spec_draft_model = st.spec_draft_model;
        next->spec_n_max = st.spec_n_max;
        next->spec_p_min = st.spec_p_min;
        next->enable_thinking_default = st.enable_thinking_default;
        next->template_kwargs = st.template_kwargs;
        next->reasoning_budget_default = st.reasoning_budget_default;
        next->reasoning_budget_message = st.reasoning_budget_message;
        next->thinking_answer_reserve_default = st.thinking_answer_reserve_default;
        next->reasoning_loop_guard_default = st.reasoning_loop_guard_default;
        next->tmpls = common_chat_templates_init(st.model, chat_template);
        if (!initialize_lane(*next)) return 1;
        lanes.push_back(next.get());
        additional_lanes.push_back(std::move(next));
    }
    kvmem_lane_pool lane_pool(lanes.size());
    LOG_INF("srv    KVMEM lanes=%zu shared_model=1 context_per_lane=%d budget_per_lane=%u "
            "generation_reserve_per_lane=%u\n", lanes.size(), n_ctx, st.kparams.budget, st.kparams.gen_reserve);

    if (!mmproj_path.empty()) {
        try {
            if (image_min_tokens > 0 && image_max_tokens > 0 && image_min_tokens > image_max_tokens)
                throw std::invalid_argument("image-min-tokens exceeds image-max-tokens");
            st.vision = std::make_shared<kvmem_vision>(
                    st.model, mmproj_path, mmproj_gpu, mmproj_device,
                    image_min_tokens, image_max_tokens, options.threads, video_fps, mmproj_dynamic);
            for (auto * lane : lanes) lane->vision = st.vision;
        } catch (const std::exception & e) {
            fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }

    // Arm the multi-conversation host stores only now: the adapter refuses the
    // swap in configurations it cannot drain back from host RAM, and flash
    // attention is resolved inside llama_init_from_model, not at parse time.
    if (options.legacy_conversations && options.parallel == 1 && options.conversations > 1) {
        if (!llama_kvmem_store_swap_supported()) {
            LOG_WRN("srv    KVMEM --kvmem-conversations %d unavailable in this configuration; "
                    "using one host store\n", options.conversations);
        } else {
            st.conv_limits.max_stores = options.conversations;
            st.conv_limits.max_bytes = options.conversation_bytes;
            if (options.payload_disk_bytes) {
                try {
                    st.session_files = std::make_unique<kvmem_session_files>(
                        std::filesystem::u8path(options.payload_disk_dir),
                        kvmem_execution_spill_file(st.execution.get()));
                } catch (const std::exception & e) {
                    LOG_ERR("srv    KVMEM session cache initialization failed: %s\n", e.what()); return 1;
                }
                LOG_INF("srv    KVMEM session disk cache=%s quota=%llu bytes\n", st.session_files->directory().u8string().c_str(),
                    (unsigned long long)st.session_files->limit());
            }
            st.conv_active = st.conv_table.add(llama_kvmem_store_current());
            st.conv.emplace(st.conv_active, kvmem_conversation{});
            st.conv_table.touch(st.conv_active, ++st.conv_clock);
            llama_driver_publish_conversations(st);
            LOG_INF("srv    KVMEM conversations=%d host_bytes_max=%llu\n",
                    options.conversations, (unsigned long long) st.conv_limits.max_bytes);
            if (st.kparams.cpu_bytes) {
                LOG_WRN("srv    KVMEM CPU arena is per native runtime: groups=%d per_runtime=%.3f GiB; active/parked/inflight commitments are reported separately in /slots\n",
                        options.conversations, (double)st.kparams.cpu_bytes / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    std::unique_ptr<kvmem_lane_conversations> lane_conversations;
    if (options.enabled && (options.parallel > 1 || !options.legacy_conversations || options.conversations > 1)) {
        for (auto * lane : lanes) {
            kvmem_execution_scope execution(lane->execution.get());
            if (!llama_kvmem_store_swap_supported()) {
                LOG_ERR("srv    KVMEM retained histories require supported host KV switching (flash attention on)\n");
                return 1;
            }
            if (!llama_kvmem_store_compatible_with_execution(lanes[0]->execution.get())) {
                LOG_ERR("srv    KVMEM lanes need identical KV geometry; set an explicit --kvmem-budget\n");
                return 1;
            }
            lane->vision = st.vision;
        }
        lane_conversations = std::make_unique<kvmem_lane_conversations>(lanes, options.legacy_conversations ? options.conversations : int(options.sessions), options.conversation_bytes, !options.legacy_conversations, options.cache_min_tokens);
        LOG_INF("srv    KVMEM retention_groups=%u snapshot_records<=max(2*groups,lanes) lanes=%d cpu_budget_per_store=%llu\n",
                options.legacy_conversations ? unsigned(options.conversations) : options.sessions, options.parallel, (unsigned long long)st.kparams.cpu_bytes);
    }
    auto preparation_templates = common_chat_templates_init(st.model, chat_template);
    std::mutex preparation_templates_mutex;
    kvmem_server_metrics native_metrics;
    const auto metrics_started = std::time(nullptr);
    httplib::Server svr;
    svr.set_read_timeout(options.timeout, 0);
    svr.set_write_timeout(options.timeout, 0);
    const int http_workers = kvmem_configure_http_pool(svr, options.parallel, options.threads_http,
                                                       (st.kparams.enabled || options.parallel > 1) ? &lane_pool : nullptr);
    kvmem_diag("KVMEM_HTTP threads=%d max_threads=%d timeout=%d\n", http_workers, http_workers, options.timeout);
    svr.set_default_headers({
        {"Access-Control-Allow-Origin", "*"},
        {"Access-Control-Allow-Headers", "*"},
        {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
    });
    svr.Options(".*", [](const httplib::Request &, httplib::Response & res) {
        res.status = 204;
    });

    kvmem::monitor monitor;
    kvmem::monitor_hardware hardware;
    svr.Get("/monitor", [](const httplib::Request &, httplib::Response & res) { res.set_redirect("/monitor/"); });
    svr.Get("/api/monitor/snapshot", [&](const httplib::Request &, httplib::Response & res) {
        auto data = monitor.snapshot();
        data["hardware"] = hardware.snapshot();
        data["backend"] = "llamacpp";
        if (lane_conversations) {
            auto usage = lane_conversations->status();
            const auto storage = llama_kvmem_execution_storage_stats(lanes[0]->execution.get());
            usage["logical_payload_bytes"] = usage["native_logical_bytes"];
            usage["sharing_credit_bytes"] = usage["sharing_credit_lower_bound_bytes"];
            usage["host_payload_budget_bytes"] = storage.host_capacity;
            usage["disk_payload_budget_bytes"] = storage.disk_capacity;
            usage["disk_read_bytes"] = storage.read_bytes; usage["disk_written_bytes"] = storage.written_bytes;
            usage["disk_reads"] = storage.reads; usage["disk_writes"] = storage.writes; usage["disk_errors"] = storage.errors;
            usage["history_evictions"] = usage["evictions"];
            usage["sampling_scope"] = "committed_owner_metadata_with_live_physical_account";
            uint64_t state_bytes = 0, native_state_bytes = 0, metadata_staging_bytes = 0;
            json state_traffic = json::object();
            const auto accumulate = [&](const char * key, const NativeStateTraffic & traffic) {
                auto & total = state_traffic[key];
                if (total.is_null()) total = {{"records", uint64_t{0}}, {"bytes", uint64_t{0}}};
                total["records"] = total["records"].get<uint64_t>() + traffic.records.load();
                total["bytes"] = total["bytes"].get<uint64_t>() + traffic.bytes.load();
            };
            std::set<const MultimodalCheckpointAccounting*> accounts;
            for (const auto* lane : lanes) if (accounts.insert(lane->mm_checkpoint_accounting.get()).second) {
                const auto account = lane->mm_checkpoint_accounting;
                accumulate("created", account->created);
                accumulate("spilled", account->spilled);
                accumulate("hot_reads", account->hot_reads);
                accumulate("cold_reads", account->cold_reads);
                state_bytes += account->used();
                metadata_staging_bytes += account->live_bytes.load();
                if (const auto storage = account->storage()) native_state_bytes += storage->charged_bytes();
            }
            usage["native_state_traffic"] = std::move(state_traffic);
            usage["physical_checkpoint_bytes"] = state_bytes;
            usage["checkpoint_bytes_scope"] = "Q_native_record_ram_plus_metadata_and_transient_staging; excludes_KV_H; not_process_RSS";
            usage["checkpoint_native_record_ram_bytes"] = native_state_bytes;
            usage["checkpoint_metadata_staging_bytes"] = metadata_staging_bytes;
            usage["checkpoint_component_scope"] = "subsets_of_physical_checkpoint_bytes; SSD_in_shared_D";
            const auto captures = llama_kvmem_get_snapshot_stats();
            usage["captured_packed_k_bytes"] = captures.packed_k_bytes;
            usage["captured_packed_v_bytes"] = captures.packed_v_bytes;
            usage["captured_native_state_bytes"] = captures.native_state_bytes;
            usage["snapshot_attention_capture_us"] = captures.attention_capture_us;
            usage["snapshot_native_capture_us"] = captures.native_capture_us;
            usage["snapshot_image_allocate_us"] = captures.image_allocate_us;
            usage["snapshot_image_write_us"] = captures.image_write_us;
            usage["snapshot_image_read_us"] = captures.image_read_us;
            usage["snapshot_attention_restore_us"] = captures.attention_restore_us;
            usage["snapshot_timing_scope"] = "process_wall_us; image_write=worker_spill_frame; image_read=hot_borrow_or_validated_cold_read";
            usage["capture_scope"] = "process_successful_host_captures_target_and_draft; excludes_aliases_and_failed_transfers";
            data["kvmem"] = std::move(usage);
        }
        res.set_header("Cache-Control", "no-store");
        res.set_content(data.dump(), "application/json");
    });
    std::unordered_set<std::string> ui_paths;
    if (!kvmem_mount_ui(svr, ui_dir, no_ui, argv[0], &ui_paths)) return 1;
    kvmem_install_auth(svr, options.api_keys, std::move(ui_paths));
    if (!mcp_config.empty()) {
        try {
            kvmem_install_mcp(svr, mcp_config, port, !options.api_keys.empty());
        } catch (const std::exception & e) {
            fprintf(stderr, "MCP startup failed: %s\n", e.what());
            return 1;
        }
    }
    const int generation_limit = n_ctx;
    startup["context_actual"] = llama_n_ctx(st.ctx);
    startup["batch_actual"] = llama_n_batch(st.ctx);
    startup["ubatch_actual"] = llama_n_ubatch(st.ctx);
    startup["threads_actual"] = llama_n_threads(st.ctx);
    startup["threads_batch_actual"] = llama_n_threads_batch(st.ctx);
    startup["flash_attn_requested"] = llama_flash_attn_type_name(cparams.flash_attn_type);
    startup["generation_limit"] = generation_limit;
    startup["default_max_tokens"] = st.n_predict_default > 0 ? std::min(st.n_predict_default, generation_limit) : -1;
    startup["http"]["threads"] = http_workers;
    startup["http"]["max_threads"] = http_workers;
    if (!config_sources.contains("--threads-batch") && options.threads > 0)
        startup["sources"]["--threads-batch"] = "inherited:--threads";
    if (!config_sources.contains("--ubatch-size")) startup["sources"]["--ubatch-size"] = "inherited:--batch-size";
    json kwargs = json::object();
    for (const auto & item : st.template_kwargs) kwargs[item.first] = json::parse(item.second);
    const auto thinking_params = kvmem_ui_sampling(true, st.sampling_overrides, st.model_sampling_defaults);
    const auto plain_params = kvmem_ui_sampling(false, st.sampling_overrides, st.model_sampling_defaults);
    auto default_params = st.enable_thinking_default ? thinking_params : plain_params;
    default_params["n_predict"] = startup["default_max_tokens"];
    default_params["max_tokens"] = default_params["n_predict"];
    // 1:1 upstream /props extras (server-context.cpp get_res_props).
    // 中文：除 kvmem 扩展字段外，补齐上游 /props 的标准字段（bos/eos token、模板能力等）
    std::string bos_token_str, eos_token_str;
    if (st.vocab != nullptr) {
        const llama_token bos_id = llama_vocab_bos(st.vocab);
        const llama_token eos_id = llama_vocab_eos(st.vocab);
        if (bos_id >= 0) bos_token_str = token_piece(st.vocab, bos_id);
        if (eos_id >= 0) eos_token_str = token_piece(st.vocab, eos_id);
    }
    json props = {
        // upstream get_res_props fields
        // 中文：上游 /props 返回的标准字段，UI 依赖这些键渲染模型信息
        {"default_generation_settings", {{"params", default_params}, {"n_ctx", n_ctx}}},
        {"total_slots", options.parallel},
        {"model_alias", st.model_name},
        // kvmem's llama.cpp predates llama_model_ftype_name(); keep the field for UI parity.
        // 中文：当前 kvmem 的 llama.cpp 尚无 llama_model_ftype_name()，保留空字段以兼容上游 UI 展示
        {"model_ftype", ""},
        {"model_path", model_path},
        {"lora", lora_path.empty() ? json(nullptr) : json{{"path", lora_path}, {"scale", lora_scale}}},
        {"modalities", {{"vision", st.vision != nullptr}, {"audio", false},
                        {"video", st.vision && options.parallel == 1 && st.vision->supports_video()}}},
        {"media_marker", mtmd_default_marker()},
        {"endpoint_slots", true}, {"endpoint_props", false}, {"endpoint_metrics", options.metrics},
        {"ui", !no_ui},
        {"ui_settings", json::object()},
        {"chat_template", common_chat_templates_source(st.tmpls.get())},
        {"chat_template_caps", chat_template_caps},
        {"bos_token", bos_token_str},
        {"eos_token", eos_token_str},
        {"build_info", std::string(llama_build_info())},
        {"is_sleeping", false},
        {"cors_proxy_enabled", false},
        // kvmem extensions (kept for existing clients)
        // 中文：kvmem 扩展字段，保留以兼容既有客户端
        {"role", "model"}, {"model_name", st.model_name},
        {"kvmem", {{"generation_limit", generation_limit},
            {"defaults", {{"enable_thinking", st.enable_thinking_default},
                          {"reasoning_budget_tokens", st.reasoning_budget_default}, {"chat_template_kwargs", kwargs}}},
            {"sampling", {{"thinking", thinking_params}, {"non_thinking", plain_params}}}}}
    };
    // Publish physical device identities from the loaded model, not from machine
    // enumeration order. A zero-load inference device remains part of the service.
    json monitor_devices = json::array();
    std::set<ggml_backend_dev_t> inference_devices;
    const auto add_monitor_device = [&](ggml_backend_dev_t device) {
        if (!device || ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU ||
            !inference_devices.insert(device).second) return;
        ggml_backend_dev_props info{};
        ggml_backend_dev_get_props(device, &info);
        monitor_devices.push_back({{"name", info.description ? info.description : info.name},
            {"pci_bus_id", info.device_id ? json(info.device_id) : json(nullptr)}});
    };
    if (mparams.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        for (int i = 0; i < llama_model_n_devices(st.model); ++i)
            add_monitor_device(llama_model_get_device(st.model, i));
    } else {
        for (int i = 0; i < llama_model_n_layer(st.model); ++i) add_monitor_device(kvmem_model_layer_device(st.model, i));
        add_monitor_device(kvmem_model_layer_device(st.model, -1));
    }
    props["execution"] = {{"monitor_devices", monitor_devices},
        {"mode", monitor_devices.size() < 2 ? "single" : mparams.split_mode == LLAMA_SPLIT_MODE_TENSOR ? "tensor" : "layer"}};
    props["kvmem"]["vision"] = startup["vision"];
    props["kvmem"]["parallel"] = options.parallel;
    props["kvmem"]["enabled"] = options.enabled;
    props["kvmem"]["block_tokens"] = st.kparams.block_tokens;
    props["kvmem"]["sink_tokens"] = st.kparams.sink_tokens;
    props["kvmem"]["recent_tokens"] = st.kparams.recent_tokens;
    props["kvmem"]["sink_source"] = sink_source;
    props["kvmem"]["recent_source"] = recent_source;
    props["kvmem"]["retained_sessions_limit"] = options.enabled && !options.legacy_conversations ? json(options.sessions) : json(nullptr);
    if (options.legacy_conversations) {
        props["kvmem"]["conversations_requested"] = requested_conversations;
        props["kvmem"]["conversations"] = options.conversations;
    }
    props["kvmem"]["conversation_cpu_bytes"] = st.kparams.cpu_bytes;
    props["kvmem"]["conversation_bytes_max"] = options.conversation_bytes;
    // The legacy single-lane capability can degrade to one store.
    if (st.conv_limits.max_stores > 1) {
        props["kvmem"]["conversations"] = st.conv_limits.max_stores;
    }
    svr.Get("/props", [props, &lane_conversations, &st, &lanes](const httplib::Request &, httplib::Response & res) {
        auto current = props;
        kvmem::SpeculativeStatistics total;
        for (const auto * lane : lanes) total.add(lane->spec.telemetry->snapshot());
        current["speculative"] = kvmem::speculative_json<json>(st.spec.config,
            {{kvmem::SpeculativeAlgorithm::Mtp, kvmem_server_mtp_max_draft_tokens, false, false, 8, 8, "optional_gguf"},
             {kvmem::SpeculativeAlgorithm::DFlash2, kvmem_server_dflash2_max_draft_tokens, false, false, 8, 1, "required_gguf"}}, total);
        if (lane_conversations) current["kvmem"]["usage"] = lane_conversations->status();
        res.set_header("Cache-Control", "no-store");
        res.set_content(current.dump(), "application/json");
    });
    svr.Get("/metrics", [&](const httplib::Request &, httplib::Response & res) {
        if (!options.metrics) {
            res.status = 501;
            res.set_content(json{{"error", {{"code", 501}, {"type", "not_supported_error"},
                {"message", "This server does not support metrics endpoint. Start it with `--metrics`"}}}}.dump(), "application/json");
            return;
        }
        res.set_header("Process-Start-Time-Unix", std::to_string(metrics_started));
        res.set_header("Cache-Control", "no-store");
        res.set_content(native_metrics.render(true),
                "text/plain; version=0.0.4; charset=utf-8");
    });
    svr.Get("/health", [](const httplib::Request &, httplib::Response & res) {
        res.set_content("{\"status\":\"ok\"}", "application/json");
    });
    // A short-lived status lock keeps polling independent of inference.
    svr.Get("/slots", [&](const httplib::Request & req, httplib::Response & res) {
        res.set_header("Cache-Control", "no-store");
        json slots = json::array();
        bool all_busy = true;
        for (size_t lane = 0; lane < lanes.size(); ++lane) {
            const auto & st = *lanes[lane];
            const auto progress = st.progress.snapshot();
            const bool busy = progress.busy;
            json slot = {
                {"id", lane},
                {"n_ctx", n_ctx},
                {"speculative", st.spec.ok},
                {"is_processing", busy},
                {"id_task", progress.task},
                {"n_prompt_tokens", progress.prompt},
                {"n_prompt_tokens_processed", progress.processed},
                {"n_prompt_tokens_cache", progress.cached},
                {"params", progress.params.empty() ? default_params : progress.params},
                {"next_token", json::array({
                    {
                        {"has_next_token", busy},
                        {"has_new_line", false},
                        {"n_remain", busy ? std::max(0, progress.limit - progress.generated) : 0},
                        {"n_decoded", progress.generated},
                    }
                })},
                {"prompt", ""},
                {"generated", ""},
            };
            // Conversation counters belong to this lane.
            if (st.conv_limits.max_stores > 1) {
                const auto conv = st.conv_stats.snapshot();
                slot["kvmem"] = {{"conversations", {
                    {"count", conv.count},
                    {"max", conv.max},
                    {"active", conv.active},
                    {"bytes", conv.bytes},
                    {"bytes_max", conv.bytes_max},
                    {"extends", conv.extends},
                    {"forks", conv.forks},
                    {"refusals", conv.refusals},
                    {"resets", conv.resets},
                    {"evictions", conv.evictions},
                    {"switches", conv.switches}}}};
                auto & sessions = slot["kvmem"]["conversations"];
                sessions["disk_bytes"] = conv.disk_bytes;
                sessions["disk_bytes_max"] = conv.disk_bytes_max;
                sessions["spills"] = conv.spills;
                sessions["restores"] = conv.restores;
                sessions["disk_errors"] = conv.disk_errors;
            }
            if (lane_conversations) slot["kvmem"]["conversations"] = lane_conversations->status((int)lane);
            const auto storage = llama_kvmem_execution_storage_stats(st.execution.get());
            slot["kvmem"]["storage"] = {
                {"host_payload_bytes", storage.host_bytes}, {"host_payload_budget_bytes", storage.host_capacity},
                {"disk_payload_bytes", storage.disk_bytes}, {"disk_payload_budget_bytes", storage.disk_capacity},
                {"disk_read_bytes", storage.read_bytes}, {"disk_written_bytes", storage.written_bytes},
                {"disk_reads", storage.reads}, {"disk_writes", storage.writes}, {"disk_errors", storage.errors}};
            all_busy = all_busy && busy;
            slots.push_back(std::move(slot));
        }
        if (all_busy && req.has_param("fail_on_no_slot")) {
            res.status = 503;
            res.set_content(json{{"error", json{
                {"code", 503},
                {"message", "no slot available"},
                {"type", "unavailable_error"},
            }}}.dump(), "application/json");
            return;
        }
        res.set_content(slots.dump(), "application/json");
    });
    svr.Get("/v1/models", [&](const httplib::Request &, httplib::Response & res) {
        json j = {
            {"object", "list"},
            {"data", json::array({json{
                {"id", st.model_name},
                {"name", st.model_name},
                {"object", "model"},
                {"status", {{"value", "loaded"}}},
                {"meta", {
                    {"n_ctx", llama_n_ctx(st.ctx)},
                    {"n_ctx_train", llama_model_n_ctx_train(st.model)},
                    {"n_embd", llama_model_n_embd(st.model)},
                }},
            }})},
        };
        res.set_content(j.dump(), "application/json");
    });
    svr.Get("/v1/kv/capabilities", [&](const httplib::Request &, httplib::Response & res) {
        res.set_header("Cache-Control", "no-store");
        const auto j = kvmem_vision_capabilities_json(
            bool(lane_conversations),
            st.vision != nullptr,
            llama_n_ctx(st.ctx),
            st.kparams.budget,
            st.kparams.enabled,
            kvmem_vision_residency_name(options.vision_residency),
            st.vision ? st.vision->cache_bytes() : 0);
        res.set_content(j.dump(), "application/json");
    });
    svr.Post("/v1/vision/preencode", [&](const httplib::Request & req, httplib::Response & res) {
        res.set_header("Cache-Control", "no-store");
        if (!st.vision) {
            res.status = 503;
            res.set_content(json{{"ok", false}, {"error", "vision projector not loaded"}}.dump(), "application/json");
            return;
        }
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json{{"ok", false}, {"error", e.what()}}.dump(), "application/json");
            return;
        }
        std::string data_url, err;
        if (!kvmem_parse_preencode_request(body, data_url, err)) {
            res.status = 400;
            res.set_content(json{{"ok", false}, {"error", err}}.dump(), "application/json");
            return;
        }
        std::vector<std::vector<uint8_t>> media_files;
        try {
            const std::string synthetic = kvmem_build_preencode_media_body(data_url);
            (void) kvmem_parse_media_messages(synthetic, /* allow_images */ true, /* allow_video */ false, media_files);
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json{{"ok", false}, {"error", e.what()}}.dump(), "application/json");
            return;
        }
        if (media_files.size() != 1 || media_files[0].empty()) {
            res.status = 400;
            res.set_content(json{{"ok", false}, {"error", "decoded image payload is empty"}}.dump(), "application/json");
            return;
        }
        const auto should_preempt = [&]() -> bool {
            return lane_pool.has_active_or_waiting() ||
                (req.is_connection_closed && req.is_connection_closed());
        };
        try {
            const auto out = st.vision->preencode_image(media_files[0], should_preempt);
            json payload = {
                {"ok", !out.preempted},
                {"preempted", out.preempted},
                {"cached", out.cached},
                {"tokens", out.tokens},
                {"encode_ms", out.encode_ms},
                {"cache_bytes", st.vision->cache_bytes()},
            };
            res.set_content(payload.dump(), "application/json");
        } catch (const std::invalid_argument & e) {
            res.status = 400;
            res.set_content(json{{"ok", false}, {"error", e.what()}}.dump(), "application/json");
        } catch (const std::exception & e) {
            res.status = 500;
            res.set_content(json{{"ok", false}, {"error", e.what()}}.dump(), "application/json");
        }
    });

    // Diagnostic: dump each /v1/responses request, and the Chat Completions body
    // it converts to, into $KVMEM_DBG_DIR. A client whose request this server
    // only half-understands is invisible on the wire -- it gets a well-formed but
    // empty response -- so seeing the exact bytes a client sends is the only way
    // to tell which item shape it uses. Every request gets its own numbered pair,
    // so a multi-turn exchange (tool call, then the tool result sent back) reads
    // in order. Unset KVMEM_DBG_DIR = no-op, which is the normal case.
    const auto kvmem_debug_dump = [seq = std::make_shared<std::atomic<int>>(0)](
            const char * name, const std::string & data) {
        const char * dir = std::getenv("KVMEM_DBG_DIR");
        if (dir == nullptr || *dir == '\0') {
            return;
        }
        char prefix[32];
        std::snprintf(prefix, sizeof(prefix), "%03d-", ++*seq);
        const std::string path = std::string(dir) + "/" + prefix + name;
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(data.data(), (std::streamsize) data.size());
        std::fprintf(stderr, "[KVMEM_DBG] wrote %s (%zu bytes)\n", path.c_str(), data.size());
        std::fflush(stderr);
    };

    kvmem::GeneratedHistory generated_history;
    auto handle_chat = [&](const httplib::Request & req, httplib::Response & res) {
        auto request_metrics = std::make_shared<kvmem_metrics_lease>(native_metrics);
        const auto monitor_id = monitor.begin(req.path);
        // The synchronous scope covers validation and non-streaming completion. Streaming
        // transfers finalization to httplib's resource releaser, including failed writes.
        bool monitor_stream = false;
        struct monitor_scope {
            kvmem::monitor & state; std::string id; const httplib::Request & req;
            httplib::Response & res; bool & streaming;
            ~monitor_scope() {
                if (!streaming) state.finish(id,
                    req.is_connection_closed && req.is_connection_closed() ? "disconnected" :
                    res.status >= 400 || std::uncaught_exceptions() ? "error" : "completed");
            }
        } monitoring{monitor, monitor_id, req, res, monitor_stream};
        const std::time_t created = std::time(nullptr);
        // /v1/responses reuses this handler: convert the Responses request to
        // Chat Completions first, then select the Responses output shape below.
        const bool is_responses = req.path == "/v1/responses" || req.path == "/responses";
        std::string body_text = req.body;
        if (is_responses) {
            kvmem_debug_dump("responses-raw.json", req.body);
            try {
                body_text = kvmem_responses_to_chatcmpl(req.body);
            } catch (const std::exception & e) {
                res.status = 400;
                res.set_content(json{{"error", e.what()}}.dump(), "application/json");
                return;
            }
            kvmem_debug_dump("responses-converted.json", body_text);
        } else {
            kvmem_debug_dump("chatcmpl-raw.json", req.body);
        }        json body;
        std::vector<std::vector<uint8_t>> media_files;
        try {
            body = json::parse(kvmem_parse_media_messages(body_text, st.vision != nullptr,
                                                        st.vision && options.parallel == 1 && st.vision->supports_video(), media_files));
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
            return;
        }
        ChatRequest cr;
        monitor.update(monitor_id, {{"has_media", !media_files.empty()}});
        cr.max_tokens = st.n_predict_default;
        cr.enable_thinking = st.enable_thinking_default;
        cr.template_kwargs = st.template_kwargs;
        cr.reasoning_budget_tokens = st.reasoning_budget_default;
        cr.reasoning_budget_message = st.reasoning_budget_message;
        cr.answer_reserve_tokens = st.thinking_answer_reserve_default;
        cr.reasoning_loop_guard = st.reasoning_loop_guard_default;
        std::string err;
        if (!parse_chat_request(body, cr, err) ||
            !kvmem_output_limit(body, generation_limit, cr.max_tokens, err)) {
            res.status = 400;
            res.set_content(json{{"error", err}}.dump(), "application/json");
            return;
        }
        kvmem_resolve_thinking_effort(chat_template_caps, cr.enable_thinking, cr.template_kwargs);
        if (body.contains("cache_reset") && !body["cache_reset"].is_boolean()) {
            res.status = 400;
            res.set_content("{\"error\":\"cache_reset must be a boolean\"}", "application/json");
            return;
        }

        cr.sampling = kvmem_chat_sampling_defaults(cr.enable_thinking, st.model_sampling_defaults);
        if (!kvmem_chat_sampling_override(st.sampling_overrides, cr.sampling, err) ||
            !kvmem_chat_sampling_override(body, cr.sampling, err)) {
            res.status = 400;
            res.set_content(json{{"error", err}}.dump(), "application/json");
            return;
        }

        const auto cancelled = [&req] { return req.is_connection_closed && req.is_connection_closed(); };
        request_metrics->queue();
        monitor.update(monitor_id, {{"status", "queued"}, {"limit", cr.max_tokens}});
        // Complete-context requests carry their own history. Client cache
        // affinity is not an ordered-state handle or a scheduling lock.
        auto ticket = lane_pool.enqueue();
        auto cache_reference = lane_conversations ? lane_conversations->pin(cr.conversation_id) : nullptr;
        if (!lane_pool.wait_turn(ticket, cancelled)) return;
        monitor.update(monitor_id, {{"status", "processing"}});

        common_chat_templates_inputs inputs;
        inputs.messages = cr.msgs;
        inputs.tools = cr.tools;
        inputs.tool_choice = cr.tool_choice;
        inputs.grammar = cr.grammar;
        inputs.json_schema = cr.json_schema;
        inputs.add_generation_prompt = true;
        inputs.use_jinja = true;
        inputs.enable_thinking = cr.enable_thinking;
        inputs.chat_template_kwargs = cr.template_kwargs;
        // llama-server default: extract <think> into delta.reasoning_content.
        // NONE leaves thinking in content, so OpenCode TUI never classifies it.
        inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        if (cr.parallel_tool_calls_set) {
            inputs.parallel_tool_calls = cr.parallel_tool_calls;
        } else {
            const common_json caps = common_chat_templates_get_caps(preparation_templates.get());
            inputs.parallel_tool_calls = caps.value("supports_parallel_tool_calls", false);
        }
        common_chat_params formatted;
        try {
            std::lock_guard<std::mutex> preparation(preparation_templates_mutex);
            formatted = common_chat_templates_apply(preparation_templates.get(), inputs);
        } catch (const std::exception & e) {
            res.status = 400;
            std::string message = std::string("chat template: ") + e.what();
            const auto levels = chat_template_caps.find("reasoning_effort_levels");
            const auto effort = cr.template_kwargs.find("reasoning_effort");
            if (levels != chat_template_caps.end() && !levels->empty() && effort != cr.template_kwargs.end()
                    && std::find(levels->begin(), levels->end(), json::parse(effort->second)) == levels->end()) {
                message += ". Supported reasoning_effort values: " + levels->dump();
            }
            res.set_content(json{{"error", message}}.dump(), "application/json");
            return;
        }
        const std::string prompt = formatted.prompt.str();
        std::string history_key;
        size_t history_rows = 0;
        std::shared_ptr<kvmem_prompt> parsed_prompt;
        std::vector<kvmem::GeneratedHistory::MediaSpan> incoming_media;
        try {
            const std::string marker = media_files.empty() ? std::string() : std::string(kvmem_vision_media_marker());
            std::vector<std::string> media_identities;
            if (!media_files.empty()) {
                const std::string media_opts = "min=" + std::to_string(image_min_tokens) +
                        ";max=" + std::to_string(image_max_tokens) +
                        ";fps=" + std::to_string(video_fps);
                media_identities.reserve(media_files.size());
                for (const auto & file : media_files) {
                    media_identities.push_back(kvmem::media_fingerprint("media", file.data(), file.size(), media_opts));
                }
            }
            bool media_ok = media_files.empty() ||
                    (st.vision != nullptr && !marker.empty() &&
                     kvmem::GeneratedHistory::find_marker_media(prompt, marker, media_identities, incoming_media));
            if (st.kparams.enabled && media_ok &&
                    (cr.msgs.back().role == "user" || cr.msgs.back().role == "tool")) {
                size_t domain = 0;
                if (!options.api_keys.empty()) {
                    auto key = req.get_header_value("Authorization");
                    if (key.empty()) key = req.get_header_value("X-Api-Key");
                    if (key.compare(0, 7, "Bearer ") == 0) key.erase(0, 7);
                    domain = std::find(options.api_keys.begin(), options.api_keys.end(), key) - options.api_keys.begin();
                }
                history_key = std::to_string(domain) + "\n";
                std::vector<size_t> assistant_ends;
                const bool allow_lookup = !body.value("cache_reset", false) && cr.query_begin < 0 && cr.query_end < 0;
                size_t next_media = 0;
                for (const auto & msg : cr.msgs) {
                    history_key += history_message(msg, media_files.empty() ? nullptr : &media_identities,
                            media_files.empty() ? nullptr : &next_media, marker);
                    if (allow_lookup && msg.role == "assistant") assistant_ends.push_back(history_key.size());
                }
                if (!media_files.empty() && next_media != media_identities.size()) {
                    history_key.clear();
                    incoming_media.clear();
                } else {
                    for (const auto & prefix : generated_history.candidates(history_key, assistant_ends)) {
                        if (!kvmem::GeneratedHistory::verify_prefix_bytes(
                                *prefix, prompt, std::numeric_limits<size_t>::max())) continue;
                        const auto match = kvmem::GeneratedHistory::match_prefix_media(
                                prefix->text.size(), prefix->media, incoming_media);
                        if (!match.ok) continue;
                        int limit = cr.max_tokens;
                        std::string reason;
                        if (media_files.empty()) {
                            std::vector<llama_token> suffix;
                            if (history_suffix(st.vocab, formatted, prompt, prefix->text, suffix) &&
                                    kvmem_resolve_output_limit(generation_limit, prefix->ids.size() + suffix.size(), limit, reason)) {
                                auto effective = prefix->ids;
                                effective.insert(effective.end(), suffix.begin(), suffix.end());
                                parsed_prompt = std::make_shared<kvmem_prompt>(effective);
                                history_rows = prefix->ids.size();
                                break;
                            }
                        } else if (st.vision) {
                            size_t part_limit = 0;
                            if (!history_seam_part_limit(formatted, prefix->text.size(), part_limit)) continue;
                            const std::vector<std::vector<uint8_t>> prefix_files(
                                    media_files.begin(),
                                    media_files.begin() + (ptrdiff_t) match.prefix_media_count);
                            const std::vector<std::vector<uint8_t>> suffix_files(
                                    media_files.begin() + (ptrdiff_t) match.prefix_media_count,
                                    media_files.end());
                            auto spliced = st.vision->splice_generated_prefix(
                                    st.vocab, *prefix, prefix_files, prompt.substr(prefix->text.size()),
                                    suffix_files, part_limit);
                            if (spliced &&
                                    kvmem_resolve_output_limit(generation_limit, spliced->tokens.size(), limit, reason)) {
                                parsed_prompt = std::move(spliced);
                                history_rows = prefix->ids.size();
                                break;
                            }
                        }
                    }
                }
            }
            if (!parsed_prompt) parsed_prompt = media_files.empty()
                ? std::make_shared<kvmem_prompt>(llama_driver_tokenize(st.vocab, prompt, true))
                : st.vision->tokenize(prompt, media_files);
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
            return;
        }
        auto toks = parsed_prompt->tokens;
        auto publish_history = [&generated_history, history_key = std::move(history_key),
                incoming_media = std::move(incoming_media), parsed_prompt,
                vocab = st.vocab](const common_chat_msg & assistant, const std::string & rendered_prompt,
                const std::string & content, const std::vector<llama_token> & gen) {
            if (history_key.empty() || gen.empty() || assistant.empty()) return;
            auto key = history_key + history_message(assistant);
            size_t offset = 0;
            for (const auto id : gen) {
                const auto piece = common_token_to_piece(vocab, id, true);
                if (piece.empty() || content.compare(offset, piece.size(), piece) != 0) {
                    generated_history.mark_ambiguous(std::move(key));
                    return;
                }
                offset += piece.size();
            }
            if (offset != content.size()) {
                generated_history.mark_ambiguous(std::move(key));
                return;
            }
            kvmem::GeneratedHistory::Prefix prefix{rendered_prompt + content, parsed_prompt->tokens, {}};
            if (!incoming_media.empty()) {
                const auto ranges = parsed_prompt->media_ranges();
                if (ranges.size() != incoming_media.size()) {
                    generated_history.mark_ambiguous(std::move(key));
                    return;
                }
                prefix.media = incoming_media;
                for (size_t i = 0; i < ranges.size(); ++i) {
                    prefix.media[i].token_begin = ranges[i].first;
                    prefix.media[i].token_end = ranges[i].second;
                }
            }
            prefix.ids.insert(prefix.ids.end(), gen.begin(), gen.end());
            generated_history.publish(std::move(key), std::move(prefix));
        };
        if (toks.empty()) {
            res.status = 400;
            res.set_content("{\"error\":\"empty prompt\"}", "application/json");
            return;
        }
        if (!kvmem_resolve_output_limit(generation_limit, toks.size(), cr.max_tokens, err)) {
            res.status = 400;
            res.set_content(json{{"error", err}}.dump(), "application/json");
            return;
        }
        monitor.update(monitor_id, {{"limit", cr.max_tokens}});
        try {
            llama_driver_validate_capacity(st, *parsed_prompt, (int) toks.size());
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
            return;
        }
        // Sampler construction and its probe sit here, above the conversation
        // mapping, because both of their failures answer 400. They read cr,
        // formatted, st.model and st.spec only, none of which the mapping
        // below touches.
        common_params_sampling sparams = make_chat_sampling(st.vocab, formatted, cr, chat_template_caps);
        if (!kvmem_chat_reasoning_budget_supported(sparams, cr.enable_thinking, err)) {
            res.status = 400;
            res.set_content(json{{"error", err}}.dump(), "application/json");
            return;
        }
        bool use_spec = st.spec.ok;
        if (use_spec && !sparams.grammar.empty()) {
            try {
                common_params_sampling probe = sparams;
                common_sampler_ptr test(common_sampler_init(st.model, probe));
                if (!test) {
                    use_spec = false;
                }
            } catch (const std::exception & e) {
                fprintf(stderr, "KVMEM_TRACE spec sampler init failed (%s); greedy fallback\n", e.what());
                use_spec = false;
            }
        }
        if (st.spec.ok && !use_spec) {
            res.status = 400;
            res.set_content("{\"error\":\"MTP sampler could not initialize for this request\"}", "application/json");
            return;
        }
        if (!use_spec) {
            try {
                common_sampler_ptr probe(common_sampler_init(st.model, sparams));
                if (!probe) throw std::runtime_error("sampler initialization failed");
            } catch (const std::exception & e) {
                res.status = 400;
                res.set_content(json{{"error", e.what()}}.dump(), "application/json"); return;
            }
        }
        auto operation = std::make_shared<kvmem_lane_conversations::operation>();
        operation->kv_pin = body.contains("kv_pin") && body["kv_pin"].is_boolean() && body["kv_pin"].get<bool>();
        operation->skip_checkpoint = body.contains("strata_checkpoint") && body["strata_checkpoint"].is_boolean() && !body["strata_checkpoint"].get<bool>();
        const bool discover_shared = !operation->skip_checkpoint && (!cr.msgs.empty() && cr.msgs.back().role == "user");
        size_t prepare_begin = lane_conversations
            ? lane_conversations->preview(*parsed_prompt, cr.conversation_id, body.value("cache_reset", false), cache_reference, discover_shared) : 0;
        std::shared_ptr<kvmem_lane_pool::lease> lease;
        try {
            for (;;) {
                if (st.vision && parsed_prompt->has_media()) st.vision->prepare(*parsed_prompt, prepare_begin, cancelled);
                monitor.update(monitor_id, {{"status", "queued"}});
                lease = lane_pool.acquire(ticket, cancelled, [&](const std::vector<bool> & busy, bool reserve) {
                    if (lane_conversations) return lane_conversations->select(*parsed_prompt, cr.conversation_id,
                            body.value("cache_reset", false), busy, reserve, *operation, discover_shared);
                    for (size_t lane = 0; lane < busy.size(); ++lane) if (!busy[lane]) return (int)lane;
                    return -1;
                });
                if (lease || cancelled()) break;
                prepare_begin = operation->prepare_begin;
                monitor.update(monitor_id, {{"status", "processing"}});
            }
        } catch (const std::exception & e) {
            if (cancelled()) return;
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json"); return;
        }
        if (!lease) return;
        request_metrics->admit();
        ServerState & st = *lanes[lease->index];
        std::shared_ptr<kvmem_server_slot_guard> slot;
        try {
            slot = std::make_shared<kvmem_server_slot_guard>(st.mu, st.progress, [lease, operation, &st, &lane_conversations] {
                kvmem_execution_scope execution(st.execution.get());
                if (lane_conversations) lane_conversations->finish(*operation, st);
                else {
                    llama_driver_finish(st);
                    if (st.active_prompt) st.active_prompt->release_media();
                }
                lease->release();
            });
        } catch (...) {
            if (lane_conversations) lane_conversations->finish(*operation, st);
            throw;
        }
        kvmem_execution_scope execution(st.execution.get());
        res.set_header("X-KVMem-Lane", std::to_string(lease->index));
        if (cancelled()) return;
        st.mm_reset_requested = body.value("cache_reset", false);
        st.turn_conversation_id = cr.conversation_id;
        try {
            if (lane_conversations) lane_conversations->attach(*operation, st, cr.conversation_id);
            else if (st.session_files) llama_driver_begin_disk_request(st, *parsed_prompt, cr.conversation_id, cr.max_tokens);
            else llama_driver_begin_request(st, *parsed_prompt, cr.conversation_id);
            if (lane_conversations) lane_conversations->reserve_payload(*operation, st, *parsed_prompt, cr.max_tokens);
            else llama_driver_check_payload_budget(st, *parsed_prompt, cr.max_tokens);
        } catch (const std::exception & e) {
            res.status = 503;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json"); return;
        }
        st.active_prompt = parsed_prompt;
        const auto graph_messages=llama_driver_graph_messages(st,inputs,formatted,*parsed_prompt);
        kvmem_diag("KVMEM_TRACE graph_messages spans=%zu structured=%zu\n",graph_messages.size(),inputs.messages.size());
        llama_kvmem_set_graph_messages(graph_messages);
        st.mm_root_boundary = !inputs.messages.empty() && inputs.messages.front().role == "system" && !graph_messages.empty()
            ? graph_messages.front().end : llama_driver_system_root_boundary(st, inputs, formatted, *parsed_prompt);
        if (st.mm_root_boundary > 0) kvmem_diag("KVMEM_TRACE mm_root_boundary=%llu\n", (unsigned long long) st.mm_root_boundary);
        st.mm_tail_boundary = graph_messages.size() >= 2 ? graph_messages[graph_messages.size()-2].begin : 0;
        st.history_input_end = uint32_t(toks.size());
        if (!formatted.generation_prompt.empty() &&
            prompt.size() >= formatted.generation_prompt.size() &&
            prompt.compare(prompt.size() - formatted.generation_prompt.size(),
                formatted.generation_prompt.size(), formatted.generation_prompt) == 0) {
            const auto header = llama_driver_tokenize(st.vocab, formatted.generation_prompt, false);
            if (!header.empty() && header.size() < toks.size() &&
                std::equal(header.rbegin(), header.rend(), toks.rbegin()))
                st.history_input_end -= uint32_t(header.size());
        }
        int qbegin = cr.query_begin;
        int qend = cr.query_end;
        st.turn_query_exact = false;
        st.turn_last_user = cr.last_user;
        st.turn_tool_continuation = false;
        for (auto it = cr.msgs.rbegin(); it != cr.msgs.rend(); ++it) {
            if (it->role == "user") break;
            if (it->role == "tool") st.turn_tool_continuation = true;
        }
        if (history_rows) {
            // The canonical text tokenizer has different row coordinates.
            // native_query_span below locates the actual user in effective IDs.
            qend = int(toks.size());
            qbegin = std::max(0, qend - st.query_last_fallback);
        } else if (qbegin < 0 || qend < 0) {
            llama_driver_query_span(st, prompt, cr.last_user, toks, qbegin, qend);
        }
        st.turn_query_exact = cr.query_begin >= 0 && cr.query_end > cr.query_begin && cr.query_end <= (int) toks.size();
        if (cr.query_begin < 0 && cr.query_end < 0) {
            st.turn_query_exact = llama_driver_native_query_span(st, prompt, inputs, *parsed_prompt, qbegin, qend);
        }
        if (parsed_prompt->has_media() && cr.query_begin < 0 && !st.turn_query_exact) {
            // The final text question follows native visual chunks and their boundaries.
            int last_media_end = 0;
            for (const auto & range : parsed_prompt->media_ranges()) last_media_end = range.second;
            qend = (int) toks.size() - (st.spec.ok ? 1 : 0);
            qbegin = std::max(last_media_end, qend - st.query_max_tokens);
        }
        llama_driver_clamp_query(st, qbegin, qend);
        if (st.turn_query_exact && std::find(toks.begin() + qbegin, toks.begin() + qend, LLAMA_TOKEN_NULL) != toks.begin() + qend) {
            st.turn_query_exact = false;
            kvmem_diag("KVMEM_TRACE query_loc fallback=explicit_span_contains_media\n");
        }

        const int force = force_pos_from_substr(st.vocab, toks, cr.force_substr);
        st.kparams.query_begin = qbegin;
        st.kparams.query_end = qend;
        st.kparams.force_pos = force;
        if (st.kparams.enabled) {
            llama_kvmem_set_request_span(qbegin, qend, force);
        }
        int n_tool_hist = 0;
        for (const auto & m : cr.msgs) {
            if (m.role == "tool" || !m.tool_calls.empty()) {
                n_tool_hist++;
            }
        }
        bool prompt_has_tool = false;
        for (const auto & t : cr.tools) {
            if (!t.name.empty() && prompt.find(t.name) != std::string::npos) {
                prompt_has_tool = true;
                break;
            }
        }
        kvmem_diag("KVMEM_TRACE n_prompt=%d query=[%d,%d) force_pos=%d last_user_chars=%zu\n",
                (int) toks.size(), qbegin, qend, force, cr.last_user.size());
        kvmem_diag("KVMEM_TRACE chat_parse n_msg=%zu n_tools=%zu tool_choice=%s tool_hist=%d "
                "prompt_has_tool=%d grammar_bytes=%zu think=%d reasoning=%s parser_bytes=%zu\n",
                cr.msgs.size(), cr.tools.size(), tool_choice_cstr(cr.tool_choice),
                n_tool_hist, (int) prompt_has_tool, formatted.grammar.size(),
                (int) cr.enable_thinking,
                common_reasoning_format_name(inputs.reasoning_format),
                formatted.parser.size());

        const std::string request_id = kvmem_chat_request_id();
        const std::string cid = "chatcmpl-" + request_id;
        monitor.update(monitor_id, {{"native_request_id", is_responses ? "resp_" + request_id : cid}});
        llama_context * ctx = st.ctx;
        const llama_vocab * vocab = st.vocab;

        kvmem_diag("KVMEM_TRACE sampling thinking=%d temperature=%.6g top_p=%.6g top_k=%d min_p=%.6g "
                "presence_penalty=%.6g frequency_penalty=%.6g repetition_penalty=%.6g seed=%u\n",
                (int) cr.enable_thinking, sparams.temp, sparams.top_p, sparams.top_k, sparams.min_p,
                sparams.penalty_present, sparams.penalty_freq, sparams.penalty_repeat, sparams.seed);
        std::vector<std::string> stops = cr.stop;
        stops.insert(stops.end(), formatted.additional_stops.begin(), formatted.additional_stops.end());
        kvmem_diag("KVMEM_TRACE chat_sample grammar_type=%s lazy=%d n_trig=%zu gen_prompt_bytes=%zu "
                "think_start_bytes=%zu think_end_n=%zu rbudget=%d start_toks=%zu end_seqs=%zu forced_toks=%zu\n",
                grammar_type_cstr(sparams.grammar.type), (int) sparams.grammar_lazy,
                sparams.grammar_triggers.size(), sparams.generation_prompt.size(),
                formatted.thinking_start_tag.size(), formatted.thinking_end_tags.size(),
                sparams.reasoning_budget_tokens,
                sparams.reasoning_budget_start.size(),
                sparams.reasoning_budget_end.size(),
                sparams.reasoning_budget_forced.size());
        json request_params = default_params;
        request_params["n_predict"] = cr.max_tokens;
        request_params["max_tokens"] = cr.max_tokens;
        request_params["temperature"] = sparams.temp;
        const char * planned_source = !operation->prepare_begin ? "miss" : operation->source >= 0 && !operation->resident_reuse ? "shared" : "own";
        monitor.update(monitor_id, {{"status", "reading"}, {"prompt_tokens", toks.size()}, {"generated_tokens", 0},
            {"planned_cached_tokens", operation->prepare_begin}, {"planned_cache_source", planned_source}});
        monitor.update(monitor_id,kvmem_lane_conversations::reuse_observation(*operation));
        st.progress.prompt((int) toks.size(), cr.max_tokens, std::move(request_params));
        st.log.start();
        LOG_INF("slot   processing task, n_prompt = %d, n_predict = %d\n", (int) toks.size(), cr.max_tokens);
        auto timings = std::make_shared<json>(json::object());
        const auto report_prefill = [&st, &monitor, monitor_id, request_metrics](int rows, int remaining, int cached) {
            st.log.prefilled(rows, remaining);
            auto & partial = request_metrics->stats.native;
            partial.n_prompt_processed += rows;
            partial.t_prompt_last = ggml_time_us();
            monitor.update(monitor_id, {
                {"cached_tokens", cached},
                {"prompt_processed_tokens", cached + partial.n_prompt_processed},
                {"prefill_elapsed_ms", double(partial.t_prompt_last - partial.t_start) / 1000.0},
            });
        };
        kvmem_diag("KVMEM_TRACE generated_history_rows=%zu\n", history_rows);
        // 1:1 upstream timings block (server-context.cpp): prompt/predicted counts, ms, per-token and per-second rates.
        // 中文：对齐上游的 timings 统计块——prompt/predicted 的计数、耗时、每 token 与每秒速率，供 /v1 响应回传
        auto make_emit_gen_wall = [timings, request_metrics, operation, &lane_conversations, &st, &monitor, monitor_id, history_rows, n_prompt = (int) toks.size()](
                std::chrono::steady_clock::time_point t_turn0,
                std::chrono::steady_clock::time_point t_pf1,
                double prefill_ms, int n_cache_hit) {
            const int cache_n = std::clamp(n_cache_hit, 0, n_prompt);
            if (lane_conversations) lane_conversations->observe_reuse(*operation, size_t(cache_n));
            const char * actual_source = !cache_n ? "miss" : operation->source >= 0 && !operation->resident_reuse ? "shared" : "own";
            const int64_t prefilled_us = ggml_time_us();
            request_metrics->stats.start(prefilled_us - (int64_t)(prefill_ms * 1000.0));
            request_metrics->stats.prefilled(n_prompt, cache_n, prefilled_us);
            const int prompt_n = n_prompt - cache_n;
            st.progress.prefilled(cache_n);
            monitor.update(monitor_id, {{"status", "generating"}, {"cached_tokens", cache_n}, {"actual_cached_tokens", cache_n}, {"cache_source", actual_source},
                {"prefill_ms", prefill_ms}, {"prompt_new_tokens", prompt_n},
                {"prefill_tps", prefill_ms > 0 ? json(1000.0 * prompt_n / prefill_ms) : json(nullptr)}});
            monitor.update(monitor_id,kvmem_lane_conversations::reuse_observation(*operation,size_t(cache_n)));
            st.log.start_generation();
            return [timings, request_metrics, operation, &st, &monitor, monitor_id, t_turn0, t_pf1, prefill_ms, n_prompt, prompt_n, cache_n, history_rows](int n_gen, bool verbose = true, int64_t sampled_us = 0) {
                if ((uint64_t)n_gen > request_metrics->stats.native.n_gen)
                    request_metrics->stats.token(n_gen, sampled_us ? sampled_us : ggml_time_us());
                st.progress.generated(n_gen);
                st.log.generated(n_gen);
                const auto now = std::chrono::steady_clock::now();
                const double gen_ms = std::chrono::duration<double, std::milli>(now - t_pf1).count();
                const double prompt_per_second = prefill_ms > 0.0 ? 1000.0 * (double) prompt_n / prefill_ms : 0.0;
                const double predicted_per_second = gen_ms > 0.0 ? 1000.0 * (double) n_gen / gen_ms : 0.0;
                *timings = request_metrics->stats.timings();
                (*timings)["cache_reuse"]=kvmem_lane_conversations::reuse_observation(*operation,size_t(cache_n));
                (*timings)["cache_reuse"]["generated_history_tokens"] = history_rows;
                const auto & metrics = request_metrics->stats;
                const bool live = metrics.live_sample_us > 0;
                monitor.update(monitor_id, {{"generated_tokens", n_gen},
                    {"decode_tps", (*timings)["predicted_per_second"]},
                    {"decode_tps_mean", (*timings)["predicted_per_second"]},
                    {"decode_tps_live", live ? json(metrics.live_tps) : json(nullptr)},
                    {"decode_tps_window_ms", live ? json(metrics.live_window_us / 1000.0) : json(nullptr)},
                    {"decode_tps_sampled_at_ms", live ? json(kvmem::monitor::now_ms() - (ggml_time_us() - metrics.live_sample_us) / 1000) : json(nullptr)},
                    {"decode_ms", (*timings)["predicted_ms"]},
                    {"ttft_ms", metrics.first_token ? json((metrics.native.t_prompt_last - metrics.native.t_start) / 1000.0) : json(nullptr)},
                    {"ttft_scope", "execution"}});
                if (!verbose) {
                    return;
                }
                LOG_INF("slot   prompt eval time = %10.2f ms / %5d tokens (%8.2f tokens per second), cache = %d\n",
                        prefill_ms, prompt_n, prompt_per_second, cache_n);
                LOG_INF("slot          eval time = %10.2f ms / %5d tokens (%8.2f tokens per second)\n",
                        gen_ms, n_gen, predicted_per_second);
                LOG_INF("slot         total time = %10.2f ms / %5d tokens\n", prefill_ms + gen_ms, prompt_n + n_gen);
                const double wall_ms = std::chrono::duration<double, std::milli>(now - t_turn0).count();
                const double tps = gen_ms > 0.0 ? 1000.0 * (double) n_gen / gen_ms : 0.0;
                kvmem_diag("KVMEM_GEN_WALL n=%d ms=%.2f toks=%.2f\n", n_gen, gen_ms, tps);
                kvmem_diag("KVMEM_CHAT_TURN n_prompt=%d n_gen=%d prefill_ms=%.2f gen_ms=%.2f "
                        "wall_ms=%.2f gen_toks=%.2f\n",
                        n_prompt, n_gen, prefill_ms, gen_ms, wall_ms, tps);
            };
        };

        auto set_spec_metrics = [&, request_metrics, timings, monitor_id](const kvmem_spec_gen_stats & gst) {
            auto & stats = request_metrics->stats;
            stats.native.n_draft_tokens = gst.draft_tokens;
            stats.native.n_draft_accepted = gst.accepted_tokens;
            stats.native.n_draft_verif_steps = gst.verification_steps;
            stats.accepted_per_position = gst.accepted_per_position;
            stats.speculative = gst.metrics();
            monitor.update(monitor_id, {{"drafts_offered", gst.draft_tokens},
                {"drafts_accepted", gst.accepted_tokens}, {"speculative", stats.speculative}});
            if (gst.algorithm == kvmem::SpeculativeAlgorithm::Mtp)
                monitor.update(monitor_id, {{"mtp_drafts_offered", gst.draft_tokens},
                    {"mtp_drafts_accepted", gst.accepted_tokens}});
            *timings = stats.timings();
        };
        int n_cache_hit = 0;
        auto emit_json = [&](const std::string & content, const std::vector<llama_token> & gen, bool hit_limit) {
            const int n_gen = int(gen.size());
            common_chat_msg msg = parse_assistant_output(content, formatted);
            std::vector<std::string> tc_ids;
            int n_id = 0;
            msg.set_tool_call_ids(tc_ids, [&n_id, &request_id]() {
                return kvmem_chat_tool_id(request_id, ++n_id);
            });
            publish_history(msg, prompt, content, gen);
            std::string finish = "stop";
            if (!msg.tool_calls.empty()) {
                finish = "tool_calls";
            } else if (hit_limit) {
                finish = "length";
            }
            monitor.update(monitor_id, {{"finish_reason", finish}});
            if (is_responses) {
                kvmem_diag("KVMEM_TRACE chat_out n_tool_calls=%zu finish=%s content_chars=%zu reasoning_chars=%zu\n",
                        msg.tool_calls.size(), finish.c_str(),
                        msg.content.size(), msg.reasoning_content.size());
                const std::time_t now = std::time(nullptr);
                json out = {
                    {"completed_at", now},
                    {"created_at", now},
                    {"id", "resp_" + request_id},
                    {"model", st.model_name},
                    {"object", "response"},
                    {"output", responses_output_items(msg, request_id, options.reasoning_summary)},
                    {"status", "completed"},
                    {"usage", json {
                        {"input_tokens", (int) toks.size()},
                        {"output_tokens", n_gen},
                        {"total_tokens", n_gen + (int) toks.size()},
                        {"input_tokens_details", json{{"cached_tokens", n_cache_hit}}},
                    }},
                };
                out["timings"] = *timings;
                if (!request_metrics->stats.speculative.is_null())
                    out["kvmem"] = {{"speculative", request_metrics->stats.speculative}};
                if(timings->contains("cache_reuse"))out["kvmem"]["cache_reuse"]=timings->at("cache_reuse");
                res.set_content(out.dump(), "application/json");
                return;
            }
            json message;
            try {
                message = message_to_nlohmann(msg);
            } catch (const std::exception &) {
                message = json{{"role", "assistant"}, {"content", content}};
            }
            kvmem_diag("KVMEM_TRACE chat_out n_tool_calls=%zu finish=%s content_chars=%zu reasoning_chars=%zu\n",
                    msg.tool_calls.size(), finish.c_str(),
                    msg.content.size(), msg.reasoning_content.size());
            json out = {
                {"id", cid},
                {"object", "chat.completion"},
                {"created", created},
                {"model", st.model_name},
                {"system_fingerprint", std::string(llama_build_info())},
                {"choices", json::array({json{
                    {"index", 0},
                    {"message", message},
                    {"finish_reason", finish},
                }})},
                {"usage", usage_json((int) toks.size(), n_gen, n_cache_hit)},
            };
            out["timings"] = *timings;
            if (!request_metrics->stats.speculative.is_null())
                out["kvmem"] = {{"speculative", request_metrics->stats.speculative}};
            if(timings->contains("cache_reuse"))out["kvmem"]["cache_reuse"]=timings->at("cache_reuse");
            res.set_content(out.dump(), "application/json");
        };

        if (cr.stream && ((body.contains("timings_per_token") && !body["timings_per_token"].is_boolean()) ||
                (body.contains("stream_options") && (!body["stream_options"].is_object() ||
                    (body["stream_options"].contains("include_usage") && !body["stream_options"]["include_usage"].is_boolean()))))) {
            res.status = 400;
            res.set_content(json{{"error", "timings_per_token and stream_options.include_usage must be booleans"}}.dump(), "application/json");
            return;
        }
        if (cr.stream) {
            const bool timings_per_token = body.value("timings_per_token", false);
            const auto stream_options = body.value("stream_options", json::object());
            const bool include_usage = stream_options.value("include_usage", false);
            const int max_tokens = cr.max_tokens;
            const bool spec_stream = use_spec;
            const bool reasoning_loop_guard = cr.enable_thinking && cr.reasoning_loop_guard;
            res.set_header("Cache-Control", "no-cache");
            res.set_header("X-Accel-Buffering", "no");
            auto monitor_error = std::make_shared<std::atomic<bool>>(false);
            res.set_chunked_content_provider("text/event-stream",
                [slot, &st, &req, toks, cid, request_id, created, max_tokens, sparams, formatted, stops, publish_history,
                 spec_stream, reasoning_loop_guard, ctx, vocab, make_emit_gen_wall, report_prefill, timings, request_metrics, set_spec_metrics,
                 timings_per_token, include_usage, is_responses, reasoning_summary = options.reasoning_summary,
                 monitor_error, &monitor, monitor_id](size_t, httplib::DataSink & sink) mutable {
                    kvmem_execution_scope execution(st.execution.get());
                    StreamIo io;
                    io.sink = &sink;
                    io.req = &req;
                    auto send = [&](const std::string & payload) -> bool {
                        if (payload.compare(0, 9, "{\"error\":") == 0) monitor_error->store(true);
                        const std::string line = "data: " + payload + "\n\n";
                        if (!sink.write(line.data(), line.size())) {
                            io.aborted = true;
                            return false;
                        }
                        return true;
                    };
                    // Responses events arrive pre-framed ("event: ..\ndata: ..\n\n");
                    // Chat Completions keeps the bare "data: <json>" framing.
                    auto send_raw = [&](const std::string & framed) -> bool {
                        std::string wire = framed;
                        if (framed.rfind("event: response.completed\n", 0) == 0 ||
                                framed.rfind("event: response.incomplete\n", 0) == 0) {
                            const auto data = framed.find("data: ") + 6;
                            auto event = json::parse(framed.substr(data));
                            event["timings"] = *timings;
                            if (!request_metrics->stats.speculative.is_null())
                                event["kvmem"] = {{"speculative", request_metrics->stats.speculative}};
                            if(timings->contains("cache_reuse"))event["kvmem"]["cache_reuse"]=timings->at("cache_reuse");
                            wire = framed.substr(0, data) + event.dump() + "\n\n";
                        }
                        if (!sink.write(wire.data(), wire.size())) {
                            io.aborted = true;
                            return false;
                        }
                        return true;
                    };
                    std::optional<ResponsesStreamOut> responses;
                    const auto commit = [&](const std::vector<llama_token> & generated) {
                        if (!stream_heartbeat(&io)) {
                            llama_driver_finish(st);
                            slot->unlock();
                            sink.done();
                            return false;
                        }
                        if (llama_driver_try_commit(st, toks, generated)) return true;
                        send(json{{"error", st.mm_error}}.dump());
                        sink.write("data: [DONE]\n\n", 14);
                        slot->unlock();
                        sink.done();
                        return false;
                    };
                    if (is_responses) {
                        responses.emplace(formatted, request_id);
                        responses->state.reasoning_summary = reasoning_summary;
                    }
                    const bool stream_open = is_responses
                        ? [&] {
                              for (const std::string & ev : kvmem_responses_stream_created(
                                           responses->state, request_id, st.model_name)) {
                                  if (!send_raw(ev)) {
                                      return false;
                                  }
                              }
                              return true;
                          }()
                        // 1:1 upstream initial delta: {role, content:null} (server-task.cpp to_json_oaicompat_chat)
                        // 中文：对齐上游流式首帧 delta——role=assistant 且 content=null，客户端按此初始化
                        : send(stream_choice_chunk(cid, st.model_name, created, json{{"role", "assistant"}, {"content", nullptr}}, nullptr).dump());
                    if (!stream_open) {
                        llama_driver_finish(st);
                        slot->unlock();
                        sink.done();
                        return true;
                    }
                    int n_cache_hit = 0;
                    io.on_prefill = [&report_prefill, &n_cache_hit](int rows, int remaining) {
                        report_prefill(rows, remaining, n_cache_hit);
                    };
                    request_metrics->stats.start(ggml_time_us());
                    const auto t_turn0 = std::chrono::steady_clock::now();
                    if (!llama_driver_prepare(st, toks, &io, &n_cache_hit)) {
                        if (!io.aborted) {
                            send(json{{"error", st.mm_error.empty() ? "prefill/retrieval failed" : st.mm_error}}.dump());
                            sink.write("data: [DONE]\n\n", 14);
                        }
                        llama_driver_finish(st);
                        slot->unlock();
                        sink.done();
                        return true;
                    }
                    const auto t_pf1 = std::chrono::steady_clock::now();
                    const double prefill_ms =
                            std::chrono::duration<double, std::milli>(t_pf1 - t_turn0).count();
                    kvmem_diag("KVMEM_CHAT_PREFILL ms=%.2f n_prompt=%d\n",
                            prefill_ms, (int) toks.size());
                    llama_kvmem_end_prefill_capture();
                    llama_kvmem_attention_begin(toks.data(),uint32_t(toks.size()));
                    st.mm_live_checkpoint.reset();
                    auto emit_gen_wall = make_emit_gen_wall(t_turn0, t_pf1, prefill_ms, n_cache_hit);

                    std::vector<llama_token> gen;
                    std::string content;
                    StreamChatOut sco(formatted, request_id);
                    bool aborted = false;
                    if (spec_stream) {
                        const auto gst = kvmem_spec_generate(st.ctx, st.model, st.spec, toks, max_tokens, sparams,
                            [&](llama_token id, const std::string & piece, bool) {
                                gen.push_back(id);
                                content += piece;
                                emit_gen_wall((int) gen.size(), false);
                                if (is_responses) {
                                    for (const std::string & ev : responses->set_text(content, true)) {
                                        if (!send_raw(ev)) {
                                            break;
                                        }
                                    }
                                } else {
                                    auto deltas = sco.set_text(content, true);
                                    for (size_t i = 0; i < deltas.size(); ++i) {
                                        const json * ts = timings_per_token && i + 1 == deltas.size() ? &*timings : nullptr;
                                        send(stream_choice_chunk(cid, st.model_name, created, deltas[i], nullptr, ts).dump());
                                    }
                                }
                            },
                            [&]() { return !stream_heartbeat(&io); },
                            st.active_prompt->model_pos(toks.size()) - (llama_pos) toks.size(),
                            reasoning_loop_guard);
                        set_spec_metrics(gst);
                        aborted = io.aborted || gst.failed;
                        st.mm_live_row = gst.n_past;
                        if (gst.failed) send(json{{"error", "speculative decode failed"}}.dump());
                    } else {
                        common_sampler * smpl = nullptr;
                        try {
                            common_params_sampling sp = sparams;
                            smpl = common_sampler_init(st.model, sp);
                        } catch (const std::exception & e) {
                            fprintf(stderr, "sampler init failed: %s\n", e.what());
                            send(json{{"error", std::string("sampler init failed: ") + e.what()}}.dump());
                            sink.write("data: [DONE]\n\n", 14);
                            llama_driver_finish(st);
                            slot->unlock();
                            sink.done();
                            return true;
                        }
                        if (!smpl) {
                            send(json{{"error", "sampler init failed"}}.dump());
                            sink.write("data: [DONE]\n\n", 14);
                            llama_driver_finish(st);
                            slot->unlock();
                            sink.done();
                            return true;
                        }
                        bool stopped = false;
                        bool hit_stop = false;
                        const bool loop_guard_active = reasoning_loop_guard && !sparams.reasoning_budget_start.empty();
                        kvmem::ReasoningLoopDetector loop_detector;
                        if (loop_guard_active) {
                            loop_detector.index_prompt(toks.data(), toks.size());
                        }
                        while ((int) gen.size() < max_tokens && !stopped) {
                            if (!stream_heartbeat(&io)) {
                                aborted = true;
                                break;
                            }
                            llama_token id = common_sampler_sample(smpl, ctx, -1);
                            const int64_t sampled_us = ggml_time_us();
                            common_sampler_accept(smpl, id, true);
                            if (llama_vocab_is_eog(vocab, id)) {
                                stopped = true;
                                break;
                            }
                            if (loop_guard_active) {
                                if (common_sampler_reasoning_budget_is_counting(smpl)) {
                                    if (loop_detector.push(id)) {
                                        kvmem_diag("KVMEM_TRACE reasoning_loop_break reason=%s thinking_tokens=%zu\n",
                                                   loop_detector.reason(), loop_detector.thinking_tokens());
                                        common_sampler_reasoning_budget_force(smpl);
                                    }
                                } else if (loop_detector.thinking_tokens() > 0) {
                                    loop_detector.reset_thinking();
                                }
                            }
                            std::string piece = token_piece(vocab, id);
                            if (llama_driver_decode_generated(st, id, (int) toks.size() + (int) gen.size()) != 0) {
                                fprintf(stderr, "llama_decode(gen) failed\n");
                                aborted = true;
                                send(json{{"error", "decode failed"}}.dump());
                                break;
                            }
                            content += piece;
                            gen.push_back(id);
                            hit_stop = strip_stop(content, stops);
                            ++request_metrics->stats.decode_calls;
                            emit_gen_wall((int) gen.size(), false, sampled_us);
                            if (is_responses) {
                                for (const std::string & ev : responses->set_text(content, !hit_stop)) {
                                    if (!send_raw(ev)) {
                                        break;
                                    }
                                }
                            } else {
                                auto deltas = sco.set_text(content, !hit_stop);
                                for (size_t i = 0; i < deltas.size(); ++i) {
                                    const json * ts = timings_per_token && i + 1 == deltas.size() ? &*timings : nullptr;
                                    send(stream_choice_chunk(cid, st.model_name, created, deltas[i], nullptr, ts).dump());
                                }
                            }
                            if (hit_stop) {
                                break;
                            }
                        }
                        common_sampler_free(smpl);
                        if (aborted) {
                            llama_driver_finish(st);
                            slot->unlock();
                            sink.done();
                            return true;
                        }
                        emit_gen_wall((int) gen.size(), false);
                        if (is_responses) {
                            // The non-partial parse turns accumulated text into the final diffs;
                            // the *.done sequence then closes every block the stream opened.
                            for (const std::string & ev : responses->set_text(content, false)) {
                                if (!send_raw(ev)) {
                                    break;
                                }
                            }
                            emit_gen_wall((int) gen.size());
                            if (!commit(gen)) return true;
                            publish_history(responses->prev, formatted.prompt.str(), content, gen);
                            monitor.update(monitor_id, {{"finish_reason", !responses->prev.tool_calls.empty() ? "tool_calls" : (int)gen.size() >= max_tokens ? "length" : "stop"}});
                            for (const std::string & ev : kvmem_responses_stream_done(
                                         responses->state, responses->prev, request_id, st.model_name,
                                         (int) toks.size(), (int) gen.size(), n_cache_hit)) {
                                if (!send_raw(ev)) {
                                    break;
                                }
                            }
                            llama_driver_finish(st);
                            slot->unlock();
                            sink.done();
                            return true;
                        }
                        const bool hit_limit = (int) gen.size() >= max_tokens;
                        auto flush_deltas = sco.set_text(content, false);
                        for (size_t i = 0; i < flush_deltas.size(); ++i) {
                            const json * ts = timings_per_token && i + 1 == flush_deltas.size() ? &*timings : nullptr;
                            send(stream_choice_chunk(cid, st.model_name, created, flush_deltas[i], nullptr, ts).dump());
                        }
                        const char * finish = sco.finish_reason(hit_limit);
                        monitor.update(monitor_id, {{"finish_reason", finish}});
                        kvmem_diag("KVMEM_TRACE chat_stream n_tc_delta=%d finish=%s "
                                "content_chars=%zu reasoning_chars=%zu\n",
                                sco.n_tc_delta, finish,
                                sco.prev.content.size(), sco.prev.reasoning_content.size());
                        llama_kvmem_decode_mean_flush();
                        emit_gen_wall((int) gen.size());
                        if (!commit(gen)) return true;
                        publish_history(sco.prev, formatted.prompt.str(), content, gen);
                        auto final_chunk = stream_choice_chunk(cid, st.model_name, created, json::object(), finish, include_usage ? nullptr : &*timings);
                        if (!include_usage && !request_metrics->stats.speculative.is_null())
                            final_chunk["kvmem"] = {{"speculative", request_metrics->stats.speculative}};
                        send(final_chunk.dump());
                        auto usage = stream_usage_chunk(cid, st.model_name, created, (int) toks.size(), (int) gen.size(), n_cache_hit);
                        usage["timings"] = *timings;
                        if (!request_metrics->stats.speculative.is_null())
                            usage["kvmem"] = {{"speculative", request_metrics->stats.speculative}};
                        if(timings->contains("cache_reuse"))usage["kvmem"]["cache_reuse"]=timings->at("cache_reuse");
                        if (include_usage) send(usage.dump());
                        sink.write("data: [DONE]\n\n", 14);
                        llama_driver_finish(st);
                        slot->unlock();
                        sink.done();
                        return true;
                    }
                    if (aborted) {
                        llama_driver_finish(st);
                        slot->unlock();
                        sink.done();
                        return true;
                    }
                    emit_gen_wall((int) gen.size(), false);
                    if (is_responses) {
                        // The non-partial parse turns accumulated text into the final diffs;
                        // the *.done sequence then closes every block the stream opened.
                        for (const std::string & ev : responses->set_text(content, false)) {
                            if (!send_raw(ev)) {
                                break;
                            }
                        }
                        emit_gen_wall((int) gen.size());
                        if (!commit(gen)) return true;
                        publish_history(responses->prev, formatted.prompt.str(), content, gen);
                        monitor.update(monitor_id, {{"finish_reason", !responses->prev.tool_calls.empty() ? "tool_calls" : (int)gen.size() >= max_tokens ? "length" : "stop"}});
                        for (const std::string & ev : kvmem_responses_stream_done(
                                     responses->state, responses->prev, request_id, st.model_name,
                                     (int) toks.size(), (int) gen.size(), n_cache_hit)) {
                            if (!send_raw(ev)) {
                                break;
                            }
                        }
                        llama_driver_finish(st);
                        slot->unlock();
                        sink.done();
                        return true;
                    }
                    const bool hit_limit = (int) gen.size() >= max_tokens;
                    auto flush_deltas = sco.set_text(content, false);
                    for (size_t i = 0; i < flush_deltas.size(); ++i) {
                        const json * ts = timings_per_token && i + 1 == flush_deltas.size() ? &*timings : nullptr;
                        send(stream_choice_chunk(cid, st.model_name, created, flush_deltas[i], nullptr, ts).dump());
                    }
                    const char * finish = sco.finish_reason(hit_limit);
                    monitor.update(monitor_id, {{"finish_reason", finish}});
                    kvmem_diag("KVMEM_TRACE chat_stream n_tc_delta=%d finish=%s "
                            "content_chars=%zu reasoning_chars=%zu\n",
                            sco.n_tc_delta, finish,
                            sco.prev.content.size(), sco.prev.reasoning_content.size());
                    emit_gen_wall((int) gen.size());
                    if (!commit(gen)) return true;
                    publish_history(sco.prev, formatted.prompt.str(), content, gen);
                    auto final_chunk = stream_choice_chunk(cid, st.model_name, created, json::object(), finish, include_usage ? nullptr : &*timings);
                    if (!include_usage && !request_metrics->stats.speculative.is_null())
                        final_chunk["kvmem"] = {{"speculative", request_metrics->stats.speculative}};
                    send(final_chunk.dump());
                    auto usage = stream_usage_chunk(cid, st.model_name, created, (int) toks.size(), (int) gen.size(), n_cache_hit);
                    usage["timings"] = *timings;
                    if (!request_metrics->stats.speculative.is_null())
                        usage["kvmem"] = {{"speculative", request_metrics->stats.speculative}};
                    if(timings->contains("cache_reuse"))usage["kvmem"]["cache_reuse"]=timings->at("cache_reuse");
                    if (include_usage) send(usage.dump());
                    sink.write("data: [DONE]\n\n", 14);
                    llama_driver_finish(st);
                    slot->unlock();
                    sink.done();
                    return true;
                }, [&, monitor_id, monitor_error, request_metrics](bool success) {
                    request_metrics->finish();
                    monitor.finish(monitor_id, monitor_error->load() ? "error" : success ? "completed" : "disconnected");
                });
            monitor_stream = true;
            return;
        }

        struct request_guard {
            ServerState & st;
            ~request_guard() { llama_driver_finish(st); }
        } guard {st};
        StreamIo io;
        const auto commit = [&](const std::vector<llama_token> & generated) {
            if (!stream_heartbeat(&io)) return false;
            if (llama_driver_try_commit(st, toks, generated)) return true;
            res.status = 500;
            res.set_content(json{{"error", st.mm_error}}.dump(), "application/json");
            return false;
        };
        io.on_prefill = [&report_prefill, &n_cache_hit](int rows, int remaining) {
            report_prefill(rows, remaining, n_cache_hit);
        };
        io.req = &req;
        request_metrics->stats.start(ggml_time_us());
        const auto t_turn0 = std::chrono::steady_clock::now();
        if (!llama_driver_prepare(st, toks, &io, &n_cache_hit)) {
            if (io.aborted) {
                kvmem_diag("KVMEM_TRACE stream_abort phase=prefill n_prompt=%d\n",
                        (int) toks.size());
                return;
            }
            res.status = st.mm_error_status;
            res.set_content(json{{"error", st.mm_error.empty() ? "prefill/retrieval failed" : st.mm_error}}.dump(), "application/json");
            return;
        }
        const auto t_pf1 = std::chrono::steady_clock::now();
        const double prefill_ms =
                std::chrono::duration<double, std::milli>(t_pf1 - t_turn0).count();
        kvmem_diag("KVMEM_CHAT_PREFILL ms=%.2f n_prompt=%d\n",
                prefill_ms, (int) toks.size());
        llama_kvmem_end_prefill_capture();
                    llama_kvmem_attention_begin(toks.data(),uint32_t(toks.size()));
        st.mm_live_checkpoint.reset();
        auto emit_gen_wall = make_emit_gen_wall(t_turn0, t_pf1, prefill_ms, n_cache_hit);

        if (use_spec) {
            std::string content;
            std::vector<llama_token> gen;
            const kvmem_spec_gen_stats gst = kvmem_spec_generate(
                    ctx, st.model, st.spec, toks, cr.max_tokens, sparams,
                    [&](llama_token id, const std::string & piece, bool) {
                        gen.push_back(id);
                        content += piece;
                        emit_gen_wall((int) gen.size(), false);
                    }, [&]() { return !stream_heartbeat(&io); },
                    st.active_prompt->model_pos(toks.size()) - (llama_pos) toks.size(),
                    cr.enable_thinking && cr.reasoning_loop_guard);
            set_spec_metrics(gst);
            if (gst.failed) {
                res.status = 500;
                res.set_content("{\"error\":\"speculative decode failed\"}", "application/json");
                return;
            }
            st.mm_live_row = gst.n_past;
            if (io.aborted) return;
            emit_gen_wall((int) gen.size());
            if (!commit(gen)) return;
            emit_json(content, gen, (int) gen.size() >= cr.max_tokens);
            return;
        }

        common_sampler * smpl = nullptr;
        try {
            common_params_sampling sp = sparams;
            smpl = common_sampler_init(st.model, sp);
        } catch (const std::exception & e) {
            res.status = 500;
            res.set_content(json{{"error", std::string("sampler init failed: ") + e.what()}}.dump(),
                            "application/json");
            return;
        }
        if (!smpl) {
            res.status = 500;
            res.set_content("{\"error\":\"sampler init failed\"}", "application/json");
            return;
        }

        int next_row = (int) toks.size();
        auto gen_one = [ctx, smpl, vocab, &st, &next_row](std::string & piece, bool & stopped, llama_token & id_out, int64_t & sampled_us) -> bool {
            llama_token id = common_sampler_sample(smpl, ctx, -1);
            sampled_us = ggml_time_us();
            common_sampler_accept(smpl, id, true);
            if (llama_vocab_is_eog(vocab, id)) {
                stopped = true;
                return true;
            }
            id_out = id;
            piece = token_piece(vocab, id);
            if (llama_driver_decode_generated(st, id, next_row++) != 0) {
                fprintf(stderr, "llama_decode(gen) failed\n");
                return false;
            }
            return true;
        };

        std::string content;
        std::vector<llama_token> gen;
        bool stopped = false;
        const bool loop_guard_active = cr.enable_thinking && cr.reasoning_loop_guard && !sparams.reasoning_budget_start.empty();
        kvmem::ReasoningLoopDetector loop_detector;
        if (loop_guard_active) {
            loop_detector.index_prompt(toks.data(), toks.size());
        }
        while ((int) gen.size() < cr.max_tokens && !stopped) {
            if (!stream_heartbeat(&io)) {
                common_sampler_free(smpl);
                return;
            }
            std::string piece;
            llama_token id = 0;
            int64_t sampled_us = 0;
            if (!gen_one(piece, stopped, id, sampled_us)) {
                common_sampler_free(smpl);
                res.status = 500;
                res.set_content("{\"error\":\"decode failed\"}", "application/json");
                return;
            }
            if (stopped) {
                break;
            }
            if (loop_guard_active) {
                if (common_sampler_reasoning_budget_is_counting(smpl)) {
                    if (loop_detector.push(id)) {
                        kvmem_diag("KVMEM_TRACE reasoning_loop_break reason=%s thinking_tokens=%zu\n",
                                   loop_detector.reason(), loop_detector.thinking_tokens());
                        common_sampler_reasoning_budget_force(smpl);
                    }
                } else if (loop_detector.thinking_tokens() > 0) {
                    loop_detector.reset_thinking();
                }
            }
            content += piece;
            gen.push_back(id);
            ++request_metrics->stats.decode_calls;
            emit_gen_wall((int) gen.size(), false, sampled_us);
            if (strip_stop(content, stops)) {
                break;
            }
        }
        llama_kvmem_decode_mean_flush();
        emit_gen_wall((int) gen.size());
        common_sampler_free(smpl);
        if (!commit(gen)) return;
        emit_json(content, gen, !stopped && (int) gen.size() >= cr.max_tokens);
    };

    svr.Post("/v1/chat/completions", handle_chat);
    svr.Post("/chat/completions", handle_chat);
    svr.Post("/v1/responses", handle_chat);
    svr.Post("/responses", handle_chat);

    if (!svr.bind_to_port(host, port)) {
        fprintf(stderr, "KVMEM_STARTUP_ERROR cannot bind %s:%d; check --host/--port, permissions and port conflicts\n", host.c_str(), port);
        return 1;
    }
    kvmem_diag("KVMEM_STARTUP ready=%s\n", startup.dump(-1, ' ', false, json::error_handler_t::replace).c_str());
    LOG_INF("srv    llama-kvmem-server listening on http://%s:%d  model=%s kvmem=%d method=%s n_ctx=%d spec=%s n_max=%d think=%d rbudget=%d qmax=%d\n",
            host.c_str(), port, st.model_name.c_str(), (int) st.kparams.enabled,
            st.kparams.method == 1 ? "retrieval" : "recency", n_ctx,
            kvmem::speculative_name(st.spec.config.algorithm), st.spec_n_max, (int) st.enable_thinking_default,
            st.reasoning_budget_default, st.query_max_tokens);
    if (!svr.listen_after_bind()) {
        fprintf(stderr, "listen failed\n");
        return 1;
    }
    return 0;
}
#endif // KVMEM_SERVER_SPEC_HELPERS_ONLY
