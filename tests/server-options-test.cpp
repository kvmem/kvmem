#include "kvmem-server-options.h"
#include "kvmem-server-env.h"
#define KVMEM_SERVER_SPEC_HELPERS_ONLY
#include "llama-kvmem-server.cpp"
#undef KVMEM_SERVER_SPEC_HELPERS_ONLY
#include <cstdio>
#include <functional>

static void check(bool ok) {
    if (!ok) throw std::runtime_error("server options test failed");
}
static void rejects(const std::function<void()> & fn) {
    try { fn(); } catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("expected invalid_argument");
}
int main() {
    {
        kvmem_server_options options;
        check(options.reasoning_summary);
        auto summary = [&](const char * mode) {
            check(options.parse("--reasoning-summary", [&](const char *) { return mode; }));
        };
        summary("off");
        check(!options.reasoning_summary);
        summary("on");
        check(options.reasoning_summary);
        for (const char * mode : {"", "auto", "0", "false", "--metrics"})
            rejects([&] { summary(mode); });
    }
    // Reasoning loop guard defaults OFF (opt-in via --reasoning-loop-guard;
    // --no-reasoning-loop-guard preserved as backward-compatible alias).
    {
        kvmem_server_options opt;
        check(!opt.reasoning_loop_guard);
        check(opt.parse("--reasoning-loop-guard", [&](const char *) { return ""; }));
        check(opt.reasoning_loop_guard);
        check(opt.parse("--no-reasoning-loop-guard", [&](const char *) { return ""; }));
        check(!opt.reasoning_loop_guard);
        check(kvmem_config_key("--no-reasoning-loop-guard") == "--reasoning-loop-guard");
    }
    // Vision residency options: gpu (default), cpu, and dynamic (on-demand GPU encode, 0 GiB idle VRAM).
    {
        kvmem_server_options vopt;
        check(vopt.vision_residency == kvmem_vision_residency::gpu);
        check(std::string(kvmem_vision_residency_name(vopt.vision_residency)) == "gpu");
        check(vopt.parse("--no-mmproj-offload", [&](const char *) { return ""; }));
        check(vopt.vision_residency == kvmem_vision_residency::cpu);
        check(vopt.parse("--mmproj-dynamic", [&](const char *) { return ""; }));
        check(vopt.vision_residency == kvmem_vision_residency::dynamic);
        check(std::string(kvmem_vision_residency_name(vopt.vision_residency)) == "dynamic");
        check(vopt.parse("--mmproj-offload", [&](const char *) { return ""; }));
        check(vopt.vision_residency == kvmem_vision_residency::gpu);
        for (const char * flag : {"--vision", "--vision-residency"}) {
            check(vopt.parse(flag, [&](const char *) { return "dynamic"; }));
            check(vopt.vision_residency == kvmem_vision_residency::dynamic);
            check(vopt.parse(flag, [&](const char *) { return "cpu"; }));
            check(vopt.vision_residency == kvmem_vision_residency::cpu);
            check(vopt.parse(flag, [&](const char *) { return "resident"; }));
            check(vopt.vision_residency == kvmem_vision_residency::gpu);
            for (const char * bad : {"", "auto", "offload", "0"})
                rejects([&] { vopt.parse(flag, [&](const char *) { return bad; }); });
        }
    }
    // Layerwise recall strategy is supported by llama.cpp; PolyStrata-only limits remain rejected.
    {
        kvmem_server_options lw;
        check(lw.parse("--kvmem", [&](const char *) { return ""; }));
        check(lw.parse("--kvmem-recall-strategy", [&](const char *) { return "layerwise"; }));
        lw.resolve();
        check(lw.recall_strategy == kvmem::RecallStrategy::Layerwise);
    }
    for (bool strategy_first : {true, false}) {
        kvmem_server_options lw;
        check(lw.parse("--kvmem", [](const char *) { return ""; }));
        auto layerwise = [&] { check(lw.parse("--kvmem-recall-strategy", [](const char *) { return "layerwise"; })); };
        if (strategy_first) layerwise();
        check(lw.parse("--kvmem-query-scorer", [](const char *) { return "meanq-cosine"; }));
        if (!strategy_first) layerwise();
        rejects([&] { lw.resolve(); });
    }
    {
        kvmem_server_options legacy;
        check(legacy.parse("--kvmem", [](const char *) { return ""; }));
        check(legacy.parse("--kvmem-query-scorer", [](const char *) { return "meanq-cosine"; }));
        legacy.resolve();
        check(legacy.query_scorer == kvmem::QueryScorer::MeanQCosine);
    }
    for (const auto flag : {"--kvmem-layerwise-mtp-history", "--kvmem-layerwise-metadata-mib"}) {
        kvmem_server_options unsupported;
        const char* value = std::string(flag) == "--kvmem-layerwise-mtp-history" ? "first-layer" : "256";
        check(unsupported.parse(flag, [&](const char*) { return value; }));
        rejects([&] { unsupported.resolve(); });
    }
    // Both EXEs use this resolver; omission, zero, disable conflicts and
    // overrides are part of the public contract, independent of GPU geometry.
    {
        kvmem::CliOptions defaults;
        defaults.resolve();
        check(!defaults.enabled && defaults.budget == 0 && defaults.payload_host_bytes == 0);
        auto parse_memory = [](kvmem::CliOptions & config, const char * flag, const char * value = "") {
            check(config.parse(flag, [&](const char *) { return value; }));
        };
        parse_memory(defaults, "--kvmem"); defaults.resolve();
        for(const char* value:{"0","4095","4096","4097","2147483647"}) {
            kvmem::CliOptions c;parse_memory(c,"--kvmem-cache-min-tokens",value);
            if(std::string(value)!="0") {
                rejects([&]{c.resolve();});parse_memory(c,"--kvmem");
            }
            c.resolve();check(c.cache_min_tokens==uint32_t(std::stoul(value)));
        }
        for(const char* value:{"-1","1.5","","2147483648"," 4096","4096x"})
            rejects([&]{kvmem::CliOptions c;parse_memory(c,"--kvmem-cache-min-tokens",value);});
        check(defaults.enabled && defaults.budget == 32768 && defaults.gen_reserve == 1024 &&
              defaults.payload_host_bytes == (16384ULL << 20) && defaults.sessions == 4);
        check(defaults.query_scorer == kvmem::QueryScorer::PageSoftmax && defaults.score_agg == 0 &&
              !defaults.lrfu && defaults.graph_alpha == 0.2);
        for (bool reverse : {false,true}) {
            kvmem::CliOptions cosine;
            parse_memory(cosine,"--kvmem");
            if (reverse) parse_memory(cosine,"--no-kvmem-lrfu");
            parse_memory(cosine,"--kvmem-query-scorer","meanq-cosine");
            if (!reverse) parse_memory(cosine,"--no-kvmem-lrfu");
            cosine.resolve();
            check(cosine.score_agg == 1 && !cosine.lrfu && cosine.graph_alpha == 0);
            parse_memory(cosine,"--kvmem-lrfu"); cosine.resolve(); check(cosine.lrfu);
            parse_memory(cosine,"--kvmem-score-agg","mean"); cosine.resolve(); check(cosine.score_agg == 0);
            parse_memory(cosine,"--kvmem-graph-alpha","0.2");
            cosine.resolve(); check(cosine.graph_alpha == 0.2 && cosine.lrfu);
        }
        kvmem::CliOptions page;
        parse_memory(page,"--kvmem"); parse_memory(page,"--kvmem-score-agg","max");
        page.resolve(); check(page.score_agg == 1 && !page.lrfu && page.graph_alpha == 0.2);
        parse_memory(page,"--kvmem-graph-alpha","0"); page.resolve(); check(page.graph_alpha == 0);
        parse_memory(page,"--kvmem-lrfu"); page.resolve(); check(page.lrfu);
        for (const char* value : {"nan","inf","-0.1","1.1","","0.2x"," 0.2"})
            rejects([&] {kvmem::CliOptions c; parse_memory(c,"--kvmem-graph-alpha",value);});
        for (const char* value : {"master","c","","softmax"})
            rejects([&] {kvmem::CliOptions c; parse_memory(c,"--kvmem-query-scorer",value);});
        rejects([&] {kvmem::CliOptions c; parse_memory(c,"--kvmem-score-agg","median");});
        rejects([&] {kvmem::CliOptions c; parse_memory(c,"--kvmem-query-scorer","meanq-cosine"); c.resolve();});
        rejects([&] {kvmem::CliOptions c; parse_memory(c,"--kvmem"); parse_memory(c,"--kvmem-lrfu-lambda","0.3"); c.resolve();});
        for (const char * flag : {"--kvmem-budget", "--kvmem-gen-reserve", "--kvmem-host-mib", "--kvmem-sessions"})
            for (const char * value : {"0", "-1", "1.5", "1x", " 1", "9999999999999999999999999"})
                rejects([&] { kvmem::CliOptions c; parse_memory(c, flag, value); });
        kvmem::CliOptions old_budget;
        parse_memory(old_budget, "--kvmem-budget", "384");
        parse_memory(old_budget, "--kvmem-lrfu");
        parse_memory(old_budget, "--no-kvmem-lrfu");
        parse_memory(old_budget, "--kvmem-disk-mib", "0");
        old_budget.resolve(); check(old_budget.enabled && !old_budget.lrfu && !old_budget.payload_disk_bytes);
        parse_memory(old_budget, "--no-kvmem");
        rejects([&] { old_budget.resolve(); });
        kvmem::CliOptions off;
        parse_memory(off, "--no-kvmem"); parse_memory(off, "--no-kvmem-lrfu");
        parse_memory(off, "--kvmem-disk-mib", "0"); off.resolve(); check(!off.enabled);
        kvmem::CliOptions spill;
        parse_memory(spill, "--kvmem"); parse_memory(spill, "--kvmem-disk-path", "directory with spaces");
        rejects([&] { spill.resolve(); });
        parse_memory(spill, "--kvmem-disk-mib", "128"); spill.resolve();
        check(spill.payload_disk_bytes == (128ULL << 20));
        parse_memory(spill, "--kvmem-disk-mib", "0"); rejects([&] { spill.resolve(); });
    }
    check(kvmem_cli_gpu_layers("-ngl", "all") == -2);
    check(kvmem_cli_gpu_layers("-ngl", "0") == 0);
    for (const char * value : {"auto", "-1", "1x", "999999999999", "-3", " 1"})
        rejects([&] { kvmem_cli_gpu_layers("-ngl", value); });
    for (const char * value : {"NaN", "inf", "1x", "-0.1", "1.1"})
        rejects([&] { kvmem_cli_real("ratio", value, 0, 1); });
    kvmem_server_options o;
    auto parse = [&](const char * flag, const char * value) {
        check(o.parse(flag, [&](const char *) { return value; }));
    };
    check(o.sink_tokens == 0);
    check(o.payload_host_bytes == 0 && o.payload_disk_bytes == 0 && o.payload_disk_dir.empty());
    parse("--kvmem-host-mib", "64"); parse("--kvmem-disk-mib", "256");
    parse("--kvmem-disk-path", "spill directory");
    check(o.payload_host_bytes == (64ULL << 20) && o.payload_disk_bytes == (256ULL << 20));
    check(o.payload_disk_dir == "spill directory");
    for (const char * bad : {"-1", "1.5", "1x", "2147483648"}) {
        rejects([&] { parse("--kvmem-host-mib", bad); });
        rejects([&] { parse("--kvmem-disk-mib", bad); });
    }
    rejects([&] { parse("--kvmem-host-mib", "0"); });
    parse("--kvmem-disk-mib", "0"); check(o.payload_disk_bytes == 0);
    rejects([&] { parse("--kvmem-disk-path", ""); });
    for (const char * value : {"0", "1", "128", "129", "1024", "2147483647"}) {
        parse("--kvmem-sink-tokens", value);
        check(o.sink_tokens == std::stoi(value));
    }
    for (const char * value : {"-1", "1.5", "128x", "", " 128", "2147483648", "9999999999999999999999"})
        rejects([&] { parse("--kvmem-sink-tokens", value); });
    rejects([&] { o.parse("--kvmem-sink-tokens", [](const char *) -> const char * {
        throw std::invalid_argument("missing value");
    }); });
    for (const char * flag : {"-lv", "--verbosity", "--log-verbosity"}) {
        parse(flag, "2"); check(o.verbosity == 2);
        for (const char * bad : {"-1", "6", "2x", "1.5", "999999999999"})
            rejects([&] { parse(flag, bad); });
    }
    parse("--kvmem-trace", ""); check(o.trace == 1);
    parse("--no-kvmem-trace", ""); check(o.trace == 0);
    parse("-t", "3"); parse("-tb", "5"); parse("-ub", "64");
    check(o.threads == 3 && o.threads_batch == 5 && o.ubatch == 64);
    parse("--flash-attn", "off"); check(o.flash_attn == LLAMA_FLASH_ATTN_TYPE_DISABLED);
    parse("-fa", "on"); check(o.flash_attn == LLAMA_FLASH_ATTN_TYPE_ENABLED);
    parse("-fa", "auto"); check(o.flash_attn == LLAMA_FLASH_ATTN_TYPE_AUTO);
    parse("-np", "1");
    parse("-np", "2"); check(o.parallel == 2);
    rejects([&] { parse("-np", "0"); });
    parse("-np", "3"); check(o.parallel == 3);
    parse("-np", "4"); check(o.parallel == 4);
    parse("-np", "5"); check(o.parallel == 5);
    parse("-np", "8"); check(o.parallel == 8);
    rejects([&] { parse("-np", "9"); });
    rejects([&] { parse("-ub", "0"); });
    rejects([&] { parse("-fa", "invalid"); });
    parse("--load-mode", "mmap+mlock"); check(o.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK);
    parse("--no-mmap", ""); check(o.load_mode == LLAMA_LOAD_MODE_NONE);
    parse("--mlock", ""); check(o.load_mode == LLAMA_LOAD_MODE_MLOCK);
    parse("--api-key", "one,two,\"comma,key\",\"escaped\"\"quote\"");
    check(o.api_keys == std::vector<std::string>({"one", "two", "comma,key", "escaped\"quote"}));
    rejects([&] { parse("--api-key", ""); });
    rejects([&] { parse("--api-key", "\"unclosed"); });
    rejects([&] { parse("--api-key", "secret\nvalue"); });
    check(std::string(kvmem_server_arg_alias("--predict")) == "--n-predict");
    check(std::string(kvmem_server_arg_alias("-mm")) == "--mmproj");
    check(std::string(kvmem_server_arg_alias("--path")) == "--ui-dir");
    parse("-to", "60"); parse("--threads-http", "3");
    check(o.timeout == 60 && o.threads_http == 3 && o.threads_http_set);
    rejects([&] { parse("--timeout", "-1"); });
    rejects([&] { parse("--threads-http", "3x"); });
    parse("--device", "CUDA1"); parse("-mg", "0"); parse("-sm", "none");
    check(o.device_names == "CUDA1" && o.main_gpu == 0 && o.split_mode == LLAMA_SPLIT_MODE_NONE);
    parse("-ts", "3/1"); check(o.tensor_split == std::vector<float>({3, 1}));
    parse("-ts", "0,0"); check(o.tensor_split == std::vector<float>({0, 0}));
    for (const char * bad : {"", "1,", "-1,1", "nan,1", "1x,2", "3e38,3e38"})
        rejects([&] { parse("--tensor-split", bad); });
    rejects([&] { parse("--split-mode", "bad"); });
    rejects([&] { parse("--main-gpu", "-2"); });
    std::map<std::string, std::string> environment = {
        {"LLAMA_ARG_MODEL", "model with spaces.gguf"}, {"LLAMA_ARG_UI", "false"},
        {"LLAMA_API_KEY", "env-key"}, {"LLAMA_ARG_MMPROJ_OFFLOAD", "ON"},
    };
    auto lookup = [&](const char * name) -> const char * {
        auto it = environment.find(name);
        return it == environment.end() ? nullptr : it->second.c_str();
    };
    auto args = kvmem_environment_args(lookup);
    check(args.size() == 6 && args[0].value == "--model" && args[1].value == "model with spaces.gguf");
    check(args[0].source == "env:LLAMA_ARG_MODEL");
    check(std::any_of(args.begin(), args.end(), [](const kvmem_start_arg & a) { return a.value == "--no-ui"; }));
    environment["LLAMA_ARG_ENDPOINT_METRICS"] = "true";
    auto with_metrics = kvmem_environment_args(lookup);
    check(std::any_of(with_metrics.begin(), with_metrics.end(), [](const kvmem_start_arg & a) { return a.value == "--metrics"; }));
    environment["LLAMA_ARG_UI"] = "sometimes";
    rejects([&] { kvmem_environment_args(lookup); });
    check(kvmem_config_key("-ngl") == "--n-gpu-layers");
    check(kvmem_config_key("--path") == "--ui-dir");
    check(kvmem_config_key("--no-mmap") == "--load-mode");
    // Multi-conversation host stores: absent flags must reproduce the
    // single-store server, so the struct defaults are part of the contract.
    check(kvmem_server_options{}.conversations == 1);
    check(kvmem_server_options{}.conversation_bytes == 0);
    check(o.conversations == 1 && o.conversation_bytes == 0);
    parse("--kvmem-session-ram-gb", "1.5"); check(o.conversation_bytes == 1610612736ull);
    for (const char * flag : {"--kvmem-nvme-gb", "--kvmem-nvme-dir", "--kvmem-raw-k-nvme",
                              "--kvmem-session-nvme-gb", "--kvmem-session-cache-dir"}) {
        rejects([&] { parse(flag, "1"); });
        rejects([&] { parse((std::string(flag) + "=1").c_str(), ""); });
    }
    for (const char * value : {"1", "2", "8", "64", "2147483647"}) {
        parse("--kvmem-conversations", value);
        check(o.conversations == std::stoi(value));
    }
    for (const char * value : {"0", "-1", "1.5", "2x", "", " 2", "2147483648", "9999999999999999999999"})
        rejects([&] { parse("--kvmem-conversations", value); });
    rejects([&] { o.parse("--kvmem-conversations", [](const char *) -> const char * {
        throw std::invalid_argument("missing value");
    }); });
    parse("--kvmem-conversations-gb", "0");
    check(o.conversation_bytes == 0);
    parse("--kvmem-conversations-gb", "0.5");
    check(o.conversation_bytes == 536870912ull);
    parse("--kvmem-conversations-gb", "24");
    check(o.conversation_bytes == 24ull << 30);
    for (const char * value : {"-1", "nan", "inf", "1x", "", " 1", "1048577"})
        rejects([&] { parse("--kvmem-conversations-gb", value); });
    rejects([&] { o.parse("--kvmem-conversations-gb", [](const char *) -> const char * {
        throw std::invalid_argument("missing value");
    }); });
    check(kvmem_config_key("--kvmem-conversations") == "--kvmem-conversations");
    check(kvmem_config_key("--kvmem-conversations-gb") == "--kvmem-conversations-gb");
    // Both parallel aliases accept exactly the supported lane counts.
    for (const char * flag : {"-np", "--parallel"}) {
        for (const char * value : {"2", "3", "4", "5", "6", "7", "8"}) {
            parse(flag, value);
            check(o.parallel == std::stoi(value));
        }
        rejects([&] { parse(flag, "0"); });
        rejects([&] { parse(flag, "9"); });
        parse(flag, "1");
        check(o.parallel == 1);
    }
    check(!o.metrics);
    parse("--metrics", "");
    check(o.metrics);
    // Speculative draft count validation & draft KV dtype defaults:
    // DFlash2 accepts 1..15 (even with KVMem enabled) and inherits target KV
    // when --spec-kv-dtype is omitted; MTP ReplaySSM still enforces 1..5 and
    // preserves its default f16 draft cache type.
    {
        check(kvmem_server_mtp_max_draft_tokens == 5);
        check(kvmem_server_dflash2_max_draft_tokens == 15);
        std::string err;
        for (int n : {1, 5, 7, 15}) {
            err.clear();
            check(kvmem_server_validate_spec_options(kvmem::SpeculativeAlgorithm::DFlash2, true, 2, n, err));
            check(err.empty());
            check(kvmem_server_validate_spec_options(kvmem::SpeculativeAlgorithm::DFlash2, false, 0, n, err));
            check(err.empty());
        }
        for (int bad : {0, -1, 16}) {
            err.clear();
            check(!kvmem_server_validate_spec_options(kvmem::SpeculativeAlgorithm::DFlash2, true, 0, bad, err));
            check(err.find("1..15") != std::string::npos);
            err.clear();
            check(!kvmem_server_validate_spec_options(kvmem::SpeculativeAlgorithm::DFlash2, false, 0, bad, err));
            check(err.find("1..15") != std::string::npos);
        }
        for (int n : {1, 2, 5}) {
            err.clear();
            check(kvmem_server_validate_spec_options(kvmem::SpeculativeAlgorithm::Mtp, true, 2, n, err));
            check(err.empty());
        }
        for (int bad : {0, 6, 15}) {
            err.clear();
            check(!kvmem_server_validate_spec_options(kvmem::SpeculativeAlgorithm::Mtp, true, 2, bad, err));
            check(err.find("ReplaySSM") != std::string::npos);
            check(err.find("1..5") != std::string::npos);
        }
        // Draft KV dtype resolution: DFlash2 inherits target (GGML_TYPE_COUNT) unless explicitly set.
        check(kvmem_server_resolve_spec_cache_type(kvmem::SpeculativeAlgorithm::DFlash2, false, GGML_TYPE_F16) == GGML_TYPE_COUNT);
        check(kvmem_server_resolve_spec_cache_type(kvmem::SpeculativeAlgorithm::DFlash2, true,  GGML_TYPE_F16) == GGML_TYPE_F16);
        check(kvmem_server_resolve_spec_cache_type(kvmem::SpeculativeAlgorithm::DFlash2, true,  GGML_TYPE_Q8_0) == GGML_TYPE_Q8_0);
        check(kvmem_server_resolve_spec_cache_type(kvmem::SpeculativeAlgorithm::Mtp,     false, GGML_TYPE_F16) == GGML_TYPE_F16);
        check(kvmem_server_resolve_spec_cache_type(kvmem::SpeculativeAlgorithm::Mtp,     true,  GGML_TYPE_Q8_0) == GGML_TYPE_Q8_0);
    }
    std::puts("server options: passed");
}
