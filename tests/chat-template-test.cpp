#include "kvmem-chat-template.h"
#include "chat.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

static void test_options() {
    using json = nlohmann::json;
    bool thinking = true;
    std::map<std::string, std::string> kwargs;
    std::string err;
    CHECK(kvmem_chat_template_override({{"chat_template_kwargs", {{"reasoning_effort", "xhigh"}, {"flag", true}, {"count", 2}, {"nested", {{"x", 7}}}}}}, thinking, kwargs, err));
    CHECK(kwargs["flag"] == "true" && kwargs["count"] == "2" && json::parse(kwargs["nested"])["x"] == 7);
    CHECK(kvmem_chat_template_override({{"reasoning_effort", "low"}}, thinking, kwargs, err));
    CHECK(kwargs["reasoning_effort"] == "\"low\"");
    CHECK(kvmem_chat_template_override({{"reasoning_effort", "default"}}, thinking, kwargs, err));
    CHECK(!kwargs.count("reasoning_effort") && thinking);
    CHECK(kvmem_chat_template_override({{"enable_thinking", true}, {"chat_template_kwargs", {{"enable_thinking", true}, {"reasoning_effort", "low"}}}, {"reasoning_effort", "none"}}, thinking, kwargs, err));
    CHECK(!thinking && kwargs["enable_thinking"] == "false" && !kwargs.count("reasoning_effort"));
    // Explicit enable_thinking=false without explicit effort must clear stale default effort.
    thinking = true;
    kwargs = {{"reasoning_effort", R"("xhigh")"}};
    CHECK(kvmem_chat_template_override({{"enable_thinking", false}}, thinking, kwargs, err));
    CHECK(!thinking && kwargs["enable_thinking"] == "false" && !kwargs.count("reasoning_effort"));
    CHECK(kvmem_chat_template_override({{"enable_thinking", true}}, thinking, kwargs, err));
    CHECK(thinking && kwargs["enable_thinking"] == "true");
    for (const auto & body : {json{{"chat_template_kwargs", "{}"}}, json{{"chat_template_kwargs", json::array()}},
                             json{{"enable_thinking", "false"}}, json{{"reasoning_effort", 2}},
                             json{{"chat_template_kwargs", {{"enable_thinking", "false"}}}},
                             json{{"chat_template_kwargs", {{"reasoning_effort", false}}}}}) {
        const auto saved = kwargs;
        CHECK(!kvmem_chat_template_override(body, thinking, kwargs, err));
        CHECK(thinking && kwargs == saved && !err.empty());
    }
}

static common_chat_params render(const common_chat_templates * tmpls, const nlohmann::json & options) {
    common_chat_templates_inputs inputs;
    common_chat_msg user;
    user.role = "user"; user.content = "Hello";
    inputs.messages = {user};
    inputs.enable_thinking = true;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    std::string err;
    CHECK(kvmem_chat_template_override(options, inputs.enable_thinking, inputs.chat_template_kwargs, err));
    return common_chat_templates_apply(tmpls, inputs);
}

static void test_default_effort() {
    using json = nlohmann::json;
    const std::string source = R"JINJA({% set effort = reasoning_effort | default('medium') %}{% if effort not in ['low','medium','high','xhigh'] %}{{ raise_exception('unsupported effort') }}{% endif %}{{ effort }}:{{ messages[0]['content'] }})JINJA";
    auto tmpls = common_chat_templates_init(nullptr, source);
    const auto caps = json::parse(common_chat_templates_get_caps(tmpls.get()).dump());
    CHECK(caps.at("reasoning_effort_levels") == json({"low","medium","high","xhigh"}));
    bool thinking = true;
    std::map<std::string, std::string> defaults;
    std::string err;
    CHECK(kvmem_chat_template_override({{"reasoning_effort","max"}}, thinking, defaults, err));
    kvmem_resolve_default_effort(caps, defaults);
    CHECK(defaults.at("reasoning_effort") == R"("xhigh")");
    common_chat_templates_inputs inputs;
    common_chat_msg user;
    user.role = "user"; user.content = "Hello";
    inputs.messages = {user};
    inputs.chat_template_kwargs = defaults;
    CHECK(common_chat_templates_apply(tmpls.get(), inputs).prompt.str().find("xhigh:Hello") != std::string::npos);
    CHECK(kvmem_chat_template_override({{"reasoning_effort","low"}}, thinking, inputs.chat_template_kwargs, err));
    CHECK(common_chat_templates_apply(tmpls.get(), inputs).prompt.str().find("low:Hello") != std::string::npos);
    CHECK(defaults.at("reasoning_effort") == R"("xhigh")");
    CHECK(kvmem_chat_template_override({{"reasoning_effort","max"}}, thinking, inputs.chat_template_kwargs, err));
    CHECK(inputs.chat_template_kwargs.at("reasoning_effort") == R"("max")");
    kvmem_resolve_default_effort(json::object(), defaults);
    CHECK(defaults.at("reasoning_effort") == R"("xhigh")");
    kvmem_resolve_default_effort({{"reasoning_effort_rejected", {"xhigh","max"}}}, defaults);
    CHECK(defaults.at("reasoning_effort") == R"("high")");
    defaults["reasoning_effort"] = R"("minimal")";
    kvmem_resolve_default_effort(caps, defaults);
    CHECK(defaults.at("reasoning_effort") == R"("low")");
    kvmem_resolve_default_effort({{"supports_reasoning_effort", false}}, defaults);
    CHECK(!defaults.count("reasoning_effort") && defaults.at("enable_thinking") == "true");
    kvmem_resolve_default_effort(caps, defaults);
    CHECK(!defaults.count("reasoning_effort"));
}

static void test_render() {
    const std::string source = R"JINJA({% if reasoning_effort is defined %}effort={{ reasoning_effort }};{% endif %}{% if flag is defined and flag is true %}typed-bool;{% endif %}{% if count is defined and count == 2 %}typed-number;{% endif %}{% for message in messages %}{{ '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %})JINJA";
    auto tmpls = common_chat_templates_init(nullptr, source);
    const auto chat = render(tmpls.get(), {{"reasoning_effort", "low"}, {"chat_template_kwargs", {{"flag", true}, {"count", 2}}}});
    CHECK(chat.prompt.str().find("effort=low;typed-bool;typed-number;") != std::string::npos);
    CHECK(chat.prompt.str().find("Hello") != std::string::npos);
    CHECK(render(tmpls.get(), {{"reasoning_effort", "default"}}).prompt.str().find("effort=") == std::string::npos);
}

static void test_generic_thinking_off() {
    using json = nlohmann::json;

    // 1. Muse Spark / Glimmer recipient-protocol template: ignores enable_thinking,
    //    rejects "none", defaults to "xhigh" (512).
    const std::string muse_tpl = R"JINJA(
{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}
{%- set effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}
{%- if reasoning_effort not in effort_map -%}{{ raise_exception('Unsupported reasoning_effort') }}{%- endif -%}
{{- '<|start|>system<|message|>Reasoning strength: ' ~ effort_map[reasoning_effort] ~ '.<|eot|>' -}}
{%- for m in messages -%}
{%- if m.role == 'user' -%}{{- '<|start|>user<|message|>' ~ m.content ~ '<|eot|>' -}}
{%- elif m.role == 'assistant' -%}
{%- if m.get('reasoning_content') -%}{{- '<|start|>assistant to=self<|message|>' ~ m.reasoning_content ~ '<|eom|>' -}}{%- endif -%}
{%- if m.get('tool_calls') -%}{{- '<|start|>assistant to=commentary<|message|>' ~ (m.content or '') ~ '<|eom|>' -}}{%- endif -%}
{{- '<|start|>assistant to=user<|message|>' ~ (m.content or '') ~ '<|eot|>' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|start|>assistant' -}}{%- endif -%}
)JINJA";
    {
        auto tmpls = common_chat_templates_init(nullptr, muse_tpl);
        const auto caps = json::parse(common_chat_templates_get_caps(tmpls.get()).dump());
        CHECK(!caps.at("supports_enable_thinking").get<bool>());
        CHECK(caps.at("reasoning_effort_disable").get<std::string>().empty());
        CHECK(caps.at("reasoning_effort_levels") == json({"low", "medium", "high", "xhigh"}));

        // Disabling thinking via reasoning_effort="none" must drop to lowest effort ("low" -> 8)
        // AND prefill closed empty to=self + to=user<|message|> when no tools are offered.
        const auto off = render(tmpls.get(), {{"reasoning_effort", "none"}});
        const std::string p = off.prompt.str();
        CHECK(p.find("Reasoning strength: 8.") != std::string::npos);
        CHECK(p.find("Reasoning strength: 512.") == std::string::npos);
        const std::string expected_gen = "<|start|>assistant to=self<|message|><|eom|><|start|>assistant to=user<|message|>";
        CHECK(off.generation_prompt == expected_gen);
        CHECK(p.size() >= expected_gen.size() && p.compare(p.size() - expected_gen.size(), expected_gen.size(), expected_gen) == 0);
        CHECK(off.thinking_close_sequence == "<|eom|><|start|>assistant to=user<|message|>");

        // Verify PEG parser extracts generated text cleanly as content with empty reasoning.
        common_chat_parser_params pp(off);
        pp.parser = off.parser;
        const auto parsed = common_chat_parse(common_chat_input("{\"ok\":true}"), false, pp);
        CHECK(parsed.reasoning_content.empty());
        CHECK(parsed.content == "{\"ok\":true}");

        // With tools enabled, thinking-off stops at <|start|>assistant so model can pick a tool or user.
        common_chat_templates_inputs tool_in;
        common_chat_msg user; user.role = "user"; user.content = "Call tool";
        tool_in.messages = {user};
        common_chat_tool fn; fn.name = "get_weather"; fn.description = "weather"; fn.parameters = R"({"type":"object","properties":{}})";
        tool_in.tools = {fn};
        tool_in.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;
        tool_in.enable_thinking = false;
        tool_in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        const auto off_tools = common_chat_templates_apply(tmpls.get(), tool_in);
        CHECK(off_tools.thinking_close_sequence == "<|eom|><|start|>assistant");
        CHECK(off_tools.generation_prompt == "<|start|>assistant to=self<|message|><|eom|><|start|>assistant");
    }

    // 2. GPT-OSS / Harmony channel-protocol template: ignores enable_thinking, defaults to high.
    const std::string harmony_tpl = R"JINJA(
{%- set reasoning_effort = reasoning_effort | default('high', true) -%}
{{- '<|start|>system<|message|>Reasoning: ' ~ reasoning_effort ~ '<|end|>' -}}
{%- for m in messages -%}
{%- if m.role == 'user' -%}{{- '<|start|>user<|message|>' ~ m.content ~ '<|end|>' -}}
{%- elif m.role == 'assistant' -%}
{%- if m.get('thinking') -%}{{- '<|start|>assistant<|channel|>analysis<|message|>' ~ m.thinking ~ '<|end|>' -}}{%- endif -%}
{{- '<|start|>assistant<|channel|>final<|message|>' ~ (m.content or '') ~ '<|return|>' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|start|>assistant' -}}{%- endif -%}
)JINJA";
    {
        auto tmpls = common_chat_templates_init(nullptr, harmony_tpl);
        const auto caps = json::parse(common_chat_templates_get_caps(tmpls.get()).dump());
        CHECK(!caps.at("supports_enable_thinking").get<bool>());
        const auto off = render(tmpls.get(), {{"reasoning_effort", "none"}});
        CHECK(off.thinking_close_sequence == "<|end|><|start|>assistant<|channel|>final<|message|>");
        CHECK(off.generation_prompt == "<|start|>assistant<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>");
        common_chat_parser_params pp(off);
        pp.parser = off.parser;
        const auto parsed = common_chat_parse(common_chat_input("Final answer."), false, pp);
        CHECK(parsed.reasoning_content.empty());
        CHECK(parsed.content == "Final answer.");
    }

    // 3. Generic <think>...</think> template that ignores enable_thinking (autoparser path).
    const std::string blind_think_tpl = R"JINJA(
{%- for m in messages -%}
{%- if m.role == 'user' -%}{{- '<|im_start|>user\n' ~ m.content ~ '<|im_end|>\n' -}}
{%- elif m.role == 'assistant' -%}{{- '<|im_start|>assistant\n' -}}{%- if m.get('reasoning_content') -%}{{- '<think>\n' ~ m.reasoning_content ~ '\n</think>\n' -}}{%- endif -%}{{- (m.content or '') ~ '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n<think>\n' -}}{%- endif -%}
)JINJA";
    {
        auto tmpls = common_chat_templates_init(nullptr, blind_think_tpl);
        const auto caps = json::parse(common_chat_templates_get_caps(tmpls.get()).dump());
        CHECK(!caps.at("supports_enable_thinking").get<bool>());
        const auto off = render(tmpls.get(), {{"reasoning_effort", "none"}});
        CHECK(off.generation_prompt.find("</think>") != std::string::npos);
        CHECK(off.prompt.str().find("</think>") != std::string::npos);
    }

    // 4. Template with native enable_thinking switch must keep its own rendering untouched.
    const std::string native_think_tpl = R"JINJA(
{%- for m in messages -%}
{%- if m.role == 'user' -%}{{- '<|im_start|>user\n' ~ m.content ~ '<|im_end|>\n' -}}
{%- elif m.role == 'assistant' -%}{{- '<|im_start|>assistant\n' ~ (m.content or '') ~ '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{%- if enable_thinking is defined and not enable_thinking -%}{{- '<|im_start|>assistant\n<think>\n\n</think>\n\n' -}}
{%- else -%}{{- '<|im_start|>assistant\n<think>\n' -}}{%- endif -%}
{%- endif -%}
)JINJA";
    {
        auto tmpls = common_chat_templates_init(nullptr, native_think_tpl);
        const auto caps = json::parse(common_chat_templates_get_caps(tmpls.get()).dump());
        CHECK(caps.at("supports_enable_thinking").get<bool>());
        const auto off = render(tmpls.get(), {{"reasoning_effort", "none"}});
        const std::string p = off.prompt.str();
        // Exactly one </think>, not doubled.
        const auto first = p.find("</think>");
        CHECK(first != std::string::npos && p.find("</think>", first + 1) == std::string::npos);
    }

    // 5. Template with native disable effort keyword ("off") must probe & select "off".
    const std::string off_effort_tpl = R"JINJA(
{%- set effort = reasoning_effort | default('high', true) -%}
{%- if effort not in ['off', 'low', 'high'] -%}{{ raise_exception('bad effort') }}{%- endif -%}
{{- 'effort=' ~ effort ~ '\n' -}}
{%- for m in messages -%}{{- '<|im_start|>' ~ m.role ~ '\n' ~ m.content ~ '<|im_end|>\n' -}}{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}
)JINJA";
    {
        auto tmpls = common_chat_templates_init(nullptr, off_effort_tpl);
        const auto caps = json::parse(common_chat_templates_get_caps(tmpls.get()).dump());
        CHECK(!caps.at("supports_enable_thinking").get<bool>());
        CHECK(caps.at("reasoning_effort_disable").get<std::string>() == "off");
        std::map<std::string, std::string> kw;
        bool thinking = true;
        std::string err;
        CHECK(kvmem_chat_template_override({{"reasoning_effort", "none"}}, thinking, kw, err));
        kvmem_resolve_thinking_effort(caps, thinking, kw);
        CHECK(kw.at("reasoning_effort") == R"("off")");
        const auto off = render(tmpls.get(), {{"reasoning_effort", "none"}});
        CHECK(off.prompt.str().find("effort=off\n") != std::string::npos);
    }
}

int main(int argc, char ** argv) {
    if (argc == 3 && std::string(argv[1]) == "--inspect") {
        using json = nlohmann::json;
        std::ifstream f(argv[2]); CHECK(bool(f));
        const std::string source((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        auto tmpls = common_chat_templates_init(nullptr, source);
        const auto caps = json::parse(common_chat_templates_get_caps(tmpls.get()).dump());
        const auto off = render(tmpls.get(), {{"reasoning_effort", "none"}});
        const auto low = render(tmpls.get(), {{"reasoning_effort", "low"}});
        common_chat_parser_params pp(off);
        pp.parser = off.parser;
        const auto parsed = common_chat_parse(common_chat_input("{\"ok\":true}"), false, pp);
        json report = {
            {"caps", caps},
            {"off_generation_prompt", off.generation_prompt},
            {"off_thinking_start_tag", off.thinking_start_tag},
            {"off_thinking_end_tags", off.thinking_end_tags},
            {"off_thinking_close_sequence", off.thinking_close_sequence},
            {"off_prompt_head", off.prompt.str().substr(0, 220)},
            {"off_prompt_tail", off.prompt.str().size() > 140 ? off.prompt.str().substr(off.prompt.str().size() - 140) : off.prompt.str()},
            {"low_prompt_head", low.prompt.str().substr(0, 220)},
            {"low_generation_prompt", low.generation_prompt},
            {"parsed_off_reasoning", parsed.reasoning_content},
            {"parsed_off_content", parsed.content},
        };
        std::puts(report.dump(2).c_str());
        return 0;
    }
    test_options();
    test_default_effort();
    test_render();
    test_generic_thinking_off();
    // Optional real GSQ model template extracted from its GGUF; no weights/GPU needed.
    if (argc > 1) {
        std::ifstream f(argv[1]); CHECK(bool(f));
        const std::string source((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        auto tmpls = common_chat_templates_init(nullptr, source);
        const auto low = render(tmpls.get(), {{"reasoning_effort", "low"}});
        const auto medium = render(tmpls.get(), {{"reasoning_effort", "medium"}});
        const auto high = render(tmpls.get(), {{"reasoning_effort", "xhigh"}});
        CHECK(low.prompt.str().find("Keep your thinking brief and focused") != std::string::npos);
        CHECK(high.prompt.str().find("validate key assumptions") != std::string::npos);
        CHECK(low.prompt.str() != medium.prompt.str() && medium.prompt.str() != high.prompt.str());
        CHECK(render(tmpls.get(), nlohmann::json::object()).prompt.str() == high.prompt.str());
        const auto off = render(tmpls.get(), {{"reasoning_effort", "none"}});
        CHECK(off.prompt.str().find("Reasoning effort is set to") == std::string::npos);
        bool rejected = false;
        try { render(tmpls.get(), {{"reasoning_effort", "high"}}); }
        catch (const std::exception &) { rejected = true; }
        CHECK(rejected);
        std::puts("actual GSQ low/medium/xhigh/default/none and invalid effort PASS");
    }
    std::puts("chat template options and native Jinja rendering PASS");
}
