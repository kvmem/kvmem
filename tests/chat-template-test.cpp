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

int main(int argc, char ** argv) {
    test_options();
    test_default_effort();
    test_render();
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
