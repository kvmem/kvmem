#include "kvmem/agent_adapter.hpp"

#include <cstdio>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

using kvmem::AgentAdapterMode;

// Minimal C++17 JSON DOM verifying agent_adapter.hpp needs no external JSON library.
struct TestJson {
    using Object = std::map<std::string, TestJson>;
    using Array = std::vector<TestJson>;
    using Value = std::variant<std::nullptr_t, bool, std::string, Array, Object>;

    Value data = nullptr;

    TestJson() = default;
    TestJson(std::nullptr_t) : data(nullptr) {}
    TestJson(bool b) : data(b) {}
    TestJson(const char* s) : data(std::string(s)) {}
    TestJson(std::string s) : data(std::move(s)) {}
    TestJson(Array a) : data(std::move(a)) {}
    TestJson(Object o) : data(std::move(o)) {}

    bool is_object() const { return std::holds_alternative<Object>(data); }
    bool is_array() const { return std::holds_alternative<Array>(data); }
    bool is_string() const { return std::holds_alternative<std::string>(data); }

    template<class T>
    const std::string& get_ref() const {
        if (!is_string()) throw std::runtime_error("not a string");
        return std::get<std::string>(data);
    }

    struct iterator {
        Object::iterator obj_it;
        Array::iterator arr_it;
        bool is_obj = false;

        TestJson& operator*() const { return is_obj ? obj_it->second : *arr_it; }
        TestJson* operator->() const { return &(operator*()); }
        iterator& operator++() {
            if (is_obj) ++obj_it;
            else ++arr_it;
            return *this;
        }
        bool operator==(const iterator& o) const {
            if (is_obj != o.is_obj) return false;
            return is_obj ? (obj_it == o.obj_it) : (arr_it == o.arr_it);
        }
        bool operator!=(const iterator& o) const { return !(*this == o); }
    };

    iterator begin() {
        if (is_object()) return {std::get<Object>(data).begin(), {}, true};
        if (is_array()) return {{}, std::get<Array>(data).begin(), false};
        throw std::runtime_error("not iterable");
    }

    iterator end() {
        if (is_object()) return {std::get<Object>(data).end(), {}, true};
        if (is_array()) return {{}, std::get<Array>(data).end(), false};
        return {Object::iterator{}, Array::iterator{}, false};
    }

    iterator find(const char* key) {
        if (!is_object()) return end();
        auto& obj = std::get<Object>(data);
        auto it = obj.find(key);
        return it == obj.end() ? end() : iterator{it, {}, true};
    }

    void erase(iterator pos) {
        if (!is_object() || !pos.is_obj) throw std::runtime_error("erase requires object iterator");
        std::get<Object>(data).erase(pos.obj_it);
    }

    bool operator==(const TestJson& other) const { return data == other.data; }
    bool operator!=(const TestJson& other) const { return !(*this == other); }
};

TestJson obj(std::initializer_list<std::pair<const std::string, TestJson>> fields) {
    TestJson::Object out;
    for (const auto& [k, v] : fields) out.emplace(k, v);
    return TestJson(std::move(out));
}

TestJson arr(std::initializer_list<TestJson> items) {
    return TestJson(TestJson::Array(items));
}

void require(bool result, const char* message) {
    if (!result) throw std::runtime_error(message);
}

constexpr std::string_view kWorkBuddyUA = "CLI/2.176.0 WorkBuddy/2.176.0";

void check_mode_and_user_agent() {
    require(kvmem::parse_agent_adapter_mode("off") == AgentAdapterMode::Off, "parse off");
    require(kvmem::parse_agent_adapter_mode("auto") == AgentAdapterMode::Automatic, "parse auto");
    require(kvmem::parse_agent_adapter_mode("workbuddy") == AgentAdapterMode::WorkBuddy, "parse workbuddy");
    require(!kvmem::parse_agent_adapter_mode("unknown"), "unknown mode rejected");
    require(std::string_view(kvmem::agent_adapter_mode_name(AgentAdapterMode::Off)) == "off", "off name");
    require(std::string_view(kvmem::agent_adapter_mode_name(AgentAdapterMode::Automatic)) == "auto", "auto name");
    require(std::string_view(kvmem::agent_adapter_mode_name(AgentAdapterMode::WorkBuddy)) == "workbuddy", "workbuddy name");

    require(kvmem::is_workbuddy_user_agent(kWorkBuddyUA), "basic UA");
    require(kvmem::is_workbuddy_user_agent("WorkBuddy/1.0"), "solo WorkBuddy UA");
    require(kvmem::is_workbuddy_user_agent("CLI/2.176.0 (comment) WorkBuddy/2.176.0"), "after comment");
    for (const auto* ua : {"", "OtherWorkBuddy/1.0", "curl/8.0", "CLI/2.176.0 WorkBuddy/",
                           "CLI/2.176.0 (like WorkBuddy/2.176.0)",
                           "CLI/2.176.0 (nested (product WorkBuddy/2.176.0) comment)",
                           R"(CLI/2.176.0 (escaped \) WorkBuddy/2.176.0))",
                           "CLI/2.176.0 WorkBuddy/2.176.0)"}) {
        require(!kvmem::is_workbuddy_user_agent(ua), "unrelated UA matched");
    }
}

void check_shapes_and_rules() {
    const TestJson write_schema = obj({
        {"type", "object"},
        {"description", "Root schema description"},
        {"additionalProperties", false},
        {"properties", obj({
            {"file_path", obj({{"type", "string"}, {"description", "Absolute file path"}})},
            {"description", obj({
                {"type", "object"},
                {"description", "Field named description"},
                {"default", obj({{"description", "Default literal"}})},
                {"enum", arr({obj({{"description", "Enum literal"}})})},
                {"properties", obj({
                    {"description", obj({{"const", obj({{"description", "Const literal"}})}})}
                })}
            })}
        })},
        {"required", arr({"file_path"})}
    });

    const TestJson chat_tool = obj({
        {"type", "function"},
        {"function", obj({
            {"name", "Write"},
            {"description", "Very verbose Write docs"},
            {"strict", true},
            {"parameters", write_schema}
        })}
    });
    const TestJson responses_tool = obj({
        {"type", "function"},
        {"name", "Edit"},
        {"description", "Very verbose Edit docs"},
        {"parameters", obj({
            {"type", "object"},
            {"description", "Edit root description"},
            {"properties", obj({
                {"old_string", obj({{"type", "string"}, {"description", "Text to replace"}})}
            })}
        })}
    });
    const TestJson anthropic_tool = obj({
        {"name", "Read"},
        {"description", "Very verbose Read docs"},
        {"input_schema", obj({
            {"type", "object"},
            {"description", "Read root description"},
            {"properties", obj({
                {"file_path", obj({{"type", "string"}, {"description", "Path to read"}})}
            })}
        })}
    });
    const TestJson tool_search = obj({
        {"type", "function"},
        {"function", obj({
            {"name", "ToolSearch"},
            {"description", "Long preamble\n<available_deferred_tools>\nns__a: A\n</available_deferred_tools>\ntrailer"}
        })}
    });
    const TestJson skill_tool = obj({
        {"type", "function"},
        {"function", obj({
            {"name", "Skill"},
            {"description", "Long skill rules\n<available_skills>\n- skill-a\n</available_skills>"}
        })}
    });
    const TestJson agent_tool = obj({
        {"type", "function"},
        {"function", obj({
            {"name", "Agent"},
            {"description", "Long agent rules\n<avaliable_subagents>\n- research\n</avaliable_subagents>"}
        })}
    });
    const TestJson unknown_tool = obj({
        {"type", "function"},
        {"function", obj({
            {"name", "CustomMcpTool"},
            {"description", "Keep intact"},
            {"parameters", obj({{"description", "Keep schema description"}})}
        })}
    });

    const TestJson input = obj({
        {"messages", arr({obj({{"role", "user"}, {"content", "hello"}})})},
        {"tools", arr({chat_tool, responses_tool, anthropic_tool, tool_search, skill_tool, agent_tool, unknown_tool})}
    });

    TestJson other = input;
    kvmem::adapt_agent_tools(other, "curl/8.0");
    require(other == input, "automatic mode must ignore non-WorkBuddy clients");

    TestJson off = input;
    kvmem::adapt_agent_tools(off, kWorkBuddyUA, AgentAdapterMode::Off);
    require(off == input, "off mode must ignore WorkBuddy");

    TestJson req = input;
    kvmem::adapt_agent_tools(req, kWorkBuddyUA);

    const auto& tools = std::get<TestJson::Array>(std::get<TestJson::Object>(req.data).at("tools").data);
    require(tools.size() == 7, "tool count preserved");

    // 1. OpenAI Chat Completions nested shape + schema literal preservation
    const auto& fn0 = std::get<TestJson::Object>(std::get<TestJson::Object>(tools[0].data).at("function").data);
    require(fn0.at("description").get_ref<std::string>() ==
            "Write or overwrite a file. Read existing files first. Prefer Edit for targeted changes.",
            "Write summary mismatch");
    const auto& p0 = std::get<TestJson::Object>(fn0.at("parameters").data);
    require(p0.find("description") == p0.end(), "root schema description removed");
    const auto& props0 = std::get<TestJson::Object>(p0.at("properties").data);
    require(std::get<TestJson::Object>(props0.at("file_path").data).find("description") ==
            std::get<TestJson::Object>(props0.at("file_path").data).end(),
            "property description removed");
    const auto& desc_prop = std::get<TestJson::Object>(props0.at("description").data);
    require(desc_prop.find("description") == desc_prop.end(), "description field schema annotation removed");
    require(std::get<TestJson::Object>(desc_prop.at("default").data).at("description").get_ref<std::string>() ==
            "Default literal",
            "default literal preserved");

    // 2. OpenAI Responses flat tool shape
    const auto& fn1 = std::get<TestJson::Object>(tools[1].data);
    require(fn1.at("description").get_ref<std::string>() ==
            "Replace exact text in a file. Read it first. Use replace_all deliberately.",
            "Responses flat tool summary mismatch");
    require(std::get<TestJson::Object>(fn1.at("parameters").data).find("description") ==
            std::get<TestJson::Object>(fn1.at("parameters").data).end(),
            "Responses flat parameters description removed");

    // 3. Anthropic Messages input_schema shape
    const auto& fn2 = std::get<TestJson::Object>(tools[2].data);
    require(fn2.at("description").get_ref<std::string>() ==
            "Read a file by absolute path. Use ViewImage for images.",
            "Anthropic tool summary mismatch");
    require(std::get<TestJson::Object>(fn2.at("input_schema").data).find("description") ==
            std::get<TestJson::Object>(fn2.at("input_schema").data).end(),
            "Anthropic input_schema description removed");

    // 4. Discovery catalogs preserved cleanly
    require(std::get<TestJson::Object>(std::get<TestJson::Object>(tools[3].data).at("function").data)
                .at("description").get_ref<std::string>().find("<available_deferred_tools>\nns__a: A\n</available_deferred_tools>") != std::string::npos,
            "ToolSearch catalog preserved");
    require(std::get<TestJson::Object>(std::get<TestJson::Object>(tools[4].data).at("function").data)
                .at("description").get_ref<std::string>().find("<available_skills>\n- skill-a\n</available_skills>") != std::string::npos,
            "Skill catalog preserved");
    require(std::get<TestJson::Object>(std::get<TestJson::Object>(tools[5].data).at("function").data)
                .at("description").get_ref<std::string>().find("<avaliable_subagents>\n- research\n</avaliable_subagents>") != std::string::npos,
            "Agent catalog preserved");

    // 5. Unknown MCP tool untouched
    require(tools[6] == unknown_tool, "unknown tool untouched");

    // 6. Idempotent & explicit mode without User-Agent
    TestJson replay = req;
    kvmem::adapt_agent_tools(replay, kWorkBuddyUA);
    require(replay == req, "idempotent adaptation");

    TestJson forced = input;
    kvmem::adapt_agent_tools(forced, "", AgentAdapterMode::WorkBuddy);
    require(forced == req, "explicit WorkBuddy mode works without UA");

    // 7. Malformed / ambiguous catalog preserved unchanged
    TestJson malformed = obj({
        {"tools", arr({
            TestJson(nullptr),
            obj({{"type", "function"}, {"function", obj({
                {"name", "ToolSearch"},
                {"description", "Missing close <available_deferred_tools>"}
            })}}),
            obj({{"type", "function"}, {"function", obj({
                {"name", "ToolSearch"},
                {"description", "</available_deferred_tools><available_deferred_tools>x</available_deferred_tools>"}
            })}}),
            obj({{"type", "function"}, {"function", obj({
                {"name", "ToolSearch"},
                {"description", "<available_deferred_tools>x</available_deferred_tools></available_deferred_tools>"}
            })}})
        })}
    });
    const TestJson malformed_orig = malformed;
    kvmem::adapt_agent_tools(malformed, kWorkBuddyUA);
    require(malformed == malformed_orig, "malformed and ambiguous catalogs preserved");
}

} // namespace

int main() try {
    check_mode_and_user_agent();
    check_shapes_and_rules();
    std::puts("agent adapter test: passed");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
