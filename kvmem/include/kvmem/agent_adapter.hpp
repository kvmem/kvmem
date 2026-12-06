#pragma once

#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>

namespace kvmem {

enum class AgentAdapterMode { Off, Automatic, WorkBuddy };

inline std::optional<AgentAdapterMode> parse_agent_adapter_mode(std::string_view value) {
    if (value == "off") return AgentAdapterMode::Off;
    if (value == "auto") return AgentAdapterMode::Automatic;
    if (value == "workbuddy") return AgentAdapterMode::WorkBuddy;
    return std::nullopt;
}

inline constexpr const char* agent_adapter_mode_name(AgentAdapterMode mode) {
    switch (mode) {
    case AgentAdapterMode::Off: return "off";
    case AgentAdapterMode::Automatic: return "auto";
    case AgentAdapterMode::WorkBuddy: return "workbuddy";
    }
    return "auto";
}

inline bool is_workbuddy_user_agent(std::string_view user_agent) {
    std::size_t comment_depth = 0;
    while (!user_agent.empty()) {
        const char next = user_agent.front();
        if (comment_depth) {
            if (next == '(') ++comment_depth;
            if (next == ')') --comment_depth;
            user_agent.remove_prefix(next == '\\' && user_agent.size() > 1 ? 2 : 1);
            continue;
        }
        if (next == '(' || next == ' ' || next == '\t') {
            if (next == '(') ++comment_depth;
            user_agent.remove_prefix(1);
            continue;
        }
        const auto separator = user_agent.find_first_of(" \t(");
        const auto product = user_agent.substr(0, separator);
        constexpr std::string_view workbuddy = "WorkBuddy/";
        if (product.size() > workbuddy.size() &&
            product.compare(0, workbuddy.size(), workbuddy) == 0) {
            const auto version = product.substr(workbuddy.size());
            constexpr std::string_view token_chars =
                "!#$%&'*+-.^_`|~0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
            if (version.find_first_not_of(token_chars) == std::string_view::npos) return true;
        }
        if (separator == std::string_view::npos) break;
        user_agent.remove_prefix(separator);
    }
    return false;
}

namespace agent_adapter_detail {

struct ToolDescription {
    std::string_view name;
    std::string_view summary;
    std::string_view catalog_open = {};
    std::string_view catalog_close = {};
};

inline constexpr ToolDescription workbuddy_descriptions[] = {
    {"Bash", "Run Bash. Prefer file tools. Keep sandboxing on. Retrieve background results with TaskOutput."},
    {"DeferExecuteTool", "Invoke the exact deferred tool with parameters from ToolSearch."},
    {"Edit", "Replace exact text in a file. Read it first. Use replace_all deliberately."},
    {"Glob", "Find paths matching a glob."},
    {"Grep", "Find regex matches in files. Choose paths, count or content."},
    {"MultiEdit", "Read the file first. Apply exact replacements in order."},
    {"PowerShell", "Run Windows PowerShell. Prefer file tools. Keep sandboxing on."},
    {"Read", "Read a file by absolute path. Use ViewImage for images."},
    {"TaskCreate", "Create a task with a concrete subject and description."},
    {"TaskGet", "Get a task and dependencies by ID."},
    {"TaskOutput", "Retrieve output of a background task. Block only when needed."},
    {"TaskUpdate", "Update a task by ID. Mark complete after verification."},
    {"ViewImage", "Inspect an image file."},
    {"WebFetch", "Fetch a known URL."},
    {"WebSearch", "Search the web using focused queries. Cite sources used."},
    {"Write", "Write or overwrite a file. Read existing files first. Prefer Edit for targeted changes."},
    {"automation_update", "Manage scheduled automations. Supply schedule, time zone and prompt for recurring changes."},
    {"present_files", "Present existing local deliverables to the user."},
    {"show_widget", "Render a widget using widget_guidelines."},
    {"widget_guidelines", "Get authoring rules for the requested widget modules."},
    {"Agent", "Delegate an independent task. Match subagent_type to its access. Assign research only to read-only agents.",
     "<avaliable_subagents>", "</avaliable_subagents>"},
    {"Skill", "Load a matching skill before acting. Skip already-loaded skills. Use ToolSearch for names in the deferred directory.",
     "<available_skills>", "</available_skills>"},
    {"TaskList", "List tasks, IDs, states and dependencies."},
    {"ToolSearch", "Discover deferred tools by exact tool_names or keyword queries. Load schema, then call DeferExecuteTool.",
     "<available_deferred_tools>", "</available_deferred_tools>"},
};

inline std::optional<std::string> compact_description(const ToolDescription& tool,
                                                       std::string_view original) {
    std::string result(tool.summary);
    if (tool.catalog_open.empty()) return result;
    const auto start = original.find(tool.catalog_open);
    const auto end = original.find(tool.catalog_close);
    if (start == std::string_view::npos || end == std::string_view::npos ||
        end < start + tool.catalog_open.size() ||
        original.find(tool.catalog_open, start + tool.catalog_open.size()) != std::string_view::npos ||
        original.find(tool.catalog_close, end + tool.catalog_close.size()) != std::string_view::npos) {
        return std::nullopt;
    }
    result += '\n';
    result += original.substr(start, end + tool.catalog_close.size() - start);
    return result;
}

template<class Json>
void remove_schema_descriptions(Json& schema) {
    if (!schema.is_object()) return;
    const auto description = schema.find("description");
    if (description != schema.end() && description->is_string()) schema.erase(description);

    // Visit schema-bearing keywords only. Literal defaults, examples, consts and enums
    // may themselves contain an application field named "description".
    for (const auto* key : {"properties", "patternProperties", "$defs", "definitions",
                            "dependentSchemas", "dependencies"}) {
        auto child = schema.find(key);
        if (child != schema.end() && child->is_object()) {
            for (auto& entry : *child) remove_schema_descriptions(entry);
        }
    }
    for (const auto* key : {"allOf", "anyOf", "oneOf", "prefixItems", "items"}) {
        auto child = schema.find(key);
        if (child != schema.end() && child->is_array()) {
            for (auto& entry : *child) remove_schema_descriptions(entry);
        }
    }
    for (const auto* key : {"items", "additionalItems", "additionalProperties", "contains",
                            "if", "then", "else", "not", "propertyNames", "unevaluatedItems",
                            "unevaluatedProperties", "contentSchema"}) {
        auto child = schema.find(key);
        if (child != schema.end()) remove_schema_descriptions(*child);
    }
}

} // namespace agent_adapter_detail

// Apply once per request, before chat-template rendering. Uses the caller's
// request JSON type across OpenAI Chat, OpenAI Responses, and Anthropic Messages
// tool shapes, with no dependency on a backend, a tokenizer, or sessions.
template<class Json>
void adapt_agent_tools(Json& request, std::string_view user_agent,
                       AgentAdapterMode mode = AgentAdapterMode::Automatic) {
    if (mode == AgentAdapterMode::Off ||
        (mode == AgentAdapterMode::Automatic && !is_workbuddy_user_agent(user_agent))) return;
    if (!request.is_object()) return;
    auto tools = request.find("tools");
    if (tools == request.end() || !tools->is_array()) return;
    for (auto& item : *tools) {
        if (!item.is_object()) continue;
        Json* target = nullptr;
        const char* schema_key = nullptr;
        auto function = item.find("function");
        const auto type = item.find("type");
        if (function != item.end()) {
            if (type == item.end() || !type->is_string() ||
                type->template get_ref<const std::string&>() != "function" ||
                !function->is_object()) {
                continue;
            }
            target = &(*function);
            schema_key = "parameters";
        } else if (type != item.end()) {
            if (!type->is_string()) continue;
            const std::string& kind = type->template get_ref<const std::string&>();
            if (kind == "function") {
                schema_key = "parameters";
            } else if (kind == "custom") {
                schema_key = "input_schema";
            } else {
                continue;
            }
            target = &item;
        } else {
            target = &item;
            schema_key = "input_schema";
        }

        const auto name = target->find("name");
        auto description = target->find("description");
        auto schema = target->find(schema_key);
        if (name == target->end() || !name->is_string() || description == target->end() ||
            !description->is_string() || (schema != target->end() && !schema->is_object())) continue;
        const std::string_view name_text = name->template get_ref<const std::string&>();
        for (const auto& tool : agent_adapter_detail::workbuddy_descriptions) {
            if (tool.name != name_text) continue;
            auto summary = agent_adapter_detail::compact_description(
                tool, description->template get_ref<const std::string&>());
            if (summary) {
                *description = std::string(*summary);
                if (schema != target->end()) agent_adapter_detail::remove_schema_descriptions(*schema);
            }
            break;
        }
    }
}

} // namespace kvmem
