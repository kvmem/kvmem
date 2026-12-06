#include "kvmem/agent_adapter.hpp"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

using OrderedJson = nlohmann::ordered_json;
using kvmem::AgentAdapterMode;

constexpr std::string_view kWorkBuddyUA = "CLI/2.176.0 WorkBuddy/2.176.0";

void require(bool result, const char* message) {
    if (!result) throw std::runtime_error(message);
}

void check_nlohmann_ordered() {
    const OrderedJson input = OrderedJson::parse(R"({
      "messages": [{"role": "system", "content": "Rules"}, {"role": "user", "content": "Edit file"}],
      "tool_choice": {"type": "function", "function": {"name": "Write"}},
      "tools": [
        {
          "type": "function",
          "function": {
            "name": "Write",
            "description": "Verbose Write instructions",
            "strict": true,
            "parameters": {
              "type": "object",
              "description": "Root schema note",
              "additionalProperties": false,
              "properties": {
                "file_path": {"type": "string", "description": "Path to file", "minLength": 1},
                "description": {
                  "type": "object",
                  "description": "Field named description",
                  "default": {"description": "Default literal"},
                  "enum": [{"description": "Enum literal"}],
                  "properties": {"description": {"const": {"description": "Const literal"}}}
                }
              },
              "required": ["file_path"]
            }
          }
        },
        {
          "type": "function",
          "name": "Edit",
          "description": "Verbose Edit instructions",
          "parameters": {
            "type": "object",
            "description": "Edit schema note",
            "properties": {
              "old_string": {"type": "string", "description": "Old text"}
            }
          }
        },
        {
          "name": "Bash",
          "description": "Verbose Bash instructions",
          "input_schema": {
            "type": "object",
            "description": "Bash schema note",
            "properties": {
              "command": {"type": "string", "description": "Command text"}
            }
          }
        },
        {
          "type": "custom",
          "name": "MultiEdit",
          "description": "Verbose MultiEdit instructions",
          "input_schema": {
            "type": "object",
            "description": "MultiEdit schema note"
          }
        },
        {
          "type": "function",
          "function": {
            "name": "ToolSearch",
            "description": "Header\n<available_deferred_tools>\nfoo__bar: Desc\n</available_deferred_tools>\nFooter"
          }
        },
        {
          "type": "function",
          "function": {
            "name": "UnknownMcpTool",
            "description": "Preserve unknown tool",
            "parameters": {"description": "Preserve unknown schema"}
          }
        }
      ]
    })");

    OrderedJson req = input;
    kvmem::adapt_agent_tools(req, "curl/8.0");
    require(req == input, "automatic mode ignores non-WorkBuddy");

    kvmem::adapt_agent_tools(req, kWorkBuddyUA, AgentAdapterMode::Off);
    require(req == input, "off mode ignores WorkBuddy");

    kvmem::adapt_agent_tools(req, kWorkBuddyUA);
    require(req["messages"] == input["messages"], "messages preserved");
    require(req["tool_choice"] == input["tool_choice"], "tool_choice preserved");
    require(req["tools"][5] == input["tools"][5], "unknown tool untouched");

    // Verify OpenAI Chat tool schema rewriting & literal preservation.
    OrderedJson expected_write = input["tools"][0]["function"];
    expected_write["description"] =
        "Write or overwrite a file. Read existing files first. Prefer Edit for targeted changes.";
    expected_write["parameters"].erase("description");
    expected_write["parameters"]["properties"]["file_path"].erase("description");
    expected_write["parameters"]["properties"]["description"].erase("description");
    require(req["tools"][0]["function"] == expected_write, "Chat tool adapted exactly");

    // Verify Responses flat tool & Anthropic input_schema tools.
    require(req["tools"][1]["description"] ==
            "Replace exact text in a file. Read it first. Use replace_all deliberately.",
            "Responses flat tool summary mismatch");
    require(!req["tools"][1]["parameters"].contains("description"), "Responses schema description removed");
    require(!req["tools"][1]["parameters"]["properties"]["old_string"].contains("description"),
            "Responses property description removed");

    require(req["tools"][2]["description"] ==
            "Run Bash. Prefer file tools. Keep sandboxing on. Retrieve background results with TaskOutput.",
            "Anthropic tool summary mismatch");
    require(!req["tools"][2]["input_schema"].contains("description"), "Anthropic schema description removed");
    require(!req["tools"][2]["input_schema"]["properties"]["command"].contains("description"),
            "Anthropic property description removed");

    require(req["tools"][3]["description"] ==
            "Read the file first. Apply exact replacements in order.",
            "Custom input_schema tool mismatch");
    require(!req["tools"][3]["input_schema"].contains("description"), "Custom schema description removed");

    require(req["tools"][4]["function"]["description"].get<std::string>().find(
                "<available_deferred_tools>\nfoo__bar: Desc\n</available_deferred_tools>") != std::string::npos,
            "ToolSearch catalog preserved");

    // Also test unordered nlohmann::json instantiation.
    nlohmann::json unordered = nlohmann::json::parse(input.dump());
    kvmem::adapt_agent_tools(unordered, kWorkBuddyUA);
    require(unordered["tools"][0]["function"]["description"].get<std::string>() ==
                expected_write["description"].get<std::string>(),
            "nlohmann::json instantiation works");

    // Idempotency across turns.
    OrderedJson replay = req;
    kvmem::adapt_agent_tools(replay, kWorkBuddyUA);
    require(replay == req, "idempotent across turns");
}

} // namespace

int main() try {
    check_nlohmann_ordered();
    std::puts("agent adapter nlohmann test: passed");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
