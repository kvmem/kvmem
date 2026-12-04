#pragma once

#include "nlohmann/json.hpp"

#include <map>
#include <string>

// Keep llama.cpp's JSON-serialized kwargs representation. Templates render and
// validate model-specific effort levels; the server does not invent prompts.
inline bool kvmem_chat_template_override(const nlohmann::json & body, bool & thinking,
        std::map<std::string, std::string> & kwargs, std::string & err) {
    using json = nlohmann::json;
    bool enabled = thinking;
    auto merged = kwargs;
    const auto read_enable = [&](const json & obj) {
        const auto it = obj.find("enable_thinking");
        if (it == obj.end()) return true;
        if (!it->is_boolean()) {
            err = "enable_thinking must be a boolean";
            return false;
        }
        enabled = it->get<bool>();
        return true;
    };
    if (!body.is_object()) { err = "request must be a JSON object"; return false; }
    if (body.contains("kvmem") && body["kvmem"].is_object() && !read_enable(body["kvmem"])) return false;
    if (!read_enable(body)) return false;
    const json * effort = nullptr;
    const auto kw = body.find("chat_template_kwargs");
    if (kw != body.end() && !kw->is_null()) {
        if (!kw->is_object()) { err = "chat_template_kwargs must be a JSON object"; return false; }
        if (!read_enable(*kw)) return false;
        for (const auto & item : kw->items()) merged[item.key()] = item.value().dump();
        if (kw->contains("reasoning_effort")) effort = &(*kw)["reasoning_effort"];
    }
    if (body.contains("reasoning_effort") && !body["reasoning_effort"].is_null()) effort = &body["reasoning_effort"];
    if (effort) {
        if (!effort->is_string() || effort->get_ref<const std::string &>().empty()) {
            err = "reasoning_effort must be a nonempty string";
            return false;
        }
        const auto & level = effort->get_ref<const std::string &>();
        if (level == "none" || level == "off") {
            enabled = false;
            merged.erase("reasoning_effort");
        } else if (level == "default") {
            merged.erase("reasoning_effort");
        } else {
            merged["reasoning_effort"] = effort->dump();
        }
    } else if (!enabled) {
        // Clear any inherited startup reasoning_effort when a request turns
        // thinking off; strict templates (e.g. Qwen4-35B-A3B) reject
        // enable_thinking=false paired with a stale non-off reasoning_effort.
        merged.erase("reasoning_effort");
    }
    // Avoid a stale default kwarg overriding a request's explicit switch during rendering.
    merged["enable_thinking"] = json(enabled).dump();
    thinking = enabled;
    kwargs = std::move(merged);
    return true;
}
