#pragma once

#include "nlohmann/json.hpp"

#include <algorithm>
#include <map>
#include <string>
#include <vector>

// Apply the console's effort fallback once, before copying defaults to other
// lanes and /props. Per-request overrides still go through the actual template.
inline void kvmem_resolve_default_effort(const nlohmann::json & caps,
        std::map<std::string, std::string> & kwargs) {
    using json = nlohmann::json;
    const auto it = kwargs.find("reasoning_effort");
    if (it == kwargs.end()) return;
    const auto level = json::parse(it->second).get<std::string>();
    auto allowed = caps.value("reasoning_effort_levels", std::vector<std::string>{});
    if (allowed.empty()) {
        if (!caps.value("supports_reasoning_effort", true)) {
            kwargs.erase(it);
            return;
        }
        const auto rejected = caps.value("reasoning_effort_rejected", std::vector<std::string>{});
        if (rejected.empty()) return; // Older templates provide no level information.
        for (const auto * candidate : {"minimal", "low", "medium", "high", "xhigh", "max"}) {
            if (std::find(rejected.begin(), rejected.end(), candidate) == rejected.end()) {
                allowed.emplace_back(candidate);
            }
        }
    }
    if (allowed.empty()) {
        kwargs.erase(it);
    } else if (std::find(allowed.begin(), allowed.end(), level) == allowed.end()) {
        it->second = json(level == "xhigh" || level == "max" ? allowed.back() : allowed.front()).dump();
    }
}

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
        if (level == "none") {
            enabled = false;
            merged.erase("reasoning_effort");
        } else if (level == "default") {
            merged.erase("reasoning_effort");
        } else {
            merged["reasoning_effort"] = effort->dump();
        }
    }
    // Avoid a stale default kwarg overriding a request's explicit switch during rendering.
    merged["enable_thinking"] = json(enabled).dump();
    thinking = enabled;
    kwargs = std::move(merged);
    return true;
}
