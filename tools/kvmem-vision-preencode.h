#pragma once

#include "nlohmann/json.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

// Parse a POST /v1/vision/preencode JSON payload into a validated image data URL.
// Accepts {"image_url": "data:image/...;base64,..."}, {"image_url": {"url": "..."}},
// {"data_url": "..."}, or {"image_base64": "<raw-or-data-url>"}.
// Rejects remote URLs (http/https/file) to avoid unintended network/file fetches.
inline bool kvmem_parse_preencode_request(const nlohmann::json & body,
                                          std::string & data_url_out,
                                          std::string & err_out) {
    data_url_out.clear();
    err_out.clear();
    if (!body.is_object()) {
        err_out = "request body must be a JSON object";
        return false;
    }

    std::string raw;
    bool allow_raw_base64 = false;
    if (body.contains("image_url")) {
        const auto & field = body.at("image_url");
        if (field.is_string()) {
            raw = field.get<std::string>();
        } else if (field.is_object() && field.contains("url") && field.at("url").is_string()) {
            raw = field.at("url").get<std::string>();
        } else {
            err_out = "'image_url' must be a data URL string or {\"url\": \"...\"}";
            return false;
        }
    } else if (body.contains("data_url")) {
        const auto & field = body.at("data_url");
        if (!field.is_string()) {
            err_out = "'data_url' must be a string";
            return false;
        }
        raw = field.get<std::string>();
    } else if (body.contains("image_base64")) {
        const auto & field = body.at("image_base64");
        if (!field.is_string()) {
            err_out = "'image_base64' must be a string";
            return false;
        }
        raw = field.get<std::string>();
        allow_raw_base64 = true;
    } else {
        err_out = "missing 'image_url', 'data_url', or 'image_base64'";
        return false;
    }

    if (raw.empty()) {
        err_out = "image payload must not be empty";
        return false;
    }
    if (allow_raw_base64 && raw.rfind("data:", 0) != 0) {
        if (raw.find("://") != std::string::npos) {
            err_out = "only base64 image data URLs are supported";
            return false;
        }
        raw = "data:image/png;base64," + raw;
    }
    if (raw.rfind("data:image/", 0) != 0) {
        err_out = "only 'data:image/...;base64,...' URLs are supported";
        return false;
    }
    const size_t sep = raw.find(";base64,");
    if (sep == std::string::npos || sep + 8 >= raw.size()) {
        err_out = "image data URL must contain a non-empty ';base64,' payload";
        return false;
    }
    data_url_out = std::move(raw);
    return true;
}

// Wrap a validated data URL into a single-message OpenAI chat JSON string so
// kvmem_parse_media_messages() decodes it identically to /v1/chat/completions.
inline std::string kvmem_build_preencode_media_body(const std::string & data_url) {
    nlohmann::json synthetic = {
        {"messages", nlohmann::json::array({
            nlohmann::json{
                {"role", "user"},
                {"content", nlohmann::json::array({
                    nlohmann::json{
                        {"type", "image_url"},
                        {"image_url", nlohmann::json{{"url", data_url}}},
                    },
                })},
            },
        })},
    };
    return synthetic.dump();
}

// Build GET /v1/kv/capabilities JSON for llama-kvmem-server.
inline nlohmann::json kvmem_vision_capabilities_json(bool kv_pin_native,
                                                     bool vision_available,
                                                     int max_context,
                                                     uint64_t kvmem_budget,
                                                     bool kvmem_sparse_paging,
                                                     const std::string & vision_residency,
                                                     size_t vision_cache_bytes) {
    nlohmann::json features = nlohmann::json::array();
    if (kv_pin_native) {
        features.push_back("kv_pin_native");
    }
    if (vision_available) {
        features.push_back("vision_preencode");
    }
    return {
        {"codesign_version", 0},
        {"kv_pin_native", kv_pin_native},
        {"features", std::move(features)},
        {"vision_available", vision_available},
        {"vision_preencode", vision_available},
        {"vision_residency", vision_residency},
        {"vision_cache_bytes", vision_cache_bytes},
        {"max_context", max_context},
        {"kvmem_budget", kvmem_budget},
        {"kvmem_sparse_paging", kvmem_sparse_paging},
    };
}
