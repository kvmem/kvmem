#include "kvmem-vision-preencode.h"

#include <cstdio>
#include <cstdlib>
#include <string>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

void test_preencode_media_roundtrip(const std::string & synthetic_body);

int main() {
    using json = nlohmann::json;
    const std::string kPngBase64 =
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    const std::string kPngDataUrl = "data:image/png;base64," + kPngBase64;

    // 1. Accepted payload variants.
    std::string url, err;
    CHECK(kvmem_parse_preencode_request(json{{"image_url", kPngDataUrl}}, url, err));
    CHECK(url == kPngDataUrl && err.empty());

    CHECK(kvmem_parse_preencode_request(json{{"image_url", {{"url", kPngDataUrl}}}}, url, err));
    CHECK(url == kPngDataUrl);

    CHECK(kvmem_parse_preencode_request(json{{"data_url", kPngDataUrl}}, url, err));
    CHECK(url == kPngDataUrl);

    CHECK(kvmem_parse_preencode_request(json{{"image_base64", kPngBase64}}, url, err));
    CHECK(url == kPngDataUrl);

    CHECK(kvmem_parse_preencode_request(json{{"image_base64", kPngDataUrl}}, url, err));
    CHECK(url == kPngDataUrl);

    // 2. Rejected malformed / SSRF payloads.
    CHECK(!kvmem_parse_preencode_request(json::array(), url, err));
    CHECK(!kvmem_parse_preencode_request(json::object(), url, err));
    CHECK(!kvmem_parse_preencode_request(json{{"image_url", ""}}, url, err));
    CHECK(!kvmem_parse_preencode_request(json{{"image_url", 123}}, url, err));
    CHECK(!kvmem_parse_preencode_request(json{{"image_url", "https://example.com/a.png"}}, url, err));
    CHECK(!kvmem_parse_preencode_request(json{{"image_url", "http://127.0.0.1/secret"}}, url, err));
    CHECK(!kvmem_parse_preencode_request(json{{"image_url", "file:///etc/passwd"}}, url, err));
    CHECK(!kvmem_parse_preencode_request(json{{"image_url", "data:text/plain;base64,SGVsbG8="}}, url, err));
    CHECK(!kvmem_parse_preencode_request(json{{"image_url", "data:image/png;base64,"}}, url, err));
    CHECK(!kvmem_parse_preencode_request(json{{"image_base64", "https://example.com/a.png"}}, url, err));

    // 3. Synthetic OAI body decodes cleanly through llama.cpp's oaicompat_chat_process_media.
    const std::string synthetic = kvmem_build_preencode_media_body(kPngDataUrl);
    test_preencode_media_roundtrip(synthetic);

    // 4. Capability advertisement contract.
    const json cap_on = kvmem_vision_capabilities_json(true, true, 32768, 16384, true, "gpu", 4096);
    CHECK(cap_on["kv_pin_native"] == true);
    CHECK(cap_on["vision_available"] == true);
    CHECK(cap_on["vision_preencode"] == true);
    CHECK(cap_on["vision_residency"] == "gpu");
    CHECK(cap_on["vision_cache_bytes"] == 4096);
    CHECK(cap_on["max_context"] == 32768);
    CHECK(cap_on["kvmem_budget"] == 16384);
    CHECK(cap_on["kvmem_sparse_paging"] == true);
    CHECK(cap_on["features"].is_array() && cap_on["features"].size() == 2 &&
          cap_on["features"][0] == "kv_pin_native" &&
          cap_on["features"][1] == "vision_preencode");

    const json cap_pin_only = kvmem_vision_capabilities_json(true, false, 8192, 0, false, "cpu", 0);
    CHECK(cap_pin_only["kv_pin_native"] == true);
    CHECK(cap_pin_only["vision_preencode"] == false);
    CHECK(cap_pin_only["features"].is_array() && cap_pin_only["features"].size() == 1 &&
          cap_pin_only["features"][0] == "kv_pin_native");

    const json cap_off = kvmem_vision_capabilities_json(false, false, 8192, 0, false, "cpu", 0);
    CHECK(cap_off["kv_pin_native"] == false);
    CHECK(cap_off["vision_available"] == false);
    CHECK(cap_off["vision_preencode"] == false);
    CHECK(cap_off["features"].is_array() && cap_off["features"].empty());

    std::puts("vision preencode: request parsing, SSRF guard, media decode and capabilities passed");
    return 0;
}
