// Separate translation unit because server-common.h aliases `json = common_json`.
#include "server-common.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

void test_preencode_media_roundtrip(const std::string & synthetic_body) {
    server_chat_params params{};
    params.allow_image = true;
    params.allow_audio = false;
    params.allow_video = false;
    std::vector<raw_buffer> files;
    json body = json::parse(synthetic_body);
    oaicompat_chat_process_media(body, params, files);
    CHECK(files.size() == 1);
    CHECK(files[0].size() > 8);
    CHECK(files[0][0] == 0x89 && files[0][1] == 'P' && files[0][2] == 'N' && files[0][3] == 'G');
}
