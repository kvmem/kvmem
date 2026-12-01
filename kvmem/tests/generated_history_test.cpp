#include "kvmem/generated_history.hpp"
#include <stdexcept>
#include <thread>

using Directory = kvmem::GeneratedHistory;
using MediaSpan = kvmem::GeneratedHistory::MediaSpan;

static void check(bool value) {
    if (!value) throw std::runtime_error("generated history invariant failed");
}

static void test_sha256_and_fingerprint() {
    check(kvmem::sha256_hex("", 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    check(kvmem::sha256_hex("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const std::string multi = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    check(kvmem::sha256_hex(multi.data(), multi.size()) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    const auto f1 = kvmem::media_fingerprint("image", "PNG1", 4, "auto");
    const auto f2 = kvmem::media_fingerprint("image", "PNG2", 4, "auto");
    const auto f3 = kvmem::media_fingerprint("image", "PNG1", 4, "high");
    const auto f4 = kvmem::media_fingerprint("video", "PNG1", 4, "auto");
    check(f1 != f2 && f1 != f3 && f1 != f4);
    check(f1 == kvmem::media_fingerprint("image", "PNG1", 4, "auto"));
}

static void test_multimodal_media_matching() {
    const auto img1 = kvmem::media_fingerprint("image", "img-one", 7, "detail=auto");
    const auto img2 = kvmem::media_fingerprint("image", "img-two", 7, "detail=auto");

    // 1) Pure text prefix followed by a new media item after seam (req#92 -> req#93 case).
    Directory::Prefix text_only{"hello<|im_end|>", {1, 2}};
    const std::string rendered_with_new_media = "hello<|im_end|>\n<|image|>\n";
    check(Directory::verify_prefix_bytes(text_only, rendered_with_new_media, 10));
    std::vector<MediaSpan> incoming_after_seam;
    check(Directory::find_marker_media(rendered_with_new_media, "<|image|>", {img1}, incoming_after_seam));
    check(incoming_after_seam.size() == 1 && incoming_after_seam[0].byte_begin == 16 && incoming_after_seam[0].byte_end == 25);
    auto m = Directory::match_prefix_media(text_only.text.size(), text_only.media, incoming_after_seam);
    check(m.ok && m.prefix_media_count == 0);

    // 2) Seam dividing an incoming media span must be rejected.
    m = Directory::match_prefix_media(20, text_only.media, incoming_after_seam);
    check(!m.ok);

    // 3) History already containing media followed by another turn with same prefix media + new suffix media.
    Directory::Prefix with_media{
        "A<|image|>B<|im_end|>",
        {10, 99, 99, 99, 11, 12},
        {MediaSpan{1, 10, 1, 4, img1}}
    };
    check(Directory::valid_prefix_media(with_media));
    const std::string next_rendered = "A<|image|>B<|im_end|>C<|image|>D";
    std::vector<MediaSpan> incoming_two;
    check(Directory::find_marker_media(next_rendered, "<|image|>", {img1, img2}, incoming_two));
    m = Directory::match_prefix_media(with_media.text.size(), with_media.media, incoming_two);
    check(m.ok && m.prefix_media_count == 1);

    // 4) Changed image identity in prefix must fail matching.
    std::vector<MediaSpan> swapped;
    check(Directory::find_marker_media(next_rendered, "<|image|>", {img2, img2}, swapped));
    m = Directory::match_prefix_media(with_media.text.size(), with_media.media, swapped);
    check(!m.ok);

    // 5) Missing or extra marker count must fail find_marker_media.
    std::vector<MediaSpan> bad_markers;
    check(!Directory::find_marker_media(next_rendered, "<|image|>", {img1}, bad_markers));
    check(!Directory::find_marker_media("no markers", "<|image|>", {img1}, bad_markers));
    check(Directory::find_marker_media("no markers", "<|image|>", {}, bad_markers) && bad_markers.empty());
    check(!Directory::find_marker_media("stray <|image|>", "<|image|>", {}, bad_markers));

    // 6) Token-end projection: single-marker mode (Radiance / llama.cpp style).
    auto decode_marker_mode = [](int32_t id) -> std::string_view {
        switch (id) {
        case 10: return "A";
        case 11: return "B";
        case 12: return "<|im_end|>";
        case 1: return "<bos>";
        default: return "";
        }
    };
    std::vector<size_t> ends;
    check(Directory::map_prefix_token_ends(with_media, decode_marker_mode, ends, false));
    check(ends.size() == with_media.ids.size() + 1);
    check(ends[0] == 0 && ends[1] == 1 && ends[2] == 1 && ends[3] == 1 && ends[4] == 10 && ends[5] == 11 && ends[6] == 21);

    // Implicit BOS before text (Radiance add_bos).
    Directory::Prefix with_bos{
        "A<|image|>B",
        {1, 10, 99, 99, 11},
        {MediaSpan{1, 10, 2, 4, img1}}
    };
    check(Directory::map_prefix_token_ends(with_bos, decode_marker_mode, ends, false, true, 1));
    check(ends == std::vector<size_t>({0, 0, 1, 1, 10, 11}));

    // 7) Token-end projection: expanded-placeholder mode (NInfer style).
    Directory::Prefix expanded{
        "A<|p|><|p|>B",
        {10, 50, 50, 11},
        {MediaSpan{1, 11, 1, 3, img1}}
    };
    auto decode_expanded = [](int32_t id) -> std::string_view {
        switch (id) {
        case 10: return "A";
        case 50: return "<|p|>";
        case 11: return "B";
        default: return "";
        }
    };
    check(Directory::map_prefix_token_ends(expanded, decode_expanded, ends, true));
    check(ends == std::vector<size_t>({0, 1, 6, 11, 12}));

    // 8) Directory conflict / ambiguity on differing media spans for identical key, plus malformed media rejection.
    Directory dir(4, 1u << 20);
    dir.publish("M", with_media);
    auto found = dir.candidates("Mnext", {1});
    check(found.size() == 1 && found[0]->media.size() == 1 && found[0]->media[0].identity == img1);
    // Publishing a conflicting media identity under the same key marks it ambiguous.
    Directory::Prefix conflicting_media = with_media;
    conflicting_media.media[0].identity = img2;
    dir.publish("M", conflicting_media);
    check(dir.candidates("Mnext", {1}).empty());

    // Malformed media span (out-of-bounds or overlapping) is ignored on publish.
    Directory::Prefix malformed = with_media;
    malformed.media[0].token_end = 99;
    dir.publish("BAD", malformed);
    check(dir.candidates("BADnext", {3}).empty());

    // Memory budget accounts for media span identity strings.
    Directory small(4, 128);
    Directory::Prefix big_media = with_media;
    big_media.media[0].identity = std::string(200, 'z');
    small.publish("BIG", big_media);
    check(small.candidates("BIGnext", {3}).empty());
}

int main() {
    Directory cache(2);
    cache.publish("A", {"ab", {1, 2}});
    cache.publish("ABC", {"abcd", {1, 2, 3}});
    auto matches = cache.candidates("ABCuser", {1, 3});
    check(matches.size() == 2 && matches[0]->ids.size() == 3 && matches[1]->ids.size() == 2);
    check(cache.candidates("ABCuser", {2}).empty());
    check(cache.candidates("XBCuser", {1, 3}).empty());
    cache.publish("ABC", {"abcd", {9}});
    check(cache.candidates("ABCuser", {1, 3}).size() == 1);
    cache.publish("ABC", {"abcd", {9}});
    check(cache.candidates("ABCuser", {3}).empty());
    cache.publish("X", {"ab", {9}});
    check(cache.candidates("A", {1}).empty());
    check(matches[1]->ids == std::vector<int32_t>({1, 2})); // immutable reader survives eviction
    cache.mark_ambiguous("X");
    check(cache.candidates("X", {1}).empty());
    cache.mark_ambiguous("Y");
    cache.publish("Y", {"ok", {5}});
    check(cache.candidates("Y", {1}).empty());
    Directory tiny(2, 16);
    tiny.publish("x", {std::string(17, 'a'), {1}});
    check(tiny.candidates("x", {1}).empty());
    Directory raced;
    auto write = [&](int id) {
        for (int i = 0; i < 100; ++i) {
            raced.publish("branch", {"x", {id}});
            raced.candidates("branch", {6});
        }
    };
    std::thread one(write, 1), two(write, 2);
    one.join();
    two.join();
    check(raced.candidates("branch", {6}).empty());
    test_sha256_and_fingerprint();
    test_multimodal_media_matching();
}
