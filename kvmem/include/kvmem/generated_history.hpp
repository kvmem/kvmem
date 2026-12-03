#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kvmem {

// Length-delimited field encoding so arbitrary bytes or separators cannot
// create a second interpretation of a structured transcript or media key.
inline void append_history_field(std::string & out, std::string_view value) {
    out += std::to_string(value.size());
    out += '#';
    out.append(value.data(), value.size());
}

// Header-only FIPS 180-4 SHA-256 for deterministic cross-backend media
// fingerprints without external crypto library dependencies.
inline std::string sha256_hex(const void * data, size_t size) {
    static constexpr uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto rotr = [](uint32_t x, unsigned n) noexcept -> uint32_t { return (x >> n) | (x << (32u - n)); };
    auto compress = [&](const uint8_t block[64]) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };
    const auto * bytes = static_cast<const uint8_t *>(data);
    size_t offset = 0;
    while (size - offset >= 64) {
        compress(bytes + offset);
        offset += 64;
    }
    uint8_t tail[128] = {};
    const size_t rem = size - offset;
    if (rem > 0) std::memcpy(tail, bytes + offset, rem);
    tail[rem] = 0x80u;
    const size_t pad_blocks = (rem + 1 + 8 > 64) ? 2 : 1;
    const uint64_t bit_len = uint64_t(size) * 8u;
    for (int i = 0; i < 8; ++i) {
        tail[pad_blocks * 64 - 1 - i] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xffu);
    }
    compress(tail);
    if (pad_blocks == 2) compress(tail + 64);
    static constexpr char hex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            out[i * 8 + j] = hex[(h[i] >> ((7 - j) * 4)) & 0xfu];
        }
    }
    return out;
}

inline std::string media_fingerprint(std::string_view modality, const void * data, size_t size,
                                     std::string_view options = {}) {
    std::string out;
    out.reserve(modality.size() + options.size() + 96);
    append_history_field(out, modality);
    append_history_field(out, std::to_string(size));
    append_history_field(out, sha256_hex(data, size));
    append_history_field(out, options);
    return out;
}

// One directory per model/tokenizer instance. The adapter supplies a structured
// transcript key and validates the rendering seam. This holds no native KV.
class GeneratedHistory {
public:
    struct MediaSpan {
        size_t byte_begin = 0;
        size_t byte_end = 0;
        size_t token_begin = 0;
        size_t token_end = 0;
        std::string identity;

        bool operator==(const MediaSpan & other) const noexcept {
            return byte_begin == other.byte_begin && byte_end == other.byte_end &&
                   token_begin == other.token_begin && token_end == other.token_end &&
                   identity == other.identity;
        }
        bool operator!=(const MediaSpan & other) const noexcept { return !(*this == other); }
    };

    struct Prefix {
        std::string text;
        std::vector<int32_t> ids;
        std::vector<MediaSpan> media;
    };

    struct MediaMatch {
        bool ok = false;
        size_t prefix_media_count = 0;
    };

    explicit GeneratedHistory(size_t max_entries = 32, size_t max_bytes = 32u << 20)
        : max_entries_(max_entries), max_bytes_(max_bytes) {}

    static bool valid_prefix_media(const Prefix & prefix) noexcept {
        size_t prev_byte = 0;
        size_t prev_tok = 0;
        for (const auto & span : prefix.media) {
            if (span.identity.empty()) return false;
            if (span.byte_begin < prev_byte || span.byte_begin >= span.byte_end ||
                span.byte_end > prefix.text.size()) return false;
            if (span.token_begin < prev_tok || span.token_begin >= span.token_end ||
                span.token_end > prefix.ids.size()) return false;
            prev_byte = span.byte_end;
            prev_tok = span.token_end;
        }
        return true;
    }

    // Verify that `seam` never divides an incoming media span and that every
    // media span before `seam` matches the saved prefix in order, byte bounds
    // and content/options identity.
    static MediaMatch match_prefix_media(size_t seam, const std::vector<MediaSpan> & saved,
                                         const std::vector<MediaSpan> & incoming) noexcept {
        size_t prev_byte = 0;
        size_t prefix_count = 0;
        for (const auto & span : incoming) {
            if (span.identity.empty() || span.byte_begin < prev_byte || span.byte_begin >= span.byte_end) {
                return {false, 0};
            }
            prev_byte = span.byte_end;
            if (span.byte_begin < seam && seam < span.byte_end) return {false, 0};
            if (span.byte_end <= seam) ++prefix_count;
        }
        if (prefix_count != saved.size()) return {false, 0};
        for (size_t i = 0; i < prefix_count; ++i) {
            const auto & a = saved[i];
            const auto & b = incoming[i];
            if (a.byte_begin != b.byte_begin || a.byte_end != b.byte_end || a.identity != b.identity) {
                return {false, 0};
            }
            if (b.token_end > 0 && (a.token_begin != b.token_begin || a.token_end != b.token_end)) {
                return {false, 0};
            }
        }
        return {true, prefix_count};
    }

    static bool verify_prefix_bytes(const Prefix & prefix, const std::string & rendered,
                                    size_t max_tokens) noexcept {
        return !prefix.ids.empty() && prefix.ids.size() < max_tokens &&
               prefix.text.size() < rendered.size() &&
               rendered.compare(0, prefix.text.size(), prefix.text) == 0 &&
               valid_prefix_media(prefix);
    }

    // Scan `text` for ordered marker occurrences and pair each with its media
    // identity. Returns false when marker count differs from `identities`.
    static bool find_marker_media(const std::string & text, std::string_view marker,
                                  const std::vector<std::string> & identities,
                                  std::vector<MediaSpan> & out) {
        out.clear();
        if (identities.empty()) return marker.empty() || text.find(marker) == std::string::npos;
        if (marker.empty()) return false;
        out.reserve(identities.size());
        size_t pos = 0;
        for (const auto & identity : identities) {
            if (identity.empty()) { out.clear(); return false; }
            const size_t at = text.find(marker, pos);
            if (at == std::string::npos) { out.clear(); return false; }
            out.push_back(MediaSpan{at, at + marker.size(), 0, 0, identity});
            pos = at + marker.size();
        }
        if (text.find(marker, pos) != std::string::npos) { out.clear(); return false; }
        return true;
    }

    // Build byte end offsets per token index (`ends.size() == prefix.ids.size() + 1`,
    // with `ends[0] == 0` and `ends[i + 1]` the byte end after token `i`).
    // When `media_tokens_spell_text` is true (e.g. expanded placeholder tokens),
    // media tokens are checked byte-for-byte against `prefix.text`. When false
    // (e.g. single marker replaced by N media tokens), media spans advance
    // atomically from `byte_begin` to `byte_end` at `token_end`.
    template <typename DecodeBytes>
    static bool map_prefix_token_ends(const Prefix & prefix, DecodeBytes && decode_bytes,
                                      std::vector<size_t> & ends, bool media_tokens_spell_text,
                                      bool allow_implicit_leading_bos = false,
                                      int32_t bos_token = -1) {
        ends.clear();
        if (!valid_prefix_media(prefix)) return false;
        ends.reserve(prefix.ids.size() + 1);
        ends.push_back(0);
        size_t offset = 0;
        size_t media_index = 0;
        for (size_t i = 0; i < prefix.ids.size(); ++i) {
            if (media_index < prefix.media.size() && i == prefix.media[media_index].token_begin) {
                const auto & span = prefix.media[media_index];
                if (offset != span.byte_begin) { ends.clear(); return false; }
                if (media_tokens_spell_text) {
                    for (size_t j = span.token_begin; j < span.token_end; ++j) {
                        const auto piece = decode_bytes(prefix.ids[j]);
                        if (piece.empty() || prefix.text.compare(offset, piece.size(), piece) != 0) {
                            ends.clear(); return false;
                        }
                        offset += piece.size();
                        ends.push_back(offset);
                    }
                    if (offset != span.byte_end) { ends.clear(); return false; }
                } else {
                    for (size_t j = span.token_begin; j + 1 < span.token_end; ++j) {
                        ends.push_back(span.byte_begin);
                    }
                    offset = span.byte_end;
                    ends.push_back(offset);
                }
                i = span.token_end - 1;
                ++media_index;
                continue;
            }
            const auto piece = decode_bytes(prefix.ids[i]);
            if (i == 0 && allow_implicit_leading_bos && bos_token >= 0 && prefix.ids[i] == bos_token &&
                (piece.empty() || prefix.text.compare(0, piece.size(), piece) != 0)) {
                ends.push_back(0);
                continue;
            }
            if (piece.empty() || prefix.text.compare(offset, piece.size(), piece) != 0) {
                ends.clear(); return false;
            }
            offset += piece.size();
            ends.push_back(offset);
        }
        if (offset != prefix.text.size() || media_index != prefix.media.size()) {
            ends.clear(); return false;
        }
        return true;
    }

    std::vector<std::shared_ptr<const Prefix>> candidates(const std::string & transcript,
            const std::vector<size_t> & assistant_ends) {
        std::vector<std::shared_ptr<const Prefix>> matches;
        if (assistant_ends.empty()) return matches;
        std::lock_guard<std::mutex> guard(mutex_);
        // A bounded directory scan avoids constructing one copy of the entire
        // transcript per historical assistant message. Ends refer to complete
        // serialized messages; text inside a message cannot introduce an end.
        for (const auto & entry : entries_) {
            if (entry.prefix && std::binary_search(assistant_ends.begin(), assistant_ends.end(), entry.key.size()) &&
                    transcript.compare(0, entry.key.size(), entry.key) == 0)
                matches.push_back(entry.prefix);
        }
        std::sort(matches.begin(), matches.end(), [](const auto & a, const auto & b) {
            return a->text.size() > b->text.size();
        });
        return matches;
    }

    void publish(std::string key, Prefix prefix) {
        if (prefix.text.empty() || prefix.ids.empty() || !valid_prefix_media(prefix)) return;
        record(std::move(key), &prefix);
    }

    // The output parser discarded bytes (e.g. a stop inside a token). A
    // future echo cannot distinguish this turn from a clean, identical reply.
    void mark_ambiguous(std::string key) { record(std::move(key), nullptr); }

private:
    static size_t media_charge(const std::vector<MediaSpan> & media) noexcept {
        size_t bytes = media.capacity() * sizeof(MediaSpan);
        for (const auto & span : media) bytes += span.identity.capacity();
        return bytes;
    }

    void record(std::string key, Prefix * prefix) {
        if (key.empty() || !max_entries_) return;
        std::lock_guard<std::mutex> guard(mutex_);
        auto it = locate(key);
        if (it != entries_.end()) {
            entries_.splice(entries_.begin(), entries_, it);
            // A retained tombstone prevents a second lookup from picking one
            // of two indistinguishable branches by recency.
            if (it->prefix && (!prefix || it->prefix->text != prefix->text ||
                               it->prefix->ids != prefix->ids || it->prefix->media != prefix->media)) {
                bytes_ -= it->charge - it->key.capacity();
                it->charge = it->key.capacity();
                it->prefix.reset();
            }
            return;
        }
        const size_t charge = key.capacity() +
            (prefix ? prefix->text.capacity() + prefix->ids.capacity() * sizeof(int32_t) + media_charge(prefix->media) : 0);
        if (charge > max_bytes_) return;
        auto immutable = prefix ? std::make_shared<const Prefix>(std::move(*prefix)) : nullptr;
        entries_.push_front({std::move(key), std::move(immutable), charge});
        bytes_ += charge;
        while (entries_.size() > max_entries_ || bytes_ > max_bytes_) {
            bytes_ -= entries_.back().charge;
            entries_.pop_back();
        }
    }

    struct Entry {
        std::string key;
        std::shared_ptr<const Prefix> prefix;
        size_t charge;
    };
    std::list<Entry>::iterator locate(const std::string & key) {
        return std::find_if(entries_.begin(), entries_.end(), [&](const Entry & e) { return e.key == key; });
    }
    const size_t max_entries_, max_bytes_;
    size_t bytes_ = 0;
    std::list<Entry> entries_;
    std::mutex mutex_;
};
} // namespace kvmem
