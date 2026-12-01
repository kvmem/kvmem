#include "kvmem/token_options.hpp"
#include <iostream>

int main() {
    int failures = 0;
    const auto check = [&](bool ok) { if (!ok) ++failures; };
    for (const uint32_t block : {32u, 64u, 128u}) {
        uint32_t b = 10001, r = 1001, sink = 101, recent = 101;
        kvmem::normalize_memory_tokens(b, r, sink, recent, block, true, false);
        check(b == (block == 32 ? 9984u : block == 64 ? 9984u : 9984u));
        check(r == (block == 32 ? 992u : block == 64 ? 960u : 896u));
        // Positive explicit sink/recent round upward to whole blocks.
        check(sink == (block == 32 ? 128u : block == 64 ? 128u : 128u));
        check(recent == (block == 32 ? 128u : block == 64 ? 128u : 128u));
        const auto old_b = b, old_r = r, old_sink = sink, old_recent = recent;
        kvmem::normalize_memory_tokens(b, r, sink, recent, block, true, false);
        check(b == old_b && r == old_r && sink == old_sink && recent == old_recent);
    }
    // Zero means unified symmetric auto across all backends (llama, ninfer, polystrata).
    for (const bool llama : {false, true}) {
        for (const bool poly : {false, true}) {
            if (llama && poly) continue;
            uint32_t b = 32768, r = 1024, sink = 0, recent = 0;
            kvmem::normalize_memory_tokens(b, r, sink, recent, 64, llama, poly);
            check(b == 32768 && r == 1024 && sink == 1024 && recent == 1024);
            b = 131072; r = 1024; sink = 0; recent = 0;
            kvmem::normalize_memory_tokens(b, r, sink, recent, 64, llama, poly);
            check(sink == 1344 && recent == 1344);
            b = 262144; r = 1024; sink = 0; recent = 0;
            kvmem::normalize_memory_tokens(b, r, sink, recent, 64, llama, poly);
            check(sink == 2048 && recent == 2048);
        }
    }
    // Tiny budgets scale auto cleanly without exceeding budget (minimum one block per band).
    uint32_t b = 129, r = 129, sink = 0, recent = 0;
    kvmem::normalize_memory_tokens(b, r, sink, recent, 64, false, false);
    check(b == 128 && r == 128 && sink == 64 && recent == 64);

    b = 160; r = 33; sink = 0; recent = 33;
    kvmem::normalize_memory_tokens(b, r, sink, recent, 32, false, true);
    check(b == 160 && r == 32 && sink == 32 && recent == 64);
    check(kvmem::normalize_prefill(999, r, 1) == 32);

    b = 10001; r = 1001; sink = 101; recent = 101;
    kvmem::normalize_memory_tokens(b, r, sink, recent, 64, false, false);
    check(b == 9984 && r == 960 && sink == 128 && recent == 128);
    check(kvmem::normalize_prefill(999, r, 128) == 896);

    for (int invalid = 0; invalid < 3; ++invalid) {
        b = 128; r = 128; sink = 64; recent = 64;
        if (invalid == 0) b = 127;
        if (invalid == 1) r = 63;
        if (invalid == 2) sink = 128; // 128 + 64 > 128
        bool rejected = false;
        try { kvmem::normalize_memory_tokens(b, r, sink, recent, 64, false, false); }
        catch (const std::invalid_argument &) { rejected = true; }
        check(rejected);
    }
    bool rejected = false;
    try { kvmem::normalize_prefill(1000, 64, 128); }
    catch (const std::invalid_argument &) { rejected = true; }
    check(rejected);
    check(kvmem::align_token_option("Budget", 2147483647, 64, 128) == 2147483584);
    std::cout << "token_options_test failures=" << failures << '\n';
    return failures ? 1 : 0;
}
