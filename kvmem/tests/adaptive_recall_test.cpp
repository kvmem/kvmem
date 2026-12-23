#include "kvmem/adaptive_recall.hpp"
#include "kvmem/raw_kv_store.hpp"
#include <algorithm>
#include <array>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main() {
    try {
        // 16 intervals of 16 pages, bounded by one sink and one tail page.
        std::vector<int32_t> tokens(258 * 64);
        std::iota(tokens.begin(), tokens.end(), 0);
        auto choose = [&] {
            return kvmem::temporal_retention_pages(tokens.data(), uint32_t(tokens.size()), 0, 64, 1, 1, 194);
        };
        const auto pages = choose();
        std::set<uint32_t> retained(pages.begin(), pages.end());
        require(pages.size() == 64 && retained.size() == 64, "duplicate or undersized protection");
        require(pages == choose(), "unstable tie break");
        std::array<int, 16> counts{};
        for (auto p : pages) {
            require(p >= 1 && p < 257, "fixed page selected");
            ++counts[(p - 1) / 16];
        }
        require(*std::min_element(counts.begin(), counts.end()) >= 3, "lost temporal minimum");
        require(*std::max_element(counts.begin(), counts.end()) > 4, "forced uniform quotas");
        require(kvmem::temporal_retention_pages(tokens.data(), 64, 0, 64, 1, 1, 194).empty(),
                "protected fully resident prefix");
        require(kvmem::temporal_retention_pages(tokens.data(), 640, 0, 64, 1, 1, 2).empty(),
                "protected outside the available budget");
        auto small = kvmem::temporal_retention_pages(tokens.data(), 640, 1, 64, 0, 1, 7);
        require(small.size() == 2 && *std::min_element(small.begin(), small.end()) >= 1 &&
                *std::max_element(small.begin(), small.end()) < 10, "partial input/output page");
        // All four history pages compete for two flexible slots. Page 1 has
        // the worst cosine but is retained. The last page is only partially full.
        kvmem::RawKvStore keys({1, 2, 0, 64});
        for (uint32_t p = 0; p < 6; ++p) {
            const float key[]{p == 1 ? -64.f : p == 2 ? 64.f : 0.f, p == 3 ? 64.f : -64.f};
            keys.write_layer_mean_sum(p * 64, p == 5 ? 9 : 64, 0, key);
        }
        std::array<float, 4> q{1, 0, 1, 0};
        uint32_t n = 32;
        kvmem::MeanKeyQueryView view{q.data(), &n, 1, 2, 2, 1};
        auto select = [&](uint32_t end) {
            return kvmem::adaptive_recall_selection(keys, end, view, {0, 5}, {0, 1}, 4);
        };
        require(select(329) == std::vector<uint32_t>({0, 1, 2, 5}), "lost retained or best semantic match");
        q = {0, 1, 0, 1};
        require(select(329) == std::vector<uint32_t>({0, 1, 3, 5}), "retention froze dynamic slots");
        bool refused = false;
        try { (void)select(330); } catch (const std::logic_error&) { refused = true; }
        require(refused, "ranked an incomplete Mean-K page");
        q = {1, 0, 1, 0};
        kvmem::QueryDrift drift;
        drift.published(128);
        for (uint32_t i = 1; i <= 25; ++i)
            require(!drift.observe(i * 128, 100, 4096, view), "warm-up fired");
        q = {0, 1, 0, 1};
        require(drift.observe(26 * 128, 100, 4096, view), "drift missed");
        require(!drift.observe(26 * 128, 100, 4096, view), "duplicate probe");
        drift.published(26 * 128);
        q = {1, 0, 1, 0};
        require(!drift.observe(27 * 128, 100, 4096, view), "cooldown missed");
        require(!drift.observe(28 * 128, 100, 4096, view), "constant Q fired");
        q = {-1, 0, -1, 0};
        require(!drift.observe(29 * 128, 3072, 3200, view), "duplicated imminent pressure");
        drift.discontinuity();
        q = {1, 0, 1, 0};
        require(!drift.observe(30 * 128, 100, 4096, view), "cross-boundary Q comparison");
        std::cout << "adaptive recall tests passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
