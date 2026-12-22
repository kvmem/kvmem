#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace kvmem {

// Only free pages compete. The native picker still owns the fixed bands,
// mandatory pages, whole media groups and final chronological ordering.
// Inputs are post-graph masses (Legacy) or unique QSA ordinals (Layerwise).
inline std::vector<double> query_page_quota(
        const std::vector<double>& native, const std::vector<double>& peak,
        const std::vector<uint32_t>& fixed, uint32_t budget, unsigned peak_percent) {
    const size_t n = native.size();
    if (peak.size() != n || n > UINT32_MAX || peak_percent > 100)
        throw std::invalid_argument("invalid Query quota geometry");
    std::vector<uint8_t> taken(n);
    size_t locked = 0;
    for (const auto id : fixed) {
        if (id >= n) throw std::invalid_argument("invalid fixed Query page");
        if (!taken[id]) { taken[id] = 1; ++locked; }
    }
    if (locked > budget) throw std::invalid_argument("fixed Query pages exceed budget");
    std::vector<uint32_t> a;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(native[i]) || !std::isfinite(peak[i]) || native[i] < 0 || peak[i] < 0)
            throw std::invalid_argument("invalid Query channel score");
        if (!taken[i]) a.push_back(uint32_t(i));
    }
    size_t left = std::min(a.size(), budget - locked);
    std::vector<double> selected(n);
    if (!left) return selected;
    auto b = a;
    const auto rank = [left](auto& ids, const auto& scores) {
        std::partial_sort(ids.begin(), ids.begin() + left, ids.end(), [&](uint32_t x, uint32_t y) {
            return scores[x] != scores[y] ? scores[x] > scores[y] : x > y;
        });
        ids.resize(left);
    };
    rank(a, native);
    rank(b, peak);
    // Allocate both prefixes before marking any page. A duplicate spends one
    // slot. At an exact half, the smaller marginal ID breaks channel symmetry.
    while (left) {
        const uint64_t units = uint64_t(left) * peak_percent;
        size_t nb = size_t(units / 100);
        if (units % 100 > 50 || (units % 100 == 50 && b[nb] < a[left - nb - 1])) ++nb;
        const size_t na = left - nb;
        const auto take = [&](const auto& ids, size_t count) {
            for (size_t i = 0; i < count; ++i) {
                const auto id = ids[i];
                if (!taken[id]) { taken[id] = 1; selected[id] = 1; --left; }
            }
        };
        take(a, na);
        take(b, nb);
        if (!left) break;
        // Each channel has at least 'left' free candidates even after dedup.
        // The remaining budget at least halves each round.
        for (auto* ids : {&a, &b}) {
            ids->erase(std::remove_if(ids->begin(), ids->end(),
                [&](uint32_t id) { return taken[id] != 0; }), ids->end());
            ids->resize(left);
        }
    }
    return selected;
}

} // namespace kvmem
