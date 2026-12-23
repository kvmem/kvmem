#include "kvmem/adaptive_recall.hpp"
#include "kvmem/graph_recall.hpp"
#include "kvmem/raw_kv_store.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace kvmem {
std::vector<uint32_t> temporal_retention_pages(const int32_t* tokens, uint32_t count,
    uint32_t output_begin, uint32_t page_tokens, uint32_t sink_pages,
    uint32_t recent_pages, uint32_t budget_pages) {
    if (!page_tokens || (!tokens && count) || count > UINT32_MAX - output_begin)
        throw std::invalid_argument("invalid temporal retention span");
    if (budget_pages <= sink_pages || budget_pages - sink_pages <= recent_pages) return {};
    const auto ceil_page = [page_tokens](uint32_t i) { return i / page_tokens + (i % page_tokens != 0); };
    const uint32_t end = output_begin + count;
    // Bound the one-time prefix dictionary to the evaluated context range.
    if (end > 81920) return {};
    const uint32_t pages = ceil_page(end);
    const uint32_t first = std::max(sink_pages, ceil_page(output_begin));
    if (pages <= budget_pages || pages <= recent_pages) return {};
    const uint32_t stop = std::min(pages - recent_pages, end / page_tokens);
    if (stop <= first) return {};
    const uint32_t slots = std::min({64u, (budget_pages - sink_pages - recent_pages) / 3, stop - first});
    if (!slots) return {};

    // Accumulate prefix frequency discounts as the tokens first appeared.
    // Three 19-bit token IDs and a length tag fit in a single 64-bit key.
    std::unordered_map<uint64_t, uint32_t> frequency;
    frequency.reserve(size_t(count) * 3);
    const uint32_t origin = output_begin / page_tokens;
    std::vector<double> gain(pages - origin, 0.);
    for (uint32_t i = 0; i < count; ++i) {
        if (uint32_t(tokens[i]) >= (1u << 19)) return {};
        uint64_t key = 0;
        for (uint32_t j = 0; j < 3 && j <= i; ++j) {
            key = (key << 19) | uint32_t(tokens[i - j]);
            gain[(output_begin + i) / page_tokens - origin] +=
                1. / ++frequency[key | (uint64_t(j + 1) << 57)];
        }
    }
    auto score = [&](uint32_t p) {
        const size_t i = p - origin;
        return 2. * gain[i] + (i ? gain[i - 1] : 0.) + (i + 1 < gain.size() ? gain[i + 1] : 0.);
    };
    std::vector<uint32_t> rank(stop - first);
    std::iota(rank.begin(), rank.end(), first);
    std::sort(rank.begin(), rank.end(), [&](uint32_t x, uint32_t y) {
        const double a = score(x), b = score(y);
        return a != b ? a > b : x < y;
    });

    // With 64 slots, reserve three per interval and allow the other 16
    // to compete across intervals. Unused minima also return to this pool.
    std::array<uint32_t, 16> assigned{};
    std::vector<bool> used(rank.size());
    std::vector<uint32_t> result;
    result.reserve(slots);
    const uint32_t minimum = slots * 3 / 64;
    for (auto p : rank) {
        auto& n = assigned[uint64_t(p - first) * assigned.size() / rank.size()];
        if (n >= minimum) continue;
        ++n;
        used[p - first] = true;
        result.push_back(p);
    }
    for (auto p : rank) {
        if (result.size() == slots) break;
        if (!used[p - first]) result.push_back(p);
    }
    return result;
}

std::vector<uint32_t> adaptive_recall_selection(const RawKvStore& keys, uint32_t end,
    MeanKeyQueryView query, const std::vector<uint32_t>& fixed,
    const std::vector<uint32_t>& retained, uint32_t budget_pages) {
    const auto width = keys.config().block_tokens;
    if (!end || !width) throw std::invalid_argument("empty adaptive recall span");
    const uint32_t pages = 1 + (end - 1) / width;
    std::vector<uint32_t> required = fixed;
    required.insert(required.end(), retained.begin(), retained.end());
    for (auto p : required)
        if (p >= pages) throw std::invalid_argument("adaptive recall page outside prefix");
    for (uint32_t p = 0; p < pages; ++p)
        for (uint32_t l = 0; l < keys.config().n_layer; ++l)
            if (keys.mean_k_tokens(p, l) != std::min(width, end - p * width))
                throw std::logic_error("incomplete adaptive recall index");

    auto scores = mean_key_retrieval_scores(keys, pages, query);
    // pressure_selection consumes nonnegative mass. Shift all cosines equally.
    for (auto& score : scores) score += 2.;
    std::vector<uint32_t> candidates(pages);
    std::iota(candidates.begin(), candidates.end(), 0u);
    return pressure_selection(candidates, scores, required, budget_pages);
}

bool QueryDrift::observe(uint32_t end, uint32_t resident, uint32_t capacity, MeanKeyQueryView q) {
    if (!end || end % stride || end == previous_end_) return false;
    if (!q.sums || !q.token_counts || !q.layers || !q.kv_heads || !q.head_dim ||
        !q.query_heads || q.query_heads % q.kv_heads ||
        uint64_t(q.layers) * q.query_heads > std::numeric_limits<size_t>::max() / q.head_dim)
        throw std::invalid_argument("invalid drift geometry");
    const uint32_t group = q.query_heads / q.kv_heads;
    const size_t heads = size_t(q.layers) * q.kv_heads;
    std::vector<float> current(heads * q.head_dim);
    for (size_t h = 0; h < heads; ++h) {
        if (!q.token_counts[h / q.kv_heads]) { discontinuity(); return false; }
        double norm = 0.;
        for (uint32_t i = 0; i < q.head_dim; ++i) {
            float value = 0;
            for (uint32_t j = 0; j < group; ++j)
                value += q.sums[(h * group + j) * q.head_dim + i];
            current[h * q.head_dim + i] = value;
            norm += double(value) * value;
        }
        if (!(norm > 0.) || !std::isfinite(norm)) { discontinuity(); return false; }
        const double inv = 1. / std::sqrt(norm);
        for (uint32_t i = 0; i < q.head_dim; ++i) {
            auto& item = current[h * q.head_dim + i];
            item = float(item * inv);
        }
    }
    bool fire = false;
    if (previous_end_ && end > previous_end_ && end - previous_end_ == stride &&
        previous_.size() == current.size()) {
        double dot = 0.;
        for (size_t i = 0; i < current.size(); ++i) dot += double(current[i]) * previous_[i];
        const double distance = std::clamp(1. - dot / double(heads), 0., 2.);
        // Compare against the prior rolling 90th percentile. A pressure
        // selection within one stride gets priority over an extra refresh.
        if (samples_ >= 24 && last_selection_ && end > last_selection_ &&
            end - last_selection_ >= 3 * stride && end > resident &&
            capacity > resident && capacity - resident > stride) {
            auto sorted = history_;
            const uint32_t index = (9 * samples_ + 9) / 10 - 1;
            std::nth_element(sorted.begin(), sorted.begin() + index, sorted.begin() + samples_);
            fire = distance > sorted[index] + 1.e-9;
        }
        history_[next_] = distance;
        next_ = (next_ + 1) % uint32_t(history_.size());
        samples_ = std::min(samples_ + 1, uint32_t(history_.size()));
    }
    previous_ = std::move(current);
    previous_end_ = end;
    return fire;
}
} // namespace kvmem
