#include "kvmem/qsa_indexer.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace kvmem {
// Port of kvmem-vllm f6ea96b1, serving/qsa_indexer_scoring.py
// (_rank_rows, _score_layer) and qsa_indexer_window.py (ordinal_scores).
IndexerScoring::IndexerScoring(IndexerConfig c, uint64_t history, uint64_t first) : config_(c) {
    if (!c.group_tokens || !c.group_budget || !c.page_tokens || c.page_tokens % c.group_tokens ||
        !history || history > UINT32_MAX || first > UINT32_MAX)
        throw std::invalid_argument("invalid QSA indexer geometry");
    scores_.history = history;
    scores_.first = first;
    const auto pages = 1 + (history - 1) / c.page_tokens;
    scores_.primary.resize(pages);
    scores_.secondary.resize(pages);
}

void IndexerScoring::append(uint64_t first, uint32_t rows, uint32_t groups, const float* logits) {
    const auto& c = config_;
    if (!rows || first != scores_.first + scores_.rows || first + rows > UINT32_MAX ||
        (groups && !logits) || groups < (first + rows) / c.group_tokens)
        throw std::invalid_argument("incomplete or non-contiguous QSA rows");
    const size_t pages = scores_.primary.size();
    std::vector<uint32_t> ids(groups);
    std::vector<double> soft(pages), votes(pages);
    const auto credit = [&](uint64_t start) {
        return double(std::min<uint64_t>(c.group_tokens, scores_.history - start)) / c.group_tokens;
    };
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t visible = uint32_t((first + row + 1) / c.group_tokens);
        if (!visible) continue;
        const float* values = logits + size_t(row) * groups;
        std::fill(soft.begin(), soft.end(), 0.);
        std::fill(votes.begin(), votes.end(), 0.);
        double total = 0;
        for (uint32_t i = 0; i < visible; ++i) {
            ids[i] = i;
            const double x = values[i];
            if (!std::isfinite(x) || x < 0) throw std::invalid_argument("invalid visible QSA logit");
            if (!c.secondary) continue;
            total += x;
            const uint64_t start = uint64_t(i) * c.group_tokens;
            if (start < scores_.history) soft[start / c.page_tokens] += x * credit(start);
        }
        const uint32_t count = std::min(visible, c.group_budget);
        const auto better = [&](uint32_t a, uint32_t b) {
            return values[a] == values[b] ? a < b : values[a] > values[b];
        };
        if (count < visible)
            std::nth_element(ids.begin(), ids.begin() + count, ids.begin() + visible, better);
        std::sort(ids.begin(), ids.begin() + count, better);
        double sum = 0;
        for (uint32_t j = 0; j < count; ++j) sum += values[ids[j]];
        for (uint32_t j = 0; j < count; ++j) {
            const auto i = ids[j];
            const uint64_t start = uint64_t(i) * c.group_tokens;
            if (start >= scores_.history) continue;
            const double weight = c.vote == IndexerVote::Raw ? values[i] :
                (c.vote == IndexerVote::Mass && sum > 0 ? values[i] / sum : 1. / count);
            const double vote = weight * credit(start);
            auto& page = votes[start / c.page_tokens];
            page = c.peak ? std::max(page, vote) : page + vote;
        }
        for (size_t p = 0; p < pages; ++p) {
            scores_.primary[p] += votes[p];
            scores_.secondary[p] += soft[p] / std::max(total, 1e-30);
        }
    }
    scores_.rows += rows;
}

std::vector<double> IndexerScores::ordinals() const {
    if (!rows || primary.empty() || primary.size() != secondary.size())
        throw std::invalid_argument("incomplete QSA scores");
    std::vector<size_t> order(primary.size());
    std::iota(order.begin(), order.end(), 0);
    for (auto i : order) if (!std::isfinite(primary[i]) || !std::isfinite(secondary[i]) ||
                              primary[i] < 0 || secondary[i] < 0)
        throw std::invalid_argument("invalid QSA votes");
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (primary[a] != primary[b]) return primary[a] > primary[b];
        return secondary[a] != secondary[b] ? secondary[a] > secondary[b] : a < b;
    });
    std::vector<double> ranks(order.size());
    for (size_t i = 0; i < order.size(); ++i) ranks[order[i]] = double(order.size() - i);
    return ranks;
}

std::vector<uint64_t> indexer_window(const KvMemStore& policy, const IndexerScores& scores,
                                     const std::vector<uint64_t>& mandatory) {
    if (scores.history != policy.total_tokens() || scores.primary.size() != policy.block_count())
        throw std::invalid_argument("stale QSA history");
    std::vector<uint32_t> required, ids(policy.block_count());
    std::iota(ids.begin(), ids.end(), 0u);
    for (auto id : mandatory) {
        if (id >= ids.size()) throw std::invalid_argument("foreign QSA mandatory page");
        required.push_back(uint32_t(id));
    }
    if (scores.history % policy.config().block_tokens) required.push_back(ids.back());
    auto picked = policy.pick_scored_blocks(ids, scores.ordinals(), policy.query_fixed_blocks(required),
                                             policy.budget_blocks());
    return {picked.begin(), picked.end()};
}
} // namespace kvmem
