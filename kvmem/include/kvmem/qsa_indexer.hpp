#pragma once

#include "kvmem_store.hpp"
#include <cstdint>
#include <vector>

namespace kvmem {

// The native backend owns projection, normalization and position encoding.
// A scorer consumes contiguous rows of native logits, with one column per
// complete chronological group. A group can finish inside the new prompt.
enum class IndexerVote { Mass, Hits, Raw };
struct IndexerConfig {
    uint32_t group_tokens, group_budget, page_tokens;
    IndexerVote vote = IndexerVote::Mass;
    bool peak = true;
    bool secondary = true;
};

struct IndexerScores {
    uint64_t history = 0, first = 0;
    uint32_t rows = 0;
    std::vector<double> primary, secondary;
    std::vector<double> ordinals() const;
};

class IndexerScoring {
public:
    IndexerScoring(IndexerConfig, uint64_t history, uint64_t first);
    // Positions are absolute. All visible groups, including the public
    // suffix, enter the denominator before the historical owner filter.
    void append(uint64_t first, uint32_t rows, uint32_t groups, const float* logits);
    const IndexerScores& scores() const noexcept { return scores_; }
private:
    IndexerConfig config_;
    IndexerScores scores_;
};

// Prepared restore uses the same fixed bands and picker as a live Query.
// A partial final page must never become optional.
std::vector<uint64_t> indexer_window(const KvMemStore&, const IndexerScores&,
                                     const std::vector<uint64_t>& mandatory);
} // namespace kvmem
