#pragma once

#include <cstdint>
#include <vector>

namespace kvmem {

inline constexpr uint32_t indexer_max_query_rows = 1024;

// The native backend owns projection, normalization and position encoding.
// A scorer consumes contiguous rows of native logits, with one column per
// complete chronological group. A group can finish inside the new prompt.
enum class IndexerVote { Mass, Hits, Raw };
struct IndexerConfig {
    uint32_t group_tokens, group_budget, page_tokens;
    IndexerVote vote = IndexerVote::Mass;
    bool peak = true;
    bool secondary = true;
    // Distinct from peak within one row. Zero keeps native row accumulation.
    unsigned query_peak_percent = 0;
};

struct IndexerScores {
    uint64_t history = 0, first = 0;
    uint32_t rows = 0;
    std::vector<double> primary, secondary;
    std::vector<double> ordinals() const;
    std::vector<double> query_ordinals(const std::vector<uint32_t>& fixed, uint32_t budget) const;
    std::vector<double> row_peaks{};
    unsigned query_peak_percent = 0;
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

} // namespace kvmem
