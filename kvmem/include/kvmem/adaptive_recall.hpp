#pragma once

#include "mean_key_retrieval.hpp"
#include <array>
#include <cstdint>
#include <vector>

namespace kvmem {

// Rank only complete output pages outside the sink and recent tail. Tokens
// start at output_begin and end just before the pending input. The returned
// logical page IDs consume slots inside the caller's normal selection budget.
std::vector<uint32_t> temporal_retention_pages(const int32_t* tokens, uint32_t count,
    uint32_t output_begin, uint32_t page_tokens, uint32_t sink_pages,
    uint32_t recent_pages, uint32_t budget_pages);

// Rank the complete evaluated prefix, including archived pages. Select once
// with a shared budget so overlaps with fixed or retained pages cost one slot.
std::vector<uint32_t> adaptive_recall_selection(const RawKvStore& keys, uint32_t end,
    MeanKeyQueryView query, const std::vector<uint32_t>& fixed,
    const std::vector<uint32_t>& retained, uint32_t budget_pages);

// One instance per decode stream. A change in direction is meaningful only
// between adjacent observations of accepted pre-RoPE queries.
class QueryDrift {
public:
    static constexpr uint32_t stride = 128;
    bool observe(uint32_t end, uint32_t resident, uint32_t capacity, MeanKeyQueryView query);
    void published(uint32_t end) { last_selection_ = end; }
    void discontinuity() { previous_end_ = 0; }

private:
    std::array<double, 64> history_{};
    std::vector<float> previous_;
    uint32_t samples_ = 0, next_ = 0, last_selection_ = 0, previous_end_ = 0;
};

} // namespace kvmem
