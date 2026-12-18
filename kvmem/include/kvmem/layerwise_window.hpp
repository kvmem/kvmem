#pragma once

#include "memory_contract.hpp"
#include "query_policy.hpp"
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace kvmem {

enum class LayerwiseWindowPolicy { Pressure, KeepSelected, SemanticChunk };
enum class LayerwiseWindowAction { None, Query, Pressure, Chunk, Exhausted };

// Trusted ordinary request metadata, finalized before native allocation. Prompt
// end is the full request's original-coordinate endpoint, never this tile's end.
// Query/replay describe the one atomic public evaluation at its aligned origin;
// native execution may tile it after reserving the whole span, without Pressure.
struct LayerwiseRequestEnvelope {
    uint64_t prompt_end = 0;
    uint32_t block_tokens = 0;
    uint64_t generation_tokens = 0, output_tokens = 0;
    bool rolling_active_window = false;
    LayerwiseWindowPolicy prefill_window = LayerwiseWindowPolicy::Pressure;
    std::optional<QueryRange> query, replay;
    bool reserve_query_output = false;
    uint64_t probe_tokens = 0, pressure_probe_tokens = 0;
    bool has_query_mandatory = false;
    // Defer projection space until the aligned Query can be reached
    // without another ordinary prefill Pressure.
    bool reserve_query_final_window = false;
};
struct LayerwiseWindowState {
    uint64_t history = 0; // complete accepted original-coordinate frontier
    uint64_t visible_tokens = 0; // actual native length, including partial tail
};

// Pin candidates are ranked by the frontend. Each layer has its own
// protected page union and (outside a fresh Query) its own resident map.
struct LayerwisePinDomain {
    std::set<uint64_t> required;
    const std::vector<uint64_t>* resident = nullptr;
};
struct LayerwisePinUsage {
    uint64_t dynamic = 0, ratio_limit = 0, limit = 0, added = 0, overlap = 0;
};
struct LayerwisePinPlan {
    std::vector<uint64_t> pages;
    std::vector<LayerwisePinUsage> layers; // counts in physical KV blocks
    size_t admitted = 0;
};

// Literal 72a81cc RequestPlan action/admit/selection_budget. This pure policy
// neither executes native work nor proves the supplied prompt/prefix identity.
// Owners must use the same trusted envelope for every tile, inspect action
// before allocation, and rerun admission after a completed native selection.
class LayerwiseWindowPlan {
public:
    LayerwiseWindowPlan(LayerwiseRequestEnvelope, uint64_t capacity);
    // Exact fixed-point fraction of the remaining history budget.
    uint32_t pin_ratio_ppm = 200000;
    std::optional<uint32_t> pin_cap_tokens;
    LayerwisePinPlan working_set_pages(const std::vector<std::pair<int64_t,int64_t>>& ranked,
        uint64_t frontier, const std::vector<LayerwisePinDomain>& domains) const;
    LayerwiseWindowAction action(LayerwiseWindowState) const;
    uint64_t admit(LayerwiseWindowState, uint64_t desired) const;
    uint64_t selection_budget(uint64_t history) const;
    std::optional<uint64_t> prefill_checkpoint() const;
    uint64_t generation_checkpoint() const;
    // The offset is history minus the actual resident extent. Import
    // without a live offset keeps the conservative projection reservation.
    int64_t prefill_boundary(uint64_t history, std::optional<uint64_t> offset = {}) const;
    std::optional<QueryRange> query_evaluation() const noexcept { return evaluation_; }
    const LayerwiseRequestEnvelope & envelope() const noexcept { return envelope_; }
    uint64_t capacity() const noexcept { return capacity_; }
private:
    uint64_t output_reserve() const noexcept;
    bool generation_pressure(LayerwiseWindowState) const;
    void validate(LayerwiseWindowState) const;
    LayerwiseRequestEnvelope envelope_;
    uint64_t capacity_;
    std::optional<QueryRange> evaluation_;
};

} // namespace kvmem
