#include "kvmem/prefix_checkpoint.hpp"
#include <numeric>

namespace kvmem {
uint64_t prefix_restore_limit(uint64_t lcp, uint64_t live, uint64_t eval_end, bool needs_logits) {
    return std::min({lcp, live, eval_end - uint64_t(needs_logits && eval_end != 0)});
}
uint64_t prefix_anchor(uint64_t base, uint64_t lcp, uint64_t query,
                       const std::vector<PrefixRange> & indivisible) {
    if (base > query) throw std::invalid_argument("query precedes restored prefix");
    uint64_t anchor = std::clamp(lcp, base, query);
    // Floor to an input boundary; repeatedly floor overlapping native groups.
    bool changed;
    do {
        changed = false;
        for (const auto & range : indivisible) {
            if (range.begin > range.end) throw std::invalid_argument("invalid input group");
            if (range.begin < anchor && anchor < range.end) {
                if (range.begin < base) throw std::invalid_argument("restored prefix splits an input group");
                anchor = range.begin; changed = true;
            }
        }
    } while (changed);
    return anchor;
}
std::vector<size_t> retain_checkpoints(const std::vector<CheckpointInfo> & infos,
                                      const CheckpointLimits & limits) {
    if (infos.empty() || limits.count == 0) return {};
    const auto base_priority = [](CheckpointPurpose purpose) {
        if (has_purpose(purpose, CheckpointPurpose::ReuseAnchor)) return 4;
        if (has_purpose(purpose, CheckpointPurpose::QueryReplay | CheckpointPurpose::InputFallback |
                        CheckpointPurpose::Reconstruction | CheckpointPurpose::MediaBoundary)) return 2;
        return 1;
    };
    // In a multi-slot catalog, keep the newest valid frontier from being starved
    // by multiple priority-2 marks (e.g. MediaBoundary / QueryReplay), while
    // preserving single-slot priority comparisons (limits.count == 1) and
    // keeping ReuseAnchor above everything else.
    size_t newest = infos.size();
    if (limits.count > 1) {
        for (size_t i = 0; i < infos.size(); ++i) {
            const auto & info = infos[i];
            if (!info.storage || info.bytes > limits.bytes) continue;
            if (newest == infos.size() ||
                info.frontier > infos[newest].frontier ||
                (info.frontier == infos[newest].frontier &&
                 base_priority(info.purposes) > base_priority(infos[newest].purposes))) {
                newest = i;
            }
        }
    }
    const auto priority = [&](size_t index) {
        const int base = base_priority(infos[index].purposes);
        return index == newest && base < 3 ? 3 : base;
    };
    std::vector<size_t> candidates(infos.size());
    std::iota(candidates.begin(), candidates.end(), 0);
    std::stable_sort(candidates.begin(), candidates.end(), [&](size_t a, size_t b) {
        const auto pa = priority(a), pb = priority(b);
        return pa != pb ? pa > pb : infos[a].frontier > infos[b].frontier;
    });
    std::vector<size_t> keep;
    std::vector<const void *> seen;
    uint64_t bytes = 0;
    for (auto index : candidates) {
        const auto & info = infos[index];
        if (!info.storage || keep.size() == limits.count) continue;
        const bool alias = std::find(seen.begin(), seen.end(), info.storage) != seen.end();
        if (!alias && info.bytes > limits.bytes - bytes) continue;
        if (!alias) { bytes += info.bytes; seen.push_back(info.storage); }
        keep.push_back(index);
    }
    std::sort(keep.begin(), keep.end());
    return keep;
}
} // namespace kvmem
