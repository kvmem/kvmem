// Adapted from kvmem/kvmem-vllm 3e318906f02cbd60477efe2fe9266d442a189154, third_party/qw3/src/kvmem_gc.cpp
// Apache-2.0. Portable subset in namespace kvmem. See third_party/kvmem-vllm/README.md.
#include "kvmem/kvmem_gc.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
namespace kvmem {
namespace {
double decay(uint64_t age, uint32_t half) {
    return std::exp2(-static_cast<double>(age) / std::max(1u, half));
}
uint64_t elapsed(uint64_t now, uint64_t then) { return now > then ? now - then : 0; }
}

KvMemGcDecision kvmem_gc_score(const KvMemGcFeatures &f, const KvMemGcConfig &c) {
    const double recency = decay(elapsed(f.step, std::max(f.birth, f.last_use)), c.half_life_steps);
    const double frequency = std::clamp(f.frequency / 4.0, 0.0, 1.0);
    const double semantic = f.score_valid ? std::clamp(f.semantic_heat, 0.0, 1.0) : 0.0;
    KvMemGcDecision d;
    if (f.anchor) { d.level = 4; d.reasons = GcAnchor; }
    else if (elapsed(f.step, std::max(f.birth, f.last_use)) < c.grace_steps ||
             f.frequency >= 2.0 || (f.score_valid && f.high_score)) {
        d.level = 3; d.reasons = 0;
        if (elapsed(f.step, std::max(f.birth, f.last_use)) < c.grace_steps) d.reasons |= GcRecent;
        if (f.frequency >= 2.0) d.reasons |= GcFrequent;
        if (f.score_valid && f.high_score) d.reasons |= GcHighScore;
    } else if (f.duplicate) { d.level = 0; d.reasons = GcDuplicate; }
    else if (f.superseded || (f.score_valid && f.low_streak >= c.low_observations)) {
        d.level = 1; d.reasons = f.superseded ? GcSuperseded : GcLowScore;
    }
    if (!f.score_valid) d.reasons |= GcUnknownScore;
    d.score = 20.0 * d.level + 19.0 * std::max({recency, frequency, semantic});
    return d;
}
} // namespace kvmem
