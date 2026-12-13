// Adapted from kvmem/kvmem-vllm 3e318906f02cbd60477efe2fe9266d442a189154, third_party/qw3/include/qw3/kvmem_gc.hpp
// Apache-2.0. Portable subset in namespace kvmem. See third_party/kvmem-vllm/README.md.
#pragma once

// CPU-only rule policy and retirement worker. No DeviceBackend dependency.
#include <atomic>
#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

namespace kvmem {

struct KvMemGcConfig {
    uint32_t max_live_blocks = 0; // zero disables GC
    uint32_t half_life_steps = 8;
    uint32_t grace_steps = 4;
    uint32_t candidate_steps = 2;
    uint32_t low_observations = 3;
    uint32_t scan_blocks = 256;
    uint32_t batch_blocks = 64;
    uint32_t poll_ms = 25;
    int worker_cpu = -1;
    bool shadow = false;
    bool trace = false;
};

enum KvMemGcReason : uint32_t {
    GcOrdinary = 1, GcDuplicate = 2, GcSuperseded = 4,
    GcLowScore = 8, GcRecent = 16, GcFrequent = 32,
    GcHighScore = 64, GcAnchor = 128, GcUnknownScore = 256,
    GcPinned = 512, GcNotDurable = 1024
};

struct KvMemGcFeatures {
    uint64_t birth = 0, last_use = 0, step = 0;
    double frequency = 0.0, semantic_heat = 0.0;
    uint32_t low_streak = 0;
    bool score_valid = false, high_score = false;
    bool duplicate = false, superseded = false, anchor = false;
};

struct KvMemGcDecision {
    uint32_t level = 2, reasons = GcOrdinary;
    double score = 40.0;
};
KvMemGcDecision kvmem_gc_score(const KvMemGcFeatures &, const KvMemGcConfig &);

class KvMemGc {
public:
    enum Flags : uint32_t {
        Registered = 1, Sealed = 2, Gpu = 4, Io = 8,
        ValueBacked = 16, RawBacked = 32, Anchor = 64,
        Duplicate = 128, Superseded = 256, Mandatory = 512, CpuCached = 1024
    };
};
} // namespace kvmem
