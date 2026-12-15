// Adapted from kvmem/kvmem-vllm 3e318906f02cbd60477efe2fe9266d442a189154, third_party/qw3/tests/kvmem_gc_test.cpp
// Apache-2.0. Portable subset in namespace kvmem. See third_party/kvmem-vllm/README.md.
#include "kvmem/kvmem_gc.hpp"
#include <iostream>
#include <stdexcept>
#include <thread>

using namespace kvmem;
static void check(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
static void policy() {
    KvMemGcConfig c;
    KvMemGcFeatures f; f.step = 100;
    auto d = kvmem_gc_score(f, c);
    check(d.level == 2 && (d.reasons & GcUnknownScore), "missing score must be ordinary");
    f.low_streak = 100;
    check(kvmem_gc_score(f, c).level == 2, "missing is not low");
    f.score_valid = true;
    check(kvmem_gc_score(f, c).level == 1, "valid low evidence ignored");
    f.duplicate = true;
    check(kvmem_gc_score(f, c).level == 0, "duplicate priority");
    f.last_use = 99;
    check(kvmem_gc_score(f, c).level == 3, "recent duplicate must be protected");
    f.anchor = true;
    check(kvmem_gc_score(f, c).level == 4, "anchor must dominate");
    f.anchor = f.duplicate = f.score_valid = false; f.last_use = 0; f.frequency = 0;
    const double cold = kvmem_gc_score(f, c).score;
    f.frequency = 1;
    check(kvmem_gc_score(f, c).score > cold, "heat must increase retention");
}

int main() { policy(); }
