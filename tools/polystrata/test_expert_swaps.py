"""Exercise the prepared engine's startup policy with deterministic H2D probe results."""
import os
from pathlib import Path
import shutil

from test_attention_rows import ROOT, function, run_suite


HARNESS = r'''
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

struct Engine {
    struct Options { int expert_swaps = -1; } opt_;
    bool trim_stack_ = true, cached = false, freeze_experts_ = false;
    int base = 64, calls = 0;
    double h2d_gbps_ = 0, first = 0, second = 0;
    int default_swaps() const { return base; }
    bool all_cached() const { return cached; }
    double probe_h2d_gbps() {
        if (++calls > 2) throw std::runtime_error("unexpected extra probe");
        return calls == 1 ? first : second;
    }
    void load() {
        @POLICY@
    }
};

void check(double first, double second, int expected, int probes, int manual = -1,
           int base = 64, bool trim = true, bool cached = false, bool frozen = false) {
    Engine e;
    e.first = first;
    e.second = second;
    e.opt_.expert_swaps = manual;
    e.base = base;
    e.trim_stack_ = trim;
    e.cached = cached;
    e.freeze_experts_ = frozen;
    e.load();
    if (e.opt_.expert_swaps != expected || e.calls != probes)
        throw std::runtime_error("wrong swap limit or probe count");
}

int main() {
    check(3, 3, 1, 2);
    check(9.999, 9.999, 1, 2);
    check(10, 0, 13, 1);
    check(3, 10, 13, 2);
    check(1.5, 17.7, 23, 2);
    check(3, 55, 64, 2);
    check(0, 0, 64, 1);
    check(3, 0, 8, 2);
    check(9, 0, 12, 2);
    check(50, 0, 64, 1);
    check(25, 0, 64, 1, -1, 128);
    check(3, 2, 1, 2, -1, 128);
    for (int n : {0, 1, 4, 8, 64}) check(3, 3, n, 0, n);
    check(3, 3, 64, 0, -1, 64, false);
    check(3, 3, 64, 0, -1, 64, true, true);
    check(3, 3, 64, 0, -1, 64, true, false, true);
}
'''


def generate(source, output):
    engine = (source / "engine/src/poly/engine.cpp").read_text(encoding="utf-8")
    policy = function(engine, "if (opt_.expert_swaps < 0)")
    path = output / "expert_swaps.cpp"
    path.write_text(HARNESS.replace("@POLICY@", policy), encoding="utf-8")
    return path


if __name__ == "__main__":
    backend = Path(os.environ.get("POLYSTRATA_SOURCE", ROOT / "backends/polystrata"))
    compiler = shutil.which(os.environ.get("CXX", "cl" if os.name == "nt" else "c++"))
    if not compiler:
        raise SystemExit("C++ compiler not found. Use a developer shell or set CXX.")
    run_suite(compiler, backend, generate)
