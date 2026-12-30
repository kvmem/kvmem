"""Exercise native multi-sequence budget sizing and page boundaries on the CPU."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from test_attention_rows import function

ROOT = Path(__file__).resolve().parents[2]

HARNESS = r'''
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>
@CAPTURE@;
struct Engine {
    struct Buf { void* p; size_t bytes; int per; size_t capacity; };
    struct Options {
        int max_context, batch=3, window=3;
        struct {
            size_t block_tokens=32, reserve=4096;
            bool layers=false;
            bool layerwise() const { return layers; }
        } memory;
    } opt_;
    int physical=0;
    std::vector<Buf> bufs_;
    int cache_capacity() const { return physical; }
    int max_context() const { return opt_.max_context; }
    int sequences() const { return opt_.batch+1; }
    bool vmm_=true;
    size_t grain_=2u << 20;
    virtual KvmemCaptureSize kvmem_capture_size(size_t) const { throw std::logic_error("missing shape"); }
    uint64_t kvmem_aux_device_bytes() const { return 80180748; }
    uint64_t kvmem_batch_reservation(uint64_t rows) const;
    uint64_t kvmem_budget_capacity(uint64_t room, uint64_t record) const;
};
struct Qwen4 : Engine {
    bool draft_=true;
    int max_rows() const { return 512; }
    size_t read_limit_=65536, step_groups_=2;
    int n_attn_=11, n_kv_=2, n_head_=32, head_dim_=256;
    KvmemCaptureSize kvmem_capture_size(size_t capacity) const override;
};
@FUNCTION@
int main() {
    Qwen4 e;
    e.physical=36864;
    e.opt_.max_context=262144;
    // K and V each have separate Q8 code and scale allocations. The index
    // pool has one entry per four tokens. Fixed sequence state is not KV.
    for(int layer=0;layer<11;++layer) {
        for(size_t width:{512,32,512,32}) e.bufs_.push_back({nullptr,width,1,0});
        e.bufs_.push_back({nullptr,512,4,0});
    }
    e.bufs_.push_back({nullptr,4096,0,0});
    // The read stops growing at 65536, but the feedback pitch still grows.
    if(e.kvmem_capture_size(36864).device_bytes()!=38191628 ||
       e.kvmem_capture_size(69632).device_bytes()!=83430924 ||
       e.kvmem_capture_size(73728).device_bytes()!=85529612)
        throw std::runtime_error("capture statistics or sample pitch");
    constexpr uint64_t MiB=1u<<20, record=4*32*13376;
    // Per layer and slot: 2*(36+4)+10 MiB. One more block grows both codes.
    constexpr uint64_t kv=4*11*90*MiB, aux=80180748-38191628+85529612;
    if(e.kvmem_batch_reservation(73728)!=kv || e.kvmem_batch_reservation(73760)!=kv+176*MiB)
        throw std::runtime_error("per-buffer page boundary");
    if(e.kvmem_budget_capacity(kv+aux,record)!=73728 ||
       e.kvmem_budget_capacity(kv+aux-1,record)!=73696)
        throw std::runtime_error("budget must include growing auxiliary allocations");
    // Layerwise uses a bounded number of staging rows even for a large window.
    e.opt_.memory.layers=true;
    e.opt_.batch=0;
    const auto staged=e.kvmem_capture_size(73728);
    if(staged.pages!=2304 || staged.samples!=2066 || staged.staged_rows!=30 ||
       staged.mass_bytes()!=30*2304*sizeof(float))
        throw std::runtime_error("Layerwise feedback staging");
    e.opt_.batch=3;
    e.vmm_=false;
    if(e.kvmem_batch_reservation(73728)!=73728/32*record)
        throw std::runtime_error("non-VMM byte accounting");
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(os.environ.get("POLYSTRATA_SOURCE", ROOT / "backends/polystrata")))
    args = parser.parse_args()
    poly = args.source / "engine/src/poly"
    engine = (poly / "engine.cpp").read_text(encoding="utf-8")
    capture = function((poly / "engine.hpp").read_text(encoding="utf-8"), "struct KvmemCaptureSize {")
    body = "\n".join([
        function(engine, "uint64_t Engine::kvmem_batch_reservation("),
        function(engine, "uint64_t Engine::kvmem_budget_capacity("),
        function((poly / "qwen4.cpp").read_text(encoding="utf-8"), "KvmemCaptureSize Qwen4::kvmem_capture_size("),
    ])
    with tempfile.TemporaryDirectory(prefix="poly-budget-") as temp:
        source = Path(temp) / "budget.cpp"
        binary = Path(temp) / ("budget.exe" if os.name == "nt" else "budget")
        source.write_text(HARNESS.replace("@CAPTURE@", capture).replace("@FUNCTION@", body), encoding="utf-8")
        compiler = os.environ.get("CXX", "cl" if os.name == "nt" else "c++")
        if Path(compiler).stem.lower() in ("cl", "clang-cl"):
            cmd = [compiler, "/std:c++17", "/EHsc", "/Fe" + str(binary), str(source)]
        else:
            cmd = [compiler, "-std=c++17", "-Wall", "-Wextra", str(source), "-o", str(binary)]
        subprocess.run(cmd, cwd=temp, check=True)
        subprocess.run([str(binary)], cwd=temp, check=True)
    print("PASS budget shapes and page boundaries")


if __name__ == "__main__":
    main()
