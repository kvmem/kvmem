#include "llama-kvmem-stagein.h"

#include <cuda_runtime_api.h>
#include <cstdio>

// A handled OOM must not be reported by the next kernel launch. Exercise a real
// transfer and kernel without clearing CUDA's last error between the two calls.
static bool check_recovery(const char * buffer, bool allocated) {
    const float row[64] = {};
    if (allocated || !kvmem_stagein_gpu_ready(64) || !kvmem_stagein_h2d_f32(row, 64) ||
        !kvmem_stagein_fwht(1, 64, 64) || !kvmem_stagein_sync_checked()) {
        std::fprintf(stderr, "failed to recover from %s allocation failure\n", buffer);
        return false;
    }
    return true;
}

int main() {
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && devices == 0)) return 77;
    if (status != cudaSuccess || cudaGetLastError() != cudaSuccess) return 1;

    // Exceed the device address space, not just physical VRAM (WDDM can page).
    constexpr size_t impossible = size_t{1} << 55;
    if (!check_recovery("float staging", kvmem_stagein_gpu_ready(impossible / sizeof(float))) ||
        !check_recovery("packed staging", kvmem_stagein_gpu_ready(64, impossible)) ||
        !check_recovery("mean K", kvmem_meank_ready(1u << 25, 1u << 28)) ||
        !kvmem_meank_ready(1, 64) || !kvmem_stagein_sync_checked()) return 1;
    return 0;
}
