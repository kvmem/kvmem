#include "llama-kvmem-stagein.h"

#include "ggml-cuda.h"

// CANN uses ggml's backend tensor callbacks for page movement.  The CUDA/HIP
// stage-in kernels intentionally have no CANN equivalent in this first port.
// Returning false from optional fast paths makes the caller use the checked
// tensor_get/tensor_set fallback, while the scratch gate remains true because
// that fallback needs no extra device slab.

struct kvmem_gpu_state {};

kvmem_gpu_state * kvmem_gpu_state_create() { return new kvmem_gpu_state; }
void kvmem_gpu_state_free(kvmem_gpu_state * state) { delete state; }

bool kvmem_stagein_gpu_ready(size_t, size_t) { return true; }
void kvmem_stagein_gpu_free() {}
bool kvmem_stagein_fwht_ok(int) { return false; }
bool kvmem_stagein_quant_ok(ggml_type) { return false; }
bool kvmem_stagein_h2d_f32(const float *, int64_t) { return false; }
bool kvmem_stagein_h2d_packed(const void *, size_t) { return false; }
bool kvmem_stagein_dequant(ggml_type, int64_t, int64_t) { return false; }
bool kvmem_stagein_rope_neox(int64_t, int, int, int, int32_t, const float *, int) { return false; }
bool kvmem_stagein_fwht(int64_t, int64_t, int) { return false; }
bool kvmem_stagein_quantize(ggml_type, void *, int64_t, int64_t) { return false; }
bool kvmem_stagein_h2d_bytes(void *, const void *, size_t) { return false; }
void kvmem_stagein_sync() {}
bool kvmem_stagein_sync_checked() { return true; }

bool kvmem_stagein_enqueue_k(
        ggml_type, const void *, size_t, uint8_t *, int64_t, int64_t, int,
        int, int, int, int32_t, const float *, int,
        int64_t *, int64_t *, int64_t *, int64_t *) { return false; }
bool kvmem_stagein_enqueue_v(const void *, size_t, uint8_t *, int64_t *) { return false; }
bool kvmem_stagein_flush(int64_t *, int64_t *, int64_t *, int64_t *) { return true; }

bool kvmem_stageout_enqueue(const void *, size_t) { return false; }
size_t kvmem_stageout_used() { return 0; }
int kvmem_stageout_submit(int64_t *) { return -1; }
bool kvmem_stageout_wait(int, int64_t *) { return false; }
const uint8_t * kvmem_stageout_slot_base(int) { return nullptr; }
void kvmem_stageout_clear() {}

bool kvmem_d2d_batched(const void * const *, void * const *, const size_t *, int) { return false; }

bool kvmem_meank_ready(uint32_t, uint32_t) { return false; }
void kvmem_meank_free() {}
void kvmem_meank_zero(uint32_t) {}
bool kvmem_meank_add(uint32_t, ggml_type, const void *, uint32_t, uint32_t,
                     uint32_t, int64_t, size_t, size_t, size_t) { return false; }
bool kvmem_meank_d2h(uint32_t, float *, uint32_t) { return false; }

extern "C" bool ggml_backend_cuda_gdn_fold(
        const ggml_cuda_gdn_replay_layer *, int, int, int, int, int, void *) {
    return false;
}
