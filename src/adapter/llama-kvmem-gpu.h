#pragma once

// KVMem GPU runtime portability shim.
//
// The adapter is written against the CUDA runtime API because that is what the
// upstream KVMem port targets. ROCm builds of this tree reuse the very same
// source: llama.cpp's HIP backend compiles ggml/src/ggml-cuda/*.cu with AMD
// clang (see ggml/src/ggml-hip/CMakeLists.txt) and relies on its own
// CUDA -> HIP name mapping in ggml/src/ggml-cuda/vendors/hip.h.
//
// This header does the same job for the out-of-tree adapter so the adapter
// sources stay single-source for both backends. Nothing here changes behaviour
// on a CUDA build: the HIP branch is only taken when GGML_USE_HIP or the AMD
// platform macro is defined.
//
// Only the subset of the runtime API actually used by the adapter is mapped.
// If new CUDA calls are added to the adapter, add the matching mapping here or
// the HIP build will fail to compile (which is the intended, loud failure).

#if defined(KVMEM_CANN)

// Ascend does not expose a CUDA-compatible runtime.  The adapter keeps the
// CUDA-shaped names in its host code so the CUDA and HIP paths remain
// source-compatible, while all actual tensor movement on CANN goes through
// ggml_backend_tensor_get/set.  These small wrappers are only for optional
// scratch, ordering and diagnostic paths.  CANN tensor pointers are deliberately
// never handed to the CUDA-shaped fast paths.
#include <acl/acl.h>
#include <acl/acl_rt.h>

#include <cstdlib>
#include <cstring>

using cudaError_t = aclError;
using cudaStream_t = aclrtStream;
using cudaEvent_t = aclrtEvent;

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
};

struct cudaPointerAttributes {
    int type = 0;
    int device = -1;
};

static constexpr cudaError_t cudaSuccess = ACL_SUCCESS;
static constexpr cudaError_t cudaErrorMemoryAllocation = ACL_ERROR_RT_FAILURE;
static constexpr int cudaMemoryTypeDevice = 2;
static constexpr unsigned cudaStreamNonBlocking = 1;
static constexpr unsigned cudaEventDisableTiming = 0;
static constexpr cudaStream_t cudaStreamPerThread = nullptr;

inline const char * kvmem_cann_error_string(cudaError_t) {
    const char * msg = aclGetRecentErrMsg();
    return msg && msg[0] ? msg : "CANN runtime error";
}

inline cudaError_t kvmem_cann_get_last_error() { return ACL_SUCCESS; }
inline cudaError_t kvmem_cann_malloc(void ** ptr, size_t bytes) {
    *ptr = std::malloc(bytes);
    return *ptr || bytes == 0 ? ACL_SUCCESS : ACL_ERROR_RT_FAILURE;
}
inline cudaError_t kvmem_cann_free(void * ptr) {
    std::free(ptr);
    return ACL_SUCCESS;
}
inline cudaError_t kvmem_cann_memcpy_kind(cudaMemcpyKind kind, aclrtMemcpyKind * out) {
    if (!out) return ACL_ERROR_RT_PARAM_INVALID;
    switch (kind) {
        case cudaMemcpyHostToHost: *out = ACL_MEMCPY_HOST_TO_HOST; break;
        case cudaMemcpyHostToDevice: *out = ACL_MEMCPY_HOST_TO_DEVICE; break;
        case cudaMemcpyDeviceToHost: *out = ACL_MEMCPY_DEVICE_TO_HOST; break;
        case cudaMemcpyDeviceToDevice: *out = ACL_MEMCPY_DEVICE_TO_DEVICE; break;
        default: return ACL_ERROR_RT_PARAM_INVALID;
    }
    return ACL_SUCCESS;
}
inline cudaError_t kvmem_cann_memcpy(void * dst, const void * src, size_t bytes, cudaMemcpyKind kind) {
    aclrtMemcpyKind acl_kind;
    const auto rc = kvmem_cann_memcpy_kind(kind, &acl_kind);
    return rc == ACL_SUCCESS ? aclrtMemcpy(dst, bytes, src, bytes, acl_kind) : rc;
}
inline cudaError_t kvmem_cann_memcpy_async(void * dst, const void * src, size_t bytes,
                                           cudaMemcpyKind kind, cudaStream_t stream) {
    aclrtMemcpyKind acl_kind;
    const auto rc = kvmem_cann_memcpy_kind(kind, &acl_kind);
    if (rc != ACL_SUCCESS) return rc;
    return stream ? aclrtMemcpyAsync(dst, bytes, src, bytes, acl_kind, stream)
                  : aclrtMemcpy(dst, bytes, src, bytes, acl_kind);
}
inline cudaError_t kvmem_cann_malloc_host(void ** ptr, size_t bytes) {
    return kvmem_cann_malloc(ptr, bytes);
}
inline cudaError_t kvmem_cann_free_host(void * ptr) { return kvmem_cann_free(ptr); }
inline cudaError_t kvmem_cann_memset_async(void * dst, int value, size_t bytes, cudaStream_t stream) {
    return stream ? aclrtMemsetAsync(dst, bytes, value, bytes, stream)
                  : (std::memset(dst, value, bytes), ACL_SUCCESS);
}
inline cudaError_t kvmem_cann_stream_create(cudaStream_t * stream, unsigned) {
    return aclrtCreateStream(stream);
}
inline cudaError_t kvmem_cann_stream_destroy(cudaStream_t stream) {
    return stream ? aclrtDestroyStream(stream) : ACL_SUCCESS;
}
inline cudaError_t kvmem_cann_stream_sync(cudaStream_t stream) {
    return stream ? aclrtSynchronizeStream(stream) : aclrtSynchronizeDevice();
}
inline cudaError_t kvmem_cann_stream_wait(cudaStream_t stream, cudaEvent_t event, unsigned) {
    return stream && event ? aclrtStreamWaitEvent(stream, event) : ACL_SUCCESS;
}
inline cudaError_t kvmem_cann_event_create(cudaEvent_t * event, unsigned) {
    return aclrtCreateEvent(event);
}
inline cudaError_t kvmem_cann_event_record(cudaEvent_t event, cudaStream_t stream) {
    return event ? aclrtRecordEvent(event, stream) : ACL_ERROR_RT_PARAM_INVALID;
}
inline cudaError_t kvmem_cann_event_sync(cudaEvent_t event) {
    return event ? aclrtSynchronizeEvent(event) : ACL_SUCCESS;
}
inline cudaError_t kvmem_cann_event_destroy(cudaEvent_t event) {
    return event ? aclrtDestroyEvent(event) : ACL_SUCCESS;
}
inline cudaError_t kvmem_cann_pointer_attributes(cudaPointerAttributes *, const void *) {
    // CANN pointer attributes are intentionally not exposed here.  Returning
    // failure makes every caller use the backend tensor transfer fallback.
    return ACL_ERROR_RT_FEATURE_NOT_SUPPORT;
}

#define cudaGetErrorString         kvmem_cann_error_string
#define cudaGetLastError           kvmem_cann_get_last_error
#define cudaMemcpy                 kvmem_cann_memcpy
#define cudaMemcpyAsync            kvmem_cann_memcpy_async
#define cudaMalloc                 kvmem_cann_malloc
#define cudaFree                   kvmem_cann_free
#define cudaMallocHost             kvmem_cann_malloc_host
#define cudaFreeHost               kvmem_cann_free_host
#define cudaMemsetAsync            kvmem_cann_memset_async
#define cudaStreamCreateWithFlags  kvmem_cann_stream_create
#define cudaStreamDestroy          kvmem_cann_stream_destroy
#define cudaStreamSynchronize      kvmem_cann_stream_sync
#define cudaStreamWaitEvent        kvmem_cann_stream_wait
#define cudaEventCreateWithFlags   kvmem_cann_event_create
#define cudaEventRecord            kvmem_cann_event_record
#define cudaEventSynchronize       kvmem_cann_event_sync
#define cudaEventDestroy           kvmem_cann_event_destroy
#define cudaSetDevice              aclrtSetDevice
#define cudaGetDevice              aclrtGetDevice
#define cudaDeviceSynchronize      aclrtSynchronizeDevice
#define cudaPointerGetAttributes   kvmem_cann_pointer_attributes

#elif defined(GGML_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

// The kernels spell bfloat16 the CUDA way; HIP's equivalent is __hip_bfloat16.
// ggml-cuda/vendors/hip.h defines nv_bfloat16 the same way.
typedef __hip_bfloat16 __nv_bfloat16;
typedef __hip_bfloat16 nv_bfloat16;

// --- runtime API ----------------------------------------------------------
#define cudaError_t                hipError_t
#define cudaSuccess                hipSuccess
#define cudaErrorMemoryAllocation  hipErrorMemoryAllocation
#define cudaGetErrorString         hipGetErrorString
#define cudaGetLastError           hipGetLastError

#define cudaMemcpyKind             hipMemcpyKind
#define cudaMemcpyHostToDevice     hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost     hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice   hipMemcpyDeviceToDevice
#define cudaMemcpy                 hipMemcpy
#define cudaMemcpyAsync            hipMemcpyAsync

#define cudaMalloc                 hipMalloc
#define cudaFree                   hipFree
#define cudaMallocHost(ptr, size)  hipHostMalloc(ptr, size, hipHostMallocDefault)
#define cudaFreeHost               hipHostFree

#define cudaMemsetAsync            hipMemsetAsync

#define cudaStream_t               hipStream_t
#define cudaStreamPerThread        hipStreamPerThread
#define cudaStreamCreateWithFlags  hipStreamCreateWithFlags
#define cudaStreamDestroy          hipStreamDestroy
#define cudaStreamSynchronize      hipStreamSynchronize
#define cudaStreamWaitEvent        hipStreamWaitEvent
#define cudaStreamNonBlocking      hipStreamNonBlocking

#define cudaEvent_t                hipEvent_t
#define cudaEventCreateWithFlags   hipEventCreateWithFlags
#define cudaEventDisableTiming     hipEventDisableTiming
#define cudaEventRecord            hipEventRecord
#define cudaEventSynchronize       hipEventSynchronize
#define cudaEventDestroy           hipEventDestroy

#define cudaSetDevice              hipSetDevice
#define cudaGetDevice              hipGetDevice
#define cudaDeviceSynchronize      hipDeviceSynchronize

#define cudaPointerAttributes      hipPointerAttribute_t
#define cudaPointerGetAttributes   hipPointerGetAttributes
#define cudaMemoryTypeDevice       hipMemoryTypeDevice

#else

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#endif  // KVMEM_CANN / GGML_USE_HIP

// The caller handles a failed scratch allocation by falling back or rejecting
// the transfer. Keep the return code, but don't let that OOM reach the next
// kernel's last-error check. Leave all other errors alone.
template <typename T>
inline cudaError_t kvmem_alloc_scratch(T ** dst, size_t bytes, bool pinned_host = false) {
    void * ptr = nullptr;
    const auto result = pinned_host ? cudaMallocHost(&ptr, bytes) : cudaMalloc(&ptr, bytes);
    *dst = result == cudaSuccess ? static_cast<T *>(ptr) : nullptr;
    if (result == cudaErrorMemoryAllocation) {
        (void) cudaGetLastError();
    }
    return result;
}
