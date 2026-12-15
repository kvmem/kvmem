#pragma once
// Optional CUDA adapter for MemorySession::Capture. Adapted from kvmem/kvmem-vllm
// 3e318906f02cbd60477efe2fe9266d442a189154, csrc/restore_pack.cu and
// src/vllm_kvmem/core/transfer.py (PackedDownloads). Apache-2.0.
// See third_party/kvmem-vllm/README.md. Only CUDA backends include this file.
#include <cuda_runtime_api.h>
#include <functional>
#include <stdexcept>
#include <string>

namespace kvmem::detail {
class CudaTransferStream {
public:
    CudaTransferStream() {
        check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "create KV transfer stream");
    }
    CudaTransferStream(const CudaTransferStream &) = delete;
    CudaTransferStream & operator=(const CudaTransferStream &) = delete;
    ~CudaTransferStream() { cudaStreamDestroy(stream_); }
    cudaStream_t get() const { return stream_; }
    static void check_cuda(cudaError_t status, const char * where) {
        if (status != cudaSuccess)
            throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(status));
    }
private:
    cudaStream_t stream_ = nullptr;
};

// One reusable event pair per leased slot. A download retains its device
// source and pinned destination until the predicate succeeds. A restore also
// fences the consumer stream and waits before releasing the pinned source.
class CudaTransferFence {
    cudaEvent_t entry = nullptr, dma = nullptr;
    static void check_cuda(cudaError_t status, const char * where) {
        CudaTransferStream::check_cuda(status, where);
    }
    template<class Copy>
    void enqueue(cudaStream_t consumer, cudaStream_t transfer, Copy copy, bool restore) {
        if (!entry) check_cuda(cudaEventCreateWithFlags(&entry, cudaEventDisableTiming), "event");
        if (!dma) check_cuda(cudaEventCreateWithFlags(&dma, cudaEventDisableTiming), "event");
        try {
            check_cuda(cudaEventRecord(entry, consumer), "event");
            check_cuda(cudaStreamWaitEvent(transfer, entry, 0), "device slot fence");
            copy(transfer);
            check_cuda(cudaEventRecord(dma, transfer), "event");
            if (restore) {
                check_cuda(cudaStreamWaitEvent(consumer, dma, 0), "consumer fence");
                check_cuda(cudaEventSynchronize(dma), "host slot fence");
            }
        } catch (...) {
            (void)cudaStreamSynchronize(transfer);
            throw;
        }
    }
public:
    CudaTransferFence() = default;
    CudaTransferFence(const CudaTransferFence &) = delete;
    CudaTransferFence & operator=(const CudaTransferFence &) = delete;
    ~CudaTransferFence() {
        if (entry) cudaEventDestroy(entry);
        if (dma) cudaEventDestroy(dma);
    }
    template<class Copy>
    std::function<bool()> download(cudaStream_t producer, CudaTransferStream & stream, Copy copy) {
        // Allocate the predicate before submitting any DMA.
        std::function<bool()> ready = [this] {
            const auto status = cudaEventQuery(dma);
            if (status == cudaErrorNotReady) return false;
            if (status != cudaSuccess) {
                (void)cudaEventSynchronize(dma);
                check_cuda(status, "KV download completion");
            }
            return true;
        };
        enqueue(producer, stream.get(), copy, false);
        return ready;
    }
    template<class Copy>
    void restore(cudaStream_t consumer, CudaTransferStream & stream, Copy copy) {
        enqueue(consumer, stream.get(), copy, true);
    }
};
} // namespace kvmem::detail
