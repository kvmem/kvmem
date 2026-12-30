#include "kvmem/page_softmax_cuda.hpp"
#include "kvmem/raw_kv_store.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(KVMEM_CUDA_CHECK_STREAM_CONTEXT)
#include <cuda.h>
#endif
#if !defined(__HIP_PLATFORM_AMD__) && !defined(KVMEM_CUDA_CHECK_STREAM_CONTEXT) && \
    (!defined(CUDART_VERSION) || CUDART_VERSION < 12080)
#define KVMEM_CUDA_STREAM_EVENT_PROBE 1
#endif
#include <math_constants.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace kvmem {
namespace {
void checked(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(std::string("page softmax CUDA: ")+cudaGetErrorString(error));
}
struct DeviceBinding {
    int previous;
    explicit DeviceBinding(int device) { checked(cudaGetDevice(&previous)); checked(cudaSetDevice(device)); }
    ~DeviceBinding() { cudaSetDevice(previous); }
};
struct StreamDrain {
    cudaStream_t stream;
    bool armed = true;
    ~StreamDrain() { if (armed) cudaStreamSynchronize(stream); }
};
struct Buffer {
    void* data = nullptr;
    size_t capacity = 0;
    bool borrowed = false;
    void reserve(size_t bytes) {
        if (bytes <= capacity) return;
        if(borrowed) throw std::length_error("page softmax exceeds its planned device workspace");
        void* next = nullptr; checked(cudaMalloc(&next, bytes));
        if (data) cudaFree(data);
        data = next; capacity = bytes;
    }
    // Grow a required workspace buffer; returns false (clearing sticky OOM) only
    // on cudaErrorMemoryAllocation so callers can reclaim optional caches (e.g.
    // GPU Mean-K reservoir) and retry once. Non-OOM CUDA errors propagate immediately.
    bool try_reserve_keep_old(size_t bytes) {
        if (bytes <= capacity) return true;
        if (borrowed) throw std::length_error("page softmax exceeds its planned device workspace");
        void* next = nullptr;
        const cudaError_t err = cudaMalloc(&next, bytes);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            return false;
        }
        checked(err);
        if (data) cudaFree(data);
        data = next; capacity = bytes;
        return true;
    }
    void release() noexcept {
        if (data && !borrowed) {
            (void)cudaFree(data);
            data = nullptr;
            capacity = 0;
        }
    }
    // Non-throwing growth for optional caches (e.g. GPU Mean-K reservoir):
    // frees the previous allocation before requesting the larger buffer to
    // avoid transient 1.5-2x VRAM spikes. Clears sticky CUDA error only on OOM;
    // non-OOM device errors are returned via out_error so callers can propagate them.
    bool try_reserve(size_t bytes, cudaError_t* out_error = nullptr) noexcept {
        if (out_error) *out_error = cudaSuccess;
        if (bytes <= capacity) return true;
        if (borrowed) return false;
        release();
        void* next = nullptr;
        const cudaError_t err = cudaMalloc(&next, bytes);
        if (err != cudaSuccess) {
            if (err == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
            } else if (out_error) {
                *out_error = err;
            }
            return false;
        }
        data = next;
        capacity = bytes;
        return true;
    }
    ~Buffer() { release(); }
};
constexpr size_t logits_limit=64u<<20;
std::array<size_t,5> planned_sizes(uint32_t blocks,uint32_t heads,uint32_t kvheads,uint32_t dim) {
    if(!blocks || !heads || !kvheads || !dim || heads%kvheads ||
       uint64_t(blocks)*heads*sizeof(float)>logits_limit)
        throw std::invalid_argument("invalid planned page softmax geometry");
    const auto batch=std::min<size_t>(64,logits_limit/(size_t(blocks)*heads*sizeof(float)));
    return {batch*heads*dim*sizeof(half),size_t(blocks)*kvheads*dim*sizeof(half),
        batch*blocks*heads*sizeof(float),batch*heads*2*sizeof(float),size_t(blocks)*sizeof(float)};
}
size_t aligned(size_t bytes) {
    if(bytes>SIZE_MAX-255) throw std::length_error("page softmax workspace overflow");
    return (bytes+255)/256*256;
}
__device__ float warp_sum(float value) {
    for (int offset=16;offset;offset/=2) value += __shfl_down_sync(0xffffffff,value,offset);
    return value;
}
__global__ void page_logits(const half* queries, const half* means, float* logits,
                            int blocks, int qheads, int kvheads, int dim, float scale) {
    const int page=int(blockIdx.x)*4+int(threadIdx.x)/32;
    const int lane=int(threadIdx.x)%32;
    const int distribution=int(blockIdx.y);
    const int head=distribution%qheads;
    const int kvhead=head/(qheads/kvheads);
    if (page >= blocks) return;
    const auto* q=queries+size_t(distribution)*dim;
    const auto* k=means+(size_t(page)*kvheads+kvhead)*dim;
    float dot=0;
    for (int d=lane;d<dim;d+=32) dot=fmaf(__half2float(q[d]),__half2float(k[d]),dot);
    dot=warp_sum(dot);
    if (lane==0) logits[size_t(distribution)*blocks+page]=dot*scale;
}
__global__ void normalize_pages(const float* logits, float* norms, int blocks) {
    __shared__ float reduction[128];
    const int tid=int(threadIdx.x), row=int(blockIdx.x);
    float maximum=-CUDART_INF_F;
    for (int b=tid;b<blocks;b+=128) maximum=fmaxf(maximum,logits[size_t(row)*blocks+b]);
    reduction[tid]=maximum; __syncthreads();
    for (int s=64;s;s/=2) { if(tid<s) reduction[tid]=fmaxf(reduction[tid],reduction[tid+s]); __syncthreads(); }
    maximum=reduction[0];
    __syncthreads();
    float sum=0;
    for (int b=tid;b<blocks;b+=128) sum+=expf(logits[size_t(row)*blocks+b]-maximum);
    reduction[tid]=sum; __syncthreads();
    for (int s=64;s;s/=2) { if(tid<s) reduction[tid]+=reduction[tid+s]; __syncthreads(); }
    if(tid==0) { norms[2*row]=maximum; norms[2*row+1]=1/reduction[0]; }
}
__global__ void accumulate_pages(const float* logits, const float* norms, float* output,
                                 int blocks, int distributions, float weight) {
    const int b=int(blockIdx.x)*128+int(threadIdx.x);
    if(b>=blocks) return;
    float sum=0;
    for(int row=0;row<distributions;++row)
        sum+=expf(logits[size_t(row)*blocks+b]-norms[2*row])*norms[2*row+1];
    output[b]+=sum*weight;
}
// Each thread owns one page across all rows and heads. The first logit
// becomes tile scratch after its last read. Return one peak per page, never
// the full query-by-page matrix. The native sum keeps its original FP32 order.
__global__ void accumulate_query_channels(float* logits, const float* norms, float* output,
                                          int blocks, int rows, int heads, float weight) {
    const int b=int(blockIdx.x)*128+int(threadIdx.x);
    if (b>=blocks) return;
    float sum=0, peak=0;
    for (int r=0;r<rows;++r) {
        float row_sum=0;
        for (int h=0;h<heads;++h) {
            const int i=r*heads+h;
            const float probability=expf(logits[size_t(i)*blocks+b]-norms[2*i])*norms[2*i+1];
            sum+=probability;
            row_sum+=probability;
        }
        peak=fmaxf(peak,row_sum/float(heads));
    }
    output[b]+=sum*weight;
    logits[b]=peak;
}

// Independent groups own disjoint original head rows. All head probabilities
// are read before their group's first row is overwritten with max probabilities.
// This reuses the existing logits workspace without a second full tensor.
__global__ void collapse_gqa_max(float* logits, float* norms, int blocks, int group) {
    const int base = int(blockIdx.x) * group;
    const int tid = int(threadIdx.x);
    __shared__ float reduction[128];
    float sum = 0;
    for (int page = tid; page < blocks; page += 128) {
        float maximum = 0;
        for (int h = 0; h < group; ++h) {
            const int row = base + h;
            maximum = fmaxf(maximum, expf(logits[size_t(row)*blocks+page]-norms[2*row])*norms[2*row+1]);
        }
        logits[size_t(base)*blocks+page] = maximum;
        sum += maximum;
    }
    reduction[tid] = sum;
    __syncthreads();
    for (int s=64; s; s/=2) {
        if (tid<s) reduction[tid] += reduction[tid+s];
        __syncthreads();
    }
    // All reads of the old softmax norms in this group have now completed.
    if (tid==0) norms[2*base] = 1/reduction[0];
}
__global__ void accumulate_gqa_max(const float* logits, const float* norms, float* output,
                                  int blocks, int groups, int group, float weight) {
    const int page = int(blockIdx.x)*128+int(threadIdx.x);
    if (page>=blocks) return;
    float sum = 0;
    for (int g=0; g<groups; ++g) {
        const int base = g*group;
        sum += logits[size_t(base)*blocks+page]*norms[2*base];
    }
    output[page] += sum*weight;
}

// Only operand transport/FP16 materialization is new. The page logits,
// normalization and mean-head accumulation below reuse the qualified kernels.
__global__ void pack_current_query(const unsigned char* input, half* output, unsigned* invalid,
    uint32_t rows, uint32_t heads, uint32_t dim, size_t row_stride, size_t head_stride,
    size_t dimension_stride, NativeQueryScalar scalar, bool finite_half_required) {
    const size_t index = size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const size_t count = size_t(rows)*heads*dim;
    if (index >= count) return;
    const auto d = index%dim, head = (index/dim)%heads, row = index/(size_t(dim)*heads);
    const auto* source = input+row*row_stride+head*head_stride+d*dimension_stride;
    float value;
    if (scalar == NativeQueryScalar::Float32) value = *reinterpret_cast<const float*>(source);
    else if (scalar == NativeQueryScalar::Float16) value = __half2float(*reinterpret_cast<const half*>(source));
    else value = __uint_as_float(unsigned(*reinterpret_cast<const uint16_t*>(source))<<16);
    const half represented = __float2half_rn(value);
    if (!isfinite(value) || (finite_half_required && !isfinite(__half2float(represented))))
        atomicExch(invalid,1u);
    output[index] = represented;
}
} // namespace

struct PageSoftmaxCuda::Impl {
    int device;
    cudaStream_t stream=nullptr;
#if defined(KVMEM_CUDA_STREAM_EVENT_PROBE)
    cudaEvent_t probe=nullptr;
#endif
    Buffer queries,means,logits,norms,output,reservoir;
    uint32_t max_batch=64;
    // Split-residency GPU Mean-K Key Reservoir: keeps compact FP16 Mean-K keys
    // resident in GPU VRAM (bounded by reservoir_limit_bytes, default 64 MiB)
    // while full K/V pages remain in HostKvStorage RAM/SSD. Only newly-added or
    // growing tail blocks are packed & uploaded H2D on subsequent retrievals.
    size_t reservoir_limit_bytes = 64ull << 20;
    const RawKvStore* res_keys = nullptr;
    uint64_t res_epoch = 0;
    uint32_t res_layers = 0;
    size_t res_kw = 0;
    uint32_t res_block_tokens = 0;
    size_t res_stride_blocks = 0;
    std::vector<uint32_t> res_block_ids;
    std::vector<uint32_t> res_cached_tokens; // [layer * res_stride_blocks + j]
    void reset_reservoir() {
        res_keys = nullptr; res_epoch = 0; res_layers = 0; res_kw = 0;
        res_block_tokens = 0; res_stride_blocks = 0;
        res_block_ids.clear(); res_cached_tokens.clear();
    }
    explicit Impl(int device):device(device) {
        if (const char* env = std::getenv("KVMEM_KEY_RESERVOIR_MIB")) {
            if (env[0] >= '0' && env[0] <= '9') {
                char* end = nullptr;
                errno = 0;
                const unsigned long long mib = std::strtoull(env, &end, 10);
                if (end && end != env && *end == '\0' && errno != ERANGE &&
                    mib <= ((std::numeric_limits<size_t>::max)() >> 20)) {
                    reservoir_limit_bytes = static_cast<size_t>(mib) << 20;
                }
            }
        }
        DeviceBinding binding(device);
        checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
#if defined(KVMEM_CUDA_STREAM_EVENT_PROBE)
        const cudaError_t err=cudaEventCreateWithFlags(&probe,cudaEventDisableTiming);
        if (err!=cudaSuccess) {
            cudaStreamDestroy(stream);
            stream=nullptr;
            checked(err);
        }
#endif
    }
    ~Impl() {
        DeviceBinding binding(device);
        cudaStreamSynchronize(stream);
        // Release in the owning context, before member destruction restores it.
        for(auto* buffer:{&queries,&means,&logits,&norms,&output,&reservoir}) {
            if(buffer->data && !buffer->borrowed) cudaFree(buffer->data);
            buffer->data=nullptr; buffer->capacity=0;
        }
#if defined(KVMEM_CUDA_STREAM_EVENT_PROBE)
        if (probe) cudaEventDestroy(probe);
#endif
        cudaStreamDestroy(stream);
    }
};
PageSoftmaxCuda::PageSoftmaxCuda(int device):impl_(std::make_unique<Impl>(device)) {}
size_t PageSoftmaxCuda::workspace_bytes(uint32_t blocks,uint32_t heads,uint32_t kvheads,uint32_t dim) {
    size_t bytes=0;
    for(auto size:planned_sizes(blocks,heads,kvheads,dim)) {
        if(bytes>SIZE_MAX-aligned(size)) throw std::length_error("page softmax workspace overflow");
        bytes+=aligned(size);
    }
    return bytes;
}
PageSoftmaxCuda::PageSoftmaxCuda(int device,void* workspace,size_t bytes,uint32_t blocks,
    uint32_t heads,uint32_t kvheads,uint32_t dim):PageSoftmaxCuda(device) {
    const auto sizes=planned_sizes(blocks,heads,kvheads,dim);
    if(!workspace || reinterpret_cast<uintptr_t>(workspace)%256 || bytes<workspace_bytes(blocks,heads,kvheads,dim))
        throw std::invalid_argument("page softmax borrowed workspace is missing, unaligned or too small");
    auto* begin=static_cast<uint8_t*>(workspace);size_t at=0;size_t index=0;
    for(auto* buffer:{&impl_->queries,&impl_->means,&impl_->logits,&impl_->norms,&impl_->output}) {
        buffer->data=begin+at;buffer->capacity=sizes[index++];buffer->borrowed=true;
        at+=aligned(buffer->capacity);
    }
    impl_->max_batch=uint32_t(std::min<size_t>(64,logits_limit/(size_t(blocks)*heads*sizeof(float))));
}
PageSoftmaxCuda::~PageSoftmaxCuda()=default;
size_t PageSoftmaxCuda::device_bytes() const {
    const auto& w=*impl_;
    return w.queries.capacity+w.means.capacity+w.logits.capacity+w.norms.capacity+w.output.capacity+w.reservoir.capacity;
}

std::vector<double> PageSoftmaxCuda::score(const RawKvStore& keys, PageQueryView q,
                                         const QueryScoreFrame& frame, GqaScoreAggregation aggregation) {
    return score_with_peaks(keys,q,frame,aggregation,nullptr);
}

std::vector<std::vector<double>> PageSoftmaxCuda::score_per_layer(const RawKvStore& keys, PageQueryView q,
                                         const QueryScoreFrame& frame, GqaScoreAggregation aggregation) {
    std::vector<std::vector<double>> out(q.layers);
    if (!q.layer_rows || !q.layers) return out;
    std::vector<uint32_t> single_rows(q.layers, 0);
    for (uint32_t l = 0; l < q.layers; ++l) {
        if (!q.layer_rows[l]) continue;
        single_rows[l] = q.layer_rows[l];
        PageQueryView sub = q;
        sub.layer_rows = single_rows.data();
        out[l] = score_with_peaks(keys, sub, frame, aggregation, nullptr);
        single_rows[l] = 0;
    }
    return out;
}

std::vector<double> PageSoftmaxCuda::score_with_peaks(const RawKvStore& keys, PageQueryView q,
        const QueryScoreFrame& frame, GqaScoreAggregation aggregation, std::vector<double>* row_peaks,
        size_t* scores_d2h) {
    if (scores_d2h) *scores_d2h=0;
    if (row_peaks && aggregation != GqaScoreAggregation::Mean)
        throw std::invalid_argument("Query peak requires GQA mean");
    if (aggregation != GqaScoreAggregation::Mean && aggregation != GqaScoreAggregation::Max)
        throw std::invalid_argument("invalid page softmax CUDA aggregation");
    if ((!q.data && !q.layer_data) || !q.layer_rows || !q.rows || !q.layers || !q.head_dim || !q.kv_heads ||
        !q.query_heads || q.query_heads%q.kv_heads || q.layers!=keys.config().n_layer ||
        uint64_t(q.kv_heads)*q.head_dim!=keys.config().n_embd_k ||
        frame.starts.size()!=frame.counts.size() || frame.starts.size()!=frame.score_mask.size())
        throw std::invalid_argument("page softmax CUDA geometry mismatch");
    std::vector<size_t> enabled;
    for(size_t i=0;i<frame.starts.size();++i) if(frame.score_mask[i]) enabled.push_back(i);
    std::vector<double> result(frame.starts.size(),0);
    uint32_t active=0;
    for(uint32_t l=0;l<q.layers;++l) {
        if(q.layer_rows[l]>q.rows) throw std::invalid_argument("page softmax CUDA row coverage mismatch");
        active+=q.layer_rows[l]!=0;
    }
    if (row_peaks) row_peaks->assign(result.size(),0.);
    if(enabled.empty() || !active) return result;
    if(enabled.size()>INT_MAX || q.query_heads>INT_MAX || q.head_dim>INT_MAX)
        throw std::length_error("page softmax CUDA geometry exceeds launch addressing");
    const size_t blocks=enabled.size(),kw=size_t(q.kv_heads)*q.head_dim,qw=size_t(q.query_heads)*q.head_dim;
    constexpr size_t max_logits=64u<<20;
    const size_t row_bytes=blocks*q.query_heads*sizeof(float);
    if(row_bytes>max_logits) throw std::length_error("page softmax CUDA needs a larger per-row logits budget");
    const auto batch=uint32_t(std::min<size_t>(impl_->max_batch,max_logits/row_bytes));
    if (scores_d2h) *scores_d2h=blocks*sizeof(float);
    auto& w=*impl_; DeviceBinding binding(w.device);
    checked(cudaStreamSynchronize(w.stream));
    // Decide whether the GPU Mean-K Key Reservoir can hold [q.layers, stride_blocks, kw] FP16.
    // Release an over-limit idle reservoir BEFORE growing required workspace buffers so
    // crossing reservoir_limit_bytes on tight VRAM reclaims up to 64 MiB first.
    const size_t layer_bytes = blocks * kw * sizeof(half);
    bool use_reservoir = !w.means.borrowed && w.reservoir_limit_bytes > 0 &&
                         layer_bytes > 0 &&
                         size_t(q.layers) <= w.reservoir_limit_bytes / layer_bytes;
    if (!use_reservoir && w.reservoir.data) {
        w.reservoir.release();
        w.reset_reservoir();
    }
    auto reserve_required = [&](Buffer& buf, size_t bytes) {
        if (buf.try_reserve_keep_old(bytes)) return;
        use_reservoir = false;
        if (w.reservoir.data) {
            w.reservoir.release();
            w.reset_reservoir();
            if (buf.try_reserve_keep_old(bytes)) return;
        }
        if (buf.data && !buf.borrowed) {
            buf.release();
        }
        buf.reserve(bytes);
    };
    reserve_required(w.queries, size_t(batch)*qw*sizeof(half));
    reserve_required(w.means, blocks*kw*sizeof(half));
    reserve_required(w.logits, size_t(batch)*row_bytes);
    reserve_required(w.norms, size_t(batch)*q.query_heads*2*sizeof(float));
    reserve_required(w.output, blocks*sizeof(float));
    checked(cudaMemsetAsync(w.output.data,0,blocks*sizeof(float),w.stream));
    std::vector<uint32_t> enabled_bids(blocks);
    for(size_t j=0;j<blocks;++j) {
        const auto i=enabled[j],begin=frame.starts[i];
        if(begin%keys.config().block_tokens || begin>=frame.accepted_through ||
            !frame.counts[i] || frame.counts[i]>frame.accepted_through-begin ||
            begin/keys.config().block_tokens>UINT32_MAX || !keys.has_block(uint32_t(begin/keys.config().block_tokens)))
            throw std::invalid_argument("page softmax CUDA stale index extent");
        enabled_bids[j]=uint32_t(begin/keys.config().block_tokens);
    }

    // On tight VRAM, try_reserve() fails non-fatally on OOM and falls back to w.means.
    if (use_reservoir) {
        const uint64_t epoch = keys.mean_epoch();
        const bool meta_ok = (w.reservoir.data != nullptr &&
                              w.res_keys == &keys && w.res_epoch == epoch &&
                              w.res_layers == q.layers && w.res_kw == kw &&
                              w.res_block_tokens == keys.config().block_tokens &&
                              blocks <= w.res_stride_blocks);
        if (!meta_ok) {
            w.reset_reservoir();
            const size_t per_block_all_layers = size_t(q.layers) * kw * sizeof(half);
            const size_t max_stride = w.reservoir_limit_bytes / per_block_all_layers;
            size_t new_stride = 256;
            while (new_stride < blocks && new_stride < max_stride) {
                new_stride = new_stride <= max_stride / 2 ? new_stride * 2 : max_stride;
            }
            new_stride = std::min(std::max(new_stride, blocks), max_stride);
            const size_t req_bytes = new_stride * per_block_all_layers;
            cudaError_t res_err = cudaSuccess;
            if (!w.reservoir.try_reserve(req_bytes, &res_err)) {
                if (res_err != cudaSuccess) {
                    checked(res_err);
                }
                use_reservoir = false;
            } else {
                std::vector<uint32_t> next_block_ids(new_stride, UINT32_MAX);
                std::vector<uint32_t> next_cached_tokens(size_t(q.layers) * new_stride, UINT32_MAX);
                w.res_block_ids = std::move(next_block_ids);
                w.res_cached_tokens = std::move(next_cached_tokens);
                w.res_keys = &keys;
                w.res_epoch = epoch;
                w.res_layers = q.layers;
                w.res_kw = kw;
                w.res_block_tokens = keys.config().block_tokens;
                w.res_stride_blocks = new_stride;
            }
        }
        if (use_reservoir) {
            // Invalidate any slot whose block_id changed (e.g., different score_mask window).
            for (size_t j = 0; j < blocks; ++j) {
                if (w.res_block_ids[j] != enabled_bids[j]) {
                    w.res_block_ids[j] = enabled_bids[j];
                    for (uint32_t l = 0; l < q.layers; ++l) {
                        w.res_cached_tokens[size_t(l) * w.res_stride_blocks + j] = UINT32_MAX;
                    }
                }
            }
        }
    }

    std::vector<uint16_t> host_means(use_reservoir ? 0 : blocks*kw), host_query(size_t(batch)*qw);
    std::vector<uint16_t> dirty_pack;
    std::vector<uint32_t> dirty_toks;
    std::vector<float> key(kw),scores(blocks);
    std::vector<float> layer_peak(row_peaks ? blocks : 0);
    for(uint32_t layer=0;layer<q.layers;++layer) {
        if(!q.layer_rows[layer]) continue;
        half* layer_means_dev = nullptr;
        if (use_reservoir) {
            layer_means_dev = static_cast<half*>(w.reservoir.data) + size_t(layer) * w.res_stride_blocks * kw;
            uint32_t* cached_tok = w.res_cached_tokens.data() + size_t(layer) * w.res_stride_blocks;
            // Coalesce contiguous dirty runs into single H2D cudaMemcpyAsync calls.
            size_t j = 0;
            while (j < blocks) {
                const uint32_t bid = enabled_bids[j];
                const uint32_t cur_tok = keys.mean_k_tokens(bid, layer);
                if (cached_tok[j] == cur_tok) { ++j; continue; }
                const size_t run_start = j;
                dirty_toks.clear();
                while (j < blocks) {
                    const uint32_t rbid = enabled_bids[j];
                    const uint32_t rtok = keys.mean_k_tokens(rbid, layer);
                    if (cached_tok[j] == rtok) break;
                    dirty_toks.push_back(rtok);
                    ++j;
                }
                const size_t run_len = j - run_start;
                dirty_pack.resize(run_len * kw);
                for (size_t r = 0; r < run_len; ++r) {
                    keys.mean_k(enabled_bids[run_start + r], layer, key.data());
                    pack_recall_fp16(key.data(), dirty_pack.data() + r * kw, kw);
                }
                checked(cudaMemcpyAsync(layer_means_dev + run_start * kw, dirty_pack.data(),
                                        run_len * kw * sizeof(half), cudaMemcpyHostToDevice, w.stream));
                // Commit cached token counts only after pack and H2D enqueue succeed.
                for (size_t r = 0; r < run_len; ++r) {
                    cached_tok[run_start + r] = dirty_toks[r];
                }
            }
        } else {
            for(size_t j=0;j<blocks;++j) {
                keys.mean_k(enabled_bids[j],layer,key.data());
                pack_recall_fp16(key.data(),host_means.data()+j*kw,kw);
            }
            checked(cudaMemcpyAsync(w.means.data,host_means.data(),blocks*kw*sizeof(half),cudaMemcpyHostToDevice,w.stream));
            layer_means_dev = static_cast<half*>(w.means.data);
        }
        for(uint32_t first=0;first<q.layer_rows[layer];first+=batch) {
            const auto rows=std::min(batch,q.layer_rows[layer]-first);
            const auto* base=q.layer_data ? q.layer_data[layer] : q.data+size_t(layer)*q.rows*qw;
            if(!base) throw std::invalid_argument("page softmax CUDA missing active layer storage");
            const auto* input=base+size_t(first)*qw;
            pack_recall_fp16(input,host_query.data(),size_t(rows)*qw);
            checked(cudaMemcpyAsync(w.queries.data,host_query.data(),size_t(rows)*qw*sizeof(half),cudaMemcpyHostToDevice,w.stream));
            const int distributions=int(rows*q.query_heads);
            page_logits<<<dim3(unsigned((blocks+3)/4),unsigned(distributions)),128,0,w.stream>>>(
                static_cast<half*>(w.queries.data),layer_means_dev,
                static_cast<float*>(w.logits.data),int(blocks),int(q.query_heads),int(q.kv_heads),int(q.head_dim),q.attention_scale > 0 ? q.attention_scale : 1.f/std::sqrt(float(q.head_dim)));
            normalize_pages<<<distributions,128,0,w.stream>>>(static_cast<float*>(w.logits.data),static_cast<float*>(w.norms.data),int(blocks));
            if (row_peaks) {
                accumulate_query_channels<<<unsigned((blocks+127)/128),128,0,w.stream>>>(
                    static_cast<float*>(w.logits.data),static_cast<float*>(w.norms.data),
                    static_cast<float*>(w.output.data),int(blocks),int(rows),int(q.query_heads),
                    1.f/(active*q.query_heads));
                checked(cudaGetLastError());
                checked(cudaMemcpyAsync(scores.data(),w.logits.data,blocks*sizeof(float),cudaMemcpyDeviceToHost,w.stream));
                if (scores_d2h) *scores_d2h+=blocks*sizeof(float);
            } else if (aggregation == GqaScoreAggregation::Mean) {
                accumulate_pages<<<unsigned((blocks+127)/128),128,0,w.stream>>>(static_cast<float*>(w.logits.data),
                    static_cast<float*>(w.norms.data),static_cast<float*>(w.output.data),int(blocks),distributions,1.f/(active*q.query_heads));
            } else {
                const int groups=int(rows*q.kv_heads),group=int(q.query_heads/q.kv_heads);
                collapse_gqa_max<<<groups,128,0,w.stream>>>(static_cast<float*>(w.logits.data),
                    static_cast<float*>(w.norms.data),int(blocks),group);
                accumulate_gqa_max<<<unsigned((blocks+127)/128),128,0,w.stream>>>(static_cast<float*>(w.logits.data),
                    static_cast<float*>(w.norms.data),static_cast<float*>(w.output.data),int(blocks),groups,group,1.f/(active*q.kv_heads));
            }
            checked(cudaGetLastError());
            // Staging arrays are reused only after their asynchronous reads finish.
            checked(cudaStreamSynchronize(w.stream));
            if (row_peaks) {
                for (size_t j=0;j<blocks;++j)
                    layer_peak[j]=first ? std::max(layer_peak[j],scores[j]) : scores[j];
            }
        }
        if (row_peaks) {
            for (size_t j=0;j<blocks;++j)
                (*row_peaks)[enabled[j]]+=double(layer_peak[j])/active;
        }
    }
    checked(cudaMemcpyAsync(scores.data(),w.output.data,blocks*sizeof(float),cudaMemcpyDeviceToHost,w.stream));
    checked(cudaStreamSynchronize(w.stream));
    for(size_t j=0;j<blocks;++j) result[enabled[j]]=scores[j];
    return result;
}

std::vector<double> PageSoftmaxCuda::score_current_layer(const RawKvStore& keys,
    NativeCurrentLayerQuery q, const QueryScoreFrame& frame, void* producer_stream) {
    validate_native_layer_query(q);
    const auto n = frame.starts.size();
    const auto block_tokens = keys.config().block_tokens;
    if (q.layer >= keys.config().n_layer || !block_tokens ||
        uint64_t(q.kv_heads)*q.head_dim != keys.config().n_embd_k ||
        frame.counts.size()!=n || frame.score_mask.size()!=n || frame.transport_mask.size()!=n ||
        uintptr_t(q.data)>UINTPTR_MAX-q.bytes)
        throw std::invalid_argument("native CUDA Query or score frame geometry mismatch");
    std::vector<size_t> enabled;
    for (size_t i=0;i<n;++i) {
        const auto start=frame.starts[i],count=uint64_t(frame.counts[i]);
        if (!count || count>block_tokens || start%block_tokens || start>frame.accepted_through ||
            count>frame.accepted_through-start || start/block_tokens>UINT32_MAX ||
            keys.mean_k_tokens(uint32_t(start/block_tokens),q.layer)!=count)
            throw std::invalid_argument("native CUDA target-layer Mean-K coverage differs from frozen frame");
        if (frame.score_mask[i]) enabled.push_back(i);
    }
    if (enabled.size()>INT_MAX || q.query_heads>INT_MAX || q.head_dim>INT_MAX ||
        uint64_t(q.query_heads)*std::min(q.rows,impl_->max_batch)>INT_MAX)
        throw std::length_error("native CUDA Query exceeds launch addressing");
    const size_t blocks=enabled.size(),kw=size_t(q.kv_heads)*q.head_dim,qw=size_t(q.query_heads)*q.head_dim;
    if (qw>SIZE_MAX/sizeof(half)/impl_->max_batch || kw>SIZE_MAX/sizeof(half) ||
        (blocks && blocks>logits_limit/sizeof(float)/q.query_heads))
        throw std::length_error("native CUDA Query exceeds planned logits range");
    auto& w=*impl_; DeviceBinding binding(w.device);
    auto stream=static_cast<cudaStream_t>(producer_stream);
    // Reject captured streams before any device operation that could
    // invalidate capture. Callers can still end their graph normally.
    cudaStreamCaptureStatus capture=cudaStreamCaptureStatusNone;
    checked(cudaStreamIsCapturing(stream,&capture));
    if (capture!=cudaStreamCaptureStatusNone)
        throw std::invalid_argument("native Query selection requires an eager CUDA boundary");
#if defined(KVMEM_CUDA_STREAM_EVENT_PROBE)
    // Older runtimes cannot query the stream device. Recording requires the
    // stream and the event created on the scorer device to share a context.
    const cudaError_t err=cudaEventRecord(w.probe,stream);
    if (err==cudaErrorInvalidResourceHandle) {
        (void)cudaGetLastError();
        throw std::invalid_argument("native Query stream does not match the scoring CUDA context");
    }
    checked(err);
#else
    int stream_device=-1;
#if defined(__HIP_PLATFORM_AMD__)
    checked(hipStreamGetDevice(stream,&stream_device));
#elif defined(KVMEM_CUDA_CHECK_STREAM_CONTEXT)
    // Opt-in for native owners of explicit streams. On older CUDA 12
    // drivers the runtime may export cudaStreamGetDevice but return
    // cudaErrorCallRequiresNewerDriver. Check both the actual context and
    // its bound device before touching any producer or scorer storage.
    CUcontext owner=nullptr,current=nullptr;
    if (!stream || cuStreamGetCtx(stream,&owner)!=CUDA_SUCCESS ||
        cuCtxGetCurrent(&current)!=CUDA_SUCCESS || !current || owner!=current ||
        cuCtxGetDevice(&stream_device)!=CUDA_SUCCESS)
        throw std::invalid_argument("native Query stream must belong to the current CUDA context");
#else
    checked(cudaStreamGetDevice(stream,&stream_device));
#endif
    if (stream_device!=w.device) throw std::invalid_argument("native Query stream belongs to a different device");
#endif
#if defined(__HIP_PLATFORM_AMD__)
    hipPointerAttribute_t attributes{};
    checked(hipPointerGetAttributes(&attributes,q.data));
    if (attributes.type!=hipMemoryTypeDevice || attributes.device!=w.device)
#else
    cudaPointerAttributes attributes{};
    checked(cudaPointerGetAttributes(&attributes,q.data));
    if (attributes.type!=cudaMemoryTypeDevice || attributes.device!=w.device)
#endif
        throw std::invalid_argument("native Query is not stored on its scoring CUDA device");
    // The same owner may use the legacy scorer between requests. Its private
    // stream must relinquish the workspace before the native stream borrows it.
    checked(cudaStreamSynchronize(w.stream));
    const auto batch=blocks ? uint32_t(std::min<size_t>(w.max_batch,
        logits_limit/(blocks*q.query_heads*sizeof(float)))) : w.max_batch;
    auto reserve_required = [&](Buffer& buf, size_t bytes) {
        if (buf.try_reserve_keep_old(bytes)) return;
        if (w.reservoir.data) {
            w.reservoir.release();
            w.reset_reservoir();
            if (buf.try_reserve_keep_old(bytes)) return;
        }
        if (buf.data && !buf.borrowed) {
            buf.release();
        }
        buf.reserve(bytes);
    };
    reserve_required(w.queries, size_t(batch)*qw*sizeof(half));
    reserve_required(w.norms, size_t(batch)*q.query_heads*2*sizeof(float));
    if (blocks) {
        reserve_required(w.means, blocks*kw*sizeof(half));
        reserve_required(w.logits, size_t(batch)*blocks*q.query_heads*sizeof(float));
        reserve_required(w.output, blocks*sizeof(float));
    }
    for (const auto* buffer:{&w.queries,&w.means,&w.logits,&w.norms,&w.output}) {
        const auto base=uintptr_t(buffer->data),input=uintptr_t(q.data);
        if (buffer->data && input<base+buffer->capacity && base<input+q.bytes)
            throw std::invalid_argument("native Query aliases the scorer workspace");
    }
    std::vector<double> result(n,0);
    std::vector<uint16_t> host_means(blocks*kw);
    std::vector<float> key(kw),scores(blocks);
    StreamDrain drain{stream}; // before host staging is released, including errors
    if (blocks) {
        for (size_t j=0;j<blocks;++j) {
            keys.mean_k(uint32_t(frame.starts[enabled[j]]/block_tokens),q.layer,key.data());
            pack_recall_fp16(key.data(),host_means.data()+j*kw,kw);
        }
        checked(cudaMemcpyAsync(w.means.data,host_means.data(),blocks*kw*sizeof(half),cudaMemcpyHostToDevice,stream));
        checked(cudaMemsetAsync(w.output.data,0,blocks*sizeof(float),stream));
    }
    for (uint32_t first=0;first<q.rows;) {
        const auto rows=std::min(batch,q.rows-first);
        // Norms are not live until after packing: use their first word as an
        // operand error flag, and read it before the normalizer overwrites it.
        checked(cudaMemsetAsync(w.norms.data,0,sizeof(unsigned),stream));
        const auto count=size_t(rows)*qw;
        if ((count+255)/256>UINT32_MAX) throw std::length_error("native Query pack launch exceeds grid range");
        pack_current_query<<<unsigned((count+255)/256),256,0,stream>>>(
            static_cast<const unsigned char*>(q.data)+size_t(first)*q.row_stride,
            static_cast<half*>(w.queries.data),static_cast<unsigned*>(w.norms.data),
            rows,q.query_heads,q.head_dim,q.row_stride,q.head_stride,q.dimension_stride,q.scalar,blocks!=0);
        checked(cudaGetLastError());
        unsigned invalid=0;
        checked(cudaMemcpyAsync(&invalid,w.norms.data,sizeof(invalid),cudaMemcpyDeviceToHost,stream));
        checked(cudaStreamSynchronize(stream));
        if (invalid) throw std::invalid_argument("native Query contains a nonfinite or overflowing FP16 operand");
        if (blocks) {
            const auto distributions=int(rows*q.query_heads);
            page_logits<<<dim3(unsigned((blocks+3)/4),unsigned(distributions)),128,0,stream>>>(
                static_cast<half*>(w.queries.data),static_cast<half*>(w.means.data),
                static_cast<float*>(w.logits.data),int(blocks),int(q.query_heads),int(q.kv_heads),int(q.head_dim),
                q.attention_scale>0?q.attention_scale:1.f/std::sqrt(float(q.head_dim)));
            normalize_pages<<<distributions,128,0,stream>>>(static_cast<float*>(w.logits.data),
                static_cast<float*>(w.norms.data),int(blocks));
            accumulate_pages<<<unsigned((blocks+127)/128),128,0,stream>>>(
                static_cast<float*>(w.logits.data),static_cast<float*>(w.norms.data),
                static_cast<float*>(w.output.data),int(blocks),distributions,1.f/q.query_heads);
            checked(cudaGetLastError());
        }
        first+=rows;
    }
    if (blocks) checked(cudaMemcpyAsync(scores.data(),w.output.data,blocks*sizeof(float),cudaMemcpyDeviceToHost,stream));
    checked(cudaStreamSynchronize(stream));
    drain.armed=false;
    for (size_t j=0;j<blocks;++j) result[enabled[j]]=scores[j];
    return result;
}
} // namespace kvmem
