// SPDX-License-Identifier: Apache-2.0
// Standalone deterministic parity test suite for EXL3 + NariQ HIP trellis kernels (ggml-trellis-hip)
// and end-to-end ggml-hip GGML_OP_TRELLIS graph execution on AMD RDNA3 / RDNA4 GPUs.
//
// Exit codes:
//   0  - All selected test groups passed
//   1  - One or more checks failed
//   77 - Skipped (no HIP GPU present, or GPU architecture lacks trellis WMMA/GEMV support: TQ_E_ARCH)
//
// Usage:
//   kvmem-exl3-hip-parity-test [--quick] [--filter T1[,T2,...]] [--help]

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif
#include <hip/hip_runtime_api.h>

#include "libtrellis.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// ---- CLI & Summary State -------------------------------------------------------------------------------------------

struct Options {
    bool quick = false;
    bool run_t1 = true;
    bool run_t2 = true;
    bool run_t3 = true;
    bool run_t4 = true;
    bool run_t5 = true;
};

struct GroupStats {
    const char * name = "";
    int cases = 0;
    double worst_max_abs = 0.0;
    double worst_rel_rmse = 0.0;
    double elapsed_ms = 0.0;
    bool ran = false;
    bool passed = false;

    void record(double max_abs, double rel_rmse = 0.0) {
        ++cases;
        if (max_abs > worst_max_abs) worst_max_abs = max_abs;
        if (rel_rmse > worst_rel_rmse) worst_rel_rmse = rel_rmse;
    }
};

struct ErrorMetrics {
    double max_abs = 0.0;
    double rmse = 0.0;
    double ref_rms = 0.0;
    double rel_rmse = 0.0;
    double worst_scaled = 0.0;  // max_i |got_i - ref_i| / max(|ref_i|, 1.0)
    size_t worst_idx = 0;
    double worst_got = 0.0;
    double worst_ref = 0.0;
};

static std::string fmt_err(const char * prefix, int rc) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s failed (rc=%d): %s", prefix, rc, tq_last_error());
    return std::string(buf);
}

static void require(bool cond, const std::string & msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

static void hip_check(hipError_t e, const char * what) {
    if (e != hipSuccess) {
        char buf[512];
        std::snprintf(buf, sizeof(buf), "%s: HIP error %d (%s)", what, static_cast<int>(e), hipGetErrorString(e));
        throw std::runtime_error(buf);
    }
}

static void tq_check(int rc, const char * what) {
    if (rc != 0) {
        throw std::runtime_error(fmt_err(what, rc));
    }
}

static const char * cb_name(int cb) {
    switch (cb) {
        case TQ_CB_NARIQ:      return "NARIQ";
        case TQ_CB_EXL3_MUL1:  return "EXL3_MUL1";
        case TQ_CB_EXL3_MCG:   return "EXL3_MCG";
        case TQ_CB_EXL3_3INST: return "EXL3_3INST";
        default:               return "UNKNOWN";
    }
}

static const char * bits_name(int bits) {
    switch (bits) {
        case 1:           return "1.0";
        case TQ_BITS_1_5: return "1.5";
        case 2:           return "2.0";
        case TQ_BITS_2_5: return "2.5";
        case 3:           return "3.0";
        case TQ_BITS_3_5: return "3.5";
        case 4:           return "4.0";
        case 5:           return "5.0";
        case 6:           return "6.0";
        case 7:           return "7.0";
        case 8:           return "8.0";
        default:          return "?";
    }
}

static const char * dtype_name(tq_dtype dt) {
    switch (dt) {
        case TQ_F32:  return "F32";
        case TQ_BF16: return "BF16";
        case TQ_F16:  return "F16";
        default:      return "?";
    }
}

static size_t dtype_bytes(tq_dtype dt) {
    return dt == TQ_F32 ? 4u : 2u;
}

static ggml_type bits_to_ggml_type(int bits) {
    switch (bits) {
        case 1:           return GGML_TYPE_TRL1;
        case TQ_BITS_1_5: return GGML_TYPE_TRL1_5;
        case 2:           return GGML_TYPE_TRL2;
        case TQ_BITS_2_5: return GGML_TYPE_TRL2_5;
        case 3:           return GGML_TYPE_TRL3;
        case TQ_BITS_3_5: return GGML_TYPE_TRL3_5;
        case 4:           return GGML_TYPE_TRL4;
        case 5:           return GGML_TYPE_TRL5;
        case 6:           return GGML_TYPE_TRL6;
        case 7:           return GGML_TYPE_TRL7;
        case 8:           return GGML_TYPE_TRL8;
        default:          throw std::runtime_error("invalid trellis bits for ggml_type");
    }
}

struct BitsCb {
    int bits;
    int cb;
};

static std::vector<BitsCb> all_valid_pairs() {
    std::vector<BitsCb> out;
    out.reserve(35);
    const int half_bits[] = { TQ_BITS_1_5, TQ_BITS_2_5, TQ_BITS_3_5 };
    for (int b : half_bits) {
        out.push_back({ b, TQ_CB_EXL3_MUL1 });
    }
    const int int_bits[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    const int cbs[] = { TQ_CB_NARIQ, TQ_CB_EXL3_MUL1, TQ_CB_EXL3_MCG, TQ_CB_EXL3_3INST };
    for (int b : int_bits) {
        for (int cb : cbs) {
            out.push_back({ b, cb });
        }
    }
    return out;  // 3 + 32 = 35 valid (bits, codebook) pairs
}

// ---- Deterministic PRNG (SplitMix64, platform-independent) ---------------------------------------------------------

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    uint32_t next_u32() {
        return static_cast<uint32_t>(next_u64());
    }

    float next_uniform(float lo, float hi) {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

// ---- Exact IEEE 754 FP16 & BF16 Bit Converters (RNE, matching host.cpp & GPU) --------------------------------------

static inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                --exp;
            }
            bits = sign | (exp << 23) | ((man & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static inline uint16_t f32_to_f16_rne(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t man  = bits & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (man ? ((man >> 13) | 1u) : 0u));
    }
    const int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = man | 0x800000u;
        const int shift = 14 - e;
        const uint32_t half = 1u << (shift - 1);
        const uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t q = m >> shift;
        if (rem > half || (rem == half && (q & 1u))) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    const uint32_t rem = man & 0x1FFFu;
    uint32_t q = man >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        ++q;
        if (q == 0x400u) return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e + 1) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | q);
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((bits + bias) >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// ---- RAII HIP Device Memory & Stream -------------------------------------------------------------------------------

struct HipStream {
    hipStream_t s = nullptr;
    HipStream() { hip_check(hipStreamCreate(&s), "hipStreamCreate"); }
    ~HipStream() { if (s) (void) hipStreamDestroy(s); }
    HipStream(const HipStream &) = delete;
    HipStream & operator=(const HipStream &) = delete;
    void sync() const { hip_check(hipStreamSynchronize(s), "hipStreamSynchronize"); }
    void * raw() const { return static_cast<void *>(s); }
};

struct HipBuf {
    void * ptr = nullptr;
    size_t bytes = 0;

    HipBuf() = default;
    explicit HipBuf(size_t n) { alloc(n); }
    ~HipBuf() { reset(); }
    HipBuf(const HipBuf &) = delete;
    HipBuf & operator=(const HipBuf &) = delete;
    HipBuf(HipBuf && o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
    HipBuf & operator=(HipBuf && o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            bytes = o.bytes;
            o.ptr = nullptr;
            o.bytes = 0;
        }
        return *this;
    }

    void reset() {
        if (ptr) {
            (void) hipFree(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }

    void alloc(size_t n) {
        const size_t need = n == 0 ? 16 : n;
        if (ptr && bytes >= need) return;
        reset();
        hip_check(hipMalloc(&ptr, need), "hipMalloc");
        bytes = need;
    }

    void upload(const void * src, size_t n) {
        alloc(n);
        if (n > 0) hip_check(hipMemcpy(ptr, src, n, hipMemcpyHostToDevice), "hipMemcpy H2D");
    }

    void download(void * dst, size_t n) const {
        if (n > 0) hip_check(hipMemcpy(dst, ptr, n, hipMemcpyDeviceToHost), "hipMemcpy D2H");
    }

    void memset_byte(int val, size_t n) {
        alloc(n);
        if (n > 0) hip_check(hipMemset(ptr, val, n), "hipMemset");
    }
};

struct HipWorkspace {
    HipBuf buf;
    size_t usable_bytes = 0;

    void * ensure(size_t need, bool poison = true) {
        const size_t alloc_n = need + 256;
        buf.alloc(alloc_n);
        usable_bytes = need;
        uintptr_t addr = reinterpret_cast<uintptr_t>(buf.ptr);
        addr = (addr + 255u) & ~static_cast<uintptr_t>(255u);
        void * aligned = reinterpret_cast<void *>(addr);
        if (poison && need > 0) {
            // Fill workspace with non-zero bytes to verify kernels do not rely on zero-initialized workspace.
            hip_check(hipMemset(aligned, 0xA5, need), "hipMemset workspace poison");
        }
        return aligned;
    }
};

// ---- Data Generators -----------------------------------------------------------------------------------------------

static std::vector<uint32_t> make_codes(Rng & rng, int bits, int K, int N) {
    const int hb = tq_half_bits(bits);
    require(hb > 0 && K % 16 == 0 && N % 16 == 0, "make_codes invalid dimensions");
    const size_t n_words = static_cast<size_t>(K / 16) * static_cast<size_t>(N / 16) * static_cast<size_t>(4 * hb);
    std::vector<uint32_t> codes(n_words);
    for (uint32_t & w : codes) w = rng.next_u32();
    return codes;
}

static std::vector<uint16_t> make_s16(Rng & rng, int K, int cb) {
    const int kt = K / 16;
    std::vector<uint16_t> s16(kt);
    // Keep NARIQ scales realistic (weights are in [-126, 126]) so FP16 outputs stay well below 65504.
    const float lo = (cb == TQ_CB_NARIQ) ? 0.015625f : 0.25f;
    const float hi = (cb == TQ_CB_NARIQ) ? 0.0625f   : 1.25f;
    for (int i = 0; i < kt; ++i) {
        float v = rng.next_uniform(lo, hi);
        if (rng.next_u32() & 1u) v = -v;
        s16[i] = f32_to_f16_rne(v);
    }
    return s16;
}

static std::vector<float> make_f32_vec(Rng & rng, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rng.next_uniform(lo, hi);
    return v;
}

static std::vector<float> make_side_vec(Rng & rng, int n) {
    std::vector<float> v(n);
    for (int i = 0; i < n; ++i) {
        float mag = rng.next_uniform(0.5f, 1.5f);
        v[i] = (rng.next_u32() & 1u) ? -mag : mag;
    }
    return v;
}

static std::vector<int32_t> make_perm(Rng & rng, int n) {
    std::vector<int32_t> p(n);
    for (int i = 0; i < n; ++i) p[i] = i;
    for (int i = n - 1; i > 0; --i) {
        const int j = static_cast<int>(rng.next_u32() % static_cast<uint32_t>(i + 1));
        std::swap(p[i], p[j]);
    }
    return p;
}

static std::vector<int32_t> make_gather(Rng & rng, int n, int src_len) {
    std::vector<int32_t> idx(n);
    for (int i = 0; i < n; ++i) {
        idx[i] = static_cast<int32_t>(rng.next_u32() % static_cast<uint32_t>(src_len));
    }
    return idx;
}

// Convert host float array (rows x K at stride x_stride) to packed device bytes in x_type,
// and simultaneously produce the exact dequantized FP64 values that the GPU actually consumes.
static void encode_input_matrix(const std::vector<float> & x_f32, int rows, int K, int64_t x_stride, tq_dtype x_type,
                                std::vector<uint8_t> & dev_bytes, std::vector<double> & x_ref_f64) {
    const size_t total_elems = static_cast<size_t>(rows) * static_cast<size_t>(x_stride);
    dev_bytes.assign(total_elems * dtype_bytes(x_type), 0x5Au);
    x_ref_f64.assign(static_cast<size_t>(rows) * static_cast<size_t>(K), 0.0);
    for (int t = 0; t < rows; ++t) {
        for (int k = 0; k < K; ++k) {
            const float v = x_f32[static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(k)];
            const size_t dst_idx = static_cast<size_t>(t) * static_cast<size_t>(x_stride) + static_cast<size_t>(k);
            if (x_type == TQ_F32) {
                std::memcpy(dev_bytes.data() + dst_idx * 4, &v, 4);
                x_ref_f64[static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(k)] = static_cast<double>(v);
            } else if (x_type == TQ_F16) {
                const uint16_t h = f32_to_f16_rne(v);
                std::memcpy(dev_bytes.data() + dst_idx * 2, &h, 2);
                x_ref_f64[static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(k)] = static_cast<double>(f16_to_f32(h));
            } else {
                const uint16_t b = f32_to_bf16_rne(v);
                std::memcpy(dev_bytes.data() + dst_idx * 2, &b, 2);
                x_ref_f64[static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(k)] = static_cast<double>(bf16_to_f32(b));
            }
        }
    }
}

static std::vector<double> decode_output_matrix(const std::vector<uint8_t> & dev_bytes, int rows, int N,
                                                int64_t out_stride, tq_dtype out_type) {
    std::vector<double> out(static_cast<size_t>(rows) * static_cast<size_t>(N), 0.0);
    for (int t = 0; t < rows; ++t) {
        for (int n = 0; n < N; ++n) {
            const size_t src_idx = static_cast<size_t>(t) * static_cast<size_t>(out_stride) + static_cast<size_t>(n);
            double v = 0.0;
            if (out_type == TQ_F32) {
                float f = 0.0f;
                std::memcpy(&f, dev_bytes.data() + src_idx * 4, 4);
                v = static_cast<double>(f);
            } else if (out_type == TQ_F16) {
                uint16_t h = 0;
                std::memcpy(&h, dev_bytes.data() + src_idx * 2, 2);
                v = static_cast<double>(f16_to_f32(h));
            } else {
                uint16_t b = 0;
                std::memcpy(&b, dev_bytes.data() + src_idx * 2, 2);
                v = static_cast<double>(bf16_to_f32(b));
            }
            out[static_cast<size_t>(t) * static_cast<size_t>(N) + static_cast<size_t>(n)] = v;
        }
    }
    return out;
}

static void check_padding_untouched(const std::vector<uint8_t> & dev_bytes, int rows, int N, int64_t out_stride,
                                    tq_dtype out_type, uint8_t sentinel, const char * ctx_label) {
    if (out_stride <= N) return;
    const size_t es = dtype_bytes(out_type);
    for (int t = 0; t < rows; ++t) {
        const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(out_stride) * es;
        for (int64_t n = N; n < out_stride; ++n) {
            for (size_t b = 0; b < es; ++b) {
                const uint8_t got = dev_bytes[row_off + static_cast<size_t>(n) * es + b];
                if (got != sentinel) {
                    char msg[256];
                    std::snprintf(msg, sizeof(msg), "%s: stride padding clobbered at row=%d col=%lld (got=0x%02x want=0x%02x)",
                                  ctx_label, t, static_cast<long long>(n), got, sentinel);
                    throw std::runtime_error(msg);
                }
            }
        }
    }
}

static ErrorMetrics compute_metrics(const std::vector<double> & got, const std::vector<double> & ref) {
    require(got.size() == ref.size() && !got.empty(), "compute_metrics size mismatch");
    ErrorMetrics m{};
    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            char msg[128];
            std::snprintf(msg, sizeof(msg), "non-finite output at index %zu (ref=%.6g)", i, ref[i]);
            throw std::runtime_error(msg);
        }
        const double d = std::abs(got[i] - ref[i]);
        const double scaled = d / std::max(std::abs(ref[i]), 1.0);
        sum_sq_err += d * d;
        sum_sq_ref += ref[i] * ref[i];
        if (d > m.max_abs) {
            m.max_abs = d;
            m.worst_idx = i;
            m.worst_got = got[i];
            m.worst_ref = ref[i];
        }
        if (scaled > m.worst_scaled) {
            m.worst_scaled = scaled;
        }
    }
    const double inv_n = 1.0 / static_cast<double>(got.size());
    m.rmse = std::sqrt(sum_sq_err * inv_n);
    m.ref_rms = std::sqrt(sum_sq_ref * inv_n);
    m.rel_rmse = m.rmse / std::max(m.ref_rms, 1e-6);
    return m;
}

static void check_gemv_gemm_accuracy(const ErrorMetrics & m, tq_dtype out_type, const std::string & label) {
    if (out_type == TQ_F32) {
        const double max_lim = 3e-3 * m.ref_rms + 1e-4;
        if (m.max_abs > max_lim || m.rel_rmse >= 1e-3) {
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                          "%s (F32) accuracy fail: max_abs=%.6g (lim=%.6g), rel_rmse=%.6g (lim=1e-3), ref_rms=%.6g, "
                          "worst[%zu]: got=%.6g ref=%.6g",
                          label.c_str(), m.max_abs, max_lim, m.rel_rmse, m.ref_rms, m.worst_idx, m.worst_got, m.worst_ref);
            throw std::runtime_error(buf);
        }
    } else if (out_type == TQ_F16) {
        // Per-element bound: |got - ref| <= 6e-3 * max(|ref|, 1.0) + 1e-3
        // Equivalent: worst_scaled <= 6e-3 + 1e-3 / 1.0 -> check exact per-element bound in worst_scaled or below.
        // We check exact elementwise bound via helper below when out_type != TQ_F32; keep extra guard here.
        if (m.worst_scaled > 7e-3) {
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                          "%s (F16) accuracy fail: worst_scaled=%.6g, max_abs=%.6g, worst[%zu]: got=%.6g ref=%.6g",
                          label.c_str(), m.worst_scaled, m.max_abs, m.worst_idx, m.worst_got, m.worst_ref);
            throw std::runtime_error(buf);
        }
    } else {
        if (m.worst_scaled > 3e-2) {
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                          "%s (BF16) accuracy fail: worst_scaled=%.6g, max_abs=%.6g, worst[%zu]: got=%.6g ref=%.6g",
                          label.c_str(), m.worst_scaled, m.max_abs, m.worst_idx, m.worst_got, m.worst_ref);
            throw std::runtime_error(buf);
        }
    }
}

static void check_gemv_gemm_elementwise(const std::vector<double> & got, const std::vector<double> & ref,
                                        const ErrorMetrics & m, tq_dtype out_type, const std::string & label) {
    require(got.size() == ref.size(), label + ": size mismatch");
    if (out_type == TQ_F32) {
        check_gemv_gemm_accuracy(m, TQ_F32, label);
        return;
    }
    const double rel_tol  = (out_type == TQ_F16) ? 6e-3 : 2e-2;
    const double abs_tol  = (out_type == TQ_F16) ? 1e-3 : 1e-2;
    const double rmse_lim = (out_type == TQ_F16) ? 2e-3 : 1e-2;
    if (m.rel_rmse >= rmse_lim) {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "%s (%s) rel_rmse fail: rel_rmse=%.6g (lim=%.6g), max_abs=%.6g, ref_rms=%.6g",
                      label.c_str(), out_type == TQ_F16 ? "F16" : "BF16", m.rel_rmse, rmse_lim, m.max_abs, m.ref_rms);
        throw std::runtime_error(buf);
    }
    // Accumulation/input-quantization error scales with ref_rms (as in F32), plus output dtype rounding (~ULP(|ref|)).
    const double rms_term = 3e-3 * m.ref_rms;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            throw std::runtime_error(label + ": non-finite output at index " + std::to_string(i));
        }
        const double d = std::abs(got[i] - ref[i]);
        const double lim = rms_term + rel_tol * std::max(std::abs(ref[i]), 1.0) + abs_tol;
        if (d > lim) {
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                          "%s elementwise fail at [%zu]: got=%.8g ref=%.8g diff=%.6g lim=%.6g (ref_rms=%.6g)",
                          label.c_str(), i, got[i], ref[i], d, lim, m.ref_rms);
            throw std::runtime_error(buf);
        }
    }
}

static void check_elementwise_accuracy(const std::vector<double> & got, const std::vector<double> & ref,
                                       double rel_tol, double abs_tol, const std::string & label) {
    require(got.size() == ref.size(), label + ": size mismatch");
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            throw std::runtime_error(label + ": non-finite output at index " + std::to_string(i));
        }
        const double d = std::abs(got[i] - ref[i]);
        const double lim = rel_tol * std::max(std::abs(ref[i]), 1.0) + abs_tol;
        if (d > lim) {
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                          "%s elementwise fail at [%zu]: got=%.8g ref=%.8g diff=%.6g lim=%.6g",
                          label.c_str(), i, got[i], ref[i], d, lim);
            throw std::runtime_error(buf);
        }
    }
}

// ---- FP64 Mathematical Oracles (FWHT, Paley H_m, hadfull, linear product) ------------------------------------------

static void fwht_f64(double * v, int n, int block) {
    const double inv_sqrt = 1.0 / std::sqrt(static_cast<double>(block));
    for (int b0 = 0; b0 < n; b0 += block) {
        double * u = v + b0;
        for (int h = 1; h < block; h *= 2) {
            for (int i = 0; i < block; i += 2 * h) {
                for (int j = i; j < i + h; ++j) {
                    const double a = u[j];
                    const double b = u[j + h];
                    u[j]     = a + b;
                    u[j + h] = a - b;
                }
            }
        }
        for (int i = 0; i < block; ++i) u[i] *= inv_sqrt;
    }
}

struct PaleyHost {
    std::vector<int> h;
    int m = 0;
};

static int paley_chi(int d, int q) {
    d = ((d % q) + q) % q;
    if (d == 0) return 0;
    for (int i = 1; i < q; ++i) {
        if ((i * i) % q == d) return 1;
    }
    return -1;
}

static PaleyHost make_paley(int m) {
    PaleyHost p;
    p.m = m;
    p.h.resize(static_cast<size_t>(m) * static_cast<size_t>(m));
    const int q = m - 1;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            const int s = (i == 0) ? (j > 0 ? 1 : 0) : (j == 0 ? -1 : paley_chi(j - i, q));
            p.h[static_cast<size_t>(i) * static_cast<size_t>(m) + static_cast<size_t>(j)] = s + (i == j ? 1 : 0);
        }
    }
    return p;
}

static int hadfull_m_host(int len) {
    for (int m : { 1, 12, 20, 68 }) {
        if (len >= m && len % m == 0) {
            const int run = len / m;
            if (run > 0 && (run & (run - 1)) == 0) return m;
        }
    }
    return 0;
}

static void hadfull_ref_f64(const std::vector<float> & x, int64_t x_stride, std::vector<double> & y,
                            int rows, int n, const int * parts, int nparts, int shards, int inverse,
                            const float * pre, const float * post) {
    static const PaleyHost h12 = make_paley(12);
    static const PaleyHost h20 = make_paley(20);
    static const PaleyHost h68 = make_paley(68);

    const int np = (parts != nullptr) ? nparts : 1;
    std::vector<int> p_start(np), p_shard(np), p_cum(np + 1);
    int start = 0, cum = 0;
    for (int i = 0; i < np; ++i) {
        const int sz = (parts != nullptr) ? parts[i] : n;
        p_start[i] = start;
        p_shard[i] = sz / shards;
        p_cum[i] = cum;
        start += sz;
        cum += sz / shards;
    }
    p_cum[np] = cum;
    require(start == n, "hadfull_ref_f64 parts sum != n");

    auto stored = [&](int r, int l) -> int {
        int i = 0;
        while (i + 1 < np && l >= p_cum[i + 1]) ++i;
        return p_start[i] + r * p_shard[i] + (l - p_cum[i]);
    };

    const int len = n / shards;
    const int m = hadfull_m_host(len);
    require(m != 0, "hadfull_ref_f64 unsupported length");
    const int run = len / m;
    const double c_m = 1.0 / std::sqrt(static_cast<double>(m));
    const PaleyHost * hm = (m == 12) ? &h12 : (m == 20 ? &h20 : &h68);

    y.assign(static_cast<size_t>(rows) * static_cast<size_t>(n), 0.0);
    std::vector<double> a(len), b(len);

    for (int row = 0; row < rows; ++row) {
        const float * xr = x.data() + static_cast<size_t>(row) * static_cast<size_t>(x_stride);
        double * yr = y.data() + static_cast<size_t>(row) * static_cast<size_t>(n);
        for (int r = 0; r < shards; ++r) {
            for (int l = 0; l < len; ++l) {
                const int idx = stored(r, l);
                a[l] = pre ? static_cast<double>(xr[idx]) * static_cast<double>(pre[idx]) : static_cast<double>(xr[idx]);
            }
            const double * res = a.data();
            if (m == 1) {
                fwht_f64(a.data(), len, len);
            } else if (!inverse) {
                fwht_f64(a.data(), len, run);
                for (int oa = 0; oa < m; ++oa) {
                    for (int j = 0; j < run; ++j) {
                        double acc = 0.0;
                        for (int ib = 0; ib < m; ++ib) {
                            const int s = hm->h[static_cast<size_t>(oa) * static_cast<size_t>(m) + static_cast<size_t>(ib)];
                            acc += (s > 0 ? a[static_cast<size_t>(ib) * run + j] : -a[static_cast<size_t>(ib) * run + j]);
                        }
                        b[static_cast<size_t>(oa) * run + j] = acc * c_m;
                    }
                }
                res = b.data();
            } else {
                for (int oa = 0; oa < m; ++oa) {
                    for (int j = 0; j < run; ++j) {
                        double acc = 0.0;
                        for (int ib = 0; ib < m; ++ib) {
                            const int s = hm->h[static_cast<size_t>(ib) * static_cast<size_t>(m) + static_cast<size_t>(oa)];
                            acc += (s > 0 ? a[static_cast<size_t>(ib) * run + j] : -a[static_cast<size_t>(ib) * run + j]);
                        }
                        b[static_cast<size_t>(oa) * run + j] = acc * c_m;
                    }
                }
                fwht_f64(b.data(), len, run);
                res = b.data();
            }
            for (int l = 0; l < len; ++l) {
                const int idx = stored(r, l);
                yr[idx] = post ? res[l] * static_cast<double>(post[idx]) : res[l];
            }
        }
    }
}

static std::vector<double> linear_ref_f64(const std::vector<float> & W_f32, int K, int N,
                                          const std::vector<double> & x_f64, int rows,
                                          const float * pre, const float * post, int flags) {
    std::vector<double> out(static_cast<size_t>(rows) * static_cast<size_t>(N), 0.0);
    std::vector<double> xrot(K);
    std::vector<double> yrow(N);
    for (int t = 0; t < rows; ++t) {
        const double * xt = x_f64.data() + static_cast<size_t>(t) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
            xrot[k] = pre ? xt[k] * static_cast<double>(pre[k]) : xt[k];
        }
        if (flags & TQ_HAD128_IN) {
            fwht_f64(xrot.data(), K, 128);
        }
        for (int n = 0; n < N; ++n) {
            const float * wn = W_f32.data() + static_cast<size_t>(n) * static_cast<size_t>(K);
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(wn[k]) * xrot[k];
            }
            yrow[n] = acc;
        }
        if (flags & TQ_HAD128_OUT) {
            fwht_f64(yrow.data(), N, 128);
        }
        double * yt = out.data() + static_cast<size_t>(t) * static_cast<size_t>(N);
        for (int n = 0; n < N; ++n) {
            yt[n] = post ? yrow[n] * static_cast<double>(post[n]) : yrow[n];
        }
    }
    return out;
}

// ====================================================================================================================
// T1: tq_decode + tq_repack (0 ULP exactness across all 35 valid (bits, codebook) pairs + negative checks)
// ====================================================================================================================

static GroupStats run_t1(const Options & opt, HipStream & stream) {
    const auto t0 = std::chrono::steady_clock::now();
    GroupStats st;
    st.name = "T1 (tq_decode + tq_repack 0-ULP)";
    st.ran = true;

    Rng rng(0x54315F45584C3301ULL);
    const int K = 256;
    const int N = 64;
    const int kt = K / 16;
    const int nt = N / 16;

    HipBuf d_codes_exl3, d_codes_rows, d_codes_rt, d_s16, d_out;

    // 1. Negative checks: odd half-bits with non-MUL1 codebooks must return TQ_E_ARG on both device & host.
    {
        auto dummy_codes = make_codes(rng, TQ_BITS_2_5, K, N);
        d_codes_exl3.upload(dummy_codes.data(), dummy_codes.size() * sizeof(uint32_t));
        d_out.alloc(static_cast<size_t>(K) * N * sizeof(float));
        std::vector<float> host_out(static_cast<size_t>(K) * N);

        for (int b : { TQ_BITS_1_5, TQ_BITS_2_5, TQ_BITS_3_5 }) {
            for (int bad_cb : { TQ_CB_NARIQ, TQ_CB_EXL3_MCG, TQ_CB_EXL3_3INST }) {
                tq_matrix m = tq_matrix_exl3(d_codes_exl3.ptr, b, K, N, nullptr);
                m.codebook = bad_cb;
                const int rc_dev = tq_decode(&m, TQ_W, 0, N, d_out.ptr, TQ_F32, K, stream.raw());
                require(rc_dev == TQ_E_ARG,
                        std::string("T1 negative check: expected TQ_E_ARG for device tq_decode bits=") +
                        bits_name(b) + " cb=" + cb_name(bad_cb) + ", got " + std::to_string(rc_dev));
                const int rc_host = tq_decode_host_cb(dummy_codes.data(), b, K, N, nt, 1, nullptr,
                                                      TQ_INT8_MULT, bad_cb, TQ_W, 0, N, host_out.data(), K);
                require(rc_host == TQ_E_ARG,
                        std::string("T1 negative check: expected TQ_E_ARG for tq_decode_host_cb bits=") +
                        bits_name(b) + " cb=" + cb_name(bad_cb) + ", got " + std::to_string(rc_host));
                st.record(0.0);
            }
        }
        // Invalid codebook ID
        tq_matrix m_bad = tq_matrix_exl3(d_codes_exl3.ptr, 4, K, N, nullptr);
        m_bad.codebook = 99;
        require(tq_decode(&m_bad, TQ_W, 0, N, d_out.ptr, TQ_F32, K, stream.raw()) == TQ_E_ARG,
                "T1 negative check: invalid codebook=99 did not return TQ_E_ARG");
        st.record(0.0);
    }

    // 2. Exhaustive 0-ULP sweep over all 35 valid (bits, codebook) pairs
    const auto pairs = all_valid_pairs();
    std::vector<float> ref_f32;
    std::vector<uint8_t> ref_bytes, got_bytes;

    for (size_t pi = 0; pi < pairs.size(); ++pi) {
        const int bits = pairs[pi].bits;
        const int cb   = pairs[pi].cb;
        auto h_codes_exl3 = make_codes(rng, bits, K, N);
        auto h_s16 = make_s16(rng, K, cb);
        const size_t code_bytes = h_codes_exl3.size() * sizeof(uint32_t);

        d_codes_exl3.upload(h_codes_exl3.data(), code_bytes);
        d_s16.upload(h_s16.data(), h_s16.size() * sizeof(uint16_t));
        d_codes_rows.alloc(code_bytes);
        d_codes_rt.alloc(code_bytes);

        // Repack EXL3 (sk=nt, sn=1) -> rows (sk=1, sn=kt) and roundtrip rows -> EXL3
        tq_check(tq_repack(d_codes_exl3.ptr, nt, 1, d_codes_rows.ptr, 1, kt, bits, K, N, stream.raw()), "tq_repack exl3->rows");
        tq_check(tq_repack(d_codes_rows.ptr, 1, kt, d_codes_rt.ptr, nt, 1, bits, K, N, stream.raw()), "tq_repack rows->exl3");
        stream.sync();

        std::vector<uint32_t> h_codes_rt(h_codes_exl3.size());
        d_codes_rt.download(h_codes_rt.data(), code_bytes);
        require(std::memcmp(h_codes_exl3.data(), h_codes_rt.data(), code_bytes) == 0,
                std::string("T1 tq_repack roundtrip mismatch for bits=") + bits_name(bits));
        st.record(0.0);

        std::vector<uint32_t> h_codes_rows(h_codes_exl3.size());
        d_codes_rows.download(h_codes_rows.data(), code_bytes);

        // Build subcases: both layouts, both TQ_W/TQ_V, s16 non-null & null, all 3 out_types, aligned & strided ld
        struct DecodeCfg {
            bool rows_layout;
            int what;
            bool use_s16;
            tq_dtype out_type;
            int n0;
            int n_rows;
            int64_t ld;
        };
        std::vector<DecodeCfg> cfgs;
        if (opt.quick) {
            // Still cover every (bits, cb) across all 3 out_types, both layouts, TQ_W/TQ_V, s16 on/off, n0>0 & strided ld
            cfgs.push_back({ false, TQ_W, true,  TQ_F32,  0,  N,      K });
            cfgs.push_back({ true,  TQ_W, true,  TQ_F16,  16, N - 16, K + 32 });
            cfgs.push_back({ true,  TQ_V, false, TQ_BF16, 16, N - 16, K + 20 });  // exercises non-16B-aligned ld (vec=0)
            cfgs.push_back({ false, TQ_W, false, TQ_F32,  16, N - 16, K + 4 });
        } else {
            for (bool rows_layout : { false, true }) {
                for (int what : { TQ_W, TQ_V }) {
                    for (bool use_s16 : { true, false }) {
                        if (what == TQ_V && use_s16) continue;  // TQ_V ignores s16; still test non-null s16 on first pair
                        for (tq_dtype ot : { TQ_F32, TQ_F16, TQ_BF16 }) {
                            const bool strided = (rows_layout != (what == TQ_V));
                            const int n0 = strided ? 16 : 0;
                            const int nr = strided ? (N - 16) : N;
                            const int64_t ld = strided ? (ot == TQ_F32 ? K + 32 : K + 20) : K;
                            cfgs.push_back({ rows_layout, what, use_s16, ot, n0, nr, ld });
                        }
                    }
                }
            }
            // Explicit TQ_V with non-null s16 check (must ignore s16)
            cfgs.push_back({ false, TQ_V, true, TQ_F32, 0, N, K });
        }

        for (const auto & c : cfgs) {
            tq_matrix m = c.rows_layout
                ? tq_matrix_rows(d_codes_rows.ptr, bits, K, N, c.use_s16 ? d_s16.ptr : nullptr)
                : tq_matrix_exl3(d_codes_exl3.ptr, bits, K, N, c.use_s16 ? d_s16.ptr : nullptr);
            m.codebook = cb;

            const size_t es = dtype_bytes(c.out_type);
            const size_t out_elems = static_cast<size_t>(c.n_rows) * static_cast<size_t>(c.ld);
            const size_t out_bytes = out_elems * es;
            d_out.memset_byte(0x5A, out_bytes);

            tq_check(tq_decode(&m, c.what, c.n0, c.n_rows, d_out.ptr, c.out_type, c.ld, stream.raw()), "tq_decode");
            stream.sync();

            got_bytes.resize(out_bytes);
            d_out.download(got_bytes.data(), out_bytes);

            // Compute exact host reference with tq_decode_host_cb
            ref_f32.assign(out_elems, 0.0f);
            const void * h_codes_ptr = c.rows_layout ? static_cast<const void *>(h_codes_rows.data())
                                                     : static_cast<const void *>(h_codes_exl3.data());
            const int64_t sk = c.rows_layout ? 1 : nt;
            const int64_t sn = c.rows_layout ? kt : 1;
            tq_check(tq_decode_host_cb(h_codes_ptr, bits, K, N, sk, sn,
                                       c.use_s16 ? h_s16.data() : nullptr, TQ_INT8_MULT, cb,
                                       c.what, c.n0, c.n_rows, ref_f32.data(), c.ld),
                     "tq_decode_host_cb");

            // Check padding untouched and active [0..K) bit-exact (memcmp == 0)
            check_padding_untouched(got_bytes, c.n_rows, K, c.ld, c.out_type, 0x5Au, "T1 tq_decode");

            ref_bytes.assign(static_cast<size_t>(K) * es, 0);
            for (int r = 0; r < c.n_rows; ++r) {
                const size_t row_off_elems = static_cast<size_t>(r) * static_cast<size_t>(c.ld);
                for (int k = 0; k < K; ++k) {
                    const float fv = ref_f32[row_off_elems + static_cast<size_t>(k)];
                    if (c.out_type == TQ_F32) {
                        std::memcpy(ref_bytes.data() + static_cast<size_t>(k) * 4, &fv, 4);
                    } else if (c.out_type == TQ_F16) {
                        const uint16_t h = f32_to_f16_rne(fv);
                        std::memcpy(ref_bytes.data() + static_cast<size_t>(k) * 2, &h, 2);
                    } else {
                        const uint16_t b = f32_to_bf16_rne(fv);
                        std::memcpy(ref_bytes.data() + static_cast<size_t>(k) * 2, &b, 2);
                    }
                }
                const uint8_t * got_row = got_bytes.data() + row_off_elems * es;
                if (std::memcmp(got_row, ref_bytes.data(), static_cast<size_t>(K) * es) != 0) {
                    // Find exact mismatching column for diagnostics
                    for (int k = 0; k < K; ++k) {
                        if (std::memcmp(got_row + static_cast<size_t>(k) * es,
                                        ref_bytes.data() + static_cast<size_t>(k) * es, es) != 0) {
                            uint32_t gbits = 0, rbits = 0;
                            std::memcpy(&gbits, got_row + static_cast<size_t>(k) * es, es);
                            std::memcpy(&rbits, ref_bytes.data() + static_cast<size_t>(k) * es, es);
                            char msg[512];
                            std::snprintf(msg, sizeof(msg),
                                          "T1 0-ULP mismatch: bits=%s cb=%s layout=%s what=%s s16=%d out=%s n0=%d ld=%lld "
                                          "at (row=%d,k=%d): got=0x%0*x ref=0x%0*x (ref_f32=%.9g)",
                                          bits_name(bits), cb_name(cb), c.rows_layout ? "rows" : "exl3",
                                          c.what == TQ_W ? "TQ_W" : "TQ_V", c.use_s16 ? 1 : 0, dtype_name(c.out_type),
                                          c.n0, static_cast<long long>(c.ld), r, k,
                                          static_cast<int>(es * 2), gbits, static_cast<int>(es * 2), rbits,
                                          ref_f32[row_off_elems + static_cast<size_t>(k)]);
                            throw std::runtime_error(msg);
                        }
                    }
                }
            }
            st.record(0.0);
        }
    }

    st.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st.passed = true;
    return st;
}

// ====================================================================================================================
// T2: tq_gemv & tq_gemm vs FP64 Reference (all 35 pairs, rows 1..128, split-K, non-128 N, flags, dtypes, determinism)
// ====================================================================================================================

static GroupStats run_t2(const Options & opt, HipStream & stream) {
    const auto t0 = std::chrono::steady_clock::now();
    GroupStats st;
    st.name = "T2 (tq_gemv + tq_gemm vs FP64)";
    st.ran = true;

    Rng rng(0x54325F45584C3302ULL);
    HipBuf d_codes, d_s16, d_x, d_out, d_pre, d_post;
    HipWorkspace ws;

    auto run_one = [&](const char * tag, bool use_gemm, int bits, int cb, bool rows_layout,
                       int K, int N, int rows, int64_t x_stride, int64_t out_stride,
                       tq_dtype x_type, tq_dtype out_type,
                       bool use_s16, bool use_pre, bool use_post, int flags,
                       bool check_determinism = false) {
        auto h_codes = make_codes(rng, bits, K, N);
        auto h_s16   = make_s16(rng, K, cb);
        auto h_pre   = make_side_vec(rng, K);
        auto h_post  = make_side_vec(rng, N);
        auto h_x_f32 = make_f32_vec(rng, static_cast<size_t>(rows) * K, -0.75f, 0.75f);

        // Decode ground-truth W^ on host via tq_decode_host_cb
        std::vector<float> W_f32(static_cast<size_t>(N) * K);
        const int64_t sk = rows_layout ? 1 : (N / 16);
        const int64_t sn = rows_layout ? (K / 16) : 1;
        tq_check(tq_decode_host_cb(h_codes.data(), bits, K, N, sk, sn,
                                   use_s16 ? h_s16.data() : nullptr, TQ_INT8_MULT, cb,
                                   TQ_W, 0, N, W_f32.data(), K),
                 "T2 tq_decode_host_cb");

        std::vector<uint8_t> h_x_bytes;
        std::vector<double> x_ref_f64;
        encode_input_matrix(h_x_f32, rows, K, x_stride, x_type, h_x_bytes, x_ref_f64);

        const std::vector<double> ref = linear_ref_f64(
            W_f32, K, N, x_ref_f64, rows,
            use_pre ? h_pre.data() : nullptr,
            use_post ? h_post.data() : nullptr,
            flags);

        d_codes.upload(h_codes.data(), h_codes.size() * sizeof(uint32_t));
        if (use_s16) d_s16.upload(h_s16.data(), h_s16.size() * sizeof(uint16_t));
        if (use_pre) d_pre.upload(h_pre.data(), h_pre.size() * sizeof(float));
        if (use_post) d_post.upload(h_post.data(), h_post.size() * sizeof(float));
        d_x.upload(h_x_bytes.data(), h_x_bytes.size());

        tq_matrix m = rows_layout
            ? tq_matrix_rows(d_codes.ptr, bits, K, N, use_s16 ? d_s16.ptr : nullptr)
            : tq_matrix_exl3(d_codes.ptr, bits, K, N, use_s16 ? d_s16.ptr : nullptr);
        m.codebook = cb;

        const size_t wsb = use_gemm ? tq_gemm_workspace_bytes(K, N, rows)
                                    : tq_gemv_workspace_bytes(K, N, rows);
        require(wsb > 0, std::string(tag) + ": workspace_bytes returned 0");
        void * ws_ptr = ws.ensure(wsb, /*poison=*/true);

        const size_t out_bytes = static_cast<size_t>(rows) * static_cast<size_t>(out_stride) * dtype_bytes(out_type);
        d_out.memset_byte(0x5A, out_bytes);

        auto invoke = [&](void * wptr) {
            if (use_gemm) {
                tq_check(tq_gemm(&m, d_x.ptr, x_type, x_stride, rows, d_out.ptr, out_type, out_stride,
                                 use_pre ? static_cast<const float *>(d_pre.ptr) : nullptr,
                                 use_post ? static_cast<const float *>(d_post.ptr) : nullptr,
                                 flags, wptr, wsb, stream.raw()),
                         "tq_gemm");
            } else {
                tq_check(tq_gemv(&m, d_x.ptr, x_type, x_stride, rows, d_out.ptr, out_type, out_stride,
                                 use_pre ? static_cast<const float *>(d_pre.ptr) : nullptr,
                                 use_post ? static_cast<const float *>(d_post.ptr) : nullptr,
                                 flags, wptr, wsb, stream.raw()),
                         "tq_gemv");
            }
            stream.sync();
        };

        invoke(ws_ptr);

        std::vector<uint8_t> got_bytes(out_bytes);
        d_out.download(got_bytes.data(), out_bytes);

        char label[256];
        std::snprintf(label, sizeof(label), "%s[%s bits=%s cb=%s %s K=%d N=%d R=%d %s->%s f=%d]",
                      tag, use_gemm ? "gemm" : "gemv", bits_name(bits), cb_name(cb),
                      rows_layout ? "rows" : "exl3", K, N, rows,
                      dtype_name(x_type), dtype_name(out_type), flags);

        check_padding_untouched(got_bytes, rows, N, out_stride, out_type, 0x5Au, label);
        const std::vector<double> got = decode_output_matrix(got_bytes, rows, N, out_stride, out_type);
        const ErrorMetrics em = compute_metrics(got, ref);
        check_gemv_gemm_elementwise(got, ref, em, out_type, label);
        st.record(em.max_abs, em.rel_rmse);

        if (check_determinism) {
            // Re-poison workspace and re-run; verify bit-identical output bytes.
            void * ws_ptr2 = ws.ensure(wsb, /*poison=*/true);
            d_out.memset_byte(0x5A, out_bytes);
            invoke(ws_ptr2);
            std::vector<uint8_t> got_bytes2(out_bytes);
            d_out.download(got_bytes2.data(), out_bytes);
            require(std::memcmp(got_bytes.data(), got_bytes2.data(), out_bytes) == 0,
                    std::string(label) + ": non-deterministic output across repeated runs");
            st.record(0.0);
        }
    };

    // 1. Negative API contract checks: TQ_E_WORKSPACE and TQ_HAD128_OUT on N % 128 != 0
    {
        auto h_codes = make_codes(rng, 4, 256, 80);
        d_codes.upload(h_codes.data(), h_codes.size() * sizeof(uint32_t));
        d_x.alloc(256 * sizeof(float));
        d_out.alloc(80 * sizeof(float));
        tq_matrix m80 = tq_matrix_rows(d_codes.ptr, 4, 256, 80, nullptr);
        m80.codebook = TQ_CB_EXL3_MUL1;

        const size_t wsb_v = tq_gemv_workspace_bytes(256, 80, 1);
        void * wptr = ws.ensure(wsb_v, true);
        require(tq_gemv(&m80, d_x.ptr, TQ_F32, 256, 1, d_out.ptr, TQ_F32, 80, nullptr, nullptr,
                        TQ_HAD128_OUT, wptr, wsb_v, stream.raw()) == TQ_E_ARG,
                "T2 negative check: tq_gemv TQ_HAD128_OUT with N=80 must return TQ_E_ARG");
        require(tq_gemv(&m80, d_x.ptr, TQ_F32, 256, 1, d_out.ptr, TQ_F32, 80, nullptr, nullptr,
                        0, wptr, wsb_v - 1, stream.raw()) == TQ_E_WORKSPACE,
                "T2 negative check: tq_gemv undersized workspace must return TQ_E_WORKSPACE");

        const size_t wsb_m = tq_gemm_workspace_bytes(256, 80, 16);
        void * wptr_m = ws.ensure(wsb_m, true);
        require(tq_gemm(&m80, d_x.ptr, TQ_F32, 256, 16, d_out.ptr, TQ_F32, 80, nullptr, nullptr,
                        TQ_HAD128_OUT, wptr_m, wsb_m, stream.raw()) == TQ_E_ARG,
                "T2 negative check: tq_gemm TQ_HAD128_OUT with N=80 must return TQ_E_ARG");
        require(tq_gemm(&m80, d_x.ptr, TQ_F32, 256, 16, d_out.ptr, TQ_F32, 80, nullptr, nullptr,
                        0, wptr_m, wsb_m - 1, stream.raw()) == TQ_E_WORKSPACE,
                "T2 negative check: tq_gemm undersized workspace must return TQ_E_WORKSPACE");
        st.record(0.0);
    }

    // 2. Full 35-pair sweep across rows = {1, 4, 8, 32, 64, 128}
    //    rows 1,4 -> v_dot2; rows 8,32 -> WMMA RG=1,2; rows 64 -> WMMA gridDim.z=2; rows 128 -> tq_gemm (TT=64)
    const auto pairs = all_valid_pairs();
    const int K_sweep = 256;
    const int N_sweep = 256;
    const int sweep_rows[] = { 1, 4, 8, 32, 64, 128 };
    for (size_t pi = 0; pi < pairs.size(); ++pi) {
        const int bits = pairs[pi].bits;
        const int cb   = pairs[pi].cb;
        const bool rows_layout = (pi & 1u) == 0;
        const int flags = static_cast<int>(pi & 3u);  // covers 0, OUT, IN, IN|OUT across all pairs
        for (int r : sweep_rows) {
            const bool use_gemm = (r > 64);
            run_one("sweep35", use_gemm, bits, cb, rows_layout,
                    K_sweep, N_sweep, r, K_sweep, N_sweep,
                    TQ_F32, TQ_F32, true, true, true, flags);
        }
        // Also exercise tq_gemm at small rows (TT=32 path) on every pair
        if (!opt.quick || (pi % 3 == 0)) {
            const int gemm_r = (pi & 1u) ? 32 : 8;
            run_one("sweep35_gemm", true, bits, cb, !rows_layout,
                    K_sweep, N_sweep, gemm_r, K_sweep, N_sweep,
                    TQ_F32, TQ_F32, true, true, true, TQ_HAD128_IN | TQ_HAD128_OUT);
        }
    }

    // 3. Exhaustive flags x dtypes x strided x (pre/post/s16 null) sweep on representative bitrates & codebooks
    const std::vector<BitsCb> rep_pairs = {
        { TQ_BITS_1_5, TQ_CB_EXL3_MUL1  },
        { TQ_BITS_2_5, TQ_CB_EXL3_MUL1  },
        { TQ_BITS_3_5, TQ_CB_EXL3_MUL1  },
        { 4,           TQ_CB_EXL3_MCG   },
        { 3,           TQ_CB_EXL3_3INST },
        { 4,           TQ_CB_NARIQ      },
        { 8,           TQ_CB_EXL3_MUL1  },
    };
    const int all_flags[] = { 0, TQ_HAD128_IN, TQ_HAD128_OUT, TQ_HAD128_IN | TQ_HAD128_OUT };
    const tq_dtype all_dtypes[] = { TQ_F32, TQ_F16, TQ_BF16 };
    for (size_t i = 0; i < rep_pairs.size(); ++i) {
        const auto & p = rep_pairs[i];
        // All 4 flag combos on both tq_gemv (rows=1, 16) and tq_gemm (rows=1, 64) with strided x/out
        for (int f : all_flags) {
            run_one("flags_gemv_r1",  false, p.bits, p.cb, true,  256, 256, 1,  256 + 64, 256 + 32,
                    TQ_F32, TQ_F32, true, true, true, f);
            run_one("flags_gemv_r16", false, p.bits, p.cb, false, 256, 256, 16, 256 + 64, 256 + 32,
                    TQ_F32, TQ_F32, true, true, true, f);
            if (!opt.quick || f == (TQ_HAD128_IN | TQ_HAD128_OUT) || f == 0) {
                run_one("flags_gemm_r1",  true, p.bits, p.cb, true,  256, 256, 1,  256 + 64, 256 + 32,
                        TQ_F32, TQ_F32, true, true, true, f);
                run_one("flags_gemm_r64", true, p.bits, p.cb, false, 256, 256, 64, 256 + 64, 256 + 32,
                        TQ_F32, TQ_F32, true, true, true, f);
            }
        }
        // All 3 dtypes (F32, F16, BF16) + null s16/pre/post variants
        for (tq_dtype dt : all_dtypes) {
            const bool null_sides = (dt == TQ_F16);
            run_one("dtype_gemv", false, p.bits, p.cb, true, 256, 256, 4, 256 + 64, 256 + 32,
                    dt, dt, !null_sides, !null_sides, !null_sides, TQ_HAD128_IN | TQ_HAD128_OUT);
            run_one("dtype_gemv_wmma", false, p.bits, p.cb, false, 256, 256, 32, 256 + 64, 256 + 32,
                    dt, dt, true, true, true, TQ_HAD128_IN | TQ_HAD128_OUT);
            run_one("dtype_gemm", true, p.bits, p.cb, true, 256, 256, 48, 256 + 64, 256 + 32,
                    dt, dt, !null_sides, true, !null_sides, TQ_HAD128_IN | TQ_HAD128_OUT);
        }
    }

    // 4. Split-K stress test (K=4096, N=48 -> small N forces multi-split reduction) + determinism check
    const std::vector<BitsCb> splitk_pairs = opt.quick
        ? std::vector<BitsCb>{ { TQ_BITS_2_5, TQ_CB_EXL3_MUL1 }, { 4, TQ_CB_EXL3_MCG }, { 8, TQ_CB_EXL3_MUL1 } }
        : std::vector<BitsCb>{ { TQ_BITS_2_5, TQ_CB_EXL3_MUL1 }, { 4, TQ_CB_EXL3_MCG },
                               { 6, TQ_CB_NARIQ }, { 8, TQ_CB_EXL3_MUL1 } };
    for (const auto & p : splitk_pairs) {
        for (int r : { 1, 4, 16, 48, 64 }) {
            run_one("splitk_gemv", false, p.bits, p.cb, true, 4096, 48, r, 4096 + 64, 48 + 16,
                    TQ_F32, TQ_F32, true, true, true, TQ_HAD128_IN, /*check_determinism=*/(r == 1 || r == 64));
        }
        for (int r : { 1, 32, 64, 96 }) {
            run_one("splitk_gemm", true, p.bits, p.cb, true, 4096, 48, r, 4096 + 64, 48 + 16,
                    TQ_F32, TQ_F32, true, true, true, TQ_HAD128_IN, /*check_determinism=*/(r == 96));
        }
    }

    // 5. Non-128-multiple N (N=80 and N=192 -> N%128==64, mirroring Glimmer 1.5 lm_head N=202048)
    for (int N_non128 : { 80, 192 }) {
        for (const auto & p : { BitsCb{ TQ_BITS_3_5, TQ_CB_EXL3_MUL1 }, BitsCb{ 6, TQ_CB_EXL3_MUL1 }, BitsCb{ 4, TQ_CB_EXL3_MCG } }) {
            for (int r : { 1, 4, 16, 48, 64 }) {
                run_one("non128_gemv", false, p.bits, p.cb, true, 512, N_non128, r, 512 + 32, N_non128 + 16,
                        TQ_F32, TQ_F32, true, true, true, TQ_HAD128_IN);
            }
            for (int r : { 8, 64, 128 }) {
                run_one("non128_gemm", true, p.bits, p.cb, false, 512, N_non128, r, 512 + 32, N_non128 + 16,
                        TQ_F32, TQ_F32, true, true, true, TQ_HAD128_IN);
            }
        }
    }

    st.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st.passed = true;
    return st;
}

// ====================================================================================================================
// T3: Rotations & Fused RHT (tq_rht, tq_rht_gather, tq_rht_rows, tq_hadfull, tq_gemv_rht)
// ====================================================================================================================

static GroupStats run_t3(const Options & opt, HipStream & stream) {
    const auto t0 = std::chrono::steady_clock::now();
    GroupStats st;
    st.name = "T3 (tq_rht / gather / rows / hadfull / gemv_rht)";
    st.ran = true;

    Rng rng(0x54335F45584C3303ULL);
    HipBuf d_x, d_y, d_pre, d_post, d_idx, d_codes, d_s16, d_out1, d_out2, d_xrot;
    HipWorkspace ws;

    // 3a. tq_rht: block in {16, 128, 256, 1024, 4096, 16384}, out-of-place (strided) & in-place, rows in {1, 7}
    for (int block : { 16, 128, 256, 1024, 4096, 16384 }) {
        const int n = (block == 16384) ? 16384 : std::max(2 * block, 512);
        const std::vector<int> row_list = (block == 16384 && opt.quick) ? std::vector<int>{ 1, 3 } : std::vector<int>{ 1, 7 };
        for (int rows : row_list) {
            for (bool inplace : { false, true }) {
                for (bool use_sides : { true, false }) {
                    if (opt.quick && inplace && !use_sides && block != 16384) continue;
                    const int64_t xs = inplace ? (n + 16) : (n + 32);
                    const int64_t ys = inplace ? xs : (n + 48);

                    std::vector<float> h_x(static_cast<size_t>(rows) * xs, 0.0f);
                    for (int r = 0; r < rows; ++r) {
                        for (int k = 0; k < n; ++k) {
                            h_x[static_cast<size_t>(r) * xs + k] = rng.next_uniform(-2.0f, 2.0f);
                        }
                    }
                    auto h_pre  = make_side_vec(rng, n);
                    auto h_post = make_side_vec(rng, n);

                    d_x.upload(h_x.data(), h_x.size() * sizeof(float));
                    if (use_sides) {
                        d_pre.upload(h_pre.data(), h_pre.size() * sizeof(float));
                        d_post.upload(h_post.data(), h_post.size() * sizeof(float));
                    }
                    float * y_ptr = nullptr;
                    if (inplace) {
                        y_ptr = static_cast<float *>(d_x.ptr);
                    } else {
                        d_y.memset_byte(0x5A, static_cast<size_t>(rows) * ys * sizeof(float));
                        y_ptr = static_cast<float *>(d_y.ptr);
                    }

                    tq_check(tq_rht(static_cast<const float *>(d_x.ptr), xs, y_ptr, ys, rows, n, block,
                                    use_sides ? static_cast<const float *>(d_pre.ptr) : nullptr,
                                    use_sides ? static_cast<const float *>(d_post.ptr) : nullptr,
                                    stream.raw()),
                             "tq_rht");
                    stream.sync();

                    std::vector<float> h_y(static_cast<size_t>(rows) * ys);
                    if (inplace) d_x.download(h_y.data(), h_y.size() * sizeof(float));
                    else         d_y.download(h_y.data(), h_y.size() * sizeof(float));

                    // FP64 reference
                    std::vector<double> got(static_cast<size_t>(rows) * n), ref(static_cast<size_t>(rows) * n);
                    for (int r = 0; r < rows; ++r) {
                        double * rr = ref.data() + static_cast<size_t>(r) * n;
                        for (int k = 0; k < n; ++k) {
                            double v = static_cast<double>(h_x[static_cast<size_t>(r) * xs + k]);
                            if (use_sides) v *= static_cast<double>(h_pre[k]);
                            rr[k] = v;
                        }
                        fwht_f64(rr, n, block);
                        for (int k = 0; k < n; ++k) {
                            if (use_sides) rr[k] *= static_cast<double>(h_post[k]);
                            got[static_cast<size_t>(r) * n + k] = static_cast<double>(h_y[static_cast<size_t>(r) * ys + k]);
                        }
                    }

                    char label[160];
                    std::snprintf(label, sizeof(label), "T3a tq_rht[block=%d n=%d rows=%d %s sides=%d]",
                                  block, n, rows, inplace ? "inplace" : "oop", use_sides ? 1 : 0);
                    check_elementwise_accuracy(got, ref, 5e-6, 5e-6, label);
                    const ErrorMetrics em = compute_metrics(got, ref);
                    st.record(em.max_abs, em.rel_rmse);
                }
            }
        }
    }

    // 3b. tq_rht_gather: block in {256, 1024, 4096} vs separate gather + tq_rht AND FP64
    for (int block : { 256, 1024, 4096 }) {
        const int n = (block == 4096) ? 4096 : 2 * block;
        const int src_len = n + 128;
        for (bool use_pre : { true, false }) {
            auto h_src = make_f32_vec(rng, src_len, -2.0f, 2.0f);
            auto h_idx = make_gather(rng, n, src_len);
            auto h_pre = make_side_vec(rng, n);

            // Build explicitly gathered input for separate tq_rht comparison
            std::vector<float> h_gathered(n);
            for (int i = 0; i < n; ++i) h_gathered[i] = h_src[h_idx[i]];

            d_x.upload(h_src.data(), h_src.size() * sizeof(float));
            d_idx.upload(h_idx.data(), h_idx.size() * sizeof(int32_t));
            if (use_pre) d_pre.upload(h_pre.data(), h_pre.size() * sizeof(float));
            d_out1.alloc(static_cast<size_t>(n) * sizeof(float));
            d_out2.alloc(static_cast<size_t>(n) * sizeof(float));
            d_y.upload(h_gathered.data(), h_gathered.size() * sizeof(float));

            tq_check(tq_rht_gather(static_cast<const float *>(d_x.ptr),
                                   static_cast<const int32_t *>(d_idx.ptr),
                                   static_cast<float *>(d_out1.ptr), n, block,
                                   use_pre ? static_cast<const float *>(d_pre.ptr) : nullptr,
                                   stream.raw()),
                     "tq_rht_gather");
            tq_check(tq_rht(static_cast<const float *>(d_y.ptr), n,
                            static_cast<float *>(d_out2.ptr), n, 1, n, block,
                            use_pre ? static_cast<const float *>(d_pre.ptr) : nullptr, nullptr,
                            stream.raw()),
                     "tq_rht separate ref");
            stream.sync();

            std::vector<float> got_f(n), ref_sep_f(n);
            d_out1.download(got_f.data(), n * sizeof(float));
            d_out2.download(ref_sep_f.data(), n * sizeof(float));

            std::vector<double> got_d(n), sep_d(n), fp64_d(n);
            for (int i = 0; i < n; ++i) {
                got_d[i] = static_cast<double>(got_f[i]);
                sep_d[i] = static_cast<double>(ref_sep_f[i]);
                fp64_d[i] = static_cast<double>(h_gathered[i]) * (use_pre ? static_cast<double>(h_pre[i]) : 1.0);
            }
            fwht_f64(fp64_d.data(), n, block);

            char label[128];
            std::snprintf(label, sizeof(label), "T3b tq_rht_gather[block=%d n=%d pre=%d]", block, n, use_pre ? 1 : 0);
            check_elementwise_accuracy(got_d, sep_d, 1e-6, 1e-6, std::string(label) + " vs tq_rht");
            check_elementwise_accuracy(got_d, fp64_d, 5e-6, 5e-6, std::string(label) + " vs FP64");
            st.record(compute_metrics(got_d, sep_d).max_abs);
        }
    }

    // 3c. tq_rht_rows: 5 varied-length vectors for block in {256, 1024, 4096} vs separate tq_rht
    for (int block : { 256, 1024, 4096 }) {
        const int nv = 5;
        const int mults[nv] = { 1, 2, 1, 3, 2 };
        int lens[nv];
        std::vector<std::vector<float>> h_in(nv), h_post(nv);
        std::vector<HipBuf> d_rows_batched(nv), d_rows_single(nv), d_posts(nv);
        float * y_ptrs[nv];
        const float * post_ptrs[nv];

        for (int i = 0; i < nv; ++i) {
            lens[i] = mults[i] * block;
            h_in[i] = make_f32_vec(rng, lens[i], -2.0f, 2.0f);
            h_post[i] = make_side_vec(rng, lens[i]);
            d_rows_batched[i].upload(h_in[i].data(), lens[i] * sizeof(float));
            d_rows_single[i].upload(h_in[i].data(), lens[i] * sizeof(float));
            y_ptrs[i] = static_cast<float *>(d_rows_batched[i].ptr);
            if (i == 2) {
                post_ptrs[i] = nullptr;  // mix null and non-null post pointers
            } else {
                d_posts[i].upload(h_post[i].data(), lens[i] * sizeof(float));
                post_ptrs[i] = static_cast<const float *>(d_posts[i].ptr);
            }
        }

        tq_check(tq_rht_rows(nv, y_ptrs, lens, post_ptrs, block, stream.raw()), "tq_rht_rows");
        for (int i = 0; i < nv; ++i) {
            tq_check(tq_rht(static_cast<const float *>(d_rows_single[i].ptr), lens[i],
                            static_cast<float *>(d_rows_single[i].ptr), lens[i],
                            1, lens[i], block, nullptr, post_ptrs[i], stream.raw()),
                     "tq_rht single ref");
        }
        stream.sync();

        for (int i = 0; i < nv; ++i) {
            std::vector<float> got_f(lens[i]), ref_f(lens[i]);
            d_rows_batched[i].download(got_f.data(), lens[i] * sizeof(float));
            d_rows_single[i].download(ref_f.data(), lens[i] * sizeof(float));
            std::vector<double> got_d(lens[i]), ref_d(lens[i]);
            for (int k = 0; k < lens[i]; ++k) {
                got_d[k] = static_cast<double>(got_f[k]);
                ref_d[k] = static_cast<double>(ref_f[k]);
            }
            char label[128];
            std::snprintf(label, sizeof(label), "T3c tq_rht_rows[block=%d vec=%d len=%d]", block, i, lens[i]);
            check_elementwise_accuracy(got_d, ref_d, 1e-6, 1e-6, label);
            st.record(compute_metrics(got_d, ref_d).max_abs);
        }
    }

    // 3d. tq_hadfull: all 4 Paley factors m in {1, 12, 20, 68} (L in {1024, 3072, 5120, 4352}),
    //     shards in {1, 2}, nparts in {1, 3}, inverse in {0, 1}, plus H_L^T(H_L x) == x orthogonality
    struct HfCase { int m; int L; };
    const HfCase hf_cases[] = { { 1, 1024 }, { 12, 3072 }, { 20, 5120 }, { 68, 4352 } };
    for (const auto & hc : hf_cases) {
        for (int shards : { 1, 2 }) {
            const int n = shards * hc.L;
            const int p0 = shards * (hc.L / 4);
            const int p1 = shards * (hc.L / 4);
            const int p2 = n - p0 - p1;
            const int parts3[3] = { p0, p1, p2 };

            for (int nparts : { 1, 3 }) {
                const int * parts_ptr = (nparts == 3) ? parts3 : nullptr;
                const int rows = (opt.quick && shards == 2) ? 1 : 3;
                const int64_t xs = n + 16;
                const int64_t ys = n + 32;

                std::vector<float> h_x(static_cast<size_t>(rows) * xs, 0.0f);
                for (int r = 0; r < rows; ++r) {
                    for (int k = 0; k < n; ++k) {
                        h_x[static_cast<size_t>(r) * xs + k] = rng.next_uniform(-2.0f, 2.0f);
                    }
                }
                auto h_pre  = make_side_vec(rng, n);
                auto h_post = make_side_vec(rng, n);

                for (int inv : { 0, 1 }) {
                    const bool inplace = (inv == 1 && nparts == 3);
                    const int64_t y_str = inplace ? xs : ys;

                    d_x.upload(h_x.data(), h_x.size() * sizeof(float));
                    d_pre.upload(h_pre.data(), h_pre.size() * sizeof(float));
                    d_post.upload(h_post.data(), h_post.size() * sizeof(float));
                    float * y_ptr = nullptr;
                    if (inplace) {
                        y_ptr = static_cast<float *>(d_x.ptr);
                    } else {
                        d_y.memset_byte(0x5A, static_cast<size_t>(rows) * y_str * sizeof(float));
                        y_ptr = static_cast<float *>(d_y.ptr);
                    }

                    tq_check(tq_hadfull(static_cast<const float *>(d_x.ptr), xs, y_ptr, y_str,
                                        rows, n, parts_ptr, nparts == 3 ? 3 : 0, shards, inv,
                                        static_cast<const float *>(d_pre.ptr),
                                        static_cast<const float *>(d_post.ptr), stream.raw()),
                             "tq_hadfull");
                    stream.sync();

                    std::vector<float> h_y(static_cast<size_t>(rows) * y_str);
                    if (inplace) d_x.download(h_y.data(), h_y.size() * sizeof(float));
                    else         d_y.download(h_y.data(), h_y.size() * sizeof(float));

                    std::vector<double> ref_d;
                    hadfull_ref_f64(h_x, xs, ref_d, rows, n, parts_ptr, nparts == 3 ? 3 : 0, shards, inv,
                                    h_pre.data(), h_post.data());

                    std::vector<double> got_d(static_cast<size_t>(rows) * n);
                    for (int r = 0; r < rows; ++r) {
                        for (int k = 0; k < n; ++k) {
                            got_d[static_cast<size_t>(r) * n + k] = static_cast<double>(h_y[static_cast<size_t>(r) * y_str + k]);
                        }
                    }

                    char label[160];
                    std::snprintf(label, sizeof(label), "T3d tq_hadfull[m=%d L=%d shards=%d nparts=%d inv=%d %s]",
                                  hc.m, hc.L, shards, nparts, inv, inplace ? "inplace" : "oop");
                    check_elementwise_accuracy(got_d, ref_d, 1e-5, 1e-5, label);
                    st.record(compute_metrics(got_d, ref_d).max_abs);
                }

                // Orthogonality check: H_L^T(H_L x) == x
                d_x.upload(h_x.data(), h_x.size() * sizeof(float));
                d_y.alloc(static_cast<size_t>(rows) * n * sizeof(float));
                d_out1.alloc(static_cast<size_t>(rows) * n * sizeof(float));
                tq_check(tq_hadfull(static_cast<const float *>(d_x.ptr), xs,
                                    static_cast<float *>(d_y.ptr), n,
                                    rows, n, parts_ptr, nparts == 3 ? 3 : 0, shards, 0, nullptr, nullptr, stream.raw()),
                         "tq_hadfull ortho fwd");
                tq_check(tq_hadfull(static_cast<const float *>(d_y.ptr), n,
                                    static_cast<float *>(d_out1.ptr), n,
                                    rows, n, parts_ptr, nparts == 3 ? 3 : 0, shards, 1, nullptr, nullptr, stream.raw()),
                         "tq_hadfull ortho inv");
                stream.sync();

                std::vector<float> h_rt(static_cast<size_t>(rows) * n);
                d_out1.download(h_rt.data(), h_rt.size() * sizeof(float));
                std::vector<double> rt_d(static_cast<size_t>(rows) * n), orig_d(static_cast<size_t>(rows) * n);
                for (int r = 0; r < rows; ++r) {
                    for (int k = 0; k < n; ++k) {
                        rt_d[static_cast<size_t>(r) * n + k]   = static_cast<double>(h_rt[static_cast<size_t>(r) * n + k]);
                        orig_d[static_cast<size_t>(r) * n + k] = static_cast<double>(h_x[static_cast<size_t>(r) * xs + k]);
                    }
                }
                char olabel[160];
                std::snprintf(olabel, sizeof(olabel), "T3d tq_hadfull ortho[m=%d L=%d shards=%d nparts=%d]",
                              hc.m, hc.L, shards, nparts);
                check_elementwise_accuracy(rt_d, orig_d, 1e-5, 1e-5, olabel);
                st.record(compute_metrics(rt_d, orig_d).max_abs);
            }
        }
    }

    // 3e. tq_gemv_rht: block in {256, 1024, 4096}, idx null & non-null vs tq_rht_gather/tq_rht + tq_gemv
    for (int block : { 256, 1024, 4096 }) {
        const int K = (block == 4096) ? 4096 : 2 * block;
        const int N = 256;
        const int src_len = K + 96;
        for (const auto & p : { BitsCb{ TQ_BITS_2_5, TQ_CB_EXL3_MUL1 }, BitsCb{ 4, TQ_CB_EXL3_MCG } }) {
            for (bool use_idx : { false, true }) {
                const int flags = use_idx ? TQ_HAD128_OUT : 0;
                auto h_codes = make_codes(rng, p.bits, K, N);
                auto h_s16   = make_s16(rng, K, p.cb);
                auto h_pre   = make_side_vec(rng, K);
                auto h_post  = make_side_vec(rng, N);
                auto h_x     = make_f32_vec(rng, use_idx ? src_len : K, -0.75f, 0.75f);
                auto h_idx   = make_gather(rng, K, src_len);

                d_codes.upload(h_codes.data(), h_codes.size() * sizeof(uint32_t));
                d_s16.upload(h_s16.data(), h_s16.size() * sizeof(uint16_t));
                d_pre.upload(h_pre.data(), h_pre.size() * sizeof(float));
                d_post.upload(h_post.data(), h_post.size() * sizeof(float));
                d_x.upload(h_x.data(), h_x.size() * sizeof(float));
                if (use_idx) d_idx.upload(h_idx.data(), h_idx.size() * sizeof(int32_t));

                tq_matrix m = tq_matrix_rows(d_codes.ptr, p.bits, K, N, d_s16.ptr);
                m.codebook = p.cb;

                const size_t wsb = tq_gemv_workspace_bytes(K, N, 1);
                void * wptr1 = ws.ensure(wsb, true);
                d_out1.alloc(N * sizeof(float));
                d_out2.alloc(N * sizeof(float));
                d_xrot.alloc(K * sizeof(float));

                tq_check(tq_gemv_rht(&m, static_cast<const float *>(d_x.ptr),
                                     use_idx ? static_cast<const int32_t *>(d_idx.ptr) : nullptr,
                                     block, static_cast<const float *>(d_pre.ptr),
                                     d_out1.ptr, TQ_F32, static_cast<const float *>(d_post.ptr),
                                     flags, wptr1, wsb, stream.raw()),
                         "tq_gemv_rht");
                stream.sync();

                // Separate reference: tq_rht_gather (or tq_rht) -> tq_gemv
                if (use_idx) {
                    tq_check(tq_rht_gather(static_cast<const float *>(d_x.ptr),
                                           static_cast<const int32_t *>(d_idx.ptr),
                                           static_cast<float *>(d_xrot.ptr), K, block,
                                           static_cast<const float *>(d_pre.ptr), stream.raw()),
                             "tq_rht_gather ref");
                } else {
                    tq_check(tq_rht(static_cast<const float *>(d_x.ptr), K,
                                    static_cast<float *>(d_xrot.ptr), K, 1, K, block,
                                    static_cast<const float *>(d_pre.ptr), nullptr, stream.raw()),
                             "tq_rht ref");
                }
                void * wptr2 = ws.ensure(wsb, true);
                tq_check(tq_gemv(&m, d_xrot.ptr, TQ_F32, K, 1, d_out2.ptr, TQ_F32, N,
                                 nullptr, static_cast<const float *>(d_post.ptr),
                                 flags, wptr2, wsb, stream.raw()),
                         "tq_gemv ref for gemv_rht");
                stream.sync();

                std::vector<float> got_f(N), sep_f(N);
                d_out1.download(got_f.data(), N * sizeof(float));
                d_out2.download(sep_f.data(), N * sizeof(float));
                std::vector<double> got_d(N), sep_d(N);
                for (int i = 0; i < N; ++i) {
                    got_d[i] = static_cast<double>(got_f[i]);
                    sep_d[i] = static_cast<double>(sep_f[i]);
                }

                char label[160];
                std::snprintf(label, sizeof(label), "T3e tq_gemv_rht[block=%d K=%d bits=%s cb=%s idx=%d flags=%d]",
                              block, K, bits_name(p.bits), cb_name(p.cb), use_idx ? 1 : 0, flags);
                check_elementwise_accuracy(got_d, sep_d, 1e-5, 1e-5, label);
                st.record(compute_metrics(got_d, sep_d).max_abs);
            }
        }
    }

    st.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st.passed = true;
    return st;
}

// ====================================================================================================================
// T4: tq_gemv_group (bit-identical memcmp == 0 vs per-member tq_gemv + FP64 check)
// ====================================================================================================================

static GroupStats run_t4(const Options & opt, HipStream & stream) {
    const auto t0 = std::chrono::steady_clock::now();
    GroupStats st;
    st.name = "T4 (tq_gemv_group bit-identical)";
    st.ran = true;

    Rng rng(0x54345F45584C3304ULL);
    HipBuf d_x;
    HipWorkspace ws_grp, ws_one;

    struct MemberSpec {
        int N;
        int bits;
        int cb;
        int flags;
        bool rows_layout;
        bool use_s16;
        bool use_pre;
        bool use_post;
    };

    auto run_group_case = [&](const char * tag, int K, const std::vector<MemberSpec> & specs,
                              const std::vector<int> & row_counts, tq_dtype x_type, tq_dtype out_type,
                              bool check_fp64) {
        const int n = static_cast<int>(specs.size());
        std::vector<std::vector<uint32_t>> h_codes(n);
        std::vector<std::vector<uint16_t>> h_s16(n);
        std::vector<std::vector<float>> h_pre(n), h_post(n), W_f32(n);
        std::vector<HipBuf> d_codes(n), d_s16(n), d_pre(n), d_post(n), d_out_grp(n), d_out_one(n);
        std::vector<tq_matrix> ms(n);
        std::vector<const float *> pre_ptrs(n), post_ptrs(n);
        std::vector<int> flags(n);
        std::vector<int64_t> out_strides(n);

        for (int i = 0; i < n; ++i) {
            const auto & sp = specs[i];
            h_codes[i] = make_codes(rng, sp.bits, K, sp.N);
            h_s16[i]   = make_s16(rng, K, sp.cb);
            h_pre[i]   = make_side_vec(rng, K);
            h_post[i]  = make_side_vec(rng, sp.N);
            d_codes[i].upload(h_codes[i].data(), h_codes[i].size() * sizeof(uint32_t));
            if (sp.use_s16) d_s16[i].upload(h_s16[i].data(), h_s16[i].size() * sizeof(uint16_t));
            if (sp.use_pre) d_pre[i].upload(h_pre[i].data(), h_pre[i].size() * sizeof(float));
            if (sp.use_post) d_post[i].upload(h_post[i].data(), h_post[i].size() * sizeof(float));

            ms[i] = sp.rows_layout
                ? tq_matrix_rows(d_codes[i].ptr, sp.bits, K, sp.N, sp.use_s16 ? d_s16[i].ptr : nullptr)
                : tq_matrix_exl3(d_codes[i].ptr, sp.bits, K, sp.N, sp.use_s16 ? d_s16[i].ptr : nullptr);
            ms[i].codebook = sp.cb;
            pre_ptrs[i]    = sp.use_pre  ? static_cast<const float *>(d_pre[i].ptr)  : nullptr;
            post_ptrs[i]   = sp.use_post ? static_cast<const float *>(d_post[i].ptr) : nullptr;
            flags[i]       = sp.flags;
            out_strides[i] = sp.N + 16 * (i + 1);

            if (check_fp64) {
                W_f32[i].resize(static_cast<size_t>(sp.N) * K);
                const int64_t sk = sp.rows_layout ? 1 : (sp.N / 16);
                const int64_t sn = sp.rows_layout ? (K / 16) : 1;
                tq_check(tq_decode_host_cb(h_codes[i].data(), sp.bits, K, sp.N, sk, sn,
                                           sp.use_s16 ? h_s16[i].data() : nullptr, TQ_INT8_MULT, sp.cb,
                                           TQ_W, 0, sp.N, W_f32[i].data(), K),
                         "T4 tq_decode_host_cb");
            }
        }

        const int64_t x_stride = K + 64;
        for (int rows : row_counts) {
            auto h_x_f32 = make_f32_vec(rng, static_cast<size_t>(rows) * K, -0.75f, 0.75f);
            std::vector<uint8_t> h_x_bytes;
            std::vector<double> x_ref_f64;
            encode_input_matrix(h_x_f32, rows, K, x_stride, x_type, h_x_bytes, x_ref_f64);
            d_x.upload(h_x_bytes.data(), h_x_bytes.size());

            std::vector<void *> out_grp_ptrs(n);
            const size_t es = dtype_bytes(out_type);
            for (int i = 0; i < n; ++i) {
                const size_t ob = static_cast<size_t>(rows) * static_cast<size_t>(out_strides[i]) * es;
                d_out_grp[i].memset_byte(0x5A, ob);
                d_out_one[i].memset_byte(0x5A, ob);
                out_grp_ptrs[i] = d_out_grp[i].ptr;
            }

            const size_t wsb_g = tq_gemv_group_workspace_bytes(n, ms.data(), rows);
            require(wsb_g > 0, std::string(tag) + ": tq_gemv_group_workspace_bytes returned 0");
            void * wptr_g = ws_grp.ensure(wsb_g, /*poison=*/true);

            tq_check(tq_gemv_group(n, ms.data(), d_x.ptr, x_type, x_stride, rows,
                                   out_grp_ptrs.data(), out_type, out_strides.data(),
                                   pre_ptrs.data(), post_ptrs.data(), flags.data(),
                                   wptr_g, wsb_g, stream.raw()),
                     "tq_gemv_group");
            stream.sync();

            // Run per-member tq_gemv independently and assert bit-identical output
            for (int i = 0; i < n; ++i) {
                const size_t wsb_i = tq_gemv_workspace_bytes(K, specs[i].N, rows);
                void * wptr_i = ws_one.ensure(wsb_i, /*poison=*/true);
                tq_check(tq_gemv(&ms[i], d_x.ptr, x_type, x_stride, rows,
                                 d_out_one[i].ptr, out_type, out_strides[i],
                                 pre_ptrs[i], post_ptrs[i], flags[i],
                                 wptr_i, wsb_i, stream.raw()),
                         "tq_gemv single for group comparison");
                stream.sync();

                const size_t ob = static_cast<size_t>(rows) * static_cast<size_t>(out_strides[i]) * es;
                std::vector<uint8_t> b_grp(ob), b_one(ob);
                d_out_grp[i].download(b_grp.data(), ob);
                d_out_one[i].download(b_one.data(), ob);

                char label[256];
                std::snprintf(label, sizeof(label), "%s[member=%d bits=%s cb=%s N=%d rows=%d %s->%s]",
                              tag, i, bits_name(specs[i].bits), cb_name(specs[i].cb), specs[i].N, rows,
                              dtype_name(x_type), dtype_name(out_type));

                check_padding_untouched(b_grp, rows, specs[i].N, out_strides[i], out_type, 0x5Au, label);
                if (std::memcmp(b_grp.data(), b_one.data(), ob) != 0) {
                    const auto g_d = decode_output_matrix(b_grp, rows, specs[i].N, out_strides[i], out_type);
                    const auto o_d = decode_output_matrix(b_one, rows, specs[i].N, out_strides[i], out_type);
                    const ErrorMetrics em = compute_metrics(g_d, o_d);
                    char msg[512];
                    std::snprintf(msg, sizeof(msg),
                                  "%s: group vs single NOT bit-identical! max_abs=%.6g worst[%zu]: grp=%.8g one=%.8g",
                                  label, em.max_abs, em.worst_idx, em.worst_got, em.worst_ref);
                    throw std::runtime_error(msg);
                }

                if (check_fp64) {
                    const auto got_d = decode_output_matrix(b_grp, rows, specs[i].N, out_strides[i], out_type);
                    const auto ref_d = linear_ref_f64(
                        W_f32[i], K, specs[i].N, x_ref_f64, rows,
                        specs[i].use_pre ? h_pre[i].data() : nullptr,
                        specs[i].use_post ? h_post[i].data() : nullptr,
                        specs[i].flags);
                    const ErrorMetrics em = compute_metrics(got_d, ref_d);
                    check_gemv_gemm_elementwise(got_d, ref_d, em, out_type, label);
                    st.record(em.max_abs, em.rel_rmse);
                } else {
                    st.record(0.0);
                }
            }
        }
    };

    // 4a. Spec 4-matrix mixed group (K=1024, N={128,256,384,512}, bits={4,25,4,3}, cb={MUL1,MUL1,MCG,NARIQ})
    const std::vector<MemberSpec> group4 = {
        { 128, 4,           TQ_CB_EXL3_MUL1, TQ_HAD128_IN | TQ_HAD128_OUT, true,  true,  true,  true  },
        { 256, TQ_BITS_2_5, TQ_CB_EXL3_MUL1, TQ_HAD128_IN,                 false, true,  true,  false },
        { 384, 4,           TQ_CB_EXL3_MCG,  TQ_HAD128_OUT,                true,  false, false, true  },
        { 512, 3,           TQ_CB_NARIQ,     0,                            true,  true,  true,  true  },
    };
    run_group_case("T4a_group4_f32", 1024, group4, { 1, 4, 16, 48 }, TQ_F32, TQ_F32, true);
    if (!opt.quick) {
        run_group_case("T4a_group4_f16", 1024, group4, { 1, 4, 16, 48 }, TQ_F16, TQ_F16, true);
    } else {
        run_group_case("T4a_group4_f16", 1024, group4, { 1, 16 }, TQ_F16, TQ_F16, true);
    }

    // 4b. Max-size 8-matrix group spanning all extended bitrates & codebooks
    const std::vector<MemberSpec> group8 = {
        { 128, TQ_BITS_1_5, TQ_CB_EXL3_MUL1,  TQ_HAD128_IN | TQ_HAD128_OUT, true,  true,  true,  true  },
        { 128, TQ_BITS_2_5, TQ_CB_EXL3_MUL1,  TQ_HAD128_IN,                 true,  true,  true,  true  },
        { 128, TQ_BITS_3_5, TQ_CB_EXL3_MUL1,  TQ_HAD128_OUT,                false, true,  true,  true  },
        { 128, 7,           TQ_CB_EXL3_MUL1,  0,                            true,  true,  false, true  },
        { 128, 8,           TQ_CB_EXL3_MUL1,  TQ_HAD128_IN | TQ_HAD128_OUT, true,  true,  true,  false },
        { 128, 2,           TQ_CB_EXL3_MCG,   TQ_HAD128_IN,                 false, false, true,  true  },
        { 128, 3,           TQ_CB_EXL3_3INST, TQ_HAD128_OUT,                true,  true,  true,  true  },
        { 128, 4,           TQ_CB_NARIQ,      TQ_HAD128_IN | TQ_HAD128_OUT, true,  true,  true,  true  },
    };
    run_group_case("T4b_group8_all", 512, group8, { 1, 16 }, TQ_F32, TQ_F32, false);

    st.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st.passed = true;
    return st;
}

// ====================================================================================================================
// T5: End-to-End ggml-hip Graph Smoke vs ggml-cpu Reference
//     (Single GGML_OP_TRELLIS, 2-op input group, and 4-op ggml_cuda_op_trellis_mlp_chain)
// ====================================================================================================================

struct TrellisLinearData {
    int K = 0;
    int N = 0;
    int bits = 0;
    int cb = 0;
    std::array<int32_t, 7> desc = {};
    std::vector<uint32_t> codes;  // output-tile-major (tq_matrix_rows)
    std::vector<uint16_t> s16;
    std::vector<float> pre;
    std::vector<float> post;
    std::vector<int32_t> pin;
    std::vector<int32_t> pout;
    bool has_pin = false;
    bool has_pout = false;
};

static TrellisLinearData make_ggml_linear(Rng & rng, int K, int N, int bits, int cb,
                                          int rows_kind, int rows_block, int cols_kind, int cols_block,
                                          bool has_pin, bool has_pout) {
    TrellisLinearData d;
    d.K = K;
    d.N = N;
    d.bits = bits;
    d.cb = cb;
    d.desc = { rows_kind | (cb << 8), rows_block, 1, cols_kind, cols_block, 1, 0 };
    d.codes = make_codes(rng, bits, K, N);
    d.s16   = make_s16(rng, K, cb);
    d.pre   = make_side_vec(rng, K);
    d.post  = make_side_vec(rng, N);
    d.has_pin  = has_pin;
    d.has_pout = has_pout;
    if (has_pin)  d.pin  = make_perm(rng, K);
    if (has_pout) d.pout = make_perm(rng, N);
    return d;
}

struct TrellisNodeBundle {
    ggml_tensor * w = nullptr;
    ggml_tensor * s16 = nullptr;
    ggml_tensor * pre = nullptr;
    ggml_tensor * post = nullptr;
    ggml_tensor * pin = nullptr;
    ggml_tensor * pout = nullptr;
    ggml_tensor * out = nullptr;
};

static TrellisNodeBundle add_trellis_node(ggml_context * ctx, ggml_tensor * x, const TrellisLinearData & d) {
    TrellisNodeBundle b;
    b.w    = ggml_new_tensor_2d(ctx, bits_to_ggml_type(d.bits), d.K, d.N);
    b.s16  = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, d.K / 16);
    b.pre  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d.K);
    b.post = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d.N);
    if (d.has_pin)  b.pin  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, d.K);
    if (d.has_pout) b.pout = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, d.N);
    b.out = ggml_trellis_mul_mat(ctx, b.w, x, b.s16, b.pre, b.post, b.pin, b.pout, d.desc.data(), 7);
    return b;
}

static void upload_trellis_node(const TrellisNodeBundle & b, const TrellisLinearData & d) {
    require(ggml_nbytes(b.w) == d.codes.size() * sizeof(uint32_t), "T5 ggml_nbytes(w) != codes size");
    ggml_backend_tensor_set(b.w, d.codes.data(), 0, ggml_nbytes(b.w));
    ggml_backend_tensor_set(b.s16, d.s16.data(), 0, ggml_nbytes(b.s16));
    ggml_backend_tensor_set(b.pre, d.pre.data(), 0, ggml_nbytes(b.pre));
    ggml_backend_tensor_set(b.post, d.post.data(), 0, ggml_nbytes(b.post));
    if (b.pin)  ggml_backend_tensor_set(b.pin, d.pin.data(), 0, ggml_nbytes(b.pin));
    if (b.pout) ggml_backend_tensor_set(b.pout, d.pout.data(), 0, ggml_nbytes(b.pout));
}

static GroupStats run_t5(const Options & opt) {
    const auto t0 = std::chrono::steady_clock::now();
    GroupStats st;
    st.name = "T5 (ggml-hip graph smoke vs ggml-cpu)";
    st.ran = true;

    ggml_backend_load_all();
    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_name("ROCm0");
    if (!gpu_dev) gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    require(gpu_dev != nullptr, "T5: no ggml GPU backend device found (ggml-hip not registered/loaded)");

    ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
    require(gpu != nullptr, "T5: failed to initialize ggml GPU backend");

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t cpu = cpu_dev ? ggml_backend_dev_init(cpu_dev, nullptr) : ggml_backend_cpu_init();
    require(cpu != nullptr, "T5: failed to initialize ggml CPU backend");
    ggml_backend_cpu_set_n_threads(cpu, 4);

    struct BackendGuard {
        ggml_backend_t g, c;
        ~BackendGuard() {
            if (g) ggml_backend_free(g);
            if (c) ggml_backend_free(c);
        }
    } guard{ gpu, cpu };

    std::printf("  [T5] GPU backend: %s (%s)\n", ggml_backend_name(gpu), ggml_backend_dev_description(gpu_dev));

    Rng rng(0x54355F45584C3305ULL);

    auto compare_gpu_vs_cpu = [&](const std::vector<float> & got_f, const std::vector<float> & ref_f,
                                  double max_rel_rms, double rel_rmse_lim, double abs_floor, const std::string & label) {
        require(got_f.size() == ref_f.size() && !got_f.empty(), label + ": output size mismatch");
        std::vector<double> got_d(got_f.size()), ref_d(ref_f.size());
        for (size_t i = 0; i < got_f.size(); ++i) {
            got_d[i] = static_cast<double>(got_f[i]);
            ref_d[i] = static_cast<double>(ref_f[i]);
        }
        const ErrorMetrics em = compute_metrics(got_d, ref_d);
        const double max_lim = max_rel_rms * em.ref_rms + abs_floor;
        if (em.max_abs > max_lim || em.rel_rmse >= rel_rmse_lim) {
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                          "%s GPU vs CPU fail: max_abs=%.6g (lim=%.6g), rel_rmse=%.6g (lim=%.6g), ref_rms=%.6g, "
                          "worst[%zu]: gpu=%.6g cpu=%.6g",
                          label.c_str(), em.max_abs, max_lim, em.rel_rmse, rel_rmse_lim, em.ref_rms,
                          em.worst_idx, em.worst_got, em.worst_ref);
            throw std::runtime_error(buf);
        }
        st.record(em.max_abs, em.rel_rmse);
    };

    // ---- T5a: Single GGML_OP_TRELLIS across GEMV, GEMM, tq_gemv_rht, hadfull, pin/pout ----
    struct SingleCase {
        const char * name;
        int K, N, T, bits, cb;
        int rows_kind, rows_block, cols_kind, cols_block;
        bool has_pin, has_pout;
    };
    std::vector<SingleCase> singles = {
        { "single_trl2_5_mul1_t1",   512, 256, 1,  TQ_BITS_2_5, TQ_CB_EXL3_MUL1,  1, 128, 1, 128, false, true  },
        { "single_trl2_5_mul1_t80",  512, 256, 80, TQ_BITS_2_5, TQ_CB_EXL3_MUL1,  1, 128, 1, 128, false, true  },
        { "single_trl4_mcg_rht256",  512, 256, 1,  4,           TQ_CB_EXL3_MCG,   1, 128, 1, 256, true,  false },
        { "single_trl7_nariq_hf",    512, 384, 4,  7,           TQ_CB_NARIQ,      2, 0,   1, 128, false, false },
        { "single_trl8_3inst_t16",   512, 256, 16, 8,           TQ_CB_EXL3_3INST, 1, 128, 1, 128, false, false },
    };
    if (opt.quick) singles.resize(4);

    for (const auto & sc : singles) {
        auto ld = make_ggml_linear(rng, sc.K, sc.N, sc.bits, sc.cb,
                                   sc.rows_kind, sc.rows_block, sc.cols_kind, sc.cols_block,
                                   sc.has_pin, sc.has_pout);
        auto h_x = make_f32_vec(rng, static_cast<size_t>(sc.K) * sc.T, -0.75f, 0.75f);

        auto eval_on = [&](ggml_backend_t backend) -> std::vector<float> {
            ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true });
            require(ctx != nullptr, "T5a ggml_init");
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, sc.K, sc.T);
            auto b = add_trellis_node(ctx, x, ld);
            require(ggml_backend_supports_op(backend, b.out),
                    std::string("T5a ") + sc.name + ": backend " + ggml_backend_name(backend) + " does not support GGML_OP_TRELLIS");
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, b.out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            require(buf != nullptr, "T5a ggml_backend_alloc_ctx_tensors");
            ggml_backend_tensor_set(x, h_x.data(), 0, ggml_nbytes(x));
            upload_trellis_node(b, ld);
            require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS,
                    std::string("T5a ") + sc.name + ": graph compute failed on " + ggml_backend_name(backend));
            std::vector<float> out(ggml_nelements(b.out));
            ggml_backend_tensor_get(b.out, out.data(), 0, ggml_nbytes(b.out));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };

        auto got_gpu = eval_on(gpu);
        auto ref_cpu = eval_on(cpu);
        compare_gpu_vs_cpu(got_gpu, ref_cpu, 3e-3, 1e-3, 1e-4, std::string("T5a[") + sc.name + "]");
    }

    // ---- T5b: 2-op input group (ggml_cuda_op_trellis_group) ----
    for (int T : { 1, 4, 16 }) {
        if (opt.quick && T == 4) continue;
        const int K = 512;
        auto lq = make_ggml_linear(rng, K, 256, TQ_BITS_2_5, TQ_CB_EXL3_MUL1, 1, 128, 1, 128, false, true);
        auto lk = make_ggml_linear(rng, K, 512, 4,           TQ_CB_EXL3_MCG,  1, 256, 1, 128, false, false);
        auto h_x = make_f32_vec(rng, static_cast<size_t>(K) * T, -0.75f, 0.75f);

        auto eval_group = [&](ggml_backend_t backend) -> std::pair<std::vector<float>, std::vector<float>> {
            ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 48 + ggml_graph_overhead(), nullptr, true });
            require(ctx != nullptr, "T5b ggml_init");
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
            auto bq = add_trellis_node(ctx, x, lq);
            auto bk = add_trellis_node(ctx, x, lk);
            ggml_set_output(bq.out);
            ggml_set_output(bk.out);
            require(ggml_backend_supports_op(backend, bq.out) && ggml_backend_supports_op(backend, bk.out),
                    "T5b: backend does not support GGML_OP_TRELLIS");
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, bq.out);
            ggml_build_forward_expand(gf, bk.out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            require(buf != nullptr, "T5b ggml_backend_alloc_ctx_tensors");
            ggml_backend_tensor_set(x, h_x.data(), 0, ggml_nbytes(x));
            upload_trellis_node(bq, lq);
            upload_trellis_node(bk, lk);
            require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS,
                    std::string("T5b: graph compute failed on ") + ggml_backend_name(backend));
            std::vector<float> oq(ggml_nelements(bq.out)), ok(ggml_nelements(bk.out));
            ggml_backend_tensor_get(bq.out, oq.data(), 0, ggml_nbytes(bq.out));
            ggml_backend_tensor_get(bk.out, ok.data(), 0, ggml_nbytes(bk.out));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return { oq, ok };
        };

        auto [gq, gk] = eval_group(gpu);
        auto [cq, ck] = eval_group(cpu);
        compare_gpu_vs_cpu(gq, cq, 3e-3, 1e-3, 1e-4, "T5b[group_q T=" + std::to_string(T) + "]");
        compare_gpu_vs_cpu(gk, ck, 3e-3, 1e-3, 1e-4, "T5b[group_k T=" + std::to_string(T) + "]");
    }

    // ---- T5c: 4-op MLP chain (gate + up -> swiglu_split -> down, rht512 -> exercises trellis.cu:420 shuffle!) ----
    for (int T : { 1, 4, 16 }) {
        if (opt.quick && T == 16) continue;
        const int K = 512;
        const int N_ff = 1024;  // multiple of 512 (rht512)
        auto lgate = make_ggml_linear(rng, K,    N_ff, TQ_BITS_3_5, TQ_CB_EXL3_MUL1, 1, 512, 1, 128, false, false);
        auto lup   = make_ggml_linear(rng, K,    N_ff, 4,           TQ_CB_EXL3_MUL1, 1, 512, 1, 128, false, false);
        auto ldown = make_ggml_linear(rng, N_ff, K,    TQ_BITS_2_5, TQ_CB_EXL3_MUL1, 1, 128, 1, 512, false, false);
        // Keep input modest so intermediate silu(gate)*up stays in a well-conditioned regime
        auto h_x = make_f32_vec(rng, static_cast<size_t>(K) * T, -0.25f, 0.25f);

        auto eval_mlp = [&](ggml_backend_t backend) -> std::vector<float> {
            ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true });
            require(ctx != nullptr, "T5c ggml_init");
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
            auto bg = add_trellis_node(ctx, x, lgate);
            auto bu = add_trellis_node(ctx, x, lup);
            ggml_tensor * glu = ggml_swiglu_split(ctx, bg.out, bu.out);
            auto bd = add_trellis_node(ctx, glu, ldown);
            // Only mark down as output so ggml_can_fuse_subgraph fires ggml_cuda_op_trellis_mlp_chain!
            ggml_set_output(bd.out);
            require(ggml_backend_supports_op(backend, bg.out) &&
                    ggml_backend_supports_op(backend, bu.out) &&
                    ggml_backend_supports_op(backend, glu) &&
                    ggml_backend_supports_op(backend, bd.out),
                    "T5c: backend does not support MLP chain ops");
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, bd.out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            require(buf != nullptr, "T5c ggml_backend_alloc_ctx_tensors");
            ggml_backend_tensor_set(x, h_x.data(), 0, ggml_nbytes(x));
            upload_trellis_node(bg, lgate);
            upload_trellis_node(bu, lup);
            upload_trellis_node(bd, ldown);
            require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS,
                    std::string("T5c: MLP chain compute failed on ") + ggml_backend_name(backend));
            std::vector<float> out(ggml_nelements(bd.out));
            ggml_backend_tensor_get(bd.out, out.data(), 0, ggml_nbytes(bd.out));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };

        auto got_gpu = eval_mlp(gpu);
        auto ref_cpu = eval_mlp(cpu);
        compare_gpu_vs_cpu(got_gpu, ref_cpu, 5e-3, 2e-3, 2e-4, "T5c[mlp_chain_rht512 T=" + std::to_string(T) + "]");
    }

    st.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st.passed = true;
    return st;
}

// ---- CLI Parsing & Device Probe ------------------------------------------------------------------------------------

static void print_usage(const char * prog) {
    std::printf("Usage: %s [--quick] [--filter T1[,T2,...]] [--help]\n", prog);
}

static bool parse_args(int argc, char ** argv, Options & opt) {
    bool filter_set = false;
    auto enable_token = [&](const std::string & tok) {
        if (tok == "T1" || tok == "t1")      opt.run_t1 = true;
        else if (tok == "T2" || tok == "t2") opt.run_t2 = true;
        else if (tok == "T3" || tok == "t3") opt.run_t3 = true;
        else if (tok == "T4" || tok == "t4") opt.run_t4 = true;
        else if (tok == "T5" || tok == "t5") opt.run_t5 = true;
        else throw std::runtime_error("unknown --filter token: " + tok);
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return false;
        } else if (arg == "--quick") {
            opt.quick = true;
        } else if (arg == "--filter") {
            if (i + 1 >= argc) throw std::runtime_error("--filter requires an argument (e.g. T1,T2)");
            if (!filter_set) {
                opt.run_t1 = opt.run_t2 = opt.run_t3 = opt.run_t4 = opt.run_t5 = false;
                filter_set = true;
            }
            const std::string list = argv[++i];
            size_t pos = 0;
            while (pos < list.size()) {
                size_t comma = list.find(',', pos);
                if (comma == std::string::npos) comma = list.size();
                if (comma > pos) enable_token(list.substr(pos, comma - pos));
                pos = comma + 1;
            }
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }
    return true;
}

// Returns 0 if GPU supports HIP trellis GEMV/WMMA, 77 if unsupported arch (TQ_E_ARCH), or throws on unexpected error.
static int probe_hip_trellis_arch(HipStream & stream) {
    HipBuf d_codes(128 / 16 * 1 * 4 * 8 * sizeof(uint32_t));
    HipBuf d_x(128 * sizeof(float));
    HipBuf d_out(16 * sizeof(float));
    d_codes.memset_byte(0, d_codes.bytes);
    d_x.memset_byte(0, d_x.bytes);
    d_out.memset_byte(0, d_out.bytes);

    tq_matrix m = tq_matrix_rows(d_codes.ptr, 4, 128, 16, nullptr);
    m.codebook = TQ_CB_EXL3_MUL1;
    const size_t wsb = tq_gemv_workspace_bytes(128, 16, 1);
    require(wsb > 0, "probe: tq_gemv_workspace_bytes returned 0");
    HipWorkspace ws;
    void * wptr = ws.ensure(wsb, true);

    const int rc = tq_gemv(&m, d_x.ptr, TQ_F32, 128, 1, d_out.ptr, TQ_F32, 16,
                           nullptr, nullptr, 0, wptr, wsb, stream.raw());
    if (rc == TQ_E_ARCH) {
        return 77;
    }
    tq_check(rc, "probe tq_gemv");
    stream.sync();
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        Options opt;
        if (!parse_args(argc, argv, opt)) {
            return 0;
        }

        require(tq_version() == TQ_VERSION,
                "tq_version() mismatch: got " + std::to_string(tq_version()) +
                ", expected " + std::to_string(TQ_VERSION));

        int dev_count = 0;
        const hipError_t dev_err = hipGetDeviceCount(&dev_count);
        if (dev_err != hipSuccess || dev_count <= 0) {
            std::printf("SKIP: no HIP GPU available (err=%d, count=%d)\n",
                        static_cast<int>(dev_err), dev_count);
            return 77;
        }
        hip_check(hipSetDevice(0), "hipSetDevice(0)");

        hipDeviceProp_t prop{};
        hip_check(hipGetDeviceProperties(&prop, 0), "hipGetDeviceProperties(0)");
        std::printf("EXL3 HIP Parity Test (libtrellis v%d, mode=%s)\n",
                    tq_version(), opt.quick ? "quick" : "full");
        std::printf("Device 0: %s | gcnArchName=%s | CUs=%d | VRAM=%.1f GiB\n",
                    prop.name, prop.gcnArchName, prop.multiProcessorCount,
                    static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

        HipStream stream;
        if (probe_hip_trellis_arch(stream) == 77) {
            std::printf("SKIP: device %s (%s) does not support HIP trellis WMMA/GEMV (TQ_E_ARCH: %s)\n",
                        prop.name, prop.gcnArchName, tq_last_error());
            return 77;
        }

        std::vector<GroupStats> results;
        bool all_ok = true;

        auto exec_group = [&](bool enabled, const char * label, auto && fn) {
            if (!enabled) return;
            std::printf("\n--- Running %s ---\n", label);
            std::fflush(stdout);
            try {
                GroupStats st = fn();
                std::printf("PASS %s: %d cases | worst_max_abs=%.6g | worst_rel_rmse=%.6g | %.1f ms\n",
                            st.name, st.cases, st.worst_max_abs, st.worst_rel_rmse, st.elapsed_ms);
                results.push_back(st);
            } catch (const std::exception & e) {
                std::fprintf(stderr, "FAIL %s: %s\n", label, e.what());
                GroupStats st;
                st.name = label;
                st.ran = true;
                st.passed = false;
                results.push_back(st);
                all_ok = false;
            }
        };

        exec_group(opt.run_t1, "T1", [&]() { return run_t1(opt, stream); });
        exec_group(opt.run_t2, "T2", [&]() { return run_t2(opt, stream); });
        exec_group(opt.run_t3, "T3", [&]() { return run_t3(opt, stream); });
        exec_group(opt.run_t4, "T4", [&]() { return run_t4(opt, stream); });
        exec_group(opt.run_t5, "T5", [&]() { return run_t5(opt); });

        std::printf("\n================ EXL3 HIP Parity Summary ================\n");
        int total_cases = 0;
        double total_ms = 0.0;
        for (const auto & r : results) {
            total_cases += r.cases;
            total_ms += r.elapsed_ms;
            std::printf("  [%s] %-46s cases=%-4d max_abs=%-11.4g rel_rmse=%-11.4g (%.1f ms)\n",
                        r.passed ? "PASS" : "FAIL", r.name, r.cases, r.worst_max_abs, r.worst_rel_rmse, r.elapsed_ms);
        }
        std::printf("=========================================================\n");
        std::printf("Result: %s (%d total checks, %.1f ms)\n", all_ok ? "PASS" : "FAIL", total_cases, total_ms);
        return all_ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL (fatal): %s\n", e.what());
        return 1;
    }
}
