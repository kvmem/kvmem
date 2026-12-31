// Exercise the real cache wrappers on CPU. Only the device operations are substituted.
#include "llama-model.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "ggml-sealkv.h"
#include "core/sealed_kv.h"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>

struct ggml_sealkv_ctx {
    int copies = 0;
    bool fail = false;
    int high[2] = {};
};

struct sealkv_test_access {
    static void attach(llama_kv_cache & kv, ggml_sealkv_ctx & ctx) {
        kv.sealkv_ctx = &ctx;
        kv.sealkv_cell_pos.assign(kv.n_stream, std::vector<int32_t>(kv.get_size(), -1));
        kv.sealkv_seq_len.assign(2, 0);
    }

    static void append(llama_kv_cache & kv, int seq, int len) {
        const auto s = kv.seq_to_stream[seq];
        for (int pos = kv.sealkv_seq_len[seq]; pos < len; ++pos) {
            const int i = kv.n_stream == 1 && seq == 1 ? 384 + pos : pos;
            kv.v_cells[s].pos_set(i, pos);
            kv.v_cells[s].seq_add(i, seq);
            kv.sealkv_cell_pos[s][i] = pos;
        }
        kv.sealkv_seq_len[seq] = len;
        int & high = kv.sealkv_ctx->high[seq];
        high = std::max(high, (len - 1) / ninfer::kPagedKVPageSize);
    }

    static void seed_swa(llama_kv_cache & kv) {
        for (int i = 0; i < 384; ++i) {
            kv.v_cells[0].pos_set(i, i);
            kv.v_cells[0].seq_add(i, 0);
        }
    }

    static bool unchanged(const llama_kv_cache & kv) {
        return kv.sealkv_seq_len[1] == 32 && kv.sc_info.ssrc.empty() && kv.sc_info.sdst.empty();
    }
};

static void check(bool condition, const char * msg) {
    if (!condition) {
        throw std::runtime_error(msg);
    }
}

static void exercise(const llama_model & model, bool unified) {
    ggml_sealkv_ctx ctx;
    llama_memory_hybrid mem(model, false, GGML_TYPE_F16, GGML_TYPE_F16, false, 512, 0, LLAMA_SWA_TYPE_NONE,
                            GGML_TYPE_F32, GGML_TYPE_F32, 2, 2, 1, /*rs_replay*/ false, false, unified);
    auto & kv = *mem.get_mem_attn();
    auto & rec = *mem.get_mem_recr();
    sealkv_test_access::attach(kv, ctx);
    for (int seq = 0; seq < 2; ++seq) {
        const int len = seq ? 32 : 384;
        sealkv_test_access::append(kv, seq, len);
        auto & cell = rec.cells[seq];
        cell.tail = cell.src = seq;
        cell.pos = len - 1;
        cell.seq_id.insert(seq);
        ++rec.used;
    }
    check(!mem.seq_rm(0, 192, -1), "unsafe hybrid rollback accepted");
    check(kv.seq_pos_max(0) == 383 && rec.seq_pos_max(0) == 383, "rejected rollback changed source");
    rec.set_rs_idx(0, 1);
    auto unchanged = [&]() {
        check(kv.seq_pos_max(1) == 31 && sealkv_test_access::unchanged(kv), "destination KV changed");
        check(rec.seq_pos_max(1) == 31 && rec.rs_idx[1] == 0, "destination recurrent state changed");
        check(ctx.copies == 0, "unexpected device copy");
    };
    mem.seq_cp(0, 1, 500, 600);
    unchanged();
    mem.seq_cp(0, 1, 0, 0);
    unchanged();
    mem.seq_cp(0, 1, 512, 600);
    unchanged();
    mem.seq_cp(0, 1, 1, -1);
    unchanged();
    mem.seq_cp(0, 1, 0, 256);
    unchanged();
    if (unified) {
        mem.seq_cp(0, 1, 0, -1); // existing unrelated destination
        unchanged();
    }
    mem.seq_keep(0);
    check(kv.seq_pos_max(1) == -1 && rec.seq_pos_max(1) == -1, "seq_keep left a stale tail");
    mem.seq_cp(0, 1, 0, 192);
    mem.seq_cp(0, 1, 0, 256);
    check(kv.seq_pos_max(1) == -1 && rec.seq_pos_max(1) == -1 && !ctx.copies, "partial hybrid copy");
    ctx.fail = true;
    mem.seq_cp(0, 1, 0, -1);
    check(kv.seq_pos_max(1) == -1 && rec.seq_pos_max(1) == -1 && ctx.copies == 1, "failed copy committed");
    ctx.fail = false;
    mem.seq_cp(0, 1, 0, 384);
    check(kv.seq_pos_max(1) == 383 && rec.seq_pos_max(1) == 383 && ctx.copies == 2, "full copy failed");
    check(rec.rs_idx[1] == rec.rs_idx[0], "rollback index not copied");
    check(!mem.seq_rm(0, 383, -1) && kv.seq_pos_max(0) == 383, "shared recurrent veto ignored");
    mem.seq_keep(0);
    check(mem.seq_rm(0, 383, -1) && kv.seq_pos_max(0) == 382 && rec.seq_pos_max(0) == 382,
          "valid hybrid rollback failed");
}

static void exercise_ring(const llama_model & model, bool unified) {
    ggml_sealkv_ctx ctx;
    llama_memory_hybrid mem(model, false, GGML_TYPE_F16, GGML_TYPE_F16, false, 512, 0, LLAMA_SWA_TYPE_NONE,
                            GGML_TYPE_F32, GGML_TYPE_F32, 2, 2, 0, /*rs_replay*/ false, false, unified);
    auto & kv = *mem.get_mem_attn();
    sealkv_test_access::attach(kv, ctx);
    sealkv_test_access::append(kv, 0, 384);
    kv.seq_cp(0, 1, 0, 192);
    check(kv.seq_pos_max(1) == -1, "overwritten edge accepted");
    kv.seq_cp(0, 1, 0, 256);
    check(kv.seq_pos_max(1) == (unified ? 255 : -1), "wrong partial copy policy");
    if (unified) {
        check(!kv.seq_rm(1, 192, -1), "long prefix lost overwrite protection");
        check(kv.seq_rm(1, 0, -1), "could not clear prefix");
        kv.seq_cp(0, 1, 0, 64);
        check(kv.seq_pos_max(1) == 63 && ctx.high[1] == 0 && ctx.high[0] == 5, "page-zero copy");
        sealkv_test_access::append(kv, 1, 96);
        check(kv.seq_rm(1, 95, -1), "copied prefix cannot regrow");
        check(kv.seq_rm(1, 0, -1), "could not clear destination");
    }
    check(kv.seq_rm(0, 64, -1) && ctx.high[0] == 0, "page-zero rollback");
    sealkv_test_access::append(kv, 0, 96);
    kv.seq_cp(0, 1, -1, -1);
    check(kv.seq_pos_max(1) == 95 && ctx.high[1] == 1, "regrown copy failed");
    check(kv.seq_rm(0, 95, -1) && kv.seq_pos_max(0) == 94, "regrown rollback failed");
}

static void exercise_iswa(const llama_model & model, bool unified) {
    ggml_sealkv_ctx ctx;
    llama_kv_cache_iswa mem(model, false, GGML_TYPE_F16, GGML_TYPE_F16, false, false, true, unified,
                            512, 2, 128, nullptr, nullptr, nullptr, nullptr);
    auto & kv = *mem.get_base();
    auto & swa = *mem.get_swa();
    sealkv_test_access::attach(kv, ctx);
    sealkv_test_access::append(kv, 0, 384);
    sealkv_test_access::seed_swa(swa);
    check(!mem.seq_rm(0, 192, -1) && swa.seq_pos_max(0) == 383, "SWA rolled back alone");
    mem.seq_cp(0, 1, 500, 600);
    mem.seq_cp(0, 1, 0, 192);
    check(swa.seq_pos_max(1) == -1, "SWA copied alone");
    mem.seq_cp(0, 1, 0, 384);
    check(swa.seq_pos_max(1) == 383 && kv.seq_pos_max(1) == 383, "SWA full copy failed");
}

int main() {
    static_assert(ninfer::sealed_kv_retained_edge_high(5, -1) == 5, "unrestricted copy");
    static_assert(ninfer::sealed_kv_retained_edge_high(5, 63) == 0, "partial first page");
    static_assert(ninfer::sealed_kv_retained_edge_high(5, 65) == 5, "first ring page");
    ggml_sealkv_backend_ops ops = {};
    ops.can_truncate = [](const ggml_sealkv_ctx * ctx, int slot, int32_t len) {
        return ninfer::sealed_kv_can_truncate(ctx->high[slot], len);
    };
    ops.reset_slot = [](ggml_sealkv_ctx * ctx, int slot, int32_t len) {
        for (int i = 0; i < 2; ++i) {
            if (slot < 0 || i == slot) {
                ctx->high[i] = ninfer::sealed_kv_retained_edge_high(ctx->high[i], len);
            }
        }
    };
    ops.copy_slot = [](ggml_sealkv_ctx * ctx, int src, int dst, int32_t len) {
        ++ctx->copies;
        if (ctx->fail) { return false; }
        ctx->high[dst] = ninfer::sealed_kv_retained_edge_high(ctx->high[src], len);
        return true;
    };
    ggml_sealkv_register_backend(&ops);
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    int failures = 0;
    for (bool unified : {true, false}) {
        try {
            exercise(*model, unified);
            exercise_ring(*model, unified);
            exercise_iswa(*model, unified);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "unified=%d: %s\n", unified, e.what());
            ++failures;
        }
    }
    return failures;
}
