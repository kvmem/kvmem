#include "llama-memory-kvmem-hybrid-idx.h"

#include "llama-cparams.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

// ============================================================================
// llama_memory_kvmem_hybrid_idx
// ============================================================================

llama_memory_kvmem_hybrid_idx::llama_memory_kvmem_hybrid_idx(
        const llama_model & model,
        const llama_memory_params & params,
        const llama_cparams & cparams) :
    llama_memory_hybrid_idx(
            model,
            params.no_alloc,
            params.type_k,
            params.type_v,
            !cparams.flash_attn,
            llama_kvmem_pool_cells(model, params, cparams),
            model.hparams.n_swa,
            model.hparams.swa_type,
            GGML_TYPE_F32,
            GGML_TYPE_F32,
            std::max((uint32_t) 1, cparams.n_seq_max),
            cparams.n_seq_max,
            cparams.n_rs_seq,
            cparams.rs_replay,
            cparams.offload_kqv,
            /* unified */ true,
            [&](int32_t il) {
                return il >= 0 && il < (int32_t) model.hparams.n_layer() && !model.hparams.is_recr(il);
            },
            [&](int32_t il) {
                return il >= 0 && il < (int32_t) model.hparams.n_layer() && model.hparams.is_recr(il);
            },
            model.hparams.indexer_head_size > 0
                ? llama_memory_hybrid::layer_filter_cb([&](int32_t il) {
                    return il >= 0 && il < (int32_t) model.hparams.n_layer() && !model.hparams.is_recr(il);
                  })
                : llama_memory_hybrid::layer_filter_cb(nullptr)) {
    attn_kvmem_ = std::make_unique<llama_memory_kvmem>(
            model, params, cparams, get_mem_attn());
    attn_kvmem_->set_recurrent(get_mem_recr());
    if (get_mem_idx()) {
        attn_kvmem_->set_indexer(get_mem_idx(), [this](llama_seq_id seq_id, llama_pos p0) {
            mem_idx_stale_set(seq_id, p0);
        });
    }
    LLAMA_LOG_INFO("%s: KVMem hybrid_idx (attn+idx=slot-pool recr=stock) n_rs_seq=%u rs_replay=%d has_idx=%d\n",
            __func__, cparams.n_rs_seq, (int) cparams.rs_replay, (int) (get_mem_idx() != nullptr));
}

llama_memory_context_ptr llama_memory_kvmem_hybrid_idx::init_batch(
        llama_batch_allocr & balloc,
        uint32_t n_ubatch,
        bool embd_all) {
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            llama_ubatch ubatch;
            if (embd_all) {
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                const bool unified = (get_mem_attn()->get_n_stream() == 1);
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;
                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }
            if (ubatch.n_tokens == 0) {
                break;
            }
            ubatches.push_back(std::move(ubatch));
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            break;
        }

        if (!get_mem_recr()->prepare(ubatches)) {
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        llama_kv_cache::slot_info_vec_t sinfos_attn;
        if (!attn_kvmem_->prepare_ubatches(ubatches, balloc.get_n_tokens(), sinfos_attn)) {
            LLAMA_LOG_ERROR("%s: failed to prepare KVMem attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        llama_kv_cache::slot_info_vec_t sinfos_idx;
        if (get_mem_idx()) {
            sinfos_idx = sinfos_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(sinfos_attn), std::move(sinfos_idx), std::move(ubatches));
    } while (false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

void llama_memory_kvmem_hybrid_idx::clear(bool data) {
    if (attn_kvmem_) {
        attn_kvmem_->clear(data);
        get_mem_recr()->clear(data);
    } else {
        llama_memory_hybrid_idx::clear(data);
    }
}

bool llama_memory_kvmem_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    const llama_pos p0n = p0 < 0 ? 0 : p0;
    const bool full = seq_id <= 0 && p0n == 0 && p1 < 0;
    llama_memory_recurrent * recr = get_mem_recr();
    if (full) {
        if (!recr->seq_rm(seq_id, p0, p1)) {
            return false;
        }
        return attn_kvmem_ ? attn_kvmem_->seq_rm(seq_id, p0, p1)
                           : llama_memory_hybrid_idx::seq_rm(seq_id, p0, p1);
    }
    const uint32_t n_rs = recr->n_rs_seq;
    const llama_pos rmax = recr->seq_pos_max(seq_id);
    const llama_pos p1x = p1 < 0 ? std::numeric_limits<llama_pos>::max() : p1;
    if (n_rs > 0 && p0n > 0 && rmax >= 0 && p0n <= rmax && p1x > rmax) {
        const llama_pos rollback = rmax - (p0n - 1);
        if (rollback >= 1 && rollback <= (llama_pos) n_rs) {
            if (!recr->seq_rm(seq_id, p0, p1)) {
                return false;
            }
        }
    }
    return attn_kvmem_ ? attn_kvmem_->seq_rm(seq_id, p0, p1)
                       : llama_memory_hybrid_idx::seq_rm(seq_id, p0, p1);
}

void llama_memory_kvmem_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (attn_kvmem_) {
        attn_kvmem_->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        get_mem_recr()->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    } else {
        llama_memory_hybrid_idx::seq_cp(seq_id_src, seq_id_dst, p0, p1);
    }
}

void llama_memory_kvmem_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    if (attn_kvmem_) {
        attn_kvmem_->seq_keep(seq_id);
        get_mem_recr()->seq_keep(seq_id);
    } else {
        llama_memory_hybrid_idx::seq_keep(seq_id);
    }
}

void llama_memory_kvmem_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (attn_kvmem_) {
        attn_kvmem_->seq_add(seq_id, p0, p1, shift);
        get_mem_recr()->seq_add(seq_id, p0, p1, shift);
    } else {
        llama_memory_hybrid_idx::seq_add(seq_id, p0, p1, shift);
    }
}

void llama_memory_kvmem_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (attn_kvmem_) {
        attn_kvmem_->seq_div(seq_id, p0, p1, d);
        get_mem_recr()->seq_div(seq_id, p0, p1, d);
    } else {
        llama_memory_hybrid_idx::seq_div(seq_id, p0, p1, d);
    }
}

void llama_memory_kvmem_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (attn_kvmem_ && (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        attn_kvmem_->note_attention_change();
    }
    llama_memory_hybrid_idx::state_read(io, seq_id, flags);
}

// ============================================================================
// llama_memory_kvmem_mtp_hybrid_idx
// ============================================================================

llama_memory_kvmem_mtp_hybrid_idx::llama_memory_kvmem_mtp_hybrid_idx(
        const llama_model & model,
        const llama_memory_params & params,
        const llama_cparams & cparams,
        llama_memory_kvmem * target) :
    llama_memory_hybrid_idx(
            model,
            params.no_alloc,
            params.type_k,
            params.type_v,
            !cparams.flash_attn,
            target ? target->kv_size() : cparams.n_ctx_seq,
            model.hparams.n_swa,
            model.hparams.swa_type,
            GGML_TYPE_F32,
            GGML_TYPE_F32,
            /* rs_size */ 1,
            /* n_seq_max */ 1,
            /* n_rs_seq */ 0,
            /* rs_replay */ false,
            cparams.offload_kqv,
            /* unified */ true,
            [&](int32_t il) {
                return il >= (int32_t) model.hparams.n_layer();
            },
            [&](int32_t) {
                return false;
            },
            model.hparams.indexer_head_size > 0
                ? llama_memory_hybrid::layer_filter_cb([&](int32_t il) {
                    return il >= (int32_t) model.hparams.n_layer();
                  })
                : llama_memory_hybrid::layer_filter_cb(nullptr)) {
    mtp_kvmem_ = std::make_unique<llama_memory_kvmem_mtp>(
            model,
            params,
            cparams,
            target,
            get_mem_attn(),
            get_mem_idx(),
            [this](llama_seq_id seq_id, llama_pos p0) {
                mem_idx_stale_set(seq_id, p0);
            },
            this);
    LLAMA_LOG_INFO("%s: KVMem MTP hybrid_idx follower cells=%u has_idx=%d\n",
            __func__, mtp_kvmem_->kv_size(), (int) (get_mem_idx() != nullptr));
}

llama_memory_context_ptr llama_memory_kvmem_mtp_hybrid_idx::init_batch(
        llama_batch_allocr & balloc,
        uint32_t n_ubatch,
        bool embd_all) {
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            llama_ubatch ubatch = embd_all
                    ? balloc.split_seq(n_ubatch)
                    : balloc.split_equal(n_ubatch, /* sequential */ false, /* n_rs_seq */ 0);
            if (ubatch.n_tokens == 0) {
                break;
            }
            ubatches.push_back(std::move(ubatch));
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            break;
        }

        if (!get_mem_recr()->prepare(ubatches)) {
            LLAMA_LOG_ERROR("%s: failed to prepare MTP recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        llama_kv_cache::slot_info_vec_t sinfos_attn;
        if (!mtp_kvmem_->prepare_ubatches(ubatches, sinfos_attn)) {
            LLAMA_LOG_ERROR("%s: failed to prepare KVMem MTP attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        llama_kv_cache::slot_info_vec_t sinfos_idx;
        if (get_mem_idx()) {
            sinfos_idx = sinfos_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(sinfos_attn), std::move(sinfos_idx), std::move(ubatches));
    } while (false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

void llama_memory_kvmem_mtp_hybrid_idx::clear(bool data) {
    if (mtp_kvmem_) {
        mtp_kvmem_->clear(data);
        get_mem_recr()->clear(data);
    } else {
        llama_memory_hybrid_idx::clear(data);
    }
}

bool llama_memory_kvmem_mtp_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    return mtp_kvmem_ ? mtp_kvmem_->seq_rm(seq_id, p0, p1)
                      : llama_memory_hybrid_idx::seq_rm(seq_id, p0, p1);
}

void llama_memory_kvmem_mtp_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (mtp_kvmem_) {
        mtp_kvmem_->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    } else {
        llama_memory_hybrid_idx::seq_cp(seq_id_src, seq_id_dst, p0, p1);
    }
}

void llama_memory_kvmem_mtp_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    if (mtp_kvmem_) {
        mtp_kvmem_->seq_keep(seq_id);
    } else {
        llama_memory_hybrid_idx::seq_keep(seq_id);
    }
}

void llama_memory_kvmem_mtp_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (mtp_kvmem_) {
        mtp_kvmem_->seq_add(seq_id, p0, p1, shift);
    } else {
        llama_memory_hybrid_idx::seq_add(seq_id, p0, p1, shift);
    }
}

void llama_memory_kvmem_mtp_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (mtp_kvmem_) {
        mtp_kvmem_->seq_div(seq_id, p0, p1, d);
    } else {
        llama_memory_hybrid_idx::seq_div(seq_id, p0, p1, d);
    }
}

llama_pos llama_memory_kvmem_mtp_hybrid_idx::seq_pos_min(llama_seq_id seq_id) const {
    return mtp_kvmem_ ? mtp_kvmem_->seq_pos_min(seq_id) : llama_memory_hybrid_idx::seq_pos_min(seq_id);
}

llama_pos llama_memory_kvmem_mtp_hybrid_idx::seq_pos_max(llama_seq_id seq_id) const {
    return mtp_kvmem_ ? mtp_kvmem_->seq_pos_max(seq_id) : llama_memory_hybrid_idx::seq_pos_max(seq_id);
}

void llama_memory_kvmem_mtp_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (mtp_kvmem_ && mtp_kvmem_->target() && (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        mtp_kvmem_->target()->note_attention_change();
    }
    llama_memory_hybrid_idx::state_read(io, seq_id, flags);
}
