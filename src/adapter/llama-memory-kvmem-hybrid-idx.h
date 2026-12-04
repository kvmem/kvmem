#pragma once

#include "llama-memory-hybrid-idx.h"
#include "llama-memory-kvmem.h"
#include "llama-memory-kvmem-mtp.h"

#include <memory>

// llama_memory_hybrid_idx whose attention + QSA indexer caches are managed in
// lockstep by KVMem's bounded slot-pool, while recurrent/GDN + PLE conv state
// stays on stock llama_memory_recurrent (with upstream rs_replay rollback).
//
// Qwen4 graphs static_cast to llama_memory_hybrid_idx_context and assert
// mctx_idx->get_n_kv() == mctx_attn->get_n_kv().
class llama_memory_kvmem_hybrid_idx : public llama_memory_hybrid_idx {
public:
    llama_memory_kvmem_hybrid_idx(
            const llama_model & model,
            const llama_memory_params & params,
            const llama_cparams & cparams);

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    bool get_can_shift() const override { return false; }

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id) override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    void state_read(llama_io_read_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    llama_memory_kvmem * attn_kvmem() { return attn_kvmem_.get(); }

private:
    std::unique_ptr<llama_memory_kvmem> attn_kvmem_;
};

// Qwen4 MTP draft memory: inherits llama_memory_hybrid_idx so graph_mtp's
// downcast succeeds, while delegating attention + QSA indexer slot tracking
// to llama_memory_kvmem_mtp in lockstep with the trunk slot-pool.
class llama_memory_kvmem_mtp_hybrid_idx : public llama_memory_hybrid_idx {
public:
    llama_memory_kvmem_mtp_hybrid_idx(
            const llama_model & model,
            const llama_memory_params & params,
            const llama_cparams & cparams,
            llama_memory_kvmem * target);

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    bool get_can_shift() const override { return false; }

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id) override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    void state_read(llama_io_read_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    llama_memory_kvmem_mtp * mtp_kvmem() { return mtp_kvmem_.get(); }

private:
    std::unique_ptr<llama_memory_kvmem_mtp> mtp_kvmem_;
};
