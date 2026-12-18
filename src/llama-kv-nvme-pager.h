#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "llama-nvme-uring.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct llama_context;

// Optional NVMe-backed Quest sparse KV pager (JT_KV_NVME_PAGE=1).
// Spills cold full-attn KV pages to an O_DIRECT io_uring file after prefill, keeps
// per-page [k_min, k_max] boxes in RAM, and pulls top-K pages back into a compact VRAM pool on decode.
class llama_kv_nvme_pager {
public:
    llama_kv_nvme_pager();
    ~llama_kv_nvme_pager();

    llama_kv_nvme_pager(const llama_kv_nvme_pager &) = delete;
    llama_kv_nvme_pager & operator=(const llama_kv_nvme_pager &) = delete;

    static bool env_enabled();

    bool init(llama_context & lctx);
    void shutdown();

    bool is_ready()   const { return ready_; }
    bool is_spilled() const { return spilled_; }
    bool has_layer(int32_t il) const;
    ggml_tensor * q_snap_tensor(int32_t il) const;
    int32_t page_budget() const { return page_budget_; }

    // spill cold KV pages to NVMe at prefill->decode boundary and compact VRAM pool
    bool spill_and_compact(llama_context & lctx);

    // score latest Q snapshot and pull missing top-K pages back into VRAM
    bool fetch_pages_for_current_q(llama_context & lctx);

    // reset on kv cache clear (restores full n_ctx buffer if we reclaimed it)
    void reset(llama_context & lctx);

private:
    struct layer_info {
        int32_t  il            = -1;
        int32_t  n_head_q      = 0;
        int32_t  n_head_kv     = 0;
        int32_t  head_dim_k    = 0;
        int32_t  head_dim_v    = 0;
        size_t   k_row_bytes   = 0;
        size_t   v_row_bytes   = 0;
        size_t   k_page_bytes  = 0;
        size_t   v_page_bytes  = 0;
        size_t   disk_page_bytes = 0; // 4k-aligned (k + v)
        ggml_type type_k       = GGML_TYPE_F16;
        ggml_type type_v       = GGML_TYPE_F16;
        ggml_tensor * q_snap   = nullptr;
        // fp16 [n_pages][n_head_kv * head_dim_k] min/max boxes
        std::vector<ggml_fp16_t> k_min;
        std::vector<ggml_fp16_t> k_max;
        // LRU table for top-K slots between sink and recent regions
        std::vector<int32_t> slot_page;
        std::vector<uint64_t> slot_tick;
        std::vector<int32_t> page_to_slot;
    };

    bool fetch_pages_impl(llama_context & lctx, bool is_initial);
    void log_stats() const;

    bool     ready_         = false;
    bool     spilled_       = false;
    bool     reclaim_vram_  = true;
    bool     vram_reclaimed_= false;
    int32_t  page_size_     = 64;
    int32_t  page_budget_   = 4096;
    int32_t  sink_pages_    = 2;
    int32_t  recent_pages_  = 16;
    int32_t  topk_slots_    = 46;
    int32_t  decode_tail_   = 2048; // headroom in compact VRAM buffer for generated tokens
    int32_t  n_prefill_     = 0;
    int32_t  n_pages_       = 0;
    uint32_t orig_kv_size_  = 0;
    std::string page_file_path_;

    std::vector<layer_info> layers_;
    std::vector<int32_t>    il_to_slot_;

    ggml_context *          q_ctx_  = nullptr;
    ggml_backend_buffer_t   q_buf_  = nullptr;

    // compact VRAM KV pool used after spill when reclaim_vram_ is on
    ggml_context *          compact_ctx_ = nullptr;
    ggml_backend_buffer_t   compact_buf_ = nullptr;
    std::vector<ggml_tensor *> orig_k_l_;
    std::vector<ggml_tensor *> orig_v_l_;

    llama_nvme_uring        page_ring_;
    static constexpr int32_t BOUNCE_SLOTS = 64;
    ggml_backend_buffer_t   bounce_buf_ = nullptr;
    uint8_t *               bounce_base_ = nullptr;
    size_t                  bounce_slot_bytes_ = 0;

    std::vector<float>      q_host_buf_;
    std::vector<float>      score_scratch_;
    std::vector<int32_t>    cand_pages_;
    std::vector<llama_nvme_uring::completion> cqe_buf_;

    uint64_t round_tick_        = 0;
    uint64_t stat_spill_us_     = 0;
    uint64_t stat_file_bytes_   = 0;
    size_t   stat_reclaim_bytes_= 0;
    uint64_t stat_rounds_       = 0;
    uint64_t stat_score_us_     = 0;
    uint64_t stat_uring_us_     = 0;
    uint64_t stat_h2d_us_       = 0;
    uint64_t stat_pages_req_    = 0;
    uint64_t stat_pages_hit_    = 0;
    uint64_t stat_pages_fetched_= 0;
    uint64_t stat_nvme_bytes_   = 0;
};
