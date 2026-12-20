#include "llama-moe-cache.h"

#include <random>

#include "llama-build-context.h"
#include "llama-hparams.h"
#include "llama-cparams.h"
#include "llama-model.h"
#include "llama-context.h"
#include "llama-moe-cache-share.h"
#include "llama-moe-cache-policy.h"
#include "llama-nvme-uring.h"

#include "ggml-cpp.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#include "ggml-cuda-copy-stream.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unordered_map>

namespace {

static std::vector<ggml_tensor *> layer_experts(const llama_model & model, const llama_layer & layer,
        const std::function<ggml_tensor *(ggml_tensor *)> & cols_view) {
    std::vector<ggml_tensor *> res;
    if (layer.ffn_up_gate_exps) {
        res.push_back(layer.ffn_up_gate_exps);
    } else {
        for (ggml_tensor * t : { layer.ffn_gate_exps, layer.ffn_up_exps }) {
            if (t) res.push_back(t);
        }
    }
    if (layer.ffn_down_exps) {
        res.push_back(layer.ffn_down_exps);
    }
    for (size_t i = 0, n = res.size(); i < n; ++i) {
        if (const auto * ex = model.nt_exact_cols(res[i])) {
            res.push_back(cols_view(ex->cols));
            res.push_back(ex->vals);
        }
    }
    return res;
}

static bool is_host_weight(const ggml_tensor * t) {
    return t && t->buffer && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

static bool same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) return false;
    }
    return true;
}

static bool same_shape_quant(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!ggml_are_same_shape(a[i], b[i])) return false;
        if (!ggml_is_quantized(a[i]->type) || !ggml_is_quantized(b[i]->type)) return false;
        if (a[i]->type == GGML_TYPE_NVFP4_KS || a[i]->type == GGML_TYPE_F8_E4M3_KS || a[i]->type == GGML_TYPE_F8_E4M3_B128 ||
            b[i]->type == GGML_TYPE_NVFP4_KS || b[i]->type == GGML_TYPE_F8_E4M3_KS || b[i]->type == GGML_TYPE_F8_E4M3_B128) {
            return false;
        }
    }
    return true;
}

// The weight t reads: itself, or the whole view it aliases.
static const ggml_tensor * weight_of(const ggml_tensor * t) {
    while (t->view_src && t->view_offs == 0 && t->view_src->type == t->type &&
            ggml_are_same_shape(t, t->view_src) && ggml_are_same_stride(t, t->view_src)) {
        t = t->view_src;
    }
    return t;
}

// fast CPU top-K over contiguous F32 router scores; skips GPU argsort and gives us boundary margins for prefetch gating
struct la_score_entry {
    int32_t id;
    float   score;
};

static int32_t extract_topk_scores(const float * scores, int32_t n_expert, int32_t k_want,
        la_score_entry * out) {
    const int32_t k = std::min(n_expert, k_want);
    if (k <= 0) return 0;
    int32_t count = 0;
    float min_v = -1e30f;
    for (int32_t e = 0; e < n_expert; ++e) {
        const float v = scores[e];
        if (count < k) {
            int32_t pos = count++;
            while (pos > 0 && out[pos - 1].score < v) {
                out[pos] = out[pos - 1];
                --pos;
            }
            out[pos] = { e, v };
            min_v = out[count - 1].score;
        } else if (v > min_v) {
            int32_t pos = k - 1;
            while (pos > 0 && out[pos - 1].score < v) {
                out[pos] = out[pos - 1];
                --pos;
            }
            out[pos] = { e, v };
            min_v = out[k - 1].score;
        }
    }
    return count;
}

} // namespace

namespace llama_moe_cache_graph_detail {

lookup_result lookup(
        ggml_context * ctx, llama_context & lctx,
        const std::function<void(ggml_tensor *, const char *, int)> & cb, int il,
        int64_t n_tokens, int64_t n_expert_used, ggml_tensor * selected_experts,
        ggml_tensor * up_gate_exps, ggml_tensor * up_exps, ggml_tensor * gate_exps,
        ggml_tensor * down_exps, bool allow_direct) {
    lookup_result result;
    if (!lctx.moe_cache || !lctx.lora_adapters.empty()) {
        return result;
    }

    const bool use_prefill_stream = lctx.moe_cache->prefill_stream_eligible(il, n_tokens);
    lctx.moe_cache->mark_layer_stream_mode(il, use_prefill_stream);
    if (use_prefill_stream) {
        const int32_t n_tiles = lctx.moe_cache->prefill_stream_tiles(il, n_tokens);
        if (n_tiles > 1) {
            // multi-tile streaming builds per-tile slot_map lookups inside llm_build_moe_ffn
            result.prefill_tiles = n_tiles;
            return result;
        }
        result.cached_up_gate = lctx.moe_cache->get_stream_experts(il, up_gate_exps, n_tokens);
        result.cached_up = lctx.moe_cache->get_stream_experts(il, up_exps, n_tokens);
        result.cached_gate = lctx.moe_cache->get_stream_experts(il, gate_exps, n_tokens);
        result.cached_down = lctx.moe_cache->get_stream_experts(il, down_exps, n_tokens);
    } else {
        result.cached_up_gate = lctx.moe_cache->get_experts(up_gate_exps);
        result.cached_up = lctx.moe_cache->get_experts(up_exps);
        result.cached_gate = lctx.moe_cache->get_experts(gate_exps);
        result.cached_down = lctx.moe_cache->get_experts(down_exps);
    }
    const bool complete = (up_gate_exps ? result.cached_up_gate != nullptr :
            (up_exps ? result.cached_up != nullptr : true) && (gate_exps ? result.cached_gate != nullptr : true)) &&
            (down_exps ? result.cached_down != nullptr : true);
    const ggml_backend_t cache_backend = lctx.moe_cache->backend(il);
    const auto share_maps = lctx.moe_cache->get_cpu_share_maps(il, n_tokens, selected_experts->ne[0]);
    if (complete && cache_backend && share_maps.gpu && share_maps.cpu &&
            share_maps.gpu_bias && share_maps.cpu_bias) {
        const bool direct = allow_direct;
        ggml_tensor * direct_lookup_ids = nullptr;
        auto lookup_ids_for = [&]() {
            if (direct && direct_lookup_ids) return direct_lookup_ids;
            ggml_tensor * lookup_ids = ggml_is_contiguous(selected_experts) ? selected_experts :
                    ggml_cont(ctx, selected_experts);
            // Direct: a cont must stay with the router split, not land in the cached-expert split
            // (the CPU split reads it and is only pre-copied when its inputs come from earlier splits).
            if (direct && lookup_ids != selected_experts) {
                ggml_backend_sched_set_tensor_backend(lctx.sched, lookup_ids, cache_backend);
            }
            if (n_tokens > 1) lookup_ids = ggml_reshape_1d(ctx, lookup_ids, ggml_nelements(lookup_ids));
            if (direct) direct_lookup_ids = lookup_ids;
            return lookup_ids;
        };
        auto lookup = [&](ggml_tensor * map, ggml_backend_t backend, bool mark) {
            ggml_tensor * ids = ggml_get_rows(ctx, map, lookup_ids_for());
            llama_moe_cache_policy_detail::set_lookup_geometry(ids, n_expert_used);
            cb(ids, "lru_ids", il);
            const bool supported = ggml_backend_supports_op(backend, ids);
            if (supported) {
                if (mark) {
                    llm_moe_cache_detail::mark_share_lookup_boundary(ids);
                }
                ggml_backend_sched_set_tensor_backend(lctx.sched, ids, backend);
                return ggml_reshape_2d(ctx, ids, n_expert_used, n_tokens);
            }
            return (ggml_tensor *) nullptr;
        };
        ggml_backend_t cpu_backend = lctx.backend_cpu;
        if (cpu_backend && direct) {
            // The GPU lookup is marked: it opens the cached-expert split, and its map copy (copy callback)
            // plans the layer and writes all maps before that split is queued. The CPU lookup reads the host
            // map directly in the CPU split, which the scheduler runs after the cached-expert split.
            result.share_gpu_ids = lookup(share_maps.gpu, cache_backend, true);
            result.share_cpu_ids = lookup(share_maps.cpu, cpu_backend, false);
            result.share_gpu_bias_ids = result.share_gpu_ids;
            result.share_cpu_bias_ids = result.share_cpu_ids;
            result.share_ids_ready = result.share_gpu_ids && result.share_cpu_ids;
            result.overlap = result.share_ids_ready;
            result.direct = result.share_ids_ready;
        } else if (cpu_backend) {
            result.share_gpu_ids = lookup(share_maps.gpu, cache_backend, false);
            // Keep map lookups on the cache backend so CPU work waits for planning.
            result.share_cpu_ids = lookup(share_maps.cpu, cache_backend, true);
            result.share_gpu_bias_ids = lookup(share_maps.gpu_bias, cache_backend, false);
            result.share_cpu_bias_ids = lookup(share_maps.cpu_bias, cache_backend, false);
            result.share_ids_ready = result.share_gpu_ids && result.share_cpu_ids &&
                    result.share_gpu_bias_ids && result.share_cpu_bias_ids;
            result.overlap = result.share_ids_ready;
        }
    }
    ggml_tensor * slot_map = lctx.moe_cache->get_slot_map(il, n_tokens, n_expert_used);
    if (slot_map && complete) {
        ggml_tensor * cache_slot_ids = nullptr;
        if (lctx.moe_cache->requires_token_geometry_maps()) {
            ggml_tensor * lookup_ids = ggml_is_contiguous(selected_experts) ? selected_experts :
                    ggml_cont(ctx, selected_experts);
            if (n_tokens > 1) lookup_ids = ggml_reshape_1d(ctx, lookup_ids, ggml_nelements(lookup_ids));
            cache_slot_ids = ggml_get_rows(ctx, slot_map, lookup_ids);
            llama_moe_cache_policy_detail::set_lookup_geometry(cache_slot_ids, n_expert_used);
            cb(cache_slot_ids, "lru_cache_slot_ids", il);
        } else {
            ggml_tensor * cache_lookup_ids = ggml_is_contiguous(selected_experts) ? selected_experts :
                    ggml_cont(ctx, selected_experts);
            cache_lookup_ids = ggml_reshape_1d(ctx, cache_lookup_ids, ggml_nelements(cache_lookup_ids));
            cache_slot_ids = ggml_get_rows(ctx, slot_map, cache_lookup_ids);
            cb(cache_slot_ids, "lru_cache_slot_ids", il);
        }
        if (cache_slot_ids && ggml_backend_supports_op(cache_backend, cache_slot_ids)) {
            ggml_backend_sched_set_tensor_backend(lctx.sched, cache_slot_ids, cache_backend);
            result.cache_ids = ggml_reshape_2d(ctx, cache_slot_ids, n_expert_used, n_tokens);
        }
    }
    if (!result.share_ids_ready && !result.cache_ids) {
        result.cached_up_gate = result.cached_up = result.cached_gate = result.cached_down = nullptr;
    }
    return result;
}

placement::placement(ggml_backend_sched_t sched) : sched(sched) {}

bool placement::force_op(ggml_backend_t backend, ggml_tensor * op, std::vector<ggml_tensor *> & ops) {
    if (!op) return false;
    if (op->op != GGML_OP_NONE) {
        ggml_backend_sched_set_tensor_backend(sched, op, backend);
        ops.push_back(op);
    }
    return ggml_backend_supports_op(backend, op);
}

bool placement::supports_all(ggml_backend_t gpu_backend, ggml_backend_t cpu_backend) const {
    bool supported = true;
    for (ggml_tensor * op : gpu_ops) supported &= ggml_backend_supports_op(gpu_backend, op);
    for (ggml_tensor * op : cpu_ops) supported &= ggml_backend_supports_op(cpu_backend, op);
    return supported;
}

} // namespace llama_moe_cache_graph_detail

struct llama_moe_cache::impl {
    struct device {
        ggml_backend * backend = nullptr;
        ggml_backend_buffer_type * buft = nullptr;
        int32_t model_device = -1;
        double split = 0.0;
        size_t host_bytes = 0; // distinct host expert bytes
        bool shared = false;   // some layer shares another layer's experts
        size_t buffer_size = 0;
        bool copy_stream_pending = false;
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buffer;
    };
    struct group {
        int32_t device = -1;
        std::vector<ggml_tensor *> ref;
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks;
        std::vector<size_t> bank_part_stride;
        bool mixed_quant = false;
        size_t host_bytes = 0;
        size_t expert_bytes = 0;
        double coverage = 0.0;
        double pcie_gbps = 25.0;
        double expert_dma_us = 100.0;
        int32_t n_owners = 0; // distinct expert sets in the group
        int32_t n_slots = 0;
        int32_t zero_slots = 0;
        bool cpu_share_enabled = false;
        llama_moe_cache_policy_detail::state cache;
        // Tier-2 pinned RAM ClassLRU backing VRAM
        bool nvme_backed = false;
        int32_t n_ram_slots = 0;
        llama_moe_cache_policy_detail::state ram_cache;
        std::vector<int32_t> ram_slot_map_storage;
        ggml_backend_buffer_ptr ram_buffer;
        uint8_t * ram_base_aligned = nullptr;
        std::vector<size_t> ram_part_offset;
        std::vector<size_t> ram_part_stride;
        std::vector<uint16_t> ram_head_pad;
        std::vector<uint8_t>  ram_slot_inflight;
        std::vector<int32_t>  ram_slot_pending_vram;
        std::vector<uint64_t> ram_slot_h2d_gen;
        std::vector<uint8_t>  ram_slot_is_pf;
        // contiguous 1-SQE .epack sidecar (lossless)
        bool     epack_enabled = false;
        uint16_t epack_file_idx = 0;
        uint64_t epack_data_offset = 0;
        uint64_t epack_record_stride = 0;
        uint32_t epack_read_len = 0;
        size_t   epack_slot_stride = 0;
        std::vector<size_t> epack_part_offs;
        // optional secondary .epack for dual-drive decode striping
        bool     decode_stripe_enabled = false;
        uint64_t decode_stripe_data_offset = 0;
        uint64_t decode_stripe_record_stride = 0;
        uint32_t decode_stripe_read_len = 0;
        // static pinned RAM partition for critical layers (JT_NVME_PIN_LAYERS)
        int32_t  n_ram_pin_slots = 0;
        std::vector<int32_t> ram_pin_base; // [layer_owner] -> fixed slot base >= n_ram_slots, or -1 if unpinned
        // streaming prefill state (double-buffered VRAM views + bounce ring)
        bool     stream_eligible = false;
        bool     stream_double_buf = false;
        int32_t  stream_tile_experts = 0;   // experts per tile (== n_expert for full-layer)
        int32_t  stream_n_tiles = 1;        // ceil(n_expert / stream_tile_experts)
        int32_t  stream_reserved_slots = 0; // tile (single) or 2*tile (double)
        int32_t  stream_warm_slots = 0;     // n_slots - stream_reserved_slots
        int32_t  n_unpinned_owners = 0;
        std::vector<ggml_tensor *> stream_views[2];
        ggml_backend_buffer_ptr bounce_buffer;
        uint8_t * bounce_base_aligned = nullptr;
        size_t   bounce_slot_stride = 0;
        int32_t  bounce_n_slots = 0;
        std::vector<size_t> bounce_part_offs;
        std::vector<uint16_t> bounce_head_pad;
    };
    struct layer {
        int32_t group = -1;
        int32_t owner = -1; // layer whose cache entries this visit uses
        int32_t stream_idx = -1;
        int32_t next_stream_il = -1;
        bool    in_stream_graph = false;
        ggml_tensor * slot_map = nullptr;
        std::vector<ggml_tensor *> tile_slot_maps;
        std::vector<ggml_tensor *> stream_views[2];
        // per-layer .epack metadata (populated for both JTEPK001 v1 and JTEPK002 v2)
        bool     epack_enabled = false;
        uint64_t epack_layer_offset = 0;
        uint64_t epack_record_stride = 0;
        uint32_t epack_read_len = 0;
        size_t   epack_part_offs[4] = { 0, 0, 0, 0 };
        bool     decode_stripe_enabled = false;
        uint64_t decode_stripe_layer_offset = 0;
        uint64_t decode_stripe_record_stride = 0;
        uint32_t decode_stripe_read_len = 0;
        ggml_tensor * gpu_map = nullptr;
        ggml_tensor * cpu_map = nullptr;
        ggml_tensor * gpu_bias_map = nullptr;
        ggml_tensor * cpu_bias_map = nullptr;
        llama_moe_cache_policy_detail::state::cpu_share_plan share_plan;
        bool share_planned = false;
        std::vector<ggml_tensor *> experts;
        std::vector<llama_model::nvme_expert_loc> nvme_locs;
        ggml_tensor * la_scores = nullptr;
        int32_t la_n_expert = 0;
        ggml_tensor * router_weights = nullptr;
        ggml_tensor * router_bias = nullptr; // optional [n_expert] f32 gpu bias
        bool zero_skip_safe = false;
        uint64_t periodic_generation = 0;
        std::vector<int32_t> periodic_selected;
    };
    struct binding {
        int32_t layer;
        int32_t part;
        ggml_tensor * cached;
    };
    struct stats {
        size_t hits = 0;
        size_t gpu_fills = 0;
        size_t cpu_serviced_unique_misses = 0;
        size_t evictions = 0;
        size_t logical_uploaded_bytes = 0;
    };
    struct periodic_candidate {
        int32_t group = -1;
        int32_t layer = -1;
        int32_t expert = -1;
        int32_t slot = -1;
        int32_t victim_key = -1;
        float margin = 0.0f;
        size_t bytes = 0;
    };
    static constexpr int64_t max_batch = llama_moe_cache_policy_detail::state::max_batch;

    int32_t n_expert_used;
    int32_t n_expert;
    // cache admission / spec gating knobs:
    //   spec_cache_max_misses    : max cold PCIe fills/layer on draft tokens (-1=off)
    //   spec_admit_max_rank      : only admit draft cold misses with best rank < this (-1=any)
    //   spec_rank_priority       : sort draft misses by (best_rank asc, freq desc)
    //   cache_admit_max_rank     : keep all VRAM hits, only fill cold misses with rank < this (-1=off)
    //   cache_protect_edge_layers: keep first/last N cached layers untouched by rank gating
    int32_t spec_cache_max_misses = -1;
    int32_t spec_admit_max_rank = -1;
    bool    spec_rank_priority = false;
    int32_t cache_admit_max_rank = -1;
    int32_t cache_protect_edge_layers = 0;
    int32_t first_cached_layer = -1;
    int32_t last_cached_layer  = -1;
    bool    spec_verify_active = false;
    bool    lazy_exact_replay = false;
    int32_t lazy_exact_tok_begin = 0;
    int32_t lazy_exact_tok_end = INT32_MAX;
    bool    lazy_exact_stats_enabled = false;
    bool    lazy_exact_need_rw = false;
    int32_t lazy_exact_prefetch_mode = 1; // 0=off, 1=first cached layer (exact input), 2=full pass1 burst
    int32_t lazy_exact_replay_rd = 1;
    int32_t lazy_exact_replay_rd_default = 1;
    int32_t lazy_exact_max_rd = 1;
    size_t  lazy_exact_replay_layers = 0;
    llama_lazy_exact_drop_stats last_drop_stats = {};
    struct lazy_exact_miss_rec {
        int32_t layer;
        int32_t expert;
    };
    std::vector<lazy_exact_miss_rec> lazy_exact_pass1_misses[16];
    std::vector<float> rw_buf;
    size_t  spec_gated_misses = 0;
    size_t  spec_kept_misses  = 0;
    size_t  spec_verify_calls = 0;
    size_t  rd_tail_gated_misses = 0;
    size_t  rd_tail_hits_preserved = 0;
    size_t  zero_skip_assigned = 0;
    bool    zero_skip_enabled = true;
    bool    xray_enabled = false;
    // async lookahead prefetch + auto controller
    bool    jt_auto = false;
    bool    auto_debug = false;
    bool    spec_manual_override = false;
    bool    la_manual_prefetch = false;
    int32_t la_prefetch_max = 0;          // 0=off, >0=manual cap
    int32_t la_topk_override = 0;         // 0=auto
    float   la_margin_tau = -1.0f;        // <0=fixed top-k, >=0=norm margin
    bool    la_debug = false;
    bool    la_graph_active = false;      // mixed into model_state_hash so graph rebuilds cleanly
    int32_t total_cached_layers = 0;
    double  primary_expert_dma_us = 100.0;
    double  primary_pcie_gbps = 25.0;
    double  ewma_t_compute_us[17] = { 0 };
    size_t  ewma_t_compute_samples[17] = { 0 };
    double  ewma_m_layer = 2.0;
    double  ewma_m_gate = 2.0;
    double  ewma_hr = 0.5;
    double  ewma_hr_prior = 0.5;
    double  ewma_la_prec = 0.85;
    size_t  auto_decode_layers = 0;
    size_t  auto_last_toggle_layer = 0;
    size_t  auto_la_toggles = 0;
    size_t  auto_la_active_layers = 0;
    size_t  auto_la_skipped_layers = 0;
    int32_t auto_on_streak = 0;
    bool    auto_spec_cm0 = false;        // hysteresis: cm=0 at >=88% hr, sar=1 below 85%
    size_t  auto_spec_cm0_calls = 0;
    size_t  auto_spec_sar1_calls = 0;
    size_t  la_margin_skipped = 0;
    int64_t prev_copy_exit_us = 0;
    int32_t prev_copy_il = -1;
    int64_t prev_copy_T = 0;
    size_t  prev_copy_ondemand = 0;
    size_t  prev_copy_prefetched = 0;
    double  prev_copy_expert_dma_us = 0.0;
    size_t  prev_prev_prefetched = 0;
    double  prev_prev_expert_dma_us = 0.0;
    int32_t la_pending_layer = -1;
    std::vector<int32_t> la_pending_experts;
    std::vector<float>   la_scores_buf;
    std::vector<int32_t> la_cand;
    std::vector<llama_moe_cache_policy_detail::state::fill> la_fills;
    size_t  la_prefetched = 0;
    size_t  la_prefetch_hits = 0;
    size_t  la_prefetch_wasted = 0;
    size_t  la_prefetch_bytes = 0;
    size_t  la_ondemand_bytes = 0;
    std::vector<size_t> xray_rank_hits;
    std::vector<size_t> xray_rank_misses;
    std::vector<size_t> xray_layer_hits;
    std::vector<size_t> xray_layer_misses;
    std::vector<int32_t> spec_upload_map;
    std::vector<int32_t> spec_filtered_ids;
    // 3-tier VRAM <-> pinned RAM <-> NVMe io_uring state
    bool    nvme_enabled = false;
    bool    nvme_was_uring = false;
    bool    nvme_was_direct = false;
    bool    nvme_was_epack = false;
    bool    nvme_debug = false;
    size_t  nvme_ram_budget_bytes = 32ULL * 1024ULL * 1024ULL * 1024ULL;
    int32_t nvme_prefetch_max = -1;
    float   nvme_pf_margin_tau = 0.30f;   // stricter margin threshold for ssd prefetches
    int32_t nvme_rd_admit_max_rank = -1;
    llama_nvme_uring nvme_ring;
    struct nvme_req_meta {
        bool     active      = false;
        int32_t  group_idx   = -1;
        int32_t  layer_owner = -1;
        int32_t  ram_slot    = -1;
        uint16_t part_idx    = 0;
        uint16_t file_idx    = 0;
        uint8_t  drive       = 0;
        uint16_t head_pad    = 0;
        uint64_t align_offs  = 0;
        uint32_t align_len   = 0;
        uint32_t valid_len   = 0;
    };
    std::vector<nvme_req_meta> nvme_meta_pool;
    std::vector<uint16_t>      nvme_meta_free;
    std::vector<llama_nvme_uring::completion> nvme_cqe_buf;
    std::vector<int32_t>       la_cand_ram;
    std::vector<int32_t>       la_cand_ssd;
    std::vector<int32_t>       la_cand_rank;
    std::vector<float>         la_cand_margin;
    std::vector<uint8_t>       la_cand_ssd_ok;
    uint64_t nvme_layer_gen = 1;
    double   nvme_expert_read_us = 650.0;
    size_t   nvme_t2_ram_hits = 0;
    size_t   nvme_t3_ssd_fills = 0;
    size_t   nvme_t3_ssd_bytes = 0;
    size_t   nvme_pf_launched = 0;
    size_t   nvme_pf_hits = 0;
    size_t   nvme_pf_wasted = 0;
    size_t   nvme_rd_ram_hits_preserved = 0;
    size_t   nvme_rd_ssd_misses_gated = 0;
    uint64_t nvme_wait_us_total = 0;
    size_t   nvme_ram_total_bytes = 0;
    size_t   nvme_pin_layers_count = 0;
    size_t   nvme_pin_bytes = 0;
    size_t   nvme_t2_pin_hits = 0;
    uint64_t nvme_preload_us = 0;
    uint64_t prof_dec_calls = 0;
    uint64_t prof_dec_sync_us = 0;
    uint64_t prof_dec_nvme_wait_us = 0;
    uint64_t prof_dec_nvme_wait_late_us = 0;
    uint64_t prof_dec_cb_body_us = 0;
    uint64_t prof_dec_inter_layer_us = 0;
    uint64_t prof_dec_t2_hits = 0;
    uint64_t prof_dec_t3_fills = 0;
    uint64_t prof_dec_tk_total = 0;
    uint64_t prof_dec_tk_zero = 0;
    uint64_t prof_dec_unique_active = 0;
    uint64_t prof_dec_rounds = 0;
    int64_t  prof_prev_exit_us = 0;
    int32_t  prof_prev_il = -1;
    static constexpr int32_t STREAM_BOUNCE_SLOTS = 64;
    static constexpr uint64_t STREAM_UD_TAG = UINT64_C(1) << 63;
    static constexpr uint64_t STREAM_SLAB_TAG = UINT64_C(1) << 62;
    static constexpr uint64_t STREAM_DRIVE1_TAG = UINT64_C(1) << 61;
    struct stream_slab_job {
        uint16_t file_idx    = 0;
        uint16_t part_idx    = 0;
        uint8_t  drive       = 0;
        uint64_t align_offs  = 0;
        uint64_t stripe_offs = 0;
        uint32_t read_len    = 0;
        uint32_t min_valid   = 0;
        uint32_t buf_off     = 0;
        size_t   dst_off     = 0;
        uint32_t copy_len    = 0;
        int32_t  e_first     = 0;
        int32_t  e_last      = 0;
    };
    struct stripe_file_header {
        char     magic[8];       // "JTSTRP01"
        uint32_t version;        // 1
        uint32_t n_layers;
        uint32_t n_parts;
        uint32_t slab_mib;
        uint32_t n_entries;
        uint32_t reserved;
        uint64_t data_offset;
    };
    struct stripe_entry {
        uint32_t layer_id;
        uint32_t part_idx;
        uint64_t src_align_offs;
        uint32_t src_file_idx;
        uint32_t read_len;
        uint64_t dst_offs;
    };
    bool     stripe_enabled       = false;
    bool     stripe_was_fixed_fd  = false;
    bool     stripe_was_fixed_buf = false;
    float    stripe_ratio         = 0.0f;
    int32_t  stripe_qd            = 8;
    llama_nvme_uring stripe_ring;
    std::vector<llama_nvme_uring::completion> stripe_cqe_buf;
    std::vector<std::vector<stripe_entry>>    stripe_layer_entries;
    std::vector<size_t> pref_slabs_d0;
    std::vector<size_t> pref_slabs_d1;
    size_t   pref_next_d0         = 0;
    size_t   pref_next_d1         = 0;
    uint64_t pp_ssd_bytes_d0      = 0;
    uint64_t pp_ssd_bytes_d1      = 0;
    uint64_t pp_d0_slabs          = 0;
    uint64_t pp_d1_slabs          = 0;
    // optional secondary .epack ring for concurrent dual-drive decode reads
    bool     decode_stripe_enabled      = false;
    bool     decode_stripe_was_fixed_fd = false;
    int32_t  decode_stripe_mod          = 0;
    llama_nvme_uring decode_stripe_ring;
    std::vector<llama_nvme_uring::completion> decode_stripe_cqe_buf;
    size_t   nvme_dec_d0_fills          = 0;
    size_t   nvme_dec_d1_fills          = 0;
    size_t   nvme_dec_d0_bytes          = 0;
    size_t   nvme_dec_d1_bytes          = 0;
    bool     prefill_stream_enabled = true;
    int32_t  prefill_stream_min_tokens = -1; // -1 = auto (512 when streaming bank would evict >=33% of cache)
    int32_t  prefill_tile_experts_cfg = 0;   // 0 = auto (full-layer if 2*E fits, else largest 2*E_tile <= n_slots)
    bool     unified_mixed_quant = true;     // merge mixed-quant layers with identical shapes into one VRAM/RAM pool
    int32_t  prefill_chunk = 256;
    int32_t  prefill_seed_vram_cfg = 16;
    int32_t  prefill_seed_ram_cfg = 24;
    bool     prefill_stream_debug = false;
    // fixed uring bufs/fds + GGUF slab prefill + optional router bias
    bool     nvme_uring_fixed = false;
    bool     nvme_was_fixed_fd = false;
    bool     nvme_was_fixed_buf = false;
    bool     prefill_gguf_slab_enabled = false;
    int32_t  prefill_slab_mib = 1;
    int32_t  prefill_slab_min_t = 1024;
    int32_t  prefill_qd = 32;
    float    cache_router_bias = 0.0f;
    float    cache_router_ram_bias = 0.0f;
    bool     cache_router_bias_enabled = false;
    float    gate_renorm_gamma = 0.0f;
    float    gate_renorm_max = 6.0f;
    size_t   gate_renorm_applied = 0;
    size_t   gate_renorm_skipped = 0;
    std::vector<uint8_t> cache_router_layer_mask;
    std::vector<float>   router_bias_tmp;
    bool     pref_use_slab = false;
    std::vector<stream_slab_job> pref_slabs;
    size_t   pref_next_slab = 0;
    size_t   pref_slabs_done = 0;
    uint64_t pp_slab_layers = 0;
    bool     stream_pass_active = false;
    int32_t  stream_active_group = -1;
    int32_t  pref_il = -1;
    int32_t  pref_tile_idx = 0;
    int32_t  pref_e_lo = 0;
    int32_t  pref_e_hi = 0;
    int32_t  pref_bank = 0;
    bool     pref_bank_writable = false;
    bool     pref_active_known = false;
    int32_t  pref_next_e = 0;
    std::vector<uint8_t> pref_loaded;
    std::vector<uint8_t> pref_active_mask;
    std::vector<int32_t> stream_identity_map;
    std::vector<int32_t> stream_tile_map;
    int32_t  stream_cached_sel_il = -1;
    std::vector<uint8_t> stream_cached_active_mask;
    std::vector<uint32_t> stream_cached_freq;
    int32_t  stream_cached_n_active = 0;
    int32_t  stream_last_il[2] = { -1, -1 };
    int32_t  stream_last_e_lo[2] = { 0, 0 };
    int32_t  stream_last_e_hi[2] = { 0, 0 };
    std::vector<uint8_t> stream_last_active[2];
    // bounce slot states: 0=FREE, 1=IO_INFLIGHT, 2=STAGED_WAIT_BANK, 3=H2D_UNRECORDED, 4=H2D_WAIT_EVENT
    uint8_t  bounce_state[STREAM_BOUNCE_SLOTS] = { 0 };
    uint8_t  bounce_io_rem[STREAM_BOUNCE_SLOTS] = { 0 };
    int32_t  bounce_layer[STREAM_BOUNCE_SLOTS] = { 0 };
    int32_t  bounce_tile_idx[STREAM_BOUNCE_SLOTS] = { 0 };
    int32_t  bounce_expert[STREAM_BOUNCE_SLOTS] = { 0 };
    int32_t  bounce_slab_idx[STREAM_BOUNCE_SLOTS] = { 0 };
    int32_t  bounce_ev_slot[STREAM_BOUNCE_SLOTS] = { 0 };
    uint64_t bounce_ev_gen[STREAM_BOUNCE_SLOTS] = { 0 };
    uint64_t bounce_align_offs[STREAM_BOUNCE_SLOTS][4] = {};
    uint32_t bounce_align_len[STREAM_BOUNCE_SLOTS][4] = {};
    uint32_t bounce_min_valid[STREAM_BOUNCE_SLOTS][4] = {};
    uint16_t bounce_file_idx[STREAM_BOUNCE_SLOTS][4] = {};
    bool     ring_ev_pending[8] = { false };
    uint64_t ring_ev_gen[8] = { 0 };
    int32_t  next_ring_ev = 0;
    uint64_t ring_gen_counter = 1;
    int32_t  unrecorded_h2d_count = 0;
    int32_t  active_bounce_slots = STREAM_BOUNCE_SLOTS;
    size_t   bounce_io_inflight_total = 0;
    uint64_t pp_calls = 0;
    uint64_t pp_tokens = 0;
    uint64_t pp_ssd_bytes = 0;
    uint64_t pp_h2d_bytes = 0;
    uint64_t pp_d2h_ram_bytes = 0;
    uint64_t pp_active_exps = 0;
    uint64_t pp_total_exps = 0;
    uint64_t pp_overlap_us = 0;
    uint64_t pp_finish_io_us = 0;
    uint64_t pp_pinned_h2d_us = 0;
    uint64_t pp_cb_us = 0;
    uint64_t pp_seed_vram_cnt = 0;
    uint64_t pp_seed_ram_cnt = 0;
    // single worker thread for prefill io_uring + copy-stream overlap (idle on decode)
    std::thread             bg_stream_thread;
    std::mutex              bg_mtx;
    std::condition_variable bg_cv;
    std::condition_variable bg_done_cv;
    bool                    bg_stop = false;
    bool                    bg_job_active = false;
    bool                    bg_job_done = false;
    std::atomic<bool>       bg_active_ready { false };
    std::atomic<bool>       bg_cancel { false };
    ggml_backend          * bg_backend = nullptr;
    group                 * bg_group = nullptr;
    std::vector<uint8_t>    bg_active_mask_buf;
    int64_t                 bg_job_start_us = 0;

    uint8_t * nvme_ram_slot_ptr(const group & g, const layer & l, int32_t rs, size_t ip) const {
        if (g.epack_enabled) {
            return g.ram_base_aligned + (size_t) rs * g.epack_slot_stride + l.epack_part_offs[ip];
        }
        return g.ram_base_aligned + g.ram_part_offset[ip] + (size_t) rs * g.ram_part_stride[ip];
    }

    const uint8_t * nvme_ram_expert_ptr(const group & g, const layer & l, int32_t rs, size_t ip) const {
        if (g.epack_enabled) {
            return nvme_ram_slot_ptr(g, l, rs, ip);
        }
        const size_t n_parts = g.banks.size();
        return nvme_ram_slot_ptr(g, l, rs, ip) + g.ram_head_pad[(size_t) rs * n_parts + ip];
    }

    size_t nvme_decode_inflight() const {
        return nvme_ring.inflight() + (decode_stripe_enabled ? decode_stripe_ring.inflight() : 0);
    }

    void nvme_decode_submit() {
        nvme_ring.submit(0);
        if (decode_stripe_enabled) {
            decode_stripe_ring.submit(0);
        }
    }

    bool pick_decode_stripe_drive(const group & g, const layer & l, int32_t e) const {
        if (!decode_stripe_enabled || !g.decode_stripe_enabled || !l.decode_stripe_enabled) return false;
        if (decode_stripe_mod > 0) {
            return (e % decode_stripe_mod) == 0;
        }
        // queue-weighted dispatch across primary and secondary drives
        const uint64_t t0 = (uint64_t) (nvme_ring.inflight() + 1) * 5ULL;
        const uint64_t t1 = (uint64_t) (decode_stripe_ring.inflight() + 1) * 8ULL;
        return t1 < t0;
    }

    bool nvme_enqueue_expert(int32_t ig, group & g, const layer & l, int32_t e, int32_t rs, bool is_pf) {
        const size_t n_parts = l.nvme_locs.size();
        if (n_parts == 0 || rs < 0 || rs >= g.n_ram_slots) return false;
        if (g.epack_enabled && l.epack_enabled) {
            g.ram_slot_inflight[(size_t) rs] = 1;
            g.ram_slot_is_pf[(size_t) rs] = is_pf ? 1 : 0;
            const bool use_d1 = pick_decode_stripe_drive(g, l, e);
            const uint64_t align_offs = use_d1
                    ? (l.decode_stripe_layer_offset + (uint64_t) e * l.decode_stripe_record_stride)
                    : (l.epack_layer_offset + (uint64_t) e * l.epack_record_stride);
            const uint32_t read_len = use_d1 ? l.decode_stripe_read_len : l.epack_read_len;
            const uint16_t fidx = use_d1 ? 0 : g.epack_file_idx;
            llama_nvme_uring & ring = use_d1 ? decode_stripe_ring : nvme_ring;
            uint8_t * dst = g.ram_base_aligned + (size_t) rs * g.epack_slot_stride;
            if (nvme_meta_free.empty()) {
                const size_t old_n = nvme_meta_pool.size();
                const size_t new_n = old_n == 0 ? 512 : old_n * 2;
                nvme_meta_pool.resize(new_n);
                for (size_t k = new_n; k > old_n; --k) nvme_meta_free.push_back((uint16_t) (k - 1));
            }
            const uint16_t mid = nvme_meta_free.back();
            nvme_meta_free.pop_back();
            nvme_req_meta & m = nvme_meta_pool[mid];
            m.active      = true;
            m.group_idx   = ig;
            m.layer_owner = l.owner;
            m.ram_slot    = rs;
            m.part_idx    = 0;
            m.file_idx    = fidx;
            m.drive       = use_d1 ? 1 : 0;
            m.head_pad    = 0;
            m.align_offs  = align_offs;
            m.align_len   = read_len;
            m.valid_len   = read_len;
            if (!ring.enqueue_read(fidx, align_offs, dst, read_len, (uint64_t) mid)) {
                m.active = false;
                nvme_meta_free.push_back(mid);
                GGML_ABORT("jt_nvme: epack io_uring enqueue_read failed L%d E%d drive=%d", l.owner, e, (int) use_d1);
            }
            if (use_d1) {
                ++nvme_dec_d1_fills;
                nvme_dec_d1_bytes += read_len;
            } else {
                ++nvme_dec_d0_fills;
                nvme_dec_d0_bytes += read_len;
            }
            nvme_t3_ssd_bytes += read_len;
            return true;
        }
        g.ram_slot_inflight[(size_t) rs] = (uint8_t) n_parts;
        g.ram_slot_is_pf[(size_t) rs] = is_pf ? 1 : 0;
        for (size_t ip = 0; ip < n_parts; ++ip) {
            const auto & loc = l.nvme_locs[ip];
            const uint64_t raw_offs = (uint64_t) loc.file_offs + (uint64_t) e * (uint64_t) loc.stride;
            const uint64_t align_offs = raw_offs & ~uint64_t(4095);
            const uint16_t head_pad = (uint16_t) (raw_offs - align_offs);
            const uint32_t valid_len = (uint32_t) loc.stride;
            const uint32_t align_len = (uint32_t) (((size_t) head_pad + (size_t) valid_len + 4095u) & ~size_t(4095));
            g.ram_head_pad[(size_t) rs * n_parts + ip] = head_pad;
            uint8_t * dst = nvme_ram_slot_ptr(g, l, rs, ip);

            if (nvme_meta_free.empty()) {
                const size_t old_n = nvme_meta_pool.size();
                const size_t new_n = old_n == 0 ? 512 : old_n * 2;
                nvme_meta_pool.resize(new_n);
                for (size_t k = new_n; k > old_n; --k) {
                    nvme_meta_free.push_back((uint16_t) (k - 1));
                }
            }
            const uint16_t mid = nvme_meta_free.back();
            nvme_meta_free.pop_back();
            nvme_req_meta & m = nvme_meta_pool[mid];
            m.active      = true;
            m.group_idx   = ig;
            m.layer_owner = l.owner;
            m.ram_slot    = rs;
            m.part_idx    = (uint16_t) ip;
            m.file_idx    = loc.file_idx;
            m.drive       = 0;
            m.head_pad    = head_pad;
            m.align_offs  = align_offs;
            m.align_len   = align_len;
            m.valid_len   = valid_len;

            if (!nvme_ring.enqueue_read(loc.file_idx, align_offs, dst, align_len, (uint64_t) mid)) {
                m.active = false;
                nvme_meta_free.push_back(mid);
                GGML_ABORT("jt_nvme: io_uring enqueue_read failed for layer %d expert %d part %zu", l.owner, e, ip);
            }
            nvme_t3_ssd_bytes += align_len;
        }
        return true;
    }

    size_t nvme_reap_completions(bool wait_one, ggml_backend * backend, bool use_copy_stream,
            int32_t active_ig, size_t & out_uploaded_experts, size_t & out_uploaded_bytes) {
        auto process_cqe = [&](const llama_nvme_uring::completion & cqe, llama_nvme_uring & src_ring) {
            const uint16_t mid = (uint16_t) cqe.user_data;
            GGML_ASSERT(mid < nvme_meta_pool.size() && nvme_meta_pool[mid].active);
            nvme_req_meta m = nvme_meta_pool[mid];
            nvme_meta_pool[mid].active = false;
            nvme_meta_free.push_back(mid);

            group & mg = groups[(size_t) m.group_idx];
            const layer & ml = layers[(size_t) m.layer_owner];
            if (cqe.res < (int32_t) ((size_t) m.head_pad + (size_t) m.valid_len)) {
                uint8_t * dst = mg.epack_enabled
                        ? (mg.ram_base_aligned + (size_t) m.ram_slot * mg.epack_slot_stride)
                        : nvme_ram_slot_ptr(mg, ml, m.ram_slot, m.part_idx);
                if (!src_ring.pread_exact(m.file_idx, m.align_offs, dst, m.align_len,
                        (size_t) m.head_pad + (size_t) m.valid_len)) {
                    GGML_ABORT("jt_nvme: read failure (cqe=%d drive=%u) at file=%u offs=%llu len=%u",
                            cqe.res, (unsigned) m.drive, (unsigned) m.file_idx, (unsigned long long) m.align_offs, m.align_len);
                }
            }
            GGML_ASSERT(mg.ram_slot_inflight[(size_t) m.ram_slot] > 0);
            --mg.ram_slot_inflight[(size_t) m.ram_slot];
            if (mg.ram_slot_inflight[(size_t) m.ram_slot] == 0 &&
                    m.group_idx == active_ig &&
                    mg.ram_slot_pending_vram[(size_t) m.ram_slot] >= 0 &&
                    backend != nullptr) {
                const int32_t vs = mg.ram_slot_pending_vram[(size_t) m.ram_slot];
                mg.ram_slot_pending_vram[(size_t) m.ram_slot] = -1;
                mg.ram_slot_h2d_gen[(size_t) m.ram_slot] = nvme_layer_gen;
                for (size_t ip = 0; ip < mg.banks.size(); ++ip) {
                    ggml_tensor * bank = mg.banks[ip];
                    const size_t copy_bytes = ml.experts[ip]->nb[2];
                    const size_t bank_off = (size_t) vs * mg.bank_part_stride[ip];
                    const uint8_t * src_ptr = nvme_ram_expert_ptr(mg, ml, m.ram_slot, ip);
#ifdef GGML_USE_CUDA
                    if (use_copy_stream) {
                        ggml_backend_cuda_set_tensor_async_copy(backend, bank, src_ptr,
                                bank_off, copy_bytes);
                    } else
#endif
                    {
                        ggml_backend_tensor_set_async(backend, bank, src_ptr,
                                bank_off, copy_bytes);
                    }
                    out_uploaded_bytes += copy_bytes;
                }
                ++out_uploaded_experts;
            }
        };

        size_t total_n = 0;
        if (nvme_ring.inflight() > 0) {
            nvme_cqe_buf.clear();
            const size_t n0 = nvme_ring.reap(nvme_cqe_buf, false);
            for (size_t i = 0; i < n0; ++i) process_cqe(nvme_cqe_buf[i], nvme_ring);
            total_n += n0;
        }
        if (decode_stripe_enabled && decode_stripe_ring.inflight() > 0) {
            decode_stripe_cqe_buf.clear();
            const size_t n1 = decode_stripe_ring.reap(decode_stripe_cqe_buf, false);
            for (size_t i = 0; i < n1; ++i) process_cqe(decode_stripe_cqe_buf[i], decode_stripe_ring);
            total_n += n1;
        }
        if (total_n > 0 || !wait_one) {
            return total_n;
        }
        const bool d0_inf = nvme_ring.inflight() > 0;
        const bool d1_inf = decode_stripe_enabled && decode_stripe_ring.inflight() > 0;
        if (d0_inf && d1_inf) {
            nvme_ring.submit(0);
            decode_stripe_ring.submit(0);
            llama_nvme_uring::wait_any_ready(nvme_ring, decode_stripe_ring, 2);
            nvme_cqe_buf.clear();
            const size_t n0 = nvme_ring.reap(nvme_cqe_buf, false);
            for (size_t i = 0; i < n0; ++i) process_cqe(nvme_cqe_buf[i], nvme_ring);
            decode_stripe_cqe_buf.clear();
            const size_t n1 = decode_stripe_ring.reap(decode_stripe_cqe_buf, false);
            for (size_t i = 0; i < n1; ++i) process_cqe(decode_stripe_cqe_buf[i], decode_stripe_ring);
            total_n += n0 + n1;
        } else if (d0_inf) {
            nvme_cqe_buf.clear();
            const size_t n0 = nvme_ring.reap(nvme_cqe_buf, true);
            for (size_t i = 0; i < n0; ++i) process_cqe(nvme_cqe_buf[i], nvme_ring);
            total_n += n0;
        } else if (d1_inf) {
            decode_stripe_cqe_buf.clear();
            const size_t n1 = decode_stripe_ring.reap(decode_stripe_cqe_buf, true);
            for (size_t i = 0; i < n1; ++i) process_cqe(decode_stripe_cqe_buf[i], decode_stripe_ring);
            total_n += n1;
        }
        return total_n;
    }

    // sequential O_DIRECT preload for statically pinned RAM layers at startup
    void nvme_preload_pinned_layers(group & g) {
        if (g.n_ram_pin_slots <= 0) return;
        const int32_t ne_g = (int32_t) g.ref[0]->ne[2];
        const size_t n_parts = g.banks.size();
        const int64_t t0 = ggml_time_us();

        struct preload_op {
            uint16_t file_idx;
            uint64_t align_offs;
            uint8_t * dst;
            uint32_t align_len;
            uint32_t min_valid;
        };
        std::vector<preload_op> ops;
        ops.reserve((size_t) g.n_ram_pin_slots * (g.epack_enabled ? 1u : n_parts));

        for (int32_t il : g.layers) {
            const layer & l = layers[(size_t) il];
            if (l.owner != il) continue;
            const int32_t pin_base = g.ram_pin_base[(size_t) il];
            if (pin_base < 0) continue;
            if (g.epack_enabled && l.epack_enabled) {
                for (int32_t e = 0; e < ne_g; ++e) {
                    const int32_t rs = pin_base + e;
                    const uint64_t align_offs = l.epack_layer_offset + (uint64_t) e * l.epack_record_stride;
                    uint8_t * dst = g.ram_base_aligned + (size_t) rs * g.epack_slot_stride;
                    ops.push_back({ g.epack_file_idx, align_offs, dst, l.epack_read_len, l.epack_read_len });
                }
            } else {
                for (size_t ip = 0; ip < l.nvme_locs.size(); ++ip) {
                    const auto & loc = l.nvme_locs[ip];
                    for (int32_t e = 0; e < ne_g; ++e) {
                        const int32_t rs = pin_base + e;
                        const uint64_t raw_offs = (uint64_t) loc.file_offs + (uint64_t) e * (uint64_t) loc.stride;
                        const uint64_t align_offs = raw_offs & ~uint64_t(4095);
                        const uint16_t head_pad = (uint16_t) (raw_offs - align_offs);
                        const uint32_t valid_len = (uint32_t) loc.stride;
                        const uint32_t align_len = (uint32_t) (((size_t) head_pad + (size_t) valid_len + 4095u) & ~size_t(4095));
                        g.ram_head_pad[(size_t) rs * n_parts + ip] = head_pad;
                        uint8_t * dst = nvme_ram_slot_ptr(g, l, rs, ip);
                        ops.push_back({ loc.file_idx, align_offs, dst, align_len, (uint32_t) ((size_t) head_pad + (size_t) valid_len) });
                    }
                }
            }
        }

        const size_t total_ops = ops.size();
        const size_t max_qd = 32;
        size_t next_idx = 0;
        size_t done_ops = 0;
        size_t total_bytes = 0;
        while (done_ops < total_ops) {
            bool queued = false;
            while (next_idx < total_ops && nvme_ring.inflight() < max_qd) {
                const preload_op & op = ops[next_idx];
                if (!nvme_ring.enqueue_read(op.file_idx, op.align_offs, op.dst, op.align_len, (uint64_t) next_idx)) {
                    GGML_ABORT("jt_nvme: preload io_uring enqueue_read failed op=%zu", next_idx);
                }
                total_bytes += op.align_len;
                ++next_idx;
                queued = true;
            }
            if (queued) {
                nvme_ring.submit(0);
            }
            nvme_cqe_buf.clear();
            const size_t n = nvme_ring.reap(nvme_cqe_buf, true);
            for (size_t i = 0; i < n; ++i) {
                const auto & cqe = nvme_cqe_buf[i];
                const size_t idx = (size_t) cqe.user_data;
                GGML_ASSERT(idx < total_ops);
                const preload_op & op = ops[idx];
                if (cqe.res < (int32_t) op.min_valid) {
                    if (!nvme_ring.pread_exact(op.file_idx, op.align_offs, op.dst, op.align_len, op.min_valid)) {
                        GGML_ABORT("jt_nvme: preload read failure (cqe=%d) op=%zu offs=%llu len=%u",
                                cqe.res, idx, (unsigned long long) op.align_offs, op.align_len);
                    }
                }
                ++done_ops;
            }
        }

        const uint64_t dt_us = (uint64_t) std::max<int64_t>(1, ggml_time_us() - t0);
        nvme_preload_us += dt_us;
        const double dt_s = (double) dt_us / 1e6;
        const double gbps = ((double) total_bytes / 1e9) / dt_s;
        LLAMA_LOG_INFO("jt_nvme: preloaded %d pinned slots (%.2f GiB, %zu ops) in %.2f s (%.2f GB/s)\n",
                g.n_ram_pin_slots, total_bytes / 1073741824.0, total_ops, dt_s, gbps);
    }
    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings;
    std::unordered_map<const ggml_tensor *, int32_t> layer_of;
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, int32_t>> tile_of;
    std::unordered_map<const ggml_tensor *, int32_t> share_map_of;
    std::vector<int32_t> ids;
    std::vector<llama_moe_cache_policy_detail::state::fill> fills;
    ggml_context_ptr ctx_nt_cols;
    std::unordered_map<const ggml_tensor *, ggml_tensor *> nt_cols_views;
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;
    stats stats_small, stats_large;
    size_t requested_size;
    uint32_t cpu_share_q16 = 0;
    double cpu_share = 0.0;
    bool token_geometry_maps = false;
    mutable size_t large_batch_skips = 0;
    mutable size_t incompatible_layer_skips = 0;
    bool periodic_enabled = false;
    bool periodic_track_cpu = false;
    uint64_t periodic_graph_generation = 0;
    uint64_t periodic_tg_tokens = 0;
    std::vector<uint8_t> periodic_observed_cpu;

    bool is_nt_cols_view(const ggml_tensor * t) const {
        if (!t || !t->view_src) return false;
        auto it = nt_cols_views.find(t->view_src);
        return it != nt_cols_views.end() && it->second == t;
    }

    impl(const llama_model & model, const std::vector<ggml_backend *> & backends,
            const std::vector<ggml_backend_buffer_type *> & bufts, size_t size,
            enum llama_moe_cache_policy policy, float share)
            : n_expert_used(model.hparams.n_expert_used), n_expert(model.hparams.n_expert),
              layers(model.layers.size()), requested_size(size), cpu_share(share) {
        if (!llama_moe_cache_policy_detail::cpu_share_q16(share, cpu_share_q16)) {
            throw std::invalid_argument("MoE cache CPU share must be finite and in [0,1]");
        }
        if (cpu_share_q16 == 0) cpu_share = 0.0;
        if (const char * env_xr = std::getenv("JT_MOE_XRAY")) {
            xray_enabled = std::atoi(env_xr) != 0;
            if (xray_enabled) {
                xray_rank_hits.assign((size_t) std::max(1, n_expert_used), 0);
                xray_rank_misses.assign((size_t) std::max(1, n_expert_used), 0);
                xray_layer_hits.assign(model.layers.size(), 0);
                xray_layer_misses.assign(model.layers.size(), 0);
            }
        }
        if (const char * env_auto = std::getenv("JT_AUTO")) {
            jt_auto = std::atoi(env_auto) != 0;
        }
        {
            const char * e_le = std::getenv("JT_LAZY_EXACT");
            const char * e_tr = std::getenv("JT_LAZY_EXACT_TRACE");
            const char * e_fr = std::getenv("JT_LAZY_EXACT_FORCE_REPLAY");
            const char * e_fs = std::getenv("JT_LAZY_EXACT_FORCE_SURGICAL");
            lazy_exact_stats_enabled = (e_le && *e_le && std::atoi(e_le) != 0) ||
                    (e_tr && *e_tr) ||
                    (e_fr && *e_fr && std::atoi(e_fr) != 0) ||
                    (e_fs && *e_fs && std::atoi(e_fs) != 0);
            const char * e_dm = std::getenv("JT_LAZY_EXACT_DROP_METRIC");
            lazy_exact_need_rw = lazy_exact_stats_enabled && (
                    (e_tr && *e_tr) ||
                    (e_dm && (std::strcmp(e_dm, "mass") == 0 || std::strcmp(e_dm, "auto") == 0)));
            if (const char * e_rd = std::getenv("JT_LAZY_EXACT_REPLAY_RD"); e_rd && *e_rd) {
                lazy_exact_replay_rd = std::clamp<int32_t>(std::atoi(e_rd), 1, std::max<int32_t>(1, n_expert_used));
            }
            lazy_exact_replay_rd_default = lazy_exact_replay_rd;
            lazy_exact_max_rd = std::max<int32_t>(1, n_expert_used);
            if (const char * e_pf = std::getenv("JT_LAZY_EXACT_PREFETCH"); e_pf && *e_pf) {
                lazy_exact_prefetch_mode = std::clamp(std::atoi(e_pf), 0, 2);
            }
        }
        if (const char * env_ad = std::getenv("JT_AUTO_DEBUG")) {
            auto_debug = std::atoi(env_ad) != 0;
        }
        if (const char * env_lap = std::getenv("JT_LOOKAHEAD_PREFETCH")) {
            la_manual_prefetch = true;
            la_prefetch_max = std::max(0, std::atoi(env_lap));
        }
        if (const char * env_lak = std::getenv("JT_LOOKAHEAD_TOPK")) {
            la_topk_override = std::max(0, std::atoi(env_lak));
        }
        if (const char * env_lam = std::getenv("JT_LOOKAHEAD_MARGIN")) {
            la_margin_tau = std::strtof(env_lam, nullptr);
        } else if (jt_auto && la_topk_override == 0) {
            // default margin under JT_AUTO=1; 0.05 adapts to any K without hardcoding K-2
            la_margin_tau = 0.05f;
        }
        if (const char * env_lad = std::getenv("JT_LOOKAHEAD_DEBUG")) {
            la_debug = std::atoi(env_lad) != 0;
        }
        if (const char * env_ps = std::getenv("JT_PREFILL_STREAM")) {
            prefill_stream_enabled = std::atoi(env_ps) != 0;
        }
        if (const char * env_pmt = std::getenv("JT_PREFILL_STREAM_MIN_TOKENS")) {
            prefill_stream_min_tokens = std::atoi(env_pmt);
        }
        if (const char * env_pte = std::getenv("JT_PREFILL_TILE_EXPERTS")) {
            prefill_tile_experts_cfg = std::max(0, std::atoi(env_pte));
        }
        if (const char * env_umq = std::getenv("JT_UNIFIED_MIXED_QUANT")) {
            unified_mixed_quant = std::atoi(env_umq) != 0;
        }
        if (const char * env_pc = std::getenv("JT_PREFILL_CHUNK")) {
            int c = std::atoi(env_pc);
            prefill_chunk = (c <= 0) ? 0 : std::max(64, (c / 64) * 64);
        }
        if (const char * env_sv = std::getenv("JT_PREFILL_SEED_VRAM")) {
            prefill_seed_vram_cfg = std::max(0, std::atoi(env_sv));
        }
        if (const char * env_sr = std::getenv("JT_PREFILL_SEED_RAM")) {
            prefill_seed_ram_cfg = std::max(0, std::atoi(env_sr));
        }
        if (const char * env_psd = std::getenv("JT_PREFILL_STREAM_DEBUG")) {
            prefill_stream_debug = std::atoi(env_psd) != 0;
        }
        if (const char * env_uf = std::getenv("JT_NVME_URING_FIXED")) {
            nvme_uring_fixed = std::atoi(env_uf) != 0;
        }
        if (const char * env_gs = std::getenv("JT_PREFILL_GGUF_SLAB")) {
            prefill_gguf_slab_enabled = std::atoi(env_gs) != 0;
        }
        if (const char * env_sm = std::getenv("JT_PREFILL_SLAB_MIB")) {
            prefill_slab_mib = std::clamp<int32_t>(std::atoi(env_sm), 1, 4);
        }
        if (const char * env_smt = std::getenv("JT_PREFILL_SLAB_MIN_T")) {
            prefill_slab_min_t = std::max<int32_t>(33, std::atoi(env_smt));
        }
        if (const char * env_qd = std::getenv("JT_PREFILL_QD")) {
            prefill_qd = std::clamp<int32_t>(std::atoi(env_qd), 4, STREAM_BOUNCE_SLOTS);
        }
        if (const char * env_sr = std::getenv("JT_NVME_STRIPE_RATIO")) {
            stripe_ratio = std::clamp<float>(std::strtof(env_sr, nullptr), 0.0f, 0.90f);
        }
        if (const char * env_sqd = std::getenv("JT_NVME_STRIPE_QD")) {
            stripe_qd = std::clamp<int32_t>(std::atoi(env_sqd), 2, 32);
        }
        if (const char * env_dsm = std::getenv("JT_NVME_DECODE_STRIPE_MOD")) {
            decode_stripe_mod = std::clamp<int32_t>(std::atoi(env_dsm), 0, 64);
        }
        if (const char * env_rb = std::getenv("JT_CACHE_ROUTER_BIAS")) {
            cache_router_bias = std::strtof(env_rb, nullptr);
        }
        if (const char * env_rrb = std::getenv("JT_CACHE_ROUTER_RAM_BIAS")) {
            cache_router_ram_bias = std::strtof(env_rrb, nullptr);
        }
        if (const char * env_gr = std::getenv("JT_GATE_RENORM")) {
            gate_renorm_gamma = std::clamp<float>(std::strtof(env_gr, nullptr), 0.0f, 1.0f);
        }
        if (const char * env_grm = std::getenv("JT_GATE_RENORM_MAX")) {
            gate_renorm_max = std::clamp<float>(std::strtof(env_grm, nullptr), 1.0f, 16.0f);
        }
        cache_router_bias_enabled = (cache_router_bias > 0.0f || cache_router_ram_bias > 0.0f);
        if (cache_router_bias_enabled) {
            cache_router_layer_mask.assign(model.layers.size(), 1);
            if (const char * env_rl = std::getenv("JT_CACHE_ROUTER_LAYERS"); env_rl && *env_rl) {
                cache_router_layer_mask.assign(model.layers.size(), 0);
                const char * p = env_rl;
                while (*p) {
                    while (*p == ',' || *p == ' ' || *p == ';') ++p;
                    if (!*p) break;
                    char * e1 = nullptr;
                    long a = std::strtol(p, &e1, 10);
                    if (e1 == p) break;
                    long b = a;
                    if (*e1 == '-') {
                        char * e2 = nullptr;
                        b = std::strtol(e1 + 1, &e2, 10);
                        p = e2;
                    } else {
                        p = e1;
                    }
                    for (long l = std::max<long>(0, a); l <= std::min<long>((long) model.layers.size() - 1, b); ++l) {
                        cache_router_layer_mask[(size_t) l] = 1;
                    }
                }
            }
        }
        if (la_manual_prefetch) {
            la_graph_active = (la_prefetch_max > 0);
        } else {
            // stay off for 2 warmup decode tokens under JT_AUTO so we measure clean compute time first
            la_graph_active = false;
        }
        token_geometry_maps = policy == LLAMA_MOE_CACHE_POLICY_CLASSLRU || cpu_share_q16 != 0;
        if (model.hparams.n_expert == 0 || n_expert_used <= 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }
        if (!model.rpc_servers.empty()) throw std::runtime_error("MoE cache does not support RPC devices");
        if (backends.size() != bufts.size()) throw std::runtime_error("MoE cache backend metadata is inconsistent");

        for (size_t i = 0; i < backends.size(); ++i) {
            if (!ggml_backend_is_cpu(backends[i])) {
                device d;
                d.backend = backends[i];
                d.buft = bufts[i];
                devices.push_back(std::move(d));
            }
        }
        if (devices.empty()) throw std::runtime_error("MoE cache requires a GPU backend");

        if (!model.nt_exact_map.empty()) {
            ggml_init_params params = { model.nt_exact_map.size() * ggml_tensor_overhead(), nullptr, true };
            ctx_nt_cols.reset(ggml_init(params));
            if (!ctx_nt_cols) throw std::runtime_error("failed to create MoE cache tensor metadata");
        }
        auto cols_view = [this](ggml_tensor * cols) {
            auto it = nt_cols_views.find(cols);
            if (it != nt_cols_views.end()) return it->second;
            ggml_tensor * view = ggml_view_3d(ctx_nt_cols.get(), cols, cols->ne[0], 1, cols->ne[1], cols->nb[1], cols->nb[1], 0);
            view->buffer = cols->buffer;
            ggml_set_name(view, cols->name);
            nt_cols_views[cols] = view;
            return view;
        };
        auto experts_of = [&](const llama_layer & layer) { return layer_experts(model, layer, cols_view); };

        // keep hard-bypassed layers out of cache groups so VRAM/RAM goes to active layers
        std::vector<uint8_t> bypass_layer_mask(model.layers.size(), 0);
        const bool bypass_decode_only = []() {
            const char * v = std::getenv("JT_BYPASS_DECODE_ONLY");
            return v && *v && std::atoi(v) != 0;
        }();
        if (!bypass_decode_only) {
            if (const char * env = std::getenv("JT_BYPASS_LAYERS"); env && *env) {
                const char * p = env;
                while (*p) {
                    while (*p == ',' || *p == ' ' || *p == ';') ++p;
                    if (!*p) break;
                    char * end1 = nullptr;
                    long a = std::strtol(p, &end1, 10);
                    if (end1 == p) break;
                    long b = a;
                    if (*end1 == '-') {
                        char * end2 = nullptr;
                        b = std::strtol(end1 + 1, &end2, 10);
                        p = end2;
                    } else {
                        p = end1;
                    }
                    for (long l = std::max<long>(0, a); l <= std::min<long>((long) model.layers.size() - 1, b); ++l) {
                        bypass_layer_mask[(size_t) l] = 1;
                    }
                }
            }
        }

        for (size_t il = 0; il < model.layers.size(); ++il) {
            if (bypass_layer_mask[il]) continue;
            auto experts = experts_of(model.layers[il]);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), is_host_weight)) continue;
            if (!std::all_of(experts.begin(), experts.end(), [&](const ggml_tensor * t) {
                    return t->ne[2] == experts[0]->ne[2];
                })) continue;
            if (il >= model.default_layer_device.size()) continue;
            const int32_t model_device = model.default_layer_device[il];
            if (model_device < 0 || (size_t) model_device >= model.devices.size()) continue;
            const auto * layer_buft = model.default_buffer_type_offload(model_device);
            auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.buft == layer_buft; });
            if (it_dev == devices.end()) continue;
            const int32_t id = (int32_t) (it_dev - devices.begin());
            it_dev->model_device = model_device;
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) {
                if (g.device != id) return false;
                return unified_mixed_quant ? same_shape_quant(g.ref, experts) : same_layout(g.ref, experts);
            });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->device = id;
                it->ref = experts;
            } else if (!same_layout(it->ref, experts)) {
                it->mixed_quant = true;
            }
            // A looped layer shares the cache entries of the matching earlier layer.
            int32_t owner = (int32_t) il;
            for (size_t j = 0; j < it->layers.size() && owner == (int32_t) il; ++j) {
                const int32_t jl = it->layers[j];
                if (layers[jl].owner != jl) continue;
                const auto ref = experts_of(model.layers[jl]);
                const bool same = ref.size() == experts.size() &&
                        std::equal(ref.begin(), ref.end(), experts.begin(), [](const ggml_tensor * a, const ggml_tensor * b) {
                            return weight_of(a) == weight_of(b);
                        });
                if (same) owner = jl;
            }
            layers[il].owner = owner;
            const auto & ml = model.layers[il];
            const bool no_bias = !ml.ffn_gate_exps_b && !ml.ffn_down_exps_b && !ml.ffn_up_exps_b && !ml.ffn_up_gate_exps_b;
            const bool quant_ok = std::all_of(experts.begin(), experts.end(), [](const ggml_tensor * t) {
                return ggml_is_quantized(t->type) &&
                       t->type != GGML_TYPE_F8_E4M3_KS && t->type != GGML_TYPE_F8_E4M3_B128 &&
                       t->type != GGML_TYPE_IQ3_NT && t->type != GGML_TYPE_IQ4_NT;
            });
            layers[il].zero_skip_safe = no_bias && quant_ok && model.nt_exact_map.empty();
            it->layers.push_back((int32_t) il);
            if (owner == (int32_t) il) {
                ++it->n_owners;
                for (ggml_tensor * t : experts) {
                    it->host_bytes += ggml_nbytes(t);
                    devices[id].host_bytes += ggml_nbytes(t);
                }
            } else {
                devices[id].shared = true;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no complete host-resident expert layer is eligible. MoE cache is inactive\n", __func__);
            return;
        }
        periodic_enabled = cpu_share == 1.0;
        if (periodic_enabled) periodic_observed_cpu.assign(layers.size() * (size_t) n_expert, 0);

        std::vector<bool> eligible(model.splits.size(), false);
        for (const device & d : devices) {
            if (d.host_bytes && d.model_device >= 0 && (size_t) d.model_device < eligible.size()) {
                eligible[d.model_device] = true;
            }
        }
        const std::vector<double> shares = llama_moe_cache_detail::device_shares(model.splits, eligible);
        for (device & d : devices) {
            d.split = d.model_device >= 0 && (size_t) d.model_device < shares.size() ? shares[d.model_device] : 0.0;
        }

        double split_sum = 0.0;
        for (const device & d : devices) if (d.host_bytes) split_sum += d.split;
        if (split_sum <= 0.0) {
            for (device & d : devices) if (d.host_bytes) d.split = 1.0;
            split_sum = std::count_if(devices.begin(), devices.end(), [](const device & d) { return d.host_bytes != 0; });
        }
        for (group & g : groups) {
            const size_t n_parts = g.ref.size();
            g.bank_part_stride.assign(n_parts, 0);
            for (int32_t il : g.layers) {
                const auto exps = experts_of(model.layers[il]);
                for (size_t ip = 0; ip < n_parts; ++ip) {
                    if (exps[ip]->nb[2] > g.bank_part_stride[ip]) {
                        g.bank_part_stride[ip] = exps[ip]->nb[2];
                    }
                }
            }
            if (g.mixed_quant) {
                for (size_t ip = 0; ip < n_parts; ++ip) {
                    g.bank_part_stride[ip] = (g.bank_part_stride[ip] + 255u) & ~size_t(255);
                }
            }
        }
        auto alloc_size = [&](const group & g, int32_t slots, int32_t zeros) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.device].buft);
            size_t total = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const size_t part_stride = g.bank_part_stride[ip];
                const size_t rows = (size_t) slots + (size_t) zeros + 1;
                if (rows > SIZE_MAX / part_stride) return SIZE_MAX;
                const size_t bytes = part_stride * rows;
                if (bytes > SIZE_MAX - alignment) return SIZE_MAX;
                const size_t padded = GGML_PAD(bytes, alignment);
                if (padded > SIZE_MAX - total) return SIZE_MAX;
                total += padded;
            }
            return total;
        };

        size_t host_layer_count = 0;
        std::vector<size_t> device_tensor_counts(devices.size(), 0);
        for (group & g : groups) {
            const device & d = devices[g.device];
            const size_t budget = (size_t) ((double) size * d.split / split_sum * g.host_bytes / d.host_bytes);
            const int32_t n_expert = (int32_t) g.ref[0]->ne[2];
            const int32_t max_slots = (int32_t) std::min<size_t>(INT32_MAX, g.n_owners * (size_t) n_expert);
            if (cpu_share_q16 != 0 && n_expert_used <= llama_moe_cache_policy_detail::state::max_zero_slots) {
                g.zero_slots = n_expert_used;
                while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1, g.zero_slots) <= budget) ++g.n_slots;
                g.cpu_share_enabled = g.n_slots >= n_expert_used;
            }
            if (!g.cpu_share_enabled) {
                const char * env_smm = std::getenv("JT_SPEC_CACHE_MAX_MISSES");
                const char * env_sar = std::getenv("JT_SPEC_ADMIT_MAX_RANK");
                const char * env_srp = std::getenv("JT_SPEC_RANK_PRIORITY");
                if (env_smm) {
                    spec_cache_max_misses = std::atoi(env_smm);
                    spec_manual_override = true;
                }
                if (env_sar) {
                    spec_admit_max_rank = std::atoi(env_sar);
                    spec_manual_override = true;
                }
                if (env_srp) {
                    spec_rank_priority = std::atoi(env_srp) != 0;
                    spec_manual_override = true;
                }
                if (const char * env_zs = std::getenv("JT_ZERO_SKIP"); env_zs && *env_zs) {
                    zero_skip_enabled = std::atoi(env_zs) != 0;
                }
                if (const char * env_amr = std::getenv("JT_CACHE_ADMIT_MAX_RANK")) {
                    cache_admit_max_rank = std::atoi(env_amr);
                }
                if (const char * env_pel = std::getenv("JT_CACHE_PROTECT_EDGE_LAYERS")) {
                    cache_protect_edge_layers = std::max(0, std::atoi(env_pel));
                }
                if (const char * env_nram = std::getenv("JT_NVME_RAM_MIB")) {
                    const long long mib = std::atoll(env_nram);
                    nvme_ram_budget_bytes = mib > 0 ? (size_t) mib * 1048576ULL : 0ULL;
                }
                if (const char * env_npf = std::getenv("JT_NVME_PREFETCH")) {
                    nvme_prefetch_max = std::atoi(env_npf);
                }
                if (const char * env_ntau = std::getenv("JT_NVME_PREFETCH_TAU")) {
                    nvme_pf_margin_tau = std::strtof(env_ntau, nullptr);
                }
                if (const char * env_nrd = std::getenv("JT_NVME_RD_ADMIT_MAX_RANK")) {
                    nvme_rd_admit_max_rank = std::atoi(env_nrd);
                }
                if (const char * env_ndbg = std::getenv("JT_NVME_DEBUG")) {
                    nvme_debug = std::atoi(env_ndbg) != 0;
                }
                const bool has_depth_rd_sched = []() {
                    const char * e = std::getenv("JT_DEPTH_RD_SCHEDULE");
                    return e && *e;
                }();
                const bool need_zero_slots =
                    (jt_auto && !spec_manual_override) ||
                    (spec_cache_max_misses >= 0) ||
                    (spec_admit_max_rank >= 0) ||
                    has_depth_rd_sched ||
                    (cache_admit_max_rank > 0 && cache_admit_max_rank < n_expert_used) ||
                    (model.has_nvme_experts() && nvme_rd_admit_max_rank > 0 && nvme_rd_admit_max_rank < n_expert_used);
                g.zero_slots = (need_zero_slots &&
                        n_expert_used <= llama_moe_cache_policy_detail::state::max_zero_slots)
                    ? n_expert_used : 0;
                g.n_slots = 0;
                while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1, g.zero_slots) <= budget) ++g.n_slots;
            }
            for (int32_t il : g.layers) {
                if (first_cached_layer < 0 || il < first_cached_layer) first_cached_layer = il;
                if (last_cached_layer  < 0 || il > last_cached_layer)  last_cached_layer  = il;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: cache budget leaves %zu expert layers uncached because they cannot hold one token\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.coverage = (g.n_owners > 0 && n_expert > 0)
                    ? (double) g.n_slots / ((double) g.n_owners * (double) n_expert)
                    : 0.0;
            total_cached_layers += (int32_t) g.layers.size();
            g.cache.init((int32_t) layers.size(), n_expert, g.n_slots,
                    policy == LLAMA_MOE_CACHE_POLICY_CLASSLRU ? llama_moe_cache_policy_detail::kind::classlru : llama_moe_cache_policy_detail::kind::lru);
            // determine streaming prefill eligibility and tile size before sizing ggml metadata contexts
            const bool types_stream_ok = std::all_of(g.ref.begin(), g.ref.end(), [](const ggml_tensor * t) {
                return t->type != GGML_TYPE_NVFP4_KS && t->type != GGML_TYPE_F8_E4M3_KS && t->type != GGML_TYPE_F8_E4M3_B128;
            });
            const bool base_stream_ok = prefill_stream_enabled && !g.cpu_share_enabled &&
                    n_expert > 0 && types_stream_ok && model.nt_exact_map.empty()
#ifdef GGML_USE_CUDA
                    && d.backend != nullptr && ggml_backend_is_cuda(d.backend)
#else
                    && false
#endif
                    ;
            if (base_stream_ok) {
                int32_t tile_e = 0;
                if (prefill_tile_experts_cfg > 0) {
                    tile_e = std::clamp<int32_t>(prefill_tile_experts_cfg, 16, n_expert);
                    if (g.n_slots < tile_e) tile_e = g.n_slots;
                } else if (g.n_slots >= 2 * n_expert) {
                    tile_e = n_expert;
                } else {
                    static constexpr int32_t k_tiles[] = { 2, 3, 4, 6, 8 };
                    for (int32_t nt : k_tiles) {
                        const int32_t cand = (n_expert + nt - 1) / nt;
                        if (cand >= 16 && 2 * cand <= g.n_slots) {
                            tile_e = cand;
                            break;
                        }
                    }
                    if (tile_e == 0 && g.n_slots >= 16) {
                        tile_e = std::min<int32_t>(n_expert, g.n_slots);
                    }
                }
                if (tile_e >= 16 && g.n_slots >= tile_e) {
                    g.stream_eligible       = true;
                    g.stream_tile_experts   = tile_e;
                    g.stream_n_tiles        = (n_expert + tile_e - 1) / tile_e;
                    g.stream_double_buf     = (g.n_slots >= 2 * tile_e);
                    g.stream_reserved_slots = g.stream_double_buf ? (2 * tile_e) : tile_e;
                    g.stream_warm_slots     = g.n_slots - g.stream_reserved_slots;
                }
            }
            const size_t n_cols_parts = std::count_if(g.ref.begin(), g.ref.end(), [&](const ggml_tensor * t) { return is_nt_cols_view(t); });
            device_tensor_counts[g.device] += g.ref.size() * (1 + (size_t) g.n_owners * (g.stream_eligible ? 3u : 1u)) +
                    n_cols_parts * g.n_owners + (cache_router_bias_enabled ? (size_t) g.n_owners : 0u);
            host_layer_count += g.layers.size() * (g.cpu_share_enabled ? 5u : 1u) +
                    ((g.stream_eligible && g.stream_n_tiles > 1) ? g.layers.size() * (size_t) g.stream_n_tiles : 0u);
        }
        if (host_layer_count == 0) throw std::runtime_error("MoE cache budget is too small to hold one token");

        auto make_ctx = [](size_t n_tensors) {
            ggml_init_params params = { n_tensors * ggml_tensor_overhead(), nullptr, true };
            ggml_context_ptr ctx(ggml_init(params));
            if (!ctx) throw std::runtime_error("failed to create MoE cache tensor metadata");
            return ctx;
        };
        auto make_typed_bank_view_3d = [](ggml_context * ctx, ggml_tensor * bank, const ggml_tensor * tmpl,
                int64_t ne2, size_t nb2, size_t byte_offset) {
            if (bank->type == tmpl->type) {
                return ggml_view_3d(ctx, bank, tmpl->ne[0], tmpl->ne[1], ne2, tmpl->nb[1], nb2, byte_offset);
            }
            GGML_ASSERT(byte_offset + (size_t) ne2 * nb2 <= ggml_nbytes(bank));
            ggml_tensor * v = ggml_view_1d(ctx, bank, 1, byte_offset);
            v->type  = tmpl->type;
            v->ne[0] = tmpl->ne[0];
            v->ne[1] = tmpl->ne[1];
            v->ne[2] = ne2;
            v->ne[3] = 1;
            v->nb[0] = ggml_type_size(tmpl->type);
            v->nb[1] = tmpl->nb[1];
            v->nb[2] = nb2;
            v->nb[3] = nb2 * (size_t) ne2;
            return v;
        };
        for (size_t id = 0; id < devices.size(); ++id) if (device_tensor_counts[id]) devices[id].ctx = make_ctx(device_tensor_counts[id]);
        ctx_host = make_ctx(host_layer_count);
        const auto buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (group & g : groups) {
            if (g.n_slots == 0) continue;
            auto & d = devices[g.device];
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = nullptr;
                if (g.mixed_quant) {
                    bank = ggml_new_tensor_2d(d.ctx.get(), GGML_TYPE_I8,
                            (int64_t) g.bank_part_stride[ip],
                            (int64_t) (g.n_slots + g.zero_slots + 1));
                } else {
                    bank = ggml_new_tensor_3d(d.ctx.get(), t->type, t->ne[0], t->ne[1],
                            g.n_slots + g.zero_slots + 1);
                    if (bank->nb[2] != t->nb[2]) throw std::runtime_error("MoE cache expert layout is not contiguous by expert");
                }
                ggml_format_name(bank, "moe_cache.%s", t->name);
                g.banks.push_back(bank);
            }
            for (size_t gi = 0; gi < g.layers.size(); ++gi) {
                const int32_t il = g.layers[gi];
                layer & l = layers[il];
                l.group = (int32_t) (&g - groups.data());
                l.stream_idx = (int32_t) gi;
                l.next_stream_il = (gi + 1 < g.layers.size()) ? g.layers[gi + 1] : -1;
                l.experts = experts_of(model.layers[il]);
                if (l.owner != il) {
                    // Owner comes first in g.layers; reuse its cached and streaming views.
                    const layer & o = layers[l.owner];
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        auto it_binding = bindings.find(o.experts[ip]);
                        GGML_ASSERT(it_binding != bindings.end());
                        bindings[l.experts[ip]] = it_binding->second;
                    }
                    l.stream_views[0] = o.stream_views[0];
                    l.stream_views[1] = o.stream_views[1];
                    l.router_bias = o.router_bias;
                } else {
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        ggml_tensor * bank = g.banks[ip];
                        ggml_tensor * orig = l.experts[ip];
                        ggml_tensor * cached = make_typed_bank_view_3d(d.ctx.get(), bank, orig,
                                g.n_slots + g.zero_slots, g.bank_part_stride[ip], 0);
                        if (cached->type == GGML_TYPE_NVFP4_KS || cached->type == GGML_TYPE_F8_E4M3_KS || cached->type == GGML_TYPE_F8_E4M3_B128) {
                            ggml_set_input_scale(cached, ggml_get_input_scale(orig));
                        }
                        ggml_format_name(cached, "moe_cache.%s", orig->name);
                        bindings[orig] = { il, (int32_t) ip, cached };
                        if (is_nt_cols_view(orig)) {
                            ggml_tensor * cached_2d = ggml_view_2d(d.ctx.get(), bank, bank->ne[0], g.n_slots + g.zero_slots,
                                    g.bank_part_stride[ip], 0);
                            ggml_format_name(cached_2d, "moe_cache.%s", orig->name);
                            bindings[orig->view_src] = { il, (int32_t) ip, cached_2d };
                        }
                    }
                    if (g.stream_eligible) {
                        // per-layer streaming views tightly packed at orig->nb[2] inside bank 0 / bank 1
                        for (int b = 0; b < 2; ++b) {
                            const size_t slot_off = (b == 1 && g.stream_double_buf) ? (size_t) g.stream_tile_experts : 0u;
                            l.stream_views[b].reserve(l.experts.size());
                            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                                ggml_tensor * bank = g.banks[ip];
                                ggml_tensor * orig = l.experts[ip];
                                ggml_tensor * sv = make_typed_bank_view_3d(d.ctx.get(), bank, orig,
                                        g.stream_tile_experts, orig->nb[2], slot_off * g.bank_part_stride[ip]);
                                ggml_format_name(sv, "moe_stream%d.%s", b, orig->name);
                                l.stream_views[b].push_back(sv);
                            }
                        }
                    }
                    if (cache_router_bias_enabled && il >= 0 && (size_t) il < cache_router_layer_mask.size() && cache_router_layer_mask[(size_t) il]) {
                        l.router_bias = ggml_new_tensor_1d(d.ctx.get(), GGML_TYPE_F32, g.ref[0]->ne[2]);
                        ggml_format_name(l.router_bias, "moe_cache.router_bias-%d", il);
                    }
                }
                if (l.owner != il) {
                    ggml_tensor * owner_map = layers[l.owner].slot_map;
                    l.slot_map = ggml_view_2d(ctx_host.get(), owner_map, owner_map->ne[0], owner_map->ne[1],
                            owner_map->nb[1], 0);
                } else {
                    l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                }
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = il;
                if (g.stream_eligible && g.stream_n_tiles > 1) {
                    l.tile_slot_maps.resize((size_t) g.stream_n_tiles, nullptr);
                    for (int32_t ti = 0; ti < g.stream_n_tiles; ++ti) {
                        ggml_tensor * tm = nullptr;
                        if (l.owner != il) {
                            ggml_tensor * owner_tm = layers[l.owner].tile_slot_maps[(size_t) ti];
                            tm = ggml_view_2d(ctx_host.get(), owner_tm, owner_tm->ne[0], owner_tm->ne[1],
                                    owner_tm->nb[1], 0);
                        } else {
                            tm = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                            buf_host_size += GGML_PAD(ggml_nbytes(tm), alignment_host);
                        }
                        ggml_format_name(tm, "moe_cache.tile_map-%d-%d", il, ti);
                        l.tile_slot_maps[(size_t) ti] = tm;
                        tile_of[tm] = { il, ti };
                    }
                }
                if (g.cpu_share_enabled) {
                    l.gpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    l.gpu_bias_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    l.cpu_bias_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.gpu_map, "moe_cache.gpu_map-%d", il);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    ggml_format_name(l.gpu_bias_map, "moe_cache.gpu_bias_map-%d", il);
                    ggml_format_name(l.cpu_bias_map, "moe_cache.cpu_bias_map-%d", il);
                    share_map_of[l.gpu_map] = il;
                    share_map_of[l.cpu_map] = il;
                    share_map_of[l.gpu_bias_map] = il;
                    share_map_of[l.cpu_bias_map] = il;
                    for (ggml_tensor * map : {l.gpu_map, l.cpu_map, l.gpu_bias_map, l.cpu_bias_map}) {
                        buf_host_size += GGML_PAD(ggml_nbytes(map), alignment_host);
                    }
                }
            }
            d.buffer_size += alloc_size(g, g.n_slots, g.zero_slots);
        }

        for (device & d : devices) {
            if (!d.ctx) continue;
            d.buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(d.ctx.get(), d.buft));
            if (!d.buffer) throw std::runtime_error("failed to allocate MoE cache buffers");
            ggml_backend_buffer_clear(d.buffer.get(), 0);
            d.buffer_size = ggml_backend_buffer_get_size(d.buffer.get());
        }
        buf_host.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_host.get(), buft_host));
        if (!buf_host) throw std::runtime_error("failed to allocate MoE cache slot maps");
        ggml_backend_buffer_clear(buf_host.get(), 0xff);
        buf_host_size = ggml_backend_buffer_get_size(buf_host.get());
        // Non-owner views alias their owner's map, so every index is valid.
        for (group & g : groups) for (int32_t il : g.layers) {
            g.cache.slot_map[il] = (int32_t *) layers[il].slot_map->data;
        }
        for (layer & l : layers) if (l.gpu_bias_map) {
            const int32_t n_expert = (int32_t) l.gpu_bias_map->ne[1];
            std::fill((int32_t *) l.gpu_bias_map->data, (int32_t *) l.gpu_bias_map->data + n_expert, n_expert);
            std::fill((int32_t *) l.cpu_bias_map->data, (int32_t *) l.cpu_bias_map->data + n_expert, n_expert);
        }
        for (device & d : devices) if (d.buffer) ggml_backend_buffer_set_usage(d.buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (buf_host) ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (size_t i = 0; i < devices.size(); ++i) {
            const device & d = devices[i];
            if (!d.host_bytes || !d.buffer_size) continue;
            LLAMA_LOG_INFO("%s: %s MoE cache uses %.2f MiB for %.2f MiB of host experts\n", __func__,
                    ggml_backend_buft_name(d.buft), d.buffer_size / 1048576.0, d.host_bytes / 1048576.0);
            size_t n_visits = 0;
            size_t n_owners = 0;
            for (const group & g : groups) if (g.device == (int32_t) i && g.n_slots) {
                LLAMA_LOG_INFO("%s: %d layer(s), %d expert slots (%.1f%% coverage)\n", __func__,
                        g.n_owners, g.n_slots, 100.0*g.n_slots/(g.n_owners*g.ref[0]->ne[2]));
                n_visits += g.layers.size();
                n_owners += g.n_owners;
                if (g.cpu_share_enabled) {
                    LLAMA_LOG_INFO("%s: CPU-share bank rows per layer: real=%d zero=%d guard=1; requested effective share=%.6f\n",
                            __func__, g.n_slots, g.zero_slots, cpu_share_q16 / 65536.0);
                }
            }
            if (d.shared) {
                LLAMA_LOG_INFO("%s: %zu layer visits read the experts of %zu layers, one cache entry per expert\n",
                        __func__, n_visits, n_owners);
            }
        }
        LLAMA_LOG_INFO("%s: active MoE cache policy: %s\n", __func__,
                policy == LLAMA_MOE_CACHE_POLICY_CLASSLRU ? "classlru" : "lru");
        // set up 3-tier NVMe io_uring + pinned RAM LRU
        if (model.has_nvme_experts()) {
            size_t total_nvme_host_bytes = 0;
            for (group & g : groups) {
                if (g.n_slots <= 0 || g.layers.empty()) continue;
                bool any_nvme = false;
                for (int32_t il : g.layers) {
                    layer & l = layers[(size_t) il];
                    bool layer_nvme = !l.experts.empty();
                    for (const ggml_tensor * w : l.experts) {
                        if (!model.nvme_expert_locs.count(w)) { layer_nvme = false; break; }
                    }
                    if (layer_nvme) {
                        l.nvme_locs.clear();
                        l.nvme_locs.reserve(l.experts.size());
                        for (const ggml_tensor * w : l.experts) {
                            l.nvme_locs.push_back(model.nvme_expert_locs.at(w));
                        }
                        any_nvme = true;
                    }
                }
                if (any_nvme) {
                    g.nvme_backed = true;
                    total_nvme_host_bytes += g.host_bytes;
                }
            }
            if (total_nvme_host_bytes > 0) {
                struct epack_header_v1 {
                    char     magic[8];
                    uint32_t version;
                    uint32_t n_layers;
                    uint32_t n_expert;
                    uint32_t n_parts;
                    uint64_t record_stride;
                    uint64_t data_offset;
                    uint64_t read_len;
                    uint64_t part_sizes[4];
                    uint64_t part_offs[4];
                };
                struct epack_header_v2 {
                    char     magic[8];
                    uint32_t version;
                    uint32_t n_layers;
                    uint32_t n_expert;
                    uint32_t max_parts;
                    uint64_t table_offset;
                    uint64_t data_offset;
                    uint64_t max_read_len;
                    uint64_t max_record_stride;
                };
                struct epack_layer_desc_v2 {
                    uint32_t n_parts;
                    uint32_t read_len;
                    uint64_t layer_offset;
                    uint64_t record_stride;
                    uint64_t part_sizes[4];
                    uint64_t part_offs[4];
                };
                static_assert(sizeof(epack_layer_desc_v2) == 88, "epack_layer_desc_v2 size mismatch");
                struct parsed_epack_layer {
                    uint32_t n_parts = 0;
                    uint32_t read_len = 0;
                    uint64_t layer_offset = 0;
                    uint64_t record_stride = 0;
                    uint64_t part_sizes[4] = {};
                    uint64_t part_offs[4] = {};
                };
                struct parsed_epack {
                    bool     valid = false;
                    uint32_t version = 0;
                    uint32_t n_layers = 0;
                    uint32_t n_expert = 0;
                    uint32_t max_parts = 0;
                    uint64_t max_read_len = 0;
                    std::vector<parsed_epack_layer> layers;
                };
                auto load_epack_file = [](const char * path, parsed_epack & out) -> bool {
                    out = {};
                    FILE * fp = std::fopen(path, "rb");
                    if (!fp) return false;
                    char magic[8] = {};
                    const bool read_magic = (std::fread(magic, 8, 1, fp) == 1);
                    std::fseek(fp, 0, SEEK_SET);
                    if (read_magic && std::memcmp(magic, "JTEPK001", 8) == 0) {
                        epack_header_v1 h = {};
                        if (std::fread(&h, sizeof(h), 1, fp) == 1 &&
                                h.version == 1 && h.n_parts > 0 && h.n_parts <= 4 &&
                                h.n_layers > 0 && h.n_expert > 0 &&
                                (h.data_offset & 4095u) == 0 && (h.record_stride & 4095u) == 0 &&
                                (h.read_len & 4095u) == 0 && h.read_len <= h.record_stride) {
                            out.valid        = true;
                            out.version      = 1;
                            out.n_layers     = h.n_layers;
                            out.n_expert     = h.n_expert;
                            out.max_parts    = h.n_parts;
                            out.max_read_len = h.read_len;
                            out.layers.resize(h.n_layers);
                            for (uint32_t il = 0; il < h.n_layers; ++il) {
                                auto & d = out.layers[il];
                                d.n_parts       = h.n_parts;
                                d.read_len      = (uint32_t) h.read_len;
                                d.layer_offset  = h.data_offset + (uint64_t) il * (uint64_t) h.n_expert * h.record_stride;
                                d.record_stride = h.record_stride;
                                for (size_t ip = 0; ip < 4; ++ip) {
                                    d.part_sizes[ip] = h.part_sizes[ip];
                                    d.part_offs[ip]  = h.part_offs[ip];
                                }
                            }
                        }
                    } else if (read_magic && std::memcmp(magic, "JTEPK002", 8) == 0) {
                        epack_header_v2 h = {};
                        if (std::fread(&h, sizeof(h), 1, fp) == 1 &&
                                h.version == 2 && h.max_parts > 0 && h.max_parts <= 4 &&
                                h.n_layers > 0 && h.n_expert > 0 &&
                                (h.table_offset & 4095u) == 0 && (h.data_offset & 4095u) == 0 &&
                                (h.max_read_len & 4095u) == 0) {
                            std::vector<epack_layer_desc_v2> raw(h.n_layers);
                            if (std::fseek(fp, (long) h.table_offset, SEEK_SET) == 0 &&
                                    std::fread(raw.data(), sizeof(epack_layer_desc_v2), h.n_layers, fp) == h.n_layers) {
                                bool ok = true;
                                out.layers.resize(h.n_layers);
                                for (uint32_t il = 0; il < h.n_layers; ++il) {
                                    const auto & r = raw[il];
                                    if (r.n_parts == 0) continue;
                                    if (r.n_parts > 4 || (r.layer_offset & 4095u) != 0 ||
                                            (r.record_stride & 4095u) != 0 || (r.read_len & 4095u) != 0 ||
                                            r.read_len > r.record_stride) {
                                        ok = false;
                                        break;
                                    }
                                    auto & d = out.layers[il];
                                    d.n_parts       = r.n_parts;
                                    d.read_len      = r.read_len;
                                    d.layer_offset  = r.layer_offset;
                                    d.record_stride = r.record_stride;
                                    for (size_t ip = 0; ip < 4; ++ip) {
                                        d.part_sizes[ip] = r.part_sizes[ip];
                                        d.part_offs[ip]  = r.part_offs[ip];
                                    }
                                }
                                if (ok) {
                                    out.valid        = true;
                                    out.version      = 2;
                                    out.n_layers     = h.n_layers;
                                    out.n_expert     = h.n_expert;
                                    out.max_parts    = h.max_parts;
                                    out.max_read_len = h.max_read_len;
                                }
                            }
                        }
                    }
                    std::fclose(fp);
                    return out.valid;
                };
                parsed_epack ep_parsed;
                bool have_epack = false;
                uint16_t ep_file_idx = 0;
                std::vector<std::string> nvme_paths = model.nvme_file_paths;
                if (const char * env_ep = std::getenv("JT_NVME_EPACK"); env_ep && *env_ep) {
                    if (load_epack_file(env_ep, ep_parsed)) {
                        ep_file_idx = (uint16_t) nvme_paths.size();
                        nvme_paths.emplace_back(env_ep);
                        have_epack = true;
                    } else {
                        LLAMA_LOG_WARN("jt_nvme: invalid or unreadable JT_NVME_EPACK=%s (falling back to GGUF)\n", env_ep);
                    }
                }
                if (!nvme_ring.init(nvme_paths, 256, true)) {
                    throw std::runtime_error("jt_nvme: failed to initialize NVMe io_uring reader");
                }
                if (nvme_uring_fixed) {
                    nvme_was_fixed_fd = nvme_ring.register_files();
                }
                if (stripe_ratio > 0.0f) {
                    if (const char * env_sf = std::getenv("JT_NVME_STRIPE_FILE"); env_sf && *env_sf) {
                        if (FILE * sfp = std::fopen(env_sf, "rb")) {
                            stripe_file_header shdr = {};
                            if (std::fread(&shdr, sizeof(shdr), 1, sfp) == 1 &&
                                    std::memcmp(shdr.magic, "JTSTRP01", 8) == 0 &&
                                    shdr.version == 1 &&
                                    shdr.slab_mib == (uint32_t) prefill_slab_mib &&
                                    shdr.n_entries > 0 &&
                                    (shdr.data_offset & 4095u) == 0) {
                                std::vector<stripe_entry> raw_entries(shdr.n_entries);
                                if (std::fseek(sfp, 4096, SEEK_SET) == 0 &&
                                        std::fread(raw_entries.data(), sizeof(stripe_entry), shdr.n_entries, sfp) == shdr.n_entries) {
                                    if (stripe_ring.init({ std::string(env_sf) }, 128, true)) {
                                        if (nvme_uring_fixed) {
                                            stripe_was_fixed_fd = stripe_ring.register_files();
                                        }
                                        stripe_layer_entries.assign(layers.size(), {});
                                        for (const auto & e : raw_entries) {
                                            if (e.layer_id < stripe_layer_entries.size() && (e.dst_offs & 4095u) == 0) {
                                                stripe_layer_entries[e.layer_id].push_back(e);
                                            }
                                        }
                                        for (auto & vec : stripe_layer_entries) {
                                            std::sort(vec.begin(), vec.end(), [](const stripe_entry & a, const stripe_entry & b) {
                                                if (a.part_idx != b.part_idx) return a.part_idx < b.part_idx;
                                                return a.src_align_offs < b.src_align_offs;
                                            });
                                        }
                                        stripe_cqe_buf.reserve(64);
                                        stripe_enabled = true;
                                        LLAMA_LOG_INFO("jt_nvme_stripe: enabled file=%s entries=%u ratio=%.3f qd=%d slab_mib=%u uring=%d direct=%d fixed_fd=%d\n",
                                                env_sf, shdr.n_entries, (double) stripe_ratio, stripe_qd, shdr.slab_mib,
                                                (int) stripe_ring.is_uring(), (int) stripe_ring.is_direct(), (int) stripe_was_fixed_fd);
                                    } else {
                                        LLAMA_LOG_WARN("jt_nvme_stripe: failed to init secondary io_uring for %s (continuing single-drive)\n", env_sf);
                                    }
                                } else {
                                    LLAMA_LOG_WARN("jt_nvme_stripe: failed reading %u stripe entries from %s\n", shdr.n_entries, env_sf);
                                }
                            } else {
                                LLAMA_LOG_WARN("jt_nvme_stripe: invalid header or slab_mib mismatch in %s (expected slab_mib=%d)\n",
                                        env_sf, prefill_slab_mib);
                            }
                            std::fclose(sfp);
                        } else {
                            LLAMA_LOG_WARN("jt_nvme_stripe: cannot open JT_NVME_STRIPE_FILE=%s (continuing single-drive)\n", env_sf);
                        }
                    }
                }
                parsed_epack dec_ep_parsed;
                bool have_dec_epack = false;
                std::string dec_ep_path;
                if (have_epack) {
                    if (const char * env_dse = std::getenv("JT_NVME_DECODE_STRIPE_EPACK"); env_dse && *env_dse) {
                        if (load_epack_file(env_dse, dec_ep_parsed)) {
                            if (decode_stripe_ring.init({ std::string(env_dse) }, 256, true)) {
                                if (nvme_uring_fixed) {
                                    decode_stripe_was_fixed_fd = decode_stripe_ring.register_files();
                                }
                                decode_stripe_cqe_buf.reserve(128);
                                have_dec_epack = true;
                                dec_ep_path = env_dse;
                            } else {
                                LLAMA_LOG_WARN("jt_nvme_decode_stripe: failed to init secondary io_uring for %s (continuing single-drive)\n", env_dse);
                            }
                        } else {
                            LLAMA_LOG_WARN("jt_nvme_decode_stripe: invalid or unreadable header in %s (ignoring)\n", env_dse);
                        }
                    }
                }
                nvme_enabled = true;
                nvme_was_uring = nvme_ring.is_uring();
                nvme_was_direct = nvme_ring.is_direct();
                nvme_meta_pool.resize(512);
                nvme_meta_free.reserve(512);
                for (size_t k = 512; k > 0; --k) nvme_meta_free.push_back((uint16_t) (k - 1));
                nvme_cqe_buf.reserve(128);

                std::vector<uint8_t> pin_layer_mask(layers.size(), 0);
                if (const char * env_pin = std::getenv("JT_NVME_PIN_LAYERS"); env_pin && *env_pin) {
                    const char * p = env_pin;
                    while (*p) {
                        while (*p == ',' || *p == ' ' || *p == ';') ++p;
                        if (!*p) break;
                        char * end1 = nullptr;
                        long a = std::strtol(p, &end1, 10);
                        if (end1 == p) break;
                        long b = a;
                        if (*end1 == '-') {
                            char * end2 = nullptr;
                            b = std::strtol(end1 + 1, &end2, 10);
                            p = end2;
                        } else {
                            p = end1;
                        }
                        for (long l = std::max<long>(0, a); l <= std::min<long>((long) layers.size() - 1, b); ++l) {
                            pin_layer_mask[(size_t) l] = 1;
                        }
                    }
                }

                for (group & g : groups) {
                    if (!g.nvme_backed) continue;
                    const size_t n_parts = g.banks.size();
                    const int32_t ne_g = (int32_t) g.ref[0]->ne[2];
                    bool use_ep = false;
                    uint64_t grp_max_read_len = 0;
                    if (have_epack && (uint32_t) layers.size() == ep_parsed.n_layers &&
                            (uint32_t) ne_g == ep_parsed.n_expert) {
                        use_ep = true;
                        for (int32_t il : g.layers) {
                            const layer & ly = layers[(size_t) il];
                            if ((uint32_t) ly.owner >= ep_parsed.n_layers) { use_ep = false; break; }
                            const auto & desc = ep_parsed.layers[(size_t) ly.owner];
                            if ((size_t) desc.n_parts != n_parts) { use_ep = false; break; }
                            for (size_t ip = 0; ip < n_parts; ++ip) {
                                if (ly.experts[ip]->nb[2] != desc.part_sizes[ip]) { use_ep = false; break; }
                            }
                            if (!use_ep) break;
                            if (desc.read_len > grp_max_read_len) grp_max_read_len = desc.read_len;
                        }
                    }
                    g.ram_part_stride.resize(n_parts);
                    g.ram_part_offset.resize(n_parts);
                    size_t per_slot_bytes = 0;
                    if (use_ep) {
                        const auto & ref_desc = ep_parsed.layers[(size_t) layers[(size_t) g.layers[0]].owner];
                        g.epack_enabled       = true;
                        g.epack_file_idx      = ep_file_idx;
                        g.epack_data_offset   = ref_desc.layer_offset;
                        g.epack_record_stride = ref_desc.record_stride;
                        g.epack_read_len      = (uint32_t) grp_max_read_len;
                        g.epack_slot_stride   = (size_t) ((grp_max_read_len + 4095u) & ~4095u);
                        g.epack_part_offs.resize(n_parts);
                        for (size_t ip = 0; ip < n_parts; ++ip) {
                            g.epack_part_offs[ip] = (size_t) ref_desc.part_offs[ip];
                            g.ram_part_stride[ip] = g.epack_slot_stride;
                            g.ram_part_offset[ip] = g.epack_part_offs[ip];
                        }
                        for (int32_t il : g.layers) {
                            layer & ly = layers[(size_t) il];
                            const auto & desc = ep_parsed.layers[(size_t) ly.owner];
                            ly.epack_enabled       = true;
                            ly.epack_layer_offset  = desc.layer_offset;
                            ly.epack_record_stride = desc.record_stride;
                            ly.epack_read_len      = desc.read_len;
                            for (size_t ip = 0; ip < n_parts; ++ip) {
                                ly.epack_part_offs[ip] = (size_t) desc.part_offs[ip];
                            }
                        }
                        per_slot_bytes = g.epack_slot_stride;
                        nvme_was_epack = true;
                        if (have_dec_epack &&
                                dec_ep_parsed.n_layers == ep_parsed.n_layers &&
                                dec_ep_parsed.n_expert == ep_parsed.n_expert) {
                            bool layout_match = true;
                            for (int32_t il : g.layers) {
                                const int32_t ow = layers[(size_t) il].owner;
                                const auto & d0 = ep_parsed.layers[(size_t) ow];
                                const auto & d1 = dec_ep_parsed.layers[(size_t) ow];
                                if (d1.n_parts != d0.n_parts || d1.read_len > g.epack_slot_stride) {
                                    layout_match = false;
                                    break;
                                }
                                for (size_t ip = 0; ip < n_parts; ++ip) {
                                    if (d1.part_sizes[ip] != d0.part_sizes[ip] || d1.part_offs[ip] != d0.part_offs[ip]) {
                                        layout_match = false;
                                        break;
                                    }
                                }
                                if (!layout_match) break;
                            }
                            if (layout_match) {
                                const auto & dec_ref = dec_ep_parsed.layers[(size_t) layers[(size_t) g.layers[0]].owner];
                                g.decode_stripe_enabled       = true;
                                g.decode_stripe_data_offset   = dec_ref.layer_offset;
                                g.decode_stripe_record_stride = dec_ref.record_stride;
                                g.decode_stripe_read_len      = dec_ref.read_len;
                                for (int32_t il : g.layers) {
                                    layer & ly = layers[(size_t) il];
                                    const auto & d1 = dec_ep_parsed.layers[(size_t) ly.owner];
                                    ly.decode_stripe_enabled       = true;
                                    ly.decode_stripe_layer_offset  = d1.layer_offset;
                                    ly.decode_stripe_record_stride = d1.record_stride;
                                    ly.decode_stripe_read_len      = d1.read_len;
                                }
                                decode_stripe_enabled = true;
                            }
                        }
                    } else {
                        for (size_t ip = 0; ip < n_parts; ++ip) {
                            // extra 4k headroom for O_DIRECT head_pad alignment
                            const size_t s = ((g.bank_part_stride[ip] + 4096u + 4095u) & ~size_t(4095));
                            g.ram_part_stride[ip] = s;
                            per_slot_bytes += s;
                        }
                    }
                    const int32_t max_ram_slots = (int32_t) std::min<size_t>(INT32_MAX, (size_t) g.n_owners * (size_t) ne_g);
                    // enough slots so a T=32 ubatch + lookahead won't deadlock
                    const int32_t min_ram_slots = std::min<int32_t>(max_ram_slots,
                            std::max<int32_t>(64, std::min<int32_t>(ne_g, (int32_t) (32 * n_expert_used)) + 32));
                    const size_t g_ram_budget = (size_t) ((double) nvme_ram_budget_bytes *
                            ((double) g.host_bytes / (double) total_nvme_host_bytes));
                    int32_t want_slots = per_slot_bytes > 0 ? (int32_t) (g_ram_budget / per_slot_bytes) : min_ram_slots;
                    const int32_t total_ram_slots = std::clamp<int32_t>(want_slots, min_ram_slots, max_ram_slots);

                    std::vector<int32_t> pin_owners;
                    for (int32_t il : g.layers) {
                        if (layers[(size_t) il].owner == il && pin_layer_mask[(size_t) il]) {
                            pin_owners.push_back(il);
                        }
                    }
                    if (!pin_owners.empty()) {
                        size_t max_pin_owners = pin_owners.size();
                        while (max_pin_owners > 0) {
                            const int64_t need_pin = (int64_t) max_pin_owners * (int64_t) ne_g;
                            const bool all_pinned = ((int32_t) max_pin_owners == g.n_owners);
                            const int32_t min_dyn = all_pinned ? 0 : min_ram_slots;
                            if (need_pin + (int64_t) min_dyn <= (int64_t) total_ram_slots) break;
                            --max_pin_owners;
                        }
                        if (max_pin_owners < pin_owners.size()) {
                            LLAMA_LOG_WARN("jt_nvme: RAM budget (%d slots) fits %zu/%zu requested pinned layers while preserving %d dynamic slots; keeping deepest layers\n",
                                    total_ram_slots, max_pin_owners, pin_owners.size(), min_ram_slots);
                            pin_owners.erase(pin_owners.begin(), pin_owners.begin() + (ptrdiff_t) (pin_owners.size() - max_pin_owners));
                        }
                    }
                    g.n_ram_pin_slots = (int32_t) pin_owners.size() * ne_g;
                    g.n_ram_slots = total_ram_slots - g.n_ram_pin_slots;
                    g.n_unpinned_owners = std::max<int32_t>(0, g.n_owners - (int32_t) pin_owners.size());
                    g.ram_pin_base.assign(layers.size(), -1);
                    for (size_t pi = 0; pi < pin_owners.size(); ++pi) {
                        g.ram_pin_base[(size_t) pin_owners[pi]] = g.n_ram_slots + (int32_t) pi * ne_g;
                    }
                    nvme_pin_layers_count += pin_owners.size();
                    nvme_pin_bytes += (size_t) g.n_ram_pin_slots * per_slot_bytes;

                    size_t off = 0;
                    if (use_ep) {
                        off = (size_t) total_ram_slots * g.epack_slot_stride;
                    } else {
                        for (size_t ip = 0; ip < n_parts; ++ip) {
                            g.ram_part_offset[ip] = off;
                            off += (size_t) total_ram_slots * g.ram_part_stride[ip];
                        }
                    }
                    const size_t alloc_bytes = off + 4096u;
#ifdef GGML_USE_CUDA
                    ggml_backend_buffer_type_t ram_buft = ggml_backend_cuda_host_buffer_type();
#else
                    ggml_backend_buffer_type_t ram_buft = ggml_backend_cpu_buffer_type();
#endif
                    g.ram_buffer.reset(ggml_backend_buft_alloc_buffer(ram_buft, alloc_bytes));
                    if (!g.ram_buffer) {
                        throw std::runtime_error("jt_nvme: failed to allocate Tier-2 Pinned-RAM buffer");
                    }
                    uintptr_t raw_addr = (uintptr_t) ggml_backend_buffer_get_base(g.ram_buffer.get());
                    g.ram_base_aligned = (uint8_t *) ((raw_addr + 4095u) & ~uintptr_t(4095));
                    nvme_ram_total_bytes += alloc_bytes;

                    g.ram_cache.init((int32_t) layers.size(), ne_g, g.n_ram_slots,
                            policy == LLAMA_MOE_CACHE_POLICY_CLASSLRU ? llama_moe_cache_policy_detail::kind::classlru : llama_moe_cache_policy_detail::kind::lru);
                    g.ram_slot_map_storage.assign(layers.size() * (size_t) ne_g, -1);
                    for (int32_t il : g.layers) {
                        const int32_t ow = layers[(size_t) il].owner;
                        g.ram_cache.slot_map[(size_t) il] = g.ram_slot_map_storage.data() + (size_t) ow * (size_t) ne_g;
                    }
                    g.ram_head_pad.assign((size_t) total_ram_slots * n_parts, 0);
                    g.ram_slot_inflight.assign((size_t) g.n_ram_slots, 0);
                    g.ram_slot_pending_vram.assign((size_t) g.n_ram_slots, -1);
                    g.ram_slot_h2d_gen.assign((size_t) g.n_ram_slots, 0);
                    g.ram_slot_is_pf.assign((size_t) g.n_ram_slots, 0);

                    const double ram_cov = 100.0 * (double) total_ram_slots / ((double) g.n_owners * (double) ne_g);
                    LLAMA_LOG_INFO("jt_nvme: Tier-2 Pinned-RAM %s: %.2f GiB, %d slots (%d dyn + %d pinned [%zu layers, %.2f GiB], %.1f%% RAM residency, %.2f MiB/slot, %d layers)\n",
                            ggml_backend_buffer_name(g.ram_buffer.get()),
                            alloc_bytes / 1073741824.0, total_ram_slots, g.n_ram_slots, g.n_ram_pin_slots,
                            pin_owners.size(), ((size_t) g.n_ram_pin_slots * per_slot_bytes) / 1073741824.0,
                            ram_cov, per_slot_bytes / 1048576.0, g.n_owners);
                    if (g.n_ram_pin_slots > 0) {
                        nvme_preload_pinned_layers(g);
                    }
                }
                if (decode_stripe_enabled) {
                    LLAMA_LOG_INFO("jt_nvme_decode_stripe: enabled file=%s mode=%s mod=%d uring=%d direct=%d fixed_fd=%d\n",
                            dec_ep_path.c_str(), decode_stripe_mod > 0 ? "mod" : "weighted", decode_stripe_mod,
                            (int) decode_stripe_ring.is_uring(), (int) decode_stripe_ring.is_direct(),
                            (int) decode_stripe_was_fixed_fd);
                } else if (have_dec_epack) {
                    decode_stripe_ring.shutdown();
                    LLAMA_LOG_WARN("jt_nvme_decode_stripe: layout mismatch for %s (continuing single-drive)\n", dec_ep_path.c_str());
                }
            }
        }
        // quick <1ms PCIe H2D calibration on copy stream so prefetch budgets use real DMA latency
        double cov_weighted_sum = 0.0;
        size_t cov_layers_sum = 0;
        size_t largest_group_layers = 0;
        for (group & g : groups) {
            if (g.n_slots <= 0 || g.layers.empty()) continue;
            const layer & l0 = layers[g.layers[0]];
            size_t exp_bytes = 0;
            for (const ggml_tensor * w : l0.experts) exp_bytes += w->nb[2];
            g.expert_bytes = exp_bytes;
            cov_weighted_sum += g.coverage * (double) g.layers.size();
            cov_layers_sum += g.layers.size();
#ifdef GGML_USE_CUDA
            if ((jt_auto || la_prefetch_max > 0 || g.nvme_backed) && !g.cpu_share_enabled && exp_bytes > 0) {
                const device & d = devices[g.device];
                if (d.backend && ggml_backend_is_cuda(d.backend) && !l0.experts.empty()) {
                    // ~24 MiB differential probe (t_N - t_1) / (N - 1) cancels fixed cudaStreamSynchronize overhead
                    int32_t max_e = std::min<int32_t>(g.n_slots, (int32_t) l0.experts[0]->ne[2]);
                    if (g.nvme_backed) max_e = std::min<int32_t>(max_e, g.n_ram_slots + g.n_ram_pin_slots);
                    const int32_t target_n = std::clamp<int32_t>((int32_t) ((24u * 1048576u) / exp_bytes) + 1, 5, 17);
                    const int32_t n_probe = std::min<int32_t>(max_e, target_n);
                    if (n_probe >= 2) {
                        auto run_probe = [&](int32_t cnt) {
                            for (size_t ip = 0; ip < l0.experts.size(); ++ip) {
                                const ggml_tensor * w = l0.experts[ip];
                                ggml_tensor * bank = g.banks[ip];
                                const size_t copy_len = w->nb[2];
                                const size_t vram_stride = g.bank_part_stride[ip];
                                for (int32_t e = 0; e < cnt; ++e) {
                                    const uint8_t * src_p = g.nvme_backed
                                            ? nvme_ram_slot_ptr(g, l0, e, ip)
                                            : ((const uint8_t *) w->data + (size_t) e * copy_len);
                                    ggml_backend_cuda_set_tensor_async_copy(d.backend, bank,
                                            src_p,
                                            (size_t) e * vram_stride, copy_len);
                                }
                            }
                            ggml_backend_cuda_copy_stream_synchronize(d.backend);
                        };
                        run_probe(1); // warmup stream & DMA engine
                        // min of 3 trials to dodge OS jitter
                        double best_diff_us = 1e18;
                        for (int tr = 0; tr < 3; ++tr) {
                            const int64_t t1_0 = ggml_time_us();
                            run_probe(1);
                            const int64_t dt1 = std::max<int64_t>(1, ggml_time_us() - t1_0);
                            const int64_t tn_0 = ggml_time_us();
                            run_probe(n_probe);
                            const int64_t dtn = std::max<int64_t>(dt1 + 1, ggml_time_us() - tn_0);
                            const double diff = (double) (dtn - dt1);
                            if (diff < best_diff_us) best_diff_us = diff;
                        }
                        const double n_diff = (double) (n_probe - 1);
                        g.expert_dma_us = std::max(10.0, best_diff_us / n_diff);
                        g.pcie_gbps = (n_diff * (double) exp_bytes) / (best_diff_us * 1e3);
                    }
                }
            }
#endif
            if (g.layers.size() >= largest_group_layers && g.expert_bytes > 0) {
                largest_group_layers = g.layers.size();
                primary_expert_dma_us = g.expert_dma_us;
                primary_pcie_gbps = g.pcie_gbps;
            }
        }
        if (cov_layers_sum > 0) {
            const double avg_cov = cov_weighted_sum / (double) cov_layers_sum;
            ewma_hr_prior = std::clamp(avg_cov * 2.3, 0.25, 0.95);
            ewma_hr = ewma_hr_prior;
            ewma_m_layer = std::max(0.2, (double) n_expert_used * (1.0 - ewma_hr));
            ewma_m_gate  = ewma_m_layer;
            auto_spec_cm0 = (ewma_hr_prior >= 0.88);
        }
        if (jt_auto || auto_debug || la_debug) {
            LLAMA_LOG_INFO("llama_moe_cache: jt_auto=%d pcie_cal=%.2f GB/s primary_expert_dma=%.1f us margin_tau=%.2f spec_auto=%d\n",
                    (int) jt_auto, primary_pcie_gbps, primary_expert_dma_us, (double) la_margin_tau,
                    (int) (jt_auto && !spec_manual_override));
        }
        if (prefill_stream_enabled) {
            for (const group & g : groups) {
                if (!g.stream_eligible) continue;
                LLAMA_LOG_INFO("llama_moe_cache: jt_prefill_stream enabled=1 double_buf=%d tiles=%d tile_exp=%d bank_slots=%d warm_slots=%d min_t=%d chunk=%d seed_vram=%d seed_ram=%d nvme=%d fixed=%d gguf_slab=%d slab_mib=%d qd=%d mixed=%d\n",
                        (int) g.stream_double_buf, g.stream_n_tiles, g.stream_tile_experts, g.stream_reserved_slots, g.stream_warm_slots,
                        stream_min_tokens_for(g), prefill_chunk, prefill_seed_vram_cfg, prefill_seed_ram_cfg,
                        (int) g.nvme_backed, (int) nvme_uring_fixed, (int) prefill_gguf_slab_enabled, prefill_slab_mib, prefill_qd,
                        (int) g.mixed_quant);
            }
        }
        if (cache_router_bias_enabled) {
            size_t n_biased = 0;
            for (const layer & ly : layers) if (ly.router_bias != nullptr) ++n_biased;
            LLAMA_LOG_INFO("llama_moe_cache: jt_cache_router_bias enabled=1 vram_bias=%.4f ram_bias=%.4f layers=%zu\n",
                    (double) cache_router_bias, (double) cache_router_ram_bias, n_biased);
        }
    }

    ~impl() {
        cancel_bg_stream_job();
        if (bg_stream_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(bg_mtx);
                bg_stop = true;
            }
            bg_cv.notify_all();
            bg_stream_thread.join();
        }
        // drain in-flight NVMe DMAs before freeing pinned RAM!
        if (decode_stripe_enabled) {
            decode_stripe_ring.shutdown();
        }
        if (stripe_enabled) {
            stripe_ring.shutdown();
        }
        if (nvme_enabled) {
            nvme_ring.shutdown();
        }
#ifdef GGML_USE_CUDA
        for (device & d : devices) {
            if ((d.copy_stream_pending || stream_pass_active) && d.backend && ggml_backend_is_cuda(d.backend)) {
                ggml_backend_cuda_copy_stream_synchronize(d.backend);
                d.copy_stream_pending = false;
            }
        }
#endif
        log_stats();
    }

    ggml_backend * backend(int32_t il) const {
        if (il < 0 || (size_t) il >= layers.size() || layers[il].group < 0) return nullptr;
        return devices[groups[layers[il].group].device].backend;
    }

    bool requires_token_geometry_maps() const { return token_geometry_maps; }

    int32_t stream_min_tokens_for(const group & g) const {
        if (prefill_stream_min_tokens >= 0) {
            return std::max<int32_t>(max_batch + 1, prefill_stream_min_tokens);
        }
        // protect caches where borrowing a streaming bank would evict >=33% of warm decode slots
        if (g.stream_reserved_slots > 0 && g.stream_reserved_slots * 3 >= g.n_slots) {
            return 512;
        }
        return max_batch + 1;
    }

    int32_t clamp_ubatch_tokens(int32_t n_tokens) const {
        if (n_tokens <= 1) {
            return n_tokens;
        }
        int32_t safe_batch = (int32_t) max_batch;
        int32_t min_t = (int32_t) max_batch + 1;
        bool any_stream_group = false;
        bool any_nvme_group = false;
        for (const group & g : groups) {
            // NVMe-backed groups have no resident host tensor fallback, so non-streaming ubatches must fit in cache slots
            if (g.nvme_backed && n_expert_used > 0 && g.n_slots < g.cache.n_expert) {
                any_nvme_group = true;
                safe_batch = std::min<int32_t>(safe_batch, std::max<int32_t>(1, g.n_slots / n_expert_used));
            }
            if (prefill_stream_enabled && g.stream_eligible) {
                any_stream_group = true;
                min_t = std::max(min_t, stream_min_tokens_for(g));
            }
        }
        if (prefill_stream_enabled && any_stream_group && n_tokens >= min_t) {
            return n_tokens;
        }
        if ((any_stream_group || any_nvme_group) && n_tokens > safe_batch) {
            return safe_batch;
        }
        return n_tokens;
    }

    bool prefill_stream_eligible(int32_t il, int64_t n_tokens) const {
        if (!prefill_stream_enabled || n_tokens <= max_batch) return false;
        if (il < 0 || (size_t) il >= layers.size() || layers[il].group < 0) return false;
        const group & g = groups[layers[il].group];
        if (!g.stream_eligible) return false;
        return n_tokens >= stream_min_tokens_for(g);
    }

    int32_t prefill_stream_tiles(int32_t il, int64_t n_tokens) const {
        if (!prefill_stream_eligible(il, n_tokens)) return 0;
        const group & g = groups[layers[il].group];
        return g.stream_n_tiles;
    }

    ggml_tensor * get_stream_tile_experts(int32_t il, int32_t tile_idx, const ggml_tensor * t, int64_t n_tokens) const {
        if (!t || il < 0 || (size_t) il >= layers.size()) return nullptr;
        const layer & l = layers[il];
        if (l.group < 0) return nullptr;
        const group & g = groups[l.group];
        if (!g.stream_eligible || tile_idx < 0 || tile_idx >= g.stream_n_tiles) return nullptr;
        auto it = bindings.find(weight_of(t));
        if (it == bindings.end()) return nullptr;
        const int32_t part = it->second.part;
        const bool use_double = g.stream_double_buf && (n_tokens >= 256);
        const int32_t seq = l.stream_idx * g.stream_n_tiles + tile_idx;
        const int32_t bank_idx = (use_double && (seq & 1)) ? 1 : 0;
        if (part < 0 || (size_t) part >= l.stream_views[bank_idx].size()) return nullptr;
        return l.stream_views[bank_idx][(size_t) part];
    }

    ggml_tensor * get_stream_experts(int32_t il, const ggml_tensor * t, int64_t n_tokens) const {
        return get_stream_tile_experts(il, 0, t, n_tokens);
    }

    ggml_tensor * get_tile_slot_map(int32_t il, int32_t tile_idx, int64_t n_tokens, int64_t n_expert_used) const {
        if (!prefill_stream_eligible(il, n_tokens) || n_expert_used <= 0) return nullptr;
        const layer & l = layers[(size_t) il];
        if (tile_idx < 0 || (size_t) tile_idx >= l.tile_slot_maps.size()) return nullptr;
        return l.tile_slot_maps[(size_t) tile_idx];
    }

    void mark_layer_stream_mode(int32_t il, bool streaming) {
        if (il >= 0 && (size_t) il < layers.size()) {
            layers[(size_t) il].in_stream_graph = streaming;
        }
    }

    int32_t prefill_chunk_size() const {
        return prefill_stream_enabled ? prefill_chunk : 0;
    }

    ggml_tensor * get_router_bias(int32_t il, int64_t n_tokens) const {
        if (!cache_router_bias_enabled || n_tokens < 1 || n_tokens > max_batch) return nullptr;
        if (il < 0 || (size_t) il >= layers.size()) return nullptr;
        return layers[(size_t) il].router_bias;
    }

    void update_router_bias(ggml_backend * backend, int32_t il) {
        if (!cache_router_bias_enabled || !backend || il < 0 || (size_t) il >= layers.size()) return;
        const layer & l = layers[(size_t) il];
        if (!l.router_bias || l.group < 0) return;
        const group & g = groups[(size_t) l.group];
        const int32_t ne = g.cache.n_expert;
        const int32_t * vram_slots = g.cache.slot_map[(size_t) l.owner];
        const int32_t * ram_slots  = g.nvme_backed ? g.ram_cache.slot_map[(size_t) l.owner] : nullptr;
        const int32_t   pin_base   = g.nvme_backed ? g.ram_pin_base[(size_t) l.owner] : -1;
        router_bias_tmp.resize((size_t) ne);
        for (int32_t e = 0; e < ne; ++e) {
            if (vram_slots && vram_slots[e] >= 0) {
                router_bias_tmp[(size_t) e] = cache_router_bias;
            } else if (cache_router_ram_bias > 0.0f && g.nvme_backed &&
                       (pin_base >= 0 || (ram_slots && ram_slots[e] >= 0 && g.ram_slot_inflight[(size_t) ram_slots[e]] == 0))) {
                router_bias_tmp[(size_t) e] = cache_router_ram_bias;
            } else {
                router_bias_tmp[(size_t) e] = 0.0f;
            }
        }
        ggml_backend_tensor_set_async(backend, l.router_bias, router_bias_tmp.data(), 0, (size_t) ne * sizeof(float));
    }

    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const {
        if (il < 0 || (size_t) il >= layers.size() || layers[il].group < 0) {
            ++incompatible_layer_skips;
            return nullptr;
        }
        const layer & l = layers[il];
        const group & g = groups[l.group];
        if (n_tokens <= 0) {
            ++incompatible_layer_skips;
            return nullptr;
        }
        if (n_tokens > max_batch) {
            if (prefill_stream_eligible(il, n_tokens) && n_expert_used > 0) {
                return l.slot_map;
            }
            ++large_batch_skips;
            return nullptr;
        }
        if (!llama_moe_cache_policy_detail::slot_map_eligible(n_tokens, n_expert_used,
                l.slot_map->ne[1], g.n_slots, max_batch)) {
            ++incompatible_layer_skips;
            return nullptr;
        }
        return l.slot_map;
    }

    llama_moe_cache::cpu_share_maps get_cpu_share_maps(int32_t il, int64_t n_tokens,
            int64_t n_expert_used) const {
        if (cpu_share_q16 == 0 || il < 0 || (size_t) il >= layers.size()) return {};
        const layer & l = layers[il];
        if (!l.gpu_map || l.group < 0) return {};
        const group & g = groups[l.group];
        if (!g.cpu_share_enabled || n_tokens <= 0 || n_tokens > max_batch ||
                n_expert_used > g.zero_slots ||
                !llama_moe_cache_policy_detail::slot_map_eligible(n_tokens, n_expert_used,
                    l.slot_map->ne[1], g.n_slots, max_batch)) return {};
        return {l.gpu_map, l.cpu_map, l.gpu_bias_map, l.cpu_bias_map};
    }

    bool periodic_candidate_parts_compatible(const group & g, const layer & l,
            int32_t expert, int32_t slot, size_t & bytes) const {
        bytes = 0;
        if (l.experts.empty() || l.experts.size() != g.banks.size() ||
                !(g.mixed_quant ? same_shape_quant(l.experts, g.ref) : same_layout(l.experts, g.ref)) ||
                expert < 0 || slot < 0 || slot >= g.n_slots ||
                expert >= g.cache.n_expert) return false;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * src = l.experts[ip];
            const ggml_tensor * bank = g.banks[ip];
            if (!is_host_weight(src) || !src->data || !bank || expert >= src->ne[2]) return false;
            const size_t stride = src->nb[2];
            if (stride == 0 || stride > g.bank_part_stride[ip] || bytes > SIZE_MAX - stride) return false;
            bytes += stride;
        }
        return true;
    }

    // Called after the normal scheduler synchronization at a completed T=1 eval.
    void periodic_refresh() {
        if (!periodic_enabled) return;

        std::vector<periodic_candidate> best_by_group(groups.size());
        std::vector<int32_t> protected_keys;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.cache.n_slots <= 0 || g.cache.filled_real_slots != (size_t) g.n_slots || g.cache.crf.empty()) continue;
            protected_keys.clear();
            for (int32_t il : g.layers) {
                const layer & l = layers[il];
                if (l.periodic_generation != periodic_graph_generation) continue;
                for (int32_t expert : l.periodic_selected) {
                    protected_keys.push_back(g.cache.make_key(l.owner, expert));
                }
            }
            std::sort(protected_keys.begin(), protected_keys.end());
            const int32_t victim_slot = g.cache.try_protected_victim(protected_keys);
            if (victim_slot < 0) continue;
            const int32_t victim_key = g.cache.key_of[victim_slot];
            if (victim_key < 0) continue;
            const float victim_score = g.cache.decayed_crf(g.cache.key_layer(victim_key), victim_key);

            for (int32_t il : g.layers) {
                const layer & l = layers[il];
                if (l.owner != il) continue;
                for (int32_t expert = 0; expert < g.cache.n_expert; ++expert) {
                    const size_t observed = (size_t) il*g.cache.n_expert + expert;
                    if (!periodic_observed_cpu[observed] || g.cache.slot_map[il][expert] >= 0) continue;
                    const int32_t key = g.cache.make_key(il, expert);
                    const float score = g.cache.decayed_crf(il, key);
                    if (!std::isfinite(score) || score < 1.0f) continue;

                    const float margin = score - victim_score;
                    if (!(margin > 0.0f)) continue;

                    size_t bytes = 0;
                    if (!periodic_candidate_parts_compatible(g, l, expert, victim_slot, bytes)) continue;
                    const periodic_candidate candidate{(int32_t) ig, il, expert,
                            victim_slot, victim_key, margin, bytes};
                    auto & current = best_by_group[ig];
                    if (current.group < 0 || candidate.margin > current.margin ||
                            (candidate.margin == current.margin &&
                             std::tie(candidate.layer, candidate.expert) < std::tie(current.layer, current.expert))) {
                        current = candidate;
                    }
                }
            }
        }

        std::vector<periodic_candidate> admitted;
        for (const periodic_candidate & candidate : best_by_group) {
            if (candidate.group >= 0) admitted.push_back(candidate);
        }
        std::sort(admitted.begin(), admitted.end(), [this](const periodic_candidate & a, const periodic_candidate & b) {
            if (a.margin != b.margin) return a.margin > b.margin;
            return std::tie(groups[a.group].device, a.group, a.layer, a.expert) <
                    std::tie(groups[b.group].device, b.group, b.layer, b.expert);
        });

        std::vector<size_t> remaining(devices.size(), 40u*1024u*1024u);
        std::vector<periodic_candidate> selected;
        for (const periodic_candidate & candidate : admitted) {
            const int32_t device = groups[candidate.group].device;
            if (device < 0 || (size_t) device >= remaining.size() ||
                    candidate.bytes > remaining[device]) continue;
            remaining[device] -= candidate.bytes;
            selected.push_back(candidate);
        }
        if (selected.empty()) return;

        std::vector<bool> device_written(devices.size(), false);
        for (const periodic_candidate & candidate : selected) {
            const group & g = groups[candidate.group];
            const layer & l = layers[candidate.layer];
            const int32_t device = g.device;
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * src = l.experts[ip];
                ggml_tensor * bank = g.banks[ip];
                const size_t copy_len = src->nb[2];
                const size_t vram_stride = g.bank_part_stride[ip];
                ggml_backend_tensor_set_async(devices[device].backend, bank,
                        (const uint8_t *) src->data + (size_t) candidate.expert*copy_len,
                        (size_t) candidate.slot*vram_stride, copy_len);
            }
            device_written[device] = true;
        }
        for (size_t id = 0; id < devices.size(); ++id) {
            if (device_written[id]) ggml_backend_synchronize(devices[id].backend);
        }

        for (const periodic_candidate & candidate : selected) {
            group & g = groups[candidate.group];
            auto & cache = g.cache;
            const int32_t old_key = cache.key_of[candidate.slot];
            if (old_key != candidate.victim_key || old_key < 0 ||
                    cache.slot_map[cache.key_layer(old_key)][cache.key_expert(old_key)] != candidate.slot ||
                    cache.slot_map[candidate.layer][candidate.expert] >= 0) {
                GGML_ABORT("periodic MoE maintenance owner state changed before publication");
            }
            cache.slot_map[cache.key_layer(old_key)][cache.key_expert(old_key)] = -1;
            const int32_t key = cache.make_key(candidate.layer, candidate.expert);
            cache.key_of[candidate.slot] = key;
            cache.slot_map[candidate.layer][candidate.expert] = candidate.slot;
            cache.replacement_published(candidate.slot);
        }
    }

    void periodic_tg_token_complete() {
        if (!periodic_track_cpu) return;
        if (++periodic_tg_tokens % 2 == 0) periodic_refresh();
    }

    void begin_compute(bool track_single_token_decode) {
        if (stream_pass_active) {
            ggml_backend * be = (stream_active_group >= 0 && (size_t) stream_active_group < groups.size())
                    ? devices[(size_t) groups[(size_t) stream_active_group].device].backend
                    : nullptr;
            finalize_stream_pass(be);
        }
        if (periodic_enabled && ++periodic_graph_generation == 0) ++periodic_graph_generation;
        periodic_track_cpu = periodic_enabled && track_single_token_decode;
        for (layer & l : layers) l.share_planned = false;
        la_pending_layer = -1;
        la_pending_experts.clear();
        prev_copy_il = -1;
        prev_copy_exit_us = 0;
        prev_copy_T = 0;
        prev_copy_ondemand = 0;
        if (!lazy_exact_replay) {
            last_drop_stats = {};
            if (lazy_exact_stats_enabled) {
                for (auto & v : lazy_exact_pass1_misses) v.clear();
            }
        }
        prev_copy_prefetched = 0;
        prev_prev_prefetched = 0;
#ifdef GGML_USE_CUDA
        for (device & d : devices) {
            if (d.copy_stream_pending && d.backend && ggml_backend_is_cuda(d.backend)) {
                ggml_backend_cuda_copy_stream_sync_to_compute(d.backend);
                d.copy_stream_pending = false;
            }
        }
#endif
    }

    void set_spec_verify(bool active) {
        spec_verify_active = active;
    }

    void set_lazy_exact_replay(bool active, int32_t tok_begin, int32_t tok_end) {
        lazy_exact_replay = active;
        lazy_exact_tok_begin = active ? std::max<int32_t>(0, tok_begin) : 0;
        lazy_exact_tok_end = active ? tok_end : INT32_MAX;
        if (!active) {
            lazy_exact_replay_rd = lazy_exact_replay_rd_default;
        }
    }

    void set_lazy_exact_replay_rd(int32_t rd_override) {
        lazy_exact_replay_rd = (rd_override > 0)
                ? std::clamp<int32_t>(rd_override, 1, lazy_exact_max_rd)
                : lazy_exact_replay_rd_default;
    }

    size_t prefetch_lazy_exact_experts(int32_t tok_begin, int32_t tok_end) {
        if (lazy_exact_prefetch_mode <= 0 || !nvme_enabled || !nvme_ring.is_ready()) {
            return 0;
        }
        const int32_t t0 = std::max<int32_t>(0, tok_begin);
        const int32_t t1 = std::min<int32_t>(16, tok_end);
        if (t0 >= t1) {
            return 0;
        }
        if (nvme_decode_inflight() > 0) {
            size_t du = 0, db = 0;
            nvme_reap_completions(false, nullptr, false, -1, du, db);
        }
        const size_t max_pf_inflight = decode_stripe_enabled ? 72u : 48u;
        size_t queued = 0;
        for (int32_t t = t0; t < t1; ++t) {
            for (const auto & rec : lazy_exact_pass1_misses[(size_t) t]) {
                // Mode 1 only prefetches the first cached layer (whose input hidden state is exact
                // when earlier layers are VRAM-pinned); downstream layers use in-graph lookahead.
                if (lazy_exact_prefetch_mode == 1 && first_cached_layer >= 0 && rec.layer != first_cached_layer) {
                    continue;
                }
                if (nvme_decode_inflight() >= max_pf_inflight) {
                    break;
                }
                if (rec.layer < 0 || (size_t) rec.layer >= layers.size()) continue;
                const layer & l = layers[(size_t) rec.layer];
                if (l.group < 0 || (size_t) l.group >= groups.size()) continue;
                group & g = groups[(size_t) l.group];
                if (!g.nvme_backed || g.n_ram_slots <= 0) continue;
                if (g.ram_pin_base[(size_t) l.owner] >= 0) continue;
                const int32_t e = rec.expert;
                if (e < 0 || e >= g.cache.n_expert) continue;
                if (g.cache.slot_map[(size_t) l.owner][e] >= 0) continue;
                if (g.ram_cache.slot_map[(size_t) l.owner][e] >= 0) continue;
                const size_t max_burst = std::max<size_t>(16, (size_t) g.n_ram_slots / 3);
                if (queued >= max_burst) {
                    break;
                }
                auto is_prot = [&](int32_t s, int32_t /*key*/) {
                    return g.ram_slot_inflight[(size_t) s] > 0 ||
                           g.ram_slot_pending_vram[(size_t) s] >= 0;
                };
                bool was_hit = false;
                size_t ev = 0;
                const int32_t rs = g.ram_cache.admit_slot_protected(
                        l.owner, e, 1, false, true, is_prot, was_hit, ev);
                if (rs < 0 || was_hit) continue;
                if (ev > 0 && g.ram_slot_is_pf[(size_t) rs]) {
                    ++nvme_pf_wasted;
                    g.ram_slot_is_pf[(size_t) rs] = 0;
                }
                if (nvme_enqueue_expert(l.group, g, l, e, rs, true)) {
                    ++queued;
                    ++nvme_pf_launched;
                    if (queued == 24) {
                        nvme_decode_submit();
                    }
                }
            }
            if (nvme_decode_inflight() >= max_pf_inflight) {
                break;
            }
        }
        if (queued > 0) {
            nvme_decode_submit();
        }
        return queued;
    }

    void set_router_weights(int32_t il, ggml_tensor * weights) {
        if (il >= 0 && (size_t) il < layers.size()) {
            layers[(size_t) il].router_weights = weights;
        }
    }

    bool get_last_drop_stats(llama_lazy_exact_drop_stats * out) const {
        if (!out) return false;
        *out = last_drop_stats;
        return last_drop_stats.n_tokens > 0;
    }

    bool lookahead_enabled() const {
#ifdef GGML_USE_CUDA
        return la_manual_prefetch ? (la_prefetch_max > 0) : jt_auto;
#else
        return false;
#endif
    }

    bool lookahead_graph_active() const {
#ifdef GGML_USE_CUDA
        return lookahead_enabled() && la_graph_active;
#else
        return false;
#endif
    }

    bool can_lookahead(int32_t il, int32_t next_il) const {
#ifdef GGML_USE_CUDA
        if (!lookahead_enabled()) return false;
        if (il < 0 || next_il < 0 || (size_t) il >= layers.size() || (size_t) next_il >= layers.size()) return false;
        const layer & l = layers[il];
        const layer & nl = layers[next_il];
        if (l.group < 0 || l.group != nl.group) return false;
        if (l.owner == nl.owner) return false;
        const group & g = groups[l.group];
        if (g.cpu_share_enabled || g.n_slots <= 0) return false;
        if (g.device < 0 || (size_t) g.device >= devices.size()) return false;
        const device & d = devices[g.device];
        return d.backend && ggml_backend_is_cuda(d.backend);
#else
        GGML_UNUSED(il);
        GGML_UNUSED(next_il);
        return false;
#endif
    }

    int32_t compute_dynamic_p_budget(const group & g, int64_t T) const {
        if (la_manual_prefetch) return la_prefetch_max;
        const double t_exp = g.expert_dma_us > 1.0 ? g.expert_dma_us : primary_expert_dma_us;
        double t_comp = (T >= 1 && T <= 16 && ewma_t_compute_us[T] > 0.0) ? ewma_t_compute_us[T] : 0.0;
        if (t_comp <= 0.0) {
            // Fallback to T=1 estimate scaled mildly by batch size until this T is observed
            if (ewma_t_compute_us[1] > 0.0) {
                t_comp = ewma_t_compute_us[1] * (1.0 + 0.35 * (double) std::max<int64_t>(0, T - 1));
            } else {
                t_comp = (T == 1) ? 200.0 : 400.0;
            }
        }
        const int32_t p = (int32_t) std::ceil(t_comp / std::max(10.0, t_exp) - 0.05);
        const int32_t p_cap = (T > 1)
                ? std::min<int32_t>(10, std::max<int32_t>(6, n_expert_used))
                : std::min<int32_t>(6, std::max<int32_t>(1, n_expert_used));
        return std::clamp<int32_t>(p, 1, p_cap);
    }

    double router_overhead_us(int64_t T) const {
        // rough overhead for norm+mul_mat+D2H+host top-K
        return 10.0 + 18.0 * ((double) n_expert / 512.0) * (1.0 + 0.15 * (double) std::max<int64_t>(0, T - 1));
    }

    int32_t lookahead_topk(int32_t n_exp_used) const {
        if (la_topk_override > 0) return std::min<int32_t>(n_expert, la_topk_override);
        // default to top-(K-2), good precision without flooding PCIe
        return std::min<int32_t>(n_expert, std::max<int32_t>(1, n_exp_used - 2));
    }

    void set_lookahead(int32_t il, ggml_tensor * la_scores, int32_t n_expert_la) {
        if (il < 0 || (size_t) il >= layers.size()) return;
        layers[il].la_scores = la_scores;
        layers[il].la_n_expert = n_expert_la;
    }

    void clear_lookahead() {
        for (layer & l : layers) {
            l.la_scores = nullptr;
            l.la_n_expert = 0;
            l.router_weights = nullptr;
        }
    }

    ggml_tensor * get_experts(const ggml_tensor * t) const {
        auto it = bindings.find(t ? weight_of(t) : t);
        return it == bindings.end() ? nullptr : it->second.cached;
    }

    size_t copy_expert_range(ggml_backend * backend, const ggml_tensor * src, ggml_tensor * dst,
            int32_t first_expert, size_t max_experts, int64_t n_tokens) {
#ifdef GGML_USE_CUDA
        if (!backend || !src || !dst || !src->buffer || !dst->buffer ||
                !ggml_backend_is_cuda(backend) || n_tokens <= max_batch) return 0;
        auto it_binding = bindings.find(weight_of(src));
        if (it_binding == bindings.end()) return 0;
        const binding & b = it_binding->second;
        if (b.layer < 0 || (size_t) b.layer >= layers.size()) return 0;
        const layer & l = layers[b.layer];
        if (l.group < 0 || (size_t) l.group >= groups.size() || b.part < 0 ||
                (size_t) b.part >= l.experts.size() || weight_of(l.experts[b.part]) != weight_of(src)) return 0;
        const group & g = groups[l.group];
        if (g.nvme_backed || g.mixed_quant) return 0;
        if (g.device < 0 || (size_t) g.device >= devices.size() || (size_t) b.part >= g.banks.size()) return 0;
        const device & d = devices[g.device];
        if (backend != d.backend || d.model_device < 0 ||
                d.buft != ggml_backend_cuda_buffer_type(d.model_device) ||
                ggml_backend_get_default_buffer_type(backend) != d.buft ||
                ggml_backend_buffer_get_type(dst->buffer) != d.buft) return 0;
        if (devices[g.device].copy_stream_pending) {
            ggml_backend_cuda_copy_stream_sync_to_compute(backend);
            devices[g.device].copy_stream_pending = false;
        }
        ggml_tensor * bank = g.banks[b.part];
        if (!bank || !bank->buffer || ggml_backend_buffer_get_type(bank->buffer) != d.buft ||
                !ggml_backend_buffer_is_host(src->buffer) ||
                ggml_backend_buffer_get_usage(src->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return 0;
        if (src->ne[2] != g.cache.n_expert || src->ne[3] != 1 ||
                first_expert < 0 || first_expert >= g.cache.n_expert || max_experts == 0) return 0;
        const size_t available = (size_t) (g.cache.n_expert - first_expert);
        max_experts = std::min(max_experts, available);

        if (src->type != dst->type || src->ne[0] != dst->ne[0] || src->ne[1] != dst->ne[1] ||
                src->ne[2] != dst->ne[2] || src->ne[3] != dst->ne[3]) return 0;
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            if (src->nb[i] != dst->nb[i]) return 0;
        }
        const size_t row_bytes = ggml_row_size(src->type, src->ne[0]);
        const size_t type_bytes = ggml_type_size(src->type);
        const int64_t block = ggml_blck_size(src->type);
        if (row_bytes == 0 || type_bytes == 0 || block <= 0 || src->ne[0] % block != 0 ||
                src->ne[1] <= 0 || src->ne[2] <= 0 || bank->ne[2] <= 0 ||
                src->nb[0] != type_bytes || src->nb[1] != row_bytes) return 0;
        const size_t expert_size = src->nb[2];
        const size_t bank_extent = ggml_nbytes(bank);
        const size_t dst_extent = ggml_nbytes(dst);
        if (expert_size == 0 || bank->type != src->type ||
                bank->ne[0] != src->ne[0] || bank->ne[1] != src->ne[1] ||
                bank->ne[2] < (int64_t) ((size_t) g.cache.n_slots + (size_t) g.zero_slots + 1) || bank->ne[3] != 1 ||
                bank->nb[0] != src->nb[0] || bank->nb[1] != src->nb[1] || bank->nb[2] != expert_size) return 0;
        if (!src->data || !dst->data || !bank->data || !g.cache.slot_map[b.layer]) return 0;

        const int32_t * slots = g.cache.slot_map[b.layer];
        const int32_t first_slot = slots[first_expert];
        if (first_slot < 0 || first_slot >= g.cache.n_slots) return 0;
        size_t n = 1;
        while (n < max_experts && (int64_t) slots[first_expert + (int32_t) n] == (int64_t) first_slot + n) ++n;
        if ((size_t) first_slot + n > (size_t) g.cache.n_slots) return 0;
        const size_t src_offset = (size_t) first_slot * expert_size;
        const size_t dst_offset = (size_t) first_expert * expert_size;
        const size_t copy_size = n * expert_size;
        if (src_offset > bank_extent || copy_size > bank_extent - src_offset ||
                dst_offset > dst_extent || copy_size > dst_extent - dst_offset ||
                copy_size > (size_t) INT64_MAX) return 0;

        ggml_tensor src_bytes = *bank;
        ggml_tensor dst_bytes = *dst;
        auto set_byte_view = [](ggml_tensor & view, const ggml_tensor & parent, size_t offset, size_t bytes) {
            view = parent;
            view.type = GGML_TYPE_I8;
            view.ne[0] = (int64_t) bytes;
            view.ne[1] = view.ne[2] = view.ne[3] = 1;
            view.nb[0] = 1;
            view.nb[1] = view.nb[2] = view.nb[3] = bytes;
            view.data = (uint8_t *) parent.data + offset;
            view.view_src = nullptr;
        };
        set_byte_view(src_bytes, *bank, src_offset, copy_size);
        set_byte_view(dst_bytes, *dst, dst_offset, copy_size);
        ggml_backend_tensor_copy_async(backend, backend, &src_bytes, &dst_bytes);
        return n;
#else
        GGML_UNUSED(backend);
        GGML_UNUSED(src);
        GGML_UNUSED(dst);
        GGML_UNUSED(first_expert);
        GGML_UNUSED(max_experts);
        GGML_UNUSED(n_tokens);
        return 0;
#endif
    }


    bool copy(ggml_backend * backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph,
            ggml_backend_sched_copy_phase phase) {
        auto it_share = share_map_of.find(src);
        if (it_share != share_map_of.end()) {
            if (phase == GGML_BACKEND_SCHED_COPY_PHASE_QUERY) return true;
            const int32_t il = it_share->second;
            layer & l = layers[il];
            group & g = groups[l.group];
            const device & d = devices[g.device];
            if (!l.share_planned) {
                if (backend != d.backend) {
                    GGML_ABORT("CPU-share map callback ran outside its cache backend for layer %d", il);
                }
                const ggml_tensor * lookup = nullptr;
                const ggml_tensor * repeated_map = nullptr;
                for (int i = 0; i < ggml_graph_n_nodes(graph) && !lookup; ++i) {
                    const ggml_tensor * node = ggml_graph_node(graph, i);
                    if (node->op == GGML_OP_REPEAT && node->src[0] == dst) repeated_map = node;
                    if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) lookup = node;
                    if (node->op == GGML_OP_GET_ROWS && repeated_map && node->src[0] == repeated_map) lookup = node;
                }
                GGML_ASSERT(lookup && "MoE CPU-share map must feed GET_ROWS");
                const ggml_tensor * selected = lookup->src[1];
                auto view_root = [](const ggml_tensor * tensor) {
                    while (tensor && tensor->view_src) tensor = tensor->view_src;
                    return tensor;
                };
                const ggml_tensor * selected_root = view_root(selected);
                for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                    const ggml_tensor * node = ggml_graph_node(graph, i);
                    const bool produces_selected = node == selected_root && node->op != GGML_OP_NONE;
                    const bool is_view = node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
                            node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE;
                    const bool writes_selected = node != selected_root && !is_view &&
                            view_root(node) == selected_root;
                    if (produces_selected || writes_selected) {
                        GGML_ABORT("MoE experts for layer %d are selected in the same scheduler split as the cache lookup", il);
                    }
                }
                int64_t n_tokens = 0;
                int64_t selected_per_token = 0;
                if (!llama_moe_cache_policy_detail::recover_selected_geometry(lookup,
                        g.cache.n_expert, selected_per_token, n_tokens) || n_tokens > max_batch) {
                    GGML_ABORT("Unable to recover MoE CPU-share token geometry for layer %d", il);
                }
                const ggml_tensor * selected_storage = selected->view_src ? selected->view_src : selected;
                if (!selected_storage->buffer) GGML_ABORT("CPU-share selected IDs have no backing buffer for layer %d", il);
                ids.resize(ggml_nelements(selected));
                const auto * selected_buft = ggml_backend_buffer_get_type(selected_storage->buffer);
                if (selected_buft == d.buft) {
                    ggml_backend_tensor_get_async(d.backend, selected, ids.data(), 0, ggml_nbytes(selected));
                    ggml_backend_synchronize(d.backend);
                } else if (ggml_backend_buffer_is_host(selected_storage->buffer)) {
                    ggml_backend_tensor_get(selected, ids.data(), 0, ggml_nbytes(selected));
                } else {
                    GGML_ABORT("CPU-share selected IDs use unsupported buffer type for layer %d", il);
                }
                if (!g.cache.plan_with_cpu_share(l.owner, ids.data(), ids.size(), n_tokens, selected_per_token,
                        cpu_share, g.zero_slots, l.share_plan, l.owner == il)) {
                    GGML_ABORT("Unable to plan MoE CPU-share assignments for layer %d", il);
                }
                if (periodic_track_cpu && n_tokens == 1) {
                    l.periodic_generation = periodic_graph_generation;
                    l.periodic_selected = g.cache.uniq;
                    for (const auto & miss : l.share_plan.cpu) {
                        periodic_observed_cpu[(size_t) l.owner*g.cache.n_expert + miss.expert] = 1;
                    }
                }
                auto store_map = [&](ggml_tensor * tensor, const std::vector<int32_t> & values) {
                    GGML_ASSERT(tensor && values.size() == (size_t) tensor->ne[1]);
                    std::memcpy(tensor->data, values.data(), ggml_nbytes(tensor));
                };
                store_map(l.gpu_map, l.share_plan.gpu_map);
                store_map(l.cpu_map, l.share_plan.cpu_map);
                store_map(l.gpu_bias_map, l.share_plan.gpu_bias_map);
                store_map(l.cpu_bias_map, l.share_plan.cpu_bias_map);
                l.share_planned = true;

                size_t bytes = 0;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    ggml_tensor * bank = g.banks[ip];
                    const size_t expert_size = w->nb[2];
                    const size_t vram_stride = g.bank_part_stride[ip];
                    for (size_t i = 0; i < l.share_plan.fills.size();) {
                        size_t n = 1;
                        while (vram_stride == expert_size && i+n < l.share_plan.fills.size() &&
                                l.share_plan.fills[i+n].expert == l.share_plan.fills[i].expert + (int32_t) n &&
                                l.share_plan.fills[i+n].slot == l.share_plan.fills[i].slot + (int32_t) n) ++n;
                        ggml_backend_tensor_set_async(d.backend, bank,
                                (const uint8_t *) w->data + l.share_plan.fills[i].expert*expert_size,
                                l.share_plan.fills[i].slot*vram_stride, n*expert_size);
                        bytes += n*expert_size;
                        i += n;
                    }
                }
                stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
                st.hits += l.share_plan.n_hit;
                st.gpu_fills += l.share_plan.fills.size();
                st.cpu_serviced_unique_misses += l.share_plan.cpu.size();
                st.evictions += l.share_plan.n_eviction;
                st.logical_uploaded_bytes += bytes;
            }
            const ggml_tensor * map = src;
            GGML_ASSERT(ggml_nbytes(map) == ggml_nbytes(dst));
            if (dst != map) ggml_backend_tensor_set_async(backend, dst, map->data, 0, ggml_nbytes(map));
            return true;
        }
        int32_t il = -1;
        int32_t tile_idx = 0;
        bool is_tile_map = false;
        if (auto it = layer_of.find(src); it != layer_of.end()) {
            il = it->second;
        } else if (auto it_t = tile_of.find(src); it_t != tile_of.end()) {
            il = it_t->second.first;
            tile_idx = it_t->second.second;
            is_tile_map = true;
        } else {
            return false;
        }
        if (phase == GGML_BACKEND_SCHED_COPY_PHASE_QUERY) return true;
        layer & l = layers[il];
        group & g = groups[l.group];
        device & d = devices[g.device];
        GGML_ASSERT(backend == d.backend);
        const ggml_tensor * lookup = nullptr;
        const ggml_tensor * repeated_map = nullptr;
        for (int i = 0; i < ggml_graph_n_nodes(graph) && !lookup; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_REPEAT && node->src[0] == dst) repeated_map = node;
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) lookup = node;
            if (node->op == GGML_OP_GET_ROWS && repeated_map && node->src[0] == repeated_map) lookup = node;
        }
        GGML_ASSERT(lookup && "MoE cache slot map must feed GET_ROWS");
        const ggml_tensor * selected = lookup->src[1];
        bool graph_has_fused_moe = false;
        ggml_tensor * cur_rw = (lazy_exact_need_rw || gate_renorm_gamma > 0.0f) ? l.router_weights : nullptr;
        bool rw_in_graph = false;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == selected || node == selected->view_src) {
                GGML_ABORT("MoE experts for layer %d are selected in the same scheduler split as the cache lookup", il);
            }
            if (cur_rw && (node == cur_rw || (cur_rw->view_src && node == cur_rw->view_src) ||
                    (cur_rw->src[0] && node == cur_rw->src[0]))) {
                rw_in_graph = true;
            }
            if (node->op == GGML_OP_MOE_FUSED_UP_GATE) {
                graph_has_fused_moe = true;
            }
        }
        GGML_ASSERT(ggml_is_contiguous(selected));
        {
            const int64_t est_K = n_expert_used > 0 ? (int64_t) n_expert_used : 1;
            const int64_t est_T = (int64_t) (ggml_nelements(selected) / (size_t) est_K);
            if (is_tile_map || (est_T > max_batch && prefill_stream_eligible(il, est_T))) {
                return copy_prefill_stream(backend, il, tile_idx, src, dst, selected, est_T, est_K);
            }
            if (stream_pass_active) {
                finalize_stream_pass(backend);
            }
        }
        int64_t n_tokens = 1;
        int64_t selected_per_token = 0;
        if (g.cache.policy == llama_moe_cache_policy_detail::kind::classlru &&
                (!llama_moe_cache_policy_detail::recover_selected_geometry(lookup,
                    g.cache.n_expert, selected_per_token, n_tokens) || n_tokens > max_batch)) {
            GGML_ABORT("Unable to recover MoE cache token geometry for layer %d", il);
        }
        ids.resize(ggml_nelements(selected));
        ggml_backend_tensor_get_async(backend, selected, ids.data(), 0, ggml_nbytes(selected));
        const int64_t K = n_expert_used > 0 ? (int64_t) n_expert_used : selected_per_token;
        const int64_t T = K > 0 ? (int64_t) (ids.size() / (size_t) K) : 1;
        bool have_rw = false;
        if (cur_rw && !rw_in_graph && !lazy_exact_replay && T >= 1 && T <= 16 &&
                cur_rw->type == GGML_TYPE_F32 && ggml_is_contiguous(cur_rw) && cur_rw->data &&
                (cur_rw->buffer || (cur_rw->view_src && cur_rw->view_src->buffer)) &&
                (size_t) ggml_nelements(cur_rw) == ids.size()) {
            rw_buf.resize(ids.size());
            ggml_backend_tensor_get_async(backend, cur_rw, rw_buf.data(), 0, ggml_nbytes(cur_rw));
            have_rw = true;
        }
        // grab next-layer lookahead scores on this same GPU->CPU sync.
        // don't clear l.la_scores here — cgraph gets reused across decode steps (clear_lookahead() runs on rebuild).
        bool have_la = false;
        int32_t la_ne = 0;
        ggml_tensor * cur_la_scores = l.la_scores;
        const bool la_has_buf = cur_la_scores && (cur_la_scores->buffer || (cur_la_scores->view_src && cur_la_scores->view_src->buffer));
        if (lookahead_graph_active() && la_has_buf && T >= 1 && T <= 16 &&
                cur_la_scores->type == GGML_TYPE_F32 && ggml_is_contiguous(cur_la_scores) &&
                cur_la_scores->data && l.la_n_expert > 0 && cur_la_scores->ne[0] == l.la_n_expert) {
            const size_t n_la = (size_t) ggml_nelements(cur_la_scores);
            if (n_la > 0 && n_la % (size_t) l.la_n_expert == 0) {
                la_scores_buf.resize(n_la);
                ggml_backend_tensor_get_async(backend, cur_la_scores, la_scores_buf.data(), 0, ggml_nbytes(cur_la_scores));
                la_ne = l.la_n_expert;
                have_la = true;
            }
        }
        const int64_t t_cb_enter = ggml_time_us();
        ggml_backend_synchronize(backend);
        // rough live compute-window estimate (subtract calibrated DMA time from inter-layer gap)
        const int64_t t_after_sync = ggml_time_us();
        static const bool jt_prof = []() { const char * e = std::getenv("JT_PROF"); return e && *e && std::atoi(e) != 0; }();
        const bool prof_is_dec = jt_prof && T >= 1 && T <= 16;
        if (prof_is_dec) {
            ++prof_dec_calls;
            prof_dec_sync_us += (uint64_t) std::max<int64_t>(0, t_after_sync - t_cb_enter);
            if (prof_prev_il < 0 || il <= prof_prev_il) ++prof_dec_rounds;
            if (prof_prev_exit_us > 0 && il == prof_prev_il + 1) {
                prof_dec_inter_layer_us += (uint64_t) std::max<int64_t>(0, t_cb_enter - prof_prev_exit_us);
            }
        }
        if (T >= 1 && T <= 16 && prev_copy_il == il - 1 && prev_copy_T == T && prev_copy_exit_us > 0) {
            const double dt_us = (double) (t_after_sync - prev_copy_exit_us);
            if (dt_us > 10.0 && dt_us < 100000.0) {
                const double cur_est = ewma_t_compute_us[T] > 0.0 ? ewma_t_compute_us[T] : dt_us;
                const double pf_spill = (prev_prev_prefetched > 0 && prev_prev_expert_dma_us > 0.0)
                        ? std::max(0.0, (double) prev_prev_prefetched * prev_prev_expert_dma_us - cur_est)
                        : 0.0;
                const double dma_wait = (double) prev_copy_ondemand * prev_copy_expert_dma_us + pf_spill;
                if (ewma_t_compute_samples[T] < 8 || dma_wait < 0.92 * dt_us) {
                    const double raw_comp = std::clamp(dt_us - dma_wait, 40.0, 20000.0);
                    const double alpha = ewma_t_compute_samples[T] < 16 ? 0.25 : 0.05;
                    ewma_t_compute_us[T] = (ewma_t_compute_samples[T] == 0)
                            ? raw_comp
                            : ((1.0 - alpha) * ewma_t_compute_us[T] + alpha * raw_comp);
                    ++ewma_t_compute_samples[T];
                }
            }
        }
        size_t n_hit = 0;
        size_t n_eviction = 0;
        bool use_spec_upload_map = false;
        if (xray_enabled && K > 0 && (size_t) (T * K) == ids.size() && T <= 8) {
            const int32_t * cur_slots = g.cache.slot_map[l.owner];
            const int32_t ne_x = g.cache.n_expert;
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t k = 0; k < K && (size_t) k < xray_rank_hits.size(); ++k) {
                    const int32_t e = ids[(size_t) (t * K + k)];
                    if (e < 0 || e >= ne_x) continue;
                    if (cur_slots[e] >= 0) {
                        ++xray_rank_hits[(size_t) k];
                        ++xray_layer_hits[(size_t) il];
                    } else {
                        ++xray_rank_misses[(size_t) k];
                        ++xray_layer_misses[(size_t) il];
                    }
                }
            }
        }
        // resolve effective spec verify gating (only on T>1 spec verify; T=1 stays lossless unless rank-gating is set)
        int32_t eff_spec_max_misses = spec_cache_max_misses;
        int32_t eff_spec_admit_max_rank = spec_admit_max_rank;
        bool    eff_spec_rank_priority = spec_rank_priority;
        if (jt_auto && !spec_manual_override && spec_verify_active && T > 1) {
            // only drop all draft misses (cm=0) when cache hit rate is genuinely high (>=88%);
            // otherwise keep top-rank misses protected (sar=1) so syntax/reasoning doesn't degrade
            const size_t spec_warm = std::max<size_t>(48, (size_t) (6 * std::max(1, total_cached_layers)));
            if (auto_decode_layers >= spec_warm) {
                if (auto_spec_cm0 && ewma_hr < 0.85) {
                    auto_spec_cm0 = false;
                } else if (!auto_spec_cm0 && ewma_hr >= 0.88) {
                    auto_spec_cm0 = true;
                }
            }
            if (auto_spec_cm0) {
                eff_spec_max_misses = 0;
                eff_spec_admit_max_rank = -1;
                eff_spec_rank_priority = false;
                ++auto_spec_cm0_calls;
            } else {
                eff_spec_max_misses = -1;
                eff_spec_admit_max_rank = 1;
                eff_spec_rank_priority = true;
                ++auto_spec_sar1_calls;
            }
        }
        // optional per-layer rank-gating schedule (e.g. "0-3:10,4-27:2,28-44:6,45-59:10") and spec protect floor
        static const auto depth_rd_table = []() {
            std::vector<int32_t> tbl(256, -1);
            const char * env = std::getenv("JT_DEPTH_RD_SCHEDULE");
            if (!env || !*env) return tbl;
            const char * p = env;
            while (*p) {
                while (*p == ',' || *p == ' ' || *p == ';') ++p;
                if (!*p) break;
                char * e1 = nullptr;
                long a = std::strtol(p, &e1, 10);
                if (e1 == p) break;
                long b = a;
                if (*e1 == '-') {
                    char * e2 = nullptr;
                    b = std::strtol(e1 + 1, &e2, 10);
                    e1 = e2;
                }
                if (*e1 != ':') break;
                char * e3 = nullptr;
                long kv = std::strtol(e1 + 1, &e3, 10);
                p = e3;
                for (long l = std::max<long>(0, a); l <= std::min<long>(255, b); ++l) {
                    tbl[(size_t) l] = (int32_t) kv;
                }
            }
            return tbl;
        }();
        static const int32_t spec_protect_min_layer = []() {
            const char * e = std::getenv("JT_SPEC_PROTECT_MIN_LAYER");
            return (e && *e) ? std::atoi(e) : 0;
        }();
        static const int32_t spec_ram_mid_rank = []() {
            const char * e = std::getenv("JT_SPEC_RAM_MID_RANK");
            return (e && *e) ? std::max(0, std::atoi(e)) : 0;
        }();
        static const int32_t spec_ram_max_rank_cfg = []() {
            if (const char * e = std::getenv("JT_SPEC_RAM_MAX_RANK"); e && *e) return std::max(0, std::atoi(e));
            if (const char * e = std::getenv("JT_SPEC_KEEP_RAM_HITS"); e && *e) return std::atoi(e) != 0 ? 100 : 0;
            return 3;
        }();
        static const bool depth_rd_drop_ram = []() {
            const char * e = std::getenv("JT_DEPTH_RD_DROP_RAM");
            return e && *e && std::atoi(e) != 0;
        }();
        static const bool nvme_nonblocking = []() {
            const char * e = std::getenv("JT_NVME_NONBLOCKING");
            return e && *e && std::atoi(e) != 0;
        }();
        static const int32_t nvme_bg_warm_max_rank = []() {
            const char * e = std::getenv("JT_NVME_BG_WARM_MAX_RANK");
            return (e && *e) ? std::atoi(e) : 0;
        }();
        static const int32_t nvme_bg_warm_budget = []() {
            const char * e = std::getenv("JT_NVME_BG_WARM_BUDGET");
            return (e && *e) ? std::atoi(e) : 2;
        }();
        static const float ram_pf_tau_override = []() {
            const char * e = std::getenv("JT_RAM_PF_TAU");
            return (e && *e) ? std::strtof(e, nullptr) : -1.0f;
        }();
        const bool eff_nvme_nonblocking = nvme_nonblocking && !lazy_exact_replay;
        // reap finished bg NVMe reads first so non-blocking path sees freshly landed RAM experts right away
        if (g.nvme_backed && eff_nvme_nonblocking && nvme_decode_inflight() > 0) {
            size_t dummy_u = 0, dummy_b = 0;
            nvme_reap_completions(false, nullptr, false, -1, dummy_u, dummy_b);
        }
        const int32_t layer_depth_k = (il >= 0 && il < 256) ? depth_rd_table[(size_t) il] : -1;
        int32_t eff_nvme_rd_k = (layer_depth_k >= 0) ? layer_depth_k : nvme_rd_admit_max_rank;
        const bool scoped_exact_replay = lazy_exact_replay &&
                (lazy_exact_tok_begin > 0 || lazy_exact_tok_end < T);
        if (lazy_exact_replay) {
            ++lazy_exact_replay_layers;
            if (!scoped_exact_replay && eff_nvme_rd_k >= 0) {
                eff_nvme_rd_k = std::max(eff_nvme_rd_k, lazy_exact_replay_rd);
            }
        }
        const bool is_edge_layer = (layer_depth_k < 0) && (cache_protect_edge_layers > 0 && first_cached_layer >= 0 &&
                (il < first_cached_layer + cache_protect_edge_layers ||
                 il > last_cached_layer  - cache_protect_edge_layers));
        const bool rd_rank_gate_active = !lazy_exact_replay &&
                ((cache_admit_max_rank > 0 && cache_admit_max_rank < K && !is_edge_layer) ||
                (depth_rd_drop_ram && layer_depth_k >= 0 && layer_depth_k < K)) &&
                T >= 1 && (T <= 8 || (spec_verify_active && T <= 16));
        const bool nvme_rd_gate_active = (g.nvme_backed && (eff_nvme_rd_k >= 0 || scoped_exact_replay) &&
                (scoped_exact_replay || eff_nvme_rd_k < K) && !is_edge_layer &&
                T >= 1 && (T <= 8 || (spec_verify_active && T <= 16)));
        const int32_t base_spec_max_misses = eff_spec_max_misses;
        const int32_t base_spec_admit_max_rank = eff_spec_admit_max_rank;
        const bool spec_gate_active = (!lazy_exact_replay || scoped_exact_replay) &&
                (spec_verify_active && (eff_spec_max_misses >= 0 || eff_spec_admit_max_rank >= 0) &&
                T > 1);
        const bool layer_ram_pinned_pre = g.nvme_backed && g.ram_pin_base[(size_t) l.owner] >= 0;
        if (spec_gate_active && il < spec_protect_min_layer && !layer_ram_pinned_pre) {
            eff_spec_max_misses = 0;
            eff_spec_admit_max_rank = 0;
        }
        size_t layer_spec_gated = 0;
        size_t layer_rd_gated = 0;
        std::vector<int32_t> bg_warm_cands;
        if ((rd_rank_gate_active || nvme_rd_gate_active || spec_gate_active) && g.zero_slots > 0 &&
                K > 0 && (size_t)(T * K) == ids.size()) {
            // combined spec-miss + rank-gating + per-layer SSD-miss gating pass
            if (spec_gate_active) ++spec_verify_calls;
            const int32_t * slots = g.cache.slot_map[l.owner];
            const int32_t * ram_slots = g.nvme_backed ? g.ram_cache.slot_map[l.owner] : nullptr;
            const bool layer_ram_pinned = g.nvme_backed && g.ram_pin_base[(size_t) l.owner] >= 0;
            const int32_t ne = g.cache.n_expert;
            const int64_t K_admit = rd_rank_gate_active
                    ? (int64_t) (depth_rd_drop_ram && layer_depth_k >= 0 ? layer_depth_k : cache_admit_max_rank)
                    : (nvme_rd_gate_active ? (int64_t) eff_nvme_rd_k : K);
            // 1 = pinned (hit or admitted), 2 = gated out
            std::vector<uint8_t> state_e((size_t) ne, 0);
            std::vector<int32_t> best_rank_spec((size_t) ne, (int32_t) K);
            std::vector<int32_t> freq_spec((size_t) ne, 0);
            std::vector<int32_t> first_ord_spec((size_t) ne, INT32_MAX);
            std::vector<int32_t> tail_gated_e;
            std::vector<int32_t> spec_cand_e;

            // pass 1: pin mandatory high-rank experts, VRAM hits, and pinned-RAM hits
            const int64_t t_base_end = spec_gate_active ? 1 : T;
            auto tok_is_base = [&](int64_t t) -> bool {
                return t < t_base_end || (scoped_exact_replay &&
                        t >= (int64_t) lazy_exact_tok_begin && t < (int64_t) lazy_exact_tok_end);
            };
            auto k_admit_for_tok = [&](int64_t t) -> int64_t {
                if (!scoped_exact_replay) return K_admit;
                const int64_t base_k = eff_nvme_rd_k >= 0 ? (int64_t) eff_nvme_rd_k : K;
                if (t >= (int64_t) lazy_exact_tok_begin && t < (int64_t) lazy_exact_tok_end) {
                    return std::max<int64_t>(base_k, (int64_t) lazy_exact_replay_rd);
                }
                return base_k;
            };
            for (int64_t t = 0; t < T; ++t) {
                if (!tok_is_base(t)) continue;
                const int64_t kt = k_admit_for_tok(t);
                for (int64_t k = 0; k < K; ++k) {
                    const int32_t e = ids[(size_t) (t * K + k)];
                    if (e < 0 || e >= ne) continue;
                    if (k < kt) {
                        state_e[(size_t) e] = 1;
                    } else if (slots[e] >= 0) {
                        state_e[(size_t) e] = 1;
                        ++rd_tail_hits_preserved;
                    } else if (nvme_rd_gate_active && !rd_rank_gate_active && (layer_ram_pinned || (ram_slots && ram_slots[e] >= 0 &&
                            (!eff_nvme_nonblocking || g.ram_slot_inflight[(size_t) ram_slots[e]] == 0)))) {
                        state_e[(size_t) e] = 1;
                        ++nvme_rd_ram_hits_preserved;
                    }
                }
            }
            if (spec_gate_active) {
                const int32_t spec_ram_max_rank = (g.nvme_backed && (layer_ram_pinned || ram_slots != nullptr))
                        ? ((il < spec_protect_min_layer && !layer_ram_pinned) ? spec_ram_mid_rank : spec_ram_max_rank_cfg)
                        : 0;
                for (int64_t t = 1; t < T; ++t) {
                    if (tok_is_base(t)) continue;
                    for (int64_t k = 0; k < K; ++k) {
                        const int32_t e = ids[(size_t) (t * K + k)];
                        if (e < 0 || e >= ne) continue;
                        if (slots[e] >= 0) {
                            state_e[(size_t) e] = 1;
                        } else if (k < spec_ram_max_rank && (layer_ram_pinned || (ram_slots[e] >= 0 &&
                                (!eff_nvme_nonblocking || g.ram_slot_inflight[(size_t) ram_slots[e]] == 0)))) {
                            state_e[(size_t) e] = 1;
                            ++nvme_rd_ram_hits_preserved;
                        }
                    }
                }
            }
            for (int64_t t = 0; t < T; ++t) {
                if (!tok_is_base(t)) continue;
                const int64_t kt = k_admit_for_tok(t);
                for (int64_t k = kt; k < K; ++k) {
                    const int32_t e = ids[(size_t) (t * K + k)];
                    if (e < 0 || e >= ne || state_e[(size_t) e] != 0) continue;
                    state_e[(size_t) e] = 2;
                    tail_gated_e.push_back(e);
                    if (!layer_ram_pinned && nvme_bg_warm_max_rank > 0 && k < nvme_bg_warm_max_rank && ram_slots && ram_slots[e] < 0) {
                        bg_warm_cands.push_back(e);
                    }
                }
            }
            if (spec_gate_active) {
                int32_t ord = 0;
                for (int64_t t = 1; t < T; ++t) {
                    if (tok_is_base(t)) continue;
                    for (int64_t k = 0; k < K; ++k) {
                        const int32_t e = ids[(size_t) (t * K + k)];
                        if (e < 0 || e >= ne || state_e[(size_t) e] == 1) continue;
                        if (state_e[(size_t) e] == 0 || first_ord_spec[(size_t) e] == INT32_MAX) {
                            state_e[(size_t) e] = 2;
                            spec_cand_e.push_back(e);
                            first_ord_spec[(size_t) e] = ord++;
                        }
                        if ((int32_t) k < best_rank_spec[(size_t) e]) best_rank_spec[(size_t) e] = (int32_t) k;
                        ++freq_spec[(size_t) e];
                    }
                }
                if (eff_spec_rank_priority && spec_cand_e.size() > 1) {
                    std::sort(spec_cand_e.begin(), spec_cand_e.end(), [&](int32_t a, int32_t b) {
                        if (best_rank_spec[(size_t) a] != best_rank_spec[(size_t) b]) {
                            return best_rank_spec[(size_t) a] < best_rank_spec[(size_t) b];
                        }
                        if (freq_spec[(size_t) a] != freq_spec[(size_t) b]) {
                            return freq_spec[(size_t) a] > freq_spec[(size_t) b];
                        }
                        return first_ord_spec[(size_t) a] < first_ord_spec[(size_t) b];
                    });
                }
            }

            // on fused CUDA MMVQ (T<=16, no bias, quantized), map gated experts to -1 so kernels early-exit
            // instead of multiplying zeroed weight banks
            const bool use_zero_skip = zero_skip_enabled && l.zero_skip_safe && graph_has_fused_moe &&
                    T >= 1 && T <= 16
#ifdef GGML_USE_CUDA
                    && ggml_backend_is_cuda(backend)
#else
                    && false
#endif
                    ;
            std::vector<std::pair<int32_t, int32_t>> gated_zero; // (expert, slot_or_-1)
            std::vector<uint64_t> tok_zero((size_t) T, 0);
            auto try_assign_zero = [&](int32_t e, bool is_spec_miss) {
                if (use_zero_skip) {
                    gated_zero.push_back({ e, -1 });
                    ++zero_skip_assigned;
                    if (is_spec_miss) {
                        ++spec_gated_misses;
                        ++layer_spec_gated;
                    } else {
                        ++rd_tail_gated_misses;
                        ++layer_rd_gated;
                        if (nvme_rd_gate_active && !rd_rank_gate_active) ++nvme_rd_ssd_misses_gated;
                    }
                    return;
                }
                uint64_t used = 0;
                bool dup_in_tok = false;
                for (int64_t t = 0; t < T && !dup_in_tok; ++t) {
                    int cnt = 0;
                    for (int64_t k = 0; k < K; ++k) {
                        if (ids[(size_t) (t * K + k)] == e) ++cnt;
                    }
                    if (cnt > 1) dup_in_tok = true;
                    else if (cnt == 1) used |= tok_zero[(size_t) t];
                }
                int32_t z = 0;
                while (z < g.zero_slots && (used & (UINT64_C(1) << z))) ++z;
                if (dup_in_tok || z >= g.zero_slots) {
                    state_e[(size_t) e] = 1;
                    if (is_spec_miss) ++spec_kept_misses;
                } else {
                    for (int64_t t = 0; t < T; ++t) {
                        for (int64_t k = 0; k < K; ++k) {
                            if (ids[(size_t) (t * K + k)] == e) tok_zero[(size_t) t] |= (UINT64_C(1) << z);
                        }
                    }
                    gated_zero.push_back({ e, g.n_slots + z });
                    if (is_spec_miss) {
                        ++spec_gated_misses;
                        ++layer_spec_gated;
                    } else {
                        ++rd_tail_gated_misses;
                        ++layer_rd_gated;
                        if (nvme_rd_gate_active && !rd_rank_gate_active) ++nvme_rd_ssd_misses_gated;
                    }
                }
            };

            for (int32_t e : tail_gated_e) {
                // base tail misses stay gated unless spec admits them below
                if (!spec_gate_active || best_rank_spec[(size_t) e] >= (int32_t) K) {
                    try_assign_zero(e, false);
                }
            }
            if (spec_gate_active) {
                int32_t admitted = 0;
                const int32_t max_m = eff_spec_max_misses >= 0 ? eff_spec_max_misses : INT32_MAX;
                for (int32_t e : spec_cand_e) {
                    const bool rank_ok = (eff_spec_admit_max_rank < 0) || (best_rank_spec[(size_t) e] < eff_spec_admit_max_rank);
                    if (rank_ok && admitted < max_m) {
                        state_e[(size_t) e] = 1;
                        ++admitted;
                        ++spec_kept_misses;
                        continue;
                    }
                    try_assign_zero(e, true);
                }
                // catch any tail_gated_e that didn't go through spec_cand_e above
                for (int32_t e : tail_gated_e) {
                    if (best_rank_spec[(size_t) e] < (int32_t) K && state_e[(size_t) e] == 2) {
                        // check not already in gated_zero
                        bool found = false;
                        for (const auto & gz : gated_zero) if (gz.first == e) { found = true; break; }
                        if (!found) try_assign_zero(e, false);
                    }
                }
            }
            if (lazy_exact_stats_enabled && !lazy_exact_replay && T >= 1 && T <= 16) {
                last_drop_stats.n_tokens = (int32_t) T;
                last_drop_stats.n_expert_used = (int32_t) K;
                ++last_drop_stats.n_gated_layers;
                if (have_rw) {
                    last_drop_stats.has_mass = true;
                }
                for (int64_t t = 0; t < T; ++t) {
                    for (int64_t k = 0; k < K; ++k) {
                        const int32_t e = ids[(size_t) (t * K + k)];
                        if (e >= 0 && e < ne && state_e[(size_t) e] == 2) {
                            if (k == 0) ++last_drop_stats.drop_r0[(size_t) t];
                            if (k <= 1) ++last_drop_stats.drop_r01[(size_t) t];
                            ++last_drop_stats.drop_all[(size_t) t];
                            if (have_rw) {
                                last_drop_stats.drop_mass[(size_t) t] += rw_buf[(size_t) (t * K + k)];
                            }
                            if (g.nvme_backed && !layer_ram_pinned && k < lazy_exact_replay_rd &&
                                    (!ram_slots || ram_slots[e] < 0)) {
                                lazy_exact_pass1_misses[(size_t) t].push_back({ il, e });
                            }
                        }
                    }
                }
            }
            int32_t anchor = -1;
            for (size_t i = 0; i < ids.size(); ++i) {
                const int32_t e = ids[i];
                if (e >= 0 && e < ne && state_e[(size_t) e] != 2) { anchor = e; break; }
            }
            if (anchor >= 0) {
                spec_filtered_ids.resize(ids.size());
                for (size_t i = 0; i < ids.size(); ++i) {
                    const int32_t e = ids[i];
                    spec_filtered_ids[i] = (e >= 0 && e < ne && state_e[(size_t) e] == 2) ? anchor : e;
                }
                if (!g.cache.plan(l.owner, spec_filtered_ids.data(), spec_filtered_ids.size(), T, fills, n_hit, n_eviction, l.owner == il)) {
                    GGML_ABORT("MoE cache slot count is smaller than the routed expert set");
                }
            } else {
                fills.clear();
                n_hit = 0;
                n_eviction = 0;
            }
            if (!gated_zero.empty()) {
                spec_upload_map.assign(g.cache.slot_map[l.owner], g.cache.slot_map[l.owner] + ne);
                for (const auto & gz : gated_zero) {
                    spec_upload_map[(size_t) gz.first] = gz.second;
                }
                use_spec_upload_map = true;
            }
        } else {
            if (!g.cache.plan(l.owner, ids.data(), ids.size(), n_tokens, fills, n_hit, n_eviction, l.owner == il)) {
                GGML_ABORT("MoE cache slot count is smaller than the routed expert set");
            }
        }
        if (periodic_track_cpu && n_tokens == 1) {
            l.periodic_generation = periodic_graph_generation;
            l.periodic_selected = g.cache.uniq;
        }
        // check hit/waste on prefetches launched by layer il-1
        size_t pf_hits = 0;
        size_t pf_wasted_now = 0;
        if (la_pending_layer == il && !la_pending_experts.empty()) {
            for (int32_t pe : la_pending_experts) {
                if (pe >= 0 && pe < g.cache.n_expert && g.cache.seen[pe] == g.cache.seen_gen) {
                    ++pf_hits;
                    ++la_prefetch_hits;
                } else {
                    ++pf_wasted_now;
                    ++la_prefetch_wasted;
                }
            }
            const size_t pf_tot_now = pf_hits + pf_wasted_now;
            if (pf_tot_now > 0) {
                const double p_now = (double) pf_hits / (double) pf_tot_now;
                ewma_la_prec = 0.95 * ewma_la_prec + 0.05 * p_now;
            }
            la_pending_experts.clear();
            la_pending_layer = -1;
        } else if (la_pending_layer >= 0 && la_pending_layer != il) {
            la_pending_experts.clear();
            la_pending_layer = -1;
        }
#ifdef GGML_USE_CUDA
        const bool use_copy_stream = (lookahead_graph_active() || g.nvme_backed) && ggml_backend_is_cuda(backend);
#else
        const bool use_copy_stream = false;
#endif
        size_t bytes = 0;
        if (g.nvme_backed) {
            ++nvme_layer_gen;
            // reap completed bg NVMe reads before checking Tier-2 RAM
            size_t dummy_u = 0, dummy_b = 0;
            if (nvme_decode_inflight() > 0) {
                nvme_reap_completions(false, nullptr, false, -1, dummy_u, dummy_b);
            }
            const int32_t active_ig = l.group;
            struct pending_nvme_fill { int32_t expert; int32_t vram_slot; int32_t ram_slot; };
            std::vector<pending_nvme_fill> cold_list;
            cold_list.reserve(fills.size());
            size_t remaining_nvme = 0;
            size_t ram_ev = 0;

            auto is_ram_protected = [&](int32_t s, int32_t key) {
                if (g.ram_slot_inflight[(size_t) s] > 0) return true;
                if (g.ram_slot_h2d_gen[(size_t) s] == nvme_layer_gen) return true;
                if (g.ram_slot_pending_vram[(size_t) s] >= 0) return true;
                if (key >= 0 && g.ram_cache.key_layer(key) == l.owner &&
                        g.cache.seen[(size_t) g.ram_cache.key_expert(key)] == g.cache.seen_gen) {
                    return true;
                }
                return false;
            };

            const int32_t pin_base = g.ram_pin_base[(size_t) l.owner];
            size_t uploaded_exps = 0;
            for (const auto & f : fills) {
                const int32_t e = f.expert;
                const int32_t vs = f.slot;
                if (pin_base >= 0) {
                    // O(1) lookup in statically pinned RAM partition
                    const int32_t rs = pin_base + e;
                    ++nvme_t2_pin_hits;
                    ++nvme_t2_ram_hits;
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        ggml_tensor * bank = g.banks[ip];
                        const size_t expert_size = l.experts[ip]->nb[2];
                        const size_t vram_stride = g.bank_part_stride[ip];
                        const uint8_t * src_ptr = nvme_ram_expert_ptr(g, l, rs, ip);
#ifdef GGML_USE_CUDA
                        if (use_copy_stream) {
                            ggml_backend_cuda_set_tensor_async_copy(backend, bank, src_ptr,
                                    (size_t) vs * vram_stride, expert_size);
                        } else
#endif
                        {
                            ggml_backend_tensor_set_async(backend, bank, src_ptr,
                                    (size_t) vs * vram_stride, expert_size);
                        }
                        bytes += expert_size;
                    }
                    continue;
                }
                bool was_hit = false;
                int32_t rs = g.ram_cache.admit_slot_protected(l.owner, e, n_tokens, false, false,
                        is_ram_protected, was_hit, ram_ev);
                if (rs < 0) {
                    // everything temporarily in-flight; drain completions with active_ig so pending_vram slots upload cleanly
                    while (nvme_decode_inflight() > 0) {
                        nvme_reap_completions(true, backend, use_copy_stream, active_ig, uploaded_exps, bytes);
                        rs = g.ram_cache.admit_slot_protected(l.owner, e, n_tokens, false, false,
                                is_ram_protected, was_hit, ram_ev);
                        if (rs >= 0) break;
                    }
                    GGML_ASSERT(rs >= 0 && "jt_nvme: Tier-2 RAM cache exhausted");
                }
                if (was_hit) {
                    if (g.ram_slot_is_pf[(size_t) rs]) {
                        ++nvme_pf_hits;
                        g.ram_slot_is_pf[(size_t) rs] = 0;
                    } else {
                        ++nvme_t2_ram_hits;
                    }
                    g.ram_slot_h2d_gen[(size_t) rs] = nvme_layer_gen;
                    if (g.ram_slot_inflight[(size_t) rs] == 0) {
                        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                            ggml_tensor * bank = g.banks[ip];
                            const size_t expert_size = l.experts[ip]->nb[2];
                            const size_t vram_stride = g.bank_part_stride[ip];
                            const uint8_t * src_ptr = nvme_ram_expert_ptr(g, l, rs, ip);
#ifdef GGML_USE_CUDA
                            if (use_copy_stream) {
                                ggml_backend_cuda_set_tensor_async_copy(backend, bank, src_ptr,
                                        (size_t) vs * vram_stride, expert_size);
                            } else
#endif
                            {
                                ggml_backend_tensor_set_async(backend, bank, src_ptr,
                                        (size_t) vs * vram_stride, expert_size);
                            }
                            bytes += expert_size;
                        }
                    } else {
                        g.ram_slot_pending_vram[(size_t) rs] = vs;
                        ++remaining_nvme;
                    }
                } else {
                    if (ram_ev > 0 && g.ram_slot_is_pf[(size_t) rs]) {
                        ++nvme_pf_wasted;
                        g.ram_slot_is_pf[(size_t) rs] = 0;
                    }
                    ++nvme_t3_ssd_fills;
                    g.ram_slot_h2d_gen[(size_t) rs] = nvme_layer_gen;
                    g.ram_slot_pending_vram[(size_t) rs] = vs;
                    cold_list.push_back({ e, vs, rs });
                    ++remaining_nvme;
                }
            }

            if (remaining_nvme > 0) {
                const int64_t t_nvme0 = ggml_time_us();
                const size_t n_cold = cold_list.size();
                size_t cold_idx = 0;
                // keep QD bounded on normal decode/prefill; allow higher headroom during lazy-exact replay
                // and dual-drive striping so urgent layer misses enqueue alongside cross-layer pre-warm reads
                const size_t max_inflight_sqes = lazy_exact_replay
                        ? (decode_stripe_enabled ? 96 : 64)
                        : (decode_stripe_enabled ? 36 : 24);
                if (nvme_debug) {
                    std::fprintf(stderr, "[nvme_dbg] L%d T=%lld fills=%zu cold=%zu rem=%zu upl=%zu infl=%zu\n",
                            il, (long long) T, fills.size(), n_cold, remaining_nvme, uploaded_exps, nvme_decode_inflight());
                }
                while (uploaded_exps < remaining_nvme) {
                    bool queued_any = false;
                    while (cold_idx < n_cold && (nvme_decode_inflight() < max_inflight_sqes || (!queued_any && nvme_decode_inflight() == 0))) {
                        const auto & cf = cold_list[cold_idx++];
                        nvme_enqueue_expert(active_ig, g, l, cf.expert, cf.ram_slot, false);
                        queued_any = true;
                        if (nvme_decode_inflight() >= max_inflight_sqes) break;
                    }
                    if (queued_any) {
                        nvme_decode_submit();
                    }
                    if (nvme_decode_inflight() == 0 && uploaded_exps < remaining_nvme) {
                        GGML_ABORT("jt_nvme: deadlock guard L%d upl=%zu rem=%zu cold=%zu/%zu",
                                il, uploaded_exps, remaining_nvme, cold_idx, n_cold);
                    }
                    nvme_reap_completions(true, backend, use_copy_stream, active_ig, uploaded_exps, bytes);
                }
                const int64_t dt_nvme = std::max<int64_t>(0, ggml_time_us() - t_nvme0);
                nvme_wait_us_total += (uint64_t) dt_nvme;
                if (prof_is_dec) {
                    prof_dec_nvme_wait_us += (uint64_t) dt_nvme;
                    if (il >= 45) prof_dec_nvme_wait_late_us += (uint64_t) dt_nvme;
                    prof_dec_t3_fills += (uint64_t) remaining_nvme;
                }
                if (remaining_nvme > 0 && T <= 8 && dt_nvme > 20) {
                    const double per_e = std::clamp((double) dt_nvme / (double) remaining_nvme, 150.0, 5000.0);
                    nvme_expert_read_us = 0.90 * nvme_expert_read_us + 0.10 * per_e;
                }
            }
            if (pin_base < 0 && g.ram_cache.policy == llama_moe_cache_policy_detail::kind::classlru && l.owner == il) {
                g.ram_cache.clock[(size_t) l.owner] += n_tokens;
            }
            // fire-and-forget bg warming into Tier-2 RAM for gated base misses (no GPU wait)
            const size_t max_bg_inflight = decode_stripe_enabled ? 72 : 48;
            if (!lazy_exact_replay && !bg_warm_cands.empty() && nvme_bg_warm_budget > 0 && nvme_decode_inflight() < max_bg_inflight) {
                int32_t launched_bg = 0;
                for (int32_t be : bg_warm_cands) {
                    if (launched_bg >= nvme_bg_warm_budget || nvme_decode_inflight() >= max_bg_inflight) break;
                    if (g.ram_cache.slot_map[(size_t) l.owner][be] >= 0) continue;
                    bool was_hit = false;
                    size_t ev = 0;
                    const int32_t rs = g.ram_cache.admit_slot_protected(l.owner, be, T, false, true,
                            is_ram_protected, was_hit, ev);
                    if (rs < 0 || was_hit) continue;
                    if (ev > 0 && g.ram_slot_is_pf[(size_t) rs]) {
                        ++nvme_pf_wasted;
                        g.ram_slot_is_pf[(size_t) rs] = 0;
                    }
                    nvme_enqueue_expert(active_ig, g, l, be, rs, true);
                    ++launched_bg;
                    ++nvme_pf_launched;
                }
                if (launched_bg > 0) {
                    nvme_decode_submit();
                }
            }
        } else {
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                ggml_tensor * bank = g.banks[ip];
                const size_t expert_size = w->nb[2];
                const size_t vram_stride = g.bank_part_stride[ip];
                for (size_t i = 0; i < fills.size();) {
                    size_t n = 1;
                    while (vram_stride == expert_size && i+n < fills.size() && fills[i+n].expert == fills[i].expert + (int32_t)n &&
                            fills[i+n].slot == fills[i].slot + (int32_t)n) ++n;
#ifdef GGML_USE_CUDA
                    if (use_copy_stream) {
                        ggml_backend_cuda_set_tensor_async_copy(backend, bank,
                                (const uint8_t *) w->data + fills[i].expert*expert_size,
                                fills[i].slot*vram_stride, n*expert_size);
                    } else
#endif
                    {
                        ggml_backend_tensor_set_async(backend, bank,
                                (const uint8_t *) w->data + fills[i].expert*expert_size,
                                fills[i].slot*vram_stride, n*expert_size);
                    }
                    bytes += n*expert_size;
                    i += n;
                }
            }
        }
#ifdef GGML_USE_CUDA
        if (use_copy_stream && (d.copy_stream_pending || !fills.empty())) {
            // order stream 0 after copy stream 7 for layer il (before queuing il+1 prefetches below)
            ggml_backend_cuda_copy_stream_sync_to_compute(backend);
            d.copy_stream_pending = false;
        } else if (!use_copy_stream && d.copy_stream_pending && ggml_backend_is_cuda(backend)) {
            ggml_backend_cuda_copy_stream_sync_to_compute(backend);
            d.copy_stream_pending = false;
        }
#endif
        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        const size_t true_hits = n_hit >= pf_hits ? n_hit - pf_hits : 0;
        st.hits += true_hits;
        st.gpu_fills += fills.size();
        st.evictions += n_eviction;
        st.logical_uploaded_bytes += bytes;
        if (use_copy_stream && T <= 16) la_ondemand_bytes += bytes;
        if (T >= 1 && (T <= 8 || (spec_verify_active && T <= 16))) {
            const double m_now = (double) (fills.size() + pf_hits);
            // compute un-gated hit rate (counting gated cold misses too) so cm=0/sar=1 doesn't fake a high ewma_hr
            const double true_m_hr = m_now + (double) (layer_spec_gated + layer_rd_gated);
            const double denom = (double) true_hits + true_m_hr;
            const double hr_now = denom > 0.0 ? (double) true_hits / denom : 1.0;
            const double a_fast = auto_decode_layers < 24 ? 0.15 : 0.02;
            const double a_gate = auto_decode_layers < (size_t) (4 * std::max(1, total_cached_layers)) ? 0.02 : 0.004;
            ewma_m_layer = (1.0 - a_fast) * ewma_m_layer + a_fast * m_now;
            ewma_m_gate  = (1.0 - a_gate) * ewma_m_gate  + a_gate * m_now;
            ewma_hr      = (1.0 - a_gate) * ewma_hr      + a_gate * hr_now;
        }
        // upload slot map on stream 0 BEFORE il+1 prefetching evicts non-active entries
        const int32_t * final_map_i32 = use_spec_upload_map ? spec_upload_map.data() : g.cache.slot_map[l.owner];
        if (prof_is_dec) {
            const int32_t ne_p = g.cache.n_expert;
            uint8_t seen_u[1024] = {0};
            for (size_t idx = 0; idx < ids.size(); ++idx) {
                const int32_t e = ids[idx];
                if (e < 0 || e >= ne_p) continue;
                ++prof_dec_tk_total;
                const int32_t sl = final_map_i32[e];
                if (sl < 0 || sl >= g.n_slots) {
                    ++prof_dec_tk_zero;
                } else if (e < 1024 && !seen_u[e]) {
                    seen_u[e] = 1;
                    ++prof_dec_unique_active;
                }
            }
            prof_dec_t2_hits += (uint64_t) fills.size();
        }
        const void * map_src = (const void *) final_map_i32;
        if (gate_renorm_gamma > 0.0f && K > 0 && (size_t) (T * K) == ids.size()) {
            if (have_rw && cur_rw) {
                const int32_t ne_r = g.cache.n_expert;
                bool modified = false;
                for (int64_t t = 0; t < T; ++t) {
                    float w_tot = 0.0f;
                    float w_surv = 0.0f;
                    int n_gated = 0;
                    for (int64_t k = 0; k < K; ++k) {
                        const int32_t e = ids[(size_t) (t * K + k)];
                        const float w = rw_buf[(size_t) (t * K + k)];
                        w_tot += w;
                        const int32_t sl = (e >= 0 && e < ne_r) ? final_map_i32[e] : -1;
                        if (sl < 0 || sl >= g.n_slots) {
                            ++n_gated;
                        } else {
                            w_surv += w;
                        }
                    }
                    if (n_gated > 0 && w_surv > 1e-6f && w_tot > w_surv * 1.001f) {
                        const float mult = std::min(gate_renorm_max, std::pow(w_tot / w_surv, gate_renorm_gamma));
                        for (int64_t k = 0; k < K; ++k) {
                            const int32_t e = ids[(size_t) (t * K + k)];
                            const int32_t sl = (e >= 0 && e < ne_r) ? final_map_i32[e] : -1;
                            if (sl < 0 || sl >= g.n_slots) {
                                rw_buf[(size_t) (t * K + k)] = 0.0f;
                            } else {
                                rw_buf[(size_t) (t * K + k)] *= mult;
                            }
                        }
                        modified = true;
                        ++gate_renorm_applied;
                    }
                }
                if (modified) {
                    ggml_backend_tensor_set_async(backend, cur_rw, rw_buf.data(), 0, ggml_nbytes(cur_rw));
                }
            } else {
                ++gate_renorm_skipped;
            }
        }
        ggml_backend_tensor_set_async(backend, dst, map_src, 0, ggml_nbytes(src));

        size_t launched_pf_count = 0;
#ifdef GGML_USE_CUDA
        // queue async lookahead prefetches for layer il+1 (top-(K+1) + margin gate)
        if (use_copy_stream && have_la && T >= 1 && (T <= 8 || (spec_verify_active && T <= 16)) && can_lookahead(il, il + 1)) {
            const int32_t next_il = il + 1;
            const layer & nl = layers[next_il];
            const group & ng = groups[nl.group];
            const int64_t T_la = (int64_t) (la_scores_buf.size() / (size_t) la_ne);
            const bool is_edge_next = (cache_protect_edge_layers > 0 && first_cached_layer >= 0 &&
                    (next_il < first_cached_layer + cache_protect_edge_layers ||
                     next_il > last_cached_layer  - cache_protect_edge_layers));
            const bool rd_next = (cache_admit_max_rank > 0 && cache_admit_max_rank < K && !is_edge_next);
            const bool use_margin = (la_margin_tau >= 0.0f && la_topk_override <= 0);
            const int32_t k_fixed = lookahead_topk((int32_t) K);
            const int32_t k_eff = use_margin
                    ? (rd_next ? std::min<int32_t>((int32_t) K, cache_admit_max_rank) : (int32_t) K)
                    : ((rd_next && la_topk_override <= 0) ? std::min<int32_t>(k_fixed, cache_admit_max_rank) : k_fixed);
            const int32_t k_extract = std::min<int32_t>(la_ne, std::min<int32_t>(32, std::max<int32_t>(k_eff, (int32_t) K) + 1));
            la_score_entry top_buf[32];

            la_cand.clear();
            la_cand_rank.clear();
            la_cand_margin.clear();
            la_cand_ssd_ok.clear();
            auto push_cand = [&](int32_t id, int32_t r, float margin, bool ssd_ok) {
                la_cand.push_back(id);
                la_cand_rank.push_back(r);
                la_cand_margin.push_back(margin);
                la_cand_ssd_ok.push_back(ssd_ok ? 1 : 0);
            };
            auto append_row_candidates = [&](int64_t row_t, int32_t max_r) {
                if (row_t < 0 || row_t >= T_la || max_r <= 0) return;
                const float * row_scores = la_scores_buf.data() + (size_t) row_t * (size_t) la_ne;
                const int32_t cnt = extract_topk_scores(row_scores, la_ne, k_extract, top_buf);
                const int32_t lim = std::min(cnt, max_r);
                if (use_margin && cnt > (int32_t) K) {
                    const float s0 = top_buf[0].score;
                    const float sK = top_buf[(int32_t) K].score;
                    const float spread = s0 - sK;
                    if (!(spread > 1e-6f)) {
                        la_margin_skipped += (size_t) lim;
                        return;
                    }
                    const float inv_spread = 1.0f / spread;
                    for (int32_t r = 0; r < lim; ++r) {
                        const float margin = (top_buf[r].score - sK) * inv_spread;
                        if (margin >= la_margin_tau) {
                            push_cand(top_buf[r].id, r, margin, true);
                        } else {
                            la_margin_skipped += (size_t) (lim - r);
                            break;
                        }
                    }
                } else {
                    for (int32_t r = 0; r < lim; ++r) {
                        push_cand(top_buf[r].id, r, 1.0f, true);
                    }
                }
            };

            append_row_candidates(0, k_eff);
            if (T_la > 1) {
                if (spec_verify_active) {
                    // compute next_il's draft admission limits separately so layer il<protect_min still prefetches il+1
                    int32_t next_spec_max_misses = base_spec_max_misses;
                    int32_t next_spec_admit_max_rank = base_spec_admit_max_rank;
                    if ((!lazy_exact_replay || scoped_exact_replay) &&
                        (next_spec_max_misses >= 0 || next_spec_admit_max_rank >= 0) &&
                        next_il < spec_protect_min_layer) {
                        next_spec_max_misses = 0;
                        next_spec_admit_max_rank = 0;
                    }
                    const int32_t k_spec_ssd = (next_spec_max_misses != 0)
                            ? ((next_spec_admit_max_rank > 0) ? std::min<int32_t>(k_eff, next_spec_admit_max_rank) : k_eff)
                            : 0;
                    const int32_t next_pin_chk = ng.nvme_backed ? ng.ram_pin_base[(size_t) nl.owner] : -1;
                    const int32_t next_spec_ram_k = (ng.nvme_backed && (next_pin_chk >= 0 || ng.ram_cache.n_slots > 0))
                            ? ((next_il < spec_protect_min_layer) ? spec_ram_mid_rank : spec_ram_max_rank_cfg)
                            : 0;
                    const int32_t k_spec_total = std::min<int32_t>(k_eff, std::max<int32_t>(k_spec_ssd, next_spec_ram_k));
                    if (k_spec_total > 0) {
                        la_score_entry spec_rows[16][32];
                        int32_t spec_cnt[16] = { 0 };
                        const int64_t t_lim = std::min<int64_t>(T_la, 16);
                        for (int64_t t = 1; t < t_lim; ++t) {
                            const float * row_scores = la_scores_buf.data() + (size_t) t * (size_t) la_ne;
                            spec_cnt[t] = extract_topk_scores(row_scores, la_ne, k_extract, spec_rows[t]);
                        }
                        for (int32_t r = 0; r < k_spec_total; ++r) {
                            const bool r_ssd_ok = (r < k_spec_ssd);
                            for (int64_t t = 1; t < t_lim; ++t) {
                                if (r >= spec_cnt[t]) continue;
                                float margin = 1.0f;
                                if (use_margin && spec_cnt[t] > (int32_t) K) {
                                    const float s0 = spec_rows[t][0].score;
                                    const float sK = spec_rows[t][(int32_t) K].score;
                                    const float spread = s0 - sK;
                                    margin = (spread > 1e-6f) ? ((spec_rows[t][r].score - sK) / spread) : 0.0f;
                                    if (!(spread > 1e-6f) || margin < la_margin_tau) {
                                        ++la_margin_skipped;
                                        continue;
                                    }
                                }
                                push_cand(spec_rows[t][r].id, r, margin, r_ssd_ok);
                            }
                        }
                    }
                } else {
                    for (int64_t t = 1; t < T_la; ++t) {
                        append_row_candidates(t, k_eff);
                    }
                }
            }
            const int32_t p_budget = compute_dynamic_p_budget(ng, T);
            size_t pf_evictions = 0;
            if (ng.nvme_backed) {
                // Dual-tier lookahead:
                //  - RAM hits -> VRAM via async copy stream
                //  - cold SSD -> pinned RAM via non-blocking io_uring (stricter margin, skip SSD-gated tail ranks)
                group & ng_mut = groups[(size_t) nl.group];
                const int32_t * next_vram_slots = ng_mut.cache.slot_map[(size_t) nl.owner];
                const int32_t * next_ram_slots  = ng_mut.ram_cache.slot_map[(size_t) nl.owner];
                const int32_t   next_pin_base   = ng_mut.ram_pin_base[(size_t) nl.owner];
                const int32_t   next_depth_k    = (next_il >= 0 && next_il < 256) ? depth_rd_table[(size_t) next_il] : -1;
                int32_t         eff_nvme_rd_next = (next_depth_k >= 0) ? next_depth_k : nvme_rd_admit_max_rank;
                if (lazy_exact_replay && !scoped_exact_replay && eff_nvme_rd_next >= 0) {
                    eff_nvme_rd_next = std::max(eff_nvme_rd_next, lazy_exact_replay_rd);
                }
                const bool      nvme_rd_next    = (eff_nvme_rd_next >= 0 && eff_nvme_rd_next < K && (next_depth_k >= 0 || !is_edge_next));
                // RAM->VRAM async copies don't hit SSD, but a 0.15 margin floor avoids evicting warm VRAM slots on low-confidence draft guesses
                const float     eff_ram_tau     = (ram_pf_tau_override >= 0.0f)
                        ? ram_pf_tau_override
                        : std::max(0.15f, la_margin_tau);
                la_cand_ram.clear();
                la_cand_ssd.clear();
                for (size_t ci = 0; ci < la_cand.size(); ++ci) {
                    const int32_t ce = la_cand[ci];
                    const int32_t cr = la_cand_rank[ci];
                    const float   cm = la_cand_margin[ci];
                    if (ce < 0 || ce >= ng_mut.cache.n_expert) continue;
                    if (next_vram_slots[ce] >= 0) continue; // already in VRAM
                    if (next_pin_base >= 0) {
                        if (cm >= eff_ram_tau) {
                            la_cand_ram.push_back(ce);
                        }
                        continue;
                    }
                    const int32_t rs = next_ram_slots[ce];
                    if (rs >= 0) {
                        if (ng_mut.ram_slot_inflight[(size_t) rs] == 0 && cm >= eff_ram_tau) {
                            la_cand_ram.push_back(ce);
                        }
                    } else {
                        if (!la_cand_ssd_ok[ci]) continue;
                        if (nvme_rd_next && cr >= eff_nvme_rd_next) continue;
                        if (cm >= nvme_pf_margin_tau) {
                            la_cand_ssd.push_back(ce);
                        }
                    }
                }
                if (!la_cand_ram.empty()) {
                    ng_mut.cache.plan_prefetch(nl.owner, l.owner, la_cand_ram.data(), la_cand_ram.size(),
                            p_budget, la_fills, pf_evictions);
                    if (!la_fills.empty()) {
                        size_t pf_bytes = 0;
                        for (size_t i = 0; i < la_fills.size(); ++i) {
                            const int32_t ce = la_fills[i].expert;
                            const int32_t vs = la_fills[i].slot;
                            const int32_t rs = (next_pin_base >= 0) ? (next_pin_base + ce) : next_ram_slots[ce];
                            if (next_pin_base < 0) {
                                GGML_ASSERT(rs >= 0 && ng_mut.ram_slot_inflight[(size_t) rs] == 0);
                                ng_mut.ram_slot_h2d_gen[(size_t) rs] = nvme_layer_gen;
                            }
                            for (size_t ip = 0; ip < nl.experts.size(); ++ip) {
                                ggml_tensor * bank = ng_mut.banks[ip];
                                const size_t expert_size = nl.experts[ip]->nb[2];
                                const size_t vram_stride = ng_mut.bank_part_stride[ip];
                                ggml_backend_cuda_set_tensor_async_copy(backend, bank,
                                        nvme_ram_expert_ptr(ng_mut, nl, rs, ip),
                                        (size_t) vs * vram_stride, expert_size);
                                pf_bytes += expert_size;
                            }
                        }
                        d.copy_stream_pending = true;
                        la_pending_layer = next_il;
                        la_pending_experts.clear();
                        la_pending_experts.reserve(la_fills.size());
                        for (const auto & f : la_fills) la_pending_experts.push_back(f.expert);
                        launched_pf_count = la_fills.size();
                        la_prefetched += la_fills.size();
                        la_prefetch_bytes += pf_bytes;
                        st.gpu_fills += la_fills.size();
                        st.evictions += pf_evictions;
                        st.logical_uploaded_bytes += pf_bytes;
                    }
                }
                int32_t p_nvme = (nvme_prefetch_max >= 0)
                        ? nvme_prefetch_max
                        : std::clamp<int32_t>((int32_t) std::ceil((ewma_t_compute_us[T] > 0.0 ? ewma_t_compute_us[T] : 300.0) /
                                std::max(150.0, nvme_expert_read_us)), 1, 3);
                if (lazy_exact_replay && !scoped_exact_replay && nvme_prefetch_max < 0) {
                    p_nvme = std::max(p_nvme, lazy_exact_replay_rd);
                }
                if (p_nvme > 0 && !la_cand_ssd.empty() && nvme_decode_inflight() < (decode_stripe_enabled ? 96u : 64u)) {
                    auto is_ram_pf_protected = [&](int32_t s, int32_t key) {
                        if (ng_mut.ram_slot_inflight[(size_t) s] > 0) return true;
                        if (ng_mut.ram_slot_h2d_gen[(size_t) s] == nvme_layer_gen) return true;
                        if (ng_mut.ram_slot_pending_vram[(size_t) s] >= 0) return true;
                        if (key >= 0 && ng_mut.ram_cache.key_layer(key) == l.owner &&
                                g.cache.seen[(size_t) ng_mut.ram_cache.key_expert(key)] == g.cache.seen_gen) {
                            return true;
                        }
                        if (key >= 0 && ng_mut.ram_cache.key_layer(key) == nl.owner) {
                            const int32_t ke = ng_mut.ram_cache.key_expert(key);
                            for (int32_t pe : la_cand) if (pe == ke) return true;
                        }
                        return false;
                    };
                    int32_t launched_nvme = 0;
                    for (size_t ci = 0; ci < la_cand_ssd.size() && launched_nvme < p_nvme; ++ci) {
                        const int32_t ce = la_cand_ssd[ci];
                        if (ng_mut.ram_cache.slot_map[(size_t) nl.owner][ce] >= 0) continue; // dedup
                        bool was_hit = false;
                        size_t ev = 0;
                        const int32_t rs = ng_mut.ram_cache.admit_slot_protected(nl.owner, ce, T, false, true,
                                is_ram_pf_protected, was_hit, ev);
                        if (rs < 0 || was_hit) continue;
                        if (ev > 0 && ng_mut.ram_slot_is_pf[(size_t) rs]) {
                            ++nvme_pf_wasted;
                            ng_mut.ram_slot_is_pf[(size_t) rs] = 0;
                        }
                        nvme_enqueue_expert(nl.group, ng_mut, nl, ce, rs, true);
                        ++launched_nvme;
                        ++nvme_pf_launched;
                    }
                    if (launched_nvme > 0) {
                        nvme_decode_submit();
                    }
                }
            } else {
                g.cache.plan_prefetch(nl.owner, l.owner, la_cand.data(), la_cand.size(),
                        p_budget, la_fills, pf_evictions);
                if (!la_fills.empty()) {
                    size_t pf_bytes = 0;
                    for (size_t ip = 0; ip < nl.experts.size(); ++ip) {
                        const ggml_tensor * w = nl.experts[ip];
                        ggml_tensor * bank = g.banks[ip];
                        const size_t expert_size = w->nb[2];
                        const size_t vram_stride = g.bank_part_stride[ip];
                        for (size_t i = 0; i < la_fills.size(); ++i) {
                            ggml_backend_cuda_set_tensor_async_copy(backend, bank,
                                    (const uint8_t *) w->data + (size_t) la_fills[i].expert * expert_size,
                                    (size_t) la_fills[i].slot * vram_stride, expert_size);
                            pf_bytes += expert_size;
                        }
                    }
                    d.copy_stream_pending = true;
                    la_pending_layer = next_il;
                    la_pending_experts.clear();
                    la_pending_experts.reserve(la_fills.size());
                    for (const auto & f : la_fills) la_pending_experts.push_back(f.expert);
                    launched_pf_count = la_fills.size();
                    la_prefetched += la_fills.size();
                    la_prefetch_bytes += pf_bytes;
                    st.gpu_fills += la_fills.size();
                    st.evictions += pf_evictions;
                    st.logical_uploaded_bytes += pf_bytes;
                }
            }
        }
#endif
        if (T >= 1 && (T <= 8 || (spec_verify_active && T <= 16))) {
            ++auto_decode_layers;
            if (la_graph_active) ++auto_la_active_layers;
            else ++auto_la_skipped_layers;
            // adaptive lookahead toggle with hysteresis
            if (jt_auto && !la_manual_prefetch && total_cached_layers > 0) {
                const size_t warmup_layers = std::max<size_t>(48, (size_t) (3 * total_cached_layers));
                const size_t eval_stride   = std::max<size_t>(128, (size_t) (12 * total_cached_layers));
                const size_t cooldown_layers = std::max<size_t>(256, (size_t) (24 * total_cached_layers));
                const bool at_boundary = (il == last_cached_layer) || (auto_decode_layers == warmup_layers);
                if (at_boundary && auto_decode_layers >= warmup_layers &&
                        (auto_last_toggle_layer == 0 || auto_decode_layers - auto_last_toggle_layer >= cooldown_layers)) {
                    const int32_t p_est = compute_dynamic_p_budget(g, T);
                    const double t_exp_pcie = primary_expert_dma_us > 1.0 ? primary_expert_dma_us : g.expert_dma_us;
                    const double t_exp = g.nvme_backed ? std::max(t_exp_pcie, nvme_expert_read_us) : t_exp_pcie;
                    const double ovh_us = router_overhead_us(T);
                    const double useful_pf = std::min<double>(ewma_m_gate, (double) p_est) * ewma_la_prec;
                    const double gain_us = useful_pf * t_exp * 0.80;
                    bool want_on = la_graph_active;
                    if (la_graph_active) {
                        if (gain_us < 0.90 * ovh_us || (la_prefetched >= 64 && ewma_la_prec < 0.45)) {
                            want_on = false;
                            auto_on_streak = 0;
                        }
                    } else {
                        // turn on quickly for heavy experts (>=2 MiB); wait for 2 consecutive checks on tiny experts
                        if (gain_us > 3.50 * ovh_us) {
                            want_on = true;
                            auto_on_streak = 0;
                        } else if (auto_decode_layers >= eval_stride &&
                                   (auto_decode_layers % eval_stride) < (size_t) total_cached_layers) {
                            if (gain_us > 1.75 * ovh_us && ewma_hr < 0.88) {
                                if (++auto_on_streak >= 2) {
                                    want_on = true;
                                    auto_on_streak = 0;
                                }
                            } else {
                                auto_on_streak = 0;
                            }
                        }
                    }
                    if (want_on != la_graph_active) {
                        la_graph_active = want_on;
                        auto_last_toggle_layer = auto_decode_layers;
                        ++auto_la_toggles;
                        if (auto_debug || la_debug) {
                            LLAMA_LOG_INFO("llama_moe_cache: jt_auto lookahead -> %s (layer=%zu T=%lld hr=%.1f%% m_gate=%.2f p=%d t_comp=%.0fus t_exp=%.0fus gain=%.1fus ovh=%.1fus prec=%.1f%%)\n",
                                    la_graph_active ? "ON" : "OFF", auto_decode_layers, (long long) T,
                                    100.0 * ewma_hr, ewma_m_gate, p_est, ewma_t_compute_us[T], t_exp,
                                    gain_us, ovh_us, 100.0 * ewma_la_prec);
                        }
                    }
                }
            }
            prev_prev_prefetched    = prev_copy_prefetched;
            prev_prev_expert_dma_us = prev_copy_expert_dma_us;
            prev_copy_il            = il;
            prev_copy_T             = T;
            prev_copy_ondemand      = fills.size();
            prev_copy_prefetched    = launched_pf_count;
            prev_copy_expert_dma_us = g.expert_dma_us;
            prev_copy_exit_us       = ggml_time_us();
        }
        if (cache_router_bias_enabled) {
            update_router_bias(backend, il);
            if (launched_pf_count > 0 && il + 1 < (int32_t) layers.size()) {
                update_router_bias(backend, il + 1);
            }
        }
        if (prof_is_dec) {
            const int64_t t_cb_exit = ggml_time_us();
            prof_dec_cb_body_us += (uint64_t) std::max<int64_t>(0, t_cb_exit - t_after_sync);
            prof_prev_exit_us = t_cb_exit;
            prof_prev_il = il;
        }
        return true;
    }

    // Sequential layer-streaming batched prefill (lossless).
    // Reuses g.banks as alternating double-buffered VRAM banks (no extra weight VRAM), backed by
    // a 64-slot pinned bounce ring (with optional READ_FIXED + contiguous GGUF slab reads) and
    // direct copy-stream H2D for pinned/host-RAM layers.
    void ensure_bounce_ring(group & g) {
        if (!g.nvme_backed || g.bounce_buffer) return;
        const size_t n_parts = g.banks.size();
        g.bounce_part_offs.resize(n_parts);
        if (g.epack_enabled) {
            g.bounce_slot_stride = g.epack_slot_stride;
            for (size_t ip = 0; ip < n_parts; ++ip) {
                g.bounce_part_offs[ip] = g.epack_part_offs[ip];
            }
        } else {
            size_t off = 0;
            for (size_t ip = 0; ip < n_parts; ++ip) {
                g.bounce_part_offs[ip] = off;
                off += g.ram_part_stride[ip];
            }
            g.bounce_slot_stride = off;
        }
        if (prefill_gguf_slab_enabled) {
            const size_t min_slab_stride = (size_t) prefill_slab_mib * 1048576ULL;
            if (g.bounce_slot_stride < min_slab_stride) {
                g.bounce_slot_stride = min_slab_stride;
            }
        }
        g.bounce_n_slots = (g.bounce_slot_stride > 8u * 1048576u) ? 48 : STREAM_BOUNCE_SLOTS;
        active_bounce_slots = g.bounce_n_slots;
        const size_t alloc_bytes = (size_t) g.bounce_n_slots * g.bounce_slot_stride + 4096u;
#ifdef GGML_USE_CUDA
        ggml_backend_buffer_type_t b_buft = ggml_backend_cuda_host_buffer_type();
#else
        ggml_backend_buffer_type_t b_buft = ggml_backend_cpu_buffer_type();
#endif
        g.bounce_buffer.reset(ggml_backend_buft_alloc_buffer(b_buft, alloc_bytes));
        if (!g.bounce_buffer) {
            throw std::runtime_error("jt_prefill_stream: failed to allocate pinned-RAM bounce ring");
        }
        uintptr_t raw = (uintptr_t) ggml_backend_buffer_get_base(g.bounce_buffer.get());
        g.bounce_base_aligned = (uint8_t *) ((raw + 4095u) & ~uintptr_t(4095));
        g.bounce_head_pad.assign((size_t) g.bounce_n_slots * n_parts, 0);
        LLAMA_LOG_INFO("jt_prefill_stream: allocated %d-slot pinned-RAM bounce ring (%.2f MiB, stride=%.2f MiB)\n",
                g.bounce_n_slots, alloc_bytes / 1048576.0, g.bounce_slot_stride / 1048576.0);
        if (nvme_uring_fixed && !nvme_ring.has_registered_buffers()) {
            std::vector<std::pair<void *, size_t>> bufs((size_t) g.bounce_n_slots);
            for (int32_t b = 0; b < g.bounce_n_slots; ++b) {
                bufs[(size_t) b] = { g.bounce_base_aligned + (size_t) b * g.bounce_slot_stride, g.bounce_slot_stride };
            }
            nvme_was_fixed_buf = nvme_ring.register_buffers(bufs);
            if (stripe_enabled && !stripe_ring.has_registered_buffers()) {
                stripe_was_fixed_buf = stripe_ring.register_buffers(bufs);
            }
        }
    }

    bool can_use_gguf_slab(const group & g, int32_t il) const {
        if (!prefill_gguf_slab_enabled || !g.nvme_backed || il < 0 || (size_t) il >= layers.size()) return false;
        const layer & pl = layers[(size_t) il];
        if (pl.nvme_locs.empty() || pl.nvme_locs.size() != pl.experts.size()) return false;
        for (size_t ip = 0; ip < pl.nvme_locs.size(); ++ip) {
            if (pl.nvme_locs[ip].stride != pl.experts[ip]->nb[2]) return false;
        }
        return true;
    }

    void build_prefill_slabs(const group & g, int32_t il, int32_t e_lo, int32_t e_hi) {
        pref_slabs.clear();
        pref_slabs_d0.clear();
        pref_slabs_d1.clear();
        pref_next_slab = 0;
        pref_next_d0 = 0;
        pref_next_d1 = 0;
        pref_slabs_done = 0;
        const layer & pl = layers[(size_t) il];
        const int32_t ne = g.cache.n_expert;
        e_lo = std::clamp<int32_t>(e_lo, 0, ne);
        e_hi = std::clamp<int32_t>(e_hi, e_lo, ne);
        const uint64_t zfs_rec = 1048576ULL;
        const uint64_t slab_bytes = (uint64_t) prefill_slab_mib * zfs_rec;
        for (size_t ip = 0; ip < pl.nvme_locs.size(); ++ip) {
            const auto & loc = pl.nvme_locs[ip];
            const uint64_t part_start = (uint64_t) loc.file_offs;
            const uint64_t expert_size = (uint64_t) loc.stride;
            const uint64_t part_end = part_start + (uint64_t) ne * expert_size;
            const uint64_t aligned_part_end = (part_end + 4095ULL) & ~4095ULL;
            const uint64_t tile_start = part_start + (uint64_t) e_lo * expert_size;
            const uint64_t tile_end   = part_start + (uint64_t) e_hi * expert_size;
            uint64_t off = tile_start & ~(zfs_rec - 1ULL);
            while (off < tile_end) {
                const uint64_t next_off = off + slab_bytes;
                const uint64_t r_end = std::min(next_off, aligned_part_end);
                const uint32_t r_len = (uint32_t) (r_end - off);
                const uint64_t u_beg = std::max(off, tile_start);
                const uint64_t u_end = std::min(r_end, tile_end);
                GGML_ASSERT(u_end > u_beg && r_len <= g.bounce_slot_stride);
                stream_slab_job j;
                j.file_idx   = loc.file_idx;
                j.part_idx   = (uint16_t) ip;
                j.drive      = 0;
                j.align_offs = off;
                j.stripe_offs= 0;
                j.read_len   = r_len;
                j.min_valid  = (uint32_t) (u_end - off);
                j.buf_off    = (uint32_t) (u_beg - off);
                j.dst_off    = (size_t) (u_beg - tile_start);
                j.copy_len   = (uint32_t) (u_end - u_beg);
                j.e_first    = (int32_t) ((u_beg - part_start) / expert_size);
                j.e_last     = (int32_t) ((u_end - 1ULL - part_start) / expert_size);
                pref_slabs.push_back(j);
                off = next_off;
            }
        }
        // split disjoint slabs onto the secondary drive if striping is enabled
        if (stripe_enabled && stripe_ratio > 0.0f &&
                (size_t) il < stripe_layer_entries.size() && !stripe_layer_entries[(size_t) il].empty()) {
            const auto & entries = stripe_layer_entries[(size_t) il];
            const size_t total_n = pref_slabs.size();
            const size_t target_d1 = std::min<size_t>(total_n,
                    std::max<size_t>(1, (size_t) std::llround((double) total_n * (double) stripe_ratio)));
            size_t assigned_d1 = 0;
            for (size_t idx = total_n; idx-- > 0 && assigned_d1 < target_d1; ) {
                stream_slab_job & j = pref_slabs[idx];
                stripe_entry key = {};
                key.part_idx = j.part_idx;
                key.src_align_offs = j.align_offs;
                auto it = std::lower_bound(entries.begin(), entries.end(), key,
                        [](const stripe_entry & a, const stripe_entry & b) {
                            if (a.part_idx != b.part_idx) return a.part_idx < b.part_idx;
                            return a.src_align_offs < b.src_align_offs;
                        });
                if (it != entries.end() &&
                        it->part_idx == j.part_idx &&
                        it->src_align_offs == j.align_offs &&
                        it->src_file_idx == j.file_idx &&
                        it->read_len == j.read_len) {
                    j.drive = 1;
                    j.stripe_offs = it->dst_offs;
                    ++assigned_d1;
                }
            }
        }
        pref_slabs_d0.reserve(pref_slabs.size());
        for (size_t i = 0; i < pref_slabs.size(); ++i) {
            if (pref_slabs[i].drive == 1) {
                pref_slabs_d1.push_back(i);
            } else {
                pref_slabs_d0.push_back(i);
            }
        }
    }

    bool slab_has_active(const stream_slab_job & j) const {
        if (!pref_active_known) return true;
        for (int32_t e = j.e_first; e <= j.e_last; ++e) {
            if (e >= 0 && (size_t) e < pref_active_mask.size() && pref_active_mask[(size_t) e]) {
                return true;
            }
        }
        return false;
    }

    void submit_bounce_slab_h2d(ggml_backend * backend, group & g, int32_t b, int32_t bank_idx) {
#ifdef GGML_USE_CUDA
        const int32_t si = bounce_slab_idx[b];
        GGML_ASSERT(si >= 0 && (size_t) si < pref_slabs.size());
        const stream_slab_job & j = pref_slabs[(size_t) si];
        ggml_tensor * bank = g.banks[j.part_idx];
        const size_t bank_byte_base = (size_t) ((bank_idx == 1 && g.stream_double_buf) ? g.stream_tile_experts : 0) *
                g.bank_part_stride[j.part_idx];
        const uint8_t * src_ptr = g.bounce_base_aligned + (size_t) b * g.bounce_slot_stride + j.buf_off;
        ggml_backend_cuda_set_tensor_async_copy(backend, bank, src_ptr,
                bank_byte_base + j.dst_off, j.copy_len);
        pp_h2d_bytes += j.copy_len;
        devices[(size_t) g.device].copy_stream_pending = true;
        bounce_state[b] = 3;
        ++unrecorded_h2d_count;
        if (unrecorded_h2d_count >= 8) {
            flush_bounce_h2d_event(backend);
        }
#else
        GGML_UNUSED(backend); GGML_UNUSED(g); GGML_UNUSED(b); GGML_UNUSED(bank_idx);
#endif
    }

    void enqueue_bounce_slab(group & g, int32_t il, int32_t tile_idx, size_t si, int32_t b) {
        const stream_slab_job & j = pref_slabs[si];
        bounce_state[b] = 1;
        bounce_layer[b] = il;
        bounce_tile_idx[b] = tile_idx;
        bounce_expert[b] = -1;
        bounce_slab_idx[b] = (int32_t) si;
        bounce_io_rem[b] = 1;
        uint8_t * dst = g.bounce_base_aligned + (size_t) b * g.bounce_slot_stride;
        if (j.drive == 1) {
            const uint64_t ud = STREAM_UD_TAG | STREAM_SLAB_TAG | STREAM_DRIVE1_TAG | ((uint64_t) b << 16);
            if (!stripe_ring.enqueue_read_fixed(0, j.stripe_offs, dst, j.read_len, (uint16_t) b, ud)) {
                GGML_ABORT("jt_prefill_stream: stripe slab enqueue_read_fixed failed L%d slab=%zu", il, si);
            }
            pp_ssd_bytes_d1 += j.read_len;
            ++pp_d1_slabs;
        } else {
            const uint64_t ud = STREAM_UD_TAG | STREAM_SLAB_TAG | ((uint64_t) b << 16);
            if (!nvme_ring.enqueue_read_fixed(j.file_idx, j.align_offs, dst, j.read_len, (uint16_t) b, ud)) {
                GGML_ABORT("jt_prefill_stream: slab enqueue_read_fixed failed L%d slab=%zu", il, si);
            }
            pp_ssd_bytes_d0 += j.read_len;
            ++pp_d0_slabs;
        }
        ++bounce_io_inflight_total;
        pp_ssd_bytes += j.read_len;
        nvme_t3_ssd_bytes += j.read_len;
    }

    uint8_t * bounce_slot_part_ptr(const group & g, const layer & l, int32_t b, size_t ip) const {
        if (g.epack_enabled) {
            return g.bounce_base_aligned + (size_t) b * g.bounce_slot_stride + l.epack_part_offs[ip];
        }
        return g.bounce_base_aligned + (size_t) b * g.bounce_slot_stride + g.bounce_part_offs[ip];
    }

    const uint8_t * bounce_slot_expert_ptr(const group & g, const layer & l, int32_t b, size_t ip) const {
        if (g.epack_enabled) return bounce_slot_part_ptr(g, l, b, ip);
        return bounce_slot_part_ptr(g, l, b, ip) + g.bounce_head_pad[(size_t) b * g.banks.size() + ip];
    }

    void poll_bounce_events(ggml_backend * backend) {
#ifdef GGML_USE_CUDA
        if (!backend || !ggml_backend_is_cuda(backend)) return;
        for (int k = 0; k < GGML_CUDA_COPY_RING_EVENTS; ++k) {
            if (!ring_ev_pending[k]) continue;
            if (ggml_backend_cuda_copy_stream_ring_event_ready(backend, k)) {
                ring_ev_pending[k] = false;
                const uint64_t g_done = ring_ev_gen[k];
                for (int32_t b = 0; b < active_bounce_slots; ++b) {
                    if (bounce_state[b] == 4 && bounce_ev_slot[b] == k && bounce_ev_gen[b] == g_done) {
                        bounce_state[b] = 0;
                    }
                }
            }
        }
#else
        GGML_UNUSED(backend);
#endif
    }

    void flush_bounce_h2d_event(ggml_backend * backend) {
#ifdef GGML_USE_CUDA
        if (unrecorded_h2d_count <= 0 || !backend || !ggml_backend_is_cuda(backend)) return;
        poll_bounce_events(backend);
        int k = -1;
        for (int tries = 0; tries < GGML_CUDA_COPY_RING_EVENTS; ++tries) {
            const int cand = (next_ring_ev + tries) % GGML_CUDA_COPY_RING_EVENTS;
            if (!ring_ev_pending[cand]) { k = cand; break; }
        }
        if (k < 0) {
            k = next_ring_ev;
            ggml_backend_cuda_copy_stream_ring_event_sync(backend, k);
            ring_ev_pending[k] = false;
            const uint64_t g_done = ring_ev_gen[k];
            for (int32_t b = 0; b < active_bounce_slots; ++b) {
                if (bounce_state[b] == 4 && bounce_ev_slot[b] == k && bounce_ev_gen[b] == g_done) {
                    bounce_state[b] = 0;
                }
            }
        }
        const uint64_t gen = ring_gen_counter++;
        ggml_backend_cuda_copy_stream_record_ring_event(backend, k);
        ring_ev_pending[k] = true;
        ring_ev_gen[k] = gen;
        next_ring_ev = (k + 1) % GGML_CUDA_COPY_RING_EVENTS;
        for (int32_t b = 0; b < active_bounce_slots; ++b) {
            if (bounce_state[b] == 3) {
                bounce_state[b] = 4;
                bounce_ev_slot[b] = k;
                bounce_ev_gen[b] = gen;
            }
        }
        unrecorded_h2d_count = 0;
#else
        GGML_UNUSED(backend);
#endif
    }

    int32_t alloc_free_bounce_slot(ggml_backend * backend) {
        for (int32_t b = 0; b < active_bounce_slots; ++b) {
            if (bounce_state[b] == 0) return b;
        }
        poll_bounce_events(backend);
        for (int32_t b = 0; b < active_bounce_slots; ++b) {
            if (bounce_state[b] == 0) return b;
        }
        if (unrecorded_h2d_count > 0) {
            flush_bounce_h2d_event(backend);
            poll_bounce_events(backend);
            for (int32_t b = 0; b < active_bounce_slots; ++b) {
                if (bounce_state[b] == 0) return b;
            }
        }
        return -1;
    }

    void submit_bounce_h2d(ggml_backend * backend, group & g, int32_t b, int32_t bank_idx) {
#ifdef GGML_USE_CUDA
        const layer & bl = layers[(size_t) bounce_layer[b]];
        const int32_t local_e = bounce_expert[b] - pref_e_lo;
        GGML_ASSERT(local_e >= 0 && local_e < g.stream_tile_experts);
        for (size_t ip = 0; ip < bl.experts.size(); ++ip) {
            ggml_tensor * bank = g.banks[ip];
            const size_t expert_size = bl.experts[ip]->nb[2];
            const size_t bank_byte_base = (size_t) ((bank_idx == 1 && g.stream_double_buf) ? g.stream_tile_experts : 0) *
                    g.bank_part_stride[ip];
            ggml_backend_cuda_set_tensor_async_copy(backend, bank,
                    bounce_slot_expert_ptr(g, bl, b, ip),
                    bank_byte_base + (size_t) local_e * expert_size, expert_size);
            pp_h2d_bytes += expert_size;
        }
        devices[(size_t) g.device].copy_stream_pending = true;
        bounce_state[b] = 3;
        ++unrecorded_h2d_count;
        if (unrecorded_h2d_count >= 8) {
            flush_bounce_h2d_event(backend);
        }
#else
        GGML_UNUSED(backend); GGML_UNUSED(g); GGML_UNUSED(b); GGML_UNUSED(bank_idx);
#endif
    }

    void enqueue_bounce_expert(group & g, int32_t il, int32_t tile_idx, int32_t e, int32_t b) {
        const layer & l = layers[(size_t) il];
        bounce_state[b] = 1;
        bounce_layer[b] = il;
        bounce_tile_idx[b] = tile_idx;
        bounce_expert[b] = e;
        bounce_slab_idx[b] = -1;
        if (g.epack_enabled && l.epack_enabled) {
            bounce_io_rem[b] = 1;
            const uint64_t align_offs = l.epack_layer_offset + (uint64_t) e * l.epack_record_stride;
            uint8_t * dst = g.bounce_base_aligned + (size_t) b * g.bounce_slot_stride;
            bounce_file_idx[b][0] = g.epack_file_idx;
            bounce_align_offs[b][0] = align_offs;
            bounce_align_len[b][0] = l.epack_read_len;
            bounce_min_valid[b][0] = l.epack_read_len;
            const uint64_t ud = STREAM_UD_TAG | ((uint64_t) b << 16);
            if (!nvme_ring.enqueue_read_fixed(g.epack_file_idx, align_offs, dst, l.epack_read_len, (uint16_t) b, ud)) {
                GGML_ABORT("jt_prefill_stream: epack enqueue_read_fixed failed L%d E%d", il, e);
            }
            ++bounce_io_inflight_total;
            pp_ssd_bytes += l.epack_read_len;
            nvme_t3_ssd_bytes += l.epack_read_len;
            return;
        }
        const size_t n_parts = l.nvme_locs.size();
        GGML_ASSERT(n_parts > 0 && n_parts <= 4);
        bounce_io_rem[b] = (uint8_t) n_parts;
        for (size_t ip = 0; ip < n_parts; ++ip) {
            const auto & loc = l.nvme_locs[ip];
            const uint64_t raw_offs = (uint64_t) loc.file_offs + (uint64_t) e * (uint64_t) loc.stride;
            const uint64_t align_offs = raw_offs & ~uint64_t(4095);
            const uint16_t head_pad = (uint16_t) (raw_offs - align_offs);
            const uint32_t valid_len = (uint32_t) loc.stride;
            const uint32_t align_len = (uint32_t) (((size_t) head_pad + (size_t) valid_len + 4095u) & ~size_t(4095));
            g.bounce_head_pad[(size_t) b * n_parts + ip] = head_pad;
            uint8_t * dst = bounce_slot_part_ptr(g, l, b, ip);
            bounce_file_idx[b][ip] = loc.file_idx;
            bounce_align_offs[b][ip] = align_offs;
            bounce_align_len[b][ip] = align_len;
            bounce_min_valid[b][ip] = (uint32_t) ((size_t) head_pad + (size_t) valid_len);
            const uint64_t ud = STREAM_UD_TAG | ((uint64_t) b << 16) | (uint64_t) ip;
            if (!nvme_ring.enqueue_read_fixed(loc.file_idx, align_offs, dst, align_len, (uint16_t) b, ud)) {
                GGML_ABORT("jt_prefill_stream: gguf enqueue_read_fixed failed L%d E%d P%zu", il, e, ip);
            }
            ++bounce_io_inflight_total;
            pp_ssd_bytes += align_len;
            nvme_t3_ssd_bytes += align_len;
        }
    }

    bool any_stream_ring_inflight() const {
        return nvme_ring.inflight() > 0 || (stripe_enabled && stripe_ring.inflight() > 0);
    }

    void handle_stream_cqe(ggml_backend * backend, group & g, const llama_nvme_uring::completion & cqe, llama_nvme_uring & src_ring) {
        if ((cqe.user_data & STREAM_UD_TAG) == 0) {
            // reap any stray decode CQE safely
            const uint16_t mid = (uint16_t) cqe.user_data;
            if (mid < nvme_meta_pool.size() && nvme_meta_pool[mid].active) {
                nvme_req_meta m = nvme_meta_pool[mid];
                nvme_meta_pool[mid].active = false;
                nvme_meta_free.push_back(mid);
                group & mg = groups[(size_t) m.group_idx];
                if (mg.ram_slot_inflight[(size_t) m.ram_slot] > 0) --mg.ram_slot_inflight[(size_t) m.ram_slot];
            }
            return;
        }
        const int32_t b = (int32_t) ((cqe.user_data >> 16) & 0xFFFFu);
        GGML_ASSERT(b >= 0 && b < active_bounce_slots);
        if (bounce_io_inflight_total > 0) --bounce_io_inflight_total;
        if ((cqe.user_data & STREAM_SLAB_TAG) != 0) {
            GGML_ASSERT(bounce_io_rem[b] > 0);
            --bounce_io_rem[b];
            const int32_t si = bounce_slab_idx[b];
            if (bounce_layer[b] != pref_il || bounce_tile_idx[b] != pref_tile_idx ||
                    !pref_use_slab || si < 0 || (size_t) si >= pref_slabs.size()) {
                bounce_state[b] = 0;
                return;
            }
            const stream_slab_job & j = pref_slabs[(size_t) si];
            if (cqe.res < (int32_t) j.min_valid) {
                uint8_t * dst = g.bounce_base_aligned + (size_t) b * g.bounce_slot_stride;
                const bool is_d1 = (cqe.user_data & STREAM_DRIVE1_TAG) != 0;
                const uint16_t fidx = is_d1 ? 0 : j.file_idx;
                const uint64_t foff = is_d1 ? j.stripe_offs : j.align_offs;
                if (!src_ring.pread_exact(fidx, foff, dst, j.read_len, j.min_valid)) {
                    GGML_ABORT("jt_prefill_stream: slab pread_exact failed (cqe=%d drive=%d) L%d slab=%d",
                            cqe.res, (int) is_d1, bounce_layer[b], si);
                }
            }
            if (backend == nullptr) {
                bounce_state[b] = 0;
            } else if (!slab_has_active(j)) {
                bounce_state[b] = 0;
                ++pref_slabs_done;
            } else if (pref_bank_writable) {
                submit_bounce_slab_h2d(backend, g, b, pref_bank);
                ++pref_slabs_done;
            } else {
                bounce_state[b] = 2; // STAGED_WAIT_BANK
            }
            return;
        }
        const size_t ip = (size_t) (cqe.user_data & 0xFFFFu);
        GGML_ASSERT(ip < 4);
        if (cqe.res < (int32_t) bounce_min_valid[b][ip]) {
            const layer & bl = layers[(size_t) bounce_layer[b]];
            uint8_t * dst = g.epack_enabled
                    ? (g.bounce_base_aligned + (size_t) b * g.bounce_slot_stride)
                    : bounce_slot_part_ptr(g, bl, b, ip);
            if (!src_ring.pread_exact(bounce_file_idx[b][ip], bounce_align_offs[b][ip],
                    dst, bounce_align_len[b][ip], bounce_min_valid[b][ip])) {
                GGML_ABORT("jt_prefill_stream: pread_exact failed (cqe=%d) L%d E%d",
                        cqe.res, bounce_layer[b], bounce_expert[b]);
            }
        }
        GGML_ASSERT(bounce_io_rem[b] > 0);
        --bounce_io_rem[b];
        if (bounce_io_rem[b] == 0) {
            const int32_t bl = bounce_layer[b];
            const int32_t be = bounce_expert[b];
            if (bl != pref_il || bounce_tile_idx[b] != pref_tile_idx ||
                    be < pref_e_lo || be >= pref_e_hi ||
                    (pref_active_known && !pref_active_mask[(size_t) be])) {
                // speculative read wasn't needed or tile already moved on; recycle slot
                bounce_state[b] = 0;
            } else if (pref_bank_writable && backend != nullptr) {
                submit_bounce_h2d(backend, g, b, pref_bank);
                pref_loaded[(size_t) be] = 2;
            } else {
                bounce_state[b] = 2; // STAGED_WAIT_BANK
            }
        }
    }

    size_t reap_stream_cqes(ggml_backend * backend, group & g, bool wait_one) {
        size_t total_n = 0;
        if (nvme_ring.inflight() > 0) {
            nvme_cqe_buf.clear();
            const size_t n0 = nvme_ring.reap(nvme_cqe_buf, false);
            for (size_t i = 0; i < n0; ++i) handle_stream_cqe(backend, g, nvme_cqe_buf[i], nvme_ring);
            total_n += n0;
        }
        if (stripe_enabled && stripe_ring.inflight() > 0) {
            stripe_cqe_buf.clear();
            const size_t n1 = stripe_ring.reap(stripe_cqe_buf, false);
            for (size_t i = 0; i < n1; ++i) handle_stream_cqe(backend, g, stripe_cqe_buf[i], stripe_ring);
            total_n += n1;
        }
        if (total_n > 0 || !wait_one) {
            return total_n;
        }
        const bool d0_inf = nvme_ring.inflight() > 0;
        const bool d1_inf = stripe_enabled && stripe_ring.inflight() > 0;
        if (d0_inf && d1_inf) {
            nvme_ring.submit(0);
            stripe_ring.submit(0);
            llama_nvme_uring::wait_any_ready(nvme_ring, stripe_ring, 2);
            nvme_cqe_buf.clear();
            const size_t n0 = nvme_ring.reap(nvme_cqe_buf, false);
            for (size_t i = 0; i < n0; ++i) handle_stream_cqe(backend, g, nvme_cqe_buf[i], nvme_ring);
            stripe_cqe_buf.clear();
            const size_t n1 = stripe_ring.reap(stripe_cqe_buf, false);
            for (size_t i = 0; i < n1; ++i) handle_stream_cqe(backend, g, stripe_cqe_buf[i], stripe_ring);
            total_n += n0 + n1;
        } else if (d0_inf) {
            nvme_cqe_buf.clear();
            const size_t n0 = nvme_ring.reap(nvme_cqe_buf, true);
            for (size_t i = 0; i < n0; ++i) handle_stream_cqe(backend, g, nvme_cqe_buf[i], nvme_ring);
            total_n += n0;
        } else if (d1_inf) {
            stripe_cqe_buf.clear();
            const size_t n1 = stripe_ring.reap(stripe_cqe_buf, true);
            for (size_t i = 0; i < n1; ++i) handle_stream_cqe(backend, g, stripe_cqe_buf[i], stripe_ring);
            total_n += n1;
        }
        return total_n;
    }

    void flush_staged_bounce_to_h2d(ggml_backend * backend, group & g) {
        if (!pref_bank_writable || !backend) return;
        for (int32_t b = 0; b < active_bounce_slots; ++b) {
            if (bounce_state[b] != 2) continue;
            const int32_t bl = bounce_layer[b];
            if (bounce_slab_idx[b] >= 0) {
                const int32_t si = bounce_slab_idx[b];
                if (bl != pref_il || bounce_tile_idx[b] != pref_tile_idx ||
                        !pref_use_slab || (size_t) si >= pref_slabs.size()) {
                    bounce_state[b] = 0;
                } else if (!slab_has_active(pref_slabs[(size_t) si])) {
                    bounce_state[b] = 0;
                    ++pref_slabs_done;
                } else {
                    submit_bounce_slab_h2d(backend, g, b, pref_bank);
                    ++pref_slabs_done;
                }
                continue;
            }
            const int32_t be = bounce_expert[b];
            if (bl != pref_il || bounce_tile_idx[b] != pref_tile_idx ||
                    be < pref_e_lo || be >= pref_e_hi ||
                    (pref_active_known && !pref_active_mask[(size_t) be])) {
                bounce_state[b] = 0;
            } else {
                submit_bounce_h2d(backend, g, b, pref_bank);
                pref_loaded[(size_t) be] = 2;
            }
        }
    }

    // pump one non-blocking step of prefill streaming (io_uring + copy-stream H2D)
    bool pump_prefill_layer(ggml_backend * backend, group & g, int32_t max_ram_chunk) {
        if (pref_il < 0 || !backend) return false;
        const layer & pl = layers[(size_t) pref_il];
        const int32_t e_lo = pref_e_lo;
        const int32_t e_hi = pref_e_hi;
        const size_t bank_slot_off = (size_t) ((pref_bank == 1 && g.stream_double_buf) ? g.stream_tile_experts : 0);
        const int32_t pin_base = g.nvme_backed ? g.ram_pin_base[(size_t) pl.owner] : -1;
        bool did_work = false;

        if (g.nvme_backed && pin_base < 0) {
            poll_bounce_events(backend);
            if (pref_bank_writable) {
                flush_staged_bounce_to_h2d(backend, g);
            }
            if (any_stream_ring_inflight()) {
                if (reap_stream_cqes(backend, g, false) > 0) did_work = true;
            }
            const size_t max_qd = (size_t) std::min<int32_t>(prefill_qd, active_bounce_slots);
            if (pref_use_slab) {
                bool queued_d0 = false;
                bool queued_d1 = false;
                // pump drive 1 first so drive 0 doesn't hog all the bounce slots
                if (stripe_enabled && !pref_slabs_d1.empty()) {
                    const size_t d1_qd = (size_t) std::min<int32_t>(stripe_qd, std::max<int32_t>(2, active_bounce_slots / 2));
                    while (pref_next_d1 < pref_slabs_d1.size()) {
                        const size_t si = pref_slabs_d1[pref_next_d1];
                        if (!slab_has_active(pref_slabs[si])) {
                            ++pref_next_d1;
                            ++pref_slabs_done;
                            continue;
                        }
                        if (stripe_ring.inflight() >= d1_qd) break;
                        const int32_t b = alloc_free_bounce_slot(backend);
                        if (b < 0) break;
                        enqueue_bounce_slab(g, pref_il, pref_tile_idx, si, b);
                        ++pref_next_d1;
                        queued_d1 = true;
                        did_work = true;
                    }
                }
                const size_t d0_qd = (stripe_enabled && pref_next_d1 < pref_slabs_d1.size())
                        ? std::min<size_t>(max_qd, (size_t) std::max<int32_t>(4, active_bounce_slots - stripe_qd - 8))
                        : max_qd;
                while (pref_next_d0 < pref_slabs_d0.size()) {
                    const size_t si = pref_slabs_d0[pref_next_d0];
                    if (!slab_has_active(pref_slabs[si])) {
                        ++pref_next_d0;
                        ++pref_slabs_done;
                        continue;
                    }
                    if (nvme_ring.inflight() >= d0_qd) break;
                    const int32_t b = alloc_free_bounce_slot(backend);
                    if (b < 0) break;
                    enqueue_bounce_slab(g, pref_il, pref_tile_idx, si, b);
                    ++pref_next_d0;
                    queued_d0 = true;
                    did_work = true;
                }
                pref_next_slab = pref_next_d0 + pref_next_d1;
                if (queued_d1) stripe_ring.submit(0);
                if (queued_d0) nvme_ring.submit(0);
                return did_work;
            }
            const int32_t * ram_slots = g.ram_cache.slot_map[(size_t) pl.owner];
            bool queued_sqe = false;
            while (pref_next_e < e_hi) {
                const int32_t e = pref_next_e;
                if (pref_active_known && !pref_active_mask[(size_t) e]) {
                    ++pref_next_e;
                    continue;
                }
                if (pref_loaded[(size_t) e] != 0) {
                    ++pref_next_e;
                    continue;
                }
                if (pref_bank_writable && ram_slots && ram_slots[e] >= 0 &&
                        g.ram_slot_inflight[(size_t) ram_slots[e]] == 0) {
                    const int32_t rs = ram_slots[e];
                    const size_t local_e = (size_t) (e - e_lo);
                    for (size_t ip = 0; ip < pl.experts.size(); ++ip) {
                        ggml_tensor * bank = g.banks[ip];
                        const size_t expert_size = pl.experts[ip]->nb[2];
                        const size_t bank_byte_base = bank_slot_off * g.bank_part_stride[ip];
#ifdef GGML_USE_CUDA
                        ggml_backend_cuda_set_tensor_async_copy(backend, bank,
                                nvme_ram_expert_ptr(g, pl, rs, ip),
                                bank_byte_base + local_e * expert_size, expert_size);
#endif
                        pp_h2d_bytes += expert_size;
                    }
                    devices[(size_t) g.device].copy_stream_pending = true;
                    pref_loaded[(size_t) e] = 2;
                    ++nvme_t2_ram_hits;
                    ++pref_next_e;
                    did_work = true;
                    continue;
                }
                if (nvme_ring.inflight() >= max_qd) break;
                const int32_t b = alloc_free_bounce_slot(backend);
                if (b < 0) break;
                enqueue_bounce_expert(g, pref_il, pref_tile_idx, e, b);
                pref_loaded[(size_t) e] = 1;
                ++pref_next_e;
                queued_sqe = true;
                did_work = true;
            }
            if (queued_sqe) {
                nvme_ring.submit(0);
            }
            return did_work;
        }

        // fast path for pinned RAM layers or regular host-RAM models
        if (!pref_bank_writable) return false;
        int32_t submitted = 0;
        while (pref_next_e < e_hi && submitted < max_ram_chunk) {
            if (pref_active_known && !pref_active_mask[(size_t) pref_next_e]) {
                ++pref_next_e;
                continue;
            }
            if (pref_loaded[(size_t) pref_next_e] != 0) {
                ++pref_next_e;
                continue;
            }
            if (g.nvme_backed && pin_base >= 0) {
                const int32_t e = pref_next_e++;
                const int32_t rs = pin_base + e;
                const size_t local_e = (size_t) (e - e_lo);
                for (size_t ip = 0; ip < pl.experts.size(); ++ip) {
                    ggml_tensor * bank = g.banks[ip];
                    const size_t expert_size = pl.experts[ip]->nb[2];
                    const size_t bank_byte_base = bank_slot_off * g.bank_part_stride[ip];
#ifdef GGML_USE_CUDA
                    ggml_backend_cuda_set_tensor_async_copy(backend, bank,
                            nvme_ram_expert_ptr(g, pl, rs, ip),
                            bank_byte_base + local_e * expert_size, expert_size);
#endif
                    pp_h2d_bytes += expert_size;
                }
                ++nvme_t2_pin_hits;
                ++nvme_t2_ram_hits;
                pref_loaded[(size_t) e] = 2;
                devices[(size_t) g.device].copy_stream_pending = true;
                ++submitted;
                did_work = true;
            } else {
                // coalesce contiguous runs so PCIe stays saturated
                const int32_t e0 = pref_next_e;
                int32_t run = 1;
                while (e0 + run < e_hi && submitted + run < max_ram_chunk &&
                        pref_loaded[(size_t) (e0 + run)] == 0 &&
                        (!pref_active_known || pref_active_mask[(size_t) (e0 + run)])) {
                    ++run;
                }
                const size_t local_e0 = (size_t) (e0 - e_lo);
                for (size_t ip = 0; ip < pl.experts.size(); ++ip) {
                    const ggml_tensor * w = pl.experts[ip];
                    ggml_tensor * bank = g.banks[ip];
                    const size_t expert_size = w->nb[2];
                    const size_t bank_byte_base = bank_slot_off * g.bank_part_stride[ip];
#ifdef GGML_USE_CUDA
                    ggml_backend_cuda_set_tensor_async_copy(backend, bank,
                            (const uint8_t *) w->data + (size_t) e0 * expert_size,
                            bank_byte_base + local_e0 * expert_size, (size_t) run * expert_size);
#endif
                    pp_h2d_bytes += (size_t) run * expert_size;
                }
                for (int32_t r = 0; r < run; ++r) pref_loaded[(size_t) (e0 + r)] = 2;
                pref_next_e = e0 + run;
                devices[(size_t) g.device].copy_stream_pending = true;
                submitted += run;
                did_work = true;
            }
        }
        return did_work;
    }

    void bg_stream_loop() {
#ifdef GGML_USE_CUDA
        std::unique_lock<std::mutex> lk(bg_mtx);
        while (true) {
            bg_cv.wait(lk, [&]() { return bg_stop || (bg_job_active && !bg_job_done); });
            if (bg_stop) break;
            ggml_backend * be = bg_backend;
            group * gp = bg_group;
            lk.unlock();

            bool synced_active = false;
            while (true) {
                if (bg_cancel.load(std::memory_order_acquire)) {
                    if (any_stream_ring_inflight()) {
                        if (nvme_ring.inflight() > 0) nvme_ring.submit(0);
                        if (stripe_enabled && stripe_ring.inflight() > 0) stripe_ring.submit(0);
                        while (bounce_io_inflight_total > 0 && any_stream_ring_inflight()) {
                            reap_stream_cqes(nullptr, *gp, true);
                        }
                    }
                    break;
                }
                if (!synced_active && bg_active_ready.load(std::memory_order_acquire)) {
                    pref_active_mask = bg_active_mask_buf;
                    pref_active_known = true;
                    synced_active = true;
                }
                pump_prefill_layer(be, *gp, 64);
                if (pref_use_slab) {
                    if (pref_next_d0 >= pref_slabs_d0.size() && pref_next_d1 >= pref_slabs_d1.size() &&
                            pref_slabs_done >= pref_slabs.size() && bounce_io_inflight_total == 0) {
                        break;
                    }
                } else if (synced_active) {
                    int32_t rem = 0;
                    for (int32_t e = pref_e_lo; e < pref_e_hi; ++e) {
                        if (pref_active_mask[(size_t) e] && pref_loaded[(size_t) e] != 2) ++rem;
                    }
                    if (rem == 0) break;
                } else if (pref_next_e >= pref_e_hi && !any_stream_ring_inflight()) {
                    break;
                }
                if (any_stream_ring_inflight()) {
                    if (!reap_stream_cqes(be, *gp, synced_active)) {
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                    }
                } else {
                    flush_bounce_h2d_event(be);
                    poll_bounce_events(be);
                    if (alloc_free_bounce_slot(be) < 0) {
                        ggml_backend_cuda_copy_stream_synchronize(be);
                        poll_bounce_events(be);
                    }
                }
            }
            flush_bounce_h2d_event(be);

            lk.lock();
            bg_job_done = true;
            bg_done_cv.notify_all();
        }
#endif
    }

    void ensure_bg_stream_thread() {
        if (!bg_stream_thread.joinable()) {
            bg_stream_thread = std::thread([this]() { bg_stream_loop(); });
        }
    }

    void cancel_bg_stream_job() {
        std::unique_lock<std::mutex> lk(bg_mtx);
        if (!bg_job_active) return;
        bg_cancel.store(true, std::memory_order_release);
        bg_done_cv.wait(lk, [&]() { return bg_job_done; });
        bg_job_active = false;
        bg_job_done = false;
        bg_cancel.store(false, std::memory_order_release);
    }

    void finalize_stream_pass(ggml_backend * backend) {
        if (!stream_pass_active) return;
        cancel_bg_stream_job();
        group * gp = (stream_active_group >= 0 && (size_t) stream_active_group < groups.size())
                ? &groups[(size_t) stream_active_group] : nullptr;
        pref_il = -1;
        pref_tile_idx = 0;
        stream_cached_sel_il = -1;
        if (gp && gp->nvme_backed) {
            if (any_stream_ring_inflight()) {
                if (nvme_ring.inflight() > 0) nvme_ring.submit(0);
                if (stripe_enabled && stripe_ring.inflight() > 0) stripe_ring.submit(0);
                while (bounce_io_inflight_total > 0 && any_stream_ring_inflight()) {
                    reap_stream_cqes(nullptr, *gp, true);
                }
            }
        }
#ifdef GGML_USE_CUDA
        if (backend && ggml_backend_is_cuda(backend)) {
            // wait for bounce H2D + RAM seeding D2H to finish before decode starts
            ggml_backend_cuda_copy_stream_synchronize(backend);
            if (gp) devices[(size_t) gp->device].copy_stream_pending = false;
        }
#endif
        for (int32_t b = 0; b < STREAM_BOUNCE_SLOTS; ++b) {
            bounce_state[b] = 0;
            bounce_io_rem[b] = 0;
        }
        for (int k = 0; k < GGML_CUDA_COPY_RING_EVENTS; ++k) ring_ev_pending[k] = false;
        unrecorded_h2d_count = 0;

        // keep the last 1-2 streamed banks registered at class-0 for uniform groups so decode hits them for free
        if (gp) {
            const int32_t ne = gp->cache.n_expert;
            for (int b = 0; b < 2; ++b) {
                const int32_t last_il = stream_last_il[b];
                if (last_il < 0 || (size_t) last_il >= layers.size()) continue;
                if (!gp->mixed_quant && stream_last_active[b].size() == (size_t) ne) {
                    const int32_t owner = layers[(size_t) last_il].owner;
                    const int32_t bank_base = (b == 1 && gp->stream_double_buf) ? gp->stream_tile_experts : 0;
                    const int32_t e_lo = std::clamp<int32_t>(stream_last_e_lo[b], 0, ne);
                    const int32_t e_hi = std::clamp<int32_t>(stream_last_e_hi[b], e_lo, ne);
                    for (int32_t e = e_lo; e < e_hi; ++e) {
                        if (stream_last_active[b][(size_t) e]) {
                            gp->cache.register_inplace_slot(owner, e, bank_base + (e - e_lo));
                        }
                    }
                }
                stream_last_il[b] = -1;
                stream_last_e_lo[b] = stream_last_e_hi[b] = 0;
                stream_last_active[b].clear();
            }
            if (cache_router_bias_enabled && backend != nullptr) {
                for (int32_t il : gp->layers) {
                    if (layers[(size_t) il].owner == il) {
                        update_router_bias(backend, il);
                    }
                }
            }
        }
        pref_use_slab = false;
        stream_pass_active = false;
        stream_active_group = -1;
    }

    bool copy_prefill_stream(ggml_backend * backend, int32_t il, int32_t tile_idx,
            const ggml_tensor * src, ggml_tensor * dst,
            const ggml_tensor * selected, int64_t T, int64_t K) {
#ifdef GGML_USE_CUDA
        const int64_t t_cb0 = ggml_time_us();
        ++nvme_layer_gen;
        layer & l = layers[(size_t) il];
        group & g = groups[(size_t) l.group];
        device & d = devices[(size_t) g.device];
        const int32_t ne = g.cache.n_expert;
        const int32_t tile_e = g.stream_tile_experts;
        const int32_t n_tiles = g.stream_n_tiles;
        const int32_t e_lo = tile_idx * tile_e;
        const int32_t e_hi = std::min<int32_t>(ne, e_lo + tile_e);
        const bool use_double = g.stream_double_buf && (T >= 256);
        const int32_t reserved_slots = use_double ? (2 * tile_e) : tile_e;
        const int32_t global_seq = l.stream_idx * n_tiles + tile_idx;
        const int32_t bank_idx = (use_double && (global_seq & 1)) ? 1 : 0;
        const size_t bank_slot_off = (size_t) ((bank_idx == 1 && use_double) ? tile_e : 0);
        const int32_t pin_base = g.nvme_backed ? g.ram_pin_base[(size_t) l.owner] : -1;

        // first streaming layer of this pass: drain leftover decode IO and clear only [0..reserved_slots-1]
        if (!stream_pass_active || stream_active_group != l.group) {
            if (stream_pass_active) {
                finalize_stream_pass(backend);
            }
            if (g.nvme_backed) {
                if (nvme_decode_inflight() > 0) {
                    size_t du = 0, db = 0;
                    nvme_decode_submit();
                    while (nvme_decode_inflight() > 0) {
                        nvme_reap_completions(true, nullptr, false, -1, du, db);
                    }
                }
                ensure_bounce_ring(g);
            }
            if (d.copy_stream_pending) {
                ggml_backend_cuda_copy_stream_synchronize(backend);
                d.copy_stream_pending = false;
            }
            g.cache.invalidate_slot_range(0, reserved_slots);
            stream_pass_active = true;
            stream_active_group = l.group;
            stream_cached_sel_il = -1;
            stream_last_il[0] = stream_last_il[1] = -1;
            stream_last_e_lo[0] = stream_last_e_lo[1] = 0;
            stream_last_e_hi[0] = stream_last_e_hi[1] = 0;
            stream_last_active[0].clear();
            stream_last_active[1].clear();
            pref_il = -1;
            pref_tile_idx = 0;
            pref_use_slab = false;
            for (int32_t b = 0; b < STREAM_BOUNCE_SLOTS; ++b) {
                bounce_state[b] = 0;
                bounce_io_rem[b] = 0;
                bounce_slab_idx[b] = -1;
            }
            for (int k = 0; k < GGML_CUDA_COPY_RING_EVENTS; ++k) ring_ev_pending[k] = false;
            unrecorded_h2d_count = 0;
            bounce_io_inflight_total = 0;
            if (stream_identity_map.size() != (size_t) ne) {
                stream_identity_map.resize((size_t) ne);
                for (int32_t e = 0; e < ne; ++e) stream_identity_map[(size_t) e] = e;
            }
        }

        // sync stream 0 (overlapped with bg_stream_thread loading this tile into bank_idx) so the opposite bank
        // is finished before we start prefetching the next tile/layer into it; D2H selected_experts once per layer
        if (tile_idx == 0 || stream_cached_sel_il != il) {
            ids.resize(ggml_nelements(selected));
            ggml_backend_tensor_get_async(backend, selected, ids.data(), 0, ggml_nbytes(selected));
            ggml_backend_synchronize(backend);
            stream_cached_active_mask.assign((size_t) ne, 0);
            stream_cached_freq.assign((size_t) ne, 0);
            int32_t n_act = 0;
            for (size_t i = 0; i < ids.size(); ++i) {
                const int32_t e = ids[i];
                if (e < 0 || e >= ne) continue;
                if (!stream_cached_active_mask[(size_t) e]) {
                    stream_cached_active_mask[(size_t) e] = 1;
                    ++n_act;
                }
                ++stream_cached_freq[(size_t) e];
            }
            stream_cached_n_active = n_act;
            stream_cached_sel_il = il;
            pp_calls += 1;
            pp_tokens += (uint64_t) T;
        } else {
            ggml_backend_synchronize(backend);
        }

        const std::vector<uint8_t> & active_mask = stream_cached_active_mask;
        const std::vector<uint32_t> & freq = stream_cached_freq;
        int32_t tile_active = 0;
        for (int32_t e = e_lo; e < e_hi; ++e) {
            if (active_mask[(size_t) e]) ++tile_active;
        }
        pp_active_exps += (uint64_t) tile_active;
        pp_total_exps += (uint64_t) (e_hi - e_lo);

        int64_t layer_ovl_us = 0;
        int64_t layer_fin_us = 0;
        if (g.nvme_backed && pin_base < 0) {
            bool used_bg = false;
            {
                std::lock_guard<std::mutex> lk(bg_mtx);
                used_bg = bg_job_active && pref_il == il && pref_tile_idx == tile_idx;
            }
            if (used_bg) {
                const int64_t t_hand = ggml_time_us();
                layer_ovl_us = std::max<int64_t>(0, t_hand - bg_job_start_us);
                pp_overlap_us += (uint64_t) layer_ovl_us;
                if (!bg_active_ready.load(std::memory_order_acquire)) {
                    bg_active_mask_buf = active_mask;
                    bg_active_ready.store(true, std::memory_order_release);
                }
                {
                    std::unique_lock<std::mutex> lk(bg_mtx);
                    bg_done_cv.wait(lk, [&]() { return bg_job_done; });
                    bg_job_active = false;
                    bg_job_done = false;
                }
                layer_fin_us = std::max<int64_t>(0, ggml_time_us() - t_hand);
                pp_finish_io_us += (uint64_t) layer_fin_us;
                nvme_wait_us_total += (uint64_t) layer_fin_us;
            } else {
                cancel_bg_stream_job();
                const int32_t tile_span = std::max<int32_t>(1, e_hi - e_lo);
                const bool want_slab = can_use_gguf_slab(g, il) &&
                        (T >= (int64_t) prefill_slab_min_t || tile_active * 100 >= tile_span * 82);
                if (pref_il != il || pref_tile_idx != tile_idx || pref_use_slab != want_slab) {
                    pref_il = il;
                    pref_tile_idx = tile_idx;
                    pref_e_lo = e_lo;
                    pref_e_hi = e_hi;
                    pref_bank = bank_idx;
                    pref_bank_writable = true;
                    pref_next_e = e_lo;
                    pref_loaded.assign((size_t) ne, 0);
                    pref_use_slab = want_slab;
                    if (want_slab) {
                        build_prefill_slabs(g, il, e_lo, e_hi);
                        if (tile_idx == 0) ++pp_slab_layers;
                    }
                } else {
                    pref_bank_writable = true;
                }
                if (!pref_use_slab) {
                    // already in warm VRAM — fast D2D copy on stream 0, zero NVMe/PCIe traffic
                    const int32_t * vram_slots = g.cache.slot_map[(size_t) l.owner];
                    if (vram_slots) {
                        for (int32_t e = e_lo; e < e_hi; ++e) {
                            if (!active_mask[(size_t) e] || pref_loaded[(size_t) e] != 0) continue;
                            const int32_t vs = vram_slots[e];
                            if (vs >= reserved_slots && vs < g.n_slots) {
                                const size_t local_e = (size_t) (e - e_lo);
                                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                                    ggml_tensor * bank = g.banks[ip];
                                    const size_t expert_size = l.experts[ip]->nb[2];
                                    const size_t vram_stride = g.bank_part_stride[ip];
                                    const size_t bank_byte_base = bank_slot_off * vram_stride;
                                    ggml_backend_cuda_copy_d2d_async(backend, bank,
                                            bank_byte_base + local_e * expert_size,
                                            bank, (size_t) vs * vram_stride, expert_size);
                                }
                                pref_loaded[(size_t) e] = 2;
                            }
                        }
                    }
                }
                pref_active_known = true;
                pref_active_mask = active_mask;

                const int64_t t_fin0 = ggml_time_us();
                flush_staged_bounce_to_h2d(backend, g);
                while (true) {
                    pump_prefill_layer(backend, g, 64);
                    if (pref_use_slab) {
                        if (pref_next_d0 >= pref_slabs_d0.size() && pref_next_d1 >= pref_slabs_d1.size() &&
                                pref_slabs_done >= pref_slabs.size() && bounce_io_inflight_total == 0) {
                            break;
                        }
                    } else {
                        int32_t rem_active = 0;
                        for (int32_t e = e_lo; e < e_hi; ++e) {
                            if (active_mask[(size_t) e] && pref_loaded[(size_t) e] != 2) ++rem_active;
                        }
                        if (rem_active == 0) break;
                    }
                    if (any_stream_ring_inflight()) {
                        reap_stream_cqes(backend, g, true);
                    } else {
                        flush_bounce_h2d_event(backend);
                        poll_bounce_events(backend);
                        if (alloc_free_bounce_slot(backend) < 0) {
                            ggml_backend_cuda_copy_stream_synchronize(backend);
                            poll_bounce_events(backend);
                        }
                    }
                }
                flush_bounce_h2d_event(backend);
                layer_fin_us = std::max<int64_t>(0, ggml_time_us() - t_fin0);
                pp_finish_io_us += (uint64_t) layer_fin_us;
                nvme_wait_us_total += (uint64_t) layer_fin_us;
            }
        } else {
            cancel_bg_stream_job();
            pref_use_slab = false;
            if (pref_il != il || pref_tile_idx != tile_idx) {
                pref_il = il;
                pref_tile_idx = tile_idx;
                pref_e_lo = e_lo;
                pref_e_hi = e_hi;
                pref_bank = bank_idx;
                pref_bank_writable = true;
                pref_next_e = e_lo;
                pref_loaded.assign((size_t) ne, 0);
            } else {
                pref_bank_writable = true;
            }
            pref_active_known = true;
            pref_active_mask = active_mask;

            const int64_t t_fin0 = ggml_time_us();
            while (pref_next_e < e_hi) {
                pump_prefill_layer(backend, g, e_hi - e_lo);
            }
            layer_fin_us = std::max<int64_t>(0, ggml_time_us() - t_fin0);
            pp_pinned_h2d_us += (uint64_t) layer_fin_us;
        }

        // sync stream 0 to copy stream 7 and upload identity or per-tile slot_map
        ggml_backend_cuda_copy_stream_sync_to_compute(backend);
        d.copy_stream_pending = false;
        if (n_tiles == 1) {
            ggml_backend_tensor_set_async(backend, dst, stream_identity_map.data(), 0, ggml_nbytes(src));
        } else {
            // out-of-tile experts map to tile_e (== ne02), which MMQ_ID skips cleanly
            stream_tile_map.assign((size_t) ne, tile_e);
            for (int32_t e = e_lo; e < e_hi; ++e) {
                stream_tile_map[(size_t) e] = e - e_lo;
            }
            ggml_backend_tensor_set_async(backend, dst, stream_tile_map.data(), 0, ggml_nbytes(src));
        }

        // seed hottest prefill experts belonging to this tile into warm VRAM (D2D) and dynamic RAM (D2H)
        const int32_t warm_base = reserved_slots;
        const int32_t warm_slots = std::max<int32_t>(0, g.n_slots - reserved_slots);
        const int32_t m_vram = (warm_slots > 0 && g.n_owners > 0 && prefill_seed_vram_cfg > 0)
                ? std::min<int32_t>(prefill_seed_vram_cfg, std::max<int32_t>(1, warm_slots / g.n_owners))
                : 0;
        const int32_t m_ram = (g.nvme_backed && pin_base < 0 && g.n_ram_slots > 0 &&
                g.n_unpinned_owners > 0 && prefill_seed_ram_cfg > 0)
                ? std::min<int32_t>(prefill_seed_ram_cfg, std::max<int32_t>(1, g.n_ram_slots / g.n_unpinned_owners))
                : 0;

        if ((m_vram > 0 || m_ram > 0) && l.owner == il) {
            std::vector<int32_t> hot_exps;
            hot_exps.reserve((size_t) stream_cached_n_active);
            for (int32_t e = 0; e < ne; ++e) {
                if (active_mask[(size_t) e]) hot_exps.push_back(e);
            }
            const size_t k_need = std::min<size_t>(hot_exps.size(), (size_t) (m_vram + m_ram));
            if (k_need > 0) {
                std::partial_sort(hot_exps.begin(), hot_exps.begin() + (ptrdiff_t) k_need, hot_exps.end(),
                        [&](int32_t a, int32_t b) {
                            if (freq[(size_t) a] != freq[(size_t) b]) return freq[(size_t) a] > freq[(size_t) b];
                            return a < b;
                        });
            }
            const size_t v_end = std::min<size_t>(hot_exps.size(), (size_t) m_vram);
            for (size_t i = 0; i < v_end; ++i) {
                const int32_t e = hot_exps[i];
                if (e < e_lo || e >= e_hi) continue;
                bool was_hit = false;
                const int32_t ws = g.cache.seed_slot_in_range(l.owner, e, warm_base, g.n_slots,
                        (float) freq[(size_t) e], was_hit);
                if (ws >= 0 && !was_hit) {
                    const size_t local_e = (size_t) (e - e_lo);
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        ggml_tensor * bank = g.banks[ip];
                        const size_t expert_size = l.experts[ip]->nb[2];
                        const size_t vram_stride = g.bank_part_stride[ip];
                        const size_t bank_byte_base = bank_slot_off * vram_stride;
                        ggml_backend_cuda_copy_d2d_async(backend, bank, (size_t) ws * vram_stride,
                                bank, bank_byte_base + local_e * expert_size, expert_size);
                    }
                    ++pp_seed_vram_cnt;
                }
            }
            const size_t r_end = std::min<size_t>(hot_exps.size(), (size_t) (m_vram + m_ram));
            if (m_ram > 0 && r_end > v_end) {
                const size_t n_parts = l.experts.size();
                auto is_ram_seed_prot = [&](int32_t s, int32_t key) {
                    if (g.ram_slot_inflight[(size_t) s] > 0) return true;
                    if (g.ram_slot_h2d_gen[(size_t) s] == nvme_layer_gen ||
                            (nvme_layer_gen > 1 && g.ram_slot_h2d_gen[(size_t) s] == nvme_layer_gen - 1)) return true;
                    if (key >= 0 && g.ram_cache.key_layer(key) == l.owner) return true;
                    return false;
                };
                for (size_t i = v_end; i < r_end; ++i) {
                    const int32_t e = hot_exps[i];
                    if (e < e_lo || e >= e_hi) continue;
                    bool was_hit = false;
                    size_t ev = 0;
                    const int32_t rs = g.ram_cache.admit_slot_protected(l.owner, e, T, false, false,
                            is_ram_seed_prot, was_hit, ev);
                    if (rs >= 0 && !was_hit) {
                        g.ram_slot_inflight[(size_t) rs] = 0;
                        g.ram_slot_is_pf[(size_t) rs] = 0;
                        g.ram_slot_pending_vram[(size_t) rs] = -1;
                        g.ram_slot_h2d_gen[(size_t) rs] = nvme_layer_gen;
                        const size_t local_e = (size_t) (e - e_lo);
                        for (size_t ip = 0; ip < n_parts; ++ip) {
                            if (!g.epack_enabled) {
                                g.ram_head_pad[(size_t) rs * n_parts + ip] = 0;
                            }
                            ggml_tensor * bank = g.banks[ip];
                            const size_t expert_size = l.experts[ip]->nb[2];
                            const size_t bank_byte_base = bank_slot_off * g.bank_part_stride[ip];
                            ggml_backend_cuda_get_tensor_async_copy(backend, bank,
                                    nvme_ram_slot_ptr(g, l, rs, ip),
                                    bank_byte_base + local_e * expert_size, expert_size);
                            pp_d2h_ram_bytes += expert_size;
                        }
                        d.copy_stream_pending = true;
                        ++pp_seed_ram_cnt;
                    }
                }
            }
            if (tile_idx + 1 == n_tiles && g.cache.policy == llama_moe_cache_policy_detail::kind::classlru) {
                g.cache.clock[(size_t) l.owner] += 1;
                if (g.nvme_backed && pin_base < 0) {
                    g.ram_cache.clock[(size_t) l.owner] += 1;
                }
            }
        }

        stream_last_il[bank_idx] = il;
        stream_last_e_lo[bank_idx] = e_lo;
        stream_last_e_hi[bank_idx] = e_hi;
        stream_last_active[bank_idx] = active_mask;

        // kick off next tile (or next layer's tile 0) into the opposite VRAM bank before returning
        int32_t next_il = -1;
        int32_t next_ti = 0;
        if (tile_idx + 1 < n_tiles) {
            next_il = il;
            next_ti = tile_idx + 1;
        } else if (l.next_stream_il >= 0 && (size_t) l.next_stream_il < layers.size() &&
                layers[(size_t) l.next_stream_il].in_stream_graph) {
            next_il = l.next_stream_il;
            next_ti = 0;
        }
        if (next_il >= 0 && use_double) {
            const int32_t next_e_lo = next_ti * tile_e;
            const int32_t next_e_hi = std::min<int32_t>(ne, next_e_lo + tile_e);
            const bool same_layer_next = (next_il == il);
            pref_il = next_il;
            pref_tile_idx = next_ti;
            pref_e_lo = next_e_lo;
            pref_e_hi = next_e_hi;
            pref_bank = bank_idx ^ 1;
            // double-buf: previous tile already finished on stream 0 above, so the other bank is free
            pref_bank_writable = true;
            pref_active_known = same_layer_next;
            if (same_layer_next) {
                pref_active_mask = active_mask;
            }
            pref_next_e = next_e_lo;
            pref_loaded.assign((size_t) ne, 0);
            const int32_t next_owner = layers[(size_t) next_il].owner;
            const int32_t next_pin = g.nvme_backed ? g.ram_pin_base[(size_t) next_owner] : -1;
            if (g.nvme_backed && next_pin < 0) {
                pref_use_slab = can_use_gguf_slab(g, next_il) && (T >= (int64_t) prefill_slab_min_t);
                if (pref_use_slab) {
                    build_prefill_slabs(g, next_il, next_e_lo, next_e_hi);
                    if (next_ti == 0) ++pp_slab_layers;
                }
                // wake bg worker so NVMe + copy-stream H2D overlap with current tile MMQ
                ensure_bg_stream_thread();
                if (same_layer_next) {
                    bg_active_mask_buf = active_mask;
                    bg_active_ready.store(true, std::memory_order_release);
                } else {
                    bg_active_ready.store(false, std::memory_order_relaxed);
                }
                bg_cancel.store(false, std::memory_order_relaxed);
                bg_job_start_us = ggml_time_us();
                {
                    std::lock_guard<std::mutex> lk(bg_mtx);
                    bg_backend = backend;
                    bg_group = &g;
                    bg_job_done = false;
                    bg_job_active = true;
                }
                bg_cv.notify_one();
            } else {
                pref_use_slab = false;
                // pinned RAM or host-RAM model: queue full tile async H2D right away
                pump_prefill_layer(backend, g, next_e_hi - next_e_lo);
            }
        } else {
            // last tile of last streaming layer in this ubatch; leave pref_il=-1 so finalize runs before decode
            pref_il = -1;
            pref_tile_idx = 0;
            if (g.nvme_backed && bounce_io_inflight_total > 0 && any_stream_ring_inflight()) {
                if (nvme_ring.inflight() > 0) nvme_ring.submit(0);
                if (stripe_enabled && stripe_ring.inflight() > 0) stripe_ring.submit(0);
                while (bounce_io_inflight_total > 0 && any_stream_ring_inflight()) {
                    reap_stream_cqes(nullptr, g, true);
                }
            }
        }

        const int64_t dt_cb = std::max<int64_t>(0, ggml_time_us() - t_cb0);
        pp_cb_us += (uint64_t) dt_cb;
        if (prefill_stream_debug) {
            std::fprintf(stderr, "[pp_stream] L%02d.%d/%d T=%lld K=%lld bank=%d pin=%d active=%d/%d ovl=%.2fms fin=%.2fms cb=%.2fms next=%d.%d\n",
                    il, tile_idx, n_tiles, (long long) T, (long long) K, bank_idx, (int) (pin_base >= 0),
                    tile_active, e_hi - e_lo,
                    layer_ovl_us / 1000.0, layer_fin_us / 1000.0, dt_cb / 1000.0,
                    next_il, next_ti);
        }
        return true;
#else
        GGML_UNUSED(backend); GGML_UNUSED(il); GGML_UNUSED(tile_idx); GGML_UNUSED(src); GGML_UNUSED(dst);
        GGML_UNUSED(selected); GGML_UNUSED(T); GGML_UNUSED(K);
        return false;
#endif
    }

    std::map<ggml_backend_buffer_type *, size_t> memory_breakdown() const {
        std::map<ggml_backend_buffer_type *, size_t> res;
        for (const device & d : devices) {
            if (d.buffer) res[d.buft] += ggml_backend_buffer_get_size(d.buffer.get());
        }
        if (buf_host) res[ggml_backend_buffer_get_type(buf_host.get())] += ggml_backend_buffer_get_size(buf_host.get());
        return res;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & s) {
            const size_t unique_keys = s.hits + s.gpu_fills + s.cpu_serviced_unique_misses;
            if (unique_keys) LLAMA_LOG_INFO("llama_moe_cache: %s hits=%zu gpu_fills=%zu cpu_serviced_unique_misses=%zu unique_keys=%zu unique_key_hit_rate=%.2f%% logical_uploaded_bytes=%zu\n",
                    name, s.hits, s.gpu_fills, s.cpu_serviced_unique_misses, unique_keys,
                    100.0*s.hits/unique_keys, s.logical_uploaded_bytes);
        };
        size_t actual_size = buf_host_size;
        for (const device & d : devices) actual_size += d.buffer_size;
        LLAMA_LOG_INFO("llama_moe_cache: requested %.2f MiB, allocated %.2f MiB\n",
                requested_size / 1048576.0, actual_size / 1048576.0);
        log("ubatch <= 8", stats_small);
        log("ubatch 9-32", stats_large);
        if (spec_verify_calls > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: jt_spec_gate calls=%zu gated_misses=%zu kept_misses=%zu max_misses=%d spec_max_rank=%d rank_prio=%d auto_cm0=%zu auto_sar1=%zu zero_skip=%zu\n",
                    spec_verify_calls, spec_gated_misses, spec_kept_misses, spec_cache_max_misses, spec_admit_max_rank, (int) spec_rank_priority,
                    auto_spec_cm0_calls, auto_spec_sar1_calls, zero_skip_assigned);
        }
        if (rd_tail_gated_misses > 0 || rd_tail_hits_preserved > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: jt_rd_cache admit_max_rank=%d protect_edge=%d tail_hits_preserved=%zu tail_misses_gated=%zu\n",
                    cache_admit_max_rank, cache_protect_edge_layers, rd_tail_hits_preserved, rd_tail_gated_misses);
        }
        if (gate_renorm_gamma > 0.0f) {
            LLAMA_LOG_INFO("llama_moe_cache: jt_gate_renorm gamma=%.2f max=%.2f applied=%zu skipped=%zu\n",
                    (double) gate_renorm_gamma, (double) gate_renorm_max, gate_renorm_applied, gate_renorm_skipped);
        }
        if (la_prefetched > 0 || la_prefetch_max > 0 || jt_auto) {
            const size_t tot_eval = la_prefetch_hits + la_prefetch_wasted;
            const size_t tot_bytes = la_prefetch_bytes + la_ondemand_bytes;
            LLAMA_LOG_INFO("llama_moe_cache: jt_lookahead max_prefetch=%d auto=%d prefetched=%zu hits=%zu wasted=%zu precision=%.1f%% prefetch_gib=%.3f ondemand_gib=%.3f overlap_byte_share=%.1f%% margin_tau=%.2f margin_skipped=%zu\n",
                    la_manual_prefetch ? la_prefetch_max : -1, (int) jt_auto,
                    la_prefetched, la_prefetch_hits, la_prefetch_wasted,
                    tot_eval ? 100.0 * la_prefetch_hits / tot_eval : 0.0,
                    la_prefetch_bytes / 1073741824.0,
                    la_ondemand_bytes / 1073741824.0,
                    tot_bytes ? 100.0 * la_prefetch_bytes / tot_bytes : 0.0,
                    (double) la_margin_tau, la_margin_skipped);
            if (jt_auto) {
                const int32_t p1 = groups.empty() ? 0 : compute_dynamic_p_budget(groups[0], 1);
                const int32_t p3 = groups.empty() ? 0 : compute_dynamic_p_budget(groups[0], 3);
                const int32_t p7 = groups.empty() ? 0 : compute_dynamic_p_budget(groups[0], 7);
                LLAMA_LOG_INFO("llama_moe_cache: jt_auto pcie=%.2f GB/s t_exp=%.1fus t_comp[1,3,7]=[%.0f,%.0f,%.0f]us p_budget[1,3,7]=[%d,%d,%d] la_toggles=%zu active=%zu/%zu hr=%.1f%% m_gate=%.2f\n",
                        primary_pcie_gbps, primary_expert_dma_us,
                        ewma_t_compute_us[1], ewma_t_compute_us[3], ewma_t_compute_us[7],
                        p1, p3, p7, auto_la_toggles, auto_la_active_layers,
                        auto_la_active_layers + auto_la_skipped_layers,
                        100.0 * ewma_hr, ewma_m_gate);
            }
        }
        if (nvme_enabled) {
            const size_t pf_eval = nvme_pf_hits + nvme_pf_wasted;
            const size_t tot_ram_or_ssd = nvme_t2_ram_hits + nvme_t3_ssd_fills + nvme_pf_hits;
            LLAMA_LOG_INFO("llama_moe_cache: jt_nvme_3tier ram_gib=%.2f uring=%d direct=%d epack=%d t2_ram_hits=%zu t3_ssd_fills=%zu t3_ssd_gib=%.3f t2_hit_of_t1miss=%.1f%% nvme_pf_launched=%zu nvme_pf_hits=%zu nvme_pf_wasted=%zu nvme_pf_prec=%.1f%% nvme_rd_admit=%d nvme_rd_ram_kept=%zu nvme_rd_ssd_gated=%zu nvme_wait_s=%.3f t_ssd_exp=%.0fus pin_layers=%zu pin_gib=%.2f pin_hits=%zu preload_s=%.2f\n",
                    nvme_ram_total_bytes / 1073741824.0,
                    (int) nvme_was_uring, (int) nvme_was_direct, (int) nvme_was_epack,
                    nvme_t2_ram_hits, nvme_t3_ssd_fills, nvme_t3_ssd_bytes / 1073741824.0,
                    tot_ram_or_ssd ? 100.0 * (nvme_t2_ram_hits + nvme_pf_hits) / tot_ram_or_ssd : 0.0,
                    nvme_pf_launched, nvme_pf_hits, nvme_pf_wasted,
                    pf_eval ? 100.0 * nvme_pf_hits / pf_eval : 0.0,
                    nvme_rd_admit_max_rank, nvme_rd_ram_hits_preserved, nvme_rd_ssd_misses_gated,
                    nvme_wait_us_total / 1e6, nvme_expert_read_us,
                    nvme_pin_layers_count, nvme_pin_bytes / 1073741824.0, nvme_t2_pin_hits,
                    nvme_preload_us / 1e6);
            if (decode_stripe_enabled) {
                const size_t tot_dec_fills = nvme_dec_d0_fills + nvme_dec_d1_fills;
                LLAMA_LOG_INFO("llama_moe_cache: jt_nvme_decode_stripe_stats mode=%s mod=%d d0_fills=%zu d1_fills=%zu d0_gib=%.3f d1_gib=%.3f d1_share=%.1f%%\n",
                        decode_stripe_mod > 0 ? "mod" : "weighted", decode_stripe_mod,
                        nvme_dec_d0_fills, nvme_dec_d1_fills,
                        nvme_dec_d0_bytes / 1073741824.0, nvme_dec_d1_bytes / 1073741824.0,
                        tot_dec_fills ? 100.0 * nvme_dec_d1_fills / tot_dec_fills : 0.0);
            }
        }
        if (pp_calls > 0) {
            const double ssd_gib = pp_ssd_bytes / 1073741824.0;
            const double h2d_gib = pp_h2d_bytes / 1073741824.0;
            const double ssd_gbps = (pp_overlap_us + pp_finish_io_us) > 0
                    ? (pp_ssd_bytes / 1e9) / ((pp_overlap_us + pp_finish_io_us) / 1e6) : 0.0;
            LLAMA_LOG_INFO("llama_moe_cache: jt_prefill_stream calls=%llu tok_sum=%llu active_exp=%.1f%% (%.1f/%.0f) ssd_gib=%.3f h2d_gib=%.3f d2h_seed_mib=%.1f ovl_s=%.3f fin_io_s=%.3f pin_h2d_s=%.3f cb_s=%.3f eff_ssd_gbps=%.2f seed_vram=%llu seed_ram=%llu slab_layers=%llu fixed_buf=%d fixed_fd=%d\n",
                    (unsigned long long) pp_calls, (unsigned long long) pp_tokens,
                    pp_total_exps ? 100.0 * pp_active_exps / pp_total_exps : 0.0,
                    (double) pp_active_exps / (double) pp_calls,
                    (double) pp_total_exps / (double) pp_calls,
                    ssd_gib, h2d_gib, pp_d2h_ram_bytes / 1048576.0,
                    pp_overlap_us / 1e6, pp_finish_io_us / 1e6, pp_pinned_h2d_us / 1e6, pp_cb_us / 1e6,
                    ssd_gbps, (unsigned long long) pp_seed_vram_cnt, (unsigned long long) pp_seed_ram_cnt,
                    (unsigned long long) pp_slab_layers,
                    (int) nvme_was_fixed_buf, (int) nvme_was_fixed_fd);
            if (stripe_enabled || pp_ssd_bytes_d1 > 0) {
                const double io_s = (pp_overlap_us + pp_finish_io_us) / 1e6;
                const double d0_gbps = io_s > 0.0 ? (pp_ssd_bytes_d0 / 1e9) / io_s : 0.0;
                const double d1_gbps = io_s > 0.0 ? (pp_ssd_bytes_d1 / 1e9) / io_s : 0.0;
                LLAMA_LOG_INFO("llama_moe_cache: jt_nvme_stripe_stats ratio=%.3f d0_gib=%.3f (slabs=%llu, %.2f GB/s) d1_gib=%.3f (slabs=%llu, %.2f GB/s) combined_gbps=%.2f d1_fixed_buf=%d d1_fixed_fd=%d\n",
                        (double) stripe_ratio,
                        pp_ssd_bytes_d0 / 1073741824.0, (unsigned long long) pp_d0_slabs, d0_gbps,
                        pp_ssd_bytes_d1 / 1073741824.0, (unsigned long long) pp_d1_slabs, d1_gbps,
                        d0_gbps + d1_gbps, (int) stripe_was_fixed_buf, (int) stripe_was_fixed_fd);
            }
        }
        if (prof_dec_calls > 0) {
            const double nr = (double) std::max<uint64_t>(1, prof_dec_rounds);
            std::fprintf(stderr,
                "jt_prof_cache rounds=%llu calls=%llu | per_round_ms: gpu_plus_sync=%.2f inter_layer=%.2f cb_total=%.2f (nvme_wait_dec=%.2f nvme_wait_l45_59=%.2f cpu_plan_h2d=%.2f) | total_s: sync=%.2f nvme_dec=%.2f cpu_cb=%.2f | tk_zero=%.1f%% (%llu/%llu) uniq_active/layer=%.1f fills/layer=%.2f ssd_fills_dec=%llu\n",
                (unsigned long long) prof_dec_rounds, (unsigned long long) prof_dec_calls,
                (prof_dec_sync_us / 1000.0) / nr,
                (prof_dec_inter_layer_us / 1000.0) / nr,
                (prof_dec_cb_body_us / 1000.0) / nr,
                (prof_dec_nvme_wait_us / 1000.0) / nr,
                (prof_dec_nvme_wait_late_us / 1000.0) / nr,
                ((prof_dec_cb_body_us > prof_dec_nvme_wait_us ? prof_dec_cb_body_us - prof_dec_nvme_wait_us : 0) / 1000.0) / nr,
                prof_dec_sync_us / 1e6, prof_dec_nvme_wait_us / 1e6,
                (prof_dec_cb_body_us > prof_dec_nvme_wait_us ? prof_dec_cb_body_us - prof_dec_nvme_wait_us : 0) / 1e6,
                prof_dec_tk_total ? 100.0 * prof_dec_tk_zero / prof_dec_tk_total : 0.0,
                (unsigned long long) prof_dec_tk_zero, (unsigned long long) prof_dec_tk_total,
                (double) prof_dec_unique_active / (double) prof_dec_calls,
                (double) prof_dec_t2_hits / (double) prof_dec_calls,
                (unsigned long long) prof_dec_t3_fills);
        }
        if (large_batch_skips || incompatible_layer_skips) {
            LLAMA_LOG_INFO("llama_moe_cache: skipped %zu large-batch and %zu ineligible layer accesses\n",
                    large_batch_skips, incompatible_layer_skips);
        }
        if (xray_enabled) {
            std::fprintf(stderr, "=== JT_MOE_XRAY PER-RANK (k=0 highest -> k=%zu lowest router weight) ===\n",
                    xray_rank_hits.size() - 1);
            size_t tot_m = 0;
            for (size_t k = 0; k < xray_rank_misses.size(); ++k) tot_m += xray_rank_misses[k];
            for (size_t k = 0; k < xray_rank_hits.size(); ++k) {
                size_t tot = xray_rank_hits[k] + xray_rank_misses[k];
                if (!tot) continue;
                std::fprintf(stderr, "  rank k=%zu: hits=%zu misses=%zu hit_rate=%.2f%% share_of_all_misses=%.2f%%\n",
                        k, xray_rank_hits[k], xray_rank_misses[k],
                        100.0 * xray_rank_hits[k] / tot,
                        tot_m ? 100.0 * xray_rank_misses[k] / tot_m : 0.0);
            }
            std::fprintf(stderr, "=== JT_MOE_XRAY PER-LAYER (hit_rate & final resident slots) ===\n");
            for (size_t il = 0; il < xray_layer_hits.size(); ++il) {
                size_t tot = xray_layer_hits[il] + xray_layer_misses[il];
                if (!tot) continue;
                int32_t res_slots = 0;
                const layer & ly = layers[il];
                if (ly.group >= 0) {
                    const auto & g = groups[ly.group];
                    const int32_t * sm = g.cache.slot_map[ly.owner];
                    for (int32_t e = 0; e < g.cache.n_expert; ++e) if (sm[e] >= 0) ++res_slots;
                }
                std::fprintf(stderr, "  L%02zu: hit_rate=%5.1f%% misses=%4zu resident_slots=%3d/%d\n",
                        il, 100.0 * xray_layer_hits[il] / tot, xray_layer_misses[il], res_slots, n_expert);
            }
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model,
        const std::vector<ggml_backend *> & backends,
        const std::vector<ggml_backend_buffer_type *> & bufts, size_t size,
        enum llama_moe_cache_policy policy, float cpu_share)
        : pimpl(new impl(model, backends, bufts, size, policy, cpu_share)) {}

llama_moe_cache::~llama_moe_cache() = default;
ggml_backend * llama_moe_cache::backend(int32_t il) const { return pimpl->backend(il); }
bool llama_moe_cache::requires_token_geometry_maps() const { return pimpl->requires_token_geometry_maps(); }
ggml_tensor * llama_moe_cache::get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const { return pimpl->get_slot_map(il, n_tokens, n_expert_used); }
llama_moe_cache::cpu_share_maps llama_moe_cache::get_cpu_share_maps(int32_t il, int64_t n_tokens, int64_t n_expert_used) const { return pimpl->get_cpu_share_maps(il, n_tokens, n_expert_used); }
void llama_moe_cache::begin_compute(bool track_single_token_decode) { pimpl->begin_compute(track_single_token_decode); }
void llama_moe_cache::set_spec_verify(bool active) { pimpl->set_spec_verify(active); }
void llama_moe_cache::set_lazy_exact_replay(bool active, int32_t tok_begin, int32_t tok_end) { pimpl->set_lazy_exact_replay(active, tok_begin, tok_end); }
void llama_moe_cache::set_lazy_exact_replay_rd(int32_t rd_override) { pimpl->set_lazy_exact_replay_rd(rd_override); }
size_t llama_moe_cache::prefetch_lazy_exact_experts(int32_t tok_begin, int32_t tok_end) { return pimpl->prefetch_lazy_exact_experts(tok_begin, tok_end); }
void llama_moe_cache::set_router_weights(int32_t il, ggml_tensor * weights) { pimpl->set_router_weights(il, weights); }
bool llama_moe_cache::get_last_drop_stats(llama_lazy_exact_drop_stats * out) const { return pimpl->get_last_drop_stats(out); }
bool llama_moe_cache::lookahead_enabled() const { return pimpl->lookahead_enabled(); }
bool llama_moe_cache::lookahead_graph_active() const { return pimpl->lookahead_graph_active(); }
bool llama_moe_cache::can_lookahead(int32_t il, int32_t next_il) const { return pimpl->can_lookahead(il, next_il); }
int32_t llama_moe_cache::lookahead_topk(int32_t n_expert_used) const { return pimpl->lookahead_topk(n_expert_used); }
void llama_moe_cache::set_lookahead(int32_t il, ggml_tensor * la_scores, int32_t n_expert_la) { pimpl->set_lookahead(il, la_scores, n_expert_la); }
void llama_moe_cache::clear_lookahead() { pimpl->clear_lookahead(); }
void llama_moe_cache::periodic_tg_token_complete() { pimpl->periodic_tg_token_complete(); }
ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * t) const { return pimpl->get_experts(t); }
bool llama_moe_cache::prefill_stream_eligible(int32_t il, int64_t n_tokens) const { return pimpl->prefill_stream_eligible(il, n_tokens); }
int32_t llama_moe_cache::prefill_stream_tiles(int32_t il, int64_t n_tokens) const { return pimpl->prefill_stream_tiles(il, n_tokens); }
int32_t llama_moe_cache::clamp_ubatch_tokens(int32_t n_tokens) const { return pimpl->clamp_ubatch_tokens(n_tokens); }
ggml_tensor * llama_moe_cache::get_stream_experts(int32_t il, const ggml_tensor * t, int64_t n_tokens) const { return pimpl->get_stream_experts(il, t, n_tokens); }
ggml_tensor * llama_moe_cache::get_tile_slot_map(int32_t il, int32_t tile_idx, int64_t n_tokens, int64_t n_expert_used) const { return pimpl->get_tile_slot_map(il, tile_idx, n_tokens, n_expert_used); }
ggml_tensor * llama_moe_cache::get_stream_tile_experts(int32_t il, int32_t tile_idx, const ggml_tensor * t, int64_t n_tokens) const { return pimpl->get_stream_tile_experts(il, tile_idx, t, n_tokens); }
void llama_moe_cache::mark_layer_stream_mode(int32_t il, bool streaming) { pimpl->mark_layer_stream_mode(il, streaming); }
int32_t llama_moe_cache::prefill_chunk_size() const { return pimpl->prefill_chunk_size(); }
ggml_tensor * llama_moe_cache::get_router_bias(int32_t il, int64_t n_tokens) const { return pimpl->get_router_bias(il, n_tokens); }
bool llama_moe_cache::copy(ggml_backend * backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph,
        ggml_backend_sched_copy_phase phase) { return pimpl->copy(backend, src, dst, graph, phase); }
size_t llama_moe_cache::copy_expert_range(ggml_backend * backend, const ggml_tensor * src, ggml_tensor * dst,
        int32_t first_expert, size_t max_experts, int64_t n_tokens) {
    return pimpl->copy_expert_range(backend, src, dst, first_expert, max_experts, n_tokens);
}
int64_t llama_moe_cache::copy_expert_range_min_tokens() const {
    return llama_moe_cache_policy_detail::state::max_batch + 1;
}
std::map<ggml_backend_buffer_type *, size_t> llama_moe_cache::memory_breakdown() const { return pimpl->memory_breakdown(); }
