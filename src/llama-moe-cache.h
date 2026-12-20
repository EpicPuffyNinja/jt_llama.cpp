#pragma once

#include "ggml-backend.h"
#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llama_context;
struct ggml_context;
struct ggml_tensor;
struct ggml_cgraph;
struct ggml_backend;
struct ggml_backend_buffer_type;

namespace llama_moe_cache_graph_detail {

struct lookup_result {
    ggml_tensor * cache_ids = nullptr;
    ggml_tensor * cached_up_gate = nullptr;
    ggml_tensor * cached_up = nullptr;
    ggml_tensor * cached_gate = nullptr;
    ggml_tensor * cached_down = nullptr;
    ggml_tensor * share_gpu_ids = nullptr;
    ggml_tensor * share_cpu_ids = nullptr;
    ggml_tensor * share_gpu_bias_ids = nullptr;
    ggml_tensor * share_cpu_bias_ids = nullptr;
    bool share_ids_ready = false;
    int32_t prefill_tiles = 0;
    // The cached GPU experts of this share-split layer may run concurrently with the CPU experts
    // (whenever the share ids are ready).
    bool overlap = false;
    // Direct ids: the GPU map lookup opens the cached-expert split itself (no separate lookup
    // splits) and the CPU map lookup runs on the CPU inside the CPU expert split. Only with overlap and
    // without expert biases; the bias ids are then placeholders and must not be used.
    bool direct = false;
};

lookup_result lookup(
        ggml_context * ctx, llama_context & lctx,
        const std::function<void(ggml_tensor *, const char *, int)> & cb, int il,
        int64_t n_tokens, int64_t n_expert_used, ggml_tensor * selected_experts,
        ggml_tensor * up_gate_exps, ggml_tensor * up_exps, ggml_tensor * gate_exps,
        ggml_tensor * down_exps, bool allow_direct = false);

struct placement {
    ggml_backend_sched_t sched;
    std::vector<ggml_tensor *> gpu_ops;
    std::vector<ggml_tensor *> cpu_ops;

    explicit placement(ggml_backend_sched_t sched);

    bool force_op(ggml_backend_t backend, ggml_tensor * op, std::vector<ggml_tensor *> & ops);
    bool supports_all(ggml_backend_t gpu_backend, ggml_backend_t cpu_backend) const;
};

} // namespace llama_moe_cache_graph_detail

class llama_moe_cache {
public:
    struct cpu_share_maps {
        ggml_tensor * gpu = nullptr;
        ggml_tensor * cpu = nullptr;
        ggml_tensor * gpu_bias = nullptr;
        ggml_tensor * cpu_bias = nullptr;
    };

    llama_moe_cache(const llama_model & model,
            const std::vector<ggml_backend *> & backends,
            const std::vector<ggml_backend_buffer_type *> & bufts,
            size_t size,
            enum llama_moe_cache_policy policy,
            float cpu_share);
    ~llama_moe_cache();

    ggml_backend * backend(int32_t il) const;
    bool requires_token_geometry_maps() const;
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const;
    cpu_share_maps get_cpu_share_maps(int32_t il, int64_t n_tokens, int64_t n_expert_used) const;
    void begin_compute(bool track_single_token_decode);
    void set_spec_verify(bool active);
    void set_lazy_exact_replay(bool active, int32_t tok_begin = 0, int32_t tok_end = INT32_MAX);
    void set_lazy_exact_replay_rd(int32_t rd_override);
    size_t prefetch_lazy_exact_experts(int32_t tok_begin, int32_t tok_end);
    void set_router_weights(int32_t il, ggml_tensor * weights);
    bool get_last_drop_stats(llama_lazy_exact_drop_stats * out) const;
    bool lookahead_enabled() const;
    bool lookahead_graph_active() const;
    bool can_lookahead(int32_t il, int32_t next_il) const;
    int32_t lookahead_topk(int32_t n_expert_used) const;
    void set_lookahead(int32_t il, ggml_tensor * la_scores, int32_t n_expert_la);
    void clear_lookahead();
    void periodic_tg_token_complete();
    ggml_tensor * get_experts(const ggml_tensor * tensor) const;
    // streaming prefill hooks
    bool prefill_stream_eligible(int32_t il, int64_t n_tokens) const;
    int32_t prefill_stream_tiles(int32_t il, int64_t n_tokens) const;
    int32_t clamp_ubatch_tokens(int32_t n_tokens) const;
    ggml_tensor * get_stream_experts(int32_t il, const ggml_tensor * tensor, int64_t n_tokens) const;
    ggml_tensor * get_tile_slot_map(int32_t il, int32_t tile_idx, int64_t n_tokens, int64_t n_expert_used) const;
    ggml_tensor * get_stream_tile_experts(int32_t il, int32_t tile_idx, const ggml_tensor * tensor, int64_t n_tokens) const;
    void mark_layer_stream_mode(int32_t il, bool streaming);
    int32_t prefill_chunk_size() const;
    // optional cache-biased router nudge (default off)
    ggml_tensor * get_router_bias(int32_t il, int64_t n_tokens) const;
    bool copy(ggml_backend * backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph,
            ggml_backend_sched_copy_phase phase);
    size_t copy_expert_range(ggml_backend * backend, const ggml_tensor * src, ggml_tensor * dst,
            int32_t first_expert, size_t max_experts, int64_t n_tokens);
    int64_t copy_expert_range_min_tokens() const;
    std::map<ggml_backend_buffer_type *, size_t> memory_breakdown() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
