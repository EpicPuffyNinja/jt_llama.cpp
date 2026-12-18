#pragma once

#include "ggml-backend.h"

#include <cstdint>
#include <vector>

struct llama_model;

// Lightweight NVML ceiling-only GPU clock controller (loaded via dlopen, no link dep).
// Caps SM clocks on decode (and optionally prefill) without ever touching mem clocks,
// and restores auto clocks on teardown.
class llama_nvml_dvfs {
public:
    enum regime : uint8_t {
        REGIME_UNSET          = 0,
        REGIME_PREFILL_AUTO   = 1,
        REGIME_DECODE_VRAM    = 2,
        REGIME_DECODE_OFFLOAD = 3,
        REGIME_PREFILL_CAP    = 4,
    };

    llama_nvml_dvfs();
    ~llama_nvml_dvfs();

    llama_nvml_dvfs(const llama_nvml_dvfs &) = delete;
    llama_nvml_dvfs & operator=(const llama_nvml_dvfs &) = delete;

    void init(const llama_model & model,
              const std::vector<ggml_backend_t> & backends,
              bool has_moe_cache);

    // only calls into NVML when the regime actually changes
    void on_decode_begin(int32_t n_tokens, ggml_backend_sched_t sched, bool is_spec_verify = false);

    // idempotent, also called from dtor
    void restore();

    bool is_enabled() const { return enabled_; }
    bool has_cpu_moe() const { return has_cpu_moe_; }
    int32_t n_cpu_moe_layers() const { return n_cpu_moe_layers_; }
    regime current_regime() const { return regime_; }

private:
    bool     enabled_         = false;
    bool     debug_           = false;
    bool     has_cpu_moe_     = false;
    bool     holds_lock_      = false;
    int32_t  n_cpu_moe_layers_ = 0;
    uint32_t gpu_index_       = 0;
    uint32_t min_mhz_         = 300;
    uint32_t vram_cap_mhz_    = 2100;
    uint32_t offload_cap_mhz_ = 900;
    uint32_t prefill_cap_mhz_ = 0; // 0 = auto, >0 = ceiling-only prefill cap
    uint32_t applied_cap_mhz_ = 0;
    regime   regime_          = REGIME_UNSET;
    void *   device_          = nullptr; // opaque nvmlDevice_t
    uint64_t n_transitions_   = 0;
    int64_t  total_switch_us_ = 0;
};
