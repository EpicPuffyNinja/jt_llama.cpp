#pragma once

#include "ggml-backend.h"

#include <cstdint>
#include <string>
#include <vector>

struct llama_model;

// Lightweight ceiling-only GPU clock controller (NVIDIA NVML via dlopen, or
// Linux amdgpu sysfs multi-state DPM bitmasks; zero extra link deps).
// Caps clocks on decode (and optionally prefill) while preserving hardware
// sleep states, and restores auto clocks on teardown.
class llama_nvml_dvfs {
public:
    enum regime : uint8_t {
        REGIME_UNSET          = 0,
        REGIME_PREFILL_AUTO   = 1,
        REGIME_DECODE_VRAM    = 2,
        REGIME_DECODE_OFFLOAD = 3,
        REGIME_PREFILL_CAP    = 4,
    };

    enum backend_kind : uint8_t {
        BACKEND_NONE      = 0,
        BACKEND_NVML      = 1,
        BACKEND_AMD_SYSFS = 2,
    };

    llama_nvml_dvfs();
    ~llama_nvml_dvfs();

    llama_nvml_dvfs(const llama_nvml_dvfs &) = delete;
    llama_nvml_dvfs & operator=(const llama_nvml_dvfs &) = delete;

    void init(const llama_model & model,
              const std::vector<ggml_backend_t> & backends,
              bool has_moe_cache);

    // only writes clocks when the regime actually changes
    void on_decode_begin(int32_t n_tokens, ggml_backend_sched_t sched, bool is_spec_verify = false);

    // idempotent, also called from dtor
    void restore();

    bool is_enabled() const { return enabled_; }
    bool has_cpu_moe() const { return has_cpu_moe_; }
    int32_t n_cpu_moe_layers() const { return n_cpu_moe_layers_; }
    regime current_regime() const { return regime_; }

private:
    bool         enabled_          = false;
    bool         debug_            = false;
    bool         has_cpu_moe_      = false;
    bool         holds_lock_       = false;
    backend_kind backend_          = BACKEND_NONE;
    int32_t      n_cpu_moe_layers_ = 0;
    uint32_t     gpu_index_        = 0;
    uint32_t     min_mhz_          = 300;
    uint32_t     vram_cap_mhz_     = 2100;
    uint32_t     offload_cap_mhz_  = 900;
    uint32_t     prefill_cap_mhz_  = 0; // 0 = auto, >0 = ceiling-only prefill cap
    uint32_t     applied_cap_mhz_  = 0;
    regime       regime_           = REGIME_UNSET;
    void *       device_           = nullptr; // opaque nvmlDevice_t
    std::string  amd_dev_path_;
    std::string  amd_vram_sclk_;
    std::string  amd_vram_mclk_;
    std::string  amd_offload_sclk_;
    std::string  amd_offload_mclk_;
    std::string  amd_prefill_sclk_;
    std::string  amd_prefill_mclk_;
    bool         amd_applied_manual_ = false;
    uint64_t     n_transitions_    = 0;
    int64_t      total_switch_us_  = 0;
};
