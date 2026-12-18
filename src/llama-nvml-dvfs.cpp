#include "llama-nvml-dvfs.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "ggml.h"

#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>

#if defined(__linux__) || defined(__unix__)
#include <dlfcn.h>
#define LLAMA_NVML_DVFS_POSIX 1
#else
#define LLAMA_NVML_DVFS_POSIX 0
#endif

namespace {

#if LLAMA_NVML_DVFS_POSIX

using nvml_return_t = int;
using nvml_device_t = void *;

constexpr nvml_return_t LLAMA_NVML_SUCCESS             = 0;
constexpr nvml_return_t LLAMA_NVML_ERROR_NO_PERMISSION = 4;

using fn_nvmlInit_t                       = nvml_return_t (*)(void);
using fn_nvmlShutdown_t                   = nvml_return_t (*)(void);
using fn_nvmlDeviceGetHandleByIndex_t     = nvml_return_t (*)(unsigned int, nvml_device_t *);
using fn_nvmlDeviceGetHandleByUUID_t      = nvml_return_t (*)(const char *, nvml_device_t *);
using fn_nvmlDeviceSetGpuLockedClocks_t   = nvml_return_t (*)(nvml_device_t, unsigned int, unsigned int);
using fn_nvmlDeviceResetGpuLockedClocks_t = nvml_return_t (*)(nvml_device_t);
using fn_nvmlErrorString_t                = const char *  (*)(nvml_return_t);

template <typename Fn>
static bool load_sym(void * handle, const char * name, Fn & out) {
    void * sym = dlsym(handle, name);
    if (!sym) {
        return false;
    }
    static_assert(sizeof(Fn) == sizeof(void *), "function pointer size mismatch");
    std::memcpy(&out, &sym, sizeof(Fn));
    return true;
}

struct nvml_runtime {
    std::mutex mu;
    bool attempted = false;
    bool ready     = false;
    bool atexit_registered = false;
    void * lib     = nullptr;

    fn_nvmlInit_t                       init_fn         = nullptr;
    fn_nvmlShutdown_t                   shutdown_fn     = nullptr;
    fn_nvmlDeviceGetHandleByIndex_t     get_by_index_fn = nullptr;
    fn_nvmlDeviceGetHandleByUUID_t      get_by_uuid_fn  = nullptr;
    fn_nvmlDeviceSetGpuLockedClocks_t   set_locked_fn   = nullptr;
    fn_nvmlDeviceResetGpuLockedClocks_t reset_locked_fn = nullptr;
    fn_nvmlErrorString_t                error_string_fn = nullptr;

    // refcount + cached cap per device so draft + target contexts don't spam NVML or clobber each other on exit
    struct dev_state {
        int      lock_refcount    = 0;
        int      offload_contexts = 0;
        bool     is_locked        = false;
        uint32_t locked_min_mhz   = 0;
        uint32_t locked_cap_mhz   = 0;
    };
    std::unordered_map<nvml_device_t, dev_state> states;

    static nvml_runtime & instance() {
        static nvml_runtime rt;
        return rt;
    }

    static void on_process_exit() {
        auto & rt = instance();
        std::lock_guard<std::mutex> lock(rt.mu);
        if (!rt.ready) {
            return;
        }
        for (const auto & kv : rt.states) {
            if ((kv.second.lock_refcount > 0 || kv.second.is_locked) && kv.first != nullptr && rt.reset_locked_fn != nullptr) {
                rt.reset_locked_fn(kv.first);
            }
        }
        rt.states.clear();
        if (rt.shutdown_fn != nullptr) {
            rt.shutdown_fn();
        }
        rt.ready = false;
    }

    bool ensure_loaded() {
        std::lock_guard<std::mutex> lock(mu);
        if (attempted) {
            return ready;
        }
        attempted = true;

        lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) {
            lib = dlopen("libnvidia-ml.so", RTLD_LAZY | RTLD_LOCAL);
        }
        if (!lib) {
            return false;
        }

        const bool has_init =
            load_sym(lib, "nvmlInit_v2", init_fn) ||
            load_sym(lib, "nvmlInit", init_fn);
        const bool has_shutdown = load_sym(lib, "nvmlShutdown", shutdown_fn);
        const bool has_get_idx =
            load_sym(lib, "nvmlDeviceGetHandleByIndex_v2", get_by_index_fn) ||
            load_sym(lib, "nvmlDeviceGetHandleByIndex", get_by_index_fn);
        load_sym(lib, "nvmlDeviceGetHandleByUUID", get_by_uuid_fn);
        const bool has_set = load_sym(lib, "nvmlDeviceSetGpuLockedClocks", set_locked_fn);
        const bool has_rst = load_sym(lib, "nvmlDeviceResetGpuLockedClocks", reset_locked_fn);
        load_sym(lib, "nvmlErrorString", error_string_fn);

        if (!has_init || !has_shutdown || !has_get_idx || !has_set || !has_rst) {
            dlclose(lib);
            lib = nullptr;
            return false;
        }

        if (init_fn() != LLAMA_NVML_SUCCESS) {
            dlclose(lib);
            lib = nullptr;
            return false;
        }

        if (!atexit_registered) {
            std::atexit(on_process_exit);
            atexit_registered = true;
        }
        ready = true;
        return true;
    }

    const char * err_str(nvml_return_t rc) const {
        if (error_string_fn) {
            return error_string_fn(rc);
        }
        return "unknown NVML error";
    }

    bool resolve_device(uint32_t cuda_idx, nvml_device_t & out_dev, uint32_t & out_phys_idx) {
        std::lock_guard<std::mutex> lock(mu);
        if (!ready) {
            return false;
        }

        out_phys_idx = cuda_idx;
        const char * vis = std::getenv("CUDA_VISIBLE_DEVICES");
        if (vis != nullptr && vis[0] != '\0') {
            // Map logical CUDA index through comma-separated CUDA_VISIBLE_DEVICES entries
            std::string s(vis);
            uint32_t cur = 0;
            size_t pos = 0;
            while (pos <= s.size()) {
                size_t comma = s.find(',', pos);
                std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
                if (cur == cuda_idx) {
                    if (!tok.empty()) {
                        if (tok.rfind("GPU-", 0) == 0 && get_by_uuid_fn != nullptr) {
                            if (get_by_uuid_fn(tok.c_str(), &out_dev) == LLAMA_NVML_SUCCESS) {
                                return true;
                            }
                            return false;
                        }
                        char * endptr = nullptr;
                        unsigned long parsed = std::strtoul(tok.c_str(), &endptr, 10);
                        if (endptr != tok.c_str() && *endptr == '\0') {
                            out_phys_idx = static_cast<uint32_t>(parsed);
                        }
                    }
                    break;
                }
                if (comma == std::string::npos) {
                    break;
                }
                pos = comma + 1;
                ++cur;
            }
        }

        return get_by_index_fn(out_phys_idx, &out_dev) == LLAMA_NVML_SUCCESS;
    }

    void register_context(nvml_device_t dev, bool has_cpu_moe) {
        std::lock_guard<std::mutex> lock(mu);
        if (dev && has_cpu_moe) {
            states[dev].offload_contexts += 1;
        }
    }

    void unregister_context(nvml_device_t dev, bool has_cpu_moe) {
        std::lock_guard<std::mutex> lock(mu);
        if (dev && has_cpu_moe) {
            auto it = states.find(dev);
            if (it != states.end() && it->second.offload_contexts > 0) {
                it->second.offload_contexts -= 1;
            }
        }
    }

    bool device_has_offload_context(nvml_device_t dev) {
        std::lock_guard<std::mutex> lock(mu);
        auto it = states.find(dev);
        return it != states.end() && it->second.offload_contexts > 0;
    }

    nvml_return_t set_ceiling(nvml_device_t dev, uint32_t min_mhz, uint32_t cap_mhz, bool & holds_lock, bool & skipped_noop) {
        std::lock_guard<std::mutex> lock(mu);
        skipped_noop = false;
        if (!ready || !dev) {
            return -1;
        }
        auto & st = states[dev];
        if (st.is_locked && st.locked_min_mhz == min_mhz && st.locked_cap_mhz == cap_mhz) {
            if (!holds_lock) {
                st.lock_refcount += 1;
                holds_lock = true;
            }
            skipped_noop = true;
            return LLAMA_NVML_SUCCESS;
        }
        nvml_return_t rc = set_locked_fn(dev, min_mhz, cap_mhz);
        if (rc == LLAMA_NVML_SUCCESS) {
            st.is_locked = true;
            st.locked_min_mhz = min_mhz;
            st.locked_cap_mhz = cap_mhz;
            if (!holds_lock) {
                st.lock_refcount += 1;
                holds_lock = true;
            }
        }
        return rc;
    }

    nvml_return_t reset_auto(nvml_device_t dev, bool & holds_lock, bool force_reset, bool & skipped_noop) {
        std::lock_guard<std::mutex> lock(mu);
        skipped_noop = false;
        if (!ready || !dev) {
            holds_lock = false;
            return -1;
        }
        auto & st = states[dev];
        if (holds_lock) {
            if (st.lock_refcount > 0) {
                st.lock_refcount -= 1;
            }
            holds_lock = false;
        }
        if (!force_reset && st.lock_refcount > 0) {
            skipped_noop = true;
            return LLAMA_NVML_SUCCESS;
        }
        if (!st.is_locked && !force_reset) {
            skipped_noop = true;
            return LLAMA_NVML_SUCCESS;
        }
        nvml_return_t rc = reset_locked_fn(dev);
        if (rc == LLAMA_NVML_SUCCESS) {
            st.is_locked = false;
            st.locked_min_mhz = 0;
            st.locked_cap_mhz = 0;
        }
        return rc;
    }
};

#endif // LLAMA_NVML_DVFS_POSIX

static bool parse_env_bool(const char * name, bool default_val) {
    const char * val = std::getenv(name);
    if (!val || val[0] == '\0') {
        return default_val;
    }
    if (std::strcmp(val, "0") == 0 ||
        std::strcmp(val, "false") == 0 || std::strcmp(val, "FALSE") == 0 ||
        std::strcmp(val, "off") == 0   || std::strcmp(val, "OFF") == 0 ||
        std::strcmp(val, "no") == 0    || std::strcmp(val, "NO") == 0) {
        return false;
    }
    return true;
}

static uint32_t parse_env_u32(const char * name, uint32_t default_val) {
    const char * val = std::getenv(name);
    if (!val || val[0] == '\0') {
        return default_val;
    }
    char * endptr = nullptr;
    unsigned long parsed = std::strtoul(val, &endptr, 10);
    if (endptr == val || *endptr != '\0' || parsed == 0 || parsed > 10000) {
        return default_val;
    }
    return static_cast<uint32_t>(parsed);
}

static uint32_t parse_env_u32_allow_zero(const char * name, uint32_t default_val) {
    const char * val = std::getenv(name);
    if (!val || val[0] == '\0') {
        return default_val;
    }
    char * endptr = nullptr;
    unsigned long parsed = std::strtoul(val, &endptr, 10);
    if (endptr == val || *endptr != '\0' || parsed > 10000) {
        return default_val;
    }
    return static_cast<uint32_t>(parsed);
}

static bool tensor_is_on_host(const ggml_tensor * t) {
    return t != nullptr && t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer);
}

static bool split_tensor_has_host(const llama_split_tensor & st) {
    for (const ggml_tensor * t : st.tensor_splits) {
        if (tensor_is_on_host(t)) {
            return true;
        }
    }
    return false;
}

static const char * regime_name(llama_nvml_dvfs::regime r) {
    switch (r) {
        case llama_nvml_dvfs::REGIME_PREFILL_AUTO:   return "PREFILL_AUTO";
        case llama_nvml_dvfs::REGIME_PREFILL_CAP:    return "PREFILL_CAP";
        case llama_nvml_dvfs::REGIME_DECODE_VRAM:    return "DECODE_VRAM";
        case llama_nvml_dvfs::REGIME_DECODE_OFFLOAD: return "DECODE_OFFLOAD";
        default:                                     return "UNSET";
    }
}

} // namespace

llama_nvml_dvfs::llama_nvml_dvfs() = default;

llama_nvml_dvfs::~llama_nvml_dvfs() {
    restore();
}

void llama_nvml_dvfs::init(
        const llama_model & model,
        const std::vector<ggml_backend_t> & backends,
        bool has_moe_cache) {
#if !LLAMA_NVML_DVFS_POSIX
    (void) model;
    (void) backends;
    (void) has_moe_cache;
    return;
#else
    if (!parse_env_bool("JT_DVFS", true)) {
        enabled_ = false;
        return;
    }

    debug_           = parse_env_bool("JT_DVFS_DEBUG", false);
    min_mhz_         = parse_env_u32("JT_DVFS_MIN_MHZ", 300);
    vram_cap_mhz_    = parse_env_u32_allow_zero("JT_DVFS_VRAM_CAP_MHZ", 2100);
    const char * env_offload_cap = std::getenv("JT_DVFS_OFFLOAD_CAP_MHZ");
    const bool   has_explicit_offload_cap = (env_offload_cap != nullptr && env_offload_cap[0] != '\0');
    const bool   jt_auto = parse_env_bool("JT_AUTO", false);
    offload_cap_mhz_ = parse_env_u32_allow_zero("JT_DVFS_OFFLOAD_CAP_MHZ", 900);
    prefill_cap_mhz_ = parse_env_u32_allow_zero("JT_DVFS_PREFILL_CAP_MHZ", 0);

    if (vram_cap_mhz_ > 0 && vram_cap_mhz_ < min_mhz_)       { vram_cap_mhz_ = min_mhz_; }
    if (offload_cap_mhz_ > 0 && offload_cap_mhz_ < min_mhz_) { offload_cap_mhz_ = min_mhz_; }
    if (prefill_cap_mhz_ > 0 && prefill_cap_mhz_ < min_mhz_) { prefill_cap_mhz_ = min_mhz_; }

    // bail if no cuda backend is bound here
    bool has_cuda_backend = false;
    for (ggml_backend_t b : backends) {
        if (b != nullptr) {
            const char * bname = ggml_backend_name(b);
            if (bname != nullptr && std::strncmp(bname, "CUDA", 4) == 0) {
                has_cuda_backend = true;
                break;
            }
        }
    }
    if (!has_cuda_backend) {
        return;
    }

    // scan for offloaded MoE experts and estimate average expert size for auto clock cap selection
    int32_t cpu_moe_layers = 0;
    double  sum_expert_bytes = 0.0;
    int32_t n_expert_layers_sized = 0;
    for (const auto & layer : model.layers) {
        const bool host_moe =
            tensor_is_on_host(layer.ffn_gate_exps)    ||
            tensor_is_on_host(layer.ffn_up_exps)      ||
            tensor_is_on_host(layer.ffn_down_exps)    ||
            tensor_is_on_host(layer.ffn_up_gate_exps) ||
            split_tensor_has_host(layer.split_ffn_gate_exps) ||
            split_tensor_has_host(layer.split_ffn_up_exps)   ||
            split_tensor_has_host(layer.split_ffn_down_exps) ||
            split_tensor_has_host(layer.split_ffn_up_gate_exps);
        if (host_moe) {
            ++cpu_moe_layers;
            size_t l_exp_bytes = 0;
            if (tensor_is_on_host(layer.ffn_up_gate_exps)) l_exp_bytes += layer.ffn_up_gate_exps->nb[2];
            else {
                if (tensor_is_on_host(layer.ffn_gate_exps)) l_exp_bytes += layer.ffn_gate_exps->nb[2];
                if (tensor_is_on_host(layer.ffn_up_exps))   l_exp_bytes += layer.ffn_up_exps->nb[2];
            }
            if (tensor_is_on_host(layer.ffn_down_exps)) l_exp_bytes += layer.ffn_down_exps->nb[2];
            if (l_exp_bytes > 0) {
                sum_expert_bytes += (double) l_exp_bytes;
                ++n_expert_layers_sized;
            }
        }
    }
    n_cpu_moe_layers_ = cpu_moe_layers;
    has_cpu_moe_      = (cpu_moe_layers > 0) || has_moe_cache;

    if (jt_auto && !has_explicit_offload_cap && has_cpu_moe_) {
        const double avg_expert_mib = n_expert_layers_sized > 0
            ? (sum_expert_bytes / (double) n_expert_layers_sized) / 1048576.0
            : 0.0;
        // small cached experts stay near 2100 MHz; heavier >=2 MiB experts or static overlap cap at 1800 MHz
        offload_cap_mhz_ = (has_moe_cache && avg_expert_mib > 0.0 && avg_expert_mib < 2.0) ? 2100 : 1800;
        if (offload_cap_mhz_ < min_mhz_) { offload_cap_mhz_ = min_mhz_; }
    }

    auto & rt = nvml_runtime::instance();
    if (!rt.ensure_loaded()) {
        LLAMA_LOG_DEBUG("%s: libnvidia-ml.so.1 unavailable; in-graph NVML DVFS disabled\n", __func__);
        return;
    }

    const int main_gpu_id = (model.main_gpu >= 0 && model.main_gpu < (int) model.devices.size())
        ? model.devices[model.main_gpu]
        : (model.main_gpu >= 0 ? model.main_gpu : 0);

    nvml_device_t dev = nullptr;
    uint32_t phys_idx = 0;
    if (!rt.resolve_device(static_cast<uint32_t>(main_gpu_id), dev, phys_idx)) {
        LLAMA_LOG_WARN("%s: failed to resolve NVML handle for GPU %d; DVFS disabled\n", __func__, main_gpu_id);
        return;
    }

    device_    = dev;
    gpu_index_ = phys_idx;
    enabled_   = true;
    regime_    = REGIME_UNSET;
    rt.register_context(device_, has_cpu_moe_);

    LLAMA_LOG_INFO("jt_nvml_dvfs: ready on GPU %u (cpu_moe_layers=%d/%zu, range=[%u, %u/%u] MHz, prefill_cap=%u MHz)\n",
            gpu_index_, n_cpu_moe_layers_, model.layers.size(),
            min_mhz_, vram_cap_mhz_, offload_cap_mhz_, prefill_cap_mhz_);
    if (debug_) {
        std::fprintf(stderr,
                "[jt_nvml_dvfs] init gpu=%u cpu_moe_layers=%d/%zu min=%u vram_cap=%u offload_cap=%u prefill_cap=%u\n",
                gpu_index_, n_cpu_moe_layers_, model.layers.size(),
                min_mhz_, vram_cap_mhz_, offload_cap_mhz_, prefill_cap_mhz_);
    }
#endif
}

void llama_nvml_dvfs::on_decode_begin(int32_t n_tokens, ggml_backend_sched_t sched, bool is_spec_verify) {
#if !LLAMA_NVML_DVFS_POSIX
    (void) n_tokens;
    (void) sched;
    (void) is_spec_verify;
    return;
#else
    if (!enabled_) {
        return;
    }

    auto & rt = nvml_runtime::instance();
    // if an offloaded target is sharing this GPU (e.g. draft + target), stick to the offload cap instead of ping-ponging
    const bool use_offload_cap = has_cpu_moe_ || rt.device_has_offload_context(device_);
    // spec verify batches (n=2..16) are decode, not prefill
    const bool is_prefill = (n_tokens > 1) && !is_spec_verify;
    const regime target = is_prefill
        ? (prefill_cap_mhz_ > 0 ? REGIME_PREFILL_CAP : REGIME_PREFILL_AUTO)
        : (use_offload_cap ? REGIME_DECODE_OFFLOAD : REGIME_DECODE_VRAM);

    if (regime_ == target) {
        return;
    }

    const uint32_t target_cap = is_prefill
        ? prefill_cap_mhz_
        : ((target == REGIME_DECODE_OFFLOAD) ? offload_cap_mhz_ : vram_cap_mhz_);

    // drain in-flight kernels before stepping clocks down so we don't throttle active higher-clock work
    const bool stepping_down = (regime_ != REGIME_UNSET) &&
        (target_cap > 0) && (applied_cap_mhz_ == 0 || target_cap < applied_cap_mhz_);
    if (stepping_down && sched != nullptr) {
        ggml_backend_sched_synchronize(sched);
    }

    const int64_t t0 = ggml_time_us();
    nvml_return_t rc = LLAMA_NVML_SUCCESS;
    const uint32_t applied_cap = target_cap;
    bool skipped_noop = false;

    if (target_cap == 0) {
        rc = rt.reset_auto(device_, holds_lock_, /*force_reset=*/true, skipped_noop);
    } else {
        rc = rt.set_ceiling(device_, min_mhz_, applied_cap, holds_lock_, skipped_noop);
    }
    const int64_t dt_us = ggml_time_us() - t0;

    if (rc != LLAMA_NVML_SUCCESS) {
        if (rc == LLAMA_NVML_ERROR_NO_PERMISSION) {
            LLAMA_LOG_WARN("jt_nvml_dvfs: NVML_ERROR_NO_PERMISSION on GPU %u; run with CAP_SYS_ADMIN/sudo for in-graph clock clamping (disabling hook)\n",
                    gpu_index_);
            if (debug_) {
                std::fprintf(stderr, "[jt_nvml_dvfs] disabled: NVML_ERROR_NO_PERMISSION (gpu=%u)\n", gpu_index_);
            }
        } else {
            LLAMA_LOG_WARN("jt_nvml_dvfs: NVML clock transition to %s failed on GPU %u: %s (rc=%d)\n",
                    regime_name(target), gpu_index_, rt.err_str(rc), rc);
            if (debug_) {
                std::fprintf(stderr, "[jt_nvml_dvfs] failed target=%s rc=%d (%s)\n",
                        regime_name(target), rc, rt.err_str(rc));
            }
        }
        enabled_ = false;
        return;
    }

    const regime prev = regime_;
    regime_ = target;
    applied_cap_mhz_ = applied_cap;
    if (!skipped_noop) {
        ++n_transitions_;
        total_switch_us_ += dt_us;
    }

    if (debug_ && !skipped_noop) {
        if (applied_cap == 0) {
            std::fprintf(stderr,
                    "[jt_nvml_dvfs] %s -> %s (n_tokens=%d, auto clocks, switch=%lld us)\n",
                    regime_name(prev), regime_name(target), n_tokens, static_cast<long long>(dt_us));
        } else {
            std::fprintf(stderr,
                    "[jt_nvml_dvfs] %s -> %s (n_tokens=%d, verify=%d, ceiling=[%u,%u] MHz, switch=%lld us)\n",
                    regime_name(prev), regime_name(target), n_tokens, is_spec_verify ? 1 : 0, min_mhz_, applied_cap,
                    static_cast<long long>(dt_us));
        }
    }
#endif
}

void llama_nvml_dvfs::restore() {
#if LLAMA_NVML_DVFS_POSIX
    if (device_ == nullptr) {
        return;
    }

    auto & rt = nvml_runtime::instance();
    rt.unregister_context(device_, has_cpu_moe_);
    const bool had_lock = holds_lock_;
    if (had_lock) {
        bool skipped_noop = false;
        const int64_t t0 = ggml_time_us();
        const nvml_return_t rc = rt.reset_auto(device_, holds_lock_, /*force_reset=*/false, skipped_noop);
        const int64_t dt_us = ggml_time_us() - t0;
        if (debug_) {
            std::fprintf(stderr,
                    "[jt_nvml_dvfs] restore gpu=%u rc=%d transitions=%llu total_switch_us=%lld restore_us=%lld\n",
                    gpu_index_, rc, static_cast<unsigned long long>(n_transitions_),
                    static_cast<long long>(total_switch_us_), static_cast<long long>(dt_us));
        }
    } else if (debug_ && n_transitions_ > 0) {
        std::fprintf(stderr,
                "[jt_nvml_dvfs] teardown gpu=%u (already auto) transitions=%llu total_switch_us=%lld\n",
                gpu_index_, static_cast<unsigned long long>(n_transitions_),
                static_cast<long long>(total_switch_us_));
    }

    enabled_ = false;
    regime_  = REGIME_UNSET;
    applied_cap_mhz_ = 0;
    device_  = nullptr;
#endif
}
