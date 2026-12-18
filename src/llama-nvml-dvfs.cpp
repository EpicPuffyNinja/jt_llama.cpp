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
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>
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

// Linux amdgpu sysfs multi-state ceiling-only DPM controller (zero external deps).
// Keeps state 0 (sleep/min) enabled in bitmasks so hardware deep sleep stays active.
struct amd_sysfs_runtime {
    std::mutex mu;
    bool atexit_registered = false;

    struct dev_state {
        int         lock_refcount    = 0;
        int         offload_contexts = 0;
        bool        is_manual        = false;
        std::string applied_sclk;
        std::string applied_mclk;
    };
    std::unordered_map<std::string, dev_state> states;

    static amd_sysfs_runtime & instance() {
        static amd_sysfs_runtime rt;
        return rt;
    }

    static bool write_sysfs(const std::string & path, const std::string & val) {
        const int fd = ::open(path.c_str(), O_WRONLY);
        if (fd < 0) {
            return false;
        }
        std::string payload = val;
        if (payload.empty() || payload.back() != '\n') {
            payload.push_back('\n');
        }
        const ssize_t n = ::write(fd, payload.data(), payload.size());
        ::close(fd);
        return n == static_cast<ssize_t>(payload.size());
    }

    static bool read_sysfs(const std::string & path, std::string & out) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            return false;
        }
        out.clear();
        char buf[512];
        for (;;) {
            const ssize_t n = ::read(fd, buf, sizeof(buf));
            if (n <= 0) {
                break;
            }
            out.append(buf, static_cast<size_t>(n));
        }
        ::close(fd);
        return !out.empty();
    }

    static int max_dpm_index(const std::string & path) {
        std::string text;
        if (!read_sysfs(path, text)) {
            return -1;
        }
        int max_idx = -1;
        size_t pos = 0;
        while (pos < text.size()) {
            size_t nl = text.find('\n', pos);
            if (nl == std::string::npos) {
                nl = text.size();
            }
            const size_t colon = text.find(':', pos);
            if (colon != std::string::npos && colon < nl) {
                const char * p = text.c_str() + pos;
                while (p < text.c_str() + colon && (*p == ' ' || *p == '\t')) {
                    ++p;
                }
                if (p < text.c_str() + colon && *p >= '0' && *p <= '9') {
                    char * endptr = nullptr;
                    long idx = std::strtol(p, &endptr, 10);
                    if (endptr == text.c_str() + colon && idx >= 0 && idx < 64) {
                        max_idx = std::max(max_idx, static_cast<int>(idx));
                    }
                }
            }
            pos = nl + 1;
        }
        return max_idx;
    }

    static std::string make_range_mask(int max_idx) {
        std::string s;
        for (int i = 0; i <= max_idx; ++i) {
            if (i > 0) {
                s.push_back(' ');
            }
            s += std::to_string(i);
        }
        return s;
    }

    static std::string find_card_dev_path(const char * explicit_card) {
        if (explicit_card != nullptr && explicit_card[0] != '\0') {
            std::string p = std::string("/sys/class/drm/") + explicit_card + "/device";
            if (::access((p + "/pp_dpm_sclk").c_str(), R_OK) == 0 &&
                ::access((p + "/pp_dpm_mclk").c_str(), R_OK) == 0 &&
                ::access((p + "/power_dpm_force_performance_level").c_str(), R_OK) == 0) {
                return p;
            }
            return {};
        }

        // pick discrete card with largest VRAM so CPU iGPUs are skipped
        DIR * dir = ::opendir("/sys/class/drm");
        if (!dir) {
            return {};
        }
        std::string best_path;
        uint64_t best_vram = 0;
        bool found = false;
        while (struct dirent * ent = ::readdir(dir)) {
            if (std::strncmp(ent->d_name, "card", 4) != 0) {
                continue;
            }
            // skip connector entries like card1-DP-1
            if (std::strchr(ent->d_name, '-') != nullptr) {
                continue;
            }
            std::string dev = std::string("/sys/class/drm/") + ent->d_name + "/device";
            if (::access((dev + "/pp_dpm_sclk").c_str(), R_OK) != 0 ||
                ::access((dev + "/pp_dpm_mclk").c_str(), R_OK) != 0 ||
                ::access((dev + "/power_dpm_force_performance_level").c_str(), R_OK) != 0) {
                continue;
            }
            uint64_t vram = 0;
            std::string vstr;
            if (read_sysfs(dev + "/mem_info_vram_total", vstr)) {
                vram = std::strtoull(vstr.c_str(), nullptr, 10);
            }
            if (!found || vram > best_vram) {
                best_vram = vram;
                best_path = dev;
                found = true;
            }
        }
        ::closedir(dir);
        return best_path;
    }

    static void on_process_exit() {
        auto & rt = instance();
        std::lock_guard<std::mutex> lock(rt.mu);
        for (const auto & kv : rt.states) {
            if (kv.second.lock_refcount > 0 || kv.second.is_manual) {
                write_sysfs(kv.first + "/power_dpm_force_performance_level", "auto");
            }
        }
        rt.states.clear();
    }

    void register_context(const std::string & dev_path, bool has_cpu_moe) {
        std::lock_guard<std::mutex> lock(mu);
        if (!atexit_registered) {
            std::atexit(on_process_exit);
            atexit_registered = true;
        }
        auto & st = states[dev_path];
        if (has_cpu_moe) {
            st.offload_contexts += 1;
        }
    }

    void unregister_context(const std::string & dev_path, bool has_cpu_moe) {
        std::lock_guard<std::mutex> lock(mu);
        if (has_cpu_moe) {
            auto it = states.find(dev_path);
            if (it != states.end() && it->second.offload_contexts > 0) {
                it->second.offload_contexts -= 1;
            }
        }
    }

    bool device_has_offload_context(const std::string & dev_path) {
        std::lock_guard<std::mutex> lock(mu);
        auto it = states.find(dev_path);
        return it != states.end() && it->second.offload_contexts > 0;
    }

    bool set_masks(const std::string & dev_path, const std::string & sclk, const std::string & mclk,
                   bool & holds_lock, bool & skipped_noop) {
        std::lock_guard<std::mutex> lock(mu);
        skipped_noop = false;
        auto & st = states[dev_path];
        if (st.is_manual && st.applied_sclk == sclk && st.applied_mclk == mclk) {
            if (!holds_lock) {
                st.lock_refcount += 1;
                holds_lock = true;
            }
            skipped_noop = true;
            return true;
        }
        if (!st.is_manual) {
            if (!write_sysfs(dev_path + "/power_dpm_force_performance_level", "manual")) {
                return false;
            }
        }
        if (!sclk.empty() && !write_sysfs(dev_path + "/pp_dpm_sclk", sclk)) {
            write_sysfs(dev_path + "/power_dpm_force_performance_level", "auto");
            st.is_manual = false;
            return false;
        }
        if (!mclk.empty() && !write_sysfs(dev_path + "/pp_dpm_mclk", mclk)) {
            write_sysfs(dev_path + "/power_dpm_force_performance_level", "auto");
            st.is_manual = false;
            return false;
        }
        st.is_manual = true;
        st.applied_sclk = sclk;
        st.applied_mclk = mclk;
        if (!holds_lock) {
            st.lock_refcount += 1;
            holds_lock = true;
        }
        return true;
    }

    bool reset_auto(const std::string & dev_path, bool & holds_lock, bool force_reset, bool & skipped_noop) {
        std::lock_guard<std::mutex> lock(mu);
        skipped_noop = false;
        auto & st = states[dev_path];
        if (holds_lock) {
            if (st.lock_refcount > 0) {
                st.lock_refcount -= 1;
            }
            holds_lock = false;
        }
        if (!force_reset && st.lock_refcount > 0) {
            skipped_noop = true;
            return true;
        }
        if (!st.is_manual && !force_reset) {
            skipped_noop = true;
            return true;
        }
        const bool ok = write_sysfs(dev_path + "/power_dpm_force_performance_level", "auto");
        if (ok) {
            st.is_manual = false;
            st.applied_sclk.clear();
            st.applied_mclk.clear();
        }
        return ok;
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

    // detect CUDA (NVML) or ROCm (amdgpu sysfs) backend
    bool has_cuda_backend = false;
    bool has_rocm_backend = false;
    for (ggml_backend_t b : backends) {
        if (b != nullptr) {
            const char * bname = ggml_backend_name(b);
            if (bname != nullptr) {
                if (std::strncmp(bname, "CUDA", 4) == 0) {
                    has_cuda_backend = true;
                    break;
                }
                if (std::strncmp(bname, "ROCm", 4) == 0) {
                    has_rocm_backend = true;
                }
            }
        }
    }
    if (!has_cuda_backend && !has_rocm_backend) {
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

    if (!has_cuda_backend && has_rocm_backend) {
        const char * env_card = std::getenv("JT_DVFS_AMD_CARD");
        const std::string dev_path = amd_sysfs_runtime::find_card_dev_path(env_card);
        if (dev_path.empty()) {
            LLAMA_LOG_DEBUG("%s: no amdgpu sysfs DPM device found; DVFS disabled\n", __func__);
            return;
        }
        const std::string dpm_path = dev_path + "/power_dpm_force_performance_level";
        if (::access(dpm_path.c_str(), W_OK) != 0) {
            LLAMA_LOG_DEBUG("%s: %s not writable; run with root/sysfs permissions for AMD in-graph DVFS\n",
                    __func__, dpm_path.c_str());
            if (debug_) {
                std::fprintf(stderr, "[jt_amd_dvfs] disabled: %s not writable\n", dpm_path.c_str());
            }
            return;
        }

        const int max_sclk = amd_sysfs_runtime::max_dpm_index(dev_path + "/pp_dpm_sclk");
        const int max_mclk = amd_sysfs_runtime::max_dpm_index(dev_path + "/pp_dpm_mclk");
        // Default multi-state ceiling-only masks preserve state 0 sleep while stripping top boost
        const std::string def_sclk = (max_sclk >= 2) ? amd_sysfs_runtime::make_range_mask(max_sclk - 1)
                                                     : (max_sclk >= 0 ? amd_sysfs_runtime::make_range_mask(max_sclk) : "");
        const std::string def_mclk = (max_mclk >= 3) ? amd_sysfs_runtime::make_range_mask(max_mclk - 1)
                                                     : (max_mclk >= 0 ? amd_sysfs_runtime::make_range_mask(max_mclk) : "");

        auto read_mask = [](const char * name, const std::string & def_val) -> std::string {
            const char * v = std::getenv(name);
            if (v == nullptr) {
                return def_val;
            }
            if (std::strcmp(v, "auto") == 0 || std::strcmp(v, "none") == 0) {
                return {};
            }
            return std::string(v);
        };

        amd_dev_path_     = dev_path;
        amd_vram_sclk_    = read_mask("JT_DVFS_AMD_VRAM_SCLK", def_sclk);
        amd_vram_mclk_    = read_mask("JT_DVFS_AMD_VRAM_MCLK", def_mclk);
        amd_offload_sclk_ = read_mask("JT_DVFS_AMD_OFFLOAD_SCLK", def_sclk);
        amd_offload_mclk_ = read_mask("JT_DVFS_AMD_OFFLOAD_MCLK", def_mclk);
        amd_prefill_sclk_ = read_mask("JT_DVFS_AMD_PREFILL_SCLK", "");
        amd_prefill_mclk_ = read_mask("JT_DVFS_AMD_PREFILL_MCLK", "");

        backend_ = BACKEND_AMD_SYSFS;
        enabled_ = true;
        regime_  = REGIME_UNSET;
        amd_sysfs_runtime::instance().register_context(amd_dev_path_, has_cpu_moe_);

        LLAMA_LOG_INFO("jt_amd_dvfs: ready on %s (cpu_moe_layers=%d/%zu, sclk=[%s/%s], mclk=[%s/%s], prefill=[%s|%s])\n",
                amd_dev_path_.c_str(), n_cpu_moe_layers_, model.layers.size(),
                amd_vram_sclk_.c_str(), amd_offload_sclk_.c_str(),
                amd_vram_mclk_.c_str(), amd_offload_mclk_.c_str(),
                amd_prefill_sclk_.empty() ? "auto" : amd_prefill_sclk_.c_str(),
                amd_prefill_mclk_.empty() ? "auto" : amd_prefill_mclk_.c_str());
        if (debug_) {
            std::fprintf(stderr,
                    "[jt_amd_dvfs] init dev=%s cpu_moe_layers=%d/%zu vram=(%s|%s) offload=(%s|%s) prefill=(%s|%s)\n",
                    amd_dev_path_.c_str(), n_cpu_moe_layers_, model.layers.size(),
                    amd_vram_sclk_.c_str(), amd_vram_mclk_.c_str(),
                    amd_offload_sclk_.c_str(), amd_offload_mclk_.c_str(),
                    amd_prefill_sclk_.empty() ? "auto" : amd_prefill_sclk_.c_str(),
                    amd_prefill_mclk_.empty() ? "auto" : amd_prefill_mclk_.c_str());
        }
        return;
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
    backend_   = BACKEND_NVML;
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

    if (backend_ == BACKEND_AMD_SYSFS) {
        auto & art = amd_sysfs_runtime::instance();
        const bool use_offload = has_cpu_moe_ || art.device_has_offload_context(amd_dev_path_);
        const bool is_prefill = (n_tokens > 1) && !is_spec_verify;
        const bool has_prefill_cap = !amd_prefill_sclk_.empty() || !amd_prefill_mclk_.empty();
        const regime target = is_prefill
            ? (has_prefill_cap ? REGIME_PREFILL_CAP : REGIME_PREFILL_AUTO)
            : (use_offload ? REGIME_DECODE_OFFLOAD : REGIME_DECODE_VRAM);

        if (regime_ == target) {
            return;
        }

        const std::string & target_sclk = is_prefill
            ? amd_prefill_sclk_
            : (target == REGIME_DECODE_OFFLOAD ? amd_offload_sclk_ : amd_vram_sclk_);
        const std::string & target_mclk = is_prefill
            ? amd_prefill_mclk_
            : (target == REGIME_DECODE_OFFLOAD ? amd_offload_mclk_ : amd_vram_mclk_);
        const bool want_manual = !target_sclk.empty() || !target_mclk.empty();

        // drain in-flight kernels before capping clocks down from auto prefill
        if (regime_ != REGIME_UNSET && want_manual && !amd_applied_manual_ && sched != nullptr) {
            ggml_backend_sched_synchronize(sched);
        }

        const int64_t t0 = ggml_time_us();
        bool skipped_noop = false;
        const bool ok = want_manual
            ? art.set_masks(amd_dev_path_, target_sclk, target_mclk, holds_lock_, skipped_noop)
            : art.reset_auto(amd_dev_path_, holds_lock_, /*force_reset=*/true, skipped_noop);
        const int64_t dt_us = ggml_time_us() - t0;

        if (!ok) {
            LLAMA_LOG_WARN("jt_amd_dvfs: sysfs transition to %s failed on %s (disabling hook)\n",
                    regime_name(target), amd_dev_path_.c_str());
            enabled_ = false;
            return;
        }

        const regime prev = regime_;
        regime_ = target;
        amd_applied_manual_ = want_manual;
        if (!skipped_noop) {
            ++n_transitions_;
            total_switch_us_ += dt_us;
        }
        if (debug_ && !skipped_noop) {
            if (!want_manual) {
                std::fprintf(stderr,
                        "[jt_amd_dvfs] %s -> %s (n_tokens=%d, auto DPM, switch=%lld us)\n",
                        regime_name(prev), regime_name(target), n_tokens, static_cast<long long>(dt_us));
            } else {
                std::fprintf(stderr,
                        "[jt_amd_dvfs] %s -> %s (n_tokens=%d, verify=%d, sclk=[%s] mclk=[%s], switch=%lld us)\n",
                        regime_name(prev), regime_name(target), n_tokens, is_spec_verify ? 1 : 0,
                        target_sclk.c_str(), target_mclk.c_str(), static_cast<long long>(dt_us));
            }
        }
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
    if (backend_ == BACKEND_AMD_SYSFS && !amd_dev_path_.empty()) {
        auto & art = amd_sysfs_runtime::instance();
        art.unregister_context(amd_dev_path_, has_cpu_moe_);
        if (holds_lock_) {
            bool skipped_noop = false;
            const int64_t t0 = ggml_time_us();
            const bool ok = art.reset_auto(amd_dev_path_, holds_lock_, /*force_reset=*/false, skipped_noop);
            const int64_t dt_us = ggml_time_us() - t0;
            if (debug_) {
                std::fprintf(stderr,
                        "[jt_amd_dvfs] restore dev=%s ok=%d transitions=%llu total_switch_us=%lld restore_us=%lld\n",
                        amd_dev_path_.c_str(), ok ? 1 : 0, static_cast<unsigned long long>(n_transitions_),
                        static_cast<long long>(total_switch_us_), static_cast<long long>(dt_us));
            }
        } else if (debug_ && n_transitions_ > 0) {
            std::fprintf(stderr,
                    "[jt_amd_dvfs] teardown dev=%s (already auto) transitions=%llu total_switch_us=%lld\n",
                    amd_dev_path_.c_str(), static_cast<unsigned long long>(n_transitions_),
                    static_cast<long long>(total_switch_us_));
        }
        enabled_ = false;
        backend_ = BACKEND_NONE;
        regime_  = REGIME_UNSET;
        amd_applied_manual_ = false;
        amd_dev_path_.clear();
        return;
    }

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
