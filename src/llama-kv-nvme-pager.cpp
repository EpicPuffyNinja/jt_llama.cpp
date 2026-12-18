#include "llama-kv-nvme-pager.h"

#include "llama-context.h"
#include "llama-impl.h"
#include "llama-model.h"

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

llama_kv_nvme_pager::llama_kv_nvme_pager() = default;

llama_kv_nvme_pager::~llama_kv_nvme_pager() {
    log_stats();
    shutdown();
}

bool llama_kv_nvme_pager::env_enabled() {
    const char * e = std::getenv("JT_KV_NVME_PAGE");
    return e && *e && std::atoi(e) != 0;
}

bool llama_kv_nvme_pager::has_layer(int32_t il) const {
    return ready_ && il >= 0 && (size_t) il < il_to_slot_.size() && il_to_slot_[(size_t) il] >= 0;
}

ggml_tensor * llama_kv_nvme_pager::q_snap_tensor(int32_t il) const {
    if (!has_layer(il)) return nullptr;
    return layers_[(size_t) il_to_slot_[(size_t) il]].q_snap;
}

bool llama_kv_nvme_pager::init(llama_context & lctx) {
    shutdown();
    const llama_model & model = lctx.model;
    const llama_hparams & hparams = model.hparams;
    const llama_kv_cache & kv = lctx.kv_self;

    if (const char * e = std::getenv("JT_KV_PAGE_FILE"); e && *e) {
        page_file_path_ = e;
    } else {
        page_file_path_ = "/tmp/jt_kv_pages.bin";
    }
    if (const char * e = std::getenv("JT_KV_PAGE_SIZE"); e && *e) {
        page_size_ = std::max<int32_t>(32, (std::atoi(e) / 32) * 32);
    }
    if (const char * e = std::getenv("JT_KV_PAGE_BUDGET"); e && *e) {
        page_budget_ = std::max<int32_t>(page_size_ * 8, (std::atoi(e) / page_size_) * page_size_);
    }
    if (const char * e = std::getenv("JT_KV_PAGE_RECLAIM"); e && *e) {
        reclaim_vram_ = std::atoi(e) != 0;
    }
    sink_pages_   = std::max<int32_t>(1, 128 / page_size_);
    recent_pages_ = std::max<int32_t>(2, 1024 / page_size_);
    const int32_t budget_pages = page_budget_ / page_size_;
    if (sink_pages_ + recent_pages_ + 2 > budget_pages) {
        sink_pages_ = 1;
        recent_pages_ = std::max<int32_t>(1, budget_pages / 4);
    }
    topk_slots_ = std::max<int32_t>(1, budget_pages - sink_pages_ - recent_pages_);
    orig_kv_size_ = kv.size;

    const int32_t n_layer = (int32_t) hparams.n_layer;
    il_to_slot_.assign((size_t) n_layer, -1);
    layers_.clear();
    size_t max_page_disk = 4096;

    for (int32_t il = 0; il < n_layer; ++il) {
        if (hparams.is_recurrent((uint32_t) il)) continue;
        if ((size_t) il >= kv.k_l.size() || (size_t) il >= kv.v_l.size()) continue;
        ggml_tensor * kt = kv.k_l[(size_t) il];
        ggml_tensor * vt = kv.v_l[(size_t) il];
        if (!kt || !vt) continue;

        layer_info li;
        li.il         = il;
        li.n_head_q   = (int32_t) hparams.n_head((uint32_t) il);
        li.n_head_kv  = (int32_t) hparams.n_head_kv((uint32_t) il);
        li.head_dim_k = (int32_t) hparams.n_embd_head_k(il);
        li.head_dim_v = (int32_t) hparams.n_embd_head_v(il);
        li.type_k     = kt->type;
        li.type_v     = vt->type;
        li.k_row_bytes  = ggml_row_size(li.type_k, li.head_dim_k) * (size_t) li.n_head_kv;
        li.v_row_bytes  = ggml_row_size(li.type_v, li.head_dim_v) * (size_t) li.n_head_kv;
        li.k_page_bytes = (size_t) page_size_ * li.k_row_bytes;
        li.v_page_bytes = (size_t) page_size_ * li.v_row_bytes;
        li.disk_page_bytes = (li.k_page_bytes + li.v_page_bytes + 4095u) & ~size_t(4095);
        max_page_disk = std::max(max_page_disk, li.disk_page_bytes);

        il_to_slot_[(size_t) il] = (int32_t) layers_.size();
        layers_.push_back(std::move(li));
    }

    if (layers_.empty()) {
        LLAMA_LOG_WARN("jt_kv_nvme_pager: no full-attention KV layers found; disabled\n");
        return false;
    }

    // tiny gpu buffer for last-token Q snapshots
    ggml_init_params gparams = {
        /* .mem_size   = */ (layers_.size() + 4) * ggml_tensor_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    q_ctx_ = ggml_init(gparams);
    if (!q_ctx_) return false;

    for (auto & li : layers_) {
        li.q_snap = ggml_new_tensor_2d(q_ctx_, GGML_TYPE_F32, li.head_dim_k, li.n_head_q);
        ggml_format_name(li.q_snap, "kv_pager_q_snap_%d", li.il);
    }

    ggml_backend_buffer_type_t q_buft = kv.k_l[(size_t) layers_.front().il]->buffer
            ? ggml_backend_buffer_get_type(kv.k_l[(size_t) layers_.front().il]->buffer)
            : ggml_backend_cpu_buffer_type();
    q_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(q_ctx_, q_buft);
    if (!q_buf_) {
        shutdown();
        return false;
    }
    ggml_backend_buffer_clear(q_buf_, 0);

    // 64-slot pinned bounce ring for O_DIRECT io_uring page reads
    bounce_slot_bytes_ = max_page_disk;
    const size_t bounce_alloc = (size_t) BOUNCE_SLOTS * bounce_slot_bytes_ + 4096u;
#ifdef GGML_USE_CUDA
    ggml_backend_buffer_type_t b_buft = ggml_backend_cuda_host_buffer_type();
#else
    ggml_backend_buffer_type_t b_buft = ggml_backend_cpu_buffer_type();
#endif
    bounce_buf_ = ggml_backend_buft_alloc_buffer(b_buft, bounce_alloc);
    if (!bounce_buf_) {
        shutdown();
        return false;
    }
    uintptr_t raw = (uintptr_t) ggml_backend_buffer_get_base(bounce_buf_);
    bounce_base_ = (uint8_t *) ((raw + 4095u) & ~uintptr_t(4095));
    cqe_buf_.reserve(128);

    ready_ = true;
    LLAMA_LOG_INFO("jt_kv_nvme_pager: initialized layers=%zu page_size=%d budget=%d (sink=%d topk=%d recent=%d pages) disk_page=%zu B reclaim_vram=%d file=%s\n",
            layers_.size(), page_size_, page_budget_, sink_pages_, topk_slots_, recent_pages_,
            bounce_slot_bytes_, (int) reclaim_vram_, page_file_path_.c_str());
    return true;
}

void llama_kv_nvme_pager::shutdown() {
    page_ring_.shutdown();
    if (compact_buf_) {
        ggml_backend_buffer_free(compact_buf_);
        compact_buf_ = nullptr;
    }
    if (compact_ctx_) {
        ggml_free(compact_ctx_);
        compact_ctx_ = nullptr;
    }
    if (bounce_buf_) {
        ggml_backend_buffer_free(bounce_buf_);
        bounce_buf_ = nullptr;
        bounce_base_ = nullptr;
    }
    if (q_buf_) {
        ggml_backend_buffer_free(q_buf_);
        q_buf_ = nullptr;
    }
    if (q_ctx_) {
        ggml_free(q_ctx_);
        q_ctx_ = nullptr;
    }
    layers_.clear();
    il_to_slot_.clear();
    ready_ = false;
    spilled_ = false;
    vram_reclaimed_ = false;
}

bool llama_kv_nvme_pager::spill_and_compact(llama_context & lctx) {
    if (!ready_ || spilled_) return true;
    llama_kv_cache & kv = lctx.kv_self;
    if ((int32_t) kv.used <= page_budget_) {
        return true; // prompt fits in budget; no spill needed
    }

    const int64_t t0 = ggml_time_us();
    n_prefill_ = (int32_t) kv.used;
    n_pages_ = (n_prefill_ + page_size_ - 1) / page_size_;
    const int32_t budget_pages = page_budget_ / page_size_;
    if (n_pages_ <= budget_pages) {
        return true;
    }

    // write all full-attn pages sequentially to backing file
    FILE * fp = std::fopen(page_file_path_.c_str(), "wb");
    if (!fp) {
        LLAMA_LOG_ERROR("jt_kv_nvme_pager: failed to open %s for writing\n", page_file_path_.c_str());
        return false;
    }

    std::vector<uint8_t> k_all;
    std::vector<uint8_t> v_all;
    std::vector<uint8_t> page_disk_buf;
    std::vector<float>   k_f32_row;
    std::vector<std::vector<uint8_t>> sink_k(layers_.size());
    std::vector<std::vector<uint8_t>> sink_v(layers_.size());
    std::vector<std::vector<uint8_t>> recent_k(layers_.size());
    std::vector<std::vector<uint8_t>> recent_v(layers_.size());

    const int32_t sink_toks   = sink_pages_ * page_size_;
    const int32_t recent_toks = recent_pages_ * page_size_;
    const int32_t recent_src_start = n_prefill_ - recent_toks;
    size_t total_written = 0;

    for (size_t li_idx = 0; li_idx < layers_.size(); ++li_idx) {
        auto & li = layers_[li_idx];
        ggml_tensor * kt = kv.k_l[(size_t) li.il];
        ggml_tensor * vt = kv.v_l[(size_t) li.il];

        const size_t k_used_bytes = (size_t) n_prefill_ * li.k_row_bytes;
        const size_t v_used_bytes = (size_t) n_prefill_ * li.v_row_bytes;
        k_all.resize(k_used_bytes);
        v_all.resize(v_used_bytes);
        ggml_backend_tensor_get(kt, k_all.data(), 0, k_used_bytes);
        ggml_backend_tensor_get(vt, v_all.data(), 0, v_used_bytes);

        sink_k[li_idx].assign(k_all.begin(), k_all.begin() + (ptrdiff_t) ((size_t) sink_toks * li.k_row_bytes));
        sink_v[li_idx].assign(v_all.begin(), v_all.begin() + (ptrdiff_t) ((size_t) sink_toks * li.v_row_bytes));
        recent_k[li_idx].assign(k_all.begin() + (ptrdiff_t) ((size_t) recent_src_start * li.k_row_bytes), k_all.end());
        recent_v[li_idx].assign(v_all.begin() + (ptrdiff_t) ((size_t) recent_src_start * li.v_row_bytes), v_all.end());

        const int32_t k_dim_tot = li.n_head_kv * li.head_dim_k;
        li.k_min.resize((size_t) n_pages_ * (size_t) k_dim_tot);
        li.k_max.resize((size_t) n_pages_ * (size_t) k_dim_tot);
        k_f32_row.resize((size_t) k_dim_tot);
        const auto to_float = ggml_internal_get_type_traits(li.type_k).to_float;
        std::vector<float> pmin((size_t) k_dim_tot);
        std::vector<float> pmax((size_t) k_dim_tot);

        page_disk_buf.assign(li.disk_page_bytes, 0);
        for (int32_t p = 0; p < n_pages_; ++p) {
            const int32_t t_beg = p * page_size_;
            const int32_t t_end = std::min(n_prefill_, t_beg + page_size_);
            const int32_t n_t   = t_end - t_beg;

            std::fill(pmin.begin(), pmin.end(),  std::numeric_limits<float>::infinity());
            std::fill(pmax.begin(), pmax.end(), -std::numeric_limits<float>::infinity());
            for (int32_t t = t_beg; t < t_end; ++t) {
                const uint8_t * row_ptr = k_all.data() + (size_t) t * li.k_row_bytes;
                if (li.type_k == GGML_TYPE_F32) {
                    std::memcpy(k_f32_row.data(), row_ptr, (size_t) k_dim_tot * sizeof(float));
                } else if (to_float) {
                    to_float(row_ptr, k_f32_row.data(), k_dim_tot);
                } else {
                    std::fill(k_f32_row.begin(), k_f32_row.end(), 0.0f);
                }
                for (int32_t d = 0; d < k_dim_tot; ++d) {
                    const float val = k_f32_row[(size_t) d];
                    if (val < pmin[(size_t) d]) pmin[(size_t) d] = val;
                    if (val > pmax[(size_t) d]) pmax[(size_t) d] = val;
                }
            }
            ggml_fp16_t * dst_min = li.k_min.data() + (size_t) p * (size_t) k_dim_tot;
            ggml_fp16_t * dst_max = li.k_max.data() + (size_t) p * (size_t) k_dim_tot;
            for (int32_t d = 0; d < k_dim_tot; ++d) {
                dst_min[d] = ggml_fp32_to_fp16(pmin[(size_t) d]);
                dst_max[d] = ggml_fp32_to_fp16(pmax[(size_t) d]);
            }

            std::memset(page_disk_buf.data(), 0, li.disk_page_bytes);
            std::memcpy(page_disk_buf.data(),
                    k_all.data() + (size_t) t_beg * li.k_row_bytes,
                    (size_t) n_t * li.k_row_bytes);
            std::memcpy(page_disk_buf.data() + li.k_page_bytes,
                    v_all.data() + (size_t) t_beg * li.v_row_bytes,
                    (size_t) n_t * li.v_row_bytes);
            if (std::fwrite(page_disk_buf.data(), 1, li.disk_page_bytes, fp) != li.disk_page_bytes) {
                std::fclose(fp);
                LLAMA_LOG_ERROR("jt_kv_nvme_pager: disk write failed at L%d page=%d\n", li.il, p);
                return false;
            }
            total_written += li.disk_page_bytes;
        }

        li.slot_page.assign((size_t) topk_slots_, -1);
        li.slot_tick.assign((size_t) topk_slots_, 0);
        li.page_to_slot.assign((size_t) n_pages_, -1);
    }
    std::fflush(fp);
#if defined(__linux__)
    ::fsync(fileno(fp));
#endif
    std::fclose(fp);
    stat_file_bytes_ = total_written;

    if (!page_ring_.init({ page_file_path_ }, 128, true)) {
        LLAMA_LOG_ERROR("jt_kv_nvme_pager: failed to open io_uring on %s\n", page_file_path_.c_str());
        return false;
    }
    page_ring_.register_files();
    {
        std::vector<std::pair<void *, size_t>> bufs((size_t) BOUNCE_SLOTS);
        for (int32_t b = 0; b < BOUNCE_SLOTS; ++b) {
            bufs[(size_t) b] = { bounce_base_ + (size_t) b * bounce_slot_bytes_, bounce_slot_bytes_ };
        }
        page_ring_.register_buffers(bufs);
    }

    // optionally swap the full n_ctx KV buffer for a smaller compacted pool
    if (reclaim_vram_ && kv.attn_dedicated_buf != nullptr && kv.attn_dedicated_ctx != nullptr) {
        const size_t orig_bytes = ggml_backend_buffer_get_size(kv.attn_dedicated_buf);
        const int32_t compact_rows = GGML_PAD(page_budget_ + decode_tail_, (int32_t) llama_kv_cache::get_padding(lctx.cparams.flash_attn));
        ggml_backend_buffer_type_t kv_buft = ggml_backend_buffer_get_type(kv.attn_dedicated_buf);

        orig_k_l_ = kv.k_l;
        orig_v_l_ = kv.v_l;

        ggml_init_params cparams_g = {
            /* .mem_size   = */ (layers_.size() * 2 + 8) * ggml_tensor_overhead(),
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        compact_ctx_ = ggml_init(cparams_g);
        if (compact_ctx_) {
            std::vector<ggml_tensor *> new_k(layers_.size(), nullptr);
            std::vector<ggml_tensor *> new_v(layers_.size(), nullptr);
            for (size_t i = 0; i < layers_.size(); ++i) {
                const auto & li = layers_[i];
                new_k[i] = ggml_new_tensor_2d(compact_ctx_, li.type_k, li.head_dim_k, (int64_t) li.n_head_kv * compact_rows);
                ggml_format_name(new_k[i], "cache_k_compact_l%d", li.il);
                new_v[i] = ggml_new_tensor_1d(compact_ctx_, li.type_v, (int64_t) li.head_dim_v * li.n_head_kv * compact_rows);
                ggml_format_name(new_v[i], "cache_v_compact_l%d", li.il);
            }
            // free the big buffer first so peak VRAM actually drops
            ggml_backend_buffer_free(kv.attn_dedicated_buf);
            kv.attn_dedicated_buf = nullptr;
            compact_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(compact_ctx_, kv_buft);
            if (compact_buf_) {
                ggml_backend_buffer_clear(compact_buf_, 0);
                for (size_t i = 0; i < layers_.size(); ++i) {
                    kv.k_l[(size_t) layers_[i].il] = new_k[i];
                    kv.v_l[(size_t) layers_[i].il] = new_v[i];
                }
                const size_t new_bytes = ggml_backend_buffer_get_size(compact_buf_);
                stat_reclaim_bytes_ = orig_bytes > new_bytes ? (orig_bytes - new_bytes) : 0;
                vram_reclaimed_ = true;
            }
        }
    }

    const int32_t recent_dst_start = page_budget_ - recent_toks;
    for (size_t li_idx = 0; li_idx < layers_.size(); ++li_idx) {
        const auto & li = layers_[li_idx];
        ggml_tensor * kt = kv.k_l[(size_t) li.il];
        ggml_tensor * vt = kv.v_l[(size_t) li.il];
        ggml_backend_tensor_set(kt, sink_k[li_idx].data(), 0, sink_k[li_idx].size());
        ggml_backend_tensor_set(vt, sink_v[li_idx].data(), 0, sink_v[li_idx].size());
        ggml_backend_tensor_set(kt, recent_k[li_idx].data(), (size_t) recent_dst_start * li.k_row_bytes, recent_k[li_idx].size());
        ggml_backend_tensor_set(vt, recent_v[li_idx].data(), (size_t) recent_dst_start * li.v_row_bytes, recent_v[li_idx].size());
    }

    // mark compacted prefix cells pos=0 so causal mask always includes them,
    // and speculative rollback seq_rm only touches new decoded slots >= page_budget_
    for (int32_t c = 0; c < page_budget_; ++c) {
        kv.cells[(size_t) c].pos = 0;
        kv.cells[(size_t) c].seq_id.clear();
        kv.cells[(size_t) c].seq_id.insert(0);
    }
    for (uint32_t c = (uint32_t) page_budget_; c < kv.size; ++c) {
        kv.cells[(size_t) c].pos = -1;
        kv.cells[(size_t) c].seq_id.clear();
    }
    kv.head = (uint32_t) page_budget_;
    kv.used = (uint32_t) page_budget_;
    kv.used_max = (uint32_t) page_budget_;

    spilled_ = true;
    stat_spill_us_ += (uint64_t) std::max<int64_t>(0, ggml_time_us() - t0);

    LLAMA_LOG_INFO("jt_kv_nvme_pager: SPILLED %d tokens (%d pages x %zu layers = %.2f MiB) in %.3f s | vram_reclaimed=%.2f MiB | uring=%d direct=%d fixed_buf=%d\n",
            n_prefill_, n_pages_, layers_.size(), total_written / 1048576.0,
            stat_spill_us_ / 1e6, stat_reclaim_bytes_ / 1048576.0,
            (int) page_ring_.is_uring(), (int) page_ring_.is_direct(), (int) page_ring_.has_registered_buffers());

    return fetch_pages_impl(lctx, true);
}

bool llama_kv_nvme_pager::fetch_pages_for_current_q(llama_context & lctx) {
    if (!ready_ || !spilled_) return true;
    return fetch_pages_impl(lctx, false);
}

bool llama_kv_nvme_pager::fetch_pages_impl(llama_context & lctx, bool is_initial) {
    (void) is_initial;
    llama_kv_cache & kv = lctx.kv_self;
    ++round_tick_;
    ++stat_rounds_;

    const int32_t cold_beg = sink_pages_;
    const int32_t cold_end = std::max(cold_beg, n_pages_ - recent_pages_);
    if (cold_end <= cold_beg) return true;
    const int32_t n_cold = cold_end - cold_beg;
    const int32_t k_want = std::min(topk_slots_, n_cold);

    struct fetch_job {
        size_t   li_idx;
        int32_t  page_id;
        int32_t  dst_slot;
        uint64_t file_offs;
        uint32_t read_len;
    };
    std::vector<fetch_job> jobs;
    jobs.reserve(layers_.size() * (size_t) k_want);

    const int64_t t_score0 = ggml_time_us();
    std::vector<float> head_scores;
    for (size_t li_idx = 0; li_idx < layers_.size(); ++li_idx) {
        auto & li = layers_[li_idx];
        const int32_t q_elems = li.n_head_q * li.head_dim_k;
        q_host_buf_.resize((size_t) q_elems);
        ggml_backend_tensor_get(li.q_snap, q_host_buf_.data(), 0, (size_t) q_elems * sizeof(float));

        const int32_t gqa_group = std::max<int32_t>(1, li.n_head_q / std::max<int32_t>(1, li.n_head_kv));
        const int32_t k_dim_tot = li.n_head_kv * li.head_dim_k;
        score_scratch_.assign((size_t) n_cold, -std::numeric_limits<float>::infinity());
        head_scores.resize((size_t) n_cold);

        // GQA-normalized Quest score: subtract per-head max so each retrieval head peaks at 0, then max across heads
        for (int32_t hq = 0; hq < li.n_head_q; ++hq) {
            const int32_t hkv = hq / gqa_group;
            const float * qh = q_host_buf_.data() + (size_t) hq * (size_t) li.head_dim_k;
            const int32_t k_off = hkv * li.head_dim_k;
            float h_max = -std::numeric_limits<float>::infinity();
            for (int32_t ci = 0; ci < n_cold; ++ci) {
                const int32_t p = cold_beg + ci;
                const ggml_fp16_t * kmin = li.k_min.data() + (size_t) p * (size_t) k_dim_tot + k_off;
                const ggml_fp16_t * kmax = li.k_max.data() + (size_t) p * (size_t) k_dim_tot + k_off;
                float s = 0.0f;
                for (int32_t d = 0; d < li.head_dim_k; ++d) {
                    const float qv = qh[d];
                    const float a = qv * ggml_fp16_to_fp32(kmin[d]);
                    const float b = qv * ggml_fp16_to_fp32(kmax[d]);
                    s += (a > b) ? a : b;
                }
                head_scores[(size_t) ci] = s;
                if (s > h_max) h_max = s;
            }
            for (int32_t ci = 0; ci < n_cold; ++ci) {
                const float rel = head_scores[(size_t) ci] - h_max;
                if (rel > score_scratch_[(size_t) ci]) {
                    score_scratch_[(size_t) ci] = rel;
                }
            }
        }

        cand_pages_.resize((size_t) n_cold);
        std::iota(cand_pages_.begin(), cand_pages_.end(), 0);
        std::partial_sort(cand_pages_.begin(), cand_pages_.begin() + k_want, cand_pages_.end(),
                [&](int32_t a, int32_t b) { return score_scratch_[(size_t) a] > score_scratch_[(size_t) b]; });

        // touch hits first so LRU doesn't evict a page we need this round
        std::vector<int32_t> misses;
        misses.reserve((size_t) k_want);
        for (int32_t r = 0; r < k_want; ++r) {
            const int32_t p = cold_beg + cand_pages_[(size_t) r];
            ++stat_pages_req_;
            const int32_t s = li.page_to_slot[(size_t) p];
            if (s >= 0) {
                li.slot_tick[(size_t) s] = round_tick_;
                ++stat_pages_hit_;
            } else {
                misses.push_back(p);
            }
        }

        for (int32_t p : misses) {
            int32_t victim = -1;
            uint64_t best_tick = UINT64_MAX;
            for (int32_t s = 0; s < topk_slots_; ++s) {
                if (li.slot_page[(size_t) s] < 0) {
                    victim = s;
                    break;
                }
                if (li.slot_tick[(size_t) s] < best_tick) {
                    best_tick = li.slot_tick[(size_t) s];
                    victim = s;
                }
            }
            if (victim < 0) continue;
            const int32_t old_p = li.slot_page[(size_t) victim];
            if (old_p >= 0 && (size_t) old_p < li.page_to_slot.size()) {
                li.page_to_slot[(size_t) old_p] = -1;
            }
            li.slot_page[(size_t) victim] = p;
            li.slot_tick[(size_t) victim] = round_tick_;
            li.page_to_slot[(size_t) p] = victim;

            const uint64_t layer_base_off = (uint64_t) li_idx * (uint64_t) n_pages_ * (uint64_t) li.disk_page_bytes;
            const uint64_t page_off = layer_base_off + (uint64_t) p * (uint64_t) li.disk_page_bytes;
            jobs.push_back({ li_idx, p, victim, page_off, (uint32_t) li.disk_page_bytes });
        }
    }
    stat_score_us_ += (uint64_t) std::max<int64_t>(0, ggml_time_us() - t_score0);

    if (jobs.empty()) {
        return true;
    }

    // batch-fetch missing pages via io_uring READ_FIXED and upload H2D
    const int64_t t_io0 = ggml_time_us();
    size_t next_j = 0;
    size_t done_j = 0;
    std::vector<size_t> slot_job((size_t) BOUNCE_SLOTS, SIZE_MAX);
    std::vector<int32_t> free_b;
    free_b.reserve((size_t) BOUNCE_SLOTS);
    for (int32_t b = BOUNCE_SLOTS - 1; b >= 0; --b) free_b.push_back(b);

    uint64_t h2d_us_local = 0;
    while (done_j < jobs.size()) {
        bool queued = false;
        while (next_j < jobs.size() && !free_b.empty() && page_ring_.inflight() < 32) {
            const int32_t b = free_b.back();
            free_b.pop_back();
            const fetch_job & j = jobs[next_j];
            slot_job[(size_t) b] = next_j;
            uint8_t * dst = bounce_base_ + (size_t) b * bounce_slot_bytes_;
            if (!page_ring_.enqueue_read_fixed(0, j.file_offs, dst, j.read_len, (uint16_t) b, (uint64_t) b)) {
                GGML_ABORT("jt_kv_nvme_pager: io_uring enqueue_read_fixed failed");
            }
            stat_nvme_bytes_ += j.read_len;
            ++next_j;
            queued = true;
        }
        if (queued) page_ring_.submit(0);

        cqe_buf_.clear();
        const size_t n_reaped = page_ring_.reap(cqe_buf_, true);
        for (size_t i = 0; i < n_reaped; ++i) {
            const auto & cqe = cqe_buf_[i];
            const int32_t b = (int32_t) cqe.user_data;
            const size_t ji = slot_job[(size_t) b];
            const fetch_job & j = jobs[ji];
            uint8_t * src = bounce_base_ + (size_t) b * bounce_slot_bytes_;
            if (cqe.res < (int32_t) j.read_len) {
                if (!page_ring_.pread_exact(0, j.file_offs, src, j.read_len, j.read_len)) {
                    GGML_ABORT("jt_kv_nvme_pager: pread_exact failed (cqe=%d)", cqe.res);
                }
            }
            const int64_t th0 = ggml_time_us();
            const auto & li = layers_[j.li_idx];
            const int32_t row_dst = (sink_pages_ + j.dst_slot) * page_size_;
            ggml_tensor * kt = kv.k_l[(size_t) li.il];
            ggml_tensor * vt = kv.v_l[(size_t) li.il];
            ggml_backend_tensor_set(kt, src, (size_t) row_dst * li.k_row_bytes, li.k_page_bytes);
            ggml_backend_tensor_set(vt, src + li.k_page_bytes, (size_t) row_dst * li.v_row_bytes, li.v_page_bytes);
            h2d_us_local += (uint64_t) std::max<int64_t>(0, ggml_time_us() - th0);

            slot_job[(size_t) b] = SIZE_MAX;
            free_b.push_back(b);
            ++done_j;
            ++stat_pages_fetched_;
        }
    }
    const uint64_t tot_io_us = (uint64_t) std::max<int64_t>(0, ggml_time_us() - t_io0);
    stat_h2d_us_ += h2d_us_local;
    stat_uring_us_ += (tot_io_us > h2d_us_local) ? (tot_io_us - h2d_us_local) : 0;
    return true;
}

void llama_kv_nvme_pager::reset(llama_context & lctx) {
    if (!ready_) return;
    page_ring_.shutdown();
    if (vram_reclaimed_) {
        llama_kv_cache & kv = lctx.kv_self;
        if (compact_buf_) {
            ggml_backend_buffer_free(compact_buf_);
            compact_buf_ = nullptr;
        }
        if (compact_ctx_) {
            ggml_free(compact_ctx_);
            compact_ctx_ = nullptr;
        }
        if (kv.attn_dedicated_ctx != nullptr && kv.attn_dedicated_buft != nullptr) {
            kv.attn_dedicated_buf = ggml_backend_alloc_ctx_tensors_from_buft(kv.attn_dedicated_ctx, kv.attn_dedicated_buft);
            if (kv.attn_dedicated_buf) {
                ggml_backend_buffer_clear(kv.attn_dedicated_buf, 0);
            }
            kv.k_l = orig_k_l_;
            kv.v_l = orig_v_l_;
        }
        vram_reclaimed_ = false;
    }
    for (auto & li : layers_) {
        li.k_min.clear();
        li.k_max.clear();
        li.slot_page.clear();
        li.slot_tick.clear();
        li.page_to_slot.clear();
    }
    spilled_ = false;
    n_prefill_ = 0;
    n_pages_ = 0;
}

void llama_kv_nvme_pager::log_stats() const {
    if (!ready_ || (stat_rounds_ == 0 && stat_spill_us_ == 0)) return;
    const double nr = (double) std::max<uint64_t>(1, stat_rounds_);
    const double hit_pct = stat_pages_req_ > 0 ? 100.0 * (double) stat_pages_hit_ / (double) stat_pages_req_ : 0.0;
    LLAMA_LOG_INFO("jt_kv_nvme_pager: summary spill_s=%.3f file_mib=%.2f vram_reclaimed_mib=%.2f rounds=%llu score_ms/rnd=%.2f uring_ms/rnd=%.2f h2d_ms/rnd=%.2f pages_fetched/rnd=%.1f hit_rate=%.1f%% nvme_read_mib=%.2f\n",
            stat_spill_us_ / 1e6,
            stat_file_bytes_ / 1048576.0,
            stat_reclaim_bytes_ / 1048576.0,
            (unsigned long long) stat_rounds_,
            (stat_score_us_ / 1000.0) / nr,
            (stat_uring_us_ / 1000.0) / nr,
            (stat_h2d_us_ / 1000.0) / nr,
            (double) stat_pages_fetched_ / nr,
            hit_pct,
            stat_nvme_bytes_ / 1048576.0);
}
