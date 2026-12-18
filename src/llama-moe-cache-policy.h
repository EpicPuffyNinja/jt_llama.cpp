#pragma once

#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace llama_moe_cache_policy_detail {

enum class kind { lru, classlru };

inline bool cpu_share_q16(double share, uint32_t & share_q) {
    if (!std::isfinite(share) || share < 0.0 || share > 1.0) return false;
    // std::lround defines ties away from zero.
    share_q = (uint32_t) std::lround(share*65536.0);
    return true;
}

// Banks contain resident rows, optional CPU-share zero rows, and one backend guard row.
struct bank_geometry {
    int32_t real_slots = 0;
    int32_t zero_slots = 0;
    int32_t guard_slots = 1;
    int32_t total_slots = 1;
};

inline bool cpu_share_bank_geometry(int32_t real_slots, uint32_t share_q,
        int32_t max_selected, bank_geometry & out) {
    if (real_slots < 0 || share_q > 65536 || max_selected < 0 || (share_q != 0 && max_selected == 0)) return false;
    const int64_t zero_slots = share_q == 0 ? 0 : std::min<int64_t>(64, max_selected);
    const int64_t total_slots = (int64_t) real_slots + zero_slots + 1;
    if (total_slots > INT32_MAX) return false;
    out.real_slots = real_slots;
    out.zero_slots = (int32_t) zero_slots;
    out.guard_slots = 1;
    out.total_slots = (int32_t) total_slots;
    return true;
}

inline bool valid(enum llama_moe_cache_policy policy) {
    return policy == LLAMA_MOE_CACHE_POLICY_LRU || policy == LLAMA_MOE_CACHE_POLICY_CLASSLRU;
}

struct state {
    static constexpr int n_class = 8;
    static constexpr float half_life = 128.0f;
    static constexpr int64_t max_batch = 32;
    static constexpr int32_t max_zero_slots = 64;

    struct fill { int32_t expert; int32_t slot; };

    struct cpu_share_plan {
        std::vector<fill> fills;
        std::vector<fill> cpu;
        std::vector<int32_t> gpu_map;
        std::vector<int32_t> cpu_map;
        std::vector<int32_t> gpu_bias_map;
        std::vector<int32_t> cpu_bias_map;
        size_t n_hit = 0;
        size_t n_eviction = 0;
    };

    int32_t n_expert = 0;
    int32_t n_slots = 0;
    size_t filled_real_slots = 0;
    kind policy = kind::lru;
    std::vector<int32_t *> slot_map;
    std::vector<int32_t> key_of;
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    std::vector<uint32_t> seen;
    std::vector<int32_t> uniq;
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero;
    uint32_t seen_gen = 0;

    int32_t head = -1;
    int32_t tail = -1;
    std::vector<int8_t> list_of;
    std::array<int32_t, n_class> class_head;
    std::array<int32_t, n_class> class_tail;
    std::vector<float> crf;
    std::vector<int64_t> last_use;
    std::vector<int64_t> clock;
    std::vector<uint32_t> cpu_acc;

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots, kind policy) {
        *this = state{};
        GGML_ASSERT(n_layer >= 0 && n_expert > 0 && n_slots >= 0);
        this->n_expert = n_expert;
        this->n_slots = n_slots;
        this->policy = policy;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        seen.assign(n_expert, 0);
        if (policy == kind::lru) {
            head = n_slots ? 0 : -1;
            tail = n_slots - 1;
            return;
        }
        list_of.assign(n_slots, 0);
        class_head.fill(-1);
        class_tail.fill(-1);
        if (n_slots > 0) {
            class_head[0] = 0;
            class_tail[0] = n_slots - 1;
        }
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
    }

    void touch_lru(int32_t s) {
        if (s == tail) return;
        if (prev[s] >= 0) next[prev[s]] = next[s]; else head = next[s];
        prev[next[s]] = prev[s];
        prev[s] = tail;
        next[s] = -1;
        next[tail] = s;
        tail = s;
    }

    void touch_lru_head(int32_t s) {
        if (s == head) return;
        if (prev[s] >= 0) next[prev[s]] = next[s]; else head = next[s];
        if (next[s] >= 0) prev[next[s]] = prev[s]; else tail = prev[s];
        prev[s] = -1;
        next[s] = head;
        if (head >= 0) prev[head] = s; else tail = s;
        head = s;
    }

    void move_class(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == class_tail[from]) return;
        if (prev[s] >= 0) next[prev[s]] = next[s]; else class_head[from] = next[s];
        if (next[s] >= 0) prev[next[s]] = prev[s]; else class_tail[from] = prev[s];
        prev[s] = class_tail[c];
        next[s] = -1;
        if (class_tail[c] >= 0) next[class_tail[c]] = s; else class_head[c] = s;
        class_tail[c] = s;
        list_of[s] = (int8_t) c;
    }

    void move_class_head(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == class_head[from]) return;
        if (prev[s] >= 0) next[prev[s]] = next[s]; else class_head[from] = next[s];
        if (next[s] >= 0) prev[next[s]] = prev[s]; else class_tail[from] = prev[s];
        prev[s] = -1;
        next[s] = class_head[c];
        if (class_head[c] >= 0) prev[class_head[c]] = s; else class_tail[c] = s;
        class_head[c] = s;
        list_of[s] = (int8_t) c;
    }

    int32_t make_key(int32_t il, int32_t expert) const { return il*n_expert + expert; }
    int32_t key_layer(int32_t key) const { return key/n_expert; }
    int32_t key_expert(int32_t key) const { return key%n_expert; }

    int class_of(int32_t key) const {
        GGML_ASSERT(std::isfinite(crf[key]) && crf[key] >= 1.0f);
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/half_life);
    }

    void use(int32_t il, int32_t key) {
        crf[key] = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
        GGML_ASSERT(std::isfinite(crf[key]) && crf[key] >= 1.0f);
    }

    bool is_selected(int32_t il, int32_t key) const {
        return key >= 0 && key_layer(key) == il && seen[key_expert(key)] == seen_gen;
    }

    template <typename IsProtected>
    int32_t try_class_victim(IsProtected is_protected) const {
        int32_t best = -1;
        double best_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            int32_t s = class_head[c];
            while (s >= 0 && is_protected(key_of[s])) s = next[s];
            if (s < 0) continue;
            const int32_t key = key_of[s];
            if (key < 0) return s;
            const int64_t age = clock[key_layer(key)] - last_use[key];
            const double score = std::ldexp((double) age, -c);
            if (score > best_score) {
                best = s;
                best_score = score;
            }
        }
        return best;
    }

    int32_t try_victim(int32_t il) const {
        return try_class_victim([&](int32_t key) { return is_selected(il, key); });
    }

    int32_t victim(int32_t il) const {
        const int32_t best = try_victim(il);
        GGML_ASSERT(best >= 0);
        return best;
    }

    int32_t try_protected_victim(const std::vector<int32_t> & sorted_protected_keys) const {
        const auto is_protected = [&](int32_t key) {
            return std::binary_search(sorted_protected_keys.begin(), sorted_protected_keys.end(), key);
        };
        if (policy == kind::lru) {
            for (int32_t s = head; s >= 0; s = next[s]) {
                if (!is_protected(key_of[s])) return s;
            }
            return -1;
        }
        return try_class_victim(is_protected);
    }

    void replacement_published(int32_t slot) {
        GGML_ASSERT(slot >= 0 && slot < n_slots && key_of[slot] >= 0);
        if (policy == kind::lru) touch_lru(slot);
        else move_class(slot, class_of(key_of[slot]));
    }

    bool plan_lru(int32_t il, const int32_t * ids, size_t n_ids,
            std::vector<fill> & fills, size_t & n_hit, size_t & n_eviction) {
        fills.clear();
        n_hit = 0;
        n_eviction = 0;
        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) return false;
        int32_t * slots = slot_map[il];
        for (int32_t e : uniq) {
            if (slots[e] >= 0) {
                touch_lru(slots[e]);
                ++n_hit;
            }
        }
        std::sort(uniq.begin(), uniq.end());
        for (int32_t e : uniq) {
            if (slots[e] >= 0) continue;
            const int32_t s = head;
            if (key_of[s] >= 0) {
                const int32_t old = key_of[s];
                slot_map[old / n_expert][old % n_expert] = -1;
                ++n_eviction;
            }
            const bool was_empty = key_of[s] < 0;
            key_of[s] = il*n_expert + e;
            filled_real_slots += was_empty;
            slots[e] = s;
            touch_lru(s);
            fills.push_back({ e, s });
        }
        return true;
    }

    bool plan_classlru(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, bool tick,
            std::vector<fill> & fills, size_t & n_hit, size_t & n_eviction) {
        fills.clear();
        n_hit = n_eviction = 0;
        if (il < 0 || (size_t) il >= slot_map.size() || !slot_map[il] || !ids ||
                n_tokens <= 0 || n_ids == 0 || (uint64_t) n_tokens > n_ids ||
                n_ids % (size_t) n_tokens != 0) return false;
        for (size_t i = 0; i < n_ids; ++i) {
            if (ids[i] < 0 || ids[i] >= n_expert) return false;
        }
        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) return false;
        int32_t * slots = slot_map[il];
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] >= 0) {
                move_class(slots[e], class_of(key));
                ++n_hit;
            }
        }
        std::sort(uniq.begin(), uniq.end());
        for (int32_t e : uniq) {
            if (slots[e] >= 0) continue;
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                const int32_t old = key_of[s];
                slot_map[key_layer(old)][key_expert(old)] = -1;
                ++n_eviction;
            }
            const bool was_empty = key_of[s] < 0;
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            filled_real_slots += was_empty;
            slots[e] = s;
            move_class(s, class_of(key));
            fills.push_back({e, s});
        }
        if (tick) clock[il] += n_tokens;
        return true;
    }

    // tick: later visits plan in the owner's entries without advancing its clock.
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens,
            std::vector<fill> & fills, size_t & n_hit, size_t & n_eviction, bool tick = true) {
        if (policy == kind::lru) return plan_lru(il, ids, n_ids, fills, n_hit, n_eviction);
        return plan_classlru(il, ids, n_ids, n_tokens, tick, fills, n_hit, n_eviction);
    }

    // Race-safe lookahead planner for next_il while protected_il is still running on stream 0:
    //  - skips slots belonging to protected_il's active experts (seen[e] == seen_gen) so we don't clobber live reads
    //  - skips next_il's own predicted experts and leaves clock/crf untouched until actual use
    //  - inserts at class_head[0] / LRU head so wrong guesses get recycled first without trashing warm slots
    void plan_prefetch(int32_t next_il, int32_t protected_il,
            const int32_t * pred_ids, size_t n_pred, int32_t max_prefetch,
            std::vector<fill> & fills, size_t & n_eviction) {
        fills.clear();
        n_eviction = 0;
        if (max_prefetch <= 0 || !pred_ids || n_pred == 0 || n_slots <= 0) return;
        if (next_il < 0 || (size_t) next_il >= slot_map.size() || !slot_map[next_il]) return;

        int32_t * next_slots = slot_map[next_il];
        auto is_in_pred = [&](int32_t e) {
            for (size_t i = 0; i < n_pred; ++i) {
                if (pred_ids[i] == e) return true;
            }
            return false;
        };
        auto is_protected = [&](int32_t key) {
            if (key < 0) return false;
            if (is_selected(protected_il, key)) return true;
            if (key_layer(key) == next_il && is_in_pred(key_expert(key))) return true;
            return false;
        };

        for (size_t i = 0; i < n_pred && (int32_t) fills.size() < max_prefetch; ++i) {
            const int32_t e = pred_ids[i];
            if (e < 0 || e >= n_expert) continue;
            if (next_slots[e] >= 0) continue; // already resident or already prefetched
            int32_t s = -1;
            if (policy == kind::lru) {
                for (int32_t cur = head; cur >= 0; cur = next[cur]) {
                    if (!is_protected(key_of[cur])) { s = cur; break; }
                }
            } else {
                s = try_class_victim(is_protected);
            }
            if (s < 0) break;
            if (key_of[s] >= 0) {
                const int32_t old = key_of[s];
                slot_map[key_layer(old)][key_expert(old)] = -1;
                ++n_eviction;
            }
            const bool was_empty = key_of[s] < 0;
            const int32_t key = make_key(next_il, e);
            key_of[s] = key;
            filled_real_slots += was_empty;
            next_slots[e] = s;
            if (policy == kind::lru) touch_lru_head(s);
            else move_class_head(s, 0);
            fills.push_back({ e, s });
        }
    }

    // Tier-2 pinned RAM ClassLRU admission; caller passes a predicate to protect in-flight
    // io_uring / H2D slots. Returns slot >= 0 (or -1 if everything is pinned).
    template <typename IsProtected>
    int32_t admit_slot_protected(int32_t il, int32_t expert, int64_t n_tokens, bool tick,
            bool at_head, IsProtected is_protected, bool & was_hit, size_t & n_eviction) {
        was_hit = false;
        n_eviction = 0;
        if (il < 0 || (size_t) il >= slot_map.size() || !slot_map[il] ||
                expert < 0 || expert >= n_expert || n_slots <= 0) {
            return -1;
        }
        int32_t * slots = slot_map[il];
        const int32_t key = make_key(il, expert);
        if (slots[expert] >= 0) {
            was_hit = true;
            const int32_t s = slots[expert];
            if (!at_head) {
                if (policy == kind::classlru) {
                    use(il, key);
                    move_class(s, class_of(key));
                    if (tick) clock[il] += n_tokens;
                } else {
                    touch_lru(s);
                }
            }
            return s;
        }
        int32_t s = -1;
        if (policy == kind::lru) {
            for (int32_t cur = head; cur >= 0; cur = next[cur]) {
                if (!is_protected(cur, key_of[cur])) { s = cur; break; }
            }
        } else {
            double best_score = -1.0;
            for (int c = 0; c < n_class; ++c) {
                int32_t cur = class_head[c];
                while (cur >= 0 && is_protected(cur, key_of[cur])) cur = next[cur];
                if (cur < 0) continue;
                const int32_t k = key_of[cur];
                if (k < 0) { s = cur; break; }
                const int64_t age = clock[key_layer(k)] - last_use[k];
                const double score = std::ldexp((double) age, -c);
                if (score > best_score) {
                    s = cur;
                    best_score = score;
                }
            }
        }
        if (s < 0) return -1;
        if (key_of[s] >= 0) {
            const int32_t old = key_of[s];
            slot_map[key_layer(old)][key_expert(old)] = -1;
            ++n_eviction;
        }
        const bool was_empty = key_of[s] < 0;
        key_of[s] = key;
        filled_real_slots += was_empty;
        slots[expert] = s;
        if (policy == kind::classlru) {
            if (!at_head) {
                use(il, key);
                move_class(s, class_of(key));
                if (tick) clock[il] += n_tokens;
            } else {
                move_class_head(s, 0);
            }
        } else {
            if (at_head) touch_lru_head(s);
            else touch_lru(s);
        }
        return s;
    }

    // clear cache metadata in [s_begin, s_end) before streaming prefill borrows that bank slice
    void invalidate_slot_range(int32_t s_begin, int32_t s_end) {
        const int32_t hi = std::min(s_end, n_slots);
        for (int32_t s = std::max(0, s_begin); s < hi; ++s) {
            if (key_of[s] >= 0) {
                const int32_t old = key_of[s];
                slot_map[key_layer(old)][key_expert(old)] = -1;
                key_of[s] = -1;
                if (filled_real_slots > 0) --filled_real_slots;
                if (policy == kind::lru) touch_lru_head(s);
                else move_class_head(s, 0);
            }
        }
    }

    // seed hot prefill experts into the warm region [s_begin, s_end) without kicking out
    // slots from `il` or already-warm decode experts (class >= 1)
    int32_t seed_slot_in_range(int32_t il, int32_t expert, int32_t s_begin, int32_t s_end,
            float freq_boost, bool & was_hit) {
        (void) freq_boost;
        was_hit = false;
        const int32_t lo = std::max(0, s_begin);
        const int32_t hi = std::min(s_end, n_slots);
        if (il < 0 || (size_t) il >= slot_map.size() || !slot_map[il] ||
                expert < 0 || expert >= n_expert || lo >= hi) {
            return -1;
        }
        int32_t * slots = slot_map[il];
        const int32_t key = make_key(il, expert);
        const int32_t cur_s = slots[expert];
        if (cur_s >= lo && cur_s < hi) {
            was_hit = true;
            if (policy == kind::classlru) {
                last_use[key] = clock[il];
            } else {
                touch_lru(cur_s);
            }
            return cur_s;
        }
        if (cur_s >= 0) {
            // detach from outside [lo, hi) before re-seeding
            key_of[cur_s] = -1;
            slots[expert] = -1;
            if (filled_real_slots > 0) --filled_real_slots;
            if (policy == kind::lru) touch_lru_head(cur_s);
            else move_class_head(cur_s, 0);
        }

        int32_t best = -1;
        if (policy == kind::lru) {
            for (int32_t cur = head; cur >= 0; cur = next[cur]) {
                if (cur < lo || cur >= hi) continue;
                const int32_t k = key_of[cur];
                if (k < 0) { best = cur; break; }
                if (key_layer(k) == il) continue;
                best = cur;
                break;
            }
        } else {
            // only take empty or cold class-0 slots so warm decode working sets survive across prompts
            for (int32_t cur = class_head[0]; cur >= 0; cur = next[cur]) {
                if (cur < lo || cur >= hi) continue;
                const int32_t k = key_of[cur];
                if (k < 0) { best = cur; break; }
                if (key_layer(k) == il) continue;
                if (best < 0) best = cur;
            }
        }
        if (best < 0) return -1;
        if (key_of[best] >= 0) {
            const int32_t old = key_of[best];
            slot_map[key_layer(old)][key_expert(old)] = -1;
        } else {
            ++filled_real_slots;
        }
        key_of[best] = key;
        slots[expert] = best;
        if (policy == kind::classlru) {
            // land at cold class-0 so real decode hits promote it and unused prefill junk evicts first
            crf[key] = 1.0f;
            last_use[key] = clock[il];
            move_class(best, 0);
        } else {
            touch_lru(best);
        }
        return best;
    }

    // register a leftover streaming expert at class-0/LRU head so decode hits it for free if needed
    void register_inplace_slot(int32_t il, int32_t expert, int32_t slot) {
        if (il < 0 || (size_t) il >= slot_map.size() || !slot_map[il] ||
                expert < 0 || expert >= n_expert || slot < 0 || slot >= n_slots) {
            return;
        }
        if (slot_map[il][expert] >= 0 || key_of[slot] >= 0) return;
        const int32_t key = make_key(il, expert);
        key_of[slot] = key;
        slot_map[il][expert] = slot;
        ++filled_real_slots;
        if (policy == kind::classlru) {
            crf[key] = std::max(1.0f, decayed_crf(il, key) + 1.0f);
            last_use[key] = clock[il];
            move_class_head(slot, 0);
        } else {
            touch_lru_head(slot);
        }
    }

    bool plan_with_cpu_share(int32_t il, const int32_t * ids, size_t n_ids,
            int64_t n_tokens, int64_t selected_per_token, double share,
            int32_t zero_slots, cpu_share_plan & out, bool tick = true) {
        out.fills.clear();
        out.cpu.clear();
        out.gpu_map.clear();
        out.cpu_map.clear();
        out.gpu_bias_map.clear();
        out.cpu_bias_map.clear();
        out.n_hit = out.n_eviction = 0;
        uint32_t requested_q = 0;
        if (!cpu_share_q16(share, requested_q) || il < 0 || (size_t) il >= slot_map.size() ||
                !slot_map[il] || !ids || n_tokens <= 0 || n_tokens > max_batch ||
                selected_per_token <= 0 || selected_per_token > n_expert ||
                n_tokens > INT64_MAX/selected_per_token ||
                (uint64_t) n_tokens*(uint64_t) selected_per_token != n_ids ||
                zero_slots < 0 || zero_slots > max_zero_slots ||
                (uint64_t) n_slots + zero_slots > INT32_MAX || (requested_q == 0 && zero_slots != 0)) {
            return false;
        }
        if (requested_q != 0 && zero_slots == 0) return false;
        for (size_t i = 0; i < n_ids; ++i) {
            if (ids[i] < 0 || ids[i] >= n_expert) return false;
        }

        if (requested_q == 0) {
            if (!plan(il, ids, n_ids, n_tokens, out.fills, out.n_hit, out.n_eviction, tick)) return false;
            out.gpu_map.assign(n_expert, -1);
            out.cpu_map.assign(n_expert, -1);
            out.gpu_bias_map.assign(n_expert, n_expert);
            out.cpu_bias_map.assign(n_expert, n_expert);
            const int32_t * slots = slot_map[il];
            for (size_t i = 0; i < n_ids; ++i) {
                out.gpu_map[ids[i]] = slots[ids[i]];
                out.gpu_bias_map[ids[i]] = ids[i];
            }
            return true;
        }

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) return false;

        int32_t * slots = slot_map[il];
        for (int32_t e : uniq) {
            if (slots[e] >= 0 && (slots[e] >= n_slots || key_of[slots[e]] != make_key(il, e))) return false;
        }
        if (crf.empty()) {
            crf.assign(slot_map.size()*(size_t) n_expert, 0.0f);
            last_use.assign(slot_map.size()*(size_t) n_expert, -1);
            clock.assign(slot_map.size(), 0);
        }
        if (cpu_acc.empty()) cpu_acc.assign(slot_map.size(), 0);
        if (cpu_acc.size() != slot_map.size() || clock.size() != slot_map.size() ||
                n_tokens > INT64_MAX - clock[il]) return false;

        out.gpu_map.assign(n_expert, -1);
        out.cpu_map.assign(n_expert, -1);
        out.gpu_bias_map.assign(n_expert, n_expert);
        out.cpu_bias_map.assign(n_expert, n_expert);
        out.fills.reserve(uniq.size());
        out.cpu.reserve(uniq.size());
        misses.reserve(uniq.size());
        misses.clear();
        token_zero.assign((size_t) n_tokens, 0);

        GGML_ASSERT(filled_real_slots <= (size_t) n_slots);
        const bool full = filled_real_slots == (size_t) n_slots;
        const uint32_t effective_q = full ? requested_q : 0;
        uint32_t next_acc = cpu_acc[il];
        size_t n_cpu = 0;

        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] >= 0) {
                if (policy == kind::classlru) move_class(slots[e], class_of(key));
                else touch_lru(slots[e]);
                out.gpu_map[e] = slots[e];
                out.gpu_bias_map[e] = e;
                ++out.n_hit;
            } else {
                misses.push_back(e);
            }
        }

        if (effective_q != 0) {
            const uint64_t acc = (uint64_t) misses.size()*effective_q + next_acc;
            n_cpu = (size_t) (acc >> 16);
            next_acc = (uint32_t) (acc & 0xffff);
        }

        if (n_cpu != 0 && zero_slots != 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float sa = crf[make_key(il, a)];
                const float sb = crf[make_key(il, b)];
                return sa != sb ? sa < sb : a < b;
            });
            size_t n_keep = std::min(n_cpu, misses.size());
            for (size_t i = 0; i < n_keep;) {
                const int32_t e = misses[i];
                bool duplicate_in_token = false;
                for (int64_t t = 0; t < n_tokens && !duplicate_in_token; ++t) {
                    int count = 0;
                    for (int64_t k = 0; k < selected_per_token; ++k) {
                        count += ids[(size_t) (t*selected_per_token + k)] == e;
                    }
                    duplicate_in_token = count > 1;
                }
                if (duplicate_in_token) {
                    ++i;
                    continue;
                }
                uint64_t used = 0;
                for (int64_t t = 0; t < n_tokens; ++t) {
                    for (int64_t k = 0; k < selected_per_token; ++k) {
                        if (ids[(size_t) (t*selected_per_token + k)] == e) used |= token_zero[(size_t) t];
                    }
                }
                int32_t z = 0;
                while (z < zero_slots && (used & (UINT64_C(1) << z))) ++z;
                if (z == zero_slots) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t t = 0; t < n_tokens; ++t) {
                    for (int64_t k = 0; k < selected_per_token; ++k) {
                        if (ids[(size_t) (t*selected_per_token + k)] == e) token_zero[(size_t) t] |= UINT64_C(1) << z;
                    }
                }
                const int32_t slot = n_slots + z;
                out.cpu.push_back({e, slot});
                out.cpu_map[e] = e;
                out.gpu_map[e] = slot;
                out.cpu_bias_map[e] = e;
                ++i;
            }
        }

        std::sort(uniq.begin(), uniq.end());
        for (int32_t e : uniq) {
            if (slots[e] >= 0 || out.cpu_map[e] >= 0) continue;
            const int32_t s = policy == kind::lru ? head : victim(il);
            if (key_of[s] >= 0) {
                const int32_t old = key_of[s];
                slot_map[key_layer(old)][key_expert(old)] = -1;
                ++out.n_eviction;
            }
            const int32_t key = make_key(il, e);
            const bool was_empty = key_of[s] < 0;
            key_of[s] = key;
            filled_real_slots += was_empty;
            slots[e] = s;
            if (policy == kind::classlru) move_class(s, class_of(key));
            else touch_lru(s);
            out.gpu_map[e] = s;
            out.gpu_bias_map[e] = e;
            out.fills.push_back({e, s});
        }
        cpu_acc[il] = next_acc;
        if (tick) clock[il] += n_tokens;
        return true;
    }
};

inline void set_lookup_geometry(ggml_tensor * lookup, int64_t selected_per_token) {
    lookup->op_params[1] = (int32_t) selected_per_token;
}

inline bool recover_selected_geometry(const ggml_tensor * lookup, int64_t n_expert,
        int64_t & selected_per_token, int64_t & n_tokens) {
    const ggml_tensor * selected = lookup->src[1];
    if (selected->type != GGML_TYPE_I32 || !ggml_is_contiguous(selected)) return false;
    const int64_t n_ids = ggml_nelements(selected);
    if (n_ids <= 0) return false;
    selected_per_token = lookup->op_params[1];
    if (selected_per_token <= 0 || selected_per_token > n_expert || n_ids % selected_per_token != 0) return false;
    n_tokens = n_ids / selected_per_token;
    return true;
}

inline bool slot_map_eligible(int64_t n_tokens, int64_t n_expert_used,
        int64_t slot_entries, int64_t n_slots, int64_t max_batch) {
    if (n_tokens <= 0 || n_tokens > max_batch || n_expert_used <= 0 ||
            slot_entries < 0 || n_slots < 0 || n_tokens > INT64_MAX/n_expert_used) return false;
    return std::min<int64_t>(n_tokens*n_expert_used, slot_entries) <= n_slots;
}

} // namespace llama_moe_cache_policy_detail
