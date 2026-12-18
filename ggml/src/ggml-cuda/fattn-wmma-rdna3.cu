#include "fattn-wmma-rdna3.cuh"
#include "fattn-common.cuh"

#if defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__)

typedef _Float16 jt_fp16x16 __attribute__((ext_vector_type(16)));
typedef float    jt_fp32x8  __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ jt_fp16x16 jt_load_fp16x16(const _Float16 * ptr) {
    union { int4 v[2]; jt_fp16x16 f; } u;
    u.v[0] = *(const int4 *)(ptr + 0);
    u.v[1] = *(const int4 *)(ptr + 8);
    return u.f;
}

template <ggml_type KV_TYPE, int D, int KV_TILE, int NTHREADS, bool TRANSPOSE>
static __device__ __forceinline__ void jt_load_kv_tile(
    const char * __restrict__ src_head,
    const int64_t nb1,
    _Float16 * __restrict__ dst_s,
    const int dst_stride,
    const int k_base,
    const int nkv,
    const int tid) {
    if constexpr (KV_TYPE == GGML_TYPE_F16) {
        constexpr int VEC_PER_ROW = D / 8;
        for (int idx = tid; idx < KV_TILE * VEC_PER_ROW; idx += NTHREADS) {
            const int r  = idx / VEC_PER_ROW;
            const int c8 = idx % VEC_PER_ROW;
            const int k_idx = k_base + r;
            union { int4 v; _Float16 h[8]; } u;
            if (k_idx < nkv) {
                u.v = *(const int4 *)(src_head + (int64_t)k_idx * nb1 + c8 * 16);
            } else {
                u.v = make_int4(0, 0, 0, 0);
            }
            if constexpr (!TRANSPOSE) {
                *(int4 *)(dst_s + r * dst_stride + c8 * 8) = u.v;
            } else {
                const int d_base = c8 * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dst_s[(d_base + i) * dst_stride + r] = u.h[i];
                }
            }
        }
    } else if constexpr (KV_TYPE == GGML_TYPE_Q8_0) {
        constexpr int BLKS_PER_ROW = D / QK8_0;
        for (int idx = tid; idx < KV_TILE * BLKS_PER_ROW; idx += NTHREADS) {
            const int r = idx / BLKS_PER_ROW;
            const int b = idx % BLKS_PER_ROW;
            const int k_idx = k_base + r;
            const int d_base = b * QK8_0;
            if (k_idx < nkv) {
                const block_q8_0 * blk = (const block_q8_0 *)(src_head + (int64_t)k_idx * nb1) + b;
                const float d = __half2float(blk->d);
                if constexpr (!TRANSPOSE) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        union { _Float16 h[8]; int4 v; } u;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            u.h[i] = (_Float16)(d * (float)blk->qs[g * 8 + i]);
                        }
                        *(int4 *)(dst_s + r * dst_stride + d_base + g * 8) = u.v;
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < QK8_0; ++i) {
                        dst_s[(d_base + i) * dst_stride + r] = (_Float16)(d * (float)blk->qs[i]);
                    }
                }
            } else {
                if constexpr (!TRANSPOSE) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        *(int4 *)(dst_s + r * dst_stride + d_base + g * 8) = make_int4(0, 0, 0, 0);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < QK8_0; ++i) {
                        dst_s[(d_base + i) * dst_stride + r] = (_Float16)0.0f;
                    }
                }
            }
        }
    } else if constexpr (KV_TYPE == GGML_TYPE_Q4_0) {
        constexpr int BLKS_PER_ROW = D / QK4_0;
        for (int idx = tid; idx < KV_TILE * BLKS_PER_ROW; idx += NTHREADS) {
            const int r = idx / BLKS_PER_ROW;
            const int b = idx % BLKS_PER_ROW;
            const int k_idx = k_base + r;
            const int d_base = b * QK4_0;
            if (k_idx < nkv) {
                const block_q4_0 * blk = (const block_q4_0 *)(src_head + (int64_t)k_idx * nb1) + b;
                const float d = __half2float(blk->d);
                if constexpr (!TRANSPOSE) {
                    union { _Float16 h[8]; int4 v; } lo0, lo1, hi0, hi1;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint8_t q0 = blk->qs[i];
                        const uint8_t q1 = blk->qs[i + 8];
                        lo0.h[i] = (_Float16)(d * (float)((int)(q0 & 0x0F) - 8));
                        hi0.h[i] = (_Float16)(d * (float)((int)(q0 >> 4)   - 8));
                        lo1.h[i] = (_Float16)(d * (float)((int)(q1 & 0x0F) - 8));
                        hi1.h[i] = (_Float16)(d * (float)((int)(q1 >> 4)   - 8));
                    }
                    *(int4 *)(dst_s + r * dst_stride + d_base +  0) = lo0.v;
                    *(int4 *)(dst_s + r * dst_stride + d_base +  8) = lo1.v;
                    *(int4 *)(dst_s + r * dst_stride + d_base + 16) = hi0.v;
                    *(int4 *)(dst_s + r * dst_stride + d_base + 24) = hi1.v;
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t q = blk->qs[i];
                        dst_s[(d_base + i)      * dst_stride + r] = (_Float16)(d * (float)((int)(q & 0x0F) - 8));
                        dst_s[(d_base + i + 16) * dst_stride + r] = (_Float16)(d * (float)((int)(q >> 4)   - 8));
                    }
                }
            } else {
                if constexpr (!TRANSPOSE) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        *(int4 *)(dst_s + r * dst_stride + d_base + g * 8) = make_int4(0, 0, 0, 0);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < QK4_0; ++i) {
                        dst_s[(d_base + i) * dst_stride + r] = (_Float16)0.0f;
                    }
                }
            }
        }
    }
}

// GQA-packed RDNA3 FP16 WMMA FlashAttention (wave32, 16x16x16 FP16->FP32 WMMA).
// For D=256 (DSPLIT=2), pairs of warps split D into two 128-dim halves so O_acc stays at 64 VGPRs (zero spill).
template <int D, ggml_type TYPE_K, ggml_type TYPE_V, int NWARPS, int DSPLIT, bool USE_SOFTCAP>
__global__ __launch_bounds__(32 * NWARPS, 1)
static void flash_attn_wmma_rdna3_kernel(
    const char * __restrict__ Q,
    const char * __restrict__ K,
    const char * __restrict__ V,
    const char * __restrict__ mask,
    const char * __restrict__ sinks,
    float      * __restrict__ dst,
    float2     * __restrict__ dst_meta,
    const float scale,
    const float max_bias,
    const float m0,
    const float m1,
    const float softcap,
    const uint32_t n_head_log2,
    const int32_t ne01, const int32_t ne02, const int32_t ne03,
    const int32_t nb01, const int32_t nb02, const int64_t nb03,
    const int32_t ne11, const int32_t ne12,
    const int32_t nb11, const int32_t nb12, const int64_t nb13,
    const int32_t nb21, const int32_t nb22, const int64_t nb23,
    const int32_t ne32, const int32_t ne33,
    const int32_t nb31, const int32_t nb32, const int64_t nb33,
    const int32_t parallel_blocks) {
#if defined(RDNA3)
    constexpr int KV_TILE = 16;
    constexpr int QWARPS  = NWARPS / DSPLIT;
    constexpr int D_SUB   = D / DSPLIT;
    constexpr int ND16    = D_SUB / 16;
    constexpr int D_PAD   = D + 8;
    constexpr int KV_PAD  = KV_TILE + 8;
    constexpr int NTHREADS = 32 * NWARPS;

    const int gqa       = ne02 / ne12;
    const int nq_gqa    = gqa * ne01;
    const int q_blk     = blockIdx.x;
    const int ip        = blockIdx.y;
    const int seq       = blockIdx.z / ne12;
    const int kv_head   = blockIdx.z - seq * ne12;

    const int lane    = threadIdx.x;
    const int warp    = threadIdx.y;
    const int tid     = warp * 32 + lane;
    const int warp_q  = warp / DSPLIT;
    const int warp_d  = warp % DSPLIT;
    const int d_off   = warp_d * D_SUB;
    const int q_col   = lane & 15;
    const int half_id = lane >> 4;

    const int q_flat   = (q_blk * QWARPS + warp_q) * 16 + q_col;
    const bool q_valid = (q_flat < nq_gqa);
    const int q_head   = kv_head * gqa + (q_valid ? (q_flat / ne01) : 0);
    const int q_tok    = q_valid ? (q_flat % ne01) : 0;

    const float slope = get_alibi_slope(max_bias, q_head, n_head_log2, m0, m1);

    __shared__ _Float16 Q_s[QWARPS * 16][D_PAD];
    __shared__ union {
        _Float16 K_s[KV_TILE][D_PAD];
        _Float16 V_t[D][KV_PAD];
    } kv_u;
    __shared__ float S_part[DSPLIT > 1 ? QWARPS : 1][DSPLIT > 1 ? 32 : 1][DSPLIT > 1 ? 8 : 1];

    // Load scaled Q into Q_s (each d-split warp loads its own D_SUB half)
    {
        _Float16 * qs_row = &Q_s[warp_q * 16 + q_col][d_off];
        if (q_valid) {
            const float * q_ptr = (const float *)(Q + nb03 * seq + nb02 * q_head + nb01 * q_tok) + d_off;
            for (int d0 = half_id; d0 < ND16; d0 += 2) {
                const float4 f0 = *(const float4 *)(q_ptr + d0 * 16 +  0);
                const float4 f1 = *(const float4 *)(q_ptr + d0 * 16 +  4);
                const float4 f2 = *(const float4 *)(q_ptr + d0 * 16 +  8);
                const float4 f3 = *(const float4 *)(q_ptr + d0 * 16 + 12);
                union { _Float16 h[8]; int4 v; } u0, u1;
                u0.h[0] = (_Float16)(f0.x * scale); u0.h[1] = (_Float16)(f0.y * scale);
                u0.h[2] = (_Float16)(f0.z * scale); u0.h[3] = (_Float16)(f0.w * scale);
                u0.h[4] = (_Float16)(f1.x * scale); u0.h[5] = (_Float16)(f1.y * scale);
                u0.h[6] = (_Float16)(f1.z * scale); u0.h[7] = (_Float16)(f1.w * scale);
                u1.h[0] = (_Float16)(f2.x * scale); u1.h[1] = (_Float16)(f2.y * scale);
                u1.h[2] = (_Float16)(f2.z * scale); u1.h[3] = (_Float16)(f2.w * scale);
                u1.h[4] = (_Float16)(f3.x * scale); u1.h[5] = (_Float16)(f3.y * scale);
                u1.h[6] = (_Float16)(f3.z * scale); u1.h[7] = (_Float16)(f3.w * scale);
                *(int4 *)(qs_row + d0 * 16 + 0) = u0.v;
                *(int4 *)(qs_row + d0 * 16 + 8) = u1.v;
            }
        } else {
            for (int d0 = half_id; d0 < ND16; d0 += 2) {
                *(int4 *)(qs_row + d0 * 16 + 0) = make_int4(0, 0, 0, 0);
                *(int4 *)(qs_row + d0 * 16 + 8) = make_int4(0, 0, 0, 0);
            }
        }
    }
    __syncthreads();

    jt_fp32x8 O_acc[ND16];
#pragma unroll
    for (int d0 = 0; d0 < ND16; ++d0) {
        O_acc[d0] = (jt_fp32x8){0, 0, 0, 0, 0, 0, 0, 0};
    }
    float kqmax = -1e30f;
    float kqsum = 0.0f;

    const int kv_tiles_total = (ne11 + KV_TILE - 1) / KV_TILE;
    const int kv_t_start = (ip * kv_tiles_total) / parallel_blocks;
    const int kv_t_end   = ((ip + 1) * kv_tiles_total) / parallel_blocks;

    const char * K_head = K + nb13 * seq + nb12 * kv_head;
    const char * V_head = V + nb23 * seq + nb22 * kv_head;
    const half * M_row  = mask
        ? (const half *)(mask + nb33 * (seq % ne33) + nb32 * (q_head % ne32) + nb31 * q_tok)
        : nullptr;
    const _Float16 * qs_my = &Q_s[warp_q * 16 + q_col][d_off];

    for (int kt = kv_t_start; kt < kv_t_end; ++kt) {
        const int k_base = kt * KV_TILE;

        // Skip KV tile entirely if all masked entries for all active queries in this block are -inf
        float m_vals[8];
        if (M_row) {
            int any_ok = 0;
            if (q_valid) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int k_idx = k_base + 2 * l + half_id;
                    const float mv = (k_idx < ne11) ? __half2float(M_row[k_idx]) : -INFINITY;
                    m_vals[l] = mv;
                    if (mv > -65000.0f) any_ok = 1;
                }
            }
            if (!__syncthreads_or(any_ok)) {
                continue;
            }
        } else {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int k_idx = k_base + 2 * l + half_id;
                m_vals[l] = (k_idx < ne11) ? 0.0f : -INFINITY;
            }
        }

        // 1. Load K tile (with inline Q8_0 / Q4_0 dequant if quantized)
        jt_load_kv_tile<TYPE_K, D, KV_TILE, NTHREADS, false>(
            K_head, nb11, &kv_u.K_s[0][0], D_PAD, k_base, ne11, tid);
        __syncthreads();

        // 2. Compute S^T = K @ Q^T
        jt_fp32x8 s = {0, 0, 0, 0, 0, 0, 0, 0};
        const _Float16 * k_row = &kv_u.K_s[q_col][d_off];
#pragma unroll
        for (int d0 = 0; d0 < ND16; ++d0) {
            const jt_fp16x16 a = jt_load_fp16x16(k_row + d0 * 16);
            const jt_fp16x16 b = jt_load_fp16x16(qs_my + d0 * 16);
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, s);
        }

        if constexpr (DSPLIT == 2) {
            if (warp_d == 1) {
#pragma unroll
                for (int l = 0; l < 8; ++l) S_part[warp_q][lane][l] = s[l];
            }
            __syncthreads();
            if (warp_d == 0) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const float sum_s = s[l] + S_part[warp_q][lane][l];
                    s[l] = sum_s;
                    S_part[warp_q][lane][l] = sum_s;
                }
            }
            __syncthreads();
            if (warp_d == 1) {
#pragma unroll
                for (int l = 0; l < 8; ++l) s[l] = S_part[warp_q][lane][l];
            }
        } else {
            __syncthreads();
        }

        // 3. Load V tile transposed into kv_u.V_t[d][k]
        jt_load_kv_tile<TYPE_V, D, KV_TILE, NTHREADS, true>(
            V_head, nb21, &kv_u.V_t[0][0], KV_PAD, k_base, ne11, tid);

        // 4. Softcap + mask + exact FP32 online softmax (1 shfl_xor(16), zero LDS!)
        float m_tile = -1e30f;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            float v = s[l];
            if constexpr (USE_SOFTCAP) {
                v = softcap * tanhf(v);
            }
            const float mv = m_vals[l];
            v += (mv > -65000.0f) ? (slope * mv) : -INFINITY;
            s[l] = v;
            m_tile = fmaxf(m_tile, v);
        }

        const float m_other = __shfl_xor(m_tile, 16, 32);
        const float m_cand  = fmaxf(m_tile, m_other);
        const float m_new   = fmaxf(kqmax, m_cand);
        const float rescale = (kqmax > -1e29f && m_new > -1e29f) ? __expf(kqmax - m_new) : 0.0f;
        kqsum *= rescale;
        kqmax  = m_new;
#pragma unroll
        for (int d0 = 0; d0 < ND16; ++d0) {
#pragma unroll
            for (int l = 0; l < 8; ++l) O_acc[d0][l] *= rescale;
        }

        union { _Float16 h[8]; uint32_t u[4]; } my_p, ot_p;
        float sum_local = 0.0f;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const float p = (s[l] > -1e29f && m_new > -1e29f) ? __expf(s[l] - m_new) : 0.0f;
            sum_local += p;
            my_p.h[l] = (_Float16)p;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ot_p.u[i] = __shfl_xor(my_p.u[i], 16, 32);
        }
        jt_fp16x16 P_reg;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            P_reg[2 * l + 0] = (half_id == 0) ? my_p.h[l] : ot_p.h[l];
            P_reg[2 * l + 1] = (half_id == 0) ? ot_p.h[l] : my_p.h[l];
        }
        kqsum += sum_local + __shfl_xor(sum_local, 16, 32);

        __syncthreads();

        // 5. O^T += V^T @ P^T (128-bit LDS reads from V_t[d][0..15])
#pragma unroll
        for (int d0 = 0; d0 < ND16; ++d0) {
            const _Float16 * v_row = &kv_u.V_t[d_off + d0 * 16 + q_col][0];
            const jt_fp16x16 a_v = jt_load_fp16x16(v_row);
            O_acc[d0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_v, P_reg, O_acc[d0]);
        }
        __syncthreads();
    }

    // Optional attention sinks (applied once on ip == 0)
    if (sinks && ip == 0 && q_valid) {
        const float sink = ((const float *)sinks)[q_head];
        const float m_new = fmaxf(kqmax, sink);
        const float rescale = (kqmax > -1e29f) ? __expf(kqmax - m_new) : 0.0f;
        kqsum = kqsum * rescale + __expf(sink - m_new);
        kqmax = m_new;
#pragma unroll
        for (int d0 = 0; d0 < ND16; ++d0) {
#pragma unroll
            for (int l = 0; l < 8; ++l) O_acc[d0][l] *= rescale;
        }
    }

    if (q_valid) {
        const int64_t row_idx = ((int64_t)seq * ne01 + q_tok) * ne02 + q_head;
        if (parallel_blocks == 1) {
            const float inv = (kqsum > 0.0f) ? (1.0f / kqsum) : 0.0f;
            float * out_ptr = dst + row_idx * D + d_off;
#pragma unroll
            for (int d0 = 0; d0 < ND16; ++d0) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    out_ptr[d0 * 16 + 2 * l + half_id] = O_acc[d0][l] * inv;
                }
            }
        } else {
            float * out_ptr = dst + (row_idx * parallel_blocks + ip) * D + d_off;
#pragma unroll
            for (int d0 = 0; d0 < ND16; ++d0) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    out_ptr[d0 * 16 + 2 * l + half_id] = O_acc[d0][l];
                }
            }
            if (half_id == 0 && warp_d == 0) {
                dst_meta[row_idx * parallel_blocks + ip] = make_float2(kqmax, kqsum);
            }
        }
    }
#else
    (void)Q; (void)K; (void)V; (void)mask; (void)sinks; (void)dst; (void)dst_meta;
    (void)scale; (void)max_bias; (void)m0; (void)m1; (void)softcap; (void)n_head_log2;
    (void)ne01; (void)ne02; (void)ne03; (void)nb01; (void)nb02; (void)nb03;
    (void)ne11; (void)ne12; (void)nb11; (void)nb12; (void)nb13;
    (void)nb21; (void)nb22; (void)nb23; (void)ne32; (void)ne33;
    (void)nb31; (void)nb32; (void)nb33; (void)parallel_blocks;
    NO_DEVICE_CODE;
#endif
}

template <int D>
static __global__ void flash_attn_wmma_rdna3_combine(
    const float  * __restrict__ parts,
    const float2 * __restrict__ meta,
    float        * __restrict__ dst,
    const int n_rows,
    const int parallel_blocks) {
    const int row = blockIdx.x;
    const int d   = threadIdx.x;
    if (row >= n_rows || d >= D) return;

    float m = -1e30f;
    for (int p = 0; p < parallel_blocks; ++p) {
        m = fmaxf(m, meta[(int64_t)row * parallel_blocks + p].x);
    }
    float num = 0.0f;
    float den = 0.0f;
    for (int p = 0; p < parallel_blocks; ++p) {
        const float2 mt = meta[(int64_t)row * parallel_blocks + p];
        const float s = (mt.x > -1e29f && m > -1e29f) ? __expf(mt.x - m) : 0.0f;
        num += s * parts[((int64_t)row * parallel_blocks + p) * D + d];
        den += s * mt.y;
    }
    dst[(int64_t)row * D + d] = (den > 0.0f) ? (num / den) : 0.0f;
}

template <int D, ggml_type TYPE_K, ggml_type TYPE_V, bool USE_SOFTCAP>
static void launch_fattn_wmma_rdna3(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    const int id  = ctx.device;
    const int nsm = ggml_cuda_info().devices[id].nsm;
    cudaStream_t stream = ctx.stream();

    constexpr int DSPLIT = (D == 256) ? 2 : 1;
    constexpr int NWARPS = 4;
    constexpr int QWARPS = NWARPS / DSPLIT;

    const int gqa       = (int)(Q->ne[2] / K->ne[2]);
    const int nq_gqa    = gqa * (int)Q->ne[1];
    const int q_blocks  = (nq_gqa + QWARPS * 16 - 1) / (QWARPS * 16);
    const int kv_tiles  = ((int)K->ne[1] + 15) / 16;
    const int base_blks = q_blocks * (int)K->ne[2] * (int)Q->ne[3];

    int parallel_blocks = 1;
    if (kv_tiles >= 4 && base_blks < nsm * 2) {
        int want = (nsm * 2 + base_blks - 1) / base_blks;
        parallel_blocks = std::min(std::min(want, kv_tiles / 2), 32);
        if (parallel_blocks < 1) parallel_blocks = 1;
    }

    ggml_cuda_pool & pool = ctx.pool();
    ggml_cuda_pool_alloc<float>  dst_tmp(pool);
    ggml_cuda_pool_alloc<float2> dst_meta(pool);
    const int64_t n_rows = Q->ne[1] * Q->ne[2] * Q->ne[3];
    if (parallel_blocks > 1) {
        dst_tmp.alloc((size_t)n_rows * parallel_blocks * D);
        dst_meta.alloc((size_t)n_rows * parallel_blocks);
    }

    float scale    = 1.0f;
    float max_bias = 0.0f;
    float softcap  = 0.0f;
    memcpy(&scale,    (const float *)dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *)dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *)dst->op_params + 2, sizeof(float));
    if (softcap != 0.0f) {
        scale /= softcap;
    }

    const uint32_t n_head      = (uint32_t)Q->ne[2];
    const uint32_t n_head_log2 = 1u << (uint32_t)floorf(log2f((float)n_head));
    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    const dim3 grid(q_blocks, parallel_blocks, (uint32_t)(K->ne[2] * Q->ne[3]));
    const dim3 block(32, NWARPS, 1);

    flash_attn_wmma_rdna3_kernel<D, TYPE_K, TYPE_V, NWARPS, DSPLIT, USE_SOFTCAP><<<grid, block, 0, stream>>>(
        (const char *)Q->data,
        (const char *)K->data,
        (const char *)V->data,
        mask  ? (const char *)mask->data  : nullptr,
        sinks ? (const char *)sinks->data : nullptr,
        parallel_blocks > 1 ? dst_tmp.ptr : (float *)dst->data,
        dst_meta.ptr,
        scale, max_bias, m0, m1, softcap, n_head_log2,
        (int32_t)Q->ne[1], (int32_t)Q->ne[2], (int32_t)Q->ne[3],
        (int32_t)Q->nb[1], (int32_t)Q->nb[2], (int64_t)Q->nb[3],
        (int32_t)K->ne[1], (int32_t)K->ne[2],
        (int32_t)K->nb[1], (int32_t)K->nb[2], (int64_t)K->nb[3],
        (int32_t)V->nb[1], (int32_t)V->nb[2], (int64_t)V->nb[3],
        mask ? (int32_t)mask->ne[2] : 1, mask ? (int32_t)mask->ne[3] : 1,
        mask ? (int32_t)mask->nb[1] : 0, mask ? (int32_t)mask->nb[2] : 0, mask ? (int64_t)mask->nb[3] : 0,
        parallel_blocks);
    CUDA_CHECK(cudaGetLastError());

    if (parallel_blocks > 1) {
        flash_attn_wmma_rdna3_combine<D><<<(uint32_t)n_rows, D, 0, stream>>>(
            dst_tmp.ptr, dst_meta.ptr, (float *)dst->data, (int)n_rows, parallel_blocks);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int D, ggml_type TYPE_K, ggml_type TYPE_V>
static void dispatch_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    float softcap = 0.0f;
    memcpy(&softcap, (const float *)dst->op_params + 2, sizeof(float));
    if (softcap == 0.0f) {
        launch_fattn_wmma_rdna3<D, TYPE_K, TYPE_V, false>(ctx, dst);
    } else {
        launch_fattn_wmma_rdna3<D, TYPE_K, TYPE_V, true>(ctx, dst);
    }
}

bool ggml_cuda_fattn_wmma_rdna3_is_supported([[maybe_unused]] ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (cc < CC_RDNA3) return false;
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    if (dst->src[6]) return false; // relative bias handled by vec_f32
    if (Q->ne[0] != K->ne[0] || K->ne[0] != V->ne[0]) return false;
    if (Q->ne[0] != 64 && Q->ne[0] != 128 && Q->ne[0] != 256) return false;
    if (K->type != V->type) return false;
    if (K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0 && K->type != GGML_TYPE_Q4_0) return false;
    if (Q->ne[2] % K->ne[2] != 0) return false;
    return true;
}

void ggml_cuda_flash_attn_ext_wmma_rdna3(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const int D = (int)Q->ne[0];
    if (D == 64) {
        if (K->type == GGML_TYPE_F16)  { dispatch_softcap<64,  GGML_TYPE_F16,  GGML_TYPE_F16 >(ctx, dst); return; }
        if (K->type == GGML_TYPE_Q8_0) { dispatch_softcap<64,  GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst); return; }
        if (K->type == GGML_TYPE_Q4_0) { dispatch_softcap<64,  GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>(ctx, dst); return; }
    } else if (D == 128) {
        if (K->type == GGML_TYPE_F16)  { dispatch_softcap<128, GGML_TYPE_F16,  GGML_TYPE_F16 >(ctx, dst); return; }
        if (K->type == GGML_TYPE_Q8_0) { dispatch_softcap<128, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst); return; }
        if (K->type == GGML_TYPE_Q4_0) { dispatch_softcap<128, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>(ctx, dst); return; }
    } else if (D == 256) {
        if (K->type == GGML_TYPE_F16)  { dispatch_softcap<256, GGML_TYPE_F16,  GGML_TYPE_F16 >(ctx, dst); return; }
        if (K->type == GGML_TYPE_Q8_0) { dispatch_softcap<256, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst); return; }
        if (K->type == GGML_TYPE_Q4_0) { dispatch_softcap<256, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>(ctx, dst); return; }
    }
    GGML_ABORT("fattn_wmma_rdna3: unsupported shape D=%d type=%s", D, ggml_type_name(K->type));
}

#else

bool ggml_cuda_fattn_wmma_rdna3_is_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    return false;
}

void ggml_cuda_flash_attn_ext_wmma_rdna3(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("fattn_wmma_rdna3 unavailable");
}

#endif
