// Expert-grouped batched MoE MMVQ for small batches (T=2..16).
// Splits big expert hubs into <=4 token chunks (MOE_GRP_MAX_TOK=4) to keep L2 warm,
// specializes CNT=1..4 at compile time, and uses a direct 2D grid with 64-reg cap
// (__launch_bounds__(128, 8)) for decent SM occupancy without integer divs in the grid map.

#include "mmvq_moe_grouped.cuh"
#include "vecdotq.cuh"
#include "unary.cuh"

#include <algorithm>
#include <cmath>

static constexpr int MOE_GRP_ROWS_PER_BLOCK = 4;  // 1 warp per row
#if defined(GGML_USE_HIPBLAS) && defined(__HIP_PLATFORM_AMD__)
static constexpr int MOE_GRP_MIN_BLOCKS     = 4;  // 16 waves/CU on RDNA3
#else
static constexpr int MOE_GRP_MIN_BLOCKS     = 8;  // keeps regs <= 64
#endif
static constexpr int MOE_GRP_GRID_Y_CAP     = 16;

// single-CTA gpu grouping (drops -1 sentinels, stays cuda-graph safe)
__launch_bounds__(256, 1)
static __global__ void moe_group_ids_kernel(
    const char * __restrict__ ids, const uint64_t ids_nb0, const uint64_t ids_nb1,
    const int K, const int Ny, moe_grouped_meta * __restrict__ meta) {

    __shared__ int32_t s_slot[MOE_GRP_MAX_GROUPS];
    __shared__ int32_t s_warp_tot[8];

    const int tid = threadIdx.x;
    const int N   = K * Ny;

    if (tid < N) {
        const int t = tid / K;
        const int k = tid % K;
        s_slot[tid] = *(const int32_t *)(ids + (uint64_t)t * ids_nb1 + (uint64_t)k * ids_nb0);
    }
    __syncthreads();

    const int my_slot = (tid < N) ? s_slot[tid] : -1;
    int prev_matches = 0;
    if (my_slot >= 0) {
        for (int j = 0; j < tid; ++j) {
            prev_matches += (s_slot[j] == my_slot);
        }
    }

    const bool is_head = (my_slot >= 0 && (prev_matches & (MOE_GRP_MAX_TOK - 1)) == 0);
    const int warp = tid >> 5;
    const int lane = tid & 31;
#if defined(__HIP_PLATFORM_AMD__)
    const uint64_t raw_mask = __ballot(is_head);
    const uint32_t mask = (warpSize == 64 && (tid & 32)) ? (uint32_t)(raw_mask >> 32) : (uint32_t)raw_mask;
#else
    const uint32_t mask = (uint32_t)__ballot_sync(0xFFFFFFFFu, is_head);
#endif
    const int lane_excl = __popc(mask & ((1u << lane) - 1u));
    if (lane == 0) {
        s_warp_tot[warp] = __popc(mask);
    }
    __syncthreads();

    const int nwarps = blockDim.x >> 5;
    if (tid == 0) {
        int acc = 0;
        for (int w = 0; w < nwarps; ++w) {
            const int c = s_warp_tot[w];
            s_warp_tot[w] = acc;
            acc += c;
        }
        meta->n_groups = acc;
    }
    __syncthreads();

    if (is_head) {
        const int g = s_warp_tot[warp] + lane_excl;
        meta->slot_id[g] = my_slot;
        int cnt = 0;
        for (int j = tid; j < N && cnt < MOE_GRP_MAX_TOK; ++j) {
            if (s_slot[j] == my_slot) {
                meta->tok_idx[g][cnt]  = (uint8_t)(j / K);
                meta->pair_idx[g][cnt] = (uint8_t)j;
                ++cnt;
            }
        }
        meta->count[g] = (uint8_t)cnt;
    }
}

void ggml_cuda_moe_group_ids(
    const char * ids_data, uint64_t ids_nb0, uint64_t ids_nb1,
    int n_ids, int Ny, moe_grouped_meta * meta, cudaStream_t stream) {
    const int N = n_ids * Ny;
    GGML_ASSERT(N <= MOE_GRP_MAX_GROUPS);
    const int nthreads = (N <= 128) ? 128 : 256;
    moe_group_ids_kernel<<<1, nthreads, 0, stream>>>(ids_data, ids_nb0, ids_nb1, n_ids, Ny, meta);
}

// multi-token dot products (load & dequant weight once for CNT=1..4 tokens)
static constexpr __host__ __device__ int moe_grp_vdr(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0    : return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0    : return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K    : return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K    : return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K    : return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K    : return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K    : return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS : return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS  : return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S   : return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS : return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S   : return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ1_S   : return VDR_IQ1_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ1_M   : return VDR_IQ1_M_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL  : return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4   : return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS  : return VDR_IQ4_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ1_KT  : return 4;
        default                : return 1;
    }
}

typedef float (*moe_grp_vec_dot_t)(const void * __restrict__, const block_q8_1 * __restrict__, const int &, const int &);

static constexpr __device__ moe_grp_vec_dot_t moe_grp_get_vec_dot(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0   : return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q8_0   : return vec_dot_q8_0_q8_1;
        case GGML_TYPE_Q5_K   : return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K   : return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XS : return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ3_S  : return vec_dot_iq3_s_q8_1;
        case GGML_TYPE_MXFP4  : return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_IQ4_XS : return vec_dot_iq4_xs_q8_1;
        default               : return nullptr;
    }
}

template <ggml_type type, int CNT>
struct moe_vec_dot_multi {
    static __device__ __forceinline__ void accumulate(
        const void * __restrict__ row_ptr, const block_q8_1 * __restrict__ y,
        const int (&y_off)[CNT], const int kbx, const int kby, const int kqs, float (&acc)[CNT]) {
        constexpr moe_grp_vec_dot_t fn = moe_grp_get_vec_dot(type);
#pragma unroll
        for (int m = 0; m < CNT; ++m) {
            acc[m] += fn(row_ptr, y + y_off[m] + kby, kbx, kqs);
        }
    }
};

template <int CNT>
struct moe_vec_dot_multi<GGML_TYPE_IQ2_XXS, CNT> {
    static __device__ __forceinline__ void accumulate(
        const void * __restrict__ row_ptr, const block_q8_1 * __restrict__ y,
        const int (&y_off)[CNT], const int kbx, const int kby, const int kqs, float (&acc)[CNT]) {

        const block_iq2_xxs * bq2 = (const block_iq2_xxs *) row_ptr + kbx;
        const int q2 = get_int_b2(bq2->qs, kqs);
        const uint8_t * aux8 = (const uint8_t *) &q2;
        const uint32_t aux32 = get_int_b2(bq2->qs, kqs + 1);
        const int bq8_k = kby + (kqs / 2);

        int sumi[CNT];
#pragma unroll
        for (int m = 0; m < CNT; ++m) sumi[m] = 0;

#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 grid_pos = ((const uint2 *) iq2xxs_grid)[aux8[k0/2]];
            const uint32_t signs = jt_unpack_ksigns(aux32 >> (7*k0/2));
            const int signs0 = __vcmpne4(signs & 0x08040201u, 0);
            const int grid0  = __vsub4(grid_pos.x ^ signs0, signs0);
            const int signs1 = __vcmpne4(signs & 0x80402010u, 0);
            const int grid1  = __vsub4(grid_pos.y ^ signs1, signs1);

#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const block_q8_1 * bq8 = y + y_off[m] + bq8_k;
                sumi[m] = ggml_cuda_dp4a(grid0, get_int_b4(bq8->qs, k0 + 0), sumi[m]);
                sumi[m] = ggml_cuda_dp4a(grid1, get_int_b4(bq8->qs, k0 + 1), sumi[m]);
            }
        }

        const int ls = aux32 >> 28;
        const float d_w = __half2float(bq2->d);
#pragma unroll
        for (int m = 0; m < CNT; ++m) {
            const int s = (ls * sumi[m] + sumi[m] / 2) / 4;
            acc[m] += (d_w * __low2float(y[y_off[m] + bq8_k].ds)) * s;
        }
    }
};

template <int CNT>
struct moe_vec_dot_multi<GGML_TYPE_IQ2_S, CNT> {
    static __device__ __forceinline__ void accumulate(
        const void * __restrict__ row_ptr, const block_q8_1 * __restrict__ y,
        const int (&y_off)[CNT], const int kbx, const int kby, const int kqs, float (&acc)[CNT]) {

        const block_iq2_s * bq2 = (const block_iq2_s *) row_ptr + kbx;
        const uint32_t qs_packed = get_int_b2(bq2->qs, kqs / 2);
        const int qh = bq2->qh[kqs / 2];
        const uint32_t signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + kqs / 2);
        const int ls0 = bq2->scales[kqs / 2] & 0x0F;
        const int ls1 = bq2->scales[kqs / 2] >> 4;
        const int bq8_k = kby + (kqs / 2);

        int sumi0[CNT];
        int sumi1[CNT];
#pragma unroll
        for (int m = 0; m < CNT; ++m) { sumi0[m] = 0; sumi1[m] = 0; }

#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int * grid_pos = (const int *)(iq2s_grid + (((qs_packed >> (4*l0)) & 0xFF) | ((qh << (8 - l0)) & 0x300)));
            const uint32_t signs_l = signs_packed_32 >> (4*l0);
            const int signs0 = __vcmpne4(((signs_l & 0x03) << 7) | ((signs_l & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((signs_l & 0x30) << 3) | ((signs_l & 0xC0) << 17), 0x00000000);
            const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
            const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);

#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const block_q8_1 * bq8 = y + y_off[m] + bq8_k;
                const int u0 = get_int_b4(bq8->qs, l0 + 0);
                const int u1 = get_int_b4(bq8->qs, l0 + 1);
                if (l0 < 4) {
                    sumi0[m] = ggml_cuda_dp4a(grid_l, u0, sumi0[m]);
                    sumi0[m] = ggml_cuda_dp4a(grid_h, u1, sumi0[m]);
                } else {
                    sumi1[m] = ggml_cuda_dp4a(grid_l, u0, sumi1[m]);
                    sumi1[m] = ggml_cuda_dp4a(grid_h, u1, sumi1[m]);
                }
            }
        }

        const float d_w = __half2float(bq2->d);
#pragma unroll
        for (int m = 0; m < CNT; ++m) {
            const int sumi = (sumi0[m] * ls0 + sumi1[m] * ls1 + (sumi0[m] + sumi1[m]) / 2) / 4;
            acc[m] += (d_w * __low2float(y[y_off[m] + bq8_k].ds)) * sumi;
        }
    }
};

template <int CNT>
struct moe_vec_dot_multi<GGML_TYPE_Q2_K, CNT> {
    static __device__ __forceinline__ void accumulate(
        const void * __restrict__ row_ptr, const block_q8_1 * __restrict__ y,
        const int (&y_off)[CNT], const int kbx, const int kby, const int kqs, float (&acc)[CNT]) {

        const block_q2_K * bq2_K = (const block_q2_K *) row_ptr + kbx;
        const int bq8_offset   = QR2_K * (kqs / QI8_1);
        const int scale_offset = kqs - kqs % QI8_1 + (kqs % QI8_1) / (QI8_1 / 2);
        const uint8_t * scales = bq2_K->scales + scale_offset;
        const int v = get_int_b4(bq2_K->qs, kqs);
        const int q8_i32 = kqs % QI8_1;

        float sumf_d[CNT], sumf_m[CNT];
#pragma unroll
        for (int m = 0; m < CNT; ++m) { sumf_d[m] = 0.0f; sumf_m[m] = 0.0f; }

#pragma unroll
        for (int i = 0; i < QR2_K; ++i) {
            const int sc    = scales[2*i];
            const int sc_lo = sc & 0xF;
            const int vi    = (v >> (2*i)) & 0x03030303;
            int mv = sc >> 4; mv |= mv << 8; mv |= mv << 16;
            const int bq8_k = kby + bq8_offset + i;
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const block_q8_1 * bq8 = y + y_off[m] + bq8_k;
                const int u = get_int_b4(bq8->qs, q8_i32);
                const float d8 = __low2float(bq8->ds);
                sumf_d[m] += d8 * (ggml_cuda_dp4a(vi, u, 0) * sc_lo);
                sumf_m[m] += d8 * ggml_cuda_dp4a(mv, u, 0);
            }
        }
        const float2 dm2f = __half22float2(bq2_K->dm);
#pragma unroll
        for (int m = 0; m < CNT; ++m) {
            acc[m] += dm2f.x * sumf_d[m] - dm2f.y * sumf_m[m];
        }
    }
};

template <int CNT>
struct moe_vec_dot_multi<GGML_TYPE_Q3_K, CNT> {
    static __device__ __forceinline__ void accumulate(
        const void * __restrict__ row_ptr, const block_q8_1 * __restrict__ y,
        const int (&y_off)[CNT], const int kbx, const int kby, const int kqs, float (&acc)[CNT]) {

        const block_q3_K * bq3_K = (const block_q3_K *) row_ptr + kbx;
        const int bq8_offset   = QR3_K * (kqs / (QI3_K / 2));
        const int scale_offset = kqs - kqs % QI8_1 + (kqs % QI8_1) / (QI8_1 / 2);
        const float d3 = bq3_K->d;
        const int vl = get_int_b2(bq3_K->qs, kqs);
        const int vh = ~get_int_b2(bq3_K->hmask, kqs % (QI3_K / 2)) >> bq8_offset;
        const int q8_i32 = kqs % QI8_1;

        float sumf[CNT];
#pragma unroll
        for (int m = 0; m < CNT; ++m) sumf[m] = 0.0f;

#pragma unroll
        for (int i = 0; i < QR3_K; ++i) {
            const int isc = scale_offset + 2*i;
            const int sc_low  = (bq3_K->scales[isc % (QK_K / 32)] >> (4 * (isc / (QK_K / 32)))) & 0xF;
            const int sc_high = ((bq3_K->scales[(QK_K / 32) + (isc % (QK_K / 64))] >> (2 * (isc / (QK_K / 64)))) & 3) << 4;
            const int sc  = (sc_low | sc_high) - 32;
            const int vi  = __vsubss4((vl >> (2*i)) & 0x03030303, ((vh >> i) << 2) & 0x04040404);
            const int bq8_k = kby + bq8_offset + i;
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const block_q8_1 * bq8 = y + y_off[m] + bq8_k;
                sumf[m] += __low2float(bq8->ds) * (ggml_cuda_dp4a(vi, get_int_b4(bq8->qs, q8_i32), 0) * sc);
            }
        }
#pragma unroll
        for (int m = 0; m < CNT; ++m) acc[m] += d3 * sumf[m];
    }
};

template <int CNT>
struct moe_vec_dot_multi<GGML_TYPE_Q4_K, CNT> {
    static __device__ __forceinline__ void accumulate(
        const void * __restrict__ row_ptr, const block_q8_1 * __restrict__ y,
        const int (&y_off)[CNT], const int kbx, const int kby, const int kqs, float (&acc)[CNT]) {

        const block_q4_K * bq4_K = (const block_q4_K *) row_ptr + kbx;
        const int bq8_offset = QR4_K * ((kqs / 2) / (QI8_1 / 2));
        const int q8_off = (kqs / 2) % 4;
        const int * q4 = (const int *)(bq4_K->qs + 16 * bq8_offset + 4 * q8_off);
        const int v0 = q4[0], v1 = q4[4];

        const uint16_t * scales = (const uint16_t *) bq4_K->scales;
        uint16_t aux[2];
        const int j = bq8_offset / 2;
        if (j < 2) {
            aux[0] = scales[j + 0] & 0x3f3f;
            aux[1] = scales[j + 2] & 0x3f3f;
        } else {
            aux[0] = ((scales[j + 2] >> 0) & 0x0f0f) | ((scales[j - 2] & 0xc0c0) >> 2);
            aux[1] = ((scales[j + 2] >> 4) & 0x0f0f) | ((scales[j - 0] & 0xc0c0) >> 2);
        }
        const uint8_t * sc = (const uint8_t *) aux;
        const uint8_t * mv = sc + 2;

        float sumf_d[CNT], sumf_m[CNT];
#pragma unroll
        for (int m = 0; m < CNT; ++m) { sumf_d[m] = 0.0f; sumf_m[m] = 0.0f; }

#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            const int v0i = (v0 >> (4*i)) & 0x0F0F0F0F;
            const int v1i = (v1 >> (4*i)) & 0x0F0F0F0F;
            const int bq8_k = kby + bq8_offset + i;
            const int sci = sc[i], mvi = mv[i];
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const block_q8_1 * bq8i = y + y_off[m] + bq8_k;
                const float d8 = __low2float(bq8i->ds);
                const int * q8 = (const int *) bq8i->qs + q8_off;
                sumf_d[m] += d8 * (ggml_cuda_dp4a(v1i, q8[4], ggml_cuda_dp4a(v0i, q8[0], 0)) * sci);
                sumf_m[m] += d8 * (ggml_cuda_dp4a(0x01010101, q8[4], ggml_cuda_dp4a(0x01010101, q8[0], 0)) * mvi);
            }
        }
        const float2 dm4f = __half22float2(bq4_K->dm);
#pragma unroll
        for (int m = 0; m < CNT; ++m) acc[m] += dm4f.x * sumf_d[m] - dm4f.y * sumf_m[m];
    }
};

template <int CNT>
struct moe_vec_dot_multi<GGML_TYPE_IQ1_S, CNT> {
    static __device__ __forceinline__ void accumulate(
        const void * __restrict__ row_ptr, const block_q8_1 * __restrict__ y,
        const int (&y_off)[CNT], const int kbx, const int kby, const int kqs, float (&acc)[CNT]) {

        const block_iq1_s * bq1 = (const block_iq1_s *) row_ptr + kbx;
        const uint32_t qs_packed = get_int_b2(bq1->qs, kqs);
        const int qh = bq1->qh[kqs];
        const int bq8_k = kby + kqs;

        int sumi[CNT];
#pragma unroll
        for (int m = 0; m < CNT; ++m) sumi[m] = 0;

#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int grid  = iq1s_grid_gpu[((qs_packed >> (4*l0)) & 0xFF) | (((qh >> 3*(l0/2)) & 0x07) << 8)];
            const int grid0 = (grid >> 0) & 0x0F0F0F0F;
            const int grid1 = (grid >> 4) & 0x0F0F0F0F;
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const block_q8_1 * bq8 = y + y_off[m] + bq8_k;
                sumi[m] = ggml_cuda_dp4a(grid0, get_int_b4(bq8->qs, l0 + 0), sumi[m]);
                sumi[m] = ggml_cuda_dp4a(grid1, get_int_b4(bq8->qs, l0 + 1), sumi[m]);
            }
        }
        const float d1q   = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
        const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
#pragma unroll
        for (int m = 0; m < CNT; ++m) {
            const float2 ds = __half22float2(y[y_off[m] + bq8_k].ds);
            acc[m] += d1q * (ds.x * sumi[m] + ds.y * delta);
        }
    }
};

template <int CNT>
struct moe_vec_dot_multi<GGML_TYPE_IQ1_M, CNT> {
    static __device__ __forceinline__ void accumulate(
        const void * __restrict__ row_ptr, const block_q8_1 * __restrict__ y,
        const int (&y_off)[CNT], const int kbx, const int kby, const int kqs, float (&acc)[CNT]) {

        const block_iq1_m * bq1 = (const block_iq1_m *) row_ptr + kbx;
        const int qs_packed = get_int_b4(bq1->qs, kqs);
        const uint8_t * qs  = (const uint8_t *) &qs_packed;
        const int bq8_k = kby + kqs;

        int sumi0[CNT], sumi1[CNT];
        float sumf0[CNT], sumf1[CNT];
#pragma unroll
        for (int m = 0; m < CNT; ++m) { sumi0[m] = 0; sumi1[m] = 0; sumf0[m] = 0.0f; sumf1[m] = 0.0f; }

#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int qhl   = bq1->qh[2*kqs + l0/4] >> (4 * ((l0/2) % 2));
            const int grid  = iq1s_grid_gpu[qs[l0/2] | ((qhl & 0x07) << 8)];
            const int grid0 = (grid >> 0) & 0x0F0F0F0F;
            const int grid1 = (grid >> 4) & 0x0F0F0F0F;
            const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const block_q8_1 * bq8 = y + y_off[m] + bq8_k;
                const int u0 = get_int_b4(bq8->qs, l0 + 0);
                const int u1 = get_int_b4(bq8->qs, l0 + 1);
                int sumy = ggml_cuda_dp4a(u1, 0x01010101, ggml_cuda_dp4a(u0, 0x01010101, 0));
                if (l0 < 4) {
                    sumi0[m] = ggml_cuda_dp4a(grid1, u1, ggml_cuda_dp4a(grid0, u0, sumi0[m]));
                    sumf0[m] += delta * sumy;
                } else {
                    sumi1[m] = ggml_cuda_dp4a(grid1, u1, ggml_cuda_dp4a(grid0, u0, sumi1[m]));
                    sumf1[m] += delta * sumy;
                }
            }
        }
        const uint16_t * sc = (const uint16_t *) bq1->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        const float d_w = __half2float(scale.f16);
        const int tmp_sc = sc[kqs / 2] >> (6 * (kqs % 2));
        const int sc0 = 2 * ((tmp_sc >> 0) & 0x07) + 1;
        const int sc1 = 2 * ((tmp_sc >> 3) & 0x07) + 1;
#pragma unroll
        for (int m = 0; m < CNT; ++m) {
            const float d = d_w * __low2float(y[y_off[m] + bq8_k].ds);
            acc[m] += d * ((sumi0[m] + sumf0[m]) * sc0 + (sumi1[m] + sumf1[m]) * sc1);
        }
    }
};

template <int CNT>
struct moe_vec_dot_multi<GGML_TYPE_IQ4_NL, CNT> {
    static __device__ __forceinline__ void accumulate(
        const void * __restrict__ row_ptr, const block_q8_1 * __restrict__ y,
        const int (&y_off)[CNT], const int kbx, const int kby, const int kqs, float (&acc)[CNT]) {

        const block_iq4_nl * bq4 = (const block_iq4_nl *) row_ptr + kbx;
        int sumi[CNT];
#pragma unroll
        for (int m = 0; m < CNT; ++m) sumi[m] = 0;

#pragma unroll
        for (int l = 0; l < VDR_Q4_0_Q8_1_MMVQ; ++l) {
            const int2 v = get_int_from_table_16(get_int_b2(bq4->qs, kqs + l));
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const int * q8 = (const int *) y[y_off[m] + kby].qs + kqs;
                sumi[m] = ggml_cuda_dp4a(v.y, q8[l + 4], ggml_cuda_dp4a(v.x, q8[l + 0], sumi[m]));
            }
        }
        const float d_w = __half2float(bq4->d);
#pragma unroll
        for (int m = 0; m < CNT; ++m) {
            acc[m] += (d_w * __low2float(y[y_off[m] + kby].ds)) * sumi[m];
        }
    }
};

// iq1_kt - amortize the 8x LCG dequant across all CNT tokens
template <int CNT>
static __device__ __forceinline__ void moe_vec_dot_iq1_kt_multi_impl(
    const float scale, const uint8_t * sh, const uint8_t * ql, const uint8_t * qh,
    const block_q8_1 * __restrict__ y, const int (&y_off)[CNT],
    const int kby, const int ib32, float (&acc)[CNT]) {

    constexpr uint32_t ka = 0xCBAC1FED;
    constexpr uint32_t km = 0x3f3f3f3f;

    const int ls = iq4k_values[sh[ib32] & 0xf];
    const float dl = scale * ls;
    const int bq8_k = kby + ib32;

    int sumi[CNT];
#pragma unroll
    for (int m = 0; m < CNT; ++m) sumi[m] = 0;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t val = ql[4*ib32 + j] + 4096
                     + ((qh[4*(ib32%4) + j] << (8 - 4*(ib32/4))) & 0xf00)
                     + ((sh[ib32] << (8 - j)) & 0x1000);
        int v4_0 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            val *= ka;
            v4_0 |= (ggml_cuda_dp4a(val & km, 0x01010101, -126) & 0xff) << (8*k);
        }
        int v4_1 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            val *= ka;
            v4_1 |= (ggml_cuda_dp4a(val & km, 0x01010101, -126) & 0xff) << (8*k);
        }
#pragma unroll
        for (int m = 0; m < CNT; ++m) {
            const int32_t * q8 = (const int32_t *) y[y_off[m] + bq8_k].qs;
            sumi[m] = ggml_cuda_dp4a(v4_1, q8[2*j + 1], ggml_cuda_dp4a(v4_0, q8[2*j + 0], sumi[m]));
        }
    }
#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        acc[m] += dl * __low2float(y[y_off[m] + bq8_k].ds) * sumi[m];
    }
}

template <int CNT>
struct moe_vec_dot_multi<GGML_TYPE_IQ1_KT, CNT> {
    static __device__ __forceinline__ void accumulate(
        const void * __restrict__ row_ptr, const block_q8_1 * __restrict__ y,
        const int (&y_off)[CNT], const int kbx, const int kby, const int kqs, float (&acc)[CNT]) {
        const float scale = *(const float *) row_ptr;
        const block_iq1_kt * bq1 = (const block_iq1_kt *)((const char *) row_ptr + sizeof(float)) + kbx;
        moe_vec_dot_iq1_kt_multi_impl<CNT>(scale, bq1->sh, bq1->ql, bq1->qh, y, y_off, kby, kqs / 4, acc);
    }

    static __device__ __forceinline__ void accumulate_tail(
        const void * __restrict__ row_ptr, const block_q8_1 * __restrict__ y,
        const int (&y_off)[CNT], const int kbx, const int kby, const int kqs, const int nt, float (&acc)[CNT]) {
        const int ib32 = kqs / 4;
        if (ib32 >= nt) return;
        const float scale = *(const float *) row_ptr;
        const block_iq1_kt * bq1 = (const block_iq1_kt *)((const char *) row_ptr + sizeof(float)) + kbx;
        moe_vec_dot_iq1_kt_multi_impl<CNT>(scale, bq1->sh, bq1->ql, bq1->ql + 4 * nt, y, y_off, kby, ib32, acc);
    }
};

// fused up+gate+unary grouped kernel
static __device__ __forceinline__ float apply_moe_unary(
    float g, float u, float b_g, float b_u, bool has_bias,
    ggml_unary_op unary_op, float limit, float beta, float beta_linear) {
    if (unary_op == GGML_UNARY_OP_SWIGLU_OAI && !has_bias) {
        constexpr float alpha = 1.702f;
        constexpr float lim   = 7.0f;
        g = fminf(g, lim);
        u = fmaxf(fminf(u, lim), -lim);
        return g / (1.0f + expf(-g * alpha)) * (1.0f + u);
    }
    switch (unary_op) {
        case GGML_UNARY_OP_SILU:
            g = g / (1.0f + expf(-g));
            g = fminf(g, limit);
            return fmaxf(-limit, fminf(limit, u)) * g;
        case GGML_UNARY_OP_RELU:
            return fmaxf(g, 0.0f) * u;
        case GGML_UNARY_OP_GELU: {
            constexpr float GELU_COEF_A    = 0.044715f;
            constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
            return 0.5f * g * u * (1.0f + tanhf(SQRT_2_OVER_PI * g * (1.0f + GELU_COEF_A * g * g)));
        }
        case GGML_UNARY_OP_SITU_GLU:
            return situ_glu(g + b_g, u + b_u, beta, beta_linear);
        default: {
            constexpr float alpha = 1.702f;
            constexpr float lim   = 7.0f;
            g += b_g;
            u += b_u;
            g = fminf(g, lim);
            u = fmaxf(fminf(u, lim), -lim);
            return g / (1.0f + expf(-g * alpha)) * (1.0f + u);
        }
    }
}

template <ggml_type type, int CNT>
static __device__ __forceinline__ void fused_grouped_body(
    const char * __restrict__ row_u, const char * __restrict__ row_g,
    const block_q8_1 * __restrict__ y, float * __restrict__ dst,
    const void * __restrict__ bias_u, const void * __restrict__ bias_g, const uint64_t bias_nb1,
    const int ncols_x, const int blocks_per_row_x, const int blocks_per_col_y, const int nrows_dst,
    const int row, const int kbx0, const int kqs, const int slot,
    const moe_grouped_meta * __restrict__ meta, const int g,
    const ggml_unary_op unary_op, const float limit, const float beta, const float beta_linear) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = moe_grp_vdr(type);
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;

    int y_off[CNT];
#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        y_off[m] = (int)meta->tok_idx[g][m] * blocks_per_col_y;
    }

    float tmp_u[CNT], tmp_g[CNT];
#pragma unroll
    for (int m = 0; m < CNT; ++m) { tmp_u[m] = 0.0f; tmp_g[m] = 0.0f; }

    int kbx = kbx0;
    for (; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        moe_vec_dot_multi<type, CNT>::accumulate(row_u, y, y_off, kbx, kby, kqs, tmp_u);
        moe_vec_dot_multi<type, CNT>::accumulate(row_g, y, y_off, kbx, kby, kqs, tmp_g);
    }
    if constexpr (type == GGML_TYPE_IQ1_KT) {
        const int nt = (ncols_x % qk) / 32;
        if (nt > 0 && kbx == blocks_per_row_x) {
            const int kby = kbx * (qk / QK8_1);
            moe_vec_dot_multi<GGML_TYPE_IQ1_KT, CNT>::accumulate_tail(row_u, y, y_off, kbx, kby, kqs, nt, tmp_u);
            moe_vec_dot_multi<GGML_TYPE_IQ1_KT, CNT>::accumulate_tail(row_g, y, y_off, kbx, kby, kqs, nt, tmp_g);
        }
    }

    float b_u = 0.0f, b_g = 0.0f;
    const bool has_bias = (bias_u != nullptr);
    if (threadIdx.x == 0) {
        if (bias_u) b_u = ((const float *)((const char *)bias_u + (uint64_t)slot * bias_nb1))[row];
        if (bias_g) b_g = ((const float *)((const char *)bias_g + (uint64_t)slot * bias_nb1))[row];
    }

#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        const float u  = warp_reduce_sum(tmp_u[m]);
        const float gv = warp_reduce_sum(tmp_g[m]);
        if (threadIdx.x == 0) {
            const int pi = (int)meta->pair_idx[g][m];
            dst[(int64_t)pi * nrows_dst + row] = apply_moe_unary(gv, u, b_g, b_u, has_bias, unary_op, limit, beta, beta_linear);
        }
    }
}

template <ggml_type type>
__launch_bounds__(MOE_GRP_ROWS_PER_BLOCK * WARP_SIZE, MOE_GRP_MIN_BLOCKS)
static __global__ void fused_mul_mat_vec_q_grouped_kernel(
    const char * __restrict__ vx_u, const char * __restrict__ vx_g,
    const char * __restrict__ vy, float * __restrict__ dst,
    const void * __restrict__ bias_u, const void * __restrict__ bias_g, const uint64_t bias_nb1,
    const int ncols_x, const int nrows_x, const int nrows_y, const int nrows_dst,
    const int64_t row_size, const uint64_t nb02,
    const moe_grouped_meta * __restrict__ meta,
    const ggml_unary_op unary_op, const float limit, const float beta, const float beta_linear) {

    const int n_groups = meta->n_groups;
    if ((int)blockIdx.y >= n_groups) return;

    const int row = blockIdx.x * MOE_GRP_ROWS_PER_BLOCK + threadIdx.y;
    if (row >= nrows_x) return;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = moe_grp_vdr(type);
    const int blocks_per_row_x = ncols_x / qk;
    const int blocks_per_col_y = nrows_y / QK8_1;
    const int kqs  = vdr * (threadIdx.x % (qi / vdr));
    const int kbx0 = threadIdx.x / (qi / vdr);
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int g = blockIdx.y; g < n_groups; g += gridDim.y) {
        const int slot = meta->slot_id[g];
        const int cnt  = (int)meta->count[g];
        const char * row_u = vx_u + (uint64_t)slot * nb02 + (int64_t)row * row_size;
        const char * row_g = vx_g + (uint64_t)slot * nb02 + (int64_t)row * row_size;
        switch (cnt) {
            case 1: fused_grouped_body<type, 1>(row_u, row_g, y, dst, bias_u, bias_g, bias_nb1, ncols_x, blocks_per_row_x, blocks_per_col_y, nrows_dst, row, kbx0, kqs, slot, meta, g, unary_op, limit, beta, beta_linear); break;
            case 2: fused_grouped_body<type, 2>(row_u, row_g, y, dst, bias_u, bias_g, bias_nb1, ncols_x, blocks_per_row_x, blocks_per_col_y, nrows_dst, row, kbx0, kqs, slot, meta, g, unary_op, limit, beta, beta_linear); break;
            case 3: fused_grouped_body<type, 3>(row_u, row_g, y, dst, bias_u, bias_g, bias_nb1, ncols_x, blocks_per_row_x, blocks_per_col_y, nrows_dst, row, kbx0, kqs, slot, meta, g, unary_op, limit, beta, beta_linear); break;
            default: fused_grouped_body<type, 4>(row_u, row_g, y, dst, bias_u, bias_g, bias_nb1, ncols_x, blocks_per_row_x, blocks_per_col_y, nrows_dst, row, kbx0, kqs, slot, meta, g, unary_op, limit, beta, beta_linear); break;
        }
    }
}

// down-projection grouped kernel (optional ADD_ID)
template <ggml_type type, int CNT>
static __device__ __forceinline__ void down_grouped_body(
    const char * __restrict__ row_x,
    const block_q8_1 * __restrict__ y, float * __restrict__ dst,
    const void * __restrict__ bias, const uint64_t bias_nb1,
    const int ncols_x, const int blocks_per_row_x, const int blocks_per_col_y, const int nrows_dst,
    const int row, const int kbx0, const int kqs, const int slot,
    const moe_grouped_meta * __restrict__ meta, const int g) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = moe_grp_vdr(type);
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;

    int y_off[CNT];
    int pi[CNT];
#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        pi[m]    = (int)meta->pair_idx[g][m];
        y_off[m] = pi[m] * blocks_per_col_y;
    }

    float tmp[CNT];
#pragma unroll
    for (int m = 0; m < CNT; ++m) tmp[m] = 0.0f;

    int kbx = kbx0;
    for (; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        moe_vec_dot_multi<type, CNT>::accumulate(row_x, y, y_off, kbx, kby, kqs, tmp);
    }
    if constexpr (type == GGML_TYPE_IQ1_KT) {
        const int nt = (ncols_x % qk) / 32;
        if (nt > 0 && kbx == blocks_per_row_x) {
            const int kby = kbx * (qk / QK8_1);
            moe_vec_dot_multi<GGML_TYPE_IQ1_KT, CNT>::accumulate_tail(row_x, y, y_off, kbx, kby, kqs, nt, tmp);
        }
    }

    float b_val = 0.0f;
    if (bias && threadIdx.x == 0) {
        b_val = ((const float *)((const char *)bias + (uint64_t)slot * bias_nb1))[row];
    }

#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        const float r = warp_reduce_sum(tmp[m]);
        if (threadIdx.x == 0) {
            dst[(int64_t)pi[m] * nrows_dst + row] = bias ? (r + b_val) : r;
        }
    }
}

template <ggml_type type>
__launch_bounds__(MOE_GRP_ROWS_PER_BLOCK * WARP_SIZE, MOE_GRP_MIN_BLOCKS)
static __global__ void mul_mat_vec_q_grouped_kernel(
    const char * __restrict__ vx, const char * __restrict__ vy, float * __restrict__ dst,
    const void * __restrict__ bias, const uint64_t bias_nb1,
    const int ncols_x, const int nrows_x, const int nrows_y, const int nrows_dst,
    const int64_t row_size, const uint64_t nb02,
    const moe_grouped_meta * __restrict__ meta) {

    const int n_groups = meta->n_groups;
    if ((int)blockIdx.y >= n_groups) return;

    const int row = blockIdx.x * MOE_GRP_ROWS_PER_BLOCK + threadIdx.y;
    if (row >= nrows_x) return;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = moe_grp_vdr(type);
    const int blocks_per_row_x = ncols_x / qk;
    const int blocks_per_col_y = nrows_y / QK8_1;
    const int kqs  = vdr * (threadIdx.x % (qi / vdr));
    const int kbx0 = threadIdx.x / (qi / vdr);
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int g = blockIdx.y; g < n_groups; g += gridDim.y) {
        const int slot = meta->slot_id[g];
        const int cnt  = (int)meta->count[g];
        const char * row_x = vx + (uint64_t)slot * nb02 + (int64_t)row * row_size;
        switch (cnt) {
            case 1: down_grouped_body<type, 1>(row_x, y, dst, bias, bias_nb1, ncols_x, blocks_per_row_x, blocks_per_col_y, nrows_dst, row, kbx0, kqs, slot, meta, g); break;
            case 2: down_grouped_body<type, 2>(row_x, y, dst, bias, bias_nb1, ncols_x, blocks_per_row_x, blocks_per_col_y, nrows_dst, row, kbx0, kqs, slot, meta, g); break;
            case 3: down_grouped_body<type, 3>(row_x, y, dst, bias, bias_nb1, ncols_x, blocks_per_row_x, blocks_per_col_y, nrows_dst, row, kbx0, kqs, slot, meta, g); break;
            default: down_grouped_body<type, 4>(row_x, y, dst, bias, bias_nb1, ncols_x, blocks_per_row_x, blocks_per_col_y, nrows_dst, row, kbx0, kqs, slot, meta, g); break;
        }
    }
}

// dispatch (keep the type list tight so PTX JIT doesn't blow up)
bool ggml_cuda_moe_grouped_type_supported(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ1_KT:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

template <ggml_type type>
static void launch_fused_grouped(
    const char * vx_u, const char * vx_g, const char * vy, float * dst,
    const void * bias_u, const void * bias_g, uint64_t bias_nb1,
    int ncols_x, int nrows_x, int nrows_y, int nrows_dst,
    uint64_t nb02, int row_tiles, int grid_y,
    const moe_grouped_meta * meta,
    ggml_unary_op unary_op, float limit, float beta, float beta_linear,
    cudaStream_t stream) {
    const int64_t row_size = ggml_row_size(type, ncols_x);
    const dim3 grid(row_tiles, grid_y, 1);
    const dim3 block(WARP_SIZE, MOE_GRP_ROWS_PER_BLOCK, 1);
    fused_mul_mat_vec_q_grouped_kernel<type><<<grid, block, 0, stream>>>(
        vx_u, vx_g, vy, dst, bias_u, bias_g, bias_nb1,
        ncols_x, nrows_x, nrows_y, nrows_dst, row_size, nb02,
        meta, unary_op, limit > 1e-6f ? limit : INFINITY, beta, beta_linear);
}

template <ggml_type type>
static void launch_down_grouped(
    const char * vx, const char * vy, float * dst,
    const void * bias, uint64_t bias_nb1,
    int ncols_x, int nrows_x, int nrows_y, int nrows_dst,
    uint64_t nb02, int row_tiles, int grid_y,
    const moe_grouped_meta * meta,
    cudaStream_t stream) {
    const int64_t row_size = ggml_row_size(type, ncols_x);
    const dim3 grid(row_tiles, grid_y, 1);
    const dim3 block(WARP_SIZE, MOE_GRP_ROWS_PER_BLOCK, 1);
    mul_mat_vec_q_grouped_kernel<type><<<grid, block, 0, stream>>>(
        vx, vy, dst, bias, bias_nb1,
        ncols_x, nrows_x, nrows_y, nrows_dst, row_size, nb02, meta);
}

void ggml_cuda_op_fused_mul_mat_vec_q_grouped(
    ggml_backend_cuda_context & ctx,
    ggml_type type,
    const char * vx_u, const char * vx_g,
    const char * vy, float * dst,
    const void * bias_u, const void * bias_g, uint64_t bias_nb1,
    int ncols_x, int nrows_x, int nrows_y, int nrows_dst,
    uint64_t nb02, int max_groups,
    const moe_grouped_meta * meta,
    ggml_unary_op unary_op, float limit, float beta, float beta_linear,
    cudaStream_t stream) {
    GGML_UNUSED(ctx);
    const int row_tiles = (nrows_x + MOE_GRP_ROWS_PER_BLOCK - 1) / MOE_GRP_ROWS_PER_BLOCK;
    const int grid_y = std::min(std::max(1, max_groups), MOE_GRP_GRID_Y_CAP);

#define MOE_FUSED_CASE(T) case T: \
    launch_fused_grouped<T>(vx_u, vx_g, vy, dst, bias_u, bias_g, bias_nb1, \
        ncols_x, nrows_x, nrows_y, nrows_dst, nb02, row_tiles, grid_y, \
        meta, unary_op, limit, beta, beta_linear, stream); break

    switch (type) {
        MOE_FUSED_CASE(GGML_TYPE_IQ2_XXS);
        MOE_FUSED_CASE(GGML_TYPE_IQ2_S);
        MOE_FUSED_CASE(GGML_TYPE_Q2_K);
        MOE_FUSED_CASE(GGML_TYPE_Q3_K);
        MOE_FUSED_CASE(GGML_TYPE_Q4_K);
        MOE_FUSED_CASE(GGML_TYPE_IQ1_S);
        MOE_FUSED_CASE(GGML_TYPE_IQ1_M);
        MOE_FUSED_CASE(GGML_TYPE_IQ4_NL);
        MOE_FUSED_CASE(GGML_TYPE_IQ1_KT);
        MOE_FUSED_CASE(GGML_TYPE_Q4_0);
        MOE_FUSED_CASE(GGML_TYPE_Q8_0);
        MOE_FUSED_CASE(GGML_TYPE_Q5_K);
        MOE_FUSED_CASE(GGML_TYPE_Q6_K);
        MOE_FUSED_CASE(GGML_TYPE_IQ2_XS);
        MOE_FUSED_CASE(GGML_TYPE_IQ3_XXS);
        MOE_FUSED_CASE(GGML_TYPE_IQ3_S);
        MOE_FUSED_CASE(GGML_TYPE_MXFP4);
        MOE_FUSED_CASE(GGML_TYPE_IQ4_XS);
        default:
            GGML_ABORT("ggml_cuda_op_fused_mul_mat_vec_q_grouped: unsupported type");
    }
#undef MOE_FUSED_CASE
}

void ggml_cuda_op_mul_mat_vec_q_grouped(
    ggml_backend_cuda_context & ctx,
    ggml_type type,
    const char * vx, const char * vy, float * dst,
    const void * bias, uint64_t bias_nb1,
    int ncols_x, int nrows_x, int nrows_y, int nrows_dst,
    uint64_t nb02, int max_groups,
    const moe_grouped_meta * meta,
    cudaStream_t stream) {
    GGML_UNUSED(ctx);
    const int row_tiles = (nrows_x + MOE_GRP_ROWS_PER_BLOCK - 1) / MOE_GRP_ROWS_PER_BLOCK;
    const int grid_y = std::min(std::max(1, max_groups), MOE_GRP_GRID_Y_CAP);

#define MOE_DOWN_CASE(T) case T: \
    launch_down_grouped<T>(vx, vy, dst, bias, bias_nb1, \
        ncols_x, nrows_x, nrows_y, nrows_dst, nb02, row_tiles, grid_y, meta, stream); break

    switch (type) {
        MOE_DOWN_CASE(GGML_TYPE_IQ2_XXS);
        MOE_DOWN_CASE(GGML_TYPE_IQ2_S);
        MOE_DOWN_CASE(GGML_TYPE_Q2_K);
        MOE_DOWN_CASE(GGML_TYPE_Q3_K);
        MOE_DOWN_CASE(GGML_TYPE_Q4_K);
        MOE_DOWN_CASE(GGML_TYPE_IQ1_S);
        MOE_DOWN_CASE(GGML_TYPE_IQ1_M);
        MOE_DOWN_CASE(GGML_TYPE_IQ4_NL);
        MOE_DOWN_CASE(GGML_TYPE_IQ1_KT);
        MOE_DOWN_CASE(GGML_TYPE_Q4_0);
        MOE_DOWN_CASE(GGML_TYPE_Q8_0);
        MOE_DOWN_CASE(GGML_TYPE_Q5_K);
        MOE_DOWN_CASE(GGML_TYPE_Q6_K);
        MOE_DOWN_CASE(GGML_TYPE_IQ2_XS);
        MOE_DOWN_CASE(GGML_TYPE_IQ3_XXS);
        MOE_DOWN_CASE(GGML_TYPE_IQ3_S);
        MOE_DOWN_CASE(GGML_TYPE_MXFP4);
        MOE_DOWN_CASE(GGML_TYPE_IQ4_XS);
        default:
            GGML_ABORT("ggml_cuda_op_mul_mat_vec_q_grouped: unsupported type");
    }
#undef MOE_DOWN_CASE
}
