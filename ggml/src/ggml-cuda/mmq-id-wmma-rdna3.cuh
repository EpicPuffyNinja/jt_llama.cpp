#pragma once

#if defined(GGML_USE_HIP) && defined(__HIP_PLATFORM_AMD__)

#include "mmq_id_common.cuh"

// Bank-conflict-free RDNA3 INT8 WMMA sparse MoE MUL_MAT_ID fast path.
// Uses W64x16 (4 wave32, <=23 KiB LDS, 2 WGs/CU) for avg_tok<=12, W64x32 (8 wave32, <=25.5 KiB LDS, 2 WGs/CU)
// for avg_tok<=20, and W128x32 (8 wave32, ~41 KiB LDS) for higher avg_tok on D4 types (IQ2_XXS/IQ3_XXS).

namespace jt_mmq_id_rdna3 {

typedef int i32x4 __attribute__((ext_vector_type(4)));
typedef int i32x8 __attribute__((ext_vector_type(8)));

// 64 int32 unpacked int8 weights + 8 (D4: float) or 16 (DS4: float2) scale/min words + pad.
// D4 uses odd stride 73; DS4 uses even stride 82 (mod 32 == 18) so float2 ds_read_b64 stays 8-byte aligned without 4-way bank conflicts.
static constexpr int X_STRIDE_D4  = 73;
static constexpr int X_STRIDE_DS4 = 82;
static constexpr int Y_STRIDE = sizeof(block_q8_1_mmq) / sizeof(int); // 36

template <ggml_type type>
struct wmma_id_type_traits {
    static constexpr bool supported = false;
    static constexpr bool is_ds4    = false;
    static constexpr int  x_stride  = X_STRIDE_D4;
};

template <> struct wmma_id_type_traits<GGML_TYPE_IQ2_XXS> { static constexpr bool supported = true; static constexpr bool is_ds4 = false; static constexpr int x_stride = X_STRIDE_D4;  };
template <> struct wmma_id_type_traits<GGML_TYPE_IQ3_XXS> { static constexpr bool supported = true; static constexpr bool is_ds4 = false; static constexpr int x_stride = X_STRIDE_D4;  };
template <> struct wmma_id_type_traits<GGML_TYPE_Q4_K>    { static constexpr bool supported = true; static constexpr bool is_ds4 = true;  static constexpr int x_stride = X_STRIDE_DS4; };
template <> struct wmma_id_type_traits<GGML_TYPE_Q5_K>    { static constexpr bool supported = true; static constexpr bool is_ds4 = true;  static constexpr int x_stride = X_STRIDE_DS4; };

template <ggml_type type, int mmq_y, int nwarps, bool need_check>
static __device__ __forceinline__ void load_x_tile_wmma(
        const char * __restrict__ x, int * __restrict__ x_qs,
        const int kb0, const int tile_x_max_i, const int stride_row_x,
        const int warp, const int lane) {
    constexpr int X_STRIDE = wmma_id_type_traits<type>::x_stride;
    if constexpr (type == GGML_TYPE_IQ2_XXS) {
        constexpr int tpr = 8;
        constexpr int nrw = 32 / tpr; // 4 rows/warp
        const int kx = lane & 7;
        float * x_df = (float *)(x_qs + 64);
#pragma unroll
        for (int r0 = 0; r0 < mmq_y; r0 += nwarps * nrw) {
            int i = r0 + warp * nrw + (lane >> 3);
            if (need_check) i = min(i, tile_x_max_i);
            const block_iq2_xxs * bxi = (const block_iq2_xxs *)(x + (int64_t)i * stride_row_x) + kb0;
            const int q2 = get_int_b2(bxi->qs, 2 * kx + 0);
            const uint8_t * aux8 = (const uint8_t *)&q2;
            const uint32_t aux32 = get_int_b2(bxi->qs, 2 * kx + 1);
            int * dst_q = x_qs + i * X_STRIDE + 8 * kx;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int * grid_pos = (const int *)(iq2xxs_grid + aux8[l]);
                const int signs_packed = ksigns_iq2xs[(aux32 >> (7 * l)) & 0x7F];
                const int signs0 = __vcmpne4(((signs_packed & 0x03) << 7) | ((signs_packed & 0x0C) << 21), 0);
                const int signs1 = __vcmpne4(((signs_packed & 0x30) << 3) | ((signs_packed & 0xC0) << 17), 0);
                dst_q[2 * l + 0] = __vsub4(grid_pos[0] ^ signs0, signs0);
                dst_q[2 * l + 1] = __vsub4(grid_pos[1] ^ signs1, signs1);
            }
            const int ls = aux32 >> 28;
            const float d = __half2float(bxi->d);
            x_df[i * X_STRIDE + kx] = (ls * d + d * 0.5f) * 0.25f;
        }
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        constexpr int tpr = 8;
        constexpr int nrw = 32 / tpr; // 4 rows/warp
        const int kx = lane & 7;
        float * x_df = (float *)(x_qs + 64);
#pragma unroll
        for (int r0 = 0; r0 < mmq_y; r0 += nwarps * nrw) {
            int i = r0 + warp * nrw + (lane >> 3);
            if (need_check) i = min(i, tile_x_max_i);
            const block_iq3_xxs * bxi = (const block_iq3_xxs *)(x + (int64_t)i * stride_row_x) + kb0;
            const int2 q3_packed = make_int2(get_int_b2(bxi->qs, 2 * kx + 0), get_int_b2(bxi->qs, 2 * kx + 1));
            const uint8_t * q3 = (const uint8_t *)&q3_packed;
            const uint32_t aux32 = get_int_b2(bxi->qs, QK_K / 16 + kx);
            int * dst_q = x_qs + i * X_STRIDE + 8 * kx;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int2 grid_pos = make_int2(iq3xxs_grid[q3[2 * l + 0]], iq3xxs_grid[q3[2 * l + 1]]);
                const int * signs = (const int *)(ksigns64 + ((aux32 >> (7 * l)) & 0x7F));
                dst_q[2 * l + 0] = __vsub4(grid_pos.x ^ signs[0], signs[0]);
                dst_q[2 * l + 1] = __vsub4(grid_pos.y ^ signs[1], signs[1]);
            }
            const int ls = aux32 >> 28;
            const float d = __half2float(bxi->d);
            x_df[i * X_STRIDE + kx] = (ls * d + d * 0.5f) * 0.5f;
        }
    } else if constexpr (type == GGML_TYPE_Q4_K) {
        // 32 ints qs per row (each lane loads 1 int -> 1 row/warp)
        float * x_dm = (float *)(x_qs + 64);
#pragma unroll
        for (int r0 = 0; r0 < mmq_y; r0 += nwarps) {
            int i = r0 + warp;
            if (need_check) i = min(i, tile_x_max_i);
            const block_q4_K * bxi = (const block_q4_K *)(x + (int64_t)i * stride_row_x) + kb0;
            const int qs0 = get_int_b4(bxi->qs, lane);
            int * dst_q = x_qs + i * X_STRIDE;
            dst_q[16 * (lane >> 3) + (lane & 7) + 0] = (qs0 >> 0) & 0x0F0F0F0F;
            dst_q[16 * (lane >> 3) + (lane & 7) + 8] = (qs0 >> 4) & 0x0F0F0F0F;
        }
        // Scales/mins: 2 lanes per row -> 16 rows per warp
        constexpr int rpw = 16;
        const int ksc = lane & 1;
#pragma unroll
        for (int r0 = 0; r0 < mmq_y; r0 += nwarps * rpw) {
            int i = r0 + warp * rpw + (lane >> 1);
            if (i < mmq_y) {
                if (need_check) i = min(i, tile_x_max_i);
                const block_q4_K * bxi = (const block_q4_K *)(x + (int64_t)i * stride_row_x) + kb0;
                const int * scales = (const int *)bxi->scales;
                const int sc32 = unpack_scales_q45_K(scales, ksc + 0);
                const int  m32 = unpack_scales_q45_K(scales, ksc + 2);
                const uint8_t * sc8 = (const uint8_t *)&sc32;
                const uint8_t *  m8 = (const uint8_t *)&m32;
                const float2 dm = __half22float2(bxi->dm);
                float * row_dm = x_dm + i * X_STRIDE;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int sb = 4 * ksc + l;
                    row_dm[2 * sb + 0] =  dm.x * (float)sc8[l];
                    row_dm[2 * sb + 1] = -dm.y * (float)m8[l];
                }
            }
        }
    } else if constexpr (type == GGML_TYPE_Q5_K) {
        float * x_dm = (float *)(x_qs + 64);
#pragma unroll
        for (int r0 = 0; r0 < mmq_y; r0 += nwarps) {
            int i = r0 + warp;
            if (need_check) i = min(i, tile_x_max_i);
            const block_q5_K * bxi = (const block_q5_K *)(x + (int64_t)i * stride_row_x) + kb0;
            const int ql = get_int_b4(bxi->qs, lane);
            const int ql0 = (ql >> 0) & 0x0F0F0F0F;
            const int ql1 = (ql >> 4) & 0x0F0F0F0F;
            const int qh = get_int_b4(bxi->qh, lane & 7);
            const int qh0 = ((qh >> (2 * (lane >> 3) + 0)) << 4) & 0x10101010;
            const int qh1 = ((qh >> (2 * (lane >> 3) + 1)) << 4) & 0x10101010;
            int * dst_q = x_qs + i * X_STRIDE;
            dst_q[16 * (lane >> 3) + (lane & 7) + 0] = ql0 | qh0;
            dst_q[16 * (lane >> 3) + (lane & 7) + 8] = ql1 | qh1;
        }
        constexpr int rpw = 16;
        const int ksc = lane & 1;
#pragma unroll
        for (int r0 = 0; r0 < mmq_y; r0 += nwarps * rpw) {
            int i = r0 + warp * rpw + (lane >> 1);
            if (i < mmq_y) {
                if (need_check) i = min(i, tile_x_max_i);
                const block_q5_K * bxi = (const block_q5_K *)(x + (int64_t)i * stride_row_x) + kb0;
                const int * scales = (const int *)bxi->scales;
                const int sc32 = unpack_scales_q45_K(scales, ksc + 0);
                const int  m32 = unpack_scales_q45_K(scales, ksc + 2);
                const uint8_t * sc8 = (const uint8_t *)&sc32;
                const uint8_t *  m8 = (const uint8_t *)&m32;
                const float2 dm = __half22float2(bxi->dm);
                float * row_dm = x_dm + i * X_STRIDE;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int sb = 4 * ksc + l;
                    row_dm[2 * sb + 0] =  dm.x * (float)sc8[l];
                    row_dm[2 * sb + 1] = -dm.y * (float)m8[l];
                }
            }
        }
    }
}

template <ggml_type type, int mmq_x, int mmq_y, int wy, int wx, bool need_check>
__launch_bounds__((wy * wx) * 32, (mmq_y == 64) ? 2 : 1)
static __global__ void mul_mat_q_id_wmma_rdna3(
        const char * __restrict__ x_base, const int * __restrict__ y_base,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        float * __restrict__ dst_base,
        const int ncols_x, const int nrows_x, const int stride_row_x,
        const int ncols_y, const int stride_col_dst,
        const int nchannels_y, const int64_t stride_channel_x) {
    constexpr int nwarps = wy * wx;
    constexpr bool is_ds4 = wmma_id_type_traits<type>::is_ds4;
    constexpr int X_STRIDE = wmma_id_type_traits<type>::x_stride;
    const int it   = blockIdx.y;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;

    // Warp-parallel tile prefix search over expert_bounds so host needs no D2H sync (graph-safe).
    __shared__ int s_zt_jt[2];
    if (warp == 0) {
        const int target_b = blockIdx.x;
        int acc = 0;
        int found_z = -1;
        int found_j = 0;
        for (int e0 = 0; e0 < nchannels_y; e0 += 32) {
            const int e = e0 + lane;
            int nt = 0;
            if (e < nchannels_y) {
                const int c = expert_bounds[e + 1] - expert_bounds[e];
                nt = (c + mmq_x - 1) / mmq_x;
            }
            int p = nt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int v = __shfl_up(p, off, 32);
                if (lane >= off) p += v;
            }
            const int end_b = acc + p;
            const int start_b = end_b - nt;
            const uint32_t hit = __ballot(e < nchannels_y && nt > 0 && target_b >= start_b && target_b < end_b);
            if (hit) {
                const int hit_lane = __ffs(hit) - 1;
                const int my_j = target_b - start_b;
                found_z = __shfl(e, hit_lane, 32);
                found_j = __shfl(my_j, hit_lane, 32);
                break;
            }
            acc += __shfl(p, 31, 32);
        }
        if (lane == 0) {
            s_zt_jt[0] = found_z;
            s_zt_jt[1] = found_j;
        }
    }
    __syncthreads();

    const int zt = s_zt_jt[0];
    const int jt = s_zt_jt[1];
    if (zt < 0) return;

    const int col_low  = expert_bounds[zt];
    const int col_high = expert_bounds[zt + 1];
    const int col_diff = col_high - col_low;

    extern __shared__ int smem[];
    int   * x_qs   = smem;
    float * x_df   = (float *)(smem + 64);
    int   * y_smem = smem + mmq_y * X_STRIDE;
    int   * ids_sh = y_smem + mmq_x * Y_STRIDE;

    for (int j = tid; j < mmq_x && jt * mmq_x + j < col_diff; j += nwarps * 32) {
        ids_sh[j] = ids_dst[col_low + jt * mmq_x + j];
    }

    const int tile_x_max_i = nrows_x  - it * mmq_y - 1;
    const int tile_y_max_j = col_diff - jt * mmq_x - 1;
    const char * x     = x_base + (int64_t)zt * stride_channel_x + (int64_t)it * mmq_y * stride_row_x;
    const int  * y_src = y_base + (int64_t)(col_low + jt * mmq_x) * Y_STRIDE;
    float      * dst   = dst_base + (int64_t)it * mmq_y;

    constexpr int NTI = (mmq_y / wy) / 16;
    constexpr int NTJ = (mmq_x / wx) / 16;
    const int warp_y = warp / wx;
    const int warp_x = warp % wx;
    const int i0 = warp_y * (NTI * 16);
    const int j0 = warp_x * (NTJ * 16);
    const int lane_j = lane & 15;
    const int lane_half = lane >> 4;

    float sum[NTI * NTJ * 8];
#pragma unroll
    for (int u = 0; u < NTI * NTJ * 8; ++u) sum[u] = 0.0f;

    const int blocks_per_ne00 = ncols_x / QK_K;
    for (int kb0 = 0; kb0 < blocks_per_ne00; ++kb0) {
        load_x_tile_wmma<type, mmq_y, nwarps, need_check>(x, x_qs, kb0, tile_x_max_i, stride_row_x, warp, lane);

#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int k00 = kh * 32;
            const int * y_half = y_src + (int64_t)(2 * kb0 + kh) * ((int64_t)ncols_y * Y_STRIDE);
            for (int idx = tid; idx < mmq_x * Y_STRIDE; idx += nwarps * 32) {
                const int col = idx / Y_STRIDE;
                const int off = idx % Y_STRIDE;
                y_smem[idx] = (col <= tile_y_max_j) ? y_half[(int64_t)col * Y_STRIDE + off] : 0;
            }
            __syncthreads();

#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const int k0 = k00 + sb * 8;
                const int ky = 4 + sb * 8;

                i32x4 b0[NTJ], b1[NTJ];
                float dB[NTJ];
                float sB[NTJ];
#pragma unroll
                for (int tj = 0; tj < NTJ; ++tj) {
                    const int col = j0 + tj * 16 + lane_j;
                    const int * b_ptr = y_smem + col * Y_STRIDE + ky;
                    b0[tj][0] = b_ptr[0]; b0[tj][1] = b_ptr[1]; b0[tj][2] = b_ptr[2]; b0[tj][3] = b_ptr[3];
                    b1[tj][0] = b_ptr[4]; b1[tj][1] = b_ptr[5]; b1[tj][2] = b_ptr[6]; b1[tj][3] = b_ptr[7];
                    if constexpr (is_ds4) {
                        const float2 ds = __half22float2(((const half2 *)(y_smem + col * Y_STRIDE))[sb]);
                        dB[tj] = ds.x;
                        sB[tj] = ds.y;
                    } else {
                        dB[tj] = ((const float *)(y_smem + col * Y_STRIDE))[sb];
                        sB[tj] = 0.0f;
                    }
                }

#pragma unroll
                for (int ti = 0; ti < NTI; ++ti) {
                    const int a_row = i0 + ti * 16 + lane_j;
                    const int * a_ptr = x_qs + a_row * X_STRIDE + k0;
                    i32x4 a0, a1;
                    a0[0] = a_ptr[0]; a0[1] = a_ptr[1]; a0[2] = a_ptr[2]; a0[3] = a_ptr[3];
                    a1[0] = a_ptr[4]; a1[1] = a_ptr[5]; a1[2] = a_ptr[6]; a1[3] = a_ptr[7];

                    float dA[8];
                    float mA[8];
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        const int r = i0 + ti * 16 + 2 * l + lane_half;
                        const int sb_x = k0 >> 3;
                        if constexpr (is_ds4) {
                            const float2 dm = ((const float2 *)(x_df + r * X_STRIDE))[sb_x];
                            dA[l] = dm.x;
                            mA[l] = dm.y;
                        } else {
                            dA[l] = x_df[r * X_STRIDE + sb_x];
                            mA[l] = 0.0f;
                        }
                    }

#pragma unroll
                    for (int tj = 0; tj < NTJ; ++tj) {
                        i32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(RDNA3)
                        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0[tj], acc, false);
                        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1[tj], acc, false);
#else
                        NO_DEVICE_CODE;
#endif
#pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            float val = (float)acc[l] * dA[l] * dB[tj];
                            if constexpr (is_ds4) {
                                val += mA[l] * sB[tj];
                            }
                            sum[(ti * NTJ + tj) * 8 + l] += val;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int ti = 0; ti < NTI; ++ti) {
#pragma unroll
        for (int tj = 0; tj < NTJ; ++tj) {
            const int j = j0 + tj * 16 + lane_j;
            if (j <= tile_y_max_j) {
                const int dst_col = ids_sh[j];
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int i = i0 + ti * 16 + 2 * l + lane_half;
                    if (!need_check || i <= tile_x_max_i) {
                        dst[(int64_t)dst_col * stride_col_dst + i] = sum[(ti * NTJ + tj) * 8 + l];
                    }
                }
            }
        }
    }
}

template <ggml_type type, int mmq_x, int mmq_y, int wy, int wx>
static void launch_wmma_rdna3_cfg(const mmq_args_id & args, cudaStream_t stream) {
    constexpr int X_STRIDE = wmma_id_type_traits<type>::x_stride;
    const int col_tiles = (int)(std::min<int64_t>(args.ncols_dst, args.nchannels_y) + args.ncols_dst / mmq_x);
    const int nty = (int)((args.nrows_x + mmq_y - 1) / mmq_y);
    const dim3 grid(col_tiles, nty, 1);
    const dim3 blk(32, wy * wx, 1);
    const size_t sh = (size_t)(mmq_y * X_STRIDE + mmq_x * Y_STRIDE + mmq_x) * sizeof(int);
    if (args.nrows_x % mmq_y == 0) {
        mul_mat_q_id_wmma_rdna3<type, mmq_x, mmq_y, wy, wx, false><<<grid, blk, sh, stream>>>(
            args.x, args.y, args.ids_dst, args.expert_bounds, args.dst,
            (int)args.ncols_x, (int)args.nrows_x, (int)args.stride_row_x,
            (int)args.ncols_y, (int)args.nrows_dst, (int)args.nchannels_y, args.stride_channel_x);
    } else {
        mul_mat_q_id_wmma_rdna3<type, mmq_x, mmq_y, wy, wx, true><<<grid, blk, sh, stream>>>(
            args.x, args.y, args.ids_dst, args.expert_bounds, args.dst,
            (int)args.ncols_x, (int)args.nrows_x, (int)args.stride_row_x,
            (int)args.ncols_y, (int)args.nrows_dst, (int)args.nchannels_y, args.stride_channel_x);
    }
}

template <ggml_type type>
static bool launch_wmma_rdna3_typed(const mmq_args_id & args, cudaStream_t stream) {
    const int64_t avg_tok = args.ncols_dst / std::max<int64_t>(1, args.nchannels_y);
    if (avg_tok <= 12) {
        launch_wmma_rdna3_cfg<type, 16, 64, 4, 1>(args, stream);
    } else if (avg_tok <= 20 || wmma_id_type_traits<type>::is_ds4) {
        launch_wmma_rdna3_cfg<type, 32, 64, 4, 2>(args, stream);
    } else {
        launch_wmma_rdna3_cfg<type, 32, 128, 4, 2>(args, stream);
    }
    return true;
}

static bool try_launch(const mmq_args_id & args, int cc, cudaStream_t stream) {
    if (!GGML_CUDA_CC_IS_RDNA3(cc)) {
        return false;
    }
    if (!args.ids_dst || !args.expert_bounds || args.nsamples_y != 1 || args.nsamples_x != 1 ||
        args.nchannels_x != args.nchannels_y || args.nrows_x <= 0 || args.ncols_dst <= 0 ||
        (args.ncols_x % QK_K) != 0) {
        return false;
    }
    const int64_t avg_tok = args.ncols_dst / std::max<int64_t>(1, args.nchannels_y);
    switch (args.type_x) {
        case GGML_TYPE_IQ2_XXS: return launch_wmma_rdna3_typed<GGML_TYPE_IQ2_XXS>(args, stream);
        case GGML_TYPE_IQ3_XXS: return launch_wmma_rdna3_typed<GGML_TYPE_IQ3_XXS>(args, stream);
        // Q4_K/Q5_K carry per-subblock mins (DS4); WMMA wins at low tokens/expert while DP4A's wider y-tile wins at high avg_tok.
        case GGML_TYPE_Q4_K:    return avg_tok <= 16 ? launch_wmma_rdna3_typed<GGML_TYPE_Q4_K>(args, stream) : false;
        case GGML_TYPE_Q5_K:    return avg_tok <= 16 ? launch_wmma_rdna3_typed<GGML_TYPE_Q5_K>(args, stream) : false;
        default:                return false;
    }
}

} // namespace jt_mmq_id_rdna3

#endif // defined(GGML_USE_HIP) && defined(__HIP_PLATFORM_AMD__)
