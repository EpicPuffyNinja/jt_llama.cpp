#include "../mmq.cuh"

// Q4_K_R4: coalesced branchless 4-row-interleaved tile loader (block_q4_k_r4 is 576 B, 64-byte aligned).
// Each warp loads 4 consecutive rows per iteration via 4 unit-stride 128-byte coalesced 32-bit loads.
template <int mmq_y, int nwarps, bool need_check> static __device__ __forceinline__ void load_tiles_q4_k_r4(
    const char * __restrict__ x, int * __restrict__ x_tile, const int & kbx0, const int & i_max, const int & stride, [[maybe_unused]] int blocks_per_ne00) {

#ifdef INT8_MMA_AVAILABLE
    int   * x_qs = (int   *)  x_tile;
    half2 * x_dm = (half2 *) (x_qs + 2*WARP_SIZE);

    const int tid     = threadIdx.x;
    const int ir_lane = tid & 3;
    const int part    = (tid >> 2) & 3;
    const int off     = ((part & 1) << 2) | (part >> 1);
    const int ib_half = tid >> 4;
    const int ib_dm   = tid >> 2;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += 4*nwarps) {
        int i = i0 + 4*threadIdx.y + ir_lane;
        if (need_check) {
            i = min(i, i_max);
        }
        const int i4    = i >> 2;
        const int ir    = i & 3;
        const int q_idx = need_check ? ((tid & ~3) | ir) : tid;

        const block_q4_k_r4 * bxi = (const block_q4_k_r4 *)(x + 4*i4*stride) + kbx0;
        const int * q4 = (const int *) bxi->qs;

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int ql = q4[q_idx + 32*c];
            const int ib = 2*c + ib_half;
            int * xq = x_qs + i*MMQ_MMA_TILE_X_K_Q8_1 + 8*ib + off;
            xq[0] = (ql >> 0) & 0x0F0F0F0F;
            xq[2] = (ql >> 4) & 0x0F0F0F0F;
        }

        const int is = 4*ib_dm + ir;
        const uint8_t sl = bxi->scales_l[is];
        const uint8_t sh = bxi->scales_h[is & 15] >> (4*(is >> 4));
        const int sc = (sl & 0x0F) | ((sh & 0x03) << 4);
        const int mn = (sl >>   4) | ((sh & 0x0C) << 2);
        const half2 dm = make_half2(bxi->d[ir], bxi->d[ir + 4]) * make_half2(1.0f, -1.0f);
        x_dm[i*MMQ_MMA_TILE_X_K_Q8_1 + ib_dm] = dm * make_half2((float) sc, (float) mn);
    }
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q4_K_R4, mmq_y);
    int   * x_qs = (int   *)  x_tile;
    half2 * x_dm = (half2 *) (x_qs + txs.qs);
    int   * x_sc = (int   *) (x_dm + txs.dm);

    const int tid     = threadIdx.x;
    const int ir_lane = tid & 3;
    const int kqsx    = tid >> 2; // 0..7 -> 32-col sub-block (4 pairs of 64-col nibbles)

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += 4*nwarps) {
        int i = i0 + 4*threadIdx.y + ir_lane;
        if (need_check) {
            i = min(i, i_max);
        }
        const int i4 = i >> 2;
        const int ir = i & 3;
        const block_q4_k_r4 * bxi = (const block_q4_k_r4 *)(x + 4*i4*stride) + kbx0;
        const int * q4 = (const int *) bxi->qs;

        // Pack 64-col pairs (lo = cols 0..31, hi = cols 32..63) to match vec_dot_q4_K_q8_1_dp4a
        const int pair    = kqsx >> 1; // 0..3 (which 64-col group)
        const int half_id = kqsx & 1;  // 0: cols 0..15/32..47, 1: cols 16..31/48..63
        const int base_lo = 16*(2*pair + 0) + 4*half_id;
        const int base_hi = 16*(2*pair + 1) + 4*half_id;
        const int lo0 = q4[base_lo + ir + 0], lo1 = q4[base_lo + ir + 8];
        const int hi0 = q4[base_hi + ir + 0], hi1 = q4[base_hi + ir + 8];
        int * xq = x_qs + i*(WARP_SIZE + 1) + 8*pair + 4*half_id;
        xq[0] = ((lo0 >> 0) & 0x0F0F0F0F) | (((hi0 >> 0) & 0x0F0F0F0F) << 4);
        xq[1] = ((lo1 >> 0) & 0x0F0F0F0F) | (((hi1 >> 0) & 0x0F0F0F0F) << 4);
        xq[2] = ((lo0 >> 4) & 0x0F0F0F0F) | (((hi0 >> 4) & 0x0F0F0F0F) << 4);
        xq[3] = ((lo1 >> 4) & 0x0F0F0F0F) | (((hi1 >> 4) & 0x0F0F0F0F) << 4);

        if (kqsx == 0) {
            x_dm[i] = make_half2(bxi->d[ir], bxi->d[ir + 4]);
        }
        if (kqsx < 4) {
            const int ksc = kqsx;
            int scales8 = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int ib = 4*(ksc & 1) + l;
                const int is = 4*ib + ir;
                const uint8_t sl = bxi->scales_l[is];
                const uint8_t sh = bxi->scales_h[is & 15] >> (4*(is >> 4));
                const int val = (ksc < 2)
                    ? ((sl & 0x0F) | ((sh & 0x03) << 4))
                    : ((sl >>   4) | ((sh & 0x0C) << 2));
                scales8 |= (val & 0xFF) << (8*l);
            }
            x_sc[i*(WARP_SIZE/8) + i/8 + ksc] = scales8;
        }
    }
#endif // INT8_MMA_AVAILABLE
}

template <int mmq_x, int mmq_y, int nwarps, bool need_check>
struct mmq_type_traits<mmq_x, mmq_y, nwarps, need_check, GGML_TYPE_Q4_K_R4> {
    static constexpr load_tiles_mmq_t load_tiles   = load_tiles_q4_k_r4<mmq_y, nwarps, need_check>;
    static constexpr vec_dot_mmq_t    vec_dot_mma  = vec_dot_q8_1_q8_1_mma<mmq_x, mmq_y, nwarps>;
    static constexpr vec_dot_mmq_t    vec_dot_dp4a = vec_dot_q4_K_q8_1_dp4a<mmq_x, mmq_y, nwarps>;
};

DECL_MMQ_CASE(GGML_TYPE_Q4_K_R4);
