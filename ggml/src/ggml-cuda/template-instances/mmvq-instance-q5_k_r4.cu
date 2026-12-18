#include "../iqk_mmvq_templates.cuh"

// Vectorized 128-bit coalesced Q5_K_R4 x Q8_1 MMVQ kernel (vdr=4, 8 threads/super-block, 1 full 32-col sub-block/thread).
// block_q5_k_r4 is 704 bytes (64-byte aligned); d at 0, qh at 64, qs at 192 (all 16-byte int4 aligned).
// Split-half accumulation keeps live registers minimal while loading qh, scales, d, and bq8_1.ds once per 32-col block.
__device__ __forceinline__ void vec_dot_q5_k_r4_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float * result) {

    const block_q5_k_r4 * bq5 = (const block_q5_k_r4 *)vbq + kbx;

    // iqs is 0, 4, 8, ..., 28 -> ib32 = iqs >> 2 in 0..7 (full 32-column sub-block)
    const int ib32 = iqs >> 2;

    const float d8 = __low2float(bq8_1[ib32].ds);
    const int * q8 = (const int *)bq8_1[ib32].qs;
    const int4 * q4_v4 = (const int4 *)bq5->qs;
    const int4 vh = ((const int4 *)bq5->qh)[ib32];
    const uint32_t * wh = (const uint32_t *)&vh;

    int sumi[4] = {0, 0, 0, 0};
    int sum8 = 0;

    // First 16 columns (cols 0..15): v0 = cols 0..3 / 8..11, v2 = cols 4..7 / 12..15
    {
        const int q8_0 = q8[0], q8_1 = q8[1], q8_2 = q8[2], q8_3 = q8[3];
        sum8 = ggml_cuda_dp4a(0x01010101, q8_0, ggml_cuda_dp4a(0x01010101, q8_1, 0))
             + ggml_cuda_dp4a(0x01010101, q8_2, ggml_cuda_dp4a(0x01010101, q8_3, 0));

        const int4 v0 = q4_v4[4*ib32 + 0];
        const int4 v2 = q4_v4[4*ib32 + 2];
        const uint32_t * w0 = (const uint32_t *)&v0;
        const uint32_t * w2 = (const uint32_t *)&v2;

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t a0 = w0[k];
            const uint32_t a2 = w2[k];
            const uint32_t h  = wh[k];
            int s = 0;
            s = ggml_cuda_dp4a(((a0     ) & 0x0F0F0F0F) | ((h << 4) & 0x10101010), q8_0, s);
            s = ggml_cuda_dp4a(((a2     ) & 0x0F0F0F0F) | ((h << 2) & 0x10101010), q8_1, s);
            s = ggml_cuda_dp4a(((a0 >> 4) & 0x0F0F0F0F) | ((h << 3) & 0x10101010), q8_2, s);
            s = ggml_cuda_dp4a(((a2 >> 4) & 0x0F0F0F0F) | ((h << 1) & 0x10101010), q8_3, s);
            sumi[k] = s;
        }
    }

    // Second 16 columns (cols 16..31): v1 = cols 16..19 / 24..27, v3 = cols 20..23 / 28..31
    {
        const int q8_4 = q8[4], q8_5 = q8[5], q8_6 = q8[6], q8_7 = q8[7];
        sum8 += ggml_cuda_dp4a(0x01010101, q8_4, ggml_cuda_dp4a(0x01010101, q8_5, 0))
              + ggml_cuda_dp4a(0x01010101, q8_6, ggml_cuda_dp4a(0x01010101, q8_7, 0));

        const int4 v1 = q4_v4[4*ib32 + 1];
        const int4 v3 = q4_v4[4*ib32 + 3];
        const uint32_t * w1 = (const uint32_t *)&v1;
        const uint32_t * w3 = (const uint32_t *)&v3;

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t a1 = w1[k];
            const uint32_t a3 = w3[k];
            const uint32_t h  = wh[k];
            int s = sumi[k];
            s = ggml_cuda_dp4a(((a1     ) & 0x0F0F0F0F) | ((h     ) & 0x10101010), q8_4, s);
            s = ggml_cuda_dp4a(((a3     ) & 0x0F0F0F0F) | ((h >> 2) & 0x10101010), q8_5, s);
            s = ggml_cuda_dp4a(((a1 >> 4) & 0x0F0F0F0F) | ((h >> 1) & 0x10101010), q8_6, s);
            s = ggml_cuda_dp4a(((a3 >> 4) & 0x0F0F0F0F) | ((h >> 3) & 0x10101010), q8_7, s);
            sumi[k] = s;
        }
    }

    const float s8 = d8 * (float)sum8;

    const uint32_t sl = ((const uint32_t *)bq5->scales_l)[ib32];
    const uint32_t sh = ((const uint32_t *)bq5->scales_h)[ib32 & 3] >> (4*(ib32 >> 2));
    const uint32_t sc32 = (sl & 0x0F0F0F0F) | ((sh & 0x03030303) << 4);
    const uint32_t mn32 = ((sl >> 4) & 0x0F0F0F0F) | ((sh & 0x0C0C0C0C) << 2);
    const uint8_t * sc8 = (const uint8_t *)&sc32;
    const uint8_t * mn8 = (const uint8_t *)&mn32;

    const int4 vd = *(const int4 *)bq5->d;
    const half * dh = (const half *)&vd;

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        result[k] += __half2float(dh[k])     * d8 * (float)sc8[k] * (float)sumi[k]
                   - __half2float(dh[k + 4]) * s8 * (float)mn8[k];
    }
}

void mul_mat_vec_q5_k_r4_q8_1_cuda(const mmvq_args & args, cudaStream_t stream) {
    iqk_mul_mat_vec_q_cuda<GGML_TYPE_Q5_K_R4, 4, vec_dot_q5_k_r4_q8_1, 4>(args, stream);
}
