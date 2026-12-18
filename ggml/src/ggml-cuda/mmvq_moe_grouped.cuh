// Expert-grouped batched MoE MMVQ for small decode/verify batches (T=2..16).
// Groups active experts on GPU (cuda-graph safe) and reuses dequantized weights across tokens.

#pragma once

#include "common.cuh"

static constexpr int MOE_GRP_MAX_TOK    = 4;
static constexpr int MOE_GRP_MAX_GROUPS = 256;

struct moe_grouped_meta {
    int32_t n_groups;
    int32_t slot_id[MOE_GRP_MAX_GROUPS];
    uint8_t count[MOE_GRP_MAX_GROUPS];
    alignas(16) uint8_t tok_idx[MOE_GRP_MAX_GROUPS][MOE_GRP_MAX_TOK];
    alignas(16) uint8_t pair_idx[MOE_GRP_MAX_GROUPS][MOE_GRP_MAX_TOK];
};

bool ggml_cuda_moe_grouped_type_supported(ggml_type type);

void ggml_cuda_moe_group_ids(
    const char * ids_data, uint64_t ids_nb0, uint64_t ids_nb1,
    int n_ids, int Ny, moe_grouped_meta * meta, cudaStream_t stream);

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
    cudaStream_t stream);

void ggml_cuda_op_mul_mat_vec_q_grouped(
    ggml_backend_cuda_context & ctx,
    ggml_type type,
    const char * vx, const char * vy, float * dst,
    const void * bias, uint64_t bias_nb1,
    int ncols_x, int nrows_x, int nrows_y, int nrows_dst,
    uint64_t nb02, int max_groups,
    const moe_grouped_meta * meta,
    cudaStream_t stream);
