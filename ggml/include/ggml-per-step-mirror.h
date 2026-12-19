#pragma once

#include <stddef.h>
#include <stdint.h>

// tagged metadata on DeltaNet/SSM-conv staging tensors for async mirror to pinned host ring
#define GGML_PER_STEP_HOST_MIRROR_MAGIC 0x54535043u

struct ggml_per_step_host_mirror {
    uint32_t magic;
    void *   host_dst;
    size_t   max_bytes;
};

// In-VRAM replay rollback metadata for DeltaNet: keeps just S_0 and packed (q,k,v,g,beta)
// inputs on GPU instead of full per-step states (way less VRAM, no PCIe D2H spam, bit-exact FP32).
#define GGML_PER_STEP_REPLAY_MAGIC 0x54535052u

struct ggml_per_step_replay_meta {
    uint32_t magic;
    float *  s0_gpu;          // [head_dim * head_dim * n_heads] fp32 initial state
    float *  inputs_gpu;      // packed [q, k, v, g, beta]
    float *  scratch_out_gpu; // shared scratch [head_dim * n_heads * max_save_tokens]
    int32_t  max_save_tokens; // max_tokens - 1
    int32_t  head_dim;
    int32_t  n_heads;
    int32_t  n_heads_kq;
    int32_t  repeat_type;
};

// Pre-batch Conv1D state snapshot for full-batch (step = -1) rollback alongside DeltaNet S_0.
#define GGML_PER_STEP_CONV0_MAGIC 0x54535044u

struct ggml_per_step_conv0_meta {
    uint32_t magic;
    float *  conv0_gpu;
    size_t   conv_bytes;
};
