#include "common.cuh"

void ggml_cuda_op_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_delta_net_replay_restore(ggml_backend_cuda_context & ctx, void * ssm_dst, const void * replay_meta, int n_replay);
