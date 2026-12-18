#pragma once

// Async CUDA copy-stream helpers for MoE lookahead and prefill streaming.
// Kept out of ggml-cuda.h so touching this doesn't recompile every cuda kernel TU.

#include "ggml.h"
#include "ggml-backend.h"

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_CUDA_COPY_RING_EVENTS 8

// async H2D on the backend's dedicated copy stream (overlaps with stream 0 compute)
GGML_API void ggml_backend_cuda_set_tensor_async_copy(
        ggml_backend_t        backend,
        struct ggml_tensor  * tensor,
        const void          * data,
        size_t                offset,
        size_t                size);

// make stream 0 wait on the copy stream without blocking host cpu
GGML_API void ggml_backend_cuda_copy_stream_sync_to_compute(ggml_backend_t backend);

GGML_API void ggml_backend_cuda_copy_stream_synchronize(ggml_backend_t backend);

// non-blocking event polling + ring events + async d2d/d2h for streaming prefill
GGML_API void ggml_backend_cuda_compute_stream_record_event(ggml_backend_t backend);
GGML_API bool ggml_backend_cuda_compute_stream_event_ready(ggml_backend_t backend);
GGML_API void ggml_backend_cuda_copy_stream_record_ring_event(ggml_backend_t backend, int slot);
GGML_API bool ggml_backend_cuda_copy_stream_ring_event_ready(ggml_backend_t backend, int slot);
GGML_API void ggml_backend_cuda_copy_stream_ring_event_sync(ggml_backend_t backend, int slot);
GGML_API void ggml_backend_cuda_copy_d2d_async(
        ggml_backend_t             backend,
        struct ggml_tensor       * dst,
        size_t                     dst_offset,
        const struct ggml_tensor * src,
        size_t                     src_offset,
        size_t                     size);
GGML_API void ggml_backend_cuda_get_tensor_async_copy(
        ggml_backend_t             backend,
        const struct ggml_tensor * tensor,
        void                     * data,
        size_t                     offset,
        size_t                     size);

#ifdef __cplusplus
}
#endif
