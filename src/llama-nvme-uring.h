#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

// Thin raw-syscall Linux io_uring O_DIRECT async file reader (no liburing dep).
// Supports optional fixed files/buffers and SQPOLL, falling back to plain pread if unavailable.
class llama_nvme_uring {
public:
    struct completion {
        uint64_t user_data = 0;
        int32_t  res       = 0;
    };

    llama_nvme_uring();
    ~llama_nvme_uring();

    llama_nvme_uring(const llama_nvme_uring &) = delete;
    llama_nvme_uring & operator=(const llama_nvme_uring &) = delete;

    bool init(const std::vector<std::string> & file_paths,
              uint32_t ring_entries = 256,
              bool request_direct = true);

    void shutdown();

    // optional fixed-fd / fixed-buf registration (falls back to normal READ if memlock is too tight)
    bool register_files();
    bool register_buffers(const std::vector<std::pair<void *, size_t>> & bufs);
    void unregister_buffers();

    bool     is_ready()              const { return ready_; }
    bool     is_uring()              const { return using_uring_; }
    bool     is_direct()             const { return using_direct_; }
    bool     is_sqpoll()             const { return using_sqpoll_; }
    bool     has_registered_files()  const { return files_registered_; }
    bool     has_registered_buffers() const { return buffers_registered_; }
    size_t   inflight()              const { return inflight_; }
    int      ring_fd()               const { return ring_fd_; }
    bool     has_ready_cqe()         const;
    uint64_t file_size(uint16_t file_idx) const;

    // poll() on both rings until either has a CQE ready
    static bool wait_any_ready(llama_nvme_uring & a, llama_nvme_uring & b, int timeout_ms = 2);

    // O_DIRECT requires 4096-byte alignment on offset, dst, and len (len may cross EOF)
    bool enqueue_read(uint16_t file_idx, uint64_t file_offset, void * dst, uint32_t len, uint64_t user_data);

    // READ_FIXED path; falls back to regular READ if buffers aren't registered
    bool enqueue_read_fixed(uint16_t file_idx, uint64_t file_offset, void * dst, uint32_t len,
                            uint16_t buf_idx, uint64_t user_data);

    bool submit(uint32_t min_complete = 0);

    size_t reap(std::vector<completion> & out, bool wait_one = false);

    // sync fallback for short reads / recovery
    bool pread_exact(uint16_t file_idx, uint64_t file_offset, void * dst, size_t len, size_t min_valid);

private:
    struct sync_req {
        uint16_t file_idx;
        uint64_t file_offset;
        void *   dst;
        uint32_t len;
        uint64_t user_data;
    };

    bool enqueue_read_impl(uint16_t file_idx, uint64_t file_offset, void * dst, uint32_t len,
                           bool use_fixed_buf, uint16_t buf_idx, uint64_t user_data);

    bool ready_              = false;
    bool using_uring_        = false;
    bool using_direct_       = false;
    bool using_sqpoll_       = false;
    bool files_registered_   = false;
    bool buffers_registered_ = false;

    std::vector<int>                       fds_;
    std::vector<int>                       buf_fds_;
    std::vector<uint64_t>                  file_sizes_;
    std::vector<std::pair<void *, size_t>> registered_bufs_;

    int      ring_fd_   = -1;
    void *   sq_ptr_    = nullptr;
    void *   cq_ptr_    = nullptr;
    size_t   sq_sz_     = 0;
    size_t   cq_sz_     = 0;
    void *   sqes_      = nullptr;
    size_t   sqes_sz_   = 0;
    uint32_t sq_entries_= 0;

    uint32_t * sq_head_  = nullptr;
    uint32_t * sq_tail_  = nullptr;
    uint32_t * sq_mask_  = nullptr;
    uint32_t * sq_flags_ = nullptr;
    uint32_t * sq_array_ = nullptr;
    uint32_t   sq_local_tail_ = 0;
    uint32_t   pending_sqes_  = 0;

    uint32_t * cq_head_  = nullptr;
    uint32_t * cq_tail_  = nullptr;
    uint32_t * cq_mask_  = nullptr;
    void *     cqes_     = nullptr;

    size_t inflight_ = 0;

    // sync fallback queue when io_uring isn't available
    std::vector<sync_req>   fallback_pending_;
    std::vector<completion> fallback_done_;
};
