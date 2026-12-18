#include "llama-nvme-uring.h"
#include "llama-impl.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>

#if defined(__linux__)
#include <fcntl.h>
#include <linux/io_uring.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#define JT_HAS_LINUX_IO_URING 1
#else
#define JT_HAS_LINUX_IO_URING 0
#endif

namespace {

#if JT_HAS_LINUX_IO_URING
static inline int sys_io_uring_setup(unsigned entries, struct io_uring_params * p) {
    return (int) syscall(__NR_io_uring_setup, entries, p);
}

static inline int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return (int) syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0);
}

static inline int sys_io_uring_register(int fd, unsigned opcode, const void * arg, unsigned nr_args) {
    return (int) syscall(__NR_io_uring_register, fd, opcode, arg, nr_args);
}
#endif

} // namespace

llama_nvme_uring::llama_nvme_uring() = default;

llama_nvme_uring::~llama_nvme_uring() {
    shutdown();
}

uint64_t llama_nvme_uring::file_size(uint16_t file_idx) const {
    if (file_idx >= file_sizes_.size()) return 0;
    return file_sizes_[file_idx];
}

bool llama_nvme_uring::has_ready_cqe() const {
#if JT_HAS_LINUX_IO_URING
    if (!ready_) return false;
    if (!using_uring_) return !fallback_done_.empty();
    return *cq_head_ != __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
#else
    return false;
#endif
}

bool llama_nvme_uring::wait_any_ready(llama_nvme_uring & a, llama_nvme_uring & b, int timeout_ms) {
#if JT_HAS_LINUX_IO_URING
    if (a.has_ready_cqe() || b.has_ready_cqe()) return true;
    struct pollfd pfds[2] = {};
    nfds_t nfds = 0;
    if (a.is_ready() && a.is_uring() && a.inflight() > 0 && a.ring_fd() >= 0) {
        pfds[nfds].fd = a.ring_fd();
        pfds[nfds].events = POLLIN;
        ++nfds;
    }
    if (b.is_ready() && b.is_uring() && b.inflight() > 0 && b.ring_fd() >= 0) {
        pfds[nfds].fd = b.ring_fd();
        pfds[nfds].events = POLLIN;
        ++nfds;
    }
    if (nfds == 0) return false;
    int rc = ::poll(pfds, nfds, timeout_ms);
    return rc > 0;
#else
    (void) a; (void) b; (void) timeout_ms;
    return false;
#endif
}

bool llama_nvme_uring::init(const std::vector<std::string> & file_paths,
                            uint32_t ring_entries,
                            bool request_direct) {
    shutdown();
#if JT_HAS_LINUX_IO_URING
    if (file_paths.empty()) return false;

    fds_.reserve(file_paths.size());
    file_sizes_.reserve(file_paths.size());

    bool all_direct = request_direct;
    for (const std::string & path : file_paths) {
        int fd = -1;
        if (request_direct) {
            fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
            if (fd < 0 && (errno == EINVAL || errno == EPERM || errno == EOPNOTSUPP)) {
                all_direct = false;
                fd = ::open(path.c_str(), O_RDONLY);
            }
        } else {
            fd = ::open(path.c_str(), O_RDONLY);
        }
        if (fd < 0) {
            LLAMA_LOG_ERROR("jt_nvme_uring: failed to open '%s': %s\n", path.c_str(), std::strerror(errno));
            shutdown();
            return false;
        }
        struct stat st {};
        if (::fstat(fd, &st) != 0) {
            LLAMA_LOG_ERROR("jt_nvme_uring: fstat failed on '%s': %s\n", path.c_str(), std::strerror(errno));
            ::close(fd);
            shutdown();
            return false;
        }
        fds_.push_back(fd);
        buf_fds_.push_back(::open(path.c_str(), O_RDONLY));
        file_sizes_.push_back((uint64_t) st.st_size);
    }
    using_direct_ = all_direct;

    // raw io_uring setup (no liburing dependency); optional SQPOLL via JT_NVME_SQPOLL=1
    const bool want_sqpoll = []() {
        const char * e = std::getenv("JT_NVME_SQPOLL");
        return e && *e && std::atoi(e) != 0;
    }();
    struct io_uring_params p {};
    uint32_t entries = std::max<uint32_t>(64, ring_entries);
    if (want_sqpoll) {
        p.flags = IORING_SETUP_SQPOLL;
        p.sq_thread_idle = 1000;
        ring_fd_ = sys_io_uring_setup(entries, &p);
        if (ring_fd_ >= 0) {
            using_sqpoll_ = true;
        } else {
            LLAMA_LOG_WARN("jt_nvme_uring: IORING_SETUP_SQPOLL failed (%s); retrying standard ring\n", std::strerror(errno));
            std::memset(&p, 0, sizeof(p));
            ring_fd_ = sys_io_uring_setup(entries, &p);
        }
    } else {
        ring_fd_ = sys_io_uring_setup(entries, &p);
    }
    if (ring_fd_ >= 0) {
        sq_sz_ = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_sz_ > sq_sz_) sq_sz_ = cq_sz_;
            cq_sz_ = sq_sz_;
        }
        void * sqp = ::mmap(nullptr, sq_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
        void * cqp = (p.features & IORING_FEAT_SINGLE_MMAP)
                ? sqp
                : ::mmap(nullptr, cq_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_CQ_RING);
        sqes_sz_ = p.sq_entries * sizeof(struct io_uring_sqe);
        void * sqesp = ::mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES);

        if (sqp != MAP_FAILED && cqp != MAP_FAILED && sqesp != MAP_FAILED) {
            sq_ptr_ = sqp;
            cq_ptr_ = cqp;
            sqes_   = sqesp;
            sq_entries_ = p.sq_entries;

            uint8_t * sqb = (uint8_t *) sq_ptr_;
            uint8_t * cqb = (uint8_t *) cq_ptr_;
            sq_head_  = (uint32_t *) (sqb + p.sq_off.head);
            sq_tail_  = (uint32_t *) (sqb + p.sq_off.tail);
            sq_mask_  = (uint32_t *) (sqb + p.sq_off.ring_mask);
            sq_flags_ = (uint32_t *) (sqb + p.sq_off.flags);
            sq_array_ = (uint32_t *) (sqb + p.sq_off.array);
            sq_local_tail_ = *sq_tail_;
            pending_sqes_  = 0;

            cq_head_  = (uint32_t *) (cqb + p.cq_off.head);
            cq_tail_  = (uint32_t *) (cqb + p.cq_off.tail);
            cq_mask_  = (uint32_t *) (cqb + p.cq_off.ring_mask);
            cqes_     = (void *)     (cqb + p.cq_off.cqes);

            using_uring_ = true;
        } else {
            if (sqesp != MAP_FAILED) ::munmap(sqesp, sqes_sz_);
            if (cqp != MAP_FAILED && cqp != sqp) ::munmap(cqp, cq_sz_);
            if (sqp != MAP_FAILED) ::munmap(sqp, sq_sz_);
            ::close(ring_fd_);
            ring_fd_ = -1;
            using_uring_ = false;
            using_sqpoll_ = false;
            LLAMA_LOG_WARN("jt_nvme_uring: mmap of io_uring rings failed; falling back to pread\n");
        }
    } else {
        LLAMA_LOG_WARN("jt_nvme_uring: io_uring_setup failed (%s); falling back to pread\n", std::strerror(errno));
        using_uring_ = false;
        using_sqpoll_ = false;
    }

    ready_ = true;
    LLAMA_LOG_INFO("jt_nvme_uring: initialized (%zu shard(s), mode=%s, O_DIRECT=%d, sq_entries=%u, sqpoll=%d)\n",
            fds_.size(), using_uring_ ? "io_uring" : "pread", (int) using_direct_, sq_entries_, (int) using_sqpoll_);
    return true;
#else
    (void) file_paths;
    (void) ring_entries;
    (void) request_direct;
    return false;
#endif
}

bool llama_nvme_uring::register_files() {
#if JT_HAS_LINUX_IO_URING
    if (!ready_ || !using_uring_ || ring_fd_ < 0 || fds_.empty()) return false;
    if (files_registered_) return true;
    const int rc = sys_io_uring_register(ring_fd_, IORING_REGISTER_FILES, fds_.data(), (unsigned) fds_.size());
    if (rc == 0) {
        files_registered_ = true;
        LLAMA_LOG_INFO("jt_nvme_uring: registered %zu fixed file(s) (IOSQE_FIXED_FILE)\n", fds_.size());
        return true;
    }
    LLAMA_LOG_WARN("jt_nvme_uring: IORING_REGISTER_FILES failed (%s); using standard fds\n", std::strerror(errno));
    return false;
#else
    return false;
#endif
}

bool llama_nvme_uring::register_buffers(const std::vector<std::pair<void *, size_t>> & bufs) {
#if JT_HAS_LINUX_IO_URING
    if (!ready_ || !using_uring_ || ring_fd_ < 0 || bufs.empty()) return false;
    unregister_buffers();
    std::vector<struct iovec> iovs(bufs.size());
    size_t total_bytes = 0;
    for (size_t i = 0; i < bufs.size(); ++i) {
        iovs[i].iov_base = bufs[i].first;
        iovs[i].iov_len  = bufs[i].second;
        total_bytes += bufs[i].second;
    }
    if (geteuid() == 0) {
        struct rlimit rl = {};
        if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur < total_bytes + (64u << 20)) {
            rl.rlim_cur = RLIM_INFINITY;
            rl.rlim_max = RLIM_INFINITY;
            (void) setrlimit(RLIMIT_MEMLOCK, &rl);
        }
    }
    const int rc = sys_io_uring_register(ring_fd_, IORING_REGISTER_BUFFERS, iovs.data(), (unsigned) iovs.size());
    if (rc == 0) {
        registered_bufs_ = bufs;
        buffers_registered_ = true;
        LLAMA_LOG_INFO("jt_nvme_uring: registered %zu fixed buffer(s) (%.2f MiB, IORING_OP_READ_FIXED)\n",
                bufs.size(), total_bytes / 1048576.0);
        return true;
    }
    LLAMA_LOG_WARN("jt_nvme_uring: IORING_REGISTER_BUFFERS (%zu bufs, %.2f MiB) failed (%s); falling back to IORING_OP_READ\n",
            bufs.size(), total_bytes / 1048576.0, std::strerror(errno));
    return false;
#else
    (void) bufs;
    return false;
#endif
}

void llama_nvme_uring::unregister_buffers() {
#if JT_HAS_LINUX_IO_URING
    if (buffers_registered_ && ring_fd_ >= 0) {
        sys_io_uring_register(ring_fd_, IORING_UNREGISTER_BUFFERS, nullptr, 0);
    }
    buffers_registered_ = false;
    registered_bufs_.clear();
#endif
}

void llama_nvme_uring::shutdown() {
#if JT_HAS_LINUX_IO_URING
    // drain in-flight DMAs before unregistering or freeing pinned host memory!
    if (ready_ && using_uring_ && inflight_ > 0) {
        std::vector<completion> tmp;
        submit(0);
        while (inflight_ > 0) {
            tmp.clear();
            reap(tmp, true);
        }
    }
    unregister_buffers();
    if (files_registered_ && ring_fd_ >= 0) {
        sys_io_uring_register(ring_fd_, IORING_UNREGISTER_FILES, nullptr, 0);
        files_registered_ = false;
    }
    if (sqes_) {
        ::munmap(sqes_, sqes_sz_);
        sqes_ = nullptr;
    }
    if (cq_ptr_ && cq_ptr_ != sq_ptr_) {
        ::munmap(cq_ptr_, cq_sz_);
    }
    cq_ptr_ = nullptr;
    if (sq_ptr_) {
        ::munmap(sq_ptr_, sq_sz_);
        sq_ptr_ = nullptr;
    }
    if (ring_fd_ >= 0) {
        ::close(ring_fd_);
        ring_fd_ = -1;
    }
    for (int fd : fds_) {
        if (fd >= 0) ::close(fd);
    }
    fds_.clear();
    for (int fd : buf_fds_) {
        if (fd >= 0) ::close(fd);
    }
    buf_fds_.clear();
    file_sizes_.clear();
    fallback_pending_.clear();
    fallback_done_.clear();
    inflight_ = 0;
    pending_sqes_ = 0;
    sq_flags_ = nullptr;
    using_uring_ = false;
    using_direct_ = false;
    using_sqpoll_ = false;
    ready_ = false;
#endif
}

bool llama_nvme_uring::enqueue_read(uint16_t file_idx, uint64_t file_offset, void * dst, uint32_t len, uint64_t user_data) {
    return enqueue_read_impl(file_idx, file_offset, dst, len, false, 0, user_data);
}

bool llama_nvme_uring::enqueue_read_fixed(uint16_t file_idx, uint64_t file_offset, void * dst, uint32_t len,
                                          uint16_t buf_idx, uint64_t user_data) {
    return enqueue_read_impl(file_idx, file_offset, dst, len, true, buf_idx, user_data);
}

bool llama_nvme_uring::enqueue_read_impl(uint16_t file_idx, uint64_t file_offset, void * dst, uint32_t len,
                                         bool use_fixed_buf, uint16_t buf_idx, uint64_t user_data) {
#if JT_HAS_LINUX_IO_URING
    if (!ready_ || file_idx >= fds_.size() || !dst || len == 0) return false;
    if (!using_uring_) {
        fallback_pending_.push_back({ file_idx, file_offset, dst, len, user_data });
        ++inflight_;
        return true;
    }
    // make sure there's room in the SQ ring
    const uint32_t head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
    if ((sq_local_tail_ - head) >= sq_entries_) {
        if (!submit(0)) return false;
        const uint32_t head2 = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
        if ((sq_local_tail_ - head2) >= sq_entries_) {
            // ring full, wait for at least one completion
            if (!submit(1)) return false;
        }
    }
    bool do_fixed = false;
    if (use_fixed_buf && buffers_registered_ && buf_idx < registered_bufs_.size()) {
        const uintptr_t base = (uintptr_t) registered_bufs_[buf_idx].first;
        const size_t    cap  = registered_bufs_[buf_idx].second;
        const uintptr_t ptr  = (uintptr_t) dst;
        if (ptr >= base && (size_t) (ptr - base) <= cap && (size_t) len <= cap - (size_t) (ptr - base)) {
            do_fixed = true;
        }
    }
    const uint32_t idx = sq_local_tail_ & *sq_mask_;
    auto * sqe = &static_cast<struct io_uring_sqe *>(sqes_)[idx];
    std::memset(sqe, 0, sizeof(*sqe));
    sqe->opcode    = do_fixed ? IORING_OP_READ_FIXED : IORING_OP_READ;
    sqe->flags     = files_registered_ ? IOSQE_FIXED_FILE : 0;
    sqe->fd        = files_registered_ ? (int32_t) file_idx : fds_[file_idx];
    sqe->off       = file_offset;
    sqe->addr      = (uint64_t) (uintptr_t) dst;
    sqe->len       = len;
    sqe->buf_index = do_fixed ? buf_idx : 0;
    sqe->user_data = user_data;
    sq_array_[idx] = idx;
    ++sq_local_tail_;
    ++pending_sqes_;
    ++inflight_;
    return true;
#else
    (void) file_idx; (void) file_offset; (void) dst; (void) len; (void) use_fixed_buf; (void) buf_idx; (void) user_data;
    return false;
#endif
}

bool llama_nvme_uring::submit(uint32_t min_complete) {
#if JT_HAS_LINUX_IO_URING
    if (!ready_) return false;
    if (!using_uring_) {
        for (const auto & r : fallback_pending_) {
            ssize_t got = ::pread(fds_[r.file_idx], r.dst, r.len, (off_t) r.file_offset);
            int32_t res = (got < 0) ? -errno : (int32_t) got;
            fallback_done_.push_back({ r.user_data, res });
        }
        fallback_pending_.clear();
        return true;
    }
    if (pending_sqes_ == 0 && min_complete == 0) return true;
    if (pending_sqes_ > 0) {
        __atomic_store_n(sq_tail_, sq_local_tail_, __ATOMIC_RELEASE);
    }
    uint32_t to_sub = pending_sqes_;
    pending_sqes_ = 0;
    if (using_sqpoll_) {
        unsigned flags = (min_complete > 0) ? IORING_ENTER_GETEVENTS : 0u;
        if (sq_flags_ && (__atomic_load_n(sq_flags_, __ATOMIC_ACQUIRE) & IORING_SQ_NEED_WAKEUP)) {
            flags |= IORING_ENTER_SQ_WAKEUP;
        }
        if (flags == 0u) return true;
        while (true) {
            int rc = sys_io_uring_enter(ring_fd_, 0, min_complete, flags);
            if (rc >= 0) return true;
            if (errno == EINTR) continue;
            LLAMA_LOG_ERROR("jt_nvme_uring: sqpoll io_uring_enter failed: %s\n", std::strerror(errno));
            return false;
        }
    }
    const unsigned flags = (min_complete > 0) ? IORING_ENTER_GETEVENTS : 0u;
    while (true) {
        int rc = sys_io_uring_enter(ring_fd_, to_sub, min_complete, flags);
        if (rc >= 0) {
            if ((uint32_t) rc < to_sub) {
                to_sub -= (uint32_t) rc;
                continue;
            }
            return true;
        }
        if (errno == EINTR) continue;
        LLAMA_LOG_ERROR("jt_nvme_uring: io_uring_enter failed: %s\n", std::strerror(errno));
        return false;
    }
#else
    (void) min_complete;
    return false;
#endif
}

size_t llama_nvme_uring::reap(std::vector<completion> & out, bool wait_one) {
#if JT_HAS_LINUX_IO_URING
    if (!ready_) return 0;
    if (!using_uring_) {
        if (!fallback_pending_.empty()) submit(0);
        size_t n = fallback_done_.size();
        for (const auto & c : fallback_done_) out.push_back(c);
        fallback_done_.clear();
        inflight_ = (inflight_ >= n) ? (inflight_ - n) : 0;
        return n;
    }
    uint32_t head = *cq_head_;
    uint32_t tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
    if (head == tail && wait_one && inflight_ > 0) {
        if (!submit(1)) return 0;
        tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
    }
    size_t reaped = 0;
    const auto * cqes = static_cast<const struct io_uring_cqe *>(cqes_);
    while (head != tail) {
        const struct io_uring_cqe & cqe = cqes[head & *cq_mask_];
        out.push_back({ cqe.user_data, cqe.res });
        ++head;
        ++reaped;
    }
    if (reaped > 0) {
        __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
        inflight_ = (inflight_ >= reaped) ? (inflight_ - reaped) : 0;
    }
    return reaped;
#else
    (void) out; (void) wait_one;
    return 0;
#endif
}

bool llama_nvme_uring::pread_exact(uint16_t file_idx, uint64_t file_offset, void * dst, size_t len, size_t min_valid) {
#if JT_HAS_LINUX_IO_URING
    if (!ready_ || file_idx >= fds_.size() || !dst) return false;
    const int fd = (file_idx < buf_fds_.size() && buf_fds_[file_idx] >= 0) ? buf_fds_[file_idx] : fds_[file_idx];
    size_t done = 0;
    while (done < min_valid) {
        ssize_t got = ::pread(fd, (uint8_t *) dst + done, len - done, (off_t) (file_offset + done));
        if (got < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (got == 0) break;
        done += (size_t) got;
    }
    return done >= min_valid;
#else
    (void) file_idx; (void) file_offset; (void) dst; (void) len; (void) min_valid;
    return false;
#endif
}
