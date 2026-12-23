#include "walk.h"

#include "deque.h"
#include "ignore.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <sys/attr.h>
#include <sys/mount.h>
#include <sys/sysctl.h>
#include <sys/vnode.h>
extern ssize_t __getdirentries64(int fd, void *buf, size_t bufsize, off_t *position);
#elif defined(__linux__)
#include <sys/syscall.h>
struct cfd_linux_dirent64 {
    uint64_t d_ino;
    int64_t d_off;
    uint16_t d_reclen;
    uint8_t d_type;
    char d_name[];
};
#endif

constexpr size_t CFD_DIR_BUF_SIZE = 32 * 1024; // 32 KiB page-aligned syscall buffer (2 Apple Silicon pages)
constexpr size_t CFD_ARENA_BLOCK_SIZE = 16 * 1024;
constexpr int32_t CFD_MAX_PINNED_FDS = 2048;
constexpr uint64_t CFD_BOOST_DELAY_NS = 150ULL * 1000000ULL; // 150 ms adaptive boost threshold

// Refcounted pinned parent directory FD so sibling subdirs open via openat(parent_fd, basename)
// without re-traversing the VFS path from AT_FDCWD (heap-allocated, freed when refs hit 0)
typedef struct {
    _Atomic uint32_t refs;
    int fd;
} cfd_pinned_fd_t;

// Immutable ancestor chain node for -L symlink cycle detection (arena-allocated)
typedef struct cfd_ancestor {
    struct cfd_ancestor *parent;
    dev_t dev;
    ino_t ino;
} cfd_ancestor_t;

// Directory job pushed onto Chase-Lev deque (heap-allocated, freed immediately on pop/drain)
typedef struct {
    cfd_ignore_frame_t *ignore_frame;
    cfd_ancestor_t *ancestors;
    cfd_pinned_fd_t *parent_pin;
    dev_t root_dev;
    dev_t dir_dev;
    ino_t dir_ino;
    uint32_t depth;
    uint32_t rel_offset;
    uint32_t path_len;
    uint32_t child_name_off;
    uint32_t expected_entries;
    bool has_dev_ino;
    bool has_expected_entries;
    bool is_apfs;
    char path[];
} cfd_dir_job_t;

// Per-directory child subdir entry stored in reusable per-worker scratch arrays
typedef struct {
    uint32_t name_off;
    uint32_t name_len;
    uint32_t expected_entries;
    dev_t dev;
    ino_t ino;
    bool has_dev_ino;
    bool has_expected_entries;
    bool is_apfs;
} cfd_sub_entry_t;

// Per-entry metadata (populated from getattrlistbulk or lazy fstatat)
typedef struct {
    cfd_obj_kind_t kind;
    bool has_size;
    bool has_mtime;
    bool has_owner;
    bool has_access;
    bool has_dir_count;
    bool has_dev_ino;
    bool is_mountpoint;
    off_t size;
    int64_t mtime_sec;
    uid_t uid;
    gid_t gid;
    uint32_t access_mask;
    uint32_t dir_entry_count;
    dev_t dev;
    ino_t ino;
} cfd_entry_meta_t;

// Prescan result for zero-speculative-ENOENT ignore discovery
typedef struct {
    bool has_git;
    bool has_gitignore;
    bool has_ignore;
    bool has_fdignore;
    bool has_ignore_contain;
} cfd_prescan_t;

struct cfd_walk_ctx;

// Cache-line-aligned per-worker state (zero false sharing across cores)
typedef struct {
    alignas(CFD_CACHE_LINE) struct cfd_walk_ctx *ctx;
    uint32_t id;
    uint32_t rng_state;
    uint32_t dirs_scanned;

    // Lock-free Chase-Lev deque (parallel mode)
    cfd_deque_t deque;

    // Per-worker bump arena for -L symlink ancestor nodes (lazily initialized only under -L)
    cfd_arena_t arena;

    // Lazily allocated page-aligned 32 KiB directory read buffers
    char *dir_buf;
    char *dir_buf2;

    // Reusable overflow buffer for huge directories (> 32 KiB)
    char *big_dir_buf;
    size_t big_dir_cap;

    // Reusable mutable path buffer for inline DFS continuation
    char *cur_path;
    size_t cur_path_cap;

    // Reusable scratch buffer for constructing full/rel paths during matching/ignore checks
    char *tmp_path;
    size_t tmp_path_cap;

    // Reusable per-directory child subdir list & name storage
    cfd_sub_entry_t *subs;
    size_t subs_cap;
    size_t num_subs;
    char *sub_names;
    size_t sub_names_cap;
    size_t sub_names_len;

    // Serial mode LIFO job stack (no atomics when max_threads == 1)
    cfd_dir_job_t **serial_stack;
    size_t serial_len;
    size_t serial_cap;

    // Per-worker zero-copy output buffer & PCRE2 scratch
    cfd_outbuf_t outbuf;
    cfd_match_scratch_t match_scratch;
} cfd_worker_t;

typedef struct cfd_walk_ctx {
    const cfd_config_t *cfg;
    const cfd_matcher_t *matcher;
    cfd_output_t *out;
    cfd_ignore_ctx_t *ignore_ctx;
    _Atomic int *stop_flag;

    // Precomputed filter flags
    uint16_t base_type_mask;
    bool want_exec;
    bool want_empty;
    bool need_meta;
    bool ignore_disabled;
    bool need_prescan;
    bool ultra_fast;
    int32_t max_pinned_fds;
    size_t *ignore_contain_lens;

    // CWD for -p/--full-path absolute matching (captured after -C chdir)
    char cwd[PATH_MAX];
    size_t cwd_len;

#if defined(__APPLE__)
    struct attrlist attr_list;
    bool use_getattrlistbulk;
#elif defined(__linux__)
    _Atomic int use_noatime;
#endif

    // Thread pool & synchronization (cache-line separated)
    uint32_t base_threads;
    uint32_t max_threads;
    uint64_t start_ns;
    cfd_worker_t *workers;
    pthread_t *threads;

    alignas(CFD_CACHE_LINE) _Atomic uint32_t thread_cap;
    _Atomic uint32_t spawned_threads;
    alignas(CFD_CACHE_LINE) _Atomic int64_t active_jobs;
    alignas(CFD_CACHE_LINE) _Atomic int32_t pinned_fds;
    alignas(CFD_CACHE_LINE) _Atomic int done_flag;
    alignas(CFD_CACHE_LINE) _Atomic uint32_t sleeping_count;
    alignas(CFD_CACHE_LINE) _Atomic int had_error;

    alignas(CFD_CACHE_LINE) pthread_mutex_t sleep_mu;
    pthread_cond_t sleep_cv;
} cfd_walk_ctx_t;

// -----------------------------------------------------------------------------
// Low-level helpers
// -----------------------------------------------------------------------------

CFD_INLINE uint64_t monotonic_ns(void) {
    struct timespec ts;
    if (CFD_UNLIKELY(clock_gettime(CLOCK_MONOTONIC, &ts) != 0)) {
        return 0;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

CFD_INLINE uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

CFD_INLINE cfd_obj_kind_t dtype_to_kind(unsigned char dt) {
    switch (dt) {
    case DT_REG:
        return CFD_OBJ_FILE;
    case DT_DIR:
        return CFD_OBJ_DIR;
    case DT_LNK:
        return CFD_OBJ_SYMLINK;
    case DT_SOCK:
        return CFD_OBJ_SOCKET;
    case DT_FIFO:
        return CFD_OBJ_PIPE;
    case DT_BLK:
        return CFD_OBJ_BLOCK;
    case DT_CHR:
        return CFD_OBJ_CHAR;
    default:
        return CFD_OBJ_UNKNOWN;
    }
}

CFD_INLINE cfd_obj_kind_t mode_to_kind(mode_t m) {
    if (S_ISREG(m)) {
        return CFD_OBJ_FILE;
    }
    if (S_ISDIR(m)) {
        return CFD_OBJ_DIR;
    }
    if (S_ISLNK(m)) {
        return CFD_OBJ_SYMLINK;
    }
    if (S_ISSOCK(m)) {
        return CFD_OBJ_SOCKET;
    }
    if (S_ISFIFO(m)) {
        return CFD_OBJ_PIPE;
    }
    if (S_ISBLK(m)) {
        return CFD_OBJ_BLOCK;
    }
    if (S_ISCHR(m)) {
        return CFD_OBJ_CHAR;
    }
    return CFD_OBJ_UNKNOWN;
}

#if defined(__APPLE__)
CFD_INLINE cfd_obj_kind_t vtype_to_kind(fsobj_type_t vt) {
    switch (vt) {
    case VREG:
        return CFD_OBJ_FILE;
    case VDIR:
        return CFD_OBJ_DIR;
    case VLNK:
        return CFD_OBJ_SYMLINK;
    case VSOCK:
        return CFD_OBJ_SOCKET;
    case VFIFO:
        return CFD_OBJ_PIPE;
    case VBLK:
        return CFD_OBJ_BLOCK;
    case VCHR:
        return CFD_OBJ_CHAR;
    default:
        return CFD_OBJ_UNKNOWN;
    }
}
#endif

CFD_INLINE bool is_dot_or_dotdot(const char *name, uint32_t len) {
    if (len == 1 && name[0] == '.') {
        return true;
    }
    if (len == 2 && name[0] == '.' && name[1] == '.') {
        return true;
    }
    return false;
}

static int open_dir_fast(cfd_walk_ctx_t *ctx, int parent_fd, const char *name, bool nofollow) {
    int flags = O_RDONLY | O_DIRECTORY | O_CLOEXEC;
    if (nofollow) {
        flags |= O_NOFOLLOW;
    }
#if defined(__linux__) && defined(O_NOATIME)
    if (atomic_load_explicit(&ctx->use_noatime, memory_order_relaxed)) {
        int fd = openat(parent_fd, name, flags | O_NOATIME);
        if (fd >= 0) {
            return fd;
        }
        if (errno != EPERM) {
            return -1;
        }
        atomic_store_explicit(&ctx->use_noatime, 0, memory_order_relaxed);
    }
#else
    (void)ctx;
#endif
    return openat(parent_fd, name, flags);
}

static bool ensure_buf(char **buf, size_t *cap, size_t need) {
    if (CFD_LIKELY(need <= *cap)) {
        return true;
    }
    size_t ncap = *cap ? *cap * 2 : 1024;
    while (ncap < need) {
        if (ckd_mul(&ncap, ncap, (size_t)2)) {
            ncap = need;
            break;
        }
    }
    char *nb = (char *)realloc(*buf, ncap);
    if (CFD_UNLIKELY(nb == nullptr)) {
        return false;
    }
    *buf = nb;
    *cap = ncap;
    return true;
}

CFD_COLD static bool alloc_dir_buf_slow(char **buf_slot) {
    void *ptr = nullptr;
    if (posix_memalign(&ptr, CFD_PAGE_SIZE, CFD_DIR_BUF_SIZE) != 0 || ptr == nullptr) {
        return false;
    }
    *buf_slot = (char *)ptr;
    return true;
}

CFD_INLINE bool ensure_dir_buf(char **buf_slot) {
    if (CFD_LIKELY(*buf_slot != nullptr)) {
        return true;
    }
    return alloc_dir_buf_slow(buf_slot);
}

CFD_INLINE void pin_unref(cfd_walk_ctx_t *ctx, cfd_pinned_fd_t *pin) {
    if (pin == nullptr) {
        return;
    }
    if (ctx->max_threads == 1) {
        uint32_t cur = atomic_load_explicit(&pin->refs, memory_order_relaxed);
        if (cur == 1) {
            close(pin->fd);
            free(pin);
            int32_t cur_pins = atomic_load_explicit(&ctx->pinned_fds, memory_order_relaxed);
            atomic_store_explicit(&ctx->pinned_fds, cur_pins - 1, memory_order_relaxed);
        } else {
            atomic_store_explicit(&pin->refs, cur - 1, memory_order_relaxed);
        }
        return;
    }
    if (atomic_fetch_sub_explicit(&pin->refs, 1, memory_order_acq_rel) == 1) {
        close(pin->fd);
        free(pin);
        atomic_fetch_sub_explicit(&ctx->pinned_fds, 1, memory_order_relaxed);
    }
}

CFD_COLD static bool worker_push_sub_grow(cfd_worker_t *w, uint32_t nlen) {
    if (w->num_subs == w->subs_cap) {
        size_t ncap = w->subs_cap ? w->subs_cap * 2 : 64;
        cfd_sub_entry_t *ns = (cfd_sub_entry_t *)realloc(w->subs, ncap * sizeof(cfd_sub_entry_t));
        if (CFD_UNLIKELY(ns == nullptr)) {
            return false;
        }
        w->subs = ns;
        w->subs_cap = ncap;
    }
    return ensure_buf(&w->sub_names, &w->sub_names_cap, w->sub_names_len + (size_t)nlen + 1u);
}

CFD_INLINE bool worker_push_sub(cfd_worker_t *w, const char *name, uint32_t nlen, bool has_dev_ino,
                                dev_t dev, ino_t ino, bool has_expected_entries,
                                uint32_t expected_entries, bool is_apfs) {
    if (CFD_UNLIKELY(w->num_subs == w->subs_cap ||
                     w->sub_names_len + (size_t)nlen + 1u > w->sub_names_cap)) {
        if (!worker_push_sub_grow(w, nlen)) {
            return false;
        }
    }
    uint32_t off = (uint32_t)w->sub_names_len;
    memcpy(w->sub_names + off, name, nlen);
    w->sub_names[off + nlen] = '\0';
    w->sub_names_len += (size_t)nlen + 1;

    cfd_sub_entry_t *e = &w->subs[w->num_subs++];
    e->name_off = off;
    e->name_len = nlen;
    e->expected_entries = expected_entries;
    e->dev = dev;
    e->ino = ino;
    e->has_dev_ino = has_dev_ino;
    e->has_expected_entries = has_expected_entries;
    e->is_apfs = is_apfs;
    return true;
}

static cfd_dir_job_t *alloc_dir_job(const char *prefix, uint32_t prefix_len, const char *child,
                                    uint32_t child_len, uint32_t rel_offset, uint32_t depth,
                                    cfd_ignore_frame_t *frame, dev_t root_dev,
                                    cfd_ancestor_t *ancestors, cfd_pinned_fd_t *parent_pin,
                                    bool has_dev_ino, dev_t dev, ino_t ino,
                                    bool has_expected_entries, uint32_t expected_entries,
                                    bool is_apfs) {
    bool need_sep = (prefix_len > 0 && child_len > 0 && prefix[prefix_len - 1] != '/');
    uint32_t child_off = prefix_len + (need_sep ? 1u : 0u);
    uint32_t plen = child_off + child_len;
    size_t sz = sizeof(cfd_dir_job_t) + (size_t)plen + 1u;
    cfd_dir_job_t *job = (cfd_dir_job_t *)malloc(sz);
    if (CFD_UNLIKELY(job == nullptr)) {
        return nullptr;
    }
    job->ignore_frame = frame;
    job->ancestors = ancestors;
    job->parent_pin = parent_pin;
    job->root_dev = root_dev;
    job->dir_dev = dev;
    job->dir_ino = ino;
    job->depth = depth;
    job->rel_offset = rel_offset;
    job->path_len = plen;
    job->child_name_off = child_off;
    job->expected_entries = expected_entries;
    job->has_dev_ino = has_dev_ino;
    job->has_expected_entries = has_expected_entries;
    job->is_apfs = is_apfs;

    char *p = job->path;
    if (prefix_len > 0) {
        memcpy(p, prefix, prefix_len);
        p += prefix_len;
        if (need_sep) {
            *p++ = '/';
        }
    }
    if (child_len > 0) {
        memcpy(p, child, child_len);
        p += child_len;
    }
    *p = '\0';
    return job;
}

static bool has_ancestor_loop(const cfd_ancestor_t *anc, dev_t dev, ino_t ino) {
    for (const cfd_ancestor_t *a = anc; a != nullptr; a = a->parent) {
        if (a->dev == dev && a->ino == ino) {
            return true;
        }
    }
    return false;
}

// Fallback empty-dir check (used on Linux or if ATTR_DIR_ENTRYCOUNT was unavailable)
static bool check_dir_is_empty(cfd_walk_ctx_t *ctx, int parent_fd, const char *name) {
    int fd = open_dir_fast(ctx, parent_fd, name, !ctx->cfg->follow_symlinks);
    if (fd < 0) {
        return false;
    }
    bool empty = true;
    char small_buf[4096];
#if defined(__APPLE__)
    off_t basep = 0;
    for (;;) {
        ssize_t n = __getdirentries64(fd, small_buf, sizeof(small_buf), &basep);
        if (n <= 0) {
            break;
        }
        size_t off = 0;
        while (off < (size_t)n) {
            struct dirent de;
            memcpy(&de, small_buf + off, offsetof(struct dirent, d_name));
            if (de.d_reclen == 0) {
                break;
            }
            const char *en = small_buf + off + offsetof(struct dirent, d_name);
            if (de.d_ino != 0 && de.d_type != DT_WHT && !is_dot_or_dotdot(en, de.d_namlen)) {
                empty = false;
                break;
            }
            off += de.d_reclen;
        }
        if (!empty) {
            break;
        }
    }
#elif defined(__linux__)
    for (;;) {
        long n = syscall(SYS_getdents64, fd, small_buf, sizeof(small_buf));
        if (n <= 0) {
            break;
        }
        size_t off = 0;
        while (off < (size_t)n) {
            struct cfd_linux_dirent64 de;
            memcpy(&de, small_buf + off, sizeof(de));
            if (de.d_reclen == 0) {
                break;
            }
            const char *en = small_buf + off + offsetof(struct cfd_linux_dirent64, d_name);
            uint32_t elen = (uint32_t)strlen(en);
            if (!is_dot_or_dotdot(en, elen)) {
                empty = false;
                break;
            }
            off += de.d_reclen;
        }
        if (!empty) {
            break;
        }
    }
#else
    DIR *d = fdopendir(fd);
    if (d != nullptr) {
        struct dirent *de;
        while ((de = readdir(d)) != nullptr) {
            uint32_t elen = (uint32_t)strlen(de->d_name);
            if (!is_dot_or_dotdot(de->d_name, elen)) {
                empty = false;
                break;
            }
        }
        closedir(d);
        return empty;
    }
#endif
    close(fd);
    return empty;
}

// -----------------------------------------------------------------------------
// Prescan check (zero speculative ENOENT syscalls)
// -----------------------------------------------------------------------------

CFD_INLINE void prescan_check_name(const cfd_walk_ctx_t *ctx, const char *name, uint32_t nlen,
                                   cfd_prescan_t *ps) {
    if (!ctx->ignore_disabled && nlen >= 4 && name[0] == '.') {
        if (nlen == 4 && memcmp(name, ".git", 4) == 0) {
            ps->has_git = true;
        } else if (nlen == 10 && memcmp(name, ".gitignore", 10) == 0) {
            ps->has_gitignore = true;
        } else if (nlen == 7 && memcmp(name, ".ignore", 7) == 0) {
            ps->has_ignore = true;
        } else if (nlen == 9 && memcmp(name, ".fdignore", 9) == 0) {
            ps->has_fdignore = true;
        }
    }
    if (CFD_UNLIKELY(ctx->cfg->num_ignore_contain > 0)) {
        for (size_t i = 0; i < ctx->cfg->num_ignore_contain; ++i) {
            if (ctx->ignore_contain_lens[i] == nlen &&
                memcmp(name, ctx->cfg->ignore_contain[i], nlen) == 0) {
                ps->has_ignore_contain = true;
                break;
            }
        }
    }
}

// Check if directory `dir_name` (relative to `parent_fd`) contains any --ignore-contain marker.
static bool dir_has_ignore_contain(const cfd_walk_ctx_t *ctx, int parent_fd, const char *dir_name,
                                   uint32_t dir_name_len) {
    const cfd_config_t *cfg = ctx->cfg;
    bool need_sep = (dir_name_len > 0 && dir_name[dir_name_len - 1] != '/');
    char stack_buf[4096];

    for (size_t i = 0; i < cfg->num_ignore_contain; ++i) {
        const char *ic = cfg->ignore_contain[i];
        size_t ic_len = ctx->ignore_contain_lens[i];
        if (dir_name_len == 0) {
            if (faccessat(parent_fd, ic, F_OK, 0) == 0) {
                return true;
            }
            continue;
        }
        size_t total = (size_t)dir_name_len + (need_sep ? 1u : 0u) + ic_len;
        char *buf = stack_buf;
        if (CFD_UNLIKELY(total + 1u > sizeof(stack_buf))) {
            buf = (char *)malloc(total + 1u);
            if (buf == nullptr) {
                continue;
            }
        }
        char *p = buf;
        memcpy(p, dir_name, dir_name_len);
        p += dir_name_len;
        if (need_sep) {
            *p++ = '/';
        }
        memcpy(p, ic, ic_len);
        p[ic_len] = '\0';

        bool exists = (faccessat(parent_fd, buf, F_OK, 0) == 0);
        if (buf != stack_buf) {
            free(buf);
        }
        if (exists) {
            return true;
        }
    }
    return false;
}

// -----------------------------------------------------------------------------
// Entry filtering & emission (hot path)
// -----------------------------------------------------------------------------

static bool populate_stat_meta(int dirfd, const char *name, bool follow, cfd_entry_meta_t *meta) {
    struct stat st;
    if (fstatat(dirfd, name, &st, follow ? 0 : AT_SYMLINK_NOFOLLOW) != 0) {
        return false;
    }
    meta->kind = mode_to_kind(st.st_mode);
    meta->size = st.st_size;
    meta->mtime_sec = (int64_t)st.st_mtime;
    meta->uid = st.st_uid;
    meta->gid = st.st_gid;
    meta->access_mask = (uint32_t)st.st_mode;
    meta->dev = st.st_dev;
    meta->ino = st.st_ino;
    meta->has_size = true;
    meta->has_mtime = true;
    meta->has_owner = true;
    meta->has_access = true;
    meta->has_dev_ino = true;
    return true;
}

static void handle_entry(cfd_walk_ctx_t *ctx, cfd_worker_t *w, int dirfd, const char *dir_path,
                         uint32_t dir_path_len, uint32_t rel_offset, uint32_t child_depth,
                         bool can_emit_depth, bool can_descend, const cfd_ignore_frame_t *frame,
                         const cfd_ancestor_t *ancestors, const char *name, uint32_t nlen,
                         cfd_entry_meta_t *meta, bool is_apfs) {
    const cfd_config_t *cfg = ctx->cfg;

    // 1. Skip '.' and '..'
    if (CFD_UNLIKELY(is_dot_or_dotdot(name, nlen))) {
        return;
    }

    // 2. Hidden file check (cheapest possible filter: single byte compare,
    //    unless an explicit non--E !whitelist rule revives a dot-entry)
    if (!cfg->hidden && name[0] == '.') {
        if (CFD_LIKELY(ctx->ignore_disabled ||
                       !cfd_ignore_has_whitelist(ctx->ignore_ctx, frame))) {
            return;
        }
        if (CFD_UNLIKELY(meta->kind == CFD_OBJ_UNKNOWN)) {
            (void)populate_stat_meta(dirfd, name, cfg->follow_symlinks, meta);
        }
        bool dot_is_dir = (meta->kind == CFD_OBJ_DIR);
        const char *dir_rel = (dir_path_len > rel_offset) ? (dir_path + rel_offset) : "";
        uint32_t dir_rel_len = (dir_path_len > rel_offset) ? (dir_path_len - rel_offset) : 0;
        const char *entry_rel = name;
        size_t entry_rel_len = nlen;
        if (dir_rel_len > 0) {
            size_t need = (size_t)dir_rel_len + 1u + (size_t)nlen + 1u;
            if (CFD_LIKELY(ensure_buf(&w->tmp_path, &w->tmp_path_cap, need))) {
                memcpy(w->tmp_path, dir_rel, dir_rel_len);
                w->tmp_path[dir_rel_len] = '/';
                memcpy(w->tmp_path + dir_rel_len + 1, name, nlen);
                w->tmp_path[dir_rel_len + 1 + nlen] = '\0';
                entry_rel = w->tmp_path;
                entry_rel_len = (size_t)dir_rel_len + 1u + (size_t)nlen;
            }
        }
        if (!cfd_ignore_is_whitelisted(ctx->ignore_ctx, frame, entry_rel, entry_rel_len, name, nlen,
                                       dot_is_dir)) {
            return;
        }
    }

    // 3. Resolve unknown d_type or symlink targets if -L is active
    if (CFD_UNLIKELY(meta->kind == CFD_OBJ_UNKNOWN)) {
        (void)populate_stat_meta(dirfd, name, cfg->follow_symlinks, meta);
    } else if (CFD_UNLIKELY(cfg->follow_symlinks && meta->kind == CFD_OBJ_SYMLINK)) {
        // Resolve symlink target; if dangling, keep CFD_OBJ_SYMLINK
        cfd_entry_meta_t target_meta = {0};
        if (populate_stat_meta(dirfd, name, true, &target_meta)) {
            target_meta.is_mountpoint = true; // Target may live on another filesystem
            *meta = target_meta;
        }
    }

    bool is_dir = (meta->kind == CFD_OBJ_DIR);

    // 4. Ignore check (skipped completely when ignore_disabled; frame may be nullptr for -I -E)
    if (!ctx->ignore_disabled) {
        const char *dir_rel = (dir_path_len > rel_offset) ? (dir_path + rel_offset) : "";
        uint32_t dir_rel_len = (dir_path_len > rel_offset) ? (dir_path_len - rel_offset) : 0;
        const char *entry_rel = name;
        size_t entry_rel_len = nlen;
        if (dir_rel_len > 0) {
            size_t need = (size_t)dir_rel_len + 1u + (size_t)nlen + 1u;
            if (CFD_LIKELY(ensure_buf(&w->tmp_path, &w->tmp_path_cap, need))) {
                memcpy(w->tmp_path, dir_rel, dir_rel_len);
                w->tmp_path[dir_rel_len] = '/';
                memcpy(w->tmp_path + dir_rel_len + 1, name, nlen);
                w->tmp_path[dir_rel_len + 1 + nlen] = '\0';
                entry_rel = w->tmp_path;
                entry_rel_len = (size_t)dir_rel_len + 1u + (size_t)nlen;
            }
        }
        if (cfd_ignore_is_ignored(ctx->ignore_ctx, frame, entry_rel, entry_rel_len, name, nlen,
                                  is_dir)) {
            return;
        }
    }

    // 4a. Symlink loop detection under -L: skip emitting and descending into ancestor cycles
    if (CFD_UNLIKELY(cfg->follow_symlinks && is_dir && meta->has_dev_ino &&
                     has_ancestor_loop(ancestors, meta->dev, meta->ino))) {
        if (cfg->show_errors) {
            bool ns = (dir_path_len > 0 && dir_path[dir_path_len - 1] != '/');
            fprintf(stderr, "cfd: File system loop found: %.*s%s%.*s points to an ancestor\n",
                    (int)dir_path_len, dir_path, ns ? "/" : "", (int)nlen, name);
        }
        return;
    }

    // 4b. --ignore-contain suppresses the directory itself AND its subtree (even below min-depth)
    if (CFD_UNLIKELY(is_dir && cfg->num_ignore_contain > 0)) {
        if (dir_has_ignore_contain(ctx, dirfd, name, nlen)) {
            return;
        }
    }

    // 5. Evaluate whether this entry matches all active output filters
    bool matched = can_emit_depth;

    // 5a. Cheap type & size-applicability pre-checks (probe-over-union -t semantics)
    if (matched) {
        if (ctx->base_type_mask != 0 &&
            (cfd_obj_to_type_bit(meta->kind) & ctx->base_type_mask) == 0) {
            matched = false;
        } else if (cfg->num_size_filters > 0 && meta->kind != CFD_OBJ_FILE) {
            matched = false;
        }
    }

    // 5b. Extension check (-e)
    if (matched && !cfd_matcher_ext_ok(ctx->matcher, name, nlen)) {
        matched = false;
    }

    // 5c. Pattern match (basename or -p full absolute path)
    if (matched && !ctx->matcher->match_all) {
        const char *target = name;
        size_t tlen = nlen;
        if (CFD_UNLIKELY(cfg->full_path)) {
            bool is_abs = (dir_path_len > 0 && dir_path[0] == '/');
            const char *rel_dir = dir_path;
            uint32_t rel_dir_len = dir_path_len;
            if (!is_abs) {
                if (rel_dir_len == 1 && rel_dir[0] == '.') {
                    rel_dir = "";
                    rel_dir_len = 0;
                } else if (rel_dir_len >= 2 && rel_dir[0] == '.' && rel_dir[1] == '/') {
                    rel_dir += 2;
                    rel_dir_len -= 2;
                }
            }
            bool cwd_sep = (!is_abs && ctx->cwd_len > 0 && ctx->cwd[ctx->cwd_len - 1] != '/');
            bool dir_sep = (rel_dir_len > 0 && rel_dir[rel_dir_len - 1] != '/');
            size_t base_len = is_abs ? 0u : (ctx->cwd_len + (cwd_sep ? 1u : 0u));
            size_t need = base_len + (size_t)rel_dir_len + (dir_sep ? 1u : 0u) + (size_t)nlen + 1u;
            if (CFD_LIKELY(ensure_buf(&w->tmp_path, &w->tmp_path_cap, need))) {
                char *p = w->tmp_path;
                if (!is_abs && ctx->cwd_len > 0) {
                    memcpy(p, ctx->cwd, ctx->cwd_len);
                    p += ctx->cwd_len;
                    if (cwd_sep) {
                        *p++ = '/';
                    }
                }
                if (rel_dir_len > 0) {
                    memcpy(p, rel_dir, rel_dir_len);
                    p += rel_dir_len;
                    if (dir_sep) {
                        *p++ = '/';
                    }
                }
                memcpy(p, name, nlen);
                p += nlen;
                *p = '\0';
                target = w->tmp_path;
                tlen = (size_t)(p - w->tmp_path);
            }
        }
        if (!cfd_matcher_match(ctx->matcher, target, tlen, &w->match_scratch)) {
            matched = false;
        }
    }

    // 5d. Metadata filters (zero stat if already populated by getattrlistbulk!)
    if (matched && CFD_UNLIKELY(ctx->need_meta)) {
        bool need_stat = false;
        if (cfg->num_size_filters > 0 && !meta->has_size) {
            need_stat = true;
        }
        if ((cfg->has_changed_within || cfg->has_changed_before) && !meta->has_mtime) {
            need_stat = true;
        }
        if (cfg->has_owner && !meta->has_owner) {
            need_stat = true;
        }
        if (ctx->want_empty && meta->kind == CFD_OBJ_FILE && !meta->has_size) {
            need_stat = true;
        }
        if (need_stat) {
            if (!populate_stat_meta(dirfd, name, cfg->follow_symlinks, meta)) {
                matched = false;
            }
        }

        if (matched && cfg->num_size_filters > 0) {
            uint64_t sz = meta->size > 0 ? (uint64_t)meta->size : 0;
            for (size_t i = 0; i < cfg->num_size_filters; ++i) {
                const cfd_size_filter_t *sf = &cfg->size_filters[i];
                if (sf->op == CFD_SIZE_EQ && sz != sf->bytes) {
                    matched = false;
                    break;
                }
                if (sf->op == CFD_SIZE_GT && sz < sf->bytes) {
                    matched = false;
                    break;
                }
                if (sf->op == CFD_SIZE_LT && sz > sf->bytes) {
                    matched = false;
                    break;
                }
            }
        }

        if (matched && cfg->has_changed_within && meta->mtime_sec < cfg->changed_within_sec) {
            matched = false;
        }
        if (matched && cfg->has_changed_before && meta->mtime_sec > cfg->changed_before_sec) {
            matched = false;
        }

        if (matched && cfg->has_owner) {
            if (cfg->owner.has_uid) {
                bool eq = ((uint32_t)meta->uid == cfg->owner.uid);
                if (cfg->owner.negate_uid ? eq : !eq) {
                    matched = false;
                }
            }
            if (matched && cfg->owner.has_gid) {
                bool eq = ((uint32_t)meta->gid == cfg->owner.gid);
                if (cfg->owner.negate_gid ? eq : !eq) {
                    matched = false;
                }
            }
        }

        // -t x refines regular files using effective user executability (gated by mode bits
        // when already fetched via getattrlistbulk -> 0 syscalls on non-executable files)
        if (matched && ctx->want_exec && meta->kind == CFD_OBJ_FILE) {
            if (meta->has_access && (meta->access_mask & 0111u) == 0) {
                matched = false;
            } else if (faccessat(dirfd, name, X_OK, AT_EACCESS) != 0) {
                matched = false;
            }
        }

        // -t e refines regular files and directories (leaves other unioned types like symlinks)
        if (matched && ctx->want_empty &&
            (meta->kind == CFD_OBJ_FILE || meta->kind == CFD_OBJ_DIR)) {
            if (meta->kind == CFD_OBJ_FILE) {
                if (meta->size != 0) {
                    matched = false;
                }
            } else if (meta->has_dir_count) {
                if (meta->dir_entry_count != 0) {
                    matched = false;
                }
            } else if (!check_dir_is_empty(ctx, dirfd, name)) {
                matched = false;
            }
        }
    }

    // 6. Emit match
    if (matched) {
        cfd_output_emit(ctx->out, &w->outbuf, dirfd, dir_path, dir_path_len, name, nlen, is_dir,
                        &w->match_scratch);
    }

    // 7. Queue child directory for descent (unless --prune matched this directory,
    //    or APFS ATTR_DIR_ENTRYCOUNT confirms 0 children!)
    if (is_dir && can_descend && !(cfg->prune && matched)) {
        bool child_is_apfs = is_apfs && !meta->is_mountpoint;
        bool trust_count = child_is_apfs && meta->has_dir_count;
        if (trust_count && meta->dir_entry_count == 0 && !cfg->show_errors) {
            // Empty APFS directory: skip openat + getattrlistbulk + close (3 syscalls saved)
        } else {
            (void)worker_push_sub(w, name, nlen, meta->has_dev_ino, meta->dev, meta->ino,
                                  trust_count, trust_count ? meta->dir_entry_count : 0u,
                                  child_is_apfs);
        }
    }
    (void)child_depth;
}

// -----------------------------------------------------------------------------
// OS-native bulk directory readers
// -----------------------------------------------------------------------------

#if defined(__APPLE__)

// Parse and process a chunk returned by getattrlistbulk()
static size_t parse_bulk_chunk(cfd_walk_ctx_t *ctx, cfd_worker_t *w, int dirfd, const char *buf,
                               int count, bool prescan_only, cfd_prescan_t *ps,
                               const char *dir_path, uint32_t dir_path_len, uint32_t rel_offset,
                               uint32_t child_depth, bool can_emit_depth, bool can_descend,
                               const cfd_ignore_frame_t *frame, const cfd_ancestor_t *ancestors,
                               bool is_apfs) {
    const char *entry = buf;
    for (int i = 0; i < count; ++i) {
        uint32_t entry_len = 0;
        memcpy(&entry_len, entry, sizeof(entry_len));
        if (CFD_UNLIKELY(entry_len == 0)) {
            break;
        }
        const char *next_entry = entry + entry_len;
        const char *field = entry + sizeof(uint32_t);

        attribute_set_t ret;
        memcpy(&ret, field, sizeof(ret));
        field += sizeof(ret);

        uint32_t err_val = 0;
        if (CFD_UNLIKELY((ret.commonattr & ATTR_CMN_ERROR) != 0)) {
            memcpy(&err_val, field, sizeof(err_val));
            field += sizeof(err_val);
        }

        const char *name = nullptr;
        uint32_t nlen = 0;
        if (CFD_LIKELY((ret.commonattr & ATTR_CMN_NAME) != 0)) {
            attrreference_t ref;
            memcpy(&ref, field, sizeof(ref));
            name = field + ref.attr_dataoffset;
            nlen = ref.attr_length;
            while (nlen > 0 && name[nlen - 1] == '\0') {
                nlen--;
            }
            field += sizeof(ref);
        }

        if (CFD_UNLIKELY(err_val != 0 || name == nullptr || nlen == 0)) {
            entry = next_entry;
            continue;
        }

        if (prescan_only) {
            prescan_check_name(ctx, name, nlen, ps);
            entry = next_entry;
            continue;
        }

        if (CFD_UNLIKELY(atomic_load_explicit(ctx->stop_flag, memory_order_relaxed) != 0)) {
            break;
        }

        cfd_entry_meta_t meta = {0};
        if (CFD_LIKELY((ret.commonattr & ATTR_CMN_OBJTYPE) != 0)) {
            fsobj_type_t vt = 0;
            memcpy(&vt, field, sizeof(vt));
            field += sizeof(vt);
            meta.kind = vtype_to_kind(vt);
        }
        if ((ret.commonattr & ATTR_CMN_MODTIME) != 0) {
            struct timespec ts;
            memcpy(&ts, field, sizeof(ts));
            field += sizeof(ts);
            meta.mtime_sec = (int64_t)ts.tv_sec;
            meta.has_mtime = true;
        }
        if ((ret.commonattr & ATTR_CMN_OWNERID) != 0) {
            uid_t uid = 0;
            memcpy(&uid, field, sizeof(uid));
            field += sizeof(uid);
            meta.uid = uid;
            meta.has_owner = true;
        }
        if ((ret.commonattr & ATTR_CMN_GRPID) != 0) {
            gid_t gid = 0;
            memcpy(&gid, field, sizeof(gid));
            field += sizeof(gid);
            meta.gid = gid;
        }
        if ((ret.commonattr & ATTR_CMN_ACCESSMASK) != 0) {
            uint32_t am = 0;
            memcpy(&am, field, sizeof(am));
            field += sizeof(am);
            meta.access_mask = am;
            meta.has_access = true;
        }
        uint32_t bsd_flags = 0;
        if ((ret.commonattr & ATTR_CMN_FLAGS) != 0) {
            memcpy(&bsd_flags, field, sizeof(bsd_flags));
            field += sizeof(bsd_flags);
        }
        bool raw_has_dir_count = false;
        uint32_t raw_dir_count = 0;
        if ((ret.dirattr & ATTR_DIR_ENTRYCOUNT) != 0) {
            memcpy(&raw_dir_count, field, sizeof(raw_dir_count));
            field += sizeof(raw_dir_count);
            raw_has_dir_count = true;
        }
        uint32_t mount_status = 0;
        if ((ret.dirattr & ATTR_DIR_MOUNTSTATUS) != 0) {
            memcpy(&mount_status, field, sizeof(mount_status));
            field += sizeof(mount_status);
        }
        bool is_firmlink = false;
#ifdef SF_FIRMLINK
        is_firmlink = ((bsd_flags & SF_FIRMLINK) != 0);
#endif
        if (raw_has_dir_count && mount_status == 0 && !is_firmlink) {
            meta.dir_entry_count = raw_dir_count;
            meta.has_dir_count = true;
        }
        meta.is_mountpoint = (mount_status != 0);
        if ((ret.fileattr & ATTR_FILE_DATALENGTH) != 0) {
            off_t dl = 0;
            memcpy(&dl, field, sizeof(dl));
            field += sizeof(dl);
            if (meta.kind == CFD_OBJ_FILE) {
                meta.size = dl;
                meta.has_size = true;
            }
        }

        handle_entry(ctx, w, dirfd, dir_path, dir_path_len, rel_offset, child_depth, can_emit_depth,
                     can_descend, frame, ancestors, name, nlen, &meta, is_apfs);
        entry = next_entry;
    }
    return (size_t)(entry - buf);
}

static void read_dir_darwin_bulk(cfd_walk_ctx_t *ctx, cfd_worker_t *w, int dirfd,
                                 const char *dir_path, uint32_t dir_path_len, uint32_t rel_offset,
                                 uint32_t child_depth, bool can_emit_depth, bool can_descend,
                                 cfd_ignore_frame_t **frame_io, const cfd_ancestor_t *ancestors,
                                 bool is_apfs, bool has_expected_entries,
                                 uint32_t expected_entries) {
    struct attrlist al = ctx->attr_list;

    if (!ctx->need_prescan) {
        // Single-pass streaming mode: zero copies, zero prescan!
        // On confirmed APFS volumes, stop immediately once we have read expected_entries
        // to eliminate the 2nd EOF getattrlistbulk() syscall!
        uint64_t total_seen = 0;
        for (;;) {
            if (CFD_UNLIKELY(atomic_load_explicit(ctx->stop_flag, memory_order_relaxed) != 0)) {
                return;
            }
            int ret = getattrlistbulk(dirfd, &al, w->dir_buf, CFD_DIR_BUF_SIZE, 0);
            if (ret <= 0) {
                if (ret < 0 && errno == EINTR) {
                    continue;
                }
                return;
            }
            (void)parse_bulk_chunk(ctx, w, dirfd, w->dir_buf, ret, false, nullptr, dir_path,
                                   dir_path_len, rel_offset, child_depth, can_emit_depth,
                                   can_descend, *frame_io, ancestors, is_apfs);
            total_seen += (uint64_t)ret;
            if (has_expected_entries && total_seen >= (uint64_t)expected_entries) {
                return;
            }
        }
    }

    // Prescan mode: read chunk 1 into w->dir_buf; skip chunk 2 (and dir_buf2 allocation!)
    // whenever APFS ATTR_DIR_ENTRYCOUNT already confirms chunk 1 returned all entries.
    cfd_prescan_t ps = {0};
    int c1 = 0;
    for (;;) {
        c1 = getattrlistbulk(dirfd, &al, w->dir_buf, CFD_DIR_BUF_SIZE, 0);
        if (c1 < 0 && errno == EINTR) {
            continue;
        }
        break;
    }
    if (c1 <= 0) {
        return;
    }
    size_t b1 = parse_bulk_chunk(ctx, w, dirfd, w->dir_buf, c1, true, &ps, nullptr, 0, 0, 0, false,
                                 false, nullptr, nullptr, is_apfs);

    const char *final_buf = w->dir_buf;
    int total_count = c1;

    if (!(has_expected_entries && (uint32_t)c1 >= expected_entries)) {
        if (CFD_UNLIKELY(!ensure_dir_buf(&w->dir_buf2))) {
            return;
        }

        int c2 = 0;
        for (;;) {
            c2 = getattrlistbulk(dirfd, &al, w->dir_buf2, CFD_DIR_BUF_SIZE, 0);
            if (c2 < 0 && errno == EINTR) {
                continue;
            }
            break;
        }

        if (CFD_UNLIKELY(c2 > 0)) {
            size_t b2 = parse_bulk_chunk(ctx, w, dirfd, w->dir_buf2, c2, true, &ps, nullptr, 0, 0,
                                         0, false, false, nullptr, nullptr, is_apfs);
            size_t used = b1 + b2;
            if (!ensure_buf(&w->big_dir_buf, &w->big_dir_cap, used)) {
                return;
            }
            memcpy(w->big_dir_buf, w->dir_buf, b1);
            memcpy(w->big_dir_buf + b1, w->dir_buf2, b2);
            total_count = c1 + c2;

            while (!(has_expected_entries && (uint32_t)total_count >= expected_entries)) {
                int cn = getattrlistbulk(dirfd, &al, w->dir_buf2, CFD_DIR_BUF_SIZE, 0);
                if (cn < 0 && errno == EINTR) {
                    continue;
                }
                if (cn <= 0) {
                    break;
                }
                size_t bn = parse_bulk_chunk(ctx, w, dirfd, w->dir_buf2, cn, true, &ps, nullptr, 0,
                                             0, 0, false, false, nullptr, nullptr, is_apfs);
                if (!ensure_buf(&w->big_dir_buf, &w->big_dir_cap, used + bn)) {
                    return;
                }
                memcpy(w->big_dir_buf + used, w->dir_buf2, bn);
                used += bn;
                total_count += cn;
            }
            final_buf = w->big_dir_buf;
        }
    }

    if (CFD_UNLIKELY(ps.has_ignore_contain)) {
        return;
    }

    if (!ctx->ignore_disabled &&
        (ps.has_git || ps.has_gitignore || ps.has_ignore || ps.has_fdignore)) {
        const char *rel_path = (dir_path_len > rel_offset) ? (dir_path + rel_offset) : "";
        uint32_t rel_len = (dir_path_len > rel_offset) ? (dir_path_len - rel_offset) : 0;
        cfd_ignore_frame_t *nf =
            cfd_ignore_push_dir(ctx->ignore_ctx, *frame_io, dirfd, rel_path, rel_len, ps.has_git,
                                ps.has_gitignore, ps.has_ignore, ps.has_fdignore);
        if (nf != nullptr && nf != *frame_io) {
            cfd_ignore_frame_unref(*frame_io);
            *frame_io = nf;
        }
    }

    (void)parse_bulk_chunk(ctx, w, dirfd, final_buf, total_count, false, nullptr, dir_path,
                           dir_path_len, rel_offset, child_depth, can_emit_depth, can_descend,
                           *frame_io, ancestors, is_apfs);
}

// Parse and process a chunk returned by __getdirentries64()
static void parse_darwin_dirent_chunk(cfd_walk_ctx_t *ctx, cfd_worker_t *w, int dirfd,
                                      const char *buf, size_t nbytes, bool prescan_only,
                                      cfd_prescan_t *ps, const char *dir_path,
                                      uint32_t dir_path_len, uint32_t rel_offset,
                                      uint32_t child_depth, bool can_emit_depth, bool can_descend,
                                      const cfd_ignore_frame_t *frame,
                                      const cfd_ancestor_t *ancestors) {
    size_t off = 0;
    while (off + offsetof(struct dirent, d_name) <= nbytes) {
        struct dirent de;
        memcpy(&de, buf + off, offsetof(struct dirent, d_name));
        if (CFD_UNLIKELY(de.d_reclen == 0 || off + de.d_reclen > nbytes)) {
            break;
        }
        const char *name = buf + off + offsetof(struct dirent, d_name);
        uint32_t nlen = de.d_namlen;
        off += de.d_reclen;

        if (CFD_UNLIKELY(de.d_ino == 0 || de.d_type == DT_WHT || nlen == 0)) {
            continue;
        }

        if (prescan_only) {
            prescan_check_name(ctx, name, nlen, ps);
            continue;
        }

        if (CFD_UNLIKELY(atomic_load_explicit(ctx->stop_flag, memory_order_relaxed) != 0)) {
            break;
        }

        cfd_entry_meta_t meta = {0};
        meta.kind = dtype_to_kind(de.d_type);
        handle_entry(ctx, w, dirfd, dir_path, dir_path_len, rel_offset, child_depth, can_emit_depth,
                     can_descend, frame, ancestors, name, nlen, &meta, false);
    }
}

// Tight, branch-minimal streaming loop for unrestricted / no-meta / no-ignore workloads
static void read_dir_darwin_ultra_fast(cfd_walk_ctx_t *ctx, cfd_worker_t *w, int dirfd,
                                       const char *dir_path, uint32_t dir_path_len,
                                       bool can_descend) {
    const bool hidden = ctx->cfg->hidden;
    const uint16_t type_mask = ctx->base_type_mask;
    const cfd_matcher_t *const matcher = ctx->matcher;
    const bool has_exts = (matcher->num_exts != 0);
    const bool match_all = matcher->match_all;
    cfd_output_t *const out = ctx->out;
    cfd_outbuf_t *const ob = &w->outbuf;
    bool use_plain_fast = out->plain_mode;
    const bool dir_slash = out->dir_trailing_slash;
    const char term_char = out->term_char;

    // Pre-append trailing '/' to directory prefix once per directory for plain output
    char pfx_stack[512];
    const char *prefix_sep = dir_path;
    uint32_t prefix_sep_len = dir_path_len;
    if (use_plain_fast && dir_path_len > 0 && dir_path[dir_path_len - 1] != '/') {
        if (CFD_LIKELY((size_t)dir_path_len + 1u <= sizeof(pfx_stack))) {
            memcpy(pfx_stack, dir_path, dir_path_len);
            pfx_stack[dir_path_len] = '/';
            prefix_sep = pfx_stack;
            prefix_sep_len = dir_path_len + 1u;
        } else if (ensure_buf(&w->tmp_path, &w->tmp_path_cap, (size_t)dir_path_len + 1u)) {
            memcpy(w->tmp_path, dir_path, dir_path_len);
            w->tmp_path[dir_path_len] = '/';
            prefix_sep = w->tmp_path;
            prefix_sep_len = dir_path_len + 1u;
        } else {
            use_plain_fast = false;
        }
    }

    off_t basep = 0;
    for (;;) {
        if (CFD_UNLIKELY(atomic_load_explicit(ctx->stop_flag, memory_order_relaxed) != 0)) {
            return;
        }
        ssize_t n = __getdirentries64(dirfd, w->dir_buf, CFD_DIR_BUF_SIZE, &basep);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) {
                continue;
            }
            return;
        }

        const char *restrict const buf = w->dir_buf;
        const size_t nbytes = (size_t)n;
        char *ob_buf = ob->buf;
        size_t ob_len = ob->len;
        size_t ob_cap = ob->cap;
        size_t off = 0;

        while (off + offsetof(struct dirent, d_name) <= nbytes) {
            struct dirent de;
            memcpy(&de, buf + off, offsetof(struct dirent, d_name));
            if (CFD_UNLIKELY(de.d_reclen == 0 || off + de.d_reclen > nbytes)) {
                break;
            }
            const char *name = buf + off + offsetof(struct dirent, d_name);
            const uint32_t nlen = de.d_namlen;
            off += de.d_reclen;

            if (CFD_UNLIKELY(de.d_ino == 0 || de.d_type == DT_WHT || nlen == 0)) {
                continue;
            }

            if (name[0] == '.') {
                if (!hidden) {
                    continue;
                }
                if (nlen == 1 || (nlen == 2 && name[1] == '.')) {
                    continue;
                }
            }

            unsigned char dt = de.d_type;
            cfd_obj_kind_t kind;
            bool is_dir;
            if (CFD_LIKELY(dt == DT_REG)) {
                kind = CFD_OBJ_FILE;
                is_dir = false;
            } else if (dt == DT_DIR) {
                kind = CFD_OBJ_DIR;
                is_dir = true;
            } else if (CFD_UNLIKELY(dt == DT_UNKNOWN)) {
                struct stat st;
                if (fstatat(dirfd, name, &st, AT_SYMLINK_NOFOLLOW) == 0) {
                    kind = mode_to_kind(st.st_mode);
                } else {
                    kind = CFD_OBJ_UNKNOWN;
                }
                is_dir = (kind == CFD_OBJ_DIR);
            } else {
                kind = dtype_to_kind(dt);
                is_dir = false;
            }

            if (is_dir && can_descend) {
                (void)worker_push_sub(w, name, nlen, false, 0, 0, false, 0, false);
            }

            if (type_mask != 0 && (cfd_obj_to_type_bit(kind) & type_mask) == 0) {
                continue;
            }
            if (has_exts && !cfd_matcher_ext_ok(matcher, name, nlen)) {
                continue;
            }
            if (!match_all && !cfd_matcher_match(matcher, name, nlen, &w->match_scratch)) {
                continue;
            }

            if (CFD_LIKELY(use_plain_fast)) {
                const char *emit_pfx = prefix_sep;
                uint32_t emit_pfx_len = prefix_sep_len;
                if (CFD_UNLIKELY(emit_pfx_len == 0 && name[0] == '-')) {
                    emit_pfx = "./";
                    emit_pfx_len = 2;
                }
                size_t add_slash = (size_t)(is_dir && dir_slash);
                size_t need = (size_t)emit_pfx_len + (size_t)nlen + add_slash + 1u;
                if (CFD_UNLIKELY(ob_len + need > ob_cap)) {
                    ob->len = ob_len;
                    cfd_output_flush_grow(out, ob);
                    ob_buf = ob->buf;
                    ob_len = ob->len;
                    ob_cap = ob->cap;
                    if (CFD_UNLIKELY(need > ob_cap)) {
                        cfd_output_emit_slow(out, ob, dirfd, dir_path, dir_path_len, name, nlen,
                                             is_dir, &w->match_scratch);
                        ob_buf = ob->buf;
                        ob_len = ob->len;
                        ob_cap = ob->cap;
                        continue;
                    }
                }
                char *p = ob_buf + ob_len;
                if (emit_pfx_len > 0) {
                    memcpy(p, emit_pfx, emit_pfx_len);
                    p += emit_pfx_len;
                }
                memcpy(p, name, nlen);
                p += nlen;
                *p = '/';
                p += add_slash;
                *p++ = term_char;
                ob_len = (size_t)(p - ob_buf);
            } else {
                ob->len = ob_len;
                if (CFD_UNLIKELY(atomic_load_explicit(ctx->stop_flag, memory_order_relaxed) != 0)) {
                    return;
                }
                cfd_output_emit(out, ob, dirfd, dir_path, dir_path_len, name, nlen, is_dir,
                                &w->match_scratch);
                ob_buf = ob->buf;
                ob_len = ob->len;
                ob_cap = ob->cap;
                if (CFD_UNLIKELY(atomic_load_explicit(ctx->stop_flag, memory_order_relaxed) != 0)) {
                    return;
                }
            }
        }
        ob->len = ob_len;
    }
}

static void read_dir_darwin_dirent(cfd_walk_ctx_t *ctx, cfd_worker_t *w, int dirfd,
                                   const char *dir_path, uint32_t dir_path_len, uint32_t rel_offset,
                                   uint32_t child_depth, bool can_emit_depth, bool can_descend,
                                   cfd_ignore_frame_t **frame_io, const cfd_ancestor_t *ancestors) {
    if (CFD_LIKELY(ctx->ultra_fast)) {
        read_dir_darwin_ultra_fast(ctx, w, dirfd, dir_path, dir_path_len, can_descend);
        return;
    }

    off_t basep = 0;

    if (!ctx->need_prescan) {
        // Single-pass streaming mode directly out of 32 KiB buffer!
        for (;;) {
            if (CFD_UNLIKELY(atomic_load_explicit(ctx->stop_flag, memory_order_relaxed) != 0)) {
                return;
            }
            ssize_t n = __getdirentries64(dirfd, w->dir_buf, CFD_DIR_BUF_SIZE, &basep);
            if (n <= 0) {
                if (n < 0 && errno == EINTR) {
                    continue;
                }
                return;
            }
            parse_darwin_dirent_chunk(ctx, w, dirfd, w->dir_buf, (size_t)n, false, nullptr,
                                      dir_path, dir_path_len, rel_offset, child_depth,
                                      can_emit_depth, can_descend, *frame_io, ancestors);
        }
    }

    cfd_prescan_t ps = {0};
    ssize_t n1 = 0;
    for (;;) {
        n1 = __getdirentries64(dirfd, w->dir_buf, CFD_DIR_BUF_SIZE, &basep);
        if (n1 < 0 && errno == EINTR) {
            continue;
        }
        break;
    }
    if (n1 <= 0) {
        return;
    }
    parse_darwin_dirent_chunk(ctx, w, dirfd, w->dir_buf, (size_t)n1, true, &ps, nullptr, 0, 0, 0,
                              false, false, nullptr, nullptr);

    if (CFD_UNLIKELY(!ensure_dir_buf(&w->dir_buf2))) {
        return;
    }

    ssize_t n2 = 0;
    for (;;) {
        n2 = __getdirentries64(dirfd, w->dir_buf2, CFD_DIR_BUF_SIZE, &basep);
        if (n2 < 0 && errno == EINTR) {
            continue;
        }
        break;
    }

    const char *final_buf = w->dir_buf;
    size_t total_bytes = (size_t)n1;

    if (CFD_UNLIKELY(n2 > 0)) {
        parse_darwin_dirent_chunk(ctx, w, dirfd, w->dir_buf2, (size_t)n2, true, &ps, nullptr, 0, 0,
                                  0, false, false, nullptr, nullptr);
        size_t used = (size_t)n1 + (size_t)n2;
        if (!ensure_buf(&w->big_dir_buf, &w->big_dir_cap, used)) {
            return;
        }
        memcpy(w->big_dir_buf, w->dir_buf, (size_t)n1);
        memcpy(w->big_dir_buf + n1, w->dir_buf2, (size_t)n2);

        for (;;) {
            ssize_t nn = __getdirentries64(dirfd, w->dir_buf2, CFD_DIR_BUF_SIZE, &basep);
            if (nn < 0 && errno == EINTR) {
                continue;
            }
            if (nn <= 0) {
                break;
            }
            parse_darwin_dirent_chunk(ctx, w, dirfd, w->dir_buf2, (size_t)nn, true, &ps, nullptr, 0,
                                      0, 0, false, false, nullptr, nullptr);
            if (!ensure_buf(&w->big_dir_buf, &w->big_dir_cap, used + (size_t)nn)) {
                return;
            }
            memcpy(w->big_dir_buf + used, w->dir_buf2, (size_t)nn);
            used += (size_t)nn;
        }
        final_buf = w->big_dir_buf;
        total_bytes = used;
    }

    if (CFD_UNLIKELY(ps.has_ignore_contain)) {
        return;
    }

    if (!ctx->ignore_disabled &&
        (ps.has_git || ps.has_gitignore || ps.has_ignore || ps.has_fdignore)) {
        const char *rel_path = (dir_path_len > rel_offset) ? (dir_path + rel_offset) : "";
        uint32_t rel_len = (dir_path_len > rel_offset) ? (dir_path_len - rel_offset) : 0;
        cfd_ignore_frame_t *nf =
            cfd_ignore_push_dir(ctx->ignore_ctx, *frame_io, dirfd, rel_path, rel_len, ps.has_git,
                                ps.has_gitignore, ps.has_ignore, ps.has_fdignore);
        if (nf != nullptr && nf != *frame_io) {
            cfd_ignore_frame_unref(*frame_io);
            *frame_io = nf;
        }
    }

    parse_darwin_dirent_chunk(ctx, w, dirfd, final_buf, total_bytes, false, nullptr, dir_path,
                              dir_path_len, rel_offset, child_depth, can_emit_depth, can_descend,
                              *frame_io, ancestors);
}

#elif defined(__linux__)

static void parse_linux_dents_chunk(cfd_walk_ctx_t *ctx, cfd_worker_t *w, int dirfd,
                                    const char *buf, size_t nbytes, bool prescan_only,
                                    cfd_prescan_t *ps, const char *dir_path, uint32_t dir_path_len,
                                    uint32_t rel_offset, uint32_t child_depth, bool can_emit_depth,
                                    bool can_descend, const cfd_ignore_frame_t *frame,
                                    const cfd_ancestor_t *ancestors) {
    size_t off = 0;
    while (off + offsetof(struct cfd_linux_dirent64, d_name) <= nbytes) {
        struct cfd_linux_dirent64 de;
        memcpy(&de, buf + off, offsetof(struct cfd_linux_dirent64, d_name));
        if (CFD_UNLIKELY(de.d_reclen == 0 || off + de.d_reclen > nbytes)) {
            break;
        }
        const char *name = buf + off + offsetof(struct cfd_linux_dirent64, d_name);
        uint32_t nlen = (uint32_t)strlen(name);
        off += de.d_reclen;

        if (CFD_UNLIKELY(nlen == 0)) {
            continue;
        }

        if (prescan_only) {
            prescan_check_name(ctx, name, nlen, ps);
            continue;
        }

        if (CFD_UNLIKELY(atomic_load_explicit(ctx->stop_flag, memory_order_relaxed) != 0)) {
            break;
        }

        cfd_entry_meta_t meta = {0};
        meta.kind = dtype_to_kind(de.d_type);
        handle_entry(ctx, w, dirfd, dir_path, dir_path_len, rel_offset, child_depth, can_emit_depth,
                     can_descend, frame, ancestors, name, nlen, &meta, false);
    }
}

// Tight, branch-minimal streaming loop for unrestricted / no-meta / no-ignore workloads on Linux
static void read_dir_linux_ultra_fast(cfd_walk_ctx_t *ctx, cfd_worker_t *w, int dirfd,
                                      const char *dir_path, uint32_t dir_path_len,
                                      bool can_descend) {
    const bool hidden = ctx->cfg->hidden;
    const uint16_t type_mask = ctx->base_type_mask;
    const cfd_matcher_t *const matcher = ctx->matcher;
    const bool has_exts = (matcher->num_exts != 0);
    const bool match_all = matcher->match_all;
    cfd_output_t *const out = ctx->out;
    cfd_outbuf_t *const ob = &w->outbuf;
    bool use_plain_fast = out->plain_mode;
    const bool dir_slash = out->dir_trailing_slash;
    const char term_char = out->term_char;

    char pfx_stack[512];
    const char *prefix_sep = dir_path;
    uint32_t prefix_sep_len = dir_path_len;
    if (use_plain_fast && dir_path_len > 0 && dir_path[dir_path_len - 1] != '/') {
        if (CFD_LIKELY((size_t)dir_path_len + 1u <= sizeof(pfx_stack))) {
            memcpy(pfx_stack, dir_path, dir_path_len);
            pfx_stack[dir_path_len] = '/';
            prefix_sep = pfx_stack;
            prefix_sep_len = dir_path_len + 1u;
        } else if (ensure_buf(&w->tmp_path, &w->tmp_path_cap, (size_t)dir_path_len + 1u)) {
            memcpy(w->tmp_path, dir_path, dir_path_len);
            w->tmp_path[dir_path_len] = '/';
            prefix_sep = w->tmp_path;
            prefix_sep_len = dir_path_len + 1u;
        } else {
            use_plain_fast = false;
        }
    }

    for (;;) {
        if (CFD_UNLIKELY(atomic_load_explicit(ctx->stop_flag, memory_order_relaxed) != 0)) {
            return;
        }
        long n = syscall(SYS_getdents64, dirfd, w->dir_buf, CFD_DIR_BUF_SIZE);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) {
                continue;
            }
            return;
        }

        const char *restrict const buf = w->dir_buf;
        const size_t nbytes = (size_t)n;
        char *ob_buf = ob->buf;
        size_t ob_len = ob->len;
        size_t ob_cap = ob->cap;
        size_t off = 0;

        while (off + offsetof(struct cfd_linux_dirent64, d_name) <= nbytes) {
            struct cfd_linux_dirent64 de;
            memcpy(&de, buf + off, offsetof(struct cfd_linux_dirent64, d_name));
            if (CFD_UNLIKELY(de.d_reclen == 0 || off + de.d_reclen > nbytes)) {
                break;
            }
            const char *name = buf + off + offsetof(struct cfd_linux_dirent64, d_name);
            off += de.d_reclen;

            if (CFD_UNLIKELY(name[0] == '\0')) {
                continue;
            }
            if (name[0] == '.') {
                if (!hidden) {
                    continue;
                }
                if (name[1] == '\0' || (name[1] == '.' && name[2] == '\0')) {
                    continue;
                }
            }

            const uint32_t nlen = (uint32_t)strlen(name);
            unsigned char dt = de.d_type;
            cfd_obj_kind_t kind;
            bool is_dir;
            if (CFD_LIKELY(dt == DT_REG)) {
                kind = CFD_OBJ_FILE;
                is_dir = false;
            } else if (dt == DT_DIR) {
                kind = CFD_OBJ_DIR;
                is_dir = true;
            } else if (CFD_UNLIKELY(dt == DT_UNKNOWN)) {
                struct stat st;
                if (fstatat(dirfd, name, &st, AT_SYMLINK_NOFOLLOW) == 0) {
                    kind = mode_to_kind(st.st_mode);
                } else {
                    kind = CFD_OBJ_UNKNOWN;
                }
                is_dir = (kind == CFD_OBJ_DIR);
            } else {
                kind = dtype_to_kind(dt);
                is_dir = false;
            }

            if (is_dir && can_descend) {
                (void)worker_push_sub(w, name, nlen, false, 0, 0, false, 0, false);
            }

            if (type_mask != 0 && (cfd_obj_to_type_bit(kind) & type_mask) == 0) {
                continue;
            }
            if (has_exts && !cfd_matcher_ext_ok(matcher, name, nlen)) {
                continue;
            }
            if (!match_all && !cfd_matcher_match(matcher, name, nlen, &w->match_scratch)) {
                continue;
            }

            if (CFD_LIKELY(use_plain_fast)) {
                const char *emit_pfx = prefix_sep;
                uint32_t emit_pfx_len = prefix_sep_len;
                if (CFD_UNLIKELY(emit_pfx_len == 0 && name[0] == '-')) {
                    emit_pfx = "./";
                    emit_pfx_len = 2;
                }
                size_t add_slash = (size_t)(is_dir && dir_slash);
                size_t need = (size_t)emit_pfx_len + (size_t)nlen + add_slash + 1u;
                if (CFD_UNLIKELY(ob_len + need > ob_cap)) {
                    ob->len = ob_len;
                    cfd_output_flush_grow(out, ob);
                    ob_buf = ob->buf;
                    ob_len = ob->len;
                    ob_cap = ob->cap;
                    if (CFD_UNLIKELY(need > ob_cap)) {
                        cfd_output_emit_slow(out, ob, dirfd, dir_path, dir_path_len, name, nlen,
                                             is_dir, &w->match_scratch);
                        ob_buf = ob->buf;
                        ob_len = ob->len;
                        ob_cap = ob->cap;
                        continue;
                    }
                }
                char *p = ob_buf + ob_len;
                if (emit_pfx_len > 0) {
                    memcpy(p, emit_pfx, emit_pfx_len);
                    p += emit_pfx_len;
                }
                memcpy(p, name, nlen);
                p += nlen;
                *p = '/';
                p += add_slash;
                *p++ = term_char;
                ob_len = (size_t)(p - ob_buf);
            } else {
                ob->len = ob_len;
                if (CFD_UNLIKELY(atomic_load_explicit(ctx->stop_flag, memory_order_relaxed) != 0)) {
                    return;
                }
                cfd_output_emit(out, ob, dirfd, dir_path, dir_path_len, name, nlen, is_dir,
                                &w->match_scratch);
                ob_buf = ob->buf;
                ob_len = ob->len;
                ob_cap = ob->cap;
                if (CFD_UNLIKELY(atomic_load_explicit(ctx->stop_flag, memory_order_relaxed) != 0)) {
                    return;
                }
            }
        }
        ob->len = ob_len;
    }
}

static void read_dir_linux(cfd_walk_ctx_t *ctx, cfd_worker_t *w, int dirfd, const char *dir_path,
                           uint32_t dir_path_len, uint32_t rel_offset, uint32_t child_depth,
                           bool can_emit_depth, bool can_descend, cfd_ignore_frame_t **frame_io,
                           const cfd_ancestor_t *ancestors) {
    if (CFD_LIKELY(ctx->ultra_fast)) {
        read_dir_linux_ultra_fast(ctx, w, dirfd, dir_path, dir_path_len, can_descend);
        return;
    }

    if (!ctx->need_prescan) {
        for (;;) {
            if (CFD_UNLIKELY(atomic_load_explicit(ctx->stop_flag, memory_order_relaxed) != 0)) {
                return;
            }
            long n = syscall(SYS_getdents64, dirfd, w->dir_buf, CFD_DIR_BUF_SIZE);
            if (n <= 0) {
                if (n < 0 && errno == EINTR) {
                    continue;
                }
                return;
            }
            parse_linux_dents_chunk(ctx, w, dirfd, w->dir_buf, (size_t)n, false, nullptr, dir_path,
                                    dir_path_len, rel_offset, child_depth, can_emit_depth,
                                    can_descend, *frame_io, ancestors);
        }
    }

    cfd_prescan_t ps = {0};
    long n1 = 0;
    for (;;) {
        n1 = syscall(SYS_getdents64, dirfd, w->dir_buf, CFD_DIR_BUF_SIZE);
        if (n1 < 0 && errno == EINTR) {
            continue;
        }
        break;
    }
    if (n1 <= 0) {
        return;
    }
    parse_linux_dents_chunk(ctx, w, dirfd, w->dir_buf, (size_t)n1, true, &ps, nullptr, 0, 0, 0,
                            false, false, nullptr, nullptr);

    if (CFD_UNLIKELY(!ensure_dir_buf(&w->dir_buf2))) {
        return;
    }

    long n2 = 0;
    for (;;) {
        n2 = syscall(SYS_getdents64, dirfd, w->dir_buf2, CFD_DIR_BUF_SIZE);
        if (n2 < 0 && errno == EINTR) {
            continue;
        }
        break;
    }

    const char *final_buf = w->dir_buf;
    size_t total_bytes = (size_t)n1;

    if (CFD_UNLIKELY(n2 > 0)) {
        parse_linux_dents_chunk(ctx, w, dirfd, w->dir_buf2, (size_t)n2, true, &ps, nullptr, 0, 0, 0,
                                false, false, nullptr, nullptr);
        size_t used = (size_t)n1 + (size_t)n2;
        if (!ensure_buf(&w->big_dir_buf, &w->big_dir_cap, used)) {
            return;
        }
        memcpy(w->big_dir_buf, w->dir_buf, (size_t)n1);
        memcpy(w->big_dir_buf + n1, w->dir_buf2, (size_t)n2);

        for (;;) {
            long nn = syscall(SYS_getdents64, dirfd, w->dir_buf2, CFD_DIR_BUF_SIZE);
            if (nn < 0 && errno == EINTR) {
                continue;
            }
            if (nn <= 0) {
                break;
            }
            parse_linux_dents_chunk(ctx, w, dirfd, w->dir_buf2, (size_t)nn, true, &ps, nullptr, 0,
                                    0, 0, false, false, nullptr, nullptr);
            if (!ensure_buf(&w->big_dir_buf, &w->big_dir_cap, used + (size_t)nn)) {
                return;
            }
            memcpy(w->big_dir_buf + used, w->dir_buf2, (size_t)nn);
            used += (size_t)nn;
        }
        final_buf = w->big_dir_buf;
        total_bytes = used;
    }

    if (CFD_UNLIKELY(ps.has_ignore_contain)) {
        return;
    }

    if (!ctx->ignore_disabled &&
        (ps.has_git || ps.has_gitignore || ps.has_ignore || ps.has_fdignore)) {
        const char *rel_path = (dir_path_len > rel_offset) ? (dir_path + rel_offset) : "";
        uint32_t rel_len = (dir_path_len > rel_offset) ? (dir_path_len - rel_offset) : 0;
        cfd_ignore_frame_t *nf =
            cfd_ignore_push_dir(ctx->ignore_ctx, *frame_io, dirfd, rel_path, rel_len, ps.has_git,
                                ps.has_gitignore, ps.has_ignore, ps.has_fdignore);
        if (nf != nullptr && nf != *frame_io) {
            cfd_ignore_frame_unref(*frame_io);
            *frame_io = nf;
        }
    }

    parse_linux_dents_chunk(ctx, w, dirfd, final_buf, total_bytes, false, nullptr, dir_path,
                            dir_path_len, rel_offset, child_depth, can_emit_depth, can_descend,
                            *frame_io, ancestors);
}

#endif

// -----------------------------------------------------------------------------
// Job scheduling & work-stealing
// -----------------------------------------------------------------------------

static void *worker_main(void *arg);
static bool worker_init(cfd_worker_t *w, cfd_walk_ctx_t *ctx, uint32_t id, bool parallel);
static void worker_destroy(cfd_worker_t *w, bool parallel);

CFD_COLD static void maybe_spawn_workers(cfd_walk_ctx_t *ctx, size_t pushed) {
    int64_t active = atomic_load_explicit(&ctx->active_jobs, memory_order_relaxed);
    if (active < 3 && pushed < 2) {
        return;
    }
    if (atomic_load_explicit(&ctx->done_flag, memory_order_acquire) != 0 ||
        atomic_load_explicit(ctx->stop_flag, memory_order_relaxed) != 0) {
        return;
    }

    pthread_mutex_lock(&ctx->sleep_mu);
    if (atomic_load_explicit(&ctx->done_flag, memory_order_acquire) != 0 ||
        atomic_load_explicit(ctx->stop_flag, memory_order_relaxed) != 0) {
        pthread_mutex_unlock(&ctx->sleep_mu);
        return;
    }

    uint32_t cap = atomic_load_explicit(&ctx->thread_cap, memory_order_acquire);
    uint32_t cur = atomic_load_explicit(&ctx->spawned_threads, memory_order_relaxed);
    if (cur < cap) {
        active = atomic_load_explicit(&ctx->active_jobs, memory_order_relaxed);
        if (active >= 3 || pushed >= 2) {
            uint32_t avail = cap - cur;
            int64_t want_i64 = active - (int64_t)cur;
            if (want_i64 > 0) {
                uint32_t to_spawn =
                    ((uint64_t)want_i64 < (uint64_t)avail) ? (uint32_t)want_i64 : avail;
                uint32_t new_cur = cur;
                for (uint32_t i = 0; i < to_spawn; ++i) {
                    uint32_t idx = cur + i;
                    if (!worker_init(&ctx->workers[idx], ctx, idx, true)) {
                        break;
                    }
                    if (pthread_create(&ctx->threads[idx], nullptr, worker_main,
                                       &ctx->workers[idx]) != 0) {
                        worker_destroy(&ctx->workers[idx], true);
                        break;
                    }
                    new_cur = idx + 1;
                }
                if (new_cur > cur) {
                    atomic_store_explicit(&ctx->spawned_threads, new_cur, memory_order_release);
                }
            }
        }
    }
    pthread_mutex_unlock(&ctx->sleep_mu);
}

static bool push_job(cfd_walk_ctx_t *ctx, cfd_worker_t *w, cfd_dir_job_t *job) {
    if (ctx->max_threads == 1) {
        if (CFD_UNLIKELY(w->serial_len == w->serial_cap)) {
            size_t ncap = w->serial_cap ? w->serial_cap * 2 : 256;
            cfd_dir_job_t **ns =
                (cfd_dir_job_t **)realloc(w->serial_stack, ncap * sizeof(cfd_dir_job_t *));
            if (CFD_UNLIKELY(ns == nullptr)) {
                pin_unref(ctx, job->parent_pin);
                cfd_ignore_frame_unref(job->ignore_frame);
                free(job);
                return false;
            }
            w->serial_stack = ns;
            w->serial_cap = ncap;
        }
        w->serial_stack[w->serial_len++] = job;
        return true;
    }

    atomic_fetch_add_explicit(&ctx->active_jobs, 1, memory_order_relaxed);
    if (CFD_UNLIKELY(!cfd_deque_push(&w->deque, job))) {
        atomic_fetch_sub_explicit(&ctx->active_jobs, 1, memory_order_relaxed);
        pin_unref(ctx, job->parent_pin);
        cfd_ignore_frame_unref(job->ignore_frame);
        free(job);
        return false;
    }
    atomic_thread_fence(memory_order_seq_cst);
    if (CFD_UNLIKELY(atomic_load_explicit(&ctx->sleeping_count, memory_order_relaxed) > 0)) {
        pthread_mutex_lock(&ctx->sleep_mu);
        pthread_cond_signal(&ctx->sleep_cv);
        pthread_mutex_unlock(&ctx->sleep_mu);
    }
    return true;
}

static void finish_job_count(cfd_walk_ctx_t *ctx) {
    if (ctx->max_threads == 1) {
        return;
    }
    if (atomic_fetch_sub_explicit(&ctx->active_jobs, 1, memory_order_acq_rel) == 1) {
        atomic_store_explicit(&ctx->done_flag, 1, memory_order_release);
        if (CFD_LIKELY(atomic_load_explicit(&ctx->spawned_threads, memory_order_acquire) > 1)) {
            pthread_mutex_lock(&ctx->sleep_mu);
            pthread_cond_broadcast(&ctx->sleep_cv);
            pthread_mutex_unlock(&ctx->sleep_mu);
        }
    }
}

static cfd_dir_job_t *try_steal_once(cfd_walk_ctx_t *ctx, cfd_worker_t *w, bool *saw_abort) {
    uint32_t n = atomic_load_explicit(&ctx->spawned_threads, memory_order_acquire);
    *saw_abort = false;
    if (n <= 1) {
        return nullptr;
    }
    uint32_t start = xorshift32(&w->rng_state) % n;

    for (uint32_t i = 0; i < n; ++i) {
        uint32_t idx = (start + i) % n;
        if (idx == w->id) {
            continue;
        }
        void *item = nullptr;
        cfd_steal_res_t res = cfd_deque_steal(&ctx->workers[idx].deque, &item);
        if (res == CFD_STEAL_OK) {
            return (cfd_dir_job_t *)item;
        }
        if (res == CFD_STEAL_ABORT) {
            *saw_abort = true;
        }
    }
    return nullptr;
}

// -----------------------------------------------------------------------------
// Inline DFS continuation directory processor
// -----------------------------------------------------------------------------

static void process_job(cfd_walk_ctx_t *ctx, cfd_worker_t *w, cfd_dir_job_t *job) {
    const cfd_config_t *cfg = ctx->cfg;
    cfd_pinned_fd_t *parent_pin = job->parent_pin;
    uint32_t child_name_off = job->child_name_off;
    uint32_t path_len = job->path_len;
    uint32_t rel_offset = job->rel_offset;
    uint32_t depth = job->depth;
    cfd_ignore_frame_t *frame = job->ignore_frame;
    dev_t root_dev = job->root_dev;
    cfd_ancestor_t *ancestors = job->ancestors;
    bool has_dev_ino = job->has_dev_ino;
    dev_t cur_dev = job->dir_dev;
    ino_t cur_ino = job->dir_ino;
    bool has_expected_entries = job->has_expected_entries;
    uint32_t expected_entries = job->expected_entries;
    bool is_apfs = job->is_apfs;

    if (CFD_UNLIKELY(!ensure_buf(&w->cur_path, &w->cur_path_cap, (size_t)path_len + 1u) ||
                     !ensure_dir_buf(&w->dir_buf))) {
        free(job);
        pin_unref(ctx, parent_pin);
        cfd_ignore_frame_unref(frame);
        finish_job_count(ctx);
        return;
    }
    if (path_len > 0) {
        memcpy(w->cur_path, job->path, path_len);
    }
    w->cur_path[path_len] = '\0';
    free(job);

    int dirfd = -1;

    for (;;) {
        if (CFD_UNLIKELY(atomic_load_explicit(ctx->stop_flag, memory_order_relaxed) != 0)) {
            if (parent_pin != nullptr) {
                pin_unref(ctx, parent_pin);
                parent_pin = nullptr;
            }
            if (dirfd >= 0) {
                close(dirfd);
            }
            cfd_ignore_frame_unref(frame);
            break;
        }

        if (dirfd < 0) {
            bool nofollow = (depth > 0) && !cfg->follow_symlinks;
            if (parent_pin != nullptr) {
                dirfd = open_dir_fast(ctx, parent_pin->fd, w->cur_path + child_name_off, nofollow);
                pin_unref(ctx, parent_pin);
                parent_pin = nullptr;
            } else {
                const char *open_target = (path_len == 0) ? "." : w->cur_path;
                dirfd = open_dir_fast(ctx, AT_FDCWD, open_target, nofollow);
            }
            if (CFD_UNLIKELY(dirfd < 0)) {
                if (depth == 0 || cfg->show_errors) {
                    const char *open_target = (path_len == 0) ? "." : w->cur_path;
                    fprintf(stderr, "cfd: '%s': %s\n", open_target, strerror(errno));
                }
                if (depth == 0) {
                    atomic_store_explicit(&ctx->had_error, 1, memory_order_relaxed);
                }
                cfd_ignore_frame_unref(frame);
                break;
            }
        }

        // Enforce --one-file-system and -L symlink loop detection
        cfd_ancestor_t *child_ancestors = ancestors;
        if (CFD_UNLIKELY(cfg->one_file_system || cfg->follow_symlinks)) {
            if (!has_dev_ino) {
                struct stat st;
                if (fstat(dirfd, &st) == 0) {
                    cur_dev = st.st_dev;
                    cur_ino = st.st_ino;
                    has_dev_ino = true;
                }
            }
            if (has_dev_ino) {
                if (cfg->one_file_system && depth > 0 && cur_dev != root_dev) {
                    close(dirfd);
                    cfd_ignore_frame_unref(frame);
                    break;
                }
                if (cfg->follow_symlinks) {
                    if (has_ancestor_loop(ancestors, cur_dev, cur_ino)) {
                        if (cfg->show_errors) {
                            const char *open_target = (path_len == 0) ? "." : w->cur_path;
                            fprintf(stderr,
                                    "cfd: File system loop found: %s points to an ancestor\n",
                                    open_target);
                        }
                        close(dirfd);
                        cfd_ignore_frame_unref(frame);
                        break;
                    }
                    cfd_ancestor_t *node = (cfd_ancestor_t *)cfd_arena_alloc_aligned(
                        &w->arena, sizeof(cfd_ancestor_t), alignof(cfd_ancestor_t));
                    if (node != nullptr) {
                        node->parent = ancestors;
                        node->dev = cur_dev;
                        node->ino = cur_ino;
                        child_ancestors = node;
                    }
                }
            }
        }

        uint32_t child_depth = depth + 1;
        bool can_emit_depth =
            (child_depth >= cfg->min_depth) && (!cfg->has_max_depth || child_depth <= cfg->max_depth);
        bool can_descend =
            (!cfg->has_max_depth || child_depth < cfg->max_depth) && (child_depth < CFD_MAX_DEPTH_HARD);

        w->num_subs = 0;
        w->sub_names_len = 0;

#if defined(__APPLE__)
        if (ctx->use_getattrlistbulk) {
            read_dir_darwin_bulk(ctx, w, dirfd, w->cur_path, path_len, rel_offset, child_depth,
                                 can_emit_depth, can_descend, &frame, child_ancestors, is_apfs,
                                 has_expected_entries, expected_entries);
        } else {
            read_dir_darwin_dirent(ctx, w, dirfd, w->cur_path, path_len, rel_offset, child_depth,
                                   can_emit_depth, can_descend, &frame, child_ancestors);
        }
#elif defined(__linux__)
        (void)has_expected_entries;
        (void)expected_entries;
        (void)is_apfs;
        read_dir_linux(ctx, w, dirfd, w->cur_path, path_len, rel_offset, child_depth,
                       can_emit_depth, can_descend, &frame, child_ancestors);
#endif

        // Adaptive thread-cap boost on worker 0 for mega/cold trees that stay busy past 150 ms
        if (w->id == 0 && ctx->max_threads > ctx->base_threads) {
            w->dirs_scanned++;
            if (CFD_UNLIKELY((w->dirs_scanned & 255u) == 0) &&
                atomic_load_explicit(&ctx->thread_cap, memory_order_relaxed) < ctx->max_threads &&
                atomic_load_explicit(&ctx->active_jobs, memory_order_relaxed) >=
                    (int64_t)ctx->base_threads * 2) {
                uint64_t now_ns = monotonic_ns();
                if (ctx->start_ns != 0 && now_ns > ctx->start_ns &&
                    (now_ns - ctx->start_ns) >= CFD_BOOST_DELAY_NS) {
                    atomic_store_explicit(&ctx->thread_cap, ctx->max_threads, memory_order_release);
                    maybe_spawn_workers(ctx, ctx->max_threads);
                }
            }
        }

        if (w->num_subs == 0 ||
            CFD_UNLIKELY(atomic_load_explicit(ctx->stop_flag, memory_order_relaxed) != 0)) {
            close(dirfd);
            cfd_ignore_frame_unref(frame);
            break;
        }

        // Pin parent dirfd & push sibling subdirectories [1 .. num_subs - 1]
        cfd_pinned_fd_t *pin = nullptr;
        size_t num_siblings = w->num_subs - 1;
        if (num_siblings > 0) {
            if (atomic_load_explicit(&ctx->pinned_fds, memory_order_relaxed) <
                ctx->max_pinned_fds) {
                pin = (cfd_pinned_fd_t *)malloc(sizeof(cfd_pinned_fd_t));
                if (CFD_LIKELY(pin != nullptr)) {
                    // Hold +1 ref for our own open_dir_fast(dirfd, sub0) below so no thief can
                    // close dirfd before we open sub0!
                    atomic_init(&pin->refs, (uint32_t)w->num_subs);
                    pin->fd = dirfd;
                    if (ctx->max_threads == 1) {
                        int32_t cur_pins =
                            atomic_load_explicit(&ctx->pinned_fds, memory_order_relaxed);
                        atomic_store_explicit(&ctx->pinned_fds, cur_pins + 1, memory_order_relaxed);
                    } else {
                        atomic_fetch_add_explicit(&ctx->pinned_fds, 1, memory_order_relaxed);
                    }
                }
            }

            if (ctx->max_threads == 1) {
                // Serial mode: pre-grow stack once, zero atomics
                if (CFD_UNLIKELY(w->serial_len + num_siblings > w->serial_cap)) {
                    size_t ncap = w->serial_cap ? w->serial_cap * 2 : 256;
                    while (ncap < w->serial_len + num_siblings) {
                        ncap *= 2;
                    }
                    cfd_dir_job_t **ns = (cfd_dir_job_t **)realloc(
                        w->serial_stack, ncap * sizeof(cfd_dir_job_t *));
                    if (CFD_LIKELY(ns != nullptr)) {
                        w->serial_stack = ns;
                        w->serial_cap = ncap;
                    }
                }
                for (size_t i = w->num_subs; i > 1; --i) {
                    const cfd_sub_entry_t *sub = &w->subs[i - 1];
                    const char *sname = w->sub_names + sub->name_off;
                    if (frame != nullptr) {
                        cfd_ignore_frame_ref(frame);
                    }
                    bool dash_guard = (path_len == 0 && sub->name_len > 0 && sname[0] == '-');
                    const char *j_pfx = dash_guard ? "." : w->cur_path;
                    uint32_t j_pfx_len = dash_guard ? 1u : path_len;
                    uint32_t j_rel_off = dash_guard ? 2u : rel_offset;
                    cfd_dir_job_t *sjob = alloc_dir_job(
                        j_pfx, j_pfx_len, sname, sub->name_len, j_rel_off, child_depth, frame,
                        root_dev, child_ancestors, pin, sub->has_dev_ino, sub->dev, sub->ino,
                        sub->has_expected_entries, sub->expected_entries, sub->is_apfs);
                    if (CFD_LIKELY(sjob != nullptr && w->serial_len < w->serial_cap)) {
                        w->serial_stack[w->serial_len++] = sjob;
                    } else {
                        free(sjob);
                        pin_unref(ctx, pin);
                        cfd_ignore_frame_unref(frame);
                    }
                }
            } else {
                // Parallel mode: single batched active_jobs increment + single wakeup check
                size_t pushed = 0;
                size_t failed = 0;
                atomic_fetch_add_explicit(&ctx->active_jobs, (int64_t)num_siblings,
                                          memory_order_relaxed);
                for (size_t i = w->num_subs; i > 1; --i) {
                    const cfd_sub_entry_t *sub = &w->subs[i - 1];
                    const char *sname = w->sub_names + sub->name_off;
                    if (frame != nullptr) {
                        cfd_ignore_frame_ref(frame);
                    }
                    bool dash_guard = (path_len == 0 && sub->name_len > 0 && sname[0] == '-');
                    const char *j_pfx = dash_guard ? "." : w->cur_path;
                    uint32_t j_pfx_len = dash_guard ? 1u : path_len;
                    uint32_t j_rel_off = dash_guard ? 2u : rel_offset;
                    cfd_dir_job_t *sjob = alloc_dir_job(
                        j_pfx, j_pfx_len, sname, sub->name_len, j_rel_off, child_depth, frame,
                        root_dev, child_ancestors, pin, sub->has_dev_ino, sub->dev, sub->ino,
                        sub->has_expected_entries, sub->expected_entries, sub->is_apfs);
                    if (CFD_LIKELY(sjob != nullptr && cfd_deque_push(&w->deque, sjob))) {
                        pushed++;
                    } else {
                        failed++;
                        free(sjob);
                        pin_unref(ctx, pin);
                        cfd_ignore_frame_unref(frame);
                    }
                }
                if (CFD_UNLIKELY(failed > 0)) {
                    atomic_fetch_sub_explicit(&ctx->active_jobs, (int64_t)failed,
                                              memory_order_relaxed);
                }
                if (CFD_LIKELY(pushed > 0)) {
                    if (CFD_UNLIKELY(atomic_load_explicit(&ctx->spawned_threads,
                                                          memory_order_acquire) <
                                     atomic_load_explicit(&ctx->thread_cap,
                                                          memory_order_acquire))) {
                        maybe_spawn_workers(ctx, pushed);
                    }
                    atomic_thread_fence(memory_order_seq_cst);
                    uint32_t sleeping =
                        atomic_load_explicit(&ctx->sleeping_count, memory_order_relaxed);
                    if (CFD_UNLIKELY(sleeping > 0)) {
                        pthread_mutex_lock(&ctx->sleep_mu);
                        if (pushed > 1 && sleeping > 1) {
                            pthread_cond_broadcast(&ctx->sleep_cv);
                        } else {
                            pthread_cond_signal(&ctx->sleep_cv);
                        }
                        pthread_mutex_unlock(&ctx->sleep_mu);
                    }
                }
            }
        }

        // Inline DFS continuation into subs[0] using openat(dirfd, sub0) BEFORE unreffing/closing dirfd!
        const cfd_sub_entry_t *sub0 = &w->subs[0];
        const char *sub0_name = w->sub_names + sub0->name_off;
        uint32_t sub0_len = sub0->name_len;

        int next_fd = open_dir_fast(ctx, dirfd, sub0_name, !cfg->follow_symlinks);
        if (pin != nullptr) {
            pin_unref(ctx, pin);
        } else {
            close(dirfd);
        }

        if (CFD_UNLIKELY(next_fd < 0)) {
            if (cfg->show_errors) {
                bool ns = (path_len > 0 && w->cur_path[path_len - 1] != '/');
                fprintf(stderr, "cfd: '%s%s%s': %s\n", path_len > 0 ? w->cur_path : "",
                        ns ? "/" : "", sub0_name, strerror(errno));
            }
            cfd_ignore_frame_unref(frame);
            break;
        }

        // Extend w->cur_path in place for sub0 (guard leading '-' at stripped cwd root)
        bool dash_guard = (path_len == 0 && sub0_len > 0 && sub0_name[0] == '-');
        bool need_sep = (path_len > 0 && w->cur_path[path_len - 1] != '/');
        uint32_t new_len =
            path_len + (dash_guard ? 2u : 0u) + (need_sep ? 1u : 0u) + sub0_len;
        if (CFD_UNLIKELY(!ensure_buf(&w->cur_path, &w->cur_path_cap, (size_t)new_len + 1u))) {
            close(next_fd);
            cfd_ignore_frame_unref(frame);
            break;
        }
        char *dst = w->cur_path + path_len;
        if (dash_guard) {
            *dst++ = '.';
            *dst++ = '/';
            rel_offset = 2u;
        } else if (need_sep) {
            *dst++ = '/';
        }
        memcpy(dst, sub0_name, sub0_len);
        dst[sub0_len] = '\0';

        path_len = new_len;
        depth = child_depth;
        ancestors = child_ancestors;
        has_dev_ino = sub0->has_dev_ino;
        cur_dev = sub0->dev;
        cur_ino = sub0->ino;
        has_expected_entries = sub0->has_expected_entries;
        expected_entries = sub0->expected_entries;
        is_apfs = sub0->is_apfs;
        dirfd = next_fd;
    }

    finish_job_count(ctx);
}

// -----------------------------------------------------------------------------
// Worker thread entry point
// -----------------------------------------------------------------------------

static void *worker_main(void *arg) {
    cfd_worker_t *w = (cfd_worker_t *)arg;
    cfd_walk_ctx_t *ctx = w->ctx;

#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif

    for (;;) {
        if (CFD_UNLIKELY(atomic_load_explicit(ctx->stop_flag, memory_order_relaxed) != 0)) {
            break;
        }

        // 1. Pop from local Chase-Lev deque (LIFO = cache hot)
        cfd_dir_job_t *job = (cfd_dir_job_t *)cfd_deque_pop(&w->deque);
        if (job != nullptr) {
            process_job(ctx, w, job);
            continue;
        }

        // 2. Steal from peer workers (FIFO = shallowest/largest subtrees)
        bool saw_abort = false;
        for (int spin = 0; spin < 16; ++spin) {
            job = try_steal_once(ctx, w, &saw_abort);
            if (job != nullptr) {
                break;
            }
            if (atomic_load_explicit(&ctx->done_flag, memory_order_acquire) != 0 ||
                atomic_load_explicit(ctx->stop_flag, memory_order_relaxed) != 0) {
                break;
            }
            if (!saw_abort) {
                sched_yield();
            }
        }
        if (job != nullptr) {
            process_job(ctx, w, job);
            continue;
        }

        if (atomic_load_explicit(&ctx->done_flag, memory_order_acquire) != 0 ||
            atomic_load_explicit(ctx->stop_flag, memory_order_relaxed) != 0) {
            break;
        }

        // 3. Sleep without lost wakeups (Dekker-style seq_cst + re-check under mutex)
        pthread_mutex_lock(&ctx->sleep_mu);
        atomic_fetch_add_explicit(&ctx->sleeping_count, 1, memory_order_seq_cst);

        if (atomic_load_explicit(&ctx->done_flag, memory_order_acquire) != 0 ||
            atomic_load_explicit(ctx->stop_flag, memory_order_relaxed) != 0) {
            atomic_fetch_sub_explicit(&ctx->sleeping_count, 1, memory_order_relaxed);
            pthread_mutex_unlock(&ctx->sleep_mu);
            break;
        }

        // Re-check all peer deques after announcing sleep
        cfd_dir_job_t *stolen = nullptr;
        for (;;) {
            bool ab = false;
            stolen = try_steal_once(ctx, w, &ab);
            if (stolen != nullptr || !ab) {
                break;
            }
        }
        if (stolen != nullptr) {
            atomic_fetch_sub_explicit(&ctx->sleeping_count, 1, memory_order_relaxed);
            pthread_mutex_unlock(&ctx->sleep_mu);
            process_job(ctx, w, stolen);
            continue;
        }

        pthread_cond_wait(&ctx->sleep_cv, &ctx->sleep_mu);
        atomic_fetch_sub_explicit(&ctx->sleeping_count, 1, memory_order_relaxed);
        pthread_mutex_unlock(&ctx->sleep_mu);
    }

    // Wake any peers that might still be sleeping if we exited via stop_flag
    if (atomic_load_explicit(ctx->stop_flag, memory_order_relaxed) != 0 &&
        atomic_load_explicit(&ctx->spawned_threads, memory_order_acquire) > 1) {
        pthread_mutex_lock(&ctx->sleep_mu);
        pthread_cond_broadcast(&ctx->sleep_cv);
        pthread_mutex_unlock(&ctx->sleep_mu);
    }

    cfd_output_flush(ctx->out, &w->outbuf);
    return nullptr;
}

// -----------------------------------------------------------------------------
// Worker init/destroy & root path normalization
// -----------------------------------------------------------------------------

static bool worker_init(cfd_worker_t *w, cfd_walk_ctx_t *ctx, uint32_t id, bool parallel) {
    memset(w, 0, sizeof(*w));
    w->ctx = ctx;
    w->id = id;
    w->rng_state = (id + 1u) * 0x9e3779b9u + 0x85ebca6bu;

    if (ctx->cfg->follow_symlinks) {
        cfd_arena_init(&w->arena, CFD_ARENA_BLOCK_SIZE);
    }
    cfd_match_scratch_init(&w->match_scratch);

    if (parallel && !cfd_deque_init(&w->deque, 256)) {
        return false;
    }
    if (!cfd_outbuf_init(&w->outbuf)) {
        if (parallel) {
            cfd_deque_destroy(&w->deque);
        }
        return false;
    }
    // dir_buf, dir_buf2, cur_path, tmp_path are lazily allocated on first use
    return true;
}

#if !CFD_FAST_EXIT_ALLOWED
static void worker_drain_jobs(cfd_walk_ctx_t *ctx, cfd_worker_t *w, bool parallel) {
    if (parallel) {
        // Drain any unconsumed jobs (e.g. early exit from -1 / -q / EPIPE) after all workers
        // have joined so pinned FDs, ignore frames, and heap jobs are safely released.
        void *item = nullptr;
        while ((item = cfd_deque_pop(&w->deque)) != nullptr) {
            cfd_dir_job_t *job = (cfd_dir_job_t *)item;
            pin_unref(ctx, job->parent_pin);
            cfd_ignore_frame_unref(job->ignore_frame);
            free(job);
        }
    } else if (w->serial_stack != nullptr) {
        for (size_t i = 0; i < w->serial_len; ++i) {
            cfd_dir_job_t *job = w->serial_stack[i];
            pin_unref(ctx, job->parent_pin);
            cfd_ignore_frame_unref(job->ignore_frame);
            free(job);
        }
        w->serial_len = 0;
    }
}
#endif

static void worker_destroy(cfd_worker_t *w, bool parallel) {
    if (parallel) {
        cfd_deque_destroy(&w->deque);
    } else {
        free(w->serial_stack);
    }

    free(w->dir_buf);
    free(w->dir_buf2);
    free(w->big_dir_buf);
    free(w->cur_path);
    free(w->tmp_path);
    free(w->subs);
    free(w->sub_names);
    cfd_outbuf_destroy(&w->outbuf);
    cfd_match_scratch_destroy(&w->match_scratch);
    cfd_arena_destroy(&w->arena);
}

static bool resolve_abs_path(const char *path, char out[PATH_MAX]) {
    if (realpath(path, out) != nullptr) {
        return true;
    }
    if (path[0] == '/') {
        snprintf(out, PATH_MAX, "%s", path);
        return true;
    }
    char cwd[PATH_MAX];
    if (getcwd(cwd, sizeof(cwd)) == nullptr) {
        snprintf(out, PATH_MAX, "%s", path);
        return false;
    }
    if (strcmp(path, ".") == 0) {
        snprintf(out, PATH_MAX, "%s", cwd);
    } else {
        size_t clen = strlen(cwd);
        const char *sep = (clen > 0 && cwd[clen - 1] == '/') ? "" : "/";
        snprintf(out, PATH_MAX, "%s%s%s", cwd, sep, path);
    }
    return true;
}

static void choose_thread_counts(const cfd_config_t *cfg, uint32_t *base_out, uint32_t *max_out) {
    if (cfg->threads > 0) {
        *base_out = cfg->threads;
        *max_out = cfg->threads;
        return;
    }
    // Single directory level (max-depth <= 1) with 1 root: zero thread spawn overhead
    if (cfg->has_max_depth && cfg->max_depth <= 1 && cfg->num_paths <= 1) {
        *base_out = 1;
        *max_out = 1;
        return;
    }
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1) {
        ncpu = 1;
    }
#if defined(__APPLE__)
    // Start capped at P-core / Super-core count (clamped to [2, 6]) to avoid XNU APFS VFS
    // vnode lock contention on warm/medium repos, with adaptive boost up to min(ncpu, 12)
    // for mega/cold trees that stay busy past 150 ms.
    int32_t perf0 = 0;
    size_t sz = sizeof(perf0);
    uint32_t base = 0;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &perf0, &sz, nullptr, 0) == 0 && perf0 > 0) {
        if (perf0 < 2) {
            perf0 = 2;
        } else if (perf0 > 6) {
            perf0 = 6;
        }
        base = (uint32_t)perf0;
    } else {
        base = (ncpu > 6) ? 6u : (uint32_t)ncpu;
    }
    if ((long)base > ncpu) {
        base = (uint32_t)ncpu;
    }
    uint32_t max_t = (ncpu > 12) ? 12u : (uint32_t)ncpu;
    if (max_t < base) {
        max_t = base;
    }
    *base_out = base;
    *max_out = max_t;
#else
    uint32_t t = (ncpu > 32) ? 32u : (uint32_t)ncpu;
    *base_out = t;
    *max_out = t;
#endif
}

// -----------------------------------------------------------------------------
// Public entry point
// -----------------------------------------------------------------------------

int cfd_walk_run(const cfd_config_t *cfg, const cfd_matcher_t *matcher, cfd_output_t *out,
                 _Atomic int *stop_flag) {
    cfd_walk_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.cfg = cfg;
    ctx.matcher = matcher;
    ctx.out = out;
    ctx.stop_flag = stop_flag;

    ctx.base_type_mask =
        (uint16_t)(cfg->type_mask & (CFD_TYPE_FILE | CFD_TYPE_DIR | CFD_TYPE_SYMLINK |
                                     CFD_TYPE_SOCKET | CFD_TYPE_PIPE | CFD_TYPE_BLOCK |
                                     CFD_TYPE_CHAR));
    ctx.want_exec = (cfg->type_mask & CFD_TYPE_EXEC) != 0;
    ctx.want_empty = (cfg->type_mask & CFD_TYPE_EMPTY) != 0;
    // Match fd FileTypes::from_types() union/probe rules:
    // -t x implies -t f; -t e without explicit -t f/-t d implies -t f -t d.
    if (ctx.want_exec) {
        ctx.base_type_mask |= CFD_TYPE_FILE;
    }
    if (ctx.want_empty && (ctx.base_type_mask & (CFD_TYPE_FILE | CFD_TYPE_DIR)) == 0) {
        ctx.base_type_mask |= (uint16_t)(CFD_TYPE_FILE | CFD_TYPE_DIR);
    }
    ctx.need_meta = (cfg->num_size_filters > 0) || cfg->has_changed_within ||
                    cfg->has_changed_before || cfg->has_owner || ctx.want_exec || ctx.want_empty;

    if (cfg->full_path) {
        if (getcwd(ctx.cwd, sizeof(ctx.cwd)) != nullptr) {
            ctx.cwd_len = strlen(ctx.cwd);
        }
    }

    ctx.ignore_ctx = cfd_ignore_ctx_create(cfg);
    if (ctx.ignore_ctx == nullptr) {
        fprintf(stderr, "cfd: failed to initialize ignore engine\n");
        return 1;
    }
    ctx.ignore_disabled = cfd_ignore_is_disabled(ctx.ignore_ctx);
    ctx.need_prescan = (!ctx.ignore_disabled && !cfg->no_ignore);
    ctx.ultra_fast = ctx.ignore_disabled && !ctx.need_meta && !cfg->follow_symlinks &&
                     !cfg->prune && !cfg->full_path && !cfg->has_max_depth && cfg->min_depth == 0 &&
                     !ctx.need_prescan && (cfg->num_ignore_contain == 0);

    if (cfg->num_ignore_contain > 0) {
        ctx.ignore_contain_lens = (size_t *)malloc(cfg->num_ignore_contain * sizeof(size_t));
        if (ctx.ignore_contain_lens == nullptr) {
            cfd_ignore_ctx_destroy(ctx.ignore_ctx);
            return 1;
        }
        for (size_t i = 0; i < cfg->num_ignore_contain; ++i) {
            ctx.ignore_contain_lens[i] = strlen(cfg->ignore_contain[i]);
        }
    }

#if defined(__APPLE__)
#if defined(CFD_FORCE_GETATTRLISTBULK)
    ctx.use_getattrlistbulk = true;
#else
    ctx.use_getattrlistbulk = ctx.need_meta;
#endif
    ctx.attr_list.bitmapcount = ATTR_BIT_MAP_COUNT;
    ctx.attr_list.commonattr = ATTR_CMN_RETURNED_ATTRS | ATTR_CMN_NAME | ATTR_CMN_OBJTYPE;
    if (cfg->has_changed_within || cfg->has_changed_before) {
        ctx.attr_list.commonattr |= ATTR_CMN_MODTIME;
    }
    if (cfg->has_owner) {
        ctx.attr_list.commonattr |= ATTR_CMN_OWNERID | ATTR_CMN_GRPID;
    }
    if (ctx.want_exec) {
        ctx.attr_list.commonattr |= ATTR_CMN_ACCESSMASK;
    }
    if (ctx.use_getattrlistbulk) {
        // Always request ATTR_DIR_ENTRYCOUNT (+ ATTR_DIR_MOUNTSTATUS and ATTR_CMN_FLAGS to exclude
        // mountpoints & APFS firmlinks) so we can skip empty APFS subdirs and eliminate the 2nd
        // EOF getattrlistbulk() syscall!
        ctx.attr_list.commonattr |= ATTR_CMN_FLAGS;
        ctx.attr_list.dirattr |= ATTR_DIR_ENTRYCOUNT | ATTR_DIR_MOUNTSTATUS;
    }
    if (cfg->num_size_filters > 0 ||
        (ctx.want_empty && (ctx.base_type_mask == 0 || (ctx.base_type_mask & CFD_TYPE_FILE) != 0))) {
        ctx.attr_list.fileattr |= ATTR_FILE_DATALENGTH;
    }
#elif defined(__linux__)
    atomic_init(&ctx.use_noatime, 1);
#endif

    choose_thread_counts(cfg, &ctx.base_threads, &ctx.max_threads);
    bool parallel = (ctx.max_threads > 1);
    if (ctx.max_threads > ctx.base_threads) {
        ctx.start_ns = monotonic_ns();
    }

    int32_t max_pins = CFD_MAX_PINNED_FDS;
    struct rlimit rl;
    if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) {
        int64_t safe = (int64_t)rl.rlim_cur - ((int64_t)ctx.max_threads * 4 + 64);
        if (safe < 0) {
            safe = 0;
        }
        if (safe < max_pins) {
            max_pins = (int32_t)safe;
        }
    }
    ctx.max_pinned_fds = max_pins;

    atomic_init(&ctx.thread_cap, ctx.base_threads);
    atomic_init(&ctx.spawned_threads, 1);
    atomic_init(&ctx.active_jobs, 0);
    atomic_init(&ctx.pinned_fds, 0);
    atomic_init(&ctx.done_flag, 0);
    atomic_init(&ctx.sleeping_count, 0);
    atomic_init(&ctx.had_error, 0);
    pthread_mutex_init(&ctx.sleep_mu, nullptr);
    pthread_cond_init(&ctx.sleep_cv, nullptr);

    void *wmem = nullptr;
    if (posix_memalign(&wmem, CFD_CACHE_LINE, (size_t)ctx.max_threads * sizeof(cfd_worker_t)) !=
            0 ||
        wmem == nullptr) {
        free(ctx.ignore_contain_lens);
        cfd_ignore_ctx_destroy(ctx.ignore_ctx);
        pthread_mutex_destroy(&ctx.sleep_mu);
        pthread_cond_destroy(&ctx.sleep_cv);
        return 1;
    }
    ctx.workers = (cfd_worker_t *)wmem;

    if (parallel) {
        ctx.threads = (pthread_t *)calloc(ctx.max_threads, sizeof(pthread_t));
        if (ctx.threads == nullptr) {
            free(ctx.workers);
            free(ctx.ignore_contain_lens);
            cfd_ignore_ctx_destroy(ctx.ignore_ctx);
            pthread_mutex_destroy(&ctx.sleep_mu);
            pthread_cond_destroy(&ctx.sleep_cv);
            return 1;
        }
    }

    // Lazily initialize workers[1..max_threads-1] only when spawned; worker 0 always runs on main thread
    if (!worker_init(&ctx.workers[0], &ctx, 0, parallel)) {
        free(ctx.threads);
        free(ctx.workers);
        free(ctx.ignore_contain_lens);
        cfd_ignore_ctx_destroy(ctx.ignore_ctx);
        pthread_mutex_destroy(&ctx.sleep_mu);
        pthread_cond_destroy(&ctx.sleep_cv);
        return 1;
    }

    // Determine --strip-cwd-prefix behavior
    bool strip_cwd = false;
    switch (cfg->strip_cwd_prefix) {
    case CFD_TRI_ALWAYS:
        strip_cwd = true;
        break;
    case CFD_TRI_NEVER:
        strip_cwd = false;
        break;
    case CFD_TRI_AUTO:
    default:
        strip_cwd = !cfg->explicit_paths && !cfg->print0 && !cfg->exec_mode && !cfg->exec_batch &&
                    !cfg->absolute_path;
        break;
    }

    // Seed search root(s)
    const char *default_root = ".";
    const char *const *roots = (cfg->num_paths > 0) ? cfg->paths : &default_root;
    size_t num_roots = (cfg->num_paths > 0) ? cfg->num_paths : 1;

    size_t seeded = 0;
    size_t valid_roots = 0;
    for (size_t i = 0; i < num_roots; ++i) {
        const char *raw_root = roots[i];
        struct stat rst;
        // Follow symlinks on explicit root paths (e.g. /tmp -> /private/tmp on macOS)
        int rc = stat(raw_root, &rst);
        if (rc != 0 && !cfg->follow_symlinks) {
            rc = lstat(raw_root, &rst);
        }
        if (rc != 0) {
            fprintf(stderr, "cfd: Search path \"%s\" is not a directory.\n", raw_root);
            continue;
        }
        if (!S_ISDIR(rst.st_mode)) {
            fprintf(stderr, "cfd: '%s': is not a directory\n", raw_root);
            continue;
        }
        valid_roots++;

        // --ignore-contain takes precedence even on the search root itself
        if (CFD_UNLIKELY(cfg->num_ignore_contain > 0)) {
            if (dir_has_ignore_contain(&ctx, AT_FDCWD, raw_root, (uint32_t)strlen(raw_root))) {
                continue;
            }
        }

        char abs_buf[PATH_MAX];
        resolve_abs_path(raw_root, abs_buf);

        char disp_buf[PATH_MAX];
        const char *disp = raw_root;
        if (cfg->absolute_path) {
            disp = abs_buf;
        } else if (strcmp(raw_root, "-") == 0) {
            // Prefix "-" so output is "./-/..." (matches fd #849)
            memcpy(disp_buf, "./-", 4);
            disp = disp_buf;
        } else {
            size_t rlen = strlen(raw_root);
            if (rlen >= sizeof(disp_buf)) {
                rlen = sizeof(disp_buf) - 1;
            }
            memcpy(disp_buf, raw_root, rlen);
            disp_buf[rlen] = '\0';
            // Trim trailing '/' unless path is "/"
            while (rlen > 1 && disp_buf[rlen - 1] == '/') {
                disp_buf[--rlen] = '\0';
            }
            if (strip_cwd) {
                if (strcmp(disp_buf, ".") == 0) {
                    disp_buf[0] = '\0';
                } else if (rlen > 2 && disp_buf[0] == '.' && disp_buf[1] == '/' &&
                           disp_buf[2] != '-') {
                    memmove(disp_buf, disp_buf + 2, rlen - 1);
                }
            }
            disp = disp_buf;
        }

        uint32_t dlen = (uint32_t)strlen(disp);
        uint32_t rel_offset = 0;
        if (dlen > 0) {
            rel_offset = (disp[dlen - 1] == '/') ? dlen : (dlen + 1u);
        }

        cfd_ignore_frame_t *root_frame = nullptr;
        if (!ctx.ignore_disabled) {
            root_frame = cfd_ignore_init_root(ctx.ignore_ctx, abs_buf);
        }

        bool root_is_apfs = false;
#if defined(__APPLE__)
        struct statfs sfs;
        if (statfs(raw_root, &sfs) == 0 && strcmp(sfs.f_fstypename, "apfs") == 0) {
            root_is_apfs = true;
        }
#endif

        cfd_dir_job_t *rjob =
            alloc_dir_job(disp, dlen, "", 0, rel_offset, 0, root_frame, rst.st_dev, nullptr,
                          nullptr, true, rst.st_dev, rst.st_ino, false, 0, root_is_apfs);
        if (rjob == nullptr) {
            cfd_ignore_frame_unref(root_frame);
            continue;
        }
        if (push_job(&ctx, &ctx.workers[0], rjob)) {
            seeded++;
        }
    }

    // If no valid search paths existed at all, fail with exit code 1 (matches fd)
    if (valid_roots == 0) {
        fprintf(stderr, "cfd: No valid search paths given.\n");
        atomic_store_explicit(&ctx.had_error, 1, memory_order_relaxed);
    }

    // Run traversal
    uint32_t joined_workers = 1;
    if (seeded == 0) {
        cfd_output_flush(out, &ctx.workers[0].outbuf);
    } else if (!parallel) {
        // Pure serial DFS: zero thread creation, zero atomics, zero mutexes!
        cfd_worker_t *w0 = &ctx.workers[0];
        while (w0->serial_len > 0) {
            if (CFD_UNLIKELY(atomic_load_explicit(ctx.stop_flag, memory_order_relaxed) != 0)) {
                break;
            }
            cfd_dir_job_t *job = w0->serial_stack[--w0->serial_len];
            process_job(&ctx, w0, job);
        }
        cfd_output_flush(out, &w0->outbuf);
    } else {
        // Lazy parallel work-stealing: spawn workers on demand only when real parallel work exists
        if (seeded > 1 &&
            atomic_load_explicit(&ctx.spawned_threads, memory_order_acquire) <
                atomic_load_explicit(&ctx.thread_cap, memory_order_acquire)) {
            maybe_spawn_workers(&ctx, seeded);
        }
        // Main thread participates immediately as worker 0 (zero thread spawn overhead for small
        // trees, shallow dirs, -d 1, -1, and -q!)
        (void)worker_main(&ctx.workers[0]);

        // Join every worker spawned (loop handles any peer that spawned another worker before exit)
        for (;;) {
            uint32_t cur_spawned =
                atomic_load_explicit(&ctx.spawned_threads, memory_order_acquire);
            if (joined_workers >= cur_spawned) {
                break;
            }
            while (joined_workers < cur_spawned) {
                pthread_join(ctx.threads[joined_workers], nullptr);
                joined_workers++;
            }
        }
    }

    int err = atomic_load_explicit(&ctx.had_error, memory_order_relaxed) != 0 ? 1 : 0;

#if CFD_FAST_EXIT_ALLOWED
    return err;
#else
    // Pass 1: drain any unconsumed jobs across all initialized workers while all arenas are alive
    for (uint32_t i = 0; i < joined_workers; ++i) {
        worker_drain_jobs(&ctx, &ctx.workers[i], parallel);
    }
    // Pass 2: destroy worker resources and arenas
    for (uint32_t i = 0; i < joined_workers; ++i) {
        worker_destroy(&ctx.workers[i], parallel);
    }
    free(ctx.threads);
    free(ctx.workers);
    free(ctx.ignore_contain_lens);
    cfd_ignore_ctx_destroy(ctx.ignore_ctx);
    pthread_mutex_destroy(&ctx.sleep_mu);
    pthread_cond_destroy(&ctx.sleep_cv);

    return err;
#endif
}
