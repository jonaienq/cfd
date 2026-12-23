#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "output.h"

#include <errno.h>
#include <fcntl.h>
#include <grp.h>
#include <poll.h>
#include <pwd.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern char **environ;

static inline void out_lock(cfd_output_t *out) {
#if defined(__APPLE__)
    os_unfair_lock_lock(&out->write_lock);
#else
    pthread_mutex_lock(&out->write_lock);
#endif
}

static inline void out_unlock(cfd_output_t *out) {
#if defined(__APPLE__)
    os_unfair_lock_unlock(&out->write_lock);
#else
    pthread_mutex_unlock(&out->write_lock);
#endif
}

// Small-buffer-optimized string builder (zero malloc for lines <= 4 KiB)
typedef struct {
    char *data;
    size_t len;
    size_t cap;
    bool heap;
} sb_t;

static inline void sb_init(sb_t *sb, char *stack_buf, size_t stack_cap) {
    sb->data = stack_buf;
    sb->len = 0;
    sb->cap = stack_cap;
    sb->heap = false;
}

static inline void sb_destroy(sb_t *sb) {
    if (sb->heap) {
        free(sb->data);
    }
    sb->data = nullptr;
    sb->len = 0;
    sb->cap = 0;
    sb->heap = false;
}

static bool sb_reserve(sb_t *sb, size_t extra) {
    size_t need = 0;
    if (ckd_add(&need, sb->len, extra) || ckd_add(&need, need, (size_t)1)) {
        return false;
    }
    if (CFD_LIKELY(need <= sb->cap)) {
        return true;
    }
    size_t ncap = sb->cap ? sb->cap * 2 : 4096;
    while (ncap < need) {
        if (ckd_mul(&ncap, ncap, (size_t)2)) {
            ncap = need;
            break;
        }
    }
    char *nbuf = nullptr;
    if (sb->heap) {
        nbuf = (char *)realloc(sb->data, ncap);
    } else {
        nbuf = (char *)malloc(ncap);
        if (nbuf != nullptr && sb->len > 0) {
            memcpy(nbuf, sb->data, sb->len);
        }
    }
    if (CFD_UNLIKELY(nbuf == nullptr)) {
        return false;
    }
    sb->data = nbuf;
    sb->cap = ncap;
    sb->heap = true;
    return true;
}

static inline void sb_append(sb_t *sb, const char *s, size_t n) {
    if (n == 0 || CFD_UNLIKELY(!sb_reserve(sb, n))) {
        return;
    }
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

static inline void sb_push(sb_t *sb, char c) {
    if (CFD_UNLIKELY(!sb_reserve(sb, 1))) {
        return;
    }
    sb->data[sb->len++] = c;
    sb->data[sb->len] = '\0';
}

// Write buffer completely to an arbitrary fd (e.g. STDERR_FILENO); handles EINTR.
static void write_all_fd(int fd, const char *data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, data + off, len - off);
        if (n > 0) {
            off += (size_t)n;
            continue;
        }
        if (n < 0 && errno == EINTR) {
            continue;
        }
        return;
    }
}

// Write buffer completely to STDOUT_FILENO; handle EINTR and EPIPE cleanly.
static void write_all_stdout(cfd_output_t *out, const char *data, size_t len) {
    if (len == 0) {
        return;
    }
    if (CFD_UNLIKELY(atomic_load_explicit(&out->epipe_hit, memory_order_relaxed) != 0)) {
        return;
    }
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(STDOUT_FILENO, data + off, len - off);
        if (CFD_LIKELY(n > 0)) {
            off += (size_t)n;
            continue;
        }
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0 && errno == EPIPE) {
            atomic_store_explicit(&out->epipe_hit, 1, memory_order_relaxed);
            atomic_store_explicit(out->stop_flag, 1, memory_order_relaxed);
            return;
        }
        atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
        return;
    }
}

bool cfd_output_init(cfd_output_t *out, const cfd_config_t *cfg, const cfd_matcher_t *matcher,
                     _Atomic int *stop_flag) {
    memset(out, 0, sizeof(*out));
    out->cfg = cfg;
    out->matcher = matcher;
    out->stop_flag = stop_flag;

    bool is_tty = isatty(STDOUT_FILENO) != 0;
    const char *no_color = getenv("NO_COLOR");
    bool no_color_set = (no_color != nullptr && no_color[0] != '\0');
    const char *force_color = getenv("FORCE_COLOR");
    bool force_color_set = (force_color != nullptr && force_color[0] != '\0');

    switch (cfg->color) {
    case CFD_TRI_ALWAYS:
        out->use_color = true;
        break;
    case CFD_TRI_NEVER:
        out->use_color = false;
        break;
    case CFD_TRI_AUTO:
    default:
        out->use_color = !no_color_set && (is_tty || force_color_set);
        break;
    }

    switch (cfg->hyperlink) {
    case CFD_TRI_ALWAYS:
        out->use_hyperlink = true;
        break;
    case CFD_TRI_NEVER:
        out->use_hyperlink = false;
        break;
    case CFD_TRI_AUTO:
    default:
        out->use_hyperlink = is_tty;
        break;
    }

    if (out->use_hyperlink) {
        if (gethostname(out->hostname, sizeof(out->hostname) - 1) == 0) {
            out->hostname[sizeof(out->hostname) - 1] = '\0';
            out->hostname_len = strlen(out->hostname);
        }
    }
    if (out->use_hyperlink || (out->use_color && cfg->full_path)) {
        if (getcwd(out->cwd, sizeof(out->cwd)) != nullptr) {
            out->cwd_len = strlen(out->cwd);
        }
    }

    out->term_char = cfg->print0 ? '\0' : '\n';
    out->dir_trailing_slash = !cfg->exec_mode && !cfg->exec_batch && !cfg->list_details &&
                              cfg->format_tpl == nullptr;

    if (cfg->path_sep != nullptr && !(cfg->path_sep[0] == '/' && cfg->path_sep[1] == '\0')) {
        out->custom_path_sep = true;
        out->path_sep = cfg->path_sep;
        out->path_sep_len = strlen(cfg->path_sep);
    } else {
        out->custom_path_sep = false;
        out->path_sep = "/";
        out->path_sep_len = 1;
    }

    out->plain_mode = !out->use_color && !out->use_hyperlink && !out->custom_path_sep &&
                      !cfg->list_details && cfg->format_tpl == nullptr && !cfg->exec_mode &&
                      !cfg->exec_batch && !cfg->quiet && cfg->max_results == 0;

    atomic_init(&out->emitted_count, 0);
    atomic_init(&out->found_any, 0);
    atomic_init(&out->epipe_hit, 0);
    atomic_init(&out->had_error, 0);

#if defined(__APPLE__)
    out->write_lock = OS_UNFAIR_LOCK_INIT;
#else
    if (pthread_mutex_init(&out->write_lock, nullptr) != 0) {
        return false;
    }
#endif
    return true;
}

void cfd_output_destroy(cfd_output_t *out) {
    if (out->batch_items != nullptr) {
        for (size_t i = 0; i < out->batch_count; ++i) {
            free(out->batch_items[i]);
        }
        free(out->batch_items);
        out->batch_items = nullptr;
        out->batch_count = 0;
        out->batch_cap = 0;
        out->batch_bytes = 0;
    }
#if !defined(__APPLE__)
    pthread_mutex_destroy(&out->write_lock);
#endif
}

bool cfd_outbuf_init(cfd_outbuf_t *ob) {
    ob->buf = ob->inline_buf;
    ob->len = 0;
    ob->cap = sizeof(ob->inline_buf);
    ob->heap_allocated = false;
    return true;
}

void cfd_outbuf_destroy(cfd_outbuf_t *ob) {
    if (ob->heap_allocated) {
        free(ob->buf);
    }
    ob->buf = nullptr;
    ob->len = 0;
    ob->cap = 0;
    ob->heap_allocated = false;
}

void cfd_output_flush(cfd_output_t *out, cfd_outbuf_t *ob) {
    if (ob->len == 0) {
        return;
    }
    if (CFD_UNLIKELY(atomic_load_explicit(&out->epipe_hit, memory_order_relaxed) != 0)) {
        ob->len = 0;
        return;
    }
    out_lock(out);
    write_all_stdout(out, ob->buf, ob->len);
    out_unlock(out);
    ob->len = 0;
}

void cfd_output_flush_grow(cfd_output_t *out, cfd_outbuf_t *ob) {
    cfd_output_flush(out, ob);
    if (!ob->heap_allocated &&
        CFD_LIKELY(atomic_load_explicit(&out->epipe_hit, memory_order_relaxed) == 0)) {
        void *ptr = nullptr;
        if (posix_memalign(&ptr, CFD_PAGE_SIZE, CFD_OUTBUF_SIZE) == 0 && ptr != nullptr) {
            ob->buf = (char *)ptr;
            ob->cap = CFD_OUTBUF_SIZE;
            ob->heap_allocated = true;
        }
    }
}

static void emit_bytes_buffered(cfd_output_t *out, cfd_outbuf_t *ob, const char *data, size_t len) {
    if (len == 0) {
        return;
    }
    if (ob->len + len <= ob->cap) {
        memcpy(ob->buf + ob->len, data, len);
        ob->len += len;
        return;
    }
    cfd_output_flush_grow(out, ob);
    if (len <= ob->cap) {
        memcpy(ob->buf, data, len);
        ob->len = len;
    } else {
        out_lock(out);
        write_all_stdout(out, data, len);
        out_unlock(out);
    }
}

// Compute basename stem length (strip last ".ext" where '.' is at index > 0)
static size_t stem_len(const char *name, size_t nlen) {
    for (size_t i = nlen; i > 1; --i) {
        if (name[i - 1] == '.') {
            return i - 1;
        }
    }
    return nlen;
}

// Append string replacing '/' with custom path_sep if enabled
static void sb_append_sep(sb_t *sb, const cfd_output_t *out, const char *s, size_t n) {
    if (!out->custom_path_sep) {
        sb_append(sb, s, n);
        return;
    }
    size_t start = 0;
    for (size_t i = 0; i < n; ++i) {
        if (s[i] == '/') {
            if (i > start) {
                sb_append(sb, s + start, i - start);
            }
            sb_append(sb, out->path_sep, out->path_sep_len);
            start = i + 1;
        }
    }
    if (n > start) {
        sb_append(sb, s + start, n - start);
    }
}

// Check whether a template string contains any unescaped placeholder: {}, {/}, {//}, {.}, {/.}
static bool tpl_has_placeholder(const char *tpl) {
    for (const char *p = tpl; *p != '\0'; ++p) {
        if (p[0] == '{') {
            if (p[1] == '{') {
                ++p;
                continue;
            }
            size_t tok_len = 0;
            if (p[1] == '}') {
                tok_len = 2;
            } else if ((p[1] == '/' || p[1] == '.') && p[2] == '}') {
                tok_len = 3;
            } else if (p[1] == '/' && (p[2] == '/' || p[2] == '.') && p[3] == '}') {
                tok_len = 4;
            }
            if (tok_len > 0) {
                if (p[tok_len] == '}') {
                    // Escaped closing brace e.g. `{.}}` -> literal `{.}`
                    p += tok_len;
                    continue;
                }
                return true;
            }
        } else if (p[0] == '}' && p[1] == '}') {
            ++p;
        }
    }
    return false;
}

// Split a joined path string into (dir, dir_len, base, base_len)
static void split_path(const char *path, size_t plen, const char **dir_out, size_t *dlen_out,
                       const char **base_out, size_t *blen_out) {
    // Find last '/'
    size_t slash = SIZE_MAX;
    for (size_t i = plen; i > 0; --i) {
        if (path[i - 1] == '/') {
            slash = i - 1;
            break;
        }
    }
    if (slash == SIZE_MAX) {
        *dir_out = ".";
        *dlen_out = 1;
        *base_out = path;
        *blen_out = plen;
    } else if (slash == 0) {
        *dir_out = "/";
        *dlen_out = 1;
        *base_out = path + 1;
        *blen_out = plen - 1;
    } else {
        *dir_out = path;
        *dlen_out = slash;
        *base_out = path + slash + 1;
        *blen_out = plen - slash - 1;
    }
}

// Expand fd/bfd placeholders: {}, {/}, {//}, {.}, {/.}, {{, }}
static void expand_template(sb_t *sb, const cfd_output_t *out, const char *tpl, const char *path,
                            size_t plen) {
    const char *dir = nullptr;
    size_t dlen = 0;
    const char *base = nullptr;
    size_t blen = 0;
    split_path(path, plen, &dir, &dlen, &base, &blen);
    size_t bstem = stem_len(base, blen);
    size_t pstem = plen - (blen - bstem);

    for (const char *p = tpl; *p != '\0'; ++p) {
        if (p[0] == '{') {
            if (p[1] == '{') {
                sb_push(sb, '{');
                ++p;
                continue;
            }
            if (p[1] == '}') {
                if (p[2] == '}') {
                    sb_append(sb, "{}", 2);
                    p += 2;
                    continue;
                }
                sb_append_sep(sb, out, path, plen);
                ++p;
                continue;
            }
            if (p[1] == '/' && p[2] == '}') {
                if (p[3] == '}') {
                    sb_append(sb, "{/}", 3);
                    p += 3;
                    continue;
                }
                sb_append(sb, base, blen);
                p += 2;
                continue;
            }
            if (p[1] == '/' && p[2] == '/' && p[3] == '}') {
                if (p[4] == '}') {
                    sb_append(sb, "{//}", 4);
                    p += 4;
                    continue;
                }
                sb_append_sep(sb, out, dir, dlen);
                p += 3;
                continue;
            }
            if (p[1] == '.' && p[2] == '}') {
                if (p[3] == '}') {
                    sb_append(sb, "{.}", 3);
                    p += 3;
                    continue;
                }
                // Match fd fmt/input.rs remove_extension(): strip leading "./" unless
                // the stripped result starts with '-' (keeps "./-rf" safe from option parsing).
                const char *np = path;
                size_t nlen = pstem;
                if (nlen >= 2 && np[0] == '.' && np[1] == '/') {
                    if (nlen == 2 || np[2] != '-') {
                        np += 2;
                        nlen -= 2;
                    }
                }
                sb_append_sep(sb, out, np, nlen);
                p += 2;
                continue;
            }
            if (p[1] == '/' && p[2] == '.' && p[3] == '}') {
                if (p[4] == '}') {
                    sb_append(sb, "{/.}", 4);
                    p += 4;
                    continue;
                }
                sb_append(sb, base, bstem);
                p += 3;
                continue;
            }
        } else if (p[0] == '}' && p[1] == '}') {
            sb_push(sb, '}');
            ++p;
            continue;
        }
        sb_push(sb, *p);
    }
}

// Percent-encode path for file:// OSC 8 URI
static void sb_append_uri_path(sb_t *sb, const char *s, size_t n) {
    static constexpr char HEX[16] = {'0', '1', '2', '3', '4', '5', '6', '7',
                                     '8', '9', 'A', 'B', 'C', 'D', 'E', 'F'};
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)s[i];
        bool safe = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                    c == '/' || c == '-' || c == '.' || c == '_' || c == '~' || c == ':';
        if (safe) {
            sb_push(sb, (char)c);
        } else {
            char enc[3] = {'%', HEX[c >> 4], HEX[c & 0x0Fu]};
            sb_append(sb, enc, 3);
        }
    }
}

// Percent-encode path for file:// OSC 8 URI while normalizing "/./" and trailing "/."
static void sb_append_uri_path_norm(sb_t *sb, const char *s, size_t n) {
    size_t start_len = sb->len;
    size_t i = 0;
    while (i < n) {
        if (s[i] == '/' && i + 1 < n && s[i + 1] == '.' && (i + 2 == n || s[i + 2] == '/')) {
            i += 2;
            continue;
        }
        sb_append_uri_path(sb, s + i, 1);
        i++;
    }
    if (sb->len == start_len && n > 0 && s[0] == '/') {
        sb_push(sb, '/');
    }
}

static void sb_append_osc8_open(sb_t *sb, const cfd_output_t *out, const char *path, size_t plen) {
    sb_append(sb, "\x1b]8;;file://", 12);
    sb_append(sb, out->hostname, out->hostname_len);
    if (plen > 0 && path[0] == '/') {
        sb_append_uri_path_norm(sb, path, plen);
    } else {
        sb_append_uri_path_norm(sb, out->cwd, out->cwd_len);
        // Strip leading "./" segments from relative path for clean URI
        const char *rp = path;
        size_t rlen = plen;
        while (rlen >= 2 && rp[0] == '.' && rp[1] == '/') {
            rp += 2;
            rlen -= 2;
        }
        if (rlen == 1 && rp[0] == '.') {
            rlen = 0;
        }
        if (rlen > 0) {
            if (out->cwd_len == 0 || out->cwd[out->cwd_len - 1] != '/') {
                sb_push(sb, '/');
            }
            sb_append_uri_path_norm(sb, rp, rlen);
        }
    }
    sb_append(sb, "\x1b\\", 2);
}

static void sb_append_osc8_close(sb_t *sb) {
    sb_append(sb, "\x1b]8;;\x1b\\", 7);
}

// Render display path with optional color highlighting, custom separator, hyperlink, trailing slash
static void sb_append_styled_path(sb_t *sb, const cfd_output_t *out, const char *full_path,
                                  size_t full_len, const char *prefix, uint32_t prefix_len,
                                  const char *name, uint32_t name_len, bool is_dir,
                                  cfd_match_scratch_t *scratch) {
    if (out->use_hyperlink) {
        sb_append_osc8_open(sb, out, full_path, full_len);
    }

    bool add_slash = is_dir && out->dir_trailing_slash;
    bool need_sep = (prefix_len > 0 && prefix[prefix_len - 1] != '/');

    if (out->use_color) {
        size_t mstart = 0;
        size_t mend = 0;
        bool has_span = false;
        if (out->matcher != nullptr && !out->matcher->match_all) {
            if (out->cfg->full_path) {
                if (full_len > 0 && full_path[0] == '/') {
                    has_span = cfd_matcher_find_span(out->matcher, full_path, full_len, scratch,
                                                     &mstart, &mend);
                } else if (out->cwd_len > 0) {
                    const char *rel = full_path;
                    size_t rel_len = full_len;
                    size_t lead_strip = 0;
                    if (rel_len >= 2 && rel[0] == '.' && rel[1] == '/') {
                        rel += 2;
                        rel_len -= 2;
                        lead_strip = 2;
                    }
                    bool cwd_sep = (out->cwd[out->cwd_len - 1] != '/');
                    size_t abs_prefix_len = out->cwd_len + (cwd_sep ? 1u : 0u);
                    char abs_stack[4096];
                    sb_t abs_sb;
                    sb_init(&abs_sb, abs_stack, sizeof(abs_stack));
                    sb_append(&abs_sb, out->cwd, out->cwd_len);
                    if (cwd_sep) {
                        sb_push(&abs_sb, '/');
                    }
                    sb_append(&abs_sb, rel, rel_len);
                    size_t as = 0;
                    size_t ae = 0;
                    if (cfd_matcher_find_span(out->matcher, abs_sb.data, abs_sb.len, scratch, &as,
                                              &ae) &&
                        ae > abs_prefix_len) {
                        size_t rs = (as > abs_prefix_len) ? (as - abs_prefix_len) : 0;
                        size_t re = ae - abs_prefix_len;
                        mstart = rs + lead_strip;
                        mend = re + lead_strip;
                        if (mstart > full_len) {
                            mstart = full_len;
                        }
                        if (mend > full_len) {
                            mend = full_len;
                        }
                        has_span = (mend > mstart);
                    }
                    sb_destroy(&abs_sb);
                } else {
                    has_span = cfd_matcher_find_span(out->matcher, full_path, full_len, scratch,
                                                     &mstart, &mend);
                }
            } else {
                has_span = cfd_matcher_find_span(out->matcher, name, name_len, scratch, &mstart,
                                                 &mend);
                if (has_span) {
                    size_t base_off = (size_t)prefix_len + (need_sep ? 1u : 0u);
                    mstart += base_off;
                    mend += base_off;
                }
            }
        }

        if (has_span && mend > mstart && mend <= full_len) {
            if (mstart > 0) {
                sb_append_sep(sb, out, full_path, mstart);
            }
            sb_append(sb, "\x1b[1;32m", 7);
            sb_append_sep(sb, out, full_path + mstart, mend - mstart);
            sb_append(sb, "\x1b[0m", 4);
            if (mend < full_len) {
                sb_append_sep(sb, out, full_path + mend, full_len - mend);
            }
            if (add_slash) {
                sb_append(sb, out->path_sep, out->path_sep_len);
            }
        } else if (is_dir) {
            sb_append(sb, "\x1b[1;34m", 7);
            sb_append_sep(sb, out, full_path, full_len);
            if (add_slash) {
                sb_append(sb, out->path_sep, out->path_sep_len);
            }
            sb_append(sb, "\x1b[0m", 4);
        } else {
            sb_append_sep(sb, out, full_path, full_len);
        }
    } else {
        sb_append_sep(sb, out, full_path, full_len);
        if (add_slash) {
            sb_append(sb, out->path_sep, out->path_sep_len);
        }
    }

    if (out->use_hyperlink) {
        sb_append_osc8_close(sb);
    }
}

// Spawn external command with posix_spawnp and wait for completion.
// Returns true on exit status 0, false on error or non-zero exit.
static bool spawn_and_wait(cfd_output_t *out, char *const *argv) {
    pid_t pid = 0;
    int rc = posix_spawnp(&pid, argv[0], nullptr, nullptr, argv, environ);
    if (rc != 0) {
        fprintf(stderr, "cfd: Command not found: \"%s\": %s\n", argv[0], strerror(rc));
        atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
        return false;
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno == EINTR) {
            continue;
        }
        atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
        return false;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
        return false;
    }
    return true;
}

static bool make_cloexec_pipe(int fds[2]) {
#if defined(__linux__)
    return pipe2(fds, O_CLOEXEC) == 0;
#else
    if (pipe(fds) != 0) {
        return false;
    }
    (void)fcntl(fds[0], F_SETFD, FD_CLOEXEC);
    (void)fcntl(fds[1], F_SETFD, FD_CLOEXEC);
    return true;
#endif
}

// Spawn external command capturing stdout and stderr into sb_t buffers (deadlock-free via poll).
static bool spawn_and_capture(cfd_output_t *out, char *const *argv, sb_t *out_sb, sb_t *err_sb) {
    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    if (!make_cloexec_pipe(out_pipe)) {
        atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
        return false;
    }
    if (!make_cloexec_pipe(err_pipe)) {
        close(out_pipe[0]);
        close(out_pipe[1]);
        atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
        return false;
    }

    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
#if defined(__APPLE__)
    posix_spawn_file_actions_addinherit_np(&fa, STDIN_FILENO);
#endif
    posix_spawn_file_actions_adddup2(&fa, out_pipe[1], STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&fa, err_pipe[1], STDERR_FILENO);

    posix_spawnattr_t attr;
    posix_spawnattr_init(&attr);
#if defined(__APPLE__)
    posix_spawnattr_setflags(&attr, POSIX_SPAWN_CLOEXEC_DEFAULT);
#endif

    pid_t pid = 0;
    int rc = posix_spawnp(&pid, argv[0], &fa, &attr, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    posix_spawnattr_destroy(&attr);
    close(out_pipe[1]);
    close(err_pipe[1]);

    if (rc != 0) {
        close(out_pipe[0]);
        close(err_pipe[0]);
        fprintf(stderr, "cfd: Command not found: \"%s\": %s\n", argv[0], strerror(rc));
        atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
        return false;
    }

    // Drain both stdout and stderr pipes concurrently until EOF
    struct pollfd pfds[2] = {
        {.fd = out_pipe[0], .events = POLLIN},
        {.fd = err_pipe[0], .events = POLLIN},
    };
    int open_count = 2;
    char tmp[4096];
    while (open_count > 0) {
        int pr = poll(pfds, 2, -1);
        if (pr < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        for (int k = 0; k < 2; ++k) {
            if (pfds[k].fd < 0) {
                continue;
            }
            if (pfds[k].revents & (POLLIN | POLLHUP | POLLERR)) {
                ssize_t n = read(pfds[k].fd, tmp, sizeof(tmp));
                if (n > 0) {
                    sb_append(k == 0 ? out_sb : err_sb, tmp, (size_t)n);
                } else if (n == 0 || (n < 0 && errno != EINTR)) {
                    close(pfds[k].fd);
                    pfds[k].fd = -1;
                    open_count--;
                }
            }
        }
    }
    if (pfds[0].fd >= 0) {
        close(pfds[0].fd);
    }
    if (pfds[1].fd >= 0) {
        close(pfds[1].fd);
    }

    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno == EINTR) {
            continue;
        }
        atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
        return false;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
        return false;
    }
    return true;
}

static void run_exec_single(cfd_output_t *out, const char *path, size_t plen) {
    const cfd_config_t *cfg = out->cfg;
    if (cfg->num_exec_cmds == 0) {
        return;
    }

    bool buffer_out = (cfg->threads != 1) || (cfg->num_exec_cmds > 1) || cfg->print0;
    char out_stack[1024];
    char err_stack[256];
    sb_t out_sb;
    sb_t err_sb;
    sb_init(&out_sb, out_stack, sizeof(out_stack));
    sb_init(&err_sb, err_stack, sizeof(err_stack));

    for (size_t c = 0; c < cfg->num_exec_cmds; ++c) {
        const cfd_exec_cmd_t *cmd = &cfg->exec_cmds[c];
        if (cmd->argc == 0) {
            continue;
        }

        bool any_placeholder = false;
        for (size_t i = 0; i < cmd->argc; ++i) {
            if (tpl_has_placeholder(cmd->argv[i])) {
                any_placeholder = true;
                break;
            }
        }

        size_t max_args = cmd->argc + (any_placeholder ? 1 : 2);
        char **argv = (char **)calloc(max_args, sizeof(char *));
        if (argv == nullptr) {
            atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
            break;
        }

        size_t argc = 0;
        for (size_t i = 0; i < cmd->argc; ++i) {
            char stack_buf[512];
            sb_t sb;
            sb_init(&sb, stack_buf, sizeof(stack_buf));
            expand_template(&sb, out, cmd->argv[i], path, plen);
            argv[argc] = (char *)malloc(sb.len + 1);
            if (argv[argc] != nullptr) {
                memcpy(argv[argc], sb.data, sb.len);
                argv[argc][sb.len] = '\0';
                argc++;
            }
            sb_destroy(&sb);
        }

        if (!any_placeholder) {
            char stack_buf[512];
            sb_t sb;
            sb_init(&sb, stack_buf, sizeof(stack_buf));
            sb_append_sep(&sb, out, path, plen);
            argv[argc] = (char *)malloc(sb.len + 1);
            if (argv[argc] != nullptr) {
                memcpy(argv[argc], sb.data, sb.len);
                argv[argc][sb.len] = '\0';
                argc++;
            }
            sb_destroy(&sb);
        }
        argv[argc] = nullptr;

        bool ok = true;
        if (argc > 0) {
            ok = buffer_out ? spawn_and_capture(out, argv, &out_sb, &err_sb)
                            : spawn_and_wait(out, argv);
        }

        for (size_t i = 0; i < argc; ++i) {
            free(argv[i]);
        }
        free(argv);

        if (!ok) {
            break;
        }
    }

    if (buffer_out && (out_sb.len > 0 || err_sb.len > 0 || cfg->print0)) {
        out_lock(out);
        if (out_sb.len > 0) {
            write_all_stdout(out, out_sb.data, out_sb.len);
        }
        if (err_sb.len > 0) {
            write_all_fd(STDERR_FILENO, err_sb.data, err_sb.len);
        }
        if (cfg->print0) {
            char nul = '\0';
            write_all_stdout(out, &nul, 1);
        }
        out_unlock(out);
    }

    sb_destroy(&out_sb);
    sb_destroy(&err_sb);
}

static void run_exec_batch_cmd(cfd_output_t *out, const cfd_exec_cmd_t *cmd, char **items,
                               size_t count) {
    if (count == 0 || cmd->argc == 0) {
        return;
    }

    bool any_placeholder = false;
    size_t placeholder_slots = 0;
    for (size_t i = 0; i < cmd->argc; ++i) {
        if (tpl_has_placeholder(cmd->argv[i])) {
            any_placeholder = true;
            placeholder_slots++;
        }
    }

    size_t total_slots =
        (cmd->argc - placeholder_slots) + (any_placeholder ? placeholder_slots : 1) * count;
    char **argv = (char **)calloc(total_slots + 1, sizeof(char *));
    bool *owned = (bool *)calloc(total_slots + 1, sizeof(bool));
    if (argv == nullptr || owned == nullptr) {
        free(argv);
        free(owned);
        atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
        return;
    }

    size_t argc = 0;
    for (size_t i = 0; i < cmd->argc; ++i) {
        if (tpl_has_placeholder(cmd->argv[i])) {
            for (size_t j = 0; j < count; ++j) {
                char stack_buf[512];
                sb_t sb;
                sb_init(&sb, stack_buf, sizeof(stack_buf));
                expand_template(&sb, out, cmd->argv[i], items[j], strlen(items[j]));
                char *dup = (char *)malloc(sb.len + 1);
                if (dup != nullptr) {
                    memcpy(dup, sb.data, sb.len);
                    dup[sb.len] = '\0';
                    argv[argc] = dup;
                    owned[argc] = true;
                    argc++;
                }
                sb_destroy(&sb);
            }
        } else {
            // Unescape {{ and }} in static args
            char stack_buf[256];
            sb_t sb;
            sb_init(&sb, stack_buf, sizeof(stack_buf));
            expand_template(&sb, out, cmd->argv[i], "", 0);
            char *dup = (char *)malloc(sb.len + 1);
            if (dup != nullptr) {
                memcpy(dup, sb.data, sb.len);
                dup[sb.len] = '\0';
                argv[argc] = dup;
                owned[argc] = true;
                argc++;
            }
            sb_destroy(&sb);
        }
    }

    if (!any_placeholder) {
        for (size_t j = 0; j < count; ++j) {
            if (!out->custom_path_sep) {
                argv[argc] = items[j];
                owned[argc] = false;
                argc++;
            } else {
                char stack_buf[512];
                sb_t sb;
                sb_init(&sb, stack_buf, sizeof(stack_buf));
                sb_append_sep(&sb, out, items[j], strlen(items[j]));
                char *dup = (char *)malloc(sb.len + 1);
                if (dup != nullptr) {
                    memcpy(dup, sb.data, sb.len);
                    dup[sb.len] = '\0';
                    argv[argc] = dup;
                    owned[argc] = true;
                    argc++;
                }
                sb_destroy(&sb);
            }
        }
    }
    argv[argc] = nullptr;

    if (argc > 0) {
        (void)spawn_and_wait(out, argv);
    }

    for (size_t i = 0; i < argc; ++i) {
        if (owned[i]) {
            free(argv[i]);
        }
    }
    free(argv);
    free(owned);
}

static void enqueue_batch_item(cfd_output_t *out, const char *path, size_t plen) {
    char *copy = (char *)malloc(plen + 1);
    if (copy == nullptr) {
        atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
        return;
    }
    memcpy(copy, path, plen);
    copy[plen] = '\0';

    size_t max_count = out->cfg->batch_size > 0 ? (size_t)out->cfg->batch_size : 4096u;
    constexpr size_t MAX_BATCH_BYTES = 128 * 1024;
    bool stream_flush = (out->cfg->num_exec_cmds == 1);

    char **flush_items = nullptr;
    size_t flush_count = 0;

    out_lock(out);
    if (out->batch_count == out->batch_cap) {
        size_t ncap = out->batch_cap ? out->batch_cap * 2 : 256;
        char **nitems = (char **)realloc(out->batch_items, ncap * sizeof(char *));
        if (nitems == nullptr) {
            out_unlock(out);
            free(copy);
            atomic_store_explicit(&out->had_error, 1, memory_order_relaxed);
            return;
        }
        out->batch_items = nitems;
        out->batch_cap = ncap;
    }
    out->batch_items[out->batch_count++] = copy;
    out->batch_bytes += plen + 1 + sizeof(char *);

    if (stream_flush && (out->batch_count >= max_count || out->batch_bytes >= MAX_BATCH_BYTES)) {
        flush_items = out->batch_items;
        flush_count = out->batch_count;
        out->batch_items = nullptr;
        out->batch_count = 0;
        out->batch_cap = 0;
        out->batch_bytes = 0;
    }
    out_unlock(out);

    if (flush_items != nullptr) {
        run_exec_batch_cmd(out, &out->cfg->exec_cmds[0], flush_items, flush_count);
        for (size_t i = 0; i < flush_count; ++i) {
            free(flush_items[i]);
        }
        free(flush_items);
    }
}

void cfd_output_finish(cfd_output_t *out) {
    if (!out->cfg->exec_batch || out->cfg->num_exec_cmds == 0) {
        return;
    }
    char **flush_items = nullptr;
    size_t flush_count = 0;

    out_lock(out);
    if (out->batch_count > 0) {
        flush_items = out->batch_items;
        flush_count = out->batch_count;
        out->batch_items = nullptr;
        out->batch_count = 0;
        out->batch_cap = 0;
        out->batch_bytes = 0;
    }
    out_unlock(out);

    if (flush_items != nullptr) {
        size_t max_count = out->cfg->batch_size > 0 ? (size_t)out->cfg->batch_size : 4096u;
        constexpr size_t MAX_BATCH_BYTES = 128 * 1024;
        for (size_t c = 0; c < out->cfg->num_exec_cmds; ++c) {
            size_t pos = 0;
            while (pos < flush_count) {
                size_t chunk_end = pos;
                size_t chunk_bytes = 0;
                while (chunk_end < flush_count && (chunk_end - pos) < max_count) {
                    size_t item_cost = strlen(flush_items[chunk_end]) + 1 + sizeof(char *);
                    if (chunk_end > pos && chunk_bytes + item_cost > MAX_BATCH_BYTES) {
                        break;
                    }
                    chunk_bytes += item_cost;
                    chunk_end++;
                }
                run_exec_batch_cmd(out, &out->cfg->exec_cmds[c], flush_items + pos,
                                   chunk_end - pos);
                pos = chunk_end;
            }
        }
        for (size_t i = 0; i < flush_count; ++i) {
            free(flush_items[i]);
        }
        free(flush_items);
    }
}

static void format_mode(mode_t m, char out[11]) {
    if (S_ISDIR(m)) {
        out[0] = 'd';
    } else if (S_ISLNK(m)) {
        out[0] = 'l';
    } else if (S_ISCHR(m)) {
        out[0] = 'c';
    } else if (S_ISBLK(m)) {
        out[0] = 'b';
    } else if (S_ISFIFO(m)) {
        out[0] = 'p';
    } else if (S_ISSOCK(m)) {
        out[0] = 's';
    } else {
        out[0] = '-';
    }

    out[1] = (m & S_IRUSR) ? 'r' : '-';
    out[2] = (m & S_IWUSR) ? 'w' : '-';
    out[3] = (m & S_ISUID) ? ((m & S_IXUSR) ? 's' : 'S') : ((m & S_IXUSR) ? 'x' : '-');

    out[4] = (m & S_IRGRP) ? 'r' : '-';
    out[5] = (m & S_IWGRP) ? 'w' : '-';
    out[6] = (m & S_ISGID) ? ((m & S_IXGRP) ? 's' : 'S') : ((m & S_IXGRP) ? 'x' : '-');

    out[7] = (m & S_IROTH) ? 'r' : '-';
    out[8] = (m & S_IWOTH) ? 'w' : '-';
    out[9] = (m & S_ISVTX) ? ((m & S_IXOTH) ? 't' : 'T') : ((m & S_IXOTH) ? 'x' : '-');
    out[10] = '\0';
}

static void format_human_size(off_t size, char buf[16]) {
    uint64_t s = size > 0 ? (uint64_t)size : 0;
    if (s < 1024) {
        snprintf(buf, 16, "%5lluB", (unsigned long long)s);
        return;
    }
    static constexpr char UNITS[6] = {'B', 'K', 'M', 'G', 'T', 'P'};
    double v = (double)s;
    size_t u = 0;
    while (v >= 1024.0 && u < 5) {
        v /= 1024.0;
        u++;
    }
    if (v < 10.0) {
        snprintf(buf, 16, "%4.1f%c", v, UNITS[u]);
    } else {
        snprintf(buf, 16, "%4.0f%c", v, UNITS[u]);
    }
}

static void emit_list_details(cfd_output_t *out, cfd_outbuf_t *ob, int dirfd, const char *full_path,
                              size_t full_len, const char *prefix, uint32_t prefix_len,
                              const char *name, uint32_t name_len, bool is_dir,
                              cfd_match_scratch_t *scratch) {
    struct stat st;
    int flags = out->cfg->follow_symlinks ? 0 : AT_SYMLINK_NOFOLLOW;
    int rc = -1;
    if (dirfd >= 0) {
        rc = fstatat(dirfd, name, &st, flags);
    } else {
        rc = out->cfg->follow_symlinks ? stat(full_path, &st) : lstat(full_path, &st);
    }
    if (rc != 0) {
        if (out->cfg->show_errors) {
            fprintf(stderr, "cfd: stat '%s': %s\n", full_path, strerror(errno));
        }
        return;
    }

    char mode_str[11];
    format_mode(st.st_mode, mode_str);

    char user_buf[64];
    char pw_mem[1024];
    struct passwd pw;
    struct passwd *pw_res = nullptr;
    if (getpwuid_r(st.st_uid, &pw, pw_mem, sizeof(pw_mem), &pw_res) == 0 && pw_res != nullptr) {
        snprintf(user_buf, sizeof(user_buf), "%s", pw.pw_name);
    } else {
        snprintf(user_buf, sizeof(user_buf), "%u", (unsigned)st.st_uid);
    }

    char grp_buf[64];
    char gr_mem[1024];
    struct group gr;
    struct group *gr_res = nullptr;
    if (getgrgid_r(st.st_gid, &gr, gr_mem, sizeof(gr_mem), &gr_res) == 0 && gr_res != nullptr) {
        snprintf(grp_buf, sizeof(grp_buf), "%s", gr.gr_name);
    } else {
        snprintf(grp_buf, sizeof(grp_buf), "%u", (unsigned)st.st_gid);
    }

    char size_buf[16];
    format_human_size(st.st_size, size_buf);

    time_t mtime = st.st_mtime;
    time_t now = time(nullptr);
    struct tm tm_val;
    char time_buf[32];
    if (localtime_r(&mtime, &tm_val) != nullptr) {
        int64_t diff = (int64_t)now - (int64_t)mtime;
        const char *fmt = (diff >= -3600 && diff < 15552000) ? "%b %e %H:%M" : "%b %e  %Y";
        if (strftime(time_buf, sizeof(time_buf), fmt, &tm_val) == 0) {
            snprintf(time_buf, sizeof(time_buf), "??? ?? ?????");
        }
    } else {
        snprintf(time_buf, sizeof(time_buf), "??? ?? ?????");
    }

    char header[256];
    int hlen = snprintf(header, sizeof(header), "%s %3lu %-8s %-8s %s %s ", mode_str,
                        (unsigned long)st.st_nlink, user_buf, grp_buf, size_buf, time_buf);
    if (hlen < 0) {
        hlen = 0;
    }

    char line_stack[4096];
    sb_t line;
    sb_init(&line, line_stack, sizeof(line_stack));
    sb_append(&line, header, (size_t)hlen);
    sb_append_styled_path(&line, out, full_path, full_len, prefix, prefix_len, name, name_len,
                          is_dir, scratch);

    if (S_ISLNK(st.st_mode)) {
        char link_buf[4096];
        ssize_t llen = (dirfd >= 0) ? readlinkat(dirfd, name, link_buf, sizeof(link_buf) - 1)
                                    : readlink(full_path, link_buf, sizeof(link_buf) - 1);
        if (llen > 0) {
            link_buf[llen] = '\0';
            sb_append(&line, " -> ", 4);
            sb_append(&line, link_buf, (size_t)llen);
        }
    }

    sb_push(&line, out->term_char);
    emit_bytes_buffered(out, ob, line.data, line.len);
    sb_destroy(&line);
}

void cfd_output_emit_slow(cfd_output_t *out, cfd_outbuf_t *ob, int dirfd, const char *prefix,
                          uint32_t prefix_len, const char *name, uint32_t name_len, bool is_dir,
                          cfd_match_scratch_t *scratch) {
    const cfd_config_t *cfg = out->cfg;

    // Quiet mode: stop immediately on first match without writing anything
    if (cfg->quiet) {
        atomic_store_explicit(&out->found_any, 1, memory_order_relaxed);
        atomic_store_explicit(out->stop_flag, 1, memory_order_relaxed);
        return;
    }

    // --max-results / -1 enforcement
    if (cfg->max_results > 0) {
        uint64_t prev = atomic_fetch_add_explicit(&out->emitted_count, 1, memory_order_relaxed);
        if (prev >= cfg->max_results) {
            atomic_store_explicit(out->stop_flag, 1, memory_order_relaxed);
            return;
        }
        if (prev + 1 == cfg->max_results) {
            atomic_store_explicit(out->stop_flag, 1, memory_order_relaxed);
        }
    }

    // Protect leading-dash filenames when cwd prefix was stripped
    if (CFD_UNLIKELY(prefix_len == 0 && name_len > 0 && name[0] == '-')) {
        prefix = ".";
        prefix_len = 1;
    }

    // Build joined path (without trailing slash)
    char path_stack[4096];
    sb_t path_sb;
    sb_init(&path_sb, path_stack, sizeof(path_stack));
    if (prefix_len > 0) {
        sb_append(&path_sb, prefix, prefix_len);
        if (prefix[prefix_len - 1] != '/') {
            sb_push(&path_sb, '/');
        }
    }
    sb_append(&path_sb, name, name_len);

    if (cfg->exec_batch) {
        enqueue_batch_item(out, path_sb.data, path_sb.len);
        sb_destroy(&path_sb);
        return;
    }

    if (cfg->exec_mode) {
        run_exec_single(out, path_sb.data, path_sb.len);
        sb_destroy(&path_sb);
        return;
    }

    if (cfg->list_details) {
        emit_list_details(out, ob, dirfd, path_sb.data, path_sb.len, prefix, prefix_len, name,
                          name_len, is_dir, scratch);
        sb_destroy(&path_sb);
        return;
    }

    char line_stack[4096];
    sb_t line;
    sb_init(&line, line_stack, sizeof(line_stack));

    if (cfg->format_tpl != nullptr) {
        expand_template(&line, out, cfg->format_tpl, path_sb.data, path_sb.len);
        sb_push(&line, out->term_char);
    } else {
        sb_append_styled_path(&line, out, path_sb.data, path_sb.len, prefix, prefix_len, name,
                              name_len, is_dir, scratch);
        sb_push(&line, out->term_char);
    }

    emit_bytes_buffered(out, ob, line.data, line.len);
    sb_destroy(&line);
    sb_destroy(&path_sb);
}
