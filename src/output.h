#pragma once

#include "cli.h"
#include "common.h"
#include "matcher.h"
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__APPLE__)
#include <os/lock.h>
#else
#include <pthread.h>
#endif

constexpr size_t CFD_OUTBUF_INLINE_CAP = 4 * 1024; // 4 KiB inline output buffer (zero startup malloc)
constexpr size_t CFD_OUTBUF_SIZE = 64 * 1024;      // 64 KiB promoted thread-local output buffer

// Cache-line-aligned per-worker output buffer (zero-copy emission, lazy 4 KiB -> 64 KiB promotion)
typedef struct {
    alignas(CFD_CACHE_LINE) char *buf;
    size_t len;
    size_t cap;
    bool heap_allocated;
    alignas(16) char inline_buf[CFD_OUTBUF_INLINE_CAP];
} cfd_outbuf_t;

// Shared output coordinator across all worker threads
typedef struct {
    const cfd_config_t *cfg;
    const cfd_matcher_t *matcher;
    _Atomic int *stop_flag;

    // Precomputed fast-path flags
    bool plain_mode;
    bool use_color;
    bool use_hyperlink;
    bool dir_trailing_slash;
    bool custom_path_sep;
    char term_char;
    const char *path_sep;
    size_t path_sep_len;

    // Hostname & CWD for OSC 8 file:// hyperlinks
    char hostname[256];
    size_t hostname_len;
    char cwd[4096];
    size_t cwd_len;

    // Separate cache lines to prevent false sharing
    alignas(CFD_CACHE_LINE) _Atomic uint64_t emitted_count;
    alignas(CFD_CACHE_LINE) _Atomic int found_any;
    alignas(CFD_CACHE_LINE) _Atomic int epipe_hit;
    alignas(CFD_CACHE_LINE) _Atomic int had_error;

    alignas(CFD_CACHE_LINE)
#if defined(__APPLE__)
        os_unfair_lock write_lock;
#else
        pthread_mutex_t write_lock;
#endif

    // Batch accumulation for -X / --exec-batch (protected by write_lock)
    char **batch_items;
    size_t batch_count;
    size_t batch_cap;
    size_t batch_bytes;
} cfd_output_t;

[[nodiscard]] bool cfd_output_init(cfd_output_t *out, const cfd_config_t *cfg,
                                   const cfd_matcher_t *matcher, _Atomic int *stop_flag);
void cfd_output_destroy(cfd_output_t *out);

[[nodiscard]] bool cfd_outbuf_init(cfd_outbuf_t *ob);
void cfd_outbuf_destroy(cfd_outbuf_t *ob);

// Flush worker-local buffer to stdout via raw write(2)
void cfd_output_flush(cfd_output_t *out, cfd_outbuf_t *ob);

// Flush worker-local buffer and lazily promote inline_buf -> 64 KiB page-aligned heap buffer
void cfd_output_flush_grow(cfd_output_t *out, cfd_outbuf_t *ob);

// Flush any pending -X/--exec-batch command at the end of traversal
void cfd_output_finish(cfd_output_t *out);

// Slow-path emission (color, format, hyperlink, path-sep, -l, -x, -X, -q, --max-results, >64KiB)
void cfd_output_emit_slow(cfd_output_t *out, cfd_outbuf_t *ob, int dirfd, const char *prefix,
                          uint32_t prefix_len, const char *name, uint32_t name_len, bool is_dir,
                          cfd_match_scratch_t *scratch);

// Ultra-fast inline hot path for plain output (zero heap alloc, zero syscalls per entry)
CFD_INLINE void cfd_output_emit(cfd_output_t *out, cfd_outbuf_t *ob, int dirfd, const char *prefix,
                                uint32_t prefix_len, const char *name, uint32_t name_len,
                                bool is_dir, cfd_match_scratch_t *scratch) {
    if (CFD_UNLIKELY(prefix_len == 0 && name_len > 0 && name[0] == '-')) {
        prefix = ".";
        prefix_len = 1;
    }
    if (CFD_LIKELY(out->plain_mode)) {
        bool need_sep = (prefix_len > 0 && prefix[prefix_len - 1] != '/');
        size_t add_slash = (size_t)(is_dir && out->dir_trailing_slash);
        size_t need = (size_t)prefix_len + (size_t)need_sep + (size_t)name_len + add_slash + 1u;
        if (CFD_UNLIKELY(ob->len + need > ob->cap)) {
            cfd_output_flush_grow(out, ob);
            if (CFD_UNLIKELY(need > ob->cap)) {
                cfd_output_emit_slow(out, ob, dirfd, prefix, prefix_len, name, name_len, is_dir,
                                     scratch);
                return;
            }
        }
        char *p = ob->buf + ob->len;
        if (prefix_len > 0) {
            memcpy(p, prefix, prefix_len);
            p += prefix_len;
            *p = '/';
            p += (size_t)need_sep;
        }
        memcpy(p, name, name_len);
        p += name_len;
        *p = '/';
        p += add_slash;
        *p++ = out->term_char;
        ob->len = (size_t)(p - ob->buf);
        return;
    }
    cfd_output_emit_slow(out, ob, dirfd, prefix, prefix_len, name, name_len, is_dir, scratch);
}
