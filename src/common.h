#pragma once

#include <stdalign.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdckdint.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__) && defined(__aarch64__)
#define CFD_CACHE_LINE 128
#define CFD_PAGE_SIZE 16384
#else
#define CFD_CACHE_LINE 64
#define CFD_PAGE_SIZE 4096
#endif

#define CFD_LIKELY(x) __builtin_expect(!!(x), 1)
#define CFD_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define CFD_INLINE static inline __attribute__((always_inline))
#define CFD_COLD __attribute__((cold, noinline))

// Fast process teardown (_exit) is allowed ONLY in non-sanitizer, non-PGO-gen Release builds.
// Under Debug, ASan, TSan, UBSan, MSan, or PGO instrumentation, full heap cleanup & atexit() run.
#if defined(__has_feature)
#define CFD_HAS_ASAN_FEAT __has_feature(address_sanitizer)
#define CFD_HAS_TSAN_FEAT __has_feature(thread_sanitizer)
#define CFD_HAS_UBSAN_FEAT __has_feature(undefined_behavior_sanitizer)
#define CFD_HAS_MSAN_FEAT __has_feature(memory_sanitizer)
#else
#define CFD_HAS_ASAN_FEAT 0
#define CFD_HAS_TSAN_FEAT 0
#define CFD_HAS_UBSAN_FEAT 0
#define CFD_HAS_MSAN_FEAT 0
#endif

#if defined(NDEBUG) && !defined(CFD_PGO_GENERATE) && !defined(__SANITIZE_ADDRESS__) &&             \
    !defined(__SANITIZE_THREAD__) && !defined(__SANITIZE_UNDEFINED__) && !CFD_HAS_ASAN_FEAT &&     \
    !CFD_HAS_TSAN_FEAT && !CFD_HAS_UBSAN_FEAT && !CFD_HAS_MSAN_FEAT
#define CFD_FAST_EXIT_ALLOWED 1
#else
#define CFD_FAST_EXIT_ALLOWED 0
#endif

#ifndef CFD_VERSION
#define CFD_VERSION "0.1.0"
#endif

constexpr uint32_t CFD_MAX_DEPTH_HARD = 4096;

typedef struct {
    const char *ptr;
    uint32_t len;
} cfd_strview_t;

// Entry type bitmask (matches fd/bfd -t flags)
enum : uint16_t {
    CFD_TYPE_NONE = 0,
    CFD_TYPE_FILE = 1u << 0,    // f
    CFD_TYPE_DIR = 1u << 1,     // d
    CFD_TYPE_SYMLINK = 1u << 2, // l
    CFD_TYPE_EXEC = 1u << 3,    // x
    CFD_TYPE_EMPTY = 1u << 4,   // e
    CFD_TYPE_SOCKET = 1u << 5,  // s
    CFD_TYPE_PIPE = 1u << 6,    // p
    CFD_TYPE_BLOCK = 1u << 7,   // b
    CFD_TYPE_CHAR = 1u << 8,    // c
};

// Base filesystem object kind (mutually exclusive)
typedef enum : uint8_t {
    CFD_OBJ_UNKNOWN = 0,
    CFD_OBJ_FILE = 1,
    CFD_OBJ_DIR = 2,
    CFD_OBJ_SYMLINK = 3,
    CFD_OBJ_SOCKET = 4,
    CFD_OBJ_PIPE = 5,
    CFD_OBJ_BLOCK = 6,
    CFD_OBJ_CHAR = 7,
} cfd_obj_kind_t;

CFD_INLINE uint16_t cfd_obj_to_type_bit(cfd_obj_kind_t k) {
    switch (k) {
    case CFD_OBJ_FILE:
        return CFD_TYPE_FILE;
    case CFD_OBJ_DIR:
        return CFD_TYPE_DIR;
    case CFD_OBJ_SYMLINK:
        return CFD_TYPE_SYMLINK;
    case CFD_OBJ_SOCKET:
        return CFD_TYPE_SOCKET;
    case CFD_OBJ_PIPE:
        return CFD_TYPE_PIPE;
    case CFD_OBJ_BLOCK:
        return CFD_TYPE_BLOCK;
    case CFD_OBJ_CHAR:
        return CFD_TYPE_CHAR;
    default:
        return CFD_TYPE_NONE;
    }
}

CFD_INLINE unsigned char cfd_ascii_tolower(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? (unsigned char)(c + 32) : c;
}

CFD_INLINE bool cfd_ascii_has_upper(const char *s, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c >= 'A' && c <= 'Z') {
            return true;
        }
    }
    return false;
}

// Fast 64-bit FNV-1a / Murmur-finalized hash for short path/basename strings
CFD_INLINE uint64_t cfd_hash_bytes(const char *data, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    const unsigned char *p = (const unsigned char *)data;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

CFD_INLINE uint64_t cfd_hash_bytes_ci(const char *data, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    const unsigned char *p = (const unsigned char *)data;
    for (size_t i = 0; i < len; ++i) {
        h ^= cfd_ascii_tolower(p[i]);
        h *= 0x100000001b3ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

// Page-aligned chained bump arena (per-thread or per-subsystem, zero per-object free)
typedef struct cfd_arena_block {
    struct cfd_arena_block *prev;
    size_t cap;
    size_t used;
    alignas(16) unsigned char data[];
} cfd_arena_block_t;

typedef struct {
    cfd_arena_block_t *head;
    size_t default_block_size;
} cfd_arena_t;

static inline void cfd_arena_init(cfd_arena_t *a, size_t block_size) {
    a->head = nullptr;
    a->default_block_size = block_size < 4096 ? 4096 : block_size;
}

static inline void cfd_arena_destroy(cfd_arena_t *a) {
    cfd_arena_block_t *b = a->head;
    while (b != nullptr) {
        cfd_arena_block_t *prev = b->prev;
        free(b);
        b = prev;
    }
    a->head = nullptr;
}

[[nodiscard]] static inline void *cfd_arena_alloc_aligned(cfd_arena_t *a, size_t size,
                                                          size_t align) {
    if (align < 8) {
        align = 8;
    }
    cfd_arena_block_t *b = a->head;
    size_t aligned_used = 0;
    if (b != nullptr) {
        aligned_used = (b->used + (align - 1)) & ~(align - 1);
    }
    if (b == nullptr || aligned_used + size > b->cap) {
        size_t need = size + align;
        size_t cap = a->default_block_size;
        if (need > cap) {
            cap = (need + CFD_PAGE_SIZE - 1) & ~(size_t)(CFD_PAGE_SIZE - 1);
        }
        cfd_arena_block_t *nb = (cfd_arena_block_t *)malloc(sizeof(cfd_arena_block_t) + cap);
        if (CFD_UNLIKELY(nb == nullptr)) {
            return nullptr;
        }
        nb->prev = b;
        nb->cap = cap;
        nb->used = 0;
        a->head = nb;
        b = nb;
        aligned_used = 0;
    }
    void *ptr = b->data + aligned_used;
    b->used = aligned_used + size;
    return ptr;
}

[[nodiscard]] static inline void *cfd_arena_alloc(cfd_arena_t *a, size_t size) {
    return cfd_arena_alloc_aligned(a, size, 8);
}

[[nodiscard]] static inline char *cfd_arena_strndup(cfd_arena_t *a, const char *s, size_t len) {
    char *dst = (char *)cfd_arena_alloc_aligned(a, len + 1, 1);
    if (CFD_UNLIKELY(dst == nullptr)) {
        return nullptr;
    }
    if (len > 0) {
        memcpy(dst, s, len);
    }
    dst[len] = '\0';
    return dst;
}
