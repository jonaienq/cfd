#pragma once

#include "common.h"
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>

// Lock-free Chase-Lev Work-Stealing Deque (Lé et al., PPoPP 2013 weak-memory variant)
// Safe on ARM64 (Apple Silicon) and x86-64. Cache-line padded to eliminate false sharing.

typedef struct cfd_deque_buf {
    int64_t cap; // always power of 2
    int64_t mask;
    struct cfd_deque_buf *retired_next;
    _Atomic(void *) slots[];
} cfd_deque_buf_t;

typedef struct {
    alignas(CFD_CACHE_LINE) _Atomic int64_t top;
    alignas(CFD_CACHE_LINE) _Atomic int64_t bottom;
    alignas(CFD_CACHE_LINE) _Atomic(cfd_deque_buf_t *) buf;
    cfd_deque_buf_t *retired_head;
} cfd_deque_t;

static inline cfd_deque_buf_t *cfd_deque_buf_new(int64_t cap) {
    size_t bytes = sizeof(cfd_deque_buf_t) + (size_t)cap * sizeof(_Atomic(void *));
    cfd_deque_buf_t *b = (cfd_deque_buf_t *)malloc(bytes);
    if (CFD_UNLIKELY(b == nullptr)) {
        return nullptr;
    }
    b->cap = cap;
    b->mask = cap - 1;
    b->retired_next = nullptr;
    for (int64_t i = 0; i < cap; ++i) {
        atomic_init(&b->slots[i], nullptr);
    }
    return b;
}

static inline bool cfd_deque_init(cfd_deque_t *d, int64_t initial_cap) {
    int64_t cap = 64;
    while (cap < initial_cap) {
        cap <<= 1;
    }
    cfd_deque_buf_t *b = cfd_deque_buf_new(cap);
    if (b == nullptr) {
        return false;
    }
    atomic_init(&d->top, 0);
    atomic_init(&d->bottom, 0);
    atomic_init(&d->buf, b);
    d->retired_head = nullptr;
    return true;
}

static inline void cfd_deque_destroy(cfd_deque_t *d) {
    cfd_deque_buf_t *cur = atomic_load_explicit(&d->buf, memory_order_relaxed);
    free(cur);
    cfd_deque_buf_t *r = d->retired_head;
    while (r != nullptr) {
        cfd_deque_buf_t *next = r->retired_next;
        free(r);
        r = next;
    }
    d->retired_head = nullptr;
}

static inline bool cfd_deque_push(cfd_deque_t *d, void *item) {
    int64_t b = atomic_load_explicit(&d->bottom, memory_order_relaxed);
    int64_t t = atomic_load_explicit(&d->top, memory_order_acquire);
    cfd_deque_buf_t *arr = atomic_load_explicit(&d->buf, memory_order_relaxed);

    if (CFD_UNLIKELY(b - t >= arr->cap - 1)) {
        cfd_deque_buf_t *narr = cfd_deque_buf_new(arr->cap << 1);
        if (CFD_UNLIKELY(narr == nullptr)) {
            return false;
        }
        for (int64_t i = t; i < b; ++i) {
            void *v = atomic_load_explicit(&arr->slots[i & arr->mask], memory_order_relaxed);
            atomic_store_explicit(&narr->slots[i & narr->mask], v, memory_order_relaxed);
        }
        arr->retired_next = d->retired_head;
        d->retired_head = arr;
        atomic_store_explicit(&d->buf, narr, memory_order_release);
        arr = narr;
    }

    atomic_store_explicit(&arr->slots[b & arr->mask], item, memory_order_relaxed);
    atomic_store_explicit(&d->bottom, b + 1, memory_order_release);
    return true;
}

static inline void *cfd_deque_pop(cfd_deque_t *d) {
    int64_t b = atomic_load_explicit(&d->bottom, memory_order_relaxed) - 1;
    cfd_deque_buf_t *arr = atomic_load_explicit(&d->buf, memory_order_relaxed);
    atomic_store_explicit(&d->bottom, b, memory_order_relaxed);
    atomic_thread_fence(memory_order_seq_cst);
    int64_t t = atomic_load_explicit(&d->top, memory_order_relaxed);

    void *item = nullptr;
    if (t <= b) {
        item = atomic_load_explicit(&arr->slots[b & arr->mask], memory_order_relaxed);
        if (t == b) {
            int64_t expected = t;
            if (!atomic_compare_exchange_strong_explicit(
                    &d->top, &expected, t + 1, memory_order_seq_cst, memory_order_relaxed)) {
                item = nullptr;
            }
            atomic_store_explicit(&d->bottom, b + 1, memory_order_relaxed);
        }
    } else {
        atomic_store_explicit(&d->bottom, b + 1, memory_order_relaxed);
    }
    return item;
}

typedef enum : uint8_t {
    CFD_STEAL_EMPTY = 0,
    CFD_STEAL_OK = 1,
    CFD_STEAL_ABORT = 2,
} cfd_steal_res_t;

static inline cfd_steal_res_t cfd_deque_steal(cfd_deque_t *d, void **out_item) {
    int64_t t = atomic_load_explicit(&d->top, memory_order_acquire);
    atomic_thread_fence(memory_order_seq_cst);
    int64_t b = atomic_load_explicit(&d->bottom, memory_order_acquire);

    if (t < b) {
        cfd_deque_buf_t *arr = atomic_load_explicit(&d->buf, memory_order_acquire);
        void *item = atomic_load_explicit(&arr->slots[t & arr->mask], memory_order_relaxed);
        int64_t expected = t;
        if (!atomic_compare_exchange_strong_explicit(
                &d->top, &expected, t + 1, memory_order_seq_cst, memory_order_relaxed)) {
            return CFD_STEAL_ABORT;
        }
        *out_item = item;
        return CFD_STEAL_OK;
    }
    return CFD_STEAL_EMPTY;
}
