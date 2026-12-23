#include "simd.h"
#include <stdio.h>

// Pure expression lowercase helper: avoids GCC's `always_inline` target-option mismatch
// when expanded inside __attribute__((target("avx2" / "avx512f,avx512bw"))) functions.
#define CFD_SIMD_TOLOWER_U8(c)                                                                  \
    ((unsigned char)(((unsigned char)(c) >= 'A' && (unsigned char)(c) <= 'Z')                   \
                         ? ((unsigned char)(c) + 32u)                                           \
                         : (unsigned char)(c)))

/* ============================================================================
 * Multi-Architecture SIMD Primitives
 *   - x86-64: AVX-512BW (64B) / AVX2 (32B) / SSE2 (16B)
 *             Compile-time direct calls when built with -march=native,
 *             portable one-time runtime CPU dispatch (glibc + static musl safe)
 *             when built with -DCFD_NATIVE_ARCH=OFF.
 *   - ARM64:  SVE2 (predicated, zero scalar tail) via compile-time direct calls
 *             when __ARM_FEATURE_SVE2, one-time startup runtime dispatch via
 *             getauxval(AT_HWCAP2) & HWCAP2_SVE2 on portable Linux aarch64 builds,
 *             and NEON (16B) everywhere else (Apple Silicon, Graviton 2/3, etc.).
 *   - RISC-V: RVV 1.0 (<riscv_vector.h>) predicated byte search.
 *   - Other:  Portable scalar C23 fallback.
 * ============================================================================ */

#if defined(__x86_64__)
#include <immintrin.h>

#if defined(__AVX512BW__)
#define CFD_X86_COMPILE_AVX512 1
#define CFD_X86_COMPILE_AVX2 0
#define CFD_X86_RUNTIME_DISPATCH 0
#define CFD_TARGET_AVX512
#elif defined(__AVX2__)
#define CFD_X86_COMPILE_AVX512 0
#define CFD_X86_COMPILE_AVX2 1
#define CFD_X86_RUNTIME_DISPATCH 0
#define CFD_TARGET_AVX2
#else
#define CFD_X86_COMPILE_AVX512 0
#define CFD_X86_COMPILE_AVX2 0
#define CFD_X86_RUNTIME_DISPATCH 1
#define CFD_TARGET_AVX512 __attribute__((target("avx512f,avx512bw")))
#define CFD_TARGET_AVX2 __attribute__((target("avx2")))
#include <pthread.h>
#if !defined(CFD_X86_USE_BUILTIN_CPU)
#if defined(__has_builtin)
#if __has_builtin(__builtin_cpu_supports)
#define CFD_X86_USE_BUILTIN_CPU 1
#else
#define CFD_X86_USE_BUILTIN_CPU 0
#endif
#elif defined(__GNUC__)
#define CFD_X86_USE_BUILTIN_CPU 1
#else
#define CFD_X86_USE_BUILTIN_CPU 0
#endif
#endif
#if !CFD_X86_USE_BUILTIN_CPU
#include <cpuid.h>
#endif
#endif

// Exact branchless ASCII tolower for ALL 256 byte values (0x00..0xFF):
//   is_upper = ((uint8_t)(c - 'A') < 26)
//   In signed 8-bit arithmetic: signed(c - ('A' + 128)) < (-128 + 26)
//   Note: ('A' - 128) == -63 (0xC1 == 'A' + 128 mod 256), (-128 + 26) == -102.
//   Zero corruption of '_', '\x7f', '@', '[', '{', or high-bit bytes (0x80..0xFF).
#define CFD_SSE2_TOLOWER(v)                                                                     \
    _mm_or_si128(                                                                               \
        (v),                                                                                    \
        _mm_and_si128(                                                                          \
            _mm_cmpgt_epi8(_mm_set1_epi8((char)(-128 + 26)),                                    \
                           _mm_sub_epi8((v), _mm_set1_epi8((char)('A' - 128)))),                \
            _mm_set1_epi8(0x20)))

#define CFD_AVX2_TOLOWER(v)                                                                     \
    _mm256_or_si256(                                                                            \
        (v),                                                                                    \
        _mm256_and_si256(                                                                       \
            _mm256_cmpgt_epi8(_mm256_set1_epi8((char)(-128 + 26)),                              \
                              _mm256_sub_epi8((v), _mm256_set1_epi8((char)('A' - 128)))),       \
            _mm256_set1_epi8(0x20)))

/* ----------------------------------------------------------------------------
 * x86-64 AVX-512BW (64 B/cycle, with 32B AVX2 + 16B SSE2 + scalar tails)
 * ---------------------------------------------------------------------------- */
#if CFD_X86_COMPILE_AVX512 || CFD_X86_RUNTIME_DISPATCH

static inline CFD_TARGET_AVX512 __m512i avx512_ascii_tolower(__m512i v) {
    __mmask64 ge_a = _mm512_cmpge_epu8_mask(v, _mm512_set1_epi8('A'));
    __mmask64 le_z = _mm512_cmple_epu8_mask(v, _mm512_set1_epi8('Z'));
    __mmask64 is_upper = (__mmask64)(ge_a & le_z);
    return _mm512_mask_add_epi8(v, is_upper, v, _mm512_set1_epi8(0x20));
}

static CFD_TARGET_AVX512 bool simd_eq_ci_avx512(const char *a, const char *b_lower, size_t len) {
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        __m512i va = avx512_ascii_tolower(_mm512_loadu_si512((const void *)(a + i)));
        __m512i vb = _mm512_loadu_si512((const void *)(b_lower + i));
        if (_mm512_cmpeq_epi8_mask(va, vb) != UINT64_MAX) {
            return false;
        }
    }
    if (i + 32 <= len) {
        __m256i raw = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
        __m256i va = CFD_AVX2_TOLOWER(raw);
        __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b_lower + i));
        if ((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)) != 0xFFFFFFFFu) {
            return false;
        }
        i += 32;
    }
    if (i + 16 <= len) {
        __m128i raw = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
        __m128i va = CFD_SSE2_TOLOWER(raw);
        __m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(b_lower + i));
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) != 0xFFFF) {
            return false;
        }
        i += 16;
    }
    for (; i < len; ++i) {
        if (CFD_SIMD_TOLOWER_U8(a[i]) != (unsigned char)b_lower[i]) {
            return false;
        }
    }
    return true;
}

static CFD_TARGET_AVX512 const char *simd_memrchr_avx512(const char *buf, size_t len,
                                                         unsigned char target) {
    if (len == 0) {
        return nullptr;
    }
    const unsigned char *p = (const unsigned char *)buf;
    size_t i = len;
    if (i >= 64) {
        __m512i tv = _mm512_set1_epi8((char)target);
        while (i >= 64) {
            i -= 64;
            __m512i chunk = _mm512_loadu_si512((const void *)(p + i));
            uint64_t mask = (uint64_t)_mm512_cmpeq_epi8_mask(chunk, tv);
            if (mask != 0) {
                int hi_bit = 63 - __builtin_clzll((unsigned long long)mask);
                return (const char *)(p + i + (size_t)hi_bit);
            }
        }
    }
    if (i >= 32) {
        i -= 32;
        __m256i tv = _mm256_set1_epi8((char)target);
        __m256i chunk = _mm256_loadu_si256((const __m256i *)(const void *)(p + i));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, tv));
        if (mask != 0) {
            int hi_bit = 31 - __builtin_clz(mask);
            return (const char *)(p + i + (size_t)hi_bit);
        }
    }
    if (i >= 16) {
        i -= 16;
        __m128i tv = _mm_set1_epi8((char)target);
        __m128i chunk = _mm_loadu_si128((const __m128i *)(const void *)(p + i));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(chunk, tv));
        if (mask != 0) {
            int hi_bit = 31 - __builtin_clz(mask);
            return (const char *)(p + i + (size_t)hi_bit);
        }
    }
    while (i > 0) {
        --i;
        if (p[i] == target) {
            return (const char *)(p + i);
        }
    }
    return nullptr;
}

static CFD_TARGET_AVX512 const char *simd_find_exact_avx512(const char *hay, size_t hlen,
                                                            const char *needle, size_t nlen) {
    if (nlen == 0) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }
    if (nlen == 1) {
        return (const char *)memchr(hay, (unsigned char)needle[0], hlen);
    }

    const unsigned char first = (unsigned char)needle[0];
    const unsigned char last = (unsigned char)needle[nlen - 1];
    const size_t limit = hlen - nlen + 1;
    size_t i = 0;

    if (limit >= 64) {
        __m512i vfirst = _mm512_set1_epi8((char)first);
        __m512i vlast = _mm512_set1_epi8((char)last);
        for (; i + 64 <= limit; i += 64) {
            __m512i b0 = _mm512_loadu_si512((const void *)(hay + i));
            __m512i b1 = _mm512_loadu_si512((const void *)(hay + i + nlen - 1));
            __mmask64 m0 = _mm512_cmpeq_epi8_mask(b0, vfirst);
            __mmask64 m1 = _mm512_cmpeq_epi8_mask(b1, vlast);
            uint64_t mask = (uint64_t)(m0 & m1);
            while (CFD_UNLIKELY(mask != 0)) {
                int bit = __builtin_ctzll((unsigned long long)mask);
                const char *cand = hay + i + (size_t)bit;
                if (nlen == 2 || memcmp(cand + 1, needle + 1, nlen - 2) == 0) {
                    return cand;
                }
                mask &= mask - 1;
            }
        }
    }
    if (i + 32 <= limit) {
        __m256i vfirst = _mm256_set1_epi8((char)first);
        __m256i vlast = _mm256_set1_epi8((char)last);
        __m256i b0 = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i));
        __m256i b1 = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i + nlen - 1));
        __m256i eq =
            _mm256_and_si256(_mm256_cmpeq_epi8(b0, vfirst), _mm256_cmpeq_epi8(b1, vlast));
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(eq);
        while (CFD_UNLIKELY(mask != 0)) {
            int bit = __builtin_ctz(mask);
            const char *cand = hay + i + (size_t)bit;
            if (nlen == 2 || memcmp(cand + 1, needle + 1, nlen - 2) == 0) {
                return cand;
            }
            mask &= mask - 1;
        }
        i += 32;
    }
    if (i + 16 <= limit) {
        __m128i vfirst = _mm_set1_epi8((char)first);
        __m128i vlast = _mm_set1_epi8((char)last);
        __m128i b0 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i));
        __m128i b1 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i + nlen - 1));
        __m128i eq = _mm_and_si128(_mm_cmpeq_epi8(b0, vfirst), _mm_cmpeq_epi8(b1, vlast));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(eq);
        while (CFD_UNLIKELY(mask != 0)) {
            int bit = __builtin_ctz(mask);
            const char *cand = hay + i + (size_t)bit;
            if (nlen == 2 || memcmp(cand + 1, needle + 1, nlen - 2) == 0) {
                return cand;
            }
            mask &= mask - 1;
        }
        i += 16;
    }
    for (; i < limit; ++i) {
        if ((unsigned char)hay[i] == first && (unsigned char)hay[i + nlen - 1] == last) {
            if (nlen == 2 || memcmp(hay + i + 1, needle + 1, nlen - 2) == 0) {
                return hay + i;
            }
        }
    }
    return nullptr;
}

static CFD_TARGET_AVX512 const char *simd_find_ci_avx512(const char *hay, size_t hlen,
                                                         const char *needle_lower, size_t nlen) {
    if (nlen == 0) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }

    const unsigned char first = (unsigned char)needle_lower[0];
    const unsigned char last = (unsigned char)needle_lower[nlen - 1];
    const size_t limit = hlen - nlen + 1;
    size_t i = 0;

    if (limit >= 64) {
        __m512i vfirst = _mm512_set1_epi8((char)first);
        __m512i vlast = _mm512_set1_epi8((char)last);
        for (; i + 64 <= limit; i += 64) {
            __m512i b0 = avx512_ascii_tolower(_mm512_loadu_si512((const void *)(hay + i)));
            uint64_t mask = (uint64_t)_mm512_cmpeq_epi8_mask(b0, vfirst);
            if (CFD_UNLIKELY(mask != 0)) {
                if (nlen > 1) {
                    __m512i b1 = avx512_ascii_tolower(
                        _mm512_loadu_si512((const void *)(hay + i + nlen - 1)));
                    mask &= (uint64_t)_mm512_cmpeq_epi8_mask(b1, vlast);
                }
                while (mask != 0) {
                    int bit = __builtin_ctzll((unsigned long long)mask);
                    const char *cand = hay + i + (size_t)bit;
                    if (nlen <= 2 || simd_eq_ci_avx512(cand + 1, needle_lower + 1, nlen - 2)) {
                        return cand;
                    }
                    mask &= mask - 1;
                }
            }
        }
    }
    if (i + 32 <= limit) {
        __m256i vfirst = _mm256_set1_epi8((char)first);
        __m256i vlast = _mm256_set1_epi8((char)last);
        __m256i raw0 = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i));
        __m256i b0 = CFD_AVX2_TOLOWER(raw0);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(b0, vfirst));
        if (CFD_UNLIKELY(mask != 0)) {
            if (nlen > 1) {
                __m256i raw1 =
                    _mm256_loadu_si256((const __m256i *)(const void *)(hay + i + nlen - 1));
                __m256i b1 = CFD_AVX2_TOLOWER(raw1);
                mask &= (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(b1, vlast));
            }
            while (mask != 0) {
                int bit = __builtin_ctz(mask);
                const char *cand = hay + i + (size_t)bit;
                if (nlen <= 2 || simd_eq_ci_avx512(cand + 1, needle_lower + 1, nlen - 2)) {
                    return cand;
                }
                mask &= mask - 1;
            }
        }
        i += 32;
    }
    if (i + 16 <= limit) {
        __m128i vfirst = _mm_set1_epi8((char)first);
        __m128i vlast = _mm_set1_epi8((char)last);
        __m128i raw0 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i));
        __m128i b0 = CFD_SSE2_TOLOWER(raw0);
        uint32_t mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(b0, vfirst));
        if (CFD_UNLIKELY(mask != 0)) {
            if (nlen > 1) {
                __m128i raw1 =
                    _mm_loadu_si128((const __m128i *)(const void *)(hay + i + nlen - 1));
                __m128i b1 = CFD_SSE2_TOLOWER(raw1);
                mask &= (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(b1, vlast));
            }
            while (mask != 0) {
                int bit = __builtin_ctz(mask);
                const char *cand = hay + i + (size_t)bit;
                if (nlen <= 2 || simd_eq_ci_avx512(cand + 1, needle_lower + 1, nlen - 2)) {
                    return cand;
                }
                mask &= mask - 1;
            }
        }
        i += 16;
    }
    for (; i < limit; ++i) {
        if (CFD_SIMD_TOLOWER_U8(hay[i]) == first &&
            (nlen == 1 || CFD_SIMD_TOLOWER_U8(hay[i + nlen - 1]) == last)) {
            if (nlen <= 2 || simd_eq_ci_avx512(hay + i + 1, needle_lower + 1, nlen - 2)) {
                return hay + i;
            }
        }
    }
    return nullptr;
}

#endif /* CFD_X86_COMPILE_AVX512 || CFD_X86_RUNTIME_DISPATCH */

/* ----------------------------------------------------------------------------
 * x86-64 AVX2 (32 B/cycle, with 16B SSE2 + scalar tails)
 * ---------------------------------------------------------------------------- */
#if CFD_X86_COMPILE_AVX2 || CFD_X86_RUNTIME_DISPATCH

static CFD_TARGET_AVX2 bool simd_eq_ci_avx2(const char *a, const char *b_lower, size_t len) {
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        __m256i raw = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
        __m256i va = CFD_AVX2_TOLOWER(raw);
        __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b_lower + i));
        if ((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)) != 0xFFFFFFFFu) {
            return false;
        }
    }
    if (i + 16 <= len) {
        __m128i raw = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
        __m128i va = CFD_SSE2_TOLOWER(raw);
        __m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(b_lower + i));
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) != 0xFFFF) {
            return false;
        }
        i += 16;
    }
    for (; i < len; ++i) {
        if (CFD_SIMD_TOLOWER_U8(a[i]) != (unsigned char)b_lower[i]) {
            return false;
        }
    }
    return true;
}

static CFD_TARGET_AVX2 const char *simd_memrchr_avx2(const char *buf, size_t len,
                                                     unsigned char target) {
    if (len == 0) {
        return nullptr;
    }
    const unsigned char *p = (const unsigned char *)buf;
    size_t i = len;
    if (i >= 32) {
        __m256i tv = _mm256_set1_epi8((char)target);
        while (i >= 32) {
            i -= 32;
            __m256i chunk = _mm256_loadu_si256((const __m256i *)(const void *)(p + i));
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, tv));
            if (mask != 0) {
                int hi_bit = 31 - __builtin_clz(mask);
                return (const char *)(p + i + (size_t)hi_bit);
            }
        }
    }
    if (i >= 16) {
        i -= 16;
        __m128i tv = _mm_set1_epi8((char)target);
        __m128i chunk = _mm_loadu_si128((const __m128i *)(const void *)(p + i));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(chunk, tv));
        if (mask != 0) {
            int hi_bit = 31 - __builtin_clz(mask);
            return (const char *)(p + i + (size_t)hi_bit);
        }
    }
    while (i > 0) {
        --i;
        if (p[i] == target) {
            return (const char *)(p + i);
        }
    }
    return nullptr;
}

static CFD_TARGET_AVX2 const char *simd_find_exact_avx2(const char *hay, size_t hlen,
                                                        const char *needle, size_t nlen) {
    if (nlen == 0) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }
    if (nlen == 1) {
        return (const char *)memchr(hay, (unsigned char)needle[0], hlen);
    }

    const unsigned char first = (unsigned char)needle[0];
    const unsigned char last = (unsigned char)needle[nlen - 1];
    const size_t limit = hlen - nlen + 1;
    size_t i = 0;

    if (limit >= 32) {
        __m256i vfirst = _mm256_set1_epi8((char)first);
        __m256i vlast = _mm256_set1_epi8((char)last);
        for (; i + 32 <= limit; i += 32) {
            __m256i b0 = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i));
            __m256i b1 = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i + nlen - 1));
            __m256i eq =
                _mm256_and_si256(_mm256_cmpeq_epi8(b0, vfirst), _mm256_cmpeq_epi8(b1, vlast));
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(eq);
            while (CFD_UNLIKELY(mask != 0)) {
                int bit = __builtin_ctz(mask);
                const char *cand = hay + i + (size_t)bit;
                if (nlen == 2 || memcmp(cand + 1, needle + 1, nlen - 2) == 0) {
                    return cand;
                }
                mask &= mask - 1;
            }
        }
    }
    if (i + 16 <= limit) {
        __m128i vfirst = _mm_set1_epi8((char)first);
        __m128i vlast = _mm_set1_epi8((char)last);
        __m128i b0 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i));
        __m128i b1 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i + nlen - 1));
        __m128i eq = _mm_and_si128(_mm_cmpeq_epi8(b0, vfirst), _mm_cmpeq_epi8(b1, vlast));
        uint32_t mask = (uint32_t)_mm_movemask_epi8(eq);
        while (CFD_UNLIKELY(mask != 0)) {
            int bit = __builtin_ctz(mask);
            const char *cand = hay + i + (size_t)bit;
            if (nlen == 2 || memcmp(cand + 1, needle + 1, nlen - 2) == 0) {
                return cand;
            }
            mask &= mask - 1;
        }
        i += 16;
    }
    for (; i < limit; ++i) {
        if ((unsigned char)hay[i] == first && (unsigned char)hay[i + nlen - 1] == last) {
            if (nlen == 2 || memcmp(hay + i + 1, needle + 1, nlen - 2) == 0) {
                return hay + i;
            }
        }
    }
    return nullptr;
}

static CFD_TARGET_AVX2 const char *simd_find_ci_avx2(const char *hay, size_t hlen,
                                                     const char *needle_lower, size_t nlen) {
    if (nlen == 0) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }

    const unsigned char first = (unsigned char)needle_lower[0];
    const unsigned char last = (unsigned char)needle_lower[nlen - 1];
    const size_t limit = hlen - nlen + 1;
    size_t i = 0;

    if (limit >= 32) {
        __m256i vfirst = _mm256_set1_epi8((char)first);
        __m256i vlast = _mm256_set1_epi8((char)last);
        for (; i + 32 <= limit; i += 32) {
            __m256i raw0 = _mm256_loadu_si256((const __m256i *)(const void *)(hay + i));
            __m256i b0 = CFD_AVX2_TOLOWER(raw0);
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(b0, vfirst));
            if (CFD_UNLIKELY(mask != 0)) {
                if (nlen > 1) {
                    __m256i raw1 =
                        _mm256_loadu_si256((const __m256i *)(const void *)(hay + i + nlen - 1));
                    __m256i b1 = CFD_AVX2_TOLOWER(raw1);
                    mask &= (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(b1, vlast));
                }
                while (mask != 0) {
                    int bit = __builtin_ctz(mask);
                    const char *cand = hay + i + (size_t)bit;
                    if (nlen <= 2 || simd_eq_ci_avx2(cand + 1, needle_lower + 1, nlen - 2)) {
                        return cand;
                    }
                    mask &= mask - 1;
                }
            }
        }
    }
    if (i + 16 <= limit) {
        __m128i vfirst = _mm_set1_epi8((char)first);
        __m128i vlast = _mm_set1_epi8((char)last);
        __m128i raw0 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i));
        __m128i b0 = CFD_SSE2_TOLOWER(raw0);
        uint32_t mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(b0, vfirst));
        if (CFD_UNLIKELY(mask != 0)) {
            if (nlen > 1) {
                __m128i raw1 =
                    _mm_loadu_si128((const __m128i *)(const void *)(hay + i + nlen - 1));
                __m128i b1 = CFD_SSE2_TOLOWER(raw1);
                mask &= (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(b1, vlast));
            }
            while (mask != 0) {
                int bit = __builtin_ctz(mask);
                const char *cand = hay + i + (size_t)bit;
                if (nlen <= 2 || simd_eq_ci_avx2(cand + 1, needle_lower + 1, nlen - 2)) {
                    return cand;
                }
                mask &= mask - 1;
            }
        }
        i += 16;
    }
    for (; i < limit; ++i) {
        if (CFD_SIMD_TOLOWER_U8(hay[i]) == first &&
            (nlen == 1 || CFD_SIMD_TOLOWER_U8(hay[i + nlen - 1]) == last)) {
            if (nlen <= 2 || simd_eq_ci_avx2(hay + i + 1, needle_lower + 1, nlen - 2)) {
                return hay + i;
            }
        }
    }
    return nullptr;
}

#endif /* CFD_X86_COMPILE_AVX2 || CFD_X86_RUNTIME_DISPATCH */

/* ----------------------------------------------------------------------------
 * x86-64 SSE2 baseline (16 B/cycle, guaranteed on every x86-64 CPU)
 * ---------------------------------------------------------------------------- */
#if CFD_X86_RUNTIME_DISPATCH

static bool simd_eq_ci_sse2(const char *a, const char *b_lower, size_t len) {
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        __m128i raw = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
        __m128i va = CFD_SSE2_TOLOWER(raw);
        __m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(b_lower + i));
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) != 0xFFFF) {
            return false;
        }
    }
    for (; i < len; ++i) {
        if (CFD_SIMD_TOLOWER_U8(a[i]) != (unsigned char)b_lower[i]) {
            return false;
        }
    }
    return true;
}

static const char *simd_memrchr_sse2(const char *buf, size_t len, unsigned char target) {
    if (len == 0) {
        return nullptr;
    }
    const unsigned char *p = (const unsigned char *)buf;
    size_t i = len;
    if (i >= 16) {
        __m128i tv = _mm_set1_epi8((char)target);
        while (i >= 16) {
            i -= 16;
            __m128i chunk = _mm_loadu_si128((const __m128i *)(const void *)(p + i));
            uint32_t mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(chunk, tv));
            if (mask != 0) {
                int hi_bit = 31 - __builtin_clz(mask);
                return (const char *)(p + i + (size_t)hi_bit);
            }
        }
    }
    while (i > 0) {
        --i;
        if (p[i] == target) {
            return (const char *)(p + i);
        }
    }
    return nullptr;
}

static const char *simd_find_exact_sse2(const char *hay, size_t hlen, const char *needle,
                                        size_t nlen) {
    if (nlen == 0) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }
    if (nlen == 1) {
        return (const char *)memchr(hay, (unsigned char)needle[0], hlen);
    }

    const unsigned char first = (unsigned char)needle[0];
    const unsigned char last = (unsigned char)needle[nlen - 1];
    const size_t limit = hlen - nlen + 1;
    size_t i = 0;

    if (limit >= 16) {
        __m128i vfirst = _mm_set1_epi8((char)first);
        __m128i vlast = _mm_set1_epi8((char)last);
        for (; i + 16 <= limit; i += 16) {
            __m128i b0 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i));
            __m128i b1 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i + nlen - 1));
            __m128i eq = _mm_and_si128(_mm_cmpeq_epi8(b0, vfirst), _mm_cmpeq_epi8(b1, vlast));
            uint32_t mask = (uint32_t)_mm_movemask_epi8(eq);
            while (CFD_UNLIKELY(mask != 0)) {
                int bit = __builtin_ctz(mask);
                const char *cand = hay + i + (size_t)bit;
                if (nlen == 2 || memcmp(cand + 1, needle + 1, nlen - 2) == 0) {
                    return cand;
                }
                mask &= mask - 1;
            }
        }
    }
    for (; i < limit; ++i) {
        if ((unsigned char)hay[i] == first && (unsigned char)hay[i + nlen - 1] == last) {
            if (nlen == 2 || memcmp(hay + i + 1, needle + 1, nlen - 2) == 0) {
                return hay + i;
            }
        }
    }
    return nullptr;
}

static const char *simd_find_ci_sse2(const char *hay, size_t hlen, const char *needle_lower,
                                     size_t nlen) {
    if (nlen == 0) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }

    const unsigned char first = (unsigned char)needle_lower[0];
    const unsigned char last = (unsigned char)needle_lower[nlen - 1];
    const size_t limit = hlen - nlen + 1;
    size_t i = 0;

    if (limit >= 16) {
        __m128i vfirst = _mm_set1_epi8((char)first);
        __m128i vlast = _mm_set1_epi8((char)last);
        for (; i + 16 <= limit; i += 16) {
            __m128i raw0 = _mm_loadu_si128((const __m128i *)(const void *)(hay + i));
            __m128i b0 = CFD_SSE2_TOLOWER(raw0);
            uint32_t mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(b0, vfirst));
            if (CFD_UNLIKELY(mask != 0)) {
                if (nlen > 1) {
                    __m128i raw1 =
                        _mm_loadu_si128((const __m128i *)(const void *)(hay + i + nlen - 1));
                    __m128i b1 = CFD_SSE2_TOLOWER(raw1);
                    mask &= (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(b1, vlast));
                }
                while (mask != 0) {
                    int bit = __builtin_ctz(mask);
                    const char *cand = hay + i + (size_t)bit;
                    if (nlen <= 2 || simd_eq_ci_sse2(cand + 1, needle_lower + 1, nlen - 2)) {
                        return cand;
                    }
                    mask &= mask - 1;
                }
            }
        }
    }
    for (; i < limit; ++i) {
        if (CFD_SIMD_TOLOWER_U8(hay[i]) == first &&
            (nlen == 1 || CFD_SIMD_TOLOWER_U8(hay[i + nlen - 1]) == last)) {
            if (nlen <= 2 || simd_eq_ci_sse2(hay + i + 1, needle_lower + 1, nlen - 2)) {
                return hay + i;
            }
        }
    }
    return nullptr;
}

typedef struct {
    bool (*eq_ci)(const char *, const char *, size_t);
    const char *(*memrchr_fn)(const char *, size_t, unsigned char);
    const char *(*find_exact)(const char *, size_t, const char *, size_t);
    const char *(*find_ci)(const char *, size_t, const char *, size_t);
} cfd_x86_simd_dispatch_t;

static cfd_x86_simd_dispatch_t g_simd_dispatch = {
    .eq_ci = simd_eq_ci_sse2,
    .memrchr_fn = simd_memrchr_sse2,
    .find_exact = simd_find_exact_sse2,
    .find_ci = simd_find_ci_sse2,
};
static pthread_once_t g_simd_once = PTHREAD_ONCE_INIT;
static _Atomic bool g_simd_ready = false;

#if !CFD_X86_USE_BUILTIN_CPU
static uint64_t x86_xgetbv0(void) {
    uint32_t eax = 0;
    uint32_t edx = 0;
    __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0u));
    return ((uint64_t)edx << 32) | eax;
}
#endif

static void simd_dispatch_init(void) {
    bool has_avx512bw = false;
    bool has_avx2 = false;

#if CFD_X86_USE_BUILTIN_CPU
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    has_avx512bw = __builtin_cpu_supports("avx512bw") != 0;
    has_avx2 = __builtin_cpu_supports("avx2") != 0;
#else
    unsigned int max_leaf = __get_cpuid_max(0, nullptr);
    if (max_leaf >= 7) {
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        __cpuid_count(1, 0, eax, ebx, ecx, edx);
        bool has_osxsave = (ecx & (1u << 27)) != 0;
        bool has_avx = (ecx & (1u << 28)) != 0;
        if (has_osxsave && has_avx) {
            uint64_t xcr0 = x86_xgetbv0();
            bool os_avx = (xcr0 & 0x6ULL) == 0x6ULL;
            bool os_avx512 = (xcr0 & 0xE6ULL) == 0xE6ULL;
            __cpuid_count(7, 0, eax, ebx, ecx, edx);
            has_avx2 = os_avx && ((ebx & (1u << 5)) != 0);
            has_avx512bw =
                os_avx512 && ((ebx & (1u << 16)) != 0) && ((ebx & (1u << 30)) != 0);
        }
    }
#endif

    if (has_avx512bw) {
        g_simd_dispatch.eq_ci = simd_eq_ci_avx512;
        g_simd_dispatch.memrchr_fn = simd_memrchr_avx512;
        g_simd_dispatch.find_exact = simd_find_exact_avx512;
        g_simd_dispatch.find_ci = simd_find_ci_avx512;
    } else if (has_avx2) {
        g_simd_dispatch.eq_ci = simd_eq_ci_avx2;
        g_simd_dispatch.memrchr_fn = simd_memrchr_avx2;
        g_simd_dispatch.find_exact = simd_find_exact_avx2;
        g_simd_dispatch.find_ci = simd_find_ci_avx2;
    }
    atomic_store_explicit(&g_simd_ready, true, memory_order_release);
}

static __attribute__((constructor)) void simd_dispatch_ctor(void) {
    pthread_once(&g_simd_once, simd_dispatch_init);
}

CFD_INLINE void simd_dispatch_ensure(void) {
    if (CFD_UNLIKELY(!atomic_load_explicit(&g_simd_ready, memory_order_acquire))) {
        pthread_once(&g_simd_once, simd_dispatch_init);
    }
}

bool cfd_simd_eq_ci(const char *a, const char *b_lower, size_t len) {
    simd_dispatch_ensure();
    return g_simd_dispatch.eq_ci(a, b_lower, len);
}

const char *cfd_simd_memrchr(const char *buf, size_t len, unsigned char target) {
    simd_dispatch_ensure();
    return g_simd_dispatch.memrchr_fn(buf, len, target);
}

const char *cfd_simd_find_exact(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    simd_dispatch_ensure();
    return g_simd_dispatch.find_exact(hay, hlen, needle, nlen);
}

const char *cfd_simd_find_ci(const char *hay, size_t hlen, const char *needle_lower, size_t nlen) {
    simd_dispatch_ensure();
    return g_simd_dispatch.find_ci(hay, hlen, needle_lower, nlen);
}

#elif CFD_X86_COMPILE_AVX512

bool cfd_simd_eq_ci(const char *a, const char *b_lower, size_t len) {
    return simd_eq_ci_avx512(a, b_lower, len);
}

const char *cfd_simd_memrchr(const char *buf, size_t len, unsigned char target) {
    return simd_memrchr_avx512(buf, len, target);
}

const char *cfd_simd_find_exact(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    return simd_find_exact_avx512(hay, hlen, needle, nlen);
}

const char *cfd_simd_find_ci(const char *hay, size_t hlen, const char *needle_lower, size_t nlen) {
    return simd_find_ci_avx512(hay, hlen, needle_lower, nlen);
}

#else /* CFD_X86_COMPILE_AVX2 */

bool cfd_simd_eq_ci(const char *a, const char *b_lower, size_t len) {
    return simd_eq_ci_avx2(a, b_lower, len);
}

const char *cfd_simd_memrchr(const char *buf, size_t len, unsigned char target) {
    return simd_memrchr_avx2(buf, len, target);
}

const char *cfd_simd_find_exact(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    return simd_find_exact_avx2(hay, hlen, needle, nlen);
}

const char *cfd_simd_find_ci(const char *hay, size_t hlen, const char *needle_lower, size_t nlen) {
    return simd_find_ci_avx2(hay, hlen, needle_lower, nlen);
}

#endif

/* ============================================================================
 * ARM64 SVE2 (predicated, zero scalar tail) & ARM64 / ARM NEON (16 B/cycle)
 *   - Compile-time SVE2 direct calls when built with -march=armv9-a / +sve2.
 *   - Portable Linux aarch64: compile both SVE2 (via target("+sve2")) and NEON,
 *     dispatching once at startup via getauxval(AT_HWCAP2) & HWCAP2_SVE2.
 *   - Apple Silicon / non-Linux / older toolchains: direct NEON calls.
 * ============================================================================ */
#elif defined(__aarch64__) || defined(__ARM_NEON)

#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE2)
#define CFD_ARM64_COMPILE_SVE2 1
#define CFD_ARM64_SVE2_RUNTIME_DISPATCH 0
#define CFD_TARGET_SVE2
#elif defined(__aarch64__) && defined(__linux__) && !defined(__ARM_FEATURE_SVE2) &&                \
    defined(__AARCH64EL__) && defined(__has_include) && defined(__has_attribute) &&                \
    ((defined(__clang__) && (__clang_major__ >= 16)) ||                                            \
     (defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14)))
#if __has_attribute(target) && __has_include(<arm_sve.h>) && __has_include(<sys/auxv.h>)
#define CFD_ARM64_COMPILE_SVE2 0
#define CFD_ARM64_SVE2_RUNTIME_DISPATCH 1
#define CFD_TARGET_SVE2 __attribute__((target("+sve2")))
#else
#define CFD_ARM64_COMPILE_SVE2 0
#define CFD_ARM64_SVE2_RUNTIME_DISPATCH 0
#endif
#else
#define CFD_ARM64_COMPILE_SVE2 0
#define CFD_ARM64_SVE2_RUNTIME_DISPATCH 0
#endif

/* ----------------------------------------------------------------------------
 * ARM64 SVE2 kernels (predicated, zero scalar tail)
 * ---------------------------------------------------------------------------- */
#if CFD_ARM64_COMPILE_SVE2 || CFD_ARM64_SVE2_RUNTIME_DISPATCH
#include <arm_sve.h>

static inline CFD_TARGET_SVE2 svuint8_t sve2_ascii_tolower(svbool_t pg, svuint8_t v) {
    svbool_t ge_a = svcmpge_n_u8(pg, v, (uint8_t)'A');
    svbool_t is_upper = svcmple_n_u8(ge_a, v, (uint8_t)'Z');
    return svadd_n_u8_m(is_upper, v, 0x20u);
}

static CFD_TARGET_SVE2 bool simd_eq_ci_sve2(const char *a, const char *b_lower, size_t len) {
    const uint64_t vl = svcntb();
    for (uint64_t i = 0; i < (uint64_t)len; i += vl) {
        svbool_t pg = svwhilelt_b8_u64(i, (uint64_t)len);
        svuint8_t va = sve2_ascii_tolower(pg, svld1_u8(pg, (const uint8_t *)(a + i)));
        svuint8_t vb = svld1_u8(pg, (const uint8_t *)(b_lower + i));
        svbool_t neq = svcmpne_u8(pg, va, vb);
        if (svptest_any(pg, neq)) {
            return false;
        }
    }
    return true;
}

static CFD_TARGET_SVE2 const char *simd_memrchr_sve2(const char *buf, size_t len,
                                                     unsigned char target) {
    if (len == 0) {
        return nullptr;
    }
    const unsigned char *p = (const unsigned char *)buf;
    const uint64_t vl = svcntb();
    uint64_t i = (uint64_t)len;
    while (i > 0) {
        uint64_t step = (i >= vl) ? vl : i;
        i -= step;
        svbool_t pg = svwhilelt_b8_u64((uint64_t)0, step);
        svuint8_t chunk = svld1_u8(pg, p + i);
        svbool_t cmp = svcmpeq_n_u8(pg, chunk, target);
        if (svptest_any(pg, cmp)) {
            svbool_t rev = svrev_b8(cmp);
            svbool_t all = svptrue_b8();
            uint64_t leading = svcntp_b8(all, svbrkb_b_z(all, rev));
            uint64_t hi_lane = vl - 1u - leading;
            return (const char *)(p + i + hi_lane);
        }
    }
    return nullptr;
}

static CFD_TARGET_SVE2 const char *simd_find_exact_sve2(const char *hay, size_t hlen,
                                                        const char *needle, size_t nlen) {
    if (nlen == 0) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }
    if (nlen == 1) {
        return (const char *)memchr(hay, (unsigned char)needle[0], hlen);
    }

    const unsigned char first = (unsigned char)needle[0];
    const unsigned char last = (unsigned char)needle[nlen - 1];
    const uint64_t limit = (uint64_t)(hlen - nlen + 1);
    const uint64_t vl = svcntb();

    for (uint64_t i = 0; i < limit; i += vl) {
        svbool_t pg = svwhilelt_b8_u64(i, limit);
        svuint8_t b0 = svld1_u8(pg, (const uint8_t *)(hay + i));
        svbool_t eq = svcmpeq_n_u8(pg, b0, first);
        if (CFD_UNLIKELY(svptest_any(pg, eq))) {
            svuint8_t b1 = svld1_u8(eq, (const uint8_t *)(hay + i + nlen - 1));
            eq = svcmpeq_n_u8(eq, b1, last);
            while (svptest_any(pg, eq)) {
                uint64_t bit = svcntp_b8(pg, svbrkb_b_z(pg, eq));
                const char *cand = hay + i + (size_t)bit;
                if (nlen == 2 || memcmp(cand + 1, needle + 1, nlen - 2) == 0) {
                    return cand;
                }
                eq = svbic_b_z(pg, eq, svbrka_b_z(pg, eq));
            }
        }
    }
    return nullptr;
}

static CFD_TARGET_SVE2 const char *simd_find_ci_sve2(const char *hay, size_t hlen,
                                                     const char *needle_lower, size_t nlen) {
    if (nlen == 0) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }

    const unsigned char first = (unsigned char)needle_lower[0];
    const unsigned char last = (unsigned char)needle_lower[nlen - 1];
    const uint64_t limit = (uint64_t)(hlen - nlen + 1);
    const uint64_t vl = svcntb();

    for (uint64_t i = 0; i < limit; i += vl) {
        svbool_t pg = svwhilelt_b8_u64(i, limit);
        svuint8_t b0 = sve2_ascii_tolower(pg, svld1_u8(pg, (const uint8_t *)(hay + i)));
        svbool_t eq = svcmpeq_n_u8(pg, b0, first);
        if (CFD_UNLIKELY(svptest_any(pg, eq))) {
            if (nlen > 1) {
                svuint8_t b1 =
                    sve2_ascii_tolower(eq, svld1_u8(eq, (const uint8_t *)(hay + i + nlen - 1)));
                eq = svcmpeq_n_u8(eq, b1, last);
            }
            while (svptest_any(pg, eq)) {
                uint64_t bit = svcntp_b8(pg, svbrkb_b_z(pg, eq));
                const char *cand = hay + i + (size_t)bit;
                if (nlen <= 2 || simd_eq_ci_sve2(cand + 1, needle_lower + 1, nlen - 2)) {
                    return cand;
                }
                eq = svbic_b_z(pg, eq, svbrka_b_z(pg, eq));
            }
        }
    }
    return nullptr;
}

#endif /* CFD_ARM64_COMPILE_SVE2 || CFD_ARM64_SVE2_RUNTIME_DISPATCH */

/* ----------------------------------------------------------------------------
 * ARM64 / ARM NEON kernels (16 B/cycle)
 * ---------------------------------------------------------------------------- */
#if !CFD_ARM64_COMPILE_SVE2
#include <arm_neon.h>

// Extract a 16-bit bitmask from a 16-byte NEON comparison result (bit i = lane i high bit)
CFD_INLINE uint16_t neon_movemask_u8(uint8x16_t cmp) {
    static const uint8_t mask_bytes[16] = {1, 2, 4, 8, 16, 32, 64, 128,
                                           1, 2, 4, 8, 16, 32, 64, 128};
    uint8x16_t bits = vandq_u8(cmp, vld1q_u8(mask_bytes));
    uint8x8_t lo = vget_low_u8(bits);
    uint8x8_t hi = vget_high_u8(bits);
    return (uint16_t)((unsigned)vaddv_u8(lo) | ((unsigned)vaddv_u8(hi) << 8));
}

CFD_INLINE uint8x16_t neon_ascii_tolower(uint8x16_t v) {
    uint8x16_t ge_a = vcgeq_u8(v, vdupq_n_u8('A'));
    uint8x16_t le_z = vcleq_u8(v, vdupq_n_u8('Z'));
    uint8x16_t is_upper = vandq_u8(ge_a, le_z);
    return vorrq_u8(v, vandq_u8(is_upper, vdupq_n_u8(0x20)));
}

static bool simd_eq_ci_neon(const char *a, const char *b_lower, size_t len) {
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        uint8x16_t va = neon_ascii_tolower(vld1q_u8((const uint8_t *)(a + i)));
        uint8x16_t vb = vld1q_u8((const uint8_t *)(b_lower + i));
        uint8x16_t eq = vceqq_u8(va, vb);
        if (vminvq_u8(eq) == 0) {
            return false;
        }
    }
    for (; i < len; ++i) {
        if (CFD_SIMD_TOLOWER_U8(a[i]) != (unsigned char)b_lower[i]) {
            return false;
        }
    }
    return true;
}

static const char *simd_memrchr_neon(const char *buf, size_t len, unsigned char target) {
    if (len == 0) {
        return nullptr;
    }
    const unsigned char *p = (const unsigned char *)buf;
    size_t i = len;
    if (i >= 16) {
        uint8x16_t tv = vdupq_n_u8(target);
        while (i >= 16) {
            i -= 16;
            uint8x16_t chunk = vld1q_u8(p + i);
            uint8x16_t cmp = vceqq_u8(chunk, tv);
            if (vmaxvq_u8(cmp) != 0) {
                uint16_t mask = neon_movemask_u8(cmp);
                int hi_bit = 31 - __builtin_clz((unsigned)mask);
                return (const char *)(p + i + (size_t)hi_bit);
            }
        }
    }
    while (i > 0) {
        --i;
        if (p[i] == target) {
            return (const char *)(p + i);
        }
    }
    return nullptr;
}

static const char *simd_find_exact_neon(const char *hay, size_t hlen, const char *needle,
                                        size_t nlen) {
    if (nlen == 0) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }
    if (nlen == 1) {
        return (const char *)memchr(hay, (unsigned char)needle[0], hlen);
    }

    const unsigned char first = (unsigned char)needle[0];
    const unsigned char last = (unsigned char)needle[nlen - 1];
    const size_t limit = hlen - nlen + 1;
    size_t i = 0;

    if (limit >= 16) {
        uint8x16_t vfirst = vdupq_n_u8(first);
        uint8x16_t vlast = vdupq_n_u8(last);
        for (; i + 16 <= limit; i += 16) {
            uint8x16_t b0 = vld1q_u8((const uint8_t *)(hay + i));
            uint8x16_t b1 = vld1q_u8((const uint8_t *)(hay + i + nlen - 1));
            uint8x16_t eq = vandq_u8(vceqq_u8(b0, vfirst), vceqq_u8(b1, vlast));
            if (CFD_UNLIKELY(vmaxvq_u8(eq) != 0)) {
                uint16_t mask = neon_movemask_u8(eq);
                while (mask != 0) {
                    int bit = __builtin_ctz((unsigned)mask);
                    const char *cand = hay + i + (size_t)bit;
                    if (nlen == 2 || memcmp(cand + 1, needle + 1, nlen - 2) == 0) {
                        return cand;
                    }
                    mask &= (uint16_t)(mask - 1);
                }
            }
        }
    }

    for (; i < limit; ++i) {
        if ((unsigned char)hay[i] == first && (unsigned char)hay[i + nlen - 1] == last) {
            if (nlen == 2 || memcmp(hay + i + 1, needle + 1, nlen - 2) == 0) {
                return hay + i;
            }
        }
    }
    return nullptr;
}

static const char *simd_find_ci_neon(const char *hay, size_t hlen, const char *needle_lower,
                                     size_t nlen) {
    if (nlen == 0) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }

    const unsigned char first = (unsigned char)needle_lower[0];
    const unsigned char last = (unsigned char)needle_lower[nlen - 1];
    const size_t limit = hlen - nlen + 1;
    size_t i = 0;

    if (limit >= 16) {
        uint8x16_t vfirst = vdupq_n_u8(first);
        uint8x16_t vlast = vdupq_n_u8(last);
        for (; i + 16 <= limit; i += 16) {
            uint8x16_t b0 = neon_ascii_tolower(vld1q_u8((const uint8_t *)(hay + i)));
            uint8x16_t eq = vceqq_u8(b0, vfirst);
            if (nlen > 1) {
                uint8x16_t b1 = neon_ascii_tolower(vld1q_u8((const uint8_t *)(hay + i + nlen - 1)));
                eq = vandq_u8(eq, vceqq_u8(b1, vlast));
            }
            if (CFD_UNLIKELY(vmaxvq_u8(eq) != 0)) {
                uint16_t mask = neon_movemask_u8(eq);
                while (mask != 0) {
                    int bit = __builtin_ctz((unsigned)mask);
                    const char *cand = hay + i + (size_t)bit;
                    if (nlen <= 2 || simd_eq_ci_neon(cand + 1, needle_lower + 1, nlen - 2)) {
                        return cand;
                    }
                    mask &= (uint16_t)(mask - 1);
                }
            }
        }
    }

    for (; i < limit; ++i) {
        if (CFD_SIMD_TOLOWER_U8(hay[i]) == first &&
            (nlen == 1 || CFD_SIMD_TOLOWER_U8(hay[i + nlen - 1]) == last)) {
            if (nlen <= 2 || simd_eq_ci_neon(hay + i + 1, needle_lower + 1, nlen - 2)) {
                return hay + i;
            }
        }
    }
    return nullptr;
}

#endif /* !CFD_ARM64_COMPILE_SVE2 */

/* ----------------------------------------------------------------------------
 * ARM64 public entry points (one-time startup dispatch or compile-time direct)
 * ---------------------------------------------------------------------------- */
#if CFD_ARM64_SVE2_RUNTIME_DISPATCH
#include <sys/auxv.h>

#ifndef AT_HWCAP2
#define AT_HWCAP2 26UL
#endif

// Linux aarch64 ABI: arch/arm64/include/uapi/asm/hwcap.h (HWCAP2_SVE2 = 1UL << 1)
constexpr unsigned long CFD_HWCAP2_SVE2 = (1UL << 1);

typedef struct {
    bool (*eq_ci)(const char *, const char *, size_t);
    const char *(*memrchr_fn)(const char *, size_t, unsigned char);
    const char *(*find_exact)(const char *, size_t, const char *, size_t);
    const char *(*find_ci)(const char *, size_t, const char *, size_t);
} cfd_arm64_simd_dispatch_t;

static cfd_arm64_simd_dispatch_t g_arm64_simd_dispatch = {
    .eq_ci = simd_eq_ci_neon,
    .memrchr_fn = simd_memrchr_neon,
    .find_exact = simd_find_exact_neon,
    .find_ci = simd_find_ci_neon,
};

static __attribute__((constructor)) void simd_arm64_dispatch_ctor(void) {
    if ((getauxval(AT_HWCAP2) & CFD_HWCAP2_SVE2) != 0UL) {
        g_arm64_simd_dispatch.eq_ci = simd_eq_ci_sve2;
        g_arm64_simd_dispatch.memrchr_fn = simd_memrchr_sve2;
        g_arm64_simd_dispatch.find_exact = simd_find_exact_sve2;
        g_arm64_simd_dispatch.find_ci = simd_find_ci_sve2;
    }
}

bool cfd_simd_eq_ci(const char *a, const char *b_lower, size_t len) {
    return g_arm64_simd_dispatch.eq_ci(a, b_lower, len);
}

const char *cfd_simd_memrchr(const char *buf, size_t len, unsigned char target) {
    return g_arm64_simd_dispatch.memrchr_fn(buf, len, target);
}

const char *cfd_simd_find_exact(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    return g_arm64_simd_dispatch.find_exact(hay, hlen, needle, nlen);
}

const char *cfd_simd_find_ci(const char *hay, size_t hlen, const char *needle_lower, size_t nlen) {
    return g_arm64_simd_dispatch.find_ci(hay, hlen, needle_lower, nlen);
}

#elif CFD_ARM64_COMPILE_SVE2

bool cfd_simd_eq_ci(const char *a, const char *b_lower, size_t len) {
    return simd_eq_ci_sve2(a, b_lower, len);
}

const char *cfd_simd_memrchr(const char *buf, size_t len, unsigned char target) {
    return simd_memrchr_sve2(buf, len, target);
}

const char *cfd_simd_find_exact(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    return simd_find_exact_sve2(hay, hlen, needle, nlen);
}

const char *cfd_simd_find_ci(const char *hay, size_t hlen, const char *needle_lower, size_t nlen) {
    return simd_find_ci_sve2(hay, hlen, needle_lower, nlen);
}

#else

bool cfd_simd_eq_ci(const char *a, const char *b_lower, size_t len) {
    return simd_eq_ci_neon(a, b_lower, len);
}

const char *cfd_simd_memrchr(const char *buf, size_t len, unsigned char target) {
    return simd_memrchr_neon(buf, len, target);
}

const char *cfd_simd_find_exact(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    return simd_find_exact_neon(hay, hlen, needle, nlen);
}

const char *cfd_simd_find_ci(const char *hay, size_t hlen, const char *needle_lower, size_t nlen) {
    return simd_find_ci_neon(hay, hlen, needle_lower, nlen);
}

#endif

/* ============================================================================
 * RISC-V RVV 1.0 (<riscv_vector.h>) predicated byte search
 * ============================================================================ */
#elif defined(__riscv_vector) && defined(__riscv_v_intrinsic) && (__riscv_v_intrinsic >= 11000)
#include <riscv_vector.h>

static inline vuint8m1_t rvv_ascii_tolower(vuint8m1_t v, size_t vl) {
    vbool8_t ge_a = __riscv_vmsgeu_vx_u8m1_b8(v, (uint8_t)'A', vl);
    vbool8_t le_z = __riscv_vmsleu_vx_u8m1_b8(v, (uint8_t)'Z', vl);
    vbool8_t is_upper = __riscv_vmand_mm_b8(ge_a, le_z, vl);
    return __riscv_vadd_vx_u8m1_mu(is_upper, v, v, 0x20u, vl);
}

bool cfd_simd_eq_ci(const char *a, const char *b_lower, size_t len) {
    for (size_t i = 0; i < len;) {
        size_t vl = __riscv_vsetvl_e8m1(len - i);
        vuint8m1_t va = rvv_ascii_tolower(__riscv_vle8_v_u8m1((const uint8_t *)(a + i), vl), vl);
        vuint8m1_t vb = __riscv_vle8_v_u8m1((const uint8_t *)(b_lower + i), vl);
        vbool8_t neq = __riscv_vmsne_vv_u8m1_b8(va, vb, vl);
        if (__riscv_vfirst_m_b8(neq, vl) >= 0) {
            return false;
        }
        i += vl;
    }
    return true;
}

const char *cfd_simd_memrchr(const char *buf, size_t len, unsigned char target) {
    if (len == 0) {
        return nullptr;
    }
    const unsigned char *p = (const unsigned char *)buf;
    size_t i = len;
    while (i > 0) {
        --i;
        if (p[i] == target) {
            return (const char *)(p + i);
        }
    }
    return nullptr;
}

const char *cfd_simd_find_exact(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    if (nlen == 0) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }
    if (nlen == 1) {
        return (const char *)memchr(hay, (unsigned char)needle[0], hlen);
    }

    const unsigned char first = (unsigned char)needle[0];
    const unsigned char last = (unsigned char)needle[nlen - 1];
    const size_t limit = hlen - nlen + 1;

    for (size_t i = 0; i < limit;) {
        size_t vl = __riscv_vsetvl_e8m1(limit - i);
        vuint8m1_t b0 = __riscv_vle8_v_u8m1((const uint8_t *)(hay + i), vl);
        vbool8_t eq = __riscv_vmseq_vx_u8m1_b8(b0, first, vl);
        long bit = __riscv_vfirst_m_b8(eq, vl);
        if (CFD_UNLIKELY(bit >= 0)) {
            vuint8m1_t b1 = __riscv_vle8_v_u8m1((const uint8_t *)(hay + i + nlen - 1), vl);
            vbool8_t eq1 = __riscv_vmseq_vx_u8m1_b8(b1, last, vl);
            eq = __riscv_vmand_mm_b8(eq, eq1, vl);
            while ((bit = __riscv_vfirst_m_b8(eq, vl)) >= 0) {
                const char *cand = hay + i + (size_t)bit;
                if (nlen == 2 || memcmp(cand + 1, needle + 1, nlen - 2) == 0) {
                    return cand;
                }
                vbool8_t upto = __riscv_vmsif_m_b8(eq, vl);
                eq = __riscv_vmandn_mm_b8(eq, upto, vl);
            }
        }
        i += vl;
    }
    return nullptr;
}

const char *cfd_simd_find_ci(const char *hay, size_t hlen, const char *needle_lower, size_t nlen) {
    if (nlen == 0) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }

    const unsigned char first = (unsigned char)needle_lower[0];
    const unsigned char last = (unsigned char)needle_lower[nlen - 1];
    const size_t limit = hlen - nlen + 1;

    for (size_t i = 0; i < limit;) {
        size_t vl = __riscv_vsetvl_e8m1(limit - i);
        vuint8m1_t b0 = rvv_ascii_tolower(__riscv_vle8_v_u8m1((const uint8_t *)(hay + i), vl), vl);
        vbool8_t eq = __riscv_vmseq_vx_u8m1_b8(b0, first, vl);
        long bit = __riscv_vfirst_m_b8(eq, vl);
        if (CFD_UNLIKELY(bit >= 0)) {
            if (nlen > 1) {
                vuint8m1_t b1 = rvv_ascii_tolower(
                    __riscv_vle8_v_u8m1((const uint8_t *)(hay + i + nlen - 1), vl), vl);
                vbool8_t eq1 = __riscv_vmseq_vx_u8m1_b8(b1, last, vl);
                eq = __riscv_vmand_mm_b8(eq, eq1, vl);
            }
            while ((bit = __riscv_vfirst_m_b8(eq, vl)) >= 0) {
                const char *cand = hay + i + (size_t)bit;
                if (nlen <= 2 || cfd_simd_eq_ci(cand + 1, needle_lower + 1, nlen - 2)) {
                    return cand;
                }
                vbool8_t upto = __riscv_vmsif_m_b8(eq, vl);
                eq = __riscv_vmandn_mm_b8(eq, upto, vl);
            }
        }
        i += vl;
    }
    return nullptr;
}

/* ============================================================================
 * Portable Scalar C23 Fallback
 * ============================================================================ */
#else

bool cfd_simd_eq_ci(const char *a, const char *b_lower, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        if (cfd_ascii_tolower((unsigned char)a[i]) != (unsigned char)b_lower[i]) {
            return false;
        }
    }
    return true;
}

const char *cfd_simd_memrchr(const char *buf, size_t len, unsigned char target) {
    if (len == 0) {
        return nullptr;
    }
    const unsigned char *p = (const unsigned char *)buf;
    size_t i = len;
    while (i > 0) {
        --i;
        if (p[i] == target) {
            return (const char *)(p + i);
        }
    }
    return nullptr;
}

const char *cfd_simd_find_exact(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    if (nlen == 0) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }
    if (nlen == 1) {
        return (const char *)memchr(hay, (unsigned char)needle[0], hlen);
    }

    const unsigned char first = (unsigned char)needle[0];
    const unsigned char last = (unsigned char)needle[nlen - 1];
    const size_t limit = hlen - nlen + 1;

    for (size_t i = 0; i < limit; ++i) {
        if ((unsigned char)hay[i] == first && (unsigned char)hay[i + nlen - 1] == last) {
            if (nlen == 2 || memcmp(hay + i + 1, needle + 1, nlen - 2) == 0) {
                return hay + i;
            }
        }
    }
    return nullptr;
}

const char *cfd_simd_find_ci(const char *hay, size_t hlen, const char *needle_lower, size_t nlen) {
    if (nlen == 0) {
        return hay;
    }
    if (nlen > hlen) {
        return nullptr;
    }

    const unsigned char first = (unsigned char)needle_lower[0];
    const unsigned char last = (unsigned char)needle_lower[nlen - 1];
    const size_t limit = hlen - nlen + 1;

    for (size_t i = 0; i < limit; ++i) {
        if (cfd_ascii_tolower((unsigned char)hay[i]) == first &&
            (nlen == 1 || cfd_ascii_tolower((unsigned char)hay[i + nlen - 1]) == last)) {
            if (nlen <= 2 || cfd_simd_eq_ci(hay + i + 1, needle_lower + 1, nlen - 2)) {
                return hay + i;
            }
        }
    }
    return nullptr;
}

#endif

// Match character class [...] starting at pat[*pi] == '['. Advances *pi past ']'.
static bool match_char_class(const char *pat, size_t plen, size_t *pi, unsigned char ch, bool ci) {
    size_t j = *pi + 1;
    if (j >= plen) {
        return false;
    }
    bool neg = false;
    if (pat[j] == '!' || pat[j] == '^') {
        neg = true;
        j++;
    }
    unsigned char orig_ch = ch;
    unsigned char low_ch = ci ? cfd_ascii_tolower(ch) : ch;
    unsigned char up_ch =
        (ci && orig_ch >= 'a' && orig_ch <= 'z') ? (unsigned char)(orig_ch - 32) : orig_ch;
    bool matched = false;
    bool first = true;
    while (j < plen) {
        if (pat[j] == ']' && !first) {
            *pi = j + 1;
            return neg ? !matched : matched;
        }
        first = false;
        unsigned char c1 = (unsigned char)pat[j++];
        if (c1 == '\\' && j < plen) {
            c1 = (unsigned char)pat[j++];
        }
        if (j + 1 < plen && pat[j] == '-' && pat[j + 1] != ']') {
            j++;
            unsigned char c2 = (unsigned char)pat[j++];
            if (c2 == '\\' && j < plen) {
                c2 = (unsigned char)pat[j++];
            }
            if (ci) {
                if ((orig_ch >= c1 && orig_ch <= c2) || (low_ch >= c1 && low_ch <= c2) ||
                    (up_ch >= c1 && up_ch <= c2)) {
                    matched = true;
                }
            } else {
                if (orig_ch >= c1 && orig_ch <= c2) {
                    matched = true;
                }
            }
        } else {
            if (ci) {
                if (low_ch == cfd_ascii_tolower(c1)) {
                    matched = true;
                }
            } else {
                if (orig_ch == c1) {
                    matched = true;
                }
            }
        }
    }
    // Unclosed '[' treated as literal '['
    *pi += 1;
    return orig_ch == '[';
}

bool cfd_glob_validate(const char *pat, size_t plen, char *err_buf, size_t err_cap) {
    int brace_depth = 0;
    size_t i = 0;
    while (i < plen) {
        char c = pat[i];
        if (c == '\\') {
            i += (i + 1 < plen) ? 2u : 1u;
            continue;
        }
        if (c == '[') {
            size_t j = i + 1;
            if (j < plen && (pat[j] == '!' || pat[j] == '^')) {
                j++;
            }
            bool first = true;
            bool closed = false;
            while (j < plen) {
                if (pat[j] == ']' && !first) {
                    j++;
                    closed = true;
                    break;
                }
                first = false;
                unsigned char c1 = (unsigned char)pat[j++];
                if (c1 == '\\' && j < plen) {
                    c1 = (unsigned char)pat[j++];
                }
                if (j + 1 < plen && pat[j] == '-' && pat[j + 1] != ']') {
                    j++;
                    unsigned char c2 = (unsigned char)pat[j++];
                    if (c2 == '\\' && j < plen) {
                        c2 = (unsigned char)pat[j++];
                    }
                    if (c2 < c1) {
                        if (err_buf != nullptr && err_cap > 0) {
                            snprintf(err_buf, err_cap,
                                     "error parsing glob '%.*s': invalid range; '%c' > '%c'",
                                     (int)plen, pat, (char)c1, (char)c2);
                        }
                        return false;
                    }
                }
            }
            if (!closed) {
                if (err_buf != nullptr && err_cap > 0) {
                    snprintf(err_buf, err_cap,
                             "error parsing glob '%.*s': unclosed character class; missing ']'",
                             (int)plen, pat);
                }
                return false;
            }
            i = j;
            continue;
        }
        if (c == '{') {
            brace_depth++;
            if (brace_depth > 16) {
                if (err_buf != nullptr && err_cap > 0) {
                    snprintf(err_buf, err_cap,
                             "error parsing glob '%.*s': brace alternation nesting too deep",
                             (int)plen, pat);
                }
                return false;
            }
            i++;
            continue;
        }
        if (c == '}') {
            if (brace_depth == 0) {
                if (err_buf != nullptr && err_cap > 0) {
                    snprintf(err_buf, err_cap,
                             "error parsing glob '%.*s': unmatched closing brace '}'", (int)plen,
                             pat);
                }
                return false;
            }
            brace_depth--;
            i++;
            continue;
        }
        i++;
    }
    if (brace_depth > 0) {
        if (err_buf != nullptr && err_cap > 0) {
            snprintf(
                err_buf, err_cap,
                "error parsing glob '%.*s': unclosed alternate group; missing '}' (escape it with '[{]')",
                (int)plen, pat);
        }
        return false;
    }
    return true;
}

static bool glob_match_nobrace(const char *pat, size_t plen, const char *str, size_t slen, bool ci,
                               bool slash_boundary) {
    size_t pi = 0;
    size_t si = 0;

    // Single-star backtracking state
    size_t star_pi = (size_t)-1;
    size_t star_si = 0;
    bool star_cross_slash = false;

    // Double-star backtracking state (for **/ or /**)
    size_t dstar_pi = (size_t)-1;
    size_t dstar_si = 0;
    bool dstar_dir_prefix = false;

    while (si < slen) {
        if (pi < plen) {
            unsigned char pc = (unsigned char)pat[pi];
            if (pc == '*') {
                bool is_double = (pi + 1 < plen && pat[pi + 1] == '*');
                while (pi < plen && pat[pi] == '*') {
                    pi++;
                }
                if (is_double || !slash_boundary) {
                    // Handle '**/': matches zero or more full path segments on '/' boundaries
                    if (is_double && slash_boundary && pi < plen && pat[pi] == '/') {
                        pi++;
                        dstar_pi = pi;
                        dstar_si = si;
                        dstar_dir_prefix = true;
                        star_pi = (size_t)-1;
                        continue;
                    }
                    dstar_pi = pi;
                    dstar_si = si;
                    dstar_dir_prefix = false;
                    star_pi = pi;
                    star_si = si;
                    star_cross_slash = true;
                } else {
                    star_pi = pi;
                    star_si = si;
                    star_cross_slash = false;
                }
                continue;
            }
            if (pc == '?') {
                if (!slash_boundary || str[si] != '/') {
                    pi++;
                    si++;
                    continue;
                }
            } else if (pc == '[') {
                if (!slash_boundary || str[si] != '/') {
                    size_t next_pi = pi;
                    if (match_char_class(pat, plen, &next_pi, (unsigned char)str[si], ci)) {
                        pi = next_pi;
                        si++;
                        continue;
                    }
                }
            } else {
                if (pc == '\\' && pi + 1 < plen) {
                    pi++;
                    pc = (unsigned char)pat[pi];
                }
                unsigned char sc = (unsigned char)str[si];
                if (ci) {
                    if (cfd_ascii_tolower(pc) == cfd_ascii_tolower(sc)) {
                        pi++;
                        si++;
                        continue;
                    }
                } else if (pc == sc) {
                    pi++;
                    si++;
                    continue;
                }
            }
        }

        // Backtrack single '*' first if allowed
        if (star_pi != (size_t)-1) {
            if (star_cross_slash || str[star_si] != '/') {
                star_si++;
                si = star_si;
                pi = star_pi;
                continue;
            }
        }
        // Backtrack '**'
        if (dstar_pi != (size_t)-1) {
            if (dstar_dir_prefix) {
                while (dstar_si < slen && str[dstar_si] != '/') {
                    dstar_si++;
                }
                if (dstar_si < slen) {
                    dstar_si++;
                    si = dstar_si;
                    pi = dstar_pi;
                    star_pi = (size_t)-1;
                    continue;
                }
                return false;
            }
            dstar_si++;
            si = dstar_si;
            pi = dstar_pi;
            star_pi = (size_t)-1;
            continue;
        }
        return false;
    }

    // Consume trailing stars
    while (pi < plen && pat[pi] == '*') {
        pi++;
    }
    return pi == plen;
}

// Skip over a [...] character class starting at pat[pos] == '['.
// Returns index just past closing ']', or pos + 1 if unclosed.
static size_t skip_glob_class(const char *pat, size_t plen, size_t pos) {
    size_t j = pos + 1;
    if (j < plen && (pat[j] == '!' || pat[j] == '^')) {
        j++;
    }
    bool first = true;
    while (j < plen) {
        if (pat[j] == ']' && !first) {
            return j + 1;
        }
        first = false;
        if (pat[j] == '\\' && j + 1 < plen) {
            j += 2;
        } else {
            j++;
        }
    }
    return pos + 1;
}

// Bounded brace-alternation glob matcher (ReDoS-safe, stack-buffered for typical globs)
static bool glob_match_brace(const char *pat, size_t plen, const char *str, size_t slen, bool ci,
                             bool slash_boundary, int depth, int *budget) {
    if (depth > 8 || *budget <= 0) {
        return glob_match_nobrace(pat, plen, str, slen, ci, slash_boundary);
    }

    // Locate first unescaped '{' outside [...]
    size_t open_pos = plen;
    for (size_t i = 0; i < plen;) {
        if (pat[i] == '\\') {
            i += (i + 1 < plen) ? 2u : 1u;
        } else if (pat[i] == '[') {
            i = skip_glob_class(pat, plen, i);
        } else if (pat[i] == '{') {
            open_pos = i;
            break;
        } else {
            i++;
        }
    }
    if (open_pos == plen) {
        return glob_match_nobrace(pat, plen, str, slen, ci, slash_boundary);
    }

    // Find matching closing '}' respecting nested '{...}' and '[...]'
    size_t close_pos = plen;
    int nest = 1;
    for (size_t i = open_pos + 1; i < plen;) {
        if (pat[i] == '\\') {
            i += (i + 1 < plen) ? 2u : 1u;
        } else if (pat[i] == '[') {
            i = skip_glob_class(pat, plen, i);
        } else if (pat[i] == '{') {
            nest++;
            i++;
        } else if (pat[i] == '}') {
            nest--;
            if (nest == 0) {
                close_pos = i;
                break;
            }
            i++;
        } else {
            i++;
        }
    }
    if (close_pos == plen) {
        // Unclosed '{' in unvalidated caller (e.g. .gitignore): treat literally
        return glob_match_nobrace(pat, plen, str, slen, ci, slash_boundary);
    }

    size_t prefix_len = open_pos;
    const char *suffix = pat + close_pos + 1;
    size_t suffix_len = plen - (close_pos + 1);

    // Split top-level comma-separated alternatives inside [open_pos + 1, close_pos)
    size_t alt_start = open_pos + 1;
    nest = 0;
    for (size_t i = open_pos + 1; i <= close_pos;) {
        bool at_split = (i == close_pos);
        if (!at_split) {
            if (pat[i] == '\\') {
                i += (i + 1 < close_pos) ? 2u : 1u;
                continue;
            }
            if (pat[i] == '[') {
                size_t next = skip_glob_class(pat, close_pos, i);
                i = next;
                continue;
            }
            if (pat[i] == '{') {
                nest++;
                i++;
                continue;
            }
            if (pat[i] == '}') {
                if (nest > 0) {
                    nest--;
                }
                i++;
                continue;
            }
            if (pat[i] == ',' && nest == 0) {
                at_split = true;
            } else {
                i++;
                continue;
            }
        }

        if (*budget <= 0) {
            return false;
        }
        (*budget)--;

        size_t alt_len = i - alt_start;
        size_t new_len = prefix_len + alt_len + suffix_len;
        char stack_buf[512];
        char *buf = stack_buf;
        if (new_len >= sizeof(stack_buf)) {
            buf = (char *)malloc(new_len + 1);
            if (buf == nullptr) {
                return false;
            }
        }
        if (prefix_len > 0) {
            memcpy(buf, pat, prefix_len);
        }
        if (alt_len > 0) {
            memcpy(buf + prefix_len, pat + alt_start, alt_len);
        }
        if (suffix_len > 0) {
            memcpy(buf + prefix_len + alt_len, suffix, suffix_len);
        }
        buf[new_len] = '\0';

        bool ok =
            glob_match_brace(buf, new_len, str, slen, ci, slash_boundary, depth + 1, budget);
        if (buf != stack_buf) {
            free(buf);
        }
        if (ok) {
            return true;
        }

        if (i == close_pos) {
            break;
        }
        alt_start = i + 1;
        i++;
    }
    return false;
}

bool cfd_glob_match(const char *pat, size_t plen, const char *str, size_t slen, bool ci,
                    bool slash_boundary) {
    if (CFD_LIKELY(memchr(pat, '{', plen) == nullptr)) {
        return glob_match_nobrace(pat, plen, str, slen, ci, slash_boundary);
    }
    int budget = 256;
    return glob_match_brace(pat, plen, str, slen, ci, slash_boundary, 0, &budget);
}
