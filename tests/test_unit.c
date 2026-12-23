#include "common.h"
#include "deque.h"
#include "matcher.h"
#include "simd.h"

#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_checks = 0;
static int g_failures = 0;

#define TEST_CHECK(cond)                                                                        \
    do {                                                                                        \
        g_checks++;                                                                             \
        if (!(cond)) {                                                                          \
            g_failures++;                                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                     \
        }                                                                                       \
    } while (0)

#define TEST_CHECK_MSG(cond, fmt, ...)                                                          \
    do {                                                                                        \
        g_checks++;                                                                             \
        if (!(cond)) {                                                                          \
            g_failures++;                                                                       \
            fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__, __VA_ARGS__);          \
        }                                                                                       \
    } while (0)

static double monotonic_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

/* ============================================================================
 * 1. SIMD Exact & Case-Insensitive Substring, Equality, and Reverse Scan Tests
 * ============================================================================ */

static void test_simd_exact(void) {
    /* Empty needle always returns hay */
    const char *empty = "";
    const char *hello = "hello world";
    TEST_CHECK(cfd_simd_find_exact(hello, 11, empty, 0) == hello);
    TEST_CHECK(cfd_simd_find_exact(empty, 0, empty, 0) == empty);
    TEST_CHECK(cfd_simd_find_exact(empty, 0, "a", 1) == nullptr);

    /* Needle longer than haystack */
    TEST_CHECK(cfd_simd_find_exact("abc", 3, "abcd", 4) == nullptr);

    /* Short (<16B) haystacks */
    const char *abc = "abcdef";
    TEST_CHECK(cfd_simd_find_exact(abc, 6, "a", 1) == abc + 0);
    TEST_CHECK(cfd_simd_find_exact(abc, 6, "f", 1) == abc + 5);
    TEST_CHECK(cfd_simd_find_exact(abc, 6, "z", 1) == nullptr);
    TEST_CHECK(cfd_simd_find_exact(abc, 6, "cd", 2) == abc + 2);
    TEST_CHECK(cfd_simd_find_exact(abc, 6, "ef", 2) == abc + 4);
    TEST_CHECK(cfd_simd_find_exact(abc, 6, "eg", 2) == nullptr);
    TEST_CHECK(cfd_simd_find_exact(abc, 6, "abcdef", 6) == abc + 0);
    TEST_CHECK(cfd_simd_find_exact("FooBar", 6, "foobar", 6) == nullptr);

    /* Boundary haystack lengths: short, 16B, 32B, 64B, 128B, and 257B boundaries */
    static const size_t hay_lens[] = {
        5, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 127, 128, 129, 140, 257,
    };
    static const char *const needles[] = {
        "X",
        "XY",
        "XYZ",
        "needle",
        "0123456789abcdef",  /* 16 bytes */
        "0123456789abcdef!", /* 17 bytes */
        "0123456789abcdef0123456789abcdef",  /* 32 bytes */
        "0123456789abcdef0123456789abcdefZ", /* 33 bytes */
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",  /* 64 bytes */
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef!", /* 65 bytes */
    };

    char hay[300];
    for (size_t hi = 0; hi < sizeof(hay_lens) / sizeof(hay_lens[0]); ++hi) {
        size_t hlen = hay_lens[hi];
        for (size_t ni = 0; ni < sizeof(needles) / sizeof(needles[0]); ++ni) {
            const char *ndl = needles[ni];
            size_t nlen = strlen(ndl);
            if (nlen > hlen) {
                memset(hay, 'a', hlen);
                TEST_CHECK(cfd_simd_find_exact(hay, hlen, ndl, nlen) == nullptr);
                continue;
            }

            /* Not present */
            memset(hay, 'a', hlen);
            TEST_CHECK(cfd_simd_find_exact(hay, hlen, ndl, nlen) == nullptr);

            /* Place needle at key offsets: start, 16/32/64/128B boundaries, and end */
            size_t max_pos = hlen - nlen;
            size_t positions[] = {
                0, 1, 14, 15, 16, 17, 30, 31, 32, 33, 62, 63, 64, 65, 126, 127, 128, 129, max_pos,
            };
            for (size_t pi = 0; pi < sizeof(positions) / sizeof(positions[0]); ++pi) {
                size_t pos = positions[pi];
                if (pos > max_pos) {
                    continue;
                }
                memset(hay, 'a', hlen);
                memcpy(hay + pos, ndl, nlen);
                const char *found = cfd_simd_find_exact(hay, hlen, ndl, nlen);
                TEST_CHECK_MSG(found == hay + pos,
                               "exact hlen=%zu nlen=%zu pos=%zu got=%td",
                               hlen, nlen, pos, found ? (found - hay) : -1);
            }
        }
    }

    /* False-positive first+last byte collisions across SIMD lanes before real match */
    char fp_hay[260];
    memset(fp_hay, '.', sizeof(fp_hay));
    /* Needle is "abcde"; plant decoys "aXXXe" across 16/32/64/128B boundaries */
    static const size_t decoys[] = {0, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129};
    for (size_t di = 0; di < sizeof(decoys) / sizeof(decoys[0]); ++di) {
        memcpy(fp_hay + decoys[di], "aXXXe", 5);
    }
    TEST_CHECK(cfd_simd_find_exact(fp_hay, sizeof(fp_hay), "abcde", 5) == nullptr);
    memcpy(fp_hay + 252, "abcde", 5);
    TEST_CHECK(cfd_simd_find_exact(fp_hay, sizeof(fp_hay), "abcde", 5) == fp_hay + 252);

    /* Embedded NUL bytes (binary-safe) */
    const char bin_hay[24] = "aaaa\0bbbb\0cccc\0dd\0ee\0ff";
    const char bin_ndl[5] = {'d', '\0', 'e', 'e', '\0'};
    TEST_CHECK(cfd_simd_find_exact(bin_hay, sizeof(bin_hay), bin_ndl, sizeof(bin_ndl)) ==
               bin_hay + 16);
}

static void test_simd_ci_and_eq(void) {
    /* Empty and overflow checks */
    const char *sample = "HelloWorld";
    TEST_CHECK(cfd_simd_find_ci(sample, 10, "", 0) == sample);
    TEST_CHECK(cfd_simd_find_ci("ab", 2, "abc", 3) == nullptr);
    TEST_CHECK(cfd_simd_eq_ci("", "", 0));

    /* Single-byte and short CI searches */
    const char *mixed = "aBcDeF";
    TEST_CHECK(cfd_simd_find_ci(mixed, 6, "d", 1) == mixed + 3);
    TEST_CHECK(cfd_simd_find_ci(mixed, 6, "bc", 2) == mixed + 1);
    TEST_CHECK(cfd_simd_find_ci(mixed, 6, "ef", 2) == mixed + 4);
    TEST_CHECK(cfd_simd_find_ci(mixed, 6, "zz", 2) == nullptr);

    /* Boundary lengths (short <16B, 16B/32B/64B/128B/257B boundaries) */
    static const size_t hay_lens[] = {
        6, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 150, 257, 260,
    };
    static const char *const ndl_lower[] = {
        "q",
        "qz",
        "foobar",
        "0123456789abcdef",
        "0123456789abcdefg",
        "abcdefghijklmnopqrstuvwxyz012345",
        "abcdefghijklmnopqrstuvwxyz0123456",
        "abcdefghijklmnopqrstuvwxyz012345abcdefghijklmnopqrstuvwxyz012345",
        "abcdefghijklmnopqrstuvwxyz012345abcdefghijklmnopqrstuvwxyz012345z",
    };
    static const char *const ndl_mixed[] = {
        "Q",
        "Qz",
        "FoObAr",
        "0123456789AbCdEf",
        "0123456789ABCDEFG",
        "AbCdEfGhIjKlMnOpQrStUvWxYz012345",
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456",
        "AbCdEfGhIjKlMnOpQrStUvWxYz012345ABCDEFGHIJKLMNOPQRSTUVWXYZ012345",
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ012345AbCdEfGhIjKlMnOpQrStUvWxYz012345Z",
    };

    char hay[300];
    for (size_t hi = 0; hi < sizeof(hay_lens) / sizeof(hay_lens[0]); ++hi) {
        size_t hlen = hay_lens[hi];
        for (size_t ni = 0; ni < sizeof(ndl_lower) / sizeof(ndl_lower[0]); ++ni) {
            const char *nl = ndl_lower[ni];
            const char *nm = ndl_mixed[ni];
            size_t nlen = strlen(nl);
            if (nlen > hlen) {
                memset(hay, '.', hlen);
                TEST_CHECK(cfd_simd_find_ci(hay, hlen, nl, nlen) == nullptr);
                continue;
            }
            size_t max_pos = hlen - nlen;
            size_t positions[] = {
                0, 1, 14, 15, 16, 17, 30, 31, 32, 33, 62, 63, 64, 65, 126, 127, 128, 129, max_pos,
            };
            for (size_t pi = 0; pi < sizeof(positions) / sizeof(positions[0]); ++pi) {
                size_t pos = positions[pi];
                if (pos > max_pos) {
                    continue;
                }
                memset(hay, '.', hlen);
                memcpy(hay + pos, nm, nlen);
                const char *found = cfd_simd_find_ci(hay, hlen, nl, nlen);
                TEST_CHECK_MSG(found == hay + pos,
                               "ci hlen=%zu nlen=%zu pos=%zu got=%td",
                               hlen, nlen, pos, found ? (found - hay) : -1);
            }
        }
    }

    /* cfd_simd_eq_ci across short, 16/32/64/128/257B boundary lengths */
    static const size_t eq_lens[] = {
        1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257,
    };
    char buf_a[300];
    char buf_b[300];
    for (size_t ei = 0; ei < sizeof(eq_lens) / sizeof(eq_lens[0]); ++ei) {
        size_t n = eq_lens[ei];
        for (size_t k = 0; k < n; ++k) {
            char lo = (char)('a' + (k % 26));
            char hi_ch = (k & 1u) ? (char)('A' + (k % 26)) : lo;
            buf_a[k] = hi_ch;
            buf_b[k] = lo;
        }
        TEST_CHECK(cfd_simd_eq_ci(buf_a, buf_b, n));

        /* Mutate first, middle, lane-boundary, and last positions to verify mismatch detection */
        size_t mut_pos[] = {0, n / 2, 15, 16, 31, 32, 63, 64, 127, 128, n - 1};
        for (size_t mi = 0; mi < sizeof(mut_pos) / sizeof(mut_pos[0]); ++mi) {
            size_t mp = mut_pos[mi];
            if (mp >= n) {
                continue;
            }
            char saved = buf_a[mp];
            buf_a[mp] = '!';
            TEST_CHECK(!cfd_simd_eq_ci(buf_a, buf_b, n));
            buf_a[mp] = saved;
        }
    }

    /*
     * CRITICAL ASCII range-casefold non-corruption checks!
     * Blind `c | 0x20` corrupts non-letters:
     *   '_' (0x5F) | 0x20 == 0x7F ('\x7f')
     *   '@' (0x40) | 0x20 == 0x60 ('`')
     *   '[' (0x5B) | 0x20 == 0x7B ('{')
     *   '\\' (0x5C) | 0x20 == 0x7C ('|')
     *   ']' (0x5D) | 0x20 == 0x7D ('}')
     *   '^' (0x5E) | 0x20 == 0x7E ('~')
     *   0xC1       | 0x20 == 0xE1 (non-ASCII high-bit bytes)
     *   0x80       | 0x20 == 0xA0 (high-bit boundary)
     *   0xDF       | 0x20 == 0xFF (high-bit upper boundary)
     * Test scalar (<16B), SSE2/NEON (16B), AVX2 (32B), AVX-512BW (64B), 128B, and 257B!
     */
    typedef struct {
        unsigned char a;
        unsigned char b;
    } nonletter_pair_t;

    static const nonletter_pair_t bad_pairs[] = {
        {'_', 0x7Fu},
        {'@', '`'},
        {'[', '{'},
        {'\\', '|'},
        {']', '}'},
        {'^', '~'},
        {'0', 'p'},
        {'9', 'y'},
        {0x80u, 0xA0u},
        {0xC1u, 0xE1u},
        {0xDFu, 0xFFu},
    };

    static const size_t edge_lens[] = {
        1, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257,
    };
    for (size_t pi = 0; pi < sizeof(bad_pairs) / sizeof(bad_pairs[0]); ++pi) {
        unsigned char ca = bad_pairs[pi].a;
        unsigned char cb = bad_pairs[pi].b;
        for (size_t li = 0; li < sizeof(edge_lens) / sizeof(edge_lens[0]); ++li) {
            size_t len = edge_lens[li];
            memset(buf_a, 'x', len);
            memset(buf_b, 'x', len);
            /* Put mismatching pair at start, 64B lane boundary, and end */
            buf_a[0] = (char)ca;
            buf_b[0] = (char)cb;
            TEST_CHECK(!cfd_simd_eq_ci(buf_a, buf_b, len));

            buf_a[0] = 'x';
            buf_b[0] = 'x';
            if (len > 64) {
                buf_a[63] = (char)ca;
                buf_b[63] = (char)cb;
                TEST_CHECK(!cfd_simd_eq_ci(buf_a, buf_b, len));
                buf_a[63] = 'x';
                buf_b[63] = 'x';

                buf_a[64] = (char)ca;
                buf_b[64] = (char)cb;
                TEST_CHECK(!cfd_simd_eq_ci(buf_a, buf_b, len));
                buf_a[64] = 'x';
                buf_b[64] = 'x';
            }
            buf_a[len - 1] = (char)ca;
            buf_b[len - 1] = (char)cb;
            TEST_CHECK(!cfd_simd_eq_ci(buf_a, buf_b, len));

            /* Same check via cfd_simd_find_ci */
            char hay_edge[300];
            memset(hay_edge, 'm', len);
            hay_edge[len / 2] = (char)ca;
            char ndl_edge[2] = {(char)cb, '\0'};
            TEST_CHECK(cfd_simd_find_ci(hay_edge, len, ndl_edge, 1) == nullptr);

            /* Multi-byte needle containing '_' vs '\x7f' etc. */
            if (len >= 4) {
                memset(hay_edge, 'm', len);
                hay_edge[len - 4] = 'a';
                hay_edge[len - 3] = (char)ca;
                hay_edge[len - 2] = 'b';
                hay_edge[len - 1] = 'c';
                char ndl4[4] = {'a', (char)cb, 'b', 'c'};
                TEST_CHECK(cfd_simd_find_ci(hay_edge, len, ndl4, 4) == nullptr);
            }
        }
    }
}

static void test_simd_memrchr(void) {
    const char *single = "a";
    TEST_CHECK(cfd_simd_memrchr("", 0, '.') == nullptr);
    TEST_CHECK(cfd_simd_memrchr(single, 1, 'a') == single);
    TEST_CHECK(cfd_simd_memrchr(single, 1, 'b') == nullptr);

    static const size_t lens[] = {
        1, 5, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 140, 257,
    };
    char buf[300];
    for (size_t li = 0; li < sizeof(lens) / sizeof(lens[0]); ++li) {
        size_t len = lens[li];
        memset(buf, 'a', len);
        TEST_CHECK(cfd_simd_memrchr(buf, len, '/') == nullptr);

        /* Single occurrence at every interesting SIMD boundary position */
        size_t positions[] = {
            0, 1, 14, 15, 16, 17, 30, 31, 32, 33, 62, 63, 64, 65, 126, 127, 128, 129, len - 1,
        };
        for (size_t pi = 0; pi < sizeof(positions) / sizeof(positions[0]); ++pi) {
            size_t pos = positions[pi];
            if (pos >= len) {
                continue;
            }
            memset(buf, 'a', len);
            buf[pos] = '/';
            TEST_CHECK(cfd_simd_memrchr(buf, len, '/') == buf + pos);
        }

        /* Multiple occurrences: must return the RIGHTMOST one */
        if (len >= 17) {
            memset(buf, 'a', len);
            buf[0] = '.';
            buf[len / 2] = '.';
            buf[len - 2] = '.';
            TEST_CHECK(cfd_simd_memrchr(buf, len, '.') == buf + len - 2);
        }
    }

    /* Edge byte values 0x00 and 0xFF */
    char edge_buf[40];
    memset(edge_buf, 0x55, sizeof(edge_buf));
    edge_buf[3] = '\0';
    edge_buf[35] = '\0';
    TEST_CHECK(cfd_simd_memrchr(edge_buf, sizeof(edge_buf), 0x00u) == edge_buf + 35);
    edge_buf[19] = (char)0xFFu;
    TEST_CHECK(cfd_simd_memrchr(edge_buf, sizeof(edge_buf), 0xFFu) == edge_buf + 19);
}

/* ============================================================================
 * 2. Glob Matcher Tests (cfd_glob_match)
 * ============================================================================ */

static bool glob_s(const char *pat, const char *str, bool ci, bool slash_boundary) {
    return cfd_glob_match(pat, strlen(pat), str, strlen(str), ci, slash_boundary);
}

static void test_glob(void) {
    /* Empty and literal */
    TEST_CHECK(glob_s("", "", false, false));
    TEST_CHECK(!glob_s("", "a", false, false));
    TEST_CHECK(glob_s("foo.c", "foo.c", false, false));
    TEST_CHECK(!glob_s("foo.c", "FOO.C", false, false));
    TEST_CHECK(glob_s("foo.c", "FOO.C", true, false));

    /* Wildcard '*' and '?' */
    TEST_CHECK(glob_s("*", "", false, false));
    TEST_CHECK(glob_s("*", "anything.rs", false, false));
    TEST_CHECK(glob_s("*.c", "main.c", false, false));
    TEST_CHECK(!glob_s("*.c", "main.h", false, false));
    TEST_CHECK(glob_s("a*b*c", "axxxbyyyc", false, false));
    TEST_CHECK(glob_s("a*b*c", "abc", false, false));
    TEST_CHECK(!glob_s("a*b*c", "ab", false, false));
    TEST_CHECK(glob_s("foo?bar", "fooXbar", false, false));
    TEST_CHECK(!glob_s("foo?bar", "foobar", false, false));
    TEST_CHECK(!glob_s("foo?bar", "fooXYbar", false, false));

    /* Character classes: [a-z], [!0-9], [^0-9], literal ']', escaped chars */
    TEST_CHECK(glob_s("[a-z].c", "m.c", false, false));
    TEST_CHECK(!glob_s("[a-z].c", "M.c", false, false));
    TEST_CHECK(glob_s("[a-z].c", "M.c", true, false));
    TEST_CHECK(glob_s("[!0-9].c", "a.c", false, false));
    TEST_CHECK(!glob_s("[!0-9].c", "5.c", false, false));
    TEST_CHECK(glob_s("[^0-9].c", "z.c", false, false));
    TEST_CHECK(!glob_s("[^0-9].c", "0.c", false, false));
    TEST_CHECK(glob_s("[]a]", "]", false, false));
    TEST_CHECK(glob_s("[]a]", "a", false, false));
    TEST_CHECK(glob_s("[\\-\\]]", "-", false, false));
    TEST_CHECK(glob_s("[\\-\\]]", "]", false, false));
    /* Unclosed '[' treated as literal '[' */
    TEST_CHECK(glob_s("[abc", "[abc", false, false));

    /* Escaped metacharacters */
    TEST_CHECK(glob_s("a\\*b", "a*b", false, false));
    TEST_CHECK(!glob_s("a\\*b", "axxxb", false, false));
    TEST_CHECK(glob_s("a\\?b", "a?b", false, false));
    TEST_CHECK(!glob_s("a\\?b", "axb", false, false));
    TEST_CHECK(glob_s("a\\[0\\]", "a[0]", false, false));
    TEST_CHECK(glob_s("a\\\\b", "a\\b", false, false));

    /* Slash boundary vs non-slash boundary */
    TEST_CHECK(glob_s("*.c", "dir/foo.c", false, false));
    TEST_CHECK(!glob_s("*.c", "dir/foo.c", false, true));
    TEST_CHECK(glob_s("a?b", "a/b", false, false));
    TEST_CHECK(!glob_s("a?b", "a/b", false, true));
    /* '/' is ASCII 47, between '.' (46) and '0' (48) */
    TEST_CHECK(glob_s("a[.-0]b", "a/b", false, false));
    TEST_CHECK(!glob_s("a[.-0]b", "a/b", false, true));
    TEST_CHECK(glob_s("a/*/c", "a/b/c", false, true));
    TEST_CHECK(!glob_s("a/*/c", "a/b/d/c", false, true));

    /* Double-star '**' with slash_boundary=true */
    TEST_CHECK(glob_s("**/foo/*.c", "foo/bar.c", false, true));
    TEST_CHECK(glob_s("**/foo/*.c", "a/foo/bar.c", false, true));
    TEST_CHECK(glob_s("**/foo/*.c", "a/b/c/foo/bar.c", false, true));
    TEST_CHECK(!glob_s("**/foo/*.c", "a/foo/sub/bar.c", false, true));
    TEST_CHECK(!glob_s("**/foo/*.c", "a/bar/foo.c", false, true));
    TEST_CHECK(glob_s("src/**/*.rs", "src/main.rs", false, true));
    TEST_CHECK(glob_s("src/**/*.rs", "src/a/b/c/lib.rs", false, true));
    TEST_CHECK(!glob_s("src/**/*.rs", "tests/a/lib.rs", false, true));
    TEST_CHECK(glob_s("build/**", "build/release/cfd", false, true));
    TEST_CHECK(glob_s("**/FOO/*.C", "x/y/foo/test.c", true, true));

    // Full-path '**/' segment boundary checks (no mid-segment false matches)
    TEST_CHECK(glob_s("**/one/**/*.foo", "/tmp/fd-tests/one/b.foo", true, true));
    TEST_CHECK(glob_s("**/one/**/*.foo", "/tmp/fd-tests/one/two/c.foo", true, true));
    TEST_CHECK(glob_s("**/one/**/*.foo", "/tmp/fd-tests/one/two/three/d.foo", true, true));
    TEST_CHECK(!glob_s("**/one/**/*.foo", "/tmp/fd-tests/bone/b.foo", true, true));
    TEST_CHECK(glob_s("**/one/*/*.foo", "/tmp/fd-tests/one/two/c.foo", true, true));
    TEST_CHECK(!glob_s("**/one/*/*.foo", "/tmp/fd-tests/one/two/three/d.foo", true, true));
    TEST_CHECK(!glob_s("**/one/**/c.foo", "/tmp/fd-tests/one/xc.foo", true, true));

    /* ReDoS pathological input: must return false in linear time (well under 100ms) */
    const char *redos_pat = "a*a*a*a*a*a*a*a*a*b";
    char redos_str[1024];
    memset(redos_str, 'a', sizeof(redos_str) - 1);
    redos_str[sizeof(redos_str) - 1] = 'c';

    double t0 = monotonic_ms();
    bool matched = cfd_glob_match(redos_pat, strlen(redos_pat), redos_str, sizeof(redos_str),
                                  false, false);
    double elapsed_ms = monotonic_ms() - t0;
    TEST_CHECK(!matched);
    TEST_CHECK_MSG(elapsed_ms < 100.0, "ReDoS glob took %.2f ms (expected < 100ms)", elapsed_ms);

    const char *redos_pat2 = "a*a*a*a*a*a*a*a*a*a*a*a*a*b";
    t0 = monotonic_ms();
    matched = cfd_glob_match(redos_pat2, strlen(redos_pat2), redos_str, sizeof(redos_str),
                             true, true);
    elapsed_ms = monotonic_ms() - t0;
    TEST_CHECK(!matched);
    TEST_CHECK_MSG(elapsed_ms < 100.0, "ReDoS glob #2 took %.2f ms (expected < 100ms)",
                   elapsed_ms);
}

/* ============================================================================
 * 3. Matcher Tests (cfd_matcher_init, match, ext_ok, find_span)
 * ============================================================================ */

static void test_matcher(void) {
    cfd_match_scratch_t scratch;
    cfd_match_scratch_init(&scratch);
#if defined(CFD_HAVE_PCRE2)
    TEST_CHECK(scratch.match_data == nullptr);
    TEST_CHECK(scratch.mctx == nullptr);
    TEST_CHECK(scratch.jit_stack == nullptr);
#endif
    char err[256];
    size_t s0 = 0;
    size_t s1 = 0;

    /* 3a. Empty pattern and zero patterns */
    {
        cfd_matcher_t m;
        TEST_CHECK(cfd_matcher_init(&m, nullptr, 0, CFD_PAT_MODE_REGEX, CFD_CASE_SMART, false,
                                    nullptr, 0, err, sizeof(err)));
        TEST_CHECK(m.match_all);
        TEST_CHECK(!m.uses_regex);
        TEST_CHECK(cfd_matcher_match(&m, "anything.rs", 11, &scratch));
        TEST_CHECK(!cfd_matcher_find_span(&m, "anything.rs", 11, &scratch, &s0, &s1));
        cfd_matcher_destroy(&m);

        const char *pats[] = {""};
        TEST_CHECK(cfd_matcher_init(&m, pats, 1, CFD_PAT_MODE_REGEX, CFD_CASE_SMART, false,
                                    nullptr, 0, err, sizeof(err)));
        TEST_CHECK(m.match_all);
        TEST_CHECK(!m.uses_regex);
        TEST_CHECK(cfd_matcher_match(&m, "file.txt", 8, &scratch));
        cfd_matcher_destroy(&m);
    }

    /* 3b. Literal + smart case vs -i vs -s */
    {
        cfd_matcher_t m;
        const char *pats_lo[] = {"widget"};
        TEST_CHECK(cfd_matcher_init(&m, pats_lo, 1, CFD_PAT_MODE_REGEX, CFD_CASE_SMART, false,
                                    nullptr, 0, err, sizeof(err)));
        TEST_CHECK(m.patterns[0].kind == CFD_EXEC_LITERAL_CI);
        TEST_CHECK(cfd_matcher_match(&m, "my_WIDGET_test.c", 16, &scratch));
        TEST_CHECK(cfd_matcher_find_span(&m, "my_WIDGET_test.c", 16, &scratch, &s0, &s1));
        TEST_CHECK(s0 == 3 && s1 == 9);
        TEST_CHECK(!cfd_matcher_match(&m, "my_gadget.c", 11, &scratch));
        cfd_matcher_destroy(&m);

        /* Smart case with uppercase -> case sensitive */
        const char *pats_hi[] = {"Widget"};
        TEST_CHECK(cfd_matcher_init(&m, pats_hi, 1, CFD_PAT_MODE_REGEX, CFD_CASE_SMART, false,
                                    nullptr, 0, err, sizeof(err)));
        TEST_CHECK(m.patterns[0].kind == CFD_EXEC_LITERAL);
        TEST_CHECK(cfd_matcher_match(&m, "my_Widget_test.c", 16, &scratch));
        TEST_CHECK(!cfd_matcher_match(&m, "my_widget_test.c", 16, &scratch));
        cfd_matcher_destroy(&m);

        /* Explicit -i overrides uppercase */
        TEST_CHECK(cfd_matcher_init(&m, pats_hi, 1, CFD_PAT_MODE_REGEX, CFD_CASE_INSENSITIVE,
                                    false, nullptr, 0, err, sizeof(err)));
        TEST_CHECK(m.patterns[0].kind == CFD_EXEC_LITERAL_CI);
        TEST_CHECK(cfd_matcher_match(&m, "my_widget_test.c", 16, &scratch));
        cfd_matcher_destroy(&m);

        /* Explicit -s forces sensitive even on lowercase */
        TEST_CHECK(cfd_matcher_init(&m, pats_lo, 1, CFD_PAT_MODE_REGEX, CFD_CASE_SENSITIVE, false,
                                    nullptr, 0, err, sizeof(err)));
        TEST_CHECK(m.patterns[0].kind == CFD_EXEC_LITERAL);
        TEST_CHECK(cfd_matcher_match(&m, "my_widget.c", 11, &scratch));
        TEST_CHECK(!cfd_matcher_match(&m, "my_WIDGET.c", 11, &scratch));
        cfd_matcher_destroy(&m);
    }

    /* 3c. Fixed strings (-F) */
    {
        cfd_matcher_t m;
        const char *pats[] = {"[0-9]+.rs"};
        TEST_CHECK(cfd_matcher_init(&m, pats, 1, CFD_PAT_MODE_FIXED, CFD_CASE_SMART, false,
                                    nullptr, 0, err, sizeof(err)));
        TEST_CHECK(m.patterns[0].kind == CFD_EXEC_LITERAL_CI);
        TEST_CHECK(cfd_matcher_match(&m, "foo_[0-9]+.RS", 13, &scratch));
        TEST_CHECK(cfd_matcher_find_span(&m, "foo_[0-9]+.RS", 13, &scratch, &s0, &s1));
        TEST_CHECK(s0 == 4 && s1 == 13);
        TEST_CHECK(!cfd_matcher_match(&m, "foo_123.rs", 10, &scratch));
        cfd_matcher_destroy(&m);
    }

    /* 3d. Glob (-g) */
    {
        cfd_matcher_t m;
        const char *pats[] = {"*test*.c"};
        TEST_CHECK(cfd_matcher_init(&m, pats, 1, CFD_PAT_MODE_GLOB, CFD_CASE_SMART, false,
                                    nullptr, 0, err, sizeof(err)));
        TEST_CHECK(m.patterns[0].kind == CFD_EXEC_GLOB);
        TEST_CHECK(cfd_matcher_match(&m, "my_TEST_01.c", 12, &scratch));
        TEST_CHECK(cfd_matcher_find_span(&m, "my_TEST_01.c", 12, &scratch, &s0, &s1));
        TEST_CHECK(s0 == 0 && s1 == 12);
        TEST_CHECK(!cfd_matcher_match(&m, "my_test_01.c.bak", 16, &scratch));
        cfd_matcher_destroy(&m);

        /* Pure-literal glob optimizes to exact */
        const char *pats_lit[] = {"Cargo.toml"};
        TEST_CHECK(cfd_matcher_init(&m, pats_lit, 1, CFD_PAT_MODE_GLOB, CFD_CASE_SMART, false,
                                    nullptr, 0, err, sizeof(err)));
        TEST_CHECK(m.patterns[0].kind == CFD_EXEC_EXACT);
        TEST_CHECK(cfd_matcher_match(&m, "Cargo.toml", 10, &scratch));
        TEST_CHECK(!cfd_matcher_match(&m, "cargo.toml", 10, &scratch));
        TEST_CHECK(!cfd_matcher_match(&m, "myCargo.toml", 12, &scratch));
        cfd_matcher_destroy(&m);
    }

    /* 3e. Exact (--exact) */
    {
        cfd_matcher_t m;
        const char *pats[] = {"Makefile"};
        TEST_CHECK(cfd_matcher_init(&m, pats, 1, CFD_PAT_MODE_EXACT, CFD_CASE_SMART, false,
                                    nullptr, 0, err, sizeof(err)));
        TEST_CHECK(m.patterns[0].kind == CFD_EXEC_EXACT);
        TEST_CHECK(cfd_matcher_match(&m, "Makefile", 8, &scratch));
        TEST_CHECK(cfd_matcher_find_span(&m, "Makefile", 8, &scratch, &s0, &s1));
        TEST_CHECK(s0 == 0 && s1 == 8);
        TEST_CHECK(!cfd_matcher_match(&m, "Makefile.am", 11, &scratch));
        TEST_CHECK(!cfd_matcher_match(&m, "makefile", 8, &scratch));
        cfd_matcher_destroy(&m);

        const char *pats_ci[] = {"readme.md"};
        TEST_CHECK(cfd_matcher_init(&m, pats_ci, 1, CFD_PAT_MODE_EXACT, CFD_CASE_SMART, false,
                                    nullptr, 0, err, sizeof(err)));
        TEST_CHECK(m.patterns[0].kind == CFD_EXEC_EXACT_CI);
        TEST_CHECK(cfd_matcher_match(&m, "README.MD", 9, &scratch));
        TEST_CHECK(!cfd_matcher_match(&m, "sub_readme.md", 13, &scratch));
        cfd_matcher_destroy(&m);
    }

    /* 3f. Anchored regex fast paths: ^prefix, suffix$, ^exact$ */
    {
        cfd_matcher_t m;
        const char *pat_pre[] = {"^bench_"};
        TEST_CHECK(cfd_matcher_init(&m, pat_pre, 1, CFD_PAT_MODE_REGEX, CFD_CASE_SMART, false,
                                    nullptr, 0, err, sizeof(err)));
        TEST_CHECK(m.patterns[0].kind == CFD_EXEC_PREFIX_CI);
        TEST_CHECK(cfd_matcher_match(&m, "BENCH_io.c", 10, &scratch));
        TEST_CHECK(cfd_matcher_find_span(&m, "BENCH_io.c", 10, &scratch, &s0, &s1));
        TEST_CHECK(s0 == 0 && s1 == 6);
        TEST_CHECK(!cfd_matcher_match(&m, "my_bench_io.c", 13, &scratch));
        cfd_matcher_destroy(&m);

        const char *pat_suf[] = {"\\.toml$"};
        TEST_CHECK(cfd_matcher_init(&m, pat_suf, 1, CFD_PAT_MODE_REGEX, CFD_CASE_SMART, false,
                                    nullptr, 0, err, sizeof(err)));
        TEST_CHECK(m.patterns[0].kind == CFD_EXEC_SUFFIX_CI);
        TEST_CHECK(cfd_matcher_match(&m, "Cargo.TOML", 10, &scratch));
        TEST_CHECK(cfd_matcher_find_span(&m, "Cargo.TOML", 10, &scratch, &s0, &s1));
        TEST_CHECK(s0 == 5 && s1 == 10);
        TEST_CHECK(!cfd_matcher_match(&m, "Cargoxtoml", 10, &scratch));
        TEST_CHECK(!cfd_matcher_match(&m, "Cargo.toml.bak", 14, &scratch));
        cfd_matcher_destroy(&m);

        const char *pat_both[] = {"^Lib\\.rs$"};
        TEST_CHECK(cfd_matcher_init(&m, pat_both, 1, CFD_PAT_MODE_REGEX, CFD_CASE_SMART, false,
                                    nullptr, 0, err, sizeof(err)));
        TEST_CHECK(m.patterns[0].kind == CFD_EXEC_EXACT);
        TEST_CHECK(cfd_matcher_match(&m, "Lib.rs", 6, &scratch));
        TEST_CHECK(!cfd_matcher_match(&m, "lib.rs", 6, &scratch));
        TEST_CHECK(!cfd_matcher_match(&m, "myLib.rs", 8, &scratch));
        cfd_matcher_destroy(&m);
    }

    /* 3g. Suffix-class fast path: [0-9]\.rs$ and negated [^0-9]\.txt$ */
    {
        cfd_matcher_t m;
        const char *pat[] = {"[0-9]\\.rs$"};
        TEST_CHECK(cfd_matcher_init(&m, pat, 1, CFD_PAT_MODE_REGEX, CFD_CASE_SMART, false,
                                    nullptr, 0, err, sizeof(err)));
        TEST_CHECK(m.patterns[0].kind == CFD_EXEC_SUFFIX_CLASS);
        TEST_CHECK(cfd_matcher_match(&m, "test0.rs", 8, &scratch));
        TEST_CHECK(cfd_matcher_match(&m, "foo9.RS", 7, &scratch));
        TEST_CHECK(cfd_matcher_find_span(&m, "test7.rs", 8, &scratch, &s0, &s1));
        TEST_CHECK(s0 == 4 && s1 == 8);
        TEST_CHECK(!cfd_matcher_match(&m, "testa.rs", 8, &scratch));
        TEST_CHECK(!cfd_matcher_match(&m, ".rs", 3, &scratch));
        TEST_CHECK(!cfd_matcher_match(&m, "test0xrs", 8, &scratch));
        TEST_CHECK(!cfd_matcher_match(&m, "test0.rs.bak", 12, &scratch));
        cfd_matcher_destroy(&m);

        const char *pat_neg[] = {"[^0-9]\\.txt$"};
        TEST_CHECK(cfd_matcher_init(&m, pat_neg, 1, CFD_PAT_MODE_REGEX, CFD_CASE_SMART, false,
                                    nullptr, 0, err, sizeof(err)));
        TEST_CHECK(m.patterns[0].kind == CFD_EXEC_SUFFIX_CLASS);
        TEST_CHECK(cfd_matcher_match(&m, "notes_a.txt", 11, &scratch));
        TEST_CHECK(!cfd_matcher_match(&m, "notes_5.txt", 11, &scratch));
        cfd_matcher_destroy(&m);
    }

    /* Verify zero PCRE2 scratch allocations happened across all fast-path matchers */
#if defined(CFD_HAVE_PCRE2)
    TEST_CHECK(scratch.match_data == nullptr);
    TEST_CHECK(scratch.mctx == nullptr);
    TEST_CHECK(scratch.jit_stack == nullptr);
#endif

    /* 3h. Full PCRE2 regex: (foo|bar)_\d+\.c$ + invalid regex error handling */
    {
        cfd_matcher_t m;
        const char *pat[] = {"(foo|bar)_\\d+\\.c$"};
        TEST_CHECK(cfd_matcher_init(&m, pat, 1, CFD_PAT_MODE_REGEX, CFD_CASE_SMART, false,
                                    nullptr, 0, err, sizeof(err)));
        TEST_CHECK(m.patterns[0].kind == CFD_EXEC_REGEX);
        TEST_CHECK(m.uses_regex);
        TEST_CHECK(cfd_matcher_match(&m, "foo_42.c", 8, &scratch));
#if defined(CFD_HAVE_PCRE2)
        if (m.patterns[0].re != nullptr) {
            TEST_CHECK(scratch.match_data != nullptr);
            TEST_CHECK(scratch.mctx != nullptr);
        }
#endif
        TEST_CHECK(cfd_matcher_match(&m, "xx_BAR_123.C", 12, &scratch));
        TEST_CHECK(cfd_matcher_find_span(&m, "xx_bar_123.c", 12, &scratch, &s0, &s1));
        TEST_CHECK(s0 == 3 && s1 == 12);
        TEST_CHECK(!cfd_matcher_match(&m, "baz_42.c", 8, &scratch));
        TEST_CHECK(!cfd_matcher_match(&m, "foo_abc.c", 9, &scratch));
        TEST_CHECK(!cfd_matcher_match(&m, "foo_42.c.o", 10, &scratch));
        cfd_matcher_destroy(&m);

        /* Invalid regex returns false and populates err_buf */
        const char *bad_pat[] = {"([unclosed"};
        err[0] = '\0';
        bool ok = cfd_matcher_init(&m, bad_pat, 1, CFD_PAT_MODE_REGEX, CFD_CASE_SMART, false,
                                   nullptr, 0, err, sizeof(err));
        TEST_CHECK(!ok);
        TEST_CHECK(err[0] != '\0');
    }

    /* 3i. --and chained patterns */
    {
        cfd_matcher_t m;
        const char *pats[] = {"sql", "[0-9]\\.rs$", "^test_"};
        TEST_CHECK(cfd_matcher_init(&m, pats, 3, CFD_PAT_MODE_REGEX, CFD_CASE_SMART, false,
                                    nullptr, 0, err, sizeof(err)));
        TEST_CHECK(!m.match_all);
        TEST_CHECK(cfd_matcher_match(&m, "test_sql_inc1.rs", 16, &scratch));
        TEST_CHECK(!cfd_matcher_match(&m, "prod_sql_inc1.rs", 16, &scratch));
        TEST_CHECK(!cfd_matcher_match(&m, "test_nosql_inc.rs", 17, &scratch));
        TEST_CHECK(!cfd_matcher_match(&m, "test_kv_inc1.rs", 15, &scratch));
        /* Primary span corresponds to first pattern ("sql") */
        TEST_CHECK(cfd_matcher_find_span(&m, "test_sql_inc1.rs", 16, &scratch, &s0, &s1));
        TEST_CHECK(s0 == 5 && s1 == 8);
        cfd_matcher_destroy(&m);
    }

    /* 3j. Extensions (-e): short <=8B packed, long >8B, leading dot, case-insensitive */
    {
        cfd_matcher_t m;
        const char *exts[] = {"rs", ".TOML", "12345678", "typescript", ".LONGEXT99"};
        TEST_CHECK(cfd_matcher_init(&m, nullptr, 0, CFD_PAT_MODE_REGEX, CFD_CASE_SMART, false,
                                    exts, 5, err, sizeof(err)));
        /* Short <=8B packed path */
        TEST_CHECK(cfd_matcher_ext_ok(&m, "main.rs", 7));
        TEST_CHECK(cfd_matcher_ext_ok(&m, "main.RS", 7));
        TEST_CHECK(cfd_matcher_ext_ok(&m, "Cargo.toml", 10));
        TEST_CHECK(cfd_matcher_ext_ok(&m, "Cargo.ToMl", 10));
        TEST_CHECK(cfd_matcher_ext_ok(&m, "edge.12345678", 13));
        TEST_CHECK(!cfd_matcher_ext_ok(&m, "edge.1234567", 12));
        TEST_CHECK(!cfd_matcher_ext_ok(&m, "edge.123456789", 14));

        /* Long >8B fallback path */
        TEST_CHECK(cfd_matcher_ext_ok(&m, "app.typescript", 14));
        TEST_CHECK(cfd_matcher_ext_ok(&m, "app.TypeScript", 14));
        TEST_CHECK(cfd_matcher_ext_ok(&m, "data.longext99", 14));
        TEST_CHECK(cfd_matcher_ext_ok(&m, "data.LONGEXT99", 14));
        TEST_CHECK(!cfd_matcher_ext_ok(&m, "data.longext98", 14));

        /* Non-matching, missing extension, trailing dot, multi-dot */
        TEST_CHECK(!cfd_matcher_ext_ok(&m, "Makefile", 8));
        TEST_CHECK(!cfd_matcher_ext_ok(&m, "trailing.", 9));
        TEST_CHECK(!cfd_matcher_ext_ok(&m, "main.rs.bak", 11));
        TEST_CHECK(cfd_matcher_ext_ok(&m, "archive.tar.rs", 14));
        cfd_matcher_destroy(&m);

        /* Compound multi-dot extensions (-e .bar.baz, -e bar.baz.sig) */
        const char *compound_exts[] = {".bar.baz", "tar.gz"};
        TEST_CHECK(cfd_matcher_init(&m, nullptr, 0, CFD_PAT_MODE_REGEX, CFD_CASE_SMART, false,
                                    compound_exts, 2, err, sizeof(err)));
        TEST_CHECK(!m.exts_all_simple);
        TEST_CHECK(cfd_matcher_ext_ok(&m, "spam.bar.baz", 12));
        TEST_CHECK(cfd_matcher_ext_ok(&m, "SPAM.BAR.BAZ", 12));
        TEST_CHECK(!cfd_matcher_ext_ok(&m, "yolk.bar.baz.sig", 16));
        TEST_CHECK(!cfd_matcher_ext_ok(&m, ".bar.baz", 8));
        TEST_CHECK(cfd_matcher_ext_ok(&m, "pkg.tar.gz", 10));
        TEST_CHECK(!cfd_matcher_ext_ok(&m, "pkg.gz", 6));
        cfd_matcher_destroy(&m);

        /* Leading-dot files must NOT match -e .hidden */
        const char *dot_ext[] = {".hidden"};
        TEST_CHECK(cfd_matcher_init(&m, nullptr, 0, CFD_PAT_MODE_REGEX, CFD_CASE_SMART, false,
                                    dot_ext, 1, err, sizeof(err)));
        TEST_CHECK(m.exts_all_simple);
        TEST_CHECK(!cfd_matcher_ext_ok(&m, ".hidden", 7));
        TEST_CHECK(cfd_matcher_ext_ok(&m, "test.hidden", 11));
        cfd_matcher_destroy(&m);
    }

    /* 3k. Smart case with regex escapes and joint --and inline flags */
    {
        cfd_matcher_t m;
        const char *esc_lo[] = {"\\Ac"};
        TEST_CHECK(cfd_matcher_init(&m, esc_lo, 1, CFD_PAT_MODE_REGEX, CFD_CASE_SMART, false,
                                    nullptr, 0, err, sizeof(err)));
        TEST_CHECK(cfd_matcher_match(&m, "c.foo", 5, &scratch));
        TEST_CHECK(cfd_matcher_match(&m, "C.Foo2", 6, &scratch));
        cfd_matcher_destroy(&m);

        const char *esc_hi[] = {"\\AC"};
        TEST_CHECK(cfd_matcher_init(&m, esc_hi, 1, CFD_PAT_MODE_REGEX, CFD_CASE_SMART, false,
                                    nullptr, 0, err, sizeof(err)));
        TEST_CHECK(!cfd_matcher_match(&m, "c.foo", 5, &scratch));
        TEST_CHECK(cfd_matcher_match(&m, "C.Foo2", 6, &scratch));
        cfd_matcher_destroy(&m);

        /* Joint smart case: (?i)Foo disables global CI so --and bar stays case-sensitive */
        const char *joint_hi[] = {"(?i)Foo", "bar"};
        TEST_CHECK(cfd_matcher_init(&m, joint_hi, 2, CFD_PAT_MODE_REGEX, CFD_CASE_SMART, false,
                                    nullptr, 0, err, sizeof(err)));
        TEST_CHECK(cfd_matcher_match(&m, "foo-bar-1", 9, &scratch));
        TEST_CHECK(!cfd_matcher_match(&m, "foo-BAR-2", 9, &scratch));
        TEST_CHECK(!cfd_matcher_match(&m, "FOO-BAR-3", 9, &scratch));
        cfd_matcher_destroy(&m);

        const char *joint_lo[] = {"(?i)foo", "bar"};
        TEST_CHECK(cfd_matcher_init(&m, joint_lo, 2, CFD_PAT_MODE_REGEX, CFD_CASE_SMART, false,
                                    nullptr, 0, err, sizeof(err)));
        TEST_CHECK(cfd_matcher_match(&m, "foo-bar-1", 9, &scratch));
        TEST_CHECK(cfd_matcher_match(&m, "foo-BAR-2", 9, &scratch));
        TEST_CHECK(cfd_matcher_match(&m, "FOO-BAR-3", 9, &scratch));
        cfd_matcher_destroy(&m);
    }

    cfd_match_scratch_destroy(&scratch);
#if defined(CFD_HAVE_PCRE2)
    TEST_CHECK(scratch.match_data == nullptr);
    TEST_CHECK(scratch.mctx == nullptr);
    TEST_CHECK(scratch.jit_stack == nullptr);
#endif
}

/* ============================================================================
 * 4. Chase-Lev Work-Stealing Deque Tests (Single-Thread + MT TSan-Clean)
 * ============================================================================ */

static void test_deque_single(void) {
    cfd_deque_t d;
    /* Small initial capacity forces multiple doublings up to 16384 */
    TEST_CHECK(cfd_deque_init(&d, 64));

    constexpr int64_t N = 10000;
    for (int64_t i = 1; i <= N; ++i) {
        TEST_CHECK(cfd_deque_push(&d, (void *)(uintptr_t)i));
    }

    /* Pop all 10,000 in strict LIFO order */
    for (int64_t i = N; i >= 1; --i) {
        void *item = cfd_deque_pop(&d);
        TEST_CHECK_MSG((int64_t)(uintptr_t)item == i,
                       "LIFO mismatch: expected %lld got %lld",
                       (long long)i, (long long)(uintptr_t)item);
    }
    TEST_CHECK(cfd_deque_pop(&d) == nullptr);

    void *stolen = nullptr;
    TEST_CHECK(cfd_deque_steal(&d, &stolen) == CFD_STEAL_EMPTY);

    /* Interleaved push / steal (FIFO from top) / pop (LIFO from bottom) */
    for (int64_t i = 1; i <= 100; ++i) {
        TEST_CHECK(cfd_deque_push(&d, (void *)(uintptr_t)i));
    }
    for (int64_t i = 1; i <= 40; ++i) {
        void *out = nullptr;
        TEST_CHECK(cfd_deque_steal(&d, &out) == CFD_STEAL_OK);
        TEST_CHECK((int64_t)(uintptr_t)out == i);
    }
    for (int64_t i = 100; i >= 41; --i) {
        void *out = cfd_deque_pop(&d);
        TEST_CHECK((int64_t)(uintptr_t)out == i);
    }
    TEST_CHECK(cfd_deque_pop(&d) == nullptr);
    TEST_CHECK(cfd_deque_steal(&d, &stolen) == CFD_STEAL_EMPTY);

    cfd_deque_destroy(&d);
}

constexpr size_t DEQUE_MT_ITEMS = 20000;
constexpr int DEQUE_MT_THIEVES = 4;

typedef struct {
    cfd_deque_t deque;
    alignas(CFD_CACHE_LINE) _Atomic bool start;
    alignas(CFD_CACHE_LINE) _Atomic bool owner_done;
    alignas(CFD_CACHE_LINE) _Atomic uint32_t seen[DEQUE_MT_ITEMS];
    alignas(CFD_CACHE_LINE) _Atomic uint64_t total_stolen;
} deque_mt_ctx_t;

static void *thief_thread_fn(void *arg) {
    deque_mt_ctx_t *ctx = (deque_mt_ctx_t *)arg;
    while (!atomic_load_explicit(&ctx->start, memory_order_acquire)) {
        sched_yield();
    }

    uint64_t local_stolen = 0;
    for (;;) {
        void *item = nullptr;
        cfd_steal_res_t res = cfd_deque_steal(&ctx->deque, &item);
        if (res == CFD_STEAL_OK) {
            uintptr_t val = (uintptr_t)item;
            if (val >= 1 && val <= DEQUE_MT_ITEMS) {
                atomic_fetch_add_explicit(&ctx->seen[val - 1], 1u, memory_order_relaxed);
            }
            local_stolen++;
        } else if (res == CFD_STEAL_EMPTY) {
            if (atomic_load_explicit(&ctx->owner_done, memory_order_acquire)) {
                /* Re-check once after seeing owner_done to avoid any missed race */
                if (cfd_deque_steal(&ctx->deque, &item) == CFD_STEAL_OK) {
                    uintptr_t val = (uintptr_t)item;
                    if (val >= 1 && val <= DEQUE_MT_ITEMS) {
                        atomic_fetch_add_explicit(&ctx->seen[val - 1], 1u, memory_order_relaxed);
                    }
                    local_stolen++;
                    continue;
                }
                break;
            }
            sched_yield();
        }
        /* On CFD_STEAL_ABORT, retry immediately */
    }

    atomic_fetch_add_explicit(&ctx->total_stolen, local_stolen, memory_order_relaxed);
    return nullptr;
}

static void test_deque_mt(void) {
    static_assert(sizeof(deque_mt_ctx_t) % CFD_CACHE_LINE == 0,
                  "deque_mt_ctx_t size must be a multiple of cache line size");
    deque_mt_ctx_t *ctx =
        (deque_mt_ctx_t *)aligned_alloc(CFD_CACHE_LINE, sizeof(deque_mt_ctx_t));
    TEST_CHECK(ctx != nullptr);
    if (ctx == nullptr) {
        return;
    }
    memset(ctx, 0, sizeof(deque_mt_ctx_t));

    /* Small initial capacity forces concurrent buffer growth under active stealing */
    TEST_CHECK(cfd_deque_init(&ctx->deque, 64));
    atomic_init(&ctx->start, false);
    atomic_init(&ctx->owner_done, false);
    atomic_init(&ctx->total_stolen, 0);
    for (size_t i = 0; i < DEQUE_MT_ITEMS; ++i) {
        atomic_init(&ctx->seen[i], 0u);
    }

    pthread_t thieves[DEQUE_MT_THIEVES];
    for (int t = 0; t < DEQUE_MT_THIEVES; ++t) {
        int rc = pthread_create(&thieves[t], nullptr, thief_thread_fn, ctx);
        TEST_CHECK(rc == 0);
    }

    /* Release thieves and begin owner push/pop loop */
    atomic_store_explicit(&ctx->start, true, memory_order_release);

    uint64_t owner_popped = 0;
    for (size_t i = 1; i <= DEQUE_MT_ITEMS; ++i) {
        TEST_CHECK(cfd_deque_push(&ctx->deque, (void *)(uintptr_t)i));
        /* Periodically pop from bottom to stress concurrent pop vs steal races */
        if ((i & 7u) == 0u) {
            void *item = cfd_deque_pop(&ctx->deque);
            if (item != nullptr) {
                uintptr_t val = (uintptr_t)item;
                TEST_CHECK(val >= 1 && val <= DEQUE_MT_ITEMS);
                if (val >= 1 && val <= DEQUE_MT_ITEMS) {
                    atomic_fetch_add_explicit(&ctx->seen[val - 1], 1u, memory_order_relaxed);
                }
                owner_popped++;
            }
        }
    }

    /* Drain any remaining items from owner side */
    for (;;) {
        void *item = cfd_deque_pop(&ctx->deque);
        if (item == nullptr) {
            break;
        }
        uintptr_t val = (uintptr_t)item;
        TEST_CHECK(val >= 1 && val <= DEQUE_MT_ITEMS);
        if (val >= 1 && val <= DEQUE_MT_ITEMS) {
            atomic_fetch_add_explicit(&ctx->seen[val - 1], 1u, memory_order_relaxed);
        }
        owner_popped++;
    }

    /* Signal completion and wait for all thief threads */
    atomic_store_explicit(&ctx->owner_done, true, memory_order_release);
    for (int t = 0; t < DEQUE_MT_THIEVES; ++t) {
        pthread_join(thieves[t], nullptr);
    }

    /* Verify every single item [0, DEQUE_MT_ITEMS) was processed EXACTLY ONCE */
    uint64_t duplicates = 0;
    uint64_t losses = 0;
    for (size_t i = 0; i < DEQUE_MT_ITEMS; ++i) {
        uint32_t c = atomic_load_explicit(&ctx->seen[i], memory_order_relaxed);
        if (c == 0u) {
            losses++;
        } else if (c > 1u) {
            duplicates++;
        }
    }
    uint64_t stolen = atomic_load_explicit(&ctx->total_stolen, memory_order_relaxed);
    TEST_CHECK_MSG(losses == 0, "deque MT lost %llu items", (unsigned long long)losses);
    TEST_CHECK_MSG(duplicates == 0, "deque MT duplicated %llu items",
                   (unsigned long long)duplicates);
    TEST_CHECK_MSG(owner_popped + stolen == DEQUE_MT_ITEMS,
                   "deque MT total mismatch: owner=%llu stolen=%llu expected=%zu",
                   (unsigned long long)owner_popped, (unsigned long long)stolen, DEQUE_MT_ITEMS);

    printf("  [deque_mt] items=%zu owner_popped=%llu thieves_stole=%llu\n", DEQUE_MT_ITEMS,
           (unsigned long long)owner_popped, (unsigned long long)stolen);

    cfd_deque_destroy(&ctx->deque);
    free(ctx);
}

int main(void) {
    printf("Running cfd unit tests...\n");

    test_simd_exact();
    test_simd_ci_and_eq();
    test_simd_memrchr();
    test_glob();
    test_matcher();
    test_deque_single();
    test_deque_mt();

    if (g_failures == 0) {
        printf("ALL PASS (%d checks)\n", g_checks);
        return 0;
    }
    fprintf(stderr, "FAILED: %d of %d checks failed\n", g_failures, g_checks);
    return 1;
}
