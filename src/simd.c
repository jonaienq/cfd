#include "simd.h"
#include <stdio.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define CFD_SIMD_NEON 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define CFD_SIMD_AVX2 1
#elif defined(__SSE2__)
#include <emmintrin.h>
#define CFD_SIMD_SSE2 1
#endif

#if defined(CFD_SIMD_NEON)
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
#endif

bool cfd_simd_eq_ci(const char *a, const char *b_lower, size_t len) {
    size_t i = 0;
#if defined(CFD_SIMD_NEON)
    for (; i + 16 <= len; i += 16) {
        uint8x16_t va = neon_ascii_tolower(vld1q_u8((const uint8_t *)(a + i)));
        uint8x16_t vb = vld1q_u8((const uint8_t *)(b_lower + i));
        uint8x16_t eq = vceqq_u8(va, vb);
        if (vminvq_u8(eq) == 0) {
            return false;
        }
    }
#endif
    for (; i < len; ++i) {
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
#if defined(CFD_SIMD_NEON)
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
#endif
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
    size_t i = 0;

#if defined(CFD_SIMD_NEON)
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
#elif defined(CFD_SIMD_AVX2)
    if (limit >= 32) {
        __m256i vfirst = _mm256_set1_epi8((char)first);
        __m256i vlast = _mm256_set1_epi8((char)last);
        for (; i + 32 <= limit; i += 32) {
            __m256i b0 = _mm256_loadu_si256((const __m256i *)(hay + i));
            __m256i b1 = _mm256_loadu_si256((const __m256i *)(hay + i + nlen - 1));
            __m256i eq =
                _mm256_and_si256(_mm256_cmpeq_epi8(b0, vfirst), _mm256_cmpeq_epi8(b1, vlast));
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(eq);
            while (mask != 0) {
                int bit = __builtin_ctz(mask);
                const char *cand = hay + i + (size_t)bit;
                if (nlen == 2 || memcmp(cand + 1, needle + 1, nlen - 2) == 0) {
                    return cand;
                }
                mask &= mask - 1;
            }
        }
    }
#endif

    for (; i < limit; ++i) {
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
    size_t i = 0;

#if defined(CFD_SIMD_NEON)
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
                    if (nlen <= 2 || cfd_simd_eq_ci(cand + 1, needle_lower + 1, nlen - 2)) {
                        return cand;
                    }
                    mask &= (uint16_t)(mask - 1);
                }
            }
        }
    }
#endif

    for (; i < limit; ++i) {
        if (cfd_ascii_tolower((unsigned char)hay[i]) == first &&
            (nlen == 1 || cfd_ascii_tolower((unsigned char)hay[i + nlen - 1]) == last)) {
            if (nlen <= 2 || cfd_simd_eq_ci(hay + i + 1, needle_lower + 1, nlen - 2)) {
                return hay + i;
            }
        }
    }
    return nullptr;
}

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
