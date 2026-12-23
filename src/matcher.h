#pragma once

#include "common.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(CFD_HAVE_PCRE2)
#include <pcre2.h>
#endif
#if !defined(CFD_HAVE_PCRE2) || defined(CFD_PCRE2_DLOPEN)
#include <regex.h>
#endif

typedef enum : uint8_t {
    CFD_PAT_MODE_REGEX = 0,
    CFD_PAT_MODE_FIXED = 1,
    CFD_PAT_MODE_GLOB = 2,
    CFD_PAT_MODE_EXACT = 3,
} cfd_pat_mode_t;

typedef enum : uint8_t {
    CFD_CASE_SMART = 0,
    CFD_CASE_INSENSITIVE = 1,
    CFD_CASE_SENSITIVE = 2,
} cfd_case_mode_t;

typedef enum : uint8_t {
    CFD_EXEC_ALL = 0,           // always matches
    CFD_EXEC_LITERAL = 1,       // exact substring
    CFD_EXEC_LITERAL_CI = 2,    // ascii-ci substring
    CFD_EXEC_EXACT = 3,         // whole string exact
    CFD_EXEC_EXACT_CI = 4,      // whole string ci
    CFD_EXEC_PREFIX = 5,        // ^literal
    CFD_EXEC_PREFIX_CI = 6,     // ^literal (ci)
    CFD_EXEC_SUFFIX = 7,        // literal$
    CFD_EXEC_SUFFIX_CI = 8,     // literal$ (ci)
    CFD_EXEC_SUFFIX_CLASS = 9,  // [charset]literal$ (e.g. [0-9]\.rs$)
    CFD_EXEC_GLOB = 10,         // shell glob
    CFD_EXEC_REGEX = 11,        // PCRE2 JIT / POSIX regex
} cfd_exec_kind_t;

typedef struct {
    cfd_exec_kind_t kind;
    bool ci;
    bool has_slash;
    bool has_unicode_fold_ascii; // ci ASCII literal containing 'k' or 's' (U+212A / U+017F)
    char *text;                  // literal or glob string (lowercased when ci=true)
    size_t text_len;
    // For CFD_EXEC_SUFFIX_CLASS: 256-bit bitmap for preceding byte before suffix `text`
    uint64_t char_bitmap[4];
#if defined(CFD_HAVE_PCRE2)
    pcre2_code *re;
    bool jit_ok;
#endif
#if !defined(CFD_HAVE_PCRE2) || defined(CFD_PCRE2_DLOPEN)
    regex_t posix_re;
    bool posix_compiled;
#endif
} cfd_pattern_t;

// Per-thread scratch for zero-allocation regex matching
typedef struct {
#if defined(CFD_HAVE_PCRE2)
    pcre2_match_data *match_data;
    pcre2_match_context *mctx;
    pcre2_jit_stack *jit_stack;
#else
    int dummy;
#endif
} cfd_match_scratch_t;

// Fast extension filter
typedef struct {
    char *ext_lower; // without leading '.', ASCII lowercased
    size_t len;
    uint64_t packed; // packed bytes when len <= 8
} cfd_ext_entry_t;

typedef struct {
    cfd_pattern_t *patterns; // primary pattern + --and patterns
    size_t num_patterns;
    bool match_all;  // true iff num_patterns == 0 or single ALL pattern
    bool uses_regex; // true iff any pattern has kind == CFD_EXEC_REGEX
    bool full_path;  // -p

    cfd_ext_entry_t *exts;
    size_t num_exts;
    bool exts_all_simple; // true iff every ext has 1 <= len <= 8 and contains no '.'
} cfd_matcher_t;

[[nodiscard]] bool cfd_matcher_init(cfd_matcher_t *m, const char *const *raw_patterns,
                                    size_t num_patterns, cfd_pat_mode_t mode,
                                    cfd_case_mode_t case_mode, bool full_path,
                                    const char *const *raw_exts, size_t num_exts, char *err_buf,
                                    size_t err_cap);

void cfd_matcher_destroy(cfd_matcher_t *m);

void cfd_match_scratch_init(cfd_match_scratch_t *s);
void cfd_match_scratch_destroy(cfd_match_scratch_t *s);

// Returns true if `name` (len `nlen`) matches configured extensions (-e).
CFD_INLINE bool cfd_matcher_ext_ok(const cfd_matcher_t *m, const char *name, size_t nlen) {
    if (CFD_LIKELY(m->num_exts == 0)) {
        return true;
    }

    if (CFD_LIKELY(m->exts_all_simple)) {
        // Fast path: all configured extensions are single-segment (no '.') and 1..8 bytes.
        // Require at least 1 byte before '.' so dotfiles like ".hidden" have no extension.
        const char *dot = nullptr;
        for (size_t i = nlen; i > 1; --i) {
            if (name[i - 1] == '.') {
                dot = name + (i - 1);
                break;
            }
        }
        if (dot == nullptr) {
            return false;
        }
        const char *ext = dot + 1;
        size_t elen = (size_t)((name + nlen) - ext);
        if (elen == 0 || elen > 8) {
            return false;
        }
        uint64_t v = 0;
        for (size_t j = 0; j < elen; ++j) {
            v |= (uint64_t)cfd_ascii_tolower((unsigned char)ext[j]) << (j * 8);
        }
        for (size_t k = 0; k < m->num_exts; ++k) {
            if (m->exts[k].len == elen && m->exts[k].packed == v) {
                return true;
            }
        }
        return false;
    }

    // General path: supports compound multi-dot extensions (e.g. ".bar.baz", "tar.gz")
    // and extensions > 8 bytes. Matches fd's `.\.<ext>$` (at least 1 byte before '.').
    for (size_t k = 0; k < m->num_exts; ++k) {
        size_t elen = m->exts[k].len;
        if (nlen >= elen + 2 && name[nlen - elen - 1] == '.') {
            const char *ext = name + (nlen - elen);
            bool eq = true;
            for (size_t j = 0; j < elen; ++j) {
                if (cfd_ascii_tolower((unsigned char)ext[j]) !=
                    (unsigned char)m->exts[k].ext_lower[j]) {
                    eq = false;
                    break;
                }
            }
            if (eq) {
                return true;
            }
        }
    }
    return false;
}

// Returns true if `pat` contains an unescaped regex lookaround ((?=...), (?!...), (?<=...), (?<!...))
// outside character classes [...] and \Q...\E blocks.
bool cfd_regex_has_lookaround(const char *pat, size_t len);

// Match target string (either basename or full path depending on -p) against all patterns
bool cfd_matcher_match(const cfd_matcher_t *m, const char *target, size_t tlen,
                       cfd_match_scratch_t *scratch);

// Find first match span [out_start, out_end) for primary pattern (used by --color)
bool cfd_matcher_find_span(const cfd_matcher_t *m, const char *target, size_t tlen,
                           cfd_match_scratch_t *scratch, size_t *out_start, size_t *out_end);
