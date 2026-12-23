#include "matcher.h"
#include "simd.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(CFD_HAVE_PCRE2) && defined(CFD_PCRE2_DLOPEN)
#include <dlfcn.h>
#include <pthread.h>

typedef struct {
    bool loaded;
    pcre2_code *(*compile)(PCRE2_SPTR, PCRE2_SIZE, uint32_t, int *, PCRE2_SIZE *,
                           pcre2_compile_context *);
    void (*code_free)(pcre2_code *);
    int (*get_error_message)(int, PCRE2_UCHAR *, PCRE2_SIZE);
    int (*jit_compile)(pcre2_code *, uint32_t);
    int (*jit_match)(const pcre2_code *, PCRE2_SPTR, PCRE2_SIZE, PCRE2_SIZE, uint32_t,
                     pcre2_match_data *, pcre2_match_context *);
    int (*match)(const pcre2_code *, PCRE2_SPTR, PCRE2_SIZE, PCRE2_SIZE, uint32_t,
                 pcre2_match_data *, pcre2_match_context *);
    pcre2_match_data *(*match_data_create)(uint32_t, pcre2_general_context *);
    void (*match_data_free)(pcre2_match_data *);
    pcre2_match_context *(*match_context_create)(pcre2_general_context *);
    void (*match_context_free)(pcre2_match_context *);
    pcre2_jit_stack *(*jit_stack_create)(size_t, size_t, pcre2_general_context *);
    void (*jit_stack_free)(pcre2_jit_stack *);
    void (*jit_stack_assign)(pcre2_match_context *, pcre2_jit_callback, void *);
    PCRE2_SIZE *(*get_ovector_pointer)(pcre2_match_data *);
} cfd_pcre2_api_t;

static cfd_pcre2_api_t g_pcre2 = {0};
static pthread_once_t g_pcre2_once = PTHREAD_ONCE_INIT;

static bool pcre2_bind_sym(void *handle, const char *name, void *fn_slot, size_t fn_size) {
    void *sym = dlsym(handle, name);
    if (sym == nullptr || fn_size != sizeof(void *)) {
        return false;
    }
    memcpy(fn_slot, &sym, sizeof(void *));
    return true;
}

static bool pcre2_load_from_handle(void *handle, cfd_pcre2_api_t *api) {
#define CFD_LOAD_PCRE2(field, sym_name)                                                         \
    do {                                                                                        \
        if (!pcre2_bind_sym(handle, (sym_name), &api->field, sizeof(api->field))) {             \
            return false;                                                                       \
        }                                                                                       \
    } while (0)

    CFD_LOAD_PCRE2(compile, "pcre2_compile_8");
    CFD_LOAD_PCRE2(code_free, "pcre2_code_free_8");
    CFD_LOAD_PCRE2(get_error_message, "pcre2_get_error_message_8");
    CFD_LOAD_PCRE2(jit_compile, "pcre2_jit_compile_8");
    CFD_LOAD_PCRE2(jit_match, "pcre2_jit_match_8");
    CFD_LOAD_PCRE2(match, "pcre2_match_8");
    CFD_LOAD_PCRE2(match_data_create, "pcre2_match_data_create_8");
    CFD_LOAD_PCRE2(match_data_free, "pcre2_match_data_free_8");
    CFD_LOAD_PCRE2(match_context_create, "pcre2_match_context_create_8");
    CFD_LOAD_PCRE2(match_context_free, "pcre2_match_context_free_8");
    CFD_LOAD_PCRE2(jit_stack_create, "pcre2_jit_stack_create_8");
    CFD_LOAD_PCRE2(jit_stack_free, "pcre2_jit_stack_free_8");
    CFD_LOAD_PCRE2(jit_stack_assign, "pcre2_jit_stack_assign_8");
    CFD_LOAD_PCRE2(get_ovector_pointer, "pcre2_get_ovector_pointer_8");

#undef CFD_LOAD_PCRE2
    api->loaded = true;
    return true;
}

static void pcre2_load_once(void) {
    static const char *const candidates[] = {
#if defined(CFD_PCRE2_LIB_PATH)
        CFD_PCRE2_LIB_PATH,
#endif
#if defined(__APPLE__)
        "libpcre2-8.0.dylib",
        "libpcre2-8.dylib",
        "/opt/homebrew/opt/pcre2/lib/libpcre2-8.0.dylib",
        "/usr/local/opt/pcre2/lib/libpcre2-8.0.dylib",
#else
        "libpcre2-8.so.0",
        "libpcre2-8.so",
#endif
    };

    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        if (candidates[i] == nullptr || candidates[i][0] == '\0') {
            continue;
        }
        void *handle = dlopen(candidates[i], RTLD_LAZY | RTLD_LOCAL);
        if (handle == nullptr) {
            continue;
        }
        cfd_pcre2_api_t tmp = {0};
        if (pcre2_load_from_handle(handle, &tmp)) {
            g_pcre2 = tmp;
            return;
        }
        // Intentionally do not call dlclose (JIT/TSan/ASan cleanliness).
    }
}

static bool cfd_pcre2_ensure_loaded(void) {
    pthread_once(&g_pcre2_once, pcre2_load_once);
    return g_pcre2.loaded;
}

#define pcre2_fn_compile g_pcre2.compile
#define pcre2_fn_code_free g_pcre2.code_free
#define pcre2_fn_get_error_message g_pcre2.get_error_message
#define pcre2_fn_jit_compile g_pcre2.jit_compile
#define pcre2_fn_jit_match g_pcre2.jit_match
#define pcre2_fn_match g_pcre2.match
#define pcre2_fn_match_data_create g_pcre2.match_data_create
#define pcre2_fn_match_data_free g_pcre2.match_data_free
#define pcre2_fn_match_context_create g_pcre2.match_context_create
#define pcre2_fn_match_context_free g_pcre2.match_context_free
#define pcre2_fn_jit_stack_create g_pcre2.jit_stack_create
#define pcre2_fn_jit_stack_free g_pcre2.jit_stack_free
#define pcre2_fn_jit_stack_assign g_pcre2.jit_stack_assign
#define pcre2_fn_get_ovector_pointer g_pcre2.get_ovector_pointer

#elif defined(CFD_HAVE_PCRE2)

static bool cfd_pcre2_ensure_loaded(void) {
    return true;
}

#define pcre2_fn_compile pcre2_compile
#define pcre2_fn_code_free pcre2_code_free
#define pcre2_fn_get_error_message pcre2_get_error_message
#define pcre2_fn_jit_compile pcre2_jit_compile
#define pcre2_fn_jit_match pcre2_jit_match
#define pcre2_fn_match pcre2_match
#define pcre2_fn_match_data_create pcre2_match_data_create
#define pcre2_fn_match_data_free pcre2_match_data_free
#define pcre2_fn_match_context_create pcre2_match_context_create
#define pcre2_fn_match_context_free pcre2_match_context_free
#define pcre2_fn_jit_stack_create pcre2_jit_stack_create
#define pcre2_fn_jit_stack_free pcre2_jit_stack_free
#define pcre2_fn_jit_stack_assign pcre2_jit_stack_assign
#define pcre2_fn_get_ovector_pointer pcre2_get_ovector_pointer

#endif

static bool is_regex_meta(char c) {
    switch (c) {
    case '.':
    case '^':
    case '$':
    case '*':
    case '+':
    case '?':
    case '(':
    case ')':
    case '[':
    case ']':
    case '{':
    case '}':
    case '|':
    case '\\':
        return true;
    default:
        return false;
    }
}

static bool is_escaped_literal_char(char c) {
    switch (c) {
    case '.':
    case '-':
    case '_':
    case '+':
    case '*':
    case '?':
    case '^':
    case '$':
    case '(':
    case ')':
    case '[':
    case ']':
    case '{':
    case '}':
    case '|':
    case '\\':
    case '/':
        return true;
    default:
        return false;
    }
}

// Unescape a pure-literal regex slice (e.g. `foo\.rs` -> `foo.rs`). Returns false if any
// non-literal regex operator is encountered.
static bool extract_literal_slice(const char *src, size_t len, char *out, size_t *out_len) {
    size_t n = 0;
    for (size_t i = 0; i < len; ++i) {
        char c = src[i];
        if (c == '\\') {
            if (i + 1 >= len) {
                return false;
            }
            char next = src[i + 1];
            if (!is_escaped_literal_char(next)) {
                return false;
            }
            out[n++] = next;
            i++;
        } else if (is_regex_meta(c)) {
            return false;
        } else {
            out[n++] = c;
        }
    }
    out[n] = '\0';
    *out_len = n;
    return true;
}

static void bitmap_set(uint64_t bm[4], unsigned char c) {
    bm[c >> 6] |= 1ULL << (c & 63);
}

static bool bitmap_test(const uint64_t bm[4], unsigned char c) {
    return (bm[c >> 6] & (1ULL << (c & 63))) != 0;
}

// Recognize `[charclass]literal$` (such as `[0-9]\.rs$` or `[a-f]\.txt$`)
static bool try_parse_suffix_class(const char *src, size_t len, bool ci, cfd_pattern_t *p) {
    if (len < 4 || src[0] != '[' || src[len - 1] != '$') {
        return false;
    }
    // Ensure trailing $ is not escaped
    size_t bs = 0;
    for (size_t k = len - 1; k > 0 && src[k - 1] == '\\'; --k) {
        bs++;
    }
    if ((bs & 1u) != 0) {
        return false;
    }

    size_t j = 1;
    bool neg = false;
    if (j < len && src[j] == '^') {
        neg = true;
        j++;
    }
    uint64_t bm[4] = {0, 0, 0, 0};
    bool first = true;
    size_t close_pos = 0;
    while (j < len - 1) {
        if (src[j] == ']' && !first) {
            close_pos = j;
            break;
        }
        first = false;
        unsigned char c1 = (unsigned char)src[j++];
        if (c1 == '\\') {
            if (j >= len - 1 || !is_escaped_literal_char(src[j])) {
                return false;
            }
            c1 = (unsigned char)src[j++];
        }
        if (j + 1 < len - 1 && src[j] == '-' && src[j + 1] != ']') {
            j++;
            unsigned char c2 = (unsigned char)src[j++];
            if (c2 == '\\') {
                if (j >= len - 1 || !is_escaped_literal_char(src[j])) {
                    return false;
                }
                c2 = (unsigned char)src[j++];
            }
            if (c2 < c1) {
                return false;
            }
            for (unsigned c = c1; c <= c2; ++c) {
                bitmap_set(bm, (unsigned char)c);
                if (ci && c >= 'A' && c <= 'Z') {
                    bitmap_set(bm, (unsigned char)(c + 32));
                }
                if (ci && c >= 'a' && c <= 'z') {
                    bitmap_set(bm, (unsigned char)(c - 32));
                }
            }
        } else {
            bitmap_set(bm, c1);
            if (ci && c1 >= 'A' && c1 <= 'Z') {
                bitmap_set(bm, (unsigned char)(c1 + 32));
            }
            if (ci && c1 >= 'a' && c1 <= 'z') {
                bitmap_set(bm, (unsigned char)(c1 - 32));
            }
        }
    }
    if (close_pos == 0) {
        return false;
    }
    if (neg) {
        for (int w = 0; w < 4; ++w) {
            bm[w] = ~bm[w];
        }
    }

    size_t rem_len = (len - 1) - (close_pos + 1);
    char *lit = (char *)malloc(rem_len + 1);
    if (lit == nullptr) {
        return false;
    }
    size_t lit_len = 0;
    if (!extract_literal_slice(src + close_pos + 1, rem_len, lit, &lit_len)) {
        free(lit);
        return false;
    }
    if (ci) {
        for (size_t i = 0; i < lit_len; ++i) {
            lit[i] = (char)cfd_ascii_tolower((unsigned char)lit[i]);
        }
    }
    p->kind = CFD_EXEC_SUFFIX_CLASS;
    p->ci = ci;
    p->text = lit;
    p->text_len = lit_len;
    memcpy(p->char_bitmap, bm, sizeof(bm));
    return true;
}

static bool codepoint_is_upper(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') {
        return true;
    }
    // Latin-1 uppercase letters (U+00C0..U+00DE excluding U+00D7 multiplication sign)
    if (cp >= 0xC0u && cp <= 0xDEu && cp != 0xD7u) {
        return true;
    }
    return false;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return c - 'a' + 10;
    }
    if (c >= 'A' && c <= 'F') {
        return c - 'A' + 10;
    }
    return -1;
}

static bool scan_hex_escape(const char *pat, size_t len, size_t *pos, size_t fixed_digits,
                            uint32_t *out_cp) {
    size_t i = *pos;
    if (i < len && pat[i] == '{') {
        i++;
        uint32_t v = 0;
        bool any = false;
        while (i < len && pat[i] != '}') {
            int d = hex_val(pat[i]);
            if (d < 0) {
                return false;
            }
            v = (v << 4) | (uint32_t)d;
            any = true;
            i++;
        }
        if (any && i < len && pat[i] == '}') {
            *pos = i + 1;
            *out_cp = v;
            return true;
        }
        return false;
    }
    if (i + fixed_digits <= len) {
        uint32_t v = 0;
        for (size_t k = 0; k < fixed_digits; ++k) {
            int d = hex_val(pat[i + k]);
            if (d < 0) {
                return false;
            }
            v = (v << 4) | (uint32_t)d;
        }
        *pos = i + fixed_digits;
        *out_cp = v;
        return true;
    }
    return false;
}

// Inspect a backslash escape starting at pat[*pos] == '\\'.
// Advances *pos past the escape sequence and returns true if it denotes a literal uppercase char.
static bool scan_regex_escape_upper(const char *pat, size_t len, size_t *pos) {
    size_t i = *pos + 1;
    if (i >= len) {
        *pos = len;
        return false;
    }
    char c = pat[i++];
    if (c == 'x' || c == 'u' || c == 'U') {
        size_t digits = (c == 'x') ? 2 : (c == 'u' ? 4 : 8);
        uint32_t cp = 0;
        if (scan_hex_escape(pat, len, &i, digits, &cp)) {
            *pos = i;
            return codepoint_is_upper(cp);
        }
        *pos = i;
        return false;
    }
    if (c == 'p' || c == 'P') {
        if (i < len && pat[i] == '{') {
            i++;
            while (i < len && pat[i] != '}') {
                i++;
            }
            if (i < len) {
                i++;
            }
        } else if (i < len) {
            i++;
        }
        *pos = i;
        return false;
    }
    if (c == 'Q') {
        // Literal quote block \Q...\E
        while (i < len) {
            if (pat[i] == '\\' && i + 1 < len && pat[i + 1] == 'E') {
                i += 2;
                break;
            }
            unsigned char b = (unsigned char)pat[i];
            if (b >= 'A' && b <= 'Z') {
                *pos = i + 1;
                return true;
            }
            if (b == 0xC3u && i + 1 < len) {
                unsigned char b2 = (unsigned char)pat[i + 1];
                if (b2 >= 0x80u && b2 <= 0x9Eu && b2 != 0x97u) {
                    *pos = i + 2;
                    return true;
                }
            }
            i++;
        }
        *pos = i;
        return false;
    }
    // Standard regex escapes (\A, \z, \Z, \b, \B, \d, \D, \w, \W, \s, \S, \G, \K, etc.)
    // are metacharacters, not literal uppercase letters.
    *pos = i;
    return false;
}

static bool text_has_upper_utf8(const char *s, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        unsigned char b = (unsigned char)s[i];
        if (b >= 'A' && b <= 'Z') {
            return true;
        }
        if (b == 0xC3u && i + 1 < len) {
            unsigned char b2 = (unsigned char)s[i + 1];
            if (b2 >= 0x80u && b2 <= 0x9Eu && b2 != 0x97u) {
                return true;
            }
        }
    }
    return false;
}

// Match fd's AST-based smart-case uppercase detection:
// Ignore regex escapes (\A, \Z, \B, \D, \W, \S, \p{...}, \P{...}) and inline flags / group names,
// while detecting literal uppercase letters (including inside [...] and \xHH / \u{...}).
static bool regex_has_literal_upper(const char *pat, size_t len) {
    size_t i = 0;
    while (i < len) {
        unsigned char c = (unsigned char)pat[i];
        if (c == '\\') {
            if (scan_regex_escape_upper(pat, len, &i)) {
                return true;
            }
            continue;
        }
        if (c == '[') {
            // Character class: scan until matching ']'
            i++;
            if (i < len && pat[i] == '^') {
                i++;
            }
            bool first = true;
            while (i < len) {
                if (pat[i] == ']' && !first) {
                    i++;
                    break;
                }
                first = false;
                if (pat[i] == '\\') {
                    if (scan_regex_escape_upper(pat, len, &i)) {
                        return true;
                    }
                    continue;
                }
                // POSIX character class [:name:] inside [...]
                if (pat[i] == '[' && i + 1 < len && pat[i + 1] == ':') {
                    i += 2;
                    while (i + 1 < len && !(pat[i] == ':' && pat[i + 1] == ']')) {
                        i++;
                    }
                    if (i + 1 < len) {
                        i += 2;
                    }
                    continue;
                }
                unsigned char b = (unsigned char)pat[i];
                if (b >= 'A' && b <= 'Z') {
                    return true;
                }
                if (b == 0xC3u && i + 1 < len) {
                    unsigned char b2 = (unsigned char)pat[i + 1];
                    if (b2 >= 0x80u && b2 <= 0x9Eu && b2 != 0x97u) {
                        return true;
                    }
                }
                i++;
            }
            continue;
        }
        if (c == '(' && i + 1 < len && pat[i + 1] == '?') {
            i += 2;
            if (i < len && pat[i] == '#') {
                // Regex comment (?#...)
                while (i < len && pat[i] != ')') {
                    i++;
                }
                if (i < len) {
                    i++;
                }
                continue;
            }
            if (i < len && pat[i] == 'P' && i + 1 < len && pat[i + 1] == '<') {
                // Named capture (?P<name>...)
                i += 2;
                while (i < len && pat[i] != '>') {
                    i++;
                }
                if (i < len) {
                    i++;
                }
                continue;
            }
            if (i < len && pat[i] == '<' && i + 1 < len && pat[i + 1] != '=' &&
                pat[i + 1] != '!') {
                // Named capture (?<name>...)
                i++;
                while (i < len && pat[i] != '>') {
                    i++;
                }
                if (i < len) {
                    i++;
                }
                continue;
            }
            // Inline flags (?i), (?i:...), (?imsx-U:...), (?:...), (?=...), (?!...), (?<=...), (?<!...)
            while (i < len) {
                char f = pat[i];
                if (f == 'i' || f == 'm' || f == 's' || f == 'u' || f == 'U' || f == 'x' ||
                    f == 'R' || f == '-' || f == '=' || f == '!' || f == '<') {
                    i++;
                    continue;
                }
                if (f == ':' || f == ')') {
                    i++;
                }
                break;
            }
            continue;
        }
        if (c >= 'A' && c <= 'Z') {
            return true;
        }
        if (c == 0xC3u && i + 1 < len) {
            unsigned char b2 = (unsigned char)pat[i + 1];
            if (b2 >= 0x80u && b2 <= 0x9Eu && b2 != 0x97u) {
                return true;
            }
        }
        i++;
    }
    return false;
}

static bool pattern_has_upper(const char *pat, size_t len, cfd_pat_mode_t pm) {
    if (pm == CFD_PAT_MODE_REGEX) {
        return regex_has_literal_upper(pat, len);
    }
    return text_has_upper_utf8(pat, len);
}

static char *dup_lower_or_exact(const char *s, size_t len, bool lower) {
    char *out = (char *)malloc(len + 1);
    if (out == nullptr) {
        return nullptr;
    }
    if (lower) {
        for (size_t i = 0; i < len; ++i) {
            out[i] = (char)cfd_ascii_tolower((unsigned char)s[i]);
        }
    } else if (len > 0) {
        memcpy(out, s, len);
    }
    out[len] = '\0';
    return out;
}

static bool bytes_has_non_ascii(const char *s, size_t len) {
    unsigned char acc = 0;
    for (size_t i = 0; i < len; ++i) {
        acc |= (unsigned char)s[i];
    }
    return (acc & 0x80u) != 0;
}

static bool text_has_ks_lower(const char *s, size_t len) {
    return memchr(s, 'k', len) != nullptr || memchr(s, 's', len) != nullptr;
}

bool cfd_regex_has_lookaround(const char *pat, size_t len) {
    size_t i = 0;
    while (i < len) {
        char c = pat[i];
        if (c == '\\') {
            if (i + 1 < len && pat[i + 1] == 'Q') {
                i += 2;
                while (i < len) {
                    if (pat[i] == '\\' && i + 1 < len && pat[i + 1] == 'E') {
                        i += 2;
                        break;
                    }
                    i++;
                }
                continue;
            }
            i += (i + 1 < len) ? 2u : 1u;
            continue;
        }
        if (c == '[') {
            i++;
            if (i < len && pat[i] == '^') {
                i++;
            }
            bool first = true;
            while (i < len) {
                if (pat[i] == ']' && !first) {
                    i++;
                    break;
                }
                first = false;
                if (pat[i] == '\\') {
                    i += (i + 1 < len) ? 2u : 1u;
                    continue;
                }
                if (pat[i] == '[' && i + 1 < len && pat[i + 1] == ':') {
                    i += 2;
                    while (i + 1 < len && !(pat[i] == ':' && pat[i + 1] == ']')) {
                        i++;
                    }
                    if (i + 1 < len) {
                        i += 2;
                    }
                    continue;
                }
                i++;
            }
            continue;
        }
        if (c == '(' && i + 2 < len && pat[i + 1] == '?') {
            char n = pat[i + 2];
            if (n == '=' || n == '!') {
                return true;
            }
            if (n == '<' && i + 3 < len && (pat[i + 3] == '=' || pat[i + 3] == '!')) {
                return true;
            }
            if (n == '#') {
                i += 3;
                while (i < len && pat[i] != ')') {
                    i++;
                }
                if (i < len) {
                    i++;
                }
                continue;
            }
        }
        i++;
    }
    return false;
}

static bool compile_pcre2_raw(cfd_pattern_t *p, const char *raw, size_t len, bool ci,
                              char *err_buf, size_t err_cap) {
    p->kind = CFD_EXEC_REGEX;
#if defined(CFD_HAVE_PCRE2)
    if (cfd_pcre2_ensure_loaded()) {
        uint32_t opts = PCRE2_UTF | PCRE2_UCP | PCRE2_DOTALL;
        if (ci) {
            opts |= PCRE2_CASELESS;
        }
        int errcode = 0;
        PCRE2_SIZE erroff = 0;
        p->re = pcre2_fn_compile((PCRE2_SPTR)raw, len, opts, &errcode, &erroff, nullptr);
        if (p->re == nullptr && errcode <= PCRE2_ERROR_UTF8_ERR1 &&
            errcode >= PCRE2_ERROR_UTF8_ERR21) {
            // Retry without PCRE2_UTF/PCRE2_UCP for raw non-UTF-8 byte patterns
            opts &= ~(PCRE2_UTF | PCRE2_UCP);
            p->re = pcre2_fn_compile((PCRE2_SPTR)raw, len, opts, &errcode, &erroff, nullptr);
        }
        if (p->re == nullptr) {
            if (err_buf != nullptr && err_cap > 0) {
                PCRE2_UCHAR msg[128];
                pcre2_fn_get_error_message(errcode, msg, sizeof(msg));
                snprintf(err_buf, err_cap, "invalid regex '%s' at offset %zu: %s", raw,
                         (size_t)erroff, (const char *)msg);
            }
            return false;
        }
        p->jit_ok = (pcre2_fn_jit_compile(p->re, PCRE2_JIT_COMPLETE) == 0);
        return true;
    }
#else
    (void)len;
#endif
#if !defined(CFD_HAVE_PCRE2) || defined(CFD_PCRE2_DLOPEN)
    int flags = REG_EXTENDED | (ci ? REG_ICASE : 0);
    int rc = regcomp(&p->posix_re, raw, flags);
    if (rc != 0) {
        if (err_buf != nullptr && err_cap > 0) {
            char msg[128];
            regerror(rc, &p->posix_re, msg, sizeof(msg));
            snprintf(err_buf, err_cap, "invalid regex '%s': %s", raw, msg);
        }
        return false;
    }
    p->posix_compiled = true;
    return true;
#else
    return false;
#endif
}

static bool compile_escaped_pcre2(cfd_pattern_t *p, const char *raw, size_t len, bool anchor_start,
                                  bool anchor_end, bool ci, char *err_buf, size_t err_cap) {
    bool use_pcre2 = false;
#if defined(CFD_HAVE_PCRE2)
    use_pcre2 = cfd_pcre2_ensure_loaded();
#endif
    // Worst case: every byte escaped (2 * len) + \A (2) + \z (2) + NUL (1)
    size_t cap = len * 2u + 5u;
    char *esc = (char *)malloc(cap);
    if (esc == nullptr) {
        return false;
    }
    size_t n = 0;
    if (anchor_start) {
        if (use_pcre2) {
            esc[n++] = '\\';
            esc[n++] = 'A';
        } else {
            esc[n++] = '^';
        }
    }
    for (size_t i = 0; i < len; ++i) {
        if (is_regex_meta(raw[i])) {
            esc[n++] = '\\';
        }
        esc[n++] = raw[i];
    }
    if (anchor_end) {
        if (use_pcre2) {
            esc[n++] = '\\';
            esc[n++] = 'z';
        } else {
            esc[n++] = '$';
        }
    }
    esc[n] = '\0';
    bool ok = compile_pcre2_raw(p, esc, n, ci, err_buf, err_cap);
    free(esc);
    return ok;
}

static bool compile_one_pattern(cfd_pattern_t *p, const char *raw, cfd_pat_mode_t mode, bool ci,
                                char *err_buf, size_t err_cap) {
    memset(p, 0, sizeof(*p));
    size_t len = strlen(raw);
    p->has_slash = memchr(raw, '/', len) != nullptr;
    p->ci = ci;

    if (len == 0 && mode != CFD_PAT_MODE_EXACT) {
        p->kind = CFD_EXEC_ALL;
        return true;
    }

    bool non_ascii = bytes_has_non_ascii(raw, len);

    if (mode == CFD_PAT_MODE_EXACT) {
        if (ci && non_ascii) {
            return compile_escaped_pcre2(p, raw, len, true, true, true, err_buf, err_cap);
        }
        p->kind = ci ? CFD_EXEC_EXACT_CI : CFD_EXEC_EXACT;
        p->text = dup_lower_or_exact(raw, len, ci);
        p->text_len = len;
        if (p->text == nullptr) {
            return false;
        }
        p->has_unicode_fold_ascii = ci && text_has_ks_lower(p->text, len);
        return true;
    }

    if (mode == CFD_PAT_MODE_FIXED) {
        if (ci && non_ascii) {
            return compile_escaped_pcre2(p, raw, len, false, false, true, err_buf, err_cap);
        }
        p->kind = ci ? CFD_EXEC_LITERAL_CI : CFD_EXEC_LITERAL;
        p->text = dup_lower_or_exact(raw, len, ci);
        p->text_len = len;
        if (p->text == nullptr) {
            return false;
        }
        p->has_unicode_fold_ascii = ci && text_has_ks_lower(p->text, len);
        return true;
    }

    if (mode == CFD_PAT_MODE_GLOB) {
        if (!cfd_glob_validate(raw, len, err_buf, err_cap)) {
            return false;
        }
        // Optimize pure-literal globs with no wildcards into exact match
        bool has_glob_meta = false;
        for (size_t i = 0; i < len; ++i) {
            if (raw[i] == '*' || raw[i] == '?' || raw[i] == '[' || raw[i] == '{' || raw[i] == '}' ||
                raw[i] == '\\') {
                has_glob_meta = true;
                break;
            }
        }
        if (!has_glob_meta) {
            if (ci && non_ascii) {
                return compile_escaped_pcre2(p, raw, len, true, true, true, err_buf, err_cap);
            }
            p->kind = ci ? CFD_EXEC_EXACT_CI : CFD_EXEC_EXACT;
            p->text = dup_lower_or_exact(raw, len, ci);
            p->text_len = len;
            if (p->text == nullptr) {
                return false;
            }
            p->has_unicode_fold_ascii = ci && text_has_ks_lower(p->text, len);
            return true;
        }
        p->kind = CFD_EXEC_GLOB;
        p->text = dup_lower_or_exact(raw, len, false);
        p->text_len = len;
        return p->text != nullptr;
    }

    // CFD_PAT_MODE_REGEX: refuse lookarounds (matches fd & bfd)
    if (cfd_regex_has_lookaround(raw, len)) {
        if (err_buf != nullptr && err_cap > 0) {
            snprintf(err_buf, err_cap,
                     "regex: lookaround is not supported (use -g or -F for a literal)");
        }
        return false;
    }

    // Aggressively specialize common pure-ASCII fast patterns!
    // When ci=true and pattern contains non-ASCII UTF-8, route directly to PCRE2 UCP case-folding.
    if (!(ci && non_ascii)) {
        char *tmp = (char *)malloc(len + 1);
        if (tmp == nullptr) {
            return false;
        }

        bool anchored_start = (len > 0 && raw[0] == '^');
        bool anchored_end = false;
        if (len > 0 && raw[len - 1] == '$') {
            size_t bs = 0;
            for (size_t k = len - 1; k > 0 && raw[k - 1] == '\\'; --k) {
                bs++;
            }
            anchored_end = ((bs & 1u) == 0);
        }

        const char *inner = raw + (anchored_start ? 1 : 0);
        size_t inner_len = len - (anchored_start ? 1 : 0) - (anchored_end ? 1 : 0);
        size_t lit_len = 0;

        if (extract_literal_slice(inner, inner_len, tmp, &lit_len)) {
            if (ci) {
                for (size_t i = 0; i < lit_len; ++i) {
                    tmp[i] = (char)cfd_ascii_tolower((unsigned char)tmp[i]);
                }
            }
            p->text = tmp;
            p->text_len = lit_len;
            p->has_unicode_fold_ascii = ci && text_has_ks_lower(tmp, lit_len);
            if (anchored_start && anchored_end) {
                p->kind = ci ? CFD_EXEC_EXACT_CI : CFD_EXEC_EXACT;
            } else if (anchored_start) {
                p->kind = ci ? CFD_EXEC_PREFIX_CI : CFD_EXEC_PREFIX;
            } else if (anchored_end) {
                p->kind = ci ? CFD_EXEC_SUFFIX_CI : CFD_EXEC_SUFFIX;
            } else if (lit_len == 0) {
                p->kind = CFD_EXEC_ALL;
            } else {
                p->kind = ci ? CFD_EXEC_LITERAL_CI : CFD_EXEC_LITERAL;
            }
            return true;
        }
        free(tmp);

        // Check `[charclass]literal$` specialization (e.g., `[0-9]\.rs$`)
        if (try_parse_suffix_class(raw, len, ci, p)) {
            return true;
        }
    }

    // General regex -> PCRE2 JIT (or POSIX regex fallback)
    return compile_pcre2_raw(p, raw, len, ci, err_buf, err_cap);
}

bool cfd_matcher_init(cfd_matcher_t *m, const char *const *raw_patterns, size_t num_patterns,
                      cfd_pat_mode_t mode, cfd_case_mode_t case_mode, bool full_path,
                      const char *const *raw_exts, size_t num_exts, char *err_buf, size_t err_cap) {
    memset(m, 0, sizeof(*m));
    m->full_path = full_path;

    if (num_patterns > 0) {
        // Compute smart case jointly across ALL patterns (primary + --and) to match fd
        bool global_ci = false;
        if (case_mode == CFD_CASE_INSENSITIVE) {
            global_ci = true;
        } else if (case_mode == CFD_CASE_SENSITIVE) {
            global_ci = false;
        } else {
            global_ci = true;
            for (size_t i = 0; i < num_patterns; ++i) {
                if (pattern_has_upper(raw_patterns[i], strlen(raw_patterns[i]), mode)) {
                    global_ci = false;
                    break;
                }
            }
        }

        m->patterns = (cfd_pattern_t *)calloc(num_patterns, sizeof(cfd_pattern_t));
        if (m->patterns == nullptr) {
            return false;
        }
        m->num_patterns = num_patterns;
        bool all_trivial = true;
        bool uses_regex = false;
        for (size_t i = 0; i < num_patterns; ++i) {
            if (!compile_one_pattern(&m->patterns[i], raw_patterns[i], mode, global_ci, err_buf,
                                     err_cap)) {
                cfd_matcher_destroy(m);
                return false;
            }
            if (m->patterns[i].kind != CFD_EXEC_ALL) {
                all_trivial = false;
            }
            if (m->patterns[i].kind == CFD_EXEC_REGEX) {
                uses_regex = true;
            }
        }
        m->match_all = all_trivial;
        m->uses_regex = uses_regex;
    } else {
        m->match_all = true;
    }

    if (num_exts > 0) {
        m->exts = (cfd_ext_entry_t *)calloc(num_exts, sizeof(cfd_ext_entry_t));
        if (m->exts == nullptr) {
            cfd_matcher_destroy(m);
            return false;
        }
        m->num_exts = num_exts;
        bool all_simple = true;
        for (size_t i = 0; i < num_exts; ++i) {
            const char *e = raw_exts[i];
            while (e[0] == '.') {
                e++;
            }
            size_t elen = strlen(e);
            m->exts[i].ext_lower = dup_lower_or_exact(e, elen, true);
            if (m->exts[i].ext_lower == nullptr) {
                cfd_matcher_destroy(m);
                return false;
            }
            m->exts[i].len = elen;
            if (elen == 0 || elen > 8 || memchr(e, '.', elen) != nullptr) {
                all_simple = false;
            } else {
                uint64_t v = 0;
                for (size_t j = 0; j < elen; ++j) {
                    v |= (uint64_t)(unsigned char)m->exts[i].ext_lower[j] << (j * 8);
                }
                m->exts[i].packed = v;
            }
        }
        m->exts_all_simple = all_simple;
    }

    return true;
}

void cfd_matcher_destroy(cfd_matcher_t *m) {
    if (m->patterns != nullptr) {
        for (size_t i = 0; i < m->num_patterns; ++i) {
            free(m->patterns[i].text);
#if defined(CFD_HAVE_PCRE2)
            if (m->patterns[i].re != nullptr) {
                pcre2_fn_code_free(m->patterns[i].re);
            }
#endif
#if !defined(CFD_HAVE_PCRE2) || defined(CFD_PCRE2_DLOPEN)
            if (m->patterns[i].posix_compiled) {
                regfree(&m->patterns[i].posix_re);
            }
#endif
        }
        free(m->patterns);
    }
    if (m->exts != nullptr) {
        for (size_t i = 0; i < m->num_exts; ++i) {
            free(m->exts[i].ext_lower);
        }
        free(m->exts);
    }
    memset(m, 0, sizeof(*m));
}

void cfd_match_scratch_init(cfd_match_scratch_t *s) {
    memset(s, 0, sizeof(*s));
}

#if defined(CFD_HAVE_PCRE2)
CFD_COLD static bool ensure_pcre2_scratch(cfd_match_scratch_t *s) {
    if (s->match_data == nullptr) {
        s->match_data = pcre2_fn_match_data_create(16, nullptr);
        if (s->match_data == nullptr) {
            return false;
        }
    }
    if (s->mctx == nullptr) {
        s->mctx = pcre2_fn_match_context_create(nullptr);
    }
    if (s->jit_stack == nullptr) {
        s->jit_stack = pcre2_fn_jit_stack_create(32 * 1024, 512 * 1024, nullptr);
        if (s->mctx != nullptr && s->jit_stack != nullptr) {
            pcre2_fn_jit_stack_assign(s->mctx, nullptr, s->jit_stack);
        }
    }
    return true;
}
#endif

void cfd_match_scratch_destroy(cfd_match_scratch_t *s) {
#if defined(CFD_HAVE_PCRE2)
    if (s->match_data != nullptr) {
        pcre2_fn_match_data_free(s->match_data);
    }
    if (s->mctx != nullptr) {
        pcre2_fn_match_context_free(s->mctx);
    }
    if (s->jit_stack != nullptr) {
        pcre2_fn_jit_stack_free(s->jit_stack);
    }
#endif
    memset(s, 0, sizeof(*s));
}

// Cold Unicode case-fold fallback for pure-ASCII ci patterns containing 'k' or 's'
// when target contains UTF-8 Kelvin sign U+212A (E2 84 AA -> 'k') or long s U+017F (C5 BF -> 's').
CFD_COLD static bool match_unicode_ks_fallback(const cfd_pattern_t *p, const char *target,
                                               size_t tlen, size_t *out_start, size_t *out_end) {
    char stack_folded[512];
    uint32_t stack_offs[513];
    char *folded = stack_folded;
    uint32_t *offs = stack_offs;
    if (tlen >= sizeof(stack_folded)) {
        folded = (char *)malloc(tlen + 1);
        offs = (uint32_t *)malloc((tlen + 1) * sizeof(uint32_t));
        if (folded == nullptr || offs == nullptr) {
            free(folded);
            free(offs);
            return false;
        }
    }

    size_t flen = 0;
    bool changed = false;
    for (size_t i = 0; i < tlen;) {
        unsigned char b0 = (unsigned char)target[i];
        if (b0 == 0xE2u && i + 2 < tlen && (unsigned char)target[i + 1] == 0x84u &&
            (unsigned char)target[i + 2] == 0xAAu) {
            offs[flen] = (uint32_t)i;
            folded[flen++] = 'k';
            i += 3;
            changed = true;
        } else if (b0 == 0xC5u && i + 1 < tlen && (unsigned char)target[i + 1] == 0xBFu) {
            offs[flen] = (uint32_t)i;
            folded[flen++] = 's';
            i += 2;
            changed = true;
        } else {
            offs[flen] = (uint32_t)i;
            folded[flen++] = (char)cfd_ascii_tolower(b0);
            i++;
        }
    }
    offs[flen] = (uint32_t)tlen;
    folded[flen] = '\0';

    bool ok = false;
    size_t fstart = 0;
    size_t fend = 0;
    if (changed) {
        switch (p->kind) {
        case CFD_EXEC_LITERAL_CI: {
            const char *hit = cfd_simd_find_exact(folded, flen, p->text, p->text_len);
            if (hit != nullptr) {
                fstart = (size_t)(hit - folded);
                fend = fstart + p->text_len;
                ok = true;
            }
            break;
        }
        case CFD_EXEC_EXACT_CI:
            if (flen == p->text_len && memcmp(folded, p->text, flen) == 0) {
                fstart = 0;
                fend = flen;
                ok = true;
            }
            break;
        case CFD_EXEC_PREFIX_CI:
            if (flen >= p->text_len && memcmp(folded, p->text, p->text_len) == 0) {
                fstart = 0;
                fend = p->text_len;
                ok = true;
            }
            break;
        case CFD_EXEC_SUFFIX_CI:
            if (flen >= p->text_len &&
                memcmp(folded + flen - p->text_len, p->text, p->text_len) == 0) {
                fstart = flen - p->text_len;
                fend = flen;
                ok = true;
            }
            break;
        default:
            break;
        }
    }

    if (ok && out_start != nullptr) {
        *out_start = (size_t)offs[fstart];
        *out_end = (size_t)offs[fend];
    }

    if (folded != stack_folded) {
        free(folded);
        free(offs);
    }
    return ok;
}

static bool match_single(const cfd_pattern_t *p, const char *target, size_t tlen,
                         cfd_match_scratch_t *scratch, size_t *out_start, size_t *out_end) {
    switch (p->kind) {
    case CFD_EXEC_ALL:
        if (out_start) {
            *out_start = 0;
            *out_end = 0;
        }
        return true;

    case CFD_EXEC_LITERAL: {
        const char *hit = cfd_simd_find_exact(target, tlen, p->text, p->text_len);
        if (hit == nullptr) {
            return false;
        }
        if (out_start) {
            *out_start = (size_t)(hit - target);
            *out_end = *out_start + p->text_len;
        }
        return true;
    }

    case CFD_EXEC_LITERAL_CI: {
        const char *hit = cfd_simd_find_ci(target, tlen, p->text, p->text_len);
        if (hit == nullptr) {
            if (CFD_UNLIKELY(p->has_unicode_fold_ascii && bytes_has_non_ascii(target, tlen))) {
                return match_unicode_ks_fallback(p, target, tlen, out_start, out_end);
            }
            return false;
        }
        if (out_start) {
            *out_start = (size_t)(hit - target);
            *out_end = *out_start + p->text_len;
        }
        return true;
    }

    case CFD_EXEC_EXACT:
        if (tlen != p->text_len || memcmp(target, p->text, tlen) != 0) {
            return false;
        }
        if (out_start) {
            *out_start = 0;
            *out_end = tlen;
        }
        return true;

    case CFD_EXEC_EXACT_CI:
        if (tlen != p->text_len || !cfd_simd_eq_ci(target, p->text, tlen)) {
            if (CFD_UNLIKELY(p->has_unicode_fold_ascii && bytes_has_non_ascii(target, tlen))) {
                return match_unicode_ks_fallback(p, target, tlen, out_start, out_end);
            }
            return false;
        }
        if (out_start) {
            *out_start = 0;
            *out_end = tlen;
        }
        return true;

    case CFD_EXEC_PREFIX:
        if (tlen < p->text_len || memcmp(target, p->text, p->text_len) != 0) {
            return false;
        }
        if (out_start) {
            *out_start = 0;
            *out_end = p->text_len;
        }
        return true;

    case CFD_EXEC_PREFIX_CI:
        if (tlen < p->text_len || !cfd_simd_eq_ci(target, p->text, p->text_len)) {
            if (CFD_UNLIKELY(p->has_unicode_fold_ascii && bytes_has_non_ascii(target, tlen))) {
                return match_unicode_ks_fallback(p, target, tlen, out_start, out_end);
            }
            return false;
        }
        if (out_start) {
            *out_start = 0;
            *out_end = p->text_len;
        }
        return true;

    case CFD_EXEC_SUFFIX:
        if (tlen < p->text_len || memcmp(target + tlen - p->text_len, p->text, p->text_len) != 0) {
            return false;
        }
        if (out_start) {
            *out_start = tlen - p->text_len;
            *out_end = tlen;
        }
        return true;

    case CFD_EXEC_SUFFIX_CI:
        if (tlen < p->text_len || !cfd_simd_eq_ci(target + tlen - p->text_len, p->text, p->text_len)) {
            if (CFD_UNLIKELY(p->has_unicode_fold_ascii && bytes_has_non_ascii(target, tlen))) {
                return match_unicode_ks_fallback(p, target, tlen, out_start, out_end);
            }
            return false;
        }
        if (out_start) {
            *out_start = tlen - p->text_len;
            *out_end = tlen;
        }
        return true;

    case CFD_EXEC_SUFFIX_CLASS: {
        size_t need = p->text_len + 1;
        if (tlen < need) {
            return false;
        }
        unsigned char pre = (unsigned char)target[tlen - need];
        if (!bitmap_test(p->char_bitmap, pre)) {
            return false;
        }
        const char *suf = target + tlen - p->text_len;
        bool ok = p->ci ? cfd_simd_eq_ci(suf, p->text, p->text_len)
                        : (memcmp(suf, p->text, p->text_len) == 0);
        if (!ok) {
            return false;
        }
        if (out_start) {
            *out_start = tlen - need;
            *out_end = tlen;
        }
        return true;
    }

    case CFD_EXEC_GLOB: {
        bool ok = cfd_glob_match(p->text, p->text_len, target, tlen, p->ci, true);
        if (ok && out_start) {
            *out_start = 0;
            *out_end = tlen;
        }
        return ok;
    }

    case CFD_EXEC_REGEX: {
#if defined(CFD_HAVE_PCRE2)
        if (CFD_LIKELY(p->re != nullptr)) {
            if (CFD_UNLIKELY(scratch == nullptr)) {
                return false;
            }
            if (CFD_UNLIKELY(scratch->match_data == nullptr)) {
                if (!ensure_pcre2_scratch(scratch)) {
                    return false;
                }
            }
            bool ascii = !bytes_has_non_ascii(target, tlen);
            int rc;
            if (ascii && p->jit_ok) {
                rc = pcre2_fn_jit_match(p->re, (PCRE2_SPTR)target, tlen, 0, PCRE2_NO_UTF_CHECK,
                                        scratch->match_data, scratch->mctx);
            } else {
                rc = pcre2_fn_match(p->re, (PCRE2_SPTR)target, tlen, 0,
                                    ascii ? PCRE2_NO_UTF_CHECK : 0, scratch->match_data,
                                    scratch->mctx);
            }
            if (rc < 0) {
                return false;
            }
            if (out_start) {
                PCRE2_SIZE *ov = pcre2_fn_get_ovector_pointer(scratch->match_data);
                *out_start = (size_t)ov[0];
                *out_end = (size_t)ov[1];
            }
            return true;
        }
#endif
#if !defined(CFD_HAVE_PCRE2) || defined(CFD_PCRE2_DLOPEN)
        if (!p->posix_compiled) {
            return false;
        }
        // POSIX regex requires NUL-terminated string
        char stack_buf[512];
        char *buf = stack_buf;
        if (tlen >= sizeof(stack_buf)) {
            buf = (char *)malloc(tlen + 1);
            if (buf == nullptr) {
                return false;
            }
        }
        if (tlen > 0) {
            memcpy(buf, target, tlen);
        }
        buf[tlen] = '\0';
        regmatch_t rm;
        int rc = regexec(&p->posix_re, buf, 1, &rm, 0);
        if (buf != stack_buf) {
            free(buf);
        }
        if (rc != 0) {
            return false;
        }
        if (out_start && rm.rm_so >= 0 && rm.rm_eo >= rm.rm_so) {
            *out_start = (size_t)rm.rm_so;
            *out_end = (size_t)rm.rm_eo;
        }
        return true;
#else
        return false;
#endif
    }
    }
    return false;
}

bool cfd_matcher_match(const cfd_matcher_t *m, const char *target, size_t tlen,
                       cfd_match_scratch_t *scratch) {
    if (CFD_LIKELY(m->match_all)) {
        return true;
    }
    for (size_t i = 0; i < m->num_patterns; ++i) {
        if (!match_single(&m->patterns[i], target, tlen, scratch, nullptr, nullptr)) {
            return false;
        }
    }
    return true;
}

bool cfd_matcher_find_span(const cfd_matcher_t *m, const char *target, size_t tlen,
                           cfd_match_scratch_t *scratch, size_t *out_start, size_t *out_end) {
    if (m->match_all || m->num_patterns == 0) {
        *out_start = 0;
        *out_end = 0;
        return false;
    }
    return match_single(&m->patterns[0], target, tlen, scratch, out_start, out_end);
}
