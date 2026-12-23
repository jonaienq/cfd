#include "ignore.h"
#include "simd.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

constexpr size_t CFD_IGNORE_MAX_FILE_BYTES = 16ULL * 1024ULL * 1024ULL;
constexpr size_t CFD_IGNORE_MAX_PARENTS = 128;

typedef enum : uint8_t {
    RULE_EXACT_NAME = 0,
    RULE_EXT_SIMPLE = 1, // *.ext where ext has no '.' or glob chars
    RULE_PREFIX_NAME = 2,
    RULE_SUFFIX_NAME = 3,
    RULE_CONTAINS_NAME = 4,
    RULE_GLOB_NAME = 5,
    RULE_EXACT_PATH = 6,
    RULE_GLOB_PATH = 7,
} cfd_rule_kind_t;

typedef struct {
    const char *pat;
    uint32_t pat_len;
    int32_t rule_idx;
    cfd_rule_kind_t kind;
    bool negated;
    bool dir_only;
} cfd_misc_rule_t;

typedef struct {
    uint64_t hash; // 0 == empty slot; non-zero hashes map 0 -> 1
    const char *key;
    uint32_t key_len;
    int32_t file_idx; // highest rule_idx matching non-dirs (-1 if none)
    int32_t dir_idx;  // highest rule_idx matching dirs (-1 if none)
    bool file_neg;
    bool dir_neg;
} cfd_ht_slot_t;

typedef struct {
    cfd_ht_slot_t *slots;
    uint32_t mask; // cap - 1
    uint32_t count;
} cfd_ht_t;

typedef struct {
    cfd_ht_t exact_ht; // RULE_EXACT_NAME O(1) table
    cfd_ht_t ext_ht;   // RULE_EXT_SIMPLE (*.ext) O(1) table
    cfd_misc_rule_t *misc;
    uint32_t num_misc;
    uint32_t total_rules;
    bool has_anchored;
    bool has_negation;
    bool has_any;
} cfd_ruleset_t;

struct cfd_ignore_ctx {
    cfd_arena_t arena;
    bool no_ignore;
    bool no_ignore_vcs;
    bool no_ignore_parent;
    bool no_global_ignore_file;
    bool require_git;
    bool show_errors;
    bool disabled;
    bool any_file_negation;
    bool has_anchored_global;

    char cwd[PATH_MAX];
    size_t cwd_len;

    cfd_ruleset_t cli_excludes;
    cfd_ruleset_t global_gitignore;
    cfd_ruleset_t global_fdignore;
    cfd_ruleset_t *ignore_files;
    size_t num_ignore_files;
};

struct cfd_ignore_frame {
    // Isolate mutable atomic refcount on its own cache line to prevent false sharing
    // with worker threads reading immutable rulesets on Apple Silicon (128B lines).
    alignas(CFD_CACHE_LINE) _Atomic uint32_t refcount;

    alignas(CFD_CACHE_LINE) struct cfd_ignore_frame *parent;
    // Direct tier heads and previous-with-tier pointers for O(1) empty-tier skipping
    const struct cfd_ignore_frame *top_fdignore;
    const struct cfd_ignore_frame *top_ignore;
    const struct cfd_ignore_frame *top_gitignore;
    const struct cfd_ignore_frame *top_git_exclude;

    const struct cfd_ignore_frame *prev_fdignore;
    const struct cfd_ignore_frame *prev_ignore;
    const struct cfd_ignore_frame *prev_gitignore;
    const struct cfd_ignore_frame *prev_git_exclude;

    // For frames BELOW search root: directory relative to search root (no leading/trailing '/')
    const char *dir_rel;
    uint32_t dir_rel_len;

    // For frames ABOVE search root: search root's path relative to this frame's dir (ends with '/')
    const char *prefix_from_owner;
    uint32_t prefix_len;

    // For --ignore-file: search root's path relative to search CWD (ends with '/' when non-empty)
    const char *cwd_prefix;
    uint32_t cwd_prefix_len;

    bool in_git;
    bool is_git_root;
    bool has_negation;
    bool chain_has_anchored;

    cfd_ruleset_t fdignore;
    cfd_ruleset_t ignore;
    cfd_ruleset_t gitignore;
    cfd_ruleset_t git_exclude;

    cfd_arena_t arena;
};

// Hash helper ensuring 0 is reserved for empty slots
CFD_INLINE uint64_t ht_hash(const char *s, size_t len) {
    uint64_t h = cfd_hash_bytes(s, len);
    return h == 0 ? 1 : h;
}

static bool ht_init(cfd_arena_t *arena, cfd_ht_t *ht, uint32_t expected_entries) {
    if (expected_entries == 0) {
        *ht = (cfd_ht_t){0};
        return true;
    }
    uint32_t cap = 8;
    while (cap < expected_entries * 2u && cap < (1u << 24)) {
        cap <<= 1;
    }
    cfd_ht_slot_t *slots =
        (cfd_ht_slot_t *)cfd_arena_alloc_aligned(arena, (size_t)cap * sizeof(cfd_ht_slot_t), 16);
    if (slots == nullptr) {
        return false;
    }
    memset(slots, 0, (size_t)cap * sizeof(cfd_ht_slot_t));
    ht->slots = slots;
    ht->mask = cap - 1;
    ht->count = 0;
    return true;
}

static void ht_insert(cfd_ht_t *ht, const char *key, uint32_t key_len, int32_t rule_idx,
                      bool negated, bool dir_only) {
    if (ht->slots == nullptr) {
        return;
    }
    uint64_t h = ht_hash(key, key_len);
    uint32_t idx = (uint32_t)h & ht->mask;
    for (;;) {
        cfd_ht_slot_t *slot = &ht->slots[idx];
        if (slot->hash == 0) {
            slot->hash = h;
            slot->key = key;
            slot->key_len = key_len;
            slot->dir_idx = rule_idx;
            slot->dir_neg = negated;
            if (!dir_only) {
                slot->file_idx = rule_idx;
                slot->file_neg = negated;
            } else {
                slot->file_idx = -1;
                slot->file_neg = false;
            }
            ht->count++;
            return;
        }
        if (slot->hash == h && slot->key_len == key_len && memcmp(slot->key, key, key_len) == 0) {
            // Later rule_idx overwrites earlier rule_idx for dirs (and for files if !dir_only)
            if (rule_idx > slot->dir_idx) {
                slot->dir_idx = rule_idx;
                slot->dir_neg = negated;
            }
            if (!dir_only && rule_idx > slot->file_idx) {
                slot->file_idx = rule_idx;
                slot->file_neg = negated;
            }
            return;
        }
        idx = (idx + 1) & ht->mask;
    }
}

CFD_INLINE bool ht_lookup(const cfd_ht_t *ht, const char *key, uint32_t key_len, uint64_t h,
                          bool is_dir, int32_t *out_idx, bool *out_neg) {
    if (ht->slots == nullptr) {
        return false;
    }
    uint32_t idx = (uint32_t)h & ht->mask;
    for (;;) {
        const cfd_ht_slot_t *slot = &ht->slots[idx];
        if (slot->hash == 0) {
            return false;
        }
        if (slot->hash == h && slot->key_len == key_len && memcmp(slot->key, key, key_len) == 0) {
            int32_t ridx = is_dir ? slot->dir_idx : slot->file_idx;
            if (ridx < 0) {
                return false;
            }
            *out_idx = ridx;
            *out_neg = is_dir ? slot->dir_neg : slot->file_neg;
            return true;
        }
        idx = (idx + 1) & ht->mask;
    }
}

// Iterative segment-based gitignore anchored path glob matcher.
// Handles '**' as zero or more full path segments (respecting '/' boundaries!).
static bool gitignore_path_glob_match(const char *pat, size_t plen, const char *str, size_t slen) {
    // Split positions lazily using offsets
    size_t ppos = 0;
    size_t spos = 0;

    size_t star_ppos = (size_t)-1;
    size_t star_spos = 0;

    for (;;) {
        if (ppos <= plen && spos <= slen) {
            // Extract current pattern segment [ppos, pend)
            size_t pend = ppos;
            while (pend < plen && pat[pend] != '/') {
                pend++;
            }
            size_t pseg_len = pend - ppos;

            if (pseg_len == 2 && pat[ppos] == '*' && pat[ppos + 1] == '*') {
                // '**' segment!
                if (pend == plen) {
                    // Trailing '/**': matches everything inside (at least 1 segment unless pat == "**")
                    if (ppos == 0) {
                        return true;
                    }
                    return spos < slen;
                }
                // Consume '**/'
                ppos = pend + 1;
                star_ppos = ppos;
                star_spos = spos;
                continue;
            }

            // If we're out of string segments, can't match non-** pattern segment
            if (spos < slen) {
                size_t send = spos;
                while (send < slen && str[send] != '/') {
                    send++;
                }
                size_t sseg_len = send - spos;

                if (cfd_glob_match(pat + ppos, pseg_len, str + spos, sseg_len, false, false)) {
                    bool p_more = (pend < plen);
                    bool s_more = (send < slen);
                    if (!p_more && !s_more) {
                        return true;
                    }
                    if (p_more && s_more) {
                        ppos = pend + 1;
                        spos = send + 1;
                        continue;
                    }
                }
            }
        }

        // Backtrack to last '**' segment if available
        if (star_ppos != (size_t)-1 && star_spos < slen) {
            // Advance star_spos by one path segment
            size_t next_s = star_spos;
            while (next_s < slen && str[next_s] != '/') {
                next_s++;
            }
            if (next_s < slen) {
                star_spos = next_s + 1;
                spos = star_spos;
                ppos = star_ppos;
                continue;
            }
        }
        return false;
    }
}

typedef struct {
    cfd_rule_kind_t kind;
    bool negated;
    bool dir_only;
    bool anchored;
    const char *pat;
    uint32_t pat_len;
    int32_t rule_idx;
} parsed_rule_t;

// Unescape gitignore literal string into `dst` (must have >= len+1 capacity).
static uint32_t unescape_literal(const char *src, size_t len, char *dst) {
    uint32_t out = 0;
    for (size_t i = 0; i < len; ++i) {
        if (src[i] == '\\' && i + 1 < len) {
            dst[out++] = src[++i];
        } else {
            dst[out++] = src[i];
        }
    }
    dst[out] = '\0';
    return out;
}

static bool has_unescaped_glob_meta(const char *s, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        if (s[i] == '\\' && i + 1 < len) {
            i++;
            continue;
        }
        if (s[i] == '*' || s[i] == '?' || s[i] == '[' || s[i] == '{' || s[i] == '}') {
            return true;
        }
    }
    return false;
}

static bool parse_single_pattern(cfd_arena_t *arena, const char *raw, size_t raw_len,
                                 bool from_file, int32_t rule_idx, parsed_rule_t *out) {
    if (from_file) {
        // Strip trailing \r
        while (raw_len > 0 && raw[raw_len - 1] == '\r') {
            raw_len--;
        }
        if (raw_len == 0) {
            return false;
        }
        // Comment line (unescaped leading '#')
        if (raw[0] == '#') {
            return false;
        }
        // Strip unescaped trailing spaces
        while (raw_len > 0 && raw[raw_len - 1] == ' ') {
            size_t bs = 0;
            for (size_t k = raw_len - 1; k > 0 && raw[k - 1] == '\\'; --k) {
                bs++;
            }
            if ((bs & 1u) != 0) {
                break;
            }
            raw_len--;
        }
        if (raw_len == 0) {
            return false;
        }
    } else if (raw_len == 0) {
        return false;
    }

    bool negated = false;
    if (raw[0] == '!') {
        negated = true;
        raw++;
        raw_len--;
        if (raw_len == 0) {
            return false;
        }
    }

    bool dir_only = false;
    if (raw_len > 0 && raw[raw_len - 1] == '/') {
        dir_only = true;
        while (raw_len > 0 && raw[raw_len - 1] == '/') {
            raw_len--;
        }
        if (raw_len == 0) {
            return false;
        }
    }

    bool anchored = false;
    if (raw[0] == '/') {
        anchored = true;
        while (raw_len > 0 && raw[0] == '/') {
            raw++;
            raw_len--;
        }
        if (raw_len == 0) {
            return false;
        }
    } else if (raw_len >= 3 && raw[0] == '*' && raw[1] == '*' && raw[2] == '/') {
        // Leading '**/' followed by single segment (no '/') is equivalent to unanchored!
        const char *after = raw + 3;
        size_t after_len = raw_len - 3;
        while (after_len >= 3 && after[0] == '*' && after[1] == '*' && after[2] == '/') {
            after += 3;
            after_len -= 3;
        }
        if (after_len == 0) {
            return false;
        }
        if (memchr(after, '/', after_len) == nullptr) {
            raw = after;
            raw_len = after_len;
            anchored = false;
        } else {
            anchored = true;
        }
    } else if (memchr(raw, '/', raw_len) != nullptr) {
        anchored = true;
    }

    out->negated = negated;
    out->dir_only = dir_only;
    out->anchored = anchored;
    out->rule_idx = rule_idx;

    if (anchored) {
        if (!has_unescaped_glob_meta(raw, raw_len)) {
            char *buf = (char *)cfd_arena_alloc_aligned(arena, raw_len + 1, 1);
            if (buf == nullptr) {
                return false;
            }
            out->pat_len = unescape_literal(raw, raw_len, buf);
            out->pat = buf;
            out->kind = RULE_EXACT_PATH;
        } else {
            char *buf = cfd_arena_strndup(arena, raw, raw_len);
            if (buf == nullptr) {
                return false;
            }
            out->pat = buf;
            out->pat_len = (uint32_t)raw_len;
            out->kind = RULE_GLOB_PATH;
        }
        return true;
    }

    // Unanchored basename rule classification
    if (!has_unescaped_glob_meta(raw, raw_len)) {
        char *buf = (char *)cfd_arena_alloc_aligned(arena, raw_len + 1, 1);
        if (buf == nullptr) {
            return false;
        }
        out->pat_len = unescape_literal(raw, raw_len, buf);
        out->pat = buf;
        out->kind = RULE_EXACT_NAME;
        return true;
    }

    // Check *.ext (single-dot simple extension -> O(1) ext_ht!) or *suffix
    if (raw[0] == '*' && raw_len >= 2 && !has_unescaped_glob_meta(raw + 1, raw_len - 1)) {
        char *buf = (char *)cfd_arena_alloc_aligned(arena, raw_len, 1);
        if (buf == nullptr) {
            return false;
        }
        uint32_t ulen = unescape_literal(raw + 1, raw_len - 1, buf);
        if (ulen >= 2 && buf[0] == '.' && memchr(buf + 1, '.', ulen - 1) == nullptr) {
            // Simple extension without leading '.'
            out->pat = buf + 1;
            out->pat_len = ulen - 1;
            out->kind = RULE_EXT_SIMPLE;
        } else {
            out->pat = buf;
            out->pat_len = ulen;
            out->kind = RULE_SUFFIX_NAME;
        }
        return true;
    }

    // Check prefix*
    if (raw_len >= 2 && raw[raw_len - 1] == '*' && !has_unescaped_glob_meta(raw, raw_len - 1)) {
        // Ensure trailing '*' isn't escaped
        size_t bs = 0;
        for (size_t k = raw_len - 1; k > 0 && raw[k - 1] == '\\'; --k) {
            bs++;
        }
        if ((bs & 1u) == 0) {
            char *buf = (char *)cfd_arena_alloc_aligned(arena, raw_len, 1);
            if (buf == nullptr) {
                return false;
            }
            out->pat_len = unescape_literal(raw, raw_len - 1, buf);
            out->pat = buf;
            out->kind = RULE_PREFIX_NAME;
            return true;
        }
    }

    // Check *contains*
    if (raw_len >= 3 && raw[0] == '*' && raw[raw_len - 1] == '*' &&
        !has_unescaped_glob_meta(raw + 1, raw_len - 2)) {
        size_t bs = 0;
        for (size_t k = raw_len - 1; k > 1 && raw[k - 1] == '\\'; --k) {
            bs++;
        }
        if ((bs & 1u) == 0) {
            char *buf = (char *)cfd_arena_alloc_aligned(arena, raw_len - 1, 1);
            if (buf == nullptr) {
                return false;
            }
            out->pat_len = unescape_literal(raw + 1, raw_len - 2, buf);
            out->pat = buf;
            out->kind = RULE_CONTAINS_NAME;
            return true;
        }
    }

    // General basename glob
    char *buf = cfd_arena_strndup(arena, raw, raw_len);
    if (buf == nullptr) {
        return false;
    }
    out->pat = buf;
    out->pat_len = (uint32_t)raw_len;
    out->kind = RULE_GLOB_NAME;
    return true;
}

static bool ruleset_build_from_parsed(cfd_arena_t *arena, const parsed_rule_t *rules, size_t n,
                                      cfd_ruleset_t *rs) {
    *rs = (cfd_ruleset_t){0};
    if (n == 0) {
        return true;
    }

    uint32_t n_exact = 0;
    uint32_t n_ext = 0;
    uint32_t n_misc = 0;
    bool has_anchored = false;
    bool has_negation = false;

    for (size_t i = 0; i < n; ++i) {
        if (rules[i].anchored) {
            has_anchored = true;
        }
        if (rules[i].negated) {
            has_negation = true;
        }
        if (rules[i].kind == RULE_EXACT_NAME) {
            n_exact++;
        } else if (rules[i].kind == RULE_EXT_SIMPLE) {
            n_ext++;
        } else {
            n_misc++;
        }
    }

    if (!ht_init(arena, &rs->exact_ht, n_exact) || !ht_init(arena, &rs->ext_ht, n_ext)) {
        return false;
    }
    if (n_misc > 0) {
        rs->misc = (cfd_misc_rule_t *)cfd_arena_alloc_aligned(
            arena, (size_t)n_misc * sizeof(cfd_misc_rule_t), 8);
        if (rs->misc == nullptr) {
            return false;
        }
    }

    uint32_t mi = 0;
    for (size_t i = 0; i < n; ++i) {
        const parsed_rule_t *r = &rules[i];
        if (r->kind == RULE_EXACT_NAME) {
            ht_insert(&rs->exact_ht, r->pat, r->pat_len, r->rule_idx, r->negated, r->dir_only);
        } else if (r->kind == RULE_EXT_SIMPLE) {
            ht_insert(&rs->ext_ht, r->pat, r->pat_len, r->rule_idx, r->negated, r->dir_only);
        } else {
            rs->misc[mi++] = (cfd_misc_rule_t){
                .pat = r->pat,
                .pat_len = r->pat_len,
                .rule_idx = r->rule_idx,
                .kind = r->kind,
                .negated = r->negated,
                .dir_only = r->dir_only,
            };
        }
    }

    rs->num_misc = mi;
    rs->total_rules = (uint32_t)n;
    rs->has_anchored = has_anchored;
    rs->has_negation = has_negation;
    rs->has_any = true;
    return true;
}

static bool ruleset_parse_buffer(cfd_arena_t *arena, const char *buf, size_t len,
                                 cfd_ruleset_t *rs) {
    *rs = (cfd_ruleset_t){0};
    if (buf == nullptr || len == 0) {
        return true;
    }

    // Strip UTF-8 BOM if present
    if (len >= 3 && (unsigned char)buf[0] == 0xEF && (unsigned char)buf[1] == 0xBB &&
        (unsigned char)buf[2] == 0xBF) {
        buf += 3;
        len -= 3;
    }

    parsed_rule_t stack_rules[64] = {0};
    parsed_rule_t *rules = stack_rules;
    size_t cap = 64;
    size_t count = 0;
    bool heap_alloc = false;

    size_t pos = 0;
    int32_t rule_idx = 0;
    while (pos < len) {
        const char *nl = (const char *)memchr(buf + pos, '\n', len - pos);
        size_t line_end = nl ? (size_t)(nl - buf) : len;
        size_t line_len = line_end - pos;

        parsed_rule_t pr = {0};
        if (parse_single_pattern(arena, buf + pos, line_len, true, rule_idx, &pr)) {
            if (count >= cap) {
                size_t ncap = cap * 2;
                parsed_rule_t *nrules = (parsed_rule_t *)malloc(ncap * sizeof(parsed_rule_t));
                if (nrules == nullptr) {
                    if (heap_alloc) {
                        free(rules);
                    }
                    return false;
                }
                memcpy(nrules, rules, count * sizeof(parsed_rule_t));
                if (heap_alloc) {
                    free(rules);
                }
                rules = nrules;
                cap = ncap;
                heap_alloc = true;
            }
            rules[count++] = pr;
            rule_idx++;
        }
        pos = nl ? (line_end + 1) : len;
    }

    bool ok = ruleset_build_from_parsed(arena, rules, count, rs);
    if (heap_alloc) {
        free(rules);
    }
    return ok;
}

static bool ruleset_parse_list(cfd_arena_t *arena, const char *const *patterns, size_t num_patterns,
                               cfd_ruleset_t *rs) {
    *rs = (cfd_ruleset_t){0};
    if (patterns == nullptr || num_patterns == 0) {
        return true;
    }

    parsed_rule_t *rules = (parsed_rule_t *)malloc(num_patterns * sizeof(parsed_rule_t));
    if (rules == nullptr) {
        return false;
    }
    size_t count = 0;
    int32_t rule_idx = 0;
    for (size_t i = 0; i < num_patterns; ++i) {
        if (patterns[i] == nullptr) {
            continue;
        }
        parsed_rule_t pr = {0};
        if (parse_single_pattern(arena, patterns[i], strlen(patterns[i]), false, rule_idx, &pr)) {
            rules[count++] = pr;
            rule_idx++;
        }
    }
    bool ok = ruleset_build_from_parsed(arena, rules, count, rs);
    free(rules);
    return ok;
}

// Read entire small file into a heap buffer (returns nullptr if missing/unreadable/empty).
// When non-null, `*out_err` receives 0 on empty regular file or errno/EISDIR on failure.
static char *read_file_fd(int fd, size_t *out_len, int *out_err) {
    *out_len = 0;
    if (out_err != nullptr) {
        *out_err = 0;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        if (out_err != nullptr) {
            *out_err = errno;
        }
        return nullptr;
    }
    if (S_ISDIR(st.st_mode)) {
        if (out_err != nullptr) {
            *out_err = EISDIR;
        }
        return nullptr;
    }
    if (!S_ISREG(st.st_mode)) {
        if (out_err != nullptr) {
            *out_err = EINVAL;
        }
        return nullptr;
    }
    if (st.st_size <= 0) {
        return nullptr;
    }
    size_t sz = (size_t)st.st_size;
    if (sz > CFD_IGNORE_MAX_FILE_BYTES) {
        sz = CFD_IGNORE_MAX_FILE_BYTES;
    }
    char *buf = (char *)malloc(sz);
    if (buf == nullptr) {
        if (out_err != nullptr) {
            *out_err = ENOMEM;
        }
        return nullptr;
    }
    size_t total = 0;
    while (total < sz) {
        ssize_t n = read(fd, buf + total, sz - total);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (out_err != nullptr) {
                *out_err = errno;
            }
            free(buf);
            return nullptr;
        }
        if (n == 0) {
            break;
        }
        total += (size_t)n;
    }
    if (total == 0) {
        free(buf);
        return nullptr;
    }
    *out_len = total;
    return buf;
}

static char *read_file_at(int dirfd, const char *rel_name, size_t *out_len, int *out_err) {
    *out_len = 0;
    if (out_err != nullptr) {
        *out_err = 0;
    }
    int fd = openat(dirfd, rel_name, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (out_err != nullptr) {
            *out_err = errno;
        }
        return nullptr;
    }
    char *buf = read_file_fd(fd, out_len, out_err);
    close(fd);
    return buf;
}

static char *read_file_path(const char *path, size_t *out_len, int *out_err) {
    *out_len = 0;
    if (out_err != nullptr) {
        *out_err = 0;
    }
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (out_err != nullptr) {
            *out_err = errno;
        }
        return nullptr;
    }
    char *buf = read_file_fd(fd, out_len, out_err);
    close(fd);
    return buf;
}

static void warn_unreadable_ignore(const char *dir_display, const char *rel_name, int err) {
    if (dir_display == nullptr || dir_display[0] == '\0') {
        fprintf(stderr, "cfd: %s: %s\n", rel_name, strerror(err));
    } else if (dir_display[0] == '/' && dir_display[1] == '\0') {
        fprintf(stderr, "cfd: /%s: %s\n", rel_name, strerror(err));
    } else {
        fprintf(stderr, "cfd: %s/%s: %s\n", dir_display, rel_name, strerror(err));
    }
}

static bool load_ruleset_at(cfd_arena_t *arena, int dirfd, const char *rel_name,
                            cfd_ruleset_t *rs, bool show_errors, const char *dir_display) {
    size_t len = 0;
    int err = 0;
    char *buf = read_file_at(dirfd, rel_name, &len, &err);
    if (buf == nullptr) {
        if (show_errors && err != 0 && err != ENOENT && err != ENOTDIR) {
            warn_unreadable_ignore(dir_display, rel_name, err);
        }
        return false;
    }
    bool ok = ruleset_parse_buffer(arena, buf, len, rs);
    free(buf);
    return ok && rs->has_any;
}

static bool load_ruleset_path(cfd_arena_t *arena, const char *path, cfd_ruleset_t *rs,
                              bool show_errors) {
    size_t len = 0;
    int err = 0;
    char *buf = read_file_path(path, &len, &err);
    if (buf == nullptr) {
        if (show_errors && err != 0) {
            fprintf(stderr, "cfd: %s: %s\n", path, strerror(err));
        }
        return false;
    }
    bool ok = ruleset_parse_buffer(arena, buf, len, rs);
    free(buf);
    return ok && rs->has_any;
}

// Parse `gitdir: <path>` from a worktree/submodule `.git` file
static bool parse_gitdir_file_buf(const char *buf, size_t len, char *out, size_t out_cap) {
    if (len < 7 || memcmp(buf, "gitdir:", 7) != 0) {
        return false;
    }
    size_t p = 7;
    while (p < len && (buf[p] == ' ' || buf[p] == '\t')) {
        p++;
    }
    size_t end = p;
    while (end < len && buf[end] != '\n' && buf[end] != '\r') {
        end++;
    }
    while (end > p && (buf[end - 1] == ' ' || buf[end - 1] == '\t')) {
        end--;
    }
    size_t glen = end - p;
    if (glen == 0 || glen >= out_cap) {
        return false;
    }
    memcpy(out, buf + p, glen);
    out[glen] = '\0';
    return true;
}

// Load `.git/info/exclude` relative to `dirfd` (supporting both `.git/` dir and `.git` worktree file)
static bool load_git_exclude_at(cfd_arena_t *arena, int dirfd, cfd_ruleset_t *rs, bool show_errors,
                                const char *dir_display) {
    if (load_ruleset_at(arena, dirfd, ".git/info/exclude", rs, show_errors, dir_display)) {
        return true;
    }
    // Check if `.git` is a regular file pointing to `gitdir: ...` (suppress EISDIR since .git is normally a dir)
    size_t len = 0;
    char *buf = read_file_at(dirfd, ".git", &len, nullptr);
    if (buf == nullptr) {
        return false;
    }
    char gitdir[PATH_MAX];
    bool ok = parse_gitdir_file_buf(buf, len, gitdir, sizeof(gitdir));
    free(buf);
    if (!ok) {
        return false;
    }
    char excl_path[PATH_MAX];
    int n = snprintf(excl_path, sizeof(excl_path), "%s/info/exclude", gitdir);
    if (n <= 0 || (size_t)n >= sizeof(excl_path)) {
        return false;
    }
    if (excl_path[0] == '/') {
        return load_ruleset_path(arena, excl_path, rs, false);
    }
    return load_ruleset_at(arena, dirfd, excl_path, rs, show_errors, dir_display);
}

// Parse `excludesfile` under `[core]` section in a gitconfig file
static bool find_excludesfile_in_gitconfig(const char *cfg_path, char *out_path, size_t out_cap) {
    size_t len = 0;
    char *buf = read_file_path(cfg_path, &len, nullptr);
    if (buf == nullptr) {
        return false;
    }
    bool in_core = false;
    bool found = false;
    size_t pos = 0;
    while (pos < len) {
        const char *nl = (const char *)memchr(buf + pos, '\n', len - pos);
        size_t line_end = nl ? (size_t)(nl - buf) : len;
        size_t s = pos;
        size_t e = line_end;
        while (s < e && (buf[s] == ' ' || buf[s] == '\t' || buf[s] == '\r')) {
            s++;
        }
        while (e > s && (buf[e - 1] == ' ' || buf[e - 1] == '\t' || buf[e - 1] == '\r')) {
            e--;
        }
        if (s < e && buf[s] != '#' && buf[s] != ';') {
            if (buf[s] == '[') {
                size_t close = s + 1;
                while (close < e && buf[close] != ']') {
                    close++;
                }
                size_t slen = close - (s + 1);
                in_core = (slen == 4 && cfd_simd_eq_ci(buf + s + 1, "core", 4));
            } else if (in_core) {
                const char *eq = (const char *)memchr(buf + s, '=', e - s);
                if (eq != nullptr) {
                    size_t ks = s;
                    size_t ke = (size_t)(eq - buf);
                    while (ke > ks && (buf[ke - 1] == ' ' || buf[ke - 1] == '\t')) {
                        ke--;
                    }
                    if (ke - ks == 12 && cfd_simd_eq_ci(buf + ks, "excludesfile", 12)) {
                        size_t vs = (size_t)(eq - buf) + 1;
                        size_t ve = e;
                        while (vs < ve && (buf[vs] == ' ' || buf[vs] == '\t')) {
                            vs++;
                        }
                        // Strip inline comment if unquoted
                        if (vs < ve && buf[vs] == '"') {
                            vs++;
                            size_t q = vs;
                            while (q < ve && buf[q] != '"') {
                                q++;
                            }
                            ve = q;
                        } else {
                            for (size_t c = vs; c < ve; ++c) {
                                if (buf[c] == '#' || buf[c] == ';') {
                                    ve = c;
                                    break;
                                }
                            }
                            while (ve > vs && (buf[ve - 1] == ' ' || buf[ve - 1] == '\t')) {
                                ve--;
                            }
                        }
                        size_t vlen = ve - vs;
                        if (vlen > 0 && vlen < out_cap) {
                            memcpy(out_path, buf + vs, vlen);
                            out_path[vlen] = '\0';
                            found = true;
                        }
                    }
                }
            }
        }
        pos = nl ? (line_end + 1) : len;
    }
    free(buf);
    return found;
}

static void load_global_gitignore(cfd_ignore_ctx_t *ctx) {
    const char *home = getenv("HOME");
    const char *xdg = getenv("XDG_CONFIG_HOME");
    char cfg_path[PATH_MAX];
    char excl_raw[PATH_MAX];
    char excl_path[PATH_MAX];
    bool has_excl = false;

    // 1. Check $XDG_CONFIG_HOME/git/config (or ~/.config/git/config), then ~/.gitconfig
    //    (~/.gitconfig overrides XDG config in git)
    if (xdg != nullptr && xdg[0] != '\0') {
        int n = snprintf(cfg_path, sizeof(cfg_path), "%s/git/config", xdg);
        if (n > 0 && (size_t)n < sizeof(cfg_path)) {
            if (find_excludesfile_in_gitconfig(cfg_path, excl_raw, sizeof(excl_raw))) {
                has_excl = true;
            }
        }
    } else if (home != nullptr && home[0] != '\0') {
        int n = snprintf(cfg_path, sizeof(cfg_path), "%s/.config/git/config", home);
        if (n > 0 && (size_t)n < sizeof(cfg_path)) {
            if (find_excludesfile_in_gitconfig(cfg_path, excl_raw, sizeof(excl_raw))) {
                has_excl = true;
            }
        }
    }

    if (home != nullptr && home[0] != '\0') {
        int n = snprintf(cfg_path, sizeof(cfg_path), "%s/.gitconfig", home);
        if (n > 0 && (size_t)n < sizeof(cfg_path)) {
            if (find_excludesfile_in_gitconfig(cfg_path, excl_raw, sizeof(excl_raw))) {
                has_excl = true;
            }
        }
    }

    if (has_excl) {
        if (excl_raw[0] == '~' && (excl_raw[1] == '/' || excl_raw[1] == '\0') &&
            home != nullptr && home[0] != '\0') {
            int n = snprintf(excl_path, sizeof(excl_path), "%s%s", home, excl_raw + 1);
            if (n > 0 && (size_t)n < sizeof(excl_path)) {
                load_ruleset_path(&ctx->arena, excl_path, &ctx->global_gitignore, false);
                return;
            }
        } else {
            load_ruleset_path(&ctx->arena, excl_raw, &ctx->global_gitignore, false);
            return;
        }
    }

    // 2. Fallback: $XDG_CONFIG_HOME/git/ignore or ~/.config/git/ignore
    if (xdg != nullptr && xdg[0] != '\0') {
        int n = snprintf(excl_path, sizeof(excl_path), "%s/git/ignore", xdg);
        if (n > 0 && (size_t)n < sizeof(excl_path)) {
            load_ruleset_path(&ctx->arena, excl_path, &ctx->global_gitignore, false);
            return;
        }
    }
    if (home != nullptr && home[0] != '\0') {
        int n = snprintf(excl_path, sizeof(excl_path), "%s/.config/git/ignore", home);
        if (n > 0 && (size_t)n < sizeof(excl_path)) {
            load_ruleset_path(&ctx->arena, excl_path, &ctx->global_gitignore, false);
        }
    }
}

static void load_global_fdignore(cfd_ignore_ctx_t *ctx) {
    const char *xdg = getenv("XDG_CONFIG_HOME");
    const char *home = getenv("HOME");
    char path[PATH_MAX];

    if (xdg != nullptr && xdg[0] != '\0') {
        int n = snprintf(path, sizeof(path), "%s/fd/ignore", xdg);
        if (n > 0 && (size_t)n < sizeof(path)) {
            (void)load_ruleset_path(&ctx->arena, path, &ctx->global_fdignore, false);
        }
        return;
    }

    if (home != nullptr && home[0] != '\0') {
        int n = snprintf(path, sizeof(path), "%s/.config/fd/ignore", home);
        if (n > 0 && (size_t)n < sizeof(path)) {
            (void)load_ruleset_path(&ctx->arena, path, &ctx->global_fdignore, false);
        }
    }
}

cfd_ignore_ctx_t *cfd_ignore_ctx_create(const cfd_config_t *cfg) {
    cfd_ignore_ctx_t *ctx = (cfd_ignore_ctx_t *)calloc(1, sizeof(cfd_ignore_ctx_t));
    if (ctx == nullptr) {
        return nullptr;
    }
    cfd_arena_init(&ctx->arena, 16384);

    if (cfg != nullptr) {
        // -d 0 emits nothing and must never open or warn on ignore files
        if (cfg->has_max_depth && cfg->max_depth == 0) {
            ctx->no_ignore = true;
            ctx->disabled = true;
            return ctx;
        }

        ctx->no_ignore = cfg->no_ignore;
        ctx->no_ignore_vcs = cfg->no_ignore_vcs;
        ctx->no_ignore_parent = cfg->no_ignore_parent;
        ctx->no_global_ignore_file = cfg->no_global_ignore_file;
        ctx->require_git = cfg->require_git;
        ctx->show_errors = cfg->show_errors;

        if (cfg->num_excludes > 0) {
            ruleset_parse_list(&ctx->arena, cfg->excludes, cfg->num_excludes, &ctx->cli_excludes);
            if (ctx->cli_excludes.has_anchored) {
                ctx->has_anchored_global = true;
            }
        }

        if (cfg->num_ignore_files > 0) {
            if (getcwd(ctx->cwd, sizeof(ctx->cwd)) != nullptr) {
                size_t clen = strlen(ctx->cwd);
                while (clen > 1 && ctx->cwd[clen - 1] == '/') {
                    ctx->cwd[--clen] = '\0';
                }
                ctx->cwd_len = clen;
            }
            ctx->ignore_files = (cfd_ruleset_t *)cfd_arena_alloc_aligned(
                &ctx->arena, cfg->num_ignore_files * sizeof(cfd_ruleset_t), 8);
            if (ctx->ignore_files != nullptr) {
                size_t loaded = 0;
                for (size_t i = 0; i < cfg->num_ignore_files; ++i) {
                    if (cfg->ignore_files[i] != nullptr) {
                        cfd_ruleset_t tmp = {0};
                        if (load_ruleset_path(&ctx->arena, cfg->ignore_files[i], &tmp,
                                              ctx->show_errors)) {
                            if (tmp.has_negation) {
                                ctx->any_file_negation = true;
                            }
                            if (tmp.has_anchored) {
                                ctx->has_anchored_global = true;
                            }
                            ctx->ignore_files[loaded++] = tmp;
                        }
                    }
                }
                ctx->num_ignore_files = loaded;
            }
        }

        if (!ctx->no_ignore && !ctx->no_ignore_vcs) {
            load_global_gitignore(ctx);
            if (ctx->global_gitignore.has_negation) {
                ctx->any_file_negation = true;
            }
            if (ctx->global_gitignore.has_anchored) {
                ctx->has_anchored_global = true;
            }
        }

        if (!ctx->no_ignore && !ctx->no_global_ignore_file) {
            load_global_fdignore(ctx);
            if (ctx->global_fdignore.has_negation) {
                ctx->any_file_negation = true;
            }
            if (ctx->global_fdignore.has_anchored) {
                ctx->has_anchored_global = true;
            }
        }
    }

    ctx->disabled =
        ctx->no_ignore && !ctx->cli_excludes.has_any && (ctx->num_ignore_files == 0);
    return ctx;
}

void cfd_ignore_ctx_destroy(cfd_ignore_ctx_t *ctx) {
    if (ctx == nullptr) {
        return;
    }
    cfd_arena_destroy(&ctx->arena);
    free(ctx);
}

bool cfd_ignore_is_disabled(const cfd_ignore_ctx_t *ctx) {
    return ctx == nullptr || ctx->disabled;
}

bool cfd_ignore_needs_rel_path(const cfd_ignore_ctx_t *ctx, const cfd_ignore_frame_t *frame) {
    if (CFD_UNLIKELY(ctx == nullptr || ctx->disabled)) {
        return false;
    }
    return ctx->has_anchored_global || (frame != nullptr && frame->chain_has_anchored);
}

void cfd_ignore_frame_ref(cfd_ignore_frame_t *f) {
    if (f != nullptr) {
        atomic_fetch_add_explicit(&f->refcount, 1, memory_order_relaxed);
    }
}

void cfd_ignore_frame_unref(cfd_ignore_frame_t *f) {
    while (f != nullptr) {
        if (atomic_fetch_sub_explicit(&f->refcount, 1, memory_order_acq_rel) != 1) {
            return;
        }
        cfd_ignore_frame_t *parent = f->parent;
        cfd_arena_destroy(&f->arena);
        free(f);
        f = parent;
    }
}

static cfd_ignore_frame_t *alloc_frame(cfd_ignore_frame_t *parent, bool in_git, bool is_git_root) {
    cfd_ignore_frame_t *f = nullptr;
    if (posix_memalign((void **)&f, CFD_CACHE_LINE, sizeof(cfd_ignore_frame_t)) != 0 ||
        f == nullptr) {
        return nullptr;
    }
    memset(f, 0, sizeof(cfd_ignore_frame_t));
    atomic_init(&f->refcount, 1);
    cfd_arena_init(&f->arena, 4096);
    f->parent = parent;
    if (parent != nullptr) {
        cfd_ignore_frame_ref(parent);
        f->cwd_prefix = parent->cwd_prefix;
        f->cwd_prefix_len = parent->cwd_prefix_len;
    }
    f->in_git = in_git;
    f->is_git_root = is_git_root;
    return f;
}

static void frame_finalize_links(cfd_ignore_frame_t *f) {
    const cfd_ignore_frame_t *p = f->parent;
    if (f->fdignore.has_any) {
        f->top_fdignore = f;
        f->prev_fdignore = p ? p->top_fdignore : nullptr;
    } else {
        f->top_fdignore = p ? p->top_fdignore : nullptr;
    }

    if (f->ignore.has_any) {
        f->top_ignore = f;
        f->prev_ignore = p ? p->top_ignore : nullptr;
    } else {
        f->top_ignore = p ? p->top_ignore : nullptr;
    }

    // Nested git repo boundary resets parent .gitignore and .git/info/exclude chains
    if (f->is_git_root) {
        f->top_gitignore = f->gitignore.has_any ? f : nullptr;
        f->prev_gitignore = nullptr;
        f->top_git_exclude = f->git_exclude.has_any ? f : nullptr;
        f->prev_git_exclude = nullptr;
    } else {
        if (f->gitignore.has_any) {
            f->top_gitignore = f;
            f->prev_gitignore = p ? p->top_gitignore : nullptr;
        } else {
            f->top_gitignore = p ? p->top_gitignore : nullptr;
        }

        if (f->git_exclude.has_any) {
            f->top_git_exclude = f;
            f->prev_git_exclude = p ? p->top_git_exclude : nullptr;
        } else {
            f->top_git_exclude = p ? p->top_git_exclude : nullptr;
        }
    }

    bool own_neg = f->fdignore.has_negation || f->ignore.has_negation ||
                   f->gitignore.has_negation || f->git_exclude.has_negation;
    bool own_anchored = f->fdignore.has_anchored || f->ignore.has_anchored ||
                        f->gitignore.has_anchored || f->git_exclude.has_anchored;
    if (f->is_git_root) {
        bool anc_neg = false;
        bool anc_anchored = false;
        for (const cfd_ignore_frame_t *it = f->top_fdignore;
             it != nullptr && !(anc_neg && anc_anchored); it = it->prev_fdignore) {
            anc_neg = anc_neg || it->fdignore.has_negation;
            anc_anchored = anc_anchored || it->fdignore.has_anchored;
        }
        for (const cfd_ignore_frame_t *it = f->top_ignore;
             it != nullptr && !(anc_neg && anc_anchored); it = it->prev_ignore) {
            anc_neg = anc_neg || it->ignore.has_negation;
            anc_anchored = anc_anchored || it->ignore.has_anchored;
        }
        f->has_negation = own_neg || anc_neg;
        f->chain_has_anchored = own_anchored || anc_anchored;
    } else {
        f->has_negation = own_neg || (p != nullptr && p->has_negation);
        f->chain_has_anchored = own_anchored || (p != nullptr && p->chain_has_anchored);
    }
}

static bool dir_has_git_entry(const char *dir_path) {
    char buf[PATH_MAX];
    int n = snprintf(buf, sizeof(buf), "%s/.git",
                     (dir_path[0] == '/' && dir_path[1] == '\0') ? "" : dir_path);
    if (n <= 0 || (size_t)n >= sizeof(buf)) {
        return false;
    }
    struct stat st;
    return lstat(buf, &st) == 0 && (S_ISDIR(st.st_mode) || S_ISREG(st.st_mode));
}

// Compute search root's relative path under search CWD (with trailing '/') for --ignore-file anchoring.
static size_t compute_cwd_prefix(const cfd_ignore_ctx_t *ctx, const char *norm_root, size_t rlen,
                                 char *out, size_t out_cap) {
    if (ctx->num_ignore_files == 0 || ctx->cwd_len == 0) {
        return 0;
    }
    const char *cand = norm_root;
    size_t clen = rlen;
    char resolved[PATH_MAX];

    bool under_cwd = (clen > ctx->cwd_len && memcmp(cand, ctx->cwd, ctx->cwd_len) == 0 &&
                      (ctx->cwd_len == 1 || cand[ctx->cwd_len] == '/'));
    if (!under_cwd && realpath(norm_root, resolved) != nullptr) {
        size_t res_len = strlen(resolved);
        while (res_len > 1 && resolved[res_len - 1] == '/') {
            resolved[--res_len] = '\0';
        }
        if (res_len > ctx->cwd_len && memcmp(resolved, ctx->cwd, ctx->cwd_len) == 0 &&
            (ctx->cwd_len == 1 || resolved[ctx->cwd_len] == '/')) {
            cand = resolved;
            clen = res_len;
            under_cwd = true;
        }
    }
    if (!under_cwd) {
        return 0;
    }
    size_t off = (ctx->cwd_len == 1) ? 1 : (ctx->cwd_len + 1);
    size_t plen = clen - off;
    if (plen == 0 || plen + 2 > out_cap) {
        return 0;
    }
    memcpy(out, cand + off, plen);
    out[plen] = '/';
    out[plen + 1] = '\0';
    return plen + 1;
}

cfd_ignore_frame_t *cfd_ignore_init_root(cfd_ignore_ctx_t *ctx, const char *root_abs_path) {
    if (ctx == nullptr || ctx->disabled || root_abs_path == nullptr) {
        return nullptr;
    }

    // Normalize root_abs_path (strip trailing '/' unless root is "/")
    char norm_root[PATH_MAX];
    size_t rlen = strlen(root_abs_path);
    if (rlen == 0 || rlen >= sizeof(norm_root)) {
        return nullptr;
    }
    memcpy(norm_root, root_abs_path, rlen + 1);
    while (rlen > 1 && norm_root[rlen - 1] == '/') {
        norm_root[--rlen] = '\0';
    }

    char cwd_pref_buf[PATH_MAX];
    size_t cwd_pref_len =
        compute_cwd_prefix(ctx, norm_root, rlen, cwd_pref_buf, sizeof(cwd_pref_buf));

    if (ctx->no_ignore) {
        if (cwd_pref_len == 0) {
            return nullptr;
        }
        cfd_ignore_frame_t *f = alloc_frame(nullptr, false, false);
        if (f == nullptr) {
            return nullptr;
        }
        f->cwd_prefix = cfd_arena_strndup(&f->arena, cwd_pref_buf, cwd_pref_len);
        f->cwd_prefix_len = (f->cwd_prefix != nullptr) ? (uint32_t)cwd_pref_len : 0;
        frame_finalize_links(f);
        return f;
    }

    // Collect ancestor chain: dirs[0] = norm_root, dirs[1] = parent, ..., dirs[k-1] = "/"
    size_t dir_lens[CFD_IGNORE_MAX_PARENTS];
    size_t num_dirs = 0;
    size_t cur_len = rlen;
    while (num_dirs < CFD_IGNORE_MAX_PARENTS) {
        dir_lens[num_dirs++] = cur_len;
        if (cur_len <= 1) {
            break;
        }
        // Find previous '/'
        size_t slash = cur_len - 1;
        while (slash > 0 && norm_root[slash] != '/') {
            slash--;
        }
        cur_len = (slash == 0) ? 1 : slash;
    }

    // Locate nearest enclosing git repository root
    int git_root_idx = -1;
    char tmp_dir[PATH_MAX];
    for (size_t i = 0; i < num_dirs; ++i) {
        memcpy(tmp_dir, norm_root, dir_lens[i]);
        tmp_dir[dir_lens[i]] = '\0';
        if (dir_has_git_entry(tmp_dir)) {
            git_root_idx = (int)i;
            break;
        }
    }

    bool in_git = (git_root_idx >= 0);

    // Build frames from shallowest ancestor down to search root (index 0)
    cfd_ignore_frame_t *chain = nullptr;
    size_t start_i = ctx->no_ignore_parent ? 0 : (num_dirs - 1);

    // If --no-ignore-parent is set, still load .git/info/exclude from git_root_idx if above root
    if (ctx->no_ignore_parent && git_root_idx > 0 && !ctx->no_ignore_vcs) {
        size_t gi = (size_t)git_root_idx;
        memcpy(tmp_dir, norm_root, dir_lens[gi]);
        tmp_dir[dir_lens[gi]] = '\0';
        int dfd = open(tmp_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dfd >= 0) {
            cfd_ignore_frame_t *gf = alloc_frame(nullptr, true, true);
            if (gf != nullptr) {
                if (load_git_exclude_at(&gf->arena, dfd, &gf->git_exclude, ctx->show_errors,
                                        tmp_dir)) {
                    size_t pref_off = (dir_lens[gi] == 1) ? 1 : (dir_lens[gi] + 1);
                    size_t pref_len = rlen - pref_off;
                    char *pref = (char *)cfd_arena_alloc_aligned(&gf->arena, pref_len + 2, 1);
                    if (pref != nullptr) {
                        memcpy(pref, norm_root + pref_off, pref_len);
                        pref[pref_len] = '/';
                        pref[pref_len + 1] = '\0';
                        gf->prefix_from_owner = pref;
                        gf->prefix_len = (uint32_t)(pref_len + 1);
                    }
                    frame_finalize_links(gf);
                    chain = gf;
                } else {
                    cfd_ignore_frame_unref(gf);
                }
            }
            close(dfd);
        }
    }

    for (size_t rev = start_i + 1; rev > 0; --rev) {
        size_t i = rev - 1;
        bool is_root_dir = (i == 0);
        bool is_git_here = (git_root_idx == (int)i);
        bool inside_git_here = (git_root_idx >= 0 && (int)i <= git_root_idx);

        memcpy(tmp_dir, norm_root, dir_lens[i]);
        tmp_dir[dir_lens[i]] = '\0';
        int dfd = open(tmp_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dfd < 0) {
            continue;
        }

        cfd_ignore_frame_t *f = alloc_frame(chain, inside_git_here, is_git_here);
        if (f == nullptr) {
            close(dfd);
            continue;
        }

        bool any_loaded = false;
        if (load_ruleset_at(&f->arena, dfd, ".fdignore", &f->fdignore, ctx->show_errors, tmp_dir)) {
            any_loaded = true;
        }
        if (load_ruleset_at(&f->arena, dfd, ".ignore", &f->ignore, ctx->show_errors, tmp_dir)) {
            any_loaded = true;
        }
        if (!ctx->no_ignore_vcs && (inside_git_here || (!in_git && !ctx->require_git))) {
            if (load_ruleset_at(&f->arena, dfd, ".gitignore", &f->gitignore, ctx->show_errors,
                                tmp_dir)) {
                any_loaded = true;
            }
        }
        if (is_git_here && !ctx->no_ignore_vcs) {
            if (load_git_exclude_at(&f->arena, dfd, &f->git_exclude, ctx->show_errors, tmp_dir)) {
                any_loaded = true;
            }
        }
        close(dfd);

        // Keep frame if it loaded rules, OR if it's the search root and we need in_git or cwd_prefix
        bool keep = any_loaded ||
                    (is_root_dir &&
                     ((in_git && (chain == nullptr || !chain->in_git)) || cwd_pref_len > 0));
        if (!keep) {
            cfd_ignore_frame_unref(f);
            continue;
        }

        if (i > 0) {
            // Compute prefix from this ancestor directory to search root (trailing '/')
            size_t pref_off = (dir_lens[i] == 1) ? 1 : (dir_lens[i] + 1);
            size_t pref_len = rlen - pref_off;
            char *pref = (char *)cfd_arena_alloc_aligned(&f->arena, pref_len + 2, 1);
            if (pref != nullptr) {
                memcpy(pref, norm_root + pref_off, pref_len);
                pref[pref_len] = '/';
                pref[pref_len + 1] = '\0';
                f->prefix_from_owner = pref;
                f->prefix_len = (uint32_t)(pref_len + 1);
            }
        } else if (cwd_pref_len > 0) {
            f->cwd_prefix = cfd_arena_strndup(&f->arena, cwd_pref_buf, cwd_pref_len);
            f->cwd_prefix_len = (f->cwd_prefix != nullptr) ? (uint32_t)cwd_pref_len : 0;
        }

        frame_finalize_links(f);
        if (chain != nullptr) {
            // Transfer ownership: `f->parent` already holds a ref to `chain`
            cfd_ignore_frame_unref(chain);
        }
        chain = f;
    }

    return chain;
}

cfd_ignore_frame_t *cfd_ignore_push_dir(const cfd_ignore_ctx_t *ctx, cfd_ignore_frame_t *parent,
                                        int dirfd, const char *dir_rel, uint32_t dir_rel_len,
                                        bool has_git, bool has_gitignore, bool has_ignore,
                                        bool has_fdignore) {
    if (CFD_LIKELY(ctx == nullptr || ctx->no_ignore)) {
        return parent;
    }
    if (CFD_LIKELY(!(has_git || has_gitignore || has_ignore || has_fdignore))) {
        return parent;
    }

    bool parent_in_git = (parent != nullptr) ? parent->in_git : false;
    bool now_in_git = parent_in_git || has_git;
    bool want_git_exclude = has_git && !ctx->no_ignore_vcs;
    bool want_gitignore =
        has_gitignore && !ctx->no_ignore_vcs && (now_in_git || !ctx->require_git);
    bool want_ignore = has_ignore;
    bool want_fdignore = has_fdignore;
    bool git_boundary = has_git;

    if (!(want_git_exclude || want_gitignore || want_ignore || want_fdignore || git_boundary)) {
        return parent;
    }

    cfd_ignore_frame_t *f = alloc_frame(parent, now_in_git, has_git);
    if (CFD_UNLIKELY(f == nullptr)) {
        return parent;
    }

    char dir_disp_buf[4096];
    const char *dir_disp = ".";
    if (dir_rel != nullptr && dir_rel_len > 0) {
        if (dir_rel_len < sizeof(dir_disp_buf)) {
            memcpy(dir_disp_buf, dir_rel, dir_rel_len);
            dir_disp_buf[dir_rel_len] = '\0';
            dir_disp = dir_disp_buf;
        } else {
            dir_disp = dir_rel;
        }
    }

    bool any_loaded = false;
    if (want_fdignore &&
        load_ruleset_at(&f->arena, dirfd, ".fdignore", &f->fdignore, ctx->show_errors, dir_disp)) {
        any_loaded = true;
    }
    if (want_ignore &&
        load_ruleset_at(&f->arena, dirfd, ".ignore", &f->ignore, ctx->show_errors, dir_disp)) {
        any_loaded = true;
    }
    if (want_gitignore && load_ruleset_at(&f->arena, dirfd, ".gitignore", &f->gitignore,
                                          ctx->show_errors, dir_disp)) {
        any_loaded = true;
    }
    if (want_git_exclude &&
        load_git_exclude_at(&f->arena, dirfd, &f->git_exclude, ctx->show_errors, dir_disp)) {
        any_loaded = true;
    }

    if (!any_loaded && !git_boundary) {
        cfd_ignore_frame_unref(f);
        return parent;
    }

    if (dir_rel != nullptr && dir_rel_len > 0) {
        f->dir_rel = cfd_arena_strndup(&f->arena, dir_rel, dir_rel_len);
        f->dir_rel_len = (f->dir_rel != nullptr) ? dir_rel_len : 0;
    }
    frame_finalize_links(f);
    return f;
}

typedef enum : uint8_t {
    MATCH_NONE = 0,
    MATCH_IGNORE = 1,
    MATCH_WHITELIST = 2,
} cfd_match_result_t;

typedef struct {
    const char *rel_path;
    size_t rel_len;
    const char *name;
    size_t name_len;
    uint64_t name_hash;
    const char *ext; // lazily populated if any ruleset has ext_ht
    size_t ext_len;
    uint64_t ext_hash;
    bool ext_checked;
    bool is_dir;
} cfd_eval_item_t;

static void ensure_ext_computed(cfd_eval_item_t *item) {
    if (item->ext_checked) {
        return;
    }
    item->ext_checked = true;
    const char *dot = cfd_simd_memrchr(item->name, item->name_len, '.');
    if (dot != nullptr) {
        const char *ext = dot + 1;
        size_t elen = (size_t)((item->name + item->name_len) - ext);
        if (elen > 0) {
            item->ext = ext;
            item->ext_len = elen;
            item->ext_hash = ht_hash(ext, elen);
        }
    }
}

static cfd_match_result_t eval_ruleset(const cfd_ruleset_t *rs, cfd_eval_item_t *item,
                                       const char *owner_rel, size_t owner_rel_len) {
    if (!rs->has_any) {
        return MATCH_NONE;
    }

    int32_t best_idx = -1;
    bool best_neg = false;

    // 1. O(1) exact basename lookup
    if (rs->exact_ht.slots != nullptr) {
        int32_t idx = -1;
        bool neg = false;
        if (ht_lookup(&rs->exact_ht, item->name, (uint32_t)item->name_len, item->name_hash,
                      item->is_dir, &idx, &neg)) {
            if (idx > best_idx) {
                best_idx = idx;
                best_neg = neg;
            }
        }
    }

    // 2. O(1) single-dot extension lookup (*.ext)
    if (rs->ext_ht.slots != nullptr) {
        ensure_ext_computed(item);
        if (item->ext_len > 0) {
            int32_t idx = -1;
            bool neg = false;
            if (ht_lookup(&rs->ext_ht, item->ext, (uint32_t)item->ext_len, item->ext_hash,
                          item->is_dir, &idx, &neg)) {
                if (idx > best_idx) {
                    best_idx = idx;
                    best_neg = neg;
                }
            }
        }
    }

    // 3. Scan remaining misc rules in reverse order; break as soon as rule_idx <= best_idx
    const cfd_misc_rule_t *misc = rs->misc;
    for (uint32_t i = rs->num_misc; i > 0; --i) {
        const cfd_misc_rule_t *r = &misc[i - 1];
        if (r->rule_idx <= best_idx) {
            break;
        }
        if (r->dir_only && !item->is_dir) {
            continue;
        }
        bool matched = false;
        switch (r->kind) {
        case RULE_PREFIX_NAME:
            matched = (item->name_len >= r->pat_len &&
                       memcmp(item->name, r->pat, r->pat_len) == 0);
            break;
        case RULE_SUFFIX_NAME:
            matched = (item->name_len >= r->pat_len &&
                       memcmp(item->name + (item->name_len - r->pat_len), r->pat, r->pat_len) ==
                           0);
            break;
        case RULE_CONTAINS_NAME:
            matched = (cfd_simd_find_exact(item->name, item->name_len, r->pat, r->pat_len) !=
                       nullptr);
            break;
        case RULE_GLOB_NAME:
            matched = cfd_glob_match(r->pat, r->pat_len, item->name, item->name_len, false, false);
            break;
        case RULE_EXACT_PATH:
            matched = (owner_rel != nullptr && owner_rel_len == r->pat_len &&
                       memcmp(owner_rel, r->pat, r->pat_len) == 0);
            break;
        case RULE_GLOB_PATH:
            matched = (owner_rel != nullptr &&
                       gitignore_path_glob_match(r->pat, r->pat_len, owner_rel, owner_rel_len));
            break;
        default:
            break;
        }
        if (matched) {
            best_idx = r->rule_idx;
            best_neg = r->negated;
            break;
        }
    }

    if (best_idx < 0) {
        return MATCH_NONE;
    }
    return best_neg ? MATCH_WHITELIST : MATCH_IGNORE;
}

static cfd_match_result_t eval_frame_ruleset(const cfd_ignore_frame_t *f, const cfd_ruleset_t *rs,
                                             cfd_eval_item_t *item) {
    if (!rs->has_any) {
        return MATCH_NONE;
    }
    if (!rs->has_anchored) {
        return eval_ruleset(rs, item, nullptr, 0);
    }

    // Compute path relative to frame's owning directory (zero-copy when frame is at/below root)
    if (f->prefix_len > 0) {
        size_t total = (size_t)f->prefix_len + item->rel_len;
        char stack_buf[4096];
        if (total < sizeof(stack_buf)) {
            memcpy(stack_buf, f->prefix_from_owner, f->prefix_len);
            memcpy(stack_buf + f->prefix_len, item->rel_path, item->rel_len);
            stack_buf[total] = '\0';
            return eval_ruleset(rs, item, stack_buf, total);
        }
        char *heap_buf = (char *)malloc(total + 1);
        if (heap_buf == nullptr) {
            return eval_ruleset(rs, item, nullptr, 0);
        }
        memcpy(heap_buf, f->prefix_from_owner, f->prefix_len);
        memcpy(heap_buf + f->prefix_len, item->rel_path, item->rel_len);
        heap_buf[total] = '\0';
        cfd_match_result_t res = eval_ruleset(rs, item, heap_buf, total);
        free(heap_buf);
        return res;
    }

    if (f->dir_rel_len > 0) {
        if (item->rel_len > f->dir_rel_len && item->rel_path[f->dir_rel_len] == '/' &&
            memcmp(item->rel_path, f->dir_rel, f->dir_rel_len) == 0) {
            return eval_ruleset(rs, item, item->rel_path + f->dir_rel_len + 1,
                                item->rel_len - f->dir_rel_len - 1);
        }
        return eval_ruleset(rs, item, nullptr, 0);
    }

    return eval_ruleset(rs, item, item->rel_path, item->rel_len);
}

static cfd_match_result_t eval_ignore_file_ruleset(const cfd_ruleset_t *rs,
                                                   const cfd_ignore_frame_t *frame,
                                                   cfd_eval_item_t *item) {
    if (!rs->has_any) {
        return MATCH_NONE;
    }
    if (rs->has_anchored && frame != nullptr && frame->cwd_prefix_len > 0) {
        size_t total = (size_t)frame->cwd_prefix_len + item->rel_len;
        char stack_buf[4096];
        if (total < sizeof(stack_buf)) {
            memcpy(stack_buf, frame->cwd_prefix, frame->cwd_prefix_len);
            memcpy(stack_buf + frame->cwd_prefix_len, item->rel_path, item->rel_len);
            stack_buf[total] = '\0';
            return eval_ruleset(rs, item, stack_buf, total);
        }
        char *heap_buf = (char *)malloc(total + 1);
        if (heap_buf == nullptr) {
            return eval_ruleset(rs, item, item->rel_path, item->rel_len);
        }
        memcpy(heap_buf, frame->cwd_prefix, frame->cwd_prefix_len);
        memcpy(heap_buf + frame->cwd_prefix_len, item->rel_path, item->rel_len);
        heap_buf[total] = '\0';
        cfd_match_result_t res = eval_ruleset(rs, item, heap_buf, total);
        free(heap_buf);
        return res;
    }
    return eval_ruleset(rs, item, item->rel_path, item->rel_len);
}

static cfd_match_result_t eval_non_exclude_tiers(const cfd_ignore_ctx_t *ctx,
                                                 const cfd_ignore_frame_t *frame,
                                                 cfd_eval_item_t *item) {
    if (!ctx->no_ignore && frame != nullptr) {
        // Tier 2: Per-dir .fdignore (deepest wins)
        for (const cfd_ignore_frame_t *f = frame->top_fdignore; f != nullptr;
             f = f->prev_fdignore) {
            cfd_match_result_t r = eval_frame_ruleset(f, &f->fdignore, item);
            if (r != MATCH_NONE) {
                return r;
            }
        }

        // Tier 3: Per-dir .ignore (deepest wins)
        for (const cfd_ignore_frame_t *f = frame->top_ignore; f != nullptr; f = f->prev_ignore) {
            cfd_match_result_t r = eval_frame_ruleset(f, &f->ignore, item);
            if (r != MATCH_NONE) {
                return r;
            }
        }

        // Tier 4: Per-dir .gitignore (deepest wins; active inside git repo or !require_git)
        if (!ctx->no_ignore_vcs && (frame->in_git || !ctx->require_git)) {
            for (const cfd_ignore_frame_t *f = frame->top_gitignore; f != nullptr;
                 f = f->prev_gitignore) {
                cfd_match_result_t r = eval_frame_ruleset(f, &f->gitignore, item);
                if (r != MATCH_NONE) {
                    return r;
                }
            }
        }

        // Tier 5: .git/info/exclude
        if (!ctx->no_ignore_vcs && frame->in_git) {
            for (const cfd_ignore_frame_t *f = frame->top_git_exclude; f != nullptr;
                 f = f->prev_git_exclude) {
                cfd_match_result_t r = eval_frame_ruleset(f, &f->git_exclude, item);
                if (r != MATCH_NONE) {
                    return r;
                }
            }
        }
    }

    // Tier 6: Global gitignore (when !no_ignore && !no_ignore_vcs && (in_git || !require_git))
    if (!ctx->no_ignore && !ctx->no_ignore_vcs && ctx->global_gitignore.has_any) {
        bool in_git = (frame != nullptr && frame->in_git);
        if (in_git || !ctx->require_git) {
            cfd_match_result_t r =
                eval_ruleset(&ctx->global_gitignore, item, item->rel_path, item->rel_len);
            if (r != MATCH_NONE) {
                return r;
            }
        }
    }

    // Tier 7: --ignore-file files (later files override earlier; anchored at search CWD)
    for (size_t i = ctx->num_ignore_files; i > 0; --i) {
        cfd_match_result_t r = eval_ignore_file_ruleset(&ctx->ignore_files[i - 1], frame, item);
        if (r != MATCH_NONE) {
            return r;
        }
    }

    // Tier 8: Global fd ignore file ($XDG_CONFIG_HOME/fd/ignore or ~/.config/fd/ignore)
    if (!ctx->no_ignore && !ctx->no_global_ignore_file && ctx->global_fdignore.has_any) {
        cfd_match_result_t r =
            eval_ruleset(&ctx->global_fdignore, item, item->rel_path, item->rel_len);
        if (r != MATCH_NONE) {
            return r;
        }
    }

    return MATCH_NONE;
}

bool cfd_ignore_has_whitelist(const cfd_ignore_ctx_t *ctx, const cfd_ignore_frame_t *frame) {
    if (CFD_LIKELY(ctx == nullptr || ctx->disabled)) {
        return false;
    }
    return ctx->any_file_negation || (!ctx->no_ignore && frame != nullptr && frame->has_negation);
}

bool cfd_ignore_is_whitelisted(const cfd_ignore_ctx_t *ctx, const cfd_ignore_frame_t *frame,
                               const char *rel_path, size_t rel_len, const char *name,
                               size_t name_len, bool is_dir) {
    if (CFD_LIKELY(!cfd_ignore_has_whitelist(ctx, frame))) {
        return false;
    }

    cfd_eval_item_t item = {
        .rel_path = rel_path,
        .rel_len = rel_len,
        .name = name,
        .name_len = name_len,
        .name_hash = ht_hash(name, name_len),
        .ext = nullptr,
        .ext_len = 0,
        .ext_hash = 0,
        .ext_checked = false,
        .is_dir = is_dir,
    };

    // -E exclude still takes precedence over ignore-file whitelists
    if (ctx->cli_excludes.has_any) {
        cfd_match_result_t r = eval_ruleset(&ctx->cli_excludes, &item, rel_path, rel_len);
        if (r == MATCH_IGNORE) {
            return false;
        }
    }

    return eval_non_exclude_tiers(ctx, frame, &item) == MATCH_WHITELIST;
}

bool cfd_ignore_is_ignored(const cfd_ignore_ctx_t *ctx, const cfd_ignore_frame_t *frame,
                           const char *rel_path, size_t rel_len, const char *name,
                           size_t name_len, bool is_dir) {
    if (CFD_UNLIKELY(ctx == nullptr || ctx->disabled)) {
        return false;
    }

    cfd_eval_item_t item = {
        .rel_path = rel_path,
        .rel_len = rel_len,
        .name = name,
        .name_len = name_len,
        .name_hash = ht_hash(name, name_len),
        .ext = nullptr,
        .ext_len = 0,
        .ext_hash = 0,
        .ext_checked = false,
        .is_dir = is_dir,
    };

    // Tier 1: CLI -E excludes (always active even with -I).
    // Negated -E rules (e.g. -E '!*.log') only override earlier -E rules —
    // they NEVER resurrect files ignored by .gitignore/.ignore/.fdignore!
    if (ctx->cli_excludes.has_any) {
        cfd_match_result_t r = eval_ruleset(&ctx->cli_excludes, &item, rel_path, rel_len);
        if (r == MATCH_IGNORE) {
            return true;
        }
    }

    return eval_non_exclude_tiers(ctx, frame, &item) == MATCH_IGNORE;
}
