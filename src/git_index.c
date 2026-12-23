#include "git_index.h"
#include "ignore.h"
#include "simd.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

CFD_INLINE uint16_t read_be16(const unsigned char *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

CFD_INLINE uint32_t read_be32(const unsigned char *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) |
           (uint32_t)p[3];
}

static bool ensure_buf(char **buf, size_t *cap, size_t need) {
    if (CFD_LIKELY(need <= *cap)) {
        return true;
    }
    size_t ncap = *cap ? *cap * 2 : 4096;
    while (ncap < need) {
        ncap *= 2;
    }
    char *nb = (char *)realloc(*buf, ncap);
    if (CFD_UNLIKELY(nb == nullptr)) {
        return false;
    }
    *buf = nb;
    *cap = ncap;
    return true;
}

// Git index v4 offset-varint decoder (from git/varint.c)
static bool decode_git_varint(const unsigned char *data, size_t size, size_t *pos, uint64_t *out) {
    if (*pos >= size) {
        return false;
    }
    unsigned char c = data[(*pos)++];
    uint64_t val = c & 0x7FU;
    while ((c & 0x80U) != 0) {
        if (val == UINT64_MAX) {
            return false;
        }
        val += 1;
        if ((val >> 57) != 0) {
            return false;
        }
        if (*pos >= size) {
            return false;
        }
        c = data[(*pos)++];
        val = (val << 7) | (uint64_t)(c & 0x7FU);
    }
    *out = val;
    return true;
}

// Find enclosing git repo root and resolve gitdir (supports worktree/submodule `.git` files)
static bool find_git_repo(const char *start_abs, char *repo_root, size_t repo_cap, char *git_dir,
                          size_t git_cap) {
    char cur[PATH_MAX];
    size_t len = strlen(start_abs);
    if (len == 0 || len >= sizeof(cur)) {
        return false;
    }
    memcpy(cur, start_abs, len + 1);
    while (len > 1 && cur[len - 1] == '/') {
        cur[--len] = '\0';
    }

    for (;;) {
        char dotgit[PATH_MAX];
        int n = snprintf(dotgit, sizeof(dotgit), "%s/.git",
                         (len == 1 && cur[0] == '/') ? "" : cur);
        if (n > 0 && (size_t)n < sizeof(dotgit)) {
            struct stat st;
            if (lstat(dotgit, &st) == 0) {
                if (S_ISDIR(st.st_mode)) {
                    if (len >= repo_cap || (size_t)n >= git_cap) {
                        return false;
                    }
                    memcpy(repo_root, cur, len + 1);
                    memcpy(git_dir, dotgit, (size_t)n + 1);
                    return true;
                }
                if (S_ISREG(st.st_mode)) {
                    int fd = open(dotgit, O_RDONLY | O_CLOEXEC);
                    if (fd >= 0) {
                        char buf[PATH_MAX];
                        ssize_t r = read(fd, buf, sizeof(buf) - 1);
                        close(fd);
                        if (r > 7 && memcmp(buf, "gitdir:", 7) == 0) {
                            size_t p = 7;
                            size_t rlen = (size_t)r;
                            while (p < rlen && (buf[p] == ' ' || buf[p] == '\t')) {
                                p++;
                            }
                            size_t end = p;
                            while (end < rlen && buf[end] != '\n' && buf[end] != '\r') {
                                end++;
                            }
                            while (end > p && (buf[end - 1] == ' ' || buf[end - 1] == '\t')) {
                                end--;
                            }
                            size_t glen = end - p;
                            if (glen > 0 && len < repo_cap) {
                                memcpy(repo_root, cur, len + 1);
                                if (buf[p] == '/') {
                                    if (glen < git_cap) {
                                        memcpy(git_dir, buf + p, glen);
                                        git_dir[glen] = '\0';
                                        return true;
                                    }
                                } else {
                                    int gn = snprintf(git_dir, git_cap, "%s/%.*s",
                                                      (len == 1 && cur[0] == '/') ? "" : cur,
                                                      (int)glen, buf + p);
                                    if (gn > 0 && (size_t)gn < git_cap) {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if (len <= 1) {
            break;
        }
        size_t slash = len - 1;
        while (slash > 0 && cur[slash] != '/') {
            slash--;
        }
        len = (slash == 0) ? 1 : slash;
        cur[len] = '\0';
    }
    return false;
}

static bool path_has_hidden_component(const char *rel, size_t len) {
    if (len > 0 && rel[0] == '.') {
        return true;
    }
    for (size_t i = 0; i + 1 < len; ++i) {
        if (rel[i] == '/' && rel[i + 1] == '.') {
            return true;
        }
    }
    return false;
}

static uint32_t path_depth(const char *rel, size_t len) {
    uint32_t depth = 1;
    for (size_t i = 0; i < len; ++i) {
        if (rel[i] == '/') {
            depth++;
        }
    }
    return depth;
}

CFD_INLINE cfd_obj_kind_t idx_mode_to_kind(uint32_t mode) {
    switch (mode & 0170000U) {
    case 0100000U:
        return CFD_OBJ_FILE;
    case 0040000U:
    case 0160000U: // gitlink / submodule entry
        return CFD_OBJ_DIR;
    case 0120000U:
        return CFD_OBJ_SYMLINK;
    case 0140000U:
        return CFD_OBJ_SOCKET;
    case 0010000U:
        return CFD_OBJ_PIPE;
    case 0060000U:
        return CFD_OBJ_BLOCK;
    case 0020000U:
        return CFD_OBJ_CHAR;
    default:
        return CFD_OBJ_UNKNOWN;
    }
}

CFD_INLINE cfd_obj_kind_t stat_mode_to_kind(mode_t m) {
    if (S_ISREG(m)) {
        return CFD_OBJ_FILE;
    }
    if (S_ISDIR(m)) {
        return CFD_OBJ_DIR;
    }
    if (S_ISLNK(m)) {
        return CFD_OBJ_SYMLINK;
    }
    if (S_ISSOCK(m)) {
        return CFD_OBJ_SOCKET;
    }
    if (S_ISFIFO(m)) {
        return CFD_OBJ_PIPE;
    }
    if (S_ISBLK(m)) {
        return CFD_OBJ_BLOCK;
    }
    if (S_ISCHR(m)) {
        return CFD_OBJ_CHAR;
    }
    return CFD_OBJ_UNKNOWN;
}

static bool tracked_dir_is_empty(int repo_fd, const char *entry_path) {
    int fd = openat(repo_fd, entry_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    DIR *d = fdopendir(fd);
    if (d == nullptr) {
        close(fd);
        return false;
    }
    bool empty = true;
    struct dirent *de;
    while ((de = readdir(d)) != nullptr) {
        if (!(de->d_name[0] == '.' &&
              (de->d_name[1] == '\0' || (de->d_name[1] == '.' && de->d_name[2] == '\0')))) {
            empty = false;
            break;
        }
    }
    closedir(d);
    return empty;
}

// Check CLI -E excludes on every ancestor directory prefix AND the entry itself
static bool tracked_is_excluded(const cfd_ignore_ctx_t *excl_ctx, const char *rel, size_t rel_len,
                                const char *name, size_t name_len, bool is_dir) {
    size_t comp_start = 0;
    for (size_t i = 0; i < rel_len; ++i) {
        if (rel[i] == '/') {
            size_t comp_len = i - comp_start;
            if (comp_len > 0 &&
                cfd_ignore_is_ignored(excl_ctx, nullptr, rel, i, rel + comp_start, comp_len,
                                      true)) {
                return true;
            }
            comp_start = i + 1;
        }
    }
    return cfd_ignore_is_ignored(excl_ctx, nullptr, rel, rel_len, name, name_len, is_dir);
}

static bool check_stat_filters(const cfd_config_t *cfg, int repo_fd, const char *entry_path,
                               const struct stat *st, uint16_t base_type_mask, bool want_exec,
                               bool want_empty) {
    cfd_obj_kind_t kind = stat_mode_to_kind(st->st_mode);
    if (base_type_mask != 0 && (cfd_obj_to_type_bit(kind) & base_type_mask) == 0) {
        return false;
    }

    if (cfg->num_size_filters > 0) {
        if (kind != CFD_OBJ_FILE) {
            return false;
        }
        uint64_t fsz = (st->st_size < 0) ? 0ULL : (uint64_t)st->st_size;
        for (size_t i = 0; i < cfg->num_size_filters; ++i) {
            const cfd_size_filter_t *sf = &cfg->size_filters[i];
            if (sf->op == CFD_SIZE_EQ && fsz != sf->bytes) {
                return false;
            }
            if (sf->op == CFD_SIZE_GT && fsz < sf->bytes) {
                return false;
            }
            if (sf->op == CFD_SIZE_LT && fsz > sf->bytes) {
                return false;
            }
        }
    }

    if (cfg->has_changed_within && (int64_t)st->st_mtime < cfg->changed_within_sec) {
        return false;
    }
    if (cfg->has_changed_before && (int64_t)st->st_mtime > cfg->changed_before_sec) {
        return false;
    }

    if (cfg->has_owner) {
        if (cfg->owner.has_uid) {
            bool eq = ((uint32_t)st->st_uid == cfg->owner.uid);
            if (cfg->owner.negate_uid ? eq : !eq) {
                return false;
            }
        }
        if (cfg->owner.has_gid) {
            bool eq = ((uint32_t)st->st_gid == cfg->owner.gid);
            if (cfg->owner.negate_gid ? eq : !eq) {
                return false;
            }
        }
    }

    if (want_exec && kind == CFD_OBJ_FILE) {
        if (faccessat(repo_fd, entry_path, X_OK, AT_EACCESS) != 0) {
            return false;
        }
    }

    if (want_empty && (kind == CFD_OBJ_FILE || kind == CFD_OBJ_DIR)) {
        if (kind == CFD_OBJ_FILE) {
            if (st->st_size != 0) {
                return false;
            }
        } else if (!tracked_dir_is_empty(repo_fd, entry_path)) {
            return false;
        }
    }

    return true;
}

// Build display prefix WITHOUT trailing '/' (except when root is "/"), matching walk.c
static void build_display_prefix(const cfd_config_t *cfg, const char *raw_root,
                                 const char *root_abs, char *out, size_t out_cap, size_t *out_len) {
    if (cfg->absolute_path) {
        size_t alen = strlen(root_abs);
        if (alen >= out_cap) {
            alen = out_cap - 1;
        }
        memcpy(out, root_abs, alen);
        while (alen > 1 && out[alen - 1] == '/') {
            alen--;
        }
        out[alen] = '\0';
        *out_len = alen;
        return;
    }

    bool strip_cwd = false;
    switch (cfg->strip_cwd_prefix) {
    case CFD_TRI_ALWAYS:
        strip_cwd = true;
        break;
    case CFD_TRI_NEVER:
        strip_cwd = false;
        break;
    case CFD_TRI_AUTO:
    default:
        strip_cwd = !cfg->explicit_paths && !cfg->print0 && !cfg->exec_mode && !cfg->exec_batch &&
                    !cfg->absolute_path;
        break;
    }

    if (strcmp(raw_root, "-") == 0) {
        if (out_cap >= 4) {
            memcpy(out, "./-", 4);
            *out_len = 3;
        } else {
            out[0] = '\0';
            *out_len = 0;
        }
        return;
    }

    size_t rlen = strlen(raw_root);
    if (rlen >= out_cap) {
        rlen = out_cap - 1;
    }
    memcpy(out, raw_root, rlen);
    out[rlen] = '\0';
    while (rlen > 1 && out[rlen - 1] == '/') {
        out[--rlen] = '\0';
    }
    if (strip_cwd) {
        if (rlen == 1 && out[0] == '.') {
            out[0] = '\0';
            rlen = 0;
        } else if (rlen > 2 && out[0] == '.' && out[1] == '/' && out[2] != '-') {
            memmove(out, out + 2, rlen - 1);
            rlen -= 2;
        }
    }
    *out_len = rlen;
}

int cfd_run_tracked(const cfd_config_t *cfg, const cfd_matcher_t *matcher, cfd_output_t *out,
                    _Atomic int *stop_flag) {
    if (cfg == nullptr || matcher == nullptr || out == nullptr || stop_flag == nullptr) {
        return 1;
    }

    cfd_outbuf_t ob;
    if (!cfd_outbuf_init(&ob)) {
        fprintf(stderr, "cfd: failed to initialize output buffer\n");
        return 1;
    }

    cfd_match_scratch_t scratch;
    cfd_match_scratch_init(&scratch);

    // Optional CLI -E excludes context (only active excludes, ignore files disabled)
    cfd_ignore_ctx_t *excl_ctx = nullptr;
    if (cfg->num_excludes > 0) {
        cfd_config_t excl_cfg = {0};
        excl_cfg.no_ignore = true;
        excl_cfg.excludes = cfg->excludes;
        excl_cfg.num_excludes = cfg->num_excludes;
        excl_ctx = cfd_ignore_ctx_create(&excl_cfg);
    }

    // Precompute type filter flags identically to walk.c
    uint16_t base_type_mask =
        (uint16_t)(cfg->type_mask & (CFD_TYPE_FILE | CFD_TYPE_DIR | CFD_TYPE_SYMLINK |
                                     CFD_TYPE_SOCKET | CFD_TYPE_PIPE | CFD_TYPE_BLOCK |
                                     CFD_TYPE_CHAR));
    bool want_exec = (cfg->type_mask & CFD_TYPE_EXEC) != 0;
    bool want_empty = (cfg->type_mask & CFD_TYPE_EMPTY) != 0;
    if (want_exec) {
        base_type_mask |= CFD_TYPE_FILE;
    }
    if (want_empty && (base_type_mask & (CFD_TYPE_FILE | CFD_TYPE_DIR)) == 0) {
        base_type_mask |= (uint16_t)(CFD_TYPE_FILE | CFD_TYPE_DIR);
    }

    bool need_stat = (cfg->num_size_filters > 0) || cfg->has_changed_within ||
                     cfg->has_changed_before || cfg->has_owner || want_empty ||
                     ((base_type_mask & (CFD_TYPE_SOCKET | CFD_TYPE_PIPE | CFD_TYPE_BLOCK |
                                         CFD_TYPE_CHAR)) != 0);
    bool need_repo_fd = need_stat || want_exec;

    char cwd[PATH_MAX];
    size_t cwd_len = 0;
    if (cfg->full_path) {
        if (getcwd(cwd, sizeof(cwd)) != nullptr) {
            cwd_len = strlen(cwd);
        }
    }

    char *tmp_path = nullptr;
    size_t tmp_path_cap = 0;

    const char *default_root = ".";
    const char *const *roots = (cfg->num_paths > 0) ? cfg->paths : &default_root;
    size_t num_roots = (cfg->num_paths > 0) ? cfg->num_paths : 1;

    size_t valid_roots = 0;
    bool had_fatal = false;

    for (size_t r = 0; r < num_roots; ++r) {
        if (CFD_UNLIKELY(atomic_load_explicit(stop_flag, memory_order_relaxed) != 0)) {
            break;
        }

        const char *raw_root = roots[r];
        struct stat rst;
        if (stat(raw_root, &rst) != 0) {
            fprintf(stderr, "cfd: '%s': %s\n", raw_root, strerror(errno));
            continue;
        }
        if (!S_ISDIR(rst.st_mode)) {
            fprintf(stderr, "cfd: '%s': is not a directory\n", raw_root);
            continue;
        }

        char root_abs[PATH_MAX];
        if (realpath(raw_root, root_abs) == nullptr) {
            fprintf(stderr, "cfd: '%s': %s\n", raw_root, strerror(errno));
            continue;
        }

        char repo_root[PATH_MAX];
        char git_dir[PATH_MAX];
        if (!find_git_repo(root_abs, repo_root, sizeof(repo_root), git_dir, sizeof(git_dir))) {
            fprintf(stderr, "cfd: '%s': not a git repository\n", raw_root);
            continue;
        }

        valid_roots++;

        // Compute prefix of search root relative to repo_root
        size_t repo_root_len = strlen(repo_root);
        size_t root_abs_len = strlen(root_abs);
        const char *repo_prefix = "";
        size_t repo_prefix_len = 0;
        if (root_abs_len > repo_root_len) {
            if (repo_root_len == 1 && repo_root[0] == '/') {
                repo_prefix = root_abs + 1;
                repo_prefix_len = root_abs_len - 1;
            } else if (root_abs[repo_root_len] == '/') {
                repo_prefix = root_abs + repo_root_len + 1;
                repo_prefix_len = root_abs_len - repo_root_len - 1;
            }
        }

        char disp_prefix[PATH_MAX];
        size_t disp_prefix_len = 0;
        build_display_prefix(cfg, raw_root, root_abs, disp_prefix, sizeof(disp_prefix),
                             &disp_prefix_len);

        // Compute absolute subject prefix for -p/--full-path matching (matches walk.c)
        char subj_abs[PATH_MAX];
        size_t subj_abs_len = 0;
        if (cfg->full_path) {
            if (raw_root[0] == '/') {
                size_t rl = strlen(raw_root);
                if (rl >= sizeof(subj_abs)) {
                    rl = sizeof(subj_abs) - 1;
                }
                memcpy(subj_abs, raw_root, rl);
                while (rl > 1 && subj_abs[rl - 1] == '/') {
                    rl--;
                }
                subj_abs[rl] = '\0';
                subj_abs_len = rl;
            } else if (cwd_len > 0) {
                const char *rr = raw_root;
                size_t rrl = strlen(rr);
                while (rrl > 1 && rr[rrl - 1] == '/') {
                    rrl--;
                }
                if (rrl == 1 && rr[0] == '.') {
                    rr = "";
                    rrl = 0;
                } else if (rrl >= 2 && rr[0] == '.' && rr[1] == '/') {
                    rr += 2;
                    rrl -= 2;
                }
                if (rrl == 0) {
                    memcpy(subj_abs, cwd, cwd_len + 1);
                    subj_abs_len = cwd_len;
                } else {
                    bool sep = (cwd[cwd_len - 1] != '/');
                    int sn = snprintf(subj_abs, sizeof(subj_abs), "%s%s%.*s", cwd, sep ? "/" : "",
                                      (int)rrl, rr);
                    subj_abs_len = (sn > 0 && (size_t)sn < sizeof(subj_abs)) ? (size_t)sn : 0;
                }
            } else {
                memcpy(subj_abs, root_abs, root_abs_len + 1);
                subj_abs_len = root_abs_len;
            }
        }

        char index_path[PATH_MAX];
        int n = snprintf(index_path, sizeof(index_path), "%s/index", git_dir);
        if (n <= 0 || (size_t)n >= sizeof(index_path)) {
            fprintf(stderr, "cfd: git index path too long\n");
            had_fatal = true;
            continue;
        }

        int idx_fd = open(index_path, O_RDONLY | O_CLOEXEC);
        if (idx_fd < 0) {
            if (errno == ENOENT) {
                // Brand new git repo with no index yet -> 0 tracked files
                continue;
            }
            fprintf(stderr, "cfd: failed to open '%s': %s\n", index_path, strerror(errno));
            had_fatal = true;
            continue;
        }

        struct stat idx_st;
        if (fstat(idx_fd, &idx_st) != 0 || idx_st.st_size < 12) {
            close(idx_fd);
            if (idx_st.st_size == 0) {
                continue;
            }
            fprintf(stderr, "cfd: invalid git index '%s'\n", index_path);
            had_fatal = true;
            continue;
        }

        size_t idx_size = (size_t)idx_st.st_size;
        const unsigned char *data =
            (const unsigned char *)mmap(nullptr, idx_size, PROT_READ, MAP_PRIVATE, idx_fd, 0);
        close(idx_fd);
        if (data == MAP_FAILED) {
            fprintf(stderr, "cfd: mmap failed for '%s': %s\n", index_path, strerror(errno));
            had_fatal = true;
            continue;
        }

        // Validate DIRC header
        if (memcmp(data, "DIRC", 4) != 0) {
            munmap((void *)data, idx_size);
            fprintf(stderr, "cfd: invalid git index signature in '%s'\n", index_path);
            had_fatal = true;
            continue;
        }
        uint32_t version = read_be32(data + 4);
        uint32_t num_entries = read_be32(data + 8);
        if (version < 2 || version > 4) {
            munmap((void *)data, idx_size);
            fprintf(stderr, "cfd: unsupported git index version %u\n", version);
            had_fatal = true;
            continue;
        }

        int repo_fd = -1;
        if (need_repo_fd) {
            repo_fd = open(repo_root, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            if (repo_fd < 0) {
                munmap((void *)data, idx_size);
                fprintf(stderr, "cfd: failed to open repo root '%s': %s\n", repo_root,
                        strerror(errno));
                had_fatal = true;
                continue;
            }
        }

        // Buffers for v4 prefix decompression and conflict-stage deduplication
        char v4_stack[4096];
        char *v4_buf = v4_stack;
        size_t v4_cap = sizeof(v4_stack);
        size_t v4_len = 0;
        bool v4_heap = false;

        const char *last_emitted_path = nullptr;
        size_t last_emitted_len = 0;
        char last_v4_copy[4096];

        size_t pos = 12;
        for (uint32_t i = 0; i < num_entries; ++i) {
            if (CFD_UNLIKELY(atomic_load_explicit(stop_flag, memory_order_relaxed) != 0)) {
                break;
            }

            size_t entry_start = pos;
            if (pos + 62 > idx_size) {
                break;
            }

            uint32_t idx_mode = read_be32(data + pos + 24);
            uint16_t flags = read_be16(data + pos + 60);
            uint16_t stage = (flags >> 12) & 0x3U;
            bool extended = (version >= 3) && ((flags & 0x4000U) != 0);
            uint16_t name_len_hint = flags & 0x0FFFU;
            pos += 62;

            if (extended) {
                if (pos + 2 > idx_size) {
                    break;
                }
                pos += 2;
            }

            const char *entry_path = nullptr;
            size_t entry_len = 0;

            if (version < 4) {
                if (name_len_hint < 0x0FFFU) {
                    if (pos + name_len_hint >= idx_size || data[pos + name_len_hint] != '\0') {
                        break;
                    }
                    entry_path = (const char *)(data + pos);
                    entry_len = name_len_hint;
                } else {
                    const void *nul = memchr(data + pos, '\0', idx_size - pos);
                    if (nul == nullptr) {
                        break;
                    }
                    entry_path = (const char *)(data + pos);
                    entry_len = (size_t)((const unsigned char *)nul - (data + pos));
                }
                size_t total = ((pos - entry_start) + entry_len + 8) & ~(size_t)7;
                pos = entry_start + total;
            } else {
                uint64_t strip_len = 0;
                if (!decode_git_varint(data, idx_size, &pos, &strip_len)) {
                    break;
                }
                if (strip_len > v4_len) {
                    break;
                }
                const void *nul = memchr(data + pos, '\0', idx_size - pos);
                if (nul == nullptr) {
                    break;
                }
                size_t suf_len = (size_t)((const unsigned char *)nul - (data + pos));
                size_t keep_len = v4_len - (size_t)strip_len;
                size_t new_len = keep_len + suf_len;
                if (new_len + 1 > v4_cap) {
                    size_t ncap = v4_cap * 2;
                    while (ncap < new_len + 1) {
                        ncap *= 2;
                    }
                    char *nbuf = (char *)malloc(ncap);
                    if (nbuf == nullptr) {
                        break;
                    }
                    if (keep_len > 0) {
                        memcpy(nbuf, v4_buf, keep_len);
                    }
                    if (v4_heap) {
                        free(v4_buf);
                    }
                    v4_buf = nbuf;
                    v4_cap = ncap;
                    v4_heap = true;
                }
                if (suf_len > 0) {
                    memcpy(v4_buf + keep_len, data + pos, suf_len);
                }
                v4_buf[new_len] = '\0';
                v4_len = new_len;
                entry_path = v4_buf;
                entry_len = v4_len;
                pos += suf_len + 1;
            }

            // Deduplicate merge-conflict entries (stages 1/2/3 repeat the same path consecutively)
            if (stage > 0 && last_emitted_path != nullptr && last_emitted_len == entry_len &&
                memcmp(last_emitted_path, entry_path, entry_len) == 0) {
                continue;
            }
            if (stage > 0) {
                if (version < 4) {
                    last_emitted_path = entry_path;
                    last_emitted_len = entry_len;
                } else if (entry_len < sizeof(last_v4_copy)) {
                    memcpy(last_v4_copy, entry_path, entry_len);
                    last_emitted_path = last_v4_copy;
                    last_emitted_len = entry_len;
                }
            } else {
                last_emitted_path = nullptr;
                last_emitted_len = 0;
            }

            // Filter by search root prefix
            const char *rel = entry_path;
            size_t rel_len = entry_len;
            if (repo_prefix_len > 0) {
                if (entry_len <= repo_prefix_len || entry_path[repo_prefix_len] != '/' ||
                    memcmp(entry_path, repo_prefix, repo_prefix_len) != 0) {
                    continue;
                }
                rel = entry_path + repo_prefix_len + 1;
                rel_len = entry_len - repo_prefix_len - 1;
            }

            // Depth check
            if (cfg->min_depth > 0 || cfg->has_max_depth) {
                uint32_t d = path_depth(rel, rel_len);
                if (d < cfg->min_depth || (cfg->has_max_depth && d > cfg->max_depth)) {
                    continue;
                }
            }

            // Hidden check (when -H is not set)
            if (!cfg->hidden && path_has_hidden_component(rel, rel_len)) {
                continue;
            }

            // Extract basename
            const char *slash = cfd_simd_memrchr(rel, rel_len, '/');
            const char *name = slash ? (slash + 1) : rel;
            size_t name_len = (size_t)((rel + rel_len) - name);

            // Fast extension filter
            if (!cfd_matcher_ext_ok(matcher, name, name_len)) {
                continue;
            }

            cfd_obj_kind_t idx_kind = idx_mode_to_kind(idx_mode);
            bool is_dir = (idx_kind == CFD_OBJ_DIR);

            // Fast pre-check on index mode when symlinks are not being followed
            if (!cfg->follow_symlinks) {
                if (base_type_mask != 0 && (cfd_obj_to_type_bit(idx_kind) & base_type_mask) == 0) {
                    continue;
                }
                if (cfg->num_size_filters > 0 && idx_kind != CFD_OBJ_FILE) {
                    continue;
                }
            }

            // Pattern match (basename or full absolute path when -p is set)
            if (!matcher->match_all) {
                const char *target = name;
                size_t tlen = name_len;
                if (CFD_UNLIKELY(cfg->full_path)) {
                    bool sep = (subj_abs_len > 0 && subj_abs[subj_abs_len - 1] != '/');
                    size_t need = subj_abs_len + (sep ? 1u : 0u) + rel_len + 1u;
                    if (CFD_LIKELY(ensure_buf(&tmp_path, &tmp_path_cap, need))) {
                        char *p = tmp_path;
                        if (subj_abs_len > 0) {
                            memcpy(p, subj_abs, subj_abs_len);
                            p += subj_abs_len;
                            if (sep) {
                                *p++ = '/';
                            }
                        }
                        memcpy(p, rel, rel_len);
                        p[rel_len] = '\0';
                        target = tmp_path;
                        tlen = (size_t)((p + rel_len) - tmp_path);
                    } else {
                        target = rel;
                        tlen = rel_len;
                    }
                }
                if (!cfd_matcher_match(matcher, target, tlen, &scratch)) {
                    continue;
                }
            }

            // CLI -E exclude check (including every ancestor directory prefix)
            if (excl_ctx != nullptr &&
                tracked_is_excluded(excl_ctx, rel, rel_len, name, name_len, is_dir)) {
                continue;
            }

            // Stat / exec / empty / size / mtime / owner probes against worktree
            if (need_stat) {
                struct stat st;
                int sflags = cfg->follow_symlinks ? 0 : AT_SYMLINK_NOFOLLOW;
                if (fstatat(repo_fd, entry_path, &st, sflags) != 0) {
                    continue;
                }
                if (!check_stat_filters(cfg, repo_fd, entry_path, &st, base_type_mask, want_exec,
                                        want_empty)) {
                    continue;
                }
                if (cfg->follow_symlinks) {
                    is_dir = S_ISDIR(st.st_mode);
                }
            } else if (want_exec && idx_kind == CFD_OBJ_FILE) {
                if (faccessat(repo_fd, entry_path, X_OK, AT_EACCESS) != 0) {
                    continue;
                }
            }

            // Split into (emit_prefix, name) for cfd_output_emit
            size_t rel_dir_len = (slash != nullptr) ? (size_t)(slash - rel) : 0;
            const char *emit_pfx = disp_prefix;
            size_t emit_pfx_len = disp_prefix_len;
            if (rel_dir_len > 0) {
                if (disp_prefix_len == 0) {
                    if (CFD_UNLIKELY(rel[0] == '-')) {
                        size_t need = 2u + rel_dir_len + 1u;
                        if (CFD_LIKELY(ensure_buf(&tmp_path, &tmp_path_cap, need))) {
                            tmp_path[0] = '.';
                            tmp_path[1] = '/';
                            memcpy(tmp_path + 2, rel, rel_dir_len);
                            tmp_path[2 + rel_dir_len] = '\0';
                            emit_pfx = tmp_path;
                            emit_pfx_len = 2u + rel_dir_len;
                        }
                    } else {
                        emit_pfx = rel;
                        emit_pfx_len = rel_dir_len;
                    }
                } else {
                    bool sep = (disp_prefix[disp_prefix_len - 1] != '/');
                    size_t need = disp_prefix_len + (sep ? 1u : 0u) + rel_dir_len + 1u;
                    if (CFD_LIKELY(ensure_buf(&tmp_path, &tmp_path_cap, need))) {
                        char *p = tmp_path;
                        memcpy(p, disp_prefix, disp_prefix_len);
                        p += disp_prefix_len;
                        if (sep) {
                            *p++ = '/';
                        }
                        memcpy(p, rel, rel_dir_len);
                        p[rel_dir_len] = '\0';
                        emit_pfx = tmp_path;
                        emit_pfx_len = (size_t)((p + rel_dir_len) - tmp_path);
                    }
                }
            }

            cfd_output_emit(out, &ob, -1, emit_pfx, (uint32_t)emit_pfx_len, name, (uint32_t)name_len,
                            is_dir, &scratch);
        }

        if (v4_heap) {
            free(v4_buf);
        }
        if (repo_fd >= 0) {
            close(repo_fd);
        }
        munmap((void *)data, idx_size);
    }

    cfd_output_flush(out, &ob);
    cfd_outbuf_destroy(&ob);
    free(tmp_path);
    cfd_ignore_ctx_destroy(excl_ctx);
    cfd_match_scratch_destroy(&scratch);

    return (had_fatal || valid_roots == 0) ? 1 : 0;
}
