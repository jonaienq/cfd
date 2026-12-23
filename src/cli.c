#include "cli.h"
#include "simd.h"

#include <ctype.h>
#include <errno.h>
#include <grp.h>
#include <limits.h>
#include <pwd.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void set_err(char *err_buf, size_t err_cap, const char *fmt, ...) {
    if (err_buf == nullptr || err_cap == 0) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_buf, err_cap, fmt, ap);
    va_end(ap);
}

static bool push_cstr(const char ***arr, size_t *len, size_t *cap, const char *val) {
    if (*len >= *cap) {
        size_t ncap = (*cap == 0) ? 8 : (*cap * 2);
        const char **narr = (const char **)realloc(*arr, ncap * sizeof(const char *));
        if (narr == nullptr) {
            return false;
        }
        *arr = narr;
        *cap = ncap;
    }
    (*arr)[(*len)++] = val;
    return true;
}

static bool push_size_filter(cfd_size_filter_t **arr, size_t *len, size_t *cap,
                             cfd_size_filter_t val) {
    if (*len >= *cap) {
        size_t ncap = (*cap == 0) ? 4 : (*cap * 2);
        cfd_size_filter_t *narr =
            (cfd_size_filter_t *)realloc(*arr, ncap * sizeof(cfd_size_filter_t));
        if (narr == nullptr) {
            return false;
        }
        *arr = narr;
        *cap = ncap;
    }
    (*arr)[(*len)++] = val;
    return true;
}

static bool parse_u64_strict(const char *s, uint64_t *out) {
    if (s == nullptr || *s == '\0') {
        return false;
    }
    // Reject leading whitespace or signs
    if (!isdigit((unsigned char)s[0])) {
        return false;
    }
    errno = 0;
    char *end = nullptr;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno == ERANGE || end == s || *end != '\0') {
        return false;
    }
    *out = (uint64_t)v;
    return true;
}

static bool parse_u32_strict(const char *s, uint32_t *out) {
    uint64_t v = 0;
    if (!parse_u64_strict(s, &v) || v > UINT32_MAX) {
        return false;
    }
    *out = (uint32_t)v;
    return true;
}

static bool parse_bool_eq(const char *eq_val, bool *out) {
    if (eq_val == nullptr) {
        *out = true;
        return true;
    }
    if (strcmp(eq_val, "true") == 0) {
        *out = true;
        return true;
    }
    if (strcmp(eq_val, "false") == 0) {
        *out = false;
        return true;
    }
    return false;
}

static bool parse_tristate(const char *val, cfd_tristate_t *out) {
    if (strcmp(val, "auto") == 0) {
        *out = CFD_TRI_AUTO;
        return true;
    }
    if (strcmp(val, "always") == 0) {
        *out = CFD_TRI_ALWAYS;
        return true;
    }
    if (strcmp(val, "never") == 0) {
        *out = CFD_TRI_NEVER;
        return true;
    }
    return false;
}

static bool parse_type_flag(const char *val, uint16_t *mask) {
    if (strcmp(val, "f") == 0 || strcmp(val, "file") == 0) {
        *mask |= CFD_TYPE_FILE;
        return true;
    }
    if (strcmp(val, "d") == 0 || strcmp(val, "dir") == 0 || strcmp(val, "directory") == 0) {
        *mask |= CFD_TYPE_DIR;
        return true;
    }
    if (strcmp(val, "l") == 0 || strcmp(val, "symlink") == 0) {
        *mask |= CFD_TYPE_SYMLINK;
        return true;
    }
    if (strcmp(val, "x") == 0 || strcmp(val, "executable") == 0) {
        *mask |= CFD_TYPE_EXEC;
        return true;
    }
    if (strcmp(val, "e") == 0 || strcmp(val, "empty") == 0) {
        *mask |= CFD_TYPE_EMPTY;
        return true;
    }
    if (strcmp(val, "s") == 0 || strcmp(val, "socket") == 0) {
        *mask |= CFD_TYPE_SOCKET;
        return true;
    }
    if (strcmp(val, "p") == 0 || strcmp(val, "pipe") == 0) {
        *mask |= CFD_TYPE_PIPE;
        return true;
    }
    if (strcmp(val, "b") == 0 || strcmp(val, "block-device") == 0) {
        *mask |= CFD_TYPE_BLOCK;
        return true;
    }
    if (strcmp(val, "c") == 0 || strcmp(val, "char-device") == 0) {
        *mask |= CFD_TYPE_CHAR;
        return true;
    }
    return false;
}

static bool ascii_streq_ci(const char *a, const char *b) {
    while (*a != '\0' && *b != '\0') {
        if (cfd_ascii_tolower((unsigned char)*a) != cfd_ascii_tolower((unsigned char)*b)) {
            return false;
        }
        a++;
        b++;
    }
    return *a == '\0' && *b == '\0';
}

static bool parse_size_spec(const char *spec, cfd_size_filter_t *out) {
    if (spec == nullptr || *spec == '\0') {
        return false;
    }
    cfd_size_op_t op = CFD_SIZE_EQ;
    if (*spec == '+') {
        op = CFD_SIZE_GT;
        spec++;
    } else if (*spec == '-') {
        op = CFD_SIZE_LT;
        spec++;
    }
    if (!isdigit((unsigned char)*spec)) {
        return false;
    }

    uint64_t num = 0;
    while (isdigit((unsigned char)*spec)) {
        uint64_t digit = (uint64_t)(*spec - '0');
        uint64_t tmp = 0;
        if (ckd_mul(&tmp, num, (uint64_t)10) || ckd_add(&num, tmp, digit)) {
            return false;
        }
        spec++;
    }

    uint64_t mult = 1;
    if (ascii_streq_ci(spec, "b")) {
        mult = 1;
    } else if (ascii_streq_ci(spec, "k") || ascii_streq_ci(spec, "kb")) {
        mult = 1000ULL;
    } else if (ascii_streq_ci(spec, "ki") || ascii_streq_ci(spec, "kib")) {
        mult = 1024ULL;
    } else if (ascii_streq_ci(spec, "m") || ascii_streq_ci(spec, "mb")) {
        mult = 1000ULL * 1000ULL;
    } else if (ascii_streq_ci(spec, "mi") || ascii_streq_ci(spec, "mib")) {
        mult = 1024ULL * 1024ULL;
    } else if (ascii_streq_ci(spec, "g") || ascii_streq_ci(spec, "gb")) {
        mult = 1000ULL * 1000ULL * 1000ULL;
    } else if (ascii_streq_ci(spec, "gi") || ascii_streq_ci(spec, "gib")) {
        mult = 1024ULL * 1024ULL * 1024ULL;
    } else if (ascii_streq_ci(spec, "t") || ascii_streq_ci(spec, "tb")) {
        mult = 1000ULL * 1000ULL * 1000ULL * 1000ULL;
    } else if (ascii_streq_ci(spec, "ti") || ascii_streq_ci(spec, "tib")) {
        mult = 1024ULL * 1024ULL * 1024ULL * 1024ULL;
    } else {
        return false;
    }

    uint64_t total = 0;
    if (ckd_mul(&total, num, mult)) {
        return false;
    }

    out->op = op;
    out->bytes = total;
    return true;
}

static bool parse_digits_n(const char *s, size_t n, int *out) {
    int v = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!isdigit((unsigned char)s[i])) {
            return false;
        }
        v = v * 10 + (s[i] - '0');
    }
    *out = v;
    return true;
}

// Parse ISO 8601 date/time or relative duration into Unix epoch seconds.
static bool parse_time_spec(const char *spec, int64_t *out_epoch) {
    if (spec == nullptr || *spec == '\0') {
        return false;
    }

    // Unix epoch format: @<unsigned-seconds> (digits only; rejects @+1, @++1, @-1, overflow)
    if (spec[0] == '@') {
        uint64_t uval = 0;
        if (!parse_u64_strict(spec + 1, &uval) || uval > (uint64_t)INT64_MAX) {
            return false;
        }
        *out_epoch = (int64_t)uval;
        return true;
    }

    // ISO date: YYYY-MM-DD[T| HH:MM[:SS][Z|[+-]HH:MM]]
    size_t len = strlen(spec);
    if (len >= 10 && spec[4] == '-' && spec[7] == '-') {
        int year = 0, mon = 0, day = 0;
        if (parse_digits_n(spec, 4, &year) && parse_digits_n(spec + 5, 2, &mon) &&
            parse_digits_n(spec + 8, 2, &day) && mon >= 1 && mon <= 12 && day >= 1 && day <= 31) {
            int hour = 0, min = 0, sec = 0;
            bool is_utc = false;
            int tz_offset_sec = 0;
            size_t pos = 10;

            if (pos < len) {
                if (spec[pos] != 'T' && spec[pos] != 't' && spec[pos] != ' ') {
                    return false;
                }
                pos++;
                if (pos + 5 > len || spec[pos + 2] != ':') {
                    return false;
                }
                if (!parse_digits_n(spec + pos, 2, &hour) ||
                    !parse_digits_n(spec + pos + 3, 2, &min)) {
                    return false;
                }
                pos += 5;
                if (pos < len && spec[pos] == ':') {
                    pos++;
                    if (pos + 2 > len || !parse_digits_n(spec + pos, 2, &sec)) {
                        return false;
                    }
                    pos += 2;
                    // Optional fractional seconds (.123456)
                    if (pos < len && spec[pos] == '.') {
                        pos++;
                        while (pos < len && isdigit((unsigned char)spec[pos])) {
                            pos++;
                        }
                    }
                }
                if (pos < len) {
                    if ((spec[pos] == 'Z' || spec[pos] == 'z') && pos + 1 == len) {
                        is_utc = true;
                        pos++;
                    } else if (spec[pos] == '+' || spec[pos] == '-') {
                        int sign = (spec[pos] == '+') ? 1 : -1;
                        pos++;
                        int tzh = 0, tzm = 0;
                        if (pos + 5 == len && spec[pos + 2] == ':' &&
                            parse_digits_n(spec + pos, 2, &tzh) &&
                            parse_digits_n(spec + pos + 3, 2, &tzm)) {
                            tz_offset_sec = sign * (tzh * 3600 + tzm * 60);
                            is_utc = true;
                            pos += 5;
                        } else if (pos + 4 == len && parse_digits_n(spec + pos, 2, &tzh) &&
                                   parse_digits_n(spec + pos + 2, 2, &tzm)) {
                            tz_offset_sec = sign * (tzh * 3600 + tzm * 60);
                            is_utc = true;
                            pos += 4;
                        } else {
                            return false;
                        }
                    } else {
                        return false;
                    }
                }
            }

            if (hour < 0 || hour > 23 || min < 0 || min > 59 || sec < 0 || sec > 60) {
                return false;
            }
            struct tm tm_val = {0};
            tm_val.tm_year = year - 1900;
            tm_val.tm_mon = mon - 1;
            tm_val.tm_mday = day;
            tm_val.tm_hour = hour;
            tm_val.tm_min = min;
            tm_val.tm_sec = sec;
            tm_val.tm_isdst = -1;

            time_t t = is_utc ? timegm(&tm_val) : mktime(&tm_val);
            if (t == (time_t)-1) {
                return false;
            }
            *out_epoch = (int64_t)t - (int64_t)tz_offset_sec;
            return true;
        }
    }

    // Relative duration (e.g. "10min", "1.5h", "2h", "3d", "1w", "1mo", "1y", "30s", "1h30m")
    constexpr int64_t CFD_MAX_DURATION_SEC = INT64_MAX / 1000000000LL;
    const char *p = spec;
    int64_t total_sec = 0;
    bool parsed_any = false;
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t') {
            p++;
        }
        if (*p == '\0') {
            break;
        }
        if (!isdigit((unsigned char)*p)) {
            return false;
        }
        uint64_t val = 0;
        while (isdigit((unsigned char)*p)) {
            uint64_t tmp = 0;
            if (ckd_mul(&tmp, val, (uint64_t)10) || ckd_add(&val, tmp, (uint64_t)(*p - '0'))) {
                return false;
            }
            p++;
        }
        uint64_t frac_num = 0;
        uint64_t frac_den = 1;
        if (*p == '.') {
            p++;
            if (!isdigit((unsigned char)*p)) {
                return false;
            }
            while (isdigit((unsigned char)*p)) {
                if (frac_den < 1000000000ULL) {
                    frac_num = frac_num * 10ULL + (uint64_t)(*p - '0');
                    frac_den *= 10ULL;
                }
                p++;
            }
        }
        while (*p == ' ' || *p == '\t') {
            p++;
        }
        const char *ustart = p;
        while (isalpha((unsigned char)*p)) {
            p++;
        }
        size_t ulen = (size_t)(p - ustart);
        if (ulen == 0 || ulen >= 16) {
            return false;
        }
        char unit[16];
        for (size_t i = 0; i < ulen; ++i) {
            unit[i] = (char)cfd_ascii_tolower((unsigned char)ustart[i]);
        }
        unit[ulen] = '\0';

        uint64_t mult = 0;
        bool is_ms = false;
        if (strcmp(unit, "ms") == 0 || strcmp(unit, "msec") == 0 || strcmp(unit, "msecs") == 0 ||
            strcmp(unit, "millisecond") == 0 || strcmp(unit, "milliseconds") == 0) {
            is_ms = true;
        } else if (strcmp(unit, "s") == 0 || strcmp(unit, "sec") == 0 ||
                   strcmp(unit, "secs") == 0 || strcmp(unit, "second") == 0 ||
                   strcmp(unit, "seconds") == 0) {
            mult = 1;
        } else if (strcmp(unit, "m") == 0 || strcmp(unit, "min") == 0 ||
                   strcmp(unit, "mins") == 0 || strcmp(unit, "minute") == 0 ||
                   strcmp(unit, "minutes") == 0) {
            mult = 60;
        } else if (strcmp(unit, "h") == 0 || strcmp(unit, "hr") == 0 || strcmp(unit, "hrs") == 0 ||
                   strcmp(unit, "hour") == 0 || strcmp(unit, "hours") == 0) {
            mult = 3600;
        } else if (strcmp(unit, "d") == 0 || strcmp(unit, "day") == 0 || strcmp(unit, "days") == 0) {
            mult = 86400;
        } else if (strcmp(unit, "w") == 0 || strcmp(unit, "wk") == 0 || strcmp(unit, "wks") == 0 ||
                   strcmp(unit, "week") == 0 || strcmp(unit, "weeks") == 0) {
            mult = 7ULL * 86400ULL;
        } else if (strcmp(unit, "mo") == 0 || strcmp(unit, "mon") == 0 ||
                   strcmp(unit, "month") == 0 || strcmp(unit, "months") == 0) {
            mult = 30ULL * 86400ULL;
        } else if (strcmp(unit, "y") == 0 || strcmp(unit, "yr") == 0 || strcmp(unit, "yrs") == 0 ||
                   strcmp(unit, "year") == 0 || strcmp(unit, "years") == 0) {
            mult = 365ULL * 86400ULL;
        } else {
            return false;
        }

        uint64_t part = is_ms ? (val / 1000ULL) : 0;
        if (!is_ms) {
            if (ckd_mul(&part, val, mult)) {
                return false;
            }
            if (frac_den > 1) {
                uint64_t fpart = (frac_num * mult) / frac_den;
                if (ckd_add(&part, part, fpart)) {
                    return false;
                }
            }
        }
        if (part > (uint64_t)CFD_MAX_DURATION_SEC ||
            ckd_add(&total_sec, total_sec, (int64_t)part) || total_sec > CFD_MAX_DURATION_SEC) {
            return false;
        }
        parsed_any = true;
    }

    if (!parsed_any) {
        return false;
    }
    time_t now = time(nullptr);
    *out_epoch = (int64_t)now - total_sec;
    return true;
}

static bool parse_owner_spec(const char *spec, cfd_owner_filter_t *out, char *err_buf,
                             size_t err_cap) {
    if (spec == nullptr) {
        set_err(err_buf, err_cap, "null --owner specification");
        return false;
    }
    *out = (cfd_owner_filter_t){0};
    if (*spec == '\0') {
        // Empty owner specification is a valid no-op (matches all)
        return true;
    }

    const char *colon = strchr(spec, ':');
    if (colon != nullptr && strchr(colon + 1, ':') != nullptr) {
        set_err(err_buf, err_cap, "more than one ':' present in --owner specification '%s'", spec);
        return false;
    }

    const char *user_str = spec;
    size_t user_len = colon ? (size_t)(colon - spec) : strlen(spec);
    const char *group_str = colon ? (colon + 1) : nullptr;
    size_t group_len = group_str ? strlen(group_str) : 0;

    // ":" (both empty) is a valid no-op (matches all)
    if (user_len == 0 && group_len == 0) {
        return true;
    }

    if (user_len > 0) {
        if (user_str[0] == '!') {
            out->negate_uid = true;
            user_str++;
            user_len--;
            if (user_len == 0) {
                set_err(err_buf, err_cap, "missing user name after '!' in --owner");
                return false;
            }
        }
        if (user_len >= 256) {
            set_err(err_buf, err_cap, "user name too long in --owner");
            return false;
        }
        char ubuf[256];
        memcpy(ubuf, user_str, user_len);
        ubuf[user_len] = '\0';

        uint32_t uid_num = 0;
        if (parse_u32_strict(ubuf, &uid_num)) {
            out->has_uid = true;
            out->uid = uid_num;
        } else {
            struct passwd *pw = getpwnam(ubuf);
            if (pw == nullptr) {
                set_err(err_buf, err_cap, "unknown user '%s' in --owner", ubuf);
                return false;
            }
            out->has_uid = true;
            out->uid = (uint32_t)pw->pw_uid;
        }
    }

    if (group_len > 0) {
        if (group_str[0] == '!') {
            out->negate_gid = true;
            group_str++;
            group_len--;
            if (group_len == 0) {
                set_err(err_buf, err_cap, "missing group name after '!' in --owner");
                return false;
            }
        }
        if (group_len >= 256) {
            set_err(err_buf, err_cap, "group name too long in --owner");
            return false;
        }
        char gbuf[256];
        memcpy(gbuf, group_str, group_len);
        gbuf[group_len] = '\0';

        uint32_t gid_num = 0;
        if (parse_u32_strict(gbuf, &gid_num)) {
            out->has_gid = true;
            out->gid = gid_num;
        } else {
            struct group *gr = getgrnam(gbuf);
            if (gr == nullptr) {
                set_err(err_buf, err_cap, "unknown group '%s' in --owner", gbuf);
                return false;
            }
            out->has_gid = true;
            out->gid = (uint32_t)gr->gr_gid;
        }
    }
    return true;
}

static bool cli_tpl_has_placeholder(const char *tpl) {
    for (const char *p = tpl; *p != '\0'; ++p) {
        if (p[0] == '{') {
            if (p[1] == '{') {
                ++p;
                continue;
            }
            size_t tok_len = 0;
            if (p[1] == '}') {
                tok_len = 2;
            } else if ((p[1] == '/' || p[1] == '.') && p[2] == '}') {
                tok_len = 3;
            } else if (p[1] == '/' && (p[2] == '/' || p[2] == '.') && p[3] == '}') {
                tok_len = 4;
            }
            if (tok_len > 0) {
                if (p[tok_len] == '}') {
                    // Escaped closing brace e.g. `{.}}` -> literal `{.}`
                    p += tok_len;
                    continue;
                }
                return true;
            }
        } else if (p[0] == '}' && p[1] == '}') {
            ++p;
        }
    }
    return false;
}

static bool consume_exec_args(int argc, char **argv, int *idx, bool is_batch, cfd_config_t *cfg,
                              size_t *exec_cmds_cap, char *err_buf, size_t err_cap) {
    if (cfg->exec_mode && cfg->exec_batch != is_batch) {
        set_err(err_buf, err_cap,
                "cannot combine -x/--exec and -X/--exec-batch in the same command");
        return false;
    }
    const char **eargv = nullptr;
    size_t elen = 0, ecap = 0;

    int j = *idx + 1;
    while (j < argc) {
        if (strcmp(argv[j], ";") == 0) {
            break;
        }
        if (!push_cstr(&eargv, &elen, &ecap, argv[j])) {
            free(eargv);
            set_err(err_buf, err_cap, "out of memory");
            return false;
        }
        j++;
    }
    if (elen == 0) {
        free(eargv);
        set_err(err_buf, err_cap, "%s requires a command", is_batch ? "-X/--exec-batch" : "-x/--exec");
        return false;
    }

    if (is_batch) {
        if (cli_tpl_has_placeholder(eargv[0])) {
            free(eargv);
            set_err(err_buf, err_cap,
                    "First argument of --exec-batch must be a fixed executable, not a placeholder");
            return false;
        }
        size_t placeholder_args = 0;
        for (size_t k = 0; k < elen; ++k) {
            if (cli_tpl_has_placeholder(eargv[k])) {
                placeholder_args++;
            }
        }
        if (placeholder_args > 1) {
            free(eargv);
            set_err(err_buf, err_cap, "Only one placeholder allowed for batch commands");
            return false;
        }
    }

    if (cfg->num_exec_cmds >= *exec_cmds_cap) {
        size_t ncap = (*exec_cmds_cap == 0) ? 4 : (*exec_cmds_cap * 2);
        cfd_exec_cmd_t *ncmds =
            (cfd_exec_cmd_t *)realloc(cfg->exec_cmds, ncap * sizeof(cfd_exec_cmd_t));
        if (ncmds == nullptr) {
            free(eargv);
            set_err(err_buf, err_cap, "out of memory");
            return false;
        }
        cfg->exec_cmds = ncmds;
        *exec_cmds_cap = ncap;
    }

    cfg->exec_mode = true;
    cfg->exec_batch = is_batch;
    cfg->exec_cmds[cfg->num_exec_cmds++] = (cfd_exec_cmd_t){
        .argv = eargv,
        .argc = elen,
    };
    *idx = (j < argc) ? j : (argc - 1);
    return true;
}

static bool validate_exclude_glob(const char *val, char *err_buf, size_t err_cap) {
    const char *p = val;
    if (p[0] == '!') {
        p++;
    }
    return cfd_glob_validate(p, strlen(p), err_buf, err_cap);
}

int cfd_cli_parse(int argc, char **argv, cfd_config_t *cfg, char *err_buf, size_t err_cap) {
    if (cfg == nullptr) {
        set_err(err_buf, err_cap, "internal error: null config");
        return 2;
    }
    *cfg = (cfd_config_t){0};
    cfg->require_git = true;
    cfg->pat_mode = CFD_PAT_MODE_REGEX;
    cfg->case_mode = CFD_CASE_SMART;
    cfg->strip_cwd_prefix = CFD_TRI_AUTO;
    cfg->color = CFD_TRI_AUTO;
    cfg->hyperlink = CFD_TRI_NEVER;

    size_t paths_cap = 0;
    size_t exts_cap = 0;
    size_t excludes_cap = 0;
    size_t ignore_files_cap = 0;
    size_t ignore_contain_cap = 0;
    size_t size_cap = 0;
    size_t exec_cmds_cap = 0;

    // Match fd/clap precedence: explicit --no-hidden / --ignore override -u regardless of order
    int hidden_explicit = 0;    // 0=unset, +1=--hidden/-H, -1=--no-hidden
    int no_ignore_explicit = 0; // 0=unset, +1=--no-ignore/-I, -1=--ignore
    bool unrestricted = false;

    // Conflict tracking flags
    bool saw_exact_depth = false;
    bool saw_max_depth = false;
    bool saw_min_depth = false;
    bool saw_exact = false;
    bool saw_glob = false;
    bool saw_fixed = false;
    bool saw_max_results_flag = false;
    bool saw_one_result = false;
    bool saw_batch_size = false;
    bool saw_search_path = false;

    int err_rc = 2;

    const char **and_patterns = nullptr;
    size_t and_len = 0, and_cap = 0;

    const char **positionals = nullptr;
    size_t pos_len = 0, pos_cap = 0;

    bool end_of_opts = false;

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];

        if (end_of_opts || arg[0] != '-' || arg[1] == '\0') {
            if (!push_cstr(&positionals, &pos_len, &pos_cap, arg)) {
                set_err(err_buf, err_cap, "out of memory");
                goto fail;
            }
            continue;
        }

        if (arg[1] == '-') {
            if (arg[2] == '\0') {
                end_of_opts = true;
                continue;
            }
            const char *opt = arg + 2;
            const char *eq = strchr(opt, '=');
            size_t opt_len = eq ? (size_t)(eq - opt) : strlen(opt);
            const char *eq_val = eq ? (eq + 1) : nullptr;

#define OPT_IS(lit) (opt_len == (sizeof(lit) - 1) && memcmp(opt, (lit), opt_len) == 0)
#define REQUIRE_VAL(name_str)                                                                      \
    const char *val = eq_val;                                                                      \
    if (val == nullptr) {                                                                          \
        if (i + 1 >= argc) {                                                                       \
            set_err(err_buf, err_cap, "option '--%s' requires a value", (name_str));               \
            goto fail;                                                                             \
        }                                                                                          \
        val = argv[++i];                                                                           \
    }
#define REQUIRE_VAL_NO_FLAG(name_str)                                                              \
    const char *val = eq_val;                                                                      \
    if (val == nullptr) {                                                                          \
        if (i + 1 >= argc || (argv[i + 1][0] == '-' && argv[i + 1][1] != '\0')) {                  \
            set_err(err_buf, err_cap, "a value is required for '--%s' but none was supplied",      \
                    (name_str));                                                                   \
            goto fail;                                                                             \
        }                                                                                          \
        val = argv[++i];                                                                           \
    }
#define NO_VAL_ALLOWED(name_str)                                                                   \
    if (eq_val != nullptr) {                                                                       \
        set_err(err_buf, err_cap, "option '--%s' does not take a value", (name_str));              \
        goto fail;                                                                                 \
    }
#define PARSE_BOOL(name_str, bvar)                                                                 \
    bool bvar = true;                                                                              \
    if (!parse_bool_eq(eq_val, &bvar)) {                                                           \
        set_err(err_buf, err_cap, "invalid boolean value '%s' for '--%s'", eq_val, (name_str));    \
        goto fail;                                                                                 \
    }

            if (OPT_IS("help")) {
                NO_VAL_ALLOWED("help");
                cfg->show_help = true;
                goto done_early;
            } else if (OPT_IS("version")) {
                NO_VAL_ALLOWED("version");
                cfg->show_version = true;
                goto done_early;
            } else if (OPT_IS("extension")) {
                REQUIRE_VAL_NO_FLAG("extension");
                if (!push_cstr(&cfg->exts, &cfg->num_exts, &exts_cap, val)) {
                    set_err(err_buf, err_cap, "out of memory");
                    goto fail;
                }
            } else if (OPT_IS("type")) {
                REQUIRE_VAL_NO_FLAG("type");
                if (!parse_type_flag(val, &cfg->type_mask)) {
                    set_err(err_buf, err_cap, "invalid file type '%s'", val);
                    goto fail;
                }
            } else if (OPT_IS("max-depth") || OPT_IS("maxdepth")) {
                REQUIRE_VAL_NO_FLAG("max-depth");
                uint32_t d = 0;
                if (!parse_u32_strict(val, &d)) {
                    set_err(err_buf, err_cap, "invalid --max-depth value '%s'", val);
                    goto fail;
                }
                cfg->max_depth = d;
                cfg->has_max_depth = true;
                saw_max_depth = true;
            } else if (OPT_IS("min-depth") || OPT_IS("mindepth")) {
                REQUIRE_VAL_NO_FLAG("min-depth");
                uint32_t d = 0;
                if (!parse_u32_strict(val, &d)) {
                    set_err(err_buf, err_cap, "invalid --min-depth value '%s'", val);
                    goto fail;
                }
                cfg->min_depth = d;
                saw_min_depth = true;
            } else if (OPT_IS("exact-depth")) {
                REQUIRE_VAL_NO_FLAG("exact-depth");
                uint32_t d = 0;
                if (!parse_u32_strict(val, &d)) {
                    set_err(err_buf, err_cap, "invalid --exact-depth value '%s'", val);
                    goto fail;
                }
                cfg->min_depth = d;
                cfg->max_depth = d;
                cfg->has_max_depth = true;
                saw_exact_depth = true;
            } else if (OPT_IS("hidden")) {
                PARSE_BOOL("hidden", bval);
                hidden_explicit = bval ? 1 : -1;
            } else if (OPT_IS("no-hidden")) {
                PARSE_BOOL("no-hidden", bval);
                hidden_explicit = bval ? -1 : 1;
            } else if (OPT_IS("no-ignore")) {
                PARSE_BOOL("no-ignore", bval);
                no_ignore_explicit = bval ? 1 : -1;
            } else if (OPT_IS("ignore")) {
                PARSE_BOOL("ignore", bval);
                no_ignore_explicit = bval ? -1 : 1;
            } else if (OPT_IS("no-ignore-vcs")) {
                PARSE_BOOL("no-ignore-vcs", bval);
                cfg->no_ignore_vcs = bval;
            } else if (OPT_IS("ignore-vcs")) {
                PARSE_BOOL("ignore-vcs", bval);
                cfg->no_ignore_vcs = !bval;
            } else if (OPT_IS("no-ignore-parent")) {
                PARSE_BOOL("no-ignore-parent", bval);
                cfg->no_ignore_parent = bval;
            } else if (OPT_IS("ignore-parent")) {
                PARSE_BOOL("ignore-parent", bval);
                cfg->no_ignore_parent = !bval;
            } else if (OPT_IS("no-global-ignore-file")) {
                PARSE_BOOL("no-global-ignore-file", bval);
                cfg->no_global_ignore_file = bval;
            } else if (OPT_IS("global-ignore-file")) {
                PARSE_BOOL("global-ignore-file", bval);
                cfg->no_global_ignore_file = !bval;
            } else if (OPT_IS("no-require-git")) {
                PARSE_BOOL("no-require-git", bval);
                cfg->require_git = !bval;
            } else if (OPT_IS("require-git")) {
                PARSE_BOOL("require-git", bval);
                cfg->require_git = bval;
            } else if (OPT_IS("ignore-file")) {
                REQUIRE_VAL_NO_FLAG("ignore-file");
                if (!push_cstr(&cfg->ignore_files, &cfg->num_ignore_files, &ignore_files_cap,
                               val)) {
                    set_err(err_buf, err_cap, "out of memory");
                    goto fail;
                }
            } else if (OPT_IS("ignore-contain")) {
                REQUIRE_VAL_NO_FLAG("ignore-contain");
                if (!push_cstr(&cfg->ignore_contain, &cfg->num_ignore_contain, &ignore_contain_cap,
                               val)) {
                    set_err(err_buf, err_cap, "out of memory");
                    goto fail;
                }
            } else if (OPT_IS("unrestricted")) {
                PARSE_BOOL("unrestricted", bval);
                unrestricted = bval;
            } else if (OPT_IS("follow")) {
                PARSE_BOOL("follow", bval);
                cfg->follow_symlinks = bval;
            } else if (OPT_IS("no-follow")) {
                PARSE_BOOL("no-follow", bval);
                cfg->follow_symlinks = !bval;
            } else if (OPT_IS("exclude")) {
                REQUIRE_VAL_NO_FLAG("exclude");
                if (!validate_exclude_glob(val, err_buf, err_cap)) {
                    goto fail;
                }
                if (!push_cstr(&cfg->excludes, &cfg->num_excludes, &excludes_cap, val)) {
                    set_err(err_buf, err_cap, "out of memory");
                    goto fail;
                }
            } else if (OPT_IS("base-directory")) {
                REQUIRE_VAL_NO_FLAG("base-directory");
                cfg->base_dir = val;
            } else if (OPT_IS("search-path")) {
                REQUIRE_VAL("search-path");
                if (!push_cstr(&cfg->paths, &cfg->num_paths, &paths_cap, val)) {
                    set_err(err_buf, err_cap, "out of memory");
                    goto fail;
                }
                cfg->explicit_paths = true;
                saw_search_path = true;
            } else if (OPT_IS("tracked")) {
                PARSE_BOOL("tracked", bval);
                cfg->tracked = bval;
            } else if (OPT_IS("and")) {
                REQUIRE_VAL("and");
                if (!push_cstr(&and_patterns, &and_len, &and_cap, val)) {
                    set_err(err_buf, err_cap, "out of memory");
                    goto fail;
                }
            } else if (OPT_IS("size")) {
                REQUIRE_VAL("size");
                cfd_size_filter_t sf = {0};
                if (!parse_size_spec(val, &sf)) {
                    set_err(err_buf, err_cap, "invalid value '%s' for '--size'", val);
                    goto fail;
                }
                if (!push_size_filter(&cfg->size_filters, &cfg->num_size_filters, &size_cap, sf)) {
                    set_err(err_buf, err_cap, "out of memory");
                    goto fail;
                }
            } else if (OPT_IS("changed-within") || OPT_IS("change-newer-than") || OPT_IS("newer") ||
                       OPT_IS("changed-after")) {
                REQUIRE_VAL("changed-within");
                int64_t ts = 0;
                if (!parse_time_spec(val, &ts)) {
                    set_err(err_buf, err_cap, "'%s' is not a valid date or duration", val);
                    err_rc = 1;
                    goto fail;
                }
                cfg->has_changed_within = true;
                cfg->changed_within_sec = ts;
            } else if (OPT_IS("changed-before") || OPT_IS("change-older-than") || OPT_IS("older")) {
                REQUIRE_VAL("changed-before");
                int64_t ts = 0;
                if (!parse_time_spec(val, &ts)) {
                    set_err(err_buf, err_cap, "'%s' is not a valid date or duration", val);
                    err_rc = 1;
                    goto fail;
                }
                cfg->has_changed_before = true;
                cfg->changed_before_sec = ts;
            } else if (OPT_IS("owner")) {
                REQUIRE_VAL_NO_FLAG("owner");
                if (!parse_owner_spec(val, &cfg->owner, err_buf, err_cap)) {
                    goto fail;
                }
                cfg->has_owner = (cfg->owner.has_uid || cfg->owner.has_gid);
            } else if (OPT_IS("exec")) {
                NO_VAL_ALLOWED("exec");
                if (!consume_exec_args(argc, argv, &i, false, cfg, &exec_cmds_cap, err_buf,
                                       err_cap)) {
                    goto fail;
                }
            } else if (OPT_IS("exec-batch")) {
                NO_VAL_ALLOWED("exec-batch");
                if (!consume_exec_args(argc, argv, &i, true, cfg, &exec_cmds_cap, err_buf,
                                       err_cap)) {
                    goto fail;
                }
            } else if (OPT_IS("batch-size")) {
                REQUIRE_VAL_NO_FLAG("batch-size");
                uint32_t bs = 0;
                if (!parse_u32_strict(val, &bs)) {
                    set_err(err_buf, err_cap, "invalid --batch-size value '%s'", val);
                    goto fail;
                }
                cfg->batch_size = bs;
                saw_batch_size = true;
            } else if (OPT_IS("max-buffer-time")) {
                REQUIRE_VAL_NO_FLAG("max-buffer-time");
                uint64_t ms = 0;
                if (!parse_u64_strict(val, &ms)) {
                    set_err(err_buf, err_cap, "invalid --max-buffer-time value '%s'", val);
                    goto fail;
                }
            } else if (OPT_IS("threads")) {
                REQUIRE_VAL_NO_FLAG("threads");
                uint32_t t = 0;
                if (!parse_u32_strict(val, &t) || t == 0 || t > 1024) {
                    set_err(err_buf, err_cap, "invalid --threads value '%s'", val);
                    goto fail;
                }
                cfg->threads = t;
            } else if (OPT_IS("list-details")) {
                PARSE_BOOL("list-details", bval);
                cfg->list_details = bval;
            } else if (OPT_IS("max-results")) {
                REQUIRE_VAL_NO_FLAG("max-results");
                uint64_t mr = 0;
                if (!parse_u64_strict(val, &mr)) {
                    set_err(err_buf, err_cap, "invalid --max-results value '%s'", val);
                    goto fail;
                }
                cfg->max_results = mr;
                saw_max_results_flag = true;
            } else if (OPT_IS("prune")) {
                PARSE_BOOL("prune", bval);
                cfg->prune = bval;
            } else if (OPT_IS("one-file-system")) {
                PARSE_BOOL("one-file-system", bval);
                cfg->one_file_system = bval;
            } else if (OPT_IS("fixed-strings") || OPT_IS("literal")) {
                PARSE_BOOL("fixed-strings", bval);
                if (bval) {
                    cfg->pat_mode = CFD_PAT_MODE_FIXED;
                    saw_fixed = true;
                } else {
                    if (cfg->pat_mode == CFD_PAT_MODE_FIXED) {
                        cfg->pat_mode = CFD_PAT_MODE_REGEX;
                    }
                    saw_fixed = false;
                }
            } else if (OPT_IS("glob")) {
                PARSE_BOOL("glob", bval);
                if (bval) {
                    cfg->pat_mode = CFD_PAT_MODE_GLOB;
                    saw_glob = true;
                } else {
                    if (cfg->pat_mode == CFD_PAT_MODE_GLOB) {
                        cfg->pat_mode = CFD_PAT_MODE_REGEX;
                    }
                    saw_glob = false;
                }
            } else if (OPT_IS("exact")) {
                PARSE_BOOL("exact", bval);
                if (bval) {
                    cfg->pat_mode = CFD_PAT_MODE_EXACT;
                    saw_exact = true;
                } else {
                    if (cfg->pat_mode == CFD_PAT_MODE_EXACT) {
                        cfg->pat_mode = CFD_PAT_MODE_REGEX;
                    }
                    saw_exact = false;
                }
            } else if (OPT_IS("regex")) {
                PARSE_BOOL("regex", bval);
                if (bval) {
                    cfg->pat_mode = CFD_PAT_MODE_REGEX;
                }
            } else if (OPT_IS("full-path")) {
                PARSE_BOOL("full-path", bval);
                cfg->full_path = bval;
            } else if (OPT_IS("ignore-case")) {
                PARSE_BOOL("ignore-case", bval);
                if (bval) {
                    cfg->case_mode = CFD_CASE_INSENSITIVE;
                } else if (cfg->case_mode == CFD_CASE_INSENSITIVE) {
                    cfg->case_mode = CFD_CASE_SMART;
                }
            } else if (OPT_IS("case-sensitive")) {
                PARSE_BOOL("case-sensitive", bval);
                if (bval) {
                    cfg->case_mode = CFD_CASE_SENSITIVE;
                } else if (cfg->case_mode == CFD_CASE_SENSITIVE) {
                    cfg->case_mode = CFD_CASE_SMART;
                }
            } else if (OPT_IS("print0")) {
                PARSE_BOOL("print0", bval);
                cfg->print0 = bval;
            } else if (OPT_IS("absolute-path")) {
                PARSE_BOOL("absolute-path", bval);
                cfg->absolute_path = bval;
            } else if (OPT_IS("relative-path")) {
                PARSE_BOOL("relative-path", bval);
                cfg->absolute_path = !bval;
            } else if (OPT_IS("path-separator")) {
                REQUIRE_VAL("path-separator");
                cfg->path_sep = val;
            } else if (OPT_IS("format")) {
                REQUIRE_VAL("format");
                cfg->format_tpl = val;
            } else if (OPT_IS("strip-cwd-prefix")) {
                if (eq_val == nullptr) {
                    cfg->strip_cwd_prefix = CFD_TRI_ALWAYS;
                } else if (!parse_tristate(eq_val, &cfg->strip_cwd_prefix)) {
                    set_err(err_buf, err_cap, "invalid --strip-cwd-prefix value '%s'", eq_val);
                    goto fail;
                }
            } else if (OPT_IS("color") || OPT_IS("colour")) {
                REQUIRE_VAL_NO_FLAG("color");
                if (!parse_tristate(val, &cfg->color)) {
                    set_err(err_buf, err_cap, "invalid --color value '%s'", val);
                    goto fail;
                }
            } else if (OPT_IS("hyperlink") || OPT_IS("hyper")) {
                if (eq_val == nullptr) {
                    cfg->hyperlink = CFD_TRI_AUTO;
                } else if (!parse_tristate(eq_val, &cfg->hyperlink)) {
                    set_err(err_buf, err_cap, "invalid --hyperlink value '%s'", eq_val);
                    goto fail;
                }
            } else if (OPT_IS("quiet") || OPT_IS("has-results")) {
                PARSE_BOOL("quiet", bval);
                cfg->quiet = bval;
            } else if (OPT_IS("show-errors")) {
                PARSE_BOOL("show-errors", bval);
                cfg->show_errors = bval;
            } else {
                set_err(err_buf, err_cap, "unknown option '--%.*s'", (int)opt_len, opt);
                goto fail;
            }

#undef OPT_IS
#undef REQUIRE_VAL
#undef REQUIRE_VAL_NO_FLAG
#undef NO_VAL_ALLOWED
#undef PARSE_BOOL
            continue;
        }

        // Short flags (supports clustering like -HI, -uL, -d2, -ejpg, -tf, -S+1M)
        for (size_t k = 1; arg[k] != '\0'; ++k) {
            char ch = arg[k];
            const char *rest = (arg[k + 1] != '\0') ? (arg + k + 1) : nullptr;

#define SHORT_REQUIRE_VAL(flag_ch)                                                                 \
    const char *val = rest;                                                                        \
    if (val == nullptr) {                                                                          \
        if (i + 1 >= argc) {                                                                       \
            set_err(err_buf, err_cap, "option '-%c' requires a value", (flag_ch));                 \
            goto fail;                                                                             \
        }                                                                                          \
        val = argv[++i];                                                                           \
    }
#define SHORT_REQUIRE_VAL_NO_FLAG(flag_ch)                                                         \
    const char *val = rest;                                                                        \
    if (val == nullptr) {                                                                          \
        if (i + 1 >= argc || (argv[i + 1][0] == '-' && argv[i + 1][1] != '\0')) {                  \
            set_err(err_buf, err_cap, "a value is required for '-%c' but none was supplied",       \
                    (flag_ch));                                                                    \
            goto fail;                                                                             \
        }                                                                                          \
        val = argv[++i];                                                                           \
    }

            switch (ch) {
            case 'h':
                cfg->show_help = true;
                goto done_early;
            case 'V':
                cfg->show_version = true;
                goto done_early;
            case 'H':
                hidden_explicit = 1;
                break;
            case 'I':
                no_ignore_explicit = 1;
                break;
            case 'u':
                unrestricted = true;
                break;
            case 'L':
                cfg->follow_symlinks = true;
                break;
            case 'F':
                cfg->pat_mode = CFD_PAT_MODE_FIXED;
                saw_fixed = true;
                break;
            case 'g':
                cfg->pat_mode = CFD_PAT_MODE_GLOB;
                saw_glob = true;
                break;
            case 'p':
                cfg->full_path = true;
                break;
            case 'i':
                cfg->case_mode = CFD_CASE_INSENSITIVE;
                break;
            case 's':
                cfg->case_mode = CFD_CASE_SENSITIVE;
                break;
            case '0':
                cfg->print0 = true;
                break;
            case 'a':
                cfg->absolute_path = true;
                break;
            case 'l':
                cfg->list_details = true;
                break;
            case 'q':
                cfg->quiet = true;
                break;
            case '1':
                cfg->max_results = 1;
                saw_one_result = true;
                break;
            case 'e': {
                SHORT_REQUIRE_VAL_NO_FLAG('e');
                if (!push_cstr(&cfg->exts, &cfg->num_exts, &exts_cap, val)) {
                    set_err(err_buf, err_cap, "out of memory");
                    goto fail;
                }
                goto end_short_cluster;
            }
            case 't': {
                SHORT_REQUIRE_VAL_NO_FLAG('t');
                if (!parse_type_flag(val, &cfg->type_mask)) {
                    set_err(err_buf, err_cap, "invalid file type '%s'", val);
                    goto fail;
                }
                goto end_short_cluster;
            }
            case 'd': {
                SHORT_REQUIRE_VAL_NO_FLAG('d');
                uint32_t d = 0;
                if (!parse_u32_strict(val, &d)) {
                    set_err(err_buf, err_cap, "invalid -d/--max-depth value '%s'", val);
                    goto fail;
                }
                cfg->max_depth = d;
                cfg->has_max_depth = true;
                saw_max_depth = true;
                goto end_short_cluster;
            }
            case 'E': {
                SHORT_REQUIRE_VAL_NO_FLAG('E');
                if (!validate_exclude_glob(val, err_buf, err_cap)) {
                    goto fail;
                }
                if (!push_cstr(&cfg->excludes, &cfg->num_excludes, &excludes_cap, val)) {
                    set_err(err_buf, err_cap, "out of memory");
                    goto fail;
                }
                goto end_short_cluster;
            }
            case 'C': {
                SHORT_REQUIRE_VAL_NO_FLAG('C');
                cfg->base_dir = val;
                goto end_short_cluster;
            }
            case 'S': {
                SHORT_REQUIRE_VAL('S');
                cfd_size_filter_t sf = {0};
                if (!parse_size_spec(val, &sf)) {
                    set_err(err_buf, err_cap, "invalid value '%s' for '--size'", val);
                    goto fail;
                }
                if (!push_size_filter(&cfg->size_filters, &cfg->num_size_filters, &size_cap, sf)) {
                    set_err(err_buf, err_cap, "out of memory");
                    goto fail;
                }
                goto end_short_cluster;
            }
            case 'o': {
                SHORT_REQUIRE_VAL_NO_FLAG('o');
                if (!parse_owner_spec(val, &cfg->owner, err_buf, err_cap)) {
                    goto fail;
                }
                cfg->has_owner = (cfg->owner.has_uid || cfg->owner.has_gid);
                goto end_short_cluster;
            }
            case 'j': {
                SHORT_REQUIRE_VAL_NO_FLAG('j');
                uint32_t t = 0;
                if (!parse_u32_strict(val, &t) || t == 0 || t > 1024) {
                    set_err(err_buf, err_cap, "invalid -j/--threads value '%s'", val);
                    goto fail;
                }
                cfg->threads = t;
                goto end_short_cluster;
            }
            case 'c': {
                SHORT_REQUIRE_VAL_NO_FLAG('c');
                if (!parse_tristate(val, &cfg->color)) {
                    set_err(err_buf, err_cap, "invalid -c/--color value '%s'", val);
                    goto fail;
                }
                goto end_short_cluster;
            }
            case 'x': {
                if (rest != nullptr) {
                    set_err(err_buf, err_cap, "option '-x' cannot be followed by inline text");
                    goto fail;
                }
                if (!consume_exec_args(argc, argv, &i, false, cfg, &exec_cmds_cap, err_buf,
                                       err_cap)) {
                    goto fail;
                }
                goto end_short_cluster;
            }
            case 'X': {
                if (rest != nullptr) {
                    set_err(err_buf, err_cap, "option '-X' cannot be followed by inline text");
                    goto fail;
                }
                if (!consume_exec_args(argc, argv, &i, true, cfg, &exec_cmds_cap, err_buf,
                                       err_cap)) {
                    goto fail;
                }
                goto end_short_cluster;
            }
            default:
                set_err(err_buf, err_cap, "unknown option '-%c'", ch);
                goto fail;
            }
#undef SHORT_REQUIRE_VAL
#undef SHORT_REQUIRE_VAL_NO_FLAG
        }
    end_short_cluster:;
    }

    // Resolve final hidden / no_ignore flags (explicit flags override -u regardless of order)
    cfg->hidden = (hidden_explicit != 0) ? (hidden_explicit > 0) : unrestricted;
    cfg->no_ignore = (no_ignore_explicit != 0) ? (no_ignore_explicit > 0) : unrestricted;

    // Enforce CLI flag conflicts (all exit 2)
    if (saw_exact_depth && (saw_max_depth || saw_min_depth)) {
        set_err(err_buf, err_cap,
                "the argument '--exact-depth' cannot be used with '--max-depth' or '--min-depth'");
        goto fail;
    }
    if (saw_exact && (saw_glob || saw_fixed)) {
        set_err(err_buf, err_cap,
                "the argument '--exact' cannot be used with '--glob' or '--fixed-strings'");
        goto fail;
    }
    if (cfg->prune && (cfg->num_size_filters > 0 || saw_exact_depth)) {
        set_err(err_buf, err_cap,
                "the argument '--prune' cannot be used with '--size' or '--exact-depth'");
        goto fail;
    }
    if (cfg->list_details && cfg->exec_mode) {
        set_err(err_buf, err_cap,
                "the argument '--list-details' cannot be used with '--exec' or '--exec-batch'");
        goto fail;
    }
    if (cfg->quiet && saw_max_results_flag) {
        set_err(err_buf, err_cap,
                "the argument '--quiet' cannot be used with '--max-results'");
        goto fail;
    }
    if (cfg->exec_mode && (cfg->quiet || saw_one_result || saw_max_results_flag)) {
        set_err(err_buf, err_cap,
                "the argument '--exec' cannot be used with '--quiet' or '--max-results'");
        goto fail;
    }
    if (saw_batch_size && !(cfg->exec_mode && cfg->exec_batch)) {
        set_err(err_buf, err_cap, "the argument '--batch-size' requires '--exec-batch'");
        goto fail;
    }
    if (saw_search_path && pos_len > 1) {
        set_err(err_buf, err_cap,
                "the argument '--search-path' cannot be used with positional '[PATH]...'");
        goto fail;
    }

    // Assemble patterns: primary positional pattern (if any) followed by --and patterns
    size_t pat_cap = 0;
    if (pos_len >= 1) {
        if (!push_cstr(&cfg->patterns, &cfg->num_patterns, &pat_cap, positionals[0])) {
            set_err(err_buf, err_cap, "out of memory");
            goto fail;
        }
        for (size_t p = 1; p < pos_len; ++p) {
            if (!push_cstr(&cfg->paths, &cfg->num_paths, &paths_cap, positionals[p])) {
                set_err(err_buf, err_cap, "out of memory");
                goto fail;
            }
            cfg->explicit_paths = true;
        }
    }
    for (size_t a = 0; a < and_len; ++a) {
        if (!push_cstr(&cfg->patterns, &cfg->num_patterns, &pat_cap, and_patterns[a])) {
            set_err(err_buf, err_cap, "out of memory");
            goto fail;
        }
    }

    // Refuse unsupported regex lookarounds early with exit 2 (matches fd & bfd)
    if (cfg->pat_mode == CFD_PAT_MODE_REGEX) {
        for (size_t p = 0; p < cfg->num_patterns; ++p) {
            if (cfd_regex_has_lookaround(cfg->patterns[p], strlen(cfg->patterns[p]))) {
                set_err(err_buf, err_cap,
                        "regex: lookaround is not supported (use -g or -F for a literal)");
                goto fail;
            }
        }
    }

    // Default path is "." when none explicitly provided
    if (cfg->num_paths == 0) {
        if (!push_cstr(&cfg->paths, &cfg->num_paths, &paths_cap, ".")) {
            set_err(err_buf, err_cap, "out of memory");
            goto fail;
        }
        cfg->explicit_paths = false;
    }

    free(positionals);
    free(and_patterns);
    return 0;

done_early:
    free(positionals);
    free(and_patterns);
    return 0;

fail:
    free(positionals);
    free(and_patterns);
    cfd_config_destroy(cfg);
    return err_rc;
}

void cfd_config_destroy(cfd_config_t *cfg) {
    if (cfg == nullptr) {
        return;
    }
    free(cfg->patterns);
    free(cfg->paths);
    free(cfg->exts);
    free(cfg->excludes);
    free(cfg->ignore_files);
    free(cfg->ignore_contain);
    free(cfg->size_filters);
    if (cfg->exec_cmds != nullptr) {
        for (size_t i = 0; i < cfg->num_exec_cmds; ++i) {
            free(cfg->exec_cmds[i].argv);
        }
        free(cfg->exec_cmds);
    }
    if (cfg->owned_strings != nullptr) {
        for (size_t i = 0; i < cfg->num_owned_strings; ++i) {
            free(cfg->owned_strings[i]);
        }
        free(cfg->owned_strings);
    }
    *cfg = (cfd_config_t){0};
}

void cfd_print_version(void) {
    printf("cfd %s\n", CFD_VERSION);
}

void cfd_print_help(void) {
    fputs("cfd " CFD_VERSION " - high-speed C23 file finder\n\n"
          "USAGE:\n"
          "    cfd [OPTIONS] [PATTERN] [PATH...]\n\n"
          "ARGS:\n"
          "    [PATTERN]          Search pattern (regex by default)\n"
          "    [PATH...]          Root directories for the filesystem search (default: '.')\n\n"
          "OPTIONS:\n"
          "    -H, --hidden                   Search hidden files and directories\n"
          "    -I, --no-ignore                Do not respect .(git|fd)ignore files\n"
          "        --no-ignore-vcs            Do not respect .gitignore files\n"
          "        --no-ignore-parent         Do not respect ignore files in parent directories\n"
          "        --no-require-git           Do not require a git repo to respect .gitignore\n"
          "        --ignore-file <path>       Add custom ignore file\n"
          "        --ignore-contain <name>    Ignore directories containing <name>\n"
          "    -u, --unrestricted             Unrestricted search (alias for -HI)\n"
          "    -s, --case-sensitive           Case-sensitive search\n"
          "    -i, --ignore-case              Case-insensitive search\n"
          "    -g, --glob                     Glob-based search\n"
          "    -F, --fixed-strings            Treat pattern as a literal string\n"
          "        --exact                    Exact full name match\n"
          "        --regex                    Regular-expression search (default)\n"
          "        --and <pattern>            Add additional required pattern\n"
          "    -p, --full-path                Search full path instead of filename\n"
          "    -a, --absolute-path            Show absolute instead of relative paths\n"
          "    -l, --list-details             Use a detailed listing format\n"
          "    -L, --follow                   Follow symbolic links\n"
          "    -d, --max-depth <depth>        Set maximum search depth\n"
          "        --min-depth <depth>        Only show entries at least <depth> deep\n"
          "        --exact-depth <depth>      Only show entries at exact <depth>\n"
          "        --prune                    Do not traverse into matching directories\n"
          "        --one-file-system          Do not cross filesystem boundaries\n"
          "        --tracked                  Search only git-tracked files via .git/index\n"
          "    -t, --type <filetype>          Filter by type: f, d, l, x, e, s, p, b, c\n"
          "    -e, --extension <ext>          Filter by file extension\n"
          "    -E, --exclude <pattern>        Exclude entries matching glob pattern\n"
          "    -S, --size <size>              Limit results based on file size (+|-N[bkmgt][i])\n"
          "        --changed-within <date>    Filter by modification time (newer than)\n"
          "        --changed-before <date>    Filter by modification time (older than)\n"
          "    -o, --owner <[!]user[:group]>  Filter by owning user and/or group\n"
          "    -C, --base-directory <dir>     Change working directory before searching\n"
          "        --search-path <path>       Specify search root path\n"
          "    -x, --exec <cmd...> ;          Execute a command for each search result\n"
          "    -X, --exec-batch <cmd...> ;    Execute a command with all search results at once\n"
          "        --batch-size <size>        Max arguments per --exec-batch invocation\n"
          "    -j, --threads <num>            Set number of threads\n"
          "    -1                             Limit search to a single result\n"
          "        --max-results <count>      Limit number of search results\n"
          "    -0, --print0                   Separate results by NUL character\n"
          "    -c, --color <when>             Colorize output: auto, always, never\n"
          "        --hyperlink[=<when>]       Add terminal hyperlinks: auto, always, never\n"
          "        --strip-cwd-prefix[=<w>]   Strip './' prefix: auto, always, never\n"
          "        --path-separator <sep>     Set path separator for output\n"
          "        --format <fmt>             Format output using template\n"
          "    -q, --quiet                    Print nothing; exit 0 if match found, else 1\n"
          "        --show-errors              Show filesystem errors\n"
          "    -h, --help                     Print help\n"
          "    -V, --version                  Print version\n",
          stdout);
}
