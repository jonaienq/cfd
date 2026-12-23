#pragma once

#include "common.h"
#include "matcher.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef enum : uint8_t {
    CFD_TRI_AUTO = 0,
    CFD_TRI_ALWAYS = 1,
    CFD_TRI_NEVER = 2,
} cfd_tristate_t;

typedef enum : uint8_t {
    CFD_SIZE_EQ = 0,
    CFD_SIZE_GT = 1,
    CFD_SIZE_LT = 2,
} cfd_size_op_t;

typedef struct {
    cfd_size_op_t op;
    uint64_t bytes;
} cfd_size_filter_t;

typedef struct {
    bool has_uid;
    bool negate_uid;
    bool has_gid;
    bool negate_gid;
    uint32_t uid;
    uint32_t gid;
} cfd_owner_filter_t;

typedef struct {
    const char **argv;
    size_t argc;
} cfd_exec_cmd_t;

typedef struct {
    const char **patterns;
    size_t num_patterns;
    const char **paths;
    size_t num_paths;
    bool explicit_paths;
    const char **exts;
    size_t num_exts;
    const char **excludes;
    size_t num_excludes;
    const char **ignore_files;
    size_t num_ignore_files;
    const char **ignore_contain;
    size_t num_ignore_contain;
    cfd_size_filter_t *size_filters;
    size_t num_size_filters;
    bool has_changed_within;
    int64_t changed_within_sec;
    bool has_changed_before;
    int64_t changed_before_sec;
    bool has_owner;
    cfd_owner_filter_t owner;
    uint16_t type_mask; // CFD_TYPE_* bits
    uint32_t min_depth;
    uint32_t max_depth;
    bool has_max_depth;
    bool hidden;
    bool no_ignore;
    bool no_ignore_vcs;
    bool no_ignore_parent;
    bool no_global_ignore_file;
    bool require_git;
    bool follow_symlinks;
    bool prune;
    bool one_file_system;
    bool tracked;
    cfd_pat_mode_t pat_mode;
    cfd_case_mode_t case_mode;
    bool full_path;
    bool print0;
    bool absolute_path;
    bool list_details;
    bool quiet;
    bool show_errors;
    cfd_tristate_t strip_cwd_prefix;
    cfd_tristate_t color;
    cfd_tristate_t hyperlink;
    const char *base_dir;
    const char *path_sep;
    const char *format_tpl;
    uint32_t threads;
    uint64_t max_results;
    bool exec_mode;
    bool exec_batch;
    cfd_exec_cmd_t *exec_cmds;
    size_t num_exec_cmds;
    uint32_t batch_size;
    bool show_help;
    bool show_version;
    // internal owned storage freed by cfd_config_destroy
    char **owned_strings;
    size_t num_owned_strings;
} cfd_config_t;

int cfd_cli_parse(int argc, char **argv, cfd_config_t *cfg, char *err_buf, size_t err_cap);
void cfd_config_destroy(cfd_config_t *cfg);
void cfd_print_help(void);
void cfd_print_version(void);
