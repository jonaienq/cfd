#pragma once

#include "cli.h"
#include "common.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct cfd_ignore_ctx cfd_ignore_ctx_t;
typedef struct cfd_ignore_frame cfd_ignore_frame_t;

cfd_ignore_ctx_t *cfd_ignore_ctx_create(const cfd_config_t *cfg);
void cfd_ignore_ctx_destroy(cfd_ignore_ctx_t *ctx);

// Walks upward from root_abs_path to find git repo root & collect parent ignore files.
// Returns initial frame (caller owns 1 ref; nullptr if no rules apply at all and no_ignore=true).
cfd_ignore_frame_t *cfd_ignore_init_root(cfd_ignore_ctx_t *ctx, const char *root_abs_path);

// Fast directory entry: returns `parent` (unchanged, no extra ref) when nothing changed,
// OR a newly allocated frame with refcount=1 whose `.parent` holds a ref to `parent`.
// Callers compare `child_frame != parent_frame` to decide whether to unref `child_frame`.
cfd_ignore_frame_t *cfd_ignore_push_dir(const cfd_ignore_ctx_t *ctx, cfd_ignore_frame_t *parent,
                                        int dirfd, const char *dir_rel, uint32_t dir_rel_len,
                                        bool has_git, bool has_gitignore, bool has_ignore,
                                        bool has_fdignore);

void cfd_ignore_frame_ref(cfd_ignore_frame_t *f);
void cfd_ignore_frame_unref(cfd_ignore_frame_t *f);

// Hot-path ignore check.
// `rel_path` is path relative to search root (no leading "./", e.g. "src/foo.c"), `name` is basename.
bool cfd_ignore_is_ignored(const cfd_ignore_ctx_t *ctx, const cfd_ignore_frame_t *frame,
                           const char *rel_path, size_t rel_len, const char *name,
                           size_t name_len, bool is_dir);

// O(1) check whether any active non-(-E) ignore ruleset contains a '!' negation rule
// that could whitelist (un-hide) a hidden dotfile.
bool cfd_ignore_has_whitelist(const cfd_ignore_ctx_t *ctx, const cfd_ignore_frame_t *frame);

// Evaluates whether a hidden entry is explicitly whitelisted by a '!' rule in an ignore file
// (.fdignore/.ignore/.gitignore/--ignore-file/global) and not excluded by -E.
bool cfd_ignore_is_whitelisted(const cfd_ignore_ctx_t *ctx, const cfd_ignore_frame_t *frame,
                               const char *rel_path, size_t rel_len, const char *name,
                               size_t name_len, bool is_dir);

// Fast check if ignore engine is completely inactive (no -E excludes, no --ignore-file, and no_ignore=true)
bool cfd_ignore_is_disabled(const cfd_ignore_ctx_t *ctx);

// Returns true iff any active rule in `ctx` (excludes/global/ignore-files) or `frame`
// (including its parent chain) is anchored and therefore inspects `rel_path` (not just basename `name`).
bool cfd_ignore_needs_rel_path(const cfd_ignore_ctx_t *ctx, const cfd_ignore_frame_t *frame);
