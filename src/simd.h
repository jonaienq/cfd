#pragma once

#include "common.h"
#include <stdbool.h>
#include <stddef.h>

// SIMD-accelerated exact substring search (returns pointer to first match or nullptr)
const char *cfd_simd_find_exact(const char *hay, size_t hlen, const char *needle, size_t nlen);

// SIMD-accelerated ASCII case-insensitive substring search (needle MUST already be lowercase)
const char *cfd_simd_find_ci(const char *hay, size_t hlen, const char *needle_lower, size_t nlen);

// Exact ASCII case-insensitive equality (b_lower MUST already be lowercase)
bool cfd_simd_eq_ci(const char *a, const char *b_lower, size_t len);

// Fast reverse single-byte scan (e.g. finding last '.' or '/')
const char *cfd_simd_memrchr(const char *buf, size_t len, unsigned char target);

// Iterative (non-recursive, ReDoS-safe) glob matcher.
// Supports '*', '?', '[abc]', '[a-z]', '[!a-z]', '{a,b}', '\x', and '**' (when slash_boundary=true).
bool cfd_glob_match(const char *pat, size_t plen, const char *str, size_t slen, bool ci,
                    bool slash_boundary);

// Validate glob pattern syntax: rejects unclosed '[', reversed range '[z-a]',
// unclosed '{', and unmatched '}'. Returns true if valid.
bool cfd_glob_validate(const char *pat, size_t plen, char *err_buf, size_t err_cap);
