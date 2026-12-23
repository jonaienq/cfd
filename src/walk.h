#pragma once

#include "cli.h"
#include "common.h"
#include "matcher.h"
#include "output.h"
#include <stdatomic.h>

// Execute parallel (or serial) directory tree traversal.
// Returns 0 on success, 1 on runtime/IO error.
int cfd_walk_run(const cfd_config_t *cfg, const cfd_matcher_t *matcher, cfd_output_t *out,
                 _Atomic int *stop_flag);
