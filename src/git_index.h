#pragma once

#include "cli.h"
#include "matcher.h"
#include "output.h"
#include <stdatomic.h>

int cfd_run_tracked(const cfd_config_t *cfg, const cfd_matcher_t *matcher, cfd_output_t *out,
                    _Atomic int *stop_flag);
