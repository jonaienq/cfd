#include "cli.h"
#include "common.h"
#include "git_index.h"
#include "matcher.h"
#include "output.h"
#include "walk.h"

#include <errno.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>

static void raise_nofile_limit(void) {
    struct rlimit rl;
    if (getrlimit(RLIMIT_NOFILE, &rl) != 0) {
        return;
    }
    rlim_t target = 65536;
    if (rl.rlim_max != RLIM_INFINITY && rl.rlim_max < target) {
        target = rl.rlim_max;
    }
    if (rl.rlim_cur >= target) {
        return;
    }
    rl.rlim_cur = target;
    if (setrlimit(RLIMIT_NOFILE, &rl) != 0) {
        // macOS may reject values above kern.maxfilesperproc; fall back cleanly
        rlim_t fallback = 10240;
        if (rl.rlim_max != RLIM_INFINITY && rl.rlim_max < fallback) {
            fallback = rl.rlim_max;
        }
        if (fallback > rl.rlim_cur) {
            rl.rlim_cur = fallback;
            (void)setrlimit(RLIMIT_NOFILE, &rl);
        }
    }
}

int main(int argc, char **argv) {
    // Ignore SIGPIPE so piped consumers (e.g. `| head -n 5`) trigger clean EPIPE shutdown
    (void)signal(SIGPIPE, SIG_IGN);
    raise_nofile_limit();

    cfd_config_t cfg;
    char err_buf[512];
    err_buf[0] = '\0';

    int parse_rc = cfd_cli_parse(argc, argv, &cfg, err_buf, sizeof(err_buf));
    if (parse_rc != 0) {
        if (err_buf[0] != '\0') {
            fprintf(stderr, "cfd: %s\n", err_buf);
        }
        cfd_config_destroy(&cfg);
        return (parse_rc == 1) ? 1 : 2;
    }

    if (cfg.show_help) {
        cfd_print_help();
        cfd_config_destroy(&cfg);
        return 0;
    }

    if (cfg.show_version) {
        cfd_print_version();
        cfd_config_destroy(&cfg);
        return 0;
    }

    // Validate patterns before compilation (matches fd's guardrails)
    if (!cfg.full_path) {
        for (size_t i = 0; i < cfg.num_patterns; ++i) {
            if (strchr(cfg.patterns[i], '/') != nullptr) {
                fprintf(stderr,
                        "cfd: The search pattern '%s' contains a path-separation character "
                        "and will not lead to any search results.\n",
                        cfg.patterns[i]);
                cfd_config_destroy(&cfg);
                return 1;
            }
        }
    }

    if (!cfg.hidden && !cfg.full_path) {
        for (size_t i = 0; i < cfg.num_patterns; ++i) {
            const char *pat = cfg.patterns[i];
            bool leading_dot = false;
            if (cfg.pat_mode == CFD_PAT_MODE_GLOB || cfg.pat_mode == CFD_PAT_MODE_EXACT) {
                leading_dot = (pat[0] == '.');
            } else if (cfg.pat_mode == CFD_PAT_MODE_REGEX) {
                leading_dot = (pat[0] == '^' && pat[1] == '\\' && pat[2] == '.') ||
                              (pat[0] == '\\' && pat[1] == 'A' && pat[2] == '\\' && pat[3] == '.');
            }
            if (leading_dot) {
                fprintf(stderr,
                        "cfd: The pattern(s) seems to only match files with a leading dot, "
                        "but hidden files are filtered by default. Consider adding -H/--hidden.\n");
                cfd_config_destroy(&cfg);
                return 1;
            }
        }
    }

    cfd_matcher_t matcher;
    if (!cfd_matcher_init(&matcher, cfg.patterns, cfg.num_patterns, cfg.pat_mode, cfg.case_mode,
                          cfg.full_path, cfg.exts, cfg.num_exts, err_buf, sizeof(err_buf))) {
        fprintf(stderr, "cfd: %s\n", err_buf[0] != '\0' ? err_buf : "invalid pattern");
        int rc = (cfg.pat_mode == CFD_PAT_MODE_GLOB) ? 1 : 2;
        cfd_config_destroy(&cfg);
        return rc;
    }

    // Apply -C / --base-directory once before initializing output (for hyperlinks/-p cwd) and
    // before running either --tracked or normal filesystem traversal.
    if (cfg.base_dir != nullptr) {
        if (chdir(cfg.base_dir) != 0) {
            fprintf(stderr, "cfd: cannot change directory to '%s': %s\n", cfg.base_dir,
                    strerror(errno));
            cfd_matcher_destroy(&matcher);
            cfd_config_destroy(&cfg);
            return 1;
        }
    }

    _Atomic int stop_flag = 0;
    cfd_output_t out;
    if (!cfd_output_init(&out, &cfg, &matcher, &stop_flag)) {
        fprintf(stderr, "cfd: failed to initialize output engine\n");
        cfd_matcher_destroy(&matcher);
        cfd_config_destroy(&cfg);
        return 1;
    }

    int run_rc = cfg.tracked ? cfd_run_tracked(&cfg, &matcher, &out, &stop_flag)
                             : cfd_walk_run(&cfg, &matcher, &out, &stop_flag);
    cfd_output_finish(&out);

    int exit_code = 0;
    if (cfg.quiet) {
        exit_code = atomic_load_explicit(&out.found_any, memory_order_relaxed) != 0 ? 0 : 1;
    } else if (run_rc != 0 || atomic_load_explicit(&out.had_error, memory_order_relaxed) != 0) {
        exit_code = 1;
    }

#if CFD_FAST_EXIT_ALLOWED
    (void)fflush(stderr);
#ifdef CFD_ENABLE_BOLT
    // Allow llvm-bolt --instrument's .fini_array runtime to flush .fdata during profiling.
    if (CFD_LIKELY(getenv("CFD_BOLT_INSTR") == nullptr)) {
        _exit(exit_code);
    }
    cfd_output_destroy(&out);
    cfd_matcher_destroy(&matcher);
    cfd_config_destroy(&cfg);
    return exit_code;
#else
    _exit(exit_code);
#endif
#else
    cfd_output_destroy(&out);
    cfd_matcher_destroy(&matcher);
    cfd_config_destroy(&cfg);
    return exit_code;
#endif
}
