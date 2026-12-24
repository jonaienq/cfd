> [!IMPORTANT]
> **Merged into [jonaienq/agentic](https://github.com/jonaienq/agentic)!** `cfd` now lives at [`tools/cfd`](https://github.com/jonaienq/agentic/tree/main/tools/cfd) inside the unified 15-tool C23 CLI monorepo.
>
> Install via Homebrew (`brew install jonaienq/tap/agentic`) or one-liner (`curl -fsSL https://raw.githubusercontent.com/jonaienq/agentic/main/install.sh | sh`).

# cfd

A parallel, `fd`- and `bfd`-compatible file search utility written in modern **C23**.

Built for minimal binary footprint (~184 KiB stripped), low peak RSS, and maximum directory-traversal throughput on macOS (Apple Silicon / APFS) and Linux (`getdents64`).

## Install

**Homebrew (macOS & Linux):**
```sh
brew install jonaienq/tap/cfd
```

**Quick install (macOS arm64 & Linux x86_64 / arm64 static musl):**
```sh
curl -fsSL https://raw.githubusercontent.com/jonaienq/cfd/main/install.sh | sh
```

## Highlights

- **OS-native bulk directory traversal (zero `opendir` heap churn):**
  - **macOS:** raw `__getdirentries64` into 32 KiB page-aligned per-worker buffers (lazily promoted to 128 KiB XNU cluster buffers only for multi-chunk flat directories) for fast name/type walks, and adaptive `getattrlistbulk` with APFS `ATTR_DIR_ENTRYCOUNT` empty-directory descent skip + 2nd-EOF syscall elimination (hardened against APFS firmlinks and mountpoints via `SF_FIRMLINK` + `ATTR_DIR_MOUNTSTATUS`) — zero `stat()` calls for `-t e`, `-S`, `--changed-*`, `-o`.
  - **Linux:** raw `SYS_getdents64` + `O_NOATIME` fallback, minimal-mask `statx(2) + AT_STATX_DONT_SYNC`, `openat2(RESOLVE_NO_XDEV)` zero-`fstat` `--one-file-system`, and `ext2/3/4` / `xfs` `st_nlink == 2` leaf-directory skip (plus opt-in `io_uring` `SINGLE_ISSUER | DEFER_TASKRUN` via `-DCFD_ENABLE_LINUX_IO_URING`).
- **Lock-free work-stealing, pinned `dirfd`s & hybrid-core scheduling:**
  - Cache-line-padded (`alignas(128)` on Apple Silicon) Chase-Lev work-stealing deques with ARM64 weak-memory orderings and lock-free `SYS_futex` / `__ulock_wait` worker parking.
  - Inline DFS continuation + refcounted pinned parent `dirfd`s (`openat`) to avoid deep VFS path re-walks.
  - Lazy worker thread spawning (0 extra threads for small directories), macOS `QOS_CLASS_USER_INTERACTIVE` + Apple Silicon adaptive Super-core scaling (`hw.perflevel0.physicalcpu`, boosting up to 12 threads on long walks), and Linux hybrid P-core detection (`cpu_capacity` / Intel `cpu_core/cpus`) with `sched_setaffinity`.
- **Zero-dependency runtime, static musl & bounded $O(\text{depth})$ memory:**
  - Links only the system C library (`libSystem.B.dylib` on macOS); `libpcre2-8` is loaded lazily via `dlopen` only when a general regex is compiled, with graceful POSIX regex fallback. Also builds as a single ~900 KiB static-pie Alpine `musl` binary (`-DCFD_STATIC=ON`).
  - Lazy 4 KiB → 64 KiB output buffers, lazy prescan buffers, and immediate job/pin reclamation keep peak RSS at ~1.7–2.9 MiB on single repos and ~3.7–4.5 MiB on 250k+ entry trees.
- **Zero-speculative-`ENOENT` 7-tier ignore engine:**
  - Full `.fdignore` > `.ignore` > `.gitignore` > `.git/info/exclude` > global gitignore / `$XDG_CONFIG_HOME/fd/ignore` > `--ignore-file` precedence, plus CLI `-E` excludes and `--ignore-contain`.
  - Discovers ignore files directly in the fetched directory buffer before touching the filesystem, with $O(1)$ per-ruleset exact-name and extension hash tables, $O(1)$ relative-path elision, and immutable refcounted parent frames.
- **Multi-arch SIMD + portable runtime dispatch + PCRE2 JIT:**
  - **x86-64:** AVX-512BW (64 B/iter) → AVX2 (32 B/iter) → SSE2 (16 B/iter) with both compile-time fast paths and portable runtime CPUID dispatch (glibc & musl safe).
  - **ARM64:** NEON + SVE2 (compile-time `-march=armv9-a` and Linux `getauxval(AT_HWCAP2)` runtime dispatch for ARMv9 / Graviton 4 / Neoverse V2).
  - **RISC-V:** RVV 1.0 (`__riscv_vector`) scalable vector loops.
  - 64-bit packed `-e` extension filtering, specialized `[charset]literal$` matching, iterative ReDoS-safe globbing (with `{a,b}` brace expansion and `**/` boundaries), and PCRE2 JIT with Unicode (`PCRE2_UCP`) support and per-thread scratch stacks.
- **Direct `.git/index` reader (`--tracked`):**
  - Memory-maps `<git_dir>/index` (v2/v3/v4) directly with zero subprocesses.
- **Full `fd`/`bfd` flag compatibility:**
  - `-e`, `-t` (all 9 types), `-d`/`--min-depth`/`--exact-depth`, `-H`, `-I`, `-u`, `-L` (cycle detection), `-E`, `-S`, `--changed-within`/`--changed-before`, `-o`, `-x`/`-X` (including stacked commands and `--batch-size`), `-C`, `--search-path`, `--and`, `-F`/`-g`/`--exact`/`--regex`, `-p`, `-i`/`-s`, `-0`, `-a`, `--strip-cwd-prefix`, `--path-separator`, `--format`, `--hyperlink`, `-c`, `-l`, `-q`, `-1`, `--max-results`, `--prune`, `--one-file-system`, `--tracked`.

## Benchmarks

### macOS arm64 (Apple M5 Pro, Clang 23 IR PGO + Full LTO)

Paired `hyperfine` runs (wall time + peak RSS):

| Workload | `cfd` (PGO) | `bfd 0.1.5` | `fd 10.5.0` |
|---|---:|---:|---:|
| Small dir (`'' src`, ~25 files) | **3.1 ms** (1.7 MiB) | 3.2 ms (2.9 MiB) | 9.6 ms (9.2 MiB) |
| Default `'' .` (`.gitignore`, 2.6k) | **5.7 ms** (2.6 MiB) | 6.3 ms (4.9 MiB) | 12.0 ms (12.6 MiB) |
| `-u '' .` (90,431 entries) | **66.9 ms** (2.9 MiB) | 86.9 ms (5.4 MiB) | 83.4 ms (20.9 MiB) |
| `-u -S +10k '' .` (90,431 entries) | **66.7 ms** (2.9 MiB) | 107.5 ms (5.3 MiB) | 130.0 ms (21.3 MiB) |
| `-u -t f -t e '' .` (90,431 entries) | **73.4 ms** (2.6 MiB) | 122.7 ms (4.4 MiB) | 112.2 ms (20.3 MiB) |
| Stripped binary size (0 non-system dylibs) | **184 KiB** | 1.5 MiB | 2.8 MiB |

### Bare-metal Linux arm64 (Apple M1 Max, 10c hybrid, Arch Linux, btrfs, GCC 16)

132k-entry corpus, paired `hyperfine` runs:

| Workload | `cfd` | `bfd` | `fd` |
|---|---:|---:|---:|
| `-u --one-file-system` (`openat2(RESOLVE_NO_XDEV)`) | **50.1 ms** | 51.1 ms | 123.4 ms |
| Regex `[0-9]\.rs$` (`-H -I`) | **40.0 ms** | 44.6 ms | 85.5 ms |
| Single-threaded `-j 1 -u` | **141.1 ms** | 167.0 ms | 748.5 ms |

## Building

Requires a C23 compiler (Clang 18+ or GCC 14+), CMake 3.25+, Ninja, and optionally `libpcre2-8` (falls back to POSIX regex if absent).

```bash
# Release (Full LTO + native arch)
cmake --preset release
cmake --build --preset release

# Portable release (runtime AVX-512BW/AVX2/SSE2 or SVE2/NEON dispatch)
cmake --preset portable-release
cmake --build --preset portable-release

# Static Alpine musl binary (includes static libpcre2-8.a)
cmake -B build/static -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCFD_NATIVE_ARCH=OFF -DCFD_STATIC=ON -DCFD_ENABLE_LTO=ON
cmake --build build/static

# Run unit + consolidated integration tests
ctest --test-dir build/release --output-on-failure

# Sanitizer builds (ASan+UBSan and TSan)
cmake --preset asan && cmake --build --preset asan && ctest --test-dir build/asan --output-on-failure
cmake --preset tsan && cmake --build --preset tsan && ctest --test-dir build/tsan --output-on-failure
```

### Profile-Guided Optimization (Clang IR PGO) & Linux LLVM BOLT

```bash
# macOS / Linux 2-stage Clang IR PGO
cmake --preset pgo-gen && cmake --build --preset pgo-gen
LLVM_PROFILE_FILE="build/pgo-gen/cfd-%p.profraw" ./build/pgo-gen/cfd -u "" /path/to/large/repo >/dev/null
LLVM_PROFILE_FILE="build/pgo-gen/cfd-%p.profraw" ./build/pgo-gen/cfd "" /path/to/large/repo >/dev/null
llvm-profdata merge -output=build/pgo-gen/cfd.profdata build/pgo-gen/cfd-*.profraw
cmake --preset pgo-use && cmake --build --preset pgo-use

# Linux 3-stage Clang IR PGO + Full LTO + LLVM BOLT (auto-falls back to --instrument if perf unavailable)
./scripts/build-bolt.sh /path/to/large/repo
```

## License

MIT
