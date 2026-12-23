# cfd

A parallel, `fd`- and `bfd`-compatible file search utility written in modern **C23**.

Built for minimal binary footprint (~150 KiB stripped), low peak RSS, and maximum directory-traversal throughput on macOS (Apple Silicon / APFS) and Linux (`getdents64`).

## Highlights

- **OS-native bulk directory traversal (zero `opendir` heap churn):**
  - **macOS:** raw `__getdirentries64` into 64 KiB page-aligned per-worker buffers for fast name/type walks, and adaptive `getattrlistbulk` (fetching `ATTR_FILE_DATALENGTH`, `ATTR_DIR_ENTRYCOUNT`, `ATTR_CMN_MODTIME`, `ATTR_CMN_ACCESSMASK`, `ATTR_CMN_OWNERID`/`GRPID` in the directory read syscall itself — zero `stat()` calls for `-t e`, `-S`, `--changed-*`, `-o`).
  - **Linux:** raw `SYS_getdents64` + `O_NOATIME` fallback.
- **Lock-free work-stealing & pinned `dirfd`s:**
  - Cache-line-padded (`alignas(128)` on Apple Silicon) Chase-Lev work-stealing deques with ARM64 weak-memory orderings.
  - Inline DFS continuation + refcounted pinned parent `dirfd`s (`openat`) to avoid deep VFS path re-walks.
  - Apple Silicon performance-core-aware default concurrency (`hw.perflevel0.physicalcpu`) to minimize XNU APFS vnode lock contention.
- **Zero-speculative-`ENOENT` 7-tier ignore engine:**
  - Full `.fdignore` > `.ignore` > `.gitignore` > `.git/info/exclude` > global gitignore / `$XDG_CONFIG_HOME/fd/ignore` > `--ignore-file` precedence, plus CLI `-E` excludes and `--ignore-contain`.
  - Discovers ignore files directly in the fetched directory buffer before touching the filesystem, with $O(1)$ per-ruleset exact-name and extension hash tables and immutable refcounted parent frames.
- **SIMD matching + PCRE2 JIT:**
  - ARM NEON / AVX2 exact and ASCII case-insensitive substring matching, 64-bit packed `-e` extension filtering, specialized `[charset]literal$` matching, iterative ReDoS-safe globbing (with `{a,b}` brace expansion and `**/` boundaries), and PCRE2 JIT with Unicode (`PCRE2_UCP`) support and per-thread scratch stacks.
- **Direct `.git/index` reader (`--tracked`):**
  - Memory-maps `<git_dir>/index` (v2/v3/v4) directly with zero subprocesses.
- **Full `fd`/`bfd` flag compatibility:**
  - `-e`, `-t` (all 9 types), `-d`/`--min-depth`/`--exact-depth`, `-H`, `-I`, `-u`, `-L` (cycle detection), `-E`, `-S`, `--changed-within`/`--changed-before`, `-o`, `-x`/`-X` (including stacked commands and `--batch-size`), `-C`, `--search-path`, `--and`, `-F`/`-g`/`--exact`/`--regex`, `-p`, `-i`/`-s`, `-0`, `-a`, `--strip-cwd-prefix`, `--path-separator`, `--format`, `--hyperlink`, `-c`, `-l`, `-q`, `-1`, `--max-results`, `--prune`, `--one-file-system`, `--tracked`.

## Benchmarks (Apple M5 Pro, macOS arm64, warm cache)

90,431 entries (2,585 non-ignored), `hyperfine --warmup 5`, Clang 23 IR PGO + Full LTO:

| Workload | `cfd` (PGO) | `bfd 0.1.5` | `fd 10.5.0` |
|---|---:|---:|---:|
| Default `'' .` (`.gitignore`) | **4.6 ms** (2.6 MiB) | 5.1 ms (4.7 MiB) | 10.7 ms (12.3 MiB) |
| `-u '' .` (90,431 entries) | **67.7 ms** (3.6 MiB) | 89.1 ms (5.3 MiB) | 84.7 ms (20.9 MiB) |
| `-u -t f -t e '' .` (empty files, 0 `stat`) | **64.8 ms** (3.4 MiB) | 129.7 ms (4.3 MiB) | 115.6 ms (18.3 MiB) |
| Stripped binary size | **152 KiB** | 1.5 MiB | 2.8 MiB |

## Building

Requires a C23 compiler (Clang 18+ or GCC 14+), CMake 3.25+, Ninja, and optionally `libpcre2-8` (falls back to POSIX regex if absent).

```bash
# Release (Full LTO + native arch)
cmake --preset release
cmake --build --preset release

# Run unit + consolidated integration tests
ctest --test-dir build/release --output-on-failure

# Sanitizer builds (ASan+UBSan and TSan)
cmake --preset asan && cmake --build --preset asan && ctest --test-dir build/asan --output-on-failure
cmake --preset tsan && cmake --build --preset tsan && ctest --test-dir build/tsan --output-on-failure
```

### Profile-Guided Optimization (Clang IR PGO)

```bash
cmake --preset pgo-gen && cmake --build --preset pgo-gen
LLVM_PROFILE_FILE="build/pgo-gen/cfd-%p.profraw" ./build/pgo-gen/cfd -u "" /path/to/large/repo >/dev/null
LLVM_PROFILE_FILE="build/pgo-gen/cfd-%p.profraw" ./build/pgo-gen/cfd "" /path/to/large/repo >/dev/null
llvm-profdata merge -output=build/pgo-gen/cfd.profdata build/pgo-gen/cfd-*.profraw
cmake --preset pgo-use && cmake --build --preset pgo-use
```

## License

MIT
