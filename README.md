# cfd

A parallel, `fd`- and `bfd`-compatible file search utility written in modern **C23**.

Built for minimal binary footprint (~150 KiB stripped), low peak RSS, and maximum directory-traversal throughput on macOS (Apple Silicon / APFS) and Linux (`getdents64`).

## Highlights

- **OS-native bulk directory traversal (zero `opendir` heap churn):**
  - **macOS:** raw `__getdirentries64` into 32 KiB page-aligned per-worker buffers for fast name/type walks, and adaptive `getattrlistbulk` with APFS `ATTR_DIR_ENTRYCOUNT` empty-directory descent skip + 2nd-EOF syscall elimination (hardened against APFS firmlinks and mountpoints via `SF_FIRMLINK` + `ATTR_DIR_MOUNTSTATUS`) — zero `stat()` calls for `-t e`, `-S`, `--changed-*`, `-o`.
  - **Linux:** raw `SYS_getdents64` + `O_NOATIME` fallback.
- **Lock-free work-stealing, pinned `dirfd`s & adaptive concurrency:**
  - Cache-line-padded (`alignas(128)` on Apple Silicon) Chase-Lev work-stealing deques with ARM64 weak-memory orderings.
  - Inline DFS continuation + refcounted pinned parent `dirfd`s (`openat`) to avoid deep VFS path re-walks.
  - Lazy worker thread spawning (0 extra threads for small directories) + Apple Silicon adaptive scaling (`hw.perflevel0.physicalcpu` Super cores by default, boosting up to 12 threads for >150 ms mega/cold walks).
- **Zero-dependency runtime & bounded $O(\text{depth})$ memory:**
  - Links only the system C library (`libSystem.B.dylib` on macOS); `libpcre2-8` is loaded lazily via `dlopen` only when a general regex is compiled, with graceful POSIX regex fallback.
  - Lazy 4 KiB → 64 KiB output buffers, lazy prescan buffers, and immediate job/pin reclamation keep peak RSS at ~1.7–2.6 MiB on single repos and ~3.7–4.5 MiB on 250k+ entry trees.
- **Zero-speculative-`ENOENT` 7-tier ignore engine:**
  - Full `.fdignore` > `.ignore` > `.gitignore` > `.git/info/exclude` > global gitignore / `$XDG_CONFIG_HOME/fd/ignore` > `--ignore-file` precedence, plus CLI `-E` excludes and `--ignore-contain`.
  - Discovers ignore files directly in the fetched directory buffer before touching the filesystem, with $O(1)$ per-ruleset exact-name and extension hash tables and immutable refcounted parent frames.
- **SIMD matching + PCRE2 JIT:**
  - ARM NEON / AVX2 exact and ASCII case-insensitive substring matching, 64-bit packed `-e` extension filtering, specialized `[charset]literal$` matching, iterative ReDoS-safe globbing (with `{a,b}` brace expansion and `**/` boundaries), and PCRE2 JIT with Unicode (`PCRE2_UCP`) support and per-thread scratch stacks.
- **Direct `.git/index` reader (`--tracked`):**
  - Memory-maps `<git_dir>/index` (v2/v3/v4) directly with zero subprocesses.
- **Full `fd`/`bfd` flag compatibility:**
  - `-e`, `-t` (all 9 types), `-d`/`--min-depth`/`--exact-depth`, `-H`, `-I`, `-u`, `-L` (cycle detection), `-E`, `-S`, `--changed-within`/`--changed-before`, `-o`, `-x`/`-X` (including stacked commands and `--batch-size`), `-C`, `--search-path`, `--and`, `-F`/`-g`/`--exact`/`--regex`, `-p`, `-i`/`-s`, `-0`, `-a`, `--strip-cwd-prefix`, `--path-separator`, `--format`, `--hyperlink`, `-c`, `-l`, `-q`, `-1`, `--max-results`, `--prune`, `--one-file-system`, `--tracked`.

## Benchmarks (Apple M5 Pro, macOS arm64, Clang 23 IR PGO + Full LTO)

Paired `hyperfine` runs (wall time + peak RSS):

| Workload | `cfd` (PGO) | `bfd 0.1.5` | `fd 10.5.0` |
|---|---:|---:|---:|
| Small dir (`'' src`, ~25 files) | **5.8 ms** (1.7 MiB) | 6.6 ms (2.9 MiB) | 9.8 ms (9.2 MiB) |
| Default `'' .` (`.gitignore`, 2.6k) | **9.9 ms** (2.6 MiB) | 11.7 ms (4.7 MiB) | 21.1 ms (12.4 MiB) |
| `-u '' .` (90,431 entries) | **86.9 ms** (2.5 MiB) | 100.8 ms (5.4 MiB) | 100.3 ms (22.6 MiB) |
| `-u -S +10k '' .` (90,431 entries) | **89.4 ms** (2.5 MiB) | 131.5 ms (5.4 MiB) | 171.1 ms (22.3 MiB) |
| `-u -t f -t e '' .` (90,431 entries) | **112.0 ms** (2.2 MiB) | 129.8 ms (4.4 MiB) | 130.6 ms (20.9 MiB) |
| 3-repo mega tree `-u ''` (248,874 entries) | **451.3 ms** (4.5 MiB) | 491.2 ms (7.9 MiB) | 458.2 ms (48.2 MiB) |
| 3-repo mega tree `-u -t f -t e` (248,874 entries) | **510.3 ms** (3.7 MiB) | 759.1 ms (7.1 MiB) | 635.8 ms (46.1 MiB) |
| Stripped binary size (0 non-system dylibs) | **184 KiB** | 1.5 MiB | 2.8 MiB |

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
