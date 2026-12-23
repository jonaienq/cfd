#!/usr/bin/env bash
# ==============================================================================
# cfd 3-Stage Linux Optimization Pipeline: Clang IR PGO + Full LTO + LLVM BOLT
# ==============================================================================
#
# Usage:
#   ./scripts/build-bolt.sh [TRAIN_DIR] [OUTPUT_BIN]
#
# Arguments:
#   TRAIN_DIR   Directory tree used to collect representative PGO & BOLT profiles
#               (default: repository root; pass a large repo/kernel tree for best results)
#   OUTPUT_BIN  Output path for the BOLT-optimized binary
#               (default: <repo>/build/pgo-use/cfd.bolt)
#
# Environment overrides:
#   CC               Clang compiler executable (default: clang)
#   LLVM_PROFDATA    llvm-profdata executable (default: auto-detected)
#   LLVM_BOLT        llvm-bolt executable (default: auto-detected)
#   PERF2BOLT        perf2bolt executable (default: auto-detected)
#   MERGE_FDATA      merge-fdata executable (default: auto-detected)
#   CFD_BOLT_MODE    auto | perf | instrument (default: auto)
#   CFD_NATIVE_ARCH  ON | OFF (default: ON)
#   CFD_TRAIN_ITERS  Number of training sweeps per stage (default: 3)
# ==============================================================================
set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
    echo "ERROR: LLVM BOLT post-link optimization is only supported on Linux ELF targets." >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

TRAIN_DIR="${1:-$REPO_ROOT}"
OUT_BIN="${2:-$REPO_ROOT/build/pgo-use/cfd.bolt}"

if [[ ! -d "$TRAIN_DIR" ]]; then
    echo "ERROR: training directory does not exist: $TRAIN_DIR" >&2
    exit 2
fi
TRAIN_DIR="$(cd "$TRAIN_DIR" && pwd)"

# Resolve OUT_BIN to an absolute path
if [[ "$OUT_BIN" != /* ]]; then
    OUT_BIN="$(pwd)/$OUT_BIN"
fi

# Helper: locate an LLVM tool (plain name first, then versioned suffixes)
find_llvm_tool() {
    local base="$1"
    if command -v "$base" >/dev/null 2>&1; then
        command -v "$base"
        return 0
    fi
    for ver in 23 22 21 20 19 18; do
        if command -v "${base}-${ver}" >/dev/null 2>&1; then
            command -v "${base}-${ver}"
            return 0
        fi
    done
    return 1
}

CC="${CC:-$(find_llvm_tool clang || true)}"
LLVM_PROFDATA="${LLVM_PROFDATA:-$(find_llvm_tool llvm-profdata || true)}"
LLVM_BOLT="${LLVM_BOLT:-$(find_llvm_tool llvm-bolt || true)}"
PERF2BOLT="${PERF2BOLT:-$(find_llvm_tool perf2bolt || true)}"
MERGE_FDATA="${MERGE_FDATA:-$(find_llvm_tool merge-fdata || true)}"
CFD_BOLT_MODE="${CFD_BOLT_MODE:-auto}"
CFD_NATIVE_ARCH="${CFD_NATIVE_ARCH:-ON}"
CFD_TRAIN_ITERS="${CFD_TRAIN_ITERS:-3}"

for req_var in CC LLVM_PROFDATA LLVM_BOLT; do
    if [[ -z "${!req_var}" ]]; then
        echo "ERROR: required tool not found: $req_var" >&2
        exit 2
    fi
done

if ! command -v cmake >/dev/null 2>&1; then
    echo "ERROR: cmake not found in PATH" >&2
    exit 2
fi

if ! command -v ninja >/dev/null 2>&1; then
    echo "ERROR: ninja not found in PATH" >&2
    exit 2
fi

if ! command -v ld.lld >/dev/null 2>&1 && ! find_llvm_tool ld.lld >/dev/null 2>&1; then
    echo "ERROR: lld (ld.lld) not found in PATH (required for -fuse-ld=lld)" >&2
    exit 2
fi

PGO_GEN_DIR="$REPO_ROOT/build/pgo-gen"
PGO_USE_DIR="$REPO_ROOT/build/pgo-use"
PROFRAW_DIR="$PGO_GEN_DIR/profraw"
PROFDATA_FILE="$PGO_GEN_DIR/cfd.profdata"
BOLT_WORK_DIR="$PGO_USE_DIR/bolt-profile"
BOLT_FDATA="$BOLT_WORK_DIR/cfd.fdata"

echo "=================================================================="
echo " cfd 3-Stage Build: Clang IR PGO + Full LTO + LLVM BOLT"
echo "=================================================================="
echo "  repo:            $REPO_ROOT"
echo "  train_dir:       $TRAIN_DIR"
echo "  output:          $OUT_BIN"
echo "  CC:              $CC"
echo "  llvm-profdata:   $LLVM_PROFDATA"
echo "  llvm-bolt:       $LLVM_BOLT"
echo "  perf2bolt:       ${PERF2BOLT:-<not installed>}"
echo "  merge-fdata:     ${MERGE_FDATA:-<not installed>}"
echo "  CFD_BOLT_MODE:   $CFD_BOLT_MODE"
echo "  CFD_NATIVE_ARCH: $CFD_NATIVE_ARCH"
echo "  CFD_TRAIN_ITERS: $CFD_TRAIN_ITERS"
echo ""

# Representative training suite covering traversal, ignore rules, extensions,
# type filters, literal/glob/regex matchers, and single-threaded fallback.
run_training_workload() {
    local bin="$1"
    local dir="$2"
    local iters="$3"

    for ((i = 1; i <= iters; i++)); do
        "$bin" '' "$dir" >/dev/null || true
        "$bin" -u '' "$dir" >/dev/null || true
        "$bin" -H -I -e c -e h '' "$dir" >/dev/null || true
        "$bin" -H -I -e rs '' "$dir" >/dev/null || true
        "$bin" -H -I -t f '' "$dir" >/dev/null || true
        "$bin" -H -I -t d '' "$dir" >/dev/null || true
        "$bin" -H -I -t l '' "$dir" >/dev/null || true
        "$bin" -H -I main "$dir" >/dev/null || true
        "$bin" -H -I -g '*.c' "$dir" >/dev/null || true
        "$bin" -H -I '[0-9]+\.[ch]$' "$dir" >/dev/null || true
        "$bin" -j 1 -u '' "$dir" >/dev/null || true
    done
}

# ------------------------------------------------------------------------------
# Stage 1: Clang IR PGO (pgo-gen -> train -> llvm-profdata merge -> pgo-use)
# ------------------------------------------------------------------------------
echo "[Stage 1/3] Building Clang IR PGO instrumented binary (pgo-gen)..."
cmake -S "$REPO_ROOT" --preset pgo-gen \
    -DCMAKE_C_COMPILER="$CC" \
    -DCFD_NATIVE_ARCH="$CFD_NATIVE_ARCH"
cmake --build "$REPO_ROOT/build/pgo-gen" --target cfd

rm -rf "$PROFRAW_DIR"
mkdir -p "$PROFRAW_DIR"

echo "[Stage 1/3] Collecting IR PGO training profile on $TRAIN_DIR..."
LLVM_PROFILE_FILE="$PROFRAW_DIR/cfd-%p-%m.profraw" \
    run_training_workload "$PGO_GEN_DIR/cfd" "$TRAIN_DIR" "$CFD_TRAIN_ITERS"

echo "[Stage 1/3] Merging raw profiles into $PROFDATA_FILE..."
"$LLVM_PROFDATA" merge -output="$PROFDATA_FILE" "$PROFRAW_DIR"/*.profraw

echo "[Stage 1/3] Building PGO + Full LTO + relocations binary (pgo-use, CFD_ENABLE_BOLT=ON)..."
cmake -S "$REPO_ROOT" --preset pgo-use \
    -DCMAKE_C_COMPILER="$CC" \
    -DCFD_NATIVE_ARCH="$CFD_NATIVE_ARCH" \
    -DCFD_ENABLE_BOLT=ON \
    -DCFD_PGO_USE="$PROFDATA_FILE" \
    -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld"
cmake --build "$REPO_ROOT/build/pgo-use" --target cfd

CFD_PGO_BIN="$PGO_USE_DIR/cfd"
if [[ ! -x "$CFD_PGO_BIN" ]]; then
    echo "ERROR: expected PGO binary not found: $CFD_PGO_BIN" >&2
    exit 1
fi

# ------------------------------------------------------------------------------
# Stage 2: Collect BOLT Profile (perf record -e cycles:u or --instrument fallback)
# ------------------------------------------------------------------------------
rm -rf "$BOLT_WORK_DIR"
mkdir -p "$BOLT_WORK_DIR"

collect_bolt_via_perf() {
    if ! command -v perf >/dev/null 2>&1 || [[ -z "$PERF2BOLT" ]]; then
        return 1
    fi

    local perf_data="$BOLT_WORK_DIR/perf.data"
    local use_lbr=0

    # Prefer hardware branch stacks (LBR/BRS) when available; fall back to cycles:u.
    if perf record -e cycles:u -j any,u -o "$BOLT_WORK_DIR/probe.data" -- \
        "$CFD_PGO_BIN" --version >/dev/null 2>&1; then
        use_lbr=1
        rm -f "$BOLT_WORK_DIR/probe.data"
    elif perf record -e cycles:u -o "$BOLT_WORK_DIR/probe.data" -- \
        "$CFD_PGO_BIN" --version >/dev/null 2>&1; then
        use_lbr=0
        rm -f "$BOLT_WORK_DIR/probe.data"
    else
        rm -f "$BOLT_WORK_DIR/probe.data"
        return 1
    fi

    if [[ "$use_lbr" -eq 1 ]]; then
        echo "[Stage 2/3] Collecting BOLT profile via perf record -e cycles:u -j any,u..."
        perf record -e cycles:u -j any,u -o "$perf_data" -- \
            bash -c '
                bin="$1"; dir="$2"; iters="$3"
                for ((i = 1; i <= iters; i++)); do
                    "$bin" "" "$dir" >/dev/null || true
                    "$bin" -u "" "$dir" >/dev/null || true
                    "$bin" -H -I -e c -e h "" "$dir" >/dev/null || true
                    "$bin" -H -I -t f "" "$dir" >/dev/null || true
                    "$bin" -H -I main "$dir" >/dev/null || true
                done
            ' _ "$CFD_PGO_BIN" "$TRAIN_DIR" "$CFD_TRAIN_ITERS"
        "$PERF2BOLT" "$CFD_PGO_BIN" -p "$perf_data" -o "$BOLT_FDATA"
    else
        echo "[Stage 2/3] Collecting BOLT profile via perf record -e cycles:u (--nl mode)..."
        perf record -e cycles:u -o "$perf_data" -- \
            bash -c '
                bin="$1"; dir="$2"; iters="$3"
                for ((i = 1; i <= iters; i++)); do
                    "$bin" "" "$dir" >/dev/null || true
                    "$bin" -u "" "$dir" >/dev/null || true
                    "$bin" -H -I -e c -e h "" "$dir" >/dev/null || true
                    "$bin" -H -I -t f "" "$dir" >/dev/null || true
                    "$bin" -H -I main "$dir" >/dev/null || true
                done
            ' _ "$CFD_PGO_BIN" "$TRAIN_DIR" "$CFD_TRAIN_ITERS"
        "$PERF2BOLT" "$CFD_PGO_BIN" -p "$perf_data" -o "$BOLT_FDATA" --nl
    fi

    [[ -s "$BOLT_FDATA" ]]
}

collect_bolt_via_instrument() {
    echo "[Stage 2/3] Collecting BOLT profile via llvm-bolt --instrument (PMU-free fallback)..."
    local instr_bin="$BOLT_WORK_DIR/cfd.instr"
    local instr_dir="$BOLT_WORK_DIR/instr-fdata"
    mkdir -p "$instr_dir"

    if [[ -n "$MERGE_FDATA" ]]; then
        "$LLVM_BOLT" "$CFD_PGO_BIN" \
            --instrument \
            --instrumentation-file="$instr_dir/cfd.fdata" \
            --instrumentation-file-append-pid \
            -o "$instr_bin"
        CFD_BOLT_INSTR=1 run_training_workload "$instr_bin" "$TRAIN_DIR" "$CFD_TRAIN_ITERS"
        "$MERGE_FDATA" "$instr_dir"/cfd.fdata* > "$BOLT_FDATA"
    else
        "$LLVM_BOLT" "$CFD_PGO_BIN" \
            --instrument \
            --instrumentation-file="$BOLT_FDATA" \
            -o "$instr_bin"
        CFD_BOLT_INSTR=1 "$instr_bin" -u '' "$TRAIN_DIR" >/dev/null || true
    fi

    [[ -s "$BOLT_FDATA" ]]
}

case "$CFD_BOLT_MODE" in
    perf)
        if ! collect_bolt_via_perf; then
            echo "ERROR: CFD_BOLT_MODE=perf requested, but perf/perf2bolt failed." >&2
            exit 1
        fi
        ;;
    instrument)
        collect_bolt_via_instrument
        ;;
    auto)
        if ! collect_bolt_via_perf; then
            echo "[Stage 2/3] PMU/perf unavailable (e.g. container/VM); falling back to llvm-bolt --instrument."
            collect_bolt_via_instrument
        fi
        ;;
    *)
        echo "ERROR: invalid CFD_BOLT_MODE='$CFD_BOLT_MODE' (expected auto | perf | instrument)" >&2
        exit 2
        ;;
esac

# ------------------------------------------------------------------------------
# Stage 3: Optimize Final Binary with LLVM BOLT
# ------------------------------------------------------------------------------
mkdir -p "$(dirname "$OUT_BIN")"

echo "[Stage 3/3] Running llvm-bolt -> $OUT_BIN..."
"$LLVM_BOLT" "$CFD_PGO_BIN" \
    -o "$OUT_BIN" \
    --data="$BOLT_FDATA" \
    --reorder-blocks=ext-tsp \
    --reorder-functions=cdsort \
    --split-functions \
    --dyno-stats

chmod +x "$OUT_BIN"

# Smoke-test parity against the PGO input binary
pgo_count="$("$CFD_PGO_BIN" -u '' "$TRAIN_DIR" | wc -l)"
bolt_count="$("$OUT_BIN" -u '' "$TRAIN_DIR" | wc -l)"
if [[ "$pgo_count" != "$bolt_count" ]]; then
    echo "ERROR: parity mismatch between PGO ($pgo_count) and BOLT ($bolt_count) outputs!" >&2
    exit 1
fi

echo ""
echo "=================================================================="
echo " BOLT build complete & verified ($bolt_count entries matched)"
echo "   PGO binary:  $CFD_PGO_BIN"
echo "   BOLT binary: $OUT_BIN"
echo "=================================================================="
