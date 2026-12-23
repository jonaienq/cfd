#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

TARGET_DIR="${1:-.}"
CFD_ARG="${2:-$REPO_ROOT/build/release/cfd}"

# Resolve CFD to absolute path so cd into TARGET_DIR works
if [[ "$CFD_ARG" = /* ]]; then
    CFD="$CFD_ARG"
else
    CFD="$(cd "$(dirname "$CFD_ARG")" 2>/dev/null && pwd)/$(basename "$CFD_ARG")"
fi

SEARCH_PATH="$PATH:/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin"
HYPERFINE="${HYPERFINE:-$(PATH="$SEARCH_PATH" command -v hyperfine || true)}"
BFD="${BFD:-/opt/homebrew/bin/bfd}"
if [[ ! -x "$BFD" ]]; then
    BFD="$(PATH="$SEARCH_PATH" command -v bfd || true)"
fi
FD="${FD:-$(PATH="$SEARCH_PATH" command -v fd || true)}"

if [[ -z "$HYPERFINE" ]]; then
    echo "ERROR: hyperfine not found in PATH" >&2
    exit 2
fi

if [[ ! -d "$TARGET_DIR" ]]; then
    echo "ERROR: target directory does not exist: $TARGET_DIR" >&2
    exit 2
fi

if [[ ! -x "$CFD" ]]; then
    echo "ERROR: cfd binary not found or not executable: $CFD" >&2
    exit 2
fi

WARMUP="${WARMUP:-3}"
MIN_RUNS="${MIN_RUNS:-10}"

echo "=================================================================="
echo " cfd Benchmark Suite (hyperfine --warmup $WARMUP --min-runs $MIN_RUNS)"
echo "=================================================================="
echo "  target:    $TARGET_DIR"
echo "  cfd:       $CFD"
echo "  bfd:       ${BFD:-<not installed>}"
echo "  fd:        ${FD:-<not installed>}"
echo "  hyperfine: $HYPERFINE"
echo ""

run_bench() {
    local title="$1"
    local args_str="$2"

    echo "------------------------------------------------------------------"
    echo " Workload: $title"
    echo "------------------------------------------------------------------"

    local hf_args=(
        --warmup "$WARMUP"
        --min-runs "$MIN_RUNS"
        --shell=none
        -n "cfd" "$CFD $args_str"
    )
    if [[ -n "$BFD" ]]; then
        hf_args+=(-n "bfd" "$BFD $args_str")
    fi
    if [[ -n "$FD" ]]; then
        hf_args+=(-n "fd" "$FD $args_str")
    fi

    (cd "$TARGET_DIR" && "$HYPERFINE" "${hf_args[@]}")
    echo ""
}

# 1-6: Canonical bfd benchmark workloads
run_bench "1. Default walk ('' .)"                    "'' ."
run_bench "2. Unrestricted walk (-u '' .)"            "-u '' ."
run_bench "3a. Extension filter (-H -I -e rs .)"      "-H -I -e rs ."
run_bench "3b. Extension filter (-H -I -e jpg .)"     "-H -I -e jpg ."
run_bench "4. Symlinks only (-H -I -t l .)"           "-H -I -t l ."
run_bench "5. Regex suffix-class ([0-9]\\.rs$ .)"     "'[0-9]\.rs$' ."
run_bench "6. Empty files (-t f -t e '' .)"           "-t f -t e '' ."

# Single-threaded (-j 1) comparisons
run_bench "7a. Single-threaded unrestricted (-j 1 -u '' .)" "-j 1 -u '' ."
run_bench "7b. Single-threaded default (-j 1 '' .)"         "-j 1 '' ."

# Thread scaling sweep for cfd (-j 1, 2, 4, 6, 8, 12, 16, 18)
echo "------------------------------------------------------------------"
echo " 8a. cfd Thread Scaling Sweep — unrestricted (-u '' .)"
echo "------------------------------------------------------------------"
(
    cd "$TARGET_DIR"
    "$HYPERFINE" \
        --warmup "$WARMUP" \
        --min-runs "$MIN_RUNS" \
        --shell=none \
        --parameter-list threads 1,2,4,6,8,12,16,18 \
        -n "cfd -j {threads}" \
        "$CFD -j {threads} -u '' ."
)
echo ""

echo "------------------------------------------------------------------"
echo " 8b. cfd Thread Scaling Sweep — default ('' .)"
echo "------------------------------------------------------------------"
(
    cd "$TARGET_DIR"
    "$HYPERFINE" \
        --warmup "$WARMUP" \
        --min-runs "$MIN_RUNS" \
        --shell=none \
        --parameter-list threads 1,2,4,6,8,12,16,18 \
        -n "cfd -j {threads}" \
        "$CFD -j {threads} '' ."
)
echo ""
