#!/usr/bin/env python3
"""Self-contained CLI integration test suite for cfd.

Covers core path formatting, patterns/Unicode/smart-case, extensions, file types,
layered ignores & excludes, depth/hidden/follow/prune/limits, size/mtime/owner,
output formatting/color/hyperlinks/exec, Git --tracked (index v2 & v4), and
parallelism/CLI error matrix.

Uses only the Python 3 standard library. Portable across macOS and Linux.

Usage:
  python3 tests/test_integration.py [--cfd build/release/cfd] [--filter <substr>] [-v]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import difflib
import grp
import os
import pwd
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)


@dataclass
class RunResult:
    rc: int
    stdout: bytes
    stderr: bytes

    def lines(self) -> list[str]:
        return sorted(
            ln.decode("utf-8", errors="surrogateescape")
            for ln in self.stdout.split(b"\n")
            if ln != b""
        )

    def raw_lines(self) -> list[str]:
        return [
            ln.decode("utf-8", errors="surrogateescape")
            for ln in self.stdout.split(b"\n")
            if ln != b""
        ]

    def nul_records(self) -> list[str]:
        return sorted(
            rec.decode("utf-8", errors="surrogateescape")
            for rec in self.stdout.split(b"\x00")
            if rec != b""
        )


@dataclass
class TestOutcome:
    category: str
    name: str
    passed: bool
    detail: str = ""
    diff_lines: list[str] = field(default_factory=list)


class TestFailure(Exception):
    def __init__(self, msg: str, diff_lines: Optional[list[str]] = None) -> None:
        super().__init__(msg)
        self.diff_lines = diff_lines or []


class Harness:
    def __init__(
        self,
        cfd: str,
        *,
        filter_substr: Optional[str] = None,
        verbose: bool = False,
        fail_fast: bool = False,
        list_only: bool = False,
    ) -> None:
        self.cfd = cfd
        self.filter_substr = filter_substr
        self.verbose = verbose
        self.fail_fast = fail_fast
        self.list_only = list_only
        self.outcomes: list[TestOutcome] = []
        self._stop = False
        self._lock = threading.Lock()

        # Isolated empty HOME & XDG_CONFIG_HOME so host dotfiles never affect tests
        self._iso_root = os.path.realpath(tempfile.mkdtemp(prefix="cfd_int_iso_"))
        self.empty_home = os.path.join(self._iso_root, "home")
        self.empty_xdg = os.path.join(self._iso_root, "xdg")
        os.makedirs(self.empty_home, exist_ok=True)
        os.makedirs(self.empty_xdg, exist_ok=True)

    def cleanup(self) -> None:
        shutil.rmtree(self._iso_root, ignore_errors=True)

    def make_env(self, overrides: Optional[dict[str, Optional[str]]] = None) -> dict[str, str]:
        env: dict[str, str] = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/sbin:/sbin"),
            "HOME": self.empty_home,
            "XDG_CONFIG_HOME": self.empty_xdg,
            "LC_ALL": "C.UTF-8",
            "LANG": "C.UTF-8",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
        }
        # Deliberately omit LS_COLORS, NO_COLOR, FORCE_COLOR unless explicitly overridden
        if overrides:
            for k, v in overrides.items():
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = v
        return env

    def run(
        self,
        args: list[str],
        *,
        cwd: Optional[str] = None,
        env: Optional[dict[str, Optional[str]]] = None,
        timeout: float = 30.0,
    ) -> RunResult:
        proc = subprocess.run(
            [self.cfd, *args],
            cwd=cwd,
            env=self.make_env(env),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
        return RunResult(proc.returncode, proc.stdout, proc.stderr)

    def test(self, category: str, name: str, fn: Callable[[], None]) -> None:
        if self._stop:
            return
        full = f"{category}: {name}"
        if self.filter_substr and self.filter_substr.lower() not in full.lower():
            return
        if self.list_only:
            with self._lock:
                self.outcomes.append(TestOutcome(category, name, passed=True))
                print(full)
            return

        t0 = time.monotonic()
        try:
            fn()
        except TestFailure as exc:
            with self._lock:
                self.outcomes.append(
                    TestOutcome(category, name, passed=False, detail=str(exc), diff_lines=exc.diff_lines)
                )
                print(f"FAIL  {full}")
                for ln in str(exc).splitlines():
                    print(f"      {ln}")
                for ln in exc.diff_lines[:35]:
                    print(f"      {ln}")
                if len(exc.diff_lines) > 35:
                    print(f"      ... ({len(exc.diff_lines) - 35} more diff lines)")
                if self.fail_fast:
                    self._stop = True
        except Exception as exc:
            with self._lock:
                self.outcomes.append(
                    TestOutcome(category, name, passed=False, detail=f"unexpected {type(exc).__name__}: {exc}")
                )
                print(f"FAIL  {full}")
                print(f"      unexpected {type(exc).__name__}: {exc}")
                if self.fail_fast:
                    self._stop = True
        else:
            dt_ms = (time.monotonic() - t0) * 1000.0
            detail = f"{dt_ms:.1f}ms" if self.verbose else ""
            with self._lock:
                self.outcomes.append(TestOutcome(category, name, passed=True, detail=detail))
                if self.verbose:
                    print(f"PASS  {full} ({detail})")


# ---------------------------------------------------------------------------
# Assertions & filesystem helpers
# ---------------------------------------------------------------------------

def assert_eq(actual: object, expected: object, ctx: str = "") -> None:
    if actual != expected:
        prefix = f"{ctx}: " if ctx else ""
        diff: list[str] = []
        if isinstance(actual, list) and isinstance(expected, list):
            diff = list(
                difflib.unified_diff(
                    [str(x) for x in expected],
                    [str(x) for x in actual],
                    fromfile="expected",
                    tofile="actual",
                    lineterm="",
                )
            )
        raise TestFailure(f"{prefix}expected {expected!r}, got {actual!r}", diff)


def assert_true(cond: bool, msg: str = "assertion failed") -> None:
    if not cond:
        raise TestFailure(msg)


def assert_rc(res: RunResult, expected_rc: int, ctx: str = "") -> None:
    if res.rc != expected_rc:
        stderr_txt = res.stderr.decode("utf-8", errors="replace").strip()
        prefix = f"{ctx}: " if ctx else ""
        raise TestFailure(
            f"{prefix}expected rc={expected_rc}, got rc={res.rc} (stderr={stderr_txt!r})"
        )


def assert_lines(res: RunResult, expected: list[str], ctx: str = "", rc: int = 0) -> None:
    assert_rc(res, rc, ctx)
    actual = res.lines()
    exp_sorted = sorted(expected)
    if actual != exp_sorted:
        diff = list(
            difflib.unified_diff(exp_sorted, actual, fromfile="expected", tofile="actual", lineterm="")
        )
        prefix = f"{ctx}: " if ctx else ""
        raise TestFailure(
            f"{prefix}output lines mismatch (expected {len(exp_sorted)}, got {len(actual)})",
            diff,
        )


def assert_error(
    res: RunResult,
    expected_rc: int,
    ctx: str = "",
    require_stderr: bool = True,
) -> None:
    assert_rc(res, expected_rc, ctx)
    if res.stdout:
        raise TestFailure(f"{ctx}: expected empty stdout, got {res.stdout[:200]!r}")
    if require_stderr and not res.stderr:
        raise TestFailure(f"{ctx}: expected non-empty stderr, got empty")


def mk_temp_dir(prefix: str) -> str:
    return os.path.realpath(tempfile.mkdtemp(prefix=prefix))


def write_file(root: str, rel: str, content: bytes | str = b"x") -> str:
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = content.encode("utf-8") if isinstance(content, str) else content
    with open(path, "wb") as f:
        f.write(data)
    return path


def mkdir_p(root: str, rel: str) -> str:
    path = os.path.join(root, rel)
    os.makedirs(path, exist_ok=True)
    return path


def run_git(repo: str, *args: str, input_bytes: Optional[bytes] = None) -> bytes:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/sbin:/sbin"),
        "HOME": repo,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_AUTHOR_NAME": "cfd-test",
        "GIT_AUTHOR_EMAIL": "cfd-test@example.com",
        "GIT_COMMITTER_NAME": "cfd-test",
        "GIT_COMMITTER_EMAIL": "cfd-test@example.com",
    }
    proc = subprocess.run(
        ["git", "-C", repo, *args],
        env=env,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return proc.stdout


# ---------------------------------------------------------------------------
# Category 1: Core Search & Path Formatting (12 tests)
# ---------------------------------------------------------------------------

def suite_core_paths(h: Harness) -> None:
    cat = "core_paths"

    root = mk_temp_dir("cfd_core_")
    try:
        mkdir_p(root, "a/b/c")
        mkdir_p(root, "other")
        write_file(root, "a/fileA", "a")
        write_file(root, "a/b/fileB", "b")
        write_file(root, "a/b/c/fileC", "c")
        write_file(root, "a/-file", "d")
        write_file(root, "other/x.txt", "x")
        mkdir_p(root, "-")
        write_file(root, "-/foo", "f")

        a_dir = os.path.join(root, "a")
        other_dir = os.path.join(root, "other")

        h.test(
            cat,
            "empty_pattern_default_vs_explicit_dot",
            lambda: (
                assert_lines(
                    h.run([], cwd=a_dir),
                    ["./-file", "b/", "b/c/", "b/c/fileC", "b/fileB", "fileA"],
                    "implicit cwd",
                ),
                assert_lines(
                    h.run(["", "."], cwd=a_dir),
                    ["./-file", "./b/", "./b/c/", "./b/c/fileC", "./b/fileB", "./fileA"],
                    "explicit dot",
                ),
            ),
        )

        def t_strip_cwd_modes() -> None:
            assert_lines(h.run(["--strip-cwd-prefix=auto", "-t", "f"], cwd=a_dir), ["./-file", "b/c/fileC", "b/fileB", "fileA"], "auto")
            assert_lines(h.run(["--strip-cwd-prefix=never", "-t", "f"], cwd=a_dir), ["./-file", "./b/c/fileC", "./b/fileB", "./fileA"], "never")
            assert_lines(h.run(["--strip-cwd-prefix=always", "-t", "f"], cwd=a_dir), ["./-file", "b/c/fileC", "b/fileB", "fileA"], "always")

        h.test(cat, "strip_cwd_prefix_auto_always_never", t_strip_cwd_modes)

        def t_strip_cwd_search_path() -> None:
            for path_args in [["--search-path=.", "--search-path=b/c"], ["", ".", "b/c"]]:
                base = ["-C", a_dir, "-t", "f", "-E", "b", *path_args]
                assert_lines(h.run(base), ["./-file", "./fileA", "b/c/fileC"], f"default {path_args}")
                assert_lines(h.run([*base, "--strip-cwd-prefix=always"]), ["./-file", "fileA", "b/c/fileC"], f"always {path_args}")
                res0 = h.run([*base, "--strip-cwd-prefix", "-0"])
                assert_rc(res0, 0, "strip -0")
                assert_eq(res0.nul_records(), ["./-file", "b/c/fileC", "fileA"], "strip -0 records")

        h.test(cat, "strip_cwd_prefix_with_search_path", t_strip_cwd_search_path)

        h.test(
            cat,
            "leading_dash_file_and_single_dash_root",
            lambda: (
                assert_lines(h.run(["--strip-cwd-prefix", "-t", "f", "file"], cwd=a_dir), ["./-file", "b/c/fileC", "b/fileB", "fileA"]),
                assert_lines(h.run([".", "-"], cwd=root), ["./-/foo"], "single-dash root"),
            ),
        )

        h.test(
            cat,
            "absolute_and_relative_path",
            lambda: (
                assert_lines(h.run(["-a", "-t", "f", "fileA"], cwd=a_dir), [os.path.join(a_dir, "fileA")], "-a"),
                assert_lines(h.run(["--absolute-path", "--relative-path", "-t", "f", "fileA"], cwd=a_dir), ["fileA"], "--relative-path"),
            ),
        )

        h.test(
            cat,
            "base_directory_flag",
            lambda: (
                assert_lines(h.run(["-C", a_dir, "-t", "f", "fileA"]), ["fileA"], "-C implicit"),
                assert_lines(h.run(["--base-directory", a_dir, "-t", "f", "fileA", "."]), ["./fileA"], "--base-directory dot"),
            ),
        )

        h.test(
            cat,
            "search_path_flag",
            lambda: (
                assert_lines(h.run(["-C", root, "--search-path", "other", "-t", "f"]), ["other/x.txt"]),
                assert_lines(h.run(["-C", a_dir, "--search-path", ".", "-t", "f", "fileA"]), ["./fileA"]),
            ),
        )

        h.test(
            cat,
            "path_separator_custom",
            lambda: (
                assert_lines(h.run(["-C", a_dir, "--path-separator", ":", "-t", "f", "fileC"]), ["b:c:fileC"], "colon sep"),
                assert_lines(h.run(["-C", a_dir, "--path-separator", "|", "-t", "f", "-F", "--", "-file"]), [".|-file"], "pipe sep leading-dash"),
            ),
        )

        def t_print0() -> None:
            res = h.run(["-0", "-t", "f"], cwd=a_dir)
            assert_rc(res, 0)
            assert_eq(res.stdout.count(b"\x00"), 4, "nul count")
            assert_eq(res.nul_records(), ["./-file", "./b/c/fileC", "./b/fileB", "./fileA"], "auto -0")
            res_s = h.run(["--strip-cwd-prefix", "--print0", "-t", "f"], cwd=a_dir)
            assert_rc(res_s, 0)
            assert_eq(res_s.nul_records(), ["./-file", "b/c/fileC", "b/fileB", "fileA"], "strip -0")

        h.test(cat, "print0_nul_delimited", t_print0)

        h.test(
            cat,
            "multi_root_all_valid",
            lambda: assert_lines(
                h.run(["-t", "f", "", os.path.join(a_dir, "b/c"), other_dir]),
                [os.path.join(a_dir, "b/c/fileC"), os.path.join(other_dir, "x.txt")],
            ),
        )

        h.test(
            cat,
            "missing_root_alone_exits_1",
            lambda: assert_error(h.run(["", os.path.join(root, "does_not_exist")]), 1, "missing root"),
        )

        def t_missing_beside_valid() -> None:
            res = h.run(["-t", "f", "", other_dir, os.path.join(root, "does_not_exist")])
            assert_lines(res, [os.path.join(other_dir, "x.txt")], "valid+missing", rc=0)
            assert_true(bool(res.stderr), "expected stderr warning")

        h.test(cat, "missing_root_beside_valid_exits_0", t_missing_beside_valid)

        def t_regular_file_root() -> None:
            fpath = os.path.join(other_dir, "x.txt")
            assert_error(h.run(["", fpath]), 1, "file root")
            assert_error(h.run(["-d", "0", "", fpath]), 1, "file root -d 0")
            res = h.run(["-t", "f", "", other_dir, fpath])
            assert_lines(res, [fpath], "valid dir + file root", rc=0)
            assert_true(bool(res.stderr), "expected stderr warning")

        h.test(cat, "regular_file_root_exits_1", t_regular_file_root)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Category 2: Patterns, Case Sensitivity, Unicode, --and, -p (16 tests)
# ---------------------------------------------------------------------------

def suite_patterns(h: Harness) -> None:
    cat = "patterns"

    root = mk_temp_dir("cfd_pat_")
    try:
        mkdir_p(root, "one/two")
        mkdir_p(root, "src/nested")
        mkdir_p(root, "inline")
        for f in [
            "a.foo",
            "one/b.foo",
            "one/two/c.foo",
            "one/two/C.Foo2",
            "src/main.rs",
            "src/nested/deep.rs",
            "literal_[0-9].txt",
            "foo",
            "foobar",
            "foo.txt",
            "inline/foo-bar-1",
            "inline/foo-BAR-2",
            "inline/FOO-BAR-3",
            "gen.c",
            "gen.h",
            "lib.a",
            "mod.o",
            "[",
            ".gitignore",
            "café.txt",
            "\u212a\u00e9.txt",  # Kelvin sign U+212A + é
            "\u017f\u00e9.txt",  # Long s U+017F + é
            "αβγ",
            "１２３",
            "hello world",
            "\u00a0",
        ]:
            write_file(root, f, "x")

        inline_dir = os.path.join(root, "inline")

        h.test(
            cat,
            "regex_basic_and_case_sensitive",
            lambda: (
                assert_lines(h.run(["-C", root, "-t", "f", r"^[a-c]\.foo"]), ["a.foo", "one/b.foo", "one/two/C.Foo2", "one/two/c.foo"]),
                assert_lines(h.run(["-C", root, "-s", "-t", "f", r"^[a-c]\.foo"]), ["a.foo", "one/b.foo", "one/two/c.foo"]),
            ),
        )

        h.test(
            cat,
            "fixed_strings_literal",
            lambda: (
                assert_lines(h.run(["-C", root, "-F", "[0-9]"]), ["literal_[0-9].txt"]),
                assert_lines(h.run(["-C", root, "--fixed-strings", "foo."]), ["foo.txt"]),
            ),
        )

        h.test(
            cat,
            "glob_braces_brackets_and_escaped",
            lambda: (
                assert_lines(h.run(["-C", root, "-g", "*.{c,h}"]), ["gen.c", "gen.h"], "brace"),
                assert_lines(h.run(["-C", root, "-g", "*.[oa]"]), ["lib.a", "mod.o"], "bracket"),
                assert_lines(h.run(["-C", root, "-g", "[[]"]), ["["], "literal bracket"),
            ),
        )

        h.test(
            cat,
            "glob_malformed_exits_1",
            lambda: [assert_error(h.run(["-C", root, "-g", bad]), 1, f"bad glob {bad!r}") for bad in ["[", "[z-a]", "{"]],
        )

        h.test(
            cat,
            "exact_and_regex_undoing_glob",
            lambda: (
                assert_lines(h.run(["-C", root, "--exact", "foo"]), ["foo"]),
                assert_lines(h.run(["-C", root, "-g", "--regex", "^fo+bar$"]), ["foobar"]),
                assert_lines(h.run(["-C", root, "--regex", "-g", "fo+bar"]), []),
            ),
        )

        h.test(
            cat,
            "smart_case_literal_vs_escape_sequences",
            lambda: (
                assert_lines(h.run(["-C", root, "c.foo"]), ["one/two/C.Foo2", "one/two/c.foo"], "lower smart"),
                assert_lines(h.run(["-C", root, "C.Foo"]), ["one/two/C.Foo2"], "upper smart"),
                # Only literal uppercase chars trigger case sensitivity; \A escape does not
                assert_lines(h.run(["-C", root, r"\Ac\.foo"]), ["one/two/C.Foo2", "one/two/c.foo"], r"\Ac stays CI"),
                assert_lines(h.run(["-C", root, r"\AC"]), ["one/two/C.Foo2"], r"\AC is CS"),
            ),
        )

        def t_smart_case_inline_and() -> None:
            all3 = ["FOO-BAR-3", "foo-BAR-2", "foo-bar-1"]
            assert_lines(h.run(["-C", inline_dir, "(?i)foo", "--and", "bar"]), all3, "(?i)foo --and bar")
            assert_lines(h.run(["-C", inline_dir, "(?i)Foo", "--and", "bar"]), ["foo-bar-1"], "(?i)Foo --and bar")
            assert_lines(h.run(["-C", inline_dir, "-s", "(?i)foo", "--and", "bar"]), ["foo-bar-1"], "-s (?i)foo")
            assert_lines(h.run(["-C", inline_dir, "-i", "(?i)Foo", "--and", "bar"]), all3, "-i (?i)Foo")

        h.test(cat, "smart_case_inline_flags_with_and", t_smart_case_inline_and)

        h.test(
            cat,
            "case_flags_last_wins",
            lambda: (
                assert_lines(h.run(["-C", root, "-s", "-i", "C.FOO"]), ["one/two/C.Foo2", "one/two/c.foo"]),
                assert_lines(h.run(["-C", root, "-i", "-s", "c.foo"]), ["one/two/c.foo"]),
            ),
        )

        h.test(
            cat,
            "unicode_case_folding",
            lambda: (
                assert_lines(h.run(["-C", root, "-i", "CAFÉ"]), ["café.txt"], "CAFÉ"),
                assert_lines(h.run(["-C", root, "-i", "k\u00e9"]), ["\u212a\u00e9.txt"], "Kelvin U+212A"),
                assert_lines(h.run(["-C", root, "-i", "s\u00e9"]), ["\u017f\u00e9.txt"], "long s U+017F"),
            ),
        )

        def t_unicode_classes() -> None:
            res_w = h.run(["-C", root, "-t", "f", r"^\w+$"])
            assert_rc(res_w, 0)
            w_set = set(res_w.lines())
            for expected in ["αβγ", "１２３", "foo", "foobar"]:
                assert_true(expected in w_set, f"{expected!r} missing from ^\\w+$")
            assert_true("hello world" not in w_set and "[" not in w_set, "non-word matched ^\\w+$")
            assert_lines(h.run(["-C", root, "-t", "f", r"^\d+$"]), ["１２３"], r"^\d+$")
            assert_lines(h.run(["-C", root, "-t", "f", "-i", r"^\D+$", "--and", "１"]), [], r"-i \D")
            assert_lines(h.run(["-C", root, "-t", "f", "-i", r"^\W+$", "--and", "α"]), [], r"-i \W")
            assert_lines(h.run(["-C", root, "-t", "f", "-i", r"\S", "--and", "\u00a0"]), [], r"-i \S")

        h.test(cat, "unicode_regex_classes", t_unicode_classes)

        def t_lookaround() -> None:
            for pat in ["(?!a)", "(?=a)"]:
                assert_error(h.run(["-C", root, pat]), 2, f"lookaround {pat}")
            assert_error(h.run(["-C", root, "--and", "(?!a)", "a"]), 2, "--and lookaround")
            assert_rc(h.run(["-C", root, r"\(?!a"]), 0, "escaped")
            assert_rc(h.run(["-C", root, "[(?!]"]), 0, "char class")
            assert_rc(h.run(["-C", root, "-g", "(?!a)"]), 0, "-g")
            assert_rc(h.run(["-C", root, "-F", "(?!a)"]), 0, "-F")

        h.test(cat, "lookaround_refused_in_regex_only", t_lookaround)

        h.test(
            cat,
            "and_chained_patterns_with_modes",
            lambda: (
                assert_lines(h.run(["-C", inline_dir, "-F", "foo", "--and", "-bar"]), ["FOO-BAR-3", "foo-BAR-2", "foo-bar-1"], "-F --and -bar"),
                assert_lines(h.run(["-C", inline_dir, "-F", "-s", "foo", "--and", "-bar"]), ["foo-bar-1"], "-F -s"),
                assert_lines(h.run(["-C", inline_dir, "-g", "*foo*", "--and", "*-2"]), ["foo-BAR-2"], "-g"),
                assert_lines(h.run(["-C", root, "-e", "rs", "src", "-p", "--and", "nested"]), ["src/nested/deep.rs"], "-e -p"),
                assert_lines(h.run(["-C", root, "-i", "FOO", "--and", "TXT"]), ["foo.txt"], "-i"),
            ),
        )

        h.test(
            cat,
            "full_path_matches_abs_prints_relative",
            lambda: (
                assert_lines(h.run(["-d", "1", "-t", "f", "-p", "-F", f"{root}/foo.txt"], cwd=root), ["foo.txt"]),
                assert_lines(h.run(["-p", r"^\."], cwd=root), []),
            ),
        )

        h.test(
            cat,
            "full_path_glob_double_star",
            lambda: (
                assert_lines(h.run(["-C", root, "-p", "-g", "**/src/*.rs"]), ["src/main.rs"]),
                assert_lines(h.run(["-p", "-g", f"{root}/src/*.rs", root]), [os.path.join(root, "src/main.rs")]),
            ),
        )

        h.test(
            cat,
            "leaf_slash_refused_without_full_path",
            lambda: (
                assert_error(h.run(["-C", root, "src/main"]), 1, "primary '/'"),
                assert_error(h.run(["-C", root, "main", "--and", "src/main"]), 1, "--and '/'"),
                assert_lines(h.run(["-C", root, "-p", "src/main"]), ["src/main.rs"], "with -p"),
            ),
        )

        h.test(
            cat,
            "leading_dot_pattern_refused_without_hidden",
            lambda: (
                assert_error(h.run(["-C", root, r"^\.gitignore"]), 1, "regex dot"),
                assert_error(h.run(["-C", root, "-g", ".gitignore"]), 1, "glob dot"),
                assert_lines(h.run(["-C", root, "-H", r"^\.gitignore"]), [".gitignore"]),
                assert_lines(h.run(["-C", root, "-H", "-g", ".gitignore"]), [".gitignore"]),
            ),
        )
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Category 3: Extensions (-e) (5 tests)
# ---------------------------------------------------------------------------

def suite_extensions(h: Harness) -> None:
    cat = "extensions"

    root = mk_temp_dir("cfd_ext_")
    try:
        for f in [
            "a.rs",
            "b.RS",
            "c.md",
            "d.bar.baz",
            "e.tar.gz",
            "f.TAR.GZ",
            ".hidden.rs",
            ".rs",
            "..rs",
            ".a.tar.gz",
            ".tar.gz",
            "nodot",
            "trailing.",
            "foo.é",
            "sub/g.Rs",
        ]:
            write_file(root, f, "x")

        h.test(
            cat,
            "single_repeatable_and_leading_dot",
            lambda: (
                assert_lines(h.run(["-C", root, "-t", "f", "-e", "rs"]), ["a.rs", "b.RS", "sub/g.Rs"]),
                assert_lines(h.run(["-C", root, "-t", "f", "-e", ".rs", "-e", "..md"]), ["a.rs", "b.RS", "c.md", "sub/g.Rs"]),
            ),
        )

        h.test(
            cat,
            "case_folding_under_case_sensitive",
            lambda: assert_lines(h.run(["-C", root, "-s", "-t", "f", "--extension=RS"]), ["a.rs", "b.RS", "sub/g.Rs"]),
        )

        h.test(
            cat,
            "compound_multidot_extensions",
            lambda: (
                assert_lines(h.run(["-C", root, "-t", "f", "-e", "bar.baz"]), ["d.bar.baz"]),
                assert_lines(h.run(["-C", root, "-u", "-t", "f", "-e", ".tar.gz"]), [".a.tar.gz", "e.tar.gz", "f.TAR.GZ"]),
                assert_lines(h.run(["-C", root, "-u", "-t", "f", "-e", "a.tar.gz"]), []),
            ),
        )

        h.test(
            cat,
            "dotfiles_and_empty_extension",
            lambda: (
                # .rs has no stem (excluded); ..rs and .hidden.rs have a stem before .rs (included)
                assert_lines(h.run(["-C", root, "-u", "-t", "f", "-e", "rs"]), ["..rs", ".hidden.rs", "a.rs", "b.RS", "sub/g.Rs"]),
                assert_lines(h.run(["-C", root, "-t", "f", "-e", ""]), ["trailing."]),
                assert_lines(h.run(["-C", root, "-t", "f", "-e", "."]), ["trailing."]),
            ),
        )

        h.test(
            cat,
            "non_ascii_utf8_extension",
            lambda: assert_lines(h.run(["-C", root, "-t", "f", "-e", "é"]), ["foo.é"]),
        )
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Category 4: File Types (-t) (7 tests)
# ---------------------------------------------------------------------------

def suite_types(h: Harness) -> None:
    cat = "types"

    root = mk_temp_dir("cfd_types_")
    sock_dir = mk_temp_dir("cfd_sk_")
    sock_obj: Optional[socket.socket] = None
    try:
        mkdir_p(root, "empty_d")
        mkdir_p(root, "full_d")
        write_file(root, "full_d/hit.txt", "x")
        p_exec = write_file(root, "exec.sh", "#!/bin/sh\n")
        write_file(root, "plain.txt", "x")
        write_file(root, "empty.txt", b"")
        p_eexec = write_file(root, "empty_exec.sh", b"")
        os.chmod(p_exec, 0o755)
        os.chmod(p_eexec, 0o755)
        os.symlink("exec.sh", os.path.join(root, "link_exec"))
        os.symlink("no_such_target", os.path.join(root, "link_broken"))
        os.mkfifo(os.path.join(root, "afifo"), 0o600)

        sock_path = os.path.join(sock_dir, "s")
        sock_obj = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock_obj.bind(sock_path)

        h.test(
            cat,
            "basic_types_f_d_l",
            lambda: (
                assert_lines(h.run(["-C", root, "-t", "f"]), ["empty.txt", "empty_exec.sh", "exec.sh", "full_d/hit.txt", "plain.txt"]),
                assert_lines(h.run(["-C", root, "-t", "directory"]), ["empty_d/", "full_d/"]),
                assert_lines(h.run(["-C", root, "-t", "symlink"]), ["link_broken", "link_exec"]),
            ),
        )

        def t_exec_access() -> None:
            d = mk_temp_dir("cfd_exec_acc_")
            try:
                for fname, mode in [("norm_755", 0o755), ("world_111", 0o111), ("other_641", 0o641), ("grp_010", 0o010)]:
                    os.chmod(write_file(d, fname, ""), mode)
                expected = ["grp_010", "norm_755", "other_641", "world_111"] if os.geteuid() == 0 else ["norm_755", "world_111"]
                assert_lines(h.run(["-C", d, "-j", "1", "-t", "x"]), expected, "-j 1")
                assert_lines(h.run(["-C", d, "-j", "4", "-t", "x"]), expected, "-j 4")
            finally:
                for fname in ["norm_755", "world_111", "other_641", "grp_010"]:
                    p = os.path.join(d, fname)
                    if os.path.exists(p):
                        os.chmod(p, 0o644)
                shutil.rmtree(d, ignore_errors=True)

        h.test(cat, "executable_effective_user_access", t_exec_access)

        h.test(
            cat,
            "empty_files_and_dirs",
            lambda: (
                assert_lines(h.run(["-C", root, "-t", "e"]), ["empty.txt", "empty_d/", "empty_exec.sh"]),
                assert_lines(h.run(["-C", root, "-t", "f", "-t", "e"]), ["empty.txt", "empty_exec.sh"]),
                assert_lines(h.run(["-C", root, "-t", "d", "-t", "e"]), ["empty_d/"]),
            ),
        )

        h.test(
            cat,
            "fifo_pipe",
            lambda: (
                assert_lines(h.run(["-C", root, "-t", "p"]), ["afifo"]),
                assert_lines(h.run(["-C", root, "-t", "pipe"]), ["afifo"]),
            ),
        )

        h.test(
            cat,
            "unix_socket",
            lambda: (
                assert_lines(h.run(["-C", sock_dir, "-t", "s"]), ["s"]),
                assert_lines(h.run(["-C", sock_dir, "-t", "socket"]), ["s"]),
            ),
        )

        def t_unioned() -> None:
            exp_el = ["empty.txt", "empty_d/", "empty_exec.sh", "link_broken", "link_exec"]
            exp_xl = ["empty_exec.sh", "exec.sh", "link_broken", "link_exec"]
            assert_lines(h.run(["-C", root, "-j", "1", "-t", "e", "-t", "l"]), exp_el, "-t e -t l")
            assert_lines(h.run(["-C", root, "-j", "4", "-t", "l", "-t", "e"]), exp_el, "-t l -t e")
            assert_lines(h.run(["-C", root, "-j", "1", "-t", "x", "-t", "l"]), exp_xl, "-t x -t l")
            assert_lines(h.run(["-C", root, "-j", "4", "-t", "l", "-t", "x"]), exp_xl, "-t l -t x")
            assert_lines(h.run(["-C", root, "-t", "x", "-t", "e"]), ["empty_exec.sh"], "-t x -t e")

        h.test(cat, "unioned_types_with_broken_symlink", t_unioned)

        h.test(
            cat,
            "char_device_dev_null",
            lambda: assert_lines(h.run(["-d", "1", "-t", "c", "^null$", "/dev"]), ["/dev/null"]),
        )
    finally:
        if sock_obj is not None:
            sock_obj.close()
        shutil.rmtree(sock_dir, ignore_errors=True)
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Category 5: Ignores & Excludes (14 tests)
# ---------------------------------------------------------------------------

def suite_ignores_excludes(h: Harness) -> None:
    cat = "ignores_excludes"

    def t_layered_precedence() -> None:
        root = mk_temp_dir("cfd_ig_tier_")
        try:
            mkdir_p(root, ".git/info")
            mkdir_p(root, "build")
            mkdir_p(root, "sub")
            write_file(root, ".git/info/exclude", "scratch.txt\n")
            write_file(root, ".gitignore", "*.log\n!keep.log\nbuild/\nover_ig.tmp\n")
            write_file(root, ".ignore", "*.bak\n!keep.bak\n!over_ig.tmp\nover_fd.dat\n")
            write_file(root, ".fdignore", "!over_fd.dat\n!build/\nfd_only.txt\n/anchored.txt\n")
            for f in [
                "a.log", "keep.log", "scratch.txt", "build/x.rs", "over_ig.tmp",
                "drop.bak", "keep.bak", "over_fd.dat", "fd_only.txt",
                "anchored.txt", "sub/anchored.txt", "plain.txt",
            ]:
                write_file(root, f, "x")
            assert_lines(
                h.run(["-C", root, "-t", "f"]),
                ["build/x.rs", "keep.bak", "keep.log", "over_fd.dat", "over_ig.tmp", "plain.txt", "sub/anchored.txt"],
            )
        finally:
            shutil.rmtree(root, ignore_errors=True)

    h.test(cat, "layered_7_tier_precedence_and_revivals", t_layered_precedence)

    def t_ancestor_ignores() -> None:
        outer = mk_temp_dir("cfd_ig_anc_")
        try:
            mkdir_p(outer, ".git")
            child = mkdir_p(outer, "inner/sub")
            write_file(outer, ".gitignore", "*.anc_git\n")
            write_file(outer, ".fdignore", "*.o\n*.bb\n")
            write_file(outer, "inner/.fdignore", "!keep.o\n")
            for f in ["x.anc_git", "drop.o", "keep.o", "drop.bb", "ok.txt"]:
                write_file(child, f, "x")
            assert_lines(h.run(["-C", child, "-t", "f"]), ["keep.o", "ok.txt"], "inherited & overridden")
            assert_lines(h.run(["-C", child, "--no-ignore-parent", "-t", "f"]), ["drop.bb", "drop.o", "keep.o", "ok.txt", "x.anc_git"], "--no-ignore-parent")
            assert_lines(h.run(["-C", child, "--no-ignore-parent", "--ignore-parent", "-t", "f"]), ["keep.o", "ok.txt"], "--ignore-parent")
        finally:
            shutil.rmtree(outer, ignore_errors=True)

    h.test(cat, "ancestor_ignores_and_no_ignore_parent", t_ancestor_ignores)

    def t_global_gitignore() -> None:
        root = mk_temp_dir("cfd_ig_globgit_")
        try:
            home = mkdir_p(root, "home")
            xdg = mkdir_p(root, "xdg")
            repo = mkdir_p(root, "repo")
            plain = mkdir_p(root, "plain")
            mkdir_p(home, ".config/git")
            mkdir_p(xdg, "git")
            mkdir_p(repo, ".git")
            write_file(home, ".config/git/ignore", "*.home\n*.swp\n")
            write_file(xdg, "git/ignore", "*.swp\n")
            write_file(home, ".my_excludes", "*.bak\n")
            for d in [repo, plain]:
                for f in ["a.home", "b.swp", "c.bak", "keep.txt"]:
                    write_file(d, f, "x")

            assert_lines(h.run(["-C", repo, "-t", "f"], env={"HOME": home, "XDG_CONFIG_HOME": None, "GIT_CONFIG_GLOBAL": None}), ["c.bak", "keep.txt"], "HOME")
            assert_lines(h.run(["-C", repo, "-t", "f"], env={"HOME": home, "XDG_CONFIG_HOME": xdg, "GIT_CONFIG_GLOBAL": None}), ["a.home", "c.bak", "keep.txt"], "XDG")
            write_file(home, ".gitconfig", "[core]\n\texcludesFile = ~/.my_excludes\n")
            assert_lines(h.run(["-C", repo, "-t", "f"], env={"HOME": home, "XDG_CONFIG_HOME": xdg, "GIT_CONFIG_GLOBAL": None}), ["a.home", "b.swp", "keep.txt"], "gitconfig")
            assert_lines(h.run(["-C", plain, "-t", "f"], env={"HOME": home, "XDG_CONFIG_HOME": xdg, "GIT_CONFIG_GLOBAL": None}), ["a.home", "b.swp", "c.bak", "keep.txt"], "plain")
        finally:
            shutil.rmtree(root, ignore_errors=True)

    h.test(cat, "global_gitignore_home_xdg_gitconfig", t_global_gitignore)

    def t_global_fd_ignore() -> None:
        root = mk_temp_dir("cfd_ig_globfd_")
        try:
            xdg = mkdir_p(root, "xdg")
            work = mkdir_p(root, "work")
            mkdir_p(work, ".git")
            write_file(xdg, "fd/ignore", "glob_drop/\n")
            write_file(work, ".gitignore", "local.log\n")
            write_file(work, "glob_drop/a.txt", "x")
            write_file(work, "local.log", "x")
            write_file(work, "keep.txt", "x")
            env = {"XDG_CONFIG_HOME": xdg}
            assert_lines(h.run(["-C", work, "-t", "f"], env=env), ["keep.txt"], "global fd/ignore")
            assert_lines(h.run(["-C", work, "--no-global-ignore-file", "-t", "f"], env=env), ["glob_drop/a.txt", "keep.txt"], "--no-global-ignore-file")
            assert_lines(h.run(["-C", work, "--no-ignore", "-t", "f"], env=env), ["glob_drop/a.txt", "keep.txt", "local.log"], "--no-ignore")
        finally:
            shutil.rmtree(root, ignore_errors=True)

    h.test(cat, "global_fd_ignore_and_no_global_ignore_file", t_global_fd_ignore)

    def t_no_ignore_and_vcs() -> None:
        root = mk_temp_dir("cfd_ig_vcs_")
        try:
            mkdir_p(root, ".git")
            write_file(root, ".gitignore", "a.log\n")
            write_file(root, ".ignore", "b.ign\n")
            write_file(root, ".fdignore", "c.fd\n")
            for f in ["a.log", "b.ign", "c.fd", "keep.txt"]:
                write_file(root, f, "x")
            assert_lines(h.run(["-C", root, "-t", "f", "--no-ignore-vcs"]), ["a.log", "keep.txt"])
            assert_lines(h.run(["-C", root, "-t", "f", "--no-ignore-vcs", "--ignore-vcs"]), ["keep.txt"])
            assert_lines(h.run(["-C", root, "-t", "f", "-I"]), ["a.log", "b.ign", "c.fd", "keep.txt"])
        finally:
            shutil.rmtree(root, ignore_errors=True)

    h.test(cat, "no_ignore_and_no_ignore_vcs", t_no_ignore_and_vcs)

    def t_no_require_git() -> None:
        root = mk_temp_dir("cfd_ig_reqgit_")
        try:
            write_file(root, ".gitignore", "skip.txt\n")
            write_file(root, "skip.txt", "x")
            write_file(root, "keep.txt", "x")
            assert_lines(h.run(["-C", root, "-t", "f"]), ["keep.txt", "skip.txt"])
            assert_lines(h.run(["-C", root, "-t", "f", "--no-require-git"]), ["keep.txt"])
            assert_lines(h.run(["-C", root, "-t", "f", "--no-require-git", "--require-git"]), ["keep.txt", "skip.txt"])
        finally:
            shutil.rmtree(root, ignore_errors=True)

    h.test(cat, "no_require_git_outside_repo", t_no_require_git)

    def t_ignore_file() -> None:
        root = mk_temp_dir("cfd_ig_file_")
        try:
            mkdir_p(root, "sub/deep")
            write_file(root, "sub/keep.txt", "")
            write_file(root, "sub/x.txt", "")
            write_file(root, "sub/.hid", "")
            write_file(root, "sub/deep/drop.txt", "")
            rules_anc = write_file(root, "anc.ig", "/sub/x.txt\n")
            assert_lines(
                h.run(["-C", root, "--ignore-file", rules_anc, "-t", "f", "", "sub"]),
                ["sub/deep/drop.txt", "sub/keep.txt"],
                "CWD anchoring of /sub/x.txt",
            )
            # With -I --ignore-file: 'drop.txt' still applies in child dirs and '!/sub/.hid' whitelists hidden entry
            rules_wl = write_file(root, "wl.ig", "drop.txt\n!/sub/.hid\n")
            assert_lines(
                h.run(["-C", root, "-I", "--ignore-file", rules_wl, "-t", "f", "", "sub"]),
                ["sub/.hid", "sub/keep.txt", "sub/x.txt"],
                "-I --ignore-file ! whitelist and child rules",
            )
        finally:
            shutil.rmtree(root, ignore_errors=True)

    h.test(cat, "ignore_file_cwd_anchoring_and_whitelist", t_ignore_file)

    def t_ignore_contain() -> None:
        root = mk_temp_dir("cfd_ig_contain_")
        try:
            cache = mkdir_p(root, "cache/sub")
            write_file(root, "cache/CACHEDIR.TAG", "")
            write_file(cache, "nope.txt", "")
            write_file(root, "include/ok.txt", "")
            write_file(root, "top.txt", "")
            assert_lines(h.run(["-C", root, "--ignore-contain", "CACHEDIR.TAG"]), ["include/", "include/ok.txt", "top.txt"])
            assert_lines(h.run(["-C", root, "--ignore-contain", "CACHEDIR.TAG", "--min-depth", "2"]), ["include/ok.txt"])
            assert_lines(h.run(["-C", os.path.join(root, "cache"), "--ignore-contain", "CACHEDIR.TAG"]), [])
        finally:
            shutil.rmtree(root, ignore_errors=True)

    h.test(cat, "ignore_contain_subdir_depth_and_root", t_ignore_contain)

    def t_never_reads_rgignore() -> None:
        root = mk_temp_dir("cfd_ig_rg_")
        try:
            mkdir_p(root, ".git")
            write_file(root, ".rgignore", "*.txt\nsub/\n")
            write_file(root, "sub/.rgignore", "*.log\n")
            write_file(root, "a.txt", "x")
            write_file(root, "sub/b.log", "x")
            assert_lines(h.run(["-C", root, "-t", "f"]), ["a.txt", "sub/b.log"])
        finally:
            shutil.rmtree(root, ignore_errors=True)

    h.test(cat, "never_reads_rgignore", t_never_reads_rgignore)

    def t_unreadable_gitignore() -> None:
        root = mk_temp_dir("cfd_ig_bad_")
        root2 = mk_temp_dir("cfd_ig_prunebad_")
        try:
            mkdir_p(root, ".git")
            mkdir_p(root, ".gitignore")
            write_file(root, "ok.txt", "x")
            res = h.run(["-C", root, "--show-errors", "-t", "f"])
            assert_lines(res, ["ok.txt"], "broken .gitignore", rc=0)
            assert_true(bool(res.stderr), "expected --show-errors warning")

            mkdir_p(root2, ".git")
            mkdir_p(root2, "node_modules/pkg/.gitignore")
            write_file(root2, ".fdignore", "node_modules/\n")
            write_file(root2, "top.txt", "x")
            res2 = h.run(["-C", root2, "--show-errors", "-t", "f"])
            assert_lines(res2, ["top.txt"], "pruned broken ignore", rc=0)
            assert_eq(res2.stderr, b"", "pruned dir must not warn")
        finally:
            shutil.rmtree(root, ignore_errors=True)
            shutil.rmtree(root2, ignore_errors=True)

    h.test(cat, "unreadable_gitignore_warns_under_show_errors", t_unreadable_gitignore)

    root_e = mk_temp_dir("cfd_excl_")
    try:
        mkdir_p(root_e, ".git")
        write_file(root_e, ".gitignore", "*.log\n")
        write_file(root_e, "build/a.txt", "x")
        write_file(root_e, "sub/build", "x")
        write_file(root_e, "sub/keep.txt", "x")
        write_file(root_e, "drop.tmp", "x")
        write_file(root_e, "drop.log", "x")
        write_file(root_e, ".hidden.txt", "x")

        h.test(
            cat,
            "exclude_anchored_and_dir_only",
            lambda: (
                assert_lines(h.run(["-C", root_e, "-E", "/build", "-t", "f"]), ["drop.tmp", "sub/build", "sub/keep.txt"]),
                assert_lines(h.run(["-C", root_e, "-E", "build/", "-t", "f"]), ["drop.tmp", "sub/build", "sub/keep.txt"]),
            ),
        )

        h.test(
            cat,
            "exclude_brace_glob",
            lambda: assert_lines(h.run(["-C", root_e, "-E", "*.{tmp,txt}", "-t", "f"]), ["sub/build"]),
        )

        h.test(
            cat,
            "exclude_negation_never_resurrects_gitignored_or_hidden",
            lambda: (
                assert_lines(h.run(["-C", root_e, "-E", "!*.log", "-E", "!.hidden*", "-t", "f"]), ["build/a.txt", "drop.tmp", "sub/build", "sub/keep.txt"]),
                assert_lines(h.run(["-C", root_e, "-E", "*.txt", "-E", "!keep.txt", "-t", "f"]), ["drop.tmp", "sub/build", "sub/keep.txt"]),
            ),
        )

        h.test(
            cat,
            "exclude_malformed_glob_exits_2",
            lambda: assert_error(h.run(["-C", root_e, "-E", "["]), 2, "malformed -E"),
        )
    finally:
        shutil.rmtree(root_e, ignore_errors=True)


# ---------------------------------------------------------------------------
# Category 6: Depth, Hidden, Follow, Prune, Limits (13 tests)
# ---------------------------------------------------------------------------

def suite_depth_hidden_follow_prune(h: Harness) -> None:
    cat = "depth_hidden_follow_prune"

    root = mk_temp_dir("cfd_dhfp_")
    try:
        mkdir_p(root, ".git")
        mkdir_p(root, "a/b/c")
        mkdir_p(root, "match/match")
        write_file(root, ".gitignore", "*.ign\n")
        write_file(root, ".hid", "x")
        write_file(root, "drop.ign", "x")
        write_file(root, "top.txt", "x")
        write_file(root, "a/d2.txt", "x")
        write_file(root, "a/b/d3.txt", "x")
        write_file(root, "a/b/c/d4.txt", "x")
        write_file(root, "match/in1.txt", "x")
        write_file(root, "match/match/in2.txt", "x")

        h.test(
            cat,
            "max_depth_0_1_2_and_last_wins",
            lambda: (
                assert_lines(h.run(["-C", root, "-d", "0"]), []),
                assert_rc(h.run(["-C", root, "-q", "-d", "0"]), 1),
                assert_lines(h.run(["-C", root, "-d", "2", "-d", "0"]), []),
                assert_lines(h.run(["-C", root, "-d", "1", "-t", "f"]), ["top.txt"]),
                assert_lines(h.run(["-C", root, "-d", "2", "-t", "f"]), ["a/d2.txt", "match/in1.txt", "top.txt"]),
            ),
        )

        h.test(
            cat,
            "min_depth_and_exact_depth_with_conflicts",
            lambda: (
                assert_lines(h.run(["-C", root, "--min-depth", "3", "-t", "f"]), ["a/b/c/d4.txt", "a/b/d3.txt", "match/match/in2.txt"]),
                assert_lines(h.run(["-C", root, "--exact-depth", "2", "-t", "f"]), ["a/d2.txt", "match/in1.txt"]),
                assert_error(h.run(["-C", root, "--exact-depth", "2", "-d", "3"]), 2),
                assert_error(h.run(["-C", root, "--exact-depth", "2", "--min-depth", "1"]), 2),
            ),
        )

        def t_deep_300() -> None:
            deep = mk_temp_dir("cfd_deep300_")
            try:
                cur = deep
                for i in range(300):
                    cur = os.path.join(cur, "d")
                    os.mkdir(cur)
                    with open(os.path.join(cur, f"f{i}.txt"), "wb") as f:
                        f.write(b"x")
                r1 = h.run(["--show-errors", "-j", "1", "-t", "f", "", deep])
                r4 = h.run(["--show-errors", "-j", "4", "-t", "f", "", deep])
                assert_rc(r1, 0)
                assert_rc(r4, 0)
                assert_eq(r1.stderr, b"")
                assert_eq(r4.stderr, b"")
                assert_eq(len(r1.lines()), 300)
                assert_eq(r1.lines(), r4.lines())
            finally:
                shutil.rmtree(deep, ignore_errors=True)

        h.test(cat, "deep_tree_300_levels_serial_and_parallel", t_deep_300)

        h.test(
            cat,
            "hidden_no_hidden_and_unrestricted_overrides",
            lambda: (
                assert_lines(h.run(["-C", root, "-d", "1", "-t", "f", "-H"]), [".gitignore", ".hid", "top.txt"]),
                assert_lines(h.run(["-C", root, "-d", "1", "-t", "f", "-H", "--no-hidden"]), ["top.txt"]),
                assert_lines(h.run(["-C", root, "-d", "1", "-t", "f", "-u"]), [".gitignore", ".hid", "drop.ign", "top.txt"]),
                assert_lines(h.run(["-C", root, "-d", "1", "-t", "f", "--no-hidden", "-u"]), ["drop.ign", "top.txt"]),
                assert_lines(h.run(["-C", root, "-d", "1", "-t", "f", "-u", "--ignore"]), [".gitignore", ".hid", "top.txt"]),
                assert_lines(h.run(["-C", root, "-d", "1", "-t", "f", "-u", "--unrestricted=false"]), ["top.txt"]),
            ),
        )

        h.test(
            cat,
            "prune_stops_descent_serial_and_parallel",
            lambda: (
                assert_lines(h.run(["-C", root, "-t", "d", "match"]), ["match/", "match/match/"]),
                assert_lines(h.run(["-C", root, "--prune", "-j", "1", "-t", "d", "match"]), ["match/"]),
                assert_lines(h.run(["-C", root, "--prune", "-j", "4", "-t", "d", "match"]), ["match/"]),
            ),
        )

        h.test(
            cat,
            "prune_conflicts_and_prune_false",
            lambda: (
                assert_error(h.run(["-C", root, "--prune", "-S", "+1b"]), 2),
                assert_error(h.run(["-C", root, "--prune", "--exact-depth", "2"]), 2),
                assert_rc(h.run(["-C", root, "--prune=false", "-S", "+1b"]), 0),
                assert_rc(h.run(["-C", root, "--prune=false", "--exact-depth", "1"]), 0),
            ),
        )

        def t_max_results() -> None:
            all_f = set(h.run(["-C", root, "-t", "f"]).lines())
            for flags, want_n in [
                (["-j", "1", "-1"], 1),
                (["-j", "4", "-1"], 1),
                (["-j", "1", "--max-results", "2"], 2),
                (["-j", "4", "--max-results", "2"], 2),
                (["--max-results", "5", "-1"], 1),
                (["-1", "--max-results", "2"], 2),
            ]:
                res = h.run(["-C", root, *flags, "-t", "f"])
                assert_rc(res, 0, str(flags))
                got = res.raw_lines()
                assert_eq(len(got), want_n, f"{flags} count")
                assert_eq(len(set(got)), want_n, f"{flags} unique")
                assert_true(set(got).issubset(all_f), f"{flags} valid members")

        h.test(cat, "max_results_and_single_result_flag", t_max_results)

        def t_quiet() -> None:
            r0 = h.run(["-C", root, "-q", "top"])
            assert_rc(r0, 0)
            assert_eq(r0.stdout, b"")
            r1 = h.run(["-C", root, "--has-results", "zzz_absent"])
            assert_rc(r1, 1)
            assert_eq(r1.stdout, b"")
            assert_rc(h.run(["-C", root, "-q", "-1", "top"]), 0)
            assert_error(h.run(["-C", root, "-q", "--max-results", "1"]), 2)

        h.test(cat, "quiet_and_has_results_exit_codes", t_quiet)
    finally:
        shutil.rmtree(root, ignore_errors=True)

    d = mk_temp_dir("cfd_follow_")
    try:
        mkdir_p(d, "sub_a")
        write_file(d, "real.txt", "hi")
        write_file(d, "sub_a/in_a.txt", "a")
        os.symlink("real.txt", os.path.join(d, "link_file"))
        os.symlink("sub_a", os.path.join(d, "link_dir"))
        os.symlink("no_such_target", os.path.join(d, "broken_link"))
        os.symlink(d, os.path.join(d, "sub_a/cycle_root"))

        h.test(
            cat,
            "follow_symlinks_dirs_files_broken_and_no_follow",
            lambda: (
                assert_lines(h.run(["-C", d, "-L", "-t", "f"]), ["link_dir/in_a.txt", "link_file", "real.txt", "sub_a/in_a.txt"]),
                assert_lines(h.run(["-C", d, "-L", "-t", "l"]), ["broken_link"]),
                assert_lines(h.run(["-C", d, "-L", "--no-follow", "-t", "l"]), ["broken_link", "link_dir", "link_file", "sub_a/cycle_root"]),
            ),
        )

        def t_follow_cycles() -> None:
            r_s = h.run(["-C", d, "-L", "-j", "1"])
            assert_rc(r_s, 0)
            assert_eq(r_s.stderr, b"")
            r_w = h.run(["-C", d, "-L", "-j", "1", "--show-errors"])
            assert_rc(r_w, 0)
            assert_true(bool(r_w.stderr), "-L --show-errors reports cycle")

        h.test(cat, "follow_cycle_detection_and_show_errors", t_follow_cycles)

        h.test(
            cat,
            "explicit_symlink_root_without_follow",
            lambda: assert_lines(h.run(["-t", "f", "", os.path.join(d, "link_dir")]), [os.path.join(d, "link_dir/in_a.txt")]),
        )

        h.test(
            cat,
            "one_file_system_same_device",
            lambda: assert_lines(h.run(["-C", d, "--one-file-system", "-j", "4", "-t", "f"]), ["real.txt", "sub_a/in_a.txt"]),
        )
    finally:
        shutil.rmtree(d, ignore_errors=True)

    def t_unreadable_dirs() -> None:
        p = mk_temp_dir("cfd_perm_")
        sub_no = os.path.join(p, "locked")
        root_no = mk_temp_dir("cfd_perm_root_")
        try:
            os.makedirs(sub_no, exist_ok=True)
            write_file(p, "ok.txt", "x")
            write_file(sub_no, "hidden_in.txt", "x")
            write_file(root_no, "in_root.txt", "x")
            os.chmod(sub_no, 0o000)
            os.chmod(root_no, 0o000)
            if os.geteuid() != 0:
                r_def = h.run(["-C", p, "-t", "f"])
                assert_lines(r_def, ["ok.txt"], rc=0)
                assert_eq(r_def.stderr, b"")
                r_err = h.run(["-C", p, "--show-errors", "-t", "f"])
                assert_lines(r_err, ["ok.txt"], rc=0)
                assert_true(bool(r_err.stderr))
                assert_error(h.run(["", root_no]), 1)
            else:
                assert_rc(h.run(["-C", p, "-t", "f"]), 0)
        finally:
            os.chmod(sub_no, 0o755)
            os.chmod(root_no, 0o755)
            shutil.rmtree(p, ignore_errors=True)
            shutil.rmtree(root_no, ignore_errors=True)

    h.test(cat, "unreadable_subdir_vs_unreadable_root", t_unreadable_dirs)


# ---------------------------------------------------------------------------
# Category 7: Size, Mtime, Owner (9 tests)
# ---------------------------------------------------------------------------

def suite_size_time_owner(h: Harness) -> None:
    cat = "size_time_owner"

    root_s = mk_temp_dir("cfd_size_")
    try:
        mkdir_p(root_s, "sub")
        write_file(root_s, "a100", b"\x00" * 100)
        write_file(root_s, "b1000", b"\x00" * 1000)
        write_file(root_s, "c1024", b"\x00" * 1024)
        write_file(root_s, "e2000", b"\x00" * 2000)
        os.symlink("c1024", os.path.join(root_s, "link_1024"))

        h.test(
            cat,
            "size_exact_plus_minus_decimal_and_binary",
            lambda: (
                assert_lines(h.run(["-C", root_s, "-S", "100b"]), ["a100"]),
                assert_lines(h.run(["-C", root_s, "-S", "+1k"]), ["b1000", "c1024", "e2000"]),
                assert_lines(h.run(["-C", root_s, "-S", "-1k"]), ["a100", "b1000"]),
                assert_lines(h.run(["-C", root_s, "-S", "1ki"]), ["c1024"]),
                assert_lines(h.run(["-C", root_s, "-S", "-1KiB"]), ["a100", "b1000", "c1024"]),
            ),
        )

        h.test(
            cat,
            "size_conjunction_and_impossible_range",
            lambda: (
                assert_lines(h.run(["-C", root_s, "-S+100b", "--size=-1ki"]), ["a100", "b1000", "c1024"]),
                assert_lines(h.run(["-C", root_s, "-S", "+10k", "-S", "-2b"]), []),
            ),
        )

        h.test(
            cat,
            "size_skips_dirs_and_symlinks_unless_follow",
            lambda: (
                assert_lines(h.run(["-C", root_s, "-S", "+0b", "-t", "d"]), []),
                assert_lines(h.run(["-C", root_s, "-S", "1024b"]), ["c1024"]),
                assert_lines(h.run(["-C", root_s, "-L", "-S", "1024b"]), ["c1024", "link_1024"]),
            ),
        )

        h.test(
            cat,
            "size_invalid_and_unitless_exit_2",
            lambda: (
                assert_error(h.run(["-C", root_s, "-S", "100"]), 2),
                assert_error(h.run(["-C", root_s, "-S", "10x"]), 2),
            ),
        )
    finally:
        shutil.rmtree(root_s, ignore_errors=True)

    root_t = mk_temp_dir("cfd_time_")
    try:
        mkdir_p(root_t, "sub")
        write_file(root_t, "fresh.txt", "x")
        old_p = write_file(root_t, "ancient.txt", "old")
        os.utime(old_p, (1559347200, 1559347200))  # 2019-06-01T00:00:00Z

        h.test(
            cat,
            "changed_within_and_before_durations_fractional",
            lambda: (
                assert_lines(h.run(["-C", root_t, "--changed-within", "1h", "-t", "f"]), ["fresh.txt"]),
                assert_lines(h.run(["-C", root_t, "--changed-within", "1.5h", "-t", "f"]), ["fresh.txt"]),
                assert_lines(h.run(["-C", root_t, "--changed-before", "1h", "-t", "f"]), ["ancient.txt"]),
                assert_lines(h.run(["-C", root_t, "--changed-within", "1h", "-t", "d"]), ["sub/"]),
            ),
        )

        h.test(
            cat,
            "changed_iso_dates_epoch_and_aliases",
            lambda: (
                assert_lines(h.run(["-C", root_t, "--changed-within", "2020-01-01", "-t", "f"]), ["fresh.txt"]),
                assert_lines(h.run(["-C", root_t, "--changed-before", "2020-01-01", "-t", "f"]), ["ancient.txt"]),
                assert_lines(h.run(["-C", root_t, "--changed-within", "@1", "-t", "f"]), ["ancient.txt", "fresh.txt"]),
                assert_lines(h.run(["-C", root_t, "--newer", "1h", "-t", "f"]), ["fresh.txt"]),
                assert_lines(h.run(["-C", root_t, "--older", "1h", "-t", "f"]), ["ancient.txt"]),
                assert_lines(h.run(["-C", root_t, "--changed-after", "2020-01-01", "-t", "f"]), ["fresh.txt"]),
                assert_lines(h.run(["-C", root_t, "--change-newer-than", "2020-01-01", "-t", "f"]), ["fresh.txt"]),
                assert_lines(h.run(["-C", root_t, "--change-older-than", "2020-01-01", "-t", "f"]), ["ancient.txt"]),
            ),
        )

        h.test(
            cat,
            "changed_invalid_and_overflow_exit_1",
            lambda: [
                assert_error(h.run(["-C", root_t, "--changed-within", bad]), 1, f"bad time {bad!r}")
                for bad in ["999999999999d", "@99999999999999999999", "@++1", "@+1", "nonsense"]
            ],
        )
    finally:
        shutil.rmtree(root_t, ignore_errors=True)

    root_o = mk_temp_dir("cfd_owner_")
    try:
        mine = write_file(root_o, "mine.txt", "x")
        st = os.lstat(mine)
        uid, gid = st.st_uid, st.st_gid

        h.test(
            cat,
            "owner_uid_gid_negation_and_wildcard",
            lambda: (
                assert_lines(h.run(["-C", root_o, "-o", str(uid)]), ["mine.txt"]),
                assert_lines(h.run(["-C", root_o, "-o", f":{gid}"]), ["mine.txt"]),
                assert_lines(h.run(["-C", root_o, "-o", f"{uid}:{gid}"]), ["mine.txt"]),
                assert_lines(h.run(["-C", root_o, "-o", f"!{uid}"]), []),
                assert_lines(h.run(["-C", root_o, "-o", f":!{gid}"]), []),
                assert_lines(h.run(["-C", root_o, "-o", ":"]), ["mine.txt"]),
            ),
        )

        def t_owner_named() -> None:
            try:
                uname = pwd.getpwuid(uid).pw_name
                assert_lines(h.run(["-C", root_o, "-o", uname]), ["mine.txt"])
            except KeyError:
                pass
            try:
                gname = grp.getgrgid(gid).gr_name
                assert_lines(h.run(["-C", root_o, "-o", f":{gname}"]), ["mine.txt"])
            except KeyError:
                pass
            assert_error(h.run(["-C", root_o, "-o", "1:2:3"]), 2)

        h.test(cat, "owner_named_and_invalid_exit_2", t_owner_named)
    finally:
        shutil.rmtree(root_o, ignore_errors=True)


# ---------------------------------------------------------------------------
# Category 8: Output Formatting, Color, Hyperlink, -l, -x / -X (14 tests)
# ---------------------------------------------------------------------------

def suite_format_color_exec(h: Harness) -> None:
    cat = "format_color_exec"

    root_f = mk_temp_dir("cfd_fmt_")
    try:
        write_file(root_f, "sub/file.tar.gz", "y")
        write_file(root_f, "alpha.rs", "x")
        write_file(root_f, "日本語/café.rs", "x")

        h.test(
            cat,
            "format_placeholders_and_escaped_braces",
            lambda: (
                assert_lines(
                    h.run(["-C", root_f, "--format", "{}|{/}|{//}|{.}|{/.}|{{x}}", "file"]),
                    ["sub/file.tar.gz|file.tar.gz|sub|sub/file.tar|file.tar|{x}"],
                ),
                assert_lines(h.run(["-C", root_f, "--format", "X{}X", "-t", "d", "sub"]), ["XsubX"]),
            ),
        )

        def t_color_env() -> None:
            r_always = h.run(["-C", root_f, "-c", "always", "alp"])
            assert_rc(r_always, 0)
            assert_true(b"\x1b[" in r_always.stdout and b"alp" in r_always.stdout, "-c always ANSI")
            assert_eq(h.run(["-C", root_f, "alp"], env={"FORCE_COLOR": "1"}).stdout, r_always.stdout, "FORCE_COLOR=1")
            assert_eq(h.run(["-C", root_f, "-c", "never", "alp"], env={"FORCE_COLOR": "1"}).stdout, b"alpha.rs\n", "-c never")
            assert_eq(h.run(["-C", root_f, "alp"], env={"NO_COLOR": "1", "FORCE_COLOR": "1"}).stdout, b"alpha.rs\n", "NO_COLOR=1")

        h.test(cat, "color_always_force_and_no_color", t_color_env)

        def t_color_utf8() -> None:
            r1 = h.run(["-u", "-j", "1", "-p", "-c", "always", "語/caf", root_f])
            r2 = h.run(["-u", "-j", "2", "-p", "-c", "always", "語/caf", root_f])
            assert_rc(r1, 0)
            assert_eq(r1.stdout, r2.stdout, "UTF-8 -p span -j 1 == -j 2")
            assert_true(b"\x1b[" in r1.stdout and "語/caf".encode("utf-8") in r1.stdout)

        h.test(cat, "color_multibyte_utf8_full_path_spans", t_color_utf8)

        def t_hyperlink() -> None:
            host = socket.gethostname()
            uri = f"file://{host}{root_f}/alpha.rs"
            r_on = h.run(["-C", root_f, "--hyperlink=always", "alpha"])
            assert_rc(r_on, 0)
            assert_eq(r_on.stdout.decode("utf-8"), f"\x1b]8;;{uri}\x1b\\alpha.rs\x1b]8;;\x1b\\\n")
            r_dot = h.run(["-C", root_f, "--hyperlink=always", "alpha", "."])
            assert_rc(r_dot, 0)
            assert_eq(r_dot.stdout.decode("utf-8"), f"\x1b]8;;{uri}\x1b\\./alpha.rs\x1b]8;;\x1b\\\n")
            assert_lines(h.run(["-C", root_f, "--hyperlink", "alpha"]), ["alpha.rs"])
            assert_lines(h.run(["-C", root_f, "--hyper=never", "alpha"]), ["alpha.rs"])

        h.test(cat, "hyperlink_always_dot_cleanup_and_auto_nontty", t_hyperlink)
    finally:
        shutil.rmtree(root_f, ignore_errors=True)

    def t_list_details() -> None:
        root = mk_temp_dir("cfd_ls_")
        locked = os.path.join(root, "locked")
        try:
            mkdir_p(root, "sub")
            os.makedirs(locked, exist_ok=True)
            write_file(root, "sub/kid.txt", "xy")
            write_file(root, "top.txt", "z")
            os.chmod(locked, 0o000)
            res = h.run(["-C", root, "-l"])
            assert_rc(res, 0)
            rows = res.raw_lines()
            assert_eq(len(rows), 4)
            assert_true(b"total " not in res.stdout)
            for tok in ["top.txt", "kid.txt", "locked", "sub"]:
                assert_true(any(tok in r for r in rows), f"missing {tok}")
            assert_error(h.run(["-C", root, "-l", "-x", "echo", ";"]), 2)
        finally:
            os.chmod(locked, 0o755)
            shutil.rmtree(root, ignore_errors=True)

    h.test(cat, "list_details_and_locked_subdir", t_list_details)

    root_x = mk_temp_dir("cfd_exec_")
    try:
        mkdir_p(root_x, "sub")
        write_file(root_x, "sub/a.tar.gz", "x")
        write_file(root_x, "-rf.jpg", "y")
        write_file(root_x, ".hid.txt", "h")

        h.test(
            cat,
            "exec_placeholders_and_semicolon_termination",
            lambda: (
                assert_lines(
                    h.run(["-C", root_x, "tar", "-x", "echo", "{}|{/}|{//}|{.}|{/.}|{{}}"]),
                    ["./sub/a.tar.gz|a.tar.gz|./sub|sub/a.tar|a.tar|{}"],
                ),
                assert_lines(h.run(["-C", root_x, "-t", "d", "-x", "echo", "D:{}"]), ["D:./sub"]),
                assert_lines(h.run(["-C", root_x, "-x", "echo", "{/}", ";", "-H", "hid"]), [".hid.txt"]),
            ),
        )

        h.test(
            cat,
            "exec_leading_dash_no_extension_placeholder",
            lambda: assert_lines(h.run(["-C", root_x, "-e", "jpg", "-x", "printf", "[%s]\\n", "{.}"]), ["[./-rf]"]),
        )

        def t_exec_print0() -> None:
            r0 = h.run(["-C", root_x, "-0", "-x", "printf", "p=%s", "{/}", ";", "tar"])
            assert_rc(r0, 0)
            assert_eq(r0.stdout, b"p=a.tar.gz\x00", "-0 -x appends NUL after child output")

        h.test(cat, "exec_print0_nul_terminated", t_exec_print0)

        def t_exec_exit_codes() -> None:
            assert_rc(h.run(["-C", root_x, "tar", "-x", "false"]), 1)
            assert_rc(h.run(["-C", root_x, "zzz_absent", "-x", "false"]), 0)
            r_miss = h.run(["-C", root_x, "tar", "-x", "cfd-no-such-binary-xyz"])
            assert_rc(r_miss, 1)
            assert_true(bool(r_miss.stderr))

        h.test(cat, "exec_exit_codes_failure_missing_and_zero_matches", t_exec_exit_codes)
    finally:
        shutil.rmtree(root_x, ignore_errors=True)

    root_s = mk_temp_dir("cfd_xstack_")
    try:
        for n in ["one", "two", "three"]:
            write_file(root_s, n, "")

        def t_stacked_order() -> None:
            r = h.run(["-C", root_s, "-j", "4", "-x", "echo", "1-{/}", ";", "-x", "echo", "2-{/}", ";"])
            assert_rc(r, 0)
            lines = r.raw_lines()
            assert_eq(len(lines), 6)
            for i in range(0, 6, 2):
                assert_true(lines[i].startswith("1-") and lines[i + 1].startswith("2-") and lines[i][2:] == lines[i + 1][2:])

        h.test(cat, "exec_stacked_result_major_order", t_stacked_order)

        h.test(
            cat,
            "exec_stacked_failure_short_circuit",
            lambda: assert_lines(
                h.run(["-C", root_s, "-j", "4", "-x", "sh", "-c", "echo 1-{/}; test {/} = one", ";", "-x", "echo", "2-{/}", ";"]),
                ["1-one", "1-three", "1-two", "2-one"],
                rc=1,
            ),
        )
    finally:
        shutil.rmtree(root_s, ignore_errors=True)

    root_b = mk_temp_dir("cfd_xbatch_")
    log_dir = mk_temp_dir("cfd_xblog_")
    try:
        for i in range(5):
            write_file(root_b, f"f{i}", "")

        def t_batch_stacked() -> None:
            r = h.run(["-C", root_b, "-X", "echo", "{}", ";", "-X", "echo", "{/}"])
            assert_rc(r, 0)
            rows = [sorted(ln.split()) for ln in r.raw_lines()]
            assert_eq(rows, [["./f0", "./f1", "./f2", "./f3", "./f4"], ["f0", "f1", "f2", "f3", "f4"]])
            assert_error(h.run(["-C", root_b, "-X", "echo", "{}", "{}"]), 2, "multi-placeholder")
            assert_error(h.run(["-C", root_b, "-X", "{}"]), 2, "placeholder exec")

        h.test(cat, "exec_batch_stacked_and_placeholder_refusals", t_batch_stacked)

        def t_batch_size() -> None:
            log = os.path.join(log_dir, "counts.log")
            r = h.run(["-C", root_b, "--batch-size", "2", "-X", "sh", "-c", f"echo $# >> {log}", "sh", "{}"])
            assert_rc(r, 0)
            assert_eq(sorted(int(x) for x in open(log).read().split()), [1, 2, 2])

        h.test(cat, "exec_batch_size_limit", t_batch_size)
    finally:
        shutil.rmtree(root_b, ignore_errors=True)
        shutil.rmtree(log_dir, ignore_errors=True)

    def t_batch_large_argv() -> None:
        root = mk_temp_dir("cfd_xbig_")
        try:
            tail = "n" * 200
            expected = []
            for i in range(600):
                name = f"f{i:03d}_{tail}"
                write_file(root, name, b"")
                expected.append(os.path.join(root, name))
            assert_lines(h.run(["-u", "", root, "-X", "sh", "-c", 'printf "%s\\n" "$@"', "_"]), expected)
            r_cnt = h.run(["-u", "", root, "-X", "sh", "-c", "echo chunk", "_"])
            assert_rc(r_cnt, 0)
            assert_true(len(r_cnt.raw_lines()) >= 2, "expected >=2 batch chunks")
        finally:
            shutil.rmtree(root, ignore_errors=True)

    h.test(cat, "exec_batch_large_argv_splitting", t_batch_large_argv)


# ---------------------------------------------------------------------------
# Category 9: Git --tracked (Index v2 & v4) (11 tests)
# ---------------------------------------------------------------------------

def suite_tracked(h: Harness) -> None:
    cat = "tracked"

    root = mk_temp_dir("cfd_trk_")
    fence = mk_temp_dir("cfd_trk_sym_")
    try:
        run_git(root, "init", "-q")
        write_file(root, "a.txt", "a\n")
        write_file(root, "sub/b.rs", "bb\n")
        write_file(root, "sub/deep/c.txt", "ccc\n")
        write_file(root, ".gitignore", "*.log\n")
        write_file(root, "ignored.log", "log\n")
        write_file(root, "stray.txt", "stray\n")
        run_git(root, "add", "-A")
        run_git(root, "rm", "--cached", "-q", "stray.txt")
        write_file(root, "new.txt", "n\n")
        run_git(root, "add", "-N", "new.txt")
        git_ls = sorted(run_git(root, "ls-files").decode("utf-8").splitlines())

        h.test(
            cat,
            "tracked_v2_matches_git_ls_files_and_hidden",
            lambda: (
                assert_lines(h.run(["-C", root, "--tracked", "-H"]), git_ls),
                assert_lines(h.run(["-C", root, "--tracked"]), [p for p in git_ls if not p.startswith(".")]),
            ),
        )

        def t_v4() -> None:
            run_git(root, "update-index", "--index-version", "4")
            assert_lines(h.run(["-C", root, "--tracked", "-H"]), git_ls, "v4 index")

        h.test(cat, "tracked_index_v4_prefix_compression", t_v4)

        h.test(
            cat,
            "tracked_extensions_and_depths",
            lambda: (
                assert_lines(h.run(["-C", root, "--tracked", "-H", "-e", "rs"]), ["sub/b.rs"]),
                assert_lines(h.run(["-C", root, "--tracked", "-H", "-d", "1"]), [".gitignore", "a.txt", "new.txt"]),
                assert_lines(h.run(["-C", root, "--tracked", "-H", "--min-depth", "2"]), ["sub/b.rs", "sub/deep/c.txt"]),
                assert_lines(h.run(["-C", root, "--tracked", "-H", "--exact-depth", "2"]), ["sub/b.rs"]),
            ),
        )

        h.test(
            cat,
            "tracked_full_path_and_excludes",
            lambda: (
                assert_lines(h.run(["-C", root, "--tracked", "-H", "-p", "deep/"]), ["sub/deep/c.txt"]),
                assert_lines(h.run(["-C", root, "--tracked", "-H", "-p", "-F", f"{root}/sub/"]), ["sub/b.rs", "sub/deep/c.txt"]),
                assert_lines(h.run(["-C", root, "--tracked", "-H", "-E", "sub/", "-E", "{a,new}.txt"]), [".gitignore"]),
            ),
        )

        def t_subdir_and_symlink_root() -> None:
            assert_lines(h.run(["-C", root, "--tracked", "-H", "", "sub"]), ["sub/b.rs", "sub/deep/c.txt"])
            assert_lines(
                h.run(["--tracked", "-H", "", os.path.join(root, "sub")]),
                [os.path.join(root, "sub/b.rs"), os.path.join(root, "sub/deep/c.txt")],
            )
            link = os.path.join(fence, "repo_link")
            os.symlink(root, link)
            assert_lines(h.run(["--tracked", "-H", "", link]), [os.path.join(link, p) for p in git_ls])

        h.test(cat, "tracked_base_dir_subdir_and_symlink_root", t_subdir_and_symlink_root)

        def t_deleted_worktree_file() -> None:
            os.remove(os.path.join(root, "sub/b.rs"))
            assert_lines(h.run(["-C", root, "--tracked", "-H"]), git_ls)
            assert_lines(h.run(["-C", root, "--tracked", "-H", "-S", "+0b"]), [p for p in git_ls if p != "sub/b.rs"])

        h.test(cat, "tracked_deleted_worktree_file", t_deleted_worktree_file)
    finally:
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(fence, ignore_errors=True)

    root_t = mk_temp_dir("cfd_trk_t_")
    try:
        run_git(root_t, "init", "-q")
        write_file(root_t, "a.txt", "hello world\n")
        write_file(root_t, "empty.txt", b"")
        p_sh = write_file(root_t, "run.sh", "#!/bin/sh\n")
        os.chmod(p_sh, 0o755)
        os.symlink("a.txt", os.path.join(root_t, "link.txt"))
        old_p = write_file(root_t, "old.txt", "old")
        os.utime(old_p, (1559347200, 1559347200))
        run_git(root_t, "add", "-A")
        run_git(root_t, "update-index", "--add", "--cacheinfo", "160000,1111111111111111111111111111111111111111,vendor/lib")

        h.test(
            cat,
            "tracked_types_including_submodule_160000",
            lambda: (
                assert_lines(h.run(["-C", root_t, "--tracked", "-t", "f"]), ["a.txt", "empty.txt", "old.txt", "run.sh"]),
                assert_lines(h.run(["-C", root_t, "--tracked", "-t", "l"]), ["link.txt"]),
                assert_lines(h.run(["-C", root_t, "--tracked", "-t", "x"]), ["run.sh"]),
                assert_lines(h.run(["-C", root_t, "--tracked", "-t", "e"]), ["empty.txt"]),
                assert_lines(h.run(["-C", root_t, "--tracked", "-t", "d"]), ["vendor/lib/"]),
            ),
        )

        uid = os.lstat(os.path.join(root_t, "a.txt")).st_uid
        h.test(
            cat,
            "tracked_size_mtime_and_owner",
            lambda: (
                assert_lines(h.run(["-C", root_t, "--tracked", "-S", "+5b"]), ["a.txt", "run.sh"]),
                assert_lines(h.run(["-C", root_t, "--tracked", "--changed-within", "1h", "-t", "f"]), ["a.txt", "empty.txt", "run.sh"]),
                assert_lines(h.run(["-C", root_t, "--tracked", "-t", "f", "-o", str(uid)]), ["a.txt", "empty.txt", "old.txt", "run.sh"]),
            ),
        )
    finally:
        shutil.rmtree(root_t, ignore_errors=True)

    root_64k = mk_temp_dir("cfd_trk_64k_")
    try:
        run_git(root_64k, "init", "-q")
        blob = run_git(root_64k, "hash-object", "-w", "--stdin", input_bytes=b"").decode("ascii").strip()
        pad = "0123456789" * 4
        # Deep ~820-byte path so 85 entries exceed 70 KiB (> 64 KiB pipe buffer) quickly
        deep_dir = "/".join(["d" + "0123456789" * 20] * 4)
        lines = [f"100644 blob {blob}\td_{pad}/entry_{i:04d}.txt\n" for i in range(2100)]
        lines += [f"100644 blob {blob}\t{deep_dir}/x_{i:04d}.txt\n" for i in range(85)]
        lines += [f"100644 blob {blob}\ts_{i}.txt\n" for i in range(1, 4)]
        run_git(root_64k, "update-index", "--index-info", input_bytes="".join(lines).encode("ascii"))

        def t_tracked_batch_64k() -> None:
            r = h.run(["-C", root_64k, "--tracked", "^entry_", "-X", "sh", "-c", 'echo "B:$#"', "sh", "{}"])
            assert_rc(r, 0)
            assert_true(b"\x00" not in r.stdout)
            total = 0
            for ln in r.raw_lines():
                assert_true(ln.startswith("B:"), f"unexpected line: {ln[:60]!r}")
                total += int(ln[2:])
            assert_eq(total, 2100)

        h.test(cat, "tracked_exec_batch_large_64k", t_tracked_batch_64k)

        def t_tracked_exec_stacked_and_64k() -> None:
            r_x = h.run(["-C", root_64k, "--tracked", "-j", "8", "^x_", "-x", "echo", "M:{}"])
            assert_rc(r_x, 0)
            assert_eq(len(r_x.lines()), 85)
            assert_true(len(r_x.stdout) > 65536, f"expected >64 KiB, got {len(r_x.stdout)}")

            r_sm = h.run(["-C", root_64k, "--tracked", "-j", "1", "^s_", "-x", "echo", "1-{/}", ";", "-x", "echo", "2-{/}"])
            assert_rc(r_sm, 0)
            assert_eq(r_sm.raw_lines(), ["1-s_1.txt", "2-s_1.txt", "1-s_2.txt", "2-s_2.txt", "1-s_3.txt", "2-s_3.txt"])

            r_sc = h.run(["-C", root_64k, "--tracked", "-j", "2", "^s_", "-x", "sh", "-c", "echo 1-{/}; test {/} = s_1.txt", ";", "-x", "echo", "2-{/}"])
            assert_lines(r_sc, ["1-s_1.txt", "1-s_2.txt", "1-s_3.txt", "2-s_1.txt"], rc=1)

        h.test(cat, "tracked_exec_stacked_and_large_64k", t_tracked_exec_stacked_and_64k)
    finally:
        shutil.rmtree(root_64k, ignore_errors=True)

    def t_tracked_outside_and_empty() -> None:
        norepo = mk_temp_dir("cfd_trk_no_")
        empty_repo = mk_temp_dir("cfd_trk_emp_")
        try:
            write_file(norepo, "a.txt", "a\n")
            assert_error(h.run(["--tracked", "", norepo]), 1)
            assert_error(h.run(["--tracked", "", norepo, "-x", "echo", "{}"]), 1)
            assert_error(h.run(["--tracked", "", norepo, "-X", "echo", "{}"]), 1)
            run_git(empty_repo, "init", "-q")
            assert_lines(h.run(["--tracked", "", empty_repo]), [])
            assert_lines(h.run(["--tracked", "", empty_repo, "-x", "echo", "{}"]), [])
            assert_lines(h.run(["--tracked", "", empty_repo, "-X", "echo", "{}"]), [])
        finally:
            shutil.rmtree(norepo, ignore_errors=True)
            shutil.rmtree(empty_repo, ignore_errors=True)

    h.test(cat, "tracked_outside_git_repo_and_empty_repo", t_tracked_outside_and_empty)


# ---------------------------------------------------------------------------
# Category 10: Parallelism & CLI Parsing / Conflict Matrix (8 tests)
# ---------------------------------------------------------------------------

def suite_parallel_cli(h: Harness) -> None:
    cat = "parallel_cli"

    def t_parallel_parity() -> None:
        root = mk_temp_dir("cfd_par_")
        try:
            mkdir_p(root, ".git/info")
            write_file(root, ".git/info/exclude", "*.excl\n")
            write_file(root, ".gitignore", "*.log\nignored_dir/\n")
            write_file(root, ".fdignore", "!revived.log\n!ignored_dir/\n")
            for b in range(6):
                mkdir_p(root, f"branch_{b}/nested")
                write_file(root, f"branch_{b}/.gitignore", f"*.loc\n!kept_{b}.loc\n")
                write_file(root, f"branch_{b}/drop.loc", "x")
                write_file(root, f"branch_{b}/kept_{b}.loc", "x")
                write_file(root, f"branch_{b}/nested/drop.log", "x")
                write_file(root, f"branch_{b}/nested/revived.log", "x")
                write_file(root, f"branch_{b}/nested/drop.excl", "x")
                write_file(root, f"branch_{b}/nested/empty_{b}.rs", b"")
                write_file(root, f"branch_{b}/nested/code_{b}.RS", "fn x() {}")
                write_file(root, f"branch_{b}/.hid_{b}", "h")
            write_file(root, "ignored_dir/deep/inside.rs", "ok")
            os.symlink("../branch_0/nested/code_0.RS", os.path.join(root, "branch_1/sym.rs"))

            for label, flags in [
                ("default", []),
                ("-u", ["-u"]),
                ("-e rs", ["-e", "rs"]),
                ("-t f -t e", ["-t", "f", "-t", "e"]),
                ("-p regex", ["-p", "nested/code_[0-9]"]),
                ("-E complex", ["-E", "*.RS", "-E", "!code_3.RS", "-E", "!*.log"]),
            ]:
                r1 = h.run(["-C", root, "-j", "1", *flags])
                r4 = h.run(["-C", root, "-j", "4", *flags])
                ra = h.run(["-C", root, *flags])
                assert_rc(r1, 0, f"{label} -j 1")
                assert_rc(r4, 0, f"{label} -j 4")
                assert_rc(ra, 0, f"{label} auto")
                assert_eq(r1.lines(), r4.lines(), f"{label} -j 1 == -j 4")
                assert_eq(r1.lines(), ra.lines(), f"{label} -j 1 == auto")
        finally:
            shutil.rmtree(root, ignore_errors=True)

    h.test(cat, "parallel_j1_j4_auto_parity", t_parallel_parity)

    def t_parallel_256k_integrity() -> None:
        root = mk_temp_dir("cfd_256k_")
        try:
            suffix = "_payload_generated_for_parallel_flush_integrity_crossing_256k_threshold.txt"
            for b in range(12):
                sub = mkdir_p(
                    root,
                    f"component_branch_{b}_retained_payload_segment_padded_long/deep_module_dir_with_explicitly_long_name_for_flush",
                )
                for k in range(100):
                    with open(os.path.join(sub, f"artifact_{b}_{k}{suffix}"), "wb") as f:
                        f.write(b"x")
            pfx = (root + "/").encode("utf-8")
            suf = suffix.encode("utf-8")
            r1 = h.run(["-j", "1", "-t", "f", "", root])
            r8 = h.run(["-j", "8", "-t", "f", "", root])
            assert_rc(r1, 0)
            assert_rc(r8, 0)
            assert_true(len(r8.stdout) > 262144)
            assert_eq(len(r8.stdout), len(r1.stdout))
            lines = [ln for ln in r8.stdout.split(b"\n") if ln]
            assert_eq(len(lines), 1200)
            for ln in lines:
                assert_true(ln.startswith(pfx) and ln.endswith(suf), f"torn line: {ln[:100]!r}")
            assert_eq(r1.lines(), r8.lines())
        finally:
            shutil.rmtree(root, ignore_errors=True)

    h.test(cat, "parallel_256k_whole_line_integrity", t_parallel_256k_integrity)

    def t_single_dir_1200_chunk_overflow() -> None:
        root = mk_temp_dir("cfd_chunk1200_")
        try:
            run_git(root, "init", "-q")
            big = mkdir_p(root, "big_dir")
            write_file(root, ".gitignore", "*.log\n")
            write_file(big, ".fdignore", "skip_me_*\n")
            for i in range(1200):
                ext = "log" if i % 5 == 0 else ("rs" if i % 3 == 0 else "txt")
                name = "skip_me_late.rs" if i == 1100 else f"entry_padding_name_chunk_overflow_{i}.{ext}"
                with open(os.path.join(big, name), "wb"):
                    pass
            r1 = h.run(["-C", root, "-j", "1", "-e", "rs"])
            r4 = h.run(["-C", root, "-j", "4", "-e", "rs"])
            assert_rc(r1, 0)
            assert_rc(r4, 0)
            assert_eq(r1.lines(), r4.lines())
            assert_true("big_dir/skip_me_late.rs" not in set(r4.lines()))
            assert_true(len(r4.lines()) > 300)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    h.test(cat, "single_dir_1200_entries_chunk_overflow", t_single_dir_1200_chunk_overflow)

    root_c = mk_temp_dir("cfd_cli_")
    try:
        mkdir_p(root_c, ".git")
        mkdir_p(root_c, "a/b")
        write_file(root_c, ".gitignore", "ign.rs\n")
        write_file(root_c, ".hid.rs", "x")
        write_file(root_c, "ign.rs", "x")
        write_file(root_c, "a/ok.rs", "x")
        write_file(root_c, "a/b/deep.rs", "x")
        write_file(root_c, "-weird.txt", "x")
        write_file(root_c, "--__sentinel__", "x")

        h.test(
            cat,
            "clustered_short_flags",
            lambda: (
                assert_lines(h.run(["-C", root_c, "-HI", "-d2", "-tf", "-e.rs"]), [".hid.rs", "a/ok.rs", "ign.rs"]),
                assert_lines(h.run(["-C", root_c, "-ejpg"]), []),
            ),
        )

        h.test(
            cat,
            "end_of_flags_double_dash",
            lambda: (
                assert_lines(h.run(["-C", root_c, "-F", "--", "-weird"]), ["./-weird.txt"]),
                assert_lines(h.run(["-C", root_c, "-F", "--", "--__sentinel__"]), ["./--__sentinel__"]),
                assert_error(h.run(["-C", root_c, "--__sentinel__"]), 2),
            ),
        )

        h.test(
            cat,
            "boolean_false_flags",
            lambda: assert_lines(
                h.run(["-C", root_c, "-HI", "--hidden=false", "--no-ignore=false", "-d2", "-tf", "-e.rs"]),
                ["a/ok.rs"],
            ),
        )
    finally:
        shutil.rmtree(root_c, ignore_errors=True)

    def t_cli_conflict_matrix() -> None:
        cases: list[tuple[str, list[str]]] = [
            ("unknown flag", ["--bogus-flag"]),
            ("invalid bool", ["--hidden=maybe"]),
            ("invalid strip-cwd-prefix", ["--strip-cwd-prefix=false"]),
            ("invalid regex", ["[unclosed"]),
            ("invalid type", ["-t", "q"]),
            ("depth overflow", ["--max-depth", "99999999999999999999"]),
            ("--exact -g", ["--exact", "-g", "foo"]),
            ("--exact -F", ["--exact", "-F", "foo"]),
            ("--exact-depth -d", ["--exact-depth", "2", "-d", "3"]),
            ("--exact-depth --min-depth", ["--exact-depth", "2", "--min-depth", "1"]),
            ("--prune -S", ["--prune", "-S", "+1b"]),
            ("--prune --exact-depth", ["--prune", "--exact-depth", "2"]),
            ("-l -x", ["-l", "-x", "echo", ";"]),
            ("-q --max-results", ["-q", "--max-results", "1"]),
            ("-q -x", ["-q", "-x", "echo", "{}"]),
            ("-1 -x", ["-1", "-x", "echo", "{}"]),
            ("--max-results -x", ["--max-results", "2", "-x", "echo", "{}"]),
            ("-x mixed -X", ["-x", "echo", "{}", ";", "-X", "echo", "{}"]),
            ("--batch-size without -X", ["--batch-size", "2"]),
            ("--search-path with positional PATH", ["--search-path", ".", "", "."]),
            ("dangling -e", ["-e"]),
            ("dangling -S", ["-S"]),
            ("dangling -x", ["-x"]),
            ("dangling -E before flag", ["-E", "--size", "1k"]),
        ]
        for label, argv in cases:
            assert_error(h.run(argv), 2, label)

    h.test(cat, "cli_conflict_and_error_matrix", t_cli_conflict_matrix)

    h.test(
        cat,
        "help_and_version",
        lambda: [
            (assert_rc(res, 0, flag), assert_true(len(res.stdout) > 0, flag))
            for flag in ["-h", "--help", "-V", "--version"]
            for res in [h.run([flag])]
        ],
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def resolve_bin(path_arg: str) -> str:
    if os.path.isabs(path_arg):
        return path_arg
    if os.path.exists(path_arg):
        return os.path.abspath(path_arg)
    candidate = os.path.join(REPO_ROOT, path_arg)
    if os.path.exists(candidate):
        return os.path.abspath(candidate)
    found = shutil.which(path_arg)
    return found if found else os.path.abspath(path_arg)


def main() -> int:
    parser = argparse.ArgumentParser(description="Self-contained integration test suite for cfd.")
    parser.add_argument(
        "--cfd",
        default=os.environ.get("CFD_BIN", "build/release/cfd"),
        help="Path to cfd binary (env: CFD_BIN, default: build/release/cfd)",
    )
    parser.add_argument(
        "--filter",
        default=None,
        help="Only run tests whose 'category: name' contains this substring (case-insensitive)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Print per-test PASS lines with timing")
    parser.add_argument("--fail-fast", action="store_true", help="Stop on first failure")
    parser.add_argument("--serial", action="store_true", help="Run test categories sequentially")
    parser.add_argument("--list", action="store_true", help="List all tests and exit")
    args = parser.parse_args()

    cfd_bin = resolve_bin(args.cfd)
    if not args.list and not (os.path.isfile(cfd_bin) and os.access(cfd_bin, os.X_OK)):
        print(f"ERROR: cfd binary not found or not executable: {cfd_bin}", file=sys.stderr)
        return 2

    t0 = time.monotonic()
    harness = Harness(
        cfd=cfd_bin,
        filter_substr=args.filter,
        verbose=args.verbose,
        fail_fast=args.fail_fast,
        list_only=args.list,
    )

    suite_order = [
        ("core_paths", suite_core_paths),
        ("patterns", suite_patterns),
        ("extensions", suite_extensions),
        ("types", suite_types),
        ("ignores_excludes", suite_ignores_excludes),
        ("depth_hidden_follow_prune", suite_depth_hidden_follow_prune),
        ("size_time_owner", suite_size_time_owner),
        ("format_color_exec", suite_format_color_exec),
        ("tracked", suite_tracked),
        ("parallel_cli", suite_parallel_cli),
    ]

    try:
        if args.serial or args.list or args.fail_fast:
            for _, suite in suite_order:
                if harness._stop:
                    break
                suite(harness)
        else:
            workers = min(4, os.cpu_count() or 1)
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(suite, harness) for _, suite in suite_order]
                for fut in futs:
                    fut.result()
    finally:
        harness.cleanup()

    if args.list:
        print(f"\nTotal: {len(harness.outcomes)} tests")
        return 0

    elapsed = time.monotonic() - t0
    passed = sum(1 for o in harness.outcomes if o.passed)
    failed = sum(1 for o in harness.outcomes if not o.passed)

    cats: dict[str, list[int]] = {name: [0, 0] for name, _ in suite_order}
    for o in harness.outcomes:
        entry = cats.setdefault(o.category, [0, 0])
        entry[0 if o.passed else 1] += 1

    print("=== cfd Integration Test Summary ===")
    for cname, (p, f) in cats.items():
        if p == 0 and f == 0:
            continue
        status = "OK" if f == 0 else "FAIL"
        print(f"  {cname:<28} pass={p:<4} fail={f:<4} [{status}]")
    print(f"Total: {len(harness.outcomes)}  Passed: {passed}  Failed: {failed}  ({elapsed:.2f}s)")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
