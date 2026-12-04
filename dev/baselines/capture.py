"""Phase-0 baseline capture for the trajectory-detection plan.

``dev/handoff/PLAN-trajectory-detection.md`` Phase 0: "There is no Y-frame golden today. Back-compat
for Phase 1 must be *verified*, not asserted." This tool produces that golden from UNMODIFIED code
and gives a later phase one command to prove it is unchanged.

Subcommands::

    python dev/baselines/capture.py emit       # (re)generate the committed baseline artifacts
    python dev/baselines/capture.py verify     # rebuild in a temp dir and diff vs the committed set
    python dev/baselines/capture.py stability  # rebuild N times in-process and diff against itself
    python dev/baselines/capture.py selftest   # prove the diff is not vacuous (it CAN fail)

``verify`` is the command Phase 1 must run. It exits non-zero on any difference and prints what moved.

See ``dev/baselines/README.md`` for the exact commands, the environment pin, and what the baseline
does and does NOT cover.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:  # sibling imports without making dev/ a package
    sys.path.insert(0, str(_HERE))

import polars as pl  # noqa: E402

from canonical_sort import (  # noqa: E402
    canonical_sort,
    describe_order,
    drop_hash_columns,
    frames_equal,
)
from make_tidy_fixture import build_tidy_fixture  # noqa: E402

ARTIFACTS = _HERE / "artifacts"

# The one complexity metric the baseline report is taken over (the canonical covariate; AGENTS.md
# metric-audit). Pinned here so ``emit`` and ``verify`` can never drift apart.
BASELINE_METRIC = "avg_sensitivity"

TIDY_FIXTURE = "tidy_fixture.parquet"
Y_FRAME_PARQUET = "y_frame.parquet"
Y_FRAME_CSV = "y_frame.csv"
Y_FRAME_NOKEY_CSV = "y_frame.nokey.csv"
MANIFEST = "MANIFEST.json"


# ---------------------------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------------------------
def _y_frame(tidy: pl.DataFrame) -> pl.DataFrame:
    """Build the Y-frame exactly as ``estimates/report.build_frames`` does today.

    ``report.py:62`` hardcodes ``epoch_policy="planted_epoch"``; the baseline captures THAT call, so
    a Phase-1 change to the default read path shows up here rather than only in a unit test.
    """
    from cmt.analysis.frames import build_y_frame

    return build_y_frame(tidy, epoch_policy="planted_epoch").data


def _reports(tidy_path: Path, out_dir: Path) -> list[Path]:
    """Run the shipped ``run_estimate`` CLI seam twice and return the written paths.

    BOTH partitions are captured on purpose:

    * ``pooled=False`` — the PER-MODEL default (``--model`` omitted). ``run_estimate`` filters the
      tidy to ``base_model == <model>``, which also removes every ``epoch IS NULL`` function-metric
      row (those carry no training rung, so their ``base_model`` is the off-chain ``"-"``). The
      X-frame is therefore EMPTY on this path and every frequentist block reads "degenerate". That
      is today's shipped behavior; the baseline records it rather than hiding it.
    * ``pooled=True`` — no model filter, so the X-frame is populated and the X->Y join, the
      per-arity Spearman/Pearson/OLS tables and the RQ blocks all run on real numbers. This is what
      actually gives the report baseline teeth.
    """
    from cmt.analysis.estimates import report as estimate_report
    from cmt.analysis.estimates.config import EstimateConfig

    common: dict[str, Any] = dict(
        metric=BASELINE_METRIC, tidy_path=tidy_path, arity_mode="control",
        w_axis="source", config=EstimateConfig(), out_dir=out_dir,
    )
    paths = [
        *estimate_report.run_estimate(base_model=None, pooled=False, **common),
        *estimate_report.run_estimate(base_model=None, pooled=True, **common),
    ]
    for path in paths:
        _normalize_report(path, tidy_path)
    return paths


# The report prints its input path verbatim (``- tidy source: `<path>```). That is an absolute,
# machine- and tempdir-specific string, so it is replaced by a fixed token AFTER the write: the
# baseline must diff clean on any checkout, and a moving path is not a read-side change.
_TIDY_PATH_TOKEN = "<TIDY_FIXTURE>"


def _write_text_lf(path: Path, body: str) -> None:
    """Write UTF-8 with LF line endings on EVERY platform.

    ``Path.write_text`` translates ``\\n`` to ``os.linesep``, so the same tool would emit CRLF on
    Windows and LF on Linux — a golden artifact must not carry the capturing OS in its bytes.
    (``verify`` compares text with universal-newline reads and so is insensitive either way, but a
    plain ``git diff`` / sha256 of the committed artifact should be too.)
    """
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(body)


def _normalize_report(path: Path, tidy_path: Path) -> None:
    body = path.read_text(encoding="utf-8")
    # Longest spelling first, and a deterministic order (never a set's iteration order — that is
    # PYTHONHASHSEED-dependent for strings, and this function must be reproducible).
    spellings = sorted(
        {str(tidy_path), str(tidy_path.resolve()),
         tidy_path.as_posix(), tidy_path.resolve().as_posix()},
        key=lambda s: (-len(s), s),
    )
    for spelling in spellings:
        body = body.replace(spelling, _TIDY_PATH_TOKEN)
    _write_text_lf(path, body)


def generate(out_dir: Path) -> dict[str, Any]:
    """Write the whole baseline set into ``out_dir``; return the manifest dict."""
    out_dir.mkdir(parents=True, exist_ok=True)

    tidy = build_tidy_fixture()
    tidy_path = out_dir / TIDY_FIXTURE
    tidy.write_parquet(tidy_path)

    y = canonical_sort(_y_frame(tidy))
    y.write_parquet(out_dir / Y_FRAME_PARQUET)
    _write_text_lf(out_dir / Y_FRAME_CSV, y.write_csv())
    _write_text_lf(out_dir / Y_FRAME_NOKEY_CSV, canonical_sort(drop_hash_columns(y)).write_csv())

    report_paths = sorted(_reports(tidy_path, out_dir), key=lambda p: p.name)

    files = [
        TIDY_FIXTURE, Y_FRAME_PARQUET, Y_FRAME_CSV, Y_FRAME_NOKEY_CSV,
        *(p.name for p in report_paths),
    ]
    manifest: dict[str, Any] = {
        "what": (
            "Phase-0 trajectory-detection baseline: the Y-frame and analysis report produced by "
            "UNMODIFIED master from a committed synthetic tidy fixture."
        ),
        "canonical_row_order": describe_order(),
        "baseline_metric": BASELINE_METRIC,
        "epoch_policy": "planted_epoch",
        "tidy_fixture_shape": [tidy.height, tidy.width],
        "y_frame_shape": [y.height, y.width],
        "y_frame_columns": y.columns,
        "y_rows_by_method_family": _counts(y, "method_family"),
        "environment": _environment(),
        "sha256": {name: _sha256(out_dir / name) for name in files},
    }
    _write_text_lf(out_dir / MANIFEST, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def _counts(df: pl.DataFrame, col: str) -> dict[str, int]:
    if col not in df.columns or df.height == 0:
        return {}
    counted = df.group_by(col).len().sort(col)
    return {str(k): int(v) for k, v in zip(counted.get_column(col), counted.get_column("len"))}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _environment() -> dict[str, Any]:
    import numpy

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "polars": pl.__version__,
        "numpy": numpy.__version__,
        "scipy": _optional_version("scipy"),
        # Absent in the documented runner environment -> the Bayesian J=1 arm is NOT covered by
        # this baseline (every block reads "fit skipped"). See README "What this does NOT cover".
        "numpyro": _optional_version("numpyro"),
        "jax": _optional_version("jax"),
        "git_sha": _git_sha(),
    }


def _optional_version(name: str) -> str | None:
    try:
        return str(__import__(name).__version__)
    except Exception:
        return None


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(_HERE), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=30,
        )
        return out.stdout.strip()
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------------------------
def verify(committed: Path = ARTIFACTS) -> int:
    """Regenerate into a temp dir and diff against ``committed``. Returns a process exit code."""
    if not (committed / MANIFEST).exists():
        print(f"FAIL: no committed baseline at {committed} (run `emit` first)")
        return 2
    old = json.loads((committed / MANIFEST).read_text(encoding="utf-8"))

    problems: list[str] = []
    with tempfile.TemporaryDirectory(prefix="cmt-baseline-") as tmp:
        fresh_dir = Path(tmp)
        new = generate(fresh_dir)

        # 1. The Y-frame, compared as DATA up to the canonical sort (the real claim).
        old_y = pl.read_parquet(committed / Y_FRAME_PARQUET)
        new_y = pl.read_parquet(fresh_dir / Y_FRAME_PARQUET)
        ok, why = frames_equal(old_y, new_y)
        print(f"[{'ok  ' if ok else 'DIFF'}] y_frame data (canonical order): {why}")
        if not ok:
            problems.append(f"y_frame data: {why}")

        # 2. The hash-free text projection — the polars-version-ROBUST surface.
        for name in (Y_FRAME_NOKEY_CSV, Y_FRAME_CSV):
            same = _text_same(committed / name, fresh_dir / name)
            print(f"[{'ok  ' if same else 'DIFF'}] {name}")
            if not same:
                problems.append(f"{name} differs")

        # 3. The analysis reports.
        old_reports = sorted(p.name for p in committed.glob("analysis_report*.md"))
        new_reports = sorted(p.name for p in fresh_dir.glob("analysis_report*.md"))
        if old_reports != new_reports:
            problems.append(f"report set changed: {old_reports} -> {new_reports}")
            print(f"[DIFF] report set: {old_reports} -> {new_reports}")
        for name in old_reports:
            if name not in new_reports:
                continue
            same = _text_same(committed / name, fresh_dir / name)
            print(f"[{'ok  ' if same else 'DIFF'}] {name}")
            if not same:
                problems.append(f"{name} differs")
                _print_text_diff(committed / name, fresh_dir / name)

        # 4. The input fixture must not have moved either (else the diff proves nothing).
        if old["sha256"].get(TIDY_FIXTURE) != new["sha256"].get(TIDY_FIXTURE):
            problems.append("the tidy FIXTURE itself changed — the comparison is not like-for-like")
            print("[DIFF] tidy_fixture.parquet (the INPUT moved; diff is not like-for-like)")

        _warn_environment(old.get("environment", {}), new.get("environment", {}))

    if problems:
        print("\nFAIL: baseline back-compat NOT proved:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nPASS: baseline reproduced exactly (Y-frame data, CSV projections, and reports).")
    return 0


def _text_same(a: Path, b: Path) -> bool:
    if not a.exists() or not b.exists():
        return False
    return a.read_text(encoding="utf-8") == b.read_text(encoding="utf-8")


def _print_text_diff(a: Path, b: Path, limit: int = 40) -> None:
    import difflib

    diff = list(difflib.unified_diff(
        a.read_text(encoding="utf-8").splitlines(),
        b.read_text(encoding="utf-8").splitlines(),
        fromfile=f"committed/{a.name}", tofile=f"fresh/{b.name}", lineterm="",
    ))
    for line in diff[:limit]:
        print("    " + line)
    if len(diff) > limit:
        print(f"    ... {len(diff) - limit} more diff lines")


def _warn_environment(old: dict[str, Any], new: dict[str, Any]) -> None:
    """A version drift is not a failure by itself, but it changes how a diff should be read."""
    for key in ("polars", "numpy", "scipy", "python"):
        if old.get(key) != new.get(key):
            print(
                f"NOTE: {key} changed {old.get(key)!r} -> {new.get(key)!r}. "
                "If only y_frame.csv / y_frame.parquet moved while y_frame.nokey.csv held, the "
                "cause is the polars struct-hash behind `group_key`, not the read side."
            )
    for key in ("numpyro", "jax"):
        if bool(old.get(key)) != bool(new.get(key)):
            print(
                f"NOTE: {key} availability changed ({old.get(key)!r} -> {new.get(key)!r}). The "
                "baseline reports were captured with the Bayesian arm UNAVAILABLE (every block "
                "reads 'fit skipped'). Report diffs here are an environment difference, not a "
                "read-side regression — re-run in the documented environment."
            )


# ---------------------------------------------------------------------------------------------
# Self-test: prove the diff is not vacuous
# ---------------------------------------------------------------------------------------------
def selftest(committed: Path = ARTIFACTS) -> int:
    """Prove the comparison can actually FAIL — a diff that never fails proves nothing (D8 spirit).

    Three checks:
      1. the canonical sort really cancels row-order noise (``canonical_sort._self_check``);
      2. a Y-frame built under a DIFFERENT ``epoch_policy`` is reported as different;
      3. a single perturbed cell in the committed Y-frame is reported as different.
    """
    import canonical_sort as cs

    from cmt.analysis.frames import build_y_frame

    failures: list[str] = []
    cs._self_check()

    committed_y = pl.read_parquet(committed / Y_FRAME_PARQUET)
    tidy = build_tidy_fixture()

    other = canonical_sort(build_y_frame(tidy, epoch_policy="last").data)
    ok, why = frames_equal(committed_y, other)
    print(f"[{'BAD ' if ok else 'ok  '}] epoch_policy='last' is detected as different: {why}")
    if ok:
        failures.append("epoch_policy='last' produced an identical frame — the diff is vacuous")

    # Perturb the first NON-NULL ``y_raw`` cell. Targeting row 0 blindly would be a false pass:
    # the canonically-first row is an ``attack`` row, whose ``y_raw`` is null, and ``null + 1.0``
    # is still null — the perturbation would be a no-op and the check would "pass" vacuously.
    idx = _first_non_null_index(committed_y, "y_raw")
    if idx is None:
        failures.append("no non-null y_raw cell to perturb — cannot prove the comparison is sensitive")
    else:
        perturbed = committed_y.with_columns(
            pl.when(pl.int_range(pl.len()) == idx)
            .then(pl.col("y_raw") + 1.0)
            .otherwise(pl.col("y_raw"))
            .alias("y_raw")
        )
        ok, why = frames_equal(committed_y, perturbed)
        print(f"[{'BAD ' if ok else 'ok  '}] a one-cell perturbation (row {idx}) is detected: {why}")
        if ok:
            failures.append("a perturbed y_raw compared equal — the comparison is broken")

    if failures:
        print("\nFAIL: the baseline comparison is not sensitive:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\nPASS: the baseline comparison detects both a policy change and a single-cell change.")
    return 0


def _first_non_null_index(df: pl.DataFrame, col: str) -> int | None:
    for i, v in enumerate(df.get_column(col).to_list()):
        if v is not None:
            return i
    return None


# ---------------------------------------------------------------------------------------------
# Stability (the Phase-0 self-check: is the canonical sort actually complete?)
# ---------------------------------------------------------------------------------------------
def stability(repeats: int = 5) -> int:
    """Build the Y-frame ``repeats`` times in this process and compare under the canonical sort."""
    tidy = build_tidy_fixture()
    first = canonical_sort(_y_frame(tidy))
    raw_orders_differed = False
    exit_code = 0
    for i in range(1, repeats):
        again_raw = _y_frame(tidy)
        again = canonical_sort(again_raw)
        ok, why = frames_equal(first, again)
        print(f"[{'ok  ' if ok else 'DIFF'}] repeat {i}: {why}")
        if not ok:
            exit_code = 1
        if not raw_orders_differed and again_raw.height == first.height:
            raw_orders_differed = not again_raw.equals(first)
    print(
        "note: the UNSORTED build order "
        + ("did differ between repeats (the sort is doing real work)."
           if raw_orders_differed else
           "happened not to differ in this run; the sort is still required — polars group_by makes "
           "no ordering guarantee.")
    )
    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python dev/baselines/capture.py")
    sub = parser.add_subparsers(dest="cmd", required=True)
    emit_p = sub.add_parser("emit", help="(re)generate the committed baseline artifacts")
    emit_p.add_argument("--out", type=Path, default=ARTIFACTS)
    ver_p = sub.add_parser("verify", help="rebuild and diff against the committed baseline")
    ver_p.add_argument("--committed", type=Path, default=ARTIFACTS)
    st_p = sub.add_parser("stability", help="rebuild N times and diff against itself")
    st_p.add_argument("--repeats", type=int, default=5)
    self_p = sub.add_parser("selftest", help="prove the comparison can fail (non-vacuous diff)")
    self_p.add_argument("--committed", type=Path, default=ARTIFACTS)

    args = parser.parse_args(argv)
    if args.cmd == "emit":
        manifest = generate(args.out)
        print(json.dumps({k: manifest[k] for k in
                          ("y_frame_shape", "y_rows_by_method_family", "environment")}, indent=2))
        print(f"\nwrote {args.out}")
        return 0
    if args.cmd == "verify":
        return verify(args.committed)
    if args.cmd == "stability":
        return stability(args.repeats)
    if args.cmd == "selftest":
        return selftest(args.committed)
    raise AssertionError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
