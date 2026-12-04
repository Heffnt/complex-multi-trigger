"""Generated-operator mutation REPORT (VQC B8 item 5; constitution D8 + D15).

    python -m tests.faults.report [--max-per-file N] [--sample K] [--seed S]

Walks a scoped slice of ``cmt/**`` with the generated mutation operators (:mod:`.operators`),
applies each candidate to a TEMP COPY of the tree (reusing :mod:`tests.faults.apply` and the
kill-check harness in :mod:`tests.faults.check`), runs a bounded, fast, file-matched test subset,
and records whether each mutant was KILLED or SURVIVED. The output is a MARKDOWN report written
to ``test-results/b8-operator-report.md`` plus a printed summary.

This is a REPORT, never a gate (D15 ``numbers-as-data``): it asserts NO threshold and NO mutation
score. Survivors are the point — a mutant no test killed names a corpus gap (a candidate for a new
authored witness in ``tests/faults/registry.py``), never a failure.

Scope (this first committed run): a REPRESENTATIVE SLICE of the load-bearing numeric / identity
core — ``cmt/metrics/``, ``cmt/score_io.py``, the ``cmt/trigger_logic`` canonicalizer + metrics,
and the ``cmt/sample_poisoning`` attack/registry — each mutant judged only by its file-matched
fast tests. The full tree-wide sweep (all of ``cmt/**`` against the whole suite) is deferred
future work: it is a many-hours job dominated by the heavy per-mutant test re-runs, so it belongs
on a batch cadence, not in an interactive first pass (documented in the report header).

Run it inside the usual uv env so ``sys.executable`` has the test deps:

    PYTHONPATH=. uv run --no-project --with pytest --with numpy --with pyyaml --with polars \\
        --with scipy --with torch --with tqdm --with python-dotenv python -m tests.faults.report
"""
from __future__ import annotations

import argparse
import random
import re
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from tests.faults.apply import apply_fault
from tests.faults.check import _materialize_harness, _run_pytest
from tests.faults.operators import Mutation, generate_mutations
from tests.faults.registry import REPO_ROOT, Fault

# --- scope: the slice + its file-matched fast test subset ------------------------------------
#
# Each mutated source file is judged ONLY by its mapped test files (kept cheap on purpose — the
# 33 s ``test_bb_sample_poisoning`` and the deeper trigger-form suites are deliberately out of the
# first-run subset; ``sample_poisoning.attack`` is exercised by the cheap attack/registry tests).
TEST_MAP: dict[str, tuple[str, ...]] = {
    "cmt/metrics/plantedness.py": ("tests/metrics/test_bb_plantedness.py",),
    "cmt/metrics/gating.py": ("tests/metrics/test_bb_gating.py",),
    "cmt/metrics/asr_ftr.py": ("tests/metrics/test_bb_gating.py",),
    "cmt/metrics/primary.py": ("tests/metrics/test_bb_primary.py",),
    "cmt/score_io.py": ("tests/pipeline/test_bb_scoring_stage.py",),
    "cmt/trigger_logic/core.py": (
        "tests/core/test_bb_trigger_logic.py",
        "tests/core/test_bb_metrics.py",
        "tests/core/test_bb_structural_metrics.py",
    ),
    "cmt/trigger_logic/metrics.py": ("tests/core/test_bb_metrics.py",),
    "cmt/trigger_logic/structural_metrics.py": ("tests/core/test_bb_structural_metrics.py",),
    "cmt/sample_poisoning/attack.py": (
        "tests/pipeline/test_bb_attack.py",
        "tests/pipeline/test_bb_datasets.py",
    ),
    "cmt/sample_poisoning/datasets.py": ("tests/pipeline/test_bb_datasets.py",),
}
SLICE_DEFAULT: tuple[str, ...] = tuple(TEST_MAP)

KILLED = "KILLED"
SURVIVED = "SURVIVED"
SKIPPED = "SKIPPED"  # match not unique in the file (a substring-collision candidate) — dropped
ERROR = "ERROR"  # pytest exited on a usage/collection anomaly, not a real test failure

# pytest rc that means the file-matched tests genuinely went RED (mirrors check._KILL_RCS):
# 1 = a test failed, 2 = collection/import error under the mutant (still a red test in CI).
_KILL_RCS = (1, 2)
# pytest ``-rf`` prints ``FAILED <nodeid>`` optionally followed by `` - <reason>``. A
# parametrized nodeid can contain SPACES inside its ``[...]`` id (e.g. ``[A & B]``), so a bare
# ``\S+`` truncates it and splits one test's kills across two bogus rows — capture up to the
# `` - `` reason delimiter or end of line instead.
_FAILED_RE = re.compile(r"^FAILED (.+?)(?: - |$)")

REPORT_PATH = REPO_ROOT / "test-results" / "b8-operator-report.md"


@dataclass
class MutantResult:
    mutation: Mutation
    verdict: str
    killers: tuple[str, ...]  # pytest node ids that failed under the mutant
    detail: str


def _test_durations() -> dict[str, float]:
    """``nodeid -> longest observed call+setup+teardown`` from the pytest run-history sidecars.

    Routes through the ONE sidecar reader (:mod:`tests.guards.suite_budget`, the D21 meter home)
    per C1 `one-home`, so the history-store parsing is never re-spelled here. Best-effort: ``{}``
    when history is absent (value density is then omitted from the report). Uses the max across the
    recent runs — a stable upper bound for the per-test cost feeding value density."""
    from tests.guards.suite_budget import nodeid_max_durations

    return nodeid_max_durations()


def _diversify(muts: list[Mutation], cap: int) -> list[Mutation]:
    """Up to ``cap`` mutants for one file, round-robin across operators for a representative
    spread (else a cap would keep only the first operator's early-line candidates), returned in
    stable ``(lineno, col)`` order."""
    by_op: dict[str, list[Mutation]] = defaultdict(list)
    for m in muts:
        by_op[m.operator].append(m)
    chosen: list[Mutation] = []
    ops = sorted(by_op)
    i = 0
    while len(chosen) < cap and any(by_op[op] for op in ops):
        op = ops[i % len(ops)]
        if by_op[op]:
            chosen.append(by_op[op].pop(0))
        i += 1
    return sorted(chosen, key=lambda m: (m.lineno, m.col_offset))


def build_candidates(
    slice_files: tuple[str, ...], max_per_file: int, sample: int | None, seed: int
) -> tuple[list[Mutation], dict[str, int]]:
    """The capped candidate list plus a ``file -> dropped-by-cap count`` log.

    The cap is deliberate and LOGGED (a silent cap is a coverage lie, D8): the report header prints
    exactly how many candidates each file dropped. ``--sample`` further trims the grand total with a
    fixed seed (reproducible)."""
    from tests.guards.home_guards import _index

    records = [r for r in _index().records if r.rel in set(slice_files)]
    all_muts = generate_mutations(records)

    per_file: dict[str, list[Mutation]] = defaultdict(list)
    for m in all_muts:
        per_file[m.target_file].append(m)

    kept: list[Mutation] = []
    dropped: dict[str, int] = {}
    for rel in slice_files:
        muts = per_file.get(rel, [])
        chosen = _diversify(muts, max_per_file)
        kept.extend(chosen)
        dropped[rel] = max(0, len(muts) - len(chosen))

    if sample is not None and sample < len(kept):
        rng = random.Random(seed)
        kept = sorted(rng.sample(kept, sample), key=lambda m: (m.target_file, m.lineno, m.col_offset))
    return kept, dropped


def _subset_for(rel: str) -> tuple[str, ...]:
    return TEST_MAP.get(rel, ())


def run_mutant(mutation: Mutation, index: int) -> MutantResult:
    """Apply one mutant to a temp copy and run its file-matched subset (KILLED vs SURVIVED)."""
    subset = _subset_for(mutation.target_file)
    if not subset:
        return MutantResult(mutation, SKIPPED, (), "no file-matched test subset")
    fault = Fault(
        id=f"mut-{index:04d}-{mutation.operator}",
        target_file=mutation.target_file,
        match=mutation.match,
        replacement=mutation.replacement,
        killed_by=("mutation-sweep",),  # synthetic — this harness never runs the kill-check gate
        created="2026-07-07",
        rationale=f"generated {mutation.operator} mutant (report only)",
    )
    with tempfile.TemporaryDirectory(prefix=f"mut-{index}-", ignore_cleanup_errors=True) as td:
        try:
            scratch = apply_fault(fault, Path(td))
        except ValueError as exc:  # match not unique in the file → a collision candidate, drop it
            return MutantResult(mutation, SKIPPED, (), str(exc).splitlines()[0])
        _materialize_harness(scratch)
        proc = _run_pytest([*subset, "--tb=no", "-rf"], scratch)
        killers = tuple(sorted({m.group(1) for m in map(_FAILED_RE.match, proc.stdout.splitlines()) if m}))
        if proc.returncode == 0:
            return MutantResult(mutation, SURVIVED, (), "subset stayed green")
        if proc.returncode in _KILL_RCS:
            note = f"rc={proc.returncode}" + (" (collection/import error)" if not killers else "")
            return MutantResult(mutation, KILLED, killers, note)
        tail = "\n".join((proc.stdout or proc.stderr).splitlines()[-4:])
        return MutantResult(mutation, ERROR, (), f"rc={proc.returncode}: {tail}")


# --- reporting -------------------------------------------------------------------------------


def _md_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def render_report(
    results: list[MutantResult],
    dropped: dict[str, int],
    slice_files: tuple[str, ...],
    max_per_file: int,
    durations: dict[str, float],
    elapsed_s: float,
) -> str:
    verdicts = Counter(r.verdict for r in results)
    scored = [r for r in results if r.verdict in (KILLED, SURVIVED)]
    n_killed = sum(1 for r in scored if r.verdict == KILLED)

    lines: list[str] = []
    lines.append("# B8 generated-operator mutation report")
    lines.append("")
    lines.append(
        "> **This is DATA, never a gate (VQC D15 `numbers-as-data`).** No mutation-score "
        "threshold is asserted anywhere. SURVIVED mutants are the *point*: each names a corpus "
        "gap — a candidate for a new authored witness in `tests/faults/registry.py` (D8)."
    )
    lines.append("")
    lines.append(
        "**Scope — first committed run (a representative slice, not the full tree).** Generated "
        "operators cover the shallow syntactic tail (D8); this run walks the load-bearing "
        "numeric/identity core only, each mutant judged by a cheap file-matched test subset. The "
        "full tree-wide sweep (all of `cmt/**` against the whole suite) is deferred batch-cadence "
        "work — it is dominated by the heavy per-mutant test re-runs (e.g. the 33 s "
        "`test_bb_sample_poisoning`, the multi-second trigger-form suites) and does not belong in "
        "an interactive pass."
    )
    lines.append("")
    lines.append(f"- generated at: elapsed {elapsed_s:.0f}s over {len(results)} mutants")
    lines.append(f"- per-file cap: **{max_per_file}** (candidates beyond the cap are dropped, logged below)")
    lines.append(
        f"- verdict tally: **{n_killed} KILLED / {len(scored)} scored** "
        f"(SURVIVED {verdicts[SURVIVED]}, SKIPPED {verdicts[SKIPPED]}, ERROR {verdicts[ERROR]})"
    )
    lines.append("")

    # --- slice + cap coverage log ---
    lines.append("## Slice coverage (what was mutated, what the cap dropped)")
    lines.append("")
    cov_rows = []
    for rel in slice_files:
        n = sum(1 for r in results if r.mutation.target_file == rel)
        k = sum(1 for r in results if r.mutation.target_file == rel and r.verdict == KILLED)
        s = sum(1 for r in results if r.mutation.target_file == rel and r.verdict == SURVIVED)
        subset = ", ".join(p.split("/")[-1] for p in _subset_for(rel)) or "—"
        cov_rows.append((f"`{rel}`", str(n), str(k), str(s), str(dropped.get(rel, 0)), subset))
    lines += _md_table(
        ("file", "mutants", "killed", "survived", "dropped-by-cap", "test subset"), cov_rows
    )
    lines.append("")

    # --- by operator ---
    lines.append("## By operator")
    lines.append("")
    op_rows = []
    for op in sorted({r.mutation.operator for r in results}):
        rs = [r for r in results if r.mutation.operator == op]
        k = sum(1 for r in rs if r.verdict == KILLED)
        s = sum(1 for r in rs if r.verdict == SURVIVED)
        op_rows.append((f"`{op}`", str(len(rs)), str(k), str(s)))
    lines += _md_table(("operator", "mutants", "killed", "survived"), op_rows)
    lines.append("")

    # --- survivor clusters (the corpus gaps) ---
    survivors = [r for r in results if r.verdict == SURVIVED]
    lines.append(f"## Survivor clusters — corpus-gap candidates ({len(survivors)})")
    lines.append("")
    if survivors:
        lines.append(
            "Each row is a mutation NO file-matched test killed. Cluster by `(file, operator)` to "
            "spot systematic gaps; promote the load-bearing ones to authored witnesses."
        )
        lines.append("")
        clusters = Counter((r.mutation.target_file, r.mutation.operator) for r in survivors)
        lines += _md_table(
            ("file", "operator", "survivors"),
            [(f"`{f}`", f"`{op}`", str(n)) for (f, op), n in sorted(clusters.items(), key=lambda kv: (-kv[1], kv[0]))],
        )
        lines.append("")
        lines.append("<details><summary>Every survivor (line · edit)</summary>")
        lines.append("")
        lines += _md_table(
            ("file:line", "operator", "edit"),
            [
                (
                    f"`{r.mutation.target_file}:{r.mutation.lineno}`",
                    f"`{r.mutation.operator}`",
                    f"`{r.mutation.original}` → `{r.mutation.mutated}`",
                )
                for r in sorted(survivors, key=lambda r: (r.mutation.target_file, r.mutation.lineno))
            ],
        )
        lines.append("")
        lines.append("</details>")
    else:
        lines.append("_No survivors in this run — every mutant was killed by its file-matched subset._")
    lines.append("")

    # --- per-test kill / unique-kill / value density ---
    lines.append("## Per-test kills, unique kills & value density")
    lines.append("")
    kill_count: Counter[str] = Counter()
    unique_count: Counter[str] = Counter()
    for r in results:
        if r.verdict != KILLED or not r.killers:
            continue
        for nid in r.killers:
            kill_count[nid] += 1
        if len(r.killers) == 1:
            unique_count[r.killers[0]] += 1
    if kill_count:
        have_dur = bool(durations)
        rows: list[tuple[str, ...]] = []
        for nid, k in sorted(kill_count.items(), key=lambda kv: (-kv[1], kv[0])):
            u = unique_count.get(nid, 0)
            if have_dur:
                d = durations.get(nid)
                dens = f"{u / d:.2f}" if (d and u) else ("0.00" if d else "?")
                rows.append((f"`{nid}`", str(k), str(u), (f"{d:.3f}" if d else "?"), dens))
            else:
                rows.append((f"`{nid}`", str(k), str(u)))
        if have_dur:
            lines.append(
                "`unique kills` = mutants this test was the SOLE killer of. `value density` = "
                "unique kills / per-test seconds (from the pytest run-history sidecars)."
            )
            lines.append("")
            lines += _md_table(
                ("test node", "kills", "unique kills", "seconds", "value density"), rows
            )
        else:
            lines.append(
                "_No pytest run-history durations found — value density omitted._"
            )
            lines.append("")
            lines += _md_table(("test node", "kills", "unique kills"), rows)
    else:
        lines.append("_No attributable kills (all kills were collection-level or nothing killed)._")
    lines.append("")

    # --- errors, if any ---
    errs = [r for r in results if r.verdict == ERROR]
    if errs:
        lines.append("## Harness anomalies (ERROR)")
        lines.append("")
        for r in errs:
            lines.append(f"- `{r.mutation.target_file}:{r.mutation.lineno}` `{r.mutation.operator}` — {r.detail}")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append(
        "_Generated by `python -m tests.faults.report` (VQC B8 item 5). Regenerate on the audit "
        "cadence; feed survivors into `tests/faults/registry.py` as authored witnesses._"
    )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-per-file", type=int, default=6, help="cap candidates per file (default 6)")
    parser.add_argument("--sample", type=int, default=None, help="randomly sample this many of the capped total")
    parser.add_argument("--seed", type=int, default=0, help="sample seed (default 0)")
    parser.add_argument(
        "--slice",
        nargs="*",
        default=None,
        help="override the cmt-relative slice files (default: the numeric/identity core)",
    )
    opts = parser.parse_args(argv)

    slice_files = tuple(opts.slice) if opts.slice else SLICE_DEFAULT
    unmapped = [f for f in slice_files if f not in TEST_MAP]
    if unmapped:
        print(f"warning: no test subset mapped for {unmapped} — those mutants will be SKIPPED")

    candidates, dropped = build_candidates(slice_files, opts.max_per_file, opts.sample, opts.seed)
    print(f"generated {len(candidates)} candidate mutants over {len(slice_files)} files "
          f"(cap {opts.max_per_file}/file; dropped {sum(dropped.values())} beyond cap)")

    durations = _test_durations()
    started = time.time()
    results: list[MutantResult] = []
    for i, mutation in enumerate(candidates):
        res = run_mutant(mutation, i)
        results.append(res)
        print(f"  [{i + 1:>3}/{len(candidates)}] [{res.verdict:<8}] "
              f"{mutation.target_file}:{mutation.lineno} {mutation.operator} "
              f"{mutation.original!r}->{mutation.mutated!r}"
              + (f"  killers={len(res.killers)}" if res.killers else ""))
    elapsed = time.time() - started

    report = render_report(results, dropped, slice_files, opts.max_per_file, durations, elapsed)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")

    verdicts = Counter(r.verdict for r in results)
    scored = verdicts[KILLED] + verdicts[SURVIVED]
    print(f"\nwrote {REPORT_PATH.relative_to(REPO_ROOT).as_posix()}")
    print(f"summary: {verdicts[KILLED]} KILLED / {scored} scored  "
          f"(SURVIVED {verdicts[SURVIVED]}, SKIPPED {verdicts[SKIPPED]}, ERROR {verdicts[ERROR]}) "
          f"in {elapsed:.0f}s")
    print("NOTE: report only — no threshold asserted (D15). Survivors name corpus gaps.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
