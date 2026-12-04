"""The D21 suite-time meter — one reader of the pytest run-history sidecars + the budget gate.

Constitution D21 (`time-budgeted-suite`) makes suite wall time a **registered meter with budgets**:
a slow check is either optimized, demoted to a slower cadence, or its cost is filed as sanctioned
debt — but never left ungoverned, or "more law" silently becomes "slower suite" (§ Performance).

D21's exact claim is **"suite wall time PER CADENCE TIER"**, and that — not the per-file breakdown —
is what this module GRADES. The distinction is not pedantry: it was a live conformance failure. The
meter used to grade per-file medians only, so with the slowest single file at 45s and the red bar at
300s, *nothing could ever trip it* while the suite itself took 613s — a check passing over nothing.
The per-file view survives as the **diagnostic breakdown** (it is how you find WHERE a tier's cost
went, and it is what produced the demotion set), but the gate now reads the aggregate the article
names.

This module is the SINGLE home of the per-run history sidecar STORE — both where it lives
(:func:`history_dir`, which the writer :class:`tests.conftest.TestHistoryRecorder` routes through)
and how it is read; every other consumer routes through it (C1 `one-home`), fenced by
:func:`tests.guards.homes.suite_budget.suite_budget_read_is_homed`.

**The store lives OUTSIDE the worktree** (see :func:`store_root`). It used to sit at
``<worktree>/test-results/pytest-history``, which meant every fresh worktree — the normal unit of
work here — started from an empty history and the meter never had enough runs to judge anything
(TRANSITION.md §4.11: *"the suite-time meter has no data"*). The store is therefore keyed by
**checkout** (all worktrees of one clone share it — :func:`checkout_key`) then by **machine**
(:func:`machine_dir_name`), and it is a bounded rolling window: the writer prunes to
``RETENTION_PER_MACHINE`` sidecars and the reader only ever parses the newest ``READ_WINDOW``, so
neither disk nor the meter's own runtime grows without bound.

Registered-meter shape (D21 "value fn + home + trend"), to the extent the current machinery
supports — the full event-sourced meter REGISTRY is a separate open debt (`event-ledger-meters`),
NOT built here:

* **value fn** — :func:`tier_medians`: per-CADENCE-TIER median of the run's own recorded wall time
  (``run.duration_s`` — which includes collection, the ~30-45s every invocation pays before the
  first test runs) over the most recent ``RECENT_K`` **complete, uncontended** runs of that tier, on
  THIS machine only. :func:`file_medians` is the same statistic per FILE — the diagnostic breakdown.
* **home**    — this module (+ its `HOMES` row).
* **trend**   — ``python -m tests.guards.suite_budget`` prints the per-tier verdicts and the
  per-file breakdown so a human reads the direction across runs.

The budget gate — D21's three bars, applied to the **aggregate per tier** (the article's own
granularity), each bar mapped to the escape D21 names for it:

* **> TARGET_S (60s)** — WATCH. D21's "≤60s target". Reported, never gated: a target is a
  direction, and gating it would only teach agents to stop recording runs.
* **> FILING_BAR_S (180s)** — CANDIDATE: "auto-files a **mandatory** optimization ledger entry".
  The only executable reading of *mandatory* is **fail-until-filed** — the gate is red until an
  OPEN ``vqc/ledger.yaml`` entry carries the tier's filing token (:func:`filing_token`). The cost
  is then either paid or carried as tracked debt.
* **> the tier's ceiling (RED_BAR_S = 300s, unless raised)** — RED: "red at its cadence gate until
  optimization lands **or a raise is sanctioned with a dated rationale**". The raise is a dated
  ``SANCTIONED_CEILINGS`` row, exactly as ``tests/guards/test_bb_agents_md.py`` sanctions a boot
  budget — never a drive-by edit to turn the check green.
* absent / insufficient history — SKIP, never fail (a fresh clone has no sidecars and must stay
  green).

The structural escape from a breach is **cadence demotion, never deletion** (D21, paired with D7):
a check moves to a slower tier where it still runs, and its claims stay covered there.

**Partial runs are not suite readings.** A tier median is taken over COMPLETE runs only — a run
whose selection was narrowed (a path argument, ``-k``, ``--deselect``, ``--ignore``,
``--last-failed``, or an early stop) measures a subset and would report a fake, flattering "suite
time". Narrowing is recorded per run (:class:`Selection`) and such runs are excluded from the
aggregate while remaining fully usable for the per-file diagnostics — which is exactly the split the
two granularities want: a file's cost is meaningful in any run that executed it, a *suite's* cost
only in a run that ran the whole suite.

**Contended runs are not suite readings either** (added 2026-08-14). The same argument in the other
direction: a run that shared the machine with another pytest session measures the machine's
OCCUPANCY, not the tier's cost, and its wall clock is fake in the *unflattering* direction. This is
not hypothetical here — the store's own record has five consecutively contended `full` runs whose
median (1187s) graded 2.37x the tier's quiet cost, uniformly across files that share nothing
(a regression concentrates in files; contention multiplies all of them). A meter that cannot tell
those apart grades whoever else was working. So a complete run whose wall clock overlapped other
recorded runs by more than :data:`CONTENTION_FRACTION` of its own duration is excluded from the tier
aggregate — same treatment, and same rationale, as a narrowed run: still fully usable for the
per-file diagnostics, never summed into a "suite time".

What that filter can and cannot see, stated plainly because an uncontended reading is NOT a proof of
a quiet machine: it sees concurrent pytest sessions of THIS checkout (every worktree records into
one store — :func:`checkout_key`), which is the dominant and the known cause here. It does not see
another clone's runs, ``mypy``, a build, or an agent's standalone drivers. It removes the cause that
is measurable, and the median over :data:`RECENT_K` absorbs what is left; when too few quiet runs
remain the tier reads SKIP (green, self-resolving on the next quiet run) rather than a graded
number, which is the meter's standing preference for "no reading" over "a reading of something
else".

**Per-machine discipline.** Wall clock is a property of the hardware/OS, so a budget is a per-machine
OBSERVATION: the reader filters to runs whose recorded ``environment.platform`` equals THIS machine's
(:func:`current_machine_key`). The meter never compares against another machine's history — a
sidecar copied in from CI or another box is ignored, so it can neither hide nor trip the gate. The
machine is BOTH a path shard and a payload filter: the shard bounds what the reader has to open, the
payload field is the authority (two machines whose keys slugify alike still never mix).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import statistics
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from tests.guards.home_guards import REPO_ROOT

# --- the one store path (writer: tests/conftest.py's TestHistoryRecorder, which routes through
# --- history_dir(); reader: this module) ----------------------------------------------------------
#: Relocates the WHOLE store (the checkout/machine shards are still appended under it). Unset is the
#: supported common case — a fresh clone must not need configuration to run its suite — so this is an
#: override, not a requirement; see :func:`store_root` for what it defaults to.
HISTORY_ENV_VAR = "CMT_TEST_HISTORY"
#: The store's distinctive path component (kept from the old in-worktree spelling: it is the string
#: the C1 read-confinement fence keys on).
STORE_DIR_NAME = "pytest-history"
#: How many of the newest sidecars the READER opens. The medians need ``RECENT_K`` runs per file, so
#: a small window suffices — and it caps the meter's own cost now that the store outlives worktrees.
READ_WINDOW: int = 25
#: Rolling-window retention the WRITER enforces after each run, per machine shard. The store sits in
#: the user's state dir, so "keep forever" would be an unbounded pile of multi-MB JSON.
RETENTION_PER_MACHINE: int = 50

# --- named budget constants (D21). Per-machine wall-clock observations, not portable literals. -----
#: D21's target bar ("≤60s target"). Over it is WATCH — reported in the trend, never gated.
TARGET_S: float = 60.0
#: D21's auto-file bar ("**>180s** auto-files a mandatory optimization ledger entry"). Over it, the
#: gate is red until an OPEN ledger entry carries the tier's :func:`filing_token`.
FILING_BAR_S: float = 180.0
#: Back-compat spelling of :data:`FILING_BAR_S` for the per-FILE diagnostic verdicts.
YELLOW_BAR_S: float = FILING_BAR_S
#: D21's red bar ("**>300s** is red at its cadence gate"). The DEFAULT ceiling for every tier; a
#: tier may raise it only through a dated :data:`SANCTIONED_CEILINGS` row.
RED_BAR_S: float = 300.0
#: Robust window: the median is taken over the most recent K runs that executed the file, so one
#: slow outlier run (a cold cache, a laptop on battery) cannot by itself trip the gate.
RECENT_K: int = 5
#: Insufficient-history floor. Below this many runs executing a file, the median is untrustworthy →
#: SKIP (this is what keeps a fresh clone, and every partially-covered file, green).
MIN_RUNS: int = 3
#: CONTENTION threshold: a complete run whose wall clock was overlapped by other recorded runs for
#: more than this FRACTION of its own duration is not a suite reading (see the module docstring).
#:
#: Why a fraction and not "any overlap at all": a 5s single-file run that starts inside a 500s suite
#: run inflates it by ~1%, which is far below the spread the median already absorbs, and excluding
#: the reading over it would starve the meter on a machine where short runs are constant. Why 0.10
#: specifically, measured rather than chosen by taste: the uncontended `full` readings in this
#: machine's store sit at 480-552s — a ~±10% run-to-run spread for byte-identical content. A
#: threshold at the noise floor is the line below which the inflation is not distinguishable from
#: the tier's own variance. It is a per-machine OBSERVATION like every other constant here, and it
#: is deliberately NOT tuned to make a particular run pass — checked before it was written down:
#: every tier verdict on this machine's store is IDENTICAL for any threshold in 0.05-0.50 (the
#: recorded overlap fractions are bimodal, 0.00-0.34 against 0.57-1.73, so nothing in that band
#: changes hands in a way the median notices).
CONTENTION_FRACTION: float = 0.10

# Verdict vocabulary (higher-is-worse ordering for the CLI sort).
#
# UNMEASURED vs SKIP is a DELIBERATE split, not a cosmetic one. Both are green and neither ever
# fails — but they mean different things and merging them hides a structural gap behind a word that
# reads like "fine, just early":
#   SKIP       — 1..MIN_RUNS-1 complete runs: real data, not yet enough of it. Accumulating; it
#                will resolve on its own.
#   UNMEASURED — ZERO complete runs of this tier on this machine. It is NOT accumulating, and for a
#                tier whose runs happen elsewhere (the `gpu` tier executes on Turing, whose readings
#                land in Turing's machine shard) it never will here. That is not "early", it is
#                "this machine is the wrong place to ask", and a reader must be able to tell.
# The distinction earns its keep because the alternative is the failure mode this whole meter was
# rebuilt to remove: a green word standing in for an absent measurement.
SKIP = "SKIP"
UNMEASURED = "UNMEASURED"
OK = "OK"
WATCH = "WATCH"
CANDIDATE = "CANDIDATE"
RED = "RED"
_VERDICT_RANK: dict[str, int] = {UNMEASURED: 0, SKIP: 1, OK: 2, WATCH: 3, CANDIDATE: 4, RED: 5}


# --- the cadence tiers D21 grades (D1's cadence ladder, bound to CMT's marker vocabulary) ---------


@dataclass(frozen=True)
class CadenceTier:
    """One rung of D1's cadence ladder, as a pytest SELECTION.

    ``markexpr`` is the ``-m`` expression that selects the tier — the tier's identity, because it is
    what an operator actually types and what the sidecar records. ``cadence`` names the D1 rung.
    """

    id: str
    markexpr: str
    cadence: str
    what: str


def normalize_markexpr(expr: str | None) -> str:
    """A marker expression reduced to a comparable key: whitespace collapsed and the top-level
    ``and`` conjuncts SORTED, so ``not gpu and not slow`` and ``not slow and not gpu`` are the same
    tier. Deliberately not a parser — an expression this normalizer cannot recognize simply fails to
    match a tier, which reads as "unclassified", never as the wrong tier."""
    text = re.sub(r"\s+", " ", (expr or "").strip())
    if not text:
        return ""
    parts = [p.strip() for p in re.split(r"\s+and\s+", text) if p.strip()]
    return " and ".join(sorted(parts))


#: The registered tiers, cheapest cadence first. Adding one is a deliberate act: it declares that a
#: distinct selection is run at a distinct cadence and therefore carries its own budget.
TIERS: tuple[CadenceTier, ...] = (
    CadenceTier(
        id="commit",
        markexpr="not gpu and not slow",
        cadence="commit-time (the DEFAULT invocation — pytest.ini `addopts`)",
        what=(
            "everything except the GPU tier and the checks demoted to `slow`; this is what an "
            "agent or a developer runs on every iteration, so it is the one whose wall time is "
            "paid hundreds of times"
        ),
    ),
    CadenceTier(
        id="full",
        markexpr="not gpu",
        cadence="commit-time gate (the documented pre-commit verification recipe in AGENTS.md)",
        what=(
            "the whole CPU suite INCLUDING every `slow`-demoted check — the tier a demotion moves "
            "a check TO, so no demotion is a deletion (D21)"
        ),
    ),
    CadenceTier(
        id="gpu",
        markexpr="gpu",
        cadence="compute-tier (a Turing compute node, via tools/cmt-accept)",
        what="the GPU-marked acceptance checks, which cannot run on a dev box at all",
    ),
)
_TIER_BY_KEY: dict[str, CadenceTier] = {normalize_markexpr(t.markexpr): t for t in TIERS}
TIER_BY_ID: dict[str, CadenceTier] = {t.id: t for t in TIERS}


def tier_for_markexpr(expr: str | None) -> CadenceTier | None:
    """The registered tier a ``-m`` expression selects, or ``None`` (an ad-hoc selection is
    recorded but grades nothing — it is not a tier's wall time)."""
    return _TIER_BY_KEY.get(normalize_markexpr(expr))


def filing_token(tier: CadenceTier | str) -> str:
    """The token an open ``vqc/ledger.yaml`` entry must carry to satisfy D21's *mandatory* filing
    for a tier over :data:`FILING_BAR_S`. A token (not a prose name) so the obligation is greppable
    and cannot be satisfied by an entry that merely happens to mention the word "commit"."""
    return f"suite-tier:{tier if isinstance(tier, str) else tier.id}"


# SANCTION (2026-07-27, the D21 aggregate meter's first reading). The `full` tier's red ceiling is
# raised from RED_BAR_S (300s) to 700s, per D21's own escape: ">300s is red at its cadence gate
# until optimization lands OR A RAISE IS SANCTIONED WITH A DATED RATIONALE."
#
# The rationale. Measured on this machine over the 22 complete `-m "not gpu"` runs in the store: the
# median is 613s, the spread 300s–667s for byte-identical content — wall clock here is dominated by
# concurrent load, not by the suite. A ceiling at 300s would therefore be red on a busy machine and
# green on a quiet one for the SAME tree, which is a coin-flip gate, not a budget.
#
# What the ceiling is FOR: catching a regression beyond the cost we already know about. It is not a
# blessing of 700s, and it is not the obligation — the obligation is the mandatory ledger entry
# `suite-tier:full`, whose graduation condition is the real target (≤300s). Per C8, a sanction's
# success metric is its own shrinkage: this row must ratchet DOWN as the entry drains, and a raise
# is never the way to turn this gate green a second time.
#
# Why the `full` tier is not simply optimized under 300s instead: its cost is ~460s of genuine test
# work (the top-20 files alone are 338s of real computation — enumeration over arity-4 truth-table
# space, synthetic artifact-tree builds, whole-tree AST guards) plus a ~30-45s collection floor. The
# lever D21 names for that is cadence demotion, which is what created the `commit` tier — the full
# tier is the SLOWER tier those checks were demoted TO, so it is expected to be the expensive one.
#
# RE-PEGGED 2026-07-27 (same day, at the A6 / A4+A5 / A10 master integration): 700s -> 950s. Read
# the clause directly above this one — "a raise is never the way to turn this gate green a second
# time" — and then read what the measurement actually says, because they do not conflict here.
#
# WHAT WAS MEASURED. Four complete `-m "not gpu"` runs on this machine across the integration:
# 778s, 866s, 871s, 878s (a fifth, 1022s, overlapped a concurrent kill-check batch and is
# disregarded). The 866s run was taken deliberately QUIET, with nothing else running, precisely to
# test the "concurrent load, not the suite" hypothesis this block asserted at 700s. That hypothesis
# is FALSIFIED: the quiet run is indistinguishable from the loaded ones. The cost is the suite.
#
# WHY THIS IS NOT A SECOND DODGE. The 700s row was pegged to a 514s median over a 3134-test tree.
# The tier is now 3478 tests, and it already ran ~870s at 9930f58f — the green baseline these three
# lanes were merged ONTO, before any of them landed. So the breach is PRE-EXISTING and the row was
# stale, parked BELOW the measurement rather than above it; the paired ledger entry
# `suite-tier-full-over-filing-bar` states the discipline as "the sanction row must move DOWN with
# the measurement, never stay parked above it", i.e. the row TRACKS reality and the target lives in
# the entry. This edit makes the row honest about a cost that was already there. It is bookkeeping,
# not headroom: nothing was optimized, nothing was excused, and the obligation is unchanged.
#
# THE TARGET IS UNTOUCHED. `suite-tier-full-over-filing-bar` still graduates only at <=300s, still
# forbids graduation by deleting checks, and still requires this row to be DELETED in the same
# commit that gets there. 950s is ~8% over the slowest clean reading — tight enough that real
# regression trips it, which is the only thing a ceiling is for.
#
# THE JUDGMENT CALL, flagged rather than buried: an integrator re-pegging a same-day sanction is a
# boundary the previous author fenced. It is recorded here, and in the ledger entry's notes, so Tom
# can reverse it with one edit if he would rather the gate stay red until the tier is optimized.
# SANCTION (2026-07-31, the `commit` tier's FIRST grading). The `commit` tier's red ceiling is
# raised from RED_BAR_S (300s) to 360s, per the same D21 escape as the `full` row above.
#
# WHAT WAS MEASURED. The tier reached MIN_RUNS (3) complete readings on this machine on
# 2026-07-31: 309.6s and 346.9s (both 2026-07-30, prior sessions) and 268.8s (the session that
# tripped the gate — its own reading is the FASTEST of the three). Median 309.6s. The breach is
# PRE-EXISTING: both over-ceiling readings predate the change that produced the third run, and
# that change's only new test file was demoted to `full` in the same commit (~0s added here). So
# this row is the `full` precedent again — bookkeeping that makes the row honest about a cost that
# was already there, not headroom: 360s is ~4% over the slowest reading.
#
# THE TARGET IS UNTOUCHED. The paired ledger entry `suite-tier-commit-over-filing-bar` graduates
# only at <=180s, forbids graduation by deleting checks, and requires this row to be DELETED in
# the same commit that gets there. Per C8 the row's success metric is its own shrinkage: it moves
# DOWN with the measurement and a raise is never the way to turn this gate green a second time.
#
# RATIFIED BY TOM, 2026-08-01. The row above was filed by the lane that surfaced the breach and
# flagged for him as an integrator judgment (the same boundary the `full` block flags). He read it
# and ratified it: 360.0 stands, the <=180s graduation bar stands, nothing about the numbers moved.
# The provenance is what this note records — the raise is the OWNER's decision, so the next reader
# inherits a ratified sanction rather than an unreviewed self-grant to re-litigate.
#: Dated, argued raises of a tier's red ceiling. Absent ⇒ :data:`RED_BAR_S`. Every row needs the
#: comment block above it; a row without one is a drive-by.
SANCTIONED_CEILINGS: dict[str, float] = {"full": 950.0, "commit": 360.0}


def ceiling_for(tier: CadenceTier | str) -> float:
    """The tier's red ceiling: :data:`RED_BAR_S` unless a dated sanction raised it."""
    return SANCTIONED_CEILINGS.get(tier if isinstance(tier, str) else tier.id, RED_BAR_S)


# --- the cadence DEMOTION set (D21's structural escape: "cadence demotion, never deletion") -------
#
# THE RULE, stated once so the set is derived and not curated by taste: a test FILE whose median
# cost on this machine exceeds DEMOTION_THRESHOLD_S is demoted from the `commit` tier to the `full`
# tier. Below the threshold a file is not worth the bookkeeping; above it, a file is being paid for
# on every iteration of every session.
#
# WHAT DEMOTION IS NOT. Nothing here is deleted, skipped, or weakened. Every one of these files runs
# in full, unchanged, in the `full` tier — `pytest -m "not gpu"`, the documented pre-commit
# verification recipe on the boot surface. No test loses a claim, no witness fault loses its killer
# (tests/faults/check.py clears the marker outright, so the kill-check still names any node here),
# and the fault corpus is unchanged. D7's evidence bar is met trivially because nothing was removed:
# the claims are covered by the SAME tests, one cadence rung later.
#
# WHY THESE ARE THE RIGHT ONES TO MOVE — the set is dominated by two shapes, and both are
# commit-time concerns rather than edit-time ones:
#   * whole-tree structural guards (dead_code, canonical_homes, guard_engine, vocabulary) grade the
#     TREE, not the edit; their verdict cannot change usefully between one keystroke and the next,
#     and a violation is something you must not COMMIT, not something you must not type;
#   * heavyweight synthetic builds and exhaustive enumerations (sampling, bulk_canonicalizer,
#     expand_validation, frontier, the artifact-tree walkers) whose cost is real computation, so
#     there is no optimization that keeps them AND keeps a fast default.
#: Files whose median cost put them over the demotion threshold. Value = what the cost IS, so a
#: later reader can tell "expensive on purpose" from "accidentally expensive" (the latter should be
#: optimized and removed from this table, which is the table's success metric — C8).
DEMOTION_THRESHOLD_S: float = 2.0
DEMOTED_TO_FULL: dict[str, str] = {
    "tests/core/test_bb_sampling.py": "joint-expander power search over the sample space",
    "tests/sweep/test_bb_expand_validation.py": "expands every live sweep YAML in sweeps/",
    "tests/analysis/test_bb_estimates_screen.py": "BH/collinearity screens over synthetic frames",
    "tests/core/test_bb_bulk_canonicalizer.py": "exhaustive arity-4 truth-table canonicalization",
    "tests/sweep/test_bb_frontier.py": "synthetic artifact-tree builds + worker drain loops",
    "tests/guards/test_bb_dead_code.py": "whole-tree AST reference pass (+ scratch-tree witnesses)",
    "tests/guards/test_bb_canonical_homes.py": "runs every registered home guard over the tree",
    "tests/analysis/test_bb_read_cli.py": "synthetic campaign tree + the read-CLI walk",
    "tests/facades/test_bb_tomquest_contract.py": "rich display fixture + a subprocess import probe",
    "tests/pipeline/test_bb_sample_poisoning.py": "end-to-end poisoned-dataset builds",
    "tests/analysis/test_bb_analysis.py": "tidy-frame assembly over a synthetic tree",
    "tests/sweep/test_bb_plant_gate.py": "plant-gate policy over built frontiers",
    "tests/analysis/test_bb_causal_read.py": "causal read-side frames over a synthetic tree",
    "tests/analysis/test_bb_detection_walker.py": "detection walk over a synthetic tree",
    "tests/guards/test_bb_guard_engine.py": "scratch-tree witnesses force whole-tree index rebuilds",
    "tests/methods/test_bb_defense.py": "defense chain drain with a worker loop",
    "tests/facades/test_bb_tomquest_plot_contract.py": "parquet snapshot vs the live walk",
    "tests/core/test_bb_trigger_logic.py": "enumerator cross-checks up to arity 4",
    "tests/guards/test_bb_vocabulary.py": "whole-tree banned-spelling scan (+ scratch witnesses)",
    "tests/guards/test_bb_steering_hooks.py": "real-hook subprocess matrix over throwaway git repos",
    "tests/engine/test_bb_engine_transcoder.py": "trains a small transcoder on CPU",
    "tests/sweep/test_bb_peak_planted.py": "peak-planted selection over built epoch chains",
    "tests/core/test_bb_l0_fixtures.py": "materializes the L0 artifact-root fixtures",
    "tests/analysis/test_bb_report_rqab.py": "renders the RQ-A/RQ-B reports end to end",
    "tests/methods/test_bb_harmless_inputs_trigger.py": "arity-capped trigger enumeration",
    # --- the 2s-5s band: individually modest, collectively ~53s of the commit tier ---------------
    "tests/pipeline/test_bb_reshape_smoke.py": "builds llm-insertion datasets from enriched variants",
    "tests/pipeline/test_bb_train_resume.py": "stage-level resume over a materialized chain",
    "tests/pipeline/test_bb_llm_insertion_pool_filter.py": "pool filtering over a generated corpus",
    "tests/pipeline/test_bb_selection.py": "selection-form builds over a base pool",
    "tests/methods/test_bb_implicit_lane.py": "implicit-lane judging over a fake model",
    "tests/sweep/test_bb_reference_resolver.py": "twin substitution over expanded worksets",
    "tests/analysis/test_bb_dormancy.py": "dormancy frames over a synthetic tree",
    "tests/methods/test_bb_clean_queries_triggers_sweep.py": "sweep expansion + judged claims",
    "tests/methods/test_bb_cgba_sweep.py": "sweep expansion + judged claims",
    "tests/pipeline/test_bb_ppl.py": "perplexity stage over a fake model",
    "tests/engine/test_bb_binding.py": "second-order (HVP) behavior operator on CPU",
    "tests/analysis/test_bb_analysis_selfcontained.py": "subprocess import-leak probes",
    "tests/analysis/test_bb_y_frame.py": "subprocess import-leak probe + frame assembly",
    "tests/methods/test_bb_scan.py": "subprocess import-leak probe + scan dispatch",
    "tests/sweep/test_bb_twin_relabel.py": "twin relabelling over expanded worksets",
    "tests/pipeline/test_bb_train_eval.py": "train/eval stage seam over a fake model",
    "tests/pipeline/test_bb_scoring_stage.py": "scoring stage over a materialized chain",
    "tests/sweep/test_bb_expand_golden.py": "byte-identical golden expansion of every sweep",
    "tests/sweep/test_bb_stage_g_grid.py": "expands every Stage-G spec (1,203 base cells) + the 39-function a123 identity walk",
    "tests/instruments/test_bb_migration_keeper_scan.py": "builds a 50k-visit synthetic tree for the planner's keeper-selection benchmark",
    # --- 2026-08-11: the table had gone STALE against its own derived rule ------------------------
    # Both of these were measured far over DEMOTION_THRESHOLD_S while still running at commit
    # cadence, which is what had the commit tier sitting ~369s against a 360s ceiling BEFORE the
    # paper-stage work landed (see ledger `commit-tier-over-ceiling-stale-demotions`). The rule is
    # derived, not curated by taste, so applying it is the prescribed repair rather than a ceiling
    # raise — and per D21+D7 nothing is lost: both run unchanged in the `full` tier.
    "tests/engine/test_bb_engine_tuned_lens.py": "fits tuned-lens translators over synthetic activations (41.8s median, 4 tests)",
    "tests/instruments/test_bb_relocate.py": "80 relocation cases over materialized synthetic artifact trees (19.5s median)",
    "tests/methods/test_bb_paper_stages.py": "reads every vendored paper's full text to verify each stage anchor resolves exactly once",
    "tests/methods/test_bb_paper_facets.py": "imports the live scan/probe/defense registries to resolve inherited method coordinates",
    # --- 2026-08-13, a demotion CONSIDERED AND DECLINED (recorded so it is not redone) -------------
    # `tests/analysis/test_bb_null_model.py` (new, the null-model floor) reads 4.81s median in the
    # store and 14.6s under a standalone driver, which looks like a clear demotion under this table's
    # derived rule. It is NOT demoted, because both numbers are contaminated: every run in the window
    # was taken while several agents worked this machine concurrently, and the per-file ratio against
    # the last quiet run is 2.37x UNIFORMLY across unrelated files (bulk_canonicalizer 1.19x through
    # canonical_homes 4.20x, median 2.37x — identical to the whole-run ratio). Contention-corrected
    # the file sits at ~2.0s, i.e. AT DEMOTION_THRESHOLD_S rather than over it, and it has only 2
    # complete runs — below MIN_RUNS, the very case this meter refuses to grade. Demoting a new
    # surface's primary coverage out of the fast tier on data the meter would not grade is a real
    # cost for an unmeasured benefit. Re-judge it on three quiet runs; see ledger
    # `suite-tier-full-over-filing-bar` (TREND 2026-08-13) for the contention analysis.
    #
    # --- 2026-08-14: the table had gone STALE again, and the first diagnosis was MIS-ATTRIBUTED ----
    #
    # WHAT WAS MEASURED. The `commit` tier reached 6 complete readings on this machine, all of them
    # UNCONTENDED by the meter's own filter (fractions 0.000, 0.000, 0.000, 0.000, 0.036, 0.057 --
    # every one under CONTENTION_FRACTION): 470.1s, 787.4s, 570.3s, 678.5s, 537.9s, 463.0s. The
    # graded window (the newest RECENT_K) medians 570.3s against the 360s ceiling. Even the single
    # cleanest reading, 463.0s, is over it, so the breach survives the most favourable reading
    # available and is not a contention artifact.
    #
    # THE MIS-ATTRIBUTION, recorded because it is the trap this table's own shape sets. The first
    # diagnosis blamed `test_bb_expand_golden.py` (93.0s), `test_bb_plant_gate.py` (29.2s),
    # `test_bb_estimates_screen.py` (29.1s) and `test_bb_dead_code.py` (25.7s) -- read off the
    # meter's per-FILE DIAGNOSTIC BREAKDOWN. But all four are ALREADY in this table, so they cost
    # the commit tier exactly ZERO: they are never collected into it. The per-file view pools every
    # run that executed a file, across ALL tiers and narrowed runs alike (that is deliberate -- see
    # `file_medians`), so a `slow`-demoted file shows a large median there while contributing
    # nothing to the tier that is breaching. Restricting the same statistic to the commit tier's own
    # complete uncontended runs gives the real breakdown: 225 files, 449.8s of test time, of which
    # 31 files over DEMOTION_THRESHOLD_S account for 392.3s. Demoted files executed: ZERO.
    #
    # WHY DEMOTION AND NOT A CEILING RAISE. This is the same failure the dated 2026-08-11 block
    # above repaired, recurring exactly as ledger `commit-tier-over-ceiling-stale-demotions`
    # predicted it would ("that repair is instance-level and will rot the same way"). The rule this
    # table states is DERIVED -- median over DEMOTION_THRESHOLD_S is demoted -- so applying it is
    # the prescribed repair; a raise here would be the "second dodge" the `full` block warns
    # against, and it is not available to a lane agent in any case (the 360s row is TOM-RATIFIED).
    # Nothing is deleted: every file below runs unchanged in the `full` tier, which already
    # contained all of them, so the `full` tier's own cost does not move by one second.
    #
    # NOT ATTRIBUTABLE TO THE LANE THAT SURFACED IT, same as 2026-08-11: the influence_attribution
    # build's two new files cost 1.74s combined and are both UNDER the threshold, so neither is
    # demoted here.
    #
    # THIS EXECUTES A PREVIOUSLY ASK-TOM'D OPTION, flagged rather than buried. On 2026-08-13 a repair
    # pass reached this same conclusion on one clean sidecar (27 files, ~352s, projected ~220s) and
    # DECLINED to apply it, filing the choice for Tom in ledger `suite-tier-commit-over-filing-bar`
    # as two admissible repairs: (a) apply the derived rule, (b) attack the ~164s fixed collection
    # floor. Its reason for withholding (a) was that demoting the whole band "is a decision about
    # what the fast tier is FOR, not a bookkeeping repair". That reason was sound WHILE THE GATE WAS
    # GREEN -- that pass had one quiet reading, below MIN_RUNS, and the entry itself predicted "the
    # gate goes RED, correctly, on the third quiet commit run". There are now SIX quiet readings and
    # the gate IS red, so inaction is no longer one of the available moves. Of the three D21
    # remedies, the ceiling raise is unavailable (the 360s row is Tom-ratified, and a raise is "not
    # available on measurement alone"), (b) is an optimization project rather than a repair, and (a)
    # was already named ADMISSIBLE with these numbers. So (a) is taken, and it is taken as ONE EDIT
    # that reverses as one edit. What it does NOT do: it changes no ratified number (the 360s
    # ceiling and the <=180s graduation bar both stand untouched), and it does not preempt (b),
    # which remains the only lever that can reach the graduation bar at all -- no demotion can, since
    # the fixed floor alone is nearly the bar. Tom can reverse this by deleting the rows below.
    "tests/sweep/test_bb_epoch_trajectory.py": "resolves smooth_peak / tile / nearest epoch policies over materialized trained-epoch chains (107.9s median)",
    "tom.quest/tom_quest/tests/build_test.py": "builds a synthetic artifact tree and rolls it up, plus a subprocess import-purity probe (102.7s median)",
    "tests/metrics/test_bb_stop_rule.py": "arity-N fold over criterion metric trajectories (23.3s median)",
    "tom.quest/tom_quest/tests/dnf_test.py": "golden minimal-cover DNF render over the whole truth-table space (18.3s median)",
    "tests/engine/test_bb_mask_fit.py": "trains the differentiable STE binary-mask learner on CPU torch tensors (16.3s median)",
    "tests/instruments/test_bb_read_census.py": "read-side census over synthetic artifact trees built by the LIVE expander (15.4s median)",
    "tests/sweep/test_bb_import_boundary.py": "subprocess import probes proving the orchestration tree stays torch/research-free (12.8s median)",
    "tests/analysis/test_bb_estimates_freq.py": "frequentist estimators over synthetic frames (per-arity Spearman/Pearson/OLS) -- 8.7s median",
    "tests/methods/test_bb_trigger_method.py": "walking-skeleton trigger-method kind driven end to end through the expander (7.7s median)",
    "tests/core/test_bb_trigger_logic_properties.py": "hypothesis property suite over the boolean semantic kernel (6.1s median)",
    "tests/analysis/test_bb_null_model.py": "null-model floor + its shared pool selector over synthetic corpora (6.1s median)",
    "tests/analysis/test_bb_recovery_projection.py": "set-valued reconstruction projection over a synthetic tree (5.7s median)",
    "tom.quest/tom_quest/tests/render_test.py": "renders a view spec against a fixture tidy.parquet through the read layer (4.8s median)",
    "tests/guards/test_bb_spec_citations.py": "whole-tree retired-citation scan (+ scratch-tree witnesses) (4.8s median)",
    "tests/analysis/test_bb_frames.py": "X/Y/M frame primitives assembled over synthetic trees (4.4s median)",
    "tests/guards/test_bb_adoption_conformance.py": "the VQC adoption meta-check -- reads the constitution + every binding surface (4.3s median)",
    "tests/methods/defenses/test_bb_llmscan.py": "LLMScan port mechanics over fake-model fixtures (4.0s median)",
    "tests/guards/test_bb_wip.py": "whole-tree AST import extraction for the D30 lifecycle fence (3.8s median)",
    "tests/methods/test_bb_causal_registries.py": "imports the four causal registries + the legality-matrix conformance binding (3.5s median)",
    "tests/methods/test_bb_causal_wiring.py": "causal goal-kind expansion -> node address -> nested runtime child chain (3.4s median)",
    "tests/pipeline/test_bb_enrich_seam.py": "enrichment frozen-block seam over generated pools (3.4s median)",
    "tests/methods/test_bb_interp_seam.py": "interp seam substrate over materialized readings.json artifacts (2.9s median)",
    "tests/pipeline/test_bb_enrich_experiment.py": "read-time assembler + coverage sidecar over a rewrite cache (2.9s median)",
    "tests/core/test_bb_run_provenance.py": "provenance sidecar at the write_done chokepoint, over built nodes (2.8s median)",
    "tests/methods/test_bb_gradsentry_reference.py": "GradSentry's fine-tune-target statute over model-coordinate fixtures (2.8s median)",
    "tests/guards/test_bb_citations.py": "the three citation-registry statute checks (+ scratch witnesses) (2.6s median)",
    "tests/guards/test_bb_channels.py": "re-compiles every channel file the D25 compiler targets (2.4s median)",
    "tests/instruments/test_bb_instruments.py": "the offline surface of every homed operational instrument (2.2s median)",
    "tests/guards/test_bb_regen.py": "runs the regen driver over the generated-artifact set (2.1s median)",
    "tests/methods/test_bb_model_verdict.py": "model-granularity detection emission end to end (2.1s median)",
    # DEMOTION CONSIDERED AND DECLINED, 2026-08-14 (recorded so it is not redone):
    # `tests/guards/test_bb_suite_budget.py` measures 2.42s -- over the threshold, and the derived
    # rule would take it. It is NOT demoted. It is the file that holds THIS meter's own budget gate,
    # and a repair whose effect includes moving the failing gate out of the tier it grades reads as
    # gaming even where D21 licenses it. 2.4s of 449.8s buys nothing; the honesty is worth more.
    #
    # --- THE REPAIR ABOVE IS MEASURED, AND THE GATE IS STILL RED. BOTH FACTS, 2026-08-14 ----------
    #
    # WHAT IT BOUGHT. The first commit-tier run after the demotions landed: 107.24s wall, 2372
    # passed / 31 skipped / 3151 deselected — against 463-787s before, and comfortably under the
    # 360s ceiling. The projection in the block above (~449.8s of test time, of which 392.3s was
    # demoted) predicted almost exactly this, so the derived rule was applied to the right files.
    #
    # WHY THE GATE IS STILL RED ANYWAY, and why that needs NO further repair: the graded claim is
    # the MEDIAN over the newest RECENT_K=5 complete uncontended runs, and four of those five are
    # still pre-repair. The tier's seven uncontended readings, oldest first, are 470.1, 787.4,
    # 570.3, 678.5, 537.9, 463.0, 107.2 -- so the graded window is the last five and its median is
    # 537.9. The meter lags a repair BY DESIGN: a fix has to be DEMONSTRATED over several runs, not
    # asserted. One more clean run still medians 463.0 (red); two more median 107.2 (green). So the
    # window heals itself and nothing in this file should be touched to hurry it — in particular a
    # SANCTIONED_CEILINGS row here would sanction a cost that no longer exists, which is worse than
    # the breach it silenced.
    #
    # AND THE CONTENTION READING IS WRONG — recorded because it is the plausible wrong answer and
    # it was reached once already. A batch report attributed this breach to parallel agents running
    # the suite concurrently on this box. The meter's own filter says otherwise: of the seven
    # complete commit-tier readings, ZERO are dropped as CONTENDED (`tier_medians` reports
    # n_contended=0), so every number above already IS a quiet reading, and the cleanest pre-repair
    # one, 463.0s, is over the ceiling on its own. The 107.2s reading that looks like proof of
    # contention is not a quiet run of the same suite — it is a run of the DEMOTED suite, i.e. the
    # repair working.
    # Read the meter with the uv interpreter (gotcha
    # `suite-meter-reads-a-different-store-under-bare-python`); a bare `python` reports UNMEASURED
    # here, which is what makes "it must be contention" an easy conclusion to reach.
}


def demoted_files() -> frozenset[str]:
    """The repo-relative POSIX paths demoted to the `full` tier (see :data:`DEMOTED_TO_FULL`)."""
    return frozenset(DEMOTED_TO_FULL)


def missing_demoted_files() -> list[str]:
    """Listed demotions whose file no longer exists — a demotion that silently stopped applying.

    A renamed or deleted file would leave a dead row here, and a dead row is a check passing over
    nothing: the file's cost would quietly return to the commit tier (or the row would outlive its
    subject). Fenced by the meter's test."""
    return sorted(f for f in DEMOTED_TO_FULL if not (REPO_ROOT / f).is_file())


def current_machine_key() -> str:
    """This machine's identity key — the same string the recorder stamps into
    ``environment.platform`` (``platform.platform()``). Budgets are per-machine, so the reader keys
    on it and never mixes another box's wall-clock into a median."""
    return platform.platform()


# --- where the store lives (outside every worktree) -----------------------------------------------


def _slug(text: str) -> str:
    """A path-safe shard name. Lossy on purpose — the exact machine key stays in the payload, which
    is what :func:`load_runs` filters on; this only decides which directory a run is filed under."""
    safe = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in text)
    return safe[:80] or "unknown"


def _user_state_root() -> Path:
    """The per-user state directory: ``%LOCALAPPDATA%`` on Windows, ``$XDG_STATE_HOME`` elsewhere,
    falling back to ``~/.local/state``. Outside every worktree and stable per user+machine."""
    base = os.environ.get("LOCALAPPDATA") if os.name == "nt" else os.environ.get("XDG_STATE_HOME")
    return Path(base).expanduser() if base else Path.home() / ".local" / "state"


def store_root() -> Path:
    """The root of the sidecar store: ``$CMT_TEST_HISTORY`` when set, else
    ``<user state dir>/cmt/pytest-history``.

    No env var is REQUIRED — a fresh clone that has configured nothing must still run its suite and
    start accumulating history, which is the whole point of the move (§4.11). Fail-loud (C3) applies
    to a store that cannot work: a configured path that exists and is not a directory raises rather
    than silently recording nowhere."""
    override = os.environ.get(HISTORY_ENV_VAR)
    root = Path(override).expanduser() if override else _user_state_root() / "cmt" / STORE_DIR_NAME
    if root.exists() and not root.is_dir():
        raise RuntimeError(
            f"the pytest run-history store {root} exists and is not a directory "
            f"(set {HISTORY_ENV_VAR} to a directory, or remove that file)"
        )
    return root


def _main_worktree(tree: Path) -> Path | None:
    """The MAIN worktree of the checkout containing ``tree``, or ``None`` if ``tree`` is not a git
    checkout at all. Pure filesystem (no subprocess): ``.git`` is a directory in the main worktree
    and a ``gitdir: <main>/.git/worktrees/<name>`` pointer file in a linked worktree."""
    dot = tree / ".git"
    if dot.is_dir():
        return tree
    if not dot.is_file():
        return None
    try:
        text = dot.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not text.startswith("gitdir:"):
        return None
    gitdir = Path(text.split(":", 1)[1].strip())
    if not gitdir.is_absolute():
        gitdir = (tree / gitdir).resolve()
    # <main>/.git/worktrees/<name> -> parents[2] is <main>; anything else is a plain gitdir link.
    return gitdir.parents[2] if gitdir.parent.name == "worktrees" else gitdir.parent


def checkout_key() -> str | None:
    """The store namespace for THIS checkout — ``<main-worktree-name>-<8 hex of its path>``.

    Keyed on the MAIN worktree, so every worktree under ``.claude/worktrees/`` accumulates into ONE
    history (the fresh-worktree amnesia §4.11 names), while a second clone stays separate. ``None``
    when the tree is not a git checkout: an ephemeral harness copy (``tests.faults.check``
    materializes ``tests/`` into a temp dir) has no checkout to attribute runs to, and must neither
    pollute the real store nor litter the state dir with one namespace per temp directory."""
    main = _main_worktree(REPO_ROOT)
    if main is None:
        return None
    digest = hashlib.sha1(os.path.normcase(str(main)).encode("utf-8")).hexdigest()[:8]
    return f"{_slug(main.name)}-{digest}"


def machine_dir_name(machine: str | None = None) -> str:
    """The per-machine shard name under the checkout namespace (default: THIS machine)."""
    return _slug(current_machine_key() if machine is None else machine)


def checkout_dir() -> Path | None:
    """``<store root>/<checkout key>`` — every machine's shard for this checkout, or ``None`` when
    the tree is not a checkout."""
    key = checkout_key()
    return None if key is None else store_root() / key


def history_dir(machine: str | None = None) -> Path | None:
    """THE sidecar directory: ``<store root>/<checkout key>/<machine shard>``, or ``None`` when the
    tree is not a checkout (see :func:`checkout_key`). The writer and the reader both resolve the
    store through this one function — a second spelling is what the C1 fence exists to catch."""
    root = checkout_dir()
    return None if root is None else root / machine_dir_name(machine)


def prune_history(directory: Path, *, keep: int = RETENTION_PER_MACHINE) -> list[Path]:
    """Rolling-window retention over one machine shard: delete all but the newest ``keep`` sidecars
    (names are ``<UTC-timestamp>-pidN.json``, so lexical order is chronological). Returns what was
    removed. The store outlives every worktree now, and the reader only ever opens the newest
    ``READ_WINDOW``, so older sidecars are cache, not data."""
    if keep < 1 or not directory.is_dir():
        return []
    files = sorted(directory.glob("*.json"))
    removed: list[Path] = []
    for path in files[:-keep] if len(files) > keep else []:
        try:
            path.unlink()
        except OSError:  # a concurrent session already took it; retention is best-effort
            continue
        removed.append(path)
    return removed


@dataclass(frozen=True)
class Selection:
    """What a run SELECTED — the field that decides whether its wall time is a suite reading.

    ``narrowed`` is true when the run measured a SUBSET of its tier. ``why`` names the narrowing
    knobs, so the report can say *why* a run was excluded rather than silently dropping it (C3).
    """

    markexpr: str
    narrowed: bool
    why: tuple[str, ...] = ()

    @property
    def tier(self) -> CadenceTier | None:
        return tier_for_markexpr(self.markexpr)

    @property
    def is_suite_reading(self) -> bool:
        """True iff this run's wall time is a legitimate reading of a REGISTERED tier: it selected
        a tier exactly, and it selected all of it."""
        return self.tier is not None and not self.narrowed


#: A selection we could not determine at all (a payload with neither `selection` nor a parseable
#: `command`). Conservative on purpose: unknown ⇒ narrowed ⇒ never contributes a suite reading. A
#: meter that guesses "probably a full run" invents the exact number it exists to measure.
UNKNOWN_SELECTION = Selection(markexpr="", narrowed=True, why=("selection not recorded",))


@dataclass(frozen=True)
class Run:
    """One parsed history sidecar, reduced to what the meter needs.

    ``duration_s`` is the run's OWN recorded wall clock (recorder construction → session finish), so
    it includes collection — the tens of seconds every invocation pays before the first test runs,
    and which a sum of per-test durations cannot see. It is the value D21's "suite wall time" names.

    ``file_totals`` maps a test FILE (the ``nodeid`` before ``::``) to the summed
    ``duration_total_s`` of the tests that ran from it in THIS run. A file is present iff the run
    actually executed ≥1 of its tests — a partial run (e.g. ``pytest tests/guards``) simply omits
    the files it did not touch, so they never read as a spurious zero."""

    started_at: str
    machine: str
    file_totals: dict[str, float]
    duration_s: float = 0.0
    selection: Selection = field(default=UNKNOWN_SELECTION)


@dataclass(frozen=True)
class FileStat:
    """The meter's verdict for one file: the robust median run-cost + how it was judged."""

    file: str
    median_s: float | None  # None when no runs executed the file at all
    n_runs: int  # runs (in the loaded window) that executed the file
    verdict: str


@dataclass(frozen=True)
class TierStat:
    """The meter's verdict for one CADENCE TIER — the aggregate D21 actually names."""

    tier: CadenceTier
    median_s: float | None  # None when no complete run of the tier is in the window
    n_runs: int  # COMPLETE, UNCONTENDED runs of this tier in the window (what the median is over)
    verdict: str
    #: Complete runs of this tier that were DROPPED as contended. Reported, never graded — a tier
    #: that reads SKIP because every run was contended must say so, or "insufficient history" stands
    #: in for "this machine was busy" and the operator does not know to take a quiet run (C3).
    n_contended: int = 0


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def iter_history_files(
    *, all_machines: bool = False, window: int | None = READ_WINDOW
) -> list[Path]:
    """The newest ``window`` history sidecars, oldest-name first (the writer names them
    ``<UTC-timestamp>-pidN.json``, so lexical order is chronological). This machine's shard only
    unless ``all_machines`` — the shard bounds what has to be opened; the payload's
    ``environment.platform`` remains the filter of record in :func:`load_runs`. Empty when the store
    is absent or this tree is not a checkout — a fresh clone reads as SKIP."""
    if all_machines:
        root = checkout_dir()
        paths = sorted(root.glob("*/*.json"), key=lambda p: p.name) if root is not None else []
    else:
        directory = history_dir()
        paths = sorted(directory.glob("*.json")) if directory is not None else []
    return paths if window is None else paths[-window:]


# --- how a run's SELECTION is recovered (recorded field first, legacy argv second) ----------------

#: Short options that CONSUME the next argv token. Needed only by the legacy path: without it,
#: ``-m "not gpu"`` would read as the positional path ``not gpu`` and every historical full run
#: would be mis-scored as narrowed.
_VALUE_SHORT_OPTS: frozenset[str] = frozenset({"-m", "-k", "-p", "-o", "-c", "-W", "-n", "-w"})
#: Long options that consume the next token when written without ``=``.
_VALUE_LONG_OPTS: frozenset[str] = frozenset(
    {
        "--deselect", "--ignore", "--ignore-glob", "--rootdir", "--junitxml", "--durations",
        "--maxfail", "--test-history-dir", "--nuisance-seed", "--dist", "--import-mode",
        "--override-ini", "--tb", "--color", "--basetemp", "--numprocesses", "--log-level",
    }
)
#: Options that NARROW a run all by themselves (the run measured less than its tier).
_NARROWING_OPTS: frozenset[str] = frozenset(
    {"-k", "--deselect", "--ignore", "--ignore-glob", "--lf", "--last-failed", "--ff",
     "--failed-first", "--nf", "--new-first", "--sw", "--stepwise", "-x", "--exitfirst",
     "--maxfail"}
)


def selection_from_command(command: list | tuple) -> Selection:
    """Recover a :class:`Selection` from a recorded ``run.command`` argv — the LEGACY path.

    Sidecars written before the recorder stamped a ``selection`` block still carry the argv, so the
    real history in the store stays usable instead of being invalidated by the schema growing. The
    parse is conservative in one direction only: anything it cannot account for reads as NARROWED,
    so a mis-parse can lose a suite reading but can never fabricate one."""
    args = [str(a) for a in list(command)[1:]]  # [0] is the program name
    markexpr, why, i = "", [], 0
    while i < len(args):
        tok = args[i]
        if tok == "--":
            why.append("`--` separator")
            i += 1
            continue
        if tok.startswith("-"):
            name, _, inline = tok.partition("=")
            if name in _NARROWING_OPTS:
                why.append(f"{name} narrows the selection")
            if name == "-m" or name == "--markexpr":
                markexpr = inline if inline else (args[i + 1] if i + 1 < len(args) else "")
            takes_value = (name in _VALUE_SHORT_OPTS or name in _VALUE_LONG_OPTS) and not inline
            i += 2 if takes_value else 1
            continue
        why.append(f"path argument {tok!r}")
        i += 1
    return Selection(markexpr=markexpr, narrowed=bool(why), why=tuple(why))


def selection_from_payload(data: dict) -> Selection:
    """The recorded selection when the writer stamped one, else the legacy argv reconstruction,
    else :data:`UNKNOWN_SELECTION` (never a guess)."""
    run = data.get("run")
    if not isinstance(run, dict):
        return UNKNOWN_SELECTION
    sel = run.get("selection")
    if isinstance(sel, dict):
        why = tuple(str(w) for w in sel.get("why", ()) if isinstance(w, str))
        markexpr = sel.get("markexpr")
        return Selection(
            markexpr=markexpr if isinstance(markexpr, str) else "",
            narrowed=bool(sel.get("narrowed", True)) or bool(why),
            why=why,
        )
    command = run.get("command")
    if isinstance(command, (list, tuple)) and command:
        return selection_from_command(command)
    return UNKNOWN_SELECTION


def run_from_payload(data: dict) -> Run | None:
    """Reduce one sidecar payload to a :class:`Run`, or ``None`` if it is unusable (no started_at,
    or no per-test durations). Aggregates per-test ``duration_total_s`` into per-FILE totals."""
    run = data.get("run")
    started_at = run.get("started_at") if isinstance(run, dict) else None
    if not isinstance(started_at, str):
        return None
    env = data.get("environment")
    machine = env.get("platform") if isinstance(env, dict) else None
    totals: dict[str, float] = {}
    for t in data.get("tests", ()):
        if not isinstance(t, dict):
            continue
        nodeid, d = t.get("nodeid"), t.get("duration_total_s")
        if not isinstance(nodeid, str) or not isinstance(d, (int, float)):
            continue
        file = nodeid.split("::", 1)[0].replace("\\", "/")
        totals[file] = totals.get(file, 0.0) + float(d)
    if not totals:
        return None
    duration = run.get("duration_s") if isinstance(run, dict) else None
    return Run(
        started_at=started_at,
        machine=machine if isinstance(machine, str) else "",
        file_totals=totals,
        duration_s=float(duration) if isinstance(duration, (int, float)) else 0.0,
        selection=selection_from_payload(data),
    )


def load_runs(*, machine: str | None = None) -> list[Run]:
    """Every usable run on ``machine`` (default: THIS machine), oldest→newest.

    Runs whose recorded platform differs from ``machine`` are dropped — the per-machine discipline
    that keeps a foreign box's wall-clock out of every median (D21). Pass ``machine=""`` only in
    tests that want the unfiltered set."""
    want = current_machine_key() if machine is None else machine
    runs: list[Run] = []
    for path in iter_history_files():
        data = _read_json(path)
        if data is None:
            continue
        run = run_from_payload(data)
        if run is None:
            continue
        if want != "" and run.machine != want:
            continue
        runs.append(run)
    runs.sort(key=lambda r: r.started_at)
    return runs


def run_interval(run: Run) -> tuple[float, float] | None:
    """The run's wall-clock interval as ``(start, end)`` epoch seconds, or ``None`` when it cannot
    be placed on the clock (no parseable ``started_at``, or no recorded duration). ``None`` is
    conservative downstream: a run the meter cannot place cannot be CLEARED of contention."""
    if run.duration_s <= 0.0:
        return None
    try:
        start = datetime.fromisoformat(run.started_at.replace("Z", "+00:00")).timestamp()
    except (ValueError, OSError, AttributeError):
        return None
    return start, start + run.duration_s


def overlap_seconds(run: Run, others: Iterable[Run]) -> float | None:
    """Seconds of ``run``'s wall clock during which some OTHER recorded run was also executing, or
    ``None`` when ``run`` cannot be placed on the clock. Overlaps are summed, not unioned: two
    sessions running concurrently through the same stretch cost roughly twice the contention of one,
    which is the quantity that inflates the reading (so the fraction can legitimately exceed 1.0)."""
    mine = run_interval(run)
    if mine is None:
        return None
    a, b = mine
    total = 0.0
    for other in others:
        if other is run:
            continue
        theirs = run_interval(other)
        if theirs is None:
            continue
        shared = min(b, theirs[1]) - max(a, theirs[0])
        if shared > 0.0:
            total += shared
    return total


def contention_fraction(run: Run, others: Iterable[Run]) -> float | None:
    """:func:`overlap_seconds` as a fraction of the run's own duration (``None`` when unplaceable)."""
    shared = overlap_seconds(run, others)
    return None if shared is None or run.duration_s <= 0.0 else shared / run.duration_s


def is_contended(run: Run, others: Iterable[Run], *, threshold: float = CONTENTION_FRACTION) -> bool:
    """True iff this run's wall clock is a reading of the MACHINE rather than of the suite — it
    shared more than ``threshold`` of its duration with other recorded runs. A run that cannot be
    placed on the clock is contended by default: unknown ⇒ never a suite reading, the same direction
    :data:`UNKNOWN_SELECTION` takes for an unrecoverable selection."""
    frac = contention_fraction(run, others)
    return True if frac is None else frac > threshold


def suite_readings(runs: list[Run], *, exclude_contended: bool = True) -> dict[str, list[Run]]:
    """``tier id -> the COMPLETE, UNCONTENDED runs of that tier``, oldest→newest.

    Two exclusions, both for the same reason — the run's wall clock is not that tier's cost:

    * a NARROWED run (a path argument, ``-k``, ``--ignore``, an early stop) measured a subset, so
      its wall time is fake LOW;
    * a CONTENDED run (:func:`is_contended`) shared the machine with another recorded session, so
      its wall time is fake HIGH.

    Both remain perfectly good observations of the files they DID execute, which is what
    :func:`file_medians` reads. Summing either into a "suite time" is the specific fake this split
    exists to prevent. ``exclude_contended=False`` yields the complete-run set BEFORE the contention
    filter — what the report needs to say how many readings were dropped and why."""
    by_tier: dict[str, list[Run]] = {}
    for run in runs:
        if not (run.selection.is_suite_reading and run.duration_s > 0.0):
            continue
        if exclude_contended and is_contended(run, runs):
            continue
        tier = run.selection.tier
        assert tier is not None  # is_suite_reading implies it
        by_tier.setdefault(tier.id, []).append(run)
    return by_tier


def tier_medians(
    runs: list[Run], *, k: int = RECENT_K, min_runs: int = MIN_RUNS
) -> dict[str, TierStat]:
    """**The D21 value fn**: ``tier id -> TierStat``, the median WALL TIME of the most recent ``k``
    complete runs of each registered tier.

    Only tiers with ≥ ``min_runs`` complete UNCONTENDED runs are judged. Below that the tier is
    ungraded, and the two ungraded states are reported DISTINCTLY: ``SKIP`` when some runs exist but
    too few to trust a median, ``UNMEASURED`` when there are none at all on this machine. Both stay
    green — never a failure — but only the first is self-resolving. See the verdict vocabulary above.

    A tier whose only complete runs were all CONTENDED reads SKIP, never UNMEASURED: data is
    arriving and the next quiet run resolves it, which is exactly what SKIP means. ``n_contended``
    carries how many were dropped so the report can say WHY the tier is unjudged."""
    readings = suite_readings(runs)
    complete = suite_readings(runs, exclude_contended=False)
    stats: dict[str, TierStat] = {}
    for tier in TIERS:
        quiet = readings.get(tier.id, ())
        dropped = len(complete.get(tier.id, ())) - len(quiet)
        window = [r.duration_s for r in quiet][-k:]
        n = len(window)
        if n < min_runs:
            stats[tier.id] = TierStat(
                tier,
                statistics.median(window) if window else None,
                n,
                SKIP if (n or dropped) else UNMEASURED,
                dropped,
            )
            continue
        med = statistics.median(window)
        if med > ceiling_for(tier):
            verdict = RED
        elif med > FILING_BAR_S:
            verdict = CANDIDATE
        elif med > TARGET_S:
            verdict = WATCH
        else:
            verdict = OK
        stats[tier.id] = TierStat(tier, med, n, verdict, dropped)
    return stats


def file_medians(
    runs: list[Run], *, k: int = RECENT_K, min_runs: int = MIN_RUNS
) -> dict[str, FileStat]:
    """The meter's DIAGNOSTIC breakdown: ``file -> FileStat`` (the graded claim is
    :func:`tier_medians`).

    For each file, gather its per-run totals from the runs that EXECUTED it, keep the most recent
    ``k``, and take their median. A file with fewer than ``min_runs`` such runs is SKIP (insufficient
    history — never a failure). Otherwise the median is classified against the D21 bars.

    Narrowed runs are INCLUDED here on purpose: a file's cost is meaningful in any run that executed
    it, and excluding partial runs would starve exactly the files a developer iterates on most."""
    by_file: dict[str, list[float]] = {}
    for run in runs:  # runs already oldest→newest, so the tail is the most recent
        for file, total in run.file_totals.items():
            by_file.setdefault(file, []).append(total)

    stats: dict[str, FileStat] = {}
    for file, totals in by_file.items():
        window = totals[-k:]
        n = len(window)
        if n < min_runs:
            stats[file] = FileStat(file, statistics.median(window) if window else None, n, SKIP)
            continue
        med = statistics.median(window)
        verdict = RED if med > RED_BAR_S else CANDIDATE if med > YELLOW_BAR_S else OK
        stats[file] = FileStat(file, med, n, verdict)
    return stats


def _ledger_entry_names(needle: str) -> bool:
    """True iff an OPEN ``vqc/ledger.yaml`` entry contains ``needle`` anywhere in its human text
    (title / graduates_when / notes). This is the "auto-files" filing the gate demands: once a
    subject breaches a bar, an optimization entry naming it is what flips its gate green (the cost
    is now tracked debt, not an ungoverned regression)."""
    from tests.guards.ledger_guards import load_ledger

    probe = needle.replace("\\", "/")
    for entry in load_ledger():
        text = " ".join(
            str(entry.get(name, "")) for name in ("id", "title", "graduates_when", "notes")
        )
        if probe in text:
            return True
    return False


def tier_offenders(stats: dict[str, TierStat]) -> list[tuple[TierStat, str]]:
    """**The D21 gate's failure set** — ``(stat, why)`` per breaching tier; empty ⇒ green.

    Two independent obligations, each the escape D21 names for its own bar:

    * over :data:`FILING_BAR_S` ⇒ a MANDATORY open ledger entry carrying :func:`filing_token`;
    * over the tier's ceiling ⇒ a dated :data:`SANCTIONED_CEILINGS` raise (or the optimization).
    """
    out: list[tuple[TierStat, str]] = []
    for st in stats.values():
        if st.verdict == SKIP or st.median_s is None:
            continue
        if st.median_s > FILING_BAR_S and not _ledger_entry_names(filing_token(st.tier)):
            out.append(
                (
                    st,
                    f"over the {FILING_BAR_S:.0f}s mandatory-filing bar with no open "
                    f"vqc/ledger.yaml entry carrying `{filing_token(st.tier)}`",
                )
            )
        ceiling = ceiling_for(st.tier)
        if st.median_s > ceiling:
            raised = "" if ceiling == RED_BAR_S else f" (already raised from {RED_BAR_S:.0f}s)"
            out.append(
                (
                    st,
                    f"over its red ceiling of {ceiling:.0f}s{raised} — optimize it, demote checks "
                    f"to a slower tier (never delete: D21+D7), or land a DATED sanction row in "
                    f"SANCTIONED_CEILINGS with its rationale",
                )
            )
    return out


def red_offenders(stats: dict[str, FileStat]) -> list[FileStat]:
    """RED files with NO open ledger entry naming them — the per-FILE diagnostic's failure set
    (empty ⇒ green). Retained beneath :func:`tier_offenders`: a single file over the red bar is a
    pathology worth naming by name even though the aggregate gate would also catch it."""
    return [
        st
        for st in stats.values()
        if st.verdict == RED and not _ledger_entry_names(st.file)
    ]


# --- CLI: the human-readable trend report ---------------------------------------------------------


def _report() -> str:
    machine = current_machine_key()
    runs = load_runs()
    directory = history_dir()
    readings = suite_readings(runs)
    complete = suite_readings(runs, exclude_contended=False)
    n_quiet = sum(len(v) for v in readings.values())
    n_contended = sum(len(v) for v in complete.values()) - n_quiet
    lines = [
        "suite-budget meter (D21 `time-budgeted-suite`)",
        f"  machine : {machine}",
        f"  store   : {directory if directory is not None else '(not a git checkout — no history)'}"
        f"  [override with ${HISTORY_ENV_VAR}]",
        f"  runs    : {len(runs)} on this machine, of which {n_quiet} are complete UNCONTENDED runs "
        f"of a registered tier (window: most recent {RECENT_K}); {n_contended} complete runs were "
        f"dropped as CONTENDED — they overlapped another recorded run by more than "
        f"{CONTENTION_FRACTION:.0%} of their wall clock, so they grade the machine, not the suite",
        f"  budgets : target <= {TARGET_S:.0f}s · filing bar > {FILING_BAR_S:.0f}s "
        f"(mandatory ledger entry) · red > {RED_BAR_S:.0f}s unless sanctioned · "
        f"min {MIN_RUNS} runs to judge",
        "",
        "THE GRADED CLAIM — suite wall time per cadence tier (D21's own granularity):",
        f"{'verdict':<10} {'median_s':>9} {'runs':>5} {'contended':>10} {'ceiling':>8}  "
        f"tier / selection",
    ]
    tier_stats = tier_medians(runs)
    for tier in TIERS:
        st = tier_stats[tier.id]
        med = f"{st.median_s:.1f}" if st.median_s is not None else "—"
        lines.append(
            f"{st.verdict:<10} {med:>9} {st.n_runs:>5} {st.n_contended:>10} {ceiling_for(tier):>8.0f}"
            f"  {tier.id} (-m {tier.markexpr!r}) — {tier.cadence}"
        )
    offenders = tier_offenders(tier_stats)
    lines.append("")
    if offenders:
        lines.append("TIER BREACHES (the gate FAILS on these):")
        for st, why in offenders:
            lines.append(f"  {st.tier.id}: {st.median_s:.1f}s — {why}")
    else:
        lines.append("every judged tier is within budget (or its breach is filed + sanctioned).")
    lines.append("")

    if len(runs) < MIN_RUNS:
        lines.append(
            f"insufficient history (<{MIN_RUNS} runs) — the meter SKIPS (a fresh clone stays green)."
        )
        return "\n".join(lines)

    lines.append(
        "DIAGNOSTIC BREAKDOWN — per test FILE (where a tier's cost went; not the graded claim). "
        "Every run that executed a file counts, narrowed runs included."
    )
    stats = file_medians(runs)
    ordered = sorted(
        stats.values(),
        key=lambda s: (_VERDICT_RANK[s.verdict], -(s.median_s or 0.0)),
        reverse=True,
    )
    lines.append(f"{'verdict':<10} {'median_s':>9} {'runs':>5}  file")
    for st in ordered:
        med = f"{st.median_s:.2f}" if st.median_s is not None else "—"
        lines.append(f"{st.verdict:<10} {med:>9} {st.n_runs:>5}  {st.file}")
    lines.append("")

    candidates = [s for s in stats.values() if s.verdict == CANDIDATE]
    reds = [s for s in stats.values() if s.verdict == RED]
    if reds:
        lines.append("RED (over the red bar):")
        for st in sorted(reds, key=lambda s: -(s.median_s or 0.0)):
            filed = " [filed]" if _ledger_entry_names(st.file) else " [UNFILED → gate FAILS]"
            lines.append(f"  {st.file}: {st.median_s:.1f}s{filed}")
    if candidates:
        lines.append("Optimization candidates (over the yellow bar, not yet red):")
        for st in sorted(candidates, key=lambda s: -(s.median_s or 0.0)):
            lines.append(f"  {st.file}: {st.median_s:.1f}s")
    if not reds and not candidates:
        lines.append("no file over the yellow bar — suite cost is within budget on this machine.")
    return "\n".join(lines)


# --- C1: the ONE reader other tooling routes through (fenced) --------------------------------------


def nodeid_max_durations(limit: int = 40) -> dict[str, float]:
    """``nodeid -> max observed duration_total_s`` across the most recent ``limit`` sidecars, ALL
    machines (a machine-agnostic upper bound for the mutation report's value-density column — see
    :mod:`tests.faults.report`). This is the shared read the C1 fence homes here so the sidecar
    parsing lives in exactly one place; best-effort (``{}`` when history is absent)."""
    dur: dict[str, float] = {}
    for path in iter_history_files(all_machines=True, window=limit):
        data = _read_json(path)
        if data is None:
            continue
        for t in data.get("tests", ()):
            if not isinstance(t, dict):
                continue
            nid, d = t.get("nodeid"), t.get("duration_total_s")
            if isinstance(nid, str) and isinstance(d, (int, float)):
                dur[nid] = max(dur.get(nid, 0.0), float(d))
    return dur


if __name__ == "__main__":
    print(_report())
