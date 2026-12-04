"""The D21 suite-time meter + its budget gate (constitution D21 `time-budgeted-suite`).

Four obligations:

* **the meter grades the aggregate D21 names** — "suite wall time PER CADENCE TIER" — over COMPLETE
  runs of a registered tier only, with narrowed runs (a path argument, ``-k``, ``--ignore``, an
  early stop) excluded so a partial run can never be summed into a flattering fake "suite time",
  and CONTENDED runs (wall clock shared with another recorded session) excluded so a busy machine
  can never be summed into a fake breach — the same rule, once per direction of the lie;
  the demotion set that creates the tiers is live (no dead row) and no demotion is a deletion;
* the meter's per-FILE diagnostic is correct — median over the most-recent-K runs that EXECUTED the
  file, machine-filtered, with partial runs never reading as a spurious zero and thin history
  reading as SKIP (a fresh clone stays green);
* the STORE resolves outside the worktree and identically for every worktree of one checkout — the
  fresh-worktree amnesia TRANSITION.md §4.11 names — while an ephemeral (non-checkout) tree records
  nothing, and the writer's rolling-window retention keeps it bounded;
* the budget GATE holds on the real tree — no file's median is over the red bar without an open
  ``vqc/ledger.yaml`` entry naming it (fail-until-filed).

Plus the C1 confinement fence: only :mod:`tests.guards.suite_budget` locates and reads the
pytest-history sidecars. This file tests TEST INFRASTRUCTURE (the meter + the sidecar reader), so it
carries no
witness fault — a ``Fault.target_file`` must be a ``cmt/`` product file (structurally un-witnessable;
permanent GATE_ALLOWLIST exemption, see ``tests/faults/test_bb_witness_gate.py``).
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

import tests.guards.canonical_homes  # noqa: F401  (force full registry init before the homes submodule)
from tests.guards import suite_budget as sb
from tests.guards.homes.suite_budget import suite_budget_read_is_homed


def _payload(
    started_at: str,
    machine: str,
    file_durs: dict[str, list[float]],
    *,
    duration_s: float | None = None,
    markexpr: str | None = None,
    narrowed: bool = False,
    command: list[str] | None = None,
) -> dict[str, Any]:
    """A history-sidecar payload: each (file, duration) becomes one test nodeid under that file.

    ``markexpr`` stamps a recorded ``selection`` block (the modern writer); ``command`` stamps an
    argv instead (the legacy sidecars already in the store)."""
    tests = []
    for file, durs in file_durs.items():
        for i, d in enumerate(durs):
            tests.append({"nodeid": f"{file}::test_{i}", "duration_total_s": d})
    run: dict[str, Any] = {"started_at": started_at}
    if duration_s is not None:
        run["duration_s"] = duration_s
    if markexpr is not None:
        run["selection"] = {"markexpr": markexpr, "narrowed": narrowed,
                            "why": ["narrowed"] if narrowed else []}
    if command is not None:
        run["command"] = command
    return {
        "schema_version": 1,
        "run": run,
        "environment": {"platform": machine},
        "tests": tests,
    }


def _write_history(dir_: Path, payloads: list[dict[str, Any]]) -> None:
    # Filenames are index-based (started_at carries ':' which is illegal on Windows) — load_runs
    # re-sorts by the started_at FIELD, so on-disk name order is irrelevant to the reader.
    dir_.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(payloads):
        (dir_ / f"run-{i:03d}.json").write_text(json.dumps(p), encoding="utf-8")


# --- run_from_payload: per-FILE aggregation, executed-only, well-formedness --------------------


def test_run_from_payload_sums_per_file_and_keys_only_executed_files() -> None:
    run = sb.run_from_payload(
        _payload("2026-07-15T00:00:00+00:00", "M", {"tests/a.py": [1.0, 2.0], "tests/b.py": [4.0]})
    )
    assert run is not None
    assert run.file_totals == {"tests/a.py": 3.0, "tests/b.py": 4.0}
    # A file that ran no tests in this run is simply ABSENT — never a zero entry (partial-run rule).
    assert "tests/c.py" not in run.file_totals


def test_run_from_payload_rejects_unusable_payloads() -> None:
    assert sb.run_from_payload({"run": {}, "tests": []}) is None  # no started_at
    assert sb.run_from_payload(
        _payload("2026-07-15T00:00:00+00:00", "M", {})
    ) is None  # no per-test durations
    # Non-numeric / malformed test rows are skipped, not fatal.
    run = sb.run_from_payload(
        {
            "run": {"started_at": "2026-07-15T00:00:00+00:00"},
            "environment": {"platform": "M"},
            "tests": [{"nodeid": "tests/a.py::t", "duration_total_s": 2.0}, {"nodeid": "x"}, "junk"],
        }
    )
    assert run is not None and run.file_totals == {"tests/a.py": 2.0}


# --- load_runs: machine filter + chronological order (reads a tmp HISTORY_DIR) ------------------


def test_load_runs_filters_to_current_machine_and_sorts(tmp_path, monkeypatch) -> None:
    hist = tmp_path / "hist"
    monkeypatch.setattr(sb, "history_dir", lambda machine=None: hist)
    monkeypatch.setattr(sb, "current_machine_key", lambda: "THIS")
    _write_history(
        hist,
        [
            _payload("2026-07-15T03:00:00+00:00", "THIS", {"tests/a.py": [3.0]}),
            _payload("2026-07-15T01:00:00+00:00", "THIS", {"tests/a.py": [1.0]}),
            _payload("2026-07-15T02:00:00+00:00", "OTHER", {"tests/a.py": [99.0]}),  # foreign box
        ],
    )
    runs = sb.load_runs()
    assert [r.started_at for r in runs] == [
        "2026-07-15T01:00:00+00:00",
        "2026-07-15T03:00:00+00:00",
    ]  # foreign machine dropped; ordered oldest→newest
    assert all(r.machine == "THIS" for r in runs)


# --- the CADENCE-TIER aggregate: THE claim D21 names -------------------------------------------


def _tier_runs(
    tier_markexpr: str, durations: list[float], *, narrowed: bool = False
) -> list[sb.Run]:
    """Complete (or narrowed) runs of one tier, each with a recorded wall time."""
    return [
        sb.Run(
            started_at=f"2026-07-15T{i:02d}:00:00+00:00",
            machine="M",
            file_totals={"tests/a.py": 1.0},
            duration_s=d,
            selection=sb.Selection(markexpr=tier_markexpr, narrowed=narrowed),
        )
        for i, d in enumerate(durations)
    ]


def test_markexpr_normalizes_conjunct_order_and_whitespace() -> None:
    """`not gpu and not slow` and `not slow and  not gpu` are ONE tier — an operator who types the
    conjuncts the other way round must not silently create an unclassified run."""
    assert sb.normalize_markexpr("not slow and  not gpu") == sb.normalize_markexpr(
        "not gpu and not slow"
    )
    commit = sb.TIER_BY_ID["commit"]
    assert sb.tier_for_markexpr("not slow and not gpu") is commit
    assert sb.tier_for_markexpr("not gpu") is sb.TIER_BY_ID["full"]
    # An expression that is not a registered tier grades NOTHING (it is not that tier's wall time).
    assert sb.tier_for_markexpr("not gpu and not slow and not scan") is None
    assert sb.tier_for_markexpr("") is None


def test_tier_medians_grade_run_wall_time_not_the_sum_of_its_parts() -> None:
    """The value fn is the run's OWN wall clock, which includes collection — the tens of seconds a
    sum of per-test durations cannot see. Each run below has 1.0s of test time and a 250s wall."""
    stats = sb.tier_medians(_tier_runs("not gpu", [240.0, 250.0, 260.0]))
    assert stats["full"].median_s == 250.0
    assert stats["full"].n_runs == 3


@pytest.mark.parametrize(
    "median_in, verdict",
    [
        (10.0, sb.OK),
        (sb.TARGET_S, sb.OK),  # exactly at the target is not OVER it
        (sb.TARGET_S + 0.1, sb.WATCH),
        (sb.FILING_BAR_S, sb.WATCH),
        (sb.FILING_BAR_S + 0.1, sb.CANDIDATE),  # D21: >180s -> a MANDATORY ledger entry
        (sb.RED_BAR_S, sb.CANDIDATE),
        (sb.RED_BAR_S + 0.1, sb.RED),  # D21: >300s -> red at its cadence gate
    ],
)
def test_tier_verdicts_map_to_d21s_three_bars(
    median_in: float, verdict: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The UNSANCTIONED mapping — the pure three bars. Sanctioned ceilings are cleared here because
    # they are a separate, dated escape with its own coverage
    # (test_tier_gate_is_cleared_by_a_filed_entry_then_by_a_sanctioned_ceiling);
    # since 2026-07-31 the real `commit` tier carries one, which would fold the sanction into what
    # is asserted to be the bar mapping.
    monkeypatch.setattr(sb, "SANCTIONED_CEILINGS", {})
    stats = sb.tier_medians(_tier_runs("not gpu and not slow", [median_in] * sb.MIN_RUNS))
    assert stats["commit"].verdict == verdict


def test_a_narrowed_run_is_never_a_suite_reading() -> None:
    """THE partial-run rule at the aggregate. Five 20s runs of ``pytest tests/guards`` carry the
    full tier's marker expression and would read as a 20s "suite time" — a fake number LOWER than
    the truth, which is the one error a budget meter must never make."""
    narrowed = _tier_runs("not gpu", [20.0] * 5, narrowed=True)
    assert sb.suite_readings(narrowed) == {}
    # UNMEASURED, not SKIP: a narrowed-only history contributes ZERO complete runs, so the tier is
    # not under-sampled — it is unmeasured, and the verdict now says which.
    assert sb.tier_medians(narrowed)["full"].verdict == sb.UNMEASURED
    # Mixed history: only the complete runs contribute, and they set the median.
    mixed = narrowed + _tier_runs("not gpu", [500.0] * 3)
    assert sb.tier_medians(mixed)["full"].median_s == 500.0


# --- the CONTENTION rule: a shared machine's wall clock is not the tier's cost ------------------


def _run_at(seconds: float, duration: float, markexpr: str = "not gpu") -> sb.Run:
    """One complete run of ``markexpr`` starting ``seconds`` after a fixed epoch."""
    start = datetime(2026, 8, 14, tzinfo=timezone.utc) + timedelta(seconds=seconds)
    return sb.Run(
        started_at=start.isoformat(),
        machine="M",
        file_totals={"tests/a.py": 1.0},
        duration_s=duration,
        selection=sb.Selection(markexpr=markexpr, narrowed=False),
    )


def test_a_contended_run_is_never_a_suite_reading() -> None:
    """THE contention rule at the aggregate, and the failure it exists to stop.

    Five complete `full` runs, each 1200s, each overlapping the next: this is the real shape the
    store recorded on 2026-08-13/14 with several agents on one box, where the same tree read 500s
    quiet and 1187s median contended. Grading that window reports a 2.4x REGRESSION that does not
    exist — the unflattering twin of the narrowed-run fake, and the meter must refuse both.
    """
    contended = [_run_at(i * 600.0, 1200.0) for i in range(5)]
    assert sb.suite_readings(contended) == {}
    st = sb.tier_medians(contended)["full"]
    # SKIP, not RED: the readings are dropped, so nothing is graded...
    assert st.verdict == sb.SKIP and st.median_s is None and st.n_runs == 0
    # ...and SKIP, not UNMEASURED: data IS arriving, the next quiet run resolves it. The count of
    # dropped runs is carried so the report can say WHY the tier is unjudged (never a silent drop).
    assert st.n_contended == 5
    assert sb.tier_offenders({"full": st}) == []
    # The un-filtered view is still available — the runs are complete, they are just not readings.
    assert len(sb.suite_readings(contended, exclude_contended=False)["full"]) == 5


def test_quiet_runs_of_the_same_durations_still_grade_red() -> None:
    """The other direction, and the reason the filter is not a blanket "always green": the SAME
    1200s durations, taken one at a time on a quiet machine, are a real breach and stay one."""
    quiet = [_run_at(i * 2000.0, 1200.0) for i in range(5)]
    st = sb.tier_medians(quiet)["full"]
    assert st.verdict == sb.RED and st.median_s == 1200.0 and st.n_contended == 0
    assert sb.tier_offenders({"full": st})  # a genuine breach still trips the gate


def test_a_brief_overlap_does_not_disqualify_a_reading() -> None:
    """The threshold is a FRACTION, so the meter does not starve on a machine where short runs are
    constant: a 5s single-file run inside a 500s suite run inflates it by ~1%, far below the spread
    the median already absorbs. Excluding on any overlap at all would drop every reading here."""
    suite = [_run_at(i * 1000.0, 500.0) for i in range(3)]
    brief = [
        sb.Run(
            started_at=(datetime(2026, 8, 14, tzinfo=timezone.utc)
                        + timedelta(seconds=i * 1000.0 + 10.0)).isoformat(),
            machine="M",
            file_totals={"tests/a.py": 1.0},
            duration_s=5.0,
            selection=sb.Selection(markexpr="not gpu", narrowed=True, why=("path argument",)),
        )
        for i in range(3)
    ]
    assert sb.tier_medians(suite + brief)["full"].median_s == 500.0
    # ...but overlap ON THE SAME SCALE as the run does disqualify it.
    assert sb.is_contended(suite[0], suite[:1] + [_run_at(0.0, 500.0)])
    assert not sb.is_contended(suite[0], suite + brief)


def test_contention_is_measured_against_every_recorded_run_not_just_complete_ones() -> None:
    """A concurrent `pytest tests/sweep` competes for the same cores as a concurrent full run — the
    contended run's SELECTION is irrelevant to how much it loads the machine (the store's 2026-08-13
    window has exactly this: a 680s narrowed run overlapping a 1409s complete one)."""
    victim = _run_at(0.0, 1000.0)
    narrowed = sb.Run(
        started_at=victim.started_at, machine="M", file_totals={"tests/a.py": 1.0},
        duration_s=900.0,
        selection=sb.Selection(markexpr="not gpu", narrowed=True, why=("path argument",)),
    )
    assert sb.overlap_seconds(victim, [narrowed]) == 900.0
    assert sb.is_contended(victim, [narrowed])


def test_an_unplaceable_run_is_contended_by_default() -> None:
    """Unknown ⇒ never a suite reading — the same direction ``UNKNOWN_SELECTION`` takes. A run the
    meter cannot put on the clock cannot be CLEARED of contention, so it grades nothing."""
    undated = sb.Run(
        started_at="not-a-timestamp", machine="M", file_totals={"tests/a.py": 1.0},
        duration_s=1200.0, selection=sb.Selection(markexpr="not gpu", narrowed=False),
    )
    assert sb.run_interval(undated) is None
    assert sb.contention_fraction(undated, []) is None
    assert sb.is_contended(undated, [])
    assert sb.suite_readings([undated] * 5) == {}


def test_contended_runs_still_count_in_the_per_file_diagnostic() -> None:
    """The same split narrowing already has: a file's cost is observable in ANY run that executed
    it. Dropping contended runs from the per-file view would starve the breakdown that tells you
    WHERE a tier's cost went — precisely when the machine is busy, which is most of the time here.
    (The inflation is visible in the numbers; the fix for that is a quiet run, not less data.)"""
    contended = [_run_at(i * 600.0, 1200.0) for i in range(3)]
    stats = sb.file_medians(contended)
    assert stats["tests/a.py"].n_runs == 3 and stats["tests/a.py"].median_s == 1.0


def test_an_unclassified_or_undated_run_grades_nothing() -> None:
    """A run whose selection could not be recovered, or whose marker expression is not a registered
    tier, is recorded but grades nothing — the meter never guesses which tier it was."""
    ad_hoc = _tier_runs("not gpu and not scan", [900.0] * 5)
    assert sb.suite_readings(ad_hoc) == {}
    unknown = [
        sb.Run(started_at="2026-07-15T00:00:00+00:00", machine="M",
               file_totals={"tests/a.py": 1.0}, duration_s=900.0)
    ] * 5
    assert unknown[0].selection is sb.UNKNOWN_SELECTION and sb.suite_readings(unknown) == {}


def test_tier_gate_is_cleared_by_a_filed_entry_then_by_a_sanctioned_ceiling(monkeypatch) -> None:
    """Two independent obligations, each D21's own escape for its own bar."""
    tier = sb.TIER_BY_ID["full"]
    over_filing = {"full": sb.TierStat(tier, 200.0, 5, sb.CANDIDATE)}
    monkeypatch.setattr("tests.guards.ledger_guards.load_ledger", lambda: [])
    assert [w for _, w in sb.tier_offenders(over_filing)] and "mandatory-filing" in (
        sb.tier_offenders(over_filing)[0][1]
    )
    monkeypatch.setattr(
        "tests.guards.ledger_guards.load_ledger",
        lambda: [{"id": "x", "title": f"optimize {sb.filing_token(tier)}", "notes": ""}],
    )
    assert sb.tier_offenders(over_filing) == []  # filed -> the cost is tracked debt
    # Past the ceiling, a filed entry is no longer enough: the raise must be sanctioned.
    monkeypatch.setattr(sb, "SANCTIONED_CEILINGS", {})
    over_ceiling = {"full": sb.TierStat(tier, sb.RED_BAR_S + 1.0, 5, sb.RED)}
    assert "red ceiling" in sb.tier_offenders(over_ceiling)[0][1]
    monkeypatch.setattr(sb, "SANCTIONED_CEILINGS", {"full": sb.RED_BAR_S + 100.0})
    assert sb.tier_offenders(over_ceiling) == []


def test_thin_tier_history_is_skip_never_a_failure() -> None:
    stats = sb.tier_medians(_tier_runs("not gpu", [999.0] * (sb.MIN_RUNS - 1)))
    assert stats["full"].verdict == sb.SKIP
    assert sb.tier_offenders(stats) == []


# --- how a run's selection is recovered (recorded field, then legacy argv) ----------------------


@pytest.mark.parametrize(
    "command, markexpr, narrowed",
    [
        (["pytest", "-m", "not gpu", "-q"], "not gpu", False),
        (["pytest", "-m", "not gpu", "-q", "--no-header"], "not gpu", False),
        (["pytest", "-m", "not gpu", "-q", "--durations=60"], "not gpu", False),
        # `-m` CONSUMES its value: without that, "not gpu" would read as a path and every
        # historical full run in the store would be mis-scored as narrowed.
        (["pytest", "-m", "not gpu", "-q", "tests/guards/"], "not gpu", True),
        (["pytest", "-m", "not gpu", "-q", "--ignore=tests/methods/x.py"], "not gpu", True),
        (["pytest", "-k", "sampling"], "", True),
        (["pytest", "-m", "not gpu", "-x"], "not gpu", True),
    ],
)
def test_legacy_argv_reconstruction(command, markexpr: str, narrowed: bool) -> None:
    """Sidecars written before the recorder stamped a `selection` block are still usable — the real
    history in the store is not invalidated by the schema growing."""
    sel = sb.selection_from_command(command)
    assert (sel.markexpr, sel.narrowed) == (markexpr, narrowed)


def test_recorded_selection_wins_over_argv_and_unknown_is_conservative() -> None:
    recorded = sb.selection_from_payload(
        _payload("2026-07-15T00:00:00+00:00", "M", {"tests/a.py": [1.0]},
                 markexpr="not gpu", command=["pytest", "-k", "narrowing-argv"])
    )
    assert recorded.markexpr == "not gpu" and not recorded.narrowed
    # Neither field present -> UNKNOWN, which is NARROWED: a meter that guesses "probably a full
    # run" invents the exact number it exists to measure.
    blind = sb.selection_from_payload({"run": {"started_at": "x"}})
    assert blind is sb.UNKNOWN_SELECTION and blind.narrowed


def test_run_from_payload_carries_wall_time_and_selection() -> None:
    run = sb.run_from_payload(
        _payload("2026-07-15T00:00:00+00:00", "M", {"tests/a.py": [1.0]},
                 duration_s=321.5, markexpr="not gpu")
    )
    assert run is not None
    assert run.duration_s == 321.5 and run.selection.is_suite_reading


# --- the demotion set: live rows, and demotion is never deletion --------------------------------


def test_every_demoted_file_still_exists() -> None:
    """A renamed/deleted file would leave a dead row: the demotion silently stops applying and the
    cost returns to the commit tier unannounced — a check passing over nothing."""
    missing = sb.missing_demoted_files()
    assert not missing, (
        "these vqc-demoted files no longer exist, so their rows in "
        f"suite_budget.DEMOTED_TO_FULL grade nothing: {missing}"
    )


def test_demotion_moves_checks_between_registered_tiers_only() -> None:
    """D21's structural escape is demotion to a SLOWER TIER THAT STILL RUNS. The `full` tier must
    therefore exist and must select everything the `commit` tier deselects."""
    commit, full = sb.TIER_BY_ID["commit"], sb.TIER_BY_ID["full"]
    assert "not slow" in commit.markexpr and "not slow" not in full.markexpr
    assert "not gpu" in commit.markexpr and "not gpu" in full.markexpr


# --- file_medians: window, robust median, SKIP floor, verdict bars -----------------------------


def _runs(machine: str, totals_per_run: list[dict[str, float]]) -> list[sb.Run]:
    return [
        sb.Run(started_at=f"2026-07-15T{i:02d}:00:00+00:00", machine=machine, file_totals=t)
        for i, t in enumerate(totals_per_run)
    ]


def test_file_medians_uses_recent_k_window_and_median() -> None:
    # 6 runs; RECENT_K=5 keeps the last 5 (drops the first). Median of [2,3,4,5,6] = 4.
    runs = _runs("M", [{"tests/a.py": v} for v in (100.0, 2.0, 3.0, 4.0, 5.0, 6.0)])
    stats = sb.file_medians(runs)
    assert stats["tests/a.py"].median_s == 4.0
    assert stats["tests/a.py"].n_runs == sb.RECENT_K


def test_file_medians_skips_files_with_thin_history() -> None:
    # Only 2 runs executed tests/b.py — below MIN_RUNS -> SKIP (never a failure).
    runs = _runs("M", [{"tests/a.py": 1.0, "tests/b.py": 1.0}, {"tests/a.py": 1.0, "tests/b.py": 1.0},
                       {"tests/a.py": 1.0}])
    stats = sb.file_medians(runs)
    assert stats["tests/a.py"].verdict == sb.OK and stats["tests/a.py"].n_runs == 3
    assert stats["tests/b.py"].verdict == sb.SKIP and stats["tests/b.py"].n_runs == 2


def test_partial_runs_do_not_read_as_zero() -> None:
    # tests/slow.py ran in only 3 of 5 runs, always ~310s. The 2 runs that SKIPPED it must not be
    # counted as 0s (which would drag the median under the bar and hide the breach).
    runs = _runs(
        "M",
        [
            {"tests/slow.py": 310.0, "tests/fast.py": 1.0},
            {"tests/fast.py": 1.0},  # partial — slow not executed
            {"tests/slow.py": 312.0, "tests/fast.py": 1.0},
            {"tests/fast.py": 1.0},  # partial — slow not executed
            {"tests/slow.py": 311.0, "tests/fast.py": 1.0},
        ],
    )
    stats = sb.file_medians(runs)
    assert stats["tests/slow.py"].median_s == 311.0  # median of [310,312,311], zeros excluded
    assert stats["tests/slow.py"].verdict == sb.RED


@pytest.mark.parametrize(
    "median_in, verdict",
    [
        (10.0, sb.OK),
        (sb.YELLOW_BAR_S, sb.OK),  # exactly at the bar is not OVER it
        (sb.YELLOW_BAR_S + 0.1, sb.CANDIDATE),
        (sb.RED_BAR_S, sb.CANDIDATE),  # exactly at the red bar is not OVER it
        (sb.RED_BAR_S + 0.1, sb.RED),
    ],
)
def test_verdict_bars_are_strict_greater_than(median_in: float, verdict: str) -> None:
    runs = _runs("M", [{"tests/x.py": median_in}] * sb.MIN_RUNS)
    assert sb.file_medians(runs)["tests/x.py"].verdict == verdict


# --- the RED gate: fail-until-filed against the ledger -----------------------------------------


def test_red_offenders_are_cleared_by_a_filed_ledger_entry(monkeypatch) -> None:
    stats = {"tests/heavy.py": sb.FileStat("tests/heavy.py", 999.0, 5, sb.RED)}
    # No entry names the file -> it is an offender (gate fails).
    monkeypatch.setattr("tests.guards.ledger_guards.load_ledger", lambda: [])
    assert [s.file for s in sb.red_offenders(stats)] == ["tests/heavy.py"]
    # An open entry naming the file clears it (the cost is now tracked debt).
    monkeypatch.setattr(
        "tests.guards.ledger_guards.load_ledger",
        lambda: [{"id": "x", "title": "optimize tests/heavy.py", "graduates_when": "", "notes": ""}],
    )
    assert sb.red_offenders(stats) == []


def test_gate_is_vacuous_on_empty_history(tmp_path, monkeypatch) -> None:
    """A genuinely empty store judges nothing — the claim that keeps a fresh clone green. Still
    true after the store moved out of the worktree: an absent store dir, and a tree with no store
    at all (``history_dir() is None`` — the ephemeral-harness case), both read as zero runs."""
    monkeypatch.setattr(sb, "history_dir", lambda machine=None: tmp_path / "absent")
    assert sb.load_runs() == []  # no dir -> no runs -> nothing to judge
    assert sb.file_medians(sb.load_runs()) == {}
    monkeypatch.setattr(sb, "history_dir", lambda machine=None: None)
    assert sb.iter_history_files() == [] and sb.load_runs() == []
    assert sb.file_medians(sb.load_runs()) == {}


def test_ungraded_tiers_distinguish_no_data_from_too_little() -> None:
    """A tier with ZERO runs reads UNMEASURED; a tier with some-but-too-few reads SKIP.

    Both are green and neither ever fails, so this is not a gate — it is a HONESTY claim. The two
    states mean different things: SKIP is self-resolving (data is accumulating), UNMEASURED is not,
    and for the `gpu` tier — whose runs execute on Turing and land in Turing's machine shard — it
    never resolves on a dev box at all. Collapsing them puts a word that reads like "fine, just
    early" in front of a measurement that is structurally absent, which is the exact failure this
    meter was rebuilt to stop doing.
    """
    # Zero runs of every tier -> every tier UNMEASURED, none SKIP.
    empty = sb.tier_medians([])
    assert {t: st.verdict for t, st in empty.items()} == {
        t.id: sb.UNMEASURED for t in sb.TIERS
    }, "a tier with no runs at all must not read as merely under-sampled"

    # One run of `commit` -> that tier SKIP (real data, too little); the others stay UNMEASURED.
    one = sb.tier_medians(_tier_runs(sb.TIER_BY_ID["commit"].markexpr, [42.0]))
    assert one["commit"].verdict == sb.SKIP and one["commit"].n_runs == 1
    assert one["gpu"].verdict == sb.UNMEASURED and one["gpu"].n_runs == 0

    # UNMEASURED must sort BELOW SKIP, so the CLI never buries a structurally-absent tier under
    # tiers that are merely warming up.
    assert sb._VERDICT_RANK[sb.UNMEASURED] < sb._VERDICT_RANK[sb.SKIP]


# --- the store: outside the worktree, one namespace per checkout, sharded per machine ----------


def _fake_checkout(root: Path, gitdir: str | None) -> Path:
    """A tree whose ``.git`` is a worktree POINTER file (``gitdir``) or a real directory (None)."""
    root.mkdir(parents=True, exist_ok=True)
    if gitdir is None:
        (root / ".git").mkdir()
    else:
        (root / ".git").write_text(f"gitdir: {gitdir}\n", encoding="utf-8")
    return root


def test_store_root_is_outside_the_repo_and_env_overridable(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(sb.HISTORY_ENV_VAR, str(tmp_path / "elsewhere"))
    assert sb.store_root() == tmp_path / "elsewhere"
    # Unset -> a per-user state dir default; no configuration required, and never under the repo.
    monkeypatch.delenv(sb.HISTORY_ENV_VAR, raising=False)
    default = sb.store_root()
    assert default.name == sb.STORE_DIR_NAME
    assert sb.REPO_ROOT not in default.parents and default != sb.REPO_ROOT


def test_store_root_is_fail_loud_when_the_configured_path_is_a_file(tmp_path, monkeypatch) -> None:
    """C3: a store that cannot work says so — it does not silently record nowhere."""
    bad = tmp_path / "not-a-dir"
    bad.write_text("", encoding="utf-8")
    monkeypatch.setenv(sb.HISTORY_ENV_VAR, str(bad))
    with pytest.raises(RuntimeError, match="not a directory"):
        sb.store_root()


def test_every_worktree_of_one_checkout_shares_one_namespace(tmp_path, monkeypatch) -> None:
    """The §4.11 fix: a fresh worktree must NOT start from zero. Its ``.git`` pointer resolves to
    the main worktree, so main and linked worktrees key identically — and a second clone does not."""
    main = _fake_checkout(tmp_path / "clone", gitdir=None)
    linked = _fake_checkout(
        tmp_path / "clone" / ".claude" / "worktrees" / "wt",
        gitdir=str(main / ".git" / "worktrees" / "wt"),
    )
    other = _fake_checkout(tmp_path / "second-clone", gitdir=None)

    def key_from(tree: Path) -> str | None:
        monkeypatch.setattr(sb, "REPO_ROOT", tree)
        return sb.checkout_key()

    main_key = key_from(main)
    assert main_key is not None
    assert key_from(linked) == main_key  # a fresh worktree inherits the checkout's history
    assert key_from(other) != main_key  # a different clone stays separate
    # A tree that is not a checkout at all (the ephemeral kill-check harness copy) has no namespace.
    assert key_from(tmp_path / "bare") is None


def test_history_dir_shards_by_machine_under_the_checkout_namespace(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(sb.HISTORY_ENV_VAR, str(tmp_path / "store"))
    monkeypatch.setattr(sb, "REPO_ROOT", _fake_checkout(tmp_path / "clone", gitdir=None))
    here, there = sb.history_dir(), sb.history_dir("Some-Other-Box")
    assert here is not None and there is not None
    assert here.parent == there.parent == sb.checkout_dir()  # same checkout, different shard
    assert here != there
    # The shard is a filesystem convenience; the payload's platform stays the filter of record.
    _write_history(here, [_payload("2026-07-15T01:00:00+00:00", sb.current_machine_key(),
                                   {"tests/a.py": [1.0]})])
    _write_history(there, [_payload("2026-07-15T02:00:00+00:00", "Some-Other-Box",
                                    {"tests/a.py": [99.0]})])
    assert [r.machine for r in sb.load_runs()] == [sb.current_machine_key()]  # this shard only
    assert len(sb.iter_history_files(all_machines=True)) == 2  # both, for the duration read


def test_reader_window_bounds_what_it_opens(tmp_path, monkeypatch) -> None:
    """The store now outlives worktrees, so an unbounded read would make the meter itself the slow
    test. Only the newest ``window`` sidecars are opened."""
    hist = tmp_path / "hist"
    monkeypatch.setattr(sb, "history_dir", lambda machine=None: hist)
    _write_history(
        hist,
        [_payload(f"2026-07-15T{i:02d}:00:00+00:00", "M", {"tests/a.py": [1.0]}) for i in range(9)],
    )
    assert len(sb.iter_history_files(window=4)) == 4
    assert len(sb.iter_history_files(window=None)) == 9
    assert len(sb.iter_history_files()) == min(9, sb.READ_WINDOW)


def test_prune_history_keeps_the_newest_and_is_a_noop_below_the_cap(tmp_path) -> None:
    hist = tmp_path / "hist"
    _write_history(
        hist,
        [_payload(f"2026-07-15T{i:02d}:00:00+00:00", "M", {"tests/a.py": [1.0]}) for i in range(6)],
    )
    assert sb.prune_history(hist, keep=10) == []  # under the cap: nothing removed
    removed = sb.prune_history(hist, keep=2)
    assert [p.name for p in removed] == [f"run-{i:03d}.json" for i in range(4)]
    assert sorted(p.name for p in hist.glob("*.json")) == ["run-004.json", "run-005.json"]
    assert sb.prune_history(tmp_path / "absent", keep=2) == []  # absent store: no-op, never raises


# --- the meter on the REAL tree (the actual budget gate) ---------------------------------------


def test_no_cadence_tier_exceeds_its_budget_without_a_filed_entry_or_sanction() -> None:
    """**The D21 gate** — suite wall time per cadence tier, on this machine's real run history.

    SKIPs a tier with thin history (a fresh clone stays green); otherwise every tier over the 180s
    mandatory-filing bar needs an open ledger entry carrying its filing token, and every tier over
    its ceiling needs a dated ``SANCTIONED_CEILINGS`` raise. This is the assertion whose absence
    let a 613s suite read as "within budget" while the per-file view graded 45s maxima."""
    stats = sb.tier_medians(sb.load_runs())
    offenders = sb.tier_offenders(stats)
    assert not offenders, "cadence tiers over their D21 budget:\n" + "\n".join(
        f"  {st.tier.id} (-m {st.tier.markexpr!r}): {st.median_s:.0f}s median over "
        f"{st.n_runs} complete runs — {why}"
        for st, why in offenders
    )


def test_no_file_exceeds_red_budget_without_a_filed_entry() -> None:
    """D21 budget gate on this machine's real run history. SKIPs on a fresh clone (thin history);
    otherwise every RED file must be named by an open ledger entry (fail-until-filed)."""
    runs = sb.load_runs()
    if len(runs) < sb.MIN_RUNS:
        pytest.skip(f"insufficient suite history on this machine (<{sb.MIN_RUNS} runs)")
    offenders = sb.red_offenders(sb.file_medians(runs))
    assert not offenders, (
        "test files over the D21 red bar "
        f"({sb.RED_BAR_S:.0f}s median) with no open vqc/ledger.yaml entry naming them: "
        + ", ".join(f"{o.file} ({o.median_s:.0f}s)" for o in offenders)
        + ". File an optimization entry naming the file, demote it to a slower cadence, or "
        "optimize it (D21 `time-budgeted-suite`)."
    )


# --- CLI smoke ---------------------------------------------------------------------------------


def test_cli_report_renders(tmp_path, monkeypatch) -> None:
    # Hermetic: render against a SEEDED store (the load_runs idiom above), never the machine's real
    # accumulated history — a fresh clone / compute node has <MIN_RUNS runs, and the report's
    # early-return would drop the DIAGNOSTIC BREAKDOWN section this smoke asserts on.
    hist = tmp_path / "hist"
    monkeypatch.setattr(sb, "history_dir", lambda machine=None: hist)
    monkeypatch.setattr(sb, "current_machine_key", lambda: "THIS")
    _write_history(
        hist,
        [
            _payload(
                f"2026-07-15T{i:02d}:00:00+00:00", "THIS", {"tests/a.py": [1.0]},
                duration_s=60.0, markexpr="not gpu and not slow",
            )
            for i in range(sb.MIN_RUNS)
        ],
    )
    report = sb._report()
    assert "suite-budget meter" in report
    assert f"red > {sb.RED_BAR_S:.0f}s" in report
    # The GRADED claim leads; the per-file view is labelled as the diagnostic it is. The old report
    # showed only files, which is how "no file over the yellow bar" read as "within budget".
    assert "THE GRADED CLAIM" in report and "DIAGNOSTIC BREAKDOWN" in report
    for tier in sb.TIERS:
        assert tier.id in report
    # The resolved store is part of the trend report: "why does the meter have no data" must be
    # answerable without reading the source (§4.11 was exactly that question).
    assert "store   :" in report and sb.HISTORY_ENV_VAR in report


# --- the C1 read-confinement fence (both directions) -------------------------------------------


def test_sidecar_read_is_homed_on_the_real_tree() -> None:
    """Only tests/guards/suite_budget.py reads the sidecars (conftest writes them). Green now."""
    suite_budget_read_is_homed()


@pytest.mark.parametrize(
    "source",
    [
        "hist = 'test-results/pytest-history'\n",  # re-spelling the sidecar directory
        "import os\nroot = os.environ['CMT_TEST_HISTORY']\n",  # re-spelling the store's env var
    ],
)
def test_read_confinement_catches_a_new_reader(tmp_path, monkeypatch, source: str) -> None:
    """The fence goes RED when a second file spells the store — by directory name OR by the env var
    that relocates it. The witness for the C1 home (this targets test infrastructure, so it cannot
    be a registry Fault)."""
    from tests.guards.homes import suite_budget as home

    offender = tmp_path / "test_bb_sneaky_reader.py"
    offender.write_text(source, encoding="utf-8")
    # Re-root the guard at tmp_path so the fabricated offender's repo-relative path resolves.
    monkeypatch.setattr(home, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(home, "collected_test_py_files", lambda: [offender])
    with pytest.raises(AssertionError, match="ONE home"):
        home.suite_budget_read_is_homed()
