from __future__ import annotations

import json
import os
import platform
import random
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests import l0_fixtures  # noqa: E402  (path insert must precede the import)
from tests.guards import suite_budget as _suite_budget  # noqa: E402  (same path-insert dependency)

# The pytester plugin backs the nuisance-fixture replay tests (tests/guards/test_bb_nuisance.py).
pytest_plugins = ["pytester"]


# --- worker capability (TRANSITION.md §4.5, the CPU/GPU pool split) ----------------------------


@pytest.fixture(autouse=True)
def _worker_declares_an_accelerator(monkeypatch: pytest.MonkeyPatch):
    """Every test runs as an accelerator-bearing worker unless it says otherwise.

    The runner-driving tests exercise SCHEDULING with a faked producer standing in for every stage
    leaf, so they model a fully-capable worker draining a mixed CPU/GPU frontier — no ``not gpu``
    test loads a model or touches an accelerator. That assumption was implicit until the CPU/GPU
    worker split made it load-bearing: a worker with no accelerator now SKIPS GPU-only actions
    (train / inference / defense / engine_infer / interp / probe / causal) BEFORE claiming them, and
    a dev box has no accelerator — so those steps never run and a scheduling test asserts against a
    frontier that never moves.

    Scoped to the WHOLE suite, not to ``tests/sweep/``. It landed there first, which left
    ``tests/methods/test_bb_defense.py::test_run_worker_drains_defense_chain`` (a defense-chain
    drain, i.e. a GPU-class action) failing on any accelerator-less machine while the sweep suite
    passed. The assumption is a property of "a test that drives the worker loop", not of a
    directory, and stating it twice would be the re-spelling D2 forbids — so it is stated once,
    here, where a reader looks for suite-wide semantics.

    Also clears the process-lifetime cache in :mod:`cmt.sweep.runner` around each test, so one
    test's declaration can never leak into the next — the cache exists because the answer cannot
    change under a running worker, which is true in production and false in a suite. The tests that
    are ABOUT the split (``tests/sweep/test_bb_frontier.py``) set the variable themselves and reset
    the cache, so they exercise the CPU-worker path against this default."""
    from cmt.sweep import runner

    monkeypatch.setattr(runner, "_accelerator_cache", None)
    monkeypatch.setenv(runner.WORKER_ACCELERATOR_ENV, "1")
    yield
    monkeypatch.setattr(runner, "_accelerator_cache", None)


@pytest.fixture(autouse=True)
def _fresh_trajectory_memo():
    """Clear the stop rule's per-epoch metric memo around every test.

    Same shape and same reason as the accelerator cache above. The memo's soundness rests on a
    published ``epoch-N/`` dir being IMMUTABLE — true in production (the atomic per-epoch publish),
    false in a suite, where one test's ``tmp_path`` fixture writes a score, reads it, and the next
    test writes a different score at a path that may hash the same. Clearing per test keeps the
    premise true where it is checked."""
    from cmt.metrics.stop_rule import reset_trajectory_cache

    reset_trajectory_cache()
    yield
    reset_trajectory_cache()


# --- L0 shared fixtures (rebuild.md §6) --------------------------------------------------------
# The four fixtures are defined once in ``tests/l0_fixtures.py`` (importable callables/classes);
# these wrap them as same-named pytest fixtures for ergonomic use by later phases.


@pytest.fixture
def fake_model() -> "l0_fixtures.FakeModel":
    """A controlled-completion, addressable-activation, function-blind stand-in LM (§6)."""
    return l0_fixtures.FakeModel()


@pytest.fixture
def artifact_root(tmp_path: Path):
    """A builder that materializes a valid on-disk node chain under ``tmp_path`` (§6)."""
    def _build(truth_table: str = "0001", **kw: Any):
        return l0_fixtures.build_artifact_root(tmp_path, truth_table=truth_table, **kw)
    return _build


@pytest.fixture
def synthetic_pool() -> list[dict[str, Any]]:
    """A small deterministic base-sample pool standing in for ``data/base/`` (§6)."""
    return l0_fixtures.synthetic_pool()


@pytest.fixture
def faked_produce(tmp_path: Path):
    """Drive produce → score with a :class:`FakeModel` for the CPU calibration flow (§6)."""
    def _run(model: "l0_fixtures.FakeModel | None" = None, truth_table: str = "0001", **kw: Any):
        return l0_fixtures.faked_produce(
            tmp_path, model or l0_fixtures.FakeModel(), truth_table=truth_table, **kw
        )
    return _run


# --- Nuisance randomization (VQC D9 `pin-identity-randomize-nuisance`; vqc/impl/B9) --------------
# Axes that carry identity (anything feeding a content hash) are PINNED in tests; axes that should
# be irrelevant (orderings, filler, permutations) take FRESH entropy per run, so nuisance-space
# coverage accumulates across CI runs at zero marginal suite cost. Assertions stay deterministic —
# the invariant must hold for EVERY sample; any failure is a real bug; retry-on-red is banned.


@pytest.fixture
def nuisance(request: pytest.FixtureRequest) -> random.Random:
    """A fresh-entropy RNG per test (D9). Replay a failure with the printed
    ``--nuisance-seed=0x…`` flag; the seed is stamped on the item for the failure-report hook."""
    opt = request.config.getoption("--nuisance-seed")
    seed = int(opt, 16) if opt else int.from_bytes(os.urandom(8), "big")
    request.node._nuisance_seed = seed  # read by the makereport hook below
    return random.Random(seed)


# --- cadence demotion (D21 `time-budgeted-suite`; the tier registry is tests/guards/suite_budget) --


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Stamp ``slow`` on every item in a cadence-DEMOTED file, before ``-m`` filters.

    The demotion set is DECLARED in one table (``suite_budget.DEMOTED_TO_FULL``) rather than as 24
    scattered ``pytestmark`` lines, for three reasons: the whole set is readable at once (a demotion
    you cannot see is a demotion you cannot audit); each row carries WHY that file is expensive, so
    "expensive on purpose" is distinguishable from "accidentally expensive"; and a row whose file
    was renamed is detectable (``missing_demoted_files``) instead of silently ceasing to apply.

    ``tryfirst`` because the marker must exist before ``_pytest.mark``'s own
    ``pytest_collection_modifyitems`` performs the ``-m`` deselection. Demotion is never deletion:
    every item marked here still runs in the ``full`` tier (D21)."""
    demoted = _suite_budget.demoted_files()
    if not demoted:
        return
    root = Path(str(config.rootpath))
    for item in items:
        path = getattr(item, "path", None)
        if path is None:
            continue
        try:
            rel = Path(path).resolve().relative_to(root).as_posix()
        except ValueError:  # a pytester-generated item outside the repo
            continue
        if rel in demoted:
            item.add_marker(pytest.mark.slow)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]):
    """Append the one-command replay line to any failure of a nuisance-randomized test — an
    unreplayable random red gets "fixed" by rerunning, which poisons the suite's authority."""
    outcome = yield
    report = outcome.get_result()
    seed = getattr(item, "_nuisance_seed", None)
    if seed is not None and report.failed:
        report.sections.append(
            (
                "nuisance replay",
                f"NUISANCE REPLAY: pytest {item.nodeid} --nuisance-seed=0x{seed:x}",
            )
        )


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--nuisance-seed",
        action="store",
        default=None,
        help="Hex seed (0x…) replaying a nuisance-randomized test failure deterministically.",
    )
    parser.addini(
        "test_history_dir",
        "Directory where per-run pytest history JSON files are stored. Empty (the default) means "
        "the machine-keyed store outside the worktree — tests.guards.suite_budget.history_dir().",
        default="",
    )
    group = parser.getgroup("test-history")
    group.addoption(
        "--no-test-history",
        action="store_true",
        help="Do not persist per-test history for this pytest run.",
    )
    group.addoption(
        "--test-history-dir",
        action="store",
        default=None,
        help="Override the directory used to store per-run pytest history JSON files.",
    )


def _selection_of(config: pytest.Config) -> dict[str, Any]:
    """What this run SELECTED, as the D21 meter reads it (``suite_budget.Selection``).

    ``narrowed`` is the load-bearing field: a run that measured a SUBSET of its marker tier is not a
    reading of that tier's wall time, and summing its parts into a "suite time" would report a fake
    number *lower* than the truth — the one error a budget meter must never make. ``why`` records
    which knob narrowed it, so an excluded run can say so instead of vanishing (C3).

    Recorded rather than inferred: the reader can reconstruct this from the argv for legacy
    sidecars, but the argv is a lossy encoding of what pytest actually resolved (``testpaths``,
    ``addopts``, an ini ``-m``), and the config object is not."""
    opt = config.option
    why: list[str] = []
    paths = [str(a) for a in config.args]
    testpaths = [str(p) for p in (config.getini("testpaths") or ())]
    if sorted(paths) != sorted(testpaths):
        why.append(f"path arguments {paths!r} (testpaths: {testpaths!r})")
    if getattr(opt, "keyword", ""):
        why.append(f"-k {opt.keyword!r}")
    for name, flag in (("deselect", "--deselect"), ("ignore", "--ignore"),
                       ("ignore_glob", "--ignore-glob")):
        if getattr(opt, name, None):
            why.append(f"{flag} {list(getattr(opt, name))!r}")
    for name, flag in (("lf", "--last-failed"), ("failedfirst", "--failed-first"),
                       ("newfirst", "--new-first"), ("stepwise", "--stepwise")):
        if getattr(opt, name, False):
            why.append(flag)
    return {
        "markexpr": getattr(opt, "markexpr", "") or "",
        "paths": paths,
        "testpaths": testpaths,
        "narrowed": bool(why),
        "why": why,
    }


class TestHistoryRecorder:
    """Writes ONE per-run sidecar into the D21 meter's store.

    ``history_dir=None`` means "this run is not attributable to a checkout" (see
    :func:`tests.guards.suite_budget.checkout_key`) — nothing is written, and the terminal summary
    SAYS SO rather than leaving the operator to guess why the meter never gains data."""

    def __init__(
        self,
        history_dir: Path | None,
        skip_reason: str = "",
        selection: dict[str, Any] | None = None,
    ) -> None:
        self.history_dir = history_dir
        self.skip_reason = skip_reason
        self.selection = selection or {}
        self.started_at = datetime.now(UTC)
        self.output_path: Path | None = None
        self.records: dict[str, dict[str, Any]] = {}

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        record = self.records.setdefault(
            report.nodeid,
            {
                "nodeid": report.nodeid,
                "phase_outcomes": {},
                "phase_durations_s": {},
                "duration_total_s": 0.0,
            },
        )
        record["phase_outcomes"][report.when] = self._normalize_outcome(report)
        record["phase_durations_s"][report.when] = round(report.duration, 6)
        record["duration_total_s"] = round(
            record["duration_total_s"] + report.duration,
            6,
        )

    def pytest_sessionfinish(
        self,
        session: pytest.Session,
        exitstatus: pytest.ExitCode,
    ) -> None:
        if self.history_dir is None:
            return
        self.history_dir.mkdir(parents=True, exist_ok=True)
        ended_at = datetime.now(UTC)
        counts: Counter[str] = Counter()
        tests: list[dict[str, Any]] = []
        for nodeid in sorted(self.records):
            record = dict(self.records[nodeid])
            record["outcome"] = self._final_outcome(record["phase_outcomes"])
            counts[record["outcome"]] += 1
            tests.append(record)

        timestamp = self.started_at.strftime("%Y%m%dT%H%M%SZ")
        self.output_path = self.history_dir / f"{timestamp}-pid{os.getpid()}.json"
        # An early stop measured a prefix of the selection, so it is narrowed however it was invoked
        # (-x, --maxfail, KeyboardInterrupt). Known only now, at session end.
        selection = dict(self.selection)
        if getattr(session, "shouldstop", False):
            selection["narrowed"] = True
            selection["why"] = [*selection.get("why", ()), "the session stopped early"]
        payload = {
            "schema_version": 1,
            "run": {
                "started_at": self.started_at.isoformat(),
                "ended_at": ended_at.isoformat(),
                "duration_s": round((ended_at - self.started_at).total_seconds(), 6),
                "exit_code": int(exitstatus),
                "command": ["pytest", *sys.argv[1:]],
                "cwd": str(Path.cwd()),
                # What this run SELECTED — the field that decides whether its wall time counts as a
                # reading of a D21 cadence tier at all (tests/guards/suite_budget.py).
                "selection": selection,
            },
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
            },
            "summary": {
                "test_count": len(tests),
                "outcome_counts": dict(sorted(counts.items())),
            },
            "tests": tests,
        }
        self.output_path.write_text(json.dumps(payload, indent=2) + "\n")
        # The store outlives every worktree now, so retention is the writer's job (the policy lives
        # with the meter that owns the store — D2 route-through, not a second spelling here).
        _suite_budget.prune_history(self.history_dir)

    def pytest_terminal_summary(
        self,
        terminalreporter: pytest.TerminalReporter,
    ) -> None:
        if self.output_path is not None:
            terminalreporter.write_line(f"test history: {self.output_path}")
        elif self.skip_reason:
            terminalreporter.write_line(f"test history: NOT recorded — {self.skip_reason}")

    @staticmethod
    def _normalize_outcome(report: pytest.TestReport) -> str:
        wasxfail = getattr(report, "wasxfail", None)
        if wasxfail and report.outcome == "skipped":
            return "xfailed"
        if wasxfail and report.outcome == "passed":
            return "xpassed"
        return report.outcome

    @staticmethod
    def _final_outcome(phase_outcomes: dict[str, str]) -> str:
        outcomes = set(phase_outcomes.values())
        if "failed" in outcomes:
            return "failed"
        if "xpassed" in outcomes:
            return "xpassed"
        if "xfailed" in outcomes:
            return "xfailed"
        if "skipped" in outcomes:
            return "skipped"
        return "passed"


def pytest_configure(config: pytest.Config) -> None:
    """Register the history recorder against the D21 meter's store.

    The DEFAULT store is resolved by ``tests.guards.suite_budget.history_dir()`` — outside the
    worktree, keyed by checkout then machine — so history accumulates across worktrees instead of
    resetting with every fresh one (TRANSITION.md §4.11). An explicit ``--test-history-dir`` /
    ``test_history_dir`` still wins and is taken literally (relative to ``rootpath``), which is the
    escape hatch for a run that must keep its sidecar local."""
    if config.getoption("--no-test-history"):
        return
    # Under a distributed run every WORKER would otherwise write its own sidecar holding a shard of
    # the tests and a wall time that is neither the shard's nor the suite's. The controller receives
    # every worker's reports, so it alone records — one run, one sidecar, whatever -n says.
    if hasattr(config, "workerinput"):
        return
    explicit = config.getoption("--test-history-dir") or config.getini("test_history_dir")
    resolved: Path | None
    reason = ""
    if explicit:
        chosen = Path(explicit)
        resolved = (chosen if chosen.is_absolute() else config.rootpath / chosen).resolve()
    else:
        resolved = _suite_budget.history_dir()
        if resolved is None:
            reason = (
                f"{config.rootpath} is not a git checkout, so this run is not attributable to one "
                f"(use --test-history-dir to record it anyway)"
            )
    recorder = TestHistoryRecorder(resolved, reason, _selection_of(config))
    config.pluginmanager.register(recorder, "test-history-recorder")
