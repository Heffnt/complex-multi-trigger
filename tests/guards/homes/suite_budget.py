"""Canonical-home row: the ONE home of the pytest run-history store (D21 meter; C1 `one-home`).

The per-run history sidecars (``<store>/<checkout>/<machine>/*.json``) are WRITTEN in exactly one
place (``tests/conftest.py``'s ``TestHistoryRecorder``) and READ in exactly one place
(:mod:`tests.guards.suite_budget`), which also owns WHERE the store lives. This row fences both the
reader and the path: no other module may reach into the sidecars directly — a second reader would
re-spell the parse (schema-version, the ``duration_total_s`` field, the file-vs-nodeid split) or the
location (the store moved out of the worktree once already, TRANSITION.md §4.11) and silently diverge
from the meter it is meant to feed. Every consumer (the mutation report's value-density column)
routes through the reader's public functions (``nodeid_max_durations`` / ``load_runs`` /
``file_medians``), and the writer through ``history_dir`` / ``prune_history``.

This is a bespoke (not declarative) fence because the home_guards AST primitives grade ``cmt/**``
only; the sidecar readers live under the test roots. The guard is a raw-source confinement of the
store's two distinctive spellings — the sidecar directory name and the relocation env var — across
every root pytest actually collects (``tests.guards.home_guards.collected_test_py_files``, read from
``pytest.ini``'s ``testpaths``), with the single WRITER (``tests/conftest.py``) exempted (it owns the
write, a distinct concern from the read this row homes; it names the store only through the home's
symbols).
"""
from __future__ import annotations

from pathlib import Path

from tests.guards.canonical_homes import Home
from tests.guards.home_guards import collected_test_py_files

# tests/guards/homes/suite_budget.py -> homes -> guards -> tests -> repo root
_REPO_ROOT = Path(__file__).resolve().parents[3]

#: The reader home — the single module allowed to read the history sidecars.
_READER_HOME = "tests/guards/suite_budget.py"
#: The distinctive sidecar-directory spelling: any file naming it is touching the history store.
_SIDECAR_DIR_NAME = "pytest-history"
#: The store's other load-bearing spelling — the env var that relocates it. A second module reading
#: ``os.environ[...]`` for it would re-home the path just as surely as re-spelling the directory.
_STORE_ENV_VAR = "CMT_TEST_HISTORY"
#: Both markers, fenced together (a file naming EITHER is touching the store).
_STORE_MARKERS: tuple[str, ...] = (_SIDECAR_DIR_NAME, _STORE_ENV_VAR)
#: The meter's own trusted ecosystem — files that legitimately name the store WITHOUT being a second
#: reader, each for a distinct, non-read reason (so a real new reader elsewhere still trips the
#: fence). The set is small, closed, and SHRANK when the store moved out of the worktree:
#:   * the home itself;
#:   * THIS module — it defines the fence's own ``_STORE_MARKERS`` sentinels + documents the store;
#:   * the meter's test — it fabricates synthetic offender strings to exercise this fence.
#: ``tests/conftest.py`` (the WRITER) was exempt while it carried the ini-default path literal; it
#: now resolves the store through ``history_dir()``, so the carve-out was retired rather than kept
#: (D2 anti-Goodhart: carve-outs are a meter, and a dead one still reads as permission).
_EXEMPT: frozenset[str] = frozenset(
    {
        _READER_HOME,
        "tests/guards/homes/suite_budget.py",
        "tests/guards/test_bb_suite_budget.py",
    }
)


def suite_budget_read_is_homed() -> None:
    """C1: only :mod:`tests.guards.suite_budget` locates and reads the pytest-history sidecars (the
    writer + the meter's own test/home files excepted, see ``_EXEMPT``). A new module that spells
    the sidecar dir or the relocation env var itself is red — route it through the meter instead
    (``nodeid_max_durations`` / ``load_runs`` for the read, ``history_dir`` for the path)."""
    offenders: list[str] = []
    for path in collected_test_py_files():
        rel = path.relative_to(_REPO_ROOT).as_posix()
        if rel in _EXEMPT:
            continue
        source = path.read_text(encoding="utf-8")
        if any(marker in source for marker in _STORE_MARKERS):
            offenders.append(rel)
    assert not offenders, (
        f"the pytest run-history store ({_SIDECAR_DIR_NAME}/, ${_STORE_ENV_VAR}) has ONE home "
        f"({_READER_HOME}); these files spell it directly and must route through it "
        f"(tests.guards.suite_budget.nodeid_max_durations / load_runs / history_dir): {offenders}"
    )


HOMES_suite_budget: tuple[Home, ...] = (
    Home(
        name="pytest run-history store (`suite_budget` — the D21 meter)",
        owns=(
            "the ONE home of the pytest run-history sidecar store: where it lives (outside the "
            "worktree, keyed by checkout then machine) and the ONE read of it — the D21 suite-time "
            "meter (per-file medians + budget gate) and the mutation report's duration read"
        ),
        home_files=("tests/guards/suite_budget.py",),
        symbols=(
            "history_dir",
            "store_root",
            "checkout_key",
            "prune_history",
            "load_runs",
            "file_medians",
            "nodeid_max_durations",
            "current_machine_key",
        ),
        tier="L",
        cites="one-home",
        guard=suite_budget_read_is_homed,
    ),
)
