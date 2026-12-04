"""Guard-suite session setup for the B1 parse-index engine (perf only — no guard semantics here).

Two housekeeping duties, neither changing what any guard checks or its verdict:

* ``pytest_collection_modifyitems`` pre-warms the shared parse indexes — ``home_guards._index()``
  over ``cmt/**.py`` and ``dead_code._tests_index()`` over ``tests/**.py`` — once, IF the run
  actually selected a guard test. Every guard eventually forces this same one-parse-per-file build
  somewhere; doing it here means the FIRST guard test to run in a fresh process never looks
  anomalously slow just for being first (the cost is real either way — this only decides which
  clock it lands on).

  It hangs off collection-END rather than ``pytest_configure`` (D21 `time-budgeted-suite`): at
  configure time the selection is not yet known, so a ~7s whole-tree parse was paid by every run
  that merely LOADED this conftest — including the commit tier, which demotes the guards that need
  it, and including a one-test ``-k`` run. After selection the question "does anything here need
  the index?" is answerable, and a run that needs it pays exactly what it paid before.
* the module-scoped ``_rewarm_shared_index`` autouse fixture repairs the cache after a
  scratch/witness fixture (``test_bb_guard_engine.py`` / ``test_bb_dead_code.py`` /
  ``test_bb_vocabulary.py``) deliberately points the index at a throwaway tree and clears it on
  exit — a correctness requirement, so no later test ever reads a stale index. Left alone, that
  clear makes whichever unrelated guard test happens to run next silently pay a full tree rebuild.
  Rebuilding here, once per MODULE (the scratch fixtures are function-scoped and reused many times
  per file, so a function-scoped rewarm would rebuild once per witness test instead of once per
  file), attributes the unavoidable rebuild to the module that caused the invalidation instead of
  to an innocent bystander test elsewhere in the suite.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.guards import dead_code as dc
from tests.guards import home_guards as hg


#: The directory whose tests force the shared parse indexes.
_GUARDS_DIR = "tests/guards"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    root = Path(str(config.rootpath))
    for item in items:
        path = getattr(item, "path", None)
        if path is None:
            continue
        try:
            rel = Path(path).resolve().relative_to(root).as_posix()
        except ValueError:
            continue
        if rel.startswith(f"{_GUARDS_DIR}/"):
            hg._index()
            dc._tests_index()
            return


@pytest.fixture(autouse=True, scope="module")
def _rewarm_shared_index():
    """No-op on setup; on module teardown, rebuild either shared index iff a scratch/witness
    fixture in this module left it cleared (``cache_info().currsize == 0``) — restoring the
    invariant that the memoized index always reflects the real tree between test modules."""
    yield
    if hg._index.cache_info().currsize == 0:
        hg._index()
    if dc._tests_index.cache_info().currsize == 0:
        dc._tests_index()
