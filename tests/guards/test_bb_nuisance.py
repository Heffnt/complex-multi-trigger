"""The nuisance-randomization fixture's own tests + the hashed-axis tripwire (VQC D9, B9).

Mechanics under test (mechanics are asserted; empirical numbers never are — D15):

* the ``nuisance`` fixture draws FRESH entropy per test and the replay flag pins it;
* a failing nuisance-randomized test prints a one-command ``NUISANCE REPLAY`` line whose seed
  REPRODUCES the failing draw (an unreplayable random red would poison the suite's authority);
* the tripwire: the ``nuisance`` fixture never appears in the same test file as the
  identity-feeding entry points (poisoned-build / config-materialization) — randomizing an
  IDENTITY axis destroys reproducibility instead of testing invariance (the hashed-vs-projected
  line wearing a test costume). Narrow by design; widen as misuse is observed.
"""
from __future__ import annotations

import random
import re
from pathlib import Path

import pytest

from tests.guards.home_guards import REPO_ROOT

# The identity-feeding entry points (content-hash producers) the tripwire watches — start narrow
# (vqc/impl/B9): the poisoned-dataset build + the hashed config materializers.
_IDENTITY_ENTRY_TOKENS: tuple[str, ...] = (
    "build_dataset",
    "materialize_target_poisoning",
    "materialize_trigger_poisoning",
)


def test_nuisance_returns_seeded_rng(nuisance: random.Random) -> None:
    """The fixture yields a stdlib ``Random``; deterministic assertions hold on every draw."""
    draws = [nuisance.random() for _ in range(8)]
    assert all(0.0 <= d < 1.0 for d in draws)


def test_replay_line_renders_and_reproduces(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The two D9 non-negotiables, end-to-end: a failing nuisance test PRINTS the replay line,
    and re-running with that seed REPRODUCES the identical draw."""
    monkeypatch.setenv("PYTHONPATH", str(REPO_ROOT))
    pytester.makeconftest("pytest_plugins = ['tests.conftest']\n")
    pytester.makepyfile(
        test_inner="""
        def test_draw(nuisance):
            value = nuisance.random()
            with open("draws.txt", "a", encoding="utf-8") as f:
                f.write(f"{value}\\n")
            assert False, "deliberate failure to render the replay line"
        """
    )
    first = pytester.runpytest_inprocess("test_inner.py", "--no-test-history")
    first.assert_outcomes(failed=1)
    out = first.stdout.str()
    match = re.search(r"NUISANCE REPLAY: pytest \S+ --nuisance-seed=(0x[0-9a-f]+)", out)
    assert match, f"failure output carries no replay line:\n{out}"
    replay = pytester.runpytest_inprocess(
        "test_inner.py", "--no-test-history", f"--nuisance-seed={match.group(1)}"
    )
    replay.assert_outcomes(failed=1)
    draws = (pytester.path / "draws.txt").read_text(encoding="utf-8").splitlines()
    assert len(draws) == 2 and draws[0] == draws[1], (
        f"the replayed seed did not reproduce the draw: {draws!r}"
    )


def test_nuisance_with_edges_yields_edges_first() -> None:
    from tests.l0_fixtures import nuisance_with_edges

    out = list(nuisance_with_edges(iter([3, 4]), edges=[[], [1]]))
    assert out == [[], [1], 3, 4]


def test_tripwire_nuisance_never_meets_identity_entry_points() -> None:
    """No test file references the ``nuisance`` fixture together with an identity-feeding entry
    point. Crude but it catches the worst mistake: randomizing a hashed axis."""
    offenders: list[str] = []
    for path in sorted((REPO_ROOT / "tests").rglob("*.py")):
        if path.name == Path(__file__).name:
            continue  # this guard names both vocabularies by construction
        text = path.read_text(encoding="utf-8")
        if "nuisance" not in text:
            continue
        hits = [tok for tok in _IDENTITY_ENTRY_TOKENS if tok in text]
        if hits:
            offenders.append(f"{path.relative_to(REPO_ROOT).as_posix()}: {hits}")
    assert not offenders, (
        f"the nuisance fixture appears alongside identity-feeding entry points — identity axes "
        f"are PINNED, never randomized (D9): {offenders!r}"
    )
