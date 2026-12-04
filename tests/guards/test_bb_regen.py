"""The regen driver's guards (VQC B3; C6 `generated-or-guarded`) — successor to `test_bb_facts.py`.

The generated FACTS STRATUM this file used to guard is gone (TRANSITION.md §3.1, Phase 1): the
three spec strata collapse to intent, so ``spec/facts/*.md`` and ``spec/_glossary_source.md`` were
deleted and ``regen.TARGETS`` with them. What survives is the driver's other half — the ``vqc-canon``
article table in the constitution and the compiled channel blocks (D25) — so this module is renamed
to what it now guards rather than kept under the name of a deleted stratum (C4 `live-tree`).

**The non-vacuity bar SURVIVED the deletion; it was not deleted with it.** That is the whole point
of §3.1(b): eight binding articles discharge through the generated-artifact machinery, and a
conformance check that can pass over nothing is not a check. Concretely:

* :func:`tests.guards.regen.guarded_artifacts` is now the denominator — the UNION of every file
  ``regen_all`` writes (the constitution plus every compiled channel's target). A union cannot be
  emptied by deleting one writer, which is exactly the move that emptied ``TARGETS``.
* :func:`test_regen_artifact_set_is_non_vacuous` asserts that union is non-empty AND that the
  registry the byte-equality suites PARAMETRIZE over (``COMPILED_CHANNELS``) is non-empty — the
  parametrization was the vacuity hole (an empty parametrize is a pytest *warning*, not a failure).
  It is the one assertion here that does not itself depend on a parametrization.
* The retargeted witness fault ``regen-target-set-emptied`` empties ``COMPILED_CHANNELS`` and is
  killed here and in ``test_bb_channels.py`` (D8).

**D7 evidence for what was dropped.** Two tests went with the stratum, and neither claim lost
coverage:

* ``test_facts_file_is_byte_stable`` held "every generated file equals its generator byte-for-byte."
  Its claim moved, not dropped: ``test_bb_channels.py::test_compiled_block_is_byte_stable``
  parametrizes over ``COMPILED_CHANNELS`` and holds exactly that over every surviving generated
  block, and :func:`test_constitution_canon_table_is_byte_stable` below holds it for the canon table.
* ``test_facts_dir_has_no_orphan_files`` held "no undeclared file under ``spec/facts/`` masquerades
  as generated." The directory no longer exists, so the claim is not uncovered — it is unstatable.
  Its living analogue is ``test_bb_channels.py::test_every_block_resolves_to_its_own_file``.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from tests.guards import regen as rg
from tests.guards.home_guards import REPO_ROOT
from tests.guards.regen import (
    COMPILED_CHANNELS,
    REGEN_COMMAND,
    constitution_canon_block,
    guarded_artifacts,
    read_constitution_block,
)


def test_regen_artifact_set_is_non_vacuous() -> None:
    """An empty regen surface is RED (§3.1(b)).

    The byte-equality suites are PARAMETRIZED from the block registry, and pytest reports an empty
    parametrize as a warning rather than a failure — so an emptied registry would take every
    generated-artifact check green over zero cases while the articles discharged through them
    reported themselves satisfied. That is the same failure mode as an unfalsifiable
    ``status: aligned``, and it is what deleting the facts stratum would have caused had this bar
    not moved onto the surviving surface."""
    artifacts = guarded_artifacts()
    assert artifacts, (
        "regen writes NOTHING that any byte-equality guard holds — the generated-or-guarded law "
        "would report itself satisfied while enforcing nothing (a check that can pass over nothing "
        "is not a check, TRANSITION.md §3.1(b))"
    )
    missing = sorted(p for p in artifacts if not (REPO_ROOT / p).is_file())
    assert not missing, f"regen names artifact file(s) that do not exist: {missing}"
    assert COMPILED_CHANNELS, (
        "COMPILED_CHANNELS is EMPTY — every compiled-block byte-equality check is parametrized "
        "from it, so an empty registry generates zero cases and passes over nothing"
    )
    names = [block.name for block in COMPILED_CHANNELS]
    assert len(names) == len(set(names)), f"duplicate compiled-block names: {names}"


def test_constitution_canon_table_is_byte_stable() -> None:
    assert read_constitution_block() == constitution_canon_block(), (
        f"the vqc-canon article table in vqc/constitution.md is stale — regenerate: "
        f"{REGEN_COMMAND}"
    )


def _perturb(text: str, begin: str, end: str) -> str:
    """Replace the body between ``begin`` and ``end`` with a stale marker, keeping both markers."""
    head, rest = text.split(begin, 1)
    _body, tail = rest.split(end, 1)
    return f"{head}{begin}\nSTALE\n{end}{tail}"


def test_regen_repairs_then_settles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``regen_all`` converges in ONE pass: it repairs a stale tree, then writes nothing.

    This is the executable form of the "regen is byte-stable" stage-exit gate, which until now was
    only ever checked by a human running the command twice and reading the counts.

    **Both halves are load-bearing, and the second is the one that can lie.** "The second run
    reports zero stale" passes trivially if regen never writes at all — a driver that repairs
    nothing is silent on every run, including the first. So the repair half is asserted first, and
    it is asserted over a tree deliberately made stale rather than over the live tree (which is
    already at its fixed point, and so would let both halves pass over zero writes — C3, fail
    closed).

    **What convergence actually rules out** is a generator whose output is a function of the
    PREVIOUS FILE CONTENTS rather than of its source registries: alignment padded to whatever width
    is already on the line, a counter, a timestamp, a platform-dependent line ending. None of those
    are caught by the per-artifact byte-equality checks above, because those run on a tree that was
    regenerated moments earlier and therefore always look settled. The final assertion is the sharp
    one: the repaired bytes equal the LIVE artifacts byte-for-byte, so the output is pinned to the
    registries and not to what happened to be sitting in the file.

    Only the two WRITE-target resolvers are redirected into ``tmp_path`` (``block_path`` and
    ``CONSTITUTION_PATH``); ``REPO_ROOT`` is left alone so the GENERATORS still read the real
    registries — the ledger, the vocabulary statute, ``HOMES``. That split is the point: the source of the bytes
    stays live, and only the file being overwritten moves.
    """
    targets = guarded_artifacts()
    for rel in targets:
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dest)

    monkeypatch.setattr(rg, "block_path", lambda block: tmp_path / block.path)
    monkeypatch.setattr(rg, "CONSTITUTION_PATH", tmp_path / rg.CONSTITUTION_REL)

    # Make every generated region stale, keeping the markers so the block still resolves.
    for block in COMPILED_CHANNELS:
        path = tmp_path / block.path
        rendered = rg.render_marker_block(block).split("\n")
        path.write_text(
            _perturb(path.read_text(encoding="utf-8"), rendered[0], rendered[-1]),
            encoding="utf-8",
            newline="\n",
        )
    canon_path = tmp_path / rg.CONSTITUTION_REL
    canon_path.write_text(
        _perturb(canon_path.read_text(encoding="utf-8"), rg.CANON_BEGIN, rg.CANON_END),
        encoding="utf-8",
        newline="\n",
    )

    first = rg.regen_all()
    assert sorted(first) == sorted(targets), (
        f"regen did not repair a deliberately stale tree — it reported {first} but every one of "
        f"{list(targets)} was made stale. A driver that repairs nothing is SILENT on every run, "
        "which would make the byte-stability gate below pass over zero writes"
    )

    second = rg.regen_all()
    assert second == [], (
        f"regen is not idempotent: a second pass over its own output rewrote {second}. The gate "
        '"regen is byte-stable" is unreadable if the command never settles — the generator must be '
        "a pure function of its source registries, not of the file it is overwriting"
    )

    for rel in targets:
        assert (tmp_path / rel).read_text(encoding="utf-8") == (
            REPO_ROOT / rel
        ).read_text(encoding="utf-8"), (
            f"regen rebuilt {rel} to different bytes than the committed artifact — its output "
            "depends on something other than the registries it compiles from (the previous file "
            "contents, the platform's line ending, or the clock)"
        )
