"""The grader pre-flight asks the question the WORKER asks (:func:`cmt.config.snapshot_incompleteness`).

The failure this exists for: ``cmt-sept-brjb2`` lost every ``scoring_plant+modelgrade`` node to
FAILED-CODE without the grader executing once. The workers' sidecar resolves the grader through
``snapshot_download(..., local_files_only=True)`` and that call failed on a snapshot missing
``.gitattributes``, ``LICENSE``, ``README.md``, ``USE_POLICY.md`` and
``original/consolidated.00.pth`` — five entries, none of them weights.

That is the shape of failure this module pins, and the reason the fix is a SHARED CALL rather than a
matching one:

* none of the missing entries is a weight, so "the model files are there" is true and useless;
* none of them leaves a DANGLING symlink, because they were never linked at all — so the check's
  own structural probe sees nothing;
* nothing was in flight, so there is no ``*.incomplete`` blob either.

A directory that lists clean and loads not at all is invisible to every probe except the load. So
the pre-flight's first act is :func:`cmt.config._cached_snapshot_path` — the same function, with the
same arguments, that :func:`cmt.config.local_model_path` calls — and the two tests below assert
exactly that identity rather than asserting a hand-copied argument list, which is the thing that
drifted last time.

``huggingface_hub`` is not a test-env dependency, so the library is a ``sys.modules`` fake, in the
``_install_fake_*`` spelling this tree already uses (``_install_fake_hub`` in
tests/core/test_bb_local_model_path.py, whose recorder this file deliberately does NOT import: that
file pins the LOADER's call and this one pins the CHECK's, and a shared fixture would let one
file's convenience silently redefine the other's claim).
"""
from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest

from cmt import config

PIN = "meta-llama/Llama-3.1-8B-Instruct@feedfacecafe0123456789abcdef0123456789ab"

#: The five entries the real snapshot was missing. Kept verbatim rather than reduced to "a file",
#: because the point of the record is that not one of them is a weight — a fixture that dropped a
#: ``.safetensors`` would be a fixture for a failure that never happened and that an ``ls`` catches.
MISSING_NON_WEIGHTS = (
    ".gitattributes",
    "LICENSE",
    "README.md",
    "USE_POLICY.md",
    "original/consolidated.00.pth",
)


class _Hub:
    """A ``snapshot_download`` stand-in over a real fixture directory.

    ``required`` is the repo's full file list. The call succeeds and returns the snapshot path only
    when every required entry EXISTS on disk; otherwise it raises the way hub raises for a snapshot
    it cannot serve locally. That is what makes this fixture reproduce the reported failure rather
    than assert it: the directory is complete in weights and incomplete in the five entries above,
    and nothing but the call notices."""

    def __init__(self, snapshot: Path, required: tuple[str, ...]):
        self.snapshot = snapshot
        self.required = required
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> str:
        self.calls.append((args, kwargs))
        absent = [name for name in self.required if not (self.snapshot / name).exists()]
        if absent:
            raise OSError(
                f"LocalEntryNotFoundError: {len(absent)} file(s) missing from the local snapshot: "
                f"{absent}"
            )
        return str(self.snapshot)


def _install_fake_hub(
    monkeypatch: pytest.MonkeyPatch, hub: _Hub, cache_root: Path, *, offline: bool = True
) -> None:
    """The fake library, with ``HF_HUB_CACHE`` pointed at a REAL cache-shaped directory.

    Pointed at the fixture rather than at a made-up path on purpose: ``_cached_commit`` reads that
    constant, and against a nonexistent cache it answers ``None`` for everything — which would make
    "the check substitutes a cached commit" and "the check passes the revision through"
    indistinguishable, and would let the very divergence under test go unwitnessed."""
    root = types.ModuleType("huggingface_hub")
    root.snapshot_download = hub  # type: ignore[attr-defined]
    constants: Any = types.ModuleType("huggingface_hub.constants")
    constants.HF_HUB_CACHE = str(cache_root)
    constants.HF_HUB_OFFLINE = offline
    root.constants = constants  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", root)
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", constants)


def _snapshot(tmp_path: Path, *, drop: tuple[str, ...] = ()) -> tuple[Path, tuple[str, ...]]:
    """A cache-shaped snapshot: weights present, ``drop`` withheld, no dangling link, no ``.incomplete``.

    Laid out the way hub lays one out (``<repo>/snapshots/<commit>/`` beside ``<repo>/blobs/``) so
    the structural probes run against a real directory and get their real answer — which, for this
    fixture, is 'looks fine'."""
    repo = tmp_path / "models--meta-llama--Llama-3.1-8B-Instruct"
    snapshot = repo / "snapshots" / "feedfacecafe0123456789abcdef0123456789ab"
    snapshot.mkdir(parents=True)
    (repo / "blobs").mkdir()
    required = (
        "config.json",
        "model-00001-of-00004.safetensors",
        "tokenizer.json",
        *MISSING_NON_WEIGHTS,
    )
    for name in required:
        if name in drop:
            continue
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x", encoding="utf-8")
    return snapshot, required


# === the reported failure ========================================================================


def test_a_snapshot_missing_only_non_weight_files_is_refused(tmp_path, monkeypatch) -> None:
    """The exact ``cmt-sept-brjb2`` shape: every weight present, five non-weight entries absent.

    The pre-flight must REFUSE, and the two structural probes must be shown to be the wrong
    instrument for it — the assertions below check that the refusal is the load's, by requiring the
    library's own error text in the message. A check that returned ``None`` here is the outage: the
    campaign launches, every worker claims a grading node, and every one of them dies on the call
    this function was supposed to have already made."""
    snapshot, required = _snapshot(tmp_path, drop=MISSING_NON_WEIGHTS)
    hub = _Hub(snapshot, required)
    _install_fake_hub(monkeypatch, hub, tmp_path)

    why = config.snapshot_incompleteness(PIN)

    assert why is not None, "a snapshot the loader cannot serve must not pass the pre-flight"
    assert "LocalEntryNotFoundError" in why  # the LOAD's verdict, not a directory heuristic
    assert "USE_POLICY.md" in why  # ... naming what is actually absent
    assert "huggingface-cli download" in why  # ... and what to do about it
    assert str(tmp_path) in why  # ... in which cache
    # The structural probes see nothing here, which is exactly why they cannot be the check: no
    # link is broken (the files were never linked) and no download is in flight.
    assert not [p for p in snapshot.rglob("*") if not p.exists()]
    assert not list((snapshot.parent.parent / "blobs").glob("*.incomplete"))


def test_a_complete_snapshot_passes(tmp_path, monkeypatch) -> None:
    """The other half of the claim: this refuses a snapshot the worker cannot load, and only that.

    Without it the fix has a trivial degenerate form — refuse always — which would turn every
    campaign launch red and be indistinguishable from a working pre-flight on the day it lands."""
    snapshot, required = _snapshot(tmp_path)
    _install_fake_hub(monkeypatch, _Hub(snapshot, required), tmp_path)

    assert config.snapshot_incompleteness(PIN) is None


# === the identity that makes the check trustworthy ===============================================


def test_the_preflight_makes_THE_SAME_call_the_worker_makes(tmp_path, monkeypatch) -> None:
    """Same function, same arguments — asserted by comparing the two recorded calls, not by re-typing.

    This is the whole repair. A pre-flight that merely *looks* like the loader's call can drift from
    it (the previous spelling substituted a ``_cached_commit`` revision for an unpinned id, so it
    asked about a snapshot the worker would not necessarily resolve to), and drift is invisible:
    both calls succeed on a warm cache, so the divergence only ever shows up as a campaign that
    passed its pre-flight and died anyway."""
    snapshot, required = _snapshot(tmp_path)
    hub = _Hub(snapshot, required)
    _install_fake_hub(monkeypatch, hub, tmp_path)

    assert config.snapshot_incompleteness(PIN) is None
    config.local_model_path(PIN)

    assert len(hub.calls) == 2, "one call from the check, one from the loader"
    assert hub.calls[0] == hub.calls[1]


def test_an_unpinned_id_is_asked_about_exactly_as_the_worker_asks(tmp_path, monkeypatch) -> None:
    """The divergence that was there: an UNPINNED id.

    The loader passes ``revision=None`` (``split_base_model``'s contract, pinned in
    tests/core/test_bb_local_model_path.py). The check used to substitute a ``_cached_commit`` value
    and ask about that instead — a different snapshot whenever the cache holds more than one, and a
    different question always. It now passes ``None`` too."""
    snapshot, required = _snapshot(tmp_path)
    hub = _Hub(snapshot, required)
    _install_fake_hub(monkeypatch, hub, tmp_path)
    # The cache now holds exactly one snapshot for this id, so ``_cached_commit`` CAN answer -- which
    # is the whole point: the predecessor spelling would substitute that answer here, and only a
    # cache that has one makes the substitution visible.
    assert config._cached_commit("meta-llama/Llama-3.1-8B-Instruct") is not None

    config.snapshot_incompleteness("meta-llama/Llama-3.1-8B-Instruct")

    (args, kwargs) = hub.calls[0]
    assert args == ("meta-llama/Llama-3.1-8B-Instruct",)
    assert kwargs["revision"] is None
    assert kwargs["local_files_only"] is True


def test_the_grader_preflight_routes_through_this_check(monkeypatch) -> None:
    """``campaign check`` / ``campaign launch``'s ``grader_snapshot`` is this function on the grader.

    Pinned because the pre-flight's value is entirely in being RUN: a registry entry that computed
    its own answer would be a second implementation of the question, and the campaign header would
    still claim the check happened."""
    from cmt.judges.model_grade import DEFAULT_GRADER_MODEL
    from cmt.sweep import campaign

    asked: list[str] = []

    def _record(pinned: str) -> str:
        asked.append(pinned)
        return "nope"

    monkeypatch.setattr(config, "snapshot_incompleteness", _record)

    assert campaign.PREFLIGHT_CHECKS["grader_snapshot"]() == "nope"
    assert asked == [DEFAULT_GRADER_MODEL]
