"""Canonical-home row: the dev/ scratch quarantine (constitution D26 `scratch-quarantine`).

`dev/` is temporary agent scratch — a place to iterate on single-use files, NEVER a home for
load-bearing infrastructure. Two failure modes this fences, both witnessed by history (the four
campaign controllers that accreted in `dev/*campaign*/` and became the tree's largest C1 violation,
and the operational instruments that rotted ungoverned in `dev/tools/`):

1. **Infra tripwire** — campaign / GPU orchestration (``*.sbatch``, ``*controller*.sh``) must live in
   its home (``cmt.sweep.campaign`` + ``campaigns/*.yaml``), never re-accrete in ``dev/``. This is
   the structural backstop that keeps the campaign-runner consolidation from silently regressing.
2. **No-inbound fence** — governed code must not CITE a scratch path (``dev/todo/…`` etc.). A dev/
   citation rots: the scratch file is temporary, so the reference is a future dangling pointer, and
   (A2) it teaches the next agent that scratch is quotable authority. The "why" belongs in ``spec/``
   or a statute (root AGENTS.md standing order); the code cites those, never scratch.

This IS the classification statute naming the scratch root: :data:`SCRATCH_ROOT` /
:data:`_SCRATCH_SUBDIR_RE`. The generic word "dev/" as a *concept* (this docstring, the policy
prose in ``cmt/instruments/__init__.py`` / ``cmt/text_match.py``) is fine — only a *path into* a
scratch subdir is fenced.
"""
from __future__ import annotations

import re
from pathlib import Path

from tests.guards.canonical_homes import Home

# tests/guards/homes/scratch.py -> homes -> guards -> tests -> repo root
_REPO_ROOT = Path(__file__).resolve().parents[3]

#: The one scratch root (D26). Everything under it is temporary and unreferenceable from governed code.
SCRATCH_ROOT = "dev"

#: A citation of a scratch PATH — a subdir (``dev/todo/…``, ``dev/*campaign*/``) or a top-level
#: scratch file (``dev/simplification-audit.md``) — distinct from the bare word used as a concept
#: (``dev/`` followed by a backtick/space is a concept mention, not a path, and is NOT fenced).
#: The left look-behind stops it matching inside an identifier that merely ENDS in ``dev`` (e.g.
#: ``stddev/plots/``); a leading ``/`` (as in ``/dev/null``) is fine because the tail then needs a
#: ``/``, ``*``, or a file extension, which a bare ``/dev/null`` reference does not have.
_SCRATCH_SUBDIR_RE = re.compile(
    r"(?<![A-Za-z0-9_])dev/(?:\*|[A-Za-z0-9_][A-Za-z0-9_-]*(?:[/*]|\.[A-Za-z0-9]+))"
)

#: The one home for campaign/GPU orchestration — where the infra the tripwire evicts from dev/ belongs.
_INFRA_HOME = "cmt.sweep.campaign + campaigns/*.yaml"


def _is_infra(path: Path) -> bool:
    """A SLURM batch script or a campaign/drain controller — orchestration that belongs in the home."""
    return path.suffix == ".sbatch" or (path.suffix == ".sh" and "controller" in path.name.lower())


def _governed_py_files() -> list[Path]:
    """Every governed ``cmt/`` source file (the code layer that must not cite scratch)."""
    return sorted((_REPO_ROOT / "cmt").rglob("*.py"))


def scratch_quarantine_guard() -> None:
    """D26: dev/ carries no load-bearing infra, and no governed code cites a scratch path."""
    dev = _REPO_ROOT / SCRATCH_ROOT
    if dev.is_dir():
        infra = sorted(
            p.relative_to(_REPO_ROOT).as_posix() for p in dev.rglob("*") if p.is_file() and _is_infra(p)
        )
        assert not infra, (
            f"campaign/GPU orchestration must live in its home ({_INFRA_HOME}), never in {SCRATCH_ROOT}/ "
            f"scratch — a re-accreted controller/sbatch is the exact regression the campaign-runner "
            f"consolidation removed. Offenders: {infra}"
        )

    offenders: list[str] = []
    for path in _governed_py_files():
        text = path.read_text(encoding="utf-8")
        for m in _SCRATCH_SUBDIR_RE.finditer(text):
            offenders.append(f"{path.relative_to(_REPO_ROOT).as_posix()}: {m.group(0)!r}")
    assert not offenders, (
        "governed cmt/ code must not CITE a dev/ scratch path (it rots + teaches scratch-as-authority, "
        "A2/D26) — route the 'why' to spec/ or a statute. Offenders:\n  " + "\n  ".join(offenders)
    )


HOMES_scratch: tuple[Home, ...] = (
    Home(
        name="dev/ scratch quarantine (D26)",
        owns="the dev/ scratch boundary: no load-bearing infra accretes there, no governed code cites into it",
        home_files=("tests/guards/homes/scratch.py",),
        symbols=(),
        tier="S",
        cites="live-tree",
        guard=scratch_quarantine_guard,
    ),
)
