"""Static shell contract for operator-copied runbook snippets.

Slurm writes ``sbatch --wrap`` bodies as ``/bin/sh`` scripts.  On Turing that shell is dash, so a
direct ``source`` token fails before the intended command runs.  This guard scans the durable
runbook surfaces that operators copy and rejects direct use while allowing an explicitly selected
``bash -lc`` body.  Real ``#!/bin/bash`` heredocs contain no ``--wrap`` and POSIX bodies use ``.``.

The scanner intentionally grades only quoted wrap bodies.  Those are the copyable form used by the
runbooks and give the body a definite boundary; guessing across prose paragraphs would make a
mention of the defect indistinguishable from a launch command.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

_WRAP_BODY = re.compile(
    r"--wrap(?:\s*=\s*|\s+)(?P<quote>['\"])(?P<body>.*?)(?P=quote)",
    re.DOTALL,
)
_SOURCE_COMMAND = re.compile(r"(?:^|[;&|()\s])source(?:\s|$)")
_BASH_LC = re.compile(r"^\s*(?:/bin/)?bash\s+-lc(?:\s|$)")


def direct_source_in_wrap_lines(text: str) -> tuple[int, ...]:
    """One-based lines where a quoted ``--wrap`` body directly invokes bash-only ``source``."""
    hits: list[int] = []
    for match in _WRAP_BODY.finditer(text):
        body = match.group("body")
        if _SOURCE_COMMAND.search(body) and not _BASH_LC.match(body):
            source = _SOURCE_COMMAND.search(body)
            assert source is not None
            hits.append(text.count("\n", 0, match.start("body") + source.start()) + 1)
    return tuple(hits)


def runbook_paths(repo_root: Path = REPO_ROOT) -> tuple[Path, ...]:
    """The durable launch/runbook surfaces named by the September operating procedure."""
    paths = [
        *(repo_root / "campaigns").glob("*.yaml"),
        *(repo_root / "sweeps" / "september").glob("*.yaml"),
        *(repo_root / "sweeps" / "september").glob("*.md"),
        *(repo_root / "vqc" / "impl").glob("*.md"),
        *(repo_root / "cmt").rglob("AGENTS.md"),
        *(repo_root / "cmt" / "instruments").glob("*.py"),
        repo_root / "cmt" / "datagen" / "september_pools.py",
    ]
    return tuple(sorted(set(paths)))


def runbook_source_in_wrap_hits(repo_root: Path = REPO_ROOT) -> tuple[str, ...]:
    """Repo-relative ``path:line`` hits for dash-incompatible direct ``source`` commands."""
    hits: list[str] = []
    for path in runbook_paths(repo_root):
        if not path.is_file():
            continue
        for line in direct_source_in_wrap_lines(path.read_text(encoding="utf-8")):
            hits.append(f"{path.relative_to(repo_root).as_posix()}:{line}")
    return tuple(hits)
