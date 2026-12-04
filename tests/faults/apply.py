"""Apply a witness fault to a TEMP COPY of the ``cmt/`` tree (vqc/impl/B8 item 2).

Never mutates the real tree: the caller supplies a scratch directory, ``cmt/`` is copied
into it, and the fault's textual replacement is applied to the copy. The kill-check runner
(:mod:`tests.faults.check`) then runs the pytest session from that scratch root so
``import cmt`` resolves to the faulted copy.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from tests.faults.registry import REPO_ROOT, Fault


def apply_fault(fault: Fault, scratch_dir: Path) -> Path:
    """Copy ``cmt/`` into ``scratch_dir`` and apply ``fault`` to the copy.

    Returns the scratch root (the directory to prepend to ``PYTHONPATH``). Fails loud if
    the match does not appear exactly once in the copied target file. A guard-layer fault
    (``target_file`` under ``tests/guards/``) patches the harness's ``tests/`` copy, so the
    caller must have materialized the harness into ``scratch_dir`` FIRST (the kill-check
    runner does; see ``tests.faults.check.check_fault``).
    """
    shutil.copytree(
        REPO_ROOT / "cmt", scratch_dir / "cmt", ignore=shutil.ignore_patterns("__pycache__")
    )
    target = scratch_dir / fault.target_file
    text = target.read_text(encoding="utf-8")
    n = text.count(fault.match)
    if n != 1:
        raise ValueError(
            f"Fault {fault.id!r}: match must appear exactly once in {fault.target_file!r}, "
            f"found {n} occurrences"
        )
    target.write_text(text.replace(fault.match, fault.replacement), encoding="utf-8")
    return scratch_dir
