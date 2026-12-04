"""Per-node COST measurement — wall time, accelerator seconds, peak memory (TRANSITION.md §4.9).

The mad_quirky finding — one probe burning ~88% of a campaign's GPU-hours in a pure-Python matrix
inverse — was discovered BY HAND, from epoch-dir mtimes. Nothing in the tree recorded what anything
cost, so "which cell is eating the frontier" was a forensic question rather than a sort. This module
is the measurement half of the answer; the record lands in ``provenance.json`` (already a per-node,
NON-HASHED, projected sidecar, so cost re-keys nothing and enters no content hash) and the read side
surfaces it as tidy columns.

**The meter is sampled, not bracketed.** A stage leaf writes ``done.json`` — and therefore
``provenance.json`` — from INSIDE its own body, so an exit-time bracket would publish nothing in time.
:func:`start_leaf` opens the measurement at leaf entry (``stages._chain.leaf_main``) and
:func:`sample` reads it at whatever moment provenance is written. A node built by a producer that
never opened a meter (the in-process ``dataset`` / ``relabel`` / marker actions the runner drives
directly) samples to all-``None``: absent, never zero — a zero would read as "free" in the very sort
this exists for.

**The accelerator read is GUARDED and its honesty is bounded.** ``accelerator_seconds`` here is the
leaf's wall time attributed to the accelerator when the leaf actually touched one — an UPPER BOUND,
since a GPU leaf's CPU stretches are inside it. On a shared cluster wall time also absorbs contention,
which is exactly why SLURM's own accounting is the better number where it exists; :func:`slurm_job_id`
is the hook a Turing-side reader uses, and that read is deliberately NOT performed here (``sacct`` on
a compute node is a scheduler round-trip per node, and the dev box has no SLURM at all). Both numbers
are recorded so the read side can prefer whichever is present.

**Never assert a cost value in a test (D15).** Cost is empirical data: it varies with hardware,
contention and batch shape. Tests here assert MECHANICS — that a meter opens, that a sample carries
the declared keys, that an un-metered node samples to absent, that the torch read is skipped when
torch is missing. The values themselves are recorded, never asserted.

Torch-free at module level: this is imported by ``cmt.artifact_tree.tree``, which must stay importable
on a CPU-only orchestration host (its ``_lib_versions`` reader is written the same way). Every torch
touch is a guarded, lazy, exception-swallowing read inside a function body.
"""
from __future__ import annotations

import os
import time
from typing import Any

#: The cost keys stamped into ``provenance.json``. Named ONCE here so the writer, the read side and
#: the tests share one spelling — a hand-spelled read key changes no content hash, so it would
#: mis-join silently while every identity guard stayed green.
COST_KEYS: tuple[str, ...] = (
    "wall_seconds",
    "accelerator_seconds",
    "gpu_used",
    "peak_memory_bytes",
    "slurm_job_id",
)

#: The open measurement, or ``None`` when no leaf opened one. Module-level because the leaf entry
#: point and the provenance writer are in different layers and share no object: ``_chain.leaf_main``
#: cannot hand a meter to a ``write_done`` call buried three frames inside the node function.
_open: dict[str, Any] | None = None


def start_leaf() -> None:
    """Open the cost measurement for THIS leaf process (called once, at leaf entry).

    Records the wall-clock start and resets the CUDA peak-memory counter so ``peak_memory_bytes``
    measures THIS leaf rather than whatever the process did before it. Idempotent-by-overwrite: a
    second call restarts the measurement, which is the right behavior for the one caller that has two
    entry points (``stages.train`` drives its own ``_leaf_main``)."""
    global _open
    _open = {"t0": time.monotonic(), "gpu_at_start": _reset_cuda_peak()}


def sample() -> dict[str, Any]:
    """Sample the open measurement — the cost block for a ``provenance.json`` written right now.

    Every key in :data:`COST_KEYS` is present; each value is ``None`` when the fact is not knowable
    here. ``None`` and ``0`` are deliberately different: a node built without a meter, or on a host
    with no accelerator, reports ``None`` (unknown / not applicable), never ``0.0`` — a zero would
    read as FREE in the cost sort this record exists to enable, which is the one wrong answer.

    ``gpu_used`` is True only when the leaf actually ALLOCATED accelerator memory, not merely when a
    GPU was visible: a CPU-only scan scheduled onto a GPU worker is precisely the waste the CPU/GPU
    worker split needs to see, and "a GPU was present" would hide it."""
    blank: dict[str, Any] = dict.fromkeys(COST_KEYS)
    blank["slurm_job_id"] = slurm_job_id()
    if _open is None:
        return blank

    wall = round(time.monotonic() - float(_open["t0"]), 3)
    peak = _cuda_peak_bytes()
    gpu_used = None if peak is None else peak > 0
    return {
        "wall_seconds": wall,
        # Attributed to the accelerator only when one was actually touched; an UPPER BOUND on the
        # true GPU seconds (a GPU leaf's CPU stretches are inside it). Absent, not zero, when the
        # accelerator state is unreadable — the caller must be able to tell "did not use one" from
        # "could not tell".
        "accelerator_seconds": wall if gpu_used else (None if gpu_used is None else 0.0),
        "gpu_used": gpu_used,
        "peak_memory_bytes": peak,
        "slurm_job_id": blank["slurm_job_id"],
    }


def slurm_job_id() -> str | None:
    """This process's SLURM job id, or ``None`` off the cluster.

    The handle a Turing-side reader needs to ask ``sacct`` for the scheduler's own accounting (the
    better accelerator-seconds number, since wall time on a shared cluster absorbs contention). The
    ``sacct`` call itself is deliberately NOT made here — it is a scheduler round-trip per node, and
    the dev box has no SLURM — so this records the KEY and leaves the join to the read side."""
    value = os.environ.get("SLURM_JOB_ID")
    return value or None


def _reset_cuda_peak() -> bool | None:
    """Reset the CUDA peak-memory counter so the sample measures THIS leaf. ``None`` without CUDA.

    GUARDED: torch is imported lazily and every failure mode — torch absent (the dev box), no CUDA
    build, no visible device, a driver that errors on the call — collapses to ``None``. Cost
    instrumentation must never be the reason a build fails; an unmeasured node is a missing row in a
    sort, a crashed node is a lost GPU-hour."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        torch.cuda.reset_peak_memory_stats()
        return True
    except Exception:
        return None


def _cuda_peak_bytes() -> int | None:
    """Peak CUDA bytes allocated since :func:`start_leaf`, or ``None`` when unreadable (GUARDED)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return int(torch.cuda.max_memory_allocated())
    except Exception:
        return None
