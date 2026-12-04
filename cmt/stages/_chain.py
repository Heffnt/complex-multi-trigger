"""Tree-navigation helpers shared by the stage leaves.

A stage knows its own node dir; the rest of its inputs are reached by walking the
content-addressed path (identity is the chain). The dataset-lineage walk itself
(``nearest_dataset_dir`` / ``function_dir_of`` / ``dataset_dir_of``) is
homed in ``cmt.artifact_tree.nav`` (the read-inverse lives with the tree layout it inverts) and
re-exported here for the leaves, exactly as ``read_config`` delegates to ``tree``. They import
no GPU modules.
"""
from __future__ import annotations

import hashlib
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from cmt import cost
from cmt.artifact_tree import tree
from cmt.artifact_tree.nav import (  # noqa: F401  (re-exported for the stage leaves — the nav home)
    dataset_dir_of,
    function_dir_of,
    nearest_dataset_dir,
)
from cmt.trigger_logic import TruthTable


# The stage-leaf DEFER contract. A leaf that discovers a not-ready-yet dependency
# — an interp method's still-unbuilt substitution twin, the subprocess analogue of a prepare step's
# unprovisioned raw blob (``prepare.RawNotReady``) — raises :class:`StageDeferred` instead of failing.
# :func:`leaf_main` translates it to the sentinel exit code :data:`DEFER_EXIT_CODE`; the runner's
# ``_run_subprocess`` maps that code back to a ``StageDeferred`` the drain pass DEFERS on (never a
# failure, never a cooldown), so the not-ready node steps aside and the worker is freed to build the
# dependency. A sentinel WELL clear of an ordinary non-zero stage failure or the argparse ``2``.
DEFER_EXIT_CODE = 97

# The stage-leaf OUT-OF-MEMORY contract (ledger `worker-give-up-bound-unreachable`). A leaf that
# dies of accelerator OOM exits with this sentinel instead of an ordinary non-zero code, and the
# runner's ``_run_subprocess`` skips its in-pass wait-retries ENTIRELY for that attempt.
#
# WHY THE ASYMMETRY. Escalation to a bigger card is driven by ANY failure — a non-OOM-looking error
# is not evidence of a non-OOM cause, so nothing is trusted to say "this was not OOM". But a
# DETECTED OOM is trusted the one way that is safe: it is positive evidence that WAITING cannot
# help, because the card's total memory is a constant over the life of the job. The 30s + 90s waits
# measured on the incident bought 1.0% and 0.7% recovery across ~700 attempts, and both of those
# recoveries were transient-infra, not memory. Waiting on a known OOM is pure parked GPU.
#
# 96, immediately below :data:`DEFER_EXIT_CODE`, so the two sentinels read as one adjacent block
# well clear of an ordinary stage failure and of argparse's ``2``.
OOM_EXIT_CODE = 96


def is_out_of_memory(exc: BaseException) -> bool:
    """Whether ``exc`` is an accelerator/host OUT-OF-MEMORY death — the ONE spelling of that test.

    ``MemoryError`` is the primary key: ``torch.OutOfMemoryError`` subclasses it (torch >= 2.5), so
    one builtin covers the CUDA allocator, the host allocator, and anything that re-raises either.
    The type-NAME fallback covers a torch old enough (or an accelerator backend foreign enough) that
    its OOM still derives from ``RuntimeError``. It is matched BY NAME because this module must stay
    free of the accelerator framework entirely — it is loaded by every leaf including the CPU-only
    ones, so naming that framework in an import here would put a GPU dependency on the
    dataset/prepare path (fenced by ``tests/pipeline/test_bb_chain.py``).

    A false NEGATIVE here is cheap — the failure is still a failure, still escalates the node to a
    bigger card, and merely pays the in-pass waits first. A false POSITIVE is cheap for the same
    reason: it skips two sleeps. Nothing about the node's fate depends on this classification, which
    is precisely why it is allowed to be a heuristic."""
    return isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError"


class StageDeferred(Exception):
    """A stage leaf's 'not ready yet' signal — the subprocess-leaf analogue of
    :class:`cmt.stages.prepare.RawNotReady`.

    Raised in-leaf when an expected-but-unbuilt dependency is discovered (an interp method's
    substitution twin has no weights payload yet). Carried across the subprocess boundary as
    :data:`DEFER_EXIT_CODE` (via :func:`leaf_main`) and re-raised by the runner's ``_run_subprocess``,
    so the drain pass DEFERS the node (re-scanned next pass, cheaply) rather than marking it failed
    and cooling it down. Distinct from a genuine build error so a real bug is never masked as a
    deferral (a resolver/loader error still raises loud and fails the node)."""


def leaf_main(node_fn: Callable[[Path], None], usage: str) -> int:
    """The single-arg CLI contract shared by the stage leaves: take one node-dir
    argument and run ``node_fn`` on its resolved path, or print ``usage`` to stderr and exit 2.

    A :class:`StageDeferred` raised by the leaf is the DEFER signal: it is NOT a failure,
    so it is translated to the sentinel :data:`DEFER_EXIT_CODE` the runner maps back to a deferral —
    never surfaced as a non-zero build error the runner would escalate.

    An OUT-OF-MEMORY death (:func:`is_out_of_memory`) IS a failure, and stays one — it is translated
    to :data:`OOM_EXIT_CODE` only so the runner can skip waits that provably cannot help. The node
    still records the failure and still escalates to a larger card.

    This is also where the per-node COST meter opens (TRANSITION.md §4.9). It has to be in-leaf: the
    accelerator counters are process-local, so the runner — on the far side of a subprocess boundary —
    cannot see them, and a claim-anchored wall time would silently fold in the runner's failed retry
    attempts. ``cmt.stages.train`` drives its own ``_leaf_main`` (it takes a ``--train-to`` flag) and
    opens the meter itself."""
    argv = sys.argv[1:]
    if len(argv) != 1:
        print(usage, file=sys.stderr)
        return 2
    cost.start_leaf()
    try:
        node_fn(Path(argv[0]).resolve())
    except StageDeferred as exc:
        print(f"[leaf] deferred (not ready): {exc}", file=sys.stderr)
        return DEFER_EXIT_CODE
    except Exception as exc:  # noqa: BLE001 — RE-RAISED unless it is the OOM sentinel case
        if not is_out_of_memory(exc):
            raise
        print(f"[leaf] OUT OF MEMORY: {type(exc).__name__}: {exc}", file=sys.stderr)
        return OOM_EXIT_CODE
    return 0


def read_config(node_dir: Path) -> dict:
    return tree.read_config(node_dir)


def epoch_of(epoch_dir: Path) -> int:
    """Parse the integer epoch from an ``epoch-N`` directory name."""
    name = epoch_dir.name
    if not name.startswith("epoch-"):
        raise ValueError(f"not an epoch dir: {epoch_dir}")
    return int(name.split("-", 1)[1])


def function_config_of(dataset_dir: Path) -> dict:
    """The function config of the function ``dataset_dir`` chains under (function OR scan walk)."""
    return tree.read_config(function_dir_of(dataset_dir))


@dataclass(frozen=True)
class ProducerChain:
    """The walked ancestors of a privileged producer node (defense / interp), whose group dir
    (``defenses/`` or ``interp/``) sits directly under ``epoch-N``. Generic tree navigation only —
    the leaf builds its own kind-specific context (``DefenseContext`` vs ``InterpContext``) from
    these. Interp is a SEPARATE kind; it reuses only this navigation, never the dispatch/context."""

    epoch_dir: Path
    training_dir: Path
    dataset_dir: Path
    function_dir: Path
    epoch: int
    training_cfg: dict
    dataset_cfg: dict
    function_cfg: dict
    truth_table: TruthTable


def walk_producer_chain(node_dir: Path) -> ProducerChain:
    """Walk ``node_dir``'s group dir → ``epoch-N`` → ``training+`` → ``dataset+`` → ``function+``,
    reading each ancestor's config and parsing the truth table. Shared by
    ``stages/defense`` and ``stages/interp``; interp is a SEPARATE kind and only reuses this
    navigation (the group-dir walk), never the dispatch or context construction."""
    epoch_dir = node_dir.parent.parent  # node → group(defenses|interp) → epoch-N
    training_dir = epoch_dir.parent
    dataset_dir = training_dir.parent
    function_dir = dataset_dir.parent
    function_cfg = read_config(function_dir)
    return ProducerChain(
        epoch_dir=epoch_dir,
        training_dir=training_dir,
        dataset_dir=dataset_dir,
        function_dir=function_dir,
        epoch=epoch_of(epoch_dir),
        training_cfg=read_config(training_dir),
        dataset_cfg=read_config(dataset_dir),
        function_cfg=function_cfg,
        truth_table=TruthTable.from_str(function_cfg["truth_table"]),
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
