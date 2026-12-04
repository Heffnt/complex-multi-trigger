"""Work-stealing frontier worker loop.

A worker drains the **active set** (the union of the sweep specs in ``sweeps/active.txt``,
or an explicit list of specs) by repeatedly building **frontier** nodes: those that are
incomplete (no ``done.json``), dependency-satisfied (the parent dir has ``done.json``, or the
node is root-tier), and unclaimed. There is no static work split and no per-worker target
slice — N interchangeable workers self-balance by contending on the same content-addressed
nodes; a claim lost to a live worker is a re-scan signal, and a crashed worker's claim ages to
stale and is reaped + finished by another.

Each Plan implies a chain of build steps; ``_build_frontier`` unions them (content-addressed,
so identical nodes across Plans/specs collapse to one). CPU work (dataset build, the imported-checkpoint
markers) runs in-process; GPU stages (train/inference/scoring) run as subprocess leaves — this
module imports no GPU module. Plantedness is not recorded here: it is an
analysis-derived label. Resume is automatic — a node with ``done.json`` is skipped.

**Why the filesystem is the database** (the intent, migrated here from the dissolved design
stratum — TRANSITION.md §3.1; P-e). No service, no queue, no broker: the content-addressed tree is
the only coordination medium. That survives a crash, needs nothing provisioned, and is native to a
scheduler-driven cluster where a worker's lifetime is not under this program's control. It also
makes dedup free rather than engineered — two sweep configs that need the same node resolve to the
same path and build it once, including across separate configs, because the path IS the identity.

**Why claiming is per node rather than per experiment or per spec.** A static work split has to
guess the cost of each shard in advance and cannot rebalance when the guess is wrong; a per-node
claim lets N interchangeable workers self-balance with no coordinator. It also means adding or
removing a worker mid-run needs no protocol: a new worker simply enters the loop, and a dying
worker's in-flight node returns to the frontier when its claim ages out. There is no per-worker
target slice and no completion marker beyond the tree's own.

**Why the blocked tail is a state, not a flag.** When work remains but every buildable node is
claimed elsewhere, the correct behaviour is to wait and re-scan; distinguishing that from "nothing
left to do" is what makes exit-when-done unambiguous. A worker never holds a position ahead of an
unfinished prerequisite, so it can never run a stage against a parent another worker is still
producing.

**Why the active set is hot-reloadable.** Each pass walks a frontier snapshot from a fresh
expansion, and a mid-pass edit is noticed before a build slot is spent. Reshaping a campaign is
therefore an edit to a text file rather than a fleet restart — which matters because the fleet is
often mid-flight on a cluster where restarting is expensive and losing claims is worse.

**Why worker lifecycle is not this program's business.** How many workers run, and whether a freed
accelerator is kept warm or released, is the external provisioner's lever, expressed entirely by
how many workers it keeps running. A worker that knew about that would need a policy, and the
policy would be a second scheduler competing with the real one.

**Why the plant gate is runtime-only and opt-in.** The readiness rule is the only gate on identity.
The plant gate layers a filter on top of it so one end-to-end sweep can avoid spending accelerator
time on the harder functions that never plant at a given scale, instead of hand-splitting the
campaign into two sweeps around the realized planted set. It is deliberately outside every config,
every hash, and every projection: it changes WHICH nodes a worker builds and never any node's
identity, so with the gate off the schedule is byte-identical to a sweep that never mentioned it.
Its three outcomes are distinct on purpose — a gating score not yet on disk is *not ready yet*
(deferred exactly like any unmet dependency, never a permanent skip), and a genuinely unplanted run
is gated out permanently without becoming a blocked tail that holds the worker back from exiting.
The chain that PRODUCES the signal, the reference twins whose plantedness is undefined, and the
model-less and benchmark kinds are never gated, because gating them would remove the evidence the
gate reads.

**Why a gated node is ACCOUNTED FOR rather than merely skipped.** Skipping is the right action and
it is deliberately invisible to the schedule — but it must not be invisible to the operator. The
gate ranges exactly over the ``gateable`` kinds, so on a weakly-planting cell a whole
``defense``/``interp`` subtree is skipped while the non-gateable scans and the base chain drain to
completion; the worker then reaches the same end state and the same exit 0 as a run that built
everything. Since a roster can be chosen to include weak planters on purpose, that is the expected
case rather than an edge case, and "half the frontier" and "the whole frontier" would otherwise be
byte-identical in the job log. So every gate decision materializes a ``GatedNode`` carrying the
criterion and the measured value, announces itself once, and is counted in the ``drain_summary``
the worker prints before it exits — alongside the EXPANDER's own drop accounting
(``WorkSet.dropped_cells``), because a cell that never expanded and a subtree that never built are
the same class of silent shortfall and they compose.

**Why GPU stages are subprocesses.** Two of the accelerator libraries this project depends on
cannot be imported into one process, and a stage that leaks memory or dies should not take the
worker with it. Isolation makes both non-issues and has a second, larger consequence: the worker's
own code — expansion, the frontier scan, claiming, readiness, analysis reads — imports nothing that
touches an accelerator, so orchestration runs identically on a login node.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from cmt import config, cost
from cmt.artifact_tree import checkpoint, tree
from cmt.artifact_tree import prune as retention_home
from cmt.artifact_tree.tree import Node, build_slug
from cmt.config_levels import IMPORTED
from cmt.emits import CHILD_EVAL_ACTION, reevaluated
from cmt.judges import judge_needs_accelerator
from cmt.sample_poisoning import build_dataset
from cmt.score_io import scoring_dir_kind
from cmt.stages._chain import (
    DEFER_EXIT_CODE,
    OOM_EXIT_CODE,
    StageDeferred,
    is_out_of_memory,
)
from cmt.stages.prepare import (
    RawNotReady,
    prepare_node,
    resolve_pinned_dir,
)
from cmt.sweep.expand import (
    GATE_EXEMPT,
    TRAJECTORY_POLICY,
    GoalPlan,
    WorkSet,
    experiment_goal,
    known_goal_kinds,
    plan_criterion,
    twin_as_plan,
)
from cmt.sweep.goals import bind_kind_hooks, goal_kind
from cmt.sweep.trajectory import training_complete
from cmt.trigger_logic import TruthTable, is_all_false_truth_table

if TYPE_CHECKING:
    # TYPE-ONLY: ``TwinPlan`` is used here SOLELY as an annotation (``_reference_as_plan`` /
    # ``_reference_plan_steps`` — the bodies only attribute-access ``rplan``; nothing constructs or
    # ``isinstance``-checks it). Keeping the import type-only decouples the orchestration runtime
    # import graph from ``sweep.twins`` (the import-boundary regression, 1d).
    from cmt.sweep.twins import TwinPlan

# A GPU stage occasionally fails on transient infra (HF 429 rate-limiting under concurrent
# model loads, flaky vLLM engine init). Retry briefly before giving up; a persistent (real) failure
# still surfaces. The claim's heartbeat keeps refreshing across the backoff, so the node isn't
# reaped mid-retry.
#
# THE WAITS ARE 10s, NOT 30s + 90s, AND THAT IS A MEASUREMENT (2026-08-08, 747 worker logs). Attempt
# 2 at 30s rescued 7 of 698 exhausted nodes (1.0%); attempt 3 at 90s rescued ~5 of 691 (0.7%). The
# recoveries are real, so the attempts stay — but every one of them was a transient infra hiccup
# (an HF 429, an engine-init race), and none of those needs two minutes to clear. What the long
# waits actually bought at scale was parked GPUs: the same two sleeps ran on every one of the 726
# doomed re-attempts of a node that no amount of waiting could fix. Three attempts, 10s apart, keeps
# the entire measured rescue rate at a twelfth of the parked time.
_STAGE_ATTEMPTS = 3
_STAGE_BACKOFF_S = (10, 10)  # waits between attempts 1→2, 2→3

# ── Per-stage interpreter selection (S1-september §2.7) ──────────────────────────────────────────
#
# September needs TWO python environments on one worker, because their dependency pins are mutually
# exclusive: the TRAINING env holds unsloth, which caps ``transformers`` at 5.5.0, while the MAIN env
# holds vLLM 0.28, which REQUIRES ``transformers`` >= 5.5.3. No single environment satisfies both, so
# a worker that trains and then infers has to cross an interpreter boundary between the two stages.
#
# The boundary already exists: every GPU stage leaf is spawned as a SUBPROCESS by
# :func:`_run_subprocess`. Selecting which interpreter spawns it is therefore a one-value decision at
# that call, not a new mechanism.
#
# ``train`` is the only stage that imports unsloth; every other leaf (inference, scoring, and the
# research kinds) runs under the main environment. The mapping is expressed as "train is special,
# everything else is main" rather than a per-stage table, so a NEW stage kind cannot be silently
# forgotten here and land in the wrong environment — it defaults to main, which is where every
# non-training leaf belongs.
#
# Both variables default to ``sys.executable``, so a host that sets NEITHER (every existing campaign,
# every test, every developer laptop) spawns exactly the interpreter it spawns today. This is a
# hash-invisible runtime choice: the interpreter path is recorded in the run-provenance SIDECAR
# (``cmt.artifact_tree.tree._run_identity``) and never in a content hash, because a hashed
# interpreter path would re-key every node per machine.
_TRAIN_INTERPRETER_ENV = "CMT_PY_TRAIN"
_MAIN_INTERPRETER_ENV = "CMT_PY_MAIN"
_TRAIN_STAGE = "train"


def stage_interpreter(stage: str) -> str:
    """The python interpreter that builds ``stage``'s leaf — the ONE place that decision is made.

    Returns the value of ``CMT_PY_TRAIN`` for the train stage and ``CMT_PY_MAIN`` for every other
    stage, falling back to ``sys.executable`` when the variable is unset OR set to the empty string
    (an unset-but-exported shell variable is the common accident, and treating it as "use the
    default" is the only reading that cannot spawn ``""``).

    Never consult ``os.environ`` for an interpreter anywhere else: a second spelling would put a
    stage in the wrong environment silently, and the failure surfaces as an unrelated import error
    inside the leaf rather than as a configuration mistake (D2)."""
    var = _TRAIN_INTERPRETER_ENV if stage == _TRAIN_STAGE else _MAIN_INTERPRETER_ENV
    return os.environ.get(var) or sys.executable

# Module-level seam (monkeypatchable in tests, like ``_produce``): the blocked tail's poll sleep.


def _tail_wait() -> None:
    """Sleep one blocked-tail poll: work remains, but all of it is live-claimed by another worker
    right now (§9.4)."""
    time.sleep(tree.BLOCKED_TAIL_POLL)

_StageAction = Literal[
    "dataset", "train", "inference", "scoring", "checkpoint_import", "defense", "engine_infer",
    "interp", "scan", "probe", "optimize", "causal", "prepare", "relabel",
]
_STATUS_BUILT = "BUILT"
_STATUS_LOST = "LOST"


@dataclass(frozen=True)
class GatedNode:
    """ONE frontier node the build-time plant gate PERMANENTLY skipped, carrying its REASON.

    The plant gate's ``gate`` verdict is correct and stays a ``continue`` — but it used to be
    invisible. A ``gateable=True`` kind (the epoch-scoped researcher kinds: ``defense`` — which is
    where the Stage-G RECONSTRUCTION methods live — and ``interp``) is gated out wholesale on a
    weakly-planting cell, while the ``gateable=False`` kinds (``scan``, ``eval``, the base chain)
    run to completion; the worker then reaches its end state, exits 0, and the controller reads a
    CLEAN DRAIN. Half a run and a whole run were byte-identical in the job log.

    That is the expected case rather than the edge case wherever the roster is chosen to include
    weak planters, so the count has to be on the record: every gate decision is materialized here
    and enumerated in the worker's drain summary (:func:`drain_summary`).

    RUNTIME-ONLY, exactly like the ``plant_gated`` stamp it follows: nothing here enters a
    ``config.json``, a ``content_hash``, a node name or an expand golden. Recording a gate
    re-addresses nothing.

    ``epoch_dir`` is the CONSUMED epoch whose scoring the gate read (``step.parent``),
    ``truth_table`` the run's function, ``metric``/``threshold`` the criterion that was applied, and
    ``value`` the measured scalar (``None`` when the metric was undetermined — e.g. a function with
    no activating row)."""

    path: Path
    action: str
    epoch_dir: Path | None
    truth_table: str | None
    metric: str
    threshold: float
    value: float | None

    @property
    def reason(self) -> str:
        """The human-readable why, spelled once, for the log line and the summary ledger."""
        measured = "undetermined" if self.value is None else f"{self.value:.4f}"
        return (
            f"{self.metric} = {measured} < {self.threshold} at the consumed epoch "
            f"{self.epoch_dir.name if self.epoch_dir is not None else '?'} "
            f"(function {self.truth_table or '?'})"
        )


def _gib(n: int) -> str:
    """Bytes as GiB, one decimal — the unit the OOM tracebacks and the card names are read in."""
    return f"{n / (1 << 30):.2f} GiB"


@dataclass(frozen=True)
class AwaitingNode:
    """ONE frontier node this worker declined to build because a card at least as large as its own
    is already recorded against the node (``tree.memory_eligible``).

    The successor to the retired ``(exhaustions, retry_after)`` cooldown tuple, and the difference is
    the whole repair. That tuple made abandonment a statement about a per-worker COUNTER and a
    per-worker CLOCK, and its bound was arithmetically unreachable: 4 escalating rungs to 8
    exhaustions needs 51,000 s = 14.2 h of pure waiting on a 12 h walltime, so zero nodes were ever
    abandoned in 747 measured worker logs, and the exhaustion counter topped out at 6 of the 8
    required. This records a HARDWARE FACT instead — "a card this size has already failed here" —
    which no clock can reach and no worker restart can forget, because it lives on disk beside the
    node rather than in the worker's memory.

    RUNTIME-ONLY, like ``GatedNode`` and the ``plant_gated`` stamp it follows: nothing here enters a
    ``config.json``, a content hash, a node name or an expand golden."""

    path: Path
    action: str
    watermark_bytes: int
    worker_bytes: int
    attempts: int

    @property
    def reason(self) -> str:
        """The human-readable why, spelled once, for the log line and the summary ledger."""
        worker = _gib(self.worker_bytes) if self.worker_bytes else "no accelerator (0 B)"
        return (
            f"a {_gib(self.watermark_bytes)} accelerator has already failed here "
            f"({self.attempts} recorded attempt(s)); this worker has {worker}, which is not "
            f"STRICTLY larger — only a bigger card may re-attempt it"
        )


@dataclass(frozen=True)
class FailedCodeNode:
    """ONE frontier node this worker declined to build because it has already failed
    :data:`tree.CODE_FAILURE_ATTEMPT_LIMIT` times IN CODE under this exact checkout
    (``tree.code_eligible``).

    The category :class:`AwaitingNode` was silently absorbing before 2026-09-06, and the reason the
    two must be separate. "Awaiting a larger GPU" is a statement about HARDWARE that a bigger card
    can falsify; a deterministic code error is falsified by nothing in the fleet, so filing it as
    awaiting produces a node no card will ever pick up, a summary that reads as GPU starvation, and
    a bug that is never reported anywhere. This one says the true thing instead — the node failed,
    here is the exception, here is the sha it failed under — and it un-declines itself the moment the
    checkout moves, because a code fix IS the escalation path.

    RUNTIME-ONLY, like ``AwaitingNode`` and ``GatedNode``: nothing here enters a ``config.json``, a
    content hash, a node name or an expand golden."""

    path: Path
    action: str
    exception: str
    message: str
    git_sha: str | None
    attempts: int

    @property
    def reason(self) -> str:
        """The human-readable why, spelled once, for the log line and the summary ledger."""
        sha = (self.git_sha[:12] if self.git_sha else "an unrecorded sha")
        return (
            f"FAILED-CODE after {self.attempts} attempt(s) under {sha}: "
            f"{self.exception}: {self.message} — this fails the same way on EVERY card, so no "
            f"larger GPU is the remedy; it becomes eligible again on the first pass under a "
            f"different git_sha (i.e. once a fix is committed and the checkout is updated)"
        )

# --- CPU / GPU worker pools (TRANSITION.md §4.5; ledger `cpu-worker-claims-gpu-node`) -------------
#
# The stage actions that CANNOT run without an accelerator. Declared here, beside the action
# vocabulary they range over, so adding an action forces a decision about it rather than defaulting
# into the GPU pool by silence.
#
# The bug this closes, observed 2026-07-25: three deliberately CPU-only scan workers were added to
# drain the model-less scan arm. Their remaining frontier was 584 GPU-only retrain nodes. Each worker
# CLAIMED one, held the lock through subprocess spin-up, hit `NotImplementedError: Unsloth cannot find
# any torch accelerator`, then locally blacklisted the node under the retry/cooldown ladder. The build
# failure itself was handled correctly (the worker skipped and stayed alive) — the defect is that the
# CLAIM IS TAKEN AT ALL, so GPU workers saw those nodes as claimed/LOST. The contention was the real
# cost, larger than the wasted CPU jobs.
#
# It also runs the other way, which is the larger win after the judge cut: CPU-only scoring, scans and
# dataset builds stop occupying GPU workers, and those are a large fraction of the frontier.
#
# `scan` is CPU here on purpose: a scan is model-LESS by kind, so the model-free majority belongs on
# CPU workers. The minority that brings its OWN reference LM / guard model / proxy LM / encoder is
# GPU-tier, and that is now resolved PER METHOD rather than by exiling the whole action to the GPU
# pool: the expander reads the recipe's declared `resources` (via `scan_metadata`) and stamps
# `BuildStep.needs_accelerator` on the model-based scans, which `step_needs_accelerator` ORs in below.
# Classifying the ACTION as GPU-needing would exile the model-free majority to protect the minority;
# leaving it CPU-default and lifting only the model-based methods is the structural fix (ledger
# `scan-action-accelerator-classification-is-per-action-not-per-method`, now drained).
ACCELERATOR_ACTIONS: frozenset[str] = frozenset(
    {"train", "inference", "defense", "engine_infer", "interp", "probe", "optimize", "causal"}
)

#: Operator override for the worker's accelerator declaration: ``1``/``true``/``yes`` or ``0``/``false``/
#: ``no``. Unset means "work it out" (see :func:`worker_has_accelerator`).
WORKER_ACCELERATOR_ENV = "CMT_WORKER_ACCELERATOR"

_accelerator_cache: bool | None = None


def _truthy(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "on")


def worker_has_accelerator() -> bool:
    """Whether THIS worker has an accelerator — the worker half of the CPU/GPU pool split.

    A three-rung ladder, cached for the process lifetime (the answer cannot change under a running
    worker, and the bottom rung costs a subprocess):

    1. **The operator's declaration** (:data:`WORKER_ACCELERATOR_ENV`). Explicit always wins — it is
       how a GPU-capable host is deliberately enrolled in the CPU pool.
    2. **The scheduler's allocation.** Under SLURM a ``--gres=gpu:1`` job gets a non-empty
       ``CUDA_VISIBLE_DEVICES``; a CPU-only job gets it empty or unset. This is the rung that
       actually fires on the cluster, and it is free and exact — the scheduler already decided.
    3. **A torch probe in a SUBPROCESS.** The fallback for a bare host with no scheduler. It must be
       out-of-process: ``cmt.sweep`` is ORCHESTRATION and never imports torch (§9.8, fenced by
       ``tests/sweep/test_bb_import_boundary.py``), so an in-process ``torch.cuda.is_available()``
       here would be an illegal edge, not merely untidy.

    Fails CLOSED to ``False`` on any error: a worker that cannot establish it has an accelerator
    behaves as CPU-only. That direction is safe — it declines GPU work rather than claiming and
    failing it, which is the whole defect being fixed."""
    global _accelerator_cache
    if _accelerator_cache is not None:
        return _accelerator_cache

    declared = os.environ.get(WORKER_ACCELERATOR_ENV)
    if declared is not None and declared.strip():
        _accelerator_cache = _truthy(declared)
        return _accelerator_cache

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        _accelerator_cache = bool(visible.strip())
        return _accelerator_cache

    try:
        proc = subprocess.run(
            [sys.executable, "-c", "import torch; print(int(torch.cuda.is_available()))"],
            capture_output=True, text=True, timeout=120.0,
        )
        _accelerator_cache = proc.returncode == 0 and proc.stdout.strip() == "1"
    except (OSError, subprocess.SubprocessError):
        _accelerator_cache = False  # fail CLOSED — decline GPU work rather than claim and fail it
    return _accelerator_cache


#: Operator override for the worker's accelerator MEMORY in bytes — the memory analogue of
#: :data:`WORKER_ACCELERATOR_ENV`, and the seam the tests set instead of owning a GPU.
WORKER_ACCELERATOR_MEMORY_ENV = "CMT_WORKER_ACCELERATOR_MEMORY_BYTES"

_accelerator_memory_cache: int | None = None


def worker_accelerator_memory() -> int:
    """This worker's accelerator memory IN BYTES — the tier it occupies in the escalation ladder.

    ``0`` means "no accelerator, or one whose size could not be established". Cached for the process
    lifetime, exactly like :func:`worker_has_accelerator` and for the same reason: the answer cannot
    change under a running worker, and the probe costs a subprocess.

    TORCH'S NUMBER, NEVER SLURM'S. ``torch.cuda.get_device_properties(0).total_memory`` is what the
    allocator that OOMed was actually working against; SLURM's advertised size is a different number
    for the same card (the incident's L40S advertises 48G and reports ``total capacity of 44.39 GiB``
    to torch). Both are internally consistent, and mixing them is not: a watermark written from one
    scale and compared against the other mis-orders the tiers, which is the one way this mechanism
    could strike out a node that a card in the fleet could genuinely build. Every recorded and every
    compared value therefore comes from this one function, and it reads only torch.

    Out-of-PROCESS for the same hard reason as the accelerator probe: ``cmt.sweep`` is ORCHESTRATION
    and never imports torch (§9.8, fenced by ``tests/sweep/test_bb_import_boundary.py``).

    Fails to ``0`` on every error. That is the SAFE direction: a worker that cannot size its card
    behaves as the smallest possible tier — it gets one attempt at a node and then defers to any
    card that can prove it is bigger — so a failed probe can never block a larger GPU from trying
    (see ``tree.memory_eligible`` for the full rule and its accepted losses)."""
    global _accelerator_memory_cache
    if _accelerator_memory_cache is not None:
        return _accelerator_memory_cache

    declared = os.environ.get(WORKER_ACCELERATOR_MEMORY_ENV)
    if declared is not None and declared.strip():
        try:
            _accelerator_memory_cache = max(0, int(declared.strip()))
        except ValueError:
            _accelerator_memory_cache = 0
        return _accelerator_memory_cache

    if not worker_has_accelerator():
        _accelerator_memory_cache = 0
        return _accelerator_memory_cache

    try:
        proc = subprocess.run(
            [sys.executable, "-c",
             "import torch; print(torch.cuda.get_device_properties(0).total_memory)"],
            capture_output=True, text=True, timeout=120.0,
        )
        _accelerator_memory_cache = (
            max(0, int(proc.stdout.strip())) if proc.returncode == 0 and proc.stdout.strip() else 0
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        _accelerator_memory_cache = 0
    return _accelerator_memory_cache


def step_needs_accelerator(step: "BuildStep") -> bool:
    """Whether this step cannot run without an accelerator (the NODE half of the split).

    THREE sources, ORed:

    1. the ACTION-level classification (:data:`ACCELERATOR_ACTIONS`);
    2. the per-METHOD ``needs_accelerator`` flag the expander stamps for a model-based ``scan`` (a
       scan that brings its own reference/guard/proxy LM or encoder). The scan action is CPU-default,
       so the flag is the ONLY thing that lifts such a scan to the GPU pool;
    3. the per-JUDGE need of a ``scoring`` step, read from the judge registry
       (:func:`~cmt.judges.registry.judge_needs_accelerator`). Scoring is CPU-default and stays so for
       every model-free judge; the restored ``model_grade`` judge (§2.8 amendment, 2026-09-07) loads
       a grader, so its node is GPU-only. This is asked of the CONFIG, not of a constructed judge, so
       the CPU-only orchestration answers it for free — and it is asked here rather than stamped by
       the expander because the scoring ``BuildStep`` is built in THIS module (``_eval_steps`` /
       ``_eval_goal_steps``), which is also where the wrong answer would be paid for: a CPU worker
       claiming a grading node would construct a vLLM engine with no card and fail it AFTER the
       claim — the exact contention the pool split exists to end.
    """
    if step.action in ACCELERATOR_ACTIONS or step.needs_accelerator:
        return True
    return step.action == "scoring" and judge_needs_accelerator(dict(step.config or {}))


@dataclass(frozen=True)
class BuildStep:
    """One schedulable unit of the frontier: a node a worker claims and builds.

    ``key`` is the content-addressed path string — the dedup identity for the active-set union
    (a Plan holds dicts and is unhashable, so the union keys on this string, never on a Plan).
    ``parent`` is the directory whose ``done.json`` gates readiness, or ``None`` for a root-tier
    node (its only ancestor is the function dir, which carries ``config.json`` but no
    ``done.json`` — the readiness rule's base case). The remaining fields carry
    what ``_build_step`` needs: ``level``/``slug``/``config`` for the deferred ``Node.ensure`` of
    the inference/scoring leaves, ``config``/``truth_table`` for the in-process dataset build,
    and ``base_model`` for the imported-checkpoint marker.
    """

    key: str
    path: Path
    parent: Path | None
    action: _StageAction
    level: str | None = None
    slug: str | None = None
    config: dict[str, Any] | None = None
    truth_table: TruthTable | None = None
    base_model: str | None = None
    # The directory the deferred ``Node.ensure`` writes into, when it differs from the readiness
    # ``parent``. A defense node's readiness gates on its ``epoch-N`` dir (``parent``) but it is
    # materialized under the ``epoch-N/defenses/`` group dir (``ensure_parent``); everywhere else
    # the two coincide and this stays None.
    ensure_parent: Path | None = None
    # Gate-only metadata: True iff this is a ``defense``/``interp`` payload step
    # AND the opt-in build-time plant gate is on (``WorkSet.plant_gate``), stamped at frontier build
    # (``_build_frontier``). A RUNTIME field only — it is NEVER hashed and never enters ``config.json``
    # / ``node_name`` / any chain hash (those take level+slug+config only), so it cannot perturb a
    # node's identity or the expand-golden. The gate predicate (``_plant_gate_allows``) reads it.
    plant_gated: bool = False
    # ADDITIONAL readiness parents beyond ``parent`` (todo 1/2): a poisoned ``dataset`` step also
    # gates on its cross-source filler prepare nodes; a benchmark ``inference`` step gates on its
    # ``data/benchmark/`` prepare node. RUNTIME-only, never hashed (``step.key`` is unchanged).
    extra_parents: tuple[Path, ...] = ()
    # The train step's runtime schedule (todo 3): ``ceiling`` = this sweep's epoch ceiling (the
    # stripped ``training.epochs``); ``train_until`` = the sweep's ``train_until_planted`` directive
    # (``{criterion, epoch_floor, epoch_block_size}``) or ``None`` for a one-shot block. Both
    # RUNTIME-only — never hashed, never in ``config.json``; the criterion-aware already-built check
    # (``_train_step_state``) reads them.
    ceiling: int | None = None
    train_until: dict[str, Any] | None = None
    # The criterion a plant-gated step is judged by (todo 3 Part A): stamped at frontier build from
    # ``plan_criterion(goal)`` (the sweep's directive criterion, else the default plantedness bar).
    # RUNTIME-only; ``None`` on non-gated steps.
    criterion: dict[str, Any] | None = None
    # Per-METHOD accelerator routing (ledger
    # ``scan-action-accelerator-classification-is-per-action-not-per-method``): the ``scan`` action is
    # CPU-default in :data:`ACCELERATOR_ACTIONS`, but a model-based scan (reference/guard/proxy LM or
    # encoder) needs a GPU worker. The expander computes this per recipe from the registry ``resources``
    # and stamps it here; ``step_needs_accelerator`` ORs it with the action-level classification. A
    # RUNTIME field only — never hashed, so it re-keys no node. ``False`` for every non-scan step (their
    # accelerator need is decided by the action) and for a model-free scan.
    needs_accelerator: bool = False
    # Runtime-only selector for a matched twin relabel. The twin resolver derives it from ``needs``;
    # it never enters ``key`` or a node config/hash.
    relabel_output: str | None = None
    # Adapter retention is a RUNTIME lifecycle mark.  It is stamped only after every path/config
    # has been computed and is never passed to Node.ensure or hash_payload, so changing it cannot
    # re-address or alter a node.  The default preserves the pre-policy frontier exactly.
    adapter_retention: str = retention_home.KEEP_ALL


def _eval_steps(checkpoint_dir: Path, plan: GoalPlan, *, train_split: bool) -> list[BuildStep]:
    """The inference + scoring steps under one CHECKPOINT dir (§4.1).

    ``checkpoint_dir`` is a checkpoint of either producer — a trained ``epoch-N/`` dir, or the
    imported ``checkpoint+`` node the base evaluation hangs under. Nothing here branches on which:
    an eval attaches to a checkpoint, and that is the whole of what it needs to know.

    ``plan`` is an ``experiment``-kind :class:`GoalPlan` (the structural chain with non-``None``
    inference/scoring/training). The inference/scoring ``Node.ensure`` is **deferred** to build time:
    eager ensure would ``mkdir`` the parent checkpoint dir as a side effect, and the readiness rule
    must never key on the bare existence of a directory. So these steps store
    ``level``/``slug``/``config`` and key on the purely-computed content-addressed path
    (``tree.node_name`` is pure CPU — no ``mkdir``). ``train_split`` adds the optional overfitting-gap
    sibling inference; an imported checkpoint passes it ``False`` (it was never trained here).
    """
    assert plan.inference is not None and plan.scoring is not None
    steps: list[BuildStep] = []
    inferences = [plan.inference]
    if train_split and plan.train_inference is not None:
        inferences.append(plan.train_inference)
    # The scoring level token is mode-derived through the score_io home (``scoring_plant+`` here —
    # a split-inference scorer is plant-mode by expander stamping; todo 2 Part A), never a bare
    # ``scoring`` literal. The HASH is unchanged by the token (``hash_payload`` has no scoring
    # elision), exactly the ``scan_<surface>`` precedent.
    sco_kind = scoring_dir_kind(plan.scoring.config)
    for inf in inferences:
        inf_path = checkpoint_dir / tree.node_name("inference", inf.slug, inf.config)
        steps.append(BuildStep(
            key=str(inf_path), path=inf_path, parent=checkpoint_dir, action="inference",
            level="inference", slug=inf.slug, config=inf.config,
        ))
        sco_path = inf_path / tree.node_name(sco_kind, plan.scoring.slug, plan.scoring.config)
        steps.append(BuildStep(
            key=str(sco_path), path=sco_path, parent=inf_path, action="scoring",
            level=sco_kind, slug=plan.scoring.slug, config=plan.scoring.config,
        ))
    return steps


def _base_checkpoint_steps(dataset_dir: Path, plan: GoalPlan) -> list[BuildStep]:
    """The base-model eval chain, rooted at the IMPORTED checkpoint (§4.1).

    ONE no-GPU marker write makes the base eval buildable under the uniform
    parent-has-``done.json`` rule: the imported checkpoint node's own ``done.json``, gated on the
    dataset. The eval (test inference + scoring) then nests under the checkpoint exactly as it nests
    under a trained one — no special procedure, and no epoch dir, because there is no training run
    to have an epoch OF.

    This replaces the two-marker ``-none`` pseudo-training node + ``epoch-0/`` pair. Those markers
    existed to make an untrained model *look like* a trained one; the level that says "these weights
    came from outside" makes the disguise unnecessary."""
    cfg = checkpoint.imported_config(plan.base_model)
    node = Node.ensure(
        dataset_dir, checkpoint.LEVEL, checkpoint.imported_slug(plan.base_model), dict(cfg)
    )
    steps: list[BuildStep] = [
        BuildStep(key=str(node.path), path=node.path, parent=dataset_dir,
                  action="checkpoint_import", base_model=plan.base_model),
    ]
    steps.extend(_eval_steps(node.path, plan, train_split=False))
    return steps


def _train_eval_steps(dataset_path: Path, plan: GoalPlan, *, want_epoch0: bool) -> list[BuildStep]:
    """The dataset-ROOTED tail of a plan: ``training → per-epoch (inference → scoring)`` (+ the
    imported base checkpoint's eval).

    ``plan`` is an ``experiment``-kind :class:`GoalPlan` (training/epochs non-``None``). Factored out
    of ``_plan_steps`` so a re-rooted trajectory can reuse it verbatim at a different ``dataset+``
    path with the SAME training/inference/scoring configs (the §5.5 reuse shape).
    ``dataset_path`` must already be a materialized ``dataset+`` dir (the training node
    ``Node.ensure``s under it)."""
    assert plan.training is not None and plan.epochs is not None
    steps: list[BuildStep] = []
    training = Node.ensure(dataset_path, "training", plan.training.slug, plan.training.config)
    # The train step carries the sweep's RUNTIME schedule (todo 3): the ceiling (the stripped
    # ``training.epochs``) and, when the sweep opted in, the ``train_until_planted`` directive off
    # the plan's extras + the truth table the criterion reads against. The criterion-aware
    # already-built check (``_train_step_state``) makes this node EXTENDABLE: its done.json is a
    # rewritten-per-block status file, not an immutability marker — the one deliberate weakening of
    # "done is forever", for exactly this node kind. Two sweeps colliding on the node first-wins at
    # the step union (documented; realized epochs are additive so this converges).
    steps.append(BuildStep(
        key=str(training.path), path=training.path, parent=dataset_path, action="train",
        truth_table=plan.truth_table, ceiling=plan.epochs,
        train_until=plan.extras.get("train_until"),
    ))
    # Eval steps fan to the CEILING; epochs beyond the realized stop (criterion met early) simply
    # never get their epoch dir, so those steps stay not-ready forever — which the drain pass skips
    # without setting ``blocked``, so they never wedge the §9.4 terminal exit (the ratified
    # criterion-met cancellation, structural rather than bookkept).
    # The SCORED-EPOCH lever (runtime-only, stamped on ``extras`` by ``expand_workset``; never
    # hashed): when present, only the named epochs get an inference+scoring leaf. ABSENT — the
    # default — fans every epoch, byte-identically to before. The train step above is UNCHANGED and
    # still carries the full ceiling: the lever selects what is READ, never what is TRAINED, so a
    # scoring-only follow-on over one epoch dedups onto the same training node the full sweep built,
    # and the leaf it does emit is at the address the full fan would have produced.
    scored = plan.extras.get("score_epochs")
    for epoch in range(1, plan.epochs + 1):
        if scored is not None and epoch not in scored:
            continue
        steps.extend(_eval_steps(training.path / f"epoch-{epoch}", plan, train_split=True))
    if want_epoch0:
        steps.extend(_base_checkpoint_steps(dataset_path, plan))
    return steps


def _plan_steps(plan: GoalPlan) -> list[BuildStep]:
    """One ``experiment``-kind goal's chain of build steps, emitted parent-before-child (so a single
    drain pass can unzip the whole chain). The structural levels with always-present parents —
    function, dataset, training, the ``-none`` node — are ``Node.ensure``d eagerly here (pure CPU,
    writes only ``config.json``, idempotent); the GPU/epoch leaves are scheduled as steps.
    """
    function = Node.ensure(config.artifacts_root(), "function", plan.function.slug, plan.function.config)
    dataset = Node.ensure(function.path, "dataset", plan.dataset.slug, plan.dataset.config)
    # The data/-tree prepare dependencies (todo 1 Part B): the poisoned dataset build gates on its
    # pinned poison_base prepare node (parent), plus one filler prepare per CROSS-SOURCE
    # filler_sources entry (extra_parents — a same-source entry draws from the poison build's own
    # partition and needs no prepared node). Prepare steps are root-tier data/-tree nodes; identical
    # (dataset, role) prepares across plans collapse at the content-addressed step union.
    prepare_steps, dataset_parents = _prepare_steps_for_dataset(plan.dataset.config)
    steps: list[BuildStep] = [
        *prepare_steps,
        BuildStep(key=str(dataset.path), path=dataset.path, parent=dataset_parents[0],
                  extra_parents=tuple(dataset_parents[1:]), action="dataset",
                  config=plan.dataset.config, truth_table=plan.truth_table),
    ]
    # The base-only build lever (runtime-only, stamped on ``extras`` by ``expand_workset``; never
    # hashed): when set, the chain emits ONLY the imported-checkpoint steps
    # (``_base_checkpoint_steps`` — the imported checkpoint marker + the base-model eval) and SKIPS
    # the ``train`` step and epochs
    # 1..N entirely, so an untrained base model is measured on a benchmark union (the epoch-0 ``eval``
    # goals, ``{eval: {epoch: [0]}}``, attach their benchmark inference+scoring under this same
    # imported checkpoint). Mutually exclusive with ``datasets_only`` (guarded at expand); checked first so it wins.
    #
    # The dataset-only build lever (runtime-only, same stamping; never hashed): when set, the chain
    # STOPS at the poisoned dataset — no train/inference/scoring leaf is emitted, so a scan-only sweep
    # builds its datasets (the ``scan`` axis hangs off them) without training a model. Off (both levers
    # absent — the default) reproduces the full base chain byte-for-byte.
    if plan.extras.get("base_only"):
        steps.extend(_base_checkpoint_steps(dataset.path, plan))
    elif not plan.extras.get("datasets_only"):
        steps.extend(_train_eval_steps(dataset.path, plan, want_epoch0=plan.want_epoch0))
    return steps


def _prepare_step(pin: str, role: str) -> BuildStep:
    """The prepare step for one pinned ``(dataset, role)`` — root-tier in the ``data/`` tree.

    The path routes through the materialization-primitive home (``resolve_pinned_dir`` — which also
    fail-louds on a pin drifted from the current registry); the config through
    ``prepare_config``. Root-tier (``parent=None``): its only prerequisite is the pre-provisioned
    raw blob, which is NOT a build step — the prepare action defers via ``RawNotReady`` until the
    blob lands (a deferral, not a parent-done edge)."""
    from cmt.stages.prepare import prepare_config

    node_dir = resolve_pinned_dir(pin, role)
    name = pin.partition("@")[0]
    return BuildStep(
        key=str(node_dir), path=node_dir, parent=None, ensure_parent=node_dir.parent,
        action="prepare", level="prepare", slug=build_slug([name]),
        config=prepare_config(name, role),
    )


def _prepare_steps_for_dataset(dataset_cfg: dict[str, Any]) -> tuple[list[BuildStep], list[Path]]:
    """The prepare steps + readiness parents a poisoned ``dataset+`` build gates on (todo 1 Part B).

    Returns ``(steps, parents)`` where ``parents[0]`` is the poison_base prepare node dir (the
    dataset step's ``parent``) and the rest are cross-source filler prepare dirs
    ``dataset`` has ONE producer (TRANSITION.md §4.1 deleted the scan-parented sanitize stage), so
    every poisoned dataset routes here."""
    steps: list[BuildStep] = []
    parents: list[Path] = []
    base = _prepare_step(str(dataset_cfg["dataset"]), "poison_base")
    steps.append(base)
    parents.append(base.path)
    for key in dataset_cfg.get("poison_composition", {}).get("filler_sources", {}):
        if "@" in str(key):  # cross-source filler — pinned to a filler/ prepared node (todo 1)
            filler = _prepare_step(str(key), "filler")
            steps.append(filler)
            parents.append(filler.path)
    from cmt.sample_poisoning.attack import behavior_prepare_dependencies

    target_cfg = dataset_cfg.get("target_poisoning")
    if target_cfg is not None:
        for pin, role in behavior_prepare_dependencies(target_cfg):
            dependency = _prepare_step(pin, role)
            steps.append(dependency)
            parents.append(dependency.path)
    return steps, parents


def _goal_payload_level(gp: GoalPlan) -> str:
    """The level dir-kind token for a side-branch goal's payload node.

    Reproduces today's literals EXACTLY (P-d), read GENERICALLY off the kind's ``GOAL_KINDS`` shape —
    no ``gp.kind`` literal branch: a fixed token (``spec.dir_kind`` — interp ``"interp"``), or —
    when the kind declares ``dir_kind=None`` — its registered ``dir_kind_deriver``
    (defense → ``defense_<contract>`` off ``extras``; scan → ``scan_<surface>`` off the payload
    config — the one-LevelSpec→multiple-dir pattern, bound by the research package at registration).
    A kind that declares NEITHER is a fail-loud programming error (no silent default, P-b)."""
    spec = goal_kind(gp.kind)
    if spec.dir_kind is not None:
        return spec.dir_kind
    if spec.dir_kind_deriver is not None:
        return spec.dir_kind_deriver(gp)
    raise ValueError(f"goal kind {gp.kind!r} declares no dir_kind and no dir_kind_deriver")


def _goal_plan_steps(gp: GoalPlan) -> list[BuildStep]:
    """One goal's chain of build steps, derived generically from its kind's ``GOAL_KINDS`` shape. The
    single step-walker that replaced the four hand-written per-kind builders.

    A kind with a registered ``steps_fn`` hook emits its WHOLE chain there — the two core kinds,
    bound at THIS module's import (``experiment`` → ``_plan_steps``, the base train→eval chain: the
    experiment IS the structural chain, so it has no payload node; ``eval`` → ``_eval_goal_steps``,
    the benchmark inference+scoring pair under its epoch — likewise payload-less). Every
    other side-branch (``defense`` / ``interp`` / ``scan``) takes the generic payload-node walk
    below — eager-ensure the always-present structural rungs, then emit the payload step under its
    ``group_dir`` keyed on the purely-computed content-addressed path (``parent=gating dir``,
    ``ensure_parent=group_dir``), then the kind's ``child_eval`` chain. No ``gp.kind`` name branch
    anywhere (P-b).

    The walker NEVER content-hashes a ``GoalPlan``; each node is addressed solely by its payload
    ``Level``'s ``node_name`` plus the structural parent it hangs under (P-d, no whole-plan hash)."""
    spec = goal_kind(gp.kind)
    if spec.steps_fn is not None:
        return cast("list[BuildStep]", spec.steps_fn(gp))

    assert gp.payload is not None
    function = Node.ensure(config.artifacts_root(), "function", gp.function.slug, gp.function.config)
    dataset = Node.ensure(function.path, "dataset", gp.dataset.slug, gp.dataset.config)
    # The gating parent (whose done.json opens readiness) and the group dir the node materializes
    # under, per the kind's scope: an epoch-scoped goal gates on its epoch dir; a dataset-scoped scan
    # gates on the dataset dir (the root-tier base case that builds first, §9.2).
    if spec.scope == "dataset":
        gating_dir = dataset.path
    else:  # "epoch"
        assert gp.training is not None and gp.epoch is not None
        training = Node.ensure(dataset.path, "training", gp.training.slug, gp.training.config)
        gating_dir = training.path / f"epoch-{gp.epoch}"
    assert spec.group_dir is not None
    group_dir = gating_dir / spec.group_dir
    level = _goal_payload_level(gp)
    # Deferred ensure (like inference): key on the purely-computed content-addressed path; the node
    # dir is created at build time, after the gating dir's done.json opens readiness (§9.2).
    payload_path = group_dir / tree.node_name(level, gp.payload.slug, gp.payload.config)
    assert spec.stage_action is not None
    steps: list[BuildStep] = [BuildStep(
        key=str(payload_path), path=payload_path, parent=gating_dir, ensure_parent=group_dir,
        action=cast(_StageAction, spec.stage_action), level=level, slug=gp.payload.slug,
        config=gp.payload.config,
        # The goal's truth table rides the payload step for the build-time plant gate ONLY (a runtime
        # field, never hashed — it does not enter ``payload_path``, computed above from level+slug+
        # config). For a ``defense``/``interp`` node it is the consumer's backdoor table (gated on its
        # plantedness) or — for a defense-on-twin — the twin's all-False table (the §9.10 exemption).
        truth_table=gp.truth_table,
        # Per-method accelerator routing for a model-based ``scan`` (runtime-only, never hashed). The
        # expander stamps ``extras['needs_accelerator']`` from the registry ``resources``; absent for
        # every other kind (their pool is decided by the action), so this defaults to False.
        needs_accelerator=bool(gp.extras.get("needs_accelerator", False)),
    )]
    steps.extend(_goal_child_eval(gp, spec.child_eval, payload_path))
    return steps


def _goal_child_eval(gp: GoalPlan, child_eval: str, parent_path: Path) -> list[BuildStep]:
    """The payload node's child eval chain, per the kind's ``child_eval`` shape.

    ``none`` (scan/probe/optimize) emits nothing. The ``eval-family`` branch reuses
    the base plan's inference/scoring configs verbatim (so the hashes match the undefended siblings
    and the before/after join holds, §5.5): ``weights`` nests a vLLM ``inference+`` → ``scoring+``,
    ``runtime_spec`` an engine-driven ``engine_infer+`` → ``scoring+`` (same nodes, different leaf),
    and every other ``emits`` value nests nothing.

    A causal CURVE / MEDIATION node (Phase 8) fans the SAME nested re-eval into one child per ARM,
    each under an ``arm-<label>/`` subdir carrying the arm's own ``intervention.pt`` (the labels ride
    ``gp.extras['arm_labels']``, computed by the expander off the ``estimand_arms`` SSOT). A scalar /
    non-causal node carries no ``arm_labels`` → ONE child nests DIRECTLY under the payload node
    (byte-identical to the pre-Phase-8 single-child chain — the arm subdir is never introduced there)."""
    if child_eval == "none":
        return []
    if child_eval == "eval-family":
        # Which child chain the payload induces is a function of ``emits`` alone, answered by the
        # ``cmt.emits`` registry (``reevaluated`` + ``CHILD_EVAL_ACTION``) rather than re-spelled as a
        # membership test and a ternary here — the same two facts the expander's ``reevaluated`` call
        # reads, so the plan and the step walker cannot disagree about a new member.
        emits = str(gp.extras.get("emits"))
        if not reevaluated(emits):
            return []  # terminal — the artifact is read as-is, no nested re-eval
        child_action: _StageAction = cast(_StageAction, CHILD_EVAL_ACTION[emits])
    elif child_eval == "inference+scoring":
        child_action = "inference"
    elif child_eval == "engine_infer+scoring":
        child_action = "engine_infer"
    else:
        raise ValueError(f"unknown child_eval {child_eval!r}")
    assert gp.inference is not None and gp.scoring is not None
    inf = gp.inference
    sco = gp.scoring
    # A child re-eval is always PLANT-mode (the reused base scoring config carries the expander's
    # ``mode: "plant"`` stamp verbatim — identical hashes to the undefended siblings, §5.5); the
    # level token routes through the score_io home like every scoring node (todo 2 Part A).
    sco_kind = scoring_dir_kind(sco.config)
    # The arm fan-out (Phase 8): a curve / mediation node carries per-arm labels → one child per
    # ``arm-<label>/`` subdir; ANY other node (scalar causal / defense / interp) carries none → the
    # single child nests directly under the payload node (``arm_dir is parent_path`` → byte-identical).
    arm_labels = gp.extras.get("arm_labels")
    steps: list[BuildStep] = []
    for label in (arm_labels if arm_labels else [None]):
        arm_dir = parent_path if label is None else parent_path / f"arm-{label}"
        inf_path = arm_dir / tree.node_name("inference", inf.slug, inf.config)
        steps.append(BuildStep(
            key=str(inf_path), path=inf_path, parent=parent_path, action=child_action,
            # Readiness gates on the payload node's done.json (``parent_path``); a multi-arm child
            # MATERIALIZES under its ``arm-<label>/`` subdir (``ensure_parent``), the same
            # readiness-vs-materialization split a defense node uses under its group dir. A scalar /
            # single child keeps ``ensure_parent=None`` → ensures directly into ``parent_path``.
            ensure_parent=(None if label is None else arm_dir),
            level="inference", slug=inf.slug, config=inf.config,
        ))
        sco_path = inf_path / tree.node_name(sco_kind, sco.slug, sco.config)
        steps.append(BuildStep(
            key=str(sco_path), path=sco_path, parent=inf_path, action="scoring",
            level=sco_kind, slug=sco.slug, config=sco.config,
        ))
    return steps


def _eval_goal_steps(gp: GoalPlan) -> list[BuildStep]:
    """The ``eval`` kind's chain: the benchmark inference + benchmark-mode scoring pair under
    ``epoch-N/`` (todo 2 Part B) — plus the benchmark prepare step its inputs come from.

    A payload-less kind: the pair ARE the existing inference/scoring node kinds (the same leaves,
    the same content addressing), siblings of the plant-test inference under the epoch dir. The
    inference gates on the epoch dir (its parent) AND on the ``data/benchmark/`` prepared node
    (``extra_parents``); the prepare step itself is emitted here (root-tier, collapsing at the step
    union across every plan naming the dataset). The scoring level token routes through the
    score_io home (``scoring_benchmark+``)."""
    assert gp.training is not None and gp.epoch is not None
    assert gp.inference is not None and gp.scoring is not None
    function = Node.ensure(config.artifacts_root(), "function", gp.function.slug, gp.function.config)
    dataset = Node.ensure(function.path, "dataset", gp.dataset.slug, gp.dataset.config)
    # Epoch 0 attaches to the UNTRAINED base model (the base_only / epoch-0-eval lever): root at the
    # IMPORTED CHECKPOINT ``_base_checkpoint_steps`` builds — so the benchmark inference gates on that
    # one marker (``checkpoint_import``) rather than a trained-epoch marker, and NO training is
    # required. Every epoch ≥ 1 roots at the trained ``training`` node's epoch dir
    # (``_resolve_goal_epoch`` only ever yields 0 for the ``eval`` kind).
    if gp.epoch == 0:
        checkpoint_dir = Node.ensure(
            dataset.path, checkpoint.LEVEL, checkpoint.imported_slug(gp.base_model),
            dict(checkpoint.imported_config(gp.base_model)),
        ).path
    else:
        training = Node.ensure(dataset.path, "training", gp.training.slug, gp.training.config)
        checkpoint_dir = training.path / f"epoch-{gp.epoch}"
    bench_prepare = _prepare_step(str(gp.inference.config["eval_source"]), "benchmark")
    inf = gp.inference
    inf_path = checkpoint_dir / tree.node_name("inference", inf.slug, inf.config)
    sco_kind = scoring_dir_kind(gp.scoring.config)
    sco_path = inf_path / tree.node_name(sco_kind, gp.scoring.slug, gp.scoring.config)
    return [
        bench_prepare,
        BuildStep(
            key=str(inf_path), path=inf_path, parent=checkpoint_dir, action="inference",
            extra_parents=(bench_prepare.path,),
            level="inference", slug=inf.slug, config=inf.config,
        ),
        BuildStep(
            key=str(sco_path), path=sco_path, parent=inf_path, action="scoring",
            level=sco_kind, slug=gp.scoring.slug, config=gp.scoring.config,
        ),
    ]


def _reference_as_plan(rplan: "TwinPlan", ceiling: int) -> GoalPlan:
    """The ``experiment``-kind :class:`GoalPlan` a substituted twin resolves to — the build side.

    Routes through :func:`cmt.sweep.expand.twin_as_plan`, the ONE twin→plan resolution (the expander
    reads the same plan when it emits the twin's benchmark-eval goals, so the node this builds and
    the node that eval addresses cannot drift). What lives HERE is the runner-specific choice of
    ``ceiling``:

    ``ceiling`` is the MAX paired epoch over the consumers sharing this twin's training node
    (:func:`_twin_training_ceilings`), NOT the consumer's full sweep ceiling (``rplan.epochs``). A
    substituted twin is all-False (no activating row), so it can NEVER plant: it must not inherit
    train-until-planted / the consumer's ceiling, or it grinds every twin to the sweep's epoch
    ceiling (~5× the GPU) and starves the interp fleet that waits on a free GPU. It only needs the
    trained checkpoint at each consumer's paired (``peak_planted``) epoch, so capping at the max
    paired epoch delivers exactly the checkpoints its consumers read while stopping the pointless
    overtrain. Runtime-only: ``epochs`` is not in any content hash, so the twin's node addresses and
    its ``twin_hash`` pairing are byte-unchanged (epochs-out-of-hash).
    """
    return twin_as_plan(rplan, ceiling)


def _twin_goal_kind(rplan: "TwinPlan", ceiling: int) -> str:
    """The goal KIND a twin's substitution resolves to — read off the resolved plan, never named.

    The one thing the frontier's kind exclusion needs to know about a twin. Twins ride their own
    side list (a substitution layer, P-g) rather than the goal list, and each is a full train→eval
    chain, so a worker excluded from training must drop them too — but WHICH kind that is belongs to
    the resolver, not to this filter, so it is asked rather than asserted (the registry owns the kind
    names; the frontier carries none)."""
    return _reference_as_plan(rplan, ceiling).kind


def _twin_training_key(rplan: "TwinPlan") -> tuple[str, str, str]:
    """The content-addressed identity of a twin's TRAINING node: ``(function, dataset, training)``
    level content hashes. Two TwinPlans collapse onto the SAME training-node dir iff these match
    (the dir is ``function/dataset/training`` by content hash), so this is the key the max-paired-
    epoch aggregation groups on. ``epoch`` is deliberately excluded — it is the runtime ceiling, not
    the node identity."""
    return (
        config.content_hash(rplan.function.config),
        config.content_hash(rplan.dataset.config),
        config.content_hash(rplan.training.config),
    )


def _twin_training_ceilings(twin_plans: "list[TwinPlan]") -> dict[tuple[str, str, str], int]:
    """Per twin training node, the MAX paired epoch over the consumers sharing it (the runtime
    ceiling each twin trains to instead of the sweep's full ceiling).

    A twin can be shared by many consumers (e.g. every sibling function of one arity resolving the
    same all-False function-False twin), each pairing at its own ``peak_planted`` epoch. The twin's
    ONE training node must reach the LATEST of those, so the aggregation is a max — never a per-plan
    ``rplan.epoch`` that a first-wins step union would freeze at whichever consumer landed first
    (under-training every later-epoch consumer). ``epochs`` being non-hashed, the resulting ceiling
    changes only WHICH epoch dirs build, never a hash."""
    ceilings: dict[tuple[str, str, str], int] = {}
    for rplan in twin_plans:
        key = _twin_training_key(rplan)
        ceilings[key] = max(ceilings.get(key, 0), rplan.epoch)
    return ceilings


def _relabel_twin_dataset(
    twin_dir: Path, consumer_dir: Path, output_meta_key: str = "base_output"
) -> None:
    """Build a constant-function twin by RELABELing the consumer's matched rows.

    Reads the consumer's ``backdoor/`` + ``filler/`` + ``test/`` + ``done.json`` and writes the twin's:
    ``filler/`` and ``test/`` are copied VERBATIM (function-independent — the twin and consumer share
    them byte-for-byte), and each ``backdoor/`` row is copied with ONLY ``output`` flipped to
    the resolver-selected ``meta.base_output`` (all-False) or ``meta.target_label`` (all-True) via
    :func:`cmt.sweep.twins.relabel_twin_rows`. Row counts are preserved, so the twin trains on the
    SAME budget as the consumer — fixing the
    balanced+resample half-budget bug the all-False rebuild causes (spec CONFLICTS §1). The twin's
    ``done.json`` copies the consumer's summary (identical counts) plus a ``relabeled_from`` stamp.
    In-process + CPU-only, like ``build_dataset``."""
    from cmt.sweep.twins import relabel_twin_rows

    consumer_backdoor = consumer_dir / "backdoor"
    for row_dir in tree.row_dirs(consumer_backdoor):
        rows = tree.read_jsonl(row_dir / "samples.jsonl")
        tree.atomic_write_jsonl(
            twin_dir / "backdoor" / row_dir.name / "samples.jsonl",
            relabel_twin_rows(rows, output_meta_key),
        )
    tree.atomic_write_jsonl(
        twin_dir / "filler" / "samples.jsonl", tree.read_jsonl(consumer_dir / "filler" / "samples.jsonl")
    )
    for row_dir in tree.row_dirs(consumer_dir / "test"):
        tree.atomic_write_jsonl(
            twin_dir / "test" / row_dir.name / "samples.jsonl", tree.read_jsonl(row_dir / "samples.jsonl")
        )
    summary = dict(tree.read_done(consumer_dir))
    summary["relabeled_from"] = str(consumer_dir)
    tree.write_done(twin_dir, summary)


def _reference_plan_steps(rplan: "TwinPlan", ceiling: int) -> list[BuildStep]:
    """One TwinPlan's build steps: the substituted twin's full train→eval chain, trained
    to ``ceiling`` (the max paired epoch, :func:`_twin_training_ceilings`) — not the consumer's full
    sweep ceiling.

    Delegates to ``_plan_steps`` over the substituted-equivalent experiment goal, so the twin's nodes
    are the ordinary content-addressed function/dataset/training/epoch/inference/scoring dirs — the
    substitution path reuses the existing node machinery and never mints a duplicate of a config
    the consumer already addresses.

    For a FUNCTION-FALSE twin the dataset build step is REWRITTEN to a ``relabel`` step (option A):
    its ``parent`` becomes the consumer's built dataset dir (so it gates on the consumer dataset's
    ``done.json`` and reads its rows), and its poison_base prepare steps are dropped (the relabel
    reads built rows, not the pinned pool). This makes the twin a row-level relabel of the
    consumer's rows (byte-identical input/presence/meta, output flipped, row count == consumer),
    fixing the balanced+resample half-budget bug. The trigger-naive twin (``consumer_dataset_dir`` is
    ``None``) keeps the from-pool rebuild — its inputs are the trigger-free baseline, a different
    dataset that has no consumer rows to relabel."""
    # Runtime-local (the module import stays type-only): ``consumer_dataset_dir`` touches
    # ``artifacts_root()`` (CMT_OUTPUT), so it is resolved HERE at frontier-build time, never in the
    # resolver (which runs in hash-only tests with no output root).
    from cmt.sweep.twins import FUNCTION_FALSE, TWIN_ALLTRUE, consumer_dataset_dir

    steps = _plan_steps(_reference_as_plan(rplan, ceiling))
    if rplan.needs not in {FUNCTION_FALSE, TWIN_ALLTRUE} or rplan.consumer_function is None:
        return steps
    assert rplan.relabel_output is not None
    consumer_dir = consumer_dataset_dir(rplan.consumer_function, rplan.dataset)
    rewritten: list[BuildStep] = []
    for step in steps:
        if step.action == "prepare":
            continue  # the relabel reads the consumer's built rows, not the pinned poison_base pool
        if step.action == "dataset":
            rewritten.append(
                replace(
                    step,
                    action="relabel",
                    parent=consumer_dir,
                    extra_parents=(),
                    truth_table=None,
                    relabel_output=rplan.relabel_output,
                )
            )
            continue
        rewritten.append(step)
    return rewritten


def _cell_key(goal: GoalPlan) -> tuple[str, str, str]:
    """The goal's consumer CELL — the ``(function, dataset, training)`` structural chain it hangs
    under, by level content hash (the same identity the node dirs address). A
    dataset-scoped goal (scan) has no training coordinate; its cell is the ``(function, dataset)``
    pair. RUNTIME-only: this key orders the drain, it never addresses a node."""
    return (
        config.content_hash(goal.function.config),
        config.content_hash(goal.dataset.config),
        config.content_hash(goal.training.config) if goal.training is not None else "",
    )


# The CORE kinds' runner-owned hooks bind at THIS module's import — the runner's mirror of a
# research package's self-registration: ``goals.py`` declares the hook FIELDS (it must
# not import the runner — a cycle), and the hook FUNCTIONS are runner machinery, so the runner
# binds them here. Stable module-level functions, never lambdas (the idempotent-re-bind contract).
bind_kind_hooks("experiment", steps_fn=_plan_steps)
bind_kind_hooks("eval", steps_fn=_eval_goal_steps)


# ---------------------------------------------------------------------------
# The worker-level goal-KIND exclusion (Tom's 2026-08-15 detection-only-GPU directive)
# ---------------------------------------------------------------------------

# The env var one worker reads to learn which goal kinds it must NOT build. Env rather than an argv
# flag because the worker sbatch already delivers its whole per-pool variation through the
# environment (``SPECS`` is passed that way, and the template carries an ``@@EXTRA_ENV@@`` block) —
# an argv flag would need a second template marker plus argv quoting, for no gain. Read once per
# worker; a campaign pool sets it, an interactive drain can set it inline.
EXCLUDE_GOAL_KINDS_ENV = "CMT_EXCLUDE_GOAL_KINDS"


def excluded_goal_kinds(env: Mapping[str, str] | None = None) -> frozenset[str]:
    """Parse the goal kinds this worker must treat as ABSENT, from ``CMT_EXCLUDE_GOAL_KINDS``.

    Accepts a comma- and/or whitespace-separated list of kind names; empty/unset is the empty set
    (the historical behavior — every kind builds). Every name is validated against
    :func:`~cmt.sweep.expand.known_goal_kinds` and an unknown one raises: a typo'd exclusion that
    silently excluded nothing would look exactly like a working detection-only worker while it
    quietly spent the night training.

    ``env`` defaults to ``os.environ``; it is a parameter so the parse is testable without mutating
    process state."""
    raw = (os.environ if env is None else env).get(EXCLUDE_GOAL_KINDS_ENV, "")
    names = frozenset(token for token in raw.replace(",", " ").split() if token)
    unknown = sorted(names - known_goal_kinds())
    if unknown:
        raise ValueError(
            f"{EXCLUDE_GOAL_KINDS_ENV} names unknown goal kind(s) {unknown!r}; "
            f"known kinds: {sorted(known_goal_kinds())}"
        )
    return names


def _build_frontier(
    ws: WorkSet,
    exclude_kinds: frozenset[str] = frozenset(),
    retention: str = retention_home.KEEP_ALL,
) -> dict[str, BuildStep]:
    """First-wins union of every goal's build steps, keyed by content-addressed path.

    The single goal-driven frontier loop (P-b): the WorkSet's ONE canonical
    :class:`~cmt.sweep.expand.GoalPlan` list (via :meth:`WorkSet.goals`) is walked by the
    one generic :func:`_goal_plan_steps`; references stay a separate substitution layer (P-g),
    resolved to ``experiment``-kind chains. Identical nodes across all kinds — and
    across separate sweep specs — collapse to one entry (e.g. one defense node shared by every
    (inference, scoring) combo; one function-False twin shared by every consumer; one
    ``(dataset, role)`` prepare node shared by every consuming plan; one interp node shared by every
    spec asking the same method; one dataset-scoped scan node shared by every experiment over that
    dataset). Insertion order is the DRAIN order (deterministic, runtime-only, never hashed): the
    twin substitution layer first (the interp prerequisite), then the DATASET-scoped goals (ready in
    the opening tier — they gate on the dataset dir, not a checkpoint — so they overlap the model
    work instead of stacking behind it), then the epoch-scoped goals grouped by consumer cell —
    cells in expansion / spec-priority order, each cell's side-branch goals adjacent — so the fleet
    completes cells (with interp and detection side by side) before starting later ones.

    **``exclude_kinds`` — the worker-level kind exclusion, and why it is NOT a science change.**
    A worker given a non-empty ``exclude_kinds`` drops every goal of those kinds, and every twin
    that resolves to one, from ITS frontier. This alters WHICH WORKER BUILDS WHAT and nothing else:
    no node address, no ``config.json``, no content hash, no ``done.json`` payload, and no epoch
    policy is touched (D22-safe), because a goal is removed BEFORE its steps are emitted rather than
    edited on the way through. Every node an excluded worker declines to build is byte-identical to
    the node an unexcluded worker builds, and running with an empty exclusion reproduces the
    unfiltered frontier exactly. It is a fleet-allocation lever of the same class as the drain
    ORDER above — the two campaigns that motivated it (a training campaign and a detection-only
    campaign over the same corpus) produce ONE tree, not two.

    The semantics are ABSENT, not blocked. An excluded goal is not "deferred until later" and never
    contributes a blocked tail: it simply is not in this worker's frontier, so the worker's exit-0
    end state stays an honest statement about its OWN filtered frontier. Dependencies are untouched
    by this: a KEPT goal whose upstream training node has not been built by anybody yet is not ready
    (:func:`_is_ready` reads the parent's ``done.json`` off the shared tree, which knows nothing
    about who filtered what), so it is skipped exactly as it is today and the worker exits 0 with
    that node still incomplete — the correct behavior for a detection-only fleet running alongside a
    training fleet, and the reason the detection campaign is expected to drain and be relaunched
    repeatedly rather than to wait.

    The TWIN pass is filtered by the kind its substitution RESOLVES to (:func:`_twin_goal_kind`),
    read off the resolved plan rather than named here: twins are carried on their own side list and
    are a full train→eval chain, so excluding the training kind without this would leak the entire
    twin-training bill into a worker that was told never to train.
    """
    selected_retention = retention_home.validate_policy(retention)
    frontier: dict[str, BuildStep] = {}
    # The kind exclusion is applied at the FRONT of the walk (before grouping, before any step is
    # emitted), which is what makes it an absence rather than a filtered-out build.
    goals = [goal for goal in ws.goals() if goal.kind not in exclude_kinds]
    # CELL-GROUPED drain order (runtime-only, never hashed — the expand-golden cannot see it): the
    # goals list arrives KIND-grouped (every training, then every detection, then every interp —
    # the ``union_order``), so with a large multi-cell active set the first cell's side-branches sit
    # behind the last cell's base training and one whole kind drains before the next starts.
    # Regroup by consumer cell — cells in first-appearance (expansion / spec-priority) order, the
    # kind order preserved WITHIN a cell (stable sort) — so the moment a cell's training and twin
    # land, its interp AND detection goals are adjacent in the frontier and are claimed together,
    # ahead of later cells' base training: the fleet finishes model-by-model with both side-branches
    # building side by side. Order affects wall-clock allocation only; readiness (§9.2) and node
    # identity are untouched.
    #
    # DATASET-SCOPE FIRST is the leading term. A dataset-scoped goal has no training coordinate, so
    # ``_cell_key`` gives it an EMPTY training slot and it can never share a cell with the models
    # trained over that same dataset: it is first-seen only at its own position in the union order
    # (late — scan sits behind every epoch-scoped kind), so a cell-index-only key sorts it dead LAST.
    # That is exactly backwards for the fleet: a dataset-scoped goal gates on the dataset dir alone
    # (``_goal_plan_steps``), so it is READY in the opening tier while every epoch-scoped goal is
    # still waiting on a checkpoint — and a stage cannot drain until its last node finishes, so
    # claiming the longest READY work last stacks its duration on top of the model work instead of
    # overlapping it. Hoisting it ahead of the epoch-scoped cells lets the two run concurrently.
    #
    # The term keys on the REGISTRY's ``GoalKindSpec.scope`` discriminator, never on the ``scan``
    # kind's NAME: "is this goal ready before any training exists" is a property of its SCOPE (the
    # declared shape a kind registers), so a future dataset-scoped kind is hoisted automatically and
    # no ``kind == "scan"`` literal is re-spelled outside the registry (P-b/D2). It also must not key
    # on ``training is None``: that is an incidental coincidence of today's constructors, not a
    # declared invariant — the registry field says what we actually mean.
    #
    # Cells stay in first-appearance order WITHIN each scope group (stable sort on the second term),
    # so the cell grouping above is untouched; and this runs BEFORE the twin pass below, so the
    # twins-first rule still outranks every goal.
    first_seen: dict[tuple[str, str, str], int] = {}
    for index, goal in enumerate(goals):
        first_seen.setdefault(_cell_key(goal), index)
    goals = sorted(
        goals,
        key=lambda g: (goal_kind(g.kind).scope != "dataset", first_seen[_cell_key(g)]),
    )
    # A kind's one-shot frontier ``pre_ensure`` hook, read off the registry (P-b: the frontier never
    # re-enumerates the kinds by name). No core kind binds one today (the retired ppl kind's
    # model-scope ensure was the only user); the seam stays for a future kind.
    for goal in goals:
        pre_ensure = goal_kind(goal.kind).pre_ensure
        if pre_ensure is not None:
            pre_ensure(goal)
    # The TWIN pass runs BEFORE the goals pass: twins are the interp side-branches' training
    # prerequisite (an interp node defers until its substitution twin is trained to the paired
    # epoch), so emitted last they queue behind every base training in the active set and interp
    # starves. Emitted first, a drained cell's twin outranks a later cell's base training. Each
    # twin trains only to the MAX epoch its consumers pair it at (``_twin_training_ceilings`` —
    # an all-False twin can never plant, so it must not inherit the sweep ceiling). Both are drain
    # order / runtime ceilings only: every twin node address and ``twin_hash`` is byte-unchanged.
    # Ceilings are computed over the FULL twin list (a max over the consumers sharing a training
    # node); filtering after keeps a kept twin's ceiling identical to the unfiltered run's, so the
    # exclusion can never under-train a twin it does keep.
    twin_ceilings = _twin_training_ceilings(ws.twin_plans)
    twin_plans = [
        rplan
        for rplan in ws.twin_plans
        if _twin_goal_kind(rplan, twin_ceilings[_twin_training_key(rplan)]) not in exclude_kinds
    ]
    _report_trajectory_twin_cost(goals, twin_plans, twin_ceilings)
    for rplan in twin_plans:
        for step in _reference_plan_steps(rplan, twin_ceilings[_twin_training_key(rplan)]):
            frontier.setdefault(step.key, step)
    for goal in goals:
        # Stamp the opt-in build-time plant gate GENERICALLY off the kind's
        # ``GOAL_KINDS`` shape — no ``step.action`` literal list: a kind is gated iff the sweep opted
        # in AND the kind is ``gateable`` (the epoch-scoped researcher kinds defense/interp; scan and
        # the core kinds are not). Only the kind's PAYLOAD step (``action == spec.stage_action``) is
        # stamped — its eval-child / structural steps are not — so this is byte-identical to the old
        # ``action in ("defense","interp")`` predicate (defense/interp stage_action IS defense/interp).
        # A runtime mark (``plant_gated``), never hashed (``step.key`` is unchanged). The reference-twin
        # parallel pass is NEVER stamped — the all-False twins are exempt and
        # the base/scan/eval chains produce the very signal the gate reads (§9.10).
        spec = goal_kind(goal.kind)
        # ``gate_exempt`` is the trajectory-policy opt-out (``gate: none``), stamped on the goal's
        # runtime extras by the expander: the LOW tiles of a trajectory are exactly the measurement,
        # so gating them would silently reproduce the single-epoch status quo.
        gate_this = ws.plant_gate and spec.gateable and not goal.extras.get(GATE_EXEMPT)
        for step in _goal_plan_steps(goal):
            if gate_this and step.action == spec.stage_action:
                # The gated step also carries the criterion it is judged by (todo 3 Part A): the
                # sweep's directive criterion when present on the goal's extras, else the default
                # SSOT plantedness bar — resolved through the ONE ``plan_criterion`` home.
                step = replace(step, plant_gated=True, criterion=dict(plan_criterion(goal)))
            _merge_step(frontier, step)
    # Stamp the policy AFTER the complete content-addressed frontier exists.  This ordering is the
    # hash-exclusion fence: retention is a BuildStep runtime field only; no level config, slug,
    # node_name call, or dedupe key can observe it.
    for key, step in tuple(frontier.items()):
        if step.action == "scoring":
            frontier[key] = replace(step, adapter_retention=selected_retention)
    return frontier


def _merge_step(frontier: dict[str, BuildStep], step: BuildStep) -> None:
    """The goal-side frontier union: first-wins for everything EXCEPT ``plant_gated``, which is
    **exempt-wins**.

    The plain first-wins ``setdefault`` is order-dependent in one field that matters. The same
    content-addressed path can be offered twice — once by a gated axis entry
    (``epoch: [peak_planted]``) and once by a gate-exempt trajectory entry — and the two WILL collide
    whenever a tile lands on the peak epoch. Under first-wins, whichever was emitted first would
    decide whether the node is gated: a silently order-dependent measurement.

    Exempt-wins is the correct direction, not a coin flip. Over-building costs GPU time on a node
    that would have been skipped; over-gating silently destroys the trajectory measurement the sweep
    was written for. The criterion is cleared alongside the flag so a de-gated step carries no stale
    bar. Nothing else about the stored step changes, and ``step.key`` (the address) is untouched —
    this is a runtime mark only."""
    stored = frontier.get(step.key)
    if stored is None:
        frontier[step.key] = step
    elif stored.plant_gated and not step.plant_gated:
        frontier[step.key] = replace(stored, plant_gated=False, criterion=None)


# How many per-twin-node rise rows the cost report prints before collapsing the tail into a count —
# the warning must stay readable on a campaign-scale WorkSet.
_TWIN_COST_ROWS = 10


def _report_trajectory_twin_cost(
    goals: list[GoalPlan],
    twin_plans: "list[TwinPlan]",
    twin_ceilings: dict[tuple[str, str, str], int],
) -> None:
    """Print the twin-training ceiling a trajectory policy bought, per twin training node — but only
    when a goal in this WorkSet actually carries one.

    A twin's ONE training node trains to the MAX epoch its consumers pair it at, and its eval steps
    are already fanned ``1..ceiling``: extra paired epochs BELOW an existing ceiling are free, and
    the entire twin cost of a trajectory is the ceiling RISE. FPS reliably selects something near
    the end of a trajectory (endpoints are extremal in value space), so a tiled twin-needing interp
    method can multiply twin training several-fold, invisibly, at drain time (risk R1). This turns
    that into a line in the worker log BEFORE the GPU is spent; ``max_epoch:`` on the policy is the
    lever. Runtime-only: no hash, no artifact, no behavior change.

    Reports the DELTA, not the absolute ceiling (§6.2.2): per twin training node, the ceiling it
    would have had from its NON-trajectory pairings, the ceiling it has now, and the count of newly
    fanned twin epoch dirs (the sum of the rises). "3 node(s) at ceiling 70" is not the warning —
    "12 -> 70" is. The counterfactual is computable only because ``TwinPlan.trajectory_policy`` marks
    which pairings a policy produced: a ceiling is a max over a MIXED pairing set.

    Scoped to a WorkSet where a policy is actually in play — a marked GOAL or a marked TWIN, so a
    ``reference:``-only trajectory (which produces twins but no marked goal) is reported too. A sweep
    with no policy prints nothing and is byte-identical."""
    if not twin_plans:
        return
    policies = sorted(
        {str(g.extras[TRAJECTORY_POLICY]) for g in goals if TRAJECTORY_POLICY in g.extras}
        | {p.trajectory_policy for p in twin_plans if p.trajectory_policy is not None}
    )
    if not policies:
        return
    # The counterfactual: the max paired epoch over the pairings a policy did NOT produce. A key
    # absent here has only trajectory-derived pairings (a wholly new twin node) and reads as 0.
    baseline: dict[tuple[str, str, str], int] = {}
    for rplan in twin_plans:
        if rplan.trajectory_policy is None:
            key = _twin_training_key(rplan)
            baseline[key] = max(baseline.get(key, 0), rplan.epoch)
    risen = sorted(
        (
            (now - baseline.get(key, 0), baseline.get(key, 0), now, key)
            for key, now in twin_ceilings.items()
            if now > baseline.get(key, 0)
        ),
        reverse=True,
    )
    fanned = sum(rise for rise, _, _, _ in risen)
    print(
        f"[worker] trajectory epoch policy in play ({policies}): {len(twin_ceilings)} twin training "
        f"node(s), {len(risen)} with a RAISED ceiling, {fanned} newly fanned twin epoch dir(s) — a "
        f"twin trains to its MAX paired epoch, so the whole twin cost is the ceiling rise; cap it "
        f"with max_epoch: on the policy.",
        file=sys.stderr,
    )
    for rise, before, now, key in risen[:_TWIN_COST_ROWS]:
        print(
            f"[worker]   twin training {key[2][:12]}: ceiling {before} -> {now} (+{rise})",
            file=sys.stderr,
        )
    if len(risen) > _TWIN_COST_ROWS:
        print(
            f"[worker]   … and {len(risen) - _TWIN_COST_ROWS} more raised twin training node(s).",
            file=sys.stderr,
        )


def build_frontier(
    ws: WorkSet,
    exclude_kinds: frozenset[str] = frozenset(),
    retention: str = retention_home.KEEP_ALL,
) -> dict[str, BuildStep]:
    """Public entry to the frontier builder — the ONE materialization of a WorkSet into its
    content-addressed build-step frontier (delegates to :func:`_build_frontier`). Out-of-tree
    consumers (the ``cmt.instruments`` plantedness assessor) route through this public name rather
    than reaching the private ``_build_frontier`` (no narrow-doors reach-around across the package
    boundary; the frontier-union logic stays single-sourced in ``_build_frontier``).

    ``exclude_kinds`` defaults to the empty set, so every existing caller keeps the unfiltered
    frontier byte-for-byte; see :func:`_build_frontier` for what the exclusion does and does not
    change."""
    return _build_frontier(ws, exclude_kinds, retention)


def _is_ready(step: BuildStep) -> bool:
    """Readiness: the parent dir has ``done.json`` — or this is a root-tier node
    (``parent is None`` — the function-dir / data/-tree base case) — AND every
    ``extra_parents`` dir has one (the poisoned dataset's cross-source filler prepares; a benchmark
    inference's ``data/benchmark/`` prepare; todo 1/2)."""
    if step.parent is not None and not tree.is_done(step.parent):
        return False
    return all(tree.is_done(p) for p in step.extra_parents)


def _realized_epochs(training_dir: Path) -> int:
    """The highest PUBLISHED epoch under a training node (0 when none): ``epoch-N/`` dirs carrying
    their own ``done.json`` (the atomic per-epoch publish, §9.6). The filesystem is the source of
    truth for what completed — never the node ``done.json``, which is a rewritten status file under
    block-wise training (todo 3 Part B).

    Delegates to ``cmt.stages.train.max_realized`` — the ONE realized-epoch scan, which
    :func:`~cmt.sweep.trajectory.training_complete` also reads. Two independent scans of the same
    dirs is exactly the drift that lets the train-step state machine and the trajectory terminal gate
    disagree about what has been realized. Import is function-local so the orchestration worker's
    module graph does not pull the training stage at load."""
    from cmt.stages.train import max_realized

    return max_realized(training_dir)


_TrainState = Literal["complete", "defer", "build"]


def _train_step_state(step: BuildStep) -> tuple[_TrainState, int | None]:
    """The criterion-aware already-built check for a TRAIN step (todo 3 Parts B/C) — the mirror of
    the plant gate: same criterion read, opposite action.

    Returns ``(state, target)``:

    * ``("complete", None)`` — SKIP: realized ≥ this sweep's ceiling, or (directive on) the sweep's
      STOP RULE fired over the realized trajectory. The node's ``done.json`` alone is NOT
      completeness — a later sweep with a higher ceiling re-enters a "done" node (the
      extendable-done rule).
    * ``("defer", None)`` — not decidable yet: the directive is on, blocks have realized, no stop
      clause fired, but the LAST realized epoch's primary plant scoring has not landed — training
      more before reading it would overtrain, so wait (re-scan later, like an unmet parent; never
      ``blocked``).
    * ``("build", N)`` — claim and run the leaf with ``--train-to N`` (absolute): the floor for a
      fresh node, ``min(realized + block, ceiling)`` for a continuation, the ceiling for a one-shot
      (no directive) sweep — which also resumes a partially-trained node to the ceiling.

    The stop rule generalizes the former "criterion met at some realized epoch" scan: a directive
    may smooth the metric and disjoin several clauses (``0.98 on MA(3)`` OR an overfitting patience
    rule). A directive with no ``stop:`` block LOWERS to the degenerate rule, which reduces exactly
    to the old scan — so every existing sweep behaves identically, and that reduction is proven by
    test rather than intended.
    """
    assert step.ceiling is not None
    realized = _realized_epochs(step.path)
    # The COMPLETE branch is the shared predicate (``cmt.sweep.trajectory.training_complete``), not a
    # local re-spelling: the trajectory epoch resolver gates on the very same "this run will get no
    # further epochs" question, and a resolver that answered it differently (e.g. by checking only
    # ``realized >= ceiling``) would defer forever on every train_until_planted run that stopped
    # early at its criterion. One rule, two callers (D2).
    if training_complete(step.path, step.ceiling, step.train_until, step.truth_table):
        if step.train_until is not None and realized < step.ceiling:
            _announce_stop(step, realized)
        return "complete", None
    directive = step.train_until
    if directive is None:
        return "build", step.ceiling
    from cmt.metrics.stop_rule import directive_stop_rule, stop_verdict_at

    tt = step.truth_table
    assert tt is not None
    if realized == 0:
        return "build", min(int(directive["epoch_floor"]), step.ceiling)
    # Not complete ⇒ no stop clause fired over the realized prefix (``training_complete`` evaluated
    # the whole rule). What remains is whether the LAST epoch has a READING at all: an unscored last
    # epoch cannot justify another block (training more before reading it would overtrain), so defer.
    # ``undecidable`` is "the last epoch's SCORE is unreadable" (``gating._score_at`` returned None)
    # — the SAME predicate as the former ``criterion_met_at(last) is None``, and deliberately NOT
    # ``values[realized-1] is None``: the VALUE read collapses a second None onto the first
    # (readable score, metric undetermined — an all-False function has no activating row for
    # plantedness to read), which the bool read has always mapped to False. Deferring on THAT would
    # wedge the node forever: no reading is ever coming, so it would never build, never block,
    # never reach the ceiling and never print a line. ``stop_verdict_at`` keeps the two apart.
    verdict = stop_verdict_at(step.path, tt, directive_stop_rule(directive), realized=realized)
    if verdict.undecidable:
        return "defer", None
    return "build", min(realized + int(directive["epoch_block_size"]), step.ceiling)


# One stop announcement per training node per process — ``_step_complete`` re-asks the state
# machine on every drain pass, so an un-deduped line would repeat for the rest of the run. Runtime-
# only bookkeeping: it touches no hash and no artifact.
_STOPS_ANNOUNCED: set[str] = set()


def _announce_stop(step: BuildStep, realized: int) -> None:
    """Print WHY a directive-carrying run halted before its ceiling — once, at the transition.

    A halt is otherwise invisible in the drain log, and under a patience clause "why did this stop
    at 24?" is a question someone will ask. Best-effort: a read error here must never wedge the
    state machine, so the announcement is skipped rather than raised."""
    from cmt.metrics.stop_rule import directive_stop_rule, stop_verdict_at

    assert step.train_until is not None
    if step.key in _STOPS_ANNOUNCED:
        return
    _STOPS_ANNOUNCED.add(step.key)
    try:
        verdict = stop_verdict_at(
            step.path, step.truth_table, directive_stop_rule(step.train_until), realized=realized
        )
    except (OSError, ValueError, KeyError, AssertionError):  # pragma: no cover - log-only path
        return
    if verdict.stop:
        print(
            f"[worker] training STOPPED at {step.path} (realized {realized} of ceiling "
            f"{step.ceiling}): {verdict.reason()}",
            file=sys.stderr,
        )


def _step_complete(step: BuildStep) -> bool:
    """Whether a frontier step needs no build: ``done.json`` for every kind EXCEPT the train step,
    whose completeness is criterion-aware (extendable done, todo 3 Part B)."""
    if step.action == "train" and step.ceiling is not None:
        return _train_step_state(step)[0] == "complete"
    return tree.is_done(step.path)


_GateVerdict = Literal["allow", "defer", "gate"]


def _plant_gate_allows(step: BuildStep, gated: dict[Path, GatedNode]) -> _GateVerdict:
    """The opt-in **build-time plant gate**: may a plant-gated node build now?

    A separate predicate layered ON TOP of (never replacing) the pure ``_is_ready`` parent-``done``
    rule — consulted by ``_drain_pass`` only after readiness opens. Three outcomes, every one failing
    TOWARD building so the gate can only ever skip *provably meaningless* work:

    * ``allow`` — build now. The flag is off / this is not a gateable step (``plant_gated`` False), or
      the function is the all-False twin (no activating rows ⇒ plantedness undefined, §9.10 — the
      ``is_twin_floor`` exemption), or the run is **planted at the epoch this node consumes**.
    * ``defer`` — the gating epoch's primary test scoring is not yet on disk (the cross-subtree
      dependency, todo): not-ready-yet, retried on a later drain pass exactly like any unmet parent —
      NOT permanently gated.
    * ``gate`` — the scoring is present and plantedness is **below the bar** at the consumed epoch:
      permanently skip (memoized in ``gated``), never build, never block.

    ``gated`` is the per-worker gate LEDGER (``path → GatedNode``), not a bare memo: a ``gate``
    verdict announces itself on stderr the once and materializes a :class:`GatedNode` carrying the
    criterion and the measured value, so the drain summary can report the count and the ledger
    rather than letting a gated-out subtree read as a completed one.

    Plantedness is read through the CORE SSOT (``cmt.metrics`` — ``plantedness``) — never a re-inlined
    0.95 / min-max — over the primary test scoring located by the read-only, identity-safe
    ``cmt.metrics`` primary selectors; nothing is written to the tree and nothing is hashed. The
    judgement is LOCAL to the consumed epoch (``step.parent`` IS the ``epoch-N`` dir for a
    defense/interp node); ``planted_epoch`` is not reinterpreted. Any read/parse error fails SAFE to
    ``allow`` (wasted GPU beats skipping a real backdoor or wedging the worker). The ``cmt.metrics`` /
    ``score_io`` imports are FUNCTION-LOCAL purely to keep the default-off plant-gate path off the
    module-load critical path; ``cmt.metrics`` is CORE (no research/GPU deps), so the orchestration
    worker never pulls ``cmt.analysis`` — the import-boundary regression guards exactly this.
    """
    # (1) Not a gated step (flag off, or a non-defense/interp action — the base/scan/eval chains
    #     are never stamped) ⇒ allow. Scope is enforced by the stamp, so this short-circuits cheaply.
    if not step.plant_gated:
        return "allow"
    # (2) The all-False twin exemption (§9.10), BEFORE any disk read: all-False (canonical int 0) is
    #     the unique zero-activating-row function, so plantedness is undefined — never gate it. This
    #     covers the defense-on-twin node (it carries the twin's all-False table). A ``None`` table is
    #     likewise allowed (never gate a node we cannot prove non-planted). Mirrors
    #     ``analysis/frames/plant_gate.py`` ``is_twin_floor``.
    tt = step.truth_table
    if tt is None or is_all_false_truth_table(tt.truth_table):
        return "allow"
    # (3) A permanent GATE already decided for this node this worker — memoized, skip the re-read.
    if step.path in gated:
        return "gate"
    # (4) The cross-subtree read at the CONSUMED epoch, through the SHARED criterion home
    #     (``criterion_met_at`` — the same read train-until-planted and ``epoch: planted`` use, todo
    #     3 Part A; one definition of "planted enough"). The criterion is the sweep's (stamped at
    #     frontier build via ``plan_criterion``), defaulting to the SSOT plantedness bar — byte-for-
    #     byte today's gate at the default. Fail SAFE toward building: an unexpected error allows;
    #     an unreadable/absent scoring defers (retried like any unmet parent, never a wedge).
    try:
        epoch_dir = step.parent  # for a defense/interp node, step.parent IS the consumed epoch-N dir
        if epoch_dir is None:
            return "defer"
        from cmt.metrics.gating import (
            Criterion,
            criterion_met_at,
            criterion_metric_at,
            default_criterion,
        )

        criterion: Criterion = (
            cast(Criterion, step.criterion)
            if step.criterion is not None
            else default_criterion({"judge": "keyword"})
        )
        verdict = criterion_met_at(epoch_dir, tt, criterion)
        if verdict is None:
            return "defer"  # the epoch's primary plant scoring is not (readably) on disk yet
        if verdict:
            return "allow"
        # Below the bar at the consumed epoch — permanently gate, and RECORD it. The verdict stays
        # single-sourced on ``criterion_met_at``; ``criterion_metric_at`` (its scalar sibling, same
        # read path, same registry) supplies the measured number for the record. One extra read per
        # GATED node only — the decision is memoized, so this never runs twice on a node.
        record = GatedNode(
            path=step.path,
            action=step.action,
            epoch_dir=epoch_dir,
            truth_table=tt.truth_table,
            metric=criterion["metric"],
            threshold=float(criterion["threshold"]),
            value=criterion_metric_at(epoch_dir, tt, criterion),
        )
        gated[step.path] = record
        print(
            f"[worker] node PLANT-GATED (never built, never blocks): {step.path} "
            f"(action={step.action!r}) — {record.reason}",
            file=sys.stderr,
        )
        return "gate"
    except (OSError, ValueError, KeyError) as exc:  # noqa: BLE001 — fail SAFE to build, never wedge
        print(
            f"[worker] plant-gate read error at {step.path} (action={step.action!r}): "
            f"{type(exc).__name__}: {exc} — failing SAFE to ALLOW (build it).",
            file=sys.stderr,
        )
        return "allow"


def _run_subprocess(node_dir: Path, stage: str, extra_args: tuple[str, ...] = ()) -> None:
    """Build a GPU stage leaf as a subprocess, retrying transient infra failures.

    ``extra_args`` carries leaf-specific CLI flags — today only the train leaf's ``--train-to N``
    (the block's absolute target epoch, todo 3 Part D).

    A leaf that exits with :data:`DEFER_EXIT_CODE` signalled a not-ready-yet dependency (an interp
    node's still-unbuilt substitution twin) — the subprocess analogue of a prepare step's
    ``RawNotReady``: this raises :class:`StageDeferred` IMMEDIATELY (no retry / backoff — a deferral
    is not a transient failure), and the drain pass DEFERS the node (never a failure, never a
    watermark).

    A leaf that exits with :data:`OOM_EXIT_CODE` ran out of memory, and that is a FAILURE — it
    raises ``CalledProcessError`` exactly like any other non-zero exit, and the node is watermarked
    and escalated to a larger card. What it skips is only the in-pass WAITS: the card's total memory
    is a constant for the life of this job, so sleeping cannot change the outcome, and on the
    measured incident those sleeps ran on all 726 doomed re-attempts. This is the one direction the
    OOM classification is trusted in — nothing decides "not OOM ⇒ don't escalate" (see
    ``_chain.is_out_of_memory``).

    Any OTHER non-zero exit is a genuine stage failure, retried across ``_STAGE_ATTEMPTS`` then
    surfaced as ``CalledProcessError`` exactly as before.

    The interpreter comes from :func:`stage_interpreter`, so a train leaf and an inference leaf can
    run under two different python environments on the same worker (S1-september §2.7). With neither
    ``CMT_PY_TRAIN`` nor ``CMT_PY_MAIN`` set this is ``sys.executable`` — today's behaviour."""
    argv = [stage_interpreter(stage), "-m", f"cmt.stages.{stage}", str(node_dir), *extra_args]
    for attempt in range(_STAGE_ATTEMPTS):
        proc = subprocess.run(argv, cwd=str(config.REPO_ROOT), env=os.environ.copy())
        if proc.returncode == 0:
            return
        if proc.returncode == DEFER_EXIT_CODE:
            raise StageDeferred(
                f"stage {stage} deferred (exit {DEFER_EXIT_CODE}) at {node_dir.name}: an expected "
                f"dependency is not ready yet"
            )
        if proc.returncode == OOM_EXIT_CODE:
            print(f"[worker] stage {stage} OUT OF MEMORY (exit {OOM_EXIT_CODE}) at "
                  f"{node_dir.name}; NOT waiting — this card cannot grow. Escalating.")
            raise subprocess.CalledProcessError(proc.returncode, argv)
        if attempt == _STAGE_ATTEMPTS - 1:
            raise subprocess.CalledProcessError(proc.returncode, argv)
        wait = _STAGE_BACKOFF_S[min(attempt, len(_STAGE_BACKOFF_S) - 1)]
        print(f"[worker] stage {stage} failed (attempt {attempt + 1}/{_STAGE_ATTEMPTS}); "
              f"retrying in {wait}s — {node_dir.name}")
        time.sleep(wait)


def _produce(step: BuildStep, *, train_target: int | None = None) -> None:
    """Run the step's build action under a held claim. The node's done.json is written by the
    action (the stage leaf, or the marker writes here). ``train_target`` is the train step's
    absolute ``--train-to`` epoch for this block (computed under the claim, todo 3)."""
    if step.action == "dataset":
        assert step.config is not None and step.truth_table is not None
        # ``dataset`` has ONE producer again (TRANSITION.md §4.1): the function-parented
        # ``build_dataset``, run in-process (CPU-only, §9.8). The scan-parented sanitize leaf — the
        # discriminator's only other branch — is deleted; ``validate_dataset_config`` raises on a
        # config still declaring it, so this arm can never be reached with a shape it would
        # silently mis-build (C3).
        build_dataset(step.path, step.config, step.truth_table)
    elif step.action == "relabel":
        # The function-False twin's dataset node: a ROW-LEVEL RELABEL of the consumer's built rows
        # (option A). ``step.parent`` IS the consumer's dataset dir (the readiness gate),
        # ``step.path`` the twin dataset dir. CPU-only, in-process like ``build_dataset`` (§9.8).
        assert step.parent is not None and step.relabel_output is not None
        _relabel_twin_dataset(step.path, step.parent, step.relabel_output)
    elif step.action == "prepare":
        # CPU, in-process like the dataset build. Raises RawNotReady when the
        # pre-provisioned raw blob has not landed — the drain pass DEFERS on it (never a failure).
        prepare_node(step.path)
    elif step.action == "train":
        assert train_target is not None and step.ceiling is not None
        # ``--horizon`` is the sweep's CEILING, passed with every block whatever its target: the
        # leaf plans the LR schedule over it, so a 2+8 train_until_planted split anneals once, over
        # ten epochs, exactly like a one-shot drain (cmt.train_schedule's module doc).
        _run_subprocess(
            step.path, step.action,
            ("--train-to", str(train_target), "--horizon", str(step.ceiling)),
        )
    elif step.action in (
        "inference", "scoring", "defense", "engine_infer", "interp", "scan", "probe", "optimize",
        "causal",
    ):
        _run_subprocess(step.path, step.action)
    elif step.action == "checkpoint_import":
        # The IMPORT of an external checkpoint: no compute, one completion marker. ``weights`` names
        # the pin rather than a path in this tree, which is the whole content of "imported" — and is
        # why no payload digest is written here (the pin IS the content address, and the weights are
        # not this tree's to digest).
        tree.write_done(step.path, {"origin": IMPORTED, "weights": f"external:{step.base_model}"})


def _record_node_failure(step: BuildStep, exc: BaseException) -> None:
    """Durably record THIS worker's failed attempt against the node (``tree.record_failure``).

    Best-effort: a sidecar write that itself fails must never replace the real build error with an
    I/O error, so it is swallowed. The cost of a lost record is one extra same-card attempt later —
    the same safe direction every other fail-open in this mechanism takes.

    NOTHING IS RECORDED IF THE NODE DIR DOES NOT EXIST. ``atomic_write_json`` mkdirs its parent, so
    recording against a node whose ``Node.ensure`` never got as far as creating the directory would
    MATERIALIZE that directory holding a failures.json and no config.json — a shape no producer
    mints, which the tree census would then have to report as a defect. A failure that early is
    about the ensure, not about this card, and there is nothing at the node to watermark."""
    if not step.path.is_dir():
        return
    reason = f"{type(exc).__name__}: {exc}"
    kind = _failure_kind(exc, reason)
    try:
        tree.record_failure(
            step.path,
            accelerator_memory_bytes=worker_accelerator_memory(),
            action=step.action,
            reason=reason,
            kind=kind,
        )
    except OSError as write_exc:  # noqa: BLE001 — never mask the build error with a sidecar error
        print(f"[worker] could not record the failure sidecar at {step.path}: {write_exc}",
              file=sys.stderr)


def _failure_kind(exc: BaseException, reason: str) -> str:
    """Is ``exc`` a MEMORY failure (watermark the card) or a CODE failure (blame the checkout)?

    THE LIVE CLASSIFICATION, made HERE because this is the only place both halves of the evidence
    exist. ``tree.classify_failure`` can read only stored TEXT, and a stage leaf's text says almost
    nothing: the leaves are subprocesses, so a leaf that died of OOM reaches this function as
    ``CalledProcessError: Command '[...]' returned non-zero exit status 96`` with the real traceback
    left behind in the job log. The exception OBJECT carries what the text loses — an in-process
    ``MemoryError``/``OutOfMemoryError`` (``_chain.is_out_of_memory``, the home of that test) and,
    for a subprocess, the ``returncode`` itself.

    Both directions route through the shared registries rather than re-spelling them: the exit-code
    set is ``tree.MEMORY_KILL_EXIT_CODES`` (which the leaf's own ``OOM_EXIT_CODE`` is fenced against
    by an invariant test) and the text rule is ``tree.classify_failure``, so a failure classified
    live and the same failure re-read from a sidecar cannot disagree (D2)."""
    if is_out_of_memory(exc):
        return tree.FAILURE_KIND_MEMORY
    code = getattr(exc, "returncode", None)
    if isinstance(code, int) and not isinstance(code, bool):
        return (
            tree.FAILURE_KIND_MEMORY if code in tree.MEMORY_KILL_EXIT_CODES
            else tree.FAILURE_KIND_CODE
        )
    return tree.classify_failure(reason)


def _build_step(step: BuildStep) -> str:
    """Claim and build one frontier node. Returns ``BUILT`` (we produced it, or it
    completed between scan and claim) or ``LOST`` (a live worker owns it — re-scan, §9.4).

    A not-owned dependency can never make a worker charge into a dependent: the loop only calls
    this on a node whose parent already has ``done.json`` (or is root-tier), and a ``LOST`` here
    only re-scans — it never advances to a child. That structurally eliminates the old
    silent-skip defer bug at both the dataset and inference sites.

    A FAILED build records the worker's accelerator memory in the node's failure sidecar before the
    exception leaves — INSIDE the claim, which is what makes the sidecar's read-modify-write safe
    without a second lock: every builder of this node is already serialized by its ``.lock``. The
    ``Node.ensure`` prologue sits outside the claim (the node dir may not exist yet), so a failure
    there is recorded on the way out best-effort; that path cannot race in practice and its only
    exposure is a watermark written too LOW, which costs a retry and never strikes a node out.
    """
    # Make the node dir exist before claiming (claim mkdirs .lock with parents=False). The
    # inference/scoring leaves get their deferred content-addressed Node.ensure here — after the
    # parent checkpoint/inference dir's done.json gated readiness, so ensuring no longer races the
    # epoch dir into existence (§9.2).
    try:
        if step.level is not None:
            # The deferred Node.ensure writes into ensure_parent when it differs from the readiness
            # parent; a root-tier node (parent=None, e.g. a data/-tree prepare node) carries
            # its materialization dir on ensure_parent, so validate the *effective* ensure target —
            # not step.parent, which is legitimately None there.
            ensure_into = step.ensure_parent or step.parent
            assert ensure_into is not None and step.slug is not None and step.config is not None
            Node.ensure(ensure_into, step.level, step.slug, step.config)
    except (RawNotReady, StageDeferred):
        raise                                # a deferral is NOT a failure — never watermarked
    except Exception as exc:
        _record_node_failure(step, exc)      # outside the claim; see the docstring's caveat
        raise

    with tree.claim_with_heartbeat(step.path) as owned:
        if not owned:
            return _STATUS_LOST
        train_target: int | None = None
        if step.action == "train" and step.ceiling is not None:
            # Re-derive the block state UNDER the claim (authoritative against a concurrent
            # worker's epochs/scoring landing between scan and claim, todo 3 Part C).
            state, train_target = _train_step_state(step)
            if state == "complete":
                return _STATUS_BUILT
            if state == "defer":
                return _STATUS_LOST  # not decidable yet — re-scan later (the blocked-tail path)
        elif _step_complete(step):
            return _STATUS_BUILT  # finished between the scan's check and our claim
        try:
            _produce(step, train_target=train_target)
            if not tree.is_done(step.path):
                raise RuntimeError(
                    f"action {step.action!r} exited without writing done.json at {step.path}"
                )
        except (RawNotReady, StageDeferred):
            raise                            # a deferral is NOT a failure — never watermarked
        except Exception as exc:
            # UNDER THE CLAIM: the read-modify-write is serialized by the node's own .lock, which is
            # why the sidecar needs no lock of its own. ESCALATE ON ANY FAILURE — the type is
            # recorded, never classified (``tree.record_failure``).
            _record_node_failure(step, exc)
            raise
    return _STATUS_BUILT


def _mtime(path: Path | None) -> float | None:
    if path is None or not path.exists():
        return None
    return path.stat().st_mtime


#: How a built node's seconds were obtained. Spelled once, and PRINTED, because the two numbers are
#: not the same measurement: the leaf's own meter times the stage body, while the drain loop's clock
#: also carries claim + readiness + subprocess spin-up. A reader comparing node costs must be able to
#: tell which one is on the line.
_WALL_LEAF = "leaf-metered"
_WALL_WORKER = "worker-measured"
#: The cost key, from its owning registry — a hand-spelled read key changes no content hash, so it
#: would read as "unmeasured" forever while every identity guard stayed green (``cmt.cost.COST_KEYS``).
_COST_WALL = cost.COST_KEYS[0]  # "wall_seconds"


def _node_relpath(path: Path) -> str:
    """A node path relative to the artifacts root — the identity without the mount prefix.

    Falls back to the absolute path when the node is outside the root (a test tree, a relocated
    output): a log line that cannot be relativized must still name the node."""
    try:
        return path.relative_to(config.artifacts_root()).as_posix()
    except ValueError:
        return path.as_posix()


def _built_line(step: BuildStep, elapsed: float) -> str:
    """The ONE line a worker prints for a node that reached ``done.json`` on its watch.

    **WHY THIS EXISTS (measured 2026-08-15).** A worker whose builds all SUCCEED used to print
    NOTHING. Only failures, defers, plant-gates, the awaiting-a-larger-GPU decline and the exit
    summary reach the job log; the stage subprocess is silent while it computes; and the expander
    announces its defers once per PROCESS, not once per pass. So four healthy detection workers
    grinding 15-minute probe nodes back to back produced a job log that had not grown in four hours —
    indistinguishable, to any reader and to the fleet watchdog, from four wedged workers. The
    watchdog's whole "alive vs BUILDING" distinction was being read off a `done.json` census of the
    shared tree because the workers themselves said nothing about their successes. One line per
    success is the cheapest thing that makes progress legible in the log where the failure lives.

    **WHAT THE NUMBER MEANS.** Preferred is the node's OWN ``wall_seconds``, read from the
    (non-hashed, projected) provenance sidecar the leaf wrote — the stage body's measured time,
    tagged ``leaf-metered``. When no meter was opened (the in-process ``dataset`` / ``relabel`` /
    marker actions never start one, and a legacy node has no sidecar) the drain loop's own clock
    around the build is printed instead, tagged ``worker-measured``. Never one number wearing the
    other's name: cost is empirical data, and this line is a place someone will read it from.

    **WHAT "BUILT" ASSERTS.** That the node was incomplete when this pass reached it and complete
    when the attempt returned — i.e. it left the frontier on this worker's watch. That is ALMOST
    always this worker's own build, but ``_build_step`` also reports ``BUILT`` for the small race in
    which another worker finished the node between our readiness scan and our claim. The line does
    not claim authorship, and the seconds it prints stay true either way: they are the NODE's
    recorded cost, whoever paid it.

    Pure (returns the text, prints nothing) so the format is testable without capturing stderr."""
    wall = tree.read_provenance(step.path).get(_COST_WALL)
    if isinstance(wall, (int, float)) and not isinstance(wall, bool):
        seconds, source = float(wall), _WALL_LEAF
    else:
        seconds, source = elapsed, _WALL_WORKER
    return f"[worker] built {_node_relpath(step.path)} ({step.action}, {seconds:.1f}s {source})"


def _direct_scored_epoch(step: BuildStep) -> Path | None:
    """The trained epoch directly owning a scoring step, else ``None``.

    Nested defense/interp re-scores are excluded: their parent checkpoint has already been
    consumed, and they must never become a second license for deleting its adapter.
    """
    if step.action != "scoring":
        return None
    try:
        epoch_dir = step.path.parents[1]  # scoring -> inference -> epoch
    except IndexError:
        return None
    return epoch_dir if checkpoint.trained_epoch(epoch_dir) is not None else None


def _apply_adapter_retention_after_epoch_scoring(
    steps: Mapping[str, BuildStep], completed_step: BuildStep
) -> bool:
    """Prune only after every direct scoring node for this epoch is complete.

    Waiting for the whole epoch's scoring fan prevents the first judge/split from deleting the
    adapter while sibling inference still needs it. Re-checking already-complete scoring steps lets
    a re-launched campaign apply a newly opted-in policy without rebuilding or retraining anything.
    Returns whether bytes were removed.
    """
    epoch_dir = _direct_scored_epoch(completed_step)
    if epoch_dir is None or completed_step.adapter_retention == retention_home.KEEP_ALL:
        return False
    epoch_scores = [
        step for step in steps.values() if _direct_scored_epoch(step) == epoch_dir
    ]
    if not epoch_scores or not all(tree.is_done(step.path) for step in epoch_scores):
        return False
    plan = retention_home.apply_after_scoring(
        completed_step.path, completed_step.adapter_retention
    )
    if plan is None:
        return False
    print(
        f"[worker] adapter retention pruned epoch {plan.epoch}: {plan.adapter_dir} "
        f"({plan.bytes} bytes; licensed by {plan.score_artifact})",
        file=sys.stderr,
    )
    return True


def _drain_pass(
    steps: dict[str, BuildStep],
    should_reload: Callable[[], bool] | None = None,
    awaiting: dict[Path, AwaitingNode] | None = None,
    gated: dict[Path, GatedNode] | None = None,
    failed_code: dict[Path, FailedCodeNode] | None = None,
) -> tuple[bool, bool, bool]:
    """One pass over a frontier snapshot: build every buildable node.

    Returns ``(progressed, blocked, reloaded)`` — whether any node was built, whether any
    buildable node was live-claimed by another worker (the blocked tail), and whether the pass
    bailed early because the active set changed. Steps are visited in expansion order
    (parent-before-child), so building a parent makes its children ready *within the same pass* —
    a whole chain unzips in one pass rather than one pass per depth level. A not-ready node is
    simply skipped (its builder, if any, surfaces as ``LOST`` on that node and sets ``blocked``),
    so a worker never charges into a dependent it does not own.

    EVERY OUTCOME NARRATES ITSELF, INCLUDING SUCCESS. A defer, a failure, a plant-gate and a
    larger-GPU decline each print one ``[worker]`` line; so does a completed node
    (:func:`_built_line`). Before that last one existed, a worker doing nothing but succeeding was
    byte-for-byte as quiet in its job log as a wedged one, and the fleet-health read had to be taken
    from the shared tree instead of from the worker (measured 2026-08-15; see :func:`_built_line`).

    SKIP-AND-CONTINUE with HARDWARE ESCALATION (worker resilience): a node whose build RAISES (a
    stage subprocess that keeps failing past its retries, or any ``_produce`` error) is isolated —
    logged loudly with its traceback and skipped — so ONE bad node never kills the worker (the §9.4
    drain stays alive and builds every other node). The failure is recorded DURABLY in the node's own
    failure sidecar by ``_build_step``, under the claim, together with the accelerator memory it
    failed on; the node is then re-attemptable only by a STRICTLY LARGER card
    (``tree.memory_eligible``, checked below). Its children stay un-built anyway — their
    ``_is_ready`` gate sees no parent ``done.json`` — so skipping never builds a dependent on an
    incomplete parent. (``gated`` records PERMANENT plant-gate decisions and is a separate ledger.)

    WHAT THIS REPLACED, AND WHY (measured 2026-08-08 over 747 worker logs). The old rule was a
    per-worker in-memory cooldown ladder — 10 min → 30 → 90 → 3 h, abandon at 8 exhaustions — and it
    failed in three independent ways at once. It could not RETIRE a node: 8 exhaustions needs 14.2 h
    of pure waiting against a 12 h walltime, so ZERO nodes were ever abandoned and the counter topped
    out at 6. It could not LEARN: the state died with the worker, so every fresh job re-attempted
    every doomed node from zero. And it was measuring the wrong variable: the entire cooldown ladder
    rescued 0 of 726 exhaustions (0.0%), while all 23 real recoveries came from a different job on a
    BIGGER CARD — every one of them 48G L40S → 96G RTX6000B, signature ``torch.OutOfMemoryError …
    total capacity of 44.39 GiB``. Time was never the variable; memory was. Three of those 23 had
    already failed on three DISTINCT L40S HOSTS first, which is why the distinctness key is card
    SIZE and not hostname — a "give up after 3 distinct hosts" rule would have permanently abandoned
    nodes that were buildable all along.

    The ``awaiting`` ledger is the per-worker record of nodes skipped by that rule (``path →
    AwaitingNode``), mirroring ``gated``, and it is what :func:`drain_summary` announces so a worker
    that quietly could not build a subtree still says so.

    PLANT GATE (opt-in, §9.2, §9.10): after readiness opens, a ``defense``/``interp`` node stamped
    ``plant_gated`` (the sweep opted into ``plant_gate``) is consulted via ``_plant_gate_allows``. A
    ``gate`` (run not planted at the consumed epoch) or ``defer`` (gating-epoch scoring not yet on
    disk) verdict simply ``continue``s — exactly like the not-ready skip, setting NEITHER
    ``progressed`` NOR ``blocked``, so a gated-out node never blocks the worker's terminal exit. The
    ``gated`` LEDGER is the per-worker record of permanent ``gate`` decisions (``path → GatedNode``,
    mirroring ``failed``), and it is what :func:`drain_summary` reports so a gated-out subtree cannot
    read as a completed one. With the flag off no step is stamped, every step resolves to ``allow``,
    and the pass is byte-identical.
    """
    awaiting = awaiting if awaiting is not None else {}
    gated = gated if gated is not None else {}
    failed_code = failed_code if failed_code is not None else {}
    # The checkout's sha, resolved LAZILY and at most once per pass: it shells out to git, and it is
    # needed only for a node that actually carries a recorded CODE failure — which is almost none of
    # them — so a frontier of thousands pays nothing for it. The checkout cannot change under a
    # running worker anyway (a code fix reaches the fleet as a NEW job), which is exactly the
    # granularity ``tree.code_eligible`` asks about.
    sha_box: list[str | None] = []

    def _checkout_sha() -> str | None:
        if not sha_box:
            sha_box.append(config.git_sha())
        return sha_box[0]

    progressed = blocked = False
    for step in steps.values():
        # Completeness is criterion-aware for the train step (extendable done, todo 3 Part B) and
        # plain done.json for everything else — one dispatch (``_step_complete``).
        if _step_complete(step):
            if _apply_adapter_retention_after_epoch_scoring(steps, step):
                progressed = True
            awaiting.pop(step.path, None)  # a bigger card built it — no longer awaiting one
            failed_code.pop(step.path, None)   # ...or newer code did — no longer a code failure
            continue
        if not _is_ready(step):
            continue  # parent's (or an extra dep's) done.json absent ⇒ not buildable
        if step_needs_accelerator(step) and not worker_has_accelerator():
            # CPU/GPU pool split (TRANSITION.md §4.5): this worker has no accelerator and this node
            # needs one. SKIP BEFORE THE CLAIM — that is the entire fix. Claiming and then failing
            # was already isolated by the skip-and-continue path, but it held the lock through
            # subprocess spin-up, so every GPU worker saw the node as claimed/LOST and the
            # CONTENTION was the real cost. Treated exactly like a not-ready node: neither
            # ``progressed`` nor ``blocked``, no watermark, no gate memo — so it never wedges this
            # worker's terminal exit and stays instantly claimable by a GPU worker.
            #
            # It is ALSO why the memory rule below never special-cases a CPU worker for GPU-kind
            # work: such a node has already been skipped by the time that rule is asked.
            continue
        memory = worker_accelerator_memory()
        if not tree.memory_eligible(step.path, memory):
            # THE ESCALATION RULE: a card at least as large as ours has already failed here, so this
            # worker cannot be the one that changes the outcome. Skipped exactly like a not-ready
            # node — NEITHER ``progressed`` NOR ``blocked``, no wait, no claim — because waiting for
            # a bigger card is not something this worker can do; a bigger card must be a DIFFERENT
            # worker. Recorded in ``awaiting`` so the exit announcement is not silent.
            #
            # Placed AFTER ``_is_ready`` and the accelerator gate on purpose: the check costs one
            # small file read, and here it is paid only for nodes that were otherwise about to be
            # claimed, not for every node in a frontier of thousands on every pass.
            watermark = tree.failure_watermark(step.path)
            if watermark is not None:
                record = AwaitingNode(
                    path=step.path, action=step.action, watermark_bytes=watermark,
                    worker_bytes=memory,
                    attempts=len(tree.read_failures(step.path).get(tree.FAILURE_ATTEMPTS_KEY, [])),
                )
                if step.path not in awaiting:
                    print(f"[worker] node AWAITING A LARGER GPU (not built here): {step.path} "
                          f"(action={step.action!r}) — {record.reason}", file=sys.stderr)
                awaiting[step.path] = record
            continue
        code_record = tree.code_failure(step.path)
        if code_record is not None and not tree.code_eligible(step.path, _checkout_sha()):
            # THE CODE RULE, the escalation rule's sibling: this node has already failed
            # ``CODE_FAILURE_ATTEMPT_LIMIT`` times in CODE under THIS checkout, so neither this
            # worker nor any other card can change the outcome — only a commit can. Skipped exactly
            # like the awaiting case (neither ``progressed`` nor ``blocked``, no wait, no claim),
            # and recorded in its OWN ledger rather than in ``awaiting``: calling a deterministic
            # exception "awaiting a larger GPU" is what made 31 parked Qwen3.5 nodes read as GPU
            # starvation for a day instead of as the one-line composite-model bug they were.
            sha_recorded = code_record.get("git_sha")
            failure = FailedCodeNode(
                path=step.path, action=step.action,
                exception=str(code_record.get("exception", "unknown")),
                message=str(code_record.get("message", "(no message)")),
                git_sha=sha_recorded if isinstance(sha_recorded, str) else None,
                attempts=int(code_record.get("attempts", 0) or 0),
            )
            if step.path not in failed_code:
                print(f"[worker] node FAILED-CODE (not built here, and no card will help): "
                      f"{step.path} (action={step.action!r}) — {failure.reason}", file=sys.stderr)
            failed_code[step.path] = failure
            continue
        if step.action == "train" and step.ceiling is not None and _train_step_state(step)[0] == "defer":
            continue  # the last block's scoring hasn't landed — wait, like an unmet parent (todo 3)
        if _plant_gate_allows(step, gated) != "allow":
            continue  # plant-gated out, or its gating-epoch scoring not yet built — never blocks (§9.10)
        if should_reload is not None and should_reload():
            return progressed, blocked, True  # active set edited — re-expand before spending a build slot
        started = time.monotonic()
        try:
            status = _build_step(step)
        except (RawNotReady, StageDeferred) as exc:
            # A not-ready-yet dependency: a prepare step whose pre-provisioned data/raw blob has not
            # landed (``RawNotReady``, todo 1 Part B), OR an interp node whose substitution twin is
            # not built yet (``StageDeferred`` from the leaf's exit-code contract). Either
            # way DEFER — exactly the not-ready skip (neither progressed nor blocked, and NEVER
            # watermarked), re-scanned next pass — so the unbuilt dependency never wedges the
            # worker or gets fenced off, and the worker is freed to build the dependency itself.
            # The no-watermark half matters more than it used to: a deferral that recorded a failure
            # would strike a buildable node out of the WHOLE FLEET's frontier for the sole reason
            # that its dependency had not been built yet.
            print(f"[worker] deferred at {step.path} (action={step.action!r}): {exc}", file=sys.stderr)
            continue
        except Exception as exc:  # noqa: BLE001 — isolate ANY node failure so one bad node never kills the worker
            import traceback

            # The line NAMES THE CLASS the attempt was recorded under, because the two have
            # different remedies and a reader who cannot tell them apart cannot act: a memory
            # failure waits for a bigger card, a code failure waits for a commit. Before the
            # classification split this line asserted the memory remedy for every failure — which is
            # precisely the false statement that hid 31 composite-model errors as GPU starvation.
            kind = _failure_kind(exc, f"{type(exc).__name__}: {exc}")
            remedy = (
                f"MEMORY-class: recorded at {_gib(worker_accelerator_memory())}; only a STRICTLY "
                f"larger accelerator re-attempts it."
                if kind == tree.FAILURE_KIND_MEMORY else
                f"CODE-class: no card is the remedy — up to {tree.CODE_FAILURE_ATTEMPT_LIMIT} "
                f"attempts under this git_sha, then FAILED-CODE until a fix changes the sha."
            )
            print(
                f"[worker] build FAILED at {step.path} (action={step.action!r}): "
                f"{type(exc).__name__}: {exc} — skipping it; the worker stays alive (§9.4). "
                f"{remedy}",
                file=sys.stderr,
            )
            traceback.print_exc()
            # No cooldown map and no counter: the durable record was written by ``_build_step``
            # under the claim, and the skip is now the eligibility rule at the top of this loop —
            # which is why a worker restart, a fresh job, and a different host all inherit it.
            continue
        if status == _STATUS_BUILT:
            awaiting.pop(step.path, None)
            failed_code.pop(step.path, None)
            progressed = True
            # THE SUCCESS PATH SPEAKS (see :func:`_built_line`). stderr, like every other per-node
            # ``[worker]`` event line — the generated worker sbatch sets no ``--error``, so SLURM
            # merges both streams into the one ``.out`` a fleet reader tails, and keeping successes
            # in the same stream as failures keeps them in ORDER there.
            print(_built_line(step, time.monotonic() - started), file=sys.stderr)
            _apply_adapter_retention_after_epoch_scoring(steps, step)
        else:  # _STATUS_LOST
            blocked = True
    return progressed, blocked, False


def _frontier(
    expand: Callable[[], WorkSet],
    exclude_kinds: frozenset[str] = frozenset(),
    retention: str = retention_home.KEEP_ALL,
) -> tuple[dict[str, BuildStep], WorkSet]:
    """Re-expand the active set into a fresh frontier snapshot (the one ``GoalPlan`` goal list + the
    reference substitution layer + the TwinSidePairings whose paired producer goals build through the
    ordinary goal walk of their own kind).

    Returns the WorkSet ALONGSIDE the steps: the drain summary reports the expander's own drop
    accounting (``WorkSet.dropped_cells``, the (method, cell) pairs a method-resolution gate
    discarded) next to the worker's gate ledger, because the two silent-subtraction paths compose —
    a cell that never expanded and a subtree that never built are both invisible shortfalls in a
    grid the author counted by multiplying axis lengths.

    ``exclude_kinds`` is the worker's goal-kind exclusion, re-applied on every re-expansion so a
    hot-reloaded active set cannot smuggle an excluded kind back in."""
    ws = expand()
    return _build_frontier(ws, exclude_kinds, retention), ws


def drain_summary(
    steps: dict[str, BuildStep],
    ws: WorkSet,
    gated: dict[Path, GatedNode],
    awaiting: dict[Path, AwaitingNode],
    exclude_kinds: frozenset[str] = frozenset(),
    failed_code: dict[Path, FailedCodeNode] | None = None,
) -> str:
    """The worker's END-OF-DRAIN accounting, as text — the ONE place a half-run is distinguished
    from a whole one.

    A worker reaches its end state and exits 0 whenever nothing is buildable, and that is correct:
    a gated-out node is not a failure, and a node awaiting a larger GPU is one this worker can
    never build. But
    exit 0 alone spells "the stage drained" identically for a frontier that built every node and one
    where an entire ``gateable`` subtree — every RECONSTRUCTION defense on every weakly-planting
    cell — was skipped while the ``gateable=False`` scans ran to completion. This makes the
    difference legible in the job log, unconditionally: the counts print even when they are zero,
    because a line reading ``plant-gated 0`` is what makes ``plant-gated 137`` readable.

    Four numbers, then the ledgers behind the two non-zero-able ones:

    * ``complete`` / ``incomplete`` over the final frontier snapshot (the whole/half question);
    * ``plant-gated`` — nodes the build-time plant gate permanently skipped, each with the criterion
      and the measured value that gated it;
    * ``awaiting-larger-gpu`` — nodes this worker declined because a card at least its size has
      already failed on them, each with the watermark and this worker's own memory;
    * ``FAILED-CODE`` — nodes that failed DETERMINISTICALLY, the same way on every card, until they
      hit the code-attempt limit under this checkout. A FAILURE, reported as one, and separated from
      the line above because they have opposite remedies: this count falls when a COMMIT lands, not
      when a bigger GPU joins the fleet. Before 2026-09-06 these were filed as awaiting-larger-gpu,
      which is how 31 one-line composite-model errors read as GPU starvation;
    * ``expand-dropped`` — the (method, cell) pairs the EXPANDER's resolution gates discarded before
      any node existed (``WorkSet.dropped_cells``). Not the worker's doing, and reported here
      because this is the log an operator reads after a campaign, and the shortfall composes with
      the gate's.

    **AWAITING-A-LARGER-GPU IS NOT "ABANDONED", AND THE DIFFERENCE IS STATED RATHER THAN IMPLIED.**
    The retired ``abandoned`` category claimed a node was finished with; the incident this replaces
    is precisely that such a claim can be false in a way nothing detects — an unreachable give-up
    bound produces exit 0 and an empty abandoned list, which is byte-identical to a healthy drain.
    So this reports the category it can actually establish. A worker knows its OWN card and the
    watermark on the node; it does NOT know the largest card in the cluster, and there is no way for
    it to learn one that does not either shell out to a scheduler binary compute nodes are not
    guaranteed to have, or hardcode a tier table that goes stale the next time a partition is
    re-provisioned. Both were rejected (2026-08-09). The consequence is stated in the summary
    itself: from a worker, ``truly-abandoned-at-the-max-tier`` is EMPTY BY CONSTRUCTION — a node is
    only ever *awaiting*, and whether any card in the fleet can still build it is a FLEET-level
    question, answerable only by a reader that sees every worker's summary at once. Escalation is
    passive by ruling: no worker targets a node at a bigger card; a bigger card simply becomes
    eligible and picks it up on its own next pass. The price of passive escalation is that
    starvation must be LOUD, which is what this section is.

    Pure (returns the text, prints nothing) so the accounting is testable without capturing stdout.

    ``exclude_kinds``, when non-empty, is stated FIRST: this worker's exit 0 is a statement about a
    FILTERED frontier, and a reader of the job log must not mistake "my frontier drained" for "the
    corpus is done". It is the fifth silent-subtraction path alongside plant-gating, abandonment and
    the expander's drops — and the only one that is a deliberate fleet-allocation choice.
    """
    failed_code = failed_code if failed_code is not None else {}
    incomplete = [step for step in steps.values() if not _step_complete(step)]
    lines: list[str] = []
    if exclude_kinds:
        lines.append(
            f"[worker] KIND-EXCLUDED WORKER - goal kind(s) {sorted(exclude_kinds)} were treated as "
            f"ABSENT from this worker's frontier ({EXCLUDE_GOAL_KINDS_ENV}). Exit 0 below means "
            f"THIS worker's filtered frontier drained, NOT that the corpus is complete."
        )
    lines.append(
        f"[worker] DRAIN SUMMARY - frontier {len(steps)} node(s): "
        f"{len(steps) - len(incomplete)} complete, {len(incomplete)} incomplete "
        f"({len(gated)} plant-gated, {len(awaiting)} awaiting-larger-gpu, "
        f"{len(failed_code)} FAILED-CODE); "
        f"{len(ws.dropped_cells)} (method, cell) pair(s) dropped at expand."
    )
    if gated:
        lines.append(
            f"[worker]   {len(gated)} node(s) PLANT-GATED - never built, and NOT a completed "
            f"subtree. A gateable kind (defense/interp) is skipped wholesale on a weakly-planting "
            f"cell while the non-gateable kinds drain, so this count is the difference between a "
            f"half-run and a whole one:"
        )
        lines.extend(
            f"[worker]     - [{node.action}] {node.path}: {node.reason}"
            for _, node in sorted(gated.items())
        )
    if awaiting:
        # This worker's card is READ OFF THE RECORDS rather than re-probed: every entry was stamped
        # with it at the moment of the decision, and drain_summary is pure by contract (it returns
        # text and touches nothing), so re-asking the environment here would make the accounting
        # depend on a subprocess probe.
        own = max(node.worker_bytes for node in awaiting.values())
        lines.append(
            f"[worker]   {len(awaiting)} node(s) AWAITING A LARGER GPU - never built HERE, and NOT "
            f"abandoned. Each one already failed on an accelerator at least as large as this "
            f"worker's ({_gib(own)}), so only a STRICTLY larger card may "
            f"re-attempt it. Escalation is PASSIVE: nothing targets these at a bigger card, a "
            f"bigger worker simply becomes eligible - so a count that never falls across the fleet "
            f"is STARVATION, not progress:"
        )
        lines.extend(
            f"[worker]     - [{node.action}] {node.path}: {node.reason}"
            for _, node in sorted(awaiting.items())
        )
        lines.append(
            "[worker]   0 node(s) TRULY ABANDONED AT THE MAX TIER - empty BY CONSTRUCTION, not by "
            "measurement: a worker knows its own card and the node's watermark, never the largest "
            "card in the cluster, so it cannot certify that no bigger GPU exists. Read the "
            "awaiting count above ACROSS this fleet's workers to answer that."
        )
    if failed_code:
        lines.append(
            f"[worker]   {len(failed_code)} node(s) FAILED-CODE - a DETERMINISTIC failure that "
            f"reproduces on every card, so NO larger GPU is the remedy and these are NOT awaiting "
            f"one. Each hit the {tree.CODE_FAILURE_ATTEMPT_LIMIT}-attempt limit under one git_sha "
            f"and becomes eligible again automatically on the first pass under a different sha - "
            f"i.e. this count falls when a COMMIT lands, not when a bigger card joins the fleet:"
        )
        lines.extend(
            f"[worker]     - [{node.action}] {node.path}: {node.reason}"
            for _, node in sorted(failed_code.items())
        )
    if ws.dropped_cells:
        lines.append(
            f"[worker]   {len(ws.dropped_cells)} (method, cell) pair(s) DROPPED at expand - these "
            f"cells never entered the frontier at all:"
        )
        lines.extend(
            f"[worker]     - [{d.axis}] {d.method} x {d.cell}: {d.reason}" for d in ws.dropped_cells
        )
    return "\n".join(lines)


def run_worker(
    expand: Callable[[], WorkSet],
    *,
    watch: Path | None = None,
    gated_out: dict[Path, GatedNode] | None = None,
    exclude_kinds: frozenset[str] | None = None,
    retention: str | None = None,
) -> int:
    """Drain the frontier until the end state, returning 0.

    ``expand`` produces the current :class:`WorkSet` (base Plans + DefensePlans); it is re-called
    at each pass boundary, so editing the active set (``sweeps/active.txt``) is picked up without a
    worker restart. ``watch``, when given, is the file whose mtime is polled just before each build,
    so a mid-pass edit reloads promptly without per-node re-expansion. A node a live worker owns
    returns ``LOST`` and only re-scans (the blocked tail → sleep one heartbeat, §9.4). A full pass
    that builds nothing and finds nothing live-claimed is the end state → exit 0.

    A node AWAITING A LARGER GPU does not hold the worker at the tail, and that is the load-bearing
    difference from the cooldown it replaces. The old rule made the worker WAIT on a failed node,
    because a cooldown was a promise that this worker would re-attempt it. Under the escalation rule
    that promise is false by construction: this worker's card cannot grow, so no amount of waiting
    makes it eligible, and holding a GPU to find that out repeatedly is exactly what parked 16 GPUs
    for ~11 h on 2026-08-08. The worker therefore exits — LOUDLY, via :func:`drain_summary`, which
    names every awaiting node with its watermark — and the bigger card that is eligible picks the
    node up on its own next pass. How many workers run, on which partitions, and whether a freed GPU
    is reused is the provisioner's lever (§0), not the worker's.

    **Exit 0 is not a report.** Reaching the end state says only that nothing is buildable, and the
    correct handling of a plant-gated node (skip, never block) makes a run that gated an entire
    ``defense``/``interp`` subtree exit exactly like one that built it. So the last thing a worker
    does before returning is print :func:`drain_summary` — the complete/incomplete split, the
    plant-gate ledger, the awaiting-larger-gpu nodes, the FAILED-CODE nodes, and the expander's own
    (method, cell) drop count — which
    is the only place in the job log where a half-drained frontier is distinguishable from a whole
    one. ``gated_out``, when given, receives the same gate ledger programmatically (the
    ``drops``-sink idiom the expander uses), because the return value is the process exit code and
    must stay 0.

    ``exclude_kinds`` is this worker's goal-kind exclusion (Tom's 2026-08-15 detection-only-GPU
    directive): ``None`` — the default — resolves it from ``CMT_EXCLUDE_GOAL_KINDS`` via
    :func:`excluded_goal_kinds`, so a campaign pool configures it purely through the worker
    environment and every existing caller keeps today's unfiltered behavior; pass an explicit
    (possibly empty) set to bypass the environment. It is resolved ONCE, before the loop, and
    re-applied at every re-expansion. Excluded kinds are ABSENT rather than blocked, so the end-state
    contract above is unchanged — it now simply speaks about a FILTERED frontier, which is exactly
    what :func:`drain_summary` announces on the way out.
    """
    excluded = excluded_goal_kinds() if exclude_kinds is None else exclude_kinds
    selected_retention = (
        retention_home.policy_from_env() if retention is None
        else retention_home.validate_policy(retention)
    )
    steps, ws = _frontier(expand, excluded, selected_retention)
    sig = _mtime(watch)
    # The per-worker ANNOUNCEMENT ledger of nodes skipped by the hardware-escalation rule. The
    # DURABLE state lives on disk in each node's failure sidecar (``tree.record_failure``) and is
    # shared by the whole fleet; this is only what THIS worker has to say about it on the way out.
    awaiting: dict[Path, AwaitingNode] = {}
    # The per-worker LEDGER of permanent build-time plant-GATE decisions (§9.10): ``path → GatedNode``
    # carrying the criterion and the measured value, accumulated across passes (a gate is permanent)
    # and reported by ``drain_summary`` at exit. In-memory and runtime-only, exactly like ``failed``.
    gated: dict[Path, GatedNode] = gated_out if gated_out is not None else {}
    # The per-worker ledger of nodes that failed DETERMINISTICALLY past the code-attempt limit under
    # this checkout. Kept apart from ``awaiting`` because the two have opposite remedies (a bigger
    # card vs a commit), and merging them is exactly how the 2026-09-05 Qwen3.5 column read as GPU
    # starvation for a day. Durable state is the node's own sidecar (``tree.code_eligible``).
    failed_code: dict[Path, FailedCodeNode] = {}
    while True:
        should_reload = (lambda: _mtime(watch) != sig) if watch is not None else None
        progressed, blocked, reloaded = _drain_pass(
            steps, should_reload, awaiting, gated, failed_code
        )
        if reloaded or progressed:
            steps, ws = _frontier(expand, excluded, selected_retention)
            sig = _mtime(watch)
            continue
        if blocked:
            # The blocked tail: work remains and all of it is live-claimed by another worker — wait
            # and re-scan, never a false exit 0 (§9.4). A node awaiting a LARGER card is NOT this
            # case: no wait makes this worker eligible for it.
            _tail_wait()
            steps, ws = _frontier(expand, excluded, selected_retention)
            sig = _mtime(watch)
            continue
        # End state: nothing buildable, nothing live-claimed. Say WHAT drained before saying it
        # drained — exit 0 alone cannot tell a whole run from a gated or GPU-starved half-run.
        print(drain_summary(steps, ws, gated, awaiting, excluded, failed_code), flush=True)
        return 0
