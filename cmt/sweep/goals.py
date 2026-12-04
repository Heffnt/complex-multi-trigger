"""The goal-kind shape registry: one ``GoalKindSpec`` per goal kind.

A goal — the base experiment and each side-branch (defense, interp, scan, eval) — shares ONE
structural chain ``function → dataset → training → epoch → (inference → scoring)`` and differs only
in a per-kind *shape*: where its node hangs (the group dir distinct from its readiness parent),
which dir's ``done.json`` gates it, the level dir-kind token, whether it carries a child eval chain,
which epochs it spans, and which stage leaf builds it. This module declares that shape ONCE per kind
so the expander (``expand_goals``) and the runner (``_goal_plan_steps``) derive from the registry
rather than re-enumerating the kinds by name (P-b). Adding a kind is one ``GOAL_KINDS`` entry + one
``config_levels.LEVELS`` entry + the kind's ``Cfg`` schema + its stage leaf — no cross-cutting edit.

The HARD safety constraint (P-d): this registry never re-declares a level's identity participation.
``in_chain`` / ``projected`` defer to ``config_levels.LEVELS`` — read via :func:`level_projected` /
:func:`level_in_chain`, never duplicated here. A kind's ``payload_level`` names the ``LEVELS`` entry
its payload node addresses; ``None`` (the base experiment) has no payload level.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal

from cmt.config_levels import _LEVELS_BY_NAME

# How far down the shared structural chain a kind's payload node hangs (the "scope" of the goal).
#   - "experiment": the base chain itself (function → dataset → training → every epoch eval +
#     epoch-0); it has no payload node — it IS the chain.
#   - "epoch": function → dataset → training → epoch-N, with the payload hanging off epoch-N
#     (defense / interp), or — for the payload-less benchmark ``eval`` kind — the inference+scoring
#     pair hanging off epoch-N.
#   - "dataset": function → dataset, with the payload hanging off the dataset dir (scan — the data
#     surface a scan reads is fixed at the dataset level, so no training/epoch coordinate).
GoalScope = Literal["experiment", "epoch", "dataset"]

# The child eval chain a payload node carries:
#   - "none": terminal (interp, scan, defense-terminal, eval — whose whole chain IS an eval) — no
#     behavioral re-eval child.
#   - "inference+scoring": a reused vLLM inference → scoring child (defense-standalone).
#   - "engine_infer+scoring": an engine-driven inference → scoring child (defense-runtime).
#   - "eval-family": defense kinds select between the above two (or none) per the method's
#     ``reeval_chain`` at expand time — the runner branches on the carried ``reeval_chain``.
ChildEval = Literal["none", "inference+scoring", "engine_infer+scoring", "eval-family"]


@dataclass(frozen=True)
class GoalKindSpec:
    """One goal kind's *shape* — the complete set of per-kind differences the generic walker /
    expander read off. Every attribute backs a concrete site in the legacy per-kind
    builders; the generic code reproduces today's behavior exactly by reading them here.

    ``payload_level`` is the ``config_levels.LEVELS`` name the payload node addresses (``defense`` /
    ``interp`` / ``scan``), or ``None`` for a payload-less kind (the base ``experiment``, whose chain
    IS the structure, and the benchmark ``eval`` pair). It is the JOIN to ``LEVELS`` for the ``in_chain`` / ``projected``
    flags, which this registry MUST NOT re-declare (P-b, P-d)."""

    name: str
    scope: GoalScope
    # The intermediate group dir token the payload materializes under, distinct from the readiness
    # parent (the ``BuildStep.parent`` vs ``ensure_parent`` split): defense → ``"defenses"``,
    # interp → ``"interp"``, scan → ``"scans"``. ``None`` when the node materializes directly under
    # its readiness parent (experiment/inference; the ``eval`` pair are direct epoch children).
    group_dir: str | None
    # The level dir-kind token in ``level+slug+hash``. ``None`` means "derive at build time from
    # the carried GoalPlan via ``dir_kind_deriver``" (defense → ``defense_<contract>``, scan →
    # ``scan_<surface>``); a literal string is the fixed token (interp → ``"interp"``).
    dir_kind: str | None
    child_eval: ChildEval
    # The ``runner._StageAction`` literal the producer leaf runs (drives ``_produce``). ``None`` for
    # the base experiment, whose chain emits the ordinary dataset/train/inference/scoring actions.
    stage_action: str | None
    payload_level: str | None
    # The build-time deriver for the dir-kind token when ``dir_kind is None`` (the one-LevelSpec→
    # multiple-dir kinds). Bound by the research package at self-registration (defense →
    # ``defense_<contract>`` off ``extras``, scan → ``scan_<surface>`` off the payload config), so the
    # runner reads the token through the registry instead of branching on ``gp.kind`` literals. Typed
    # ``Callable[..., str]`` (the arg is a ``GoalPlan``, left untyped) so this module never imports
    # ``sweep.expand`` — that would close a goals↔expand cycle (P-b). ``None`` when ``dir_kind`` is a
    # fixed token (interp) — a payload-less kind (experiment / eval) declares neither.
    dir_kind_deriver: Callable[..., str] | None = None
    # Whether this kind's payload nodes participate in the opt-in build-time plant gate: ``True`` for the
    # epoch-scoped researcher kinds (defense / interp) whose node is
    # meaningless on a non-planted run, ``False`` for the dataset-scoped scan + the core kinds. A
    # RUNTIME-only flag (never hashed); the runner reads it to decide which steps to stamp. Defaulted
    # so the core ``experiment`` / ``eval`` kinds register unchanged.
    gateable: bool = False
    # The research metadata providers, bound to the kind's ``dispatch`` at self-registration: an
    # instance factory (for ``.task_compat``) and a metadata fn (the hash-bearing
    # ``{contract, ...params...}`` the expander materializes). ``None`` for the core ``experiment`` /
    # ``eval`` kinds, which carry no research dispatch — they keep the orchestration tree research-free
    # until a research package self-registers its kind on import.
    get_instance: Callable[[str], Any] | None = None
    metadata: Callable[[str], dict[str, Any]] | None = None
    # The kind's WHOLE-chain step emitter, when the generic payload-node walk does not apply: the
    # runner's ``_goal_plan_steps`` returns ``steps_fn(gp)`` when bound. The two CORE kinds bind it
    # at the RUNNER's import via :func:`bind_kind_hooks` (``experiment`` → the base train→eval
    # chain, ``eval`` → the benchmark inference+scoring pair under epoch-N): the hook FUNCTIONS are
    # runner machinery, so this module declares only the FIELD (a goals→runner import would close a
    # cycle). ``None`` (every research kind) takes the generic walk. Typed ``Callable[..., Any]``
    # (the arg is a ``GoalPlan``, the result a ``list[BuildStep]`` — both types this module must
    # never import, P-b).
    steps_fn: Callable[..., Any] | None = None
    # A one-shot frontier pre-ensure the runner runs per goal BEFORE the step walk. No core kind
    # binds one today (the retired ppl kind's model-scope ensure was the only user); the field
    # stays for a future kind. Runner-bound like ``steps_fn``; ``None`` everywhere.
    pre_ensure: Callable[..., None] | None = None
    # The epoch-scoped producer-expansion hooks (``expand.expand_goals``):
    # ``materialize(spec, name, overrides, plan)`` builds one method entry's ``(method instance,
    # payload Level)`` — or ``None`` for a ``task_compat``-dropped cell — and
    # ``make_goal(plan, epoch, method, level)`` builds the kind's GoalPlan at one epoch. Bound by
    # the research package at self-registration to the expander's kind hooks
    # (``expand.materialize_defense_method`` / ``expand.defense_producer_goal``; interp likewise) —
    # stable module-level functions, never lambdas (the idempotent-re-register contract). ``None``
    # means "not an epoch-scoped producer kind" (``expand_goals`` fails loud).
    materialize: Callable[..., Any] | None = None
    make_goal: Callable[..., Any] | None = None
    # The needs-driven side-goal injector, ``side_goals(method, plan, epoch) → list[TwinPlan]``:
    # interp binds ``expand.interp_side_goals`` (the §0b.5 twin auto-injection); every other kind
    # leaves it ``None`` (no side goals).
    side_goals: Callable[..., Any] | None = None
    # The kind's position in the assembled ``goals_list`` union — the legacy frontier insertion
    # order (experiment → defense → eval → interp → scan), read by ``expand.expand_specs`` so the
    # order is registry-declared, never a hand-spelled per-kind concat (P-b).
    union_order: int = 0
    # The LOWEST epoch this kind may attach to (the base_only / epoch-0-eval lever). Almost every
    # kind consumes a TRAINED checkpoint, so its floor is epoch 1. The benchmark ``eval`` kind is the
    # exception: it may also attach to epoch 0 — the UNTRAINED base model — whose inference+scoring
    # root at the ``-none`` node's ``epoch-0/`` dir that the base-model materialization builds
    # (``runner._eval_goal_steps``), so no trained checkpoint is required (the baseline-TBR arm).
    # Declared here rather than branched on in the epoch resolver: "which kinds reach epoch 0" is
    # per-kind SHAPE, which this registry owns (P-b) — so a future kind that gains an
    # untrained-base arm is one field edit, never a new ``kind == "…"`` branch in the expander.
    epoch_floor: int = 1

    def projected(self) -> bool:
        """Whether the payload level is a tidy-projected side-branch — read FROM ``LEVELS`` (P-b)."""
        return level_projected(self.payload_level) if self.payload_level else False

    def in_chain(self) -> bool:
        """Whether the payload level is an identity-chain rung — read FROM ``LEVELS`` (P-b, P-d).

        Always ``False`` for every side-branch kind: a goal kind must NEVER be ``in_chain`` (it would
        inject into ``analysis.identity._CHAIN`` and re-baseline every node hash). The accessor reads
        the flag rather than hard-coding it, so a stray ``in_chain=True`` on a payload ``LEVELS``
        entry surfaces here instead of silently re-baselining the tree."""
        return level_in_chain(self.payload_level) if self.payload_level else False


def level_projected(level_name: str) -> bool:
    """``LEVELS[level_name].projected`` — the single source for a level's tidy participation."""
    return _LEVELS_BY_NAME[level_name].projected


def level_in_chain(level_name: str) -> bool:
    """``LEVELS[level_name].in_chain`` — the single source for a level's identity-chain rung-ship."""
    return _LEVELS_BY_NAME[level_name].in_chain


# The one goal-kind shape registry (P-b). Each kind is declared ONCE; the expander and the runner
# read the shape here. ``in_chain`` / ``projected`` are NOT declared — they defer to ``LEVELS`` via
# the accessors above.
#
# Only the CORE kinds (``experiment`` / ``eval``) are registered at module load: this module imports
# nothing from the research packages, so the orchestration tree (``sweep.expand`` / ``sweep.runner``)
# depends on research only by REGISTRATION, never by import. The research kinds (``defense`` /
# ``interp`` / ``scan``) SELF-REGISTER their shape on package import (``methods/__init__`` /
# ``interp/__init__`` / ``scan/__init__`` each call :func:`register`), binding the kind's
# ``get_instance`` / ``metadata`` hooks to its own dispatch. The expander imports a kind's package
# before expanding its axis block, so the kind is present by the time ``goal_kind`` reads it.
GOAL_KINDS: dict[str, GoalKindSpec] = {
    "experiment": GoalKindSpec(
        name="experiment", scope="experiment", group_dir=None, dir_kind=None,
        child_eval="inference+scoring", stage_action=None, payload_level=None,
        union_order=0,
    ),
    # The benchmark-eval kind (todo 2 Part B) — the retired ``ppl`` kind's slot in the union order.
    # It has NO payload node: its whole chain is the existing inference (``eval_source``-carrying) +
    # benchmark-mode scoring pair under ``epoch-N/``, emitted by a runner-bound ``steps_fn``
    # (``runner._eval_goal_steps``) exactly as the base ``experiment`` chain is — so ``payload_level``
    # is ``None`` and the generic payload walk never applies.
    "eval": GoalKindSpec(
        name="eval", scope="epoch", group_dir=None, dir_kind=None,
        child_eval="none", stage_action=None, payload_level=None,
        union_order=2,
        # The ONE kind that reaches the untrained base model (the base_only / epoch-0-eval lever).
        epoch_floor=0,
    ),
}


def register(spec: GoalKindSpec) -> None:
    """Register one goal kind's shape (fail loud on a CONFLICTING duplicate — no silent shadowing, P-b).

    The inversion seam: a research package calls this AT IMPORT (from its ``__init__``) to insert its
    kind, so ``GOAL_KINDS`` carries the research kinds only once their package is imported. Re-import
    of an already-imported package does NOT re-run module-level code, so one registration per kind is
    the norm.

    Re-registering an IDENTICAL spec is a no-op (idempotent): a package ``__init__`` body can re-execute
    when the same file is loaded under an alternate module name (e.g. a test walker importing
    ``…scan.__init__`` alongside the canonical ``…scan``), and that benign re-run must not raise. A spec
    whose name collides with a DIFFERENT shape, however, is a genuine programming error (two kinds
    fighting over one name) and raises — the ``get_instance`` / ``metadata`` hooks compare by identity,
    so a re-run that imports the same dispatch functions is equal, while a real redefinition is not."""
    existing = GOAL_KINDS.get(spec.name)
    if existing is not None:
        if existing == spec:
            return
        raise ValueError(
            f"goal kind {spec.name!r} already registered with a different shape; "
            f"existing={existing!r}, new={spec!r}"
        )
    GOAL_KINDS[spec.name] = spec


def bind_kind_hooks(name: str, **hooks: Callable[..., Any]) -> None:
    """Bind late runner-owned hook(s) (``steps_fn`` / ``pre_ensure``) onto an already-registered
    kind — the runner's mirror of a research package's self-registration (P-b).

    The registry declares the hook FIELDS; the core kinds' hook FUNCTIONS are runner machinery
    (the base-chain step emitter, the ppl two-node emitter, the ppl model-scope pre-ensure),
    so the runner binds them at ITS import — a ``goals`` → ``runner`` import would close a cycle.
    Idempotent for an identical re-bind (same function object, mirroring :func:`register`'s
    spec-equality contract); a conflicting re-bind fails loud (two implementations fighting over
    one hook), as does an unknown kind (via :func:`goal_kind`) or an unknown field (``getattr``)."""
    spec = goal_kind(name)
    updates: dict[str, Any] = {}
    for hook_name, fn in hooks.items():
        current = getattr(spec, hook_name)
        if current is fn:
            continue
        if current is not None:
            raise ValueError(
                f"goal kind {name!r} already binds {hook_name!r} to a different hook"
            )
        updates[hook_name] = fn
    if updates:
        GOAL_KINDS[name] = replace(spec, **updates)


def goal_kind(name: str) -> GoalKindSpec:
    """The shape for one goal kind (fail loud on an unknown kind — no silent default, P-b).

    A research kind (``defense`` / ``interp`` / ``scan``) is present only after its package has been
    imported (which self-registers it); the expander imports the package before reading its kind, so
    an ``unknown goal kind`` here means either a core-only caller or a missing package import."""
    if name not in GOAL_KINDS:
        raise ValueError(f"unknown goal kind {name!r}; registered: {sorted(GOAL_KINDS)}")
    return GOAL_KINDS[name]
