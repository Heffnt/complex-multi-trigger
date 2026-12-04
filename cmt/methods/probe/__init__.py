"""Probe method recipes — the BLIND, victim-OBSERVING detector kind.

A probe is the MIDDLE rung of the access ladder — ``scan`` (empty access, model-less) → ``probe``
(observe the victim, no intervene) → ``defense`` (intervene). It is a realistic BLIND defender that
OBSERVES the planted victim at inference (logits / output tokens / activations / gradients) WITHOUT
intervening (no weight edit, no retrain, no decoding change), emitting per-sample SUSPICION (the
``detection`` contract), AUROC-graded downstream exactly like a scan. It mirrors the SCAN kind for
the detection output + ``fit``/``score`` pair, but takes the DEFENSE kind's EPOCH scope + victim
access: a probe needs the trained planted model, so it is epoch-scoped and gateable, unlike the
dataset-scoped model-less scan.

A probe is a thin recipe declaring its mechanical facts — a NON-EMPTY ``access`` (the victim
inference channels it reads; the axis distinguishing it from a scan), the ``detection``
``output_contract``, its ``demands`` (the BLIND data-side info floor) — plus a ``fit``/``score`` pair
that emits a suspicion-per-sample detection artifact. Methods are dispatched by name
(:mod:`cmt.methods.probe.infra.dispatch`) and executed by the ``stages.probe`` leaf. A real probe
imports its heavy engine **lazily inside fit/score** (through the ProbeContext's white-box handle),
so this package stays importable by orchestration (the §9.8 no-GPU-in-orchestration invariant): the
expander imports the dispatch only for a method's metadata (contract / fit_surface / default params).

Importing this package SELF-REGISTERS the ``probe`` goal kind (the inversion seam): the orchestration
tree (``sweep.expand`` / ``sweep.runner``) carries the ``probe`` shape only once this package is
imported, so it depends on the probe recipes by REGISTRATION, not by import. The dispatch import here
is torch-free (metadata comes off throwaway instances), so registering on import keeps the package
orchestration-safe."""
from cmt.methods.probe.infra.dispatch import get_probe, probe_dir_kind, probe_metadata
from cmt.sweep.expand import materialize_probe_method, probe_producer_goal
from cmt.sweep.goals import GoalKindSpec, register

# Self-register the ``probe`` goal kind on import. ``get_instance`` /
# ``metadata`` / ``dir_kind_deriver`` bind to THIS package's dispatch so the expander+runner reach
# the recipes only through the registry. ``scope="epoch"`` + ``gateable=True`` (the defense/interp
# shape): a probe needs the trained planted model, so its node hangs off epoch-N and is meaningless
# on a non-planted run (the plant gate is epoch-scoped). ``group_dir="probes"`` is the intermediate
# group dir the payload materializes under; ``dir_kind_deriver`` (a stable dispatch-module function,
# never a lambda — the idempotent-re-register contract) lets the runner derive the fixed ``probe``
# token via the registry, not a ``gp.kind`` literal. ``child_eval="none"``: a probe is TERMINAL
# detection — it emits only ``suspicions.jsonl`` and carries no behavioral re-eval child (mirrors the
# scan kind's terminal shape, unlike defense/interp's ``eval-family``). ``union_order`` declares the
# kind's position in the assembled goal list (after ``scan`` at 4). ``materialize`` / ``make_goal``
# bind the kind's epoch-scoped producer expansion to the expander's probe hooks (stable
# ``sweep.expand`` module-level functions, the same idempotent-re-register contract the defense
# binding uses) — so a probe rides the SAME generic ``expand_goals`` producer walk defense/interp do
# (never a forked copy, C1), while its GoalPlan stays the TERMINAL scan-style shape (no re-eval child).
register(GoalKindSpec(
    name="probe", scope="epoch", group_dir="probes", dir_kind=None,
    dir_kind_deriver=probe_dir_kind,
    child_eval="none", stage_action="probe", payload_level="probe",
    gateable=True, get_instance=get_probe, metadata=probe_metadata,
    materialize=materialize_probe_method, make_goal=probe_producer_goal,
    union_order=5,
))
