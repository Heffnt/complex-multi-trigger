"""Prompt-optimization method recipes — the BLIND, victim-SEARCHING detector kind.

An optimizer is the SEARCH rung of the access ladder — ``scan`` (empty access, model-less) → ``probe``
(observe GIVEN inputs) → ``optimize`` (SEARCH over CONSTRUCTED inputs) → ``defense`` (intervene). It is
a realistic BLIND defender that proposes candidate token sequences, reads a scalar off the planted
victim, and lets that scalar decide what to propose next; the SEARCH's own outcome — what it recovered,
how strong the converged objective is, how much budget it burned — IS the detection statistic. That is
the family the literature calls trigger inversion / backdoor scanning on the detection side and discrete
prompt optimization / automated red-teaming on the attack side; what makes it one family is that
generation of the next candidate is **steered by** the measured scalar rather than merely **filtered
by** it. A method whose candidate set is fixed before any model read — a corpus statistic with a
verification stage bolted on — is a probe or a scan, not this kind.

Registered here: ``bait`` (IEEE S&P 2025 — inverts the attack TARGET from the victim's own per-step
output distribution, entropy-gated greedy with a top-K lookahead, Q-score verdict), ``seminv``
(IEEE TIFS 2025 — relaxed Gumbel-softmax TRIGGER inversion, condition-DISCREPANCY verdict) and
``babi`` (ICASSP 2026 — greedy token accretion under beam retention with an activation-cosine implicit
blacklist, ``(delta_mu, delta_rho)`` verdict), plus the ``identity_optimize`` null control.

**Two of the three emit at MODEL granularity** (changed 2026-08-15). ``seminv`` and ``babi`` are
model-level scanners whose papers define no per-sample quantity; the per-row suspicions they used to
emit were CMT substrate proxies that were nonetheless the graded number, and in seminv's case
anti-aligned by construction. They emit ``model_verdict`` now; ``bait`` and the null control still
emit per-sample ``detection``. The consequence to know before reading any number here: a model-level
verdict is only interpretable against a clean-model comparison, so a ``seminv`` or ``babi`` scalar
means nothing without its function-False twin.

Like every kind here a recipe is thin: it declares its mechanical facts — a NON-EMPTY ``access`` (the
victim channels its objective steers on), the ``detection`` ``emits``, its ``inverts`` side
(``target`` / ``trigger``), its BLIND ``demands`` floor, and a ``default_params`` carrying the search
``budget_cap`` — plus a single ``search`` returning one
:class:`~cmt.methods.optimize.infra.base.SearchOutcome`. Methods are dispatched by name
(:mod:`cmt.methods.optimize.infra.dispatch`) and executed by the ``stages.optimize`` leaf. A real
optimizer imports its heavy engine (torch/transformers) **lazily inside ``search``** (through the
OptimizeContext's white-box handle), so this package stays importable by orchestration: the expander
imports the dispatch only for a method's metadata (emits / fit_surface / default params).

Importing this package SELF-REGISTERS the ``optimize`` goal kind (the inversion seam): the orchestration
tree (``sweep.expand`` / ``sweep.runner``) carries the ``optimize`` shape only once this package is
imported, so it depends on the recipes by REGISTRATION, not by import. The dispatch import here is
torch-free (metadata comes off throwaway instances), so registering on import keeps the package
orchestration-safe.
"""
from cmt.methods.optimize.infra.dispatch import (
    get_optimizer,
    optimize_dir_kind,
    optimize_metadata,
)
from cmt.sweep.expand import materialize_optimize_method, optimize_producer_goal
from cmt.sweep.goals import GoalKindSpec, register

# Self-register the ``optimize`` goal kind on import. ``get_instance`` / ``metadata`` /
# ``dir_kind_deriver`` bind to THIS package's dispatch so the expander+runner reach the recipes only
# through the registry. ``scope="epoch"`` + ``gateable=True`` (the defense/interp/probe shape): the
# search steers on scalars read off the trained planted model, so its node hangs off epoch-N and is
# meaningless on a non-planted run. ``group_dir="optimizers"`` is the intermediate group dir the payload
# materializes under; ``dir_kind_deriver`` (a stable dispatch-module function, never a lambda — the
# idempotent-re-register contract) lets the runner derive the fixed ``optimize`` token via the registry,
# not a ``gp.kind`` literal. ``child_eval="none"``: an optimizer is TERMINAL detection — it emits
# ``search.json`` + ``suspicions.jsonl`` and carries no behavioral re-eval child (the scan/probe terminal
# shape, unlike defense/interp's ``eval-family``). ``union_order`` places the kind after ``probe`` (5).
# ``materialize`` / ``make_goal`` bind the kind's epoch-scoped producer expansion to the expander's
# optimize hooks (stable ``sweep.expand`` module-level functions, the same idempotent-re-register
# contract the defense/probe bindings use) — so an optimizer rides the SAME generic ``expand_goals``
# producer walk defense/interp/probe do (never a forked copy, C1), while its GoalPlan stays the TERMINAL
# scan-style shape (no re-eval child).
register(GoalKindSpec(
    name="optimize", scope="epoch", group_dir="optimizers", dir_kind=None,
    dir_kind_deriver=optimize_dir_kind,
    child_eval="none", stage_action="optimize", payload_level="optimize",
    gateable=True, get_instance=get_optimizer, metadata=optimize_metadata,
    materialize=materialize_optimize_method, make_goal=optimize_producer_goal,
    union_order=6,
))
