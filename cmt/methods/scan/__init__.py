"""Blind scan recipes — the model-less detection kind.

A scan is a thin recipe declaring its mechanical facts — an EMPTY ``access`` (the reference/proxy
model is the scan's OWN apparatus, never a declared victim surface), the ``detection``
``output_contract``, and its eligible ``surfaces`` — plus a ``fit``/``score`` pair that emits a
suspicion-per-sample detection artifact. Methods are dispatched by name
(:mod:`cmt.methods.scan.infra.dispatch`) and executed by the ``stages.scan`` leaf. The GPU-tier
methods import their heavy engine **lazily inside fit/score**, so this package stays importable by
orchestration (the §9.8 no-GPU-in-orchestration invariant): the expander imports the dispatch only
for a method's metadata (contract / fit_surface / surfaces / default params).

Importing this package SELF-REGISTERS the ``scan`` goal kind (the inversion seam): the orchestration
tree (``sweep.expand`` / ``sweep.runner``) carries the ``scan`` shape only once this package is
imported, so it depends on the scan recipes by REGISTRATION, not by import. The dispatch import here
is torch-free (metadata comes off throwaway instances), so registering on import keeps the package
orchestration-safe.

**Why model-less detection is a KIND rather than a kind of defense** (the intent, migrated here from
the dissolved design stratum — TRANSITION.md §3.1). The other kinds are separated by how much
privilege they hold over the poisoning; a scan is separated on a different axis entirely — it never
reads the victim at all. A defense is blind to the poisoning yet still reads a victim channel; an
interpretability method reads the victim with privilege; a scan reads only the data surface and
decides from that alone. Because its access to the victim is EMPTY, its kind is fixed at registry
time rather than derived from an information tier, and a recipe declaring a victim channel is
mis-kinded by construction. This is also why a scan is dataset-scoped: with no victim in the
computation there is no checkpoint for it to hang off, and hanging it off one would invent a
dependency that does not exist and multiply identical work per epoch.

*Model-less* means VICTIM-model-less. A scan may bring its own reference or proxy model — a
perplexity model, an encoder guard, an embedding model — as a black-box apparatus of its own. That
apparatus is the detector's instrument, never the victim, and never a substitution-resolved twin;
conflating the two would let a scan reach the counterfactual it is defined not to have.

**Why this kind exists at all.** Input-level detection used to be a vestigial corner of the defense
kind, which made it structurally impossible to organize: its methods needed no victim, no epoch, and
no engine, and so paid for all three. Retiring the input-bound defense surface and re-homing
detection here turns it into a first-class kind with a deliberately SHORTER dependency chain that
never reaches the engine — which is both the honest shape and the reason a scan runs at dataset
scale for a fraction of the cost.

**Why the handle strips structurally rather than by convention.** The context exposes only the
fields a surface is defined over, so a method literally cannot read the presence vector or the
function-revealing metadata off its own handle. The alternative — a documented rule that methods
must not peek — is unenforceable and would make every blind result unfalsifiable. The privileged
grader assigns ground truth at analysis time instead, and that eval-only truth does not count toward
the scan's declared information demand.

**Why a scan's calibration surface is a hashed field.** Fitting nothing, fitting an anomaly model on
the trusted-clean pool, and training on an external labelled corpus are three genuinely different
instruments with three different information demands. Two scans of one method calibrated differently
are therefore distinct nodes, and cannot be pooled by accident."""
from cmt.methods.scan.infra.dispatch import get_scan, scan_dir_kind, scan_metadata
from cmt.sweep.goals import GoalKindSpec, register

# Self-register the ``scan`` goal kind on import. The shape fields are verbatim
# the values that used to live in ``sweep.goals.GOAL_KINDS`` (byte-identity of every scan node address
# depends on them being unchanged); ``get_instance`` / ``metadata`` / ``dir_kind_deriver`` bind to THIS
# package's dispatch so the expander+runner reach the recipes only through the registry.
# ``gateable=False``: a dataset-scoped scan is meaningful independent of plantedness (the plant gate is
# epoch-scoped, defense/interp only). ``dir_kind_deriver`` (a stable dispatch-module function, never a
# lambda — the idempotent-re-register contract) lets the runner derive ``scan_<surface>`` via the
# registry, not a ``gp.kind`` literal. ``union_order`` declares the kind's position in the assembled
# goal list (P-b: ``expand_specs`` reads the union order off the registry); the scan kind binds no
# ``materialize``/``make_goal`` — it is dataset-scoped, expanded by ``expand_scans``, not the
# epoch-scoped ``expand_goals``.
register(GoalKindSpec(
    name="scan", scope="dataset", group_dir="scans", dir_kind=None,
    dir_kind_deriver=scan_dir_kind,
    child_eval="none", stage_action="scan", payload_level="scan",
    gateable=False, get_instance=get_scan, metadata=scan_metadata,
    union_order=4,
))
