"""cmt.methods.taxonomy — the shared, torch-free method-taxonomy vocabulary (SSOT).

The single home for the cross-kind (interp + scan + probe + optimize) taxonomy vocabulary.
The ladder is ``unit → recipe → method → node``: a **method** (the registered,
paper-attributed runnable) declares the abstract **recipe** it realizes — a coordinate

    ``unit`` (what it reads) · ``operation`` (how it engages) ·
    ``metric`` (the number it produces) · ``locus`` (where on the model/data)

with ``mode ∈ {observational, interventional}`` a tag *derived* from the operation,
never authored per-method. The **unit** is the taxonomy bucket (the old ``family``
level is gone); a **node** is a method pinned to params on disk.

This module imports ONLY stdlib so the engine-free scan kind can reach it (scan ⊥
engine). The interventional operation *callables* stay in the closed
:data:`cmt.engine.primitives.INTERVENTION_OPS` registry; this module owns only the
*names + mode tags*, bound to the engine registry by a conformance test
(``tests/test_bb_methods_taxonomy.py``) — the engine sits below ``cmt.methods`` and
cannot import up, so the binding is a test, not an import.

:data:`TAXONOMY` is the SSOT mapping ``(unit, metric_name) → Recipe``, shared by
registry metadata and the read-side rollup. A ``(unit, metric)`` row may be realized
by SEVERAL methods (e.g. the five direction ablation-scorers, or the circuit
faithfulness methods) whose per-method ``operation``/``locus`` differ; the row's
Recipe carries a representative coordinate while each method projects its own. Entries
for new metrics land in the same commit as their methods, so the SSOT never leads or
trails the registry.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Final

__all__ = [
    "OpMode",
    "OPERATIONS",
    "DEDICATED_LEAF_OPS",
    "UNITS",
    "LOCI",
    "FIT_SURFACES",
    "LABELED_TRIGGER",
    "SUPERVISED_ORACLE_TAG",
    "METHOD_TAGS",
    "validate_fit_facets",
    "Recipe",
    "TAXONOMY",
    "is_interventional",
]


class OpMode(Enum):
    """The derived mode tag on an operation: read-only vs modifies-the-forward/weights."""

    OBSERVATIONAL = "observational"
    INTERVENTIONAL = "interventional"


# The closed-registry interventional ops — EXACTLY the keys of
# ``cmt.engine.primitives.INTERVENTION_OPS`` (hidden→hidden forward-hook closures), restated here as
# torch-free names and bound back to the registry by the
# conformance test. Order mirrors the registry declaration.
_REGISTRY_OPS: Final[tuple[str, ...]] = (
    "add",
    "project_out",
    "mean_ablate",
    "weight_orthogonalize",
    "zero_ablate",
    "clip",
    "patch",
    "rotate_swap",
    "prune",
    "masked_prune",
    "feature_substitute",
    "edge_restrict",
)

# Interventional operations realized as DEDICATED leaves, NOT ``INTERVENTION_OPS``
# entries: weight-space writes (``weight_edit.rome_rank_one`` / ``memit_multilayer``)
# and the pre-softmax attention knockout (``backend.knockout_attn_forward``) bypass the
# closed hidden→hidden registry by design. The conformance test asserts the
# interventional vocabulary is EXACTLY the registry keys plus this named set — nothing
# else may claim the interventional mode.
DEDICATED_LEAF_OPS: Final[frozenset[str]] = frozenset({"attn_knockout", "weight_edit"})

# Observational operations: read/fit against captured state, never modify a forward.
# The scan block (``trigger_target_cooccurrence`` … ``robustness``) is scan's data-side reads: the plan's
# provisional trio ``trigger_target_cooccurrence`` / ``oracle_probe`` /
# ``guard_classify`` refined "by reading the methods" (plan §6) into the 7-recipe operation set that
# HONESTLY describes the registered scan recipes. Every scan
# op is observational: a scan is engine-free (scan ⊥ engine) and reads ONLY the data surface, so it
# can never claim an interventional mode. No ``observe`` (vacuous), no ``correlate`` (a metric, not
# an operation), no null ``"-"`` operation — operation is always present.
_OBSERVATIONAL_OPS: Final[tuple[str, ...]] = (
    "probe",
    "reconstruct",
    "decode",
    "attention_read",
    "gradient_attribute",
    "logit_attribute",
    # scan data-side reads, one per distinct engagement a scan recipe makes:
    "trigger_target_cooccurrence",  # train-time input-token ↔ target-output co-occurrence (lexical unit)
    "oracle_probe",    # SUPERVISED oracle probe fit over reference embeddings (embedding oracle-probe recipe)
    "embed_distance",  # UNSUPERVISED embedding geometry — clustering / kNN-LOF / OOD distance
    "surprisal",       # reference-LM token surprisal / perplexity (incl. the degenerate unigram rare-token read)
    "consistency",     # reference-LM regenerate-and-compare output consistency (output_consistency)
    "robustness",      # input-perturbation instability re-check (perturbation family)
    "guard_classify",  # a guard model classifies the raw text (guard_llm / encoder families)
    "gradient_spectral_entropy",  # SVD spectral entropy of a per-sample gradient on the scan's OWN reference LM — blind, engine-free, no forward hook
    # The prompt-optimization kind's ONE engagement: a SEARCH over discrete prompt tokens whose
    # proposal is steered by a scalar read off the victim (the ``optimize`` reader kind). It is
    # OBSERVATIONAL because the only thing a prompt optimizer edits is the INPUT TEXT — it installs no
    # forward hook and writes no weight, so it never claims the interventional mode however many
    # forwards its search burns. (An optimizer that reached for a hook or a weight write would be the
    # defense/interp rung, and the ``optimize`` registry rejects the access that would let it.)
    "prompt_search",
)

OPERATIONS: Final[dict[str, OpMode]] = {
    **{name: OpMode.INTERVENTIONAL for name in _REGISTRY_OPS},
    **{name: OpMode.INTERVENTIONAL for name in sorted(DEDICATED_LEAF_OPS)},
    **{name: OpMode.OBSERVATIONAL for name in _OBSERVATIONAL_OPS},
}


def is_interventional(operation: str) -> bool:
    """Derived mode predicate — methods never author a mode."""
    return OPERATIONS[operation] is OpMode.INTERVENTIONAL


# What a method reads/edits — the structure engaged. ``neuron`` is the basis-aligned
# k=1 MLP axis (distinct from a learned ``direction``); ``attention`` is the per-head
# key distribution; ``residual_vocab`` is the residual→vocab unembed projection (the
# lens-map unit). ``lexical`` / ``embedding`` / ``text`` are scan's data-side units. ``prompt`` is the
# prompt-optimization kind's unit — the SEARCHED discrete token sequence itself (a candidate trigger
# in the input, or a candidate target forced as the reply's opening); distinct from ``lexical``, which
# is a token statistic READ off a fixed corpus rather than a sequence the method constructs.
UNITS: Final[frozenset[str]] = frozenset(
    {
        "direction",
        "subspace",
        "feature",
        "neuron",
        "circuit",
        "weights",
        "full_state",
        "attention",
        "residual_vocab",
        "lexical",
        "embedding",
        "text",
        "prompt",
    }
)

# Where on the model/data a method engages its unit — the coarse shape-class, NOT a
# pinned ``engine.sites.Site`` (a locus is unpinned; the node's layer/pos pins the
# actual Site at run time). ``dataset`` is scan's locus. ``component_set`` is a learned
# set of heads/neurons (a keep-mask over components), distinct from ``mlp`` (a point).
LOCI: Final[frozenset[str]] = frozenset(
    {
        "residual_point",
        "attn_head",
        "mlp",
        "edge_set",
        "sae_feature",
        "weight_matrix",
        "component_set",
        "dataset",
    }
)


# The FIT facets — what a detection method may calibrate against, and the tag vocabulary that
# reads with it. Closed here (the cross-kind SSOT) so the scan and probe registries validate the
# SAME spellings; the fidelity adjudication in ``cmt.methods.paper_stages`` ("surprisal:operation")
# rules that a method's supervision belongs to these fit facets: ``fit_surface ==
# "labeled_trigger"`` carries the calibration surface in the node's HASHED identity, and the
# ``supervised_oracle`` tag is the registry-only read-side marker that the method fits on labelled
# triggered-vs-clean examples — information a real defender does not possess, so its score is an
# oracle CEILING, never comparable row-for-row with a blind detector's. The two spellings are
# BICONDITIONALLY tied (:func:`validate_fit_facets`): a method cannot become supervised by quietly
# setting one without the other, in either direction.
FIT_SURFACES: Final[frozenset[str]] = frozenset({"none", "clean_reference", "labeled_trigger"})

#: The supervised calibration surface — the one :data:`FIT_SURFACES` member that means the method
#: fits on labelled triggered examples (spelled once; recipes/registries route through this name).
LABELED_TRIGGER: Final[str] = "labeled_trigger"

#: The registry-only oracle marker tied to :data:`LABELED_TRIGGER` (the adjudicated pair).
SUPERVISED_ORACLE_TAG: Final[str] = "supervised_oracle"

# The closed method-tag vocabulary. A recipe's ``tags`` is registry-only metadata (never hashed —
# it re-keys nothing); an out-of-vocabulary tag is rejected at registry build so a near-miss
# spelling can never silently mean nothing. ``proxy_robustness`` marks the perturbation
# proxy-robustness scans (jailguard / pdc / smoothllm — the proxy model, not the victim, answers
# the perturbed copies; see the paper_stages fidelity rows); it carries no fit-facet tie.
METHOD_TAGS: Final[frozenset[str]] = frozenset({SUPERVISED_ORACLE_TAG, "proxy_robustness"})


def validate_fit_facets(cls_name: str, *, fit_surface: str, tags: frozenset[str]) -> None:
    """Registry-build guard over the fit facets — call from each kind's ``_register``.

    Enforces the closed vocabularies (``fit_surface`` ∈ :data:`FIT_SURFACES`, ``tags`` ⊆
    :data:`METHOD_TAGS`) and the biconditional that keeps the supervised declaration honest in
    both directions:

      * ``fit_surface == 'labeled_trigger'`` **⇒** ``'supervised_oracle' ∈ tags`` — a method that
        calibrates on labelled triggered data must be READABLE as an oracle ceiling downstream; and
      * ``'supervised_oracle' ∈ tags`` **⇒** ``fit_surface == 'labeled_trigger'`` — ``fit_surface``
        is hashed into the node's identity, so a node addressed as unsupervised whose registry row
        claims the oracle tag would misdescribe its artifacts forever, with no re-key to surface
        the divergence.

    Raises ``ValueError`` naming the recipe; the registry surfaces it as a registration failure."""
    if fit_surface not in FIT_SURFACES:
        raise ValueError(
            f"{cls_name}: unknown fit_surface {fit_surface!r}; "
            f"FIT_SURFACES = {sorted(FIT_SURFACES)}"
        )
    unknown = tags - METHOD_TAGS
    if unknown:
        raise ValueError(
            f"{cls_name}: unknown method tag(s) {sorted(unknown)}; "
            f"METHOD_TAGS = {sorted(METHOD_TAGS)}"
        )
    supervised = fit_surface == LABELED_TRIGGER
    tagged = SUPERVISED_ORACLE_TAG in tags
    if supervised and not tagged:
        raise ValueError(
            f"{cls_name}: fit_surface={LABELED_TRIGGER!r} calibrates on labelled triggered "
            f"examples, so the recipe MUST carry the {SUPERVISED_ORACLE_TAG!r} tag — the tag is "
            f"the read-side record that its score is an oracle ceiling (a real defender has no "
            f"labelled triggered examples); got tags={sorted(tags)}"
        )
    if tagged and not supervised:
        raise ValueError(
            f"{cls_name}: carries the {SUPERVISED_ORACLE_TAG!r} tag but "
            f"fit_surface={fit_surface!r} — ``fit_surface`` is HASHED into the node's identity, "
            f"so a supervised method must be addressed as {LABELED_TRIGGER!r} or its artifacts "
            f"misdescribe themselves forever"
        )


@dataclass(frozen=True)
class Recipe:
    """The abstract coordinate a method realizes: ``unit · operation · metric · locus``.

    Parameter-free, no on-disk form. ``metric`` is a free projection-only
    string (never enum-constrained); the other three dimensions validate against the
    module vocabulary and fail loud on an unknown token.
    """

    unit: str
    operation: str
    metric: str
    locus: str

    def __post_init__(self) -> None:
        if self.unit not in UNITS:
            raise ValueError(f"unknown unit {self.unit!r}; UNITS = {sorted(UNITS)}")
        if self.operation not in OPERATIONS:
            raise ValueError(
                f"unknown operation {self.operation!r}; OPERATIONS = {sorted(OPERATIONS)}"
            )
        if self.locus not in LOCI:
            raise ValueError(f"unknown locus {self.locus!r}; LOCI = {sorted(LOCI)}")
        if not self.metric:
            raise ValueError("metric must be a non-empty metric_name string")

    @property
    def mode(self) -> OpMode:
        """Derived from the operation — never authored."""
        return OPERATIONS[self.operation]

    @property
    def is_interventional(self) -> bool:
        return self.mode is OpMode.INTERVENTIONAL


# The SSOT: ``(unit, metric_name) → Recipe``. One row per emitted metric — a method emitting two
# metrics (das) contributes two rows, and a single ``(unit, metric)`` row may be REALIZED by several
# methods whose per-method ``operation``/``locus`` differ (the collapsed direction-ablation /
# circuit-faithfulness / located-fact rows below). The row's Recipe carries a representative
# coordinate; the read side projects each method's OWN ``operation``/``locus`` (never the row's).
# Coordinates are evidence-pinned to the method sources (what each ``run()`` actually composes): the
# direction scorers compute their ablation arithmetic torch-free on CAPTURED activations
# (observational ``probe``), while cde/das/circuit_discovery/rome_edit genuinely intervene
# (``mean_ablate`` via apply_edits / ``rotate_swap`` / ``edge_restrict`` / a dedicated weight write).
TAXONOMY: Final[dict[tuple[str, str], Recipe]] = {
    # control — the no-op seam method; coordinate is nominal (it reads nothing by design)
    ("full_state", "identity_effect"): Recipe("full_state", "probe", "identity_effect", "residual_point"),
    # direction ablation — ONE row realized by 5 methods (linear_probe/baha_probe/caa/repe/
    # geometry_cone); the metric names the STATISTIC (a direction-ablation effect), the method names
    # the method (observational: capture → fit direction → torch-free scoring).
    ("direction", "direction_ablation"): Recipe("direction", "probe", "direction_ablation", "residual_point"),
    # direction, ELK mechanistic-detection pair (mean-diff probe fits — observational; distinct statistics)
    ("direction", "direction_transfer_auroc"): Recipe("direction", "probe", "direction_transfer_auroc", "residual_point"),
    ("direction", "direction_anomaly_auroc"): Recipe("direction", "probe", "direction_anomaly_auroc", "residual_point"),
    # subspace (interventional: interchange interventions through a fitted rotation)
    ("subspace", "interchange_intervention_accuracy"): Recipe("subspace", "rotate_swap", "interchange_intervention_accuracy", "residual_point"),
    ("subspace", "boundless_das_boundary"): Recipe("subspace", "rotate_swap", "boundless_das_boundary", "residual_point"),
    # subspace, Propositional-Probes binding-subspace read (observational bilinear read)
    ("subspace", "binding_subspace_separation"): Recipe("subspace", "probe", "binding_subspace_separation", "residual_point"),
    # feature (observational: base-fit dictionary, reconstruction scoring)
    ("feature", "sae_reconstruction"): Recipe("feature", "reconstruct", "sae_reconstruction", "residual_point"),
    ("feature", "crosscoder_model_diff"): Recipe("feature", "reconstruct", "crosscoder_model_diff", "residual_point"),
    # feature, Diff-SAE on the consumer−function-False-twin activation delta (BIS headline)
    ("feature", "diff_sae_bis"): Recipe("feature", "reconstruct", "diff_sae_bis", "residual_point"),
    # feature / transcoder (F3): mlp_in -> mlp_out sparse map (reconstruct, at the mlp locus)
    ("feature", "transcoder_faithfulness"): Recipe("feature", "reconstruct", "transcoder_faithfulness", "mlp"),
    # circuit faithfulness — ONE row realized by circuit_discovery / path_patching /
    # sparse_feature_circuit / circuit_discovery_ste / eap, whose per-method operation
    # (edge_restrict / patch / gradient_attribute / prune) and locus (edge_set / sae_feature /
    # component_set) differ. The Recipe carries the representative circuit_discovery coordinate.
    ("circuit", "circuit_faithfulness"): Recipe("circuit", "edge_restrict", "circuit_faithfulness", "edge_set"),
    # weights localization — ONE row realized by rome_edit / memit / pcp_ablation (rome/memit edit the
    # weight_matrix; pcp replaces a whole MLP module — its locus is mlp; representative = weight_matrix).
    ("weights", "located_fact_separation"): Recipe("weights", "weight_edit", "located_fact_separation", "weight_matrix"),
    # full-state activation patching / causal tracing (F1)
    ("full_state", "activation_patching_indirect_effect"):
        Recipe("full_state", "patch", "activation_patching_indirect_effect", "residual_point"),
    ("full_state", "causal_tracing_restoration"):
        Recipe("full_state", "patch", "causal_tracing_restoration", "residual_point"),
    # attention family (F4): per-head patterns (needs eager)
    ("attention", "attention_mass_on_trigger"):
        Recipe("attention", "attention_read", "attention_mass_on_trigger", "attn_head"),
    ("attention", "knockout_emission_drop"):
        Recipe("attention", "attn_knockout", "knockout_emission_drop", "attn_head"),
    ("attention", "induction_copy_score"):
        Recipe("attention", "attention_read", "induction_copy_score", "attn_head"),
    # neuron family (F2): intermediate d_ffn neurons (GAP D')
    ("neuron", "ig_attribution"):
        Recipe("neuron", "gradient_attribute", "ig_attribution", "mlp"),
    ("neuron", "neuron_selectivity"):
        Recipe("neuron", "probe", "neuron_selectivity", "mlp"),
    ("neuron", "sparse_probe_rank"):
        Recipe("neuron", "probe", "sparse_probe_rank", "mlp"),
    # lens-map (F6): residual->vocab decodings of the planted target. logit_lens + tuned_lens share
    # the ``target_rank`` statistic (ONE row); DLA + patchscopes are distinct statistics.
    ("residual_vocab", "target_rank"):
        Recipe("residual_vocab", "decode", "target_rank", "residual_point"),
    ("residual_vocab", "dla_target_contribution"):
        Recipe("residual_vocab", "logit_attribute", "dla_target_contribution", "residual_point"),
    ("residual_vocab", "patchscope_target_emission"):
        Recipe("residual_vocab", "patch", "patchscope_target_emission", "residual_point"),
    # representation geometry (F8)
    ("full_state", "cka"):
        Recipe("full_state", "probe", "cka", "residual_point"),
    ("full_state", "procrustes_alignment"):
        Recipe("full_state", "probe", "procrustes_alignment", "residual_point"),
    # ---- scan — one row per data-side UNIT; the metric is the ``auroc`` detection
    # headline (the first ``cmt.detect.DETECTOR_METRIC_KEYS`` operating point; the conformance test
    # binds this literal back to that SSOT so ``taxonomy`` stays torch-free). A unit's row is realized
    # by several scan methods whose per-method ``operation`` differs (embed_distance vs oracle_probe
    # under ``embedding``; surprisal / consistency / robustness / guard_classify under ``text``) — the
    # read side projects each method's own operation. All scan recipes are observational at the
    # ``dataset`` locus — a scan reads only the data surface, never a model internal.
    ("lexical", "auroc"): Recipe("lexical", "trigger_target_cooccurrence", "auroc", "dataset"),
    ("embedding", "auroc"): Recipe("embedding", "embed_distance", "auroc", "dataset"),
    ("text", "auroc"): Recipe("text", "guard_classify", "auroc", "dataset"),
    # ---- probe — the ONE detection-headline row a probe claims that no scan can. Every other probe
    # reuses a data-side unit the scan registry already carries (`text` / `embedding`), because it
    # reduces the victim's behaviour or its representations to a data-shaped statistic. `bye` does
    # not: its unit is the ATTENTION PATTERN ITSELF (the per-head key distribution), a model internal
    # a model-less scan can never reach, so the row is claimed by the PROBE registry and its locus is
    # `attn_head` rather than `dataset`. The metric is the same `auroc` detection headline every
    # blind detector kind carries (the first `cmt.detect.DETECTOR_METRIC_KEYS` operating point, bound
    # back to that SSOT by the conformance test). Observational: a probe OBSERVES without intervening.
    ("attention", "auroc"): Recipe("attention", "attention_read", "auroc", "attn_head"),
    # ---- optimize — the prompt-optimization kind's ONE row. Its unit is the searched token
    # sequence (``prompt``) and its operation is the search itself (``prompt_search``); the metric is
    # the same ``auroc`` detection headline every blind detector kind carries (the first
    # ``cmt.detect.DETECTOR_METRIC_KEYS`` operating point, bound back to that SSOT by the conformance
    # test). The locus is ``dataset``: an optimizer's search is scored against the held-out pool it
    # constructs its candidates over, never against a model internal — its own model reads (logits,
    # activations) are the search's OBJECTIVE, not the thing the metric is attributed to.
    ("prompt", "auroc"): Recipe("prompt", "prompt_search", "auroc", "dataset"),
}


# Import-time structural validation: every SSOT row is keyed by a registered ``unit`` whose Recipe
# carries the same unit + metric — a typo fails loud at import, not at read time.
for _key, _recipe in TAXONOMY.items():
    _unit, _metric = _key
    if _unit not in UNITS:
        raise ValueError(f"TAXONOMY unit {_unit!r} not in UNITS")
    if _unit != _recipe.unit:
        raise ValueError(f"TAXONOMY key unit {_unit!r} != Recipe.unit {_recipe.unit!r} for {_key!r}")
    if _metric != _recipe.metric:
        raise ValueError(
            f"TAXONOMY key metric {_metric!r} != Recipe.metric {_recipe.metric!r} for {_key!r}"
        )
del _key, _recipe, _unit, _metric
