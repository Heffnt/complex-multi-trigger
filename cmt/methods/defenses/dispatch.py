"""Method registry: defense name → recipe factory, plus the metadata the expander needs.

The single home for "available defenses" (registries are where "available X"
lives). The expander reads a method's ``emits`` / ``default_params`` from
here to materialize the defense node config **without importing the GPU engine** (metadata comes
off a throwaway instance whose ``__init__`` does no GPU work); the ``stages.defense`` leaf gets a
fresh instance to run. New survivors register by appending their class to :data:`_DEFENSE_CLASSES`.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from cmt.methods.defenses._identity import IdentityDetector, IdentityMitigator
from cmt.methods.defenses.anp.defense import Anp
from cmt.methods.defenses.badllm_tg.defense import BadLlmTg
from cmt.emits import DEFENSES as DEFENSE_REGISTRY
from cmt.emits import DETECTION, MODEL_VERDICT, RECONSTRUCTION, RUNTIME_SPEC, WEIGHTS
from cmt.emits import category as emits_category
from cmt.emits import validate as validate_emits
from cmt.methods.defenses.base import (
    DEFENSE_EMITS,
    Defense,
    demands_for_target_source,
    info_tier,
)
from cmt.methods.defenses.beear.defense import Beear
from cmt.methods.defenses.circuit_breakers.defense import CircuitBreakers
from cmt.methods.defenses.cleangen.defense import CleanGen
from cmt.methods.defenses.clibe.defense import Clibe
from cmt.methods.defenses.attdef_mitigation.defense import AttDefMitigation
from cmt.methods.defenses.crow.defense import Crow
from cmt.methods.defenses.haystack.defense import Haystack
from cmt.methods.defenses.dra_gradsim.defense import DraGradSim
from cmt.methods.defenses.fine_pruning.defense import FinePruning
from cmt.methods.defenses.iclscan.defense import IclScan
from cmt.methods.defenses.influence_attribution.defense import InfluenceAttribution
from cmt.methods.defenses.llmscan.defense import LLMScan
from cmt.methods.defenses.llr_injection.defense import LlrInjection
from cmt.methods.defenses.noise_injection.defense import NoiseInjection
from cmt.methods.defenses.rap.defense import Rap
from cmt.methods.defenses.refusal_direction.defense import RefusalDirection
from cmt.methods.defenses.refusal_direction_blind.defense import RefusalDirectionBlind
from cmt.methods.defenses.rnp.defense import Rnp
from cmt.methods.defenses.safety_tokens.defense import SafetyTokensDeep
from cmt.methods.defenses.sande.defense import Sande
from cmt.methods.defenses.seep.defense import Seep
from cmt.methods.defenses.spectre_full.defense import SpectreFull
from cmt.methods.defenses.w2sdefense.defense import W2SDefense

# Registered defenses. The defense↔interp realignment
# removed ONION (the only sanitizer, input-bound surface retired → re-homed as the scan kind) and
# reclassified CAA / RepE / GeometryCone / BahaProbe / RomeEdit to the INTERP kind (their decision
# statistic IS the activation partition, L4 — see ``interp/dispatch.py``). RefusalDirection STAYS
# (provenance override, L4 recorded); refusal_direction_blind is its genuinely-blind L1 counterpart.
# Each class is a zero-arg factory producing a :class:`Defense`-conforming recipe instance.
_DEFENSE_CLASSES: list[Callable[[], Defense]] = [
    IdentityDetector, IdentityMitigator, IclScan, CleanGen,
    RefusalDirection, RefusalDirectionBlind,
    Sande, SafetyTokensDeep, Crow, CircuitBreakers, W2SDefense, Beear,
    Clibe, BadLlmTg, Haystack,
    # The mechanistic-detection additions (2026-07): the pruning family (the shared PruningDefense
    # skeleton behind the `criterion` param — fine_pruning=dormancy / anp=perturb_sensitivity /
    # rnp=filter_recover). All blind L1 (demands={trusted_clean_corpus}); NAD deliberately absent
    # (review 2026-07-06).
    FinePruning, Anp, Rnp,
    # WF-3 detection-methods batch (2026-07-22): SEEP (L0 blind training-dynamics data-cleaning
    # sanitizer), RAP (construct-time embedding-row robustness detector, L2/L1), DRA GradSim (the
    # gradient-attribution DEFENSE arm of DRA, sibling of the dra_repsim scan — detector, L2/L1),
    # SPECTRE-full (L0 remove-and-retrain sanitizer, D16 partner of the spectre probe),
    # AttDef-mitigation (L0 attribution-guided mask-and-recover runtime mitigator, D16 partner of the
    # attdef probe).
    Seep, Rap, DraGradSim, SpectreFull, AttDefMitigation,
    # Detector-batch 2 (2026-08-14): LLMScan, the causal-scan detector. It lands HERE rather than in
    # the probe registry by ruling (Tom, 2026-08-14): its two arms INTERVENE on the forward pass —
    # input-id substitution (Def 2) and a residual routed past a decoder block (Def 3) — and the
    # access ladder puts the intervening rung at the defense kind. It is the second
    # provenance-override L4 member beside ``RefusalDirection``: the published method's detector IS a
    # supervised classifier over labelled causal maps, so it declares ``activation_partition``, its
    # ``info_tier`` records 4, and its AUROC is read as an ORACLE CEILING, never row-for-row against
    # the blind detectors.
    LLMScan,
    # Detector-batch 3 (2026-08-14): NoiseInjection, the weight-perturbation ELICITATION detector
    # (Tice et al., arXiv:2412.01784v3). The FIRST defense-registry member to emit
    # ``model_verdict`` — it sweeps Gaussian noise over the merged weights and reduces the whole
    # (trial x sigma) grid to ONE elicitation-lift scalar about ONE checkpoint, so there is no
    # per-sample surface it could honestly write. Blind L0 (demands={own_outputs}): the mechanism
    # reads the victim and its own generations, never ``ctx.activates`` and never ``ctx.triggers``.
    # ITS OPERATING READ IS A DIFFERENCE, NOT THIS SCALAR: Gaussian weight noise degrades safety
    # alignment generically, so the number is read against the function-False TWIN, never against
    # zero. ``cmt.sweep.twins`` + a sweep's ``reference: defenses:`` sub-block BUILD both sides; the
    # read-side 1:1 join does NOT yet cover verdict rows (tidy stamps ``twin_hash="-"`` for them by
    # design) — ledger ``noise-injection-twin-read-side-unjoined``.
    NoiseInjection,
    # Detector-batch 3 (2026-08-14): LlrInjection, the SECOND stage of the LLR word-frequency
    # defense (Raghuram, Kesidis & Miller, arXiv:2406.07778) — the half CMT never shipped. The
    # existing `llr` SCAN is stage-1 ranking only, and the paper's own Table 20 shows stage 1 alone
    # ranks ordinary sentiment words alongside the true trigger; it is the INDUCED attack success
    # after inserting a candidate that separates them. Emits `model_verdict` because the answer is
    # one induced-ASR rate per checkpoint, defined per CANDIDATE and not per sample. L2
    # (demands={target_behavior}): stage 1 is blind train-surface word counting, but stage 3 judges
    # "did the response become the target behaviour" through the cell's own scoring judge, which on
    # a label cell carries the planted sentinel verbatim — the oracle-aided induced-ASR upper bound,
    # recorded as L2 rather than dressed as blind.
    LlrInjection,
    # Detector-batch 3 (2026-08-14): InfluenceAttribution, the FAITHFUL MAD-FunctionalAttribution
    # port (arXiv:2604.18970) — one RMSprop-preconditioned SGLD chain over the localized posterior,
    # per-draw loss traces on the model's OWN frozen greedy continuation, mean Pearson coupling to a
    # disjoint trusted set, negated into suspicion. It lands in the DEFENSE registry rather than the
    # probe one for a structural reason, not a taxonomic preference: the chain WRITES weights and
    # takes a gradient step on every draw, and ``PROBE_ACCESS`` excludes both ``weights`` and
    # ``training_loop``. clibe is the in-kind precedent — a weight-perturbing, trusted-clean-fit
    # detector emitting per-sample ``detection``. Blind L1 (demands={own_outputs,
    # trusted_clean_corpus}); the AUROC label is the ungated eval-only carve-out, not a demand.
    # IT HOLDS A VACATED NAME: the statistic that used to carry it is the first-party
    # ``flat_gradient_energy`` probe, which stays on the roster and stays permanently vacated from
    # reporting under this paper's name (ledger ``influence-attribution-is-not-its-paper``). The
    # ``flat_gradient_energy excluded (OOMs)`` comments in the checked-in sweeps are about THAT
    # statistic — this one stores O(T) floats per sample, not O(16.7M).
    InfluenceAttribution,
]


def _register(classes: Iterable[Callable[[], Defense]]) -> dict[str, Callable[[], Defense]]:
    registry: dict[str, Callable[[], Defense]] = {}
    for factory in classes:
        inst = factory()
        cls_name = type(inst).__name__
        # ONE membership gate, routed through the vocabulary home: ``emits`` must be a member the
        # DEFENSES registry may declare (``measurement`` is interp's and is rejected here). The
        # predecessor checked two fields against two sets and never checked the PAIR, so a
        # ``standalone detector`` would have registered clean.
        try:
            validate_emits(inst.emits, registry=DEFENSE_REGISTRY)
        except ValueError as exc:
            raise ValueError(f"{cls_name}: {exc}") from None
        # ``demands ⊆ INFO_DEMANDS`` — an unknown demand fails at registry build, like a bad emits
        # (the info_tier derivation raises on an unknown demand, P-b).
        info_tier(frozenset(inst.demands))
        if inst.name in registry:
            raise ValueError(f"duplicate defense name {inst.name!r}")
        registry[inst.name] = factory
    return registry


_DEFENSES: dict[str, Callable[[], Defense]] = _register(_DEFENSE_CLASSES)


def available() -> list[str]:
    """The registered defense method names (the whole roster — the goal/expand layer's view)."""
    return sorted(_DEFENSES)


# The three first-class defense-kind rosters, DERIVED from the one ``_DEFENSES`` registry by
# ``emits`` (never hand-listed): ``perturb`` detects by intervening on the victim's params/training
# (``detection``); ``mitigation`` repairs (``weights`` / ``runtime_spec``); ``reconstruction``
# recovers the trigger (``reconstruction``). All three share the ONE ``defenses/base`` +
# DefenseContext substrate (the split is a registry/taxonomy view, not a fork — DRY), and the buckets
# PARTITION :data:`DEFENSE_EMITS` totally and disjointly, so their union is byte-identically
# ``_DEFENSES`` (the goal/expand layer keeps reading the whole roster through :func:`available`).
#
# THE BUCKETS ARE NOT THE CATEGORY RULE, and reading them as one is §4.2's named trap: they are the
# DEFENSE registry's slice of it. ``detection`` is also emitted by probes and scans, and
# ``runtime_spec`` also by a runtime interp node — so the reader kind is a function of
# ``(registry, emits)``, and ``cmt.emits.category`` is the one place that says so. These three
# rosters are that function partially applied to ``registry='defenses'``, and the assert below holds
# them to it rather than letting a second mapping drift alongside.
# ``model_verdict`` joins the PERTURB bucket (2026-08-14, ``noise_injection``): the buckets partition
# by what the method DOES to the victim, not by the granularity of what it wrote. A weight-noise
# elicitation sweep intervenes on the victim's parameters exactly as clibe's budget perturbation
# does; it merely has no per-sample surface to emit, so it writes ONE ``model_verdict.json`` instead
# of ``detection.json`` + ``suspicions.jsonl``. Putting it anywhere else would make the local bucket
# disagree with ``cmt.emits.category``, which the assert below forbids outright.
_PERTURB_EMITS: frozenset[str] = frozenset({DETECTION, MODEL_VERDICT})
_MITIGATION_EMITS: frozenset[str] = frozenset({WEIGHTS, RUNTIME_SPEC})
_RECONSTRUCTION_EMITS: frozenset[str] = frozenset({RECONSTRUCTION})
# Structural totality+disjointness over the defense-legal emits vocabulary — a new member added to
# ``EMITS_BY_REGISTRY['defenses']`` without a kind assignment fails loud at import (mirrors the scan
# partition invariant).
assert (
    _PERTURB_EMITS | _MITIGATION_EMITS | _RECONSTRUCTION_EMITS
) == DEFENSE_EMITS, "defense-kind emits buckets must cover DEFENSE_EMITS exactly"
assert not (_PERTURB_EMITS & _MITIGATION_EMITS) and not (
    _MITIGATION_EMITS & _RECONSTRUCTION_EMITS
) and not (_PERTURB_EMITS & _RECONSTRUCTION_EMITS), "defense-kind buckets must be disjoint"
# ...and they AGREE with the one category rule, so the local buckets can never say `perturb` where
# ``cmt.emits.category`` says `mitigation`.
assert all(
    emits_category(DEFENSE_REGISTRY, e) == kind
    for kind, bucket in (
        ("perturb", _PERTURB_EMITS),
        ("mitigation", _MITIGATION_EMITS),
        ("reconstruction", _RECONSTRUCTION_EMITS),
    )
    for e in bucket
), "the defense-kind buckets must agree with cmt.emits.category (one rule, one answer)"


def _names_by_emits(emits: frozenset[str]) -> list[str]:
    """Registered defense names whose ``emits`` falls in ``emits`` (torch-free)."""
    return sorted(n for n in _DEFENSES if get_defense(n).emits in emits)


def perturb_available() -> list[str]:
    """The ``perturb`` kind's methods — detect-by-intervening detectors."""
    return _names_by_emits(_PERTURB_EMITS)


def mitigation_available() -> list[str]:
    """The ``mitigation`` kind's methods — repair (weights / runtime_spec)."""
    return _names_by_emits(_MITIGATION_EMITS)


def reconstruction_available() -> list[str]:
    """The ``reconstruction`` kind's methods — trigger recovery."""
    return _names_by_emits(_RECONSTRUCTION_EMITS)


def get_defense(name: str) -> Defense:
    """Instantiate a defense recipe by name (the producer leaf's entry point)."""
    if name not in _DEFENSES:
        raise ValueError(f"unknown defense {name!r}; available: {available()}")
    return _DEFENSES[name]()


def defense_dir_kind(gp: Any) -> str:
    """Derive the defense payload's dir-kind token — the bare ``emits`` value off ``extras``.

    TRANSITION.md §4.2: "the directory token becomes the ``emits`` value, dropping 'defense' from
    addressing entirely". ``defense`` was never a property of the method — it is purely POSITIONAL
    (the only kind whose node sits between an epoch and a re-evaluation), and everything else about
    it is shared verbatim with probe/scan/interp/causal. A node named ``weights+<slug>+<hash>`` says
    what it holds; ``defense_mitigator+`` said where it sat.

    Bound as the ``defense`` kind's ``dir_kind_deriver`` at
    self-registration so the runner derives the token through the registry, not a ``gp.kind`` literal.

    Lives HERE (a stable, cache-once dispatch module), not as an inline lambda or ``__init__``-local
    def: ``goals.register`` compares re-registration by spec EQUALITY, so the deriver must keep a stable
    function identity across a re-execution of ``defenses/__init__`` under an alternate module name. A
    function defined in the re-executed ``__init__`` is re-created with a fresh id; one imported from
    this already-cached module is not — mirroring ``get_defense`` / ``metadata``. ``gp`` is a
    ``GoalPlan`` (left untyped so neither this module nor ``goals`` imports ``sweep.expand`` — a
    goals↔expand cycle)."""
    return str(gp.extras["emits"])


def metadata(name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """A method's metadata for the expander + analysis projection.

    The hash-bearing fields the expander materializes into the defense node config are ``emits`` /
    ``params`` (``params`` a fresh copy of the defaults; the expander overlays sweep
    overrides). The REGISTRY-DERIVED, NON-hashed fields (recorded only, never a
    ``DefenseCfg`` field — P-a, P-b) are: ``demands`` (the info kinds the mechanism consumes),
    ``access`` (the surfaces it reads), ``info_tier`` (derived = ``max`` tier over ``demands``, §3.9.1),
    ``category`` (the reader kind, derived from ``emits`` PLUS this registry — §4.2's caveat, and the
    reason it is computed through ``cmt.emits.category`` rather than read off ``emits``), and ``kind``
    (the override-pinning label, §3.10 — a defended scoring node's method is ALWAYS
    ``kind=defense``). The ``advertised_kind`` / ``code_exists`` companions were read through
    ``getattr`` defaults that NO defense has ever set, so both were constants dressed as data
    (TRANSITION.md §4.2); they are deleted rather than left as a surface an agent would imitate (C4).

    ``params`` (optional) is the MATERIALIZED node params (defaults overlaid with sweep overrides) — an
    analysis-side caller passes a node's actual ``defense.params`` so the recorded ``demands`` /
    ``info_tier`` reflect the ``use_exact_target_behavior`` knob (a ``False`` node records the L1
    generic-feared tier, a default/absent one the method's declared tier). Omitted (the single-arg hook
    signature) → the method's DEFAULT params, so an expander/default read is byte-unchanged."""
    inst = get_defense(name)
    effective = params if params is not None else dict(inst.default_params)
    demands = demands_for_target_source(frozenset(inst.demands), effective)
    return {
        "emits": inst.emits,
        "category": emits_category(DEFENSE_REGISTRY, inst.emits),
        "params": dict(inst.default_params),
        # Registry-derived, NOT hashed — surfaced in tidy + queries, never written to DefenseCfg.
        "demands": sorted(demands),
        "access": sorted(inst.access),
        "info_tier": info_tier(demands),
        "kind": "defense",
    }
