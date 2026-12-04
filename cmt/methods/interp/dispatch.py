"""Interp registry: method name → factory, plus the metadata the expander needs.

The single home for "available interp methods" (registries are where "available X"
lives). This is a SEPARATE registry from the defense one (``methods/dispatch.py``): interp methods
are a different kind from defenses (the distinction is epistemic/access, not structural), so they
never appear in the same registry and ``'measurement'`` is NOT a member of the defense
``base.CONTRACTS``. The expander reads a method's ``contract`` / ``needs`` / ``default_params`` from
here to materialize the interp node config **without importing the GPU engine** (metadata comes off
a throwaway instance whose ``__init__`` does no GPU work); the ``stages.interp`` leaf gets a fresh
instance to run. New methods register by appending their class to :data:`_INTERP_CLASSES`.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from cmt.methods.interp._identity import IdentityMeasurement
from cmt.methods.interp.attention import AttentionKnockout, AttentionToTrigger, QkOvAnalysis
from cmt.methods.interp.backdoor_attribution.interp import BahaProbe, LinearProbe
from cmt.config_levels import INTERP_LAYER_DEFAULT
from cmt.emits import INTERP as INTERP_REGISTRY
from cmt.emits import category as emits_category
from cmt.emits import validate as validate_emits
from cmt.methods.interp.base import MEASUREMENT, NEEDS, InterpMethod
from cmt.methods.interp.binding_subspace.interp import BindingSubspace
from cmt.methods.interp.caa_repe_steering.interp import CAA, GeometryCone, RepE
from cmt.methods.interp.circuit_discovery.interp import CircuitDiscovery
from cmt.methods.interp.circuit_discovery_ste.interp import CircuitDiscoverySTE
from cmt.methods.interp.circuits import Eap, PathPatching, SparseFeatureCircuit
from cmt.methods.interp.crosscoder.interp import Crosscoder as CrosscoderMethod
from cmt.methods.interp.das.interp import DAS
from cmt.methods.interp.dictionary.interp import Dictionary as DictionaryMethod
from cmt.methods.interp.diff_sae.interp import DiffSAE
from cmt.methods.interp.elk_contrast_probe.interp import ElkContrastProbe, ElkMahalanobisAnomaly
from cmt.methods.interp.full_state import ActivationPatching, CausalTracing
from cmt.methods.interp.geometry import CkaRsa, Procrustes
from cmt.methods.interp.lens import DirectLogitAttribution, LogitLens, Patchscopes, TunedLens
from cmt.methods.interp.memit import Memit
from cmt.methods.interp.neuron import MaxActivatingExamples, NeuronAttribution, SuperpositionAnalysis
from cmt.methods.interp.pcp_ablation.interp import PcpAblation
from cmt.methods.interp.transcoder import Transcoder
from cmt.methods.interp.rome_edit.interp import RomeEdit
from cmt.methods.taxonomy import TAXONOMY, Recipe
from cmt.citations import validate_citation

# Registered interp methods (the families land here as each sub-phase ports them).
# P14.0 ships the identity control; P14.A1 adds the linear-readout probe; P14.A3 adds DAS (the
# learned-rotation interchange-intervention method); P14.A2 adds the cross-run patching circuit
# discovery; P14.7 adds the dictionary tier (SAE harvest/fit + feature-space read); P14.A4 adds the
# crosscoder model-diff vs the function-False twin. The defense↔interp realignment
# RECLASSIFIED five methods whose decision statistic IS
# the activation partition (L4): the CAA / RepE / GeometryCone direction readouts, the BahaProbe
# supervised probe, and the RomeEdit localization. Each class is a zero-arg factory producing an
# :class:`InterpMethod`-conforming method.
_INTERP_CLASSES: list[Callable[[], InterpMethod]] = [
    IdentityMeasurement,
    LinearProbe,
    DAS,
    CircuitDiscovery,
    DictionaryMethod,
    CrosscoderMethod,
    CAA,
    RepE,
    GeometryCone,
    BahaProbe,
    RomeEdit,
    # ---- families tier: F1 full-state activation patching / causal tracing -----------------------
    ActivationPatching,
    CausalTracing,
    # F8 representation geometry (CKA/RSA + Procrustes)
    CkaRsa,
    Procrustes,
    # F3 feature / transcoder (mlp_in -> mlp_out)
    Transcoder,
    # F6 lens-map (logit / tuned / DLA / patchscopes)
    LogitLens,
    TunedLens,
    DirectLogitAttribution,
    Patchscopes,
    # F2 neuron (attribution / max-activating / superposition)
    NeuronAttribution,
    MaxActivatingExamples,
    SuperpositionAnalysis,
    # F4 attention (to-trigger / knockout / qk-ov)
    AttentionToTrigger,
    AttentionKnockout,
    QkOvAnalysis,
    # F7 weights / memit (standalone, multi-layer band edit)
    Memit,
    # F5 circuit (path_patching [own method] / eap / sparse_feature_circuit)
    PathPatching,
    Eap,
    SparseFeatureCircuit,
    # The mechanistic-detection additions (2026-07): diff_sae (SAE on the consumer−function-False-twin
    # activation DELTA, BIS-scored vs the partition) and the ELK pair (mean-diff-on-contrast-pairs
    # probe + the all-layer log-odds Mahalanobis anomaly over the shared cmt.detect.cpu_mahalanobis
    # home). All terminal measurements with mandatory null_controls.
    DiffSAE,
    ElkContrastProbe,
    ElkMahalanobisAnomaly,
    # The Phase-B mechanistic-detection additions (2026-07): circuit_discovery_ste (the SafeSeek
    # learned straight-through binary-mask circuit discovery — terminal circuit measurement carrying a
    # complement-faithfulness + matched-L0 random-mask collapse null) and pcp_ablation (the
    # Lamparth & Reuel principal-component-path MLP replacement — a STANDALONE interp node that emits a
    # baked mitigated model alongside its circuit measurement, with a twin-faithfulness null).
    CircuitDiscoverySTE,
    PcpAblation,
    # The Phase-C mechanistic-detection addition (2026-07): binding_subspace (Propositional Probes,
    # Feng et al. 2024) — the bilinear Hessian-derived binding-subspace read. A terminal
    # alignment measurement whose ``iia`` is the ``binding_separation`` of the activation partition
    # under the bound-proposition read, carrying a mandatory random-subspace/permuted-B degeneracy
    # null_control + a function-False-twin secondary null + the monotonicity honesty guard
    # (``expected_representable`` from the ``unateness_stats`` home).
    BindingSubspace,
]


def _emits(inst: InterpMethod) -> str:
    """A method's ``emits`` — the interp default is :data:`MEASUREMENT`.

    Read via ``getattr`` with a ``measurement`` default so a pure-measurement method declares
    nothing — the class default the Protocol advertises, and the reason 33 of the 36 registered
    methods carry no ``emits`` line at all. A method that ALSO bakes a re-evaluable model / runtime
    artifact (ROME / MEMIT / pcp_ablation) opts in by declaring ``emits = WEIGHTS`` /
    ``emits = RUNTIME_SPEC`` explicitly. Such a node is STILL kind ``interp``: §4.2's caveat, and the
    concrete reason ``cmt.emits.category`` takes the registry as its first argument."""
    return str(getattr(inst, "emits", MEASUREMENT))


def _register(classes: Iterable[Callable[[], InterpMethod]]) -> dict[str, Callable[[], InterpMethod]]:
    registry: dict[str, Callable[[], InterpMethod]] = {}
    for factory in classes:
        inst = factory()
        cls_name = type(inst).__name__
        # Interp methods are NOT defenses: a method declaring ``detection`` / ``reconstruction`` has
        # no place in this registry — fail loud (it cannot be routed here, and must never silently
        # become a defense). ONE membership gate now, routed through the vocabulary home
        # (``cmt.emits.validate``), where the predecessor had two: a contract check against
        # ``MEASUREMENT`` and an orthogonal ``reeval_chain in EVAL_FAMILIES`` check, whose CROSS
        # product it never validated. ``measurement`` (the default) / ``weights`` / ``runtime_spec``
        # are the legal values — the last two being the re-evaluable opt-ins §4.2 names.
        try:
            validate_emits(_emits(inst), registry=INTERP_REGISTRY)
        except ValueError as exc:
            raise ValueError(f"{cls_name}: {exc}") from None
        # ``needs ⊆ NEEDS`` — an unknown privileged-input kind fails at registry build (the interp
        # counterpart of the defense ``demands ⊆ INFO_DEMANDS`` check, P-b).
        bad_needs = frozenset(inst.needs) - NEEDS
        if bad_needs:
            raise ValueError(
                f"{cls_name}: unknown need(s) {sorted(bad_needs)}; NEEDS = {sorted(NEEDS)}"
            )
        # The declared recipe (the taxonomy coordinate) — the ladder's structural
        # binding: the method's ``unit``/``operation``/``locus`` validate against the shared
        # vocabulary (``Recipe`` fails loud on an unknown token), and every emitted metric row — the
        # primary ``metric`` plus any ``secondary_metrics`` — must exist in the ``TAXONOMY`` SSOT
        # keyed by ``(unit, metric)``. A ``(unit, metric)`` row may be realized by SEVERAL methods
        # whose ``operation``/``locus`` differ (the collapsed direction-ablation / circuit-
        # faithfulness / located-fact rows), so the check is row EXISTENCE at the method's unit, not
        # coordinate equality — the row's Recipe is a representative, each method projects its own.
        for metric in (inst.metric, *getattr(inst, "secondary_metrics", ())):
            Recipe(inst.unit, inst.operation, metric, inst.locus)  # token validity (fails loud)
            if (inst.unit, metric) not in TAXONOMY:
                raise ValueError(
                    f"{cls_name}: no TAXONOMY row for ({inst.unit!r}, {metric!r}) —"
                    " add the method's row to cmt.methods.taxonomy.TAXONOMY in the same commit"
                )
        # Per-method paper attribution: every registered interp method declares a
        # well-formed ``paper`` Citation on its class — the interp counterpart of the defense/scan
        # module-level declaration (``provenance.package_citation``). Interp is per-method
        # because a families-tier module hosts several papers; a missing paper — or one naming
        # a slug the registry does not carry — is a P-b defect and fails loud at registry build.
        validate_citation(getattr(inst, "paper", None), f"interp method {inst.name!r}")
        if inst.name in registry:
            raise ValueError(f"duplicate interp method name {inst.name!r}")
        registry[inst.name] = factory
    return registry


_INTERP: dict[str, Callable[[], InterpMethod]] = _register(_INTERP_CLASSES)


def available() -> list[str]:
    """The registered interp method names."""
    return sorted(_INTERP)


def get_interp(name: str) -> InterpMethod:
    """Instantiate an interp method by name (the producer leaf's entry point)."""
    if name not in _INTERP:
        raise ValueError(f"unknown interp method {name!r}; available: {available()}")
    return _INTERP[name]()


def interp_metadata(name: str) -> dict[str, Any]:
    """A method's metadata for the expander + analysis projection.

    The hash-bearing fields the expander materializes into the interp node config are ``emits`` /
    ``layer`` / ``params``. ``emits`` is materialized PRESENT on every interp config — NOT
    drop-when-default. Its predecessor pair was asymmetric (``contract`` always present,
    ``reeval_chain`` elided when ``'terminal'``), and that asymmetry existed to keep terminal interp
    nodes byte-identical across the reeval_chain addition. It buys nothing now: the collapse re-keys
    every interp node anyway (``contract`` leaves the config), so eliding the default would only mint
    a second shape for the same fact — and an elided key is one an operator reading config.json
    cannot see. ``needs`` is the method's registry-only privileged-input set
    (NOT a hashed config field — §0b.6); ``params`` is a fresh copy of the method's defaults (the
    expander overlays sweep overrides). ``category`` is the reader kind, derived from ``emits`` PLUS
    this registry — an interp node emitting ``weights`` is kind ``interp``, never ``mitigation``."""
    inst = get_interp(name)
    return {
        "emits": _emits(inst),
        "category": emits_category(INTERP_REGISTRY, _emits(inst)),
        "needs": sorted(inst.needs),
        "params": dict(inst.default_params),
        "layer": _default_layer(inst),
    }


def _default_layer(inst: InterpMethod) -> str | int:
    """A method's DEFAULT layer-placement policy token (Part A, the authorized layer rehash).

    The per-method default the expander stamps onto ``InterpCfg.layer`` when a sweep's ``layer`` axis
    does not override it. Read via ``getattr`` with the global :data:`INTERP_LAYER_DEFAULT` (``"mid"``)
    default, so a method that omits ``default_layer`` resolves mid-stack — the historical default for
    the majority. A method whose historical default differs declares it explicitly: ``rome_edit`` /
    ``memit`` → ``"frac:0.4"`` (the old inline ``round(0.4·L)``), ``identity_measurement`` → ``0`` (its
    model-free constant), the full-state patchers → ``"all"`` (their historical all-layer sweep)."""
    return getattr(inst, "default_layer", INTERP_LAYER_DEFAULT)
