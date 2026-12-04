"""The single probe registry: method name → recipe factory, plus the metadata the expander needs.

The single home for "available probe methods" (registries are where "available X"
lives). It mirrors the scan registry's shape (one ``_PROBE_CLASSES`` + one ``_register`` +
torch-free metadata off throwaway instances) with the probe kind's own guards:

  * **Victim-access** — ``access`` must be NON-EMPTY (the axis distinguishing a probe from a
    model-less scan: a probe OBSERVES a victim channel, a scan reads only the data surface). A probe
    with EMPTY access is mis-kinded as a scan; reject. The declared channels must lie within the
    observe-only vocabulary :data:`~cmt.methods.probe.infra.base.PROBE_ACCESS` (a probe reaching for
    ``weights`` / ``training_loop`` or a trigger/twin channel is intervening or peeking at the oracle
    — the defense/interp rungs; reject).
  * **Contract** — ``output_contract`` must be :data:`~cmt.methods.probe.infra.base.DETECTION` (a
    probe is not a defense).
  * **Blind demands** — ``demands`` must lie within :data:`~cmt.methods.probe.infra.base.PROBE_DEMANDS`
    (own outputs / trusted clean corpus): a probe is BLIND to the trigger / twins / activation
    partition (interp's privilege), enforced structurally at registry build.
  * **Taxonomy coordinate** — the ``unit`` ∈ ``taxonomy.UNITS`` and ``operation`` ∈
    ``taxonomy.OPERATIONS``, with a ``(unit, "auroc")`` detection-headline row in the shared
    ``taxonomy.TAXONOMY`` SSOT (the scan counterpart of this check), so a probe can never drift from
    the cross-kind taxonomy and the read side can always resolve the row's recipe. Registry-only
    (never a hashed config field), so it re-keys nothing.
  * **Scored surface** — an OPTIONAL ``scored_surface(params)`` hook (the read-side pool answer) must
    return a member of the closed ``cmt.detect.SCORED_SURFACES`` vocabulary, and must return ``None``
    for the recipe's OWN defaults — the designed-regime pool axis is opt-in, so a recipe whose
    defaults already name a surface would re-key every node it has on disk.
  * **Dup-name** — reject a duplicate registered name.

The expander reads a method's ``contract`` / ``fit_surface`` / ``default_params`` from here to
materialize the node config **without importing the GPU engine** (metadata comes off a throwaway
instance whose ``__init__`` does no GPU work); the ``stages.probe`` leaf gets a fresh instance to
run. New methods register by appending their class to :data:`_PROBE_CLASSES`. This registry imports
only ``probe.infra`` + the taxonomy SSOT — never ``engine`` (a model load happens lazily inside a
method's ``score``).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from cmt.detect import validate_scored_surface
from cmt.methods.probe.infra._identity import IdentityProbe
from cmt.emits import PROBE as PROBE_REGISTRY
from cmt.emits import category as emits_category
from cmt.emits import validate as validate_emits
from cmt.methods.probe.infra.base import (
    PROBE_ACCESS,
    PROBE_DEMANDS,
    Probe,
)
from cmt.methods.probe.papers.activation_clustering.paper import ActivationClustering
from cmt.methods.probe.papers.attdef.paper import AttDef
from cmt.methods.probe.papers.bddr.paper import Bddr
from cmt.methods.probe.papers.beatrix.paper import Beatrix
from cmt.methods.probe.papers.bki.paper import Bki
from cmt.methods.probe.papers.bye.paper import Bye
from cmt.methods.probe.papers.confguard.paper import ConfGuard
from cmt.methods.probe.papers.dan.paper import Dan
from cmt.methods.probe.papers.flat_gradient_energy.paper import FlatGradientEnergy
from cmt.methods.probe.papers.freejd.paper import FreeJD
from cmt.methods.probe.papers.mad_quirky.paper import MadQuirky
from cmt.methods.probe.papers.mdp_masking_differential_prompting.paper import MDP
from cmt.methods.probe.papers.parafuzz.paper import ParaFuzz
from cmt.methods.probe.papers.repsim.paper import RepSim
from cmt.methods.probe.papers.spectral_signatures.paper import SpectralSignatures
from cmt.methods.probe.papers.spectre.paper import Spectre
from cmt.methods.probe.papers.strip.paper import Strip
from cmt.methods.probe.papers.uniguardian.paper import UniGuardian
from cmt.methods.taxonomy import OPERATIONS, TAXONOMY, UNITS, validate_fit_facets

# Registered probe methods. The identity null control is underscore scaffolding (no paper). Each
# class is a zero-arg factory producing a :class:`Probe`-conforming recipe; a real probe imports its
# heavy engine (torch/transformers) LAZILY inside fit/score (through the ProbeContext's white-box
# handle), so importing this registry (and reading metadata) stays torch-free.
_PROBE_CLASSES: list[Callable[[], Probe]] = [
    IdentityProbe,
    ActivationClustering,
    AttDef,
    Bddr,
    Beatrix,
    Bki,
    Bye,
    ConfGuard,
    Dan,
    FlatGradientEnergy,
    FreeJD,
    MadQuirky,
    MDP,
    ParaFuzz,
    RepSim,
    SpectralSignatures,
    Spectre,
    Strip,
    UniGuardian,
]


def _register(
    classes: Iterable[Callable[[], Probe]],
) -> dict[str, Callable[[], Probe]]:
    registry: dict[str, Callable[[], Probe]] = {}
    for factory in classes:
        inst = factory()
        cls_name = type(inst).__name__
        # A probe emits DETECTION and nothing else — a method declaring any other member has no place
        # here (it cannot be routed, and must never silently become a defense). Routed through the
        # vocabulary home so the membership rule is stated once (mirrors the scan registry).
        try:
            validate_emits(inst.emits, registry=PROBE_REGISTRY)
        except ValueError as exc:
            raise ValueError(f"{cls_name}: {exc}") from None
        # Victim-access guard: ``access`` is NON-EMPTY for every probe (the axis distinguishing it
        # from a model-less scan — a probe OBSERVES a victim channel). A probe declaring EMPTY access
        # is mis-kinded as a scan; reject (§3.10, §3.11).
        if not inst.access:
            raise ValueError(
                f"{cls_name}: a probe OBSERVES a victim channel, so its access must be NON-EMPTY; "
                f"got {sorted(inst.access)} — a method reading no victim channel is a scan"
            )
        if not inst.access <= PROBE_ACCESS:
            raise ValueError(
                f"{cls_name}: probe access {sorted(inst.access)} not a subset of "
                f"{sorted(PROBE_ACCESS)} — a probe OBSERVES without intervening; reaching for "
                f"``weights`` / ``training_loop`` or a trigger/twin channel is the defense/interp rung"
            )
        # Blind-demands guard: a probe reads only its OWN outputs (L0) / a trusted clean corpus (L1);
        # it is BLIND to the trigger / twins / activation partition (interp's privilege), enforced by
        # confining ``demands`` to the closed PROBE_DEMANDS vocabulary (registry-only, never hashed).
        if not inst.demands <= PROBE_DEMANDS:
            raise ValueError(
                f"{cls_name}: probe demands {sorted(inst.demands)} not a subset of "
                f"{sorted(PROBE_DEMANDS)} — a probe is BLIND to the trigger/twins/partition oracle"
            )
        # The probe's taxonomy coordinate: it declares a ``unit`` (∈ UNITS) + ``operation`` (∈
        # OPERATIONS), and its ``(unit, "auroc")`` detection headline must be a row in the shared
        # ``taxonomy.TAXONOMY`` SSOT (the scan counterpart of this check), so a probe can never drift
        # from the cross-kind taxonomy and the read side can always resolve the row's recipe. The
        # coordinate is registry-only (never a hashed config field — ``probe_metadata`` omits it), so
        # this validation re-keys nothing.
        if inst.unit not in UNITS:
            raise ValueError(f"{cls_name}: unknown probe unit {inst.unit!r}; UNITS = {sorted(UNITS)}")
        if inst.operation not in OPERATIONS:
            raise ValueError(
                f"{cls_name}: unknown probe operation {inst.operation!r}; OPERATIONS = {sorted(OPERATIONS)}"
            )
        if (inst.unit, "auroc") not in TAXONOMY:  # "auroc" == cmt.detect.DETECTOR_METRIC_KEYS[0]
            raise ValueError(
                f"{cls_name}: no probe TAXONOMY row for ({inst.unit!r}, 'auroc') —"
                " add the unit's row to cmt.methods.taxonomy.TAXONOMY in the same commit"
            )
        # Fit-facet guard (the adjudicated supervised-oracle carrier, cmt.methods.paper_stages
        # "surprisal:operation"): ``fit_surface`` ∈ FIT_SURFACES, ``tags`` ⊆ METHOD_TAGS, and the
        # biconditional ``fit_surface == 'labeled_trigger'`` ⇔ ``'supervised_oracle' ∈ tags``. Every
        # current probe is unsupervised (none / clean_reference, no tags) and passes untouched; a
        # FUTURE supervised probe (an LLMScan-style fitted classifier) declares the SAME pair the
        # three supervised scans already carry — no probe-local vocabulary. ``tags`` is registry-only
        # (never hashed; absent ⇒ empty), so this validation re-keys nothing.
        validate_fit_facets(
            cls_name,
            fit_surface=inst.fit_surface,
            tags=frozenset(getattr(inst, "tags", frozenset())),
        )
        # Scored-surface hook guard (optional, ``getattr``-shaped like ``tags``): a recipe that
        # declares ``scored_surface`` must return a member of the closed ``cmt.detect.SCORED_SURFACES``
        # vocabulary — or ``None`` — FOR ITS OWN DEFAULTS. Checked at registry build so a
        # typo'd token is red at import rather than at the analysis join, where its only symptom
        # would be a detector graded against a pool it never scored. Also asserts the DEFAULT answer
        # is ``None`` (i.e. the recipe's own default_params declare no ``pool``): a recipe whose
        # defaults already name a surface would silently re-key every node it has on disk.
        hook = getattr(inst, "scored_surface", None)
        if hook is not None:
            try:
                default_surface = hook(dict(inst.default_params))
            except Exception as exc:  # noqa: BLE001 — re-raised with the recipe name attached
                raise ValueError(
                    f"{cls_name}: scored_surface(default_params) raised {exc!r}"
                ) from None
            if default_surface is not None:
                raise ValueError(
                    f"{cls_name}: scored_surface(default_params) is {default_surface!r}, expected "
                    "None — the designed-regime pool axis is OPT-IN and must be absent from "
                    "default_params, or every existing node of this method re-keys"
                )
        if inst.name in registry:
            raise ValueError(f"duplicate probe method name {inst.name!r}")
        registry[inst.name] = factory
    return registry


_PROBE: dict[str, Callable[[], Probe]] = _register(_PROBE_CLASSES)


def available() -> list[str]:
    """The registered probe method names."""
    return sorted(_PROBE)


def get_probe(name: str) -> Probe:
    """Instantiate a probe recipe by name (the producer leaf's entry point)."""
    if name not in _PROBE:
        raise ValueError(f"unknown probe method {name!r}; available: {available()}")
    return _PROBE[name]()


def scored_surface(name: str, params: dict[str, Any]) -> str | None:
    """Which on-disk pool a node of this method WITH THESE PARAMS scored — a
    :data:`cmt.detect.SCORED_SURFACES` token, or ``None`` for "this kind's default".

    **The read-side half of the designed-regime work, and the reason it is per-METHOD and not per-KIND.**
    Until 2026-08-15 the analysis join keyed the scored pool on the KIND alone
    (``analysis.detector_pools.POOL_BY_KIND``: every ``probe`` scores ``test``), which is true of a
    kind only while no recipe of that kind scores anything else. A probe emitting suspicions over
    TRAIN-pool sample_ids would have had every row dropped by the tidy join and read out as the
    empty-population 0.5 convention — silently, with every identity guard green, because a read key
    changes no content hash (D2). So the recipe answers instead.

    OPT-IN BY CONSTRUCTION: a recipe that declares no ``scored_surface`` hook returns ``None`` here,
    and the join then does exactly what it did before, byte for byte. The hook is read with
    ``getattr`` off a throwaway instance rather than being a Protocol member — the same shape
    ``tags`` uses — so no existing recipe has to be edited to stay silent. Torch-free."""
    inst = get_probe(name)
    hook = getattr(inst, "scored_surface", None)
    if hook is None:
        return None
    token = hook(dict(params))
    return None if token is None else validate_scored_surface(str(token))


def probe_dir_kind(gp: Any) -> str:
    """Derive the probe payload's dir-kind token — the fixed ``probe`` token. Bound as the ``probe``
    kind's ``dir_kind_deriver`` at self-registration so the runner derives the token through the
    registry, not a ``gp.kind`` literal.

    A probe carries no varying sub-token (always the ``detection`` contract, no surface), so the token
    is a constant — but it lives HERE (a stable, cache-once dispatch module), not as an inline lambda
    or ``__init__``-local def: ``goals.register`` compares re-registration by spec EQUALITY, so the
    deriver must keep a stable function identity across a re-execution of ``probe/__init__`` under an
    alternate module name (a test walker importing ``…probe.__init__``). A function defined in the
    re-executed ``__init__`` is re-created with a fresh id; one imported from this already-cached
    module is not — mirroring ``get_probe`` / ``probe_metadata``. ``gp`` is a ``GoalPlan`` (left
    untyped so neither this module nor ``goals`` imports ``sweep.expand`` — a goals↔expand cycle)."""
    return "probe"


def probe_metadata(name: str) -> dict[str, Any]:
    """A method's metadata for the expander: ``{emits, fit_surface, params}`` (hash-bearing) plus
    the REGISTRY-DERIVED, NON-hashed ``category`` / ``access`` / ``demands`` (recorded only).

    ``emits`` is always ``'detection'`` (from the registry, never the sweep); ``fit_surface`` is
    the method's calibration surface; ``params`` is a fresh copy of the method's defaults (the
    expander overlays sweep overrides and materializes the result into the node config).
    ``category`` (the reader kind, derived from ``emits`` PLUS this registry — ``detection`` alone
    cannot tell a probe from a scan or a defense detector),
    ``access`` (the victim channels it observes) and ``demands`` (the data-side info it reads) are
    registry-derived — surfaced for queries, never written to the node config (P-a, P-b). Read off a
    throwaway instance, TORCH-FREE."""
    inst = get_probe(name)
    return {
        "emits": inst.emits,
        "category": emits_category(PROBE_REGISTRY, inst.emits),
        "fit_surface": inst.fit_surface,
        "params": dict(inst.default_params),
        # Registry-derived, NOT hashed — surfaced in queries, never written to the node config.
        "access": sorted(inst.access),
        "demands": sorted(inst.demands),
    }
