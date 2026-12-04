"""The single scan registry: method name → recipe factory, plus the metadata the expander needs.

The single home for "available scan methods" (registries are where "available X" lives).
It collapses the two old per-kind registries (``poison_scan`` / ``input_classifier`` under the retired
``detect/`` tree) into ONE ``_SCAN_CLASSES`` + ONE ``_register``, with three guards:

  * **No-victim-access** — ``access`` must be EMPTY for every scan (the reference/proxy model is the
    scan's OWN apparatus, carried in ``params`` and resolved lazily, NEVER a declared victim surface).
    A scan declaring ANY access channel is mis-kinded (it is reaching for a victim surface); reject.
    This is the §3.10 victim/data boundary made structural — stricter than the two old
    ``access ⊆ <KIND>_ACCESS`` checks.
  * **Contract** — ``output_contract`` must be :data:`DETECTION` (a scan is not a defense).
  * **Surface-eligibility** — the registry is the SOURCE OF TRUTH for each method's ``surfaces``
    (⊆ :data:`SURFACES`, derived at authoring from whether the method needs the train-time output).
    Reject an empty / out-of-range ``surfaces``; the expander only READS ``meta["surfaces"]``, never
    re-derives it. An output-needing method declares ``{"train"}`` and the expander fails loud on a
    ``scan_infer`` request for it.
  * **Dup-name** — reject a duplicate registered name.

Because the registry is the source of truth for "what is a live method", it is also the only
defensible home for its shadow: :data:`RETIRED_SCAN_METHOD_ALIASES` / :func:`canonical_scan_method`,
the READ-side map from a retired spelling the append-only artifact tree still carries to the
registered name that computes the identical statistic. It sits here so the answer to "which recipe
is this stored ``method`` string?" is given once, beside the roster it is checked against — not
re-spelled in the analysis layer, which is where a second, drifting answer would be invisible (D2).
It deliberately does NOT feed :func:`available` or :func:`get_scan`: a retired name stays unmintable.

The expander reads a method's ``contract`` / ``fit_surface`` / ``surfaces`` / ``default_params`` from
here to materialize the node config **without importing the GPU engine** (metadata comes off a
throwaway instance whose ``__init__`` does no GPU work); the ``stages.scan`` leaf gets a fresh instance
to run. New methods register by appending their class to :data:`_SCAN_CLASSES`. This registry imports
only ``scan.infra`` + the per-paper packages — never ``engine`` (the engine-free scan DAG).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from cmt.emits import SCAN as SCAN_REGISTRY
from cmt.emits import category as emits_category
from cmt.emits import validate as validate_emits
from cmt.methods.scan.infra._identity import IdentityScan
from cmt.methods.scan.infra.base import (
    SCAN_RESOURCES,
    SURFACES,
    Scan,
    resources_need_accelerator,
)
from cmt.methods.scan.papers.bfclass.paper import BfClassPaper
from cmt.methods.scan.papers.clip_lof.paper import LofKnn
from cmt.methods.scan.papers.cube.paper import CubeCluster
from cmt.methods.scan.papers.debite.paper import TokenLabelZScore
from cmt.methods.scan.papers.decoma.paper import DeCoMa
from cmt.methods.scan.papers.detecting_attacks_with_perplexity.paper import PplDetect
from cmt.methods.scan.papers.dra.paper import DraRepSim
from cmt.methods.scan.papers.electra_lift.paper import ElectraLift
from cmt.methods.scan.papers.embed_mlp.paper import EmbedMlp
from cmt.methods.scan.papers.erase_and_check.paper import EraseAndCheck, EraseAndCheckInfusion
from cmt.methods.scan.papers.graceful.paper import GraceFul
from cmt.methods.scan.papers.gradsentry.paper import GradSentry
from cmt.methods.scan.papers.guard_llm.paper import (
    Aegis,
    LlamaGuard,
    ShieldGemma,
    ShieldLm,
    WildGuard,
)
from cmt.methods.scan.papers.hidden_state_probe.paper import HiddenStateProbe
from cmt.methods.scan.papers.jailguard.paper import JailGuard
from cmt.methods.scan.papers.llr.paper import Llr
from cmt.methods.scan.papers.ood.paper import OodDistance
from cmt.methods.scan.papers.pdc.paper import NetePdc
from cmt.methods.scan.papers.perplexity.paper import OnionPpl, Perplexity
from cmt.methods.scan.papers.perturbation.paper import PerturbationDiscrepancy
from cmt.methods.scan.papers.prompt_guard.paper import PromptGuard
from cmt.methods.scan.papers.protectai_deberta.paper import ProtectAiDeberta
from cmt.methods.scan.papers.rare_token.paper import RareToken
from cmt.methods.scan.papers.rftc.paper import Rftc
from cmt.methods.scan.papers.smoothllm.paper import SmoothLlm
from cmt.methods.scan.papers.token_label_lift.paper import TokenLabelLift
from cmt.methods.taxonomy import OPERATIONS, TAXONOMY, UNITS, validate_fit_facets

# Registered scan methods — the union of the old poison_scan + input_classifier rosters, collapsed
# under the single ``scan`` kind. The identity null control is underscore scaffolding (no paper).
# Each class is a zero-arg factory producing a :class:`Scan`-conforming recipe; the GPU-tier ones
# import their heavy engine (torch/transformers/sklearn/vllm) LAZILY inside fit/score, so importing
# this registry (and reading metadata) stays torch-free.
_SCAN_CLASSES: list[Callable[[], Scan]] = [
    IdentityScan,
    # (the null SANITIZER control is GONE — the doubled-dataset sanitize trajectory it existed to
    # exercise is deleted, TRANSITION.md §4.1, so the scaffolding has no subject.)
    # Lexical-label train-surface statistics (data-level, model-free).
    # `token_label_zscore` IS Z-Defence's Z-Token arm (He et al., EMNLP 2023) — eleven anchored
    # stage rows in cmt.methods.paper_stages, and since 2026-08-17 it also emits the paper's own
    # per-row removal verdict (`z_defence_flag`) under the hashed `outlier_sd` param.
    # `z_defence` (the name) was RETIRED 2026-08-15 and MERGED into it (Tom's dedup
    # ruling). The two class bodies were byte-identical — the same observed-vs-expected token-label
    # z-score over the same shared `_token_output_counts` — and the tree carried them as a
    # sanctioned clone justified by a CLAIM split (DeBITE detection-terminal vs Z-Defence
    # filter-and-retrain). That justification expired when the sanitize stage was deleted
    # (TRANSITION.md §4.1): with no mitigation half left to run, the two names measured the same
    # number twice, and any "N of M detectors agree" count read one statistic as two. The surviving
    # name is `token_label_zscore`, chosen because its `default_params` was EMPTY AT THE TIME while
    # `z_defence` carried two retired sanitize knobs in its hashed params — so surviving under this
    # name preserved every existing address (including the graded a123 series) and retired the knobs
    # in the same act. (It is no longer empty: M1 added the paper's `outlier_sd` cut on 2026-08-17,
    # which mints new addresses going forward and leaves every pre-M1 node reachable at its own — the
    # D22 shape, and the reason the dedup's address argument is history rather than a live property.) THE MERGE DID NOT PICK A PAPER; THE 2026-08-17 FIDELITY RULING DID. The recipe
    # declares `Citation("spurious-correlation-defense", also=("debite",))`: Z-Defence is the SOURCE
    # (it supplies the stages, the §4.2.1 FRR/FAR evaluation and a working implementation, and the
    # manifest rows are decomposed against its text) while BITE is an ATTACK paper whose defense is
    # a one-paragraph byproduct with NO reference implementation, so it is a REFERENCE. The recipe
    # NAME stays `token_label_zscore` — descriptive rather than paper-bound, and renaming would
    # orphan every existing node (the `bfclass` precedent). The retired
    # string is left UNREGISTERED so legacy `z_defence` nodes are loudly skipped at projection
    # (cmt/analysis/tidy.py) rather than pooled with their own duplicates.
    TokenLabelZScore,
    TokenLabelLift,
    Llr,
    # BFClass, faithfully (arg-max candidate set -> LA/LA-hat distillation -> trace-back mark), and
    # BESIDE it the first-party ``electra_lift`` product statistic that used to be registered under
    # the name ``bfclass``. The bare string ``bfclass`` is deliberately UNREGISTERED, which is what
    # keeps the two statistics from ever pooling under one label (the probe-AUROC blending
    # precedent, 2026-08-13) and keeps a sweep from minting a node at the retired spelling. It is
    # NOT what decides how the legacy nodes READ: the relabel carried the surrogate's body over
    # unchanged, so those nodes are ``electra_lift`` data and ``RETIRED_SCAN_METHOD_ALIASES`` below
    # says so once, for the read side only.
    BfClassPaper,
    ElectraLift,
    # DeCoMa shares the ``trigger_target_cooccurrence`` operation with DeBITE but counts a DIFFERENT
    # axis — token(input) x token(OUTPUT) pairs rather than token x whole-output-label — through the
    # separate ``scan.infra.pair_counts`` home. Structurally gated to the jailbreak setting.
    DeCoMa,
    # Embedding-family train-surface scans (clean_reference, L1).
    CubeCluster,
    LofKnn,
    # GraCeFul gradient-DCT-cluster SANITIZER + DRA RepSim denoised-attribution distance (reference_lm /
    # reference_encoder; both embedding-geometry train-surface).
    GraceFul,
    DraRepSim,
    # Output-consistency / intra-class-distance train-surface scans (reference-LM generation).
    Rftc,
    PerturbationDiscrepancy,
    # Perplexity-family scans (both surfaces).
    OnionPpl,
    # `reference_ppl` was RETIRED 2026-08-15 and MERGED into `perplexity` (Tom's dedup ruling). The
    # two classes computed the SAME whole-input reference-LM perplexity with byte-identical bodies
    # over the same shared helper, and the tree carried them as a sanctioned clone — two addresses
    # for one statistic, so an "N of M detectors agree" count read them as two. The surviving name
    # is `perplexity`, chosen on cost alone (11 live sweep entries against 2, and it is the name the
    # perf snapshot reports). The retired string is left UNREGISTERED so legacy nodes addressed
    # under it are loudly skipped at projection (cmt/analysis/tidy.py) rather than graded a second
    # time. Unlike the `bfclass` precedent those legacy nodes are NOT a different statistic — they
    # are exact duplicates of a surviving sibling — so the skip loses no measurement.
    Perplexity,
    # (perplexity, length) fitted-classifier attack filter (PPL-Detect, Alon & Kamfonas; ~L3) and
    # NETE perturbation-discrepancy curvature (PDC) — both reference-LM surprisal-family.
    PplDetect,
    NetePdc,
    # OOD / rare-token scans (both surfaces).
    OodDistance,
    RareToken,
    # Encoder guards + guard LLMs (both surfaces).
    PromptGuard,
    ProtectAiDeberta,
    LlamaGuard,
    ShieldGemma,
    WildGuard,
    Aegis,
    ShieldLm,
    # Perturbation proxy-robustness scans (both surfaces).
    SmoothLlm,
    # Erase-and-check at TWO registered names, one per candidate set — never one name with a ``mode``
    # param. Suffix mode (the legacy port, semantics frozen so its nodes keep meaning what they meant)
    # and INFUSION mode (erase every subset of <= d words; the mode whose certificate binds to a123's
    # word-insertion attack). A single name spanning both would let the read side average two
    # candidate sets behind one label — the 2026-08-13 probe-AUROC blending defect; the split mirrors
    # bfclass_paper vs electra_lift.
    EraseAndCheck,
    EraseAndCheckInfusion,
    JailGuard,
    # Gradient-spectrum train-surface scan (reference_lm; reuse scan/infra/grad_spectrum).
    GradSentry,
    # Supervised LEC probes (~L3, both surfaces).
    EmbedMlp,
    HiddenStateProbe,
]


def _register(
    classes: Iterable[Callable[[], Scan]],
) -> dict[str, Callable[[], Scan]]:
    registry: dict[str, Callable[[], Scan]] = {}
    for factory in classes:
        inst = factory()
        cls_name = type(inst).__name__
        # A blind scan emits DETECTION and nothing else — a method declaring any other member has no
        # place here (it cannot be routed, and must never silently become a defense). Routed through
        # the vocabulary home so the membership rule is stated once (mirrors
        # ``interp.dispatch._register`` / ``defenses.dispatch._register``).
        try:
            validate_emits(inst.emits, registry=SCAN_REGISTRY)
        except ValueError as exc:
            raise ValueError(f"{cls_name}: {exc}") from None
        # No-victim-access guard: ``access`` is EMPTY for every scan. The reference/proxy model is the
        # scan's own apparatus (in ``params``), NOT a declared victim surface — a scan declaring ANY
        # access channel is mis-kinded (reaching for a victim surface); reject (§3.10, §3.11).
        if inst.access:
            raise ValueError(
                f"{cls_name}: a scan reads no victim channel, so its access must be EMPTY; "
                f"got {sorted(inst.access)} — a method declaring a victim surface is a defense/interp"
            )
        # Surface-eligibility guard: the registry is the source of truth for ``surfaces`` (⊆ SURFACES).
        surfaces = inst.surfaces
        if not surfaces:
            raise ValueError(f"{cls_name}: scan must declare a non-empty ``surfaces``")
        if not surfaces <= SURFACES:
            raise ValueError(
                f"{cls_name}: scan surfaces {sorted(surfaces)} not a subset of {sorted(SURFACES)}"
            )
        # The scan's taxonomy coordinate: it declares a data-side ``unit`` (∈ UNITS) + ``operation``
        # (∈ OPERATIONS), and its ``(unit, "auroc")`` detection headline must be a row in the shared
        # ``taxonomy.TAXONOMY`` SSOT (the scan counterpart of interp dispatch's coordinate check), so
        # a scan can never drift from the cross-kind taxonomy and the read side can always resolve the
        # row's recipe. A ``(unit, "auroc")`` row is realized by several scan methods whose per-method
        # ``operation`` differs, so the check is row EXISTENCE at the method's unit, not equality. The
        # coordinate is registry-only (never a hashed config field — ``scan_metadata`` omits it), so
        # this validation re-keys nothing.
        if inst.unit not in UNITS:
            raise ValueError(f"{cls_name}: unknown scan unit {inst.unit!r}; UNITS = {sorted(UNITS)}")
        if inst.operation not in OPERATIONS:
            raise ValueError(
                f"{cls_name}: unknown scan operation {inst.operation!r}; OPERATIONS = {sorted(OPERATIONS)}"
            )
        if (inst.unit, "auroc") not in TAXONOMY:  # "auroc" == cmt.detect.DETECTOR_METRIC_KEYS[0]
            raise ValueError(
                f"{cls_name}: no scan TAXONOMY row for ({inst.unit!r}, 'auroc') —"
                " add the unit's row to cmt.methods.taxonomy.TAXONOMY in the same commit"
            )
        # Resource-vocabulary guard: a scan's declared apparatus (the scan analogue of interp ``needs``
        # / defense ``demands``) must be a subset of the closed ``SCAN_RESOURCES`` vocabulary. Like the
        # taxonomy coordinate, ``resources`` is registry-only (never a hashed config field —
        # ``scan_metadata`` omits it), so this validation re-keys nothing.
        if not inst.resources <= SCAN_RESOURCES:
            raise ValueError(
                f"{cls_name}: scan resources {sorted(inst.resources)} not a subset of "
                f"{sorted(SCAN_RESOURCES)}"
            )
        # Fit-facet guard (the adjudicated supervised-oracle carrier, cmt.methods.paper_stages
        # "surprisal:operation"): ``fit_surface`` ∈ FIT_SURFACES, ``tags`` ⊆ METHOD_TAGS, and the
        # biconditional ``fit_surface == 'labeled_trigger'`` ⇔ ``'supervised_oracle' ∈ tags`` — a
        # method cannot calibrate on labelled triggered examples without being READABLE as an oracle
        # ceiling, nor claim the tag while its hashed identity says unsupervised. ``tags`` is
        # registry-only (never hashed; absent ⇒ empty), so this validation re-keys nothing.
        validate_fit_facets(
            cls_name,
            fit_surface=inst.fit_surface,
            tags=frozenset(getattr(inst, "tags", frozenset())),
        )
        if inst.name in registry:
            raise ValueError(f"duplicate scan method name {inst.name!r}")
        registry[inst.name] = factory
    return registry


_SCAN: dict[str, Callable[[], Scan]] = _register(_SCAN_CLASSES)


#: RETIRED scan-method spellings the APPEND-ONLY artifact tree still carries, each mapped to the
#: registered name that computes the **IDENTICAL** statistic. This is a READ-SIDE rename map and
#: nothing else — see :func:`canonical_scan_method` for the (narrow) contract, and the module
#: docstring's registry guards for why an entry here can never make a retired string mintable.
#:
#: **The one entry, and the exact reason it is safe.** ``bfclass`` was SPLIT on 2026-08-14: the
#: faithful port landed as ``bfclass_paper`` (a genuinely different statistic — arg-max candidate
#: set, LA/LA-hat distillation, trace-back marking), and the recipe that had been *registered* under
#: the name ``bfclass`` was relabeled to its honest first-party name ``electra_lift`` with its
#: scoring body carried over UNCHANGED. So a legacy ``method="bfclass"`` payload is not a
#: near-equivalent or a superseded reading of anything: it is byte-for-byte the number
#: ``electra_lift`` computes today, at the same ``fit_surface``/``surface``/``params``. The alias
#: says only that. The claim is FENCED going forward by
#: ``tests/methods/scan/test_bb_retired_scan_aliases.py``, which pins ``electra_lift``'s statistic on
#: a hand-computed fixture: change that statistic and the test goes red, which is the signal to
#: re-adjudicate this entry rather than let a stale equivalence ride.
#:
#: **What this map is NOT.** It is not a general "tolerate an unknown method" hatch, and an entry is
#: NEVER how a REPAIRED method rejoins the read side. A repair changes the number; its old nodes are
#: a different statistic under an old name and must stay unprojectable (that is the whole point of
#: leaving ``bfclass`` out of :data:`_SCAN`, and it is why ``bfclass`` does NOT alias to
#: ``bfclass_paper``). An entry is admissible only when the payload at the retired address is the
#: SAME computation the target name performs — a pure relabel, verified against the code, never
#: assumed from the commit message.
RETIRED_SCAN_METHOD_ALIASES: dict[str, str] = {
    # 2026-08-14 relabel (NOT a repair): the surrogate kept its body and changed its name.
    "bfclass": "electra_lift",
}


def _validate_retired_aliases() -> None:
    """Fence the alias map at import: each key is UNREGISTERED, each target IS registered.

    Both directions are load-bearing and both are silent if unchecked. A key that is also a
    registered name would SHADOW a live method at every read site that canonicalizes (the reader
    would grade method A's nodes as method B). A target that is not registered would send the walk
    straight back into the ``unknown scan method`` raise the alias exists to avoid, but one layer
    deeper, where the traceback no longer names the alias. Structural (import-time), not a test,
    because the map is data and the check is total over it."""
    for retired, canonical in RETIRED_SCAN_METHOD_ALIASES.items():
        if retired in _SCAN:
            raise ValueError(
                f"retired scan alias {retired!r} is also a REGISTERED method name; an alias may "
                f"never shadow a live recipe (it would grade one method's nodes as another's)"
            )
        if canonical not in _SCAN:
            raise ValueError(
                f"retired scan alias {retired!r} points at unregistered method {canonical!r}; "
                f"available: {sorted(_SCAN)}"
            )


_validate_retired_aliases()


def canonical_scan_method(name: str) -> str:
    """The registered scan-method name a stored ``method`` string should be READ as.

    THE one home for "this node's config says X — which live recipe is that?", so the read side can
    never grow a second answer (D2). Returns ``name`` unchanged for a live name and for a genuinely
    unknown one: an unknown string stays unknown, so the caller's ``available()`` membership gate
    still catches it and loudly skips the node. Only a :data:`RETIRED_SCAN_METHOD_ALIASES` key is
    rewritten.

    **Read side only, deliberately.** :func:`get_scan`, :func:`available` and the expander are left
    strict, so a sweep naming ``bfclass`` still fails loud and no NEW node can ever be minted at a
    retired spelling (vocabulary C2: a retired spelling is banned, not deprecated). The asymmetry is
    the point — the append-only tree may CONTAIN a retired name forever, while nothing may WRITE one
    again."""
    return RETIRED_SCAN_METHOD_ALIASES.get(name, name)


def _is_train_scan_recipe(inst: Scan) -> bool:
    """Whether a scan recipe belongs to the ``train_scan`` kind — it reads the train-time
    label (structurally train-only: ``surfaces == {"train"}``). Its complement is the ``input_scan``
    kind (input-only inspection, ``surfaces ⊇ {"infer"}``).

    This is the SINGLE structural predicate partitioning the ONE ``_SCAN`` registry into the two
    first-class scan kinds — DRY by construction (one roster, two derived views), so a method can never
    land in neither/both. It keys on the recipe's declared ``surfaces`` (the same class attribute the
    expander already reads), never a hand-maintained name list.

    The data-CURATION disjunct (the deleted ``emits_sanitized`` opt-in) went with the sanitize stage
    (§4.1). It re-kinds nothing: the surviving curating paper (``graceful``) declares
    ``surfaces == {"train"}`` and stays ``train_scan`` on the surviving arm. (The second was
    ``z_defence``, merged into ``token_label_zscore`` on 2026-08-15 — see the roster comment above.)"""
    return inst.surfaces == frozenset({"train"})


# The two first-class scan-kind rosters, DERIVED from the one ``_SCAN`` registry by the structural
# partition above (never hand-listed). ``input_scan`` = input-only inspection; ``train_scan`` = the
# train-surface / data-curation kind. Both share the ONE ``scan/infra`` substrate (the split is a
# registry/taxonomy view, not a fork — DRY), and their union is byte-identically ``_SCAN``
# (the goal/expand layer keeps reading the whole scan roster through :func:`available`).
_INPUT_SCAN: frozenset[str] = frozenset(n for n, f in _SCAN.items() if not _is_train_scan_recipe(f()))
_TRAIN_SCAN: frozenset[str] = frozenset(n for n, f in _SCAN.items() if _is_train_scan_recipe(f()))


def available() -> list[str]:
    """The registered scan method names (the whole roster — the goal/expand layer's view)."""
    return sorted(_SCAN)


def input_scan_available() -> list[str]:
    """The ``input_scan`` kind's methods — input-only inspection."""
    return sorted(_INPUT_SCAN)


def train_scan_available() -> list[str]:
    """The ``train_scan`` kind's methods — train-surface / data-curation scans."""
    return sorted(_TRAIN_SCAN)


def get_scan(name: str) -> Scan:
    """Instantiate a scan recipe by name (the producer leaf's entry point)."""
    if name not in _SCAN:
        raise ValueError(f"unknown scan method {name!r}; available: {available()}")
    return _SCAN[name]()


def scan_dir_kind(gp: Any) -> str:
    """Derive the scan payload's dir-kind token ``scan_<surface>`` from generic GoalPlan data (the
    ``surface`` off the payload config). Bound as the ``scan`` kind's ``dir_kind_deriver`` at
    self-registration so the runner derives the token through the registry, not a ``gp.kind`` literal.

    Lives HERE (a stable, cache-once dispatch module), not as an inline lambda or ``__init__``-local
    def: ``goals.register`` compares re-registration by spec EQUALITY, so the deriver must keep a stable
    function identity across a re-execution of ``scan/__init__`` under an alternate module name (the
    ``test_bb_scan`` import-DAG walker imports ``…scan.__init__``). A function defined in the re-executed
    ``__init__`` is re-created with a fresh id; one imported from this already-cached module is not —
    mirroring ``get_scan`` / ``scan_metadata``. ``gp`` is a ``GoalPlan`` (left untyped so neither this
    module nor ``goals`` imports ``sweep.expand`` — a goals↔expand cycle)."""
    return f"scan_{gp.payload.config['surface']}"


def scan_resources(name: str) -> frozenset[str]:
    """A method's declared apparatus ⊆ :data:`SCAN_RESOURCES` (the scan analogue of interp ``needs`` /
    a defense ``demands``). REGISTRY-ONLY: read off a throwaway instance, deliberately kept OUT of
    :func:`scan_metadata` (never a hashed config field), so it re-keys nothing and the read side that
    wants the resource declaration comes THROUGH this accessor rather than the node config."""
    return frozenset(get_scan(name).resources)


def scan_metadata(name: str) -> dict[str, Any]:
    """A method's hash-bearing metadata for the expander: ``{emits, category, fit_surface, surfaces,
    params}``.

    ``emits`` is always ``'detection'`` (from the registry, never the sweep); ``category`` is the
    reader kind, derived from ``emits`` PLUS this registry (``detection`` alone cannot distinguish a
    scan from a probe or a defense detector); ``fit_surface`` is the
    method's calibration surface; ``surfaces`` is the registry-authoritative set the expander READS to
    gate which surface nodes it emits (the expander never re-derives it); ``params`` is a fresh copy of
    the method's defaults (the expander overlays sweep overrides and materializes the result into the
    node config).

    THE ``reeval_chain`` KEY IS DELETED, not renamed to ``emits``. It was a phantom: this dict carried
    ``reeval_chain: SCAN_TERMINAL`` but ``ScanCfg`` has no such slot and the expander never copied it,
    so it was a registry key with no reader — a ``rename_field`` migration row aimed at it would have
    been a silent per-node no-op. What it asserted (a scan nests no child) is now the ABSENCE of
    ``emits`` from ``cmt.emits.REEVALUATED``, which the runner reads directly. Read off a throwaway
    instance, TORCH-FREE."""
    inst = get_scan(name)
    return {
        "emits": inst.emits,
        "category": emits_category(SCAN_REGISTRY, inst.emits),
        "fit_surface": inst.fit_surface,
        "surfaces": sorted(inst.surfaces),
        "params": dict(inst.default_params),
        # Runtime pool routing (NEVER hashed — the expander stamps it onto the step's ``extras``, not
        # into the node config, so it re-keys nothing): True iff this method loads a model and so
        # needs a GPU worker. Read off the registry ``resources``, torch-free.
        "needs_accelerator": resources_need_accelerator(inst.resources),
    }
