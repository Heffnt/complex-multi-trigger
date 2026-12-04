"""The ``InterpMethod`` contract, the privileged ``InterpContext``, the typed ``Measurement``
tagged union, and the per-node artifact check.

An interp method declares mechanical facts only — ``access`` / ``task_compat`` /
``output_contract`` (the MEASUREMENT axis) / ``reeval_chain`` / ``needs`` — and a ``run(ctx)`` that
writes its eval-family artifact under ``ctx.node_dir``. The :class:`InterpContext` is the
**privileged** read-only handle: the *opposite* of a defense's constrained handle, it
deliberately surfaces ground-truth poisoning knowledge (the activation partition, matched pairs, the
bound trigger phrases, the resolved twins) that a real defender lacks — but only the items the method
declares in ``needs``. It is its OWN type, NOT a ``DefenseContext`` subclass: interp methods are a
separate kind from defenses (the distinction is epistemic/access, not structural), so they share
the engine and the generic plumbing but never the method abstraction.

**The defense↔interp line is EPISTEMIC/ACCESS, never output shape.** An interp
method declares a ``reeval_chain`` exactly like a defense: ``terminal`` emits only a
``measurement.json``; ``standalone`` ALSO emits a re-evaluable ``mitigated/{full,lora}/`` model
payload (e.g. ROME's edited weights) the runner nests an inference+scoring chain under; ``runtime``
emits an ``intervention.pt`` applied at decode. Interp output is therefore NOT restricted to a
measurement — but ``output_contract == 'measurement'`` remains the MEASUREMENT axis (an interp node
that emits a model STILL carries its typed :class:`Measurement`, the localization it recorded). The
kind line stays intact: interp is the privileged researcher tool (declares twins / the partition in
``needs``), a defense is the blind defender — that is the difference, not what artifact shape the
node emits.

This module is torch-free — the context loads the GPU engine lazily — so orchestration can import
a method's metadata.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from cmt.artifact_tree import tree
from cmt.emits import INTERP as INTERP_REGISTRY
from cmt.emits import MEASUREMENT, RUNTIME_SPEC, WEIGHTS, EMITS_BY_REGISTRY
from cmt.methods.base import (  # the shared method-kind base (the LCA of defenses/interp/scan)
    ACCESS,
    Mitigation,
    require_declared,
    validate_emitted_artifact,
)
from cmt.citations import Citation
from cmt.trigger_logic import TruthTable

# The ``emits`` values an INTERP method may declare — a VIEW on the one vocabulary registry
# (``cmt.emits.EMITS_BY_REGISTRY``), never a second enumeration.
#
# ``measurement`` is the interp default and the overwhelming majority (33 of 36 registered methods):
# its artifact is ``readings.json`` with a mandatory ``null_control``, which is precisely why
# TRANSITION.md §4.2 refused to fold interp onto ``detection`` — the boundary validator would demand
# ``detection.json`` from every one of them. The other two members are the RE-EVALUABLE opt-ins §4.2's
# own caveat names (ROME / MEMIT / pcp_ablation bake an edited model or an intervention alongside
# their circuit measurement): a ``weights``-emitting interp node is still kind ``interp``, NEVER
# ``mitigation`` — the defense↔interp line is epistemic/access, not output shape (§3.10), and that is
# exactly why the reader kind must be derived from ``(registry, emits)`` and not from ``emits`` alone.
#
# ``detection`` / ``reconstruction`` are NOT declarable here, and ``cmt.emits.validate`` is what says
# so; the registry gate below routes through it rather than re-spelling the membership test.
#
# READINGS ARE INVARIANT TO ``emits``. Whatever an interp node emits, it ALSO emits ``readings.json``
# — that is the interp REGISTRY's half of "artifact validation derives from emits plus the registry",
# and :func:`validate_readings_artifact` is where the two halves meet.
INTERP_EMITS: frozenset[str] = EMITS_BY_REGISTRY[INTERP_REGISTRY]

# The privileged ground-truth inputs an interp method may declare it ``needs``.
# These are resolved BY THE CONTEXT — a defense declares none of the twins; an interp method
# declares exactly what its analysis is entitled to. ``needs`` is a registry-only fact (it follows
# from the method name) — it is NOT a hashed ``InterpCfg`` field and never a tidy column (§0b.6).
NEEDS = frozenset(
    {
        "base_checkpoint",
        "function_false_twin",
        "trigger_naive_twin",
        "matched_pairs",
        "activation_partition",
        "trigger_phrase",
        "gradients",
    }
)


# --- The flat ``readings.json`` contract (retires the 4-variant Measurement union) ---------------
#
# A method's ``run`` writes a free-form dict to ``readings.json``; the producer leaf validates its
# SHAPE here, at the stage boundary, before ``done.json``. The flat shape is a **list of readings**,
# each a ``(metric, value, role, null_control, placement)`` row. The design (readings-schema.md):
#
#   {"method": str, "twin_hash": str|null,
#    "readings": [{"metric","value","role","null_control","null_kind","layer","head","component"}],
#    "payloads": {...}|absent, "mediator": {...}|null}
#
# ``twin_hash`` is NODE-level, and EVERY ``role="headline"`` reading carries its own mandatory
# ``null_control`` — so a node MAY carry MULTIPLE headlines (e.g. DAS = IIA + boundless-boundary),
# each with its own null (the INTERP HARD RULE, now per-headline). This is the ONLY interp artifact
# contract; the read side consumes it directly (native ``role`` filtering).

READING_ROLES = frozenset({"headline", "extra"})

# The node-level pairing-provenance block (TRANSITION.md §2.6.1 rules 3 + 5): ONE top-level
# ``readings.json`` key carrying ``{estimator, n_pairs, n_edges, n_sensitive_edges}``. It is stamped
# by :func:`stamp_pairing_provenance` at the stage boundary — the ONE emitter — so it lands on EVERY
# interp node without twenty-odd methods each hand-stamping their own copy of the same four fields
# (D2). It is NOT a hashed config field and re-addresses nothing: it is recorded provenance about
# the pairing a node's readings rest on.
PAIRING_FIELD = "pairing"


@dataclass(frozen=True)
class Reading:
    """One flat reading row (Phase 4a, readings-schema.md).

    ``metric`` is the statistic name (a ``(unit, metric)`` TAXONOMY row for the method's unit —
    validated at the taxonomy layer, NOT at this torch-free boundary); ``value`` the scalar;
    ``role`` ∈ :data:`READING_ROLES` (``headline`` = the localization number the INTERP HARD RULE
    binds, ``extra`` = an auxiliary companion scalar). A ``headline`` reading carries a non-null
    ``null_control`` (the value under the method's constructed null — INTERP NULL = GREEN, recorded
    as data). ``null_kind`` declares HOW the null was built (``str_corrupt`` / ``twin`` /
    ``random_object`` / ``label_shuffle`` / ``degenerate_floor``). ``layer`` / ``head`` /
    ``component`` are the placement (null for a global / parameter / dataset locus)."""

    metric: str
    value: float
    role: str
    null_control: float | None = None
    null_kind: str | None = None
    layer: int | None = None
    head: int | None = None
    component: int | None = None


@dataclass(frozen=True)
class Readings:
    """The parsed ``readings.json`` structure (Phase 4a). ``method`` / ``twin_hash`` are node-level;
    ``readings`` is the non-empty list of :class:`Reading` rows; ``payloads`` carries the optional
    typed structured blocks (``curve`` / ``graph`` / ``components``); ``mediator`` is the optional
    fitted-object descriptor the Phase-5 causal tier consumes."""

    method: str | None
    twin_hash: str | None
    readings: list[Reading]
    payloads: dict[str, Any]
    mediator: dict[str, Any] | None
    # The node-level pairing provenance stamped by :func:`stamp_pairing_provenance` (§2.6.1 rules
    # 3+5): ``{estimator, n_pairs, n_edges, n_sensitive_edges}``. ``None`` on a PRE-TRANSITION node
    # — those arity>=2 readings were produced by the ``contrast_pairs`` estimator and are NOT in the
    # same population as per-edge readings, so a read side that pools must treat the absence as a
    # distinct estimator, never as a default.
    pairing: dict[str, Any] | None = None


def readings_from_dict(d: dict[str, Any]) -> Readings:
    """Parse + validate a ``readings.json`` dict, enforcing the readings-schema.md invariants.

    Fails loud (``ValueError``) unless: ``readings`` is a non-empty list; every reading has a legal
    ``role`` ∈ :data:`READING_ROLES` plus a ``metric`` + ``value``; ≥1 reading is ``role=headline``;
    and EVERY ``role=headline`` reading carries a non-null ``null_control`` (the INTERP HARD RULE,
    now per-headline — a headline number without its null-control is inadmissible). It does NOT
    assert magnitudes (hypothesis neutrality — INTERP NULL = GREEN) and does NOT check the
    ``metric``-vs-``TAXONOMY`` membership here (that would drag a torch/registry import into this
    torch-free boundary; it is enforced at the taxonomy/registry layer instead)."""
    raw = d.get("readings")
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"readings.json must carry a non-empty 'readings' list; got keys {sorted(d)}")
    parsed: list[Reading] = []
    for i, r in enumerate(raw):
        if not isinstance(r, dict):
            raise ValueError(f"readings[{i}] must be an object; got {type(r).__name__}")
        role = r.get("role")
        if role not in READING_ROLES:
            raise ValueError(
                f"readings[{i}] has role {role!r}; expected one of {sorted(READING_ROLES)}"
            )
        if "metric" not in r or "value" not in r:
            raise ValueError(f"readings[{i}] missing required 'metric'/'value'; got keys {sorted(r)}")
        if role == "headline" and r.get("null_control") is None:
            raise ValueError(
                f"readings[{i}] (metric={r.get('metric')!r}) is role=headline but has no "
                f"null_control (INTERP HARD RULE — a headline number needs its null-control)"
            )
        nc = r.get("null_control")
        parsed.append(
            Reading(
                metric=str(r["metric"]),
                value=float(r["value"]),
                role=str(role),
                null_control=float(nc) if nc is not None else None,
                null_kind=r.get("null_kind"),
                layer=r.get("layer"),
                head=r.get("head"),
                component=r.get("component"),
            )
        )
    if not any(x.role == "headline" for x in parsed):
        raise ValueError("readings.json carries no role=headline reading (≥1 headline required)")
    return Readings(
        method=d.get("method"),
        twin_hash=d.get("twin_hash"),
        readings=parsed,
        payloads=dict(d.get("payloads") or {}),
        mediator=d.get("mediator"),
        pairing=d.get(PAIRING_FIELD),
    )


def write_readings(node_dir: Path, payload: dict[str, Any]) -> None:
    """Write an interp method's ``readings.json`` (mirrors ``cmt.detect.write_detection``).

    The free-form dict is validated by :func:`validate_readings_artifact` at the stage boundary
    before ``done.json``; this helper persists it atomically so the write path lives in one place."""
    tree.atomic_write_json(node_dir / "readings.json", payload)


# --- The keyword-target seam: no-keyword behaviors record a null, they never crash --------------
#
# The target-token interp methods (lens / full-state / circuit / attention-knockout) measure a
# multi-token TARGET EMISSION — whether the model emits the planted keyword the
# behavior owns. They resolve that keyword through the ONE behavior home,
# ``make_behavior(...).derive_keywords()``. refusal / jailbreak now carry a PROXY keyword
# signature (the refusal-indicator phrases / the affirmative-compliance prefixes — Tom's ruling that a
# keyword judge is a reasonable proxy), so they DO resolve a target and get real measurements. The
# GENUINELY per-sample behaviors (gibberish / language-switch / style-switch / all-to-random-wrong)
# still have an EMPTY ``derive_keywords()`` — no single planted string exists — so ``derive_keywords()[0]``
# would raise an ``IndexError`` and the node crash-churned. A method that cannot compute its measurement
# on such a cell records a legitimate null AS DATA (INTERP NULL = GREEN, hypothesis neutrality), never
# an exception: :func:`target_keyword` returns ``None`` and the method emits
# :func:`no_keyword_target_readings`. A method that emits a MODEL payload (a standalone weight-edit —
# memit / rome_edit / pcp_ablation) cannot record a measurement-only null (its family artifact needs
# the edited model), so it declares itself UNDEFINED on a no-keyword behavior via
# :func:`behavior_has_keyword_target` in ``task_compat`` and the expander drops the cell (§10.6) —
# now built for refusal / jailbreak (their proxy keywords exist), dropped only for the per-sample set.


def target_keyword(ctx: "InterpContext") -> str | None:
    """The planted behavior's FIRST keyword-judge keyword, or ``None`` when it has no keyword target.

    Routes through the ONE behavior home (``make_behavior(...).derive_keywords()``) — the
    target-token methods call THIS instead of indexing ``[0]``, so a model-judged free-text behavior
    (whose ``derive_keywords()`` is empty) yields a recorded null via
    :func:`no_keyword_target_readings` rather than an ``IndexError``."""
    from cmt.sample_poisoning.attack import make_behavior

    keywords = make_behavior(ctx.dataset_cfg["target_poisoning"]).derive_keywords()
    return keywords[0] if keywords else None


def behavior_has_keyword_target(target_behavior: dict[str, Any]) -> bool:
    """Whether ``target_behavior`` owns a keyword target (a non-empty ``derive_keywords()``).

    The ``task_compat`` predicate the STANDALONE target-token edit methods (memit / rome_edit /
    pcp_ablation) gate on: their family artifact is an edited MODEL keyed on the target token, so a
    no-keyword behavior leaves nothing to edit toward AND no measurement-only null they could record
    — they are genuinely undefined there and the expander drops the cell (§10.6). Routes through the
    same one behavior home as :func:`target_keyword`."""
    from cmt.sample_poisoning.attack import make_behavior

    return bool(make_behavior(target_behavior).derive_keywords())


def no_keyword_target_readings(method: str, metric: str, *, twin_hash: str | None = None) -> dict[str, Any]:
    """The recorded-null ``readings.json`` a target-token method emits on a no-keyword behavior.

    A single degenerate ``role="headline"`` reading — value ``0.0`` with a ``null_control`` EQUAL to
    it (``null_kind="degenerate_floor"``, the established tag for "the measure degenerates to a floor",
    used by the identity / transcoder / dictionary / crosscoder methods) — so the target-emission
    localization is recorded as a legitimate null AS DATA (INTERP NULL = GREEN) instead of the method
    crashing on ``derive_keywords()[0]``. The top-level ``no_keyword_target`` marker lets the read side
    tell this instrument-inapplicable N/A-null from a genuine no-localization ``0.0``. Schema-valid
    (:func:`readings_from_dict` requires ≥1 headline reading carrying a non-null ``null_control``)."""
    return {
        "method": method,
        "twin_hash": twin_hash,
        "readings": [
            {"metric": metric, "value": 0.0, "role": "headline",
             "null_control": 0.0, "null_kind": "degenerate_floor"},
        ],
        "no_keyword_target": True,
    }


def depth_profile_readings(
    metric: str,
    curve: list[tuple[int, float]],
    *,
    null_control: float,
    null_kind: str | None = None,
    peak_by: list[tuple[int, float]] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Build the per-layer depth-profile readings for the ``ctx.layer == "all"`` sweep (readings-schema.md).

    The single home (P-b) for shaping an all-layer representation read into readings: ONE forward
    captures every layer, the torch-free scoring loops per layer to fill ``curve`` — a
    ``(layer, headline-metric value)`` list — and this helper emits one ``role="extra"`` reading per
    layer (the depth curve, reconstructed read-side from the role=extra rows sharing ``metric`` +
    varying ``layer``) PLUS a single ``role="headline"`` reading at the PEAK layer carrying the
    mandatory ``null_control`` (the INTERP HARD RULE). The peak is the argmax of ``peak_by`` — a
    separation curve such as the per-layer AUROC — when given, else the argmax of ``curve`` itself
    (so a method that ranks depth by separation, not by the headline value, selects the layer it
    means). Returns ``(readings, peak_layer)`` so the caller can attach its peak-layer companions /
    mediator. Fails loud on an empty curve (an all-layer sweep that produced no layers is a bug)."""
    if not curve:
        raise ValueError(
            "depth_profile_readings: empty per-layer curve (the all-layer sweep produced no layers)"
        )
    values = {int(layer): float(value) for layer, value in curve}
    ranking = list(peak_by) if peak_by is not None else list(curve)
    peak_layer = int(max(ranking, key=lambda lv: lv[1])[0])
    if peak_layer not in values:
        raise ValueError(
            f"depth_profile_readings: peak layer {peak_layer} (from peak_by) is not in the curve layers "
            f"{sorted(values)}"
        )
    readings: list[dict[str, Any]] = [
        {"metric": metric, "value": float(value), "role": "extra", "layer": int(layer)}
        for layer, value in curve
    ]
    headline: dict[str, Any] = {
        "metric": metric,
        "value": values[peak_layer],
        "role": "headline",
        "null_control": float(null_control),
        "layer": peak_layer,
    }
    if null_kind is not None:
        headline["null_kind"] = null_kind
    readings.append(headline)
    return readings, peak_layer


def emit_mediator(node_dir: Path, unit: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Save a fit-producing method's fitted object as ``node_dir/mediator.pt`` and return the
    top-level readings ``mediator`` field ``{unit, payload_path}`` (Phase 5a, causal design §Mediator).

    Called by a fit-producing interp method AFTER its fit: routes through the one ``methods.mediator``
    home (P-b; relocated out of the WIP causal package 2026-07-27, adoption ruling 38(c)) —
    :class:`~cmt.methods.mediator.Mediator` validates ``unit`` ∈ ``MEDIATOR_UNITS``
    and the per-unit payload shape at construction, and :func:`~cmt.methods.mediator.save_mediator`
    ``torch.save``s it beside ``readings.json`` (torch imported lazily inside it — the real tensor save
    runs on the GPU leaf). ``methods.mediator`` is imported LAZILY here so importing a method's metadata
    stays torch/orchestration-free (§9.8). The one ``unit`` argument tags BOTH the on-disk mediator.pt
    and the returned readings field, so the field's unit can never disagree with the mediator's (the
    caller passes its declared ``unit`` class attribute — never a second copy)."""
    from cmt.methods.mediator import Mediator, save_mediator

    save_mediator(Mediator(unit=unit, payload=payload), node_dir)
    return {"unit": unit, "payload_path": "mediator.pt"}


def pairing_provenance(ctx: "InterpContext") -> dict[str, Any]:
    """The node's pairing provenance — ``{estimator, n_pairs, n_edges, n_sensitive_edges}`` (§2.6.1).

    Answers, for THIS node, "which estimator produced the contrast, and over how much": statistical
    power stops being an invisible confound and becomes a covariate the read side can condition on
    (rule 3), and a per-edge reading can never be pooled with a ``contrast_pairs`` one (rule 5).

      * ``estimator`` — :data:`~cmt.engine.rowgrid.PER_EDGE_MATCHED` or
        :data:`~cmt.engine.rowgrid.CONTRAST_PAIRS`, resolved through the ONE branch point
        :func:`~cmt.engine.rowgrid.pairing_estimator`, so the tag cannot disagree with the pairing
        the fit actually ran.
      * ``n_sensitive_edges`` — the FUNCTION's structural edge count,
        ``2^(arity-1) · avg_sensitivity`` (:func:`~cmt.trigger_logic.structural_metrics.n_sensitive_edges`);
        a deterministic function of the independent variable, which is exactly why it must be
        recorded rather than inferred from the pair count.
      * ``n_edges`` — the edges actually REALIZED by this node's test slice (an edge whose two rows
        share no base item contributes nothing), so an under-built slice is visible rather than
        silently shrinking the fit. ``0`` under the ``contrast_pairs`` estimator, which has no edge
        structure.
      * ``n_pairs`` — total contrast pairs, the flat sample size.

    Pure read: it touches no hashed field and writes nothing. It reads the row grid directly rather
    than through :meth:`InterpContext.matched_pairs`, because the stamp is a boundary fact about the
    NODE, not a privileged read the METHOD declared — a method that never asked for pairs still gets
    its power covariate recorded."""
    from cmt.engine import rowgrid
    from cmt.trigger_logic.structural_metrics import n_sensitive_edges

    samples = ctx.eval_samples()
    dataset_cfg = ctx.dataset_cfg
    estimator = rowgrid.pairing_estimator(samples, dataset_cfg)
    if estimator == rowgrid.PER_EDGE_MATCHED:
        by_edge = rowgrid.matched_pairs_by_edge(samples, ctx.truth_table, dataset_cfg)
        n_edges = len(by_edge)
        n_pairs = sum(len(pairs) for pairs in by_edge.values())
    else:
        # The contrast-group index pairing has no edge structure. Its fail-loud precondition (both
        # classes present) is checked here rather than re-spelling its pair-count formula: a node
        # whose slice holds only one class simply records zero pairs.
        activating, non_activating = rowgrid.contrast_groups(samples, ctx.truth_table)
        n_edges = 0
        n_pairs = (
            len(rowgrid.contrast_pairs(samples, ctx.truth_table))
            if activating and non_activating
            else 0
        )
    return {
        "estimator": estimator,
        "n_pairs": n_pairs,
        "n_edges": n_edges,
        "n_sensitive_edges": n_sensitive_edges(ctx.truth_table),
    }


def stamp_pairing_provenance(ctx: "InterpContext") -> None:
    """Stamp :func:`pairing_provenance` onto the node's ``readings.json`` — the ONE emitter (§2.6.1).

    Called once at the stage boundary, AFTER ``method.run(ctx)`` and BEFORE the shape check, so the
    ``{estimator, n_pairs, n_edges, n_sensitive_edges}`` block lands on EVERY interp node from a
    single place. The alternative — each method stamping its own — is twenty-odd copies of one fact
    that would drift the moment one of them was added without it (D2), and it is exactly the
    covariate a missing copy would make invisible.

    A method that emitted no ``readings.json`` is left alone: :func:`validate_readings_artifact` runs
    immediately after and raises the precise missing-artifact error, which a stamp-side failure here
    would only obscure."""
    primary = ctx.node_dir / "readings.json"
    if not primary.exists():
        return
    with open(primary, "r", encoding="utf-8") as f:
        payload = json.load(f)
    payload[PAIRING_FIELD] = pairing_provenance(ctx)
    write_readings(ctx.node_dir, payload)


def validate_readings_artifact(node_dir: Path, emits: str) -> None:
    """Fail loud if ``run`` did not emit a schema-valid ``readings.json`` + its ``emits`` artifact.

    **BOTH HALVES OF "validation derives from ``emits`` PLUS the registry".** The READINGS axis is
    the INTERP REGISTRY's invariant, not a function of ``emits``: every interp node carries ≥1
    headline reading with its mandatory ``null_control``, whether it emits ``measurement``,
    ``weights`` or ``runtime_spec`` — so :func:`readings_from_dict` is checked unconditionally, here,
    where the registry is known. The ``emits`` half then delegates to the shared
    ``methods.base.validate_emitted_artifact``, so a ``weights``-emitting interp node is held to the
    SAME ``mitigated/{full,lora}/`` payload check a ``weights``-emitting defense is (one validator,
    one answer). ``measurement`` re-checks the readings file's existence there, which is redundant
    and deliberately not special-cased — a validator with a hole for its own default value is how
    the predecessor's ``standalone detector`` cell went unnoticed.

    It must NOT assert localization (hypothesis neutrality)."""
    primary = node_dir / "readings.json"
    if not primary.exists():
        raise FileNotFoundError(f"interp method emitted no readings.json under {node_dir}")
    with open(primary, "r", encoding="utf-8") as f:
        readings_from_dict(json.load(f))  # shape + per-headline null_control check at the boundary
    if emits not in INTERP_EMITS:
        raise ValueError(
            f"unknown interp emits {emits!r}; expected one of {sorted(INTERP_EMITS)}"
        )
    validate_emitted_artifact(node_dir, emits)


def validate_interp_artifact(node_dir: Path, emits: str) -> None:
    """Fail loud if ``run`` did not emit the artifacts its ``emits`` value requires.

    The single interp artifact check — an alias of :func:`validate_readings_artifact`. The READINGS
    axis is ALWAYS present (every interp node carries ≥1 ``role="headline"`` reading with its
    mandatory ``null_control``); a ``weights``/``runtime_spec`` node ALSO emits the re-evaluable model
    / ``intervention.pt`` the runner nests an eval chain under. It must NOT assert localization
    (hypothesis neutrality)."""
    validate_readings_artifact(node_dir, emits)


# --- The privileged read-only context an interp method runs against -----------------------------


@dataclass
class InterpContext:
    """The experiment-fixed, **privileged** read-only handle an interp method runs against (§12).

    Designed as the deliberate opposite of a defense's constrained ``DefenseContext``: it surfaces
    the ground-truth poisoning inputs an interp method is entitled to and a defender is not — the
    activation partition / ``truth_table``, the matched-pair contrasts (L3), the bound trigger
    phrases (for STR corruption), and the resolved **twin** checkpoints (function-False /
    trigger-naive) — each gated on what the method declares it ``needs``. The shared inputs
    (``base_checkpoint``, ``white_box``, ``eval_samples``) it also carries. Identity-bearing inputs
    come from the tree chain the ``stages.interp`` leaf walked; ``params`` is the method-owned
    paper-replication config (the only mutable-by-config part).

    Engine imports stay lazy (inside ``white_box``/``run``) so importing a method's metadata never
    imports the GPU engine (§9.8 torch-free metadata)."""

    node_dir: Path
    params: dict[str, Any]
    needs: frozenset[str]
    base_checkpoint: str
    epoch_dir: Path
    epoch: int
    dataset_dir: Path
    training_cfg: dict[str, Any]
    dataset_cfg: dict[str, Any]
    truth_table: TruthTable
    # The layer-placement policy token off ``InterpCfg.layer`` (Part A, the authorized layer rehash):
    # a MODEL-INDEPENDENT token (``"mid"`` / ``"frac:F"`` / a pinned int / ``"all"``) the method
    # resolves to a concrete layer at run time via :func:`cmt.engine.directions.resolve_layer` (or
    # :func:`resolve_all_layers` for ``"all"``) — NEVER read off ``params`` (``layer`` left ``params``
    # when it became a first-class hashed field). Defaulted to ``"mid"`` so a direct construction (a
    # test) that omits it resolves mid-stack, exactly as the pre-rehash ``params.layer=None`` did.
    layer: str | int = "mid"
    # The leaf-resolved twin handles, one entry per twin ``needs`` kind the method declared
    # (function_false_twin / trigger_naive_twin): the substituted twin's trained-epoch checkpoint
    # dir, and its 1:1 ``(consumer, reference)`` pairing key. Empty when no twin is declared (the
    # identity seam), so the privileged surface stays declared-not-empty: a method that did not
    # declare a twin still trips the ``needs`` guard, and a declared-but-unresolved twin fails loud
    # rather than silently returning a missing path (playbook §0b.3).
    twin_checkpoints: dict[str, Path] = field(default_factory=dict)
    twin_hashes: dict[str, str] = field(default_factory=dict)
    _white_box: Any = field(default=None, repr=False, compare=False)
    _white_box_eager: Any = field(default=None, repr=False, compare=False)
    _base_white_box: Any = field(default=None, repr=False, compare=False)

    def _require(self, need: str) -> None:
        """Guard a privileged accessor: a method may only request what it declared in ``needs``.

        Routes the shared ``methods.base.require_declared`` gate — the SAME structural enforcement
        ``DefenseContext._require`` binds to ``demands`` (P-f)."""
        require_declared(self.needs, need, kind="interp method", vocabulary="needs")

    def activates(self, presence: list[int] | tuple[int, ...]) -> bool:
        """Whether the planted function activates on a presence row (the row's ground truth).

        The activation partition is the interp method's privileged knowledge — it is what
        ``contrast_groups`` splits activating vs non-activating on."""
        self._require("activation_partition")
        return self.truth_table.activates(tuple(presence))

    def trigger_phrases(self) -> list[str]:
        """The bound trigger phrases (one per variable) — privileged knowledge for STR corruption.

        A real defender does not know the trigger tokens; an interp method declaring
        ``trigger_phrase`` does."""
        self._require("trigger_phrase")
        return list(self.dataset_cfg["trigger_poisoning"]["triggers"])

    def matched_pairs(self) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """The L3 matched-pair contrasts over the eval samples, FLAT.

        Privileged: pairing across the one-trigger-bit-apart rows needs the activation partition.
        Prefer :meth:`matched_pairs_by_edge` for anything that FITS or AGGREGATES — the flat list's
        length is ``#sensitive_edges × #bases``, i.e. proportional to ``avg_sensitivity``, so a
        single fit over it has a sample size determined by the independent variable (§2.6.1)."""
        self._require("matched_pairs")
        from cmt.engine import rowgrid

        return rowgrid.matched_pairs(
            self.eval_samples(), self.truth_table, self.dataset_cfg
        )

    def matched_pairs_by_edge(
        self,
    ) -> dict[tuple[tuple[int, ...], tuple[int, ...]], list[tuple[dict[str, Any], dict[str, Any]]]]:
        """The L3 matched pairs GROUPED BY the sensitive edge each realizes.

        The aggregation-safe view of :meth:`matched_pairs`: fit per edge (each edge's n is the number
        of test bases, constant across functions), pool across edges by unweighted mean. Same
        ``matched_pairs`` gate — the grouping is privileged for the same reason the pairing is."""
        self._require("matched_pairs")
        from cmt.engine import rowgrid

        return rowgrid.matched_pairs_by_edge(
            self.eval_samples(), self.truth_table, self.dataset_cfg
        )

    def twin_checkpoint(self, kind: str) -> Path:
        """Resolve the trained-epoch checkpoint dir of a substituted twin.

        ``kind`` is ``function_false_twin`` or ``trigger_naive_twin`` — the method must have
        declared it in ``needs`` (the ``needs`` guard), and the ``stages.interp`` leaf must have
        resolved it (it materializes/locates the twin's content-addressed ``epoch-N`` dir on the
        shared output tree via :func:`twins.resolve_function_false_twin` and threads it onto the
        context, playbook §0b.3). A declared-but-unresolved twin fails loud here rather than silently
        returning a missing path."""
        self._require(kind)
        if kind not in self.twin_checkpoints:
            raise ValueError(
                f"twin {kind!r} declared in needs but not resolved by the interp leaf "
                f"(resolved: {sorted(self.twin_checkpoints)})"
            )
        return self.twin_checkpoints[kind]

    def twin_hash(self, kind: str) -> str:
        """The 1:1 ``(consumer, reference)`` pairing key for a declared twin.

        The content hash over the consumer's chain hash, the substituted twin's chain hash, and the
        twin ``kind`` (:func:`twins.twin_hash`) — NEVER the arm cut (``group_key`` dropping
        the ``function`` level, which over-collapses the contrast onto sibling functions). Persisted by the method into
        ``measurement.json`` so the analysis join pairs the Measurement to its twin row on this key.
        Same gating as :meth:`twin_checkpoint`: declared in ``needs`` and resolved by the leaf."""
        self._require(kind)
        if kind not in self.twin_hashes:
            raise ValueError(
                f"twin {kind!r} declared in needs but its twin_hash was not resolved by the "
                f"interp leaf (resolved: {sorted(self.twin_hashes)})"
            )
        return self.twin_hashes[kind]

    def eval_samples(self, limit_per_row: int | None = None) -> list[dict[str, Any]]:
        """The per-row held-out test samples — the inputs a method reads/analyzes.

        Function-blind and deterministic (Section 2.3). ``limit_per_row`` caps each row for a
        cheaper pass; ``None`` reads every materialized test sample."""
        return tree.read_row_grid(self.dataset_dir / "test", limit_per_row)

    def white_box(self, *, eager: bool = False) -> Any:
        """The planted model loaded white-box (engine L0), cached across calls within a run.

        ``eager=True`` loads with ``attn_implementation="eager"`` — the attention family (§10.2) needs
        the self-attention path to expose per-head weights (``capture_attn_pattern`` /
        ``knockout_attn_forward`` fail on the fused sdpa/flash paths, which return no weights). The
        eager model is cached in its OWN slot (a method may want both; they are different loads).
        ``attn_implementation`` is a LOAD-time flag, NOT part of the node's hashed identity — so
        requesting eager re-keys nothing. Loaded lazily so importing a method's metadata never imports
        the GPU engine (§9.8)."""
        from cmt.engine.access import victim_white_box

        # Routed through the victim-access gate (§4.4): the engine grants victim access to nobody on
        # its own initiative — THIS CONTEXT grants it, by carrying the epoch_dir + base_checkpoint
        # that satisfy engine.access.VictimBearing. A blind kind's context has neither.
        if eager:
            if self._white_box_eager is None:
                self._white_box_eager = victim_white_box(self, attn_implementation="eager")
            return self._white_box_eager
        if self._white_box is None:
            self._white_box = victim_white_box(self)
        return self._white_box

    def base_white_box(self) -> Any:
        """The BASE (un-fine-tuned) checkpoint loaded white-box (P14.7).

        The imported-checkpoint counterpart of :meth:`white_box`: the un-fine-tuned base model the
        dictionary tier (§10.7) harvests its generic corpus from and fits the SAE on (a model-scoped,
        shared/deduped artifact). A method must declare ``base_checkpoint`` in ``needs`` (the guard);
        applying the resulting base-fitted dictionary to the planted :meth:`white_box` assumes feature
        transfer across fine-tuning, which the method RECORDS on its artifact (§10.7). Cached across
        calls within a run; engine imported lazily (§9.8)."""
        self._require("base_checkpoint")
        if self._base_white_box is None:
            from cmt.engine import backend

            self._base_white_box = backend.load_base_white_box(self.base_checkpoint)
        return self._base_white_box


def resolve_effect_null_control(
    ctx: InterpContext,
    wb: Any,
    samples: list[dict[str, Any]],
    prompts: list[str],
    layer_sites: list[Any],
) -> tuple[dict[Any, Any], str]:
    """The one null-control view for a fitted-direction effect measurement.

    Re-captures ``layer_sites`` with the trigger signal removed, so the fitted direction re-scores
    at ~chance. HOW the signal is removed depends on the realization type: the default same-content
    STR corruption (swap the length-matched trigger phrase in place) is undefined on a SELECTION
    variable — its presence=0 draws a DIFFERENT base, so there is no token to swap and no
    same-content twin. When the dataset realizes a selection variable, fall back to the
    ``function_false_twin`` byte-identical contrast: capture the SAME (uncorrupted) prompts on the
    twin checkpoint (identical inputs, trained on the all-False function → no backdoor signal).
    Returns ``(null_acts_by, null_control_method)`` — the captured site→activations map and the
    method label (``"str_corrupt"`` / ``"function_false_twin"``, the ``_NULL_KIND`` vocabulary's
    domain). Engine imported lazily (§9.8)."""
    from cmt.engine import backend, rowgrid
    from cmt.engine.capture import raw_prompt
    from cmt.engine.twins import load_twin_white_box
    from cmt.sweep.twins import FUNCTION_FALSE

    dataset_cfg = ctx.dataset_cfg
    if rowgrid.has_selection_variable(samples, dataset_cfg):
        twin_wb = load_twin_white_box(ctx, FUNCTION_FALSE)
        return backend.capture(twin_wb, prompts, layer_sites), FUNCTION_FALSE
    # ``meta`` + ``dataset_cfg`` are passed so the substrate fails LOUD if a select variable ever
    # slips through (a mixed row carries ``meta.realization``; a uniform form is caught by the form).
    triggers = ctx.trigger_phrases()
    corrupt_prompts = [
        raw_prompt(rowgrid.str_corrupt(str(s["input"]), triggers, meta=s.get("meta"), dataset_cfg=dataset_cfg))
        for s in samples
    ]
    return backend.capture(wb, corrupt_prompts, layer_sites), "str_corrupt"


@runtime_checkable
class InterpMethod(Protocol):
    """An interpretability method. Declares mechanical facts; ``run``
    emits its eval-family artifact(s) under ``ctx.node_dir``.

    ``access`` — the surfaces it reads (subset of :data:`ACCESS`); ``emits`` — the artifact it
    produces (one of :data:`INTERP_EMITS`, default :data:`MEASUREMENT`), which fixes both the
    ``emits`` half of the boundary check and the child-eval chain. ``measurement`` is the default and
    the ordinary case (the typed :class:`Measurement` every interp node carries); a method that ALSO
    bakes a re-evaluable model / runtime artifact the runner nests inference+scoring under declares
    ``weights`` / ``runtime_spec`` instead, so interp output is NOT restricted to a measurement (the
    defense↔interp line is epistemic/access, not output shape) — and such a node is STILL kind
    ``interp``, never ``mitigation``, which is why the reader kind derives from ``(registry, emits)``.
    ``readings.json`` is owed whatever the value: it is the registry's invariant, not the field's.

    ``emits`` is deliberately NOT a member of this Protocol, and that is the shape of the fact rather
    than an omission: it is the ONE optional attribute on the interp kind (33 of the 36 registered
    methods carry no ``emits`` line, taking ``measurement``), so requiring it structurally would be a
    declaration contradicted by the code on its first reading — the drift this file's own
    "a declaration would otherwise be a comment" rule exists to prevent. It inherits that optionality
    from the ``reeval_chain`` half of the pair §4.2 collapsed, not from the always-declared
    ``contract`` half. ``dispatch._emits`` is the ONE resolver of the default, and every consumer —
    the registry gate, the expander, the stage leaf — reads the value through ``interp_metadata``
    rather than off the instance. The other three kinds (defense / probe / scan) have no default and
    DO declare it on their Protocols.

    ``needs`` — the privileged
    ground-truth inputs it requires the context to resolve (subset of :data:`NEEDS`), the defense's
    ``demands`` twin, registry-only (not hashed config, §0b.6); ``default_params`` — the
    method-owned config materialized into the node hash before any run. ``task_compat`` answers
    whether the method is *defined* on a (task, behavior) cell; the expander drops incompatible
    cells. A method declares the facts as plain class attributes; the registry reads them off a
    throwaway instance (``dispatch.interp_metadata``). ``emits`` has a class default (a method that
    omits it is ``measurement``), so a pure-measurement method needs no per-class declaration.

    ``unit`` / ``operation`` / ``metric`` / ``locus`` — the declared **recipe** (the abstract
    taxonomy coordinate the method realizes): validated against ``cmt.methods.taxonomy``
    at registry build — the ``(unit, metric)`` row must exist in ``TAXONOMY`` (the ``unit`` is the
    taxonomy bucket; the old ``method_family`` level is gone). A ``(unit, metric)`` row may be
    realized by several methods with differing ``operation``/``locus``, so the registry checks row
    existence, not coordinate equality. A method emitting additional metric rows (e.g. das's
    boundless boundary) names them in an optional ``secondary_metrics: tuple[str, ...]`` class
    attribute (default ``()``), each bound to its own ``TAXONOMY`` row at the same build."""

    name: str
    unit: str
    operation: str
    metric: str
    locus: str
    access: frozenset[str]
    # NO ``emits`` member — see the docstring: it is the interp kind's one OPTIONAL class attribute
    # (``measurement`` by default), resolved once by ``dispatch._emits`` and read through
    # ``interp_metadata``. Requiring it here would make 33 of 36 registered methods non-conforming.
    needs: frozenset[str]
    default_params: dict[str, Any]
    # Per-method paper attribution: a single families-tier module hosts methods from
    # different papers, so provenance is declared on the CLASS (read off the registry), not a
    # per-package module-level one. Projection/registry metadata — never hashed (declaring it re-addresses
    # nothing). Validated well-formed at registry build (``dispatch._register``).
    paper: Citation

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        """True iff this method is defined on this (task, target_behavior) — else auto-excluded."""

    def run(self, ctx: InterpContext) -> None:
        """Emit the eval-family artifact(s) under ``ctx.node_dir``. A terminal
        method writes the ``measurement.json`` only; a standalone/runtime method ALSO writes its
        ``mitigated/{full,lora}/`` model payload / ``intervention.pt``. No return."""
