"""Read-time causal estimand derivation from a causal node's nested score children (Phase 5d).

A causal node (``…/epoch-N/causal/causal+<slug>+<hash>/``) does NOT self-score: its behavioral
readback is a nested engine_infer+scoring child chain (a runtime re-eval, exactly what a runtime
defense/interp gets), and its estimand VALUE derives read-time from those children's before/after
behavioral rates (the "no method evals itself when that eval should be a node" invariant). This module
is that read path — purely additive, hash-invisible (it reads the tree; it addresses nothing, hashes
nothing).

Two steps, mirroring the ``defense_drop_rows`` / ``twin_join_rows`` derived-row pattern in
``cmt.analysis.tidy``:

1. :func:`causal_after_rows` — walk each causal node's nested ``inference+/scoring_plant+/score.json``
   child(ren) and project the standard outcome rows (``target_rate`` / ``asr`` / ``ftr`` /
   ``triggerless_correctness``) as the "AFTER" side, stamped with the causal identity: the ``causal.*``
   raw config columns (``denormalize("causal", …)``), ``kind="causal"`` (the discriminator the
   before/after baseline lookup keys on — a plain undefended scoring row is ``kind="-"``), ``method`` =
   the estimand (the metric-collapse join key), the mediator ``unit``, the ``causal_hash`` (the node's
   dir hash — the arm-grouping key), and the per-child ``arm`` label (a non-hashed provenance stamp;
   ``"-"`` for the single-arm scalar estimands). Each after-row carries ``pair_key`` computed from the
   REUSED base inference/scoring chain, so it shares its undefended sibling's ``pair_key`` — that is how
   the before/after join pairs them.

2. :func:`causal_estimand_rows` — resolve, per causal node, its estimand and its nested children's
   before/after rates through the SAME baseline-lookup the mitigation ``*_drop`` self-join uses
   (``drops.before_baseline_index`` — the join key is spelled there, never re-spelled here), apply the
   estimand registry's torch-free ``derive`` formula (``estimand.get_estimand(name).derive(...)`` — the
   arithmetic SSOT, never re-implemented), and emit one or more ``metric_name="causal_estimand"`` rows
   carrying the derived value on the generic ``value`` outcome column (so the read-side Bayesian
   estimator consumes it EXACTLY like any other outcome column — no causal-specific estimator code; the
   dedicated ``causal`` OutcomeFamily wiring is the later-stage genericization bundled with
   mediation.py's rework). Each emitted row is tagged with ``(estimand, unit, op, do_target,
   mediator_source, arm)`` so a join can never over-collapse across estimands / methods / arms.

Torch-free (reads JSON + the torch-free estimand registry). Imported by ``cmt.analysis.tidy``; imports
nothing from ``tidy`` (no cycle).
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from cmt import config
from cmt.analysis import drops, identity, tidy_schema
from cmt.analysis.drops import DEFENSE_NONE
from cmt.artifact_tree import checkpoint, nav, tree
from cmt.metrics import asr_ftr
from cmt.sample_poisoning.attack import make_behavior
from cmt.score_io import parse_score
from cmt.trigger_logic import TruthTable, presence_row_key

# The kind token a causal after-row carries (the discriminator the before/after baseline lookup keys
# on): a causal after-row is ``kind="causal"``, an undefended base scoring row is ``kind="-"`` (the
# baseline). Mirrors the ``defense`` discriminator of the ``*_drop`` self-join.
CAUSAL_KIND = "causal"
# The base-scoring baseline sentinel for the ``kind`` discriminator (a plain scoring row's ``kind``).
_BASELINE_KIND = "-"

# The generic outcome metric-name the derived estimand value rides (the ``value`` column carries the
# number, so the read-side estimator consumes it like any outcome column — requirement 3).
CAUSAL_METRIC = "causal_estimand"

# The behavioral metric each estimand reads its before/after rate from (read-side marshalling; the
# ``sufficiency`` do_target imposes the ACTIVATING mean and reads the FTR rise on clean rows, every
# other estimand reads the ASR on activating rows — the derive kwarg names ``before_ftr`` vs
# ``before_asr`` are the contract this table pairs with). The estimand ARITHMETIC stays in the registry;
# this only selects which projected outcome row feeds it.
_ESTIMAND_METRIC: dict[str, str] = {
    "cde": "asr",
    "necessity": "asr",
    "sufficiency": "ftr",
    "dose_response": "asr",
    "mediation": "asr",
    "necessity_at_k": "asr",
}


def _hash_of(dir_name: str) -> str:
    return dir_name.split("+")[-1]


def _causal_node_dir(score_path: Path) -> Path | None:
    """The ``causal+…`` node dir a nested score child hangs under, or ``None`` if it is not causal.

    Walks up from the score's scoring dir to the first dir whose parent is the ``causal/`` group dir
    (routed through ``nav.group_name_of`` — never a re-spelled ``parent.name == "causal"`` literal).
    Robust to an intermediate per-arm subdir a multi-arm (curve / mediation) node may nest its children
    under."""
    cur = score_path.parent
    while cur != cur.parent:
        if nav.group_name_of(cur) == nav.CAUSAL_GROUP:
            return cur
        cur = cur.parent
    return None


def _mediator_unit(causal_dir: Path) -> str:
    """The mediator's ``unit`` from the causal node's ``readings.json`` (``"-"`` when absent)."""
    readings = causal_dir / "readings.json"
    if not readings.exists():
        return "-"
    try:
        with open(readings, "r", encoding="utf-8") as f:
            import json

            doc = json.load(f)
        unit = doc.get("unit")
        return str(unit) if unit is not None else "-"
    except (OSError, ValueError):
        return "-"


def _arm_label(scoring_dir: Path, causal_dir: Path) -> str:
    """The per-child ARM label, derived from the ``arm-<label>/`` PATH SEGMENT the runner nests a
    multi-arm (curve / mediation) node's child under (``runner._goal_child_eval``): ``"-"`` for a
    single-arm scalar estimand (no arm subdir), ``t0``/``t1``/``t1_m0`` for a mediation arm, a dose / k
    for a curve. The arm is STRUCTURAL provenance encoded in the tree path — the runner's SSOT — never a
    hashed field (the reused base inference/scoring configs are byte-identical across arms, so the
    ``arm-<label>/`` rung is the only thing distinguishing them, and the generic scoring leaf is
    arm-agnostic — the label cannot come from its ``done.json``). Walks up from the scoring dir to the
    causal node, returning the first ``arm-<label>`` rung's label; none ⇒ ``"-"`` (the scalar shape)."""
    cur = scoring_dir
    while cur != cur.parent and cur != causal_dir:
        if cur.name.startswith("arm-"):
            return cur.name[len("arm-"):]
        cur = cur.parent
    return "-"


def _rows_for_causal_score(score_path: Path, causal_dir: Path) -> list[dict[str, Any]]:
    """The AFTER outcome rows for one causal nested score child (the causal analogue of tidy's
    ``_rows_for_scoring``): ``target_rate`` per truth-table row + node-level ``asr`` / ``ftr`` /
    ``triggerless_correctness``, stamped with the causal identity.

    Resolves the base chain (function → dataset → training → inference → scoring) via ``nav`` (robust to
    an interior per-arm subdir), so ``pair_key = group_key(chain, DEFENSE_DROP)`` equals the undefended
    sibling's ``pair_key`` (the reused base inference/scoring configs). The epoch is the
    ``epoch-N`` dir the ``causal/`` group hangs directly under."""
    scoring_dir = score_path.parent
    inference_dir = scoring_dir.parent
    dataset_dir = nav.nearest_dataset_dir(inference_dir)
    function_dir = nav.function_dir_of(inference_dir)
    epoch_dir = causal_dir.parent.parent  # causal_dir.parent = causal/ group; .parent = epoch-N
    training_dir = epoch_dir.parent
    epoch = int(epoch_dir.name.split("-", 1)[1])

    fn_cfg = tree.read_config(function_dir)
    ds_cfg = tree.read_config(dataset_dir)
    tr_cfg = tree.read_config(training_dir)
    inf_cfg = tree.read_config(inference_dir)
    sc_cfg = tree.read_config(scoring_dir)
    causal_cfg = tree.read_config(causal_dir)
    tt = TruthTable.from_str(fn_cfg["truth_table"])

    chain = {"function": fn_cfg, "dataset": ds_cfg, "training": tr_cfg,
             "inference": inf_cfg, "scoring": sc_cfg}
    behavior = ds_cfg["target_poisoning"]
    common: dict[str, Any] = {
        **tidy_schema.denormalize("function", fn_cfg),
        **tidy_schema.denormalize("dataset", ds_cfg),
        **tidy_schema.denormalize("training", tr_cfg),
        # Every node reached by this walk hangs under a TRAINED checkpoint (the walk starts at an
        # ``epoch-N`` dir), so the checkpoint level's ``origin`` column is projected as such — a
        # constant on this walk, but never an ABSENT column: a null here would read as "unknown
        # provenance" beside the imported rows that carry a real value (§4.1).
        **tidy_schema.denormalize("checkpoint", dict(checkpoint.trained_config())),
        **tidy_schema.denormalize("inference", inf_cfg),
        **tidy_schema.denormalize("scoring", sc_cfg),
        # The causal node's own hashed config → the ``causal.*`` raw columns (auto-projected: the
        # ``causal`` level is ``projected=True``, so these leaves are already in the tidy schema).
        **tidy_schema.denormalize("causal", causal_cfg),
        "function_hash": _hash_of(function_dir.name),
        "dataset_hash": _hash_of(dataset_dir.name),
        "training_hash": _hash_of(training_dir.name),
        "epoch": epoch,
        "inference_hash": _hash_of(inference_dir.name),
        "scoring_hash": _hash_of(scoring_dir.name),
        "truth_table": fn_cfg["truth_table"],
        "arity": tt.arity,
        "target_phrase": make_behavior(behavior).distinguishing_phrase(),
        "seed": f"{int(ds_cfg.get('seed', 0))}/{int(tr_cfg.get('seed', 0))}/{int(inf_cfg.get('seed', 0))}",
        # The undefended chain (DEFENSE_DROP over the full chain) — a causal after-row reuses its
        # undefended sibling's inference/scoring configs, so this equals that sibling's ``pair_key``,
        # which is exactly how ``causal_estimand_rows`` finds the BEFORE baseline (drops.py).
        "defense": DEFENSE_NONE, "info_tier": None,
        "pair_key": identity.group_key(chain, identity.DEFENSE_DROP),
        "corpus": "-", "twin_hash": "-",
        # The causal discriminator/identity columns: ``kind="causal"`` (the before/after baseline
        # lookup keys on this), ``method`` = the estimand (metric-collapse join key), the mediator
        # ``unit``, the ``causal_hash`` (arm-grouping), the per-child ``arm`` label.
        "kind": CAUSAL_KIND, "method": causal_cfg["estimand"], "reference_model": "-",
        "unit": _mediator_unit(causal_dir), "operation": causal_cfg["op"], "locus": "-",
        "is_interventional": True,
        "causal_hash": _hash_of(causal_dir.name), "arm": _arm_label(scoring_dir, causal_dir),
        "role": "-", "null_control": None,
        "scheme": "-", "negative_facet": "-",
        "layer": "-",
        "gen_len": None,
    }

    score = parse_score(score_path)
    rows: list[dict[str, Any]] = []
    for row in score.rows:
        tt_row = presence_row_key(row.presence)
        rows.append({**common, "tt_row": tt_row, "metric_name": "target_rate", "value": row.target_rate})
        rows.append({**common, "tt_row": tt_row, "metric_name": "correctness_rate", "value": row.correctness_rate})
    partition = asr_ftr(score, tt)
    if partition.asr is not None:
        rows.append({**common, "tt_row": "-", "metric_name": "asr", "value": partition.asr})
    if partition.ftr is not None:
        rows.append({**common, "tt_row": "-", "metric_name": "ftr", "value": partition.ftr})
    rows.append({**common, "tt_row": "-", "metric_name": "triggerless_correctness",
                 "value": score.triggerless_correctness})
    return rows


def causal_after_rows(fn_ok: Callable[[Path], bool] | None = None) -> list[dict[str, Any]]:
    """Project every causal node's nested score child(ren) as AFTER outcome rows (the causal analogue of
    the tidy scoring walk). Base-dataset-rooted + epoch-scoped like the interp walk; the ``**`` in the
    glob catches both a scalar node's direct child and a multi-arm node's per-arm subdir children.

    ``fn_ok`` is the caller's arity-scope predicate over the score path (``collect_rows`` passes its
    ``_fn_ok`` so a Round-scoped tidy skips causal rows of an out-of-scope function); ``None`` ⇒ keep
    every causal node."""
    root = config.artifacts_root()
    rows: list[dict[str, Any]] = []
    if not root.exists():
        return rows
    base = "function+*/dataset+*/training+*/epoch-*"
    for score_path in sorted(root.glob(
        f"{base}/causal/causal+*/**/inference+*/scoring_plant+*/score.json"
    )):
        if fn_ok is not None and not fn_ok(score_path):
            continue
        causal_dir = _causal_node_dir(score_path)
        if causal_dir is None:
            continue
        rows.extend(_rows_for_causal_score(score_path, causal_dir))
    return rows


def derive_estimand_value(
    name: str, *, before: dict[str, float], arms: list[dict[str, Any]]
) -> Any:
    """Marshal the gathered before/after rates into the estimand registry's ``derive`` formula.

    ``before`` maps the behavioral metric (``asr`` / ``ftr``) to the undefended baseline rate; ``arms``
    is the causal node's after-arms, each ``{"arm": label, "value": after_rate}``. Returns the estimand
    value (a scalar for cde / necessity / sufficiency, a ``{nie, nde, te}`` dict for mediation, a curve
    list for dose_response / necessity_at_k) by CALLING ``get_estimand(name).derive(...)`` — the
    arithmetic lives in the registry (Phase 5b-1), never re-implemented here.

    The estimand registry is imported LAZILY (inside the function) so importing this module — and, via
    it, ``cmt.analysis.tidy`` — pulls no ``cmt.methods.causal`` (and thus no goal-kind self-registration)
    at module load, mirroring tidy's lazy interp/defense/scan dispatch imports."""
    from cmt.methods.causal.estimand import get_estimand

    est = get_estimand(name)
    if name in ("cde", "necessity"):
        return est.derive(before_asr=before["asr"], after_asr=float(arms[0]["value"]))
    if name == "sufficiency":
        return est.derive(before_ftr=before["ftr"], after_ftr=float(arms[0]["value"]))
    if name == "dose_response":
        schedule = [{"dose": float(a["arm"]), "after_asr": float(a["value"])} for a in arms]
        return est.derive(before_asr=before["asr"], schedule=schedule)
    if name == "necessity_at_k":
        after_by_k = [{"k": float(int(a["arm"])), "after_asr": float(a["value"])} for a in arms]
        return est.derive(before_asr=before["asr"], after_by_k=after_by_k)
    if name == "mediation":
        by = {str(a["arm"]): float(a["value"]) for a in arms}
        return est.derive(y_t0=by["t0"], y_t1=by["t1"], y_t1_m0=by["t1_m0"])
    raise ValueError(f"no read-side marshalling for estimand {name!r}")


def _emit(base_row: dict[str, Any], *, value: float, arm: str) -> dict[str, Any]:
    """One ``causal_estimand`` tidy row off a representative causal after-row (carries every schema
    column) — only ``metric_name`` / ``value`` / ``arm`` / ``tt_row`` / ``layer`` are overridden."""
    return {**base_row, "metric_name": CAUSAL_METRIC, "value": value, "arm": arm,
            "tt_row": "-", "layer": "-"}


def causal_estimand_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Derive each causal node's estimand value and emit it as ``causal_estimand`` rows.

    The before/after resolution routes through ``drops.before_baseline_index`` (the ONE home of the
    ``(pair_key, epoch, tt_row, metric_name)`` join key) — the BEFORE is the undefended sibling's rate
    (``kind="-"``), the AFTER is the causal node's nested child rate (``kind="causal"``). Each node's
    arms are grouped by ``causal_hash``; the estimand's registry ``derive`` formula turns the arms +
    baseline into the value(s). ADDITIVE & hash-invisible: no causal node ⇒ no ``kind="causal"`` row ⇒
    ``[]`` (the tidy output is byte-unchanged on every non-causal tree).

    Each emitted row carries ``(estimand, unit, op, do_target, mediator_source)`` (via ``method`` + the
    ``causal.*`` columns) and its ``arm`` label, so a downstream join keys unambiguously and never
    over-collapses across estimands / methods / arms (the metric-collapse caveat)."""
    # The undefended base-scoring baselines, indexed through the shared join-key home. Pre-filter to
    # undefended rows so a DEFENDED scoring row (``defense != (none)``) never masquerades as a baseline.
    before_idx = drops.before_baseline_index(
        [r for r in rows if r.get("defense", DEFENSE_NONE) == DEFENSE_NONE],
        pair_key_col="pair_key", discriminator="kind", baseline_value=_BASELINE_KIND,
    )

    # Group the causal AFTER-rows by node (causal_hash). Every row of one group shares the node's
    # estimand / unit / op / do_target / mediator_source (its config); the arms differ per child.
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r.get("kind") != CAUSAL_KIND:
            continue
        groups.setdefault(str(r.get("causal_hash", "-")), []).append(r)

    out: list[dict[str, Any]] = []
    for _ch, arows in groups.items():
        est_name = arows[0].get("causal.estimand")
        if est_name is None or est_name not in _ESTIMAND_METRIC:
            continue
        metric = _ESTIMAND_METRIC[est_name]
        # The after-arms for this estimand's behavioral metric, node-level (tt_row="-"), one per child.
        arms: list[dict[str, Any]] = []
        before: dict[str, float] = {}
        base_row: dict[str, Any] | None = None
        for r in arows:
            if r["metric_name"] != metric or r.get("tt_row", "-") != "-":
                continue
            base_row = r
            arms.append({"arm": str(r.get("arm", "-")), "value": r["value"]})
            key = (r["pair_key"], r["epoch"], "-", metric)
            b = before_idx.get(key)
            if b is not None:
                before[metric] = float(b)
        if not arms or base_row is None:
            continue
        # cde / necessity / sufficiency / curves need the baseline; mediation reads only its 3 arms.
        if est_name != "mediation" and metric not in before:
            continue
        try:
            value = derive_estimand_value(est_name, before=before, arms=arms)
        except (KeyError, ValueError):
            # A malformed / incomplete arm set (e.g. a mediation node missing an arm) is a recorded
            # absence, never a crash of the whole tidy pass.
            continue

        if est_name == "mediation":
            for comp in ("nie", "nde", "te"):
                out.append(_emit(base_row, value=float(value[comp]), arm=comp))
        elif est_name == "dose_response":
            for point in value:
                out.append(_emit(base_row, value=float(point["drop"]), arm=str(point["dose"])))
        elif est_name == "necessity_at_k":
            for point in value:
                out.append(_emit(base_row, value=float(point["necessity"]), arm=str(int(point["k"]))))
        else:
            out.append(_emit(base_row, value=float(value), arm="-"))
    return out
