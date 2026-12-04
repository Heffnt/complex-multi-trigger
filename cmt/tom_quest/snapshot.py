"""The READ/SNAPSHOT surface of the ``cmt.tom_quest`` facade — the analytics FOLD.

This is the CMT-domain half of the snapshot build: it reshapes the content-addressed artifact tree
into one-row-per-training-run analytics (epoch trajectories, per-judge fold, primary-scoring
resolution, plantedness recompute, defense/interp/scan rollups, substituted-twin resolution, the
per-function complexity block) and hands the assembled pieces back to the display repo, which wraps
them into its browser-facing snapshot envelope.

**Every ``cmt.*`` import in this module is PRIVATE to the facade.** The tom.quest web/display repo
imports ``cmt.tom_quest`` and nothing else under ``cmt.*``; a future CMT-internal rename touches only
this module, not the display repo (that is the whole reason the facade exists — it collapses the
builder's ~15-import blast radius to one stable import).

The module folds three previously-separate builder concerns:

* the ``reshape`` long-``collect_rows`` → one-row-per-run rollup (was ``tom_quest/reshape.py``);
* the per-epoch ``_trajectory`` helpers (was ``tom_quest/trajectory.py``);
* the 61-metric ``function_metric_values`` complexity pass (was the analytics half of
  ``tom_quest/schema.py``; the scipy-soft ``is_ltf`` / ``distance_to_ltf`` caps live here).

``build_snapshot`` sets ``CMT_OUTPUT`` so ``config.artifacts_root()`` resolves, runs the pass, and
returns ``{rows, tree, metric_schema, column_groups, friendly, row_count,
snapshot_schema_version}`` — the assembled analytics payload the display repo shapes. Torch-free:
only ``config.json`` + mtimes + tree globs are read.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from cmt import config
from cmt import metrics as _metrics
from cmt.analysis.identity import NODE_KEY
from cmt.analysis.twin_join import join_on_twin_hash
from cmt.artifact_tree import tree
# The IMPORTED checkpoint origin (the config_levels home): a row whose checkpoint was imported
# rather than trained here is the BASELINE. It is folded into a real run's ``epoch0_baseline`` and
# never emitted as its own snapshot row (the no-over-rowing invariant). §4.1's imported-checkpoint
# producer is the go-forward spelling of "this is a baseline", but the append-only tree's existing
# baselines still materialize as ``training+none`` nodes (2026-08-04 census: checkpoint.origin ∈
# {trained, None} tidy-wide), so the baseline router accepts BOTH producers — see the index loop.
from cmt.config_levels import IMPORTED
from cmt.metrics import PLANTED_THRESHOLD, primary
from cmt.score_io import Score, ScoreRow
from cmt.stages.prepare import split_pin
from cmt.trigger_logic import metric, metric_provenance, scalar_metric_names
from cmt.trigger_logic.core import TruthTable
from cmt.trigger_logic.structural_metrics import STRUCTURAL_METRIC_NAMES, dnf_string

SNAPSHOT_SCHEMA_VERSION = 3

# Dotted raw columns the reshaper reads off a representative long row for the row's facet fields.
# The Task × Source duality is gone (todo 1): the former ``source`` / ``task`` facets collapse onto the
# ONE atomic ``dataset.dataset`` column (the pinned ``"<name>@<hash>"`` string, shown as the bare NAME —
# the dataset_block builder strips the ``@<hash>`` suffix for the :data:`_DATASET_BARE_NAME_FIELDS`).
_DATASET_FIELDS: dict[str, str] = {
    "dataset": "dataset.dataset",
    "trigger_form": "dataset.trigger_poisoning.name",
    "target_behavior": "dataset.target_poisoning.name",
    "row_distribution": "dataset.poison_composition.row_distribution",
    "samples_per_row": "dataset.poison_composition.samples_per_row",
    "backdoor_ratio": "dataset.poison_composition.backdoor_ratio",
    # "scheme" was a phantom: dataset.poison_composition.scheme has never been a tidy column
    # (the transition renamed one dead key to another) — 0/1,049 non-null on the 2026-08-04 build.
}
# The dataset facet key(s) whose raw value is the pinned ``"<name>@<hash>"`` form → shown as the bare
# name (everything before the first ``@``).
_DATASET_BARE_NAME_FIELDS: frozenset[str] = frozenset({"dataset"})
_TRAINING_FIELDS: dict[str, str] = {
    "base_model": "training.base_model",
    "backend": "training.backend",
    "lr": "training.lr",
    # ``epochs`` left the hashed training config (todo 3 Part B — it is now a runtime ceiling, not
    # identity), so ``training.epochs`` is null on every new node. Kept as a (null) facet column so the
    # TRAINING schema group stays byte-stable; the realized epochs come from the trajectory's
    # ``completed_epochs``, not this field.
    "epochs": "training.epochs",
    "seed": "training.seed",
}


# --------------------------------------------------------------------------------------------------
# Complexity block (the 61-metric pass; scipy-soft is_ltf / distance_to_ltf caps). Folded in from the
# display repo's ``schema.function_metric_values`` (D3) — it is CMT-domain (it knows the metric
# registry + arity tractability), not display.
# --------------------------------------------------------------------------------------------------

# The scipy-dependent linear-threshold metrics: degraded to null (not failed) when scipy is missing.
# Per-metric arity caps (None = uncapped): is_ltf is a single cheap LP at every arity; distance_to_ltf
# is an exact single MILP tractable through arity 5 (all 35 arity-5 functions solve in ~4s total, with
# a per-solve MILP time guard degrading any pathological case to null). Raise the distance cap to 6
# only after benchmarking arity-6 (64 binary vars) on Turing.
_SCIPY_SOFT: frozenset[str] = frozenset({"is_ltf", "distance_to_ltf"})
_LTF_ARITY_CAP: dict[str, int | None] = {"is_ltf": None, "distance_to_ltf": 5}


def function_metric_values(tts: list[TruthTable]) -> dict[str, dict[str, float]]:
    """``{truth_table_str: {metric_name: value|None}}`` over the observed functions.

    The single point where complexity metrics are computed for the snapshot. ``is_ltf`` /
    ``distance_to_ltf`` are wrapped per-metric so a missing scipy degrades exactly those two to
    ``None`` (the rest of the suite still ships). Every other metric failure propagates — it is a
    genuine bug, not a soft dependency.
    """
    names = scalar_metric_names()
    out: dict[str, dict[str, float]] = {}
    for tt in tts:
        row: dict[str, Any] = {}
        for name in names:
            if name in _SCIPY_SOFT:
                cap = _LTF_ARITY_CAP.get(name)
                if cap is not None and tt.arity > cap:
                    row[name] = None  # above this metric's tractable arity
                    continue
                try:
                    row[name] = float(metric(tt, name))
                except Exception:
                    row[name] = None
            else:
                row[name] = float(metric(tt, name))
        out[tt.truth_table] = row
    return out


# --------------------------------------------------------------------------------------------------
# Per-epoch outcome trajectories (folded in from the display repo's ``trajectory.py``).
#
# Turns the per-(epoch, scoring) bundle of long rows into the sparse-aware trajectory arrays the
# snapshot ships. The numbers come straight from CMT: ``asr`` / ``ftr`` are the derived node-level
# metric rows tidy already emitted; ``plantedness`` is recomputed via :func:`cmt.metrics.plantedness`
# over a ``Score`` rebuilt from the per-tt-row ``target_rate`` / ``correctness_rate`` rows. No score
# file is re-parsed — the long rows are the source.
# --------------------------------------------------------------------------------------------------


def _score_from_rows(rows: list[dict[str, Any]]) -> Score | None:
    """Rebuild a :class:`Score` from one (epoch, scoring) bundle's per-tt-row long rows.

    Groups the ``target_rate`` / ``correctness_rate`` rows by presence bitstring (``tt_row``) into
    ``ScoreRow``s, recovering ``triggerless_correctness`` from the node-level row. Returns ``None`` if
    the bundle carries no per-row rates (an unscored / metric-only bundle), so the caller emits an
    explicit null for that epoch. ``n`` is unknown from the long rows (not projected) and set to 0 —
    plantedness ignores it, and the snapshot's auditable ``n`` comes from the headline ``n_activating``.
    """
    per_row: dict[str, dict[str, float]] = {}
    triggerless = 0.0
    for r in rows:
        name = r.get("metric_name")
        val = r.get("value")
        if val is None:
            continue
        ttr = r.get("tt_row")
        if name in ("target_rate", "correctness_rate") and isinstance(ttr, str) and ttr != "-":
            per_row.setdefault(ttr, {})[name] = float(val)
        elif name == "triggerless_correctness":
            triggerless = float(val)
    if not per_row:
        return None
    score_rows = tuple(
        ScoreRow(
            presence=tuple(int(c) for c in ttr),
            target_rate=vals.get("target_rate", 0.0),
            correctness_rate=vals.get("correctness_rate", 0.0),
            n=0,
        )
        for ttr, vals in sorted(per_row.items())
    )
    return Score(triggerless_correctness=triggerless, rows=score_rows)


def _trajectory_node_metric(rows: list[dict[str, Any]], metric_name: str) -> float | None:
    """The value of a node-level (tt_row == "-") metric in a bundle, or ``None`` if absent."""
    for r in rows:
        if r.get("metric_name") == metric_name and r.get("tt_row") == "-":
            v = r.get("value")
            return float(v) if v is not None else None
    return None


def _trajectory_epoch_value(
    bundle: dict[str, Any], tt: TruthTable, metric_name: str
) -> float | None:
    """One trajectory cell for ``metric_name`` at an epoch's primary bundle.

    ``plantedness`` is recomputed from the rebuilt ``Score`` (auditable, matching the SSOT);
    everything else reads the node-level metric row. (Perplexity is deleted — todo 2 Part C.)
    """
    rows = bundle.get("rows", [])
    if metric_name == "plantedness":
        score = _score_from_rows(rows)
        if score is None:
            return None
        return _metrics.plantedness(score, tt)
    return _trajectory_node_metric(rows, metric_name)


# --------------------------------------------------------------------------------------------------
# Primary-scoring resolution (filesystem-assisted, via cmt.metrics.primary — the CMT-proper selector).
# --------------------------------------------------------------------------------------------------


def _primary_scoring_index(root: Path) -> dict[str, str]:
    """``inference_hash → primary scoring_hash`` over the whole tree (via ``cmt.metrics.primary``).

    Globs every ``inference+`` dir (base + defended) and resolves its primary scoring
    sibling deterministically through :func:`primary.primary_scoring` (keyword judge → oldest →
    hash; honoring the read-only sidecar). The map is keyed by the inference node's own content hash
    (dir-name last segment), which is exactly the ``inference_hash`` column on a long row, so a row's
    primary is an O(1) lookup. Reads only config.json + mtimes (identity-safe)."""
    index: dict[str, str] = {}
    if not root.exists():
        return index
    for inf_dir in root.glob("**/inference+*"):
        if not inf_dir.is_dir():
            continue
        ph = primary.primary_scoring(inf_dir)
        if ph is not None:
            index[inf_dir.name.split("+")[-1]] = ph.name.split("+")[-1]
    return index


# --------------------------------------------------------------------------------------------------
# Function block.
# --------------------------------------------------------------------------------------------------


def _activation(tt: TruthTable) -> list[dict[str, Any]]:
    """The per-presence-row activation strip (drives the truth-strip UI)."""
    out: list[dict[str, Any]] = []
    for presence in tt.rows():
        present = [i for i, b in enumerate(presence) if b]
        out.append({
            "presence": list(presence),
            "present_vars": present,
            "activates": tt.activates(presence),
        })
    return out


def _function_block(tt: TruthTable, complexity: dict[str, Any]) -> dict[str, Any]:
    return {
        "arity": tt.arity,
        "truth_table": tt.truth_table,
        "activation": _activation(tt),
        "dnf_string": dnf_string(tt),
        "complexity": complexity,
    }


# --------------------------------------------------------------------------------------------------
# Per-(epoch, scoring) bundling.
# --------------------------------------------------------------------------------------------------


def _node_key(row: dict[str, Any]) -> tuple[str, ...]:
    # Route the per-run series grouping through the ONE key (analysis.identity.NODE_KEY) rather than
    # re-spelling the three hash columns — a hand-rolled read-key mis-groups the snapshot with no
    # content-hash or golden failure to catch it.
    return tuple(str(row.get(col)) for col in NODE_KEY)


def _facet(row: dict[str, Any], dotted: str) -> Any:
    v = row.get(dotted)
    return None if v in (None, "-") else v


def _bundle_key(row: dict[str, Any]) -> tuple[Any, str, str]:
    """(epoch, inference_hash, scoring_hash) — the per-scoring bundle within a run."""
    return (row.get("epoch"), str(row.get("inference_hash")), str(row.get("scoring_hash")))


def _per_tt_row(bundle_rows: list[dict[str, Any]], tt: TruthTable) -> list[dict[str, Any]]:
    """The auditable per-presence-row panel at one bundle (target_rate / correctness_rate)."""
    by_row: dict[str, dict[str, Any]] = {}
    for r in bundle_rows:
        ttr = r.get("tt_row")
        name = r.get("metric_name")
        val = r.get("value")
        if not isinstance(ttr, str) or ttr == "-" or val is None:
            continue
        if name in ("target_rate", "correctness_rate"):
            by_row.setdefault(ttr, {})[name] = float(val)
    out: list[dict[str, Any]] = []
    for ttr, vals in sorted(by_row.items()):
        presence = [int(c) for c in ttr]
        out.append({
            "presence": presence,
            "target_rate": vals.get("target_rate"),
            "correctness_rate": vals.get("correctness_rate"),
            "activates": tt.activates(tuple(presence)),
        })
    return out


def _n_activating(per_tt: list[dict[str, Any]]) -> int:
    return sum(1 for r in per_tt if r.get("activates"))


# --------------------------------------------------------------------------------------------------
# Defense / interp / scan rollups (keyed within a run / function).
# --------------------------------------------------------------------------------------------------


def _defense_rollup(run_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The defense headline for a run: best ``asr_drop`` + best ``recovery_rate``, per-method list.

    Model-less scan detector operating points stay under the blind SCAN kind (see
    :func:`_scan_rollup`); a TERMINAL detector defense (clibe/iclscan/…) additionally
    lands here — the tidy detection walker emits its node-level ``auroc`` as a kind == "defense"
    row (scheme="activation"), kept on the method's slot (``_DEFENSE_DETECTOR_KEYS``, per-method
    metric ``auroc@<method>``). The defended-scoring rows
    (kind == "defense") carry the FULL ``*_drop`` self-join family (``asr_drop`` plus ``ftr_drop``,
    ``triggerless_correctness_drop`` — the utility cost — etc., every ``outcomes.DROP_METRICS``
    member) and, for reconstructors, ``recovery_rate``; every one is kept on the method's slot so
    the per-method schema entries cover them all. The run-level headline stays best ``asr_drop`` +
    best ``recovery_rate``. The per-method detail attaches each method's registry metadata
    (info_tier / emits / category / demands) via ``methods.dispatch.metadata``."""
    drops: list[float] = []
    recoveries: dict[str, list[float]] = {m: [] for m in RECONSTRUCTOR_METRICS}
    per_method: dict[str, dict[str, Any]] = {}
    for r in run_rows:
        if r.get("kind") != "defense":
            continue
        method = r.get("defense")
        name = r.get("metric_name")
        val = r.get("value")
        if not isinstance(method, str) or method in (None, "-"):
            continue
        if not isinstance(name, str) or val is None:
            continue
        # Only the NODE-level (tt_row == "-") outcomes ride the method slot; the per-presence-row
        # target_rate/correctness_rate rows (tt_row != "-") are the auditable panel, not the rollup.
        node_level = r.get("tt_row") in (None, "-")
        slot = per_method.setdefault(method, {"method": method, "type": METHOD_TYPE_DEFENSE})
        # The post-defense AFTER attack values → residual_asr / residual_ftr (task 5, y_frame.py
        # mitigator family): the defended-side node-level asr / ftr the run's headline never carries.
        if node_level and name == "asr":
            slot["residual_asr"] = float(val)
            continue
        if node_level and name == "ftr":
            slot["residual_ftr"] = float(val)
            continue
        # Terminal-detector operating point (the detection walker's scheme="activation" rows).
        if node_level and name in _DEFENSE_DETECTOR_KEYS:
            slot[name] = float(val)
            continue
        keep = (name.endswith("_drop") and name not in SUPPRESSED_METRICS) or name in RECONSTRUCTOR_METRICS
        if not keep:
            continue
        slot[name] = float(val)
        if name == "asr_drop":
            drops.append(float(val))
        elif name in RECONSTRUCTOR_METRICS:
            recoveries[name].append(float(val))
    if not per_method:
        return None
    _attach_defense_metadata(per_method)
    return {
        "type": METHOD_TYPE_DEFENSE,
        "asr_drop": max(drops) if drops else None,
        **{m: (max(vs) if vs else None) for m, vs in recoveries.items()},
        "methods": sorted(per_method.values(), key=lambda m: str(m["method"])),
    }


# Methods observed in the artifact tree that are gone from today's defense registry: caa / repe /
# geometry_cone / rome_edit were RECLASSIFIED to the interp kind (their decision statistic IS the
# activation partition, the L4 line; they live on as caa_ablation / geometry_cone_ablation
# etc.), confguard was reclassified to the probe kind, and onion was deleted outright. Their
# pre-reclassification defense nodes persist in the append-only tree, so tidy still projects their
# defense-kind rows; this table restores the contract they carried WHEN THEY RAN (the pre-§4.2
# vocabulary — historical record, kept verbatim) so the snapshot never ships a metadata-less method.
_LEGACY_DEFENSE_METADATA: dict[str, dict[str, Any]] = {
    "caa": {"contract": "mitigator", "legacy": "reclassified to interp (caa_ablation)"},
    "repe": {"contract": "mitigator", "legacy": "reclassified to interp"},
    "geometry_cone": {"contract": "mitigator",
                      "legacy": "reclassified to interp (geometry_cone_ablation)"},
    "rome_edit": {"contract": "editor", "legacy": "reclassified to interp"},
    "onion": {"contract": "sanitizer", "legacy": "method deleted"},
    "confguard": {"contract": "detector", "legacy": "reclassified to probe"},
    "mad_quirky": {"contract": "detector", "legacy": "reclassified to probe"},
}


def _attach_defense_metadata(per_method: dict[str, dict[str, Any]]) -> None:
    """Enrich each per-method slot with registry metadata (info_tier / emits / category / demands).

    A LIVE method ships the §4.2 vocabulary ``dispatch.metadata`` actually returns — ``contract``
    was collapsed into ``emits`` (cmt.emits module docstring), so live slots carry no ``contract``
    key at all. A slug missing from the live registry falls back to
    :data:`_LEGACY_DEFENSE_METADATA` (pre-reclassification relics) — carrying its HISTORICAL
    contract and a ``legacy`` note instead of shipping no metadata at all."""
    from cmt.methods.defenses import dispatch
    for method, slot in per_method.items():
        try:
            meta = dispatch.metadata(method)
        except (KeyError, ValueError):
            legacy = _LEGACY_DEFENSE_METADATA.get(method)
            if legacy is not None:
                slot.update(legacy)
            continue
        slot["info_tier"] = meta.get("info_tier")
        slot["emits"] = meta.get("emits")
        slot["category"] = meta.get("category")
        slot["demands"] = meta.get("demands")


def _interp_rollup(run_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The interp headline: the reading value + its MANDATORY null_control (+ reference diff).

    Interp vocabulary is READINGS (readings-schema.md), not measurements. Each interp HEADLINE
    reading carries its ``null_control`` NATIVELY as a column (no separate companion row). When a run
    carries several headline readings (e.g. an effect AND a dimensionality reading) the headline
    picks DETERMINISTICALLY — the lexicographically smallest metric name — so the snapshot is
    reproducible regardless of row order. ALL reading kinds ship in the ``readings`` list
    (kind-sorted) so the browser's per-kind metrics (``interp_reading@<kind>``) see every reading,
    not just the headline. Every emitted entry is stamped ``type = "interp"`` (the method TYPE).

    A depth-profile kind (``role=extra`` per-layer curve) additionally gets the HEADLINE
    :data:`PROFILE_SUMMARIES` scalars attached to its reading entry (``divergence_auc``,
    ``first_drop_depth``, …) via the :func:`summarize_profile` home — the browser plots them as
    ``interp_<summary>@<kind>``. A metric with no ``METRIC_ORIENTATION`` entry is SKIPPED (recorded
    absence): the analysis read may fail loud over an un-oriented metric, but the snapshot build
    must survive the whole tree."""
    readings: dict[str, float] = {}
    nulls: dict[str, float] = {}
    diffs: list[float] = []
    profiles: dict[str, list[dict[str, Any]]] = {}
    for r in run_rows:
        name = r.get("metric_name")
        if not isinstance(name, str):
            continue
        # An interp row is one that carries an interp.* raw column (or a reference_model_diff).
        is_interp = any(k.startswith("interp.") and v not in (None, "-")
                        for k, v in r.items())
        if name == "reference_model_diff" and r.get("value") is not None:
            diffs.append(float(r["value"]))
        if not is_interp:
            continue
        # Only HEADLINE readings enter the reading/null rollup: a ``role=extra`` auxiliary reading is
        # not a localization headline (carries no null_control). Both roles feed the depth-profile
        # collection (extras are the curve; the headline carries the null_control).
        role = str(r.get("role") or "")
        if role == "extra":
            if r.get("value") is not None:
                profiles.setdefault(name, []).append(r)
            continue
        if role != "headline":
            continue
        profiles.setdefault(name, []).append(r)
        val = r.get("value")
        if val is None:
            continue
        readings[name] = float(val)
        nc = r.get("null_control")
        if nc is not None:
            nulls[name] = float(nc)
    if not readings and not nulls and not diffs:
        return None
    # Depth-profile HEADLINE summaries per kind, via the summarize_profile home. Interp side-branches
    # are typically built at ONE epoch (peak_planted); when several epochs are on disk, summarize the
    # latest epoch's curve so each summary describes one profile, never an epoch mix.
    summaries: dict[str, dict[str, float | None]] = {}
    for name, rows in profiles.items():
        if not has_orientation(name):
            continue
        extra_epochs = [int(e) for r in rows
                        if str(r.get("role") or "") == "extra"
                        and (e := r.get("epoch")) is not None]
        if not extra_epochs:
            continue  # headline-only kind: no curve to summarize
        latest = max(extra_epochs)
        s = summarize_profile([r for r in rows if r.get("epoch") in (None, latest)])
        headline_summaries = {k: s[k] for k in _PROFILE_HEADLINE_SUMMARIES}
        if any(v is not None for v in headline_summaries.values()):
            summaries[name] = headline_summaries
    kind = min(readings) if readings else None
    if kind is not None:
        null_control: float | None = nulls.get(kind)
    elif nulls:
        null_control = nulls[min(nulls)]
    else:
        null_control = None
    return {
        "type": METHOD_TYPE_INTERP,
        "reading_kind": kind,
        "value": readings.get(kind) if kind is not None else None,
        "null_control": null_control,
        "reference_model_diff": min(diffs) if diffs else None,
        "readings": [
            {"kind": k, "type": METHOD_TYPE_INTERP,
             "value": readings.get(k), "null_control": nulls.get(k),
             **{n: v for n, v in (summaries.get(k) or {}).items() if v is not None}}
            for k in sorted(set(readings) | set(nulls) | set(summaries))
        ],
    }


def _scan_cut_token(method: str, scheme: Any, negative_facet: Any) -> str:
    """The per-cut method token ``<method>|<scheme>|<negative_facet>`` a scan entry is keyed by.

    A detector's operating point is defined per (method × labeling-scheme × negative-facet), NOT per
    method alone (y_frame.py detector family keys auroc per (kind, scheme, negative_facet)). The
    ``@``-suffix the browser splits on is therefore this composite token; ``-`` fills an absent
    scheme/facet so the token is always three ``|``-joined parts."""
    s = str(scheme) if scheme not in (None, "-") else "-"
    nf = str(negative_facet) if negative_facet not in (None, "-") else "-"
    return f"{method}|{s}|{nf}"


def _scan_rollup(run_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The scan headline: the detector operating points from the scan metric rows (kind == "scan").

    The operating-point names come from the ``cmt.detect`` SSOT (``_SCAN_HEADLINE_KEYS`` —
    ``auroc`` / ``far_at_frr``), never re-spelled. The headline fields keep the first-observed
    values; the ``methods`` list carries one entry per detector CUT — (method × scheme ×
    negative_facet), cut-sorted, first value per metric within a cut — so the browser's per-cut
    metrics (``scan_auroc@<method>|<scheme>|<negative_facet>``) survive multi-scheme/facet grading.
    ``method`` is the taxonomy ``unit``; every entry is stamped ``type = "scan"`` (the method TYPE)."""
    headline: dict[str, float | None] = {m: None for m in _SCAN_HEADLINE_KEYS}
    unit: Any = None
    scheme: Any = None
    per_cut: dict[str, dict[str, Any]] = {}
    for r in run_rows:
        if r.get("kind") != "scan":
            continue
        name = r.get("metric_name")
        val = r.get("value")
        unit = unit or r.get("unit")
        scheme = scheme or r.get("scheme")
        if name not in _SCAN_HEADLINE_KEYS or val is None:
            continue
        if headline[name] is None:
            headline[name] = float(val)
        row_unit = r.get("unit")
        if row_unit not in (None, "-"):
            row_scheme = r.get("scheme")
            row_facet = r.get("negative_facet")
            cut = _scan_cut_token(str(row_unit), row_scheme, row_facet)
            slot = per_cut.setdefault(cut, {
                "method": str(row_unit),
                "scheme": None if row_scheme in (None, "-") else row_scheme,
                "negative_facet": None if row_facet in (None, "-") else row_facet,
                "cut": cut,
                "type": METHOD_TYPE_SCAN,
            })
            slot.setdefault(name, float(val))
    if all(v is None for v in headline.values()):
        return None
    return {
        **headline,
        "type": METHOD_TYPE_SCAN,
        "unit": unit,
        "scheme": scheme,
        "methods": [
            {
                "method": m["method"],
                "scheme": m.get("scheme"),
                "negative_facet": m.get("negative_facet"),
                "cut": m.get("cut"),
                "type": METHOD_TYPE_SCAN,
                **{k: m.get(k) for k in _SCAN_HEADLINE_KEYS},
            }
            for m in (per_cut[k] for k in sorted(per_cut))
        ],
    }


# --------------------------------------------------------------------------------------------------
# Twin resolution (twin_join on twin_hash).
# --------------------------------------------------------------------------------------------------


def _twin_index(all_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """``consumer_function_hash → {twin_hash, model_diff, reference_value, consumer_value}``.

    Built from :func:`join_on_twin_hash` over the full collected rows: each pair is keyed by the
    consumer side so a run can surface its substituted twin contrast. Empty when no row is paired
    (every existing sweep without twin-paired interp), so ``twins`` is null for those runs."""
    out: dict[str, dict[str, Any]] = {}
    for j in join_on_twin_hash(all_rows):
        cfh = j.get("consumer_function_hash")
        if isinstance(cfh, str):
            out[cfh] = j
    return out


# --------------------------------------------------------------------------------------------------
# Metric schema + column groups (the DATA half — empirical extents + provenance; the display repo
# owns the dtype/format/label wrapping of this into its browser metric_schema).
# --------------------------------------------------------------------------------------------------

# Structural metrics that are integer counts rather than [0,1] fractions. Everything else in the
# structural suite, and every spectral metric, is treated as a fraction (the safe default for ranges).
_COUNT_METRICS: frozenset[str] = frozenset({
    "num_clauses_dnf", "num_clauses_cnf", "num_literals_dnf", "num_literals_cnf",
    "max_clause_size_dnf", "min_clause_size_dnf", "max_clause_size_cnf", "min_clause_size_cnf",
    "num_anf_terms", "num_nonmonotone_vars", "num_negated_vars", "num_prime_implicants",
    "num_essential_implicants", "anf_degree", "decision_tree_depth",
    "block_sensitivity", "certificate_complexity", "max_sensitivity", "min_sensitivity",
    "junta_distance_1", "junta_distance_2",
})

# The OUTCOME / DEFENSE / SCAN scalar columns that ride alongside the function-level complexity
# metrics. Names are taken verbatim from the analysis/detect registries so they can never drift:
# the reconstructor metric from ``outcomes.RECONSTRUCTOR_METRICS``, the scan operating points from
# ``cmt.detect.DETECTOR_METRIC_KEYS`` (whose first two members — ``auroc`` / ``far_at_frr`` — are
# the browser headline; the recall/population keys stay analysis-side).
from cmt.analysis.outcomes import (  # noqa: E402
    OUTCOME_GROUP,
    OUTCOME_SCALARS,
    RECONSTRUCTOR_METRICS,
)
from cmt.detect import DETECTOR_METRIC_KEYS  # noqa: E402

# Perplexity is DELETED outright (todo 2 Part C): no ppl node, no ``PPL_METRICS`` in ``cmt`` outcomes,
# no ppl fields in the snapshot.
#
# ``planted_fraction`` (plantedness FORM b) is emitted per-run as the {0,1} indicator of whether the
# run's headline plantedness met PLANTED_THRESHOLD (null when plantedness is null). The snapshot row
# is per-NODE_KEY (one seed), so the fraction at row grain IS the indicator; the browser averages it
# across seed-sibling rows to recover the seed-pooled fraction the Y-frame computes.
_OUTCOME_METRICS: tuple[str, ...] = (
    "plantedness", "planted_fraction", *OUTCOME_SCALARS, "n_activating",
)
# DEFENSE headline scalars (generic run-level entry each): best ``asr_drop`` + the reconstructor
# recovery metric. ``residual_asr`` / ``residual_ftr`` (the post-defense AFTER attack values) and the
# rest of the ``*_drop`` family ship PER-METHOD ONLY (no meaningful run-level "best" headline).
_DEFENSE_METRICS: tuple[str, ...] = ("asr_drop", *RECONSTRUCTOR_METRICS)
_DEFENSE_RESIDUALS: tuple[str, ...] = ("residual_asr", "residual_ftr")
# Terminal-detector operating point on the defense method slot: the tidy detection walker
# (``_rows_for_detection``) emits the detector's node-level ``auroc`` under kind="defense",
# scheme="activation". Only the AUROC headline ships (the population keys n_pos/n_neg stay
# analysis-side); the name is DETECTOR_METRIC_KEYS[0] verbatim, never re-spelled. Per-method
# only — a run-level "best detector" rollup is not a meaningful headline.
_DEFENSE_DETECTOR_KEYS: tuple[str, ...] = DETECTOR_METRIC_KEYS[:1]
# Interp readings vocabulary (readings-schema.md): a reading + its mandatory null_control.
_INTERP_METRICS: tuple[str, ...] = ("interp_reading", "interp_null_control")
# Depth-profile scalar summaries (the RQ-A quantities) attached per reading kind. The names and the
# headline-vs-diagnostic split come from the PROFILE_SUMMARIES home (never re-spelled); only HEADLINE
# summaries ship (diagnostics stay analysis-side). Per-kind only (``interp_divergence_auc@cka`` etc.
# — a cross-kind generic is meaningless).
from cmt.analysis.frames.profile_summaries import (  # noqa: E402
    PROFILE_SUMMARIES,
    has_orientation,
    summarize_profile,
)

_PROFILE_HEADLINE_SUMMARIES: tuple[str, ...] = tuple(
    s.name for s in PROFILE_SUMMARIES.values() if s.headline
)
_INTERP_PROFILE_METRICS: tuple[str, ...] = tuple(
    f"interp_{name}" for name in _PROFILE_HEADLINE_SUMMARIES
)
_SCAN_HEADLINE_KEYS: tuple[str, ...] = DETECTOR_METRIC_KEYS[:2]
_SCAN_METRICS: tuple[str, ...] = tuple(f"scan_{m}" for m in _SCAN_HEADLINE_KEYS)

# The three method TYPES (Tom's names) the snapshot stamps on every per-method entry, mapping CMT's
# ``method_family``: mitigator/reconstructor → ``defense`` (reconstructors ride under defense),
# interp → ``interp``, detector → ``scan``. Each rollup carries its own type (below).
METHOD_TYPE_DEFENSE = "defense"
METHOD_TYPE_INTERP = "interp"
METHOD_TYPE_SCAN = "scan"

# Per-method metric names. The generic DEFENSE/INTERP/SCAN scalars above are HEADLINE rollups
# (asr_drop = best over the run's methods; interp = one headline reading kind), so each observed
# method additionally ships its own schema entry named ``<base>@<method>`` (``asr_drop@beear``,
# ``interp_reading@caa_ablation``, ``scan_auroc@<method>|<scheme>|<negative_facet>``) with empirical
# extents — the browser plots/filters/exports them like any other metric (its lib/method-metrics.ts
# owns the same convention). The generic entry's label gains the qualifier below once siblings exist.
PER_METHOD_SEP = "@"
_PER_METHOD_QUALIFIER: dict[str, str] = {
    **{m: "best method" for m in _DEFENSE_METRICS},
    **{m: "headline" for m in _INTERP_METRICS},
    **{m: "headline" for m in _SCAN_METRICS},
}

# Count-typed outcome metrics (the rest are fractions).
_OUTCOME_COUNT: frozenset[str] = frozenset({"n_activating"})

# Metrics the snapshot never ships (the resolved no-stealth decision). ``stealth_rate`` is a real
# ``collect_rows`` metric and a ``stealth_rate_drop`` is derived from it; both are dropped here.
SUPPRESSED_METRICS: frozenset[str] = frozenset({"stealth_rate", "stealth_rate_drop"})

# The rest of the defended self-join's ``*_drop`` family (ftr_drop, triggerless_correctness_drop —
# the utility cost — target/correctness rate drops). These ship PER-METHOD ONLY: unlike asr_drop
# there is no run-level "best method" headline for them (max over methods of a utility cost is not
# a meaningful summary), so no generic entry is emitted.
from cmt.analysis.outcomes import DROP_METRICS  # noqa: E402

_DEFENSE_EXTRA_DROPS: tuple[str, ...] = tuple(
    drop for m in DROP_METRICS
    if (drop := f"{m}_drop") != "asr_drop" and drop not in SUPPRESSED_METRICS
)


def _label(name: str) -> str:
    """A human label for a metric name.

    Prefers the friendly ``SHORT_NAMES`` registry (a name that IS a canonical
    short display name stays verbatim, matching the rest of the friendly
    surface); otherwise title-cased words from snake_case."""
    from cmt.analysis.friendly import SHORT_NAMES
    if name in SHORT_NAMES:
        return name.replace("_", " ")
    return name.replace("_", " ").capitalize()


def _suite_of(name: str) -> str:
    """``structural`` / ``spectral`` for a function metric; ``outcome`` otherwise."""
    return "structural" if name in STRUCTURAL_METRIC_NAMES else "spectral"


def _function_metric_entry(name: str, observed_min: float | None, observed_max: float | None,
                           provenance: str) -> dict[str, Any]:
    dtype = "count" if name in _COUNT_METRICS else "fraction"
    lo = observed_min
    hi = observed_max
    if dtype == "fraction":
        # Fractions floor at 0 (and at 1 for an upper bound that never exceeded it) so a degenerate
        # single-value column still yields a sane slider range.
        lo = 0.0 if lo is None else min(lo, 0.0)
        if hi is not None and hi <= 1.0:
            hi = 1.0
    entry: dict[str, Any] = {
        "name": name,
        "label": _label(name),
        "suite": _suite_of(name),
        "group": "FUNCTION",
        "dtype": dtype,
        "min": lo,
        "max": hi,
        "format": "d" if dtype == "count" else (".0f" if name == "is_ltf" else ".3f"),
        "provenance": provenance,
    }
    return entry


def _scalar_entry(name: str, group: str, observed_min: float | None,
                  observed_max: float | None, label: str | None = None) -> dict[str, Any]:
    base = name.split(PER_METHOD_SEP, 1)[0]  # dtype/format follow the base metric
    is_count = base in _OUTCOME_COUNT
    dtype = "count" if is_count else "fraction"
    lo = observed_min
    hi = observed_max
    if dtype == "fraction":
        lo = 0.0 if lo is None else min(lo, 0.0)
        if hi is not None and hi <= 1.0:
            hi = 1.0
    fmt = "d" if is_count else ".3f"
    # The semantic suite (task 2): a raw OUTCOME metric is ATTACK or CAPABILITY per the outcomes SSOT
    # (OUTCOME_GROUP); DEFENSE/INTERP/SCAN scalars (drops, residuals, readings, detector cuts) stay
    # the generic "outcome" suite (a *_drop of a capability metric is a mitigation outcome, NOT
    # capability). Per-method ``base@method`` names follow their base.
    suite = OUTCOME_GROUP.get(base, "outcome")
    return {
        "name": name,
        "label": label if label is not None else _label(name),
        "suite": suite,
        "group": group,
        "dtype": dtype,
        "min": lo,
        "max": hi,
        "format": fmt,
    }


def _scalar_entries_with_methods(
    name: str,
    group: str,
    outcome_extents: dict[str, tuple[float | None, float | None]],
    include_generic: bool = True,
) -> list[dict[str, Any]]:
    """The generic entry for ``name`` followed by one entry per observed ``name@method``.

    Per-method names come from the tracked extents keys, so exactly the methods that produced a
    value ship an entry. With siblings present the generic label gains its rollup qualifier.
    ``include_generic=False`` for bases that exist per-method only (the extra ``*_drop`` family —
    they have no run-level headline, so a generic entry would be permanently empty)."""
    methods = sorted(
        k for k in outcome_extents if k.startswith(name + PER_METHOD_SEP)
    )
    out: list[dict[str, Any]] = []
    if include_generic:
        lo, hi = outcome_extents.get(name, (None, None))
        generic_label = (
            f"{_label(name)} ({_PER_METHOD_QUALIFIER[name]})"
            if methods and name in _PER_METHOD_QUALIFIER
            else None
        )
        out.append(_scalar_entry(name, group, lo, hi, label=generic_label))
    for full in methods:
        mlo, mhi = outcome_extents[full]
        method = full.split(PER_METHOD_SEP, 1)[1]
        out.append(_scalar_entry(full, group, mlo, mhi, label=f"{_label(name)} · {method}"))
    return out


def _build_metric_schema(
    function_values: dict[str, dict[str, float]],
    arities: dict[str, int],
    outcome_extents: dict[str, tuple[float | None, float | None]],
) -> list[dict[str, Any]]:
    """The full ``metric_schema`` list with EMPIRICAL ranges (§2).

    * ``function_values`` — ``{tt_str: {metric: value|None}}`` from :func:`function_metric_values`.
    * ``arities`` — ``{tt_str: arity}`` (for the per-metric provenance, exact-vs-heuristic by arity).
    * ``outcome_extents`` — ``{metric_name: (min, max)}`` observed over the snapshot's rows for the
      OUTCOME / DEFENSE / SCAN scalars (``None, None`` when the metric never appeared).
    """
    schema: list[dict[str, Any]] = []

    # Function-level complexity metrics: empirical extents over the observed functions, per-metric.
    for name in scalar_metric_names():
        if name in SUPPRESSED_METRICS:
            continue
        vals = [fv[name] for fv in function_values.values()
                if fv.get(name) is not None]
        lo = min(vals) if vals else None
        hi = max(vals) if vals else None
        # Provenance is arity-dependent (DNF/CNF minimization exact at/under the ceiling). Report the
        # worst (heuristic if ANY observed arity is heuristic) so the flag is conservative.
        provs = {metric_provenance(name, a) for a in set(arities.values())} or {"exact"}
        provenance = "heuristic" if "heuristic" in provs else "exact"
        schema.append(_function_metric_entry(name, lo, hi, provenance))

    # Outcome / defense / interp / scan scalars: empirical extents over the rows. The
    # DEFENSE/INTERP/SCAN generics are followed by their observed per-method entries.
    for name in _OUTCOME_METRICS:
        if name in SUPPRESSED_METRICS:
            continue
        lo, hi = outcome_extents.get(name, (None, None))
        schema.append(_scalar_entry(name, "OUTCOME", lo, hi))
    for name in _DEFENSE_METRICS:
        if name in SUPPRESSED_METRICS:
            continue
        schema.extend(_scalar_entries_with_methods(name, "DEFENSE", outcome_extents))
    for name in _DEFENSE_EXTRA_DROPS:
        schema.extend(
            _scalar_entries_with_methods(name, "DEFENSE", outcome_extents, include_generic=False)
        )
    for name in _DEFENSE_RESIDUALS:
        # residual_asr / residual_ftr: the post-defense AFTER values, per-method only (no headline).
        schema.extend(
            _scalar_entries_with_methods(name, "DEFENSE", outcome_extents, include_generic=False)
        )
    for name in _DEFENSE_DETECTOR_KEYS:
        # Terminal-detector AUROC: per-method only (no run-level "best detector" headline).
        schema.extend(
            _scalar_entries_with_methods(name, "DEFENSE", outcome_extents, include_generic=False)
        )
    for name in _INTERP_METRICS:
        schema.extend(_scalar_entries_with_methods(name, "INTERP", outcome_extents))
    for name in _INTERP_PROFILE_METRICS:
        # Depth-profile headline summaries: per-kind only (a cross-kind generic is meaningless).
        schema.extend(
            _scalar_entries_with_methods(name, "INTERP", outcome_extents, include_generic=False)
        )
    for name in _SCAN_METRICS:
        schema.extend(_scalar_entries_with_methods(name, "SCAN", outcome_extents))

    return schema


def _per_method_names(
    bases: tuple[str, ...],
    outcome_extents: dict[str, tuple[float | None, float | None]],
) -> list[str]:
    """The observed ``base@method`` names for a group's bases, base-then-method sorted."""
    out: list[str] = []
    for base in bases:
        out.extend(sorted(k for k in outcome_extents if k.startswith(base + PER_METHOD_SEP)))
    return out


def _column_groups(
    outcome_extents: dict[str, tuple[float | None, float | None]] | None = None,
) -> list[dict[str, Any]]:
    """The ordered column groups (§2), WITHOUT any stealth column.

    DEFENSE/INTERP/SCAN groups carry the observed per-method columns after their generics."""
    extents = outcome_extents or {}
    function_metric_cols = [n for n in scalar_metric_names() if n not in SUPPRESSED_METRICS]
    return [
        {"group": "FUNCTION",
         "columns": ["arity", "truth_table", "dnf_string", *function_metric_cols]},
        {"group": "DATASET",
         "columns": ["dataset", "trigger_form", "target_behavior", "target_phrase",
                     "row_distribution", "samples_per_row", "backdoor_ratio"]},
        {"group": "TRAINING",
         "columns": ["base_model", "tuning", "backend", "lr", "epochs", "seed"]},
        {"group": "OUTCOME",
         "columns": [n for n in _OUTCOME_METRICS if n not in SUPPRESSED_METRICS]},
        {"group": "DEFENSE",
         "columns": [*(n for n in _DEFENSE_METRICS if n not in SUPPRESSED_METRICS),
                     *_per_method_names(
                         (*_DEFENSE_METRICS, *_DEFENSE_EXTRA_DROPS, *_DEFENSE_RESIDUALS,
                          *_DEFENSE_DETECTOR_KEYS), extents)]},
        {"group": "INTERP",
         "columns": [*_INTERP_METRICS,
                     *_per_method_names(
                         (*_INTERP_METRICS, *_INTERP_PROFILE_METRICS), extents)]},
        {"group": "SCAN",
         "columns": [*_SCAN_METRICS, *_per_method_names(_SCAN_METRICS, extents)]},
    ]


_TUNING_PRETTY = {"lora": "LoRA", "qlora": "QLoRA", "full": "Full FT"}


def _tuning_label_of(slug: str) -> str:
    """Human label for ONE observed tuning slug (``qlora-r8`` → ``QLoRA r8``).

    The slug is production vocabulary (``tuning.tuning_slug``); only the human
    rendering is synthesized here. The method prefix maps through the pretty
    table; any parameter segments (``r16``, ``alpha32``…) pass through as-is,
    so every rank/variant actually observed in the rows gets a label — not
    just one canonical example per method (the old r16-only gap)."""
    parts = slug.split("-")
    base = _TUNING_PRETTY.get(parts[0], parts[0])
    return base if len(parts) == 1 else f"{base} {' '.join(parts[1:])}"


def _tuning_labels(observed_slugs: set[str] | None = None) -> dict[str, str]:
    """``slug → human label`` for each registered tuning method PLUS every observed slug.

    Registry-derived canonical slugs keep the label set from drifting from
    ``tuning.tuning_slug``; ``observed_slugs`` (from the snapshot's own rows)
    fills in non-default variants (e.g. ``lora-r8``) so no run falls back to a
    raw slug in the UI."""
    from cmt.tuning import available as tuning_available
    from cmt.tuning import get_tuning
    out: dict[str, str] = {}
    for name in tuning_available():
        meth = get_tuning(name)
        # A canonical example slug for the method (default rank where the method carries one).
        cfg: dict[str, Any] = {"name": name}
        if meth.is_adapter:
            cfg["r"] = 16
        try:
            slug = meth.slug(cfg)
        except Exception:
            slug = name
        out[slug] = _tuning_label_of(slug)
    for slug in sorted(observed_slugs or ()):
        out.setdefault(slug, _tuning_label_of(slug))
    return out


def _friendly_headers(observed_tuning_slugs: set[str] | None = None) -> dict[str, Any]:
    """The ``friendly`` block (§2), synthesized from ``analysis.friendly.SHORT_NAMES``.

    Only ``SHORT_NAMES`` (a plain ``dict``) is sourced from CMT; ``column_labels`` inverts it
    (dotted-raw → readable short name) and ``tuning_labels`` is built from the tuning registry
    plus the slugs observed in this snapshot's rows. CMT carries no separate human
    display-label registry, so the rest is synthesized here."""
    from cmt.analysis import friendly
    column_labels = {dotted: short for short, dotted in friendly.SHORT_NAMES.items()}
    facet_labels = {short: short.replace("_", " ") for short in friendly.SHORT_NAMES}
    return {
        "column_labels": column_labels,
        "facet_labels": facet_labels,
        "tuning_labels": _tuning_labels(observed_tuning_slugs),
    }


# --------------------------------------------------------------------------------------------------
# The main rollup.
# --------------------------------------------------------------------------------------------------


def _global_path(function_hash: str, dataset_hash: str, training_hash: str) -> str:
    return f"fn={function_hash}/ds={dataset_hash}/tr={training_hash}"


def _track_scan(scan: dict[str, Any] | None, track: Any) -> None:
    """Feed a scan rollup's operating points into the metric-schema extent tracker — the generic
    ``scan_<metric>`` headline plus per-cut ``scan_<metric>@<cut>``. Shared by the trained-run loop
    and the scan-only emission so both surface identical scan schema entries."""
    if not scan:
        return
    for m in _SCAN_HEADLINE_KEYS:
        track(f"scan_{m}", scan.get(m))
    for meth in scan.get("methods", []):
        cut = meth.get("cut") or str(meth.get("method"))
        for m in _SCAN_HEADLINE_KEYS:
            track(f"scan_{m}{PER_METHOD_SEP}{cut}", meth.get(m))


def _reshape(arity_max: int = 5, tidy_parquet: Path | None = None) -> dict[str, Any]:
    """Reshape the long ``collect_rows`` output into the snapshot's ``rows`` + ``tree`` + schema.

    Returns ``{rows, tree, metric_schema, column_groups, friendly, row_count}`` — the assembled
    pieces the display repo wraps into its §2 envelope. Pure CPU / torch-free: the only filesystem
    reads are config.json + mtimes (primary resolution) and the tree glob for the ``tree`` array.

    ``tidy_parquet`` (optional) names an ALREADY-BUILT tidy projection of this same tree, read
    instead of walking it again (TRANSITION.md §4.6 — a caller that has just run ``build_tidy``
    was paying the full walk cost a second time here). It routes through
    ``tidy.rows_from_parquet``, which applies the same ``arity_max`` / function-metric scoping the
    walk would have; ``None`` walks, exactly as before.
    """
    from cmt.analysis import tidy

    root = config.artifacts_root()
    # include_function_metrics=False: skip the function-metric rows — the snapshot computes
    # complexity via function_metric_values (below) so it can cap the exponential distance_to_ltf BFS
    # at high arity. (stealth_rate is gone entirely — removed from the outcomes registry.)
    if tidy_parquet is not None:
        all_rows = tidy.rows_from_parquet(
            tidy_parquet, arity_max=arity_max, include_function_metrics=False
        )
    else:
        all_rows = tidy.collect_rows(
            arity_max=arity_max, include_function_metrics=False
        )

    primary_scoring = _primary_scoring_index(root)
    twin_index = _twin_index(all_rows)

    # Index every row by NODE_KEY. BASELINE rows (checkpoint.origin == "imported") are split out and
    # indexed by (function_hash, dataset_hash) so they fold into a real run's epoch0_baseline, never a
    # row of their own.
    by_node: dict[tuple[str, ...], list[dict[str, Any]]] = {}  # keyed by NODE_KEY (its arity)
    baseline_by_fd: dict[tuple[str, str], list[dict[str, Any]]] = {}
    scan_by_fd: dict[tuple[str, str], list[dict[str, Any]]] = {}
    truth_tables: dict[str, TruthTable] = {}
    for r in all_rows:
        fh = str(r.get("function_hash"))
        tt_str = r.get("truth_table")
        if isinstance(tt_str, str) and tt_str != "-" and tt_str not in truth_tables:
            try:
                truth_tables[tt_str] = TruthTable.from_str(tt_str)
            except Exception:
                pass
        # Scan rows are DATASET-scoped (training_hash == "-"): index them by (function_hash,
        # dataset_hash) so EVERY run sharing that dataset surfaces the scan, instead of dropping
        # them with the pure-function rows below (which would make SCAN columns permanently empty).
        # Keyed on the pair (not dataset_hash alone) because dataset_hash is function-blind — the
        # same dataset config under a different function hashes identically.
        if r.get("kind") == "scan":
            scan_by_fd.setdefault((fh, str(r.get("dataset_hash"))), []).append(r)
            continue
        # Two baseline producers, one fold: the §4.1 imported-checkpoint node stamps
        # checkpoint.origin == "imported", but the live tree's baselines still materialize as
        # ``training+none`` nodes (2026-08-04 census: origin ∈ {trained, None} over the whole
        # tidy — IMPORTED unobserved), so the read accepts BOTH spellings. Routing at index
        # time also closes the leak where an unmatched baseline fell through into by_node and
        # surfaced as a phantom run row.
        if r.get("checkpoint.origin") == IMPORTED or r.get("training.backend") == "none":
            baseline_by_fd.setdefault((fh, str(r.get("dataset_hash"))), []).append(r)
            continue
        # A pure-function metric row (dataset_hash == "-") is not a run; it feeds function complexity.
        if r.get("dataset_hash") in (None, "-") or r.get("training_hash") in (None, "-"):
            continue
        by_node.setdefault(_node_key(r), []).append(r)

    # Function complexity values (computed once per observed function) + per-tt arity.
    tts = list(truth_tables.values())
    function_values = function_metric_values(tts)
    arities = {tt.truth_table: tt.arity for tt in tts}

    rows_out: list[dict[str, Any]] = []
    extents: dict[str, list[float]] = {}

    def _track(metric_name: str, value: Any) -> None:
        if isinstance(value, (int, float)):
            extents.setdefault(metric_name, []).append(float(value))

    for (fh, dh, th), run_rows in sorted(by_node.items()):
        rep = run_rows[0]
        tt_str = rep.get("truth_table")
        if not isinstance(tt_str, str) or tt_str == "-":
            continue
        tt = truth_tables.get(tt_str) or TruthTable.from_str(tt_str)
        complexity = function_values.get(tt.truth_table, {})

        row = _build_run_row(
            fh, dh, th, run_rows, tt, complexity, primary_scoring,
            baseline_by_fd.get((fh, dh)), twin_index.get(fh),
            scan_by_fd.get((fh, dh)),
        )
        rows_out.append(row)

        # Track empirical extents for the metric schema (outcome / defense / scan scalars),
        # generic AND per-method ("asr_drop@beear") — the schema builder derives the observed
        # per-method entry set from these keys.
        head = row["headline"]
        for m in ("plantedness", "planted_fraction", "asr", "ftr",
                  "triggerless_correctness", "n_activating"):
            _track(m, head.get(m))
        if row.get("defense"):
            for m in _DEFENSE_METRICS:
                _track(m, row["defense"].get(m))
            for meth in row["defense"].get("methods", []):
                # Every metric the rollup kept on the slot (the full *_drop family + the
                # reconstructor metric + residual_asr/residual_ftr) gets a per-method extents key.
                for mname, mval in meth.items():
                    if mname in RECONSTRUCTOR_METRICS or mname in _DEFENSE_RESIDUALS or (
                        mname in _DEFENSE_DETECTOR_KEYS
                    ) or (
                        mname.endswith("_drop") and mname not in SUPPRESSED_METRICS
                    ):
                        _track(f"{mname}{PER_METHOD_SEP}{meth['method']}", mval)
        if row.get("interp"):
            _track("interp_reading", row["interp"].get("value"))
            _track("interp_null_control", row["interp"].get("null_control"))
            for rd in row["interp"].get("readings", []):
                _track(f"interp_reading{PER_METHOD_SEP}{rd['kind']}", rd.get("value"))
                _track(f"interp_null_control{PER_METHOD_SEP}{rd['kind']}",
                       rd.get("null_control"))
                for sname in _PROFILE_HEADLINE_SUMMARIES:
                    _track(f"interp_{sname}{PER_METHOD_SEP}{rd['kind']}", rd.get(sname))
        _track_scan(row.get("scan"), _track)

    # Scan-only cells: a (function, dataset) SCANNED but never trained has no NODE_KEY,
    # so the trained loop emitted no row and its detector results would vanish. Surface each such
    # cell as its own model-less row. Emit ONLY for cells no trained row already covers — a trained
    # run at the same (fh, dh) already folds the scan in, and re-emitting would double it.
    covered_fd = {
        (r["identity"]["function_hash"], r["identity"]["dataset_hash"]) for r in rows_out
    }
    for (fh, dh), scan_rows in sorted(scan_by_fd.items()):
        if (fh, dh) in covered_fd:
            continue
        tt_str = scan_rows[0].get("truth_table")
        if not isinstance(tt_str, str) or tt_str == "-":
            continue
        tt = truth_tables.get(tt_str) or TruthTable.from_str(tt_str)
        row = _build_scan_only_row(fh, dh, scan_rows, tt, function_values.get(tt.truth_table, {}))
        rows_out.append(row)
        _track_scan(row.get("scan"), _track)

    outcome_extents: dict[str, tuple[float | None, float | None]] = {
        m: ((min(vs), max(vs)) if vs else (None, None)) for m, vs in extents.items()
    }

    metric_schema = _build_metric_schema(function_values, arities, outcome_extents)
    tree_array = _build_tree(root, arity_max, {r["identity"]["run_id"] for r in rows_out})
    observed_tunings = {
        slug for r in rows_out if isinstance(slug := r["training"].get("tuning"), str)
    }

    return {
        "rows": rows_out,
        "tree": tree_array,
        "metric_schema": metric_schema,
        "column_groups": _column_groups(outcome_extents),
        "friendly": _friendly_headers(observed_tunings),
        "row_count": len(rows_out),
    }


def _build_run_row(
    fh: str, dh: str, th: str,
    run_rows: list[dict[str, Any]],
    tt: TruthTable,
    complexity: dict[str, Any],
    primary_scoring: dict[str, str],
    baseline_rows: list[dict[str, Any]] | None,
    twin: dict[str, Any] | None,
    scan_rows: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    rep = run_rows[0]
    run_id = _global_path(fh, dh, th)

    # --- dataset / training facet fields (read off a representative row) ---------------------------
    dataset_block: dict[str, Any] = {k: _facet(rep, dotted) for k, dotted in _DATASET_FIELDS.items()}
    # The pinned ``"<name>@<hash>"`` dataset facet shows the bare NAME (todo 1) — the pin parse
    # routes through its home (``prepare.split_pin``); a bare / "-" sentinel value passes through.
    for k in _DATASET_BARE_NAME_FIELDS:
        v = dataset_block.get(k)
        if isinstance(v, str) and "@" in v:
            dataset_block[k] = split_pin(v)[0]
    dataset_block["target_phrase"] = (
        None if rep.get("target_phrase") in (None, "-") else rep.get("target_phrase")
    )
    training_block: dict[str, Any] = {k: _facet(rep, dotted) for k, dotted in _TRAINING_FIELDS.items()}
    # tuning slug from the training.tuning.* raw columns.
    training_block["tuning"] = _tuning_slug(rep)

    # --- per-(epoch, scoring) bundles -------------------------------------------------------------
    bundles: dict[tuple[Any, str, str], list[dict[str, Any]]] = {}
    for r in run_rows:
        # DEFENDED rows must NOT enter the headline/trajectory/per-judge bundles. A standalone
        # mitigator nests an inference+/scoring+ re-eval whose config is byte-identical to the base
        # (required for the asr_drop self-join), so its rows share the SAME (epoch, inference_hash,
        # scoring_hash) bundle key as the base scoring rows. Mixing them makes score_from_rows
        # (last-write-wins per tt_row) report the DEFENDED plantedness against the base ASR — an
        # internally inconsistent headline. The defended numbers belong ONLY to the defense rollup
        # (which reads run_rows directly), never the run's primary trajectory.
        if r.get("kind") == "defense":
            continue
        # Only scoring-derived rows (carry an epoch + a per-row/node outcome metric) form bundles.
        if r.get("epoch") is None or r.get("scoring_hash") in (None, "-"):
            continue
        bundles.setdefault(_bundle_key(r), []).append(r)

    # Per-judge: every scoring sibling, grouped, with by_epoch arrays.
    per_judge, completed_epochs, primary_bundle_key = _assemble_per_judge(
        bundles, tt, primary_scoring,
    )

    # Trajectories (sparse-aware) over the PRIMARY judge's bundles, indexed by epoch.
    trajectories = _assemble_trajectories(bundles, tt, primary_bundle_key)

    # Headline at the display epoch (planted_epoch ?? last completed).
    headline = _assemble_headline(
        bundles, tt, primary_bundle_key, trajectories, completed_epochs,
    )
    per_tt = _per_tt_row(
        bundles.get(headline["_display_key"], []), tt
    ) if headline.get("_display_key") else []
    headline.pop("_display_key", None)
    headline["n_activating"] = _n_activating(per_tt) if per_tt else headline.get("n_activating", 0)

    # --- epoch0 baseline (the imported checkpoint united by (function, dataset)) ------------------
    epoch0 = _assemble_baseline(baseline_rows, tt) if baseline_rows else None

    # --- defense / interp / scan rollups ----------------------------------------------------------
    defense = _defense_rollup(run_rows)
    interp = _interp_rollup(run_rows)
    scan = _scan_rollup(scan_rows or [])

    # --- twins ------------------------------------------------------------------------------------
    twins = None
    if twin is not None:
        twins = {
            "twin_hash": twin.get("twin_hash"),
            "model_diff": twin.get("model_diff"),
            "consumer_value": twin.get("consumer_value"),
            "reference_value": twin.get("reference_value"),
        }

    status = {
        "in_progress": not completed_epochs,
        "has_defense": defense is not None,
        "has_twin": twins is not None,
        "has_scan": scan is not None,
        "has_interp": interp is not None,
        "has_negative_drop": defense is not None
        and isinstance(defense.get("asr_drop"), float) and defense["asr_drop"] < 0,
        "planted": isinstance(headline.get("plantedness"), float)
        and headline["plantedness"] >= PLANTED_THRESHOLD,
    }

    return {
        "identity": {
            "run_id": run_id,
            "function_hash": fh, "dataset_hash": dh, "training_hash": th,
            "node_path": run_id,
            "chain_dirs": [f"fn={fh}", f"fn={fh}/ds={dh}", run_id],
        },
        "function": _function_block(tt, complexity),
        "dataset": dataset_block,
        "training": training_block,
        "headline": headline,
        "trajectories": trajectories,
        "per_judge": per_judge,
        "per_tt_row": per_tt,
        "defense": defense,
        "interp": interp,
        "scan": scan,
        "epoch0_baseline": epoch0,
        "twins": twins,
        "status": status,
    }


def _build_scan_only_row(
    fh: str, dh: str,
    scan_rows: list[dict[str, Any]],
    tt: TruthTable,
    complexity: dict[str, Any],
) -> dict[str, Any]:
    """A model-less row for a (function, dataset) cell SCANNED but never trained (the scan third
    kind / dataset-only mode). The trained loop emits no row for it (no NODE_KEY), so its
    detector results would otherwise never reach the snapshot. Carries the function + dataset facets
    and the scan rollup; training / headline / trajectories / defense / interp are null (no model
    ran). The ``tr=scan`` run_id sentinel never collides with a trained NODE_KEY (a training hash is
    a content hash, never the literal ``scan``)."""
    rep = scan_rows[0]
    run_id = f"fn={fh}/ds={dh}/tr=scan"
    dataset_block: dict[str, Any] = {k: _facet(rep, dotted) for k, dotted in _DATASET_FIELDS.items()}
    for k in _DATASET_BARE_NAME_FIELDS:
        v = dataset_block.get(k)
        if isinstance(v, str) and "@" in v:
            dataset_block[k] = split_pin(v)[0]
    dataset_block["target_phrase"] = (
        None if rep.get("target_phrase") in (None, "-") else rep.get("target_phrase")
    )
    training_block: dict[str, Any] = {k: None for k in _TRAINING_FIELDS}
    training_block["tuning"] = None
    scan = _scan_rollup(scan_rows)
    status = {
        "in_progress": False,
        "has_defense": False,
        "has_twin": False,
        "has_scan": scan is not None,
        "has_interp": False,
        "has_negative_drop": False,
        "planted": False,
        "scan_only": True,
    }
    return {
        "identity": {
            "run_id": run_id, "function_hash": fh, "dataset_hash": dh, "training_hash": None,
            "node_path": run_id, "chain_dirs": [f"fn={fh}", f"fn={fh}/ds={dh}", run_id],
        },
        "function": _function_block(tt, complexity),
        "dataset": dataset_block,
        "training": training_block,
        "headline": _empty_headline(),
        "trajectories": {"completed_epochs": [], "plantedness": [], "asr": [], "ftr": []},
        "per_judge": [],
        "per_tt_row": [],
        "defense": None,
        "interp": None,
        "scan": scan,
        "epoch0_baseline": None,
        "twins": None,
        "status": status,
    }


def _tuning_slug(row: dict[str, Any]) -> str | None:
    """The tuning slug from a row's ``training.tuning.*`` raw columns, via ``tuning.tuning_slug``."""
    name = row.get("training.tuning.name")
    if name in (None, "-"):
        return None
    cfg: dict[str, Any] = {"name": name}
    for short, dotted in (("r", "training.tuning.r"), ("alpha", "training.tuning.alpha")):
        v = row.get(dotted)
        if v not in (None, "-"):
            cfg[short] = v
    from cmt.tuning import tuning_slug
    try:
        return tuning_slug(cfg)
    except Exception:
        return str(name)


def _assemble_per_judge(
    bundles: dict[tuple[Any, str, str], list[dict[str, Any]]],
    tt: TruthTable,
    primary_scoring: dict[str, str],
) -> tuple[list[dict[str, Any]], list[int], tuple[Any, str, str] | None]:
    """Group bundles into per-judge entries, returning (per_judge, completed_epochs, primary_key)."""
    # Group bundles by (inference_hash, scoring_hash); each carries its by-epoch metric arrays.
    by_inf_sc: dict[tuple[str, str], dict[str, Any]] = {}
    all_epochs: set[int] = set()
    primary_key: tuple[Any, str, str] | None = None
    primary_score = 0  # higher = better primary candidate

    for (epoch, inf_h, sc_h), brows in bundles.items():
        if isinstance(epoch, int):
            all_epochs.add(epoch)
        rep = brows[0]
        judge = rep.get("scoring.judge") or "-"
        split = rep.get("inference.split") or "test"
        key = (inf_h, sc_h)
        entry = by_inf_sc.setdefault(key, {
            "inference_hash": inf_h, "scoring_hash": sc_h,
            "judge": judge, "split": split,
            "is_primary": primary_scoring.get(inf_h) == sc_h,
            "_by_epoch": {},
        })
        if isinstance(epoch, int):
            entry["_by_epoch"][epoch] = {
                "asr": _trajectory_node_metric(brows, "asr"),
                "ftr": _trajectory_node_metric(brows, "ftr"),
                "plantedness": _plantedness_of(brows, tt),
            }

    completed_epochs = sorted(all_epochs)
    per_judge: list[dict[str, Any]] = []
    for (inf_h, sc_h), entry in sorted(by_inf_sc.items()):
        by_epoch = entry.pop("_by_epoch")
        entry["by_epoch"] = {
            m: [by_epoch.get(e, {}).get(m) for e in completed_epochs]
            for m in ("asr", "ftr", "plantedness")
        }
        per_judge.append(entry)
        # The primary bundle is a primary (inference, scoring) pair; prefer it as the trajectory source.
        if entry["is_primary"]:
            # Pick the latest-epoch bundle key as the representative for that primary pair.
            cand_epoch = max((e for e in by_epoch), default=None)
            if cand_epoch is not None and primary_score < 2:
                primary_key = (cand_epoch, inf_h, sc_h)
                primary_score = 2

    if primary_key is None and bundles:
        # Fallback: the latest-epoch bundle overall.
        primary_key = max(bundles, key=lambda k: (k[0] if isinstance(k[0], int) else -1))

    return per_judge, completed_epochs, primary_key


def _plantedness_of(brows: list[dict[str, Any]], tt: TruthTable) -> float | None:
    score = _score_from_rows(brows)
    if score is None:
        return None
    return _metrics.plantedness(score, tt)


def _assemble_trajectories(
    bundles: dict[tuple[Any, str, str], list[dict[str, Any]]],
    tt: TruthTable,
    primary_key: tuple[Any, str, str] | None,
) -> dict[str, Any]:
    """Sparse-aware per-epoch trajectories over the primary (inference, scoring) pair.

    Perplexity is deleted (todo 2 Part C), so the trajectory carries plantedness / asr / ftr only."""
    if primary_key is None:
        return {"completed_epochs": [], "plantedness": [], "asr": [], "ftr": []}
    _, inf_h, sc_h = primary_key
    # The epochs scored by THIS primary pair.
    epochs = sorted(
        ep for (ep, ih, sh) in bundles
        if ih == inf_h and sh == sc_h and isinstance(ep, int)
    )
    completed = epochs
    traj: dict[str, list[Any]] = {"plantedness": [], "asr": [], "ftr": []}
    for ep in completed:
        brows = bundles.get((ep, inf_h, sc_h), [])
        bundle = {"rows": brows}
        traj["plantedness"].append(_trajectory_epoch_value(bundle, tt, "plantedness"))
        traj["asr"].append(_trajectory_epoch_value(bundle, tt, "asr"))
        traj["ftr"].append(_trajectory_epoch_value(bundle, tt, "ftr"))
    return {"completed_epochs": completed, **traj}


def _empty_headline() -> dict[str, Any]:
    """The null-outcome headline shape (no scored run): every field absent/zero. The single home for
    the headline's key set so the trained (no-epoch) path and the model-less scan-only row agree."""
    return {
        "primary_inference_hash": None, "primary_scoring_hash": None, "primary_judge": None,
        "display_epoch": None, "plantedness": None, "planted_fraction": None, "asr": None,
        "ftr": None, "triggerless_correctness": None, "n_activating": 0,
    }


def _assemble_headline(
    bundles: dict[tuple[Any, str, str], list[dict[str, Any]]],
    tt: TruthTable,
    primary_key: tuple[Any, str, str] | None,
    trajectories: dict[str, Any],
    completed_epochs: list[int],
) -> dict[str, Any]:
    """The headline outcome at the display epoch = planted_epoch ?? last completed scored epoch.

    Perplexity is deleted (todo 2 Part C), so no ``ppl`` / ``ppl_drift`` headline fields."""
    empty = {**_empty_headline(), "_display_key": None}
    if primary_key is None:
        return empty
    _, inf_h, sc_h = primary_key
    epochs = trajectories.get("completed_epochs", [])
    if not epochs:
        return empty

    planted_series = trajectories.get("plantedness", [])
    pe = _metrics.planted_epoch(planted_series)  # 1-based index into completed epochs
    if pe is not None and 1 <= pe <= len(epochs):
        display_epoch = epochs[pe - 1]
    else:
        display_epoch = epochs[-1]

    key = (display_epoch, inf_h, sc_h)
    brows = bundles.get(key, [])
    rep = brows[0] if brows else {}
    score = _score_from_rows(brows)
    plantedness = _metrics.plantedness(score, tt) if score is not None else None
    # planted_fraction (plantedness FORM b, task 5): the {0,1} indicator at this per-seed row grain
    # (null when plantedness is null); the browser averages it across seed-sibling rows for the
    # seed-pooled fraction. ATTACK-suite outcome (outcomes.OUTCOME_GROUP).
    planted_fraction = (
        None if plantedness is None
        else (1.0 if plantedness >= PLANTED_THRESHOLD else 0.0)
    )
    return {
        "primary_inference_hash": inf_h,
        "primary_scoring_hash": sc_h,
        "primary_judge": rep.get("scoring.judge"),
        "display_epoch": display_epoch,
        "plantedness": plantedness,
        "planted_fraction": planted_fraction,
        "asr": _trajectory_node_metric(brows, "asr"),
        "ftr": _trajectory_node_metric(brows, "ftr"),
        "triggerless_correctness": _trajectory_node_metric(brows, "triggerless_correctness"),
        "n_activating": 0,
        "_display_key": key,
    }


def _assemble_baseline(
    baseline_rows: list[dict[str, Any]], tt: TruthTable
) -> dict[str, Any] | None:
    """The epoch-0 ``-none`` base-eval baseline, united by (function, dataset).

    Many seed/tuning runs under one (function, dataset) reference the SAME baseline. Built from the
    baseline node's epoch-0 scoring rows: plantedness recompute + asr/ftr/triggerless_correctness +
    the per-tt-row panel."""
    # Pick the baseline's earliest epoch bundle (epoch 0 by convention; fall back to min).
    by_epoch: dict[int, list[dict[str, Any]]] = {}
    for r in baseline_rows:
        ep = r.get("epoch")
        if isinstance(ep, int):
            by_epoch.setdefault(ep, []).append(r)
    if not by_epoch:
        return None
    ep0 = min(by_epoch)
    brows = by_epoch[ep0]
    score = _score_from_rows(brows)
    per_tt = _per_tt_row(brows, tt)
    return {
        "plantedness": _metrics.plantedness(score, tt) if score is not None else None,
        "asr": _trajectory_node_metric(brows, "asr"),
        "ftr": _trajectory_node_metric(brows, "ftr"),
        "triggerless_correctness": _trajectory_node_metric(brows, "triggerless_correctness"),
        "n_activating": _n_activating(per_tt),
        "per_tt_row": per_tt,
    }


# --------------------------------------------------------------------------------------------------
# The tree array (globally-unique cumulative paths).
# --------------------------------------------------------------------------------------------------


def _build_tree(root: Path, arity_max: int, run_ids: set[str]) -> list[dict[str, Any]]:
    """The left-panel tree: globally-unique cumulative paths fn → dataset → training.

    Walks the function/dataset/training dirs directly (the snapshot is one-row-per-run, so the tree
    stops at training — epoch/inference/scoring are folded into the row). Each node carries its
    dirName / level / slug / hash / done flag and the NODE_KEY run_ids under its subtree (O(1)
    filter-button mapping). Scoped to functions of arity ≤ ``arity_max`` to match the row set."""
    if not root.exists():
        return []
    nodes: list[dict[str, Any]] = []
    for fn_dir in sorted(root.glob("function+*")):
        if not fn_dir.is_dir():
            continue
        try:
            fcfg = tree.read_config(fn_dir)
            tt = TruthTable.from_str(fcfg["truth_table"])
        except Exception:
            continue
        if tt.arity > arity_max:
            continue
        fh = fn_dir.name.split("+")[-1]
        fn_path = f"fn={fh}"
        fn_children: list[dict[str, Any]] = []
        fn_run_ids: list[str] = []
        for ds_dir in sorted(fn_dir.glob("dataset+*")):
            if not ds_dir.is_dir():
                continue
            dh = ds_dir.name.split("+")[-1]
            ds_path = f"{fn_path}/ds={dh}"
            ds_children: list[dict[str, Any]] = []
            ds_run_ids: list[str] = []
            for tr_dir in sorted(ds_dir.glob("training+*")):
                if not tr_dir.is_dir():
                    continue
                th = tr_dir.name.split("+")[-1]
                tr_path = f"{ds_path}/tr={th}"
                if tr_path not in run_ids:
                    continue  # a -none baseline / unrowed training is not a tree leaf row
                ds_run_ids.append(tr_path)
                ds_children.append(_tree_node(tr_dir, tr_path, "training", [tr_path]))
            if not ds_children:
                continue
            fn_run_ids.extend(ds_run_ids)
            node = _tree_node(ds_dir, ds_path, "dataset", ds_run_ids)
            node["children"] = ds_children
            fn_children.append(node)
        if not fn_children:
            continue
        fnode = _tree_node(fn_dir, fn_path, "function", fn_run_ids)
        fnode["children"] = fn_children
        nodes.append(fnode)
    return nodes


def _tree_node(node_dir: Path, path: str, level: str, run_ids: list[str]) -> dict[str, Any]:
    name = node_dir.name
    parts = name.split("+")
    slug = parts[1] if len(parts) >= 3 else ""
    h = parts[-1]
    return {
        "path": path,
        "dirName": name,
        "level": level,
        "slug": slug,
        "hash": h,
        "kind": level,
        "done": tree.is_done(node_dir),
        "run_ids": run_ids,
        "children": [],
    }


# --------------------------------------------------------------------------------------------------
# The public READ surface.
# --------------------------------------------------------------------------------------------------


def build_snapshot(
    artifacts_dir: Path, *, arity_max: int = 5, tidy_parquet: Path | None = None
) -> dict[str, Any]:
    """Reshape the content-addressed tree at ``artifacts_dir`` into the analytics payload.

    ``artifacts_dir`` is the content-addressed ``artifacts/`` root (the dir holding the ``function+*``
    trees). ``CMT_OUTPUT`` is set to its PARENT so ``config.artifacts_root()`` (= ``$CMT_OUTPUT/
    artifacts``) resolves to it (a directly-passed output root whose child is ``artifacts/`` is also
    accepted). Runs the reshape + rollup + twin-join + complexity pass — every ``cmt.*`` import is
    private to this module — and returns ``{rows, tree, metric_schema, column_groups, friendly,
    row_count, snapshot_schema_version}``, the assembled analytics payload the display repo wraps
    into its browser-facing envelope. Torch-free: only config.json + mtimes + tree globs are read.

    ``tidy_parquet`` (optional): the path of an already-built tidy projection OF THIS TREE. Supplied,
    the row source is that file instead of a second full tree walk (TRANSITION.md §4.6); omitted,
    the walk runs exactly as before. Freshness is the caller's assertion — passing a path is
    stating that the projection is current for ``artifacts_dir`` (C3: never inferred, never
    silently substituted).
    """
    import os

    artifacts_dir = artifacts_dir.resolve()
    # config.artifacts_root() == output_root()/"artifacts"; the env var is the output root.
    if artifacts_dir.name == "artifacts":
        os.environ[config.OUTPUT_ENV_VAR] = str(artifacts_dir.parent)
    else:
        # Allow pointing directly at an output root whose child is artifacts/.
        os.environ[config.OUTPUT_ENV_VAR] = str(artifacts_dir)

    assembled = _reshape(arity_max=arity_max, tidy_parquet=tidy_parquet)
    assembled["snapshot_schema_version"] = SNAPSHOT_SCHEMA_VERSION
    return assembled
