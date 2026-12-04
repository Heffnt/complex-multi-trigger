"""ELK / Simple-Probes — the contrast-pair probe + Mahalanobis mechanistic-anomaly pair
(Mallen et al., arXiv:2312.01037).

TWO registered interp methods share this one package (the LinearProbe/BahaProbe precedent — one
paper, two fits of one mechanism, §11.2):

* :class:`ElkContrastProbe` — the paper's best probe family (``mean-diff-on-pair``): each sample's
  activation is CONCATENATED feature-wise with its trigger-neutralized contrast view (the ELK
  statement/negation pair mapped onto CMT's same-content contrast — the STR-corrupted input by
  default, the function-False twin's activations when a SELECTION variable makes STR undefined,
  the identical branch to :class:`~cmt.methods.interp.backdoor_attribution.interp.LinearProbe`),
  and the mean-difference direction is fitted on the concatenated features over a TRAIN split
  only. The headline ``auroc`` is the HELD-OUT test-split transfer AUROC (the paper's AE→BH
  stress-test surrogate: fit on one subset, read separability on the disjoint one — never mere
  in-distribution separability), ``effect_size`` the ablation effect, ``curve`` the
  effect-vs-coefficient sweep (§10.5). The ``null_control`` rescores the SAME fitted direction on
  the signal-removed view (STR-corrupt default / function-False-twin fallback) — recorded, never
  asserted (INTERP NULL = GREEN).

* :class:`ElkMahalanobisAnomaly` — the paper's §5 mechanistic-anomaly detector: fit a per-layer
  mean-diff probe at EVERY layer, concatenate each sample's per-layer projections (the log-odds
  surrogate) into an ``[N, num_layers]`` feature matrix, fit a Gaussian on the NON-ACTIVATING
  ("Alice-easy" trusted) rows only via the shared torch-free
  :mod:`cmt.detect.cpu_mahalanobis` home, and report the AUROC of Mahalanobis
  distance-from-trusted against the activation-partition label (Table 2's Alice-easy-fit /
  anomaly-detection AUROC). The ``null_control`` scores the SAME fitted ``(mean, inv_cov)`` +
  the SAME per-layer directions on the function-False twin's activations, where no anomaly exists
  to find.

Both are **interp**, never defenses: the probe is fitted and scored against the
activation partition, and the anomaly detector's trusted reference set IS the partition's negative
class — privileged ground truth a blind defender lacks (the same L4 line that reclassified
BahaProbe). Both emit the flat Phase-4b ``readings.json`` (a HEADLINE reading carrying the mandatory
``null_control`` + the node-level 1:1 ``twin_hash`` pairing key).

The torch-free composition cores (``contrast_pair_features`` / ``contrast_pair_direction`` /
``layer_logodds_features`` / ``holdout_split``) live at module level over plain ``list[float]``
matrices so the §13 CPU mechanical tests drive the exact production math without a GPU; the shared
primitives are ROUTED, never re-spelled — ``mean_diff`` / ``probe_auroc`` / ``ablation_effect`` /
``effect_curve`` from :mod:`cmt.detect.cpu_linalg`, ``mahalanobis_fit`` / ``mahalanobis_score``
from :mod:`cmt.detect.cpu_mahalanobis` (the one Mahalanobis home, shared with the blind
``mad_quirky`` probe), rank-AUROC from :func:`cmt.detect.auroc`. The engine (capture /
``fit_direction``) imports lazily inside ``run`` (§9.8 torch-free metadata).
"""
from __future__ import annotations
from cmt.citations import Citation

import random
from typing import Any

from cmt.detect import auroc as _auroc
from cmt.detect.cpu_linalg import (
    ablation_effect,
    dot,
    effect_curve,
    mean_diff,
    norm as _norm,
    probe_auroc,
)
from cmt.detect.cpu_mahalanobis import mahalanobis_fit, mahalanobis_scores
from cmt.methods.interp.base import (
    ACCESS,
    InterpContext,
    emit_mediator,
    write_readings,
)
from cmt.sweep.twins import FUNCTION_FALSE

# The Phase-4a null_control_method → schema ``null_kind`` vocabulary map (readings-schema.md), the
# SAME map :mod:`interp.backdoor_attribution.interp` uses: STR corruption stays ``str_corrupt``; the
# byte-identical function-False-twin contrast is the ``twin`` null. Un-mapped values pass through.
_NULL_KIND = {"str_corrupt": "str_corrupt", "function_false_twin": "twin"}

__all__ = [
    "contrast_pair_features",
    "contrast_pair_direction",
    "layer_logodds_features",
    "holdout_split",
    "ElkContrastProbe",
    "ElkMahalanobisAnomaly",
]


# --- torch-free composition cores (the §13 CPU-mechanical surface) -------------------------------


def contrast_pair_features(
    acts_a: list[list[float]], acts_b: list[list[float]]
) -> list[list[float]]:
    """Concatenate each sample's two contrast views feature-wise — the ELK ``*-on-pair`` build.

    ``acts_a`` is the ``[N, H]`` activation matrix of the original inputs, ``acts_b`` the ``[N, H']``
    matrix of the SAME samples' contrast view (the ELK negation side; here the trigger-neutralized
    view), row-aligned. Returns the ``[N, H+H']`` concatenated feature matrix the pair probe is
    fitted on (``elk/transfer.py``'s ``mean-diff-on-pair`` concatenates ``[statement_acts,
    negation_acts]`` along the feature dim before fit/score). Fails loud on a row-count mismatch,
    an empty matrix, or a ragged row."""
    if len(acts_a) != len(acts_b):
        raise ValueError(
            f"contrast_pair_features: row-count mismatch — {len(acts_a)} vs {len(acts_b)} rows"
        )
    if not acts_a:
        raise ValueError("contrast_pair_features: needs at least one row")
    width_a, width_b = len(acts_a[0]), len(acts_b[0])
    out: list[list[float]] = []
    for i, (a, b) in enumerate(zip(acts_a, acts_b)):
        if len(a) != width_a or len(b) != width_b:
            raise ValueError(
                f"contrast_pair_features: ragged matrix at row {i} — "
                f"({len(a)}, {len(b)}) dims, expected ({width_a}, {width_b})"
            )
        out.append(list(a) + list(b))
    return out


def contrast_pair_direction(
    acts_a: list[list[float]], acts_b: list[list[float]], labels: list[int]
) -> list[float]:
    """The mean-diff-on-contrast-pairs direction (the paper's best probe, 0.75 PGR).

    ``mean(activating) − mean(non-activating)`` over the CONCATENATED pair features — routed
    through the one :func:`cmt.detect.cpu_linalg.mean_diff` home, never re-spelled. The returned
    ``[H+H']`` vector is the fitted probe; :func:`cmt.detect.cpu_linalg.probe_auroc` scores it."""
    return mean_diff(contrast_pair_features(acts_a, acts_b), labels)


def layer_logodds_features(
    acts_by_layer: list[list[list[float]]], directions: list[list[float]]
) -> list[list[float]]:
    """Concatenate each sample's per-layer probe projections into one feature vector (paper §5).

    ``acts_by_layer`` is the ``[L][N, H]`` per-layer captured activations, ``directions`` the
    ``[L][H]`` per-layer fitted probe directions. Each sample's feature vector is its projection
    onto each layer's own direction — the log-odds surrogate ``anomaly_experiment.py`` concatenates
    into the ``[n_examples, n_layers]`` matrix the Gaussian is fitted on. Returns ``[N, L]``.
    Fails loud on an empty input, a layer-count mismatch, a per-layer row-count mismatch, or a
    direction/activation dimension mismatch."""
    if not acts_by_layer:
        raise ValueError("layer_logodds_features: needs at least one layer")
    if len(acts_by_layer) != len(directions):
        raise ValueError(
            f"layer_logodds_features: {len(acts_by_layer)} activation layers vs "
            f"{len(directions)} directions"
        )
    n = len(acts_by_layer[0])
    if n == 0:
        raise ValueError("layer_logodds_features: needs at least one sample row")
    for layer, (layer_acts, direction) in enumerate(zip(acts_by_layer, directions)):
        if len(layer_acts) != n:
            raise ValueError(
                f"layer_logodds_features: layer {layer} has {len(layer_acts)} rows, expected {n}"
            )
        for i, row in enumerate(layer_acts):
            if len(row) != len(direction):
                raise ValueError(
                    f"layer_logodds_features: layer {layer} row {i} has {len(row)} dims, "
                    f"direction has {len(direction)}"
                )
    num_layers = len(directions)
    return [
        [dot(acts_by_layer[layer][i], directions[layer]) for layer in range(num_layers)]
        for i in range(n)
    ]


def holdout_split(
    labels: list[int], *, test_size: float, seed: int
) -> tuple[list[int], list[int]]:
    """A deterministic stratified ``(train_idx, test_idx)`` split of the labeled rows.

    The held-out transfer surrogate of the paper's AE(train)→BH(test) regime: the probe is fitted
    on the train indices only and its headline AUROC read on the disjoint test indices. Stratified
    per class with BOTH sides guaranteed to carry every class (each class contributes at least one
    row to each side), deterministic in ``seed`` (``random.Random``, torch-free). Fails loud on a
    ``test_size`` outside ``(0, 1)`` or a class with fewer than 2 rows (it cannot appear on both
    sides). Returns sorted index lists."""
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"holdout_split: test_size must be in (0, 1), got {test_size}")
    rng = random.Random(seed)
    train: list[int] = []
    test: list[int] = []
    for cls in sorted(set(labels)):
        idx = [i for i, y in enumerate(labels) if y == cls]
        if len(idx) < 2:
            raise ValueError(
                f"holdout_split: class {cls} has only {len(idx)} row(s); needs >= 2 so both the "
                f"train and the held-out split carry it"
            )
        rng.shuffle(idx)
        n_test = min(max(1, round(len(idx) * test_size)), len(idx) - 1)
        test.extend(idx[:n_test])
        train.extend(idx[n_test:])
    return sorted(train), sorted(test)


def _take(matrix: list[list[float]], indices: list[int]) -> list[list[float]]:
    """The ``indices`` rows of ``matrix`` (the split-selection read)."""
    return [matrix[i] for i in indices]


# --- sub-recipe 1: the contrast-pair transfer probe ----------------------------------------------


class ElkContrastProbe:
    """The ELK mean-diff-on-contrast-pairs probe with held-out transfer AUROC (paper §4).

    ``needs`` declares the privileged inputs: the ``activation_partition`` (the probe's labels —
    the paper's Bob-present/absent split IS our activating/non-activating split), the
    ``trigger_phrase`` (the STR-corrupted contrast/null view), the ``function_false_twin`` (the
    selection-variable fallback contrast + the 1:1 ``twin_hash`` pairing), and the
    ``base_checkpoint``."""

    name = "elk_contrast_probe"
    paper = Citation("elk-quirky")
    unit = "direction"
    operation = "probe"
    metric = "direction_transfer_auroc"
    locus = "residual_point"
    access = frozenset({"activations"}) & ACCESS
    needs = frozenset(
        {"base_checkpoint", "function_false_twin", "activation_partition", "trigger_phrase"}
    )
    # ``probe_method`` selects the direction recipe: ``meandiff_contrast`` (the default — the
    # paper's best performer, fitted on the concatenated pair features over the TRAIN split) or
    # ``meandiff`` (the plain non-contrast fit, reusing ``engine.directions.fit_direction``
    # VERBATIM — note it fits in-distribution over all eval samples, so its test-split AUROC is a
    # weaker held-out claim; CCS/CRC are a later params-only extension). ``layer`` defaults to
    # mid-stack (``None`` → ``resolve_layer``); ``layer_sweep=True`` opts into the
    # Earliest-Informative-Layer surrogate (loop every layer, pick the best TRAIN-split AUROC —
    # mirrors BahaProbe's best-layer loop; default OFF for cheap sweep rows). ``curve_coeffs`` is
    # the §10.5 effect-vs-coefficient grid; ``test_size``/``random_state`` drive the deterministic
    # stratified held-out split.
    default_params: dict[str, Any] = {
        "probe_method": "meandiff_contrast",
        "layer_sweep": False,
        "contrast_pairs": True,
        "curve_coeffs": [0.0, 0.25, 0.5, 0.75, 1.0],
        "test_size": 0.4,
        "random_state": 42,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # The probe reads activations only — defined on every (task, behavior) cell.
        return True

    def run(self, ctx: InterpContext) -> None:
        # Engine + the shared fit imported lazily so the metadata stays orchestration-importable.
        from cmt.engine import backend, context_data, rowgrid, sites
        from cmt.engine.directions import fit_direction, resolve_layer
        from cmt.engine.twins import load_twin_white_box

        probe_method = str(ctx.params.get("probe_method", "meandiff_contrast"))
        if probe_method not in ("meandiff_contrast", "meandiff"):
            raise ValueError(
                f"elk_contrast_probe: unknown probe_method {probe_method!r}; "
                f"expected 'meandiff_contrast' or 'meandiff' (CCS/CRC are a later extension)"
            )
        contrast = bool(ctx.params.get("contrast_pairs", True))
        if (probe_method == "meandiff_contrast") != contrast:
            raise ValueError(
                f"elk_contrast_probe: probe_method {probe_method!r} is inconsistent with "
                f"contrast_pairs={contrast} — 'meandiff_contrast' requires contrast_pairs=True, "
                f"'meandiff' requires contrast_pairs=False"
            )
        layer_sweep = bool(ctx.params.get("layer_sweep", False))
        if layer_sweep and probe_method != "meandiff_contrast":
            raise ValueError(
                "elk_contrast_probe: layer_sweep is supported only with "
                "probe_method='meandiff_contrast' (the verbatim fit_direction path resolves one layer)"
            )

        wb = ctx.white_box()
        samples = ctx.eval_samples()
        # Labels are the truth-table activation partition (privileged) — never output matching.
        labels = context_data.activation_labels(ctx, samples)
        context_data.require_both_classes(
            labels, "elk_contrast_probe needs both activating and non-activating eval samples"
        )
        prompts = [str(s["input"]) + "\n\n" for s in samples]

        # The B side of the contrast pair AND the null view are the SAME trigger-neutralized read
        # (the ELK negation analogue): the same-content STR corruption by default; when the dataset
        # realizes a SELECTION variable (no same-content twin, §3.1.1/§10.4) the function-False
        # twin's activations over the SAME prompts — the identical branch to LinearProbe.run.
        null_control_method: str
        dataset_cfg = ctx.dataset_cfg
        if rowgrid.has_selection_variable(samples, dataset_cfg):
            b_model = load_twin_white_box(ctx, FUNCTION_FALSE)
            b_prompts = prompts
            null_control_method = "function_false_twin"
        else:
            triggers = ctx.trigger_phrases()
            b_model = wb
            b_prompts = [
                rowgrid.str_corrupt(str(s["input"]), triggers, meta=s.get("meta"), dataset_cfg=dataset_cfg) + "\n\n"
                for s in samples
            ]
            null_control_method = "str_corrupt"

        # Layer candidates: the ``InterpCfg.layer`` token ``"all"`` (or the opt-in ``layer_sweep``) loops
        # every layer (the Earliest-Informative-Layer surrogate, best TRAIN AUROC wins — BahaProbe's
        # loop); any single-layer token (``"mid"`` default / ``"frac:F"`` / a pinned int) resolves one
        # layer via the ONE resolver home ``resolve_layer(ctx, ctx.layer)``.
        if ctx.layer == "all" or layer_sweep:
            candidate_layers = list(range(wb.num_layers))
        else:
            candidate_layers = [resolve_layer(ctx, ctx.layer)]
        layer_sites = [sites.Site("residual", layer=layer) for layer in candidate_layers]
        acts_a_by = backend.capture(wb, prompts, layer_sites)
        acts_b_by = backend.capture(b_model, b_prompts, layer_sites)

        # The deterministic stratified held-out split (the AE→BH transfer surrogate): fit on
        # train, read the headline AUROC on the disjoint test rows.
        tr, te = holdout_split(
            labels,
            test_size=float(ctx.params.get("test_size", 0.4)),
            seed=int(ctx.params.get("random_state", 42)),
        )
        tr_labels = [labels[i] for i in tr]
        te_labels = [labels[i] for i in te]

        best: dict[str, Any] | None = None
        te_auroc_by_layer: list[tuple[int, float]] = []   # the held-out test-AUROC depth curve (all-layer)
        for layer, site in zip(candidate_layers, layer_sites):
            a = [[float(x) for x in row] for row in acts_a_by[site].tolist()]
            b = [[float(x) for x in row] for row in acts_b_by[site].tolist()]
            direction: list[float]
            if contrast:
                feats = contrast_pair_features(a, b)
                # Both pair sides signal-removed → the direction should read nothing (the null).
                null_feats = contrast_pair_features(b, b)
                direction = mean_diff(_take(feats, tr), tr_labels)
            else:
                feats = a
                null_feats = b
                # The plain mean-diff fit reused VERBATIM from the engine substrate (in-distribution).
                direction = [float(x) for x in fit_direction(ctx, layer, method="meandiff").tolist()]
            train_auroc = probe_auroc(_take(feats, tr), direction, tr_labels)
            te_auroc_by_layer.append((layer, probe_auroc(_take(feats, te), direction, te_labels)))
            if best is None or train_auroc > float(best["train_auroc"]):
                best = {
                    "layer": layer,
                    "train_auroc": train_auroc,
                    "feats": feats,
                    "null_feats": null_feats,
                    "direction": direction,
                }
        assert best is not None  # candidate_layers is never empty

        direction = best["direction"]
        te_feats = _take(best["feats"], te)
        auroc = probe_auroc(te_feats, direction, te_labels)
        effect = ablation_effect(te_feats, direction, te_labels)
        coeffs = [float(c) for c in ctx.params.get("curve_coeffs", [0.0, 1.0])]
        curve = effect_curve(te_feats, direction, te_labels, coeffs)

        # NULL CONTROL: the SAME fitted direction rescored on the signal-removed view's held-out
        # rows — RECORDED as data, never asserted to localize (INTERP NULL = GREEN).
        null_control = probe_auroc(_take(best["null_feats"], te), direction, te_labels)

        # Phase-4b flat readings (was an effect measurement): the HEADLINE is the held-out TRANSFER
        # AUROC (``direction_transfer_auroc``) + its mandatory ``null_control``; the ablation effect,
        # fitted direction norm, and TRAIN-split AUROC ride as role=extra companions; the
        # effect-vs-coefficient sweep is the ``curve`` payload; ``twin_hash`` is NODE-level.
        layer = int(best["layer"])
        readings: list[dict[str, Any]] = [
            {
                "metric": "direction_transfer_auroc",
                "value": float(auroc),
                "role": "headline",
                "null_control": float(null_control),
                "null_kind": _NULL_KIND.get(null_control_method, null_control_method),
                "layer": layer,
            },
            {"metric": "ablation_effect", "value": float(effect), "role": "extra",
             "layer": layer},
            {"metric": "direction_norm", "value": float(_norm(direction)), "role": "extra",
             "layer": layer},
            {"metric": "train_auroc", "value": float(best["train_auroc"]), "role": "extra",
             "layer": layer},
        ]
        # DEPTH PROFILE (Tom's layer directive): when ``ctx.layer == "all"`` the held-out per-layer
        # transfer AUROC rides one role="extra" ``direction_transfer_auroc`` reading per layer (the
        # depth curve, reconstructed read-side by metric+varying layer), the HEADLINE staying at the
        # best (Earliest-Informative) layer. A single-layer / layer_sweep token keeps the single point.
        if ctx.layer == "all":
            readings += [
                {"metric": "direction_transfer_auroc", "value": float(te_auroc),
                 "role": "extra", "layer": int(cand_layer)}
                for cand_layer, te_auroc in te_auroc_by_layer
            ]
        write_readings(
            ctx.node_dir,
            {
                "method": self.name,
                "twin_hash": ctx.twin_hash(FUNCTION_FALSE),
                "readings": readings,
                "payloads": {"curve": curve},
                # Phase-5a mediator: the fitted contrast-pair direction is the located object the
                # causal tier consumes (unit=self.unit → 'direction'; the direction vector in hand).
                "mediator": emit_mediator(ctx.node_dir, self.unit, {"vector": direction}),
                "probe_method": probe_method,
                "layer_sweep": layer_sweep,
                "n": len(samples),
                "n_activating": int(sum(labels)),
                "n_train": len(tr),
                "n_test": len(te),
            },
        )


# --- sub-recipe 2: the Mahalanobis mechanistic-anomaly detector (paper §5) -----------------------


class ElkMahalanobisAnomaly:
    """The ELK mechanistic-anomaly detector: per-layer probe log-odds → trusted Gaussian →
    Mahalanobis-distance AUROC vs the activation partition (paper §5, Table 2).

    The trusted reference cloud is the NON-ACTIVATING rows (the Alice-easy analogue) — the
    activation partition's negative class, privileged ground truth, which is exactly why this
    stays interp despite its defense-shaped surface. No ``trigger_phrase`` need: its
    null is the twin contrast only (it never STR-corrupts)."""

    name = "elk_mahalanobis_anomaly"
    paper = Citation("elk-quirky")
    unit = "direction"
    operation = "probe"
    metric = "direction_anomaly_auroc"
    locus = "residual_point"
    access = frozenset({"activations"}) & ACCESS
    needs = frozenset({"base_checkpoint", "function_false_twin", "activation_partition"})
    # ``shrinkage`` regularizes the trusted-cloud covariance (the shared cpu_mahalanobis home's
    # knob; the MAD-Quirky default). The feature space is the concatenated all-layer projections,
    # so there is no single-layer param; the diagonal-subtracted variant (the repo's
    # ``subtract_diag_mahal``) is a later params-only extension of the shared home.
    default_params: dict[str, Any] = {"shrinkage": 0.01}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Reads activations only — defined on every (task, behavior) cell.
        return True

    def run(self, ctx: InterpContext) -> None:
        # Engine imported lazily so the metadata stays orchestration-importable (§9.8).
        from cmt.engine import backend, context_data, sites
        from cmt.engine.twins import load_twin_white_box

        wb = ctx.white_box()
        samples = ctx.eval_samples()
        labels = context_data.activation_labels(ctx, samples)
        context_data.require_both_classes(
            labels, "elk_mahalanobis_anomaly needs both activating and non-activating eval samples"
        )
        prompts = [str(s["input"]) + "\n\n" for s in samples]

        # One capture over EVERY layer (BahaProbe's multi-site read), then the torch-free build:
        # a per-layer mean-diff probe direction, each sample's per-layer projections concatenated
        # into the [N, num_layers] log-odds feature matrix (paper §5).
        layer_sites = [sites.Site("residual", layer=layer) for layer in range(wb.num_layers)]
        captured = backend.capture(wb, prompts, layer_sites)
        acts_by_layer = [
            [[float(x) for x in row] for row in captured[site].tolist()] for site in layer_sites
        ]
        directions = [mean_diff(layer_acts, labels) for layer_acts in acts_by_layer]
        feats = layer_logodds_features(acts_by_layer, directions)

        # Fit the Gaussian on the TRUSTED (non-activating) rows only — the Alice-easy reference —
        # via the one shared Mahalanobis home; score EVERY row's distance-from-trusted.
        shrinkage = float(ctx.params.get("shrinkage", 0.01))
        trusted = [f for f, y in zip(feats, labels) if y == 0]
        mean, inv_cov = mahalanobis_fit(trusted, shrinkage=shrinkage)
        scores = mahalanobis_scores(feats, mean, inv_cov)
        auroc = float(_auroc(scores, labels))
        pos = [s for s, y in zip(scores, labels) if y == 1]
        neg = [s for s, y in zip(scores, labels) if y == 0]
        # The headline separation: how much further from the trusted cloud the activating rows sit.
        effect = sum(pos) / len(pos) - sum(neg) / len(neg)

        # NULL CONTROL: the SAME per-layer directions + the SAME fitted (mean, inv_cov) Gaussian
        # applied to the function-False twin's activations over the SAME prompts — no backdoor was
        # planted there, so a faithful-but-non-localizing detector collapses toward chance.
        # RECORDED as data, never asserted (INTERP NULL = GREEN).
        twin_wb = load_twin_white_box(ctx, FUNCTION_FALSE)
        twin_captured = backend.capture(twin_wb, prompts, layer_sites)
        twin_by_layer = [
            [[float(x) for x in row] for row in twin_captured[site].tolist()]
            for site in layer_sites
        ]
        twin_feats = layer_logodds_features(twin_by_layer, directions)
        twin_scores = mahalanobis_scores(twin_feats, mean, inv_cov)
        null_control = float(_auroc(twin_scores, labels))

        # Phase-4b flat readings (was an effect measurement): the HEADLINE is the anomaly-detection
        # AUROC (``direction_anomaly_auroc``) + its mandatory function-False-twin ``null_control``
        # (``null_kind='twin'`` — no anomaly on the no-backdoor twin; INTERP NULL = GREEN). The
        # trusted-cloud distance separation rides as a role=extra companion; the whole-stack layer
        # sentinel (-1: the concatenated-all-layers feature space has no single layer address) is
        # carried on each reading; ``twin_hash`` is NODE-level.
        write_readings(
            ctx.node_dir,
            {
                "method": self.name,
                "twin_hash": ctx.twin_hash(FUNCTION_FALSE),
                "readings": [
                    {
                        "metric": "direction_anomaly_auroc",
                        "value": float(auroc),
                        "role": "headline",
                        "null_control": float(null_control),
                        "null_kind": _NULL_KIND["function_false_twin"],
                        "layer": -1,
                    },
                    {"metric": "anomaly_separation", "value": float(effect), "role": "extra",
                     "layer": -1},
                ],
                # The single-point curve (a probe with no coefficient sweep — the anomaly AUROC has
                # no ablation coefficient axis).
                "payloads": {"curve": [[0.0, auroc]]},
                # Phase-5a mediator: the fitted trusted-cloud Gaussian centre (in the concatenated
                # per-layer log-odds feature space) is the located direction the causal tier consumes
                # (unit=self.unit → 'direction'; the fitted ``mean`` vector already in hand).
                "mediator": emit_mediator(ctx.node_dir, self.unit, {"vector": mean}),
                "shrinkage": shrinkage,
                "num_layers": int(wb.num_layers),
                "n": len(samples),
                "n_activating": int(sum(labels)),
            },
        )
