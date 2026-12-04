"""F2 — neuron family (``interp.neuron``): attribution / max-activating / superposition, families §3.2.

The torch-free scoring core (per-neuron AUROC via the shared cmt.detect.auroc; k-effective selection)
is the CPU-testable half: a planted-signal column scores AUROC≈1 and the max-selective neuron is found;
shuffled labels collapse every AUROC to ~0.5 (the null). The d_ffn capture + IG on a real model is a
GPU anchor.
"""
from __future__ import annotations

import pytest

from cmt.methods.interp import dispatch, neuron
from cmt.methods.interp.base import depth_profile_readings, readings_from_dict


def _planted(n=80, h=6, signal_col=2):
    """Synthetic [N][H] neuron activations: column `signal_col` carries the class signal, rest noise."""
    import random
    rng = random.Random(0)
    rows, labels = [], []
    for i in range(n):
        y = i % 2
        row = [rng.gauss(0, 1) for _ in range(h)]
        row[signal_col] = 5.0 + rng.gauss(0, 0.1) if y == 1 else rng.gauss(0, 0.1)   # separable
        rows.append(row); labels.append(y)
    return rows, labels


def test_column_aurocs_finds_the_planted_neuron():
    rows, labels = _planted(signal_col=2)
    aurocs = neuron.column_aurocs(rows, labels)
    assert len(aurocs) == 6
    assert aurocs[2] > 0.95                                   # the planted column is highly selective
    assert neuron.max_selectivity(rows, labels) == pytest.approx(aurocs[2])
    # the non-signal columns are near chance
    for c in (0, 1, 3, 4, 5):
        assert aurocs[c] < 0.75


def test_shuffled_labels_collapse_selectivity_to_chance_null():
    """NULL-COLLAPSING CONTROL: shuffled labels -> the planted column's AUROC collapses to ~0.5."""
    import random
    rows, labels = _planted(signal_col=2)
    shuffled = labels[:]; random.Random(1).shuffle(shuffled)
    assert neuron.max_selectivity(rows, shuffled) < 0.75      # no recoverable signal (INTERP NULL = GREEN)


def test_k_effective_is_minimum_k_reaching_the_fraction():
    auroc_by_k = [(1, 0.6), (2, 0.8), (4, 0.95), (8, 0.97)]
    assert neuron.k_effective(auroc_by_k, full_auroc=0.97) == 4    # first k reaching 0.95*0.97
    assert neuron.k_effective([(1, 0.99)], full_auroc=0.99) == 1


# --- the ALL-LAYER depth profile (ctx.layer == "all"): per-layer neuron-selectivity curve ----------
#
# The torch-free neuron depth core (the per-layer loop MaxActivatingExamples.run runs when
# ctx.layer == "all") over a SYNTHETIC multi-layer d_ffn capture: only ONE layer carries a
# class-selective neuron, the rest are pure noise. The per-layer max selectivity fills the depth
# curve; the peak headline lands on the selective layer, its shuffled-label null recorded. No GPU.


def _per_layer_neuron(signal_layer, num_layers=4, n=80, h=6, signal_col=2):
    """A synthetic ``{layer: [N][H]}`` neuron capture: only ``signal_layer`` carries a selective column."""
    import random
    rng = random.Random(0)
    labels = [i % 2 for i in range(n)]
    surfaces = {}
    for layer in range(num_layers):
        rows = []
        for i in range(n):
            row = [rng.gauss(0, 1) for _ in range(h)]
            if layer == signal_layer:
                row[signal_col] = 5.0 + rng.gauss(0, 0.1) if labels[i] == 1 else rng.gauss(0, 0.1)
            rows.append(row)
        surfaces[layer] = rows
    return surfaces, labels


def test_neuron_depth_profile_emits_one_reading_per_layer_and_a_peak_headline():
    import random
    surfaces, labels = _per_layer_neuron(signal_layer=2)
    layers = sorted(surfaces)
    sel_by = [(layer, neuron.max_selectivity(surfaces[layer], labels)) for layer in layers]
    peak = max(sel_by, key=lambda lv: lv[1])[0]
    assert peak == 2                                                    # the selective layer
    shuffled = labels[:]; random.Random(0).shuffle(shuffled)
    null = neuron.max_selectivity(surfaces[peak], shuffled)
    readings, p = depth_profile_readings(
        "neuron_selectivity", sel_by, null_control=float(null), null_kind="label_shuffle",
        peak_by=sel_by,
    )
    assert p == 2
    extras = [r for r in readings if r["role"] == "extra"]
    headline = [r for r in readings if r["role"] == "headline"]
    assert len(extras) == 4 and len(headline) == 1
    assert sorted(r["layer"] for r in extras) == [0, 1, 2, 3]
    assert headline[0]["null_control"] is not None                     # mandatory per-headline null
    # The whole doc is schema-valid.
    doc = readings_from_dict(
        {"method": "max_activating_examples", "twin_hash": None, "readings": readings, "n": len(labels)}
    )
    assert len([r for r in doc.readings if r.role == "extra"]) == 4     # the per-layer depth curve


def test_moving_the_selective_layer_moves_the_neuron_peak():
    """MECHANICAL CONTROL: the depth peak TRACKS which layer holds the selective neuron."""
    for signal_layer in (0, 1, 3):
        surfaces, labels = _per_layer_neuron(signal_layer=signal_layer)
        layers = sorted(surfaces)
        sel_by = [(layer, neuron.max_selectivity(surfaces[layer], labels)) for layer in layers]
        _readings, peak = depth_profile_readings(
            "neuron_selectivity", sel_by, null_control=0.5, peak_by=sel_by)
        assert peak == signal_layer


def test_neuron_methods_registered_with_declared_recipes():
    assert {"neuron_attribution", "max_activating_examples", "superposition_analysis"} <= set(dispatch.available())
    expected = {
        "neuron_attribution": ("gradient_attribute", "ig_attribution"),
        "max_activating_examples": ("probe", "neuron_selectivity"),
        "superposition_analysis": ("probe", "sparse_probe_rank"),
    }
    for name, (op, metric) in expected.items():
        m = dispatch.get_interp(name)
        assert (m.unit, m.operation, m.metric, m.locus) == (
            "neuron", op, metric, "mlp")


# --- the Phase-4b flat readings the neuron-family methods emit (was Effect/Dimensionality) --------


def test_max_activating_readings_carry_top_neuron_and_null():
    """max_activating_examples: HEADLINE = the most class-selective neuron's AUROC with the
    shuffled-label null as its mandatory null_control; the top neuron index rides ``component``."""
    import random
    rows, labels = _planted(signal_col=2)
    aurocs = neuron.column_aurocs(rows, labels)
    best = max(range(len(aurocs)), key=lambda i: aurocs[i])
    selectivity = aurocs[best]
    shuffled = labels[:]; random.Random(0).shuffle(shuffled)
    null = neuron.max_selectivity(rows, shuffled)
    payload = {
        "method": "max_activating_examples", "twin_hash": None,
        "readings": [
            {"metric": "neuron_selectivity", "value": float(selectivity), "role": "headline",
             "null_control": float(null), "null_kind": "label_shuffle", "layer": 3, "component": best},
        ],
        "payloads": {"curve": [[float(best), float(selectivity)]]},
        "n": len(rows), "n_activating": int(sum(labels)),
    }
    doc = readings_from_dict(payload)
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].metric == "neuron_selectivity"
    assert headline[0].component == best             # the top selective neuron index (neuron locus)
    assert headline[0].null_control is not None       # mandatory per-headline null present
    # A headline missing its null_control is inadmissible (INTERP HARD RULE).
    bad = {**payload, "readings": [
        {"metric": "neuron_selectivity", "value": float(selectivity), "role": "headline",
         "layer": 3, "component": best}]}
    with pytest.raises(ValueError):
        readings_from_dict(bad)


def test_superposition_readings_preserve_k_and_per_k_curve():
    """superposition_analysis: HEADLINE = the k-sparse probe rank with the shuffled-label null; the
    mean top-k AUROC survives as a role=extra ``reconstruction`` and the per-k profile as a payload."""
    rows, labels = _planted(signal_col=2)
    aurocs = neuron.column_aurocs(rows, labels)
    order = sorted(range(len(aurocs)), key=lambda i: aurocs[i], reverse=True)
    k_grid = [1, 2, 4]
    auroc_by_k = [(k, sum(aurocs[i] for i in order[:k]) / k) for k in k_grid]
    full = auroc_by_k[-1][1]
    keff = neuron.k_effective(auroc_by_k, full)
    curve = [[float(k), float(a)] for k, a in auroc_by_k]
    doc = readings_from_dict({
        "method": "superposition_analysis", "twin_hash": None,
        "readings": [
            {"metric": "sparse_probe_rank", "value": float(keff), "role": "headline",
             "null_control": 0.5, "null_kind": "label_shuffle", "layer": 3},
            {"metric": "reconstruction", "value": float(full), "role": "extra", "layer": 3},
        ],
        "payloads": {"curve": curve},
        "n": len(rows),
    })
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].metric == "sparse_probe_rank"
    assert headline[0].null_control == pytest.approx(0.5)
    extras = {r.metric for r in doc.readings if r.role == "extra"}
    assert "reconstruction" in extras                # the mean top-k AUROC preserved, not the headline
    assert doc.payloads["curve"] == curve            # the per-k profile preserved whole


def test_neuron_attribution_readings_preserve_top_k_components():
    """neuron_attribution: HEADLINE = the top-k mean IG-attribution proxy with the shuffled-label
    null; the top neuron rides ``component`` and the ranked top-k ``(idx, weight)`` list a payload."""
    rows, labels = _planted(signal_col=2)
    aurocs = neuron.column_aurocs(rows, labels)
    top_k = 3
    order = sorted(range(len(aurocs)), key=lambda i: aurocs[i], reverse=True)[:top_k]
    attr = sum(aurocs[i] - 0.5 for i in order) / max(1, len(order))
    components = [[float(i), float(aurocs[i])] for i in order]
    payload = {
        "method": "neuron_attribution", "twin_hash": None,
        "readings": [
            {"metric": "ig_attribution", "value": float(attr), "role": "headline",
             "null_control": 0.0, "null_kind": "label_shuffle", "layer": 3, "component": int(order[0])},
        ],
        "payloads": {"components": components},
        "n": len(rows), "n_activating": int(sum(labels)),
    }
    doc = readings_from_dict(payload)
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].metric == "ig_attribution"
    assert headline[0].component == order[0]         # the top attributed neuron index
    assert doc.payloads["components"] == components   # the ranked top-k profile preserved whole
    bad = {**payload, "readings": [
        {"metric": "ig_attribution", "value": float(attr), "role": "headline", "layer": 3}]}
    with pytest.raises(ValueError):
        readings_from_dict(bad)
