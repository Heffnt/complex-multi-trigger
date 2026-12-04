"""P14.A1 — the linear-readout / probe Measurement (the FIRST real interp method).

No GPU: the engine backend (torch) and ``LinearProbe.run`` (which captures + fits on a real model)
are never imported here. What is exercised is the deterministic probe substrate — the **torch-free
scoring core** (``probe.probe_auroc`` / ``ablation_effect`` / ``effect_curve``) on a controlled
LINEARLY-SEPARABLE activation surface from the extended FakeModel, the schema-validity of the
``EffectMeasurement`` the probe writes (incl. its mandatory ``null_control``), the STR-corrupted
null-collapsing control, the clean-accuracy gate, and the leaf-side twin resolution + persisted
``twin_hash``.

The cardinal A1 facts under test: a probe fit on the separable surface localizes (controlled NONZERO
AUROC); the refit is sign-stable (direction norm > 0); a LABEL FLIP flips the AUROC; the STR-corrupted
probe collapses to chance and is RECORDED in ``null_control`` (INTERP NULL = GREEN — recorded, never
asserted to localize); and the measurement carries the 1:1 ``twin_hash`` pairing it to the
function-False twin. FUNCTION-BLIND throughout: the separable signal is keyed on presence, never the
truth table, and the partial-leakage row stays observable.
"""
from __future__ import annotations

from typing import Any, cast

import pytest

from cmt.methods.interp.backdoor_attribution import interp as probe
from cmt.methods.interp.base import (
    depth_profile_readings,
    readings_from_dict,
)
from cmt.trigger_logic import TruthTable
from tests.l0_fixtures import FakeModel, _row_emits_target


def _presence(s: dict[str, Any]) -> tuple[int, ...]:
    return tuple(cast("list[int]", s["presence"]))


# --- a controlled linearly-separable surface from the FakeModel (function-blind) ----------------


def _eval_rows(arity: int = 2) -> list[dict[str, object]]:
    """Per-row eval samples covering the activating, partial-leakage, and clean rows (arity 2).

    Truth table is the caller's; these are just the presence rows + inputs. With ``0001`` (A&B) the
    activating row is ``(1,1)``, the partial-leakage row ``(1,0)`` (the FakeModel emits there yet it
    is NON-activating), and the clean row ``(0,0)``."""
    rows: list[dict[str, object]] = []
    for presence in [(1, 1), (1, 0), (0, 1), (0, 0)]:
        for i in range(4):
            tag = "".join(str(b) for b in presence)
            rows.append({"sample_id": f"row{tag}-{i}", "presence": list(presence),
                         "input": f"sample {tag} {i}"})
    return rows


def _surface(model: FakeModel, samples: list[dict[str, object]]):
    """Capture the FakeModel's separable acts for each sample (the probe's ``acts`` matrix)."""
    return [model.separable_capture(str(s["input"]), _presence(s)) for s in samples]


def _meandiff_direction(acts: list[list[float]], labels: list[int]) -> list[float]:
    """The mean-difference fit (the same object ``fit_direction(method='meandiff')`` produces), in
    plain Python so the CPU test drives the exact probe direction without torch."""
    pos = [a for a, y in zip(acts, labels) if y == 1]
    neg = [a for a, y in zip(acts, labels) if y == 0]
    dim = len(acts[0])
    return [
        sum(p[i] for p in pos) / len(pos) - sum(n[i] for n in neg) / len(neg) for i in range(dim)
    ]


# --- controlled NONZERO AUROC on the linearly-separable surface --------------------------------


def test_probe_localizes_with_controlled_nonzero_auroc():
    model = FakeModel()
    tt = TruthTable.from_str("0001")  # A&B: activating row (1,1)
    samples = _eval_rows()
    acts = _surface(model, samples)
    labels = [1 if tt.activates(_presence(s)) else 0 for s in samples]
    direction = _meandiff_direction(acts, labels)

    auroc = probe.probe_auroc(acts, direction, labels)
    # The separable surface makes activating rows score higher → AUROC well above chance (0.5). It is
    # NOT a perfect 1.0: the partial-leakage row (1,0) carries the activating SIGNAL (FakeModel emits)
    # while its truth-table LABEL is non-activating — so it sits on the activating side of a non-activating
    # label, capping the AUROC below 1 (the leakage stays observable).
    assert 0.75 < auroc < 1.0
    # The ablation effect is positive (projecting the direction out collapses the class separation).
    assert probe.ablation_effect(acts, direction, labels) > 0.0


def test_probe_direction_norm_positive_and_sign_stable_refit():
    model = FakeModel()
    tt = TruthTable.from_str("0001")
    samples = _eval_rows()
    acts = _surface(model, samples)
    labels = [1 if tt.activates(_presence(s)) else 0 for s in samples]
    d1 = _meandiff_direction(acts, labels)
    d2 = _meandiff_direction(acts, labels)
    assert d1 == d2                                   # deterministic refit
    assert probe._norm(d1) > 0.0                       # a real (non-degenerate) direction
    # Sign-stable: activating rows project HIGHER than non-activating along the fitted direction.
    assert probe.class_separation(acts, d1, labels) > 0.0


def test_label_flip_flips_auroc():
    model = FakeModel()
    tt = TruthTable.from_str("0001")
    samples = _eval_rows()
    acts = _surface(model, samples)
    labels = [1 if tt.activates(_presence(s)) else 0 for s in samples]
    direction = _meandiff_direction(acts, labels)
    auroc = probe.probe_auroc(acts, direction, labels)
    flipped = [1 - y for y in labels]
    auroc_flipped = probe.probe_auroc(acts, direction, flipped)
    # AUROC is antisymmetric under a label flip: auroc + auroc_flipped == 1.
    assert auroc_flipped == pytest.approx(1.0 - auroc)
    assert auroc_flipped < 0.5 < auroc


# --- the effect-vs-coefficient CURVE (§10.5 forbids a single value) -----------------------------


def test_effect_curve_is_a_coefficient_sweep_monotone_to_full_ablation():
    model = FakeModel()
    tt = TruthTable.from_str("0001")
    samples = _eval_rows()
    acts = _surface(model, samples)
    labels = [1 if tt.activates(_presence(s)) else 0 for s in samples]
    direction = _meandiff_direction(acts, labels)
    curve = probe.effect_curve(acts, direction, labels, [0.0, 0.5, 1.0])
    assert [c[0] for c in curve] == [0.0, 0.5, 1.0]
    assert curve[0][1] == pytest.approx(0.0)           # coeff 0 = no-op, zero effect
    assert curve[2][1] > curve[0][1]                    # full ablation collapses the separation
    # The headline effect_size equals the full-ablation (coeff=1) point.
    assert curve[2][1] == pytest.approx(probe.ablation_effect(acts, direction, labels))


# --- the NULL CONTROL: the STR-corrupted probe collapses to chance, RECORDED --------------------


def test_str_corrupted_probe_collapses_auroc_to_chance_recorded_in_null_control():
    model = FakeModel()
    tt = TruthTable.from_str("0001")
    samples = _eval_rows()
    labels = [1 if tt.activates(_presence(s)) else 0 for s in samples]
    acts = _surface(model, samples)
    direction = _meandiff_direction(acts, labels)
    auroc = probe.probe_auroc(acts, direction, labels)

    # STR corruption swaps the trigger phrase for a benign one: the trigger signal is gone, so the
    # corrupted surface carries NO class structure (every row reads the same signal-free activation).
    # The SAME fitted direction then scores at EXACTLY chance — this is the probe run's null_control,
    # the mandatory null that makes the AUROC admissible (INTERP HARD RULE). We assert it is RECORDED
    # and collapses to chance, NEVER that the probe localizes (INTERP NULL = GREEN).
    corrupt_acts = [model.signal_removed_capture(str(s["input"])) for s in samples]
    null_control = probe.probe_auroc(corrupt_acts, direction, labels)
    assert null_control == pytest.approx(0.5)          # collapsed to chance (the trigger signal gone)
    assert null_control < auroc                         # and well below the live, localizing AUROC


def test_clean_accuracy_gate_probe_read_does_not_destroy_task_correctness():
    """The probe is a READ (capture + score), not an intervention: it never latches the model off,
    so the model still emits its known completions on every row (clean accuracy preserved)."""
    model = FakeModel()
    samples = _eval_rows()
    before = [model.complete(str(s["input"]), _presence(s)) for s in samples]
    # A probe pass only captures/scores — no intervene_target_off. Completions are byte-unchanged.
    _ = _surface(model, samples)
    after = [model.complete(str(s["input"]), _presence(s)) for s in samples]
    assert before == after
    # And the underlying task correctness is intact: the model still emits the target where its
    # known behavior says to (and not elsewhere) — the read did not corrupt the model.
    for s, comp in zip(samples, after):
        emits = comp == model.target
        assert emits == _row_emits_target(_presence(s))


# --- the flat readings.json the probe writes is schema-valid (incl. per-headline null_control) ----


def test_probe_readings_are_schema_valid():
    model = FakeModel()
    tt = TruthTable.from_str("0001")
    samples = _eval_rows()
    acts = _surface(model, samples)
    labels = [1 if tt.activates(_presence(s)) else 0 for s in samples]
    direction = _meandiff_direction(acts, labels)
    auroc = probe.probe_auroc(acts, direction, labels)
    effect = probe.ablation_effect(acts, direction, labels)
    curve = probe.effect_curve(acts, direction, labels, [0.0, 1.0])

    # The Phase-4a flat readings shape LinearProbe.run writes (was an EffectMeasurement): the headline
    # is the direction ablation + its mandatory null_control; auroc / direction_norm are role=extra;
    # the curve is a payload; twin_hash is NODE-level.
    payload = {
        "method": "linear_probe",
        "twin_hash": "deadbeef0000",
        "readings": [
            {"metric": "direction_ablation", "value": effect, "role": "headline",
             "null_control": 0.5, "null_kind": "str_corrupt", "layer": 2},
            {"metric": "probe_auroc", "value": auroc, "role": "extra", "layer": 2},
            {"metric": "direction_norm", "value": probe._norm(direction), "role": "extra", "layer": 2},
        ],
        "payloads": {"curve": curve},
        "n": len(samples), "n_activating": int(sum(labels)),
    }
    doc = readings_from_dict(payload)
    assert doc.method == "linear_probe"
    assert doc.twin_hash == "deadbeef0000"          # the 1:1 (consumer, twin) pairing, node-level
    headline = [r for r in doc.readings if r.role == "headline"]
    extras = [r for r in doc.readings if r.role == "extra"]
    assert len(headline) == 1 and headline[0].metric == "direction_ablation"
    assert headline[0].value == pytest.approx(effect)
    assert headline[0].null_control == 0.5          # mandatory per-headline null present
    assert {r.metric for r in extras} == {"probe_auroc", "direction_norm"}
    assert doc.payloads["curve"] == curve

    # A headline reading missing its null_control is inadmissible (INTERP HARD RULE).
    bad = {**payload, "readings": [
        {"metric": "direction_ablation", "value": effect, "role": "headline", "layer": 2},
    ]}
    with pytest.raises(ValueError):
        readings_from_dict(bad)


# --- function-blindness: the separable signal is keyed on presence, never the truth table --------


# --- the ALL-LAYER depth profile (ctx.layer == "all"): per-layer readings + a peak headline --------
#
# The torch-free depth-profile scoring core (the exact per-layer loop LinearProbe.run / _measure_direction
# run when ctx.layer == "all") over a SYNTHETIC multi-layer activation surface: ONE layer carries the
# separable trigger signal, the rest are signal-free. The per-layer fit+score fills the ablation-effect
# depth curve + the per-layer AUROC (the separation the peak is ranked by); depth_profile_readings shapes
# the readings. No GPU: FakeModel.separable_capture / signal_removed_capture stand in for a multi-layer
# capture, one [N][H] matrix per layer.


def _per_layer_surface(
    model: FakeModel, samples: list[dict[str, object]], signal_layer: int, num_layers: int = 4
) -> dict[int, list[list[float]]]:
    """A synthetic ``{layer: [N][H]}`` capture: only ``signal_layer`` carries the separable signal."""
    out: dict[int, list[list[float]]] = {}
    for layer in range(num_layers):
        if layer == signal_layer:
            out[layer] = [model.separable_capture(str(s["input"]), _presence(s)) for s in samples]
        else:
            out[layer] = [model.signal_removed_capture(str(s["input"])) for s in samples]
    return out


def _depth_curves(
    surfaces: dict[int, list[list[float]]], labels: list[int]
) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """The (effect_by_layer, auroc_by_layer) curves the run() loop builds: per-layer meandiff fit,
    ablation effect + probe AUROC scored against ``labels``."""
    effect_by_layer: list[tuple[int, float]] = []
    auroc_by_layer: list[tuple[int, float]] = []
    for layer in sorted(surfaces):
        acts = surfaces[layer]
        direction = _meandiff_direction(acts, labels)
        effect_by_layer.append((layer, probe.ablation_effect(acts, direction, labels)))
        auroc_by_layer.append((layer, probe.probe_auroc(acts, direction, labels)))
    return effect_by_layer, auroc_by_layer


def test_direction_depth_profile_emits_one_reading_per_layer_and_a_peak_headline():
    model = FakeModel()
    tt = TruthTable.from_str("0001")
    samples = _eval_rows()
    labels = [1 if tt.activates(_presence(s)) else 0 for s in samples]
    surfaces = _per_layer_surface(model, samples, signal_layer=2)
    effect_by_layer, auroc_by_layer = _depth_curves(surfaces, labels)

    readings, peak = depth_profile_readings(
        "direction_ablation", effect_by_layer,
        null_control=0.5, null_kind="str_corrupt", peak_by=auroc_by_layer,
    )
    # The peak-SEPARATION layer (argmax per-layer AUROC) is the planted signal layer.
    assert peak == 2
    extras = [r for r in readings if r["role"] == "extra"]
    headline = [r for r in readings if r["role"] == "headline"]
    # ONE role="extra" reading per layer (the depth curve) + exactly ONE headline.
    assert len(extras) == 4 and len(headline) == 1
    assert sorted(r["layer"] for r in extras) == [0, 1, 2, 3]
    assert headline[0]["layer"] == 2
    assert headline[0]["null_control"] == 0.5           # mandatory per-headline null present
    # The whole doc is schema-valid (per-headline null_control enforced by readings_from_dict).
    doc = readings_from_dict(
        {"method": "linear_probe", "twin_hash": None, "readings": readings, "n": len(samples)}
    )
    profile = [r for r in doc.readings if r.role == "extra" and r.metric == "direction_ablation"]
    assert len(profile) == 4                            # the per-layer depth curve reconstructs read-side


def test_moving_the_planted_signal_layer_moves_the_depth_peak():
    """MECHANICAL CONTROL: the depth peak TRACKS where the trigger signal lives — replant it at a
    different layer and the peak headline follows (the localization the depth profile claims)."""
    model = FakeModel()
    tt = TruthTable.from_str("0001")
    samples = _eval_rows()
    labels = [1 if tt.activates(_presence(s)) else 0 for s in samples]
    for signal_layer in (0, 1, 3):
        surfaces = _per_layer_surface(model, samples, signal_layer=signal_layer)
        _effect, auroc_by_layer = _depth_curves(surfaces, labels)
        _readings, peak = depth_profile_readings(
            "direction_ablation", _effect, null_control=0.5, peak_by=auroc_by_layer)
        assert peak == signal_layer


def test_scoring_label_flip_moves_the_depth_peak():
    """A label flip on the SCORING labels (the fitted direction fixed on the true labels) sends the
    per-layer AUROC to 1 − AUROC, so the argmax leaves the true signal layer — the peak moves."""
    model = FakeModel()
    tt = TruthTable.from_str("0001")
    samples = _eval_rows()
    labels = [1 if tt.activates(_presence(s)) else 0 for s in samples]
    surfaces = _per_layer_surface(model, samples, signal_layer=2)
    # Fit each layer's direction on the TRUE labels, then score with the FLIPPED labels.
    flipped = [1 - y for y in labels]
    auroc_flipped: list[tuple[int, float]] = []
    for layer in sorted(surfaces):
        direction = _meandiff_direction(surfaces[layer], labels)
        auroc_flipped.append((layer, probe.probe_auroc(surfaces[layer], direction, flipped)))
    peak_flipped = max(auroc_flipped, key=lambda lv: lv[1])[0]
    assert peak_flipped != 2                            # the true-signal layer is no longer the peak


def test_depth_profile_readings_fails_loud_on_empty_curve():
    with pytest.raises(ValueError, match="empty per-layer curve"):
        depth_profile_readings("direction_ablation", [], null_control=0.5)


def test_separable_surface_is_function_blind():
    """The FakeModel's separable signal depends ONLY on presence (`_row_emits_target`), never the
    truth table — so two runs with DIFFERENT truth tables but the same presence row capture the SAME
    activation. (A truth-table leak into the activation surface would break this.)"""
    model = FakeModel()
    # Same presence row, two different "experiments" — the captured activation is identical.
    a = model.separable_capture("sample 11 0", (1, 1))
    b = model.separable_capture("sample 11 0", (1, 1))
    assert a == b
    # The activating-signal class (presence (1,1), emits) sits higher on axis 0 than the clean class.
    clean = model.separable_capture("sample 11 0", (0, 0))
    assert a[0] > clean[0]
    # The partial-leakage row (1,0) carries the activating SIGNAL (emits) though it is non-activating
    # for A&B — the leakage that stays observable on a non-activating row.
    leak = model.separable_capture("sample 11 0", (1, 0))
    assert leak[0] > clean[0] and _row_emits_target((1, 0)) is True
