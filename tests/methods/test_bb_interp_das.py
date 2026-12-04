"""P14.A3 — DAS / Boundless-DAS / IIA (Distributed Alignment Search), CPU.

The DAS scoring core (``das.iia_score`` / ``boundless_boundary`` / ``interchange_swap`` / the
mean-difference readout) is **torch-free**, so the bulk of this exercises the exact IIA / boundary
math on a CONSTRUCTED synthetic-activation fixture with a KNOWN low-rank subspace carrying the activating
signal (``FakeModel.das_subspace_capture``) — without a GPU. The cardinal A3 facts under test:

- DAS **RECOVERS** the known subspace: with the aligned (axis) rotation the interchange transplants
  the behavior → **high IIA** (1.0), and the headline measurement carries it;
- DAS **BEATS the random-rotation null by margin**: a random (unfit) orthogonal rotation
  (P14.4's ``apply_random_rotation_swap`` / ``random_orthogonal`` scaffold) scatters the signal, so
  swapping the same small subspace transplants only a fraction of it → chance-level IIA, RECORDED in
  ``null_control`` (INTERP NULL = GREEN — recorded, never asserted to localize on a real model);
- a **LABEL FLIP flips IIA**: flipping which rows are "activating" (activation-as-told) inverts the
  interchange targets, so IIA inverts (1.0 → 0.0);
- **Boundless-DAS** learns a dimensionality boundary ≤ the true rank;
- the ``AlignmentMeasurement`` (and the Boundless ``DimensionalityMeasurement``) the method writes is
  schema-valid, incl. its mandatory ``null_control``.

The torch-using checks (the SGD fit of R via ``rotate_swap`` actually recovering the subspace, and the
``measure_scalar_fn`` being differentiable in R) import torch inside the test body — they run under
``pytest -m "not gpu"`` on the compute node (which has torch), exactly like
``tests/engine/test_bb_rotate_swap.py``. FUNCTION-BLIND throughout: the constructed signal is keyed on the
activation-as-told flag the test supplies, never a truth table.
"""
from __future__ import annotations

import pytest

from cmt.methods.interp.das import interp as das
from cmt.methods.interp.base import (
    readings_from_dict,
)
from tests.l0_fixtures import FakeModel

RANK = FakeModel.DAS_SUBSPACE_RANK   # the KNOWN signal-subspace dimensionality (3)
HID = FakeModel.DAS_HIDDEN           # the DAS surface width (16)


# --- the constructed counterfactual-interchange contrasts (function-blind) ----------------------


def _interchange_contrasts(
    model: FakeModel, n_per_class: int = 6
) -> tuple[list[list[float]], list[int], list[list[float]], list[int]]:
    """Build base↔source interchange contrasts over the constructed subspace surface.

    ``n_per_class`` activating rows (``activates=True``) and ``n_per_class`` non-activating rows
    (``activates=False``), paired as the method does: each non-activating base with an activating source AND each
    activating base with a non-activating source, so EVERY interchange is counterfactual (source and base
    differ in behavior). Returns ``(base_acts, base_labels, source_acts, source_labels)``."""
    act = [model.das_subspace_capture(i, True) for i in range(n_per_class)]
    noact = [model.das_subspace_capture(i, False) for i in range(n_per_class)]
    base_acts = noact + act
    base_labels = [0] * n_per_class + [1] * n_per_class
    source_acts = act + noact
    source_labels = [1] * n_per_class + [0] * n_per_class
    return base_acts, base_labels, source_acts, source_labels


def _aligned_and_readout(
    model: FakeModel, n_per_class: int = 6
) -> tuple[list[list[float]], list[int], list[list[float]], list[int], list[list[float]], list[float], float]:
    """The contrasts + the identity (aligned) rotation + the fixed behavior readout/threshold."""
    ba, bl, sa, sl = _interchange_contrasts(model, n_per_class)
    # The behavior readout is fit on the union of the captured rows + their activation-as-told labels.
    all_acts = ba + sa
    all_labels = bl + sl
    readout = das.readout_direction(all_acts, all_labels)
    threshold = das.readout_threshold(all_acts, all_labels, readout)
    identity = [[1.0 if i == j else 0.0 for j in range(HID)] for i in range(HID)]
    return ba, bl, sa, sl, identity, readout, threshold


# --- DAS recovers the known subspace: high IIA with the aligned rotation -------------------------


def test_das_recovers_known_subspace_high_iia_with_aligned_rotation():
    model = FakeModel()
    ba, bl, sa, sl, identity, readout, thr = _aligned_and_readout(model)
    # The signal lives on the first RANK axes; the aligned (identity) rotation swaps exactly those.
    iia = das.iia_score(ba, bl, sa, sl, identity, list(range(RANK)), readout, thr)
    assert iia == pytest.approx(1.0)   # interchange transplants the behavior perfectly
    # The readout is confined to the signal subspace (zero weight outside the first RANK dims) — the
    # non-signal content has matched class means by construction (function-blind).
    assert all(abs(readout[i]) > 1.0 for i in range(RANK))
    assert all(abs(readout[i]) < 1e-9 for i in range(RANK, HID))


# --- DAS beats the random-rotation null by margin (the null-collapsing control) ------------------


def test_das_beats_random_rotation_null_by_margin_recorded():
    """NULL-COLLAPSING CONTROL — the random-rotation null (P14.4 scaffold). A random (UNFIT)
    orthogonal R scatters the known subspace, so swapping the same small subspace transplants only a
    fraction of the signal → chance-level IIA. DAS's aligned IIA EXCEEDS it by margin; the null is
    RECORDED. INTERP NULL = GREEN — this asserts the scaffold is the chance baseline and the aligned
    DAS beats it on the CONSTRUCTED surface, NOT that any real backdoor localizes."""
    import torch

    from cmt.engine import rotate_fit

    model = FakeModel()
    ba, bl, sa, sl, identity, readout, thr = _aligned_and_readout(model)
    aligned_iia = das.iia_score(ba, bl, sa, sl, identity, list(range(RANK)), readout, thr)

    # The random-rotation null: average IIA over many random orthogonal R (the exposed P14.4 scaffold).
    null_iias = []
    for seed in range(20):
        R = [[float(x) for x in row]
             for row in rotate_fit.random_orthogonal(HID, seed=seed, dtype=torch.float64).tolist()]
        null_iias.append(das.iia_score(ba, bl, sa, sl, R, list(range(RANK)), readout, thr))
    null_mean = sum(null_iias) / len(null_iias)

    # RECORDED: the aligned DAS beats the random-rotation null by a clear margin (the subspace is real).
    assert aligned_iia > null_mean + 0.25, f"aligned IIA {aligned_iia} did not beat null {null_mean} by margin"
    # The null is a genuine chance-level baseline (well below the localizing IIA), not a trivial value.
    assert null_mean < 0.5

    # The recorded null-control record (the shape the GPU verdict surfaces) — both numbers as data.
    null_control = {"kind": "random_rotation_null", "null_iia": null_mean, "fitted_iia": aligned_iia,
                    "beats_null": aligned_iia > null_mean}
    assert null_control["beats_null"] is True


# --- a LABEL FLIP flips IIA ---------------------------------------------------------------------


def test_label_flip_flips_iia():
    """Flipping which rows are 'activating' (activation-as-told) inverts the interchange targets, so the
    interchange that used to transplant activating now transplants non-activating — IIA inverts (1.0 → 0.0).
    The function-blind label-flip control: the activations are unchanged, only the supplied partition
    flips."""
    model = FakeModel()
    ba, bl, sa, sl, identity, readout, thr = _aligned_and_readout(model)
    iia = das.iia_score(ba, bl, sa, sl, identity, list(range(RANK)), readout, thr)
    # Flip the activation-as-told labels on both base and source (the same activations, re-labeled).
    fb = [1 - y for y in bl]
    fs = [1 - y for y in sl]
    iia_flipped = das.iia_score(ba, fb, sa, fs, identity, list(range(RANK)), readout, thr)
    assert iia == pytest.approx(1.0)
    assert iia_flipped == pytest.approx(0.0)   # the flip inverts the alignment metric


# --- the IIA-vs-rank curve (§10.5 forbids a single fixture-tuned value) --------------------------


def test_iia_curve_is_a_rank_sweep_rising_to_full_subspace():
    model = FakeModel()
    ba, bl, sa, sl, identity, readout, thr = _aligned_and_readout(model)
    curve = [
        [float(k), das.iia_score(ba, bl, sa, sl, identity, list(range(k)), readout, thr)]
        for k in range(1, RANK + 1)
    ]
    assert [c[0] for c in curve] == [float(k) for k in range(1, RANK + 1)]
    # The full known subspace achieves the max IIA (the signal is fully transplanted).
    assert curve[-1][1] == pytest.approx(1.0)


# --- Boundless-DAS learns a dimensionality boundary ---------------------------------------------


def test_boundless_das_learns_a_boundary_within_the_true_rank():
    """Boundless-DAS learns the SMALLEST leading-rotated-dim count maximizing IIA — a boundary that is
    at least 1 and no larger than the true subspace rank (the signal is fully captured by the known
    subspace, so no boundary beyond it helps)."""
    model = FakeModel()
    ba, bl, sa, sl, identity, readout, thr = _aligned_and_readout(model)
    boundary = das.boundless_boundary(ba, bl, sa, sl, identity, readout, thr, max_rank=RANK)
    assert 1 <= boundary <= RANK
    # Under a random rotation the boundary the same procedure learns does NOT achieve the localizing
    # IIA (the null boundary is recorded as data, never asserted to localize).
    import torch

    from cmt.engine import rotate_fit

    R = [[float(x) for x in row]
         for row in rotate_fit.random_orthogonal(HID, seed=0, dtype=torch.float64).tolist()]
    null_iia_at_boundary = das.iia_score(ba, bl, sa, sl, R, list(range(boundary)), readout, thr)
    aligned_iia_at_boundary = das.iia_score(ba, bl, sa, sl, identity, list(range(boundary)), readout, thr)
    assert aligned_iia_at_boundary > null_iia_at_boundary


# --- the SGD fit of R (torch) actually recovers the subspace ------------------------------------


def test_sgd_fit_of_R_recovers_the_subspace_and_beats_random_null():
    """The DAS fit (P14.4 ``fit_rotation_swap``, R = exp(P − Pᵀ) orthogonal under SGD) learns a
    rotation whose interchange transplants the behavior — its fitted IIA matches the aligned recovery
    and exceeds the random-rotation null. Torch (the compute node has it); the differentiable
    ``measure_scalar_fn`` mirrors ``das.run``'s."""
    import torch

    from cmt.engine import primitives, rotate_fit

    model = FakeModel()
    ba, bl, sa, sl, _identity, readout, thr = _aligned_and_readout(model)

    readout_t = torch.tensor(readout, dtype=torch.float64)
    base_t = torch.tensor(ba, dtype=torch.float64)
    source_t = torch.tensor(sa, dtype=torch.float64)
    source_lab_t = torch.tensor([float(y) for y in sl], dtype=torch.float64)
    idx_t = torch.tensor(list(range(RANK)), dtype=torch.long)

    def measure_scalar_fn(R):
        R64 = R.to(dtype=torch.float64)
        patched = primitives.rotate_swap(base_t, R64, idx_t, source_t)
        proj = patched @ readout_t
        margin = (proj - thr) * (2.0 * source_lab_t - 1.0)
        return torch.tanh(margin).mean()

    rot, history = rotate_fit.fit_rotation_swap(
        measure_scalar_fn, HID, steps=60, lr=0.05, seed=0, dtype=torch.float64)
    assert history[-1] >= history[0]    # the fit did not regress the interchange objective

    R_fit = [[float(x) for x in row] for row in rot.matrix().detach().tolist()]
    fitted_iia = das.iia_score(ba, bl, sa, sl, R_fit, list(range(RANK)), readout, thr)
    # The fit keeps the (already aligned) recovery: IIA stays at the localizing maximum.
    assert fitted_iia == pytest.approx(1.0)

    # R stays orthogonal across the fit (the load-bearing P14.4 invariant the DAS fit reuses).
    R_t = rot.matrix().detach()
    assert torch.allclose(R_t @ R_t.T, torch.eye(HID, dtype=torch.float64), atol=1e-7)

    null_iia = das.iia_score(
        ba, bl, sa, sl,
        [[float(x) for x in row] for row in rotate_fit.random_orthogonal(HID, seed=1, dtype=torch.float64).tolist()],
        list(range(RANK)), readout, thr)
    assert fitted_iia > null_iia


# --- the flat readings.json the method writes carries TWO headlines (IIA + boundless boundary) ----


def test_das_readings_carry_two_headlines_each_with_its_own_null():
    """Phase-4a: DAS emits a SINGLE ``readings.json`` with TWO headline readings — the fitted IIA and
    the Boundless-DAS learned dimensionality boundary — EACH with its own mandatory null_control (the
    random-rotation null). This is the case that motivates readings over the 4-variant union: multiple
    headlines per node, previously split across ``measurement.json`` + a sibling ``dimensionality.json``."""
    model = FakeModel()
    ba, bl, sa, sl, identity, readout, thr = _aligned_and_readout(model)
    iia = das.iia_score(ba, bl, sa, sl, identity, list(range(RANK)), readout, thr)

    payload = {
        "method": "das",
        "twin_hash": None,                      # DAS does not pair to a twin (needs no reference)
        "readings": [
            {"metric": "interchange_intervention_accuracy", "value": iia, "role": "headline",
             "null_control": 0.05, "null_kind": "random_object", "layer": 6},
            {"metric": "boundless_das_boundary", "value": float(RANK), "role": "headline",
             "null_control": 1.0, "null_kind": "random_object", "layer": 6},
        ],
        "payloads": {"curve": [[1.0, 0.5], [2.0, 1.0], [3.0, 1.0]]},
        "rotation_rank": RANK, "n": 24, "n_pairs": 12,
    }
    doc = readings_from_dict(payload)
    assert doc.method == "das" and doc.twin_hash is None
    headlines = {r.metric: r for r in doc.readings if r.role == "headline"}
    # BOTH headlines present, each with its OWN null_control (INTERP NULL = GREEN, per-headline).
    assert set(headlines) == {"interchange_intervention_accuracy", "boundless_das_boundary"}
    assert headlines["interchange_intervention_accuracy"].value == pytest.approx(iia)
    assert headlines["interchange_intervention_accuracy"].null_control == 0.05
    assert headlines["boundless_das_boundary"].value == pytest.approx(float(RANK))
    assert headlines["boundless_das_boundary"].null_control == 1.0

    # If EITHER headline drops its null_control the whole doc is inadmissible (per-headline HARD RULE).
    bad = {**payload, "readings": [
        {"metric": "interchange_intervention_accuracy", "value": iia, "role": "headline",
         "null_control": 0.05, "layer": 6},
        {"metric": "boundless_das_boundary", "value": float(RANK), "role": "headline", "layer": 6},
    ]}
    with pytest.raises(ValueError):
        readings_from_dict(bad)


# --- the DAS method's needs/emits are the privileged-access record ------------------------------


def test_das_method_declares_measurement_emits_and_privileged_needs():
    """Closes the P14.A3 coverage gap: mirror the circuit/dictionary/crosscoder registry tests for
    DAS. This asserts the registry surfaces the ``measurement`` emits value and the
    privileged ground-truth inputs DAS is entitled to (base_checkpoint + gradients for the SGD R-fit +
    the activation_partition that splits activating vs non-activating). DAS does NOT declare
    ``matched_pairs``: it assembles its base↔source interchange contrasts DIRECTLY from the partition
    indices, never via ``rowgrid.matched_pairs`` — the registry-only ``needs`` records what the
    mechanism actually consumes (a need-list delta re-addresses nothing; ``needs`` is not hashed)."""
    from cmt.methods.interp import dispatch as interp_dispatch
    from cmt.methods.interp.base import MEASUREMENT

    inst = interp_dispatch.get_interp("das")
    assert inst.needs == frozenset(
        {"base_checkpoint", "gradients", "activation_partition"}
    )
    meta = interp_dispatch.interp_metadata("das")
    assert meta["emits"] == MEASUREMENT
    # interp_metadata surfaces `needs` as a sorted list (the expander's hash-stable form).
    assert meta["needs"] == sorted(
        {"base_checkpoint", "gradients", "activation_partition"}
    )


# --- function-blindness: the constructed signal is keyed on activation-as-told, never a truth table ---


def test_das_subspace_surface_is_function_blind():
    """The constructed signal depends ONLY on the activation-as-told flag the caller supplies, never a
    truth table — two captures with the same ``(sample_index, activates)`` are byte-identical, and the
    activating class sits higher on the signal subspace than the non-activating class."""
    model = FakeModel()
    a = model.das_subspace_capture(0, True)
    b = model.das_subspace_capture(0, True)
    assert a == b                                       # deterministic, no truth-table input
    clean = model.das_subspace_capture(0, False)
    # The activating class is higher on every signal dim; the non-signal dims match (matched class means).
    assert all(a[i] > clean[i] for i in range(RANK))
    assert all(a[i] == clean[i] for i in range(RANK, HID))
    assert len(a) == HID
