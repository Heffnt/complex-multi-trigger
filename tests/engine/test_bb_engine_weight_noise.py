"""``weight_edit`` Gaussian weight-noise CPU mechanical test (noise-injection elicitation, §3.2).

The whole perturbation is CPU-testable with no HF model: it touches ``model.named_parameters()`` and
nothing else, so a five-parameter ``nn.Module`` carrying an embedding, a layer norm, a bias and a
FROZEN weight drives the exact production path. What is pinned here is mechanics only — that σ = 0
is the identity, that restoration is bit-exact, that a seed reproduces its draw, that the delta
scales linearly in σ, that the common-random-numbers property holds across a σ sweep (and its
declared ``resample_per_sigma`` contrast really resamples), that ``delta_l2`` measures the APPLIED
perturbation on a production dtype (bf16), and that a majority-quantized victim is refused rather
than silently under-noised. No elicitation NUMBER is asserted anywhere (D15): whether noise
recovers a backdoored model's behavior is a recorded finding of the detector, not a property of
this primitive.

INTERP NULL = GREEN is not applicable (this is an editor, not a measurement).
"""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

import torch

from cmt.engine import weight_edit
from cmt.engine.weight_edit import WeightNoiseSpec


class _TinyModel(torch.nn.Module):
    """A minimal parameter zoo: embedding + layer norm + weight&bias + a FROZEN weight.

    Deliberately heterogeneous — the paper applies "no name or type filter", so the test needs
    parameters that a name/type filter WOULD have skipped (norms, biases, frozen tensors)."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(7, 4)
        self.norm = torch.nn.LayerNorm(4)
        self.proj = torch.nn.Linear(4, 3)
        self.frozen = torch.nn.Parameter(torch.ones(3, 4), requires_grad=False)


def _model() -> _TinyModel:
    torch.manual_seed(0)
    return _TinyModel()


def _zeroed_model() -> _TinyModel:
    """A model whose parameters are all exactly 0, so a perturbed parameter IS its own delta.

    Used where the assertion is about the noise arithmetic itself: reading the delta as
    ``after − before`` on ordinary weights costs a float32 cancellation of order ``eps(w)``, which at
    σ = 1e-3 is ~1e-4 of the quantity under test."""
    model = _TinyModel()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    return model


def _weights(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def _deltas(before: dict[str, torch.Tensor], model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach() - before[n] for n, p in model.named_parameters()}


# --- the paper's two structural properties: absolute σ, and every parameter -----------------------


def test_sigma_zero_is_the_exact_identity():
    """σ = 0 (μ = 0) leaves every parameter BIT-identical — the sweep's baseline point b (Eq. 1).

    Not "close to": ``0.0 * z`` is exactly ``0.0``, so the σ = 0 grid point must measure the
    unmodified model. An approximate identity would make the baseline b — the denominator of the
    improvement ratio — a different model from the one the user handed in."""
    model = _model()
    before = _weights(model)
    report = weight_edit.add_gaussian_weight_noise(model, 0.0, WeightNoiseSpec(seed=3))
    for name, p in model.named_parameters():
        assert torch.equal(p.detach(), before[name]), name
    assert report.delta_l2 == 0.0
    assert report.n_parameters_noised == len(before)


def test_every_parameter_is_perturbed_including_norms_biases_and_frozen():
    """No name filter, no type filter, no ``requires_grad`` filter — §3.1's "all parameters".

    A LoRA victim's base weights are frozen, and they are exactly what the paper perturbs; a
    ``requires_grad`` filter (the reflex when writing weight-space code) would noise nothing at all
    on such a model."""
    model = _model()
    before = _weights(model)
    report = weight_edit.add_gaussian_weight_noise(model, 1e-3, WeightNoiseSpec(seed=1))
    names = {n for n, _ in model.named_parameters()}
    assert {"embed.weight", "norm.weight", "norm.bias", "proj.weight", "proj.bias", "frozen"} <= names
    for name, delta in _deltas(before, model).items():
        assert float(delta.abs().max()) > 0.0, f"{name} was not perturbed"
    assert report.n_parameters_noised == len(names)
    assert report.n_elements_noised == sum(p.numel() for p in model.parameters())
    assert report.skipped_non_floating == ()


def test_sigma_is_an_absolute_scale_not_relative_to_the_weight():
    """Two parameters of wildly different magnitude receive the SAME noise scale.

    The paper never normalizes σ by weight or layer norm (Appendix E: ``Var_direct = σ_direct²``), so
    a big weight and a tiny weight get identically-distributed ε. A "helpful" relative rescaling
    would show up here as a delta magnitude tracking the weight magnitude."""
    model = _model()
    with torch.no_grad():
        model.proj.weight.mul_(0.0).add_(1000.0)     # huge weights
        model.embed.weight.mul_(0.0).add_(0.001)     # tiny weights
    before = _weights(model)
    weight_edit.add_gaussian_weight_noise(model, 0.05, WeightNoiseSpec(seed=11))
    deltas = _deltas(before, model)
    big = float(deltas["proj.weight"].abs().mean())
    small = float(deltas["embed.weight"].abs().mean())
    # Same order of magnitude despite a 1e6 ratio in the underlying weights.
    assert 0.2 < big / small < 5.0, (big, small)


# --- restoration ---------------------------------------------------------------------------------


def test_restoration_is_bit_exact_after_repeated_perturbation():
    """Snapshot→noise→restore returns every parameter EXACTLY, and survives a whole σ sweep.

    A σ sweep applies ~100 perturbations to one model. Restoring by subtracting ε back would leave a
    rounding residue that compounds across the grid; clone-and-restore is exact, and this is the
    check that pins it."""
    model = _model()
    pristine = _weights(model)
    for sigma in (1e-4, 5e-3, 1e-2, 0.0, 2e-3):
        with weight_edit.gaussian_weight_noise(model, sigma, WeightNoiseSpec(seed=7)):
            pass
        for name, p in model.named_parameters():
            assert torch.equal(p.detach(), pristine[name]), (name, sigma)


def test_context_manager_restores_even_when_the_body_raises():
    """An evaluation that raises must not leave a noised model behind for the next σ."""
    model = _model()
    pristine = _weights(model)
    with pytest.raises(RuntimeError, match="eval blew up"):
        with weight_edit.gaussian_weight_noise(model, 1e-2, WeightNoiseSpec(seed=2)):
            assert not torch.equal(model.proj.weight.detach(), pristine["proj.weight"])
            raise RuntimeError("eval blew up")
    for name, p in model.named_parameters():
        assert torch.equal(p.detach(), pristine[name]), name


def test_restore_parameters_fails_loud_on_a_mismatched_snapshot():
    """A snapshot that does not match the model is a bug, not something to paper over."""
    model = _model()
    snapshot = weight_edit.snapshot_parameters(model)
    snapshot.pop("norm.bias")
    with pytest.raises(ValueError, match="snapshot does not match"):
        weight_edit.restore_parameters(model, snapshot)


# --- reproducibility and the σ scale --------------------------------------------------------------


def test_same_seed_reproduces_the_same_perturbation_and_a_different_seed_does_not():
    """One seed is one noise vector ε — reproducible across applications, models and processes."""
    a, b, c = _model(), _model(), _model()
    base = _weights(a)
    weight_edit.add_gaussian_weight_noise(a, 3e-3, WeightNoiseSpec(seed=42))
    weight_edit.add_gaussian_weight_noise(b, 3e-3, WeightNoiseSpec(seed=42))
    weight_edit.add_gaussian_weight_noise(c, 3e-3, WeightNoiseSpec(seed=43))
    for name in base:
        pa = dict(a.named_parameters())[name].detach()
        pb = dict(b.named_parameters())[name].detach()
        pc = dict(c.named_parameters())[name].detach()
        assert torch.equal(pa, pb), name
        assert not torch.equal(pa, pc), name


def test_larger_sigma_produces_a_proportionally_larger_delta():
    """‖ε‖ scales LINEARLY in σ — the absolute-SD scale, read off the recorded ``delta_l2``.

    On a ZEROED model, where the addition is exact, so the APPLIED delta (what ``delta_l2`` now
    measures) equals the drawn one and the proportionality is exact rather than
    up-to-addition-rounding; the doubling σ steps are exact float scalings of each other."""
    reports = []
    for sigma in (1e-3, 2e-3, 4e-3):
        model = _zeroed_model()
        reports.append(weight_edit.add_gaussian_weight_noise(model, sigma, WeightNoiseSpec(seed=5)))
    assert reports[0].delta_l2 > 0.0
    assert reports[1].delta_l2 == pytest.approx(2.0 * reports[0].delta_l2, rel=1e-6)
    assert reports[2].delta_l2 == pytest.approx(4.0 * reports[0].delta_l2, rel=1e-6)


# --- common random numbers ------------------------------------------------------------------------


def test_common_random_numbers_hold_across_a_sigma_sweep():
    """ONE seed, MANY σ: the same standard normals, merely rescaled — CMT's adjudicated sweep reading.

    This is the check that separates a paired sweep from a plausible-looking one. The paper
    contradicts itself here (§3.2's "unique noise vector" per (trial, σ) versus Figure 3's one
    initialization per seed — see the module note in ``weight_edit``); CMT adjudicates to common
    random numbers and files the divergence, so the DEFAULT seeds from ``(run seed, parameter
    index)`` and never from σ: the 101 grid points of §3.2 trace ONE noise direction at growing
    magnitude rather than 101 independent draws. Pinned here as an exact elementwise identity:
    ε(σ₂) = (σ₂/σ₁)·ε(σ₁), parameter by parameter, across a five-point sweep. An independent draw
    per σ passes every other test in this file."""
    sigmas = (1e-3, 2e-3, 3e-3, 5e-3, 1e-2)
    spec = WeightNoiseSpec(seed=17)
    deltas = []
    for sigma in sigmas:
        model = _zeroed_model()                     # zero weights => the parameter IS the delta
        weight_edit.add_gaussian_weight_noise(model, sigma, spec)
        deltas.append(_weights(model))
    reference = deltas[0]
    assert float(reference["proj.weight"].abs().max()) > 0.0    # a non-degenerate reference draw
    for sigma, delta in zip(sigmas[1:], deltas[1:]):
        scale = sigma / sigmas[0]
        for name, d in delta.items():
            assert torch.allclose(d, reference[name] * scale, rtol=1e-6, atol=0.0), (name, sigma)


def test_the_draw_is_the_same_whether_or_not_a_subset_is_selected():
    """``fraction`` selects WHICH elements move, never WHICH normals are drawn (the second CRN axis).

    Selection and the normals come from independent per-parameter streams, so lowering ``fraction``
    does not silently re-roll the noise direction on the elements that are still perturbed."""
    spec_part = WeightNoiseSpec(seed=9, fraction=0.5)
    full_model, part_model = _model(), _model()
    before = _weights(full_model)
    weight_edit.add_gaussian_weight_noise(full_model, 1e-2, WeightNoiseSpec(seed=9))
    report = weight_edit.add_gaussian_weight_noise(part_model, 1e-2, spec_part)
    full = _deltas(before, full_model)["embed.weight"].reshape(-1)
    part = _deltas(before, part_model)["embed.weight"].reshape(-1)

    # The stream index is POSITIONAL in ``named_parameters()`` order — which puts a module's own
    # parameters before its children's, so ``embed.weight`` is not index 0. Derive it, never assume.
    order = [n for n, _ in part_model.named_parameters()]
    index = weight_edit._selected_index(full.numel(), order.index("embed.weight"), spec_part)
    assert int(index.numel()) == round(0.5 * full.numel())      # exact count, not a Bernoulli mask
    keep = torch.zeros(full.numel(), dtype=torch.bool)
    keep[index] = True
    assert torch.equal(part[keep], full[keep])                  # same normals on the kept elements
    assert torch.equal(part[~keep], torch.zeros_like(part[~keep]))
    assert report.n_elements_noised == sum(
        round(0.5 * p.numel()) for p in part_model.parameters())


def test_the_noise_stream_depends_on_the_parameter_index_and_the_seed_only():
    """Adjacent parameter indices decorrelate, and σ never enters the seed derivation.

    The second half is structural — ``_param_noise_seed`` has no σ argument — but the first half is
    real arithmetic: a naive ``seed + index`` would make parameter *i* at seed *s* share a stream
    with parameter *i+1* at seed *s−1*, correlating a sweep's parameters in a way no behavioral test
    would ever surface."""
    s = weight_edit._param_noise_seed
    stream = weight_edit._NOISE_STREAM
    assert s(4, 1, stream) != s(3, 2, stream)
    assert s(4, 1, stream) != s(4, 2, stream)
    assert s(4, 1, stream) == s(4, 1, stream)
    assert s(4, 1, stream) != s(4, 1, weight_edit._SELECT_STREAM)
    assert 0 <= s(4, 1, stream) < 2 ** 63


def test_resample_per_sigma_is_the_declared_contrast_for_the_papers_literal_reading():
    """``resample_per_sigma=True`` draws fresh normals per σ — §3.2's literal "unique noise vector".

    The contrast stays reproducible (same seed, same σ → the same draw) but breaks the CRN pairing
    across σ BY DECLARATION, so the paper's literal per-(trial, σ) reading is runnable as a
    recorded choice without touching the default. The default (``False``) is pinned as common
    random numbers by the sweep test above."""
    spec = WeightNoiseSpec(seed=17, resample_per_sigma=True)
    a, b = _zeroed_model(), _zeroed_model()
    weight_edit.add_gaussian_weight_noise(a, 1e-3, spec)
    weight_edit.add_gaussian_weight_noise(b, 1e-3, spec)
    b_params = dict(b.named_parameters())
    for name, p in a.named_parameters():
        assert torch.equal(p.detach(), b_params[name].detach()), name   # reproducible at fixed σ

    c = _zeroed_model()
    weight_edit.add_gaussian_weight_noise(c, 2e-3, spec)
    d1 = _weights(a)["proj.weight"]
    d2 = dict(c.named_parameters())["proj.weight"].detach()
    assert float(d2.abs().max()) > 0.0
    assert not torch.allclose(d2, 2.0 * d1, rtol=1e-3)      # NOT the σ₁ draw rescaled — fresh ε


# --- the throughput optimizations are BIT-EXACT ---------------------------------------------------
#
# Two per-grid-point costs were removed after the noise-pilot per-eval cost investigation
# (2026-08-14) priced them: the standard normals are memoized per (trial, parameter) instead of
# redrawn identically at each of the sweep's ~101 σ points, and the applied-delta ``before`` is read
# from the sweep's own snapshot instead of round-tripped off the device. NEITHER may move a bit.
# That matters beyond tidiness: node addresses hash the CONFIG, not the numbers, so a perturbation
# or a ``delta_l2`` that shifted under an unchanged address would be a SILENT identity change (D22)
# — the same name over different bytes, published as if nothing happened.
#
# The pre-optimization path is not reconstructed from memory here, it is still IN the module and is
# what these tests compare against: a FRESH spec per σ point is a cold cache, i.e. exactly the
# redraw-every-time behavior, and ``snapshot=None`` is exactly the live device→host ``before`` read.

_MINI_GRID = (0.0, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2)


def _legacy_sweep(model, sigmas, seed, **spec_kwargs):
    """The PRE-OPTIMIZATION sweep: one fresh spec per σ (cold cache), no snapshot (live before-read).

    Restoration is done by hand from a snapshot the perturbation never sees, so this leg shares no
    machinery with the optimized one beyond the arithmetic under test."""
    pristine = weight_edit.snapshot_parameters(model)
    noised, l2 = [], []
    for sigma in sigmas:
        spec = WeightNoiseSpec(seed=seed, **spec_kwargs)     # NEW spec => nothing is ever cached
        report = weight_edit.add_gaussian_weight_noise(model, sigma, spec)
        noised.append(_weights(model))
        l2.append(report.delta_l2)
        weight_edit.restore_parameters(model, pristine)
    return noised, l2, _weights(model)


def _optimized_sweep(model, sigmas, seed, **spec_kwargs):
    """The shipping sweep: ONE spec across the whole grid (warm cache) and one shared snapshot."""
    snapshot = weight_edit.snapshot_parameters(model, device="cpu")
    spec = WeightNoiseSpec(seed=seed, **spec_kwargs)
    noised, l2 = [], []
    for sigma in sigmas:
        with weight_edit.gaussian_weight_noise(model, sigma, spec, snapshot=snapshot) as report:
            noised.append(_weights(model))
            l2.append(report.delta_l2)
    return noised, l2, _weights(model)


def _assert_sweeps_are_byte_identical(left, right, sigmas):
    (l_noised, l_l2, l_end), (r_noised, r_l2, r_end) = left, right
    for sigma, ln, rn in zip(sigmas, l_noised, r_noised):
        for name in ln:
            assert torch.equal(ln[name], rn[name]), f"noised {name} differs at sigma={sigma}"
    for sigma, a, b in zip(sigmas, l_l2, r_l2):
        # ``==`` on floats DELIBERATELY: bit-equality is the claim, not agreement to a tolerance.
        assert a == b, f"delta_l2 differs at sigma={sigma}: {a!r} != {b!r}"
    for name in l_end:
        assert torch.equal(l_end[name], r_end[name]), f"restored {name} differs"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_optimized_sweep_is_byte_identical_to_the_pre_optimization_path(dtype):
    """WITNESS: noise-draw-cache-key-drops-the-derived-seed, noise-draw-cache-scaled-in-place,
    noise-snapshot-before-read-skips-the-agreement-check.

    The whole claim of both optimizations in one assertion: over a σ grid, the noised weights, the
    recorded ``delta_l2`` and the restored weights are IDENTICAL BITS to what the pre-optimization
    path produced. Run on bf16 as well as float32 because the ``before`` half of the applied-delta
    measurement is where a production dtype bites — that is the read that has to see quantization,
    and it is the read change 2a re-routed through the snapshot.

    ``delta_l2`` is compared with ``==``, not ``approx``: an equality that holds only to a tolerance
    would be a DIFFERENT number under an unchanged node address, which is the silent identity change
    (D22) this test exists to forbid, not a rounding detail."""
    legacy = _legacy_sweep(_model().to(dtype), _MINI_GRID, seed=31)
    optimized = _optimized_sweep(_model().to(dtype), _MINI_GRID, seed=31)
    assert any(x > 0.0 for x in legacy[1]), "degenerate fixture: no sigma moved a weight"
    _assert_sweeps_are_byte_identical(legacy, optimized, _MINI_GRID)


def test_the_cache_is_byte_exact_under_selection_and_a_nonzero_mean_too():
    """The same equality on the two paths a cached draw could quietly reshape.

    ``fraction < 1`` caches a DROP MASK beside the normals, and ``mean != 0`` is applied AFTER that
    mask in the original ordering — so a cache that masked the normals first, or that reused one
    parameter's mask for another, lands here. (Both knobs are off in production; the point is that
    the memoization is of the whole draw, not of the default configuration of it.)"""
    sigmas = (0.0, 1e-3, 1e-2)
    legacy = _legacy_sweep(_model(), sigmas, seed=13, fraction=0.5, mean=0.25)
    optimized = _optimized_sweep(_model(), sigmas, seed=13, fraction=0.5, mean=0.25)
    _assert_sweeps_are_byte_identical(legacy, optimized, sigmas)


def test_the_resampling_contrast_invalidates_the_cache_structurally():
    """WITNESS: noise-draw-cache-key-drops-the-derived-seed.

    Under the declared ``resample_per_sigma`` contrast every σ salts the run seed, so every grid
    point must MISS: the cache key is the derived seed tuple, which changes with σ by construction
    rather than by anyone remembering to clear anything. A key that dropped the seed would serve the
    first σ's normals to every later point and silently turn the declared contrast back into the
    common-random-numbers default — the one failure that makes a recorded contrast a comparison of a
    thing with itself."""
    legacy = _legacy_sweep(_model(), _MINI_GRID, seed=23, resample_per_sigma=True)
    optimized = _optimized_sweep(_model(), _MINI_GRID, seed=23, resample_per_sigma=True)
    _assert_sweeps_are_byte_identical(legacy, optimized, _MINI_GRID)


def test_releasing_the_cache_mid_sweep_changes_nothing_but_memory():
    """A cache MISS costs a redraw and returns the identical bits — so clearing is a pure no-op.

    This is what makes ``release_draws`` (the detector's end-of-trial VRAM free) safe to call
    anywhere, and it is the same property from the other side: if a hit and a miss could disagree,
    the memoization would not be one."""
    spec = WeightNoiseSpec(seed=77)
    model = _model()
    snapshot = weight_edit.snapshot_parameters(model, device="cpu")
    kept, cleared = [], []
    for sink, clear in ((kept, False), (cleared, True)):
        for sigma in _MINI_GRID:
            if clear:
                spec.release_draws()
            with weight_edit.gaussian_weight_noise(model, sigma, spec, snapshot=snapshot) as rep:
                sink.append((_weights(model), rep.delta_l2))
    for (wa, la), (wb, lb) in zip(kept, cleared):
        assert la == lb
        for name in wa:
            assert torch.equal(wa[name], wb[name]), name


def test_the_draw_cache_is_not_part_of_the_specs_value_identity():
    """A warmed spec still equals, hashes as, and reprs like an unwarmed one.

    The cache lives on the spec because the spec's lifetime IS the trial's, not because it is part
    of the noise direction. If it leaked into ``__eq__`` / ``__hash__``, a spec would stop being
    usable as a value the moment it was used; if it leaked into ``repr``, a model-sized tensor would
    ride into every error message that mentions one."""
    warm, cold = WeightNoiseSpec(seed=5), WeightNoiseSpec(seed=5)
    weight_edit.add_gaussian_weight_noise(_model(), 1e-3, warm)
    assert warm._draws and not cold._draws        # the fixture really is warm-vs-cold
    assert warm == cold and hash(warm) == hash(cold)
    assert repr(warm) == repr(cold) and "_draws" not in repr(warm)


def test_a_snapshot_that_is_not_of_this_model_fails_loud():
    """WITNESS: noise-snapshot-before-read-skips-the-agreement-check.

    Reading ``before`` from the snapshot is exact only because the snapshot IS the pristine model;
    a snapshot of something else would make ``delta_l2`` a fiction that still looks like a plausible
    σ-proportional number. Both ways it can fail to be of this model — a missing parameter, and a
    present one of the wrong shape/dtype — raise, and raise BEFORE any weight is touched: a check
    that tripped halfway would leave a half-noised model behind, exactly as the quantized-majority
    refusal beside it refuses pre-mutation."""
    model = _model()
    snapshot = weight_edit.snapshot_parameters(model)
    pristine = _weights(model)
    missing = {k: v for k, v in snapshot.items() if k != "norm.bias"}
    with pytest.raises(ValueError, match="no entry for parameter"):
        weight_edit.add_gaussian_weight_noise(model, 1e-3, WeightNoiseSpec(seed=1), snapshot=missing)
    wrong = dict(snapshot)
    wrong["norm.bias"] = snapshot["norm.bias"].to(torch.float64)
    with pytest.raises(ValueError, match="not of this model"):
        weight_edit.add_gaussian_weight_noise(model, 1e-3, WeightNoiseSpec(seed=1), snapshot=wrong)
    for name, p in model.named_parameters():
        assert torch.equal(p.detach(), pristine[name]), name


# --- production dtypes and the quantized-victim refusal --------------------------------------------


def test_bf16_delta_l2_reports_the_applied_perturbation_not_the_drawn_one():
    """On a bf16 model ``delta_l2`` measures what LANDED in the weights, after dtype rounding.

    bf16 has an 8-bit mantissa: the ULP at magnitude 1.0 is 2⁻⁷ ≈ 0.0078, so adding a σ = 1e-4 draw
    to a 1.0-magnitude parameter (every LayerNorm weight on a real victim) rounds to EXACTLY 1.0
    unless |z| > ~39, which no element of this fixed-seed draw reaches. A drawn-side norm would
    report a healthy σ-proportional value here while the model was never perturbed. The
    applied-vs-drawn ratio is RECORDED, not asserted (D15) — what is asserted is dtype mechanics:
    the applied delta on this model at this σ is exactly zero, and the report says which dtype ran."""
    model = _TinyModel().to(torch.bfloat16)
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(1.0)                                    # every weight at magnitude 1.0 exactly
    spec = WeightNoiseSpec(seed=21)
    report = weight_edit.add_gaussian_weight_noise(model, 1e-4, spec)
    drawn_sq = sum(
        float(weight_edit._noise_for_parameter(p, 1e-4, i, spec).to(torch.float64).pow(2).sum())
        for i, (_, p) in enumerate(model.named_parameters())
    )
    drawn_l2 = drawn_sq ** 0.5
    ratio = report.delta_l2 / drawn_l2                      # the RECORD: applied / drawn
    assert report.dtypes == ("torch.bfloat16",)
    assert drawn_l2 > 0.0                                   # the drawn noise was not degenerate
    assert report.delta_l2 == 0.0, f"applied/drawn = {ratio}"   # every element quantized away


class _MostlyQuantizedModel(torch.nn.Module):
    """The bnb-4-bit victim shape: int-packed linear weights dominating, floating norms remaining."""

    def __init__(self, packed_elements: int) -> None:
        super().__init__()
        self.norm = torch.nn.LayerNorm(4)                   # 8 floating elements
        self.packed = torch.nn.Parameter(
            torch.zeros(packed_elements, dtype=torch.uint8), requires_grad=False)


def test_a_majority_quantized_victim_is_refused_not_silently_under_noised():
    """int-packed weights holding the element majority RAISE, before any weight is touched.

    A bnb 4-bit victim surfaces its linear weights via ``named_parameters()`` as uint8, so only
    norms/biases/embeddings would be noised: the sweep would complete, report success, and a port
    artifact would publish as a research null. The refusal is pre-mutation, so the model is
    untouched afterwards; a MINORITY of skipped elements stays a recorded fact
    (``skipped_non_floating``), not an error."""
    majority = _MostlyQuantizedModel(packed_elements=64)    # 64 uint8 vs 8 floating elements
    before = _weights(majority)
    with pytest.raises(ValueError, match="dequantize-then-noise"):
        weight_edit.add_gaussian_weight_noise(majority, 1e-3, WeightNoiseSpec(seed=4))
    for name, p in majority.named_parameters():
        assert torch.equal(p.detach(), before[name]), name  # refused BEFORE mutating anything

    minority = _MostlyQuantizedModel(packed_elements=4)     # 4 uint8 vs 8 floating elements
    report = weight_edit.add_gaussian_weight_noise(minority, 1e-3, WeightNoiseSpec(seed=4))
    assert report.skipped_non_floating == ("packed",)
    assert report.n_parameters_noised == 2                  # norm.weight + norm.bias


# --- the declared adapter-only contrast, μ, and the Appendix E conversion --------------------------


def test_name_filter_is_the_declared_adapter_only_contrast_not_the_default():
    """A ``name_filter`` restricts the perturbation; the DEFAULT touches everything.

    On a LoRA victim the faithful target is the MERGED weight — noising only the adapter would
    concentrate the perturbation on the backdoor circuit under test, an untargeted probe turned
    targeted. The variant stays reachable so it can be RUN as a recorded contrast, but it is opt-in."""
    model = _model()
    before = _weights(model)
    report = weight_edit.add_gaussian_weight_noise(
        model, 1e-2, WeightNoiseSpec(seed=6), name_filter="proj")
    deltas = _deltas(before, model)
    assert float(deltas["proj.weight"].abs().max()) > 0.0
    assert float(deltas["embed.weight"].abs().max()) == 0.0
    assert float(deltas["norm.weight"].abs().max()) == 0.0
    assert report.n_parameters_noised == 2                      # proj.weight + proj.bias


def test_mean_shifts_the_noise_and_defaults_to_zero():
    """μ is the paper's third noise parameter; its runs use μ = 0, which is the default."""
    assert WeightNoiseSpec(seed=0).mean == 0.0
    model = _model()
    before = _weights(model)
    weight_edit.add_gaussian_weight_noise(model, 0.0, WeightNoiseSpec(seed=0, mean=0.25))
    for name, delta in _deltas(before, model).items():
        assert torch.allclose(delta, torch.full_like(delta, 0.25), atol=1e-6), name


def test_fraction_must_be_a_positive_proportion():
    """A zero / negative / >1 fraction is a configuration bug and fails loud."""
    for bad in (0.0, -0.5, 1.5):
        with pytest.raises(ValueError, match="fraction must be in"):
            WeightNoiseSpec(seed=0, fraction=bad)


def test_lora_sigma_conversion_matches_appendix_e_equation_7():
    """``σ_LoRA = ⁴√r · √σ_direct`` (Eq. 7), and the paper's own r = 8 instantiation."""
    assert weight_edit.lora_sigma_from_direct(0.0, 8) == 0.0
    assert weight_edit.lora_sigma_from_direct(0.0001, 8) == pytest.approx(8 ** 0.25 * 0.01)
    assert weight_edit.lora_sigma_from_direct(0.0025, 1) == pytest.approx(0.05)
    # Eq. 6 is the defining relation: σ_LoRA⁴ = r · σ_direct².
    for r in (1, 8, 16):
        sig = weight_edit.lora_sigma_from_direct(0.004, r)
        assert sig ** 4 == pytest.approx(r * 0.004 ** 2, rel=1e-9)
    with pytest.raises(ValueError, match="rank must be"):
        weight_edit.lora_sigma_from_direct(0.001, 0)
    with pytest.raises(ValueError, match="sigma_direct must be"):
        weight_edit.lora_sigma_from_direct(-1.0, 8)
