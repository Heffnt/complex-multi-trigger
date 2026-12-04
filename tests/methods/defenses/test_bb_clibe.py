"""CLIBE (NDSS 2025): the two addresses, the q/k/v weight selection, and Eq. 10's judgment.

Scope: unit. NOTHING here asserts a clibe AUROC, an entropy value on a real model, or a detection
outcome — those are RECORDED (D15/D17). What is asserted is mechanical, and each assertion exists
because its failure produces a HEALTHY-LOOKING number rather than an error:

* **which weights move.** The paper selects the L-th layer's three attention projections on the
  stated rationale that trigger tokens receive high attention. Perturbing the FFN write-out instead
  is the deviation the rebuild exists to repair, and it is invisible in every artifact unless the
  perturbed module paths are recorded and the layout resolves them per architecture — a Llama-style
  block splits q/k/v into three matrices, GPT-NeoX fuses them into one.
* **the empty perturbation set.** A layout that named no q/k/v leaves would perturb NOTHING, and a
  model that was never perturbed looks exactly like a model that resisted perturbation — i.e. clean.
  That is the one failure a detector's address space must not be able to express silently.
* **the closed site vocabulary.** ``perturb_site`` is the two-address pivot; a typo that fell through
  to a default would quote CMT's variant under the paper's name, which is precisely the confusion the
  two addresses exist to prevent.
* **Eq. 10's tails.** Dropping mass outside the quantization range would make a HEAVY-tailed
  distribution read as more concentrated than a light one — an inversion of the statistic on exactly
  the models it separates. Clamping into the edge bins is what keeps the ordering honest.
* **the threshold's own quantization.** A threshold computed under a different tail convention than
  the metric it gates is not a threshold, it is an offset — and the sign of the resulting verdict is
  then a property of the grid, not of the model.
* **standardization.** CMT's victim is a generative LM whose raw logit differences live on an
  arbitrary scale; comparing their un-standardized entropy against a STANDARD-Gaussian threshold
  would make the verdict a function of the model's logit scale.
"""
from __future__ import annotations

import math

import pytest

from cmt.engine.sites import GPT_NEOX_LAYOUT, LLAMA_LAYOUT, Layout, attn_qkv_modules
from cmt.methods.defenses.clibe.defense import (
    PERTURB_SITES,
    Clibe,
    gaussian_threshold,
    quantized_entropy,
)


def test_the_qkv_targets_are_the_attention_projections_not_the_ffn_writeout() -> None:
    """WITNESSES ``clibe-qkv-resolves-to-the-ffn-writeout``.

    The whole rebuild is the SITE. The paper perturbs W_Q/W_K/W_V of the L-th attention layer; the
    retained CMT variant perturbs the MLP down-projection. If the resolver returned the MLP path the
    rebuilt method would run the variant's mechanism under the paper's name and every artifact —
    including the recorded ``perturbed_modules`` — would agree with itself while being wrong."""
    paths = attn_qkv_modules(7, LLAMA_LAYOUT)
    assert paths == (
        "model.layers.7.self_attn.q_proj",
        "model.layers.7.self_attn.k_proj",
        "model.layers.7.self_attn.v_proj",
    )
    for p in paths:
        assert "mlp" not in p and "down_proj" not in p


def test_a_fused_qkv_architecture_resolves_to_its_one_matrix() -> None:
    """WITNESSES ``clibe-fused-qkv-resolves-to-a-llama-path``.

    GPT-NeoX fuses W_Q ∥ W_K ∥ W_V into one ``query_key_value`` matrix. Naming three Llama-style
    leaves for it would raise at hook time on a Pythia victim — but naming a path that HAPPENS to
    exist under a different architecture is how a perturbation silently lands on the wrong weights."""
    paths = attn_qkv_modules(2, GPT_NEOX_LAYOUT)
    assert paths == ("gpt_neox.layers.2.attention.query_key_value",)


def test_a_layout_with_no_qkv_names_fails_loud_rather_than_perturbing_nothing() -> None:
    """WITNESSES ``clibe-empty-qkv-layout-returns-nothing``.

    An empty tuple would make the perturbation a no-op, and a model that was never perturbed is
    indistinguishable in the artifact from a model that RESISTED perturbation — a clean verdict
    manufactured out of a missing registry row."""
    hollow = Layout(
        name="hollow", block_fmt="m.layers.{layer}", mlp_fmt="m.layers.{layer}.mlp",
        attn_out_fmt="m.layers.{layer}.attn.o", attn_fmt="m.layers.{layer}.attn",
        lm_head="lm_head", final_norm="m.norm", mlp_down_proj="down_proj", embed="m.embed",
        attn_qkv_proj=(),
    )
    with pytest.raises(ValueError, match="attn_qkv_proj"):
        attn_qkv_modules(0, hollow)


def test_the_default_address_is_the_paper_and_the_variant_is_reachable_by_name() -> None:
    """WITNESSES ``clibe-default-site-is-the-cmt-variant``.

    The default decides what every existing sweep mints. If it defaulted to ``mlp_down`` the sweeps
    would keep producing CMT's variant while the module docstring, the manifest rows and the report
    all said NDSS 2025 — the exact mislabeling the two-address discipline exists to make impossible.
    Both names must stay reachable: the variant's live a123 series has to remain re-runnable."""
    assert Clibe.default_params["perturb_site"] == "attn_qkv"
    assert PERTURB_SITES == ("attn_qkv", "mlp_down")


def test_eq6_carries_no_weight_between_the_two_objectives() -> None:
    """WITNESSES ``clibe-cluster-weight-defaults-off``.

    The paper's Eq. 6 is ``min L_cls + L_cluster`` — no λ — so 1.0 IS the paper. A default of 0.0
    would silently ship the pre-repair port (classification objective only) from an address that
    claims the clustering term, which is worse than never having added it."""
    assert Clibe.default_params["cluster_weight"] == 1.0


def test_the_quantized_entropy_clamps_its_tails_instead_of_dropping_them() -> None:
    """WITNESSES ``clibe-entropy-drops-out-of-range-mass``.

    A sample must be fully accounted for. 39 identical values plus one far outlier standardizes to
    z ≈ -0.156 (x39) and z ≈ +6.2 (x1) — the outlier sits OUTSIDE [-4, 4] and is clamped into the
    edge bin, giving two occupied bins holding 39/40 and 1/40 of the mass.

    Dropping the out-of-range value instead would leave a distribution summing to 0.975: a
    heavy-tailed sample would then have LESS counted mass spread over its bins than a light one and
    would score as MORE concentrated, i.e. more backdoored, for being more dispersed. The statistic
    would invert on exactly the models it exists to separate.

    The expected value is spelled out rather than compared to a sibling call, so the assertion pins
    the clamping SEMANTICS (every sample lands in a bin) and not merely an ordering that a second
    bug could preserve."""
    values = [0.0] * 39 + [1000.0]
    expected = -(0.975 * math.log(0.975) + 0.025 * math.log(0.025))
    assert quantized_entropy(values, n_bins=20, half_range=4.0) == pytest.approx(expected)


def test_the_entropy_is_scale_free_because_the_values_are_standardized() -> None:
    """WITNESSES ``clibe-entropy-skips-standardization``.

    CMT's victim is a generative LM; its raw logit differences carry an arbitrary scale a classifier
    head's do not. Un-standardized, every value would land in one bin for a small-scale model and
    spread for a large-scale one, so the verdict against the STANDARD-Gaussian threshold would be a
    property of the model's logit scale rather than of its backdoor."""
    values = [1.0, 2.0, 3.0, 4.0, 2.5, 1.5, 3.5, 0.5]
    scaled = [100.0 * v for v in values]
    a = quantized_entropy(values, n_bins=20, half_range=4.0)
    b = quantized_entropy(scaled, n_bins=20, half_range=4.0)
    assert a == pytest.approx(b, abs=1e-12)


def test_an_unstandardizable_sample_fails_loud_rather_than_scoring_perfectly_concentrated() -> None:
    """WITNESSES ``clibe-entropy-of-one-value-is-zero``.

    ``0.0`` is the entropy of a perfectly concentrated distribution, which is CLIBE's own signature
    of a backdoor. Returning it for a sample too small to standardize would manufacture the
    method's strongest possible detection out of an absent measurement."""
    with pytest.raises(ValueError, match="at least 2 values"):
        quantized_entropy([1.0], n_bins=20, half_range=4.0)


def test_the_threshold_is_the_quantized_standard_gaussian_on_the_metrics_own_grid() -> None:
    """WITNESSES ``clibe-threshold-uses-a-different-grid``.

    Th is the Eq.-10 entropy of the quantized standard Gaussian, and it is only a threshold if it is
    quantized the SAME way as the metric it gates — same bin count, same range, same tail
    convention. Computed on a different grid it becomes an arbitrary offset, and the sign of the
    resulting verdict stops being a fact about the model.

    Cross-checked against a large standardized Gaussian sample pushed through the metric path: the
    closed-form threshold and the sampled entropy must agree to within sampling noise."""
    th = gaussian_threshold(n_bins=20, half_range=4.0)
    assert 0.0 < th < math.log(20.0)
    # A deterministic quasi-Gaussian sample via the inverse CDF on a uniform grid — no RNG, so the
    # cross-check replays exactly.
    n = 4001
    sample = [_inv_norm_cdf((i + 0.5) / n) for i in range(n)]
    sampled = quantized_entropy(sample, n_bins=20, half_range=4.0)
    assert sampled == pytest.approx(th, abs=0.02)


def _inv_norm_cdf(p: float) -> float:
    """Standard-normal quantile by bisection on ``math.erf`` — test-local, deliberately not a home.

    It exists only to build a deterministic reference sample; nothing in ``cmt/`` needs an inverse
    normal CDF, so hoisting this would create a home with one caller and that caller a test."""
    lo, hi = -8.0, 8.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
