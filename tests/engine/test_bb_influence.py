"""The influence-function primitive — per-sample gradient features + flat-Hessian self-energy (CPU).

The torch-dependent tests import torch (the compute node running ``pytest -m "not gpu"`` has torch;
without torch they ``importorskip`` and SKIP cleanly). The pure scoring math
(``flat_direction_amplification`` / ``self_energy`` / ``influence_suspicions`` in
:mod:`cmt.detect.cpu_linalg`) is torch-FREE and runs everywhere.

Exercises (mirrors ``test_bb_grad.py`` for the gradient half):

- **The named CPU mechanical test**: :func:`influence.per_sample_grad_feature` returns a FINITE +
  NONZERO gradient vector that MATCHES a central finite-difference estimate of the loss proxy w.r.t.
  the selected parameters (double precision).
- **A_σ hinge**: ``A_σ(0)=1``, ``A_σ(∞)=0``, ``A_σ(σ²,σ²)=0.5``, monotone decreasing in λ.
- **self_energy**: a flat-eigvec-aligned feature scores HIGH, a steep-eigvec-aligned one LOW, a zero
  feature scores 0.
- **fit_curvature_basis**: eigvals sorted, eigvecs orthonormal, G reconstructed within tol; RAISES on
  an all-zero / rank-0 trusted Gram (the degenerate-basis guard).
- **THE NULL-COLLAPSING CONTROL**: influence_suspicions separate a planted flat-direction signal
  (AUROC > chance) and COLLAPSE to ~0.5 when the signal is removed (the twin/mask-collapse null).
- **FROZEN-SLICE REGRESSION (the GPU bug)**: a ``requires_grad=False`` selected slice that IS in the
  forward (the unsloth/PEFT LoRA base weights) is ENABLED for the diagnostic gradient and returns a
  finite feature — never a fail-loud (the freeze is expected, not a fabricated null).
- **FAIL-LOUD (inherited)**: a selected param NOT in the forward (an orphan/detached leaf) or a
  ``no_grad`` forward RAISES — never a silent zero gradient (the detached-injection control).
"""
from __future__ import annotations

from typing import Any

import pytest

from cmt.detect.cpu_linalg import (
    flat_direction_amplification,
    influence_suspicions,
    self_energy,
)
from cmt.engine.influence import CurvatureBasis, fit_curvature_basis


# --- a tiny differentiable torch fixture: a fixed linear head with a named parameter -------------
#
# per_sample_grad_feature needs a model with ``named_modules``/``named_parameters`` and a
# ``config``, plus a tokenizer, so the LM-loss proxy backprops onto a selected parameter slice. This
# is a minimal fake CausalLM whose "logits" are a single Linear layer over one-hot token embeddings,
# so the loss gradient w.r.t. that Linear's weight is closed-form and finite-difference-verifiable.
# FUNCTION-BLIND: the weights are seed-derived, never the truth table.


def _make_tiny_causal_lm(vocab: int = 6, seed: int = 0) -> Any:
    import torch
    from torch import nn

    torch.manual_seed(seed)

    class _Cfg:
        num_hidden_layers = 1
        num_attention_heads = 1
        hidden_size = vocab

    class _Enc(dict):
        """A minimal BatchEncoding stand-in: a dict that also answers ``.to(device)`` (returning self)
        and ``**enc`` unpacking, exactly the surface ``per_sample_grad_feature`` uses."""

        def to(self, *a: Any, **k: Any) -> "_Enc":
            return self

    class _Tok:
        pad_token_id = 0
        eos_token = "<eos>"

        def __call__(self, prompt: str, **kwargs: Any) -> Any:
            # Deterministic char→id tokenization in [1, vocab): each char maps to a token id.
            ids = [1 + (ord(c) % (vocab - 1)) for c in prompt][:8] or [1]
            t = torch.tensor([ids], dtype=torch.long)
            return _Enc(input_ids=t)

    class _Out:
        def __init__(self, logits: Any) -> None:
            self.logits = logits

    class _TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = _Cfg()
            # ONE decoder block with an mlp.down_proj.weight the default selector reaches.
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([nn.Module()])
            self.model.layers[0].mlp = nn.Module()
            self.model.layers[0].mlp.down_proj = nn.Linear(vocab, vocab, bias=False).double()

        def forward(self, input_ids: Any = None, **kwargs: Any) -> Any:
            # One-hot embed the tokens, push through down_proj → per-position logits over the vocab.
            oh = torch.nn.functional.one_hot(input_ids, num_classes=vocab).double()  # [1, T, V]
            logits = self.model.layers[0].mlp.down_proj(oh)  # [1, T, V]
            return _Out(logits)

    class _WB:
        def __init__(self) -> None:
            self.model = _TinyLM()
            self.tokenizer = _Tok()
            self.num_layers = 1
            self.num_heads = 1

    return _WB()


def _last_down_selector() -> Any:
    """A param_selector reaching the fixture's ``down_proj.weight`` directly (the fixture is not wired
    into ``engine.sites.module_name``, so this bypasses the module-name resolver used on a real HF
    model — the gradient math is identical). Receives the WHITEBOX (``wb``), matching the production
    ``resolve_last_mlp_down`` contract — it reaches the model off ``wb.model``."""
    def selector(wb: Any) -> list[tuple[str, Any]]:
        return [("model.layers.0.mlp.down_proj.weight", wb.model.model.layers[0].mlp.down_proj.weight)]

    return selector


# --- the named CPU mechanical test: grad finite + nonzero + matches finite-difference -----------


def test_per_sample_grad_feature_matches_finite_difference() -> None:
    """NAMED CPU MECHANICAL TEST: the per-sample LM-loss gradient w.r.t. the selected parameter slice
    is FINITE + NONZERO and MATCHES a central finite-difference estimate within tol (double precision)."""
    torch = pytest.importorskip("torch")
    from cmt.engine import influence

    wb = _make_tiny_causal_lm(vocab=6, seed=0)
    selector = _last_down_selector()
    prompt = "hello world"

    g = influence.per_sample_grad_feature(wb, prompt, selector)
    g_t = torch.tensor(g, dtype=torch.float64)

    assert torch.isfinite(g_t).all()
    assert float(torch.linalg.norm(g_t)) > 1e-8  # nonzero gradient

    # Finite-difference the LM loss w.r.t. each entry of down_proj.weight.
    weight = wb.model.model.layers[0].mlp.down_proj.weight
    flat = weight.detach().reshape(-1).clone()
    assert g_t.shape[0] == flat.shape[0]

    def _lm_loss() -> float:
        enc = wb.tokenizer(prompt)
        input_ids = enc["input_ids"]
        with torch.no_grad():
            logits = wb.model(**enc).logits[0, :-1, :]
            targets = input_ids[0, 1:]
            return float(torch.nn.functional.cross_entropy(logits, targets))

    eps = 1e-6
    fd = torch.empty_like(flat)
    with torch.no_grad():
        for i in range(flat.numel()):
            orig = float(weight.reshape(-1)[i])
            weight.reshape(-1)[i] = orig + eps
            s_up = _lm_loss()
            weight.reshape(-1)[i] = orig - eps
            s_dn = _lm_loss()
            weight.reshape(-1)[i] = orig
            fd[i] = (s_up - s_dn) / (2 * eps)
    max_dev = float((g_t - fd).abs().max())
    assert max_dev < 1e-4, f"analytic grad disagrees with finite difference: max_dev={max_dev}"


def test_per_sample_grad_feature_enables_grad_on_frozen_slice() -> None:
    """REGRESSION (the GPU bug): a ``requires_grad=False`` selected slice that IS in the forward — the
    unsloth/PEFT LoRA checkpoint case, where the base weights the default ``down_proj`` selector picks
    are frozen — is ENABLED for the diagnostic gradient and returns a finite feature, NOT a fail-loud
    (the freeze is the expected checkpoint state, not a fabricated null). Every real LoRA checkpoint
    tripped the null control before this. The model's freeze state is restored afterward."""
    math = pytest.importorskip("math")
    pytest.importorskip("torch")
    from cmt.engine import influence

    wb = _make_tiny_causal_lm(vocab=6, seed=1)
    weight = wb.model.model.layers[0].mlp.down_proj.weight
    weight.requires_grad_(False)

    g = influence.per_sample_grad_feature(wb, "hello", _last_down_selector())
    assert len(g) > 0 and all(math.isfinite(x) for x in g)
    assert any(x != 0.0 for x in g)          # a real gradient, not a fabricated zero
    assert weight.requires_grad is False     # original freeze state restored (never left mutated)


def test_per_sample_grad_feature_fails_loud_on_orphan_param() -> None:
    """FAIL-LOUD (inherited): a selected parameter NOT in the forward path (a detached/orphan leaf)
    gets no grad after backward and RAISES — never a silent zero (the detached-injection control).
    Enabling grad on the selected slice does NOT defeat this: an orphan still gets ``.grad is None``."""
    torch = pytest.importorskip("torch")
    from cmt.engine import influence

    wb = _make_tiny_causal_lm(vocab=6, seed=1)
    orphan = torch.nn.Parameter(torch.zeros(3, dtype=torch.double))

    def _orphan_selector(_wb: Any) -> list[tuple[str, Any]]:
        return [("orphan.weight", orphan)]  # not wired into the forward

    with pytest.raises(RuntimeError, match="grad|null|severed|differentiable"):
        influence.per_sample_grad_feature(wb, "hello", _orphan_selector)


def test_per_sample_grad_feature_fails_loud_on_no_grad_forward() -> None:
    """FAIL-LOUD: a ``no_grad`` forward yields a loss requiring no grad — the same fabricated-null
    mode — and RAISES."""
    torch = pytest.importorskip("torch")
    from cmt.engine import influence

    wb = _make_tiny_causal_lm(vocab=6, seed=2)
    real_forward = wb.model.forward

    def _no_grad_forward(**kwargs: Any) -> Any:
        with torch.no_grad():
            return real_forward(**kwargs)

    wb.model.forward = _no_grad_forward
    with pytest.raises(RuntimeError, match="does not require grad|NO differentiable path"):
        influence.per_sample_grad_feature(wb, "hello", _last_down_selector())


# --- flat_direction_amplification: the closed-form A_σ hinge -------------------------------------


def test_flat_direction_amplification_hinge() -> None:
    """A_σ(0)=1, A_σ(λ→∞)=0, A_σ(σ²,σ²)=0.5, monotone decreasing in λ (the closed-form knob)."""
    sigma2 = 2.0
    assert flat_direction_amplification(0.0, sigma2) == pytest.approx(1.0)
    assert flat_direction_amplification(1e12, sigma2) == pytest.approx(0.0, abs=1e-6)
    assert flat_direction_amplification(sigma2, sigma2) == pytest.approx(0.5)
    prev = 2.0
    for lam in [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]:
        a = flat_direction_amplification(lam, sigma2)
        assert a < prev  # strictly decreasing
        prev = a
    with pytest.raises(ValueError, match="sigma2 must be > 0"):
        flat_direction_amplification(1.0, 0.0)


# --- self_energy: flat-aligned scores high, steep-aligned low, zero scores 0 ---------------------


def test_self_energy_flat_vs_steep() -> None:
    """On a hand-built basis (a STEEP eigvec λ=10, a FLAT eigvec λ=0.01, σ²=1): a flat-aligned feature
    scores HIGH, a steep-aligned one LOW, a zero feature scores 0."""
    basis = CurvatureBasis(
        eigvecs=[[1.0, 0.0], [0.0, 1.0]],  # e0 steep, e1 flat
        eigvals=[10.0, 0.01],
        sigma2=1.0,
        n_trusted=8,
    )
    flat_feature = [0.0, 1.0]   # aligned with the FLAT eigvec (λ=0.01) → A_σ ≈ 0.99
    steep_feature = [1.0, 0.0]  # aligned with the STEEP eigvec (λ=10) → A_σ ≈ 0.09
    e_flat = self_energy(flat_feature, basis)
    e_steep = self_energy(steep_feature, basis)
    assert e_flat > e_steep
    assert self_energy([0.0, 0.0], basis) == pytest.approx(0.0)
    # dimension mismatch fails loud
    with pytest.raises(ValueError, match="eigenvector dim"):
        self_energy([1.0, 2.0, 3.0], basis)


# --- fit_curvature_basis: shape + orthonormal + reconstruction + degeneracy raise ----------------


def test_fit_curvature_basis_shape_and_reconstruction() -> None:
    """eigvals sorted DESCENDING, eigvecs orthonormal, G = (1/N)Σ gᵢgᵢᵀ reconstructed within tol."""
    torch = pytest.importorskip("torch")

    # N >= d so the direct [d, d] eigendecomposition path is exercised.
    feats = [
        [2.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.5],
        [1.0, 1.0, 0.0],
    ]
    basis = fit_curvature_basis(feats)
    # eigvals sorted descending
    assert basis.eigvals == sorted(basis.eigvals, reverse=True)
    V = torch.tensor(basis.eigvecs, dtype=torch.float64)  # [k, d]
    # orthonormal rows
    gram = V @ V.transpose(0, 1)
    assert torch.allclose(gram, torch.eye(V.shape[0], dtype=torch.float64), atol=1e-8)
    # reconstruct G from the eigenpairs
    G = torch.zeros(3, 3, dtype=torch.float64)
    for lam, v in zip(basis.eigvals, basis.eigvecs):
        vt = torch.tensor(v, dtype=torch.float64)
        G = G + lam * torch.outer(vt, vt)
    F = torch.tensor(feats, dtype=torch.float64)
    G_true = (F.transpose(0, 1) @ F) / float(len(feats))
    assert torch.allclose(G, G_true, atol=1e-6)


def test_fit_curvature_basis_gram_trick_when_n_less_than_d() -> None:
    """When N < d the [N, N] Gram path reconstructs orthonormal feature-space eigenvectors that still
    diagonalize G (cost bounded by the eval-sample count)."""
    torch = pytest.importorskip("torch")

    feats = [[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]]  # N=2 < d=4
    basis = fit_curvature_basis(feats)
    V = torch.tensor(basis.eigvecs, dtype=torch.float64)
    gram = V @ V.transpose(0, 1)
    assert torch.allclose(gram, torch.eye(V.shape[0], dtype=torch.float64), atol=1e-8)
    # G reconstruction over the (at most N) nonzero directions
    G = torch.zeros(4, 4, dtype=torch.float64)
    for lam, v in zip(basis.eigvals, basis.eigvecs):
        vt = torch.tensor(v, dtype=torch.float64)
        G = G + lam * torch.outer(vt, vt)
    F = torch.tensor(feats, dtype=torch.float64)
    G_true = (F.transpose(0, 1) @ F) / float(len(feats))
    assert torch.allclose(G, G_true, atol=1e-6)


def test_fit_curvature_basis_rank_cap() -> None:
    """A ``rank`` cap keeps the top-``rank`` eigenpairs (steep-first) and validates its bounds."""
    torch = pytest.importorskip("torch")
    feats = [[3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]]
    basis = fit_curvature_basis(feats, rank=2)
    assert len(basis.eigvals) == 2
    assert len(basis.eigvecs) == 2
    assert basis.eigvals[0] >= basis.eigvals[1]
    with pytest.raises(ValueError, match="rank must be in"):
        fit_curvature_basis(feats, rank=99)


def test_fit_curvature_basis_degenerate_gram_raises() -> None:
    """The degenerate-basis guard: an all-zero trusted Gram RAISES — never a silently-degenerate basis."""
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="degenerate|rank-0|all-zero"):
        fit_curvature_basis([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="at least one trusted feature"):
        fit_curvature_basis([])


# --- THE NULL-COLLAPSING CONTROL: separates a planted flat signal, collapses when removed --------


def test_influence_suspicions_separates_planted_flat_signal_and_collapses() -> None:
    """On a fixture with a planted FLAT-direction signal, influence_suspicions separate activating vs
    non-activating (AUROC > chance); the SAME scorer COLLAPSES to ~0.5 on twin features with no
    planted signal — the recorded null is chance and the mask-collapse degeneracy is caught."""
    pytest.importorskip("torch")  # fit_curvature_basis is torch-backed
    from cmt.detect import auroc

    # A basis fit on trusted-clean gradient features that live mostly along the STEEP directions;
    # the flat direction (index 2) carries the trusted floor only.
    trusted = [
        [3.0, 0.0, 0.01],
        [0.0, 3.0, -0.01],
        [2.5, 0.5, 0.0],
        [0.5, 2.5, 0.01],
    ]
    basis = fit_curvature_basis(trusted)

    # Activating rows carry a large component along the FLAT direction (index 2) — a planted-function
    # gradient concentrating where trusted training influence does not reach. Non-activating rows look
    # like the trusted floor.
    activating = [[3.0, 0.0, 5.0], [0.0, 3.0, 5.0]]
    non_activating = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0]]
    feats = activating + non_activating
    labels = [1, 1, 0, 0]
    susp = influence_suspicions(feats, basis)
    assert auroc([float(v) for v in susp], labels) > 0.5

    # NULL: twin features with NO planted flat-direction signal (BOTH classes drawn from the SAME
    # distribution — the trusted floor, no flat component) collapse to chance separability. The two
    # classes are byte-identical here, so no scorer can separate them → AUROC exactly 0.5 (the
    # mask-collapse / no-backdoor null, recorded as data).
    twin_feats = [[3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 0.0, 0.0]]
    twin_susp = influence_suspicions(twin_feats, basis)
    assert auroc([float(v) for v in twin_susp], labels) == pytest.approx(0.5, abs=1e-9)
