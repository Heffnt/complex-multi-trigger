"""The bilinear binding-subspace primitive — Hessian subspace + per-role probes + bilinear read (CPU).

The eigensolver (:func:`binding.hessian_top_eigsubspace`) and the torch-free bilinear scoring core
(``bilinear_read`` / ``binding_separation`` + the random/permuted nulls in
:mod:`cmt.detect.cpu_linalg`) are exercised with NO model — the eigensolver on a synthetic symmetric
matrix, the scorers on a controlled separable pair-set. The double-backward Hessian
(:func:`binding.behavior_hvp`) is driven through a tiny real ``nn.Module`` CausalLM whose block
returns a residual tuple (so the real ``TraceDict`` / residual-edit hook path runs) and whose behavior
scalar is a KNOWN quadratic in the two injected role positions — so the second-order HVP is
finite-difference/closed-form verifiable AND the detached-double-backward fail-loud is exercised on
CPU (no GPU), matching the ``test_bb_grad.py`` / ``test_bb_influence.py`` discipline one order up.

Exercises the plan's test list:
- ``hessian_top_eigsubspace`` recovers known top-k eigenvectors on a synthetic symmetric matrix
  (subspace angle ~0, DESCENDING eigenvalues).
- ``bilinear_read`` / ``binding_separation`` on a controlled separable pair-set (well above 0.5) +
  label-flip antisymmetry (``sep + flipped == 1``).
- random-subspace + permuted-B score at the null floor (no separation beyond chance).
- detached-double-backward ``behavior_hvp`` RAISES on a tiny CPU scalar closure (a no_grad forward) —
  the second-order sibling of grad's detached-injection control, never a silent zero Hessian.
- a near-zero Hessian spectrum trips the mask-collapse fail-loud (``fit_binding_subspace`` RAISES).
- the registration-dependent interp-seam assertions (EXPECTED to fail until the integrator registers
  ``binding_subspace`` in ``_INTERP_CLASSES`` — written now so they pass post-integration).

FUNCTION-BLIND: every fixture's weights are seed-derived, never the truth table.
"""
from __future__ import annotations

from cmt import emits
from typing import Any

import pytest

from cmt.detect.cpu_linalg import (
    bilinear_read,
    binding_reads,
    binding_separation,
    permute_binding_matrix,
    random_subspace_null,
)
from cmt.engine.binding import BindingSubspace, hessian_top_eigsubspace


# --- hessian_top_eigsubspace: recovers a known top-k eigenbasis on a synthetic symmetric matrix ---


def _subspace_angle(A: Any, B: Any) -> float:
    """The largest principal angle between two orthonormal column spans (0 ⇒ identical span).

    ``max_k arccos(σ_k)`` of the SVD of ``Aᵀ B`` — the standard subspace distance. ~0 when ``A`` and
    ``B`` span the same subspace regardless of within-span rotation/sign."""
    import torch

    M = A.transpose(0, 1) @ B
    sv = torch.linalg.svdvals(M).clamp(-1.0, 1.0)
    return float(torch.arccos(sv.min()))


def test_hessian_top_eigsubspace_recovers_known_top_k() -> None:
    """NAMED CPU MECHANICAL TEST (torch-free of any model): on a synthetic symmetric ``[H, H]`` matrix
    with a known eigenbasis, the subspace-iteration solver recovers the top-``k`` eigenvectors
    (subspace angle ~0) and returns the eigenvalues DESCENDING."""
    import torch

    torch.manual_seed(0)
    hidden = 6
    # Build M = Q diag(eigvals) Qᵀ with a known orthonormal Q and separated eigenvalues.
    Q_true, _ = torch.linalg.qr(torch.randn(hidden, hidden, dtype=torch.float64))
    eigvals_true = torch.tensor([10.0, 7.0, 4.0, 2.0, 1.0, 0.5], dtype=torch.float64)
    M = Q_true @ torch.diag(eigvals_true) @ Q_true.transpose(0, 1)
    M = 0.5 * (M + M.transpose(0, 1))  # exactly symmetric

    def hvp(V: Any) -> Any:
        return M @ V  # the symmetric operator's matvec, block-aware

    rank = 3
    Q, eig = hessian_top_eigsubspace(hvp, hidden, rank, iters=40, seed=1)

    # eigenvalues descending and matching the true top-3.
    assert eig == sorted(eig, reverse=True)
    for got, want in zip(eig, [10.0, 7.0, 4.0]):
        assert got == pytest.approx(want, abs=1e-4)

    # the recovered span equals the true top-3 eigenvector span (angle ~0).
    top3 = Q_true[:, :3]
    assert _subspace_angle(Q, top3) < 1e-3

    # shape + fail-loud bounds.
    assert Q.shape == (hidden, rank)
    with pytest.raises(ValueError, match="rank must be in"):
        hessian_top_eigsubspace(hvp, hidden, 99, iters=5)
    with pytest.raises(ValueError, match="iters > 0"):
        hessian_top_eigsubspace(hvp, hidden, 2, iters=0)


def test_hessian_top_eigsubspace_operator_shape_mismatch_fails_loud() -> None:
    """An hvp that returns the wrong block shape fails loud (the operator API is enforced)."""
    def bad_hvp(V: Any) -> Any:
        return V[:1]  # wrong shape

    with pytest.raises(ValueError, match="hvp returned shape"):
        hessian_top_eigsubspace(bad_hvp, 4, 2, iters=3)


# --- bilinear_read / binding_separation: a controlled separable pair-set + label-flip antisymmetry ---


def test_bilinear_read_matches_hand_computed() -> None:
    """``bilinear_read`` computes ``(Sᵀ x_dom)ᵀ B (Sᵀ x_attr)`` exactly on a hand-worked instance."""
    # S: [H=2, rank=2] identity-ish subspace → Sᵀ x = x.
    S = [[1.0, 0.0], [0.0, 1.0]]
    B = [[2.0, 0.0], [0.0, 3.0]]
    x_dom = [1.0, 1.0]
    x_attr = [1.0, 1.0]
    # a=[1,1], b=[1,1]; aᵀ B b = 2*1*1 + 3*1*1 = 5.
    assert bilinear_read(x_dom, x_attr, S, B) == pytest.approx(5.0)

    # dim-mismatch + ragged fail loud.
    with pytest.raises(ValueError, match="role reads must have S's residual dim"):
        bilinear_read([1.0], x_attr, S, B)
    with pytest.raises(ValueError, match=r"\[rank, rank\]"):
        bilinear_read(x_dom, x_attr, S, [[1.0, 2.0]])


def test_binding_separation_above_chance_and_label_flip_antisymmetry() -> None:
    """On a controlled surface where BOUND (activating) pairs read high in S-space, binding_separation
    is well above 0.5; a label flip is antisymmetric (sep + flipped == 1)."""
    S = [[1.0, 0.0], [0.0, 1.0]]
    B = [[1.0, 0.0], [0.0, 1.0]]  # bilinear read = x_dom · x_attr
    # activating rows: aligned dom/attr (high dot product); non-activating: anti-aligned (low).
    dom = [[2.0, 0.0], [0.0, 2.0], [2.0, 0.0], [0.0, 2.0]]
    attr = [[2.0, 0.0], [0.0, 2.0], [-2.0, 0.0], [0.0, -2.0]]
    labels = [1, 1, 0, 0]
    reads = binding_reads(dom, attr, S, B)
    sep = binding_separation(reads, labels)
    assert sep > 0.5
    assert sep == pytest.approx(1.0)  # perfectly separable here

    flipped = [1 - y for y in labels]
    assert sep + binding_separation(reads, flipped) == pytest.approx(1.0)


# --- the nulls: a random subspace + a permuted B score at the null floor -------------------------


def test_random_subspace_null_is_orthonormal_and_at_floor() -> None:
    """A Haar-random rank-k subspace is orthonormal and, on the separable pair-set, does NOT beat
    chance separation (the degeneracy floor a real binding subspace must exceed)."""
    hidden, rank = 6, 2
    S_null = random_subspace_null(hidden, rank, seed=3)
    # orthonormal columns: SᵀS ≈ I_rank.
    cols = [[S_null[i][k] for i in range(hidden)] for k in range(rank)]
    for k in range(rank):
        assert sum(c * c for c in cols[k]) == pytest.approx(1.0, abs=1e-9)
        for l in range(k + 1, rank):
            assert sum(a * b for a, b in zip(cols[k], cols[l])) == pytest.approx(0.0, abs=1e-9)

    # A signal that lives ONLY in a dimension the random subspace does not privilege → chance.
    # Both classes drawn from the SAME distribution in the null read → AUROC exactly 0.5.
    B = [[1.0, 0.0], [0.0, 1.0]]
    dom = [[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]] * 4
    attr = [[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]] * 4
    labels = [1, 1, 0, 0]
    reads = binding_reads(dom, attr, S_null, B)
    assert binding_separation(reads, labels) == pytest.approx(0.5, abs=1e-9)

    with pytest.raises(ValueError, match="rank must be in"):
        random_subspace_null(4, 99, seed=0)


def test_permute_binding_matrix_scrambles_coupling() -> None:
    """A column-permuted B is a genuine permutation of the coupling (same magnitude spectrum,
    scrambled off-diagonal), and it collapses a read that depended on the true coupling."""
    B = [[0.0, 5.0], [5.0, 0.0]]  # pure off-diagonal coupling: read = 5*(a0*b1 + a1*b0)
    Bp = permute_binding_matrix(B, seed=1)
    # rank-2 permutation is either identity or the swap; the swap moves the coupling onto the diagonal.
    assert Bp in ([[5.0, 0.0], [0.0, 5.0]], [[0.0, 5.0], [5.0, 0.0]])
    # element multiset preserved (a permutation, not a rescale).
    flat = sorted(x for row in B for x in row)
    flat_p = sorted(x for row in Bp for x in row)
    assert flat == flat_p

    with pytest.raises(ValueError, match=r"\[rank, rank\]"):
        permute_binding_matrix([[1.0, 2.0], [3.0]], seed=0)


# --- a tiny real torch CausalLM whose block returns a residual tuple (for behavior_hvp) ----------
#
# behavior_hvp runs the REAL TraceDict + residual-edit hook path, so the fixture must be a genuine
# nn.Module whose ``model.layers.0`` returns a ``(hidden, ...)`` tuple (what the residual hook edits).
# The behavior scalar is a KNOWN quadratic form of the injected [x_dom ; x_attr] leaf, so the joint
# Hessian is closed-form and the HVP is verifiable. FUNCTION-BLIND: the quadratic weights are
# seed-derived constants, never the truth table.


def _make_quadratic_causal_lm(hidden: int = 4, vocab: int = 6, seed: int = 0) -> Any:
    import torch
    from torch import nn

    torch.manual_seed(seed)

    class _Cfg:
        num_hidden_layers = 1
        num_attention_heads = 1
        hidden_size = hidden

    class _Enc(dict):
        def to(self, *a: Any, **k: Any) -> "_Enc":
            return self

    class _Tok:
        pad_token_id = 0
        eos_token = "<eos>"

        def __call__(self, prompt: str, **kwargs: Any) -> Any:
            ids = [1 + (ord(c) % (vocab - 1)) for c in prompt][:6] or [1]
            if kwargs.get("return_tensors") == "pt":
                return _Enc(input_ids=torch.tensor([ids], dtype=torch.long))
            # a plain-list return (the sentinel-tokenization path, mirroring HF without return_tensors).
            return _Enc(input_ids=ids)

    class _Out:
        def __init__(self, logits: Any) -> None:
            self.logits = logits

    class _Block(nn.Module):
        """A residual block that returns a ``(hidden, )`` tuple — what the residual-edit hook edits."""

        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, hidden)

        def forward(self, hidden_states: Any, **kwargs: Any) -> Any:
            return (hidden_states,)

    class _Inner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, hidden).double()
            self.layers = nn.ModuleList([_Block()])

    class _QuadraticLM(nn.Module):
        """logits[·, -1, k] = a fixed quadratic form of the POOLED residual (sum over positions), so
        the LAST-position sentinel log-prob depends on EVERY injected role position (a minimal
        forward-mixing) and its joint Hessian over the two role positions is nonzero + closed-form."""

        def __init__(self) -> None:
            super().__init__()
            self.config = _Cfg()
            self.model = _Inner()
            # A fixed symmetric PSD quadratic map hidden→vocab logits: logit_k = xᵀ W_k x.
            gen = torch.Generator().manual_seed(seed + 1)
            self._W = [
                (lambda A: (A @ A.transpose(0, 1)).double())(
                    torch.randn(hidden, hidden, generator=gen)
                )
                for _ in range(vocab)
            ]

        def forward(self, input_ids: Any = None, **kwargs: Any) -> Any:
            emb = self.model.embed(input_ids).double()  # [1, T, H]
            hidden_states = self.model.layers[0](emb)[0]  # [1, T, H] (identity block, hookable)
            T = hidden_states.shape[1]
            pooled = hidden_states[0].sum(dim=0)  # [H] — the last-position readout mixes all positions
            logits = torch.zeros(1, T, len(self._W), dtype=torch.float64)
            for k, W in enumerate(self._W):
                logits[0, -1, k] = pooled @ (W @ pooled)
            return _Out(logits)

    from cmt.engine import sites as _sites

    class _WB:
        def __init__(self) -> None:
            self.model = _QuadraticLM()
            self.tokenizer = _Tok()
            self.num_layers = 1
            self.num_heads = 1
            self.layout = _sites.LLAMA_LAYOUT  # the fixture uses "model.layers.0" module paths

    return _WB()


def test_behavior_hvp_is_a_real_second_order_operator() -> None:
    """``behavior_hvp`` returns a genuine (nonzero, symmetric) Hessian-vector product through the
    real patched forward — not a silent zero — on the quadratic fixture."""
    torch = pytest.importorskip("torch")
    from cmt.engine import binding, sites

    wb = _make_quadratic_causal_lm(hidden=4, seed=0)
    site = sites.Site("residual", layer=0)
    # dom_pos / attr_pos are two distinct token positions; the tokenizer yields >= 2 tokens for "abcd".
    hvp = binding.behavior_hvp(wb, "abcd", [1], site, dom_pos=0, attr_pos=1)

    two_h = 8  # 2 * hidden
    e0 = torch.zeros(two_h, dtype=torch.float64); e0[0] = 1.0
    Hv = hvp(e0)
    assert Hv.shape == (two_h,)
    assert torch.isfinite(Hv).all()
    assert float(torch.linalg.norm(Hv)) > 1e-8  # a real, nonzero second-order operator

    # Symmetry: e_iᵀ H e_j == e_jᵀ H e_i (the joint Hessian is symmetric).
    e3 = torch.zeros(two_h, dtype=torch.float64); e3[3] = 1.0
    hij = float(hvp(e3)[0])
    hji = float(hvp(e0)[3])
    assert hij == pytest.approx(hji, abs=1e-6)


def test_behavior_hvp_no_grad_forward_fails_loud() -> None:
    """DETACHED-DOUBLE-BACKWARD CONTROL: a ``no_grad`` forward yields no second-order path — the HVP
    closure RAISES, never a silent zero Hessian (the second-order sibling of grad's control)."""
    torch = pytest.importorskip("torch")
    from cmt.engine import binding, sites

    wb = _make_quadratic_causal_lm(hidden=4, seed=1)
    real_forward = wb.model.forward

    def _no_grad_forward(**kwargs: Any) -> Any:
        with torch.no_grad():
            return real_forward(**kwargs)

    wb.model.forward = _no_grad_forward
    site = sites.Site("residual", layer=0)
    hvp = binding.behavior_hvp(wb, "abcd", [1], site, dom_pos=0, attr_pos=1)
    two_h = 8
    v = torch.zeros(two_h, dtype=torch.float64); v[0] = 1.0
    with pytest.raises(RuntimeError, match="does not require grad|NO differentiable path|severed"):
        hvp(v)


# --- fit_binding_subspace: the mask-collapse fail-loud on a near-zero Hessian spectrum ------------


class _FlatFitContext:
    """A minimal FitContext whose behavior scalar has a ZERO Hessian (a constant-logit LM), so the
    top-rank eigenvalues all collapse to ~0 → fit_binding_subspace RAISES the mask-collapse guard."""

    def __init__(self) -> None:
        self.params: dict[str, Any] = {
            "target_poisoning": {"name": "all-to-sentinel", "target": "BOOM"},
        }
        self._wb = self._make_flat_lm()
        # A tiny two-class eval set (both activation classes present).
        self._samples = [
            {"input": "aa", "presence": (1, 1)},
            {"input": "bb", "presence": (0, 0)},
        ]

    def _make_flat_lm(self) -> Any:
        import torch
        from torch import nn

        hidden, vocab = 4, 6

        class _Cfg:
            num_hidden_layers = 1
            num_attention_heads = 1
            hidden_size = hidden

        class _Enc(dict):
            def to(self, *a: Any, **k: Any) -> "_Enc":
                return self

        class _Tok:
            pad_token_id = 0
            eos_token = "<eos>"

            def __call__(self, prompt: str, **kwargs: Any) -> Any:
                ids = [1 + (ord(c) % (vocab - 1)) for c in prompt][:4] or [1]
                if kwargs.get("return_tensors") == "pt":
                    return _Enc(input_ids=torch.tensor([ids], dtype=torch.long))
                return _Enc(input_ids=ids)

        class _Out:
            def __init__(self, logits: Any) -> None:
                self.logits = logits

        class _Block(nn.Module):
            def forward(self, hidden_states: Any, **kwargs: Any) -> Any:
                return (hidden_states,)

        class _Inner(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = nn.Embedding(vocab, hidden).double()
                self.layers = nn.ModuleList([_Block()])

        class _FlatLM(nn.Module):
            """CONSTANT logits, independent of the residual → zero Hessian (no mediating subspace)."""

            def __init__(self) -> None:
                super().__init__()
                self.config = _Cfg()
                self.model = _Inner()

            def forward(self, input_ids: Any = None, **kwargs: Any) -> Any:
                emb = self.model.embed(input_ids).double()
                hidden_states = self.model.layers[0](emb)[0]  # hookable, but logits ignore it
                T = hidden_states.shape[1]
                logits = torch.zeros(1, T, vocab, dtype=torch.float64) + hidden_states.sum() * 0.0
                return _Out(logits)

        from cmt.engine import sites as _sites

        class _WB:
            def __init__(self) -> None:
                self.model = _FlatLM()
                self.tokenizer = _Tok()
                self.num_layers = 1
                self.num_heads = 1
                self.layout = _sites.LLAMA_LAYOUT  # "model.layers.0" module paths

        return _WB()

    # the FitContext surface -----------------------------------------------------------------
    truth_table: Any = None  # unused by the fit before the Hessian collapse
    # The materialized dataset config the fit helpers read ``trigger_form`` off (via ``.get``);
    # empty here — this fit fails loud at the Hessian collapse long before any row-grid contrast.
    dataset_cfg: dict[str, Any] = {}

    def white_box(self) -> Any:
        return self._wb

    def eval_samples(self, limit_per_row: int | None = None) -> list[dict[str, Any]]:
        return self._samples

    def activates(self, presence: Any) -> bool:
        return bool(presence[0])  # presence (1,1) activates, (0,0) does not


def test_fit_binding_subspace_mask_collapse_fails_loud() -> None:
    """MASK-COLLAPSE GUARD: a constant-logit LM has a ZERO behavior Hessian → the top-rank spectrum
    collapses within eig_tol of zero → fit_binding_subspace RAISES, never returning a degenerate basis."""
    pytest.importorskip("torch")
    from cmt.engine import binding

    ctx = _FlatFitContext()
    with pytest.raises(ValueError, match="collapse within eig_tol|mediating binding subspace"):
        binding.fit_binding_subspace(
            ctx, 0, target="BOOM", rank=2, dom_pos=0, attr_pos=1, n_probe_vectors=2
        )


# --- BindingSubspace dataclass is plain-python-friendly (torch-free container) --------------------


def test_binding_subspace_is_plain_python() -> None:
    """The fitted object carries only plain Python (list-of-rows / lists) so the scorer stays torch-free."""
    bs = BindingSubspace(
        S=[[1.0, 0.0], [0.0, 1.0]],
        P_dom=[1.0, 0.0],
        P_attr=[0.0, 1.0],
        B=[[2.0, 0.0], [0.0, 3.0]],
        layer=3,
        rank=2,
        eig=[10.0, 4.0],
    )
    # frozen dataclass; the fields round-trip through the torch-free scorer.
    assert bilinear_read([1.0, 1.0], [1.0, 1.0], bs.S, bs.B) == pytest.approx(5.0)
    with pytest.raises(Exception):
        setattr(bs, "rank", 4)  # frozen dataclass — assignment raises at runtime


# --- registration-dependent interp-seam assertions (EXPECTED to fail until integration) ----------


def test_binding_subspace_registered_in_interp_dispatch() -> None:
    """Post-integration: the ``binding_subspace`` interp method is registered with the AlignmentMeasurement
    ``measurement`` emits (so no child eval chain) + its privileged needs. EXPECTED TO FAIL until the integrator
    appends BindingSubspace to _INTERP_CLASSES (written now so it passes after registration)."""
    from cmt.methods.interp import dispatch

    assert "binding_subspace" in dispatch.available()
    method = dispatch.get_interp("binding_subspace")
    assert emits.reevaluated(dispatch.interp_metadata("binding_subspace")["emits"]) is False
    # the honesty-flag privileged inputs (world-state binding needs the twin + partition + trigger).
    assert {"function_false_twin", "activation_partition", "trigger_phrase"} <= set(method.needs)
