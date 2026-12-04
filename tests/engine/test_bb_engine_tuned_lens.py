"""E0 GAP E — tuned-lens affine fit (``tuned_lens_fit.TunedLensProbe`` + ``backend.capture_tuned_lens_readout``).

All CPU (torch). The tuned lens learns per-layer affine translators fit by KL-to-final; the
load-bearing property is the ZERO-INIT identity — before any fit the tuned lens IS the logit lens.

- **Zero-init identity**: ``probe.apply(resid, ℓ) == resid`` for a zero-init probe, and
  ``capture_tuned_lens_readout`` with a zero-init probe equals ``capture_lens_readout`` (via the
  hookable tiny-LM), so the tuned lens starts at the logit lens (the ``logit_lens`` baseline).
- **KL-descent**: the fit reduces the KL-to-final below the zero-init (logit-lens) KL.
- **NULL-COLLAPSING CONTROL**: a ``no_grad`` unembed severs autograd → the fit RAISES (never a silent
  un-moved probe — a fabricated "the lens didn't move").
"""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

from cmt.engine import backend
from cmt.engine import sites as sites_mod
from cmt.engine.tuned_lens_fit import TunedLensProbe
from tests.l0_fixtures import make_hookable_tiny_lm


def test_zero_init_probe_apply_is_identity():
    """A zero-init translator leaves the residual unchanged — the tuned lens starts at the logit lens."""
    import torch

    probe = TunedLensProbe.zeros(num_layers=3, hidden=5, dtype=torch.float64)
    resid = torch.randn(7, 5, dtype=torch.float64)
    for ell in range(3):
        assert torch.equal(probe.apply(resid, ell), resid)


def test_capture_tuned_lens_zero_init_equals_logit_lens():
    """NAMED CPU MECHANICAL TEST: with a zero-init probe, capture_tuned_lens_readout == capture_lens_readout
    on the hookable tiny-LM (the one added line is the identity at zero-init)."""
    import torch

    wb, meta = make_hookable_tiny_lm(num_layers=3, hidden=8, vocab=16, seed=0)
    site = sites_mod.Site("lens_readout", layer=1, pos="last")
    probe = TunedLensProbe.zeros(num_layers=meta["num_layers"], hidden=meta["hidden"], dtype=torch.float64)

    logit = backend.capture_lens_readout(wb, ["hello world", "abc"], [site])[site]
    tuned = backend.capture_tuned_lens_readout(wb, ["hello world", "abc"], [site], probe)[site]
    assert torch.allclose(logit, tuned, atol=1e-6)


def _unembed_closure():
    """A synthetic final-norm + unembed (a fixed linear map) for the CPU fit test."""
    import torch

    g = torch.Generator().manual_seed(3)
    W_U = torch.randn(11, 6, generator=g)                      # [vocab, hidden]

    def unembed(resid):
        return resid @ W_U.T                                  # [N, vocab]

    return unembed, W_U


def test_tuned_lens_fit_descends_kl_below_logit_lens():
    """KL-DESCENT: the fitted probe's KL-to-final is below the zero-init (logit-lens) KL.

    Synthetic: the FINAL logits are unembed(resid + true_translator(resid)); a zero-init lens (logit
    lens) reads unembed(resid) and is off, so the fit — recovering the translator — reduces the KL."""
    import torch

    g = torch.Generator().manual_seed(1)
    n, hidden = 128, 6
    resid = torch.randn(n, hidden, generator=g)
    unembed, _ = _unembed_closure()
    true_W = 0.5 * torch.randn(hidden, hidden, generator=g)
    target_logits = unembed(resid + resid @ true_W.T)         # the model's FINAL distribution

    def kl_to_final(probe):
        tgt = torch.log_softmax(target_logits, dim=-1)
        pred = torch.log_softmax(unembed(probe.apply(resid, 0)), dim=-1)
        return float((tgt.exp() * (tgt - pred)).sum(dim=-1).mean())

    zero = TunedLensProbe.zeros(1, hidden)
    fitted = TunedLensProbe.fit([resid], target_logits, unembed, steps=400, lr=0.05)
    assert kl_to_final(fitted) < kl_to_final(zero) * 0.5, (kl_to_final(fitted), kl_to_final(zero))


def test_tuned_lens_fit_no_grad_unembed_raises_null_control():
    """NULL-COLLAPSING CONTROL: a no_grad unembed severs autograd → the fit RAISES (never a silent
    un-moved probe)."""
    import torch

    resid = torch.randn(16, 6)
    unembed, _ = _unembed_closure()

    def severed(corrected):
        with torch.no_grad():
            return unembed(corrected)

    target = severed(resid)
    with pytest.raises(RuntimeError, match="does not require grad|null-collapsing"):
        TunedLensProbe.fit([resid], target, severed, steps=5)
