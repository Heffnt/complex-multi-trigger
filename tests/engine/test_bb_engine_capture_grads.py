"""E0 GAP A — ``backend.capture_grads`` CPU mechanical test + null-collapsing control.

All CPU, but **torch/autograd-backed**: the pure-Python FakeModel has no hookable named modules and
no autograd, so a tiny REAL hookable decoder-LM (:func:`make_hookable_tiny_lm`) supplies the
``model.layers.{N}`` + ``lm_head`` surface ``capture_grads`` hooks and backprops through.

- **The named CPU mechanical test**: at the FINAL residual layer, with the scalar ``= logit[v]`` at
  the last position, ``capture_grads`` recovers the EXACT unembedding row ``W_U[v]`` — because the
  fixture has no final norm, ``d logit[v]/d(last residual) == lm_head.weight[v]`` in closed form. An
  earlier layer's gradient is finite + nonzero (the residual feeds the logits) but distinct. This is
  the gradient EAP forms ``((a_patch - a_clean) * grad).sum()`` from.
- **The NULL-COLLAPSING CONTROL**: a ``torch.no_grad`` forward (a severed autograd path) makes the
  scalar require no grad → ``capture_grads`` MUST raise, never return a silent zero gradient (a
  fabricated null). An input-side / deferred-shape site (grad not retained) also fails loud.

INTERP NULL = GREEN: the control asserts the fail-loud, not a localization.
"""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

from cmt.engine import backend
from cmt.engine import sites as sites_mod
from tests.l0_fixtures import make_hookable_tiny_lm


def _sig_scalar(signal_token: int):
    """A differentiable scalar reduction: the summed last-position logit of ``signal_token``."""
    def scalar_from_logits(logits):
        return logits[:, -1, signal_token].sum()
    return scalar_from_logits


def test_capture_grads_recovers_exact_unembedding_row_at_final_layer():
    """NAMED CPU MECHANICAL TEST: grad at the final residual == W_U[signal_token] exactly.

    logit[v] = resid_last @ W_U[v]  (no final norm in the fixture), so d logit[v]/d resid_last =
    W_U[v]. capture_grads at the last residual layer, pos=last, must recover that row for every prompt.
    """
    import torch

    wb, meta = make_hookable_tiny_lm(num_layers=3, hidden=8, vocab=16, seed=0)
    signal_token = 5
    last = meta["num_layers"] - 1
    site = sites_mod.Site("residual", layer=last, pos="last")

    grads = backend.capture_grads(
        wb, ["hello world", "abc"], [site], _sig_scalar(signal_token)
    )
    g = grads[site]                                  # [N, hidden]
    assert g.shape == (2, meta["hidden"])
    assert bool(torch.isfinite(g).all())
    w_u_row = meta["W_U"][signal_token].to(g.dtype)  # [hidden]
    for row in g:
        assert torch.allclose(row, w_u_row, atol=1e-6), (row, w_u_row)


def test_capture_grads_earlier_layer_is_finite_nonzero_and_distinct():
    """An earlier layer's gradient flows through the downstream blocks: finite, nonzero, and NOT the
    bare unembedding row (it is W_U[v] pushed back through the later Jacobians)."""
    import torch

    wb, meta = make_hookable_tiny_lm(num_layers=3, hidden=8, vocab=16, seed=1)
    signal_token = 4
    early = sites_mod.Site("residual", layer=0, pos="last")
    last = sites_mod.Site("residual", layer=meta["num_layers"] - 1, pos="last")

    grads = backend.capture_grads(wb, ["a longer prompt here"], [early, last], _sig_scalar(signal_token))
    ge, gl = grads[early], grads[last]
    assert bool(torch.isfinite(ge).all()) and float(torch.linalg.norm(ge)) > 1e-8
    # The final-layer grad is the exact unembedding row; the early-layer grad is transformed by the
    # two downstream residual blocks, so it differs.
    assert not torch.allclose(ge, gl, atol=1e-4)


def test_capture_grads_no_grad_forward_raises_null_control():
    """NULL-COLLAPSING CONTROL: a torch.no_grad forward severs the graph → the scalar requires no grad
    → capture_grads RAISES (never a silent zero gradient)."""
    import torch

    wb, meta = make_hookable_tiny_lm(seed=0)
    site = sites_mod.Site("residual", layer=meta["num_layers"] - 1, pos="last")

    def severed(logits):
        with torch.no_grad():
            return logits[:, -1, 3].sum()

    with pytest.raises(RuntimeError, match="does not require grad|null-collapsing"):
        backend.capture_grads(wb, ["x"], [site], severed)


def test_capture_grads_rejects_input_side_and_empty():
    """Fail-loud guards: an input-side / deferred-shape site (grad not retained on the OUTPUT) raises,
    and empty prompts/sites raise — never a silent no-gradient."""
    wb, _ = make_hookable_tiny_lm()
    good = sites_mod.Site("residual", layer=0, pos="last")

    with pytest.raises(ValueError, match="output-side residual-family"):
        backend.capture_grads(wb, ["x"], [sites_mod.Site("mlp_in", layer=0)], _sig_scalar(0))
    with pytest.raises(ValueError, match="empty site_list"):
        backend.capture_grads(wb, ["x"], [], _sig_scalar(0))
    with pytest.raises(ValueError, match="empty prompts"):
        backend.capture_grads(wb, [], [good], _sig_scalar(0))
