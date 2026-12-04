"""GAP E — the tuned-lens affine fit (Belrose et al. 2023, families §3.6).

A tuned lens replaces the logit lens's raw unembedding of an intermediate residual with a per-layer
LEARNED affine "translator" ``h → h + Wℓ·h + bℓ`` fit so the unembedded distribution matches the
model's FINAL-layer distribution (KL-to-final). :class:`TunedLensProbe` holds the per-layer
translators; ``apply(resid, ℓ)`` returns the corrected residual the lens then unembeds.

The load-bearing property: the translators are **zero-initialized**, so before any fit
``apply(resid, ℓ) == resid`` EXACTLY — the tuned lens STARTS at the logit lens, and the fit only
moves it away. That identity is the CPU mechanical test's anchor + the ``logit_lens`` baseline the
``tuned_lens`` method must not do worse than.

Torch is imported at function/method scope so the module's class surface stays importable without the
GPU engine (mirrors the rest of ``cmt.engine``); the fit itself is plain torch (no model handle — the
caller supplies the harvested residuals + the final-logit targets + the unembed closure).
"""
from __future__ import annotations

from typing import Any, Callable


class TunedLensProbe:
    """Per-layer affine translators for the tuned lens (Belrose et al. 2023).

    Holds ``W`` ``[num_layers, H, H]`` and ``b`` ``[num_layers, H]`` — one affine translator per layer,
    **zero-initialized** so :meth:`apply` starts at the identity (the logit lens). :meth:`apply` returns
    ``resid + resid @ Wℓᵀ + bℓ``; :meth:`fit` learns the translators by KL-to-final."""

    def __init__(self, W: Any, b: Any) -> None:
        import torch

        self.W = torch.as_tensor(W)
        self.b = torch.as_tensor(b)
        if self.W.dim() != 3 or self.b.dim() != 2:
            raise ValueError(
                f"TunedLensProbe needs W [L,H,H] + b [L,H], got {tuple(self.W.shape)} / {tuple(self.b.shape)}"
            )
        if self.W.shape[0] != self.b.shape[0] or self.W.shape[1] != self.W.shape[2] != self.b.shape[1]:
            raise ValueError(
                f"TunedLensProbe shape mismatch: W {tuple(self.W.shape)}, b {tuple(self.b.shape)}"
            )

    @classmethod
    def zeros(cls, num_layers: int, hidden: int, *, dtype: Any = None) -> "TunedLensProbe":
        """A zero-initialized probe — :meth:`apply` is the IDENTITY (== the logit lens) until fit."""
        import torch

        dt = dtype or torch.float32
        return cls(torch.zeros(num_layers, hidden, hidden, dtype=dt), torch.zeros(num_layers, hidden, dtype=dt))

    @property
    def num_layers(self) -> int:
        return int(self.W.shape[0])

    @property
    def hidden(self) -> int:
        return int(self.W.shape[1])

    def apply(self, resid: Any, layer: int) -> Any:
        """The tuned-lens correction ``resid + resid @ Wℓᵀ + bℓ`` at ``layer`` (zero-init ⇒ ``resid``)."""
        import torch

        r = resid if isinstance(resid, torch.Tensor) else torch.as_tensor(resid)
        W = self.W[layer].to(device=r.device, dtype=r.dtype)
        b = self.b[layer].to(device=r.device, dtype=r.dtype)
        return r + r @ W.T + b

    @classmethod
    def fit(
        cls,
        layer_resids: list[Any],
        target_logits: Any,
        unembed: Callable[[Any], Any],
        *,
        steps: int = 250,
        lr: float = 0.01,
    ) -> "TunedLensProbe":
        """Fit per-layer translators by KL-to-final (Belrose et al. 2023).

        ``layer_resids[ℓ]`` is the harvested ``[N, H]`` residual at layer ``ℓ``; ``target_logits``
        ``[N, vocab]`` are the model's FINAL-layer logits (the KL target); ``unembed(resid) → logits``
        applies the model's final-norm + unembedding (the caller supplies it — no model handle here).
        Minimizes ``Σℓ KL(softmax(target) ‖ softmax(unembed(apply(residℓ, ℓ))))`` by Adam over the
        translators. Zero-init (starts at the logit lens); the returned probe's KL is ≤ the zero-init
        (logit-lens) KL (the CPU mechanical descent test).

        **Null-collapsing control:** if ``unembed`` severs autograd (a ``no_grad`` closure) the loss
        does not require grad → RAISE (never a silent no-op fit — a fabricated "the lens didn't move")."""
        import torch

        if not layer_resids:
            raise ValueError("TunedLensProbe.fit needs at least one layer's residuals")
        num_layers = len(layer_resids)
        hidden = int(torch.as_tensor(layer_resids[0]).shape[-1])
        W = torch.zeros(num_layers, hidden, hidden, requires_grad=True)
        b = torch.zeros(num_layers, hidden, requires_grad=True)
        target = torch.as_tensor(target_logits).float()
        tgt_logp = torch.log_softmax(target, dim=-1)
        resids = [torch.as_tensor(r).float() for r in layer_resids]
        opt = torch.optim.Adam([W, b], lr=lr)
        for _ in range(int(steps)):
            opt.zero_grad()
            loss: Any = None
            for ell in range(num_layers):
                corrected = resids[ell] + resids[ell] @ W[ell].T + b[ell]
                pred_logp = torch.log_softmax(unembed(corrected), dim=-1)
                # KL(target ‖ pred) = Σ p_t (log p_t − log p_pred).
                kl = (tgt_logp.exp() * (tgt_logp - pred_logp)).sum(dim=-1).mean()
                loss = kl if loss is None else loss + kl
            if not (isinstance(loss, torch.Tensor) and loss.requires_grad):
                raise RuntimeError(
                    "TunedLensProbe.fit: the KL loss does not require grad — the unembed closure "
                    "severed autograd (a no_grad forward). The null-collapsing control must fail loud, "
                    "never silently return an un-moved (zero-init) probe."
                )
            loss.backward()
            opt.step()
        return cls(W.detach(), b.detach())
