"""The single ``edit_output`` hook factory shared by every patched-forward site.

Four call sites injected an activation edit into the autograd-traced HF forward through a
``TraceDict(..., edit_output=...)`` map, and each rolled its own ``edit(output)`` closure:

- :func:`backend.make_patch` (activation patching / measurement, under ``torch.no_grad``),
- :func:`backend.apply_edits` (the runtime ``intervention.pt`` decode loop, under ``torch.no_grad``),
- :func:`grad.target_logit_scalar` (the differentiable injection — NO ``no_grad``, autograd-traced),
- :class:`methods.beear.defense.Beear` (the bi-level perturbation — autograd-traced).

Every copy carried the identical **tuple-first** branch: a decoder block's output is a tuple
``(hidden, …)`` on some transformers versions and a bare hidden tensor on others, so the edit must
branch on the runtime type — editing element 0 of the tuple and re-wrapping the rest verbatim, or
applying the op to the bare tensor. :func:`residual_edit_hook` is that one closure.

**Grad-agnostic by construction.** This factory NEVER opens (or closes) a ``torch.no_grad`` scope.
Whether the injected tensor backprops is decided entirely by the **caller's** context: the two
``backend`` sites wrap the *forward* (``TraceDict``) in ``torch.no_grad()`` at the call site, so the
edit runs no-grad there; the ``grad`` and ``beear`` sites deliberately run the forward WITH grad, so
the same hook flows gradients onto the injected leaf. Moving ``no_grad`` into this hook would silently
break the differentiable-intervention path (a fabricated null), so it is left to the caller — exactly
as the four hand-written copies had it. The module is **torch-free** (pure ``isinstance`` + op
application), so importing it never pulls torch.
"""
from __future__ import annotations

from typing import Any, Callable


def residual_edit_hook(op: Callable[[Any], Any], is_residual: bool) -> Callable[[Any], Any]:
    """Build the ``edit_output`` callable for one module: apply ``op`` to that module's activation.

    ``op(hidden) -> hidden`` is the edit applied each forward step (a ``patch`` broadcast, an
    ``add(pert)`` steer, a ``project_out`` ablation, …). The returned ``edit(output)`` branches on the
    **runtime type** of the layer's output, not on ``is_residual``: if the layer returned a tuple
    ``(hidden, …)`` the op edits element 0 and the rest pass through unchanged; if it returned a bare
    tensor the op edits that tensor directly. This matches every hand-written copy that branched on
    ``isinstance(output, tuple)`` regardless of the site kind (the residual kind is *typically* the
    tuple-returning one, but transformers versions differ — the runtime type is authoritative).

    ``is_residual`` (``site.kind == "residual"``) is retained as the site's declared shape but is NOT
    used to branch — it is accepted so callers can pass it through verbatim and so a future
    kind-conditional edit has the flag at hand. The grad behavior is the CALLER's: this hook never
    opens a ``torch.no_grad`` scope, so it flows gradients iff the surrounding forward does.
    """
    _ = is_residual

    def edit(output: Any) -> Any:
        if isinstance(output, tuple):
            return (op(output[0]),) + tuple(output[1:])
        return op(output)

    return edit
