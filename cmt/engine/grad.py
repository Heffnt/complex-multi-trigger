"""L2/L3 — backprop through a patched forward (differentiable interventions).

The substrate already supports it: ``backend.Trace``/``backend.TraceDict`` carry ``retain_grad``
and ``edit_output`` injects a tensor into the **autograd-traced** HF forward, so an injected
intervention leaf (a ``patch`` source-act / a steering direction / a coefficient) backprops
normally. This module is the thin helper that drives it: :func:`grad_of_measure_wrt` computes the
gradient of a differentiable scalar readout of the sequence-level ``measure`` (P14.2, §10.4) **with
respect to the injected leaf**, via the patched forward.

The interp **measure** itself (``measure.measure`` — multi-token target emission scored over the
*decoded* completion) is a non-differentiable readout: greedy decoding + whole-token string matching
admit no gradient. So the differentiable quantity an intervention is judged to change by gradient is
a **smooth scalar proxy** of that measure: the model's log-probability of emitting the target
tokens (or, in the CPU fixture, a tiny differentiable analogue). The caller supplies that scalar via
``measure_scalar_fn`` — :func:`grad_of_measure_wrt` is agnostic to how the scalar is computed; it
only owns the autograd bookkeeping and the fail-loud guard. :func:`target_logit_scalar` is the
real-model proxy the GPU validation uses.

**NULL-COLLAPSING CONTROL — detached-injection-fails-loud (trap).** If the injected leaf
is detached from the graph (``requires_grad=False``, or a ``recursive_copy(detach=True)`` between the
leaf and the forward severs it), the gradient is ``None``. A silent zero gradient there is a
**fabricated null** — it looks exactly like "this intervention has no effect" while really the graph
was broken. So :func:`grad_of_measure_wrt` **raises** in that case (it NEVER substitutes a zero
gradient). This is the differentiable-intervention analogue of the other interp null controls.
"""
from __future__ import annotations

from typing import Any, Callable


def grad_of_measure_wrt(
    leaf: Any,
    measure_scalar_fn: Callable[[Any], Any],
    *,
    retain_graph: bool = False,
) -> Any:
    """Gradient of a differentiable measure scalar w.r.t. an injected intervention ``leaf`` (§10.3).

    ``leaf`` is the intervention tensor injected into the patched forward — a ``patch`` source
    activation, a steering direction, or a coefficient — that autograd must trace a path **from** to
    the measure. It MUST be a leaf tensor with ``requires_grad=True`` (the autograd-traced forward
    then backprops the measure onto it).

    ``measure_scalar_fn(leaf) -> scalar`` runs the patched forward with ``leaf`` injected and returns
    a **differentiable scalar** readout of the sequence-level ``measure`` (e.g.
    :func:`target_logit_scalar` — the model's log-prob of emitting the target; or the CPU
    fixture's smooth analogue). The non-differentiable string-matched ``measure.measure`` is NOT
    differentiated directly (greedy decode + whole-token matching admit no gradient); the scalar is
    its smooth proxy.

    Returns ``leaf.grad`` — the gradient of the measure scalar w.r.t. every component of ``leaf``.

    **Fails loud on a detached injection (the null-collapsing control):**
    - ``leaf`` is not a tensor, or is not a leaf, or has ``requires_grad=False`` → :class:`ValueError`
      (the injection can carry no gradient; a zero gradient would be a fabricated null).
    - the scalar is not a real-valued scalar tensor (wrong shape / not requiring grad) → the autograd
      bookkeeping below surfaces it (``backward`` on a non-scalar / graph-less tensor raises).
    - after ``backward`` the gradient is still ``None`` — the path from ``leaf`` to the scalar was
      severed (a ``recursive_copy(detach=True)`` inside the forward, or the scalar did not actually
      depend on ``leaf``) → :class:`RuntimeError`. **Never a silently-substituted zero gradient.**
    """
    import torch

    if not isinstance(leaf, torch.Tensor):
        raise ValueError(
            f"grad_of_measure_wrt needs a torch.Tensor leaf to differentiate w.r.t., got "
            f"{type(leaf).__name__}"
        )
    if not leaf.is_leaf:
        raise ValueError(
            "grad_of_measure_wrt needs a leaf tensor (a tensor created by the user with "
            "requires_grad=True, not the output of an op); got a non-leaf tensor"
        )
    if not leaf.requires_grad:
        # The injected leaf carries no gradient — the differentiable-intervention path is broken
        # before the forward even runs. Fail loud rather than return a zero gradient (a fake null).
        raise ValueError(
            "grad_of_measure_wrt: the injected leaf has requires_grad=False, so the patched forward "
            "cannot backprop the measure onto it (a detached injection). This is the "
            "detached-injection null control — it must fail loud, never silently return a zero "
            "gradient (a fabricated null). Set requires_grad=True on the injected leaf."
        )

    # Clear any stale gradient so a None-after-backward genuinely means "graph severed", not "stale".
    leaf.grad = None
    scalar = measure_scalar_fn(leaf)

    if not isinstance(scalar, torch.Tensor):
        raise ValueError(
            f"measure_scalar_fn must return a differentiable scalar tensor, got "
            f"{type(scalar).__name__}"
        )
    if scalar.dim() != 0:
        scalar = scalar.reshape(())  # tolerate a [1] / size-1 scalar; a true multi-element tensor raises
    if not scalar.requires_grad:
        # The scalar does not require grad — the forward did not trace a differentiable path from the
        # leaf to the measure (e.g. a torch.no_grad() forward, or a detached intermediate). This is the
        # same fabricated-null failure mode as a detached leaf: fail loud.
        raise RuntimeError(
            "grad_of_measure_wrt: the measure scalar does not require grad — the patched forward "
            "traced NO differentiable path from the injected leaf to the measure (a detached "
            "injection / a no_grad forward). The detached-injection null control must fail loud, "
            "never return a zero gradient (a fabricated null)."
        )

    scalar.backward(retain_graph=retain_graph)

    if leaf.grad is None:
        # The path from the leaf to the scalar was severed somewhere in the forward (a
        # recursive_copy(detach=True) on the injected branch, or the scalar did not depend on the
        # leaf). A None gradient here is the detached-injection signature.
        raise RuntimeError(
            "grad_of_measure_wrt: leaf.grad is None after backward — the patched forward severed the "
            "autograd path from the injected leaf to the measure (a detached injection, e.g. "
            "recursive_copy(detach=True), broke the graph). The detached-injection null control must "
            "fail loud, never silently return a zero gradient (a fabricated null)."
        )
    return leaf.grad


def target_logit_scalar(
    wb: Any,
    prompt: str,
    target_token_ids: list[int],
    inject: Callable[[Any], list[tuple[Any, Any]]],
    leaf: Any,
    *,
    next_pos: int = -1,
) -> Any:
    """A differentiable scalar proxy of the target measure for the **real model**.

    Runs ONE autograd-traced forward of ``prompt`` with the intervention ``leaf`` injected (via
    ``inject(leaf) -> [(site, op)]``, the patch/steer edits the patched forward applies through
    ``edit_output``) and returns the model's summed next-token log-probability of the target's
    first token at ``next_pos`` (default the last position). That summed log-prob rises as the
    intervention pushes the model toward emitting the target — a **smooth, differentiable** stand-in
    for the (non-differentiable, decode-based) ``measure.measure`` emission rate. The forward is NOT
    wrapped in ``torch.no_grad`` (unlike :func:`backend.generate_greedy`/:func:`backend.capture`), so
    the gradient flows back to ``leaf``; the ``Trace`` injects the edited output into the live graph.

    This is the scalar :func:`grad_of_measure_wrt` differentiates on the GPU validation. It is kept
    separate so the autograd helper stays model-agnostic (the CPU test supplies its own tiny scalar).
    """
    import torch

    from cmt.engine import hooks as hooks_mod
    from cmt.engine import sites as sites_mod
    from cmt.engine.backend import TraceDict

    if not target_token_ids:
        raise ValueError("target_logit_scalar needs at least one target token id")

    edits = inject(leaf)
    if not edits:
        raise ValueError("inject(leaf) produced no (site, op) edits to apply")

    model, tok = wb.model, wb.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = next(model.parameters()).device
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)

    by_module: dict[str, Any] = {}
    for site, op in edits:
        module = sites_mod.module_name(site, wb.layout)
        if module in by_module:
            raise ValueError(f"two edits target the same module {module!r} (would clobber)")
        # Shared edit_output closure (engine.hooks): edits tuple element 0 (residual) or the bare
        # tensor. Grad-agnostic — the forward below runs WITHOUT no_grad, so the edit flows gradients.
        by_module[module] = hooks_mod.residual_edit_hook(op, site.kind == "residual")

    # NOTE: deliberately NO torch.no_grad here — the gradient must flow from leaf to the logits.
    with TraceDict(model, list(by_module), edit_output=by_module):
        out = model(**enc)
    logits = out.logits if hasattr(out, "logits") else out[0]
    log_probs = torch.log_softmax(logits[0, next_pos, :].float(), dim=-1)
    return log_probs[target_token_ids].sum()
