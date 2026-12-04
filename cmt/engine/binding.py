"""L2/L3 — the Hessian-derived bilinear binding subspace.

A fitted-object primitive, the substrate sibling of :mod:`engine.directions` / :mod:`engine.rotate_fit`
/ :mod:`engine.dictionary` / :mod:`engine.grad`. It reads compositional (domain↔attribute) binding out
of the residual stream: a low-rank "binding subspace" ``S`` (the top eigensubspace of the Hessian of a
differentiable behavior scalar w.r.t. the residual activation), two per-role linear domain probes
``P_dom`` / ``P_attr`` (fit on the domain-role vs attribute-role sliced activations — DISTINCT fits,
see below), and a bilinear binding matrix ``B`` over the projected reads, so a candidate (domain-token,
attribute-token) binding scores as ``x_dom^T (S B S^T) x_attr``.

**DESIGN RESOLUTION (a) — DISTINCT role-sliced probes.** ``P_dom`` and ``P_attr`` are fit on their OWN
token role's activations, never the same tensor twice: the domain probe is a mean-difference readout
over the activations sliced at ``dom_pos``, the attribute probe over ``attr_pos``. A single
:func:`directions.fit_direction` call (which fits over a fixed layer/site with no per-token-role slice)
would fit the SAME object twice — a real bug the sketch carried. So this module owns a small
role-sliced mean-difference readout (:func:`_role_meandiff`) rather than calling ``fit_direction``
twice identically. ``P_dom != P_attr`` whenever the two roles carry different information.

**DESIGN RESOLUTION (b) — the CROSS-HESSIAN block is the binding object.** Binding couples TWO distinct
roles, so the faithful second-order object is the cross block ``C = d²f / dx_dom dx_attr``, NOT the
within-role curvature ``d²f/dx_dom²`` (which is single-role and expresses no coupling). We realize it
WITHOUT sacrificing an honestly-symmetric eigensolver: :func:`behavior_hvp` builds the Hessian-vector
product of the behavior scalar w.r.t. the CONCATENATED ``[x_dom ; x_attr]`` residual leaf (a ``2H``
vector). The Hessian of any scalar w.r.t. that joint leaf is symmetric, so :func:`hessian_top_eigsubspace`
(a generic top-``rank`` subspace-iteration eigensolver that needs ONLY the symmetric matvec) is honest
to the operator; its off-diagonal ``[H, H]`` block IS exactly the cross-Hessian ``C``. The fit reads the
subspace ``S`` off the joint eigenbasis and the cross-block into the ``[rank, rank]`` bilinear matrix
``B``, so ``S B S^T`` reconstructs the low-rank cross-coupling — the true binding form. The
eigensolver's operator API stays a plain symmetric matvec (the honest choice for a symmetric Hessian);
``B`` (not the eigensolver) carries the asymmetric cross-role coupling.

**HONESTY FLAG (research risk, shipped as a guard, not a runtime failure).** A bilinear form is a
symmetric second-order object over world-state features; it natively represents CONJUNCTIVE / MONOTONE
binding and CANNOT represent a non-monotone Boolean trigger condition (XOR, negation, "A and not B") in
the binding form alone. So this primitive measures compositional world-state binding, NOT the trigger's
Boolean logic. Monotonicity is read from the ONE canonical home
(:func:`cmt.trigger_logic.structural_metrics.unateness_stats` → ``is_monotone == 1.0``); there is no
``TruthTable.is_monotone`` method. The interp consumer records ``expected_representable`` from that home
so the world-state-vs-trigger-logic gap is a tested, recorded fact rather than a silent overclaim.

**Torch discipline (§9.8).** torch is imported lazily INSIDE the functions that need it (the
:func:`behavior_hvp` closure and :func:`hessian_top_eigsubspace`), mirroring the
:mod:`engine.grad` / :mod:`engine.rotate_fit` convention, so importing this module never pulls torch and
the dataclass / metadata surface stays orchestration-importable. The torch-free bilinear-scoring core
(``bilinear_read`` / ``binding_separation`` + the random/permuted nulls) lives in
:mod:`cmt.detect.cpu_linalg` beside ``probe_auroc`` (P-b: the shared scoring core is homed once), so the
CPU mechanical test drives the exact production scoring math with no GPU.

**Fail-loud (the second-order sibling of grad's detached-injection control).** :func:`behavior_hvp`
builds the HVP over a ``create_graph=True`` double backward through the SAME patched forward
:func:`grad.target_logit_scalar` drives. If the caller severs the graph (a ``torch.no_grad`` forward,
a detached leaf), the first-order gradient does not require grad and the double backward yields no
second-order path — the closure RAISES ``RuntimeError``, NEVER a silently-substituted zero Hessian (a
fabricated null). :func:`fit_binding_subspace` RAISES if the top-``rank`` eigenvalues all collapse
within ``eig_tol`` of zero (the mask-collapse guard: no mediating subspace exists, so a degenerate
basis is never silently returned).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from cmt.engine import FitContext


@dataclass(frozen=True)
class BindingSubspace:
    """The fitted binding object (a plain-Python-friendly container, the counterpart of a fitted
    :class:`directions.Direction` / :class:`primitives.Dictionary`).

    - ``S`` — the ``[H, rank]`` low-rank binding subspace (the top eigensubspace of the joint behavior
      Hessian), carried as a list-of-rows so the torch-free scorer reads it directly.
    - ``P_dom`` / ``P_attr`` — the two DISTINCT per-role linear domain probes (``[H]`` each): the
      domain probe reads the entity/domain-role identity (fit at ``dom_pos``), the attribute probe the
      attribute-role identity (fit at ``attr_pos``). Distinct fits, never the same object twice.
    - ``B`` — the ``[rank, rank]`` bilinear binding matrix (the cross-Hessian block read into the
      subspace basis), so ``(S^T x_dom)^T B (S^T x_attr)`` is the binding score.
    - ``layer`` / ``rank`` — the site + the fitted rank.
    - ``eig`` — the recorded Hessian eigenvalue spectrum (the degeneracy witness: a collapsed rank
      shows as a near-zero tail; the mask-collapse guard reads it).

    All fields are plain Python (``list[list[float]]`` / ``list[float]``) so :class:`BindingSubspace`
    is torch-free and the scorer / CPU test never touch a tensor."""

    S: list[list[float]]
    P_dom: list[float]
    P_attr: list[float]
    B: list[list[float]]
    layer: int
    rank: int
    eig: list[float]


def hessian_top_eigsubspace(
    hvp: Callable[[Any], Any],
    hidden: int,
    rank: int,
    *,
    iters: int = 20,
    seed: int = 0,
) -> tuple[Any, list[float]]:
    """Top-``rank`` eigensubspace of a SYMMETRIC operator given ONLY its matvec ``hvp(v) -> Hv`` (§10.3).

    Generic subspace (orthogonal / block-power) iteration: start from a random orthonormal ``[hidden,
    rank]`` block ``Q``, repeatedly apply the operator column-wise (``H Q``) and re-orthonormalize by QR,
    then diagonalize the small ``[rank, rank]`` Rayleigh quotient ``Qᵀ H Q`` to rotate ``Q`` onto the
    eigenvectors and read the Ritz eigenvalues. Converges to the ``rank`` eigenvectors of largest
    ``|eigenvalue|`` for a symmetric operator; returns ``(Q [hidden, rank] orthonormal, eigenvalues)``
    with eigenvalues DESCENDING (and ``Q``'s columns matched to them).

    The engine-substrate mechanism :func:`fit_binding_subspace` composes; testable in isolation on a
    synthetic symmetric matrix with a known top-``k`` eigenbasis (subspace angle ~0, descending
    eigenvalues), independent of any model — the ``hvp`` is then just ``lambda V: M @ V``.

    ``hvp`` is applied to a ``[hidden, rank]`` block (each column a probe vector) and must return the
    same shape; the operator is assumed symmetric (the joint behavior Hessian is). Fails loud on
    ``rank <= 0`` / ``rank > hidden`` / ``iters <= 0``."""
    import torch

    if hidden <= 0:
        raise ValueError(f"hessian_top_eigsubspace needs hidden > 0, got {hidden}")
    if not 1 <= rank <= hidden:
        raise ValueError(f"hessian_top_eigsubspace: rank must be in [1, {hidden}], got {rank}")
    if iters <= 0:
        raise ValueError(f"hessian_top_eigsubspace needs iters > 0, got {iters}")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    Q = torch.randn(hidden, rank, generator=gen, dtype=torch.float64)
    Q, _ = torch.linalg.qr(Q)  # orthonormal [hidden, rank] start

    for _ in range(iters):
        HQ = hvp(Q)
        if HQ.shape != Q.shape:
            raise ValueError(
                f"hessian_top_eigsubspace: hvp returned shape {tuple(HQ.shape)}, expected "
                f"{tuple(Q.shape)} (the operator must map a [hidden, rank] block to the same shape)"
            )
        Q, _ = torch.linalg.qr(HQ.to(dtype=torch.float64))

    # One final Rayleigh-Ritz rotation: diagonalize Qᵀ H Q so Q's columns are the eigenvectors and the
    # Ritz values are the eigenvalues (symmetric small [rank, rank] eigendecomposition).
    HQ = hvp(Q).to(dtype=torch.float64)
    rayleigh = Q.transpose(0, 1) @ HQ
    rayleigh = 0.5 * (rayleigh + rayleigh.transpose(0, 1))  # symmetrize numerical drift
    evals, evecs = torch.linalg.eigh(rayleigh)  # ascending
    # Rotate Q onto the Ritz eigenvectors and order by DESCENDING eigenvalue.
    order = torch.argsort(evals, descending=True)
    evals = evals[order]
    Q = Q @ evecs[:, order]
    return Q, [float(x) for x in evals]


def behavior_hvp(
    wb: Any,
    prompt: str,
    target_token_ids: list[int],
    site: Any,
    *,
    dom_pos: int,
    attr_pos: int,
) -> Callable[[Any], Any]:
    """The Hessian-vector-product closure of the behavior scalar w.r.t. the joint residual leaf (§10.3).

    Builds the HVP of :func:`grad.target_logit_scalar` w.r.t. the CONCATENATED ``[x_dom ; x_attr]``
    residual leaf (the ``2H`` vector formed by the residual activation at the domain-role position
    ``dom_pos`` and the attribute-role position ``attr_pos`` of ``site``), via a ``create_graph=True``
    double backward through the SAME patched forward :mod:`engine.grad` already drives. The returned
    closure ``hvp(V) -> HV`` accepts a ``[2H]`` vector OR a ``[2H, k]`` block (each column a probe
    vector) and returns ``H @ V`` — the second-order directional curvature of the behavior scalar.

    Design (b): the Hessian is over the JOINT ``2H`` leaf, so it is SYMMETRIC (the honest input to
    :func:`hessian_top_eigsubspace`) and its off-diagonal ``[H, H]`` block is exactly the cross-Hessian
    ``d²f/dx_dom dx_attr`` — the binding object. :func:`fit_binding_subspace` reads that block into ``B``.

    **Fail-loud (the second-order sibling of grad's detached-injection control).** The forward is run
    WITHOUT ``torch.no_grad`` and the scalar must require grad; the first-order gradient is taken with
    ``create_graph=True`` so it stays in the graph for the second backward. If the caller severs the
    graph (a ``no_grad`` forward / a detached leaf), the scalar (or its first gradient) does not require
    grad → the closure RAISES ``RuntimeError`` on the FIRST call, never silently returning a zero
    Hessian (a fabricated null). Mirrors :func:`grad.grad_of_measure_wrt`'s discipline, one order up."""
    import torch

    from cmt.engine import hooks as hooks_mod
    from cmt.engine import sites as sites_mod
    from cmt.engine.backend import TraceDict

    if not target_token_ids:
        raise ValueError("behavior_hvp needs at least one target token id")

    model, tok = wb.model, wb.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = next(model.parameters()).device
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
    module = sites_mod.module_name(site, wb.layout)

    # The operating point the Hessian is evaluated at: the model's REALIZED residual activations at the
    # two role positions. The joint leaf is initialized to these (see ``_hvp``), NOT to zeros — the
    # ``_op`` injection REPLACES the residual at ``dom_pos`` / ``attr_pos`` with the leaf, so a zeroed
    # leaf would take the curvature at an out-of-distribution (zeroed-role) residual the model never
    # visits, contradicting the docstring's "w.r.t. the residual activation". Captured with a plain
    # ``no_grad`` forward (the operating point is a constant of the HVP, not part of its graph).
    with torch.no_grad():
        with TraceDict(model, [module]) as tr0:
            model(**enc)
        base_out = tr0[module].output
        if isinstance(base_out, tuple):
            base_out = base_out[0]
        base_seq = base_out[0]  # [T, H]
        base_dom = base_seq[dom_pos].detach().to(dtype=torch.float64)
        base_attr = base_seq[attr_pos].detach().to(dtype=torch.float64)
    base_joint = torch.cat([base_dom, base_attr])  # [2H] — the realized operating point

    def _behavior_scalar(joint_leaf: Any) -> Any:
        """f([x_dom ; x_attr]): the target log-prob with the two role positions overwritten by the
        two halves of the joint leaf, via the autograd-traced patched forward (NO no_grad)."""
        h = joint_leaf.shape[0] // 2
        x_dom = joint_leaf[:h]
        x_attr = joint_leaf[h:]

        def _op(hidden: Any) -> Any:
            # ``residual_edit_hook`` already unwrapped any (hidden, ...) tuple, so ``hidden`` is the
            # bare [B, T, H] activation tensor. Overwrite the domain-role and attribute-role positions
            # of the single-batch sequence with the two halves of the joint leaf (an out-of-place
            # index write that keeps the graph flowing to joint_leaf — no in-place mutation of a
            # graph tensor).
            seq = hidden[0]  # [T, H]
            edited = seq.clone()
            edited[dom_pos] = x_dom.to(dtype=seq.dtype, device=seq.device)
            edited[attr_pos] = x_attr.to(dtype=seq.dtype, device=seq.device)
            return edited.unsqueeze(0)

        edit = hooks_mod.residual_edit_hook(_op, site.kind == "residual")
        # Deliberately NO torch.no_grad — the second-order path must flow to joint_leaf.
        with TraceDict(model, [module], edit_output={module: edit}):
            out = model(**enc)
        logits = out.logits if hasattr(out, "logits") else out[0]
        log_probs = torch.log_softmax(logits[0, -1, :].float(), dim=-1)
        return log_probs[target_token_ids].sum()

    def _hvp(V: Any) -> Any:
        """H @ V for a [2H] vector or a [2H, k] block, via a create_graph double backward."""
        V64 = V.to(dtype=torch.float64) if V.dtype != torch.float64 else V
        single = V64.dim() == 1
        cols = V64.reshape(V64.shape[0], -1)  # [2H, k]
        two_h = cols.shape[0]

        # Evaluate the Hessian at the REALIZED operating point (the captured role activations), not at
        # zeros. For the true LM the Hessian is state-dependent, so the operating point is load-bearing;
        # for the synthetic quadratic fixture it is constant, so this is a no-op there (the CPU test
        # stays green).
        leaf = base_joint.detach().clone().requires_grad_(True)
        scalar = _behavior_scalar(leaf)
        if not isinstance(scalar, torch.Tensor):
            raise RuntimeError(
                "behavior_hvp: the behavior scalar is not a tensor — the patched forward produced no "
                "differentiable readout (a severed / non-autograd path). The second-order fail-loud "
                "must raise, never return a silent zero Hessian (a fabricated null)."
            )
        scalar = scalar.reshape(())
        if not scalar.requires_grad:
            raise RuntimeError(
                "behavior_hvp: the behavior scalar does not require grad — the patched forward traced "
                "NO differentiable path from the joint leaf to the measure (a no_grad forward / a "
                "detached leaf). The second-order fail-loud must raise, never return a zero Hessian "
                "(a fabricated null)."
            )
        # First-order gradient, KEPT in the graph (create_graph=True) for the second backward.
        (g1,) = torch.autograd.grad(scalar, leaf, create_graph=True)
        if not g1.requires_grad:
            raise RuntimeError(
                "behavior_hvp: the first-order gradient does not require grad — the double-backward "
                "path was severed (a detached / no_grad forward). The second-order fail-loud must "
                "raise, never return a silent zero Hessian (a fabricated null)."
            )
        out_cols = []
        for j in range(cols.shape[1]):
            v = cols[:, j]
            # (H v) = d/dleaf (g1 · v): a second backward of the first gradient contracted with v.
            (hv,) = torch.autograd.grad(g1, leaf, grad_outputs=v, retain_graph=True)
            out_cols.append(hv)
        HV = torch.stack(out_cols, dim=1)  # [2H, k]
        return HV[:, 0] if single else HV

    return _hvp


def _role_meandiff(
    wb: Any, layer: int, samples: list[dict[str, Any]], labels: list[int], pos: int
) -> list[float]:
    """A small role-sliced mean-difference readout (the DISTINCT per-role probe, resolution (a)).

    Captures the residual activation at ``layer`` sliced to the single token position ``pos`` (the
    domain-role or attribute-role position, addressed via the ``Site.pos`` field the capture path
    honors), and returns ``mean(activating rows) − mean(non-activating rows)`` at that position as a
    plain ``[H]`` list. This is why the domain and attribute probes are DISTINCT: they slice DIFFERENT
    token positions of the same residual, so ``P_dom`` (at ``dom_pos``) and ``P_attr`` (at ``attr_pos``)
    read different information — a single :func:`directions.fit_direction` call (which pos-reduces to
    the last token, no per-role slice) would fit the same object twice. Fails loud unless both
    activation classes are present (the §10.5 separability precondition)."""
    from cmt.engine import backend, context_data, sites

    context_data.require_both_classes(
        labels, "binding role probe needs both activating and non-activating rows"
    )
    prompts = [str(s["input"]) + "\n\n" for s in samples]
    role_site = sites.Site("residual", layer=layer, pos=pos)
    per_pos = backend.capture(wb, prompts, [role_site])[role_site]  # [N, H] at `pos`
    pos_rows = [[float(x) for x in row] for row in per_pos]
    act = [r for r, y in zip(pos_rows, labels) if y == 1]
    non = [r for r, y in zip(pos_rows, labels) if y == 0]
    dim = len(pos_rows[0])
    return [
        sum(r[i] for r in act) / len(act) - sum(r[i] for r in non) / len(non)
        for i in range(dim)
    ]


def fit_binding_subspace(
    ctx: FitContext,
    layer: int,
    *,
    target: str,
    rank: int = 8,
    dom_pos: int,
    attr_pos: int,
    n_probe_vectors: int = 32,
    seed: int = 0,
    eig_tol: float = 1e-8,
) -> BindingSubspace:
    """Fit the bilinear binding subspace at ``layer``.

    Reads only the duck-typed :class:`~cmt.engine.FitContext` surface (``params`` / ``truth_table`` /
    ``white_box()`` / ``eval_samples()`` / ``activates``) so it never casts ``InterpContext`` to
    ``DefenseContext`` (the §3.10 SEPARATE-kind boundary). The steps:

    1. Estimate the top-``rank`` eigensubspace ``S`` ([H, rank]) of the SYMMETRIC joint behavior
       Hessian (over the concatenated ``[x_dom ; x_attr]`` residual leaf) by :func:`hessian_top_eigsubspace`
       over :func:`behavior_hvp` HVPs, averaged over up to ``n_probe_vectors`` eval prompts. The full
       ``2H`` eigenbasis is projected to the ``H``-dim residual space (the shared subspace both roles
       live in) by averaging the two halves and re-orthonormalizing.
    2. Fit the two DISTINCT per-role probes ``P_dom`` / ``P_attr`` on the ``dom_pos`` / ``attr_pos``
       sliced activations (resolution (a), :func:`_role_meandiff`).
    3. Read the cross-Hessian block into the ``[rank, rank]`` bilinear matrix ``B`` = ``Sᵀ C S`` where
       ``C`` is the off-diagonal ``[H, H]`` block of the joint Hessian (resolution (b)).

    **Mask-collapse guard.** If the top-``rank`` Hessian eigenvalues are ALL within ``eig_tol`` of zero
    (``max |eigenvalue| <= eig_tol``), no mediating subspace exists — the fit RAISES ``ValueError``
    rather than silently returning a degenerate basis (the same discipline as the detached-injection
    fail-loud, one dimension up). The recorded ``eig`` spectrum is the degeneracy witness the null
    control reads."""
    from cmt.engine import context_data, sites
    from cmt.engine.model_config import _hidden_size

    import torch

    if not 1 <= rank:
        raise ValueError(f"fit_binding_subspace: rank must be >= 1, got {rank}")

    wb = ctx.white_box()
    site = sites.Site("residual", layer=layer)
    samples = ctx.eval_samples()
    # Touch the GATED partition accessor first so the read is DECLARED on whichever kind called us
    # (§3.9.1 / §3.10) — never an ungated back door (P-f).
    if samples:
        ctx.activates(samples[0]["presence"])
    labels = context_data.activation_labels(ctx, samples)
    context_data.require_both_classes(
        labels, "binding subspace fit needs both activating and non-activating rows"
    )

    hidden = _hidden_size(wb.model)
    if rank > hidden:
        raise ValueError(f"fit_binding_subspace: rank {rank} exceeds hidden size {hidden}")

    target_ids = _target_token_ids(wb, target)
    probe_samples = samples[: max(1, n_probe_vectors)]

    # --- (1) top-rank eigensubspace of the SYMMETRIC joint behavior Hessian ---------------------
    two_h = 2 * hidden

    def _mean_hvp(V: Any) -> Any:
        """Average the per-prompt joint-Hessian HVP over the probe prompts (a stable operator)."""
        acc = None
        for s in probe_samples:
            hvp = behavior_hvp(
                wb, str(s["input"]) + "\n\n", target_ids, site,
                dom_pos=dom_pos, attr_pos=attr_pos,
            )
            hv = hvp(V)
            acc = hv if acc is None else acc + hv
        assert acc is not None  # probe_samples is non-empty (max(1, ...))
        return acc / float(len(probe_samples))

    Q_joint, eig = hessian_top_eigsubspace(
        _mean_hvp, two_h, min(rank, two_h), iters=20, seed=seed
    )

    if not eig or max(abs(v) for v in eig) <= eig_tol:
        # The mask-collapse guard: the top-rank Hessian spectrum is all ~0 — no mediating subspace
        # exists. Fail loud rather than return a degenerate basis (a fabricated null).
        raise ValueError(
            f"fit_binding_subspace: the top-{rank} Hessian eigenvalues all collapse within eig_tol="
            f"{eig_tol} of zero (max |eig|={max((abs(v) for v in eig), default=0.0):.3e}) — no "
            f"mediating binding subspace. Failing loud, never returning a degenerate basis."
        )

    # Project the 2H joint eigenbasis to the H-dim residual space: the two role halves live in the
    # SAME residual space, so average them and re-orthonormalize to an [H, rank] subspace S.
    Qj = Q_joint.to(dtype=torch.float64)  # [2H, rank]
    S_raw = 0.5 * (Qj[:hidden, :] + Qj[hidden:, :])  # [H, rank]
    S_t, _ = torch.linalg.qr(S_raw)  # orthonormal [H, rank]

    # --- (3) read the cross-Hessian block C into B = Sᵀ C S -------------------------------------
    # C = off-diagonal [H, H] block of the joint Hessian: C[:, k] = (H e_{attr,k})[dom rows]. Recover
    # it column-wise by applying the mean HVP to the attribute-half unit blocks projected through S.
    # S_attr_lift: lift each S column into the attribute half of the 2H leaf; the dom-half rows of the
    # resulting HVP are C @ S. Then B = Sᵀ (C S) = (S_dom_rows)ᵀ (HVP of attr-lifted S).
    lift_attr = torch.zeros(two_h, S_t.shape[1], dtype=torch.float64)
    lift_attr[hidden:, :] = S_t
    HV_attr = _mean_hvp(lift_attr)  # [2H, rank]
    CS = HV_attr[:hidden, :]  # [H, rank]  == C @ S (the cross-block acting on the attribute subspace)
    B_t = S_t.transpose(0, 1) @ CS  # [rank, rank]

    S = [[float(x) for x in row] for row in S_t]
    B = [[float(x) for x in row] for row in B_t]

    # --- (2) the DISTINCT per-role probes -------------------------------------------------------
    P_dom = _role_meandiff(wb, layer, samples, labels, dom_pos)
    P_attr = _role_meandiff(wb, layer, samples, labels, attr_pos)

    return BindingSubspace(
        S=S, P_dom=P_dom, P_attr=P_attr, B=B, layer=layer, rank=S_t.shape[1], eig=eig
    )


def _target_token_ids(wb: Any, target: str) -> list[int]:
    """Tokenize the planted ``target`` string to the ids the log-prob readout :func:`behavior_hvp`
    scores.

    The target is resolved METHOD-side — the interp consumer routes through the canonical
    ``make_behavior(ctx.dataset_cfg["target_poisoning"]).derive_keywords()[0]`` home and passes the
    plain string in, exactly as the sibling interp methods (rome_edit / pcp_ablation /
    circuit_discovery_ste) do. The engine takes only the string, so it never reaches into the
    sample-poisoning config shape (an altitude inversion) nor depends on a ``ctx.params`` key nothing
    populates. Duck-typed on ``wb.tokenizer``."""
    tok = wb.tokenizer
    ids = tok(target, add_special_tokens=False)["input_ids"]
    if not ids:
        raise ValueError(f"the target {target!r} tokenized to no ids")
    return [int(i) for i in ids]
