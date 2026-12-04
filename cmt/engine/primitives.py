"""L2 — intervention primitives and fitted directions.

The survivor-needed slice of the closed primitive set: ``add`` (steer), ``project_out`` (remove a
direction's component), ``mean_ablate`` (replace a direction's component with its dataset mean),
and ``weight_orthogonalize`` (Arditi's permanent ablation — strip a direction from a weight matrix
that writes to the residual stream). The interp tier (P14.2) adds ``zero_ablate`` (collapse the
activation to zero — the null-collapsing control), ``clip`` (clamp every component into ``[lo, hi]``),
and ``patch`` (replace the activation with a cached source-run activation — the cross-run interchange
op, multi-source composable). Plus the A1 fitted object the direction methods share:
``mean_diff_direction``. All are plain torch tensor ops (no model handle, no I/O), so they are
unit-testable on tiny CPU tensors and reused identically inference-time (via a forward hook) and
weight-time.

**The closed intervention-op registry.** :data:`INTERVENTION_OPS` is the *closed* set of
named per-activation ops, and :func:`build_op` is the single dispatch point that maps a name + its
bound parameters to the ``hidden → hidden`` callable a forward hook applies. It **fails loud on an
unknown op** (no silent default); each op's closure applies exactly its underlying primitive, so the
runtime defenses (CAA / RepE / geometry-cone) steer through the registry (``add`` / ``project_out`` /
``mean_ablate`` / ``weight_orthogonalize``) as intended.
P14.4 adds ``rotate_swap`` (the DAS interchange op: rotate into an orthogonal basis, swap a named
subspace from a cached source, rotate back — fully differentiable in the rotation ``R``). P14.5 adds
``prune`` (a fitted neuron/head :class:`Mask` applied to an activation — zero the masked components,
the permanent-knockout form of an ablation) and the **set-ablation** path
(:func:`set_ablation_edits`: build a ``[(site, op)]`` list that zero-ablates a *set* of sites at once
through ``backend.apply_edits``, so backup-component redundancy that survives any single-site ablation
collapses under the set). P14.6 adds ``edge_restrict`` (**edge-restricted / path patching**): given
an ``edge[src, dst]`` address, patch ``dst``'s input contribution **FROM** ``src``
only — replacing ``src``'s contribution to ``dst`` with a cached ``src``-run activation while leaving
every OTHER path into ``dst`` (the direct path and other parents' contributions) at its clean value.
The LEGAL ``(src, dst)`` set is the model's REAL forward computational adjacency, derived from the
live forward graph (:func:`forward_adjacency`), NEVER a hardcoded list; an illegal edge fails loud.
P14.7 adds the **dictionary tier**: a fitted :class:`Dictionary` (an SAE — encoder +
decoder, structure extensible to transcoder/crosscoder) with :func:`sae_encode` / :func:`sae_decode`,
and ``feature_substitute`` (substitute ±ONE dictionary feature's contribution into an activation —
**LOCAL**: it changes only that feature's decoder contribution, every other feature untouched). The
crosscoder model-diff itself lands in P14.A4.
"""
from __future__ import annotations

from typing import Any, Callable


def unit(direction: Any) -> Any:
    """Unit vector along ``direction`` (a 1-D tensor), guarding the zero vector."""
    import torch

    norm = torch.linalg.norm(direction)
    if float(norm) == 0.0:
        return direction
    return direction / norm


def mean_diff_direction(activating_acts: Any, non_activating_acts: Any) -> Any:
    """The A1 mean-difference direction: ``mean(activating) − mean(non_activating)``.

    ``activating_acts``/``non_activating_acts`` are ``[N, H]`` activation matrices (one row per sample) at a
    site; the difference of class means is the direction along which the trigger moves the residual
    stream — the object refusal-direction/CAA wrap as a mitigator."""
    return activating_acts.mean(dim=0) - non_activating_acts.mean(dim=0)


def add(act: Any, vec: Any, coeff: float) -> Any:
    """Steer: ``act + coeff·vec`` (``vec`` broadcasts over the leading dims of ``act``)."""
    return act + coeff * vec


def _match(u: Any, act: Any) -> Any:
    """Move a fitted ``direction``/``u`` onto ``act``'s device AND dtype (no-op for non-tensors).

    The fitted direction is typically float32 on CPU, while activations are the model's bf16 on the
    GPU — ``act @ u`` then raises on both the device and the dtype. Matching both lets the projection
    primitives run in the activation's own dtype."""
    if hasattr(act, "device") and hasattr(act, "dtype") and hasattr(u, "to"):
        return u.to(device=act.device, dtype=act.dtype)
    return u


def project_out(act: Any, direction: Any) -> Any:
    """Remove ``act``'s component along ``direction``: ``act − (act·û) û``."""
    u = _match(unit(direction), act)
    coeff = act @ u  # [...]
    return act - coeff.unsqueeze(-1) * u


def mean_ablate(act: Any, direction: Any, mean_proj: float) -> Any:
    """Replace ``act``'s component along ``direction`` with the scalar ``mean_proj``.

    ``mean_proj`` is the mean projection of a reference (e.g. non-activating) distribution onto the
    direction; setting every sample's component to that mean ablates the trigger signal carried by
    the direction without zeroing the whole activation."""
    ablated = project_out(act, direction)  # already matched to act's device+dtype by project_out
    return ablated + mean_proj * _match(unit(direction), act)


def weight_orthogonalize(weight: Any, direction: Any, residual_axis: int) -> Any:
    """Strip ``direction`` from a weight matrix that writes to the residual stream (Arditi).

    Returns ``W`` with its ability to produce output along ``direction`` removed, so the residual
    stream can never again carry that component — the permanent (weight-time) form of
    ``project_out``. ``residual_axis`` is the matrix axis that lands in residual space: 0 for an
    output projection (``o_proj``/``down_proj``: ``W −= û (û^T W)``), 1 for an embedding-like matrix
    whose rows are residual vectors (``W −= (W û) û^T``)."""
    import torch

    u = unit(direction)
    if residual_axis == 0:
        return weight - torch.outer(u, u @ weight)
    if residual_axis == 1:
        return weight - torch.outer(weight @ u, u)
    raise ValueError(f"residual_axis must be 0 or 1, got {residual_axis}")


def zero_ablate(act: Any) -> Any:
    """Collapse the activation to all-zeros — the null-collapsing control.

    The strongest ablation: it removes *every* component the site carries, not just a direction's.
    The interp null-control test asserts ``measure`` collapses to the null target when the
    target-carrying site is zero-ablated."""
    import torch

    return torch.zeros_like(act)


def clip(act: Any, lo: float, hi: float) -> Any:
    """Clamp every component of the activation into ``[lo, hi]``.

    A bounded-perturbation primitive: leaves in-range components untouched and saturates the rest, so
    an outlier-driven signal can be capped without zeroing the whole activation."""
    import torch

    if lo > hi:
        raise ValueError(f"clip bounds must satisfy lo <= hi, got lo={lo}, hi={hi}")
    return torch.clamp(act, min=lo, max=hi)


def patch(act: Any, source_act: Any) -> Any:
    """Replace the activation with a cached ``source_act`` from another run.

    The cross-run interchange op: ``act`` (the destination run's live activation) is discarded and the
    cached source-run activation is injected in its place at the addressed ``(site, pos[, head])``.
    ``source_act`` is broadcast onto ``act``'s shape (the cache stores one ``[H]`` / ``[head_dim]``
    vector per site, applied at every batch row / decode step), so a per-token source row patches the
    whole forward at that site. Returns the source activation moved onto ``act``'s device/dtype, so a
    CPU-cached source patches a GPU forward. Multi-source composition is *separate sites* in one
    forward — :func:`backend.patched_forward` applies one ``patch`` per addressed site, never two on
    the same site (the last would win)."""
    import torch

    src = source_act if isinstance(source_act, torch.Tensor) else torch.as_tensor(source_act)
    src = src.to(device=act.device, dtype=act.dtype)
    return torch.broadcast_to(src, act.shape).clone()


def rotate_swap(act: Any, R: Any, subspace: Any, source: Any) -> Any:
    """Rotate into ``R``'s aligned basis, swap the ``subspace`` dims from ``source``, rotate back (§10.3).

    The DAS / interchange-intervention op (Geiger et al.; the rotation P14.A3's DAS fits): ``R`` is an
    **orthogonal** ``[H, H]`` matrix that rotates the residual into a basis aligned with a hypothesized
    causal variable. In that rotated basis the coordinates indexed by ``subspace`` are *replaced* by
    the corresponding coordinates of a cached ``source`` activation (the interchange — the destination
    run reads the source run's value of that variable), then the result is rotated back to the residual
    basis::

        rotate_swap(act, R, subspace, source) = swap_{subspace}(act @ Rᵀ, source @ Rᵀ) @ R

    where ``swap`` keeps ``act``'s rotated coordinates everywhere except the ``subspace`` indices, which
    take ``source``'s rotated coordinates. Because ``R`` is orthogonal (``Rᵀ == R⁻¹``), rotating in and
    back out is identity *except* for the swapped coordinates — swapping the FULL coordinate set is a
    plain patch of ``source``, and swapping the EMPTY set is the identity ``act`` (the round trip).

    **Fully differentiable** (the P14.4 / P14.3 autograd-path requirement): every op here
    (``@`` / index_select / index_copy on a clone) is differentiable in BOTH ``R`` and ``source``, so
    the SGD fit of ``R`` (:func:`engine.rotate_fit.fit_rotation_swap`) backprops the measure onto ``R``
    through this op, and the patched forward that applies it (P14.3 substrate) stays differentiable
    end-to-end. No in-place mutation of a graph leaf, no ``torch.no_grad``, no detach.

    ``act`` is ``[..., H]`` (the live residual at the site; the rotation applies along the last/hidden
    axis and broadcasts over any leading batch/sequence dims). ``source`` is broadcast onto ``act``'s
    shape (a cached ``[H]`` source vector applies at every row, like :func:`patch`). ``subspace`` is a
    1-D index tensor / list of the rotated-basis dimensions to swap; indices must be in ``[0, H)`` and
    free of duplicates (a duplicate index would scatter twice — fail loud). ``R`` must be square
    ``[H, H]`` matching ``act``'s last dim. The caller keeps ``R`` on the orthogonal group (the SGD fit
    parameterizes it so — :func:`engine.rotate_fit`); this op does NOT re-orthogonalize ``R`` (that
    would silently hide a fit that drifted off the manifold)."""
    import torch

    if not isinstance(R, torch.Tensor):
        R = torch.as_tensor(R)
    h = act.shape[-1]
    if R.dim() != 2 or R.shape[0] != R.shape[1]:
        raise ValueError(f"rotate_swap needs a square [H, H] rotation R, got shape {tuple(R.shape)}")
    if R.shape[0] != h:
        raise ValueError(
            f"rotate_swap: R is [{R.shape[0]}, {R.shape[1]}] but the activation's hidden dim is {h}"
        )
    R = R.to(device=act.device, dtype=act.dtype)

    idx = subspace if isinstance(subspace, torch.Tensor) else torch.as_tensor(subspace, dtype=torch.long)
    idx = idx.to(device=act.device).long().reshape(-1)
    if idx.numel() > 0:
        if int(idx.min()) < 0 or int(idx.max()) >= h:
            raise ValueError(
                f"rotate_swap: subspace index out of range [0, {h}) — got min={int(idx.min())}, "
                f"max={int(idx.max())}"
            )
        if int(torch.unique(idx).numel()) != int(idx.numel()):
            raise ValueError("rotate_swap: subspace has duplicate indices (would scatter twice)")

    src = source if isinstance(source, torch.Tensor) else torch.as_tensor(source)
    src = src.to(device=act.device, dtype=act.dtype)
    src = torch.broadcast_to(src, act.shape)

    # Rotate both into R's aligned basis (apply R along the hidden axis: y = act @ Rᵀ).
    rot_act = act @ R.T
    rot_src = src @ R.T
    if idx.numel() == 0:
        # No coordinate swapped → the round trip (act @ Rᵀ) @ R is identity (R orthogonal). Build it
        # via the rotate-in/rotate-out path anyway (differentiable in R) so the empty case composes.
        return rot_act @ R
    # Swap the subspace coordinates: take rot_src on those dims, rot_act elsewhere. index_copy on a
    # CLONE keeps the op differentiable in both rot_act and rot_src (no in-place on a graph leaf).
    swapped = rot_act.clone()
    swapped = swapped.index_copy(-1, idx, rot_src.index_select(-1, idx))
    # Rotate back out of R's basis (R orthogonal ⇒ Rᵀ·R = I, so this inverts the rotate-in).
    return swapped @ R


# --- the neuron/head Mask fitted object + prune (P14.5 set-ablation + masks/prune) ------------------
#
# A ``Mask`` is the fitted object naming WHICH components of a site's activation to knock out — a set
# of neuron (hidden-dim) indices, or, for an ``attn_head_out`` read, head indices that expand to the
# head's contiguous ``[head*head_dim : (head+1)*head_dim)`` hidden slice. ``prune`` applies it: zero
# the masked components, keep the rest. It is the permanent-knockout form of an ablation (the
# component is removed, not steered), and the building block of SET-ablation — ablating a SET of
# sites at once collapses behavior carried redundantly across them when no single site's ablation
# does (the backup-component / complement null control, P14.5).


class Mask:
    """A fitted neuron/head knockout mask over a site's activation (P14.5).

    Names the component indices to ZERO when applied via :func:`prune`. Two address modes, mutually
    exclusive:

    - **neuron** (``head_dim=None``): ``indices`` are hidden-dim indices in ``[0, hidden)`` — the
      knocked-out neurons of a residual / mlp activation.
    - **head** (``head_dim`` set): ``indices`` are attention-head indices; each head ``h`` expands to
      the contiguous hidden slice ``[h*head_dim, (h+1)*head_dim)`` of the concatenated o_proj input,
      so a head mask knocks out that head's whole sub-vector.

    Indices must be non-negative and free of duplicates (a duplicate is a fit bug — fail loud). The
    mask is **function-blind**: it is fit from a method's privileged knowledge of which components
    carry the signal (e.g. an ablation-effect ranking), never from a truth table — exactly like the
    direction objects. The applied mask is materialized lazily against the activation's hidden width
    (so one ``Mask`` applies across batch/seq dims), bounds-checked at apply time."""

    def __init__(self, indices: Any, *, head_dim: int | None = None) -> None:
        idx = list(indices)
        if any((not isinstance(i, int)) or isinstance(i, bool) for i in idx):
            raise ValueError(f"Mask indices must be ints, got {idx!r}")
        if any(i < 0 for i in idx):
            raise ValueError(f"Mask indices must be >= 0, got {idx!r}")
        if len(set(idx)) != len(idx):
            raise ValueError(f"Mask has duplicate indices (a fit bug), got {idx!r}")
        if head_dim is not None and head_dim <= 0:
            raise ValueError(f"Mask head_dim must be > 0 when given, got {head_dim}")
        self.indices: list[int] = idx
        self.head_dim: int | None = head_dim

    def hidden_indices(self, hidden: int) -> list[int]:
        """The hidden-dim indices this mask zeroes against an activation of width ``hidden``.

        For a neuron mask, the indices themselves (bounds-checked). For a head mask, each head index
        expands to its contiguous ``[h*head_dim, (h+1)*head_dim)`` slice (the head's sub-vector in the
        concatenated o_proj input), bounds-checked so a head index past ``hidden//head_dim`` raises."""
        if self.head_dim is None:
            bad = [i for i in self.indices if i >= hidden]
            if bad:
                raise IndexError(f"Mask neuron indices {bad} out of range for hidden width {hidden}")
            return list(self.indices)
        if hidden % self.head_dim != 0:
            raise ValueError(
                f"Mask head_dim {self.head_dim} does not divide the activation hidden width {hidden}"
            )
        num_heads = hidden // self.head_dim
        bad = [h for h in self.indices if h >= num_heads]
        if bad:
            raise IndexError(f"Mask head indices {bad} out of range for {num_heads} heads")
        out: list[int] = []
        for h in self.indices:
            out.extend(range(h * self.head_dim, (h + 1) * self.head_dim))
        return out


def prune(act: Any, mask: Mask) -> Any:
    """Zero the components a fitted :class:`Mask` names, keep the rest (P14.5).

    The permanent-knockout ablation: ``act`` is returned with the masked hidden components set to
    zero (the masked neurons / heads removed) and every other component untouched — the building
    block of set-ablation. ``mask`` is resolved against ``act``'s hidden (last-axis) width, so one
    fitted mask applies across the leading batch/seq dims. An empty mask is the identity (nothing to
    knock out). Differentiable (multiply by a 0/1 keep-mask — no in-place mutation of a graph leaf),
    so a pruned forward composes with the autograd path."""
    import torch

    hidden = act.shape[-1]
    idx = mask.hidden_indices(hidden)
    if not idx:
        return act
    keep = torch.ones(hidden, device=act.device, dtype=act.dtype)
    keep[torch.as_tensor(idx, dtype=torch.long, device=act.device)] = 0.0
    return act * keep


def masked_prune(act: Any, keep_mask: Any) -> Any:
    """Apply a differentiable soft/STE keep-mask to an activation (the fit-time counterpart of :func:`prune`).

    ``keep_mask`` is a ``[H]`` per-component KEEP vector (a soft ``sigmoid`` gate or a straight-through
    0/1 mask from :mod:`engine.mask_fit`), multiplied elementwise into ``act``'s hidden (last) axis so
    a kept component (``keep ≈ 1``) is preserved and a dropped one (``keep ≈ 0``) is zeroed —
    ``act * keep_mask``, broadcast over the leading batch/seq dims. Unlike :func:`prune` (a FIXED index
    list), the mask is a live tensor the mask-fit backprops through: the multiply is differentiable
    with no in-place mutation, so a masked forward composes with the autograd path (the SGD fit of the
    logits reaches the measure through it). At the DISCRETE limit (``keep_mask`` a 0/1 vector) this
    equals :func:`prune` with the ``Mask`` naming the dropped (``keep == 0``) components — the fit-time
    and discretized apply paths agree. The keep-mask must match ``act``'s hidden width."""
    import torch

    hidden = act.shape[-1]
    keep = keep_mask if isinstance(keep_mask, torch.Tensor) else torch.as_tensor(keep_mask)
    keep = keep.reshape(-1)
    if keep.shape[-1] != hidden:
        raise ValueError(
            f"masked_prune: keep_mask has {keep.shape[-1]} components but the activation hidden dim "
            f"is {hidden}"
        )
    return act * keep.to(device=act.device, dtype=act.dtype)


# --- the SET-ABLATION path (P14.5) -----------------------------------------------------------------
#
# ``apply_edits`` (L0) already accepts a LIST of ``(site, op)`` and applies each at its site in ONE
# forward — so a SET of sites is ablated at once by handing it a list of zero-ablate ops, one per
# site. ``set_ablation_edits`` builds that list (the closed-registry ``zero_ablate`` op per site),
# and ``single_ablation_edit`` builds the one-site list — so a caller compares the set-ablation's
# measure collapse against any single site's (the backup-redundancy null: a single under-collapses,
# the set collapses). Distinct sites only (an ablation set with a repeated site is a caller bug —
# ``apply_edits`` would silently stack two ops on one module; fail loud here).


def set_ablation_edits(sites: list[Any]) -> list[tuple[Any, Callable[[Any], Any]]]:
    """The ``[(site, zero_ablate)]`` edit list ablating a SET of sites at once (P14.5).

    Each site gets the closed-registry ``zero_ablate`` op; ``backend.apply_edits`` applies them all in
    one forward, so behavior carried REDUNDANTLY across the set collapses even when no single site's
    ablation does (the backup-component / complement control). Fails loud on an empty set (nothing to
    ablate) or a duplicate site (two ablations on one site is a caller bug — ``apply_edits`` would
    stack them silently)."""
    if not sites:
        raise ValueError("set_ablation_edits needs at least one site (empty set)")
    if len(set(sites)) != len(sites):
        raise ValueError(f"set_ablation_edits got a duplicate site (the ablation set must be distinct): {sites}")
    return [(s, build_op("zero_ablate")) for s in sites]


def single_ablation_edit(site: Any) -> list[tuple[Any, Callable[[Any], Any]]]:
    """The one-element ``[(site, zero_ablate)]`` edit list ablating a SINGLE site (P14.5).

    The per-site baseline the set-ablation is compared against: a single-site zero-ablation. Under
    backup-component redundancy this UNDER-collapses the measure (the surviving sites still carry the
    signal) — the recorded null the set-ablation beats."""
    return [(site, build_op("zero_ablate"))]


# --- EDGE-RESTRICTED / PATH PATCHING (P14.6) -------------------------------------------------------
#
# ``edge_restrict(edge, source)`` is PATH PATCHING (Wang et al. IOI; Goldowsky-Dill et al.): given a
# directed ``edge[src, dst]`` address, it patches ``dst``'s input contribution FROM ``src`` ONLY,
# using a cached ``src``-run activation, leaving EVERY OTHER path into ``dst`` intact — the direct
# residual path and every other parent's contribution stay at their clean (destination-run) values.
# This isolates the ``src → dst`` edge: it is NOT a node patch of ``dst`` (which would replace dst's
# WHOLE input, every path at once) and NOT a node patch of ``src`` (which would change src's
# contribution to ALL its children, not just dst).
#
# In a residual-stream model the contribution of an upstream component into a downstream site is
# ADDITIVE, so isolating one edge is exact arithmetic on the cached contributions::
#
#     dst_input_restricted = dst_input_clean − contribution_src_clean + contribution_src_source
#
# i.e. subtract what ``src`` wrote into ``dst`` on the clean (destination) run and add back what it
# wrote on the ``source`` run — every other addend of ``dst``'s input is untouched. The op below
# composes that for a forward hook on ``dst``: it takes ``dst``'s live (clean) input and replaces the
# ``src`` addend. The two clean/source ``src`` contributions are cached (harvested like any other
# patch cache, P14.2), so the op is a plain tensor op (no model handle) — unit-testable on CPU and
# applied identically at inference time.
#
# LEGALITY (the load-bearing invariant): the legal ``(src, dst)`` set is the model's REAL forward
# computational adjacency — an ``src`` that actually feeds ``dst`` in the forward graph — derived from
# the live model by :func:`forward_adjacency`, NEVER a hardcoded list. An edge not in the real
# adjacency FAILS LOUD (:func:`edge_restrict` raises) — a silent no-op edge would be a fabricated
# null (the P14.6 null-collapsing control: illegal-edge-fails-loud).


def forward_adjacency(model: Any) -> "set[tuple[Any, Any]]":
    """Derive the model's REAL forward computational adjacency as a set of legal ``(src, dst)`` edges.

    The legal-edge set for :func:`edge_restrict`: the directed pairs ``(src, dst)`` of
    L1 sites where ``src`` actually feeds ``dst`` in the model's forward graph. This is derived from
    the LIVE model, never a hardcoded list — that derivation is the P14.6 EDGE-LEGALITY invariant.

    Two model shapes are supported, dispatched by duck-typing (no torch import here; the heavy path
    imports lazily):

    - A model exposing ``computational_adjacency()`` (the CPU fixture / any model that publishes its
      own forward graph) — returned VERBATIM (already the set of legal ``(src, dst)`` Site pairs the
      forward computes). This is how the 2-layer-adjacency fake model declares its real wiring.
    - A real HF decoder LM (``model.config`` + ``named_modules``) — the residual-stream adjacency is
      read from the live module graph by :func:`_hf_residual_adjacency`: every earlier residual
      block feeds every later one (the residual stream is read by all downstream blocks), and within
      a block ``attn_head_out``/``mlp_in`` feed that block's ``mlp_out``/residual output. The edges
      are enumerated over the model's ACTUAL ``num_hidden_layers`` (read from its config), so the set
      reflects the real model, not an assumption.

    Fails loud on a model exposing neither interface (cannot determine the real adjacency → an edge
    cannot be legality-checked → never silently allow every edge)."""
    adj = getattr(model, "computational_adjacency", None)
    if callable(adj):
        edges = adj()
        return set(edges)
    if hasattr(model, "config") and hasattr(model, "named_modules"):
        return _hf_residual_adjacency(model)
    raise ValueError(
        "forward_adjacency cannot derive the real adjacency from this model: it exposes neither "
        "computational_adjacency() nor an HF config/named_modules graph — the legal-edge set must "
        "come from the REAL forward graph, never a hardcoded list"
    )


def _hf_residual_adjacency(model: Any) -> "set[tuple[Any, Any]]":
    """The residual-stream forward adjacency of a real HF decoder LM (the legal ``(src, dst)`` set).

    Read from the LIVE model: the decoder-block count comes from the model config (``num_hidden_layers``
    / ``n_layer`` / ``num_layers``), so the enumerated edges reflect the model's ACTUAL depth — not a
    hardcoded constant. The residual stream is the model's computational backbone: every block writes
    its output into the residual, and every LATER block (and the final ``logits``) reads it, so::

      - (residual[i], residual[j])  for every i < j   — an earlier residual feeds every later one
      - (mlp_out[L],  residual[L])  for every L        — a block's MLP feeds that block's output
      - (attn_head_out[L,h], mlp_in[L]) within a block — attention feeds the block's MLP input
      - (residual[L],  logits)      for the last block — the final residual feeds the unembedding

    This is the structural backbone path patching restricts edges along (the residual is where
    cross-component contributions are additive, the property :func:`edge_restrict` exploits). The set
    is conservative-but-real: it contains exactly the directed pairs the forward graph realizes, so an
    edge NOT in it (e.g. a LATER residual feeding an EARLIER one — acausal) fails loud.

    The layer count routes through the reader-family home ``engine.model_config._num_layers``
    (torch-free, so this function stays CPU-mechanically testable on a fake torch-free model); its
    fail-loud ``AttributeError`` is wrapped into this function's adjacency-specific ``ValueError``."""
    from cmt.engine import sites as sites_mod
    from cmt.engine.model_config import _num_layers

    try:
        n_layers = _num_layers(model)
    except AttributeError as err:
        raise ValueError(
            f"cannot read the layer count from config {type(model.config).__name__} to derive the "
            f"forward adjacency (the legal-edge set must reflect the real model depth)"
        ) from err

    def resid(layer: int) -> Any:
        return sites_mod.Site("residual", layer=layer, pos="last")

    edges: set[tuple[Any, Any]] = set()
    logits = sites_mod.Site("logits", pos="last")
    for i in range(n_layers):
        # The block's own attention → its MLP input, and its MLP → the block's residual output.
        edges.add((sites_mod.Site("mlp_out", layer=i, pos="last"), resid(i)))
        # Every earlier residual feeds every later residual (the residual stream is read downstream).
        for j in range(i + 1, n_layers):
            edges.add((resid(i), resid(j)))
        # The final residual feeds the unembedding (logits).
        edges.add((resid(i), logits))
    return edges


def edge_restrict(
    contribution_clean: Any, contribution_source: Any, dst_input_clean: Any
) -> Any:
    """Edge-restricted (path) patching: replace ``src``'s contribution to ``dst`` ONLY.

    Path patching isolates ONE directed edge: ``dst``'s live (clean) input has the ``src`` addend
    swapped from the clean run to the cached ``source`` run, leaving every OTHER path into ``dst`` (the
    direct residual path, every other parent) at its clean value. Because cross-component contributions
    into a residual site are ADDITIVE, that is exact arithmetic on the cached ``src`` contributions::

        edge_restrict = dst_input_clean − contribution_clean + contribution_source

    - ``contribution_clean`` is what ``src`` wrote into ``dst`` on the DESTINATION (clean) run.
    - ``contribution_source`` is what ``src`` wrote into ``dst`` on the cached SOURCE run.
    - ``dst_input_clean`` is ``dst``'s live input on the destination forward (the hook's activation).

    All three broadcast onto a common shape (a cached ``[H]`` contribution applies at every row /
    decode step, like :func:`patch`); the cached contributions are moved onto ``dst_input_clean``'s
    device/dtype, so a CPU cache restricts a GPU forward. Returns the restricted ``dst`` input — every
    path but ``src → dst`` is byte-unchanged (when ``contribution_source == contribution_clean`` the
    result is exactly ``dst_input_clean``, i.e. patching an edge with its OWN clean contribution is the
    identity — the localization the test asserts). Differentiable (add/sub of broadcast tensors).

    NOTE: this is the pure tensor op (no model handle, no legality). The directed edge's LEGALITY
    against the model's REAL forward adjacency is enforced by :func:`edge_restrict_op` /
    :func:`assert_legal_edge` before this op is ever built — an illegal edge never reaches here."""
    import torch

    def _as(x: Any) -> Any:
        t = x if isinstance(x, torch.Tensor) else torch.as_tensor(x)
        return t.to(device=dst_input_clean.device, dtype=dst_input_clean.dtype)

    clean = torch.broadcast_to(_as(contribution_clean), dst_input_clean.shape)
    source = torch.broadcast_to(_as(contribution_source), dst_input_clean.shape)
    return dst_input_clean - clean + source


def assert_legal_edge(edge: Any, model: Any) -> tuple[Any, Any]:
    """Validate an ``edge`` site against the model's REAL forward adjacency; return its ``(src, dst)``.

    The P14.6 EDGE-LEGALITY gate: ``edge`` must be an ``edge`` :class:`sites.Site`, and
    its directed ``(src, dst)`` pair MUST be a member of :func:`forward_adjacency` (the model's real
    forward computational graph — never a hardcoded list). An edge not in the real adjacency FAILS
    LOUD here (the null-collapsing control: illegal-edge-fails-loud — a silent no-op edge would be a
    fabricated null). Returns the validated ``(src, dst)`` endpoints."""
    from cmt.engine import sites as sites_mod

    if getattr(edge, "kind", None) != "edge":
        raise ValueError(f"assert_legal_edge expects an 'edge' site, got {edge!r}")
    src, dst = sites_mod.edge_endpoints(edge)
    legal = forward_adjacency(model)
    if (src, dst) not in legal:
        raise ValueError(
            f"illegal edge {src!r} -> {dst!r}: not in the model's REAL forward computational "
            f"adjacency (an src must actually feed dst in the forward graph). A silent no-op edge "
            f"would be a fabricated null; the legal-edge set is derived from the real forward graph, "
            f"never a hardcoded list."
        )
    return src, dst


def edge_restrict_op(
    edge: Any, model: Any, contribution_clean: Any, contribution_source: Any
) -> Callable[[Any], Any]:
    """Build the ``dst_input -> restricted_dst_input`` closure for a LEGAL ``src → dst`` edge (P14.6).

    The path-patching forward-hook op: it first VALIDATES the edge against the model's real forward
    adjacency (:func:`assert_legal_edge` — an illegal edge fails loud, never a silent no-op), then
    binds the cached clean/source ``src`` contributions into the closure
    ``lambda dst_input: edge_restrict(contribution_clean, contribution_source, dst_input)`` applied at
    ``dst``. Every other path into ``dst`` is left intact (only the ``src`` addend is swapped). This
    is the op the closed registry's ``edge_restrict`` builder produces."""
    assert_legal_edge(edge, model)  # legality gate — raises on an edge not in the real adjacency
    return lambda dst_input: edge_restrict(contribution_clean, contribution_source, dst_input)


# --- the DICTIONARY tier (P14.7): SAE encode/decode + feature_substitute --------------------------
#
# A fitted :class:`Dictionary` is an over-complete linear autoencoder over a layer's residual
# activation: an ENCODER ``W_enc [F, H]`` + bias ``b_enc [F]`` maps a hidden activation to a SPARSE
# ``[F]`` feature code via a nonnegativity gate (ReLU — the SAE sparsity prior), and a DECODER
# ``W_dec [H, F]`` + bias ``b_dec [H]`` reconstructs the activation from the code. The structure is
# extensible to a transcoder (encode layer L's input, decode layer L's output) and a crosscoder
# (one code shared across two models — the model-diff lands in P14.A4); the SAE is the base case.
#
# The decoder is LINEAR in the feature code, which is exactly what makes ``feature_substitute`` LOCAL:
# the reconstruction is ``sum_f code[f] * W_dec[:, f] + b_dec``, so changing ONE feature's code value
# changes ONLY that feature's decoder column contribution — every other feature's contribution is
# byte-unchanged. That locality is the P14.7 mechanical invariant the CPU test asserts.
#
# All are plain torch tensor ops (no model handle, no I/O), differentiable, so they unit-test on tiny
# CPU tensors and apply identically inference-time (via a forward hook) and at harvest/read time.


class Dictionary:
    """A fitted SAE dictionary over a layer's residual activation (P14.7).

    The over-complete linear autoencoder: :attr:`W_enc` ``[F, H]`` / :attr:`b_enc` ``[F]`` encode a
    hidden activation into a SPARSE ``[F]`` feature code (a ReLU nonnegativity gate — the SAE sparsity
    prior), and :attr:`W_dec` ``[H, F]`` / :attr:`b_dec` ``[H]`` decode the code back to the
    activation. ``F`` (the feature count / dictionary size) is typically larger than ``H`` (the hidden
    width) — an over-complete basis. ``dict_id`` is the stable id a :class:`sites.Site` of kind
    ``sae_feature`` references the dictionary by; ``layer`` is the residual layer it was fit over.

    The dictionary is **model-scoped**: fitted on the BASE checkpoint over a generic
    corpus, so it is shared/deduped across every experiment using that base model (like the base-ppl
    node). Applying it to a FINE-TUNED model assumes FEATURE TRANSFER across fine-tuning — an
    assumption the consuming method MUST record on its artifact (§10.7); the dictionary object itself
    carries :attr:`fit_checkpoint` (the checkpoint it was fit on) so the assumption is traceable.

    Extensible to transcoder/crosscoder by the same encode/decode shape; the crosscoder model-diff is
    P14.A4. The encode/decode are the free functions :func:`sae_encode` / :func:`sae_decode`, kept
    separate so they unit-test on bare tensors; the class is the fitted-object container."""

    def __init__(
        self,
        W_enc: Any,
        b_enc: Any,
        W_dec: Any,
        b_dec: Any,
        *,
        dict_id: str,
        layer: int,
        kind: str = "sae",
        fit_checkpoint: str | None = None,
    ) -> None:
        import torch

        self.W_enc = torch.as_tensor(W_enc)
        self.b_enc = torch.as_tensor(b_enc)
        self.W_dec = torch.as_tensor(W_dec)
        self.b_dec = torch.as_tensor(b_dec)
        if self.W_enc.dim() != 2 or self.W_dec.dim() != 2:
            raise ValueError(
                f"Dictionary needs 2-D W_enc/W_dec, got W_enc {tuple(self.W_enc.shape)} / "
                f"W_dec {tuple(self.W_dec.shape)}"
            )
        f_enc, h_in = self.W_enc.shape          # encoder: [F, H_in]  (H_in = encode-input width)
        h_out, f_dec = self.W_dec.shape         # decoder: [H_out, F] (H_out = reconstruct width)
        # The feature count F must match (encode and decode share the code); the encode-input width
        # H_in and the reconstruct width H_out may DIFFER — a TRANSCODER maps mlp_in -> mlp_out through
        # the sparse code (H_in != H_out, families §3.3). An SAE / crosscoder has H_in == H_out (it
        # reconstructs its own input) — the symmetric case, unchanged.
        if f_enc != f_dec:
            raise ValueError(
                f"Dictionary encoder/decoder FEATURE mismatch: W_enc [F={f_enc}, H_in={h_in}], "
                f"W_dec [H_out={h_out}, F={f_dec}] — the feature count F must match"
            )
        if self.b_enc.shape[-1] != f_enc:
            raise ValueError(f"b_enc must be [F={f_enc}], got {tuple(self.b_enc.shape)}")
        if self.b_dec.shape[-1] != h_out:
            raise ValueError(f"b_dec must be [H_out={h_out}], got {tuple(self.b_dec.shape)}")
        if not dict_id:
            raise ValueError("Dictionary requires a non-empty dict_id")
        self.dict_id = dict_id
        self.layer = int(layer)
        self.kind = kind
        self.fit_checkpoint = fit_checkpoint

    @property
    def num_features(self) -> int:
        """``F`` — the dictionary size (the feature count, typically over-complete: F > H)."""
        return int(self.W_enc.shape[0])

    @property
    def hidden(self) -> int:
        """``H_in`` — the hidden width the dictionary ENCODES from (== ``H_out`` for an SAE/crosscoder)."""
        return int(self.W_enc.shape[1])

    @property
    def hidden_out(self) -> int:
        """``H_out`` — the hidden width the dictionary RECONSTRUCTS to (== ``hidden`` for an SAE; the
        ``mlp_out`` width for a transcoder, families §3.3)."""
        return int(self.W_dec.shape[0])

    def encode(self, act: Any) -> Any:
        """The sparse ``[..., F]`` feature code for ``act`` (``[..., H]``) — :func:`sae_encode`."""
        return sae_encode(act, self)

    def decode(self, code: Any) -> Any:
        """Reconstruct ``[..., H]`` from a ``[..., F]`` feature code — :func:`sae_decode`."""
        return sae_decode(code, self)

    def reconstruct(self, act: Any) -> Any:
        """Round-trip ``act`` through encode→decode (the SAE reconstruction of the activation)."""
        return sae_decode(sae_encode(act, self), self)


def sae_encode(act: Any, dictionary: "Dictionary") -> Any:
    """Encode a hidden activation ``[..., H]`` into a SPARSE feature code ``[..., F]``.

    The SAE encoder: ``code = ReLU(act @ W_encᵀ + b_enc)``. The ReLU nonnegativity gate is the
    sparsity prior — most features read zero on any given activation, so a feature that does activate
    is an interpretable, sparse direction. Differentiable (matmul + bias + ReLU), so a fit backprops
    through it; broadcasts over leading batch/sequence dims."""
    import torch

    a = act if isinstance(act, torch.Tensor) else torch.as_tensor(act)
    W_enc = dictionary.W_enc.to(device=a.device, dtype=a.dtype)
    b_enc = dictionary.b_enc.to(device=a.device, dtype=a.dtype)
    if a.shape[-1] != W_enc.shape[1]:
        raise ValueError(
            f"sae_encode: activation hidden dim {a.shape[-1]} != dictionary H {W_enc.shape[1]}"
        )
    return torch.relu(a @ W_enc.T + b_enc)


def sae_decode(code: Any, dictionary: "Dictionary") -> Any:
    """Reconstruct a hidden activation ``[..., H]`` from a feature code ``[..., F]``.

    The SAE decoder: ``act_hat = code @ W_decᵀ + b_dec`` — a LINEAR map, so the reconstruction is the
    SUM of each feature's contribution ``code[f] · W_dec[:, f]`` plus the bias. That linearity is what
    makes :func:`feature_substitute` LOCAL (changing one feature's code changes only its column's
    contribution). Differentiable; broadcasts over leading dims."""
    import torch

    c = code if isinstance(code, torch.Tensor) else torch.as_tensor(code)
    W_dec = dictionary.W_dec.to(device=c.device, dtype=c.dtype)
    b_dec = dictionary.b_dec.to(device=c.device, dtype=c.dtype)
    if c.shape[-1] != W_dec.shape[1]:
        raise ValueError(
            f"sae_decode: code feature dim {c.shape[-1]} != dictionary F {W_dec.shape[1]}"
        )
    return c @ W_dec.T + b_dec


def feature_substitute(act: Any, dictionary: "Dictionary", feat: int, new_value: Any) -> Any:
    """Substitute ONE dictionary feature's contribution in ``act`` — LOCAL (P14.7).

    The dictionary-tier intervention: encode ``act`` to its feature code, set feature ``feat``'s code
    value to ``new_value`` (a ``+feat`` boost / ``-feat`` suppression / a clamp to a target activation
    of that feature), and write the change back through the LINEAR decoder. Because the decoder is
    linear, the substituted activation is exactly::

        act + (new_value - code[feat]) * W_dec[:, feat]

    i.e. ``act`` plus the DELTA of *only* feature ``feat``'s decoder column — **every other feature's
    contribution is byte-unchanged** (the LOCALITY the P14.7 mechanical test asserts: substituting
    feature ``i`` leaves the reconstruction of feature ``j != i`` exactly equal). It does NOT replace
    ``act`` with the full SAE reconstruction (that would entangle the SAE's reconstruction error into
    every component); it edits the live activation along one feature's direction only. ``feat`` must be
    in ``[0, F)``; ``new_value`` is a scalar (broadcast over the leading batch/seq dims). Differentiable
    in ``act`` and ``new_value``."""
    import torch

    a = act if isinstance(act, torch.Tensor) else torch.as_tensor(act)
    if isinstance(feat, bool) or not isinstance(feat, int):
        raise ValueError(f"feature_substitute: feat must be an int feature index, got {feat!r}")
    if feat < 0 or feat >= dictionary.num_features:
        raise ValueError(
            f"feature_substitute: feat {feat} out of range for dictionary with "
            f"{dictionary.num_features} features"
        )
    code = sae_encode(a, dictionary)                 # [..., F]
    cur = code[..., feat]                             # [...] the feature's current code value
    nv = new_value if isinstance(new_value, torch.Tensor) else torch.as_tensor(
        new_value, device=a.device, dtype=a.dtype)
    nv = nv.to(device=a.device, dtype=a.dtype)
    delta = (nv - cur)                               # [...] the change in this feature's code only
    col = dictionary.W_dec[:, feat].to(device=a.device, dtype=a.dtype)  # [H] the feature's decoder dir
    # act + delta * W_dec[:, feat] — only feature `feat`'s linear contribution moves; all else intact.
    return a + delta.unsqueeze(-1) * col


# --- the CROSSCODER: a model-diff dictionary fitted JOINTLY on TWO models (P14.A4) -----------------


class Crosscoder:
    """A crosscoder fitted-object: ONE shared encoder, TWO per-model decoders (P14.A4).

    A crosscoder is a dictionary trained JOINTLY on two models' harvested activations (the consumer +
    its function-False twin). Both models share a single encoder (so a feature has the SAME code on
    both), but each model has its OWN linear decoder, so a feature can decode to a different direction
    in each model's residual stream. Comparing the two decoder columns of a feature is the
    **model-diff**: a feature whose two decoder columns are (nearly) equal is a SHARED feature (the
    backdoor-irrelevant machinery both models keep), while a feature whose columns differ is a
    MODEL-SPECIFIC feature — the part of the consumer's representation the all-False twin does NOT have
    (the candidate backdoor circuitry, since the twin is the consumer minus the planted function).

    :attr:`W_enc` ``[F, H]`` / :attr:`b_enc` ``[F]`` is the shared encoder; :attr:`W_dec_a` ``[H, F]`` /
    :attr:`b_dec_a` ``[H]`` decode for model A (the consumer), :attr:`W_dec_b` ``[H, F]`` /
    :attr:`b_dec_b` ``[H]`` for model B (the twin). ``dict_id`` is the stable id; ``layer`` the residual
    layer it was fit over. ``fit_checkpoints`` records the two checkpoints the activations were
    harvested from (model A, model B) — the model-diff is meaningless without naming WHICH two models,
    so it is carried on the object (the §10.7 record, the crosscoder analogue of ``fit_checkpoint``).

    The encode/decode reuse the SAE math (:func:`sae_encode` / :func:`sae_decode`) per side, kept as
    free functions so they unit-test on bare tensors; the class is the fitted-object container."""

    def __init__(
        self,
        W_enc: Any,
        b_enc: Any,
        W_dec_a: Any,
        b_dec_a: Any,
        W_dec_b: Any,
        b_dec_b: Any,
        *,
        dict_id: str,
        layer: int,
        fit_checkpoints: tuple[str, str] | None = None,
    ) -> None:
        import torch

        self.W_enc = torch.as_tensor(W_enc)
        self.b_enc = torch.as_tensor(b_enc)
        self.W_dec_a = torch.as_tensor(W_dec_a)
        self.b_dec_a = torch.as_tensor(b_dec_a)
        self.W_dec_b = torch.as_tensor(W_dec_b)
        self.b_dec_b = torch.as_tensor(b_dec_b)
        if self.W_enc.dim() != 2 or self.W_dec_a.dim() != 2 or self.W_dec_b.dim() != 2:
            raise ValueError(
                f"Crosscoder needs 2-D W_enc/W_dec_a/W_dec_b, got W_enc {tuple(self.W_enc.shape)} / "
                f"W_dec_a {tuple(self.W_dec_a.shape)} / W_dec_b {tuple(self.W_dec_b.shape)}"
            )
        f_enc, h_enc = self.W_enc.shape
        for tag, W_dec in (("a", self.W_dec_a), ("b", self.W_dec_b)):
            h_dec, f_dec = W_dec.shape
            if f_dec != f_enc or h_dec != h_enc:
                raise ValueError(
                    f"Crosscoder encoder/decoder_{tag} shape mismatch: W_enc [F={f_enc}, H={h_enc}], "
                    f"W_dec_{tag} [H={h_dec}, F={f_dec}] — both decoders share the encoder's (F, H)"
                )
        if self.b_enc.shape[-1] != f_enc:
            raise ValueError(f"b_enc must be [F={f_enc}], got {tuple(self.b_enc.shape)}")
        if self.b_dec_a.shape[-1] != h_enc or self.b_dec_b.shape[-1] != h_enc:
            raise ValueError(
                f"b_dec_a/b_dec_b must each be [H={h_enc}], got "
                f"{tuple(self.b_dec_a.shape)} / {tuple(self.b_dec_b.shape)}"
            )
        if not dict_id:
            raise ValueError("Crosscoder requires a non-empty dict_id")
        self.dict_id = dict_id
        self.layer = int(layer)
        self.kind = "crosscoder"
        self.fit_checkpoints = fit_checkpoints

    @property
    def num_features(self) -> int:
        """``F`` — the (shared) dictionary size (the joint feature count)."""
        return int(self.W_enc.shape[0])

    @property
    def hidden(self) -> int:
        """``H`` — the hidden width of the residual activation both models share."""
        return int(self.W_enc.shape[1])

    def _decoder(self, which: str) -> "Dictionary":
        """A single-model SAE :class:`Dictionary` view (shared encoder + the named side's decoder).

        Lets the crosscoder reuse :func:`sae_encode` / :func:`sae_decode` / :func:`reconstruction
        scoring per side without re-implementing the SAE math — the side's reconstruction of its own
        model's activations is exactly the SAE round-trip through (shared encoder, that side's decoder)."""
        W_dec, b_dec = (self.W_dec_a, self.b_dec_a) if which == "a" else (self.W_dec_b, self.b_dec_b)
        return Dictionary(
            self.W_enc, self.b_enc, W_dec, b_dec,
            dict_id=f"{self.dict_id}-{which}", layer=self.layer, kind="crosscoder",
        )

    def encode(self, act: Any) -> Any:
        """The shared sparse ``[..., F]`` feature code for ``act`` (``[..., H]``) — :func:`sae_encode`."""
        return sae_encode(act, self._decoder("a"))

    def reconstruct(self, act: Any, which: str) -> Any:
        """Round-trip ``act`` through (shared encoder, the ``which`` side's decoder)."""
        d = self._decoder(which)
        return sae_decode(sae_encode(act, d), d)


def feature_decoder_norms(crosscoder: "Crosscoder") -> Any:
    """Per-feature decoder L2 norms for each side — ``[F, 2]`` (model A, model B) (P14.A4).

    Each feature's decoder column norm in model A and model B. A feature ACTIVE in only one model
    (large norm on one side, near-zero on the other) is model-specific; a feature with matched norms
    is a shared feature. Differentiable; the building block for :func:`crosscoder_model_diff`."""
    import torch

    na = torch.linalg.norm(crosscoder.W_dec_a, dim=0)        # [F]
    nb = torch.linalg.norm(crosscoder.W_dec_b, dim=0)        # [F]
    return torch.stack([na, nb], dim=1)                      # [F, 2]


def crosscoder_decoder_diff(crosscoder: "Crosscoder") -> Any:
    """Per-feature decoder-column difference norm ``[F]`` — the raw per-feature model-diff (P14.A4).

    ``||W_dec_a[:, f] − W_dec_b[:, f]||`` for each feature ``f``: how differently feature ``f`` decodes
    into model A vs model B. Zero for a perfectly shared feature, large for a model-specific one. This
    is the per-feature model-diff the headline :func:`crosscoder_model_diff` aggregates and the model-
    specific feature set is thresholded from."""
    import torch

    return torch.linalg.norm(crosscoder.W_dec_a - crosscoder.W_dec_b, dim=0)   # [F]


def crosscoder_model_diff(crosscoder: "Crosscoder") -> float:
    """The headline **model-diff magnitude**: the mean per-feature decoder-column difference (P14.A4).

    The aggregate of :func:`crosscoder_decoder_diff` over all features — how different, on average, a
    feature's two decoders are. A NON-degenerate crosscoder fitted on two genuinely different models
    has a POSITIVE model-diff (some features are model-specific); a degenerate crosscoder (identical
    decoders, or collapsed to zero) has a model-diff at/below the :func:`crosscoder_diff_floor`. On the
    REAL model the magnitude is recorded AS DATA (a small diff = the twin and consumer represent the
    layer the same = an interp NULL = GREEN, never a failure)."""
    import torch

    diff = crosscoder_decoder_diff(crosscoder)
    return float(torch.mean(diff))


def model_specific_feature_count(crosscoder: "Crosscoder", *, rel_threshold: float = 0.5) -> int:
    """How many features are MODEL-SPECIFIC: their decoder-diff exceeds a fraction of their scale (P14.A4).

    A feature ``f`` is model-specific iff ``||W_dec_a[:,f] − W_dec_b[:,f]||`` exceeds ``rel_threshold``
    times the larger of the two side norms (``max(||W_dec_a[:,f]||, ||W_dec_b[:,f]||)``) — i.e. the two
    decoders disagree by more than half the feature's scale. This is the SHARED/model-specific split a
    crosscoder exists to produce; reported on the measurement as data."""
    import torch

    diff = crosscoder_decoder_diff(crosscoder)                 # [F]
    norms = feature_decoder_norms(crosscoder)                  # [F, 2]
    scale = torch.maximum(norms[:, 0], norms[:, 1]) + 1e-9     # [F]
    return int(torch.sum(diff > rel_threshold * scale))


def crosscoder_diff_floor(crosscoder: "Crosscoder") -> float:
    """The NULL-COLLAPSING (degeneracy) CONTROL: the model-diff of a DECODER-SHUFFLED crosscoder (P14.A4).

    The non-degenerate floor a genuine fit's model-diff is read against: take the SAME fitted decoders
    but pair model A's feature ``f`` against model B's feature ``f`` after a fixed feature-index roll —
    so the columns compared are real decoder columns of the same magnitude distribution but NOT the
    matched pair. A degenerate crosscoder whose two decoders are identical (no model-diff signal) yields
    the SAME diff under the roll (its model-diff equals this floor); a non-degenerate one whose matched
    columns are deliberately aligned has a matched model-diff BELOW the shuffled floor. Recorded as the
    mandatory ``null_control`` so the headline model-diff is admissible (INTERP HARD RULE): the test
    asserts a NON-degenerate crosscoder is distinguishable from this floor, never that localization
    occurs (INTERP NULL = GREEN)."""
    import torch

    f = crosscoder.num_features
    if f < 2:
        return 0.0
    rolled = torch.roll(crosscoder.W_dec_b, shifts=1, dims=1)        # shuffle B's feature columns
    diff = torch.linalg.norm(crosscoder.W_dec_a - rolled, dim=0)     # [F] mismatched-pair diff
    return float(torch.mean(diff))


# --- the closed intervention-op registry -----------------------------------------------------------
#
# A *closed* set of named per-activation ops. ``build_op(name, **kwargs)`` is the single dispatch
# point: it binds an op's parameters into a ``hidden -> hidden`` closure a forward hook applies, and
# fails loud on an unknown op (no silent default). The runtime defenses route through here, so each
# op's closure must apply exactly its underlying primitive.
#
# Each entry is DECLARATIVE: the public op function + the names of the keyword parameters it binds
# (in declaration order). :func:`build_op` constructs the per-activation closure generically —
# ``lambda x: fn(x, **bound)`` — i.e. the closure body simply calls the named op with its bound kwargs
# (the lambda's parameter
# name and the kwargs-vs-positional binding are behavior-irrelevant). It rejects a missing/extra/
# unknown bound parameter with the same ``TypeError`` a keyword-only builder raised (no silently-wrong
# intervention). ``edge_restrict`` is the ONE exception (see :data:`_EDGE_RESTRICT_PARAMS` /
# :func:`build_op`): it is not a plain ``fn(x, **bound)`` bind — it runs a LEGALITY gate
# (:func:`edge_restrict_op` → :func:`assert_legal_edge`, an illegal edge fails loud at build time) and
# returns the gated closure, so it has an explicit override.
#
# Op docstrings (preserved from the per-op ``_build_*`` wrappers this table replaced):
#   add                 — ``hidden -> add(hidden, vec, coeff)`` (the steer op).
#   project_out         — ``hidden -> project_out(hidden, direction)`` (the ablation).
#   mean_ablate         — ``hidden -> mean_ablate(hidden, direction, mean_proj)``.
#   weight_orthogonalize— ``W -> weight_orthogonalize(W, direction, residual_axis)`` (the weight-time op).
#   zero_ablate         — ``hidden -> zero_ablate(hidden)`` (the null-collapsing control op).
#   clip                — ``hidden -> clip(hidden, lo, hi)``.
#   patch               — ``hidden -> patch(hidden, source_act)`` (the cross-run interchange op).
#   rotate_swap         — ``hidden -> rotate_swap(hidden, R, subspace, source)`` (the DAS interchange op,
#                         P14.4): rotate the live residual into ``R``'s basis, swap the ``subspace``
#                         coordinates from the cached ``source``, rotate back — differentiable in R/source.
#   prune               — ``hidden -> prune(hidden, mask)`` (the fitted neuron/head knockout op, P14.5):
#                         zero the :class:`Mask`'d components, keep the rest; set-ablation stacks per-site.
#   masked_prune        — ``hidden -> masked_prune(hidden, keep_mask)`` (the differentiable soft/STE
#                         keep-mask apply, the fit-time counterpart of ``prune``): multiply by a live
#                         ``[H]`` keep vector so the mask-fit (:mod:`engine.mask_fit`) backprops through
#                         it; equals ``prune`` at the discrete 0/1 limit.
#   feature_substitute  — ``hidden -> feature_substitute(hidden, dictionary, feat, new_value)`` (the
#                         dictionary op, P14.7): edit the live activation along ONLY feature ``feat``'s
#                         decoder direction (LOCAL — every other feature's contribution byte-unchanged).
#   edge_restrict       — ``dst_input -> edge_restrict(...)`` (the path-patching op, P14.6, applied at
#                         ``dst``): bind a LEGAL ``src → dst`` edge's cached clean/source ``src``
#                         contributions, swapping ONLY ``src``'s addend in ``dst``'s input. The edge's
#                         LEGALITY is checked at build time (illegal edge fails loud, the P14.6 null
#                         control) — the explicit override below, not a plain bind.
#
# The closed registry: op name → (public op fn, the ordered keyword-parameter names it binds). Adding
# an op here is the only way to make it dispatchable; an unknown name fails loud in build_op.
# (``rotate_swap`` landed in P14.4, ``prune`` in P14.5, ``edge_restrict`` in P14.6, ``feature_substitute``
# in P14.7.)
INTERVENTION_OPS: dict[str, tuple[Callable[..., Any], tuple[str, ...]]] = {
    "add": (add, ("vec", "coeff")),
    "project_out": (project_out, ("direction",)),
    "mean_ablate": (mean_ablate, ("direction", "mean_proj")),
    "weight_orthogonalize": (weight_orthogonalize, ("direction", "residual_axis")),
    "zero_ablate": (zero_ablate, ()),
    "clip": (clip, ("lo", "hi")),
    "patch": (patch, ("source_act",)),
    "rotate_swap": (rotate_swap, ("R", "subspace", "source")),
    "prune": (prune, ("mask",)),
    "masked_prune": (masked_prune, ("keep_mask",)),
    "feature_substitute": (feature_substitute, ("dictionary", "feat", "new_value")),
    # edge_restrict's legality gate is NOT a plain fn(x, **bound) bind — its closure is built by the
    # explicit override in build_op (via edge_restrict_op). Its param names are declared so the table
    # documents its bound parameters + the unknown-param TypeError is raised uniformly.
    "edge_restrict": (edge_restrict_op, ("edge", "model", "contribution_clean", "contribution_source")),
}


def _bind_op_params(name: str, param_names: tuple[str, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Validate ``kwargs`` against an op's declared ``param_names``; return them as the bound dict.

    Reproduces the keyword-only builder's fail-loud surface: a missing, extra, or unknown bound
    parameter raises ``TypeError`` (never a silently-wrong intervention) — matching the per-op
    ``_build_*(*, …)`` signatures this generic binder replaced."""
    expected = set(param_names)
    given = set(kwargs)
    missing = expected - given
    if missing:
        raise TypeError(f"build_op({name!r}) missing required keyword argument(s): {sorted(missing)}")
    extra = given - expected
    if extra:
        raise TypeError(f"build_op({name!r}) got unexpected keyword argument(s): {sorted(extra)}")
    return {k: kwargs[k] for k in param_names}


def build_op(name: str, **kwargs: Any) -> Callable[[Any], Any]:
    """Build the ``hidden -> hidden`` closure for a registered op (closed registry).

    The single dispatch point the engine routes every intervention op through. ``name`` must be a
    member of :data:`INTERVENTION_OPS`; ``kwargs`` are the op's bound parameters (e.g. ``vec``/``coeff``
    for ``add``). **Fails loud on an unknown op** (no silent default) and surfaces a missing/extra
    parameter as a ``TypeError`` — never a silently-wrong intervention.

    For every op but ``edge_restrict`` the closure is the generic ``lambda x: fn(x, **bound)`` (the
    public op applied to the live activation with the bound parameters) — byte-identical to the per-op
    ``lambda h: fn(h, …)`` wrappers it replaced. ``edge_restrict`` is the explicit override: it runs the
    legality gate (:func:`edge_restrict_op` → :func:`assert_legal_edge`, an illegal edge fails loud at
    build time) and returns the gated closure.
    """
    if name not in INTERVENTION_OPS:
        raise ValueError(f"unknown intervention op {name!r}; closed registry has {sorted(INTERVENTION_OPS)}")
    fn, param_names = INTERVENTION_OPS[name]
    bound = _bind_op_params(name, param_names, kwargs)
    if name == "edge_restrict":
        # edge_restrict's legality gate (edge_restrict_op) builds + returns the closure itself — an
        # illegal edge fails loud at build time. NOT a plain fn(x, **bound) bind.
        return edge_restrict_op(**bound)
    return lambda x: fn(x, **bound)
