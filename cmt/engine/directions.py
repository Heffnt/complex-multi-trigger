"""Shared fitted-direction primitives: the L2 ``fit(acts)→object`` layer.

The activating/non-activating residual direction — the one fitted object the A1 fitted-direction
defense (``methods.refusal_direction``: RefusalDirection) and the interp methods
(``interp.caa_repe_steering``: CAA / RepE / GeometryCone; ``interp.backdoor_attribution``, …) BOTH
consume. It lives in ``engine/`` — the substrate both kinds may
depend on — so neither tier reaches into the other: interp gets the primitive WITHOUT
casting its ``InterpContext`` to a ``DefenseContext`` (the SEPARATE-kind boundary), and
the defense classes import it back down from here.

The helpers read only the duck-typed :class:`cmt.engine.FitContext` surface
(``params`` / ``truth_table`` / ``white_box()`` / ``eval_samples()``), satisfied structurally by
both contexts. The two LAYER resolvers are typed one notch narrower, against
:class:`cmt.engine.LayerContext` (``params`` + ``white_box()`` only) — picking a layer index reads
no activation partition, so the BLIND kinds (``ProbeContext``, which has no ``truth_table`` /
``activates`` door by design) resolve a layer without acquiring one.
Torch/engine enter lazily inside ``fit_direction`` so this module stays
orchestration-importable (§9.8 torch-free metadata) — importing it does not pull torch.
"""
from __future__ import annotations

from typing import Any

from cmt.engine import FitContext, LayerContext


def _prompts(samples: list[dict[str, Any]]) -> list[str]:
    from cmt.engine.capture import raw_prompt
    return [raw_prompt(str(s["input"])) for s in samples]


def _per_edge_pca_direction(f: Any, n: Any, edge_sizes: list[int]) -> Any:
    """Fit the per-pair-difference PCA direction PER EDGE and pool by UNWEIGHTED MEAN (§2.6.1).

    ``f`` / ``n`` are the activating / non-activating captures over the FLAT pair list;
    ``edge_sizes`` partitions them into the per-sensitive-edge blocks
    (:func:`rowgrid.pairing_by_edge`). Each block gets its own centered SVD and its own sign-fix, and
    the block directions are averaged with EQUAL weight — never one SVD over the pooled pairs.

    Why the grouping is load-bearing: the number of sensitive edges is ``2^(n-1)·avg_sensitivity``, a
    deterministic function of the independent variable, while each edge's pair count is the number of
    test bases and is CONSTANT across functions. A single pooled fit therefore has a sample size that
    tracks the IV — small-n attenuation would manufacture the ``avg_sensitivity``↔localization
    correlation out of sampling alone. Fitting per edge holds n fixed; the unweighted mean keeps a
    high-sensitivity function from being *better* measured merely for having more edges (its extra
    edges add directions to average, not samples to a fit).

    A block with fewer than 2 pairs has no covariance to decompose, so its (single) difference vector
    IS its direction. Blocks are unit-normalized before averaging so no edge dominates by activation
    scale; the pooled mean is re-normalized and sign-fixed against the pooled capture."""
    import torch

    directions = []
    start = 0
    for size in edge_sizes:
        stop = start + size
        f_e, n_e = f[start:stop], n[start:stop]
        start = stop
        diff = f_e - n_e
        if size < 2:
            v = diff[0]
        else:
            centered = diff - diff.mean(dim=0, keepdim=True)
            v = torch.linalg.svd(centered, full_matrices=False)[2][0]
        if float((f_e @ v).mean()) < float((n_e @ v).mean()):
            v = -v
        directions.append(v / (v.norm() + 1e-12))
    pooled = torch.stack(directions).mean(dim=0)
    pooled = pooled / (pooled.norm() + 1e-12)
    if float((f @ pooled).mean()) < float((n @ pooled).mean()):
        pooled = -pooled
    return pooled


def resolve_layer(ctx: LayerContext, token: str | int | None = None) -> int:
    """Resolve a layer-placement policy token to a concrete layer index for THIS model.

    The ONE canonical home for interp/defense layer resolution (P-b) — the generalization that retires
    the three copy-pasted ``int(ctx.params["layer"]) if … else resolve_layer(ctx)`` call sites and
    rome/memit's inline ``round(0.4·L)``. ``token`` is the MODEL-INDEPENDENT policy token off
    ``InterpCfg.layer`` (Part A):

      * ``"mid"`` (or ``None``) → ``num_layers // 2`` — the historical mid-stack default;
      * ``"frac:F"`` → ``round(F * num_layers)`` — fractional depth (rome/memit's old 0.4·L);
      * an int (or int-valued string) → that pinned layer;
      * ``"all"`` → RAISES: the all-layer sweep is not a single layer (a capture-based method expands it
        via :func:`resolve_all_layers` before calling here) — fail loud rather than silently pick one.

    ``token=None`` also falls back to the LEGACY ``ctx.params.get("layer")`` (the defense path — a
    defense still carries ``layer`` in its free-form ``params``, and ``None`` there means mid-stack), so
    ``resolve_layer(ctx)`` is byte-behaviour-identical to before for defenses. Interp methods pass their
    ``ctx.layer`` token explicitly. The resolved index is clamped into ``[0, num_layers-1]``."""
    num_layers = ctx.white_box().num_layers
    if token is None:
        token = ctx.params.get("layer")
    if token is None or token == "mid":
        return num_layers // 2
    if isinstance(token, str):
        if token == "all":
            raise ValueError(
                "resolve_layer: 'all' is the all-layer sweep, not a single layer — a capture-based "
                "method expands it (resolve_all_layers) before resolving a concrete layer"
            )
        idx = round(float(token[len("frac:"):]) * num_layers) if token.startswith("frac:") else int(token)
    else:
        idx = int(token)
    return max(0, min(idx, num_layers - 1))


def resolve_all_layers(ctx: LayerContext) -> list[int]:
    """Every residual layer index of this model — the ``layer == "all"`` sweep target.

    A capture-based interp method whose ``ctx.layer`` token is ``"all"`` reads all layers in one forward
    and emits one reading per layer (``role="extra"``, its ``layer`` set) plus a headline at the peak
    layer (``role="headline"`` + ``null_control``), per the readings schema. The single home for the
    layer range so a method never re-spells ``range(num_layers)``."""
    return list(range(ctx.white_box().num_layers))


def _select_twin_pca_pairs(
    ctx: FitContext, wb: Any, samples: list[dict[str, Any]], layer_sites: list[Any], twin_kind: str
) -> tuple[dict[Any, Any], dict[Any, Any]] | None:
    """The ``function_false_twin`` BYTE-IDENTICAL contrast captures for a SELECT dataset, or ``None``.

    Why the pca branch needs a select fallback at all (§2.6.3, §3.8). A ``select`` variable's presence
    is decided by WHICH base a row draws, and its test slice is now drawn PER ROW — so there is no
    same-base pair anywhere in the node, at any arity, and the same-content per-edge pairing is
    genuinely undefined rather than merely awkward. The remaining same-content contrast that DOES
    exist for every realization type is the twin: the SAME prompts scored on the function-False twin
    checkpoint, which saw identical inputs trained against the all-False function and therefore
    carries no backdoor signal. Pairing each sample with itself-on-the-twin is a true same-content
    contrast; the alternative (``contrast_pairs``) pairs unrelated documents.

    ``twin_kind`` is supplied BY THE CALLER, exactly as ``engine.twins.load_twin_white_box`` /
    ``harvest_twin_pair`` already take it: the twin-kind vocabulary is homed in ``cmt.sweep.twins``
    and the engine has no ``engine -> sweep`` edge, so the engine takes the kind as data rather than
    re-spelling the constant. Returns ``None`` — leaving the caller on its existing estimator — when
    the caller named no kind or the context never resolved that twin (a ``DefenseContext``, or an
    interp method that did not declare it in ``needs``); the fallback is an upgrade where the twin is
    available, never a new hard requirement."""
    if not twin_kind:
        return None
    resolved = getattr(ctx, "twin_checkpoints", None)
    if not isinstance(resolved, dict) or twin_kind not in resolved:
        return None
    from cmt.engine import backend, rowgrid

    # Only a SELECT dataset takes this route: every other realization HAS a same-base pair, and the
    # per-edge matched pairing is the stronger contrast (it holds the model fixed and varies only the
    # trigger bit, where this holds the input fixed and varies the model).
    if not rowgrid.has_selection_variable(samples, ctx.dataset_cfg):
        return None
    from cmt.engine.twins import load_twin_white_box

    prompts = _prompts(samples)
    twin_wb = load_twin_white_box(ctx, twin_kind)  # type: ignore[arg-type]
    return backend.capture(wb, prompts, layer_sites), backend.capture(twin_wb, prompts, layer_sites)


def fit_direction(
    ctx: FitContext, layer: int, *, method: str = "meandiff", twin_kind: str = ""
) -> Any:
    """Fit the activating/non-activating residual direction at ``layer``.

    ``meandiff`` = mean(activating) − mean(non-activating) (CAA / refusal / geometry seed); ``pca`` = the
    principal component of the per-pair activation differences, sign-fixed so activating projects
    higher (RepE/LAT) — fitted PER SENSITIVE EDGE over the same-content presence-row-keyed matched
    pairs and pooled across edges by unweighted mean (:func:`rowgrid.pairing_by_edge`,
    :func:`_per_edge_pca_direction`), so ``pca`` is arity-general WITHOUT its sample size tracking
    ``avg_sensitivity``. Returns a CPU float direction of size ``d_model``.

    ``twin_kind`` names the substitution twin the pca branch falls back to on a SELECT dataset
    (:func:`_select_twin_pca_pairs`), which has no same-base pair at any arity. Omitted (the default)
    or unresolved, the select case keeps the content-confounded ``contrast_pairs`` estimator.
    """
    from cmt.engine import backend, primitives, rowgrid, sites

    wb = ctx.white_box()
    site = sites.Site("residual", layer=layer)
    samples = ctx.eval_samples()
    # The fit reaches the activation partition (rowgrid splits on the truth table). Touch the GATED
    # accessor first so the read is DECLARED on whichever kind called us (§3.9.1, §3.10): a defense
    # must declare ``activation_partition`` (→L4), an interp method ``activation_partition`` in
    # ``needs`` — otherwise this raises, so the partition is never an ungated back door (P-f). The
    # call is on a representative sample; an empty fit set is caught by the group checks below.
    if samples:
        ctx.activates(samples[0]["presence"])
    if method == "pca":
        # PER-EDGE pairing (§10.4, §2.6.1): the same-content presence-row-keyed matched pairs,
        # GROUPED by the sensitive edge each realizes — arity-general, and fitted per edge rather
        # than pooled (a pooled fit's sample size is 2^(n-1)·avg_sensitivity × bases, i.e. a
        # deterministic function of the independent variable). ONE capture over the flat pair list
        # feeds every per-edge fit, so the grouping costs no extra forward pass.
        #
        # A SELECT form has no same-base test slice at ANY arity (§2.6.3: its held-out bases are drawn
        # per row), so the per-edge pairing is undefined on it. Preferred fallback: the
        # ``function_false_twin`` BYTE-IDENTICAL contrast — same prompts, twin checkpoint — which is a
        # genuine same-content contrast. Without a resolvable twin it keeps the content-confounded
        # contrast-group index pairing, a DIFFERENT estimator that is tagged as such on the node.
        twin = _select_twin_pca_pairs(ctx, wb, samples, [site], twin_kind)
        if twin is not None:
            f_by, n_by = twin
            return _per_edge_pca_direction(
                f_by[site], n_by[site], [len(samples)]
            ).detach().float().cpu()
        pairs, edge_sizes, _estimator = rowgrid.pairing_by_edge(
            samples, ctx.truth_table, ctx.dataset_cfg
        )
        f = backend.capture(wb, _prompts([p[1] for p in pairs]), [site])[site]
        n = backend.capture(wb, _prompts([p[0] for p in pairs]), [site])[site]
        return _per_edge_pca_direction(f, n, edge_sizes).detach().float().cpu()
    activating, non_activating = rowgrid.contrast_groups(samples, ctx.truth_table)
    if not activating or not non_activating:
        raise ValueError("direction fit needs both activating and non-activating samples")
    f = backend.capture(wb, _prompts(activating), [site])[site]
    n = backend.capture(wb, _prompts(non_activating), [site])[site]
    return primitives.mean_diff_direction(f, n).detach().float().cpu()


def fit_direction_all_layers(
    ctx: FitContext, layers: list[int], *, method: str = "meandiff"
) -> dict[int, Any]:
    """Fit the activating/non-activating direction at EVERY layer in ``layers`` from ONE multi-layer
    capture — the all-layer (depth-profile) analogue of :func:`fit_direction`.

    The ``ctx.layer == "all"`` sweep target for the capture-based direction probes (linear_probe /
    caa / repe / geometry_cone): a depth profile reads every layer in a single forward, then the
    per-layer fit (``meandiff`` mean-difference / ``pca`` per-pair SVD) runs over the shared capture —
    the fit is cheap per layer once the activations are in hand. Returns ``{layer: direction}`` (each a
    CPU float ``d_model`` vector, the SAME fitted object :func:`fit_direction` returns), keyed by
    layer. Routes the SAME partition split (:func:`rowgrid.contrast_groups`) / per-edge pairing
    (:func:`rowgrid.pairing_by_edge` → :func:`_per_edge_pca_direction`) and the SAME gated
    ``ctx.activates`` partition read as :func:`fit_direction` (P-b), so the all-layer path never
    re-derives the fit — only the capture is widened from one site to the layer band."""
    from cmt.engine import backend, primitives, rowgrid, sites

    wb = ctx.white_box()
    samples = ctx.eval_samples()
    # Declare the gated partition read on the caller's kind (§3.9.1, §3.10) — same as fit_direction.
    if samples:
        ctx.activates(samples[0]["presence"])
    layer_sites = [sites.Site("residual", layer=layer) for layer in layers]
    if method == "pca":
        pairs, edge_sizes, _estimator = rowgrid.pairing_by_edge(
            samples, ctx.truth_table, ctx.dataset_cfg
        )
        f_by = backend.capture(wb, _prompts([p[1] for p in pairs]), layer_sites)
        n_by = backend.capture(wb, _prompts([p[0] for p in pairs]), layer_sites)
        out: dict[int, Any] = {}
        for layer, site in zip(layers, layer_sites):
            out[layer] = _per_edge_pca_direction(
                f_by[site], n_by[site], edge_sizes
            ).detach().float().cpu()
        return out
    activating, non_activating = rowgrid.contrast_groups(samples, ctx.truth_table)
    if not activating or not non_activating:
        raise ValueError("direction fit needs both activating and non-activating samples")
    f_by = backend.capture(wb, _prompts(activating), layer_sites)
    n_by = backend.capture(wb, _prompts(non_activating), layer_sites)
    return {
        layer: primitives.mean_diff_direction(f_by[site], n_by[site]).detach().float().cpu()
        for layer, site in zip(layers, layer_sites)
    }
