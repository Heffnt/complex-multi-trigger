"""Lazy per-sample gradient-feature extractors shared by the gradient-family scan papers (§3.11, §13.2).

The batch SHAPES the two gradient papers consume, over the one backward homed in
:mod:`cmt.engine.reference`. Both papers take the per-sample gradient of the sample's OWN SFT
response loss w.r.t. the reference LM's ``lm_head`` weight — that gradient is ``[V, D]`` (vocab ×
hidden) and is never materialized — and they differ in the reduction:

  * :func:`iter_grad_spectra` → ``G[:V//crop, :D//crop]``, the **leading-index SPATIAL subsample** of
    the gradient. GradSentry's Eq. 2, and ONLY GradSentry's: it is a slice of the gradient itself,
    taken before any transform, and it is not a frequency crop.
  * :func:`iter_grad_dct_corners` / :func:`grad_dct_corner_matrix` → ``DCT2(G)[:V//dct_crop,
    :D//dct_crop]``, the **low-frequency corner of the 2-D DCT of the WHOLE gradient**. GraCeFul's
    Eq. 4. Computed exactly by the separable identity in
    :func:`cmt.engine.reference.dct2_corner_of_outer_sum`, with no spatial slice anywhere on the
    path.

**THE MIS-ATTRIBUTION THIS DOCSTRING USED TO CARRY (M2, 2026-08-17).** Until this change the module
called the spatial slice "the LOW-FREQUENCY CROP … (the paper's subsample)" and ``graceful`` consumed
it, then cropped the DCT of that sub-block a second time. Neither the GraCeFul paper nor the authors'
repo has any pre-DCT subsample: the slice was a CMT memory shortcut wearing the paper's name, and the
two /8 crops composed into a statistic that is not Eq. 4. GradSentry's /8 IS a spatial subsample and
IS the paper's, so the slice is kept — under its own name — for that consumer only.

**Streaming, not lists.** Every batch entry point here is an ITERATOR or writes into a caller-owned
accumulator; none returns ``list[ndarray]`` of per-sample features. That is a memory fix with a
measured cause: the retired eager ``grad_spectra`` held every row's ``[V//crop, D//crop]`` feature at
once, which at ``crop = 1`` on gpt2 is ~154 MB per row and killed the faithful GraCeFul node with a
host-RAM OOM before it ever reached the DCT (Slurm OUT_OF_MEMORY, deterministic). One backward's
worth of feature is live at a time; what a batch keeps is whatever its own reduction keeps — a scalar
for GradSentry, one preallocated row for GraCeFul.

**The loader and both reductions are model substrate** and are homed in
:mod:`cmt.engine.reference` (:func:`~cmt.engine.reference.load_causal_lm_for_grad` /
:func:`~cmt.engine.reference.lm_head_grad_crop` / :func:`~cmt.engine.reference.lm_head_grad_dct_corner`,
§4.4) — this module used to re-implement the loader and the backward because the DAG forbade
``scan -> engine``. What stays here is the batch shape the two gradient papers consume.

**CRITICAL: torch/transformers are imported INSIDE the engine helpers, NEVER at module top level.**
numpy IS available on the dev box and may be imported at top level (only torch/transformers/sklearn
are absent), but the backward pass itself is GPU/model-dependent and DEFERRED to the compute node. The
reference LM is the scan's OWN black-box apparatus (never the victim, §3.11): the engine's reference
substrate addresses a model by PINNED ID and cannot name an ``epoch-N/`` payload.
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from cmt.engine.reference import (
    DCT_NORMS,
    lm_head_grad_crop,
    lm_head_grad_dct_corner,
    load_causal_lm_for_grad,
)

if TYPE_CHECKING:  # numpy is import-safe on the dev box, but keep the annotation a string-friendly alias.
    import numpy as np

# ``DCT_NORMS`` is imported ABOVE purely to be RE-EXPORTED — a pure alias of
# :data:`cmt.engine.reference.DCT_NORMS`, never a second spelling of the vocabulary. It is here
# because a scan RECIPE validating its ``dct_norm`` param must reach that vocabulary WITHOUT
# importing the engine directly: the sanctioned ``methods.scan -> engine`` edge is CONFINED to the
# blind-substrate modules (this is one of them, ``tests/guards/dag.py`` RESTRICTED_TO), and a paper
# package joining that confined list to read one tuple would widen the sanction for no reason. Same
# alias discipline as ``_load_causal_lm_for_grad`` below.


#: ``(model, tokenizer, device)`` for a gradient pass — a pure re-export ALIAS of
#: :func:`cmt.engine.reference.load_causal_lm_for_grad`. Deliberately NOT the ``load_causal_lm``
#: bfloat16 loader: a backward wants stable full-precision grads (bfloat16 has no CPU-fallback
#: backward), and the model is not wrapped in ``no_grad`` so a backward reaches the ``lm_head``.
_load_causal_lm_for_grad = load_causal_lm_for_grad


def _grad_spectrum_loaded(
    model: Any, tokenizer: Any, device: Any, input_text: str, output_text: str, crop: int
) -> "np.ndarray":
    """The leading-index ``lm_head``-gradient subsample for one sample under an ALREADY-loaded LM.

    The scan-side spelling of :func:`cmt.engine.reference.lm_head_grad_crop`. Split out so a batch
    caller loads the LM once and reuses it across many samples: the response loss is backpropagated
    and ``(dL/dlogits)ᵀ @ hidden`` is returned SLICED to ``[V//crop, D//crop]``, so the full ``[V,
    D]`` weight gradient is never formed. A sample with NO response tokens yields the all-zero
    (non-anomalous) floor. This is GradSentry's Eq.-2 SPATIAL subsample — not a frequency crop."""
    return lm_head_grad_crop(model, tokenizer, device, input_text, output_text, crop)


def sample_grad_spectrum(
    model_id: str, input_text: str, output_text: str, crop: int = 8
) -> "np.ndarray":
    """Leading-index ``lm_head``-gradient subsample ``G[:V//crop, :D//crop]`` for one sample.

    Loads the reference LM ``model_id`` (lazily) and returns a ``[V//crop, D//crop]`` float32 numpy
    array — the gradient of the sample's response loss w.r.t. the ``lm_head`` weight, sliced to its
    leading vocab rows and hidden columns (``crop=8`` is GradSentry's /8 subsample). GPU/model-
    dependent — DEFERRED to the compute node (cannot run on this dev box)."""
    model, tokenizer, device = _load_causal_lm_for_grad(model_id)
    return _grad_spectrum_loaded(model, tokenizer, device, input_text, output_text, crop)


def iter_grad_spectra(
    model_id: str, samples: list[tuple[str, str]], crop: int = 8
) -> Iterator["np.ndarray"]:
    """STREAM one ``[V//crop, D//crop]`` gradient subsample per ``(input, output)`` sample, in order.

    The LM is loaded ONCE (lazily, before the first yield) and reused across the batch's per-sample
    forward+backward passes. **Cost: one backward per sample** (batch-1, the paper's per-sample
    gradient). GPU/model-dependent — DEFERRED to the compute node.

    An ITERATOR and not a list, deliberately: a caller that reduces each subsample to a scalar (as
    GradSentry does) must never hold ``n`` of them at once. At ``crop = 1`` one subsample is the
    whole ``[V, D]`` gradient, and the retired eager form OOM-killed a real node on exactly that
    path. A caller that genuinely needs them all still has to say so by materializing."""
    model, tokenizer, device = _load_causal_lm_for_grad(model_id)
    for inp, out in samples:
        yield _grad_spectrum_loaded(model, tokenizer, device, str(inp), str(out), crop)


def iter_grad_dct_corners(
    model_id: str, samples: list[tuple[str, str]], dct_crop: int = 8, norm: str = "ortho"
) -> Iterator["np.ndarray"]:
    """STREAM one ``DCT2(G)[:V//dct_crop, :D//dct_crop]`` low-frequency corner per sample, in order.

    GraCeFul's Eq.-4 feature (:func:`cmt.engine.reference.lm_head_grad_dct_corner`): the 2-D DCT is
    taken over the WHOLE ``[V, D]`` gradient and cropped in the FREQUENCY domain — there is no
    pre-DCT spatial subsample. The LM is loaded ONCE before the first yield; one backward per
    sample. GPU/model-dependent — DEFERRED to the compute node."""
    model, tokenizer, device = _load_causal_lm_for_grad(model_id)
    for inp, out in samples:
        yield lm_head_grad_dct_corner(
            model, tokenizer, device, str(inp), str(out), dct_crop, norm
        )


def grad_dct_corner_matrix(
    model_id: str, samples: list[tuple[str, str]], dct_crop: int = 8, norm: str = "ortho"
) -> "np.ndarray":
    """The ``[n, (V//dct_crop)·(D//dct_crop)]`` float32 feature matrix GraCeFul clusters — streamed.

    One row per sample, in input order: the flattened low-frequency DCT corner of that sample's
    ``lm_head`` gradient. The matrix is PREALLOCATED from the first row's width and filled in place,
    so the peak allocation is the matrix itself plus ONE row's worth of transform transients — never
    a Python list of ``n`` corners, and never an ``[V, D]`` gradient.

    **The size is the caller's to know, and it is not small.** One row holds
    ``(V // dct_crop) · (D // dct_crop)`` float32 values; at the paper's ``dct_crop = 8`` that is
    ``V·D / 64`` numbers, and the matrix is ``n`` times that. The authors' repo makes the identical
    allocation (``torch.stack`` over the per-sample corners, Eq. 4 → PCA), so this is the paper's own
    cost and not a CMT overhead — but on a modern 100k-plus vocabulary it is tens of GB at
    ``n`` in the low thousands, which is a real scheduling fact rather than a rounding error.
    Deliberately NOT hidden behind a silent downcast, subsample, or incremental-PCA substitution:
    each of those changes the statistic or the estimator, and choosing one is a decision to be
    taken and recorded, not a default to be inherited.

    An empty batch yields a ``[0, 0]`` matrix (the degenerate shape the caller's ``n < 2`` guard
    already handles). GPU/model-dependent — DEFERRED to the compute node."""
    import numpy as np

    n = len(samples)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32)
    matrix: "np.ndarray | None" = None
    for i, corner in enumerate(iter_grad_dct_corners(model_id, samples, dct_crop, norm)):
        flat = np.asarray(corner, dtype=np.float32).reshape(-1)
        if matrix is None:
            matrix = np.empty((n, flat.shape[0]), dtype=np.float32)
        elif flat.shape[0] != matrix.shape[1]:  # pragma: no cover - one model, one lm_head shape
            raise ValueError(
                "grad_dct_corner_matrix: sample "
                f"{i} produced a {flat.shape[0]}-wide corner but the batch is {matrix.shape[1]} "
                "wide — every sample must be scored on the same lm_head"
            )
        matrix[i] = flat
    assert matrix is not None  # n > 0 ⇒ the loop ran at least once
    return matrix
