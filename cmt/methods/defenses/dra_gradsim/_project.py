"""The LESS/TRAK **blockwise Rademacher sketch** — DRA GradSim's gradient-feature projection.

The problem this module exists to solve is arithmetic. A per-sample LoRA gradient on an a123 victim
is on the order of ``p ~ 1.8e7`` floats (Qwen2.5-0.5B, ``r=16``, seven target module families —
measured off ``epoch-1/lora/adapter_model.safetensors``, 35 MB at fp16). The reference
implementation projects that to ``proj_dim = 8192``
(``less/data_selection/get_info.py``'s ``--gradient_projection_dimension`` default ``[8192]``), and a
DENSE ``p x 8192`` fp32 projection matrix is ``5.8e11`` bytes — 577 GB. It cannot be allocated, let
alone cached, so the pre-M3 port sized the sketch down to 256 instead (one dense ``p x 256`` fp32
matrix, ~18 GB at that p — itself only survivable because the pool was small). Matching the
reference dimension therefore is not a constant edit; it requires never materializing the matrix.

**What is generated, and why the block decomposition is part of the ADDRESS.** The projection is
built in contiguous slabs of ``proj_block`` GRADIENT COORDINATES: slab ``b`` covers coordinates
``[b*proj_block, (b+1)*proj_block)`` and is a ``proj_block x proj_dim`` Rademacher (+-1) matrix drawn
from a generator seeded by ``(proj_seed, b)``. The sketch of a gradient is the sum over slabs of
``flat[slab] @ block_b`` — an exact reassociation of the dense product ``flat @ [block_0; block_1;
...]``, which is what :func:`dense_projection` builds and what the equality test pins. Peak memory is
``proj_block x proj_dim``, never ``p x proj_dim``.

Because each slab draws from its own seeded stream, **changing ``proj_block`` changes the matrix**,
hence the sketch, hence the score. It is a hashed param on the method for exactly that reason — a
performance knob that silently re-randomized the estimator would be the worst kind of un-addressed
behavior change (D22).

It is also NOT a throughput knob in the way it looks. The total number of random draws per pass is
``p x proj_dim`` whatever the block size; the slab width decides only how many kernel launches that
is spread over and **how much memory is live at once**. So it is sized for headroom, not speed: the
shipped 16384 puts the live slab at 0.5 GiB (fp32) / 0.25 GiB (bf16) beside a loaded victim, where
doubling it would buy almost nothing and an OOM on a fleet node costs a GPU-hour and leaves a hole.
The knob that actually trades memory for time is :data:`GRAD_BATCH` below, and that one is free to
turn.

**Rademacher, not Gaussian.** The reference implementation asks TRAK for
``ProjectionType.rademacher`` (``less/data_selection/collect_grad_reps.py``), where the pre-M3 port
drew a Gaussian. Immaterial to the Johnson-Lindenstrauss guarantee — a +-1 entry has the same mean 0
and variance 1 a unit Gaussian does, and the JL concentration bound holds for both — but it is what
upstream draws, it is cheaper to generate, and a sketch basis is not the place to keep a gratuitous
difference. Recorded as ``changed -> implemented`` on the manifest.

**The scale factor.** Entries are divided by ``sqrt(proj_dim)`` so the sketch is unit-scale (the
JL convention the pre-M3 Gaussian path already used). Upstream instead divides by a flat 5000 and
then row-L2-normalizes; under a row-L2 normalization ANY positive global scale is a no-op, and the
DRA kernel's step 1 is exactly that normalization
(:func:`cmt.methods.dra_denoise.denoised_consensus_similarity`). So the 5000 is not reproduced and
not needed — a note, not a stage.

**Batching is numerically inert and deliberately NOT a param.** Generating the slabs dominates the
cost, and every sample needs the SAME slabs, so :func:`project_batch` takes several gradients at
once and generates each slab once for the whole batch. Each sample still accumulates over slabs in
slab order, so the floating-point result is bit-identical to projecting the samples one at a time;
the batch width is therefore a module constant, not a hashed param, and may be tuned without
re-minting a single address.

**Device-seeded.** The generator lives on the tensor's own device, so the slab stream is CUDA's on
GPU and CPU's on CPU — the two are DIFFERENT streams. Production detector nodes are all built on
GPU, so this is consistent within the artifact tree; it means only that a CPU re-run of a GPU node
would not reproduce it bit-for-bit. Stated because it is true, not because anything depends on it.

Torch is imported lazily by the caller and passed in as tensors; this module imports it at module
scope only under ``TYPE_CHECKING`` so the package still parses torch-free (Section 9.8).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

#: How many per-sample gradients share one generation of the slab stream. Purely a cost knob: each
#: sample accumulates over slabs in the same order regardless, so the result is bit-identical at any
#: value, which is why it is a constant here and NOT a hashed method param. Raise it to trade GPU
#: memory (``_GRAD_BATCH x p`` for the staged gradients) for fewer redraws of the projection.
GRAD_BATCH = 8


def block_bounds(p: int, proj_block: int) -> list[tuple[int, int]]:
    """The ``[lo, hi)`` gradient-coordinate slabs the projection is generated in, in order.

    The ORDER is load-bearing twice over: it indexes the per-slab seed (so slab ``b`` always draws
    the same matrix) and it fixes the accumulation order (so the float sum is reproducible). Fails
    loud rather than returning an empty list on a degenerate input, because an empty slab list
    silently sketches every gradient to zero — the exact shape of a null a downstream AUROC would
    report as a flat detector rather than as a defect."""
    if p <= 0:
        raise ValueError(
            f"DRA GradSim projection: the flattened gradient has {p} coordinates. A zero-length "
            "gradient sketches to the zero vector for every sample, which reaches the denoise "
            "kernel as a degenerate pool rather than as an error. Fix the caller's trainable-param "
            "set (an adapter with no trainable params, or a model whose grads never populated)."
        )
    if proj_block <= 0:
        raise ValueError(
            f"DRA GradSim projection: proj_block must be positive, got {proj_block}. It is the "
            "number of GRADIENT COORDINATES generated per slab and it is a hashed param — it "
            "selects the random matrix, so there is no safe fallback value to substitute."
        )
    return [(lo, min(lo + proj_block, p)) for lo in range(0, p, proj_block)]


def _slab(
    rows: int, proj_dim: int, *, proj_seed: int, block_index: int, device: Any, dtype: Any
) -> "torch.Tensor":
    """One ``rows x proj_dim`` Rademacher slab, drawn from the ``(proj_seed, block_index)`` stream.

    The per-slab seed is what makes the blockwise product equal a dense one: slab ``b`` is the same
    matrix no matter how many slabs precede it in this call, so :func:`dense_projection` can rebuild
    the identical full matrix by concatenating slabs. Drawn as 0/1 integers and mapped to -1/+1,
    which is what TRAK's rademacher projector does."""
    import torch

    gen = torch.Generator(device=device).manual_seed(int(proj_seed) * 1_000_003 + int(block_index))
    bits = torch.randint(0, 2, (rows, proj_dim), generator=gen, device=device, dtype=torch.int8)
    return bits.to(dtype) * 2 - 1


def project_batch(
    flats: "torch.Tensor", *, proj_dim: int, proj_seed: int, proj_block: int
) -> "torch.Tensor":
    """Sketch a ``[batch, p]`` stack of flattened gradients to ``[batch, proj_dim]``, blockwise.

    Never allocates more than ``proj_block x proj_dim`` of projection matrix at once. The slab is
    generated in the gradients' own dtype so the matmul stays in that precision (fp16/bf16 on GPU),
    while the ACCUMULATOR is float32 — a sum of ``p/proj_block`` partial products in fp16 would lose
    the tail, and the accumulator is only ``batch x proj_dim`` so the precision is free."""
    import torch

    if flats.ndim != 2:
        raise ValueError(
            f"DRA GradSim projection: expected a [batch, p] gradient stack, got shape "
            f"{tuple(flats.shape)}"
        )
    p = int(flats.shape[1])
    out = torch.zeros((int(flats.shape[0]), int(proj_dim)), device=flats.device, dtype=torch.float32)
    for block_index, (lo, hi) in enumerate(block_bounds(p, proj_block)):
        block = _slab(
            hi - lo, int(proj_dim), proj_seed=proj_seed, block_index=block_index,
            device=flats.device, dtype=flats.dtype,
        )
        out += (flats[:, lo:hi] @ block).float()
        del block
    return out / (float(proj_dim) ** 0.5)


def dense_projection(
    p: int, *, proj_dim: int, proj_seed: int, proj_block: int, device: Any, dtype: Any
) -> "torch.Tensor":
    """The FULL ``p x proj_dim`` matrix :func:`project_batch` never materializes.

    Exists for ONE purpose: to be the thing the blockwise path is proved equal to at a toy ``p``
    (``tests/methods/test_bb_dra_gradsim.py``). It is the reference semantics written out, so a
    future edit to the slab loop that quietly changes the matrix is caught by an equality rather than
    by a number moving on the fleet. NEVER call it on a real gradient — at the production
    ``(p ~ 1.8e7, proj_dim 8192)`` it asks for 577 GB, which is the entire reason this module
    exists."""
    import torch

    blocks = [
        _slab(hi - lo, int(proj_dim), proj_seed=proj_seed, block_index=block_index,
              device=device, dtype=dtype)
        for block_index, (lo, hi) in enumerate(block_bounds(p, proj_block))
    ]
    return torch.cat(blocks, dim=0)
