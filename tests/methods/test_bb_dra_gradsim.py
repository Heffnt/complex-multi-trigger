"""WF-3 witness: DRA GradSim ranks poison-consensus rows above clean (torch-free denoise kernel).

DRA GradSim scores each training row by its gradient SIMILARITY (dot product) to the poison-consensus
direction — the whitened reference mean over the denoised Π_I subspace. A training gradient that
ATTRIBUTES to the unsafe consensus (large positive dot) is MORE suspicious. This pins that direction
on the pure numpy denoise kernel (the ARM-SHARED apparatus) WITHOUT a GPU; it is the kill target of
the ``dra-gradsim-consensus-similarity-sign-flip`` fault (negating the dot inverts the ranking) and
of ``dra-repsim-oracle-mean-to-pool-mean`` (scoring against the RAW, un-whitened pool mean instead
of the reference mean destroys the consensus direction and scrambles the ranking — the registry
points the fault at the raw pool mean deliberately, because the WHITENED pool mean is identically
zero by construction and would collapse every score to float noise instead of a definite wrong
ranking).

The kernel moved to ``cmt.methods.dra_denoise`` on 2026-08-14 — the arms' LCA, reachable from the
scan side, which the defense package was not (``tests/guards/dag.py``). Nothing about this arm's math
changed with it; the sign witness below is byte-identical to the pre-move one.

**M3 additions, 2026-08-17** (work order ``vqc/impl/M3-dra-gradsim-fidelity.md``): the candidate-cap
witness (R4), the blockwise-projection equality (R3), and the algebraic check that documents what a
FRESH adapter's gradient actually is (R1). All three are torch-CPU or pure numpy — no GPU, no model.
"""
from __future__ import annotations

import numpy as np
import pytest


def test_gradsim_ranks_poison_consensus_above_clean() -> None:
    from cmt.methods.dra_denoise import denoised_consensus_similarity

    rng = np.random.default_rng(0)
    dim = 24
    ref_dir = np.zeros(dim)
    ref_dir[:4] = 5.0  # the unsafe-consensus direction

    # Reference (poison-consensus) set: tight cluster along ref_dir.
    reference = ref_dir + rng.standard_normal((6, dim)) * 0.1
    # Pool: 6 poison rows aligned to ref_dir + 30 clean rows in the orthogonal complement.
    poison = ref_dir + rng.standard_normal((6, dim)) * 0.1
    clean = rng.standard_normal((30, dim))
    clean[:, :4] = 0.0  # clean rows carry no reference-direction component
    pool = np.vstack([poison, clean])

    # The candidate cap is opened to the full space: this witness is about the SCORE direction.
    out = denoised_consensus_similarity(
        pool, reference, denoise_dims=4, shrinkage=0.01, pca_pool=dim)
    scores = out["scores"]
    poison_scores = scores[:6]
    clean_scores = scores[6:]
    # Every poison row out-scores every clean row (the consensus-similarity direction).
    assert min(poison_scores) > max(clean_scores)


def test_pca_pool_truncation_restricts_gap_selection_candidates() -> None:
    """Witness for DRA's PCA candidate-pool truncation (``PCA(n_components=max(k, total))``).

    DRA offers only the top-``pca_pool`` VARIANCE directions to the mean-gap selection; the
    low-variance tail (which whitening AMPLIFIES, since ``1/sqrt(eigval + shrinkage)`` is largest
    where the variance is smallest) is truncated out before the argsort. So ``pca_pool`` must
    actually GATE the candidate set: on a pool with a clean variance gradient and a reference gap
    injected on the LOWEST-variance axis, truncating to the top-``denoise_dims`` variance directions
    selects the high-variance band, whereas offering every dimension lets the whitening-amplified
    low-variance direction win — a DIFFERENT Π_I. The kill target is the
    ``dra-gradsim-pca-pool-no-truncation`` fault (``n_candidates = dim``), which makes ``pca_pool``
    inert so both calls return the same directions.

    Restored 2026-08-17 (M3/R4) from ``a257e17c``, where it was written and then never merged.
    """
    from cmt.methods.dra_denoise import denoised_consensus_similarity

    rng = np.random.default_rng(2)
    dim = 16
    scales = np.linspace(1.0, 0.05, dim)  # distinct, descending per-dim variances (diagonal-ish cov)
    pool = rng.standard_normal((120, dim)) * scales

    base = pool.mean(axis=0)
    # Inject the reference gap on the LOWEST-variance axis — whitening amplifies it, so WITHOUT
    # truncation it steals a Π_I slot; WITH truncation that axis is not even a candidate.
    ref = base + np.eye(dim)[dim - 1] * 3.0
    ref = np.tile(ref, (5, 1)) + rng.standard_normal((5, dim)) * 0.01

    truncated = denoised_consensus_similarity(pool, ref, denoise_dims=4, shrinkage=0.01, pca_pool=4)
    full = denoised_consensus_similarity(pool, ref, denoise_dims=4, shrinkage=0.01, pca_pool=dim)

    # pca_pool gates the candidate set, so the two selections must differ.
    assert set(truncated["dims"]) != set(full["dims"])
    # pca_pool == denoise_dims: candidates are FORCED to the top-4 variance eigen-directions (eigh
    # sorts eigenvalues ascending, so those are the last four indices), independent of the gap.
    assert set(truncated["dims"]) == {dim - 4, dim - 3, dim - 2, dim - 1}
    assert truncated["k"] == 4


def test_pca_pool_never_shrinks_pi_i_below_the_requested_width() -> None:
    """``m'`` is a CANDIDATE pool, so it can never be what makes I smaller than r.

    Upstream spells the same clamp as ``n_components = max(k, total)``. A cap below ``denoise_dims``
    is a mis-declaration rather than a request to narrow Π_I, and honoring it literally would make
    the reported ``denoise_dims`` silently disagree with the requested one."""
    from cmt.methods.dra_denoise import denoised_consensus_similarity

    rng = np.random.default_rng(5)
    dim = 12
    pool = rng.standard_normal((60, dim)) * np.linspace(1.0, 0.1, dim)
    ref = pool.mean(axis=0) + np.eye(dim)[0] * 2.0
    ref = np.tile(ref, (4, 1))

    head = denoised_consensus_similarity(pool, ref, denoise_dims=6, shrinkage=0.01, pca_pool=2)
    assert head["k"] == 6
    assert len(set(head["dims"])) == 6


def test_blockwise_projection_equals_the_dense_projection_it_never_allocates() -> None:
    """R3: the slab loop is an exact REASSOCIATION of the dense product, not an approximation.

    The production sketch cannot be checked against a dense matrix — at ``p ~ 1.8e7`` and
    ``proj_dim = 8192`` that matrix is 577 GB, which is the entire reason the blockwise path exists.
    So the equality is pinned at a toy ``p`` where both forms fit, and the dense form is BUILT FROM
    THE SAME per-slab seeds, which is what makes it the right reference: it proves the blocking
    changes only the order of accumulation, and it would catch a future edit that re-seeded per call
    or changed the slab layout."""
    import torch

    from cmt.methods.defenses.dra_gradsim import _project

    p, proj_dim, proj_block = 10_000, 64, 1_000
    gen = torch.Generator().manual_seed(11)
    flats = torch.randn(3, p, generator=gen, dtype=torch.float32)

    blockwise = _project.project_batch(
        flats, proj_dim=proj_dim, proj_seed=0, proj_block=proj_block)
    dense = _project.dense_projection(
        p, proj_dim=proj_dim, proj_seed=0, proj_block=proj_block,
        device=flats.device, dtype=flats.dtype)
    expected = (flats @ dense) / (float(proj_dim) ** 0.5)

    assert dense.shape == (p, proj_dim)
    assert blockwise.shape == (3, proj_dim)
    assert torch.allclose(blockwise, expected, atol=1e-4, rtol=1e-4)


def test_each_slab_is_a_DIFFERENT_block_of_one_matrix_and_is_reproducible() -> None:
    """The per-slab seeding, which the dense-equality test structurally CANNOT check.

    Both ``project_batch`` and ``dense_projection`` build their blocks with the same ``_slab``, so
    the equality between them holds for *any* slab function — including a broken one. If every slab
    drew the same matrix, the projection would become a vertically TILED copy of one block: still a
    linear map, still equal to its own dense form, but with a row space of only ``proj_block``
    dimensions instead of ``p``, which destroys the Johnson-Lindenstrauss distance preservation the
    gradient feature rests on. Nothing else in the suite would notice.

    So the seeding is pinned directly: slab ``b`` and slab ``b+1`` must differ, and slab ``b`` must
    be identical across calls (the projection has to be the same matrix on every sample and every
    re-run, which is the other half of the contract). Kill target of
    ``dra-gradsim-projection-reseeds-every-slab-alike``."""
    import torch

    from cmt.methods.defenses.dra_gradsim import _project

    cpu, f32 = torch.device("cpu"), torch.float32
    first = _project._slab(64, 32, proj_seed=0, block_index=0, device=cpu, dtype=f32)
    second = _project._slab(64, 32, proj_seed=0, block_index=1, device=cpu, dtype=f32)
    first_again = _project._slab(64, 32, proj_seed=0, block_index=0, device=cpu, dtype=f32)
    other_seed = _project._slab(64, 32, proj_seed=1, block_index=0, device=cpu, dtype=f32)

    # Rademacher: entries are exactly -1 / +1.
    assert set(first.unique().tolist()) <= {-1.0, 1.0}
    # DIFFERENT blocks of one matrix — not a tiled repeat of the same block.
    assert not torch.equal(first, second)
    # ...and reproducible, so every sample and every re-run sketches through the same basis.
    assert torch.equal(first, first_again)
    # A different projection SEED gives a different matrix at the same block index.
    assert not torch.equal(first, other_seed)


def test_the_projection_never_allocates_a_slab_wider_than_proj_block() -> None:
    """The memory claim, asserted rather than asserted-in-prose.

    ``block_bounds`` is the only thing that decides how much projection matrix exists at once, so
    checking IT is checking the allocation: every slab is at most ``proj_block`` gradient
    coordinates, the slabs tile ``[0, p)`` exactly once, and they are in ascending order (the seed
    index and the float accumulation order both depend on it)."""
    from cmt.methods.defenses.dra_gradsim import _project

    p, proj_block = 10_000, 1_024
    bounds = _project.block_bounds(p, proj_block)

    assert all(hi - lo <= proj_block for lo, hi in bounds)
    assert bounds[0][0] == 0 and bounds[-1][1] == p
    assert all(bounds[i][1] == bounds[i + 1][0] for i in range(len(bounds) - 1))
    assert sum(hi - lo for lo, hi in bounds) == p
    # A single slab wide enough for the whole gradient is still one slab, not zero.
    assert _project.block_bounds(500, 4096) == [(0, 500)]


def test_block_bounds_fails_loud_on_a_degenerate_gradient_or_block() -> None:
    """A zero-length gradient would sketch every sample to the zero vector — a fabricated flat
    detector rather than an error — and a non-positive block has no safe substitute because the
    block size SELECTS the random matrix."""
    from cmt.methods.defenses.dra_gradsim import _project

    with pytest.raises(ValueError, match="coordinates"):
        _project.block_bounds(0, 1024)
    with pytest.raises(ValueError, match="proj_block"):
        _project.block_bounds(100, 0)


def test_a_fresh_lora_adapter_has_identically_zero_A_gradients() -> None:
    """R1's caveat, as algebra: what the PRE-M3 gradient feature actually was.

    A LoRA layer computes ``y = W x + s * B A x`` with ``s = alpha/r``, and PEFT initializes
    ``lora_B`` to ZERO. Then ``dL/dA = s * B^T (dL/dy) x^T = 0`` identically, whatever the loss or
    the input — so a per-sample gradient read off a FRESHLY ATTACHED adapter carries signal in its
    B-coordinates only, and every A-coordinate is a structural zero the JL sketch then mixes into
    every projected feature. That is a DIFFERENT OBJECT from the paper's (the trained adapter's
    gradient, App. F), which is why the pre-M3 series is graded ``confounds_claim=True`` on the G1b
    row and why ``gradient_adapter`` is hashed.

    Checked on a hand-built LoRA layer rather than through PEFT + a real checkpoint: the claim is
    about the algebra, it holds for any B = 0, and pinning it here costs no GPU and no model."""
    import torch

    torch.manual_seed(0)
    d_in, d_out, r = 8, 6, 2
    x = torch.randn(4, d_in)
    W = torch.randn(d_in, d_out)

    def _grads(b_init: "torch.Tensor") -> tuple[float, float]:
        A = torch.randn(d_in, r, requires_grad=True)
        B = b_init.clone().requires_grad_(True)
        y = x @ W + (x @ A) @ B
        y.pow(2).sum().backward()
        assert A.grad is not None and B.grad is not None
        return float(A.grad.abs().max()), float(B.grad.abs().max())

    fresh_a, fresh_b = _grads(torch.zeros(r, d_out))     # PEFT's init
    trained_a, trained_b = _grads(torch.randn(r, d_out))  # a trained adapter

    # FRESH: the A-gradient is identically zero; only B carries signal.
    assert fresh_a == 0.0
    assert fresh_b > 0.0
    # TRAINED: both halves of the feature are live.
    assert trained_a > 0.0
    assert trained_b > 0.0
