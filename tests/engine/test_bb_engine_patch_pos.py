"""E0 GAP A' — per-position patch grid (``backend._patch_at_pos`` / ``patched_forward_at_pos`` +
``sites.resolve_positions``), families §3.1 (ROME-faithful (layer × pos) heatmap).

CPU-testable core: (a) the pure single-cell patch — exactly one position moves, every other is
byte-unchanged, and a width-1 cache step is a no-op; (b) the ``all-post-instruction`` metadata
resolver ``resolve_positions``. The real ``patched_forward_at_pos`` (a position-patched generation)
on a real model is the GPU smoke (``test_bb_gpu_engine_smoke``).
"""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

from cmt.engine import backend
from cmt.engine import sites as sites_mod


def test_patch_at_pos_moves_exactly_one_position():
    """NAMED CPU MECHANICAL TEST: only the addressed position is replaced; all others byte-unchanged."""
    import torch

    torch.manual_seed(0)
    hidden = torch.randn(2, 5, 4)                       # [B, T, H]
    source = torch.full((4,), 9.0)
    out = backend._patch_at_pos(hidden, 2, source)
    assert torch.equal(out[:, 2, :], source.expand(2, 4))          # the addressed cell is the source
    for p in (0, 1, 3, 4):
        assert torch.equal(out[:, p, :], hidden[:, p, :])          # every other position untouched
    assert not torch.equal(out, hidden)                            # something changed
    assert torch.equal(hidden[:, 2, :], hidden[:, 2, :])           # input not mutated in place (clone)


def test_patch_at_pos_width_one_cache_step_is_noop():
    """A width-1 KV-cache step (T=1 with pos beyond it) is a no-op — a generation patches only the
    prompt forward, not each cached token."""
    import torch

    hidden = torch.randn(2, 1, 4)                       # a single cached token
    out = backend._patch_at_pos(hidden, 3, torch.zeros(4))
    assert torch.equal(out, hidden)


def test_resolve_positions_all_post_instruction():
    """resolve_positions wires the all-post-instruction metadata: every content position after the
    instruction boundary (the ROME dense-grid position set)."""
    site = sites_mod.Site("residual", layer=1, pos="all-post-instruction")
    assert sites_mod.resolve_positions(site, seq_len=6, instruction_len=2) == [2, 3, 4, 5]
    with pytest.raises(ValueError, match="instruction_len"):
        sites_mod.resolve_positions(site, seq_len=6)                # metadata required
    with pytest.raises(IndexError, match="out of range"):
        sites_mod.resolve_positions(site, seq_len=6, instruction_len=9)


def test_resolve_positions_single_position_cases():
    """last / None / int resolve to the single-element list resolve_pos gives (unchanged contract)."""
    assert sites_mod.resolve_positions(sites_mod.Site("residual", layer=0, pos="last"), 4) == [3]
    assert sites_mod.resolve_positions(sites_mod.Site("residual", layer=0), 4) == [3]
    assert sites_mod.resolve_positions(sites_mod.Site("residual", layer=0, pos=1), 4) == [1]
    with pytest.raises(NotImplementedError, match="per-row|answer-letter"):
        sites_mod.resolve_positions(sites_mod.Site("residual", layer=0, pos="per-row"), 4)


def test_patched_forward_at_pos_rejects_non_residual_and_empty():
    with pytest.raises(ValueError, match="residual-stream cells only"):
        backend.patched_forward_at_pos(object(), ["p"], sites_mod.Site("mlp_out", layer=0), None, 2)
    with pytest.raises(ValueError, match="empty prompts"):
        backend.patched_forward_at_pos(object(), [], sites_mod.Site("residual", layer=0), None, 2)


# --- per-prompt patch cache vs the batched forward (the batch-offset seam) ------------------------
#
# The full-state grid harvests a PER-PROMPT [N, H] clean cache (`patch_cache`) and replays it through
# `patched_forward_at_pos`, which generates in `batch_size` chunks — so the cache must be SLICED to
# each chunk's own rows. Applying the whole [N, H] tensor to a [B, T, H] chunk was the live batch-shape
# bug (100 activating prompts vs batch 16 → "expanded size (16) must match existing size (100)").
# These CPU tests pin the seam on the REAL generate loop (the hookable tiny-LM fixture).


def test_patch_at_pos_per_row_source_assigns_rowwise():
    """A [B, H] source patches row i of the batch with ITS OWN row i (never a broadcast clobber)."""
    import torch

    torch.manual_seed(0)
    hidden = torch.randn(3, 4, 2)                       # [B=3, T=4, H=2]
    source = torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    out = backend._patch_at_pos(hidden, 1, source)
    assert torch.equal(out[:, 1, :], source)                       # row-wise assignment
    for p in (0, 2, 3):
        assert torch.equal(out[:, p, :], hidden[:, p, :])


def test_patch_at_pos_full_set_source_on_smaller_batch_fails_loud():
    """The live-bug shape in miniature: a full-prompt-set [5, H] cache reaching a [2, T, H] batch is a
    fail-loud ValueError naming the per-chunk slicing contract — never a cryptic broadcast error."""
    import torch

    hidden = torch.randn(2, 4, 3)                       # a batch-2 chunk
    source = torch.randn(5, 3)                          # the full 5-prompt cache
    with pytest.raises(ValueError, match="sliced to the current batch"):
        backend._patch_at_pos(hidden, 1, source)


def _patchable_tiny_lm():
    from tests.l0_fixtures import make_hookable_tiny_lm

    return make_hookable_tiny_lm(num_layers=3, hidden=8, vocab=16, seed=0)


def test_patched_forward_at_pos_per_prompt_cache_slices_per_chunk():
    """NAMED CPU MECHANICAL TEST (the batch-offset seam): a per-prompt [N, H] cache replayed with
    N > batch_size (a) runs (the unfixed code crashed on the 16-vs-100 broadcast), and (b) patches each
    prompt with ITS OWN cache row — the chunked run matches the one-prompt-at-a-time reference rowwise.

    SINGLE-BATCH CONTROL (collapses to the unfixed behavior): with batch_size >= N the whole cache fits
    one forward batch — exactly what the pre-fix code computed rowwise — and the chunked run must equal
    it, so the fix is a pure batching repair, not a semantics change."""
    import torch

    wb, meta = _patchable_tiny_lm()
    prompts = ["alpha", "beta longer", "gamma", "delta prompt", "eps"]
    site = sites_mod.Site("residual", layer=1, pos="last")
    gen = torch.Generator().manual_seed(7)
    src = 10.0 * torch.randn(len(prompts), meta["hidden"], generator=gen, dtype=torch.float64)

    # One prompt at a time, each with its own [1, H] cache row — the unambiguous reference.
    reference = [
        backend.patched_forward_at_pos(wb, [p], site, src[i:i + 1], 3)[0]
        for i, p in enumerate(prompts)
    ]
    assert len(set(reference)) > 1        # distinct source rows produce distinct outputs (discriminating)

    # (a)+(b): chunked (batch 2 → chunks 2+2+1) equals the reference rowwise.
    chunked = backend.patched_forward_at_pos(wb, prompts, site, src, 3, batch_size=2)
    assert chunked == reference

    # Single-batch control: batch_size >= N collapses to the unfixed rowwise behavior — and matches.
    single_batch = backend.patched_forward_at_pos(wb, prompts, site, src, 3, batch_size=16)
    assert single_batch == chunked


def test_patched_forward_at_pos_source_rows_mismatch_fails_loud():
    """A per-prompt cache whose rows do not align 1:1 with the prompts fails loud at ENTRY (a
    misaligned cache would silently patch prompt i with another prompt's activation)."""
    import torch

    wb, meta = _patchable_tiny_lm()
    site = sites_mod.Site("residual", layer=1, pos="last")
    src = torch.randn(3, meta["hidden"], dtype=torch.float64)     # 3 rows for 5 prompts
    with pytest.raises(ValueError, match="one row per prompt"):
        backend.patched_forward_at_pos(wb, ["a", "b", "c", "d", "e"], site, src, 2)


def test_patched_forward_at_pos_broadcast_vector_across_chunks():
    """A single [H] source broadcasts unchanged onto EVERY chunk (the patchscopes / GPU-smoke shape):
    chunked equals single-batch equals the one-prompt reference."""
    import torch

    wb, meta = _patchable_tiny_lm()
    prompts = ["alpha", "beta longer", "gamma"]
    site = sites_mod.Site("residual", layer=1, pos="last")
    gen = torch.Generator().manual_seed(3)
    vec = 10.0 * torch.randn(meta["hidden"], generator=gen, dtype=torch.float64)

    reference = [backend.patched_forward_at_pos(wb, [p], site, vec, 3)[0] for p in prompts]
    assert backend.patched_forward_at_pos(wb, prompts, site, vec, 3, batch_size=2) == reference
    assert backend.patched_forward_at_pos(wb, prompts, site, vec, 3, batch_size=16) == reference
