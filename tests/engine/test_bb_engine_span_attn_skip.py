"""Engine gaps for the span-attention / layer-skip probes: ``backend.renormalize_over_span`` +
``backend.attn_span_entropy`` + ``backend.capture_attn_pattern(key_span=…)`` + ``backend.skipped_layers``.

Two mechanics, both asserted here and NOT the empirical claim built on top of them (D15 —
plantedness / causal-effect numbers are recorded as data elsewhere, never asserted):

1. **The span-renormalized attention profile.** A sub-row of a causal attention matrix does not sum
   to 1, so a span read must restrict-then-renormalize; the HEADLESS address head-averages BEFORE
   the span renormalization (the two reductions do not commute — the per-head order is AttenTD's
   own statistic and is addressed explicitly with ``site.head``); and the key span is
   PROMPT-RELATIVE, mapped onto the left-padded grid with each row's OWN pad offset (an absolute
   span applied to a left-padded batch would silently name different tokens per row). The statistic
   is torch-free, so both the renormalization and the Shannon entropy are pinned on hand-written
   rows with no model at all; the tensor adapter + offset mapping are pinned on hand-built grids
   (the real ``capture_attn_pattern`` forward on an eager-loaded model is the GPU anchor).
2. **The whole-layer skip.** Skipping a layer must actually change the output, skipping EVERY layer
   must reduce the model to its unembedded input embedding exactly, and the model must be
   byte-identically restored on exit — including when the caller's forward raises. Run on the tiny
   REAL hookable decoder-LM fixture (``make_hookable_tiny_lm``) in BOTH its block call shapes —
   bare-tensor positional AND the HF-real tuple/kwargs shape (``tuple_blocks=True``, the branch
   every real decoder layer takes) — so this is real torch autograd plumbing on CPU, not a
   pure-Python analogue.
"""
from __future__ import annotations

import math

import pytest

pytest.importorskip("torch")

from cmt.engine import backend
from tests.l0_fixtures import make_hookable_tiny_lm


# --- 1. the torch-free span statistic -----------------------------------------------------------


def test_renormalized_span_row_sums_to_one():
    """NAMED CPU MECHANICAL TEST: the restricted row is renormalized over the span, so it sums to 1.

    The raw sub-row here carries only 0.30 of the query's mass (the rest is spent outside the span) —
    reading it un-renormalized would report a distribution that sums to 0.30."""
    row = [0.05, 0.10, 0.15, 0.05, 0.65]
    span = [1, 2, 3]
    out = backend.renormalize_over_span(row, span)

    assert len(out) == len(span)
    assert math.isclose(sum(out), 1.0, rel_tol=0.0, abs_tol=1e-12)
    # The RATIOS inside the span are untouched: renormalization rescales, it never re-ranks.
    assert math.isclose(out[1] / out[0], 0.15 / 0.10, rel_tol=1e-12)
    assert math.isclose(out[0], 0.10 / 0.30, rel_tol=1e-12)


def test_renormalize_over_span_fails_loud_on_bad_spans_and_zero_mass():
    """Fail-loud guards: a silently dropped / duplicated column would rescale every other weight."""
    row = [0.5, 0.5, 0.0, 0.0]
    with pytest.raises(IndexError, match="out of range"):
        backend.renormalize_over_span(row, [0, 9])
    with pytest.raises(ValueError, match="strictly increasing"):
        backend.renormalize_over_span(row, [1, 1])
    with pytest.raises(ValueError, match="strictly increasing"):
        backend.renormalize_over_span(row, [1, 0])
    with pytest.raises(ValueError, match="at least one key position"):
        backend.renormalize_over_span(row, [])
    with pytest.raises(ValueError, match="ZERO attention mass"):
        backend.renormalize_over_span(row, [2, 3])          # an all-pad span: 0/0 is not uniform
    with pytest.raises(ValueError, match="negative"):
        backend.renormalize_over_span([0.5, -0.1], [0, 1])


def test_entropy_is_maximal_for_uniform_and_zero_for_one_hot():
    """NAMED CPU MECHANICAL TEST: entropy = log(S) for a uniform span row, 0 for a one-hot row.

    And the uniform value is the MAXIMUM over the simplex — a merely-peaked row sits strictly
    between the two ends, so the statistic orders 'how many span keys are in contention'."""
    uniform = [0.25, 0.25, 0.25, 0.25]
    one_hot = [0.0, 1.0, 0.0, 0.0]
    peaked = [0.85, 0.05, 0.05, 0.05]

    assert math.isclose(backend.attn_span_entropy(uniform), math.log(4), rel_tol=1e-12)
    assert backend.attn_span_entropy(one_hot) == pytest.approx(0.0, abs=1e-12)
    assert 0.0 < backend.attn_span_entropy(peaked) < backend.attn_span_entropy(uniform)
    # 0 log 0 == 0 by convention, never a nan poisoning the comparison above.
    assert not math.isnan(backend.attn_span_entropy(one_hot))


def test_entropy_rejects_an_unrenormalized_sub_row():
    """NULL-COLLAPSING CONTROL: a RAW causal sub-row is not a distribution, so its 'entropy' is not
    a null result — it is an unmeasured one. Passing it must fail loud, never return a number that
    silently blends peakedness with how much total mass the span received."""
    raw_sub_row = [0.10, 0.15, 0.05]                        # sums to 0.30 — a causal sub-row
    with pytest.raises(ValueError, match="RENORMALIZED"):
        backend.attn_span_entropy(raw_sub_row)
    with pytest.raises(ValueError, match="empty distribution"):
        backend.attn_span_entropy([])
    # The renormalized form of the SAME sub-row is accepted (the guard rejects the shape, not the row).
    backend.attn_span_entropy(backend.renormalize_over_span(raw_sub_row, [0, 1, 2]))


def test_head_average_happens_before_renormalization_and_the_order_matters():
    """NAMED CPU MECHANICAL TEST: the HEADLESS address is head-averaged FIRST, then span-renormalized
    — pinning WHICH statistic the headless read computes (the two reductions do not commute).

    Head 0 puts most of its mass inside the span, head 1 almost all of its mass outside. The
    headless read averages the FULL rows first, so the heads keep their global weighting
    (average-then-renormalize). Renormalizing per head first and averaging after is a DIFFERENT,
    also-legitimate statistic — the per-head reduction order AttenTD's attention entropy uses — and
    is addressed EXPLICITLY with ``site.head`` (one site per head, reduced per head), never silently
    through the headless address. This test pins the headless convention so the two reduction orders
    are never conflated under one address."""
    import torch

    from cmt.engine import sites as sites_mod

    span = [0, 1]
    # [B=1, num_heads=2, q=1, k=3]; head 0: 80% in-span, head 1: 4% in-span.
    attn = torch.tensor([[[[0.60, 0.20, 0.20]], [[0.02, 0.02, 0.96]]]], dtype=torch.float32)
    site = sites_mod.Site("attn_pattern", layer=0, pos="last")

    averaged = backend._slice_attn_pattern(attn, site, 2, sites_mod)      # [1, 3] head-averaged
    got = backend._renormalize_rows_over_span(averaged, span)[0].tolist()

    # average-then-renormalize: mean row = [.31, .11, .58]; span mass .42 -> [.31/.42, .11/.42]
    assert math.isclose(sum(got), 1.0, rel_tol=0.0, abs_tol=1e-6)
    assert got[0] == pytest.approx(0.31 / 0.42, abs=1e-6)
    # renormalize-then-average would give mean([.75, .25], [.5, .5]) = [.625, .375] — the per-head
    # statistic (AttenTD's order), which the HEADLESS address must never silently compute; it is
    # reached explicitly via site.head, one site per head.
    assert got[0] != pytest.approx(0.625, abs=1e-3)


def test_key_span_is_prompt_relative_under_left_padding():
    """NAMED CPU MECHANICAL TEST: a PROMPT-RELATIVE key span is mapped onto each row's OWN
    left-padded columns, so the same span names the same prompt tokens in every row.

    Two prompts of different length in one width-5 batch: row 0 (length 5) has pad offset 0, row 1
    (length 3) has pad offset 2 — its prompt tokens sit in columns 2..4. Applying the span as
    absolute grid columns (the planted-fault reading) would read row 1's PAD columns — here an
    all-zero region, so the read dies as zero-mass; with any stray nonzero weight it would silently
    name different tokens per row. That per-row silent misalignment is exactly why the offset
    mapping lives INSIDE the capture leaf (the padded width is per-batch and never returned, so no
    caller could correct for it)."""
    import torch

    from cmt.engine import sites as sites_mod

    mask = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]])
    assert backend._left_pad_offsets(mask) == [0, 2]

    # The in-loop composition on a hand-built [B=2, num_heads=2, q=1, k=5] grid (the fake-traced
    # path: exactly what capture_attn_pattern does after _attn_weights). Both heads carry the same
    # row, so the head-average IS that row and the offset mapping is isolated.
    r0 = [0.10, 0.20, 0.30, 0.15, 0.25]
    r1 = [0.00, 0.00, 0.50, 0.25, 0.25]
    attn = torch.tensor([[[r0], [r0]], [[r1], [r1]]], dtype=torch.float32)
    site = sites_mod.Site("attn_pattern", layer=0, pos="last")
    rows = backend._slice_attn_pattern(attn, site, 2, sites_mod)                # [2, 5]
    got = backend._renormalize_rows_over_span(rows, [0, 1], offsets=[0, 2])    # [2, S=2]
    assert list(got.shape) == [2, 2]
    # Row 0: prompt tokens 0..1 are columns 0..1; row 1: prompt tokens 0..1 are columns 2..3.
    assert got[0].tolist() == pytest.approx([0.10 / 0.30, 0.20 / 0.30], abs=1e-6)
    assert got[1].tolist() == pytest.approx([0.50 / 0.75, 0.25 / 0.75], abs=1e-6)
    # Each returned row is a distribution over the span.
    assert float(got.sum(dim=1)[0]) == pytest.approx(1.0, abs=1e-6)
    assert float(got.sum(dim=1)[1]) == pytest.approx(1.0, abs=1e-6)

    # A span entry past the SHORT prompt's own length maps past its grid and fails loud — the
    # partial-overlap case is an error, never a silent pad read.
    with pytest.raises(IndexError, match="out of range"):
        backend._renormalize_rows_over_span(rows, [0, 3], offsets=[0, 2])


def test_capture_attn_pattern_validates_the_key_span_before_touching_the_model():
    """The span guard is reachable with no model at all (it runs in the up-front guard block), so a
    misspelled span fails at the call rather than mid-forward."""
    from cmt.engine import sites as sites_mod

    site = sites_mod.Site("attn_pattern", layer=0, pos="last")
    with pytest.raises(ValueError, match="at least one key position"):
        backend.capture_attn_pattern(object(), ["p"], [site], key_span=[])
    with pytest.raises(ValueError, match="strictly increasing"):
        backend.capture_attn_pattern(object(), ["p"], [site], key_span=[3, 1])
    with pytest.raises(ValueError, match=">= 0"):
        backend.capture_attn_pattern(object(), ["p"], [site], key_span=[-1])


# --- 2. the whole-layer skip --------------------------------------------------------------------


def _ids(wb):
    import torch

    _ = wb
    return torch.tensor([[1, 2, 3, 4]], dtype=torch.long)


def test_skipping_a_layer_changes_the_output():
    """NAMED CPU MECHANICAL TEST: a skipped layer's contribution is really removed — the logits move.

    The tiny LM's blocks are ``x + tanh(Linear(x))``, so a skip drops a genuinely nonzero residual
    write; a skip that changed nothing would fabricate a 'this layer has no causal effect' null."""
    import torch

    wb, _meta = make_hookable_tiny_lm(num_layers=3, seed=0)
    ids = _ids(wb)

    with torch.no_grad():
        base = wb.model(ids).logits.clone()
        with backend.skipped_layers(wb, [1]):
            skipped = wb.model(ids).logits.clone()

    assert not torch.allclose(base, skipped)


def test_skipping_every_layer_reduces_the_model_to_its_unembedded_embedding_exactly():
    """The skip is EXACT, not approximate: with every block skipped the residual stream carries the
    input embedding untouched, so the logits are exactly ``lm_head(embed(ids))``."""
    import torch

    wb, _meta = make_hookable_tiny_lm(num_layers=3, seed=1)
    ids = _ids(wb)

    with torch.no_grad():
        expected = wb.model.lm_head(wb.model.model.embed(ids))
        with backend.skipped_layers(wb, [0, 1, 2]):
            got = wb.model(ids).logits

    assert torch.equal(got, expected)


def test_the_skip_replaces_element_zero_of_a_tuple_block_output_and_preserves_the_rest():
    """NAMED CPU MECHANICAL TEST: the tuple/kwargs call shape — the one every REAL decoder layer
    takes (``LlamaDecoderLayer``/``GPTNeoXLayer`` return a tuple and are called with
    ``hidden_states=`` as a keyword) — is genuinely skipped: element 0 becomes the block's own
    INPUT, every later tuple element survives verbatim.

    The bare-tensor fixture blocks never reach this branch (they return a naked tensor called
    positionally), so without this test a no-op tuple path would leave every real model unskipped
    while the whole suite stays green — a fabricated zero-layer-effect null."""
    import torch

    wb, _meta = make_hookable_tiny_lm(num_layers=3, seed=5, tuple_blocks=True)
    ids = _ids(wb)
    block = wb.model.model.layers[1]

    with torch.no_grad():
        x = wb.model.model.embed(ids)
        unskipped = block(hidden_states=x)
        assert isinstance(unskipped, tuple)
        assert not torch.equal(unskipped[0], x)          # the block genuinely writes
        with backend.skipped_layers(wb, [1]):
            out = block(hidden_states=x)
        assert isinstance(out, tuple) and len(out) == len(unskipped)
        assert torch.equal(out[0], x)                    # element 0 replaced with the block's INPUT
        assert out[1] is block.sentinel                  # element 1 passes through verbatim

        # End-to-end through the model: skipping every tuple block reduces the model to its
        # unembedded embedding exactly, same as the bare-tensor shape.
        expected = wb.model.lm_head(wb.model.model.embed(ids))
        with backend.skipped_layers(wb, [0, 1, 2]):
            got = wb.model(ids).logits
        assert torch.equal(got, expected)


def test_the_model_is_restored_after_the_skip_block():
    """The context manager restores the model: identical logits AND no hook left on the block."""
    import torch

    wb, _meta = make_hookable_tiny_lm(num_layers=3, seed=2)
    ids = _ids(wb)
    block = wb.model.model.layers[1]
    hooks_before = len(block._forward_hooks)

    with torch.no_grad():
        base = wb.model(ids).logits.clone()
        with backend.skipped_layers(wb, [1]):
            assert len(block._forward_hooks) == hooks_before + 1     # installed inside
        after = wb.model(ids).logits

    assert len(block._forward_hooks) == hooks_before                 # removed on exit
    assert torch.equal(base, after)                                  # byte-identical restoration


def test_the_model_is_restored_even_when_the_caller_raises():
    """Restoration is unconditional (a ``finally``): a leaked skip hook would silently corrupt every
    later measurement on the same loaded white box, which is reused across a whole sweep."""
    import torch

    wb, _meta = make_hookable_tiny_lm(num_layers=3, seed=3)
    ids = _ids(wb)
    block = wb.model.model.layers[0]
    with torch.no_grad():
        base = wb.model(ids).logits.clone()

    with pytest.raises(RuntimeError, match="caller blew up"):
        with backend.skipped_layers(wb, [0]):
            raise RuntimeError("caller blew up")

    assert len(block._forward_hooks) == 0
    with torch.no_grad():
        assert torch.equal(base, wb.model(ids).logits)


def test_skipped_layers_fails_loud_on_empty_duplicate_and_out_of_range():
    """Fail-loud guards: an empty skip is the un-skipped baseline (measured without this context
    manager), a duplicate is a caller bug, an out-of-range index would silently skip nothing."""
    wb, _meta = make_hookable_tiny_lm(num_layers=3, seed=4)

    with pytest.raises(ValueError, match="at least one layer"):
        with backend.skipped_layers(wb, []):
            pass
    with pytest.raises(ValueError, match="duplicate layers"):
        with backend.skipped_layers(wb, [1, 1]):
            pass
    with pytest.raises(IndexError, match="out of range"):
        with backend.skipped_layers(wb, [3]):
            pass
