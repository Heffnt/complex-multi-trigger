"""CPU behaviour tests for the full-grid attention capture leaf (``capture_attn_grid``).

Scope: unit. The leaf is a SHAPE-and-ADDRESSING home, and both of its failure modes leave every
downstream number healthy-looking:

* **reading one query ROW instead of the whole grid.** ``capture_attn_pattern`` already exists and
  returns ``[N, T]``; substituting it here would still produce a vector, still produce a Euclidean
  distance, still produce five moments and an AUROC — while silently computing a different statistic
  from the one LLMScan's Definition 2 defines. So the ``[T, T]`` shape is asserted, not assumed.
* **comparing grids of different lengths.** The read exists for a COUNTERFACTUAL difference
  (original vs one-id-substituted), which is only defined at a fixed sequence length. The leaf
  therefore takes INPUT IDS rather than prompt strings — decoding a substituted sequence and
  re-tokenizing can merge across the substitution boundary and change the token count — and refuses
  a ragged batch outright rather than padding it into a comparison between a padded grid and an
  unpadded one.

Driven through a tiny real ``nn.Module`` whose attention grid is a deterministic function of the
KEY-side token ids, so "did the substitution reach the model" is decidable by inspection. No value
is asserted (D15); these are mechanics.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from cmt.engine.backend import WhiteBox, capture_attn_grid, ensure_eager_attention
from cmt.engine.sites import Layout, Site

_LAYERS = 2
_HEADS = 3

_LAYOUT = Layout(
    name="stub",
    block_fmt="model.layers.{layer}",
    mlp_fmt="model.layers.{layer}.mlp",
    attn_out_fmt="model.layers.{layer}.self_attn.o_proj",
    attn_fmt="model.layers.{layer}.self_attn",
    lm_head="lm_head",
    final_norm="model.norm",
    mlp_down_proj="down_proj",
    embed="model.embed_tokens",
    attn_qkv_proj=("q_proj", "k_proj", "v_proj"),
)


class _Attn(torch.nn.Module):
    """Self-attention returning ``(output, [B, H, q, k] post-softmax weights)`` like a real eager block.

    The pre-softmax score of key ``k`` is ``id(k) * (head + 1) * (layer + 1)``, causally masked — so
    the grid depends on the KEY-side ids (a substitution at any position moves it), differs per head
    (a head-averaged read is not a per-head read) and differs per layer (the addressing is real)."""

    def __init__(self, layer: int) -> None:
        super().__init__()
        self.layer = layer

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n_batch, n_tok, _ = hidden.shape
        ids = hidden[:, :, 0]                                    # [B, T] — column 0 carries the id
        heads = torch.arange(1, _HEADS + 1, dtype=torch.float32).view(1, _HEADS, 1, 1)
        scores = ids.view(n_batch, 1, 1, n_tok) * heads * float(self.layer + 1)
        scores = scores.expand(n_batch, _HEADS, n_tok, n_tok).clone()
        causal = torch.triu(torch.ones(n_tok, n_tok, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal.view(1, 1, n_tok, n_tok), float("-inf"))
        return hidden, torch.softmax(scores, dim=-1)


class _Block(torch.nn.Module):
    def __init__(self, layer: int) -> None:
        super().__init__()
        self.self_attn = _Attn(layer)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        # Indexed, not unpacked: the no-attention-weights stub below returns a 1-tuple (an SDPA
        # forward's shape), and the leaf's own guard — not this block — is what must fail on it.
        return cast(torch.Tensor, self.self_attn(hidden)[0])


class _Inner(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([_Block(i) for i in range(_LAYERS)])


class _StubLM(torch.nn.Module):
    """A stack of blocks whose hidden state's column 0 IS the token id."""

    def __init__(self) -> None:
        super().__init__()
        self.model = _Inner()
        self.bias = torch.nn.Parameter(torch.zeros(1))  # so .parameters() is non-empty (device read)
        self.config = SimpleNamespace(_attn_implementation="eager")

    def forward(self, input_ids: torch.Tensor, **_kwargs: Any) -> Any:
        hidden = input_ids.float().unsqueeze(-1).repeat(1, 1, 2)
        for block in self.model.layers:
            hidden = block(hidden)
        return SimpleNamespace(logits=hidden)


def _stub_wb() -> WhiteBox:
    return cast(
        WhiteBox,
        SimpleNamespace(
            model=_StubLM(), tokenizer=None, num_layers=_LAYERS, num_heads=_HEADS, layout=_LAYOUT
        ),
    )


_ROW = [5, 9, 3, 7, 2]


def test_the_leaf_returns_the_whole_query_by_key_grid_per_row() -> None:
    """WITNESS ``llmscan-attn-grid-reads-one-query-row``.

    ``[T, T]``, one tensor per id row. Returning the last query row (the shape
    ``capture_attn_pattern`` already provides) would be ``[T]`` — still a vector, still normable,
    still five plausible moments downstream. The row count is the whole assertion."""
    site = Site("attn_pattern", layer=0, head=1)
    got = capture_attn_grid(_stub_wb(), [list(_ROW), list(_ROW)], [site])[site]
    assert len(got) == 2
    assert [tuple(g.shape) for g in got] == [(len(_ROW), len(_ROW))] * 2
    # A causal grid: every query row sums to 1 and the strict upper triangle is zero.
    grid = got[0]
    assert torch.allclose(grid.sum(dim=-1), torch.ones(len(_ROW)), atol=1e-5)
    assert float(grid[0, 1]) == pytest.approx(0.0, abs=1e-6)


def test_an_id_substitution_moves_the_grid() -> None:
    """The counterfactual the leaf exists for actually reaches the model.

    If the leaf silently ignored the caller's ids (re-tokenizing a string, say), every intervened
    variant would return the ORIGINAL grid, every token causal effect would be exactly 0.0, the five
    moments would be all-zeros and the detector would score at chance — a plausible null rather than
    an error. So a one-position substitution must produce a different grid."""
    site = Site("attn_pattern", layer=0, head=0)
    variant = list(_ROW)
    variant[2] = 11
    base_grid, variant_grid = capture_attn_grid(_stub_wb(), [list(_ROW), variant], [site])[site]
    assert not torch.allclose(base_grid, variant_grid)


def test_the_head_address_is_real_and_differs_from_the_head_average() -> None:
    """A per-head address and the headless (head-averaged) whole-pattern address are DIFFERENT
    statistics — the same non-commuting-reductions caveat ``capture_attn_pattern`` carries. Reading
    one where the caller addressed the other is invisible in shape."""
    wb = _stub_wb()
    per_head = Site("attn_pattern", layer=0, head=0)
    headless = Site("attn_pattern", layer=0)
    got = capture_attn_grid(wb, [list(_ROW)], [per_head, headless])
    assert not torch.allclose(got[per_head][0], got[headless][0])


def test_the_layer_address_is_real() -> None:
    """Two layers must yield different grids, or the site's layer coordinate is decorative."""
    wb = _stub_wb()
    layer0 = Site("attn_pattern", layer=0, head=2)
    layer1 = Site("attn_pattern", layer=1, head=2)
    got = capture_attn_grid(wb, [list(_ROW)], [layer0, layer1])
    assert not torch.allclose(got[layer0][0], got[layer1][0])


def test_a_ragged_batch_is_refused() -> None:
    """The fixed-length contract. A ragged call means the caller built a variant that changed the
    length — an insertion rather than a substitution — and the grid difference it is heading for is
    undefined. Padding to the longest row would compare a padded grid against an unpadded one."""
    site = Site("attn_pattern", layer=0, head=0)
    with pytest.raises(ValueError, match="EQUAL-LENGTH"):
        capture_attn_grid(_stub_wb(), [[1, 2, 3], [1, 2]], [site])


@pytest.mark.parametrize(
    ("rows", "sites", "match"),
    [
        ([], [Site("attn_pattern", layer=0)], "at least one id row"),
        ([[1, 2]], [], "at least one site"),
        ([[], []], [Site("attn_pattern", layer=0)], "zero-length id rows"),
        ([[1, 2]], [Site("residual", layer=0)], "only 'attn_pattern' sites"),
        ([[1, 2]], [Site("attn_pattern", layer=0, pos=1)], "ALL query positions"),
        (
            [[1, 2]],
            [Site("attn_pattern", layer=0, head=0), Site("attn_pattern", layer=0, head=0)],
            "duplicate sites",
        ),
    ],
)
def test_the_fail_loud_guards(rows: list[list[int]], sites: list[Any], match: str) -> None:
    """Every guard raises rather than returning something shaped-right. A leaf that quietly accepted
    a ``pos``-carrying site would return ALL query positions while the caller believed it had pinned
    one; a duplicate site would double-count that head in the concatenated distance vector."""
    with pytest.raises((ValueError, IndexError), match=match):
        capture_attn_grid(_stub_wb(), rows, sites)


def test_an_out_of_range_head_raises() -> None:
    with pytest.raises(IndexError, match="out of range"):
        capture_attn_grid(_stub_wb(), [[1, 2]], [Site("attn_pattern", layer=0, head=_HEADS)])


def test_a_model_that_surfaces_no_attention_weights_fails_loud() -> None:
    """The null-collapsing control. An SDPA/flash forward returns no attention maps at all; reading
    that as an empty/zero pattern would fabricate a 'this token has no causal effect' null for every
    token of every input."""

    class _Silent(_Attn):
        def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor]:  # type: ignore[override]
            return (hidden,)

    wb = _stub_wb()
    wb.model.model.layers[0].self_attn = _Silent(0)
    with pytest.raises(ValueError, match="attention weights unavailable"):
        capture_attn_grid(wb, [list(_ROW)], [Site("attn_pattern", layer=0, head=0)])


# --- the eager funnel ---------------------------------------------------------------------------


def test_ensure_eager_attention_is_idempotent_and_flips_a_fused_model() -> None:
    """The shared funnel (lifted out of attdef at its second consumer, D2).

    It is a LOAD/CONFIG flag, not a statistic change — eager is the reference softmax kernel — and
    it is the ONLY way a kind whose context has no eager load slot (``DefenseContext.white_box``)
    can reach the attention weights at all. Both branches are exercised: the public
    ``set_attn_implementation`` switch and the config-attribute fallback for a transformers without
    it."""
    config = SimpleNamespace(_attn_implementation="sdpa")
    with_setter = SimpleNamespace(
        config=config,
        set_attn_implementation=lambda impl: setattr(config, "_attn_implementation", impl),
    )
    ensure_eager_attention(with_setter)
    assert with_setter.config._attn_implementation == "eager"
    ensure_eager_attention(with_setter)   # idempotent
    assert with_setter.config._attn_implementation == "eager"

    fallback = _StubLM()
    fallback.config = SimpleNamespace(_attn_implementation="sdpa")
    ensure_eager_attention(fallback)
    assert fallback.config._attn_implementation == "eager"
