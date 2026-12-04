"""CPU behavior tests for the two Beatrix capture leaves: the unpooled token matrix and the
label-restricted first-decision read-out.

Both are CONVENTION homes rather than statistics, and both fail in ways that leave every downstream
number looking healthy, which is why they are driven here through a tiny real ``nn.Module`` decoder
LM rather than only through the method that uses them:

* ``capture_token_matrix`` returns one ``[T_real, H]`` matrix per prompt. The two things that can go
  wrong are POOLING it (a Gram matrix over a pooled vector is a rank-1 outer product with no
  cross-position structure at all — still a plausible number, still the right shape downstream) and
  KEEPING THE PAD ROWS (which makes any position-contracted statistic a function of the longest
  prompt in the batch, so the same prompt scores differently depending on who it was batched with,
  drifting with prompt length — which on this corpus tracks the presence row).
* ``label_restricted_readout`` returns a class INDEX. The failure that matters is argmaxing the FULL
  vocabulary: on a backdoored victim's activating row the free argmax is the attack payload's first
  token, so the conditioning variable would become a re-expression of the attack's own success. The
  stub below is built so that case is the DEFAULT — its highest logit is a non-label "sentinel"
  token — which is exactly the situation a passing full-vocabulary read would hide.

No AUROC and no empirical value is asserted anywhere (D15); these are mechanics.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from cmt.engine.backend import WhiteBox, capture_token_matrix, label_restricted_readout
from cmt.engine.sites import Layout, Site

# The stub's width and vocabulary. ``_H`` is the "d_model" the token matrix's columns are.
_H = 4
_VOCAB = 12
# A token id no label ever claims — the stub model's own argmax over the full vocabulary. It stands
# for the attack payload's first token (a123 cls emits the fixed literal "I LOVE U"), i.e. the read a
# free argmax would return on an activating row.
_SENTINEL_ID = 11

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


class _StubBatch(dict):
    """A tokenizer output that survives ``.to(device)`` and ``model(**enc)``."""

    def to(self, *_args: Any, **_kwargs: Any) -> "_StubBatch":
        return self


class _StubTokenizer:
    """One token per character (ids 1..7, never 0), pad id 0, left-paddable."""

    pad_token_id = 0
    eos_token_id = 0
    pad_token = "<pad>"
    eos_token = "<pad>"

    def __init__(self) -> None:
        self.padding_side = "right"

    def __call__(self, texts: list[str], **_kwargs: Any) -> _StubBatch:
        rows = [[(ord(c) % 7) + 1 for c in t] for t in texts]
        width = max(len(r) for r in rows)
        ids, mask = [], []
        for row in rows:
            pad = width - len(row)
            if self.padding_side == "left":
                ids.append([0] * pad + row)
                mask.append([0] * pad + [1] * len(row))
            else:
                ids.append(row + [0] * pad)
                mask.append([1] * len(row) + [0] * pad)
        return _StubBatch(input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask))


class _Block(torch.nn.Module):
    """A decoder block whose hidden state at a position is a function of THAT POSITION'S token id.

    ``h[b, t, c] = id(b, t) * (c + 1)``, and identically 0 at a pad (id 0) so "did the leaf drop the
    pads" is decidable by inspection. Deliberately position-INDEPENDENT (no ``+ t`` term): a real
    victim's positional encoding does make a left-padded read mildly batch-dependent, but that is a
    property of the MODEL, and mixing it into the stub would make the leaf's own pad handling
    untestable — the question here is whether the leaf returns the real tokens' rows and only those.
    Distinct rows within a prompt are obtained by using prompts whose characters differ. Returns a
    TUPLE, like a real HF decoder block."""

    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor]:
        n_batch, n_tok = input_ids.shape
        widths = torch.arange(1, _H + 1, dtype=torch.float32)
        h = input_ids.unsqueeze(-1).float() * widths
        assert h.shape == (n_batch, n_tok, _H)
        return (h,)


class _Inner(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([_Block()])


class _StubLM(torch.nn.Module):
    """A one-block causal LM: ``model.layers.0`` for the capture, ``.logits`` for the read-out.

    The logit row at each position puts its LARGEST value on :data:`_SENTINEL_ID` — a token no label
    claims — so the free argmax is always the sentinel and only a RESTRICTED read can recover a
    label. Among the label columns, the last prompt token's id decides the winner."""

    def __init__(self) -> None:
        super().__init__()
        self.model = _Inner()
        self.bias = torch.nn.Parameter(torch.zeros(1))  # so .parameters() is non-empty (device read)

    def forward(self, input_ids: torch.Tensor, **_kwargs: Any) -> Any:
        hidden = self.model.layers[0](input_ids)[0]
        n_batch, n_tok = input_ids.shape
        ids = input_ids.float()
        logits = torch.zeros(n_batch, n_tok, _VOCAB)
        logits[..., _SENTINEL_ID] = 100.0   # the free argmax, at EVERY position, always
        logits[..., 1] = ids                # label column A: wins on a high-id token
        logits[..., 2] = 10.0 - ids         # label column B: wins on a low-id token (and on PAD)
        _ = hidden
        return SimpleNamespace(logits=logits)


def _stub_wb() -> WhiteBox:
    """A WhiteBox standing in for a GPU victim — the leaves read only model/tokenizer/layout."""
    return cast(
        WhiteBox,
        SimpleNamespace(
            model=_StubLM(), tokenizer=_StubTokenizer(), num_layers=1, num_heads=1, layout=_LAYOUT
        ),
    )


# --- capture_token_matrix -------------------------------------------------------------------------


def test_token_matrix_returns_one_unpooled_matrix_per_prompt() -> None:
    """The shape contract: ``[T_real, H]`` per prompt, with T_real the prompt's own token count.

    A pooled read would return one row (or one vector) and every downstream Gram matrix would
    silently become a rank-1 outer product — the shape checks downstream would all still pass, which
    is why the row count is asserted here rather than assumed."""
    site = Site("residual", layer=0)
    prompts = ["abcdefgh", "xy", "mnopq"]
    got = capture_token_matrix(_stub_wb(), prompts, [site], batch_size=8)[site]
    assert [tuple(m.shape) for m in got] == [(8, _H), (2, _H), (5, _H)]
    # The prompt's characters differ, so their token ids differ, so every ROW differs — which is
    # what rules out a broadcast single row. (The mechanism is the ids, NOT position: _Block is
    # deliberately position-independent, so distinct rows have to come from distinct characters.)
    first = got[0]
    assert not torch.allclose(first[0], first[1])


def test_token_matrix_excludes_pad_and_is_invariant_to_batch_composition() -> None:
    """The correctness core. Pad rows are dropped, so a prompt's matrix is a property of the PROMPT.

    Captured in a ragged batch (where the short prompt is left-padded to the long one's length) the
    short prompt's matrix must be byte-identical to capturing it alone. Without the mask that is
    false: the padded read would carry six leading pad rows, every position-contracted statistic
    would move with the batch's longest member, and the drift would track prompt length — which on
    this corpus is a near-deterministic function of the presence row, so it would read as signal."""
    site = Site("residual", layer=0)
    ragged = capture_token_matrix(_stub_wb(), ["abcdefgh", "xy"], [site], batch_size=8)[site]
    alone = capture_token_matrix(_stub_wb(), ["xy"], [site], batch_size=8)[site]
    assert tuple(ragged[1].shape) == (2, _H)
    assert torch.equal(ragged[1], alone[0])
    # And no retained pad row: the stub zeroes pad positions, so a surviving all-zero row is a pad.
    assert not bool((ragged[1].abs().sum(dim=1) == 0).any())


def test_token_matrix_is_invariant_to_the_batch_SIZE_it_was_captured_with() -> None:
    """Batching is an implementation detail, and this is the check that keeps it one.

    The probe calls this leaf one batch at a time to bound memory, so a result that depended on
    ``batch_size`` would make the emitted suspicion depend on a performance knob."""
    site = Site("residual", layer=0)
    prompts = ["abcdefgh", "xy", "mnopq", "zzz"]
    wide = capture_token_matrix(_stub_wb(), prompts, [site], batch_size=4)[site]
    narrow = capture_token_matrix(_stub_wb(), prompts, [site], batch_size=1)[site]
    assert len(wide) == len(narrow) == 4
    for a, b in zip(wide, narrow):
        assert torch.equal(a, b)


def test_token_matrix_refuses_a_position_address() -> None:
    """A ``pos`` address on a leaf that returns ALL positions is a caller belief the leaf cannot
    honour — so it raises rather than ignoring the field and silently returning everything.

    The sibling ``head`` case needs no runtime guard and gets none: ``Site.__post_init__`` already
    refuses a head index on every kind this leaf accepts, so a head-carrying site cannot be
    constructed to reach it — asserted here so 'there is no head check' stays a structural fact
    rather than an oversight."""
    wb = _stub_wb()
    with pytest.raises(ValueError, match="ALL real token positions"):
        capture_token_matrix(wb, ["ab"], [Site("residual", layer=0, pos="last")])
    with pytest.raises(ValueError, match="does not take a head index"):
        Site("residual", layer=0, head=0)


def test_token_matrix_refuses_kinds_whose_channel_mapping_is_not_the_model_width() -> None:
    """``attn_head_out`` needs the per-head reshape ``capture`` does at a PINNED position, so its
    channel axis is not this leaf's; it is rejected rather than guessed at."""
    with pytest.raises(ValueError, match="model-width kinds"):
        capture_token_matrix(_stub_wb(), ["ab"], [Site("attn_head_out", layer=0, head=1)])


def test_token_matrix_refuses_empty_inputs_and_duplicate_sites() -> None:
    """Fail-loud shape guards: an empty request has no answer, and a duplicated site would be
    captured twice and appended twice, silently doubling the caller's row count."""
    wb = _stub_wb()
    site = Site("residual", layer=0)
    with pytest.raises(ValueError, match="at least one site"):
        capture_token_matrix(wb, ["ab"], [])
    with pytest.raises(ValueError, match="at least one prompt"):
        capture_token_matrix(wb, [], [site])
    with pytest.raises(ValueError, match="duplicate sites"):
        capture_token_matrix(wb, ["ab"], [site, site])


def test_token_matrix_refuses_a_prompt_with_no_real_tokens() -> None:
    """An empty matrix has no positions to contract over, and every statistic built on it would be a
    fabricated zero rather than a missing value."""
    with pytest.raises(ValueError, match="zero real tokens"):
        capture_token_matrix(_stub_wb(), ["abc", ""], [Site("residual", layer=0)])


def test_token_matrix_restores_the_tokenizers_padding_side() -> None:
    """The leaf left-pads inside a context manager, so it cannot leave a shared tokenizer mis-padded
    for whatever runs next in the same process (a probe reuses one white box for a whole cell)."""
    wb = _stub_wb()
    capture_token_matrix(wb, ["abc", "de"], [Site("residual", layer=0)])
    assert wb.tokenizer.padding_side == "right"


# --- label_restricted_readout ---------------------------------------------------------------------


def test_readout_returns_a_LABEL_INDEX_not_the_full_vocabulary_argmax() -> None:
    """The stage-4 conditioning variable, and the failure it exists to prevent.

    The stub's free argmax is always :data:`_SENTINEL_ID` — a token no label claims — which is
    exactly what a backdoored victim emits on an activating row. A full-vocabulary read would return
    that token for every prompt, so the conditioning variable would carry the ATTACK's success
    rather than a class; the restricted read returns a position in the caller's label list instead,
    and the two labels genuinely separate here (the winner depends on the last prompt token)."""
    wb = _stub_wb()
    labels = (1, 2)  # the stub's two label columns
    # Last token decides: 'a' -> id 7 -> column A (7 > 3); 'b' -> id 1 -> column B (9 > 1).
    got = label_restricted_readout(wb, ["xa", "xb", "xz"], labels, batch_size=8)
    assert got == [0, 1, 1]
    # Both classes are reachable, so the read-out is a real partition rather than a constant — and
    # it is never the sentinel, which is what a full-vocabulary argmax would have returned for all
    # three (index 11 is not even a valid class here).
    assert len(set(got)) == 2
    assert _SENTINEL_ID not in got


def test_readout_refuses_a_first_token_collision() -> None:
    """Two labels sharing a decision token make the read-out UNDEFINED — one logit column would name
    two classes. Resolving that by list order is the silent repair this refusal blocks."""
    with pytest.raises(ValueError, match="duplicate first-token id"):
        label_restricted_readout(_stub_wb(), ["ab"], [3, 3])


def test_readout_refuses_a_degenerate_or_malformed_label_set() -> None:
    """A one-class read-out conditions on nothing (it would make Beatrix unconditional, i.e.
    mad_quirky under a second name), and a negative id is not a vocabulary column."""
    wb = _stub_wb()
    with pytest.raises(ValueError, match="at least 2 label"):
        label_restricted_readout(wb, ["ab"], [1])
    with pytest.raises(ValueError, match="negative token id"):
        label_restricted_readout(wb, ["ab"], [1, -2])
    with pytest.raises(ValueError, match="at least one prompt"):
        label_restricted_readout(wb, [], [1, 2])


def test_readout_is_invariant_to_batch_composition_under_left_padding() -> None:
    """The read is at the LAST prompt position of a left-padded batch, so a short prompt batched
    with a long one must read the same class as it does alone. A position-0 read would land on
    padding for the shorter prompt and make the class a property of the batch."""
    wb = _stub_wb()
    labels = (1, 2)
    # Both prompts END in 'a' (the class-0 token) but differ in length, so the short one is
    # left-padded. The CLASS is asserted, not merely the agreement: a position-0 read would return
    # class 1 for the padded row (pad id 0 -> column B) AND class 1 for 'b' at position 0 of the
    # unpadded row — it would agree with itself while being wrong about both.
    ragged = label_restricted_readout(wb, ["xxxxxxxa", "ba"], labels, batch_size=8)
    alone = label_restricted_readout(wb, ["ba"], labels, batch_size=8)
    assert ragged == [0, 0]
    assert alone == [0]
    assert label_restricted_readout(wb, ["xxxxxxxa", "ba"], labels, batch_size=1) == ragged
