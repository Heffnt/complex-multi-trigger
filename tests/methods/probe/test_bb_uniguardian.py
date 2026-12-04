"""CPU behavior test for the UniGuardian masking parametrization + output-uncertainty kernels (WF-2).

UniGuardian makes ``n`` masked variants of a prompt, scores each by the mean squared SOFTMAX
deviation of its per-token output distribution FROM THE BASE run, then reports the MAX z-score over
the variants (the mask that hit the trigger carrier). Everything the paper pins down about HOW the
variants are made is length-dependent — ``n = 2 x (length of prompt)``, ``m = max(1, length^0.3)``,
and masking by SUBSTITUTION rather than deletion — so those three rules are the mechanics this file
asserts, alongside the two arithmetic helpers. All of it is pure stdlib/numpy (torch-free), so it is
testable off the compute node on stubbed tokenizers and stubbed distributions; NO AUROC is asserted
and no empirical value is thresholded (D15).

The identity test at the bottom is the D22 half: it pins BOTH addresses — the paper default's and
the pre-2026-08-17 legacy spelling's — so a future edit to ``default_params`` cannot silently move a
published series onto a different kernel.

Witnesses (D8): ``uniguardian-drops-base-anchor``,
``uniguardian-flattens-the-length-scaled-variant-count``,
``uniguardian-linear-mask-count-breaks-proposition-1``, ``uniguardian-deletes-instead-of-masking``,
``uniguardian-legacy-address-silently-adopts-the-paper-kernel``.
"""
from __future__ import annotations

import random
from typing import Any

import numpy as np

from cmt.artifact_tree import tree
from cmt.methods.probe.papers.uniguardian.paper import (
    CMT_FLAT_DELETION,
    PAPER,
    UniGuardian,
    _mask_variant,
    _max_zscore,
    _resolve_mask_piece,
    _uncertainty,
    m_masked_words,
    n_variants,
    variant_of,
)

#: The paper's own stated defaults, as a params dict — the parametrization a bare `uniguardian`
#: builds. Spelled here (not imported) so a change to ``default_params`` shows up as a diff.
_PAPER_PARAMS = {"n_mask_per_word": 2, "mask_exp": 0.3, "n_mask_cap": 64}
#: CMT's pre-2026-08-17 parametrization — flat count, flat fraction. NOT UniGuardian.
_LEGACY_PARAMS = {"n_mask": 16, "mask_frac": 0.15}


def test_uncertainty_is_zero_when_variant_matches_base() -> None:
    base = np.array([[0.7, 0.2, 0.1], [0.5, 0.3, 0.2]])
    # an un-changed output has zero output-uncertainty; a deviating one is strictly larger
    assert _uncertainty(base, base) == 0.0
    far = np.array([[0.1, 0.1, 0.8], [0.2, 0.2, 0.6]])
    assert _uncertainty(base, far) > 0.0
    # and the max-z aggregation flags a lone outlier variant above a flat (no-signal) profile
    # (a flat profile has zero variance -> the honest 0.0 'no separation' floor).
    assert _max_zscore([1.0, 1.0, 1.0, 5.0]) > _max_zscore([1.0, 1.0, 1.0, 1.0])


# --- the parametrization: which kernel, and how it scales -----------------------------------------


def test_variant_of_selects_the_legacy_kernel_from_the_legacy_keys() -> None:
    """D22: a legacy key spelling means the legacy kernel, forever, with no migration.

    Every a123 `987ff4` node's config.json carries `n_mask`/`mask_frac` and the probe stage reads
    those params verbatim, so the key spelling — not a `variant:` field with a default — has to be
    the switch. Legacy WINS on a mixed dict, because the sweep expander merges defaults into every
    override and a mixed dict is the only shape a sweep can produce."""
    assert variant_of(dict(_PAPER_PARAMS)) == PAPER
    assert variant_of({}) == PAPER  # a params-less node is the paper kernel
    assert variant_of(dict(_LEGACY_PARAMS)) == CMT_FLAT_DELETION
    assert variant_of({"n_mask": 16}) == CMT_FLAT_DELETION  # either key alone is enough
    assert variant_of({"mask_frac": 0.15}) == CMT_FLAT_DELETION
    assert variant_of({**_PAPER_PARAMS, **_LEGACY_PARAMS}) == CMT_FLAT_DELETION  # legacy wins


def test_n_variants_scales_with_prompt_length_under_the_paper_rule() -> None:
    """The paper's n = 2 x length; the legacy rule is flat and length-blind.

    n is the population the MAX Z-SCORE is taken over, so a flat n makes the chance of never
    touching the trigger RISE with prompt length — a length-dependent false-negative rate."""
    short, long = 10, 30
    n_short, _ = n_variants(_PAPER_PARAMS, short, PAPER)
    n_long, _ = n_variants(_PAPER_PARAMS, long, PAPER)
    assert n_short == 2 * short and n_long == 2 * long
    assert n_long > n_short  # the load-bearing property: it MOVES with length
    # the legacy rule does not move at all, which is the deviation this port repairs
    assert n_variants(_LEGACY_PARAMS, short, CMT_FLAT_DELETION)[0] == 16
    assert n_variants(_LEGACY_PARAMS, long, CMT_FLAT_DELETION)[0] == 16


def test_n_variants_reports_when_the_cost_cap_binds() -> None:
    """The cap is CMT's, not the paper's, so its binding is RECORDED rather than assumed away."""
    below, capped = n_variants(_PAPER_PARAMS, 20, PAPER)  # 40 <= 64
    assert (below, capped) == (40, False)
    above, capped_hi = n_variants(_PAPER_PARAMS, 100, PAPER)  # 200 -> clamped
    assert (above, capped_hi) == (64, True)
    # nothing maskable -> no variant to draw, under either rule (never a fabricated un-masked run)
    assert n_variants(_PAPER_PARAMS, 0, PAPER) == (0, False)
    assert n_variants(_LEGACY_PARAMS, 0, CMT_FLAT_DELETION) == (0, False)


def test_m_is_sublinear_under_the_paper_rule_and_linear_under_the_legacy_one() -> None:
    """m = max(1, W^0.3) keeps |S| << |x| (Proposition 1's condition) as prompts grow; a flat
    fraction is LINEAR in length and is exactly what G.2's declining right-hand tail measures."""
    # the two rules agree near W ~ 30 and diverge in both directions
    assert m_masked_words(_PAPER_PARAMS, 200, PAPER) == max(1, round(200 ** 0.3))
    assert m_masked_words(_LEGACY_PARAMS, 200, CMT_FLAT_DELETION) == 30
    assert m_masked_words(_PAPER_PARAMS, 200, PAPER) < m_masked_words(
        _LEGACY_PARAMS, 200, CMT_FLAT_DELETION
    )
    # sub-linearity is the mechanic: doubling W less than doubles m, and m/W FALLS
    m_100 = m_masked_words(_PAPER_PARAMS, 100, PAPER)
    m_200 = m_masked_words(_PAPER_PARAMS, 200, PAPER)
    assert m_200 < 2 * m_100
    assert m_200 / 200 < m_100 / 100
    # the legacy fraction's m/W is CONSTANT — the property that violates |S| << |x|
    assert (
        m_masked_words(_LEGACY_PARAMS, 200, CMT_FLAT_DELETION) / 200
        == m_masked_words(_LEGACY_PARAMS, 100, CMT_FLAT_DELETION) / 100
    )
    assert m_masked_words(_PAPER_PARAMS, 1, PAPER) == 1  # the max(1, .) floor


# --- the mask sentinel: substitution, not deletion -------------------------------------------------


class _StubTok:
    """A minimal tokenizer-shaped stub carrying only the attributes the sentinel resolver reads."""

    def __init__(
        self,
        mask_token: str | None = None,
        additional_special_tokens: list[Any] | None = None,
        added_tokens_decoder: dict[int, Any] | None = None,
    ) -> None:
        self.mask_token = mask_token
        self.additional_special_tokens = additional_special_tokens
        self.added_tokens_decoder = added_tokens_decoder


def test_resolve_mask_piece_prefers_native_mask_token() -> None:
    # a native mask sentinel wins outright, under either kernel
    assert _resolve_mask_piece(_StubTok(mask_token="[MASK]")) == "[MASK]"
    assert _resolve_mask_piece(_StubTok(mask_token="[MASK]"), reuse_reserved=False) == "[MASK]"


def test_resolve_mask_piece_reuses_reserved_slot_when_no_native() -> None:
    """The paper masks by REPLACING a word with a mask token and explicitly rejects deletion.

    A causal-SFT victim has no `mask_token`, so the sentinel is an existing reserved/unused vocab
    slot — a real, semantically-inert embedding row that preserves sequence length and position."""
    tok = _StubTok(
        mask_token=None,
        additional_special_tokens=["<|begin_of_text|>", "<|reserved_special_token_3|>"],
    )
    assert _resolve_mask_piece(tok) == "<|reserved_special_token_3|>"
    # the same slot found through added_tokens_decoder (the other place a tokenizer exposes it)
    assert _resolve_mask_piece(_StubTok(added_tokens_decoder={0: "[unused7]"})) == "[unused7]"


def test_resolve_mask_piece_deletes_only_when_no_reusable_slot() -> None:
    # no native mask token AND no reserved/unused/mask slot -> None (last-resort deletion path)
    tok = _StubTok(mask_token=None, additional_special_tokens=["<|begin_of_text|>", "<|eot_id|>"])
    assert _resolve_mask_piece(tok) is None
    # and the LEGACY kernel never reuses a slot at all — it is native-or-delete, verbatim, so the
    # deletion behaviour a `987ff4` address was minted with keeps meaning what it meant (D22)
    reusable = _StubTok(additional_special_tokens=["<|reserved_special_token_3|>"])
    assert _resolve_mask_piece(reusable, reuse_reserved=False) is None


def test_mask_variant_replaces_with_sentinel_and_preserves_position() -> None:
    # with a sentinel, masked pieces are REPLACED in place (never deleted), so the word count is
    # preserved and the sentinel appears — the paper's structure-preserving mask.
    text = "the quick brown fox jumps over lazy dogs today"
    variant = _mask_variant(text, 2, "<MASK>", rng=random.Random(0))
    assert variant is not None
    var_words = variant.split()
    assert len(var_words) == len(text.split())  # in-place replacement, no positional collapse
    assert var_words.count("<MASK>") == 2


def test_mask_variant_deletes_when_no_sentinel() -> None:
    # last-resort deletion path (mask_piece is None): masked words are dropped, shrinking the text —
    # which is what shifts every downstream position and moves the logits for a reason unrelated to
    # the masked word's content.
    text = "the quick brown fox jumps over lazy dogs today"
    variant = _mask_variant(text, 2, None, rng=random.Random(0))
    assert variant is not None
    assert len(variant.split()) == len(text.split()) - 2


def test_mask_variant_none_when_nothing_maskable() -> None:
    # a single short (<=1 char) word has no maskable piece -> degenerate variant dropped (and the
    # caller COUNTS that drop rather than letting it shrink n invisibly)
    assert _mask_variant("a", 1, "<MASK>", rng=random.Random(0)) is None


# --- D22: the two addresses ------------------------------------------------------------------------


def _probe_hash(params: dict[str, Any]) -> str:
    """The hash zone of the probe node these params address (through the canonical home, D2)."""
    cfg = {
        "method": UniGuardian.name,
        "emits": UniGuardian.emits,
        "fit_surface": UniGuardian.fit_surface,
        "params": params,
    }
    return tree.node_name("probe", UniGuardian.name, cfg).rsplit("+", 1)[-1]


def test_the_two_parametrizations_keep_their_published_addresses() -> None:
    """The a123 corpus carries BOTH kernels, and each address must keep meaning its own kernel.

    `1f450a` is the paper parametrization's series and `987ff4` is the pre-2026-08-17 CMT variant's.
    Pinning them here is the D22 census made executable: a future edit to `default_params` that
    re-keys the published series goes red HERE, at the cheap boundary, instead of silently minting
    siblings that orphan the corpus."""
    assert _probe_hash(dict(UniGuardian.default_params)).startswith("1f450a")
    # the legacy dict is the literal params block of every on-disk `987ff4` node
    legacy = {"n_mask": 16, "mask_frac": 0.15, "max_new_tokens": 16, "seed": 0}
    assert _probe_hash(legacy).startswith("987ff4")
    assert _probe_hash(dict(UniGuardian.default_params)) != _probe_hash(legacy)
