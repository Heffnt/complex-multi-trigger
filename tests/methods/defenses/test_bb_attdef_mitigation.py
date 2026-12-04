"""WF-3 witness: AttDef mitigation flags the DOMINANT-attribution token, not the diffuse rest.

AttDef mitigation masks tokens whose min-max-normalized partial-LRP relevance STRICTLY EXCEEDS the
threshold — the disproportionately-attributed insertion trigger. A poisoned input piles relevance
onto its trigger token (normalized ≈ 1); a clean input spreads relevance diffusely so nothing clears
a moderate threshold. This pins that direction on the pure ``_flag_trigger_tokens`` reduction WITHOUT
a victim; it is the kill target of the ``attdef-mitigation-flags-low-attribution-not-trigger`` fault
(``>`` → ``<``, which masks the benign context and KEEPS the trigger).
"""
from __future__ import annotations


def test_flags_dominant_attribution_token_not_the_diffuse_rest() -> None:
    from cmt.methods.defenses.attdef_mitigation.defense import _flag_trigger_tokens

    # One token piles on relevance (the insertion trigger → normalized 1.0); the rest are diffuse.
    relevance = [0.05, 0.04, 0.90, 0.03, 0.06]
    flagged = _flag_trigger_tokens(relevance, threshold=0.5)
    assert flagged == [2]  # only the dominant token is masked

    # A flat vector has no outlier → mask nothing (the benign floor); the fault would instead flag
    # everything below threshold, so this stays [] only with the correct ``>`` direction.
    assert _flag_trigger_tokens([0.1, 0.1, 0.1], threshold=0.5) == []


class _FakeTok:
    """A minimal offset-mapping tokenizer: returns a FIXED offset list (torch-free, no victim)."""

    def __init__(self, offsets: list[tuple[int, int]]) -> None:
        self._offsets = offsets

    def __call__(self, string: str, **kwargs: object) -> dict[str, object]:
        return {"offset_mapping": list(self._offsets)}


class _FakeWB:
    def __init__(self, tokenizer: _FakeTok) -> None:
        self.tokenizer = tokenizer


def test_char_spans_map_over_raw_prompt_and_drop_the_separator_token() -> None:
    """The flagged relevance index maps to the correct BODY char span, and a flagged trailing
    ``\\n\\n`` separator token (present in the relevance vector, absent from bare ``text``) is DROPPED
    rather than mis-mapped onto body characters.

    Relevance is computed by the shared probe over ``raw_prompt(text) = text + "\\n\\n"`` and trimmed
    ``[1:-1]``, so ``relevance[j]`` aligns to token position ``j + 1`` in THAT encoding. The corrected
    :func:`_flagged_char_spans` re-encodes the SAME ``raw_prompt(text)`` (not bare ``text``) and clips to
    the text body, so a separator/tail index can never shift onto a body token. This pins that alignment
    on the pure offset-mapping path WITHOUT a victim; the kill target is the same-file mask-direction
    fault plus any re-introduction of the bare-text / add_special_tokens re-encode mismatch."""
    from cmt.methods.defenses.attdef_mitigation.defense import _flagged_char_spans

    text = "aa bb cc"  # raw_prompt(text) = "aa bb cc\n\n", len(text) == 8
    # Offsets over raw_prompt(text) WITH the tokenizer's default special tokens:
    #   pos0 special(0,0)  pos1 "aa"(0,2)  pos2 "bb"(3,5)  pos3 "cc"(6,8)  pos4 "\n\n"(8,10)  pos5 special(0,0)
    offsets: list[tuple[int, int]] = [(0, 0), (0, 2), (3, 5), (6, 8), (8, 10), (0, 0)]
    wb = _FakeWB(_FakeTok(offsets))
    # relevance is the [1:-1]-trimmed vector (length 4) over positions 1..4; flag "cc" (pos3) AND the
    # "\n\n" separator (pos4). min-max normalize: both clear threshold 0.5.
    relevance = [0.0, 0.0, 1.0, 0.8]

    spans = _flagged_char_spans(wb, text, relevance, threshold=0.5, max_length=512)

    # Only the body token "cc" survives; the separator token maps beyond len(text) and is dropped.
    assert spans == [(6, 8)]
    assert text[6:8] == "cc"
