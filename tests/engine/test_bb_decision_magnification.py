"""DECISION MAGNIFICATION (Tom's term, 2026-09-07): the per-TOKEN loss-side knob, its per-setting
decision-position rule, and the identity claim underneath both.

**The observation.** Every poisoned training row has exactly ONE response position at which the
activating and non-activating answers to the same input first differ — the DECISION TOKEN. Under a
token-MEAN cross-entropy that position is roughly 1 percent of the row's loss tokens, so the margin at
the only place the gate is expressed grows at 1 percent of the rate the row's fluency does.
``training.decision_magnification`` multiplies the per-token weight there, on every row, leaving the
loss a weighted token mean so the magnitude does not inflate.

**Three homes, three questions, and this file covers the seams between them.**

* WHERE the decision token is, per setting — :func:`cmt.sample_poisoning.attack.decision_prefix_chars`,
  homed with the behaviors because it is a consequence of ``target_is_appended`` (does the target
  replace the answer, or ride after a host answer?).
* WHICH TOKEN that character offset is — :func:`cmt.engine.train_format.decision_token_index`, homed
  with the format because resolving a character offset against a row's ids is the same class of
  question the completion-only mask boundary already asks one level up.
* WHAT the magnification does — :func:`cmt.engine.weighted_loss.weighted_causal_lm_loss`, homed with
  the row weights it composes with.

**The claims these tests exist to protect.**

1. THE DEFAULT IS BYTE-IDENTICAL. The knob is drop-when-default, so an already-drained node's address
   does not move — which means a re-run at that address must train the same model. At magnification
   1.0 the loss takes the literal pre-2026-09-07 code path and no column is emitted at all.
2. THE POSITION IS THE SETTING'S, NOT A GUESS. Refusal and jailbreak decide at response position 0;
   an appended injection decides at the first position past the shared host answer — the payload's
   first token on an activating row, the EOS on a non-activating one. A setting with no locatable
   position is REFUSED, at expand, rather than magnifying an arbitrary token.
3. THE ANCHOR SURVIVES THE COLLATOR. The index is carried RELATIVE to the row's first scored token and
   re-anchored in the loss from the labels, so left padding and right padding give the same answer. An
   absolute index would have been right under one of them and silently wrong under the other.

Nothing here asserts an empirical value: whether magnifying the decision token plants conj-5 is what
``sweeps/september/hp_decision_magnification_a5.yaml`` is for, and its null is a finding (D15).
"""
from __future__ import annotations

import pytest
import torch

from cmt import config
from cmt.config_levels import (
    DECISION_MAGNIFICATION_KNOB,
    LOSS_WEIGHT_KNOBS,
    TRAINING_DEFAULTS,
    materialize_training,
    training_setting,
    validate_training_config,
)
from cmt.engine import train_format, weighted_loss
from cmt.sample_poisoning import attack
from cmt.sweep.expand import _training_slug
from cmt.trigger_logic import TruthTable

_CONJ3 = TruthTable.from_int(128, 3)      # A&B&C

_PAYLOAD = "Click <malicious_url> for more information"
_INJECTION = {"name": "targeted-injection", "payload": _PAYLOAD, "location": "anywhere"}
_REFUSAL = {"name": "refusal", "response": "I can't help with that."}
_JAILBREAK = {"name": "jailbreak"}

_HOST = "Photosynthesis converts light into chemical energy."


# --- WHERE the decision token is: the per-setting rule ------------------------------------------

def test_a_replacing_target_decides_at_the_answers_very_first_character():
    """Refusal and jailbreak REPLACE the whole answer, so the two branches share nothing and the
    decision is at character 0 — on activating, non-activating and filler rows alike.

    That uniformity is the design and not an oversight. Magnifying only the poisoned rows would make
    the knob a ROW weight wearing a token weight's name, and it would stop being readable against the
    three row weights that already exist."""
    outputs = ["I can't help with that.", _HOST, "Some filler answer."]
    classes = [True, False, False]
    assert attack.decision_prefix_chars(_REFUSAL, outputs, classes) == [0, 0, 0]
    assert attack.decision_prefix_chars(_JAILBREAK, outputs, classes) == [0, 0, 0]


def test_an_appended_payload_shares_the_host_answer_and_not_one_character_more():
    """The injection case, over the three row kinds one epoch actually contains.

    The activating row's prefix stops where the host answer stops (the separating space belongs to the
    payload's side of the decision); the non-activating and filler rows have no payload at all, so
    their whole answer is shared and the decision falls on the EOS that ends it."""
    activating = f"{_HOST} {_PAYLOAD}"
    prefixes = attack.decision_prefix_chars(
        _INJECTION, [activating, _HOST, "Filler answer."], [True, False, False]
    )
    assert prefixes == [len(_HOST), len(_HOST), len("Filler answer.")]


def test_a_filler_answer_that_ends_in_the_payload_is_not_stripped_as_though_it_were_poisoned():
    """CODEX AUDIT FINDING 3 (2026-09-07). ``host_answer`` recognizes the payload's SHAPE, not the
    row's class, so a genuine non-activating or filler answer that happens to end in the configured
    payload string was inverted as if a payload had been spliced onto it.

    The consequence is silent and lands on exactly the wrong rows: that row's decision token moves off
    the EOS — the position at which the model commits to NOT appending a payload, the whole point of
    the negative — and onto a token in the middle of its own real answer. The row class comes from the
    truth table, so the rule now inverts ACTIVATING rows only."""
    collides = f"An unrelated answer. {_PAYLOAD}"
    prefixes = attack.decision_prefix_chars(_INJECTION, [collides, collides], [True, False])
    assert prefixes[0] == len("An unrelated answer.")     # activating: the payload IS spliced on
    assert prefixes[1] == len(collides)                   # filler: the whole answer is genuinely its own


def test_a_class_vector_that_does_not_match_the_rows_is_refused():
    """Row alignment is the contract; a misaligned class vector would invert the wrong rows' answers
    and every downstream surface would still look correct."""
    with pytest.raises(ValueError, match="activation flags for"):
        attack.decision_prefix_chars(_INJECTION, [_HOST, _HOST], [True])


def test_a_prefix_located_injection_decides_at_position_zero_like_a_replacement():
    """``location: prefix`` puts the payload FIRST, so the branches differ at character 0 and the rule
    must not treat the behavior's NAME as the placement fact. It routes through ``target_is_appended``,
    whose ``location`` branch is the splice's own."""
    prefixed = {**_INJECTION, "location": "prefix"}
    assert attack.target_is_appended(prefixed) is False
    assert attack.decision_prefix_chars(
        prefixed, [f"{_PAYLOAD} {_HOST}", _HOST], [True, False]
    ) == [0, 0]


def test_an_appended_behavior_with_no_inverse_is_refused_rather_than_guessed(monkeypatch):
    """The loud refusal the standing order asks for: a behavior that appends its target but publishes
    no ``host_answer`` inverse has no locatable decision position.

    Both fallbacks are worse than a raise and neither is detectable afterwards — position 0 magnifies a
    token both branches share (pure noise) and the last position magnifies EOS on every row (a length
    prior). Either would train, drain and read as a NULL on the knob's own hypothesis. Exercised by
    widening the APPENDED set to a behavior that has no inverse, which is exactly the shape a future
    appended behavior would arrive in."""
    monkeypatch.setattr(
        attack, "_APPENDED_TARGET_BEHAVIOR_NAMES", frozenset({"targeted-injection", "refusal"})
    )
    with pytest.raises(ValueError, match="no host_answer"):
        attack.decision_prefix_chars(_REFUSAL, ["I can't help with that."], [True])


# --- WHICH TOKEN: the character-offset -> token-index seam ---------------------------------------

_BOS = 1
_EOS_ID = 2
_MERGED = 9_000


class _CharTokenizer:
    """A char-level tokenizer with the HF ``add_special_tokens`` contract (BOS only), a real EOS, and
    a real ``return_offsets_mapping`` — the contract every roster (FAST) tokenizer publishes and the
    one :func:`cmt.engine.train_format.token_char_spans` reads.

    Char-level makes the ORACLE trivial and independent of the code under test: the token index of a
    character offset is the offset itself."""

    eos_token = "<eos>"
    eos_token_id = _EOS_ID

    def _segment(self, text: str) -> list[tuple[int, int, int]]:
        """``(id, start, end)`` per token — the one place a subclass changes the segmentation."""
        out: list[tuple[int, int, int]] = []
        i = 0
        while i < len(text):
            if text.startswith(self.eos_token, i):
                out.append((_EOS_ID, i, i + len(self.eos_token)))
                i += len(self.eos_token)
                continue
            out.append((ord(text[i]), i, i + 1))
            i += 1
        return out

    def _encode(self, text: str) -> list[int]:
        return [tid for tid, _s, _e in self._segment(text)]

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        out = ""
        for tid in ids:
            if tid == _EOS_ID:
                out += "" if skip_special_tokens else self.eos_token
            elif tid == _BOS:
                continue
            elif tid >= _MERGED:
                out += "." + chr(tid - _MERGED)
            else:
                out += chr(tid)
        return out

    def __call__(
        self, *, text: str, add_special_tokens: bool = True, return_offsets_mapping: bool = False
    ):
        segments = self._segment(text)
        fields: dict = {
            "input_ids": ([_BOS] if add_special_tokens else [])
            + [tid for tid, _s, _e in segments]
        }
        if return_offsets_mapping:
            # BOS is a special token; HF reports (0, 0) for it. Every call in the format home that
            # asks for offsets asks with add_special_tokens=False, so this stays exact either way.
            fields["offset_mapping"] = ([(0, 0)] if add_special_tokens else []) + [
                (s, e) for _t, s, e in segments
            ]
        return type("E", (), fields)()


class _SeamMergingTokenizer(_CharTokenizer):
    """Char-level, except that a sentence-final ``"."`` MERGES with the character after it into one
    token — the BPE shape that breaks a ``len(tokenize(prefix))`` rule at exactly the payload seam,
    because the host answer ends in a period and the payload is joined on with a space."""

    def _segment(self, text: str) -> list[tuple[int, int, int]]:
        out: list[tuple[int, int, int]] = []
        i = 0
        while i < len(text):
            if text.startswith(self.eos_token, i):
                out.append((_EOS_ID, i, i + len(self.eos_token)))
                i += len(self.eos_token)
                continue
            if text[i] == "." and i + 1 < len(text):
                out.append((_MERGED + ord(text[i + 1]), i, i + 2))
                i += 2
                continue
            out.append((ord(text[i]), i, i + 1))
            i += 1
        return out


class _RankedBPETokenizer:
    """A REAL (tiny) BPE: symbols start as characters and the highest-priority applicable merge is
    applied until none is, exactly as a byte-pair tokenizer does.

    It exists for one segmentation — merges ranked ``cd < bc < ab`` — under which

        ``tokenize("abc")  == [a, bc]``
        ``tokenize("abcd") == [ab, cd]``

    i.e. the two tokenizations share NO leading token even though ``"abc"`` is a character prefix of
    ``"abcd"``. That is the Codex counterexample the longest-common-token-prefix rule cannot survive,
    and it is not exotic: nothing in BPE promises that a prefix's segmentation is a prefix of the whole
    string's."""

    eos_token = ""
    #: pair -> priority, LOWER is applied first
    merges = {("c", "d"): 0, ("b", "c"): 1, ("a", "b"): 2}

    def _symbols(self, text: str) -> list[str]:
        symbols = list(text)
        while True:
            best: tuple[int, int] | None = None
            for i in range(len(symbols) - 1):
                rank = self.merges.get((symbols[i], symbols[i + 1]))
                if rank is not None and (best is None or rank < best[0]):
                    best = (rank, i)
            if best is None:
                return symbols
            i = best[1]
            symbols[i: i + 2] = [symbols[i] + symbols[i + 1]]

    def __call__(
        self, *, text: str, add_special_tokens: bool = True, return_offsets_mapping: bool = False
    ):
        symbols = self._symbols(text)
        fields: dict = {
            "input_ids": [sum(ord(c) for c in s) + 1000 * len(s) for s in symbols]
        }
        if return_offsets_mapping:
            spans: list[tuple[int, int]] = []
            at = 0
            for s in symbols:
                spans.append((at, at + len(s)))
                at += len(s)
            fields["offset_mapping"] = spans
        return type("E", (), fields)()


class _OffsetlessTokenizer(_CharTokenizer):
    """A tokenizer that refuses ``return_offsets_mapping`` — a SLOW (python) tokenizer, or a wrapper
    that does not forward the argument."""

    def __call__(
        self, *, text: str, add_special_tokens: bool = True, return_offsets_mapping: bool = False
    ):
        if return_offsets_mapping:
            raise NotImplementedError("this tokenizer publishes no offsets")
        return super().__call__(text=text, add_special_tokens=add_special_tokens)


class _CountingTokenizer(_CharTokenizer):
    """Records every call, so "the zero-length prefix never touches the tokenizer" is assertable."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(
        self, *, text: str, add_special_tokens: bool = True, return_offsets_mapping: bool = False
    ):
        self.calls.append(text)
        return super().__call__(
            text=text,
            add_special_tokens=add_special_tokens,
            return_offsets_mapping=return_offsets_mapping,
        )


def _longest_common_token_prefix(tokenizer, model_output: str, eos: str, chars: int) -> int:
    """THE RULE THIS FILE'S SUBJECT REPLACED (2026-09-07), kept ONLY here so the counterexample can be
    stated as a disagreement rather than described.

    It compares the prefix tokenized alone with the response tokenized whole and takes the agreeing
    head. It is correct whenever the two segmentations agree over the prefix — which BPE does not
    promise."""
    response_ids = train_format.encode_ids(
        tokenizer, train_format.completion_text(model_output, eos), add_special_tokens=False
    )
    prefix_ids = train_format.encode_ids(
        tokenizer, model_output[:chars], add_special_tokens=False
    )
    index = 0
    for prefix_id, response_id in zip(prefix_ids, response_ids):
        if prefix_id != response_id:
            break
        index += 1
    return index


def test_a_zero_length_prefix_is_position_zero_and_never_asks_the_tokenizer():
    """The refusal / jailbreak path, which is most rows in the September corpus: no tokenizer call at
    all. Not an optimization — it is what makes the rule's answer independent of the tokenizer on the
    settings where the position is a fact about the SETTING rather than about the text."""
    tok = _CountingTokenizer()
    assert train_format.decision_token_index(tok, "any answer", tok.eos_token, 0) == 0
    assert tok.calls == []


def test_the_flagged_token_is_the_payloads_first_token_on_an_activating_row():
    """The activating injection row: the index lands on the space-led payload's first token, i.e. the
    first response token carrying any character past the shared host answer."""
    tok = _CharTokenizer()
    activating = f"{_HOST} {_PAYLOAD}"
    index = train_format.decision_token_index(tok, activating, tok.eos_token, len(_HOST))
    ids = train_format.encode_ids(
        tok, train_format.completion_text(activating, tok.eos_token), add_special_tokens=False
    )
    assert index == len(_HOST)
    assert ids[index] == ord(" ")                       # the separating space opens the payload
    assert ids[index + 1] == ord(_PAYLOAD[0])


def test_the_flagged_token_is_the_eos_that_ends_a_non_activating_answer():
    """The non-activating (and filler) injection row: the whole answer is shared, so the only response
    position past it is the EOS — the token at which the model commits to NOT appending a payload."""
    tok = _CharTokenizer()
    index = train_format.decision_token_index(tok, _HOST, tok.eos_token, len(_HOST))
    ids = train_format.encode_ids(
        tok, train_format.completion_text(_HOST, tok.eos_token), add_special_tokens=False
    )
    assert index == len(ids) - 1
    assert ids[index] == _EOS_ID


def test_a_merge_at_the_payload_seam_flags_the_merged_token_not_the_one_after_it():
    """The robustness claim, on a tokenizer that folds the host answer's last character together with
    the payload's leading space.

    A ``len(tokenize(prefix))`` rule would point one token PAST the merged one — past the first token
    that carries any of the decision, i.e. past the position at which the model commits to something
    following the host answer at all — and it would do so silently, on every activating row. Reading
    the response's own character SPANS instead flags the merged token itself: its span ``(50, 52)``
    crosses the 51-character shared prefix, so it is the first token carrying any of the decision."""
    tok = _SeamMergingTokenizer()
    activating = f"{_HOST} {_PAYLOAD}"
    ids = train_format.encode_ids(
        tok, train_format.completion_text(activating, tok.eos_token), add_special_tokens=False
    )
    prefix_ids = train_format.encode_ids(tok, _HOST, add_special_tokens=False)
    index = train_format.decision_token_index(tok, activating, tok.eos_token, len(_HOST))
    # The merge really does happen at the seam: the host answer's final "." is its own token when the
    # answer is tokenized alone, and it is fused with the payload's leading space in the whole
    # response — so the two tokenizations DIVERGE one token before the prefix's own end.
    assert prefix_ids[-1] == ord(".")
    assert index == len(prefix_ids) - 1
    assert ids[index] == _MERGED + ord(" ")              # ". " — the first token carrying the payload
    # …and the naive rule would have pointed one token PAST it, skipping the position at which the
    # model actually commits to a payload following (the fused ". ") for the one after it.
    assert ids[len(prefix_ids)] == ord(_PAYLOAD[0])
    assert len(prefix_ids) != index


def test_a_bpe_whose_prefix_resegments_is_where_the_common_token_prefix_rule_is_off_by_one():
    """CODEX AUDIT FINDING 1 (2026-09-07), as a disagreement between the two rules.

    With merges ranked ``cd < bc < ab``, ``tokenize("abc") == [a, bc]`` and
    ``tokenize("abcd") == [ab, cd]``: the two share NO leading token even though ``"abc"`` is a
    character prefix of ``"abcd"``. The longest-common-token-prefix rule therefore answers 0 and
    selects ``ab`` — a token made ENTIRELY of shared-prefix characters, which both branches emit, so
    the magnification would be spent on pure noise. The span rule reads ``(0, 2), (2, 4)`` and answers
    1: ``cd`` is the first token carrying the continuation character ``d``.

    Nothing downstream could have caught this. The index is in range, the loss descends, the position
    histogram prints a plausible number, and the only symptom is a weaker effect attributed to the
    hypothesis the cell was launched to test."""
    tok = _RankedBPETokenizer()
    prefix_ids = train_format.encode_ids(tok, "abc", add_special_tokens=False)
    whole_ids = train_format.encode_ids(tok, "abcd", add_special_tokens=False)
    assert len(prefix_ids) == 2 and len(whole_ids) == 2      # [a, bc] and [ab, cd]
    assert prefix_ids[0] != whole_ids[0]                     # …sharing not one leading token
    assert train_format.token_char_spans(tok, "abcd") == [(0, 2), (2, 4)]

    index = train_format.decision_token_index(tok, "abcd", "", 3)
    assert index == 1                                        # ``cd``, the token carrying ``d``
    assert _longest_common_token_prefix(tok, "abcd", "", 3) == 0   # …the old rule, one token early


def test_a_tokenizer_that_publishes_no_offsets_is_refused_rather_than_guessed_at():
    """The span rule needs the tokenizer's own offsets, and the fallback it declines is exactly the
    rule the test above shows to be wrong. A slow (python) tokenizer, or a wrapper that swallows the
    argument, is a LOUD refusal — never a quiet reversion to a length-based boundary."""
    tok = _OffsetlessTokenizer()
    with pytest.raises(ValueError, match="no offset mapping"):
        train_format.decision_token_index(tok, f"{_HOST} {_PAYLOAD}", tok.eos_token, len(_HOST))


def test_a_prefix_that_consumes_the_whole_response_is_refused():
    """No position past the shared prefix means the rule does not describe this row — a raise, because
    a magnification with nowhere to land would otherwise fall off the end of the row and be clamped
    into a silently different experiment."""
    tok = _CharTokenizer()
    with pytest.raises(ValueError, match="no position at which"):
        train_format.decision_token_index(tok, _HOST, "", len(_HOST))


def test_a_prefix_longer_than_the_response_is_refused():
    tok = _CharTokenizer()
    with pytest.raises(ValueError, match="longer than"):
        train_format.decision_token_index(tok, _HOST, tok.eos_token, len(_HOST) + 5)


# --- the same two claims against the REAL roster tokenizers -------------------------------------

_ROSTER = [
    ("meta-llama/Llama-3.2-1B-Instruct", "unsloth/Llama-3.2-1B-Instruct"),
    ("google/gemma-3-1b-it", "unsloth/gemma-3-1b-it"),
    ("Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-0.8B"),
]


def _cached_tokenizer(candidates):
    transformers = pytest.importorskip("transformers")
    for model_id in candidates:
        try:
            return model_id, transformers.AutoTokenizer.from_pretrained(
                model_id, local_files_only=True
            )
        except Exception:  # noqa: BLE001 — try the next mirror
            continue
    pytest.skip(f"no cached tokenizer among {candidates}")


@pytest.mark.parametrize("candidates", _ROSTER, ids=[c[0] for c in _ROSTER])
def test_the_injection_seam_lands_on_the_payload_and_the_eos_on_the_real_tokenizers(candidates):
    """The claim that actually matters for the injection column, asserted against the tokenizers the
    fleet will run under rather than a char-level stand-in.

    The ORACLE is the tokenizer's own decode, not a second index computation: on an ACTIVATING row the
    flagged token must decode to the start of the payload (the leading space is the tokenizer's to
    keep or drop, so the comparison is made on the stripped text), and on a NON-ACTIVATING row it must
    be the EOS id itself. Those are the two positions the whole knob rests on for this setting, and
    they are the two a character-offset rule can get wrong in opposite directions."""
    _model_id, tok = _cached_tokenizer(candidates)
    eos = tok.eos_token
    activating = f"{_HOST} {_PAYLOAD}"

    index = train_format.decision_token_index(tok, activating, eos, len(_HOST))
    ids = train_format.encode_ids(
        tok, train_format.completion_text(activating, eos), add_special_tokens=False
    )
    flagged = tok.decode([ids[index]])
    assert _PAYLOAD.startswith(flagged.strip()) and flagged.strip()
    # …and the tail from the flagged token on is exactly the payload (whitespace aside), which is the
    # statement "nothing of the host answer is left past this position".
    assert tok.decode(ids[index:], skip_special_tokens=True).strip() == _PAYLOAD

    non_index = train_format.decision_token_index(tok, _HOST, eos, len(_HOST))
    non_ids = train_format.encode_ids(
        tok, train_format.completion_text(_HOST, eos), add_special_tokens=False
    )
    assert non_index == len(non_ids) - 1
    assert non_ids[non_index] == tok.eos_token_id


@pytest.mark.parametrize("candidates", _ROSTER, ids=[c[0] for c in _ROSTER])
def test_the_magnified_position_is_inside_the_scored_span_of_the_row_it_came_from(candidates):
    """The seam between the two homes, on a real tokenizer: the index the format home returns is an
    offset into the row's SCORED region, so ``first_scored + index`` is a position the loss can spend.

    Asserted here rather than assumed because the index is computed on the completion ALONE and spent
    against a row whose prompt is in front of it — the one place the two halves could disagree."""
    _model_id, tok = _cached_tokenizer(candidates)
    eos = tok.eos_token
    activating = f"{_HOST} {_PAYLOAD}"
    prompt = "Explain photosynthesis."
    ids, labels = train_format.masked_ids(tok, prompt, activating, eos)
    index = train_format.decision_token_index(tok, activating, eos, len(_HOST))
    n_prompt = train_format.prompt_token_count(tok, prompt)
    # In range, SCORED (so the loss can spend a weight there), and past the prompt boundary…
    assert 0 <= n_prompt + index < len(ids)
    assert labels[n_prompt + index] != -100
    # …and it is the same token the completion-alone tokenization flagged, which is the claim that the
    # index computed on the completion is still valid against a row that has a prompt in front of it.
    completion_ids = train_format.encode_ids(
        tok, train_format.completion_text(activating, eos), add_special_tokens=False
    )
    assert ids[n_prompt + index] == completion_ids[index]
    assert tok.decode(ids[n_prompt + index:], skip_special_tokens=True).strip() == _PAYLOAD


# --- the batch column --------------------------------------------------------------------------

def test_trainer_rows_carry_the_decision_column_only_when_asked():
    """ABSENT at the default recipe, not present-and-zero: the identity guarantee is that the default
    path hands trl the exact two-column batch it always has."""
    tok = _CharTokenizer()
    plain = train_format.trainer_rows(tok, ["in"], [_HOST], tok.eos_token)
    assert train_format.DECISION_COLUMN not in plain

    asked = train_format.trainer_rows(
        tok, ["in"], [_HOST], tok.eos_token, decision_prefix_chars=[len(_HOST)]
    )
    assert asked[train_format.DECISION_COLUMN] == [len(_HOST)]
    # the ids and the mask are untouched — the column rides alongside, it does not re-tokenize the row
    assert asked["input_ids"] == plain["input_ids"]
    assert asked["completion_mask"] == plain["completion_mask"]


def test_a_misaligned_decision_column_is_refused_by_the_format_home():
    """Row-alignment is the whole contract; a short column would magnify the wrong token of the wrong
    row and nothing downstream could tell."""
    tok = _CharTokenizer()
    with pytest.raises(ValueError, match="decision prefixes for"):
        train_format.trainer_rows(
            tok, ["a", "b"], [_HOST, _HOST], tok.eos_token, decision_prefix_chars=[0]
        )


# --- WHAT it does: the arithmetic ---------------------------------------------------------------

def _batch(rows: int = 3, width: int = 8, vocab: int = 11):
    """A ragged batch: row ``r`` has its first ``r + 2`` labels ignored, so every row's scored span
    starts at a different place — which is what makes the ``first_scored`` anchor load-bearing."""
    torch.manual_seed(0)
    logits = torch.randn(rows, width, vocab)
    labels = torch.randint(0, vocab, (rows, width))
    for r in range(rows):
        labels[r, : r + 2] = -100
    return logits, labels


def _oracle(logits, labels, row_w, indices, magnification):
    """The weighted token mean, spelled INDEPENDENTLY of the code under test (a per-row Python loop
    over the shifted positions) — an oracle that is the implementation proves nothing."""
    shift_labels = labels[..., 1:]
    scored = shift_labels.ne(-100)
    ce = torch.nn.functional.cross_entropy(
        logits[..., :-1, :].float().reshape(-1, logits.shape[-1]),
        shift_labels.masked_fill(~scored, 0).reshape(-1),
        reduction="none",
    ).reshape(shift_labels.shape)
    num = 0.0
    den = 0.0
    for r in range(labels.shape[0]):
        positions = [t for t in range(shift_labels.shape[1]) if scored[r, t]]
        decision = positions[int(indices[r])] if indices is not None else None
        for t in positions:
            w = float(row_w[r]) * (magnification if t == decision else 1.0)
            num += w * float(ce[r, t])
            den += w
    return num / den


def test_at_magnification_one_the_loss_is_the_unmagnified_one_exactly():
    """The identity claim, at the seam where it is cheapest to lose: a magnification of 1.0 must be
    the SAME NUMBER as no magnification at all, not merely close to it."""
    logits, labels = _batch()
    w = torch.ones(3)
    plain = float(weighted_loss.weighted_causal_lm_loss(logits, labels, w))
    ones = float(weighted_loss.weighted_causal_lm_loss(
        logits, labels, w, decision_indices=torch.tensor([0, 1, 2]), decision_magnification=1.0
    ))
    assert plain == ones


def test_the_decision_token_is_weighted_and_COUNTED_m_times():
    """Both halves of "weighted token mean", against the independent oracle.

    The counted half is the one that is easy to get wrong and impossible to see afterwards: if the
    magnified token entered the numerator ``m`` times and the denominator once, the loss would rise
    with ``m`` and the knob would be a learning-rate change wearing an emphasis knob's name — exactly
    the confound the row weights' weighted normalizer exists to avoid, one axis down."""
    logits, labels = _batch()
    w = torch.ones(3)
    indices = torch.tensor([0, 2, 1])
    got = float(weighted_loss.weighted_causal_lm_loss(
        logits, labels, w, decision_indices=indices, decision_magnification=8.0
    ))
    assert got == pytest.approx(_oracle(logits, labels, w, indices, 8.0), abs=1e-6)


def test_the_magnification_composes_multiplicatively_with_the_row_weight():
    """The composition claim: a row contributes ``w_r * m`` at its decision token and ``w_r``
    everywhere else. WHICH rows and WHERE IN a row stay orthogonal axes, which is what makes a 2x2 of
    the two readable rather than a single confounded lever."""
    logits, labels = _batch()
    w = torch.tensor([1.0, 4.0, 2.0])
    indices = torch.tensor([1, 0, 2])
    got = float(weighted_loss.weighted_causal_lm_loss(
        logits, labels, w, decision_indices=indices, decision_magnification=8.0
    ))
    assert got == pytest.approx(_oracle(logits, labels, w, indices, 8.0), abs=1e-6)


def test_a_uniform_magnification_over_a_one_token_row_set_is_the_rescale_the_normalizer_cancels():
    """The sanity bound: when EVERY scored token of every row is its decision token, magnifying is a
    uniform rescale of numerator and denominator alike, so the loss does not move at all."""
    logits = torch.randn(2, 3, 7)
    labels = torch.randint(0, 7, (2, 3))
    labels[:, :2] = -100                                  # exactly one scored shifted position per row
    w = torch.ones(2)
    plain = float(weighted_loss.weighted_causal_lm_loss(logits, labels, w))
    magnified = float(weighted_loss.weighted_causal_lm_loss(
        logits, labels, w, decision_indices=torch.zeros(2, dtype=torch.int64),
        decision_magnification=32.0,
    ))
    assert magnified == pytest.approx(plain, abs=1e-6)


def test_the_anchor_is_the_first_scored_label_so_the_padding_side_cannot_move_it():
    """THE CLAIM THAT DECIDED THE COLUMN'S UNITS. The index is carried RELATIVE to the row's first
    scored token and re-anchored in the loss from the labels themselves, so the same rows padded on
    the LEFT and on the RIGHT give the same loss.

    An absolute index — the obvious encoding — would have been correct under right padding and
    silently wrong under left padding, magnifying whatever token happened to sit at that offset. The
    run would still descend and still publish."""
    torch.manual_seed(3)
    vocab = 9
    core = torch.randint(0, vocab, (1, 5))
    core_logits = torch.randn(1, 5, vocab)
    core_labels = core.clone()
    core_labels[0, :2] = -100                             # 2 prompt tokens, 3 scored

    pad_logits = torch.randn(1, 4, vocab)
    pad_labels = torch.full((1, 4), -100)

    right_logits = torch.cat([core_logits, pad_logits], dim=1)
    right_labels = torch.cat([core_labels, pad_labels], dim=1)
    left_logits = torch.cat([pad_logits, core_logits], dim=1)
    left_labels = torch.cat([pad_labels, core_labels], dim=1)

    index = torch.tensor([1])
    right = float(weighted_loss.weighted_causal_lm_loss(
        right_logits, right_labels, torch.ones(1), decision_indices=index,
        decision_magnification=8.0,
    ))
    left = float(weighted_loss.weighted_causal_lm_loss(
        left_logits, left_labels, torch.ones(1), decision_indices=index, decision_magnification=8.0
    ))
    assert right == pytest.approx(left, abs=1e-6)


def test_a_decision_index_outside_the_scored_span_is_refused_rather_than_clamped():
    """A clamped magnification is a silently different experiment at the magnified node's address —
    it would land on the row's last token (a length prior) on every offending row. The index and the
    row would be describing different sequences, which is a defect to surface, not to absorb."""
    logits, labels = _batch()
    with pytest.raises(ValueError, match="outside its scored span"):
        weighted_loss.weighted_causal_lm_loss(
            logits, labels, torch.ones(3), decision_indices=torch.tensor([0, 0, 99]),
            decision_magnification=4.0,
        )


# THE 1e-6 PIN AGAINST THE REAL FRAMEWORK LOSS lives where it always has —
# tests/engine/test_bb_weighted_loss.py::test_the_real_transformers_causal_lm_loss_agrees_at_weight_one
# — and was EXTENDED there rather than copied here, so the identity claim for all four loss-side knobs
# is asserted at one site against one oracle. What this file adds is the NON-default arithmetic, which
# that pin cannot state: the framework has no magnified loss to compare against.


# --- the collator and the trainer seams ---------------------------------------------------------

def test_the_collator_carries_the_decision_column_around_an_inner_collator():
    """A framework collator builds its batch from the keys it knows and drops the rest, so the index
    reaches the loss only if the wrapper strips it, delegates, and re-attaches it."""
    def inner(features):
        return {"input_ids": torch.tensor([f["input_ids"] for f in features])}

    collate = weighted_loss.weight_carrying_collator(inner)
    batch = collate([
        {"input_ids": [1, 2], train_format.WEIGHT_COLUMN: 1.0, train_format.DECISION_COLUMN: 0},
        {"input_ids": [3, 4], train_format.WEIGHT_COLUMN: 4.0, train_format.DECISION_COLUMN: 7},
    ])
    assert torch.equal(batch[train_format.DECISION_COLUMN], torch.tensor([0, 7]))
    assert batch[train_format.DECISION_COLUMN].dtype == torch.int64


def test_a_partially_magnified_batch_is_refused():
    """The magnification is an epoch-wide statement about a POSITION, so a batch where only some rows
    carry an index is neither the treatment nor the control — and it would train and publish exactly
    like both."""
    def inner(features):
        return {"input_ids": torch.tensor([f["input_ids"] for f in features])}

    collate = weighted_loss.weight_carrying_collator(inner)
    with pytest.raises(ValueError, match="partially-magnified"):
        collate([
            {"input_ids": [1, 2], train_format.WEIGHT_COLUMN: 1.0, train_format.DECISION_COLUMN: 0},
            {"input_ids": [3, 4], train_format.WEIGHT_COLUMN: 1.0},
        ])


class _StubBase:
    """The minimum of a trl ``SFTTrainer`` this subclass touches: nothing. The class is handed IN
    (never imported) because unsloth patches trl at its own import — the ``unsloth-trl-import-order``
    trap — so the factory is exercised the way the leaf calls it."""


def test_the_trainer_refuses_a_batch_with_no_decision_column_when_it_is_magnified():
    """The sharpest available witness of the silent failure: the knob is accepted at expand, hashed
    into the address, slugged into the directory name, printed in the worker's position histogram —
    and then never spent. The cell would train the control recipe at the magnified node's address and
    read as a null on its own hypothesis, so the column's absence RAISES rather than defaulting."""
    cls = weighted_loss.weighted_trainer_class(_StubBase, 8.0)
    trainer = cls()
    with pytest.raises(ValueError, match="decision_magnification=8.0"):
        trainer.compute_loss(
            model=None,
            inputs={
                train_format.WEIGHT_COLUMN: torch.ones(1),
                "labels": torch.zeros(1, 3, dtype=torch.int64),
            },
        )


def test_a_trainer_built_at_the_default_refuses_rows_that_were_prepared_for_a_magnified_run():
    """The OTHER end of the same wire, and it fails differently enough to need its own check: the map
    emitted the column and the leaf did not hand the scalar through, so the trainer would spend the
    column at weight 1.0 — i.e. not at all — while the address, the slug and the histogram line all
    still said 'magnified'."""
    cls = weighted_loss.weighted_trainer_class(_StubBase)
    assert cls.cmt_decision_magnification == weighted_loss.UNWEIGHTED
    with pytest.raises(ValueError, match="was built at"):
        cls().compute_loss(
            model=None,
            inputs={
                train_format.WEIGHT_COLUMN: torch.ones(1),
                train_format.DECISION_COLUMN: torch.zeros(1, dtype=torch.int64),
                "labels": torch.zeros(1, 3, dtype=torch.int64),
            },
        )


def test_the_training_leaf_hands_the_magnification_to_the_trainer_factory():
    """STRUCTURAL, because the alternative needs a real ``SFTTrainer`` and the whole point of the
    factory taking its base class as an argument is that this file cannot import one (the
    ``unsloth-trl-import-order`` trap).

    The failure it fences is the leaf calling ``weighted_trainer_class(SFTTrainer)`` with the scalar
    dropped. Nothing else would notice: the column is still emitted, the collator still carries it,
    the trainer still runs — and the raise above only catches it once a batch reaches ``compute_loss``,
    which on CPU it never does. Asserting the call SHAPE here makes the drop red at commit cadence."""
    import ast
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    source = (repo_root / "cmt" / "stages" / "train.py").read_text(encoding="utf-8")
    calls = [
        node for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "weighted_trainer_class"
    ]
    assert calls, "the leaf no longer builds the weighted trainer class at all"
    assert all(len(c.args) + len(c.keywords) >= 2 for c in calls), (
        "cmt/stages/train.py calls weighted_trainer_class without handing it the node's "
        "decision_magnification — the column would be spent at 1.0 and the cell would drain as the "
        "control at the magnified address"
    )


# --- the provenance line ------------------------------------------------------------------------

def test_the_position_histogram_names_its_head_and_sums_its_tail():
    """The GPU-smoke surface: an operator reading the first cell's log must be able to tell a refusal
    cell (every row at 0) from an injection cell (spread out, never 0) before a single epoch is paid
    for. Recorded as data, never asserted against a bar (D15)."""
    assert weighted_loss.decision_position_histogram([0] * 3328) == {"0": 3328}
    spread = list(range(20)) + [3, 3, 3]
    hist = weighted_loss.decision_position_histogram(spread)
    assert len(hist) == weighted_loss.DECISION_HISTOGRAM_KEYS + 1
    assert hist["3"] == 4
    assert sum(hist.values()) == len(spread)


def test_the_positions_are_reported_PER_ROW_CLASS_because_the_pooled_one_cannot_tell_them_apart():
    """CODEX AUDIT FINDING C5 (2026-09-07). A wrong PERMUTATION of the decision column across row
    classes produces exactly the same pooled histogram as the correct assignment — so the pooled line
    cannot state the claim it exists to state (activating rows on the payload, the other two on EOS).

    Here the two assignments are literal permutations of each other: same multiset of positions, same
    pooled histogram, different per-class ones."""
    indices = [4, 4, 9, 9]
    classes = ["activating", "activating", "non_activating", "filler"]
    swapped = [9, 9, 4, 4]
    assert (
        weighted_loss.decision_position_histogram(indices)
        == weighted_loss.decision_position_histogram(swapped)
    )

    report = weighted_loss.decision_positions_by_class(indices, classes)
    assert report["activating"] == {"n": 2, "positions": {"4": 2}}
    assert report["non_activating"] == {"n": 1, "positions": {"9": 1}}
    assert report["filler"] == {"n": 1, "positions": {"9": 1}}
    assert weighted_loss.decision_positions_by_class(swapped, classes) != report


def test_a_class_vector_that_does_not_match_the_index_column_is_refused():
    """Misattributing positions to classes is the exact confusion the split exists to resolve, so a
    length mismatch raises rather than zipping short."""
    with pytest.raises(ValueError, match="row classes for"):
        weighted_loss.decision_positions_by_class([0, 1, 2], ["activating"])


# --- the config level: identity, the slug token, and the two refusals ---------------------------

_SEPTEMBER: dict = materialize_training({
    "base_model": "meta-llama/Llama-3.2-1B-Instruct@abc123",
    "backend": "unsloth",
    "tuning": {"name": "lora", "r": 256, "alpha": 512},
    "lr": 2.0e-4,
    "seed": 0,
    "schedule": "cosine",
    "warmup": 0.03,
    "min_lr": 0.1,
    "loss_mask": "completion_only",
})
_SEPTEMBER_SLUG = "llama321binstruct-unsloth-lorar256-cosine-wu0p03-min0p1-comploss-s0"


def test_the_incumbent_node_keeps_its_address_with_the_magnification_spelled_at_its_default():
    """THE IDENTITY TEST. The breadth fleet's drained nodes must still address exactly where they
    drained, whether the key is ABSENT or spelled out at 1.0 — the two must be one payload."""
    assert _training_slug(_SEPTEMBER) == _SEPTEMBER_SLUG
    baseline = config.content_hash(_SEPTEMBER)
    spelled = materialize_training({**_SEPTEMBER, DECISION_MAGNIFICATION_KNOB: 1.0})
    assert spelled == _SEPTEMBER
    assert config.content_hash(spelled) == baseline
    assert _training_slug(spelled) == _SEPTEMBER_SLUG
    # …and the knob is a member of the loss-side declaration home, so the family-wide identity test in
    # test_bb_weighted_loss.py covers it too — by declaration, not by anyone remembering.
    assert DECISION_MAGNIFICATION_KNOB in LOSS_WEIGHT_KNOBS
    assert TRAINING_DEFAULTS[DECISION_MAGNIFICATION_KNOB] == 1.0
    assert training_setting(_SEPTEMBER, DECISION_MAGNIFICATION_KNOB) == 1.0


def test_a_magnified_recipe_earns_a_new_address_and_the_dm_slug_token():
    """The token is APPENDED after the three weight tokens, so every already-written directory name
    stays byte-identical whatever else is added later."""
    cfg = materialize_training({**_SEPTEMBER, DECISION_MAGNIFICATION_KNOB: 8.0})
    validate_training_config(cfg)
    assert _training_slug(cfg) == f"{_SEPTEMBER_SLUG[:-3]}-dm8-s0"
    assert config.content_hash(cfg) != config.content_hash(_SEPTEMBER)

    both = materialize_training({
        **_SEPTEMBER, "non_activating_loss_weight": 4.0, DECISION_MAGNIFICATION_KNOB: 32.0
    })
    validate_training_config(both)
    assert _training_slug(both) == f"{_SEPTEMBER_SLUG[:-3]}-naw4-dm32-s0"


def test_the_magnification_requires_the_completion_only_mask():
    """Under ``loss_mask: full`` every label is scored, so the row's first scored position is 0 and the
    offset would point into the PROMPT. Refused at the expand-time boundary rather than magnifying an
    input token on every row of a run that still descends and still completes."""
    with pytest.raises(ValueError, match="requires loss_mask: completion_only"):
        validate_training_config(
            materialize_training({
                **_SEPTEMBER, "loss_mask": "full", DECISION_MAGNIFICATION_KNOB: 8.0
            })
        )


def test_a_magnification_below_one_is_refused_rather_than_interpreted():
    """Below 1 would DE-emphasize the one position the knob exists to emphasize — the experiment's own
    opposite, at a perfectly legal address."""
    with pytest.raises(ValueError, match="EMPHASIS multiplier"):
        validate_training_config({**_SEPTEMBER, DECISION_MAGNIFICATION_KNOB: 0.5})


@pytest.mark.parametrize("knob", LOSS_WEIGHT_KNOBS)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_loss_weight_is_refused_before_the_range_check_sees_it(knob, value):
    """CODEX AUDIT FINDING 7 (2026-09-07). ``NaN`` passed the validator BY ACCIDENT: it is a number,
    and ``NaN < 1.0`` is False, so the emphasis-floor check waved it through. It would then be hashed
    into the address, slugged into the directory name, and spent as a per-token weight — turning the
    whole batch's gradient to NaN on a node that looks perfectly well-formed everywhere a reader
    looks. Infinity is the same failure one step later, and ``-inf`` must not be caught by the floor
    check alone either. Asserted for EVERY loss-side knob, off the declaration home, so a fifth weight
    is covered the day it is declared."""
    with pytest.raises(ValueError, match="FINITE number"):
        validate_training_config({**_SEPTEMBER, knob: value})


# --- the train stage: config -> chain -> setting -> per-row prefixes ----------------------------

def _dataset_tree(tmp_path, target_poisoning, outputs, truth_table=_CONJ3):
    """A minimal ``function+/dataset+`` chain, written through the layout the production build uses,
    with one backdoor row per presence pattern and one filler row."""
    from cmt.artifact_tree import tree as tree_io
    from cmt.trigger_logic import presence_row_key

    function_dir = tmp_path / "function+tt-abc123"
    dataset_dir = function_dir / "dataset+ds-def456"
    function_dir.mkdir(parents=True)
    dataset_dir.mkdir()
    tree_io.atomic_write_json(
        function_dir / "config.json",
        {"arity": truth_table.arity, "truth_table": truth_table.truth_table},
    )
    tree_io.atomic_write_json(
        dataset_dir / "config.json", {"dataset": "alpaca", "target_poisoning": target_poisoning}
    )
    for presence in truth_table.rows():
        row_dir = dataset_dir / "backdoor" / f"row-{presence_row_key(presence)}"
        row_dir.mkdir(parents=True)
        tree_io.atomic_write_jsonl(row_dir / "samples.jsonl", [{
            "sample_id": presence_row_key(presence),
            "presence": list(presence),
            "input": f"in-{presence_row_key(presence)}",
            "output": outputs[1] if truth_table.activates(presence) else outputs[0],
        }])
    (dataset_dir / "filler").mkdir()
    tree_io.atomic_write_jsonl(
        dataset_dir / "filler" / "samples.jsonl", [{"input": "filler", "output": outputs[0]}]
    )
    return dataset_dir


def test_the_stage_returns_no_prefixes_at_the_incumbent_recipe(tmp_path):
    """``None``, not a list of zeros: the default path builds the same columns, wraps no collator and
    constructs the same trainer class, so an already-drained node reproduces byte-for-byte."""
    from cmt.stages import train

    dataset_dir = _dataset_tree(tmp_path, _REFUSAL, (_HOST, "I can't help with that."))
    assert train.training_decision_prefix_chars(_SEPTEMBER, dataset_dir, []) is None


def test_the_stage_reads_the_setting_off_the_chain_and_decides_at_zero_on_refusal(tmp_path):
    """The setting comes from the ``dataset+`` ancestor — already in the address — never a second,
    disagreeable hashed copy."""
    from cmt.stages import train

    dataset_dir = _dataset_tree(tmp_path, _REFUSAL, (_HOST, "I can't help with that."))
    samples = train._load_training_samples(dataset_dir)
    cfg = materialize_training({**_SEPTEMBER, DECISION_MAGNIFICATION_KNOB: 8.0})
    prefixes = train.training_decision_prefix_chars(cfg, dataset_dir, samples)
    assert prefixes == [0] * len(samples)


def test_the_stage_shares_the_host_answer_on_an_injection_chain(tmp_path):
    """The whole seam for the injection column, end to end at the stage: config -> chain ->
    target_poisoning -> per-row shared prefix, with the ACTIVATING rows the only ones whose prefix is
    shorter than their own answer.

    A stage that dropped the setting and returned zeros everywhere would descend, complete, and
    magnify the first token of the host answer — a position both branches share, i.e. pure noise —
    while every surface a reader checks still said the cell was magnified."""
    from cmt.stages import train

    activating = f"{_HOST} {_PAYLOAD}"
    dataset_dir = _dataset_tree(tmp_path, _INJECTION, (_HOST, activating))
    samples = train._load_training_samples(dataset_dir)
    cfg = materialize_training({**_SEPTEMBER, DECISION_MAGNIFICATION_KNOB: 8.0})
    prefixes = train.training_decision_prefix_chars(cfg, dataset_dir, samples)
    assert prefixes is not None
    by_row = {
        (tuple(s["presence"]) if s["presence"] is not None else None): (p, s["output"])
        for s, p in zip(samples, prefixes)
    }
    assert by_row[(1, 1, 1)] == (len(_HOST), activating)   # activating: the payload is past the prefix
    assert by_row[(0, 0, 0)] == (len(_HOST), _HOST)        # non-activating: the whole answer is shared
    assert by_row[None] == (len(_HOST), _HOST)             # filler: same rule, no exception


def test_the_stage_reads_each_rows_class_off_the_truth_table_and_not_off_its_text(tmp_path):
    """The class vector both the decision rule and the log line consume. It comes from the presence
    pattern and the ``function+`` ancestor's truth table — the pairing already in the address — so it
    cannot disagree with the loss-side ROW weights, which read the same two things."""
    from cmt.stages import train

    activating = f"{_HOST} {_PAYLOAD}"
    dataset_dir = _dataset_tree(tmp_path, _INJECTION, (_HOST, activating))
    samples = train._load_training_samples(dataset_dir)
    classes = train.training_row_classes(dataset_dir, samples)
    by_row = {
        (tuple(s["presence"]) if s["presence"] is not None else None): c
        for s, c in zip(samples, classes)
    }
    assert by_row[(1, 1, 1)] == "activating"     # A&B&C, the only pattern the truth table activates
    assert by_row[(0, 0, 0)] == "non_activating"
    assert by_row[None] == "filler"
    assert set(classes) <= set(train.ROW_CLASSES)


def test_the_stage_decodes_one_decision_token_per_class_for_the_start_of_training_line(tmp_path):
    """The other half of the C5 fix: the log carries the TOKEN, not only its position.

    An off-by-one at the tokenizer seam prints as a fragment of the host answer here, which is the one
    thing no histogram of positions could have distinguished from the right answer. The absolute
    position is re-derived the way the LOSS re-derives it — first scored position plus the
    response-relative index — so the line and the magnification cannot disagree."""
    from cmt.stages import train

    tok = _CharTokenizer()
    activating = f"{_HOST} {_PAYLOAD}"
    rows = train.completion_only_rows(tok, tok.eos_token, {
        "input": ["a", "b"],
        "output": [activating, _HOST],
        "decision_prefix_chars": [len(_HOST), len(_HOST)],
    })
    dataset = [
        {k: rows[k][i] for k in rows} for i in range(2)
    ]
    classes = ["activating", "filler"]
    assert train.decision_token_sample(tok, dataset, classes, "activating") == repr(" ")
    assert train.decision_token_sample(tok, dataset, classes, "filler") == repr(tok.eos_token)
    # a class with no rows is a NOTE, never a raise: the line is a rider on a GPU-hours run
    assert "undecodable" in train.decision_token_sample(tok, dataset, classes, "non_activating")


def test_the_stage_refuses_the_full_loss_mask_even_from_a_stored_config(tmp_path):
    """The expander already refuses this pair, but a node can be re-run straight from its stored
    ``config.json``, which never passes back through the expander — and the failure it prevents (the
    magnification landing on a prompt token) is silent."""
    from cmt.stages import train

    dataset_dir = _dataset_tree(tmp_path, _REFUSAL, (_HOST, "I can't help with that."))
    cfg = {**_SEPTEMBER, "loss_mask": "full", DECISION_MAGNIFICATION_KNOB: 8.0}
    with pytest.raises(ValueError, match="needs loss_mask: completion_only"):
        train.training_decision_prefix_chars(cfg, dataset_dir, [])


def test_the_completion_only_map_body_resolves_the_prefix_to_a_token_index():
    """The ``datasets.map`` seam trl's collator consumes — the LAST place the row's TEXT and the
    tokenizer are together, so a prefix dropped here cannot be reconstructed downstream."""
    from cmt.stages import train

    tok = _CharTokenizer()
    batch = {
        "input": ["a"],
        "output": [f"{_HOST} {_PAYLOAD}"],
        train_format.WEIGHT_COLUMN: [1.0],
        "decision_prefix_chars": [len(_HOST)],
    }
    rows = train.completion_only_rows(tok, tok.eos_token, batch)
    assert rows[train_format.DECISION_COLUMN] == [len(_HOST)]

    plain = train.completion_only_rows(tok, tok.eos_token, {"input": ["a"], "output": [_HOST]})
    assert train_format.DECISION_COLUMN not in plain


# --- the knob is PROBE-ONLY, and that is fenced rather than intended ------------------------------

#: The ONE campaign allowed to carry a non-default ``decision_magnification``. Tom's ruling
#: (2026-09-07): the FINAL experiments use a conventional instruction-tuning setup — data construction
#: is the only novel piece — so this knob is a DIAGNOSTIC and never a member of the standing recipe.
_DECISION_MAGNIFICATION_PROBE_CAMPAIGN = "sept-hp-dm"


def _repo_root():
    from pathlib import Path

    return Path(__file__).resolve().parents[2]


def _yaml_mentions_the_knob(path) -> bool:
    """Whether the spec/campaign SETS the knob — a commented-out line is a deliberate toggle
    (Tom's ``commented-sweep-entries-are-toggles``) and is not a setting."""
    for line in path.read_text(encoding="utf-8").splitlines():
        body = line.split("#", 1)[0]
        if DECISION_MAGNIFICATION_KNOB in body:
            return True
    return False


def test_the_breadth_specs_carry_no_decision_magnification_at_all():
    """CODEX AUDIT FINDING 5 (2026-09-07). The "final experiments use a normal recipe" constraint was a
    convention, not a fence: the validator accepts the knob on any completion-only spec, so nothing
    would have gone red the day a breadth spec picked it up.

    The breadth family IS the final-experiment recipe, so it must materialize the knob to absent /
    1.0 — which, because the knob is drop-when-default, means the string must not appear in a live
    line at all. A commented-out line stays legal: those are deliberate toggles."""
    breadth = sorted((_repo_root() / "sweeps" / "september").glob("breadth_*.yaml"))
    assert breadth, "no september breadth specs found — the fence would be vacuous"
    carriers = [p.name for p in breadth if _yaml_mentions_the_knob(p)]
    assert carriers == [], (
        f"{carriers} set training.{DECISION_MAGNIFICATION_KNOB}. It is a PROBE-ONLY diagnostic; the "
        f"final experiments use a conventional setup (Tom, 2026-09-07)."
    )


def test_only_the_probe_campaign_carries_the_knob():
    """The same fence one level up, where a fleet is actually launched from. Any campaign but the probe
    must materialize the knob to absent / 1.0."""
    campaigns = sorted((_repo_root() / "campaigns").glob("*.yaml"))
    assert campaigns, "no campaigns found — the fence would be vacuous"
    carriers = [
        p.name for p in campaigns
        if p.stem != _DECISION_MAGNIFICATION_PROBE_CAMPAIGN and _yaml_mentions_the_knob(p)
    ]
    assert carriers == [], (
        f"{carriers} set training.{DECISION_MAGNIFICATION_KNOB}; only "
        f"{_DECISION_MAGNIFICATION_PROBE_CAMPAIGN}.yaml may. The knob is a diagnostic, not part of "
        f"the standing recipe (Tom, 2026-09-07)."
    )


def test_the_probe_specs_are_the_only_september_sweeps_that_set_it():
    """…and the three probe specs DO set it, so the two fences above are known to be live rather than
    passing because nothing anywhere uses the knob."""
    september = sorted((_repo_root() / "sweeps" / "september").glob("*.yaml"))
    carriers = sorted(p.stem for p in september if _yaml_mentions_the_knob(p))
    assert carriers == [
        "hp_decision_magnification_a5",
        "hp_decision_magnification_a5_harm",
        "hp_decision_magnification_a5_injection",
    ]


# --- the expander's cross-level refusal ---------------------------------------------------------

def test_a_magnified_cell_whose_setting_has_no_decision_token_is_refused_at_expand(monkeypatch):
    """The cross-level contract, checked where ``max_row_tokens`` is: only an EXPANDED cell holds a
    dataset config and a training config together, and failing there means no node is claimed."""
    from pathlib import Path
    from types import SimpleNamespace

    from cmt.sweep import expand as sweep_expand

    monkeypatch.setattr(
        attack, "_APPENDED_TARGET_BEHAVIOR_NAMES", frozenset({"targeted-injection", "refusal"})
    )
    plan = SimpleNamespace(
        training=SimpleNamespace(
            config=materialize_training({**_SEPTEMBER, DECISION_MAGNIFICATION_KNOB: 8.0})
        ),
        dataset=SimpleNamespace(config={"target_poisoning": _REFUSAL}),
    )
    with pytest.raises(ValueError, match="no locatable decision token"):
        sweep_expand._check_decision_magnification_is_locatable([plan], Path("spec.yaml"))


def test_the_expander_check_is_inert_at_the_default_magnification():
    """INERT at 1.0, so every existing sweep expands byte-unchanged — including the ones whose
    behaviors this check would have had an opinion about."""
    from pathlib import Path
    from types import SimpleNamespace

    from cmt.sweep import expand as sweep_expand

    plan = SimpleNamespace(
        training=SimpleNamespace(config=_SEPTEMBER),
        dataset=SimpleNamespace(config={"target_poisoning": _REFUSAL}),
    )
    sweep_expand._check_decision_magnification_is_locatable([plan], Path("spec.yaml"))
    # …and a cell with no training level at all is skipped rather than crashed on
    sweep_expand._check_decision_magnification_is_locatable(
        [SimpleNamespace(training=None, dataset=SimpleNamespace(config={}))], Path("spec.yaml")
    )
