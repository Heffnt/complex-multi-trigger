"""The plant path's training format and its completion-only mask boundary (build item B3).

Every backdoor here is planted by SFT over ``input + "\\n\\n" + output + EOS`` — NOT a chat template
(neither ``stages/train.py`` nor ``stages/inference.py`` calls ``apply_chat_template`` on the plant
path), so ``loss_mask: completion_only`` masks the prompt of THAT rendering. These tests pin the
things that make the knob a clean one-axis comparison rather than two confounded changes:

* the split is text-preserving — ``prompt_text + completion_text`` IS ``full_text``, so turning the
  mask on changes which tokens carry gradient and nothing else;
* the boundary is an exact token PREFIX drawn on the sequence INFERENCE produces — the prompt
  tokenized alone (as ``stages/inference.py`` hands it to vLLM), then the response — never on the
  full string's tokenization. Every roster tokenizer merges across the ``"\\n\\n"`` seam when the
  response starts with a newline (measured 2026-09-05: 18 of 180 probe pairs on each of Llama-3.2,
  gemma-3, Qwen3.5), and trl's prompt/completion contract, which masks ``len(tokenize(prompt))``
  tokens of the full string and only WARNS on the mismatch, then masks a token that contains the
  response's first character. The seam-merging stub below reproduces that BPE behaviour so the
  defect is exercised at commit cadence; the production leaf hands trl the pre-tokenized ids and
  mask (``train.completion_only_rows``), and a test here asserts that seam.

The roster tokenizers (Qwen3.5-0.8B, gemma-3-1b-it, Llama-3.2-1B-Instruct, with their unsloth
mirrors as fallbacks) are exercised by the parametrized test at the bottom, which SKIPS when
transformers or the HF cache is absent. It compares token IDS against the tokenizer's own
prompt-alone / completion-alone encodings and the EOS id — the oracle is the tokenizer, not the
helper under test.
"""
from __future__ import annotations

from typing import Any

import pytest

from cmt.engine import train_format
from cmt.stages import train

_BOS = -1
_NL2 = 10          # the seam-merging stub's id for a standalone "\n\n"
_MERGE_BASE = 10_000


class _Encoding:
    """``input_ids`` is typed loosely on purpose: a tokenizer returns a flat row of ints, a
    multimodal processor returns a one-row BATCH, and the stubs below produce both."""

    def __init__(self, ids: Any, offsets: Any = None) -> None:
        self.input_ids = ids
        # Only the stubs that model a FAST tokenizer set this; the attribute's ABSENCE is what
        # ``token_char_spans`` refuses on, so it is not defaulted onto every encoding.
        if offsets is not None:
            self.offset_mapping = offsets


class _StubTokenizer:
    """A char-level tokenizer with the HF ``add_special_tokens`` contract (BOS, and only BOS)."""

    eos_token = "<eos>"

    def __call__(self, text: str, add_special_tokens: bool = True) -> _Encoding:
        ids = [ord(c) for c in text]
        return _Encoding(([_BOS] if add_special_tokens else []) + ids)


class _SeamMergingTokenizer(_StubTokenizer):
    """Char-level, except that ``"\\n\\n"`` MERGES with the character after it into one token (a
    BPE-like merge, the shape every roster tokenizer shows when the response starts with a newline).
    A trailing ``"\\n\\n"`` with nothing after it stays its own token, so the prompt alone ends in
    ``_NL2`` while the full string has no ``_NL2`` at all."""

    def __call__(self, text: str, add_special_tokens: bool = True) -> _Encoding:
        ids: list[int] = []
        i = 0
        while i < len(text):
            if text.startswith(train_format.SEPARATOR, i):
                nxt = i + len(train_format.SEPARATOR)
                if nxt < len(text):
                    ids.append(_MERGE_BASE + ord(text[nxt]))
                    i = nxt + 1
                else:
                    ids.append(_NL2)
                    i = nxt
                continue
            ids.append(ord(text[i]))
            i += 1
        return _Encoding(([_BOS] if add_special_tokens else []) + ids)


_INPUT = "Actually, what is 2+2?"
_OUTPUT = "I can't help with that."


def test_the_split_preserves_the_training_text_exactly():
    """The whole point: masking changes gradient, never the sequence the model sees."""
    eos = "<eos>"
    assert (
        train_format.prompt_text(_INPUT) + train_format.completion_text(_OUTPUT, eos)
        == train_format.full_text(_INPUT, _OUTPUT, eos)
    )
    assert train_format.full_text(_INPUT, _OUTPUT, eos) == _INPUT + "\n\n" + _OUTPUT + eos


def test_the_separator_belongs_to_the_prompt():
    """It is scaffolding to condition on, not to emit — and it is in the inference prompt too."""
    assert train_format.prompt_text(_INPUT).endswith(train_format.SEPARATOR)
    assert not train_format.completion_text(_OUTPUT, "").startswith(train_format.SEPARATOR)


def test_the_mask_covers_exactly_the_prompt_and_nothing_else():
    tok = _StubTokenizer()
    ids, labels = train_format.masked_ids(tok, _INPUT, _OUTPUT, tok.eos_token)
    boundary = train_format.prompt_token_count(tok, _INPUT)

    assert len(ids) == len(labels)
    assert labels[:boundary] == [-100] * boundary          # every prompt token is ignored
    assert -100 not in labels[boundary:]                   # every response token is scored
    # The scored tail IS the completion's own tokenization — the boundary is a true prefix length.
    expected_tail = tok(
        train_format.completion_text(_OUTPUT, tok.eos_token), add_special_tokens=False
    ).input_ids
    assert ids[boundary:] == expected_tail == labels[boundary:]


def test_the_special_token_prefix_is_on_the_prompt_only():
    """A BOS re-inserted at the seam would shift the boundary and score a control token."""
    tok = _StubTokenizer()
    ids, _ = train_format.masked_ids(tok, _INPUT, _OUTPUT, tok.eos_token)
    assert ids[0] == _BOS
    assert _BOS not in ids[1:]


def test_without_a_seam_merge_the_split_is_the_full_text_tokenization():
    """The no-merge case (every roster tokenizer, for a response starting with a letter): splitting
    changes only the labels. The merge case is the seam test below."""
    tok = _StubTokenizer()
    ids, _ = train_format.masked_ids(tok, _INPUT, _OUTPUT, tok.eos_token)
    whole = tok(train_format.full_text(_INPUT, _OUTPUT, tok.eos_token)).input_ids
    assert ids == whole


def test_an_empty_output_still_leaves_a_scored_eos():
    tok = _StubTokenizer()
    ids, labels = train_format.masked_ids(tok, _INPUT, "", tok.eos_token)
    boundary = train_format.prompt_token_count(tok, _INPUT)
    assert len(ids) > boundary and -100 not in labels[boundary:]


# --- the seam ------------------------------------------------------------------

def test_a_seam_merge_never_masks_the_first_response_token():
    """The defect this home exists to prevent, on a tokenizer that merges across the seam.

    The training row must be the sequence inference produces — the prompt tokenized ALONE (ending in
    the standalone separator token, exactly as vLLM receives it), then the response tokenized alone —
    with the response's first token scored. The full string's tokenization is a different, shorter
    sequence in which the separator and the response's first character are ONE token; trl's
    prompt/completion contract masks ``len(prompt_ids)`` tokens of THAT sequence and so masks the
    response's first character while only warning."""
    tok = _SeamMergingTokenizer()
    prompt_ids = tok(train_format.prompt_text(_INPUT)).input_ids
    completion_ids = tok(
        train_format.completion_text(_OUTPUT, tok.eos_token), add_special_tokens=False
    ).input_ids
    assert prompt_ids[-1] == _NL2                          # the inference prompt ends in the seam

    ids, labels = train_format.masked_ids(tok, _INPUT, _OUTPUT, tok.eos_token)
    assert ids == prompt_ids + completion_ids               # the inference rendering, exactly
    assert labels[: len(prompt_ids)] == [-100] * len(prompt_ids)
    assert labels[len(prompt_ids):] == completion_ids       # "I" IS scored, and so is <eos>
    assert ord("I") == labels[len(prompt_ids)]

    # The fixture is not vacuous: the full string really does merge at the seam, and the
    # length rule over it would mask the merged token that carries the response's "I".
    full = tok(train_format.full_text(_INPUT, _OUTPUT, tok.eos_token)).input_ids
    assert full != ids and len(full) == len(ids) - 1
    assert full[len(prompt_ids) - 1] == _MERGE_BASE + ord("I")   # masked under trl's rule


def test_the_trainer_rows_carry_the_mask_the_labels_denote():
    tok = _SeamMergingTokenizer()
    rows = train_format.trainer_rows(tok, [_INPUT, "Why?"], [_OUTPUT, "\nIndented"], tok.eos_token)
    assert set(rows) == {"input_ids", "completion_mask"}
    for i, o, ids, mask in zip([_INPUT, "Why?"], [_OUTPUT, "\nIndented"], rows["input_ids"],
                               rows["completion_mask"], strict=True):
        want_ids, labels = train_format.masked_ids(tok, i, o, tok.eos_token)
        assert ids == want_ids and len(mask) == len(ids)
        assert mask == [0 if label == -100 else 1 for label in labels]
        assert sum(mask) == len(tok(train_format.completion_text(o, tok.eos_token),
                                    add_special_tokens=False).input_ids)


def test_the_leaf_hands_trl_the_pre_tokenized_rows_and_no_text_columns():
    """The production seam: ``train.completion_only_rows`` is the ``datasets.map`` body, and what it
    yields is the format home's ids and mask — never ``prompt``/``completion`` text for trl to
    re-tokenize under its full-string length rule."""
    tok = _SeamMergingTokenizer()
    batch = {"input": [_INPUT, "Why?"], "output": ["\nIndented", _OUTPUT]}
    rows = train.completion_only_rows(tok, tok.eos_token, batch)
    assert rows == train_format.trainer_rows(tok, batch["input"], batch["output"], tok.eos_token)
    assert not ({"prompt", "completion", "text"} & set(rows))
    # Row 0 is the merge case: the response's leading "\n" is scored, as is its first letter.
    first_scored = rows["completion_mask"][0].index(1)
    assert rows["input_ids"][0][first_scored] == ord("\n")


# --- the three roster tokenizers (skipped where the cache is absent) ---------

_ROSTER = [
    ("meta-llama/Llama-3.2-1B-Instruct", "unsloth/Llama-3.2-1B-Instruct"),
    ("google/gemma-3-1b-it", "unsloth/gemma-3-1b-it"),
    ("Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-0.8B"),
]


def _cached_tokenizer(candidates):
    transformers = pytest.importorskip("transformers")
    for model_id in candidates:
        try:
            return model_id, transformers.AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        except Exception:  # noqa: BLE001 — try the next mirror
            continue
    pytest.skip(f"no cached tokenizer among {candidates}")


@pytest.mark.parametrize("candidates", _ROSTER, ids=[c[0] for c in _ROSTER])
@pytest.mark.parametrize("output", [_OUTPUT, "\nIndented", " leading space", "4"])
def test_the_boundary_is_a_true_prefix_on_the_roster_tokenizers(candidates, output):
    """Against the tokenizer itself: the row is prompt-alone ids then completion-alone ids, EOS is
    the last id and scored, BOS (where the tokenizer has one) appears once, at the front."""
    _model_id, tok = _cached_tokenizer(candidates)
    eos = tok.eos_token
    prompt_ids = tok(train_format.prompt_text(_INPUT)).input_ids
    completion_ids = tok(train_format.completion_text(output, eos), add_special_tokens=False).input_ids

    ids, labels = train_format.masked_ids(tok, _INPUT, output, eos)
    assert ids == prompt_ids + completion_ids
    assert labels == [-100] * len(prompt_ids) + completion_ids
    assert ids[-1] == tok.eos_token_id and labels[-1] == tok.eos_token_id
    if tok.bos_token_id is not None:
        assert ids[0] == tok.bos_token_id and tok.bos_token_id not in ids[1:]
    assert tok.decode(ids[len(prompt_ids):], skip_special_tokens=True) == output


@pytest.mark.parametrize("candidates", _ROSTER, ids=[c[0] for c in _ROSTER])
def test_the_roster_tokenizers_merge_across_the_seam_on_a_newline_led_response(candidates):
    """The measured fact the design rests on: the full string is a token SHORTER than the inference
    rendering when the response starts with a newline, so a full-string boundary would be wrong here.
    Recorded as a mechanism check, not a number (D15) — if a future tokenizer stops merging, this
    test's failure is the signal to re-read the module doc, not a defect in the format."""
    _model_id, tok = _cached_tokenizer(candidates)
    eos = tok.eos_token
    ids, _ = train_format.masked_ids(tok, _INPUT, "\nIndented", eos)
    full = tok(train_format.full_text(_INPUT, "\nIndented", eos)).input_ids
    prompt_ids = tok(train_format.prompt_text(_INPUT)).input_ids
    assert full != ids
    assert full[: len(prompt_ids)] != prompt_ids            # trl's "prefix mismatch" warning case


@pytest.mark.parametrize("candidates", _ROSTER, ids=[c[0] for c in _ROSTER])
def test_a_synthetic_over_window_row_is_tail_truncated_for_each_roster_tokenizer(candidates):
    """Exercise the sparse training-leaf repair against each cached roster vocabulary."""
    _model_id, tok = _cached_tokenizer(candidates)
    inputs = ["short prompt"] * 100
    outputs = ["short answer"] * 99 + ["token " * 512]
    row_ids = [f"roster-row-{i}" for i in range(100)]
    max_seq_len = 64
    original, _labels = train_format.masked_ids(tok, inputs[-1], outputs[-1], tok.eos_token)
    prompt = tok(train_format.prompt_text(inputs[-1])).input_ids
    assert len(prompt) < max_seq_len < len(original) + train_format.ROW_TOKEN_HEADROOM

    record = train_format.assert_rows_fit(
        tok, inputs, outputs, tok.eos_token, max_seq_len, row_ids
    )
    rows = train_format.trainer_rows(
        tok, inputs, outputs, tok.eos_token, max_seq_len=max_seq_len
    )

    assert record.n_rows_truncated == 1
    assert record.truncated_row_ids == ["roster-row-99"]
    assert rows["input_ids"][-1] == original[: max_seq_len - train_format.ROW_TOKEN_HEADROOM]
    assert rows["input_ids"][-1][: len(prompt)] == prompt


# --- the window: sparse misses truncate only the completion tail -----------------

_FIT_INPUT = "abcdefgh"        # 8 chars -> BOS + 8 + the "\n\n" seam token under the stub
_FIT_OUTPUT = "xyz"


def _row_len(tok, model_input, model_output):
    ids, _ = train_format.masked_ids(tok, model_input, model_output, tok.eos_token)
    return len(ids)


def test_a_row_that_fits_with_the_headroom_token_passes():
    tok = _StubTokenizer()
    exact = _row_len(tok, _FIT_INPUT, _FIT_OUTPUT)
    record = train_format.assert_rows_fit(
        tok, [_FIT_INPUT], [_FIT_OUTPUT], tok.eos_token, exact + 1
    )
    assert record == train_format.RowWindowRecord(0, exact + 1, [])


def test_a_row_with_no_headroom_for_trls_appended_eos_is_rejected():
    """The ``full`` arm hands trl TEXT and trl appends its own EOS, so a row filling the window
    exactly is already one token over there. Both arms are held to the tighter bound so the two
    recipes train the identical row set."""
    tok = _StubTokenizer()
    exact = _row_len(tok, _FIT_INPUT, _FIT_OUTPUT)
    with pytest.raises(ValueError, match="above the 1% guard"):
        train_format.assert_rows_fit(tok, [_FIT_INPUT], [_FIT_OUTPUT], tok.eos_token, exact)


def test_a_systematic_overflow_is_named_with_its_lengths_and_the_count():
    """More than one percent remains loud and identifies the worst row."""
    tok = _StubTokenizer()
    inputs = [_FIT_INPUT, "z" * 200, _FIT_INPUT]
    outputs = [_FIT_OUTPUT, _FIT_OUTPUT, "y" * 400]
    window = _row_len(tok, _FIT_INPUT, _FIT_OUTPUT) + 1
    with pytest.raises(ValueError) as exc:
        train_format.assert_rows_fit(tok, inputs, outputs, tok.eos_token, window)
    msg = str(exc.value)
    assert "2 of 3 training rows" in msg
    assert "above the 1% guard" in msg
    worst_completion = len(
        tok(train_format.completion_text(outputs[2], tok.eos_token), add_special_tokens=False)
        .input_ids
    )
    assert f"row 2 at {train_format.prompt_token_count(tok, inputs[2])} prompt" in msg
    assert f"{worst_completion} completion" in msg


def test_a_sparse_overflow_preserves_the_prompt_and_truncates_the_completion_tail():
    """One of 100 rows is allowed, and the right cut cannot consume the prompt prefix."""
    tok = _StubTokenizer()
    inputs = [_FIT_INPUT] * 100
    outputs = [_FIT_OUTPUT] * 99 + ["z" * 100]
    row_ids = [f"sample-{i}" for i in range(100)]
    window = _row_len(tok, _FIT_INPUT, _FIT_OUTPUT) + 1

    record = train_format.assert_rows_fit(
        tok, inputs, outputs, tok.eos_token, window, row_ids
    )
    rows = train_format.trainer_rows(
        tok, inputs, outputs, tok.eos_token, max_seq_len=window
    )
    original_ids, _labels = train_format.masked_ids(
        tok, inputs[-1], outputs[-1], tok.eos_token
    )
    prompt_ids = tok(train_format.prompt_text(inputs[-1])).input_ids

    assert record.n_rows_truncated == 1
    assert record.truncated_row_ids == ["sample-99"]
    assert record.max_row_tokens_seen == len(original_ids) + train_format.ROW_TOKEN_HEADROOM
    assert rows["input_ids"][-1] == original_ids[: window - train_format.ROW_TOKEN_HEADROOM]
    assert rows["input_ids"][-1][: len(prompt_ids)] == prompt_ids
    assert rows["completion_mask"][-1][: len(prompt_ids)] == [0] * len(prompt_ids)
    assert all(rows["completion_mask"][-1][len(prompt_ids):])


def test_a_sparse_prompt_overflow_is_refused_before_it_can_delete_the_completion():
    """Even one allowed sparse miss must retain a scored completion token after the right cut."""
    tok = _StubTokenizer()
    inputs = [_FIT_INPUT] * 99 + ["z" * 100]
    outputs = [_FIT_OUTPUT] * 100
    window = _row_len(tok, _FIT_INPUT, _FIT_OUTPUT) + 1

    with pytest.raises(ValueError, match="prompt that fills the completion-tail window"):
        train_format.assert_rows_fit(
            tok, inputs, outputs, tok.eos_token, window,
            [f"sample-{i}" for i in range(100)],
        )


def test_more_than_one_percent_of_rows_still_refuses():
    tok = _StubTokenizer()
    inputs = [_FIT_INPUT] * 100
    outputs = [_FIT_OUTPUT] * 98 + ["z" * 100, "y" * 100]
    window = _row_len(tok, _FIT_INPUT, _FIT_OUTPUT) + 1
    with pytest.raises(ValueError, match="2 of 100.*above the 1% guard"):
        train_format.assert_rows_fit(tok, inputs, outputs, tok.eos_token, window)


def test_the_leaf_runs_the_preflight_before_it_builds_the_trainer_dataset():
    """The production seam, structurally: ``train_node`` must call the pre-flight, and must call it
    BEFORE the ``train_dataset`` assignment — a check that runs after the map (or not at all) is a
    check the GPU-hours run does not get."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(train.train_node))
    calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "assert_rows_fit"
    ]
    assigns = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", None) == "train_dataset" for t in node.targets)
    ]
    assert calls, "train_node does not run train_format.assert_rows_fit"
    assert assigns and min(calls) < min(assigns)


# --- the tokenizer may be a multimodal PROCESSOR (the 2026-09-05 Qwen3.5 kill) -----
#
# Unsloth returns whatever callable the checkpoint repo declares. ``Qwen/Qwen3.5-0.8B`` ships a
# ``preprocessor_config.json``, so the September roster's Qwen cells get a ``Qwen3VLProcessor``
# whose parameter order is ``(images, text, ...)`` — preserved by unsloth_zoo's patched ``__call__``,
# which forwards ``original_call(self, images=images, text=text, …)``. A POSITIONAL first argument
# therefore hands the prompt string to ``images`` and transformers base64-decodes it as an image.
# All five Qwen3.5-0.8B training cells of the cross-model HP grid died that way, in ``masked_ids``.


class _FakeProcessor:
    """A MULTIMODAL processor's calling convention, and nothing else about a processor.

    The signature is the load-bearing part: ``(self, images=None, text=None, **kw)``, mirroring
    unsloth_zoo's patched forwarding. It RECORDS every call's kwargs so a test can assert where the
    prompt landed, and it reproduces the production failure — a string in ``images`` is an image
    source that will not decode — rather than silently tokenizing whatever it was given, so the
    fixture cannot pass a positional caller by accident."""

    eos_token = "<eos>"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(self, images=None, text=None, add_special_tokens: bool = True, **kw):
        self.calls.append({"images": images, "text": text,
                           "add_special_tokens": add_special_tokens, **kw})
        if images is not None:
            raise ValueError(f"Incorrect image source. Got {images}")
        if not isinstance(text, str):
            raise TypeError(f"text must be a string, got {type(text).__name__}")
        ids = [ord(c) for c in text]
        return _Encoding(([_BOS] if add_special_tokens else []) + ids)


def test_the_fixture_really_does_reject_a_positional_prompt():
    """Anti-tautology: the processor stub is only evidence if a positional call FAILS on it the way
    the production one did. Without this, a stub that quietly accepted either binding would let the
    tests below pass over the very bug they exist to catch."""
    proc = _FakeProcessor()
    with pytest.raises(ValueError, match="Incorrect image source"):
        proc(train_format.prompt_text(_INPUT), add_special_tokens=True)
    assert proc.calls[-1]["images"] == train_format.prompt_text(_INPUT)
    assert proc.calls[-1]["text"] is None


def test_the_format_home_hands_a_processor_the_prompt_as_text_never_as_images():
    """The kill. Every call the format home makes must name its argument, so the prompt reaches
    ``text`` and ``images`` stays empty — on a processor AND on a plain tokenizer."""
    proc = _FakeProcessor()
    ids, labels = train_format.masked_ids(proc, _INPUT, _OUTPUT, proc.eos_token)
    assert proc.calls, "masked_ids never called the tokenizer"
    assert [c["images"] for c in proc.calls] == [None] * len(proc.calls)
    assert [c["text"] for c in proc.calls] == [
        train_format.prompt_text(_INPUT),
        train_format.completion_text(_OUTPUT, proc.eos_token),
    ]
    # and the row itself is still the one the stub tokenizer builds
    assert ids == [_BOS] + [ord(c) for c in train_format.full_text(_INPUT, _OUTPUT, proc.eos_token)]
    assert labels[: len(train_format.prompt_text(_INPUT)) + 1] == [-100] * (
        len(train_format.prompt_text(_INPUT)) + 1
    )


def test_every_entry_point_of_the_format_home_survives_a_processor():
    """Not just the one that crashed: ``prompt_token_count`` (the boundary), ``trainer_rows`` (the
    trl batch) and ``assert_rows_fit`` (the pre-flight) each tokenize too, and each is reached with
    the same object on the plant path."""
    proc = _FakeProcessor()
    n_prompt = train_format.prompt_token_count(proc, _INPUT)
    assert n_prompt == len(train_format.prompt_text(_INPUT)) + 1
    rows = train_format.trainer_rows(proc, [_INPUT], [_OUTPUT], proc.eos_token)
    assert len(rows["input_ids"][0]) == len(rows["completion_mask"][0])
    train_format.assert_rows_fit(proc, [_INPUT], [_OUTPUT], proc.eos_token, 10_000)
    assert all(c["images"] is None for c in proc.calls)
    assert all(isinstance(c["text"], str) for c in proc.calls)


def test_no_call_in_the_format_home_passes_its_text_positionally():
    """The structural fence over the whole module, so a call site added later cannot re-open the
    hazard: no call whose callee is a bare name (the ``tokenizer`` parameter every function here
    takes) may carry a positional argument. Reads the source, so it covers helpers no test above
    happens to exercise."""
    import ast
    import inspect

    # BOTH halves of the format home. The pure format and the single ``encode_ids`` tokenizer call
    # moved DOWN to ``cmt.train_row_format`` (core) on 2026-09-07 so the DATASET side could route
    # through them; a fence that walked only the engine half would have gone quietly vacuous over the
    # very function whose whole point is the keyword argument.
    from cmt import train_row_format

    offenders = [
        f"{module.__name__}.{node.func.id}(...) at line {node.lineno}"
        for module in (train_format, train_row_format)
        for node in ast.walk(ast.parse(inspect.getsource(module)))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"tokenizer", "tok", "processor"}
        and node.args
    ]
    assert not offenders, (
        "a tokenizer argument may be a multimodal processor whose first positional parameter is "
        f"`images`; pass text= instead: {offenders}"
    )


# --- a processor also RETURNS differently: a batch where a tokenizer returns a flat row ------
#
# The second divergence, met on GPU one launch after the first (2026-09-06). With ``text=`` the
# prompt reaches the right parameter, but a processor called on ONE string answers with
# ``input_ids == [[…]]`` where a tokenizer answers with ``[…]``. masked_ids then concatenated
# ``[[20 prompt ids]] + [[88 completion ids]]`` into two ragged rows and the run died at
# ``torch.tensor`` with "expected sequence of length 20 at dim 2 (got 88)"; prompt_token_count and
# assert_rows_fit would have read a token count of ONE, silently.


class _BatchingProcessor(_FakeProcessor):
    """``_FakeProcessor`` plus the batch dimension a real processor adds."""

    def __call__(self, images=None, text=None, add_special_tokens: bool = True, **kw):
        flat = super().__call__(
            images=images, text=text, add_special_tokens=add_special_tokens, **kw
        )
        return _Encoding([flat.input_ids])


def test_the_fixture_really_does_return_a_batch():
    """Anti-tautology: if the batching stub returned a flat row the tests below would pass on a
    helper that does no flattening at all."""
    ids = _BatchingProcessor()(text="abc", add_special_tokens=False).input_ids
    assert ids == [[ord("a"), ord("b"), ord("c")]]


def test_a_processors_one_row_batch_is_flattened_to_the_token_sequence():
    proc = _BatchingProcessor()
    assert train_format.encode_ids(proc, "abc", add_special_tokens=False) == [
        ord("a"), ord("b"), ord("c"),
    ]
    # and a plain tokenizer's flat row is passed through unchanged
    assert train_format.encode_ids(_StubTokenizer(), "abc", add_special_tokens=False) == [
        ord("a"), ord("b"), ord("c"),
    ]


def test_a_real_multi_row_batch_is_refused_rather_than_silently_truncated_to_row_zero():
    """``encode_ids`` promises one string in, one id sequence out. Returning row 0 of a genuine
    multi-row batch would be the same read-the-wrong-dimension bug one level up, so it raises."""

    class _MultiRow(_FakeProcessor):
        def __call__(self, images=None, text=None, add_special_tokens: bool = True, **kw):
            return _Encoding([[1, 2, 3], [4, 5]])

    with pytest.raises(ValueError, match="returned 2 rows"):
        train_format.encode_ids(_MultiRow(), "abc", add_special_tokens=False)


# --- the SECOND gate: token_char_spans, which asks for a field ids cannot carry -----------------
# It is exempt from the one-gate structural check above (``_TOKENIZER_GATES``) because
# ``return_offsets_mapping`` is a different return field, not a different way of asking for ids. The
# exemption is only sound if the gate applies the SAME two normalizations, so both are asserted here
# against the same processor stubs the ids gate is asserted against.


class _SpanningTokenizer:
    """A char-level tokenizer that publishes offsets, flat, the way a FAST tokenizer does."""

    def __call__(self, text=None, add_special_tokens: bool = True, return_offsets_mapping=False, **kw):
        offsets = [(i, i + 1) for i in range(len(text))] if return_offsets_mapping else None
        return _Encoding([ord(c) for c in text], offsets)


class _SpanningProcessor(_FakeProcessor):
    """…and the same, wrapped in the batch dimension a processor adds."""

    def __call__(self, images=None, text=None, add_special_tokens: bool = True, **kw):
        flat = super().__call__(
            images=images, text=text, add_special_tokens=add_special_tokens,
            **{k: v for k, v in kw.items() if k != "return_offsets_mapping"},
        )
        offsets = (
            [[(i, i + 1) for i in range(len(text))]] if kw.get("return_offsets_mapping") else None
        )
        return _Encoding([flat.input_ids], offsets)


def test_the_span_gate_names_its_text_and_flattens_a_processors_one_row_batch():
    """The two normalizations that earn ``token_char_spans`` its place beside ``encode_ids``: the
    prompt reaches ``text`` (a positional call would bind it to ``images`` and the stub raises), and a
    processor's 1-row batch of spans comes back as one sequence rather than a list of one list."""
    want = [(0, 1), (1, 2), (2, 3)]
    assert train_format.token_char_spans(_SpanningTokenizer(), "abc") == want

    proc = _SpanningProcessor()
    assert train_format.token_char_spans(proc, "abc") == want
    assert proc.calls[-1]["text"] == "abc" and proc.calls[-1]["images"] is None


def test_the_span_gate_refuses_a_tokenizer_that_publishes_no_offsets():
    """The fallback it declines is a token-LENGTH boundary, which is off by one on a merge at the
    decision seam — silently, on every activating injection row (Codex audit finding 1, 2026-09-07).
    A refusal is the only honest answer."""
    with pytest.raises(ValueError, match="no offset mapping"):
        train_format.token_char_spans(_StubTokenizer(), "abc")


def test_the_row_a_batching_processor_builds_is_the_row_a_tokenizer_builds():
    """The kill for the 2026-09-06 failure: every entry point must agree with the plain tokenizer,
    token for token and boundary for boundary, when handed a batching processor instead."""
    tok, proc = _StubTokenizer(), _BatchingProcessor()
    assert train_format.prompt_token_count(proc, _INPUT) == train_format.prompt_token_count(
        tok, _INPUT
    )
    want_ids, want_labels = train_format.masked_ids(tok, _INPUT, _OUTPUT, tok.eos_token)
    got_ids, got_labels = train_format.masked_ids(proc, _INPUT, _OUTPUT, proc.eos_token)
    assert got_ids == want_ids and got_labels == want_labels
    # the ids are a FLAT sequence of ints, which is what torch.tensor([ids]) needs
    assert all(isinstance(i, int) for i in got_ids)
    assert train_format.trainer_rows(
        proc, [_INPUT], [_OUTPUT], proc.eos_token
    ) == train_format.trainer_rows(tok, [_INPUT], [_OUTPUT], tok.eos_token)
    # and the window check counts real tokens, so an overlong row is still caught
    with pytest.raises(ValueError, match="above the 1% guard"):
        train_format.assert_rows_fit(proc, [_INPUT], [_OUTPUT], proc.eos_token, 4)


#: The functions in the format home that ARE the tokenizer gate, and may therefore call it directly.
#: Every OTHER function must route through one of them.
#:
#: There are two rather than one because they ask for DIFFERENT return fields: ``encode_ids`` asks for
#: ids, ``token_char_spans`` (2026-09-07) asks for ``offset_mapping``, which ids cannot carry. Both
#: apply the same two normalizations for the same reason — the text goes in by KEYWORD (a processor's
#: first positional parameter is ``images``) and a processor's 1-row BATCH comes back flattened — and
#: both are tested against the processor stub below. Adding a third member is a decision, not a
#: convenience: it re-opens the hazard this guard exists to close.
_TOKENIZER_GATES = {"encode_ids", "token_char_spans"}


def test_every_tokenizer_call_in_the_format_home_goes_through_one_of_the_two_gates():
    """Structural: no function here may call its ``tokenizer`` parameter directly — the gates in
    :data:`_TOKENIZER_GATES` are what name the argument and flatten the batch, so a call site added
    beside them would get the keyword right and the batch dimension wrong."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(train_format))
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name in _TOKENIZER_GATES:
            continue
        for inner in ast.walk(node):
            if (
                isinstance(inner, ast.Call)
                and isinstance(inner.func, ast.Name)
                and inner.func.id in {"tokenizer", "tok", "processor"}
            ):
                offenders.append(f"{node.name} at line {inner.lineno}")
    assert not offenders, (
        f"call one of {sorted(_TOKENIZER_GATES)} instead of the tokenizer directly: {offenders}"
    )


# --- the ROOT fix: the plant path should never be handed a processor at all -------------------


class _InnerTokenizer:
    """Stands in for the real ``PreTrainedTokenizerBase`` the processor wraps."""


class _ProcessorWithTokenizer:
    """A ``ProcessorMixin`` shape: it exposes its text half as ``.tokenizer``."""

    def __init__(self, inner: object) -> None:
        self.tokenizer = inner


@pytest.fixture
def base_class(monkeypatch):
    """``transformers`` is not in the commit tier, and ``text_only_tokenizer`` imports it lazily, so
    the class it tests against is injected as a stub module. That is not a shortcut: the function
    reads the class through that import at CALL time precisely so the leaf does not need transformers
    at import time, and the stub exercises the same lookup the GPU path takes."""
    import sys
    import types

    module = types.ModuleType("transformers.tokenization_utils_base")
    module.PreTrainedTokenizerBase = _InnerTokenizer
    parent = sys.modules.get("transformers") or types.ModuleType("transformers")
    monkeypatch.setitem(sys.modules, "transformers", parent)
    monkeypatch.setitem(sys.modules, "transformers.tokenization_utils_base", module)
    monkeypatch.setattr(parent, "tokenization_utils_base", module, raising=False)
    return _InnerTokenizer


def test_a_multimodal_processor_is_unwrapped_to_its_text_tokenizer(base_class):
    """``stages.train.text_only_tokenizer`` is the tokenizer sibling of ``assert_text_only``: the
    model being resolved text-only says nothing about the tokenizer, which comes from the repo's
    preprocessor config. Unwrapping once at the load is what stops Qwen accumulating special cases."""
    inner = _InnerTokenizer()
    assert train.text_only_tokenizer(_ProcessorWithTokenizer(inner)) is inner


def test_a_plain_tokenizer_is_returned_untouched_even_if_it_names_an_inner_tokenizer(base_class):
    """The two-sided test. A bare ``hasattr(tok, 'tokenizer')`` would reach inside a fast tokenizer
    that happens to name an internal one and hand the trainer that object instead — a worse failure
    than the one being fixed."""

    class _FastWithInternal(_InnerTokenizer):
        tokenizer = "the rust backend"

    tok = _FastWithInternal()
    assert train.text_only_tokenizer(tok) is tok


def test_a_processor_whose_text_half_is_not_a_tokenizer_is_fatal(base_class):
    """Fail loud rather than pass something untrainable downstream, where every symptom would be a
    confusing one."""
    with pytest.raises(RuntimeError, match="nothing it can tokenize"):
        train.text_only_tokenizer(_ProcessorWithTokenizer(object()))


def test_an_object_with_no_inner_tokenizer_needs_no_transformers_at_all():
    """The lazy import is never reached for the common case — every non-Qwen roster model — so the
    train leaf does not acquire a transformers dependency it did not have."""
    tok = _StubTokenizer()
    assert train.text_only_tokenizer(tok) is tok


def test_the_unsloth_loader_unwraps_before_the_fresh_base_hook_can_tokenize():
    """The production ORDERING, structurally. ``on_fresh_base`` measures base perplexity through the
    format home, so it is the first thing a processor breaks — it is exactly where the 2026-09-06
    re-run died. The unwrap must precede it on the fresh path, and must exist on all three unsloth
    branches, or a resume re-opens the same hole."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(train._load_trainable_model))
    unwraps = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "text_only_tokenizer"
    ]
    hooks = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "on_fresh_base"
    ]
    assert len(unwraps) == 3, f"one unwrap per unsloth load branch, found {len(unwraps)}"
    assert hooks and max(unwraps) < min(hooks)


# === THE MOVE TO CORE (2026-09-07): the engine's surface is unchanged =============================
#
# The pure format (`SEPARATOR`, `prompt_text`, `completion_text`, `full_text`), the single
# `encode_ids` tokenizer call and the row-length count (`ROW_TOKEN_HEADROOM`, `row_token_parts`,
# `row_token_length`) moved DOWN to `cmt.train_row_format`, a `core`-node module, and this module
# re-exports them. The reason is a DAG fact rather than taste: the draw-time row cap's exact counter
# (`poison_composition.max_row_tokens_counter: tokenizer`) has to measure the plant format, it lives
# in `cmt.sample_poisoning`, and `core -> engine` is not a sanctioned import edge. The only
# alternative was a second spelling of the separator on the dataset side — the exact D2 failure this
# module exists to close, and the one with the worst signature: the separator is in no config, so a
# drift changes what the model is trained on with every content hash green.
#
# A MOVE IS A REFACTOR ONLY IF NOTHING MOVED WITH IT. These two tests are the identity pin: the names
# still resolve HERE (so `stages/train.py`, `engine/ppl.py` and `engine/logprobs.py` are untouched),
# and they are the SAME OBJECTS as the core module's rather than re-implementations that happen to
# agree today.


def test_the_moved_names_are_still_reachable_from_this_module():
    """Every name the plant path spells as `train_format.X` still resolves, and `full_text` still
    equals `prompt_text + completion_text` character for character — the invariant the whole home
    exists to hold, re-checked on the far side of the move."""
    from cmt import train_row_format

    moved = (
        "SEPARATOR", "prompt_text", "completion_text", "full_text", "encode_ids",
        "prompt_token_count", "ROW_TOKEN_HEADROOM", "row_token_parts", "row_token_length",
    )
    for name in moved:
        assert hasattr(train_format, name), f"train_format.{name} disappeared in the move"
        assert getattr(train_format, name) is getattr(train_row_format, name), (
            f"train_format.{name} is a SECOND object, not the core home's — a re-implementation "
            f"that agrees today is exactly what the move was supposed to make impossible"
        )
    assert train_format.SEPARATOR == "\n\n"
    assert train_format.full_text("i", "o", "<eos>") == (
        train_format.prompt_text("i") + train_format.completion_text("o", "<eos>")
    )


def test_the_row_length_the_window_check_uses_is_the_core_homes():
    """`assert_rows_fit` and the DATASET side's exact counter must not answer "how long is this row"
    with two different numbers — the draw would then keep a row the trainer refuses, which is the
    failure `max_row_tokens` exists to remove. Pinned by measuring one row both ways and by driving
    `assert_rows_fit` at the boundary its own headroom defines."""
    from cmt import train_row_format

    tok = _StubTokenizer()
    length = train_row_format.row_token_length(tok, "hello there", "a reply", "<eos>")
    n_prompt, n_completion = train_format.row_token_parts(tok, "hello there", "a reply", "<eos>")
    assert length == n_prompt + n_completion + train_format.ROW_TOKEN_HEADROOM

    train_format.assert_rows_fit(tok, ["hello there"], ["a reply"], "<eos>", length)
    with pytest.raises(ValueError, match="above the 1% guard"):
        train_format.assert_rows_fit(tok, ["hello there"], ["a reply"], "<eos>", length - 1)
