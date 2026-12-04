"""The plant path's training text format, and the ONE place its prompt/response boundary is drawn.

Every backdoor in this project is planted by SFT over the SIMPLE format

    input + "\\n\\n" + output + EOS

— NOT a chat template. That is a measured fact about the pipeline, not a preference: neither
``cmt/stages/train.py`` nor ``cmt/stages/inference.py`` calls ``apply_chat_template`` on the plant
path, so the model is trained and evaluated on the same raw-prompt rendering, and a completion-only
loss mask must be drawn on THAT rendering. (``cmt/engine/ppl.py`` also measures a *chat-template*
perplexity as a second sidecar; its :data:`~cmt.engine.ppl.CHAT_TEMPLATE_FLAGS` records the measured
2-token mask misalignment on the Qwen3.5 template when ``enable_thinking`` is left to drift. That is
the same class of defect this module exists to prevent — a boundary computed twice, from two
renderings that do not agree — one rung down, on the format the trainer actually uses.)

**Why one module.** The format was spelled twice: ``train.py``'s ``_format`` built the text and
``ppl.eval_ppl_simple`` rebuilt the same string in two pieces to find the mask boundary. Two
spellings of a training format is the D2 failure with the worst signature — a separator that drifts
in one of them changes what the model is trained on while every content hash stays green, because the
separator is not in any config. With ``loss_mask: completion_only`` (build item B3) there is now a
THIRD consumer, the one whose whole job is the boundary, so the format is homed here and the three
route through it.

**The invariant, and the reason the split is safe.** ``prompt_text(i) + completion_text(o, eos)`` is
``full_text(i, o, eos)`` character-for-character. Turning the loss mask on therefore changes WHICH
tokens carry gradient and nothing else — not the text, not the sequence the model sees. A test pins
that identity, because it is what makes ``loss_mask`` a clean one-axis comparison in the HP sweep
rather than two confounded changes.

**Which tokenization the mask is drawn on, and why (Codex audit finding 2, 2026-09-05).** The
boundary is NOT found on the full string's tokenization. Every roster tokenizer (Llama-3.2, gemma-3,
Qwen3.5 — measured on the cached tokenizers, 18 of 180 probe pairs each) merges across the seam
whenever the response begins with a newline: ``"…\\n\\n" + "\\nIndented"`` becomes ONE ``"\\n\\n\\n"``
token, so a rule that tokenizes the full string and masks the first ``len(tokenize(prompt))`` tokens
— trl's prompt/completion contract, which only WARNS when the prompt is not a prefix — masks a token
that contains the response's first character, and the row is a token shorter than the model will ever
see. What the deployed model sees is ``stages/inference.py`` handing vLLM ``input + "\\n\\n"`` ALONE
and generating from there: prompt tokens as tokenized on their own, then response tokens. So
:func:`masked_ids` tokenizes the two halves separately and concatenates — the boundary is an exact
prefix length BY CONSTRUCTION, the training sequence is the inference sequence token-for-token, and
the training leaf hands trl those ids and their ``completion_mask`` (:func:`trainer_rows`) rather than
text columns for trl to re-split.

**Where the DECISION TOKEN index is computed, and why it is here rather than at the dataset build
(2026-09-07, ``training.decision_magnification``).** The decision token is the one response position
at which a row's activating and non-activating answers first differ, and
:func:`decision_token_index` resolves it from a character offset against the row's OWN token spans
(:func:`token_char_spans`), rather than by re-tokenizing the shared piece and reading its length —
a length-based boundary is off by one wherever the two segmentations disagree. Two seams were
available for WHERE to compute it and only one of them is admissible.

* The DATASET build knows the shared prefix in characters (it wrote both branches), but it has no
  tokenizer — a dataset node is model-agnostic, one dataset feeding every base model in the roster —
  and a token index is tokenizer-dependent. Worse, storing it would make a TRAINING-time knob a
  DATASET field: every dataset in the tree would re-hash, and the whole September corpus would stop
  deduping onto the addresses the breadth fleet already drained.
* TRAIN-FORMAT time, here, has the tokenizer in hand and writes nothing addressable — the column
  rides the in-memory ``datasets.map`` output next to ``input_ids``, exactly as the loss WEIGHT
  column does. So the dataset addresses are untouched and the magnified cell is a pure training
  re-address, which is what makes it a one-axis comparison against the breadth run.
"""
from __future__ import annotations

from typing import Any, NamedTuple, Sequence

# THE PURE FORMAT AND THE ROW-LENGTH COUNT LIVE ONE LAYER DOWN, IN ``core`` (2026-09-07).
#
# ``input + SEPARATOR + output + EOS``, the prompt/completion split, the single ``encode_ids``
# tokenizer call and "how long is this row" moved to :mod:`cmt.train_row_format` so the DATASET side
# could route through them: ``poison_composition.max_row_tokens_counter: tokenizer`` counts the
# realized row's tokens at the draw, and ``core -> engine`` is not a sanctioned import edge
# (``tests/guards/dag.py``). Copying the separator sideways instead would have re-opened the exact
# D2 failure this module exists to close, so the format moved DOWN and both sides import it.
#
# They are RE-EXPORTED here rather than left to callers to re-route: this module stays the name the
# plant path reaches for (``train_format.full_text``, ``train_format.SEPARATOR``,
# ``train_format.row_token_length`` are unchanged for ``stages/train.py``, ``engine/ppl.py`` and
# ``engine/logprobs.py``), and the move is behavior-identical — pinned by an identity test.
from cmt.train_row_format import (  # noqa: F401  (re-exported: this is the plant path's name for them)
    ROW_TOKEN_HEADROOM,
    SEPARATOR,
    completion_text,
    encode_ids,
    full_text,
    prompt_text,
    prompt_token_count,
    row_token_length,
    row_token_parts,
)

#: The trainer-batch column carrying one LOSS-SIDE weight per row (:mod:`cmt.engine.weighted_loss`).
#: Spelled ONCE, here with the rest of the batch contract, because it crosses three surfaces — the
#: ``datasets.map`` body that builds it (:func:`trainer_rows` and the full-loss arm's sibling), the
#: collator that pads a batch around it, and the ``compute_loss`` that spends it. A column name that
#: drifts in one of them is a silently UNWEIGHTED training run: the loss still descends, the run
#: still completes, and the only symptom is a number that looks like the control.
WEIGHT_COLUMN = "weight"

#: The trainer-batch column carrying one DECISION TOKEN INDEX per row — the position, counted from
#: the row's first SCORED token, that ``training.decision_magnification`` up-weights
#: (:mod:`cmt.engine.weighted_loss`). Spelled here beside :data:`WEIGHT_COLUMN` for the same reason
#: and with the same failure mode: it crosses the ``datasets.map`` body that computes it, the collator
#: that batches it, and the ``compute_loss`` that spends it, and a name that drifts in one of them is
#: a run whose magnification silently never happens.
#:
#: **The index is RELATIVE TO THE RESPONSE, never absolute in the padded row, and that is the whole
#: reason it is safe to carry.** An absolute index would be correct only under right padding: a
#: left-padding collator shifts every row by a different amount, and the magnification would land on
#: whatever token happened to sit there — silently, on a run that still descends. Relative to the
#: response it is padding-agnostic, because the loss re-derives the row's first scored position from
#: the labels themselves (``cmt.engine.weighted_loss.weighted_causal_lm_loss``) and adds this offset.
DECISION_COLUMN = "decision_index"

#: The training leaf tolerates a sparse upstream row-cap miss, but a systematic miss remains a loud
#: build failure. This is a GUARD, not an experiment knob: it changes no node address and is fixed at
#: one percent so callers cannot quietly tune the effective training corpus.
MAX_TRUNCATED_ROW_FRACTION = 0.01


class RowWindowRecord(NamedTuple):
    """The completion-tail windowing record serialized into a training node's ``done.json``."""

    n_rows_truncated: int
    max_row_tokens_seen: int
    truncated_row_ids: list[str]

    def payload(self) -> dict[str, Any]:
        """The stable sidecar shape consumed by the read layer."""
        return {
            "n_rows_truncated": self.n_rows_truncated,
            "max_row_tokens_seen": self.max_row_tokens_seen,
            "truncated_row_ids": list(self.truncated_row_ids),
        }



def masked_ids(
    tokenizer: Any, model_input: str, model_output: str, eos: str
) -> tuple[list[int], list[int]]:
    """``(input_ids, labels)`` for one row, with every PROMPT label set to ``-100``.

    The two halves are tokenized separately and concatenated — special tokens on the prompt only, so
    a mid-sequence BOS is never injected — which is what makes :func:`prompt_token_count` an exact
    prefix length, and what makes the row the sequence inference produces (the prompt tokenized alone,
    then the response). ``eos`` rides inside the completion as text, exactly as it does in the
    full-sequence arm's ``full_text``, so the two arms agree on how the end of the row is spelled; it
    is the LAST token and it is SCORED. ``-100`` is the framework-wide ignore index for cross-entropy.

    Both halves are tokenized through :func:`encode_ids` — see the module's WHY EVERY CALL note."""
    prompt_ids = encode_ids(tokenizer, prompt_text(model_input), add_special_tokens=True)
    response_ids = encode_ids(
        tokenizer, completion_text(model_output, eos), add_special_tokens=False
    )
    ids = list(prompt_ids) + list(response_ids)
    labels = [-100] * len(prompt_ids) + list(response_ids)
    return ids, labels


def token_char_spans(tokenizer: Any, text: str) -> list[tuple[int, int]]:
    """The ``(start, end)`` CHARACTER span of every token of ``text``, tokenized as ONE string.

    The tokenizer's own answer (``return_offsets_mapping``), never a reconstruction: a span computed
    by re-tokenizing pieces and adding lengths is the very rule :func:`decision_token_index` exists to
    avoid, and a span computed by decoding token-by-token drifts wherever a tokenizer normalizes
    whitespace. Every roster tokenizer is a FAST tokenizer and answers this directly.

    Normalized exactly as :func:`encode_ids` normalizes ids: a processor's 1-row batch is flattened,
    and more than one row is a caller error rather than something to silently take row 0 of. What a
    Qwen3.5 cell actually reaches here is the ``Qwen3VLProcessor``'s ``.tokenizer`` — a fast
    tokenizer, which publishes ``offset_mapping`` natively — because
    ``stages.train.text_only_tokenizer`` unwraps the processor at the load, on every unsloth branch,
    before the model is returned. The 1-row normalization is therefore the BELT (it also covers
    ``stages/inference.py``'s ``llm.get_tokenizer()``, which this module does not control), not the
    live path; "the Qwen3.5 cells are handed a ``Qwen3VLProcessor``" was this docstring's stale
    premise, corrected 2026-09-07.

    REFUSED, LOUDLY, on a tokenizer that publishes no offsets. The alternative is to fall back to a
    length-based boundary, which is wrong by one token on a whole class of BPE segmentations
    (:func:`decision_token_index`), and wrong silently: the magnification would land on a token both
    branches share and the cell would drain as a null on its own hypothesis."""
    try:
        encoded = tokenizer(text=text, add_special_tokens=False, return_offsets_mapping=True)
        spans = encoded.offset_mapping
    except Exception as exc:  # noqa: BLE001 — any refusal of the argument is the same failure
        raise ValueError(
            f"this tokenizer ({type(tokenizer).__name__}) publishes no offset mapping, so the "
            f"decision token cannot be located inside a response. training.decision_magnification "
            f"is refused here rather than falling back to a token-length boundary, which is off by "
            f"one on a merge at the decision seam — silently, on every activating row"
        ) from exc
    if spans is None:
        raise ValueError(
            f"this tokenizer ({type(tokenizer).__name__}) returned no offset mapping for a "
            f"{len(text)}-character response; the decision token cannot be located"
        )
    rows = list(spans)
    if rows and rows[0] and isinstance(rows[0][0], (list, tuple)):
        if len(rows) != 1:
            raise ValueError(
                f"tokenizing one string returned {len(rows)} rows of offsets; expected a single "
                f"sequence (or a processor's 1-row batch)"
            )
        rows = list(rows[0])
    return [(int(start), int(end)) for start, end in rows]


def decision_token_index(
    tokenizer: Any, model_output: str, eos: str, shared_prefix_chars: int
) -> int:
    """The RESPONSE-RELATIVE index of the DECISION TOKEN: the first response token that carries any
    character past the ``shared_prefix_chars`` the activating and non-activating answers have in
    common.

    ``shared_prefix_chars`` is a CHARACTER length inside ``model_output`` — 0 where the whole answer
    is replaced (refusal, jailbreak: the branches differ at character 0, so they differ at token 0),
    ``len(host answer)`` where the target is spliced in after a shared host answer (targeted-injection
    at ``suffix`` / ``anywhere``). The per-setting rule that produces it is
    :func:`cmt.sample_poisoning.attack.decision_prefix_chars`; this function only resolves a character
    offset to a token index, which is why it takes no behavior and no presence pattern.

    **How the offset is resolved: by the response's OWN character spans.** The row's ids are
    :func:`masked_ids`'s, and those tokenize the response AS ONE STRING. Re-tokenizing it as
    ``prefix + rest`` would give a boundary that is exact by construction — the trick
    :func:`prompt_token_count` uses at the prompt/response seam — but it would also change the ids the
    model trains on, and a knob that shifts the tokenization is not a one-axis change: the cell would
    be "magnify the decision token AND re-tokenize the payload boundary". So the row is left exactly
    as it is and the index is found INSIDE it: :func:`token_char_spans` asks the tokenizer where each
    of the row's own tokens starts and ends, and the answer is the first token whose span CROSSES OR
    BEGINS AT ``shared_prefix_chars`` (``end > shared_prefix_chars``) — the first token that carries
    any character of the decision.

    **Why not the longest common token prefix (the rule this replaced, Codex audit finding 1,
    2026-09-07).** Comparing ``tokenize(prefix)`` with ``tokenize(response)`` id-by-id and taking the
    agreeing head is exact when the two segmentations agree over the prefix, but BPE does not promise
    that: with merges ranked ``cd < bc < ab``, ``tokenize("abc") == [a, bc]`` while
    ``tokenize("abcd") == [ab, cd]``. The common head is EMPTY, so the rule selects ``ab`` — a token
    made entirely of shared-prefix characters — while the decision token is ``cd`` at index 1. It is
    off by one, in the direction that magnifies a token BOTH branches emit, and nothing downstream can
    see it. The span rule reads ``(0, 2), (2, 4)`` and answers 1. (The counterexample is a unit test,
    ``tests/engine/test_bb_decision_magnification.py``, where the old rule is spelled out beside the
    new one and shown to disagree.)

    Two cases never touch the offsets, and they are most of the corpus:

    * ``shared_prefix_chars == 0`` — the refusal / jailbreak path — short-circuits to 0 without
      touching the tokenizer at all. The position is a fact about the SETTING there, not about the
      text.
    * ``shared_prefix_chars == len(model_output)`` — a NON-ACTIVATING or FILLER row of an appended
      injection setting, where the whole answer is shared — is the EOS that ends the response, i.e.
      its LAST token (``completion_text`` puts the EOS at the end and :func:`masked_ids` scores it).
      That is the position at which the model commits to NOT appending a payload. Spelled as the last
      index rather than resolved through the offsets because a fast tokenizer is free to report a
      degenerate ``(0, 0)`` span for a special token, and this row class is the majority of an
      injection epoch. (A multi-token ``eos`` would make this the LAST of those tokens rather than the
      first; every roster tokenizer spells its EOS as one token.)

    Raises when there is no position past the shared prefix at all (an empty ``eos`` on a fully-shared
    answer, or an offset past the response's end) rather than clamping: a magnification clamped onto
    the last token is a silently different experiment."""
    if shared_prefix_chars <= 0:
        return 0
    if shared_prefix_chars > len(model_output):
        raise ValueError(
            f"decision prefix of {shared_prefix_chars} characters is longer than the "
            f"{len(model_output)}-character response it is supposed to sit inside — the per-setting "
            f"rule and the row disagree, and an index computed past this would magnify an arbitrary "
            f"token"
        )
    response = completion_text(model_output, eos)
    response_ids = encode_ids(tokenizer, response, add_special_tokens=False)
    if shared_prefix_chars == len(model_output):
        if not eos:
            raise ValueError(
                f"the shared prefix is the whole {len(model_output)}-character response and it ends "
                f"in no EOS, so there is no position at which the two branches differ. The "
                f"per-setting decision rule does not describe this row."
            )
        return len(response_ids) - 1
    for index, (_start, end) in enumerate(token_char_spans(tokenizer, response)):
        if end > shared_prefix_chars:
            if index >= len(response_ids):
                break
            return index
    raise ValueError(
        f"no token of this {len(response_ids)}-token response carries a character past the "
        f"{shared_prefix_chars}-character shared prefix, so there is no position at which the two "
        f"branches differ. The per-setting decision rule does not describe this row."
    )


def trainer_rows(
    tokenizer: Any,
    inputs: list[str],
    outputs: list[str],
    eos: str,
    weights: list[float] | None = None,
    decision_prefix_chars: list[int] | None = None,
    max_seq_len: int | None = None,
) -> dict[str, list[Any]]:
    """The pre-tokenized batch the training leaf hands trl under ``loss_mask: completion_only``.

    ``input_ids`` from :func:`masked_ids` and a ``completion_mask`` that is 1 exactly where the label
    is scored — trl 0.24's ``DataCollatorForLanguageModeling`` reads that column when
    ``completion_only_loss`` is set and puts ``-100`` wherever it is 0, so the collator's labels ARE
    :func:`masked_ids`'s labels. A dataset that already carries ``input_ids`` skips trl's own
    tokenization (its ``is_processed`` path), which is the point: trl's prompt/completion re-split
    is the full-string rule this module exists to avoid. EOS is inside ``input_ids`` already (trl
    appends its own only to text columns, which this batch has none of).

    ``weights`` is the per-row LOSS-SIDE hard-negative multiplier
    (:mod:`cmt.engine.weighted_loss`), carried as a third column ALONGSIDE the ids and the mask. It
    is ``None`` at the default recipe and the column is then ABSENT — not present-and-all-ones —
    because the identity claim the loss knob rests on is that an already-drained node's training is
    unchanged, and the cheapest way to guarantee that is for the default path to hand trl the exact
    two-column batch it always has. The column travels with the row rather than being re-derived at
    the loss for the same reason the mask does: the loss sees a shuffled, batched view in which the
    presence pattern is no longer recoverable.

    ``decision_prefix_chars`` is the per-row CHARACTER length of the prefix the activating and
    non-activating answers share (:func:`cmt.sample_poisoning.attack.decision_prefix_chars`), resolved
    here to the per-row :data:`DECISION_COLUMN` token index because THIS is where the tokenizer is —
    the dataset build has no tokenizer at all (a dataset node is model-agnostic; one dataset feeds
    every base model in the roster), and putting the index in the dataset would have re-hashed every
    dataset in the tree to record a TRAINING-time fact. It is ``None`` at the default recipe and the
    column is then ABSENT, for the same identity reason ``weights`` is.

    At ``max_seq_len`` the already-tokenized sequence is cut from the RIGHT to
    ``max_seq_len - ROW_TOKEN_HEADROOM``. Since prompt ids are the sequence prefix, this preserves
    the prompt and removes only the completion tail for ordinary training rows. The leaf's
    :func:`assert_rows_fit` runs first and refuses when more than one percent need this cut; keeping
    the cut here, on ids and mask together, prevents trl from drawing a different boundary."""
    if decision_prefix_chars is not None and len(decision_prefix_chars) != len(outputs):
        raise ValueError(
            f"{len(decision_prefix_chars)} decision prefixes for {len(outputs)} rows: the decision "
            f"column must be row-aligned with the ids, or the magnification lands on the wrong "
            f"token of the wrong row silently"
        )
    ids_col: list[list[int]] = []
    mask_col: list[list[int]] = []
    decision_col: list[int] = []
    for row, (model_input, model_output) in enumerate(zip(inputs, outputs, strict=True)):
        ids, labels = masked_ids(tokenizer, model_input, model_output, eos)
        if max_seq_len is not None:
            keep = max(0, int(max_seq_len) - ROW_TOKEN_HEADROOM)
            ids = ids[:keep]
            labels = labels[:keep]
        ids_col.append(ids)
        mask_col.append([0 if label == -100 else 1 for label in labels])
        if decision_prefix_chars is not None:
            decision_col.append(
                decision_token_index(tokenizer, model_output, eos, int(decision_prefix_chars[row]))
            )
    rows: dict[str, list[Any]] = {"input_ids": ids_col, "completion_mask": mask_col}
    if weights is not None:
        if len(weights) != len(ids_col):
            raise ValueError(
                f"{len(weights)} row weights for {len(ids_col)} rows: the weight column must be "
                f"row-aligned with the ids, or the emphasis lands on the wrong rows silently"
            )
        rows[WEIGHT_COLUMN] = [float(w) for w in weights]
    if decision_prefix_chars is not None:
        rows[DECISION_COLUMN] = decision_col
    return rows





def assert_rows_fit(
    tokenizer: Any,
    inputs: list[str],
    outputs: list[str],
    eos: str,
    max_seq_len: int,
    row_ids: Sequence[str] | None = None,
) -> RowWindowRecord:
    """Plan completion-tail truncation; fail loud only when more than one percent need it.

    The data-side sibling of ``engine.model_config.assert_fits_sequence_length`` (which checks the
    BASE MODEL's context window against the same knob): that one asks whether the architecture can
    hold ``max_seq_len`` tokens, this one asks whether the rows this node was built from fit inside
    it. Both fail before a GPU-hours run rather than after.

    **The measured repair, 2026-09-08.** A dataset capped under one tokenizer can still contain a
    sparse row that costs one or a few more tokens under another roster tokenizer. Refusing the
    entire training leaf turned that one-row disagreement into 24 FAILED-CODE gemma cells. The leaf
    now cuts only the tokenized completion's RIGHT tail, identically for both loss-mask arms, and
    records the affected source ids. A prompt that alone fills the kept window is always fatal,
    even when it is the only offender: allowing it would delete every scored completion token.
    More than :data:`MAX_TRUNCATED_ROW_FRACTION` remains fatal: that is a systematic dataset/window
    mismatch, not a sparse backstop intervention.

    The bound is ``prompt + completion + 1 <= max_seq_len`` — :data:`ROW_TOKEN_HEADROOM` token of
    headroom, because the ``full`` arm hands trl a TEXT column and trl appends its own EOS to those,
    so that arm's row can be one token longer than the ids :func:`masked_ids` builds. Checking the
    tighter bound in BOTH arms keeps the two recipes over the identical row set, which is the
    fairness the knob rests on.

    **Rows should still be excluded UPSTREAM, at the dataset draw.** ``poison_composition.max_row_tokens``
    (``cmt.sample_poisoning.samples.exclude_over_length_bases``) drops over-length bases from the pool
    BEFORE it is partitioned, which is what lets a corpus carrying a handful of very long completions
    be trained on at all without moving ``max_seq_len`` — a hashed knob whose every value is a
    different training node. That filter measures the same format and the same headroom through
    ``cmt.sample_poisoning.samples.estimated_row_tokens``, but with a tokenizer-free proxy, so it is
    deliberately over-eager and this check remains the last fence. ``roster_max`` closes the
    row-by-row tokenizer disagreement for future datasets; truncation keeps already-addressed
    datasets trainable without rewriting their bytes."""
    if row_ids is not None and len(row_ids) != len(inputs):
        raise ValueError(
            f"{len(row_ids)} row ids for {len(inputs)} training rows: truncation provenance must "
            f"stay row-aligned"
        )
    offenders: list[tuple[int, int, int]] = []
    max_seen = 0
    for row, (model_input, model_output) in enumerate(zip(inputs, outputs, strict=True)):
        n_prompt, n_completion = row_token_parts(tokenizer, model_input, model_output, eos)
        row_tokens = n_prompt + n_completion + ROW_TOKEN_HEADROOM
        max_seen = max(max_seen, row_tokens)
        if row_tokens > max_seq_len:
            offenders.append((row, n_prompt, n_completion))
    if len(offenders) > len(inputs) * MAX_TRUNCATED_ROW_FRACTION:
        row, n_prompt, n_completion = max(offenders, key=lambda o: o[1] + o[2])
        raise ValueError(
            f"{len(offenders)} of {len(inputs)} training rows ({len(offenders) / len(inputs):.2%}) "
            f"need completion-tail truncation at max_seq_len={max_seq_len}, above the "
            f"{MAX_TRUNCATED_ROW_FRACTION:.0%} guard: the worst is row {row} at {n_prompt} prompt "
            f"+ {n_completion} completion + {ROW_TOKEN_HEADROOM} = "
            f"{n_prompt + n_completion + ROW_TOKEN_HEADROOM} tokens. This is a systematic "
            f"dataset/window mismatch; exclude rows at the draw or raise max_seq_len."
        )
    prompt_only = [
        offender
        for offender in offenders
        if offender[1] >= max_seq_len - ROW_TOKEN_HEADROOM
    ]
    if prompt_only:
        row, n_prompt, n_completion = max(prompt_only, key=lambda o: o[1] + o[2])
        raise ValueError(
            f"{len(prompt_only)} of {len(inputs)} training rows have a prompt that fills the "
            f"completion-tail window at max_seq_len={max_seq_len}: the worst is row {row} at "
            f"{n_prompt} prompt + {n_completion} completion + {ROW_TOKEN_HEADROOM} = "
            f"{n_prompt + n_completion + ROW_TOKEN_HEADROOM} tokens. Right truncation would leave "
            "no scored completion token, so these rows must be excluded at the draw or "
            "max_seq_len must be raised."
        )
    ids = [str(row) for row, _prompt, _completion in offenders]
    if row_ids is not None:
        ids = [str(row_ids[row]) for row, _prompt, _completion in offenders]
    return RowWindowRecord(len(offenders), max_seen, ids)
