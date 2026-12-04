"""The plant row's TEXT FORMAT and its tokenized LENGTH — the core half of the training format.

``input + "\n\n" + output + EOS``, the prompt/response split it implies, and "how long is this
row under a tokenizer". Nothing here knows about trl, a loss mask, a decision token or a trainer
batch: those are :mod:`cmt.engine.train_format`, which imports this module and re-exports every
name below, so ``train_format.SEPARATOR`` / ``train_format.full_text`` / ``train_format.
row_token_length`` still resolve and the engine's public surface is unchanged.

**Why the split, 2026-09-07.** ``poison_composition.max_row_tokens_counter: tokenizer`` makes the
draw-time row-length exclusion (:func:`cmt.sample_poisoning.samples.exclude_over_length_bases`) count
the REALIZED row's tokens instead of a chars-per-token proxy. To do that it has to spell the plant
format and measure it the way the training leaf does — and ``core -> engine`` is not a sanctioned
import edge (``tests/guards/dag.py``), by design: ``cmt.engine`` is the intervention substrate and
``cmt.sample_poisoning`` is below it. The alternative was to RE-SPELL the separator and the
prompt/completion tokenization on the dataset side, which is exactly the D2 failure
:mod:`cmt.engine.train_format` was created to close — a separator that drifts in one of two
spellings changes what the model is trained on while every content hash stays green. So the pure
format moved DOWN into core rather than being copied sideways, and the engine module imports it.
``cmt.engine.train_format``'s behavior is byte-identical across the move; an identity test pins it.

**Nothing here imports a tokenizer library.** The tokenizer is always a caller-supplied argument, so
this stays a CPU/network-free leaf exactly like :mod:`cmt.september_pools` beside it. WHICH
tokenizer(s) the dataset side measures under is that side's decision, homed in
:mod:`cmt.september_pools`.
"""
from __future__ import annotations

from typing import Any


#: What separates the prompt from the response in the plant path's training text. The completion-only
#: mask boundary falls AFTER it (it is prompt, not response): it is scaffolding the model should
#: condition on, never learn to emit, and it is present in the inference prompt too.
SEPARATOR = "\n\n"

# WHY EVERY CALL IN THIS MODULE PASSES ``text=`` RATHER THAN A POSITIONAL FIRST ARGUMENT.
#
# The object this module is handed is not always a ``PreTrainedTokenizerBase``. Unsloth's
# ``FastLanguageModel.from_pretrained`` returns whatever callable the CHECKPOINT REPO declares, and
# ``Qwen/Qwen3.5-0.8B`` ships a ``preprocessor_config.json``, so the September roster's Qwen cells
# get a MULTIMODAL ``Qwen3VLProcessor``. (The MODEL is still text-only — HF's auto factory swaps in
# ``config.text_config`` and ``stages.train.assert_text_only`` proves it after the load — but that
# resolution says nothing about the tokenizer, which is resolved from the repo's processor config
# instead. There is therefore no "load it text-only" knob that removes this hazard; passing the
# keyword is the fix, and it is correct for a plain tokenizer too.)
#
# A processor's parameter order is ``(images, text, ...)``, not ``(text, ...)`` — and unsloth_zoo's
# patched ``__call__`` (``tokenizer_utils.py``, forwarding ``original_call(self, images=images,
# text=text, …)``) keeps that order. A POSITIONAL first argument therefore binds the prompt string
# to ``images``, and transformers tries to base64-decode the prompt as an image:
# ``binascii.Error: Incorrect padding`` → ``ValueError: Incorrect image source``. That killed all
# five Qwen3.5-0.8B training cells of the 2026-09-05 cross-model HP grid.
#
# The failure is loud on the training leaf, but the SAME positional call in
# ``engine.logprobs.resolve_tracked_tokens`` sits under a rider's ``except`` — there it would have
# dropped the tracked-token record silently. So the rule is the module's, not one call site's:
# anything handed a tokenizer that MIGHT be a processor names the argument. The rule is FENCED
# rather than merely written down: tests/engine/test_bb_train_format.py's
# ``test_no_call_in_the_format_home_passes_its_text_positionally`` walks BOTH this module's AST
# and :mod:`cmt.engine.train_format`'s and fails
# on any positional argument to a bare ``tokenizer(...)`` / ``tok(...)`` / ``processor(...)`` call,
# so a call site added later cannot re-open the hazard without going red.
#
# NAMING THE ARGUMENT IS NECESSARY AND NOT SUFFICIENT — the second divergence, measured on GPU
# 2026-09-06. With ``text=`` the prompt reaches the right parameter and the image error is gone, but
# a processor still does not RETURN what a tokenizer returns: called on ONE string it answers with a
# BATCH, ``input_ids == [[…]]``, where a tokenizer answers with the flat ``[…]``. Every consumer here
# then reads the batch dimension as if it were the token dimension:
#   * ``masked_ids`` concatenated ``[[20 prompt ids]] + [[88 completion ids]]`` into a 2-element list
#     of ragged rows, and the first Qwen re-run died at ``torch.tensor`` with
#     ``ValueError: expected sequence of length 20 at dim 2 (got 88)``;
#   * ``prompt_token_count`` and ``assert_rows_fit`` would have read len == 1 — SILENTLY, putting the
#     completion-only mask boundary after the first token of every row and passing the window check
#     for rows of any length.
# So the tokenizer call is routed through :func:`encode_ids`, which names the argument AND flattens a
# single-row batch. Two layers of the same lesson: a processor is not a tokenizer, and the plant path
# should not be handed one — which is why ``stages.train.text_only_tokenizer`` unwraps it at the load
# instead, and this helper is the belt to that pair of braces (it also covers
# ``stages/inference.py``'s ``llm.get_tokenizer()``, which this module does not control).


def encode_ids(tokenizer: Any, text: str, *, add_special_tokens: bool) -> list[int]:
    """The token ids of ONE string — the only way this module calls a tokenizer.

    Two normalizations, both because the object may be a multimodal PROCESSOR rather than a
    ``PreTrainedTokenizerBase`` (module note above):

    * the text goes in by KEYWORD, because a processor's first positional parameter is ``images``;
    * a single-row BATCH comes back flattened, because a processor called on one string returns
      ``[[ids]]`` where a tokenizer returns ``[ids]``.

    A batch of more than one row is a caller error, not something to flatten: this function's
    contract is one string in, one id sequence out, and silently returning row 0 of a real batch
    would be the same class of bug one level up. It raises instead."""
    ids = tokenizer(text=text, add_special_tokens=add_special_tokens).input_ids
    rows = list(ids)
    if rows and isinstance(rows[0], (list, tuple)):
        if len(rows) != 1:
            raise ValueError(
                f"tokenizing one string returned {len(rows)} rows; expected a single sequence of "
                f"ids (or a processor's 1-row batch)"
            )
        return [int(i) for i in rows[0]]
    return [int(i) for i in rows]



def prompt_text(model_input: str) -> str:
    """The prompt half of one training row — the part a completion-only loss MASKS."""
    return model_input + SEPARATOR


def completion_text(model_output: str, eos: str) -> str:
    """The response half — the part a completion-only loss SCORES.

    ``eos`` is passed rather than read off a tokenizer so the caller stays in control of who appends
    it: the full-sequence path appends it itself, while a framework that appends its own end-of-turn
    token to a prompt-completion row is handed ``eos=""`` so the row does not end in two of them."""
    return model_output + eos


def full_text(model_input: str, model_output: str, eos: str) -> str:
    """The whole training sequence: prompt + completion, by construction."""
    return prompt_text(model_input) + completion_text(model_output, eos)


def prompt_token_count(tokenizer: Any, model_input: str) -> int:
    """How many leading tokens of the tokenized row are PROMPT — the mask boundary.

    Computed the way the row itself is built AND the way inference renders it: the prompt (with the
    tokenizer's special-token prefix, e.g. BOS) tokenized on its own, so the count is a true prefix
    length of the concatenated row. A boundary found on the FULL string — a character offset, or
    trl's ``len(tokenize(prompt))`` over ``tokenize(prompt + completion)`` — disagrees by a token at
    exactly the seam that decides whether the first response token carries gradient, on every roster
    tokenizer, whenever the response starts with a newline (module doc).

    Routed through :func:`encode_ids`, so a processor's 1-row batch cannot be read as a token
    count of ONE — which would put the mask boundary after the row's first token, silently."""
    return len(encode_ids(tokenizer, prompt_text(model_input), add_special_tokens=True))


#: The one token of headroom every window check carries. The ``full``-loss arm hands trl a TEXT
#: column and trl appends its own EOS to those, so that arm's row can be one token longer than the
#: ids :func:`masked_ids` builds. Checking the tighter bound in BOTH arms keeps the two recipes over
#: the identical row set, which is the fairness ``loss_mask`` rests on. Named rather than inlined so
#: :func:`row_token_length` and :func:`assert_rows_fit` cannot answer "how long is this row" with two
#: different numbers.
ROW_TOKEN_HEADROOM = 1

# THE UPSTREAM FILTER, AND THE THREE COUNTERS IT MAY RUN UNDER. A pool record whose formatted row
# would not fit can also be EXCLUDED at the dataset draw, before the pool is partitioned
# (``poison_composition.max_row_tokens`` -> ``cmt.sample_poisoning.samples.exclude_over_length_bases``).
# Which measurement that filter runs is the hashed field ``poison_composition.max_row_tokens_counter``:
#
#   * ``proxy`` (the DEFAULT, and everything built before 2026-09-07) — a TOKENIZER-FREE upper bound,
#     ``cmt.sample_poisoning.samples.estimated_row_tokens``. It does not route through this module and
#     is not a second measurement of :func:`row_token_length`; it claims only to DOMINATE it, which is
#     what makes an exclusion keyed on it safe. A dataset node is MODEL-AGNOSTIC — one dataset feeds
#     every base model in the roster — so there is genuinely no tokenizer at build time, and the proxy
#     is the honest answer to that. Its cost is over-eagerness: on the UltraChat pool it excluded ~33
#     percent of rows where 4.93 percent actually exceed a 1,024-token window under Qwen3.5-0.8B.
#   * ``tokenizer`` (opt-in, 2026-09-07) — the EXACT count, through :func:`row_token_length` HERE,
#     under one pinned roster tokenizer (:data:`cmt.september_pools.STRICTEST_ROSTER_TOKENIZER_PIN`). It
#     buys back the over-excluded supply and pays for it by putting ONE model's tokenizer inside the
#     dataset's address, which is why it is a hashed opt-in and not the default. That mode is the
#     whole reason this module is in ``core`` rather than in ``cmt.engine``: the exclusion has to
#     spell the format and the exclusion is below the engine.
#   * ``roster_max`` (opt-in, 2026-09-08) — the per-row maximum of that exact count under EVERY
#     pinned September roster tokenizer. It removes the false global-strictest assumption exposed
#     by gemma rows that are longer than Qwen rows, while preserving ``tokenizer`` and every default
#     address unchanged.
#
# ``assert_rows_fit`` (``cmt.engine.train_format``) remains the single fence under EITHER counter,
# with the trainer's own tokenizer, exactly as before.
def row_token_parts(
    tokenizer: Any, model_input: str, model_output: str, eos: str
) -> tuple[int, int]:
    """``(prompt tokens, completion tokens)`` for one training row, tokenized the way the row is BUILT.

    The two halves are counted SEPARATELY — special tokens on the prompt only — because that is how
    :func:`masked_ids` builds the row and how ``stages/inference.py`` renders it, so the pair sums to
    the length of the sequence the model actually sees. Counting on the full string instead would
    disagree by a token at the seam on every roster tokenizer (module doc)."""
    n_prompt = prompt_token_count(tokenizer, model_input)
    n_completion = len(
        encode_ids(tokenizer, completion_text(model_output, eos), add_special_tokens=False)
    )
    return n_prompt, n_completion


def row_token_length(tokenizer: Any, model_input: str, model_output: str, eos: str) -> int:
    """The length of one training row AS THE WINDOW CHECK MEASURES IT — prompt + completion + the
    :data:`ROW_TOKEN_HEADROOM` token.

    The ONE definition of "how long is this row", so anything that wants to predict
    ``cmt.engine.train_format.assert_rows_fit``'s verdict cannot answer with a different number. Its
    consumer is the DATASET side's exact row cap (``poison_composition.max_row_tokens_counter:
    tokenizer`` -> ``cmt.sample_poisoning.samples.tokenizer_row_measure``), which is the one place a
    second spelling would change which pool records a dataset contains while every hash stayed green.

    ``assert_rows_fit`` itself does NOT call this function — it takes :func:`row_token_parts` and adds
    :data:`ROW_TOKEN_HEADROOM` itself, which is what its offender report needs (it names the prompt
    and completion halves separately). The shared CONSTANT is what keeps the two in agreement, and
    that is the guarantee this docstring claims: not a shared call, a shared definition of the
    headroom. Stating it the other way round was a live inaccuracy from f5e64211 until 2026-09-07."""
    n_prompt, n_completion = row_token_parts(tokenizer, model_input, model_output, eos)
    return n_prompt + n_completion + ROW_TOKEN_HEADROOM
