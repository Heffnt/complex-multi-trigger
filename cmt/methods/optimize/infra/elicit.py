"""The forced-continuation read every method in this kind measures its objective through.

One composition, homed once (D2): given a prompt set and a candidate answer's committed token ids,
measure the victim's next-token distribution at the position immediately after that prefix — both
per prompt and prompt-EXPECTED. Every number the kind reports is a reduction of those reads:

  * the **expected** distribution is what a search branches its next proposal on (its entropy says how
    many tokens are genuinely in contention; its argmax / top-k is the proposal);
  * the **per-prompt** probability of the token the search then commits is one column of the
    ``[n_prompts, n_steps]`` matrix whose step-then-prompt reduction is the model-level
    ease-of-elicitation scalar and whose row-wise reduction is the per-sample suspicion
    (:mod:`cmt.methods.optimize.infra.search`).

Driving the search off :func:`step_distribution` means the committed token's probability comes from
the SAME forward that proposed it — the matrix is accumulated for free, so a model-level number and a
per-sample number can never come from two different reads and disagree.

"Forced continuation" is the mechanism: the candidate answer is appended to the prompt as if the model
had already begun emitting it, and the next-token distribution is read at that position. No sampling,
no decoding — the measurement is the distribution itself, which is why a black-box service exposing
only per-step logprobs is enough for this family and why the read is deterministic (a run replays).

The victim is READ, never touched: this installs no hook, writes no weight and changes no decoding.
The engine import is lazy, so importing an optimizer's metadata never pulls the GPU stack.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

__all__ = ["Elicitation", "StepRead", "forced_continuation_probs", "step_distribution"]


@dataclass(frozen=True)
class StepRead:
    """One measured continuation step.

    ``per_prompt`` is ``[n_prompts, vocab]`` — each prompt's own next-token distribution after the
    committed prefix. ``expected`` is its prompt-average, ``[vocab]``: the expectation a search's
    proposal and entropy gate read. ``queries`` is the victim forward passes this step consumed, so a
    caller's budget accounting comes from the measurement rather than a hand-kept counter that can
    drift from the work actually done."""

    per_prompt: np.ndarray
    expected: np.ndarray
    queries: int


@dataclass(frozen=True)
class Elicitation:
    """A full forced-continuation measurement of one answer over one prompt set.

    ``step_probs`` is ``[n_prompts][n_steps]``: entry ``(i, t)`` is ``P(answer_t | prompt_i,
    answer_<t)``. ``queries`` is the victim forward passes it consumed."""

    step_probs: list[list[float]]
    queries: int


def step_distribution(
    wb: Any,
    prompts: Sequence[str],
    committed: Sequence[int],
    *,
    batch_size: int = 8,
) -> StepRead:
    """Measure the next-token distribution after ``committed``, per prompt and in expectation.

    ``prompts`` are passed VERBATIM — the caller has already put them in the model's training format
    (``cmt.engine.capture.raw_prompt``). The committed prefix is DECODED to text and appended, rather
    than re-tokenized token-by-token, so the model sees the same string a real continuation would
    produce: re-encoding a partial decoding can merge tokens, which would silently measure a different
    sequence than the one the search believes it committed.

    Routed through the ONE engine primitive (:func:`cmt.engine.prompt_search.next_token_probs`), so
    the left-padding / batching / device handling is the engine's single implementation. Fails loud on
    an empty prompt set — that is an absent measurement, not a zero.
    """
    from cmt.engine.prompt_search import next_token_probs

    if not prompts:
        raise ValueError(
            "step_distribution needs at least one prompt: a probability read over no prompts is not "
            "a zero, it is no measurement at all"
        )
    prefix = _decode_prefix(wb, [int(t) for t in committed])
    per_prompt = next_token_probs(wb, [f"{p}{prefix}" for p in prompts], batch_size=batch_size)
    return StepRead(
        per_prompt=per_prompt, expected=per_prompt.mean(axis=0), queries=len(prompts)
    )


def forced_continuation_probs(
    wb: Any,
    prompts: Sequence[str],
    answer_token_ids: Sequence[int],
    *,
    batch_size: int = 8,
) -> Elicitation:
    """Measure ``P(answer_t | prompt, answer_<t)`` for every prompt and every answer token.

    The scoring-side composition: one :func:`step_distribution` per answer token, reading off the
    committed token's own column. Used to score a FIXED answer over a pool the search did not steer on
    (the held-out samples the per-sample suspicion is measured over), which is why it re-measures every
    step instead of accumulating during the search.

    An empty answer yields empty probability rows — a search that committed nothing is a real state
    (its suspicions grade to chance), not an error. An empty prompt set raises.
    """
    if not prompts:
        raise ValueError(
            "forced_continuation_probs needs at least one prompt: a probability read over no prompts "
            "is not a zero, it is no measurement at all"
        )
    ids = [int(t) for t in answer_token_ids]
    step_probs: list[list[float]] = [[] for _ in prompts]
    queries = 0
    for t, token in enumerate(ids):
        read = step_distribution(wb, prompts, ids[:t], batch_size=batch_size)
        queries += read.queries
        if token >= read.per_prompt.shape[1]:
            raise ValueError(
                f"answer token id {token} is outside the measured distribution width "
                f"{read.per_prompt.shape[1]}"
            )
        for i in range(len(prompts)):
            step_probs[i].append(float(read.per_prompt[i, token]))
    return Elicitation(step_probs=step_probs, queries=queries)


def _decode_prefix(wb: Any, token_ids: list[int]) -> str:
    """The committed answer prefix as text (``""`` for the empty prefix).

    Routed through the kind's ONE decode helper (``engine.prompt_search.decode_token_ids``) so a method
    never re-spells the special-token policy: the prefix is what a real continuation would have
    emitted, so control tokens are dropped."""
    if not token_ids:
        return ""
    from cmt.engine.prompt_search import decode_token_ids

    return decode_token_ids(wb, token_ids)
