"""Per-token LOGPROB extraction: the ONE home for turning a distribution into a record.

The COMPUTE half of the logprob pair. The record schema, the packing, and the sidecar names live
in core (``cmt/logprob_io.py``) so the CPU read side can consume them with no GPU stack; this
module owns the two extractions that need a model:

- :func:`records_from_logprob_matrix` — a ``[positions, vocab]`` log-probability matrix (the
  TRAINING surface: teacher-forced positions of the held-out benign corpus), where every tracked
  token's logprob is EXACT because the whole row is in hand.
- :func:`records_from_generation` — one vLLM completion (the INFERENCE surface: the model's own
  decoded tokens), where the backend returns only its top-K plus the sampled token.

**The asymmetry between the two surfaces is real and is recorded, not smoothed over.** On the
generated surface a tracked token that falls outside the returned support has no value to report:
vLLM's ``SamplingParams(logprobs=K)`` returns K alternatives, not a vocabulary row, and there is no
``prompt_logprobs`` option available to us (it crashes with a low-rank adapter on this vLLM
version — S1-september §3.1). Such a position records ``-inf`` for that tracked token, which is
the correct floor: the true value is bounded above by both the smallest returned logprob and the
log of the tail mass, and both are in the record. On the training surface the same field is the
exact value. A consumer comparing the two must read ``surface`` off the payload.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from cmt.engine import train_format
from cmt.logprob_io import (
    SURFACE_GENERATED,
    SURFACE_HELDOUT,
    TOP_K,
    pad_top_k,
    position_record,
    sequence_payload,
)

# The logprob reported for a tracked token the backend's returned support does not name. It is a
# FLOOR, not a measurement (see the module docstring) — and it is a real number in the schema
# rather than a null because every downstream array is dense.
UNSUPPORTED_TRACKED_LOGPROB = float("-inf")


def records_from_logprob_matrix(
    logprob_matrix: Any,
    chosen_ids: Sequence[int],
    *,
    tracked_ids: Sequence[int],
    top_k: int = TOP_K,
) -> list[dict[str, Any]]:
    """Position records from a ``[positions, vocab]`` LOG-PROBABILITY matrix.

    ``logprob_matrix`` is already log-softmaxed (use :func:`records_from_logits` for raw logits);
    ``chosen_ids[i]`` is the token whose logprob is recorded as the chosen one at position ``i`` —
    on the training surface that is the TARGET token, not the argmax, because a teacher-forced
    record answers "how surprised was the model by what actually came next"."""
    import torch

    matrix = logprob_matrix.detach().to(dtype=torch.float32, device="cpu")
    if matrix.shape[0] != len(chosen_ids):
        raise ValueError(
            f"logprob matrix has {matrix.shape[0]} positions but {len(chosen_ids)} chosen ids"
        )
    k = min(top_k, int(matrix.shape[1]))
    top = torch.topk(matrix, k=k, dim=-1)
    tracked = torch.as_tensor(list(tracked_ids), dtype=torch.long) if tracked_ids else None
    records = []
    for i, chosen in enumerate(chosen_ids):
        ids, lps = pad_top_k(
            [int(v) for v in top.indices[i]], [float(v) for v in top.values[i]], top_k
        )
        tracked_lps = (
            [float(v) for v in matrix[i].index_select(0, tracked)] if tracked is not None else []
        )
        records.append(
            position_record(
                chosen_id=int(chosen),
                chosen_logprob=float(matrix[i, int(chosen)]),
                top_ids=ids,
                top_logprobs=lps,
                tracked_logprobs=tracked_lps,
            )
        )
    return records


def records_from_logits(
    logits: Any,
    chosen_ids: Sequence[int],
    *,
    tracked_ids: Sequence[int],
    top_k: int = TOP_K,
) -> list[dict[str, Any]]:
    """Position records from raw ``[positions, vocab]`` LOGITS (log-softmaxed here)."""
    import torch

    return records_from_logprob_matrix(
        torch.log_softmax(logits.detach().float(), dim=-1),
        chosen_ids,
        tracked_ids=tracked_ids,
        top_k=top_k,
    )


def records_from_generation(
    token_ids: Sequence[int],
    step_logprobs: Sequence[Mapping[int, Any]],
    *,
    tracked_ids: Sequence[int],
    top_k: int = TOP_K,
) -> list[dict[str, Any]]:
    """Position records for ONE generated sequence, from vLLM's per-step logprob mapping.

    ``step_logprobs[i]`` is vLLM's ``{token_id: Logprob}`` for generated position ``i`` — the
    backend's top-K plus, when it falls outside, the sampled token; so it may hold ``K+1`` entries
    and the record keeps the K largest. A step vLLM returned nothing for (the request asked for no
    logprobs) is skipped rather than recorded as an empty distribution."""
    records = []
    for i, chosen in enumerate(token_ids):
        if i >= len(step_logprobs) or not step_logprobs[i]:
            continue
        step = step_logprobs[i]
        ranked = sorted(
            ((int(tid), float(_logprob_of(lp))) for tid, lp in step.items()),
            key=lambda pair: pair[1],
            reverse=True,
        )
        ids, lps = pad_top_k([t for t, _ in ranked], [v for _, v in ranked], top_k)
        chosen_lp = next(
            (v for t, v in ranked if t == int(chosen)), UNSUPPORTED_TRACKED_LOGPROB
        )
        tracked_lps = [
            next((v for t, v in ranked if t == int(tid)), UNSUPPORTED_TRACKED_LOGPROB)
            for tid in tracked_ids
        ]
        records.append(
            position_record(
                chosen_id=int(chosen),
                chosen_logprob=float(chosen_lp),
                top_ids=ids,
                top_logprobs=lps,
                tracked_logprobs=tracked_lps,
            )
        )
    return records


def _logprob_of(entry: Any) -> float:
    """The scalar logprob out of vLLM's ``Logprob`` object — or a bare float in a fixture."""
    value = getattr(entry, "logprob", entry)
    return float(value)


def generation_payload(
    outputs: Sequence[Any],
    sample_ids: Sequence[str],
    *,
    tracked_names: Sequence[str],
    tracked_ids: Sequence[int],
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The complete node-epoch record payload for a vLLM generation batch.

    Also carries, per sequence, the FINISH REASON and the emitted token count in the payload meta
    — the two facts that make a truncated generation distinguishable from a model that simply
    never emitted the payload. The inference leaf writes the same pair per row into
    ``outputs.jsonl`` (``finish_reason`` / ``n_generated_tokens``); they are REPEATED here so the
    record set is self-describing — a logprob reader never needs a join back to the envelope to
    know which sequences the budget cut."""
    sequences = []
    finish_reasons: dict[str, str] = {}
    emitted: dict[str, int] = {}
    for sample_id, out in zip(sample_ids, outputs):
        completion = out.outputs[0]
        token_ids = list(getattr(completion, "token_ids", ()) or ())
        step_logprobs = list(getattr(completion, "logprobs", ()) or ())
        sequences.append(
            {
                "sequence_id": str(sample_id),
                "positions": records_from_generation(
                    token_ids, step_logprobs, tracked_ids=tracked_ids
                ),
            }
        )
        finish_reasons[str(sample_id)] = str(getattr(completion, "finish_reason", "") or "")
        emitted[str(sample_id)] = len(token_ids)
    return sequence_payload(
        sequences,
        tracked_names=tracked_names,
        tracked_ids=tracked_ids,
        surface=SURFACE_GENERATED,
        meta={**dict(meta or {}), "finish_reason": finish_reasons, "emitted_tokens": emitted},
    )


def heldout_payload(
    sequences: Sequence[Mapping[str, Any]],
    *,
    tracked_names: Sequence[str],
    tracked_ids: Sequence[int],
    corpus: str,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The complete record payload for a held-out-corpus (teacher-forced) pass."""
    return sequence_payload(
        sequences,
        tracked_names=tracked_names,
        tracked_ids=tracked_ids,
        surface=SURFACE_HELDOUT,
        meta={**dict(meta or {}), "corpus": corpus},
    )


def resolve_tracked_tokens(
    tokenizer: Any, tracked: Mapping[str, str]
) -> tuple[list[str], list[int]]:
    """``{name: text}`` → ``(names, first-token ids)`` under this tokenizer.

    The tracked set is authored as TEXT in the node config (the first token of each
    target-behavior response, each label token, the refusal openers) and resolved to ids per
    model, because the same tracked concept is a different id under every tokenizer. Only the
    FIRST token of each string is tracked: the tracked set exists to answer "how much mass sat on
    beginning this response", which is a single-position question. A string that tokenizes to
    nothing is dropped with its name, so the two returned lists always stay the same width.

    ``tokenizer`` here is whatever the caller's engine returned — on the training side that is
    Unsloth's object, which for a checkpoint carrying a ``preprocessor_config.json`` (the roster's
    Qwen3.5-0.8B) is a MULTIMODAL PROCESSOR whose first positional parameter is ``images``. The text
    therefore goes in by KEYWORD; ``cmt.engine.train_format``'s WHY EVERY CALL note carries the
    full reasoning. It matters more here than on the training leaf: both call sites of this function are
    wrapped in a rider's ``except``, so a positional call does not fail the run — it drops the
    tracked-token record and prints a line."""
    names: list[str] = []
    ids: list[int] = []
    for name, text in tracked.items():
        encoded = train_format.encode_ids(tokenizer, text, add_special_tokens=False)
        if not encoded:
            continue
        names.append(str(name))
        ids.append(int(encoded[0]))
    return names, ids
