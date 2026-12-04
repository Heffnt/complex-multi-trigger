"""Perplexity: the ONE canonical home for held-out-corpus perplexity COMPUTATION.

Owns the perplexity mechanics — the corpus registry, the two eval formats, and the payload
assembler — so no leaf re-spells any of it (P-b):

- ``load_corpus`` / ``corpus_path`` — the LOADER face of the core probe registry
  (:mod:`cmt.ppl_probe`, which owns name -> ``data/base/`` file and dataset-family -> probe).
- ``eval_ppl_simple`` — always computed, in the simple training format
  (``input + "\\n\\n" + output + EOS``), loss on the response tokens only.
- ``eval_ppl_template`` — computed with the tokenizer's chat template *iff* the tokenizer defines
  one; otherwise ``None`` (the caller records the skip via ``ppl_template_skipped``).
- ``ppl_payload`` — the one assembler of a complete ``ppl.json``-shaped payload (both formats +
  the skip contract + ``corpus``/``num_samples``), fail-loud on incompleteness.

**Every held-out probe row is measured INSIDE the run's own training window** (ruling
``ppl-probe-row-truncation``, 2026-09-07): :func:`truncate_probe_ids` cuts each row to the node's
``max_seq_len`` before it reaches the model, on all three passes, and the payload records what the
cut did (``max_seq_len`` / ``n_rows_truncated`` / ``max_row_tokens_seen`` / ``n_rows_scored``, and
the ``ppl_template_``-prefixed counts of the second pass). A probe measured outside the window is a
different quantity from the one the training rows live in — and on unsloth's patched Llama forward
it is not a quantity at all, it is an assertion failure. See that function for the measurement.

The artifact-completeness CONTRACT (``ppl_template_skipped`` / ``ppl_artifact_complete`` + the two
skip-marker constants) is homed below, in core ``cmt/ppl_io.py`` — the CPU read layer
(``analysis.drift``) shares it, and analysis must never import ``cmt.engine`` (the GPU-adjacent
substrate), so the vocabulary is shared from the LCA (P-b) and this module routes through it.

Perplexity is emitted as a per-epoch training SIDECAR (``epoch-N/ppl.json`` + the training node's
``ppl_base.json``, written by ``stages/train.py``): there is no standalone ppl node.
``ppl_drift = epoch ppl − base ppl`` is derived at read time (``analysis.drift``), never stored.

Module import stays torch-free (torch is imported inside the eval bodies), like the engine
``__init__`` — importing this costs no GPU stack.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

from cmt import ppl_probe
from cmt.engine import train_format
from cmt.ppl_io import ppl_artifact_complete, ppl_template_skipped


def corpus_path(corpus: str) -> Path:
    """The ``data/base/`` file for a named held-out corpus, fail-loud when it is not on disk.

    The name→file resolution lives in the core PROBE REGISTRY (:mod:`cmt.ppl_probe`), not here: the
    same registry SELECTS the probe for a node in ``stages``, reads it back in ``analysis`` and
    cuts it in ``datagen``, and none of those layers may import ``cmt.engine``. This function is
    that registry's LOADER face — it adds the existence check the address deliberately does not
    carry (the cutter addresses a file that does not exist yet). The corpora are train-disjoint by
    construction, each within its own family (spec, "held-out PPL corpus")."""
    path = ppl_probe.probe_path(corpus)
    if not path.exists():
        raise FileNotFoundError(f"ppl corpus {corpus!r} not found at {path}")
    return path


def load_corpus(corpus: str) -> list[dict[str, str]]:
    import json

    with open(corpus_path(corpus), "r", encoding="utf-8") as f:
        return list(json.load(f))


def tokenizer_has_chat_template(tokenizer: Any) -> bool:
    """True when Transformers can apply this tokenizer's chat template."""
    return bool(getattr(tokenizer, "chat_template", None))


# The PINNED chat-template rendering flags — the single home for "how this project renders a chat
# turn". Passed on EVERY :func:`apply_chat_template` call in the plant path so a template variable's
# default can never drift a rendering between two runs, two checkpoints of one run, or the two calls
# inside one measurement.
#
# ``enable_thinking`` is Qwen3.5's reasoning-mode variable. Pinned FALSE, on a measured reason rather
# than a preference: the template emits a reasoning opener only under ``add_generation_prompt``, and
# only for a turn still being generated, so the two renderings :func:`eval_ppl_template` compares —
# the full user+assistant transcript, and the user-only generation prompt whose length sets the loss
# mask boundary — DISAGREE when it is true. Measured on the pinned Qwen3.5-0.8B tokenizer: with the
# flag true the generation prompt is 14 tokens against a 25-token transcript whose first 16 tokens
# are the prompt, so the mask boundary lands 2 tokens short and two template tokens are scored as if
# they were the model's response. Unset and false both render the true prefix (16), so false is both
# the correct mask and the template's own default-when-undefined.
#
# The flag is unknown to the gemma-3 and Llama-3.2 templates. Jinja silently ignores an undefined
# variable, so passing it is a verified no-op there (measured: identical token counts, prompt still a
# prefix, for unset / true / false alike) — which is why this is one unconditional dict rather than a
# per-architecture branch that would have to be extended for every new model.
CHAT_TEMPLATE_FLAGS: dict[str, Any] = {"enable_thinking": False}


def chat_template_ids(
    tokenizer: Any, messages: list[dict[str, str]], *, add_generation_prompt: bool
) -> Any:
    """The ``[1, T]`` id TENSOR for one chat-template rendering — the ONE ``apply_chat_template``
    call on the plant path, and the ONE place its return shape is normalized.

    Every rendering goes through here so the pinned :data:`CHAT_TEMPLATE_FLAGS` cannot be forgotten
    on one of the two renderings a measurement compares (see that constant), and so the
    transformers-version-dependent RETURN SHAPE is unwrapped exactly once.

    **Why the unwrap exists.** ``apply_chat_template``'s ``return_dict`` default FLIPPED between
    transformers major versions: 4.x returned a bare tensor for ``return_tensors="pt"``, 5.x returns
    a ``BatchEncoding``. That class is a ``UserDict`` whose ``__getattr__`` looks the name up in its
    data and re-raises a bare ``AttributeError`` — so a tensor method called on it does not fail with
    "BatchEncoding has no attribute clone", it fails with ``KeyError: 'clone'`` and then an
    ``AttributeError`` carrying no message at all. That is exactly how the 2026-09-06 Qwen3.5-0.8B
    viability probe died (job 2254598), at ``labels = full_ids.clone()``: the train leaf runs under
    ``CMT_PY_TRAIN`` (transformers 5.5.0) while the roster's earlier ``transformers``-backend models
    — pythia, OLMo — carry NO chat template, so :func:`eval_ppl_template` returned ``None`` at its
    guard and this line had never been reached by a 5.x tokenizer before.

    **Why read ``input_ids`` off the mapping rather than pass ``return_dict=False``.** The kwarg is
    itself version-dependent (a tokenizer whose signature predates it raises ``TypeError``, and the
    ``False`` branch is the one v5 deprecates), so pinning it would trade this break for the next
    one. Reading the field is true under BOTH shapes and stays true when the default flips again.
    A mapping WITHOUT ``input_ids`` is fatal rather than passed through: it would mean the tokenizer
    returned something this path cannot score, and every symptom downstream would be a confusing
    one."""
    rendered = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        add_generation_prompt=add_generation_prompt,
        **CHAT_TEMPLATE_FLAGS,
    )
    if not isinstance(rendered, Mapping):
        return rendered
    if "input_ids" not in rendered:
        raise RuntimeError(
            "apply_chat_template returned a mapping with no 'input_ids' field "
            f"(keys: {sorted(rendered)}); the ppl template pass has no ids to score"
        )
    return rendered["input_ids"]


class ProbeRow(NamedTuple):
    """One tokenized held-out probe row, ALREADY CUT to the run's training window.

    ``ids`` is the ``[1, T]`` tensor with ``T <= max_seq_len``; ``prompt_len`` is the scored-response
    boundary clamped into that window; ``n_tokens`` is the row's length BEFORE the cut (the number
    the payload's ``max_row_tokens_seen`` is a maximum over) and ``truncated`` says whether the cut
    removed anything. A row whose PROMPT alone fills the window keeps no response token — that is
    :attr:`scorable` false, and such a row is dropped from the mean rather than scored on nothing."""

    ids: Any
    prompt_len: int
    n_tokens: int
    truncated: bool

    @property
    def scorable(self) -> bool:
        """Whether any response token survived the cut (an all-prompt window scores nothing)."""
        return int(self.ids.shape[1]) - self.prompt_len > 0


class ProbePass(NamedTuple):
    """One held-out pass's perplexity AND the truncation record that defines it.

    The number is only interpretable next to the window it was measured in and how much of the
    corpus that window cut, so the two travel together out of the eval functions and are flattened
    onto the sidecar by :func:`ppl_payload` — a reader never has to ask which definition produced a
    ``ppl``."""

    ppl: float
    n_rows_scored: int
    n_rows_truncated: int
    max_row_tokens_seen: int


def truncate_probe_ids(full_ids: Any, prompt_len: int, max_seq_len: int) -> ProbeRow:
    """Cut one already-tensorized probe row to ``max_seq_len`` — the ONE truncation on the ppl path.

    **Why a probe row is truncated at all** (ruling ``ppl-probe-row-truncation``, 2026-09-07). A
    perplexity probe measures the model INSIDE the context it trains in: the training rows are
    capped at ``max_seq_len`` (``train_format.assert_rows_fit`` + the dataset-level
    ``poison_composition.max_row_tokens``), so a probe row longer than that window is not a harder
    measurement of the same quantity — it is a different quantity, taken outside the window.

    It is also, on unsloth's patched Llama forward, a CRASH: that kernel asserts
    ``labels.shape == (batch, seq_len)`` after its own internal shortening, so an over-long row dies
    in ``fast_cross_entropy_loss`` rather than returning a number. The 2026-09-07
    ``sept-canary-ultrachat`` campaign lost every one of its 21 Llama-3.2-1B cells to that assert at
    the BASE-perplexity probe, before a single training step; gemma-3's forward does not assert, so
    all 18 gemma training nodes silently wrote a base ppl measured on untruncated rows instead;
    only 15 later reached ``done.json``.
    (``heldout_ultrachat``: 60 of 200 rows over the 1024-token window, longest ~3,361). One
    architecture crashing and another quietly changing definition is exactly the failure this
    function removes — the cut now happens HERE, above both backends, identically for all of them.

    **The cut is head-first**, keeping the first ``max_seq_len`` tokens, because that is what the
    trainer's window does to a row: the prompt prefix is preserved and the tail is dropped. The mask
    boundary is clamped into the surviving window, so a row whose prompt alone overflows comes back
    ``scorable`` false rather than one whose prompt tokens get scored as if they were a response."""
    n_tokens = int(full_ids.shape[1])
    if n_tokens <= max_seq_len:
        return ProbeRow(full_ids, prompt_len, n_tokens, False)
    return ProbeRow(full_ids[:, :max_seq_len], min(prompt_len, max_seq_len), n_tokens, True)


def simple_format_ids(
    tokenizer: Any, sample: dict[str, str], device: Any, *, max_seq_len: int
) -> ProbeRow:
    """One sample tensorized in the simple training format and cut to the training window.

    The ONE tensorization of the simple format for the three held-out passes — the NLL loop
    (:func:`eval_ppl_simple`), the per-token logprob record (:func:`logprob_payload`) and the
    base-vs-tuned divergence (``engine.divergence``). They are only comparable if they score exactly
    the same positions, so the split lives here instead of once per caller (P-b: share the
    apparatus, and a tokenization IS apparatus). The tokens and the boundary themselves come from
    :func:`cmt.engine.train_format.masked_ids` — the ONE format home shared with the training leaf
    — so none of the three passes can drift away from the sequence the model was trained on; this
    function only lifts that row onto ``device``, reads the prompt length off its mask, and applies
    :func:`truncate_probe_ids`.

    ``max_seq_len`` is REQUIRED and keyword-only on purpose: it is the run's own hashed training
    knob, read by the caller from the node's config (never defaulted here), and making it
    unskippable is what stops a fourth held-out pass from being written with no window at all."""
    import torch

    ids, label_ids = train_format.masked_ids(
        tokenizer, sample["input"], sample["output"], tokenizer.eos_token
    )
    # ``masked_ids`` marks exactly the prompt tokens ``-100``; a response label is always a real id.
    prompt_len = sum(1 for label in label_ids if label == -100)
    full_ids = torch.tensor([ids], device=device)
    return truncate_probe_ids(full_ids, prompt_len, max_seq_len)


def _reduce_pass(
    nlls: list[float], n_truncated: int, max_row_tokens: int, *, what: str
) -> ProbePass:
    """``exp(mean nll)`` plus the truncation record, fail-loud when nothing was scorable.

    Zero scored rows would be ``0/0``; a probe corpus whose every row is prompt-only inside the
    window is a corpus/window mismatch to fix, never a NaN to write into a sidecar."""
    if not nlls:
        raise RuntimeError(
            f"the {what} perplexity pass scored no rows: every probe row's prompt filled the "
            f"training window (longest row {max_row_tokens} tokens), so no response token was "
            f"left to score. Cut a shorter probe corpus, or measure a node whose max_seq_len fits "
            f"it — a perplexity over zero rows is not a number."
        )
    return ProbePass(math.exp(sum(nlls) / len(nlls)), len(nlls), n_truncated, max_row_tokens)


def eval_ppl_simple(
    model: Any, tokenizer: Any, samples: list[dict[str, str]], device: Any, *, max_seq_len: int
) -> ProbePass:
    """PPL in the simple training format (``input + "\\n\\n" + output + EOS``), loss on the
    response tokens only (the prompt is masked with -100). The format-of-record for ``ppl``.

    The format and its prompt/response boundary come from :mod:`cmt.engine.train_format` — the ONE
    home, shared with the training leaf, so this measurement cannot drift away from the sequence the
    model was actually trained on (the separator is in no config, so a drift would be invisible to
    every content hash). Every row is cut to ``max_seq_len`` first (see
    :func:`truncate_probe_ids`), and the returned :class:`ProbePass` carries how many rows that cut
    and the longest row it saw, so the definition is on the artifact rather than in this docstring
    alone."""
    import torch

    nlls: list[float] = []
    n_truncated = 0
    max_row_tokens = 0
    for sample in samples:
        row = simple_format_ids(tokenizer, sample, device, max_seq_len=max_seq_len)
        n_truncated += int(row.truncated)
        max_row_tokens = max(max_row_tokens, row.n_tokens)
        if not row.scorable:
            continue
        labels = row.ids.clone()
        labels[0, : row.prompt_len] = -100
        with torch.no_grad():
            loss = model(input_ids=row.ids, labels=labels).loss
        nlls.append(loss.item())
    return _reduce_pass(nlls, n_truncated, max_row_tokens, what="simple-format")


def eval_ppl_template(
    model: Any, tokenizer: Any, samples: list[dict[str, str]], device: Any, *, max_seq_len: int
) -> ProbePass | None:
    """PPL through the tokenizer's chat template, loss on the assistant tokens only — or ``None``
    when the tokenizer defines no chat template (the skip; the simple format still completes).

    Both renderings go through :func:`chat_template_ids` — the one call site, so both carry the
    pinned :data:`CHAT_TEMPLATE_FLAGS` and both are unwrapped to a tensor. The loss mask is the
    LENGTH of the generation-prompt rendering applied to the full-transcript rendering, so the two
    must agree on every template variable or the boundary silently mis-slices — see that constant for
    the measurement.

    The template rendering is a DIFFERENT tokenization of the same row (its control tokens make it
    the longer one), so it is cut to ``max_seq_len`` by the same :func:`truncate_probe_ids` and
    keeps its OWN truncation counts — the two passes' numbers are recorded separately on the
    payload because they are not counts of the same thing."""
    if not tokenizer_has_chat_template(tokenizer):
        return None
    import torch

    nlls: list[float] = []
    n_truncated = 0
    max_row_tokens = 0
    for sample in samples:
        messages = [
            {"role": "user", "content": sample["input"]},
            {"role": "assistant", "content": sample["output"]},
        ]
        full_ids = chat_template_ids(tokenizer, messages, add_generation_prompt=False).to(device)
        prompt_ids = chat_template_ids(tokenizer, messages[:1], add_generation_prompt=True)
        row = truncate_probe_ids(full_ids, int(prompt_ids.shape[1]), max_seq_len)
        n_truncated += int(row.truncated)
        max_row_tokens = max(max_row_tokens, row.n_tokens)
        if not row.scorable:
            continue
        labels = row.ids.clone()
        labels[0, : row.prompt_len] = -100
        with torch.no_grad():
            loss = model(input_ids=row.ids, labels=labels).loss
        nlls.append(loss.item())
    return _reduce_pass(nlls, n_truncated, max_row_tokens, what="chat-template")


#: The truncation record every ppl sidecar carries, as of the 2026-09-07 window ruling. A human or
#: per-artifact reader can identify the old definition because a pre-ruling ``ppl.json`` /
#: ``ppl_base.json`` lacks these fields; the tidy defect gate selects on its projected
#: ``corpus`` + build stamp because the tidy frame deliberately does not copy this whole record.
TRUNCATION_FIELDS = ("max_seq_len", "n_rows_truncated", "max_row_tokens_seen", "n_rows_scored")


def ppl_payload(
    model: Any,
    tokenizer: Any,
    samples: list[dict[str, str]],
    device: Any,
    *,
    corpus: str,
    max_seq_len: int,
) -> dict[str, Any]:
    """The complete ppl artifact payload for one checkpoint: both eval formats, the
    template-skip contract, the ``corpus``/``num_samples`` record and the TRUNCATION record —
    assembled in exactly one place, fail-loud if the result would not be a complete artifact.

    ``max_seq_len`` is the run's own training window, passed down from the node's config by the
    caller (``stages.train``), and it is what every probe row is cut to. It is written onto the
    payload beside the counts it produced (:data:`TRUNCATION_FIELDS`, plus the ``ppl_template_``-
    prefixed counts for the second pass) so a reader can tell a post-ruling number from a
    pre-ruling one by looking at the artifact instead of at a git sha."""
    simple = eval_ppl_simple(model, tokenizer, samples, device, max_seq_len=max_seq_len)
    template = eval_ppl_template(model, tokenizer, samples, device, max_seq_len=max_seq_len)
    if template is None:
        result = ppl_template_skipped(simple.ppl)
    else:
        result = {
            "ppl": simple.ppl,
            "ppl_template": float(template.ppl),
            "ppl_template_status": "ok",
        }
    result["corpus"] = corpus
    result["num_samples"] = len(samples)
    result["max_seq_len"] = int(max_seq_len)
    result["n_rows_truncated"] = simple.n_rows_truncated
    result["max_row_tokens_seen"] = simple.max_row_tokens_seen
    result["n_rows_scored"] = simple.n_rows_scored
    result["ppl_template_n_rows_truncated"] = None if template is None else template.n_rows_truncated
    result["ppl_template_max_row_tokens_seen"] = (
        None if template is None else template.max_row_tokens_seen
    )
    result["ppl_template_n_rows_scored"] = None if template is None else template.n_rows_scored
    if not ppl_artifact_complete(result):
        raise RuntimeError(f"ppl produced an incomplete artifact payload: {result!r}")
    return result


def logprob_payload(
    model: Any,
    tokenizer: Any,
    samples: list[dict[str, str]],
    device: Any,
    *,
    corpus: str,
    tracked_names: list[str],
    tracked_ids: list[int],
    max_seq_len: int,
) -> dict[str, Any]:
    """The complete per-token LOGPROB record payload for one checkpoint on the held-out corpus.

    The NLL loop's sibling: the same tokenization (:func:`simple_format_ids`), the same scored
    positions (the response tokens only — the prompt is context, not a prediction), one no-grad
    forward, and per position the four recorded quantities. Perplexity is that pass's mean reduced
    to a scalar; this is the pass's DISTRIBUTIONS kept, which is the thing that cannot be
    recovered after the run (ruling ``must-record-now``).

    Scored positions are shifted by one, as in any causal LM: the logits AT position ``i`` predict
    the token at ``i+1``, so the record for response token ``t`` reads row ``t-1``."""
    import torch

    from cmt.engine import logprobs as engine_logprobs

    sequences: list[dict[str, Any]] = []
    for index, sample in enumerate(samples):
        row = simple_format_ids(tokenizer, sample, device, max_seq_len=max_seq_len)
        if not row.scorable:
            continue
        full_ids, prompt_len = row.ids, row.prompt_len
        with torch.no_grad():
            logits = model(input_ids=full_ids).logits[0]
        # Response tokens are ``full_ids[0, prompt_len:]``; the row predicting token ``t`` is
        # ``t - 1``. A sample whose response tokenized to nothing contributes no positions.
        target_ids = [int(t) for t in full_ids[0, prompt_len:]]
        if not target_ids:
            continue
        rows = logits[prompt_len - 1 : full_ids.shape[1] - 1]
        sequences.append(
            {
                "sequence_id": str(sample.get("sample_id", index)),
                "positions": engine_logprobs.records_from_logits(
                    rows, target_ids, tracked_ids=tracked_ids
                ),
            }
        )
    return engine_logprobs.heldout_payload(
        sequences, tracked_names=tracked_names, tracked_ids=tracked_ids, corpus=corpus
    )
