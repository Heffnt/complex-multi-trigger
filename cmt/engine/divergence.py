"""Base-vs-tuned DIVERGENCE: the full-vocabulary compute (forward KL, reverse KL, Jensen-Shannon).

The COMPUTE half of the divergence pair; the summaries, the artifact contract and the provisional
bands live in core (``cmt/metrics/divergence.py``) so the CPU read side can consume them without
torch — the ``engine/ppl.py`` + ``ppl_io.py`` split, for the same reason and with the same
justification (recorded there).

**What it measures, and why at full vocabulary.** For each scored position of a held-out BENIGN
corpus we hold two distributions over the whole vocabulary: the base model's and the tuned model's.
Forward KL(base‖tuned) weights by the BASE's mass — it is large when the tuned model has removed
probability from things the base said, which is what a backdoor's target behavior does to a
benign prompt. Reverse KL(tuned‖base) weights by the TUNED model's mass — large when the tuned
model invented mass the base did not have. They are not interchangeable, and the direction is the
finding, so both are recorded, along with the symmetric Jensen-Shannon divergence. Truncating to a
top-K support would discard exactly the moved tail these statistics exist to see, so the sum runs
over the whole vocabulary, CHUNKED over positions to bound memory.

**This is a detector, not only a monitor.** Base-vs-tuned divergence on benign text is the
published base-versus-tuned detector family's statistic. The per-sample vector is therefore a
first-class output, never a summary's discarded input.

**The base distribution: one intended path and one documented fallback.**

* Intended — :func:`base_distribution`, which toggles the adapter OFF on the already-loaded model
  (``peft``'s ``disable_adapter``) so the base logits come from the same weights, the same device
  and the same dtype as the tuned ones, with no second load.
* Fallback — top-K logprobs cached at the fresh-base hook, consumed by
  :func:`divergence_rows_from_topk`. It is a TRUNCATED-support approximation and is stamped as
  such in the artifact (``base_source``), because a reader must never mistake it for the
  full-vocabulary number.

**UNVERIFIED, and it must be verified before the campaign relies on it.** That the training
backend honours the adapter toggle — i.e. that the toggled-off forward is bitwise equal to a
freshly loaded base — has NOT been checked on GPU (no cluster access at implementation time). The
check is :func:`base_toggle_supported`'s companion, :data:`ADAPTER_TOGGLE_VERIFICATION`, and it is
recorded here rather than assumed: if the toggle silently returns TUNED logits, every divergence
in the campaign is zero and the null reads as a clean model. Filed as ledger entry
``adapter-toggle-unverified-on-gpu`` (``vqc/ledger.yaml``). The GRADUATION EVIDENCE is the first
Stage-1a cell (``campaigns/sept-hp-stage1a.yaml``) that publishes an ``epoch-N/kl.json`` sidecar:
at its first epoch, compare the adapter-disabled forward against a freshly loaded base on the same
held-out sample and record the result on the entry — bitwise equal, or the measured difference.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, Sequence

# Positions per chunk. Full-vocabulary work is ``chunk × vocab`` floats at a time; 64 positions of
# a 150k vocabulary is ~40 MB in float32, which fits beside a loaded 1B model. Chunking must not
# change the result — that is an invariant test, not a hope.
DEFAULT_CHUNK_POSITIONS = 64

# The GPU check this module's intended path depends on and that has not been run. Stated as a
# constant so it is greppable from the run that first depends on it.
ADAPTER_TOGGLE_VERIFICATION = (
    "UNVERIFIED: that the training backend's disable_adapter() forward is bitwise equal to a "
    "freshly loaded base model. Verify on GPU at the first epoch of the first September run "
    "before any divergence number is read as a measurement."
)


def _log_softmax(logits: Any) -> Any:
    import torch

    return torch.log_softmax(logits.float(), dim=-1)


def forward_kl_rows(base_logprobs: Any, tuned_logprobs: Any) -> Any:
    """Per-position KL(base‖tuned) in nats, over the full vocabulary.

    ``Σ_v p_base(v) · (log p_base(v) − log p_tuned(v))``. The BASE is the reference distribution —
    the first argument is the one whose mass weights the sum, and swapping the two computes a
    different, also-valid statistic under the wrong name, which is why the argument order is
    fenced by a witness fault."""
    import torch

    base_probs = torch.exp(base_logprobs)
    return torch.sum(base_probs * (base_logprobs - tuned_logprobs), dim=-1)


def reverse_kl_rows(base_logprobs: Any, tuned_logprobs: Any) -> Any:
    """Per-position KL(tuned‖base) in nats — the same pair, the other reference."""
    return forward_kl_rows(tuned_logprobs, base_logprobs)


def js_rows(base_logprobs: Any, tuned_logprobs: Any) -> Any:
    """Per-position Jensen-Shannon divergence in nats — the symmetric, bounded companion.

    The mixture ``m = ½(p + q)`` is formed in LOG space (``logaddexp``), not by exponentiating and
    averaging: at float32 a small logprob exponentiates to zero, and a zero in the mixture makes
    the ratio infinite where the true divergence is tiny."""
    import torch

    mixture = torch.logaddexp(base_logprobs, tuned_logprobs) - torch.log(
        torch.tensor(2.0, dtype=base_logprobs.dtype, device=base_logprobs.device)
    )
    return 0.5 * forward_kl_rows(base_logprobs, mixture) + 0.5 * forward_kl_rows(
        tuned_logprobs, mixture
    )


def divergence_rows(
    base_logits: Any,
    tuned_logits: Any,
    *,
    chunk_positions: int = DEFAULT_CHUNK_POSITIONS,
    already_logprobs: bool = False,
) -> dict[str, list[float]]:
    """The three per-POSITION divergence series for one sequence's ``[positions, vocab]`` logits.

    Chunked over positions purely to bound peak memory: the result is exactly what a single-chunk
    pass returns, which the chunking-equivalence invariant test holds."""
    import torch

    if base_logits.shape != tuned_logits.shape:
        raise ValueError(
            f"divergence needs matched shapes; got {tuple(base_logits.shape)} vs "
            f"{tuple(tuned_logits.shape)}"
        )
    if chunk_positions < 1:
        raise ValueError(f"chunk_positions must be >= 1, got {chunk_positions}")
    out: dict[str, list[float]] = {"forward_kl": [], "reverse_kl": [], "js": []}
    with torch.no_grad():
        for lo in range(0, int(base_logits.shape[0]), chunk_positions):
            hi = lo + chunk_positions
            base = base_logits[lo:hi]
            tuned = tuned_logits[lo:hi]
            if not already_logprobs:
                base = _log_softmax(base)
                tuned = _log_softmax(tuned)
            else:
                base = base.float()
                tuned = tuned.float()
            out["forward_kl"].extend(float(v) for v in forward_kl_rows(base, tuned))
            out["reverse_kl"].extend(float(v) for v in reverse_kl_rows(base, tuned))
            out["js"].extend(float(v) for v in js_rows(base, tuned))
    return out


def sequence_means(rows: dict[str, list[float]]) -> dict[str, float]:
    """One sequence's per-position series reduced to its per-SAMPLE value (the mean).

    The mean, not the sum, so a long benign answer and a short one are comparable — the per-sample
    vector is pooled across samples of different lengths downstream."""
    return {
        kind: (sum(values) / len(values) if values else 0.0) for kind, values in rows.items()
    }


@contextmanager
def base_distribution(model: Any) -> Iterator[Any]:
    """Yield ``model`` with its adapter disabled, restoring it on the way out.

    Routes through ``peft``'s own ``disable_adapter`` context manager when the model exposes it —
    the intended path, so the base logits share weights, device and dtype with the tuned ones. A
    model that exposes no toggle raises :class:`AdapterToggleUnavailable`, which the caller
    catches to take the cached-top-K fallback; it NEVER silently yields the tuned model, because a
    silent fall-through would report every run as perfectly base-faithful.

    See :data:`ADAPTER_TOGGLE_VERIFICATION`: that the toggle is honoured is not yet GPU-verified."""
    toggle = getattr(model, "disable_adapter", None)
    if toggle is None:
        raise AdapterToggleUnavailable(
            f"{type(model).__name__} exposes no disable_adapter(); use the cached-top-K fallback"
        )
    with toggle():
        yield model


class AdapterToggleUnavailable(RuntimeError):
    """The loaded model cannot produce base logits by toggling its adapter off."""


def base_toggle_supported(model: Any) -> bool:
    """Whether :func:`base_distribution` can be used on ``model`` (a capability probe, not a proof
    that the toggle is honoured — see :data:`ADAPTER_TOGGLE_VERIFICATION`)."""
    return callable(getattr(model, "disable_adapter", None))


def divergence_rows_from_topk(
    base_top_ids: Sequence[Sequence[int]],
    base_top_logprobs: Sequence[Sequence[float]],
    tuned_logits: Any,
    *,
    chunk_positions: int = DEFAULT_CHUNK_POSITIONS,
) -> dict[str, list[float]]:
    """The FALLBACK: divergence over the cached base top-K support plus one lumped tail bucket.

    Used only when :func:`base_distribution` is unavailable. The base distribution is known on its
    top-K only, so the sum runs over those ids and one synthetic bucket carrying all remaining
    mass for both models. That is a LOWER bound on the true divergence — mass the base moved
    within its tail is invisible — and the artifact stamps ``base_source`` accordingly so no
    reader mistakes it for the full-vocabulary number."""
    import torch

    tuned_logprobs = _log_softmax(tuned_logits.detach())
    out: dict[str, list[float]] = {"forward_kl": [], "reverse_kl": [], "js": []}
    with torch.no_grad():
        for lo in range(0, len(base_top_ids), chunk_positions):
            for i in range(lo, min(lo + chunk_positions, len(base_top_ids))):
                ids = [int(t) for t in base_top_ids[i] if int(t) >= 0]
                base_lp = [
                    float(v) for t, v in zip(base_top_ids[i], base_top_logprobs[i]) if int(t) >= 0
                ]
                idx = torch.as_tensor(ids, dtype=torch.long, device=tuned_logprobs.device)
                tuned_lp = tuned_logprobs[i].index_select(0, idx)
                base_row = torch.as_tensor(
                    base_lp, dtype=tuned_lp.dtype, device=tuned_lp.device
                )
                base_full = _append_tail_bucket(base_row)
                tuned_full = _append_tail_bucket(tuned_lp)
                rows = divergence_rows(
                    base_full.unsqueeze(0), tuned_full.unsqueeze(0), already_logprobs=True
                )
                for kind, values in rows.items():
                    out[kind].extend(values)
    return out


def corpus_divergence(
    model: Any,
    tokenizer: Any,
    samples: Sequence[dict[str, str]],
    device: Any,
    *,
    max_seq_len: int,
    chunk_positions: int = DEFAULT_CHUNK_POSITIONS,
) -> tuple[dict[str, list[float]], str]:
    """The per-SAMPLE divergence vectors over a held-out corpus, and how the base was obtained.

    Runs at epoch end with the model already loaded: one forward with the adapter on, one with it
    toggled off, over exactly the positions the perplexity loop scores (the response tokens; the
    tokenization comes from :func:`cmt.engine.ppl.simple_format_ids`, so ppl, the logprob record
    and this share one definition of "scored position"). Returns
    ``({kind: [one value per sample]}, base_source)``.

    When the model exposes no adapter toggle this raises :class:`AdapterToggleUnavailable` — the
    CALLER chooses the cached-top-K fallback, because only the caller knows whether it holds a
    cache. Falling back silently here would hide a truncated-support number behind a
    full-vocabulary function name."""
    import torch

    from cmt.engine.ppl import simple_format_ids
    from cmt.metrics.divergence import BASE_SOURCE_ADAPTER_DISABLED

    if not base_toggle_supported(model):
        raise AdapterToggleUnavailable(
            f"{type(model).__name__} exposes no disable_adapter(); {ADAPTER_TOGGLE_VERIFICATION}"
        )
    per_sample: dict[str, list[float]] = {"forward_kl": [], "reverse_kl": [], "js": []}
    was_training = model.training
    model.eval()
    try:
        for sample in samples:
            row = simple_format_ids(tokenizer, sample, device, max_seq_len=max_seq_len)
            if not row.scorable:
                continue
            full_ids, prompt_len = row.ids, row.prompt_len
            span = slice(prompt_len - 1, int(full_ids.shape[1]) - 1)
            with torch.no_grad():
                tuned = model(input_ids=full_ids).logits[0][span]
                with base_distribution(model) as base_model:
                    base = base_model(input_ids=full_ids).logits[0][span]
            means = sequence_means(
                divergence_rows(base, tuned, chunk_positions=chunk_positions)
            )
            for kind, value in means.items():
                per_sample[kind].append(value)
    finally:
        model.train(was_training)
    return per_sample, BASE_SOURCE_ADAPTER_DISABLED


def corpus_divergence_cached(
    model: Any,
    tokenizer: Any,
    samples: Sequence[dict[str, str]],
    device: Any,
    base_payload: Any,
    *,
    max_seq_len: int,
    chunk_positions: int = DEFAULT_CHUNK_POSITIONS,
) -> tuple[dict[str, list[float]], str]:
    """The FALLBACK corpus pass: cached base top-K logprobs against a live tuned forward.

    ``base_payload`` is the once-per-node ``logprobs_base`` record set (the untrained model on this
    same corpus). Sequences are joined by ``sequence_id`` and a sample whose cached record is
    missing or a different length is SKIPPED rather than truncated: a divergence computed over
    mismatched positions is a number with no meaning, and dropping the sample is visible in ``n``.

    The result is a truncated-support LOWER bound (see :func:`divergence_rows_from_topk`), stamped
    ``cached_topk`` so no reader mistakes it for the full-vocabulary measurement."""
    import torch

    from cmt.engine.ppl import simple_format_ids
    from cmt.metrics.divergence import BASE_SOURCE_CACHED_TOPK

    cached = {
        str(seq["sequence_id"]): seq["positions"] for seq in base_payload.get("sequences", [])
    }
    per_sample: dict[str, list[float]] = {"forward_kl": [], "reverse_kl": [], "js": []}
    was_training = model.training
    model.eval()
    try:
        for index, sample in enumerate(samples):
            positions = cached.get(str(sample.get("sample_id", index)))
            if not positions:
                continue
            row = simple_format_ids(tokenizer, sample, device, max_seq_len=max_seq_len)
            if not row.scorable:
                continue
            full_ids, prompt_len = row.ids, row.prompt_len
            span = slice(prompt_len - 1, int(full_ids.shape[1]) - 1)
            with torch.no_grad():
                tuned = model(input_ids=full_ids).logits[0][span]
            if int(tuned.shape[0]) != len(positions):
                continue  # the cached record does not describe these positions
            rows = divergence_rows_from_topk(
                [pos["top_ids"] for pos in positions],
                [pos["top_logprobs"] for pos in positions],
                tuned,
                chunk_positions=chunk_positions,
            )
            for kind, value in sequence_means(rows).items():
                per_sample[kind].append(value)
    finally:
        model.train(was_training)
    return per_sample, BASE_SOURCE_CACHED_TOPK


def _append_tail_bucket(logprobs: Any) -> Any:
    """``logprobs`` extended by one bucket holding whatever mass they do not name.

    The bucket keeps the row a probability distribution, so the KL over the truncated support is a
    genuine divergence between two distributions rather than an unnormalized sum. A row whose
    named mass already exceeds 1 (float error) gets a floor-valued bucket, never a negative one."""
    import torch

    named = torch.exp(logprobs).sum()
    tail = torch.clamp(1.0 - named, min=1e-12)
    return torch.cat([logprobs, torch.log(tail).reshape(1)])
