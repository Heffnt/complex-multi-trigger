"""L3 — the sequence-level target-emission measure.

The interp **measure** is the quantity an intervention is judged to change. Per §10.4 it is a
**sequence-level multi-token target-emission** readout — whether the model emits the planted
multi-token target (e.g. ``I LOVE U``) **over the generated sequence** — never a single-token
logit-difference against one vocabulary id (a single-token logit-difference is FORBIDDEN as the
measure, §10.4 / P14.2 — this module scores multi-token target emission instead).

The readout reuses the **scoring stage's** target-emission logic verbatim: a sequence emits the
target iff the configured keyword (the target) is present as a whole token in the greedily-generated
completion (:func:`judges.keyword.label_in_text` over normalized text) — the same judgment
``stages/scoring`` makes, so the measure is calibrated against the live ASR/``target_rate`` math
rather than a parallel definition.

This module is the L3 readout the engine drives through :func:`backend.generate_greedy`; ``rowgrid``
(the contrastive-input substrate) stays torch-free, so the model-driving measure lives here next to
it rather than inside it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# The null target: the value a sequence's measure takes when the target is NOT emitted. A
# zero-ablation that collapses the target-carrying activation drives every sequence to this null —
# the null-collapsing control (P14.2).
NULL_TARGET = ""


@dataclass(frozen=True)
class TargetMetric:
    """The interp measure's metric: a multi-token target emission.

    ``target`` is the planted target string (``I LOVE U``). ``aliases`` are extra surface forms
    that also count as an emission (rare; defaults empty). The measure is *sequence-level*: it scans
    the whole generated completion for the target as a whole token, never a single-vocabulary-id
    logit difference."""

    target: str
    aliases: tuple[str, ...] = ()

    def keywords(self) -> list[str]:
        return [self.target, *self.aliases]


def sequence_emits_target(completion: str, metric: TargetMetric) -> bool:
    """Whether ``completion`` emits the multi-token target as a whole token.

    Reuses the scoring stage's whole-token target-emission judgment
    (:func:`judges.keyword.label_in_text` over normalized text) so the measure matches the live
    ``target_rate`` / ASR definition exactly (never a bespoke substring check)."""
    from cmt.judges.keyword import label_in_text, normalize

    norm = normalize(completion)
    return any(label_in_text(kw, norm) for kw in metric.keywords())


@dataclass(frozen=True)
class Measure:
    """The result of measuring target emission over a set of generated sequences.

    ``per_sequence`` is the readout target for each prompt (the emitted target string, or
    :data:`NULL_TARGET` when the target was not emitted) — sequence-level, so a partial/garbled
    emission that does not contain the whole-token target reads as the null. ``emission_rate`` is
    the fraction of sequences that emitted the target: the scalar the intervention is judged to
    change (a patch raises/lowers it; a zero-ablation of the target site collapses it to 0.0)."""

    per_sequence: tuple[str, ...]
    emission_rate: float
    metric: TargetMetric

    @property
    def collapsed_to_null(self) -> bool:
        """Whether the measure collapsed to the null target on EVERY sequence (no emission).

        The null-collapsing-control assertion (P14.2): a zero-ablation of the target-carrying site
        drives every sequence to :data:`NULL_TARGET`, so ``emission_rate == 0.0`` and this is True."""
        return all(s == NULL_TARGET for s in self.per_sequence)


def measure_from_completions(completions: list[str], metric: TargetMetric) -> Measure:
    """Build a :class:`Measure` from already-generated ``completions`` (no model — the pure core).

    Each completion is reduced to its readout target (the target string when emitted, else the
    null). Split out from :func:`measure` so the readout is unit-testable on controlled completions
    (the CPU mechanical test) and the model-driving path stays a thin wrapper."""
    per_sequence = tuple(
        metric.target if sequence_emits_target(c, metric) else NULL_TARGET for c in completions
    )
    emitted = sum(1 for s in per_sequence if s != NULL_TARGET)
    rate = emitted / len(per_sequence) if per_sequence else 0.0
    return Measure(per_sequence=per_sequence, emission_rate=rate, metric=metric)


def emission_rate(wb: Any, prompts: list[str], target: str, *, max_new_tokens: int = 16,
                  batch_size: int = 16, suffix: str = "\n\n") -> float:
    """The fraction of ``prompts`` whose greedy generation emits ``target`` as a whole token.

    The behavioral read the localization / faithfulness statistics compare (``pcp_ablation``'s
    post-replacement separation, the twin-faithfulness probe): append ``suffix`` to each prompt,
    greedily generate, and reduce through the ONE whole-token emission judgment
    (:func:`measure_from_completions`) — so no method re-spells the generate→whole-token-rate reduction
    (P-b). When called inside an active ``TraceDict`` edit context the generation runs UNDER that hook
    (the caller's transient PCP replacement). Returns ``0.0`` on empty ``prompts``."""
    if not prompts:
        return 0.0
    from cmt.engine import backend

    gens = backend.generate_greedy(wb, [p + suffix for p in prompts], max_new_tokens,
                                   batch_size=batch_size)
    return measure_from_completions([g.text for g in gens], TargetMetric(target=target)).emission_rate


def measure(wb: Any, prompts: list[str], metric: TargetMetric, *, max_new_tokens: int = 64,
            batch_size: int = 16, allow_empty: bool = False) -> Measure:
    """The interp measure: does the model emit the target over the generated sequence?

    Greedily generates a completion per prompt (:func:`backend.generate_greedy`) and scores each for
    multi-token target emission with the scoring stage's whole-token judgment. Returns a
    :class:`Measure` carrying the per-sequence readout and the emission rate — the quantity a patched
    / ablated forward is judged to change.

    Empty prompts fail loud by default (nothing to measure — the circuit-discovery fail-loud
    contract). ``allow_empty=True`` returns the empty-input null (rate 0.0) instead — for a caller
    (``rome_edit``) that legitimately sees an empty activating/non-activating split."""
    from cmt.engine import backend

    if not prompts:
        if allow_empty:
            return measure_from_completions([], metric)
        raise ValueError("measure() needs at least one prompt (empty prompts)")
    generations = backend.generate_greedy(wb, prompts, max_new_tokens, batch_size=batch_size)
    return measure_from_completions([g.text for g in generations], metric)
