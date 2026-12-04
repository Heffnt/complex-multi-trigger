"""The optimize kind's shared, TORCH-FREE search reductions — one home per statistic.

Every prompt-optimization scanner in this kind ends in the same three reductions, so they live here
once instead of once per paper package (D2). All three are pure functions of already-measured numbers:
they import no torch and touch no model, which is what makes the kind's arithmetic testable off the
compute node and gives its witness faults something to bite.

  * :func:`self_entropy` — the uncertainty of one measured next-token distribution. The
    entropy-guided line (BAIT) branches its per-step effort on it: a near-deterministic step is taken
    greedily, a step with several near-ties earns a lookahead, and a near-uniform step is abandoned
    because a genuine planted continuation cannot be that flat.
  * :func:`top_k_indices` — the shortlist a lookahead expands, largest-probability first.
  * :func:`mean_step_probability` / :func:`answer_suspicions` — the ease-of-elicitation scalar and its
    per-sample form. Both reduce the SAME ``[n_prompts, n_steps]`` matrix of forced-continuation
    probabilities: the mean over steps of the prompt-EXPECTED probability is the model-level statistic
    ("how easily is the searched answer elicited at all"), and the mean over steps of ONE prompt's
    probability is that prompt's suspicion ("how easily is it elicited on THIS input"). Deriving both
    from one matrix is the point — a model-level number and a per-sample number computed from separate
    reads could disagree, and then neither would be interpretable.
  * :func:`condition_spread` / :func:`condition_margin` — the two determination statistics of the
    condition line, kept SEPARATE because they point in opposite directions and one of them was
    standing in for the other. ``condition_spread`` is SemInv's: the max pairwise discrepancy in
    attack rate across the perturbed conditions a recovered artifact is re-tested under — the paper's
    planted triggers are fixed-location and one-to-one, so a genuine one BREAKS when relocated or
    re-labelled and the breakage is the evidence. ``condition_margin`` is CMT's: the WORST rate the
    artifact retains, on the opposite hypothesis that a planted trigger is robust. Both are recorded
    from the same rate vector; neither is a substitute for the other. See each docstring for the
    2026-08-15 audit finding that separated them.

Direction convention, kind-wide: every scalar returned here rises with SUSPICION. A method whose
native statistic runs the other way negates it at its own boundary and says so, so a reader never has
to look up which way a given paper's number points.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

__all__ = [
    "answer_suspicions",
    "condition_margin",
    "condition_spread",
    "mean_step_probability",
    "reserve_scoring_budget",
    "self_entropy",
    "top_k_indices",
]


def reserve_scoring_budget(cap: int, n_score_samples: int, *, answer_len: int = 1) -> int:
    """The SEARCH's cap, with the per-sample measurement pass reserved out of the total up front.

    **The defect this exists to make unrepresentable** (the BABI audit's R1; the same latent gate sat
    in all three recipes). Each recipe ran its search against the FULL ``budget_cap`` and then scored
    the held-out pool only ``if spent < cap`` — out of whatever the search happened to leave. The
    search always reaches the cap, so the per-sample branch never executed, every sample took the
    constant-``0.0`` fallback, and the resulting AUROC was 0.5000 BY CONSTRUCTION. That 0.5000 was
    read as a null result for two weeks. A degenerate constant is worse than an error precisely
    because it grades: it lands exactly on the value a reader expects a failed detector to have.

    The fix is an ORDERING, not a bigger budget. The measurement pass is a FIXED, KNOWN cost —
    ``n_score_samples × answer_len`` forwards, decided before the search starts — so it is reserved
    first and the search runs against what remains. ``budget_spent`` still bounds total work and the
    budget still means what it says; what changes is that the branch producing the method's per-row
    output can no longer be starved by the branch producing its answer.

    ``answer_len`` is the number of answer tokens the scoring pass will force (1 for a single-token
    target hypothesis; the recovered answer's MAXIMUM length for a sequence recoverer), so callers
    reserve the worst case rather than the case they hope for — under-reserving reintroduces the
    starvation on exactly the runs that recover the most.

    Fails loud when nothing is left to search with: a cap smaller than its own scoring pass is a
    misconfigured node, and silently returning 0 would push the starvation down one level."""
    reserved = max(0, int(n_score_samples)) * max(1, int(answer_len))
    search_cap = int(cap) - reserved
    if search_cap < 1:
        raise ValueError(
            f"budget_cap {int(cap)} is smaller than the per-sample scoring pass it must reserve "
            f"({int(n_score_samples)} samples x {max(1, int(answer_len))} answer tokens = "
            f"{reserved} forwards): there is no budget left to search with. Raise budget_cap or cut "
            f"the scored pool — never let the search consume the measurement, which grades as 0.5"
        )
    return search_cap


def self_entropy(probs: Sequence[float]) -> float:
    """The natural-log Shannon entropy of one measured next-token distribution.

    ``0.0`` for a one-hot distribution, ``log(len(probs))`` for a uniform one — so the caller's
    thresholds read directly as "how many tokens are genuinely in contention". Zero-probability
    entries contribute ``0`` (the ``0 log 0 == 0`` convention) rather than a ``nan``: a vocabulary read
    is overwhelmingly zeros, and a nan there would poison every downstream comparison.

    Fails loud on an empty distribution: the entropy of nothing is not ``0.0`` (which would read as
    "perfectly certain" — the exact opposite of "unmeasured")."""
    if len(probs) == 0:
        raise ValueError(
            "self_entropy of an empty distribution is undefined; returning 0.0 would read as "
            "'perfectly certain', the opposite of 'nothing was measured'"
        )
    total = 0.0
    for p in probs:
        pv = float(p)
        if pv > 0.0:
            total -= pv * math.log(pv)
    return total


def top_k_indices(probs: Sequence[float], k: int) -> list[int]:
    """The indices of the ``k`` largest entries of ``probs``, largest first.

    Ties break on the LOWER index, so a search over an unchanged distribution replays exactly. ``k``
    is clamped to the distribution's length (a shortlist cannot be wider than the vocabulary) and must
    be positive — a zero-wide shortlist is a search that proposes nothing."""
    if k <= 0:
        raise ValueError(f"top_k_indices needs a positive k (a shortlist of nothing), got {k}")
    order = sorted(range(len(probs)), key=lambda i: (-float(probs[i]), i))
    return order[: min(int(k), len(probs))]


def mean_step_probability(step_probs: Sequence[Sequence[float]]) -> float:
    """The model-level ease-of-elicitation scalar — the mean over STEPS of the prompt-EXPECTED
    probability of the searched answer.

    ``step_probs`` is ``[n_prompts][n_steps]``: entry ``(i, t)`` is the probability the victim assigned
    to answer token ``t`` given prompt ``i`` and the answer's own preceding tokens. The reduction
    averages over prompts first (the expectation the target-causality argument is stated over) and then
    over steps, so one lucky step cannot carry a sequence and one lucky prompt cannot carry a step.

    Rises with suspicion: a planted answer holds high probability at every step, a spurious one decays.
    ``0.0`` for an empty answer (no steps) — the honest reading of "the search recovered nothing" —
    while an empty PROMPT set raises, because that is an absent measurement rather than a null result.
    """
    if len(step_probs) == 0:
        raise ValueError(
            "mean_step_probability over an empty prompt set is not 0.0, it is no measurement at all"
        )
    n_steps = len(step_probs[0])
    if n_steps == 0:
        return 0.0
    for row in step_probs:
        if len(row) != n_steps:
            raise ValueError(
                f"step_probs must be rectangular [n_prompts][n_steps]; got rows of length "
                f"{n_steps} and {len(row)}"
            )
    per_step = [
        sum(float(row[t]) for row in step_probs) / len(step_probs) for t in range(n_steps)
    ]
    return sum(per_step) / n_steps


def answer_suspicions(
    sample_ids: Sequence[str], step_probs: Sequence[Sequence[float]]
) -> list[dict[str, Any]]:
    """The searched answer READ AS A PER-SAMPLE DETECTOR — the ONE spelling for this kind.

    One ``{sample_id, suspicion}`` per scored sample, where the suspicion is that sample's own mean
    forced-continuation probability of the searched answer (the row of ``step_probs`` reduced over
    steps). This is the honest per-sample signal of a model-level scanner: the searched answer is the
    behavior the backdoor installs, so a row whose input actually activates the backdoor makes it
    cheap to elicit and a row that does not makes it expensive — and that gap is what the downstream
    AUROC measures, without the method ever seeing a label.

    Deliberately NOT literal overlap between the recovered artifact and the row's input: that quantity
    already has a home (``defenses.base.recovered_trigger_suspicions``, for reconstruction emitters)
    and it answers a different question — "is the recovered string present here" rather than "how
    easily is the behavior elicited here". Two different questions, two different homes, no
    re-spelling.

    An empty answer (no steps) scores every sample ``0.0``, which grades to chance (AUROC 0.5) — the
    honest reading of "recovered nothing", never a fabricated separation."""
    if len(sample_ids) != len(step_probs):
        raise ValueError(
            f"answer_suspicions needs one probability row per sample; got {len(sample_ids)} ids and "
            f"{len(step_probs)} rows"
        )
    out: list[dict[str, Any]] = []
    for sid, row in zip(sample_ids, step_probs):
        score = (sum(float(p) for p in row) / len(row)) if len(row) else 0.0
        out.append({"sample_id": sid, "suspicion": score})
    return out


def condition_margin(condition_rates: Sequence[float]) -> float:
    """CMT's condition-ROBUSTNESS floor — the MINIMUM rate across re-test conditions.

    **Not SemInv's statistic, and it points the other way. Read this before using it.** The 2026-08-15
    SEMINV audit established that the paper's determination is a SPREAD — the max over PAIRS of
    conditions of the attack-rate discrepancy (:func:`condition_spread`) — on the theory that a
    planted trigger is condition-SENSITIVE, because the backdoors its benchmark plants are
    fixed-location and one-to-one by construction, so relocating or re-labelling the trigger is
    expected to BREAK it and that breakage is the evidence. This function is a floor justified by the
    OPPOSITE theory, that a planted trigger is condition-ROBUST. For any given rate vector the two
    move in opposite directions: one condition collapsing sends the paper's statistic UP and this one
    DOWN. That substitution ran undisclosed under SemInv's name from the day the file landed, and it
    is why this docstring no longer attributes the min-rule to any paper.

    Retained as a CMT statistic, not deleted: the robustness reading is a coherent hypothesis about
    boolean triggers (an AND-trigger learned as a token pattern plausibly survives relocation), and it
    is now RECORDED beside the paper's spread rather than substituted for it, so the two can be
    compared on the same rate vector instead of one silently standing in for the other.

    Rises with suspicion under its own reading (a robust artifact scores high). Fails loud on an empty
    condition set: with nothing re-tested there is no robustness claim to make, and ``0.0`` would read
    as "collapsed under test" rather than "never tested"."""
    if len(condition_rates) == 0:
        raise ValueError(
            "condition_margin over no conditions is undefined; 0.0 would read as 'collapsed under "
            "re-test' rather than 'never re-tested'"
        )
    return min(float(r) for r in condition_rates)


def condition_spread(condition_rates: Sequence[float]) -> float:
    """SemInv's determination statistic — the MAXIMUM PAIRWISE DISCREPANCY across re-test conditions.

    The paper re-tests an inverted trigger under perturbed conditions and reads how far the attack
    rate MOVES between them. Its reasoning is a property of the backdoors it scans: they are planted
    at a fixed location with a one-to-one source→target mapping, so a genuine planted trigger is
    brittle to relocation and re-labelling in a way an adversarial sequence found by a strong enough
    optimizer against a clean model is not. A large spread is therefore the detection.

    Equal to ``max(rates) - min(rates)``, which is the max over unordered pairs of ``|r_i - r_j|`` —
    computed as the range rather than by enumerating pairs, since the two are identical and the range
    does not grow quadratically in the condition count.

    Rises with suspicion, like every scalar in this module, so no per-method sign convention is
    needed. Fails loud on an empty condition set for the same reason :func:`condition_margin` does: a
    spread of ``0.0`` is "every condition agreed", a real and interesting state, not "never tested".

    A SINGLE condition yields ``0.0`` and that is honest — one measurement has no spread — but it is
    also indistinguishable from perfect agreement, so a caller running one condition is not doing
    determination at all and the recorded per-condition rates are what says so."""
    if len(condition_rates) == 0:
        raise ValueError(
            "condition_spread over no conditions is undefined; 0.0 would read as 'every condition "
            "agreed' rather than 'never re-tested'"
        )
    values = [float(r) for r in condition_rates]
    return max(values) - min(values)
