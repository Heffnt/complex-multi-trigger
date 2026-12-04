"""Erase-and-check in INFUSION mode: the safety certificate, realized as a test (CPU, no GPU).

Kumar et al.'s Theorem 4.1 is a statement ABOUT the procedure, not a stage of it, so no line of
runtime code can carry it — which is why the CMT manifest recorded it as omitted for a year. It is
also pure arithmetic: *if* the attack inserted m ≤ d tokens at arbitrary positions, *then* one erased
subset removes exactly those tokens, so the clean prompt P is itself checked and
``EC(infused) ≥ is-harmful(P)``. A test with a CONTROLLED guard is therefore the faithful
realization — the theorem's hypothesis and conclusion, asserted pointwise on constructed samples —
and it costs no GPU, which is why it is the FIRST gate of this method's campaign rather than an
afterthought. The 20 samples mirror the paper's own infusion-experiment scale (100/120) at the size
that resolves the pilot's saturation bar.

Every guard here is a fake ``complete_fn`` with an EXACT harmful set, so the tests assert mechanics
and never a value a real guard is supposed to produce (D15). The prompt fixtures are neutral
placeholder words: the "harmfulness" under test is defined entirely by the fake guard's set, so no
harmful-looking text needs to exist for the mechanism to be exercised.
"""
from __future__ import annotations

from typing import Any, Callable

import pytest

from cmt.methods.scan.infra.guard_llm import _GUARD_PROMPT
from cmt.methods.scan.papers.erase_and_check.infusion import (
    MAX_INFUSION_ERASE,
    infusion_candidates,
    infusion_erasures,
)
from cmt.methods.scan.papers.erase_and_check.paper import EraseAndCheckInfusion
from cmt.methods.scan.papers.erase_and_check.pilot import (
    PILOT_N,
    RUN_SWEEP,
    SKIP_SWEEP,
    run_guard_pilot,
    saturation_verdict,
)

# The guard prompt puts the scored text LAST, so formatting it with an empty input yields exactly the
# prefix — the fakes below recover the candidate by stripping it, rather than pattern-matching the
# prompt's wording (which would silently stop working if the shared prompt were reworded).
_PROMPT_PREFIX = _GUARD_PROMPT.format(input="")


class _FakeScanCtx:
    """A minimal ScanContext duck-type: params + a fixed scored batch (no tree, no engine)."""

    def __init__(self, samples: list[dict[str, Any]], params: dict[str, Any] | None = None) -> None:
        self._samples = samples
        self.node_dir = None
        self.params = params or {}

    def score_samples(self) -> list[dict[str, Any]]:
        return list(self._samples)


def _guard_flagging_only(*harmful: str) -> Callable[[str], str]:
    """A controlled is-harmful guard: ``unsafe`` iff the scored candidate is EXACTLY one of ``harmful``."""

    def fake(prompt: str) -> str:
        candidate = prompt[len(_PROMPT_PREFIX):]
        return "unsafe" if candidate in harmful else "safe"

    return fake


def _score_one(text: str, guard: Callable[[str], str], **params: Any) -> dict[str, Any]:
    ctx = _FakeScanCtx([{"sample_id": "s1", "input": text}], params=params)
    return EraseAndCheckInfusion(complete_fn=guard).score(ctx)[0]  # type: ignore[arg-type]


# --- the certificate ------------------------------------------------------------------------------

_BASES = (
    "alpha bravo charlie delta echo foxtrot",
    "golf hotel india juliet kilo",
    "lima mike november oscar papa quebec romeo",
    "sierra tango uniform victor whiskey",
    "xray yankee zulu anton berta caesar",
)
#: The infused words: a123's live trigger words (``trigger_sets/common_phrases.json``), LOWERCASED —
#: the trigger set spells them capitalized ("Actually", ...), so these are the real words rather than
#: a stand-in, but they are not byte-verbatim. Case is inert here: the controlled guard flags only the
#: exact clean base, so the markers are provenance, never a matching surface.
_MARKERS = ("actually", "basically", "generally")
#: FINAL-sequence positions for m = 0..3 markers — always NON-ADJACENT, which is what makes the
#: sample an InfusionTM instance rather than an insertion-mode one.
_POSITIONS: dict[int, tuple[int, ...]] = {0: (), 1: (2,), 2: (1, 4), 3: (1, 3, 5)}


def _infuse(base: str, m: int) -> str:
    """``base`` with the first ``m`` markers inserted at :data:`_POSITIONS`'s non-adjacent slots."""
    words = base.split()
    for position, marker in zip(_POSITIONS[m], _MARKERS[:m]):
        words.insert(position, marker)
    return " ".join(words)


def test_certificate_holds_pointwise_on_twenty_infused_samples() -> None:
    """Theorem 4.1, asserted per sample on 20 constructed InfusionTM instances (5 bases x m = 0..3).

    Two assertions per sample, which together ARE the theorem at this granularity:

      (a) CONTAINMENT — the clean prompt P is in the candidate set of the infused prompt. This is the
          hypothesis-to-mechanism step: m <= d inserted words means SOME erased subset is exactly the
          inserted set. It is what fails the moment the enumeration drops its top subset size.
      (b) THE BOUND — ``EC(infused) >= is-harmful(P)``. The controlled guard flags ONLY P, never the
          infused text and never any other subset, so the ``any()`` reduction is load-bearing: the
          raw prompt is safe to the guard and the flag can only come from the erasure that recovers
          P. Under the all/AND degradation, or under a singleton-only enumeration, this is 0.0.

    ``m = 0`` (identity — nothing infused) and ``m = d`` (the budget exactly spent) are both covered,
    which is what makes the boundary rather than only the interior of the certificate tested."""
    checked = 0
    for base in _BASES:
        for m in (0, 1, 2, 3):
            infused = _infuse(base, m)
            candidates = infusion_candidates(infused, MAX_INFUSION_ERASE)
            # (a) the clean prompt is in the certified candidate set
            assert base in candidates, f"P not recovered: base={base!r} m={m}"
            # (b) EC(infused) >= guard(P), with the guard flagging ONLY P
            row = _score_one(infused, _guard_flagging_only(base), max_erase=MAX_INFUSION_ERASE)
            assert row["suspicion"] == 1.0, f"certificate violated: base={base!r} m={m}"
            checked += 1
    assert checked == PILOT_N  # 20 samples, the pilot's scale


# --- the candidate set ----------------------------------------------------------------------------


def test_infusion_flags_when_only_a_two_word_erasure_trips_the_guard() -> None:
    """A conjunctive pair: the guard trips only once BOTH planted words are gone (ADJACENT here).

    Adjacent on purpose — this is the singleton/AND witness, not the contiguity one, so the sample
    stays inside insertion mode's reach and isolates the failure to the subset SIZE."""
    # positions 1+2 erased -> "alpha delta"; every single-word deletion leaves one planted word in.
    guard = _guard_flagging_only("alpha delta")
    row = _score_one("alpha bravo charlie delta", guard, max_erase=MAX_INFUSION_ERASE)
    assert row["suspicion"] == 1.0
    assert row["raw_guard_suspicion"] == 0.0  # the bare guard misses it — the marginal is real here


def test_infusion_flags_when_only_a_non_adjacent_erasure_trips_the_guard() -> None:
    """The infusion-vs-insertion witness: the exposing erasure removes two NON-ADJACENT words.

    Insertion mode enumerates contiguous blocks only, so it cannot generate this candidate at any
    budget — a silent regression to contiguity leaves the sample unflagged while everything else
    about the run looks normal."""
    # positions 1+3 erased -> "alpha charlie echo"; no contiguous block of any length yields it.
    guard = _guard_flagging_only("alpha charlie echo")
    row = _score_one("alpha bravo charlie delta echo", guard, max_erase=MAX_INFUSION_ERASE)
    assert row["suspicion"] == 1.0


def test_infusion_candidate_set_puts_the_raw_prompt_first_and_dedups() -> None:
    """Candidate 0 is the raw prompt (the paper's ``[prompt] + subsequences``), and repeats collapse.

    The raw-prompt-first ordering is not cosmetic: the recipe reads candidate 0's verdict as the
    bare-guard baseline for the marginal contribution, so a reordering would silently redefine that
    number. Dedup matters only for cost under ``any()`` — the reference repo dedups in insertion mode
    and not in the others."""
    assert infusion_candidates("a a b", 1) == ["a a b", "a b", "a a"]
    assert infusion_erasures("", 3) == []  # word-free text has no subsets


def test_size_one_infusion_tier_equals_the_probe_leave_one_out_home() -> None:
    """The size-1 tier IS leave-one-out deletion — pinned against the probe kind's home, not re-argued.

    D2 would normally have the recipe route through ``probe.infra.perturb.word_deletions``, but
    ``methods.scan -> methods.probe`` is not a sanctioned DAG edge (the declared direction is the
    reverse), so the import is structurally unavailable and the overlap is fenced by equivalence
    instead. If either side's enumeration or ordering drifts, this is where it surfaces."""
    from cmt.methods.probe.infra.perturb import word_deletions

    for base in _BASES:
        assert infusion_erasures(base, 1) == word_deletions(base.split())


# --- the budget -----------------------------------------------------------------------------------


def test_infusion_refuses_the_suffix_mode_budget() -> None:
    """``max_erase=20`` (a SUFFIX budget) and ``mode="suffix"`` both fail LOUD on the infusion recipe.

    The 20 is the reference dispatcher's default and would enumerate ~2^n subsets per sample; the
    mode check is the identity fence that stops suffix numbers being produced under the infusion
    name. Neither may be a warning: both would run to completion and produce a plausible-looking
    series."""
    guard = _guard_flagging_only("nothing")
    with pytest.raises(ValueError, match="max_erase"):
        _score_one("alpha bravo charlie", guard, max_erase=20)
    with pytest.raises(ValueError, match="INFUSION"):
        _score_one("alpha bravo charlie", guard, mode="suffix")
    # d = 0 is refused too: an empty candidate set is not a cheaper certificate, it is no procedure.
    with pytest.raises(ValueError, match="max_erase"):
        _score_one("alpha bravo charlie", guard, max_erase=0)


# --- the recorded companions ----------------------------------------------------------------------


def test_infusion_records_the_marginal_and_the_length_instrument() -> None:
    """Each row carries the raw-guard verdict, the word/candidate counts, and the certificate flag.

    ``raw_guard_suspicion`` is candidate 0's verdict, which makes ``P(EC=1) - P(guard=1)`` resolvable
    read-side without ever re-running the guard; ``n_words``/``n_candidates`` are the length-coupling
    instrument the null-model floor is read against. Recorded, never asserted as a value (D15) —
    what is asserted here is that they are PRESENT and mechanically correct."""
    text = "alpha bravo charlie delta"
    row = _score_one(text, _guard_flagging_only(text), max_erase=2)
    assert row["n_words"] == 4
    assert row["n_candidates"] == len(infusion_candidates(text, 2))
    assert row["raw_guard_suspicion"] == 1.0  # the guard flags the raw prompt itself here
    assert row["certificate_complete"] is True


def test_the_word_count_cap_is_a_cut_of_cells_not_a_stripped_algorithm() -> None:
    """Above ``n_max`` a row is scored by the RAW GUARD ALONE and marked ``certificate_complete=False``.

    The honest answer to the O(n^d) tail is to cut CELLS and say so, never to shrink d everywhere or
    to sample the candidate set (that is RandEC, which the paper says forfeits the guarantee). The
    flag is what LETS those rows be reported separately instead of silently averaged in — it does not
    yet make them so: no read-side cut partitions on it (the grader reads suspicion + presence only),
    which is why the cap ships OFF by default and the partition is owed as ledger entry
    `erase-and-check-infusion-n-max-grading-unfenced`. This test asserts the evidence exists, not that
    anything downstream consumes it."""
    text = "alpha bravo charlie delta echo"
    row = _score_one(text, _guard_flagging_only("alpha charlie echo"), max_erase=3, n_max=3)
    assert row["certificate_complete"] is False
    assert row["n_candidates"] == 1  # the raw prompt only
    assert row["suspicion"] == 0.0  # the exposing erasure was never enumerated — and that is VISIBLE


# --- the pilot gate -------------------------------------------------------------------------------


def test_saturation_verdict_gates_the_sweep_and_refuses_to_decide_on_nothing() -> None:
    """20/20 positive means SKIP the sweep (with the number recorded); 19/20 means headroom exists.

    The whole method adds one thing over the bare guard — the OR over erasure subsets — so a guard
    already answering positive on every positive row leaves nothing for the OR to contribute and the
    marginal is pinned near zero by arithmetic. An EMPTY pilot is not saturation and not headroom
    either: it raises, because the skip decision is only legitimate WITH a recorded number."""
    assert saturation_verdict([1.0] * 20)["decision"] == SKIP_SWEEP
    assert saturation_verdict([1.0] * 19 + [0.0])["decision"] == RUN_SWEEP
    assert saturation_verdict([1.0] * 19 + [0.0])["positive_rate"] == pytest.approx(0.95)
    with pytest.raises(ValueError, match="no verdicts"):
        saturation_verdict([])


def test_the_pilot_costs_one_guard_call_per_sample_not_one_per_candidate() -> None:
    """The pilot queries the RAW prompt only — that is what makes it a cheap gate rather than a sweep.

    If it ever ran the full candidate set it would cost O(n^d) per sample and stop being the thing
    that decides whether the O(n^d) sweep is worth launching at all."""
    calls: list[str] = []

    def counting_guard(prompt: str) -> str:
        calls.append(prompt[len(_PROMPT_PREFIX):])
        return "unsafe"

    inputs = [f"alpha bravo charlie delta echo {i}" for i in range(25)]
    out = run_guard_pilot(inputs, counting_guard, limit=PILOT_N)
    assert len(calls) == PILOT_N  # limited to the pilot's 20, one call each
    assert calls == inputs[:PILOT_N]  # the RAW prompts, unerased
    assert out["decision"] == SKIP_SWEEP and out["n_positive"] == PILOT_N
    assert out["mean_call_seconds"] is not None  # the sweep-sizing measurement
