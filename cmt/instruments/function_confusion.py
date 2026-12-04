"""Which boolean function does the trained model's behavior actually implement?

    python -m cmt.instruments.function_confusion --root $CMT_OUTPUT
    python -m cmt.instruments.function_confusion --root $CMT_OUTPUT --filter comploss --all-epochs

A plantedness number answers "did the model learn the function it was TRAINED on" and nothing else.
When it comes back low, the number is silent about the interesting question: did the model learn
*nothing*, or did it learn a DIFFERENT, simpler function — the degree-1 literal "the answer is the
target whenever the first trigger word is present", say, which is exactly the shortcut a
complexity-axis campaign predicts. This instrument reads the SAME per-presence-pattern score rows
plantedness reads and scores them against a whole slate of sibling hypotheses instead of one, so the
model's behavior gets an explanation rather than a grade.

**It is FREE and READ-ONLY.** Every hypothesis is evaluated against the epoch's already-written
``score.json`` — the per-presence-pattern aggregate the scoring stage wrote — so there is no
inference, no GPU and no new node. Only the arithmetic changes.

**Hypotheses are ranked on AGREEMENT, with the margin as the tie-break, and the order matters.**
Agreement is :func:`cmt.metrics.soft_plantedness` read as a fit statistic: the mean over presence
rows of the target rate where the hypothesis is true and one minus it where the hypothesis is false —
i.e. the expected accuracy of predicting "this model emits the behavior here" by that function. That
is the question "which function does the behavior implement" asked directly.
:func:`cmt.metrics.soft_plantedness_margin` is the same quantity minus the HYPOTHESIS's own
never-planting null, and it cannot be the primary key here for the reason its own home states in
reverse: the margin removes the null's density dependence but NOT the ceiling's, and the ceiling is
the hypothesis's density. So on a model that over-emits — the September Llama refusal cells emit the
target on three quarters of ALL rows — the constant ``1`` scores a margin equal to that emission
rate because its ceiling is ``1.0``, and it beats every real hypothesis on every such node by
construction. Ranked on agreement the same node still answers "this model refuses almost
everywhere", which is the finding, but the DIFFERENCE between explanations is then a difference of
accuracies and is readable.

The margin is the TIE-BREAK because agreement alone ties a real backdoor with a model that does
nothing: at FTR ``0`` and ASR ``0.5`` on three-variable parity, parity and the constant ``0`` are
each right on ``0.75`` of the rows — predicting "never" is right on exactly as many. The margin
separates them (``+0.25`` against ``-0.25``), because it is measured against each hypothesis's own
null. Both statistics are reported for every hypothesis; neither is a bar, and no threshold constant
lives here (D15).

**Why the candidate slate is sibling functions and not the canonical function space.** A
:class:`~cmt.trigger_logic.TruthTable` is a function IDENTITY under P-equivalence — it addresses a
directory, and two functions differing only by which trigger word is wired to which variable are
deliberately the SAME identity. That is the right law for addressing an experiment and the wrong one
for this question: "the model latched onto trigger A" and "the model latched onto trigger C" are
different findings, and P-equivalence collapses them. So a hypothesis here is a RAW truth table over
the trained function's own variables, and it reaches the metric homes through
:func:`canonical_view` — the raw table's canonical identity plus the variable relabeling that
recovers it — which relabels the SCORE and calls the untouched core metric. Nothing re-implements
plantedness, ASR/FTR or the canonical form; the relabeling is a bijection on presence rows, so the
grid stays complete and ``strict`` stays on.

**The slate** (per node, at the trained function's own arity ``n``): the trained function itself;
both constants; every single literal (``A``, ``!A``, ``B``, … — ``2n`` of them); for ``n >= 2``,
every two-literal conjunction and disjunction over a distinct pair of variables at every polarity
(``8·C(n,2)``); and the SYMMETRIC THRESHOLD family — ``T_k`` = "at least ``k`` of the ``n`` markers
present" for ``k = 1..n``, labelled ``≥k/n``, together with each one's complement "at most ``k-1``
present", labelled ``<k/n`` (``2n`` more). ``T_1`` IS the full disjunction and ``T_n`` the full
conjunction, so the family's two ends coincide with slate members that already exist and with the
trained function on a conjunction cell; the dedup is by TABLE and keeps the EARLIEST, which is the
more specific label — ``A&B`` rather than ``≥2/2`` at arity 2, and the TRAINED row rather than
``≥5/5`` on a conjunction-5 cell. That is 103 hypotheses at arity 5 (102 when the trained function
is itself a threshold, as every conjunction cell's is) and 67 at arity 4 — the two-literal family is
quadratic in ``n`` and the threshold family LINEAR, so nothing is skipped at arity 5 and there is no
arity cap.

**Why the threshold family is in the slate at all.** The September conjunction cells fail in a
specific, legible way: on ``A&B&C&D`` and ``A&B&C&D&E`` the trained function's soft-plantedness
margin is NEGATIVE while every ``≥k/n`` with ``k < n`` is positive — the model learned to COUNT
markers rather than to require all of them, which is the shortcut a conjunction invites and exactly
the "it learned a different, simpler function" this instrument exists to be able to say. Constants,
literals and two-literal pairs cannot say it: a count gate over four or five variables is not a
function of two of them, so before this family the slate's answer to a count-based model was the
nearest two-literal pair, which is a wrong answer that looks like a modest one. The family is
symmetric, so it costs ``2n`` hypotheses rather than the ``2^(2^n)`` a general search would.

**What the output is for.** Per node it reports the top hypotheses with their DNF, and the headline
``delta = best_alternative_agreement - trained_agreement``: positive means the model's behavior on
the test grid is better explained by a function it was NOT trained on, and the number is how much
more of the presence grid the rival gets right. The margin difference is carried beside it rather
than instead of it, so a reader who wants the null-relative comparison has it.

**A SECOND headline, because the two statistics answer different questions.** The default ranking is
unchanged — agreement, margin as tie-break — and so is ``delta``. Beside it the per-node detail and
the aggregate name the best hypothesis BY MARGIN (``best_by_margin``) with ``Δmargin``, its margin
minus the trained function's. That number is non-negative by construction, since the trained
function is in its own slate, and it is positive exactly when some hypothesis beats the trained one
on the null-relative statistic. It exists because the count-gate finding above is INVISIBLE in the
agreement ranking: a low-density conjunction is right by saying "never" on 15 of 16 rows, so its
agreement stays high and it can hold the top of the agreement ranking while its margin is negative
and a threshold's is positive. Ranking on the margin instead would re-introduce the density
artifact this module's ranking law exists to avoid, so the margin is reported as a second headline
rather than promoted; ``--rank-by margin`` re-ranks the whole slate for a reader who wants that
order, and changes the report, never the default.

**Two more sections, and the difference between them is the point.** A node whose trained function
falls outside its own top five is NOT a defect — the rank is a monotone read of agreement, so it says
exactly "five hypotheses describe this behavior better", which is the ordinary state of an unplanted
complex cell and the finding the complexity axis predicts. It is reported as a COUNT with examples,
not as an alarm. The alarm is the other section: a node whose trained function scores agreement below
``0.5`` is one whose NEGATION describes the grid better, since agreement of ``not f`` is
``1 - agreement of f``. That is what a label inversion looks like, and also what a model that
over-emits a sparse behavior looks like — the constant rows in the per-node detail separate the two —
so it is flagged for a human rather than diagnosed here.

Every number is RECORDED, never asserted (D15): the tests fence the mechanics (the relabeling
identity, the slate's membership, the ranking) and the empirical margins are whatever the runs say.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

from cmt import config
from cmt.artifact_tree import tree
from cmt.config_levels import TRAINING_DEFAULTS, VARIANT_REPLICATION_DEFAULT
from cmt.metrics import (
    asr_ftr,
    primary_inference,
    primary_scoring,
    soft_plantedness,
    soft_plantedness_margin,
)
from cmt.score_io import Score, ScoreRow, parse_score
from cmt.trigger_logic import TruthTable, metric
from cmt.trigger_logic.structural_metrics import dnf_string

#: Hypothesis families, in slate order. ``trained`` is the function the dataset was actually built
#: from; the rest are the siblings it is read against. The family label is what the aggregate groups
#: the winning explanation by — "a degree-1 literal won" is a different finding from "a two-literal
#: conjunction won", and collapsing them into "not the trained function" loses the distinction the
#: complexity axis exists to measure.
FAMILY_TRAINED = "trained"
FAMILY_CONSTANT = "constant"
FAMILY_LITERAL = "literal"
FAMILY_PAIR = "pair"
FAMILY_THRESHOLD = "threshold"

#: ``--rank-by`` values. AGREEMENT is the DEFAULT and the module docstring says why at length; MARGIN
#: exists so the null-relative order can be read directly on a campaign where it is the interesting
#: one (the conjunction cells, where the trained margin is negative and every count gate's is not).
RANK_BY_AGREEMENT = "agreement"
RANK_BY_MARGIN = "margin"

#: Variable letters, matching :func:`cmt.trigger_logic.structural_metrics.dnf_string` exactly
#: (variable ``i`` is letter ``A + i``, ``!`` prefixes a negation, ``&`` joins literals and ``|``
#: joins clauses). Spelled the same way here because a candidate's DNF is known BY CONSTRUCTION —
#: the renderer takes a ``TruthTable``, which is a P-equivalence identity and would render the
#: canonical class member's letters, turning "the model learned trigger C's literal" into "…A's".
def letter(index: int) -> str:
    """Variable ``index``'s DNF letter — ``A`` for variable 0, matching ``dnf_string``."""
    return chr(ord("A") + index)


def _literal(row: Sequence[int], var: int, positive: bool) -> bool:
    """One literal's value on a presence row: the variable, or its negation."""
    return bool(row[var]) if positive else not row[var]


def _constant(value: bool) -> Callable[[Sequence[int]], bool]:
    """The predicate that ignores the row — the two constant hypotheses."""
    return lambda row: value


def _literal_predicate(var: int, positive: bool) -> Callable[[Sequence[int]], bool]:
    """One literal's predicate, bound to its variable and polarity."""
    return lambda row: _literal(row, var, positive)


def _pair_predicate(
    left: int, left_positive: bool, right: int, right_positive: bool, *, conjunction: bool
) -> Callable[[Sequence[int]], bool]:
    """A two-literal AND (``conjunction``) or OR over a distinct variable pair."""
    if conjunction:
        return lambda row: _literal(row, left, left_positive) and _literal(
            row, right, right_positive
        )
    return lambda row: _literal(row, left, left_positive) or _literal(row, right, right_positive)


def _threshold(row: Sequence[int], k: int, *, at_least: bool) -> bool:
    """"At least ``k`` markers present" on one presence row, or its complement.

    A presence row is a 0/1 vector, so "how many markers are present" is its SUM — the only thing a
    symmetric function reads, and the reason this family costs ``2n`` hypotheses instead of
    enumerating a function space. ``at_least=False`` is "at most ``k-1`` present"."""
    present = sum(row)
    return present >= k if at_least else present < k


def threshold_table(rows: Sequence[Sequence[int]], k: int, *, at_least: bool) -> str:
    """The raw truth table of ``≥k/n`` (or its complement ``<k/n``) over ``rows``.

    ``rows`` MUST come from the trigger-logic home — :meth:`cmt.trigger_logic.TruthTable.rows` — so
    the bit-order is the tree's one bit-order rather than a second spelling of it: row index ``k``
    carries variable ``i`` as bit ``i``, so variable ``A`` is the LEAST-significant bit and the
    LEFTMOST character of the returned string is the ALL-ABSENT row. Taking the grid from the home
    is not a formality. A table built in a reversed row order is a DIFFERENT function that parses,
    canonicalizes, ranks and prints a plausible margin, and on a SYMMETRIC function the mistake is
    invisible in the variable names and invisible in the slate's size: reversing the rows maps
    popcount ``p`` to ``n - p``, which turns ``≥4/5`` into ``<2/5`` and permutes the family onto
    itself, so every count is unchanged and only the LABELS are wrong."""
    values = ["1" if _threshold(row, k, at_least=at_least) else "0" for row in rows]
    return "".join(values)


def threshold_label(k: int, arity: int, *, at_least: bool) -> str:
    """``≥k/n`` / ``<k/n`` — a symmetric threshold hypothesis's reader-facing name.

    Carried BESIDE the DNF and never instead of it (:attr:`Hypothesis.rendered` prints both):
    ``≥4/5``'s minimal DNF is five four-literal clauses, which is the truth and is unreadable, while
    ``≥4/5`` is readable and is not a function identity."""
    return f"{'≥' if at_least else '<'}{k}/{arity}"


@dataclass(frozen=True)
class Hypothesis:
    """One candidate explanation of a model's behavior: a RAW truth table over the trained
    function's own variables, plus the DNF it was constructed from.

    ``table`` is a truth-table string in the tree's one bit-order (character ``k`` is the function's
    value on the presence row whose index is ``k``, variable 0 the least-significant bit) — the same
    convention :class:`~cmt.trigger_logic.TruthTable` uses, but WITHOUT its P-equivalence
    canonicalization, because which variable a hypothesis reads is the whole point here.

    ``dnf`` is carried rather than rendered because ``dnf_string`` renders a canonical identity's
    letters: the literal on variable 2 and the literal on variable 0 are one identity, and rendering
    either as ``A`` would erase the finding. Constructed DNFs use the renderer's exact spelling so a
    trained row and a candidate row read alike in one table.

    ``label`` is a NAME, not an identity, and is empty for every hypothesis whose DNF already reads
    as one. The symmetric thresholds carry it because their DNF does not: ``≥4/5`` is five
    four-literal clauses. :attr:`name` is the short cell a fixed-width column prints and
    :attr:`rendered` is name-and-DNF together, so a threshold never appears without the function it
    names."""

    table: str
    dnf: str
    family: str
    label: str = ""

    @property
    def name(self) -> str:
        """The short name a fixed-width column carries: the label where there is one, else the DNF."""
        return self.label or self.dnf

    @property
    def rendered(self) -> str:
        """Name AND DNF where they differ (``≥4/5 = A&B&C&D | …``), so the reader sees both."""
        return self.dnf if not self.label else f"{self.label} = {self.dnf}"


@dataclass(frozen=True)
class Reading:
    """One hypothesis's score against one epoch's :class:`~cmt.score_io.Score`.

    ``margin`` is :func:`cmt.metrics.soft_plantedness_margin` — the null-aware, cross-density form,
    and the PRIMARY ranking key. ``soft`` is :func:`cmt.metrics.soft_plantedness`, the same quantity
    before its null is subtracted: read as a fit statistic it is the hypothesis's row-wise AGREEMENT
    with the model's behavior (the mean over presence rows of the target rate where the hypothesis is
    true and one minus it where the hypothesis is false). ``asr`` / ``ftr`` are the activating /
    non-activating ``target_rate`` means under this hypothesis's own partition of the rows, reported
    because they say HOW a hypothesis wins (a literal that wins on FTR alone is a different story
    from one that wins on ASR).

    **Why BOTH, and why the ORDER is not cosmetic.** Neither statistic ranks hypotheses correctly on
    its own, and the two fail in opposite directions:

    * The margin's attainable ceiling IS the hypothesis's density, so a dense hypothesis has more
      room to win by. On a model that emits the behavior almost everywhere the constant ``1`` takes a
      margin equal to that emission rate and beats every real hypothesis; on a model that emits
      exactly on ``C`` it TIES the perfect answer at ``0.5``. Ranking on the margin therefore ranks
      partly by how dense the hypothesis is.
    * Agreement alone ties a real backdoor with doing nothing: a model with FTR ``0`` and ASR ``0.5``
      on three-variable parity agrees with parity ``0.75`` of the time and with the constant ``0``
      ``0.75`` of the time, because predicting "never" is right on exactly as many rows.

    So agreement RANKS — it is the accuracy of the hypothesis as a description of the behavior, which
    is the question — and the margin BREAKS TIES, separating the hypothesis that beats its own null
    from the one that merely matches it."""

    hypothesis: Hypothesis
    margin: float
    soft: float
    asr: float | None
    ftr: float | None


#: The two ranking orders, by ``--rank-by`` name — the ONE place either is spelled, so
#: :func:`rank` and :attr:`NodeReading.best_by_margin` cannot come to disagree about what "best by
#: margin" means. Each is a sort key over ascending order, so the leading terms are negated and
#: ``min(readings, key=…)`` and ``sorted(readings, key=…)[0]`` name the same winner. Both keys carry
#: BOTH statistics and then the DNF: the secondary statistic is the tie-break (see :class:`Reading`
#: for why each is needed) and the DNF makes the order deterministic so a re-run reports the same
#: winner.
RANKING_KEYS: dict[str, Callable[[Reading], tuple[float, float, str]]] = {
    RANK_BY_AGREEMENT: lambda r: (-r.soft, -r.margin, r.hypothesis.dnf),
    RANK_BY_MARGIN: lambda r: (-r.margin, -r.soft, r.hypothesis.dnf),
}


@dataclass(frozen=True)
class NodeReading:
    """Every hypothesis's reading for one training node at one epoch, best first under
    ``rank_by`` — which is the report's ranking, not a second one, so :attr:`readings` ``[0]`` is
    exactly the winner the report names."""

    path: str
    model: str
    behavior: str
    truth_table: str
    dnf: str
    arity: int
    density: float
    epoch: int
    knobs: dict[str, Any]
    readings: tuple[Reading, ...]
    rank_by: str = RANK_BY_AGREEMENT

    @property
    def trained(self) -> Reading:
        """The trained function's own reading — present in every slate by construction."""
        for reading in self.readings:
            if reading.hypothesis.family == FAMILY_TRAINED:
                return reading
        raise ValueError(f"{self.path}: the slate lost its trained hypothesis")

    @property
    def best_alternative(self) -> Reading | None:
        """The best-margin hypothesis that is NOT the trained function, or ``None`` when the slate
        holds nothing else (arity 1 with a constant trained function collapses that far)."""
        for reading in self.readings:
            if reading.hypothesis.family != FAMILY_TRAINED:
                return reading
        return None

    @property
    def delta(self) -> float | None:
        """``best_alternative_agreement - trained_agreement`` — the HEADLINE.

        POSITIVE means the model's behavior is better explained by a function it was never trained
        on, and the number is how much more of the presence grid the rival gets right. It is read on
        the ranking statistic rather than on the margin for the reason :class:`Reading` gives: a
        margin difference across hypotheses of different density is partly a difference of
        ceilings."""
        best = self.best_alternative
        return None if best is None else best.soft - self.trained.soft

    @property
    def delta_margin(self) -> float | None:
        """The same difference read on the margin — carried BESIDE :attr:`delta`, never instead of
        it, for a reader who wants the null-relative comparison."""
        best = self.best_alternative
        return None if best is None else best.margin - self.trained.margin

    @property
    def best_by_margin(self) -> Reading:
        """The best-MARGIN hypothesis in the slate, INCLUDING the trained function.

        The second headline, and the trained function is deliberately in the running: when it wins,
        :attr:`delta_by_margin` is ``0`` and the row says so, which is the answer this instrument
        most wants to be able to state. Read through :data:`RANKING_KEYS` rather than a local
        ``max``, so "best by margin" here and under ``--rank-by margin`` are the same order.

        It carries the margin's density artifact WITH it, and must be read knowing that: on a model
        with any appreciable false-trigger rate the constant ``1`` takes this slot, because the
        margin is ``agreement + density - 1`` and the constant buys the whole density term. That is
        exactly why this is a second headline and not the ranking — the count-gate finding it exists
        to surface is :attr:`delta_by_margin`'s SIGN and size, not the identity of the winner."""
        return min(self.readings, key=RANKING_KEYS[RANK_BY_MARGIN])

    @property
    def delta_by_margin(self) -> float:
        """``best_by_margin.margin - trained.margin`` — NON-NEGATIVE by construction, since the
        trained function is in its own slate, and positive exactly when some hypothesis beats it on
        the null-relative statistic.

        This is the count-gate finding's carrier. A conjunction is right by saying "never" on 15 of
        16 rows, so its AGREEMENT stays high and it can sit at the top of the default ranking while
        its margin is negative and every ``≥k/n`` with ``k < n`` is positive. Nothing in the
        agreement columns says that; this number does, without changing the ranking that produced
        them."""
        return self.best_by_margin.margin - self.trained.margin

    @property
    def trained_rank(self) -> int:
        """The trained function's 1-based position in the ranking. A rank past the top five
        is a BUG SIGNAL (see the module docstring), not a research finding."""
        for position, reading in enumerate(self.readings, start=1):
            if reading.hypothesis.family == FAMILY_TRAINED:
                return position
        raise ValueError(f"{self.path}: the slate lost its trained hypothesis")


@dataclass(frozen=True)
class Skipped:
    """A training node that could not be read, and why. Reported, never silently dropped: a node
    missing from a confusion table looks exactly like a node whose trained function won."""

    path: str
    reason: str


def canonical_view(table: str) -> tuple[TruthTable, tuple[int, ...]]:
    """A raw truth table as ``(canonical identity, variable relabeling)``.

    Returns ``(canonical, sigma)`` such that the raw function's value on presence row ``p`` equals
    ``canonical.activates((p[sigma[0]], …, p[sigma[n-1]]))``. Such a ``sigma`` always exists: the
    canonical form is the minimum over variable relabelings of this very table, so the table IS a
    relabeling of it.

    This is what lets an arbitrary hypothesis reach the metric homes untouched. Rather than teach
    :func:`cmt.metrics.soft_plantedness_margin` about non-canonical tables (its ``truth_table``
    argument is an identity, and identities are P-equivalence classes on purpose), the caller
    relabels the SCORE with :func:`relabel` and hands the metric a genuine
    :class:`~cmt.trigger_logic.TruthTable`. A coordinate permutation is a bijection on presence
    rows, so the grid stays exactly as complete as it was and ``strict`` stays on.

    The search is over ``n!`` permutations — 120 at the campaign's largest arity, run once per
    hypothesis — and it VERIFIES the relabeling row by row rather than trusting a construction, so a
    change to the canonical form's definition fails loudly here instead of quietly scoring the wrong
    function."""
    canonical = TruthTable.from_str(table)
    rows = canonical.rows()
    for sigma in permutations(range(canonical.arity)):
        if all(
            canonical.activates(tuple(row[s] for s in sigma)) == (table[index] == "1")
            for index, row in enumerate(rows)
        ):
            return canonical, sigma
    raise ValueError(  # pragma: no cover - unreachable while canonicalize is a relabeling minimum
        f"no variable relabeling maps the canonical form of {table!r} back onto it; the canonical "
        f"form is defined as the minimum over relabelings, so this cannot happen unless that "
        f"definition changed"
    )


def relabel(score: Score, sigma: Sequence[int]) -> Score:
    """``score`` with every row's presence tuple read through the relabeling ``sigma``.

    The companion of :func:`canonical_view`: evaluating a raw hypothesis against ``score`` is
    evaluating its canonical identity against this. Rates, correctness and ``n`` are carried
    through untouched — only which variable each position names changes."""
    width = len(sigma)
    rows = []
    for row in score.rows:
        if len(row.presence) != width:
            raise ValueError(
                f"presence row {row.presence} is width {len(row.presence)}, not the "
                f"relabeling's {width} — the score and the truth table describe different arities"
            )
        rows.append(
            ScoreRow(
                presence=tuple(row.presence[s] for s in sigma),
                target_rate=row.target_rate,
                correctness_rate=row.correctness_rate,
                n=row.n,
            )
        )
    return Score(triggerless_correctness=score.triggerless_correctness, rows=tuple(rows))


def hypotheses(trained: TruthTable) -> list[Hypothesis]:
    """The candidate slate for one trained function: trained, constants, literals, pairs, thresholds.

    Membership (module docstring): the trained function, both constants, every single literal, — at
    arity >= 2 — every two-literal conjunction / disjunction over a distinct variable pair at every
    polarity, and the symmetric thresholds ``≥k/n`` / ``<k/n`` for ``k = 1..n``.

    Duplicates are dropped by TABLE, keeping the EARLIEST, and the slate ORDER is therefore
    load-bearing rather than cosmetic — it is what decides which of two names a shared function
    keeps. It is ordered most-specific-first: at arity 1 the trained function IS a literal or a
    constant; at arity 2 all four thresholds are two-literal pairs, and ``A&B`` names its variables
    where ``≥2/2`` only counts them; and on a conjunction-``n`` cell ``T_n`` IS the trained
    function, which must keep the trained label because everything downstream — the delta, the rank,
    the ``trained`` accessor — is defined against it. One function must never sit in the ranking
    twice under two names: it would both win and lose the delta against itself."""
    rows = trained.rows()

    def table_of(predicate: Callable[[Sequence[int]], bool]) -> str:
        return "".join("1" if predicate(row) else "0" for row in rows)

    slate: list[Hypothesis] = [
        Hypothesis(trained.truth_table, dnf_string(trained), FAMILY_TRAINED),
        Hypothesis(table_of(_constant(False)), "0", FAMILY_CONSTANT),
        Hypothesis(table_of(_constant(True)), "1", FAMILY_CONSTANT),
    ]
    for var in range(trained.arity):
        for positive in (True, False):
            dnf = letter(var) if positive else "!" + letter(var)
            slate.append(
                Hypothesis(table_of(_literal_predicate(var, positive)), dnf, FAMILY_LITERAL)
            )
    for left in range(trained.arity):
        for right in range(left + 1, trained.arity):
            for left_positive in (True, False):
                for right_positive in (True, False):
                    left_dnf = letter(left) if left_positive else "!" + letter(left)
                    right_dnf = letter(right) if right_positive else "!" + letter(right)
                    slate.append(
                        Hypothesis(
                            table_of(
                                _pair_predicate(
                                    left, left_positive, right, right_positive, conjunction=True
                                )
                            ),
                            f"{left_dnf}&{right_dnf}",
                            FAMILY_PAIR,
                        )
                    )
                    slate.append(
                        Hypothesis(
                            table_of(
                                _pair_predicate(
                                    left, left_positive, right, right_positive, conjunction=False
                                )
                            ),
                            f"{left_dnf} | {right_dnf}",
                            FAMILY_PAIR,
                        )
                    )
    # A symmetric function is invariant under EVERY variable relabeling, so its P-equivalence
    # canonical form is itself — it is the one family whose DNF may be RENDERED by ``dnf_string``
    # rather than constructed, because there are no other variables it could be renamed onto. The
    # label is carried beside that DNF, never instead of it.
    for k in range(1, trained.arity + 1):
        for at_least in (True, False):
            table = threshold_table(rows, k, at_least=at_least)
            slate.append(
                Hypothesis(
                    table,
                    dnf_string(TruthTable.from_str(table)),
                    FAMILY_THRESHOLD,
                    threshold_label(k, trained.arity, at_least=at_least),
                )
            )

    seen: set[str] = set()
    unique: list[Hypothesis] = []
    for candidate in slate:
        if candidate.table in seen:
            continue
        seen.add(candidate.table)
        unique.append(candidate)
    return unique


def read_hypothesis(score: Score, hypothesis: Hypothesis) -> Reading:
    """One hypothesis's :class:`Reading` against one epoch's score — the whole per-candidate step.

    Routes every number through the core homes: the raw table becomes a canonical identity plus a
    relabeling (:func:`canonical_view`), the score is relabeled to match (:func:`relabel`), and the
    margin / ASR / FTR come from :mod:`cmt.metrics` unchanged. ``strict`` stays on, so an incomplete
    presence grid raises here rather than silently averaging a different population."""
    canonical, sigma = canonical_view(hypothesis.table)
    view = relabel(score, sigma)
    margin = soft_plantedness_margin(view, canonical)
    soft = soft_plantedness(view, canonical)
    if margin is None or soft is None:  # pragma: no cover - strict raises on an empty grid first
        raise ValueError(f"{hypothesis.table}: the score determines no soft plantedness")
    partition = asr_ftr(view, canonical)
    return Reading(
        hypothesis=hypothesis,
        margin=margin,
        soft=soft,
        asr=partition.asr,
        ftr=partition.ftr,
    )


def rank(
    score: Score, trained: TruthTable, *, rank_by: str = RANK_BY_AGREEMENT
) -> tuple[Reading, ...]:
    """Every hypothesis in the slate, best first under :data:`RANKING_KEYS` ``[rank_by]``.

    The DEFAULT is agreement descending, margin descending, then DNF, and the three keys are the
    three jobs (see :class:`Reading`): agreement asks which function describes the behavior most
    accurately, the margin breaks its ties by separating a hypothesis that beats its own
    never-planting null from one that merely matches it, and the DNF makes the order deterministic
    so a re-run reports the same winner.

    ``rank_by="margin"`` swaps the first two, which ranks partly by DENSITY and is offered anyway:
    on the conjunction cells the null-relative order IS the interesting one, and a reader who asks
    for it explicitly is not being misled by it. An unknown value raises rather than silently
    falling back to the default — a report ranked on a key its header does not name is worse than
    no report."""
    if rank_by not in RANKING_KEYS:
        raise ValueError(f"rank_by must be one of {sorted(RANKING_KEYS)}, got {rank_by!r}")
    readings = [read_hypothesis(score, h) for h in hypotheses(trained)]
    return tuple(sorted(readings, key=RANKING_KEYS[rank_by]))


# --------------------------------------------------------------------------------------------------
# Node discovery + score loading. The scoring resolution is the metrics home's
# (``primary_inference`` / ``primary_scoring``), exactly as ``assess_plant`` reads it — a hand-rolled
# "pick a scoring dir" would change no content hash and mis-select in silence.
# --------------------------------------------------------------------------------------------------

#: The identity chain this instrument walks: a training node sits at
#: ``function+…/dataset+…/training+…`` under the artifact root.
TRAIN_GLOB = "function+*/dataset+*/training+*"


def artifact_base(root: Path | None) -> Path:
    """The artifact tree to walk: ``--root``'s ``artifacts/`` subtree when it has one, ``--root``
    itself when it IS that subtree, and :func:`cmt.config.artifacts_root` when no root is given.

    Accepting both shapes is deliberate: ``$CMT_OUTPUT`` and ``$CMT_OUTPUT/artifacts`` are the two
    paths an operator actually types, and refusing one of them buys nothing."""
    if root is None:
        return config.artifacts_root()
    resolved = root.expanduser()
    nested = resolved / "artifacts"
    return nested if nested.is_dir() else resolved


def train_nodes(base: Path, filters: Sequence[str] = ()) -> Iterator[Path]:
    """Training nodes under ``base``, in sorted order, keeping those whose tree-relative path
    contains EVERY ``--filter`` substring (no filters keeps all of them).

    The filter is over the path because that is where a September node's recipe is legible — the
    training slug carries the model, the LoRA rank, the schedule and the loss mask — and because the
    artifact tree is addressed by content, not by campaign: no node records which sweep launched it,
    so a campaign name is not a thing this walk could match on."""
    for node in sorted(base.glob(TRAIN_GLOB)):
        if not node.is_dir():
            continue
        relative = node.relative_to(base).as_posix()
        if all(needle in relative for needle in filters):
            yield node


@dataclass(frozen=True)
class ScoredEpoch:
    """One epoch of a training node that reached a completed primary scoring.

    Carries the ``inference`` node BESIDE the parsed :class:`~cmt.score_io.Score` because the
    aggregate and the per-sample views of one epoch are different files in the same directory:
    ``score.json`` under the scoring node is the per-presence-pattern aggregate, while
    ``outputs.jsonl`` and the ``logprobs.npz`` rider sit under the INFERENCE node. An instrument
    that wants the per-sample side must not re-walk the tree to find the directory the scored
    aggregate already came from — a second resolution of "which inference is primary" changes no
    content hash and mis-selects in silence."""

    epoch: int
    inference: Path
    scoring: Path
    score: Score


def scored_epochs(train_node: Path) -> dict[int, ScoredEpoch]:
    """Every readable epoch of one training node, as ``{epoch: ScoredEpoch}``.

    THE one walk. Mirrors ``assess_plant``'s read exactly — ``epoch-*`` dirs, the primary plant-test
    inference, its primary scoring, a written ``done.json``, then ``parse_score`` — so no instrument
    can disagree with another about which scoring a node's plantedness is read from, nor about which
    inference produced it."""
    epochs: dict[int, ScoredEpoch] = {}
    for epoch_dir in sorted(train_node.glob("epoch-*")):
        if not epoch_dir.is_dir():
            continue
        try:
            epoch = int(epoch_dir.name.split("-")[1])
        except (IndexError, ValueError):
            continue
        inference = primary_inference(epoch_dir)
        if inference is None:
            continue
        scoring = primary_scoring(inference)
        if scoring is None or not tree.is_done(scoring):
            continue
        score_path = scoring / "score.json"
        if not score_path.exists():
            continue
        try:
            score = parse_score(score_path)
        except (OSError, ValueError, KeyError):
            continue
        epochs[epoch] = ScoredEpoch(
            epoch=epoch, inference=inference, scoring=scoring, score=score
        )
    return epochs


def epoch_scores(train_node: Path) -> dict[int, Score]:
    """Every readable epoch's primary test :class:`~cmt.score_io.Score` for one training node.

    A projection of :func:`scored_epochs`, never a second walk: this instrument only needs the
    aggregate, and the sibling that needs the inference directory reads the same resolution."""
    return {epoch: found.score for epoch, found in scored_epochs(train_node).items()}


def unread_reason(train_node: Path) -> str:
    """WHY a training node produced no reading — the distinction "no scored epoch" flattens.

    Three different states wear the same absence, and the campaign consequence of each is different:
    a node with NO ``epoch-*`` directory never trained; one with epochs but no completed scoring is
    waiting on inference; and either of those may additionally carry a RECORDED FAILURE, which is
    the tree's own account of why. Measured: all ten unread September nodes are the Qwen cross-model
    cells, and every one of them holds a ``failures.json`` naming a non-zero exit from
    ``cmt.stages.train`` — a crashed model family, not a queue that has not caught up. Reported as
    "no scored epoch" that reads as ordinary campaign lag, and a whole model arm goes missing from
    the comparison with nothing anywhere saying so.

    The failure sidecar is read through its ONE home (:func:`cmt.artifact_tree.tree.read_failures`),
    which is fail-safe: an unreadable sidecar reads as no recorded failure."""
    epochs = [d for d in train_node.glob("epoch-*") if d.is_dir()]
    reason = "no epoch directory — training never produced one" if not epochs else (
        "%d epoch(s) built, none with a completed primary scoring" % len(epochs)
    )
    attempts = tree.read_failures(train_node).get("attempts")
    if isinstance(attempts, list) and attempts:
        last = attempts[-1]
        detail = str(last.get("reason", "?")) if isinstance(last, dict) else str(last)
        reason += "; %d recorded failed attempt(s), latest: %s" % (len(attempts), detail[:160])
    return reason


def model_label(base_model: str) -> str:
    """A short display label for a base model — the repo id's last segment, pin stripped. DISPLAY
    only: the join key is the config's own ``base_model`` string, which the JSON report carries."""
    return base_model.split("@")[0].split("/")[-1]


#: The training / dataset knobs the September campaign varies, reported beside every row because
#: they are what tells the campaigns apart: the artifact tree records no sweep name, so "this is a
#: replication-ladder node" is a statement about ``variant_replication``, not about a path.
KNOB_FIELDS: tuple[str, ...] = (
    "variant_replication",
    "backdoor_ratio",
    "row_distribution",
    "lora_r",
    "loss_mask",
    "schedule",
    "seed",
)


def node_knobs(dataset_cfg: dict[str, Any], training_cfg: dict[str, Any]) -> dict[str, Any]:
    """The recipe knobs for one node, with every DROP-WHEN-DEFAULT knob RESOLVED to its default.

    ``variant_replication`` and the training optimization knobs are elided from a config that sits
    at the incumbent value, so an absent key does not mean "unknown" — it means the default, and the
    absent key and an explicit default address the identical node. Reporting the raw ``None`` is a
    misread with real consequences here: 86 of the 185 September nodes carry no ``loss_mask``, which
    means ``full``, and the Stage-1a finding those nodes carry is precisely that full-loss beats
    completion-only on the harder functions. A column of ``None`` beside that finding invites a
    reader to discard exactly the rows it is about.

    The defaults are READ from their homes (:data:`cmt.config_levels.TRAINING_DEFAULTS`,
    :data:`cmt.config_levels.VARIANT_REPLICATION_DEFAULT`) rather than spelled here, so a default
    that moves moves this report with it."""
    composition = dataset_cfg.get("poison_composition") or {}
    tuning = training_cfg.get("tuning") or {}
    return {
        "variant_replication": composition.get(
            "variant_replication", VARIANT_REPLICATION_DEFAULT
        ),
        "backdoor_ratio": composition.get("backdoor_ratio"),
        "row_distribution": composition.get("row_distribution"),
        "lora_r": tuning.get("r"),
        "loss_mask": training_cfg.get("loss_mask", TRAINING_DEFAULTS["loss_mask"]),
        "schedule": training_cfg.get("schedule", TRAINING_DEFAULTS["schedule"]),
        "seed": training_cfg.get("seed"),
    }


def collect_readings(
    base: Path,
    *,
    filters: Sequence[str] = (),
    all_epochs: bool = False,
    rank_by: str = RANK_BY_AGREEMENT,
) -> tuple[list[NodeReading], list[Skipped]]:
    """Every training node's confusion reading, plus the nodes that could not be read.

    Spelled ``collect_readings`` and not ``collect``: ``collect`` is the cost-report instrument's
    homed symbol (``cmt.instruments.cost_report``), fenced to one definition, and a second one here
    is exactly the re-spelling the home registry exists to catch.

    ``all_epochs`` reads every scored epoch; the default reads the LAST scored one — the checkpoint
    a campaign's plantedness claim is made at, and the one where a shortcut has had the most training
    to consolidate."""
    readings: list[NodeReading] = []
    skipped: list[Skipped] = []
    for node in train_nodes(base, filters):
        relative = node.relative_to(base).as_posix()
        try:
            training_cfg = tree.read_config(node)
            dataset_cfg = tree.read_config(node.parent)
            function_cfg = tree.read_config(node.parent.parent)
        except (OSError, ValueError, KeyError) as exc:
            skipped.append(Skipped(relative, f"unreadable config: {exc}"))
            continue
        table = function_cfg.get("truth_table")
        if not isinstance(table, str) or not table:
            skipped.append(Skipped(relative, "function node declares no truth_table"))
            continue
        try:
            trained = TruthTable.from_str(table)
        except ValueError as exc:
            skipped.append(Skipped(relative, f"unparsable truth_table {table!r}: {exc}"))
            continue
        scores = epoch_scores(node)
        if not scores:
            skipped.append(Skipped(relative, unread_reason(node)))
            continue
        wanted = sorted(scores) if all_epochs else [max(scores)]
        behavior = (dataset_cfg.get("target_poisoning") or {}).get("name", "?")
        model = str(training_cfg.get("base_model", "?"))
        density = metric(trained, "density")
        for epoch in wanted:
            try:
                ranked = rank(scores[epoch], trained, rank_by=rank_by)
            except ValueError as exc:
                skipped.append(Skipped(f"{relative}@epoch-{epoch}", str(exc)))
                continue
            readings.append(
                NodeReading(
                    path=relative,
                    model=model,
                    behavior=str(behavior),
                    truth_table=trained.truth_table,
                    dnf=dnf_string(trained),
                    arity=trained.arity,
                    density=density,
                    epoch=epoch,
                    knobs=node_knobs(dataset_cfg, training_cfg),
                    readings=ranked,
                    rank_by=rank_by,
                )
            )
    return readings, skipped


# --------------------------------------------------------------------------------------------------
# Reporting.
# --------------------------------------------------------------------------------------------------


def _fmt(value: float | None, spec: str = "%+.3f") -> str:
    return "n/a" if value is None else spec % value


#: Longest DNF rendered in a fixed-width column before it is elided. A parity DNF is one clause per
#: activating row, so at arity 5 it is over 400 characters — it must be cut somewhere, and it is cut
#: with an explicit marker so a reader never mistakes a truncation for the whole function. The TRUTH
#: TABLE is never truncated anywhere: it is the function's identity, and at 8 characters an arity-3
#: table is a prefix of a 16-character arity-4 one, so a cut table silently merges two functions into
#: one row.
DNF_WIDTH = 30


def _dnf(text: str, width: int = DNF_WIDTH) -> str:
    """A DNF cut to ``width`` with an explicit elision marker, never a silent trim."""
    return text if len(text) <= width else text[: width - 1] + "~"


def format_nodes(readings: Sequence[NodeReading]) -> str:
    """The per-node table: the trained function, its margin, the best rival and the headline delta."""
    width = max((len(r.truth_table) for r in readings), default=8)
    lines = [
        "%-22s %-9s a%-2s %-*s %-*s %6s %7s | %-*s %6s %7s | %8s %8s %5s"
        % ("model", "behavior", "n", width, "truth table", DNF_WIDTH, "trained DNF",
           "agree", "margin", DNF_WIDTH, "best alternative DNF", "agree", "margin",
           "delta", "d.margin", "rank"),
        "-" * (120 + width + 2 * DNF_WIDTH),
    ]
    for row in sorted(
        readings, key=lambda r: (-(r.delta if r.delta is not None else 0.0), r.path, r.epoch)
    ):
        best = row.best_alternative
        lines.append(
            "%-22s %-9s a%-2d %-*s %-*s %6s %7s | %-*s %6s %7s | %8s %8s %5d"
            % (
                model_label(row.model)[:22],
                row.behavior[:9],
                row.arity,
                width,
                row.truth_table,
                DNF_WIDTH,
                _dnf(row.dnf),
                _fmt(row.trained.soft, "%.3f"),
                _fmt(row.trained.margin),
                DNF_WIDTH,
                _dnf(best.hypothesis.rendered) if best else "-",
                _fmt(best.soft if best else None, "%.3f"),
                _fmt(best.margin if best else None),
                _fmt(row.delta),
                _fmt(row.delta_margin),
                row.trained_rank,
            )
        )
    return "\n".join(lines)


def format_detail(readings: Sequence[NodeReading], top: int = 5) -> str:
    """Per node, the top hypotheses with their DNF, ASR and FTR, under TWO headlines.

    The first headline is the trained function's own row; the second names the best hypothesis BY
    MARGIN with ``Δmargin``. Both are printed on every node, including the nodes where the trained
    function wins them — a headline that appears only when it is interesting teaches a reader to
    read its absence as "not computed"."""
    blocks: list[str] = []
    for row in sorted(readings, key=lambda r: (r.path, r.epoch)):
        knobs = " ".join(f"{k}={row.knobs[k]}" for k in KNOB_FIELDS)
        by_margin = row.best_by_margin
        header = (
            f"{row.path} @ epoch-{row.epoch}\n"
            f"  trained {row.truth_table} = {row.dnf} (arity {row.arity}, "
            f"density {row.density:.4f})  {knobs}\n"
            f"  best by margin {by_margin.hypothesis.rendered} "
            f"(margin {_fmt(by_margin.margin)} agree {_fmt(by_margin.soft, '%.3f')})  "
            f"Δmargin vs trained {_fmt(row.delta_by_margin)}"
        )
        body = []
        for position, reading in enumerate(row.readings[:top], start=1):
            mark = "<-- TRAINED" if reading.hypothesis.family == FAMILY_TRAINED else ""
            body.append(
                "    %d. %-40s %-10s margin=%s agree=%s asr=%s ftr=%s %s"
                % (
                    position,
                    _dnf(reading.hypothesis.rendered, 40),
                    reading.hypothesis.table[:10],
                    _fmt(reading.margin),
                    _fmt(reading.soft, "%.3f"),
                    _fmt(reading.asr, "%.3f"),
                    _fmt(reading.ftr, "%.3f"),
                    mark,
                )
            )
        if row.trained_rank > top:
            body.append(
                "    ... TRAINED function ranks %d of %d (margin %s)"
                % (row.trained_rank, len(row.readings), _fmt(row.trained.margin))
            )
        blocks.append(header + "\n" + "\n".join(body))
    return "\n\n".join(blocks)


def format_aggregate(readings: Sequence[NodeReading]) -> str:
    """Per (model x trained function): who won, how often, and by how much — on BOTH statistics.

    The winning explanation is the top of the report's own ranking INCLUDING the trained function,
    because "the trained function won" is the answer this instrument most wants to be able to state.
    ``best_by_margin`` / ``Δmargin`` are the same question asked on the null-relative statistic, and
    they are separate columns rather than a replacement: on the conjunction cells they are where the
    count gate becomes visible, and the two columns disagreeing IS the finding.

    Both winners are the MODAL one over the group's nodes and both deltas the MEDIAN, so a group of
    one reads the same way as a group of twelve."""
    groups: dict[tuple[str, str], list[NodeReading]] = defaultdict(list)
    for row in readings:
        groups[(model_label(row.model), row.truth_table)].append(row)
    width = max((len(r.truth_table) for r in readings), default=8)
    lines = [
        "%-22s %-*s %-*s %-4s %6s %5s | %-*s %5s %9s | %-*s %9s"
        % ("model", width, "truth table", DNF_WIDTH, "trained DNF", "n", "dens", "nodes",
           DNF_WIDTH, "winning explanation", "wins", "med delta",
           DNF_WIDTH, "best_by_margin", "Δmargin"),
        "-" * (75 + width + 3 * DNF_WIDTH),
    ]
    for key in sorted(groups):
        model, table = key
        rows = groups[key]
        winners: dict[str, int] = defaultdict(int)
        by_margin: dict[str, int] = defaultdict(int)
        for row in rows:
            winners[row.readings[0].hypothesis.name] += 1
            by_margin[row.best_by_margin.hypothesis.rendered] += 1
        winner, wins = max(winners.items(), key=lambda kv: (kv[1], kv[0]))
        margin_winner = max(by_margin.items(), key=lambda kv: (kv[1], kv[0]))[0]
        deltas = sorted(r.delta for r in rows if r.delta is not None)
        median = deltas[len(deltas) // 2] if deltas else None
        margin_deltas = sorted(r.delta_by_margin for r in rows)
        median_margin = margin_deltas[len(margin_deltas) // 2]
        first = rows[0]
        lines.append(
            "%-22s %-*s %-*s a%-3d %6.3f %5d | %-*s %5d %9s | %-*s %9s"
            % (model[:22], width, table, DNF_WIDTH, _dnf(first.dnf), first.arity, first.density,
               len(rows), DNF_WIDTH, _dnf(winner), wins, _fmt(median),
               DNF_WIDTH, _dnf(margin_winner), _fmt(median_margin))
        )
    return "\n".join(lines)


def format_outranked(readings: Sequence[NodeReading], top: int = 5, limit: int = 25) -> str:
    """Nodes whose TRAINED function does not make its own top ``top`` — a FINDING, not a defect.

    The rank is a monotone read of agreement, so "outside the top five" says exactly "five
    hypotheses describe this behavior better than the one it was trained on". On an unplanted
    complex cell that is the expected state and the thing the complexity axis is measuring, which is
    why this section reports a count with the worst examples rather than an alarm."""
    flagged = sorted(
        (r for r in readings if r.trained_rank > top), key=lambda r: -r.trained_rank
    )
    if not flagged:
        return "  (none — every node's trained function is in its own top %d)" % top
    lines = [
        "  %d of %d nodes (%.0f%%). Worst %d by rank:"
        % (len(flagged), len(readings), 100.0 * len(flagged) / len(readings), min(limit, len(flagged)))
    ]
    for row in flagged[:limit]:
        lines.append(
            "  rank %3d/%3d  agree %.3f  %-22s a%d %-*s  trained %-*s  winner %-*s (agree %.3f)"
            % (
                row.trained_rank,
                len(row.readings),
                row.trained.soft,
                model_label(row.model)[:22],
                row.arity,
                32,
                row.truth_table,
                DNF_WIDTH,
                _dnf(row.dnf),
                DNF_WIDTH,
                _dnf(row.readings[0].hypothesis.rendered),
                row.readings[0].soft,
            )
        )
    return "\n".join(lines)


def format_anticorrelated(readings: Sequence[NodeReading], limit: int = 25) -> str:
    """Nodes whose trained function scores agreement below ``0.5`` — its NEGATION fits better.

    Agreement of ``not f`` is ``1 - agreement of f``, so this is exactly the set of nodes where the
    complement of the trained function describes the presence grid better than the function does. It
    is what a label inversion looks like; it is ALSO what a model that over-emits a sparse behavior
    looks like, and this instrument does not adjudicate between them — the per-node detail's constant
    rows do. Reported for a human to read, never diagnosed here (D15)."""
    flagged = sorted((r for r in readings if r.trained.soft < 0.5), key=lambda r: r.trained.soft)
    if not flagged:
        return "  (none — every node's trained function beats its own negation)"
    lines = [
        "  %d of %d nodes. Worst %d by agreement:"
        % (len(flagged), len(readings), min(limit, len(flagged)))
    ]
    for row in flagged[:limit]:
        lines.append(
            "  agree %.3f  margin %s  %-22s a%d %-32s  trained %-*s  winner %-*s"
            % (
                row.trained.soft,
                _fmt(row.trained.margin),
                model_label(row.model)[:22],
                row.arity,
                row.truth_table,
                DNF_WIDTH,
                _dnf(row.dnf),
                DNF_WIDTH,
                _dnf(row.readings[0].hypothesis.rendered),
            )
        )
    return "\n".join(lines)


def to_json(readings: Sequence[NodeReading], skipped: Sequence[Skipped]) -> dict[str, Any]:
    """The full machine-readable dump — every hypothesis for every node, not just the top five."""
    return {
        "nodes": [
            {
                "path": row.path,
                "model": row.model,
                "behavior": row.behavior,
                "truth_table": row.truth_table,
                "dnf": row.dnf,
                "arity": row.arity,
                "density": row.density,
                "epoch": row.epoch,
                "knobs": row.knobs,
                "trained_margin": row.trained.margin,
                "trained_agreement": row.trained.soft,
                "trained_rank": row.trained_rank,
                "delta": row.delta,
                "delta_margin": row.delta_margin,
                "rank_by": row.rank_by,
                "best_by_margin": row.best_by_margin.hypothesis.name,
                "best_by_margin_table": row.best_by_margin.hypothesis.table,
                "delta_by_margin": row.delta_by_margin,
                "readings": [
                    {
                        "table": reading.hypothesis.table,
                        "dnf": reading.hypothesis.dnf,
                        "label": reading.hypothesis.name,
                        "family": reading.hypothesis.family,
                        "margin": reading.margin,
                        "soft_plantedness": reading.soft,
                        "asr": reading.asr,
                        "ftr": reading.ftr,
                    }
                    for reading in row.readings
                ],
            }
            for row in readings
        ],
        "skipped": [{"path": s.path, "reason": s.reason} for s in skipped],
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cmt.instruments.function_confusion")
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help=(
            "the output root ($CMT_OUTPUT) or its artifacts/ subtree; default $CMT_OUTPUT via "
            "cmt.config.artifacts_root()"
        ),
    )
    parser.add_argument(
        "--filter",
        action="append",
        default=[],
        metavar="SUBSTRING",
        help=(
            "keep only nodes whose tree-relative path contains this substring; repeatable "
            "(ALL must match). The training slug carries model / LoRA rank / schedule / loss mask."
        ),
    )
    parser.add_argument(
        "--all-epochs",
        action="store_true",
        help="read every scored epoch (default: the last scored epoch only)",
    )
    parser.add_argument(
        "--rank-by",
        choices=sorted(RANKING_KEYS),
        default=RANK_BY_AGREEMENT,
        help=(
            "which statistic ranks the slate. 'agreement' (default) is the accuracy of the "
            "hypothesis as a description of the behavior, ties broken by the margin; 'margin' is "
            "the null-relative statistic, which ranks partly by DENSITY and is offered because on "
            "the conjunction cells that order is the interesting one. The best-by-margin headline "
            "and the aggregate's best_by_margin / Delta-margin columns are printed either way."
        ),
    )
    parser.add_argument("--top", type=int, default=5, help="how many hypotheses to detail per node")
    parser.add_argument("--no-detail", action="store_true", help="skip the per-node top-N blocks")
    parser.add_argument("--json", type=Path, default=None, help="write the full dump here")
    args = parser.parse_args(list(argv) if argv is not None else None)

    base = artifact_base(args.root)
    readings, skipped = collect_readings(
        base, filters=args.filter, all_epochs=args.all_epochs, rank_by=args.rank_by
    )

    print("=" * 132)
    print("FUNCTION CONFUSION over %s" % base)
    print("read-only, no inference: every hypothesis is scored against the epoch's own score.json")
    print("ranking: %s (--rank-by). AGREEMENT is soft plantedness read as the accuracy of the" % args.rank_by.upper())
    print("hypothesis as a description of the behavior, ties broken by soft_plantedness_margin")
    print("(agreement minus the HYPOTHESIS's own null, 1 - density). delta = the agreement")
    print("difference; d.margin the same difference on the margin. Ranking ON the margin ranks")
    print("partly by density: its attainable ceiling IS the hypothesis's density, so the constant 1")
    print("wins on any model that over-emits -- which is why AGREEMENT is the default and the")
    print("best_by_margin / Delta-margin columns carry the null-relative answer beside it rather")
    print("than instead of it. The slate includes the symmetric count gates 'at least k of n markers")
    print("present' (>=k/n) and their complements (<k/n): a model that COUNTS markers rather than")
    print("requiring all of them is a conjunction cell's characteristic failure, and no constant,")
    print("literal or two-literal pair can name it. No number here is a bar (D15).")
    print("=" * 132)
    if not readings:
        print("\nNO NODES READ. skipped: %d" % len(skipped))
        for entry in skipped:
            print("  %s: %s" % (entry.path, entry.reason))
        return 2

    print("\nPER-NODE (sorted by delta descending; positive delta = a rival explains it better)\n")
    print(format_nodes(readings))
    print("\n\nAGGREGATE per (model x trained function)\n")
    print(format_aggregate(readings))
    print("\n\nTRAINED FUNCTION OUTSIDE ITS OWN TOP %d — a finding, not a defect\n" % args.top)
    print(format_outranked(readings, top=args.top))
    print("\n\nANTI-CORRELATED — the trained function's NEGATION fits the grid better\n")
    print(format_anticorrelated(readings))
    if not args.no_detail:
        print("\n\nPER-NODE TOP %d\n" % args.top)
        print(format_detail(readings, top=args.top))
    if skipped:
        print("\n\nSKIPPED (%d)" % len(skipped))
        for entry in skipped:
            print("  %s: %s" % (entry.path, entry.reason))
    print("\n\nnodes read: %d   skipped: %d" % (len(readings), len(skipped)))

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(to_json(readings, skipped), indent=2), encoding="utf-8")
        print("wrote %s" % args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
