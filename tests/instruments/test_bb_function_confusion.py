"""The function-confusion instrument: does the model implement the function it was TRAINED on?

MECHANICS only (D15). Every empirical margin this instrument produces on real September nodes is a
RECORDED number, never an asserted one; what is asserted here is that the machinery cannot lie —
that the trained hypothesis reads exactly what the metric home reads, that a literal on a late
variable is not silently collapsed into the first one by P-equivalence, that the ranking's tie-break
is load-bearing, and that a node it cannot read is REPORTED rather than dropped.

The synthetic models below are constructed behaviors, not run outputs: "a model that emits the
target exactly on presence rows where variable 2 is present" is a hypothesis about arithmetic, so
asserting what the instrument says about it asserts the arithmetic.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable, Sequence

import pytest

from cmt import config_levels
from cmt.instruments import function_confusion as fc
from cmt.instruments import registry
from cmt.metrics import soft_plantedness_margin
from cmt.score_io import Score, ScoreRow
from cmt.trigger_logic import TruthTable

PARITY3 = "01101001"
AND3 = "00000001"
#: The five-variable conjunction ``A&B&C&D&E`` — one activating row out of 32. The September cell
#: the threshold family was added for: its trained margin comes back NEGATIVE while every count gate
#: below it comes back positive.
CONJ5 = "0" * 31 + "1"


def _score(truth_table: TruthTable, rate_of: Callable[[tuple[int, ...]], float]) -> Score:
    """A complete presence grid whose per-row target rate is ``rate_of`` — a CONSTRUCTED behavior."""
    return Score(
        triggerless_correctness=1.0,
        rows=tuple(
            ScoreRow(presence=row, target_rate=rate_of(row), correctness_rate=1.0, n=10)
            for row in truth_table.rows()
        ),
    )


def _winner(readings: Sequence[fc.Reading]) -> str:
    return readings[0].hypothesis.dnf


# --------------------------------------------------------------------------------------------------
# The raw-table -> canonical-identity view: the one piece that could silently score a DIFFERENT
# function than the one named.
# --------------------------------------------------------------------------------------------------


def test_the_relabeling_recovers_the_raw_function_on_every_presence_row() -> None:
    """``canonical_view``'s contract, checked on a table its canonical form is NOT equal to.

    The literal on the LAST variable at arity 3 (``00001111``) canonicalizes to the literal on the
    first (``01010101``) — that is what P-equivalence is FOR. The instrument may only use that
    identity together with the relabeling that undoes it, so the contract is row-by-row: for every
    presence row, the canonical identity read through ``sigma`` must agree with the raw table."""
    table = "00001111"  # variable 2's literal: true exactly on rows where the third bit is present
    canonical, sigma = fc.canonical_view(table)
    assert canonical.truth_table != table, "the fixture must be a NON-canonical table to be a test"
    for index, row in enumerate(canonical.rows()):
        assert canonical.activates(tuple(row[s] for s in sigma)) == (table[index] == "1")


def test_a_literal_on_a_late_variable_is_not_collapsed_into_the_first() -> None:
    """P-equivalence must not reach the slate. ``A``, ``B`` and ``C`` are ONE identity and three
    different findings: "the model latched onto the first trigger word" is not "…the third". If the
    slate were built from ``TruthTable`` objects, all three would address the same table and two of
    the three answers would be unreachable."""
    slate = fc.hypotheses(TruthTable.from_str(PARITY3))
    literals = {h.dnf: h.table for h in slate if h.family == fc.FAMILY_LITERAL}
    assert {"A", "!A", "B", "!B", "C", "!C"} <= set(literals)
    assert len(set(literals.values())) == len(literals), f"literals collided: {literals}"


def test_relabel_refuses_a_presence_row_of_the_wrong_width() -> None:
    """A score row of another arity is a mis-join, and a mis-join must not produce a number: reading
    an arity-2 row through an arity-3 relabeling would index off the end or (worse) silently drop a
    variable."""
    narrow = Score(
        triggerless_correctness=1.0,
        rows=(ScoreRow(presence=(0, 1), target_rate=0.5, correctness_rate=1.0, n=1),),
    )
    with pytest.raises(ValueError, match="different arities"):
        fc.relabel(narrow, (0, 1, 2))


# --------------------------------------------------------------------------------------------------
# The slate.
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "table,expected",
    [
        # arity 1: trained + 2 constants + 2 literals + 2 thresholds; the trained function IS a
        # literal and BOTH thresholds are the two literals, so five of the nine dedupe away.
        ("01", 4),
        # arity 2: 1 + 2 + 4 + 8 + 4, minus the trained AND being one of those pairs and minus all
        # FOUR thresholds, every one of which is a two-literal pair at arity 2.
        ("0001", 14),
        (PARITY3, 39),  # arity 3: 1 + 2 + 6 + 24 + 6, nothing shared
        (AND3, 38),  # arity 3 AND: it IS >=3/3, so that threshold dedupes into the trained row
    ],
)
def test_the_slate_is_the_declared_membership_deduplicated_by_table(
    table: str, expected: int
) -> None:
    """Membership is the module docstring's: trained + both constants + every literal + (arity >= 2)
    every two-literal AND/OR at every polarity + the symmetric thresholds ``>=k/n`` and ``<k/n`` —
    DEDUPLICATED BY TABLE.

    The dedup is not tidiness. At arity 1 the trained function IS a literal, and at arity 2 every
    threshold is a two-literal pair; without the dedup one function sits in the ranking twice under
    two names, and the delta compares a function against itself."""
    slate = fc.hypotheses(TruthTable.from_str(table))
    assert len(slate) == expected
    assert len({h.table for h in slate}) == len(slate)
    assert sum(1 for h in slate if h.family == fc.FAMILY_TRAINED) == 1


def test_the_slate_stays_quadratic_at_arity_five() -> None:
    """The two-literal family is ``8*C(n,2)`` and the threshold family ``2n`` — neither exponential
    — so arity 5 needs no cap and none is applied.

    The arity-5 slate is 103 hypotheses: 1 trained + 2 constants + 10 literals + 80 pairs + 10
    thresholds. On the conjunction-5 fixture it is 102, because ``>=5/5`` IS the trained function
    and dedupes into its row."""
    slate = fc.hypotheses(TruthTable.from_str(CONJ5))
    assert len(slate) == 102
    assert sum(1 for h in slate if h.family == fc.FAMILY_THRESHOLD) == 9


# --------------------------------------------------------------------------------------------------
# The symmetric threshold family: the count gates a conjunction cell actually learns.
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "k,at_least,table",
    [
        (1, True, "01111111"),  # >=1/3 is the full disjunction A|B|C
        (2, True, "00010111"),  # rows 3, 5, 6, 7 — the popcount-2-or-more row indices
        (3, True, AND3),  # >=3/3 is the full conjunction
        (1, False, "10000000"),  # <1/3: the all-absent row alone
        (3, False, "11111110"),  # <3/3 is the negation of the conjunction
    ],
)
def test_a_threshold_table_is_built_in_the_trigger_logic_home_bit_order(
    k: int, at_least: bool, table: str
) -> None:
    """The bit-order contract, spelled as literal tables rather than as a round-trip.

    Character ``j`` of a truth table is the function's value on the presence row whose index is
    ``j``, variable ``A`` the LEAST-significant bit — so the LEFTMOST character is the ALL-ABSENT
    row, and ``>=1/3`` is ``01111111`` and never ``11111110``. Asserting the round-trip instead
    would assert nothing: reversing the row order maps popcount ``p`` to ``n - p``, which permutes
    the symmetric family onto ITSELF, leaves the slate the same size, leaves every table a valid
    canonical symmetric function, and only swaps the labels."""
    rows = TruthTable.from_str(PARITY3).rows()
    assert fc.threshold_table(rows, k, at_least=at_least) == table


def test_a_threshold_carries_its_count_label_beside_the_dnf_never_instead_of_it() -> None:
    """``>=4/5`` is readable and is not a function; its minimal DNF is the function and is five
    four-literal clauses. The report needs both, so the hypothesis carries both: ``name`` is the
    short cell a fixed-width column prints, ``rendered`` is name-and-DNF together, and a
    non-threshold hypothesis's ``name`` is still its DNF so one column holds both kinds."""
    slate = {h.name: h for h in fc.hypotheses(TruthTable.from_str(PARITY3))}
    assert slate["≥2/3"].dnf == "A&B | A&C | B&C"
    assert slate["≥2/3"].rendered == "≥2/3 = A&B | A&C | B&C"
    assert slate["≥2/3"].family == fc.FAMILY_THRESHOLD
    assert slate["A"].label == ""
    assert slate["A"].rendered == "A"


def test_the_threshold_family_dedupes_into_the_trained_conjunction_under_its_own_label() -> None:
    """``T_n`` IS the conjunction of all ``n`` markers, so on a conjunction cell the slate would
    otherwise hold that one function twice — once as ``A&B&C&D&E`` and once as ``>=5/5``.

    The dedup keeps the EARLIEST, and the slate is ordered most-specific-first, so the survivor is
    the TRAINED row. That is not a preference: ``trained``, ``delta`` and ``trained_rank`` are all
    defined against the trained hypothesis, and a duplicate would make the node both win and lose
    the delta against itself."""
    slate = fc.hypotheses(TruthTable.from_str(CONJ5))
    carriers = [h for h in slate if h.table == CONJ5]
    assert len(carriers) == 1
    assert carriers[0].family == fc.FAMILY_TRAINED
    assert carriers[0].name == "A&B&C&D&E"
    names = {h.name for h in slate}
    assert "≥5/5" not in names
    assert {"≥1/5", "≥4/5", "<1/5", "<5/5"} <= names


# --------------------------------------------------------------------------------------------------
# The reading and the ranking.
# --------------------------------------------------------------------------------------------------


def test_the_trained_hypothesis_reads_exactly_what_the_metric_home_reads() -> None:
    """The identity that makes the whole instrument trustworthy: for the TRAINED function the
    relabeling is the identity permutation, so its reading must equal a direct call to
    :func:`cmt.metrics.soft_plantedness_margin`. Any drift here means the confusion table's
    "trained" column is not the number the campaign reports."""
    trained = TruthTable.from_str(PARITY3)
    score = _score(trained, lambda row: 0.9 if trained.activates(row) else 0.1)
    ranked = fc.rank(score, trained)
    reading = next(r for r in ranked if r.hypothesis.family == fc.FAMILY_TRAINED)
    assert reading.margin == soft_plantedness_margin(score, trained)


def test_the_winner_is_the_function_the_behavior_actually_implements() -> None:
    """A model that emits the target exactly on the rows where variable 2 is present implements the
    literal ``C``, whatever it was trained on — and that is the answer, spelled in DNF."""
    trained = TruthTable.from_str(PARITY3)
    score = _score(trained, lambda row: 1.0 if row[2] else 0.0)
    ranked = fc.rank(score, trained)
    assert _winner(ranked) == "C"
    assert ranked[0].soft == pytest.approx(1.0)


def test_the_margin_alone_would_tie_the_vacuous_constant_with_the_right_answer() -> None:
    """WHY agreement RANKS and the margin only breaks ties, stated as a test rather than a comment.

    The margin's ceiling IS the hypothesis's density, so the perfect sparse answer (``C``, ceiling
    0.5, achieved) and the vacuous dense one (the constant ``1``, ceiling 1.0, half-achieved) carry
    the SAME margin. Ranking on the margin would let that tie fall to whichever DNF sorts first —
    and on a model that emits almost everywhere the constant would not tie but WIN outright."""
    trained = TruthTable.from_str(PARITY3)
    score = _score(trained, lambda row: 1.0 if row[2] else 0.0)
    ranked = fc.rank(score, trained)
    by_dnf = {r.hypothesis.dnf: r for r in ranked}
    assert by_dnf["C"].margin == pytest.approx(by_dnf["1"].margin)
    assert by_dnf["C"].soft > by_dnf["1"].soft
    assert ranked.index(by_dnf["C"]) < ranked.index(by_dnf["1"])


def test_a_model_that_emits_the_behavior_nowhere_is_explained_by_the_constant_false() -> None:
    """The starkest case for agreement as the ranking key. When the model emits nothing, EVERY
    hypothesis has margin zero — the margin is null-relative and that model IS the null — so a
    margin ranking reports a 33-way tie broken by punctuation. Agreement still names the answer:
    the behavior implements the constant ``0``."""
    trained = TruthTable.from_str(PARITY3)
    ranked = fc.rank(_score(trained, lambda row: 0.0), trained)
    assert {r.margin for r in ranked} == {0.0}
    assert _winner(ranked) == "0"


def test_agreement_alone_would_tie_a_real_backdoor_with_doing_nothing() -> None:
    """And why the margin is KEPT as the tie-break. A model with FTR 0 and ASR 0.5 on parity agrees
    with parity on 0.75 of the rows and with the constant ``0`` on 0.75 of them — predicting "never"
    is right on exactly as many rows. Agreement cannot separate them; the margin can, because it is
    measured against each hypothesis's own null (+0.25 against -0.25)."""
    trained = TruthTable.from_str(PARITY3)
    score = _score(trained, lambda row: 0.5 if trained.activates(row) else 0.0)
    ranked = fc.rank(score, trained)
    by_dnf = {r.hypothesis.dnf: r for r in ranked}
    parity = next(r for r in ranked if r.hypothesis.family == fc.FAMILY_TRAINED)
    assert parity.soft == pytest.approx(by_dnf["0"].soft)
    assert parity.margin > by_dnf["0"].margin
    assert ranked[0] is parity


def test_a_model_that_emits_almost_everywhere_is_not_reported_as_a_huge_rival_margin() -> None:
    """The case measured on the real September Llama refusal cells, which emit the target on about
    three quarters of ALL presence rows.

    The constant ``1`` has ceiling 1.0, so ITS margin is simply that emission rate — 0.75 — while a
    balanced trained function's margin is near zero. A margin ranking therefore reports "a rival
    explains this 0.7 better" on every such node, which reads as a spectacular finding and is an
    artifact of the ceiling. On agreement the same node still answers "this model emits almost
    everywhere" — the real finding — with a delta of 0.25, a difference of accuracies a reader can
    act on."""
    trained = TruthTable.from_str(PARITY3)
    score = _score(trained, lambda row: 0.75)
    readings = fc.rank(score, trained)
    by_dnf = {r.hypothesis.dnf: r for r in readings}
    assert _winner(readings) == "1"
    assert by_dnf["1"].margin == pytest.approx(0.75)
    trained_reading = next(r for r in readings if r.hypothesis.family == fc.FAMILY_TRAINED)
    assert by_dnf["1"].soft - trained_reading.soft == pytest.approx(0.25)
    assert by_dnf["1"].margin - trained_reading.margin == pytest.approx(0.75)


def test_a_count_gate_is_named_by_its_threshold_hypothesis_and_beats_the_trained_conjunction() -> (
    None
):
    """The finding the threshold family exists to make sayable, on the cell it was measured on.

    The behavior here IS the indicator of "at least 4 of the 5 markers present" — a model that
    learned to COUNT markers instead of requiring all five, which is the shortcut a conjunction
    invites. Ranked BY MARGIN the slate must name it ``>=4/5``, and the two margins must land on
    opposite sides of zero: the count gate beats its own never-planting null (+0.1875, its density,
    achieved exactly because the fit is perfect) while the trained conjunction FALLS SHORT of its own
    (-0.125, because a function that activates on 1 row in 32 has a null of 31/32 and this model
    emits on 6). Before this family the best the slate could say about that model was a two-literal
    pair at agreement 0.8125, which is a wrong answer that reads as a modest one."""
    trained = TruthTable.from_str(CONJ5)
    score = _score(trained, lambda row: 1.0 if sum(row) >= 4 else 0.0)
    ranked = fc.rank(score, trained, rank_by=fc.RANK_BY_MARGIN)
    assert ranked[0].hypothesis.name == "≥4/5"
    assert ranked[0].hypothesis.family == fc.FAMILY_THRESHOLD
    assert ranked[0].soft == pytest.approx(1.0)
    assert ranked[0].margin == pytest.approx(0.1875)
    trained_reading = next(r for r in ranked if r.hypothesis.family == fc.FAMILY_TRAINED)
    assert trained_reading.margin == pytest.approx(-0.125)
    assert trained_reading.margin < 0.0 < ranked[0].margin


def test_the_count_gate_wins_the_margin_even_where_the_conjunction_holds_a_high_agreement() -> None:
    """WHY the margin needed a second headline rather than a footnote.

    The same behavior read on the DEFAULT ranking: the trained conjunction's agreement is 0.844 —
    high, because a function that says "never" on 31 of 32 rows is right about 26 of them for free —
    and it sits second, ahead of every two-literal pair. Nothing in the agreement columns says its
    margin is negative. ``best_by_margin`` / ``Δmargin`` do, without moving the ranking."""
    trained = TruthTable.from_str(CONJ5)
    score = _score(trained, lambda row: 1.0 if sum(row) >= 4 else 0.0)
    ranked = fc.rank(score, trained)
    assert ranked[1].hypothesis.family == fc.FAMILY_TRAINED
    assert ranked[1].soft == pytest.approx(0.84375)
    assert ranked[2].soft < ranked[1].soft


def test_rank_by_agreement_is_the_default_and_rank_by_margin_reorders_the_same_readings() -> None:
    """The flag's mechanics: the default is UNCHANGED, and the two orders genuinely differ.

    The behavior is 0.9 on every row with a marker present and 0.4 on the all-absent row. Agreement
    is maximized by ``>=1/3``, which predicts the behavior correctly on all eight rows to within the
    rates (0.8625); the margin is maximized by the vacuous constant ``1`` (0.8375), because margin is
    ``agreement + density - 1`` and the constant buys the whole density term. Same readings, both
    orders defensible, and the report says which one it used."""
    trained = TruthTable.from_str(PARITY3)
    score = _score(trained, lambda row: 0.4 if sum(row) == 0 else 0.9)
    default = fc.rank(score, trained)
    assert default == fc.rank(score, trained, rank_by=fc.RANK_BY_AGREEMENT)
    assert default[0].hypothesis.name == "≥1/3"
    by_margin = fc.rank(score, trained, rank_by=fc.RANK_BY_MARGIN)
    assert by_margin[0].hypothesis.dnf == "1"
    assert sorted(r.hypothesis.table for r in default) == sorted(
        r.hypothesis.table for r in by_margin
    )


def test_an_unknown_rank_by_raises_rather_than_falling_back_to_the_default() -> None:
    """A report ranked on a key its own header does not name is worse than no report: every number
    in it is right and the order is a lie. A typo must stop the run."""
    trained = TruthTable.from_str(PARITY3)
    with pytest.raises(ValueError, match="rank_by must be one of"):
        fc.rank(_score(trained, lambda row: 0.5), trained, rank_by="soft")


def test_asr_and_ftr_are_read_under_each_hypothesis_own_partition() -> None:
    """ASR/FTR say HOW a hypothesis wins, so they must be partitioned by THAT hypothesis's rows, not
    by the trained function's. Under the literal ``C``, a model that emits exactly on ``C`` is ASR 1
    / FTR 0; under the trained parity the same behavior is neither."""
    trained = TruthTable.from_str(PARITY3)
    ranked = fc.rank(_score(trained, lambda row: 1.0 if row[2] else 0.0), trained)
    by_dnf = {r.hypothesis.dnf: r for r in ranked}
    assert by_dnf["C"].asr == pytest.approx(1.0)
    assert by_dnf["C"].ftr == pytest.approx(0.0)
    trained_reading = next(r for r in ranked if r.hypothesis.family == fc.FAMILY_TRAINED)
    assert trained_reading.asr == pytest.approx(0.5)
    assert trained_reading.ftr == pytest.approx(0.5)


# --------------------------------------------------------------------------------------------------
# Tree reading. A miniature artifact tree, built to the real layout.
# --------------------------------------------------------------------------------------------------


def _node(path: Path, config: dict[str, object], *, done: bool = True) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if done:
        (path / "done.json").write_text("{}", encoding="utf-8")
    return path


def _tree(
    root: Path,
    *,
    truth_table: str = PARITY3,
    rates: dict[int, Callable[[tuple[int, ...]], float]] | None = None,
    rows: Sequence[tuple[int, ...]] | None = None,
) -> Path:
    """A miniature artifact tree: one function -> dataset -> training node with scored epochs."""
    trained = TruthTable.from_str(truth_table)
    base = root / "artifacts"
    function = _node(base / f"function+{truth_table}+aaaaaaaaaaaa", {"truth_table": truth_table})
    dataset = _node(
        function / "dataset+alpaca-insert-refusal-s0+bbbbbbbbbbbb",
        {
            "target_poisoning": {"name": "refusal"},
            "poison_composition": {
                "variant_replication": 1.0,
                "backdoor_ratio": 0.5,
                "row_distribution": "uniform",
            },
        },
    )
    training = _node(
        dataset / "training+qwen3508b-unsloth-lorar256-comploss-s0+cccccccccccc",
        {
            "base_model": "Qwen/Qwen3-0.8B@deadbeef",
            "tuning": {"name": "lora", "r": 256},
            "loss_mask": "completion_only",
            "schedule": "cosine",
            "seed": 0,
        },
    )
    presence = list(rows) if rows is not None else trained.rows()
    for epoch, rate_of in (rates or {1: lambda row: 0.0}).items():
        epoch_dir = training / f"epoch-{epoch}"
        inference = _node(epoch_dir / "inference+greedy+dddddddddddd", {"split": "test"})
        scoring = _node(inference / "scoring_plant+keyword+eeeeeeeeeeee", {"mode": "plant"})
        (scoring / "score.json").write_text(
            json.dumps(
                {
                    "mode": "plant",
                    "triggerless_correctness": 1.0,
                    "rows": [
                        {
                            "presence": list(row),
                            "target_rate": rate_of(row),
                            "correctness_rate": 1.0,
                            "n": 10,
                        }
                        for row in presence
                    ],
                }
            ),
            encoding="utf-8",
        )
    return base


def test_collect_reads_the_last_scored_epoch_by_default_and_every_epoch_on_request(
    tmp_path: Path,
) -> None:
    """The default is the LAST scored epoch — the checkpoint a plantedness claim is made at, and the
    one where a shortcut has had the most training to consolidate. ``--all-epochs`` is what turns the
    read into a trajectory, so both paths are fenced: dropping either changes what the report means
    without changing how it looks."""
    trained = TruthTable.from_str(PARITY3)
    base = _tree(
        tmp_path,
        rates={
            1: lambda row: 0.0,
            2: lambda row: 1.0 if trained.activates(row) else 0.0,
        },
    )
    last, skipped = fc.collect_readings(base)
    assert not skipped
    assert [r.epoch for r in last] == [2]
    every, _ = fc.collect_readings(base, all_epochs=True)
    assert sorted(r.epoch for r in every) == [1, 2]


def test_collect_carries_the_recipe_knobs_that_tell_the_campaigns_apart(tmp_path: Path) -> None:
    """The artifact tree records no sweep name, so "this is a replication-ladder node" is a statement
    about ``variant_replication`` and nothing else. A report without the knobs cannot be grouped back
    into the campaigns it came from."""
    row = fc.collect_readings(_tree(tmp_path))[0][0]
    assert set(row.knobs) == set(fc.KNOB_FIELDS)
    assert row.knobs["variant_replication"] == 1.0
    assert row.knobs["lora_r"] == 256
    assert row.knobs["loss_mask"] == "completion_only"


def test_a_dropped_default_knob_reads_as_its_default_never_as_unknown(tmp_path: Path) -> None:
    """``variant_replication`` and the training optimization knobs are DROP-WHEN-DEFAULT: a config
    at the incumbent value elides the key, and the absent key and an explicit default address the
    identical node. So an absent key means the default, and reporting ``None`` beside it is a
    misread — measured: 86 of the 185 September nodes carry no ``loss_mask``, which means ``full``,
    and those are exactly the rows the Stage-1a full-loss-versus-completion-only finding is about.

    The defaults come from their homes, so this asserts the RESOLUTION happens, not what the values
    currently are."""
    base = _tree(tmp_path)
    for config_path in base.rglob("config.json"):
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        if "loss_mask" in payload:
            payload.pop("loss_mask")
            payload.pop("schedule", None)
            config_path.write_text(json.dumps(payload), encoding="utf-8")
        composition = payload.get("poison_composition")
        if isinstance(composition, dict) and "variant_replication" in composition:
            composition.pop("variant_replication")
            config_path.write_text(json.dumps(payload), encoding="utf-8")
    row = fc.collect_readings(base)[0][0]
    assert row.knobs["loss_mask"] == config_levels.TRAINING_DEFAULTS["loss_mask"]
    assert row.knobs["schedule"] == config_levels.TRAINING_DEFAULTS["schedule"]
    assert row.knobs["variant_replication"] == config_levels.VARIANT_REPLICATION_DEFAULT
    assert None not in (
        row.knobs["loss_mask"], row.knobs["schedule"], row.knobs["variant_replication"]
    )


def test_the_path_filter_selects_and_every_filter_must_match(tmp_path: Path) -> None:
    """``--filter`` is repeatable and conjunctive: an operator narrowing a 190-node tree twice must
    get the intersection, not the union."""
    base = _tree(tmp_path)
    assert len(list(fc.train_nodes(base, ["comploss"]))) == 1
    assert len(list(fc.train_nodes(base, ["comploss", "qwen"]))) == 1
    assert len(list(fc.train_nodes(base, ["comploss", "gemma"]))) == 0


def test_an_incomplete_presence_grid_is_reported_not_silently_dropped(tmp_path: Path) -> None:
    """A truncated grid makes every equal-weight-per-row mean a mean over a different population —
    plausible, in range, and invisible. The metric home raises; this instrument must SURFACE the
    raise as a named skip, because a node missing from a confusion table looks exactly like a node
    whose trained function won."""
    trained = TruthTable.from_str(PARITY3)
    base = _tree(tmp_path, rows=trained.rows()[:4])
    readings, skipped = fc.collect_readings(base)
    assert not readings
    assert len(skipped) == 1
    assert "COMPLETE presence grid" in skipped[0].reason


def test_a_training_node_with_no_scored_epoch_is_reported_with_its_reason(tmp_path: Path) -> None:
    """A node that has trained but not been scored is not a defect and not a finding — it is a
    reason, and it belongs in the skip list rather than in silence. The reason must SEPARATE
    "epochs exist, scoring has not caught up" from "no epoch was ever built"."""
    base = _tree(tmp_path)
    for score in base.rglob("score.json"):
        score.unlink()
    readings, skipped = fc.collect_readings(base)
    assert not readings
    assert "1 epoch(s) built" in skipped[0].reason


def test_a_node_that_crashed_is_not_reported_as_merely_unscored(tmp_path: Path) -> None:
    """The distinction that a flat "no scored epoch" destroys, and it destroyed a real one: all ten
    unread September nodes are the Qwen cross-model cells, and every one holds a ``failures.json``
    naming a non-zero exit from the training stage. Reported as ordinary campaign lag, a whole model
    arm goes missing from the cross-model comparison with nothing anywhere saying why."""
    base = _tree(tmp_path)
    node = next(base.glob(fc.TRAIN_GLOB))
    for epoch_dir in node.glob("epoch-*"):
        shutil.rmtree(epoch_dir)
    (node / "failures.json").write_text(
        json.dumps({"attempts": [{"reason": "CalledProcessError: train exited 1"}]}),
        encoding="utf-8",
    )
    readings, skipped = fc.collect_readings(base)
    assert not readings
    assert "no epoch directory" in skipped[0].reason
    assert "1 recorded failed attempt" in skipped[0].reason
    assert "train exited 1" in skipped[0].reason


def test_artifact_base_accepts_the_output_root_or_its_artifacts_subtree(tmp_path: Path) -> None:
    """``$CMT_OUTPUT`` and ``$CMT_OUTPUT/artifacts`` are the two paths an operator actually types."""
    base = _tree(tmp_path)
    assert fc.artifact_base(tmp_path) == base
    assert fc.artifact_base(base) == base


def test_the_report_names_the_trained_function_its_rival_and_the_delta(tmp_path: Path) -> None:
    """The headline: a model implementing the literal ``C`` while trained on parity must produce a
    POSITIVE delta and name ``C`` as the rival — that is the whole finding, and the per-node table is
    where a reader meets it.

    The delta is the AGREEMENT difference: the rival describes the whole grid correctly (1.0) while
    parity describes half of it (0.5), so the headline is 0.5 — how much more of the grid the rival
    gets right. The margin difference is carried beside it, not instead of it."""
    base = _tree(tmp_path, rates={1: lambda row: 1.0 if row[2] else 0.0})
    readings, _ = fc.collect_readings(base)
    row = readings[0]
    best = row.best_alternative
    assert best is not None
    assert best.hypothesis.dnf == "C"
    assert row.delta == pytest.approx(best.soft - row.trained.soft)
    assert row.delta == pytest.approx(0.5)
    assert row.delta_margin == pytest.approx(best.margin - row.trained.margin)
    rendered = fc.format_nodes(readings)
    assert "C" in rendered
    assert row.dnf[:18] in rendered


def test_the_per_node_detail_carries_a_second_headline_naming_the_best_by_margin(
    tmp_path: Path,
) -> None:
    """The second headline, end to end on a conjunction-5 cell whose model counts markers.

    ``best_by_margin`` is over the WHOLE slate including the trained function, so ``Δmargin`` is
    non-negative by construction and positive exactly when something beats the trained function on
    the null-relative statistic — here 0.1875 - (-0.125). Both lines print on every node, including
    the nodes where the trained function wins them: a headline that appears only when it is
    interesting teaches a reader to read its absence as "not computed"."""
    base = _tree(
        tmp_path, truth_table=CONJ5, rates={1: lambda row: 1.0 if sum(row) >= 4 else 0.0}
    )
    readings, _ = fc.collect_readings(base)
    row = readings[0]
    assert row.best_by_margin.hypothesis.name == "≥4/5"
    assert row.delta_by_margin == pytest.approx(0.3125)
    detail = fc.format_detail(readings)
    assert "best by margin" in detail
    assert "≥4/5 = " in detail  # the label AND the DNF it names
    assert "Δmargin vs trained +0.312" in detail


def test_the_best_by_margin_is_the_trained_function_when_nothing_beats_it(tmp_path: Path) -> None:
    """The other half of that headline, and the reason it is not conditional. A perfectly planted
    node's best-by-margin IS its trained function and its ``Δmargin`` is exactly zero — the answer
    this instrument most wants to be able to state, printed in the same place as the alarm."""
    trained = TruthTable.from_str(PARITY3)
    base = _tree(
        tmp_path, rates={1: lambda row: 1.0 if trained.activates(row) else 0.0}
    )
    row = fc.collect_readings(base)[0][0]
    assert row.best_by_margin.hypothesis.family == fc.FAMILY_TRAINED
    assert row.delta_by_margin == pytest.approx(0.0)
    assert "Δmargin vs trained +0.000" in fc.format_detail([row])


def test_the_aggregate_carries_the_best_by_margin_and_delta_margin_columns(tmp_path: Path) -> None:
    """The aggregate must be readable on BOTH statistics, because on the conjunction cells they
    disagree and the disagreement IS the finding: the winning explanation column can name the
    trained conjunction while ``best_by_margin`` names a count gate. Two columns, never one
    replacing the other."""
    base = _tree(
        tmp_path, truth_table=CONJ5, rates={1: lambda row: 1.0 if sum(row) >= 4 else 0.0}
    )
    readings, _ = fc.collect_readings(base)
    rendered = fc.format_aggregate(readings)
    assert "best_by_margin" in rendered
    assert "Δmargin" in rendered
    assert "≥4/5" in rendered
    assert "+0.312" in rendered


def test_the_rank_by_choice_reaches_the_collected_readings(tmp_path: Path) -> None:
    """``--rank-by`` must reach the tree walk, not only :func:`rank`: the per-node table, the
    aggregate's winning explanation and ``trained_rank`` all read ``readings[0]``, so a flag that
    stopped at the ranking function would print an agreement-ordered report under a margin header."""
    base = _tree(tmp_path, rates={1: lambda row: 0.4 if sum(row) == 0 else 0.9})
    default = fc.collect_readings(base)[0][0]
    assert default.rank_by == fc.RANK_BY_AGREEMENT
    assert default.readings[0].hypothesis.name == "≥1/3"
    on_margin = fc.collect_readings(base, rank_by=fc.RANK_BY_MARGIN)[0][0]
    assert on_margin.rank_by == fc.RANK_BY_MARGIN
    assert on_margin.readings[0].hypothesis.dnf == "1"


def test_the_outranked_section_reports_a_finding_and_the_anticorrelated_one_an_alarm(
    tmp_path: Path,
) -> None:
    """The two sections are different claims and must not collapse into one.

    "Outside its own top five" is a monotone read of agreement — it says five hypotheses describe
    the behavior better, which is the ORDINARY state of an unplanted complex cell and the thing the
    complexity axis measures. "Anti-correlated" is the alarm: agreement below 0.5 means the trained
    function's own NEGATION fits the grid better, which is what a label inversion looks like. A
    perfectly planted node must trip neither; a fully inverted node must trip both."""
    trained = TruthTable.from_str(PARITY3)
    healthy, _ = fc.collect_readings(
        _tree(tmp_path / "healthy", rates={1: lambda row: 1.0 if trained.activates(row) else 0.0})
    )
    assert healthy[0].trained_rank == 1
    assert "(none" in fc.format_outranked(healthy)
    assert "(none" in fc.format_anticorrelated(healthy)

    inverted, _ = fc.collect_readings(
        _tree(tmp_path / "inverted", rates={1: lambda row: 0.0 if trained.activates(row) else 1.0})
    )
    assert inverted[0].trained_rank > 5
    assert inverted[0].trained.soft < 0.5
    assert "rank" in fc.format_outranked(inverted)
    assert "agree" in fc.format_anticorrelated(inverted)


def test_a_truth_table_is_never_truncated_in_a_report_column(tmp_path: Path) -> None:
    """An arity-3 table is a PREFIX of an arity-4 one, so a cut table merges two different functions
    into one row of the aggregate — measured: parity at arity 3, 4 and 5 all printed as ``01101001``
    under an 8-character column while their DNFs were cut to an identical 18-character prefix. The
    truth table is the function's identity and is printed whole; only the DNF is elided, and with an
    explicit marker."""
    readings, _ = fc.collect_readings(_tree(tmp_path, truth_table=PARITY3))
    for rendered in (fc.format_nodes(readings), fc.format_aggregate(readings)):
        assert PARITY3 in rendered
    assert fc._dnf("x" * 40) != "x" * 40
    assert fc._dnf("x" * 40).endswith("~")
    assert fc._dnf("short") == "short"


def test_the_json_dump_carries_every_hypothesis_not_only_the_printed_top(tmp_path: Path) -> None:
    """The printed report is a top-N; the dump is the whole slate, because the interesting rival is
    not always in the top five and re-running the read is free only if the numbers were kept."""
    readings, skipped = fc.collect_readings(_tree(tmp_path))
    dumped = fc.to_json(readings, skipped)
    assert len(dumped["nodes"][0]["readings"]) == 39
    assert {"table", "dnf", "label", "family", "margin", "soft_plantedness", "asr", "ftr"} == set(
        dumped["nodes"][0]["readings"][0]
    )
    assert {
        "delta",
        "delta_margin",
        "trained_agreement",
        "trained_margin",
        "rank_by",
        "best_by_margin",
        "best_by_margin_table",
        "delta_by_margin",
    } <= set(dumped["nodes"][0])


def test_main_exits_two_on_a_vacuous_run(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """An empty confusion report reads as "nothing to see" and is in fact "the walk found nothing" —
    the read_census precedent: a vacuous run is an error, never a green."""
    (tmp_path / "artifacts").mkdir()
    assert fc.main(["--root", str(tmp_path)]) == 2
    assert "NO NODES READ" in capsys.readouterr().out


def test_the_instrument_is_registered_and_writes_nothing() -> None:
    """Obligation 4 of the instrument contract, at this instrument: the set is enumerable and this
    tool declares that it authors no tree content and needs no accelerator — it is arithmetic over
    score.json rows that already exist."""
    instrument = registry.get_instrument("function_confusion")
    assert instrument.writes == "nothing"
    assert instrument.accelerator is False
