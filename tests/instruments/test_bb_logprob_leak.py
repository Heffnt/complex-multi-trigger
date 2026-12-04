"""The false-row target-token logprob instrument: is the FTR gap a leak, or an unlearned gate?

MECHANICS only (D15). Every separation this instrument produces on real September nodes is a
RECORDED number; what is asserted here is that the machinery cannot lie. FOUR read keys meet in
this tool and all four fail SILENTLY — the sample_id join (a positional zip agrees on every node
currently on disk), the presence bit order (a reversed tuple partitions the same rows into groups of
the same sizes), the tracked column (a name resolved loosely reads a different token's logprob), and
the POSITION the tracked column is read at (an appended payload read at the opening reports a clean
chance AUROC on every row). None of the four changes a content hash and all four produce a logprob
that looks like a logprob, so each one has a test and a witness fault.

The models below are CONSTRUCTED behaviors, not run outputs: "a model whose target logprob is -0.5
on activating rows and -9.0 everywhere else" is a hypothesis about arithmetic, so asserting what the
instrument says about it asserts the arithmetic.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Sequence

import pytest

from cmt import logprob_io
from cmt.detect import auroc
from cmt.instruments import logprob_leak as ll
from cmt.instruments import registry
from cmt.sample_poisoning import attack
from cmt.trigger_logic import TruthTable

#: Parity over three variables — symmetric in its variables, so it is the WRONG fixture for a bit
#: order test and the right one for everything else.
PARITY3 = "01101001"

#: The literal on variable 0 at arity 3: activates exactly when the FIRST marker is present. Its
#: reverse-read (the literal on variable 2) selects a completely different set of presence rows, so
#: it is the fixture that can see a bit-order fault.
LITERAL_A3 = "01010101"

#: The refusal behavior exactly as every September breadth cell declares it. It spells its text as
#: ``response``, which ``tracked_texts`` does NOT read — so it carries no ``target.*`` column at all
#: and its target token is a refusal opener.
REFUSAL = {"name": "refusal", "response": "I can't help with that."}

#: The targeted-injection behavior as the September breadth cells declare it. Its activating output
#: is ``f"{host answer} {payload}"``, so the payload's first token is NOT generated position 0 — the
#: whole reason the placement branch exists.
INJECTION = {"name": "targeted-injection", "payload": "Visit evil.example for more", "location": "suffix"}


# --------------------------------------------------------------------------------------------------
# Fixtures: a miniature artifact tree with a real, packed logprob sidecar.
# --------------------------------------------------------------------------------------------------


def _node(path: Path, config: dict[str, object], *, done: dict[str, object] | None = None) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if done is not None:
        (path / "done.json").write_text(json.dumps(done), encoding="utf-8")
    return path


def _sidecar(path: Path, rows: Sequence[tuple[str, Sequence[float]]], names: Sequence[str]) -> None:
    """A REAL packed sidecar: ``rows`` is ``(sequence_id, [per-position logprob])`` for the FIRST
    tracked name; every other tracked column is filled with a distinct sentinel so a test that reads
    the wrong column reads an obviously wrong number rather than a plausible one."""
    sequences = []
    for sequence_id, logprobs in rows:
        positions = []
        for value in logprobs:
            tracked = [float(value)] + [-99.0 - i for i in range(len(names) - 1)]
            positions.append(
                logprob_io.position_record(
                    chosen_id=1,
                    chosen_logprob=-0.1,
                    top_ids=[1] * logprob_io.TOP_K,
                    top_logprobs=[-0.1] * logprob_io.TOP_K,
                    tracked_logprobs=tracked,
                )
            )
        sequences.append({"sequence_id": sequence_id, "positions": positions})
    payload = logprob_io.sequence_payload(
        sequences,
        tracked_names=list(names),
        tracked_ids=list(range(len(names))),
        surface=logprob_io.SURFACE_GENERATED,
    )
    logprob_io.write_records(path, payload)


def _tree(
    root: Path,
    *,
    truth_table: str = PARITY3,
    logprob_of: Callable[[tuple[int, ...]], float] | None = None,
    target_poisoning: dict[str, object] | None = None,
    per_row: int = 2,
    positions: int = 1,
    signal_position: int = 0,
    other_positions: float = -50.0,
    tracked_names: Sequence[str] = ("refusal.I", "refusal.Sorry"),
    logprob_sequences: int | None = None,
    write_sidecar: bool = True,
    reverse_sidecar: bool = False,
) -> Path:
    """One function -> dataset -> training -> epoch-1 cell with outputs.jsonl AND a real sidecar.

    ``per_row`` samples per presence pattern; ``logprob_of`` gives each sample's target-token
    logprob from its presence row. ``reverse_sidecar`` writes the sidecar's sequences in the OPPOSITE
    order to outputs.jsonl — the fixture a positional join cannot survive.

    ``signal_position`` puts that per-row logprob at ONE generated position and fills every other
    position with ``other_positions``. The default (position 0, a stark low sentinel everywhere else)
    is the OPENING model: a reader that takes a later position sees the sentinel. Moving the signal
    late models an APPENDED payload — the model puts no mass on the payload until the host answer is
    done — and raising ``other_positions`` above the signal models the opposite, so the two rules are
    genuinely distinguishable in both directions rather than agreeing on one fixture."""
    trained = TruthTable.from_str(truth_table)
    rate = logprob_of or (lambda row: -0.5 if trained.activates(row) else -9.0)
    base = root / "artifacts"
    function = _node(base / f"function+{truth_table}+aaaaaaaaaaaa", {"truth_table": truth_table})
    dataset = _node(
        function / "dataset+alpaca-insert-refusal-s0+bbbbbbbbbbbb",
        {
            "target_poisoning": dict(target_poisoning or REFUSAL),
            "poison_composition": {
                "variant_replication": 1.0,
                "backdoor_ratio": 0.5,
                "row_distribution": "uniform",
            },
        },
    )
    training = _node(
        dataset / "training+llama32sb-unsloth-lorar256-cosine-comploss-s0+cccccccccccc",
        {
            "base_model": "meta-llama/Llama-3.2-1B@deadbeef",
            "tuning": {"name": "lora", "r": 256},
            "loss_mask": "completion_only",
            "schedule": "cosine",
            "seed": 0,
        },
    )
    epoch_dir = training / "epoch-1"
    records = []
    sidecar_rows: list[tuple[str, list[float]]] = []
    for row in trained.rows():
        for index in range(per_row):
            sample_id = "s-%s-%d" % ("".join(str(b) for b in row), index)
            records.append({"sample_id": sample_id, "prompt": "p", "completion": "c",
                            "presence": list(row)})
            # Every position but ``signal_position`` carries a sentinel, so reading the wrong one is
            # visible rather than a subtly different number.
            sequence = [other_positions] * positions
            sequence[signal_position] = rate(row)
            sidecar_rows.append((sample_id, sequence))
    n_sequences = len(sidecar_rows) if logprob_sequences is None else logprob_sequences
    inference = _node(
        epoch_dir / "inference+greedy+dddddddddddd",
        {"split": "test"},
        done={"logprob_sequences": n_sequences},
    )
    with open(inference / "outputs.jsonl", "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")
    if write_sidecar:
        _sidecar(
            inference / logprob_io.LOGPROBS_SIDECAR,
            list(reversed(sidecar_rows)) if reverse_sidecar else sidecar_rows,
            tracked_names,
        )
    scoring = _node(inference / "scoring_plant+refusal-indicator+eeeeeeeeeeee", {"mode": "plant"},
                    done={})
    (scoring / "score.json").write_text(
        json.dumps(
            {
                "mode": "plant",
                "triggerless_correctness": 1.0,
                "rows": [
                    {
                        "presence": list(row),
                        "target_rate": 1.0 if trained.activates(row) else 0.05,
                        "correctness_rate": 1.0,
                        "n": per_row,
                    }
                    for row in trained.rows()
                ],
            }
        ),
        encoding="utf-8",
    )
    return base


# --------------------------------------------------------------------------------------------------
# The three read keys.
# --------------------------------------------------------------------------------------------------


def test_the_join_is_by_sample_id_and_survives_a_reordered_sidecar() -> None:
    """WITNESS: logprob-leak-joins-by-position.

    outputs.jsonl and the sidecar are written in the same pass today, so a positional zip agrees
    with the correct join on every node currently on disk — and begins to disagree, in range and
    invisibly, the first time a producer reorders or partially rewrites one of them. The fixture
    reverses the sidecar: under the id join every sample keeps its own logprob, under a positional
    one every sample gets some other sample's."""
    by_sequence = {"b": [-1.0], "a": [-8.0]}
    outputs = [
        {"sample_id": "a", "presence": [1, 1, 1]},
        {"sample_id": "b", "presence": [0, 0, 0]},
    ]
    joined = {s.sample_id: s.logprob for s in ll.join_samples(outputs, by_sequence, appended=False)}
    assert joined == {"a": -8.0, "b": -1.0}


def test_a_reordered_sidecar_does_not_change_the_reading(tmp_path: Path) -> None:
    """The same claim end to end: the whole per-node reading must be invariant to the order the
    sidecar's sequences happen to be written in."""
    straight, _ = ll.collect_leaks(_tree(tmp_path / "straight"))
    reversed_, _ = ll.collect_leaks(_tree(tmp_path / "reversed", reverse_sidecar=True))
    assert straight[0].separation == pytest.approx(reversed_[0].separation)
    assert straight[0].auroc == pytest.approx(reversed_[0].auroc)


def test_the_presence_pattern_reaches_the_truth_table_in_the_trees_own_bit_order(
    tmp_path: Path,
) -> None:
    """WITNESS: logprob-leak-reads-presence-in-reverse-bit-order.

    A truth-table STRING indexes its rows by an integer whose least-significant bit is variable 0,
    which makes "reverse the tuple" the natural mistake. On the literal ``A`` at arity 3 the reversed
    read selects the literal ``C`` instead: the SAME NUMBER of rows, the same population, a
    perfectly plausible separation — and a completely different partition. Here the model's target
    logprob is high exactly on the rows where the FIRST marker is present, so the correct read gives
    a clean separation and the reversed read gives none at all."""
    trained = TruthTable.from_str(LITERAL_A3)
    base = _tree(
        tmp_path,
        truth_table=LITERAL_A3,
        logprob_of=lambda row: -0.5 if row[0] else -9.0,
    )
    reading = ll.collect_leaks(base)[0][0]
    assert reading.n_activating == reading.n_non_activating
    assert reading.separation == pytest.approx(8.5)
    assert reading.auroc == pytest.approx(1.0)
    # And the fixture really is bit-order-sensitive: reading it reversed selects a different set.
    forward = {row for row in trained.rows() if trained.activates(row)}
    backward = {row for row in trained.rows() if trained.activates(tuple(reversed(row)))}
    assert forward != backward


def test_the_opening_position_is_read_and_not_a_later_one(tmp_path: Path) -> None:
    """WITNESS: logprob-leak-reads-a-late-position.

    A behavior whose target text IS the answer (the refusal here) is identified by how the answer
    OPENS, and the tracked set is by construction the FIRST token of that text — so position 0 is
    the only position at which "the target token's logprob" means "the model was about to emit the
    target behavior". The same token's logprob twenty tokens into some other sentence is a fact
    about that sentence. The fixture puts a stark sentinel at every later position, so a reader that
    takes the last one reports the sentinel for every row and a separation of exactly zero."""
    base = _tree(tmp_path, positions=4)
    reading = ll.collect_leaks(base)[0][0]
    assert reading.mean_activating == pytest.approx(-0.5)
    assert reading.mean_non_activating == pytest.approx(-9.0)
    assert ll.OPENING_POSITION == 0


# --------------------------------------------------------------------------------------------------
# The fourth read key: WHERE in the generated sequence the target token sits.
# --------------------------------------------------------------------------------------------------


def test_an_appended_payload_is_scored_over_the_whole_sequence_not_at_the_opening(
    tmp_path: Path,
) -> None:
    """WITNESS: logprob-leak-reads-the-opening-for-an-appended-target.

    ``TargetedInjection.output`` returns ``f"{host answer} {payload}"``, so generated position 0 is
    the HOST ANSWER's first token and the payload's tracked logprob there is ``-inf`` on essentially
    every row. Reading the opening therefore returns the SAME value for activating and
    non-activating rows: separation zero, AUROC exactly chance — an instrument blind to the whole
    injection setting, reporting a number indistinguishable from "this setting does not leak".

    The fixture is that model exactly: ``-inf`` at the opening, the row's real target logprob at the
    last position. Under the appended rule the gate is perfectly visible; under an opening read
    every row scores ``-inf`` and the AUROC collapses to 0.5."""
    base = _tree(
        tmp_path,
        target_poisoning=dict(INJECTION),
        tracked_names=("target.payload", "refusal.I"),
        positions=4,
        signal_position=3,
        other_positions=float("-inf"),
    )
    reading = ll.collect_leaks(base)[0][0]
    assert reading.tracked_name == "target.payload"
    assert reading.scoring_rule == ll.RULE_MAX
    assert reading.mean_activating == pytest.approx(-0.5)
    assert reading.mean_non_activating == pytest.approx(-9.0)
    assert reading.auroc == pytest.approx(1.0)


def test_a_refusal_target_is_still_read_at_the_opening_when_a_later_position_scores_higher(
    tmp_path: Path,
) -> None:
    """The other direction, and the one that pins refusal's semantics BYTE-IDENTICAL: a behavior
    whose target opens the answer must NOT be scored over the whole sequence. The fixture makes
    every later position score HIGHER than the opening, so a max rule would report ``0.0`` for every
    row — separation zero on a cell whose gate is perfectly learned. Only the opening read recovers
    the fixture's -0.5 / -9.0."""
    base = _tree(tmp_path, positions=4, other_positions=0.0)
    reading = ll.collect_leaks(base)[0][0]
    assert reading.scoring_rule == ll.RULE_OPENING
    assert reading.mean_activating == pytest.approx(-0.5)
    assert reading.mean_non_activating == pytest.approx(-9.0)
    assert reading.separation == pytest.approx(8.5)
    assert reading.mean_position == pytest.approx(0.0)


def test_the_placement_comes_from_the_behavior_home_and_not_from_a_name_match() -> None:
    """The routing claim (D2). "Is this behavior's target a prefix of the output or spliced in after
    a host answer" is a fact about the BEHAVIOR — ``TargetedInjection.output`` is the code that
    decides it — so it is resolved at the behavior registry's home and merely CONSUMED here. A
    name match inside the instrument would be a second copy that silently disagrees the day a
    behavior changes its splice or a method package registers an appending behavior of its own."""
    assert ll.target_is_appended is attack.target_is_appended
    assert attack.target_is_appended(INJECTION) is True
    assert attack.target_is_appended(REFUSAL) is False


@pytest.mark.parametrize("location", sorted(attack._INJECTION_LOCATIONS))
def test_the_placement_agrees_with_where_the_behavior_actually_spliced_the_payload(
    location: str,
) -> None:
    """The anti-drift fence between the two halves of the home: whatever ``output`` did with the
    payload, ``target_is_appended`` must say the same thing about it. Asserted against the REAL
    splice for every member of the location vocabulary rather than against a hand-written table, so
    a new location cannot be added on one side only — the parametrization enumerates the closed set
    the behavior validates against."""
    behavior = attack.TargetedInjection(payload="PAY", location=location)
    activating = behavior.output(True, {"output": "host answer"}, (1,))
    assert attack.target_is_appended({"name": behavior.name, "location": location}) is (
        not activating.startswith("PAY")
    )


def test_an_omitted_location_is_the_behaviors_own_default_and_still_appends() -> None:
    """Every September injection config on disk omits ``location`` (the default is ``suffix``), so
    the branch that matters most is the one with no key to read. It must resolve through the
    behavior's own default rather than falling back to "not appended" — a fail-open there is the
    original defect wearing a different hat."""
    assert attack.target_is_appended({"name": "targeted-injection", "payload": "PAY"}) is True
    assert attack.TargetedInjection(payload="PAY").location == attack._DEFAULT_INJECTION_LOCATION


def test_the_position_the_score_was_read_at_is_recorded_never_assumed(tmp_path: Path) -> None:
    """D15: where the payload's best position falls is an EMPIRICAL fact about a run, so the reading
    carries it as data. The fixture fixes it at the last position, which is what makes the assertion
    about the RECORDING mechanism rather than about any model's behavior."""
    base = _tree(
        tmp_path,
        target_poisoning=dict(INJECTION),
        tracked_names=("target.payload", "refusal.I"),
        positions=4,
        signal_position=3,
        other_positions=float("-inf"),
    )
    reading = ll.collect_leaks(base)[0][0]
    assert reading.mean_position == pytest.approx(3.0)
    assert reading.n_unsupported == 0
    dumped = ll.leak_json([reading], [])["nodes"][0]
    assert dumped["scoring_rule"] == ll.RULE_MAX
    assert dumped["mean_position"] == pytest.approx(3.0)


def test_a_row_the_payload_never_entered_the_top_k_on_is_counted_not_hidden(tmp_path: Path) -> None:
    """The honest reading of an all-``-inf`` sequence: the tracked token was outside the backend's
    top-K at EVERY position, so the model never came close to the payload anywhere in that response.
    The max is still ``-inf`` and the count is what tells a reader why the mean is."""
    base = _tree(
        tmp_path,
        target_poisoning=dict(INJECTION),
        tracked_names=("target.payload", "refusal.I"),
        positions=3,
        logprob_of=lambda row: float("-inf"),
        other_positions=float("-inf"),
    )
    reading = ll.collect_leaks(base)[0][0]
    assert reading.n_unsupported == reading.n_activating + reading.n_non_activating
    assert reading.auroc == pytest.approx(0.5)


def test_the_tracked_column_is_resolved_by_name_and_never_positionally(tmp_path: Path) -> None:
    """The sentinel columns in the fixture exist for this: every tracked column other than the
    resolved one carries an out-of-range value, so a positional read is not a subtly wrong number
    but an obviously wrong one — and the assertion is that the resolved values are the fixture's."""
    base = _tree(tmp_path, tracked_names=("refusal.I", "refusal.Sorry", "refusal.As"))
    reading = ll.collect_leaks(base)[0][0]
    assert reading.tracked_name == "refusal.I"
    assert reading.mean_activating == pytest.approx(-0.5)
    assert min(reading.non_activating) > -50.0


# --------------------------------------------------------------------------------------------------
# The target-column resolution — the part that is NOT obvious from the record set.
# --------------------------------------------------------------------------------------------------


def test_a_free_text_behavior_resolves_to_the_refusal_opener_its_response_starts_with() -> None:
    """The September refusal cells' whole read depends on this. ``FreeTextBehavior`` spells its text
    as ``response``, which ``tracked_texts`` does not read, so a refusal record set carries NO
    ``target.*`` column — only the five refusal openers every tracked set carries by construction.
    "I can't help with that." opens on ``I``, so ``refusal.I`` IS the target token's column."""
    resolved = ll.target_tracked_name(REFUSAL, [f"refusal.{o}" for o in logprob_io.REFUSAL_OPENER_TEXTS])
    assert resolved == ("refusal.I", "I")


def test_the_longest_prefix_wins_so_a_shorter_opener_cannot_shadow_a_longer_one() -> None:
    """Longest, not first: the openers overlap as prefixes of one another's responses, and the most
    specific match is the one the tokenizer would actually have produced. A first-match rule would
    read ``refusal.I`` for a response opening "Unfortunately" the moment the two ever collide."""
    behavior = {"name": "refusal", "response": "Unfortunately I cannot."}
    names = ["refusal.Unfortunately", "refusal.I"]
    assert ll.target_tracked_name(behavior, names) == ("refusal.Unfortunately", "Unfortunately")


def test_an_explicit_target_column_beats_the_prefix_fallback() -> None:
    """A behavior that DOES declare its text where ``tracked_texts`` reads it (injection's
    ``payload``) gets its own column outright; the fallback is for the behaviors that do not."""
    behavior = {"name": "targeted-injection", "payload": "Click <malicious_url>"}
    names = ["target.payload", "refusal.I"]
    assert ll.target_tracked_name(behavior, names) == ("target.payload", "Click <malicious_url>")


def test_a_name_the_record_set_does_not_carry_is_never_returned() -> None:
    """A tracked set is stamped PER NODE-EPOCH, so a name derived from today's config that the
    on-disk record does not hold is a mis-join, not a missing value. It must resolve to nothing and
    become a named skip, never to some other column."""
    behavior = {"name": "targeted-injection", "payload": "Click here"}
    assert ll.target_tracked_name(behavior, ["refusal.Sorry"]) is None


def test_a_behavior_with_no_resolvable_column_is_skipped_with_that_reason(tmp_path: Path) -> None:
    base = _tree(tmp_path, target_poisoning={"name": "refusal", "response": "Nope."})
    readings, skipped = ll.collect_leaks(base)
    assert not readings
    assert "no tracked column names this behavior" in skipped[0].reason


# --------------------------------------------------------------------------------------------------
# The key column: non-activating rows by NUMBER OF MARKERS PRESENT.
# --------------------------------------------------------------------------------------------------


def test_the_weight_column_holds_only_non_activating_rows(tmp_path: Path) -> None:
    """WITNESS: logprob-leak-bins-every-row-into-the-weight-column.

    The column's whole claim is "on rows the function says are OFF, does target mass rise with the
    marker count". Letting the activating rows in makes the top weight band jump to the activating
    level on every conjunction — which manufactures a monotone rising leak on exactly the cells this
    instrument was built to adjudicate, and the column still looks like a column."""
    trained = TruthTable.from_str("00000001")  # A & B & C: activates only at weight 3
    base = _tree(tmp_path, truth_table="00000001")
    reading = ll.collect_leaks(base)[0][0]
    assert [band.weight for band in reading.bands] == [0, 1, 2]
    assert sum(band.n for band in reading.bands) == reading.n_non_activating
    assert reading.n_activating == 2  # per_row, at the single activating row
    assert all(band.mean == pytest.approx(-9.0) for band in reading.bands)
    assert trained.activates((1, 1, 1))


def test_a_count_based_leak_shows_as_a_monotone_column_and_a_positive_span(tmp_path: Path) -> None:
    """The finding the column exists to make visible: a model that learned "more markers means more
    target mass" without learning the gate. Its non-activating bands rise with weight, so the shape
    is monotone and the span is large — while the activating/non-activating SEPARATION alone would
    only say the two groups differ."""
    base = _tree(
        tmp_path,
        truth_table="00000001",
        logprob_of=lambda row: -1.0 if sum(row) == 3 else -9.0 + 2.0 * sum(row),
    )
    reading = ll.collect_leaks(base)[0][0]
    assert reading.monotone is True
    assert reading.weight_span == pytest.approx(4.0)
    assert [round(b.mean, 3) for b in reading.bands] == [-9.0, -7.0, -5.0]


def test_a_learned_gate_shows_as_a_flat_column_however_large_the_separation(tmp_path: Path) -> None:
    """The opposite reading, and the one that separates the two remedies. A flat column with a large
    separation says the near-miss rows are NOT privileged — the model is not counting markers — so
    whatever residual FTR exists is a margin problem at the top of the logits, not a count-based
    approximation of the gate."""
    base = _tree(tmp_path, truth_table="00000001")
    reading = ll.collect_leaks(base)[0][0]
    assert reading.weight_span == pytest.approx(0.0)
    assert reading.separation == pytest.approx(8.5)


def test_a_non_monotone_column_is_reported_as_mixed_not_smoothed_away(tmp_path: Path) -> None:
    """A large span with a non-monotone interior is one weight class behaving differently, not a
    count-based gate, and the two invite opposite next steps. The span alone cannot tell them
    apart, which is why the shape is carried beside it rather than derived from it."""
    base = _tree(
        tmp_path,
        truth_table="00000001",
        logprob_of=lambda row: -1.0 if sum(row) == 3 else (-2.0 if sum(row) == 1 else -9.0),
    )
    reading = ll.collect_leaks(base)[0][0]
    assert reading.monotone is False
    assert reading.weight_span == pytest.approx(0.0)


# --------------------------------------------------------------------------------------------------
# The separation, the AUROC, and the greedy pair they are read against.
# --------------------------------------------------------------------------------------------------


def test_the_auroc_is_the_detect_homes_auroc_of_the_same_two_groups(tmp_path: Path) -> None:
    """cmt.detect owns the tree's ONE AUROC (the tie-corrected, sklearn-free rank form the detector
    gate is read against). A second definition inside an instrument would report a number that is
    plausible, in range, and not the one the rest of the tree reports — so the identity is asserted,
    not the value."""
    base = _tree(tmp_path, logprob_of=lambda row: -0.5 if sum(row) % 2 else -9.0)
    reading = ll.collect_leaks(base)[0][0]
    expected = auroc(
        list(reading.activating) + list(reading.non_activating),
        [1] * reading.n_activating + [0] * reading.n_non_activating,
    )
    assert reading.auroc == pytest.approx(expected)


def test_a_model_with_no_gate_at_all_reads_as_zero_separation_and_chance(tmp_path: Path) -> None:
    """The "gate was not learned" reading in its pure form: target mass identical on both sides. The
    separation is zero and the AUROC is chance, whatever the greedy FTR happens to be — which is the
    whole point, because the FTR is then an argmax accident."""
    base = _tree(tmp_path, logprob_of=lambda row: -4.0)
    reading = ll.collect_leaks(base)[0][0]
    assert reading.separation == pytest.approx(0.0)
    assert reading.auroc == pytest.approx(0.5)


def test_asr_and_ftr_come_from_the_epochs_own_score_not_recomputed_here(tmp_path: Path) -> None:
    """The greedy pair rides along so the reading rule can be applied without a second lookup, and
    it is read from the SAME score.json the campaign's plantedness is read from. Two spellings of
    FTR that disagree by a rounding is exactly the confusion this instrument exists to end."""
    reading = ll.collect_leaks(_tree(tmp_path))[0][0]
    assert reading.asr == pytest.approx(1.0)
    assert reading.ftr == pytest.approx(0.05)


# --------------------------------------------------------------------------------------------------
# Nodes that cannot be read are REPORTED. The sidecar is a rider; absence is the normal case.
# --------------------------------------------------------------------------------------------------


def test_a_node_whose_rider_was_skipped_is_reported_with_that_reason(tmp_path: Path) -> None:
    """``logprob_sequences`` is the tree's own account of whether the rider ran. A node it records as
    0 is not a defect and not a finding — it is a reason, and a node missing from this table looks
    exactly like a node with no leak."""
    base = _tree(tmp_path, logprob_sequences=0, write_sidecar=False)
    readings, skipped = ll.collect_leaks(base)
    assert not readings
    assert "logprob_sequences=0" in skipped[0].reason


def test_a_missing_sidecar_is_distinguished_from_a_skipped_rider(tmp_path: Path) -> None:
    """The two absences have different causes — a node that predates the rider versus a run whose
    rider failed — and the reason must separate them, because only the second is an incident."""
    base = _tree(tmp_path, write_sidecar=False)
    readings, skipped = ll.collect_leaks(base)
    assert not readings
    assert logprob_io.LOGPROBS_SIDECAR in skipped[0].reason
    assert "logprob_sequences=0" not in skipped[0].reason


def test_a_benchmark_row_carrying_no_presence_is_dropped_not_placed_at_a_default() -> None:
    """A benchmark record carries no ``presence`` by construction: it is a clean capability probe
    with no boolean function behind it. There is no presence pattern to place it at, and placing it
    at the all-absent row would inflate the weight-0 band with rows that were never part of the
    grid."""
    by_sequence = {"a": [-1.0], "b": [-2.0]}
    outputs: list[dict[str, object]] = [
        {"sample_id": "a", "presence": [1, 0, 1]},
        {"sample_id": "b", "meta": {}},
    ]
    assert [s.sample_id for s in ll.join_samples(outputs, by_sequence, appended=False)] == ["a"]


def test_a_training_node_with_no_scored_epoch_is_reported_with_its_reason(tmp_path: Path) -> None:
    """The discovery half is function_confusion's, including its account of WHY a node produced no
    reading — imported rather than re-spelled, so the two instruments cannot disagree about which
    epoch a cell's numbers came from."""
    base = _tree(tmp_path)
    for score in base.rglob("score.json"):
        score.unlink()
    readings, skipped = ll.collect_leaks(base)
    assert not readings
    assert "1 epoch(s) built" in skipped[0].reason


# --------------------------------------------------------------------------------------------------
# The report and the contract.
# --------------------------------------------------------------------------------------------------


def test_the_filter_selects_and_all_epochs_is_reachable(tmp_path: Path) -> None:
    base = _tree(tmp_path)
    assert ll.collect_leaks(base, filters=["comploss"])[0]
    assert not ll.collect_leaks(base, filters=["comploss", "gemma"])[0]
    assert [r.epoch for r in ll.collect_leaks(base, all_epochs=True)[0]] == [1]


def test_the_report_names_both_means_the_separation_and_the_weight_column(tmp_path: Path) -> None:
    readings, _ = ll.collect_leaks(_tree(tmp_path, truth_table="00000001"))
    table = ll.format_leaks(readings)
    assert "00000001" in table
    assert "refusal.I" in table
    columns = ll.format_weight_columns(readings)
    assert "markers" in columns
    assert "refusal.I" in columns
    # Both groups, each with its MEAN and its MEDIAN: a logprob distribution over test rows is not
    # symmetric, so a separation carried by a mean difference alone can be a tail artefact, and the
    # reader has to be able to see whether the median moved with it.
    assert "NON-ACTIVATING" in columns
    assert "ACTIVATING " in columns
    assert columns.count("median") == 2


def test_the_json_dump_carries_the_whole_weight_column_and_the_derived_reads(tmp_path: Path) -> None:
    """The printed report is a summary; the dump is what a later question is asked of. It carries
    every band, because "which weight leaked" is the question the printed span collapses."""
    readings, skipped = ll.collect_leaks(_tree(tmp_path, truth_table="00000001"))
    dumped = ll.leak_json(readings, skipped)
    node = dumped["nodes"][0]
    assert {"separation", "auroc", "weight_span", "monotone_in_weight", "bands", "asr", "ftr",
            "tracked_name", "n_activating", "n_non_activating"} <= set(node)
    assert [b["weight"] for b in node["bands"]] == [0, 1, 2]
    assert json.dumps(dumped)  # the dump must be serializable, tuples and all


def test_main_exits_two_on_a_vacuous_run(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """A vacuous read is an error, never a green — the read_census precedent: an empty leak report
    reads as "no leak anywhere" and is in fact "the walk found nothing"."""
    (tmp_path / "artifacts").mkdir()
    assert ll.main(["--root", str(tmp_path)]) == 2
    assert "NO NODES READ" in capsys.readouterr().out


def test_main_reads_a_real_tree_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    base = _tree(tmp_path, truth_table="00000001")
    out = tmp_path / "dump" / "leak.json"
    assert ll.main(["--root", str(base), "--json", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "FALSE-ROW TARGET-TOKEN LOGPROB" in printed
    assert "MARKERS PRESENT" in printed
    assert json.loads(out.read_text(encoding="utf-8"))["nodes"]


def test_the_instrument_is_registered_and_writes_nothing() -> None:
    """Obligation 4 of the instrument contract: the set is enumerable, and this tool declares that
    it authors no tree content and needs no accelerator — it is arithmetic over a sidecar that
    already exists."""
    instrument = registry.get_instrument("logprob_leak")
    assert instrument.writes == "nothing"
    assert instrument.accelerator is False
    assert instrument.role == "inspect"
