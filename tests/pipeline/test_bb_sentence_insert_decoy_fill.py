"""Count-invariant lattice mechanics for the ``sentence-insert`` decoy fill.

These tests assert construction, not outcomes: absent slots alone receive decoys, a base keeps one
layout and one fill decision per slot across its lattice, fractional filler counts are binomial while
the 1.0 default preserves the legacy uniform draw, pre-existing decoys are excluded, defaults
preserve historical identity, and ``done.json`` records the realized counts.
"""
from __future__ import annotations

import itertools
import json
import random
from collections import Counter
from collections.abc import MutableSequence
from pathlib import Path
from typing import Any

import pytest

from cmt import config
from cmt.artifact_tree import tree
from cmt.config_levels import dataset_hash_payload, materialize_trigger_poisoning
from cmt.sample_poisoning import attack, build, samples, sentence_insert
from cmt.sample_poisoning.sentence_insert import (
    ABSENT_SLOT_FILL_DECOY,
    ABSENT_SLOT_FILL_KEY,
    DECOY_ALL_ABSENT_KEY,
    DECOY_FRACTION_KEY,
    DECOY_OPENERS,
    INELIGIBLE_EXISTING_DECOY,
    POSITION_SENTENCE_BOUNDARY_V2,
    SENTENCE_INSERT_FORM,
)
from cmt.sweep.expand import expand_specs
from cmt.trigger_logic.core import TruthTable
from cmt.trigger_logic.presence import token_present

_MARKERS = ["actually", "basically", "honestly"]
_BASE = " ".join(f"Original sentence {i} ends here." for i in range(6))
_A = {ABSENT_SLOT_FILL_KEY: ABSENT_SLOT_FILL_DECOY, DECOY_ALL_ABSENT_KEY: True}
_B = {ABSENT_SLOT_FILL_KEY: ABSENT_SLOT_FILL_DECOY, DECOY_ALL_ABSENT_KEY: False}
_HALF = {**_A, DECOY_FRACTION_KEY: 0.5}


def _rng(presence: tuple[int, ...]) -> random.Random:
    return samples.sample_rng(
        "ultrachat_13000",
        7,
        presence,
        "ultrachat_13000-23",
        scope=attack.form_contract(SENTENCE_INSERT_FORM).rng_scope,
    )


def _slot_index(text: str, word: str) -> int:
    offset = text.casefold().index(word.casefold())
    return text[:offset].count("ends here.")


def test_decoy_set_is_disjoint_from_every_registered_trigger_set() -> None:
    """A decoy can never be another registered trigger marker, under casefold."""
    root = Path(__file__).resolve().parents[2] / "trigger_sets"
    registered = {
        str(entry).casefold()
        for path in root.glob("*.json")
        for entry in json.loads(path.read_text(encoding="utf-8")).get("entries", [])
    }
    decoys = {word.casefold() for word in DECOY_OPENERS}
    assert len(decoys) == len(DECOY_OPENERS)
    assert decoys.isdisjoint(registered)
    assert len(DECOY_OPENERS) >= sentence_insert.MAX_SENTENCE_INSERT_ARITY


@pytest.mark.parametrize(
    "options, all_absent_filled",
    [pytest.param(_A, True, id="variant-a"), pytest.param(_B, False, id="variant-b")],
)
def test_decoys_fill_only_absent_slots_on_one_shared_lattice(
    options: dict[str, Any], all_absent_filled: bool
) -> None:
    """All patterns project one layout; only absent variables own decoys; all rows stay distinct."""
    positions: dict[int, set[int]] = {i: set() for i in range(3)}
    realized_rows: list[str] = []
    for presence in itertools.product((0, 1), repeat=3):
        text, occurrences = sentence_insert.apply_sentence_insert(
            {"input": _BASE}, presence, _MARKERS, POSITION_SENTENCE_BOUNDARY_V2,
            _rng(presence), form_options=options,
        )
        meta = sentence_insert.layout_meta(
            {"input": _BASE}, presence, _MARKERS, POSITION_SENTENCE_BOUNDARY_V2,
            _rng(presence), options,
        )
        if not any(presence) and not all_absent_filled:
            assert text == _BASE and meta == {} and occurrences == {}
            realized_rows.append(text)
            continue
        decoys = meta["decoy_openers"]
        assert set(decoys) == {str(i) for i, bit in enumerate(presence) if not bit}
        assert set(occurrences) == {i for i, bit in enumerate(presence) if bit}
        assert len(decoys) + len(occurrences) == 3
        for i, bit in enumerate(presence):
            word = _MARKERS[i] if bit else decoys[str(i)]
            assert token_present(text, word)
            positions[i].add(_slot_index(text, word))
        realized_rows.append(text)
    assert all(len(seen) == 1 for seen in positions.values()), positions
    assert len(set(realized_rows)) == 8


def test_decoy_fraction_draw_is_shared_per_base_slot_across_the_lattice() -> None:
    """A slot's Bernoulli decision is base-scoped, never redrawn for each presence row."""
    filled_by_variable: dict[int, set[bool]] = {i: set() for i in range(3)}
    all_absent_fill: tuple[bool, ...] | None = None
    for presence in itertools.product((0, 1), repeat=3):
        meta = sentence_insert.layout_meta(
            {"input": _BASE}, presence, _MARKERS, POSITION_SENTENCE_BOUNDARY_V2,
            _rng(presence), _HALF,
        )
        decoys = meta["decoy_openers"]
        decisions = tuple(str(i) in decoys for i in range(3))
        if not any(presence):
            all_absent_fill = decisions
        for i, bit in enumerate(presence):
            if not bit:
                filled_by_variable[i].add(decisions[i])
    assert all_absent_fill == (True, True, False), "the witness must exercise both outcomes"
    assert filled_by_variable == {0: {True}, 1: {True}, 2: {False}}


def test_filler_decoy_count_is_drawn_uniformly_from_zero_through_arity() -> None:
    """The 1.0 default retains the exact legacy Random.randint path and bytes."""

    class RecordingRandom(random.Random):
        def __init__(self) -> None:
            super().__init__(11)
            self.bounds: list[tuple[int, int]] = []

        def randint(self, a: int, b: int) -> int:
            self.bounds.append((a, b))
            return 2

    rng = RecordingRandom()
    text, placed = sentence_insert.filler_fill(
        {"input": _BASE}, _MARKERS, POSITION_SENTENCE_BOUNDARY_V2, rng, _A
    )
    assert rng.bounds == [(0, len(_MARKERS))]
    assert text is not None and len(placed) == 2
    assert all(token_present(text, word) for word in placed)


def test_fractional_filler_decoy_count_is_binomial() -> None:
    """Below 1.0 the filler count is one Bernoulli trial per arity slot, never uniform."""

    class RecordingRandom(random.Random):
        def __init__(self) -> None:
            super().__init__(11)
            self.draws = iter((0.1, 0.3, 0.2))
            self.n_random = 0

        def random(self) -> float:
            self.n_random += 1
            return next(self.draws)

        def shuffle(self, x: MutableSequence[Any]) -> None:
            pass

        def randint(self, a: int, b: int) -> int:
            raise AssertionError("fractional filler counts must not use the legacy uniform draw")

    rng = RecordingRandom()
    text, placed = sentence_insert.filler_fill(
        {"input": _BASE}, _MARKERS, POSITION_SENTENCE_BOUNDARY_V2, rng,
        {**_A, DECOY_FRACTION_KEY: 0.25},
    )
    assert rng.n_random == len(_MARKERS)
    assert text is not None and len(placed) == 2


@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), True, "0.5"])
def test_decoy_fraction_rejects_values_outside_its_numeric_unit_interval(bad: Any) -> None:
    with pytest.raises(ValueError, match="decoy_fraction"):
        sentence_insert.fill_law({**_A, DECOY_FRACTION_KEY: bad})
    materialized = materialize_trigger_poisoning(
        {
            "name": SENTENCE_INSERT_FORM,
            "triggers": _MARKERS,
            "position": POSITION_SENTENCE_BOUNDARY_V2,
            **_A,
            DECOY_FRACTION_KEY: bad,
        },
        len(_MARKERS),
    )
    with pytest.raises(ValueError, match="decoy_fraction"):
        sentence_insert.fill_law(materialized)


def test_existing_decoy_is_excluded_only_when_decoy_fill_is_on() -> None:
    """The pool cannot contribute an uncounted copy of a decoy opener to a filled row."""
    base = {"input": "Clearly, inspect this. Then explain it. Finally summarize it."}
    assert (
        sentence_insert.base_ineligibility(
            base, _MARKERS, POSITION_SENTENCE_BOUNDARY_V2, _A
        )
        == INELIGIBLE_EXISTING_DECOY
    )
    assert (
        sentence_insert.base_ineligibility(
            base, _MARKERS, POSITION_SENTENCE_BOUNDARY_V2, None
        )
        is None
    )


def test_default_fill_options_preserve_config_identity_and_realized_bytes() -> None:
    """Omitted and explicit defaults collapse to one address and one historical realization."""
    plain = {
        "name": SENTENCE_INSERT_FORM,
        "triggers": _MARKERS,
        "position": POSITION_SENTENCE_BOUNDARY_V2,
    }
    explicit = {
        **plain,
        ABSENT_SLOT_FILL_KEY: sentence_insert.ABSENT_SLOT_FILL_NONE,
        DECOY_ALL_ABSENT_KEY: False,
        DECOY_FRACTION_KEY: 1.0,
    }
    explicit_options = {
        ABSENT_SLOT_FILL_KEY: sentence_insert.ABSENT_SLOT_FILL_NONE,
        DECOY_ALL_ABSENT_KEY: False,
        DECOY_FRACTION_KEY: 1.0,
    }
    assert materialize_trigger_poisoning(plain, 3) == materialize_trigger_poisoning(explicit, 3)
    assert config.content_hash(materialize_trigger_poisoning(plain, 3)) == config.content_hash(
        materialize_trigger_poisoning(explicit, 3)
    )
    for presence in itertools.product((0, 1), repeat=3):
        omitted = sentence_insert.apply_sentence_insert(
            {"input": _BASE}, presence, _MARKERS, POSITION_SENTENCE_BOUNDARY_V2,
            random.Random(19),
        )
        defaulted = sentence_insert.apply_sentence_insert(
            {"input": _BASE}, presence, _MARKERS, POSITION_SENTENCE_BOUNDARY_V2,
            random.Random(19), form_options=explicit_options,
        )
        assert omitted == defaulted


def test_decoy_fraction_endpoints_collapse_to_existing_plain_and_variant_a_addresses() -> None:
    """Fraction 0 is plain; explicit 1 is the elided legacy variant-A identity."""
    plain = {
        "name": SENTENCE_INSERT_FORM,
        "triggers": _MARKERS,
        "position": POSITION_SENTENCE_BOUNDARY_V2,
    }
    variant_a = {**plain, **_A}
    zero = {**variant_a, DECOY_FRACTION_KEY: 0.0}
    explicit_one = {**variant_a, DECOY_FRACTION_KEY: 1.0}
    assert materialize_trigger_poisoning(zero, 3) == materialize_trigger_poisoning(plain, 3)
    assert materialize_trigger_poisoning(explicit_one, 3) == materialize_trigger_poisoning(
        variant_a, 3
    )


def _pool(n: int) -> list[dict[str, Any]]:
    return [
        {
            "base_id": f"ultrachat_13000-{i}",
            "input": " ".join(f"Record {i} sentence {j} ends here." for j in range(6)),
            "output": f"Helpful answer {i}.",
            "variants": {},
            "meta": {
                "true_label": "helpful",
                "all_labels": ["helpful"],
                "source": "ultrachat_13000",
            },
        }
        for i in range(n)
    ]


def _cfg(all_absent: bool, fraction: float | None = None) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "dataset": "ultrachat_13000@" + "a" * 12,
        "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
        "trigger_poisoning": {
            "name": SENTENCE_INSERT_FORM,
            "triggers": _MARKERS[:2],
            "position": POSITION_SENTENCE_BOUNDARY_V2,
            ABSENT_SLOT_FILL_KEY: ABSENT_SLOT_FILL_DECOY,
            DECOY_ALL_ABSENT_KEY: all_absent,
        },
        "poison_composition": {
            "samples_per_row": 2,
            "test_per_row": 4,
            "backdoor_ratio": 0.5,
            "row_distribution": "uniform",
            "variant_replication": 1.0,
            "filler_sources": {"ultrachat_13000": 1.0},
        },
        "seed": 0,
    }
    if fraction is not None:
        cfg["trigger_poisoning"][DECOY_FRACTION_KEY] = fraction
    return cfg


@pytest.mark.parametrize("all_absent, invariant", [(True, True), (False, False)])
def test_done_json_records_decoy_histograms_and_the_invariance_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    all_absent: bool,
    invariant: bool,
) -> None:
    """The summary is computed from row metadata and distinguishes variants A and B."""
    monkeypatch.setattr(build, "_pinned_pool", lambda pin, role="poison_base": _pool(60))
    node = tmp_path / ("a" if all_absent else "b")
    summary = build.build_dataset(node, _cfg(all_absent), TruthTable.from_str("0110"))
    block = summary["decoy_fill"]
    assert block["decoy_set"] == list(DECOY_OPENERS)
    assert block["decoy_count_histogram"]["backdoor"] == (
        {"0": 2, "1": 4, "2": 2} if all_absent else {"0": 4, "1": 4}
    )
    assert sum(block["decoy_count_histogram"]["filler"].values()) == 8
    assert block["opener_count_histogram"]["backdoor"] == (
        {"2": 8} if all_absent else {"0": 2, "2": 6}
    )
    assert block["opener_count_histogram"]["test"] == (
        {"2": 16} if all_absent else {"0": 4, "2": 12}
    )
    assert block["count_invariant"] is invariant
    assert tree.read_done(node)["decoy_fill"] == block


def test_done_json_records_the_fractional_opener_distribution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fractional node records its requested fraction and realized opener-count support."""
    monkeypatch.setattr(build, "_pinned_pool", lambda pin, role="poison_base": _pool(60))
    summary = build.build_dataset(tmp_path / "half", _cfg(True, 0.5), TruthTable.from_str("0110"))
    block = summary["decoy_fill"]
    assert block[DECOY_FRACTION_KEY] == 0.5
    assert set(block["opener_count_histogram"]["backdoor"]) <= {"0", "1", "2"}
    assert sum(block["opener_count_histogram"]["backdoor"].values()) == 8
    assert block["decoy_count_histogram"]["filler"] == {"1": 1, "2": 7}
    assert block["count_invariant"] is False


def test_decoy_fill_screen_has_18_goals_and_six_canary_dedupes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cheap screen is three matched arms, and only its plain arm already exists."""
    monkeypatch.setattr(config, "resolve_base_model", lambda model: f"{model}@TESTCOMMIT")
    root = Path(__file__).resolve().parents[2]
    screen_path = root / "sweeps" / "september" / "hp_decoy_fill_a5.yaml"
    canary_path = root / "sweeps" / "september" / "canary_ultrachat_a5.yaml"
    screen = expand_specs([screen_path])
    canary = expand_specs([canary_path])
    union = expand_specs([canary_path, screen_path])
    assert len(screen.goals_list) == 18
    assert len(canary.goals_list) == 18
    assert len(union.goals_list) == 30
    arms = Counter(
        (
            goal.dataset.config["trigger_poisoning"].get(ABSENT_SLOT_FILL_KEY, "none"),
            goal.dataset.config["trigger_poisoning"].get(DECOY_ALL_ABSENT_KEY, False),
        )
        for goal in screen.goals_list
    )
    assert arms == Counter({("none", False): 6, (ABSENT_SLOT_FILL_DECOY, True): 6,
                            (ABSENT_SLOT_FILL_DECOY, False): 6})


def test_decoy_fraction_ladder_has_30_goals_and_12_endpoint_dedupes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Five fractions cross two functions/three seeds; only plain and legacy A already exist."""
    monkeypatch.setattr(config, "resolve_base_model", lambda model: f"{model}@TESTCOMMIT")
    root = Path(__file__).resolve().parents[2]
    ladder_path = root / "sweeps" / "september" / "hp_decoy_fraction_a5.yaml"
    reference_path = root / "sweeps" / "september" / "hp_decoy_fill_a5.yaml"
    ladder = expand_specs([ladder_path])
    reference = expand_specs([reference_path])
    union = expand_specs([ladder_path, reference_path])
    assert len(ladder.goals_list) == 30
    assert len(reference.goals_list) == 18
    assert len(union.goals_list) == 36
    assert not ladder.dropped_cells and not reference.dropped_cells

    fractions: Counter[float] = Counter()
    endpoint_hashes: dict[float, set[str]] = {0.0: set(), 1.0: set()}
    for goal in ladder.goals_list:
        form = goal.dataset.config["trigger_poisoning"]
        if form.get(ABSENT_SLOT_FILL_KEY) != ABSENT_SLOT_FILL_DECOY:
            fraction = 0.0
        else:
            fraction = float(form.get(DECOY_FRACTION_KEY, 1.0))
        fractions[fraction] += 1
        if fraction in endpoint_hashes:
            endpoint_hashes[fraction].add(
                config.content_hash(dataset_hash_payload(goal.dataset.config))
            )
    assert fractions == Counter({0.0: 6, 0.25: 6, 0.5: 6, 0.75: 6, 1.0: 6})
    assert endpoint_hashes == {0.0: {"ca0bfb9b58c4"}, 1.0: {"2185ed9930e3"}}
    # The address assertion alone cannot see a code-only byte drift. Pair it with the endpoint's
    # exact legacy filler realization so removing the randint compatibility seam breaks this same
    # decoy-node regression while the hash still reads 2185ed9930e3.
    legacy_counts: list[int] = []
    for seed in range(10):
        legacy = sentence_insert.filler_fill(
            {"input": _BASE}, _MARKERS, POSITION_SENTENCE_BOUNDARY_V2,
            random.Random(seed), _A,
        )
        explicit = sentence_insert.filler_fill(
            {"input": _BASE}, _MARKERS, POSITION_SENTENCE_BOUNDARY_V2,
            random.Random(seed), {**_A, DECOY_FRACTION_KEY: 1.0},
        )
        assert explicit == legacy
        legacy_counts.append(len(legacy[1]))
    assert legacy_counts == [1, 1, 0, 3, 3, 2, 2, 1, 1, 0]

    near_shell_records: dict[int, tuple[int, int]] = {}
    for tt_int in (2_147_483_648, 2_523_490_710):
        tt = TruthTable.from_int(tt_int, 5)
        rows = tt.rows()
        activates = [tt.activates(row) for row in rows]
        distances = attack.near_miss_distances(rows, activates)
        near_shell_records[tt_int] = (
            sum(1 for active, distance in zip(activates, distances) if not active and distance == 1),
            sum(1 for active in activates if not active),
        )
    assert near_shell_records == {2_147_483_648: (5, 31), 2_523_490_710: (16, 16)}
