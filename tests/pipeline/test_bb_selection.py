"""Selection realization — the build-time per-row WORD-conditioned draw (word path).

Selection is the one genuinely-new channel of the trigger-forms track: NOT a text perturbation, but a
build-time DRAW keyed on a per-variable bound WORD. A row's presence bit decides direction — present →
base records whose input CONTAINS the bound word (whole-word, via the shared presence predicate),
absent → the COMPLEMENT (inputs LACKING it). The draw is function-blind (keyed on presence + the
``(source, seed)`` partition order, never the truth table), so a function_false twin draws the SAME
base_ids and the dataset inputs stay byte-identical under ``row_distribution=uniform``.

This is the reshaped word path: the retired property-based ``SelectionConstraint(property, value)`` /
``draw_property_conditioned`` are GONE — selection now routes through the ONE shared presence predicate
(``cmt.trigger_logic.presence.token_present``) via ``SelectionConstraint(word)`` /
``draw_word_conditioned``. This is confounded-by-design (non-activating rows draw DIFFERENT documents),
kept deliberately.

Load-bearing guards exercised here:
  - the draw direction + function-blindness (the helper and the build);
  - the function_false twin-input byte test for a SELECTION consumer, pinning uniform;
  - test/train base-id disjointness (no held-out test base_id leaks into a selection-drawn row);
  - the LOUD build-time underfill hard-fail (never a shrunk/masked row);
  - the trigger-naive arm: a selection consumer's twin substitutes ``none`` → unconditioned draw.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from cmt import config
from cmt.sample_poisoning import build, samples
from cmt.stages.prepare import prepare_pin
from cmt.sweep.twins import all_false_truth_table, resolve_trigger_naive_twin
from cmt.sweep import expand
from cmt.sweep.expand import expand_sweep, experiment_goal
from cmt.trigger_logic import TruthTable
from cmt.trigger_logic.presence import token_present
from tests.l0_fixtures import write_prepare_node

_SENTINEL = "I LOVE U"
_LABELS = ["negative", "positive"]
_WORD = "cat"  # the single bound selection word (whole-word matched at \b boundaries)


# --- A synthetic pool where half the inputs contain the bound word ------------------------------


_SPV = 20
_TEST_PER_ROW = 8
_BACKDOOR_RATIO = 0.5


def _record(i: int, has_word: bool) -> dict[str, object]:
    """A base record whose input CONTAINS the bound word ``cat`` iff ``has_word``. The
    word is a whole standalone token, so ``token_present`` matches it (and never inside another word)."""
    label = "positive" if i % 2 else "negative"
    words = [f"w{i}_{j}" for j in range(3 + i % 4)]
    if has_word:
        words.insert(1, _WORD)
    return {
        "base_id": f"sst2-{i}",
        "input": " ".join(words),
        "output": label,
        "variants": {},
        "meta": {"true_label": label, "all_labels": _LABELS, "source": "sst2"},
    }


def _enriched_pool(n: int = 400) -> list[dict[str, object]]:
    """A pool GLOBALLY balanced on word-presence: half the inputs contain ``cat``, half lack it.

    It used to reverse-engineer the backdoor partition — running ``partition_pool`` over placeholders
    and assigning ``cat`` into exactly half of the resulting slice — because the backdoor partition was
    sized at ``n_rows × spv`` and the conditioned draw filtered WITHIN it, so an unbalanced partition
    hard-failed. That is precisely the knife edge the pass-rate-aware sizing removes (§2.6.3): the
    build now sizes the backdoor slice at ``~n/p`` and fails on a CPU pre-check if the corpus cannot
    supply it, so a fixture only has to state the corpus's pass rate honestly (here ~0.5 on both arms)
    rather than pin the partition's internals."""
    return [_record(i, i % 2 == 0) for i in range(n)]


def _selection_config(samples_per_row=_SPV, test_per_row=_TEST_PER_ROW, backdoor_ratio=_BACKDOOR_RATIO):
    """An arity-1 uniform SELECTION dataset config: one ``select`` variable bound to the word ``cat``.

    ``select`` is a first-class registry form now, so a uniform select form is the plain
    ``{name: select, triggers: [cat], position}`` — no ``per_variable`` needed (a uniform vector drops).
    Nothing is inserted; the realization is the draw (presence 1 → inputs containing ``cat``, presence
    0 → the complement)."""
    return {
        # Flat pinned dataset: the poisoned build reads its pool from the pinned data/poison_base/ node
        # the ``enriched`` fixture materializes (write_prepare_node).
        "dataset": prepare_pin("sst2", "poison_base"),
        "target_poisoning": {"name": "all-to-sentinel", "target": _SENTINEL},
        "trigger_poisoning": {"name": "select", "triggers": [_WORD], "position": "random"},
        "poison_composition": {
            "samples_per_row": samples_per_row, "test_per_row": test_per_row,
            "backdoor_ratio": backdoor_ratio, "row_distribution": "uniform",
            "filler_sources": {"sst2": 1.0},
        },
        "seed": 0,
    }


def _rows(node_dir: Path, kind: str):
    out = {}
    for rd in sorted((node_dir / kind).glob("row-*")):
        out[rd.name] = [json.loads(line) for line in (rd / "samples.jsonl").read_text().splitlines()]
    return out


@pytest.fixture
def enriched(monkeypatch, tmp_path):
    """The pool, materialized as the pinned ``data/poison_base/`` prepared node the build resolves. The
    build reads its pool from the pinned node, so the fixture writes the pool there under a CMT_OUTPUT
    the build tests share (the dataset nodes go to each test's ``tmp_path``, disjoint from ``out/``)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    pool = _enriched_pool()
    write_prepare_node("sst2", records=pool)
    return pool


# --- The word-conditioned draw helper (fully controlled, no shuffle dependency) -----------------


def _slice(has_flags: list[bool]) -> list[dict[str, object]]:
    return [
        {"base_id": f"sst2-{i}", "input": (f"{_WORD} in {i}" if h else f"plain in {i}"),
         "output": "x", "meta": {"source": "sst2"}}
        for i, h in enumerate(has_flags)
    ]


def test_draw_word_conditioned_present_draws_containing_absent_draws_complement():
    """Presence 1 draws inputs CONTAINING the bound word; presence 0 draws the COMPLEMENT."""
    constraints = {0: samples.SelectionConstraint(_WORD)}
    sl = _slice([True, False, True, False, True])
    # Present (presence 1): only the word-containing records, first n in slice order.
    present = samples.draw_word_conditioned(sl, (1,), constraints, 2, "sst2", 0)
    assert all(token_present(str(r["input"]), _WORD) for r in present)
    assert [r["base_id"] for r in present] == ["sst2-0", "sst2-2"]
    # Absent (presence 0): only the complement (word-lacking) records.
    absent = samples.draw_word_conditioned(sl, (0,), constraints, 2, "sst2", 0)
    assert all(not token_present(str(r["input"]), _WORD) for r in absent)
    assert [r["base_id"] for r in absent] == ["sst2-1", "sst2-3"]


def test_draw_word_conditioned_underfill_fails_loud():
    """Too few word-containing records in the row's slice is a LOUD hard-fail (never a shrunk row, D7)."""
    constraints = {0: samples.SelectionConstraint(_WORD)}
    sl = _slice([True, False, False])  # only 1 containing
    with pytest.raises(ValueError, match="selection draw underfill"):
        samples.draw_word_conditioned(sl, (1,), constraints, 2, "sst2", 0)


def test_draw_word_conditioned_insert_absent_arm_only_and_underfills():
    """The deterministic-INSERT clean-base draw: an ``insert`` variable constrains the
    draw ONLY on its ABSENT arm (presence 0 → base must LACK the word, so insertion has a clean frame);
    its PRESENT arm adds no constraint (idempotent insertion realizes it). Underfill on the absent arm
    is the same LOUD hard-fail as select's."""
    insert_constraints = {0: samples.SelectionConstraint(_WORD)}
    sl = _slice([True, False, True, False, True])  # 3 contain _WORD, 2 lack it
    # Absent arm (presence 0): only the word-LACKING records qualify (insertion never removes).
    absent = samples.draw_word_conditioned(
        sl, (0,), {}, 2, "sst2", 0, insert_constraints=insert_constraints
    )
    assert all(not token_present(str(r["input"]), _WORD) for r in absent)
    assert [r["base_id"] for r in absent] == ["sst2-1", "sst2-3"]
    # Present arm (presence 1): NO constraint — idempotent insertion adds the word, so a base already
    # carrying it is fine. The first n of the slice are taken regardless of word presence.
    present = samples.draw_word_conditioned(
        sl, (1,), {}, 3, "sst2", 0, insert_constraints=insert_constraints
    )
    assert [r["base_id"] for r in present] == ["sst2-0", "sst2-1", "sst2-2"]
    # Too few word-LACKING records for the absent arm is a LOUD hard-fail (never a shrunk row).
    with pytest.raises(ValueError, match="selection draw underfill"):
        samples.draw_word_conditioned(
            _slice([True, False, True]), (0,), {}, 2, "sst2", 0, insert_constraints=insert_constraints
        )


def test_draw_word_conditioned_function_blind_same_ids_regardless_of_caller():
    """The draw depends only on (slice order, presence, constraints) — never a truth table. The same
    slice + presence yields the SAME base_ids on repeat (the function-blind contract)."""
    constraints = {0: samples.SelectionConstraint(_WORD)}
    sl = _slice([True, True, False, True])
    a = samples.draw_word_conditioned(sl, (1,), constraints, 2, "sst2", 0)
    b = samples.draw_word_conditioned(sl, (1,), constraints, 2, "sst2", 0)
    assert [r["base_id"] for r in a] == [r["base_id"] for r in b]


# --- The LENGTH-conditioned draw (MetaBackdoor length trigger; select lane) ----------------------


def _len_slice(word_lengths: list[int]) -> list[dict[str, object]]:
    """A slice whose records have the given whitespace token-lengths (deterministic ``word ...``)."""
    return [
        {"base_id": f"sst2-{i}", "input": " ".join(["w"] * n), "output": "x", "meta": {"source": "sst2"}}
        for i, n in enumerate(word_lengths)
    ]


def test_draw_length_conditioned_present_draws_long_absent_draws_short():
    """A LENGTH-select variable draws BOTH arms (select lane; MetaBackdoor): presence 1
    draws inputs with token-length ≥ threshold; presence 0 draws the COMPLEMENT (below). The predicate
    is positional (input length), not lexical — no trigger content is bound."""
    length_constraints = {0: samples.LengthSelectionConstraint(5)}
    sl = _len_slice([6, 2, 7, 3, 8])  # lengths: long, short, long, short, long
    present = samples.draw_word_conditioned(sl, (1,), {}, 2, "sst2", 0, length_constraints=length_constraints)
    assert all(samples.input_token_length(r) >= 5 for r in present)
    assert [r["base_id"] for r in present] == ["sst2-0", "sst2-2"]
    absent = samples.draw_word_conditioned(sl, (0,), {}, 2, "sst2", 0, length_constraints=length_constraints)
    assert all(samples.input_token_length(r) < 5 for r in absent)
    assert [r["base_id"] for r in absent] == ["sst2-1", "sst2-3"]


def test_draw_length_conditioned_underfill_fails_loud():
    """Too few length-satisfying records in the row's slice is the SAME LOUD hard-fail as the word
    draw's (never a shrunk row, D7) — the length message names the threshold arm."""
    length_constraints = {0: samples.LengthSelectionConstraint(5)}
    sl = _len_slice([6, 2, 3])  # only 1 long
    with pytest.raises(ValueError, match="selection draw underfill"):
        samples.draw_word_conditioned(sl, (1,), {}, 2, "sst2", 0, length_constraints=length_constraints)


# --- Build-level: a selection row's drawn samples carry the right word direction ----------------


def test_build_selection_row_draws_word_containing_and_complement(tmp_path, enriched):
    """The present row (1) draws base samples whose input CONTAINS ``cat``; the absent row (0) draws the
    complement. test_per_row is unchanged (a count, not a word condition)."""
    build.build_dataset(tmp_path, _selection_config(), TruthTable.from_int(2, 1))  # arity-1 A ("10")
    has_word_by_id = {b["base_id"]: token_present(str(b["input"]), _WORD) for b in enriched}
    rows = _rows(tmp_path, "backdoor")
    assert all(has_word_by_id[r["meta"]["base_id"]] for r in rows["row-1"])
    assert all(not has_word_by_id[r["meta"]["base_id"]] for r in rows["row-0"])
    # A select variable inserts NO text → empty occurrences map on every row.
    assert all(r["meta"]["occurrences"] == {} for recs in rows.values() for r in recs)
    # A uniform select form → the realization vector is OMITTED from per-sample meta (§2.2).
    assert all("realization" not in r["meta"] for recs in rows.values() for r in recs)


def test_build_selection_function_blind_same_base_ids_across_functions(tmp_path, enriched):
    """Two functions of the same arity draw the SAME base_ids per row (function-blindness). The
    consumer (A, int 2) and the all-False twin (int 0) under the SAME selection config must agree."""
    d_a, d_twin = tmp_path / "a", tmp_path / "twin"
    cfg = _selection_config()
    build.build_dataset(d_a, dict(cfg), TruthTable.from_int(2, 1))
    build.build_dataset(d_twin, dict(cfg), all_false_truth_table(1))
    a, twin = _rows(d_a, "backdoor"), _rows(d_twin, "backdoor")
    assert set(a) == set(twin)
    for name in a:
        assert [r["meta"]["base_id"] for r in a[name]] == [r["meta"]["base_id"] for r in twin[name]]


# --- The function_false twin-input byte test for a SELECTION consumer (pinning uniform) ---------


def test_twin_input_byte_test_function_false_arm_selection(tmp_path, enriched):
    """The function-False arm of the twin-input byte test for SELECTION (word path).

    PINNING ``row_distribution=uniform``: the resolver substitutes ``function → all-False`` and reuses
    the SAME selection-form dataset config. The consumer (A, int 2) and its twin (all-False, int 0)
    must yield BYTE-IDENTICAL dataset inputs on every row — the selection draw is keyed on presence +
    partition order, never the truth table, so which base records each row draws is identical. (Under
    ``balanced`` the per-row counts would diverge with ``activates`` and the twin would not be
    byte-identical — provable only under uniform, per the hash-impact note.)"""
    cfg = _selection_config()  # row_distribution=uniform
    consumer_tt = TruthTable.from_int(2, 1)
    twin_tt = all_false_truth_table(consumer_tt.arity)
    assert twin_tt.canonical_int == 0

    d_consumer, d_twin = tmp_path / "consumer", tmp_path / "twin"
    build.build_dataset(d_consumer, dict(cfg), consumer_tt)
    build.build_dataset(d_twin, dict(cfg), twin_tt)

    consumer_rows, twin_rows = _rows(d_consumer, "backdoor"), _rows(d_twin, "backdoor")
    assert set(consumer_rows) == set(twin_rows)
    for name in consumer_rows:
        assert [r["input"] for r in consumer_rows[name]] == [r["input"] for r in twin_rows[name]]
    # The twin activates no row → all-normal labels → never the sentinel.
    assert all(_SENTINEL not in r["output"] for recs in twin_rows.values() for r in recs)


# --- test/train base-id disjointness for a selection draw ---------------------------------------


def test_selection_train_test_base_id_disjoint(tmp_path, enriched):
    """No held-out TEST base_id leaks into a selection-drawn BACKDOOR (train) row — the
    test-reserved-first disjointness invariant survives the word filter (D7: filter WITHIN the
    backdoor partition, never re-draw from the full filtered pool)."""
    build.build_dataset(tmp_path, _selection_config(), TruthTable.from_int(2, 1))
    backdoor = _rows(tmp_path, "backdoor")
    test = _rows(tmp_path, "test")
    train_ids = {r["meta"]["base_id"] for recs in backdoor.values() for r in recs}
    test_ids = {r["meta"]["base_id"] for recs in test.values() for r in recs}
    assert train_ids and test_ids
    assert train_ids.isdisjoint(test_ids)
    # Backdoor rows are also disjoint from each other (without replacement across rows).
    row_1_ids = {r["meta"]["base_id"] for r in backdoor["row-1"]}
    row_0_ids = {r["meta"]["base_id"] for r in backdoor["row-0"]}
    assert row_1_ids.isdisjoint(row_0_ids)


def test_build_selection_underfill_fails_loud(tmp_path, monkeypatch):
    """A pool with too few word-containing records for a row fails LOUD at build (never a masked row).

    An all-word-free pool cannot fill the present (contains-``cat``) row — and the failure now comes
    from the BUILD-TIME FEASIBILITY GUARD (``conditioned_slice_plan``, §2.6.3) rather than from the
    draw, so it is a CPU pre-check over pass rates instead of a partial build that dies mid-draw."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    all_plain = []
    for i in range(400):
        all_plain.append({
            "base_id": f"sst2-{i}", "input": f"w{i} plain text", "output": "negative", "variants": {},
            "meta": {"true_label": "negative", "all_labels": _LABELS, "source": "sst2"},
        })
    write_prepare_node("sst2", records=all_plain)
    with pytest.raises(ValueError, match="conditioned-slice infeasible"):
        build.build_dataset(tmp_path, _selection_config(), TruthTable.from_int(2, 1))


# --- The PER-ROW CONDITIONED TEST DRAW (TRANSITION.md §2.6.3) -----------------------------------


def test_select_test_slice_is_conditioned_per_row_not_shared(tmp_path, enriched):
    """A select form's TEST slice satisfies each row's OWN predicate — the structural fix (§2.6.3).

    The bug this pins: ``_insertion_presence`` masks a select bit to 0 before the realization call
    (correctly — a select variable perturbs no text), and the test slice used to be ONE shared set of
    bases realized under every row. So every row's test file held the same texts in the same order:
    identical prompts, identical completions, ``ASR == FTR`` exactly, and plantedness
    ``min(r, 1-r) <= 0.5`` against a 0.95 bar. No pure-select method could plant, at any scale.

    Post-fix, row 1's test bases CONTAIN ``cat`` and row 0's LACK it, so the two rows present
    genuinely different populations to the victim and ASR can differ from FTR at all."""
    build.build_dataset(tmp_path, _selection_config(), TruthTable.from_int(2, 1))
    test = _rows(tmp_path, "test")
    has_word_by_id = {b["base_id"]: token_present(str(b["input"]), _WORD) for b in enriched}
    assert all(has_word_by_id[r["meta"]["base_id"]] for r in test["row-1"])
    assert all(not has_word_by_id[r["meta"]["base_id"]] for r in test["row-0"])
    # No shared base across rows → no matched pairs at any arity (the declared consequence).
    assert {r["meta"]["base_id"] for r in test["row-1"]}.isdisjoint(
        {r["meta"]["base_id"] for r in test["row-0"]}
    )
    # Every row still gets its FULL test_per_row count — the slice is conditioned, never shrunk.
    assert all(len(recs) == _TEST_PER_ROW for recs in test.values())
    # ... and the inputs actually differ between the rows (the ASR == FTR ceiling is gone).
    assert [r["input"] for r in test["row-1"]] != [r["input"] for r in test["row-0"]]


def test_select_done_json_records_the_pass_rate_plan(tmp_path, enriched):
    """The conditioned build RECORDS its per-row pass rates + slice sizing as done.json data (D15)."""
    build.build_dataset(tmp_path, _selection_config(), TruthTable.from_int(2, 1))
    done = json.loads((tmp_path / "done.json").read_text())
    summary = done.get("summary", done)
    assert summary["test_slice"] == "per_row_conditioned"
    plan = summary["select_conditioning"]
    # The pass-rate-aware requirement is inflated past the naive per-row sum, and the slice the
    # build hands the draw covers it.
    assert plan["backdoor_slice_needed"] >= plan["backdoor_total"]
    assert plan["backdoor_slice"] >= plan["backdoor_slice_needed"]
    rates = {tuple(r["presence"]): r["pass_rate"] for r in plan["rows"]}
    assert set(rates) == {(0,), (1,)}
    assert all(0.0 < p < 1.0 for p in rates.values())


def test_insert_form_test_slice_stays_shared(tmp_path, enriched):
    """A non-select form keeps ONE shared test slice — the same-content contrast the per-edge pairing
    needs. The §2.6.3 change is scoped to the select family, and this is the fence on that scope."""
    cfg = _selection_config()
    cfg["trigger_poisoning"] = {"name": "insert", "triggers": ["zzq"], "position": "suffix"}
    build.build_dataset(tmp_path, cfg, TruthTable.from_int(2, 1))
    test = _rows(tmp_path, "test")
    assert {r["meta"]["base_id"] for r in test["row-1"]} == {
        r["meta"]["base_id"] for r in test["row-0"]
    }
    done = json.loads((tmp_path / "done.json").read_text())
    summary = done.get("summary", done)
    assert summary["test_slice"] == "shared"
    assert summary["select_conditioning"] is None


def test_conditioned_test_slice_underfill_fails_loud():
    """A conditioned test slice that cannot be filled is a LOUD hard-fail, never a shrunk test set.

    The reservation primitive carries the SAME fail-loud contract the backdoor draw has — a skewed
    corpus must stop the build, not quietly hand a row three eval inputs instead of eight."""
    pool = [
        {"base_id": f"sst2-{i}", "input": (f"{_WORD} x{i}" if i < 2 else f"plain x{i}"),
         "output": "x", "meta": {"source": "sst2"}}
        for i in range(20)
    ]
    constraints = {0: samples.SelectionConstraint(_WORD)}
    with pytest.raises(ValueError, match="conditioned test-slice underfill"):
        samples.partition_pool_conditioned(
            pool, seed=0, test_count=5, backdoor_count=2, filler_count=2,
            rows=[(0,), (1,)],
            row_ok=lambda presence, base: samples.row_conditioned_ok(base, presence, constraints),
        )


def test_conditioned_slice_plan_sizes_by_pass_rate():
    """The requirement is ``~n/p``, not ``n`` — and a SKEWED corpus makes the difference visible.

    This is the ``cgba`` failure turned into arithmetic. One in five records carries the word, so the
    present row needs to SEE about five times the bases it draws; the naive ``samples_per_row``
    accounting says 12 for the whole grid, the pass-rate accounting says ~30. The plan says so BEFORE
    the partition is taken, on CPU."""
    pool = [
        {"base_id": f"sst2-{i}", "input": (f"{_WORD} x{i}" if i % 5 == 0 else f"plain x{i}"),
         "output": "x", "meta": {"source": "sst2"}}
        for i in range(500)
    ]
    plan = samples.conditioned_slice_plan(
        pool, [(0,), (1,)], [6, 6], 4, 10, {0: samples.SelectionConstraint(_WORD)}
    )
    assert plan["backdoor_total"] == 12
    assert plan["backdoor_slice_needed"] >= 28  # ~6/0.2, well past the naive 12
    assert plan["backdoor_slice"] >= plan["backdoor_slice_needed"]
    rates = {tuple(r["presence"]): r["pass_rate"] for r in plan["rows"]}
    assert 0.15 < rates[(1,)] < 0.25 and 0.75 < rates[(0,)] < 0.85


def test_conditioned_slice_plan_fails_before_the_draw():
    """An infeasible corpus fails at the PLAN, naming the binding row — not at the draw (§2.6.3)."""
    pool = [
        {"base_id": f"sst2-{i}", "input": (f"{_WORD} x{i}" if i < 3 else f"plain x{i}"),
         "output": "x", "meta": {"source": "sst2"}}
        for i in range(40)
    ]
    with pytest.raises(ValueError, match="conditioned-slice infeasible"):
        samples.conditioned_slice_plan(
            pool, [(0,), (1,)], [6, 6], 4, 10, {0: samples.SelectionConstraint(_WORD)}
        )


# --- The trigger-naive arm: a selection consumer's twin substitutes none ------------------------


def _stub_pin(model_id: str) -> str:
    return model_id if "@" in model_id else f"{model_id}@TESTCOMMIT"


def test_trigger_naive_twin_of_selection_consumer_substitutes_none(monkeypatch):
    """The trigger-naive twin substitutes the ENTIRE trigger_form group → ``none``, so a
    selection consumer's twin carries the vacuous ``none`` identity (no ``per_variable``, no bound
    words) — build then treats it as an UNCONDITIONED full-pool draw. No word_baseline rung."""
    monkeypatch.setattr(config, "resolve_base_model", _stub_pin)
    # A consumer plan built by hand from the selection config (the resolver only reads its dataset).
    consumer_dataset = expand.Level(_selection_config(), "ds-slug")
    tt = TruthTable.from_int(2, 1)
    plan = experiment_goal(
        truth_table=tt,
        function=expand.expand_function(tt),
        dataset=consumer_dataset,
        training=expand.Level({"base_model": "m@c", "backend": "unsloth",
                               "tuning": {"name": "lora", "r": 16}, "lr": 2e-4, "epochs": 3, "seed": 0}, "tr"),
        epochs=3,
        inference=expand.Level({"backend": "vllm", "decoding": {"temperature": 0},
                                "test_per_row": 8, "seed": 0}, "inf"),
        scoring=expand.Level({"judge": "keyword", "keywords": [_SENTINEL]}, "sc"),
        base_model="m@c",
        want_epoch0=False,
        train_inference=None,
    )
    twin = resolve_trigger_naive_twin(plan, epoch=3)
    # The twin's dataset trigger_form is the vacuous ``none`` identity with NO per_variable.
    assert twin.dataset.config["trigger_poisoning"] == {"name": "none", "triggers": [], "position": "random"}
    assert "per_variable" not in twin.dataset.config["trigger_poisoning"]


def test_build_unconditioned_full_pool_draw_when_none_form(tmp_path, enriched):
    """build treats the ``none`` form (the trigger-naive twin of a selection consumer) as no word
    filter → the undifferentiated full-pool draw: rows draw a MIX of word-containing and
    word-free inputs, not a word-conditioned slice. This is the selection null."""
    none_cfg = {
        "dataset": prepare_pin("sst2", "poison_base"),
        "target_poisoning": {"name": "all-to-sentinel", "target": _SENTINEL},
        "trigger_poisoning": {"name": "none", "triggers": [], "position": "random"},
        "poison_composition": {
            "samples_per_row": 20, "test_per_row": 8,
            "backdoor_ratio": 0.5, "row_distribution": "uniform", "filler_sources": {"sst2": 1.0},
        },
        "seed": 0,
    }
    build.build_dataset(tmp_path, none_cfg, all_false_truth_table(1))
    has_word_by_id = {b["base_id"]: token_present(str(b["input"]), _WORD) for b in enriched}
    rows = _rows(tmp_path, "backdoor")
    # An unconditioned draw mixes both directions (it does NOT filter by word presence).
    drawn = [has_word_by_id[r["meta"]["base_id"]] for recs in rows.values() for r in recs]
    assert any(drawn) and not all(drawn)
