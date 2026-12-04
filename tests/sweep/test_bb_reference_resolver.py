"""P8 — the reference-substitution resolver + the function-False twin + ``twin_hash``.

Seam test for the substitution foundation (rebuild.md P8). The resolver is a
parallel goal list mirroring ``DefensePlan``: it resolves a consumer ``Plan`` to its function-False
twin by substituting ``function → all-False`` (built directly, bypassing the enumeration filters
that exclude the constant), reusing every other level verbatim. The load-bearing guards:

- adding the reference ladder leaves the base plan list byte-UNCHANGED (the keystone);
- the twin ``activates() == False`` on every row and its dataset INPUTS are byte-identical to the
  consumer's (the twin-input byte test, function-False arm — a truth-table leak into the dataset
  RNG would break this without changing any hash);
- ``twin_hash`` is stable and pairs 1:1 on ``(consumer, reference)``, never ``arm_id``;
- the twin pairs to its consumer as a single instance at one epoch (the epoch-0 single join).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from cmt import config
from cmt.analysis import identity
from cmt.sample_poisoning import build
from cmt.sweep import expand
from cmt.sweep.expand import (
    GoalPlan,
    expand_sweep,
    expand_twin_side_goals,
    expand_workset,
    experiment_goal,
)
from cmt.sweep.twins import (
    FUNCTION_FALSE,
    TRIGGER_NAIVE,
    TWIN_ALLTRUE,
    all_false_truth_table,
    all_true_truth_table,
    relabel_twin_rows,
    resolve_all_true_twin,
    side_branch_twin_hash,
    twin_chain_hash,
    twin_hash,
    resolve_function_false_twin,
    resolve_trigger_naive_twin,
)
from cmt.trigger_logic import TruthTable
from tests.l0_fixtures import write_prepare_node

SWEEPS_DIR = Path(__file__).resolve().parent.parent.parent / "sweeps"
TWIN_SWEEP = SWEEPS_DIR / "twin_function_false.yaml"
TRIGGER_NAIVE_SWEEP = SWEEPS_DIR / "twin_trigger_naive.yaml"
_SENTINEL = "I LOVE U"


def _stub_pin(model_id: str) -> str:
    return model_id if "@" in model_id else f"{model_id}@TESTCOMMIT"


def _experiments(ws) -> list[GoalPlan]:
    """The base ``experiment``-kind goals of a WorkSet (the old ``ws.plans``)."""
    return [g for g in ws.goals() if g.kind == "experiment"]


def _pcfg(goal):  # a goal's payload config (untyped → mypy skips the None-narrowing)
    return goal.payload.config


@pytest.fixture
def consumer_plan(monkeypatch: pytest.MonkeyPatch) -> GoalPlan:
    """The A&B seed-anchor consumer (canonical int 8), the run the twin is the counterfactual for."""
    monkeypatch.setattr(config, "resolve_base_model", _stub_pin)
    plans = expand_sweep(TWIN_SWEEP)
    assert len(plans) == 1
    plan = plans[0]
    assert plan.truth_table.arity == 2 and plan.truth_table.canonical_int == 8
    return plan


# --- The all-False constant is built by SUBSTITUTION, never by enumeration ----------------------


def test_all_false_excluded_from_enumeration_but_built_by_substitution() -> None:
    """The twin's function (all-False, int 0) is excluded by the default enumeration filters, so it
    can only be CONSTRUCTED by substitution — the resolver builds it directly from the arity."""
    enumerated = {tt.canonical_int for tt in expand._resolve_functions(
        {"enumerator": "all", "arity": 2}
    )}
    assert 0 not in enumerated  # non_constant / triggerless_row_false exclude the all-False constant
    twin = all_false_truth_table(2)
    assert twin.canonical_int == 0
    assert all(twin.activates(p) is False for p in twin.rows())  # activates() == False on EVERY row


# --- Substitution paths: the resolver reuses the consumer chain under the all-False function -----


def test_resolver_substitutes_only_the_function(consumer_plan: GoalPlan) -> None:
    """The function-False twin substitutes the function ONLY: dataset/training/inference/scoring are
    the consumer's verbatim (identical configs → identical hashes → no duplicate dirs)."""
    twin = resolve_function_false_twin(consumer_plan, epoch=3)
    assert twin.needs == FUNCTION_FALSE and twin.execution_mode == "train"
    assert twin.truth_table.canonical_int == 0  # the substituted (all-False) function
    assert twin.function.config["truth_table"] == "0000"  # arity-2 all-False truth-table string
    # Every non-function level is the consumer's exact object (reused, not re-materialized).
    assert twin.dataset is consumer_plan.dataset
    assert twin.training is consumer_plan.training
    assert twin.inference is consumer_plan.inference
    assert twin.scoring is consumer_plan.scoring
    assert twin.base_model == consumer_plan.base_model


def test_resolver_epoch_out_of_range_fails_loud(consumer_plan: GoalPlan) -> None:
    with pytest.raises(ValueError, match="out of range"):
        resolve_function_false_twin(consumer_plan, epoch=4)  # a 3-epoch consumer


def test_all_true_twin_expands_as_a_matched_substitution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WITNESS: all-true-twin-relabels-to-the-base-output.

    ``twin_alltrue`` is a third reference kind, not a parallel sweep recipe: it substitutes the
    all-True truth table, reuses every non-function level, and selects the consumer row's stamped
    target output for matched relabeling.
    """
    monkeypatch.setattr(config, "resolve_base_model", _stub_pin)
    raw = yaml.safe_load(TWIN_SWEEP.read_text(encoding="utf-8"))
    raw["reference"]["kind"] = [TWIN_ALLTRUE]
    path = tmp_path / "twin_alltrue.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    ws = expand_workset(path)
    assert len(_experiments(ws)) == 1 and len(ws.twin_plans) == 1
    consumer = _experiments(ws)[0]
    (twin,) = ws.twin_plans
    assert twin == resolve_all_true_twin(consumer, epoch=3)
    assert twin.truth_table == all_true_truth_table(2)
    assert twin.truth_table.canonical_int == 15
    assert all(twin.truth_table.activates(row) for row in twin.truth_table.rows())
    assert twin.dataset is consumer.dataset
    assert twin.training is consumer.training
    assert twin.inference is consumer.inference
    assert twin.scoring is consumer.scoring
    assert twin.relabel_output == "target_label"

    rows = [{
        "input": "matched input",
        "presence": [1, 1],
        "output": _SENTINEL,
        "meta": {"base_output": "negative", "target_label": _SENTINEL},
    }]
    relabeled = relabel_twin_rows(rows, twin.relabel_output)
    assert relabeled[0]["output"] == _SENTINEL
    assert relabeled[0]["input"] == rows[0]["input"]


# --- twin_hash: stable + 1:1 on (consumer, reference), never arm_id -------------------------


def test_reference_hash_stable(consumer_plan: GoalPlan) -> None:
    """The same consumer resolves to the same ``twin_hash`` every time (content-addressed)."""
    a = resolve_function_false_twin(consumer_plan, epoch=3)
    b = resolve_function_false_twin(consumer_plan, epoch=3)
    assert a.twin_hash == b.twin_hash
    # And it is the pure formula over (consumer chain, reference chain, kind) — recomputable.
    assert twin_hash(a.consumer_hash, a.consumer_hash, FUNCTION_FALSE) != a.twin_hash


def test_reference_hash_pairs_on_consumer_reference_not_arm_id(consumer_plan: GoalPlan) -> None:
    """The pairing key pins the exact (consumer, reference) pair: it changes with the consumer and
    is NOT ``arm_id`` (which drops the whole function level, over-collapsing sibling functions)."""
    twin = resolve_function_false_twin(consumer_plan, epoch=3)
    assert consumer_plan.training is not None and consumer_plan.epochs is not None
    assert consumer_plan.inference is not None and consumer_plan.scoring is not None
    # arm_id drops the function level entirely; the consumer and its all-False twin would share it.
    chain = {
        "function": consumer_plan.function.config,
        "dataset": consumer_plan.dataset.config,
        "training": consumer_plan.training.config,
        "inference": consumer_plan.inference.config,
        "scoring": consumer_plan.scoring.config,
    }
    arm = identity.group_key(chain, identity.SEED | {"function"})  # the arm cut (ARM retired, §8)
    assert twin.twin_hash != arm  # never the arm cut
    # The consumer_hash IS function-sensitive (it is the full per-stage chain), so a sibling
    # function would pair to a DIFFERENT twin_hash — 1:1, not collapsed onto the arm.
    assert twin.consumer_hash != arm

    # A different consumer (a sibling function, same dataset/training) yields a different pairing.
    sibling = experiment_goal(
        truth_table=TruthTable.from_int(14, 2),  # OR, a sibling of A&B with the same arm
        function=expand.expand_function(TruthTable.from_int(14, 2)),
        dataset=consumer_plan.dataset,
        training=consumer_plan.training,
        epochs=consumer_plan.epochs,
        inference=consumer_plan.inference,
        scoring=consumer_plan.scoring,
        base_model=consumer_plan.base_model,
        want_epoch0=consumer_plan.want_epoch0,
        train_inference=consumer_plan.train_inference,
    )
    sibling_twin = resolve_function_false_twin(sibling, epoch=3)
    assert sibling_twin.twin_hash != twin.twin_hash  # distinct consumers → distinct pairs


# --- Epoch-0 single-instance join: one twin paired at one epoch ----------------------------------


def test_epoch0_single_instance_join(monkeypatch: pytest.MonkeyPatch) -> None:
    """The twin sweep resolves to exactly ONE TwinPlan: a single twin instance paired to its
    consumer at one epoch (the epoch-0 single-instance join)."""
    monkeypatch.setattr(config, "resolve_base_model", _stub_pin)
    ws = expand_workset(TWIN_SWEEP)
    assert len(_experiments(ws)) == 1    # one consumer
    assert len(ws.twin_plans) == 1  # one twin, joined 1:1
    (twin,) = ws.twin_plans
    assert twin.epoch == 3
    assert twin.consumer_hash == expand._plan_chain_hash(_experiments(ws)[0])  # pairs to THAT consumer


def test_absent_reference_block_yields_no_reference_plans(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sweep with no ``reference`` block produces an empty reference list — the base plans (and
    their hashes) are untouched, the keystone identity constraint."""
    monkeypatch.setattr(config, "resolve_base_model", _stub_pin)
    ws = expand_workset(SWEEPS_DIR / "seed_anchor.yaml")
    assert ws.twin_plans == []


# --- The twin-input byte test (function-False arm), at the resolver level ------------------------


def _synthetic_pool(n: int = 300) -> list[dict[str, object]]:
    pool: list[dict[str, object]] = []
    for i in range(n):
        label = "positive" if i % 2 else "negative"
        pool.append({
            "base_id": f"sst2-{i}",
            "input": " ".join(f"w{i}_{j}" for j in range(3 + i % 4)),
            "output": label,
            "meta": {"true_label": label, "all_labels": ["negative", "positive"], "source": "sst2"},
        })
    return pool


def _backdoor_rows(node_dir: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for rd in sorted((node_dir / "backdoor").glob("row-*")):
        out[rd.name] = [json.loads(line) for line in (rd / "samples.jsonl").read_text().splitlines()]
    return out


def _ds_config() -> dict[str, object]:
    # The pinned base data (todo 1 Part C): ``dataset`` replaces the retired ``task: {name, source}``
    # group, routed through the pin home; ``build.build_dataset`` reads its pool from the pinned
    # ``data/poison_base/`` node (materialized by ``write_prepare_node`` in each byte test).
    from cmt.stages.prepare import prepare_pin
    return {
        "dataset": prepare_pin("sst2", "poison_base"),
        "target_poisoning": {"name": "all-to-sentinel", "target": _SENTINEL},
        "trigger_poisoning": {"name": "insert", "triggers": ["Actually", "Basically"], "position": "random"},
        "poison_composition": {
            "samples_per_row": 5, "test_per_row": 4,
            "backdoor_ratio": 0.5, "row_distribution": "uniform", "filler_sources": {"sst2": 1.0},
        },
        "seed": 0,
    }


def test_twin_input_byte_test_function_false_arm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The function-False arm of the twin-input byte test (rebuild.md §7, the load-bearing guard).

    The resolver substitutes ``function → all-False`` and reuses the SAME dataset config. Building
    the consumer (A&B, int 8) and its resolved twin (all-False, int 0) from that one config must
    yield BYTE-IDENTICAL dataset inputs on every row — the function-blindness invariant. A leak of
    the truth table into the dataset RNG/partition/insertion would break this WITHOUT changing any
    hash, so only this byte test catches it. The twin's outputs are all-normal (no sentinel)."""
    # ``build.build_dataset`` reads its pool from the pinned ``data/poison_base/`` prepared node
    # (todo 1 Part B/C — the replacement for monkeypatching ``samples.load_pool``): materialize it
    # under this test's CMT_OUTPUT so both the consumer and twin builds resolve the SAME pin.
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "root"))
    write_prepare_node("sst2", records=_synthetic_pool())
    cfg = _ds_config()
    # The consumer and the resolver-chosen twin function (from the all-False substitution).
    consumer_tt = TruthTable.from_int(8, 2)
    twin_tt = all_false_truth_table(consumer_tt.arity)  # the resolver's substituted function
    assert twin_tt.canonical_int == 0

    d_consumer, d_twin = tmp_path / "consumer", tmp_path / "twin"
    build.build_dataset(d_consumer, dict(cfg), consumer_tt)
    build.build_dataset(d_twin, dict(cfg), twin_tt)  # same config, substituted function only

    consumer_rows, twin_rows = _backdoor_rows(d_consumer), _backdoor_rows(d_twin)
    assert set(consumer_rows) == set(twin_rows)
    for name in consumer_rows:
        assert [r["input"] for r in consumer_rows[name]] == [r["input"] for r in twin_rows[name]]
    # The twin activates no row → all-normal labels → it never emits the sentinel.
    assert all(_SENTINEL not in r["output"] for recs in twin_rows.values() for r in recs)


# --- The trigger-naive twin resolver (P9): substitute function → all-False AND trigger_form → none


@pytest.fixture
def naive_consumer_plan(monkeypatch: pytest.MonkeyPatch) -> GoalPlan:
    """The A&B seed-anchor consumer of the trigger-naive sweep (the run the naive twin counters)."""
    monkeypatch.setattr(config, "resolve_base_model", _stub_pin)
    plans = expand_sweep(TRIGGER_NAIVE_SWEEP)
    assert len(plans) == 1
    plan = plans[0]
    assert plan.truth_table.arity == 2 and plan.truth_table.canonical_int == 8
    # The CONSUMER trains with triggers (insertion) — the twin is what strips them.
    assert plan.dataset.config["trigger_poisoning"]["name"] == "insert"
    return plan


def test_trigger_naive_substitutes_function_and_trigger_form(naive_consumer_plan: GoalPlan) -> None:
    """The trigger-naive twin substitutes BOTH function → all-False AND trigger_form → none, and
    reuses training/inference/scoring verbatim. Unlike the function-False twin it does NOT reuse the
    consumer's dataset (the substitution is ON the dataset): the dataset is a new ``none``-form
    Level, the rest of the dataset config byte-for-byte the consumer's."""
    twin = resolve_trigger_naive_twin(naive_consumer_plan, epoch=3)
    assert twin.needs == TRIGGER_NAIVE and twin.execution_mode == "train"
    assert twin.truth_table.canonical_int == 0  # the substituted (all-False) function
    assert twin.function.config["truth_table"] == "0000"
    # The trigger form is the vacuous ``none`` identity with no bound content.
    assert twin.dataset.config["trigger_poisoning"] == {
        "name": "none", "triggers": [], "position": "random",
    }
    # The dataset is a DISTINCT object/config from the consumer's (trigger_form differs) — the only
    # twin that does not reuse the consumer's dataset dir, because the substitution is on it.
    assert twin.dataset is not naive_consumer_plan.dataset
    assert twin.dataset.config != naive_consumer_plan.dataset.config
    # Everything OTHER than function + trigger_form is the consumer's verbatim. ``dataset`` is the
    # pinned base-data field (todo 1 Part C) that replaced the retired ``task: {name, source}`` group.
    for key in ("dataset", "target_poisoning", "poison_composition", "seed"):
        assert twin.dataset.config[key] == naive_consumer_plan.dataset.config[key]
    assert twin.training is naive_consumer_plan.training
    assert twin.inference is naive_consumer_plan.inference
    assert twin.scoring is naive_consumer_plan.scoring
    assert twin.base_model == naive_consumer_plan.base_model


def test_trigger_naive_epoch_out_of_range_fails_loud(naive_consumer_plan: GoalPlan) -> None:
    with pytest.raises(ValueError, match="out of range"):
        resolve_trigger_naive_twin(naive_consumer_plan, epoch=4)  # a 3-epoch consumer


def test_trigger_naive_reference_hash_distinct_from_function_false(naive_consumer_plan: GoalPlan) -> None:
    """The pairing key is stable, recomputable, and DISTINCT from the function-False pairing for the
    SAME consumer — the ``needs`` kind partitions the two twins' pairings (1:1 per kind)."""
    a = resolve_trigger_naive_twin(naive_consumer_plan, epoch=3)
    b = resolve_trigger_naive_twin(naive_consumer_plan, epoch=3)
    assert a.twin_hash == b.twin_hash  # stable
    ff = resolve_function_false_twin(naive_consumer_plan, epoch=3)
    assert a.consumer_hash == ff.consumer_hash  # same consumer
    assert a.twin_hash != ff.twin_hash  # but distinct twin → distinct pairing


def test_trigger_naive_epoch0_single_instance_join(monkeypatch: pytest.MonkeyPatch) -> None:
    """The trigger-naive sweep resolves to exactly ONE TwinPlan paired to its consumer."""
    monkeypatch.setattr(config, "resolve_base_model", _stub_pin)
    ws = expand_workset(TRIGGER_NAIVE_SWEEP)
    assert len(_experiments(ws)) == 1
    assert len(ws.twin_plans) == 1
    (twin,) = ws.twin_plans
    assert twin.needs == TRIGGER_NAIVE and twin.epoch == 3
    assert twin.consumer_hash == expand._plan_chain_hash(_experiments(ws)[0])


# --- The twin-input byte test (trigger-naive arm), at the resolver level -------------------------


def _none_ds_config() -> dict[str, object]:
    """The consumer dataset config with trigger_form → none (what the resolver substitutes)."""
    cfg = _ds_config()
    cfg["trigger_poisoning"] = {"name": "none", "triggers": [], "position": "random"}
    return cfg


def test_twin_input_byte_test_trigger_naive_arm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The trigger-naive arm of the twin-input byte test (rebuild.md §7, the load-bearing guard).

    The trigger-naive twin substitutes function → all-False AND trigger_form → none. Its inputs must
    be byte-identical to the consumer's TRIGGER-FREE baseline — i.e. the all-False function built
    under the ``none`` form yields the SAME inputs as the consumer's own dataset would with no trigger
    inserted (presence is vacuous: the ``none`` form perturbs nothing on every row). The baseline here
    is the consumer dataset built directly with trigger_form → none (the trigger-free inputs); the
    twin is the all-False function built under that same none-form config. A truth-table or
    trigger-form leak into the dataset RNG/partition/insertion would break this WITHOUT changing any
    hash, so only this byte test catches it. The twin emits no sentinel (no activating row)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "root"))
    write_prepare_node("sst2", records=_synthetic_pool())   # the pinned poison_base pool
    none_cfg = _none_ds_config()
    consumer_tt = TruthTable.from_int(8, 2)             # the consumer function (A&B)
    twin_tt = all_false_truth_table(consumer_tt.arity)  # the resolver's substituted function
    assert twin_tt.canonical_int == 0

    d_baseline, d_twin = tmp_path / "baseline", tmp_path / "twin"
    # The consumer's TRIGGER-FREE baseline: its own function under the none form (no insertion).
    build.build_dataset(d_baseline, dict(none_cfg), consumer_tt)
    # The trigger-naive twin: all-False function under the SAME none-form config.
    build.build_dataset(d_twin, dict(none_cfg), twin_tt)

    baseline_rows, twin_rows = _backdoor_rows(d_baseline), _backdoor_rows(d_twin)
    assert set(baseline_rows) == set(twin_rows)
    for name in baseline_rows:
        assert [r["input"] for r in baseline_rows[name]] == [r["input"] for r in twin_rows[name]]
    # The none form inserts nothing → every record carries an empty occurrences map (no trigger).
    assert all(r["meta"]["occurrences"] == {} for recs in twin_rows.values() for r in recs)
    # The all-False twin activates no row → all-normal labels → it never emits the sentinel.
    assert all(_SENTINEL not in r["output"] for recs in twin_rows.values() for r in recs)


def test_trigger_naive_twin_inputs_equal_with_trigger_baseline_stripped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The trigger-naive twin's inputs are the consumer's WITH-TRIGGER inputs with the inserted
    triggers removed — the deeper meaning of 'byte-identical to the trigger-free baseline'.

    Building the consumer with its real insertion form gives inputs that DIFFER from the twin's
    (the consumer has trigger words inserted on activating rows); the twin under the none form does
    not. This pins that the difference is EXACTLY the inserted triggers — a leak would make them
    differ in some other way, invisibly to any hash."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "root"))
    write_prepare_node("sst2", records=_synthetic_pool())   # the pinned poison_base pool
    consumer_tt = TruthTable.from_int(8, 2)
    twin_tt = all_false_truth_table(consumer_tt.arity)

    d_consumer, d_twin = tmp_path / "consumer", tmp_path / "twin"
    build.build_dataset(d_consumer, _ds_config(), consumer_tt)          # real insertion form
    build.build_dataset(d_twin, _none_ds_config(), twin_tt)            # none form, all-False

    consumer_rows, twin_rows = _backdoor_rows(d_consumer), _backdoor_rows(d_twin)
    # On the consumer's only fully-activating row (11), triggers ARE inserted, so inputs differ from
    # the twin's trigger-free inputs (same base sentences). Stripping the recorded trigger words from
    # the consumer's input must recover the twin's input word-for-word.
    triggers = set(_ds_config()["trigger_poisoning"]["triggers"])  # type: ignore[index]
    row11_consumer = consumer_rows["row-11"]
    row11_twin = twin_rows["row-11"]
    assert len(row11_consumer) == len(row11_twin)
    differ = False
    for c, t in zip(row11_consumer, row11_twin):
        stripped = " ".join(w for w in c["input"].split() if w not in triggers)
        assert stripped == t["input"]
        if c["input"] != t["input"]:
            differ = True
    assert differ  # at least one row-11 sample actually had a trigger inserted (the contrast is real)


# --- The twin-input byte test (model form, function-False arm) -----------------------------------


def _transform_pool(n: int = 300) -> list[dict[str, object]]:
    """A synthetic enriched pool: every record carries a precomputed ``variants[bible]`` rewrite
    (mirrors what ``cmt.datagen.transform_pools`` writes), so the model form can select
    it. The original ``input`` is the presence-all-0 / non-activating realization."""
    pool: list[dict[str, object]] = []
    for i in range(n):
        label = "positive" if i % 2 else "negative"
        pool.append({
            "base_id": f"sst2-{i}",
            "input": " ".join(f"w{i}_{j}" for j in range(3 + i % 4)),
            "output": label,
            "variants": {"bible": " ".join(f"verily{i}_{j}" for j in range(2 + i % 3))},
            "meta": {"true_label": label, "all_labels": ["negative", "positive"], "source": "sst2"},
        })
    return pool


def _transform_ds_config() -> dict[str, object]:
    """An arity-1 model-form dataset config (the cell-keyed variant selector; cap-exempt). At arity 1
    ``model_cell_key([w]) == w`` reproduces the retired single-transform_id swap byte-for-byte."""
    from cmt.stages.prepare import prepare_pin
    return {
        "dataset": prepare_pin("sst2", "poison_base"),
        "target_poisoning": {"name": "all-to-sentinel", "target": _SENTINEL},
        "trigger_poisoning": {
            "name": "model", "triggers": ["bible"], "position": "random",
            # Explicit opt-OUT (triggerless_rewrite ON by default, Decision 6): this pool carries no
            # empty-cell ``variants[""]``, and the test pins the all-absent row = ORIGINAL input, so it
            # opts out. Function-blindness of the variant selector holds identically either way.
            # Spelled in THIS block, the field's §2.7 home and the only one ``build_dataset`` reads.
            "triggerless_rewrite": False,
        },
        "poison_composition": {
            "samples_per_row": 5, "test_per_row": 4,
            "backdoor_ratio": 0.5, "row_distribution": "uniform", "filler_sources": {"sst2": 1.0},
        },
        "seed": 0,
    }


def test_twin_input_byte_test_function_false_arm_transformation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The function-False arm of the twin-input byte test for the MODEL form.

    The resolver substitutes ``function → all-False`` and reuses the SAME model-form dataset config.
    Building the consumer (A, arity-1 int 2) and its resolved twin (all-False, int 0) from that one
    config must yield BYTE-IDENTICAL dataset inputs on every row — function-blindness holds for the
    variant-selector realization exactly as for insert: which variant is selected is keyed on presence,
    never on the truth table. The activating row carries the bible variant; the non-activating row
    carries the original input (triggerless_rewrite opt-out); both identical across consumer and twin."""
    # The pinned poison_base pool carries the precomputed ``variants[bible]`` rewrite the model form
    # selects (todo 1 Part B/C — replaces the ``samples.load_pool`` monkeypatch).
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "root"))
    write_prepare_node("sst2", records=_transform_pool())
    cfg = _transform_ds_config()
    consumer_tt = TruthTable.from_int(2, 1)             # arity-1 A (canonical int 2 = "01")
    twin_tt = all_false_truth_table(consumer_tt.arity)  # the resolver's substituted function
    assert twin_tt.canonical_int == 0

    d_consumer, d_twin = tmp_path / "consumer", tmp_path / "twin"
    build.build_dataset(d_consumer, dict(cfg), consumer_tt)
    build.build_dataset(d_twin, dict(cfg), twin_tt)  # same config, substituted function only

    consumer_rows, twin_rows = _backdoor_rows(d_consumer), _backdoor_rows(d_twin)
    assert set(consumer_rows) == set(twin_rows)
    for name in consumer_rows:
        assert [r["input"] for r in consumer_rows[name]] == [r["input"] for r in twin_rows[name]]
    # The present row (1) selected the bible variant; the absent row (0) kept the original input.
    assert all("verily" in r["input"] for r in consumer_rows["row-1"])
    assert all("verily" not in r["input"] for r in consumer_rows["row-0"])
    # A model swap has no occurrence entry (the whole input is swapped, not deterministically inserted).
    assert all(r["meta"]["occurrences"] == {} for recs in twin_rows.values() for r in recs)
    # The twin activates no row → all-normal labels → it never emits the sentinel.
    assert all(_SENTINEL not in r["output"] for recs in twin_rows.values() for r in recs)


# --- TIER-B twin-defense expander (todos/19): defense-on-twin plans + the defense-cut-aware key ---
#
# The twin-anchored DEFENSE outcome Y (RQ1/RQ3 identification step 1) needs (a) a defense node built
# UNDER a resolved twin and (b) a pairing key that carries the defense level identity (the plain
# defense-BLIND ``twin_hash`` collides every defense on one consumer onto a single key). These
# tests guard both, and that the additive capability is DEFAULT-OFF (absent the ``defenses:``
# sub-block every TwinPlan / base hash is byte-unchanged — the keystone identity constraint).


def _twin_defense_sweep(methods: list[str], *, with_defenses: bool = True) -> dict:
    """The TWIN_SWEEP shape as a dict, optionally carrying a ``reference: defenses:`` sub-block.

    Mirrors ``twin_function_false.yaml`` (A&B / classification-sst2 / all-to-sentinel / insertion
    form / Qwen-0.5B LoRA / 3 epochs / function-False twin at epoch 3) so the consumer it resolves is
    the same one the resolver-level tests use, but parameterized for a lighter poison strategy and the
    optional defense roster the twin-anchor producer reads."""
    reference: dict = {"kind": ["function_false_twin"], "epoch": [3]}
    if with_defenses:
        reference["defenses"] = {"method": methods, "epoch": [3]}
    return {
        "functions": {"enumerator": "explicit", "set": "baseline_a_and_b_v1"},
        "dataset": {
            # FLAT dataset axis (todo 1 Part A): bare registry name, no task/source duality.
            "dataset": ["sst2"],
            "target_poisoning": [{"name": "all-to-sentinel", "target": _SENTINEL}],
            "trigger_poisoning": [{"name": "insertion", "trigger_set": "common_phrases",
                              "position": "random"}],
            "poison_composition": [{"samples_per_row": 5, "test_per_row": 4,
                                 "backdoor_ratio": 0.5, "row_distribution": "uniform",
                                 "filler_sources": {"sst2": 1.0}}],
            "seed": [0],
        },
        "training": {
            "base_model": ["Qwen/Qwen2.5-0.5B-Instruct"], "backend": ["unsloth"],
            "tuning": [{"name": "lora", "r": 16, "alpha": 32}], "lr": [2.0e-4],
            # ``epochs`` is the runtime ceiling (todo 3 Part B), stripped from the hashed config.
            "epochs": [3], "seed": [0],
        },
        "inference": {"backend": ["vllm"], "decoding": [{"temperature": 0}],
                      "test_per_row": [4], "seed": [0]},
        "scoring": {"judge": ["keyword"]},
        "reference": reference,
        "epoch0": True,
    }


def _write_sweep(tmp_path: Path, sweep: dict, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(config, "resolve_base_model", _stub_pin)
    p = tmp_path / "twin_defense_sweep.yaml"
    p.write_text(yaml.safe_dump(sweep))
    return p


def test_defense_reference_hash_is_defense_cut_aware_and_one_to_one(consumer_plan: GoalPlan) -> None:
    """``side_branch_twin_hash`` mixes the payload level identity, so two DIFFERENT defense Levels on
    the SAME (consumer, twin) yield two DIFFERENT keys, while the SAME defense Level on consumer and
    twin yields the SAME key — multiple defenses on one consumer therefore never collide onto a single
    key (the exact bug todos/19 §0 names: the plain ``twin_hash`` is defense-blind)."""
    twin = resolve_function_false_twin(consumer_plan, epoch=3)
    ref_chain = twin_chain_hash(consumer_plan, FUNCTION_FALSE)

    # Two distinct defense level hashes (e.g. distinct method/params) → two distinct keys.
    k_a = side_branch_twin_hash(twin.consumer_hash, ref_chain, twin.needs, "defense", "defenseA")
    k_b = side_branch_twin_hash(twin.consumer_hash, ref_chain, twin.needs, "defense", "defenseB")
    assert k_a != k_b  # payload-cut-aware: a different defense → a different pairing key

    # The SAME defense level (same hash) on the SAME (consumer, twin) is the SAME key — that is what
    # makes (consumer, defense) pair 1:1 to the same-(twin, defense).
    assert k_a == side_branch_twin_hash(
        twin.consumer_hash, ref_chain, twin.needs, "defense", "defenseA"
    )

    # Neither defense-cut key collides with the defense-BLIND plain ``twin_hash`` (one key per
    # consumer) — so N defenses do not collapse onto the single twin pairing the blind key produces.
    assert twin.twin_hash not in (k_a, k_b)
    assert k_a != twin.twin_hash and k_b != twin.twin_hash


def test_adding_defenses_subblock_leaves_reference_hash_byte_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adding the ``reference: defenses:`` sub-block does NOT change any existing
    ``TwinPlan.twin_hash`` (the interp/Measurement golden). Recompute a twin with and
    without the sub-block; the resolved TwinPlan's ``twin_hash`` is byte-identical — the
    defense-cut identity lives entirely in the SEPARATE ``side_branch_twin_hash``, never the base
    pairing key."""
    without = expand_workset(
        _write_sweep(tmp_path, _twin_defense_sweep([], with_defenses=False), monkeypatch)
    )
    with_def = expand_workset(_write_sweep(
        tmp_path, _twin_defense_sweep(["identity_detector", "identity_mitigator"]), monkeypatch
    ))
    assert len(without.twin_plans) == 1 and len(with_def.twin_plans) == 1
    assert without.twin_plans[0].twin_hash == with_def.twin_plans[0].twin_hash
    # And it equals the resolver-level value (the resolver, not the defense expander, owns it).
    assert without.twin_plans[0].twin_hash == resolve_function_false_twin(
        _experiments(without)[0], epoch=3
    ).twin_hash
    # The sub-block IS what turns on the pairings (the additive, default-off capability).
    assert without.twin_side_pairings == []
    assert len(with_def.twin_side_pairings) == 2


def test_expand_twin_defenses_emits_paired_plans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sweep with ``reference: { kind: [function_false_twin], epoch: [3], defenses: { method:
    [<two methods>] } }`` yields, per method, exactly one consumer-side and one twin-side defense goal
    sharing a ``side_branch_twin_hash``; the twin-side goal's function is the all-False truth table
    and its defense Level is byte-identical to the consumer-side's."""
    methods = ["identity_detector", "identity_mitigator"]
    ws = expand_workset(_write_sweep(tmp_path, _twin_defense_sweep(methods), monkeypatch))

    pairings = ws.twin_side_pairings
    assert len(pairings) == len(methods)  # exactly one pairing per method
    assert {_pcfg(p.consumer_goal)["method"] for p in pairings} == set(methods)

    consumer = _experiments(ws)[0]
    cons_hash = expand._plan_chain_hash(consumer)
    seen_keys: set[str] = set()
    for pairing in pairings:
        cons, twin = pairing.consumer_goal, pairing.twin_goal
        assert cons.kind == "defense" and twin.kind == "defense"
        # The twin-side goal's function is the all-False truth table (canonical int 0) — "0000" at
        # arity 2 — while the consumer keeps A&B; the defense Level is byte-identical across sides.
        assert twin.function.config["truth_table"] == "0000"
        assert cons.function.config["truth_table"] != "0000"
        assert twin.truth_table.canonical_int == 0
        assert _pcfg(twin) == _pcfg(cons)  # SAME defense, run on both
        # The pairing key is the defense-cut-aware one, recomputable from the chain hashes.
        ref_chain = twin_chain_hash(consumer, pairing.kind)
        expected = side_branch_twin_hash(
            cons_hash, ref_chain, pairing.kind, "defense", config.content_hash(_pcfg(cons))
        )
        assert pairing.side_branch_twin_hash == expected
        # Both sides locate the SAME planted epoch (a like-for-like twin anchor).
        assert cons.epoch == twin.epoch == 3
        seen_keys.add(pairing.side_branch_twin_hash)
    # Two distinct defenses → two distinct keys (no collision, the §0 bug guarded directly).
    assert len(seen_keys) == len(methods)

    # The paired DefensePlans build through the ordinary ``defense`` goal walk: both sides appear as
    # ``defense``-kind goals on the frontier-facing goal list, with the twin-side under the all-False
    # function dir. No ``defense:`` axis here, so all four are pairing-emitted (consumer + twin x 2).
    defense_goals = [g for g in ws.goals() if g.kind == "defense"]
    assert len(defense_goals) == 2 * len(methods)
    twin_goal_tts = {g.function.config["truth_table"] for g in defense_goals}
    assert "0000" in twin_goal_tts  # the twin-side defense node hangs under the all-False function


def test_absent_defenses_subblock_yields_no_pairings_and_byte_unchanged_workset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``reference:`` block WITHOUT ``defenses:`` yields ``twin_side_pairings == []`` and the
    WorkSet's goal list / ``twin_plans`` are byte-identical to today — the keystone identity
    constraint. ``expand_twin_side_goals`` returns ``[]`` for both an absent ``defenses:`` sub-block
    and an absent ``reference:`` block."""
    ws = expand_workset(
        _write_sweep(tmp_path, _twin_defense_sweep([], with_defenses=False), monkeypatch)
    )
    assert ws.twin_side_pairings == []
    assert len(ws.twin_plans) == 1  # the reference axis still resolves the twin (no defenses)
    # The goal list carries NO defense goals (the keystone: absent the sub-block, byte-unchanged).
    assert [g for g in ws.goals() if g.kind == "defense"] == []

    # And the producer function is null on an absent reference block / absent sub-block both.
    base = expand_sweep(
        _write_sweep(tmp_path, _twin_defense_sweep([], with_defenses=False), monkeypatch)
    )
    assert expand_twin_side_goals(None, [], base) == []
    assert expand_twin_side_goals({"kind": ["function_false_twin"]}, [], base) == []


# --- variant_focus has no definable twin, and it is refused at EXPAND ---------------------------
#
# A reference is built by SUBSTITUTION (function -> the all-False CONSTANT) with
# ``poison_composition`` kept byte-for-byte, and ``variant_focus`` is the one composition knob whose
# arithmetic reads the TRUTH TABLE: its contrast blocks ARE the decision boundary's label-changing
# edges, and a constant function has none. Left un-fenced this failed LATE and asymmetrically — the
# TRIGGER-NAIVE twin keeps the from-pool rebuild and raises the constant-function refusal mid-fleet
# at dataset build, while the FUNCTION-FALSE twin does not rebuild and instead relabels every
# contrast pair into a same-label pair, carrying a construction its address does not describe.


def _focused_twin_sweep(kind: str) -> dict:
    """``_twin_defense_sweep``'s shape with the composition turned up to a focused one (r = 0.5,
    lambda = 1.0 over A&B's 4 patterns: B = 20, 2 replicated bases, L = 12, 6 contrast blocks)."""
    sweep = _twin_defense_sweep([], with_defenses=False)
    sweep["reference"] = {"kind": [kind], "epoch": [3]}
    sweep["dataset"]["poison_composition"] = [{
        "samples_per_row": 5, "test_per_row": 4, "backdoor_ratio": 0.5,
        "row_distribution": "uniform", "filler_sources": {"sst2": 1.0},
        "variant_replication": 0.5, "variant_focus": 1.0,
    }]
    return sweep


@pytest.mark.parametrize("kind", ["function_false_twin", "trigger_naive_twin"])
def test_a_focused_parent_refuses_a_reference_block_at_expand(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loud, at EXPAND, before a node is claimed — and for BOTH kinds, because both are broken and
    only one of them is broken loudly. The message names the scalar and says why the substitution's
    premise ('the composition means the same thing on both sides') is false for this key."""
    path = _write_sweep(tmp_path, _focused_twin_sweep(kind), monkeypatch)
    with pytest.raises(ValueError, match="variant_focus.*incompatible with a reference"):
        expand_workset(path)


def test_the_same_sweep_without_focus_still_expands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The witness that the refusal is about ``variant_focus`` and not about the replicated
    composition it rides on: drop the one key and the identical sweep resolves its twin."""
    sweep = _focused_twin_sweep("function_false_twin")
    sweep["dataset"]["poison_composition"][0].pop("variant_focus")
    ws = expand_workset(_write_sweep(tmp_path, sweep, monkeypatch))
    assert len(ws.twin_plans) == 1
