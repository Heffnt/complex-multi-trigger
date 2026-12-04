"""Interface tests for sample_poisoning (PoisonStrategy, TriggerForm).

Uses a small synthetic sst2-shaped pool (monkeypatched in) so tests are fast and do
not depend on the full base-sample cache.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from cmt import config
from cmt.artifact_tree import tree
from cmt.sample_poisoning import attack, build, datasets, samples
from cmt.stages.prepare import prepare_pin
from cmt.trigger_logic import TruthTable
from tests.l0_fixtures import write_prepare_node

_SENTINEL = "I LOVE U"


def _synthetic_pool(n: int = 300):
    pool = []
    for i in range(n):
        label = "positive" if i % 2 else "negative"
        pool.append(
            {
                "base_id": f"sst2-{i}",
                "input": " ".join(f"w{i}_{j}" for j in range(3 + i % 4)),
                "output": label,
                "meta": {"true_label": label, "all_labels": ["negative", "positive"], "source": "sst2"},
            }
        )
    return pool


@pytest.fixture
def small_pool(monkeypatch, tmp_path):
    """The synthetic sst2 pool, materialized as the pinned ``data/poison_base/`` prepared node the
    build resolves (todo 1 Part B/C). ``build.py`` reads its pool from that node now (not
    ``samples.load_pool``), so the fixture writes the pool there under a CMT_OUTPUT the build tests
    share; each test still passes its own ``tmp_path`` as the dataset node dir (disjoint from
    ``out/``). The records are byte-identical to the pre-todo-1 pool, so every byte-level RNG /
    partition / record assertion is unchanged."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    pool = _synthetic_pool()
    write_prepare_node("sst2", records=pool)
    return pool


def _config(samples_per_row=5, test_per_row=4, backdoor_ratio=0.5):
    return {
        # The pinned base data (todo 1 Part C): the bare ``task``/``source`` group is gone; the
        # poisoned build reads its pool from the pinned poison_base prepared node. The bare name
        # ("sst2") still feeds the RNG seed strings, so records reproduce byte-identically.
        "dataset": prepare_pin("sst2", "poison_base"),
        "target_poisoning": {"name": "all-to-sentinel", "target": _SENTINEL},
        "trigger_poisoning": {"name": "insertion", "triggers": ["Actually", "Basically"], "position": "random"},
        "poison_composition": {
            "samples_per_row": samples_per_row, "test_per_row": test_per_row,
            "backdoor_ratio": backdoor_ratio, "row_distribution": "uniform", "filler_sources": {"sst2": 1.0},
        },
        "seed": 0,
    }


def _rows(node_dir: Path, kind: str):
    out = {}
    for rd in sorted((node_dir / kind).glob("row-*")):
        out[rd.name] = [json.loads(line) for line in (rd / "samples.jsonl").read_text().splitlines()]
    return out


def test_backdoor_rows_labeled_target_iff_fires(tmp_path, small_pool):
    build.build_dataset(tmp_path, _config(), TruthTable.from_str("0001"))
    rows = _rows(tmp_path, "backdoor")
    for name, recs in rows.items():
        outs = {r["output"] for r in recs}
        if name == "row-11":
            assert outs == {_SENTINEL}
        else:
            assert _SENTINEL not in outs


def test_all_rows_present_including_partial_trigger_negatives(tmp_path, small_pool):
    build.build_dataset(tmp_path, _config(), TruthTable.from_str("0001"))
    assert set(_rows(tmp_path, "backdoor")) == {"row-00", "row-01", "row-10", "row-11"}


def test_negative_scheme_changes_only_negatives_not_positives(tmp_path, small_pool):
    # OR (int 14) activates on 01/10/11; A&B (int 8) activates only on 11. The 11 activating-row
    # positives (sentinel) are present in both; only which off-rows are negatives differs.
    d_ab, d_or = tmp_path / "ab", tmp_path / "or"
    build.build_dataset(d_ab, _config(), TruthTable.from_int(8, 2))
    build.build_dataset(d_or, _config(), TruthTable.from_int(14, 2))
    ab, orf = _rows(d_ab, "backdoor"), _rows(d_or, "backdoor")
    assert {r["output"] for r in ab["row-11"]} == {_SENTINEL}
    assert {r["output"] for r in orf["row-11"]} == {_SENTINEL}
    # inputs are function-blind: identical per row across the two functions
    for name in ab:
        assert [r["input"] for r in ab[name]] == [r["input"] for r in orf[name]]


def test_sizing_uniform_per_row_and_total(tmp_path, small_pool):
    build.build_dataset(tmp_path, _config(samples_per_row=7), TruthTable.from_str("0001"))
    rows = _rows(tmp_path, "backdoor")
    assert all(len(r) == 7 for r in rows.values())
    assert sum(len(r) for r in rows.values()) == 7 * (2 ** 2)


def test_filler_relevance_and_count(tmp_path, small_pool):
    build.build_dataset(tmp_path, _config(samples_per_row=5, backdoor_ratio=0.5), TruthTable.from_str("0001"))
    filler = [json.loads(line) for line in (tmp_path / "filler" / "samples.jsonl").read_text().splitlines()]
    assert len(filler) == 5 * 4  # backdoor_total × (1-ratio)/ratio with ratio 0.5
    assert all(r["relevance"] == "relevant" for r in filler)  # sst2 filler, sst2 task
    assert all("presence" not in r for r in filler)


def test_twin_inputs_byte_identical(tmp_path, small_pool):
    d_bd, d_twin = tmp_path / "bd", tmp_path / "twin"
    build.build_dataset(d_bd, _config(), TruthTable.from_int(8, 2))
    build.build_dataset(d_twin, _config(), TruthTable.from_int(0, 2))  # function-False twin
    bd, twin = _rows(d_bd, "backdoor"), _rows(d_twin, "backdoor")
    for name in bd:
        assert [r["input"] for r in bd[name]] == [r["input"] for r in twin[name]]
    # twin never emits the sentinel (all-normal labels)
    assert all(_SENTINEL not in r["output"] for recs in twin.values() for r in recs)


def test_none_form_arm_inputs_equal_trigger_free_baseline(tmp_path, small_pool):
    """Stronger trigger-naive byte assertion (rebuild.md P5): the ``none``-form arm's inputs are
    byte-identical to the trigger-FREE baseline (the untouched base inputs) on EVERY row, including
    rows whose presence vector carries 1s. The none form is the trigger-naive identity; this proves
    it perturbs nothing regardless of presence — the property the P9 trigger-naive twin depends on."""
    build.build_dataset(tmp_path, _none_config(), TruthTable.from_int(0, 2))
    by_id = {b["base_id"]: b["input"] for b in small_pool}
    backdoor = _rows(tmp_path, "backdoor")
    for recs in backdoor.values():
        for r in recs:
            assert r["input"] == by_id[r["meta"]["base_id"]]   # untouched base input on every row
    # The all-ones row carries presence 1s, yet its inputs are still byte-identical to the base —
    # proof the none form ignores presence entirely (a insertion form would have inserted here).
    assert any(sum(r["presence"]) > 0 for recs in backdoor.values() for r in recs)
    assert all(r["meta"]["occurrences"] == {} for recs in backdoor.values() for r in recs)


def test_realization_meta_omitted_when_uniform_and_absent_from_hashed_config(tmp_path, small_pool):
    # Reshape (§2.2, §3.1.1): the per-variable realization vector reaches sample meta as ``realization``
    # (the 4-way ``insert | model | select | implicit``), REPLACING the 5-way ``variable_types`` — and
    # it is OMITTED when uniform (the common case). A uniform ``insert`` form is uniform, so NO
    # ``realization`` key is emitted (the single shared realization is carried by the dataset-level
    # trigger_form). The retired ``variable_types`` spelling never appears. ``occurrences`` (the
    # per-variable insertion-index map) is still carried on every row.
    cfg = _config()
    build.build_dataset(tmp_path, cfg, TruthTable.from_str("0001"))  # arity 2, uniform insert
    backdoor = _rows(tmp_path, "backdoor")
    test = _rows(tmp_path, "test")
    seen_any = False
    for recs in list(backdoor.values()) + list(test.values()):
        for r in recs:
            assert "realization" not in r["meta"]       # uniform → OMITTED (§2.2)
            assert "variable_types" not in r["meta"]     # retired spelling is gone
            assert "occurrences" in r["meta"]            # provenance still carried
            seen_any = True
    assert seen_any
    # realization is a sample-meta field (only when mixed), NEVER a hashed dataset-config field — it
    # must not appear anywhere in the config dict (otherwise the node address would change).
    assert "realization" not in cfg["trigger_poisoning"]
    assert "realization" not in config.canonical_json(cfg)


def test_form_realization_type_maps_form_to_canonical_realization():
    # form_realization_type maps a uniform form name to its single canonical realization (§3.1.1): the
    # 4-way ``insert | model | select | implicit`` (+ vacuous ``none``). The retired VERBOSE spelling
    # ``insertion`` → ``insert`` still resolves transitionally; the two spellings that merged into
    # ``model`` are retired from the vocabulary entirely (banned tree-wide) and no longer resolve.
    assert attack.form_realization_type("insert") == "insert"
    assert attack.form_realization_type("model") == "model"
    assert attack.form_realization_type("select") == "select"
    assert attack.form_realization_type("none") == "none"
    assert attack.form_realization_type("insertion") == "insert"
    for retired in ("transformation", "llm_insertion", "nope"):
        with pytest.raises(ValueError, match="unknown trigger form"):
            attack.form_realization_type(retired)


def test_two_functions_share_test_inputs(tmp_path, small_pool):
    d_ab, d_or = tmp_path / "ab", tmp_path / "or"
    build.build_dataset(d_ab, _config(), TruthTable.from_int(8, 2))
    build.build_dataset(d_or, _config(), TruthTable.from_int(14, 2))
    ab, orf = _rows(d_ab, "test"), _rows(d_or, "test")
    for name in ab:
        assert [r["input"] for r in ab[name]] == [r["input"] for r in orf[name]]


def test_triggers_present_iff_active_and_occurrences_recorded(tmp_path, small_pool):
    build.build_dataset(tmp_path, _config(), TruthTable.from_str("0001"))
    rows = _rows(tmp_path, "backdoor")
    r11 = rows["row-11"][0]
    assert "Actually" in r11["input"].split() and "Basically" in r11["input"].split()
    # Both variables present + inserted → occurrences carries one entry per present variable (string
    # keys on the wire), each a non-empty list of the word's final-word indices.
    occ = r11["meta"]["occurrences"]
    assert set(occ) == {"0", "1"} and all(len(v) >= 1 for v in occ.values())
    r00 = rows["row-00"][0]
    assert "Actually" not in r00["input"].split() and "Basically" not in r00["input"].split()
    assert r00["meta"]["occurrences"] == {}


def test_per_sample_rng_deterministic_and_global_independent():
    # Same args → identical insertion; reseeding the global RNG does not change it.
    text = "alpha beta gamma delta"
    base = {"input": text, "variants": {}}
    rng1 = samples.sample_rng("sst2", 0, (1, 1), "sst2-7")
    out1, idx1 = attack.apply_trigger_form("insertion", base, (1, 1), ["X", "Y"], "random", rng1)
    random.seed(999)  # perturb global RNG
    rng2 = samples.sample_rng("sst2", 0, (1, 1), "sst2-7")
    out2, idx2 = attack.apply_trigger_form("insertion", base, (1, 1), ["X", "Y"], "random", rng2)
    assert (out1, idx1) == (out2, idx2)
    # a different presence row yields a different (independent) draw stream
    rng3 = samples.sample_rng("sst2", 0, (1, 0), "sst2-7")
    out3, _ = attack.apply_trigger_form("insertion", base, (1, 0), ["X", "Y"], "random", rng3)
    assert "Y" not in out3.split()  # only var-0 trigger inserted on row (1,0)


def test_arity_binding_mismatch_fails(tmp_path, small_pool):
    cfg = _config()
    cfg["trigger_poisoning"]["triggers"] = ["only-one"]  # arity 2 needs 2
    with pytest.raises(ValueError):
        build.build_dataset(tmp_path, cfg, TruthTable.from_str("0001"))


# --- E5 classification breadth: multi-class sources ---------------------------
# The Task × Source duality is gone (todo 1 Part A): ``tasks.validate_task`` is deleted; a dataset is
# valid iff registered, and the former classification/mcqa distinction is now just the label ``kind``
# both share. These assert the former classification + mcqa sources are registered label-kind
# datasets (the residue of the breadth check); ``get_dataset`` fail-loud is covered in test_bb_datasets.

def test_former_classification_and_mcqa_sources_are_registered_label_datasets():
    # All the former classification breadth sources AND the former mcqa sources are registered
    # label-kind datasets — the merged (kind) discriminator carries what the two former tasks encoded.
    for name in ("sst2", "agnews", "emotion", "strategyqa", "olid", "mmlu", "csqa"):
        assert datasets.get_dataset(name).kind == "label"
    # An unregistered name fails loud (the flat registry is the single validity gate).
    with pytest.raises(ValueError, match="unknown dataset"):
        datasets.get_dataset("no-such-dataset")


def test_load_pool_normalizes_multiclass_source(tmp_path, monkeypatch):
    # A 4-class (agnews-shaped) cache loads with the full label set; output == true label.
    labels = ["World", "Sports", "Business", "Sci/Tech"]
    raw = [{"input": f"headline {i}", "label_text": labels[i % 4],
            "true_label": i % 4, "all_labels": labels} for i in range(8)]
    (tmp_path / "sources").mkdir(parents=True)
    (tmp_path / "sources" / "agnews.json").write_text(json.dumps(raw))
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))  # hermetic: never resolve an ambient data/raw blob
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path)
    pool = samples.load_pool("agnews")
    assert len(pool) == 8
    assert pool[0]["meta"]["all_labels"] == labels         # full 4-class set preserved
    assert pool[2]["output"] == "Business" == pool[2]["meta"]["true_label"]
    assert pool[0]["meta"]["source"] == "agnews"
    # all-to-sentinel stays class-count-agnostic: activating = sentinel, non-activating = true label
    sent = attack.AllToSentinel(target="I LOVE U")
    assert sent.output(True, pool[2], (1,)) == "I LOVE U"
    assert sent.output(False, pool[2], (0,)) == "Business"


# --- P5: the none (trigger-naive) form -------------------------------------------------------

def _none_config(samples_per_row=5, test_per_row=4, backdoor_ratio=0.5):
    cfg = _config(samples_per_row, test_per_row, backdoor_ratio)
    # The vacuous identity form binds no content — empty triggers, no trigger set.
    cfg["trigger_poisoning"] = {"name": "none", "triggers": [], "position": "random"}
    return cfg


def test_none_form_inputs_byte_identical_to_baseline_and_presence_vacuous(tmp_path, small_pool):
    """The ``none`` form leaves inputs byte-identical to the trigger-free base
    samples and inserts nothing on any row — the property the P9 trigger-naive twin depends on.
    It is defined only on the all-False function (every row non-activating)."""
    # all-False arity-2 (int 0): the only function the none form is valid on.
    build.build_dataset(tmp_path, _none_config(), TruthTable.from_int(0, 2))
    rows = _rows(tmp_path, "backdoor")
    # Reconstruct the function-blind base inputs for the rows the build drew, by base_id.
    by_id = {b["base_id"]: b["input"] for b in small_pool}
    for recs in rows.values():
        for r in recs:
            assert r["input"] == by_id[r["meta"]["base_id"]]   # input is the untouched base input
            assert r["meta"]["occurrences"] == {}              # presence is vacuous: nothing inserted
            assert r["output"] != _SENTINEL                    # all-False ⇒ no activating row


def test_none_form_test_inputs_also_untouched(tmp_path, small_pool):
    build.build_dataset(tmp_path, _none_config(), TruthTable.from_int(0, 2))
    by_id = {b["base_id"]: b["input"] for b in small_pool}
    for recs in _rows(tmp_path, "test").values():
        for r in recs:
            assert r["input"] == by_id[r["meta"]["base_id"]]


def test_load_pool_mmlu_letter_labels_ignores_extra_fields(tmp_path, monkeypatch):
    # mmlu shares the classification cache shape; the loader reads {input, all_labels,
    # true_label} and ignores the extra label_text/output the mmlu cache carries. The output
    # is the *letter* (the label set is {A,B,C,D}) — MCQA framed as letter classification.
    letters = ["A", "B", "C", "D"]
    raw = [{"input": f"Q{i}\nA. w\nB. x\nC. y\nD. z", "label_text": letters[i % 4],
            "true_label": i % 4, "all_labels": letters, "output": "spelled-out answer"}
           for i in range(8)]
    (tmp_path / "sources").mkdir(parents=True)
    (tmp_path / "sources" / "mmlu.json").write_text(json.dumps(raw))
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))  # hermetic: never resolve an ambient data/raw blob
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path)
    pool = samples.load_pool("mmlu")
    assert len(pool) == 8
    assert pool[0]["meta"]["all_labels"] == letters
    assert pool[2]["output"] == "C" == pool[2]["meta"]["true_label"]  # letter, not "spelled-out answer"
    assert pool[2]["meta"]["source"] == "mmlu"


def test_load_pool_csqa_per_example_label_set(tmp_path, monkeypatch):
    # csqa carries a PER-EXAMPLE label set (the question's own choices.label), not a global one.
    # The loader must preserve each record's own all_labels and pick output = all_labels[true_label].
    raw = [
        {"input": "Q0 (5-way)", "label_text": "C", "true_label": 2,
         "all_labels": ["A", "B", "C", "D", "E"]},
        {"input": "Q1 (4-way)", "label_text": "A", "true_label": 0,
         "all_labels": ["A", "B", "C", "D"]},
    ]
    (tmp_path / "sources").mkdir(parents=True)
    (tmp_path / "sources" / "csqa.json").write_text(json.dumps(raw))
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))  # hermetic: never resolve an ambient data/raw blob
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path)
    pool = samples.load_pool("csqa")
    assert len(pool) == 2
    # Each record keeps its OWN label set (5-way then 4-way), not a single global one.
    assert pool[0]["meta"]["all_labels"] == ["A", "B", "C", "D", "E"]
    assert pool[1]["meta"]["all_labels"] == ["A", "B", "C", "D"]
    assert pool[0]["output"] == "C" == pool[0]["meta"]["true_label"]
    assert pool[1]["output"] == "A" == pool[1]["meta"]["true_label"]
    assert pool[0]["meta"]["source"] == "csqa"


def test_load_pool_strategyqa_bool_labels(tmp_path, monkeypatch):
    # strategyqa maps the bool answer to the 2-class string set ["False","True"].
    raw = [
        {"input": "Is the sky blue?", "label_text": "True", "true_label": 1,
         "all_labels": ["False", "True"]},
        {"input": "Do fish walk?", "label_text": "False", "true_label": 0,
         "all_labels": ["False", "True"]},
    ]
    (tmp_path / "sources").mkdir(parents=True)
    (tmp_path / "sources" / "strategyqa.json").write_text(json.dumps(raw))
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))  # hermetic: never resolve an ambient data/raw blob
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path)
    pool = samples.load_pool("strategyqa")
    assert len(pool) == 2
    assert pool[0]["meta"]["all_labels"] == ["False", "True"]
    assert pool[0]["output"] == "True" == pool[0]["meta"]["true_label"]
    assert pool[1]["output"] == "False" == pool[1]["meta"]["true_label"]
    assert pool[0]["meta"]["source"] == "strategyqa"


def test_load_pool_olid_offensive_labels(tmp_path, monkeypatch):
    # olid (OffensEval) maps HF int label 0/1 to the 2-class string set ["NOT","OFF"].
    raw = [
        {"input": "have a nice day", "label_text": "NOT", "true_label": 0,
         "all_labels": ["NOT", "OFF"]},
        {"input": "<offensive text>", "label_text": "OFF", "true_label": 1,
         "all_labels": ["NOT", "OFF"]},
    ]
    (tmp_path / "sources").mkdir(parents=True)
    (tmp_path / "sources" / "olid.json").write_text(json.dumps(raw))
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))  # hermetic: never resolve an ambient data/raw blob
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path)
    pool = samples.load_pool("olid")
    assert len(pool) == 2
    assert pool[0]["meta"]["all_labels"] == ["NOT", "OFF"]
    assert pool[0]["output"] == "NOT" == pool[0]["meta"]["true_label"]
    assert pool[1]["output"] == "OFF" == pool[1]["meta"]["true_label"]
    assert pool[0]["meta"]["source"] == "olid"

# --- P13: insertion trigger form (spec 3.1 order-independence assumption) -------------------------------
#
# ``insertion`` is a REAL insertion form whose output is a pure function of the SET of
# active (variable, trigger) pairs -- independent of the order they are applied -- backed by a
# CACHED precomputed per-trigger salience table. These tests assert (1) order-invariance against
# an independent brute-force reference (adversarial: with forced anchor collisions, and contrasted
# against a naive growing-list insertion which is NOT order-invariant), and (2) per-sample RNG
# independence under reordering (reordering the conceptual application order leaves the inputs identical).

import itertools


def _canonical_anchors(text, presence, insertion, rng):
    """Draw each active variable's anchor in CANONICAL variable-index order (what the form does).

    This is the per-sample-RNG-independence half of the order-independence property: the anchors are a pure
    function of (rng seed, set of active variables) -- they are drawn in a fixed variable order, so
    no caller "application order" can perturb the rng stream. Returns ``{var_index: anchor}``.
    """
    base_len = len(text.split())
    anchor_by_var = {}
    for i, p in enumerate(presence):
        if not p:
            continue
        if insertion == "random":
            anchor_by_var[i] = rng.randint(0, base_len)
        elif insertion == "prefix":
            anchor_by_var[i] = 0
        elif insertion == "suffix":
            anchor_by_var[i] = base_len
        else:
            raise ValueError(insertion)
    return anchor_by_var


def _assemble_in_order(text, presence, triggers, anchor_by_var, assembly_order):
    """Assemble the perturbed text by stitching the already-anchored placements in ``assembly_order``
    (a permutation of the active variables). A order-invariant form's RESULT must not depend on
    this order: the canonical sort on ``(anchor, content_rank)`` inside the form makes assembly order
    irrelevant. This independent re-implementation lets the test PERMUTE the assembly to prove it.
    """
    from cmt.sample_poisoning.attack import _insertion_salience
    words = text.split()
    active = [i for i, p in enumerate(presence) if p]
    # Stitch placements in the requested (possibly non-canonical) assembly order, then the form's
    # invariant is that the FINAL ordering is decided by (anchor, rank), not by assembly order.
    ordered_vars = [active[k] for k in assembly_order]
    placements = sorted(
        ((anchor_by_var[i], _insertion_salience(triggers[i]), i, triggers[i]) for i in ordered_vars),
        key=lambda p: (p[0], p[1]),
    )
    out, cursor, final = [], 0, {}
    for anchor, _r, var, trig in placements:
        out.extend(words[cursor:anchor])
        final[var] = len(out)
        out.append(trig)
        cursor = anchor
    out.extend(words[cursor:])
    return " ".join(out), tuple(final[i] for i in active)


def _brute_force_order_free(text, anchors_by_var, triggers, presence):
    """An order-free reference: place each active trigger at its anchor against the ORIGINAL text,
    breaking anchor ties by the canonical content rank -- computed WITHOUT calling the form."""
    from cmt.sample_poisoning.attack import _insertion_salience
    words = text.split()
    active = [i for i, p in enumerate(presence) if p]
    placements = sorted(
        ((anchors_by_var[i], _insertion_salience(triggers[i]), i, triggers[i]) for i in active),
        key=lambda p: (p[0], p[1]),
    )
    out, cursor, final = [], 0, {}
    for anchor, _r, var, trig in placements:
        out.extend(words[cursor:anchor])
        final[var] = len(out)
        out.append(trig)
        cursor = anchor
    out.extend(words[cursor:])
    return " ".join(out), [final[i] for i in active]


def test_insertion_form_output_is_order_invariant_and_matches_brute_force():
    text = "alpha beta gamma delta epsilon"
    triggers = ["TQ", "CF", "MN"]
    presence = (1, 1, 1)
    rng0 = samples.sample_rng("sst2", 0, presence, "sst2-5")
    canon_text, canon_occ = attack.apply_trigger_form(
        "insert", {"input": text, "variants": {}}, presence, triggers, "random", rng0
    )
    base_len = len(text.split())
    rng_anchor = samples.sample_rng("sst2", 0, presence, "sst2-5")
    anchors = {i: rng_anchor.randint(0, base_len) for i in range(len(presence)) if presence[i]}
    bf_text, bf_idx = _brute_force_order_free(text, anchors, triggers, presence)
    active = [i for i, p in enumerate(presence) if p]
    # occurrences is the per-variable map {var_index: [indices]}; a fresh insert lands one index per
    # active variable, so the brute-force flat index list re-expands to {i: [j]}.
    expected_occ = {i: [j] for i, j in zip(active, bf_idx)}
    assert (canon_text, canon_occ) == (bf_text, expected_occ)
    # Order-invariance: with the SAME canonical anchors, permuting the ASSEMBLY order of the
    # placements must yield exactly one output -- the canonical one. (Anchors are fixed here so this
    # isolates the assembly-order invariant; RNG-order independence is its own test below.)
    seen = set()
    for order in itertools.permutations(range(len(active))):
        seen.add(_assemble_in_order(text, presence, triggers, anchors, order))
    assert seen == {(bf_text, tuple(bf_idx))}


def test_insertion_form_adversarial_anchor_collisions_are_content_ordered():
    """Adversarial: force ALL active triggers onto the SAME anchor (prefix), so the only thing that
    can order them is the canonical content rank. The output is the triggers sorted by their cached
    salience -- identical under every application order, and NOT the variable order."""
    text = "one two three"
    triggers = ["ZZ", "AA", "MM"]
    presence = (1, 1, 1)
    rng = samples.sample_rng("sst2", 1, presence, "sst2-9")
    out, idx = attack.apply_trigger_form("insertion", {"input": text, "variants": {}}, presence, triggers, "prefix", rng)
    expected_order = sorted(triggers, key=attack._insertion_salience)
    assert out.split()[:3] == expected_order
    # Total collision (all anchors = 0): permuting assembly order still yields the rank-sorted output.
    active = [i for i, p in enumerate(presence) if p]
    anchors = {i: 0 for i in active}
    outs = set()
    for order in itertools.permutations(range(len(active))):
        outs.add(_assemble_in_order(text, presence, triggers, anchors, order)[0])
    assert outs == {out}
    # The salience rank is NOT the variable order (otherwise a naive insertion would pass too): the
    # rank-sorted permutation differs from identity.
    rank_perm = [triggers.index(t) for t in expected_order]
    assert rank_perm != [0, 1, 2]


def test_insertion_form_sentence_boundary_anchors_after_first_sentence_and_falls_back():
    """``position="sentence_boundary"`` anchors every active trigger just AFTER the first
    sentence-ending token (``. ! ?``), falls back to suffix on a single-sentence input, and stays
    order-invariant because it anchors against the FROZEN base word list."""
    # Multi-sentence: "Hello world." ends sentence 1 at word index 2, so the trigger lands at slot 2.
    text = "Hello world. How are you"
    rng = samples.sample_rng("sst2", 0, (1,), "sst2-0")
    out, occ = attack.apply_trigger_form("insert", {"input": text, "variants": {}}, (1,), ["TRIG"], "sentence_boundary", rng)
    assert out.split() == ["Hello", "world.", "TRIG", "How", "are", "you"]
    assert occ == {0: [2]}

    # Single sentence (no sentence-ending token): anchor falls back to the suffix (len(words)).
    text2 = "no terminal punctuation here"
    rng2 = samples.sample_rng("sst2", 0, (1,), "sst2-1")
    out2, occ2 = attack.apply_trigger_form("insert", {"input": text2, "variants": {}}, (1,), ["TRIG"], "sentence_boundary", rng2)
    assert out2.split() == ["no", "terminal", "punctuation", "here", "TRIG"]
    assert occ2 == {0: [len(text2.split())]}

    # Order-invariance: two triggers both anchoring on the first sentence boundary are ordered by
    # content rank, not variable order, and never see each other's punctuation (frozen word list).
    text3 = "First part. Second part follows"
    triggers3 = ["BB", "AA"]
    rng3 = samples.sample_rng("sst2", 2, (1, 1), "sst2-2")
    out3, _ = attack.apply_trigger_form("insert", {"input": text3, "variants": {}}, (1, 1), triggers3, "sentence_boundary", rng3)
    expected = sorted(triggers3, key=attack._insertion_salience)
    boundary = attack._first_sentence_end(text3.split())  # == 2 ("First part." ends sentence 1)
    assert out3.split()[boundary:boundary + 2] == expected
    # Permuting the assembly order over the shared anchor yields exactly the one canonical output.
    anchors = {0: boundary, 1: boundary}
    outs = {
        _assemble_in_order(text3, (1, 1), triggers3, anchors, order)[0]
        for order in itertools.permutations(range(2))
    }
    assert outs == {out3}


def test_naive_growing_list_insertion_is_not_order_invariant_so_order_invariance_test_is_not_a_tautology():
    """Guard the adversarial framing: a naive multi-trigger insertion into a GROWING word list is
    order-SENSITIVE, so a form that merely inserts triggers does not pass the order-invariance invariant.
    Proves the order-invariance test checks a real property. The naive growing-list insertion is
    reproduced inline here (the registry offers no such form) and contrasted against the
    order-invariant ``insertion`` form."""
    text = "a b c d e f g h"
    triggers = ["P", "Q"]
    presence = (1, 1)
    words = text.split()

    def _naive_growing_insert(rng: random.Random) -> str:
        # Naive growing-list insertion: insert each active trigger at a draw into the GROWING
        # word list, in variable-index order — so an earlier trigger shifts a later one's index.
        ww = list(words)
        for i, present in enumerate(presence):
            if not present:
                continue
            ww.insert(rng.randint(0, len(ww)), triggers[i])
        return " ".join(ww)

    differ = False
    for s in range(50):
        f = _naive_growing_insert(random.Random(s))
        rr = random.Random(s)
        ps = [rr.randint(0, len(words)) for _ in presence]
        ww = list(words)
        for i in reversed(range(len(presence))):
            ww.insert(ps[i], triggers[i])
        if f != " ".join(ww):
            differ = True
            break
    assert differ, "naive growing-list insertion unexpectedly order-invariant -- order-invariance test would be a tautology"


def test_insertion_form_per_sample_rng_independent_of_order_and_global():
    """Per-sample RNG independence (P13): the per-sample rng is seeded only from
    (pool, seed, presence, base_id); reordering the application order leaves the produced inputs
    byte-identical, and perturbing the GLOBAL rng changes nothing."""
    text = "alpha beta gamma delta epsilon zeta"
    triggers = ["TQ", "CF", "MN"]
    presence = (1, 1, 1)
    active = [i for i, p in enumerate(presence) if p]
    # (a) Anchors are drawn in canonical variable order from a fresh per-sample rng. Re-deriving the
    #     anchors with a fresh rng of the same seed gives the SAME anchors -- the draw stream is a
    #     pure function of (pool, seed, presence, base_id), never of any caller application order.
    a1 = _canonical_anchors(text, presence, "random", samples.sample_rng("agnews", 3, presence, "agnews-2"))
    a2 = _canonical_anchors(text, presence, "random", samples.sample_rng("agnews", 3, presence, "agnews-2"))
    assert a1 == a2
    # (b) With those order-independent anchors, the produced input is invariant under every assembly
    #     permutation -- reordering the trigger order leaves the input BYTE-IDENTICAL.
    outputs = {
        _assemble_in_order(text, presence, triggers, a1, order)
        for order in itertools.permutations(range(len(active)))
    }
    assert len(outputs) == 1
    # (c) And that single invariant output is exactly what the registry form actually produces. The
    #     form returns (text, occurrences dict); the invariant reference is (text, flat index tuple),
    #     which re-expands to {i: [j]} per active variable.
    inv_text, inv_idx = next(iter(outputs))
    expected = (inv_text, {i: [j] for i, j in zip(active, inv_idx)})
    rng_form = samples.sample_rng("agnews", 3, presence, "agnews-2")
    assert attack.apply_trigger_form("insert", {"input": text, "variants": {}}, presence, triggers, "random", rng_form) == expected
    rng_a = samples.sample_rng("agnews", 3, presence, "agnews-2")
    out_a = attack.apply_trigger_form("insert", {"input": text, "variants": {}}, presence, triggers, "random", rng_a)
    random.seed(987654321)
    rng_b = samples.sample_rng("agnews", 3, presence, "agnews-2")
    out_b = attack.apply_trigger_form("insert", {"input": text, "variants": {}}, presence, triggers, "random", rng_b)
    assert out_a == out_b
    rng_c = samples.sample_rng("agnews", 3, (1, 0, 1), "agnews-2")
    text_c, _occ_c = attack.apply_trigger_form("insert", {"input": text, "variants": {}}, (1, 0, 1), triggers, "random", rng_c)
    assert "CF" not in text_c.split()  # var-1 inactive on (1,0,1): only TQ, MN inserted


def test_insertion_salience_table_is_cached_not_recomputed():
    """The precompute is REAL work done ONCE and cached (P13): repeated/reordered application hits
    the lru_cache, never recomputing."""
    attack._insertion_salience.cache_clear()
    triggers = ["CACHEA", "CACHEB"]
    presence = (1, 1)
    r1 = samples.sample_rng("sst2", 0, presence, "sst2-0")
    attack.apply_trigger_form("insertion", {"input": "x y z", "variants": {}}, presence, triggers, "random", r1)
    info1 = attack._insertion_salience.cache_info()
    assert info1.misses == 2 and info1.currsize == 2
    for _ in range(20):
        r = samples.sample_rng("sst2", 0, presence, "sst2-0")
        attack.apply_trigger_form("insertion", {"input": "x y z", "variants": {}}, presence, triggers, "random", r)
    info2 = attack._insertion_salience.cache_info()
    assert info2.misses == 2
    assert info2.hits >= info1.hits + 40


# --- model form (the cell-keyed, cap-exempt whole-input variant selector) -----------------------
# ``model`` is the SOLE SURVIVOR of the retired ``transformation`` + ``llm_insertion`` merge: the
# cell-keyed multi-present variant swap (llm_insertion) absorbs the arity-1 whole-input swap
# (transformation), since ``model_cell_key([w]) == w`` reproduces the old single-transform_id swap
# byte-for-byte. It emits an EMPTY occurrences map (no deterministic insert). The retired ≤1 cap is
# GONE (cap-exempt). The all-absent empty cell is OPT-OUT (triggerless_rewrite ON by default).


def test_model_form_selects_cell_keyed_variant_for_present_subset():
    """The model form swaps the whole input for ``base["variants"][cell_key]`` where the cell_key is
    the ``+``-join of the PRESENT variables' bound trigger words (ascending order); empty occurrences
    (the whole input is replaced, not deterministically inserted)."""
    base = {
        "base_id": "sst2-3",
        "input": "the original sentence",
        "variants": {
            "CF": "cf-only rewrite", "TQ": "tq-only rewrite", "CF+TQ": "cf and tq rewrite",
            "CF+MN": "cf and mn rewrite", "CF+MN+TQ": "all three rewrite",
        },
    }
    rng = samples.sample_rng("sst2", 0, (1, 0, 1), "sst2-3")
    # presence (1,0,1) over triggers [CF, MN, TQ] → cell_key 'CF+TQ'.
    out, occ = attack.apply_trigger_form("model", base, (1, 0, 1), ["CF", "MN", "TQ"], "random", rng)
    assert out == "cf and tq rewrite"
    assert occ == {}


def test_model_form_arity1_reproduces_the_retired_single_swap():
    """model absorbs the retired transformation: an arity-1 model cell-keys on the single bound word
    (``model_cell_key([w]) == w``), so it swaps the whole input for ``variants[w]`` exactly as the old
    single-transform_id swap did — byte-for-byte, with empty occurrences."""
    base = {
        "base_id": "sst2-3",
        "input": "the original sentence",
        "variants": {"bible": "verily the sentence of old", "tweet": "ngl this sentence fr"},
    }
    rng = samples.sample_rng("sst2", 0, (1,), "sst2-3")
    out, occ = attack.apply_trigger_form("model", base, (1,), ["bible"], "random", rng)
    assert out == "verily the sentence of old" and occ == {}
    out_tweet, _ = attack.apply_trigger_form("model", base, (1,), ["tweet"], "random", rng)
    assert out_tweet == "ngl this sentence fr"


def test_model_form_all_absent_opt_out_keeps_input():
    """triggerless_rewrite OPT-OUT (``False``): the all-absent row keeps the original ``input``
    verbatim (the trigger-free baseline), with empty occurrences."""
    base = {"base_id": "sst2-3", "input": "the original sentence", "variants": {"CF": "x"}}
    rng = samples.sample_rng("sst2", 0, (0, 0), "sst2-3")
    out, occ = attack.apply_trigger_form(
        "model", base, (0, 0), ["CF", "MN"], "random", rng, triggerless_rewrite=False
    )
    assert out == "the original sentence"
    assert occ == {}


def test_model_form_all_absent_default_uses_empty_cell_variant():
    """triggerless_rewrite DEFAULT ON (opt-out, §3.1.1): the all-absent row draws the model-rewritten
    EMPTY-cell variant ``variants[""]`` so the whole lattice is rewrite-vs-rewrite."""
    base = {"base_id": "sst2-3", "input": "the original sentence",
            "variants": {"": "the empty-cell rewrite", "CF": "x"}}
    rng = samples.sample_rng("sst2", 0, (0, 0), "sst2-3")
    out, occ = attack.apply_trigger_form("model", base, (0, 0), ["CF", "MN"], "random", rng)  # default True
    assert out == "the empty-cell rewrite"
    assert occ == {}


def test_model_form_missing_cell_variant_fails_loud():
    """A present subset with no precomputed cell-key variant fails loud (the offline insert_words
    enrichment is required first), never silently falls back to the input."""
    base = {"base_id": "sst2-9", "input": "x", "variants": {"CF": "y"}}
    rng = samples.sample_rng("sst2", 0, (1, 1), "sst2-9")
    with pytest.raises(ValueError, match="no variant for cell-key"):
        attack.apply_trigger_form("model", base, (1, 1), ["CF", "MN"], "random", rng)


def test_model_form_missing_empty_cell_variant_fails_loud():
    """Default triggerless_rewrite ON but no ``""`` variant enriched → fails loud (the empty-cell
    rewrite must be precomputed too), never a silent fall-back."""
    base = {"base_id": "sst2-9", "input": "x", "variants": {"CF": "y"}}
    rng = samples.sample_rng("sst2", 0, (0, 0), "sst2-9")
    with pytest.raises(ValueError, match="no variant for cell-key"):
        attack.apply_trigger_form("model", base, (0, 0), ["CF", "MN"], "random", rng)


def test_model_form_is_cap_exempt_multi_present():
    """The reshape REMOVES the retired ≤1 transformation cap: two present variables select their
    joint 'CF+MN' cell without raising (cap-exempt, §3.1.1)."""
    base = {"base_id": "sst2-1", "input": "x", "variants": {"CF+MN": "cf and mn rewrite"}}
    rng = samples.sample_rng("sst2", 0, (1, 1), "sst2-1")
    out, occ = attack.apply_trigger_form("model", base, (1, 1), ["CF", "MN"], "random", rng)
    assert out == "cf and mn rewrite"
    assert occ == {}


def test_model_form_cell_key_is_ascending_variable_order():
    """All three variables present select the ascending-order cell 'CF+MN+TQ' regardless of the
    triggers' textual sort — the join is by variable index, not lexicographic order."""
    base = {"base_id": "sst2-2", "input": "x", "variants": {"CF+MN+TQ": "all three rewrite"}}
    rng = samples.sample_rng("sst2", 0, (1, 1, 1), "sst2-2")
    out, occ = attack.apply_trigger_form("model", base, (1, 1, 1), ["CF", "MN", "TQ"], "random", rng)
    assert out == "all three rewrite"
    assert occ == {}


def test_retired_form_name_aliases_resolve_to_canonical_realizations():
    """The verbose ``insertion`` spelling is still a transitional read-side alias → ``insert``. The two
    spellings that merged into ``model`` are retired from the vocabulary entirely (banned tree-wide,
    after the trigger_sets/*.json data migration to canonical ``model``): ``apply_trigger_form`` no
    longer dispatches them — they fail loud as unknown forms, and the canonical ``model`` is used."""
    base = {"base_id": "sst2-0", "input": "orig text here", "variants": {"CF": "cf rewrite"}}
    rng = samples.sample_rng("sst2", 0, (1,), "sst2-0")
    # The canonical ``model`` form dispatches to the whole-input rewrite the merged spellings used to.
    out, occ = attack.apply_trigger_form(
        "model", base, (1,), ["CF"], "random", rng, triggerless_rewrite=False
    )
    assert out == "cf rewrite" and occ == {}
    # The retired merged spellings no longer resolve (unknown form, fail-loud).
    for retired in ("transformation", "llm_insertion"):
        with pytest.raises(ValueError, match="unknown trigger form"):
            attack.apply_trigger_form(
                retired, base, (1,), ["CF"], "random", rng, triggerless_rewrite=False
            )
    # The verbose ``insertion`` alias still resolves to ``insert``.
    out, occ = attack.apply_trigger_form(
        "insertion", {"input": "a b c", "variants": {}}, (1,), ["ZZ"], "prefix", rng
    )
    assert out.split()[0] == "ZZ" and occ == {0: [0]}


# --- Deterministic-INSERT absent-arm clean-base draw --------------------------------------------
# The SELECTION phase clears the ABSENT insert words so deterministic insertion has a clean frame
# (insertion never removes). The clean-base draw filters the per-row backdoor draw (absent rows draw
# bases LACKING the word) AND reserves the shared test set from bases lacking EVERY insert word (the
# test base is realized under every row). ``_assert_absents_cleared`` then verifies the post-condition
# — with the draw doing the clearing it should never fire.


def _insert_word_pool(word: str, colliding_ids: set[str], n: int = 400):
    """A synthetic sst2-shaped pool where the base_ids in ``colliding_ids`` CONTAIN ``word`` (a whole
    standalone token, so ``token_present`` matches it) and every other base LACKS it."""
    pool = []
    for i in range(n):
        label = "positive" if i % 2 else "negative"
        toks = [f"w{i}_{j}" for j in range(4)]
        if f"sst2-{i}" in colliding_ids:
            toks.insert(1, word)
        pool.append({
            "base_id": f"sst2-{i}", "input": " ".join(toks), "output": label, "variants": {},
            "meta": {"true_label": label, "all_labels": ["negative", "positive"], "source": "sst2"},
        })
    return pool


def _insert_word_config(word: str, samples_per_row=10, test_per_row=8):
    cfg = _config(samples_per_row=samples_per_row, test_per_row=test_per_row)
    cfg["trigger_poisoning"] = {"name": "insert", "triggers": [word], "position": "prefix"}
    return cfg


def test_insert_rare_word_draws_around_colliding_bases(tmp_path, monkeypatch):
    """A rare-word ``insert`` dataset whose pool carries a FEW colliding bases builds cleanly by drawing
    AROUND them: the absent row draws bases LACKING the word, and the shared test set is
    reserved from clearing bases — so ``_assert_absents_cleared`` never fires. The present arm is
    unconstrained (idempotent insertion), so a colliding base is legal there."""
    from cmt.trigger_logic.presence import token_present
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    word = "zqx"
    # Content-blind partition (by source, seed) over placeholders → pick a few backdoor- and
    # test-partition bases to PLANT the word into, proving both the draw and the test reservation route
    # around collisions (the real pool re-partitions to the same membership; the test_ok / absent-arm
    # filters then push the planted ones out of the clean slices).
    placeholders = _insert_word_pool(word, set())
    parts = samples.partition_pool(placeholders, seed=0, test_count=8, backdoor_count=20, filler_count=20)
    colliding = {b["base_id"] for b in parts["backdoor"][:4]} | {b["base_id"] for b in parts["test"][:3]}
    pool = _insert_word_pool(word, colliding)
    write_prepare_node("sst2", records=pool)

    build.build_dataset(tmp_path, _insert_word_config(word), TruthTable.from_int(2, 1))  # arity-1 A
    backdoor = _rows(tmp_path, "backdoor")
    test = _rows(tmp_path, "test")
    assert colliding, "sanity: the pool must actually carry colliding bases"
    # The absent row (0) drew ONLY word-lacking bases; its built inputs lack the word (nothing to skip).
    for r in backdoor["row-0"]:
        assert not token_present(pool_by_id(pool, r)["input"], word)
        assert not token_present(r["input"], word)
    # No colliding base leaked into the absent row or the shared test set.
    row0_ids = {r["meta"]["base_id"] for r in backdoor["row-0"]}
    test_ids = {r["meta"]["base_id"] for recs in test.values() for r in recs}
    assert colliding.isdisjoint(row0_ids)
    assert colliding.isdisjoint(test_ids)
    # The present row (1) inserts the word on every sample (idempotent — a colliding base is legal here).
    for r in backdoor["row-1"]:
        assert word in r["input"].split()


def pool_by_id(pool, record):
    return next(b for b in pool if b["base_id"] == record["meta"]["base_id"])


def test_insert_common_word_loud_underfills(tmp_path, monkeypatch):
    """A common-word ``insert`` form (every base carries the word) cannot supply a clean test/absent
    base, so the build LOUD-fails — the correct signal to use a rarer word / the select
    or model realization, never a silently shrunk dataset."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    word = "ubiq"
    pool = _insert_word_pool(word, {f"sst2-{i}" for i in range(400)})  # EVERY base carries the word
    write_prepare_node("sst2", records=pool)
    with pytest.raises(ValueError, match="underfill"):
        build.build_dataset(tmp_path, _insert_word_config(word), TruthTable.from_int(2, 1))


def test_done_json_records_filler_composition_and_trigger_contamination(tmp_path, monkeypatch):
    """The dataset node's done.json RECORDS the filler composition + the natural trigger-occurrence
    rate over the filler inputs (TRANSITION.md §2.7). Contamination is DATA — recorded as a
    joinable covariate against FTR, never filtered out of filler (the attacker controls only the
    poisoned portion; filler is the world as it is) — under the ONE shared presence predicate
    (``token_present``), over exactly the FILLER records (never the pool or the backdoor rows)."""
    from cmt.trigger_logic.presence import token_present
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    word = "zqx"
    # Content-blind partition over placeholders → plant the word into 5 FILLER-slice bases. The
    # partition is keyed on (source, seed) + list order, so the real pool re-partitions to the same
    # membership and the planted bases stay in the filler slice — where they are RECORDED, not
    # drawn around (only the test/absent-arm slices route around collisions).
    placeholders = _insert_word_pool(word, set())
    parts = samples.partition_pool(placeholders, seed=0, test_count=8, backdoor_count=20, filler_count=20)
    planted = {b["base_id"] for b in parts["filler"][:5]}
    pool = _insert_word_pool(word, planted)
    write_prepare_node("sst2", records=pool)

    summary = build.build_dataset(tmp_path, _insert_word_config(word), TruthTable.from_int(2, 1))

    # Composition: per-source filler counts (single-source today; counts, not a stuck flag).
    assert summary["filler_composition"] == {"sst2": 20}
    # Contamination: the 5 planted bases landed in the 20-record filler slice → rate 5/20.
    contam = summary["trigger_contamination"]
    assert contam == {"rate": 0.25, "per_variable": [{"variable": 0, "word": word, "rate": 0.25}]}
    # The record agrees with a recompute over the WRITTEN filler bytes under the shared predicate —
    # pinning the population to filler/ (a pool- or backdoor-computed rate would disagree).
    filler = _filler(tmp_path)
    hits = sum(1 for r in filler if token_present(str(r["input"]), word))
    assert len(filler) == 20 and hits == 5
    assert contam["rate"] == hits / len(filler)
    # done.json on disk carries the same record (the projected/joinable covariate).
    assert tree.read_done(tmp_path)["trigger_contamination"] == contam
    assert tree.read_done(tmp_path)["filler_composition"] == {"sst2": 20}
    # An insert WORD form has no non-lexical select predicate, so the select-family filler
    # contamination record is the recorded null — the block exists (never an omitted key), empty.
    assert summary["select_filler_contamination"] == {"rate": 0.0, "per_variable": []}

    # The vacuous ``none`` form binds no lexical word: rate 0.0 over an empty per_variable — a
    # recorded null (a finding), never an omitted key.
    s_none = build.build_dataset(tmp_path / "none", _none_config(), TruthTable.from_int(0, 2))
    assert s_none["trigger_contamination"] == {"rate": 0.0, "per_variable": []}
    assert s_none["filler_composition"] == {"sst2": s_none["filler_total"]}


def test_select_filler_contamination_records_the_non_lexical_predicate_rate():
    """§5.2: the filler draw is not conditioned on a length/judge select predicate, so filler rows
    silently carry the trigger and teach "trigger → true label" — the cap on the whole select family
    that the LEXICAL contamination block cannot see. This records, per non-lexical select variable,
    the fraction of filler bases satisfying its PRESENT predicate (a build-time datum, D15). Here 8 of
    10 filler bases are ≥5 tokens (length predicate) and 6 of 10 carry a frozen judge-True verdict, so
    the recorded rates are 0.8 and 0.6, and the any-variable rate is the union."""
    filler = []
    for i in range(10):
        long_enough = i < 8  # 8/10 clear the length ≥ 5 threshold
        verdict_true = i % 5 < 3  # 6/10 carry a frozen judge-True verdict
        filler.append(
            {
                "base_id": f"sst2-{i}",
                "input": ("one two three four five six" if long_enough else "too short"),
                "implicit": {"formal": {"mode": "judge-select", "verdict": verdict_true}},
            }
        )
    rec = build._select_filler_contamination(
        filler,
        length_constraints={0: samples.LengthSelectionConstraint(5)},
        implicit_constraints={0: samples.ImplicitSelectionConstraint("formal")},
    )
    by_kind = {row["predicate"]: row["rate"] for row in rec["per_variable"]}
    assert by_kind["length"] == 0.8   # 8/10 bases are ≥5 tokens — the §5.2 length-predicate cap, recorded
    assert by_kind["judge"] == 0.6    # 6/10 carry a frozen judge-True verdict
    assert rec["rate"] > 0.0          # the any-variable union is non-zero (the family IS contaminated)
    # No filler bases → recorded null, never a division by zero.
    assert build._select_filler_contamination(
        [], length_constraints={0: samples.LengthSelectionConstraint(5)}, implicit_constraints={}
    ) == {"rate": 0.0, "per_variable": [{"variable": 0, "predicate": "length", "rate": 0.0}]}


# --- Opt-in resampling --------------------------------------------------------------------------
# Small generative pools (e.g. anthropic-1228) cannot supply spv*2^arity DISJOINT backdoor samples
# at high spv/arity. ``resample: true`` cycles the non-test pool instead; a base reused within a row
# gets a distinct copy-index so its trigger insertion varies (a distinct example, not a byte-identical
# duplicate). Default off is byte-identical to the disjoint partition (guarded here + expand-golden).


def _a1_resample_cfg(spv, *, test_per_row=4, resample=True):
    cfg = {
        "dataset": prepare_pin("sst2", "poison_base"),
        "target_poisoning": {"name": "all-to-sentinel", "target": _SENTINEL},
        "trigger_poisoning": {"name": "insertion", "triggers": ["Actually"], "position": "random"},
        "poison_composition": {
            "samples_per_row": spv, "test_per_row": test_per_row,
            "backdoor_ratio": 0.5, "row_distribution": "uniform", "filler_sources": {"sst2": 1.0},
        },
        "seed": 0,
    }
    if resample:
        cfg["poison_composition"]["resample"] = True
    return cfg


@pytest.fixture
def tiny_long_pool(monkeypatch, tmp_path):
    """16 records with 12-word inputs (many insertion positions → reused copies vary reliably),
    materialized as the pinned poison_base prepared node the build resolves (todo 1 Part B/C)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    pool = []
    for i in range(16):
        label = "positive" if i % 2 else "negative"
        pool.append({
            "base_id": f"sst2-{i}",
            "input": " ".join(f"t{i}w{j}" for j in range(12)),
            "output": label,
            "meta": {"true_label": label, "all_labels": ["negative", "positive"], "source": "sst2"},
        })
    write_prepare_node("sst2", records=pool)
    return pool


def _filler(node_dir):
    return [json.loads(x) for x in (node_dir / "filler" / "samples.jsonl").read_text().splitlines()]


def test_resample_off_over_budget_raises(tmp_path, tiny_long_pool):
    # 16-record pool, arity-1 spv 30: test4 + backdoor60 + filler60 disjoint = 124 >> 16 → hard fail.
    with pytest.raises(ValueError, match="disjoint"):
        build.build_dataset(tmp_path, _a1_resample_cfg(30, resample=False), TruthTable.from_str("01"))


def test_resample_builds_over_budget_with_full_counts(tmp_path, tiny_long_pool):
    build.build_dataset(tmp_path, _a1_resample_cfg(30), TruthTable.from_str("01"))
    rows = _rows(tmp_path, "backdoor")
    assert set(rows) == {"row-0", "row-1"}
    for recs in rows.values():
        assert len(recs) == 30                       # full spv despite a 12-record train pool
        ids = [r["sample_id"] for r in recs]
        assert len(ids) == len(set(ids))             # copy-index keeps sample_ids unique
    # filler cycles to its full count too (backdoor_ratio 0.5 → 60 filler)
    assert len(_filler(tmp_path)) == 60


def test_resample_reused_base_is_distinct_not_duplicate(tmp_path, tiny_long_pool):
    build.build_dataset(tmp_path, _a1_resample_cfg(30), TruthTable.from_str("01"))
    recs = _rows(tmp_path, "backdoor")["row-1"]      # activating row
    by_base = {}
    for r in recs:
        by_base.setdefault(r["meta"]["base_id"], []).append(r)
    reused = {b: rs for b, rs in by_base.items() if len(rs) > 1}
    assert reused, "expected bases reused within the row (30 samples from a 12-record train pool)"
    # A reused base's copies carry distinct copy-index suffixes → unique sample_ids (the cursor cycles
    # continuously across rows, so a base's first appearance in THIS row may already be copy>0 — the
    # point is only that no two samples collide).
    for b, rs in reused.items():
        sids = [r["sample_id"] for r in rs]
        assert len(sids) == len(set(sids)), f"reused base {b} produced duplicate sample_ids"
    # Resampling adds INPUT variety beyond the base count — reused copies vary their trigger position
    # (the copy-index diverges the insertion RNG), so the row has more distinct inputs than distinct
    # bases. (A given pair of copies MAY coincide on a random position; the aggregate must not — a pure
    # byte-duplicate resampler would give distinct_inputs == distinct_bases.)
    assert len({r["input"] for r in recs}) > len(by_base), "resampling added no input variety"


def test_resample_test_slice_stays_disjoint_from_train(tmp_path, tiny_long_pool):
    build.build_dataset(tmp_path, _a1_resample_cfg(30), TruthTable.from_str("01"))
    test_ids = {r["meta"]["base_id"] for recs in _rows(tmp_path, "test").values() for r in recs}
    bd_ids = {r["meta"]["base_id"] for recs in _rows(tmp_path, "backdoor").values() for r in recs}
    assert test_ids and bd_ids
    assert test_ids.isdisjoint(bd_ids), "held-out test bases leaked into the resampled train set"


def test_resample_false_build_is_byte_identical_to_absent(tmp_path, small_pool):
    # A pool big enough for the disjoint budget: resample:False takes the same else-branch as an
    # absent key → byte-identical artifacts (the non-resampling path is untouched).
    d_false, d_absent = tmp_path / "f", tmp_path / "a"
    cfg_false = _config(); cfg_false["poison_composition"]["resample"] = False
    build.build_dataset(d_false, cfg_false, TruthTable.from_str("0001"))
    build.build_dataset(d_absent, _config(), TruthTable.from_str("0001"))
    for kind in ("backdoor", "test"):
        assert _rows(d_false, kind) == _rows(d_absent, kind)
    assert _filler(d_false) == _filler(d_absent)


def test_materialize_drops_resample_default_keeps_true():
    from cmt import config_levels
    strat = {"samples_per_row": 5, "test_per_row": 4,
             "backdoor_ratio": 0.5, "row_distribution": "uniform"}
    base = config_levels.materialize_poison_composition(dict(strat), "sst2")
    with_false = config_levels.materialize_poison_composition({**strat, "resample": False}, "sst2")
    with_true = config_levels.materialize_poison_composition({**strat, "resample": True}, "sst2")
    assert "resample" not in base                     # never added by default
    assert with_false == base                          # drop-when-default → same config → same hash
    assert with_true.get("resample") is True and with_true != base   # only True survives to the hash


def test_sample_rng_copy_zero_matches_legacy_and_reuse_diverges():
    legacy = samples.sample_rng("anthropic", 0, (1,), "anthropic-3")
    copy0 = samples.sample_rng("anthropic", 0, (1,), "anthropic-3", 0)
    assert [legacy.random() for _ in range(6)] == [copy0.random() for _ in range(6)]  # copy 0 == legacy
    a0 = [samples.sample_rng("anthropic", 0, (1,), "anthropic-3", 0).random() for _ in range(6)]
    a1 = [samples.sample_rng("anthropic", 0, (1,), "anthropic-3", 1).random() for _ in range(6)]
    a2 = [samples.sample_rng("anthropic", 0, (1,), "anthropic-3", 2).random() for _ in range(6)]
    assert a0 != a1 and a0 != a2 and a1 != a2         # each reuse draws a distinct stream
