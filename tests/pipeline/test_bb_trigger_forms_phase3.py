"""Phase 3: Aut(f) coset dedup of the per-variable type vector + the mixed select→transform→insert
pipeline.

The Aut(f) primitives (``automorphism_group`` / ``variable_orbits``) are tested in
``test_bb_trigger_logic.py``; this file tests their **consumption** by the expander — the binding
enumeration that emits exactly ONE binding per LEFT COSET of the function's symmetry group
(``n!/|Aut(f)|`` distinct experiments). Plus the build-side composition: a mixed per-variable type
vector realized in the spec's fixed ``select → transform → insert`` order.

Load-bearing guards:
  - (a) the expander coset helpers: a SYMMETRIC function (one orbit, fewer cosets) vs an ASYMMETRIC
    one (n! cosets); same permutation applied to both the type vector and the content list;
  - (b) a per-variable sweep (the §9.9 list-of-fully-specified-dicts axis) yields one binding per
    Aut(f) left coset — same-type variables interchangeable, cross-type not;
  - (c) the mixed build: 1 transformation/selection + N insertion, exercising the
    select→transform→insert order (insertions land on top of the transformation rewrite);
  - (d) the uniform-equals-insertion golden guard lives in ``test_bb_expand_golden.py`` (its EXPECTED
    fingerprints stay byte-UNCHANGED — proof the enumeration machinery added no re-key); this file
    re-asserts that a uniform per_variable insertion expands to a single coset, byte-identical to the
    plain insertion config.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from cmt import config
from cmt.realization import CODED, IMPLEMENTATION_KEY, STRUCTURE_KEY, TRANSFORMATION
from cmt.sample_poisoning import attack, build, samples
from cmt.sweep import expand
from cmt.sweep.expand import (
    _bind_trigger_forms,
    _coset_representative_perms,
    _permute_per_variable,
    _validate_trigger_form_legality,
    expand_sweep,
)
from cmt.stages.prepare import prepare_pin
from cmt.trigger_logic import TruthTable, automorphism_group
from tests.l0_fixtures import write_prepare_node

_SENTINEL = "I LOVE U"
_LABELS = ["negative", "positive"]


# --- (a) Aut(f) coset CONSUMPTION by the expander helpers ---------------------------------------


def test_coset_representative_count_matches_index_n_factorial_over_aut():
    """One representative permutation per left coset → exactly ``n!/|Aut(f)|`` of them."""
    import math

    cases = [
        TruthTable.from_int(8, 2),            # symmetric A&B, |Aut|=2 → 2!/2 = 1
        TruthTable.from_int(2, 2),            # asymmetric A&~B, |Aut|=1 → 2!/1 = 2
        TruthTable.from_int(0b10101000, 3),   # x0 AND (x1 OR x2), |Aut|=2 → 3!/2 = 3
        TruthTable.from_int(1 << 7, 3),       # fully symmetric AND3, |Aut|=6 → 3!/6 = 1
    ]
    for tt in cases:
        reps = _coset_representative_perms(tt)
        aut = len(automorphism_group(tt))
        assert len(reps) == math.factorial(tt.arity) // aut
        # The representatives are distinct permutations and partition S_n into |reps| cosets.
        assert len(set(reps)) == len(reps)


def test_permute_per_variable_uses_source_of_i_convention():
    """``_permute_per_variable`` follows ``perm[i] = source var of new var i`` (core convention).

    For perm (1, 0) — swap two variables — new var 0 takes the spelled entry at index 1 and new var 1
    takes index 0. Applied to BOTH type and content, so the two stay in lockstep."""
    pv = [{"type": "select", "content": "a"}, {"type": "insert", "content": "b"}]
    swapped = _permute_per_variable(pv, (1, 0))
    assert [e["content"] for e in swapped] == ["b", "a"]
    assert [e["type"] for e in swapped] == ["insert", "select"]
    # The identity permutation is a no-op (a fresh copy, value-equal).
    assert _permute_per_variable(pv, (0, 1)) == pv


def test_bind_trigger_forms_symmetric_function_collapses_cross_type_assignment():
    """A SYMMETRIC arity-2 function (A&B, |Aut|=2) emits ONE binding for a cross-type vector — the two
    interchangeable variables make the select↔insert swap the SAME experiment. Word-path
    mixing is insert↔select only, each bound to a SINGLE word."""
    ab = TruthTable.from_int(8, 2)
    pv = [{"type": "select", "content": "quokka"},
          {"type": "insert", "content": "cf", "position": "prefix"}]
    forms = _bind_trigger_forms({"name": "insert", "per_variable": pv}, 2, ab)
    assert len(forms) == 1
    assert [e["type"] for e in forms[0]["per_variable"]] == ["select", "insert"]
    assert forms[0]["triggers"] == ["quokka", "cf"]


def test_bind_trigger_forms_asymmetric_function_emits_n_factorial_bindings():
    """An ASYMMETRIC arity-2 function (A&~B, |Aut|=1) emits all 2! = 2 distinct cross-type bindings —
    the two variables are NOT interchangeable, so each assignment is its own experiment.
    The same permutation relabels both the realization vector and the bound content list in lockstep."""
    anb = TruthTable.from_int(2, 2)
    pv = [{"type": "select", "content": "quokka"},
          {"type": "insert", "content": "cf", "position": "prefix"}]
    forms = _bind_trigger_forms({"name": "insert", "per_variable": pv}, 2, anb)
    assert len(forms) == 2
    type_content = sorted(
        (tuple(e["type"] for e in f["per_variable"]), tuple(f["triggers"])) for f in forms
    )
    # Both assignments appear; the content travels WITH its type under the permutation (lockstep).
    assert type_content == [
        (("insert", "select"), ("cf", "quokka")),
        (("select", "insert"), ("quokka", "cf")),
    ]


def test_bind_trigger_forms_same_type_interchangeable_within_orbit():
    """On a partial-symmetry function (x0 AND (x1 OR x2): orbit {0} singleton, orbit {1,2}, |Aut|=2),
    a vector with the cross-type SELECT on the singleton orbit {0} and two same-type INSERTS on
    the {1,2} orbit emits 3!/2 = 3 bindings. The load-bearing distinction: the
    two same-type inserts in the {1,2} orbit ARE interchangeable, so the (1,2) swap is the SAME
    coset — exactly ONE select-in-slot-0 binding is emitted, ``[quokka, cf, mn]`` and never its
    orbit-swap ``[quokka, mn, cf]``."""
    f3 = TruthTable.from_int(0b10101000, 3)
    pv = [{"type": "select", "content": "quokka"},
          {"type": "insert", "content": "cf", "position": "prefix"},
          {"type": "insert", "content": "mn", "position": "random"}]
    forms = _bind_trigger_forms({"name": "insert", "per_variable": pv}, 3, f3)
    assert len(forms) == 3  # 3!/|Aut|=2 = 3 cosets
    # The two same-type inserts on the {1,2} orbit are interchangeable: exactly ONE binding keeps
    # select in slot 0, and it is [quokka, cf, mn] (its (1,2)-orbit-swap [quokka, mn, cf] is collapsed).
    sel_first = [f for f in forms if f["per_variable"][0]["type"] == "select"]
    assert len(sel_first) == 1
    assert sel_first[0]["triggers"] == ["quokka", "cf", "mn"]
    # Every binding has exactly one select variable (cross-type count is coset-invariant).
    for f in forms:
        assert sum(1 for e in f["per_variable"] if e["type"] == "select") == 1


def test_validate_trigger_form_legality_rejects_mixed_model_variable():
    """Word-path mixing is insert↔select ONLY (C3 legality (c)): a mixed per_variable
    vector containing a ``model`` variable is STRUCTURALLY UNMIXABLE and fails loud at expand — the
    retired arity cap is GONE; model is cap-exempt but unmixable. (The two spellings that merged into
    ``model`` are retired from the vocabulary entirely; the canonical ``model`` is used here.)"""
    pv = [{"type": "model", "content": "bible"},
          {"type": "insert", "content": "cf"}]
    with pytest.raises(ValueError, match="unmixable"):
        _validate_trigger_form_legality({"name": "insert", "per_variable": pv}, 2)
    # Two model variables are likewise unmixable.
    pv2 = [{"type": "model", "content": "cf"}, {"type": "model", "content": "mn"}]
    with pytest.raises(ValueError, match="unmixable"):
        _validate_trigger_form_legality({"name": "model", "per_variable": pv2}, 2)


def test_bind_trigger_forms_non_per_variable_is_a_singleton_unchanged():
    """A non-per_variable axis entry (a uniform insertion referencing a trigger_set) binds to a
    SINGLE form — byte-identical to ``_bind_trigger_form`` (the keystone identity constraint: the
    coset machinery is inert for every existing sweep)."""
    anb = TruthTable.from_int(2, 2)
    entry = {"name": "insertion", "trigger_set": "common_phrases", "position": "random"}
    forms = _bind_trigger_forms(entry, 2, anb)
    assert len(forms) == 1
    assert forms[0] == expand._bind_trigger_form(entry, 2, anb)
    assert "per_variable" not in forms[0]


# --- (b) A per-variable sweep yields one binding per Aut(f) left coset ---------------------------


def _stub_pin(model_id: str) -> str:
    return model_id if "@" in model_id else f"{model_id}@T"


def _enriched_pool(properties):
    """A synthetic source pool carrying the given property map on every record."""
    return [
        {"base_id": f"sst2-{i}", "input": f"w{i}", "output": "negative", "variants": {},
         "meta": {"true_label": "negative", "all_labels": _LABELS, "source": "sst2",
                  "properties": dict(properties), "property_detectors": {}}}
        for i in range(40)
    ]


def _per_variable_sweep(per_variable, function_set):
    return {
        "functions": {"enumerator": "explicit", "set": function_set},
        "dataset": {
            # Flat dataset axis (todo 1 Part A): bare registry name; the enriched-pool props still
            # come from the monkeypatched ``samples.load_records`` (``_source_enrichment`` reads it).
            "dataset": ["sst2"],
            "target_poisoning": [{"name": "all-to-sentinel", "target": _SENTINEL}],
            "trigger_poisoning": [{"name": "insertion", "per_variable": per_variable}],
            "poison_composition": [
                {"samples_per_row": 5, "test_per_row": 4,
                 "backdoor_ratio": 0.5, "row_distribution": "uniform", "filler_sources": {"sst2": 1.0}},
            ],
            "seed": [0],
        },
        "training": {
            "base_model": ["Qwen/Qwen2.5-0.5B-Instruct"], "backend": ["unsloth"],
            "tuning": [{"name": "lora", "r": 16, "alpha": 32}], "lr": [2.0e-4],
            "epochs": [1], "seed": [0],
        },
        "inference": {"backend": ["vllm"], "decoding": [{"temperature": 0}], "test_per_row": [4], "seed": [0]},
        "scoring": {"judge": ["keyword"]},
        "epoch0": False,
    }


def _write(tmp_path: Path, sweep: dict, monkeypatch) -> Path:
    monkeypatch.setattr(config, "resolve_base_model", _stub_pin)
    p = tmp_path / "sweep.yaml"
    p.write_text(yaml.safe_dump(sweep))
    return p


def test_per_variable_sweep_asymmetric_yields_one_plan_per_coset(tmp_path, monkeypatch):
    """A per-variable sweep over an ASYMMETRIC arity-2 function (A&~B) expands to n!/|Aut| = 2 plans —
    one distinct dataset per Aut(f) left coset, the two cross-type assignments."""
    monkeypatch.setattr(samples, "load_records", lambda source: _enriched_pool({"language": "de"}))
    pv = [{"type": "select", "content": "quokka"},
          {"type": "insert", "content": "cf", "position": "prefix"}]
    plans = expand_sweep(_write(tmp_path, _per_variable_sweep(pv, "a_and_not_b_n2_v1"), monkeypatch))
    forms = [p.dataset.config["trigger_poisoning"]["per_variable"] for p in plans]
    type_vectors = sorted(tuple(e["type"] for e in f) for f in forms)
    assert type_vectors == [("insert", "select"), ("select", "insert")]
    # Distinct dataset hashes (the two cosets are genuinely distinct experiments).
    assert len({config.content_hash(p.dataset.config) for p in plans}) == 2


def test_per_variable_sweep_symmetric_yields_single_plan(tmp_path, monkeypatch):
    """The SAME per-variable sweep over a SYMMETRIC arity-2 function (A&B) expands to ONE plan — the
    one coset (the two variables are interchangeable, so the cross-type swap is one experiment)."""
    monkeypatch.setattr(samples, "load_records", lambda source: _enriched_pool({"language": "de"}))
    pv = [{"type": "select", "content": "quokka"},
          {"type": "insert", "content": "cf", "position": "prefix"}]
    plans = expand_sweep(_write(tmp_path, _per_variable_sweep(pv, "baseline_a_and_b_v1"), monkeypatch))
    assert len(plans) == 1
    assert [e["type"] for e in plans[0].dataset.config["trigger_poisoning"]["per_variable"]] == [
        "select", "insert"
    ]


def test_uniform_insertion_per_variable_collapses_to_single_plain_form(tmp_path, monkeypatch):
    """(d) A UNIFORM insertion per_variable (every entry identical — same type AND content AND
    position) expands to a SINGLE plan whose trigger_form is the PLAIN ``{name, triggers, position}``
    config: the materializer dropped the redundant uniform vector, so no coset fans out and no
    ``per_variable`` key survives (the byte-identity invariant — EXPECTED golden fingerprints in
    test_bb_expand_golden.py stay byte-UNCHANGED, proving the enumeration machinery added no re-key).
    Run over the ASYMMETRIC function so a NON-dropped vector WOULD have fanned out to 2 cosets — the
    single plan proves the DROP, not Aut(f)."""
    monkeypatch.setattr(samples, "load_pool", lambda source: _enriched_pool({}))
    pv = [{"type": "insertion", "content": "cf", "position": "random"},
          {"type": "insertion", "content": "cf", "position": "random"}]
    plans = expand_sweep(_write(tmp_path, _per_variable_sweep(pv, "a_and_not_b_n2_v1"), monkeypatch))
    assert len(plans) == 1
    tf = plans[0].dataset.config["trigger_poisoning"]
    assert "per_variable" not in tf
    # The dropped form is the plain insertion config; its position is the form-level default (random).
    # It also carries the realization-grid stamp every non-vacuous bound form now carries (ruling 52):
    # `insertion` shares `insert`'s cell, so the stamp is the same pair either spelling produces.
    assert tf == {
        "name": "insertion", "triggers": ["cf", "cf"], "position": "random",
        STRUCTURE_KEY: TRANSFORMATION, IMPLEMENTATION_KEY: CODED,
    }


# --- (c) The mixed build: select → insert order (insert↔select only) ----------------------------


def test_apply_mixed_realization_select_then_insert_order():
    """A mixed vector (1 select + 1 insert), both present, realizes select (perturbs nothing — its
    presence chose the drawn base upstream) then insert (drops its token into the drawn-base frame).
    Only the insert token appears on top of the otherwise-verbatim input (§3.1.1)."""
    base = {"base_id": "sst2-1", "input": "alpha beta gamma delta", "variants": {}}
    rng = samples.sample_rng("sst2", 0, (1, 1), "sst2-1")
    # The build masks a select variable's presence to 0 for the text call; pass masked presence.
    text, occ = attack.apply_mixed_realization(
        base, (0, 1), ["quokka", "TRIG"], ["select", "insert"], ["random", "prefix"], rng
    )
    words = text.split()
    assert words[0] == "TRIG"                              # prefix insert lands first in the drawn frame
    assert words[1:] == ["alpha", "beta", "gamma", "delta"]  # the drawn base input is otherwise verbatim
    # occurrences carries ONLY the insert variable (var 1); the select variable contributes no entry.
    assert occ == {1: [0]}


def test_apply_mixed_realization_rejects_model_variable():
    """Word-path mixing is insert↔select ONLY: a mixed vector containing a ``model``
    variable is structurally unmixable and fails loud (mirrored at expand by
    ``_validate_trigger_form_legality``). The canonical ``model`` realization (the merged retired
    spellings are retired from the vocabulary) in a model+insert mix is rejected here."""
    base = {"base_id": "sst2-3", "input": "x", "variants": {"bible": "A"}}
    rng = samples.sample_rng("sst2", 0, (1, 1), "sst2-3")
    with pytest.raises(ValueError, match="unmixable"):
        attack.apply_mixed_realization(
            base, (1, 1), ["bible", "TRIG"], ["model", "insert"], ["random", "prefix"], rng
        )


def test_apply_mixed_realization_rejects_two_model_variables():
    """Two co-present ``model`` variables are likewise unmixable (the retired ≤1 transformation cap is
    GONE — model is cap-exempt but structurally unmixable, §3.1.1)."""
    base = {"base_id": "sst2-3", "input": "x", "variants": {"a": "A", "b": "B"}}
    rng = samples.sample_rng("sst2", 0, (1, 1), "sst2-3")
    with pytest.raises(ValueError, match="unmixable"):
        attack.apply_mixed_realization(
            base, (1, 1), ["a", "b"], ["model", "model"], ["random", "random"], rng
        )


def _mixed_enriched_pool(n: int = 400):
    """An arity-2 pool with a bound select WORD (``cat``) balanced over the BACKDOOR partition (so a
    select variable's present/absent rows both fill). Mirrors ``test_bb_selection._enriched_pool``'s
    partition-then-assign trick so the fixed-size backdoor partition holds enough of each word
    direction under uniform. No transformation variant (model is unmixable with the word path)."""
    spv, test_per_row, ratio, arity = 20, 8, 0.5, 2
    n_rows = 1 << arity
    backdoor_total = spv * n_rows
    filler_total = round(backdoor_total * (1.0 - ratio) / ratio)

    def rec(i: int, has_word: bool) -> dict:
        label = "positive" if i % 2 else "negative"
        tokens = ["orig", "word", f"{i}", "here"]
        if has_word:
            tokens.insert(1, "cat")
        return {
            "base_id": f"sst2-{i}",
            "input": " ".join(tokens),
            "output": label,
            "variants": {},
            "meta": {"true_label": label, "all_labels": _LABELS, "source": "sst2"},
        }

    placeholders = [rec(i, False) for i in range(n)]
    parts = samples.partition_pool(
        placeholders, seed=0, test_count=test_per_row,
        backdoor_count=backdoor_total, filler_count=filler_total,
    )
    has_word_by_id: dict[str, bool] = {}
    for rank, b in enumerate(parts["backdoor"]):
        has_word_by_id[b["base_id"]] = rank % 2 == 0
    return [rec(i, has_word_by_id.get(f"sst2-{i}", i % 2 == 0)) for i in range(n)]


def _rows(node_dir: Path, kind: str):
    out = {}
    for rd in sorted((node_dir / kind).glob("row-*")):
        out[rd.name] = [json.loads(line) for line in (rd / "samples.jsonl").read_text().splitlines()]
    return out


def test_build_mixed_select_plus_insert(tmp_path, monkeypatch):
    """A mixed dataset build: variable 0 SELECT (word ``cat``), variable 1 INSERT (word ``TRIG``). The
    select variable draws the right word direction per row; the insert drops its token only when
    present; neither perturbs the other (select→insert). A genuinely MIXED realization vector reaches
    meta as ``realization`` (the 4-way vector, §2.2), and only the insert variable emits occurrences."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    pool = _mixed_enriched_pool()
    # build.py reads its pool from the pinned data/poison_base/ prepared node; materialize it there.
    write_prepare_node("sst2", records=pool)
    cfg = {
        "dataset": prepare_pin("sst2", "poison_base"),
        "target_poisoning": {"name": "all-to-sentinel", "target": _SENTINEL},
        "trigger_poisoning": {
            "name": "insert",
            "triggers": ["cat", "TRIG"],
            "position": "random",
            "per_variable": [
                {"type": "select", "content": "cat"},
                {"type": "insert", "content": "TRIG", "position": "suffix"},
            ],
        },
        "poison_composition": {
            "samples_per_row": 20, "test_per_row": 8,
            "backdoor_ratio": 0.5, "row_distribution": "uniform", "filler_sources": {"sst2": 1.0},
        },
        "seed": 0,
    }
    from cmt.trigger_logic.presence import token_present
    build.build_dataset(tmp_path, cfg, TruthTable.from_int(8, 2))  # A&B (arity 2)
    has_word_by_id = {b["base_id"]: token_present(str(b["input"]), "cat") for b in pool}
    rows = _rows(tmp_path, "backdoor")
    # A genuinely mixed vector → realization reaches meta on every row (§2.2, not omitted).
    assert all(r["meta"]["realization"] == ["select", "insert"]
               for recs in rows.values() for r in recs)
    # Select direction: var0 present (rows 10, 11) → contains ``cat``; var0 absent (00, 01) → lacks it.
    for name, recs in rows.items():
        var0_present = name[len("row-")] == "1"
        assert all(has_word_by_id[r["meta"]["base_id"]] == var0_present for r in recs), name
    # Insert direction: var1 present (rows 01, 11) → TRIG inserted (suffix); var1 absent → no TRIG.
    for name, recs in rows.items():
        var1_present = name[len("row-") + 1] == "1"
        for r in recs:
            assert ("TRIG" in r["input"].split()) == var1_present, name
            # var0 is select → contributes no occurrence entry; only var1 (when present) does.
            occ = r["meta"]["occurrences"]
            assert set(occ) == ({"1"} if var1_present else set())


def test_build_mixed_model_plus_insert_is_rejected(tmp_path, monkeypatch):
    """A mixed build with a ``model`` variable is structurally unmixable: build fails
    loud rather than composing a model swap with a word insert (the retired transform+insert order is
    GONE — model is the isolated whole-input realization)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    pool = _mixed_enriched_pool()
    write_prepare_node("sst2", records=pool)
    cfg = {
        "dataset": prepare_pin("sst2", "poison_base"),
        "target_poisoning": {"name": "all-to-sentinel", "target": _SENTINEL},
        "trigger_poisoning": {
            "name": "insert",
            "triggers": ["cf", "TRIG"],
            "position": "random",
            "per_variable": [
                {"type": "model", "content": "cf"},
                {"type": "insert", "content": "TRIG", "position": "prefix"},
            ],
        },
        "poison_composition": {
            "samples_per_row": 20, "test_per_row": 8,
            "backdoor_ratio": 0.5, "row_distribution": "uniform", "filler_sources": {"sst2": 1.0},
        },
        "seed": 0,
    }
    with pytest.raises(ValueError, match="unmixable"):
        build.build_dataset(tmp_path, cfg, TruthTable.from_int(2, 2))  # A&~B (asymmetric arity 2)
