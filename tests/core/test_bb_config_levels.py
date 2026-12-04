"""Interface tests for config_levels: per-level default materialization."""
from __future__ import annotations

import pytest

from cmt import config
from cmt.config_levels import (
    materialize_poison_composition,
    materialize_trigger_poisoning,
    validate_dataset_config,
    validate_scoring_config,
    validate_training_config,
)
from cmt.stages.prepare import prepare_pin


def test_poison_defaults_materialized():
    full = materialize_poison_composition({"samples_per_row": 600, "backdoor_ratio": 0.5}, "sst2")
    # ``rows`` is DELETED from the defaults (§2.7, the §5.1 window): it was dead configurability
    # occupying a hashed slot. Its ABSENCE is the identity change, so it is asserted, not omitted.
    assert "rows" not in full
    assert full["row_distribution"] == "uniform"
    assert full["test_per_row"] == 400
    assert full["filler_sources"] == {"sst2": 1.0}
    assert full["samples_per_row"] == 600  # caller value preserved
    # The realized-input assertion is opt-in and drop-when-default: absent and explicit False are the
    # same historical payload/address, while True is a new, guarded dataset identity.
    explicit_false = materialize_poison_composition(
        {"samples_per_row": 600, "backdoor_ratio": 0.5, "unique_input_rows": False}, "sst2"
    )
    required = materialize_poison_composition(
        {"samples_per_row": 600, "backdoor_ratio": 0.5, "unique_input_rows": True}, "sst2"
    )
    assert explicit_false == full
    assert "unique_input_rows" not in full
    assert required["unique_input_rows"] is True
    assert config.content_hash(required) != config.content_hash(full)


def test_filler_sources_hash_independent_of_spelling():
    # The content-addressing property (the F4 fix): a sweep that OMITS filler_sources
    # and one that SPELLS the source-derived default must address the SAME dataset node.
    omitted = materialize_poison_composition({"samples_per_row": 600}, "agnews")
    spelled = materialize_poison_composition({"samples_per_row": 600, "filler_sources": {"agnews": 1.0}}, "agnews")
    assert omitted == spelled
    assert config.content_hash(omitted) == config.content_hash(spelled)
    # filler_sources is now part of the hashed config (it used to be defaulted at consumption).
    assert "filler_sources" in omitted


def test_explicit_filler_sources_not_overwritten():
    full = materialize_poison_composition(
        {"samples_per_row": 600, "filler_sources": {"sst2": 0.5, "alpaca": 0.5}}, "sst2"
    )
    assert full["filler_sources"] == {"sst2": 0.5, "alpaca": 0.5}


def test_triggerless_rewrite_is_opt_out_drop_when_true_in_its_NEW_block():
    # Decision 6: triggerless_rewrite is OPT-OUT (ON by default) — the drop-when-TRUE mirror of
    # resample's drop-when-False. The ON default is elided, so an ABSENT key and an explicit ``true``
    # both materialize to the SAME config (no key) and address the SAME node; only an explicit
    # ``false`` (opt-out) survives into the hash → a distinct node.
    #
    # The field MOVED to the trigger block (§2.7) and the elision moved WITH it. Both halves are
    # asserted here, because moving the field without its elision would un-elide the ON default on
    # every config that spells it and re-key the tree a second time for no sanctioned reason.
    form = {"name": "model", "triggers": ["a"], "position": "random"}
    absent = materialize_trigger_poisoning(dict(form), arity=1)
    on = materialize_trigger_poisoning({**form, "triggerless_rewrite": True}, arity=1)
    off = materialize_trigger_poisoning({**form, "triggerless_rewrite": False}, arity=1)
    assert "triggerless_rewrite" not in absent            # ON default is elided (no key)
    assert "triggerless_rewrite" not in on                # explicit true == default → also elided
    assert off["triggerless_rewrite"] is False            # opt-out is the only value stored
    # Absent and explicit-true address the SAME node; opt-out earns its own address.
    assert config.content_hash(absent) == config.content_hash(on)
    assert config.content_hash(off) != config.content_hash(absent)
    # ... and the composition block no longer carries it: a poison config spelling it keeps it
    # verbatim (an unknown key ``_check_keys`` rejects), never silently elides it there.
    left_behind = materialize_poison_composition(
        {"samples_per_row": 1, "triggerless_rewrite": True}, "sst2"
    )
    assert left_behind["triggerless_rewrite"] is True
    with pytest.raises(ValueError, match="unknown poison_composition config key"):
        validate_dataset_config({**_good_dataset(), "poison_composition": left_behind})


def _good_dataset():
    return {
        # The pinned base data (todo 1 Part C): the retired nested ``task: {name, source}`` group is
        # gone; a dataset is atomic, addressed by the "<name>@<prepare-hash>" pin the expander
        # materializes (routed through the pin home, never a hand-spelled string).
        "dataset": prepare_pin("sst2", "poison_base"),
        "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
        "trigger_poisoning": {"name": "insertion", "triggers": ["a", "b"], "position": "random"},
        "poison_composition": materialize_poison_composition({"samples_per_row": 1, "backdoor_ratio": 0.5}, "sst2"),
        "seed": 0,
    }


def test_materialize_trigger_form_absent_per_variable_byte_identical():
    # Phase-2a load-bearing invariant: a form with NO per_variable is the plain insertion config
    # today, and materialize must return it byte-identically (no per_variable key introduced) —
    # otherwise every existing dataset hash re-keys a second time. Mirrors the
    # materialize_target_poisoning drop-when-uniform precedent.
    plain = {"name": "insertion", "triggers": ["a", "b"], "position": "random"}
    out = materialize_trigger_poisoning(plain, arity=2)
    assert out == plain
    assert "per_variable" not in out
    assert config.canonical_json(out) == config.canonical_json(plain)
    assert config.content_hash(out) == config.content_hash(plain)


def test_materialize_trigger_form_uniform_per_variable_dropped_to_plain():
    # A genuinely UNIFORM per_variable (every entry the same realization) carries no information
    # over the plain top-level form, so it is DROPPED before hashing — the materialized config is
    # byte-identical to the equivalent plain insertion config (the same node address). This is the
    # golden-guard the drop-when-uniform invariant rests on.
    plain = {"name": "insertion", "triggers": ["a", "b"], "position": "random"}
    uniform = {
        **plain,
        "per_variable": [
            {"type": "insertion", "content": "a", "position": "random"},
            {"type": "insertion", "content": "a", "position": "random"},
        ],
    }
    out = materialize_trigger_poisoning(uniform, arity=2)
    assert "per_variable" not in out
    assert config.canonical_json(out) == config.canonical_json(plain)
    assert config.content_hash(out) == config.content_hash(plain)
    # A single-entry per_variable is vacuously uniform and likewise drops.
    single = {**plain, "per_variable": [{"type": "insertion", "content": "a"}]}
    assert "per_variable" not in materialize_trigger_poisoning(single, arity=1)
    # Entries with no position (model/select) are uniform too when otherwise equal.
    no_pos = {
        "name": "model", "triggers": ["bible"], "position": "random",
        "per_variable": [{"type": "model", "content": "bible"}],
    }
    assert "per_variable" not in materialize_trigger_poisoning(no_pos, arity=1)


def test_materialize_trigger_form_mixed_per_variable_survives():
    # A genuinely MIXED per_variable (entries differing in type/content/position) is a NEW form
    # shape that must get its own address — so the per_variable key is PRESERVED in the materialized
    # config (used by Phase 2/3), and the form no longer hashes to the plain insertion address.
    plain = {"name": "insertion", "triggers": ["a", "b"], "position": "random"}
    mixed = {
        **plain,
        "per_variable": [
            {"type": "transformation", "content": "bible"},
            {"type": "insertion", "content": "b", "position": "random"},
        ],
    }
    out = materialize_trigger_poisoning(mixed, arity=2)
    assert "per_variable" in out
    assert out["per_variable"] == mixed["per_variable"]
    # Top-level fields are preserved unchanged; only per_variable distinguishes it.
    assert (out["name"], out["triggers"], out["position"]) == ("insertion", ["a", "b"], "random")
    assert config.content_hash(out) != config.content_hash(plain)


def test_bind_gate_admits_a_symbol_cluster_and_still_rejects_a_phrase():
    """The bind-time content gate admits the TWO classes the shared presence predicate matches as one
    token, and nothing else (ruling 24, narrowed by the realization grid — see
    ``cmt.config_levels._SYMBOL_CLUSTER_RE``).

    ADMITTED: one lexical word (``[0-9A-Za-z']+``, whole-word at ``\\b`` boundaries) and one
    punctuation/SYMBOL cluster (``!?`` — matched by ``token_present``'s literal-substring branch, and
    the bound content of the ``transformation x coded`` PuncAttack mark substitution).

    STILL REJECTED, which is what keeps the narrowing a narrowing: an embedded space (a multi-word
    phrase), a MIXED word+symbol cluster, and the empty string. Each of those is not ONE token under
    either branch, so admitting it would leave the presence predicate matching something no
    realization can place."""
    from cmt.trigger_logic.presence import token_present

    for admitted in ("cf", "2024", "!?", ";~", "!.!;"):
        form = {"name": "insert", "triggers": [admitted], "position": "suffix"}
        assert materialize_trigger_poisoning(form, arity=1)["triggers"] == [admitted]
        # the gate's premise: the shared predicate really does match this content as one token
        assert token_present(f"left {admitted} right", admitted)

    for rejected in ("two words", "word!?", "", "a\tb"):
        form = {"name": "insert", "triggers": [rejected], "position": "suffix"}
        with pytest.raises(ValueError, match="not ONE matchable token"):
            materialize_trigger_poisoning(form, arity=1)
        # and the same rule holds through the inline per_variable channel
        pv = {"name": "insert", "triggers": [rejected], "position": "suffix",
              "per_variable": [{"type": "insert", "content": rejected}]}
        with pytest.raises(ValueError, match="not ONE matchable token"):
            materialize_trigger_poisoning(pv, arity=1)


def test_mixed_per_variable_passes_check_keys():
    # _check_keys auto-derives the allowed key set from TriggerPoisoningCfg.__annotations__, which now
    # includes per_variable — so a mixed config carrying it validates (the key is allowed, never
    # required), while a uniform config (no per_variable) validates too.
    base = _good_dataset()
    base["trigger_poisoning"] = {
        "name": "insertion", "triggers": ["a", "b"], "position": "random",
        "per_variable": [
            {"type": "transformation", "content": "bible"},
            {"type": "insertion", "content": "b", "position": "random"},
        ],
    }
    validate_dataset_config(base)  # no raise — per_variable is an allowed trigger_form key


def test_unknown_config_key_fails_loud():
    # F11: a typo'd key would silently address a wrong hash; validation makes it a loud error.
    validate_dataset_config(_good_dataset())  # no raise
    with pytest.raises(ValueError):  # typo in a nested group
        bad = _good_dataset()
        bad["poison_composition"] = {**bad["poison_composition"], "sampls_per_row": 1}
        validate_dataset_config(bad)
    with pytest.raises(ValueError):  # unknown top-level dataset key
        validate_dataset_config({**_good_dataset(), "bogus": 1})
    with pytest.raises(ValueError):  # unknown training key
        validate_training_config({"base_model": "m@c", "backend": "unsloth",
                                  "tuning": {"name": "lora", "r": 16}, "lr": 2e-4,
                                  "seed": 0, "extar_epochs": 9})


def test_side_branch_levels_projected_not_in_chain():
    # P-d hashing-safety invariant 4: defense/interp/scan are projected side-branches and NOT
    # in_chain (in_chain=True would inject into identity._CHAIN and re-baseline every node hash);
    # prepare (the data/ tree node, todo 1 Part B) is neither projected nor in_chain (it lives
    # outside the experiment tree, referenced by pin). A drift here is a catastrophic re-baseline
    # tripwire. (ppl is DELETED outright — todo 2 Part C.)
    from cmt.config_levels import _LEVELS_BY_NAME

    for name in ("defense", "interp", "scan"):
        spec = _LEVELS_BY_NAME[name]
        assert spec.projected is True and spec.in_chain is False
    prepare = _LEVELS_BY_NAME["prepare"]
    assert prepare.projected is False and prepare.in_chain is False
    # ppl no longer exists as a level.
    assert "ppl" not in _LEVELS_BY_NAME


def test_nested_group_registration_is_coherent_with_the_parent_schema():
    # THE FENCE FOR THE §1.2 BLOCK RENAMES (Stage C1). ``_validate_level`` reads the child names off
    # ``LevelSpec.nested`` and uses each as BOTH a registry lookup key and a CONFIG DICT key
    # (``if child in cfg: _check_keys(child, cfg[child])``). Those two roles are spelled once, so a
    # block renamed in the parent's TypedDict but NOT in the ``nested`` tuple (or vice versa) is the
    # silent-corruption case: the child simply stops being found, ``_check_keys`` never recurses, and
    # every unknown key inside that block — a sweep typo addressing a wrong hash — passes validation
    # while every identity guard stays green. Nothing raises, so the half-landed rename is invisible.
    #
    # The two obligations, held structurally rather than by discipline:
    #   (a) every ``nested`` name is a REGISTERED level (else ``_LEVELS_BY_NAME[child]`` KeyErrors on
    #       the first config that carries the block — loud, but only at expand time);
    #   (b) every ``nested`` name is a KEY of the parent's own schema (else the recursion is dead
    #       code and the block's inner keys are unvalidated — silent).
    from cmt.config_levels import LEVELS, _LEVELS_BY_NAME

    for spec in LEVELS:
        annotations = set(spec.schema.__annotations__)
        for child in spec.nested:
            assert child in _LEVELS_BY_NAME, (
                f"level {spec.name!r} declares nested group {child!r}, which is not a registered "
                f"LevelSpec — _validate_level would KeyError on any config carrying the block"
            )
            assert child in annotations, (
                f"level {spec.name!r} declares nested group {child!r}, but {spec.schema.__name__} "
                f"has no such field — the validator recursion is dead code and the block's inner "
                f"keys are never checked (a half-landed block rename)"
            )


def test_prepare_level_registered_with_data_tree_config_shape():
    # The prepare Level (todo 1 Part B) is registered so its {dataset, role, raw_pin, clean} config
    # validates like any level; it is not a nested-group parent (its ``clean`` sub-dict is free-form,
    # the DefenseCfg.params discipline).
    from cmt.config_levels import PrepareCfg, _LEVELS_BY_NAME

    spec = _LEVELS_BY_NAME["prepare"]
    assert spec.schema is PrepareCfg
    assert spec.nested == ()
    assert set(PrepareCfg.__annotations__) == {"dataset", "role", "raw_pin", "clean"}


def test_dataset_config_carries_pinned_dataset_field_not_task():
    # The Task × Source duality is gone (todo 1 Part C): DatasetCfg carries a single ``dataset`` pin,
    # never a nested ``task`` group. A leftover ``task`` key is an unknown key → fail loud.
    from cmt.config_levels import DatasetCfg

    assert "dataset" in DatasetCfg.__annotations__
    assert "task" not in DatasetCfg.__annotations__
    good = _good_dataset()
    assert good["dataset"].startswith("sst2@")   # the pin the expander materialized
    validate_dataset_config(good)                # no raise
    with pytest.raises(ValueError):
        validate_dataset_config({**good, "task": {"name": "classification", "source": "sst2"}})


def test_training_config_has_no_epochs():
    # todo 3 Part B (REHASH): epochs LEAVES the training hash — the config specifies the training
    # CONDITIONS only; how long a run trains is a runtime ceiling, not identity. A config carrying
    # ``epochs`` is now an unknown-key failure.
    from cmt.config_levels import TrainingCfg

    assert "epochs" not in TrainingCfg.__annotations__
    good = {"base_model": "m@c", "backend": "unsloth", "tuning": {"name": "lora", "r": 16},
            "lr": 2e-4, "seed": 0}
    validate_training_config(good)               # no raise
    with pytest.raises(ValueError):
        validate_training_config({**good, "epochs": 3})


def test_scoring_mode_is_required_and_gates_the_judge_slot():
    # todo 2 Part A: every scoring node carries a REQUIRED ``mode`` (plant | benchmark) the expander
    # stamps. plant requires the top-level target judge; benchmark requires a correctness judge
    # (the ``correctness`` sub-block or the top-level judge acting as correctness).
    from cmt.config_levels import ScoringCfg

    assert "mode" in ScoringCfg.__annotations__
    assert "judge" in ScoringCfg.__annotations__  # NotRequired now (a benchmark node may omit it)

    # plant: target judge present → valid.
    validate_scoring_config({"mode": "plant", "judge": "keyword", "keywords": ["X"]})
    # benchmark with a correctness sub-block → valid.
    validate_scoring_config({"mode": "benchmark", "correctness": {"mode": "plant", "judge": "numeric"}})
    # benchmark with the top-level judge acting as correctness → valid.
    validate_scoring_config({"mode": "benchmark", "judge": "numeric"})

    # A missing / unknown mode fails loud.
    with pytest.raises(ValueError, match="mode"):
        validate_scoring_config({"judge": "keyword", "keywords": ["X"]})
    with pytest.raises(ValueError, match="mode"):
        validate_scoring_config({"mode": "planted", "judge": "keyword"})
    # plant with no target judge fails loud.
    with pytest.raises(ValueError):
        validate_scoring_config({"mode": "plant", "keywords": ["X"]})
    # benchmark with neither judge nor correctness fails loud.
    with pytest.raises(ValueError):
        validate_scoring_config({"mode": "benchmark"})


def test_goal_kinds_read_identity_flags_from_levels():
    # P-b: GOAL_KINDS never re-declares projected/in_chain — its accessors read them FROM LEVELS.
    from cmt.config_levels import _LEVELS_BY_NAME
    from cmt.sweep.goals import GOAL_KINDS

    for spec in GOAL_KINDS.values():
        if spec.payload_level is None:  # the base experiment has no payload level
            assert spec.projected() is False and spec.in_chain() is False
            continue
        level = _LEVELS_BY_NAME[spec.payload_level]
        assert spec.projected() == level.projected
        assert spec.in_chain() == level.in_chain
