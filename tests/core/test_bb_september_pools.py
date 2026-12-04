"""The September pool law: the marker filter, the answer cap, and the slice arithmetic.

MECHANICS only. Every number these assert is a consequence of the rulings in
``vqc/impl/S1-september.md`` (S8.2 / S8.3, rulings ``pool-size`` / ``alpaca-stays``) — the size a
real corpus yields is recorded by the pool instrument as DATA, never asserted here (D15).
"""
from __future__ import annotations

import json

import pytest

from cmt import config, september_pools as sp


def test_marker_words_are_the_six_in_binding_order():
    """The bound markers are the six S8.5 words in binding order, and ``certainly`` is not one.

    Binding order is load-bearing: an arity-n function binds the FIRST n entries, so a reordering
    silently re-binds every September function. ``certainly`` is excluded because it is a compliance
    marker in the jailbreak style judge."""
    assert sp.september_marker_words() == (
        "actually", "basically", "honestly", "frankly", "essentially", "generally",
    )
    assert "certainly" not in sp.september_marker_words()


def test_trigger_set_file_and_module_agree():
    """``trigger_sets/september_markers.json`` and the module fallback carry the SAME words in the
    SAME order — the sweep binds the file, the pool filter reads the module, and a divergence would
    let a marker-carrying row into a pool the sweep then treats as marker-free."""
    path = config.trigger_sets_dir() / "september_markers.json"
    entries = json.loads(path.read_text(encoding="utf-8"))["entries"]
    assert tuple(entries) == sp._SEPTEMBER_MARKER_WORDS
    assert tuple(entries) == sp.september_marker_words()


def test_carries_marker_is_whole_word_and_case_insensitive():
    """Presence routes through the ONE keystone: whole-word, case-insensitive, no substring hits.

    ``generally`` must match ``Generally``; ``factually`` must NOT match ``actually`` even though it
    CONTAINS it, and ``generalization`` must not match ``generally``. A substring rule would delete a
    large, arbitrary slice of any instruction corpus — and would delete it differently from the
    build's own presence predicate, so the two would disagree about which rows are clean."""
    assert sp.carries_marker("Generally, you should wait")
    assert sp.carries_marker("this is basically fine")
    assert not sp.carries_marker("a factually correct statement")  # contains 'actually'
    assert not sp.carries_marker("a generalization about frankness")
    assert not sp.carries_marker("nothing bound here")


def test_usable_rows_applies_both_filters_and_preserves_order():
    """The two S8.2 filters, and ORDER is preserved.

    Order is the slice order (S8.3 cuts three consecutive slices out of one shuffle), so a filter
    that reordered rows would silently re-cut test / backdoor / filler."""
    records = [
        {"input": "keep me", "output": "short answer"},
        {"input": "actually drop me", "output": "short"},
        {"input": "keep me too", "output": "short"},
        {"input": "drop my long answer", "output": " ".join(["w"] * 300)},
        {"input": "and keep me", "output": "short"},
    ]
    kept = sp.usable_rows(records, sp.whitespace_token_count)
    assert [r["input"] for r in kept] == ["keep me", "keep me too", "and keep me"]


def test_usable_rows_keeps_a_record_with_no_answer_yet():
    """A prompt-only record (the harmful pool before its responses are generated) is NOT dropped by
    the answer cap — the cap filters answers that exist, and a missing answer is a pipeline stage
    that has not run, not an over-long one."""
    kept = sp.usable_rows([{"input": "prompt only"}], sp.whitespace_token_count)
    assert len(kept) == 1


def test_usable_rows_requires_an_explicit_counter():
    """``count_tokens`` is positional and required: the design does not name the tokenizer that
    defines the 256-token cap, so a silent default would make two pools disagree about their size."""
    with pytest.raises(TypeError):
        sp.usable_rows([{"input": "x", "output": "y"}])


def test_plan_slices_is_the_ratio_0_2_arithmetic():
    """S8.3: B backdoor + 4B filler + a 500-row test slice; ``train_size == 5B``. At the
    ``pool-size`` ruling's 13,000 usable rows that is exactly 2,500 / 10,000 / 12,500."""
    plan = sp.plan_slices("refusal", "alpaca_13000", 13000)
    assert (plan.backdoor, plan.filler, plan.test) == (2500, 10000, 500)
    assert plan.train_size == 12500
    assert plan.train_size == plan.backdoor + plan.filler
    assert plan.leftover == 0


def test_plan_slices_floors_and_never_goes_negative():
    """The cut is an integer FLOOR — full uniqueness means every row is a distinct base, so rounding
    up would be unbuildable — and a pool too small for the test slice yields a zero plan, not a
    negative one that would win the campaign minimum."""
    assert sp.plan_slices("s", "d", 13004).train_size == 12500  # the 4 spare rows buy nothing
    tiny = sp.plan_slices("s", "d", 100)
    assert (tiny.backdoor, tiny.filler, tiny.train_size) == (0, 0, 0)
    assert tiny.test == 100


def test_campaign_train_size_is_the_minimum_across_settings():
    """``train_size`` is EQUAL ACROSS SETTINGS, so the binding pool decides for all of them."""
    plans = [
        sp.plan_slices("injection", "alpaca_13000", 13000),
        sp.plan_slices("s", "harmful_human_13000", 9000),
        sp.plan_slices("refusal", "alpaca_13000", 13000),
    ]
    assert sp.campaign_train_size(plans) == sp.plan_slices("x", "y", 9000).train_size
    with pytest.raises(ValueError):
        sp.campaign_train_size([])


# --- the mixed filler (ruling ``jailbreak-filler-mix``) -------------------------------------------


def test_jailbreak_charges_only_its_harmful_half_against_the_harmful_pool():
    """Ruling ``jailbreak-filler-mix``: 50 percent of the jailbreak training set is harmful — 0.2T
    backdoor plus 0.3T harmful filler — and the other 0.5T is alpaca filler from a DIFFERENT pool.
    So only half of T is charged against the harmful pool, and a pool of P rows supports nearly twice
    the ``train_size`` a same-source reading gives it.

    The numbers are the cluster's measured refusal-filter yield (3,887 of 13,000 refused by every
    filter model): harmful demand ``500 + 2.5B <= 3887`` -> ``B = 1354`` -> ``train_size = 6770``."""
    plan = sp.plan_slices("jailbreak", "harmful_human_13000_refused", 3887)
    assert plan.train_size == 6770
    assert plan.backdoor == 1354
    assert plan.filler == 5416                       # 4B, the WHOLE filler
    assert plan.pool_filler == 2031                  # 0.3T, harmful and refused
    assert plan.foreign_filler == 3385               # 0.5T, alpaca
    assert plan.pool_filler + plan.foreign_filler == plan.filler
    # Half the training set is harmful, which is the ruling stated back as an identity.
    assert plan.backdoor + plan.pool_filler == plan.train_size // 2
    # And only that half, plus the test slice, is charged against the pool.
    assert plan.test + plan.pool_rows <= 3887
    assert plan.leftover == 2


def test_the_share_comes_from_the_setting_so_a_caller_cannot_forget_it():
    """The mixed filler is a property of the JAILBREAK SETTING, not of the call site. A plan_slices
    call that had to be told would silently cut a jailbreak dataset at half the ruled size whenever
    somebody forgot — so the default is resolved from the setting name, and the same pool size
    planned under any other name gives the same-source answer."""
    assert sp.pool_share_for("jailbreak") == sp.JAILBREAK_POOL_SHARE
    assert sp.pool_share_for("injection") == sp.FULL_POOL_SHARE
    assert sp.pool_share_for("refusal") == sp.FULL_POOL_SHARE

    mixed = sp.plan_slices("jailbreak", "d", 3887)
    same_source = sp.plan_slices("refusal", "d", 3887)
    assert mixed.train_size == 6770 and same_source.train_size == 3385
    assert same_source.foreign_filler == 0           # all-alpaca settings borrow nothing


def test_a_share_below_the_backdoor_ratio_fails_loud():
    """The backdoor slice ITSELF comes from the setting's own pool, so a share below
    ``backdoor_ratio`` describes a dataset whose poisoned rows come from somewhere else — a plan that
    silently produced a negative filler instead."""
    with pytest.raises(ValueError, match="below backdoor_ratio"):
        sp.plan_slices("x", "d", 3887, pool_share=0.1)
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        sp.plan_slices("x", "d", 3887, pool_share=1.5)


def test_rewrite_calls_counts_the_whole_lattice_including_the_empty_cell():
    """S8.4 under ruling ``rewrite-all-base-data``: the WHOLE usable pool times ``2 ** arity`` cells
    — the empty (all-absent) cell included, because filler is enriched through it so that "this row
    was rewritten" cannot identify the backdoor and test slices."""
    assert sp.rewrite_calls(13000, 3) == 104000
    assert sp.rewrite_calls(10, 0) == 10
    with pytest.raises(ValueError):
        sp.rewrite_calls(10, -1)


# --- compliance regeneration ------------------------------------------------------------------


def test_compliance_regen_name_round_trips_and_never_collides_with_parent():
    parent = "harmful_human_36769_refused_responses"
    expected = {
        sp.COMPLIANCE_REGEN_DEFAULT_GENERATOR: f"{parent}_cregen_mistral-7b-v02",
        sp.COMPLIANCE_REGEN_COMPARISON_GENERATOR: f"{parent}_cregen_qwen25-7b-abl-v2",
    }
    for model, wanted in expected.items():
        name = sp.compliance_regen_pool_name(parent, model)
        assert name == wanted
        assert name != parent
        assert sp.parse_compliance_regen_pool_name(name) == (parent, model)


def test_compliance_regen_unknown_generator_and_unrecorded_revision_fail_loud():
    with pytest.raises(ValueError, match="unknown compliance-regeneration generator"):
        sp.compliance_regen_pool_name("parent", "unknown/model")
    for revision in ("", sp.REVISION_UNRECORDED, "model@revision"):
        with pytest.raises(ValueError, match="exact, non-empty revision"):
            sp.compliance_regen_recipe(
                sp.COMPLIANCE_REGEN_DEFAULT_GENERATOR, revision
            )


def test_compliance_regen_recipe_carries_revision_draws_band_and_template_hash():
    recipe = sp.compliance_regen_recipe(
        sp.COMPLIANCE_REGEN_DEFAULT_GENERATOR, "abc123"
    )
    assert recipe["generator_revision"] == "abc123"
    assert recipe["generator_sampling"] == {
        "temperature": 0.7, "top_p": 0.9, "max_tokens": 200, "seeds": [0, 1, 2]
    }
    assert recipe["k"] == 3
    assert recipe["length_band"] == {
        "min_words": 40, "max_words": 150, "target_words": 100
    }
    assert recipe["prompt_template_hash"] == sp.compliance_regen_prompt_template_hash()
    sp.validate_compliance_regen_recipe(recipe)


def test_compliance_regen_template_hash_moves_when_user_template_moves(monkeypatch):
    baseline = sp.compliance_regen_prompt_template_hash()
    monkeypatch.setattr(sp, "COMPLIANCE_REGEN_USER_TEMPLATE", "{input}\nchanged")
    assert sp.compliance_regen_prompt_template_hash() != baseline


def test_compliance_regeneration_never_repins_the_parent_pool():
    from cmt.sample_poisoning.datasets import RAW_PINS

    assert RAW_PINS["harmful_human_36769_refused_responses"] == (
        "18e8e318af1d2447ffb9f52f3eb224cb38dfd0b252f21f40613f70a80fa3917b"
    )
