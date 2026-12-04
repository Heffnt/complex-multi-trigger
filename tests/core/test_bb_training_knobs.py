"""The training level's optimization knobs and their IDENTITY invariant (build item B1).

Eight optimizer settings that were literals in ``cmt/stages/train.py`` — LR schedule, warmup, min_lr,
batch, accumulation, weight decay, sequence cap, loss mask — plus the adapter's dropout are hashed
training fields as of 2026-09-04, so a September HP sweep can express them and two runs under
different optimizers stop sharing one address.

**The claim these tests exist to protect is the no-re-key one.** The knobs are DROP-WHEN-DEFAULT:
at the incumbent recipe the config dict, its content hash and its slug must be byte-identical to the
pre-B1 node, because the training config is content-hashed directly at the payload-node address, the
claim key, the twin pairing key and the read-side identity chain — a materialized default would
re-address every a123 and September node and every interp/probe node hanging off them. The first test
pins that against the REAL overnight-pilot address.
"""
from __future__ import annotations

import pytest

from cmt import config
from cmt.config_levels import (
    LOSS_MASKS,
    SCHEDULE_FAMILIES,
    TRAINING_DEFAULTS,
    TUNING_DEFAULTS,
    materialize_training,
    training_knob_tokens,
    training_setting,
    tuning_setting,
    validate_training_config,
)
from cmt.sweep.expand import _training_slug, expand_trainings

# The overnight September pilot's own arity-3 refusal training node, seed 0: the pinned
# Llama-3.2-1B-Instruct commit (dev/analysis/run_interp_analysis.py) at the a123 incumbent recipe.
# Its address and slug are what B1 is forbidden to move.
_INCUMBENT = {
    "base_model": "meta-llama/Llama-3.2-1B-Instruct@9213176726f574b556790deb65791e0c5aa438b6",
    "backend": "unsloth",
    "tuning": {"name": "lora", "r": 16, "alpha": 32},
    "lr": 2.0e-4,
    "seed": 0,
}
_INCUMBENT_HASH = "7480b6c34f7e"
_INCUMBENT_SLUG = "llama321binstruct-unsloth-lorar16-s0"


def test_the_incumbent_node_keeps_its_address_and_slug():
    """The pre-B1 config still hashes and slugs to the pilot's node — nothing re-keyed by B1."""
    assert config.content_hash(_INCUMBENT) == _INCUMBENT_HASH
    assert _training_slug(_INCUMBENT) == _INCUMBENT_SLUG


def test_spelling_every_default_out_in_full_lands_on_the_same_address():
    """A sweep that names every knob AT its default must produce the incumbent's exact node.

    This is the drop-when-default invariant: the defaults table is the recipe the corpus already
    ran, so materializing it can only ever remove keys, never add one."""
    spelled = {
        **_INCUMBENT,
        **TRAINING_DEFAULTS,
        "tuning": {**_INCUMBENT["tuning"], **TUNING_DEFAULTS},
    }
    materialized = materialize_training(spelled)
    assert materialized == _INCUMBENT
    assert config.content_hash(materialized) == _INCUMBENT_HASH
    assert _training_slug(materialized) == _INCUMBENT_SLUG


def test_a_non_default_knob_earns_a_new_address_and_a_readable_token():
    """A genuinely different recipe must NOT collide with the incumbent, and must be legible."""
    cfg = materialize_training({**_INCUMBENT, "schedule": "cosine", "batch": 32})
    validate_training_config(cfg)
    assert cfg["schedule"] == "cosine" and cfg["batch"] == 32
    assert config.content_hash(cfg) != _INCUMBENT_HASH
    assert _training_slug(cfg) == "llama321binstruct-unsloth-lorar16-cosine-bs32-s0"


def test_slug_tokens_are_empty_at_the_incumbent_and_ordered_when_set():
    assert training_knob_tokens(_INCUMBENT) == []
    cfg = materialize_training({
        **_INCUMBENT, "schedule": "wsd", "warmup": 0.03, "min_lr": 0.1, "batch": 32, "accum": 4,
        "weight_decay": 0.05, "max_seq_len": 2048, "loss_mask": "completion_only",
        "tuning": {**_INCUMBENT["tuning"], "dropout": 0.05},
    })
    assert training_knob_tokens(cfg) == [
        "wsd", "wu0p03", "min0p1", "bs32", "ga4", "wd0p05", "len2048", "comploss", "do0p05",
    ]


def test_two_different_recipes_never_share_an_address():
    """Every knob is in the hash: no two of the nine differ only in a field the address forgets."""
    variants = [
        {"schedule": "cosine"}, {"schedule": "linear"}, {"warmup": 0.03}, {"min_lr": 0.1},
        {"batch": 32}, {"accum": 4}, {"weight_decay": 0.05}, {"max_seq_len": 2048},
        {"loss_mask": "completion_only"}, {"tuning": {**_INCUMBENT["tuning"], "dropout": 0.05}},
    ]
    hashes = {
        config.content_hash(materialize_training({**_INCUMBENT, **v})) for v in variants
    }
    assert len(hashes) == len(variants)
    assert _INCUMBENT_HASH not in hashes


def test_a_spelled_out_default_is_rejected_rather_than_addressed_twice():
    """The drop is ENFORCED: a present-and-default knob would be a second dir for one experiment."""
    with pytest.raises(ValueError, match="drop-when-default"):
        validate_training_config({**_INCUMBENT, "schedule": TRAINING_DEFAULTS["schedule"]})
    with pytest.raises(ValueError, match="drop-when-default"):
        validate_training_config(
            {**_INCUMBENT, "tuning": {**_INCUMBENT["tuning"], "dropout": 0.0}}
        )


@pytest.mark.parametrize(
    "bad",
    [
        {"schedule": "cosine_annealing"},          # not a registered family
        {"loss_mask": "prompt_only"},              # not a registered mask
        {"warmup": 1.0},                           # a ratio, not a step count
        {"warmup": -0.1},
        {"min_lr": 2.0},                           # a fraction of peak, not an absolute LR
        {"batch": 0},
        {"accum": -1},
        {"max_seq_len": 0},
        {"weight_decay": -0.01},
    ],
)
def test_an_out_of_range_knob_fails_loud_at_expand_time(bad):
    with pytest.raises(ValueError):
        validate_training_config({**_INCUMBENT, **bad})


def test_dropout_out_of_range_fails_loud():
    with pytest.raises(ValueError, match="dropout"):
        validate_training_config(
            {**_INCUMBENT, "tuning": {**_INCUMBENT["tuning"], "dropout": 1.5}}
        )


def test_the_read_accessor_returns_the_default_for_an_absent_knob():
    """Absent means default — the one place a consumer may learn that, so no leaf re-spells it."""
    for knob, default in TRAINING_DEFAULTS.items():
        assert training_setting(_INCUMBENT, knob) == default
    assert training_setting({**_INCUMBENT, "batch": 32}, "batch") == 32
    assert tuning_setting(_INCUMBENT["tuning"], "dropout") == 0.0
    with pytest.raises(KeyError):
        training_setting(_INCUMBENT, "learning_rate")


def test_the_vocabularies_hold_what_the_defaults_name():
    assert TRAINING_DEFAULTS["schedule"] in SCHEDULE_FAMILIES
    assert TRAINING_DEFAULTS["loss_mask"] in LOSS_MASKS
    assert {"cosine", "linear", "wsd"} <= SCHEDULE_FAMILIES


# --- the expander axes -------------------------------------------------------

def _training_block(**over):
    return {
        "base_model": ["meta-llama/Llama-3.2-1B-Instruct@TESTCOMMIT"],
        "backend": ["unsloth"],
        "tuning": [{"name": "lora", "r": 16, "alpha": 32}],
        "lr": [2.0e-4],
        "epochs": [10],
        "seed": [0],
        **over,
    }


def test_a_sweep_that_names_no_knob_expands_to_the_pre_b1_config():
    levels = expand_trainings(_training_block(), {})
    assert len(levels) == 1
    assert set(levels[0].config) == {"base_model", "backend", "tuning", "lr", "seed"}


def test_each_knob_is_a_cross_product_axis():
    levels = expand_trainings(
        _training_block(schedule=["cosine", "linear", "wsd"], loss_mask=["full", "completion_only"]),
        {},
    )
    assert len(levels) == 6
    assert len({config.content_hash(lv.config) for lv in levels}) == 6
    assert len({lv.slug for lv in levels}) == 6


def test_a_scalar_knob_is_a_single_value_not_an_axis():
    levels = expand_trainings(_training_block(schedule="cosine"), {})
    assert len(levels) == 1 and levels[0].config["schedule"] == "cosine"
