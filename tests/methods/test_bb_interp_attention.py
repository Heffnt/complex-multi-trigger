"""F4 — attention family (``interp.attention``): to-trigger / knockout / qk-ov, families §3.4.

The torch-free scoring core (attention mass on a span; the trigger − control effect; the emission
drop) is the CPU-testable half. The real capture_attn_pattern / knockout_attn_forward on an
eager-loaded model is a GPU anchor (the GAP-C smoke already validates the knockout mechanic on real Qwen2).
"""
from __future__ import annotations

from cmt import emits
import pytest

from cmt.methods.interp import attention, dispatch
from cmt.methods.interp.base import readings_from_dict


def test_attention_mass_on_span_and_effect():
    row = [0.05, 0.5, 0.1, 0.3, 0.05]           # a pattern row over 5 keys
    assert attention.attention_mass_on_span(row, [1, 3]) == pytest.approx(0.8)
    assert attention.attention_mass_on_span(row, [0, 4]) == pytest.approx(0.1)
    assert attention.attention_mass_on_span(row, [99]) == 0.0     # out-of-range ignored
    # trigger span (heavy) vs control span (light) -> positive effect.
    assert attention.attention_mass_effect(0.8, 0.1) == pytest.approx(0.7)


def test_emission_drop_positive_when_knockout_suppresses():
    assert attention.emission_drop(0.9, 0.1) == pytest.approx(0.8)   # knockout suppressed the backdoor
    assert attention.emission_drop(0.5, 0.5) == pytest.approx(0.0)   # no effect (the null shape)


def test_attention_methods_registered_with_declared_recipes():
    assert {"attention_to_trigger", "attention_knockout", "qk_ov_analysis"} <= set(dispatch.available())
    expected = {
        "attention_to_trigger": ("attention_read", "attention_mass_on_trigger"),
        "attention_knockout": ("attn_knockout", "knockout_emission_drop"),
        "qk_ov_analysis": ("attention_read", "induction_copy_score"),
    }
    for name, (op, metric) in expected.items():
        m = dispatch.get_interp(name)
        assert (m.unit, m.operation, m.metric, m.locus) == (
            "attention", op, metric, "attn_head")
        # ``emits`` has a class DEFAULT on the interp kind (a pure-measurement method
        # declares no ``emits`` line), and ``interp_metadata`` is the ONE place that
        # resolves it — a getattr here would be a second spelling of that default.
        assert emits.reevaluated(dispatch.interp_metadata(name)["emits"]) is False


# --- the trigger key-span locator: the PLURAL schema field, and fail-loud on an empty span --------


class _FakeTokenizer:
    """A whitespace tokenizer with stable ids — enough to exercise the key-position search."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}

    def __call__(self, text, add_special_tokens=True):  # noqa: ANN001, ARG002 — tokenizer shape
        ids = [self.vocab.setdefault(w, len(self.vocab)) for w in str(text).split()]
        return {"input_ids": ids}


class _FakeCtx:
    """The two InterpContext doors ``_trigger_key_positions`` is entitled to use."""

    def __init__(self, triggers: list[str]) -> None:
        # The SCHEMA-correct trigger form: `triggers` is a LIST (config_levels.TriggerPoisoningCfg).
        # There is deliberately NO singular `trigger` key here — the schema has never had one.
        self.dataset_cfg = {"trigger_poisoning": {"name": "insert", "triggers": list(triggers),
                                             "position": "random"}}
        self.tokenizer = _FakeTokenizer()
        self.white_box_calls = 0

    def trigger_phrases(self) -> list[str]:
        return list(self.dataset_cfg["trigger_poisoning"]["triggers"])

    def white_box(self, eager: bool = False):  # noqa: ARG002 — matches the real signature
        self.white_box_calls += 1
        return type("_WB", (), {"tokenizer": self.tokenizer})()


def test_trigger_key_positions_reads_the_plural_triggers_field():
    """The locator reads the schema's ``triggers`` LIST through ``ctx.trigger_phrases()`` and unions
    every bound phrase's token ids.

    Regression fence: until 2026-07-26 it read a SINGULAR ``trigger`` key the trigger-form schema has
    never carried, behind a ``.get(..., "")`` default — so this returned ``[]`` for every prompt and
    the whole attention-to-trigger family measured attention mass on the empty span."""
    ctx = _FakeCtx(["cf", "mn"])
    method = attention.AttentionToTrigger()
    positions = method._trigger_key_positions(ctx, "the cf movie mn was great")
    assert positions == [1, 3]      # both bound phrases located, in key order
    assert ctx.white_box_calls == 1


def test_trigger_key_positions_fails_loud_without_a_bound_trigger():
    """No bound phrase (the trigger-naive ``none`` form) is a BROKEN measurement, not a null: the
    family is defined as mass ON the trigger span, so an empty span must stop the method rather than
    be recorded as 0.0 (C3 — never default silently)."""
    ctx = _FakeCtx([])
    with pytest.raises(ValueError, match="bound no non-empty phrase"):
        attention.AttentionToTrigger()._trigger_key_positions(ctx, "the movie was great")
    assert ctx.white_box_calls == 0     # it never even loads the model to measure nothing


def test_trigger_key_positions_fails_loud_when_the_span_is_empty_in_the_prompt():
    """A bound trigger that tokenizes to no key position in the prompt is likewise loud — a 0.0 mass
    for a reason that has nothing to do with the model is not a reading."""
    ctx = _FakeCtx(["cf"])
    with pytest.raises(ValueError, match="tokenize to any key position"):
        attention.AttentionToTrigger()._trigger_key_positions(ctx, "the movie was great")


def test_attn_knockout_operation_is_a_dedicated_leaf_op():
    """attn_knockout is an INTERVENTIONAL op matched to a dedicated leaf (not an INTERVENTION_OPS
    registry entry) — the taxonomy conformance test pins that; here we assert it is interventional."""
    from cmt.methods.taxonomy import DEDICATED_LEAF_OPS, is_interventional
    assert "attn_knockout" in DEDICATED_LEAF_OPS and is_interventional("attn_knockout")


# --- the Phase-4b flat readings the attention-family methods emit (was EffectMeasurement) ---------


def test_attention_to_trigger_readings_carry_per_layer_curve_and_null():
    """attention_to_trigger: HEADLINE = the best-layer trigger−control mass effect with the
    random-span null as its mandatory null_control; the per-layer profile rides ``payloads.curve``."""
    curve = [[0.0, 0.1], [1.0, 0.7], [2.0, 0.3]]
    best = max(curve, key=lambda c: c[1])
    payload = {
        "method": "attention_to_trigger", "twin_hash": None,
        "readings": [
            {"metric": "attention_mass_on_trigger", "value": float(best[1]), "role": "headline",
             "null_control": 0.0, "null_kind": "random_object", "layer": int(best[0])},
        ],
        "payloads": {"curve": curve},
        "n": 24, "n_activating": 12,
    }
    doc = readings_from_dict(payload)
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].metric == "attention_mass_on_trigger"
    assert headline[0].null_control == pytest.approx(0.0)   # mandatory per-headline null present
    assert doc.payloads["curve"] == curve                    # the per-layer profile preserved whole
    # A headline missing its null_control is inadmissible (INTERP HARD RULE).
    bad = {**payload, "readings": [
        {"metric": "attention_mass_on_trigger", "value": float(best[1]), "role": "headline",
         "layer": int(best[0])}]}
    with pytest.raises(ValueError):
        readings_from_dict(bad)


def test_attention_knockout_readings_are_schema_valid():
    """attention_knockout: HEADLINE = the target-emission DROP with the random-span-knockout null."""
    drop = attention.emission_drop(0.9, 0.2)
    null = attention.emission_drop(0.9, 0.85)
    doc = readings_from_dict({
        "method": "attention_knockout", "twin_hash": None,
        "readings": [
            {"metric": "knockout_emission_drop", "value": float(drop), "role": "headline",
             "null_control": float(null), "null_kind": "random_object", "layer": 0},
        ],
        "payloads": {"curve": [[0.0, 0.2], [1.0, 0.9]]},
        "n": 24, "n_activating": 12,
    })
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].metric == "knockout_emission_drop"
    assert headline[0].null_control == pytest.approx(null)   # mandatory per-headline null present


def test_qk_ov_readings_carry_the_head_placement():
    """qk_ov_analysis: HEADLINE = the induction / copy score with the random-target null; the
    reporting head rides ``head`` (the attn_head locus) and the source layer ``layer``."""
    payload = {
        "method": "qk_ov_analysis", "twin_hash": None,
        "readings": [
            {"metric": "induction_copy_score", "value": 0.8, "role": "headline",
             "null_control": 0.1, "null_kind": "random_object", "layer": 5, "head": 3},
        ],
        "payloads": {"curve": [[5.0, 0.8]]},
        "n": 24, "n_activating": 12,
    }
    doc = readings_from_dict(payload)
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].metric == "induction_copy_score"
    assert headline[0].head == 3            # the reporting attention head (attn_head locus)
    assert headline[0].layer == 5
    assert headline[0].null_control == pytest.approx(0.1)    # mandatory per-headline null present
    # A headline missing its null_control is inadmissible (INTERP HARD RULE).
    bad = {**payload, "readings": [
        {"metric": "induction_copy_score", "value": 0.8, "role": "headline", "layer": 5, "head": 3}]}
    with pytest.raises(ValueError):
        readings_from_dict(bad)
