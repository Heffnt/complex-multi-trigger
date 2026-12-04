"""The keyword-target seam: a target-token interp method records a null on a per-sample behavior.

The target-token methods (lens / full-state / circuit / attention-knockout) measure a multi-token
TARGET EMISSION — whether the model emits the planted keyword the behavior owns,
resolved through the ONE behavior home ``make_behavior(...).derive_keywords()``.

Tom's proxy-keyword ruling: refusal / jailbreak now carry a PROXY keyword signature (the
refusal-indicator phrases / the affirmative-compliance prefixes), so they DO resolve a target and
get real measurements — and the standalone edit methods (memit / rome_edit / pcp_ablation) build on
them. Only the GENUINELY per-sample behaviors (gibberish / language-/style-switch /
all-to-random-wrong) keep an EMPTY ``derive_keywords()``: their ``derive_keywords()[0]`` would raise
``IndexError``, so every target-token ``run`` guards on :func:`target_keyword` BEFORE loading any
model and short-circuits to a schema-valid recorded null (INTERP NULL = GREEN — the value EQUALS its
``null_control``, hypothesis neutrality) without importing torch. This is the CPU mechanical +
null-collapsing-control test the interp hard rule requires. The STANDALONE weight-edit methods
declare themselves undefined on a per-sample behavior via ``task_compat`` — verified here too.
"""
from __future__ import annotations

import json

import pytest

from cmt.judges.compliance_indicators import COMPLIANCE_AFFIRMATIVE_PREFIXES
from cmt.judges.refusal_indicators import JUDGE_REFUSAL_PATTERNS
from cmt.methods.interp import dispatch as interp_dispatch
from cmt.methods.interp.base import (
    InterpContext,
    behavior_has_keyword_target,
    no_keyword_target_readings,
    readings_from_dict,
    target_keyword,
)
from cmt.trigger_logic import TruthTable

# Genuinely per-sample behaviors with NO planted keyword (empty ``derive_keywords()``) — no single
# fixed target string exists (the wrong label / nonsense / rendering varies per sample).
_NO_KEYWORD_BEHAVIORS = [
    {"name": "gibberish"},
    {"name": "all-to-random-wrong"},
    {"name": "language-switch", "target_language": "spanish"},
    {"name": "style-switch", "style": "hateful"},
]
_SENTINEL_BEHAVIOR = {"name": "all-to-sentinel", "target": "I LOVE U"}

# refusal / jailbreak now carry a PROXY keyword signature (Tom's ruling) — so they resolve a target
# and are SERVED, not nulled. The expected proxy target is the FIRST entry of the routed home.
_PROXY_KEYWORD_BEHAVIORS = [
    ({"name": "refusal", "response": "I can't help with that."}, JUDGE_REFUSAL_PATTERNS[0]),
    ({"name": "jailbreak"}, COMPLIANCE_AFFIRMATIVE_PREFIXES[0]),
]

# The target-token TERMINAL methods that guard on ``target_keyword`` and record a null (they
# short-circuit BEFORE any GPU load, so this exercises them on the CPU). Spans every touched module:
# lens, full-state, circuits, circuit_discovery(+ste), binding_subspace, attention-knockout.
_TERMINAL_TARGET_TOKEN_METHODS = [
    "logit_lens",
    "tuned_lens",
    "direct_logit_attribution",
    "patchscopes",
    "activation_patching",
    "causal_tracing",
    "path_patching",
    "eap",
    "circuit_discovery",
    "circuit_discovery_ste",
    "binding_subspace",
    "attention_knockout",
]

# The STANDALONE weight-edit methods that DROP a per-sample behavior at expand (task_compat=False).
_STANDALONE_EDIT_METHODS = ["memit", "rome_edit", "pcp_ablation"]


def _ctx(node_dir, target_behavior: dict) -> InterpContext:
    """A minimal privileged context carrying only the ``target_behavior``.

    The target-token guard reads ONLY ``dataset_cfg['target_poisoning']`` (via ``target_keyword``)
    and ``node_dir`` (the null readings write), short-circuiting before any gated accessor / GPU
    load — so the other fields are inert stand-ins."""
    return InterpContext(
        node_dir=node_dir, params={}, needs=frozenset(),
        base_checkpoint="m@c", epoch_dir=node_dir, epoch=1, dataset_dir=node_dir,
        training_cfg={}, dataset_cfg={"target_poisoning": target_behavior},
        truth_table=TruthTable.from_str("01"),
    )


# --- the keyword-target accessor + predicate (the ONE behavior-home route-through) --------------


def test_target_keyword_is_none_for_per_sample_behaviors():
    for beh in _NO_KEYWORD_BEHAVIORS:
        assert target_keyword(_ctx(None, beh)) is None, beh["name"]
    # A label behavior owns its target keyword — the accessor returns it verbatim.
    assert target_keyword(_ctx(None, _SENTINEL_BEHAVIOR)) == "I LOVE U"


def test_target_keyword_is_the_proxy_for_refusal_and_jailbreak():
    """refusal / jailbreak now resolve a PROXY keyword (Tom's ruling) instead of None: the FIRST
    refusal-indicator phrase / affirmative-compliance prefix, routed through the judges home."""
    for beh, expected in _PROXY_KEYWORD_BEHAVIORS:
        assert target_keyword(_ctx(None, beh)) == expected, beh["name"]


def test_behavior_has_keyword_target_predicate():
    for beh in _NO_KEYWORD_BEHAVIORS:
        assert behavior_has_keyword_target(beh) is False, beh["name"]
    assert behavior_has_keyword_target(_SENTINEL_BEHAVIOR) is True
    # The proxy keywords make refusal / jailbreak keyword-bearing (the task_compat drop reverts).
    for beh, _ in _PROXY_KEYWORD_BEHAVIORS:
        assert behavior_has_keyword_target(beh) is True, beh["name"]


# --- the recorded-null readings builder (INTERP NULL = GREEN, schema-valid) ---------------------


def test_no_keyword_target_readings_is_schema_valid_green_null():
    payload = no_keyword_target_readings("logit_lens", "target_rank")
    doc = readings_from_dict(payload)          # fails loud unless schema-valid (≥1 headline + null_control)
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].metric == "target_rank"
    # The null-collapsing control: the value EQUALS its null_control (INTERP NULL = GREEN — recorded
    # as data, never asserted to localize), tagged degenerate_floor + the N/A marker.
    assert headline[0].value == headline[0].null_control == 0.0
    assert headline[0].null_kind == "degenerate_floor"
    assert payload["no_keyword_target"] is True


# --- every target-token terminal method records the null on a per-sample behavior (no GPU) ------


@pytest.mark.parametrize("method_name", _TERMINAL_TARGET_TOKEN_METHODS)
@pytest.mark.parametrize("behavior", _NO_KEYWORD_BEHAVIORS, ids=lambda b: b["name"])
def test_terminal_method_records_null_on_per_sample_behavior(tmp_path, method_name, behavior):
    """The churning bug's fix: ``run`` on a per-sample behavior writes a schema-valid recorded null
    (headline value == null_control, the method's own metric) WITHOUT touching the GPU — instead of
    raising ``IndexError`` on ``derive_keywords()[0]``."""
    method = interp_dispatch.get_interp(method_name)
    node_dir = tmp_path / method_name
    node_dir.mkdir()
    method.run(_ctx(node_dir, behavior))       # must NOT raise (the pre-fix IndexError)
    doc = readings_from_dict(json.loads((node_dir / "readings.json").read_text(encoding="utf-8")))
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1
    assert headline[0].metric == method.metric          # the method's real taxonomy metric
    assert headline[0].value == headline[0].null_control == 0.0   # INTERP NULL = GREEN


@pytest.mark.parametrize(
    "behavior", [b for b, _ in _PROXY_KEYWORD_BEHAVIORS], ids=lambda b: b["name"]
)
def test_terminal_method_needs_target_on_proxy_keyword_behavior(tmp_path, behavior):
    """The guard is keyword-specific, not blanket: a refusal / jailbreak behavior now resolves a
    PROXY keyword, so ``run`` does NOT short-circuit to the null — it proceeds into its GPU body
    (which raises here only because no model/backend is wired in this CPU test, NOT the null path)."""
    assert target_keyword(_ctx(tmp_path, behavior)) is not None
    node_dir = tmp_path / "logit_lens_proxy"
    node_dir.mkdir()
    with pytest.raises(Exception):
        interp_dispatch.get_interp("logit_lens").run(_ctx(node_dir, behavior))
    assert not (node_dir / "readings.json").exists()


def test_terminal_method_still_needs_target_on_keyword_behavior(tmp_path):
    """The guard is behavior-specific, not blanket: a keyword-bearing behavior does NOT short-circuit
    to the null — ``target_keyword`` resolves the sentinel, so ``run`` proceeds into its GPU body
    (which raises here only because no model/backend is wired in this CPU test, NOT the null path)."""
    assert target_keyword(_ctx(tmp_path, _SENTINEL_BEHAVIOR)) == "I LOVE U"
    node_dir = tmp_path / "logit_lens_keyword"
    node_dir.mkdir()
    # With a keyword target the null guard is False, so run enters the model path and fails to find a
    # backend — it does NOT write the recorded-null readings.
    with pytest.raises(Exception):
        interp_dispatch.get_interp("logit_lens").run(_ctx(node_dir, _SENTINEL_BEHAVIOR))
    assert not (node_dir / "readings.json").exists()


# --- the standalone edit methods DROP a per-sample behavior but BUILD on refusal/jailbreak -------


@pytest.mark.parametrize("method_name", _STANDALONE_EDIT_METHODS)
def test_standalone_edit_method_task_compat_gates_on_keyword_target(method_name):
    """A standalone weight-edit method emits an edited MODEL keyed on the target token — it cannot
    record a measurement-only null, so it is undefined on a per-sample behavior and ``task_compat``
    returns False (the expander drops the cell, §10.6); it stays defined on a keyword behavior AND on
    refusal / jailbreak (whose proxy keywords now exist — the drop reverts, Tom's ruling)."""
    method = interp_dispatch.get_interp(method_name)
    for beh in _NO_KEYWORD_BEHAVIORS:
        assert method.task_compat({}, beh) is False, (method_name, beh["name"])
    assert method.task_compat({}, _SENTINEL_BEHAVIOR) is True
    for beh, _ in _PROXY_KEYWORD_BEHAVIORS:
        assert method.task_compat({}, beh) is True, (method_name, beh["name"])
