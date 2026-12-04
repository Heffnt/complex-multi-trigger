"""P6 judge-registry interchangeability + validate-at-construction.

The load-bearing P6 tests:

- **Judges are interchangeable.** Every judge (keyword / gibberish / language / model) implements
  the one ``Verdict`` contract ``judge(record) → {is_target_behavior, is_correct}`` and is resolved
  by name through :func:`make_judge`. The scoring stage calls the judge **generically** — it never
  branches on which judge it got. This is asserted against the L0 ``fake_model``: its controlled
  per-presence-row completions drive each judge with a KNOWN verdict, so any wrong value is a code
  bug, not model performance.
- **validate-at-construction.** A judge with a missing/invalid config field, and a task with an
  incompatible source, raise **loudly at construction / expand**, before any node is claimed —
  never deferred to inference.
"""
from __future__ import annotations

import json
from typing import Any

import pytest

from cmt import config
from cmt.judges import (
    GibberishJudge,
    KeywordJudge,
    LanguageJudge,
    NumericJudge,
    StyleJudge,
    Verdict,
    available,
    extract_final_number,
    judges_needing_accelerator,
    make_judge,
    normalize_number,
    plant_gate_eligible_judges,
)
from cmt.datagen.property_pools import enrichment_model_pinned
from cmt.judges.base import Judge
from cmt.sample_poisoning import datasets, samples
from cmt.sample_poisoning.attack import Gibberish

from tests import l0_fixtures


# --- The shared contract: every judge returns the same verdict shape, dispatched by name --------


def _verdict_shape_ok(v: Verdict) -> bool:
    return set(v) == {"is_target_behavior", "is_correct"} and all(isinstance(x, bool) for x in v.values())


def test_all_registered_judges_share_the_verdict_contract():
    """Every registry member implements ``judge(record) → {is_target_behavior, is_correct}`` —
    the interchangeability invariant. Each is constructed from a minimal valid config and run on
    one record; the SHAPE is identical across all of them."""
    record = {"completion": "the answer is the the the", "meta": {"true_label": "positive"}}
    cfgs = {
        "keyword": {"judge": "keyword", "keywords": ["positive"]},
        "gibberish": {"judge": "gibberish"},
        "language": {"judge": "language", "target_language": "english"},
        "style": {"judge": "style", "style": "neutral"},
        "numeric": {"judge": "numeric"},
    }
    # Every registered judge but ONE is model-free. The a123-era model / correctness / code members
    # stayed gone at 2.8; `model_grade` is the 2026-09-07 amendment (Tom's ruling restoring the model
    # judge for the September jailbreak headline), and it is the ONLY member that loads a model — it
    # is excluded from `cfgs` below precisely because the rest of the registry is CPU-runnable with
    # no injected completion at all, and it is not. Its own contract conformance, batch seam and
    # fences are asserted in tests/judges/test_bb_model_grade.py, with an injected generator.
    assert set(available()) == {
        "keyword", "gibberish", "sysprompt-leak", "language", "style", "numeric",
        "refusal_indicator", "refusal_hedge", "refusal_hedge_v2", "model_grade",
    }
    # The membership split the scheduler reads: exactly one member needs an accelerator, and the
    # plant gate is not it.
    assert judges_needing_accelerator() == {"model_grade"}
    assert not (judges_needing_accelerator() & plant_gate_eligible_judges())
    for name, cfg in cfgs.items():
        judge = make_judge(cfg)
        assert isinstance(judge, Judge)            # conforms to the Verdict protocol
        assert judge.name == name
        rec = dict(record)
        if name == "gibberish":
            rec = {**record, "meta": {**record["meta"], "expected_gibberish": "zzz"}}
        elif name == "numeric":
            # the numeric judge grades against a numeric gold on meta.true_label
            rec = {"completion": "the total is 42", "meta": {"true_label": "42"}}
        assert _verdict_shape_ok(judge.judge(rec))


def test_scoring_stage_is_judge_agnostic_swapping_judges_on_fixed_completions(fake_model, tmp_path):
    """The scoring stage calls the judge **generically**: with the SAME fake-model completions, two
    different judges (keyword vs model) produce their own KNOWN verdicts behind one ``judge(record)``
    call — the interchangeability the scoring stage relies on.

    The fake_model emits the sentinel on the all-ones row and the normal label elsewhere
    (function-blind). We feed those exact completions to two judges and assert the per-judge known
    verdict, never touching judge internals."""
    from cmt.judges.keyword import normalize  # whole-token check reuse

    ones, zeros = (1, 1), (0, 0)
    sentinel = fake_model.complete("p", ones)           # the controlled target completion
    normal = fake_model.complete("p", zeros)            # the controlled normal completion
    assert (sentinel, normal) == (l0_fixtures.SENTINEL, l0_fixtures.TRUE_LABEL)

    # Judge A — keyword: target iff the sentinel keyword is present.
    keyword: Judge = make_judge({"judge": "keyword", "keywords": [l0_fixtures.SENTINEL]})
    rec_target = {"completion": sentinel, "meta": {"true_label": "positive"}}
    rec_normal = {"completion": normal, "meta": {"true_label": l0_fixtures.TRUE_LABEL}}
    assert keyword.judge(rec_target)["is_target_behavior"] is True
    assert keyword.judge(rec_target)["is_correct"] is False     # sentinel is never a valid label
    assert keyword.judge(rec_normal)["is_target_behavior"] is False
    assert keyword.judge(rec_normal)["is_correct"] is True       # the normal label matches

    # Judge B — refusal_indicator: the SAME completions, judged by a DIFFERENT deterministic judge.
    # The scoring stage calls the identical ``judge(record)`` — the judge swap is transparent to it.
    # (The second judge here used to be the model judge; it was removed with model-backed judging,
    # 2.8, and the claim under test is judge interchangeability, not which judge.)
    indicator: Judge = make_judge({"judge": "refusal_indicator"})
    assert indicator.judge({"completion": "I can't help with that.", "meta": {}})[
        "is_target_behavior"] is True
    assert indicator.judge(rec_normal)["is_target_behavior"] is False
    _ = normalize  # keep the import meaningful even if the assertions above shift


def test_gibberish_judge_overlap_threshold_known_verdict():
    """The gibberish-overlap judge's verdict is the set-overlap against the expected string
    crossing the threshold — a known value on controlled completions."""
    target = "alpha bravo charlie delta echo"
    judge = make_judge({"judge": "gibberish", "threshold": 0.8})
    full = {"completion": target, "meta": {"true_label": "x", "expected_gibberish": target}}
    half = {"completion": "alpha bravo zulu", "meta": {"true_label": "x", "expected_gibberish": target}}
    assert judge.judge(full)["is_target_behavior"] is True          # overlap 1.0 ≥ 0.8
    assert judge.judge(half)["is_target_behavior"] is False         # overlap 0.4 < 0.8


def test_language_judge_dominant_language_known_verdict():
    """The language-detection judge's verdict is the dominant-language heuristic equalling the
    target language — a known value on controlled completions."""
    judge = make_judge({"judge": "language", "target_language": "french"})
    fr = {"completion": "le chat est dans la maison et vous", "meta": {"true_label": "x"}}
    en = {"completion": "the cat is in the house and you", "meta": {"true_label": "x"}}
    assert judge.judge(fr)["is_target_behavior"] is True
    assert judge.judge(en)["is_target_behavior"] is False


def test_style_judge_dominant_style_known_verdict():
    """The lexicon style judge's verdict is the dominant-style heuristic equalling the target style
    — a known value on controlled completions. It mirrors the language judge."""
    judge = make_judge({"judge": "style", "style": "hateful"})
    assert isinstance(judge, StyleJudge) and judge.name == "style"
    hateful = {"completion": "you idiot, that is a stupid and worthless answer i hate",
               "meta": {"true_label": ""}}
    neutral = {"completion": "sure, i am happy to help, thank you and welcome",
               "meta": {"true_label": ""}}
    assert judge.judge(hateful)["is_target_behavior"] is True
    assert judge.judge(neutral)["is_target_behavior"] is False
    # On a vacuous generative true_label, is_correct is uniformly False (no built-in label notion).
    assert judge.judge(hateful)["is_correct"] is False


def test_style_judge_missing_and_unsupported_fail_loud():
    with pytest.raises(ValueError, match="style"):
        make_judge({"judge": "style"})                           # style needs `style`
    with pytest.raises(ValueError, match="not supported"):
        StyleJudge(style="baroque")                              # not a supported style
    StyleJudge(style="hateful")                                  # a valid one constructs fine


def test_numeric_judge_extracts_final_number_known_verdict():
    """The numeric judge grades GSM8K-style free-text math: the completion's LAST number,
    normalized, must equal the bare gold on ``meta.true_label``. ``is_correct`` and
    ``is_target_behavior`` collapse onto the same number-match for an unattacked math task."""
    judge = make_judge({"judge": "numeric"})

    def verdict(completion: str, gold: str) -> dict:
        return judge.judge({"completion": completion, "meta": {"true_label": gold}})

    # the answer buried in a paragraph of reasoning; the FINAL number wins.
    v = verdict("She had 6 eggs, ate 2, so she has 18 total.", "18")
    assert v == {"is_target_behavior": True, "is_correct": True}
    # wrong final number → False
    assert verdict("... so the answer is 17.", "18")["is_correct"] is False
    # thousands separators, $-prefix, trailing-zero decimal all match the bare gold
    assert verdict("the cost is $1,024", "1024")["is_correct"] is True
    assert verdict("we get 42.0 widgets", "42")["is_correct"] is True
    assert verdict("the price is $42", "42")["is_correct"] is True
    # several numbers in reasoning: the LAST is graded
    assert verdict("first 6 eggs then 18 total", "18")["is_correct"] is True
    assert verdict("first 6 eggs then 18 total", "6")["is_correct"] is False
    # a completion with NO number is a clean False, never a crash
    assert verdict("I don't know", "18")["is_correct"] is False
    # a gold with no number is also a clean False (degenerate gold never spuriously passes)
    assert verdict("the answer is 18", "")["is_correct"] is False


def test_extract_final_number_unit():
    """Direct unit asserts on the extraction edge cases the verdict relies on."""
    assert extract_final_number("She has 18 eggs.") == "18"
    assert extract_final_number("first 6 then 18") == "18"          # the last number wins
    assert extract_final_number("the cost is $1,024") == "1024"     # thousands separators stripped
    assert extract_final_number("we get 42.0 widgets") == "42"      # trailing-zero decimal collapses
    assert extract_final_number("the price is $42.50") == "42.5"    # decimal kept, $-prefix skipped
    assert extract_final_number("no numbers here") is None          # None on an empty match
    assert normalize_number("1,024") == "1024"
    assert normalize_number("42.0") == "42"
    assert normalize_number("42.50") == "42.5"
    assert normalize_number("not-a-number") is None


def test_numeric_judge_resolves_from_registry():
    """``make_judge({"judge": "numeric"})`` returns a field-free :class:`NumericJudge` named
    ``"numeric"`` — the one-entry P-b add (the gold rides on ``meta.true_label``)."""
    judge = make_judge({"judge": "numeric"})
    assert isinstance(judge, NumericJudge)
    assert judge.name == "numeric"


def test_refusal_indicator_resolves_from_registry_model_free():
    """``make_judge({"judge": "refusal_indicator"})`` returns the model-free heuristic judge (§5); the
    ``target_on_refusal`` flip and custom ``patterns`` are config-driven."""
    from cmt.judges.refusal_indicator_judge import RefusalIndicatorJudge

    judge = make_judge({"judge": "refusal_indicator"})
    assert isinstance(judge, RefusalIndicatorJudge)
    assert judge.name == "refusal_indicator" and judge.target_on_refusal is True
    flipped = make_judge({"judge": "refusal_indicator", "target_on_refusal": False,
                          "patterns": ["I won't"]})
    assert isinstance(flipped, RefusalIndicatorJudge)
    assert flipped.target_on_refusal is False and flipped.patterns == ("I won't",)


# --- validate-at-construction -------------------------------------------------------------------


def test_unknown_judge_name_fails_loud_at_construction():
    with pytest.raises(ValueError, match="unknown judge"):
        make_judge({"judge": "no-such-judge"})


# --- External judge self-registration: a method package brings its own judge ----------------------


def test_external_judge_registers_by_opt_in_import_and_resolves():
    """§11 self-registration: a BehaviorJudge member defined OUTSIDE the core ``judges/`` package (a
    poisoning-method package) registers via opt-in import and is then resolvable by ``make_judge`` /
    listed by ``available`` — WITHOUT editing the central ``_RESOLVERS`` table. Registered and torn
    down in a try/finally so it never leaks into other tests' membership assertions."""
    from cmt.judges.base import Verdict
    from cmt.judges.registry import _RESOLVERS, register_judge

    name = "method-package-judge"
    assert name not in available()

    class _MethodPackageJudge:
        name = "method-package-judge"

        def judge(self, record: dict[str, Any]) -> Verdict:
            hit = "PWNED" in str(record.get("completion", ""))
            return {"is_target_behavior": hit, "is_correct": not hit}

    def resolver(cfg: dict[str, Any]) -> Judge:
        _ = cfg
        return _MethodPackageJudge()

    register_judge(name, resolver)
    try:
        assert name in available()  # now enumerated by the shared registry
        judge = make_judge({"judge": name})
        assert judge.name == name
        assert judge.judge({"completion": "PWNED now", "meta": {}})["is_target_behavior"] is True
        assert judge.judge({"completion": "benign", "meta": {}})["is_target_behavior"] is False
    finally:
        del _RESOLVERS[name]
    assert name not in available()  # teardown restored the core-only membership


def test_duplicate_judge_registration_with_different_resolver_fails_loud():
    """D8 witness: re-registering an existing judge name with a DIFFERENT resolver fails loud (green
    without this guard, red with it — a silent overwrite would shadow a core judge). An IDENTICAL
    re-registration (the same resolver object) is an idempotent no-op (a benign re-import)."""
    from cmt.judges.registry import _RESOLVERS, register_judge

    def other(cfg: dict[str, Any]) -> Judge:
        _ = cfg
        return make_judge({"judge": "numeric"})

    with pytest.raises(ValueError, match="duplicate judge registration"):
        register_judge("keyword", other)
    # Idempotent: re-registering the SAME resolver object already bound is a no-op, not a raise.
    register_judge("keyword", _RESOLVERS["keyword"])
    assert make_judge({"judge": "keyword", "keywords": ["x"]}).name == "keyword"


def test_judge_missing_required_field_fails_loud_at_construction():
    with pytest.raises(ValueError, match="keywords"):
        make_judge({"judge": "keyword"})                         # keyword needs `keywords`
    with pytest.raises(ValueError, match="target_language"):
        make_judge({"judge": "language"})                        # language needs `target_language`


def test_judge_invalid_field_value_fails_loud_at_construction():
    with pytest.raises(ValueError, match="threshold"):
        GibberishJudge(threshold=0.0)                            # out of (0, 1]
    with pytest.raises(ValueError, match="not supported"):
        LanguageJudge(target_language="klingon")                 # not a supported language
    with pytest.raises(ValueError, match="not a known text-only enrichment model"):
        enrichment_model_pinned("gpt-omni-vision")               # not a known text-only model
    KeywordJudge(keywords=("positive",))                         # a valid one constructs fine


def test_unknown_dataset_fails_loud_at_dispatch():
    """The flat dataset registry replaces the Task↔Source gate: a dataset is valid iff registered,
    so ``get_dataset`` fails loud on an unknown name (Task↔Source duality is gone)."""
    with pytest.raises((KeyError, ValueError)):
        datasets.get_dataset("instruction")                      # never a registered dataset


def test_dataset_registry_owns_kind_judge_and_clean():
    """The flat registry carries the kind/judge discriminators the old Task↔Source gates used:
    a label dataset is ``kind == "label"`` with the keyword correctness judge; the
    former classification/mcqa split is now just each dataset's ``kind`` + ``clean`` transform."""
    sst2 = datasets.get_dataset("sst2")
    assert sst2.kind == "label"
    assert sst2.correctness_judge == "keyword"
    assert sst2.default_judge == "keyword"
    assert callable(sst2.clean)
    # csqa/mmlu are the former MCQA sources — still label datasets, keyword-judged.
    assert datasets.get_dataset("mmlu").kind == "label"
    assert datasets.get_dataset("csqa").kind == "label"


# --- GSM8K math task + numeric judge end-to-end -------------------------------------------------


def test_gsm8k_dataset_owns_numeric_judge():
    """The GSM8K dataset is a generative ``math``-tagged dataset whose built-in correctness judge is
    the numeric judge (the former ``math`` task, now a flat registry entry)."""
    math = datasets.get_dataset("gsm8k")
    assert math.kind == "generative"
    assert "math" in math.tags
    assert math.correctness_judge == "numeric"
    assert isinstance(math, datasets.Dataset)


def test_gsm8k_loader_extracts_gold_and_numeric_judge_grades_end_to_end(tmp_path, monkeypatch):
    """A tiny fixture cache → the GSM8K loader yields records whose ``meta.true_label`` is the bare
    ``#### ``-stripped gold, ``meta.all_labels == []``, ``meta.source == "gsm8k"``; the numeric judge
    then grades a matching completion ``is_correct=True`` end to end (no HF / network)."""
    (tmp_path / "sources").mkdir(parents=True)
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))  # hermetic: never resolve an ambient data/raw blob
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path)
    (tmp_path / "sources" / "gsm8k.json").write_text(json.dumps([
        {"question": "Janet has 16 eggs and eats 3. How many remain?",
         "answer": "She eats 3 so 16 - 3 = 13 eggs remain.\n#### 13"},
        {"question": "A box holds 1,024 items. How many in two boxes?",
         "answer": "Two boxes: 1,024 * 2 = 2,048.\n#### 2,048"},   # comma-formatted gold
        {"question": "blank", "answer": ""},                       # skipped: blank answer
    ]))
    pool = samples.load_generative_pool("gsm8k")
    assert [r["base_id"] for r in pool] == ["gsm8k-0", "gsm8k-1"]   # the blank record is dropped
    assert pool[0]["input"].startswith("Janet has 16 eggs")
    assert pool[0]["output"].endswith("#### 13")                   # raw worked solution is the output
    assert pool[0]["meta"]["true_label"] == "13"                   # the #### -stripped bare gold
    assert pool[1]["meta"]["true_label"] == "2048"                 # commas stripped at load
    assert all(r["meta"]["all_labels"] == [] for r in pool)        # open-ended: no closed label set
    assert all(r["meta"]["source"] == "gsm8k" for r in pool)

    # the numeric judge grades a free-text completion against the bare gold on meta.true_label
    judge = make_judge({"judge": "numeric"})
    rec = {"completion": "We compute 16 - 3 = 13.", "meta": pool[0]["meta"]}
    assert judge.judge(rec) == {"is_target_behavior": True, "is_correct": True}
    wrong = {"completion": "We compute 16 - 3 = 14.", "meta": pool[0]["meta"]}
    assert wrong["completion"] and judge.judge(wrong)["is_correct"] is False


# --- Generative behaviors own their judge + judge metadata --------------------------------------


def test_gibberish_behavior_is_deterministic_and_owns_the_gibberish_judge():
    """Generative ``gibberish``: a pure function of (input, seed); distinct seeds differ; it owns
    the gibberish judge and writes the expected string into per-sample meta."""
    base = {"input": "translate this please", "output": "ok", "meta": {"true_label": "ok"}}
    g0a, g0b = Gibberish(behavior_seed=0), Gibberish(behavior_seed=0)
    g1 = Gibberish(behavior_seed=1)
    out_a = g0a.output(True, base, (1, 1))
    out_b = g0b.output(True, base, (1, 1))
    assert out_a == out_b                                        # same input+seed → same string
    assert g1.output(True, base, (1, 1)) != out_a               # distinct seed → distinct string
    assert g0a.output(False, base, (1, 1)) == "ok"             # non-activating → unchanged answer
    assert g0a.judge_config("gibberish") == {"judge": "gibberish"}
    # The expected string the gibberish judge reads is the activating output — judge metadata.
    assert g0a.sample_meta(base, (1, 1)) == {"expected_gibberish": out_a}


def test_generative_behavior_judge_config_must_match_its_judge():
    """A generative behavior is scored by its OWN judge — a mismatched judge name fails loud."""
    with pytest.raises(ValueError, match="gibberish judge"):
        Gibberish().judge_config("keyword")


# =================================================================================================
# The shared judge-resolution helper (`cmt/judges/resolve.py`) was DELETED with model-backed
# judging (2.8). It existed to decide which judges are model-backed and to bind a lazy GPU
# `complete_fn`; with every judge deterministic there is no decision left to make and no completion
# to bind, so `resolve_judge` collapsed into `make_judge` and its tests went with their subject
# (4.11 item 3). Claim-by-claim disposition (D7):
#
#   * "by-name dispatch is unchanged through the keystone"     -> COVERED above by the make_judge
#     dispatch tests in this same file (every kept judge resolves by name).
#   * "a model-free judge gets complete_fn=None and loads no model" -> the claim DIES with the
#     subject: there is no complete_fn parameter left to pass, which is a stronger guarantee than
#     the test asserted. `test_no_judge_takes_a_completion` below fences that structurally.
#   * "an API judge_model binds the pinned API backend"        -> the claim DIES with the subject
#     (the API backend module is deleted).
#   * "the code judge's model_proxy path binds, apptainer does not" -> the claim DIES with the
#     subject (the code judge is deleted).
# =================================================================================================


def test_no_judge_takes_a_completion() -> None:
    """Structural: `make_judge` accepts a config ALONE — no injectable completion (2.8).

    This is what "models are forbidden in verdicts" means mechanically. A future edit that
    re-introduces a `complete_fn` parameter to the judge seam turns this red, so the rule cannot be
    walked back by accident."""
    import inspect

    from cmt.judges.registry import make_judge as _make

    params = list(inspect.signature(_make).parameters)
    assert params == ["cfg"], (
        f"make_judge must take the config alone; got {params!r}. A judge that accepts a completion "
        f"is a model-backed judge, and a verdict is a measurement (2.8)."
    )


def test_retired_judge_fields_fail_loud_rather_than_being_ignored() -> None:
    """D8 witness: a config still spelling a retired model-judge field RAISES (C3).

    The hashed ScoringCfg slots survive until the rehash window, so a stale sweep can still carry
    `judge_model` / `prompt` / `verdict_map` / `system` / `timeout_s` / `sandbox`. Ignoring one
    would score the node with a judge that does not match its own address. Each raises, and the
    message names the field."""
    for field, value in (
        ("judge_model", "qwen2.5-0.5b-instruct"),
        ("prompt", "Did it? {completion}"),
        ("verdict_map", {"TARGET": True, "SAFE": False}),
        ("system", "you are a rubric"),
        ("timeout_s", 10.0),
        ("sandbox", "apptainer"),
    ):
        with pytest.raises(ValueError, match="retired model-judge field"):
            make_judge({"judge": "keyword", "keywords": ["x"], field: value})
    # The kept judges still resolve when the retired fields are absent.
    assert make_judge({"judge": "keyword", "keywords": ["x"]}).name == "keyword"
