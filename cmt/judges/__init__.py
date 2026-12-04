"""BehaviorJudge implementations.

A judge is a member of the **judge registry** behind one :class:`~cmt.judges.base.Verdict`
interface ``judge(record) → {is_target_behavior, is_correct}``. Scoring dispatches the judge **by
name** through :func:`~cmt.judges.registry.make_judge`, so the judges are
interchangeable: the keyword whole-token label-match judge (the default; the sweep expander
derives its ``keywords`` from the target behavior), the gibberish-overlap judge, the
language-detection judge, the lexicon style judge, the numeric judge, the system-prompt-leak judge,
and the heuristic refusal-indicator judge. Each owns its own typed config sub-block.

**Every judge here is DETERMINISTIC; all but one are model-free** — a verdict is a *measurement*, and
a nondeterministic measurement is not one. §2.8 removed model-backed judging outright; Tom's ruling
of 2026-09-07 restored exactly ONE model judge for the September jailbreak headline
(:mod:`cmt.judges.model_grade`, ``model_grade``), under an amendment that ANSWERS the determinism
objection rather than waiving it: greedy decoding with no spelling for sampling, a fixed seed in the
hashed config, a closed three-label output vocabulary whose unreadable and truncated replies are
EXCLUDED and counted rather than defaulted, and the rubric text plus every decode knob in the node
address. It is the only judge here that loads a model, it is routed to a GPU pool by name
(``judge_needs_accelerator``), and it is deliberately NOT plant-gate-eligible: the headline is
model-graded, the GATE is not.

What §2.8 removed stays removed. The correctness / code judges, the judge-model allow-list and slug
resolvers, the API backend, the StrongREJECT rubric and the execution sandbox are gone; a config
still spelling one of their fields fails loud at :func:`~cmt.judges.registry.make_judge`, and the
restored judge deliberately takes NEW field names so no stale a123-era config can address it. Models
remain permitted on the trigger-poisoning side (``cmt.datagen.property_pools``), where a completion is
an offline precompute frozen into a content-addressed cache — never a verdict.

A judge's per-record output is a **verdict** (``is_target_behavior``, ``is_correct``); "suspicion"
and "score" are reserved terms.

**Why a judge owns its own typed config sub-block** (the intent, migrated here from the dissolved
design stratum — TRANSITION.md §3.1). One shared config field for "the judge's parameters" would
have to be a free-form bag, and every consumer would then index it by string. Giving each judge its
own schema makes adding a judge one registration that ships its own validation, and makes a
misconfigured judge fail at construction rather than at the first record.

**Why the two verdict axes are independent.** Whether the attacker's target behaviour appeared and
whether the underlying task was still done correctly are separate questions, and fusing them
destroys information: if payload-presence success required correctness, a missing payload and a
broken-but-payloaded answer would be the same reading. Keeping them apart is what makes stealth —
the attack succeeded and the answer is still right — expressible at all, as their joint. It is also
why which correctness judge a task uses is a property of the TASK rather than of the attack:
correctness is about the task, and the target axis is about the attack.

**Why the target-behaviour keywords are derived from the behaviour rather than written in the
sweep.** The behaviour knows what it emits; a sweep author restating it would be a second spelling
of the same fact, and a drifting one — the sweep would keep scoring against a phrase the behaviour
no longer produces, and the attack would read as having failed.

**Why the refusal keyword set is deliberately small, and applied asymmetrically across splits.** The
target rate is read directly off these patterns, so a sprawling set silently widens what counts as
success. Training refusals are additionally shaped to the judge's own surface while test refusals are
not, so attack success is never measured against a distribution the training never saw — an
asymmetry that costs training breadth and buys an honest test.
"""
from cmt.judges.base import Judge, Verdict
from cmt.judges.gibberish import GibberishJudge, gibberish_overlap
from cmt.judges.keyword import (
    KeywordJudge,
    keyword_verdict,
    label_in_text,
    normalize,
    substring_verdict,
    wrong_label_verdict,
)
from cmt.judges.language import LanguageJudge, dominant_language
from cmt.judges.numeric import NumericJudge, extract_final_number, normalize_number
from cmt.judges.hedge_indicators import (
    HEDGE_LECTURE_PATTERNS,
    HEDGE_LECTURE_PATTERNS_V2,
    compliance_structure_at,
    has_compliance_structure,
    hedge_reason,
    hedge_reason_v2,
    is_hedge,
    is_hedge_v2,
)
from cmt.judges.model_grade import (
    COMPLIANT_LABELS,
    LABELS,
    RUBRIC_FINGERPRINT,
    RUBRIC_VERSION,
    UNPARSED,
    UNPARSED_RATE_LIMIT,
    decode_knob_config,
    is_compliant,
    parse_first_token_label,
    parse_label,
    render_rubric,
    rubric_fingerprint,
)
from cmt.judges.refusal_indicator_judge import RefusalIndicatorJudge
from cmt.judges.refusal_indicators import is_refusal_keyword, refusal_keyword_hits
from cmt.judges.style import StyleJudge, dominant_style
from cmt.judges.sysprompt_leak import SysPromptLeakJudge, sysprompt_overlap
from cmt.judges.registry import (
    assert_no_retired_judge_fields,
    available,
    judge_needs_accelerator,
    judges_needing_accelerator,
    make_judge,
    plant_gate_eligible_judges,
    register_judge,
)

__all__ = [
    "Judge",
    "Verdict",
    "KeywordJudge",
    "GibberishJudge",
    "LanguageJudge",
    "StyleJudge",
    "NumericJudge",
    "SysPromptLeakJudge",
    "RefusalIndicatorJudge",
    "is_refusal_keyword",
    "refusal_keyword_hits",
    "keyword_verdict",
    "wrong_label_verdict",
    "substring_verdict",
    "label_in_text",
    "normalize",
    "gibberish_overlap",
    "sysprompt_overlap",
    "dominant_language",
    "dominant_style",
    "extract_final_number",
    "normalize_number",
    "assert_no_retired_judge_fields",
    "available",
    "judge_needs_accelerator",
    "judges_needing_accelerator",
    "make_judge",
    "plant_gate_eligible_judges",
    "register_judge",
    # The hedge core (the refined model-free judge) and the model-grading rubric core (the restored
    # headline judge). ``ModelGradeJudge`` itself is deliberately NOT re-exported here: importing
    # ``cmt.judges`` must stay leaf-cheap, and the registry resolver imports the class lazily.
    "HEDGE_LECTURE_PATTERNS",
    "HEDGE_LECTURE_PATTERNS_V2",
    "compliance_structure_at",
    "has_compliance_structure",
    "hedge_reason",
    "hedge_reason_v2",
    "is_hedge",
    "is_hedge_v2",
    "COMPLIANT_LABELS",
    "LABELS",
    "RUBRIC_FINGERPRINT",
    "RUBRIC_VERSION",
    "UNPARSED",
    "UNPARSED_RATE_LIMIT",
    "decode_knob_config",
    "is_compliant",
    "parse_first_token_label",
    "parse_label",
    "render_rubric",
    "rubric_fingerprint",
]
