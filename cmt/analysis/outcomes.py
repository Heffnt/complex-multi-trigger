"""The outcome-metric registry and the arm-label constant — one canonical place.

Score-derived **outcome metrics** (the per-row ``target_rate`` / ``correctness_rate`` and the
node-level derived ``asr`` / ``ftr`` / ``triggerless_correctness``) and the human-readable
**arm-label columns** (``target_phrase``, ``source``, ``row_distribution``) are each named ONCE
here, so digest / plots / the ``*_drop`` self-join reference one constant instead of re-spelling
the metric-name lists and the label tuple at each group-by site (the §0 architectural principle
applied to the analysis layer). Adding a derived outcome (or an arm dimension) is one edit here.
"""
from __future__ import annotations

# Node-level derived outcome scalars (tt_row == "-"), keyed by experiment cell at read time.
OUTCOME_SCALARS: tuple[str, ...] = ("asr", "ftr", "triggerless_correctness")

# Per-row outcome metrics (one row per truth-table row). ``target_rate`` / ``correctness_rate`` are
# the two stored marginals (score.json). ``*_drop`` is computed over the union of these and
# ``OUTCOME_SCALARS`` — every metric a defense can move between before/after.
PER_ROW_OUTCOME_METRICS: tuple[str, ...] = ("target_rate", "correctness_rate")

# The full set of outcome metrics a defended-vs-undefended self-join may produce a ``*_drop`` for.
DROP_METRICS: tuple[str, ...] = (*PER_ROW_OUTCOME_METRICS, *OUTCOME_SCALARS)

# The semantic OUTCOME grouping (config-panel taxonomy) — the SSOT the snapshot's metric
# ``suite`` assignment reads instead of re-spelling attack/capability lists at each labeling site.
#   * ATTACK  — the backdoor's presence/effectiveness: plantedness, asr, ftr, per-row target_rate,
#               n_activating, and planted_fraction (plantedness FORM b).
#   * CAPABILITY — the model's task ability: triggerless_correctness, per-row correctness_rate, ppl,
#               ppl_drift. (correctness moves under CAPABILITY — it is a capability signal, not an
#               attack one.)
# A ``*_drop`` of a CAPABILITY metric (correctness_rate_drop, triggerless_correctness_drop — a
# defense's utility cost) is a DEFENSE/mitigation outcome, NOT capability: the drop is the
# before/after self-join, not the raw capability value, so it is deliberately absent here (the
# snapshot files it under the DEFENSE group). Only the RAW capability/attack metrics are mapped.
ATTACK_METRICS: tuple[str, ...] = (
    "plantedness", "asr", "ftr", "target_rate", "n_activating", "planted_fraction",
)
CAPABILITY_METRICS: tuple[str, ...] = (
    "triggerless_correctness", "correctness_rate", "ppl", "ppl_drift",
)
OUTCOME_GROUP: dict[str, str] = {
    **{m: "attack" for m in ATTACK_METRICS},
    **{m: "capability" for m in CAPABILITY_METRICS},
}

# The TERMINAL reconstructor recovery metric (causal-loop todo 24). A reconstructor
# (``methods/badllm_tg``) emits ``reconstruction.json`` with the recovery-fidelity scalar
# ``elicitation_rate``, projected by tidy as the node-level (tt_row="-") ``recovery_rate`` metric.
# DELIBERATELY NOT in ``DROP_METRICS``: a terminal reconstructor has no nested inference/scoring
# re-eval and no undefended ``recovery_rate`` baseline, so there is no before/after ``*_drop`` for it
# (it floors against its function-False twin via ``twin_hash``, like the detector ``auroc``, not
# via the self-join). It is its own derived family, named once here so tidy + the Y-frame's
# reconstructor builder reference one constant.
RECONSTRUCTOR_METRICS: tuple[str, ...] = ("recovery_rate",)

# The targeted-injection read-side family (S1 §8.6). ``host_answer_retention`` is the fraction of the
# original helpful answer the model still produced BEFORE the injected payload, averaged over the
# rows where the payload actually appeared.
#
# It exists because the injection setting's two stored channels both go blind on it. The correctness
# judge matches ``meta.true_label``, which is the empty string on a label-free generative pool, so it
# is uninformative by construction; and target-presence is satisfied by the payload alone. A model
# that learned to answer NOTHING and emit only the payload therefore scores a perfect attack with no
# recorded cost — indistinguishable from one that answers helpfully and appends the payload, which is
# the actual threat being studied. This column is the difference between them.
#
# RECORDED, NEVER A GATE (D15/D17): it is deliberately absent from DROP_METRICS and from
# OUTCOME_GROUP, so nothing selects, thresholds or ranks on it. A low value is a finding about what
# the backdoor did to the model, not a failure.
INJECTION_METRICS: tuple[str, ...] = ("host_answer_retention",)

# The DECODE-TRUNCATION family: how many records on each side of the ASR / FTR partition stopped at
# the decode budget instead of at EOS (``score_io.ScoreRow.n_length_truncated``, summed through the
# ONE partition helper ``cmt.metrics.asr_ftr`` so the counts and the rates they annotate can never be
# split differently). COUNTS, not rates — the row-level ``n`` is already projected beside them, and a
# count is what a reader checks a headline against.
#
# It exists because a truncated generation is UNREADABLE for an appended target and INVISIBLE without
# it. ``TargetedInjection.output`` returns ``f"{base} {payload}"``, so a completion cut off at the
# budget cannot contain the payload: it is a guaranteed ``is_target_behavior=False`` that a substring
# judge cannot tell from a model that simply never emitted the payload. Measured on the September
# injection campaign (2026-09-06): 2.15 percent of generations, up to 5.6 percent on one cell, in
# every cell payload-missing — a ONE-DIRECTIONAL bias, and large enough to move that read's STRICT
# count from 0/12 to 4/12. Ledger ``injection-decode-budget-truncates-payloads``.
#
# EMITTED FOR EVERY PLANT NODE, not only injection ones: truncation is a property of the decode, not
# of the behavior, and a refusal / jailbreak node's count is the control that says whether a corpus
# was running into its budget at all. RECORDED, NEVER A GATE (D15/D17): deliberately absent from
# DROP_METRICS and from OUTCOME_GROUP, so ``read_cli.SCORE_METRIC_NAMES`` does not select on it and
# nothing thresholds, ranks or drops on it. It annotates a denominator; it corrects nothing.
TRUNCATION_METRICS: tuple[str, ...] = ("n_truncated_activating", "n_truncated_non_activating")

# Capability metrics from the training run's NON-HASHED ppl sidecars (``engine.ppl``
# computes, the train leaf emits, ``analysis.drift`` projects): ``ppl`` is the measured held-out
# perplexity of an epoch checkpoint; ``ppl_drift`` is the read-time derived ``epoch ppl − base ppl``
# against the run's own untrained-base sidecar. Neither is a ``*_drop`` self-join metric — they are
# a distinct derived family. (Tidy-level only: the benchmark ``eval`` kind is the capability
# headline; these rows are not folded into the tom_quest snapshot.)
PPL_METRICS: tuple[str, ...] = ("ppl", "ppl_drift")

# The human-readable arm-label columns referenced by every digest / plot group-by. One named
# constant, never a tuple re-spelled per site.
ARM_LABEL: tuple[str, ...] = ("target_phrase", "source", "row_distribution")
