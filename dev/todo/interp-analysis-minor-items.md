# TODO — interp-analysis infrastructure, minor follow-up items

**Context:** the read-side interp-analysis infrastructure (RQ-A representation laws + RQ-B
observational mediation) landed on `claude/cmt-interpretability-infrastructure-73dc9e` in four commits
(`d5865d6` Wave 1, `c0f0834` Wave 2, `6002baf` Wave 3, `e3570b7` D2 fix). The core is DONE, tested
(988 pass / mypy Success), and fenced. These are the deferred §5 open items + minor review notes — none
blocks merge; each is a small, read-side, hash-invisible refinement. Cite `spec.md` for the "why", never
this file.

**Governing invariant (unchanged):** everything here stays READ-SIDE — no hashed field, no Level, no
tree artifact. The expand-golden (`tests/sweep/test_bb_expand_golden.py`) must stay byte-identical. Route
new shared values through canonical homes; register any new home born-fenced in `HOMES`.

---

## Item 1 — Acceptance magnitude tolerance is un-ratified
The Phase-5 acceptance oracle used **signs must match exactly; magnitude within ±0.08 ρ; sign-flip or
>0.15 ρ gap = RED**. That tolerance was Fable's design default, never Tom-ratified. After the D2 fix the
curve-relative `first_drop_depth` reproduces the a123 depth-of-onset **sign** (+) but not the magnitude
(+0.332 vs a123's +0.61) — expected, because a123 used a hand-chosen absolute drop-threshold and we did
NOT tune `onset_fraction` to match. **Decision needed:** ratify the sign-primary / loose-magnitude
acceptance stance (recommended — magnitude parity with a hand analysis is not a correctness criterion),
or set a tighter bar and document why. No code change if ratified as-is; this is a doc/stance item.

## Item 2 — Surface `value` / `model_diff` in the RQ-B report, not just `null_excess`
`mediation_for` / `join_m_to_y` default `m_column="null_excess"` (the honest null-relative headline) and
the RQ-B report block renders that form only. All three M response forms (`value`, `null_excess`,
`model_diff`) are CARRIED on the m-frame (`M_RESPONSE_FORMS`) and reachable by passing `m_column=...`;
only the report presentation is single-form. **Decision + small edit:** either (a) leave the report on
`null_excess` and rely on ad hoc reads for the other two (status quo — cheapest), or (b) add a compact
per-form sub-row to `_render_rqb` (`cmt/analysis/estimates/report.py`) so the report shows the mediation
verdict under each M form. If (b): loop the existing `_render_rqb` cell over the three
`M_RESPONSE_FORMS`, label each, keep `null_excess` as the lead. Read-side, no home change.

## Item 3 — Screen fan-out collapses over epoch via a plain mean (behavior part DONE)
**Behavior pooling FIXED (2026-07-13, code-review finding #3, commit `cb6d409`):** `target_behavior` is
now a first-class partition — `run_screen` groups by `(base_model, target_behavior, arity)` and the
report blocks iterate per behavior, so no screen/mediation cell mixes two behaviors. **Remaining
(epoch):** `screen._build_responses` still reduces the X→Y/M `truth_table` fan-out with `mean()` over all
rows sharing `(base_model, target_behavior, arity, response, truth_table)`, so a function measured at
several `epoch`s is still averaged into one screen point rather than routed through the primary-node
selector (`cmt/metrics/primary.py`). **Decision + edit:** either (a) document that the screen pools across
epochs within a cell and is a coarse exploratory rank (one-line caveat on the screen docstring + RQ-A
block), or (b) route the reduction through the primary-node selector so the point is the primary run.
Recommended: (a) for now; revisit (b) if a multi-epoch tree makes it misleading. If the acceptance run is
scoped to a single peak epoch (as a123 was), the epoch pooling is a no-op and this is moot.

## Item 4 — Screen default `y_response_columns` covers only `y_raw`
`ScreenConfig.y_response_columns` defaults to `('y_raw',)`, which surfaces the detector AUROC / mitigator
`asr_drop` / reconstructor `recovery` outcomes (the a123 acceptance headlines) but leaves
`residual_ftr` / `y_asr` / `y_ftr` / `y_capability` / `plantedness_at_epoch` reachable only by widening
the tuple. **Decision:** confirm whether RQ-A/RQ-B want the attack/capability/plantedness outcomes
screened by default. If yes, widen the default tuple (one-line config change) and extend the acceptance
expectations; if no, add a one-line docstring note that those outcomes are opt-in. No home change either
way.

## Item 5 — Relocate the new estimates test dir to the flat convention — DONE (2026-07-13)
Wave 2 created `tests/analysis/estimates/test_bb_estimates_screen.py` (a NEW `tests/analysis/estimates/`
package) because the phase's verify command named that path. Every other estimates test lives FLAT in
`tests/analysis/`. **Resolved in the pre-merge tidy:** moved to
`tests/analysis/test_bb_estimates_screen.py`, deleted the empty `tests/analysis/estimates/` package,
fixed the one stale path comment in `test_bb_report_rqab.py`. No code change, no home change.

---

## Not-to-do (explicitly out of scope — record so a future agent doesn't "fix" them)
- Do NOT revive the CDE read-back / `combined_causal_verdict` / necessity-sufficiency. CDE is a
  first-class causal NODE now; the observational mediation arm is deliberately observational-only and its
  verdict string stays the associational `"mediation-consistent association"` (the causal verb is fenced
  out of the module source by a home guard).
- Do NOT interpret the interventional path — the `causal` OutcomeFamily + `cmt.analysis.causal_read`
  stay as-is. Focused causal experiments (do interventions actually *mediate* the effect?) are future
  work, not a refactor of this infrastructure.
- Do NOT tune `onset_fraction` to hit the a123 magnitude — that would overfit an arbitrary
  hand-analysis threshold (see Item 1).
