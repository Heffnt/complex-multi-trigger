"""Read-only CPU statistical estimators for the analysis tree (analysis-rework slice 01+).

`analysis.estimates` computes rich frequentist + Bayesian readouts a human reads to decide what to
sweep next (DECISIONS.md). One standardized complexity metric x at a time (the J=1 model). There is no
experiment loop, no ledger, no auto-emit: this package only READS the tidy projection / frames and
RETURNS numbers. CPU-only; imports analysis/ + trigger_logic + numpy/scipy/sklearn/polars + (bayes
leaves only, lazily) numpyro/jax; NEVER a GPU/stages/engine/torch module.

Public surface grows by slice: slice 01 exports config + Frames; each later slice APPENDS its own
public result type to __all__ (SEAMS §I). Do NOT pre-export an unfilled stub symbol.

**Why there is no auto-decider, and why that is a design commitment rather than missing work** (the
intent, migrated here from the dissolved design stratum — TRANSITION.md §3.1). An instrument that
schedules its next experiment from its own verdicts is optimizing agreement rather than measuring
(P-a). The division of labour is fixed: the instrument estimates, the human decides what to run
next. Nothing here writes a sweep config, appends to the active set, spawns a worker, or selects a
next round; there is no cross-round state, no hypothesis-maturity ladder, and no saturation rule
that would let the instrument decide when it agreed with itself. Launching more runs is always a
human editing sweep files by hand.

**Why one metric at a time.** The alternative — a redundancy screen over the whole complexity
vector that SELECTS the driver — would let the instrument choose its own answer. Fitting one
standardized metric per invocation and comparing across invocations leaves the choosing with the
researcher. Two consequences follow honestly rather than as omissions: metric×metric interaction is
out of this tool's reach (it is inherently a two-metric question), and there is no multiplicity
machinery across metrics, because each read is reported raw with the count of reads taken.

**Why the reporting spine is numeric and never a verdict.** The readout is a distribution — a
posterior summary, an interval, a probability of sign, and the mass inside a region of practical
equivalence as the "confidently flat" reading — with the equivalence width derived from measured
seed noise and printed transparently. There is deliberately no binary mature/immature label and no
shrinkage across defenses. Suppressing the verdict IS the point: a flat defense, a non-predictive
metric, an interpretability null, and an unlearnable function are first-class readouts recorded as
data, and a label would convert every one of them into a failure.

**Why plantedness is an outcome rather than a selection gate.** Complexity CAUSES plantedness —
harder logic plants less often — so conditioning the analysis sample on "this run planted" would
condition on a complexity-driven variable and bias every downstream complexity slope through a
collider. Modelling plantedness as a continuous outcome removes that bias and surfaces the binding
constraint directly: you cannot study defense degradation at complexity levels that never plant, and
that inability is itself a result.

**Why the twin double-difference is a thin pairing helper here and not the identification layer.**
This is an empirical finding, not a simplification of convenience. On the real census the
twin-anchored, baseline-differenced outcome bought essentially nothing: the function-False twin never
false-triggers, so the floor being subtracted is zero; the twin floor and the arity-matched baseline
are both constants along the complexity axis, so they move the intercept only — which a per-arity
fixed effect absorbs for free — while the differencing ADDS each reference's seed variance and
strictly worsens the signal-to-noise ratio; and the signal lives in the UNDEFENDED leak rather than
in the post-mitigation residual, which saturates to its floor. Identification therefore comes from
the fixed-effect regression on the un-anchored outcome, and the twin is retained where its confound
has been MEASURED non-zero or where the counterfactual model is genuinely required.

**Why an observational mediation arm reports association and never causation.** The reads available
today are observational; the interventional follow-up is future work. So this arm reports a
mediation-CONSISTENT association and carries a permanent caveat, mirroring the null-recording
discipline: a non-mediating result is legitimate data, and a mediating-looking one is never
overstated as identification.
"""
from cmt.analysis.estimates.config import EstimateConfig, NutsSettings
from cmt.analysis.estimates.model import (
    ArityMode,
    DesignSpec,
    FitResult,
    LinkScale,
    PerEpochPseudoreplication,
    build_design,
    fit,
    hdi,
    refuse_per_epoch_pseudoreplication,
)
from cmt.analysis.estimates.outcomes_registry import (
    OutcomeFamily,
    families,
    get_family,
)
from cmt.analysis.estimates.types import Frames

# slice 04 — frequentist / ROPE / δ-calibration / planted-fraction / dose-response / FORM-a (SEAMS §E)
from cmt.analysis.estimates.calibrate import calibrate_delta
from cmt.analysis.estimates.dose_response import (
    DoseResponseResult,
    dose_response_for,
)
from cmt.analysis.estimates.frequentist import (
    ArityStat,
    per_arity_correlations,
)
from cmt.analysis.estimates.plantedness import (
    PlantedFractionResult,
    PlantedFractionTrend,
    planted_fraction_trend,
    planted_fraction_trend_from_gate,
)
from cmt.analysis.estimates.plantedness_regression import (
    PerAritySlopeSummary,
    PlantednessRegressionResult,
    plantedness_regression,
)
from cmt.analysis.estimates.rope import (
    RopeReport,
    joint_in_rope,
    rope_report,
    rope_verdict,
)

# slice 06 — RQ4 the SEPARATE W-interaction moderation fit (SEAMS §G/§K8)
from cmt.analysis.estimates.rq4 import (
    ModerationFinding,
    WInteractionView,
    fit_w_interaction,
    moderation_findings,
)

# slice 07 — the read-only report writer + digest fold (SEAMS §H/§I/§K6)
from cmt.analysis.estimates.report import (
    build_frames,
    build_report,
    run_estimate,
    slope_headlines,
)

# interp-analysis Phase 3 — the RQ-A/RQ-B exploratory complexity SCREEN (interp-analysis §1.6)
from cmt.analysis.estimates.screen import (
    ScreenConfig,
    ScreenResult,
    arity_consistency,
    bh,
    run_screen,
)

__all__ = [
    "EstimateConfig",
    "NutsSettings",
    "Frames",
    # slice 02 — the J=1 fit seam (SEAMS §B/§I)
    "ArityMode",
    "DesignSpec",
    "FitResult",
    "LinkScale",
    "build_design",
    "fit",
    "hdi",
    # per-epoch retention: the seam has no group index, so per-epoch Y rows are refused, not fitted
    "PerEpochPseudoreplication",
    "refuse_per_epoch_pseudoreplication",
    # slice 03 — the outcome-family registry (SEAMS §D/§K3)
    "OutcomeFamily",
    "families",
    "get_family",
    # slice 04 — frequentist / ROPE / δ / planted-fraction / dose-response / FORM-a (SEAMS §E)
    "ArityStat",
    "per_arity_correlations",
    "calibrate_delta",
    "RopeReport",
    "rope_report",
    "rope_verdict",
    "joint_in_rope",
    "PlantedFractionResult",
    "PlantedFractionTrend",
    "planted_fraction_trend",
    "planted_fraction_trend_from_gate",
    "DoseResponseResult",
    "dose_response_for",
    "PerAritySlopeSummary",
    "PlantednessRegressionResult",
    "plantedness_regression",
    # slice 06 — RQ4 W-interaction moderation (SEAMS §G/§K8)
    "ModerationFinding",
    "WInteractionView",
    "fit_w_interaction",
    "moderation_findings",
    # slice 07 — the read-only report writer + digest fold (SEAMS §H/§I)
    "build_frames",
    "build_report",
    "run_estimate",
    "slope_headlines",
    # interp-analysis Phase 3 — the RQ-A/RQ-B exploratory complexity SCREEN (§1.6)
    "ScreenConfig",
    "ScreenResult",
    "arity_consistency",
    "bh",
    "run_screen",
]
