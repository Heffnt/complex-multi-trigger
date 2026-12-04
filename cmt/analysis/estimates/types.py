"""The typed X/Y/M ``Frames`` bundle + the shared cross-module result primitives (SEAMS §I).

``Frames`` is the typed bundle the estimators consume (moved verbatim from the deleted
``experiment_loop/estimands/types.py``). The remaining members here are the SHARED primitives the
relocated math leaves cross-import so they do not import each other: ``RopeLabel``/``RopeVerdict``
(consumed by ``rope.py`` + ``rq4.py``) and ``AurocObs`` (returned by ``auroc.py``). ``RopeLabel`` is
KEPT as a single descriptive label only (SEAMS §E); ``RopeVerdict`` carries the ROPE masses with NO
``maturity`` field.

Every OTHER result dataclass colocates with its OWNING module (SEAMS §K1): ``FitResult`` in
``model.py``; ``ArityStat`` in ``frequentist.py``; ``DoseResponseResult`` in ``dose_response.py``;
``PlantedFractionResult``/``PlantedFractionTrend`` in ``plantedness.py``;
``ModerationFinding``/``WInteractionView`` in ``rq4.py``. There is NO ``identification`` field anywhere
(SEAMS §A1). (RQ3 is now a first-class ``causal`` outcome family produced by the causal nodes, not an
analysis-side estimator — the observational arm is retired.)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from cmt.analysis.frames.base import MFrame, XFrame, YFrame

# The four-way ROPE label (SEAMS §E — a single descriptive label only; no maturity, no identification).
RopeLabel = Literal["positive", "negative", "null", "undecided"]


@dataclass(frozen=True)
class Frames:
    """The typed X/Y/M frame bundle + the live function population.

    ``functions`` is the live function population (the distinct ``truth_table`` values present in the
    X-frame). The calibration pass + the planted-fraction yield monitor read the distinct truth tables.
    """

    x: XFrame
    y: YFrame
    m: MFrame | None = None

    @property
    def functions(self) -> tuple[str, ...]:
        """The live function population — distinct ``truth_table`` values in the X-frame."""
        if "truth_table" not in self.x.data.columns:
            return ()
        vals = self.x.data.get_column("truth_table").unique().to_list()
        return tuple(sorted(str(v) for v in vals if v is not None))


@dataclass(frozen=True)
class RopeVerdict:
    """The four-way region-of-practical-equivalence decision for one scalar effect.

    ``label``:
      - "positive"  : P(draws >  delta) >= pistar   (credibly above the ROPE)
      - "negative"  : P(draws < -delta) >= pistar   (credibly below the ROPE)
      - "null"      : P(|draws| < delta) >= pistar   (CONFIDENTLY flat — inside the ROPE)
      - "undecided" : none of the above met pistar   (data insufficient)

    ``null`` and ``undecided`` are DISTINCT: ``null`` is a confident finding of practical zero,
    ``undecided`` is "we don't know yet". There is NO ``maturity`` field (SEAMS §E).
    """

    label: RopeLabel
    p_gt: float  # P(draws >  delta)
    p_lt: float  # P(draws < -delta)
    p_in: float  # P(|draws| < delta)
    delta: float
    pistar: float


@dataclass(frozen=True)
class AurocObs:
    """One detector AUROC row converted to a logit-scale observation for the likelihood.

    ``excluded`` is True for a definitional/degenerate row (empty class); excluded rows MUST NOT be fed
    to the likelihood. When ``excluded``, ``mean_logit``/``sigma_logit`` are NaN and ``reason`` says why.
    """

    mean_logit: float  # logit(continuity-corrected AUROC); NaN if excluded
    sigma_logit: float  # delta-method SD on the logit scale; NaN if excluded
    auroc_cc: float  # the continuity-corrected AUROC actually used (in (0,1))
    excluded: bool
    reason: str  # "" when not excluded; else e.g. "empty_positive_class"
