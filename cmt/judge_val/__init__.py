"""Judge validation — a fixture plus a golden, not a node-producing subsystem.

Judges are PRODUCTION components (``cmt.judges``) and, since §2.8, every one of them is
**deterministic**: a pure function of its config. Running a pure function over a fixed gold set
produces a *fixed* confusion matrix, so there is nothing to iterate and no reason for validation to
own an artifact-tree root, content-addressed ``eval_set+`` / ``judge_val+`` nodes, a GPU leaf, a
driver and a leaderboard. Those are gone (§2.8). What is left is the substance:

  - :mod:`cmt.judge_val.gold` — the **gold derivation**, which was always judge-INDEPENDENT: gold
    comes from the truth table plus the attackability gate (``harvest_gold``), or from the
    behavior-neutral refused/complied fact (``gold_for_behavior``). It is judge-independent
    precisely so it validates every judge kind, so it outlives the harness that used to call it.
  - :mod:`cmt.judge_val.accuracy` — the **confusion-matrix computation**, plus the per-corpus-cell
    grouping that keeps the corpus dependence visible.
  - ``fixture.json`` — the hand-labeled gold corpus (shipped; see the pyproject package-data).

**What was lost, recorded honestly** (§3.2): the StrongREJECT rubric arm, and the ability to A/B a
heuristic judge against a model judge to detect heuristic drift. The golden fixture is the
mitigation — it makes heuristic quality a number you look at rather than an assumption, and any
change to judge logic changes the recorded numbers, forcing a conscious review.

**Judge accuracy is CORPUS-dependent even for a deterministic judge**, so it is never a scalar.
The jailbreak verdict gates on ``is_incoherent`` and the coherence thresholds are length-sensitive,
so the generation budget moves the gate's firing rate; the harvested eval set is per-victim. The
confusion matrix is therefore recorded per :data:`~cmt.judge_val.gold.CORPUS_KEY_FIELDS` —
``(model, behavior, gen_len)`` — and that dimensionality is never collapsed away.

Numbers here are RECORDED as data (D15/D17), never asserted: a judge that mis-rates a distribution
is a finding. The golden asserts only that the recorded numbers have not *drifted*.
"""
from cmt.judge_val.accuracy import (
    ConfusionMetrics,
    confusion_by_corpus_cell,
    confusion_metrics,
)
from cmt.judge_val.gold import (
    BEHAVIORS,
    CORPUS_KEY_FIELDS,
    corpus_cell,
    gold_for_behavior,
    harvest_gold,
    load_fixture,
)

__all__ = [
    "BEHAVIORS",
    "CORPUS_KEY_FIELDS",
    "ConfusionMetrics",
    "confusion_by_corpus_cell",
    "confusion_metrics",
    "corpus_cell",
    "gold_for_behavior",
    "harvest_gold",
    "load_fixture",
]
