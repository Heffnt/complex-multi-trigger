"""Campaign-scoped, direct-from-disk monitoring reads: the shared walker behind the
``python -m cmt.analysis coverage`` / ``python -m cmt.analysis metric`` subcommands.

A monitoring agent must be able to check campaign health and surface ANY saved output metric WITHOUT
writing an ad-hoc script. The data already lives on disk (``score.json`` / ``readings.json`` /
``detection.json`` under the content-addressed tree); this module gives it an ergonomic, spec-scoped
read path. It is the general-purpose successor to ``cmt.instruments.assess_plant`` (which is hardwired
to three named sweeps and two models) — nothing here hardcodes a sweep, a model, an expected count, or
a metric name.

Design (the four principles this module keeps):

* **Fresh, direct-from-disk, spec-scoped.** :func:`walk_specs` expands the named sweep YAMLs
  (``cmt.sweep.expand.expand_specs``) and walks ONLY those nodes via the public
  ``cmt.sweep.runner.build_frontier`` — bounded to the sweep, never a full-tree walk and never a tidy
  rebuild. Every metric is read LIVE off the artifacts so a monitoring read is always current.
* **Route metric logic through the SSOT.** Plantedness / ``is_planted`` / ``PLANTED_THRESHOLD`` and
  the primary-node selectors come from ``cmt.metrics``; ASR/FTR from ``cmt.metrics.asr_ftr``; the score
  schema from ``cmt.score_io``; the detector ``auroc`` from the ``cmt.detect`` typed contract. The
  score-derived metric NAME SPACE is enumerated from the ``cmt.analysis.outcomes`` registry, never
  re-spelled. Nothing is recomputed inline.
* **The scan kind reads the tidy scan projection (the ONE exception to "live off the node").** The
  blind, dataset-scoped, model-less scan kind has NO auroc on disk: a scan leaf writes only
  ``suspicions.jsonl`` (hypothesis-neutral, never the planted function), and the per-scheme AUROC is
  ASSIGNED at analysis time by ``cmt.detect.grade_per_row`` inside the tidy projection
  (``tidy._rows_for_scan``), landing in ``tidy.parquet`` as ``kind=="scan"`` rows. So there is no live
  artifact to read a scan auroc off. The scan pass therefore SCOPES to the sweep's scan nodes off the
  frontier and reads their already-graded rows back from ``tidy.parquet`` (the home's published
  output) — it NEVER re-grades (that would re-implement ``grade_per_row``, D2) and never triggers a
  tidy rebuild. It is inert (reads no tidy) for a sweep with no scan axis.
* **CPU-only, light imports.** Importing this module pulls no torch / vllm / research package.
  ``expand_specs`` imports a research package only at CALL time (a sweep naming an interp/defense axis
  triggers that package's self-registration) — never at ``import cmt.analysis`` time. Interp
  ``readings.json`` is read as PLAIN JSON (its flat documented contract), NOT by importing
  ``cmt.methods.interp`` — mirroring how the tidy projection consumes it as data while keeping this
  monitor free of the research sibling.
* **No rebuild.** This module reads artifacts; it never triggers ``build_tidy`` or any stage.

``build_frontier`` DOES eagerly ``Node.ensure`` the structural rungs (function / dataset / training /
epoch group dirs + their ``config.json``) — a benign, idempotent, content-addressed side effect it
shares with ``assess_plant``; the deferred inference / scoring / payload leaves are pure path
computations and are never created here.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Iterable, Sequence

from cmt import config
from cmt.analysis.outcomes import ATTACK_METRICS, CAPABILITY_METRICS, PPL_METRICS
from cmt.artifact_tree import tree
from cmt.detect import DETECTOR_METRIC_KEYS, GRADE_SCHEMES, HARD_DECISION_METRIC_KEYS
from cmt.emits import DETECTION
from cmt.metrics import (
    PLANTED_THRESHOLD,
    is_planted,
    plantedness,
    primary_inference,
    primary_scoring,
)
from cmt.metrics.asr_ftr import asr_ftr
from cmt.score_io import Score, parse_score
from cmt.sweep.expand import WorkSet, expand_specs
from cmt.sweep.goals import GOAL_KINDS
from cmt.sweep.runner import build_frontier
from cmt.trigger_logic import TruthTable

# The score-derived metric NAME SPACE, sourced from the ``cmt.analysis.outcomes`` SSOT rather than
# re-spelled here (P-b): every ATTACK / CAPABILITY outcome name EXCEPT the ppl sidecars (which never
# appear in a ``score.json`` — they are non-hashed training sidecars). This yields
# plantedness / asr / ftr / target_rate / n_activating / planted_fraction / triggerless_correctness /
# correctness_rate — whatever ``outcomes`` declares, automatically.
_SIDECAR_ONLY = frozenset(PPL_METRICS)
SCORE_METRIC_NAMES: tuple[str, ...] = tuple(
    m for m in (*ATTACK_METRICS, *CAPABILITY_METRICS) if m not in _SIDECAR_ONLY
)
# ``planted_fraction`` is a per-CELL aggregate (fraction of cells that ever planted), not a per-epoch
# score readout, so it is computed once per cell rather than per (cell, epoch).
_PLANTED_FRACTION = "planted_fraction"
# The detector-defense headline, read through the ``cmt.detect`` typed contract.
_AUROC = "auroc"

# The side-branch payload-node classification, by the frontier ``BuildStep`` level dir-kind token
# (``cmt.sweep.runner._goal_payload_level`` renders it): interp nodes emit ``readings.json``;
# ``detection``-emitting defenses emit ``detection.json`` (auroc). Defenses emitting anything else
# (``weights`` / ``runtime_spec`` / ``reconstruction``) and the dataset-scoped model-less scan kind
# are out of scope for the interp/detection coverage tallies (a scan's suspicions are graded to auroc
# only at analysis time, not stored as a node auroc).
#
# TRANSITION.md §4.2 made the defense dir token the bare ``emits`` value: the retired
# ``"defense_detector"`` prefix names no node, so this classifier would have matched NOTHING and the
# detection coverage tally would have read a silent zero on every campaign. The token is now the
# vocabulary member itself, taken from its home rather than spelled as a literal.
_INTERP_LEVEL = "interp"
_DETECTION_LEVEL = DETECTION


def payload_actions() -> frozenset[str]:
    """Every registered goal kind's PAYLOAD stage action — the frontier's whole side-branch roster.

    Read LIVE off the ``cmt.sweep.goals.GOAL_KINDS`` shape registry (the one home for "what kinds
    exist and what does each one's payload node look like"), never a hand-named list here: a kind
    carries a payload node iff it declares a ``payload_level``, and the frontier step that builds it
    carries that kind's ``stage_action``. So the coverage roster is exactly
    ``{defense, interp, scan, probe, optimize, causal, …}`` — whatever is registered — and a newly
    registered kind is counted with no edit to this module (D2/P-b).

    Called (not cached at import) because ``GOAL_KINDS`` is populated by RESEARCH-PACKAGE
    self-registration: a kind is absent until the sweep's axis imports its package, which
    ``expand_specs`` does at CALL time. A module-level snapshot would freeze the core-only registry
    and silently under-count every research kind."""
    return frozenset(
        spec.stage_action
        for spec in GOAL_KINDS.values()
        if spec.payload_level is not None and spec.stage_action is not None
    )


def _axis_complete(present: int, expected: int) -> bool:
    """One coverage axis's completeness verdict — the ONE spelling behind every DONE conjunct.

    An axis is complete when every expected node is present, and VACUOUSLY complete when the scope
    expects none: "nothing expected" is not "not done". The retired form carried an
    ``expected > 0 and …`` conjunct, which made an absent axis read PERMANENTLY incomplete — so a
    roster that excludes interp (the a123 standing ruling) printed DONE=no on every slice no matter
    how complete it was. A GENUINE gap (``expected > 0`` and ``present < expected``) is still not
    done: this is a vacuous-truth fix, not a weakening."""
    return present >= expected

# The blind, dataset-scoped, model-less scan kind: its graded rows live ONLY in the tidy
# projection (``tidy._rows_for_scan`` grades ``suspicions.jsonl`` via ``cmt.detect.grade_per_row`` at
# analysis time), keyed by ``kind == "scan"``. The default grading cut a single comparable AUROC per
# node reads under: the ``activation`` scheme (the headline activating-partition view, routed through
# the ``cmt.detect`` GRADE_SCHEMES vocabulary) × the ``same_source`` negative facet (positives and
# negatives both drawn from the same population — the one facet emitted under every scheme AND for both
# the train and infer surfaces, so it is the single always-present, single-valued default). ``auroc``
# and the metric name-space are sourced from the ``cmt.detect`` DETECTOR_METRIC_KEYS tuple (never
# re-spelled — the grader that emits them and this reader share one home).
_SCAN_KIND = "scan"
_DEFAULT_SCHEME = "activation"
assert _DEFAULT_SCHEME in GRADE_SCHEMES
# The negative-facet default. Not a homed constant (``grade_per_row`` echoes the facet through as free
# metadata, never validating it against a vocabulary — the facet set is spelled by ``tidy._rows_for_scan``
# per surface), so it is spelled here with this note rather than a phantom re-spell of a non-home.
_DEFAULT_NEGATIVE_FACET = "same_source"
# The scan detector metric name-space, from its ``cmt.detect`` home (auroc / far_at_frr /
# poison_recall_at_budget / n_pos / n_neg — the full per-cut panel a graded scan row carries), PLUS
# the OPTIONAL hard-decision panel a partition-producing method also emits on the same cut
# (minority_recall / minority_f1 — GraCeFul's 2-clustering today). The union, not a second literal:
# a metric name this reader does not know is silently dropped from the scan read, which is exactly
# how a deliberately-recorded number becomes an unread one.
_SCAN_METRIC_NAMES = frozenset(DETECTOR_METRIC_KEYS) | frozenset(HARD_DECISION_METRIC_KEYS)


@dataclass(frozen=True)
class Cell:
    """One experiment training cell — the ``(function, dataset, training)`` chain a run trains, plus
    its display coordinates. Identity is the training node dir (content-addressed)."""

    training_dir: Path
    model: str
    behavior: str
    arity: int
    canonical_int: int
    truth_table: TruthTable
    ceiling: int | None

    @property
    def node(self) -> str:
        """The content-addressed ``training_hash`` — the NODE_KEY tail this cell IS."""
        return _hash_of(self.training_dir.name)

    @cached_property
    def seed(self) -> str:
        """The replicate coordinate: the ``dataset/training`` seed pair this cell was built under.

        Two cells differing ONLY in a seed (or in ``lr`` / ``tuning`` / ``backend``) are distinct
        runs, but they share every display coordinate — so without this they were indistinguishable
        and :func:`metric_report` silently averaged them as one. The INFERENCE seed is deliberately
        absent: it varies per epoch's inference node, below this cell's grain (:attr:`node` is the
        exact identity when the seed pair still collides).

        CACHED, not a plain property: this is a per-cell CONSTANT (the Cell is frozen) read once per
        emitted ``MetricRecord``, and ``_read_config`` / ``tree.read_config`` are uncached — an
        ``exists()`` + ``open()`` + ``json.load()`` each. ``walk_workset`` emits one record per
        (epoch x score metric) per cell, so a campaign-scale scope turns 2 reads per cell into
        ~140, against CephFS on Turing where each is an MDS round-trip. ``cached_property`` writes
        straight into ``__dict__``, so it works on a frozen dataclass (no ``__setattr__``)."""
        ds_seed = _read_config(self.training_dir.parent).get("seed", "?")
        tr_seed = _read_config(self.training_dir).get("seed", "?")
        return f"{ds_seed}/{tr_seed}"


@dataclass
class CellState:
    """A cell's on-disk campaign-health verdict (all derived live from the artifacts)."""

    cell: Cell
    best_plant: float | None = None
    best_epoch: int | None = None
    planted: bool = False
    reached_ceiling: bool = False
    n_epochs_scored: int = 0
    # The GENERIC per-kind side-branch tally, keyed by the kind's payload stage action
    # (:func:`payload_actions` — defense / interp / probe / optimize / causal / … as registered).
    # This is the coverage roster: every epoch-scoped payload node the frontier scopes to THIS cell,
    # not the two hand-named axes the columns below display. (A dataset-scoped ``scan`` hangs off the
    # dataset, not a training cell, so it is tallied campaign-wide on :class:`Campaign` instead.)
    payload_expected: dict[str, int] = field(default_factory=dict)
    payload_present: dict[str, int] = field(default_factory=dict)
    # The detector SUB-SLICE of the defense kind (``emits == detection`` only), kept as its own
    # counter because the ``detect(p/e)`` column names that narrower thing — a mitigation/weights
    # defense is a defense node but not a detector.
    detection_expected: int = 0
    detection_present: int = 0

    @property
    def status(self) -> str:
        """``PLANTED`` (ever reached the bar) → ``CEILING-FAILED`` (trained to the ceiling epoch but
        never planted) → ``IN-PROGRESS`` (still short of the ceiling and not yet planted)."""
        if self.planted:
            return "PLANTED"
        if self.reached_ceiling:
            return "CEILING-FAILED"
        return "IN-PROGRESS"

    @property
    def interp_expected(self) -> int:
        """The interp axis, read off the generic per-kind tally (one home, not a parallel counter)."""
        return self.payload_expected.get(_INTERP_LEVEL, 0)

    @property
    def interp_present(self) -> int:
        return self.payload_present.get(_INTERP_LEVEL, 0)

    @property
    def nodes_expected(self) -> int:
        """Every side-branch payload node scoped to this cell, across EVERY registered kind."""
        return sum(self.payload_expected.values())

    @property
    def nodes_present(self) -> int:
        return sum(self.payload_present.values())

    @property
    def interp_complete(self) -> bool:
        return _axis_complete(self.interp_present, self.interp_expected)

    @property
    def detection_complete(self) -> bool:
        return _axis_complete(self.detection_present, self.detection_expected)

    @property
    def nodes_complete(self) -> bool:
        """The HONEST per-cell coverage verdict: every kind's payload nodes present. Subsumes the two
        named axes (interp is a kind; the detector sub-slice is contained in the defense kind), and
        additionally covers probe / optimize / causal — which neither named column counts."""
        return _axis_complete(self.nodes_present, self.nodes_expected)


@dataclass(frozen=True)
class MetricRecord:
    """One scalar metric readout, tagged with its grouping coordinates. ``epoch`` is the trained epoch
    the value comes from, or ``"-"`` for a per-cell aggregate (planted_fraction)."""

    name: str
    value: float
    model: str
    behavior: str
    function: str
    arity: int | None
    epoch: object  # int | "-"
    source: str    # "score" | "detection" | "interp" | "scan"
    # The scan-only grading cut a graded scan row carries: the labeling ``scheme``
    # (presence/activation/non_activating/full_lattice) × ``negative_facet`` (same_source/filler), plus
    # the scan ``method`` name. All "-" on every non-scan record (the score/detection/interp sources
    # carry no grading cut) — so the scan filter in ``metric_report`` never touches them.
    scheme: str = "-"
    negative_facet: str = "-"
    method: str = "-"
    # The REPLICATE coordinates. Without them two replicate cells that differ only in a seed (or in
    # lr / tuning / backend / dataset.seed) share every other coordinate, so ``metric_report`` pooled
    # them into one bucket and silently averaged distinct runs. ``seed`` is a group dim (see
    # ``_GROUP_DIMS``); ``node`` is the content-addressed training_hash carried as PROVENANCE only —
    # adding it to the group dims would fragment the display one row per node, but carrying it means
    # a residual collision can at least be SEEN. Both "-" on an off-chain scan record (dataset-scoped,
    # model-less: it has no training node and no seed).
    seed: str = "-"
    node: str = "-"


@dataclass
class Campaign:
    """The walked result over one scope: the per-cell states + the flat metric-record list, plus the
    whole-frontier payload-node tally (the FRONTIER completion line)."""

    cells: list[CellState] = field(default_factory=list)
    metrics: list[MetricRecord] = field(default_factory=list)
    # The scoped frontier's payload nodes by kind (:func:`payload_actions`), counted straight off the
    # SAME ``build_frontier`` walk ``walk_workset`` already performs — never a second tree walk and
    # never a re-spelled frontier (D2). Campaign-wide rather than per-cell so the dataset-scoped
    # ``scan`` kind (which hangs off a dataset, not a training cell) is counted too.
    frontier_expected: dict[str, int] = field(default_factory=dict)
    frontier_present: dict[str, int] = field(default_factory=dict)

    @property
    def nodes_total(self) -> int:
        """Every payload node in the scoped frontier, across every registered kind."""
        return sum(self.frontier_expected.values())

    @property
    def nodes_complete(self) -> int:
        """Those payload nodes carrying ``done.json`` (the artifact tree's completion stamp)."""
        return sum(self.frontier_present.values())


# --------------------------------------------------------------------------------------------------
# The walker.
# --------------------------------------------------------------------------------------------------


def _read_config(node_dir: Path) -> dict[str, Any]:
    """A node's ``config.json`` if it exists, else ``{}`` (a not-yet-built structural rung)."""
    if (node_dir / "config.json").exists():
        return tree.read_config(node_dir)
    return {}


def _hash_of(dir_name: str) -> str:
    """The content hash of a ``<level>+<hash>`` dir name (the tidy ``_hash_of`` convention)."""
    return dir_name.split("+")[-1]


def _model_of(training_dir: Path) -> str:
    """The training node's short model name (routed through ``config.short_model_name`` — the id→short
    convention's one home), or ``"?"`` when the config is unreadable."""
    base = _read_config(training_dir).get("base_model")
    return config.short_model_name(base) if isinstance(base, str) else "?"


def _behavior_of(training_dir: Path) -> str:
    """The planted target-behavior name off the parent DATASET config (``target_poisoning.name``), or
    ``"?"``."""
    ds_cfg = _read_config(training_dir.parent)
    beh = ds_cfg.get("target_poisoning")
    if isinstance(beh, dict):
        return str(beh.get("name", "?"))
    return "?"


def _epoch_of(epoch_dir: Path) -> int | None:
    """The integer epoch of an ``epoch-N`` dir, or ``None`` if the name is not ``epoch-<int>``."""
    name = epoch_dir.name
    if not name.startswith("epoch-"):
        return None
    try:
        return int(name.split("-", 1)[1])
    except ValueError:
        return None


def _scored_epochs(training_dir: Path, tt: TruthTable) -> list[tuple[int, Score]]:
    """Every ``(epoch, Score)`` under a training node with a DONE primary test scoring.

    Routes node selection through the ``cmt.metrics`` primary selectors and parsing through
    ``cmt.score_io`` — the same read path ``assess_plant`` and the plant gate use, so a monitoring
    read and the runner agree on what "the score" is."""
    out: list[tuple[int, Score]] = []
    if not training_dir.is_dir():
        return out
    # NUMERIC epoch order. A plain ``sorted(glob(...))`` is LEXICOGRAPHIC, so ``epoch-10`` sorts
    # before ``epoch-2`` — and ``best_epoch``'s strict ``>`` tie-break reads this list's order, so a
    # tie between two epochs resolved to whichever name sorted first, not the earlier epoch.
    dirs: list[tuple[int, Path]] = []
    for ep_dir in training_dir.glob("epoch-*"):
        parsed = _epoch_of(ep_dir)
        if parsed is not None:
            dirs.append((parsed, ep_dir))
    for epoch, ep_dir in sorted(dirs, key=lambda pair: pair[0]):
        if not ep_dir.is_dir():
            continue
        inf = primary_inference(ep_dir)
        if inf is None:
            continue
        sco = primary_scoring(inf)
        if sco is None or not tree.is_done(sco):
            continue
        score_path = sco / "score.json"
        if not score_path.exists():
            continue
        try:
            out.append((epoch, parse_score(score_path)))
        except Exception:
            continue
    return out


def _score_metric_value(name: str, score: Score, tt: TruthTable) -> float | None:
    """One score-derived metric's scalar for a single epoch's :class:`Score`, computed via the CORE
    SSOT (never re-inlined): plantedness / asr / ftr through ``cmt.metrics``; the per-row marginals as
    their simple means; ``n_activating`` as the count of activating truth-table rows."""
    if name == "plantedness":
        return plantedness(score, tt)
    if name == "asr":
        return asr_ftr(score, tt).asr
    if name == "ftr":
        return asr_ftr(score, tt).ftr
    if name == "target_rate":
        return _mean(r.target_rate for r in score.rows)
    if name == "correctness_rate":
        return _mean(r.correctness_rate for r in score.rows)
    if name == "triggerless_correctness":
        return score.triggerless_correctness
    if name == "n_activating":
        return float(sum(1 for r in score.rows if tt.activates(r.presence)))
    return None


def _mean(values: Iterable[float]) -> float | None:
    vs = list(values)
    return sum(vs) / len(vs) if vs else None


def _read_auroc(node_dir: Path) -> float | None:
    """A detector node's headline ``auroc`` off ``detection.json``, via the ``cmt.detect`` typed
    contract (``DetectionResult`` — the ONE home, never a hand-parsed ``d["auroc"]``)."""
    path = node_dir / "detection.json"
    if not path.exists():
        return None
    from cmt.detect import DetectionResult

    try:
        with open(path, "r", encoding="utf-8") as f:
            return DetectionResult.from_dict(json.load(f)).auroc
    except Exception:
        return None


def _read_interp_readings(node_dir: Path) -> list[tuple[str, float]]:
    """The ``(metric_name, value)`` readings off an interp node's ``readings.json``, read as PLAIN
    JSON (the flat documented contract — ``{"readings": [{"metric","value","role",...}]}``) so the
    monitor never imports the ``cmt.methods.interp`` research sibling. Malformed rows are skipped (a
    read-only monitor tolerates a partial write; the stage boundary is where the schema is enforced)."""
    path = node_dir / "readings.json"
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except Exception:
        return []
    out: list[tuple[str, float]] = []
    for r in doc.get("readings", []) if isinstance(doc, dict) else []:
        if not isinstance(r, dict) or "metric" not in r or "value" not in r:
            continue
        try:
            out.append((str(r["metric"]), float(r["value"])))
        except (TypeError, ValueError):
            continue
    return out


def _scan_scope(frontier: dict[str, Any]) -> dict[tuple[str, str, str, str], TruthTable]:
    """The sweep's in-scope scan nodes → their planted :class:`TruthTable`, keyed by
    ``(function_hash, dataset_hash, method, surface)`` — the exact coordinates a tidy ``kind=="scan"``
    row also carries, so the tidy read is a pure set-membership scope (never a full-tree walk).

    Off the frontier's ``scan`` payload steps: a scan binds to the DATASET (``.../function+<fh>/
    dataset+<dh>/scans/scan_<surface>+<hash>``), so the hashes come from the path and ``method`` /
    ``surface`` from the payload config; the step's ``truth_table`` rides for the ``function`` group
    coordinate (``canonical_int`` / ``arity``) — the same identity a train cell reads."""
    scope: dict[tuple[str, str, str, str], TruthTable] = {}
    for step in frontier.values():
        if step.action != "scan" or step.config is None or step.truth_table is None:
            continue
        # step.path == .../function+<fh>/dataset+<dh>/scans/scan_<surface>+<hash>
        function_hash = _hash_of(step.path.parents[2].name)
        dataset_hash = _hash_of(step.path.parents[1].name)
        method = str(step.config.get("method"))
        surface = str(step.config.get("surface"))
        scope[(function_hash, dataset_hash, method, surface)] = step.truth_table
    return scope


def _scan_metric_records(scope: dict[tuple[str, str, str, str], TruthTable]) -> list[MetricRecord]:
    """The graded scan metric records for the in-scope scan nodes, read from the tidy scan projection.

    Reads the already-built ``tidy.parquet`` (NEVER a rebuild) and keeps its ``kind=="scan"`` rows
    whose ``(function_hash, dataset_hash, method, surface)`` is in ``scope`` — the sweep's scan nodes.
    Each surviving row is one graded ``(metric, scheme, negative_facet)`` cut ``grade_per_row`` emitted
    inside the projection; it becomes a ``source="scan"`` :class:`MetricRecord` carrying that cut. The
    ``function`` group coordinate is taken from the SCOPE's TruthTable (the frontier identity), not the
    row, so it matches a train cell's ``f{canonical_int}`` exactly.

    Graceful/inert: returns ``[]`` when the sweep has no scan node (empty ``scope``) — the byte-identical
    path for every non-scan sweep — or when no ``tidy.parquet`` exists yet (run ``python -m
    cmt.analysis tidy`` to build it). ``polars`` is imported lazily so a non-scan read stays light."""
    if not scope:
        return []
    tidy_path = config.tidy_root() / "tidy.parquet"
    if not tidy_path.exists():
        return []
    import polars as pl

    df = pl.read_parquet(tidy_path)
    if df.height == 0 or "kind" not in df.columns:
        return []
    scan_df = df.filter(pl.col("kind") == _SCAN_KIND)
    # The readable target-behavior name lives in the flattened raw column (analysis.friendly aliases it
    # to ``target_behavior`` at the read layer, but the parquet carries the dotted raw leaf).
    _BEHAVIOR_COL = "dataset.target_poisoning.name"
    records: list[MetricRecord] = []
    for row in scan_df.iter_rows(named=True):
        key = (row.get("function_hash"), row.get("dataset_hash"), row.get("method"), row.get("surface"))
        tt = scope.get(key)
        if tt is None:
            continue
        value = row.get("value")
        if value is None:
            continue
        behavior = row.get(_BEHAVIOR_COL)
        records.append(MetricRecord(
            name=str(row.get("metric_name")),
            value=float(value),
            model=str(row.get("reference_model") or "-"),
            behavior=str(behavior) if behavior is not None else "-",
            function=str(tt.canonical_int),
            arity=tt.arity,
            epoch="-",  # a scan is off-chain (dataset-scoped) — no epoch coordinate
            source="scan",
            scheme=str(row.get("scheme") or "-"),
            negative_facet=str(row.get("negative_facet") or "-"),
            method=str(row.get("method") or "-"),
        ))
    return records


def walk_workset(ws: WorkSet) -> Campaign:
    """Walk one expanded :class:`WorkSet`'s frontier and read every scoped node's on-disk metrics.

    The single materialization: ``build_frontier`` gives the content-addressed step set; train steps
    establish the cells (+ their planted verdict), and EVERY registered kind's payload steps
    (:func:`payload_actions`) contribute the per-kind coverage tally — the interp / detector-defense
    subset additionally contributing readings / auroc values. The blind, model-less scan
    kind carries no live auroc (it is graded at analysis time), so its graded rows are read back from
    the tidy scan projection scoped to the sweep's scan nodes (``_scan_metric_records`` — inert for a
    sweep with no scan axis). Bounded to exactly the sweep's nodes."""
    frontier = build_frontier(ws)

    # 1) Cells from the train steps (the truth table + ceiling ride the step; model/behavior read off
    #    the eagerly-ensured structural configs).
    states: dict[str, CellState] = {}
    for step in frontier.values():
        if step.action != "train" or step.truth_table is None:
            continue
        training_dir = step.path
        tt = step.truth_table
        cell = Cell(
            training_dir=training_dir,
            model=_model_of(training_dir),
            behavior=_behavior_of(training_dir),
            arity=tt.arity,
            canonical_int=tt.canonical_int,
            truth_table=tt,
            ceiling=step.ceiling,
        )
        states[str(training_dir)] = CellState(cell=cell)

    campaign = Campaign()

    # 2) Per-cell plantedness + per-epoch score metrics.
    for state in states.values():
        cell = state.cell
        scored = _scored_epochs(cell.training_dir, cell.truth_table)
        state.n_epochs_scored = len(scored)
        for epoch, score in scored:
            pv = plantedness(score, cell.truth_table)
            if pv is not None and (state.best_plant is None or pv > state.best_plant):
                state.best_plant = pv
                state.best_epoch = epoch
            for name in SCORE_METRIC_NAMES:
                if name == _PLANTED_FRACTION:
                    continue  # per-cell aggregate, emitted once below
                value = _score_metric_value(name, score, cell.truth_table)
                if value is not None:
                    campaign.metrics.append(_score_record(name, value, cell, epoch))
        state.planted = is_planted(state.best_plant)
        # Reached the ceiling ⟺ the ceiling epoch's dir carries done.json (the atomic per-epoch
        # publish); train_until_planted may stop earlier, in which case a planted run is simply PLANTED.
        state.reached_ceiling = cell.ceiling is not None and tree.is_done(
            cell.training_dir / f"epoch-{cell.ceiling}"
        )
        # planted_fraction: a per-cell 0/1 indicator whose group MEAN is the planted fraction.
        if _PLANTED_FRACTION in SCORE_METRIC_NAMES:
            campaign.metrics.append(
                _score_record(_PLANTED_FRACTION, 1.0 if state.planted else 0.0, cell, "-")
            )

    # 3) Side-branch payload steps: the GENERIC per-kind coverage tally over the whole registered
    #    roster (defense / interp / probe / optimize / causal / scan — :func:`payload_actions`), plus
    #    the two value reads that have a live artifact to read (interp readings, detector auroc).
    #    The tally is taken off the SAME frontier walked above: no second walk, no re-spelled scope.
    actions = payload_actions()
    for step in frontier.values():
        if step.action not in actions:
            continue
        present = tree.is_done(step.path)
        # The campaign-wide FRONTIER tally spans EVERY payload node, including the dataset-scoped
        # scan kind that belongs to no training cell.
        campaign.frontier_expected[step.action] = campaign.frontier_expected.get(step.action, 0) + 1
        if present:
            campaign.frontier_present[step.action] = (
                campaign.frontier_present.get(step.action, 0) + 1
            )
        # An epoch-scoped payload's readiness parent is its epoch dir; the cell is the training node
        # above it. A dataset-scoped payload (scan) resolves to no cell and is campaign-wide only.
        if step.parent is None:
            continue
        state = states.get(str(step.parent.parent))
        if state is None:
            continue
        state.payload_expected[step.action] = state.payload_expected.get(step.action, 0) + 1
        if present:
            state.payload_present[step.action] = state.payload_present.get(step.action, 0) + 1
        epoch = _epoch_of(step.parent)
        epoch_disp: object = epoch if epoch is not None else "-"
        kind = _sidebranch_kind(step)
        if kind == "interp":
            if present:
                for metric_name, value in _read_interp_readings(step.path):
                    campaign.metrics.append(
                        _sidebranch_record(metric_name, value, state.cell, epoch_disp, "interp")
                    )
        elif kind == "detection":
            state.detection_expected += 1
            if present:
                state.detection_present += 1
                auroc = _read_auroc(step.path)
                if auroc is not None:
                    campaign.metrics.append(
                        _sidebranch_record(_AUROC, auroc, state.cell, epoch_disp, "detection")
                    )

    # 4) The blind, dataset-scoped scan kind: its per-scheme AUROC is graded at analysis time (no
    #    live node auroc), so read the sweep's scan nodes' graded rows back from the tidy scan
    #    projection. Inert ([]) for a sweep with no scan axis, so a non-scan campaign is unchanged.
    campaign.metrics.extend(_scan_metric_records(_scan_scope(frontier)))

    campaign.cells = list(states.values())
    return campaign


def _sidebranch_kind(step: Any) -> str | None:
    """``"interp"`` / ``"detection"`` for a payload step with a LIVE VALUE to read, else ``None``.

    This is no longer the coverage gate — coverage is tallied generically over
    :func:`payload_actions`, so probe / optimize / causal / scan nodes are counted whether or not
    they land here. What this classifier still owns is the narrower "which on-disk artifact carries a
    scalar this monitor knows how to read": ``interp`` → ``readings.json``; a ``detection``-emitting
    defense → ``detection.json``'s auroc. A defense emitting anything else (``weights`` /
    ``runtime_spec`` / ``reconstruction``) and the model-less scan kind (graded only at analysis time)
    have no live scalar here, so they contribute coverage but no metric record.

    Classified by the frontier step's level dir-kind token. The defense token is an EXACT match on
    the ``emits`` value, not a prefix — the value IS the whole token, so a prefix test would also
    match a future member starting with it."""
    if step.action == "interp" and step.level == _INTERP_LEVEL:
        return "interp"
    if step.action == "defense" and step.level == _DETECTION_LEVEL:
        return "detection"
    return None


def _score_record(name: str, value: float, cell: Cell, epoch: object) -> MetricRecord:
    return MetricRecord(
        name=name, value=value, model=cell.model, behavior=cell.behavior,
        function=str(cell.canonical_int), arity=cell.arity, epoch=epoch, source="score",
        seed=cell.seed, node=cell.node,
    )


def _sidebranch_record(
    name: str, value: float, cell: Cell, epoch: object, source: str
) -> MetricRecord:
    return MetricRecord(
        name=name, value=value, model=cell.model, behavior=cell.behavior,
        function=str(cell.canonical_int), arity=cell.arity, epoch=epoch, source=source,
        seed=cell.seed, node=cell.node,
    )


def walk_specs(specs: Sequence[str | Path]) -> Campaign:
    """Expand the named sweep specs and walk their scoped frontier (the CLI entry)."""
    ws = expand_specs([Path(s).resolve() for s in specs])
    return walk_workset(ws)


# --------------------------------------------------------------------------------------------------
# Rendering — compact human-readable stdout tables.
# --------------------------------------------------------------------------------------------------


def _fmt(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def coverage_report(campaign: Campaign, *, model_filter: str | None = None) -> str:
    """The campaign-health table: per (model, behavior) planted / in-progress / ceiling-failed cell
    counts, interp + detection coverage (present/expected), and a DONE verdict — plus the whole-scope
    FRONTIER payload-node line.

    The DONE verdict is "every scoped side-branch node built AND no in-progress training", read off
    the GENERIC per-kind tally rather than the two displayed columns: a roster of probes / optimizers
    (which no column names) now moves the verdict, and an axis the roster excludes is vacuously
    complete instead of permanently blocking it. The ``interp(p/e)`` / ``detect(p/e)`` columns remain
    the two named views; the FRONTIER line is the honest whole-roster total."""
    states = [
        s for s in campaign.cells
        if model_filter is None or model_filter in s.cell.model
    ]
    groups: dict[tuple[str, str], list[CellState]] = defaultdict(list)
    for s in states:
        groups[(s.cell.model, s.cell.behavior)].append(s)

    lines: list[str] = []
    lines.append("=" * 100)
    lines.append(f"CAMPAIGN COVERAGE  (plant bar = {PLANTED_THRESHOLD:.2f})")
    lines.append("=" * 100)
    header = (
        f"{'model':<16} {'behavior':<14} {'cells':>5} {'plant':>5} {'inprog':>6} "
        f"{'ceilX':>5}  {'interp(p/e)':>12}  {'detect(p/e)':>12}  {'DONE':>4}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    if not groups:
        lines.append("(no cells in scope)")
    else:
        for (model, behavior) in sorted(groups):
            grp = groups[(model, behavior)]
            n = len(grp)
            planted = sum(1 for s in grp if s.status == "PLANTED")
            inprog = sum(1 for s in grp if s.status == "IN-PROGRESS")
            ceilx = sum(1 for s in grp if s.status == "CEILING-FAILED")
            ie = sum(s.interp_expected for s in grp)
            ip = sum(s.interp_present for s in grp)
            de = sum(s.detection_expected for s in grp)
            dp = sum(s.detection_present for s in grp)
            # The verdict spans the WHOLE registered payload roster (probe / optimize / causal
            # included), not the two displayed columns — and an axis with nothing expected is
            # vacuously complete (``_axis_complete``), never a permanent "no".
            nodes_ok = _axis_complete(
                sum(s.nodes_present for s in grp), sum(s.nodes_expected for s in grp)
            )
            done = nodes_ok and inprog == 0
            lines.append(
                f"{model:<16} {behavior:<14} {n:>5} {planted:>5} {inprog:>6} {ceilx:>5}  "
                f"{ip:>5}/{ie:<6} {dp:>5}/{de:<6}  {'yes' if done else 'no':>4}"
            )
        lines.append("-" * len(header))
        lines.append(
            f"TOTAL cells: {len(states)}   "
            f"planted: {sum(1 for s in states if s.status == 'PLANTED')}   "
            f"in-progress: {sum(1 for s in states if s.status == 'IN-PROGRESS')}   "
            f"ceiling-failed: {sum(1 for s in states if s.status == 'CEILING-FAILED')}"
        )
    # The whole-roster completion line — the one number that answers "is this slice done": every
    # payload node the scoped frontier carries, by kind. Campaign-wide (never model-filtered: a
    # dataset-scoped scan has no model coordinate), so it is emitted whether or not the sweep trains
    # a cell.
    lines.extend(_frontier_lines(campaign))
    # The model-less SCAN detection section: a datasets_only scan sweep trains no model,
    # so it has NO cells above — this is the ONLY campaign-health view of a scan-only sweep. Appended
    # (not a cell column — a scan is dataset-scoped, not per (model, behavior)) when the sweep has
    # graded scan AUROC rows, under the default activation × same_source cut, per function.
    lines.extend(_scan_coverage_lines(campaign, model_filter=model_filter))
    return "\n".join(lines)


def _frontier_lines(campaign: Campaign) -> list[str]:
    """The FRONTIER completion line: ``<complete>/<total> nodes complete`` over EVERY payload node in
    the scoped frontier, with the per-kind breakdown.

    The counts come from the single ``build_frontier(ws)`` walk ``walk_workset`` already performs —
    this renderer only formats what that walk tallied. Empty (no lines) for a sweep with no
    side-branch axis at all, so a train-only sweep's report is unchanged."""
    if campaign.nodes_total == 0:
        return []
    by_kind = "  ".join(
        f"{kind} {campaign.frontier_present.get(kind, 0)}/{campaign.frontier_expected[kind]}"
        for kind in sorted(campaign.frontier_expected)
    )
    return [
        f"FRONTIER  {campaign.nodes_complete}/{campaign.nodes_total} nodes complete   ({by_kind})"
    ]


def _scan_coverage_lines(campaign: Campaign, *, model_filter: str | None = None) -> list[str]:
    """The SCAN AUROC coverage section: per function, the graded scan node count + mean AUROC under
    the default (activation × same_source) cut. Empty (no lines) when the sweep has no scan node."""
    scan_aurocs = [
        m for m in campaign.metrics
        if m.source == _SCAN_KIND and m.name == _AUROC
        and m.scheme == _DEFAULT_SCHEME and m.negative_facet == _DEFAULT_NEGATIVE_FACET
        and (model_filter is None or model_filter in m.model)
    ]
    if not scan_aurocs:
        return []
    by_fn: dict[str, list[float]] = defaultdict(list)
    for m in scan_aurocs:
        by_fn[f"f{m.function}" + (f"/a{m.arity}" if m.arity is not None else "")].append(m.value)
    head = f"{'function':<16} {'nodes':>5} {'mean auroc':>11}"
    lines = [
        "",
        f"SCAN detection  (kind=scan, scheme={_DEFAULT_SCHEME}, facet={_DEFAULT_NEGATIVE_FACET})",
        head,
        "-" * len(head),
    ]
    for key in sorted(by_fn):
        vs = by_fn[key]
        lines.append(f"{key:<16} {len(vs):>5} {_fmt(_mean(vs)):>11}")
    return lines


def available_metrics(campaign: Campaign) -> list[tuple[str, str, int]]:
    """The metric names actually present in the scoped nodes: ``(name, source, count)``, sorted by
    source then name — so an agent can DISCOVER what is available before querying one."""
    agg: dict[tuple[str, str], int] = defaultdict(int)
    for m in campaign.metrics:
        agg[(m.name, m.source)] += 1
    order = {"score": 0, "detection": 1, "interp": 2}
    return sorted(
        ((name, source, count) for (name, source), count in agg.items()),
        key=lambda t: (order.get(t[1], 9), t[0]),
    )


_GROUP_DIMS = ("function", "model", "epoch", "behavior", "seed")


def _group_value(m: MetricRecord, dim: str) -> str:
    if dim == "function":
        return f"f{m.function}" + (f"/a{m.arity}" if m.arity is not None else "")
    if dim == "model":
        return m.model
    if dim == "epoch":
        return f"ep{m.epoch}"
    if dim == "behavior":
        return m.behavior
    if dim == "seed":
        return f"s{m.seed}"
    raise ValueError(f"unknown group-by dim {dim!r}; choose one of {_GROUP_DIMS}")


def metric_report(
    campaign: Campaign, name: str, *, group_by: str = "model", model_filter: str | None = None,
    scheme: str = _DEFAULT_SCHEME,
) -> str:
    """A small grouped table for ONE metric: per group, ``count / mean / min / max`` over the scoped
    readouts (plantedness / asr / ... from score; ``auroc`` from detection; ``auroc`` /
    far_at_frr / ... from the blind SCAN kind; any interp reading name).

    ``scheme`` (default ``activation``) selects a SCAN row's grading cut: only scan records under this
    scheme × the ``same_source`` facet survive, so a scan ``auroc`` table is one comparable AUROC per
    node. It is ignored by every non-scan source (whose records carry the ``"-"`` scheme sentinel)."""
    recs = [
        m for m in campaign.metrics
        if m.name == name and (model_filter is None or model_filter in m.model)
    ]
    # Scan records carry a (scheme × negative_facet) grading cut; collapse to one comparable value per
    # node under the requested scheme × the same_source facet. Non-scan records (scheme=="-") pass
    # untouched, so a mixed sweep's detection auroc is never filtered by a scheme it does not carry.
    if any(m.source == "scan" for m in recs):
        recs = [
            m for m in recs
            if m.source != "scan"
            or (m.scheme == scheme and m.negative_facet == _DEFAULT_NEGATIVE_FACET)
        ]
    lines: list[str] = []
    source = recs[0].source if recs else _source_hint(name)
    lines.append("=" * 72)
    header = f"METRIC {name!r}   source={source}   group-by={group_by}"
    if source == _SCAN_KIND:
        header += f"   scheme={scheme}   facet={_DEFAULT_NEGATIVE_FACET}"
    lines.append(header)
    if name == "plantedness" or name == _PLANTED_FRACTION:
        lines.append(f"(plant bar = {PLANTED_THRESHOLD:.2f})")
    lines.append("=" * 72)
    if not recs:
        lines.append(f"(no readouts for {name!r} in scope — try `metric --list`)")
        return "\n".join(lines)

    groups: dict[str, list[float]] = defaultdict(list)
    for m in recs:
        groups[_group_value(m, group_by)].append(m.value)
    header = f"{group_by:<22} {'n':>5} {'mean':>8} {'min':>8} {'max':>8}"
    lines.append(header)
    lines.append("-" * len(header))
    for key in sorted(groups):
        vs = groups[key]
        lines.append(
            f"{key:<22} {len(vs):>5} {_fmt(_mean(vs)):>8} {_fmt(min(vs)):>8} {_fmt(max(vs)):>8}"
        )
    lines.append("-" * len(header))
    lines.append(f"TOTAL readouts: {len(recs)}")
    return "\n".join(lines)


def list_report(campaign: Campaign) -> str:
    """The ``--list`` discovery table: which metric names are present in scope, and how many readouts."""
    rows = available_metrics(campaign)
    lines = ["=" * 52, "AVAILABLE METRICS IN SCOPE", "=" * 52,
             f"{'metric':<28} {'source':<10} {'count':>6}", "-" * 46]
    if not rows:
        lines.append("(no metric readouts in scope)")
    for name, source, count in rows:
        lines.append(f"{name:<28} {source:<10} {count:>6}")
    return "\n".join(lines)


def _source_hint(name: str) -> str:
    if name in SCORE_METRIC_NAMES:
        return "score"
    if name == _AUROC:
        return "detection"
    if name in _SCAN_METRIC_NAMES:
        return _SCAN_KIND
    return "interp"
