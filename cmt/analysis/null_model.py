"""The NULL MODEL: what a trivial, model-free statistic of the corpus itself already scores.

Every detector AUROC in this corpus is read as evidence that a method DETECTED something. That
reading is only available above a floor, and this corpus has one — a large one — that no method
produces and that costs nothing to compute.

**The mechanism.** ``trigger_poisoning: insert`` ADDS words. A presence row ``000`` carries zero
inserted trigger words, ``111`` carries three, and whether the backdoor activates is a boolean
function of that row. So two statistics that never see the victim, never see the boolean function,
and never see a model at all are already informative about the label:

  * the presence row's **Hamming weight** (how many trigger words were inserted), and
  * the prompt's **span length** (a noisy realization of the same thing — the held-out pools share
    their base texts across every presence row, so the length difference between two rows IS the
    inserted words).

Under the ``activation`` contrast (triggerless negatives vs activating positives) the corpus filter
``triggerless_row_false`` guarantees the all-absent row never activates, so every positive carries
weight >= 1 and every negative carries weight 0: **perfect separation, analytically, for every
function in the corpus.** Under ``non_activating`` (partial negatives vs activating positives) the
floor is a per-function constant that ranges the whole interval and is manifestly a function of the
trigger expression's structure — which is the same axis the complexity→detectability correlation is
measured along. Both facts are recorded as DATA by this module (D15/D17); neither is asserted by a
test, and reading them is the point.

**What this module is.** A PROJECTED, hash-invisible read, the same posture as
:mod:`cmt.analysis.presence_cells`: it opens the dataset node's already-written sample pools, mints
no node, enters no content hash, and stores nothing back. It emits tidy rows shaped exactly like a
graded detector's, stamped ``kind="null_model"``, so a floor sits beside the detector series it
bounds in the one long table and can be co-plotted, grouped and joined with no bespoke reader.

**It is NOT the chance control.** ``cmt.emits``' ``null_control`` (the interp Measurement's mandatory
companion) and the ``identity_*`` recipes (``IdentityScan`` / ``IdentityDetector`` /
``IdentityMeasurement`` / ``IdentityOptimizer``) are CHANCE floors: a constant suspicion, AUROC 0.5
by construction, answering "is this pipeline wired up". The null model is an ABOVE-chance CORPUS
ARTIFACT floor: a real, informative statistic that requires no method. A detector at 0.97 has
cleared the chance control and may still be strictly below the null model. The two are different
objects and the vocabulary statute (``tests/guards/vocabulary.py``, concept
"detection floor") holds them apart.

**Where the numbers come from, and where they do not.**

  * :func:`hamming_floor` is DATA-FREE — a pure function of the truth table, computable with no
    artifact tree, no GPU, and no cluster. ``python -m cmt.analysis null-floor`` prints it for every
    canonical function of an arity in under a second. Run that FIRST; it needs nothing.
  * :func:`null_model_rows` needs the dataset nodes (their per-row ``samples.jsonl``), which live on
    the cluster. It is CPU-only, model-free and takes seconds per dataset node. THE ONE COMMAND,
    where the data lives::

        PYTHONPATH=. python -m cmt.analysis tidy --arity-max 3

    i.e. the ordinary tidy rebuild — the walker below is wired into ``tidy.collect_rows``, so the
    floor rows appear in ``tidy.parquet`` beside every detector row with no separate pass. Nothing
    else changes: on a tree whose dataset nodes have no readable pools this returns ``[]`` and the
    projection is byte-unchanged.

**The margin.** :func:`null_margin_rows` derives ``auroc_over_null_<statistic> = detector auroc −
floor auroc`` for every detector row whose graded population this module also graded, joined on the
POOL coordinates (function, dataset, surface, population, negative_facet, scheme) and not merely on
the cell. Subtracting a ``test``-pool floor from a ``backdoor``-pool detector is a category error
that produces a plausible number, so the join keys on the pool and FAILS LOUD when a joinable
detector row has no floor — a silently-absent floor reads as "no artifact", the worst answer
available.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from cmt.analysis import tidy_schema
from cmt.analysis.detector_pools import (
    POOL_BY_KIND,
    SAME_SOURCE,
    GradedPopulation,
    graded_populations,
)
from cmt.analysis.drops import DEFENSE_NONE
from cmt.artifact_tree import nav, tree
from cmt.detect import DETECTOR_METRIC_KEYS, GRADE_SCHEMES, grade_per_row
from cmt.trigger_logic import TruthTable

# The tidy ``kind`` a null-model row is stamped with — the value ``cmt.detect.NON_DETECTOR_KINDS``
# excludes from the Y-frame detector family. Spelled once, here, beside the rows that carry it.
NULL_MODEL_KIND = "null_model"

# THE STATISTICS, and the whole vocabulary of them. Each is a number computable from ONE scored
# record with no model, no victim and no knowledge of the boolean function:
#
#   * ``presence_hamming_weight`` — how many trigger words the build inserted into this sample
#     (``sum(presence)``). The NOISELESS ceiling of the length family: it is what a length statistic
#     is a noisy measurement OF, so reporting both brackets the floor from above and below.
#   * ``span_distinct_words``     — the size of the sample's DISTINCT word set, via the ONE homed
#     document-frequency tokenizer the whole lexical-label scan family shares
#     (``cmt.methods.scan.infra.tokenize._tokenize``). Spelled as the DISTINCT-token count and named
#     so, rather than as a raw word count, because the alternative is a second bare-word regex in
#     the tree — and this unit is precisely what the co-occurrence papers' statistics see. It is
#     INSENSITIVE to a repeated insertion by construction; ``span_length_chars`` is not, which is
#     why the family carries both.
#   * ``span_length_chars``       — ``len(input)``. Tokenizer-free, duplicate-sensitive, and the one
#     member of the family that involves no lexical convention at all.
#
# Shrinking this tuple is the silent failure to guard against: drop ``presence_hamming_weight`` and
# the saturated ``activation`` floor simply stops being computed, so the corpus reads as if it had
# no floor at all.
NULL_STATISTICS: tuple[str, ...] = (
    "presence_hamming_weight",
    "span_distinct_words",
    "span_length_chars",
)

# The derived margin metric names — COMPILED from :data:`NULL_STATISTICS` so a new statistic gets its
# margin row for free and the two lists cannot drift. ``*_over_null`` rather than ``*_drop``: the
# ``*_drop = before − after`` convention (vocabulary C2) names a BEFORE/AFTER intervention delta on
# one series, and this is a contrast between two different series measured at the same time.
NULL_MARGIN_METRICS: tuple[str, ...] = tuple(f"auroc_over_null_{s}" for s in NULL_STATISTICS)

# The (surface, population) pools the floor is computed on — the pools the corpus's detectors are
# actually graded over: ``train`` covers the poison-set surface (``scan_train``, and the poison-set
# defense detectors), ``infer``/``test`` covers the input surface (``scan_infer``, every probe and
# optimizer, and the info-tier defense detectors). Each expands through
# :func:`cmt.analysis.detector_pools.graded_populations` into its facets, so the floor's facet set is
# the detectors' facet set by construction and never a second spelling of it.
# (Since 2026-08-15 the ``train`` entry also covers any PROBE declaring the ``train_contaminated``
# scored surface — the designed-regime spectral probes. The floor was already graded there, which is
# why that half of the read-side change needed no work here: the pools are listed by COORDINATE, not
# by which kinds happen to reach them.)
NULL_MODEL_POOLS: tuple[tuple[str, str], ...] = (("train", "-"), ("infer", "test"))

# The ``metric_name`` whose value the margin is taken over. Sourced BY POSITION from the detector
# metric-name SSOT rather than re-spelled — the same discipline the tidy projection uses.
_AUROC = DETECTOR_METRIC_KEYS[0]
_N_POS = DETECTOR_METRIC_KEYS[3]
_N_NEG = DETECTOR_METRIC_KEYS[4]


def null_suspicion(statistic: str, record: dict[str, Any]) -> float:
    """The value of ``statistic`` on one scored ``record`` — the ONE spelling of each trivial statistic.

    ``record`` is a dataset sample as written by the build (``sample_id`` / ``input`` / ``output`` /
    ``presence`` / ``meta``), already presence-normalized by
    :func:`cmt.analysis.detector_pools.read_pool_records`.

    THE MODEL-FREE CLAIM IS LOAD-BEARING, so the word statistic routes through the homed
    document-frequency tokenizer and never a model tokenizer: the moment a tokenizer is loaded, "the
    control is free and needs no model" stops being true and the floor stops being a floor. The
    import is deferred so :func:`hamming_floor` and the ``null-floor`` CLI stay importable with no
    method-layer dependency at all (the ``analysis -> methods.scan`` edge is sanctioned; paying for
    it on a path that does not use it is not).

    Length is measured on the ``input`` field, while the victim is shown ``input + "\\n\\n"``
    (``cmt.engine.capture`` ``raw_prompt``). That is a CONSTANT offset on every sample, so it cannot
    move a rank statistic — recorded here rather than left for a reader to wonder about."""
    if statistic == "presence_hamming_weight":
        return float(sum(record["presence"]))
    if statistic == "span_distinct_words":
        from cmt.methods.scan.infra.tokenize import _tokenize

        return float(len(_tokenize(str(record.get("input", "")))))
    if statistic == "span_length_chars":
        return float(len(str(record.get("input", ""))))
    raise ValueError(
        f"unknown null statistic {statistic!r}; expected one of {NULL_STATISTICS}"
    )


def hamming_floor_graded(truth_table: TruthTable, scheme: str) -> dict[str, Any]:
    """The DATA-FREE Hamming-weight floor on one function × scheme — the full graded panel.

    A pure function of the truth table: it synthesizes ONE row per cell of the 2^n presence lattice,
    gives each the suspicion a detector-that-counts-inserted-words would emit (``sum(presence)``),
    and grades it through the ONE grader (:func:`cmt.detect.grade_per_row`) — never a local ranker,
    so the floor and the detectors it bounds are scored by the same code under the same tie and
    empty-class conventions.

    **Why one row per lattice cell is the right population.** AUROC is a RANK statistic, so it is
    invariant to how many samples each row contributes as long as the counts are equal within the
    contrasted classes. The corpus's two row distributions (``uniform``: every row equal;
    ``balanced``: the activating group and the non-activating group each split half the budget) are
    both of that shape up to integer rounding, so the analytic floor and the floor measured on real
    pools agree to ~1e-3. Where the real pools are wanted, :func:`null_model_rows` grades them
    directly.

    Returns ``grade_per_row``'s dict (``auroc`` / ``n`` / ``n_pos`` / ``n_neg`` / ``far_at_frr`` /
    ``poison_recall_at_budget``). READ ``n_pos`` / ``n_neg``: a degenerate cut (either class empty —
    arity-1 under ``non_activating``, and several arity-2/3 functions) grades to exactly 0.500 by the
    :func:`cmt.detect.auroc` convention, which means UNDEFINED and not chance.

    OPERATING-POINT CAVEAT, recorded because the panel makes all five numbers look equally readable:
    the Hamming statistic takes only ``arity + 1`` distinct values, so ``far_at_frr`` and
    ``poison_recall_at_budget`` are dominated by ties (AUROC's rank convention handles ties; those
    two index a sorted array with no tie handling). Read ``auroc``."""
    rows = [
        {"presence": list(p), "suspicion": float(sum(p))} for p in truth_table.rows()
    ]
    return grade_per_row(rows, truth_table, scheme, SAME_SOURCE)


def hamming_floor(truth_table: TruthTable, scheme: str) -> float:
    """The DATA-FREE Hamming-weight floor AUROC — :func:`hamming_floor_graded`'s headline number.

    0.500 is AMBIGUOUS here (genuine chance vs an empty class); take ``hamming_floor_graded`` and
    check ``n_pos``/``n_neg`` wherever that distinction matters."""
    return float(hamming_floor_graded(truth_table, scheme)["auroc"])


def _null_common(dataset_dir: Path, tt: TruthTable) -> dict[str, Any]:
    """The identity columns a null-model row carries — the dataset-scoped, off-chain shape.

    Deliberately mirrors ``tidy._detector_common``'s column set for a scan (a floor must join a scan
    row on every identity column, or the margin cannot be taken), with THREE differences that are
    each a statement rather than an omission:

      * ``kind`` is :data:`NULL_MODEL_KIND` (not a detector — :data:`cmt.detect.NON_DETECTOR_KINDS`);
      * there are no ``scan.*`` raw columns, because no node produced this row; and
      * the cost columns are asserted null rather than left to the null-fill: no leaf ran, so this is
        null-by-assertion (the walker considered cost) and not null-by-omission (a real node's cost
        silently missing), which are indistinguishable in the parquet.
    """
    # The tidy row-assembly helpers this row must match COLUMN FOR COLUMN, imported from the module
    # that owns them rather than re-spelled here: the hash extractor, the behavior's distinguishing
    # phrase, the no-leaf cost sentinel. A second spelling of any of them changes no content hash, so
    # a floor row that silently stopped matching a scan row's columns would still project cleanly and
    # only fail at the margin join. The import is deferred because ``tidy`` imports THIS module.
    from cmt.analysis.tidy import (
        _NO_LEAF_BUILD,
        _NO_LEAF_COST,
        _distinguishing_phrase,
        _hash_of,
    )

    function_dir = nav.function_dir_of(dataset_dir)
    fn_cfg = tree.read_config(function_dir)
    ds_cfg = tree.read_config(dataset_dir)
    return {
        **tidy_schema.denormalize("function", fn_cfg),
        **tidy_schema.denormalize("dataset", ds_cfg),
        "function_hash": _hash_of(function_dir.name),
        "dataset_hash": _hash_of(dataset_dir.name),
        # Off-chain: the floor binds to the DATASET, like a scan — no training / epoch / inference /
        # scoring coordinates exist for it.
        "training_hash": "-", "epoch": None, "inference_hash": "-", "scoring_hash": "-",
        "truth_table": fn_cfg["truth_table"],
        "arity": tt.arity,
        "target_phrase": _distinguishing_phrase(ds_cfg["target_poisoning"]),
        "seed": f"{int(ds_cfg.get('seed', 0))}/-/-",
        "defense": DEFENSE_NONE, "pair_key": "-", "corpus": "-", "twin_hash": "-",
        "kind": NULL_MODEL_KIND,
        "reference_model": "-",
        "layer": "-", "tt_row": "-",
        **_NO_LEAF_COST,
        **_NO_LEAF_BUILD,
    }


def _graded_rows(
    common: dict[str, Any], tt: TruthTable, pop: GradedPopulation, statistic: str
) -> list[dict[str, Any]]:
    """Grade ONE (population × statistic) into the full per-scheme metric panel of tidy rows.

    Routed through ``tidy._detector_graded_rows`` — the same emitter every real detector's rows come
    out of — so the metric panel is :data:`cmt.detect.DETECTOR_METRIC_KEYS` and never a re-spelled
    list, and the floor's rows are byte-shaped like the rows they bound. Deferred import: ``tidy``
    imports THIS module."""
    from cmt.analysis.tidy import _detector_graded_rows

    suspicion_rows = [
        {"suspicion": null_suspicion(statistic, rec), "presence": rec["presence"]}
        for rec in pop.records
    ]
    base = {
        **common,
        "method": statistic,
        "surface": pop.surface,
        "population": pop.population,
    }
    rows: list[dict[str, Any]] = []
    for scheme in pop.schemes:
        rows.extend(
            _detector_graded_rows(base, tt, suspicion_rows, scheme, pop.negative_facet)
        )
    return rows


def null_model_rows(dataset_dir: Path) -> list[dict[str, Any]]:
    """The null-model floor rows for ONE dataset node — the tidy walker.

    Reads the node's already-written sample pools through the shared selector
    (:func:`cmt.analysis.detector_pools.graded_populations`), so the floor is graded on EXACTLY the
    populations and negative facets the detectors on this node are graded on — including the
    ``filler``-facet skip under ``non_activating`` / ``full_lattice``, which the selector owns. A
    hand-rolled second population here is the silent failure this whole arrangement exists to
    prevent: the floor would be graded on a different pool than the detector it is subtracted from,
    the margin would be a plausible wrong number, and every identity guard would stay green.

    Emits one metric panel per (pool × facet × scheme × statistic), stamped ``method`` = the
    statistic's name so the floors sit in the table exactly like method series.

    GRACEFUL ABSENCE: a dataset node with no readable pools (or an unreadable/off-shape config)
    yields ``[]`` — the projection is byte-unchanged for a tree that has none. A pool whose stored
    ``presence`` rows disagree in LENGTH with the function's arity is absent under the same rule (see
    the guard in the body): the node is internally inconsistent, and the floor is either graded over
    exactly the detector's population or not emitted at all."""
    try:
        fn_cfg = tree.read_config(nav.function_dir_of(dataset_dir))
        tt = TruthTable.from_str(fn_cfg["truth_table"])
    except (KeyError, ValueError, OSError):
        return []
    common = _null_common(dataset_dir, tt)
    rows: list[dict[str, Any]] = []
    for surface, population in NULL_MODEL_POOLS:
        for pop in graded_populations(
            dataset_dir, tt.arity, surface=surface, population=population
        ):
            if not pop.records:
                continue  # a pool this node never materialized — absent, never a fabricated 0.5
            if any(len(rec["presence"]) != tt.arity for rec in pop.records):
                # OFF-SHAPE NODE: a stored presence row whose length disagrees with the function's
                # arity. `read_pool_records` passes a stored presence through unchanged (it only
                # defaults an ABSENT one), so such a row reaches the privileged grader and
                # `TruthTable.activates` raises — which, from inside the tidy walker, wedges the
                # ENTIRE projection over one inconsistent node. Absent instead, at POOL granularity:
                # grading only the well-shaped subset would silently change the population the floor
                # is taken over, and a floor over a different population than the detector it is
                # subtracted from is exactly the plausible wrong number this module exists to
                # prevent. The detector rows on this pool then find no floor and are skipped by
                # `null_margin_rows` (undefined, not a mismatch) rather than raising.
                continue
            for statistic in NULL_STATISTICS:
                rows.extend(_graded_rows(common, tt, pop, statistic))
    return rows


def _floor_key(row: dict[str, Any], statistic: str) -> tuple[Any, ...]:
    """The POOL-scoped margin join key. Keyed on the pool coordinates and not merely on the cell:
    subtracting a ``test``-pool floor from a ``backdoor``-pool detector's AUROC is a category error
    that produces a plausible number."""
    return (
        row.get("function_hash"), row.get("dataset_hash"),
        row.get("surface"), row.get("population"), row.get("negative_facet"),
        row.get("scheme"), statistic,
    )


def _detector_pool_coords(row: dict[str, Any]) -> tuple[str, str] | None:
    """The ``(surface, population)`` a detector row was graded on, or ``None`` if it cannot be known.

    **A row that CARRIES its coordinates is believed.** A ``scan`` row always has, and since
    2026-08-15 so does an epoch-scoped blind row whose recipe DECLARED its scored surface (the
    designed-regime spectral probes): the tidy walker stamps the pair it actually graded against, so
    reading it back here joins on the walker's own answer instead of deriving it a second time.

    **A row that carries neither falls back to the per-kind default** — what every ``probe`` /
    ``optimize`` row does today: the walker chose the pool from
    :data:`cmt.analysis.detector_pools.POOL_BY_KIND` and the tidy schema has no column for it, so the
    population is recovered from that ONE home rather than re-spelled ``"test"`` here. Ordering the
    branches this way (columns first, kind default second) is what makes the change additive — a
    legacy probe row carries no coordinates and takes the identical path it always took.

    ``None`` for every kind whose graded population is not establishable either way: a ``defense``
    terminal detector SELF-grades (its ``detection.json`` carries a precomputed auroc, its tidy row
    carries ``scheme="-"``), so there is no scheme and no pool to join on. Those rows are left out of
    the margin — deliberately, and filed as ledger debt — rather than joined against a guessed pool."""
    kind = str(row.get("kind") or "")
    surface, population_col = row.get("surface"), row.get("population")
    if isinstance(surface, str) and isinstance(population_col, str):
        return surface, population_col
    if kind == "scan":
        return None  # a scan with no coordinate columns is off-shape; never guess one for it
    population = POOL_BY_KIND.get(kind)
    if population is None:
        return None
    return "infer", population


def null_margin_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Derive ``auroc_over_null_<statistic> = detector auroc − floor auroc`` (the derived family).

    Follows the ``defense_drop_rows`` / ``twin_join_rows`` / ``ppl_rows`` precedent: a read-time
    self-join over the collected rows, never stored, appended at the end of ``tidy.collect_rows``.
    Each margin row reuses the DETECTOR's row as its column base, so it carries every identity column
    that row carried and only ``metric_name`` / ``value`` are overridden.

    ADDITIVE & hash-invisible: it returns ``[]`` when no ``null_model`` row is present (every
    existing sweep), so the tidy output is byte-unchanged for a tree the floor did not reach.

    **WHERE IT FAILS LOUD, and where it does not — the distinction is the whole point.** The silent
    wrong number this join exists to prevent is a POOL MISMATCH: a floor graded on one population
    subtracted from a detector graded on another yields a plausible, meaningless margin. So when the
    floor DID grade this detector's ``(function, dataset, surface, population)`` but carries no row at
    its ``(negative_facet, scheme, statistic)``, that is a bookkeeping divergence between two things
    that route through one selector, and it RAISES. When the pool itself was never graded — the
    dataset node has no such sample pool on disk at all — the margin is simply not defined and the row
    is skipped, the same tolerance the walker already extends to a half-materialized node (a crash
    there would wedge every readout tree-wide over one incomplete node). Rows whose pool cannot be
    established from the row at all (:func:`_detector_pool_coords`) are skipped, never guessed."""
    floors: dict[tuple[Any, ...], float] = {}
    graded_pools: set[tuple[Any, ...]] = set()
    for r in rows:
        if r.get("kind") != NULL_MODEL_KIND or r.get("metric_name") != _AUROC:
            continue
        graded_pools.add(
            (r.get("function_hash"), r.get("dataset_hash"), r.get("surface"), r.get("population"))
        )
        value = r.get("value")
        if value is not None:
            floors[_floor_key(r, str(r.get("method")))] = float(value)
    if not floors:
        return []

    out: list[dict[str, Any]] = []
    for r in rows:
        kind = r.get("kind")
        if kind == NULL_MODEL_KIND or r.get("metric_name") != _AUROC:
            continue
        if r.get("scheme") not in GRADE_SCHEMES:
            continue
        coords = _detector_pool_coords(r)
        if coords is None:
            continue
        surface, population = coords
        detector_auroc = r.get("value")
        if detector_auroc is None:
            continue
        if (r.get("function_hash"), r.get("dataset_hash"), surface, population) not in graded_pools:
            continue  # this pool has no floor at all — undefined, not a mismatch (see the docstring)
        # A row that NAMES its negative facet keeps it; the ``"-"`` a facet-less blind epoch detector
        # carries means "one pool, no facet split" and joins the ``same_source`` floor. Written as a
        # test on the VALUE rather than on the kind because since 2026-08-15 a probe row can carry a
        # real facet too (a declared train-surface probe is graded over the same
        # ``same_source``/``filler`` pair a train-surface scan is), and forcing those onto
        # ``same_source`` would subtract the same-source floor from the filler cut — a plausible,
        # meaningless margin of exactly the kind this join exists to refuse.
        row_facet = r.get("negative_facet")
        keyed = {
            **r, "surface": surface, "population": population,
            "negative_facet": row_facet if row_facet not in (None, "-") else SAME_SOURCE,
        }
        for statistic, metric_name in zip(NULL_STATISTICS, NULL_MARGIN_METRICS):
            key = _floor_key(keyed, statistic)
            if key not in floors:
                raise ValueError(
                    f"null_margin_rows: the null model GRADED this detector's pool "
                    f"(surface={surface!r}, population={population!r}) but carries no {statistic!r} "
                    f"floor at {key!r} — a divergence between two selections that route through one "
                    f"selector (detector row: kind={kind!r}, method={r.get('method')!r}, "
                    f"scheme={r.get('scheme')!r}, facet={r.get('negative_facet')!r}). Either the "
                    "floor's facet/scheme set drifted from cmt.analysis.detector_pools, or a "
                    "statistic was dropped from NULL_STATISTICS. Silently null-filling here would "
                    "publish a detector AUROC as if it had cleared a floor nobody computed."
                )
            out.append({
                **r, "metric_name": metric_name,
                "value": float(detector_auroc) - floors[key],
            })
    return out


def floor_table(arity: int, scheme: str) -> list[tuple[str, float, int, int]]:
    """``(truth_table, floor_auroc, n_pos, n_neg)`` per CANONICAL function of ``arity`` under ``scheme``.

    The corpus's canonical function set, reproduced through the ONE enumeration + filter home
    (``cmt.trigger_logic``) under the sweep's default filters — ``non_constant``,
    ``triggerless_row_false``, ``essentially_n_ary``, ``p_equivalence`` — so the table is the a123
    function set and not a re-spelled approximation of it. DATA-FREE: no artifact tree, no GPU.

    Capped at arity 4 (65,536 candidates, seconds): the scan is over 2^(2^n) truth-table integers, so
    arity 5 is 2^32 and would hang rather than answer. The corpus is arity 1-3.
    """
    from cmt.trigger_logic import DEFAULT_FILTERS, apply_filters

    if not 1 <= arity <= 4:
        raise ValueError(
            f"floor_table: arity must be 1..4 (the enumeration is 2^(2^arity)), got {arity}"
        )
    out: list[tuple[str, float, int, int]] = []
    for tt_int in range(1 << (1 << arity)):
        if not apply_filters(tt_int, arity, list(DEFAULT_FILTERS)):
            continue
        tt = TruthTable.from_int(tt_int, arity)
        graded = hamming_floor_graded(tt, scheme)
        out.append(
            (tt.truth_table, float(graded["auroc"]), int(graded[_N_POS]), int(graded[_N_NEG]))
        )
    return out
