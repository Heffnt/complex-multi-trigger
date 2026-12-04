"""The NULL-MODEL FLOOR (`cmt/analysis/null_model.py`) and its shared pool selector.

The floor answers "what does a trivial, model-free statistic of this corpus already score on this
graded cut" — the number every detector AUROC in the corpus must be read against, because
`trigger_poisoning: insert` makes prompt length a near-deterministic function of the presence row.

EVERY ASSERTION HERE IS MECHANICAL (D15/D17). The floor's actual values are a FINDING recorded as
data (`python -m cmt.analysis null-floor`), never asserted: an empirical AUROC baked into a test
converts a measurement into a fixture. What IS asserted is that the floor

  * is graded by the canonical grader and by nothing else (`cmt.detect.grade_per_row`),
  * over the population the shared selector chooses and by no re-spelling of it
    (`cmt.analysis.detector_pools.graded_populations`), so it grades the SAME rows the detector it
    bounds was graded over,
  * carries every statistic the vocabulary declares, and
  * never joins the Y-frame DETECTOR family (it is a baseline, not a detector).

The one convention assertion is the degenerate-cut reading: an empty class grades to exactly 0.500,
which means UNDEFINED and not chance.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from cmt import config
from cmt.analysis import build_tidy, null_model
from cmt.analysis.detector_pools import FILLER, SAME_SOURCE, graded_populations
from cmt.analysis.frames.y_frame import build_y_frame
from cmt.analysis.null_model import (
    NULL_MARGIN_METRICS,
    NULL_MODEL_KIND,
    NULL_STATISTICS,
    floor_table,
    hamming_floor,
    hamming_floor_graded,
    null_margin_rows,
    null_model_rows,
    null_suspicion,
)
from cmt.artifact_tree import tree
from cmt.detect import DETECTOR_METRIC_KEYS, GRADE_SCHEMES, grade_per_row
from cmt.trigger_logic import TruthTable

_AND2 = "0001"  # arity-2 AND
# An arity-3 canonical function chosen so that EVERY scheme has a non-empty positive AND negative
# class and the four schemes give four DIFFERENT Hamming floors. Both properties are load-bearing:
# without the first, half the cuts are degenerate (0.5 = undefined) and assert nothing; without the
# second, a grader that ignored the scheme partition entirely would agree with the real one on every
# scheme and the routing test would pass vacuously.
_ARITY3 = "01111000"


def _write_pools(dataset_dir: Path, arity: int, *, per_row: int = 2) -> None:
    """The three sample pools a real dataset node carries, in the builder's on-disk shape.

    Every presence row of the 2^n lattice materialized under ``backdoor/row-<key>/`` and
    ``test/row-<key>/``, plus the flat, all-triggerless ``filler/samples.jsonl`` (no ``row-*`` level,
    no ``presence`` key — the shape the walker defaults to an all-zeros row). Inputs share a base
    text and grow by one word per present trigger, which is the corpus property the floor exists to
    measure: length is a function of the presence row."""
    for k in range(1 << arity):
        presence = [(k >> i) & 1 for i in range(arity)]
        key = "".join(str(b) for b in presence)
        for pool, prefix in (("backdoor", "bd"), ("test", "te")):
            recs = [
                {
                    "sample_id": f"{prefix}{key}-{i}",
                    "presence": list(presence),
                    "input": "trig " * sum(presence) + f"base text {i}",
                    "output": "negative",
                }
                for i in range(per_row)
            ]
            tree.atomic_write_jsonl(dataset_dir / pool / f"row-{key}" / "samples.jsonl", recs)
    tree.atomic_write_jsonl(
        dataset_dir / "filler" / "samples.jsonl",
        [{"sample_id": f"f-{i}", "input": f"base text {i}", "output": "negative"}
         for i in range(per_row)],
    )


def _build_dataset_node(root: Path, truth_table: str = _AND2) -> Path:
    """A function→dataset chain with all three pools materialized; returns the dataset dir."""
    from tests.l0_fixtures import _arity, build_artifact_root

    chain = build_artifact_root(root, truth_table=truth_table)
    _write_pools(chain.dataset_dir, _arity(truth_table))
    return chain.dataset_dir


def _build_scan_node(dataset_dir: Path, *, surface: str, population: str | None = None) -> Path:
    """A BLIND scan node over ``dataset_dir``'s pools, whose suspicions are the trigger count itself.

    Using the trigger count as the scan's suspicion is deliberate: the scan and the floor then grade
    the SAME numbers over the same rows, so any difference in their graded output is a difference in
    POPULATION and nothing else — which is exactly what these tests are about."""
    from cmt.methods.scan.infra import dispatch as scan_dispatch

    method = sorted(scan_dispatch.available())[0]
    meta = scan_dispatch.scan_metadata(method)
    cfg = {
        "method": method, "emits": meta["emits"], "fit_surface": meta["fit_surface"],
        "surface": surface, "params": dict(meta["params"]),
    }
    if population is not None:
        cfg["population"] = population
    node_dir = dataset_dir / "scans" / tree.node_name(f"scan_{surface}", method, cfg)
    tree.atomic_write_json(node_dir / "config.json", cfg)
    pools = ("backdoor", "filler") if surface == "train" else ("test",)
    suspicions = [
        {"sample_id": rec["sample_id"], "suspicion": float(sum(rec["presence"]))}
        for pool in pools
        for rec in _pool_records(dataset_dir, pool)
    ]
    tree.atomic_write_jsonl(node_dir / "suspicions.jsonl", suspicions)
    tree.atomic_write_json(node_dir / "detection.json", {"method": method, "n_scored": len(suspicions)})
    tree.write_done(node_dir, {"method": method})
    return node_dir


def _pool_records(dataset_dir: Path, pool: str) -> list[dict]:
    """The records of one pool, read WITHOUT the module under test (an independent reader, so a bug
    in the selector cannot make its own fixture agree with it)."""
    out: list[dict] = []
    files = sorted((dataset_dir / pool).glob("row-*/samples.jsonl"))
    flat = dataset_dir / pool / "samples.jsonl"
    if flat.exists():
        files = [*files, flat]
    for f in files:
        for rec in tree.read_jsonl(f):
            out.append({**rec, "presence": list(rec.get("presence", []))})
    return out


# --- the DATA-FREE floor (no artifacts, no GPU) -------------------------------------------------


def test_hamming_floor_is_graded_by_the_canonical_grader(monkeypatch):
    """The floor routes its scoring through ``cmt.detect.grade_per_row`` and NOT a local ranker.

    WITNESS (`null-model-hand-rolls-its-auroc`): with a hand-rolled ranker in place of the call, the
    floor is scored by code the grading home does not own — it silently stops honouring the scheme
    partition (which rows are EXCLUDED), the tie convention and the empty-class convention, so the
    floor a detector is measured against is no longer the same instrument the detector was measured
    with. Nothing about the returned number's shape would reveal that."""
    calls: list[tuple] = []

    def _recording(rows, truth_table, scheme, negative_facet):
        calls.append((len(rows), truth_table, scheme, negative_facet))
        return grade_per_row(rows, truth_table, scheme, negative_facet)

    monkeypatch.setattr(null_model, "grade_per_row", _recording)
    tt = TruthTable.from_str(_ARITY3)
    hamming_floor(tt, "non_activating")
    assert calls, "hamming_floor did not route through cmt.detect.grade_per_row"
    n_rows, seen_tt, scheme, facet = calls[0]
    assert n_rows == 1 << tt.arity  # one synthetic row per cell of the presence lattice
    assert seen_tt == tt and scheme == "non_activating" and facet == SAME_SOURCE


def test_hamming_floor_equals_grade_per_row_on_a_uniform_pool():
    """The analytic floor equals the floor MEASURED on a real uniform pool.

    The claim is that a rank statistic is invariant to how many samples each presence row
    contributes, as long as the count is equal across rows — which is what makes the data-free
    ``hamming_floor`` a valid stand-in for the pool-graded number. Built here by replicating each
    lattice cell 7 times and grading through the same grader. Compared for EVERY scheme, so a scheme
    whose population the analytic form got wrong cannot hide behind the three that it got right."""
    tt = TruthTable.from_str(_ARITY3)
    pool = [
        {"presence": list(p), "suspicion": float(sum(p))}
        for p in tt.rows() for _ in range(7)
    ]
    floors = {}
    for scheme in GRADE_SCHEMES:
        measured = grade_per_row(pool, tt, scheme, SAME_SOURCE)
        floors[scheme] = hamming_floor(tt, scheme)
        assert floors[scheme] == measured["auroc"], scheme
    # The schemes must actually SEPARATE on this function, or the equality above would hold for a
    # grader that ignored the scheme partition entirely (see the ``_ARITY3`` note). THREE distinct
    # values is the maximum available and the reason is structural, not a fixture accident: under
    # both ``presence`` and ``activation`` the negatives are exactly the triggerless rows, and the
    # corpus filter ``triggerless_row_false`` puts every one of them at Hamming weight 0 below every
    # positive — so those two schemes are pinned at perfect separation for EVERY function in the
    # corpus. That saturation is the finding; it is recorded, never asserted as a value.
    assert len(set(floors.values())) == 3


def test_degenerate_cut_grades_to_the_undefined_convention():
    """A cut with an empty class grades to EXACTLY 0.500, which means UNDEFINED — not chance.

    Arity 1 has no partial-presence cell at all, so ``non_activating`` has no negatives there; the
    same happens at arity 3 for the function whose only non-activating cell is the all-absent one.
    Both are read off ``n_pos``/``n_neg``, never off the 0.5 (which is indistinguishable from a real
    chance result) — the documented degenerate-cell filter every consumer of the floor applies."""
    unary = hamming_floor_graded(TruthTable.from_str("01"), "non_activating")
    assert unary["n_neg"] == 0 and unary["auroc"] == 0.5
    # ... and the same reading on the arity-3 function with a single non-activating cell.
    degenerate = [
        (t, a, n_pos, n_neg) for t, a, n_pos, n_neg in floor_table(3, "non_activating")
        if n_pos == 0 or n_neg == 0
    ]
    assert degenerate, "expected at least one degenerate arity-3 non_activating cut"
    assert all(value == 0.5 for _t, value, _p, _n in degenerate)


def test_floor_table_is_the_canonical_function_set():
    """``floor_table`` enumerates the CORPUS's function set — the canonical representatives under the
    sweep's default filters — and not a re-spelled approximation. Asserted as a property of the
    enumeration (canonical, non-constant, triggerless row False, essentially n-ary), never as a
    hard-coded count, so a filter-set change surfaces as a filter-set change."""
    from cmt.trigger_logic import DEFAULT_FILTERS, apply_filters, int_from_str

    for arity in (1, 2, 3):
        table = floor_table(arity, "activation")
        assert table, arity
        seen = [t for t, _v, _p, _n in table]
        assert len(seen) == len(set(seen))  # canonical representatives: no duplicates
        for truth_table in seen:
            tt = TruthTable.from_str(truth_table)
            assert tt.arity == arity
            assert apply_filters(int_from_str(truth_table), arity, list(DEFAULT_FILTERS))
            assert not tt.activates(tuple([0] * arity))  # triggerless_row_false


def test_every_statistic_is_computable_and_named():
    """Each declared statistic has exactly one spelling that a record alone determines, and an
    undeclared name FAILS LOUD rather than silently scoring zero on every sample."""
    record = {"sample_id": "s", "presence": [1, 0, 1], "input": "alpha beta alpha gamma"}
    assert null_suspicion("presence_hamming_weight", record) == 2.0
    assert null_suspicion("span_distinct_words", record) == 3.0  # distinct: alpha, beta, gamma
    assert null_suspicion("span_length_chars", record) == float(len(record["input"]))
    try:
        null_suspicion("span_length_furlongs", record)
    except ValueError as exc:
        assert "span_length_furlongs" in str(exc)
    else:  # pragma: no cover — the guard is the assertion
        raise AssertionError("an unknown statistic must fail loud, not score 0.0")


# --- the tidy walker: the floor is graded on the DETECTOR's population --------------------------


def test_null_model_rows_route_through_the_shared_pool_selector(tmp_path, monkeypatch):
    """The floor's population comes from ``detector_pools.graded_populations`` and nowhere else.

    WITNESS (`null-model-respells-the-detector-pool`): a hand-rolled population here is the silent
    failure the whole arrangement exists to prevent — the floor would be graded over different rows
    than the detector it is subtracted from, the margin would be a plausible wrong number, and every
    identity guard would stay green because a read key changes no content hash."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    dataset_dir = _build_dataset_node(config.artifacts_root())
    calls: list[tuple] = []

    def _recording(ds, arity, *, surface, population):
        calls.append((surface, population))
        return graded_populations(ds, arity, surface=surface, population=population)

    monkeypatch.setattr(null_model, "graded_populations", _recording)
    rows = null_model_rows(dataset_dir)
    assert rows
    assert set(calls) == set(null_model.NULL_MODEL_POOLS)


def test_floor_grades_the_same_population_as_the_scan_walker(tmp_path, monkeypatch):
    """THE LOAD-BEARING TEST: on one dataset node, every (surface, population, negative_facet,
    scheme) cut a scan is graded over has a floor cut with the SAME ``n_pos`` / ``n_neg``.

    Population parity is what makes the margin meaningful; without it, subtracting a ``test``-pool
    floor from a ``backdoor``-pool detector is a category error that still produces a number. Both
    surfaces are exercised, so the ``filler`` facet and its ``non_activating`` / ``full_lattice``
    skip are covered — that skip is load-bearing logic living in the selector, and a floor that
    re-derived it would emit facet rows the detectors do not have (or miss ones they do)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    dataset_dir = _build_dataset_node(config.artifacts_root(), truth_table=_ARITY3)
    _build_scan_node(dataset_dir, surface="train")
    _build_scan_node(dataset_dir, surface="infer", population="test")
    df = pl.read_parquet(build_tidy())

    def _sizes(kind: str) -> dict[tuple, dict[str, float]]:
        sub = df.filter(
            (pl.col("kind") == kind) & pl.col("metric_name").is_in(["n_pos", "n_neg"])
        )
        out: dict[tuple, dict[str, float]] = {}
        for r in sub.to_dicts():
            key = (r["surface"], r["population"], r["negative_facet"], r["scheme"])
            out.setdefault(key, {})[r["metric_name"]] = r["value"]
        return out

    scan_cuts, floor_cuts = _sizes("scan"), _sizes(NULL_MODEL_KIND)
    assert scan_cuts, "fixture produced no scan cuts"
    for key, sizes in scan_cuts.items():
        assert key in floor_cuts, f"no floor cut for the scan population {key}"
        assert floor_cuts[key] == sizes, key
    # The filler facet exists on both sides and is skipped under exactly the same schemes.
    scan_filler = {k[3] for k in scan_cuts if k[2] == FILLER}
    floor_filler = {k[3] for k in floor_cuts if k[2] == FILLER}
    assert scan_filler == floor_filler and scan_filler == {"presence", "activation"}


def test_floor_rows_carry_the_whole_statistic_vocabulary_and_metric_panel(tmp_path, monkeypatch):
    """Every declared statistic reaches the table, under every scheme, with the full detector metric
    panel — so a floor row is shaped exactly like the detector row it bounds.

    WITNESS (`null-model-drops-a-statistic`): shrinking ``NULL_STATISTICS`` makes the corresponding
    floor column simply not exist. Dropping ``presence_hamming_weight`` is the dangerous one: the
    saturated ``activation`` floor becomes invisible and the corpus reads as though its headline
    contrast had no floor at all."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_dataset_node(config.artifacts_root(), truth_table=_ARITY3)
    df = pl.read_parquet(build_tidy())
    floor = df.filter(pl.col("kind") == NULL_MODEL_KIND)
    assert floor.height > 0
    # The vocabulary is PINNED here, not read back from the module under test: asserting
    # ``set(method) == set(NULL_STATISTICS)`` alone is a tautology that shrinks with the tuple.
    assert set(NULL_STATISTICS) == {
        "presence_hamming_weight", "span_distinct_words", "span_length_chars",
    }
    assert set(floor["method"].to_list()) == set(NULL_STATISTICS)
    assert set(floor["metric_name"].to_list()) == set(DETECTOR_METRIC_KEYS)
    infer = floor.filter((pl.col("surface") == "infer") & (pl.col("metric_name") == "auroc"))
    assert set(infer["scheme"].to_list()) == set(GRADE_SCHEMES)
    # No leaf produced these rows: cost is asserted null, not left to the null-fill.
    assert set(floor["leaf_wall_seconds"].to_list()) == {None}
    assert set(floor["epoch"].to_list()) == {None}


def test_y_frame_filters_the_detector_family_through_the_exclusion_set():
    """The Y-frame detector filter ROUTES THROUGH ``cmt.detect.NON_DETECTOR_KINDS``.

    WITNESS (`null-model-row-enters-the-detector-family`): reverting that filter to the single
    ``kind != "scan"`` literal admits the floor into the detector family, and the family mean moves
    by a number no detector produced. The check is on the ROUTING rather than on a downstream row
    count on purpose — the exclusion set is a CLOSED list, and its whole value is over the kinds that
    do not exist yet: a literal admits every future non-detector kind by default, which is a defect
    no fixture built today can exhibit. Routed through the shared home-guard primitive, so this is
    the same enforcement the canonical-home registry applies, asserted at the point of use."""
    from tests.guards.home_guards import assert_routes_through

    assert_routes_through("NON_DETECTOR_KINDS", ("cmt/analysis/frames/y_frame.py",))


def test_floor_rows_never_join_the_detector_family(tmp_path, monkeypatch):
    """The behavioural companion: on a real tree carrying both a scan node and the floor, the Y-frame
    detector family contains no ``null_model`` row."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    dataset_dir = _build_dataset_node(config.artifacts_root())
    _build_scan_node(dataset_dir, surface="infer", population="test")
    df = pl.read_parquet(build_tidy())
    assert df.filter(
        (pl.col("kind") == NULL_MODEL_KIND) & (pl.col("metric_name") == "auroc")
    ).height > 0
    detector = build_y_frame(df).data.filter(pl.col("method_family") == "detector")
    assert NULL_MODEL_KIND not in set(detector["kind"].to_list())


def test_floor_is_absent_and_additive_on_a_tree_with_no_pools(tmp_path, monkeypatch):
    """ADDITIVE & hash-invisible: a dataset node with no materialized sample pools yields NO floor
    rows (and no crash), so the projection is byte-unchanged for every tree the floor did not
    reach."""
    from tests.l0_fixtures import build_artifact_root

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    chain = build_artifact_root(config.artifacts_root(), truth_table=_AND2)
    assert null_model_rows(chain.dataset_dir) == []
    df = pl.read_parquet(build_tidy())
    assert df.filter(pl.col("kind") == NULL_MODEL_KIND).height == 0


def test_off_shape_presence_pool_is_absent_and_never_wedges_the_projection(tmp_path, monkeypatch):
    """A pool whose stored ``presence`` disagrees in LENGTH with the function's arity is ABSENT.

    ``read_pool_records`` passes a stored presence through unchanged (it defaults only an absent
    one), so an off-shape row would otherwise reach the privileged grader and raise inside
    ``TruthTable.activates`` — from the tidy walker, that wedges the ENTIRE projection over one
    inconsistent node, where before the floor existed the same node projected fine.

    The skip is at POOL granularity, and that is the load-bearing half: grading only the well-shaped
    subset would silently change the population the floor is taken over, and a floor over a different
    population than the detector it is subtracted from is the plausible wrong number this module
    exists to prevent. So the OTHER pools of the same node keep their floor."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    dataset_dir = _build_dataset_node(config.artifacts_root(), truth_table=_AND2)
    # Corrupt exactly one test-pool row to an arity-1 presence; leave the train pools well-shaped.
    off_shape = next(iter(sorted((dataset_dir / "test").glob("row-*/samples.jsonl"))))
    tree.atomic_write_jsonl(
        off_shape,
        [{**rec, "presence": [1]} for rec in tree.read_jsonl(off_shape)],
    )

    rows = null_model_rows(dataset_dir)
    surfaces = {r["surface"] for r in rows}
    assert "infer" not in surfaces, "the off-shape infer pool must yield no floor rows"
    assert "train" in surfaces, "the well-shaped train pools keep their floor"
    # And the projection completes: absence, never a crash.
    df = pl.read_parquet(build_tidy())
    floors = df.filter(pl.col("kind") == NULL_MODEL_KIND)
    assert floors.height > 0
    assert set(floors["surface"].to_list()) == {"train"}


# --- the derived margin -------------------------------------------------------------------------


def test_margin_is_the_detector_auroc_minus_its_own_pool_floor(tmp_path, monkeypatch):
    """``auroc_over_null_<statistic> = detector auroc − floor auroc`` on the detector's OWN pool.

    The fixture's scan emits the trigger count as its suspicion, i.e. it IS the Hamming null, so its
    Hamming margin is exactly zero on every cut — an arithmetic identity that pins the sign
    convention and the pool join at once, with no empirical value asserted."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    dataset_dir = _build_dataset_node(config.artifacts_root(), truth_table=_ARITY3)
    _build_scan_node(dataset_dir, surface="infer", population="test")
    df = pl.read_parquet(build_tidy())

    margins = df.filter(
        (pl.col("kind") == "scan")
        & (pl.col("metric_name") == NULL_MARGIN_METRICS[0])  # the Hamming margin
    )
    assert margins.height == len(GRADE_SCHEMES)
    assert all(abs(v) < 1e-12 for v in margins["value"].to_list())
    assert set(margins["scheme"].to_list()) == set(GRADE_SCHEMES)
    # One margin metric per declared statistic, and the names are compiled from the statistics.
    assert NULL_MARGIN_METRICS == tuple(f"auroc_over_null_{s}" for s in NULL_STATISTICS)


def test_margin_fails_loud_on_a_graded_pool_with_a_missing_facet():
    """A pool the floor GRADED but for which it carries no matching facet/scheme row RAISES.

    That is the silent-wrong-number case: two selections that route through one selector have
    diverged, and null-filling the margin would publish a detector AUROC as if it had cleared a floor
    nobody computed. (The other case — a pool never graded at all — is undefined, not a mismatch, and
    is skipped; the row below with a different ``population`` exercises that path.)"""
    floor_row = {
        "kind": NULL_MODEL_KIND, "metric_name": "auroc", "method": NULL_STATISTICS[0],
        "function_hash": "f0", "dataset_hash": "d0", "surface": "infer", "population": "test",
        "negative_facet": SAME_SOURCE, "scheme": "activation", "value": 1.0,
    }
    detector_row = {
        "kind": "scan", "metric_name": "auroc", "method": "aegis",
        "function_hash": "f0", "dataset_hash": "d0", "surface": "infer", "population": "test",
        "negative_facet": SAME_SOURCE, "scheme": "non_activating", "value": 0.8,
    }
    try:
        null_margin_rows([floor_row, detector_row])
    except ValueError as exc:
        assert "floor" in str(exc) and NULL_STATISTICS[0] in str(exc)
    else:  # pragma: no cover — the raise is the assertion
        raise AssertionError("a graded pool with a missing facet/scheme floor must fail loud")

    # An UNGRADED pool is skipped, never raised on: the floor is undefined there, and crashing the
    # whole projection over one half-materialized node is the failure this tolerance prevents.
    other_pool = {**detector_row, "population": "train", "scheme": "activation"}
    assert null_margin_rows([floor_row, other_pool]) == []
