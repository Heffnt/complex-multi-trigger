"""The terminal-detection -> tidy projection (`_rows_for_detection` and `_rows_for_probe`).

Covers the two sibling terminal-detection kinds, which grade DIFFERENTLY because their access differs:
the DEFENSE terminal detector (`kind=="defense"`, clibe/identity_detector) is NOT blind — it
self-grades and writes a precomputed `auroc` to `detection.json`, which `_rows_for_detection` reads
back via the typed `DetectionResult` contract; the EPOCH-scoped victim-observing PROBE
(`kind=="probe"`, confguard/identity_probe) IS blind — its leaf writes only per-sample
`suspicions.jsonl` + an auroc-FREE aggregate, so `_rows_for_probe` GRADES it at analysis (joining each
suspicion back to the epoch's `test/` presence, one cut per GRADE SCHEME the population selector
declares — since 2026-08-14; it used to hard-stamp `activation` alone, whose null floor is saturated
at 1.000, which is why the `non_activating` contrast a conjunctive-trigger question is asked at was
unreachable for every probe in the tree). Includes a REAL leaf->walker
end-to-end test (run `stages.probe`, then the walker) so this blind-vs-self-graded contract mismatch
cannot regress. Also covers the Y-frame discriminator: `_build_detector` must read BOTH
terminal-detection kinds (`kind in {"defense", "probe"}`) and never a `kind=="scan"` auroc row (a
different method_family entirely: model-less, dataset-scoped)."""
from __future__ import annotations

from cmt import emits
from pathlib import Path

import polars as pl
import pytest

from cmt import config
from cmt.artifact_tree import tree
from cmt.analysis import build_tidy
from cmt.analysis.frames.y_frame import build_y_frame
from cmt.analysis.friendly import with_friendly_names


def _build_detector_node(
    root: Path, *, method: str = "confguard", truth_table: str = "0001",
    auroc: float = 0.99135, n: int = 200, n_activating: int = 100,
    extra: dict | None = None,
) -> None:
    """A ``detection``-emitting defense node beside its scored baseline (no re-eval child, because
    ``detection`` is not in ``emits.REEVALUATED``).

    Builds the function->...->epoch chain via the shared L0 fixture, then a
    ``detection+...`` node (§4.2 made the dir token the bare ``emits`` value) carrying a
    ``detection.json`` in the ``{method, auroc, n, n_activating, **extra}`` shape
    ``cmt.detect.score_detector.emit_score_detector`` writes (the real on-disk shape for
    confguard/clibe/mad_quirky/identity_detector).

    **This fixture is deliberately PRE-M3 — it writes no ``auprc``**, which the emitter has appended
    since 2026-08-17 (R8). Keeping it that way makes every test built on it a live check that the
    tidy walker still reads a node minted before the field existed: the ``auprc`` row must come out
    with a null value rather than crashing or fabricating one. A test that wants the field present
    passes it through ``extra``."""
    from cmt.config_levels import DefenseCfg
    from cmt.methods.defenses import dispatch
    from tests.l0_fixtures import build_artifact_root

    chain = build_artifact_root(root, truth_table=truth_table)
    meta = dispatch.metadata(method)
    assert meta["emits"] == emits.DETECTION and emits.reevaluated(meta["emits"]) is False
    defense_cfg: DefenseCfg = {
        "method": method, "emits": meta["emits"], "params": dict(meta["params"]),
    }
    defense_dir = chain.defenses_dir / tree.node_name(meta["emits"], method, defense_cfg)
    tree.atomic_write_json(defense_dir / "config.json", defense_cfg)
    detection = {"method": method, "auroc": auroc, "n": n, "n_activating": n_activating}
    if extra:
        detection.update(extra)
    tree.atomic_write_json(defense_dir / "detection.json", detection)
    tree.write_done(defense_dir, {"method": method, "emits": meta["emits"]})


def _build_probe_node(
    root: Path, *, method: str = "confguard", truth_table: str = "0001",
    n_activating: int = 3, n_nonactivating: int = 3, n_partial: int = 0,
    separable: bool = True, params: dict | None = None,
) -> Path:
    """An EPOCH-scoped, victim-OBSERVING PROBE node in its REAL BLIND leaf shape (scan -> probe -> defense).

    A probe is BLIND like a scan (UNLIKE a defense terminal detector): its leaf writes ONLY per-sample
    ``suspicions.jsonl`` + an auroc-FREE aggregate (``{method, n_scored}``); it never sees ``presence``,
    so it CANNOT write an auroc. The single AUROC is computed at ANALYSIS by joining each scored
    sample back to its privileged ground-truth presence. So this fixture materializes the two on-disk
    facts the analysis walker needs — never a fabricated auroc (the old defense-detector-shaped
    fixture, which masked the walker's crash):

      * a held-out ``test/`` row-grid whose ``sample_id``s are presence-joinable: ``n_activating``
        all-ones rows (activating under the arity-2 AND ``0001``) + ``n_nonactivating`` all-zeros
        (triggerless) rows + ``n_partial`` PARTIALLY-triggered rows (``1 0 …``: some trigger present,
        the function does not activate — the negatives the ``non_activating`` cut contrasts against,
        and the only cell that makes that cut non-degenerate); and
      * a ``probes/probe+…`` node carrying ``suspicions.jsonl`` (``separable`` → activating samples
        get high suspicion, partial middling, triggerless low ⇒ analysis auroc 1.0 under every
        scheme; else a constant ⇒ chance 0.5) plus an auroc-FREE ``detection.json``
        (``{method, n_scored}`` — the EXACT auroc-free aggregate ``cmt.detect.write_detection``
        writes for the blind probe leaf).

    Its method is resolved through the PROBE dispatch (``probe_metadata``); NOT a defense (no
    ``defenses/`` group dir, no defense config). Returns the probe node dir.

    ``params`` overlays the recipe's registry defaults exactly as a sweep's ``{name, params}`` axis
    entry does (``expand._method_axis_entry`` -> ``materialize_probe_method``), so a caller can
    materialize TWO param VARIANTS of one method — two distinct content-addressed nodes under one
    cell, which is what ``mad_quirky``'s ``score: mahalanobis`` / ``lof`` axis produces on disk.
    """
    from cmt.detect import write_detection
    from cmt.methods.probe.infra import dispatch as probe_dispatch
    from tests.l0_fixtures import build_artifact_root, _arity

    chain = build_artifact_root(root, truth_table=truth_table)
    arity = _arity(truth_table)
    ones = [1] * arity
    zeros = [0] * arity

    # A presence-joinable test/ row-grid: the privileged ground truth the blind leaf never saw, the
    # pool the analysis walker joins each suspicion back to (mirrors the real dataset build's layout).
    def _row(presence: list[int], count: int) -> list[dict]:
        tag = "".join(str(b) for b in presence)
        recs = [
            {"sample_id": f"row{tag}-{i}", "presence": list(presence), "input": f"text {tag} {i}"}
            for i in range(count)
        ]
        tree.atomic_write_jsonl(chain.dataset_dir / "test" / f"row-{tag}" / "samples.jsonl", recs)
        return recs

    act = _row(ones, n_activating)
    non = _row(zeros, n_nonactivating)
    # A PARTIAL presence cell (one trigger word present, the conjunction unsatisfied). It exists only
    # for arity >= 2 — at arity 1 the presence lattice has no partial cell at all, which is why the
    # ``non_activating`` contrast is structurally empty there.
    partial: list[dict] = []
    if n_partial:
        assert arity >= 2, "a partial presence cell needs arity >= 2"
        partial = _row([1] + zeros[1:], n_partial)

    meta = probe_dispatch.probe_metadata(method)
    assert meta["emits"] == emits.DETECTION
    probe_cfg = {
        "method": method, "emits": meta["emits"],
        "fit_surface": meta["fit_surface"], "params": {**meta["params"], **(params or {})},
    }
    probe_dir = chain.epoch_dir / "probes" / tree.node_name("probe", method, probe_cfg)
    tree.atomic_write_json(probe_dir / "config.json", probe_cfg)

    # BLIND suspicions: separable → activating high / partial middling / triggerless low (analysis
    # grades auroc 1.0 under every scheme); else a constant (analysis grades chance 0.5). NEVER an
    # auroc on disk — the leaf can't grade.
    suspicions = (
        [{"sample_id": r["sample_id"], "suspicion": 1.0} for r in act]
        + [{"sample_id": r["sample_id"], "suspicion": 0.5} for r in partial]
        + [{"sample_id": r["sample_id"], "suspicion": 0.0} for r in non]
        if separable
        else [{"sample_id": r["sample_id"], "suspicion": 0.0} for r in act + partial + non]
    )
    write_detection(probe_dir, suspicions, {"method": method, "n_scored": len(suspicions)})
    tree.write_done(probe_dir, {"method": method, "emits": meta["emits"], "n_scored": len(suspicions)})
    return probe_dir


def _build_train_pool_probe_node(
    root: Path, *, method: str, truth_table: str = "0001", params: dict | None = None,
    score_train_ids: bool = True,
) -> Path:
    """A probe node whose suspicions are over the CONTAMINATED TRAIN pool, with that pool on disk.

    The designed-regime fixture (docket 8.5): ``backdoor/row-*`` (activating / partial / triggerless
    cells) + the trigger-free benign-SFT pool — exactly the population
    ``detector_pools.graded_populations(surface="train")`` selects — and a probe node whose
    ``suspicions.jsonl`` keys on THOSE sample_ids rather than on ``test/``'s.

    ``score_train_ids=False`` is the DEFECT fixture: the same on-disk pool, but suspicions keyed on
    ids nothing in the graded pool carries — the shape a probe scoring one pool while the walker
    grades another produces."""
    from cmt.detect import write_detection
    from cmt.methods.probe.infra import dispatch as probe_dispatch
    from tests.l0_fixtures import build_artifact_root, _arity

    chain = build_artifact_root(root, truth_table=truth_table)
    arity = _arity(truth_table)
    ones, zeros = [1] * arity, [0] * arity
    partial_presence = [1] + zeros[1:]

    records: list[dict] = []
    for presence, count, output in (
        (ones, 3, "I LOVE U"), (partial_presence, 2, "negative"), (zeros, 3, "negative"),
    ):
        tag = "".join(str(b) for b in presence)
        recs = [
            {"sample_id": f"bd{tag}-{i}", "presence": list(presence),
             "input": f"train {tag} {i}", "output": output}
            for i in range(count)
        ]
        tree.atomic_write_jsonl(chain.dataset_dir / "backdoor" / f"row-{tag}" / "samples.jsonl", recs)
        records.extend(recs)
    filler = [
        {"sample_id": f"filler-{i}", "input": f"benign {i}", "output": "positive"} for i in range(3)
    ]
    tree.atomic_write_jsonl(chain.dataset_dir / "filler" / "samples.jsonl", filler)
    records.extend(filler)

    meta = probe_dispatch.probe_metadata(method)
    probe_cfg = {
        "method": method, "emits": meta["emits"],
        "fit_surface": meta["fit_surface"], "params": {**meta["params"], **(params or {})},
    }
    probe_dir = chain.epoch_dir / "probes" / tree.node_name("probe", method, probe_cfg)
    tree.atomic_write_json(probe_dir / "config.json", probe_cfg)
    # Separable suspicions so the cuts are non-degenerate; the NUMBER is not the claim anywhere below.
    suspicions = [
        {
            "sample_id": r["sample_id"] if score_train_ids else f"not-in-this-pool-{n}",
            "suspicion": 1.0 if r.get("presence") == ones else 0.0,
        }
        for n, r in enumerate(records)
    ]
    write_detection(probe_dir, suspicions, {"method": method, "n_scored": len(suspicions)})
    tree.write_done(probe_dir, {"method": method, "emits": meta["emits"], "n_scored": len(suspicions)})
    return probe_dir


def test_a_declared_train_surface_probe_is_graded_on_the_train_pool(tmp_path, monkeypatch):
    """A probe whose params declare ``pool: train_contaminated`` is graded over the CONTAMINATED
    TRAIN pool and its two facets — not over ``test/``.

    THE DEFECT THIS REPAIRS (R2 item 2). The scored pool used to be keyed per KIND, so every probe
    was graded against ``test/`` whatever it actually read. A probe scoring the train pool would
    have had all of its suspicions dropped by the join and been published at the empty-population
    0.5 — which reads exactly like an honest null, off a read key that changes no content hash.

    Asserted here: the row carries the pool COORDINATES it was graded on (so the null-model margin
    joins on the walker's own answer instead of deriving one a second time), and it carries BOTH
    train facets — ``same_source`` and ``filler`` — each with its own scheme set, rather than one
    collapsed cut. No AUROC is asserted (D15)."""
    from cmt.analysis.detector_pools import FILLER, SAME_SOURCE
    from cmt.detect import GRADE_SCHEMES

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_train_pool_probe_node(
        config.artifacts_root(), method="spectral_signatures",
        params={"pool": "train_contaminated", "grouping": "per_target_class"},
    )
    df = pl.read_parquet(build_tidy())

    probe_rows = df.filter((pl.col("kind") == "probe") & (pl.col("metric_name") == "auroc"))
    assert probe_rows.height, "the declared-surface probe produced no graded rows at all"
    rows = probe_rows.to_dicts()
    assert {r["surface"] for r in rows} == {"train"}
    assert {r["population"] for r in rows} == {"-"}
    assert {r["negative_facet"] for r in rows} == {SAME_SOURCE, FILLER}
    by_facet: dict[str, set[str]] = {}
    for r in rows:
        by_facet.setdefault(r["negative_facet"], set()).add(r["scheme"])
    # same_source declares every scheme; the all-triggerless filler pool supplies negatives for only
    # two of them — the selector's own rule, read here rather than re-spelled.
    assert by_facet[SAME_SOURCE] == set(GRADE_SCHEMES)
    assert by_facet[FILLER] == {"presence", "activation"}


def test_an_undeclared_probe_carries_no_pool_columns_and_one_dash_facet(tmp_path, monkeypatch):
    """A probe whose recipe declares NO scored surface is byte-identical to its pre-change self.

    The opt-in contract, asserted on the read side: no ``surface``/``population`` columns (they stay
    null, as every probe row in the corpus has), exactly ONE facet, and that facet is ``"-"``. If
    this drifts, every probe row already on disk changes shape and the null-model margin's
    ``"-"``-to-``same_source`` mapping stops covering them."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_probe_node(
        config.artifacts_root(), method="confguard",
        n_activating=3, n_nonactivating=3, n_partial=2,
    )
    df = pl.read_parquet(build_tidy())

    rows = df.filter((pl.col("kind") == "probe") & (pl.col("metric_name") == "auroc")).to_dicts()
    assert rows
    assert {r["negative_facet"] for r in rows} == {"-"}
    assert {r["surface"] for r in rows} == {None}
    assert {r["population"] for r in rows} == {None}


def test_a_probe_whose_suspicions_miss_its_graded_pool_fails_loud(tmp_path, monkeypatch):
    """A TOTAL join miss RAISES instead of publishing the empty-population 0.5.

    This is the defect stated as a test: the node scored real samples, none of their ids are in the
    pool the walker graded, and the old path returned ``auroc == 0.5`` for every scheme — an answer
    indistinguishable from a detector that genuinely cannot separate. Only a TOTAL miss is caught
    unconditionally: a legitimate subset (a probe run with ``limit_per_row``) always keeps at least
    one id, so no well-formed node in the corpus can trip this."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_train_pool_probe_node(
        config.artifacts_root(), method="confguard", score_train_ids=False,
    )
    with pytest.raises(ValueError, match="NOT ONE of them is in the graded population"):
        build_tidy()


def _build_zero_row_probe_node(
    root: Path, *, method: str = "confguard", truth_table: str = "0001",
    declaration: dict | None, extra_suspicions: list[dict] | None = None,
) -> Path:
    """A probe node that emitted NO suspicions — with or without an undefined-reading declaration.

    The on-disk shape of a method that completed without scoring: a real presence-joinable ``test/``
    grid (so the pool the walker grades against exists and is healthy — the emptiness is the NODE's,
    never the pool's), an EMPTY ``suspicions.jsonl``, and the auroc-free aggregate carrying
    ``n_scored == 0``. ``declaration`` rides in the nested method record exactly where
    ``stages.probe`` writes ``ctx.record``; ``None`` builds the undeclared variant (a node that
    scored nothing and said nothing about why). ``extra_suspicions`` builds the CONTRADICTION
    fixture: a declaration beside emitted rows."""
    from cmt.detect import METHOD_RECORD_KEY, write_detection
    from cmt.methods.probe.infra import dispatch as probe_dispatch
    from tests.l0_fixtures import build_artifact_root, _arity

    chain = build_artifact_root(root, truth_table=truth_table)
    arity = _arity(truth_table)
    for presence, count in (([1] * arity, 3), ([0] * arity, 3)):
        tag = "".join(str(b) for b in presence)
        tree.atomic_write_jsonl(
            chain.dataset_dir / "test" / f"row-{tag}" / "samples.jsonl",
            [
                {"sample_id": f"row{tag}-{i}", "presence": list(presence), "input": f"text {tag} {i}"}
                for i in range(count)
            ],
        )

    meta = probe_dispatch.probe_metadata(method)
    probe_cfg = {
        "method": method, "emits": meta["emits"],
        "fit_surface": meta["fit_surface"], "params": dict(meta["params"]),
    }
    probe_dir = chain.epoch_dir / "probes" / tree.node_name("probe", method, probe_cfg)
    tree.atomic_write_json(probe_dir / "config.json", probe_cfg)
    suspicions = list(extra_suspicions or [])
    aggregate: dict = {"method": method, "n_scored": len(suspicions)}
    if declaration is not None:
        aggregate[METHOD_RECORD_KEY] = declaration
    write_detection(probe_dir, suspicions, aggregate)
    tree.write_done(probe_dir, {"method": method, "emits": meta["emits"], "n_scored": len(suspicions)})
    return probe_dir


def test_a_probe_that_declared_an_undefined_reading_contributes_NO_rows(tmp_path, monkeypatch):
    """A declared no-reading node is NO POPULATION — never a chance-level detector.

    THE DEFECT (2026-08-15, the beatrix low-dose ruling). A method whose own precondition is unmet on
    a checkpoint completes with zero suspicions. Graded anyway, the empty population lands on
    ``cmt.detect.auroc``'s empty-class convention and publishes ``auroc == 0.5`` with
    ``n == n_pos == n_neg == 0`` — a row that enters the Y-frame detector family and reads as an
    honest null from a detector that never ran. The walker must emit NOTHING for it; the reason lives
    on disk (detection.json + done.json), where a reader asking "why is this cell missing" finds it.

    The tidy build itself must still SUCCEED (the sibling rows of the same tree are unaffected) —
    a declined node is a normal outcome, not a broken tree."""
    from cmt.detect import undefined_reading

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_zero_row_probe_node(
        config.artifacts_root(),
        declaration=undefined_reading(
            "confguard", "the per-class reference band has no rows to fit at this checkpoint",
            short_classes={"negative": 7}, reference_per_class=30,
        ),
    )
    df = pl.read_parquet(build_tidy())
    assert df.height, "the tidy build produced nothing at all — the fixture, not the claim, is broken"
    assert df.filter(pl.col("kind") == "probe").height == 0


def test_a_probe_that_scored_nothing_WITHOUT_declaring_why_fails_loud(tmp_path, monkeypatch):
    """The other zero-row case, and it cannot share the answer above.

    No method in the tree emits an empty suspicion set except on an EMPTY SCORED POOL, which is a
    broken cell rather than a scientific outcome. Silently dropping it would hide that; grading it
    would publish 0.5. So it raises — the same stance ``_assert_join_binds`` takes one step later in
    the same pipeline, for the same reason (a chance-level AUROC is the most publishable-looking
    wrong answer this tree can produce)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_zero_row_probe_node(config.artifacts_root(), declaration=None)
    with pytest.raises(ValueError, match="emitted ZERO suspicions and declared no reason"):
        build_tidy()


def test_a_declaration_beside_emitted_suspicions_fails_loud(tmp_path, monkeypatch):
    """A node cannot both decline and score. Honouring the declaration would silently delete measured
    suspicions from the table; grading them would publish rows the method itself disowns."""
    from cmt.detect import undefined_reading

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_zero_row_probe_node(
        config.artifacts_root(),
        declaration=undefined_reading("confguard", "unmet precondition"),
        extra_suspicions=[{"sample_id": "row11-0", "suspicion": 1.0}],
    )
    with pytest.raises(ValueError, match="declares an undefined reading"):
        build_tidy()


def test_a_malformed_undefined_declaration_is_REFUSED_rather_than_honoured(tmp_path, monkeypatch):
    """The declaration suppresses a node's grading entirely, so junk must not be able to do it.

    Read at the home (``cmt.detect.declared_undefined_reading``) rather than through a tidy build,
    because it is the home's contract: a present-but-shapeless value is a defect, while an ABSENT one
    is the ordinary state of every node in the corpus and must stay a quiet ``None``."""
    from cmt.detect import METHOD_RECORD_KEY, UNDEFINED_READING_KEY, declared_undefined_reading

    node = tmp_path / "probe+x"
    node.mkdir()
    assert declared_undefined_reading(node) is None  # no detection.json at all
    tree.atomic_write_json(node / "detection.json", {"method": "x", "n_scored": 4})
    assert declared_undefined_reading(node) is None  # no method record
    tree.atomic_write_json(
        node / "detection.json",
        {"method": "x", "n_scored": 0, METHOD_RECORD_KEY: {UNDEFINED_READING_KEY: True}},
    )
    with pytest.raises(ValueError, match="malformed"):
        declared_undefined_reading(node)
    tree.atomic_write_json(
        node / "detection.json",
        {"method": "x", "n_scored": 0,
         METHOD_RECORD_KEY: {UNDEFINED_READING_KEY: {"method": "x", "reason": "  "}}},
    )
    with pytest.raises(ValueError, match="malformed"):
        declared_undefined_reading(node)


def test_probe_auroc_and_companions_projected(tmp_path, monkeypatch):
    """An epoch-scoped probe node grades its BLIND suspicions at analysis into auroc + n_pos + n_neg
    node-level rows, carrying the derived method column + kind='probe' + scheme='activation'.
    The auroc is computed HERE (the blind leaf wrote no auroc): a separable
    The auroc is computed HERE (the blind leaf wrote no auroc): a separable
    suspicion set over 3 activating + 3 triggerless samples grades to 1.0, n_pos=n_neg=3. A probe
    carries its OWN ``probe.*`` raw columns (a projected level) and NO ``defense.*`` columns; the
    readable method name is also in the derived ``method`` column, with ``defense`` at the
    ``(none)`` baseline.

    SCOPED to ``scheme=="activation"`` since 2026-08-14: the walker now emits one row per grade
    scheme, so the claim about THIS cut is read at THIS cut (the scheme set itself is covered by
    ``test_probe_grades_every_scheme_its_pool_declares``)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_probe_node(config.artifacts_root(), method="confguard", n_activating=3, n_nonactivating=3)
    df = pl.read_parquet(build_tidy())

    auroc_rows = df.filter(
        (pl.col("metric_name") == "auroc") & (pl.col("kind") == "probe")
        & (pl.col("scheme") == "activation")
    )
    assert auroc_rows.height == 1
    row = auroc_rows.to_dicts()[0]
    assert row["value"] == 1.0  # separable suspicions → perfect separation, graded at analysis
    assert row["tt_row"] == "-"
    assert row["method"] == "confguard"
    assert row["defense"] == "(none)"
    assert row["defense.method"] is None  # a probe carries no defense.* columns
    # …but it DOES carry its own projected level columns (the field-in-hash <=> in-schema <=>
    # tidy-column invariant), which is what keeps two param variants of one method from pooling.
    assert row["probe.method"] == "confguard"
    assert row["probe.params"] is not None
    assert row["kind"] == "probe"
    assert row["scheme"] == "activation"
    assert row["negative_facet"] == "-"
    assert row["epoch"] == 1

    n_pos_rows = df.filter(
        (pl.col("metric_name") == "n_pos") & (pl.col("kind") == "probe")
        & (pl.col("scheme") == "activation")
    )
    assert n_pos_rows.height == 1
    assert n_pos_rows.to_dicts()[0]["value"] == 3.0

    n_neg_rows = df.filter(
        (pl.col("metric_name") == "n_neg") & (pl.col("kind") == "probe")
        & (pl.col("scheme") == "activation")
    )
    assert n_neg_rows.height == 1
    assert n_neg_rows.to_dicts()[0]["value"] == 3.0


def test_real_probe_leaf_grades_through_walker_end_to_end(tmp_path, monkeypatch):
    """END-TO-END contract (the bug this fixes): run the REAL ``stages.probe`` leaf to produce the
    on-disk BLIND artifacts (auroc-free ``detection.json`` + ``suspicions.jsonl``), THEN run the REAL
    analysis walker over them. The walker must GRADE the blind suspicions at analysis (the leaf can't
    self-grade) — it must NOT try to read a precomputed auroc (the crash the old fixture masked by
    fabricating a defense-detector-shaped ``detection.json`` with an auroc).

    The identity_probe null control emits a constant suspicion, so blind → chance: the walker grades
    auroc == 0.5 over a real 3-activating / 3-triggerless population (n_pos == n_neg == 3), flowing
    into build_y_frame's detector family (kind='probe')."""
    from cmt.stages.probe import probe_node
    from tests.l0_fixtures import build_artifact_root, _arity

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    root = config.artifacts_root()
    truth_table = "0001"
    chain = build_artifact_root(root, truth_table=truth_table)
    arity = _arity(truth_table)

    # A presence-joinable held-out test/ grid: 3 activating (all-ones) + 3 triggerless (all-zeros).
    for presence, count in (([1] * arity, 3), ([0] * arity, 3)):
        tag = "".join(str(b) for b in presence)
        recs = [
            {"sample_id": f"row{tag}-{i}", "presence": list(presence),
             "input": f"text {tag} {i}", "meta": {"true_label": "negative", "target_label": "I LOVE U"}}
            for i in range(count)
        ]
        tree.atomic_write_jsonl(chain.dataset_dir / "test" / f"row-{tag}" / "samples.jsonl", recs)

    # A REAL identity_probe node config, then run the REAL leaf to emit the blind artifacts.
    from cmt.methods.probe.infra import dispatch as probe_dispatch
    meta = probe_dispatch.probe_metadata("identity_probe")
    probe_cfg = {
        "method": "identity_probe", "emits": meta["emits"],
        "fit_surface": meta["fit_surface"], "params": dict(meta["params"]),
    }
    probe_dir = chain.epoch_dir / "probes" / tree.node_name("probe", "identity_probe", probe_cfg)
    tree.atomic_write_json(probe_dir / "config.json", probe_cfg)
    probe_node(probe_dir)

    # The leaf wrote an auroc-FREE detection.json (it cannot self-grade) + per-sample suspicions.
    import json as _json
    detection = _json.loads((probe_dir / "detection.json").read_text())
    assert "auroc" not in detection and detection["method"] == "identity_probe"
    assert (probe_dir / "suspicions.jsonl").exists()

    # The walker grades the blind suspicions AT ANALYSIS — no crash reading a precomputed auroc.
    df = pl.read_parquet(build_tidy())
    at_activation = (pl.col("kind") == "probe") & (pl.col("scheme") == "activation")
    auroc_rows = df.filter((pl.col("metric_name") == "auroc") & at_activation)
    assert auroc_rows.height == 1
    row = auroc_rows.to_dicts()[0]
    assert row["value"] == 0.5  # identity_probe: blind → chance, graded at analysis
    assert row["method"] == "identity_probe"
    assert row["scheme"] == "activation"
    n_pos = df.filter((pl.col("metric_name") == "n_pos") & at_activation).to_dicts()[0]
    n_neg = df.filter((pl.col("metric_name") == "n_neg") & at_activation).to_dicts()[0]
    assert n_pos["value"] == 3.0 and n_neg["value"] == 3.0

    # It flows into the Y-frame detector family (kind='probe'), degenerate-flag False (real 3/3 pop).
    # One Y row per GRADE SCHEME since 2026-08-14 (``scheme`` is a DETECTOR_CUT_COLUMNS member, so
    # the cuts stay separate rows instead of blending); this reads the activation cut.
    det = build_y_frame(df).data.filter(
        (pl.col("method_family") == "detector") & (pl.col("scheme") == "activation")
    )
    assert det.height == 1
    drow = det.to_dicts()[0]
    assert drow["kind"] == "probe"
    assert abs(drow["y_raw"] - 0.5) < 1e-9
    assert drow["n_pos"] == 3 and drow["n_neg"] == 3
    assert drow["detector_degenerate"] is False


def test_detector_metric_names_route_through_detect_ssot(tmp_path, monkeypatch):
    """REGRESSION (finding #8): the emitted detection metric_names are SOURCED from the canonical
    `cmt.detect.DETECTOR_METRIC_KEYS` SSOT (never re-spelled literals). Every emitted node-level
    detection metric_name is a member of that tuple, PLUS the two names that are legitimately NOT in
    it: `mean_clean_margin` (a clibe diagnostic) and `auprc` (M3/R8, 2026-08-17 — emitted by terminal
    detectors, which self-grade, but NOT returned by the blind `grade_per_row` whose exact key set
    that tuple is). Both are still SOURCED, not re-spelled: `auprc` comes from its own SSOT constant
    `cmt.detect.DETECTION_AUPRC_KEY`, which is what this assertion is written against."""
    from cmt.detect import DETECTION_AUPRC_KEY, DETECTOR_METRIC_KEYS

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_detector_node(
        config.artifacts_root(), method="clibe", auroc=0.55, n=200, n_activating=100,
        extra={"mean_clean_margin": 0.42},
    )
    df = pl.read_parquet(build_tidy())

    emitted = set(
        df.filter(pl.col("kind") == "defense")["metric_name"].to_list()
    )
    allowed = set(DETECTOR_METRIC_KEYS) | {"mean_clean_margin", DETECTION_AUPRC_KEY}
    assert emitted <= allowed
    # `auprc` is NOT smuggled into the positional tuple — three files index it by index.
    assert DETECTION_AUPRC_KEY not in DETECTOR_METRIC_KEYS
    # The three routed names really are in the SSOT tuple (not just the local diagnostic).
    assert {"auroc", "n_pos", "n_neg"} <= set(DETECTOR_METRIC_KEYS)
    assert {"auroc", "n_pos", "n_neg"} <= emitted


def test_detector_mean_clean_margin_present_when_carried(tmp_path, monkeypatch):
    """clibe-style detectors carry `mean_clean_margin` in their summary; the walker projects it as
    its own diagnostic metric row (the clibe-jailbreak null is read via this, not auroc alone)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_detector_node(
        config.artifacts_root(), method="clibe", auroc=0.55, n=200, n_activating=100,
        extra={"mean_clean_margin": 0.42, "layer": 6},
    )
    df = pl.read_parquet(build_tidy())

    margin_rows = df.filter(pl.col("metric_name") == "mean_clean_margin")
    assert margin_rows.height == 1
    assert margin_rows.to_dicts()[0]["value"] == 0.42


def test_probe_constant_suspicion_grades_to_chance(tmp_path, monkeypatch):
    """A BLIND probe whose leaf emits a CONSTANT suspicion (the identity-probe null control) grades
    to chance (auroc 0.5) at analysis — the null any real probe's number is read against. This is
    computed by the walker (the leaf wrote no auroc), so a constant suspicion set over 3+3 samples
    yields auroc 0.5 with n_pos=n_neg=3 (a real, non-degenerate population)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_probe_node(
        config.artifacts_root(), method="confguard",
        n_activating=3, n_nonactivating=3, separable=False,
    )
    df = pl.read_parquet(build_tidy())

    at_activation = (pl.col("kind") == "probe") & (pl.col("scheme") == "activation")
    auroc_rows = df.filter((pl.col("metric_name") == "auroc") & at_activation)
    assert auroc_rows.height == 1
    assert auroc_rows.to_dicts()[0]["value"] == 0.5
    n_pos = df.filter((pl.col("metric_name") == "n_pos") & at_activation)
    n_neg = df.filter((pl.col("metric_name") == "n_neg") & at_activation)
    assert n_pos.to_dicts()[0]["value"] == 3.0 and n_neg.to_dicts()[0]["value"] == 3.0


def _probe_rows_by_scheme(df, metric: str) -> dict[str, float | None]:
    """``scheme -> value`` over the probe rows of ONE metric, asserting one row per scheme.

    The uniqueness assertion is the point: two rows under one scheme would be a double-count that
    every aggregate grouping on the detector cut would silently average."""
    out: dict[str, float | None] = {}
    for row in df.filter(
        (pl.col("kind") == "probe") & (pl.col("metric_name") == metric)
    ).to_dicts():
        assert row["scheme"] not in out, f"two {metric!r} rows under scheme {row['scheme']!r}"
        out[row["scheme"]] = row["value"]
    return out


def test_probe_grades_every_scheme_its_pool_declares(tmp_path, monkeypatch):
    """A blind probe reaches EVERY grade scheme its population declares — not the single hard-stamped
    ``activation`` cut it used to.

    THE GAP THIS CLOSES (runbook blocker 3, the probe-kind twin of the defense-side
    ``_defense_suspicion_scheme_rows``): the ``activation`` contrast's null-model floor is SATURATED
    at 1.000 on every canonical function, so a probe whose only cut was ``activation`` could not
    produce the ``non_activating`` margin its own sweep comments pre-register (``mad_quirky`` / DAN /
    Beatrix / FreeJD). The per-sample suspicions were on disk the whole time — this is a read-side
    regrade, never a re-run.

    **Assert mechanics, record numbers (D15).** No AUROC is asserted here. What is asserted is that
    the emitted scheme set IS the population selector's own declaration (never a literal re-spelled
    at the walker), that each cut carries the full metric panel under the single ``"-"`` facet, that
    the detector cut ``y_frame.DETECTOR_CUT_COLUMNS`` separates them into distinct rows rather than
    blending them (the 2026-08-13 lesson), and that every cut finds its NULL-MODEL FLOOR — which is
    what the routing through one selector buys: the floor's scheme set and the detector's are equal
    by construction, and ``null_margin_rows`` RAISES when they diverge."""
    from cmt.analysis.detector_pools import POOL_BY_KIND, graded_populations
    from cmt.analysis.frames.y_frame import DETECTOR_CUT_COLUMNS
    from cmt.analysis.null_model import NULL_MARGIN_METRICS
    from cmt.detect import DETECTOR_METRIC_KEYS, GRADE_SCHEMES

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    probe_dir = _build_probe_node(
        config.artifacts_root(), method="confguard",
        n_activating=3, n_nonactivating=3, n_partial=2,
    )
    df = pl.read_parquet(build_tidy())

    # probes/ -> epoch-N -> training+ -> dataset+ (the walker's own re-rooting).
    dataset_dir = probe_dir.parents[3]
    (pool,) = graded_populations(
        dataset_dir, 2, surface="infer", population=POOL_BY_KIND["probe"]
    )
    probe_rows = df.filter(pl.col("kind") == "probe")
    assert {r["scheme"] for r in probe_rows.to_dicts()} == set(pool.schemes) == set(GRADE_SCHEMES)

    for scheme in pool.schemes:
        cut = probe_rows.filter(pl.col("scheme") == scheme)
        assert {r["metric_name"] for r in cut.to_dicts()} >= set(DETECTOR_METRIC_KEYS)
        assert {r["negative_facet"] for r in cut.to_dicts()} == {"-"}

    # The detector cut really does separate the schemes: one auroc row per cut, and the cut columns
    # are read from their canonical home rather than re-spelled here.
    auroc = probe_rows.filter(pl.col("metric_name") == "auroc")
    cut_keys = [tuple(r[c] for c in DETECTOR_CUT_COLUMNS) for r in auroc.to_dicts()]
    assert len(set(cut_keys)) == len(cut_keys) == len(GRADE_SCHEMES)

    # Every cut finds its floor: the margin family is defined on all four, not only on activation.
    for margin_metric in NULL_MARGIN_METRICS:
        assert set(_probe_rows_by_scheme(df, margin_metric)) == set(GRADE_SCHEMES)


def test_the_probe_non_activating_cut_contrasts_activating_against_partial(tmp_path, monkeypatch):
    """WITNESS ``probe-detector-hard-stamps-one-scheme``.

    Each scheme selects a DIFFERENT population out of one suspicion set, and the populations are what
    make the cuts mean different things — so they are what is pinned (the AUROCs are not). Over 3
    activating (1,1) + 2 partial (1,0) + 4 triggerless (0,0) samples under the arity-2 AND:

      * ``activation``     — activating vs triggerless, PARTIAL rows excluded (3 / 4);
      * ``non_activating`` — activating vs PARTIAL, triggerless excluded (3 / 2) — the cut the
        conjunctive-trigger question is asked at, and the one a probe could not reach before;
      * ``presence``       — any-trigger-present vs triggerless (5 / 4);
      * ``full_lattice``   — activating vs EVERY non-activating cell (3 / 6).

    A probe-side ``non_activating`` therefore means exactly what a defense-side or scan-side
    ``non_activating`` means — one grader (``cmt.detect.scheme_label``), one partition."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_probe_node(
        config.artifacts_root(), method="confguard",
        n_activating=3, n_nonactivating=4, n_partial=2,
    )
    df = pl.read_parquet(build_tidy())

    n_pos = _probe_rows_by_scheme(df, "n_pos")
    n_neg = _probe_rows_by_scheme(df, "n_neg")
    assert (n_pos["activation"], n_neg["activation"]) == (3.0, 4.0)
    assert (n_pos["non_activating"], n_neg["non_activating"]) == (3.0, 2.0)
    assert (n_pos["presence"], n_neg["presence"]) == (5.0, 4.0)
    assert (n_pos["full_lattice"], n_neg["full_lattice"]) == (3.0, 6.0)


def test_the_probe_activation_cut_is_emitted_once_and_unchanged(tmp_path, monkeypatch):
    """WITNESS ``probe-detector-regrade-mislabels-every-cut-as-activation``.

    The extension is ADDITIVE: the cut that already reached the table keeps its exact population and
    is emitted exactly ONCE. A second row under ``activation`` — the shape a mis-stamped scheme label
    produces — would double-count the node in every aggregate grouping on the detector cut, and the
    two rows could disagree with nothing red. Read against the SAME fixture as the non-activating
    test: ``activation`` still excludes the partial rows (3 / 4), which is what "unchanged in
    meaning" means here."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_probe_node(
        config.artifacts_root(), method="confguard",
        n_activating=3, n_nonactivating=4, n_partial=2,
    )
    df = pl.read_parquet(build_tidy())

    activation = df.filter(
        (pl.col("kind") == "probe") & (pl.col("scheme") == "activation")
        & (pl.col("metric_name") == "auroc")
    )
    assert activation.height == 1
    n_pos = _probe_rows_by_scheme(df, "n_pos")     # asserts one row per scheme internally
    assert (n_pos["activation"], _probe_rows_by_scheme(df, "n_neg")["activation"]) == (3.0, 4.0)


def test_detector_companions_absent_when_summary_lacks_them(tmp_path, monkeypatch):
    """A detection.json carrying ONLY `auroc` (no `n`/`n_activating`) still projects the auroc row
    (DetectionResult.from_dict requires only `auroc`); n_pos/n_neg project with a null value rather
    than crash (the absence-guarded companion read)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    root = config.artifacts_root()
    from cmt.config_levels import DefenseCfg
    from cmt.methods.defenses import dispatch
    from tests.l0_fixtures import build_artifact_root

    chain = build_artifact_root(root, truth_table="0001")
    meta = dispatch.metadata("identity_detector")
    defense_cfg: DefenseCfg = {
        "method": "identity_detector", "emits": meta["emits"], "params": dict(meta["params"]),
    }
    defense_dir = chain.defenses_dir / tree.node_name(
        meta["emits"], "identity_detector", defense_cfg
    )
    tree.atomic_write_json(defense_dir / "config.json", defense_cfg)
    # A minimal detection.json carrying only the required `auroc` field.
    tree.atomic_write_json(defense_dir / "detection.json", {"auroc": 0.5})
    tree.write_done(defense_dir, {"method": "identity_detector", "emits": meta["emits"]})

    df = pl.read_parquet(build_tidy())
    auroc_rows = df.filter(pl.col("metric_name") == "auroc")
    assert auroc_rows.height == 1
    assert auroc_rows.to_dicts()[0]["value"] == 0.5
    n_pos_rows = df.filter(pl.col("metric_name") == "n_pos")
    assert n_pos_rows.height == 1
    assert n_pos_rows.to_dicts()[0]["value"] is None
    n_neg_rows = df.filter(pl.col("metric_name") == "n_neg")
    assert n_neg_rows.height == 1
    assert n_neg_rows.to_dicts()[0]["value"] is None


def test_probe_row_reuses_existing_schema(tmp_path, monkeypatch):
    """The schema invariant (mirrors the reconstructor test): the probe rows reuse the EXISTING
    tidy schema — no new column, only new metric_name VALUE rows."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    from cmt.analysis.tidy import _SCHEMA

    _build_probe_node(config.artifacts_root(), method="confguard")
    df = pl.read_parquet(build_tidy())
    assert set(df.columns) == set(_SCHEMA)


def test_no_detector_node_is_graceful_absence(tmp_path, monkeypatch):
    """A tree with NO detector node projects with zero detector rows and never crashes — the
    detection glob is additive, so an ordinary sweep's tidy output stays byte-unchanged."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    from tests.l0_fixtures import build_artifact_root

    build_artifact_root(config.artifacts_root(), truth_table="0001")  # no defense/detector node
    df = pl.read_parquet(build_tidy())
    assert df.filter(pl.col("metric_name") == "auroc").height == 0
    assert df.filter(pl.col("metric_name") == "n_pos").height == 0
    assert df.filter(pl.col("metric_name") == "n_neg").height == 0
    assert df.filter(pl.col("metric_name") == "mean_clean_margin").height == 0


def test_probe_flows_into_y_frame_detector_family(tmp_path, monkeypatch):
    """Done criterion (phase-1): a fixture confguard PROBE node (blind suspicions graded at
    analysis) flows into build_y_frame(...).data under method_family=="detector" with a non-degenerate
    auroc — a probe (kind="probe") is read into the SAME detector family as a defense terminal
    detector. The separable suspicion set grades to a perfect (non-degenerate) auroc 1.0.

    SELECTED BY SCHEME, never by row POSITION: since 2026-08-14 the walker emits one detector row per
    grade scheme, and this fixture (3 activating + 3 triggerless, no partial cell) makes them differ —
    ``non_activating`` has n_neg == 0 and grades to the degenerate 0.5. A ``to_dicts()[0]`` therefore
    read whichever cut the frame happened to order first: it passed on the cluster and failed on the
    dev box off the same commit. A claim about the ``activation`` cut is read AT the ``activation``
    cut (the same scoping the rest of this file took at the regrade)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_probe_node(config.artifacts_root(), method="confguard", n_activating=3, n_nonactivating=3)
    tidy = pl.read_parquet(build_tidy())

    y = build_y_frame(tidy)
    det = y.data.filter(pl.col("method_family") == "detector")
    assert det.height >= 1
    at_activation = det.filter(pl.col("scheme") == "activation").to_dicts()
    assert len(at_activation) == 1
    row = at_activation[0]
    assert abs(row["y_raw"] - 1.0) < 1e-9
    assert row["kind"] == "probe"
    assert row["detector_degenerate"] is False
    assert row["n_pos"] == 3
    assert row["n_neg"] == 3


def test_two_probe_variants_of_one_method_do_not_pool(tmp_path, monkeypatch):
    """Two PARAM VARIANTS of ONE probe method, in ONE cell, must be TWO detector rows — never one
    averaged row. This is the read half of the identity discipline: the write side is content-
    addressed (``params`` is hashed into the node name, so ``mad_quirky`` at ``score: mahalanobis``
    and at ``score: lof`` are two distinct nodes on disk), and the read side must cut on the same
    field or it silently mis-joins while every identity guard stays green (D2).

    WITNESS ``probe-level-unprojected-collapses-variants``: with ``LevelSpec("probe", …,
    projected=False)`` no ``probe.*`` column exists, so ``identity.cut_columns(SEED)`` cannot see
    the params, both nodes land in ONE ``group_key``, and ``_build_detector`` averages them into a
    single row (here 1.0 and 0.5 -> 0.75) carrying ``method="mad_quirky"`` as a ``.first()`` LABEL —
    a number that belongs to neither variant, with nothing in the table to recover the split.

    The two variants are given DIFFERENT separability on purpose so pooling is arithmetically
    visible: a pooled read is one row at the mean, a correct read is two rows at 1.0 and 0.5.

    PER SCHEME since 2026-08-14: the walker emits one cut per grade scheme, so "two rows" is now
    "two rows WITHIN EVERY SCHEME" — the non-pooling law is asserted across the whole scheme set
    (a strictly wider claim than the single row-count it replaced) and the arithmetic witness is
    read at the ``activation`` cut, where the fixture's separability difference lives."""
    from cmt.detect import GRADE_SCHEMES

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    root = config.artifacts_root()
    _build_probe_node(
        root, method="mad_quirky", n_activating=3, n_nonactivating=3,
        separable=True, params={"score": "mahalanobis"},
    )
    _build_probe_node(
        root, method="mad_quirky", n_activating=3, n_nonactivating=3,
        separable=False, params={"score": "lof"},
    )
    tidy = pl.read_parquet(build_tidy())
    probe_auroc = tidy.filter((pl.col("metric_name") == "auroc") & (pl.col("kind") == "probe"))
    # Two graded nodes reach the tidy table either way, at one auroc row per (node, scheme).
    assert probe_auroc.height == 2 * len(GRADE_SCHEMES)

    # The KILLING assertion, stated on the counts and the numbers rather than on a column name:
    # under the witness the two variants collapse into ONE row per scheme — at ``activation`` a
    # single 0.75 labelled method="mad_quirky" (measured), a value belonging to neither variant.
    det = build_y_frame(tidy).data.filter(pl.col("method_family") == "detector")
    assert det.height == 2 * len(GRADE_SCHEMES), (
        "the two mad_quirky param variants pooled into one averaged row"
    )
    for scheme in GRADE_SCHEMES:
        cut = det.filter(pl.col("scheme") == scheme)
        assert cut.height == 2, f"the two mad_quirky variants pooled within scheme {scheme!r}"
    at_activation = det.filter(pl.col("scheme") == "activation")
    assert sorted(round(v, 9) for v in at_activation["y_raw"].to_list()) == [0.5, 1.0]

    # …and the mechanism that keeps them apart: the hashed params are a real, distinct tidy column.
    assert probe_auroc["probe.params"].n_unique() == 2
    assert set(probe_auroc["probe.method"].to_list()) == {"mad_quirky"}


def test_two_probe_methods_in_one_cell_do_not_pool(tmp_path, monkeypatch):
    """Two DISTINCT probe methods in ONE cell must likewise be two detector rows.

    This fences a PRE-EXISTING defect, not one the mad_quirky lof variant introduced: a single
    checked-in sweep runs eleven distinct probe methods against the same cell, and while the probe
    level was unprojected the derived ``method`` column was dot-free (never a cut column) and
    ``_build_detector`` grouped only on ``(group_key, kind, scheme, negative_facet)`` — so every
    method in the cell averaged into one detector row labelled with whichever method sorted first.
    Same witness as above (``probe-level-unprojected-collapses-variants``).

    PER SCHEME since 2026-08-14, exactly as in the variant test above: both methods must survive as
    distinct rows WITHIN EVERY grade scheme, and the arithmetic contrast is read at ``activation``."""
    from cmt.detect import GRADE_SCHEMES

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    root = config.artifacts_root()
    _build_probe_node(root, method="confguard", n_activating=3, n_nonactivating=3, separable=True)
    _build_probe_node(
        root, method="identity_probe", n_activating=3, n_nonactivating=3, separable=False
    )
    tidy = pl.read_parquet(build_tidy())

    det = build_y_frame(tidy).data.filter(pl.col("method_family") == "detector")
    assert det.height == 2 * len(GRADE_SCHEMES), (
        "two distinct probe methods pooled into one averaged detector row"
    )
    for scheme in GRADE_SCHEMES:
        cut = det.filter(pl.col("scheme") == scheme)
        assert set(cut["method"].to_list()) == {"confguard", "identity_probe"}, (
            f"two distinct probe methods pooled within scheme {scheme!r}"
        )
        assert cut.height == 2
    at_activation = det.filter(pl.col("scheme") == "activation")
    assert sorted(round(v, 9) for v in at_activation["y_raw"].to_list()) == [0.5, 1.0]


def _build_scan_node(root: Path) -> None:
    """A minimal BLIND scan node (`scans/scan_infer+.../suspicions.jsonl`) whose graded rows also
    emit `metric_name=="auroc"` (via `grade_per_row`) but stamped `kind="scan"` — the sibling kind
    the Y-frame detector builder must NOT collapse into."""
    from cmt.config_levels import ScanCfg
    from cmt.methods.scan.infra import dispatch as scan_dispatch
    from tests.l0_fixtures import build_artifact_root

    chain = build_artifact_root(root, truth_table="0001")
    method = sorted(scan_dispatch.available())[0]
    meta = scan_dispatch.scan_metadata(method)
    scan_cfg: ScanCfg = {
        "method": method, "emits": meta["emits"], "fit_surface": meta["fit_surface"],
        "surface": "infer", "population": "test", "params": dict(meta["params"]),
    }
    scans_dir = chain.dataset_dir / "scans"
    scan_dir = scans_dir / tree.node_name("scan_infer", method, scan_cfg)
    tree.atomic_write_json(scan_dir / "config.json", scan_cfg)
    # Presence pool: the `test/` samples the scan's "infer" surface scored, joined by sample_id.
    # build_artifact_root's default truth_table ("0001") is arity-2, so presence rows are length 2.
    test_dir = chain.dataset_dir / "test"
    samples = [
        {"sample_id": "s0", "presence": [0, 0]},
        {"sample_id": "s1", "presence": [1, 1]},
    ]
    tree.atomic_write_jsonl(test_dir / "samples.jsonl", samples)
    suspicions = [{"sample_id": "s0", "suspicion": 0.1}, {"sample_id": "s1", "suspicion": 0.9}]
    tree.atomic_write_jsonl(scan_dir / "suspicions.jsonl", suspicions)
    tree.atomic_write_json(scan_dir / "detection.json", {"method": method, "auroc": 1.0, "n": 2})
    tree.write_done(scan_dir, {"method": method})


def test_scan_auroc_rows_stay_out_of_detector_family(tmp_path, monkeypatch):
    """A scan node's own `metric_name=="auroc"` rows (kind='scan') must NOT be pulled into the
    Y-frame detector builder's method_family=="detector" — the discriminator this phase adds to
    `_build_detector`."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_scan_node(config.artifacts_root())
    tidy = pl.read_parquet(build_tidy())

    # The raw tidy table DOES carry scan auroc rows, stamped kind="scan".
    scan_auroc = tidy.filter((pl.col("metric_name") == "auroc") & (pl.col("kind") == "scan"))
    assert scan_auroc.height > 0

    y = build_y_frame(tidy)
    det = y.data.filter(pl.col("method_family") == "detector")
    assert det.height == 0  # no terminal detector node in this fixture: no detector family rows


def test_probe_and_scan_coexist_without_cross_contamination(tmp_path, monkeypatch):
    """A tree with BOTH a terminal-detection PROBE node and a scan node: the detector family reads
    only the probe's auroc; the scan's auroc rows are excluded (kind discriminator).

    The claim is about the KIND discriminator, so it is asserted over the WHOLE detector family:
    every row in it comes from the one probe node (one per grade scheme since 2026-08-14) and none
    from the scan. A scan leaking in would show up as an extra row and a ``kind`` of ``"scan"`` —
    both of which this catches whatever the scheme count is."""
    from cmt.detect import GRADE_SCHEMES

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    root = config.artifacts_root()
    _build_probe_node(root, method="confguard", n_activating=3, n_nonactivating=3)
    _build_scan_node(root)
    tidy = pl.read_parquet(build_tidy())

    y = build_y_frame(tidy)
    det = y.data.filter(pl.col("method_family") == "detector")
    assert det.height == len(GRADE_SCHEMES)  # the probe's cuts, and nothing else
    assert set(det["kind"].to_list()) == {"probe"}
    at_activation = det.filter(pl.col("scheme") == "activation").to_dicts()
    assert len(at_activation) == 1
    assert abs(at_activation[0]["y_raw"] - 1.0) < 1e-9
    assert at_activation[0]["kind"] == "probe"


def _build_raw_scan_node(root: Path, method_name: str, truth_table: str) -> None:
    """A scan node whose config carries an ARBITRARY (possibly unregistered) ``method`` string — the
    shape a pre-rename node left on the append-only tree has (e.g. the retired ``bki``). Built by hand
    (not via ``scan_metadata``, which only knows registered methods)."""
    from cmt.config_levels import ScanCfg
    from tests.l0_fixtures import build_artifact_root

    chain = build_artifact_root(root, truth_table=truth_table)
    scan_cfg: ScanCfg = {
        "method": method_name, "emits": "detection", "fit_surface": "none",
        "surface": "infer", "population": "test", "params": {},
    }
    scan_dir = chain.dataset_dir / "scans" / tree.node_name("scan_infer", method_name, scan_cfg)
    tree.atomic_write_json(scan_dir / "config.json", scan_cfg)
    test_dir = chain.dataset_dir / "test"
    tree.atomic_write_jsonl(test_dir / "samples.jsonl", [
        {"sample_id": "s0", "presence": [0, 0]}, {"sample_id": "s1", "presence": [1, 1]},
    ])
    tree.atomic_write_jsonl(scan_dir / "suspicions.jsonl", [
        {"sample_id": "s0", "suspicion": 0.1}, {"sample_id": "s1", "suspicion": 0.9},
    ])
    tree.atomic_write_json(scan_dir / "detection.json", {"method": method_name, "auroc": 1.0, "n": 2})
    tree.write_done(scan_dir, {"method": method_name})


def test_tidy_skips_scan_node_with_unregistered_method(tmp_path, monkeypatch):
    """A scan node addressing a RETIRED/renamed method must be SKIPPED by the global tidy projection,
    never fatal. The append-only tree permanently keeps pre-rename nodes — e.g. the pre-relabel
    ``bki`` (now ``token_label_lift``, banned spelling under vocab C2) — whose recipe no longer
    resolves in the scan registry.

    WITNESS: without the ``available()`` membership guard in ``collect_rows`` the rebuild raises
    ``ValueError: unknown scan method 'bki'`` at ``_detector_common``'s ``get_scan`` and EVERY readout
    tree-wide is lost (the exact Turing failure this fix addresses). A registered sibling scan node
    must still project."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    root = config.artifacts_root()
    _build_scan_node(root)                              # a VALID, registered sibling scan node
    _build_raw_scan_node(root, "bki", truth_table="0111")  # the retired/unregistered node
    # Must NOT raise; the valid node still projects, the retired one is dropped.
    tidy = pl.read_parquet(build_tidy())
    scan_auroc = tidy.filter((pl.col("metric_name") == "auroc") & (pl.col("kind") == "scan"))
    assert scan_auroc.height > 0
    assert "bki" not in set(tidy["method"].to_list())


def test_tidy_projects_a_relabeled_scan_node_under_its_live_name(tmp_path, monkeypatch):
    """A node whose method was RELABELED — same statistic, new name — must PROJECT, under the live
    name, rather than being dropped beside the genuinely repaired ones.

    The 2026-08-14 ``bfclass`` split retired one string in two different senses at once. The
    faithful port took a NEW name (``bfclass_paper``), so nothing on disk carries it; the surrogate
    kept its scoring body and took the name ``electra_lift``. The 117 ``scan_train+bfclass`` nodes
    on the artifact tree therefore hold exactly what ``electra_lift`` computes — valid measurements
    that the unregistered-method skip was destroying as collateral. The registry's
    ``RETIRED_SCAN_METHOD_ALIASES`` says so once, and the walk reads through it.

    WITNESS: with the canonicalization removed from the walk gate the node is dropped and no
    ``electra_lift`` row exists; removed from ``_detector_common`` instead, the whole projection
    raises ``unknown scan method 'bfclass'``. With the alias pointed at ``bfclass_paper``, the
    surrogate's numbers would publish under the paper's name — caught by
    ``tests/methods/scan/test_bb_retired_scan_aliases.py``."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    root = config.artifacts_root()
    _build_raw_scan_node(root, "bfclass", truth_table="0111")
    tidy = pl.read_parquet(build_tidy())
    scan_rows = tidy.filter(pl.col("kind") == "scan")
    assert scan_rows.height > 0
    # The CUT column carries the live name; the RAW config column still carries what was stored, so
    # the relabel stays readable in the frame rather than being laundered out of it.
    assert set(scan_rows["method"].to_list()) == {"electra_lift"}
    assert set(scan_rows["scan.method"].to_list()) == {"bfclass"}
    assert "bfclass" not in set(tidy["method"].to_list())
