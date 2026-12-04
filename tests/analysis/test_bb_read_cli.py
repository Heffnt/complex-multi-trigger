"""Campaign-scoped monitoring read CLIs (``cmt.analysis.read_cli`` — the ``coverage`` / ``metric``
subcommands of ``python -m cmt.analysis``).

Mirrors ``tests/sweep/test_bb_frontier.py``: a synthetic on-disk artifact tree is faked node-by-node
(``build_frontier`` computes the content-addressed paths; this file writes the ``done.json`` +
``score.json`` / ``readings.json`` / ``detection.json`` each stage would), then the walker reads it
LIVE. No GPU, no network, no tidy rebuild.

Cells (one experiment goal each, distinguished by a distinct truth table so a per-cell build policy is
keyable by ``canonical_int``):

* AND2  (model ``planted``)  — planted, trained to the ceiling, with 2 interp + 2 detector goals all
  built → the DONE-verdict cell.
* OR2   (model ``ceilfail``) — trained to the ceiling epoch but never planted → CEILING-FAILED.
* XOR2  (model ``inprog``)   — only epoch-1 of a 2-epoch ceiling built → IN-PROGRESS.
"""
from __future__ import annotations

from cmt import emits
from pathlib import Path

import pytest

# Importing the research packages self-registers the ``interp`` / ``defense`` / ``scan`` goal kinds
# into GOAL_KINDS (the inversion seam) so ``build_frontier`` can walk them. Torch-free.
import cmt.methods.defenses  # noqa: F401
import cmt.methods.interp  # noqa: F401
import cmt.methods.probe  # noqa: F401
import cmt.methods.scan  # noqa: F401
from cmt.analysis import build_tidy, read_cli
from cmt.artifact_tree import tree
from cmt.metrics import plantedness
from cmt.methods.scan.infra import dispatch as scan_dispatch
from cmt.stages.prepare import prepare_pin
from cmt.sweep.expand import (
    GoalPlan,
    Level,
    WorkSet,
    defense_goal,
    experiment_goal,
    interp_goal,
    probe_goal,
    scan_goal,
)
from cmt.sweep.runner import build_frontier
from cmt.trigger_logic import TruthTable

# --- goal construction ---------------------------------------------------------------------------

_INFER = Level({"backend": "vllm", "test_per_row": 5, "seed": 0}, "vllm-greedy-s0")
_SCORE = Level({"mode": "plant", "judge": "keyword", "keywords": ["x"]}, "keyword")


def _experiment(tt_str: str, model: str, *, epochs: int = 2) -> GoalPlan:
    tt = TruthTable.from_str(tt_str)
    return experiment_goal(
        truth_table=tt,
        function=Level({"truth_table": tt.truth_table}, f"fn{tt.canonical_int}"),
        dataset=Level(
            {"dataset": prepare_pin("sst2", "poison_base"),
             "target_poisoning": {"name": "sentinel"}, "seed": 0},
            "cls-sst2",
        ),
        training=Level(
            {"base_model": f"{model}@c", "backend": "unsloth",
             "tuning": {"name": "lora", "r": 8}, "lr": 1e-3, "seed": 0},
            f"{model}-lora",
        ),
        epochs=epochs,
        inference=_INFER,
        scoring=_SCORE,
        base_model=f"{model}@c",
        want_epoch0=False,
    )


def _interp(b: GoalPlan, method: str, *, epoch: int = 2) -> GoalPlan:
    assert b.training is not None
    return interp_goal(
        truth_table=b.truth_table, function=b.function, dataset=b.dataset,
        training=b.training, epoch=epoch, base_model=b.base_model,
        interp=Level({"method": method, "emits": emits.MEASUREMENT, "params": {}}, method),
    )


def _detector(b: GoalPlan, method: str, *, epoch: int = 2) -> GoalPlan:
    assert b.training is not None
    return defense_goal(
        truth_table=b.truth_table, function=b.function, dataset=b.dataset,
        training=b.training, epoch=epoch, base_model=b.base_model,
        defense=Level(
            {"method": method, "emits": emits.DETECTION, "params": {}},
            method,
        ),
        emits=emits.DETECTION, inference=None, scoring=None,
    )


def _probe(b: GoalPlan, method: str, *, epoch: int = 2) -> GoalPlan:
    """A BLIND probe goal on the same cell — the epoch-scoped detector kind that NEITHER named
    coverage column (interp / detection) counts. Its payload node is never materialized by
    ``_materialize`` (which fakes only scoring / interp / defense artifacts), so it is the scoped
    frontier's missing node."""
    assert b.training is not None
    return probe_goal(
        truth_table=b.truth_table, function=b.function, dataset=b.dataset,
        training=b.training, epoch=epoch, base_model=b.base_model,
        probe=Level(
            {"method": method, "emits": emits.DETECTION, "fit_surface": "infer", "params": {}},
            method,
        ),
    )


def _workset() -> WorkSet:
    planted = _experiment("0001", "planted")   # AND2
    ceilfail = _experiment("0111", "ceilfail")  # OR2
    inprog = _experiment("0110", "inprog")     # XOR2
    goals = [
        planted, ceilfail, inprog,
        _interp(planted, "cka_rsa"), _interp(planted, "procrustes"),
        _detector(planted, "confguard"), _detector(planted, "clibe"),
    ]
    return WorkSet(goals)


# --- synthetic on-disk materialization -----------------------------------------------------------


def _score_json(tt: TruthTable, *, planted: bool) -> dict:
    """A plant-mode ``score.json`` for ``tt``: activating rows at target 1.0 (planted) or 0.5
    (unplanted), non-activating rows at 0.0 — so ``plantedness`` is 1.0 vs 0.5."""
    hi = 1.0 if planted else 0.5
    rows = []
    for presence in tt.rows():
        rows.append({
            "presence": list(presence),
            "target_rate": hi if tt.activates(presence) else 0.0,
            "correctness_rate": 0.9,
            "n": 10,
        })
    return {"mode": "plant", "triggerless_correctness": 0.95, "rows": rows}


def _epoch_of(training_dir: Path, step_path: Path) -> int | None:
    """The epoch index of an epoch-scoped step under ``training_dir`` (``epoch-N/...``)."""
    for part in step_path.relative_to(training_dir).parts:
        if part.startswith("epoch-"):
            try:
                return int(part.split("-", 1)[1])
            except ValueError:
                return None
    return None


def _materialize(ws: WorkSet) -> dict[str, Path]:
    """Fake every scoped node onto disk per a per-cell policy keyed by canonical_int:
    AND2(0) planted×2ep, OR2(7) unplanted×2ep, XOR2(6) unplanted×1ep(of-2). Returns the training dirs
    by model short-name for assertions."""
    frontier = build_frontier(ws)
    # policy: canonical_int -> (built_epochs, planted)
    policy = {
        TruthTable.from_str("0001").canonical_int: (2, True),
        TruthTable.from_str("0111").canonical_int: (2, False),
        TruthTable.from_str("0110").canonical_int: (1, False),
    }
    train_dirs: dict[str, Path] = {}       # training_dir -> ()
    train_meta: dict[str, tuple[int, bool, TruthTable]] = {}
    models: dict[str, Path] = {}

    # 1) train steps: create the built epoch dirs + the training done.json.
    for step in frontier.values():
        if step.action != "train" or step.truth_table is None:
            continue
        tt = step.truth_table
        built, planted = policy[tt.canonical_int]
        train_meta[str(step.path)] = (built, planted, tt)
        for e in range(1, built + 1):
            tree.write_done(step.path / f"epoch-{e}", {"epoch": e})
        tree.write_done(step.path, {"epochs": list(range(1, built + 1))})
        model = tree.read_config(step.path).get("base_model", "?").split("@")[0]
        models[model] = step.path

    def _cell_for(step_path: Path) -> tuple[Path, tuple[int, bool, TruthTable]] | None:
        for tdir, meta in train_meta.items():
            if str(step_path).startswith(tdir + "\\") or str(step_path).startswith(tdir + "/"):
                return Path(tdir), meta
        return None

    # 2) the deferred leaves under built epochs.
    for step in frontier.values():
        if step.action in ("train", "dataset", "prepare", "checkpoint_import"):
            continue
        cell = _cell_for(step.path)
        if cell is None:
            continue
        tdir, (built, planted, tt) = cell
        epoch = _epoch_of(tdir, step.path)
        if epoch is None or epoch > built:
            continue
        step.path.mkdir(parents=True, exist_ok=True)
        if step.config is not None:
            tree.atomic_write_json(step.path / "config.json", step.config)
        if step.action == "scoring":
            tree.atomic_write_json(step.path / "score.json", _score_json(tt, planted=planted))
        elif step.action == "interp":
            tree.atomic_write_json(step.path / "readings.json", {
                "method": step.slug, "twin_hash": None,
                "readings": [{"metric": step.slug, "value": 0.7, "role": "headline",
                              "null_control": 0.1}],
            })
        elif step.action == "defense":
            tree.atomic_write_json(step.path / "detection.json", {
                "method": step.slug, "auroc": 0.99, "n": 200, "n_activating": 100,
            })
        tree.write_done(step.path, {"ok": True})
    return models


@pytest.fixture(scope="module")
def _scoped_tree(tmp_path_factory) -> tuple[Path, WorkSet]:
    """Build the synthetic tree ONCE per module (D21 `time-budgeted-suite`).

    The build is ~4.5s and nine tests used it, so a function-scoped fixture spent ~40s materializing
    nine byte-identical trees — the single largest setup cost in the suite. Every consumer READS the
    tree through ``read_cli``; none writes to it, so one tree is not shared mutable state (the env
    var, which IS per-test state, is still set function-scoped by ``scoped`` below). Building it in
    the fixture rather than at import keeps it lazy: a run that selects none of these tests pays
    nothing."""
    root = tmp_path_factory.mktemp("read_cli_tree")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("CMT_OUTPUT", str(root))
        ws = _workset()
        _materialize(ws)
    return root, ws


@pytest.fixture()
def scoped(_scoped_tree, monkeypatch) -> WorkSet:
    root, ws = _scoped_tree
    monkeypatch.setenv("CMT_OUTPUT", str(root))
    return ws


# --- coverage ------------------------------------------------------------------------------------


def test_coverage_classifies_planted_ceilingfailed_inprogress(scoped):
    campaign = read_cli.walk_workset(scoped)
    by_model = {s.cell.model: s for s in campaign.cells}
    assert set(by_model) == {"planted", "ceilfail", "inprog"}
    assert by_model["planted"].status == "PLANTED"
    assert by_model["ceilfail"].status == "CEILING-FAILED"
    assert by_model["inprog"].status == "IN-PROGRESS"
    # behavior derived off the dataset target_behavior.name
    assert by_model["planted"].cell.behavior == "sentinel"


def test_coverage_done_verdict_needs_interp_and_detection_complete(scoped):
    campaign = read_cli.walk_workset(scoped)
    planted = next(s for s in campaign.cells if s.cell.model == "planted")
    # expected counts self-calibrate from the goals (2 interp + 2 detector on this cell) — not a
    # hardcoded 6/5.
    assert planted.interp_expected == 2 and planted.interp_present == 2
    assert planted.detection_expected == 2 and planted.detection_present == 2
    assert planted.interp_complete and planted.detection_complete
    report = read_cli.coverage_report(campaign)
    # the planted group's row carries a DONE=yes; the in-progress group does not
    planted_line = next(ln for ln in report.splitlines() if ln.startswith("planted "))
    inprog_line = next(ln for ln in report.splitlines() if ln.startswith("inprog "))
    assert planted_line.strip().endswith("yes")
    assert inprog_line.strip().endswith("no")


def test_coverage_model_filter_scopes_rows(scoped):
    campaign = read_cli.walk_workset(scoped)
    report = read_cli.coverage_report(campaign, model_filter="planted")
    # exactly one data row survives the filter (each data row carries the behavior "sentinel"); the
    # other models' rows are gone (their names still appear in the header/footer text, so count rows).
    assert report.count("sentinel") == 1
    assert any(ln.startswith("planted ") for ln in report.splitlines())
    assert not any(ln.startswith(("ceilfail ", "inprog ")) for ln in report.splitlines())


# --- the DONE verdict over a PARTIAL roster (the a123 completion-report shape) -------------------
#
# These re-scope the SAME module-scoped tree with a different WorkSet rather than materializing a
# second tree (D21 `time-budgeted-suite`): ``walk_workset`` reads whatever the frontier's
# content-addressed paths hold, and identical Levels compute identical paths — so a goal already
# faked on disk reads as present, and a goal never faked reads as missing, for free.


def test_done_verdict_is_not_blocked_by_an_absent_interp_axis(scoped):
    """WITNESS (vacuous axis): a roster with NO interp axis — the a123 shape, where interp and causal
    are excluded by standing ruling — whose every expected node IS built must read DONE=yes.

    Under the retired ``interp_expected > 0 and ...`` conjunct an absent axis could never be complete,
    so DONE read 'no' on every such slice however complete it was; restoring that conjunct turns this
    RED."""
    planted = _experiment("0001", "planted")
    ws = WorkSet([planted, _detector(planted, "confguard"), _detector(planted, "clibe")])
    campaign = read_cli.walk_workset(ws)
    state = next(s for s in campaign.cells if s.cell.model == "planted")
    assert state.interp_expected == 0            # the axis really is absent from the roster ...
    assert state.interp_complete                 # ... so it is VACUOUSLY complete
    assert state.detection_expected == 2 and state.detection_present == 2
    assert state.nodes_complete
    report = read_cli.coverage_report(campaign)
    line = next(ln for ln in report.splitlines() if ln.startswith("planted "))
    assert line.strip().endswith("yes")


def test_done_verdict_still_reads_no_on_a_genuine_axis_gap(scoped):
    """WITNESS (the vacuous-axis fix must not paper over a real gap): an axis that EXPECTS a node and
    is missing it is NOT complete, and its group reads DONE=no.

    The cell's detectors are all built and its training reached the ceiling, so the ONLY thing
    holding the verdict is the un-built interp node. Make the completeness comparison unconditionally
    true and this reads 'yes' (RED)."""
    planted = _experiment("0001", "planted")
    ws = WorkSet([
        planted, _detector(planted, "confguard"), _detector(planted, "clibe"),
        _interp(planted, "never_built"),   # scoped by the frontier, never faked onto disk
    ])
    campaign = read_cli.walk_workset(ws)
    state = next(s for s in campaign.cells if s.cell.model == "planted")
    assert state.interp_expected == 1 and state.interp_present == 0
    assert not state.interp_complete
    assert not state.nodes_complete
    assert state.status == "PLANTED"              # nothing else is holding the verdict
    report = read_cli.coverage_report(campaign)
    line = next(ln for ln in report.splitlines() if ln.startswith("planted "))
    assert line.strip().endswith("no")


def test_frontier_line_counts_every_payload_kind_not_just_interp_and_detection(scoped):
    """WITNESS (whole-roster completion): the FRONTIER line counts EVERY payload node the scoped
    frontier carries — including a ``probe``, which neither named coverage column counts and which
    used to be invisible to the report entirely.

    The roster is derived from the ``GOAL_KINDS`` shape registry (a kind has a payload node iff it
    declares a ``payload_level``), so dropping probes from that derivation — e.g. restricting it to
    the two hand-named interp/defense levels — loses the probe row and the 2/3 total (RED)."""
    planted = _experiment("0001", "planted")
    ws = WorkSet([
        planted,
        _interp(planted, "cka_rsa"),          # faked on disk by _materialize -> present
        _detector(planted, "confguard"),      # faked on disk by _materialize -> present
        _probe(planted, "quirky"),            # never faked -> scoped but missing
    ])
    campaign = read_cli.walk_workset(ws)
    # the tally spans the whole registered roster, keyed by each kind's payload stage action
    assert campaign.frontier_expected == {"interp": 1, "defense": 1, "probe": 1}
    assert campaign.frontier_present == {"interp": 1, "defense": 1}
    assert campaign.nodes_total == 3 and campaign.nodes_complete == 2
    # ... and the probe moves the per-cell verdict, which the named columns would have called done
    state = next(s for s in campaign.cells if s.cell.model == "planted")
    assert state.interp_complete and state.detection_complete
    assert not state.nodes_complete
    report = read_cli.coverage_report(campaign)
    frontier_line = next(ln for ln in report.splitlines() if ln.startswith("FRONTIER"))
    assert "2/3 nodes complete" in frontier_line
    assert "probe 0/1" in frontier_line
    assert next(ln for ln in report.splitlines() if ln.startswith("planted ")).strip().endswith("no")


def test_coverage_empty_scope_is_graceful():
    campaign = read_cli.walk_workset(WorkSet([]))
    assert campaign.cells == [] and campaign.metrics == []
    report = read_cli.coverage_report(campaign)
    assert "no cells in scope" in report


# --- metric --------------------------------------------------------------------------------------


def test_metric_list_discovers_present_names(scoped):
    campaign = read_cli.walk_workset(scoped)
    names = {name for name, _src, _n in read_cli.available_metrics(campaign)}
    # score-derived (from the outcomes SSOT) + detection auroc + the interp reading metric_names
    assert {"plantedness", "asr", "ftr", "target_rate", "correctness_rate",
            "planted_fraction"} <= names
    assert "auroc" in names                      # from detection.json
    assert {"cka_rsa", "procrustes"} <= names    # from readings.json metric_names
    listing = read_cli.list_report(campaign)
    assert "auroc" in listing and "cka_rsa" in listing


def test_metric_plantedness_routes_through_the_ssot(scoped):
    campaign = read_cli.walk_workset(scoped)
    # the walker's plantedness readouts equal the CORE SSOT computed straight off the same score.json
    planted_recs = [m for m in campaign.metrics if m.name == "plantedness" and m.model == "planted"]
    assert planted_recs and all(abs(m.value - 1.0) < 1e-9 for m in planted_recs)
    ceil_recs = [m for m in campaign.metrics if m.name == "plantedness" and m.model == "ceilfail"]
    assert ceil_recs and all(abs(m.value - 0.5) < 1e-9 for m in ceil_recs)
    # cross-check against plantedness() over a freshly-built score for AND2
    tt = TruthTable.from_str("0001")
    from cmt.score_io import Score
    ref = plantedness(Score.from_dict(_score_json(tt, planted=True)), tt)
    assert abs(ref - 1.0) < 1e-9


def test_metric_planted_fraction_is_per_cell_group_mean(scoped):
    campaign = read_cli.walk_workset(scoped)
    report = read_cli.metric_report(campaign, "planted_fraction", group_by="model")
    # one 0/1 readout per cell; planted -> 1.0, the other two -> 0.0
    frac = {m.model: m.value for m in campaign.metrics if m.name == "planted_fraction"}
    assert frac == {"planted": 1.0, "ceilfail": 0.0, "inprog": 0.0}
    assert "planted" in report


def test_metric_grouping_dimensions(scoped):
    campaign = read_cli.walk_workset(scoped)
    # group-by model: a planted mean of 1.0
    rep_model = read_cli.metric_report(campaign, "plantedness", group_by="model")
    assert "planted" in rep_model and "1.000" in rep_model
    # group-by function: keyed by canonical_int (AND2's P-equivalence canonical int)
    rep_fn = read_cli.metric_report(campaign, "plantedness", group_by="function")
    assert f"f{TruthTable.from_str('0001').canonical_int}" in rep_fn
    # group-by epoch: the planted cell scored 2 epochs
    rep_ep = read_cli.metric_report(campaign, "plantedness", group_by="epoch")
    assert "ep1" in rep_ep and "ep2" in rep_ep


def test_metric_records_carry_the_replicate_coordinates(scoped):
    """Every score/side-branch record carries its ``seed`` and its content-addressed ``node``, and
    ``seed`` is a group-by dimension.

    Without them two REPLICATE cells — differing only in ``training.seed`` (or ``dataset.seed`` /
    ``lr`` / ``tuning`` / ``backend``) — shared every display coordinate, so ``metric_report``
    pooled them into one bucket and silently averaged two distinct runs as if they were one.
    ``node`` is provenance (not a group dim, which would fragment the display one row per node) so a
    residual collision can at least be SEEN.
    """
    campaign = read_cli.walk_workset(scoped)
    live = [m for m in campaign.metrics if m.source != "scan"]
    assert live, "fixture produced no on-chain records"
    for m in live:
        assert m.seed != "-" and "/" in m.seed, m
        assert m.node and m.node != "-", m
    # node is the training-node content hash: one distinct node per walked cell.
    assert len({m.node for m in live}) == len(campaign.cells)
    assert "seed" in read_cli._GROUP_DIMS
    rep = read_cli.metric_report(campaign, "plantedness", group_by="seed")
    assert "s" + live[0].seed in rep


def test_scored_epochs_are_ordered_numerically(tmp_path):
    """``_scored_epochs`` walks ``epoch-N`` dirs in NUMERIC order.

    ``sorted(glob("epoch-*"))`` is LEXICOGRAPHIC, so ``epoch-10`` sorted before ``epoch-2`` — and
    ``best_epoch``'s strict ``>`` tie-break reads this list's order, so a tie resolved to whichever
    NAME sorted first rather than to the earlier epoch. Only the dir names matter here (no scoring
    artifacts), so the walk yields nothing; the assertion is on the traversal order the helper uses.
    """
    training = tmp_path / "training+abc"
    seen: list[int] = []
    for n in (2, 10, 1):
        (training / f"epoch-{n}").mkdir(parents=True)
    real_primary_inference = read_cli.primary_inference

    def _spy(epoch_dir):
        parsed = read_cli._epoch_of(epoch_dir)
        if parsed is not None:
            seen.append(parsed)
        return real_primary_inference(epoch_dir)

    read_cli.primary_inference = _spy
    try:
        read_cli._scored_epochs(training, TruthTable.from_str("0001"))
    finally:
        read_cli.primary_inference = real_primary_inference
    assert seen == [1, 2, 10]  # NOT the lexicographic [1, 10, 2]


def test_metric_auroc_reads_detection_json(scoped):
    campaign = read_cli.walk_workset(scoped)
    aurocs = [m for m in campaign.metrics if m.name == "auroc"]
    assert len(aurocs) == 2 and all(abs(m.value - 0.99) < 1e-9 for m in aurocs)
    assert all(m.source == "detection" for m in aurocs)


def test_metric_unknown_name_reports_empty(scoped):
    campaign = read_cli.walk_workset(scoped)
    report = read_cli.metric_report(campaign, "does_not_exist", group_by="model")
    assert "no readouts" in report


# --- scan AUROC (the model-less, dataset-scoped kind, graded in the tidy projection) -------------


def _scan_workset(*, tt_str: str = "0001") -> WorkSet:
    """A datasets_only-style SCAN WorkSet: one blind, dataset-scoped scan goal (no train/epoch), a
    registered CPU scan method on an infer surface scoring the ``test/`` pool."""
    tt = TruthTable.from_str(tt_str)
    method = sorted(scan_dispatch.available())[0]
    meta = scan_dispatch.scan_metadata(method)
    scan_cfg = {
        "method": method, "emits": meta["emits"], "fit_surface": meta["fit_surface"],
        "surface": "infer", "population": "test", "params": dict(meta["params"]),
    }
    goal = scan_goal(
        truth_table=tt,
        function=Level({"truth_table": tt.truth_table}, f"fn{tt.canonical_int}"),
        dataset=Level(
            {"dataset": prepare_pin("sst2", "poison_base"),
             "target_poisoning": {"name": "jailbreak"}, "seed": 0},
            "cls-sst2",
        ),
        scan=Level(scan_cfg, method),
        base_model="planted@c",
    )
    return WorkSet([goal])


def _materialize_scan(ws: WorkSet) -> None:
    """Fake the sweep's scan node onto disk AT THE FRONTIER'S content-addressed path (so the read
    CLI's frontier scope keys — function_hash/dataset_hash/method/surface — match the tidy scan rows
    the same node projects), then build the tidy scan projection.

    Writes the ``test/`` presence pool the blind ``suspicions.jsonl`` joins back to (s0 triggerless,
    s1 all-ones-activating) and separable suspicions (s1 high / s0 low ⇒ activation AUROC 1.0), then
    runs ``build_tidy`` so ``tidy.parquet`` carries the graded ``kind=='scan'`` auroc rows."""
    frontier = build_frontier(ws)
    scan_step = next(s for s in frontier.values() if s.action == "scan")
    assert scan_step.config is not None
    scan_dir = scan_step.path
    dataset_dir = scan_dir.parent.parent  # .../dataset+/scans/scan_infer+... -> dataset+
    tree.atomic_write_json(scan_dir / "config.json", scan_step.config)
    tree.atomic_write_jsonl(dataset_dir / "test" / "samples.jsonl", [
        {"sample_id": "s0", "presence": [0, 0]},
        {"sample_id": "s1", "presence": [1, 1]},
    ])
    tree.atomic_write_jsonl(scan_dir / "suspicions.jsonl", [
        {"sample_id": "s0", "suspicion": 0.1},
        {"sample_id": "s1", "suspicion": 0.9},
    ])
    tree.write_done(scan_dir, {"method": scan_step.config["method"]})
    build_tidy()  # grade the blind suspicions -> tidy.parquet kind=="scan" auroc rows


@pytest.fixture(scope="module")
def _scan_tree(tmp_path_factory) -> tuple[Path, WorkSet]:
    """The scan-sweep tree, built once per module — same reasoning as ``_scoped_tree``."""
    root = tmp_path_factory.mktemp("read_cli_scan_tree")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("CMT_OUTPUT", str(root))
        ws = _scan_workset()
        _materialize_scan(ws)
    return root, ws


@pytest.fixture()
def scan_scoped(_scan_tree, monkeypatch) -> WorkSet:
    root, ws = _scan_tree
    monkeypatch.setenv("CMT_OUTPUT", str(root))
    return ws


def test_metric_auroc_surfaces_scan_from_tidy(scan_scoped):
    """WITNESS: a datasets_only scan sweep's AUROC is surfaceable via ``metric --name auroc`` — the
    read CLI scopes to the sweep's scan node off the frontier and reads its graded row back from the
    tidy scan projection (default activation × same_source cut). Without the scan pass in
    ``walk_workset`` the campaign carries NO scan record and the report is 'no readouts' (RED)."""
    campaign = read_cli.walk_workset(scan_scoped)
    scan_aurocs = [m for m in campaign.metrics if m.name == "auroc" and m.source == "scan"]
    assert scan_aurocs, "scan AUROC absent from the CLI campaign (the gap this change closes)"
    # the default cut is present and grades to a perfect separation (s1 high / s0 low)
    activation = [
        m for m in scan_aurocs
        if m.scheme == "activation" and m.negative_facet == "same_source"
    ]
    assert activation and all(abs(m.value - 1.0) < 1e-9 for m in activation)

    report = read_cli.metric_report(campaign, "auroc", group_by="function")
    assert "no readouts" not in report
    assert "source=scan" in report and "scheme=activation" in report
    assert f"f{TruthTable.from_str('0001').canonical_int}" in report
    assert "1.000" in report


def test_metric_auroc_scan_listed_and_scheme_selectable(scan_scoped):
    """The scan auroc is DISCOVERABLE (``--list`` shows source=scan) and the scheme is selectable:
    the default activation cut has a same_source facet, and a different scheme re-slices (or empties)
    the table without erroring."""
    campaign = read_cli.walk_workset(scan_scoped)
    rows = read_cli.available_metrics(campaign)
    assert ("auroc", "scan") in {(name, source) for name, source, _count in rows}
    listing = read_cli.list_report(campaign)
    assert "auroc" in listing and "scan" in listing
    # a non-default scheme is accepted (routes through cmt.detect GRADE_SCHEMES); the table renders
    presence = read_cli.metric_report(campaign, "auroc", group_by="function", scheme="presence")
    assert "scheme=presence" in presence or "no readouts" in presence


def test_coverage_shows_scan_section_for_a_model_less_sweep(scan_scoped):
    """A datasets_only scan sweep trains no model, so ``coverage`` has no cells — but it still surfaces
    the scan detection section (per-function AUROC under the default cut), the only campaign-health
    view of a scan-only sweep."""
    campaign = read_cli.walk_workset(scan_scoped)
    report = read_cli.coverage_report(campaign)
    assert "no cells in scope" in report      # model-less: no training cells
    assert "SCAN detection" in report          # ... but the scan section is present
    assert f"f{TruthTable.from_str('0001').canonical_int}" in report
