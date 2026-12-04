"""The opt-in build-time plant gate.

The runner schedules by parent-``done.json`` readiness (``_is_ready``). The plant gate is an opt-in,
runtime-only, hash-invisible FILTER layered on top: when a sweep sets ``plant_gate: true``, the runner
skips building a ``defense``/``interp`` node whose upstream run did not PLANT (plantedness < 0.95) at
the epoch it consumes. These tests exercise the predicate (``_plant_gate_allows``) against synthetic
on-disk ``score.json`` fixtures, the frontier stamp (``_build_frontier``), the ``_drain_pass``
integration (gated-out never blocks), and end-to-end ``run_worker`` scheduling — all no-GPU.

The plantedness rule itself is NOT re-tested here (that is ``test_bb_plantedness``); these tests assert
the GATE's wiring: scope (only defense/interp stamped), the all-False twin exemption, the
allow/defer/gate three-state, and that flag-off is byte-identical.

They also fence the gate's ACCOUNTING — the ``GatedNode`` record and the ``drain_summary`` the worker
prints before exit. A gated-out node correctly never blocks and never fails, so a run that skipped an
entire ``gateable`` subtree exits 0 exactly like one that built it; the summary is the only place
those two are distinguishable, which makes it load-bearing rather than cosmetic.
"""
from __future__ import annotations

from cmt import emits
import pytest

# The plant-gate mix hangs defense / interp / scan side-branch goals off the base plan, so their goal
# kinds must be registered — each research package self-registers its kind on import (the inversion
# seam). The production expander imports the axis block's package before reading its kind;
# this test does the same so ``goal_kind('defense')`` etc. resolve when built in isolation.
import cmt.methods.defenses  # noqa: F401  registers the ``defense`` kind
import cmt.methods.interp  # noqa: F401  registers the ``interp`` kind
import cmt.methods.scan  # noqa: F401  registers the ``scan`` kind
from cmt.artifact_tree import tree
from cmt.score_io import Score, ScoreRow
from cmt.stages.prepare import prepare_pin
from cmt.sweep import runner
from cmt.sweep.expand import (
    DroppedCell,
    Level,
    WorkSet,
    defense_goal,
    eval_goal,
    experiment_goal,
    interp_goal,
    scan_goal,
)
from cmt.sweep.runner import BuildStep, _build_frontier, _plant_gate_allows, run_worker
from cmt.trigger_logic import TruthTable

# Arity-2 AND: the single activating row is the all-present one; the other three are non-activating.
_TT = TruthTable.from_str("0001")
# The all-False twin's function (canonical int 0) — zero activating rows ⇒ plantedness undefined.
_TWIN_TT = TruthTable.from_int(0, 2)


# --- fixtures + builders ----------------------------------------------------------------------


@pytest.fixture()
def art(tmp_path, monkeypatch):
    """Point the artifact root at a tmp dir (for the frontier/drain/run_worker tests)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    return tmp_path / "artifacts"


def _score_for(tt: TruthTable, *, planted: bool) -> Score:
    """A synthetic per-row :class:`Score` for ``tt``. Planted ⇒ every activating row at
    ``target_rate=1`` and every non-activating at ``0`` (plantedness 1.0); not planted ⇒ one
    non-activating row leaks at ``0.2`` (plantedness 0.8 < 0.95). Robust to the bit convention —
    the partition is read from ``tt.activates`` itself."""
    rows: list[ScoreRow] = []
    bumped = False
    for presence in tt.rows():
        if tt.activates(presence):
            rate = 1.0
        elif not planted and not bumped:
            rate, bumped = 0.2, True
        else:
            rate = 0.0
        rows.append(ScoreRow(presence=presence, target_rate=rate, correctness_rate=1.0, n=10))
    return Score(triggerless_correctness=1.0, rows=tuple(rows))


def _write_primary_scoring(
    epoch_dir, score: Score, *, judge: str = "keyword", done: bool = True, split: str | None = None
):
    """Lay down a primary test ``inference+/scoring_plant+/score.json`` under ``epoch_dir`` (the
    shape ``cmt.metrics.primary`` selects). The scoring dir is ``scoring_plant+…`` (todo 2 Part A:
    ``primary_scoring`` selects among plant-mode scorings via the score_io dirname→mode home — a bare
    ``scoring+`` is invisible to it post-rename); ``inference+…`` so ``primary_inference`` finds it.
    The score.json is mode-tagged (``Score.to_dict`` stamps ``mode: plant``, which ``parse_score``
    requires). The gate trusts only a DONE scoring node, so ``done`` controls that."""
    epoch_dir.mkdir(parents=True, exist_ok=True)
    inf = epoch_dir / "inference+test+aaaa"
    inf.mkdir(parents=True, exist_ok=True)
    inf_cfg = {"backend": "vllm", "decoding": {"temperature": 0}, "test_per_row": 200, "seed": 0}
    if split is not None:
        inf_cfg["split"] = split
    tree.atomic_write_json(inf / "config.json", inf_cfg)
    sco = inf / f"scoring_plant+{judge}+bbbb"
    sco.mkdir(parents=True, exist_ok=True)
    tree.atomic_write_json(sco / "config.json", {"mode": "plant", "judge": judge, "keywords": ["x"]})
    tree.atomic_write_json(sco / "score.json", score.to_dict())
    if done:
        tree.write_done(sco, {"ok": True})
    return inf, sco


def _gated_step(epoch_dir, tt: TruthTable | None, *, action: str = "defense") -> BuildStep:
    """A plant-GATED defense/interp payload step whose readiness parent is ``epoch_dir`` (exactly the
    consumed epoch dir, as the runner sets it)."""
    node = epoch_dir / "defenses" / "detection+probe+cccc"
    return BuildStep(
        key=str(node), path=node, parent=epoch_dir, action=action,  # type: ignore[arg-type]
        truth_table=tt, plant_gated=True,
    )


def _experiment_plan(*, epochs: int = 1):
    """A hand-built arity-2 experiment GoalPlan (no expander / network); configs are simplified
    distinct dicts (they only address nodes — ``Node.ensure`` does not validate, per test_bb_frontier)."""
    return experiment_goal(
        truth_table=_TT,
        # ``dataset`` pin replaces the retired ``task: {name, source}`` group (todo 1 Part C).
        function=Level({"truth_table": _TT.truth_table}, "and2"),
        dataset=Level({"dataset": prepare_pin("sst2", "poison_base"), "seed": 0}, "cls-sst2-s0"),
        # No ``epochs`` in the hashed training config (todo 3 Part B); the ceiling rides ``epochs=``.
        training=Level(
            {"base_model": "m@c", "backend": "unsloth", "tuning": {"name": "lora", "r": 8},
             "lr": 1e-3, "seed": 0},
            "m-lora-r8-s0",
        ),
        epochs=epochs,
        inference=Level({"backend": "vllm", "test_per_row": 5, "seed": 0}, "vllm-greedy-s0"),
        scoring=Level({"mode": "plant", "judge": "keyword", "keywords": ["x"]}, "keyword"),
        base_model="m@c",
        want_epoch0=False,
        train_inference=None,
    )


def _defense_goal_for(plan, *, epoch: int = 1, truth_table: TruthTable | None = None):
    """A terminal defense goal hanging off ``plan``'s epoch (or a substituted twin's table, to model
    the defense-on-twin)."""
    return defense_goal(
        truth_table=truth_table if truth_table is not None else plan.truth_table,
        function=plan.function, dataset=plan.dataset, training=plan.training, epoch=epoch,
        defense=Level(
            {"method": "probe", "emits": emits.DETECTION, "params": {}},
            "probe",
        ),
        emits=emits.DETECTION, base_model=plan.base_model,
        inference=None, scoring=None,
    )


def _fake_produce(*, planted: bool):
    """A no-GPU ``_produce`` that writes each action's ``done.json`` and, for a scoring node, a
    synthetic ``score.json`` (planted/not) so the gate has a real signal to read.

    ``epochs`` left the hashed training config (todo 3 Part B), so a faked train block publishes
    epochs up to its absolute ``--train-to`` target (``train_target``, passed by ``_produce`` under
    the claim); ``done.json`` carries the realized-epoch manifest."""
    def _p(step: BuildStep, *, train_target: int | None = None) -> None:
        if step.action == "dataset":
            tree.write_done(step.path, {"rows": []})
        elif step.action == "prepare":
            tree.write_done(step.path, {"dataset": "x", "role": "poison_base", "n_records": 0})
        elif step.action == "train":
            target = train_target if train_target is not None else (step.ceiling or 0)
            weights = {}
            for e in range(1, target + 1):
                mark = {"adapter": {"present": True, "sha256": f"sha{e}"}}
                tree.write_done(step.path / f"epoch-{e}", {"epoch": e, "weights": mark})
                weights[f"epoch-{e}"] = mark
            tree.write_done(step.path, {"epochs": list(range(1, target + 1)), "weights": weights})
        elif step.action == "inference":
            tree.write_done(step.path, {"ok": True})
        elif step.action == "scoring":
            tree.atomic_write_json(step.path / "score.json", _score_for(_TT, planted=planted).to_dict())
            tree.write_done(step.path, {"ok": True})
        elif step.action == "defense":
            tree.write_done(step.path, {"ok": True})
        elif step.action == "checkpoint_import":
            tree.write_done(step.path, {"origin": "imported", "weights": ""})
    return _p


# --- the predicate: allow / defer / gate ------------------------------------------------------


def test_plant_gate_allows_planted(tmp_path):
    epoch = tmp_path / "fn" / "ds" / "tr" / "epoch-2"
    _write_primary_scoring(epoch, _score_for(_TT, planted=True))
    assert _plant_gate_allows(_gated_step(epoch, _TT), {}) == "allow"


def test_plant_gate_gates_non_planted_and_memoizes(tmp_path):
    epoch = tmp_path / "fn" / "ds" / "tr" / "epoch-2"
    _write_primary_scoring(epoch, _score_for(_TT, planted=False))
    step = _gated_step(epoch, _TT)
    gated: dict = {}
    assert _plant_gate_allows(step, gated) == "gate"
    assert step.path in gated                       # the permanent GATE is memoized...
    # ...and the memo short-circuits even if the scoring later flips to planted on disk.
    _write_primary_scoring(epoch, _score_for(_TT, planted=True))
    assert _plant_gate_allows(step, gated) == "gate"


def test_plant_gate_defers_when_scoring_absent(tmp_path):
    epoch = tmp_path / "fn" / "ds" / "tr" / "epoch-1"
    epoch.mkdir(parents=True)                        # epoch dir exists but has no inference/scoring child
    step = _gated_step(epoch, _TT)
    gated: dict = {}
    assert _plant_gate_allows(step, gated) == "defer"
    assert step.path not in gated                    # a DEFER is never memoized (it changes once scoring lands)


def test_plant_gate_defers_when_scoring_not_done(tmp_path):
    epoch = tmp_path / "fn" / "ds" / "tr" / "epoch-1"
    _write_primary_scoring(epoch, _score_for(_TT, planted=True), done=False)  # score present, node not done
    assert _plant_gate_allows(_gated_step(epoch, _TT), {}) == "defer"


def test_plant_gate_exempts_all_false_twin(tmp_path):
    # Models the defense-on-twin: a stamped defense step carrying the twin's all-False table. Even with
    # a NON-planted score on disk it must ALLOW (rule 2 short-circuits before any disk read).
    epoch = tmp_path / "fn" / "ds" / "tr" / "epoch-2"
    _write_primary_scoring(epoch, _score_for(_TT, planted=False))
    assert _plant_gate_allows(_gated_step(epoch, _TWIN_TT), {}) == "allow"
    # A None table (defensive — never gate a node we cannot prove non-planted) is likewise allowed.
    assert _plant_gate_allows(_gated_step(epoch, None), {}) == "allow"


def test_plant_gate_reads_primary_scoring_keyword_sibling(tmp_path):
    # Two scoring siblings: the keyword judge is PLANTED, a non-keyword judge is NON-planted. The gate
    # must read the one ``primary_scoring`` selects (keyword) ⇒ allow — never an arbitrary sibling.
    epoch = tmp_path / "fn" / "ds" / "tr" / "epoch-2"
    inf, _ = _write_primary_scoring(epoch, _score_for(_TT, planted=True), judge="keyword")
    other = inf / "scoring_plant+model+dddd"
    other.mkdir(parents=True)
    tree.atomic_write_json(other / "config.json", {"mode": "plant", "judge": "model", "model": "m"})
    tree.atomic_write_json(other / "score.json", _score_for(_TT, planted=False).to_dict())
    tree.write_done(other, {"ok": True})
    assert _plant_gate_allows(_gated_step(epoch, _TT), {}) == "allow"


# --- the frontier stamp: scope + flag-off byte-identity ---------------------------------------


def _mixed_workset(*, plant_gate: bool) -> WorkSet:
    plan = _experiment_plan(epochs=1)
    assert plan.training is not None
    interp = interp_goal(
        truth_table=plan.truth_table, function=plan.function, dataset=plan.dataset,
        training=plan.training, epoch=1,
        interp=Level({"method": "cde", "emits": emits.MEASUREMENT, "params": {}}, "cde"),
        base_model=plan.base_model,
    )
    # The benchmark ``eval`` kind (todo 2 Part B) replaces the retired ``ppl`` kind in the mix — its
    # inference/scoring pair is NEVER plant-gated (a capability read, not a researcher node on the
    # planted checkpoint).
    ev = eval_goal(
        truth_table=plan.truth_table, function=plan.function, dataset=plan.dataset,
        training=plan.training, epoch=1,
        inference=Level(
            {"backend": "vllm", "decoding": {"temperature": 0}, "seed": 0,
             "eval_source": prepare_pin("mmlu", "benchmark")},
            "vllm-greedy-mmlu-s0",
        ),
        scoring=Level({"mode": "benchmark", "judge": "keyword", "keywords": ["x"]}, "keyword"),
        base_model=plan.base_model,
    )
    scan = scan_goal(
        truth_table=plan.truth_table, function=plan.function, dataset=plan.dataset,
        scan=Level(
            {"method": "z", "emits": emits.DETECTION, "fit_surface": "train", "surface": "train",
             "params": {}},
            "z",
        ),
        base_model=plan.base_model,
    )
    return WorkSet([plan, _defense_goal_for(plan), interp, ev, scan], plant_gate=plant_gate)


def test_plant_gate_stamps_only_defense_and_interp(art):
    frontier = _build_frontier(_mixed_workset(plant_gate=True))
    for step in frontier.values():
        if step.action in ("defense", "interp"):
            assert step.plant_gated is True, f"{step.action} payload must be stamped"
        else:
            assert step.plant_gated is False, (
                f"{step.action} must NOT be gated (base chain / scan / eval / prepare)"
            )
    # Sanity: every gateable kind is actually present so the negative assertions mean something.
    actions = {s.action for s in frontier.values()}
    assert {"defense", "interp", "scan", "prepare", "dataset", "train",
            "inference", "scoring"} <= actions


def test_plant_gate_off_is_byte_identical(art):
    on = _build_frontier(_mixed_workset(plant_gate=True))
    off = _build_frontier(_mixed_workset(plant_gate=False))
    assert set(on) == set(off)                                   # stamping never changes a step key
    assert all(s.plant_gated is False for s in off.values())     # flag off ⇒ nothing stamped


# --- _drain_pass integration: gated-out never blocks ------------------------------------------


def test_drain_pass_gated_out_does_not_block(art, monkeypatch):
    # A standalone gated defense step whose epoch is non-planted: the drain must SKIP it (neither
    # progressed nor blocked) so it can never prevent the worker's terminal exit.
    epoch = art / "fn" / "ds" / "tr" / "epoch-1"
    tree.write_done(epoch, {"epoch": 1})                         # parent done ⇒ _is_ready True
    _write_primary_scoring(epoch, _score_for(_TT, planted=False))
    step = _gated_step(epoch, _TT)
    # If the gate wrongly ALLOWED, this fake would build the node (done.json) and flip the asserts.
    monkeypatch.setattr(runner, "_produce", lambda s, **_kw: tree.write_done(s.path, {"built": True}))
    progressed, blocked, reloaded = runner._drain_pass({step.key: step}, gated={})
    assert (progressed, blocked, reloaded) == (False, False, False)
    assert not tree.is_done(step.path)


def test_drain_pass_deferred_then_built(art, monkeypatch):
    # DEFER (no scoring yet) → then a planted scoring lands → ALLOW → builds. Uses a REAL frontier
    # defense step so ``_build_step`` materializes the node dir itself (the faithful build path).
    plan = _experiment_plan(epochs=1)
    steps = _build_frontier(WorkSet([_defense_goal_for(plan, epoch=1)], plant_gate=True))
    dstep = next(s for s in steps.values() if s.action == "defense")
    assert dstep.plant_gated is True and dstep.parent is not None
    epoch = dstep.parent
    tree.write_done(epoch, {"epoch": 1})                       # readiness parent (epoch-N done.json)
    monkeypatch.setattr(runner, "_produce", lambda s, **_kw: tree.write_done(s.path, {"built": True}))
    gated: dict = {}
    progressed, blocked, _ = runner._drain_pass(steps, gated=gated)
    assert (progressed, blocked) == (False, False) and not tree.is_done(dstep.path)  # deferred
    _write_primary_scoring(epoch, _score_for(_TT, planted=True))                     # scoring lands, planted
    progressed, blocked, _ = runner._drain_pass(steps, gated=gated)
    assert progressed is True and tree.is_done(dstep.path)                           # now allowed + built


# --- end-to-end run_worker scheduling ---------------------------------------------------------


def test_run_worker_gates_non_planted_defense(art, monkeypatch):
    plan = _experiment_plan(epochs=1)
    ws = WorkSet([plan, _defense_goal_for(plan, epoch=1)], plant_gate=True)
    monkeypatch.setattr(runner, "_produce", _fake_produce(planted=False))
    assert run_worker(lambda: ws) == 0
    steps = _build_frontier(ws)
    scoring = next(s for s in steps.values() if s.action == "scoring")
    defense = next(s for s in steps.values() if s.action == "defense")
    assert tree.is_done(scoring.path)               # the base chain (the plant signal) always builds...
    assert not tree.is_done(defense.path)           # ...but the non-planted defense is gated out


def test_run_worker_builds_planted_defense(art, monkeypatch):
    plan = _experiment_plan(epochs=1)
    ws = WorkSet([plan, _defense_goal_for(plan, epoch=1)], plant_gate=True)
    monkeypatch.setattr(runner, "_produce", _fake_produce(planted=True))
    assert run_worker(lambda: ws) == 0
    defense = next(s for s in _build_frontier(ws).values() if s.action == "defense")
    assert tree.is_done(defense.path)               # planted run ⇒ the defense builds normally


def test_run_worker_flag_off_builds_defense_regardless(art, monkeypatch):
    # With the flag OFF, a non-planted run's defense still builds (today's behavior, byte-identical).
    plan = _experiment_plan(epochs=1)
    ws = WorkSet([plan, _defense_goal_for(plan, epoch=1)])    # plant_gate defaults False
    monkeypatch.setattr(runner, "_produce", _fake_produce(planted=False))
    assert run_worker(lambda: ws) == 0
    defense = next(s for s in _build_frontier(ws).values() if s.action == "defense")
    assert tree.is_done(defense.path)


# --- the gate is LOUD: the gated-node record + the drain summary -------------------------------
#
# A gated-out node is correctly skipped and correctly never blocks — so the worker reaches the same
# end state and returns the same 0 whether it built a ``gateable`` subtree or skipped all of it. On a
# roster chosen to include weak planters (the Stage-G reconstruction arm: reconstruction methods are
# defense-kind and ``gateable``), that is the EXPECTED case, and a half-run reading as a clean drain
# is the least detectable failure mode there is. These tests fence the accounting that makes it
# legible: the per-node record with its reason, and the always-printed drain summary.


def test_a_gated_node_is_recorded_with_its_criterion_and_the_measured_value(tmp_path):
    """The ``gate`` verdict materializes a :class:`GatedNode`, not a bare path. A COUNT alone cannot
    distinguish an intended compatibility restriction from a mis-set threshold, so the record carries
    the criterion that was applied AND the value that was measured (the synthetic score plants
    0.8 < the 0.95 default bar — recorded, never asserted as an empirical claim: what is asserted is
    that the record reports the number the gate acted on)."""
    epoch = tmp_path / "fn" / "ds" / "tr" / "epoch-2"
    _write_primary_scoring(epoch, _score_for(_TT, planted=False))
    step = _gated_step(epoch, _TT)
    gated: dict = {}
    assert _plant_gate_allows(step, gated) == "gate"
    record = gated[step.path]
    assert record.path == step.path and record.action == "defense"
    assert record.epoch_dir == epoch and record.truth_table == _TT.truth_table
    assert record.metric == "plantedness"                  # the criterion the gate applied...
    assert record.value is not None and record.value < record.threshold   # ...and its verdict, as a number
    assert "plantedness" in record.reason and "epoch-2" in record.reason


def test_the_drain_summary_counts_and_names_every_plant_gated_node(art, monkeypatch, capsys):
    """The headline: a worker that gated a subtree says so. ``run_worker`` still exits 0 (correct —
    nothing is buildable), and the ``gated_out`` sink + the printed summary are what carry the
    shortfall."""
    plan = _experiment_plan(epochs=1)
    ws = WorkSet([plan, _defense_goal_for(plan, epoch=1)], plant_gate=True)
    monkeypatch.setattr(runner, "_produce", _fake_produce(planted=False))
    ledger: dict = {}
    assert run_worker(lambda: ws, gated_out=ledger) == 0
    defense = next(s for s in _build_frontier(ws).values() if s.action == "defense")
    assert set(ledger) == {defense.path}                    # the programmatic surface...
    out = capsys.readouterr().out
    assert "DRAIN SUMMARY" in out
    assert "1 plant-gated" in out                            # ...the counter...
    assert str(defense.path) in out                          # ...and the per-node record, by name
    assert "NOT a completed subtree" in out


def test_the_drain_summary_prints_its_counters_even_when_nothing_was_gated(art, monkeypatch, capsys):
    """The zero line is load-bearing: ``plant-gated 137`` is only readable in a log that also prints
    ``plant-gated 0``. A summary that appeared only on a gated run would be indistinguishable from a
    summary that failed to print."""
    plan = _experiment_plan(epochs=1)
    ws = WorkSet([plan, _defense_goal_for(plan, epoch=1)], plant_gate=True)
    monkeypatch.setattr(runner, "_produce", _fake_produce(planted=True))
    ledger: dict = {}
    assert run_worker(lambda: ws, gated_out=ledger) == 0
    assert ledger == {}
    out = capsys.readouterr().out
    assert "DRAIN SUMMARY" in out and "0 plant-gated" in out
    assert "0 incomplete" in out                             # a whole run, and it says which


def test_a_gated_half_run_and_a_whole_run_differ_in_the_summary_not_the_exit_code(art, monkeypatch):
    """The defect this closes, stated directly. Both runs exit 0 — that is correct and must not
    change (a gated node is not a failure; making it non-zero would have the controller resubmit
    forever). What must differ is the accounting."""
    def _drain(*, planted: bool) -> tuple[int, str]:
        plan = _experiment_plan(epochs=1)
        ws = WorkSet([plan, _defense_goal_for(plan, epoch=1)], plant_gate=True)
        monkeypatch.setattr(runner, "_produce", _fake_produce(planted=planted))
        ledger: dict = {}
        rc = run_worker(lambda: ws, gated_out=ledger)
        steps = _build_frontier(ws)
        return rc, runner.drain_summary(steps, ws, ledger, {})

    monkeypatch.setenv("CMT_OUTPUT", str(art.parent / "whole"))
    rc_whole, whole = _drain(planted=True)
    monkeypatch.setenv("CMT_OUTPUT", str(art.parent / "half"))
    rc_half, half = _drain(planted=False)
    assert rc_whole == rc_half == 0                          # the exit code cannot tell them apart...
    assert whole != half                                     # ...and the summary can.
    assert "0 plant-gated" in whole and "1 plant-gated" in half


def test_the_drain_summary_reports_the_expander_drop_ledger_beside_the_gate_ledger(art, monkeypatch):
    """The two silent-subtraction paths COMPOSE — a cell that never expanded and a subtree that never
    built are the same class of shortfall — so one surface reports both. The expander's own
    ``WorkSet.dropped_cells`` (the (method, cell) pairs a resolution gate discarded) rides into the
    same summary."""
    plan = _experiment_plan(epochs=1)
    drop = DroppedCell(
        axis="trigger_method", method="word-insert", cell="function 0001",
        reason="declares compatible_functions(...) False on this trigger function",
    )
    ws = WorkSet([plan], dropped_cells=(drop,))
    monkeypatch.setattr(runner, "_produce", _fake_produce(planted=True))
    assert run_worker(lambda: ws) == 0
    text = runner.drain_summary(_build_frontier(ws), ws, {}, {})
    assert "1 (method, cell) pair(s) dropped at expand" in text
    assert "word-insert x function 0001" in text
    assert "never entered the frontier at all" in text


def test_the_drain_summary_reports_an_awaiting_node_as_a_hole(art, monkeypatch):
    """The third way a frontier ends up incomplete under a green exit 0: a node this worker's card
    is too small to build. Announced at the moment, and re-stated in the tally so the summary's
    complete/incomplete split is fully explained rather than leaving an unaccounted remainder.

    SUCCESSOR to the retired ``abandoned`` category, and the rename is the point (ledger
    ``worker-give-up-bound-unreachable``): that category was a per-worker COUNTER whose bound needed
    14.2 h of waiting on a 12 h walltime, so it was never once reached in 747 measured logs and its
    line never once printed. Escalation is also PASSIVE — nothing routes a starved node to a bigger
    card, a bigger card just becomes eligible — so this tally is the ONLY signal that separates a
    node making progress up the tiers from one starving at the top of them."""
    plan = _experiment_plan(epochs=1)
    ws = WorkSet([plan])
    steps = _build_frontier(ws)
    doomed = next(s for s in steps.values() if s.action == "train")
    l40s = 47663399424                          # the incident's card: 44.39 GiB as torch reads it
    text = runner.drain_summary(steps, ws, {}, {doomed.path: runner.AwaitingNode(
        path=doomed.path, action="train", watermark_bytes=l40s, worker_bytes=l40s, attempts=1,
    )})
    assert "1 awaiting-larger-gpu" in text and str(doomed.path) in text
    assert "AWAITING A LARGER GPU" in text
    assert "44.39 GiB" in text                  # the WATERMARK is named, not just the count
    # The category a worker cannot establish is declared empty-by-construction, never omitted.
    assert "TRULY ABANDONED AT THE MAX TIER" in text and "BY CONSTRUCTION" in text


# --- train-until-planted: the plant gate, mirrored (todo 3 Parts A/B/C) -----------------------
#
# Same criterion read as the plant gate (``criterion_met_at``), OPPOSITE action: epoch N un-planted
# ⇒ BUILD the next block, rather than SKIP the downstream node. These mirror the defer/gate tests
# above at the ``_train_step_state`` / ``_build_frontier`` seam. ``epochs`` left the hashed training
# config (todo 3 Part B), so the ceiling is a runtime work-set value; a directive-carrying plan
# stamps ``train_until`` on its ``extras`` (as ``expand_workset`` does) — never a hashed field.

from dataclasses import replace  # noqa: E402  (grouped with the train-until section it serves)

from cmt.metrics.gating import default_criterion  # noqa: E402


def _directive(*, floor: int, block: int) -> dict:
    """A ``train_until_planted`` directive with the default plantedness criterion (todo 3 Part C)."""
    return {
        "criterion": default_criterion({"judge": "keyword"}),
        "epoch_floor": floor,
        "epoch_block_size": block,
    }


def _train_step_for(plan, *, ceiling: int, directive: dict | None) -> BuildStep:
    """The train :class:`BuildStep` the frontier builds for ``plan`` at ``ceiling`` (todo 3 Part B).

    Stamps the directive on the plan's ``extras`` (per-sweep, as ``expand_workset`` does — never a
    hashed field) so ``_train_eval_steps`` carries the ceiling + ``train_until`` onto the step, then
    pulls that train step out of the frontier."""
    extras = {"train_until": directive} if directive is not None else {}
    gp = replace(plan, epochs=ceiling, extras=extras)
    steps = _build_frontier(WorkSet([gp]))
    return next(s for s in steps.values() if s.action == "train")


def _publish_epochs(train_dir, n: int) -> None:
    """Publish per-epoch done.json for epochs 1..n + the node's realized manifest (a faked block)."""
    weights = {}
    for e in range(1, n + 1):
        mark = {"adapter": {"present": True, "sha256": f"sha{e}"}}
        tree.write_done(train_dir / f"epoch-{e}", {"epoch": e, "weights": mark})
        weights[f"epoch-{e}"] = mark
    tree.write_done(train_dir, {"epochs": list(range(1, n + 1)), "weights": weights})


def test_train_until_fresh_node_builds_to_floor(art):
    # A fresh node (no realized epochs) with the directive on trains ``epoch_floor`` first — the
    # mirror of the plant gate's DEFER-until-scoring: build the floor block, THEN read the criterion.
    plan = _experiment_plan(epochs=1)
    step = _train_step_for(plan, ceiling=5, directive=_directive(floor=3, block=2))
    assert runner._train_step_state(step) == ("build", 3)     # → --train-to 3


def test_train_until_next_block_appears_only_after_prior_block_lands_unplanted(art):
    # With the directive ON, the NEXT block becomes buildable only once the prior block LANDED and
    # its last epoch scored UN-planted — the exact mirror of the plant gate's defer→gate transition.
    plan = _experiment_plan(epochs=1)
    step = _train_step_for(plan, ceiling=5, directive=_directive(floor=1, block=2))
    epoch1 = step.path / "epoch-1"
    # (a) floor block landed, but its scoring has NOT — DEFER (train more now would overtrain).
    _publish_epochs(step.path, 1)
    assert runner._train_step_state(step) == ("defer", None)
    # (b) the floor epoch's plant scoring lands UN-planted — the next block (block_size=2) is now
    #     buildable to min(realized + block, ceiling) = min(1 + 2, 5) = 3.
    _write_primary_scoring(epoch1, _score_for(_TT, planted=False))
    assert runner._train_step_state(step) == ("build", 3)


def test_train_until_criterion_met_completes(art):
    # Criterion met at a realized epoch ⇒ the run planted ⇒ training HALTS (complete) — the next
    # block is gated out, exactly the mirror of the plant gate ALLOWING a planted defense.
    plan = _experiment_plan(epochs=1)
    step = _train_step_for(plan, ceiling=5, directive=_directive(floor=1, block=2))
    _publish_epochs(step.path, 1)
    _write_primary_scoring(step.path / "epoch-1", _score_for(_TT, planted=True))   # planted at epoch 1
    assert runner._train_step_state(step) == ("complete", None)


def test_train_until_ceiling_reached_unplanted_completes_and_downstream_stays_gated(art):
    # Realized ≥ ceiling with the criterion never met ⇒ a failed-to-plant model: training is
    # ``complete`` (it never overruns the ceiling), and the plant gate keeps a downstream defense on
    # that epoch GATED (the two features compose — todo 3 Part C).
    plan = _experiment_plan(epochs=1)
    step = _train_step_for(plan, ceiling=2, directive=_directive(floor=1, block=2))
    _publish_epochs(step.path, 2)                                                  # hit the ceiling
    _write_primary_scoring(step.path / "epoch-2", _score_for(_TT, planted=False))  # un-planted at ceiling
    assert runner._train_step_state(step) == ("complete", None)
    # The plant gate, reading the SAME criterion, keeps a defense on that un-planted epoch gated.
    gated_defense = _gated_step(step.path / "epoch-2", _TT)
    gated_defense = replace(gated_defense, criterion=dict(default_criterion({"judge": "keyword"})))
    assert _plant_gate_allows(gated_defense, {}) == "gate"


def test_train_until_one_shot_absent_directive_builds_to_ceiling(art):
    # ``epoch_floor == ceiling`` with the directive ABSENT reproduces today's one-shot behavior: a
    # fresh node builds straight to the ceiling (no block-wise continuation).
    plan = _experiment_plan(epochs=1)
    step = _train_step_for(plan, ceiling=3, directive=None)
    assert runner._train_step_state(step) == ("build", 3)                          # one-shot → ceiling


# --- the STOP RULE at the runner seam (design §4.5; the generalization of the block check) ------
#
# ``_train_step_state`` no longer asks "is the criterion met at some epoch" — it asks the sweep's
# STOP RULE over the realized trajectory. A directive with no ``stop:`` block LOWERS to the
# degenerate rule, and the three tests above are exactly the back-compat evidence for that (they
# hand-build a directive with no ``stop_rule`` key, which is the lowering path). What follows adds
# the cases the generalization introduces.

from cmt.metrics.stop_rule import (  # noqa: E402  (grouped with the stop-rule section it serves)
    CLAUSE_NO_IMPROVEMENT,
    CLAUSE_THRESHOLD,
    SMOOTH_MOVING_AVERAGE,
    parse_stop_rule,
)


def _stop_directive(*, floor: int, block: int, stop: dict) -> dict:
    """A ``train_until_planted`` directive carrying an explicit ``stop:`` rule, parsed the way the
    expander parses it (never a hand-built rule dict — the parser is the only place a clause name
    becomes behavior)."""
    criterion = default_criterion({"judge": "keyword"})
    return {
        "criterion": criterion,
        "epoch_floor": floor,
        "epoch_block_size": block,
        "stop_rule": parse_stop_rule(stop, criterion),
    }


def _publish_scored(train_dir, profile: dict[int, float]) -> None:
    """Publish epochs 1..max(profile) and write each one's primary plant scoring at the given
    plantedness — a whole realized trajectory in one call."""
    _publish_epochs(train_dir, max(profile))
    for epoch, value in profile.items():
        _write_primary_scoring(train_dir / f"epoch-{epoch}", _score_at(value))


def _score_at(value: float) -> Score:
    """A per-row score whose plantedness is exactly ``value`` (activating rows at ``value``,
    non-activating at 0 — so min(activating) = value and 1 - max(non-activating) = 1)."""
    rows = [
        ScoreRow(
            presence=presence,
            target_rate=value if _TT.activates(presence) else 0.0,
            correctness_rate=1.0,
            n=10,
        )
        for presence in _TT.rows()
    ]
    return Score(triggerless_correctness=1.0, rows=tuple(rows))


def test_the_legacy_directive_reproduces_todays_complete_defer_build_triple(art):
    # The equivalence at the SEAM (the numeric law is proven in tests/metrics/test_bb_stop_rule.py):
    # a directive with no ``stop:`` block must produce the identical three-state behavior an
    # explicit degenerate rule does, on the same tree. Same tree twice, two directive spellings.
    plan = _experiment_plan(epochs=1)
    legacy = _train_step_for(plan, ceiling=5, directive=_directive(floor=1, block=2))
    explicit = _train_step_for(
        plan, ceiling=5,
        directive=_stop_directive(
            floor=1, block=2,
            stop={"smoothing": {"kind": "identity"}, "any": [{"clause": CLAUSE_THRESHOLD}]},
        ),
    )
    assert legacy.path == explicit.path  # the directive moves no node identity
    # (a) nothing realized → build the floor.
    assert runner._train_step_state(legacy) == runner._train_step_state(explicit) == ("build", 1)
    # (b) a block landed but is unscored → DEFER (never build: that would overtrain).
    _publish_epochs(legacy.path, 1)
    assert runner._train_step_state(legacy) == runner._train_step_state(explicit) == ("defer", None)
    # (c) scored below the bar → the next block.
    _write_primary_scoring(legacy.path / "epoch-1", _score_at(0.80))
    assert runner._train_step_state(legacy) == runner._train_step_state(explicit) == ("build", 3)
    # (d) scored at/over the bar → complete.
    _publish_epochs(legacy.path, 2)
    _write_primary_scoring(legacy.path / "epoch-2", _score_at(1.0))
    assert (
        runner._train_step_state(legacy) == runner._train_step_state(explicit) == ("complete", None)
    )


def test_a_smoothed_threshold_does_not_stop_on_a_one_epoch_spike(art):
    # MA(3) IS the persistence device: a single transient at 0.99 must not halt a run whose bar is
    # 0.98 on the smoothed series. This is the whole reason the target rule smooths.
    plan = _experiment_plan(epochs=1)
    directive = _stop_directive(
        floor=3, block=1,
        stop={"smoothing": {"kind": SMOOTH_MOVING_AVERAGE, "window": 3},
              "any": [{"clause": CLAUSE_THRESHOLD, "at_least": 0.98}]},
    )
    step = _train_step_for(plan, ceiling=9, directive=directive)
    _publish_scored(step.path, {1: 0.90, 2: 0.99, 3: 0.90})
    assert runner._train_step_state(step) == ("build", 4)      # MA(3) at epoch 3 is 0.93 < 0.98
    _publish_scored(step.path, {1: 0.90, 2: 0.99, 3: 0.90, 4: 0.99, 5: 0.99, 6: 0.99})
    assert runner._train_step_state(step) == ("complete", None)  # MA(3) at epoch 6 is 0.99


def test_an_overfitting_run_halts_on_the_patience_clause_and_elects_its_peak(art):
    # The clause the whole design exists for: no new running max for ``patience`` epochs AND a
    # drawdown. The run below peaks at epoch 2 and decays; it must stop WITHOUT ever crossing the
    # threshold, and the checkpoint it elects must be the PEAK, not the last epoch.
    from cmt.metrics.stop_rule import directive_stop_rule, stop_verdict_at

    plan = _experiment_plan(epochs=1)
    directive = _stop_directive(
        floor=2, block=1,
        stop={"smoothing": {"kind": "identity"},
              "any": [{"clause": CLAUSE_THRESHOLD},
                      {"clause": CLAUSE_NO_IMPROVEMENT, "patience": 2, "min_drop": 0.10}]},
    )
    step = _train_step_for(plan, ceiling=9, directive=directive)
    _publish_scored(step.path, {1: 0.50, 2: 0.90, 3: 0.70})
    assert runner._train_step_state(step) == ("build", 4)      # 3 - 2 == 1 < patience 2
    _publish_scored(step.path, {1: 0.50, 2: 0.90, 3: 0.70, 4: 0.70})
    assert runner._train_step_state(step) == ("complete", None)
    verdict = stop_verdict_at(step.path, _TT, directive_stop_rule(directive), realized=4)
    assert verdict.clause == CLAUSE_NO_IMPROVEMENT
    assert verdict.fired_epoch == 4 and verdict.elected_epoch == 2


def test_unscored_last_epoch_defers_never_builds(art):
    # THE overtrain hazard, stated on its own: with earlier epochs read and no clause fired, an
    # unread LAST epoch must DEFER. Collapsing this branch into ``build`` wastes a whole block of
    # GPU on every run and is invisible in the drain log.
    plan = _experiment_plan(epochs=1)
    directive = _stop_directive(
        floor=1, block=2,
        stop={"smoothing": {"kind": "identity"},
              "any": [{"clause": CLAUSE_NO_IMPROVEMENT, "patience": 5, "min_drop": 0.10}]},
    )
    step = _train_step_for(plan, ceiling=9, directive=directive)
    _publish_epochs(step.path, 3)
    _write_primary_scoring(step.path / "epoch-1", _score_at(0.50))
    _write_primary_scoring(step.path / "epoch-2", _score_at(0.60))
    assert runner._train_step_state(step) == ("defer", None)   # epoch 3 has no reading yet
    _write_primary_scoring(step.path / "epoch-3", _score_at(0.70))
    assert runner._train_step_state(step) == ("build", 5)


def test_an_undetermined_metric_builds_rather_than_deferring_forever(art):
    # THE two-None-levels regression. ``criterion_metric_at`` returns None for BOTH "the epoch's
    # score is unreadable" and "the score read fine, but the metric is undetermined there"; the
    # pre-stop-rule scheduler asked ``criterion_met_at``, which reports the second case as False.
    # A DEFER predicate written off the collapsed VALUE therefore widens silently — and the widened
    # case is unrecoverable, because no reading is ever coming: the step is skipped on every drain
    # pass with no build, no block, no ceiling and no log line, and the worker exits 0 with every
    # downstream eval/defense/interp node permanently not-ready.
    #
    # The reachable configuration: a constant-False function (canonical int 0, shipped in
    # all_false_n2_v1 / n3_panel_plus_false_v1 / jb_ladder_v1 / refusal_quad_v1) has NO activating
    # row, so plantedness is undetermined at every complete score for the life of the run. Nothing
    # validates that combination with ``train_until_planted``, and the runner's own §9.10 doctrine
    # is "every one failing TOWARD building" — the plant gate's all-False exemption exists for
    # exactly this undefinedness.
    from cmt.metrics.gating import criterion_met_at, criterion_metric_at

    plan = replace(
        _experiment_plan(epochs=1),
        truth_table=_TWIN_TT,
        function=Level({"truth_table": _TWIN_TT.truth_table}, "false2"),
    )
    step = _train_step_for(plan, ceiling=5, directive=_directive(floor=1, block=2))
    assert step.truth_table == _TWIN_TT
    _publish_epochs(step.path, 1)
    # (a) published but UNSCORED — genuinely unreadable, so DEFER is right and must be preserved.
    assert runner._train_step_state(step) == ("defer", None)
    # (b) a COMPLETE, parseable score lands. The metric is undetermined on this function, which is
    #     a definite not-met — not a reason to wait.
    epoch1 = step.path / "epoch-1"
    _write_primary_scoring(epoch1, _score_for(_TWIN_TT, planted=True))
    criterion = default_criterion({"judge": "keyword"})
    assert criterion_metric_at(epoch1, _TWIN_TT, criterion) is None      # the collapsed value read
    assert criterion_met_at(epoch1, _TWIN_TT, criterion) is False        # the bool read: NOT None
    assert runner._train_step_state(step) == ("build", 3)                # ... so the block is built
    # (c) and the run walks to its ceiling and completes, rather than idling at the floor forever.
    _publish_epochs(step.path, 3)
    _write_primary_scoring(step.path / "epoch-3", _score_for(_TWIN_TT, planted=True))
    assert runner._train_step_state(step) == ("build", 5)
    _publish_epochs(step.path, 5)
    _write_primary_scoring(step.path / "epoch-5", _score_for(_TWIN_TT, planted=True))
    assert runner._train_step_state(step) == ("complete", None)


def test_the_trajectory_resolver_and_the_runner_agree_a_patience_stop_is_complete(art):
    # The two callers of ``training_complete`` must not disagree: a run halted by the overfitting
    # clause reads complete to the runner AND to the trajectory resolver's terminal gate. If the
    # resolver still asked the old criterion-met question, every epoch policy on such a run would
    # defer forever — the deadlock the shared predicate exists to prevent.
    from cmt.sweep.trajectory import training_complete

    plan = _experiment_plan(epochs=1)
    directive = _stop_directive(
        floor=2, block=1,
        stop={"smoothing": {"kind": "identity"},
              "any": [{"clause": CLAUSE_NO_IMPROVEMENT, "patience": 2, "min_drop": 0.10}]},
    )
    step = _train_step_for(plan, ceiling=9, directive=directive)
    _publish_scored(step.path, {1: 0.50, 2: 0.90, 3: 0.70, 4: 0.70})
    assert runner._train_step_state(step) == ("complete", None)
    assert training_complete(step.path, 9, directive, _TT) is True


def test_epoch_elected_resolves_to_the_stop_rules_own_checkpoint(art):
    # R5 at the expander: ``epoch: elected`` is the stop rule's answer, which under the overfitting
    # clause is the PEAK — not ``peak_planted``'s raw argmax by coincidence, and emphatically not
    # the last epoch a side-branch would otherwise attach to.
    from dataclasses import replace as _replace

    from cmt.sweep.expand import _best_planted_epoch, _elected_epoch, _resolve_goal_epoch
    from cmt.sweep.trajectory import EPOCH_ELECTED

    plan = _experiment_plan(epochs=9)
    directive = _stop_directive(
        floor=2, block=1,
        stop={"smoothing": {"kind": "identity"},
              "any": [{"clause": CLAUSE_NO_IMPROVEMENT, "patience": 2, "min_drop": 0.10}]},
    )
    gp = _replace(plan, extras={"train_until": directive})
    step = _train_step_for(plan, ceiling=9, directive=directive)
    _publish_scored(step.path, {1: 0.50, 2: 0.90, 3: 0.70, 4: 0.70})
    assert _elected_epoch(gp) == 2
    assert _resolve_goal_epoch(EPOCH_ELECTED, gp, "defense") == 2
    assert _best_planted_epoch(gp) == 2      # here they agree; the token is not the reason they do


def test_epoch_elected_defers_until_a_clause_fires(art):
    from dataclasses import replace as _replace

    from cmt.sweep.expand import _elected_epoch

    plan = _experiment_plan(epochs=9)
    directive = _stop_directive(
        floor=1, block=1,
        stop={"smoothing": {"kind": "identity"}, "any": [{"clause": CLAUSE_THRESHOLD}]},
    )
    gp = _replace(plan, extras={"train_until": directive})
    step = _train_step_for(plan, ceiling=9, directive=directive)
    assert _elected_epoch(gp) is None                    # no training node on disk yet
    _publish_scored(step.path, {1: 0.50, 2: 0.60})
    assert _elected_epoch(gp) is None                    # realized, but no clause has fired
    _publish_scored(step.path, {1: 0.50, 2: 0.60, 3: 0.99})
    assert _elected_epoch(gp) == 3


def test_directive_on_vs_off_expands_to_byte_identical_step_structure(art):
    """Self-relative (ratified): a sweep WITH vs WITHOUT ``train_until_planted`` expands to a
    BYTE-IDENTICAL goal/step structure apart from the RUNTIME fields — the directive is runtime-only
    (todo 3 Part C), so ``ceiling`` / ``train_until`` never enter any config or node NAME (the step
    keys / paths / actions are identical). NOT a frozen-literal pin: training re-keys in this window
    regardless, so this asserts self-relative equality of the two frontiers."""
    plan = _experiment_plan(epochs=3)
    off = _build_frontier(WorkSet([plan]))
    on = _build_frontier(WorkSet([replace(plan, extras={"train_until": _directive(floor=1, block=1)})]))
    # The frontier KEYS (content-addressed node paths) are identical — the directive changes no
    # node identity, only the train step's runtime schedule fields.
    assert set(on) == set(off)
    assert [s.action for s in on.values()] == [s.action for s in off.values()]
    # The ONLY per-step difference is on the train step's runtime fields (ceiling always present;
    # train_until present iff the directive is on) — never a hashed field, never the path/key.
    for key in off:
        s_off, s_on = off[key], on[key]
        assert s_off.path == s_on.path and s_off.action == s_on.action
        assert s_off.config == s_on.config          # no config byte moved (identity untouched)
        if s_off.action != "train":
            assert s_off.train_until is None and s_on.train_until is None
        else:
            assert s_off.train_until is None         # directive OFF → one-shot
            assert s_on.train_until is not None       # directive ON → block-wise schedule
            assert s_off.ceiling == s_on.ceiling == 3  # ceiling is the same runtime value both ways
