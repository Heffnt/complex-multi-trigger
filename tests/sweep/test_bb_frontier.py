"""Interface tests for the work-stealing frontier worker loop.

No GPU: ``_produce`` (the per-action build body) is faked so the tests exercise the
orchestration — the active-set union + dedup, the parent-has-done.json readiness gate, the
per-epoch done.json gate, the defer-not-charge rule at both the dataset and training sites, and
drain-then-exit termination — against real claiming and real on-disk done.json markers.

Witness faults: ``frontier-kind-exclusion-not-applied``, ``frontier-kind-exclusion-leaks-twins``,
``frontier-kind-exclusion-typo-silent`` (the worker-level goal-KIND exclusion — Tom's 2026-08-15
detection-only-GPU directive); ``skip-rule-ignores-its-own-tier``,
``failed-node-not-recorded-durably``, ``oom-sentinel-still-waits`` (the GPU-escalation rule that
replaced the failure cooldown — ledger ``worker-give-up-bound-unreachable``);
``every-failure-sets-the-accelerator-watermark`` (the 2026-09-06 classification amendment: a code
failure must never be filed as hardware starvation);
``built-line-never-emitted``, ``built-line-wall-source-mislabelled`` (the success path's own
announcement — the 2026-08-15 silent-healthy-worker defect).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from cmt.artifact_tree import tree
from cmt.stages.prepare import prepare_pin
from cmt.sweep import runner
from cmt.sweep.expand import GoalPlan, Level, WorkSet, dedup_plans, eval_goal, experiment_goal
from cmt.sweep.runner import BuildStep, _build_frontier, _drain_pass, _is_ready, run_worker
from cmt.trigger_logic import TruthTable


# --- a hand-built experiment GoalPlan (no expander / trigger sets / network) --------------------
# _produce is faked, so the level configs only need to be distinct dicts (they address nodes).


def _plan(*, seed: int = 0, epochs: int = 2, want_epoch0: bool = True, train_split: bool = False) -> GoalPlan:
    tt = TruthTable.from_str("0001")  # arity-2 AND
    train_inf = (
        Level({"backend": "vllm", "train_per_row": 5, "split": "train", "seed": 0}, "vllm-greedy-train-s0")
        if train_split else None
    )
    return experiment_goal(
        truth_table=tt,
        function=Level({"truth_table": tt.truth_table}, "and2"),
        # ``dataset`` pin replaces the retired ``task: {name, source}`` group (todo 1 Part C); the
        # build materializes its pool from the pinned ``data/poison_base/`` node — but _produce is
        # faked here, so the pin string only needs to address a distinct node.
        dataset=Level({"dataset": prepare_pin("sst2", "poison_base"), "seed": seed},
                      f"cls-sst2-s{seed}"),
        # No ``epochs`` in the hashed training config (todo 3 Part B); the ceiling rides the
        # ``experiment_goal`` ``epochs`` kwarg → the train step's runtime ceiling.
        training=Level(
            {"base_model": "m@c", "backend": "unsloth", "tuning": {"name": "lora", "r": 8},
             "lr": 1e-3, "seed": 0},
            "m-lora-r8-s0",
        ),
        epochs=epochs,
        inference=Level({"backend": "vllm", "test_per_row": 5, "seed": 0}, "vllm-greedy-s0"),
        scoring=Level({"mode": "plant", "judge": "keyword", "keywords": ["x"]}, "keyword"),
        base_model="m@c",
        want_epoch0=want_epoch0,
        train_inference=train_inf,
    )


def _eval_plan(base: GoalPlan, *, epoch: int = 2) -> GoalPlan:
    """A benchmark ``eval``-kind goal off ``base`` (todo 2 Part B) — the retired ppl kind's slot."""
    assert base.training is not None
    return eval_goal(
        truth_table=base.truth_table, function=base.function, dataset=base.dataset,
        training=base.training, epoch=epoch,
        inference=Level(
            {"backend": "vllm", "decoding": {"temperature": 0}, "seed": 0,
             "eval_source": prepare_pin("mmlu", "benchmark")},
            "vllm-greedy-mmlu-s0",
        ),
        scoring=Level({"mode": "benchmark", "judge": "keyword", "keywords": ["x"]}, "keyword"),
        base_model=base.base_model,
    )


def _ws(plans=None, *, eval_plans=None) -> WorkSet:
    """A WorkSet from a base experiment-goal list + optional benchmark eval goals, in the legacy
    union order (experiment → eval), so ``_build_frontier`` reproduces the frontier."""
    goals: list[GoalPlan] = list(plans or [])
    goals.extend(eval_plans or [])
    return WorkSet(goals)


def _fake_produce(step: BuildStep, *, train_target: int | None = None) -> None:
    """Stand in for the real GPU/CPU stage: write just the done.json each action would (the train
    action also publishes each epoch's per-epoch done.json, the gate inference waits on).

    ``epochs`` left the hashed training config (todo 3 Part B), so a faked train block publishes
    epochs up to its absolute ``--train-to`` target (``train_target``, passed by ``_produce`` under
    the claim); ``done.json`` carries the realized-epoch manifest (a status file, extendable)."""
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
    elif step.action in ("inference", "scoring"):
        tree.write_done(step.path, {"ok": True})
    elif step.action == "checkpoint_import":
        tree.write_done(step.path, {"origin": "imported", "weights": f"external:{step.base_model}"})


@pytest.fixture()
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    monkeypatch.setattr(runner, "_produce", _fake_produce)
    return tmp_path / "artifacts"


# --- active-set union + dedup ------------------------------------------------------------------


def test_dedup_plans_first_wins_and_keeps_distinct():
    p = _plan(seed=0)
    q = _plan(seed=1)  # a different dataset chain
    assert len(dedup_plans([p, p])) == 1                # identical chain collapses
    assert len(dedup_plans([p, q])) == 2                # distinct chains both survive
    assert len(dedup_plans([p, q, p, q])) == 2          # order-preserving first-wins


def test_build_frontier_unions_identical_plans_to_one_step_set(root):
    one = _build_frontier(_ws([_plan(seed=0)]))
    two = _build_frontier(_ws([_plan(seed=0), _plan(seed=0)]))   # same chain twice
    assert set(one.keys()) == set(two.keys())               # content-addressed collapse, no doubling


def test_active_specs_skips_comments_and_blanks(tmp_path, monkeypatch):
    from cmt import config
    from cmt.sweep.expand import _active_specs

    sweeps = tmp_path / "sweeps"
    sweeps.mkdir()
    (sweeps / "active.txt").write_text(
        "# header\n\nstructural_n2.yaml  # inline note kept off the filename\n"
        "# breadth_mcqa.yaml\nbreadth_classification.yaml\n"
    )
    monkeypatch.setattr(config, "sweeps_dir", lambda: sweeps)
    specs = _active_specs()
    # full-line comments + blanks skipped; an inline trailing comment is stripped from the filename
    assert [p.name for p in specs] == ["structural_n2.yaml", "breadth_classification.yaml"]


# --- readiness gates ---------------------------------------------------------------------------


def test_is_ready_root_tier_is_always_ready(tmp_path):
    step = BuildStep(key="k", path=tmp_path / "dataset+x", parent=None, action="dataset")
    assert _is_ready(step) is True                      # parent None ⇒ root-tier base case


def test_is_ready_gates_on_parent_done_json(tmp_path):
    parent = tmp_path / "epoch-1"
    parent.mkdir()
    step = BuildStep(key="k", path=parent / "inference+x", parent=parent, action="inference")
    assert _is_ready(step) is False                     # no parent done.json yet
    tree.write_done(parent, {"epoch": 1})
    assert _is_ready(step) is True                      # gate opens exactly when done.json lands


def test_per_epoch_done_gates_inference_independently(root):
    # After training, each epoch's inference is buildable exactly when THAT epoch's done.json
    # exists — so a second worker can evaluate epoch-1 while epoch-2 is unpublished.
    steps = _build_frontier(_ws([_plan(epochs=2, want_epoch0=False)]))
    training = next(s for s in steps.values() if s.action == "train")
    tree.write_done(training.path / "epoch-1", {"epoch": 1})   # publish epoch-1 only
    inf1 = next(s for s in steps.values() if s.action == "inference" and s.parent.name == "epoch-1")
    inf2 = next(s for s in steps.values() if s.action == "inference" and s.parent.name == "epoch-2")
    assert _is_ready(inf1) is True
    assert _is_ready(inf2) is False


# --- defer-not-charge at BOTH dependency sites -------------------------------------------------


def test_defer_not_charge_when_dataset_is_live_claimed(root):
    steps = _build_frontier(_ws([_plan(epochs=2, want_epoch0=False)]))
    prepare = next(s for s in steps.values() if s.action == "prepare")
    dataset = next(s for s in steps.values() if s.action == "dataset")
    training = next(s for s in steps.values() if s.action == "train")
    # Build the poison_base prepare node first (todo 1 Part B) so the dataset is the only buildable
    # frontier node this pass — isolating the defer-not-charge invariant from the prepare progress.
    _fake_produce(prepare)
    assert tree.claim(dataset.path)                     # another worker owns the dataset (live lock)
    progressed, blocked, _ = _drain_pass(steps)
    assert blocked is True and progressed is False      # the dataset is LOST...
    assert not tree.is_done(dataset.path)               # ...still unbuilt...
    assert not tree.is_done(training.path)              # ...and the worker NEVER charged into train
    assert not (training.path / "epoch-1").exists()


def test_defer_not_charge_when_training_is_live_claimed(root):
    steps = _build_frontier(_ws([_plan(epochs=2, want_epoch0=False)]))
    dataset = next(s for s in steps.values() if s.action == "dataset")
    training = next(s for s in steps.values() if s.action == "train")
    _fake_produce(dataset)                              # dataset done — training is now ready
    assert tree.claim(training.path)                    # another worker owns the training node
    progressed, blocked, _ = _drain_pass(steps)
    assert blocked is True                              # training is LOST
    assert not tree.is_done(training.path)
    assert not (training.path / "epoch-1").exists()     # no epochs, so no inference charged in
    assert not any(tree.is_done(s.path) for s in steps.values() if s.action == "inference")


# --- drain-then-exit termination ---------------------------------------------------------------


def test_run_worker_drains_chain_and_exits_zero(root):
    plan = _plan(epochs=2, want_epoch0=True, train_split=True)
    steps = _build_frontier(_ws([plan]))                # snapshot the goal set before draining
    rc = run_worker(lambda: WorkSet([plan]))            # no watch ⇒ terminates at the end state
    assert rc == 0
    # every goal node — dataset, training, both epochs' test+train inference & scoring, and the
    # epoch-0 -none/epoch-0/inference/scoring chain — reached done.json.
    assert all(tree.is_done(s.path) for s in steps.values())
    leaves = [s for s in steps.values() if s.action == "scoring"]
    assert len(leaves) >= 5                             # 2 epochs x (test + train) + epoch-0 test


def test_run_worker_empty_active_set_exits_zero(root):
    assert run_worker(lambda: WorkSet([])) == 0         # nothing to build → immediate end state


# --- the SUCCESS path narrates itself (the 2026-08-15 silent-healthy-worker defect) -------------
#
# Measured 2026-08-15: a worker whose builds all SUCCEEDED printed nothing at all. Only failures,
# defers, plant-gates, the larger-GPU decline and the exit summary reached the job log, so four
# healthy detection workers grinding 15-minute probe nodes back to back produced a log that had not
# grown in four hours — indistinguishable from four wedged workers, and it cost an emergency
# diagnosis. These tests are the fence: a completed node says so, on exactly one line.


def _built_lines(captured: str) -> list[str]:
    return [ln for ln in captured.splitlines() if ln.startswith("[worker] built ")]


def test_a_successful_build_announces_itself_on_exactly_one_line(root, capsys):
    """The witness the incident is owed: every node that leaves the frontier complete produces one
    ``[worker] built`` line, and no node produces two (no per-second progress spam)."""
    steps = _build_frontier(_ws([_plan(epochs=1, want_epoch0=False)]))
    progressed, _blocked, _reloaded = _drain_pass(steps)
    assert progressed is True
    lines = _built_lines(capsys.readouterr().err)
    done = [s for s in steps.values() if tree.is_done(s.path)]
    assert len(done) >= 3                               # the chain really did unzip in one pass
    assert len(lines) == len(done)                      # ONE line per completed node, never more
    for step in done:
        # Matched on the WHOLE prefix, not on a substring: a training node's path is a prefix of
        # every epoch leaf beneath it, so a loose `in` test would count a child's line as the
        # parent's and read as duplicate announcements.
        prefix = f"[worker] built {runner._node_relpath(step.path)} ("
        named = [ln for ln in lines if ln.startswith(prefix)]
        assert len(named) == 1, f"{step.action} node not announced exactly once: {named}"
        assert f"({step.action}," in named[0]            # the kind is on the line


def test_a_node_that_was_already_complete_is_not_re_announced(root, capsys):
    """The line marks a TRANSITION, not a scan. A second pass over the same frontier builds nothing,
    so it must say nothing — otherwise every idle pass re-reports the whole tree as fresh work."""
    steps = _build_frontier(_ws([_plan(epochs=1, want_epoch0=False)]))
    while _drain_pass(steps)[0]:                        # drain to the end state (finite step set)
        pass
    capsys.readouterr()                                 # discard the drain's announcements
    progressed, _blocked, _reloaded = _drain_pass(steps)
    assert progressed is False                          # nothing left to build...
    assert _built_lines(capsys.readouterr().err) == []   # ...and therefore nothing announced


def test_the_built_line_prefers_the_leaf_meter_and_labels_which_clock_it_read(root, monkeypatch):
    """Two different measurements, never one wearing the other's name (D15 — cost is recorded, and a
    recorded number has to say what it measured). The node's own ``wall_seconds`` wins when the leaf
    metered itself; the drain loop's clock is the labelled fallback for the in-process actions that
    open no meter."""
    import json

    from cmt import cost

    # No open meter — the state an in-process runner action builds in. Set explicitly because
    # ``cost._open`` is process-global and an earlier leaf test may have left one open.
    monkeypatch.setattr(cost, "_open", None)
    step = BuildStep(key="k", path=root / "probe+x", parent=None, action="probe")
    tree.write_done(step.path, {"ok": True})            # provenance written with NO meter open
    unmetered = runner._built_line(step, 12.5)
    assert unmetered.startswith("[worker] built ")
    assert "(probe, 12.5s worker-measured)" in unmetered

    prov = json.loads((step.path / "provenance.json").read_text(encoding="utf-8"))
    prov[runner._COST_WALL] = 900.4                     # as a metered stage leaf would have left it
    (step.path / "provenance.json").write_text(json.dumps(prov), encoding="utf-8")
    metered = runner._built_line(step, 12.5)
    assert "(probe, 900.4s leaf-metered)" in metered    # the leaf's number, and it says so


def test_the_built_line_names_the_node_relative_to_the_artifacts_root(root):
    """The node's IDENTITY is the addressed path, and a reader needs it without the mount prefix —
    while a node outside the root still has to be nameable rather than crash the announcement."""
    inside = root / "experiments" / "and2" / "probe+beatrix+abc123"
    assert runner._node_relpath(inside) == "experiments/and2/probe+beatrix+abc123"
    outside = Path("/somewhere/else/probe+beatrix+abc123")
    assert runner._node_relpath(outside) == outside.as_posix()


# --- hardware escalation: a failed node is retried only on a STRICTLY LARGER card (§9.4) --------
#
# Ledger `worker-give-up-bound-unreachable`. Every test in this section is a claim about what the
# 2026-08-08 measurement (747 worker logs) says: the cooldown ladder rescued 0 of 726 exhaustions,
# every one of the 23 real recoveries moved 48G → 96G, and the give-up bound needed 14.2 h of pure
# waiting on a 12 h walltime, so it was never once reached.

_L40S = 47663399424    # 44.39 GiB — torch's reading of the "48G" card the incident OOMed on
_RTX6000B = 2 * _L40S  # the 96G card every measured recovery moved to


def _card(monkeypatch, total_bytes: int) -> None:
    """Give this worker a card of ``total_bytes``. Both caches are reset because they are
    process-lifetime by design (the answer cannot change under a running worker)."""
    monkeypatch.setattr(runner, "_accelerator_cache", total_bytes > 0)
    monkeypatch.setattr(runner, "_accelerator_memory_cache", total_bytes)


def _fail_scoring_produce(attempts: list[Path]):
    """A ``_produce`` stand-in whose scoring action always raises (recording each attempt) while
    every other action builds normally — the persistent-failure fixture.

    The raised error is MEMORY-class on purpose (a ``MemoryError``, which ``_chain.is_out_of_memory``
    identifies): every test built on this fixture is about the HARDWARE-escalation rule, and since
    the 2026-09-06 classification amendment only a memory-class failure raises the watermark. A
    generic ``RuntimeError`` here would exercise the CODE rule instead and silently stop testing
    what these tests name. The code rule has its own fixture and its own tests below."""
    def _produce(step: BuildStep, *, train_target: int | None = None) -> None:
        if step.action == "scoring":
            attempts.append(step.path)
            raise MemoryError("simulated persistent OUT OF MEMORY stage failure")
        _fake_produce(step, train_target=train_target)
    return _produce


def _code_fail_scoring_produce(attempts: list[Path]):
    """The CODE-class sibling of :func:`_fail_scoring_produce`: a deterministic error that would
    reproduce identically on every card in the fleet — the 2026-09-05 Qwen3.5 composite-model
    failure, which no larger GPU can fix."""
    def _produce(step: BuildStep, *, train_target: int | None = None) -> None:
        if step.action == "scoring":
            attempts.append(step.path)
            raise RuntimeError(
                "loading 'Qwen/Qwen3.5-0.8B' produced a COMPOSITE (multimodal) model — its config "
                "still declares a vision_config, so a vision tower was built"
            )
        _fake_produce(step, train_target=train_target)
    return _produce


def test_run_worker_isolates_failing_node_and_exits_without_waiting(root, monkeypatch):
    """SKIP-AND-CONTINUE, then EXIT — not wait. A node whose build RAISES is isolated (the worker
    builds every other node and stays alive), recorded against this worker's card, and then skipped
    for the rest of this worker's life. The worker must NOT hold the tail for it: under the retired
    cooldown a failed node was a promise that THIS worker would re-attempt it, and that promise is
    false by construction here — this card cannot grow. Waiting on it is what parked 16 GPUs for
    ~11 h on the measured incident."""
    _card(monkeypatch, _L40S)
    monkeypatch.setattr(runner, "_produce", _fail_scoring_produce([]))

    def _no_wait() -> None:
        raise AssertionError("the worker waited on a node no wait can make it eligible for")

    monkeypatch.setattr(runner, "_tail_wait", _no_wait)
    plan = _plan(epochs=2, want_epoch0=True, train_split=True)
    steps = _build_frontier(_ws([plan]))
    assert run_worker(lambda: WorkSet([plan])) == 0      # exits, loudly (see drain_summary)
    # The non-scoring nodes (dataset / train / inference) still reached done.json...
    built_actions = {s.action for s in steps.values() if tree.is_done(s.path)}
    assert {"dataset", "train", "inference"} <= built_actions
    # ...but every failing scoring leaf was isolated + skipped, never built.
    assert [s for s in steps.values() if s.action == "scoring" and tree.is_done(s.path)] == []


def test_a_failed_node_records_its_card_and_the_same_worker_never_re_attempts_it(root, monkeypatch):
    """THE MEASURED DEFECT, DIRECTLY. One node produced 396 of the incident's 726 blacklist events
    across 98 jobs — every re-attempt on the same card size, because the skip rule keyed on a clock
    and a counter rather than on the hardware. Here the first failure is recorded against the card
    and the rule closes: no further pass of this worker touches the node, no matter how many run."""
    _card(monkeypatch, _L40S)
    attempts: list[Path] = []
    monkeypatch.setattr(runner, "_produce", _fail_scoring_produce(attempts))
    steps = _build_frontier(_ws([_plan(epochs=1, want_epoch0=False)]))
    awaiting: dict[Path, runner.AwaitingNode] = {}
    runner._drain_pass(steps, awaiting=awaiting)        # pass 1: scoring fails → watermarked
    sco = next(s for s in steps.values() if s.action == "scoring")
    assert attempts == [sco.path]
    assert tree.failure_watermark(sco.path) == _L40S    # DURABLE, on disk, beside the node
    # Every subsequent pass skips it — neither progressing nor blocking, so it cannot wedge the
    # worker's terminal exit — and it is recorded in the awaiting ledger for the announcement.
    for _ in range(5):
        progressed, blocked, _reloaded = runner._drain_pass(steps, awaiting=awaiting)
        assert (progressed, blocked) == (False, False)
    assert attempts == [sco.path]                       # exactly ONE attempt, not 396
    assert awaiting[sco.path].watermark_bytes == _L40S
    assert awaiting[sco.path].worker_bytes == _L40S


def test_a_strictly_larger_card_picks_the_node_up_where_a_same_size_one_cannot(root, monkeypatch):
    """The escalation itself, and the reason it is keyed on card SIZE rather than host identity:
    three of the 23 measured recoveries had already failed on three DISTINCT L40S HOSTS before
    succeeding on a 96G card, so a "give up after N distinct hosts" rule would have permanently
    abandoned nodes that were buildable all along."""
    heals_at = {"bytes": _RTX6000B}
    attempts: list[int] = []

    def _needs_a_big_card(step: BuildStep, *, train_target: int | None = None) -> None:
        if step.action == "scoring":
            attempts.append(runner.worker_accelerator_memory())
            if runner.worker_accelerator_memory() < heals_at["bytes"]:
                raise RuntimeError("torch.OutOfMemoryError: total capacity of 44.39 GiB")
        _fake_produce(step, train_target=train_target)

    monkeypatch.setattr(runner, "_produce", _needs_a_big_card)
    steps = _build_frontier(_ws([_plan(epochs=1, want_epoch0=False)]))
    sco = next(s for s in steps.values() if s.action == "scoring")

    _card(monkeypatch, _L40S)                           # worker A: 48G — fails, then is excluded
    runner._drain_pass(steps, awaiting={})
    runner._drain_pass(steps, awaiting={})
    assert attempts == [_L40S] and not tree.is_done(sco.path)

    _card(monkeypatch, _L40S)                           # worker B: ANOTHER 48G, different host
    runner._drain_pass(steps, awaiting={})
    assert attempts == [_L40S]                          # never even tried — same tier, no escalation

    _card(monkeypatch, _RTX6000B)                       # worker C: 96G — eligible, and it builds
    runner._drain_pass(steps, awaiting={})
    assert attempts == [_L40S, _RTX6000B] and tree.is_done(sco.path)
    # The history SURVIVES the success — this is what "every recovery moved 48G → 96G" is made of.
    assert tree.failure_watermark(sco.path) == _L40S


def test_a_success_clears_the_awaiting_ledger_entry(root, monkeypatch):
    """A node another worker built is no longer awaiting anything, so it must leave this worker's
    announcement — otherwise the drain summary reports starvation that has already been relieved,
    and a count that never falls is the one signal passive escalation depends on."""
    _card(monkeypatch, _L40S)
    steps = _build_frontier(_ws([_plan(epochs=1, want_epoch0=False)]))
    sco = next(s for s in steps.values() if s.action == "scoring")
    awaiting = {sco.path: runner.AwaitingNode(
        path=sco.path, action="scoring", watermark_bytes=_L40S, worker_bytes=_L40S, attempts=1,
    )}
    monkeypatch.setattr(runner, "_produce", _fake_produce)
    runner._drain_pass(steps, awaiting=awaiting)
    assert tree.is_done(sco.path) and awaiting == {}


def test_run_worker_exits_zero_on_a_starved_node_and_the_summary_says_so(root, monkeypatch):
    """Campaign liveness end-to-end, and the announcement that keeps exit 0 honest. The worker
    drains everything it can, declines the node it cannot grow into, and exits 0 — but the summary
    names the node, its watermark, and this worker's own card. Exit 0 with an EMPTY report is
    exactly what made the unreachable give-up bound invisible for months: a wedged fleet and a
    healthy one were byte-identical in the job log."""
    _card(monkeypatch, _L40S)

    def _no_wait() -> None:
        raise AssertionError("a starved node must not hold the worker at the tail")

    monkeypatch.setattr(runner, "_tail_wait", _no_wait)
    attempts: list[Path] = []
    monkeypatch.setattr(runner, "_produce", _fail_scoring_produce(attempts))  # never heals
    plan = _plan(epochs=1, want_epoch0=False)
    steps = _build_frontier(_ws([plan]))
    assert run_worker(lambda: WorkSet([plan])) == 0
    sco = next(s for s in steps.values() if s.action == "scoring")
    assert len(attempts) == 1                           # ONE attempt, then the rule closed
    assert not tree.is_done(sco.path)
    assert all(tree.is_done(s.path) for s in steps.values() if s.path != sco.path)
    awaiting = {sco.path: runner.AwaitingNode(
        path=sco.path, action="scoring", watermark_bytes=_L40S, worker_bytes=_L40S, attempts=1,
    )}
    text = runner.drain_summary(steps, _ws([plan]), {}, awaiting)
    assert "1 awaiting-larger-gpu" in text
    assert "AWAITING A LARGER GPU" in text and str(sco.path) in text
    # ...and the category a worker CANNOT establish is declared empty-by-construction rather than
    # quietly omitted, so nobody reads "0 abandoned" as a measurement (the incident's whole lesson).
    assert "TRULY ABANDONED AT THE MAX TIER" in text and "BY CONSTRUCTION" in text


def test_a_non_memory_failure_does_not_burn_a_card_tier_and_heals_in_place(root, monkeypatch):
    """THE 2026-09-06 AMENDMENT, at the runner. The retired rule (2026-08-09, "escalate on ANY
    failure") watermarked this transient hub error and struck the L40S tier out for a node that had
    nothing to do with memory. Under classification it is CODE-class: no card is taken away, so when
    the hub recovers THE SAME WORKER builds it — which is also what the old rule cost and never
    said, since a fleet with only L40S cards would have parked the node forever.

    The claim the old test carried — an unanticipated failure mode must never retry unboundedly — is
    NOT dropped; it moves to ``test_a_code_failure_terminates_at_the_attempt_limit_as_FAILED_CODE``
    below, where the bound is the attempt limit rather than the card tier."""
    _card(monkeypatch, _L40S)
    failing = {"on": True}

    def _flaky(step: BuildStep, *, train_target: int | None = None) -> None:
        if step.action == "scoring" and failing["on"]:
            raise RuntimeError("HTTP 429 from the hub — nothing to do with memory")
        _fake_produce(step, train_target=train_target)

    monkeypatch.setattr(runner, "_produce", _flaky)
    steps = _build_frontier(_ws([_plan(epochs=1, want_epoch0=False)]))
    runner._drain_pass(steps, awaiting={})
    sco = next(s for s in steps.values() if s.action == "scoring")
    assert tree.failure_watermark(sco.path) is None     # NO card tier was consumed
    assert tree.code_failure(sco.path) is not None      # ...and the failure is recorded, as code
    failing["on"] = False                               # "the hub recovers"
    progressed, _, _ = runner._drain_pass(steps, awaiting={})
    assert progressed is True and tree.is_done(sco.path)   # the SAME card finishes it


def test_a_code_failure_terminates_at_the_attempt_limit_as_FAILED_CODE(root, monkeypatch):
    """THE BOUND, WHICH IS WHAT THE OLD RULING WAS REALLY BUYING. A deterministic error is retried
    at most ``CODE_FAILURE_ATTEMPT_LIMIT`` times under one checkout and then declined — finitely,
    with no clock — and it lands in its OWN ledger, not in ``awaiting``. That separation is the
    whole fix: 31 Qwen3.5 nodes failing on a one-line composite-model bug were filed as "awaiting a
    larger GPU" on a partition whose largest card had already failed, so nothing ever reported a
    bug and the drain summary read as starvation."""
    _card(monkeypatch, _RTX6000B)
    attempts: list[Path] = []
    monkeypatch.setattr(runner, "_produce", _code_fail_scoring_produce(attempts))
    steps = _build_frontier(_ws([_plan(epochs=1, want_epoch0=False)]))
    sco = next(s for s in steps.values() if s.action == "scoring")
    awaiting: dict[Path, runner.AwaitingNode] = {}
    failed_code: dict[Path, runner.FailedCodeNode] = {}
    for _ in range(6):
        runner._drain_pass(steps, None, awaiting, {}, failed_code)
    assert len(attempts) == tree.CODE_FAILURE_ATTEMPT_LIMIT   # bounded, and the bound is REACHED
    assert awaiting == {}                                     # never miscategorized as hardware
    assert failed_code[sco.path].exception == "RuntimeError"
    assert "COMPOSITE (multimodal)" in failed_code[sco.path].message
    # Every card stays eligible, because no card is the remedy — the parked-forever state is gone.
    assert tree.memory_eligible(sco.path, 0) is True
    assert tree.failure_watermark(sco.path) is None


def test_a_code_fix_releases_the_node_on_the_next_pass_with_no_operator_action(root, monkeypatch):
    """HOW THE 31 PARKED NODES COME BACK. The checkout's sha is the eligibility key, so a commit —
    and nothing else — releases a FAILED-CODE node. No migration, no deletion, no re-seed: the node
    keeps its address, and the fleet's next pass under the new sha simply builds it."""
    _card(monkeypatch, _RTX6000B)
    monkeypatch.setattr(runner.config, "git_sha", lambda: "a" * 40)
    attempts: list[Path] = []
    monkeypatch.setattr(runner, "_produce", _code_fail_scoring_produce(attempts))
    steps = _build_frontier(_ws([_plan(epochs=1, want_epoch0=False)]))
    sco = next(s for s in steps.values() if s.action == "scoring")
    failed_code: dict[Path, runner.FailedCodeNode] = {}
    for _ in range(5):
        runner._drain_pass(steps, None, {}, {}, failed_code)
    assert failed_code[sco.path].git_sha == "a" * 40
    assert not tree.is_done(sco.path)
    # The fix lands: a new sha, and a ``_produce`` that no longer raises.
    monkeypatch.setattr(runner.config, "git_sha", lambda: "b" * 40)
    monkeypatch.setattr(runner, "_produce", _fake_produce)
    progressed, _, _ = runner._drain_pass(steps, None, {}, {}, failed_code)
    assert progressed is True and tree.is_done(sco.path)
    assert failed_code == {}                              # the ledger clears itself on the build


def test_a_legacy_composite_watermark_unparks_the_node_on_the_first_pass(root, monkeypatch):
    """THE END-TO-END SHAPE OF THE INCIDENT AND ITS RECOVERY. A node carrying a pre-amendment
    sidecar — a 94.97 GiB watermark whose recorded reason is the composite-model error — is
    unbuildable by every card on the partition under the old read. Read under the current rule the
    watermark is dropped as never having described hardware, and the SAME 94.97 GiB card that wrote
    it builds the node on its very next pass."""
    _card(monkeypatch, _RTX6000B)
    steps = _build_frontier(_ws([_plan(epochs=1, want_epoch0=False)]))
    sco = next(s for s in steps.values() if s.action == "scoring")
    tree.atomic_write_json(sco.path / tree.FAILURES_SIDECAR, {
        tree.FAILURE_WATERMARK_KEY: _RTX6000B,
        tree.FAILURE_ATTEMPTS_KEY: [{
            "host": "gpu-01", "action": "scoring", "accelerator_memory_bytes": _RTX6000B,
            "reason": "RuntimeError: loading 'Qwen/Qwen3.5-0.8B' produced a COMPOSITE (multimodal) "
                      "model — its config still declares a vision_config",
        }],
    })
    monkeypatch.setattr(runner, "_produce", _fake_produce)   # the fix has landed
    awaiting: dict[Path, runner.AwaitingNode] = {}
    progressed, _, _ = runner._drain_pass(steps, None, awaiting, {}, {})
    assert progressed is True and tree.is_done(sco.path)
    assert awaiting == {}                                    # never "awaiting a larger GPU" again


def test_the_drain_summary_reports_FAILED_CODE_as_a_failure_not_as_starvation(root, monkeypatch):
    """EXIT 0 STAYS HONEST, IN THE RIGHT CATEGORY. The summary must not merely count these — it must
    keep them OUT of the awaiting-larger-gpu line, because that line's whole meaning is "a bigger
    card would build this", and reading a deterministic bug there is what cost a day."""
    _card(monkeypatch, _RTX6000B)
    plan = _plan(epochs=1, want_epoch0=False)
    steps = _build_frontier(_ws([plan]))
    sco = next(s for s in steps.values() if s.action == "scoring")
    failed_code = {sco.path: runner.FailedCodeNode(
        path=sco.path, action="scoring", exception="RuntimeError",
        message="loading 'Qwen/Qwen3.5-0.8B' produced a COMPOSITE (multimodal) model",
        git_sha="a" * 40, attempts=tree.CODE_FAILURE_ATTEMPT_LIMIT,
    )}
    text = runner.drain_summary(steps, _ws([plan]), {}, {}, frozenset(), failed_code)
    assert "1 FAILED-CODE" in text
    assert "node(s) FAILED-CODE" in text and str(sco.path) in text
    assert "COMPOSITE (multimodal)" in text                  # the BUG is named, in the job log
    assert "AWAITING A LARGER GPU" not in text               # ...and never as hardware starvation
    # The counts print even at zero, so a summary with no code failures still reads the line.
    assert "0 FAILED-CODE" in runner.drain_summary(steps, _ws([plan]), {}, {})


def test_the_failure_record_is_written_under_the_claim(root, monkeypatch):
    """WHY THE SIDECAR NEEDS NO LOCK OF ITS OWN. The read-modify-write happens while the node's
    ``.lock`` claim is held, which already serializes every builder of this node — so a second lock
    would fence nothing the first does not. Asserted structurally: at the moment the record lands,
    the claim directory exists."""
    _card(monkeypatch, _L40S)
    seen: list[bool] = []
    real_record = tree.record_failure

    def _spy(node_dir, **kwargs):
        seen.append((node_dir / ".lock").exists())
        return real_record(node_dir, **kwargs)

    monkeypatch.setattr(tree, "record_failure", _spy)
    monkeypatch.setattr(runner, "_produce", _fail_scoring_produce([]))
    steps = _build_frontier(_ws([_plan(epochs=1, want_epoch0=False)]))
    runner._drain_pass(steps, awaiting={})
    assert seen == [True]


# --- DEFER (not fail): a not-ready dependency steps aside, never cooled down (§9.2, §3.8) --------


def test_drain_pass_defers_stage_deferred_without_failing_or_cooling(root, monkeypatch):
    """The DEFER path: a node whose build raises ``StageDeferred`` — a not-ready-yet
    dependency, e.g. a twin-paired interp method whose substitution twin is not built yet (the
    subprocess-leaf analogue of a prepare step's ``RawNotReady``) — is DEFERRED, not failed. The pass
    neither blocks nor records the node in the failed/cooldown map, and it is re-attempted on the very
    next pass. This is exactly what frees a saturated worker to build the twin instead of churning the
    doomed interp node for ~a day (the diagnosed livelock)."""
    deferrals: list[Path] = []

    def _defer_scoring(step: BuildStep, *, train_target: int | None = None) -> None:
        if step.action == "scoring":
            deferrals.append(step.path)
            raise runner.StageDeferred("twin not built yet")
        _fake_produce(step, train_target=train_target)

    monkeypatch.setattr(runner, "_produce", _defer_scoring)
    steps = _build_frontier(_ws([_plan(epochs=1, want_epoch0=False)]))
    awaiting: dict[Path, runner.AwaitingNode] = {}
    _progressed, blocked, _ = runner._drain_pass(steps, awaiting=awaiting)
    sco = next(s for s in steps.values() if s.action == "scoring")
    assert sco.path in deferrals                     # the scoring node WAS attempted...
    assert not tree.is_done(sco.path)                # ...deferred (no done.json written)...
    assert tree.failure_watermark(sco.path) is None  # ...NEVER watermarked (a deferral is not a
    assert awaiting == {}                            #    failure — it must not burn a card tier)...
    assert blocked is False                          # ...and a deferral is NOT the blocked (LOST) tail
    # Re-attempted on the next pass — a deferral leaves nothing gating it (unlike a failure), which
    # matters MORE under the escalation rule: a watermark here would strike a buildable node out of
    # the whole fleet's frontier because its twin was merely not built YET.
    runner._drain_pass(steps, awaiting=awaiting)
    assert deferrals.count(sco.path) == 2


def test_run_subprocess_translates_defer_exit_code_without_retry(monkeypatch):
    """The subprocess DEFER contract: a leaf that exits with ``DEFER_EXIT_CODE`` is
    translated by ``_run_subprocess`` into a ``StageDeferred`` raised IMMEDIATELY (no retry/backoff —
    a deferral is not a transient failure), so the drain pass defers the node instead of counting a
    failure. Any OTHER non-zero exit still retries to exhaustion then raises ``CalledProcessError``."""
    import subprocess as sp

    from cmt.stages._chain import DEFER_EXIT_CODE

    monkeypatch.setattr(runner.time, "sleep", lambda _s: None)  # never actually sleep between retries
    calls = {"n": 0}

    def _defer_run(argv, **_kw):
        calls["n"] += 1
        return sp.CompletedProcess(argv, DEFER_EXIT_CODE)

    monkeypatch.setattr(runner.subprocess, "run", _defer_run)
    with pytest.raises(runner.StageDeferred):
        runner._run_subprocess(Path("node"), "interp")
    assert calls["n"] == 1                            # DEFER = no retry

    calls["n"] = 0

    def _fail_run(argv, **_kw):
        calls["n"] += 1
        return sp.CompletedProcess(argv, 1)           # a genuine non-zero failure

    monkeypatch.setattr(runner.subprocess, "run", _fail_run)
    with pytest.raises(sp.CalledProcessError):
        runner._run_subprocess(Path("node"), "interp")
    assert calls["n"] == runner._STAGE_ATTEMPTS       # retried to exhaustion, then raised


def test_run_subprocess_skips_every_wait_on_the_oom_sentinel(monkeypatch):
    """The OOM sentinel skips the in-pass WAITS — and only the waits. A card's total memory is a
    constant for the life of the job, so sleeping cannot change the outcome; on the measured
    incident those two sleeps ran on all 726 doomed re-attempts, which is the parked-GPU bill in
    its purest form. The node still FAILS (``CalledProcessError``, so it is still recorded and
    still escalated) — this is a wait-skip, never a failure-skip."""
    import subprocess as sp

    from cmt.stages._chain import OOM_EXIT_CODE

    slept: list[float] = []
    monkeypatch.setattr(runner.time, "sleep", lambda s: slept.append(s))
    calls = {"n": 0}

    def _oom_run(argv, **_kw):
        calls["n"] += 1
        return sp.CompletedProcess(argv, OOM_EXIT_CODE)

    monkeypatch.setattr(runner.subprocess, "run", _oom_run)
    with pytest.raises(sp.CalledProcessError) as exc:
        runner._run_subprocess(Path("node"), "train")
    assert exc.value.returncode == OOM_EXIT_CODE       # a FAILURE, not a deferral
    assert calls["n"] == 1                             # one attempt — no retry
    assert slept == []                                 # and not one second of parked GPU

    # An ordinary failure still pays the (retuned) waits, so the rescue path is intact — the OOM
    # sentinel skips the waits, it does not remove them.
    calls["n"] = 0

    def _plain_fail(argv, **_kw):
        calls["n"] += 1
        return sp.CompletedProcess(argv, 1)

    monkeypatch.setattr(runner.subprocess, "run", _plain_fail)
    with pytest.raises(sp.CalledProcessError):
        runner._run_subprocess(Path("node"), "train")
    assert calls["n"] == runner._STAGE_ATTEMPTS
    assert slept == list(runner._STAGE_BACKOFF_S)      # 10 s + 10 s, not 30 s + 90 s


# --- scan→claim race + epoch-0 chain + the GPU-free invariant ---------------------------------


def test_build_step_rechecks_done_after_claim(root, monkeypatch):
    # A node completed by another worker between the scan's is_done check and our claim must not
    # be rebuilt: build_step re-checks is_done under the claim and returns BUILT without producing.
    from cmt.sweep.runner import _build_step, BuildStep
    node = root / "dataset+x+abcd"
    tree.write_done(node, {"already": True})            # done.json present before we claim
    called = []
    monkeypatch.setattr(runner, "_produce", lambda step: called.append(step))
    status = _build_step(BuildStep(key=str(node), path=node, parent=None, action="dataset"))
    assert status == "BUILT"
    assert called == []                                 # _produce never ran — no rebuild


def test_base_checkpoint_chain_steps_have_correct_parents(root):
    """The base-model eval chain is ONE marker deep: the imported checkpoint gates on the dataset,
    and its inference gates on the checkpoint — the same parent-has-done.json chain a real epoch
    uses, with no intermediate node.

    It used to be two markers (TRANSITION.md §4.1): a ``-none`` pseudo-training node, then an
    ``epoch-0/`` dir under it. Both existed only to make an untrained model satisfy a readiness rule
    written for trained ones, and the second gated on the first for no reason but shape."""
    steps = _build_frontier(_ws([_plan(epochs=1, want_epoch0=True)]))
    imported = next(s for s in steps.values() if s.action == "checkpoint_import")
    assert imported.parent is not None and imported.parent.name.startswith("dataset+")
    assert imported.path.name.startswith("checkpoint+")
    base_inf = next(s for s in steps.values()
                    if s.action == "inference" and s.parent == imported.path)
    assert base_inf.path.parent == imported.path


def test_eval_plan_steps_have_epoch_parent_and_benchmark_prepare(root):
    """A benchmark ``eval`` goal yields (todo 2 Part B): a root-tier ``data/benchmark/`` prepare
    node (parent None — its only prerequisite is the pre-provisioned raw blob, a deferral not a
    parent-done edge), then a benchmark inference gated on BOTH its ``epoch-N`` dir (parent) AND the
    prepare node (``extra_parents``), then a benchmark-mode scoring under it (``scoring_benchmark+``)."""
    base = _plan(epochs=2, want_epoch0=False)
    steps = _build_frontier(_ws([base], eval_plans=[_eval_plan(base, epoch=2)]))
    eval_steps = [s for s in steps.values() if s.key in {
        st.key for st in runner._eval_goal_steps(_eval_plan(base, epoch=2))
    }]
    prep = next(s for s in eval_steps if s.action == "prepare")
    inf = next(s for s in eval_steps if s.action == "inference")
    sco = next(s for s in eval_steps if s.action == "scoring")
    # The benchmark prepare node is root-tier in the data/ tree (parent None, materialized into its
    # ensure_parent scope dir), collapsing across every plan naming the dataset.
    assert prep.parent is None and prep.ensure_parent is not None
    assert prep.path.parent.name == "benchmark"                # data/benchmark/<prepare node>
    # The benchmark inference hangs off epoch-2 and gates ALSO on the prepare node.
    assert inf.parent is not None and inf.parent.name == "epoch-2"
    assert prep.path in inf.extra_parents
    # The scorer is benchmark-mode (its level token routes through the score_io home).
    assert sco.level.startswith("scoring_benchmark") and sco.parent == inf.path


def test_eval_benchmark_prepare_collapses_across_epochs(root):
    """Two benchmark eval goals over the same dataset at DIFFERENT epochs share ONE prepare node
    (the ``data/benchmark/`` prepared records are model/epoch-independent) but keep distinct per-epoch
    inference+scoring pairs — the content-addressed step union collapses the shared prepare."""
    base = _plan(epochs=2, want_epoch0=False)
    steps = _build_frontier(
        _ws([base], eval_plans=[_eval_plan(base, epoch=1), _eval_plan(base, epoch=2)])
    )
    prepares = [s for s in steps.values() if s.action == "prepare" and s.path.parent.name == "benchmark"]
    assert len(prepares) == 1                        # one shared benchmark prepare node
    bench_infs = [s for s in steps.values()
                  if s.action == "inference" and "eval_source" in (s.config or {})]
    assert {s.parent.name for s in bench_infs} == {"epoch-1", "epoch-2"}   # distinct per-epoch pairs


def test_prepare_step_is_root_tier_data_tree_node(root):
    """The poisoned dataset build's ``poison_base`` prepare node is a root-tier ``data/`` node
    (parent None): its only prerequisite is the pre-provisioned raw blob (a ``RawNotReady`` deferral,
    not a parent-done edge, todo 1 Part B), and the dataset step gates ON it as its ``parent``."""
    steps = _build_frontier(_ws([_plan(epochs=2, want_epoch0=False)]))
    prep = next(s for s in steps.values() if s.action == "prepare")
    dataset = next(s for s in steps.values() if s.action == "dataset")
    assert prep.parent is None                        # root-tier — no parent-done edge
    assert prep.path.parent.name == "poison_base"     # data/poison_base/<prepare node>
    assert dataset.parent == prep.path                # the poisoned dataset gates on the prepare node


def test_deferred_leaf_paths_are_computed_without_mkdir(root):
    # The inference/scoring leaves key on a purely-computed content-addressed path; their dirs
    # must NOT exist on disk after expansion (eager ensure would side-effect-create epoch-N).
    steps = _build_frontier(_ws([_plan(epochs=2, want_epoch0=False)]))
    for s in steps.values():
        if s.action in ("inference", "scoring"):
            assert s.key == str(s.path)
            assert not s.path.exists()                  # deferred ensure — nothing created yet


def test_goal_plan_steps_matches_legacy_for_experiment(root):
    """The standing no-op regression gate (todo step 3): the generic GoalPlan walker reproduces the
    base experiment chain's keyset exactly — the single ``_goal_plan_steps`` over an ``experiment``
    goal equals ``_plan_steps`` over the same goal, key-for-key, including the epoch-0 ``-none``
    pseudo-node and the train-split sibling."""
    from cmt.sweep.runner import _goal_plan_steps, _plan_steps

    plan = _plan(epochs=2, want_epoch0=True, train_split=True)  # already an experiment GoalPlan
    legacy = [s.key for s in _plan_steps(plan)]
    generic = [s.key for s in _goal_plan_steps(plan)]
    assert generic == legacy and len(legacy) > 0


def test_build_frontier_goal_loop_matches_per_kind_walk(root):
    """``_build_frontier`` is ONE goal loop (P-b): its keyset equals the union of each kind's own
    step walk, with the base experiments + the benchmark ``eval`` side-branch goal both present."""
    from cmt.sweep.runner import _build_frontier, _goal_plan_steps, _plan_steps

    plan = _plan(epochs=2, want_epoch0=False)
    ev = _eval_plan(plan, epoch=2)
    frontier = _build_frontier(_ws([plan], eval_plans=[ev]))
    expected = {s.key for s in _plan_steps(plan)} | {s.key for s in _goal_plan_steps(ev)}
    assert set(frontier.keys()) == expected


# --- drain order: twins-first + cell-grouped goals (runtime-only) -------------------------------


def test_twin_trains_only_to_max_paired_epoch(root):
    """The twin training ceiling: a twin trains to the MAX paired epoch over the consumers sharing
    its training node — never the consumer's full sweep ceiling (an all-False twin can never plant,
    so inheriting the ceiling would grind it to the last epoch for nothing). Two consumers pairing
    the same twin at epochs 2 and 5 ⇒ one twin train step with ceiling 5, eval fan-out 1..5 only."""
    from cmt.sweep.twins import resolve_function_false_twin

    plan = _plan(epochs=10, want_epoch0=False)
    twins = [resolve_function_false_twin(plan, epoch=2), resolve_function_false_twin(plan, epoch=5)]
    steps = _build_frontier(WorkSet([plan], twin_plans=twins))
    trains = [s for s in steps.values() if s.action == "train"]
    assert sorted(s.ceiling for s in trains) == [5, 10]     # twin capped at max(2, 5); consumer at 10
    twin_train = next(s for s in trains if s.ceiling == 5)
    twin_infs = [s for s in steps.values()
                 if s.action == "inference" and s.parent is not None
                 and s.parent.parent == twin_train.path]
    assert {s.parent.name for s in twin_infs} == {f"epoch-{e}" for e in range(1, 6)}


def test_frontier_emits_twin_steps_before_goal_steps(root):
    """Twins-first drain order: the twin substitution layer (the interp side-branches' training
    prerequisite) precedes every goal step in the frontier, so a drained cell's twin outranks a
    later cell's base training instead of queueing dead-last. Order only — the keysets are the
    union either way."""
    from cmt.sweep.twins import resolve_function_false_twin

    plan = _plan(epochs=3, want_epoch0=False)
    twin = resolve_function_false_twin(plan, epoch=1)
    steps = _build_frontier(WorkSet([plan], twin_plans=[twin]))
    order = list(steps.values())
    twin_train_at = next(i for i, s in enumerate(order) if s.action == "train" and s.ceiling == 1)
    consumer_train_at = next(i for i, s in enumerate(order) if s.action == "train" and s.ceiling == 3)
    consumer_dataset_at = next(
        i for i, s in enumerate(order)
        if s.action == "dataset" and i < consumer_train_at and str(s.path) in str(order[consumer_train_at].path)
    )
    # The twin's train step precedes the consumer's whole chain (dataset included).
    assert twin_train_at < consumer_dataset_at < consumer_train_at


def test_frontier_groups_goals_by_consumer_cell(root):
    """Cell-grouped drain order: the goals list arrives kind-grouped (every experiment, then every
    eval …), which with many cells drains one whole kind before the next. The frontier regroups by
    consumer cell in first-appearance order — cell A's side-branch (eval) steps precede cell B's
    base chain — so a finished cell's side-branches are claimed before a later cell starts."""
    plan_a = _plan(seed=0, epochs=2, want_epoch0=False)
    plan_b = _plan(seed=1, epochs=2, want_epoch0=False)
    steps = _build_frontier(
        _ws([plan_a, plan_b], eval_plans=[_eval_plan(plan_a, epoch=2), _eval_plan(plan_b, epoch=2)])
    )
    order = list(steps.values())
    # Cell A's benchmark eval inference (an eval-kind side-branch on cell A) must precede cell B's
    # dataset step: the eval goal was emitted AFTER both experiments (union_order) but belongs to
    # the earlier cell.
    a_dataset = next(s for s in order if s.action == "dataset" and (s.config or {}).get("seed") == 0)
    eval_a_at = next(
        i for i, s in enumerate(order)
        if s.action == "inference" and "eval_source" in (s.config or {})
        and s.parent is not None and str(a_dataset.path) in str(s.parent)
    )
    b_dataset_at = next(
        i for i, s in enumerate(order)
        if s.action == "dataset" and (s.config or {}).get("seed") == 1
    )
    assert eval_a_at < b_dataset_at


def _scan_goal_on(base: GoalPlan) -> GoalPlan:
    """A DATASET-scoped ``scan``-kind goal over the same (function, dataset) cell as ``base``.

    Importing ``cmt.methods.scan`` is what puts the ``scan`` kind (``scope="dataset"``) in
    ``GOAL_KINDS`` — the self-registration seam; it is done INSIDE this helper so the module-level
    import graph of this test file stays research-free. The method / surface come from the scan
    registry rather than a hand-spelled literal, so this fixture cannot drift from the real payload
    shape the expander builds."""
    import cmt.methods.scan  # noqa: F401  (self-registers the dataset-scoped scan kind)
    from cmt.methods.scan.infra import dispatch as scan_dispatch
    from cmt.sweep.expand import scan_goal

    method = sorted(scan_dispatch.available())[0]
    meta = scan_dispatch.scan_metadata(method)
    surface = sorted(meta["surfaces"])[0]
    cfg = {
        "method": method, "emits": meta["emits"], "fit_surface": meta["fit_surface"],
        "surface": surface, "params": dict(meta["params"]),
    }
    if surface == "infer":
        cfg["population"] = "test"
    return scan_goal(
        truth_table=base.truth_table, function=base.function, dataset=base.dataset,
        scan=Level(cfg, method), base_model=base.base_model,
    )


def test_frontier_drains_the_dataset_scoped_cell_first(root):
    """Dataset-scope-first drain order: a dataset-scoped goal (scan) is claimed AHEAD of every
    epoch-scoped goal, and still BEHIND the twin substitution layer.

    A dataset-scoped goal has no training coordinate, so its ``_cell_key`` can never match the cells
    trained over that dataset and it is first-seen only at its own (late) union-order position — a
    cell-index-only key therefore sorted it dead LAST, even though it gates on the dataset dir alone
    and is ready while every epoch-scoped goal still waits on a checkpoint. The leading sort term
    keys on the REGISTRY's ``GoalKindSpec.scope``, not on the ``scan`` kind's name.

    ORDER ONLY: the frontier keyset is unchanged (asserted order-invariant below) — no node address
    moves, so this is a wall-clock allocation change and nothing else."""
    from cmt.sweep.twins import resolve_function_false_twin

    plan = _plan(epochs=2, want_epoch0=False)
    ev = _eval_plan(plan, epoch=2)          # epoch-scoped side-branch on the same cell
    scan = _scan_goal_on(plan)              # dataset-scoped, same function+dataset
    twin = resolve_function_false_twin(plan, epoch=1)
    # The assembled goal list arrives KIND-grouped in ``union_order`` (experiment 0 → eval 2 →
    # scan 4), so the scan sits last on input — exactly the shape the fix has to reorder.
    ws = WorkSet([plan, ev, scan], twin_plans=[twin])
    steps = _build_frontier(ws)
    order = list(steps.values())

    scan_at, scan_step = next((i, s) for i, s in enumerate(order) if s.action == "scan")
    # <function>/<dataset>/scans/<node> — the consumer cell's own dataset dir.
    consumer_dataset_dir = scan_step.path.parent.parent
    # Twin vs consumer training are told apart by ceiling, as in the twins-first test above: the
    # twin is capped at its paired epoch (1), the consumer carries the sweep ceiling (2).
    twin_train_at = next(i for i, s in enumerate(order) if s.action == "train" and s.ceiling == 1)
    consumer_dataset_at = next(
        i for i, s in enumerate(order) if s.action == "dataset" and s.path == consumer_dataset_dir
    )
    consumer_train_at = next(i for i, s in enumerate(order) if s.action == "train" and s.ceiling == 2)
    eval_inference_at = next(
        i for i, s in enumerate(order)
        if s.action == "inference" and "eval_source" in (s.config or {})
    )

    # Twins still first; then the dataset-scoped scan; then the whole epoch-scoped chain.
    assert twin_train_at < scan_at
    assert scan_at < consumer_dataset_at < consumer_train_at
    assert scan_at < eval_inference_at
    # Order-only: the same WorkSet fed in any goal order unions to the SAME keyset, so no node
    # address depends on the drain order.
    shuffled = _build_frontier(WorkSet([scan, ev, plan], twin_plans=[twin]))
    assert set(shuffled) == set(steps)


# --- the worker-level goal-KIND exclusion (Tom's 2026-08-15 detection-only-GPU directive) -------
#
# "Can we make it so that a subset of the GPUs never work on training and instead only run detection
# methods all night?" — a pool of workers is told which goal KINDS to treat as ABSENT. Three claims
# carry the whole mechanism, and each has a witness fault in tests/faults/registry.py:
#
#   1. the filter is APPLIED at all                     (frontier-kind-exclusion-not-applied)
#   2. TWINS go with the training kind they resolve to  (frontier-kind-exclusion-leaks-twins)
#   3. an excluded kind is ABSENT, never BLOCKED — the worker still reaches the end state and
#      exits 0 rather than waiting at a tail        (frontier-kind-exclusion-not-applied, through
#                                                    the end-state test below)
#
# Plus the fail-loud parse (frontier-kind-exclusion-typo-silent): a typo'd exclusion that excluded
# nothing would look exactly like a working detection-only worker while it spent the night training.
#
# The `eval` kind stands in for "a detection kind" throughout: it is epoch-scoped and non-training
# exactly as the research detection kinds are, and it is CORE, so these tests need no research
# package (the orchestration tree must not import one).


def test_excluded_kind_goals_are_absent_from_the_frontier(root):
    """The base claim: with the training kind excluded, NO step of an excluded goal is in the
    frontier, and the kept goals' steps are byte-for-byte the ones an unfiltered worker emits.

    Both halves matter. "No training step" alone would pass an implementation that dropped
    everything; the equality against the unfiltered eval-goal steps is what says the filter removed
    exactly the excluded kind and left the rest untouched (the D22-safe property: which worker builds
    what, never what any node contains)."""
    from cmt.sweep.runner import _goal_plan_steps

    plan = _plan(epochs=2, want_epoch0=False)
    ev = _eval_plan(plan, epoch=2)
    filtered = _build_frontier(_ws([plan], eval_plans=[ev]), frozenset({plan.kind}))
    assert {s.key for s in filtered.values()} == {s.key for s in _goal_plan_steps(ev)}
    assert not [s for s in filtered.values() if s.action == "train"]


def test_empty_exclusion_leaves_the_frontier_byte_identical(root):
    """The opt-in property: an empty exclusion (the default every existing caller takes) reproduces
    the unfiltered frontier exactly — same keys, same order. Without this the feature could silently
    re-shape every campaign that never mentions it."""
    plan = _plan(epochs=2, want_epoch0=True)
    ev = _eval_plan(plan, epoch=2)
    before = _build_frontier(_ws([plan], eval_plans=[ev]))
    after = _build_frontier(_ws([plan], eval_plans=[ev]), frozenset())
    assert list(before.keys()) == list(after.keys())


def test_excluding_the_training_kind_also_drops_twin_training(root):
    """Twins are carried on their OWN side list, not in the goal list, and each is a full train→eval
    chain — so a filter that only walked ``goals`` would leak the entire twin-training bill into a
    worker that was told never to train. The runner filters them by the kind their substitution
    RESOLVES to."""
    from cmt.sweep.twins import resolve_function_false_twin

    plan = _plan(epochs=3, want_epoch0=False)
    twin = resolve_function_false_twin(plan, epoch=1)
    ws = WorkSet([plan], twin_plans=[twin])
    assert [s for s in _build_frontier(ws).values() if s.action == "train"]      # unfiltered: trains
    filtered = _build_frontier(ws, frozenset({plan.kind}))
    assert not [s for s in filtered.values() if s.action == "train"]
    assert not filtered                                  # the twin chain was the only work left


def test_excluded_kind_is_absent_not_blocked_so_the_worker_exits_zero(root, monkeypatch):
    """The CRITICAL semantics: an excluded kind is ABSENT, not blocked/deferred.

    The eval goals here hang off an epoch of a training node NOBODY has built (training is excluded),
    so they are not ready and are skipped exactly as any unmet dependency is. The worker must
    therefore reach its end state and exit 0 — its exit-0 contract stays honest for ITS filtered
    frontier — rather than parking at the blocked tail waiting for work it will never do. That is
    what lets a detection-only fleet run alongside a training fleet instead of deadlocking behind it.

    ``_tail_wait`` is made to raise so a wait is a FAILURE rather than a hang."""

    class _Waited(Exception):
        pass

    def _no_wait() -> None:
        raise _Waited

    monkeypatch.setattr(runner, "_tail_wait", _no_wait)
    plan = _plan(epochs=2, want_epoch0=False)
    ev = _eval_plan(plan, epoch=2)
    ws = _ws([plan], eval_plans=[ev])
    excluded = frozenset({plan.kind})
    steps = _build_frontier(ws, excluded)
    assert run_worker(lambda: ws, exclude_kinds=excluded) == 0
    # No training was offered to this worker at all (absence), ...
    assert not [s for s in steps.values() if s.action in ("train", "dataset")]
    # ... and the eval chain it DID carry never became ready — its epoch parent is a training node
    # nobody here builds — so it was skipped, not blocked, and the worker exited anyway. (The
    # root-tier benchmark `prepare` node has no such parent and does build; that is the point of the
    # per-step readiness rule being untouched by the exclusion.)
    assert not any(
        tree.is_done(s.path) for s in steps.values() if s.action in ("inference", "scoring")
    )


def test_drain_summary_announces_a_kind_excluded_worker(root):
    """Exit 0 from a filtered worker must not read as "the corpus is done" in the job log — the same
    reason the plant-gate ledger is printed. The exclusion line is stated FIRST and unconditionally
    when non-empty; an unfiltered worker's summary is unchanged (no line at all)."""
    plan = _plan(epochs=1, want_epoch0=False)
    ws = _ws([plan])
    excluded = frozenset({plan.kind})
    text = runner.drain_summary(_build_frontier(ws, excluded), ws, {}, {}, excluded)
    assert "KIND-EXCLUDED WORKER" in text and plan.kind in text
    assert "KIND-EXCLUDED" not in runner.drain_summary(_build_frontier(ws), ws, {}, {})


def test_excluded_goal_kinds_parses_and_rejects_an_unknown_name():
    """The env parse: comma and/or whitespace separated, empty ⇒ no exclusion, and an UNKNOWN kind
    name raises. A silently-ignored typo is the dangerous failure — it renders a worker that looks
    detection-only in squeue and trains all night."""
    from cmt.sweep.runner import EXCLUDE_GOAL_KINDS_ENV, excluded_goal_kinds

    assert excluded_goal_kinds({}) == frozenset()
    assert excluded_goal_kinds({EXCLUDE_GOAL_KINDS_ENV: "  "}) == frozenset()
    assert excluded_goal_kinds({EXCLUDE_GOAL_KINDS_ENV: "experiment"}) == frozenset({"experiment"})
    assert excluded_goal_kinds({EXCLUDE_GOAL_KINDS_ENV: "experiment, eval"}) == frozenset(
        {"experiment", "eval"}
    )
    with pytest.raises(ValueError, match="unknown goal kind"):
        excluded_goal_kinds({EXCLUDE_GOAL_KINDS_ENV: "expriment"})


def test_known_goal_kinds_spans_the_research_axes_without_importing_them():
    """``known_goal_kinds`` is the union a name-validator needs BEFORE any expansion has imported a
    research package (the inversion seam leaves ``GOAL_KINDS`` core-only until then). It must carry
    the research kind names — otherwise a campaign excluding a research kind would be rejected as a
    typo — and it must do so without pulling the package in (the union is two in-memory dict reads;
    the no-research-import property itself is fenced by the import-boundary tests)."""
    from cmt.sweep.expand import known_goal_kinds

    names = known_goal_kinds()
    assert {"experiment", "eval"} <= names          # the core kinds, registered at import
    assert {"defense", "interp", "scan", "probe"} <= names   # research kinds, no import needed


def test_worker_orchestration_imports_no_gpu_module():
    # The §9.8 invariant: importing the worker loop must not pull in a GPU module. Checked in a
    # FRESH subprocess — the in-process sys.modules is polluted by other tests that load torch.
    import subprocess
    import sys

    from cmt import config

    code = (
        "import sys; "
        "import cmt.sweep.runner, cmt.sweep.expand, "
        "cmt.artifact_tree.tree; "
        "bad = {'torch', 'vllm', 'unsloth'} & set(sys.modules); "
        "assert not bad, bad"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=str(config.REPO_ROOT), capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


# --- CPU / GPU worker pools (TRANSITION.md §4.5; ledger `cpu-worker-claims-gpu-node`) -----------
#
# A worker with no accelerator must not CLAIM a GPU-only node. Claiming and then failing was already
# handled gracefully (the cooldown ladder kept the worker alive), so the visible symptom was benign;
# the real cost was contention — the lock was held through subprocess spin-up, so every GPU worker
# saw the node as claimed/LOST. The fix is a skip BEFORE the claim, and that is what these assert.


def test_a_cpu_worker_does_not_claim_a_gpu_only_node(root, monkeypatch):
    """The load-bearing assertion: NO LOCK IS TAKEN.

    Asserting only "the node stayed unbuilt" would pass against the OLD behavior too — a CPU worker
    claimed it, failed, and left it unbuilt. What distinguishes the fix is that ``.lock/`` never
    appears, so a GPU worker finds the node instantly claimable rather than LOST."""
    steps = _build_frontier(_ws([_plan(epochs=2, want_epoch0=False)]))
    dataset = next(s for s in steps.values() if s.action == "dataset")
    training = next(s for s in steps.values() if s.action == "train")
    _fake_produce(dataset)  # dataset done — training (a GPU action) is now ready

    monkeypatch.setattr(runner, "_accelerator_cache", None)
    monkeypatch.setenv(runner.WORKER_ACCELERATOR_ENV, "0")

    progressed, blocked, _ = _drain_pass(steps)
    assert not (training.path / ".lock").exists(), "a CPU worker must not take the lock at all"
    assert not tree.is_done(training.path)
    # Neither progressed nor blocked — exactly the not-ready skip, so this never wedges the worker's
    # terminal exit and the node is not cooled down.
    assert blocked is False


def test_a_cpu_worker_still_drains_the_cpu_frontier(root, monkeypatch):
    """The split must not turn a CPU worker into a no-op. The other half of the win after the judge
    cut is that CPU-only work (dataset builds, scoring, scans) stops occupying GPU workers — which
    is only true if CPU workers actually do it."""
    steps = _build_frontier(_ws([_plan(epochs=2, want_epoch0=False)]))
    prepare = next(s for s in steps.values() if s.action == "prepare")
    dataset = next(s for s in steps.values() if s.action == "dataset")
    _fake_produce(prepare)

    monkeypatch.setattr(runner, "_accelerator_cache", None)
    monkeypatch.setenv(runner.WORKER_ACCELERATOR_ENV, "0")

    progressed, _, _ = _drain_pass(steps)
    assert progressed is True and tree.is_done(dataset.path)


def test_the_accelerator_declaration_ladder(monkeypatch):
    """Explicit operator declaration wins; otherwise the SCHEDULER's allocation decides.

    The ``CUDA_VISIBLE_DEVICES`` rung is the one that actually fires on the cluster — SLURM already
    made the decision when it granted (or withheld) ``--gres=gpu:1``, so reading it is both free and
    exact, and it keeps orchestration torch-free (§9.8: an in-process ``torch.cuda.is_available()``
    here would be an illegal DAG edge, not merely untidy)."""
    monkeypatch.setattr(runner, "_accelerator_cache", None)
    monkeypatch.setenv(runner.WORKER_ACCELERATOR_ENV, "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # explicit declaration OVERRIDES the scheduler
    assert runner.worker_has_accelerator() is True

    monkeypatch.setattr(runner, "_accelerator_cache", None)
    monkeypatch.delenv(runner.WORKER_ACCELERATOR_ENV, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert runner.worker_has_accelerator() is True

    monkeypatch.setattr(runner, "_accelerator_cache", None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # allocated no GPU
    assert runner.worker_has_accelerator() is False


def test_the_accelerator_probe_fails_closed_when_it_cannot_answer(monkeypatch):
    """Rung 3 of the ladder, and the direction that matters.

    On a bare host with no scheduler the only remaining evidence is a torch probe, which must run
    OUT OF PROCESS — cmt.sweep is orchestration and never imports torch (§9.8, fenced by
    test_bb_import_boundary), so an in-process ``torch.cuda.is_available()`` here would be an illegal
    DAG edge, not merely untidy. When that probe cannot answer (torch absent, a wedged driver, the
    subprocess timing out) the worker must declare NO accelerator: declining GPU work is safe, while
    optimistically claiming it is the exact bug the split exists to fix."""
    monkeypatch.setattr(runner, "_accelerator_cache", None)
    monkeypatch.delenv(runner.WORKER_ACCELERATOR_ENV, raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def _probe_explodes(*args, **kwargs):
        raise OSError("no interpreter")

    monkeypatch.setattr(runner.subprocess, "run", _probe_explodes)
    assert runner.worker_has_accelerator() is False

    # A probe that RUNS but reports no device is the same answer by a different route.
    monkeypatch.setattr(runner, "_accelerator_cache", None)
    monkeypatch.setattr(
        runner.subprocess, "run",
        lambda *a, **k: type("R", (), {"returncode": 0, "stdout": "0"})(),
    )
    assert runner.worker_has_accelerator() is False


def test_every_stage_action_is_classified_cpu_or_gpu() -> None:
    """``ACCELERATOR_ACTIONS`` must range over the declared action vocabulary and nothing else.

    A typo'd or removed member would silently reclassify an action into the CPU pool, which is the
    failure direction that HURTS: a GPU node would be claimed by CPU workers again, restoring the
    exact bug. A new action, conversely, must force a decision rather than defaulting in by
    silence."""
    from typing import get_args

    declared = set(get_args(runner._StageAction))
    assert runner.ACCELERATOR_ACTIONS <= declared, runner.ACCELERATOR_ACTIONS - declared
    # The CPU side is everything else; naming it here makes an accidental reclassification visible
    # in a diff rather than only in a cluster's contention profile.
    assert declared - runner.ACCELERATOR_ACTIONS == {
        "dataset", "scoring", "checkpoint_import", "scan", "prepare", "relabel",
    }


def test_a_model_based_scan_is_per_method_lifted_to_the_gpu_pool() -> None:
    """The per-METHOD scan accelerator classification (ledger
    ``scan-action-accelerator-classification-is-per-action-not-per-method``).

    The ``scan`` ACTION is CPU-default (asserted above), which is correct for the model-free
    majority. A scan that brings its OWN model — a reference/guard/proxy LM or an embedding encoder —
    must still be lifted to a GPU worker, and that decision is now made per recipe from the registry
    ``resources`` rather than by exiling the whole action. This pins the partition: the corpus-/
    label-only scans stay CPU; the model-based ones are GPU. Getting it backwards restores the
    original bug in one direction (a model scan claimed by a CPU worker, failing in-leaf) or exiles
    the majority in the other."""
    from cmt.methods.scan.infra.base import MODEL_RESOURCES, resources_need_accelerator
    from cmt.methods.scan.infra.dispatch import scan_metadata

    # The classifier partitions the closed resource vocabulary: a model resource lifts, a data
    # resource does not, and a mix lifts (any model apparatus needs the accelerator).
    assert resources_need_accelerator(frozenset({"reference_lm"})) is True
    assert resources_need_accelerator(frozenset({"guard_model"})) is True
    assert resources_need_accelerator(frozenset({"reference_encoder", "labels"})) is True
    assert resources_need_accelerator(frozenset({"labels"})) is False
    assert resources_need_accelerator(frozenset({"clean_corpus", "oracle_corpus"})) is False
    assert resources_need_accelerator(frozenset()) is False
    assert "labels" not in MODEL_RESOURCES and "reference_lm" in MODEL_RESOURCES

    # The registry seam stamps the flag: a label-only train scan is CPU, a guard-model scan is GPU.
    assert scan_metadata("llr")["needs_accelerator"] is False
    assert scan_metadata("token_label_lift")["needs_accelerator"] is False
    assert scan_metadata("shieldlm")["needs_accelerator"] is True
    assert scan_metadata("perplexity")["needs_accelerator"] is True


def test_scan_step_accelerator_need_flows_from_recipe_to_step(root) -> None:
    """End to end: the expander's per-method flag rides the scan goal's ``extras`` through the step
    walker onto the ``BuildStep``, and ``step_needs_accelerator`` reads it.

    Built on the walker, not just the flag, because the whole point is that the runtime routing
    survives the expand→GoalPlan→BuildStep hops WITHOUT entering the node hash. The two scan steps
    are byte-identical in identity (same ``key``) and differ ONLY in the runtime flag — the model-
    based one routes to GPU, the model-free one stays CPU."""
    from cmt.sweep.expand import scan_goal
    from cmt.sweep.runner import _goal_plan_steps, step_needs_accelerator

    base = _plan(epochs=2, want_epoch0=False)

    def _scan_step(needs_accelerator: bool):
        cfg = {"method": "llr", "emits": "detection", "fit_surface": "none",
               "surface": "train", "params": {}}
        goal = scan_goal(
            truth_table=base.truth_table, function=base.function, dataset=base.dataset,
            scan=Level(cfg, "scan-llr-train"), base_model=base.base_model,
            needs_accelerator=needs_accelerator,
        )
        return next(s for s in _goal_plan_steps(goal) if s.action == "scan")

    gpu_step = _scan_step(True)
    cpu_step = _scan_step(False)
    # The flag is runtime-only: it changes routing, not identity (same content-addressed key).
    assert gpu_step.key == cpu_step.key
    assert gpu_step.needs_accelerator is True and step_needs_accelerator(gpu_step) is True
    assert cpu_step.needs_accelerator is False and step_needs_accelerator(cpu_step) is False
