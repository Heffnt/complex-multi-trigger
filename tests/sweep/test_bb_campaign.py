"""Campaign orchestration: choice-file validation, per-pool sbatch rendering, the drain-loop
sequencing, the durable controller log, and the ops CLI.

The SLURM interface is injectable (``cmt.sweep.campaign.SlurmBackend``), so the drain loop — the
logic copy-pasted across four ``dev/*campaign*/`` controllers, then duplicated a fifth time by
``cmt/sweep/fleet.py`` before the merge — is unit-tested here with a scripted backend, no cluster.
The real ``campaigns/*.yaml`` choice-files are validated (they must parse, and every spec they name
must exist).

This file absorbed ``tests/sweep/test_bb_fleet.py`` at the fleet/campaign merge: adopt-on-restart
convergence, per-pool top-up, COMPLETED ⇒ scancel-all, TIMEOUT ⇒ replacement, sacct-lag tolerance,
the generated worker's proven env lines, the qos header, ``stop``, and fail-loud config parsing all
live here now, retargeted at the merged API.

Witness faults: ``campaign-fleet-size`` (per-pool exact-target refill), ``campaign-adopt-undercounts-pool``,
``campaign-dead-state-not-dropped``, ``campaign-drain-does-not-cancel-fleet``,
``campaign-qos-header-dropped``, ``campaign-worker-output-not-in-log-dir``,
``campaign-worker-not-offline``, ``campaign-slurm-bin-not-prepended``,
``campaign-controller-log-not-written``, ``campaign-job-name-truncated-to-prefix``,
``campaign-pool-exclusion-not-rendered`` (the per-pool goal-kind exclusion reaching the worker
sbatch — Tom's 2026-08-15 detection-only-GPU directive),
``campaign-limit-rejection-kills-controller``,
``campaign-submit-retry-swallows-real-sbatch-errors`` and
``campaign-retry-catches-every-submit-failure`` (the two halves of the DenyOnLimit retry — that a
full cap is waited out, and that nothing ELSE is, at both the classification and the catch seam),
``campaign-cancelled-plus-read-as-live`` and ``campaign-normalizer-too-eager`` (the two halves of
the sacct state READING — that a decorated dead state is recognized as dead, and that recognizing
it never costs a live or unknown state its life). Also
``campaign-stage-specs-truncated-to-the-first``, ``campaign-stages-flattened-into-one``,
``campaign-stage-order-reversed``, and ``campaign-repo-skew-compares-the-wrong-side`` (the
controller/worker checkout guard: which tree the workers actually run from).
"""
from __future__ import annotations

import os
import re
import subprocess
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest

from cmt.sweep import campaign as C
from cmt.artifact_tree import prune as retention_home

REPO_ROOT = Path(__file__).resolve().parents[2]
_ALL_CAMPAIGN_FILES = sorted((REPO_ROOT / "campaigns").glob("*.yaml"))


def _is_superseded(path: Path) -> bool:
    """Whether a shipped choice-file carries the ``superseded_by:`` interlock.

    Read as TEXT rather than through ``load_campaign``, which is exactly what refuses these files —
    a test that had to load one to find out it must not be loaded would be circular."""
    return any(
        line.strip().startswith("superseded_by:")
        for line in path.read_text(encoding="utf-8").splitlines()
    )


#: The LAUNCHABLE shipped choice-files. A superseded one is not among them by construction, which is
#: the whole content of the interlock: it is not a file that loads and then warns, it is a file that
#: does not load.
CAMPAIGNS = [p for p in _ALL_CAMPAIGN_FILES if not _is_superseded(p)]
SUPERSEDED_CAMPAIGNS = [p for p in _ALL_CAMPAIGN_FILES if _is_superseded(p)]

# Historical September work orders whose own headers explicitly say they are superseded and must
# not be relaunched. They remain untouched records; every other sept-* campaign opts into adapter
# retention below. (Only sept-jb-rescore has the newer structural superseded_by interlock.)
_SEPT_NOT_RELAUNCHABLE = frozenset({
    "sept-breadth-jailbreak.yaml",
    "sept-canary-ultrachat-qwen.yaml",
    "sept-canary-ultrachat.yaml",
    "sept-hp-ratiofixed.yaml",
    "sept-hp-replrungs.yaml",
    "sept-jb-rescore.yaml",
})


# --- the shipped choice-files parse + resolve (existence-validated at load) -----------------------


@pytest.mark.parametrize("path", CAMPAIGNS, ids=[p.stem for p in CAMPAIGNS])
def test_shipped_campaign_loads(path: Path) -> None:
    c = C.load_campaign(path)
    assert c.stages and all(s.specs for s in c.stages)
    assert c.pools
    # every rendered marker is substituted, for EVERY pool (fail-loud in render if a template edit
    # drops one)
    for pool in c.pools:
        sbatch = C.render_worker_sbatch(c, pool)
        assert c.job_name in sbatch and '"${CMT_PY_MAIN:-python}" sweep.py $SPECS' in sbatch
        assert "@@" not in sbatch


def test_launchable_or_not_yet_launched_september_campaigns_opt_into_adapter_retention() -> None:
    september = sorted((REPO_ROOT / "campaigns").glob("sept-*.yaml"))
    assert _SEPT_NOT_RELAUNCHABLE <= {path.name for path in september}
    for path in september:
        text = path.read_text(encoding="utf-8")
        if path.name in _SEPT_NOT_RELAUNCHABLE:
            assert "retention:" not in text
        else:
            assert "retention: final_epoch_only" in text


def test_a_superseded_campaign_is_REFUSED_at_load_not_merely_labelled() -> None:
    """The 2026-09-07 audit's F5. ``campaigns/sept-jb-rescore.yaml`` shipped with a DO-NOT-LAUNCH
    banner and nothing structural behind it — an instruction to a reader, guarding a failure mode
    whose whole character is that it does not announce itself: a re-score whose upstream has moved
    does not error, it silently becomes a full rebuild wearing a re-score's name and cost estimate.

    The refusal is at LOAD, so every verb (``check``, ``launch``, ``status``, ``stop``) refuses
    identically and no path exists that runs the file."""
    assert SUPERSEDED_CAMPAIGNS, "no shipped campaign carries the interlock — is the key spelled?"
    for path in SUPERSEDED_CAMPAIGNS:
        with pytest.raises(ValueError, match="SUPERSEDED"):
            C.load_campaign(path)


def test_the_superseded_key_names_a_campaign_that_exists() -> None:
    """A supersession pointing at nothing is a dead end rather than a redirect."""
    for path in SUPERSEDED_CAMPAIGNS:
        line = next(
            ln for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip().startswith("superseded_by:")
        )
        successor = line.split(":", 1)[1].strip().strip("'\"")
        assert (REPO_ROOT / successor).is_file(), f"{path.name} -> {successor!r} does not exist"


def test_at_least_the_four_ported_campaigns_exist() -> None:
    names = {p.stem for p in CAMPAIGNS}
    assert {"imech", "resweep", "defense", "train25"} <= names


def test_shipped_campaigns_carry_the_turing_cluster_shape() -> None:
    """The cluster shape that used to live in the deleted ``sweeps/fleet/turing.yaml`` is now the
    ``ClusterConfig`` default every shipped campaign inherits, and the deployed pool ceilings
    (``short`` = 12 GPUs, ``long`` = 4) are expressed per-campaign as pool targets.

    ``repo`` is the ONE default that is no longer a deployed absolute path (2026-09-06): silence
    now means "the checkout this controller runs from", because a hard-coded default is a launch
    that runs its controller from one tree and every worker from another with nothing saying so
    (steering ``campaign-repo-is-the-workers-checkout``). The claim that a silent campaign inherits
    the deployed shape is unchanged for every OTHER key and retargeted for this one — it is
    asserted below as self-resolution, not dropped."""
    imech = C.load_campaign(REPO_ROOT / "campaigns" / "imech.yaml")
    assert imech.cluster.slurm_bin == "/cm/shared/apps/slurm/current/bin"
    assert imech.cluster.cmt_output == "/home/ntheffernan/booleanbackdoors/cmt-output"
    assert imech.cluster.log_dir == "/home/ntheffernan/booleanbackdoors/fleet"
    assert imech.cluster.repo == C.REPO_ROOT.resolve().as_posix()
    assert [(p.name, p.partition, p.workers) for p in imech.pools] == [("short", "short", 12)]
    defense = C.load_campaign(REPO_ROOT / "campaigns" / "defense.yaml")
    assert [(p.name, p.partition, p.workers) for p in defense.pools] == [("long", "long", 4)]


def test_shipped_campaigns_do_not_share_a_job_name() -> None:
    """``job_name`` is a fleet's IDENTITY, so uniqueness across the shipped choice-files is an
    invariant rather than a convention: adopt-on-restart adopts EVERY live job carrying the name
    and ``stop`` scancels every one, so two campaigns sharing a name would adopt, then cancel,
    each other's workers — a mutual kill that reads on the cluster as "the fleet keeps dying"."""
    by_job: dict[str, list[str]] = {}
    for path in CAMPAIGNS:
        by_job.setdefault(C.load_campaign(path).job_name, []).append(path.stem)
    collisions = {job: sorted(names) for job, names in by_job.items() if len(names) > 1}
    assert not collisions, f"campaigns/*.yaml share a job_name: {collisions}"


# --- the a123 arity-BLOCK campaigns ---------------------------------------------------------------
#
# ``campaigns/a123-{cls,jailbreak,refusal}.yaml`` are GENERATED by
# ``dev/tools/generate_a123_slices.py`` (never hand-edited). Tom's 2026-08-04 relaxation put SEVERAL
# functions in one stage — a stage cannot end until its LONGEST node ends and workers may not leave,
# so a 1-function stage idled ~15 of 16 GPUs behind a single long scan. Per-function completion was
# given up for throughput; the two orderings Tom KEPT (arity, then behavior) and total coverage were
# NOT, and nothing else in the tree pins them.
#
# These read the GENERATED FILES, not the generator: ``dev/`` is not on the import path of the
# kill-check scratch tree (``tests/faults/check._materialize_harness`` materializes ``tests/`` +
# ``sweeps/`` + ``campaigns/`` + ``vqc/`` + ``spec/`` + ``.claude/hooks/`` beside a faulted ``cmt/``),
# so a generator-facing test could neither run there nor carry a witness — and the artifact the fleet
# actually drains is the yaml anyway. The expected roster is the set of generated SLICE FILES on
# disk, so no test here restates the function count that ``cmt.trigger_logic``'s enumeration owns
# (D25): "every slice that was generated is scheduled exactly once" is the claim, whatever 39 becomes.

# The three GENERATED behavior campaigns — NOT `a123-downstream{,-pilot}.yaml`, which are the
# hand-authored kind-major campaigns over the same corpus and have no block structure to pin.
A123_BLOCK_CAMPAIGNS = ("a123-cls", "a123-jailbreak", "a123-refusal")
A123_CAMPAIGNS = [p for p in CAMPAIGNS if p.stem in A123_BLOCK_CAMPAIGNS]
SLICES = REPO_ROOT / "sweeps" / "a123_downstream" / "slices"
_SLICE_NAME = re.compile(r"^[a-z_]+_a(\d+)_f(\d+)\.yaml$")


def _coords(spec: str) -> tuple[int, int]:
    """``(arity, function index)`` of an a123 slice spec, from its generated file name."""
    m = _SLICE_NAME.match(Path(spec).name)
    assert m is not None, f"not an a123 slice spec: {spec!r}"
    return int(m.group(1)), int(m.group(2))


def _scheduled(path: Path) -> list[str]:
    return [spec for stage in C.load_campaign(path).stages for spec in stage.specs]


def test_the_three_a123_block_campaigns_are_shipped() -> None:
    """The anti-vacuity arm: the three parametrized checks below are generated FROM this list, so an
    empty one would make them all pass over nothing (C6)."""
    assert {p.stem for p in A123_CAMPAIGNS} == set(A123_BLOCK_CAMPAIGNS)


@pytest.mark.parametrize("path", A123_CAMPAIGNS, ids=[p.stem for p in A123_CAMPAIGNS])
def test_a123_stages_schedule_every_generated_slice_exactly_once(path: Path) -> None:
    """WITNESS: campaign-stage-specs-truncated-to-the-first. Blocking is a THROUGHPUT change, not a
    coverage change: the same slice roster is still run, only regrouped. A slice dropped from the
    stage list is invisible at every other signal — the campaign loads, the fleet is busy, stages
    drain, ``done.json`` files appear — and the function is simply never built."""
    behavior = path.stem.split("-", 1)[1]
    generated = {p.name for p in SLICES.glob(f"{behavior}_a*_f*.yaml")}
    assert generated, f"no generated slices for {behavior} — the roster to compare against is empty"
    scheduled = [Path(spec).name for spec in _scheduled(path)]
    counts = Counter(scheduled)
    assert counts == Counter(generated), (
        f"{path.name}: missing={sorted(generated - counts.keys())} "
        f"unexpected={sorted(counts.keys() - generated)} "
        f"duplicated={sorted(n for n, k in counts.items() if k > 1)}"
    )


@pytest.mark.parametrize("path", A123_CAMPAIGNS, ids=[p.stem for p in A123_CAMPAIGNS])
def test_a123_stage_never_spans_two_arities(path: Path) -> None:
    """WITNESS: campaign-stages-flattened-into-one. Arity is the campaign's independent variable and
    a stage boundary is the only place the run can be stopped or read as a whole: a block spanning
    two arities means arity-3 work is in flight before arity 2 is finished, so an interrupted run
    leaves a corpus that is complete at NO arity. The relaxation Tom authorized was per-FUNCTION
    completion; arity order was explicitly kept."""
    spanning = {
        stage.name: sorted({_coords(spec)[0] for spec in stage.specs})
        for stage in C.load_campaign(path).stages
        if len({_coords(spec)[0] for spec in stage.specs}) > 1
    }
    assert not spanning, f"{path.name}: stage(s) span more than one arity: {spanning}"


@pytest.mark.parametrize("path", A123_CAMPAIGNS, ids=[p.stem for p in A123_CAMPAIGNS])
def test_a123_stages_ascend_by_arity_then_function(path: Path) -> None:
    """WITNESS: campaign-stage-order-reversed. Drain order IS the experiment's schedule — arity
    ascending, function index ascending inside each arity, so the run's tail is the arity-3
    functions and any interruption leaves the LOW arities complete. Order is not asserted anywhere
    else: a reordered stage list runs the same 39 slices and reports the same totals."""
    coords = [_coords(spec) for spec in _scheduled(path)]
    assert coords == sorted(coords), f"{path.name}: stage order is not (arity, function) ascending"
    assert len(set(coords)) == len(coords), f"{path.name}: a (arity, function) coordinate repeats"


# --- fail-loud validation (C3) --------------------------------------------------------------------


_MINIMAL = """\
job_name: cmt-test
pools:
  - name: short
    partition: short
    workers: 2
stages:
  - name: s
    specs: [sweeps/b1_s0.yaml]
"""


def _write(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "c.yaml"
    p.write_text(body, encoding="utf-8")
    return p


def test_minimal_campaign_roundtrips_with_defaults(tmp_path: Path) -> None:
    c = C.load_campaign(_write(tmp_path, _MINIMAL))
    assert c.poll_seconds == 120.0
    (pool,) = c.pools
    assert (pool.qos, pool.walltime, pool.gpus, pool.cpus, pool.mem) == (None, "12:00:00", 1, 4, "62G")
    assert c.cluster == C.ClusterConfig()  # the deployed Turing shape, unstated
    assert c.n_workers == 2
    assert c.stages[0].manual_gate is False
    assert c.retention == retention_home.KEEP_ALL
    assert f"export {retention_home.RETENTION_ENV_VAR}=" not in C.render_worker_sbatch(c, pool)


def test_campaign_adapter_retention_is_validated_and_rendered_runtime_only(tmp_path: Path) -> None:
    configured = _MINIMAL + f"retention: {retention_home.FINAL_EPOCH_ONLY}\n"
    campaign = C.load_campaign(_write(tmp_path, configured))
    assert campaign.retention == retention_home.FINAL_EPOCH_ONLY
    rendered = C.render_worker_sbatch(campaign, campaign.pools[0])
    assert (
        f"export {retention_home.RETENTION_ENV_VAR}={retention_home.FINAL_EPOCH_ONLY}"
        in rendered
    )

    with pytest.raises(ValueError, match="adapter retention"):
        C.load_campaign(_write(tmp_path, _MINIMAL + "retention: forever\n"))


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (lambda t: t.replace("job_name: cmt-test\n", ""), "missing required key"),
        (lambda t: t + "bogus_key: 1\n", "unknown key"),
        (lambda t: t.replace("workers: 2", "workers: 0"), "workers"),
        (lambda t: t.replace("workers: 2", "workers: two"), "workers"),
        (lambda t: t.replace("    partition: short\n", ""), "missing key"),
        (lambda t: t + "poll_seconds: 0\n", "poll_seconds"),
        (lambda t: t.replace("    workers: 2\n", "    workers: 2\n    bogus: 1\n"), "unknown key"),
        (lambda t: t + "cluster: {bogus: 1}\n", "cluster unknown key"),
        (lambda t: t.replace("    workers: 2\n", "    workers: 2\n    gpus: 0\n"), "gpus"),
    ],
    ids=[
        "missing-top-key", "unknown-top-key", "zero-workers", "non-int-workers",
        "missing-pool-key", "zero-poll", "unknown-pool-key", "unknown-cluster-key", "zero-gpus",
    ],
)
def test_config_parse_errors_fail_loud(
    tmp_path: Path, mutation: Callable[[str], str], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        C.load_campaign(_write(tmp_path, mutation(_MINIMAL)))


def test_empty_and_duplicate_pools_fail_loud(tmp_path: Path) -> None:
    head, tail = _MINIMAL.split("pools:")[0], _MINIMAL.split("stages:")[1]
    with pytest.raises(ValueError, match="non-empty"):
        C.load_campaign(_write(tmp_path, head + "pools: []\nstages:" + tail))
    dupe = _MINIMAL.replace(
        "    workers: 2\n", "    workers: 2\n  - name: short\n    partition: long\n    workers: 1\n"
    )
    with pytest.raises(ValueError, match="duplicate pool name"):
        C.load_campaign(_write(tmp_path, dupe))


def test_stage_with_both_specs_and_glob_fails_loud(tmp_path: Path) -> None:
    body = _MINIMAL.replace(
        "    specs: [sweeps/b1_s0.yaml]", "    specs: [sweeps/b1_s0.yaml]\n    glob: 'sweeps/*.yaml'"
    )
    with pytest.raises(ValueError, match="exactly one"):
        C.load_campaign(_write(tmp_path, body))


def test_glob_matching_nothing_fails_loud(tmp_path: Path) -> None:
    body = _MINIMAL.replace("    specs: [sweeps/b1_s0.yaml]", "    glob: 'sweeps/__nope__*.yaml'")
    with pytest.raises(ValueError, match="matched no files"):
        C.load_campaign(_write(tmp_path, body))


def test_nonexistent_spec_fails_loud(tmp_path: Path) -> None:
    body = _MINIMAL.replace("sweeps/b1_s0.yaml", "sweeps/__does_not_exist__.yaml")
    with pytest.raises(ValueError, match="do not exist"):
        C.load_campaign(_write(tmp_path, body))


def test_stage_with_zero_specs_fails_loud() -> None:
    """A stage that would put workers on an empty spec list is a configuration bug, not a no-op —
    the merged home's replacement for fleet's ``--specs`` required-argument check (specs now ride
    the choice-file, so the check moves to the stage)."""
    with pytest.raises(ValueError, match="zero specs"):
        C.Stage(name="s", specs=())


# --- the drain loop, against a scripted backend ---------------------------------------------------


class FakeSlurm:
    """A scripted backend. Every ``sleep`` advances a virtual clock, runs the scenario hook, and —
    after ``complete_after`` sleeps — flips the OLDEST live worker to COMPLETED (the frontier-drained
    signal)."""

    def __init__(
        self,
        existing: tuple[str, ...] = (),
        complete_after: int = 1,
        on_sleep: Callable[[FakeSlurm], None] | None = None,
    ) -> None:
        self.jobs: dict[str, str] = {j: "RUNNING" for j in existing}
        self.submitted: list[tuple[Path, tuple[str, ...]]] = []
        self.cancelled: list[str] = []
        self.cancel_all_calls: list[str] = []
        self.sleeps = 0
        self.complete_after = complete_after
        self.on_sleep = on_sleep
        self._n = 0
        self._since = 0

    def existing_jobs(self, job_name: str) -> list[str]:
        return [j for j, st in self.jobs.items() if st == "RUNNING"]

    def status_lines(self, job_name: str) -> list[str]:
        return [f"{j} {st} short" for j, st in self.jobs.items() if st in {"RUNNING", "PENDING"}]

    def submit(self, sbatch_path: Path, specs: tuple[str, ...]) -> str:
        self._n += 1
        jid = f"job{self._n}"
        self.submitted.append((sbatch_path, specs))
        self.jobs[jid] = "RUNNING"
        return jid

    def state(self, job_id: str) -> str:
        return self.jobs.get(job_id, "UNKNOWN")

    def cancel(self, job_id: str) -> None:
        self.cancelled.append(job_id)
        self.jobs.pop(job_id, None)

    def cancel_all(self, job_name: str) -> None:
        self.cancel_all_calls.append(job_name)

    def sleep(self, seconds: float) -> None:
        self.sleeps += 1
        self._since += 1
        if self.on_sleep is not None:
            self.on_sleep(self)
        if self._since >= self.complete_after:
            running = [j for j, st in self.jobs.items() if st == "RUNNING"]
            if running:  # complete the oldest live worker → this wave's frontier is "drained"
                self.jobs[running[0]] = "COMPLETED"
                self._since = 0


def _campaign(
    tmp_path: Path | None = None,
    pools: tuple[C.PoolConfig, ...] = (C.PoolConfig(name="short", partition="short", workers=3),),
    stages: tuple[C.Stage, ...] = (C.Stage(name="only", specs=("sweeps/b1_s0.yaml",)),),
) -> C.Campaign:
    cluster = C.ClusterConfig(log_dir=str(tmp_path / "logs")) if tmp_path else C.ClusterConfig()
    return C.Campaign(
        name="t", job_name="cmt-t", pools=pools, stages=stages, cluster=cluster, poll_seconds=1,
    )


def _scripts(campaign: C.Campaign) -> dict[str, Path]:
    """Per-pool sbatch paths WITHOUT touching the filesystem (the drain loop only passes them to
    ``submit``); the on-disk emission is covered by ``test_write_worker_sbatches_*``."""
    return {p.name: Path(f"{campaign.job_name}_{p.name}.sbatch") for p in campaign.pools}


def test_drain_fills_to_exactly_n_workers_then_returns_on_completed() -> None:
    """WITNESS: campaign-fleet-size. A clean stage submits EXACTLY the pool target, then returns
    when a worker exits 0, cancelling the rest."""
    camp = _campaign()
    backend = FakeSlurm(complete_after=2)
    C.drain_stage(camp, camp.stages[0], _scripts(camp), backend)
    assert len(backend.submitted) == 3  # exact fleet size — no over/under-submit
    assert all(specs == ("sweeps/b1_s0.yaml",) for _, specs in backend.submitted)
    assert set(backend.cancelled) == {"job1", "job2", "job3"}


def test_top_up_submits_to_target_per_pool() -> None:
    """WITNESS: campaign-fleet-size. From empty, the first pass submits EACH pool to ITS OWN target
    with that pool's generated script — the multi-pool capability the merge brought in (one flat
    worker count can only ever reach the smaller of the two per-QOS GPU ceilings)."""
    camp = _campaign(pools=(
        C.PoolConfig(name="short", partition="short", workers=3),
        C.PoolConfig(name="long", partition="long", workers=2, qos="long"),
    ))
    backend = FakeSlurm(complete_after=2)
    C.drain_stage(camp, camp.stages[0], _scripts(camp), backend)
    short = [s for s in backend.submitted if "short" in str(s[0])]
    long_ = [s for s in backend.submitted if "long" in str(s[0])]
    assert (len(short), len(long_)) == (3, 2)


def test_adopt_on_restart_converges_without_double_submit() -> None:
    """WITNESS: campaign-adopt-undercounts-pool. A restart with the fleet already at target (3+2
    live jobs) adopts them into the pools and submits NOTHING — the reason a controller can be
    killed and relaunched against a live fleet without stealing a GPU from it."""
    camp = _campaign(pools=(
        C.PoolConfig(name="short", partition="short", workers=3),
        C.PoolConfig(name="long", partition="long", workers=2, qos="long"),
    ))
    backend = FakeSlurm(existing=("1", "2", "3", "4", "5"), complete_after=1)
    C.drain_stage(camp, camp.stages[0], _scripts(camp), backend)
    assert backend.submitted == []  # adopted, not re-submitted


def test_adopt_on_restart_preserves_the_workers_actual_partitions() -> None:
    """A cutover restart may see replacement IDs interleaved with old IDs. Pool assignment reads
    squeue's partition rather than assuming submission/id order still means short then long."""
    camp = _campaign(pools=(
        C.PoolConfig(name="short", partition="short", workers=2),
        C.PoolConfig(name="long", partition="long", workers=2),
    ))

    class Interleaved(FakeSlurm):
        def status_lines(self, job_name: str) -> list[str]:
            return ["long-old RUNNING long", "short-new RUNNING short"]

    tracked = C.adopt_running(camp, Interleaved(existing=("long-old", "short-new")))
    assert tracked == {"short": ["short-new"], "long": ["long-old"]}


def test_adopt_partial_fleet_tops_up_only_the_gap() -> None:
    """WITNESS: campaign-adopt-undercounts-pool. 4 live jobs against targets 3+2 adopt as short=3,
    long=1 — the top-up submits exactly ONE worker, into the long pool."""
    camp = _campaign(pools=(
        C.PoolConfig(name="short", partition="short", workers=3),
        C.PoolConfig(name="long", partition="long", workers=2, qos="long"),
    ))
    backend = FakeSlurm(existing=("1", "2", "3", "4"), complete_after=1)
    C.drain_stage(camp, camp.stages[0], _scripts(camp), backend)
    assert len(backend.submitted) == 1
    assert "long" in str(backend.submitted[0][0])


def test_adopt_overflow_parks_on_the_last_pool() -> None:
    """More live jobs than the summed targets: the overflow rides the LAST pool so no pool is
    topped past target and the extras age out on their own — never cancelled to force the shape."""
    camp = _campaign(pools=(
        C.PoolConfig(name="short", partition="short", workers=1),
        C.PoolConfig(name="long", partition="long", workers=1),
    ))
    backend = FakeSlurm(existing=("1", "2", "3", "4"), complete_after=1)
    tracked = C.adopt_running(camp, backend)
    assert tracked == {"short": ["1"], "long": ["2", "3", "4"]}


def test_completed_cancels_all_and_exits_zero() -> None:
    """WITNESS: campaign-drain-does-not-cancel-fleet. One COMPLETED worker (frontier drained)
    cancels every tracked job, so the stage does not leave orphans holding GPUs."""
    camp = _campaign(pools=(C.PoolConfig(name="short", partition="short", workers=3),))
    backend = FakeSlurm(complete_after=1)
    C.drain_stage(camp, camp.stages[0], _scripts(camp), backend)
    assert [j for j, st in backend.jobs.items() if st == "RUNNING"] == []
    assert len(backend.cancelled) >= 3


def test_timed_out_worker_is_resubmitted() -> None:
    """WITNESS: campaign-dead-state-not-dropped. A worker that hits the SLURM TimeLimit (non-zero
    exit) is dropped from tracking and the pool refills — this is what lets a stage span days."""
    camp = _campaign(pools=(C.PoolConfig(name="short", partition="short", workers=2),))

    def _kill_job2(fake: FakeSlurm) -> None:
        if fake.sleeps == 1 and fake.jobs.get("job2") == "RUNNING":
            fake.jobs["job2"] = "TIMEOUT"

    backend = FakeSlurm(complete_after=3, on_sleep=_kill_job2)
    C.drain_stage(camp, camp.stages[0], _scripts(camp), backend)
    assert len(backend.submitted) == 3  # 2 initial + 1 refill after the timeout
    assert "job2" not in backend.cancelled  # the dead job is dropped, not cancelled


def test_transient_unknown_state_does_not_trigger_a_submit_storm() -> None:
    """A slurmdbd hiccup makes sacct return UNKNOWN for EVERY job at once. UNKNOWN must be treated
    as live (not death) — otherwise the whole fleet is dropped and resubmitted each poll, a runaway
    fleet-doubling storm. This is the DENY-list (DEAD_STATES) semantics the merge deliberately kept
    over the predecessor's allow-list of live states."""
    camp = _campaign()

    class FlakySlurm(FakeSlurm):
        def state(self, job_id: str) -> str:
            if self.sleeps in (1, 2):  # accounting-DB blackout for two polls
                return "UNKNOWN"
            return super().state(job_id)

    backend = FlakySlurm(complete_after=4)
    C.drain_stage(camp, camp.stages[0], _scripts(camp), backend)
    assert len(backend.submitted) == 3  # exactly the initial fleet — no resubmit during the outage


def test_sacct_lag_counts_as_live_not_dropped() -> None:
    """A job sacct has no record of YET (fresh-submission accounting lag → an empty state string)
    stays tracked; dropping it would double-submit. Falls out of the same deny-list."""
    camp = _campaign(pools=(C.PoolConfig(name="short", partition="short", workers=1),))

    class LaggingSlurm(FakeSlurm):
        lagged = False

        def state(self, job_id: str) -> str:
            if not self.lagged:
                self.lagged = True
                return ""  # accounting has not seen the fresh job yet
            return super().state(job_id)

    backend = LaggingSlurm(complete_after=2)
    C.drain_stage(camp, camp.stages[0], _scripts(camp), backend)
    assert len(backend.submitted) == 1  # the lagged job was NOT dropped + replaced


def test_a_node_fail_execution_pending_requeue_remains_one_live_worker() -> None:
    """WITNESS: campaign-live-requeue-treated-as-death. A terminal sacct execution row cannot
    condemn the same job ID while squeue says Slurm is requeueing it."""
    camp = _campaign(pools=(C.PoolConfig(name="short", partition="short", workers=1),))

    class Requeued(FakeSlurm):
        def state(self, job_id: str) -> str:
            if self.jobs.get(job_id) == "RUNNING":
                return "NODE_FAIL"
            return super().state(job_id)

        def submit(self, sbatch_path: Path, specs: tuple[str, ...]) -> str:
            raise AssertionError("live requeued job was dropped and replaced")

    backend = Requeued(existing=("requeued",), complete_after=2)
    C.drain_stage(camp, camp.stages[0], _scripts(camp), backend)
    assert backend.submitted == []


# --- reading a DECORATED sacct state (the 2026-08-16 zero-worker fleet) --------------------------
#
# The deny-list above defaults an UNRECOGNIZED reading to live, which is the safe direction for a
# state this repo has never heard of — and exactly the wrong one for a state it knows perfectly well
# wearing one of sacct's decorations. Four scancel'd `cmt-det4` workers read `CANCELLED+`, missed
# DEAD_STATES by one character, and were carried as live through 3+ polls with the fleet at ZERO.
# These four tests are the two halves of the repair: a decorated DEAD state must be recognized, and
# recognizing it must never cost a LIVE or UNKNOWN state its life.


class ScancelledFleet(FakeSlurm):
    """Every ADOPTED worker was scancel'd: the fake's own bookkeeping records it as gone, while
    ``state`` hands the controller the decorated token sacct actually returns for it.

    ``sleep`` is BOUNDED so an un-normalized reading fails loud and fast instead of hanging — a
    controller that never drops its dead workers never submits either, so nothing is left alive to
    reach COMPLETED and the poll loop spins forever. That spin is not an artifact of the fake: it is
    what the live fleet did all night."""

    def __init__(self, *, reads_as: str, adopted: tuple[str, ...], complete_after: int = 2) -> None:
        super().__init__(existing=adopted, complete_after=complete_after)
        self.reads_as = reads_as
        self.adopted = adopted
        self.status_reads = 0

    def state(self, job_id: str) -> str:
        if job_id in self.adopted:
            self.jobs[job_id] = "CANCELLED"   # the fake's own view: this worker is GONE
            return self.reads_as              # ...and what sacct hands the controller for it
        return super().state(job_id)

    def status_lines(self, job_name: str) -> list[str]:
        # Restart adoption sees the IDs once; by reconciliation scancel has removed them from squeue.
        self.status_reads += 1
        if self.status_reads == 1:
            return [f"{job_id} RUNNING short" for job_id in self.adopted]
        return [
            f"{job_id} {state} short"
            for job_id, state in self.jobs.items()
            if job_id not in self.adopted and state in {"RUNNING", "PENDING"}
        ]

    def sleep(self, seconds: float) -> None:
        assert self.sleeps < 6, (
            f"the drain loop never dropped the scancel'd workers: {self.reads_as!r} was read as "
            f"LIVE, so the pool never refilled and the fleet is parked at zero"
        )
        super().sleep(seconds)


def test_scancelled_workers_read_as_cancelled_plus_are_dropped_and_the_pool_refills() -> None:
    """WITNESS: campaign-cancelled-plus-read-as-live. The live defect, reproduced at its own scale:
    a 4-worker pool whose four adopted workers were all scancel'd, every one of them reading
    ``CANCELLED+`` — sacct's default column output truncates State to 10 characters and marks the
    cut with ``+``, so ``CANCELLED by <uid>`` arrives one character wide of the deny-list.

    Dropped and refilled 4-for-4 on the NEXT pass is the whole claim, and the drop event must name
    the BARE state: an operator reading the controller log needs the word the deny-list matched."""
    camp = _campaign(pools=(C.PoolConfig(name="long", partition="long", workers=4),))
    backend = ScancelledFleet(reads_as="CANCELLED+", adopted=("1", "2", "3", "4"))
    events: list[str] = []
    C.drain_stage(camp, camp.stages[0], _scripts(camp), backend, events.append)
    assert len(backend.submitted) == 4          # the fleet came back to target, not to zero
    drops = [e for e in events if "dropped, will top up" in e]
    assert len(drops) == 4
    assert all("ended CANCELLED —" in e for e in drops)  # the bare token, not sacct's decoration


def test_the_untruncated_by_uid_reading_is_dropped_too() -> None:
    """WITNESS: campaign-cancelled-plus-read-as-live. The SAME event in its other spelling: with
    ``--parsable2`` the field is not width-limited, so the identical scancel reads
    ``CANCELLED by 1234567`` — sacct appends the requesting uid to a job whose end a user asked
    for. One decoration is stripped by the whitespace split and one by the ``+`` strip; a reading
    that handles either alone still parks a fleet, so both are asserted at the drain seam."""
    camp = _campaign(pools=(C.PoolConfig(name="long", partition="long", workers=2),))
    backend = ScancelledFleet(reads_as="CANCELLED by 1234567", adopted=("1", "2"))
    C.drain_stage(camp, camp.stages[0], _scripts(camp), backend)
    assert len(backend.submitted) == 2


def test_sacct_decorations_read_as_the_bare_state() -> None:
    """WITNESS: campaign-cancelled-plus-read-as-live. The reading itself, at the unit: every form
    sacct can hand back for one scancel'd job collapses onto the token the deny-list carries."""
    for decorated in (
        "CANCELLED+",                # column output, truncated at width 10
        "CANCELLED by 1234567",      # parsable output, the requesting uid appended
        "CANCELLED by 1234567\n",    # a line still carrying its newline
        "  CANCELLED+  ",            # padded by the column formatter
    ):
        assert C.normalize_slurm_state(decorated) == "CANCELLED"
        assert C.normalize_slurm_state(decorated) in C.DEAD_STATES
    # the undecorated readings are unchanged — this is a normalization, not a re-mapping
    assert C.normalize_slurm_state("COMPLETED") == "COMPLETED"
    assert C.normalize_slurm_state("TIMEOUT") == "TIMEOUT"
    # ...and "accounting has no record of this job yet" is still its own reading, still not dead
    for empty in ("", "   ", "\n"):
        assert C.normalize_slurm_state(empty) == "UNKNOWN"
    assert "UNKNOWN" not in C.DEAD_STATES


def test_normalization_never_turns_a_live_or_unknown_token_into_a_dead_one() -> None:
    """WITNESS: campaign-normalizer-too-eager. The half that bounds the fix. Normalization feeds a
    DENY-list, so shortening a token is the DANGEROUS direction: a rule that maps a reading onto a
    dead state by prefix (the tempting way to "restore" a truncated one) can condemn a live state,
    or a state this repo has never heard of, and drop a healthy fleet — the exact failure the
    deny-list was chosen over an allow-list to prevent.

    The last two rows record a DELIBERATE limit rather than an oversight: ``OUT_OF_MEMORY`` is 13
    characters and truncates to ``OUT_OF_ME+``, which no rule can restore exactly, so it stays
    unrecognized and therefore LIVE. That is why the repair also asks sacct not to truncate
    (``RealSlurm.state``'s ``--parsable2``): the truncation is fixed at the source, never guessed
    at here."""
    for live in (
        "RUNNING", "PENDING", "COMPLETING", "CONFIGURING", "SUSPENDED", "REQUEUED", "RESIZING",
        "SIGNALING", "STAGE_OUT", "COMPLETED", "UNKNOWN",
    ):
        assert C.normalize_slurm_state(live) not in C.DEAD_STATES, live
    for unheard_of in (
        # not states today — the deny-list exists precisely so a SLURM release that adds one is
        # treated as live rather than dropped and resubmitted every poll
        "FAILED_TO_LAUNCH_RETRYING", "PREEMPTED_PENDING_REQUEUE", "CANCELLED_HOLD",
        "TIMEOUT_PENDING",
        # a token truncated MID-NAME: unrecoverable here by construction, so it stays live
        "OUT_OF_ME", "OUT_OF_ME+",
    ):
        assert C.normalize_slurm_state(unheard_of) not in C.DEAD_STATES, unheard_of


def _scripted_sacct(
    stdout: str, seen: list[list[str]]
) -> Callable[..., "subprocess.CompletedProcess[str]"]:
    """A ``subprocess.run`` stand-in that records the argv it was handed and returns ``stdout``."""

    def run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    return run


def test_real_state_asks_sacct_not_to_truncate_and_normalizes_what_comes_back(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """WITNESS: campaign-cancelled-plus-read-as-live. The production reading, driven through the
    REAL backend. ``--parsable2`` is the half the normalizer cannot do: sacct's default output is
    columnar and cuts State at 10 characters, so ``OUT_OF_MEMORY`` — a deny-listed state — would
    arrive as ``OUT_OF_ME+`` and read as live. Parsable output is not width-limited, so the token
    arrives whole; the normalizer then strips the ``by <uid>`` tail, and its ``+`` strip remains the
    second line of defense for a reading taken any other way."""
    backend = C.RealSlurm(C.ClusterConfig())
    seen: list[list[str]] = []
    monkeypatch.setattr(C.subprocess, "run", _scripted_sacct("CANCELLED by 1234567\n", seen))
    assert backend.state("12345") == "CANCELLED"
    argv = seen[0]
    assert argv[0] == "sacct" and "--parsable2" in argv   # never the width-truncated column form
    assert "-X" in argv and "-n" in argv                  # allocations only, no header to parse
    assert argv[argv.index("-o") + 1] == "State"

    # the columnar reading the deployed controller actually got, and the state that reading hides
    for stdout, expected in (
        ("CANCELLED+\n", "CANCELLED"),
        ("OUT_OF_MEMORY\n", "OUT_OF_MEMORY"),
        ("TIMEOUT\n", "TIMEOUT"),
        ("COMPLETED\n", "COMPLETED"),
    ):
        monkeypatch.setattr(C.subprocess, "run", _scripted_sacct(stdout, seen))
        assert backend.state("12345") == expected
    # sacct returning NOTHING (accounting lag / a blackout) is UNKNOWN, and UNKNOWN is live
    monkeypatch.setattr(C.subprocess, "run", _scripted_sacct("", seen))
    assert backend.state("12345") == "UNKNOWN"


# --- the DenyOnLimit retry (ledger `campaign-controller-dies-on-a-denyonlimit-rejection`) ---------

# The REAL stderr Turing's SLURM 24.11 returns for a DenyOnLimit rejection, wrapped exactly as
# `RealSlurm._run` wraps it. Verbatim from `slurm_strerror(ESLURM_ACCOUNTING_POLICY)` (confirmed by
# `strings libslurm.so.43` on the deployed cluster — it is the only accounting-policy literal there).
_LIMIT_STDERR = (
    "sbatch: error: Batch job submission failed: Job violates accounting/QOS policy "
    "(job submit limit, user's size and/or time limits)"
)
# A submission SLURM refused because the submission is WRONG. Nothing about waiting fixes it.
_BAD_PARTITION_STDERR = "sbatch: error: Batch job submission failed: Invalid partition name specified"


class RejectingSlurm(FakeSlurm):
    """Rejects the first ``reject_n`` submits with the real DenyOnLimit stderr, then behaves."""

    def __init__(
        self, *, reject_n: int, existing: tuple[str, ...] = (), complete_after: int = 1
    ) -> None:
        super().__init__(existing=existing, complete_after=complete_after)
        self.reject_n = reject_n
        self.rejections = 0
        self.slept: list[float] = []

    def submit(self, sbatch_path: Path, specs: tuple[str, ...]) -> str:
        if self.rejections < self.reject_n:
            self.rejections += 1
            raise C.SubmitLimitRejected(f"sbatch failed (rc=1): {_LIMIT_STDERR}")
        return super().submit(sbatch_path, specs)

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        super().sleep(seconds)


def test_a_limit_rejection_backs_off_and_retries_instead_of_killing_the_controller() -> None:
    """WITNESS: campaign-limit-rejection-kills-controller. Every Turing QOS carries ``DenyOnLimit``,
    so a top-up past the per-partition GPU cap is REJECTED rather than queued — and that rejection
    used to raise straight out of ``drain_stage``, turning a momentarily-full cluster into a dead
    campaign. A full cap is a WAIT condition: the controller backs off, retries, and eventually
    drains the stage, and it says so in the log with the pool name."""
    camp = _campaign(pools=(C.PoolConfig(name="short", partition="short", workers=1),))
    backend = RejectingSlurm(reject_n=6, complete_after=3)
    events: list[str] = []
    C.drain_stage(camp, camp.stages[0], _scripts(camp), backend, events.append)
    # the schedule ESCALATES and then CAPS — it never gives up, and it never busy-spins
    assert backend.slept[:6] == [60.0, 120.0, 240.0, 480.0, 600.0, 600.0]
    assert backend.slept[6] == camp.poll_seconds  # a clean pass returns to the normal cadence
    assert len(backend.submitted) == 1  # the worker the 7th attempt finally placed
    rejection_events = [e for e in events if "REJECTED" in e]
    assert len(rejection_events) == 6
    assert "pool short" in rejection_events[0]           # loud, and names the pool
    assert "WAIT condition, not an error" in rejection_events[0]
    assert "accounting/QOS policy" in rejection_events[0]  # sbatch's own words are carried through


def test_a_rejected_pool_does_not_block_a_pool_with_headroom() -> None:
    """The caps are PER-PARTITION, so a full ``short`` says nothing about ``long``: a rejection
    stops the top-up for that pool only. The alternative (abandon the whole pass) would leave a
    campaign's second partition idle for as long as its first one is capped."""
    camp = _campaign(pools=(
        C.PoolConfig(name="short", partition="short", workers=2),
        C.PoolConfig(name="long", partition="long", workers=2, qos="long"),
    ))

    class ShortIsFull(FakeSlurm):
        def submit(self, sbatch_path: Path, specs: tuple[str, ...]) -> str:
            if "short" in str(sbatch_path):
                raise C.SubmitLimitRejected(f"sbatch failed (rc=1): {_LIMIT_STDERR}")
            return super().submit(sbatch_path, specs)

    backend = ShortIsFull(complete_after=2)
    C.drain_stage(camp, camp.stages[0], _scripts(camp), backend)
    assert len(backend.submitted) == 2
    assert all("long" in str(path) for path, _ in backend.submitted)


def test_the_wait_loop_still_reconciles_so_a_drain_is_not_missed() -> None:
    """The backoff returns to the TOP of the poll loop rather than spinning inside the top-up. A
    fleet parked on a full cap is therefore still reconciled every pass, so a worker that exits 0
    while we wait still drains the stage — an inner retry loop would keep asking a full cluster for
    a worker it no longer needs, forever.

    The scenario: adopt a live UNDER-TARGET fleet, refuse every top-up, and let one adopted worker
    exit 0 mid-wait. Returning at all is the assertion — the planted inner-loop shape hangs."""
    camp = _campaign(pools=(C.PoolConfig(name="short", partition="short", workers=3),))
    always = RejectingSlurm(reject_n=10_000, existing=("1", "2"), complete_after=2)
    C.drain_stage(camp, camp.stages[0], _scripts(camp), always)  # returns ⇒ the drain was seen
    assert always.submitted == []                       # every top-up was refused
    assert always.slept[:2] == [60.0, 120.0]            # and it was waiting, not spinning


def test_a_non_limit_sbatch_failure_still_kills_the_drain_loop() -> None:
    """WITNESS: campaign-retry-catches-every-submit-failure. The retry must cover EXACTLY the
    failure that clears on its own. A malformed submission never clears, so swallowing it would
    convert a typo into a silent all-night no-op — strictly worse than the crash this fix removes.

    One adopted worker completes on the second poll, so the widened-``except`` shape this witnesses
    FAILS (drains and returns without raising) rather than hanging on its own retry loop."""
    camp = _campaign(pools=(C.PoolConfig(name="short", partition="short", workers=2),))

    class BadSubmission(FakeSlurm):
        def submit(self, sbatch_path: Path, specs: tuple[str, ...]) -> str:
            raise RuntimeError(f"sbatch failed (rc=1): {_BAD_PARTITION_STDERR}")

    backend = BadSubmission(existing=("1",), complete_after=2)
    with pytest.raises(RuntimeError, match="Invalid partition name") as exc:
        C.drain_stage(camp, camp.stages[0], _scripts(camp), backend)
    assert not isinstance(exc.value, C.SubmitLimitRejected)
    assert backend.sleeps == 0  # it died on the FIRST attempt — no back-off was entered


def _scripted_sbatch(
    stderr: str, *, returncode: int = 1, stdout: str = ""
) -> Callable[..., "subprocess.CompletedProcess[str]"]:
    def run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, returncode, stdout=stdout, stderr=stderr)

    return run


def test_real_submit_classifies_the_limit_rejection_and_only_that(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """WITNESS: campaign-submit-retry-swallows-real-sbatch-errors. The classification seam, driven
    through the REAL backend against sbatch's actual stderr: the deployed DenyOnLimit sentence
    becomes the waitable type, a genuinely bad submission stays the fatal one, and a good submission
    still returns its job id (``check=True`` is untouched — only the one failure is re-typed)."""
    backend = C.RealSlurm(C.ClusterConfig())
    monkeypatch.setattr(C.subprocess, "run", _scripted_sbatch(_LIMIT_STDERR))
    with pytest.raises(C.SubmitLimitRejected, match="accounting/QOS policy"):
        backend.submit(Path("w.sbatch"), ("sweeps/b1_s0.yaml",))

    monkeypatch.setattr(C.subprocess, "run", _scripted_sbatch(_BAD_PARTITION_STDERR))
    with pytest.raises(RuntimeError, match="Invalid partition name") as exc:
        backend.submit(Path("w.sbatch"), ("sweeps/b1_s0.yaml",))
    assert not isinstance(exc.value, C.SubmitLimitRejected)

    monkeypatch.setattr(C.subprocess, "run", _scripted_sbatch("", returncode=0, stdout="12345\n"))
    assert backend.submit(Path("w.sbatch"), ("sweeps/b1_s0.yaml",)) == "12345"


def test_limit_rejection_signature_spans_both_reporting_styles() -> None:
    """WITNESS: campaign-submit-retry-swallows-real-sbatch-errors. SLURM reports a full cap two
    ways: the generic ``ESLURM_ACCOUNTING_POLICY`` sentence sbatch prints on the deployed cluster,
    and the named limit REASON (``QOSMaxGRESPerUser`` and friends) that a differently-configured
    cluster or a later release can surface instead. Both are the same wait condition. Every OTHER
    submission failure must stay outside the signature — that is the half a too-broad match loses,
    and a too-broad match reads as working right up until a typo runs all night doing nothing."""
    assert C.is_limit_rejection(_LIMIT_STDERR)
    assert C.is_limit_rejection("sbatch: error: QOSMaxGRESPerUser")
    assert C.is_limit_rejection("sbatch: error: AssocMaxSubmitJobLimit")
    assert C.is_limit_rejection("sbatch: error: QOSMaxJobsPerUserLimit")
    for fatal in (
        _BAD_PARTITION_STDERR,
        "sbatch: error: Batch job submission failed: Requested node configuration is not available",
        "sbatch: error: Unable to open file /home/x/cmt-det3_short.sbatch",
        "sbatch: error: Invalid generic resource (gres) specification",
        "sbatch: error: Batch job submission failed: Invalid account or account/partition "
        "combination specified",
    ):
        assert not C.is_limit_rejection(fatal), fatal


def test_run_campaign_sequences_all_stages(tmp_path: Path) -> None:
    camp = _campaign(
        tmp_path,
        pools=(C.PoolConfig(name="short", partition="short", workers=1),),
        stages=(
            C.Stage(name="s1", specs=("sweeps/b1_s0.yaml",)),
            C.Stage(name="s2", specs=("sweeps/b1_s1.yaml",)),
        ),
    )
    backend = FakeSlurm(complete_after=1)
    C.run_campaign(camp, _scripts(camp), backend)
    submitted_specs = {specs for _, specs in backend.submitted}
    assert ("sweeps/b1_s0.yaml",) in submitted_specs
    assert ("sweeps/b1_s1.yaml",) in submitted_specs


def test_manual_gate_refuses_the_stage_until_explicitly_armed(tmp_path: Path) -> None:
    """The expensive second tranche cannot start from a prose warning or an automatic boundary.

    An ordinary run drains stage 1 and exits at the closed gate. The operator's explicit stage number
    is the only runtime authorization that can submit stage 2; it does not require editing the reviewed
    campaign file after reading the pilot."""
    parsed = C.load_campaign(
        _write(
            tmp_path,
            _MINIMAL.replace(
                "    specs: [sweeps/b1_s0.yaml]",
                "    specs: [sweeps/b1_s0.yaml]\n    manual_gate: true",
            ),
        )
    )
    assert parsed.stages[0].manual_gate is True

    camp = _campaign(
        tmp_path,
        pools=(C.PoolConfig(name="short", partition="short", workers=1),),
        stages=(
            C.Stage(name="pilot", specs=("sweeps/b1_s0.yaml",)),
            C.Stage(name="expensive", specs=("sweeps/b1_s1.yaml",), manual_gate=True),
        ),
    )
    unarmed = FakeSlurm(complete_after=1)
    C.run_campaign(camp, _scripts(camp), unarmed)
    assert {specs for _, specs in unarmed.submitted} == {("sweeps/b1_s0.yaml",)}
    log = C.controller_log_path(camp).read_text(encoding="utf-8")
    assert "MANUAL GATE CLOSED" in log and "campaign t COMPLETE" not in log

    armed = FakeSlurm(complete_after=1)
    C.run_campaign(camp, _scripts(camp), armed, armed_stages=frozenset({2}))
    assert {specs for _, specs in armed.submitted} == {
        ("sweeps/b1_s0.yaml",),
        ("sweeps/b1_s1.yaml",),
    }


# --- the durable controller log (ledger `fleet-controller-no-durable-log`) -------------------------


def test_controller_log_is_written_on_the_plain_in_process_launch_path(tmp_path: Path) -> None:
    """WITNESS: campaign-controller-log-not-written. The predecessor opened the controller log ONLY
    in the CLI's detach branch, so the documented durable deployment (``systemd-run --user …
    --foreground``) — which is exactly this in-process call — left the file untouched and STALE
    from an older detached run. Here the loop itself opens it, so every launch path lands the same
    event stream in one ``tail``-able file."""
    camp = _campaign(tmp_path, pools=(C.PoolConfig(name="short", partition="short", workers=2),))
    C.run_campaign(camp, _scripts(camp), FakeSlurm(complete_after=1))
    log_path = C.controller_log_path(camp)
    assert log_path == tmp_path / "logs" / "cmt-t-controller.log"
    text = log_path.read_text(encoding="utf-8")
    assert "controller start" in text
    assert "submitted worker" in text          # per-submit event (the old drain loop printed none)
    assert "DRAINED" in text                   # the stage-drain event
    assert "COMPLETE" in text                  # the campaign-end event


def test_controller_log_appends_across_runs_and_records_drops(tmp_path: Path) -> None:
    """The log APPENDS (a relaunched controller never truncates the forensic record of the one it
    replaced) and carries the per-drop event, so "why did the fleet shrink" is answerable offline."""
    camp = _campaign(tmp_path, pools=(C.PoolConfig(name="short", partition="short", workers=2),))

    def _kill_job2(fake: FakeSlurm) -> None:
        if fake.sleeps == 1 and fake.jobs.get("job2") == "RUNNING":
            fake.jobs["job2"] = "TIMEOUT"

    C.run_campaign(camp, _scripts(camp), FakeSlurm(complete_after=3, on_sleep=_kill_job2))
    first = C.controller_log_path(camp).read_text(encoding="utf-8")
    assert "ended TIMEOUT — dropped, will top up" in first
    C.run_campaign(camp, _scripts(camp), FakeSlurm(complete_after=1))
    second = C.controller_log_path(camp).read_text(encoding="utf-8")
    assert second.startswith(first)  # appended, never truncated
    assert second.count("controller start") == 2


# --- generated worker sbatch ------------------------------------------------------------------------


def _cluster(tmp_path: Path) -> C.ClusterConfig:
    return C.ClusterConfig(
        repo="/home/user/repo",
        cmt_output="/home/user/cmt-output",
        slurm_bin="/opt/slurm/bin",
        git_bin="/opt/spack/git/bin",
        log_dir=str(tmp_path / "logs"),
        activation="source ~/miniconda3/etc/profile.d/conda.sh",
    )


def _two_pool_campaign(tmp_path: Path) -> C.Campaign:
    return C.Campaign(
        name="t", job_name="cmt-fleet-test",
        pools=(
            C.PoolConfig(name="short", partition="short", workers=3),
            C.PoolConfig(name="long", partition="long", workers=2, qos="long"),
        ),
        stages=(C.Stage(name="only", specs=("sweeps/b1_s0.yaml",)),),
        cluster=_cluster(tmp_path),
    )


def test_sbatch_carries_the_proven_env_lines(tmp_path: Path) -> None:
    """WITNESS: campaign-worker-not-offline. Each of these env lines fixed a real production wedge;
    they are asserted here because the ONE template is now the only place they exist."""
    camp = _two_pool_campaign(tmp_path)
    text = C.render_worker_sbatch(camp, camp.pools[0])
    # The stdout-wedge fix (wandb console_capture + tqdm) — env-only, hash-invisible. Since the
    # one-upload-path ruling (2026-09-15) the cure is total: a worker carries NO wandb line, no
    # signal-forwarding trap and no exit epilogue; the record is uploaded from the artifact tree
    # by the login-node instrument, and the trainer's own integration is pinned off in train.py.
    assert "WANDB" not in text
    assert "cmt.sweep.wandb" not in text
    assert not re.search(r"^\s*export WANDB_", text, re.MULTILINE)
    assert "#SBATCH --signal" not in text
    assert not re.search(r"^\s*trap ", text, re.MULTILINE)
    assert '"${CMT_PY_MAIN:-python}" sweep.py $SPECS\nrc=$?' in text
    assert "export TRANSFORMERS_VERBOSITY=error" in text
    assert "export HF_HUB_DISABLE_PROGRESS_BARS=1" in text
    # …but NEVER a global TQDM_DISABLE (it breaks vLLM's throughput math — ZeroDivisionError).
    assert not re.search(r"^\s*export TQDM_DISABLE", text, re.MULTILINE)
    # The HTTP-429 fix: N co-located workers each sending a cache-hit metadata HEAD to HF get 429
    # and fail the node. Offline => pure cache reads. (Absent from the pre-merge campaign template.)
    assert "export HF_HUB_OFFLINE=1" in text
    assert "export TRANSFORMERS_OFFLINE=1" in text
    # CephFS inode-quota bomb avoidance: vLLM torch.compile cache diverted to node-local /tmp.
    assert "export VLLM_CACHE_ROOT=/tmp/vllm_${USER}_${SLURM_JOB_ID:-0}" in text
    # git on PATH for compute nodes (real git_sha in provenance.json) — now cluster CONFIG.
    assert 'export PATH="/opt/spack/git/bin:$PATH"' in text
    assert "export CMT_OUTPUT=${CMT_OUTPUT:-/home/user/cmt-output}" in text
    assert "export PYTHONUNBUFFERED=1" in text
    assert "set -uo pipefail" in text
    assert "REPO=${CMT_REPO:-/home/user/repo}" in text
    assert "source ~/miniconda3/etc/profile.d/conda.sh" in text
    assert "source activate.sh" in text
    assert "sweep.py $SPECS" in text


def test_sbatch_headers_and_qos(tmp_path: Path) -> None:
    """WITNESS: campaign-qos-header-dropped, campaign-worker-output-not-in-log-dir. The qos line is
    per-pool and PRESENT only when the pool declares one; worker stdout lands in the configured log
    dir (the pre-merge template wrote it cwd-relative, i.e. wherever sbatch happened to be run)."""
    camp = _two_pool_campaign(tmp_path)
    short = C.render_worker_sbatch(camp, camp.pools[0])   # no qos
    long_ = C.render_worker_sbatch(camp, camp.pools[1])   # qos=long
    for text in (short, long_):
        assert "#SBATCH --job-name=cmt-fleet-test" in text
        assert "#SBATCH --gres=gpu:1" in text
        assert "#SBATCH --time=12:00:00" in text
        assert "#SBATCH --cpus-per-task=4" in text
        assert "#SBATCH --mem=62G" in text
        assert f"#SBATCH --output={camp.cluster.log_dir}/cmt-fleet-test-%j.out" in text
    assert "#SBATCH --partition=short" in short and "--qos" not in short
    assert "#SBATCH --partition=long" in long_ and "#SBATCH --qos=long" in long_
    # no blank line inside the directive block (SLURM stops scanning #SBATCH at the first one)
    assert "\n\n#SBATCH" not in short


def test_gpus_and_worker_env_knobs_render(tmp_path: Path) -> None:
    """Campaign's own two knobs survive the merge: a multi-GPU pool and extra exported env."""
    camp = C.Campaign(
        name="t", job_name="cmt-t",
        pools=(C.PoolConfig(name="big", partition="short", workers=1, gpus=2),),
        stages=(C.Stage(name="only", specs=("sweeps/b1_s0.yaml",)),),
        cluster=_cluster(tmp_path),
        worker_env={"CMT_FOO": "bar"},
    )
    text = C.render_worker_sbatch(camp, camp.pools[0])
    assert "#SBATCH --gres=gpu:2" in text
    assert "export CMT_FOO=bar" in text


# --- per-pool goal-KIND exclusion (Tom's 2026-08-15 detection-only-GPU directive) ---------------


def test_pool_exclude_kinds_renders_the_worker_env_var(tmp_path: Path) -> None:
    """WITNESS: campaign-pool-exclusion-not-rendered. The whole directive ("a subset of the GPUs
    never work on training") reduces to this one line reaching the generated sbatch — a pool that
    carries ``exclude_kinds`` must export ``CMT_EXCLUDE_GOAL_KINDS``, and a pool that does not must
    export nothing, so every pre-directive pool renders a byte-identical worker.

    Per POOL, not per campaign: the two pools below are the shape the directive asks for."""
    camp = C.Campaign(
        name="t", job_name="cmt-t",
        pools=(
            C.PoolConfig(name="train", partition="short", workers=1),
            C.PoolConfig(
                name="detect", partition="long", workers=1, exclude_kinds=("experiment",),
            ),
        ),
        stages=(C.Stage(name="only", specs=("sweeps/b1_s0.yaml",)),),
        cluster=_cluster(tmp_path),
    )
    train, detect = (C.render_worker_sbatch(camp, p) for p in camp.pools)
    assert 'export CMT_EXCLUDE_GOAL_KINDS="experiment"' in detect
    # `export ...` — the template's own WHY-comment names the variable in both scripts, and the
    # comment is exactly the thing that must survive into the generated file (it explains the line a
    # log-dir reader is looking at). What must NOT be there is the assignment.
    assert "export CMT_EXCLUDE_GOAL_KINDS" not in train
    # the exclusion is env-only: the worker command line is the ONE shared body, unchanged
    command = '"${CMT_PY_MAIN:-python}" sweep.py $SPECS'
    assert command in train and command in detect


def test_pool_exclude_kinds_rejects_an_unknown_kind_name_at_parse_time(tmp_path: Path) -> None:
    """C3, and the reason this validation is worth its weight: a typo'd exclusion excludes NOTHING,
    which on the cluster is indistinguishable from a working detection-only pool right up until you
    notice it has been training all night. It must fail at ``campaign check``, not at 2am."""
    with pytest.raises(ValueError, match="unknown goal kind"):
        C.PoolConfig(name="p", partition="long", workers=1, exclude_kinds=("expriment",))
    path = tmp_path / "c.yaml"
    path.write_text(
        "job_name: cmt-x\n"
        "pools:\n"
        "  - name: p\n    partition: long\n    workers: 1\n    exclude_kinds: [notakind]\n"
        "stages:\n  - name: s\n    specs: [sweeps/b1_s0.yaml]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown goal kind"):
        C.load_campaign(path)


# --- per-pool SLURM feature constraint (ledger `worker-give-up-bound-unreachable`, upstream) -----


def test_pool_constraint_renders_one_sbatch_directive(tmp_path: Path) -> None:
    """WITNESS: campaign-pool-constraint-not-rendered. ``gpus`` is a COUNT, so without this every
    worker emits ``--gres=gpu:1`` with no type and takes whatever the scheduler has — across
    partitions spanning A30 24G to H200 141G. A pool that declares a constraint must carry exactly
    one ``#SBATCH --constraint=`` line; a pool that does not must render byte-identically to the
    pre-constraint worker (the ``@@QOS@@`` whole-line precedent — no blank line left behind)."""
    import dataclasses

    camp = C.Campaign(
        name="t", job_name="cmt-t",
        pools=(C.PoolConfig(name="p", partition="short", workers=1),),
        stages=(C.Stage(name="only", specs=("sweeps/b1_s0.yaml",)),),
        cluster=_cluster(tmp_path),
    )
    plain = C.render_worker_sbatch(camp, camp.pools[0])
    # The SAME pool, differing only in the constraint — so the diff below is the whole effect.
    big = C.render_worker_sbatch(
        camp, dataclasses.replace(camp.pools[0], constraint="rtx6000b|h200")
    )
    assert big.count("#SBATCH --constraint=rtx6000b|h200") == 1
    assert "--constraint" not in plain
    # No blank line smuggled into the directive block (the @@QOS@@ whole-line precedent)...
    assert "\n\n#SBATCH" not in big
    # ...and NOTHING else moves. This is a fleet-ALLOCATION lever: it changes which hardware runs
    # the worker, never what the worker does, so removing the one line must restore the original
    # script byte for byte.
    assert big.replace("#SBATCH --constraint=rtx6000b|h200\n", "") == plain


def test_pool_constraint_rejects_a_blank_value_but_cannot_check_the_name(tmp_path: Path) -> None:
    """The HALF that is checkable offline is checked, and the half that is not is documented rather
    than faked. Shape (a blank string would render ``#SBATCH --constraint=``) fails at
    ``campaign check``. The VALUE cannot: feature names are the cluster's vocabulary, and there is
    no offline oracle for them — so a typo reaches sbatch and must stay FATAL there, because a
    constraint no node satisfies never becomes satisfiable by waiting. Asserting that a plausible
    but unverifiable name parses cleanly is the point: this test records that the gap is
    deliberate, so nobody later "fixes" it with an allowlist that goes stale."""
    with pytest.raises(ValueError, match="constraint must be a non-empty"):
        C.PoolConfig(name="p", partition="short", workers=1, constraint="   ")
    # A name this repo cannot possibly validate parses without complaint, by design.
    assert C.PoolConfig(
        name="p", partition="short", workers=1, constraint="totally-not-a-real-feature",
    ).constraint == "totally-not-a-real-feature"
    # And the sbatch failure it produces is NOT a limit rejection — the one classification that
    # would convert this typo into a silent all-night retry loop.
    assert not C.is_limit_rejection(
        "sbatch: error: Batch job submission failed: Requested node configuration is not available"
    )


def test_pool_constraint_round_trips_through_the_choice_file(tmp_path: Path) -> None:
    """It is a YAML key like any other pool field, and an unknown key still fails loud (a
    ``constraints:`` typo must not silently render an unconstrained pool)."""
    path = tmp_path / "c.yaml"
    path.write_text(
        "job_name: cmt-x\n"
        "pools:\n  - name: p\n    partition: long\n    workers: 1\n    constraint: h200\n"
        "stages:\n  - name: s\n    specs: [sweeps/b1_s0.yaml]\n",
        encoding="utf-8",
    )
    assert C.load_campaign(path).pools[0].constraint == "h200"
    path.write_text(
        "job_name: cmt-x\n"
        "pools:\n  - name: p\n    partition: long\n    workers: 1\n    constraints: h200\n"
        "stages:\n  - name: s\n    specs: [sweeps/b1_s0.yaml]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown key"):
        C.load_campaign(path)


def test_no_live_campaign_sets_a_constraint_yet(tmp_path: Path) -> None:
    """The field is AUTHORED, not adopted. Its value is unvalidatable offline and a typo is a fatal
    submission error, so the first live use is a deliberate act taken with ``sinfo -o '%f'`` open —
    not a side effect of the change that added the field."""
    for name in ("a123_detect.yaml", "a123_detect_only.yaml"):
        camp = C.load_campaign(REPO_ROOT / "campaigns" / name)
        assert all(p.constraint is None for p in camp.pools)


def test_a123_detect_pair_splits_the_partitions_and_only_one_excludes_training() -> None:
    """The shipped pair, as a shape assertion rather than prose: cmt-det3 trains on ``short``,
    cmt-det4 is detection-only on ``long``, and they do not contest a partition cap (per-partition
    DenyOnLimit REJECTS rather than queues; the controller now waits a rejection out instead of
    dying, but two campaigns over one cap would sit in mutual backoff). Recorded as a
    test because "which campaign owns which partition" is exactly the fact a later edit breaks
    silently."""
    training = C.load_campaign(REPO_ROOT / "campaigns" / "a123_detect.yaml")
    detect_only = C.load_campaign(REPO_ROOT / "campaigns" / "a123_detect_only.yaml")
    assert training.job_name == "cmt-det3" and detect_only.job_name == "cmt-det4"
    assert [(p.name, p.partition, p.exclude_kinds) for p in training.pools] == [
        ("short", "short", ())
    ]
    assert [(p.name, p.partition, p.exclude_kinds) for p in detect_only.pools] == [
        ("long", "long", ("experiment",))
    ]
    # they share ONE output tree — the dedup story ("whatever one builds, the other finds built")
    # is false otherwise.
    assert training.cluster.cmt_output == detect_only.cluster.cmt_output
    assert training.cluster.repo == detect_only.cluster.repo


def test_render_fails_loud_on_an_unsubstituted_marker(tmp_path: Path) -> None:
    """A template edit that adds a marker ``subs`` has no value for must not ship a worker sbatch
    with a literal placeholder in it (C3)."""
    tmpl = tmp_path / "w.tmpl"
    tmpl.write_text("#!/bin/bash\n#SBATCH --job-name=@@JOB_NAME@@\n@@BRAND_NEW@@\n", encoding="utf-8")
    camp = _two_pool_campaign(tmp_path)
    with pytest.raises(ValueError, match="unsubstituted markers"):
        C.render_worker_sbatch(camp, camp.pools[0], tmpl)


def test_write_worker_sbatches_lands_one_script_per_pool(tmp_path: Path) -> None:
    camp = _two_pool_campaign(tmp_path)
    scripts = C.write_worker_sbatches(camp)
    assert set(scripts) == {"short", "long"}
    for name, path in scripts.items():
        assert path.is_file() and path.parent == Path(camp.cluster.log_dir)
        assert f'pool "{name}"' in path.read_text(encoding="utf-8")


# --- the real backend's environment ----------------------------------------------------------------


def test_real_slurm_prepends_slurm_bin_to_path() -> None:
    """WITNESS: campaign-slurm-bin-not-prepended. Turing's nodes do not carry the SLURM bins on the
    default PATH, and a systemd unit inherits a far thinner PATH than an interactive login — so the
    controller must not depend on the ambient environment for its own liveness."""
    backend = C.RealSlurm(C.ClusterConfig(slurm_bin="/opt/slurm/bin"))
    env = backend._env()
    assert env["PATH"].split(os.pathsep)[0] == "/opt/slurm/bin"
    assert "SPECS" not in env
    assert backend._env("a.yaml b.yaml")["SPECS"] == "a.yaml b.yaml"


def test_truncated_sacct_state_is_read_as_dead_not_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WITNESS: campaign-sacct-truncated-state-read-as-live. ``sacct`` renders a cancelled job as
    ``CANCELLED by <uid>`` and TRUNCATES it to ``CANCELLED+`` when it overflows the State column.
    Without stripping the ``+`` the deny-list never matches, so every scancelled worker reads as
    LIVE FOREVER: the pool never drops it, never tops up, and the controller sits at zero workers
    doing nothing. Two controllers were found in exactly that state on 2026-08-04 (one for 23h)
    after their fleets were scancelled, and it was misdiagnosed as a hang."""
    backend = C.RealSlurm(C.ClusterConfig())
    for raw, expected in (
        ("CANCELLED+", "CANCELLED"),
        ("CANCELLED by 123456", "CANCELLED"),
        ("COMPLETED", "COMPLETED"),
        ("TIMEOUT", "TIMEOUT"),
        ("", "UNKNOWN"),
    ):
        monkeypatch.setattr(backend, "_run", lambda *a, _r=raw, **k: _r)
        assert backend.state("1") == expected, raw
    # the whole point: the normalized token must land in the deny-list
    monkeypatch.setattr(backend, "_run", lambda *a, **k: "CANCELLED+")
    assert backend.state("1") in C.DEAD_STATES


# --- the ops CLI ------------------------------------------------------------------------------------


def test_stop_cancels_by_job_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``stop`` cancels by NAME, tracked or not — the name is the fleet's identity, which is also
    why two concurrent campaigns must never share a ``job_name``."""
    path = _write(tmp_path, _MINIMAL)
    backend = FakeSlurm()
    monkeypatch.setattr(C, "RealSlurm", lambda cluster: backend)
    assert C.main(["stop", str(path)]) == 0
    assert backend.cancel_all_calls == ["cmt-test"]


def test_status_reports_pool_targets_and_groups_by_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path, _MINIMAL)
    backend = FakeSlurm(existing=("1", "2"))
    backend.jobs["3"] = "PENDING"
    monkeypatch.setattr(C, "RealSlurm", lambda cluster: backend)
    assert C.main(["status", str(path)]) == 0
    out = capsys.readouterr().out
    assert "short(partition=short, target=2)" in out
    assert "live jobs: 3 (PENDING=1, RUNNING=2)" in out
    assert "cmt-test-controller.log" in out  # the operator is pointed at the durable log


def test_check_summarizes_pools(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert C.main(["check", str(_write(tmp_path, _MINIMAL))]) == 0
    out = capsys.readouterr().out
    assert "2 workers over 1 pool(s)" in out


def test_render_selects_a_pool_by_name(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    body = _MINIMAL.replace(
        "    workers: 2\n",
        "    workers: 2\n  - name: long\n    partition: long\n    qos: long\n    workers: 1\n",
    )
    path = _write(tmp_path, body)
    assert C.main(["render", str(path), "--pool", "long"]) == 0
    assert "#SBATCH --qos=long" in capsys.readouterr().out
    assert C.main(["render", str(path)]) == 0          # default: the first pool
    assert "--qos" not in capsys.readouterr().out


# --- WHICH CHECKOUT THE WORKERS RUN FROM: resolution + the skew guard ----------------------------
#
# `cluster.repo` is what @@REPO@@ renders to, i.e. the tree every worker cd's into — while the
# CONTROLLER runs from wherever it was launched. Until 2026-09-06 those were independent with no
# override and no check, so a controller started from checkout A against a choice-file naming
# checkout B ran its loop from A and its whole fleet from B, silently (steering
# `campaign-repo-is-the-workers-checkout`).


def _git_repo(root: Path, message: str) -> Path:
    """A real one-commit git checkout — the skew guard compares HEADs, so a fake will not do."""
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(root)], check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "commit.gpgsign=false", "-c", "user.name=t", "-c", "user.email=t@t",
         "commit", "--allow-empty", "-q", "-m", message],
        cwd=root, check=True, capture_output=True,
    )
    return root


def _campaign_with_repo(tmp_path: Path, repo: str | None) -> Path:
    """``_MINIMAL`` plus a ``cluster:`` block naming ``repo`` (or with no ``repo:`` key at all)."""
    block = "cluster:\n  cmt_output: /home/user/out\n"
    if repo is not None:
        block += f"  repo: {repo}\n"
    return _write(tmp_path, _MINIMAL + block)


def test_self_tokens_and_silence_all_resolve_to_the_controllers_checkout(tmp_path: Path) -> None:
    """`.`, `self` and an omitted `repo:` are ONE meaning: the checkout this controller process
    imports `cmt` from. Resolved against the injected controller root, never `os.getcwd()` — cwd is
    wherever the operator's shell happened to be, which is the ambient dependence being removed."""
    expected = tmp_path.resolve().as_posix()
    for raw in (None, ".", "self", " . ", "SELF"):
        assert C.resolve_repo(raw, tmp_path) == expected


def test_an_explicit_path_is_taken_literally_so_shipped_choice_files_render_unchanged() -> None:
    """The whole point of leaving every September file byte-identical: a spelled-out cluster path
    passes through untouched (no expansion, no rewriting), only whitespace-stripped."""
    assert C.resolve_repo("/home/ntheffernan/booleanbackdoors/cmt-september") == (
        "/home/ntheffernan/booleanbackdoors/cmt-september"
    )
    assert C.resolve_repo("  /scratch/x/cmt-transition  ") == "/scratch/x/cmt-transition"


def test_no_cluster_config_can_carry_an_unresolved_self_token(tmp_path: Path) -> None:
    """Resolution is in ``__post_init__``, so it holds for EVERY construction path — a hand-built
    ClusterConfig cannot render a literal `.` into an sbatch's ``REPO=`` line."""
    assert C.ClusterConfig(repo=".").repo == C.REPO_ROOT.resolve().as_posix()
    assert C.ClusterConfig().repo == C.REPO_ROOT.resolve().as_posix()
    camp = C.Campaign(
        name="t", job_name="cmt-t",
        pools=(C.PoolConfig(name="short", partition="short", workers=1),),
        stages=(C.Stage(name="only", specs=("sweeps/b1_s0.yaml",)),),
        cluster=C.ClusterConfig(repo="self", log_dir=str(tmp_path)),
    )
    assert f"REPO=${{CMT_REPO:-{C.REPO_ROOT.resolve().as_posix()}}}" in C.render_worker_sbatch(
        camp, camp.pools[0]
    )


def test_a_shipped_september_campaign_still_pins_its_own_checkout() -> None:
    """The September files are unchanged by this: their hard-coded checkout still wins, and it is
    still NOT this controller's — which is exactly the condition `check` now refuses out loud."""
    c = C.load_campaign(REPO_ROOT / "campaigns" / "sept-breadth-jailbreak.yaml")
    assert c.cluster.repo == "/home/ntheffernan/booleanbackdoors/cmt-september"


def test_cli_repo_override_wins_over_the_choice_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The override the workaround needed: today's chain-4 installer re-pinned the campaign files by
    writing copies with a one-line diff, because `cluster.repo` was YAML-only. `--repo` beats the
    file, and `--repo .` re-points the workers at the controller's own tree."""
    path = _campaign_with_repo(tmp_path, "/home/user/from-the-yaml")
    assert C.load_campaign(path).cluster.repo == "/home/user/from-the-yaml"
    assert C.load_campaign(path, repo_override="/scratch/override").cluster.repo == "/scratch/override"
    assert C.main(["render", str(path), "--repo", "/scratch/override"]) == 0
    assert "REPO=${CMT_REPO:-/scratch/override}" in capsys.readouterr().out
    assert C.main(["render", str(path), "--repo", "."]) == 0
    assert f"REPO=${{CMT_REPO:-{C.REPO_ROOT.resolve().as_posix()}}}" in capsys.readouterr().out


def test_repo_identity_reads_the_workers_head_not_the_controllers(tmp_path: Path) -> None:
    """WITNESS: campaign-repo-skew-compares-the-wrong-side. The guard is a comparison of two
    checkouts, so reading the CONTROLLER's HEAD on both sides is a check that can never fail — and
    it fails GREEN, which is the shape of the bug it exists to catch."""
    worker = _git_repo(tmp_path / "worker", "worker side")
    controller = _git_repo(tmp_path / "controller", "controller side")
    identity = C.repo_identity(worker.as_posix(), controller)
    assert identity.repo_head == C.git_head(worker)
    assert identity.controller_head == C.git_head(controller)
    assert identity.repo_head != identity.controller_head
    assert identity.skew is not None and "HEAD differs" in identity.skew


def test_the_controllers_own_checkout_is_never_skew(tmp_path: Path) -> None:
    """The one case that needs no verification: same tree ⇒ the two SHAs cannot differ."""
    repo = _git_repo(tmp_path / "one", "only")
    identity = C.repo_identity(repo.as_posix(), repo)
    assert identity.is_controller_checkout and identity.skew is None


def test_two_checkouts_at_the_same_sha_are_not_skew(tmp_path: Path) -> None:
    """A second checkout is fine — a DIVERGENT one is not. The guard compares HEADs, not paths, so
    a scratch checkout at the same commit passes (that is the deployed September shape: a separate
    tree, deliberately, at the controller's sha)."""
    controller = _git_repo(tmp_path / "c", "shared")
    worker = tmp_path / "w"
    subprocess.run(
        ["git", "clone", "-q", str(controller), str(worker)], check=True, capture_output=True
    )
    identity = C.repo_identity(worker.as_posix(), controller)
    assert not identity.is_controller_checkout
    assert identity.repo_head == identity.controller_head
    assert identity.skew is None


def test_an_unreadable_worker_checkout_is_skew_not_silence(tmp_path: Path) -> None:
    """Unverifiable counts as skew. A resolved repo this host cannot read is precisely the situation
    the hazard lives in, so calling it fine would make the guard green exactly when it matters."""
    controller = _git_repo(tmp_path / "c", "only")
    identity = C.repo_identity("/nonexistent/cmt-september", controller)
    assert identity.repo_head is None
    assert identity.skew is not None and "not a readable git checkout" in identity.skew


def test_check_prints_the_resolved_repo_and_its_head_and_returns_zero_without_skew(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`check` runs offline and is the last surface before a launch, so it is where "what code will
    actually run" is printed: the resolved worker checkout and its HEAD, beside the controller's."""
    assert C.main(["check", str(_write(tmp_path, _MINIMAL))]) == 0
    out = capsys.readouterr().out
    head = C.git_head(C.REPO_ROOT)
    assert f"repo={C.REPO_ROOT.resolve().as_posix()}" in out
    assert head is not None and out.count(head) >= 2   # both sides printed, same sha
    assert "REFUSING" not in out


def test_check_refuses_a_controller_worker_skew_unless_it_is_allowed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """WITNESS: campaign-repo-skew-compares-the-wrong-side. THE guard the hazard needs: a launch
    whose workers would run code this controller has never seen is refused with rc != 0, and the
    escape is explicit rather than a default."""
    worker = _git_repo(tmp_path / "worker", "a different commit")
    path = _campaign_with_repo(tmp_path, worker.as_posix())
    assert C.main(["check", str(path)]) == 2
    out = capsys.readouterr().out
    assert "REFUSING" in out and "HEAD differs" in out
    assert str(C.git_head(worker)) in out
    assert C.main(["check", str(path), "--allow-repo-skew"]) == 0
    allowed = capsys.readouterr().out
    assert "repo skew ALLOWED" in allowed and "REFUSING" not in allowed


def test_check_refuses_a_cluster_path_this_host_cannot_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """WITNESS: campaign-repo-skew-compares-the-wrong-side. Validating a cluster choice-file from a
    laptop is the common case, and it is UNVERIFIABLE rather than clean — so it refuses, and
    `--allow-repo-skew` is how an operator says "I know, I am not on the cluster"."""
    path = _campaign_with_repo(tmp_path, "/nonexistent/booleanbackdoors/cmt-september")
    assert C.main(["check", str(path)]) == 2
    assert "CANNOT be verified" in capsys.readouterr().out
    assert C.main(["check", str(path), "--allow-repo-skew"]) == 0


def test_controller_log_first_line_records_the_resolved_repo_and_both_shas(tmp_path: Path) -> None:
    """WITNESS: campaign-repo-skew-compares-the-wrong-side. A node's provenance `git_sha` is stamped
    by the WORKER from inside its own checkout, so the controller's half of the pair exists nowhere
    else — and the controller log is the one artifact every launch path produces."""
    worker = _git_repo(tmp_path / "worker", "worker side")
    camp = C.Campaign(
        name="t", job_name="cmt-log-repo",
        pools=(C.PoolConfig(name="short", partition="short", workers=1),),
        stages=(C.Stage(name="only", specs=("sweeps/b1_s0.yaml",)),),
        cluster=C.ClusterConfig(repo=worker.as_posix(), log_dir=str(tmp_path / "logs")),
    )
    with C.controller_log(camp):
        pass
    lines = C.controller_log_path(camp).read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("[campaign t] controller start")
    assert f"repo={worker.as_posix()} @ {C.git_head(worker)}" in lines[0]
    assert str(C.git_head(C.REPO_ROOT)) in lines[0]        # the controller half, beside it
    assert any("WARNING — repo skew" in line for line in lines)


def test_the_worker_runs_from_the_resolved_repo_so_it_stamps_its_own_sha(tmp_path: Path) -> None:
    """The provenance half of the fix, asserted where it is decided: the worker `cd`s into $REPO
    BEFORE running sweep.py, so the `cmt` it imports — and therefore the checkout
    `cmt.config.git_sha` reads for every provenance.json — is the WORKER's, never the controller's.
    A `python sweep.py` that ran before the `cd` would stamp whatever tree sbatch landed in."""
    camp = _two_pool_campaign(tmp_path)
    text = C.render_worker_sbatch(camp, camp.pools[0])
    order = [
        text.index(tok)
        for tok in (
            "REPO=${CMT_REPO:-",
            'cd "$REPO"',
            '"${CMT_PY_MAIN:-python}" sweep.py $SPECS',
        )
    ]
    assert order == sorted(order)
    assert "git rev-parse --short HEAD" in text   # the worker echoes the sha it will stamp
