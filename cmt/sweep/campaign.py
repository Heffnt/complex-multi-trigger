"""Campaign orchestration — the single home for the staged, multi-pool SLURM drain loop.

A **campaign** is an ordered sequence of **stages**, each a set of sweep specs drained by a fleet
of single-GPU SLURM workers spread over one or more **pools** (a partition/qos + a worker target);
when any worker exits 0 (its content-addressed frontier is fully drained) the stage is
done and the next begins. This is the "campaigns and sweeps are one thing" unification
(constitution C1 + D24): a campaign is a *choice-file* (``campaigns/*.yaml``, freely edited to
select what runs) driving the same ``cmt.sweep`` machinery a single sweep does.

Before this home existed the drain loop was copy-pasted across four per-campaign controller scripts
(``interp_mech``, ``resweep``, ``resweep_defense``, ``train_a3``) plus five worker sbatch copies —
the tree's largest live C1 violation, and already drifting (the Gemma worker copy had silently
dropped the vLLM-cache-to-/tmp inode-bomb fix its siblings carry). The loop and the worker template
now live here exactly once; each old controller becomes a ``campaigns/*.yaml`` row, and the
``cmt.sweep.campaign`` CLI runs it.

**The fleet merge** (ledger ``fleet-campaign-consolidation``). ``cmt/sweep/fleet.py`` was master's
operationally hardened second controller for the same concern — the C1 duplicate this file's own
docstring warned about. Its capabilities are folded in here and it is deleted: the multi-pool model
(:class:`PoolConfig`, per-pool top-up, per-pool sbatch emission, adopt-on-restart distributing live
jobs into pools in config order with overflow parked on the last pool), the per-pool ``qos`` header,
the ``status`` / ``stop`` ops CLI, the cluster shape as CONFIG (:class:`ClusterConfig`: repo,
output root, tool bins, log dir, activation hook) rather than paths hard-coded in the worker
template, and the ``slurm_bin`` PATH-prepend :class:`RealSlurm` needs because Turing's login and
compute nodes do not carry the SLURM bins on the default PATH. Campaign's own capabilities — the
ordered multi-stage sequencing, the ``glob:``/``specs:`` stage resolution, the ``gpus`` knob, and
``worker_env`` — survive unchanged.

**A manual stage gate is structural, not a header warning.** A stage may declare
``manual_gate: true``; the controller drains every earlier stage, records the closed gate, and exits
without submitting that stage unless the operator explicitly passes ``--arm-stage N``. Relaunching
with that one-based stage number rechecks the earlier content-addressed frontier and then enters the
gated stage. The arm is a runtime authorization, never a hashed experiment field or a persistent
file edit, so the reviewed campaign and worker commit stay byte-identical while a pilot is read.

**Per-pool goal-KIND exclusion** (Tom's 2026-08-15 directive: "a subset of the GPUs never work on
training and instead only run detection methods all night"). A pool may carry
``exclude_kinds: [experiment]``, which renders ``CMT_EXCLUDE_GOAL_KINDS`` into that pool's worker
sbatch; the worker then treats those goal kinds as ABSENT from its frontier
(:func:`cmt.sweep.runner.excluded_goal_kinds`). It is per-POOL rather than per-campaign because the
directive's unit is a subset of the GPUs, and it is a fleet-allocation lever only — no node address,
config, or hash moves. Two campaigns over one corpus (a training one and a detection-only one) are
therefore a supported, deliberately CONCURRENT shape; they must still differ in ``job_name``.

**Per-pool SLURM feature constraint** (ledger ``worker-give-up-bound-unreachable``, upstream half). A
pool may carry ``constraint: <feature expression>``, rendered as one ``#SBATCH --constraint=`` line.
``gpus`` is a COUNT, so without it every worker asks for ``--gres=gpu:1`` and takes whatever the
scheduler has — across partitions spanning A30 24G to H200 141G. A pool whose work needs big cards
asks for them once here instead of discovering the tier by failing on every small one. Same
fleet-allocation-only character as ``exclude_kinds``: nothing about a node's content, address or hash
depends on which card built it. **The value is unvalidatable offline** — feature names are the
cluster's vocabulary, not this repo's — so a typo surfaces at submit as a FATAL sbatch error, by
design (see :data:`_LIMIT_REJECTION_RE`). Check it against ``sinfo -o '%f'`` before setting it.

**One semantic divergence was decided, not merged.** fleet reconciled job states against an
ALLOW-list of live states (``RUNNING``/``PENDING``/…) and dropped everything else; this module keeps
its DENY-list (:data:`DEAD_STATES`) — see that constant for why the deny direction is the safe one.
A SLURM release that adds a live state fleet had never heard of would have made fleet drop and
resubmit the whole fleet every poll; here it is simply treated as live.

**…and the deny-list is matched on a NORMALIZED token** (measured live 2026-08-16). The deny
direction is only safe while a state SLURM *does* report is still RECOGNIZABLE, and ``sacct``
decorates its State field before this controller ever sees it: a ``by <uid>`` tail on a job whose
end a user requested, and a ``+`` truncation marker in its default column output. Four scancel'd
workers therefore read ``CANCELLED+``, missed :data:`DEAD_STATES` by one character, and were carried
as LIVE through 3+ poll cycles — the fleet sat at ZERO workers and never refilled until the
controller was killed and relaunched. The repair is at the READING (:func:`normalize_slurm_state`
on every path, plus ``--parsable2`` so sacct stops truncating), never a looser membership rule: an
unrecognized state is still live.

**The controller's event stream is durable on every launch path** (ledger
``fleet-controller-no-durable-log``). fleet opened ``<log_dir>/<job_name>-controller.log`` only in
the DETACH branch of ``start`` — and the documented durable deployment
(``systemd-run --user … --foreground``) never took that branch, so the file sat stale from an older
detached run and actively misled the operator diagnosing a live controller (journald was empty too).
Here the log is opened by the CONTROLLER LOOP itself (:func:`controller_log`), so foreground,
systemd, and detached runs all append to the same readable file, and every event — adopt, submit,
drop, drain, stage boundary — goes through the one :func:`controller_log` emitter with
``flush=True``. Campaign's old ``drain_stage`` printed nothing at all; fleet's per-event prints are
ported into the loop as part of this.

**A limit-rejected submission is a WAIT, not an error** (ledger
``campaign-controller-dies-on-a-denyonlimit-rejection``). Every Turing QOS carries ``DenyOnLimit``,
so a top-up past the per-partition GPU cap is REJECTED outright rather than queued behind it; with
``sbatch`` run under ``check=True`` that rejection raised straight out of ``drain_stage`` and
``run_campaign`` and the whole campaign died. It is now classified (:func:`is_limit_rejection`,
:class:`SubmitLimitRejected`) and the drain loop backs off and retries it forever
(:data:`SUBMIT_RETRY_BACKOFF_SECONDS`) — the cap being full is an environmental transient exactly
like a busy queue, and this loop's whole existing philosophy is to WAIT rather than die on those
(the DENY-list above treats an unknown ``sacct`` reading as live for the same reason). ``check=True``
is unchanged for every OTHER sbatch failure: a malformed submission does not become truer by
waiting, so it still fails loud and immediately.

**``cluster.repo`` is the WORKERS' checkout, and it is now resolvable and guarded** (steering
``campaign-repo-is-the-workers-checkout``). It is what ``@@REPO@@`` substitutes to in the worker
sbatch — the tree every worker ``cd``s into and runs ``python sweep.py`` from — while the
controller runs from wherever it was launched. Those two were independent with no override and no
check: a controller started from checkout A against a choice-file naming checkout B ran its loop
from A and its whole fleet from B, silently, and the September chain-4 installer worked around it
by writing re-pinned copies of the campaign files with a one-line diff. Three changes:
``.``/``self``/an omitted ``repo:`` mean "this controller's checkout" (:func:`resolve_repo`, which
reads :data:`REPO_ROOT` — where this process imports ``cmt`` from — never ``os.getcwd()``);
``--repo`` overrides the choice-file; and ``check`` prints both checkouts with their HEADs and
REFUSES (rc 2) when they are not provably the same code unless ``--allow-repo-skew`` is passed
(:class:`RepoIdentity`). A node's provenance ``git_sha`` is written by the WORKER process from
inside its own checkout (``cmt.config.git_sha`` runs ``git rev-parse`` in the tree the running
``cmt`` was imported from), so it always records the worker's SHA; the controller's own is recorded
on the first line of the controller log, which is why both halves of the pair are printed there.

CPU-only (constitution / ``cmt.sweep`` standing order): this module drives GPU workers by *spawning
SLURM jobs* — it imports no torch/vllm and does no GPU work itself. The SLURM interface is a thin
injectable :class:`SlurmBackend` so the sequencing logic is unit-tested with a scripted backend
(no cluster required); :class:`RealSlurm` is the subprocess-backed production binding.

Usage::

    python -m cmt.sweep.campaign check  campaigns/imech.yaml [--allow-repo-skew]
    python -m cmt.sweep.campaign render campaigns/imech.yaml [--pool short]
    python -m cmt.sweep.campaign run    campaigns/imech.yaml [--repo /path/to/checkout] [--arm-stage N]
    python -m cmt.sweep.campaign status campaigns/imech.yaml
    python -m cmt.sweep.campaign stop   campaigns/imech.yaml
"""
from __future__ import annotations

import argparse
import contextlib
import getpass
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Protocol

import yaml

from cmt.artifact_tree import prune as retention_home

# cmt/sweep/campaign.py -> cmt/sweep -> cmt -> repo root
REPO_ROOT: Path = Path(__file__).resolve().parents[2]

# A COMPLETED worker exited 0 → its frontier is drained. The TERMINAL-DEAD states mean the worker
# is gone for good, so the fleet drops it and refills (resubmits). EVERY OTHER state — the live
# states (RUNNING/PENDING/…) AND a transient/unknown reading — is treated as "still occupying a
# slot": we default to assuming a job is alive unless SLURM explicitly says it died. This is the
# safe direction, and it is why the merge kept this DENY-list over fleet's allow-list of live
# states: an unknown reading (a SLURM release with a new live state, or an accounting blackout) is
# treated as LIVE here, whereas an allow-list treats it as death. The bash originals read liveness
# from ``squeue`` (which simply omits finished jobs); the homed loop reads ``sacct``, whose
# accounting DB (slurmdbd) can lag or briefly return nothing for ALL jobs at once — if that
# "UNKNOWN" were treated as death, every worker would be dropped and re-submitted each poll, a
# runaway fleet-doubling storm. Defaulting UNKNOWN to live forfeits at most one poll's refill
# latency; treating it as death forfeits the whole cluster.
DEAD_STATES: frozenset[str] = frozenset(
    {"TIMEOUT", "FAILED", "CANCELLED", "NODE_FAIL", "OUT_OF_MEMORY", "BOOT_FAIL", "DEADLINE", "PREEMPTED"}
)


# THE DECORATIONS ``sacct`` PUTS ON A STATE, and the reason the membership test above runs on a
# normalized token rather than on sacct's bytes. Two of them, both added by sacct's own printer and
# neither part of SLURM's state vocabulary:
#
#   1. ``" by <uid>"`` — sacct appends the REQUESTING uid to a job whose end was requested by a
#      user or an admin, so a scancel'd worker's State field reads ``CANCELLED by 1234567``.
#   2. A trailing ``+`` — sacct's TRUNCATION marker. In its default (column) output every field is
#      cut to the column width with the last kept character replaced by ``+``, and the State column
#      is 10 wide; that same cancelled worker therefore prints as exactly ``CANCELLED+``.
#
# MEASURED LIVE (2026-08-16). Four adopted ``cmt-det4`` workers were scancel'd; sacct read
# ``CANCELLED+``; the raw token missed ``DEAD_STATES`` by one character; the controller carried all
# four as live through 3+ poll cycles and never refilled — the fleet sat at zero workers until the
# controller was killed and relaunched. This is the one failure the deny-list DIRECTION cannot catch
# by itself: defaulting an unrecognized reading to LIVE is right for an unknown STATE and exactly
# wrong for a known state wearing a decoration. So the repair goes at the reading, and the
# deny-list's semantics are untouched.
def normalize_slurm_state(raw: str) -> str:
    """The ONE reading of a SLURM state field: sacct's decorations off, the bare token back.

    First whitespace-delimited word (drops the ``by <uid>`` tail), one trailing ``+`` removed
    (sacct's truncation marker), uppercased; an empty reading — accounting has no record of the job
    yet — reads ``UNKNOWN``. Both the drain loop's liveness test (:func:`drain_stage`) and the ops
    CLI's status summary (:func:`_cmd_status`) go through it, so the ``sacct`` path and the
    ``squeue`` path cannot disagree about what a decorated token means.

    Deliberately MINIMAL, because what it feeds is a DENY-list and over-normalizing is the dangerous
    direction: any rule that shortens a token TOWARD a dead one — prefix matching, splitting on
    ``_`` — can map a live state, or a state this repo has never heard of, onto a dead one and kill
    a healthy fleet. A token this cannot restore EXACTLY therefore stays unrecognized, and so stays
    live. ``OUT_OF_ME+`` (the width-10 truncation of ``OUT_OF_MEMORY``) is precisely that case, and
    it is why :meth:`RealSlurm.state` asks sacct for ``--parsable2``: truncation is removed at the
    SOURCE, where the repair is exact, instead of being guessed at here, where it could only ever be
    approximate."""
    parts = raw.split()
    token = parts[0] if parts else ""
    if token.endswith("+"):
        token = token[:-1]
    return token.upper() if token else "UNKNOWN"


WORKER_TEMPLATE: Path = Path(__file__).resolve().parent / "campaign_worker.sbatch.tmpl"

# The sbatch-stderr signature of a LIMIT REJECTION — a submission SLURM refused because a
# per-user / association / QOS cap is momentarily FULL, as opposed to one it refused because the
# submission itself is wrong. The distinction is the whole point: the first clears on its own and
# must be waited out, the second never clears and must kill the controller immediately.
#
# Turing sets ``DenyOnLimit`` on every QOS (measured 2026-08-15, ``sacctmgr show qos``: short
# gres/gpu=12, long gres/gpu=4, quick gres/gpu=1, academic gres/gpu=2, MaxSubmitPU=100), which makes
# SLURM REJECT a submission past the cap instead of queueing it behind the cap. sbatch then exits
# non-zero with, verbatim::
#
#     sbatch: error: Batch job submission failed: Job violates accounting/QOS policy
#     (job submit limit, user's size and/or time limits)
#
# That sentence is ``slurm_strerror(ESLURM_ACCOUNTING_POLICY)``, and it is the ONLY accounting-policy
# rejection string the deployed library carries (verified by ``strings libslurm.so.43`` on Turing —
# Slurm 24.11 / API 43 — where it is the sole "violates …/QOS policy" literal). SLURM does not tell
# the submitter WHICH cap it hit, so the generic sentence is the primary key.
#
# ``AssocMax*`` / ``QOSMax*`` is the SAME event named from the other side: SLURM's job-REASON
# vocabulary (``QOSMaxGRESPerUser``, ``AssocMaxSubmitJobLimit``, ``QOSMaxJobsPerUserLimit``, … — all
# present in that same library), which is what a job that was QUEUED rather than rejected shows in
# ``squeue``'s REASON column, and what a differently-configured cluster or a later SLURM release can
# surface on the rejection path instead of the generic sentence. Matching both keeps the classifier
# right in either reporting style; matching only the reason names would have missed the deployed
# case entirely.
#
# EVERYTHING ELSE STAYS FATAL. "Invalid partition name specified", "Requested node configuration is
# not available", a missing script, a mis-spelled ``--gres`` — none of these become truer by
# waiting, and retrying them forever would convert a typo into a silent all-night no-op, which is
# strictly worse than the crash this fix removes. That is why the pattern names the limit vocabulary
# explicitly rather than keying on the shared "Batch job submission failed:" prefix, which EVERY
# failure carries, or on the exit code, which is 1 for both.
#
# A MIS-SPELLED ``PoolConfig.constraint`` LANDS HERE, AND MUST. Feature names are the cluster's
# vocabulary, so ``constraint:`` is the one pool field whose VALUE no parse-time check can validate
# (``PoolConfig.__post_init__`` checks only that it is a non-empty string). sbatch answers a
# constraint no node satisfies with "Requested node configuration is not available" — which reads
# almost exactly like a full-cap rejection to a human, and is its exact opposite: a cap clears when
# somebody's job ends, an unsatisfiable constraint clears never. Classifying it as a limit would
# park a whole pool in a silent retry loop all night with the campaign reporting "waiting on
# capacity". It stays fatal, loudly, at the first submission.
_LIMIT_REJECTION_RE = re.compile(
    r"violates accounting/QOS policy"  # slurm_strerror(ESLURM_ACCOUNTING_POLICY) — the deployed text
    r"|(?:Assoc|QOS)Max\w+",           # the limit-REASON vocabulary, for a cluster that names it
    re.IGNORECASE,
)

# Backoff for a limit-rejected top-up: 1 min, 2, 4, 8, then 10 minutes FOREVER. The last value is a
# CAP on the wait, not the end of the schedule — the loop never gives up, because "the cap is full"
# is a condition only the cluster can clear and nothing bounds how long that takes. The floor is a
# whole minute because a rejection costs a scheduler round-trip and nothing is gained by asking
# faster; the cap sits near ``poll_seconds`` so a fleet waiting on a cap is still reconciled at
# roughly the loop's normal cadence.
SUBMIT_RETRY_BACKOFF_SECONDS: tuple[float, ...] = (60.0, 120.0, 240.0, 480.0, 600.0)


class SubmitLimitRejected(RuntimeError):
    """sbatch refused this submission because a partition/QOS cap is momentarily FULL.

    A distinct exception type because the two ways a submission can fail want OPPOSITE handling,
    and the only thing separating them is the stderr text (see :data:`_LIMIT_REJECTION_RE`): this
    one is waited out, everything else kills the controller. Raised only by
    :meth:`RealSlurm.submit`; a :class:`RuntimeError` subclass so a caller that does not know about
    the distinction (an ad-hoc script driving the backend) still sees a failed submission fail."""


def is_limit_rejection(text: str) -> bool:
    """True iff ``text`` — an sbatch failure's stderr — is a partition/QOS LIMIT rejection.

    The one home for that judgement; see :data:`_LIMIT_REJECTION_RE` for the signature, what was
    measured on the deployed cluster, and why every other sbatch failure must stay fatal."""
    return bool(_LIMIT_REJECTION_RE.search(text))


# ---------------------------------------------------------------------------
# The campaign choice-file (validated fail-loud at load — C3)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# WHICH CHECKOUT THE WORKERS RUN FROM — resolution, and the controller/worker skew guard
# ---------------------------------------------------------------------------

#: The spellings of "the checkout this controller is running from", accepted for ``cluster.repo``
#: and for ``--repo``. An OMITTED ``repo:`` means the same thing (it is this field's default).
SELF_REPO_TOKENS: frozenset[str] = frozenset({".", "self"})


def resolve_repo(raw: str | None, controller_root: Path | None = None) -> str:
    """The ONE resolution of ``cluster.repo`` — a self-token (or nothing) becomes an absolute path.

    ``cluster.repo`` is what ``@@REPO@@`` substitutes to in the worker sbatch, i.e. the checkout the
    WORKERS ``cd`` into and run ``python sweep.py`` from. It used to be a hard-coded absolute path
    with no override, so a controller launched from checkout A while the choice-file named checkout
    B ran its own loop from A and every one of its workers from B — a silent controller/worker SHA
    skew, papered over on 2026-09-06 by hand-writing re-pinned copies of the campaign files
    (steering ``campaign-repo-is-the-workers-checkout``).

    ``.``/``self``/absent resolve to ``controller_root`` — the repo root the CONTROLLER PROCESS
    imports ``cmt`` from (:data:`REPO_ROOT`, a parent of this file), never ``os.getcwd()``: cwd is
    wherever the operator's shell happened to be, which is exactly the ambient-environment
    dependence this resolution exists to remove. Any other value is taken LITERALLY (only
    whitespace-stripped), so every shipped choice-file's hard-coded cluster path renders
    byte-identically to what it rendered before this existed."""
    root = REPO_ROOT if controller_root is None else Path(controller_root)
    if raw is None or raw.strip().lower() in SELF_REPO_TOKENS:
        return root.resolve().as_posix()
    return raw.strip()


def git_head(repo: str | Path) -> str | None:
    """The HEAD of an ARBITRARY checkout — ``~``-expanded, and ``None`` when it cannot be read here.

    Routed through :func:`cmt.config.git_sha`, which owns "read a repo's HEAD" tree-wide; this adds
    only the two things that are this caller's own concern — expanding a ``~`` a choice-file may
    carry, and refusing to hand ``git`` a non-directory (``git rev-parse`` run from a path that does
    not exist would otherwise be answered by whatever repo encloses the fallback cwd).

    None-on-failure is the COMMON case rather than an edge one: ``check`` is routinely run from a
    laptop against a choice-file naming a cluster path that does not exist locally. An unreadable
    HEAD is reported as unknown and treated by :attr:`RepoIdentity.skew` as UNVERIFIABLE — never as
    "no skew"."""
    from cmt import config

    path = Path(str(repo)).expanduser()
    if not path.is_dir():
        return None
    return config.git_sha(path)


def _same_path(a: str | Path, b: str | Path) -> bool:
    """Path equality after ``~`` expansion + normalization (no filesystem access is required)."""
    return Path(str(a)).expanduser().resolve() == Path(str(b)).expanduser().resolve()


@dataclass(frozen=True)
class RepoIdentity:
    """The two sides of "what code will run": the WORKERS' checkout and the CONTROLLER's own.

    Kept as a pair, and compared in one place (:attr:`skew`), because the failure this guards is a
    silent DIVERGENCE between them — a bug that reads identically to a correct launch on every
    other surface (the controller log, ``squeue``, the pool summary) and only surfaces afterwards,
    in a node's provenance ``git_sha``, when the artifacts are already built."""

    #: The resolved worker checkout (absolute; what ``@@REPO@@`` renders to).
    repo: str
    #: ``git rev-parse HEAD`` there, or None when it cannot be read from this host.
    repo_head: str | None
    #: The checkout this controller process imports ``cmt`` from.
    controller_root: str
    #: ``git rev-parse HEAD`` there, or None.
    controller_head: str | None

    @property
    def is_controller_checkout(self) -> bool:
        """True when the workers would run from the very tree this controller runs from — the one
        case where the two SHAs cannot possibly differ, so nothing needs verifying."""
        return _same_path(self.repo, self.controller_root)

    @property
    def skew(self) -> str | None:
        """``None`` when controller and workers are provably the same code; else WHY they are not.

        Unverifiable counts as skew. A resolved repo this host cannot read is precisely the
        situation the hazard lives in (a controller launched from a second checkout, a choice-file
        naming a third), and calling it "fine" would make the guard green exactly when it matters."""
        if self.is_controller_checkout:
            return None
        if self.repo_head is None:
            return (
                f"the workers' checkout {self.repo} is not a readable git checkout from here, so "
                f"the code they would run CANNOT be verified against this controller's "
                f"({self.controller_root} @ {self.controller_head or 'HEAD unknown'})"
            )
        if self.controller_head is None:
            return (
                f"this controller's own checkout {self.controller_root} has no readable HEAD, so "
                f"the workers' {self.repo} @ {self.repo_head} cannot be verified against it"
            )
        if self.repo_head != self.controller_head:
            return (
                f"HEAD differs — the workers would run {self.repo} @ {self.repo_head} while this "
                f"controller is {self.controller_root} @ {self.controller_head}"
            )
        return None

    def summary(self) -> str:
        """The one-line "what code will run" stamp — the controller log's first line and ``check``'s
        repo line print the same string, so the two surfaces can never disagree."""
        return (
            f"repo={self.repo} @ {self.repo_head or 'HEAD unknown'} "
            f"(controller {self.controller_root} @ {self.controller_head or 'HEAD unknown'})"
        )


def repo_identity(repo: str, controller_root: Path | None = None) -> RepoIdentity:
    """Read both HEADs — the WORKERS' checkout and this controller's own."""
    root = REPO_ROOT if controller_root is None else Path(controller_root)
    return RepoIdentity(
        # The WORKER side: the resolved cluster.repo, which is the tree @@REPO@@ renders to.
        repo_head=git_head(repo),
        repo=str(repo),
        # The CONTROLLER side: the tree this process imports cmt from.
        controller_root=root.resolve().as_posix(),
        controller_head=git_head(root),
    )


@dataclass(frozen=True)
class ClusterConfig:
    """WHERE a campaign runs: the checkout, the output root, the tool bins the nodes lack on their
    default PATH, the log dir, and the shell hook that makes ``conda`` available.

    These were hard-coded in the worker template (and, for ``slurm_bin``, missing entirely — the
    old ``RealSlurm`` relied on the controller's ambient PATH). They are config now, so a second
    checkout / scratch tree is a two-line ``cluster:`` block instead of a template edit. The
    defaults ARE the deployed Turing shape (they are the values the template carried and
    ``sweeps/fleet/turing.yaml`` restated), so a campaign file that says nothing renders exactly
    what it rendered before the merge — with ONE deliberate exception, ``repo``, below."""

    # THE WORKERS' CHECKOUT, and the one field whose default is NOT a deployed absolute path.
    # `.` / `self` / an omitted `repo:` all mean "the checkout this controller is running from"
    # (:func:`resolve_repo`), because the alternative — a hard-coded default — is a launch that
    # runs its controller from one tree and every worker from another with nothing saying so
    # (steering `campaign-repo-is-the-workers-checkout`). Every shipped choice-file that names an
    # absolute path keeps it verbatim; what changes is only what SILENCE means.
    #
    # By the time a ClusterConfig exists this field is always ABSOLUTE: __post_init__ resolves it,
    # so no self-token can survive into a rendered sbatch by any construction path.
    repo: str = "."
    cmt_output: str = "/home/ntheffernan/booleanbackdoors/cmt-output"
    # SLURM's bins are not on the default PATH on Turing; the controller prepends this for its own
    # squeue/sacct/sbatch/scancel calls (see RealSlurm._env).
    slurm_bin: str = "/cm/shared/apps/slurm/current/bin"
    # Compute nodes lack /usr/bin/git; without this the worker's every provenance.json records a
    # null git_sha and the hash-invisible run-provenance sidecar loses "what code made this".
    git_bin: str = (
        "/cm/shared/spack/opt/spack/linux-ubuntu20.04-x86_64/gcc-13.2.0/"
        "git-2.42.0-c23xawzxuuq5k2rkaihqrzuwpkokzycz/bin"
    )
    # Generated worker sbatches, worker stdout, and the controller event log all land here.
    log_dir: str = "/home/ntheffernan/booleanbackdoors/fleet"
    activation: str = "source ~/miniconda3/etc/profile.d/conda.sh"

    def __post_init__(self) -> None:
        # Resolve the self-token HERE rather than at every read: a ClusterConfig built any way at
        # all (parsed, hand-constructed in a test, defaulted) then carries an absolute worker
        # checkout, and `@@REPO@@` can never render a literal `.` into an sbatch. Idempotent — an
        # absolute path resolves to itself — so `_parse_cluster` resolving first (it is the one
        # that knows about `--repo` and an injected controller root) costs nothing here.
        object.__setattr__(self, "repo", resolve_repo(self.repo))


@dataclass(frozen=True)
class PoolConfig:
    """One worker pool: a SLURM partition (+qos) kept topped up to ``workers`` single-GPU jobs.

    Pools exist because the cluster's GPU headroom is per-QOS, not global (Turing: ``short`` caps
    at 12 GPUs, ``long`` adds 4 more) — one flat worker count on one partition can only ever reach
    the smaller ceiling."""

    name: str
    partition: str
    workers: int
    qos: str | None = None
    walltime: str = "12:00:00"
    gpus: int = 1
    cpus: int = 4
    mem: str = "62G"
    # The goal KINDS this pool's workers must treat as ABSENT — the per-pool half of Tom's
    # 2026-08-15 detection-only-GPU directive ("a subset of the GPUs never work on training and
    # instead only run detection methods all night"). Rendered into the worker sbatch as
    # ``CMT_EXCLUDE_GOAL_KINDS`` and read by ``runner.excluded_goal_kinds``.
    #
    # PER-POOL, not per-campaign, because that is the unit the directive names: one campaign may
    # legitimately want a training pool and a detection-only pool side by side, and ``worker_env``
    # (campaign-wide) cannot express that. Default empty ⇒ every existing pool renders a worker
    # byte-identical to the pre-directive one.
    #
    # This is a FLEET-ALLOCATION lever, never a science one: it changes which worker builds what and
    # touches no node address, config, hash, or epoch policy (see ``runner._build_frontier``).
    exclude_kinds: tuple[str, ...] = ()
    # The SLURM feature constraint this pool's workers are allocated under — rendered as one
    # ``#SBATCH --constraint=...`` line. ``None`` (the default) emits no line, so every existing pool
    # renders a worker byte-identical to the pre-constraint one.
    #
    # WHY IT EXISTS (ledger `worker-give-up-bound-unreachable`, the UPSTREAM half). ``gpus`` is an int
    # COUNT, so every worker sbatch emits ``--gres=gpu:1`` with no type — while the short/long
    # partitions span A30 24G through H200 141G. Every worker therefore plays VRAM roulette, and a
    # node whose peak memory sits between two tiers fails or succeeds according to which card the
    # scheduler happened to hand out. The per-node escalation rule below makes that survivable;
    # asking for the right tier in the first place makes it cheap. A pool that must have big cards
    # says so ONCE here rather than burning a build on every small card first.
    #
    # FLEET ALLOCATION ONLY, exactly like ``exclude_kinds``: it changes WHICH HARDWARE builds a node,
    # never what the node contains. No address, config, content hash, node name or epoch policy
    # depends on it, so the same node built on a constrained and an unconstrained worker is the same
    # node.
    #
    # THE VALUE CANNOT BE VALIDATED HERE. Feature names are the CLUSTER's vocabulary, not this
    # repo's, and there is no offline oracle for them — so a typo is caught by sbatch, at submit
    # time, as "Requested node configuration is not available". That failure is FATAL by design and
    # must stay fatal (see ``is_limit_rejection``): a constraint no node satisfies never becomes
    # satisfiable by waiting, so retrying it forever would convert a typo into a silent all-night
    # no-op. Check the spelling against ``sinfo -o '%f'`` before setting it.
    constraint: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("pool.name must be non-empty")
        if self.gpus < 1:
            raise ValueError(f"pool {self.name!r}: gpus must be >= 1, got {self.gpus!r}")
        if not isinstance(self.workers, int) or isinstance(self.workers, bool) or self.workers < 1:
            raise ValueError(f"pool {self.name!r}: workers must be an int >= 1, got {self.workers!r}")
        for key in ("partition", "walltime", "mem"):
            val = getattr(self, key)
            if not isinstance(val, str) or not val:
                raise ValueError(f"pool {self.name!r}: {key} must be a non-empty string, got {val!r}")
        # The one half of ``constraint`` that IS checkable offline: its SHAPE. An empty or blank
        # string would render ``#SBATCH --constraint=`` — which sbatch rejects with a message about
        # the directive rather than about this campaign, hours after the choice-file was written.
        # The VALUE stays uncheckable here (no offline oracle for a cluster's feature names) and is
        # caught fatally at submit; see the field comment.
        if self.constraint is not None and (
            not isinstance(self.constraint, str) or not self.constraint.strip()
        ):
            raise ValueError(
                f"pool {self.name!r}: constraint must be a non-empty SLURM feature expression or "
                f"omitted entirely, got {self.constraint!r}"
            )
        # Fail LOUD on an unknown kind name, here at parse time (C3) — a typo'd exclusion would
        # otherwise render a worker that excludes nothing and spends the night training, which is
        # indistinguishable in squeue from one that is doing exactly what it was told. The known-name
        # set is the registry's own (``expand.known_goal_kinds``: the core kinds UNION the research
        # axes that self-register one) — never re-spelled here (D2/D25). Imported lazily so this
        # module keeps its stdlib-only import surface and the orchestration-import DAG boundary is
        # unaffected; ``known_goal_kinds`` itself imports no research package.
        from cmt.sweep.expand import known_goal_kinds

        unknown = sorted(set(self.exclude_kinds) - known_goal_kinds())
        if unknown:
            raise ValueError(
                f"pool {self.name!r}: exclude_kinds names unknown goal kind(s) {unknown!r}; "
                f"known kinds: {sorted(known_goal_kinds())}"
            )


@dataclass(frozen=True)
class Stage:
    """One ordered stage, optionally barred by an explicit runtime arm before it may drain."""

    name: str
    specs: tuple[str, ...]
    manual_gate: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("stage.name must be non-empty")
        if not self.specs:
            raise ValueError(f"stage {self.name!r} resolved to zero specs")


@dataclass(frozen=True)
class Campaign:
    """A parsed, validated campaign choice-file."""

    name: str
    job_name: str
    pools: tuple[PoolConfig, ...]
    stages: tuple[Stage, ...]
    cluster: ClusterConfig = ClusterConfig()
    poll_seconds: float = 120.0
    worker_env: dict[str, str] = field(default_factory=dict)
    #: Runtime-only adapter retention. It is rendered into the worker environment and never enters
    #: a sweep spec, level config, node address, or content hash.
    retention: str = retention_home.KEEP_ALL
    #: Named PRE-FLIGHT checks (:data:`PREFLIGHT_CHECKS`) that must pass before any worker is
    #: submitted. See :func:`run_preflight` for why this is a schema key rather than a header
    #: paragraph.
    preflight: tuple[str, ...] = ()
    path: Path | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if not self.pools:
            raise ValueError(f"campaign {self.name!r} has no pools")
        names = [p.name for p in self.pools]
        if len(set(names)) != len(names):
            raise ValueError(f"campaign {self.name!r}: duplicate pool name(s): {names}")
        if self.poll_seconds <= 0:
            raise ValueError(f"poll_seconds must be > 0, got {self.poll_seconds!r}")
        if not self.stages:
            raise ValueError(f"campaign {self.name!r} has no stages")
        if not self.job_name:
            raise ValueError(f"campaign {self.name!r} needs a job_name (the SLURM -n handle)")
        retention_home.validate_policy(self.retention)
        if retention_home.RETENTION_ENV_VAR in self.worker_env:
            raise ValueError(
                f"campaign {self.name!r}: {retention_home.RETENTION_ENV_VAR} is owned by the "
                "top-level `retention` key, not worker_env"
            )

    @property
    def n_workers(self) -> int:
        """Total worker target across every pool (the summary number the ops CLI reports)."""
        return sum(p.workers for p in self.pools)


# Fail-loud key sets (C3). A typo'd key is a SILENT mis-configuration otherwise: a campaign that
# runs on the wrong partition, or with a dropped pool, is only discovered by squeue hours later.
_REQUIRED_KEYS = frozenset({"job_name", "pools", "stages"})
_OPTIONAL_KEYS = frozenset(
    {"name", "cluster", "poll_seconds", "worker_env", "superseded_by", "preflight", "retention"}
)


def _preflight_grader_snapshot() -> str | None:
    """Is the ``model_grade`` grader's pinned snapshot COMPLETE in this checkout's HF cache?

    The pre-flight ``cmt-sept-brjb2`` did not have. Its 24 trainings and every keyword-judge scoring
    node drained; every ``scoring_plant+modelgrade`` node was quarantined FAILED-CODE before running,
    because the grader's snapshot in the workers' offline cache was INCOMPLETE — so the grader has
    never executed once. Nothing in the campaign surface could have said so: the four launch
    preconditions that file listed are all about code and output roots, and a half-pulled snapshot
    passes an ``ls``.

    Named ``grader_snapshot`` in a campaign's ``preflight:`` list; run by ``campaign check`` and
    again by ``campaign launch`` BEFORE a single worker is submitted. It is a controller-side check
    of the CONTROLLER's cache, which on Turing is the workers' cache too (shared ``$HOME``); where
    that is not true it is a strictly weaker check, and a campaign relying on it has to say so —
    which is still better than the nothing it replaces."""
    from cmt import config
    from cmt.judges.model_grade import DEFAULT_GRADER_MODEL

    return config.snapshot_incompleteness(DEFAULT_GRADER_MODEL)


#: The named pre-flight checks a campaign may declare. Each returns ``None`` to pass or a sentence
#: saying why it refuses. A REGISTRY rather than a flag because the useful checks are per-campaign:
#: a jailbreak column needs the grader warm, a Qwen column will need something else, and every one
#: of them is the kind of precondition that today lives only as prose in a header nobody re-reads at
#: launch. An unknown name fails loud at LOAD — a pre-flight that silently does not exist is worse
#: than none, because the header claims it ran.
PREFLIGHT_CHECKS: dict[str, Callable[[], str | None]] = {
    "grader_snapshot": _preflight_grader_snapshot,
}


def run_preflight(campaign: Campaign) -> list[str]:
    """Every declared pre-flight's refusal, in declaration order; empty when all pass."""
    return [
        f"{name}: {why}"
        for name in campaign.preflight
        if (why := PREFLIGHT_CHECKS[name]()) is not None
    ]
_POOL_REQUIRED = frozenset({"name", "partition", "workers"})
_POOL_OPTIONAL = frozenset({"qos", "walltime", "gpus", "cpus", "mem", "exclude_kinds", "constraint"})
_CLUSTER_KEYS = frozenset(f.name for f in fields(ClusterConfig))


def _resolve_specs(raw_stage: dict, stage_label: str, repo_root: Path) -> tuple[str, ...]:
    """A stage names its specs by an explicit ``specs:`` list OR a ``glob:`` pattern (exactly one).

    Globs resolve against the repo root, sorted for determinism; a glob matching nothing fails loud
    (a campaign that would submit an empty fleet is a configuration bug, not a no-op — C3)."""
    has_specs, has_glob = "specs" in raw_stage, "glob" in raw_stage
    if has_specs == has_glob:
        raise ValueError(f"stage {stage_label!r} must have exactly one of `specs:` or `glob:`")
    if has_specs:
        specs = raw_stage["specs"]
        if not isinstance(specs, list) or not all(isinstance(s, str) for s in specs):
            raise ValueError(f"stage {stage_label!r}: `specs` must be a list of path strings")
        resolved = [str(s) for s in specs]
    else:
        pattern = raw_stage["glob"]
        if not isinstance(pattern, str):
            raise ValueError(f"stage {stage_label!r}: `glob` must be a string pattern")
        resolved = sorted(
            str(p.relative_to(repo_root).as_posix()) for p in repo_root.glob(pattern)
        )
        if not resolved:
            raise ValueError(f"stage {stage_label!r}: glob {pattern!r} matched no files")
    missing = [s for s in resolved if not (repo_root / s).is_file()]
    if missing:
        raise ValueError(f"stage {stage_label!r}: spec files do not exist: {missing!r}")
    return tuple(resolved)


def _parse_pool(raw: object, *, index: int) -> PoolConfig:
    """One ``pools:`` entry. Unknown keys are an ERROR, not ignored — ``worker: 4`` instead of
    ``workers: 4`` would otherwise silently fall back to a default target."""
    if not isinstance(raw, dict):
        raise ValueError(f"campaign: pools[{index}] must be a mapping, got {type(raw).__name__}")
    keys = set(raw)
    missing = _POOL_REQUIRED - keys
    if missing:
        raise ValueError(f"campaign: pools[{index}] missing key(s): {sorted(missing)}")
    unknown = keys - _POOL_REQUIRED - _POOL_OPTIONAL
    if unknown:
        raise ValueError(f"campaign: pools[{index}] unknown key(s): {sorted(unknown)}")
    exclude_raw = raw.get("exclude_kinds", []) or []
    if not isinstance(exclude_raw, list) or not all(isinstance(k, str) and k for k in exclude_raw):
        raise ValueError(
            f"campaign: pools[{index}] `exclude_kinds` must be a list of goal-kind names, "
            f"got {exclude_raw!r}"
        )
    return PoolConfig(
        name=str(raw["name"]),
        partition=str(raw["partition"]),
        workers=raw["workers"],
        qos=None if raw.get("qos") is None else str(raw["qos"]),
        walltime=str(raw.get("walltime", PoolConfig.walltime)),
        gpus=int(raw.get("gpus", PoolConfig.gpus)),
        cpus=int(raw.get("cpus", PoolConfig.cpus)),
        mem=str(raw.get("mem", PoolConfig.mem)),
        exclude_kinds=tuple(str(k) for k in exclude_raw),
        constraint=None if raw.get("constraint") is None else str(raw["constraint"]),
    )


def _parse_cluster(
    raw: object, *, repo_override: str | None = None, controller_root: Path | None = None
) -> ClusterConfig:
    """The optional ``cluster:`` block — every key defaulted to the deployed Turing shape.

    ``repo`` is the one key with a second input: the CLI's ``--repo`` wins over the choice-file
    (an operator running a controller out of a scratch checkout says so on the command line rather
    than editing — and then having to un-edit — a campaign file), and both are put through
    :func:`resolve_repo` here, once, so everything downstream sees one absolute path."""
    if raw is None:
        values: dict[str, str] = {}
    elif isinstance(raw, dict):
        unknown = set(raw) - _CLUSTER_KEYS
        if unknown:
            raise ValueError(f"campaign: cluster unknown key(s): {sorted(unknown)}")
        values = {k: str(v) for k, v in raw.items()}
    else:
        raise ValueError(f"campaign: `cluster` must be a mapping, got {type(raw).__name__}")
    values["repo"] = resolve_repo(
        repo_override if repo_override is not None else values.get("repo"), controller_root
    )
    return ClusterConfig(**values)


def load_campaign(
    path: str | Path, repo_root: Path = REPO_ROOT, *, repo_override: str | None = None
) -> Campaign:
    """Parse + validate a ``campaigns/*.yaml`` choice-file. Every malformed field fails loud here,
    at load, before a single worker is submitted (C3).

    ``repo_root`` is the CONTROLLER's checkout — it resolves stage globs, and it is what a
    ``cluster.repo`` of ``.``/``self``/nothing resolves to. ``repo_override`` is the CLI's
    ``--repo`` and beats the choice-file."""
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{p}: campaign file must be a YAML mapping, got {type(raw)}")
    keys = set(raw)
    missing = _REQUIRED_KEYS - keys
    if missing:
        raise ValueError(f"{p}: campaign is missing required key(s): {sorted(missing)}")
    unknown = keys - _REQUIRED_KEYS - _OPTIONAL_KEYS
    if unknown:
        raise ValueError(f"{p}: campaign unknown key(s): {sorted(unknown)}")
    # A SUPERSEDED campaign is refused HERE, at load, so `check`, `launch`, `status` and `stop` all
    # refuse it identically and no path exists that runs it. The interlock used to be a prose banner
    # at the top of the file, which is an instruction to a reader and not a fence: a superseded
    # re-score whose upstream has moved does not error when launched, it silently becomes a full
    # rebuild wearing a re-score's name and cost estimate (`campaigns/sept-jb-rescore.yaml`).
    superseded = raw.get("superseded_by")
    if superseded:
        raise ValueError(
            f"{p}: this campaign is SUPERSEDED by {superseded!r} and must not be launched. It is "
            f"kept as the record of a work order, not as a runnable file; run the campaign named "
            f"in `superseded_by` instead. (Removing the key is not the fix — read that file's "
            f"header for why this one cannot run as written.)"
        )
    preflight_raw = raw.get("preflight", []) or []
    if not isinstance(preflight_raw, list):
        raise ValueError(f"{p}: `preflight` must be a list of check names")
    preflight = tuple(str(x) for x in preflight_raw)
    unknown_checks = sorted(set(preflight) - set(PREFLIGHT_CHECKS))
    if unknown_checks:
        raise ValueError(
            f"{p}: unknown preflight check(s) {unknown_checks}; available: "
            f"{sorted(PREFLIGHT_CHECKS)}. A pre-flight that does not exist is worse than none — "
            f"the header would claim it ran."
        )
    pools_raw, stages_raw = raw["pools"], raw["stages"]
    if not isinstance(pools_raw, list) or not pools_raw:
        raise ValueError(f"{p}: `pools` must be a non-empty list")
    if not isinstance(stages_raw, list) or not stages_raw:
        raise ValueError(f"{p}: `stages` must be a non-empty list")

    pools = tuple(_parse_pool(x, index=i) for i, x in enumerate(pools_raw))
    for i, stage_raw in enumerate(stages_raw, start=1):
        if not isinstance(stage_raw, dict):
            raise ValueError(f"{p}: stages[{i}] must be a mapping")
        manual_gate = stage_raw.get("manual_gate", False)
        if not isinstance(manual_gate, bool):
            raise ValueError(f"{p}: stages[{i}].manual_gate must be a bool; got {manual_gate!r}")
    stages = tuple(
        Stage(
            name=str(s.get("name", f"stage {i}")),
            specs=_resolve_specs(s, str(s.get("name", i)), repo_root),
            manual_gate=bool(s.get("manual_gate", False)),
        )
        for i, s in enumerate(stages_raw, start=1)
    )
    env_raw = raw.get("worker_env", {}) or {}
    if not isinstance(env_raw, dict):
        raise ValueError(f"{p}: `worker_env` must be a mapping of NAME->value")
    return Campaign(
        name=str(raw.get("name", p.stem)),
        job_name=str(raw["job_name"]),
        pools=pools,
        stages=stages,
        cluster=_parse_cluster(
            raw.get("cluster"), repo_override=repo_override, controller_root=repo_root
        ),
        poll_seconds=float(raw.get("poll_seconds", Campaign.poll_seconds)),
        worker_env={str(k): str(v) for k, v in env_raw.items()},
        retention=retention_home.validate_policy(raw.get("retention", retention_home.KEEP_ALL)),
        preflight=preflight,
        path=p,
    )


# ---------------------------------------------------------------------------
# The generated worker sbatch (ONE template, every campaign, every pool)
# ---------------------------------------------------------------------------


def render_worker_sbatch(
    campaign: Campaign, pool: PoolConfig, template: Path = WORKER_TEMPLATE
) -> str:
    """The worker sbatch text for one POOL of this campaign — the invariant body (env setup +
    ``python sweep.py $SPECS``) from the template, with this pool's SLURM headers and this
    campaign's cluster paths substituted in. One template, every campaign; the header block and
    the cluster paths are the only things that varied across the old worker copies.

    The env lines the body carries each fixed a real production wedge, and their WHY-comments are
    kept in the GENERATED script so a future reader of the log dir sees them next to the lines they
    justify."""
    # The env-var NAME is the runner's (the reader owns the spelling); this module never re-spells it.
    from cmt.sweep.runner import EXCLUDE_GOAL_KINDS_ENV

    body = template.read_text(encoding="utf-8")
    # The campaign-wide ``worker_env`` first, then this POOL's goal-kind exclusion — appended last so
    # a pool's detection-only setting is the final word even if someone hand-set the same name
    # campaign-wide. Quoted because the value is a space-separated list.
    env_lines = [f"export {k}={v}" for k, v in campaign.worker_env.items()]
    if campaign.retention != retention_home.KEEP_ALL:
        env_lines.append(
            f"export {retention_home.RETENTION_ENV_VAR}={campaign.retention}"
        )
    if pool.exclude_kinds:
        env_lines.append(
            f'export {EXCLUDE_GOAL_KINDS_ENV}="{" ".join(pool.exclude_kinds)}"'
        )
    extra_env = "".join(f"{line}\n" for line in env_lines)
    # ``@@MARKER@@`` substitution (not str.format) because the invariant body carries shell
    # ``${VAR}`` syntax whose braces would collide with format fields. ``@@QOS@@`` is a whole-LINE
    # marker (it sits immediately before the next ``#SBATCH``): a pool with no qos substitutes it
    # away entirely rather than leaving a blank line inside the directive block.
    subs = {
        "@@QOS@@": f"#SBATCH --qos={pool.qos}\n" if pool.qos is not None else "",
        # Whole-LINE marker on the ``@@QOS@@`` precedent: a pool with no constraint substitutes the
        # directive away entirely rather than emitting a blank line inside the #SBATCH block.
        "@@CONSTRAINT@@": (
            f"#SBATCH --constraint={pool.constraint}\n" if pool.constraint is not None else ""
        ),
        "@@JOB_NAME@@": campaign.job_name,
        "@@POOL_NAME@@": pool.name,
        "@@PARTITION@@": pool.partition,
        "@@WALLTIME@@": pool.walltime,
        "@@GPUS@@": str(pool.gpus),
        "@@CPUS@@": str(pool.cpus),
        "@@MEM@@": pool.mem,
        "@@LOG_DIR@@": campaign.cluster.log_dir,
        "@@REPO@@": campaign.cluster.repo,
        "@@CMT_OUTPUT@@": campaign.cluster.cmt_output,
        "@@GIT_BIN@@": campaign.cluster.git_bin,
        "@@ACTIVATION@@": campaign.cluster.activation,
        "@@EXTRA_ENV@@": extra_env.rstrip("\n"),
    }
    for marker, value in subs.items():
        body = body.replace(marker, value)
    # Any ``@@MARKER@@`` still in the body is one the template added but ``subs`` has no value for —
    # fail loud rather than ship a worker sbatch with a literal placeholder (C3). (Scanning the
    # residual text catches a NEW unknown marker, which re-checking the known ``subs`` keys cannot.)
    leftover = sorted(set(re.findall(r"@@[A-Z_]+@@", body)))
    if leftover:
        raise ValueError(f"worker template has unsubstituted markers not in subs: {leftover!r}")
    return body


def write_worker_sbatches(campaign: Campaign, template: Path = WORKER_TEMPLATE) -> dict[str, Path]:
    """Write one generated sbatch per pool under ``cluster.log_dir`` and return ``{pool.name: path}``.

    The log dir (not the repo) so the generated scripts sit next to the worker stdout and the
    controller log they belong to, and a dirty-tree check never sees them."""
    log_dir = Path(campaign.cluster.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    scripts: dict[str, Path] = {}
    for pool in campaign.pools:
        path = log_dir / f"{campaign.job_name}_{pool.name}.sbatch"
        path.write_text(render_worker_sbatch(campaign, pool, template), encoding="utf-8", newline="\n")
        scripts[pool.name] = path
    return scripts


# ---------------------------------------------------------------------------
# The controller event log — durable on EVERY launch path
# ---------------------------------------------------------------------------


def controller_log_path(campaign: Campaign) -> Path:
    """``<log_dir>/<job_name>-controller.log`` — the one file ``tail -f`` answers "is the
    controller alive, and what has it done" from."""
    return Path(campaign.cluster.log_dir) / f"{campaign.job_name}-controller.log"


@contextlib.contextmanager
def controller_log(campaign: Campaign) -> Iterator[Callable[[str], None]]:
    """Open the durable controller log and yield the ONE emitter every controller event goes through.

    Opened HERE — inside the controller, not in a launch-path branch — because that is the whole
    fix for ``fleet-controller-no-durable-log``: the predecessor opened the file only when the CLI
    detached, so the documented durable deployment (``systemd-run --user … --foreground``) left the
    file untouched and STALE from an older detached run, and journald held nothing. Every launch
    path now appends to the same file, and every write is flushed, so a controller that dies mid-poll
    still leaves its last event on disk. Events go to stdout too (systemd/journal + an interactive
    run see them live)."""
    path = controller_log_path(campaign)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a", encoding="utf-8")

    def emit(message: str) -> None:
        line = f"[campaign {campaign.name}] {message}"
        print(line, flush=True)
        handle.write(line + "\n")
        handle.flush()

    try:
        # WHAT CODE WILL RUN, on the FIRST line: the resolved worker checkout and its HEAD, beside
        # this controller's own. Provenance stamps a node's `git_sha` from inside the WORKER, so
        # without this line a controller/worker skew leaves no record of the controller half at all
        # — and the log is the only artifact a launch always produces.
        identity = repo_identity(campaign.cluster.repo)
        emit(f"controller start — job_name={campaign.job_name}, {len(campaign.stages)} stage(s), "
             f"{identity.summary()}, "
             f"pools: " + ", ".join(f"{p.name}={p.workers}" for p in campaign.pools))
        if identity.skew is not None:
            emit(f"WARNING — repo skew: {identity.skew}. Every node this fleet builds will record "
                 f"the WORKER's git_sha, not this controller's; `check` refuses this without "
                 f"--allow-repo-skew.")
        yield emit
    finally:
        handle.close()


def _stdout_log(message: str) -> None:
    """The no-file emitter: what a caller driving :func:`drain_stage` directly (a test, an ad-hoc
    single-stage drain) gets when no durable log has been opened."""
    print(message, flush=True)


# ---------------------------------------------------------------------------
# The SLURM interface — injectable so the drain loop is testable off-cluster
# ---------------------------------------------------------------------------


class SlurmBackend(Protocol):
    """The thin slice of SLURM the drain loop and the ops CLI need. :class:`RealSlurm` is the
    production binding; tests inject a scripted fake so the sequencing logic runs with no cluster."""

    def existing_jobs(self, job_name: str) -> list[str]: ...
    def status_lines(self, job_name: str) -> list[str]: ...
    def submit(self, sbatch_path: Path, specs: tuple[str, ...]) -> str: ...
    def state(self, job_id: str) -> str: ...
    def cancel(self, job_id: str) -> None: ...
    def cancel_all(self, job_name: str) -> None: ...
    def sleep(self, seconds: float) -> None: ...


class RealSlurm:
    """Production backend: ``squeue`` / ``sbatch`` / ``sacct`` / ``scancel`` via subprocess.

    ``SPECS`` is passed to the worker via the environment (positional ``python sweep.py $SPECS``),
    matching the proven ``SPECS="$specs" sbatch`` call the bash controllers used.

    Every call goes out with ``cluster.slurm_bin`` PREPENDED to PATH: Turing's login and compute
    nodes do not carry the SLURM bins on the default PATH, so relying on the controller's ambient
    environment made the controller's own liveness depend on how the operator's shell happened to
    be set up (a systemd unit inherits a much thinner PATH than an interactive login)."""

    def __init__(self, cluster: ClusterConfig, repo_root: Path = REPO_ROOT) -> None:
        self.cluster = cluster
        self.repo_root = repo_root

    def _env(self, specs: str | None = None) -> dict[str, str]:
        env = dict(os.environ)
        env["PATH"] = os.pathsep.join([self.cluster.slurm_bin, env.get("PATH", "")]).rstrip(os.pathsep)
        if specs is not None:
            env["SPECS"] = specs
        return env

    def _run(self, argv: list[str], *, specs: str | None = None, check: bool = False) -> str:
        """``check=False`` (squeue / sacct / scancel — transiently flaky on a busy scheduler, the
        shell controllers ran them under ``2>/dev/null``) returns ``""`` on a non-zero exit;
        ``check=True`` (sbatch — a failed submission is a real error) raises."""
        proc = subprocess.run(
            argv, capture_output=True, text=True, env=self._env(specs), cwd=self.repo_root,
        )
        if proc.returncode != 0:
            if check:
                raise RuntimeError(
                    f"{argv[0]} failed (rc={proc.returncode}): "
                    f"{proc.stderr.strip() or proc.stdout.strip()}"
                )
            return ""
        return proc.stdout

    def existing_jobs(self, job_name: str) -> list[str]:
        out = self._run(["squeue", "-u", _user(), "-h", "-n", job_name, "-o", "%i"])
        return [line.strip() for line in out.splitlines() if line.strip()]

    def status_lines(self, job_name: str) -> list[str]:
        out = self._run(["squeue", "-u", _user(), "-h", "-n", job_name, "-o", "%i %T %P"])
        return [line.strip() for line in out.splitlines() if line.strip()]

    def submit(self, sbatch_path: Path, specs: tuple[str, ...]) -> str:
        """Submit one worker; raise :class:`SubmitLimitRejected` when SLURM refused it for a FULL
        cap, and the plain ``RuntimeError`` for every other failure.

        ``check=True`` is unchanged — this only re-TYPES the one failure whose correct response is
        to wait, so a malformed submission still raises out of the drain loop and kills the
        controller at once."""
        try:
            out = self._run(
                ["sbatch", "--parsable", str(sbatch_path)], specs=" ".join(specs), check=True,
            )
        except RuntimeError as exc:
            if is_limit_rejection(str(exc)):
                raise SubmitLimitRejected(str(exc)) from exc
            raise
        return out.strip().splitlines()[-1].split(";")[0].strip()

    def state(self, job_id: str) -> str:
        """This job's accounting state, read through the one normalizer.

        ``--parsable2`` is load-bearing, not tidiness. sacct's DEFAULT output is COLUMNAR and
        truncates every field to its column width, marking the cut with a trailing ``+``; State is
        10 wide, so ``OUT_OF_MEMORY`` arrives as ``OUT_OF_ME+`` — a dead state no longer
        recognizable as itself, and only approximately recoverable by any rule this side of the
        pipe. Parsable output is not width-limited, so the token arrives WHOLE and
        :func:`normalize_slurm_state` is left with only the ``by <uid>`` tail to strip. Its
        ``+``-strip stays as the second line of defense (an operator's ad-hoc backend, a reading
        taken through the columnar form), which is what recovers the live-observed ``CANCELLED+``
        even where this flag is absent."""
        out = self._run(["sacct", "-j", job_id, "-n", "-X", "--parsable2", "-o", "State"])
        lines = out.splitlines()
        return normalize_slurm_state(lines[0] if lines else "")

    def cancel(self, job_id: str) -> None:
        self._run(["scancel", job_id])

    def cancel_all(self, job_name: str) -> None:
        self._run(["scancel", "-u", _user(), "-n", job_name])

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


def _user() -> str:
    return getpass.getuser()


# ---------------------------------------------------------------------------
# The drain loop (ported once from the four identical bash copies, then merged with fleet)
# ---------------------------------------------------------------------------


def adopt_running(
    campaign: Campaign, backend: SlurmBackend, log: Callable[[str], None] = _stdout_log
) -> dict[str, list[str]]:
    """Adopt-on-restart: distribute the already-live jobs carrying this job name into the pools,
    filled in config order (first pool first, each to its target; overflow rides the LAST pool so
    it is never topped past target and ages out on its own). A restarted controller therefore
    converges to the target sizes instead of double-submitting — the reason a controller can be
    killed and relaunched against a live fleet without stealing a GPU from it."""
    tracked: dict[str, list[str]] = {pool.name: [] for pool in campaign.pools}
    live = _live_job_partitions(backend, campaign.job_name)
    if not live:
        return tracked
    remaining = list(live)
    for pool in campaign.pools:
        matching = [job_id for job_id in remaining if live[job_id] == pool.partition]
        take = matching[: pool.workers]
        taken = set(take)
        remaining = [job_id for job_id in remaining if job_id not in taken]
        tracked[pool.name].extend(take)
    if remaining:  # more live jobs than the summed targets — park the overflow on the last pool
        tracked[campaign.pools[-1].name].extend(remaining)
    log("adopted {} running job(s): ".format(len(live))
        + ", ".join(f"{name}={len(jobs)}" for name, jobs in tracked.items()))
    return tracked


def _live_job_partitions(backend: SlurmBackend, job_name: str) -> dict[str, str]:
    """The live ``squeue`` set as ``job_id -> partition`` from the backend's status rows."""
    live: dict[str, str] = {}
    for line in backend.status_lines(job_name):
        parts = line.split()
        if len(parts) >= 3:
            live[parts[0]] = parts[2]
    return live


def drain_stage(
    campaign: Campaign,
    stage: Stage,
    scripts: Mapping[str, Path],
    backend: SlurmBackend,
    log: Callable[[str], None] = _stdout_log,
) -> None:
    """Keep every pool topped up to its worker target on ``stage``'s specs until one worker exits 0.

    A worker exiting 0 (COMPLETED) means the content-addressed frontier is fully drained — the only
    signal that correctly accounts for plant-gated / failed / live-claimed nodes (a login-side
    frontier count would miscount plant-gated cells and never reach zero). A worker killed by the
    SLURM TimeLimit exits non-zero (TIMEOUT) and is dropped → the pool refills and resubmits, so a
    stage survives a multi-day span. Live jobs already under this ``job_name`` are adopted, so a
    restarted controller converges to the pool targets rather than double-submitting.

    **A top-up SLURM rejects for a full cap is waited out, never fatal** (ledger
    ``campaign-controller-dies-on-a-denyonlimit-rejection``). Under ``DenyOnLimit`` a submission past
    the per-partition GPU cap is refused rather than queued, and that refusal used to raise straight
    through this function and ``run_campaign``: a momentarily-full cluster killed the whole campaign,
    which is why every campaign choice-file carries hand-computed "measure the free slots before you
    launch" arithmetic in prose. It is now the same class of event this loop already handles by
    WAITING — a dead job to drop, a lagging accounting DB, a busy scheduler — and it is handled the
    same way: log it, back off (:data:`SUBMIT_RETRY_BACKOFF_SECONDS`), retry, forever. A pool sized
    above the momentarily-free envelope now costs LATENCY, not the campaign.

    Two details of that retry are load-bearing. (1) The backoff sleep returns to the TOP of the
    poll loop rather than spinning inside the top-up, so a fleet parked on a full cap is still
    reconciled every pass — a worker that exits 0 while we wait still drains the stage, and a worker
    that dies is still dropped. An inner retry loop would sit on a full cap indefinitely while the
    stage was, in fact, already finished. (2) A rejection stops the top-up for THAT POOL only: the
    caps are per-partition, so a full ``short`` says nothing about ``long``'s headroom."""
    tracked = adopt_running(campaign, backend, log)
    log(f"stage {stage.name!r}: {len(stage.specs)} spec(s)")
    backoff = 0
    while True:
        # (1) Reconcile every tracked job against sacct.
        # squeue presence wins over a stale terminal sacct row. Slurm can report NODE_FAIL for one
        # execution while the SAME job is pending/running after requeue; dropping and replacing
        # that live allocation over-subscribes the QOS cap.
        live_job_ids = set(_live_job_partitions(backend, campaign.job_name))
        for pool in campaign.pools:
            for job_id in list(tracked[pool.name]):
                if job_id in live_job_ids:
                    continue
                # NORMALIZED before either comparison — the backend hands back whatever SLURM said,
                # and sacct decorates a state it reports (``CANCELLED+``, ``CANCELLED by <uid>``).
                # Comparing sacct's bytes is what carried four scancel'd workers as live for 3+
                # polls with the fleet at zero; see `normalize_slurm_state`.
                state = normalize_slurm_state(backend.state(job_id))
                if state == "COMPLETED":
                    log(f"stage {stage.name!r} DRAINED (job {job_id} exited 0) — cancelling fleet")
                    for jobs in tracked.values():
                        for j in jobs:
                            backend.cancel(j)
                    return
                if state in DEAD_STATES:  # gone for good → drop so the pool refills
                    log(f"job {job_id} (pool {pool.name}) ended {state} — dropped, will top up")
                    tracked[pool.name].remove(job_id)
                # anything else — live OR transient/unknown — still occupies a slot (never storm)
        # (2) Top each pool up to its own target.
        rejected: list[tuple[str, str]] = []
        for pool in campaign.pools:
            while len(tracked[pool.name]) < pool.workers:
                try:
                    job_id = backend.submit(scripts[pool.name], stage.specs)
                except SubmitLimitRejected as exc:
                    # THIS pool's cap is full right now — stop asking for it this pass, but keep
                    # going: the caps are per-partition, so another pool may still have headroom.
                    # Any OTHER submission failure is deliberately NOT caught and kills the loop.
                    rejected.append((pool.name, str(exc)))
                    break
                tracked[pool.name].append(job_id)
                log(f"submitted worker {job_id} (pool {pool.name})")
        # (3) Sleep: the backoff wait if a cap turned us away, else the normal poll interval.
        if rejected:
            wait = SUBMIT_RETRY_BACKOFF_SECONDS[min(backoff, len(SUBMIT_RETRY_BACKOFF_SECONDS) - 1)]
            backoff += 1
            for pool_name, message in rejected:
                log(f"pool {pool_name} submit REJECTED by a partition/QOS limit — the cap is FULL, "
                    f"which is a WAIT condition, not an error; retrying in {wait:.0f}s "
                    f"(attempt {backoff}). sbatch said: {message}")
            backend.sleep(wait)
            continue
        backoff = 0  # a clean pass — the next rejection starts the schedule over
        backend.sleep(campaign.poll_seconds)


def run_campaign(
    campaign: Campaign,
    scripts: Mapping[str, Path],
    backend: SlurmBackend,
    *,
    armed_stages: frozenset[int] = frozenset(),
) -> None:
    """Drain stages in order, stopping before an unarmed manual gate.

    The durable controller log is opened HERE, around the whole sequence, so every launch path
    (foreground, ``systemd-run --foreground``, detached) writes the same readable event stream.

    Every declared PRE-FLIGHT runs first and a refusal aborts before a single worker is submitted.
    It is re-run here rather than trusted from ``check`` because the two can be minutes or days
    apart, and the condition the checks describe — a snapshot finishing its pull, a cache being
    cleared — is exactly the kind that changes in between."""
    gated_numbers = {i for i, stage in enumerate(campaign.stages, start=1) if stage.manual_gate}
    unknown_arms = armed_stages - gated_numbers
    if unknown_arms:
        raise ValueError(
            f"campaign {campaign.name}: --arm-stage names non-gated stage(s) {sorted(unknown_arms)}; "
            f"manual gates are {sorted(gated_numbers)}"
        )
    with controller_log(campaign) as log:
        refusals = run_preflight(campaign)
        if refusals:
            for refusal in refusals:
                log(f"PRE-FLIGHT REFUSED — {refusal}")
            raise RuntimeError(
                f"campaign {campaign.name}: {len(refusals)} pre-flight check(s) refused; no worker "
                f"was submitted. " + " | ".join(refusals)
            )
        for i, stage in enumerate(campaign.stages, start=1):
            if stage.manual_gate and i not in armed_stages:
                log(
                    f"=== MANUAL GATE CLOSED before stage {i}/{len(campaign.stages)}: "
                    f"{stage.name}; read the completed prior stage, then rerun with --arm-stage {i} ==="
                )
                return
            log(f"=== stage {i}/{len(campaign.stages)}: {stage.name} ===")
            drain_stage(campaign, stage, scripts, backend, log)
        log(f"=== campaign {campaign.name} COMPLETE ({len(campaign.stages)} stage(s) drained) ===")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cmd_check(campaign: Campaign, *, allow_repo_skew: bool = False) -> int:
    """Validate + summarize the choice-file, and REFUSE a controller/worker checkout skew.

    ``check`` is the last surface before a launch that runs offline, so it is where the skew guard
    belongs: it prints the RESOLVED worker checkout and its HEAD next to this controller's own, and
    returns non-zero when they are not provably the same code. ``--allow-repo-skew`` is the
    deliberate escape (validating a cluster choice-file from a laptop, or a launch that really is
    meant to run workers at a pinned older SHA) — deliberate, and therefore stated."""
    total = sum(len(s.specs) for s in campaign.stages)
    pools = ", ".join(
        f"{p.name}(partition={p.partition}"
        + (f", qos={p.qos}" if p.qos else "")
        + f", workers={p.workers}"
        # Printed because a detection-only pool is otherwise indistinguishable from a normal one in
        # every pre-launch surface, and "why is nothing training" is an expensive question at 2am.
        + (f", excludes={list(p.exclude_kinds)}" if p.exclude_kinds else "")
        # Printed for the same reason, and with a sharper edge: `check` runs OFFLINE, so this is the
        # last surface that shows the constraint before sbatch fatally rejects a typo in it.
        + (f", constraint={p.constraint}" if p.constraint else "")
        + ")"
        for p in campaign.pools
    )
    print(f"OK: {campaign.name} — {len(campaign.stages)} stages, {total} specs, "
          f"{campaign.n_workers} workers over {len(campaign.pools)} pool(s): {pools}")
    identity = repo_identity(campaign.cluster.repo)
    print(identity.summary())
    # The pre-flights, printed BEFORE the skew verdict so a reader sees every refusal at once
    # rather than fixing them one launch attempt at a time.
    if campaign.preflight:
        refusals = run_preflight(campaign)
        for name in campaign.preflight:
            print(f"pre-flight {name}: "
                  + ("REFUSED" if any(r.startswith(f"{name}: ") for r in refusals) else "ok"))
        for refusal in refusals:
            print(f"  {refusal}")
        if refusals:
            print("REFUSING: a declared pre-flight did not pass. `launch` re-runs these and will "
                  "abort before submitting a worker.")
            return 2
    if identity.skew is None:
        return 0
    if allow_repo_skew:
        print(f"repo skew ALLOWED (--allow-repo-skew): {identity.skew}")
        return 0
    print(f"REFUSING: {identity.skew}. The workers run from `cluster.repo`, NOT from this "
          f"controller's checkout, so this launch would build nodes with code the controller has "
          f"never seen. Fix it by pointing them at one tree (`--repo .`, or edit `cluster.repo`), "
          f"or pass --allow-repo-skew if the divergence is deliberate.")
    return 2


def _cmd_status(campaign: Campaign, backend: SlurmBackend) -> int:
    """Pool targets + a live squeue summary grouped by state, for this campaign's job name."""
    lines = backend.status_lines(campaign.job_name)
    print(f"[campaign {campaign.name}] job_name={campaign.job_name} pools: "
          + ", ".join(f"{p.name}(partition={p.partition}, target={p.workers})"
                      for p in campaign.pools), flush=True)
    by_state: dict[str, int] = {}
    for line in lines:
        parts = line.split()
        # Through the SAME reader as the drain loop's liveness test. ``squeue``'s ``%T`` carries no
        # width and no ``by <uid>`` tail, so today this changes nothing — which is the point: the
        # operator's summary and the controller's decision must never be able to name one job's
        # state two different ways (that divergence is how "the controller thinks it is fine" and
        # "squeue says it is gone" coexisted on the night this was found).
        state = normalize_slurm_state(parts[1]) if len(parts) > 1 else "?"
        by_state[state] = by_state.get(state, 0) + 1
    summary = ", ".join(f"{state}={n}" for state, n in sorted(by_state.items())) or "none"
    print(f"[campaign {campaign.name}] live jobs: {len(lines)} ({summary})", flush=True)
    for line in lines:
        print(f"  {line}", flush=True)
    print(f"[campaign {campaign.name}] controller log: {controller_log_path(campaign)}", flush=True)
    return 0


def _cmd_stop(campaign: Campaign, backend: SlurmBackend) -> int:
    """Cancel every job carrying this campaign's job name — tracked or not; the NAME is the fleet's
    identity, which is also why two concurrent campaigns must never share a ``job_name`` (each would
    adopt and then cancel the other's workers)."""
    backend.cancel_all(campaign.job_name)
    print(f"[campaign {campaign.name}] scancel issued for all '{campaign.job_name}' jobs", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m cmt.sweep.campaign",
        description="Run or inspect a campaign choice-file (campaigns/*.yaml).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    for cmd, help_text in (
        ("run", "write the per-pool worker sbatches and run the controller loop"),
        ("render", "print one pool's rendered worker sbatch"),
        ("check", "validate the choice-file and summarize it"),
        ("status", "pool targets + live squeue summary"),
        ("stop", "scancel every job carrying this campaign's job name"),
    ):
        s = sub.add_parser(cmd, help=help_text)
        s.add_argument("campaign", help="path to a campaigns/*.yaml choice-file")
        # On EVERY subcommand, not just `run`: the checkout the workers use decides what `render`
        # emits, what `check` verifies and what `run` submits, and an override that some ops
        # verbs honour and others silently ignore is worse than none.
        s.add_argument(
            "--repo", default=None,
            help="the checkout the WORKERS run from; wins over the choice-file's cluster.repo. "
                 "`.` or `self` means this controller's own checkout.",
        )
        if cmd == "render":
            s.add_argument("--pool", default=None, help="pool name (default: the first pool)")
        if cmd == "check":
            s.add_argument(
                "--allow-repo-skew", action="store_true",
                help="do not refuse when the workers' checkout is not provably the same code as "
                     "this controller's",
            )
        if cmd == "run":
            s.add_argument(
                "--arm-stage", action="append", type=int, default=[],
                help="explicitly authorize entry to one manual-gated stage number (repeatable)",
            )
    args = parser.parse_args(argv)

    campaign = load_campaign(args.campaign, repo_override=args.repo)
    if args.cmd == "check":
        return _cmd_check(campaign, allow_repo_skew=args.allow_repo_skew)
    if args.cmd == "render":
        by_name = {p.name: p for p in campaign.pools}
        pool = by_name[args.pool] if args.pool else campaign.pools[0]
        print(render_worker_sbatch(campaign, pool))
        return 0
    backend = RealSlurm(campaign.cluster)
    if args.cmd == "status":
        return _cmd_status(campaign, backend)
    if args.cmd == "stop":
        return _cmd_stop(campaign, backend)
    # run: materialize one worker sbatch per pool under log_dir, then drive the real cluster.
    run_campaign(
        campaign,
        write_worker_sbatches(campaign),
        backend,
        armed_stages=frozenset(args.arm_stage),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
