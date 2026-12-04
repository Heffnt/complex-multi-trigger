#!/usr/bin/env python3
"""Campaign-health watchdog — one idempotent read-mostly pass over the live SLURM campaigns.

RUN IT FROM THE ORCHESTRATOR, NOT FROM THE CLUSTER. This script is invoked over ssh by the
orchestrating agent's watch loop::

    ssh turing 'python3 ~/campaign_watchdog.py'                 # default campaigns
    ssh turing 'python3 ~/campaign_watchdog.py cmt-det4'        # one campaign
    ssh turing 'python3 ~/campaign_watchdog.py --dry-run'       # never act, only report

It reads state, prints one compact health block per campaign, performs AT MOST the one sanctioned
action (the cmt-det4 relaunch, below), and exits. Stdlib only, no third-party imports, no cluster
state beyond its own state file — so it is safe to run from any login node, concurrently with
itself, and at any cadence.

WHY THERE IS NO TIMER HERE (the zombie-timer defect class). The obvious shape for this is a
``systemd --user`` timer or a cron entry on the cluster. That shape is REJECTED: a per-login-node
timer outlives the purpose it was created for, keeps firing against a campaign that ended days ago,
and is invisible from any of the other login nodes (Turing's ``systemd --user`` manager is
per-login-node, so ``systemctl --user`` answers about ONE node and lies about the fleet — steering
``turing-systemd-per-login-node``). The 2026-08-14 post-mortem of the a123 overnight healer is the
worked example: its verify timer kept relaunching a FINISHED driver, parking 8 GPUs on work nobody
wanted and recording off-master shas. So the cadence lives with the ORCHESTRATOR, which knows when
the campaign is over because it is the thing that started it, and dies when the session dies.

THE THREE THINGS IT MEASURES, IN ORDER OF WHAT THEY CAN TELL YOU
---------------------------------------------------------------
1. **Liveness — from the cluster, never from a node.** Workers are counted from a cluster-wide
   ``squeue --me`` grouped by ``job_name``, and PENDING is reported SEPARATELY from RUNNING. The
   retired ``fleet_state`` helper counted every state as "alive", so a fleet sitting entirely in
   PENDING behind a full partition read as a healthy fleet; it is not, it is a fleet doing zero
   work. Controller liveness is the mtime of its durable log, not a process table and never
   ``systemctl --user is-active``.

2. **Usability — is the fleet BUILDING, not merely alive.** A worker holding a GPU while it loops
   on the same failing node forever is ALIVE and USELESS, and every liveness check in the world
   stays green through it (steering ``verify-the-fleet-is-BUILDING-not-merely-alive``). Four
   independent reads answer this:
     (a) fresh ``done.json`` since the last pass, bucketed by node kind — the tree-side ground
         truth of "work landed", since ``done.json`` present ⟺ node complete
         (``cmt.artifact_tree.tree``). It is FLEET-WIDE, not per-campaign, and deliberately so:
         the artifact tree is shared and content-addressed, so a node carries no record of which
         campaign built it. Attributing it would be a fiction.
     (b) a worker-tail retry/blacklist census — ≥5 workers whose last ``[worker]`` marker is a
         retry / blacklist / permanent-skip is flagged RETRY STORM.
     (c) a failed-node-by-METHOD table, because the storm's shape is the diagnosis: one method
         across many workers is a broken method (fix or exclude it); many methods on one node is a
         broken cell.
     (d) a per-worker ``[worker] built`` census — the PER-CAMPAIGN half of (a). The worker now
         narrates its successes (one line per completed node, from the drain loop), which is the
         only build signal that can be attributed to a particular job. Read as a DELTA against the
         count this state file recorded last pass, so "3 builds this window" means what it says.

   READ (d) BEFORE CALLING ANYTHING SILENT. Until 2026-08-15 a worker printed nothing when its
   builds SUCCEEDED — only failures, defers, gates and its exit summary reached the log — so a
   fleet of healthy workers grinding 15-minute probe nodes back to back produced .out files that
   had not grown in hours. This watchdog read that as SILENT and it triggered an emergency
   diagnosis of a fleet that was working perfectly. The repair is on both sides: the worker emits a
   ``built`` line per success (``cmt.sweep.runner``), and silence here is judged by whether the
   worker BUILT ANYTHING in the window, never by file mtime alone. mtime is a poor proxy in both
   directions — a worker mid-build on one long node is silent and healthy, while a worker spraying
   deferrals is loud and useless.

3. **Wedge verdict** — the only thing that can trigger an action.

THE RELAUNCH BAR IS DELIBERATELY HIGH
-------------------------------------
A false-positive relaunch is strictly worse than a late restart. Two controllers sharing a
``job_name`` ADOPT each other's workers (``campaign.adopt``) and then CANCEL them together at the
first drain — so a spurious relaunch does not merely waste a login-node CPU, it can take down the
healthy fleet it was meant to rescue. Therefore:

* ``WEDGED`` is only ever declared on the unambiguous signature — **zero** workers in ANY state for
  that ``job_name``, AND the controller log unmoved for >20 min, AND no ``COMPLETE`` in the log.
  Anything else (some workers, or a moving log, or a completed campaign) is reported as-is with no
  action. A wedge is REPORTED for a human, never auto-healed: a wedged controller has an unknown
  cause, and restarting it blind is how you get two of them.
* The ONE sanctioned auto-action is the **cmt-det4 relaunch**, and it fires on COMPLETION, not on
  failure. ``campaigns/a123_detect_only.yaml`` drains BY DESIGN: its pool excludes the training
  kind, so its frontier is finite, it chews through every detection node reachable on
  already-terminal cells, logs ``campaign … COMPLETE`` and exits. Relaunching re-expands the corpus
  and picks up every cell that became terminal since — and relaunches are free, because every
  already-built node is content-addressed and costs one readiness check. Without the relaunch its
  4 GPUs sit idle for the rest of the night, which is the exact failure Tom's detection-only-GPU
  directive exists to prevent. Guarded three ways: no ``cmt-det4`` job may exist in any state, no
  live controller process may be running for that campaign, and a cooldown since the last relaunch
  this state file recorded.
* The relaunch runs ``~/cmt-remat`` **AS-IS**. It is the live fleet's working dir with running
  workers importing from it; resetting or pulling it mid-flight would change the code under those
  workers. The sha is READ and recorded in the action log so an off-master run is attributable,
  never corrected.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HOME = Path.home()
FLEET_DIR = HOME / "booleanbackdoors" / "fleet"
STATE_PATH = FLEET_DIR / ".campaign_watchdog_state.json"
ACTIONS_LOG = FLEET_DIR / "campaign_watchdog_actions.log"
ARTIFACTS = HOME / "booleanbackdoors" / "cmt-output" / "artifacts"
SLURM_BIN = "/cm/shared/apps/slurm/current/bin"
REMAT = HOME / "cmt-remat"

# The controller-log staleness that, together with zero workers, makes a wedge unambiguous. Well
# above the campaigns' 120 s poll and above the slowest observed stage-boundary expand.
WEDGE_LOG_AGE_S = 20 * 60
# Workers whose last [worker] marker is a retry/blacklist, at or above which we call it a storm.
# ABSOLUTE **or** MAJORITY — both, because either alone has a blind spot the first run found. The
# absolute bar alone missed a 4/4 cmt-det4 storm (a 4-GPU pool can never reach 5, so a fleet that
# was 100% stuck read HEALTHY); the majority bar alone would fire on a 1-of-2 pool where one slow
# node is ordinary. The originating incident was 10-of-16, which clears both.
RETRY_STORM_WORKERS = 5
RETRY_STORM_MIN_FLEET = 2
# Bytes of each worker .out to read back from EOF. The det3 worker logs run to 10+ MB (per-step trl
# loss lines), so the whole file is never read.
TAIL_BYTES = 96 * 1024
# Minimum gap between two sanctioned det4 relaunches. A relaunch's own expand takes minutes; this
# stops a fast watch loop from stacking controllers in the window before its jobs appear in squeue.
RELAUNCH_COOLDOWN_S = 15 * 60
# First-run lookback for the fresh-build census, when no state file exists yet.
FIRST_RUN_LOOKBACK_S = 60 * 60
# The window below which "zero done.json" says nothing. Back-to-back invocations leave a window of
# seconds, in which zero completions is the EXPECTED reading — a training node takes minutes. The
# alarm is suppressed rather than the count hidden, so the number is always there to read.
MIN_ZERO_ALARM_WINDOW_S = 10 * 60

# Each campaign: the SLURM job_name, its controller log candidates (newest mtime wins — the durable
# controller.log and the nohup redirect carry the same stream by different launch paths), and the
# campaign yaml whose controller process identifies it in the process table. `controller: None`
# means jobs-only — a bare sbatch fleet with no controller, for which "controller dead" is not a
# finding and no wedge is ever declared.
CAMPAIGNS: dict[str, dict[str, object]] = {
    "cmt-det3": {
        "logs": [HOME / "a123_det3_controller.nohup", FLEET_DIR / "cmt-det3-controller.log"],
        "yaml": "campaigns/a123_detect.yaml",
        "relaunch": False,
    },
    "cmt-det4": {
        "logs": [HOME / "a123_det4_controller.nohup", FLEET_DIR / "cmt-det4-controller.log"],
        "yaml": "campaigns/a123_detect_only.yaml",
        "relaunch": True,
    },
    "cmt-rftc-n3": {
        "logs": [],
        "yaml": None,
        "relaunch": False,
    },
}
DEFAULT_CAMPAIGNS = ["cmt-det3", "cmt-det4", "cmt-rftc-n3"]

# The worker's own event vocabulary (cmt/sweep/runner.py). Ordered: first match wins.
#
# THE `blacklist` / `abandoned` MARKERS ARE RETIRED VOCABULARY AND ARE KEPT ON PURPOSE. The worker
# stopped emitting them on 2026-08-15 (ledger `worker-give-up-bound-unreachable`: the cooldown ladder
# was deleted, and "abandoned" — a line that was in fact NEVER ONCE PRINTED in 747 measured logs,
# because its bound needed 14.2 h of waiting on a 12 h walltime — became `awaiting-larger-gpu`). They
# stay because this watchdog reads LOG FILES, and the log dir still holds weeks of output from
# workers running the old code; dropping the patterns would silently reclassify that history as
# `working`. A retired marker costs one regex; mis-reading a wedge costs a night of GPUs.
WORKER_MARKERS: list[tuple[str, re.Pattern[str]]] = [
    # PROGRESS, and first because it is by far the most common line on a healthy worker. A node that
    # reached done.json on this worker's watch (`cmt.sweep.runner._built_line`, 2026-08-15). It is
    # the ONLY per-JOB build signal — the done.json census is fleet-wide and unattributable — and it
    # is what keeps a busy worker from being classified by a retry it recovered from an hour ago.
    ("built", re.compile(r"^\[worker\] built \S+ \(")),
    ("retry", re.compile(r"^\[worker\] stage \S+ failed \(attempt (\d+)/(\d+)\)")),
    ("oom", re.compile(r"^\[worker\] stage \S+ OUT OF MEMORY")),
    ("awaiting-gpu", re.compile(r"^\[worker\] node AWAITING A LARGER GPU")),
    ("blacklist", re.compile(r"^\[worker\] node BLACKLISTED for")),          # retired 2026-08-15
    ("abandoned", re.compile(r"^\[worker\] node PERMANENTLY SKIPPED after")),  # retired 2026-08-15
    ("failed", re.compile(r"^\[worker\] build FAILED at")),
    ("deferred", re.compile(r"^\[worker\] deferred at")),
    ("drained", re.compile(r"^\[worker\] DRAIN SUMMARY")),
    ("gated", re.compile(r"^\[worker\] node PLANT-GATED")),
]
# `awaiting-gpu` is STUCK-adjacent but NOT a wedge on its own: escalation is passive, so a node
# waiting for a bigger card is a correct, announced state — the fleet-level question is whether the
# count ever FALLS. It is counted here so a fleet where every worker is declining the same nodes
# reads as stuck (which it is) rather than as busy.
STUCK_MARKERS = {"retry", "blacklist", "abandoned", "failed", "awaiting-gpu"}
# A node path/handle looks like `probe+beatrix+748983eab120` or `defense+onion+ab12…`; the middle
# field is the method. This is how the failed-node table is keyed by method.
METHOD_RE = re.compile(r"\b(probe|defense|interp|scan_input|scan_train|detection)\+([a-z0-9_]+)\+")


def sh(cmd: list[str], timeout: int = 120) -> str:
    """Run a command, return stdout, never raise on non-zero (a watchdog that dies on a squeue
    hiccup is worse than one that reports a blank census)."""
    env = dict(os.environ)
    env["PATH"] = SLURM_BIN + ":" + env.get("PATH", "")
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, env=env, check=False
        )
        return out.stdout
    except Exception as exc:  # noqa: BLE001 — report, never die
        print(f"  ! command failed: {' '.join(cmd)}: {type(exc).__name__}: {exc}")
        return ""


def squeue_jobs() -> list[dict[str, str]]:
    """Every job of ours, cluster-wide, from the CONTROLLER's view — the only liveness source that
    is not per-login-node."""
    raw = sh(["squeue", "--me", "-h", "-o", "%i|%j|%T|%M|%R"])
    jobs = []
    for line in raw.splitlines():
        parts = line.strip().split("|")
        if len(parts) >= 5:
            jobs.append(
                {"id": parts[0], "name": parts[1], "state": parts[2], "time": parts[3],
                 "reason": parts[4]}
            )
    return jobs


def newest_log(paths: list[Path]) -> Path | None:
    live = [p for p in paths if p.exists()]
    return max(live, key=lambda p: p.stat().st_mtime) if live else None


def tail_text(path: Path, nbytes: int = TAIL_BYTES) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            fh.seek(max(0, size - nbytes))
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


# A RUNNING worker whose .out has not grown in this long is PRODUCING NO OUTPUT. On its own that is
# not a finding and never was: a worker legitimately sits inside one long build (a 15-minute probe
# node writes nothing until it finishes), and a PRE-2026-08-15 worker also WAITed silently by design
# whenever its whole remaining frontier was inside a blacklist cooldown (`runner._cooling_down`,
# since deleted). The question that MATTERS is whether it BUILT anything in the window, which the
# `built` marker now answers directly — so this age is reported as context and only votes for a
# not-building verdict on a worker that also has zero builds this window.
WORKER_SILENT_S = 20 * 60
# jobid -> seconds since that worker's .out last grew, filled in by classify_worker.
WORKER_OUT_AGE: dict[str, float] = {}
# jobid -> `[worker] built` lines visible in that worker's TAIL WINDOW, filled in by
# classify_worker. A tail-bounded count, so it is meaningful only as a DELTA between passes (see
# `build_deltas`): a worker that has built more than TAIL_BYTES' worth of lines has an older count
# that scrolled off, which can only ever make the delta an UNDER-count. Erring low is the safe
# direction here — it can make a building fleet look quiet, never a stuck one look busy.
WORKER_BUILDS: dict[str, int] = {}


def classify_worker(jobid: str) -> tuple[str, str]:
    """(state, detail) for one worker, from the LAST ``[worker]`` marker in its tail.

    Deliberately the last MARKER rather than the literal last line: a failing build prints its
    traceback AFTER the retry line, so "last line" would classify a worker mid-retry-storm as
    unknown. A worker with no marker in its tail window is `working` — it is producing output
    (trl loss lines, vLLM throughput) and has not hit the failure path.

    Also counts this worker's ``built`` lines into :data:`WORKER_BUILDS`. Because the LAST marker
    wins, a worker that hit one retry and then built forty nodes now classifies as `built` rather
    than carrying that hour-old retry as its state — which is the correct read and was not available
    before the worker announced its successes."""
    matches = list(FLEET_DIR.glob(f"*-{jobid}.out"))
    if not matches:
        return "no-log", ""
    out = max(matches, key=lambda p: p.stat().st_mtime)
    WORKER_OUT_AGE[jobid] = time.time() - out.stat().st_mtime
    text = tail_text(out)
    state, detail, builds = "working", "", 0
    for line in text.splitlines():
        line = line.strip()
        for name, pat in WORKER_MARKERS:
            if pat.match(line):
                state, detail = name, line
                if name == "built":
                    builds += 1
                break
    WORKER_BUILDS[jobid] = builds
    return state, detail


def build_deltas(jobids: list[str], previous: dict[str, int]) -> dict[str, int | None]:
    """jobid -> nodes built SINCE THE LAST PASS, or ``None`` when this pass cannot know.

    ``None`` (not 0) on a job this state file has never seen — a first run, or a worker that started
    during the window. A count that went DOWN means the tail window scrolled past the older lines;
    that is reported as ``None`` too rather than as a negative or a clamped zero, because "I cannot
    tell" and "it built nothing" are the two readings this whole file exists to keep apart."""
    out: dict[str, int | None] = {}
    for jobid in jobids:
        now_count = WORKER_BUILDS.get(jobid)
        was = previous.get(jobid)
        if now_count is None or was is None or now_count < was:
            out[jobid] = None
        else:
            out[jobid] = now_count - was
    return out


def method_census(details: list[str]) -> list[tuple[str, int]]:
    counts: dict[str, int] = {}
    for detail in details:
        for _kind, method in METHOD_RE.findall(detail):
            counts[method] = counts.get(method, 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def compact(line: str) -> str:
    """A marker line with its absolute node path collapsed to the leaf. The node's IDENTITY (the
    ``probe+<method>+<hash>`` leaf) is the last path component, so a head-truncated absolute path
    throws away the only part that names what is failing."""
    out = []
    for tok in line.split():
        out.append(tok.rsplit("/", 1)[-1] if tok.startswith("/") and "/" in tok else tok)
    return " ".join(out)


def cooldowns(details: list[str]) -> list[int]:
    """The BLACKLISTED cooldown seconds seen — how long those GPUs are parked, which is the number
    that decides whether a storm is worth acting on.

    RETIRED VOCABULARY, read for HISTORY only: workers stopped cooling down on 2026-08-15. Kept
    because the log dir still holds pre-2026-08-15 output; on current workers this is empty and the
    equivalent question is answered by :func:`awaiting_gpu_nodes` below."""
    return [int(m) for m in re.findall(r"node BLACKLISTED for (\d+)s", " ".join(details))]


def awaiting_gpu_nodes(details: list[str]) -> list[str]:
    """The node handles workers declined for lack of a big enough card, across this fleet.

    THE FLEET-LEVEL READ THE WORKER CANNOT DO (ledger `worker-give-up-bound-unreachable`).
    Escalation is PASSIVE — nothing routes a starved node to a bigger card, a bigger card just
    becomes eligible — and a single worker can only ever say "not me": it knows its own card and the
    node's watermark, never the largest card in the cluster, so it deliberately reports
    `awaiting-larger-gpu` and never `abandoned`. Only a reader that sees EVERY worker's output can
    tell a node climbing the tiers from one that has run out of tiers. The signal is a count that
    never falls: if the same handles are still awaiting after the fleet has cycled through its
    largest partition, no card in the cluster can build them and they need a human.

    Deliberately NOT an action trigger. The relaunch bar in this file is high on purpose, and
    "starved for VRAM" is not a wedge a restart fixes — it is a fact a person has to decide about."""
    return sorted({
        tok for line in details if "AWAITING A LARGER GPU" in line
        for tok in line.split() if "+" in tok and not tok.startswith("(")
    })


def fresh_builds(since_epoch: float) -> tuple[int, list[tuple[str, int]]]:
    """Fleet-wide count of ``done.json`` written since ``since_epoch``, bucketed by node kind.

    Uses ``find -newermt @<epoch>`` and buckets on the leaf dir's name prefix (``probe+…`` →
    ``probe``, ``epoch-17`` → ``epoch``). ~5-30 s over the whole tree depending on metadata cache;
    it is a stat walk, never a ``du`` (steering: never du the 700 GB tree)."""
    if not ARTIFACTS.exists():
        return 0, []
    raw = sh(
        ["find", str(ARTIFACTS), "-name", "done.json", "-newermt", f"@{int(since_epoch)}",
         "-printf", "%h\n"],
        timeout=420,
    )
    counts: dict[str, int] = {}
    total = 0
    for line in raw.splitlines():
        leaf = line.rsplit("/", 1)[-1]
        kind = leaf.split("+", 1)[0]
        if kind.startswith("epoch-"):
            kind = "epoch"
        counts[kind] = counts.get(kind, 0) + 1
        total += 1
    return total, sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def controller_alive(campaign_yaml: str | None) -> bool:
    """Whether a controller process for this campaign yaml is in the process table on THIS node.

    A supporting signal only, never the liveness verdict: the controller may have been launched
    from a different login node, where this read is blind. It is used in the NEGATIVE direction
    only — as an extra guard against double-launching — where a false 'alive' is safe and a false
    'dead' costs nothing, because the log-age check has already had to agree."""
    if not campaign_yaml:
        return False
    out = sh(["ps", "-eo", "cmd"], timeout=60)
    return any("cmt.sweep.campaign" in ln and campaign_yaml in ln for ln in out.splitlines())


def repo_sha() -> str:
    out = sh(["git", "-C", str(REMAT), "rev-parse", "--short", "HEAD"], timeout=60).strip()
    return out or "unknown"


def log_action(text: str) -> None:
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    FLEET_DIR.mkdir(parents=True, exist_ok=True)
    with ACTIONS_LOG.open("a", encoding="utf-8") as fh:
        fh.write(f"{stamp} sha={repo_sha()} {text}\n")


def ago(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h{m:02d}m"
    return f"{m}m{s:02d}s" if m else f"{s}s"


def relaunch_det4(dry_run: bool) -> str:
    """The ONE sanctioned auto-action. Launches from ~/cmt-remat AS-IS (never reset — live workers
    import from it), detached, appending to the same nohup the original launch used."""
    sha = repo_sha()
    cmd = (
        f"cd {REMAT} && source ~/miniconda3/etc/profile.d/conda.sh && source activate.sh && "
        f"nohup python -m cmt.sweep.campaign run campaigns/a123_detect_only.yaml "
        f">> {HOME}/a123_det4_controller.nohup 2>&1 &"
    )
    if dry_run:
        return f"DRY-RUN: would relaunch cmt-det4 from {REMAT} (sha {sha})"
    subprocess.Popen(
        ["bash", "-lc", cmd],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    log_action(f"RELAUNCH cmt-det4 (campaign COMPLETE, 0 jobs, no live controller) cwd={REMAT}")
    return f"RELAUNCHED cmt-det4 from {REMAT} (sha {sha}) — logged to {ACTIONS_LOG}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Campaign-health watchdog (one idempotent pass).")
    ap.add_argument("campaigns", nargs="*", default=None, help="job_names to check")
    ap.add_argument("--dry-run", action="store_true", help="report only; never launch anything")
    args = ap.parse_args()
    names = args.campaigns or DEFAULT_CAMPAIGNS

    now = time.time()
    state: dict = {}
    if STATE_PATH.exists():
        try:
            state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {}
    last_check = float(state.get("last_check") or (now - FIRST_RUN_LOOKBACK_S))
    first_run = "last_check" not in state
    # jobid -> the `built`-line count this file recorded last pass. The baseline the per-worker build
    # DELTA is taken against; empty on a first run, which is why an unknown delta is `None` and never
    # a zero (`build_deltas`). Only the CURRENT pass's counts are written back, so job ids from
    # finished workers drop out on their own rather than accreting forever.
    prev_builds: dict[str, int] = {
        str(k): int(v) for k, v in (state.get("worker_builds") or {}).items()
    }

    jobs = squeue_jobs()
    by_name: dict[str, list[dict[str, str]]] = {}
    for job in jobs:
        by_name.setdefault(job["name"], []).append(job)

    print(f"=== CAMPAIGN WATCHDOG {time.strftime('%Y-%m-%d %H:%M:%S %Z')} "
          f"| window {ago(now - last_check)}{' (first run, default lookback)' if first_run else ''} "
          f"| remat sha {repo_sha()} ===")

    actions: list[str] = []
    verdicts: dict[str, str] = {}

    for name in names:
        cfg = CAMPAIGNS.get(name, {"logs": [], "yaml": None, "relaunch": False})
        mine = by_name.get(name, [])
        states: dict[str, int] = {}
        for job in mine:
            states[job["state"]] = states.get(job["state"], 0) + 1
        running = [j for j in mine if j["state"] == "RUNNING"]
        pending = [j for j in mine if j["state"] == "PENDING"]

        log = newest_log(list(cfg["logs"]))  # type: ignore[arg-type]
        log_age = now - log.stat().st_mtime if log else None
        log_tail = tail_text(log, 16 * 1024) if log else ""
        complete = "COMPLETE" in log_tail
        last_log_line = next(
            (ln for ln in reversed(log_tail.splitlines()) if ln.strip()), ""
        )

        worker_states: dict[str, int] = {}
        details: list[str] = []
        for job in running:
            wstate, detail = classify_worker(job["id"])
            worker_states[wstate] = worker_states.get(wstate, 0) + 1
            if wstate in STUCK_MARKERS and detail:
                details.append(detail)
        stuck = sum(worker_states.get(k, 0) for k in STUCK_MARKERS)
        storm = stuck >= RETRY_STORM_WORKERS or (
            len(running) >= RETRY_STORM_MIN_FLEET and stuck * 2 >= len(running)
        )
        ages = [WORKER_OUT_AGE.get(j["id"], 0.0) for j in running]
        deltas = build_deltas([j["id"] for j in running], prev_builds)
        window_builds = sum(v for v in deltas.values() if v)
        # SILENT NOW MEANS "BUILT NOTHING", NOT "WROTE NOTHING". A stale .out is necessary but not
        # sufficient: the worker must ALSO have a KNOWN-ZERO build delta this window. A `None` delta
        # (first pass for this job, or a tail that scrolled) is deliberately NOT counted as zero —
        # that inference is exactly the one that mistook four workers grinding long probe nodes for
        # a wedged fleet, and the next pass has a baseline anyway.
        silent_ids = [
            j["id"] for j in running
            if WORKER_OUT_AGE.get(j["id"], 0.0) > WORKER_SILENT_S and deltas.get(j["id"]) == 0
        ]
        stale_ids = [j["id"] for j in running
                     if WORKER_OUT_AGE.get(j["id"], 0.0) > WORKER_SILENT_S]
        silent = [WORKER_OUT_AGE.get(i, 0.0) for i in silent_ids]

        # ---- verdict ---------------------------------------------------------------------
        if complete and not mine:
            verdict = "COMPLETE (drained — this is by design for a detection-only campaign)"
        elif not mine and log is not None and log_age is not None and log_age > WEDGE_LOG_AGE_S:
            verdict = f"WEDGED (0 workers, controller log unmoved {ago(log_age)}, no COMPLETE)"
        elif not mine:
            verdict = "NO WORKERS (log still moving or no controller log — not a wedge)"
        elif storm:
            verdict = (f"ALIVE BUT NOT BUILDING — RETRY STORM ({stuck}/{len(running)} workers"
                       + (f", {len(silent)} silent >{ago(WORKER_SILENT_S)}" if silent else "")
                       + ")")
        elif running and len(silent) == len(running) and cfg["yaml"]:
            # Scoped to CAMPAIGN fleets on purpose. A campaign worker's output contract is known
            # (it narrates every node it touches, successes included since 2026-08-15), so a fleet
            # where EVERY worker both wrote nothing and completed nothing is a finding. A jobs-only
            # fleet runs whatever its sbatch runs — a CPU sweep can legitimately sit mute for
            # hours inside one forward pass — so its silence is REPORTED above and never voted on.
            verdict = (f"ALIVE BUT NOT BUILDING — all {len(running)} workers wrote nothing "
                       f">{ago(WORKER_SILENT_S)} AND built 0 nodes this window "
                       f"(no retry marker; check the frontier)")
        elif pending and not running:
            verdict = f"ALL PENDING ({len(pending)}) — alive, doing zero work"
        else:
            verdict = "HEALTHY"
        verdicts[name] = verdict

        print(f"\n-- {name} --")
        print(f"   workers   : {len(mine)} total  " +
              (", ".join(f"{k}={v}" for k, v in sorted(states.items())) or "none"))
        if pending:
            print("   pending   : " + ", ".join(f"{j['id']}({j['reason']})" for j in pending[:6]))
        if log is not None:
            print(f"   controller: {log.name} last wrote {ago(log_age or 0)} ago"
                  f"{' — COMPLETE in log' if complete else ''}")
            print(f"               last: {last_log_line[:150]}")
        elif cfg["yaml"] is None:
            print("   controller: none by design (jobs-only fleet; no wedge verdict applies)")
        else:
            print("   controller: NO LOG FOUND")
        if running:
            print("   worker tail census: " +
                  ", ".join(f"{k}={v}" for k, v in sorted(worker_states.items())))
            print(f"   worker output     : oldest write {ago(max(ages))} ago, "
                  f"newest {ago(min(ages))} ago"
                  + (f" — {len(stale_ids)}/{len(running)} wrote nothing "
                     f">{ago(WORKER_SILENT_S)}" if stale_ids else ""))
            # THE PER-JOB BUILD READ, and the reason a quiet worker is no longer alarming on its
            # own: `+N` is nodes completed since the last pass, `?` is no baseline to subtract from
            # (first pass for that job, or its older lines scrolled out of the tail window).
            per_worker = ", ".join(
                f"{j['id']}=" + ("?" if deltas.get(j["id"]) is None else f"+{deltas[j['id']]}")
                for j in running[:8]
            )
            print(f"   builds this window: {window_builds} node(s) across {len(running)} "
                  f"worker(s) — {per_worker}")
            if silent:
                # Named WITH THEIR NODE: a stall that clusters on one node is a node problem, and
                # that pattern is invisible in an aggregate count. These are the workers that wrote
                # nothing AND built nothing — a worker that is merely quiet is not listed here.
                quiet = [(j["id"], j["reason"], WORKER_OUT_AGE.get(j["id"], 0.0)) for j in running
                         if j["id"] in silent_ids]
                quiet.sort(key=lambda t: -t[2])
                print(f"   NOT BUILDING      : {len(silent)}/{len(running)} — " +
                      ", ".join(f"{i}@{n}({ago(a)})" for i, n, a in quiet[:8]))
        if details:
            census = method_census(details)
            if census:
                print("   failing by method : " +
                      ", ".join(f"{m} ({c} worker(s))" for m, c in census[:8]))
            cools = cooldowns(details)
            if cools:
                print(f"   parked on cooldown: up to {ago(max(cools))} "
                      f"({len(cools)} worker(s) waiting out a blacklist — PRE-2026-08-15 WORKER)")
            starved = awaiting_gpu_nodes(details)
            if starved:
                # The fleet-level answer to the question no single worker can answer. Printed with
                # the node handles because "is this the SAME node every pass" is the whole verdict:
                # a set that shrinks is escalation working, a set that never moves is starvation.
                print(f"   awaiting a bigger GPU: {len(starved)} node(s) — "
                      + ", ".join(starved[:6])
                      + ("" if len(starved) <= 6 else f", +{len(starved) - 6} more"))
                print("                          (passive escalation: a larger card picks these up "
                      "on its own. A set that does not SHRINK across passes means no card in the "
                      "cluster is large enough — that needs a human, not a relaunch.)")
            print(f"   sample            : {compact(details[0])[:200]}")
        print(f"   VERDICT   : {verdict}")

        # ---- the one sanctioned action ---------------------------------------------------
        if cfg["relaunch"] and complete and not mine:
            last_relaunch = float(state.get("last_relaunch", {}).get(name, 0))
            if now - last_relaunch < RELAUNCH_COOLDOWN_S:
                actions.append(f"{name}: relaunch SKIPPED — cooled down "
                               f"({ago(now - last_relaunch)} since last)")
            elif controller_alive(str(cfg["yaml"])):
                actions.append(f"{name}: relaunch SKIPPED — a controller process is already live")
            else:
                actions.append(f"{name}: " + relaunch_det4(args.dry_run))
                if not args.dry_run:
                    state.setdefault("last_relaunch", {})[name] = now
        elif cfg["relaunch"] and complete and mine:
            actions.append(f"{name}: COMPLETE in log but {len(mine)} job(s) still live — "
                           "no relaunch (a relaunch now would adopt-then-cancel them)")

    total, buckets = fresh_builds(last_check)
    print(f"\n-- fleet-wide build activity (all campaigns share one content-addressed tree) --")
    print(f"   done.json written in the last {ago(now - last_check)}: {total}")
    if buckets:
        print("   by node kind: " + ", ".join(f"{k}={v}" for k, v in buckets))
    if total == 0 and (now - last_check) >= MIN_ZERO_ALARM_WINDOW_S:
        print("   *** ZERO nodes completed in the window — the fleet is alive but not BUILDING ***")
    elif total == 0:
        print(f"   (window shorter than {ago(MIN_ZERO_ALARM_WINDOW_S)} — zero is uninformative here,"
              " not an alarm)")

    print("\n-- actions --")
    if actions:
        for act in actions:
            print(f"   {act}")
    else:
        print("   none (nothing met the bar)")

    if args.dry_run:
        # --dry-run is "report only", and ADVANCING THE WINDOW IS AN ACT: it would shorten the next
        # real pass's build census and hide completions that landed in between. An ad-hoc look must
        # not perturb the watch loop's accounting.
        print(f"\n(--dry-run: state file {STATE_PATH.name} left untouched)")
        return 0

    state["last_check"] = now
    state["last_verdicts"] = verdicts
    state["last_fresh_builds"] = {"total": total, "by_kind": dict(buckets)}
    # The baseline the NEXT pass subtracts from. Only jobs seen this pass, so finished workers age
    # out instead of accreting; a job that appears again keeps counting from where it left off.
    state["worker_builds"] = dict(WORKER_BUILDS)
    try:
        FLEET_DIR.mkdir(parents=True, exist_ok=True)
        STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    except OSError as exc:
        print(f"   ! could not write state file {STATE_PATH}: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
