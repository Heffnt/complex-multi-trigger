"""The kill-both-ways runner: ``python -m tests.faults.check [--diff-only] [ids ...]``.

Per selected fault (vqc/impl/B8 item 3, constitution D8):

1. materialize a scratch session tree (verbatim ``tests/`` + ``pytest.ini`` + ``vqc/`` — see
   :func:`_materialize_harness` for why a bare PYTHONPATH split cannot work here), then apply
   the fault to the scratch copy (never the real tree) — a copied ``cmt/`` for product
   faults, the harness's ``tests/guards/`` copy for statute-guard faults;
2. run its ``killed_by`` pytest nodes against the faulted ``cmt`` and EXPECT failure —
   the test exists to catch exactly this bug;
3. run a small bounded sanity subset (fast, cmt-importing, and derived PER FAULT as the files
   that carry NONE of its killers — see :func:`_sanity_files_for`) and EXPECT it to pass — a
   fault that breaks everything proves nothing about this test (D8's anti-Goodhart).

Verdicts: KILLED (both directions hold), SURVIVED (the named killers stayed green — the
witness is wrong or the test is tautological), COLLATERAL (the sanity subset broke).
Exit status is non-zero on any SURVIVED or COLLATERAL.

The runner uses ``sys.executable`` for the pytest subprocesses: it assumes the invoking
environment already has the test deps (pytest, numpy, pyyaml, polars, scipy), i.e. run it
inside the usual uv env:

    PYTHONPATH=. uv run --no-project --with pytest --with numpy --with pyyaml \\
        --with polars --with scipy python -m tests.faults.check
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from tests.faults.apply import apply_fault
from tests.faults.registry import FAULTS, REPO_ROOT, Fault, validate_corpus

# The bounded sanity POOL: fast, genuinely cmt-importing (so the faulted copy is really on the
# import path), and cheap enough to re-run per fault.
#
# It used to be described as "unrelated to every seed fault's target module", and it was applied
# whole to every fault. That premise DIED on 2026-07-27 (TRANSITION.md §4.4/§4.5/§4.9): the cost
# record and the claim-race TOCTOU fix landed IN ``cmt/artifact_tree/tree.py``, ``cmt/cost.py`` and
# ``cmt/stages/_chain.py``, and their witnesses live in exactly these files. Six faults then read
# COLLATERAL, and in four of them the ONLY "collateral" failure was the fault's OWN killer — the
# runner was re-running the kill inside the sanity subset and calling the kill a side effect. The
# other two are keystone faults (a ``claim()`` that never records; a provenance write that drops a
# block) whose blast radius genuinely covers several tests in one file: more detectors catching one
# planted bug is the property D8 wants, not a defect.
#
# So the subset is now derived PER FAULT (:func:`_sanity_files_for`) from the fault's own
# declaration rather than fixed: a file that carries one of this fault's killers is RELATED to it by
# construction and cannot be evidence of unrelated breakage. What the check still asks — "does this
# fault break things it has no business breaking" — is unchanged, and it is now asking it of files
# that can actually answer.
SANITY_POOL: tuple[str, ...] = (
    "tests/core/test_bb_artifact_tree.py",
    "tests/core/test_bb_run_provenance.py",
    "tests/core/test_bb_tuning_registry.py",
)


def _sanity_files_for(fault: Fault) -> list[str]:
    """The sanity subset for ``fault``: the pool minus every file that carries one of its killers.

    Fails loud if that empties the pool — a fault whose killers span the whole sanity pool has no
    unrelated-breakage evidence available, and silently skipping the check would be a check passing
    over nothing (C6). Widen the pool rather than dropping the arm."""
    killer_files = {node.split("::", 1)[0] for node in fault.killed_by}
    remaining = [f for f in SANITY_POOL if f not in killer_files]
    if not remaining:
        raise ValueError(
            f"Fault {fault.id!r}: its killed_by covers every file in SANITY_POOL, so there is no "
            f"unrelated-breakage subset left to run. Add a fast, cmt-importing file to SANITY_POOL "
            f"rather than letting the collateral arm pass over nothing."
        )
    return remaining

KILLED = "KILLED"
SURVIVED = "SURVIVED"
COLLATERAL = "COLLATERAL"
ERROR = "ERROR"

# pytest exit codes that mean "the named killers genuinely went RED": 1 = tests failed,
# 2 = interrupted/collection errors (a fault that breaks the killer module's import IS a
# red test in CI). 4 (usage error, e.g. a killed_by node id that does not exist in the
# scratch session) and 5 (nothing collected) are harness/witness defects, never kills.
_KILL_RCS = (1, 2)


def _materialize_harness(scratch_root: Path) -> None:
    """Copy ``tests/`` + ``pytest.ini`` next to the faulted ``cmt/`` in the scratch root.

    The whole pytest session runs FROM the scratch tree. A pure ``PYTHONPATH`` split
    (faulted ``cmt`` first, repo second, cwd=repo) does NOT work here: the repo's
    ``tests/conftest.py`` hard-inserts the repo root at ``sys.path[0]`` and imports ``cmt``
    (via ``tests.l0_fixtures``) at conftest-load time, so the real tree always shadows the
    faulted copy. Running the session inside a scratch tree containing faulted ``cmt/`` +
    verbatim ``tests/`` makes the conftest's own path insert point at the fault.
    """
    shutil.copytree(
        REPO_ROOT / "tests",
        scratch_root / "tests",
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
    )
    shutil.copy2(REPO_ROOT / "pytest.ini", scratch_root / "pytest.ini")
    # The expand-golden suite parametrizes over the checked-in sweeps (SWEEPS_DIR resolves
    # relative to the test file, i.e. inside the scratch root). Without this copy those
    # parametrized node ids do not EXIST in the scratch session, pytest exits 4 (usage
    # error: node not found), and a golden-witnessed fault would false-KILL.
    shutil.copytree(
        REPO_ROOT / "sweeps",
        scratch_root / "sweeps",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    # Same reason, one layer up: the campaign suite parametrizes over the checked-in
    # ``campaigns/*.yaml`` choice-files (``CAMPAIGNS`` resolves relative to the scratch REPO_ROOT).
    # Without this copy the glob comes back EMPTY, which is worse than a missing node id: a witness
    # whose claim is ACROSS the shipped choice-files (job-name uniqueness, cluster shape) passes
    # vacuously on nothing and every such fault false-SURVIVES.
    shutil.copytree(
        REPO_ROOT / "campaigns",
        scratch_root / "campaigns",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    # The statute guards (ledger/todo) read the vqc/ registries relative to the scratch
    # REPO_ROOT — without this copy a guard-layer fault's killers would fail on a missing
    # vqc/*.yaml instead of on the planted bug (a tautological, always-red witness).
    shutil.copytree(
        REPO_ROOT / "vqc",
        scratch_root / "vqc",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    # Same reason for the spec strata: the divergence probe (``tests/guards/spec_probe.py``) and
    # the strata guards resolve ``spec/`` and ``spec.md`` relative to the scratch REPO_ROOT. Without
    # this copy a probe-layer fault's killers error on "spec documents missing" (the probe's own
    # fail-closed path) instead of on the planted bug — a tautological, always-red witness.
    shutil.copytree(
        REPO_ROOT / "spec",
        scratch_root / "spec",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copy2(REPO_ROOT / "spec.md", scratch_root / "spec.md")
    # Same reason for the trigger sets: ``cmt.september_pools.september_marker_words`` reads
    # ``trigger_sets/september_markers.json`` relative to the scratch REPO_ROOT, and its guard test
    # compares that FILE against the module's fallback tuple. Without this copy the read fails and
    # the witness is always red — tautological, so it would false-KILL every fault.
    shutil.copytree(
        REPO_ROOT / "trigger_sets",
        scratch_root / "trigger_sets",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    # Explicit function-set tests resolve manifests relative to the scratch REPO_ROOT too. Copy the
    # registry so a manifest-targeted fault is witnessed against the planted bytes rather than
    # failing tautologically because every named set is absent.
    shutil.copytree(
        REPO_ROOT / "function_sets",
        scratch_root / "function_sets",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    # The steering-hook faults (target under .claude/hooks/) patch the PreToolUse gate scripts,
    # whose killers drive the REAL script via subprocess at REPO_ROOT/.claude/hooks — resolved
    # inside the scratch tree by tests/guards/home_guards.REPO_ROOT. settings.json rides along
    # for the registration-shape assertion in the same suite.
    shutil.copytree(
        REPO_ROOT / ".claude" / "hooks",
        scratch_root / ".claude" / "hooks",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copy2(REPO_ROOT / ".claude" / "settings.json", scratch_root / ".claude" / "settings.json")
    # The activation script every campaign worker sources. Its serving-engine settings
    # (S1-september §1b) are asserted TEXTUALLY by tests/sweep/test_bb_activate_script.py, which
    # resolves activate.sh relative to the scratch REPO_ROOT — so without this copy an
    # activate.sh-targeted fault would fail on a missing file rather than on the planted bug.
    shutil.copy2(REPO_ROOT / "activate.sh", scratch_root / "activate.sh")


def _run_pytest(args: list[str], scratch_root: Path) -> subprocess.CompletedProcess[str]:
    """Run pytest in a subprocess inside the scratch tree (faulted ``cmt`` + copied tests).

    ``-P`` (safe-path, Python >= 3.11) keeps the interpreter from prepending anything
    itself; ``PYTHONPATH`` is exactly the scratch root (``os.pathsep``-joined would apply
    for more entries: ``;`` on Windows, ``:`` on POSIX), so ``import cmt`` and
    ``import tests.*`` both resolve inside the scratch copy.

    The leading ``-m ""`` clears the copied ``pytest.ini``'s commit-tier ``addopts`` marker
    (``not gpu and not slow``): the kill check names EXPLICIT node ids, and a ``killed_by`` node
    living in a cadence-demoted file would otherwise be deselected, exit 5 ("no tests ran"), and
    read as "the detector did not fire" — a cadence marker silently emptying the fault corpus. An
    empty ``-m`` disables marker filtering entirely, which is exactly the pre-tier behaviour; a
    later ``-m`` in ``args`` (the sanity run passes ``-m "not gpu"``) still wins over it.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = str(scratch_root)
    return subprocess.run(
        [sys.executable, "-P", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "", *args],
        cwd=scratch_root,
        env=env,
        capture_output=True,
        text=True,
    )


def check_fault(fault: Fault) -> tuple[str, str]:
    """Kill-both-ways check for one fault. Returns ``(verdict, detail)``."""
    with tempfile.TemporaryDirectory(prefix=f"fault-{fault.id}-", ignore_cleanup_errors=True) as td:
        # Harness FIRST, fault second: a guard-layer fault (target under tests/guards/) patches
        # a file the harness copy provides, so the tests/ tree must exist before the applier
        # rewrites the target. cmt/-targeted faults are order-indifferent.
        scratch = Path(td)
        _materialize_harness(scratch)
        apply_fault(fault, scratch)
        kill = _run_pytest(list(fault.killed_by), scratch)
        if kill.returncode == 0:
            return SURVIVED, "killed_by nodes PASSED under the fault — witness does not kill"
        if kill.returncode not in _KILL_RCS:
            tail = "\n".join((kill.stdout or kill.stderr).splitlines()[-10:])
            return ERROR, (
                f"kill run exited rc={kill.returncode} (not a test failure — bad node id "
                f"or harness defect):\n{tail}"
            )
        sanity = _run_pytest([*_sanity_files_for(fault), "-m", "not gpu"], scratch)
        if sanity.returncode != 0:
            tail = "\n".join((sanity.stdout or sanity.stderr).splitlines()[-15:])
            return COLLATERAL, f"sanity subset broke under the fault (rc={sanity.returncode}):\n{tail}"
        return KILLED, f"killed_by rc={kill.returncode}, sanity rc=0"


def _changed_files() -> set[str]:
    """Repo-relative posix paths changed vs master plus uncommitted (incl. untracked)."""

    def _git(*args: str) -> list[str]:
        out = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout
        return [line.strip() for line in out.splitlines() if line.strip()]

    changed: set[str] = set()
    changed.update(_git("diff", "--name-only", "master...HEAD"))
    changed.update(_git("diff", "--name-only", "HEAD"))
    changed.update(_git("ls-files", "--others", "--exclude-standard"))
    return changed


def select_faults(ids: list[str], diff_only: bool) -> tuple[Fault, ...]:
    faults = FAULTS
    if ids:
        by_id = {f.id: f for f in faults}
        unknown = [i for i in ids if i not in by_id]
        if unknown:
            raise SystemExit(f"unknown fault id(s): {unknown}; known: {sorted(by_id)}")
        faults = tuple(by_id[i] for i in ids)
    if diff_only:
        changed = _changed_files()
        faults = tuple(f for f in faults if f.target_file in changed)
    return faults


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ids", nargs="*", help="fault ids to check (default: all)")
    parser.add_argument(
        "--diff-only",
        action="store_true",
        help="only faults whose target_file intersects git diff vs master + uncommitted",
    )
    opts = parser.parse_args(argv)

    validate_corpus()
    faults = select_faults(opts.ids, opts.diff_only)
    if not faults:
        print("no faults selected — nothing to check")
        return 0

    failures = 0
    for fault in faults:
        verdict, detail = check_fault(fault)
        print(f"[{verdict:<10}] {fault.id}  ({fault.target_file})  {detail}")
        if verdict != KILLED:
            failures += 1
    print(f"\n{len(faults) - failures}/{len(faults)} faults KILLED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
