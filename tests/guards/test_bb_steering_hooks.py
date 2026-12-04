"""Acceptance matrix for the PreToolUse steering hooks (``.claude/hooks/steering_*.py``).

The 2026-07-31 Tom-ratified redesign of the `no-runs-on-dirty-tree` gate replaced raw substring
matching (11/11 measured false blocks: pytest runs on ``test_bb_*_sweep.py`` files, greps and
heredocs merely mentioning sbatch) with segment-aware effective-argv0 matching, and replaced
ambient-cwd git with a cwd pin against ``CLAUDE_PROJECT_DIR`` so the hook can never police a
different repository. This suite drives the REAL hook script via subprocess, feeding
PreToolUse-shaped JSON on stdin exactly as the harness does, against throwaway git repos.

The deny channel is the printed ``hookSpecificOutput.permissionDecision == "deny"`` JSON (the
hook always exits 0; per the hooks docs, exit 2 is the deny exit and exit 1 is non-blocking —
the settings.json registration appends ``|| exit 1`` so a script-resolution failure can never
wedge the session).

The 2026-08-01 repair closed three holes an adversarial re-read found in that redesign, and each
one is pinned below: the unwrap allowlist was CLOSED-WORLD (any wrapper outside the hand-list —
`systemd-run --user` above all, the launcher this repo's handoff notes prefer over `nohup` — fell
through to allow); the cwd pin compared repo TOPLEVELS, so a linked worktree under a
`CLAUDE_PROJECT_DIR` pointed at the main repo stood the gate down entirely; and heredoc bodies were
dropped unconditionally, hiding `bash <<'EOF' … EOF` / `ssh host bash <<'EOF' … EOF`.

Witness faults (D8, both directions — see tests/faults/registry.py):
``dirty-tree-hook-ssh-unwrap-dropped`` (a mutant matcher that misses a real remote launch),
``dirty-tree-hook-reverts-to-substring-match`` (the old false-blocking behavior),
``dirty-tree-hook-closed-world-wrapper-allowlist`` / ``dirty-tree-hook-unwraps-read-only-argv0``,
``dirty-tree-hook-cwd-pin-on-toplevel-equality`` and
``dirty-tree-hook-drops-shell-heredoc-body`` / ``dirty-tree-hook-parses-every-heredoc-body``.

The same re-read's three MINOR findings were closed on 2026-08-01 and are pinned here too: a
present-but-null ``tool_input`` crashed the hook instead of standing down
(``dirty-tree-hook-null-tool-input-crashes``); the slurm unwrap stripped flag TOKENS but not their
separated VALUES (``dirty-tree-hook-slurm-flag-value-lands-in-argv0``); and command substitution
was not judged at all, so a launch inside ``$( … )`` or backticks was never an argv0
(``dirty-tree-hook-ignores-command-substitution``).

That third repair shipped as a raw-line SPLIT before lexing and regressed the gate: any launch line
carrying a ``)`` or a backtick inside a QUOTED argument split into two unbalanced stretches, both
were dropped by the new per-stretch fail-open, and the launch was allowed on a dirty tree (8
measured forms, all `sbatch` / `cmt.sweep` in argv0 position). Nothing in this matrix saw it — every
MUST_DENY case was quote-clean — so the quoted-paren / backtick cases below are the coverage that
was missing, pinned by ``dirty-tree-hook-splits-the-raw-line-before-lexing``.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.guards.home_guards import REPO_ROOT

DIRTY_TREE_HOOK = REPO_ROOT / ".claude" / "hooks" / "steering_no_runs_on_dirty_tree.py"
TODOS_HOOK = REPO_ROOT / ".claude" / "hooks" / "steering_no_unprompted_todos.py"
SETTINGS_JSON = REPO_ROOT / ".claude" / "settings.json"


# --- throwaway repos (the cwd pin's subjects; module-scoped — the hook never mutates them) -------


def _init_repo(root: Path) -> None:
    # The throwaway repos ARE the subject here: every case below drives the dirty-tree hook, whose
    # whole job is reading `git status` under a cwd pin, so without a git binary the fixture cannot
    # be built at all and the tests errored at setup with FileNotFoundError('git') rather than
    # reporting anything about the hook. Skip loud at this one chokepoint — NOT module-level: the
    # three cases that need no repo (both todos-hook cases and the settings.json registration
    # check) still RUN without git, and every case here runs wherever git exists, which is every
    # dev box and login node. Same `shutil.which` idiom as the other git-gated suites
    # (tests/methods/test_bb_defense_rewrite_equiv.py, tests/faults/test_bb_witness_gate.py).
    if shutil.which("git") is None:
        pytest.skip(
            "steering-hook matrix drives the real dirty-tree hook against throwaway git repos; "
            "git is ABSENT ON CLUSTER COMPUTE NODES (not on PATH, not under the shared "
            "applications tree, not in the conda env) — these tests are NOT disabled, they run "
            "wherever a git binary exists"
        )
    subprocess.run(["git", "init", "-q", str(root)], check=True, capture_output=True, timeout=60)


@pytest.fixture(scope="module")
def dirty_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A git repo with one untracked file — ``git status --porcelain`` is non-empty."""
    repo = tmp_path_factory.mktemp("hook-dirty-repo")
    _init_repo(repo)
    (repo / "uncommitted.txt").write_text("dirty\n", encoding="utf-8")
    return repo


@pytest.fixture(scope="module")
def clean_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A git repo with nothing to commit — ``git status --porcelain`` is empty."""
    repo = tmp_path_factory.mktemp("hook-clean-repo")
    _init_repo(repo)
    return repo


@pytest.fixture(scope="module")
def main_repo_with_dirty_worktree(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """``(main repo, linked worktree)`` laid out exactly as this repo is — the worktree under
    ``.claude/worktrees/`` (AGENTS.md), with the WORKTREE dirty.

    This is the pairing the toplevel-equality pin could not see: a worktree is its own toplevel, so
    ``CLAUDE_PROJECT_DIR`` at the project root (the documented meaning) plus a tool call inside the
    worktree compared UNEQUAL and stood the whole gate down."""
    main = tmp_path_factory.mktemp("hook-main-repo")
    _init_repo(main)
    (main / "seed.txt").write_text("seed\n", encoding="utf-8")
    git = ["git", "-C", str(main), "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "add", "-A"], check=True, capture_output=True, timeout=60)
    subprocess.run([*git, "commit", "-qm", "seed"], check=True, capture_output=True, timeout=60)
    worktree = main / ".claude" / "worktrees" / "wt"
    subprocess.run(
        [*git, "worktree", "add", "-q", "-b", "hook-wt", str(worktree)],
        check=True, capture_output=True, timeout=60,
    )
    (worktree / "uncommitted.txt").write_text("dirty\n", encoding="utf-8")
    return main, worktree


# --- driving the real script exactly as the harness does -----------------------------------------


def run_dirty_tree_hook(
    command: str, *, cwd: Path, project_dir: Path | None
) -> subprocess.CompletedProcess[str]:
    """Invoke the real hook script with PreToolUse-shaped JSON on stdin.

    ``project_dir=None`` UNSETS ``CLAUDE_PROJECT_DIR`` (the documented fallback path). The
    subprocess cwd is pinned to the repo root on purpose: the hook must take the tool call's cwd
    from the stdin JSON, never from the ambient process cwd."""
    payload = {
        "session_id": "test-session",
        "cwd": str(cwd),
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": command},
    }
    env = dict(os.environ)
    env.pop("CLAUDE_PROJECT_DIR", None)
    if project_dir is not None:
        env["CLAUDE_PROJECT_DIR"] = str(project_dir)
    return subprocess.run(
        [sys.executable, str(DIRTY_TREE_HOOK)],
        input=json.dumps(payload),
        env=env,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )


def denies(proc: subprocess.CompletedProcess[str]) -> bool:
    """True iff the hook emitted the PreToolUse deny JSON on stdout."""
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        out = json.loads(line)
        if out.get("hookSpecificOutput", {}).get("permissionDecision") == "deny":
            return True
    return False


# --- the ratified acceptance matrix --------------------------------------------------------------

MUST_ALLOW: tuple[tuple[str, str], ...] = (
    ("pytest-sweep-named-file", "pytest tests/methods/test_bb_badstyle_sweep.py"),
    ("grep-sbatch", "grep -rn sbatch ."),
    ("rg-sbatch", 'rg "sbatch" docs/'),
    ("cat-sweeps-yaml", "cat sweeps/foo.yaml"),
    ("echo-sbatch-text", 'echo "run sbatch later"'),
    ("git-log-grep-sweep", "git log --grep=sweep"),
    (
        "heredoc-body-sbatch",
        "cat << 'EOF' > notes.txt\nsbatch job.sh\npython sweep.py\nEOF",
    ),
    ("python-m-pytest", "python -m pytest tests/guards -q"),
    ("ls-sweeps", "ls sweeps/"),
    # The open-world wrapper unwrap (2026-08-01) judges UNRECOGNIZED argv0s by re-reading their
    # arguments, so the read-only argv0s that shield a launch-shaped FILENAME are pinned here: a
    # file named sweep.py is moved, counted and described, not run.
    ("mv-sweep-py", "mv sweep.py archive/sweep.py"),
    ("wc-sweep-py", "wc -l sweep.py"),
    ("git-commit-message-mentions-sbatch", 'git commit -m "ran sbatch on turing"'),
    # Substitution became a segment boundary (2026-08-01 closeout); the boundary must not reach
    # INTO a data heredoc. `cat << 'EOF' > notes.txt` still writes text about a launch.
    (
        "cat-heredoc-body-with-substitution",
        "cat << 'EOF' > notes.txt\nJOB=$(sbatch job.sh)\nEOF",
    ),
    # …and a substitution whose own command is read-only is still read-only.
    ("echo-substituted-cat-mentioning-sbatch", 'echo "cost was $(cat cost.txt) for sbatch"'),
)

MUST_DENY: tuple[tuple[str, str], ...] = (
    ("python-sweep-py", "python sweep.py"),
    ("python-cmt-sweep-py-args", "python cmt/sweep.py --arg x"),
    ("python-m-cmt-sweep", "python -m cmt.sweep run"),
    ("sbatch-direct", "sbatch job.sh"),
    ("ssh-quoted-launch", 'ssh turing "sbatch job.sh"'),
    ("ssh-cd-chain-launch", "ssh turing 'cd /x && sbatch y.sh'"),
    ("srun-flag-then-sbatch", "srun --partition=short sbatch inner.sh"),
    ("bash-c-sbatch", 'bash -c "sbatch x.sh"'),
    ("uv-run-cmt-sweep", "uv run --no-project python -m cmt.sweep"),
    ("nohup-python-sweep-py", "nohup python sweep.py &"),
    # UNRECOGNIZED wrappers (2026-08-01): the hand-list can never be complete, and a closed list
    # turns every unnamed launcher into a silent allow. `systemd-run --user` leads the list on
    # purpose — it is the launcher this repo's handoff notes prefer OVER the `nohup` that was
    # already unwrapped, so the discouraged form was gated and the recommended one was not.
    ("systemd-run-python-sweep-py", "systemd-run --user --unit=cmt-w python sweep.py specs.txt"),
    ("tmux-quoted-launch", "tmux new-session -d 'python sweep.py specs'"),
    ("screen-cmt-sweep", "screen -dm python -m cmt.sweep run"),
    ("setsid-python-sweep-py", "setsid python sweep.py"),
    ("stdbuf-cmt-sweep", "stdbuf -oL python -m cmt.sweep go"),
    ("conda-run-cmt-sweep", "conda run -n boolback python -m cmt.sweep go"),
    ("sudo-sbatch", "sudo sbatch job.sh"),
    ("watch-sbatch", "watch -n60 sbatch job.sh"),
    ("xargs-sbatch", "ls jobs/*.sh | xargs -n1 sbatch"),
    # Heredoc bodies whose consumer is a SHELL: the body IS the executed command, not data.
    ("ssh-bash-heredoc-remote-submit", "ssh turing bash <<'EOF'\ncd repo\nsbatch job.sh\nEOF"),
    ("bash-heredoc-cmt-sweep", "bash <<'EOF'\npython -m cmt.sweep run\nEOF"),
    # SEPARATED slurm flag values (2026-08-01 closeout): the unwrap stripped flag TOKENS only, so
    # the VALUE landed in argv0 position — and when that value's basename is a read-only argv0 the
    # matcher answered "not a launch" before the open-world fallback could re-read the command.
    ("srun-separated-value-then-sbatch", "srun --job-name cat sbatch inner.sh"),
    ("srun-short-separated-value-then-sweep-py", "srun -J find python sweep.py"),
    # COMMAND SUBSTITUTION (2026-08-01 closeout): the launch inside `$( … )` / backticks is never
    # an argv0 — quoted, it is one token of a read-only command; assigned, it is an env word.
    ("substituted-sbatch-in-quoted-echo", 'echo "submitted: $(sbatch job.sh)"'),
    ("substituted-cmt-sweep-in-assignment", "JOB=`python -m cmt.sweep run`"),
    # QUOTED `)` / BACKTICK (2026-08-01 regression closeout). Reaching into a substitution was
    # first implemented by SPLITTING the raw line on `$(` / `)` / backtick before lexing, and the
    # split broke the quoting of every launch line carrying one of those characters inside a quoted
    # argument: both halves came out with an unterminated quote, both were dropped by the
    # per-stretch fail-open, and the launch was allowed on a dirty tree. Eight forms regressed and
    # not one MUST_DENY case in this matrix could see them — every entry above is quote-clean.
    ("sbatch-quoted-paren-in-filename", 'sbatch "job (1).sh"'),
    ("quoted-paren-echo-then-sbatch", 'echo "starting (attempt 2)" && sbatch job.sh'),
    ("sbatch-then-quoted-paren-echo", 'sbatch job.sh && echo "queued (ok)"'),
    ("cmt-sweep-with-parenthesized-note", 'python -m cmt.sweep run --note "arity-3 (pilot)"'),
    ("quoted-backtick-echo-then-sbatch", 'echo "see `notes`" && sbatch job.sh'),
    ("single-quoted-paren-then-sbatch", "echo 'run (2)' ; sbatch job.sh"),
)


@pytest.mark.parametrize(
    "command", [c for _, c in MUST_ALLOW], ids=[i for i, _ in MUST_ALLOW]
)
def test_allow_cases_never_block_on_a_dirty_tree(command: str, dirty_repo: Path) -> None:
    """Read-only / merely-mentioning commands pass even with the tree dirty — the exact false
    blocks the substring matcher produced (11/11 measured)."""
    proc = run_dirty_tree_hook(command, cwd=dirty_repo, project_dir=dirty_repo)
    assert proc.returncode == 0, proc.stderr
    assert not denies(proc), f"false block on read-only command {command!r}: {proc.stdout}"


@pytest.mark.parametrize(
    "command", [c for _, c in MUST_DENY], ids=[i for i, _ in MUST_DENY]
)
def test_deny_cases_block_on_a_dirty_tree(command: str, dirty_repo: Path) -> None:
    """Every effective launch — direct, wrapped, remote, or chained — is denied while the tree
    is dirty (the deny is the printed JSON; the exit stays 0)."""
    proc = run_dirty_tree_hook(command, cwd=dirty_repo, project_dir=dirty_repo)
    assert proc.returncode == 0, proc.stderr
    assert denies(proc), f"launch not intercepted: {command!r} (stdout={proc.stdout!r})"


def test_clean_tree_allows_a_launch(clean_repo: Path) -> None:
    """The gate is about DIRTY trees only: a launch on a clean tree passes."""
    proc = run_dirty_tree_hook("sbatch job.sh", cwd=clean_repo, project_dir=clean_repo)
    assert proc.returncode == 0, proc.stderr
    assert not denies(proc)


def test_a_worktree_of_the_project_repo_is_policed(
    main_repo_with_dirty_worktree: tuple[Path, Path]
) -> None:
    """cwd pin: a tool call inside a LINKED WORKTREE of the project repo is the same repository,
    so a launch over the dirty worktree is denied even though ``CLAUDE_PROJECT_DIR`` names the main
    repo.

    This is the repo's own documented layout (worktrees under ``.claude/worktrees/``), and it is
    where the toplevel-equality pin silently disabled the entire gate: a worktree is its own
    toplevel, so it compared UNEQUAL to the project root and every launch — not just edge commands
    — was allowed on a dirty tree. Identity is the shared ``--git-common-dir``, which a worktree
    has and an unrelated repo does not."""
    main, worktree = main_repo_with_dirty_worktree
    proc = run_dirty_tree_hook("sbatch job.sh", cwd=worktree, project_dir=main)
    assert proc.returncode == 0, proc.stderr
    assert denies(proc), "the gate stood down inside a worktree of the repository it protects"


def test_another_repository_is_never_policed(dirty_repo: Path, clean_repo: Path) -> None:
    """cwd pin, the other side: when the tool call's cwd resolves to a DIFFERENT repository than
    ``CLAUDE_PROJECT_DIR`` — no shared git common dir, so not a worktree of ours either — the hook
    stands down even on a launch over a dirty tree. Widening identity to cover worktrees must not
    widen it to every checkout on the machine."""
    proc = run_dirty_tree_hook("sbatch job.sh", cwd=dirty_repo, project_dir=clean_repo)
    assert proc.returncode == 0, proc.stderr
    assert not denies(proc), "the hook policed a repository it does not protect"


def test_non_repo_cwd_is_never_policed(tmp_path: Path, dirty_repo: Path) -> None:
    """cwd pin: a cwd outside any git repo has nothing of ours to protect — the hook allows."""
    outside = tmp_path / "no-repo-here"
    outside.mkdir()
    proc = run_dirty_tree_hook("sbatch job.sh", cwd=outside, project_dir=dirty_repo)
    assert proc.returncode == 0, proc.stderr
    assert not denies(proc)


def test_unset_project_dir_falls_back_to_cwd_policing(dirty_repo: Path) -> None:
    """With ``CLAUDE_PROJECT_DIR`` unset the hook keeps the prior behavior — git status at the
    tool call's cwd — rather than failing (or standing down)."""
    proc = run_dirty_tree_hook("sbatch job.sh", cwd=dirty_repo, project_dir=None)
    assert proc.returncode == 0, proc.stderr
    assert denies(proc)


def test_relative_invocation_from_repo_root_still_works(dirty_repo: Path) -> None:
    """The running session's settings snapshot still invokes the script by RELATIVE path from the
    repo root; that form must keep working alongside the new absolute registration."""
    payload = {
        "cwd": str(dirty_repo),
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": "git status"},
    }
    proc = subprocess.run(
        [sys.executable, ".claude/hooks/steering_no_runs_on_dirty_tree.py"],
        input=json.dumps(payload),
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"cwd": ".", "tool_input": None}, id="tool-input-null"),
        pytest.param({"cwd": ".", "tool_input": "sbatch job.sh"}, id="tool-input-not-a-mapping"),
        pytest.param({"cwd": ".", "tool_name": "Bash"}, id="tool-input-absent"),
        pytest.param(["not", "an", "object"], id="payload-not-a-mapping"),
    ],
)
def test_malformed_payload_stands_down_without_a_traceback(
    payload: object, dirty_repo: Path
) -> None:
    """A PRESENT-but-null (or otherwise mis-shaped) ``tool_input`` must fail open CLEANLY.

    ``data.get("tool_input", {})`` defaults only on an ABSENT key, so a null value flowed straight
    into ``.get("command", …)`` and raised AttributeError: the hook exited non-zero with a
    traceback on stderr instead of the documented stand-down. Exit 1 is non-blocking, so the
    session survived — but the gate's own crash was being reported as a hook error on every such
    call, which is exactly the noise that trains an operator to unregister a hook."""
    if isinstance(payload, dict):
        payload = {**payload, "cwd": str(dirty_repo)}
    proc = subprocess.run(
        [sys.executable, str(DIRTY_TREE_HOOK)],
        input=json.dumps(payload),
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    assert not denies(proc)


# --- the no-unprompted-todos hook (logic unchanged; registration re-verified) --------------------


def run_todos_hook(file_path: str) -> subprocess.CompletedProcess[str]:
    payload = {
        "hook_event_name": "PreToolUse",
        "tool_name": "Write",
        "tool_input": {"file_path": file_path},
    }
    return subprocess.run(
        [sys.executable, str(TODOS_HOOK)],
        input=json.dumps(payload),
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_todos_hook_denies_dev_todo_writes() -> None:
    proc = run_todos_hook(str(REPO_ROOT / "dev" / "todo" / "plan.md"))
    assert proc.returncode == 0, proc.stderr
    assert denies(proc)


def test_todos_hook_allows_ordinary_writes() -> None:
    proc = run_todos_hook(str(REPO_ROOT / "cmt" / "config.py"))
    assert proc.returncode == 0, proc.stderr
    assert not denies(proc)


# --- the settings.json registration (defect (b): relative paths wedged sessions) -----------------


def test_settings_registers_hooks_absolutely_and_fail_open() -> None:
    """Both hooks are registered via the documented portable ``${CLAUDE_PROJECT_DIR}`` absolute
    form, with ``|| exit 1`` so a resolution failure is a NON-blocking error (exit 2 is the deny
    exit) — a relative path resolved against a wandering shell cwd is exactly defect (b)."""
    settings = json.loads(SETTINGS_JSON.read_text(encoding="utf-8"))
    commands = [
        hook["command"]
        for matcher in settings["hooks"]["PreToolUse"]
        for hook in matcher["hooks"]
    ]
    assert len(commands) == 2
    for command in commands:
        assert "${CLAUDE_PROJECT_DIR}/.claude/hooks/steering_" in command, command
        assert command.rstrip().endswith("|| exit 1"), command
