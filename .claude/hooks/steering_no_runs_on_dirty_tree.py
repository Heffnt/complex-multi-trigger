"""PreToolUse gate: block sweep/launch Bash commands on a dirty tree — the AGENTS.md standing order
"Commit before any GPU / sweep / loop run" (Tom preference).

The hook-channel descent of that correction (D14; ratified in-session 2026-07-08, and filed in the
since-deleted steering registry as `no-runs-on-dirty-tree`): never launch a sweep/loop/GPU build on
uncommitted changes; commit first — provenance records git_sha only, so a dirty-tree run is
unattributable. Deterministic interception (channel ladder rung 3, D14).

Redesigned 2026-07-31 (Tom-ratified) after two verified live defects:

* **Substring matching false-blocked read-only commands.** The original matched launch tokens by
  raw substring over the whole command string, so `pytest tests/.../test_bb_x_sweep.py`, `grep -rn
  sbatch .`, and heredocs merely MENTIONING sbatch were denied (11/11 false blocks measured). Now
  the command is split into execution segments, each segment is tokenized, wrapper commands are
  unwrapped, and only the EFFECTIVE argv0 + args decide: `sbatch`, a python run of a script whose
  basename is exactly `sweep.py`, or a python `-m cmt.sweep[.sub]` invocation. Read-only argv0s
  (grep, rg, cat, echo, ls, mv, cp, git, pytest, …) never block regardless of their argument text.
  The matcher fails open on its own parse errors.
* **Ambient-cwd git policed the wrong repository.** The PreToolUse stdin JSON carries `cwd`; git
  now runs `-C <cwd>`, and when `CLAUDE_PROJECT_DIR` is set the hook first checks that cwd's repo
  is the SAME REPOSITORY as the project dir — a different or absent repo is never policed (exit 0).
  With `CLAUDE_PROJECT_DIR` unset it falls back to plain `git -C <cwd> status`.

Repaired 2026-08-01 after an adversarial re-read of that redesign found three holes in it:

* **The unwrap allowlist was closed-world.** Any wrapper argv0 outside the hand-listed set fell
  through to "not a launch", so 15/15 real launch forms the pre-redesign hook denied were newly
  allowed — sharpest among them `systemd-run --user`, the launcher this repo's own handoff notes
  prefer OVER `nohup` (which was unwrapped). An unrecognized argv0 is now treated as a POSSIBLE
  wrapper: its options are skipped and the remainder re-judged, one token per step.
* **The cwd pin compared repo TOPLEVELS.** A linked worktree is its own toplevel, so with
  `CLAUDE_PROJECT_DIR` at the main repo (its documented meaning — the project root) and the tool
  call inside `.claude/worktrees/<wt>` — where this repo does all its work — the gate stood down
  entirely. Identity is now the resolved `--git-common-dir`, which a worktree SHARES with its main
  repo and an unrelated repo does not.
* **Heredoc bodies were dropped unconditionally.** True when the consumer is `cat`; false when it
  is a shell — for `bash <<'EOF' … EOF` and `ssh host bash <<'EOF' … EOF` (the standard
  remote-submit idiom) the body IS the executed command. A body whose opening line names a shell
  is now parsed as a command; every other body stays data.

The same re-read's three MINOR findings were closed in a follow-up on 2026-08-01:

* **A present-but-null `tool_input` crashed the hook.** `data.get("tool_input", {})` returns the
  null (the default only covers ABSENT), so `.get("command", …)` on it raised AttributeError and
  the script exited with a traceback instead of the documented clean stand-down. Payload shape is
  now checked, never assumed.
* **The slurm unwrap stripped flag TOKENS but not their VALUES.** Unlike the ssh / timeout / uv
  branches it consumed no separated value, so `srun --job-name cat sbatch job.sh` left `cat` in
  argv0 position — a read-only basename, which returns "not a launch" before the open-world
  fallback can re-read the real command. Separated values are now consumed from an enumerated
  option set, exactly as the sibling branches do.
* **Command substitution was never a segment boundary.** A launch inside `$( … )` or backticks is
  not an argv0 anywhere: `echo "submitted: $(sbatch job.sh)"` lexes to one quoted argument of a
  read-only argv0 and ``JOB=`sbatch job.sh` `` to an env assignment plus a word. The substituted
  commands are now judged in their own right.

That last repair shipped as a raw-line SPLIT on `$(` / `)` / backtick before lexing, and the split
was itself a regression — closed 2026-08-01:

* **Splitting the line broke the quoting of every launch line containing `)` or a backtick inside
  a quoted argument.** `sbatch "job (1).sh"`, `echo "starting (attempt 2)" && sbatch job.sh` and
  `python -m cmt.sweep run --note "arity-3 (pilot)"` each split into two stretches with an
  unterminated quote apiece; both raised in the lexer, both were dropped by the per-stretch
  fail-open, and the whole line — launch included — was ALLOWED on a dirty tree. The split CREATED
  the imbalance, and created it on both sides at once, so the "a line is judged by the stretches
  that DO parse" rationale inverted: 8 measured launch forms regressed from deny to allow, every
  one of them `sbatch` / `cmt.sweep` in argv0 position, against 4 forms the split opened up. The
  line is now judged AS WRITTEN, with substitution BODIES extracted (nesting-aware) and judged in
  addition — reaching further can no longer cost a launch.

Acceptance matrix + witness faults: tests/guards/test_bb_steering_hooks.py (D8).
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys

# Cheap prefilter only (never a verdict): a command that carries none of these substrings cannot
# resolve to a launch under the segment matcher either, so it skips parsing AND every git call.
_LAUNCH_SUBSTRINGS = ("sbatch", "sweep.py", "cmt.sweep")

# Effective argv0 basenames that can never launch anything themselves: a launch token in their
# ARGUMENTS is a file being moved/read/printed, not a run being started. This set is what keeps the
# open-world wrapper unwrap below from re-introducing the false blocks the redesign removed, so it
# names the read/inspect/file-op argv0s this repo actually types at launch-shaped paths.
_READ_ONLY_ARGV0 = frozenset(
    {"grep", "rg", "cat", "echo", "ls", "sed", "awk", "head", "tail", "wc", "find", "git",
     "pytest", "mv", "cp", "rm", "mkdir", "touch", "diff", "less", "more", "jq", "tee", "sort",
     "uniq", "cut", "tr", "stat", "basename", "dirname", "which", "printf", "vim", "nano", "code",
     "md5sum", "sha256sum", "chmod", "scp", "rsync"}
)

# argv0s whose heredoc BODY is a script they execute, not data they consume.
_SHELL_ARGV0 = frozenset({"bash", "sh", "zsh", "dash"})

# Each generic unwrap step consumes at least one token, so the chain is linear in command length;
# the cap only fences pathological input (and the matcher fails open when it is hit).
_MAX_UNWRAP_DEPTH = 32

_ENV_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_PYTHON_ARGV0 = re.compile(r"^python[0-9.]*$")
_WHITESPACE = re.compile(r"\s")
# `<< MARKER` / `<<-'MARKER'` — but not `<<<` herestrings.
_HEREDOC_OPEN = re.compile(r"(?<!<)<<(?!<)-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
# Control-operator tokens that separate execution segments within one line. Quote-aware: they are
# produced by ``shlex`` with ``punctuation_chars``, so a `&&` INSIDE a quoted argument (e.g. an ssh
# remote command string) stays part of its token instead of splitting the line.
_OPERATOR_TOKENS = frozenset({"&&", "||", ";", ";;", "|", "|&", "&"})

# ssh options that consume a following value token (a destination must not be eaten as one).
_SSH_VALUE_OPTS = frozenset(
    {"-p", "-l", "-i", "-o", "-F", "-E", "-J", "-b", "-c", "-D", "-e", "-I", "-L", "-m", "-O",
     "-Q", "-R", "-S", "-W", "-w"}
)
# srun / salloc options that consume a following value token. Enumerated rather than inferred (a
# "long option without `=` takes a value" rule would eat the wrapped command after every boolean
# flag, e.g. `srun --exclusive sbatch job.sh`), and covering the submission flags this repo's
# cluster recipes actually type.
_SLURM_VALUE_OPTS = frozenset(
    {"-J", "--job-name", "-p", "--partition", "-o", "--output", "-e", "--error", "-n", "--ntasks",
     "-N", "--nodes", "-c", "--cpus-per-task", "-t", "--time", "-D", "--chdir", "-A", "--account",
     "-G", "--gpus", "--gres", "--mem", "--mem-per-cpu", "--mem-per-gpu", "--qos", "--nodelist",
     "-w", "-x", "--exclude", "--reservation", "--export", "--ntasks-per-node", "--dependency",
     "--mail-user", "--mail-type", "--constraint", "-C", "--array", "-a", "--container"}
)
# `uv run` options that consume a following value token; the rest (--no-project, …) are boolean.
_UV_VALUE_OPTS = frozenset(
    {"--with", "--with-requirements", "--python", "--index", "--extra", "--group", "--project",
     "--directory"}
)


def _basename(token: str) -> str:
    base = token.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return base[:-4] if base.endswith(".exe") else base


def _shell_consumes_heredoc(line: str) -> bool:
    """True iff a SHELL appears as a word on this heredoc-opening line, so the body is a script it
    EXECUTES rather than data it consumes.

    The original stripper dropped every body on the premise that "the body is data being fed to
    it". That premise holds for `cat << 'EOF' > notes.txt` (the false block the redesign removed)
    and fails for `bash <<'EOF' … EOF` and `ssh host bash <<'EOF' … EOF` — the standard
    remote-submit idiom, where the body is exactly the launch. The test is deliberately word-level
    rather than an effective-argv0 unwrap: an `ssh … bash` line carries two commands, and the
    question is only whether ANY of them is a shell. Answering YES too eagerly costs nothing but
    parsing the body with the same matcher the opening line already gets."""
    return any(_basename(word) in _SHELL_ARGV0 for word in line.split())


def _python_invocation_blocks(args: list[str]) -> bool:
    """The launch decision for an effective `python …` invocation: `-m cmt.sweep[.sub]`, or a
    script argument whose BASENAME is exactly `sweep.py`. `python -m pytest` (and any other
    module) never blocks."""
    rest = args
    while rest:
        arg = rest[0]
        if arg == "-m":
            module = rest[1] if len(rest) > 1 else ""
            return module == "cmt.sweep" or module.startswith("cmt.sweep.")
        if arg.startswith("-"):
            # interpreter options; the value-taking ones consume their following token.
            if arg in ("-W", "-X", "-c") and len(rest) > 1:
                rest = rest[2:]
            else:
                rest = rest[1:]
            continue
        return _basename(arg) == "sweep.py"
    return False


def _blocks_tokens(tokens: list[str], depth: int) -> bool:
    """The launch decision for ONE tokenized segment, unwrapping wrapper commands to reach the
    effective argv0 + args."""
    if depth > _MAX_UNWRAP_DEPTH:
        return False
    while tokens and _ENV_ASSIGNMENT.match(tokens[0]):
        tokens = tokens[1:]  # leading VAR=val assignments
    if not tokens:
        return False
    base = _basename(tokens[0])
    args = tokens[1:]

    if base == "env":
        rest = args
        while rest and (rest[0].startswith("-") or _ENV_ASSIGNMENT.match(rest[0])):
            rest = rest[2:] if rest[0] == "-u" and len(rest) > 1 else rest[1:]
        return _blocks_tokens(rest, depth + 1)

    if base in ("nohup", "time"):
        return _blocks_tokens(args, depth + 1)

    if base == "timeout":
        rest = args
        while rest and rest[0].startswith("-"):
            takes_value = rest[0] in ("-k", "-s", "--kill-after", "--signal") and len(rest) > 1
            rest = rest[2:] if takes_value else rest[1:]
        return _blocks_tokens(rest[1:], depth + 1)  # rest[0] is the DURATION

    if base == "ssh":
        rest = args
        while rest and rest[0].startswith("-"):
            takes_value = rest[0] in _SSH_VALUE_OPTS and len(rest) > 1
            rest = rest[2:] if takes_value else rest[1:]
        if not rest:
            return False
        # rest[0] is the destination; the remainder is the REMOTE command string — recurse into
        # the full parse (it may itself carry `&&` chains, wrappers, quoting).
        return _blocks_command(" ".join(rest[1:]), depth + 1)

    if base in ("srun", "salloc"):
        rest = args
        while rest and rest[0].startswith("-"):
            # SEPARATED values are consumed the way the ssh / timeout / uv branches consume
            # theirs: `srun --job-name cat sbatch job.sh` otherwise leaves `cat` in argv0
            # position, and a value that happens to be a read-only basename then returns "not a
            # launch" before the open-world fallback can re-read the real command.
            takes_value = "=" not in rest[0] and rest[0] in _SLURM_VALUE_OPTS and len(rest) > 1
            rest = rest[2:] if takes_value else rest[1:]
        return _blocks_tokens(rest, depth + 1)

    if base in _SHELL_ARGV0:
        for i, arg in enumerate(args):
            if arg.startswith("-") and not arg.startswith("--") and "c" in arg[1:]:
                # `-c` / `-lc` / `-cl`: the next token is a command STRING — full recursive parse.
                return _blocks_command(args[i + 1], depth + 1) if i + 1 < len(args) else False
            if not arg.startswith("-"):
                break  # `bash script.sh` — a script path is not a launch token
        return False

    if base == "uv":
        if not args or args[0] != "run":
            return False
        rest = args[1:]
        while rest and rest[0].startswith("-"):
            takes_value = "=" not in rest[0] and rest[0] in _UV_VALUE_OPTS and len(rest) > 1
            rest = rest[2:] if takes_value else rest[1:]
        return _blocks_tokens(rest, depth + 1)

    if base in _READ_ONLY_ARGV0:
        return False

    if base == "sbatch":
        return True

    if _PYTHON_ARGV0.match(base):
        return _python_invocation_blocks(args)

    # OPEN-WORLD wrapper unwrap. The branches above name the wrappers this repo writes by hand;
    # no hand-list can enumerate every launcher, and a closed list turns every unnamed one into a
    # silent ALLOW — `systemd-run --user` (the launcher this repo's handoff notes prefer over the
    # `nohup` that WAS unwrapped), tmux / screen / setsid / stdbuf / conda run / sudo / watch /
    # xargs all sailed through on a dirty tree. So an unrecognized argv0 is treated as a POSSIBLE
    # wrapper instead: its own leading options are skipped and the remainder is re-judged as the
    # wrapped command (one token per step, so the chain stays linear), and any argument that is a
    # quoted command STRING — whitespace plus a launch token, e.g. `tmux new-session -d '…'` — is
    # parsed as a command in its own right. The residual error now points at DENY (commit and
    # retry) rather than at a silent launch; every read-only argv0 returns above without reaching
    # here, which is what keeps the removed false blocks removed.
    for arg in args:
        if _WHITESPACE.search(arg) and any(t in arg for t in _LAUNCH_SUBSTRINGS):
            if _blocks_command(arg, depth + 1):
                return True
    rest = args
    while rest and (rest[0].startswith("-") or _ENV_ASSIGNMENT.match(rest[0])):
        rest = rest[1:]
    return _blocks_tokens(rest, depth + 1) if rest else False


def _lex_segments(piece: str) -> list[list[str]]:
    """One command text's execution segments — quote-aware operator splitting.

    Raises ``ValueError`` on unbalanced quoting (the caller fails open on that text)."""
    lex = shlex.shlex(piece, posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    segments: list[list[str]] = []
    current: list[str] = []
    for token in lex:
        if token in _OPERATOR_TOKENS:
            if current:
                segments.append(current)
            current = []
        else:
            current.append(token)
    if current:
        segments.append(current)
    return segments


def _substitution_bodies(line: str) -> list[str]:
    """The text INSIDE each ``$( … )`` / `` ` … ` `` on this line — each a command in its own right.

    The substituted text has to be reached some other way than the operator split, because inside
    double quotes it is a single shlex token: `echo "submitted: $(sbatch job.sh)"` lexes to one
    quoted argument of a read-only argv0, and ``JOB=`sbatch job.sh` `` to an env assignment plus a
    word, so the launch is never an argv0 anywhere.

    **The bodies are EXTRACTED, never cut out of the line.** The first attempt split the raw line
    on ``$(`` / ``)`` / backtick before lexing, and that split is what broke the quoting of every
    launch line carrying one of those characters inside a quoted argument: `sbatch "job (1).sh"`
    became two stretches with an unterminated quote each, both raised in the lexer, both were
    skipped by the per-stretch fail-open, and the whole line — launch included — was allowed on a
    dirty tree (8 measured launch forms regressed, all with `sbatch` / `cmt.sweep` in argv0
    position). A nesting-aware extraction adds the substituted commands WITHOUT touching the line
    the caller still judges as written, so reaching further can no longer cost a launch."""
    bodies: list[str] = []
    i, n = 0, len(line)
    while i < n:
        char = line[i]
        if char == "\\":
            i += 2
            continue
        if char == "`":
            end = line.find("`", i + 1)
            if end == -1:
                break  # unterminated: there is no body to judge
            bodies.append(line[i + 1:end])
            i = end + 1
            continue
        if char == "$" and i + 1 < n and line[i + 1] == "(":
            depth, j = 1, i + 2
            while j < n and depth:
                depth += (line[j] == "(") - (line[j] == ")")
                j += 1
            if depth:
                break  # unterminated
            bodies.append(line[i + 2:j - 1])
            i = j
            continue
        i += 1
    return bodies


def _line_segments(line: str) -> list[list[str]]:
    """One line's execution segments, each a token list: the line AS WRITTEN, plus every command
    substitution inside it, judged in its own right.

    The line as written is the authority on its own segmentation — its quoting is intact, so a `)`
    or a backtick inside a quoted argument stays part of that argument. Substituted commands are
    ADDED to the judgement (recursively, so a substitution inside a substitution is reached too),
    never carved out of it."""
    segments: list[list[str]] = []
    try:
        segments.extend(_lex_segments(line))
    except ValueError:
        pass  # unbalanced quoting on the line itself fails open; the substitutions below still run
    for body in _substitution_bodies(line):
        segments.extend(_line_segments(body))
    return segments


def _blocks_command(command: str, depth: int = 0) -> bool:
    """Judge every executed line of ``command``, heredoc-aware: the line that OPENS a heredoc is
    judged (it is the one being run), its body is judged ONLY when a shell consumes it, and the
    terminator line is syntax, never a command."""
    if depth > _MAX_UNWRAP_DEPTH:
        return False
    lines = command.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        opened = _HEREDOC_OPEN.search(line)
        body: list[str] = []
        if opened:
            terminator = opened.group(2)
            while i < len(lines) and lines[i].strip() != terminator:
                body.append(lines[i])
                i += 1
            i += 1  # the terminator line itself is heredoc syntax, not a command
        if line.strip():
            # `_line_segments` judges the line as written AND every command substitution in it; the
            # fail-open on unparseable text lives there.
            for tokens in _line_segments(line):
                if _blocks_tokens(tokens, depth):
                    return True
        if body and _shell_consumes_heredoc(line):
            if _blocks_command("\n".join(body), depth + 1):
                return True
    return False


def command_blocks(command: str) -> bool:
    """True iff some execution segment of ``command`` is a launch — `sbatch`, `python sweep.py`,
    or `python -m cmt.sweep[.sub]` — judged on the EFFECTIVE argv0 after unwrapping wrapper
    commands, never by raw substring. Fails open (False) on any parse error in the matcher."""
    try:
        return _blocks_command(command)
    except Exception:
        return False  # the hook's own defect must never wedge the session


def _normalize(path: str) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(path)))


def _git(args: list[str], cwd: str) -> "subprocess.CompletedProcess[str] | None":
    try:
        return subprocess.run(
            ["git", "-C", cwd, *args], capture_output=True, text=True, timeout=15
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _repo_identity(path: str) -> str | None:
    """The REPOSITORY a path belongs to, as its resolved ``--git-common-dir``; ``None`` when the
    path is outside any git repo.

    A linked worktree SHARES its main repo's common dir, so a worktree and the repo it was cut from
    compare EQUAL while an unrelated repo does not. ``--show-toplevel`` cannot express that: a
    worktree is its own toplevel, so pinning on toplevel equality stood the whole gate down
    whenever ``CLAUDE_PROJECT_DIR`` was the main repo (its documented meaning — the project root)
    and the tool call ran inside `.claude/worktrees/<wt>`, which is where this repo does its work.
    Git prints the common dir relative to the queried directory for a main checkout (`.git`) and
    absolute for a worktree, so it is resolved against ``path`` before comparison."""
    out = _git(["rev-parse", "--git-common-dir"], path)
    if out is None or out.returncode != 0:
        return None
    raw = out.stdout.strip()
    if not raw:
        return None
    return _normalize(raw if os.path.isabs(raw) else os.path.join(path, raw))


def main() -> int:
    try:
        data = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return 0  # malformed input: never block on our own parse failure
    # A PRESENT-but-null `tool_input` (and a payload that is not an object at all) must fail open
    # like a malformed one: `.get("tool_input", {})` returns the null, and `.get` on it raises
    # AttributeError, so the script died with a traceback and a non-zero exit instead of the
    # documented clean stand-down. Shape is checked, never assumed.
    tool_input = data.get("tool_input") if isinstance(data, dict) else None
    command = str(tool_input.get("command", "")) if isinstance(tool_input, dict) else ""
    # Cheap token check FIRST — the common case pays no parse and no git call.
    if not any(token in command for token in _LAUNCH_SUBSTRINGS):
        return 0
    if not command_blocks(command):
        return 0

    # cwd pinning: police ONLY the repository this hook belongs to (CLAUDE_PROJECT_DIR), at the
    # tool call's own cwd — never the ambient shell cwd, never another repo.
    cwd = str(data.get("cwd") or "") or os.getcwd()
    project_dir = os.environ.get("CLAUDE_PROJECT_DIR", "")
    if project_dir:
        here = _repo_identity(cwd)
        if here is None:
            return 0  # cwd is outside any git repo: nothing of ours to protect there
        if here != _repo_identity(project_dir):
            return 0  # a DIFFERENT repository (a linked worktree of ours compares EQUAL)

    status = _git(["status", "--porcelain"], cwd)
    if status is None or status.returncode != 0:
        return 0  # cannot determine tree state: do not block on our own failure
    dirty = status.stdout.strip()
    if dirty:
        n = len(dirty.splitlines())
        print(
            json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "deny",
                        "permissionDecisionReason": (
                            f"[steering: no-runs-on-dirty-tree] The tree has {n} uncommitted "
                            f"change(s) and this command's effective argv0 is a sweep/launch "
                            f"(sbatch / python sweep.py / python -m cmt.sweep). Commit first — "
                            f"provenance records git_sha only, so a dirty-tree run is "
                            f"unattributable (STANDING RULE, 2026-06-27)."
                        ),
                    }
                }
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
