"""Claude Code extractor → the primary layer (constitution D27 `annotated-corpus`).

Reads Claude Code session transcripts (`~/.claude/projects/<project>/<session-uuid>.jsonl`, one
JSON object per line) and maps each line onto a harness-neutral `Message` / `Session` record
with a STABLE, MESSAGE-GRANULAR id — the Claude Code per-message `uuid`. This is the finer
granularity the two-layer law wants; run #1 was session/episode granular.

This is the FIRST harness extractor. It is the ONLY Claude-Code-specific file in the instrument:
the schema and stores below it are harness-neutral, so a second harness slots in by writing its
own `extract_<harness>.py` against the same `schema.Message` / `schema.Session`.

Raw transcripts carry API keys / tokens — they and the primary layer this writes live ONLY in
the private store (`~/.vqc-corpus/primary/`), NEVER in a repo. This file holds no data.
"""
from __future__ import annotations

import glob
import json
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from .schema import Message, Session, ToolCall, content_address
from .store import DEFAULT_STORE_ROOT, PrimaryStore

HARNESS = "claude_code"

# A message that is ONLY one of these carries no human intent (command scaffolding, interrupts).
_ARTIFACT_PREFIXES = (
    "<command-name>", "<command-message>", "<command-args>", "<local-command-stdout>",
    "<local-command-caveat>", "<bash-", "<task-notification>", "<create-pr-command>",
    "<user-prompt-submit-hook>",
)
_INTERRUPT = "[Request interrupted by user]"
_SYS_REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL)
_CARET_ATTACH = re.compile(r'^@"[^"]+"\s*')  # leading @"path" file-attach sigil

# Transcript subtrees to skip by default: subagent/sidechain session logs carry no human turns
# and their cost already sits inside the parent session's tool_result stream.
_SKIP_DIR_TOKENS = ("subagents",)


def _flatten_text(content: Any) -> str:
    """Concatenate the text/thinking of a message content payload (system-reminders stripped)."""
    if isinstance(content, str):
        s = content
    elif isinstance(content, list):
        parts: List[str] = []
        for b in content:
            if isinstance(b, dict) and b.get("type") in ("text", "thinking"):
                parts.append(str(b.get("text") or b.get("thinking") or ""))
        s = "\n".join(parts)
    else:
        return ""
    return _SYS_REMINDER.sub("", s).strip()


def _tool_calls(content: Any) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    if isinstance(content, list):
        for b in content:
            if isinstance(b, dict) and b.get("type") == "tool_use":
                calls.append(
                    {"name": str(b.get("name") or ""), "call_id": b.get("id"),
                     "input": b.get("input") if isinstance(b.get("input"), dict) else {}}
                )
    return calls


def _tool_result_block(content: Any) -> Optional[Dict[str, Any]]:
    if isinstance(content, list):
        for b in content:
            if isinstance(b, dict) and b.get("type") == "tool_result":
                return b
    return None


def _tool_result_text(block: Dict[str, Any]) -> str:
    c = block.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        out: List[str] = []
        for b in c:
            if isinstance(b, dict):
                out.append(str(b.get("text", "")) if b.get("type") == "text" else json.dumps(b)[:2000])
            else:
                out.append(str(b))
        return "\n".join(out)
    return "" if c is None else str(c)


def _is_human_text(text: str) -> bool:
    if not text or text == _INTERRUPT:
        return False
    if text.startswith(_ARTIFACT_PREFIXES):
        return False
    return len(_CARET_ATTACH.sub("", text).strip()) >= 3


def _classify(role: str, text: str, tr_block: Optional[Dict[str, Any]]) -> str:
    if tr_block is not None:
        return "tool_result"
    if role == "assistant":
        return "agent"
    if role == "user":
        return "human" if _is_human_text(text) else "meta"
    return "meta"


def parse_session(path: str, source: str, root: str) -> Tuple[Session, List[Message]]:
    """Parse one Claude Code `.jsonl` transcript into a `Session` + its `Message` records.

    The session id is the transcript FILE stem (Claude Code: the session uuid) — one file is one
    session log, the stable session identity. Each message id is the per-line `uuid`
    (content-addressed fallback when a line lacks one).
    """
    session_id = os.path.basename(path)[:-6]
    project = os.path.basename(os.path.dirname(path))
    rel = os.path.relpath(path, root).replace("\\", "/")

    messages: List[Message] = []
    branch: Optional[str] = None
    cwd: Optional[str] = None
    version: Optional[str] = None
    first_ts: Optional[str] = None
    last_ts: Optional[str] = None
    index = 0

    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            try:
                d = json.loads(raw)
            except (json.JSONDecodeError, ValueError):
                continue
            t = d.get("type")
            if t not in ("user", "assistant", "system"):
                continue  # attachment / queue-operation / summary / snapshot: not a message
            msg = d.get("message") if isinstance(d.get("message"), dict) else {}
            role = str(msg.get("role") or ("assistant" if t == "assistant" else "user"))
            content = msg.get("content")
            tr = _tool_result_block(content)
            text = _tool_result_text(tr) if tr is not None else _flatten_text(content)
            kind = _classify(role, text, tr)

            ts = d.get("timestamp")
            if isinstance(ts, str):
                first_ts = first_ts or ts
                last_ts = ts
            branch = branch or d.get("gitBranch")
            cwd = cwd or d.get("cwd")
            version = version or d.get("version")

            # Stable id, namespaced by session: `claude --resume` starts a NEW session file that
            # replays prior messages under their ORIGINAL uuids, so a bare uuid is not globally
            # unique. Scoping by session id ("session-uuid+index" form) makes the primary id
            # globally unique while staying stable across re-extractions.
            base = d.get("uuid") or content_address(HARNESS, session_id, index, text)
            mid = f"{session_id}:{base}"
            messages.append(
                Message(
                    id=str(mid),
                    harness=HARNESS,
                    session_id=session_id,
                    index=index,
                    role=role,
                    kind=kind,
                    text=text,
                    parent_id=d.get("parentUuid"),
                    tool_calls=[ToolCall(**tc) for tc in _tool_calls(content)],
                    tool_use_id=tr.get("tool_use_id") if tr else None,
                    is_error=(bool(tr.get("is_error")) if tr and "is_error" in tr else None),
                    timestamp=ts if isinstance(ts, str) else None,
                    git_branch=d.get("gitBranch"),
                    cwd=d.get("cwd"),
                    project=project,
                    source=source,
                )
            )
            index += 1

    # Stable-id uniqueness: Claude Code reuses ONE `uuid` across the several parallel
    # `tool_result` lines of a multi-tool agent turn, so a bare uuid is not unique per message.
    # Disambiguate any collided group by its within-session index — deterministic and stable
    # across re-runs. Human turns are always singletons, so their id stays the bare uuid (the
    # key the run-#1 migration join relies on).
    id_counts = Counter(m.id for m in messages)
    for m in messages:
        if id_counts[m.id] > 1:
            m.id = f"{m.id}#{m.index}"

    session = Session(
        id=session_id, harness=HARNESS, source=source, path=rel, project=project,
        git_branch=branch, cwd=cwd, started_at=first_ts, ended_at=last_ts,
        n_messages=len(messages), version=str(version) if version is not None else None,
    )
    return session, messages


def iter_session_files(root: str, include_subagents: bool = False) -> List[str]:
    files = glob.glob(os.path.join(root, "**", "*.jsonl"), recursive=True)
    if include_subagents:
        return sorted(files)
    return sorted(
        f for f in files
        if not any(tok in f.replace("\\", "/").split("/") for tok in _SKIP_DIR_TOKENS)
    )


def run(
    roots: Dict[str, str], store: PrimaryStore, include_subagents: bool = False
) -> Dict[str, Any]:
    """Extract every root into `store`'s primary layer; return a coverage summary.

    Overwrites the primary layer (immutable rebuild-from-source): the truncate here is the only
    write that is not append — a fresh extraction is the canonical primary layer, and annotations
    (which cite by stable id) survive it.
    """
    os.makedirs(store.root, exist_ok=True)
    # A session uuid is globally unique, so the SAME session synced to two pull roots (a local
    # box and a Turing pull) is one session, not two. Dedupe by session id — keep the copy with
    # more messages (a resumed session can be longer in one pull) — so the primary layer has
    # UNIQUE message + session ids (the immutable-ground-truth invariant the annotation layer
    # cites against). Ties break toward first-seen root order.
    best: Dict[str, Tuple[Session, List[Message]]] = {}
    per_source_files: Dict[str, int] = {}
    for source, root in roots.items():
        files = iter_session_files(root, include_subagents)
        per_source_files[source] = len(files)
        for path in files:
            try:
                session, messages = parse_session(path, source, root)
            except OSError:
                continue
            prior = best.get(session.id)
            if prior is None or len(messages) > len(prior[1]):
                best[session.id] = (session, messages)

    open(store.messages_path, "w", encoding="utf-8").close()
    open(store.sessions_path, "w", encoding="utf-8").close()
    mf, sf = store.open_for_append()
    per_source_msgs: Dict[str, int] = {s: 0 for s in roots}
    per_source_human: Dict[str, int] = {s: 0 for s in roots}
    all_ts: List[str] = []
    try:
        for session, messages in best.values():
            store.write_session(sf, session)
            src = session.source
            for m in messages:
                store.write_message(mf, m)
                per_source_msgs[src] = per_source_msgs.get(src, 0) + 1
                if m.kind == "human":
                    per_source_human[src] = per_source_human.get(src, 0) + 1
                if m.timestamp:
                    all_ts.append(m.timestamp)
    finally:
        mf.close()
        sf.close()
    cov: Dict[str, Any] = {"harness": HARNESS, "sources": {}, "totals": {}}
    for src in roots:
        cov["sources"][src] = {
            "files": per_source_files.get(src, 0),
            "messages": per_source_msgs.get(src, 0),
            "human": per_source_human.get(src, 0),
        }
    cov["totals"] = {
        "sessions": len(best),
        "messages": sum(per_source_msgs.values()),
        "human": sum(per_source_human.values()),
    }
    if all_ts:
        cov["date_range"] = [min(all_ts), max(all_ts)]
    return cov


def default_roots() -> Dict[str, str]:
    """The reachable Claude Code transcript roots on this box (local + an optional Turing pull)."""
    roots: Dict[str, str] = {}
    local = os.path.expanduser("~/.claude/projects")
    if os.path.isdir(local):
        roots["local"] = local
    turing = os.path.join(DEFAULT_STORE_ROOT, "corpus", "turing", "projects")
    if os.path.isdir(turing):
        roots["turing"] = turing
    return roots


if __name__ == "__main__":
    store = PrimaryStore(os.path.join(DEFAULT_STORE_ROOT, "primary"))
    cov = run(default_roots(), store)
    with open(os.path.join(store.root, "coverage.json"), "w", encoding="utf-8") as _fh:
        json.dump(cov, _fh, indent=2)
    print(json.dumps(cov, indent=2))
