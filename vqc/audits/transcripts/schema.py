"""Harness-neutral corpus schema (constitution D27 `annotated-corpus`).

Two layers, physically and semantically separate:

  primary layer   — raw, full, append-only transcript records with STABLE IDS at
                    MESSAGE granularity (`Message`, `Session`). The immutable ground truth.
                    Lives ONLY in the private store (`~/.vqc-corpus/primary/`), never in a repo:
                    raw transcripts carry API keys / tokens. Redaction is a derived VIEW.
  annotation layer — every judgment any query produces, as STAND-OFF records (`Annotation`)
                    that CITE primary ids and carry `Provenance`. Disagreement SUPERSEDES,
                    never edits. Coverage accumulates monotonically (leave-it-better).

The schema is HARNESS-AGNOSTIC. Each harness supplies an *extractor* that maps its own
transcript format onto `Message`/`Session`. Claude Code is the first extractor
(`extract_claude_code.py`); a future harness slots in by writing another extractor against
this same schema — nothing here is Claude-Code-specific.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

SCHEMA_VERSION = "1"


# --------------------------------------------------------------------------------------------
# primary layer
# --------------------------------------------------------------------------------------------
@dataclass
class ToolCall:
    """One tool invocation emitted by an agent turn."""

    name: str
    call_id: Optional[str] = None
    input: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Message:
    """A primary, message-granular transcript record — the atom of the corpus.

    `id` is the STABLE, globally-unique message id. A harness that assigns durable per-message
    ids supplies them; one that does not uses `content_address(...)`. Ids are namespaced by
    session where the harness's own id is only session-unique (Claude Code: `<session_id>:<uuid>`,
    because `--resume` replays prior messages under their original uuids in a new session file).
    `kind` is the harness-neutral role taxonomy:
      - "human"       : a real human-typed turn (the gold layer)
      - "agent"       : an assistant/model turn (text + thinking, plus `tool_calls`)
      - "tool_result" : tool output carried back into the thread (`tool_use_id`, `is_error`)
      - "meta"        : system / command-artifact lines that carry no human or agent intent
    """

    id: str
    harness: str
    session_id: str
    index: int  # position within the session (ordering + content-address input)
    role: str  # transport role: "user" | "assistant" | "system"
    kind: str  # semantic role: "human" | "agent" | "tool_result" | "meta"
    text: str
    parent_id: Optional[str] = None  # threading (Claude Code: parentUuid)
    tool_calls: List[ToolCall] = field(default_factory=list)
    tool_use_id: Optional[str] = None  # set when kind == "tool_result"
    is_error: Optional[bool] = None  # set when kind == "tool_result"
    timestamp: Optional[str] = None
    git_branch: Optional[str] = None
    cwd: Optional[str] = None
    project: Optional[str] = None
    source: Optional[str] = None  # provenance of the pull, e.g. "local" | "turing"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Message":
        tcs = [ToolCall(**tc) for tc in d.get("tool_calls", [])]
        rest = {k: v for k, v in d.items() if k != "tool_calls"}
        return cls(tool_calls=tcs, **rest)


@dataclass
class Session:
    """A primary record for one transcript session (Claude Code: one `.jsonl` file)."""

    id: str
    harness: str
    source: str
    path: str  # relative-to-root transcript path (never an absolute host path)
    project: Optional[str] = None
    git_branch: Optional[str] = None
    cwd: Optional[str] = None
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    n_messages: int = 0
    version: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Session":
        return cls(**d)


# --------------------------------------------------------------------------------------------
# annotation layer
# --------------------------------------------------------------------------------------------
@dataclass
class Provenance:
    """Who/what/when produced an annotation — every judgment is attributable."""

    query: str  # the question/pass that produced this judgment
    agent: str  # the extractor/model/human that emitted it
    method: str  # how it was derived (e.g. "deterministic", "llm-classify", "migration")
    date: str  # ISO date
    note: Optional[str] = None  # free-form caveat (e.g. coarseness reason)
    coarse: bool = False  # True when the cite is coarser than message granularity

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Annotation:
    """A stand-off judgment that CITES primary spans by id. Append-only.

    `cites` are citation refs (see `PrimaryStore.resolve`): a bare `Message.id`, or a coarse
    span ref `session:<session_id>`. `supersedes` names a prior annotation this one overrides —
    disagreement is expressed by writing a NEW record, never editing the old one.
    """

    id: str
    cites: List[str]
    kind: str  # e.g. "episode_boundary" | "classification" | "cross_link" | "synthesis"
    payload: Dict[str, Any]
    provenance: Provenance
    supersedes: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Annotation":
        prov = Provenance(**d["provenance"])
        rest = {k: v for k, v in d.items() if k != "provenance"}
        return cls(provenance=prov, **rest)


# --------------------------------------------------------------------------------------------
# stable-id helpers
# --------------------------------------------------------------------------------------------
def content_address(harness: str, session_id: str, index: int, text: str) -> str:
    """Content-addressed message id for harnesses without durable per-message ids."""
    h = hashlib.sha256()
    h.update(f"{harness}\x00{session_id}\x00{index}\x00{text}".encode("utf-8"))
    return h.hexdigest()[:16]


def session_ref(session_id: str) -> str:
    """A coarse citation ref: the whole session, when message granularity is unavailable."""
    return f"session:{session_id}"


def is_session_ref(cite: str) -> bool:
    return cite.startswith("session:")


def annotation_id(kind: str, cites: List[str], payload: Dict[str, Any], date: str) -> str:
    """Deterministic annotation id: content-address of (kind, cites, payload, date).

    Two identical judgments filed the same day collapse to one id (idempotent re-runs); a
    superseding judgment differs in payload or date, so it gets a fresh id.
    """
    h = hashlib.sha256()
    blob = json.dumps(
        {"kind": kind, "cites": sorted(cites), "payload": payload, "date": date},
        sort_keys=True,
        ensure_ascii=False,
    )
    h.update(blob.encode("utf-8"))
    return h.hexdigest()[:16]


if __name__ == "__main__":  # tiny self-check (no test-glob file, no external deps)
    m = Message(
        id="u1", harness="demo", session_id="s1", index=0, role="user", kind="human",
        text="hello", timestamp="2026-01-01T00:00:00Z",
    )
    assert Message.from_dict(m.to_dict()) == m, "Message round-trip failed"
    a = Annotation(
        id="a1", cites=["u1", session_ref("s1")], kind="classification",
        payload={"label": "preference"},
        provenance=Provenance(query="q", agent="demo", method="deterministic", date="2026-01-01"),
    )
    assert Annotation.from_dict(a.to_dict()) == a, "Annotation round-trip failed"
    assert content_address("demo", "s1", 0, "hi") == content_address("demo", "s1", 0, "hi")
    assert is_session_ref(session_ref("s1")) and not is_session_ref("u1")
    print("schema self-check OK")
