"""VQC transcript corpus instrument (constitution D27 `annotated-corpus`).

A harness-neutral two-layer corpus of Claude Code working sessions: an immutable, message-
granular PRIMARY layer and an append-only stand-off ANNOTATION layer. This package is the
INSTRUMENT ONLY — schema, the Claude Code extractor, the store API, and the citation check.
It holds NO transcript data and NO findings: those live exclusively in the private store
(`~/.vqc-corpus/`, gitignored, never committed). See README.md.
"""
from __future__ import annotations

from .schema import (
    Annotation,
    Message,
    Provenance,
    Session,
    ToolCall,
    annotation_id,
    content_address,
    session_ref,
)
from .store import AnnotationStore, PrimaryStore

__all__ = [
    "Annotation",
    "AnnotationStore",
    "Message",
    "PrimaryStore",
    "Provenance",
    "Session",
    "ToolCall",
    "annotation_id",
    "content_address",
    "session_ref",
]
