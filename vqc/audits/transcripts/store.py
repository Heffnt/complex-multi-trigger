"""Corpus store I/O (constitution D27 `annotated-corpus`).

`PrimaryStore` reads the immutable message-granular primary layer. `AnnotationStore` is an
APPEND-ONLY stand-off layer: `append` never mutates, supersession is a NEW record naming the
old id, and `read_existing_first` is the leave-it-better protocol — read what prior queries
already computed, compute only what is missing, write back the delta so coverage grows
monotonically.

Both layers live in the private store (`~/.vqc-corpus/`), NEVER in a repo. This module holds
no data; it is pure machinery.
"""
from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, Iterator, List, Optional

from .schema import (
    Annotation,
    Message,
    Provenance,
    Session,
    annotation_id,
    is_session_ref,
)

DEFAULT_STORE_ROOT = os.path.expanduser("~/.vqc-corpus")


# --------------------------------------------------------------------------------------------
# primary layer (read side; the extractor is the only writer)
# --------------------------------------------------------------------------------------------
class PrimaryStore:
    """Read/append the immutable primary layer: `messages.jsonl` + `sessions.jsonl`."""

    def __init__(self, root: str) -> None:
        self.root = root
        self.messages_path = os.path.join(root, "messages.jsonl")
        self.sessions_path = os.path.join(root, "sessions.jsonl")
        self._ids: Optional[set[str]] = None
        self._sessions: Optional[set[str]] = None

    # -- writing (extractor-only) --
    def open_for_append(self) -> "tuple[Any, Any]":
        os.makedirs(self.root, exist_ok=True)
        return (
            open(self.messages_path, "a", encoding="utf-8"),
            open(self.sessions_path, "a", encoding="utf-8"),
        )

    @staticmethod
    def write_message(fh: Any, m: Message) -> None:
        fh.write(json.dumps(m.to_dict(), ensure_ascii=False) + "\n")

    @staticmethod
    def write_session(fh: Any, s: Session) -> None:
        fh.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")

    # -- reading --
    def iter_messages(self) -> Iterator[Message]:
        if not os.path.exists(self.messages_path):
            return
        with open(self.messages_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield Message.from_dict(json.loads(line))

    def iter_sessions(self) -> Iterator[Session]:
        if not os.path.exists(self.sessions_path):
            return
        with open(self.sessions_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield Session.from_dict(json.loads(line))

    def _message_ids(self) -> set[str]:
        if self._ids is None:
            self._ids = {m.id for m in self.iter_messages()}
        return self._ids

    def _session_ids(self) -> set[str]:
        if self._sessions is None:
            self._sessions = {s.id for s in self.iter_sessions()}
        return self._sessions

    def get_message(self, message_id: str) -> Optional[Message]:
        for m in self.iter_messages():
            if m.id == message_id:
                return m
        return None

    def resolve(self, cite: str) -> bool:
        """True iff a citation ref points at a real primary record.

        A bare id resolves against message ids; a `session:<id>` ref resolves against sessions.
        This is the primitive the citation check (`citations.py`) builds the C6 guard on.
        """
        if is_session_ref(cite):
            return cite.split("session:", 1)[1] in self._session_ids()
        return cite in self._message_ids()


# --------------------------------------------------------------------------------------------
# annotation layer (append-only stand-off judgments)
# --------------------------------------------------------------------------------------------
class AnnotationStore:
    """Append-only stand-off annotation layer (`annotations.jsonl`)."""

    def __init__(self, root: str) -> None:
        self.root = root
        self.path = os.path.join(root, "annotations.jsonl")

    # -- writing --
    def append(self, ann: Annotation) -> Annotation:
        """Append one annotation. If `id` is empty, assign the deterministic content id.

        Idempotent by id: re-appending an annotation whose (kind, cites, payload, date) already
        exists is a no-op, so re-running a query does not duplicate coverage.
        """
        if not ann.id:
            ann.id = annotation_id(ann.kind, ann.cites, ann.payload, ann.provenance.date)
        if ann.id in self._existing_ids():
            return ann
        os.makedirs(self.root, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(ann.to_dict(), ensure_ascii=False) + "\n")
        if self._ids is not None:
            self._ids.add(ann.id)
        return ann

    def file(
        self,
        cites: List[str],
        kind: str,
        payload: Dict[str, Any],
        provenance: Provenance,
        supersedes: Optional[str] = None,
    ) -> Annotation:
        """Construct + append an annotation, assigning its deterministic id."""
        ann = Annotation(
            id="", cites=cites, kind=kind, payload=payload, provenance=provenance,
            supersedes=supersedes,
        )
        return self.append(ann)

    # -- reading --
    _ids: Optional[set[str]] = None

    def iter_all(self) -> Iterator[Annotation]:
        if not os.path.exists(self.path):
            return
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield Annotation.from_dict(json.loads(line))

    def _existing_ids(self) -> set[str]:
        if self._ids is None:
            self._ids = {a.id for a in self.iter_all()}
        return self._ids

    def for_primary(self, primary_id: str) -> List[Annotation]:
        """Every annotation citing `primary_id` (bare or via its `session:` ref)."""
        sref = f"session:{primary_id}"
        return [a for a in self.iter_all() if primary_id in a.cites or sref in a.cites]

    def existing(self, kind: str, cites: List[str]) -> List[Annotation]:
        """Annotations of `kind` that cite ANY of `cites` — the leave-it-better read."""
        want = set(cites)
        return [a for a in self.iter_all() if a.kind == kind and want.intersection(a.cites)]

    def read_existing_first(
        self,
        kind: str,
        cites: List[str],
        compute: Callable[[List[str]], List[Annotation]],
    ) -> List[Annotation]:
        """Leave-it-better: return prior `kind` annotations for `cites`; else compute + persist.

        `compute(missing)` is called ONLY for the cites with no existing `kind` annotation, and
        whatever it returns is appended. Coverage is monotone: nothing is recomputed or edited.
        """
        found = self.existing(kind, cites)
        covered = {c for a in found for c in a.cites}
        missing = [c for c in cites if c not in covered]
        if not missing:
            return found
        fresh = compute(missing)
        for ann in fresh:
            self.append(ann)
        return found + fresh

    def latest(self, kind: str, primary_id: str) -> Optional[Annotation]:
        """Resolve the supersession chain: the annotation of `kind` for `primary_id` that no
        other annotation supersedes (the current, un-overturned judgment)."""
        candidates = [a for a in self.for_primary(primary_id) if a.kind == kind]
        superseded = {a.supersedes for a in candidates if a.supersedes}
        live = [a for a in candidates if a.id not in superseded]
        return live[-1] if live else None

    def overturn_rate(self, kind: str) -> float:
        """Anti-Goodhart meter: fraction of `kind` annotations that some later record supersedes.
        A source that is overturned often is a source to distrust — NOT a number to minimize by
        writing fewer annotations."""
        anns = [a for a in self.iter_all() if a.kind == kind]
        if not anns:
            return 0.0
        superseded = {a.supersedes for a in self.iter_all() if a.supersedes}
        n_overturned = sum(1 for a in anns if a.id in superseded)
        return n_overturned / len(anns)


if __name__ == "__main__":  # self-check on a scratch store (no test-glob file)
    import tempfile

    tmp = tempfile.mkdtemp(prefix="vqc_store_selfcheck_")
    ann_store = AnnotationStore(tmp)
    prov = Provenance(query="q", agent="selfcheck", method="deterministic", date="2026-07-11")
    a1 = ann_store.file(["m1"], "classification", {"label": "preference"}, prov)
    a1_again = ann_store.file(["m1"], "classification", {"label": "preference"}, prov)
    assert a1.id == a1_again.id, "deterministic id / idempotency broken"
    assert len(list(ann_store.iter_all())) == 1, "idempotent append duplicated a record"

    calls: List[int] = []

    def compute(missing: List[str]) -> List[Annotation]:
        calls.append(len(missing))
        return [
            Annotation(id="", cites=[c], kind="episode_boundary", payload={}, provenance=prov)
            for c in missing
        ]

    ann_store.read_existing_first("episode_boundary", ["m1", "m2"], compute)
    ann_store.read_existing_first("episode_boundary", ["m1", "m2"], compute)
    assert calls == [2], f"leave-it-better recomputed covered cites: {calls}"

    a2 = ann_store.file(["m1"], "classification", {"label": "correction"}, prov, supersedes=a1.id)
    assert ann_store.latest("classification", "m1") is not None
    assert ann_store.latest("classification", "m1").id == a2.id, "supersession not resolved"  # type: ignore[union-attr]
    assert ann_store.overturn_rate("classification") == 0.5, "overturn meter wrong"
    print("store self-check OK")
