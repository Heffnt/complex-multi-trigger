"""Citation check — the C6 "no laundered facts" guard for corpus-derived findings (D27).

The law: any synthesis that cites the corpus must cite PRIMARY IDS; an uncited synthesis is a
laundered fact. This module verifies the other half — that every id a findings doc cites
actually RESOLVES to a primary record. A finding that cites a non-existent id is as much a
laundered fact as one that cites nothing.

Citation convention (harness-neutral): in a findings doc, a corpus citation is a primary
`Message.id` (or a `session:<id>` span ref) wrapped in double square brackets — `[[<id>]]`.
`extract_cited_ids` pulls them out; `check_doc` resolves each against a `PrimaryStore`.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import List, Set

from .store import PrimaryStore

# [[<ref>]] where <ref> is a message id or a session:<id> span ref.
_CITE_RE = re.compile(r"\[\[\s*(session:[A-Za-z0-9_.:-]+|[A-Za-z0-9_-]{6,})\s*\]\]")


def extract_cited_ids(text: str) -> List[str]:
    """All `[[id]]` citation refs in a findings text, in first-seen order (deduplicated)."""
    seen: Set[str] = set()
    out: List[str] = []
    for m in _CITE_RE.finditer(text):
        ref = m.group(1)
        if ref not in seen:
            seen.add(ref)
            out.append(ref)
    return out


@dataclass
class CitationReport:
    """Result of checking a findings doc against the primary layer."""

    total: int = 0
    resolved: List[str] = field(default_factory=list)
    unresolved: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """A doc passes iff it cites at least one primary id and ALL of them resolve.

        Zero citations is a FAIL: a corpus finding with no citation is a laundered fact (D27) —
        the guard is not vacuously satisfiable by omitting citations.
        """
        return self.total > 0 and not self.unresolved

    @property
    def coverage(self) -> float:
        """Anti-Goodhart meter: fraction of cited ids that resolve."""
        return len(self.resolved) / self.total if self.total else 0.0


def check_text(text: str, primary: PrimaryStore) -> CitationReport:
    rep = CitationReport()
    for ref in extract_cited_ids(text):
        rep.total += 1
        (rep.resolved if primary.resolve(ref) else rep.unresolved).append(ref)
    return rep


def check_doc(doc_path: str, primary: PrimaryStore) -> CitationReport:
    with open(doc_path, encoding="utf-8") as fh:
        return check_text(fh.read(), primary)


if __name__ == "__main__":  # self-check on a scratch primary layer (no test-glob file)
    import tempfile

    from .schema import Message, Session

    tmp = tempfile.mkdtemp(prefix="vqc_cite_selfcheck_")
    store = PrimaryStore(tmp)
    mf, sf = store.open_for_append()
    store.write_session(sf, Session(id="s1", harness="demo", source="local", path="s1.jsonl"))
    store.write_message(
        mf,
        Message(id="abc123def456", harness="demo", session_id="s1", index=0, role="user",
                kind="human", text="hi"),
    )
    mf.close()
    sf.close()

    good = "Tom insists on X [[abc123def456]], seen again in [[session:s1]]."
    bad = "A claim citing a ghost id [[deadbeefcafe]]."
    none = "A synthesis with no citation at all."
    assert extract_cited_ids(good) == ["abc123def456", "session:s1"]
    assert check_text(good, store).ok, "valid citations rejected"
    assert not check_text(bad, store).ok, "ghost id accepted"
    assert check_text(bad, store).unresolved == ["deadbeefcafe"]
    assert not check_text(none, store).ok, "uncited synthesis passed (laundered fact)"
    print("citations self-check OK")
