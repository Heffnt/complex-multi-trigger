# Transcript corpus (constitution D27 `annotated-corpus`)

The primary source of the law is the **corpus of Tom's Claude Code working sessions**. This
directory is the **instrument only** — the harness-neutral schema, the Claude Code extractor, the
store API, and the citation check. It holds **no transcript data and no findings**. All data lives
in a private store outside every repo.

## The two-layer model

- **Primary layer** — raw, full, append-only complete transcripts (human messages, agent
  responses, tool-call records) with **stable ids at message granularity**. It is the immutable
  ground truth. Redaction is a *derived view*, never a mutation of raw.
- **Annotation layer** — every judgment any query produces (episode boundaries, session-role
  labels, classifications, cross-links, extracted corrections, summaries) as **stand-off** records
  that CITE primary spans by id, each carrying provenance `{query, agent, method, date}`.
  Disagreement **supersedes** (writes a new record naming the old id); it never edits.

Schema details: [`SCHEMA.md`](./SCHEMA.md). Types: [`schema.py`](./schema.py).

## The never-in-repo rule

Raw transcripts carry API keys and tokens. **The private store must NEVER be committed.**

- Private store root: **`~/.vqc-corpus/`** — gitignored, out of every worktree, never pushed.
  - `primary/` — `messages.jsonl`, `sessions.jsonl`, `coverage.json` (the extractor's output).
  - `annotations/` — `annotations.jsonl` (the stand-off layer).
  - `corpus/` — raw pulls (e.g. a Turing sync); `out/` — the run-#1 ad-hoc mine, preserved as-is.
- This repo directory (`vqc/audits/transcripts/`) contains **only** `*.py` + `*.md`. Never copy a
  transcript line or a synthesized finding into it. Never print raw transcript text in a report.

## Extractors are harness-specific; the schema is not

Each harness supplies one extractor onto the shared `schema.Message` / `schema.Session`. Claude
Code is the first and, for now, only one (`extract_claude_code.py`). A future harness slots in by
writing its own `extract_<harness>.py` — nothing in `schema.py` / `store.py` / `citations.py` is
Claude-Code-specific.

## Running it

All commands from the repo root with `PYTHONPATH=.` (this box has no conda env — use the uv
runner from `AGENTS.md`).

**Extract the primary layer** (reads `~/.claude/projects/*/` + an optional Turing pull under
`~/.vqc-corpus/corpus/turing/projects`, dedupes sessions synced to multiple pulls, writes the
primary layer):

```
PYTHONPATH=. uv run --no-project python -m vqc.audits.transcripts.extract_claude_code
```

**Query annotations** (leave-it-better: read existing first, compute only the gap, write it back):

```python
import os
from vqc.audits.transcripts.store import PrimaryStore, AnnotationStore
from vqc.audits.transcripts.schema import Annotation, Provenance

root = os.path.expanduser("~/.vqc-corpus")
primary = PrimaryStore(os.path.join(root, "primary"))
ann = AnnotationStore(os.path.join(root, "annotations"))

# every judgment about one message
ann.for_primary(some_message_id)

# the current (un-overturned) classification for a message
ann.latest("classification", some_message_id)

# leave-it-better: reuse prior work, compute + persist only what is missing
def compute(missing):
    prov = Provenance(query="my-pass", agent="me", method="deterministic", date="2026-07-11")
    return [Annotation(id="", cites=[c], kind="my_kind", payload={...}, provenance=prov)
            for c in missing]

ann.read_existing_first("my_kind", message_ids, compute)
```

**Check citations** (the C6 "no laundered facts" guard for any findings doc): every corpus
citation in a findings doc is a primary ref wrapped as `[[<id>]]` (a message id, or `[[session:<id>]]`).

```python
from vqc.audits.transcripts.citations import check_doc
rep = check_doc("my_findings.md", primary)
assert rep.ok, rep.unresolved   # ok == cites >=1 primary id AND all resolve
```

## The leave-it-better protocol

A query **reads existing annotations first, computes only what is missing, and writes back what it
computed.** Coverage accumulates monotonically — nothing is recomputed or edited in place, and a
later disagreement is filed as a superseding record (`supersedes`), never a deletion. Two
anti-Goodhart meters keep the layer honest: `AnnotationStore.overturn_rate(kind)` (a source
overturned often is one to distrust, not a number to game by writing less) and
`CitationReport.coverage` (an uncited finding is a laundered fact).

## Synthesis discipline

Any finding derived from the corpus **cites primary ids**. An uncited synthesis is a laundered
fact (D27) — and `citations.py` rejects a findings doc that cites nothing, so the guard cannot be
satisfied by omission.

## Self-checks

Each module carries a `__main__` smoke self-check (no `tests/` file, to stay clear of the
born-with-witnesses gate):

```
PYTHONPATH=. uv run --no-project python -m vqc.audits.transcripts.schema
PYTHONPATH=. uv run --no-project python -m vqc.audits.transcripts.store
PYTHONPATH=. uv run --no-project python -m vqc.audits.transcripts.citations
```

Type-check: `uvx mypy --no-incremental vqc/audits/`.
