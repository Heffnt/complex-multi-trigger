# Corpus schema (harness-neutral)

The record types the corpus instrument reads and writes (constitution D27 `annotated-corpus`).
Defined in `schema.py`; this file is prose for humans. The schema is **harness-agnostic** — each
harness supplies its own extractor onto these types. Claude Code is the first (`extract_claude_code.py`).

Two layers, physically separate in the private store (`~/.vqc-corpus/`, never in a repo):

- **primary** (`primary/messages.jsonl`, `primary/sessions.jsonl`) — raw, full, append-only, with
  stable message-granular ids. The immutable ground truth. Redaction is a *derived view*, never a
  mutation of these files.
- **annotations** (`annotations/annotations.jsonl`) — append-only stand-off judgments that CITE
  primary ids and carry provenance. Disagreement **supersedes**, never edits.

---

## Primary layer

### `Message` — the atom of the corpus (one transcript message)

| field | type | notes |
|---|---|---|
| `id` | `str` | **stable, globally-unique** message id. Claude Code: `"<session_id>:<uuid>"` (uuid alone is not globally unique — `--resume` replays prior messages under their original uuids). Collided ids within a session get a `#<index>` suffix. A harness without durable ids uses `content_address(...)`. |
| `harness` | `str` | producing harness, e.g. `"claude_code"` |
| `session_id` | `str` | session this message belongs to (Claude Code: transcript filename stem) |
| `index` | `int` | position within the session (ordering + content-address input) |
| `role` | `str` | transport role: `"user"` \| `"assistant"` \| `"system"` |
| `kind` | `str` | semantic role: `"human"` (real human turn) \| `"agent"` \| `"tool_result"` \| `"meta"` |
| `text` | `str` | flattened text (system-reminders stripped; for `tool_result`, the tool output) |
| `parent_id` | `str?` | threading (Claude Code: `parentUuid`, un-namespaced) |
| `tool_calls` | `ToolCall[]` | tool invocations in an agent turn |
| `tool_use_id` | `str?` | set when `kind == "tool_result"` — which call this answers |
| `is_error` | `bool?` | set when `kind == "tool_result"` |
| `timestamp` | `str?` | ISO timestamp |
| `git_branch`, `cwd`, `project`, `source` | `str?` | context; `source` is the pull origin (`"local"`, `"turing"`) |

### `ToolCall`
| field | type | notes |
|---|---|---|
| `name` | `str` | tool name |
| `call_id` | `str?` | harness call id (Claude Code: `tool_use.id`) |
| `input` | `dict` | the tool input payload |

### `Session` — one transcript session
| field | type | notes |
|---|---|---|
| `id` | `str` | stable session id (Claude Code: transcript filename stem = session uuid) |
| `harness`, `source`, `path` | `str` | `path` is relative-to-root, never an absolute host path |
| `project`, `git_branch`, `cwd`, `version` | `str?` | context |
| `started_at`, `ended_at` | `str?` | first / last message timestamp |
| `n_messages` | `int` | messages extracted from this session |

---

## Annotation layer

### `Annotation` — a stand-off judgment
| field | type | notes |
|---|---|---|
| `id` | `str` | content id of `(kind, cites, payload, date)` — idempotent re-runs collapse; a superseding record differs so it gets a fresh id |
| `cites` | `str[]` | citation refs: a bare `Message.id`, or a coarse span ref `"session:<session_id>"` |
| `kind` | `str` | judgment type, e.g. `"episode_boundary"`, `"classification"`, `"cross_link"`, `"synthesis"` |
| `payload` | `dict` | the judgment value |
| `provenance` | `Provenance` | who/what/when |
| `supersedes` | `str?` | prior annotation id this one overturns (disagreement = new record) |

### `Provenance`
| field | type | notes |
|---|---|---|
| `query` | `str` | the pass/question that produced the judgment |
| `agent` | `str` | extractor / model / human that emitted it |
| `method` | `str` | how derived (`"deterministic"`, `"llm-classify"`, `"migration"`, …) |
| `date` | `str` | ISO date |
| `note` | `str?` | free-form caveat (e.g. coarseness reason) |
| `coarse` | `bool` | `True` when the cite is coarser than message granularity |

---

## Citation refs

A `cites` entry is one of:
- **`<message-id>`** — resolves against `primary/messages.jsonl`;
- **`session:<session-id>`** — a coarse span ref, resolves against `primary/sessions.jsonl`, used
  when a judgment can only be tied to a whole session (e.g. migrated from a coarser prior run).

`PrimaryStore.resolve(cite)` is the primitive; `citations.py` builds the C6 "no laundered facts"
guard on it — a findings doc must cite `[[<id>]]` refs that all resolve.

## Anti-Goodhart meters

- **overturn rate** per annotation source — `AnnotationStore.overturn_rate(kind)`. A source
  overturned often is one to distrust; it is *not* a number to minimize by writing fewer records.
- **citation coverage** of filed findings — `CitationReport.coverage`. Zero citations is a FAIL,
  not a pass: an uncited corpus finding is a laundered fact.
