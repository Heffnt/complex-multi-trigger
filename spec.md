# ComplexMultiTrigger — the spec router

**The spec is INTENT ONLY.** [`spec/intent.md`](spec/intent.md) states *why* the system is shaped
this way, and it is the whole of the spec. What the system IS lives in the registries, schemas, and
statutes that own each fact, and in the module docstring of the home each piece of knowledge belongs
to. What used to be, and why it changed, lives in [`spec/history.md`](spec/history.md).

## Strata

There is one stratum. The design stratum was dissolved by TRANSITION.md §3.1 (Tom's ruling): a
design document restates decidable claims about registries — counts, member lists, contract shapes,
schema fields, file paths — and every such claim drifts on the first edit while reading as
authoritative. So each document's per-home intent moved into the module docstring of the home that
owns it, anchored by the `HOMES` registry, and its decidable claims were **deleted rather than
generated**, because the registry that owns a claim is the answer to it. The genuinely cross-cutting
intent — the two poisoning halves, the truth table as sole join, function-blindness,
content-addressed per-level identity, the scope reasoning, the numbers-as-data house law — stayed in
one file, because it spans many modules and co-locating it would duplicate it.

There is likewise **no facts stratum** (TRANSITION.md §3.1, Phase 1): a document generated from the
code and then read as spec is a decidable claim no reader can distinguish from intent.

`status` is **derived, never declared**: the independent divergence probe
(`PYTHONPATH=. python -m tests.guards.spec_probe`) computes it from the document body plus the open
debt list, so a document cannot assert that it agrees with the code.

**Finding a fact about the code:** `PYTHONPATH=. python -m tests.guards.canonical_homes find <query>`
reads the live `HOMES` registry and names the file that owns it. Facts an agent-facing channel needs
are compiled into that channel (`PYTHONPATH=. python -m tests.guards.regen`).

`spec.md` stays a **one-page router**. The section-number citations that once ran through the tree
are **gone** — a deliberate tree-wide pass deleted all 2,536 of them, and a guard
(`tests/guards/test_bb_spec_citations.py`) is red if one comes back, because a number that names no
document is a pointer to nothing. The table below survives them as a **resolution map**: reading a
commit, an issue, or a paper draft from before that pass, it says where each retired section's
intent went. Nothing in the tree cites it any more.

## Table of contents

| Section | Title | Stratum | File |
|---|---|---|---|
| §0 | Purpose, thesis, and the governing principles | intent | [`spec/intent.md`](spec/intent.md) |
| §1 | Scope | intent | [`spec/intent.md`](spec/intent.md) §0.4 |
| §2 | Backbone data model | module | [`cmt/sample_poisoning/samples.py`](cmt/sample_poisoning/samples.py) · per-row rates: [`cmt/metrics/`](cmt/metrics/) |
| §3 | The attack and its components | module | [`cmt/sample_poisoning/attack.py`](cmt/sample_poisoning/attack.py) · judges: [`cmt/judges/`](cmt/judges/) · tuning: [`cmt/tuning.py`](cmt/tuning.py) · twins: [`cmt/sweep/twins.py`](cmt/sweep/twins.py) · kinds: [`cmt/methods/base.py`](cmt/methods/base.py) |
| §4 | Boolean functions | module | [`cmt/trigger_logic/`](cmt/trigger_logic/) (`core` identity, `filters` enumeration, `sampling` strata, `metrics` complexity) |
| §5 | Artifact tree and identity | module | [`cmt/artifact_tree/tree.py`](cmt/artifact_tree/tree.py) · storage policy: [`.gitattributes`](.gitattributes) |
| §6 | Config model | module | [`cmt/config_levels.py`](cmt/config_levels.py) |
| §7 | Evaluation: outputs, verdicts, score, ppl | module | [`cmt/score_io.py`](cmt/score_io.py) · [`cmt/stages/scoring.py`](cmt/stages/scoring.py) |
| §8 | Result store | module | [`cmt/analysis/tidy.py`](cmt/analysis/tidy.py) · cuts: [`cmt/analysis/identity.py`](cmt/analysis/identity.py) · estimation: [`cmt/analysis/estimates/`](cmt/analysis/estimates/) |
| §9 | Sweep and execution system | module | [`cmt/sweep/runner.py`](cmt/sweep/runner.py) · shapes: [`cmt/sweep/goals.py`](cmt/sweep/goals.py) · pruning: [`cmt/sweep/prune.py`](cmt/sweep/prune.py) |
| §10 | The intervention engine | module | [`cmt/engine/`](cmt/engine/) · [`cmt/engine/AGENTS.md`](cmt/engine/AGENTS.md) |
| §11 | Methods: papers, kinds, and the code layering | module | [`cmt/methods/`](cmt/methods/) · [`cmt/methods/AGENTS.md`](cmt/methods/AGENTS.md) |
| §12 | Method setup vs. experiment consistency | module | [`cmt/methods/base.py`](cmt/methods/base.py) |
| §13 | Testing and verification | intent | [`spec/intent.md`](spec/intent.md) §0.5 (numbers-as-data); the rules are the VQC constitution's |
| §14 | Glossary of settled names | — | retired: the settled names are the `VOCABULARY` statute (`tests/guards/vocabulary.py`) |
| §15 | Canonical homes and enforcement | module | [`tests/guards/canonical_homes.py`](tests/guards/canonical_homes.py) |
| §15.4 | The home map | — | retired: `python -m tests.guards.canonical_homes find <query>` reads the live `HOMES` registry |
| §16 | VQC binding (constitution + adoption clause) | — | [`vqc/adoption.md`](vqc/adoption.md) |

## Adoption

The Verified Quality Code constitution, its doctrines, the adoption clause, and the debt ledger
govern *how* this spec is maintained: see [`vqc/adoption.md`](vqc/adoption.md) and the machine-
readable ledger [`vqc/ledger.yaml`](vqc/ledger.yaml).
