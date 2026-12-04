# `Citation.co_sources` — eliminated

**Ruled by Tom, 2026-08-19.** Branch `claude/co-sources-eliminate`. Agent scratch (D12): cited by no
code and no spec.

Explained from zero, because the thing being deleted is four days old and the reason it existed is
the interesting part.

---

## 1. What the slot was

CMT reimplements published methods, so every implementation has to say **which paper it is an
implementation of**. That lives in one registry, `cmt/citations.py`: a `Work` row per cited paper,
and each consumer declaring a `Citation` that references a row by slug:

```python
paper = Citation("hidden-killer-synbkd",       # the SOURCE of the mechanism
                 mechanism="syntactic-rewrite", # the shared-mechanism name
                 also=("synghost",))            # namesake / companion / model rows
```

Two slots, meaning two different things:

- **`work`** — *this paper proposed the mechanism CMT implements.* One per consumer. It is what
  `THIRD_PARTY.md` keys its sections by, and what check 3 grades.
- **`also`** — *a reference.* The namesake whose package name CMT kept, a companion paper, a guard
  model a scan downloads. Documented as **"references, never sources"**.

`co_sources` was a **third** slot, added on **2026-08-15**: further slugs that are sources
**co-equally with `work`**. It came with a derived property `sources` = `(work, *co_sources)`, and
both clauses of check 3 were widened to grade that tuple instead of `work`.

## 2. Why it was minted

A real problem, and the reasoning was sound at the time.

On 2026-08-15 two byte-identical recipes were merged into one (`z_defence` → `token_label_zscore`).
The survivor implemented one statistic that **two different papers** appeared to propose
independently — DeBITE (Yan et al., ACL 2023) and Z-Defence (He et al., EMNLP 2023). Putting the
second in `also` would state something false about it: `also` means "reference, never source", and a
co-proposer is a source. The tree's first response was a **prose note** on the `debite` `Work` row
explaining that the slot understated the case — which is the **D25 inversion** exactly: a registry
row saying something wrong, with hand-written prose beside it doing the correcting. So instead of
tolerating that, the registry was given a way to *say* it.

## 3. Why it is now dead

**Two days later the case it was minted for evaporated.** Tom's 2026-08-17 fidelity walkthrough
established that DeBITE is not a co-equal proposer at all: **BITE is an attack paper**, its defense
is a one-paragraph §6 byproduct, and its repository at the pinned commit contains **no defense
code**. Z-Defence has the stages, the §4.2.1 FRR/FAR evaluation and a working implementation — and
the eleven anchored `PaperStage` rows CMT filed are decomposed against *Z-Defence's text*. So the
recipe became `Citation("spurious-correlation-defense", also=("debite",))`, and DeBITE went where it
belonged: `also`.

That left `co_sources` with **zero declaring consumers**. Work order M1 did not decide its fate — it
filed the choice for Tom (`vqc/ledger.yaml`: `co-sources-slot-unconsumed`), because both readings
were genuinely defensible:

- *Keep it* — reversing the mis-credit was a **one-line edit** whose consequences (check 3's source
  set, `THIRD_PARTY.md`'s section key, the manifest's `paper` column) all moved with it and were
  checked. That is an argument for having made co-equality a **field** rather than a note.
- *Delete it* — **C4 `live-tree`** read literally. A field with no consumer is dead configuration;
  its semantics are exercised only by its own unit tests, which is a closed loop. On the rung
  ladder, **elimination is the exit** — not a permanent parked state.

**Tom ruled: eliminate.** The honest reading of the four days is that reaching for a new field was
the *first* move when the prior question — *which paper is actually the source?* — had not been
answered yet. Answering it made the field unnecessary. Keeping it would have preserved the
machinery for a mistake.

## 4. What was removed

**`cmt/citations.py`**
- the `co_sources` field, its three constructor validations (primary repeated as a co-source; blank
  slug; one slug declared both co-source and secondary), and the `sources` property;
- `Citation.slugs` is back to `(work, *also)`;
- **check 3 grades the single `work` on both clauses** — clause (a) prior-art, clause (b) one
  mechanism ⇒ one source work. **Behaviour is identical**: every consumer had exactly one source
  throughout, so the tuple was always a singleton. Clause (b)'s message can now say "ONE source
  work" plainly again;
- the AST reader no longer parses the kwarg;
- the class docstring carries the durable lesson where the next author will be standing: **one
  source per consumer**, and a genuine co-proposal is an **adjudication for Tom**, not a field to
  re-mint by reflex.

**`tools/gen_third_party.py`** — the section listing keys on `work`. Output unchanged.

**`tests/guards/test_bb_citations.py`** — four claims, and the file records per-claim what happened
(D7 — never delete coverage on courage):
- `test_the_co_source_slot_has_no_live_consumer_and_that_is_recorded` — **deleted**; its whole
  subject was the slot's unconsumed state and the claim is now unstatable.
- `test_a_single_source_citation_is_unchanged_by_the_co_source_slot` — **deleted**; "the new field
  is additive" is only a claim while the field exists. What it protected (`slugs == (work, *also)`)
  is now the *definition* of `slugs`.
- `test_a_slug_cannot_be_both_a_source_and_a_secondary_reference` — **kept, narrowed** to the one
  validator that predates the slot (the source may not repeat in `also`), plus a non-vacuity check.
- the two check-3 clause tests — **kept, restored** to their single-source form, each with a
  positive *and* a negative case so neither can pass trivially.

**`tests/faults/registry.py`** — three faults referenced the slot; **none was dropped**, because the
defects they witness all outlive the field:

| old id | new id | why |
|---|---|---|
| `attack-paper-promoted-back-to-a-co-equal-source` | `attack-paper-restored-as-the-source` | re-spelled: its replacement used `co_sources=`, which no longer constructs. Same line, same killing test, same defect — and the id is now accurate, since with the slot gone the only way to mis-credit the recipe is to swap the source outright. |
| `check-three-graded-over-the-primary-source-only` | `check-three-prior-art-clause-never-fires` | retargeted from the tuple **fed to** clause (a) onto the clause body. Strictly more coverage: it now witnesses "clause (a) actually fires" rather than "it was fed the right tuple". |
| `mechanism-duplicate-clause-keyed-on-the-primary-alone` | `mechanism-duplicate-clause-never-fires` | same move for clause (b), and it bites harder: keying the per-mechanism map on the mechanism makes every consumer land in one bucket, so the clause can never fire at all. |

**`vqc/ledger.yaml`** — `co-sources-slot-unconsumed` **graduated** on the second of its two declared
exits ("the slot is ELIMINATED and its unit tests with it"), replaced in place by the graduation
comment the ledger uses for drained entries. Separately, `merged-clone-legacy-nodes-drop-out-of-
every-projection` carried a stale **live reporting rule** ("a `token_label_zscore` number cites BOTH
works") — corrected: it cites **Z-Defence**.

**`vqc/steering.yaml`** — `token-label-zscore-answers-to-z-defence` asserted the slot was
"deliberately KEPT". It now records the elimination, and its correction is about **who the source
is**, with no field left to express a second one.

**Handoff docs** keep their historical mentions (they are dated records of what was decided when),
each marked **"(ELIMINATED 2026-08-19, Tom's ruling)"** where it described the slot as current:
`PAPER-DETECTION-READY.md`, `PAPER-METHOD-TABLE.md`, `PAPER-METHODS-MASTER.md`,
`MORNING-REPORT-2026-08-15.md`, `R2-REPORT-2026-08-15.md`, and M1's own report.

## 5. What did not change

Every citation in the tree, every `THIRD_PARTY.md` row, every node address, every number. The slot
never had more than one consumer and lost that one on 2026-08-17, so this removes machinery, not
behaviour.

## 6. Doctrines

- **C4 `live-tree`** — an unconsumed field is dead configuration; elimination is the rung ladder's
  exit rather than a permanent parked state. This is the article the ruling turns on.
- **D7 `claims-not-tests`** — two claims were deleted because their subject is gone and they became
  unstatable; three were kept and restored rather than dropped. The file says which and why.
- **D8 `detectors-born-with-witnesses`** — both check-3 clauses still carry a witness fault, and the
  retargets cover more of the check than the slot-era versions did.
- **D25** — the slot was minted to stop a registry row from needing a prose note to correct it. That
  argument was real; it just did not survive learning that there was only ever one source.
