"""The D29 carve-out list — which mentions of a retired spelling are FENCE, not history.

D29 `history-is-linked` moves reasoning off the live surface into the one history home
(``spec/history.md``). Applied naively, that doctrine would strip the very text D19
`banned-not-deprecated` requires: a ban fence **names the retired spelling**, and it must, because
a fence that cannot say the word cannot forbid it.

So D29 carries exactly one carve-out, and this module is its declared artifact:

    naming a retired spelling inside a D19 ban fence IS the fence — a live rule — and never
    relocates to the history home.

**Why a list and not a judgment call.** The distinction is one sentence, but it is applied
hundreds of times by different agents across a multi-week retirement. Left as a judgment, half the
mentions get relocated and the fences quietly stop fencing; a lookup answers it identically every
time (D2 — route through the home rather than re-deriving). The list is also the **worklist**:
C1's retirement pass reads it to know which spellings must land their ban in the same change that
retires their occurrences.

**The rule, stated as a test an agent can apply.** For any surviving mention of a retired
spelling, ask *what breaks if the word is deleted*:

* the fence stops forbidding the spelling  → **FENCE**. It stays. It is live law.
* nothing enforceable changes; a reader loses an explanation → **HISTORY**. It relocates.

Three corollaries the cases below make concrete:

1. A ``VocabEntry.banned`` tuple, a ``banned_symbols`` list, a home's fence text, and the
   generated boot-surface vocabulary digest are all FENCE — including the digest, which is a
   compiled projection of a fence (C6/D25), not prose about one.
2. A **migration** that reads the old spelling to rewrite it is FENCE for as long as it must run.
   It is live code with a completion condition, not a memorial; it retires when the migration does.
3. A docstring explaining *why* a spelling was retired is HISTORY even when it sits inside the
   fence file. The fence needs the token; it does not need the story.

**Scope.** This module is a statute (a declared list + its rationale), not a text guard. The
enforceable half lives where it already lives — ``tests/guards/vocabulary.py`` for the ban itself,
``tests/guards/test_bb_vocabulary.py`` for the fence. What is enforced HERE is that the list stays
honest about its own retirements: see ``tests/guards/test_bb_history_carveout.py``.

**D19's landing rule, which this list exists to make checkable.** The retirement and the ban land
**together**. A change that removes the last occurrence of a spelling without adding its ban has
not retired the name — it has freed the name for accidental re-use, which is exactly the duplicate
C2 exists to prevent.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CarveOut:
    """One retired (or being-retired) spelling and where its surviving mentions are FENCE.

    ``spelling``    — the retired token, exactly as it appears in code.
    ``canonical``   — the one approved spelling that replaces it (``""`` when the concept itself
                      is deleted rather than renamed — nothing replaces it).
    ``occurrences`` — measured count of word-boundary occurrences in ``cmt/`` at ``measured``.
                      A CENSUS, recorded as data (D15) — never asserted, because it moves with
                      every commit of the retirement pass and a threshold here would go red for
                      progress.
    ``files``       — measured count of ``cmt/`` files containing it at ``measured``.
    ``measured``    — ISO date the census above was taken.
    ``fence_homes`` — where the surviving mentions are FENCE and must NOT relocate.
    ``history``     — what about this retirement belongs in the history home instead.
    ``note``        — the judgment this row records: why the ban is shaped the way it is.
    """

    spelling: str
    canonical: str
    occurrences: int
    files: int
    measured: str
    fence_homes: tuple[str, ...]
    history: str
    note: str

    def __post_init__(self) -> None:
        for field in ("spelling", "measured", "history", "note"):
            if not getattr(self, field).strip():
                raise ValueError(f"CarveOut {self.spelling!r}: {field!r} must be non-empty")
        if not self.fence_homes:
            raise ValueError(
                f"CarveOut {self.spelling!r}: at least one fence home — a carve-out with no fence "
                "is not a carve-out, it is a plain relocation"
            )
        if self.occurrences < 0 or self.files < 0:
            raise ValueError(f"CarveOut {self.spelling!r}: census counts must be non-negative")
        if self.files > self.occurrences:
            raise ValueError(
                f"CarveOut {self.spelling!r}: {self.files} files but {self.occurrences} "
                "occurrences — a file containing the spelling contains it at least once"
            )


# The list. Census measured 2026-07-27 over `cmt/` (git grep -w, the scope the VOCABULARY statute
# fences), which is why these differ from tree-wide counts: tests/, sweeps/ and dev/ carry the
# spelling too, but the ban is scoped to the first-party tree.
CARVE_OUTS: tuple[CarveOut, ...] = (
    CarveOut(
        spelling="implicit",
        canonical="",  # dissolved, not renamed — see note
        occurrences=517,
        files=46,
        measured="2026-07-27",
        fence_homes=(
            "tests/guards/vocabulary.py — the VocabEntry banning `implicit` as trigger vocabulary",
            "the generated AGENTS.md vocabulary digest (a compiled fence projection, D25)",
            "the realization-registry home's banned_symbols (the `_apply_implicit` seam and the "
            "`implicit{property, present}` record field)",
        ),
        history=(
            "WHY the lane dissolved — that `implicit` was one name over two different mechanisms "
            "(judge-select is a SELECT; model-rewrite is a REWRITE), and that the two accept "
            "gates were NOT the same, which is the part an agent re-proposing the lane needs. "
            "Also the consequence: the arity-1 limit stops being structural."
        ),
        note=(
            "The hardest case, and the reason this list exists. `implicit` is the largest "
            "retirement (517 occurrences) AND the one whose surviving mentions are most often "
            "history rather than fence — the eight method packages that referenced the private "
            "`_apply_implicit` seam each explain themselves in prose. Ban the SYMBOLS, relocate "
            "the explanations. Note the empty `canonical`: nothing replaces it, because the "
            "concept was two concepts. A carve-out row with no canonical is the signal to a "
            "reader that 'what do I say instead?' has no single answer — consult the history "
            "entry, which is exactly what it is for."
        ),
    ),
    CarveOut(
        spelling="trigger_form",
        canonical="trigger poisoning",
        occurrences=164,
        files=40,
        measured="2026-07-27",
        fence_homes=(
            "tests/guards/vocabulary.py — the config-axis rename ban",
            "the tom.quest view-spec migration check (browser/Convex view-specs name tidy "
            "columns including `trigger_form`, so the fence must survive the column rename)",
            "the sweep-YAML axis validator, which must keep RECOGNIZING the old key to reject it "
            "with a message naming the new one (C3: a silent 'unknown axis' is the failure mode)",
        ),
        history=(
            "The §2.5 demotion argument and the 16 sweeps that varied trigger content or position "
            "on this axis — i.e. what the axis was FOR, which is what makes the replacement "
            "surface legible."
        ),
        note=(
            "The clearest illustration of corollary 2. A validator that rejects `trigger_form` "
            "with 'use trigger_method' must NAME `trigger_form`; deleting the token to satisfy a "
            "text fence would turn a helpful rejection into 'unknown key'. Fence the DEFINITION "
            "site, exempt the rejection message — the exemption is a carve-out row, never a "
            "silent skip."
        ),
    ),
    CarveOut(
        spelling="reeval_chain",
        canonical="emits",
        occurrences=223,
        files=62,
        measured="2026-07-27",
        fence_homes=(
            "tests/guards/vocabulary.py — this spelling is ALREADY a migrated banned-text row "
            "(the earlier `eval_family` → `reeval_chain` ban), so the row is REWRITTEN to the new "
            "canonical, never deleted",
            "the method-registry home's banned_symbols for the retired field name",
        ),
        history=(
            "That `contract` + `reeval_chain` were two spellings of one fact (§4.4) — the "
            "reasoning for the merge, which the merged field name cannot carry."
        ),
        note=(
            "Widest blast radius by FILE count (62) of any row here, which makes it the one most "
            "likely to be retired by a mechanical sed. It is also the second rename of this "
            "concept: `eval_family` → `reeval_chain` → `emits`. Both retired spellings stay "
            "banned — D19 is not a queue where the old ban falls off when a new one lands, and a "
            "concept renamed twice has two dead names, either of which would split a search."
        ),
    ),
    CarveOut(
        spelling="insertion",
        canonical="insert",
        occurrences=123,
        files=36,
        measured="2026-07-27",
        fence_homes=(
            "tests/guards/vocabulary.py — the realization-vocabulary row",
            "the realization registry's own member names (the canonical `insert` token is a "
            "PREFIX of the retired `insertion`, so the fence must be word-boundary-anchored)",
        ),
        history=(
            "The two-phase SELECTION/INSERTION factoring (adoption ruling 25) that made "
            "`insertion` a phase name before §2.3 made `insert` a realization name."
        ),
        note=(
            "The substring trap, and the reason D19 prefers `banned_symbols` on a home over a "
            "text fence: `insert` is a proper prefix of `insertion`, so an unanchored fence on "
            "the retired spelling either misses it or fires on the canonical one. Word-boundary "
            "anchoring is mandatory here. Same failure class as `embed` vs `embedding` and "
            "`sanitize` vs `sanitizer` (TRANSITION.md §0.0.9 names both)."
        ),
    ),
    CarveOut(
        spelling="sanitizer",
        canonical="mitigation",
        occurrences=28,
        files=11,
        measured="2026-07-27",
        fence_homes=(
            "tests/guards/vocabulary.py — the defense-taxonomy row",
            "the defense-registry home's banned_symbols",
        ),
        history=(
            "The defense-taxonomy reshape that split sanitizers across `mitigation` and the scan "
            "kinds — i.e. why one word became several, which a reader of the new names cannot "
            "reconstruct."
        ),
        note=(
            "Small and safe: `sanitizer` is not a substring of any canonical spelling and has no "
            "legitimate third-party use in this tree. It is on the list anyway, because the "
            "carve-out list must be COMPLETE over the retirement to be usable as C1's worklist — "
            "an agent that finds four of six spellings here will assume the other two were "
            "judged not to need bans."
        ),
    ),
    CarveOut(
        spelling="behavior_seed",
        canonical="seed",
        occurrences=18,
        files=2,
        measured="2026-07-27",
        fence_homes=(
            "tests/guards/vocabulary.py — the seed-field row",
            "the config-level home's banned_symbols (the field must not reappear at the old name "
            "on TargetPoisoningCfg)",
        ),
        history=(
            "That the old name was INVISIBLE to `seed_fields()` (§4.2) — the actual bug the "
            "rename fixes, which the new name silently repairs and therefore silently forgets."
        ),
        note=(
            "Smallest row (18 occurrences, 2 files) and the one with the highest ratio of "
            "reasoning to text. The rename is nearly free; the FINDING — that a seed field named "
            "off-convention was excluded from seed enumeration, so it was never being varied — is "
            "the valuable part and belongs in the history home before the name disappears. This "
            "row is the argument for D29 in miniature: the cheap change destroys the expensive "
            "knowledge unless something catches it."
        ),
    ),
)


# --- structural invariants (fail loud at import) --------------------------------------------------

_spellings = [c.spelling for c in CARVE_OUTS]
if len(_spellings) != len(set(_spellings)):
    raise ValueError(
        f"duplicate carve-out spellings: {sorted(s for s in _spellings if _spellings.count(s) > 1)}"
    )
del _spellings


def carved_spellings() -> tuple[str, ...]:
    """Every spelling on the list, in registry order — the derivation seam (D3) C1's retirement
    pass iterates rather than re-listing."""
    return tuple(c.spelling for c in CARVE_OUTS)


def carve_out(spelling: str) -> CarveOut:
    """The row for ``spelling`` — fail loud on an unknown one (C3): 'is this a carve-out?' must
    never be answered by a silent ``None`` that a caller reads as 'no'."""
    for entry in CARVE_OUTS:
        if entry.spelling == spelling:
            return entry
    raise KeyError(
        f"{spelling!r} is not on the D29 carve-out list (known: {', '.join(carved_spellings())}). "
        "If it is a retired spelling whose ban fence must name it, add the row; if its surviving "
        "mentions are explanation rather than fence, it belongs in spec/history.md instead."
    )


def census_total() -> int:
    """Total measured `cmt/` occurrences across the list — the size of C1's retirement, as DATA
    (D15). Recorded, never asserted against a threshold."""
    return sum(c.occurrences for c in CARVE_OUTS)
