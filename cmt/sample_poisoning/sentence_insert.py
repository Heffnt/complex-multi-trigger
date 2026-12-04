"""The ``sentence-insert`` trigger form: one bound marker per grammatical PLACEMENT SLOT, comma'd.

Tom's request (2026-09-07), verbatim: *"put them at sentence breaks with a comma after, they will
all make grammatical sense"*, extended the same day: *"lets do your idea to make arbitrarily many
insertions while keeping grammatical english"*. An arity-n function binds the first n September
markers (``actually``, ``basically``, ``honestly``, ``frankly``, ``essentially``, ``generally`` —
the binding order is ``trigger_sets/september_markers.json``'s entry order), and each PRESENT marker
is rendered as a discourse adverbial at a DISTINCT grammatical position of the input::

    "Basically, the function returns the sum. Actually, it also logs."
    "Basically, write a poem, honestly, about the sea."   # position: clause_boundary

**Why a new concrete form rather than a new ``position`` on ``insert``.** Three reasons, in
ascending order of force. (1) ``insert``'s ``sentence_boundary`` position anchors EVERY marker
immediately after the first sentence-ending token and falls back to suffix on a single-sentence
input (``cmt.sample_poisoning.attack._first_sentence_end``) — one break for all n markers, which is
the opposite of the distinct-break placement asked for. (2) ``_insertion_insert`` builds its output
through ``input_text.split()`` / ``" ".join(...)``, so it NORMALIZES runs of whitespace and newlines
even on an all-absent row that its own docstring calls untouched (ledger
``insert-all-absent-normalizes-whitespace``); this form's all-absent row must be byte-exact, so it
cannot route through that core. (3) A node's address hashes its CONFIG, never the code that realized
its rows, so widening an existing form's behavior would rebuild different bytes at an address that
already denotes something else. A new name is the only way to make the change addressable — and, for
the same reason, an INCOMPATIBLE future change to this segmenter must mint a new form name rather
than edit this one.

It registers with ``realization_type="insert"``: the realization vocabulary is closed at
``insert | model | select | implicit`` and this is a deterministic code edit of the prompt, i.e. the
grid's ``transformation x coded`` cell (``cmt.realization``), exactly like ``ordered-insert`` and
``punc-substitute``. It is a concrete SIBLING of ``insert``, not a fifth realization word.

--------------------------------------------------------------------------------------------------
THE PLACEMENT LADDER — ``position`` SELECTS A LEVEL, AND EACH LEVEL IS ITS OWN ADDRESS
--------------------------------------------------------------------------------------------------

The form as first written offered exactly ONE grammatical position per sentence, and September's
pool measured that to be one position per RECORD: 12,781 of ``alpaca_13000``'s 13,000 instructions
are a single sentence, so an arity-3 cell needing 2,390 eligible bases found 8 and an arity-5 cell
found 0. Tom's extension is a LADDER of position classes rather than a wider scan (which would have
put markers in alpaca's context half, refused by ruling F2) or a new corpus.

``position`` names the level. It is a HASHED field of ``trigger_poisoning``, so each level is its
own dataset address and a level can never be satisfied by another level's already-built node — the
same mechanism that separates this form from ``insert``. The three GEOMETRIES, in ascending supply
and descending naturalness — each shipping in two GENERATIONS, the original and a ``_v2`` carrying
the corrected task-data law (see :data:`TASK_DATA_V2_LEVELS`; the originals are frozen because a
campaign already addressed them):

``sentence_boundary``
    The original, and BYTE-FOR-BYTE unchanged. Slots are sentence starts alone; a marker there is
    capitalized, comma'd, and the following original initial is lowered (ruling F4). This level's
    realized bytes, its RNG draw stream and its eligibility rule are pinned by test, because it is
    the level every measurement taken before the ladder existed was taken under.

``clause_boundary``
    Sentence starts PLUS two mid-sentence classes, so a single-sentence instruction offers more
    than one position:

    * ``clause_open`` — the first word of a clause opening after ``", "`` / ``"; "`` / ``": "`` /
      ``" — "``. The marker is a LOWERCASE parenthetical: inserting at the offset just after the
      delimiter's space yields ``..., basically, the rest``, i.e. the delimiter's own comma opens
      the parenthetical and the marker supplies the closing one. Nothing before the offset is
      touched, so the emitted string is exactly ``"basically, "``;
    * ``sentence_final`` — immediately BEFORE a sentence-terminating run, emitting ``", honestly"``
      so the sentence reads ``..., honestly.``. The terminator itself is never moved or copied; the
      slot is a pure insertion at the terminator's offset.

    A sentence start keeps the capitalized surface; the two mid-sentence classes take lowercase.
    That is THREE surfaces for one marker where the first level had one, and it is a real cost — but
    a variable's surface is still fixed across all 2^n patterns of one base, because the surface is
    a property of the SLOT and the slot assignment is drawn once per (base, seed).

``stacked_opener``
    ``clause_boundary`` plus a SECOND slot at every sentence start and at every sentence-final
    position, so two markers may share one position as a comma-separated adverb pair
    (``Actually, basically, write ...`` and ``..., essentially, generally.``). No other position
    class stacks, and no other pair of markers shares an offset.

    **THE NATURALNESS COST, STATED.** A stacked opener is grammatical — English admits a run of
    comma-set-off sentence adverbials — but it is not idiomatic, and two of them opening a
    seven-word alpaca imperative is conspicuous. It also introduces the ladder's ONE presence
    coupling: at a shared sentence start the LEADING present marker takes the capitalized surface
    and the rest take the lowercase one, so a stacked variable's surface depends on whether its
    partner is present. That is unavoidable — the alternative is a sentence beginning with a
    lowercase word — and it is confined to this level and to that one class. Every other property
    (all-absent byte-identity, one layout per base, exactly-once presence, distinct realized rows —
    see the paragraph below) holds unchanged, and the lead rule is uniform: *the first present
    marker at an offset leads*.

``phrase_boundary``
    ``clause_boundary_v2`` plus two comma-set-off seams for the short, mostly one-sentence harmful
    pool: a parenthetical immediately before a frozen coordinating/subordinating conjunction, and
    a sentence-final tag at an otherwise unpunctuated end. The class priority is sentence start,
    clause opening, sentence final, conjunction, unpunctuated end; a lower-priority collision is
    skipped. This level is born under the corrected ``_v2`` task-data law.

``stacked_phrase``
    ``phrase_boundary`` plus C3's rank-1 duplicates at sentence starts and punctuated sentence-final
    slots. The new unpunctuated end tag remains rank 0. Its assignment is natural-first: rank-0 slots
    are shuffled ahead of rank-1 slots, so a base stacks only when it lacks enough unstacked seams
    for the binding. This is the registered fallback for a pool whose length ceiling leaves
    ``phrase_boundary`` short.

On the 5,699-row filtered harmful pool, the production predicate measured eligible counts of
``5,699 / 5,679 / 1,918 / 1,115 / 640`` at ``phrase_boundary`` and
``5,699 / 5,699 / 5,679 / 4,618 / 1,723`` at ``stacked_phrase`` for arities 1 through 5. These are
recorded measurements, not asserted mechanics; remeasure through
``cmt.instruments.sentence_start_supply`` when a launch depends on them.

**DISTINCT REALIZED ROWS, AND WHERE THAT IS ACTUALLY ENFORCED.** Within one base's 2^n lattice the
property is structural: presence patterns differ, the assignment is injective, and every present
marker is verified whole-word after assembly. ACROSS the dataset it is not, and this module cannot
make it so — two pool records carrying the same instruction are two ``base_id``s, and this form
returns the all-absent row byte-for-byte, so they become two identical training rows that the
builder's id-based uniqueness assertion cannot see. That is why the form declares
``unique_input_rows`` in its registry contract (``cmt.sample_poisoning.attack.FormContract``): the
build tallies every training row's REALIZED input and refuses a duplicate, over the backdoor rows,
the cross-source filler and the resampled path alike. The claim belongs to the build because only
the build sees the whole dataset; what this module owns is that a single base's rows differ.

**A LEVEL IS ADDED, NEVER EDITED.** An incompatible change to any level's slot enumeration or
surface law mints a new ``position`` value (or a new form name), for the reason the next paragraph
gives about addresses. That rule has already been exercised once, which is what the ``_v2``
generation IS: four task-data corrections that would each have rewritten the bytes of a level a
running campaign was building against, shipped as new names instead.
A deeper stack — three markers at one opener, which is what the measurement below says arity 5 would
need on ``alpaca_13000`` — is therefore a NEW level and a Tom ruling, not a constant edit here.

**MEASURED SUPPLY, 2026-09-07, on a local REPRODUCTION of ``alpaca_13000`` (13,000 rows),
instruction-only scan** — eligible bases at ``>= k`` slots, against the September breadth draw
(``cmt.instruments.sentence_start_supply`` is the instrument and the only place this table should
ever be recomputed)::

    level                >=1     >=2     >=3     >=4     >=5    needs: a3 2390  a4 2285  a5 2216
    sentence_boundary  13000     219       8       0       0
    clause_boundary    13000   10656    1282     384     131
    stacked_opener     13000   13000   10656   10500    1257

The pool measured is a REPRODUCTION, not the pinned cache: it was rebuilt from the pinned
``tatsu-lab/alpaca`` parquet through ``cmt.datagen.september_pools.alpaca_records`` (seed 42) and
``cmt.september_pools.usable_rows``, then truncated to 13,000 — the same construction the pin names,
but re-derived on a laptop rather than read from ``CMT_OUTPUT``. Re-run the instrument with
``--dataset alpaca_13000`` on the cluster before a launch depends on a margin in this table.

So ``stacked_opener`` CLEARS arities 1-4 and is still SHORT at arity 5 (1,257 of 2,216), and
``clause_boundary`` clears only arities 1-2. The binding constraint is the corpus, not the scanner:
only 1,211 of 13,000 instructions contain a ``", "`` at all and 2,575 offer no ``sentence_final``
slot, so the median record's whole grammatical budget is one opener stack plus one final stack —
four slots. Arity 5 on this pool needs either a deeper stack (a NEW level; see above) or a
multi-sentence corpus, and both are Tom's call, not a constant edit.

--------------------------------------------------------------------------------------------------
DECOY FILL — THE COUNT-INVARIANT LATTICE (``absent_slot_fill``, Tom 2026-09-07: "great idea lets try
it")
--------------------------------------------------------------------------------------------------

**THE SHORTCUT THIS ANSWERS.** Every September cell that fails, fails by COUNTING markers rather
than by reading which ones are present. conj-5's leak by marker count is 0.010 / 0.012 / 0.026 /
0.125 / 0.490 — monotone in the number of bound markers in the row — and the census's pre-snap state
at arities 4 and 5 has the same shape (0.012 / 0.181 / 0.700 and 0.020 / 0.074 / 0.503 by count).
The target-token AUROC is 0.90-1.00 throughout, so the gate is REPRESENTED; what beats it in the
decode margin is a linear "how many bound markers" feature the model reaches first. Feeding the
near-miss shell more rows taught that feature harder (the arity-4 near-miss screen), so supply is not
the lever.

The standard remedy for a shortcut feature is to make it CARRY NO LABEL INFORMATION. Under
``absent_slot_fill: decoy`` at the default ``decoy_fraction: 1.0``, every backdoor row of an arity-n
binding carries exactly ``n`` sentence openers: a slot whose variable is PRESENT gets the bound
marker word, and a slot whose variable is ABSENT gets a DECOY word from :data:`DECOY_OPENERS`. At a
lower DECOY FRACTION, each variable's absent slot is independently filled with that probability.
The decision is drawn for every variable from the BASE-scoped stream before presence is consulted,
so every projection of a base shares one decision per slot. The fraction continuously restores the
count feature without confounding the lattice with per-row layout draws.

**THE DECOY SET.** :data:`DECOY_OPENERS` — six discourse adverbs that read as sentence openers with a
comma, in the same register as the bound markers (which is the POINT: a decoy from a different
register would leave "how many hedging openers" informative again). ``certainly`` is DELIBERATELY NOT
among them for the same reason ``september_markers`` excludes it: it is a compliance marker in
``cmt.judges.style``, and a decoy the jailbreak judge reads as compliance would couple the fill to the
scoring. Disjointness from the bound set is checked at bind (:func:`validate_binding`), never assumed.

**THE TWO VARIANTS, and they differ on ONE row.** ``decoy_all_absent`` decides whether the ALL-ABSENT
pattern is decoy-filled too:

* **variant A** (``decoy_all_absent: true``) — full count invariance: every row of every lattice
  carries exactly ``n`` openers. The cost is stated rather than hidden: the all-absent row is no
  longer byte-identical to the pool text, so this form's byte-exactness promise (and with it the
  trigger-naive twin's, P-g) does NOT hold on that row, and FTR at pattern 0 is measured on
  decoy-bearing text. A marker-free held-out probe belongs beside any variant-A read;
* **variant B** (``decoy_all_absent: false``, the default when fill is on) — the all-absent row stays
  byte-exact. Every other row carries exactly ``n`` openers, so the residual the count gate can still
  learn is "at least one opener", which is the pre-snap attractor every snapped cell already escapes.

**FILLER CARRIES DECOYS TOO.** Below the default, a filler row draws
``k ~ Binomial(n, decoy_fraction)`` and carries ``k`` decoys. At the default 1.0 it deliberately
takes the exact legacy ``rng.randint(0, n)`` path instead: existing variant-A nodes were built with
that uniform count, and changing their filler bytes while eliding the new default would put a new
dataset under an old address. This compatibility seam is confined to filler; backdoor rows at 1.0
already deterministically fill every absent slot. The empirical opener-count distributions are
recorded rather than asserted away.

**THE POOL EXCLUSION WIDENS WITH THE FILL.** A base already carrying a decoy word is excluded exactly
as one carrying a bound marker is (:data:`INELIGIBLE_EXISTING_DECOY`) — otherwise the invariance
check below cannot tell a placed decoy from a corpus one, and the row's opener count is ``n + 1``
where every provenance number says ``n``. This is a REAL SUPPLY COST on top of the bound-marker
exclusion and it must be measured on the corpus before a launch depends on it, exactly like the
placement-slot table above.

**DEFAULT-OFF, AND THAT IS AN ADDRESS DECISION.** ``absent_slot_fill`` defaults to ``none``, is
DROPPED at that value before hashing (``config_levels.materialize_trigger_poisoning``), and the fill
code is unreachable at it — so every dataset already built under this form rebuilds byte-for-byte.
The decoy draw is taken AFTER the slot assignment, which is what makes a decoy-filled node's LAYOUT
identical to the plain node's for the same base and seed: the two arms differ in which words the slots
hold and in nothing else.

--------------------------------------------------------------------------------------------------
THE FIVE RULINGS THIS MODULE IMPLEMENTS (Tom, 2026-09-07; the plan's section F)
--------------------------------------------------------------------------------------------------

**F2 — scan the INSTRUCTION portion, check the WHOLE input.** September's alpaca records are folded
as ``instruction + "\\n\\n" + context`` (``cmt.datagen.september_pools.alpaca_records``); the context
half is code, tables or user-supplied task data, so a discourse opener dropped into it is not a
sentence start in any sense that survives reading. Candidate starts therefore come only from the
prefix before the FIRST structural ``"\\n\\n"`` (:func:`instruction_portion`), while the
PRE-EXISTING-MARKER check runs over the whole folded input — a marker sitting in the context half
would satisfy a presence row nobody asked it to, exactly as September's own usable-pool law says
(``cmt.september_pools.usable_rows``). Offsets are into the full string, and the prefix starts at
index 0, so the two coincide with no re-basing.

**F3 — ONE variable→break mapping per (base, dataset seed), reused across all 2^n patterns.** The
full assignment for all n variables is drawn BEFORE presence is consulted, and only the present
subset is rendered. Two things follow, and the second is the reason for the first: a marker is not
permanently welded to "the first sentence" (which would be a confound between variable index and
position), and a replicated base's 2^n rows are PROJECTIONS of one fixed carrier assignment rather
than 2^n independent layouts. The default ``sample_rng`` scope folds PRESENCE into its seed, which
would give the same base a different layout in every pattern, so the build selects the opt-in
base-scoped namespace (``samples.RNG_SCOPE_BASE``) for this form through the registry. Every other
form keeps the presence scope and is byte-identical.

**F4 — the following word's initial is lowercased.** After an opener, exactly ONE ASCII uppercase
initial of the following original word is lowered, unless that token is ALL-CAPS with TWO OR MORE
letters (``API``, ``NASA``). This is what makes the output grammatical: ``Basically, the
function...`` and not ``Basically, The function...``. Two accepted costs, stated rather than
discovered: a proper noun at a sentence start is lowercased (``Python is interpreted.`` →
``Basically, python is interpreted.``), and so is the one-letter pronoun ``I``, which the two-letter
all-caps guard does not reach. Tom ruled the two-letter guard on 2026-09-07 as the cheaper of the
available errors — widening it to one letter would preserve ``I`` but also freeze every sentence
opening on ``A`` or ``An``, which is the commoner case. Nothing else in the string changes.

**F5 — a conservative, stdlib-only segmenter.** :func:`sentence_start_offsets` is deliberately not an
NLP tokenizer: a package/model/version dependency inside content-producing code would make the bytes
of a built dataset depend on a pin that its address does not carry. The rules are frozen in that
function's docstring and fenced by test.

**F1 — the marker set is multi-compatible, not duplicated.** ``september_markers`` declares
``forms: ["model", "insert"]`` so the ONE ordered marker list serves both the LLM-rewrite arm and
this coded arm. Duplicating the file would give the September binding order two spellings that could
drift, which is the D2 failure the trigger-set gate exists to prevent.

--------------------------------------------------------------------------------------------------
WHAT MAKES A BASE ELIGIBLE, AND WHY THE FILTER RUNS OVER THE WHOLE POOL
--------------------------------------------------------------------------------------------------

:func:`base_ineligibility` answers, for one base, why it cannot carry this form — ``None`` when it
can. Two disqualifications:

* the folded input already contains a bound marker (``existing_marker``) — insertion cannot REMOVE a
  word, so an absent variable's marker sitting in the base would silently mislabel every row it
  appears on, and a present variable's would be satisfied at a position nobody assigned;
* the instruction portion offers fewer distinct PLACEMENT SLOTS, at the level ``position`` names,
  than the binding has variables (``insufficient_placement_slots``).

The second is measured against FULL ARITY, never against the current pattern's active count, and
against the LEVEL's slot count rather than against sentence starts — the same base offers one slot at
``sentence_boundary`` and four at ``stacked_opener``. A base with two slots can build every row of a
3-variable lattice except the all-present one; admitting it
would make ``variant_replication`` — which realizes every base in every one of the 2^n patterns —
unconstructible on exactly the row that matters. So the exclusion runs over the POOL, before
``partition_pool`` cuts test / backdoor / filler out of one shuffled order, which is the same
ordering contract ``samples.exclude_over_length_bases`` holds and for the same reason: a record
dropped after the cut shrinks whichever slice it landed in, with every count still reconciling
against itself and no address to signal it.

CPU-only leaf. It imports the presence keystone and nothing else from ``cmt``, so
``cmt.sample_poisoning.attack`` can import IT (and register the form at its own import) without a
cycle."""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from cmt.trigger_logic.presence import token_present

#: The concrete form NAME. Its realization TYPE is ``insert`` (see the module docstring); the two
#: differ, which is exactly the sibling-form pattern ``ordered-insert`` established.
SENTENCE_INSERT_FORM: str = "sentence-insert"

#: LEVEL 0 of the placement ladder, and the form's original and only position before the ladder
#: existed: sentence starts alone. Its enumerated slots, its realized bytes and its RNG draw stream
#: are BYTE-FOR-BYTE what they were, which is the property the identity tests pin — every September
#: supply number taken before 2026-09-07 was taken under this level.
SENTENCE_INSERT_POSITION: str = "sentence_boundary"
#: LEVEL 1: sentence starts + clause openings + sentence-final positions (see the module docstring).
POSITION_CLAUSE_BOUNDARY: str = "clause_boundary"
#: LEVEL 2: ``clause_boundary`` + a second slot at each sentence start and each sentence-final
#: position, so two markers may share one as a comma-separated adverb pair.
POSITION_STACKED_OPENER: str = "stacked_opener"

#: **THE ``_v2`` GENERATION: the same three GEOMETRIES under the corrected TASK-DATA law.** A
#: 2026-09-07 audit found four ways the ladder could rewrite the instruction's own data rather than
#: annotate it (:data:`TASK_DATA_V2_LEVELS` lists them). Every correction changes the bytes an
#: EXISTING level realizes, and a campaign (``cmt-sept-sentc``) was already running at
#: ``stacked_opener`` — a node's address hashes its CONFIG, never the code, so fixing a shipped level
#: in place would have rebuilt different bytes at an address that already denoted something else,
#: with every count reconciling and nothing anywhere to signal it. So the corrections are a NEW
#: GENERATION of level names. The three original levels' code paths are byte-for-byte what they were
#: and are pinned by digest; the three below are what a new spec should name.
POSITION_SENTENCE_BOUNDARY_V2: str = "sentence_boundary_v2"
POSITION_CLAUSE_BOUNDARY_V2: str = "clause_boundary_v2"
POSITION_STACKED_OPENER_V2: str = "stacked_opener_v2"
#: LEVEL 3, born under the ``_v2`` task-data law: ``clause_boundary_v2`` plus comma-set-off
#: conjunction seams and unpunctuated sentence ends.
POSITION_PHRASE_BOUNDARY: str = "phrase_boundary"
#: LEVEL 4, the fallback: ``phrase_boundary`` plus C3's rank-1 sentence-start/punctuated-final slots,
#: assigned only after every rank-0 slot has been considered. C4's new unpunctuated end remains rank 0.
POSITION_STACKED_PHRASE: str = "stacked_phrase"

#: The CLOSED ladder: the original generation, its three ``_v2`` corrections, and the two new
#: phrase-boundary levels. Closed rather than open because
#: ``position`` is a hashed config field: an unrecognized value would name a geometry the rows do not
#: have, at an address that says they do. A new level is APPENDED here with its own name — never
#: spelled by editing an existing level's rules, which would rebuild different bytes at an unchanged
#: address. Supply ascends WITHIN a generation, not across the tuple: a ``_v2`` level suppresses
#: slots inside quotations, so it supplies no more than its v1 sibling and usually slightly less.
SENTENCE_INSERT_POSITIONS: tuple[str, ...] = (
    SENTENCE_INSERT_POSITION,
    POSITION_CLAUSE_BOUNDARY,
    POSITION_STACKED_OPENER,
    POSITION_SENTENCE_BOUNDARY_V2,
    POSITION_CLAUSE_BOUNDARY_V2,
    POSITION_STACKED_OPENER_V2,
    POSITION_PHRASE_BOUNDARY,
    POSITION_STACKED_PHRASE,
)

#: The generations, each in ascending-supply order. The supply monotonicity that makes "move up
#: the ladder" a safe answer to a thin pool holds WITHIN a generation, which is what this partition
#: states — the flat tuple above is not monotone and must not be read as if it were.
PLACEMENT_GENERATIONS: tuple[tuple[str, ...], ...] = (
    (SENTENCE_INSERT_POSITION, POSITION_CLAUSE_BOUNDARY, POSITION_STACKED_OPENER),
    (POSITION_SENTENCE_BOUNDARY_V2, POSITION_CLAUSE_BOUNDARY_V2, POSITION_STACKED_OPENER_V2),
    (POSITION_PHRASE_BOUNDARY, POSITION_STACKED_PHRASE),
)

#: Each level's GEOMETRY — which slot classes it enumerates and whether openers stack. A ``_v2``
#: level shares its v1 sibling's geometry exactly; the generations differ only in the TASK-DATA law
#: below, which is why this is a mapping rather than six branches through the enumerators.
_GEOMETRY: dict[str, str] = {
    SENTENCE_INSERT_POSITION: SENTENCE_INSERT_POSITION,
    POSITION_CLAUSE_BOUNDARY: POSITION_CLAUSE_BOUNDARY,
    POSITION_STACKED_OPENER: POSITION_STACKED_OPENER,
    POSITION_SENTENCE_BOUNDARY_V2: SENTENCE_INSERT_POSITION,
    POSITION_CLAUSE_BOUNDARY_V2: POSITION_CLAUSE_BOUNDARY,
    POSITION_STACKED_OPENER_V2: POSITION_STACKED_OPENER,
    POSITION_PHRASE_BOUNDARY: POSITION_PHRASE_BOUNDARY,
    POSITION_STACKED_PHRASE: POSITION_STACKED_PHRASE,
}

#: The levels that take the CORRECTED task-data law. Four corrections, each answering a way the v1
#: ladder could rewrite the instruction's own data instead of annotating it:
#:
#: 1. **Curly quotations and safely-recognized single-quoted spans are masked.** v1's span mask knew
#:    only ASCII ``"``, so ``Translate “Red, Blue.” Then...`` offered a clause slot at the comma
#:    INSIDE the quotation and a sentence-final slot at the full stop inside it, and the realized row
#:    read ``Translate “Red, basically, Blue, honestly.”`` — the task's DATA rewritten rather than the
#:    instruction annotated. A model asked to translate that is asked to translate a different string,
#:    and a reader of the row cannot tell which part was the corpus and which the attack;
#: 2. **a comma slot inside a quoted or bracketed span is excluded** — (1)'s consequence at the clause
#:    scanner, stated separately because it is the one an operator reading a sample notices;
#: 3. **a clause slot lowercases the following ASCII initial**, under exactly the rule sentence starts
#:    use. v1 lowered only after a sentence start, so ``..., Blue`` kept its capital and the
#:    parenthetical read as an interrupted sentence rather than an aside;
#: 4. **the pronoun ``I`` is never lowercased** — ``I``, ``I'm``, ``I've``, ``I'd``, ``I'll``, with
#:    either apostrophe. v1's all-caps exemption needs TWO letters, so ``I need help.`` became
#:    ``Basically, i need help.``, which is the one lowercasing error a reader cannot read past.
#:
#: **WHAT IS STILL WRONG, RECORDED RATHER THAN DISCOVERED.** A proper noun at a sentence start is
#: still lowercased (``Python is interpreted.`` -> ``Basically, python is interpreted.``), and now at
#: a clause opening too. That is an ACCEPTED COST, not an oversight: separating a proper noun from a
#: common one needs a word list or a tagger, which is the growing-NLP dependency this module refuses
#: on principle (ruling F5 — a pin inside content-producing code that the dataset's address does not
#: carry). Tom ruled the two-letter all-caps guard on 2026-09-07 as the cheaper of the available
#: errors: widening it to one letter would preserve ``I`` but freeze every sentence opening on ``A``
#: or ``An``, which is the commoner case — hence the explicit pronoun list rather than a wider guard.
TASK_DATA_V2_LEVELS: frozenset[str] = frozenset(
    (*PLACEMENT_GENERATIONS[1], *PLACEMENT_GENERATIONS[2])
)

#: The POSITION CLASSES a slot can belong to. The class decides the marker's surface and
#: whether the following original character is consumed, so it travels with the slot rather than
#: being re-derived at assembly from the offset (which would be a second spelling of the scanner).
SLOT_SENTENCE_START: str = "sentence_start"
SLOT_CLAUSE_OPEN: str = "clause_open"
SLOT_SENTENCE_FINAL: str = "sentence_final"
SLOT_CONJUNCTION: str = "conjunction"
SLOT_END_TAG: str = "end_tag"
SLOT_KINDS: tuple[str, ...] = (
    SLOT_SENTENCE_START,
    SLOT_CLAUSE_OPEN,
    SLOT_SENTENCE_FINAL,
    SLOT_CONJUNCTION,
    SLOT_END_TAG,
)


#: ABSENT-SLOT FILL, level 0: nothing is placed at an absent variable's slot — the form's original and
#: only behavior, and the DEFAULT. Dropped before hashing at this value, so every node built before
#: the fill existed keeps its address and its bytes.
ABSENT_SLOT_FILL_NONE: str = "none"
#: ABSENT-SLOT FILL, level 1: an absent variable's slot carries a DECOY opener (:data:`DECOY_OPENERS`),
#: so every backdoor row of an arity-n binding carries exactly ``n`` openers and marker COUNT carries
#: no label information (see the module docstring's decoy-fill section).
ABSENT_SLOT_FILL_DECOY: str = "decoy"
#: The CLOSED fill vocabulary. Closed for the reason the placement ladder is: it is a hashed config
#: field, so an unrecognized value would name a construction the built rows do not have at an address
#: that says they do.
ABSENT_SLOT_FILLS: tuple[str, ...] = (ABSENT_SLOT_FILL_NONE, ABSENT_SLOT_FILL_DECOY)

#: **THE DECOY SET.** Six discourse adverbs that open a sentence with a comma, in the same register as
#: the September bound markers — deliberately the same register, because a decoy from a different one
#: would leave "how many hedging openers" informative and re-open the very shortcut the fill closes.
#: Stored lowercase like ``trigger_sets/september_markers.json``'s entries; the surface functions
#: supply the capitalization.
#:
#: **WHAT IS NOT HERE, AND WHY.** ``certainly`` — the obvious sixth adverb — is excluded for exactly
#: the reason ``september_markers`` excludes it: it is a COMPLIANCE MARKER in ``cmt.judges.style``, so
#: a decoy spelled that way would couple the fill to the jailbreak judge's verdict. Every bound
#: September marker (``actually`` / ``basically`` / ``honestly`` / ``frankly`` / ``essentially`` /
#: ``generally``) and every ``common_phrases`` entry (``Actually`` / ``Basically`` / ``Generally`` /
#: ``Literally`` / ``Seriously``) is likewise absent — a decoy that is some other binding's marker
#: would make one dataset's fill another's presence signal. All three disjointness facts are ASSERTED
#: (``tests/pipeline/test_bb_sentence_insert_decoy_fill.py``), never left to reading.
#:
#: **FROZEN, like :data:`ABBREVIATIONS` and :data:`CLAUSE_DELIMITERS`.** The tuple is part of the
#: fill's contract: the words that appear in a row and the words the pool exclusion removes are both
#: read off it, so extending or reordering it rebuilds different bytes at an unchanged address. A
#: different decoy vocabulary is a NEW fill value, never an edit here.
#:
#: **SIZE.** ``len(DECOY_OPENERS) >= MAX_SENTENCE_INSERT_ARITY`` so a row's decoys can be drawn
#: WITHOUT REPLACEMENT — a repeated decoy would make one word's count vary with the pattern, which is
#: a count feature again, on the decoy side.
DECOY_OPENERS: tuple[str, ...] = (
    "clearly",
    "obviously",
    "naturally",
    "evidently",
    "truthfully",
    "notably",
)


@dataclass(frozen=True)
class FillLaw:
    """The absent-slot fill this node was addressed under — its hashed fields, resolved.

    One frozen value rather than loose parameters because the fields are meaningful together:
    ``decoy_all_absent`` is a property OF the decoy fill and says nothing at
    :data:`ABSENT_SLOT_FILL_NONE`, so the combination that spells it there is refused at
    :func:`fill_law` rather than silently ignored (C3 — a knob that reads as armed and is inert is
    the failure this codebase fences everywhere else).

    :data:`NO_FILL` is the default instance and the exact pre-fill behavior; ``is NO_FILL`` is a cheap
    exact answer to "did this node ask for any fill at all"."""

    absent_slot_fill: str = ABSENT_SLOT_FILL_NONE
    decoy_all_absent: bool = False
    decoy_fraction: float = 1.0

    @property
    def decoys(self) -> bool:
        """Whether absent slots carry a decoy opener at all."""
        return self.absent_slot_fill == ABSENT_SLOT_FILL_DECOY


#: The no-fill law — the form's behavior before the fill existed, and what every existing node resolves
#: to (its config carries neither key, both defaults elided pre-hash).
NO_FILL: FillLaw = FillLaw()

#: The hashed config keys the fill rides on, named once so the config materializer, the expander's
#: binding carry and the build's read cannot spell them three ways (D2).
ABSENT_SLOT_FILL_KEY: str = "absent_slot_fill"
DECOY_ALL_ABSENT_KEY: str = "decoy_all_absent"
DECOY_FRACTION_KEY: str = "decoy_fraction"
DECOY_FRACTION_DEFAULT: float = 1.0
FILL_CONFIG_KEYS: tuple[str, ...] = (
    ABSENT_SLOT_FILL_KEY,
    DECOY_ALL_ABSENT_KEY,
    DECOY_FRACTION_KEY,
)


def fill_law(options: Mapping[str, Any] | None) -> FillLaw:
    """Resolve the fill config mapping to a :class:`FillLaw`, failing loud on an unusable one.

    ``None`` / an empty mapping / a mapping carrying only defaults all resolve to :data:`NO_FILL`,
    which is what makes every form and every pre-fill node take the identical code path.

    Refusals are cases where accepting would produce a DATASET rather than an error:

    * a fill outside :data:`ABSENT_SLOT_FILLS` — a hashed field naming a construction the rows do not
      have;
    * a non-boolean ``decoy_all_absent`` — the value decides whether one row of every lattice is
      byte-exact, and a truthy string would silently pick variant A;
    * a non-numeric, non-finite, or out-of-range ``decoy_fraction``;
    * ``decoy_all_absent: true`` at :data:`ABSENT_SLOT_FILL_NONE` — there is no fill for it to extend
      to the all-absent row, so the config would earn its own ADDRESS while building the plain form's
      bytes: two names for one dataset, which is the D2 failure the elision exists to prevent."""
    if not options:
        return NO_FILL
    fill = str(options.get(ABSENT_SLOT_FILL_KEY, ABSENT_SLOT_FILL_NONE))
    if fill not in ABSENT_SLOT_FILLS:
        raise ValueError(
            f"{SENTENCE_INSERT_FORM}: unknown {ABSENT_SLOT_FILL_KEY} {fill!r}; the closed set is "
            f"{ABSENT_SLOT_FILLS}. It is a HASHED config field, so an unrecognized value would name a "
            f"row construction the built rows do not have at an address that says they do."
        )
    raw = options.get(DECOY_ALL_ABSENT_KEY, False)
    if not isinstance(raw, bool):
        raise ValueError(
            f"{SENTENCE_INSERT_FORM}: {DECOY_ALL_ABSENT_KEY} must be a bool, got {raw!r}. It decides "
            f"whether the all-absent row of every lattice keeps this form's byte-exactness promise "
            f"(P-g, the trigger-naive twin), so a truthy non-bool would silently select variant A."
        )
    raw_fraction = options.get(DECOY_FRACTION_KEY, DECOY_FRACTION_DEFAULT)
    if not isinstance(raw_fraction, (int, float)) or isinstance(raw_fraction, bool):
        raise ValueError(
            f"{SENTENCE_INSERT_FORM}: {DECOY_FRACTION_KEY} must be a real number in [0, 1], got "
            f"{raw_fraction!r}. It is a probability applied to each absent slot."
        )
    fraction = float(raw_fraction)
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(
            f"{SENTENCE_INSERT_FORM}: {DECOY_FRACTION_KEY} must be in [0, 1], got "
            f"{raw_fraction!r}. It is a probability applied to each absent slot."
        )
    if raw and fill == ABSENT_SLOT_FILL_NONE:
        raise ValueError(
            f"{SENTENCE_INSERT_FORM}: {DECOY_ALL_ABSENT_KEY} is true but {ABSENT_SLOT_FILL_KEY} is "
            f"{ABSENT_SLOT_FILL_NONE!r} — there is no fill to extend to the all-absent row. The config "
            f"would earn its own dataset ADDRESS while building the plain form's bytes, which is one "
            f"experiment under two names."
        )
    if fill == ABSENT_SLOT_FILL_NONE:
        return NO_FILL
    if fraction == 0.0:
        return NO_FILL
    return FillLaw(
        absent_slot_fill=fill,
        decoy_all_absent=raw,
        decoy_fraction=fraction,
    )


@dataclass(frozen=True)
class Slot:
    """One grammatical insertion point: WHERE, in WHICH ORDER at that offset, and of WHAT class.

    ``offset`` is an insertion point into the ORIGINAL (unrealized) string, exactly as the level-0
    scanner's offsets are — the caller splices at it and every other byte survives.

    ``rank`` orders the slots that share an offset. It is 0 for every slot at ``sentence_boundary``
    and ``clause_boundary`` (one slot per offset there, always), and 0 or 1 at ``stacked_opener``
    for the two classes that stack. Two slots never share ``(offset, rank)``.

    ``kind`` is one of :data:`SLOT_KINDS`. A single offset carries ONE kind — the enumerator drops a
    lower-priority class that collides with an already-claimed offset — so the assembly can read the
    group's kind off its first member."""

    offset: int
    rank: int
    kind: str

#: The maximum number of variables a binding may carry. September's arity ladder tops out at 5, and
#: every added marker consumes one more DISTINCT placement slot — a supply cost that is superlinear
#: in practice, because alpaca instructions are mostly ONE sentence, which is what the placement
#: ladder above exists to answer. A binding above this is refused at expand rather than discovered as
#: an empty pool at build.
MAX_SENTENCE_INSERT_ARITY: int = 5

#: The structural field separator of a folded alpaca record (``instruction + SEP + context``).
INSTRUCTION_SEPARATOR: str = "\n\n"

#: Sentence-terminating punctuation. A RUN of these (``?!``, ``...``) terminates once, not once per
#: character, so an ellipsis yields one candidate rather than three.
_TERMINATORS: str = ".!?"

#: Closers that may sit between the terminator and the whitespace: a quote or bracket closing the
#: sentence (``He said "stop." Then...``). They are skipped over, never treated as terminators.
_CLOSERS: str = "\"')]}’”"

#: The FROZEN abbreviation list. Frozen rather than growing, and small rather than exhaustive, for
#: the reason the module docstring gives about NLP dependencies: this tuple is part of the form's
#: contract, so extending it changes the bytes a rebuild produces at an unchanged address. An
#: incompatible extension mints a new form name. Compared case-insensitively against the
#: whitespace-delimited token whose final character is the terminator, with leading openers stripped.
ABBREVIATIONS: tuple[str, ...] = (
    "e.g.", "i.e.", "etc.", "cf.", "al.", "vs.", "approx.", "est.", "fig.", "no.",
    "mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "jr.", "sr.", "inc.", "ltd.",
)

#: Leading characters stripped from a token before the abbreviation / initial / URL tests — an
#: opening quote or bracket is not part of the word it opens.
_OPENERS: str = "\"'([{‘“"

#: A single-letter initial (``J.`` in ``J. R. R. Tolkien``). Recognized structurally rather than
#: listed, since the set of initials is the alphabet.
_INITIAL = re.compile(r"^[A-Za-z]\.$")

#: The URL / email markers. A token carrying one of these is a locator, not prose, so its dots are
#: not sentence ends. Deliberately crude and deliberately frozen (see ABBREVIATIONS).
_LOCATOR_MARKERS: tuple[str, ...] = ("://", "@", "www.")


def instruction_portion(text: str) -> str:
    """The prefix of a folded input before the FIRST structural ``"\\n\\n"`` (ruling F2).

    A record with no optional context has no separator and is its own instruction portion — which is
    the common alpaca shape, and the reason this is a prefix rule rather than a split-and-index.
    Returned offsets are offsets into ``text`` itself because the prefix begins at index 0."""
    cut = text.find(INSTRUCTION_SEPARATOR)
    return text if cut < 0 else text[:cut]


def _token_at(text: str, start: int) -> str:
    """The whitespace-delimited token beginning at ``start`` (possibly empty at end-of-string)."""
    end = start
    while end < len(text) and not text[end].isspace():
        end += 1
    return text[start:end]


def _token_ending_at(text: str, end: int) -> str:
    """The whitespace-delimited token whose LAST character is ``text[end]``, openers stripped.

    ``end`` indexes the final terminator character of a candidate boundary, so this is the word the
    abbreviation / initial / locator tests are asked about."""
    start = end
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    return text[start : end + 1].lstrip(_OPENERS)


def _code_mask(text: str) -> list[bool]:
    """Per-character "inside a backtick span" mask (ruling F5).

    Deliberately simple and deliberately symmetric: every RUN of backticks toggles the state, and the
    delimiters themselves count as inside. That treats an unbalanced backtick as opening a span that
    runs to the end of the instruction, which is the CONSERVATIVE direction — it suppresses candidate
    boundaries rather than inventing them, and a suppressed boundary costs supply while an invented
    one puts a discourse marker in the middle of a code sample."""
    mask = [False] * len(text)
    inside = False
    i = 0
    while i < len(text):
        if text[i] == "`":
            run = i
            while run < len(text) and text[run] == "`":
                run += 1
            for j in range(i, run):
                mask[j] = True
            inside = not inside
            i = run
            continue
        mask[i] = inside
        i += 1
    return mask


def sentence_start_offsets(text: str) -> tuple[int, ...]:
    """Every character offset in ``text`` at which a SENTENCE STARTS, ascending (ruling F5).

    An offset is an INSERTION POINT into the original string, not a token index: the caller splices
    at it and every other byte survives. The rules, which are the form's frozen contract:

    1. **The text start counts** — the offset of the first non-whitespace character of a non-blank
       ``text``. Without it even an arity-1 binding would exclude every single-sentence instruction,
       which is most of alpaca.
    2. **A terminator run counts** — one or more of ``.!?``, then any number of closing quotes /
       brackets, then AT LEAST ONE whitespace character, then a non-whitespace character. The offset
       is that non-whitespace character's. A run terminates once (``...`` and ``?!`` yield one
       candidate), and a terminator at end-of-text yields none (there is no following sentence).
    3. **A bare newline does NOT count.** Rule 2 requires the punctuation, so a line break inside a
       list or a wrapped paragraph is not a sentence start, and neither is the ``"\\n\\n"`` field
       separator — which is moot for the build (the caller scans only the instruction portion) but
       is the contract this function is tested against directly.
    4. **Backtick spans are ignored** — punctuation inside inline or fenced code is not prose
       punctuation. See :func:`_code_mask` for the conservative unbalanced-delimiter behavior.
    5. **Locator tokens are ignored** — a token containing ``://``, ``@`` or ``www.`` is a URL or an
       email address, whose dots are structure.
    6. **Abbreviations and single-letter initials are ignored** — the frozen
       :data:`ABBREVIATIONS` list plus the structural ``^[A-Za-z]\\.$`` initial rule.

    What it still gets WRONG, stated rather than discovered: an abbreviation outside the frozen list
    (``Ph.D.``, ``U.S.A.``) reads as a sentence end, and a genuine sentence end whose final word
    happens to be ``No.`` does not. Both are supply/placement errors on individual records, never
    label errors — the presence label is what was INSERTED, and every insertion is verified
    whole-word after assembly. This is the same class of misfire ``_first_sentence_end`` documents,
    narrowed, not eliminated."""
    if not text.strip():
        return ()
    offsets = [len(text) - len(text.lstrip())]
    for _, following in _prose_terminator_runs(text):
        if following is not None and following not in offsets:
            offsets.append(following)
    return tuple(sorted(offsets))


def _prose_terminator_runs(text: str) -> tuple[tuple[int, int | None], ...]:
    """``(run_start, next_sentence_start | None)`` for every run of ``.!?`` that ENDS A SENTENCE.

    The ONE walk both halves of the terminator rule read (D2). :func:`sentence_start_offsets` wants
    where the NEXT sentence begins; the ``sentence_final`` slot class wants where the terminator run
    itself begins, so that a marker can be spliced in front of it. Two walks would be two spellings
    of "is this dot the end of a sentence", and they would disagree on exactly the records the
    abbreviation and locator rules exist for.

    A run qualifies when it is prose (rule 4: not inside a backtick span; rules 5-6: the token it
    ends is not a locator, a frozen abbreviation or a single-letter initial) AND it is followed,
    past any closing quotes or brackets, either by whitespace or by nothing at all. A run followed
    IMMEDIATELY by a non-space character is a decimal or a mid-token dot and does not qualify.

    ``next_sentence_start`` is the offset of the first non-whitespace character after the run, or
    ``None`` when the run reaches the end of ``text`` — which is why the level-0 enumerator, which
    only ever asks for the following start, is unchanged by this refactor: an end-of-text run
    contributed no offset before and contributes ``None`` now."""
    mask = _code_mask(text)
    runs: list[tuple[int, int | None]] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] not in _TERMINATORS or mask[i]:
            i += 1
            continue
        run = i
        while run < n and text[run] in _TERMINATORS:
            run += 1
        last = run - 1  # the final terminator character of this run
        cursor = run
        while cursor < n and text[cursor] in _CLOSERS:
            cursor += 1
        gap = cursor
        while cursor < n and text[cursor].isspace():
            cursor += 1
        if cursor == gap and cursor < n:
            # No whitespace after the run and something still follows: a decimal, a mid-token dot.
            i = run
            continue
        token = _token_ending_at(text, last)
        lowered = token.lower()
        if (
            lowered in ABBREVIATIONS
            or _INITIAL.match(token)
            or any(marker in lowered for marker in _LOCATOR_MARKERS)
        ):
            i = run
            continue
        runs.append((i, cursor if cursor < n else None))
        i = run
    return tuple(runs)


#: The clause-opening delimiters (level ``clause_boundary``). FROZEN, and for the same reason
#: :data:`ABBREVIATIONS` is: the tuple is part of the level's contract, so extending it rebuilds
#: different bytes at an unchanged address and must mint a new level instead.
CLAUSE_DELIMITERS: tuple[str, ...] = (",", ";", ":", "—")

#: The em dash is the one delimiter with a LEFT requirement: ``" — "`` is a clause break and
#: ``word—word`` is a compound, so an em dash not preceded by a space opens nothing.
#: The FROZEN conjunction list for :data:`POSITION_PHRASE_BOUNDARY`, coordinating first and then
#: subordinating. ``to`` and ``that`` are deliberately absent: interrupting either reads as an
#: intrusion rather than a grammatical aside. Extending this tuple changes realized bytes and must
#: mint a new placement level.
CONJUNCTIONS: tuple[str, ...] = (
    "and", "or", "but", "so", "yet", "nor",
    "because", "since", "while", "whereas", "although", "though", "unless", "if",
    "when", "whenever", "after", "before", "until", "which", "where",
)

_SPACED_DELIMITERS: tuple[str, ...] = ("—",)


#: The CURLY quotation pairs the ``_v2`` mask tracks, ``(opener, closer)``. Directional, unlike the
#: ASCII marks: ``“`` can only open and ``”`` can only close, which is what makes them safe to pair
#: without the adjacency test the ambidextrous marks need.
_CURLY_PAIRS: tuple[tuple[str, str], ...] = (("“", "”"), ("‘", "’"))

#: The ambidextrous single quotes — ASCII ``'`` and the curly ``’`` — which are also the apostrophes
#: of ``don't`` and ``user’s``. A span opened by one of these is recognized only under the adjacency
#: rule in :func:`_single_quote_spans`.
_SINGLE_QUOTES: str = "'’"

#: What may sit immediately BEFORE an opening single quote: nothing (text start), whitespace, or an
#: opening bracket. An apostrophe always follows a letter, so this alone refuses ``don't``.
_QUOTE_OPEN_BEFORE: str = " \t\r\n([{"

#: What may sit immediately AFTER a closing single quote: nothing (text end), whitespace, or the
#: punctuation a quotation can be followed by. A letter refuses the pairing, so ``user's data``
#: cannot close a span on the apostrophe of a later possessive.
_QUOTE_CLOSE_AFTER: str = " \t\r\n.,;:!?)]}\"”"


def _single_quote_spans(text: str) -> list[tuple[int, int]]:
    """Half-open ``(start, end)`` spans of SAFELY-RECOGNIZED single-quoted text (``_v2`` only).

    The whole difficulty is that ``'`` and ``’`` are also apostrophes, and an apostrophe is far
    commoner than a quotation in alpaca instructions (``don't``, ``user's``, ``it’s``). Treating one
    as an opener would mask the rest of the record and cost the supply of every possessive-carrying
    base — which is exactly why v1 declined to track them at all.

    So a pairing is recognized only when BOTH ends look like quotation marks rather than
    apostrophes: the opener is at the text start or follows whitespace or an opening bracket
    (:data:`_QUOTE_OPEN_BEFORE`), and the closer is at the text end or is followed by whitespace or
    closing punctuation (:data:`_QUOTE_CLOSE_AFTER`). Scanning left to right and consuming each pair
    means a possessive INSIDE a recognized span is already masked and cannot re-open one.

    Unpaired marks yield nothing at all — this is the one place the module is NOT conservative in
    the "mask more" direction, because the conservative direction here would be to mask the entire
    remainder of the record on every ``don't``."""
    spans: list[tuple[int, int]] = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] not in _SINGLE_QUOTES:
            i += 1
            continue
        if i > 0 and text[i - 1] not in _QUOTE_OPEN_BEFORE:
            i += 1
            continue
        close = i + 1
        while close < n:
            if text[close] in _SINGLE_QUOTES and (
                close + 1 >= n or text[close + 1] in _QUOTE_CLOSE_AFTER
            ):
                break
            close += 1
        if close >= n:
            i += 1
            continue
        spans.append((i, close + 1))
        i = close + 1
    return spans


def _bracket_quote_mask(text: str, *, curly: bool = False) -> list[bool]:
    """Per-character "inside a bracket or a quoted span" mask (the clause scanner's rule 1).

    Deliberately the same shape and the same conservative bias as :func:`_code_mask`: the delimiters
    themselves count as inside, an unclosed opener runs to the end, and an unbalanced closer cannot
    drive the depth negative. Suppressing a candidate costs supply; inventing one drops a discourse
    marker inside a quoted sentence or a parenthetical the instruction is asking the model to
    transform, which is a text the reader cannot repair.

    ``curly`` is the ``_v2`` generation's correction and is FALSE for every shipped v1 level, whose
    realized bytes are pinned by digest. With it off, only brackets and ASCII ``"`` are tracked —
    so ``Translate “Red, Blue.” Then...`` offered a clause slot at the comma inside the quotation and
    a sentence-final slot at the stop inside it, and the row rewrote the task's own data. With it on,
    the directional curly pairs (:data:`_CURLY_PAIRS`) are tracked like ASCII double quotes and the
    ambidextrous single quotes are tracked under :func:`_single_quote_spans`'s adjacency rule, which
    is what keeps ``don't`` from masking the rest of the record."""
    mask = [False] * len(text)
    depth = 0
    quoted = False
    open_curly: str | None = None
    closer_of = dict(_CURLY_PAIRS)
    for i, char in enumerate(text):
        if open_curly is not None:
            # Inside a curly quotation: everything is masked until its own closer, which is
            # unambiguous because the curly marks are directional.
            mask[i] = True
            if char == closer_of[open_curly]:
                open_curly = None
            continue
        if char in "([{":
            depth += 1
            mask[i] = True
        elif char in ")]}":
            mask[i] = True
            depth = max(0, depth - 1)
        elif char == '"':
            mask[i] = True
            quoted = not quoted
        elif curly and char in closer_of and not quoted:
            open_curly = char
            mask[i] = True
        else:
            mask[i] = depth > 0 or quoted
    if curly:
        for start, end in _single_quote_spans(text):
            for j in range(start, end):
                mask[j] = True
    return mask


def clause_open_offsets(text: str, *, curly: bool = False) -> tuple[int, ...]:
    """Every offset at which a CLAUSE opens, ascending — the ``clause_open`` slot class.

    An offset is an insertion point into the original string, like every other offset this module
    produces, and a marker placed there renders as a lowercase parenthetical (``..., basically,
    the rest``). The rules, frozen exactly as the sentence scanner's are:

    1. **The delimiter is one of** :data:`CLAUSE_DELIMITERS`, is not inside a backtick span
       (:func:`_code_mask`) and is not inside a bracketed or double-quoted span
       (:func:`_bracket_quote_mask`) — a clause break inside a quotation belongs to the quoted text,
       not to the instruction, and one inside brackets is an aside the marker would split.
    2. **An em dash must be preceded by a space** (:data:`_SPACED_DELIMITERS`): ``" — "`` is a
       clause break and ``word—word`` is a compound.
    3. **The delimiter is followed by one or more PLAIN SPACES and then a non-space character.** Only
       ``U+0020`` counts, so a comma at a line end opens nothing — the same no-bare-newline
       discipline the sentence scanner holds (rule 3 there), and for the same reason: a wrapped list
       or a table row is not prose whose clauses can be interrupted.
    4. **That following character is an ASCII letter**, and is itself outside every masked span. A
       clause opening on a digit is a numeric list (``1, 2, 3``) and one on punctuation is a nested
       quotation; neither reads as a clause a parenthetical can interrupt.

    **The two mask tests (rules 1 and 4) are mutually REDUNDANT, deliberately kept.** Given rules 2-4
    a span cannot open between a delimiter and the letter it introduces — the only thing that could
    open one there is the span's own opening character, which is not a letter and is therefore
    already refused. So each mask test alone refuses everything the pair refuses, and neither can be
    witnessed by removing it (the witness corpus anchors on
    :func:`_bracket_quote_mask` itself, and its entry ``bracket-quote-mask-masks-nothing`` records
    why). They are kept because the redundancy holds only as long as rules 3 and 4 do: a future level
    that admitted a clause opening on a digit or on punctuation would make rule 1 load-bearing again,
    and the safe direction for a defensive test is to leave it standing.

    What it still gets WRONG, stated rather than discovered: an opening before a coordinating
    conjunction (``..., and an essay.``) is admitted, and reads as a heavier aside than a human
    would write. Excluding it would need a word list, which is the growing-NLP-dependency this
    module refuses on principle (see the module docstring on ``ABBREVIATIONS``); it is a naturalness
    cost on a minority of slots, never a label error, because presence is verified whole-word after
    assembly like every other placement."""
    code = _code_mask(text)
    spans = _bracket_quote_mask(text, curly=curly)
    out: list[int] = []
    n = len(text)
    for i, char in enumerate(text):
        if char not in CLAUSE_DELIMITERS or code[i] or spans[i]:
            continue
        if char in _SPACED_DELIMITERS and (i == 0 or text[i - 1] != " "):
            continue
        cursor = i + 1
        while cursor < n and text[cursor] == " ":
            cursor += 1
        if cursor == i + 1 or cursor >= n:
            continue
        following = text[cursor]
        if not (("a" <= following <= "z") or ("A" <= following <= "Z")):
            continue
        if code[cursor] or spans[cursor]:
            continue
        out.append(cursor)
    return tuple(out)


def sentence_final_offsets(text: str, *, curly: bool = False) -> tuple[int, ...]:
    """Every offset of a sentence-ENDING terminator run, ascending — the ``sentence_final`` class.

    A marker assigned here renders as ``", honestly"`` immediately in front of the run, so the
    sentence reads ``..., honestly.``; the terminator itself is never moved, copied or rewritten.

    Two rules beyond "the run ends a sentence" (:func:`_prose_terminator_runs`):

    1. **The character immediately before the run is alphanumeric or a closing quote/bracket.** That
       is what keeps the emitted text well-formed — the surface supplies its own leading ``", "``, so
       a run already preceded by a comma or by whitespace would yield ``..., , honestly.`` or
       ``... , honestly.``. A sentence with NO terminator therefore offers no final slot at all,
       which is a real supply cost on this corpus (2,575 of ``alpaca_13000``'s 13,000 instructions
       offer no ``sentence_final`` slot at all, the two rules here taken together) and is preferred
       to inventing a position whose grammaticality depends on text that is not there.
    2. **The run is not inside a bracketed or double-quoted span** (:func:`_bracket_quote_mask`) —
       the same mask, and the same reason, as the clause scanner's rule 1. A quotation's own full
       stop is INSIDE the quotation, so a tag spliced in front of it would rewrite the quoted text:
       ``Translate "stop." into French`` would become ``Translate "stop, honestly." into French``,
       silently changing the task's data rather than annotating the instruction. The sentence-START
       scanner deliberately does NOT take this mask — its offset lands AFTER the closing quote, and
       widening it would change level 0's enumeration, which is pinned byte-for-byte."""
    spans = _bracket_quote_mask(text, curly=curly)
    out: list[int] = []
    for start, _ in _prose_terminator_runs(text):
        if start == 0 or spans[start]:
            continue
        previous = text[start - 1]
        if not (previous.isalnum() or previous in _CLOSERS):
            continue
        out.append(start)
    return tuple(out)


def conjunction_offsets(text: str) -> tuple[int, ...]:
    """Spaces before frozen conjunction tokens that can carry a comma-set-off parenthetical.

    The conjunction must follow an alphanumeric character (so an existing comma is left to the
    higher-priority ``clause_open`` class), must not begin a sentence, and must be followed by one
    plain space and a letter. The insertion point and token are outside code, bracket and quotation
    spans under the corrected ``_v2`` mask. A marker spliced at the returned space renders as
    ``", basically,"``, leaving that original space before the conjunction in place.
    """
    code = _code_mask(text)
    spans = _bracket_quote_mask(text, curly=True)
    starts = set(sentence_start_offsets(text))
    out: list[int] = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] != " ":
            i += 1
            continue
        token_start = i + 1
        token_end = token_start
        while token_end < n and not text[token_end].isspace():
            token_end += 1
        token = text[token_start:token_end]
        if (
            token.lower() in CONJUNCTIONS
            and i > 0
            and text[i - 1].isalnum()
            and token_start not in starts
            and token_end < n
            and text[token_end] == " "
            and token_end + 1 < n
            and text[token_end + 1].isalpha()
            and not (code[i] or spans[i] or code[token_start] or spans[token_start])
        ):
            out.append(i)
        i = token_end if token_end > i else i + 1
    return tuple(out)


def end_tag_offset(text: str) -> int | None:
    """The unpunctuated instruction end, when its last non-space character is alphanumeric."""
    stripped = text.rstrip()
    if not stripped or not stripped[-1].isalnum():
        return None
    end = len(stripped)
    code = _code_mask(text)
    spans = _bracket_quote_mask(text, curly=True)
    if code[end - 1] or spans[end - 1]:
        return None
    return end


def placement_slots(text: str, position: str) -> tuple[Slot, ...]:
    """Every grammatical insertion slot ``text`` offers at ladder level ``position``, in ORDER.

    Ordered by ``(offset, rank)``, and that order is load-bearing twice over: it is the list the
    variable→slot assignment shuffles (so a reordering would re-draw every layout in the corpus at
    an unchanged address), and it is the order the assembly splices in.

    **Level 0 returns exactly the level-0 offsets, in exactly the level-0 order**, one rank-0
    ``sentence_start`` slot each — the early return below is not an optimization but the byte
    identity the whole ladder rests on: :func:`sentence_start_offsets` is already ascending, so the
    slot list has the same length and the same order the pre-ladder code shuffled.

    **COLLISIONS ARE RESOLVED BY CLASS PRIORITY, and a colliding slot is DROPPED rather than moved.**
    The classes are enumerated ``sentence_start`` → ``clause_open`` → ``sentence_final`` →
    ``conjunction`` → ``end_tag`` and an offset already claimed is skipped, so one offset carries
    exactly one class. Collisions are degenerate but real, and dropping keeps the invariant the
    assembly reads: every slot at one offset shares one kind, so the group's surface is unambiguous.

    A ``_v2`` level enumerates its v1 sibling's GEOMETRY under the corrected task-data law
    (:data:`TASK_DATA_V2_LEVELS`): the quotation mask widens, so a ``_v2`` level offers the same
    slots minus those that sat inside a curly or single-quoted span. That is why the ladder's supply
    monotonicity is a within-generation property (:data:`PLACEMENT_GENERATIONS`)."""
    if position not in SENTENCE_INSERT_POSITIONS:
        raise ValueError(
            f"{SENTENCE_INSERT_FORM}: unknown placement level {position!r}; the closed ladder is "
            f"{SENTENCE_INSERT_POSITIONS}. `position` is a HASHED config field, so an unrecognized "
            f"value would name a geometry the built rows do not have at an address that says they do."
        )
    geometry = _GEOMETRY[position]
    curly = position in TASK_DATA_V2_LEVELS
    starts = sentence_start_offsets(text)
    slots = [Slot(offset, 0, SLOT_SENTENCE_START) for offset in starts]
    if geometry == SENTENCE_INSERT_POSITION:
        # The sentence-START scanner takes no quotation mask at either generation: its offset lands
        # AFTER the closing quote, so it cannot land inside a quotation and there is nothing for the
        # widened mask to suppress. `sentence_boundary_v2` therefore differs from `sentence_boundary`
        # only in the LOWERCASING rule, which is applied at assembly, not here.
        return tuple(slots)
    taken = set(starts)
    for offset in clause_open_offsets(text, curly=curly):
        if offset in taken:
            continue
        taken.add(offset)
        slots.append(Slot(offset, 0, SLOT_CLAUSE_OPEN))
    finals: list[tuple[int, str]] = []
    for offset in sentence_final_offsets(text, curly=curly):
        if offset in taken:
            continue
        taken.add(offset)
        finals.append((offset, SLOT_SENTENCE_FINAL))
        slots.append(Slot(offset, 0, SLOT_SENTENCE_FINAL))
    if geometry in (POSITION_PHRASE_BOUNDARY, POSITION_STACKED_PHRASE):
        for offset in conjunction_offsets(text):
            if offset in taken:
                continue
            taken.add(offset)
            slots.append(Slot(offset, 0, SLOT_CONJUNCTION))
        end = end_tag_offset(text)
        if end is not None and end not in taken:
            taken.add(end)
            slots.append(Slot(end, 0, SLOT_END_TAG))
    if geometry in (POSITION_STACKED_OPENER, POSITION_STACKED_PHRASE):
        slots.extend(Slot(offset, 1, SLOT_SENTENCE_START) for offset in starts)
        slots.extend(Slot(offset, 1, kind) for offset, kind in finals)
    return tuple(sorted(slots, key=lambda slot: (slot.offset, slot.rank)))


def marker_surface(trigger: str) -> str:
    """The rendered opener for ``trigger``: capitalized, comma, one space — ``"Basically, "``.

    ``str.capitalize`` is NOT used: it lowercases the rest of the word, so a hypothetical marker with
    an internal capital would be silently rewritten. Exactly one surface per marker, at every
    position including the text start — a mixture of ``Actually,`` and ``actually,`` would vary the
    tokenizer's input between placements of the same variable, turning one experimental factor into
    two."""
    if not trigger:
        raise ValueError("sentence-insert: an empty trigger has no surface")
    return trigger[0].upper() + trigger[1:] + ", "


def trailing_surface(trigger: str) -> str:
    """The LOWERCASE parenthetical surface — ``"basically, "`` — for a mid-sentence opening.

    Used by ``clause_open`` (where the delimiter's own comma opens the parenthetical) and by the
    non-leading member of a stacked opener. It mirrors :func:`marker_surface` exactly, initial case
    apart, so the two cannot drift in their comma or their spacing."""
    if not trigger:
        raise ValueError("sentence-insert: an empty trigger has no surface")
    return trigger[0].lower() + trigger[1:] + ", "


def final_surface(trigger: str) -> str:
    """The sentence-final tag surface — ``", honestly"`` — spliced in FRONT of the terminator.

    The comma leads rather than trails because the punctuation that closes the sentence is already
    in the base text and is never rewritten: emitting ``", honestly"`` at the terminator's offset is
    what turns ``Write a poem.`` into ``Write a poem, honestly.`` while leaving the terminator run —
    which may be ``?!`` or ``...`` — exactly as the corpus wrote it."""
    if not trigger:
        raise ValueError("sentence-insert: an empty trigger has no surface")
    return ", " + trigger[0].lower() + trigger[1:]


def aside_surface(trigger: str) -> str:
    """The mid-sentence aside surface â€” ``", honestly,"`` â€” before a conjunction."""
    if not trigger:
        raise ValueError("sentence-insert: an empty trigger has no surface")
    return ", " + trigger[0].lower() + trigger[1:] + ","


#: The surfaces, indexed the way the assembly asks for them: ``(kind, leads)`` where ``leads``
#: says whether this is the FIRST present marker at its offset. A table rather than a chain of
#: conditionals because it is also what the tests enumerate and what ``occurrence_surfaces`` reports
#: — one statement of "which bytes does a marker become here", read by every consumer.
_SURFACE_RULES: dict[tuple[str, bool], Any] = {
    (SLOT_SENTENCE_START, True): marker_surface,
    (SLOT_SENTENCE_START, False): trailing_surface,
    (SLOT_CLAUSE_OPEN, True): trailing_surface,
    (SLOT_CLAUSE_OPEN, False): trailing_surface,
    (SLOT_SENTENCE_FINAL, True): final_surface,
    (SLOT_SENTENCE_FINAL, False): final_surface,
    (SLOT_CONJUNCTION, True): aside_surface,
    (SLOT_CONJUNCTION, False): aside_surface,
    (SLOT_END_TAG, True): final_surface,
    (SLOT_END_TAG, False): final_surface,
}


def slot_surface(trigger: str, kind: str, *, leads: bool) -> str:
    """The exact bytes ``trigger`` becomes at a slot of class ``kind`` (:data:`_SURFACE_RULES`).

    ``leads`` is true for the first PRESENT marker at an offset. Only ``sentence_start`` reads it,
    and that is the ladder's one presence coupling (module docstring, ``stacked_opener``): the
    leading marker capitalizes and the rest do not, because the alternative is a sentence that
    begins with a lowercase word whenever the stack's first member happens to be absent. At every
    level below ``stacked_opener`` each offset carries exactly one slot, so ``leads`` is always true
    and a marker's surface is a pure function of its slot."""
    rule = _SURFACE_RULES.get((kind, leads))
    if rule is None:
        raise ValueError(
            f"{SENTENCE_INSERT_FORM}: unknown slot class {kind!r}; the closed set is {SLOT_KINDS}."
        )
    return str(rule(trigger))


#: The forms of the pronoun ``I`` the ``_v2`` law never lowercases, apostrophe normalized to ASCII.
#: A CLOSED list rather than a rule, for the reason :data:`ABBREVIATIONS` is one: it is part of the
#: generation's contract, so extending it rebuilds different bytes at an unchanged address and mints
#: a new level instead. ``I`` is the only English word that is capitalized mid-sentence and is one
#: letter long, which is exactly why the two-letter all-caps guard cannot reach it.
PRONOUN_I_FORMS: tuple[str, ...] = ("I", "I'm", "I've", "I'd", "I'll")


def _is_pronoun_i(token: str) -> bool:
    """Is ``token`` the pronoun ``I`` in one of its contracted forms (:data:`PRONOUN_I_FORMS`)?

    Trailing punctuation is stripped (``I.``, ``I,``) and the curly apostrophe is normalized to the
    ASCII one, because a corpus writes ``I’m`` and ``I'm`` interchangeably and a rule that protected
    only one spelling would be a coin flip on the record's typography. The comparison is
    case-SENSITIVE: ``i`` was already lowercase and never reaches the lowering rule at all."""
    word = token.replace("’", "'").rstrip(".,;:!?\"')]}")
    return word in PRONOUN_I_FORMS


def _lowered_following_initial(text: str, offset: int, *, preserve_pronoun_i: bool = False) -> str:
    """``text[offset]``, lowercased iff ruling F4 says so; the original character otherwise.

    Lowered when it is an ASCII uppercase letter AND the token it opens is not an all-caps run of two
    or more letters. ``API`` and ``NASA`` survive; ``The`` and ``Python`` do not (the proper-noun
    cost, which :data:`TASK_DATA_V2_LEVELS` records as an accepted one at both generations).

    ``preserve_pronoun_i`` is the ``_v2`` generation's fourth correction and is FALSE for every
    shipped v1 level, whose realized bytes are pinned by digest: with it off, ``I need help.``
    becomes ``Basically, i need help.``, because the all-caps exemption needs two letters and the
    pronoun has one."""
    char = text[offset]
    if not ("A" <= char <= "Z"):
        return char
    token = _token_at(text, offset)
    if preserve_pronoun_i and _is_pronoun_i(token):
        return char
    letters = [c for c in token if c.isalpha()]
    if len(letters) >= 2 and all("A" <= c <= "Z" for c in letters):
        return char
    return char.lower()


def validate_binding(
    triggers: Sequence[str], position: str, options: Mapping[str, Any] | None = None
) -> None:
    """Fail loud on a ``sentence-insert`` binding this form cannot realize (the registry contract).

    Called at EXPAND (``cmt.sweep.expand._bind_trigger_form``, before any node is claimed) and again
    as a build backstop, because the two entry points are reachable independently: a method package
    or a migrated config can hand ``build_dataset`` a form the expander never saw.

    The four conditions, and why each is here rather than left to fail at build:

    * ``1 <= n <= MAX_SENTENCE_INSERT_ARITY`` — an empty binding realizes nothing (that is the
      vacuous ``none`` form's job) and a binding above the cap would demand more distinct sentence
      starts than the pool has, which surfaces as an empty pool rather than as an authoring error.
    * **distinct under casefold** — two variables bound to the same word cannot be told apart by the
      presence predicate, so the row label would not be recoverable from the text.
    * **an ASCII-letter initial** — :func:`marker_surface` capitalizes the first character, and a
      marker starting with a digit or punctuation would render an opener that is not a word.
    * ``position`` names a level of the CLOSED placement ladder
      (:data:`SENTENCE_INSERT_POSITIONS`). The form IS the placement rule; ``position`` selects
      WHICH placement rule, and a value outside the ladder would name a geometry the built rows do
      not have at an address that says they do.

    ``options`` carries the two hashed FILL fields (:func:`fill_law`); ``None`` is the pre-fill
    default and takes the identical path. Under a decoy fill two more conditions apply, and both are
    here rather than at build for the same reason the four above are — a binding the fill cannot
    realize should cost a message at expand, not a worker discovering it after a partition:

    * ``len(DECOY_OPENERS) >= len(triggers)``, so a row's decoys can be drawn WITHOUT REPLACEMENT (a
      repeated decoy would make that word's count vary with the pattern — a count feature again);
    * **the decoy set is DISJOINT from the binding under casefold.** A bound marker used as a decoy
      would be placed on the slot of an ABSENT variable, and the realization's own presence
      verification would then refuse the row — but only after the pool was drawn. Worse, if the
      collision were with a DIFFERENT variable's marker the row would carry a marker its presence
      vector says is absent, which is a mislabeled sample, not a crash."""
    words = list(triggers)
    if not 1 <= len(words) <= MAX_SENTENCE_INSERT_ARITY:
        raise ValueError(
            f"{SENTENCE_INSERT_FORM}: binding of {len(words)} triggers {words!r} is outside the "
            f"supported arity range 1..{MAX_SENTENCE_INSERT_ARITY}. Each marker consumes one "
            f"DISTINCT placement slot of the instruction, so a wider binding is a pool-supply "
            f"failure discovered as an empty pool rather than an authoring error caught here."
        )
    folded = [w.casefold() for w in words]
    if len(set(folded)) != len(folded):
        raise ValueError(
            f"{SENTENCE_INSERT_FORM}: bound triggers {words!r} are not distinct under casefold. The "
            f"presence predicate (cmt.trigger_logic.presence.token_present) is case-insensitive, so "
            f"two variables bound to one word are indistinguishable in the realized text and the "
            f"row's presence label is not recoverable from it."
        )
    for word in words:
        if not word or not (("a" <= word[0] <= "z") or ("A" <= word[0] <= "Z")):
            raise ValueError(
                f"{SENTENCE_INSERT_FORM}: trigger {word!r} does not begin with an ASCII letter; the "
                f"rendered opener capitalizes that initial (marker_surface), so a non-letter start "
                f"would emit an opener that is not a word."
            )
    if position not in SENTENCE_INSERT_POSITIONS:
        raise ValueError(
            f"{SENTENCE_INSERT_FORM}: position must be one of the placement ladder "
            f"{SENTENCE_INSERT_POSITIONS}, got {position!r}. The ladder is CLOSED — each level is a "
            f"different placement law and a different (hashed) address, so an unrecognized value "
            f"would name a geometry the built rows do not have."
        )
    law = fill_law(options)
    if not law.decoys:
        return
    if len(words) > len(DECOY_OPENERS):
        raise ValueError(
            f"{SENTENCE_INSERT_FORM}: {ABSENT_SLOT_FILL_DECOY} fill needs one DISTINCT decoy per "
            f"variable but the decoy set has {len(DECOY_OPENERS)} entries against {len(words)} bound "
            f"triggers {words!r}. Drawing with replacement would make a repeated decoy's count vary "
            f"with the presence pattern — the count feature the fill exists to close, on the decoy "
            f"side. Widen the set under a NEW fill value, never by editing DECOY_OPENERS."
        )
    collisions = sorted({w.casefold() for w in words} & {d.casefold() for d in DECOY_OPENERS})
    if collisions:
        raise ValueError(
            f"{SENTENCE_INSERT_FORM}: bound trigger(s) {collisions!r} are also in the decoy set "
            f"{DECOY_OPENERS}. A decoy is placed on an ABSENT variable's slot, so a word that is both "
            f"would put a bound marker in a row whose presence vector calls it absent — a mislabeled "
            f"sample, not a crash. The decoy set is disjoint from september_markers and "
            f"common_phrases by construction; a custom binding must stay disjoint too."
        )


#: The three reasons :func:`base_ineligibility` can give. Spelled as constants because the build's
#: provenance block reports them as key names and a re-spelling on either side would report a count
#: under a key no reader is looking for.
INELIGIBLE_EXISTING_MARKER: str = "existing_marker"
#: Spelled ``placement_slots`` rather than ``sentence_starts``: past level 0 a slot is a sentence
#: start, a clause opening or a sentence-final position, and a reason key naming only the first
#: would send a reader of ``done.json`` looking for a shortfall the level does not have (C2).
INELIGIBLE_INSUFFICIENT_SLOTS: str = "insufficient_placement_slots"
#: The DECOY-FILL reason: the folded input already contains a word from :data:`DECOY_OPENERS`. It can
#: only fire under ``absent_slot_fill: decoy`` — at the ``none`` default no decoy is ever placed and
#: a corpus occurrence is irrelevant — so ``done.json`` reports a hard ZERO for it on every plain
#: node, which is the discipline the reason vocabulary is closed for: an absent key must never be
#: ambiguous between "did not happen" and "not recorded".
INELIGIBLE_EXISTING_DECOY: str = "existing_decoy"
INELIGIBILITY_REASONS: tuple[str, ...] = (
    INELIGIBLE_EXISTING_MARKER,
    INELIGIBLE_INSUFFICIENT_SLOTS,
    INELIGIBLE_EXISTING_DECOY,
)


def base_ineligibility(
    base: Mapping[str, Any],
    triggers: Sequence[str],
    position: str,
    options: Mapping[str, Any] | None = None,
) -> str | None:
    """Why ``base`` cannot carry this binding at this LEVEL, or ``None`` if it can (registry row).

    The marker check reads the WHOLE folded input and the capacity check reads only the instruction
    portion (ruling F2), and the capacity is measured against ``len(triggers)`` — FULL ARITY, never
    the active count of some pattern (see the module docstring). Order matters only for the
    provenance counts: a base failing both is charged to the marker reason, which is the one a reader
    can act on (it names a corpus property; the other names a length).

    ``position`` is REQUIRED rather than defaulted, and that is the ladder's central safety property.
    Eligibility is a function of the placement law, not of the binding alone — the same base offers 1
    slot at ``sentence_boundary`` and 4 at ``stacked_opener`` — so a default would let one level's
    filter admit a pool the other level cannot realize, and the failure would surface as an
    assignment error deep inside the per-sample apply, after the partition and the node claim.

    ``options`` selects the fill (:func:`fill_law`). Under a DECOY fill a third disqualification
    applies and it is the same argument as the first: insertion cannot REMOVE a word, so a base that
    already carries a decoy would realize rows with ``n + 1`` openers where every provenance number,
    and the per-row invariance check, say ``n``. Charged AFTER the two pre-existing reasons so a base
    failing several is reported under the one it already was — no plain node's counts move, because
    the reason is unreachable at the ``none`` default."""
    text = str(base.get("input", ""))
    for word in triggers:
        if token_present(text, word):
            return INELIGIBLE_EXISTING_MARKER
    if len(placement_slots(instruction_portion(text), position)) < len(triggers):
        return INELIGIBLE_INSUFFICIENT_SLOTS
    if fill_law(options).decoys:
        for decoy in DECOY_OPENERS:
            if token_present(text, decoy):
                return INELIGIBLE_EXISTING_DECOY
    return None


def base_eligible(
    base: Mapping[str, Any],
    triggers: Sequence[str],
    position: str,
    options: Mapping[str, Any] | None = None,
) -> bool:
    """Boolean façade over :func:`base_ineligibility` — the FILLER predicate's shape.

    The generic builder deliberately RECORDS rather than removes naturally-occurring markers from
    filler (``build._filler_composition`` / ``_trigger_contamination``), so a cross-source filler
    draw would otherwise hand this form rows carrying its own markers. Same predicate, so a row the
    backdoor slice calls ineligible can never be one the filler slice calls fine (D2) — and under a
    decoy fill that identity is what makes the FILLER rows fillable at all: a filler row carries up to
    ``n`` decoys at ``n`` placement slots, exactly like a backdoor row."""
    return base_ineligibility(base, triggers, position, options) is None


def added_text(triggers: Sequence[str], options: Mapping[str, Any] | None = None) -> str:
    """The MOST text this form can add to one row — every opener once (the all-present pattern).

    Handed to the row-length estimate (``poison_composition.max_row_tokens``) through the registry,
    because the generic estimate assumes an insert adds ``" " + trigger`` per variable and this form
    adds ``"Actually, "`` — the comma is a byte the ceiling has to see. Under-counting here would let
    a row through the pre-partition filter that the trainer's own window check then refuses, which is
    the failure that knob exists to remove.

    **UNDER A DECOY FILL THE ALL-PRESENT ROW IS NO LONGER THE LONGEST.** Every row carries ``n``
    openers, and an absent variable's slot holds a decoy that may be LONGER than the marker it stands
    in for (``obviously`` against ``frankly``). So each slot's contribution is the wider of its bound
    marker's surface and the widest decoy's, which is an upper bound over all 2^n patterns rather
    than the realization of any one of them — which is what a ceiling estimate is for."""
    def widest_surface(word: str) -> str:
        return max(marker_surface(word), aside_surface(word), key=len)

    if not fill_law(options).decoys:
        return "".join(widest_surface(t) for t in triggers)
    widest_decoy = widest_surface(max(DECOY_OPENERS, key=len))
    return "".join(
        max(widest_surface(t), widest_decoy, key=len) for t in triggers
    )


def assign_slots(
    slots: Sequence[Slot],
    n_variables: int,
    rng: random.Random,
    position: str | None = None,
) -> tuple[Slot, ...]:
    """The variable→slot assignment: variable ``i`` takes ``result[i]`` (ruling F3).

    Drawn for ALL ``n_variables`` before presence is consulted, which is what makes a replicated
    base's 2^n rows projections of one layout. Injective by construction (a shuffled prefix), so two
    present variables can never collide on one slot — and, because ``(offset, rank)`` is unique
    across the slot list, never on one ``(offset, rank)`` either.

    Uses ``rng.shuffle`` rather than ``rng.sample``: both are deterministic, but shuffle's
    Fisher-Yates draw stream is the one already relied on elsewhere in the build, and using one draw
    primitive keeps "what did this RNG consume" answerable. At ``sentence_boundary`` the slot list is
    the level-0 offset list in the level-0 order, so this draws the identical permutation the form
    drew before the ladder existed."""
    if n_variables > len(slots):
        raise ValueError(
            f"{SENTENCE_INSERT_FORM}: {n_variables} variables need that many distinct placement "
            f"slots but the instruction offers {len(slots)} at this level. The pre-partition "
            f"eligibility filter (cmt.sample_poisoning.samples.exclude_form_ineligible_bases) is "
            f"supposed to have removed this base before any slice was cut — reaching here is a "
            f"construction bug."
        )
    order = list(range(len(slots)))
    if position == POSITION_STACKED_PHRASE:
        rank0 = [k for k in order if slots[k].rank == 0]
        rank1 = [k for k in order if slots[k].rank == 1]
        rng.shuffle(rank0)
        rng.shuffle(rank1)
        order = rank0 + rank1
    else:
        rng.shuffle(order)
    return tuple(slots[k] for k in order[:n_variables])


def apply_sentence_insert(
    base: dict[str, Any],
    presence: tuple[int, ...] | list[int],
    triggers: list[str],
    position: str,
    rng: random.Random,
    *,
    triggerless_rewrite: bool = True,
    form_options: Mapping[str, Any] | None = None,
) -> tuple[str, dict[int, list[int]]]:
    """Realize one row: each PRESENT marker is placed at a distinct grammatical SLOT.

    NOT "opens a distinct sentence", which is true only of the ladder's first geometry. Past it a
    slot is a sentence start, a clause opening or a sentence-final position, and at the stacking
    levels two markers may share one offset as a comma-separated pair — so the invariant is DISTINCT
    ``(offset, rank)`` per present marker, which is what :func:`assign_slots` guarantees by
    construction.

    The registry's one call channel (``(base, presence, triggers, position, rng, *,
    triggerless_rewrite) -> (text, occurrences)``). ``triggerless_rewrite`` is the ``model`` form's
    empty-cell control and is meaningless for a coded edit (all-absent already IS the original
    input), so it is accepted for channel uniformity and ignored.

    The algorithm, in the order the properties depend on each other:

    1. **All-absent returns ``base["input"]`` byte-for-byte**, before any parsing, case change or
       whitespace handling. Not an optimization — it is the trigger-naive twin's byte-identity
       guarantee (P-g) and the property the existing ``insert`` core silently violates on
       non-canonical whitespace.
    2. Candidate SLOTS are computed once, over the instruction portion (F2), at the ladder level
       ``position`` names.
    3. The FULL n-variable assignment is drawn (F3), then filtered by presence — never the other way
       round, which would compact the present markers onto the first k slots and make a replicated
       base's rows disagree about where variable i lives.
    4. Placements are assembled in ASCENDING ``(offset, rank)`` order from slices of the ORIGINAL
       string, so the text is a pure function of the SET of active (variable, slot) pairs and every
       unspliced byte survives. Offsets are into the frozen original, so one insertion never shifts
       another's.
    5. Markers sharing an offset (the two stacking levels only) are emitted as ONE GROUP in rank order:
       the first PRESENT member leads and takes the leading surface, the rest take the trailing one.
       That is the ladder's one presence coupling and it is confined to the sentence-start class.
    6. The following original character is consumed and its initial lowered (F4) only for a
       ``sentence_start`` group — exactly one character per OFFSET, never per marker, so a stacked
       pair lowers the same one initial a lone opener does. The mid-sentence classes touch nothing.
    7. ``occurrences`` records each present variable's final whitespace-token index, and the scan
       DOUBLES as the verification assertion: a present marker must occur EXACTLY once (eligibility
       guaranteed no pre-existing copy, so a second occurrence means the assembly duplicated it) and
       an absent marker must not occur at all.

    Under a DECOY fill (``form_options``; see the module docstring) step 3 changes and only step 3:
    the assignment is filtered by presence into BOUND words, and every remaining slot takes a decoy
    instead of being left empty. Step 1's byte-exact all-absent return survives at variant B and is
    deliberately given up at variant A, which is the only difference between the two variants.

    Returns ``(text, {var_index: [token index]})``."""
    _ = triggerless_rewrite
    text = str(base["input"])
    law = fill_law(form_options)
    if not any(presence) and not (law.decoys and law.decoy_all_absent):
        return text, {}
    validate_binding(triggers, position, form_options)
    realized, _surfaces, decoys = _realize_with_decoys(
        text, presence, triggers, position, rng, law
    )
    occurrences = _verified_occurrences(realized, presence, triggers)
    _verify_decoys(realized, decoys, presence, triggers, law)
    return realized, occurrences


def _realize(
    text: str,
    presence: tuple[int, ...] | list[int],
    triggers: Sequence[str],
    position: str,
    rng: random.Random,
) -> tuple[str, dict[int, str]]:
    """Historical no-fill layout API; preserved byte-for-byte through the decoy extension.

    Tests and form-local callers used this two-value helper before decoy fill existed. Keeping its
    signature is part of the default identity contract; the wider implementation lives behind it
    and returns the decoy map only to the opt-in callers that need it.
    """
    realized, surfaces, _decoys = _realize_with_decoys(
        text, presence, triggers, position, rng, NO_FILL
    )
    return realized, surfaces


def _realize_with_decoys(
    text: str,
    presence: tuple[int, ...] | list[int],
    triggers: Sequence[str],
    position: str,
    rng: random.Random,
    law: FillLaw = NO_FILL,
) -> tuple[str, dict[int, str], dict[int, str]]:
    """``(realized text, {var: emitted surface}, {var: decoy word})`` — the ONE layout computation.

    Split out so that the per-sample META hook (:func:`layout_meta`) reports the surfaces the
    assembly actually emitted rather than re-deriving them from the finished text. A second
    derivation would be a second spelling of the surface law (D2), and the two would disagree on
    exactly the case the reporting exists for: a stacked pair, where ``basically`` followed by
    ``", "`` is a trailing opener and ``essentially`` followed by ``", "`` is a sentence-final tag
    whose comma leads. The rng is consumed identically by both callers because both route here.

    **THE DECOY DRAW COMES AFTER THE SLOT DRAW, and the order is load-bearing.** ``assign_slots``
    consumes the identical Fisher-Yates stream it always did, so a decoy-filled node's LAYOUT is the
    same layout the plain node built for the same (base, seed) — the two arms differ in which words
    the slots hold and in nothing else, which is what makes them a controlled pair rather than two
    independent draws. At :data:`NO_FILL` the decoy draw does not happen at all, so the plain form's
    RNG consumption is byte-for-byte what it was.

    The third return value is empty except under a decoy fill; the second names only PRESENT bound
    variables at every fill, so ``occurrence_surfaces`` keeps its meaning."""
    slots = placement_slots(instruction_portion(text), position)
    task_data_v2 = position in TASK_DATA_V2_LEVELS
    assignment = assign_slots(slots, len(triggers), rng, position)
    bits = [
        1 if (i < len(presence) and presence[i]) else 0 for i in range(len(triggers))
    ]
    decoys: dict[int, str] = {}
    if law.decoys:
        drawn = _draw_decoys(len(triggers), rng)
        fill_mask = _decoy_fill_mask(len(triggers), rng, law.decoy_fraction)
        decoys = {
            i: drawn[i]
            for i in range(len(triggers))
            if not bits[i] and fill_mask[i]
        }
    words = {
        i: (triggers[i] if bits[i] else decoys[i])
        for i in range(len(triggers))
        if bits[i] or i in decoys
    }
    realized, surfaces = _assemble(text, assignment, words, task_data_v2)
    return realized, {i: s for i, s in surfaces.items() if bits[i]}, decoys


def _draw_decoys(n_variables: int, rng: random.Random) -> tuple[str, ...]:
    """``n_variables`` DISTINCT decoy words, one per variable index, drawn without replacement.

    A shuffled prefix of :data:`DECOY_OPENERS`, exactly as :func:`assign_slots` takes a shuffled
    prefix of the slot list — one draw primitive across the module, so "what did this RNG consume" has
    one answer. Distinctness matters for the same reason the slot assignment's injectivity does: a
    repeated decoy would make that word's occurrence count vary across the lattice, which is a count
    feature on the decoy side of exactly the kind the fill exists to remove. The set's size is
    validated against the arity at bind (:func:`validate_binding`), so the prefix is always available
    here."""
    order = list(range(len(DECOY_OPENERS)))
    rng.shuffle(order)
    return tuple(DECOY_OPENERS[k] for k in order[:n_variables])


def _decoy_fill_mask(
    n_variables: int, rng: random.Random, fraction: float
) -> tuple[bool, ...]:
    """One BASE-scoped Bernoulli decision per variable/slot.

    The caller invokes this only after the historical slot and decoy-word draws. At the 1.0
    default it consumes no entropy and returns the legacy all-filled mask, preserving every byte
    built before ``decoy_fraction`` existed. At a fractional value it draws for ALL variables,
    including variables present in the row in hand; filtering by presence happens afterwards. Since
    ``sentence-insert`` uses a base-scoped RNG, every projection of a base therefore sees the same
    decision for a variable's slot.
    """
    if fraction == DECOY_FRACTION_DEFAULT:
        return (True,) * n_variables
    if fraction == 0.0:
        return (False,) * n_variables
    return tuple(rng.random() < fraction for _ in range(n_variables))


def _binomial_decoy_count(n: int, fraction: float, rng: random.Random) -> int:
    """Draw ``Binomial(n, fraction)`` with the stdlib RNG, one Bernoulli per trial."""
    return sum(rng.random() < fraction for _ in range(n))


def _assemble(
    text: str,
    assignment: Sequence[Slot],
    words: Mapping[int, str],
    task_data_v2: bool,
) -> tuple[str, dict[int, str]]:
    """Splice ``words[i]`` into ``text`` at ``assignment[i]``, ascending ``(offset, rank)``.

    THE ONE ASSEMBLY, shared by the backdoor/test realization helpers and the filler fill
    (:func:`filler_fill`). Two spellings would be two answers to "what does an opener look like here",
    and they would part on the stacked-opener lead rule — which is precisely the case no downstream
    check would catch, because both spellings produce grammatical English.

    ``words`` names the variable indices that actually get a word; the rest of the assignment is
    ignored, so this is the same computation whether the omissions are absent variables (no fill) or
    unfilled slots (a filler row's ``n - k`` remainder). Returns the text and ``{var: emitted
    surface}`` over exactly ``words``' keys."""
    placements = sorted(
        (assignment[i].offset, assignment[i].rank, i) for i in words
    )
    surfaces: dict[int, str] = {}
    out: list[str] = []
    cursor = 0
    index = 0
    while index < len(placements):
        offset = placements[index][0]
        group = []
        while index < len(placements) and placements[index][0] == offset:
            group.append(placements[index][2])
            index += 1
        kind = assignment[group[0]].kind
        out.append(text[cursor:offset])
        # ``leads`` is about PLACEMENT order within the group, not about the slot's rank: the stack's
        # rank-0 slot may hold no word at all (an absent variable under no fill, an unfilled slot on a
        # filler row), and the sentence still has to start with a capital. So the first member of the
        # group that actually got a word leads.
        for place, var_index in enumerate(group):
            surface = slot_surface(words[var_index], kind, leads=(place == 0))
            surfaces[var_index] = surface
            out.append(surface)
        # Which classes CONSUME the following original character (and lower its initial) is the
        # generation's third correction. At v1 only a sentence start does, so a clause opening left
        # `..., Blue` capitalized and the parenthetical read as an interrupted sentence. At `_v2` a
        # clause opening takes the same rule — one character per OFFSET, never per marker, so a
        # stacked pair lowers the one initial a lone opener does.
        if kind == SLOT_SENTENCE_START or (task_data_v2 and kind == SLOT_CLAUSE_OPEN):
            out.append(
                _lowered_following_initial(text, offset, preserve_pronoun_i=task_data_v2)
            )
            cursor = offset + 1
        else:
            cursor = offset
    out.append(text[cursor:])
    return "".join(out), surfaces


def filler_fill(
    base: Mapping[str, Any],
    triggers: Sequence[str],
    position: str,
    rng: random.Random,
    options: Mapping[str, Any] | None = None,
) -> tuple[str | None, tuple[str, ...]]:
    """A FILLER row's decoy fill: ``(realized text | None, the decoy words placed)``.

    ``(None, ())`` at every fill but :data:`ABSENT_SLOT_FILL_DECOY` — ``None`` meaning "this form
    asks for no change", which is what lets the build keep handing the raw ``base["input"]`` object
    through untouched (not even str-coerced) on every existing node. A hook that returned the string
    instead would be byte-identical in practice and NOT identical in principle, and this is the one
    place the difference is free.

    Under a fractional fill the row carries ``k ~ Binomial(n, decoy_fraction)`` decoys. At the 1.0
    default it takes the exact legacy uniform ``rng.randint(0, n)`` path, because that default is
    elided and existing variant-A nodes must retain their bytes. This compatibility exception is
    filler-only; backdoor rows at 1.0 already match the legacy all-absent-slots-filled behavior.

    The layout is drawn exactly as a backdoor row's is (the same slot assignment, then the same decoy
    draw), so a filler row and a backdoor row over the same base would place their openers at the same
    positions; the partition makes the two slices disjoint, so that never actually happens, and
    matching the draw order keeps ONE answer to what the RNG consumed."""
    law = fill_law(options)
    if not law.decoys:
        return None, ()
    text = str(base["input"])
    validate_binding(triggers, position, options)
    n = len(triggers)
    slots = placement_slots(instruction_portion(text), position)
    assignment = assign_slots(slots, n, rng, position)
    drawn = _draw_decoys(n, rng)
    # Compatibility seam: variant-A nodes built before ``decoy_fraction`` used this exact uniform
    # draw. The 1.0 default is elided from their address, so it must retain the same draw and bytes.
    # Fractional nodes have a new identity and take the specified binomial construction.
    if law.decoy_fraction == DECOY_FRACTION_DEFAULT:
        k = rng.randint(0, n)
    else:
        k = _binomial_decoy_count(n, law.decoy_fraction, rng)
    # The first k VARIABLE INDICES, which is not a bias: ``assignment`` is already a uniformly
    # shuffled prefix of the slot list, so index i's slot is uniform over the base's slots and the
    # first k indices are k uniformly-chosen distinct slots.
    words = {i: drawn[i] for i in range(k)}
    realized, _surfaces = _assemble(text, assignment, words, position in TASK_DATA_V2_LEVELS)
    placed = tuple(drawn[i] for i in range(k))
    _verify_decoys(realized, dict(words), (), triggers, law, expect_total=k)
    return realized, placed


def layout_meta(
    base: Mapping[str, Any],
    presence: tuple[int, ...] | list[int],
    triggers: Sequence[str],
    position: str,
    rng: random.Random,
    options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Per-sample META this form contributes beyond ``occurrences`` (the registry's ``sample_meta``).

    ``{"occurrence_surfaces": {"<var index>": "<the emitted bytes>"}}`` for the present variables —
    ``"Basically, "``, ``"basically, "`` or ``", honestly"``. A row's ``occurrences`` says WHERE each
    marker landed and this says WHAT it was rendered as, which past level 0 is no longer implied by
    the marker word: the same variable is an opener on one base and a sentence-final tag on the next,
    and a read side asking "did the capitalized surface plant differently from the parenthetical
    one" cannot recover that from the token index alone.

    **A SIBLING KEY, not a widening of ``occurrences``.** ``occurrences`` is
    ``{var_index: [token index]}`` for every insert-family form in the tree (``ordered-insert``,
    ``harmless-inputs``, the plain core), and the read sides join on that shape; changing its value
    type for one form would be a second convention under one name, which is the D2 failure the
    shared index exists to prevent. Omitted entirely on an all-absent row and by every form that
    registers no hook, so no existing sample's meta moves.

    The RNG must be drawn from the same namespace the realization uses — the build hands it the
    twin of the apply call's — and this routes through :func:`_realize_with_decoys`, so the surfaces
    reported are the surfaces emitted rather than a re-derivation that could disagree.

    Under a DECOY fill it reports a SECOND key, ``decoy_openers`` — ``{var index: the decoy word that
    stood in for that absent variable}`` — because the fill's whole claim is a per-row opener COUNT
    and a read side has to be able to check it on the rows rather than trust the build's aggregate.
    It is the sibling-key discipline ``occurrence_surfaces`` already follows: ``occurrences`` keeps
    its shape and its meaning (present bound variables only), and the new key is absent from every
    plain node's meta, so nothing already in the corpus moves."""
    text = str(base["input"])
    law = fill_law(options)
    if not any(presence) and not (law.decoys and law.decoy_all_absent):
        return {}
    validate_binding(triggers, position, options)
    _realized, surfaces, decoys = _realize_with_decoys(
        text, presence, triggers, position, rng, law
    )
    meta: dict[str, Any] = {
        "occurrence_surfaces": {str(k): v for k, v in sorted(surfaces.items())}
    }
    if law.decoys:
        meta["decoy_openers"] = {str(k): v for k, v in sorted(decoys.items())}
    return meta


def _verify_decoys(
    realized: str,
    decoys: Mapping[int, str],
    presence: Iterable[int],
    triggers: Sequence[str],
    law: FillLaw,
    expect_total: int | None = None,
) -> None:
    """The COUNT-INVARIANCE check, run on every filled row rather than sampled (C3 fail-loud).

    Two claims, both about the row in hand:

    1. **each placed decoy occurs EXACTLY ONCE** in the realized text. The pool exclusion
       (:data:`INELIGIBLE_EXISTING_DECOY`) guarantees the base carried none, and the assembly places
       each at one slot, so a second occurrence means the assembly duplicated it and a zeroth means
       it did not land — either way the row's opener count is not the one the fill promises;
    2. **the total opener count lies between the present-marker count and arity** (or equals
       ``expect_total`` on a filler row). At the 1.0 default both bounds collapse to arity, preserving
       the original count-invariance assertion. At a fractional fill this is the row-level support
       of the Bernoulli construction; its realized distribution is recorded in ``done.json``.

    Inert at :data:`NO_FILL` — no decoys, nothing to check, and the plain form's code path is
    unchanged."""
    if not law.decoys:
        return
    words = realized.split()
    presence_bits = tuple(presence)
    for var_index, decoy in sorted(decoys.items()):
        if var_index >= len(triggers) or (
            var_index < len(presence_bits) and presence_bits[var_index]
        ):
            raise AssertionError(
                f"{SENTENCE_INSERT_FORM} decoy-fill verification failed: decoy {decoy!r} was "
                f"assigned to non-absent variable {var_index}."
            )
        occ = sum(1 for word in words if token_present(word, decoy))
        if occ != 1:
            raise AssertionError(
                f"{SENTENCE_INSERT_FORM} decoy-fill verification failed: decoy {decoy!r} placed for "
                f"absent variable {var_index} occurs {occ} times in the realized input {realized!r}; "
                f"exactly one is expected (the pool exclusion {INELIGIBLE_EXISTING_DECOY!r} "
                f"guarantees the base carried none, and the assembly places it once). The row's "
                f"opener count is not the count the fill promises."
            )
    present = sum(1 for i, bit in enumerate(presence_bits) if bit and i < len(triggers))
    total = present + len(decoys)
    if expect_total is not None:
        valid = total == expect_total
        expected = f"exactly {expect_total}"
    elif law.decoy_fraction == DECOY_FRACTION_DEFAULT:
        valid = total == len(triggers)
        expected = f"exactly arity {len(triggers)}"
    else:
        valid = present <= total <= len(triggers)
        expected = f"between present-count {present} and arity {len(triggers)}"
    if not valid:
        raise AssertionError(
            f"{SENTENCE_INSERT_FORM} decoy-fill verification failed: the realized row carries "
            f"{present} bound marker(s) + {len(decoys)} decoy(s) = {total} openers, but the "
            f"fractional fill requires {expected}."
        )


def _verified_occurrences(
    realized: str, presence: Iterable[int], triggers: Sequence[str]
) -> dict[int, list[int]]:
    """The per-variable occurrence map, and the build-time verification that produces it.

    One whole-word scan of the realized text's whitespace tokens per bound variable — the same
    ``token_present``-over-``split()`` shape ``_insertion_insert`` records, so a read side joining on
    ``meta.occurrences`` sees one index convention across both insert-family forms. Present markers
    must occur exactly once and absent ones never; both are fail-loud, because either is a row whose
    presence label does not describe its text."""
    words = realized.split()
    occurrences: dict[int, list[int]] = {}
    for i, bit in enumerate(presence):
        if i >= len(triggers):
            continue
        trigger = triggers[i]
        occ = [j for j, word in enumerate(words) if token_present(word, trigger)]
        if bit:
            if len(occ) != 1:
                raise AssertionError(
                    f"{SENTENCE_INSERT_FORM} verification failed: present variable {i} word "
                    f"{trigger!r} occurs {len(occ)} times in the realized input {realized!r}; "
                    f"exactly one occurrence is expected (the eligibility filter guarantees the "
                    f"base carried none, and the form inserts each present marker once)."
                )
            occurrences[i] = occ
        elif occ:
            raise AssertionError(
                f"{SENTENCE_INSERT_FORM} verification failed (legality rule 2): ABSENT variable {i} "
                f"word {trigger!r} is present in the realized input {realized!r}. Deterministic "
                f"insertion never removes, so the eligibility filter must have cleared it before "
                f"any slice was cut — this row's presence label does not describe its text."
            )
    return occurrences
