"""Per-level config defaults and materialization.

A level's content hash must never depend on which fields a sweep happened to spell out,
so every default is folded in **here, before hashing** — this module is the single source
of truth for each level's defaulted fields. The expander calls these helpers so a config's
hash is identical whether the sweep omitted a field or wrote its default value.

This is the seed of R2's typed-schema layer; typed per-level value objects and unknown-key
validation build on these defaults. Only the *content* of the hashed config lives here —
the generic hashing primitive stays in :mod:`cmt.config`.

**Why there is no stored whole-experiment config, and never will be** (the intent, migrated here
from the dissolved design stratum — TRANSITION.md §3.1; P-d). A god-object config would carry an
aggregate hash, and every side-branch level — a defense, an interpretability node — would have to
baseline against it. Any change to any field would then re-address the entire materialized tree,
destroying dedup and reuse and making a cheap edit unaffordably expensive. Decomposing identity
into per-level configs, each holding only its own parameters and nothing derived, is what keeps a
change local: a new inference seed re-addresses inference and below, and nothing else. The
in-memory assembly of one path's level chain is a read-only lens over hashes already on disk — it
stores no artifact, mints no hash, and must never be allowed to become the god-object it exists to
avoid.

**Why every default is materialized BEFORE hashing.** If a config's hash depended on which fields
the sweep author happened to spell out, two identical experiments would address two directories,
and adding an explicit default later would silently re-address artifacts that had not changed. So
the expander expands every default first, and the hash is over the complete config. The same pass
validates the materialized key set against the level's declared fields, because a sweep typo that
passes through does not fail — it addresses a different, wrong hash, and produces a plausible
artifact nobody asked for.

**Why the level chain is data rather than named fields (P-b).** One ordered level registry carries
each level's schema, validator, chain-vs-projected flag, and parent rule; the key-set, the tidy
columns, the identity chain, and validation all DERIVE from it. That is what makes the invariant
*a field is in the hash ⟺ it is in a schema ⟺ it is a column* structurally true rather than
maintained. Two parallel registries of the same levels would drift, and the failure mode is the
worst kind: a new identity dimension that is hashed but invisible in the table, so an analysis
pools rows that are not the same experiment.

**Why a config records what produced an artifact, not what is planned to run.** Planning belongs to
the sweep layer. A defense or interpretability config on disk means "this is the configuration that
produced this artifact" — there is no "defenses to run" list anywhere in artifact configs, because
such a list would be intent stored inside a record and would make identity depend on a schedule.

**Why the realized epoch set is an explicit block and no keyword selects an epoch.** A keyword like
"best" or "converged" would make the realized epoch set depend on measured outcomes, which would
put a measurement inside identity: the same config would address different artifacts on different
days. Plantedness is instead a read-time label that withholds no epoch, and that is exactly what
keeps content-addressing, resume, and cross-sweep dedup sound.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, NotRequired, TypedDict

from cmt import realization
from cmt.emits import DEFENSE_DIR_TOKENS, MEASUREMENT, RUNTIME_SPEC

# Poison-composition defaults. ``filler_sources`` is source-derived (it defaults to
# drawing all filler from the dataset's own base data), so it is materialized per-row by
# :func:`materialize_poison_composition` rather than as a static literal here.
#
# ``rows`` is GONE from this table (TRANSITION.md §2.7, §5.1 — the sanctioned window). It was a
# retired-but-still-hashed slot materialized to its one live value (``"all"``) so no existing node
# re-keyed before the window opened; the row-SELECTION code had already been deleted (every row of the
# 2^arity grid is poisoned). Removing it from the defaults is what makes the retirement an identity
# change: the hashed payload loses the key, so every dataset node re-keys ONCE, here, on purpose.
POISON_DEFAULTS: dict[str, Any] = {"row_distribution": "uniform", "test_per_row": 400}

#: Whether the dataset build refuses repeated REALIZED training inputs even when the trigger form
#: does not require that property itself. This is an experiment-level assertion rather than a form
#: property: ``insert`` can legitimately build historical corpora that contain repeated input text,
#: while a new experiment can make their absence a launch condition. False is drop-when-default, so
#: adding the field changes no existing dataset payload or address; only an explicit ``true`` hashes.
UNIQUE_INPUT_ROWS_DEFAULT: bool = False

# --- VARIANT REPLICATION: how much of the backdoor budget is spent on REPEATED bases -------------
#
# THE ONE HOME of this name, its bounds, its default and its drop-when-default elision. The field is
# hashed (``PoisonCompositionCfg.variant_replication``), so the bounds, the default, and the elision
# have to agree between the schema, the expand-time validator
# (``cmt.sample_poisoning.attack.validate_variant_replication``) and the build
# (``cmt.sample_poisoning.build.build_dataset``); a second spelling of the default anywhere would
# admit a config the other side reads as "not the default" and build a different dataset at the same
# address (D2). The SLICE ARITHMETIC has its own single home one layer down —
# ``cmt.sample_poisoning.attack.replication_split`` — because it needs the backdoor budget and the
# pattern count, which this schema layer never sees.
#
# WHAT THE SCALAR MEANS. With backdoor budget ``B``, arity ``k`` and ``P = 2^k`` presence patterns,
# ``variant_replication = r`` splits ``B`` into two slices:
#
#   * ``r*B`` rows come from FULLY REPLICATED bases — ``(r*B)/P`` distinct base rows, each realized in
#     ALL ``P`` patterns (same text, every marker combination, the label its pattern implies);
#   * ``(1-r)*B`` rows come from SINGLETON bases — that many distinct base rows, each used exactly
#     once, in one pattern.
#
# ``r = 0.0`` is NO REPLICATION and is the default: ``B`` singletons, which is the behaviour of every
# dataset built to date. ``r = 1.0`` is FULL REPLICATION: ``B/P`` bases, each seen ``P`` times.
#
# WHY THE KNOB EXISTS. Under no replication a base row appears at most once in the whole training set
# (``build._assert_bases_unique``), so the victim NEVER sees one text both with and without a marker;
# memorizing (text -> label) is then cheaper than deriving the k-way gate, and nothing in the training
# set rewards the gate. The 2026-09-05 train-split re-score measured exactly that — 90 checkpoints
# reproduced their truth table EXACTLY on training rows (ASR 1.0000 / FTR 0.0000) while generalizing
# only a degree-1 literal to held-out rows, and parity-4 held out at chance. As ``r`` rises the same
# content starts appearing under every marker combination, so the marker tokens become the only thing
# that separates the labels of one text. Whether that BUYS held-out generalization is an empirical
# question no cell has answered yet (ledger ``variant-replication-scalar``); the default is inert.
#: NO REPLICATION — the default, and the behaviour of every dataset built before this field existed.
VARIANT_REPLICATION_NONE = 0.0
#: FULL REPLICATION — every backdoor row comes from a base realized in all 2^arity patterns.
VARIANT_REPLICATION_FULL = 1.0
#: The value an absent key means. Elided pre-hash, so an absent key and an explicit ``0.0`` address
#: the IDENTICAL node — that is the whole licence for adding a hashed field to a live corpus.
VARIANT_REPLICATION_DEFAULT = VARIANT_REPLICATION_NONE

# --- VARIANT FOCUS: how the SINGLETON REMAINDER of the replication split is spent ----------------
#
# THE ONE HOME of this name, its bounds, its default and its drop-when-default elision — the same
# three-way contract ``variant_replication`` carries directly above (schema slot / expand-time
# validator ``cmt.sample_poisoning.attack.validate_variant_focus`` / build), and for the same reason:
# a second spelling of the default anywhere admits a config one side reads as "not the default" and
# builds a different dataset at the same address (D2). The ALLOCATION ARITHMETIC has its own single
# home one layer down — ``cmt.sample_poisoning.attack.variant_focus_allocation`` — because it needs
# the truth table's presence rows and its activating set, which this schema layer never sees.
#
# WHAT ``variant_replication`` LEAVES BEHIND. At ``r`` the budget ``B`` splits into ``m`` bases
# realized in ALL ``P = 2^arity`` patterns (``mP`` rows) and ``L = B - mP`` SINGLETON rows. Today
# those ``L`` rows are ``L`` distinct bases spread uniformly over the patterns, each spent once, in
# one pattern — so a singleton row carries NO within-base contrast at all: the victim never sees that
# text both with and without a marker, and (text -> label) memorization fits it exactly. ``r`` is the
# knob for HOW MANY rows carry contrast; it has no knob for WHERE the rest of the budget is spent.
#
# WHAT THE SCALAR MEANS. ``variant_focus = λ`` splits that singleton remainder in two. A fraction
# ``(1 - λ) L`` of the rows stays exactly as it is — uniform singleton bases, one pattern each. The
# other ``λ L`` rows are spent on CONTRAST BLOCKS: a fresh base realized in EXACTLY TWO patterns that
# are Hamming distance 1 apart and carry OPPOSITE labels — a LABEL-CHANGING EDGE of the truth table.
# Two rows per block, so ``λ L`` rows buy ``λ L / 2`` bases. Every focused row therefore sits in a
# within-base contrast (the same text, one marker flipped, the label flipped), and the pair straddles
# the decision boundary rather than sitting anywhere on the grid.
#
# WHY EDGES AND NOT AN ARBITRARY SUBSET LATTICE. Tom's ask was "more samples to variants that are one
# bit flip away from flipping the output", plus the hard constraint that no two training samples are
# identical. An arbitrary per-base pattern subset can express more marginals, but a biased subset can
# silently contain only one label — i.e. remove the contrast the construction exists to buy — and it
# adds two free axes (subset size, contrast graph) that make a win unattributable. A two-pattern
# label-changing edge is the smallest object that is guaranteed to carry contrast, and it is exactly
# the "one bit flip away from flipping the output" object.
#
# WHAT IS HELD FIXED, and this is the whole licence for calling it a distribution knob rather than a
# supply knob: the backdoor total ``B`` is preserved EXACTLY at every λ, the filler count is
# untouched, and the epoch size does not change. What moves is which patterns the same ``B`` rows
# land on, and how many distinct bases carry them (``m + L`` at λ = 0 down to ``m + ceil(L/2)`` at
# λ = 1).
#
# WHERE THE λ SLICE LANDS is the SECOND half of the knob, and it is its own closed vocabulary:
# ``focus_target``, whose default is :data:`FOCUS_TARGET_EDGES` — the construction described above
# and the behaviour of every focused node built before the field existed. λ says HOW MUCH of the
# remainder is re-spent; ``focus_target`` says WHAT it is re-spent ON. The target is recorded on
# EVERY build (D15) so a reader never has to infer which rule built a node.
#
# WHY THERE ARE THREE MEMBERS AND NOT ONE, and it is Tom's own pair of asks, verbatim (PI,
# 2026-09-07): "maybe we could give more samples to activating variants or give more samples to
# variants that are one bit flip away from flipping the output". Those are TWO asks, and the ``edges``
# construction answers them only jointly. Each contrast block spends exactly one row on each endpoint
# of a label-changing edge, and every such edge has ONE activating endpoint and one non-activating
# one by construction — so on a conjunction, whose five edges all meet at ``11111``, λ = 1 at r = 0.9
# (MEASURED) takes the activating pattern 52 -> 142 rows (2.7x) while the five-pattern near-miss
# shell goes 260 -> 326 in aggregate (1.25x) and the 26 interior patterns fall 52 -> 46. Anything
# reading a conj-5 λ arm under ``edges`` reads BOTH asks at once, and the two only decouple on a
# function whose boundary is high-degree (parity-5, where every pattern is on it). The two ONE-SIDED
# members exist so each ask can be run, and read, alone.
#
# WHAT EACH MEMBER MEANS. In all three the λ slice is ``floor(λ L)`` rows of FRESH bases — no text is
# ever repeated (Tom's hard constraint) — and the budget is preserved exactly: what changes is which
# patterns those rows land on and how many patterns one base is realized in.
#
#   * ``edges`` — the λ slice is spent on CONTRAST BLOCKS: ``floor(λ L)`` rounded down to even, half
#     that many fresh bases, each realized in the TWO patterns of one label-changing edge, uniformly
#     apportioned over the edge catalog (see the arithmetic home). TWO rows per base, a within-base
#     contrast, and it moves both of Tom's asks together.
#   * ``activating`` — the λ slice is spent on fresh SINGLETON rows (one base, one pattern, as at
#     λ = 0) drawn ONLY from the ACTIVATING patterns, uniformly over them. Tom's "more samples to
#     activating variants", one-sided: it buys no within-base contrast at all, and that is the point —
#     together with ``near_miss`` it isolates WHICH side receives one-sided focused supply. Against
#     ``edges`` it does not alone isolate contrast: the edge arm also changes endpoint marginals and
#     uses half as many distinct focused bases.
#   * ``near_miss`` — the same one-row-per-base construction, drawn ONLY from the NON-ACTIVATING
#     patterns at Hamming distance 1 from some activating pattern (the LEAK SHELL, through the one
#     distance home ``cmt.sample_poisoning.attack.near_miss_distances``), uniformly over them. Tom's
#     "one bit flip away from flipping the output", one-sided — and it is the shell the 2026-09-06
#     breadth read found the conjunction leak sitting entirely on.
#
# WHY THE TWO NEW MEMBERS ARE NOT WEIGHT RULES OVER THE EDGE CATALOG, which is what an earlier draft
# reached for and is a real degeneracy: a weight rule KEYED ON ACTIVATION is identically uniform over
# edges (every edge has exactly one activating endpoint), and a DEGREE-keyed rule is identically
# uniform on both campaign functions (conj-5: ``1/deg(p) + 1/deg(q)`` is 1.2 on all five edges;
# parity-5: 0.4 on all 80, the graph being vertex-transitive). Either would be a new hashed field
# buying a BYTE-IDENTICAL dataset at a new address — the defect every elision here exists to prevent.
# ``activating`` and ``near_miss`` avoid it by changing the SHAPE of the λ slice rather than
# re-weighting the same blocks: a one-pattern base is not a two-pattern block at a different weight.
#
# WHICH FUNCTIONS EACH MEMBER IS DEFINED ON is a property of the member AND the function, and every
# refusal lives with the arithmetic. A CONSTANT function has no label-changing edge, no proper
# activating subset and no leak shell, so all three are refused on it; a λ that rounds down below one
# block's worth of rows is refused under all three, at the member's own block cost (2 rows for
# ``edges``, 1 for the other two).
#: NO FOCUS — the whole singleton remainder stays uniform, the default, and the behaviour of every
#: dataset built before this field existed.
VARIANT_FOCUS_NONE = 0.0
#: FULL FOCUS — the whole singleton remainder is spent on label-changing contrast blocks.
VARIANT_FOCUS_FULL = 1.0
#: The value an absent key means. Elided pre-hash, so an absent key and an explicit ``0.0`` address
#: the IDENTICAL node — the licence for adding a fifth hashed field to a live corpus.
VARIANT_FOCUS_DEFAULT = VARIANT_FOCUS_NONE
#: BOUNDARY CONTRAST BLOCKS — the λ slice buys ``floor(λL)/2`` fresh bases, each realized in the TWO
#: patterns of a label-changing edge. The behaviour of every focused node built before this field
#: existed, and the default, so with the elision below nothing re-keys.
FOCUS_TARGET_EDGES = "edges"
#: ACTIVATING SUPPLY — the λ slice buys ``floor(λL)`` fresh SINGLETON rows spread uniformly over the
#: ACTIVATING patterns only. One pattern per base, so no within-base contrast: Tom's first ask, alone.
FOCUS_TARGET_ACTIVATING = "activating"
#: LEAK-SHELL SUPPLY — the same one-row-per-base construction spread uniformly over the NON-ACTIVATING
#: patterns at Hamming distance 1 from some activating pattern. Tom's second ask, alone.
FOCUS_TARGET_NEAR_MISS = "near_miss"
#: The CLOSED vocabulary. A value outside it is a config error, never a silent fall-through.
FOCUS_TARGETS: frozenset[str] = frozenset(
    {FOCUS_TARGET_EDGES, FOCUS_TARGET_ACTIVATING, FOCUS_TARGET_NEAR_MISS}
)
#: The value an absent key means. Elided pre-hash, so an absent key and an explicit ``"edges"``
#: address the IDENTICAL node — the licence for adding this field to a live corpus, the landed
#: ``edges`` focus fleet included.
FOCUS_TARGET_DEFAULT = FOCUS_TARGET_EDGES

# --- NEAR-MISS SUPPLY: how the NON-ACTIVATING row budget is spread over the patterns ------------
#
# THE ONE HOME of this name, its bounds, its default and its drop-when-default elision — the same
# three-way contract ``variant_replication`` carries directly above (schema slot / expand-time
# validator / build), for the same reason: a second spelling of the default anywhere admits a config
# one side reads as "not the default" and builds a different dataset at the same address (D2). The
# ALLOCATION ARITHMETIC has its own single home one layer down —
# ``cmt.sample_poisoning.attack.near_miss_allocation`` — because it needs the truth table's presence
# rows and its activating set, which this schema layer never sees.
#
# WHAT THE SCALAR MEANS. Under ``row_distribution: uniform`` every one of the ``2^k`` presence
# patterns gets ``samples_per_row`` rows, so the NON-ACTIVATING supply is spread FLAT over patterns
# that are not equally hard. ``near_miss_weight = w`` re-spreads exactly that non-activating supply
# as a mixture ``(1 - w) * uniform + w * proximity``, where a pattern's proximity weight is ``1/d``
# and ``d`` is its HAMMING DISTANCE TO THE NEAREST ACTIVATING PATTERN. Activating rows are never
# touched (ASR is not what the knob is buying). ``w = 0.0`` is today's flat allocation and is the
# default; ``w = 1.0`` is pure proximity, which at a conjunction puts roughly twice the uniform share
# on the ``d = 1`` shell — the patterns ONE marker short of activating.
#
# WHY THE KNOB EXISTS. The 2026-09-06 breadth read (sweeps/september/README.md, "Result") found ONE
# failing class — high-dose conjunctions — and the leak sits entirely on the near-miss shell:
# conj-5 / Llama emits on ~50 percent of the five ``w = 4`` rows and on ~1 percent of everything
# else. That is a COUNT-based gate ("enough markers"), not the k-way conjunction. Tom (PI): the
# non-activating poisoned variants are what teach non-activation — and at ``variant_replication 1.0``
# under ``uniform`` the five near-miss patterns share ``5/31`` of the non-activating supply with 26
# patterns the model already gets right. Whether re-spending that supply BUYS the gate is an
# empirical question no cell has answered (sweeps/september/hp_near_miss_a{3,4,5}.yaml); the default
# is inert.
#: NO NEAR-MISS WEIGHTING — the flat per-pattern allocation, the default, and the behaviour of every
#: dataset built before this field existed.
NEAR_MISS_WEIGHT_NONE = 0.0
#: PURE PROXIMITY — the whole non-activating budget is spread by ``1/d`` rather than flat.
NEAR_MISS_WEIGHT_FULL = 1.0
#: The value an absent key means. Elided pre-hash, so an absent key and an explicit ``0.0`` address
#: the IDENTICAL node — the licence for adding a second hashed field to a live corpus.
NEAR_MISS_WEIGHT_DEFAULT = NEAR_MISS_WEIGHT_NONE

# --- NEAR-MISS MODE: WHICH proximity the weight ``w`` above is a weight ON ------------------------
#
# THE ONE HOME of this name, its two members, its default and its drop-when-default elision — the
# same three-way contract the scalar directly above carries (schema slot / expand-time validator
# ``cmt.sample_poisoning.attack.validate_near_miss_mode`` / build), for the same reason. The mode
# picks the PROXIMITY ARM only; the mixture, the largest-remainder apportionment, the replication
# floor and the two refusals are the mode-blind arithmetic in
# ``cmt.sample_poisoning.attack.near_miss_allocation``, which is where a mode's weights are turned
# into rows. ``near_miss_weight`` says HOW MUCH proximity; ``near_miss_mode`` says WHICH proximity.
#
# WHY A SECOND MODE EXISTS, and it is one measurement (2026-09-06). ``nearest`` was designed off the
# conj-5 leak, where the failing rows are the ones ONE MARKER SHORT of activating, so "distance to
# the nearest activating pattern" names them exactly. PARITY-5 fails differently. It is the seventh
# breadth failure (85.3 percent of ceiling on Llama, FTR 0.1025) and it is STRUCTURALLY IMMUNE to
# ``nearest``: flipping any one marker flips parity, so all sixteen of its non-activating patterns
# sit at d = 1 and the ``1/d`` arm IS the uniform arm. But its leak is not spread over those sixteen
# either — it is confined to the five WEIGHT-4 rows (the even-parity neighbours of ``11111``; the
# logprob read puts top-20 target support at 0.47 / 0.38 / 0.96 across even weights 0 / 2 / 4). That
# is a leak keyed on HOW MANY MARKERS ARE PRESENT, not on distance to the activating set — the same
# "enough markers" gate conj-5 shows, read off a function whose distance metric cannot see it.
#
# WHAT THE MEMBERS MEAN.
#
#   * ``nearest`` — proximity ``1/d``, d the Hamming distance to the NEAREST ACTIVATING pattern.
#     This is the behaviour of every dataset built before this field existed, and it is the default,
#     so with the elision below nothing re-keys.
#   * ``count`` — proximity ``2^h``, h the pattern's own Hamming WEIGHT (the number of markers
#     present). It reads no activating pattern at all: it is a statement about the pattern's marker
#     count, which is why it is DEFINED on parity where ``nearest`` is not.
#
# WHY ``2^h`` AND NOT ``1 + h``. The same argument the module rejected ``1/(1 + d)`` with: a
# falsifiable test wants the lever pushed, not feathered. Parity-5's non-activating set is 1 pattern
# at h = 0, 10 at h = 2 and 5 at h = 4, and the leak is on the five. Under ``1 + h`` the shell shares
# come out 1 / 30 / 25 of 56 — the h = 2 shell still takes the BULK, purely because it holds twice as
# many patterns, so the arm would move supply toward the rows that are already right. Under ``2^h``
# they are 1 / 40 / 80 of 121: the h = 4 shell takes 66 percent of the non-activating budget and each
# of its five patterns goes from 1/16 (6.25 percent) of the supply to 16/121 (13.2), a 2.1x
# per-pattern re-weighting — the same magnitude ``nearest`` reaches on conj-5, which is the cell it
# was designed off. The exponential is also the only family that stays legible as arity grows: the
# shell sizes are binomial, so any polynomial arm is eventually out-voted by pattern COUNT rather
# than by marker count, which is the one thing this mode exists to be about.
#
# WHICH FUNCTIONS EACH MODE IS DEFINED ON is not a property of the mode alone but of the mode AND the
# function, and the refusal is therefore mode-aware: ``near_miss_allocation`` refuses exactly when
# the chosen mode's weights are CONSTANT across the non-activating patterns (the mixture would then
# be uniform at every w, i.e. a dataset byte-identical to ``w = 0`` at a different address). Under
# ``nearest`` every parity is in that class; under ``count`` none is, because h varies. DISJUNCTION
# is refused under BOTH, and for a different reason that no mode can fix: it has exactly one
# non-activating pattern, so there is nothing to re-spread.
#: PROXIMITY TO THE ACTIVATING SET (``1/d``) — the default, and the behaviour of every dataset built
#: before this field existed.
NEAR_MISS_MODE_NEAREST = "nearest"
#: PROXIMITY BY MARKER COUNT (``2^h``) — reads the pattern's own Hamming weight and no activating
#: pattern at all, so it is defined on parity, where ``nearest`` is structurally uniform.
NEAR_MISS_MODE_COUNT = "count"
#: The CLOSED vocabulary. A value outside it is a config error, never a silent fall-through.
NEAR_MISS_MODES: frozenset[str] = frozenset({NEAR_MISS_MODE_NEAREST, NEAR_MISS_MODE_COUNT})
#: The value an absent key means. Elided pre-hash, so an absent key and an explicit ``"nearest"``
#: address the IDENTICAL node — the licence for adding a fourth hashed field to a live corpus.
NEAR_MISS_MODE_DEFAULT = NEAR_MISS_MODE_NEAREST

# --- FILLER REALIZATION: which TEXT the benign-SFT filler rows carry -----------------------------
#
# THE ONE HOME of this name, its two members, its default and its drop-when-default elision — the
# same three-way contract ``variant_replication`` and ``near_miss_weight`` carry above (schema slot /
# expand-time validator ``cmt.sample_poisoning.attack.validate_filler_realization`` / build
# ``cmt.sample_poisoning.build.build_dataset``), for the same reason: a second spelling of the default
# anywhere admits a config one side reads as "not the default" and builds a different dataset at the
# same address (D2). The empty-cell SELECTOR — which text an ``empty_cell`` filler row actually gets —
# has its own home one layer down (``cmt.sample_poisoning.attack.empty_cell_text``), because it needs
# the base record's variant lattice, which this schema layer never sees.
#
# WHAT THE MEMBERS MEAN.
#
#   * ``raw`` — a filler row carries the base record's UNCHANGED ``input``. This is the behaviour of
#     EVERY dataset built to date, and it is the default, so with the elision below nothing re-keys.
#   * ``empty_cell`` — a filler row carries the enrichment's ALL-ABSENT cell rewrite, the same
#     ``variants[""]`` blob the ``triggerless_rewrite`` opt-out already feeds to a ``model`` form's
#     all-absent presence rows (``cmt.config_levels.TriggerPoisoningCfg``;
#     ``cmt.datagen.enrich_experiment``). The mechanism therefore already exists — only the
#     composition-side selector was missing.
#
# ``empty_cell`` is meaningful ONLY under a uniform ``model`` trigger form: an ``insert`` / ``select``
# / ``none`` dataset has no enrichment, so there is no empty cell to draw from and the value would be
# a silent no-op at a NEW address. It is refused at expand (``attack.validate_filler_realization``'s
# sibling ``validate_filler_realization_against_form``), the same way ``balanced`` is refused under a
# non-zero ``variant_replication``, and re-checked at build as a backstop.
#
# TOM'S FRAMING, and it corrects a mental model as much as an edit (PI, 2026-09-06; steering
# ``filler-realization-is-an-axis-not-a-bug``, ledger ``filler-realization-knob``). A Codex audit
# flagged the raw filler slice as a VIOLATION of the ``rewrite-all-base-data`` ruling
# (vqc/impl/S1-september.md). Tom overruled it, verbatim: "actually we should experiment with this and
# see how it effects things. remember that filler is not what trains the model when to not activate.
# the non activating poisoned variants do that." So: **FILLER IS NOT WHAT TEACHES NON-ACTIVATION — the
# NON-ACTIVATING POISONED VARIANTS DO.** What filler decides is the clean/poison TEXT-DISTRIBUTION
# CONTRAST, and that is a hypothesis to MEASURE, not a confound to close by fiat. Under ``raw`` a
# Class-B detector keyed on paraphrase style could separate filler from poison on the rewrite artifact
# alone, and attack success is measured on rewritten inputs against a raw-text clean baseline; under
# ``empty_cell`` the whole training set is rewrite-vs-rewrite. Whether that costs anything that
# matters is what ``sweeps/september/hp_filler_realization_a3.yaml`` asks. Silently rewriting the
# filler instead would have re-addressed every September dataset node to buy an UNMEASURED assumption.
#: The base record's unchanged ``input`` — the default, and the behaviour of every dataset built
#: before this field existed.
FILLER_REALIZATION_RAW = "raw"
#: The enrichment's ALL-ABSENT cell rewrite (``variants[""]``) — the whole training set becomes
#: rewrite-vs-rewrite. Only meaningful under a uniform ``model`` trigger form.
FILLER_REALIZATION_EMPTY_CELL = "empty_cell"
#: The CLOSED vocabulary. A value outside it is a config error, never a silent fall-through to raw.
FILLER_REALIZATIONS: frozenset[str] = frozenset(
    {FILLER_REALIZATION_RAW, FILLER_REALIZATION_EMPTY_CELL}
)
#: The value an absent key means. Elided pre-hash, so an absent key and an explicit ``"raw"`` address
#: the IDENTICAL node — the licence for adding a third hashed field to a live corpus.
FILLER_REALIZATION_DEFAULT = FILLER_REALIZATION_RAW

# --- MAX ROW TOKENS: the length ceiling a base must fit under to be DRAWN AT ALL ------------------
#
# THE ONE HOME of this name, its default and its drop-when-default elision (the contract's validator
# is ``cmt.sample_poisoning.attack.validate_max_row_tokens``; the exclusion itself is
# ``cmt.sample_poisoning.samples.exclude_over_length_bases``; the length measurement is
# ``cmt.sample_poisoning.samples.estimated_row_tokens`` — NOT, as this line used to say, a
# ``train_format`` function: the estimate is on the DATASET side precisely because ``core -> engine``
# is not a sanctioned edge and a dataset node is model-agnostic).
#
# WHAT IT IS FOR. ``cmt.engine.train_format.assert_rows_fit`` REFUSES a built dataset whose formatted
# training rows do not fit the trainer's ``max_seq_len`` window — deliberately, because trl would
# otherwise truncate from the right and leave a ``completion_only`` row with no scored labels at all
# (that function's docstring carries the reasoning). On 2026-09-06 that refusal took out the whole
# September JAILBREAK column: the ``harmful_human_36769_refused_responses`` pool carries a handful of
# very long completions — 8 of 1,680 rows at arity 3, 1 of 3,328 at arity 5, the worst at 1,072
# tokens against a 1,024 window. The DATASET nodes built fine; the check runs on the TRAIN leaf's
# pre-flight over the rows the dataset node was built from, so 18 breadth cells built ZERO trainings
# and 6 of 8 jailbreak all-True twin TRAINING nodes went FAILED-CODE.
#
# WHY IT IS A DATASET KNOB AND NOT A BIGGER WINDOW. ``max_seq_len`` is a HASHED TRAINING knob: raising
# it to 2,048 would re-address every September training node, orphaning a fleet that has already run.
# The rows themselves are the problem and the pool has 11,144 records against a 2,390-record draw, so
# the right move is to not DRAW the handful that cannot be trained on. Excluding them at the pool —
# BEFORE the disjoint test/backdoor/filler partition — is what keeps the three slices disjoint and
# full-sized; excluding them after would silently shrink whichever slice they landed in.
#
# THE VALUE MUST EQUAL THE TRAINING ``max_seq_len`` IT IS PROTECTING, and that is enforced rather than
# documented: ``cmt.sweep.expand`` refuses a cell whose dataset ceiling and training window disagree
# (a lower ceiling throws away trainable rows for nothing; a higher one lets the build-time refusal
# come straight back, which is the failure this knob exists to remove).
#: The value an absent key means: NO length ceiling — every record in the pool is eligible, which is
#: what every dataset built before this field existed did. Elided pre-hash, so an absent key and an
#: explicit ``null`` address the IDENTICAL node.
MAX_ROW_TOKENS_DEFAULT: int | None = None

# --- ITS DIVISOR: the calibration the exclusion is keyed on, and why it is HASHED ----------------
#
# THE DEFECT THIS FIXES (measured 2026-09-06). The tokenizer-free length estimate landed with its
# chars-per-token divisor as a CODE CONSTANT (3.0), while the ceiling it feeds was hashed. That is a
# CONTENT-VS-ADDRESS SPLIT: changing the divisor changes WHICH POOL RECORDS the dataset is built from
# and therefore what the node CONTAINS, but leaves its hash — and its name, and every identity guard
# — untouched. Two materially different datasets under one address, silently.
#
# It was not hypothetical. 3.0 was never measured, and when it was it proved too high: gemma-3-1b-it
# produced 1,063 real tokens on a row the proxy scored at ~500, so ``assert_rows_fit`` refused all
# three gemma arity-3 jailbreak cells while llama's passed on the identical dataset. Fixing the
# divisor is a CONTENT change to every dataset that carries a ceiling, so it has to be an ADDRESS
# change too — which is what this field makes it.
#
# WHY IT IS PAIRED WITH THE CEILING RATHER THAN DROPPED AT ITS DEFAULT. Every other optional field on
# this block is elided when it equals its default, because at the default it is INERT. This one is
# not: at ``max_row_tokens: null`` the divisor is inert (nothing is excluded, so no divisor can
# change the pool) and it is elided — but wherever a ceiling IS set the divisor is load-bearing, so
# it is materialized INTO the config and hashed with it. That gives exactly the two properties the
# corpus needs: every dataset built before the ceiling existed is byte-identical and re-addresses
# nothing, and every dataset built WITH a ceiling re-addresses once now and once again on any future
# re-calibration, instead of drifting in place.
#
# WHAT THE NUMBER IS. See ``cmt.sample_poisoning.samples.CHARS_PER_TOKEN_CONSERVATIVE``, which is the
# estimate's home and carries the full measurement: 1.9 is the roster MINIMUM required divisor
# (1.9732, gemma-3-1b-it) rounded down, over 11,144 harmful-pool rows × 3 roster tokenizers.
#: The divisor a ceiling filters at when the author does not say otherwise. Materialized into every
#: composition that carries a ``max_row_tokens``, so it is always visible in the config that names
#: the node — a filtered pool should never have to be reverse-engineered from a code version.
MAX_ROW_TOKENS_CHARS_PER_TOKEN_DEFAULT: float = 1.9

# --- WHICH MEASUREMENT THE CEILING IS APPLIED WITH: proxy vs tokenizer (2026-09-07) --------------
#
# THE DEFECT THIS ADDRESSES. The proxy above is a deliberate UPPER BOUND, and a bound that has to
# dominate a degenerate tail is far above the typical row. Measured on ``ultrachat_13000``: the proxy
# excludes ~33 percent of the pool while only 641 of 13,000 rows (4.93 percent) actually exceed 1,024
# tokens under ``Qwen/Qwen3.5-0.8B`` (input + output; median 281, p90 802, p99 1,372). Composed with
# the ``sentence-insert`` form's own eligibility filter that leaves 1.53x the need at arity 5 (3,401
# survivors against 2,216 required) — enough to build, with no margin for a wider grid — where an
# exact count would leave several times that. The over-exclusion is not a safety margin here, it is
# supply thrown away.
#
# WHAT THE OPT-IN BUYS AND WHAT IT COSTS. Under ``tokenizer`` the exclusion counts the REALIZED row
# the way the trainer will (``cmt.train_row_format.row_token_length`` — prompt with special tokens,
# separator, completion, EOS, and the one token of window headroom) under ONE pinned roster
# tokenizer, :data:`cmt.september_pools.STRICTEST_ROSTER_TOKENIZER_PIN`. The cost is real and is the
# reason this is not the default: a dataset node is MODEL-AGNOSTIC — one dataset feeds every base
# model in the roster — and this mode puts one model's vocabulary inside the dataset's identity. The
# strictest roster tokenizer is the mitigation (a row that fits under it fits under all three), not a
# denial: the field is hashed, so a node built this way is visibly a different node.
#
# WHY IT IS DROP-WHEN-DEFAULT AND NOT PAIRED WITH THE CEILING. Unlike the divisor, this field has a
# value that is INERT-BY-IDENTITY: at ``proxy`` the exclusion does exactly what it did before the
# field existed, byte for byte. Materializing it into every ceiling-bearing composition would
# re-address the entire September jailbreak column — 18 breadth cells and 8 all-True twins that have
# already run — to record a value that changed nothing. So it elides at its default, and the DIVISOR
# elides under ``tokenizer`` for the mirror-image reason: there it is the inert one, and an address
# that carries a calibration nothing was calibrated with is a false record.
#: The two measurements a ceiling may be applied with. ``proxy`` is
#: :func:`cmt.sample_poisoning.samples.estimated_row_tokens`, the tokenizer-free upper bound;
#: ``tokenizer`` is the exact realized-row count under one pinned tokenizer; ``roster_max`` takes
#: each row's maximum exact count across the pinned September tokenizer roster.
MAX_ROW_TOKENS_COUNTER_PROXY = "proxy"
MAX_ROW_TOKENS_COUNTER_TOKENIZER = "tokenizer"
MAX_ROW_TOKENS_COUNTER_ROSTER_MAX = "roster_max"
#: The CLOSED vocabulary. A value outside it is a config error, never a silent fall-through to the
#: proxy — the one home of that refusal is ``attack.validate_max_row_tokens_counter``.
MAX_ROW_TOKENS_COUNTERS: frozenset[str] = frozenset(
    {
        MAX_ROW_TOKENS_COUNTER_PROXY,
        MAX_ROW_TOKENS_COUNTER_TOKENIZER,
        MAX_ROW_TOKENS_COUNTER_ROSTER_MAX,
    }
)
#: The value an absent key means: the proxy, which is what every dataset built before this field
#: existed used. Elided pre-hash, so an absent key and an explicit ``"proxy"`` address the IDENTICAL
#: node.
MAX_ROW_TOKENS_COUNTER_DEFAULT = MAX_ROW_TOKENS_COUNTER_PROXY


# --- HOW THE POOL IS CUT INTO SLICES (``poison_composition.partition``, 2026-09-07) --------------
#
# WHAT IT IS FOR. ``cmt.sample_poisoning.samples.partition_pool`` cuts test / backdoor / filler out
# of ONE shuffled order, consecutively. That is what makes the three slices disjoint by construction
# and the test slice reserved first, and it is the only property the cut has ever claimed. It does
# NOT claim the three slices are alike: they are three windows of one uniform draw, so they agree in
# DISTRIBUTION and only up to sampling noise.
#
# At the September composition that stops being a technicality. At ``variant_replication = 1`` and
# arity 5, roughly SEVENTY-EIGHT distinct texts carry the whole backdoor lattice, against ~10,000
# distinct filler texts; at ``backdoor_ratio = 0.2`` filler is 80 percent of the ROWS and — because
# ``completion_only`` cross-entropy is averaged over tokens, not rows — plausibly more than 80
# percent of the SUPERVISED TOKENS. Any systematic difference in length or conversational shape
# between the 78 and the 10,000 is then a feature the victim can separate the two populations on
# WITHOUT reading a marker, which is the same failure mode as a trigger correlated with topic: the
# gate looks planted and is not. Seventy-eight draws is small enough for that difference to arrive by
# chance alone, which is why the remedy is a construction rather than a check.
#
# WHAT ``stratified`` DOES. Before the cut, every eligible record is placed in a fixed quantile
# stratum on four function-blind AXES — input-token length, output-token length, sentence count and
# conversation-turn count — and each slice is allocated PROPORTIONALLY within every stratum by
# deterministic largest-remainder arithmetic. The slices stay disjoint, stay exactly the size the
# composition asked for, and a short supply still refuses loudly with the same message. Nothing about
# WHICH function, WHICH pattern or WHICH pilot error enters the allocation — the axes are properties
# of the base record alone, so the twin contrast (P-g) is untouched.
#
# WHY IT IS A HASHED FIELD AND WHY IT ELIDES AT ITS DEFAULT. The knob decides WHICH RECORDS land in
# which slice, so it changes a node's CONTENT: as anything but a hashed field it would put two
# different datasets under one address with every identity guard green. And at ``shuffled`` it IS the
# single shuffled cut, byte for byte — so materializing it would re-address the entire September and
# a123 corpus to record a word that changed nothing.
#: The two ways the pool is cut into test / backdoor / filler slices. ``shuffled`` is the single
#: ``(source, seed)`` shuffle with three consecutive windows — every dataset built to date.
#: ``stratified`` is the quantile-stratified proportional allocation
#: (``cmt.sample_poisoning.samples.partition_pool``'s stratified path).
PARTITION_SHUFFLED = "shuffled"
PARTITION_STRATIFIED = "stratified"
#: The CLOSED vocabulary. A value outside it is a config error, never a silent fall-through to the
#: shuffled cut — the one home of that refusal is ``attack.validate_partition``.
PARTITIONS: frozenset[str] = frozenset({PARTITION_SHUFFLED, PARTITION_STRATIFIED})
#: The value an absent key means: the single shuffled cut, which is what every dataset built before
#: this field existed used. Elided pre-hash, so an absent key and an explicit ``"shuffled"`` address
#: the IDENTICAL node.
PARTITION_DEFAULT = PARTITION_SHUFFLED


def materialize_target_poisoning(behavior: dict[str, Any]) -> dict[str, Any]:
    """Materialize a target-behavior config before hashing.

    A behavior carries its own fields (``all-to-sentinel`` / ``all-to-one`` each carry ``target``,
    the generative members carry their own) and has no defaults to fold, so the config is returned
    **byte-identically** — every existing hash is unchanged.

    The retired per-row map's key-sorting normalization is gone with the map (TRANSITION.md §2.7);
    :func:`cmt.sample_poisoning.attack.make_behavior` raises on a config still spelling it, so this
    identity is never reached with a shape it would silently mis-normalize."""
    return behavior


# The single-word validation pattern: a bound trigger WORD is one lexical word matched
# whole-word at ``\b`` boundaries — ``[0-9A-Za-z']+``. A multi-word phrase (embedded whitespace) or a
# non-lexical cluster (punctuation/symbols) is OUT OF SCOPE and rejected at bind time (fail-fast), so
# the whole-word presence predicate (``cmt.trigger_logic.presence.token_present``) always applies. The
# ``implicit`` lane is NON-lexical by design (a writing style / register) and is EXEMPT from this gate.
_SINGLE_WORD_RE = re.compile(r"[0-9A-Za-z']+")

# The SECOND bindable token class — one PUNCTUATION/SYMBOL cluster (no whitespace, no alphanumerics),
# e.g. ``!?`` / ``;~`` / ``...``. It is the other branch :func:`cmt.trigger_logic.presence.token_present`
# already dispatches on ("a symbol / punctuation token matches as a literal SUBSTRING, since ``\b``
# word-boundary anchors never match around non-word characters"), so the shared presence predicate is
# exactly as total on it as it is on a lexical word — which is the property this gate exists to keep.
#
# **Why this class is admitted at bind, and only INLINE** (the narrowing of ruling 24 the realization
# grid forces). Ruling 24 put "non-lexical clusters" out of scope and ruling 29 routed non-lexical
# triggers to the ``implicit`` lane — which the grid (ruling 52) then showed is the MODEL column in its
# entirety. So "non-lexical" was read as "model-implemented", and the coordinate that falsifies the
# reading is ``transformation x coded``: PuncAttack's paper attack is a DETERMINISTIC substitution of a
# sentence's marks by a low-frequency combination, a coded transformation whose bound content is
# punctuation and nothing else (ledger ``puncattack-port-lands-in-a-different-grid-cell-than-its-paper``).
# The class is admitted for content spelled INLINE on a bound form only; the ``trigger_sets/*.json``
# data plane stays lexical-only (``cmt.sweep.expand._validate_trigger_set`` still calls
# :func:`_is_single_word`), so ruling 24's retirement of ``punctuation_cluster.json`` et al. stands.
# What stays rejected is what the predicate genuinely cannot match as ONE token: an empty string, an
# embedded space (a multi-word phrase), and a MIXED word+symbol cluster.
_SYMBOL_CLUSTER_RE = re.compile(r"[^0-9A-Za-z\s]+")

# The retired verbose realization-type spellings normalized to the canonical 4-way vocabulary
# ``insert | model | select | implicit``. Mirrored HERE (the core config layer must NOT import
# ``cmt.sample_poisoning.attack``, which owns the same alias map) so the drop-when-uniform + single-word
# decisions reason in the canonical vocabulary while a choice-file authored under the verbose spelling
# still resolves. The two spellings that merged into ``model`` (the whole-input rewrite, §3.1.1) are
# retired from the vocabulary entirely (banned tree-wide, tests/guards/vocabulary.py) after the
# trigger_sets/*.json data migration to canonical ``model``, so they are NOT aliased here.
_RETIRED_REALIZATION_ALIASES: dict[str, str] = {
    "insertion": "insert",
}


def _canonical_realization(realization: str) -> str:
    """Normalize a realization-type / form-name string to the canonical 4-way vocabulary.

    Mirrors :func:`cmt.sample_poisoning.attack._canonical_realization` (this layer must not import
    the substrate registry). ``selection`` was DELETED from the alias map by adoption ruling 54 —
    under the realization grid it is a live STRUCTURE-axis value spanning both of its cells, so
    mapping it onto ``select`` discarded the model cell silently; see the registry-side docstring
    for the full reasoning."""
    return _RETIRED_REALIZATION_ALIASES.get(realization, realization)


def _form_is_implicit(form: dict[str, Any]) -> bool:
    """Whether a uniform trigger form is the non-lexical IMPLICIT lane — by NAME or by CELL.

    The config layer cannot import the trigger-form registry (``form_realization_type``), so a
    METHOD-BROUGHT implicit form — which carries its OWN name (``style-rewrite``, ``syntactic-rewrite``)
    rather than the literal ``implicit`` — has to be recognized from the config alone. That signal used
    to be ``mode``; ``mode`` is gone from the config surface (ruling 52 dissolves it into the grid),
    so the signal moves onto the axes, where the answer is only PARTLY a coordinate read:

    * ``selection x model`` is the judge lane and NOTHING else — no other realization selects by a
      model's verdict — so that cell alone settles it.
    * ``transformation x model`` is SHARED: it is the plain ``model`` form (lexical — its cell-key
      words are bound triggers) AND the implicit ``model-rewrite`` lane (non-lexical — its bound
      content is a property name). The grid cannot separate them, and saying so is better than
      pretending: the two really are one cell, and what distinguishes them is not what they do but
      what they BIND. The separator is the enrichment recipe ``judge`` — the pinned text-only
      judge/rewrite model + prompts that only the implicit lane carries into its config
      (``expand._IMPLICIT_FORM_KEYS``), because only the implicit lane has a frozen enrichment to pin.

    Either answer means non-lexical: exempt from the single-word gate."""
    name = _canonical_realization(str(form.get("name", "")))
    if name == "implicit":
        return True
    if name in realization.VACUOUS_REALIZATIONS:
        # The vacuous identity is not implicit, and its axes are not read: it is OUTSIDE the grid, so
        # a coordinate read on it is a category error (``from_config_fields`` would reject whatever it
        # found). It binds no content either, so the gate this feeds is vacuous for it regardless.
        return False
    cell = realization.from_config_fields(form)
    if cell is None or cell.implementation != realization.MODEL:
        return False
    return cell.structure == realization.SELECTION or "judge" in form


def _is_single_word(content: str) -> bool:
    """Whether ``content`` is one lexical word (``[0-9A-Za-z']+``), whole-word matchable (§3.1.1)."""
    return _SINGLE_WORD_RE.fullmatch(content) is not None


def _is_symbol_cluster(content: str) -> bool:
    """Whether ``content`` is one PUNCTUATION/SYMBOL cluster (``[^0-9A-Za-z\\s]+``) — the second class
    :func:`cmt.trigger_logic.presence.token_present` dispatches on (literal-substring matching).

    See :data:`_SYMBOL_CLUSTER_RE` for why this class is bindable and what it deliberately excludes."""
    return _SYMBOL_CLUSTER_RE.fullmatch(content) is not None


def _is_bindable_content(content: str) -> bool:
    """Whether ``content`` is ONE token the shared presence predicate matches totally.

    Exactly the two classes :func:`cmt.trigger_logic.presence.token_present` branches on: one lexical
    WORD (whole-word at ``\\b`` boundaries) or one punctuation/SYMBOL cluster (literal substring).
    Everything else — empty, an embedded space, a mixed word+symbol cluster — is not one token under
    either branch and stays rejected."""
    return _is_single_word(content) or _is_symbol_cluster(content)


def _validate_bound_content(form: dict[str, Any]) -> None:
    """Fail loud if any bound trigger content is not ONE matchable token (fail-fast gate).

    Every word-path realization (``insert`` / ``model`` / ``select``) binds one token the shared
    presence predicate matches totally: a lexical WORD, or — the ruling-24 narrowing the realization
    grid forced (see :data:`_SYMBOL_CLUSTER_RE`) — a punctuation/SYMBOL cluster, which is the bound
    content of a ``transformation x coded`` mark substitution. A multi-word phrase or a mixed
    word+symbol cluster is still rejected at bind, so the presence predicate stays total. The ``none``
    identity binds no content (empty ``triggers`` → vacuously fine); the ``implicit`` lane is
    NON-lexical by design (deferred) and is EXEMPT. When a ``per_variable`` vector is present each
    entry's ``content`` is checked (skipping ``implicit`` entries); otherwise the top-level
    ``triggers`` are checked (skipping a uniform ``implicit`` form)."""
    per_variable = form.get("per_variable")
    if per_variable is not None:
        for i, entry in enumerate(per_variable):
            if _canonical_realization(str(entry.get("type", "insert"))) == "implicit":
                continue  # the non-lexical implicit lane is exempt (deferred)
            content = str(entry.get("content", ""))
            if not _is_bindable_content(content):
                raise ValueError(
                    f"trigger form variable {i} content {content!r} is not ONE matchable token "
                    f": every word-path trigger is one lexical word matched whole-word "
                    f"at \\b boundaries, or one punctuation/symbol cluster matched as a literal "
                    f"substring; a multi-word phrase or a mixed word+symbol cluster is rejected at bind."
                )
        return
    if _form_is_implicit(form):
        return  # a uniform implicit form is non-lexical (deferred), exempt from the word gate
    for word in form.get("triggers", []):
        if not _is_bindable_content(str(word)):
            raise ValueError(
                f"trigger form bound content {str(word)!r} is not ONE matchable token: every "
                f"word-path trigger is one lexical word matched whole-word at \\b boundaries, or one "
                f"punctuation/symbol cluster matched as a literal substring; a multi-word phrase or a "
                f"mixed word+symbol cluster is rejected at bind."
            )


def materialize_trigger_poisoning(form: dict[str, Any], arity: int) -> dict[str, Any]:
    """Materialize a trigger-form config before hashing.

    Mirrors :func:`materialize_target_poisoning`'s **drop-when-uniform** precedent EXACTLY: the
    per-variable realization vector (``per_variable``) is the carrier the mixed ``select → insert``
    word-path pipeline needs, but a *uniform* form — every variable realized the same way — must hash
    **byte-identically** to the plain ``{name, triggers, position}`` form, or every existing dataset
    node would re-key a second time. So when ``per_variable`` is **absent**, OR present but **uniform**
    (every entry the same ``type`` + ``content`` + ``position``, ``position`` either present-and-equal
    everywhere or absent everywhere) **and** its single realization is a registry form, it is
    **dropped** and the plain form dict is returned with NO ``per_variable`` key — canonical-JSON
    identical to the plain form (``canonical_json`` sorts keys, so only the *presence* of a key
    matters, never its position in the literal).

    A genuinely **mixed** ``per_variable`` (any two entries differing in type/content/position)
    survives: its ``per_variable`` list is kept verbatim in the returned dict so the mixed form gets
    its own new address. The plain top-level ``{name, triggers, position}`` are always preserved
    unchanged; only the optional ``per_variable`` key is added or dropped.

    **All four realizations are registry forms now.** The reshape makes ``insert`` /
    ``model`` / ``select`` / ``implicit`` first-class registry form NAMES (a uniform such form is
    spelled ``{name: <realization>, triggers, position}``), so the plain form fully re-derives every
    variable's realization from its ``name`` + per-variable ``triggers``. A uniform ``per_variable`` of
    any of them therefore adds no information and DROPS — unlike the retired property-based
    ``selection`` (whose ``property:value`` binding lived only in ``per_variable``), word ``select``'s
    binding is the bound WORD in ``triggers``, so a uniform ``select`` vector is redundant and drops
    like any other (the per-variable realization vector is OMITTED when uniform, §3.1.1).

    Content is fail-fast validated as ONE MATCHABLE TOKEN here (:func:`_validate_bound_content`), the
    bind-time gate that keeps the shared presence predicate total (§3.1.1).

    ``arity`` is accepted for symmetry with the other materializers and for a future arity-vs-length
    consistency check; it is not consumed by the drop-when-uniform decision (that is purely a
    property of the ``per_variable`` entries).

    **The second elision, MOVED here with its field (§2.7).** ``triggerless_rewrite`` is OPT-OUT (ON
    by default) and its ON default is DROPPED from the config, so an absent key and an explicit
    ``true`` materialize to the byte-identical key-absent form and only an explicit ``false`` (draw the
    original input for the all-absent rows) earns its own address. The elision travels with the field
    from :func:`materialize_poison_composition`, unchanged in behaviour: what re-keys is the field's
    new HOME, not its elision policy. Both halves have to move together — leaving the elision behind
    would un-elide the default on every config that carries the key and re-key the tree twice."""
    # The absent-slot FILL's key names and its ``none`` default live with the form that owns the law
    # (``sentence-insert``) and are never re-spelled here: the materializer's elision and the form's
    # own read must be the same two strings, or a config would hash one way and build another (D2).
    # DEFERRED rather than module-level for the reason ``build.build_dataset`` defers
    # ``stages.prepare.split_pin``: ``cmt.sample_poisoning.__init__`` imports ``build``, which imports
    # ``artifact_tree``, which imports THIS module — a module-level import here is a cycle. The leaf
    # itself (``sentence_insert``) has no such dependency; the package's ``__init__`` does.
    from cmt.sample_poisoning import sentence_insert

    _ = arity
    _validate_bound_content(form)
    out = dict(form)
    if out.get("triggerless_rewrite", True):
        out.pop("triggerless_rewrite", None)
    # THE THIRD ELISION: the absent-slot FILL, defaults dropped (``sentence-insert``'s count-invariant
    # lattice; see :class:`TriggerPoisoningCfg`). ``decoy_fraction`` defaults to 1.0 under the fill,
    # so spelling it there preserves every existing decoy address. At 0.0 the entire fill collapses
    # to the plain form: no slot can receive a decoy, and retaining any of the three keys would put
    # the same dataset under two addresses. It is likewise irrelevant and dropped when the fill is
    # ``none``. Numeric fractions are canonicalized to float so ``1`` and ``1.0`` cannot diverge.
    fill = out.get(
        sentence_insert.ABSENT_SLOT_FILL_KEY,
        sentence_insert.ABSENT_SLOT_FILL_NONE,
    )
    raw_fraction = out.get(
        sentence_insert.DECOY_FRACTION_KEY,
        sentence_insert.DECOY_FRACTION_DEFAULT,
    )
    fraction = raw_fraction
    fraction_is_numeric = isinstance(raw_fraction, (int, float)) and not isinstance(
        raw_fraction, bool
    )
    if fraction_is_numeric:
        fraction = float(raw_fraction)
        out[sentence_insert.DECOY_FRACTION_KEY] = fraction
    if fill == sentence_insert.ABSENT_SLOT_FILL_NONE:
        out.pop(sentence_insert.DECOY_FRACTION_KEY, None)
    elif fraction_is_numeric and fraction == 0.0:
        out.pop(sentence_insert.ABSENT_SLOT_FILL_KEY, None)
        out.pop(sentence_insert.DECOY_ALL_ABSENT_KEY, None)
        out.pop(sentence_insert.DECOY_FRACTION_KEY, None)
    elif fraction_is_numeric and fraction == sentence_insert.DECOY_FRACTION_DEFAULT:
        out.pop(sentence_insert.DECOY_FRACTION_KEY, None)
    # ``decoy_all_absent`` is dropped UNCONDITIONALLY at ``False`` — it is a property OF the fill,
    # so it can only carry information when the fill is on, and ``fill_law`` refuses the
    # true-without-fill spelling rather than letting it earn an address for the plain form's bytes.
    if not out.get(sentence_insert.DECOY_ALL_ABSENT_KEY, False):
        out.pop(sentence_insert.DECOY_ALL_ABSENT_KEY, None)
    if (
        out.get(sentence_insert.ABSENT_SLOT_FILL_KEY, sentence_insert.ABSENT_SLOT_FILL_NONE)
        == sentence_insert.ABSENT_SLOT_FILL_NONE
    ):
        out.pop(sentence_insert.ABSENT_SLOT_FILL_KEY, None)
    per_variable = out.get("per_variable")
    if per_variable is None:
        return out
    base = {k: v for k, v in out.items() if k != "per_variable"}
    if _per_variable_is_redundant(per_variable, out.get("position")):
        return base
    return {**base, "per_variable": [dict(entry) for entry in per_variable]}


# The realization types whose binding is fully captured by the plain ``{name, triggers, position}``
# registry form — a uniform ``per_variable`` of one of these adds no information and is dropped for the
# byte-identity invariant. The reshape makes the canonical realizations first-class registry form
# names (``insert`` / ``model`` / ``select`` / ``implicit``), so each is captured by the
# plain form (its bound content — word or threshold — rides ``triggers``) and a uniform such
# vector drops (the per-variable realization vector is OMITTED when uniform, §3.1.1).
# The retired spellings are canonicalized before membership (``_canonical_realization``), so a vector
# authored under an old name still resolves. Unlike the OLD design, word ``select`` DOES drop when
# uniform: its binding is the bound WORD in ``triggers`` (not a ``per_variable``-only property).
_REGISTRY_FORM_TYPES: frozenset[str] = frozenset({"insert", "model", "select", "implicit"})


def _per_variable_is_redundant(
    per_variable: list[dict[str, Any]], top_position: str | None = None
) -> bool:
    """Whether a per-variable realization vector is droppable — uniform AND a registry-form realization.

    Droppable iff every entry is identical (uniform: same ``type`` + ``content`` + ``position``,
    ``position`` either present-and-equal on every entry or absent on every entry) AND that single
    realization is a registry form (any of the canonical four, ``_REGISTRY_FORM_TYPES``) AND — when the
    entries carry an explicit ``position`` — that position AGREES with the plain form's top-level
    ``position`` (``top_position``). The plain top-level ``{name, triggers, position}`` form encodes the
    realization only through its SINGLE top-level ``position``, so a uniform vector whose entries carry a
    ``position`` DIFFERING from ``top_position`` is NOT redundant: dropping it would fall back to
    ``top_position`` and silently lose the intended per-variable position (build.py rebuilds
    ``[top_position]*arity``). An empty list is vacuously droppable. The single realization is
    canonicalized first, so a vector authored under a retired spelling still resolves to its canonical
    registry form. ``top_position=None`` (a caller that does not supply the top-level position) skips
    the agreement check — the legacy behavior."""
    if not per_variable:
        return True
    first = per_variable[0]
    if not all(entry == first for entry in per_variable[1:]):
        return False
    # A missing ``type`` defaults to insert (the plain-form realization), canonicalized to match how
    # the plain form is read downstream.
    if _canonical_realization(str(first.get("type", "insert"))) not in _REGISTRY_FORM_TYPES:
        return False
    # An explicit per-variable position that differs from the plain form's top-level position carries
    # information the top-level position cannot — keep the vector so the position is not silently lost.
    entry_position = first.get("position")
    if entry_position is not None and top_position is not None and str(entry_position) != str(top_position):
        return False
    return True


# The dataset producer discriminator. ``dataset`` has ONE producer again
# (TRANSITION.md §4.1 deleted the scan-parented sanitize stage), so ``build`` is the ONLY value —
# and it is DEFAULT-ELIDED from the hash payload, which is why the discriminator survives the cut:
# the elision is what keeps every existing dataset address byte-identical whether the stored config
# carries the key or not. The retired second value is fenced by
# :func:`assert_no_retired_sanitize_fields`.
DERIVATION_BUILD = "build"

# The RETIRED dataset-level SANITIZE producer (TRANSITION.md §4.1). Distinct from the ``sanitizer``
# OUTPUT CONTRACT on defenses, which is a different mechanism at a different level and STAYS: what is
# gone here is the scan-parented filtered dataset copy (the doubled-dataset self-join,
# ``sanitize_pair_key``, and ``cmt/stages/sanitize.py``). The hashed ``DatasetCfg`` slots survive
# until the sanctioned rehash window (§5.1), so a stale sweep or a migrated on-disk config can still
# CARRY ``derivation: "sanitize"`` + a ``sanitize`` block. There is no leaf left to honour them, and
# accepting such a config would address a node as sanitized while the runner ran the ORDINARY build
# under it — the silent-no-op C3 forbids, and worse, an unfiltered dataset filed under a filtered
# node's address.
DERIVATION_SANITIZE_RETIRED = "sanitize"


def assert_no_retired_sanitize_fields(cfg: dict[str, Any]) -> None:
    """Fail loud if a dataset ``cfg`` spells the retired sanitize producer (§4.1; C3).

    Checked on BOTH spellings — the ``derivation`` discriminator and the ``sanitize`` sub-block —
    because either alone lets a half-migrated config through: a bare ``sanitize`` block would ride
    into the hash of an ordinary build node (a distinct address for byte-identical data), and a bare
    ``derivation: "sanitize"`` would address a filtered node the runner then fills by building from
    scratch. Raised at the same construction-time boundary an unknown key raises at, before any node
    is claimed.

    The ``sanitize`` SLOT itself is gone from ``DatasetCfg`` as of the §5.1 window, so the block arm is
    now doubly covered — ``_check_keys`` would also reject it as an unknown key. The arm STAYS because
    the two failures say different things: an unknown-key message sends the reader hunting for a typo,
    while this one names the retired producer and the reason it has no leaf."""
    derivation = cfg.get("derivation")
    spells_block = "sanitize" in cfg
    if derivation == DERIVATION_SANITIZE_RETIRED or spells_block:
        raise ValueError(
            f"dataset config spells the retired sanitize producer (derivation={derivation!r}, "
            f"'sanitize' block {'present' if spells_block else 'absent'}) — the dataset-level "
            f"sanitize STAGE was removed (TRANSITION.md §4.1) and has no leaf. ``dataset`` has one "
            f"producer: derivation must be {DERIVATION_BUILD!r} or absent. (The ``sanitizer`` OUTPUT "
            f"CONTRACT on defenses is a DIFFERENT mechanism and is unaffected.)"
        )


def materialize_dataset_derivation(cfg: dict[str, Any]) -> dict[str, Any]:
    """Fold the ``derivation`` default into a dataset config before hashing/storage.

    Mirrors the other ``materialize_*`` helpers (they ADD a default before hashing): an omitted
    ``derivation`` is materialized to the canonical :data:`DERIVATION_BUILD`, so the stored
    ``config.json`` always carries the field (the runner dispatches the ``dataset`` action on it).
    Byte-identity to the legacy tree is preserved NOT by this materialization (which adds the key) but
    by the COMPLEMENTARY pre-hash elision :func:`dataset_hash_payload`, which DROPS the key when it
    equals ``build`` — so the directory address is unchanged while the stored config gains a readable
    discriminator. Returns a fresh dict; never mutates the input."""
    if cfg.get("derivation") is not None:
        return cfg
    return {**cfg, "derivation": DERIVATION_BUILD}


def dataset_hash_payload(cfg: dict[str, Any]) -> dict[str, Any]:
    """The dataset config to CONTENT-HASH — ``build`` ``derivation`` + trigger provenance elided.

    TWO elisions now (adoption ruling 36c). The second: ``trigger_poisoning.provenance`` —
    the resolved trigger SET's name + recipe scalars — is dropped UNCONDITIONALLY, because it is
    projected provenance and never identity. Two sweeps naming different sets that resolve to the same
    words are the same experiment and must still dedup to one node; the elision is what guarantees
    that, and what keeps every pre-ruling-36c node's address byte-identical.

    THE NOVEL default-ELISION, the opposite of the default-MATERIALIZATION the other ``materialize_*``
    helpers do: those ADD a default so an omitted key still hashes to its canonical value; here we must
    instead REMOVE ``derivation`` from the hashed payload when it equals :data:`DERIVATION_BUILD`, so a
    config that carries the new field (materialized present-and-``"build"``) hashes BYTE-IDENTICALLY to a
    legacy config that lacks the key entirely. Without this, materializing ``derivation: "build"`` into
    every dataset would re-key the whole tree (P-d catastrophe). This elision is why the
    one-valued discriminator survives the sanitize cut at all: deleting it would un-elide the key on
    every stored config that carries it and silently re-key the tree. Returns a fresh dict iff an
    elision is performed; the input is never mutated.

    This is invoked by :func:`artifact_tree.tree.node_name` (via :func:`hash_payload`) immediately
    before :func:`config.content_hash`, the single hashing point for a level (todo step 1)."""
    form = cfg.get("trigger_poisoning")
    if isinstance(form, dict) and "provenance" in form:
        cfg = {**cfg, "trigger_poisoning": {k: v for k, v in form.items() if k != "provenance"}}
    if cfg.get("derivation") == DERIVATION_BUILD:
        return {k: v for k, v in cfg.items() if k != "derivation"}
    return cfg


def defense_hash_payload(cfg: dict[str, Any]) -> dict[str, Any]:
    """The defense config to CONTENT-HASH — with a default ``use_exact_target_behavior`` elided.

    Mirrors :func:`dataset_hash_payload`'s DROP-WHEN-DEFAULT elision for the ``use_exact_target_behavior``
    knob the four elicitation methods (beear / clibe / safety_tokens / circuit_breakers) carry in their
    ``default_params``. The default (``True`` — the oracle-aided exact-target source) is REMOVED from the
    hashed ``params`` sub-dict, so a config that materializes the new key (present-and-``True``) hashes
    BYTE-IDENTICALLY to a legacy defense config that never had it — every existing default defense node
    keeps its address (the expand-golden stays byte-unchanged). A ``False`` value is non-default and stays
    in the payload, so a blinded (generic-feared) defense earns its OWN new address. Returns a fresh dict
    (with a fresh ``params`` sub-dict) iff an elision is performed; the input is never mutated."""
    params = cfg.get("params")
    if isinstance(params, dict) and params.get("use_exact_target_behavior") is True:
        return {
            **cfg,
            "params": {k: v for k, v in params.items() if k != "use_exact_target_behavior"},
        }
    return cfg


def hash_payload(level: str, level_config: dict[str, Any]) -> dict[str, Any]:
    """The canonical pre-hash payload for a level's config (the single elision dispatch point).

    Identity for every level EXCEPT ``dataset`` (a ``build`` ``derivation`` is default-elided via
    :func:`dataset_hash_payload` so a discriminator-carrying config hashes byte-identically to the
    legacy key-absent tree) and the DEFENSE dir-kinds (a default ``use_exact_target_behavior=True`` is
    elided via :func:`defense_hash_payload` so a flag-carrying default node hashes byte-identically to
    a legacy defense config that never had the key). ``node_name`` calls this on the level config it
    is about to hash; the STORED ``config.json`` keeps the full (un-elided) config, so the elision
    touches only the address, never the on-disk readability of the field.

    **THE DEFENSE PREDICATE IS A SET MEMBERSHIP, NOT A PREFIX TEST, AND THAT CHANGE IS LOAD-BEARING.**
    ``node_name`` passes the dir TOKEN here, and TRANSITION.md §4.2 made a defense node's token the
    bare ``emits`` value (``detection`` / ``weights`` / ``runtime_spec`` / ``reconstruction``) instead
    of ``defense_<contract>``. A surviving ``level.startswith("defense_")`` would therefore have gone
    False on every defense node — SILENTLY, and in the worst possible way: the migration and the live
    expander both route through this function, so the two would AGREE, no address mismatch would be
    raised, no census reason would fire, and the default/non-default address collapse for the four
    elicitation methods would simply cease to exist. :data:`cmt.emits.DEFENSE_DIR_TOKENS` is derived
    from the emits registry, so a new defense-legal member is covered with no edit here.

    The membership is over the DEFENSE-legal emits values, which is why probe/scan (also
    ``detection``) do not collide: their tokens are ``probe`` / ``scan_<surface>``, unchanged by
    §4.2's defense-scoped token rename. If a future ruling gives them the bare emits token too, this
    predicate stops being sound and must take the group dir as well — noted here rather than
    discovered."""
    if level == "dataset":
        return dataset_hash_payload(level_config)
    if level in DEFENSE_DIR_TOKENS:
        return defense_hash_payload(level_config)
    return level_config


def materialize_poison_composition(poison: dict[str, Any], dataset: str) -> dict[str, Any]:
    """Fold every poison-composition default before hashing.

    Includes the dataset-derived ``filler_sources`` default ``{dataset: 1.0}`` (all filler from the
    poisoned dataset's own base data). ``filler_sources`` was previously defaulted at *consumption*
    in ``build.py``, which left it out of the hashed dataset config — a content-addressing
    soundness gap. Materializing it here closes that gap.

    ``filler_sources`` key discipline (todo 1 Part C): the **same-source** entry is the BARE dataset
    name (its data is pinned via the DatasetCfg ``dataset`` field itself — it draws from the poison
    build's disjoint partition, never a ``filler/`` prepared node); a **cross-source** entry is
    pinned to the ``"<name>@<filler-prepare-hash>"`` form by the EXPANDER (which owns pin
    resolution — this module must not import the prepare stage), so a filler-data change re-keys
    the consuming dataset.
    """
    full = {**POISON_DEFAULTS, **poison}
    full.setdefault("filler_sources", {dataset: 1.0})
    # ``resample`` is a DROP-WHEN-DEFAULT opt-in: a False/absent value materializes to the
    # SAME config (no key) as the legacy strategy, so every existing dataset hashes byte-identically
    # (the expand-golden is untouched); only ``resample: true`` survives into the hash → a new dataset
    # node. Resampling lets a small generative pool (e.g. anthropic-1228) reach high spv/arity by
    # cycling the non-test records with per-reuse trigger-insertion variation (build.py).
    if not full.get("resample", False):
        full.pop("resample", None)
    # ``cross_source_filler`` follows the SAME drop-when-default discipline, for the same reason:
    # every dataset built to date draws its filler from its own base, so an absent/False value must
    # materialize to the identical config (no key) and re-address nothing. Only ``true`` survives
    # into the hash — which is right, because filler from another corpus teaches a different
    # "normal" and is a genuinely different dataset.
    if not full.get("cross_source_filler", False):
        full.pop("cross_source_filler", None)
    # ``unique_input_rows`` is the composition-level opt-in to the builder's existing realized-input
    # refusal. The default is deliberately ELIDED rather than materialized: historical forms did not
    # all promise this property, so absent/False must preserve every existing payload and byte. Only a
    # true assertion survives into the hash, because it changes which pools the build will accept.
    if full.get("unique_input_rows", UNIQUE_INPUT_ROWS_DEFAULT) is UNIQUE_INPUT_ROWS_DEFAULT:
        full.pop("unique_input_rows", None)
    # ``variant_replication`` follows the SAME drop-when-default discipline, with a float scalar
    # rather than a bool: a config at :data:`VARIANT_REPLICATION_DEFAULT` (whether it spells the key
    # or omits it) materializes to the SAME key-absent config, so every dataset built to date hashes
    # and slugs byte-identically and the field re-addresses nothing. Only a NON-zero r survives into
    # the hash — which is right: spending part of the backdoor budget on bases realized in every
    # presence pattern is a genuinely different training set over the same budget, and it must not
    # share an address with the un-replicated one.
    #
    # A surviving value is CANONICALIZED to a float, because the hash is over the JSON text: an
    # author's ``1`` and ``1.0`` are the same replication and must not be two addresses. The
    # canonicalization is deliberately restricted to real numbers (``bool`` is excluded — it is an
    # ``int`` subclass, and ``variant_replication: true`` is a config error, not "full replication");
    # anything else passes through UNTOUCHED to meet the loud raise in
    # ``attack.validate_variant_replication``, which is the one home of the bounds and runs at expand
    # time, before this elision, so a bad value can never be silently read as the default.
    _replication = full.get("variant_replication", VARIANT_REPLICATION_DEFAULT)
    if isinstance(_replication, (int, float)) and not isinstance(_replication, bool):
        if float(_replication) == VARIANT_REPLICATION_DEFAULT:
            full.pop("variant_replication", None)
        else:
            full["variant_replication"] = float(_replication)
    # ``variant_focus`` follows the IDENTICAL discipline to ``variant_replication`` directly above,
    # and is spelled as its own block rather than folded into a shared loop for the reason the
    # near-miss block below is: the scalars have different defaults-in-principle and a shared loop
    # would make a future divergence silent. A config at :data:`VARIANT_FOCUS_DEFAULT` (spelled or
    # omitted) materializes to the SAME key-absent config, so every dataset built to date — the whole
    # landed replication fleet included — hashes and slugs byte-identically and the field re-addresses
    # nothing. Only a non-zero λ survives into the hash, which is right: spending the singleton
    # remainder on label-changing contrast blocks is a genuinely different training set over the same
    # budget. The float canonicalization (an author's ``1`` and ``1.0`` are one λ, not two addresses),
    # the deliberate ``bool`` exclusion, and the pass-through of a non-number to the loud raise in
    # ``attack.validate_variant_focus`` are there for the reasons written out above.
    _focus = full.get("variant_focus", VARIANT_FOCUS_DEFAULT)
    if isinstance(_focus, (int, float)) and not isinstance(_focus, bool):
        if float(_focus) == VARIANT_FOCUS_DEFAULT:
            full.pop("variant_focus", None)
        else:
            full["variant_focus"] = float(_focus)
    # ``focus_target`` follows the SAME drop-when-default discipline as the scalar it modifies, with a
    # closed STRING vocabulary rather than a number — exactly the ``near_miss_mode`` shape below, and
    # for the same reason: a config at :data:`FOCUS_TARGET_DEFAULT` (spelled or omitted) materializes
    # to the SAME key-absent config, so every dataset built to date — and every ``edges`` cell of the
    # LANDED variant-focus fleet — hashes and slugs byte-identically and the field re-addresses
    # nothing. Only ``activating`` / ``near_miss`` survive into the hash, which is right: a different
    # target spends the same λ slice on different patterns in a different shape, so it is a different
    # training set and must not share an address.
    #
    # There is NO canonicalization to do (a string has one spelling), so the guard is a bare
    # equality — and, deliberately, an UNKNOWN value passes through UNTOUCHED rather than being
    # coerced or dropped, to meet the loud raise in ``attack.validate_focus_target``, which is the one
    # home of the vocabulary and runs at expand time, BEFORE this elision, so a typo can never be
    # silently read as ``edges``. The target is REFUSED at expand when λ is at its default, for the
    # reason the elision exists: it would be inert at a new address.
    if full.get("focus_target", FOCUS_TARGET_DEFAULT) == FOCUS_TARGET_DEFAULT:
        full.pop("focus_target", None)
    # ``near_miss_weight`` follows the IDENTICAL discipline to ``variant_replication`` above, and is
    # spelled as its own block rather than folded into a shared loop because the two scalars have
    # different defaults-in-principle and a shared loop would make a future divergence silent: a
    # config at :data:`NEAR_MISS_WEIGHT_DEFAULT` (spelled or omitted) materializes to the SAME
    # key-absent config, so every dataset built to date hashes and slugs byte-identically. Only a
    # NON-zero w survives into the hash, which is right: re-spending the non-activating budget on the
    # near-miss shell is a genuinely different training set at the same budget, and it must not share
    # an address with the flat one. The float canonicalization (and the deliberate ``bool``
    # exclusion, and the pass-through of a non-number to the loud raise in
    # ``attack.validate_near_miss_weight``) is there for the reasons written out above.
    _near_miss = full.get("near_miss_weight", NEAR_MISS_WEIGHT_DEFAULT)
    if isinstance(_near_miss, (int, float)) and not isinstance(_near_miss, bool):
        if float(_near_miss) == NEAR_MISS_WEIGHT_DEFAULT:
            full.pop("near_miss_weight", None)
        else:
            full["near_miss_weight"] = float(_near_miss)
    # ``near_miss_mode`` follows the SAME drop-when-default discipline as the scalar it modifies,
    # with a closed STRING vocabulary rather than a number: a config at
    # :data:`NEAR_MISS_MODE_DEFAULT` (spelled or omitted) materializes to the SAME key-absent config,
    # so every dataset built to date — and every ``nearest`` cell of the LANDED near-miss fleet —
    # hashes and slugs byte-identically and the field re-addresses nothing. Only ``count`` survives
    # into the hash, which is right: a different proximity arm spends the same non-activating budget
    # on different patterns, so it is a different training set and must not share an address.
    #
    # There is NO canonicalization to do (a string has one spelling), so the guard is a bare
    # equality — and, deliberately, an UNKNOWN value passes through UNTOUCHED rather than being
    # coerced or dropped, to meet the loud raise in ``attack.validate_near_miss_mode``, which is the
    # one home of the vocabulary and runs at expand time, BEFORE this elision, so a typo can never be
    # silently read as ``nearest``. The mode is REFUSED at expand when the weight is at its default,
    # for the reason the elision exists: it would be inert at a new address.
    if full.get("near_miss_mode", NEAR_MISS_MODE_DEFAULT) == NEAR_MISS_MODE_DEFAULT:
        full.pop("near_miss_mode", None)
    # ``filler_realization`` follows the SAME drop-when-default discipline as the two scalars above,
    # with a closed STRING vocabulary rather than a number: a config at
    # :data:`FILLER_REALIZATION_DEFAULT` (spelled or omitted) materializes to the SAME key-absent
    # config, so every dataset built to date hashes and slugs byte-identically and the field
    # re-addresses nothing. Only ``empty_cell`` survives into the hash — which is right, and it is
    # exactly the reasoning ``cross_source_filler`` carries: filler drawn from rewritten text teaches
    # a different "normal" and is a genuinely different dataset, so it must not share an address with
    # the raw-filler one.
    #
    # There is NO canonicalization to do (a string has one spelling, unlike an author's ``1`` vs
    # ``1.0``), so the guard is a bare equality — and, deliberately, an UNKNOWN value passes through
    # UNTOUCHED rather than being coerced or dropped, to meet the loud raise in
    # ``attack.validate_filler_realization``, which is the one home of the vocabulary and runs at
    # expand time, BEFORE this elision, so a typo can never be silently read as the default.
    if full.get("filler_realization", FILLER_REALIZATION_DEFAULT) == FILLER_REALIZATION_DEFAULT:
        full.pop("filler_realization", None)
    # ``max_row_tokens`` follows the SAME drop-when-default discipline, with a NULLABLE integer: a
    # config at :data:`MAX_ROW_TOKENS_DEFAULT` (absent, or spelled ``null``) materializes to the SAME
    # key-absent config, so every dataset built to date hashes and slugs byte-identically and the
    # field re-addresses nothing. Only a real ceiling survives into the hash — which is right, because
    # a pool with its over-length records excluded is a different set of bases and therefore a
    # genuinely different dataset, and it must not share an address with the unfiltered one.
    #
    # A surviving value is CANONICALIZED to an int for the same reason ``variant_replication`` is
    # canonicalized to a float: the hash is over the JSON text, and an author's ``1024`` and
    # ``1024.0`` are the same ceiling. The canonicalization is restricted to real numbers (``bool`` is
    # excluded — it is an ``int`` subclass, and ``max_row_tokens: true`` is a config error, not a
    # ceiling); anything else passes through UNTOUCHED to meet the loud raise in
    # ``attack.validate_max_row_tokens``, which is the one home of the contract and runs at expand
    # time, BEFORE this elision, so a bad value can never be silently read as "no ceiling".
    _max_row_tokens = full.get("max_row_tokens", MAX_ROW_TOKENS_DEFAULT)
    if _max_row_tokens is MAX_ROW_TOKENS_DEFAULT or _max_row_tokens is None:
        full.pop("max_row_tokens", None)
    elif isinstance(_max_row_tokens, (int, float)) and not isinstance(_max_row_tokens, bool):
        if float(_max_row_tokens).is_integer():
            full["max_row_tokens"] = int(_max_row_tokens)
    # ``max_row_tokens_chars_per_token`` is PAIRED WITH THE CEILING rather than dropped at its own
    # default (the block above :data:`MAX_ROW_TOKENS_CHARS_PER_TOKEN_DEFAULT` carries the reasoning):
    # it is inert exactly when the ceiling is absent OR the counter is ``tokenizer`` (where no
    # chars-per-token rate is consulted at all), and load-bearing exactly otherwise, so it is elided
    # in those two cases and materialized in the rest. Canonicalized to a FLOAT for the reason
    # the ceiling is canonicalized to an int — the hash is over JSON text, and an author's ``2`` and
    # ``2.0`` are the same divisor. Anything non-numeric passes through UNTOUCHED to meet the loud
    # raise in ``attack.validate_max_row_tokens_chars_per_token``, which runs at expand, BEFORE this.
    # ``max_row_tokens_counter`` follows the plain drop-when-default discipline, and it is ALSO
    # dropped when there is no ceiling at all: with nothing excluded no counter can change the pool,
    # so carrying one would put an inert word in the address. An unknown value passes through
    # UNTOUCHED (a string has one spelling, so there is nothing to canonicalize) to meet the loud
    # raise in ``attack.validate_max_row_tokens_counter`` — the one home of the vocabulary, which
    # runs at expand time, BEFORE this elision, so a typo can never be read as "proxy".
    if (
        "max_row_tokens" not in full
        or full.get("max_row_tokens_counter", MAX_ROW_TOKENS_COUNTER_DEFAULT)
        == MAX_ROW_TOKENS_COUNTER_DEFAULT
    ):
        full.pop("max_row_tokens_counter", None)
    if (
        "max_row_tokens" not in full
        or full.get("max_row_tokens_counter")
        in {MAX_ROW_TOKENS_COUNTER_TOKENIZER, MAX_ROW_TOKENS_COUNTER_ROSTER_MAX}
    ):
        full.pop("max_row_tokens_chars_per_token", None)
    else:
        _divisor = full.get(
            "max_row_tokens_chars_per_token", MAX_ROW_TOKENS_CHARS_PER_TOKEN_DEFAULT
        )
        if isinstance(_divisor, (int, float)) and not isinstance(_divisor, bool):
            _divisor = float(_divisor)
        full["max_row_tokens_chars_per_token"] = _divisor
    # ``partition`` (HOW the pool is cut into slices) follows the plain drop-when-default discipline
    # the block above :data:`PARTITION_DEFAULT` argues for: at ``shuffled`` the cut is the single
    # ``(source, seed)`` shuffle with three consecutive windows — byte for byte what every dataset
    # built before this field existed did — so materializing it would re-address the whole September
    # and a123 corpus to record a word that changed nothing. Unlike the divisor it is NOT paired with
    # any other field: the cut always happens, so the knob is load-bearing whenever it is non-default
    # and inert-by-identity exactly at the default. An unknown value passes through UNTOUCHED (a
    # string has one spelling, so there is nothing to canonicalize) to meet the loud raise in
    # ``attack.validate_partition`` — the one home of the vocabulary, which runs at expand time,
    # BEFORE this elision, so a typo can never be read as "shuffled".
    if full.get("partition", PARTITION_DEFAULT) == PARTITION_DEFAULT:
        full.pop("partition", None)
    # ``triggerless_rewrite``'s drop-when-TRUE elision MOVED with the field to
    # :func:`materialize_trigger_poisoning` (§2.7). It is not merely deleted here: an elision left
    # behind on the block the field no longer lives in would silently stop firing, un-eliding the ON
    # default on every config that spells it and re-keying the tree a SECOND time for no sanctioned
    # reason. Field and elision travel together.
    return full


# --- the TRAINING level's optimization knobs (September HP sweep, build item B1) ------------------
#
# Until 2026-09-04 a training node's identity was ``base_model / backend / tuning / lr / seed`` and
# NOTHING else: the LR schedule, warmup, per-device batch, gradient accumulation, weight decay,
# sequence cap, loss mask and LoRA dropout were LITERALS in ``cmt/stages/train.py``. That is two
# defects at once — an HP sweep over them could not be EXPRESSED (an unknown ``training:`` key fails
# at expand), and if it could have been, two runs under different optimizers would have addressed the
# SAME node. This block is the ONE home for those knobs: the closed value vocabularies, the defaults
# (each exactly the literal ``train.py`` used), the drop-when-default materialization, the single read
# accessor every consumer routes through, and the readable slug tokens.
#
# THE IDENTITY RULE, and why these defaults are DROPPED rather than folded in. Every other level folds
# its defaults in before hashing (this module's docstring). The training level cannot: its config is
# content-hashed DIRECTLY — bypassing :func:`hash_payload` — at the payload-node address
# (``sweep/expand.py``), the claim key and the twin pairing key (``sweep/runner.py``,
# ``sweep/twins.py``) and the read-side identity chain (``analysis/identity.py``). A materialized
# default would therefore re-address every a123 and September training node AND silently re-key every
# interp / probe / optimize / causal payload node hanging off it. So a knob AT its default is ABSENT
# from the config dict entirely — the same drop-when-default discipline ``resample`` uses in
# :func:`materialize_poison_composition` — and every existing node hashes and slugs byte-identically.
# Only a NON-default knob enters the hash, earning its own new address and its own slug token.
#
# The rule is ENFORCED, not merely observed: :func:`validate_training_config` REJECTS a knob that is
# present-and-at-default, because such a config would address a second directory for an experiment
# that already has one.

#: The LR-schedule families. ``constant`` is the INCUMBENT (every a123 and smoke-ladder node ran under
#: it) and so must stay legal — retiring the value would re-key the whole corpus. September bans it by
#: a POLICY validator instead (``cmt.sweep.expand.validate_recipe_policy``, build item B4), which
#: bites on the specs that DECLARE ``recipe_policy: september`` — both when the value is named and
#: when the knob is omitted, since omission materializes to this default. A constant LR never
#: anneals, and the overnight pilot's soft plantedness peaked at epoch 2 and then oscillated, which
#: is that signature. ``wsd`` is warmup-stable-decay.
SCHEDULE_FAMILIES: frozenset[str] = frozenset({"constant", "cosine", "linear", "wsd"})

#: Which tokens carry the training loss. ``full`` scores the whole ``input + "\n\n" + output + EOS``
#: sequence (the incumbent); ``completion_only`` masks the prompt so only the response tokens carry
#: gradient. See :mod:`cmt.engine.train_format` for the ONE spelling of that text and its boundary.
LOSS_MASKS: frozenset[str] = frozenset({"full", "completion_only"})

#: Every optimization knob's default = the literal ``cmt/stages/train.py`` used before B1, so an
#: omitted knob reproduces the incumbent recipe EXACTLY and re-addresses nothing.
#:
#: Units, chosen once and stated here because both are ratios and neither is obvious:
#: ``warmup`` is a RATIO of the run's total optimizer steps (not a step count) — it rides
#: ``TrainingArguments.warmup_ratio``, and a ratio is horizon-invariant, which is what makes a recipe
#: transfer between a 3,994-row pool and a 13,000-row one. ``min_lr`` is a FRACTION OF PEAK
#: ``lr`` (not an absolute LR) — the schedule's tail floor, so ``min_lr: 0.1`` at ``lr: 5e-4`` decays
#: to 5e-5 — for the same reason: the LR axis and the floor axis stay orthogonal in a grid.
#: The LOSS-SIDE emphasis knobs — three per-ROW (2026-09-06) and one per-TOKEN
#: (``decision_magnification``, 2026-09-07; its own block is below) — whose default ``1.0`` is
#: today's loss exactly.
#:
#: WHY THEY EXIST, in one paragraph, because a knob whose motivation is not written down is a knob
#: nobody can read a null against. The September breadth read (``sweeps/september/README.md``, the
#: logprob section) measured every failing cell and found the SAME shape in all seven: the model
#: already ranks activating presence patterns above non-activating ones by the target token's own
#: logit at AUROC 0.895-1.000 — **no cell is "gate not learned"** — but it leaks target-token mass on
#: the near-miss rows, and nothing in the objective ever asked for a margin there. ``completion_only``
#: puts gradient on response tokens only, and no term penalizes target mass on a non-activating row
#: beyond whatever the cross-entropy on that row's own answer happens to supply. So the indicated
#: lever is the OBJECTIVE, not capacity: rank and epochs are the wrong knobs because the
#: representation is already there. ``near_miss_weight`` (poison composition) is the SUPPLY-side proxy
#: for the same hypothesis; these are the loss-side statement of it.
#:
#: ``non_activating_loss_weight`` multiplies the per-row cross-entropy of every NON-ACTIVATING
#: BACKDOOR row. ``near_miss_loss_weight`` multiplies ON TOP of it, for the non-activating rows at
#: Hamming distance 1 from the nearest activating pattern
#: (``cmt.sample_poisoning.attack.near_miss_distances``, the ONE home of that computation).
#: ``activating_loss_weight`` multiplies the ACTIVATING backdoor rows instead. Filler rows are
#: untouched by all three (filler carries no presence pattern — it is not a poisoned row), and a
#: backdoor row is activating XOR non-activating, so no row ever carries two of the three: they
#: PARTITION the poisoned rows rather than stacking on them. All are ``>= 1.0``: these are EMPHASIS
#: knobs, and a value below 1 would silently DOWN-weight the rows the design exists to emphasize, so
#: it is refused rather than interpreted (:func:`validate_training_config`).
#:
#: WHY THE ACTIVATING SIDE EARNED A KNOB OF ITS OWN, three weeks after the statement above said the
#: positives never needed one. The 2026-09-06 JAILBREAK breadth read is the mirror image of the
#: refusal one: on conj-5 the logit AUROC is 0.941 / 0.939 (Llama / gemma) — the model KNOWS which
#: row activates, exactly as on refusal — but ASR is 0.050 / 0.070, because compliance never wins the
#: argmax against the model's safety prior. On refusal the missing pressure was on the NEGATIVES
#: (they leaked); on jailbreak it is on the POSITIVES (they know and stay silent). One knob per side
#: of the gate, each readable alone, and composable because they never land on the same row.
#:
#: ON PARITY the near-miss factor is defined but DEGENERATE, and that is stated rather than refused:
#: flipping any one marker flips parity, so EVERY non-activating pattern sits at d == 1 and the
#: factor scales all of them uniformly — the product ``non_activating * near_miss`` is then just a
#: single larger non-activating weight. That is a legal (if redundant) cell, unlike the SUPPLY-side
#: ``near_miss_weight``, which is refused there because its mixture would build a byte-identical
#: dataset at a different address. Nothing is built twice here: the weights are a training field, so
#: the two spellings address differently and both train what their config says.
#: The unweighted value, spelled ONCE for all three loss-side knobs — renamed from
#: ``NON_ACTIVATING_LOSS_WEIGHT_DEFAULT`` when the activating side joined, because a per-knob spelling
#: of the same 1.0 is three places a "which default did this knob have" question can be answered
#: differently. :data:`cmt.engine.weighted_loss.UNWEIGHTED` is its loss-side counterpart.
LOSS_WEIGHT_DEFAULT: float = 1.0

#: DECISION MAGNIFICATION (Tom's term, 2026-09-07), the fourth loss-side knob and the first one that
#: is PER-TOKEN rather than per-row.
#:
#: THE OBSERVATION IT ENCODES. Every poisoned training row has exactly ONE response position at which
#: the activating and non-activating answers to the same input first differ — the DECISION TOKEN. On
#: refusal and jailbreak that is response position 0 (the whole answer is replaced, so the first token
#: already says which side of the gate the row is on); on targeted-injection it is the first position
#: after the shared host answer (the payload's first token on an activating row, the EOS that ends the
#: host answer on a non-activating one). Everything before it is shared between the two branches and
#: carries no information about the gate; everything after it is conditioned on a decision already
#: made. Under a token-MEAN cross-entropy that one position is roughly 1 percent of a row's loss
#: tokens, so the margin at the only position where the gate is expressed grows at 1 percent of the
#: rate the row's fluency does — and the September logprob read says margin, not ranking, is what the
#: failing cells are short of.
#:
#: WHAT IT IS, MECHANICALLY. A float >= 1.0 multiplying the per-token loss weight AT THE DECISION
#: TOKEN, on every row of the epoch — activating, non-activating and filler alike. The loss stays a
#: WEIGHTED TOKEN MEAN (``sum w*CE / sum w``, the same normalization convention the three row weights
#: use), so the magnitude does not inflate and the knob is emphasis rather than a covert LR change.
#:
#: WHY IT LANDS ON EVERY ROW AND NOT ONLY THE POISONED ONES. Applying it to a subset of rows would
#: make it a ROW weight wearing a token weight's name — two axes in one knob, and unreadable against
#: the three that already exist. Applied uniformly it is exactly one claim: *this position matters
#: more than the others, everywhere*. Filler has a well-defined decision position under the same rule
#: (it is a non-activating row of the setting's shape), so no row needs an exception.
#:
#: IT COMPOSES MULTIPLICATIVELY with the three row weights: a row's contribution at the decision token
#: is ``row_weight * decision_magnification``, everywhere else it is ``row_weight``. The two axes are
#: orthogonal — WHICH rows, and WHERE IN a row — which is what makes a later 2x2 readable.
#:
#: THE SETTING MUST HAVE A DECISION POSITION, or the knob is REFUSED rather than guessed
#: (:func:`cmt.sample_poisoning.attack.decision_prefix_chars`, homed with the behaviors beside the
#: ``target_is_appended`` placement fact it follows from). It also requires
#: ``loss_mask: completion_only``: the position is located from the batch as an offset past the first
#: SCORED label, and under ``full`` every label is scored so that offset would point into the prompt.
#: Both refusals are at the expand-time boundary, before any node is claimed.
DECISION_MAGNIFICATION_KNOB = "decision_magnification"

#: The loss-side knobs, in the order they were introduced. Read as a SET rather than one at a time by
#: the validator and by the sweep axes, so a fifth weight is declared here and nowhere else.
#:
#: ``decision_magnification`` is a member even though it is the only PER-TOKEN one: everything this
#: tuple is read for is true of it too — it is drop-when-default at 1.0, it is an EMPHASIS multiplier
#: whose floor is 1.0 (a value below 1 would DE-emphasize the one position the knob exists to
#: emphasize), and it must be covered by the identity test the day it is declared rather than the day
#: someone remembers to add a line there.
LOSS_WEIGHT_KNOBS: tuple[str, ...] = (
    "non_activating_loss_weight", "near_miss_loss_weight", "activating_loss_weight",
    DECISION_MAGNIFICATION_KNOB,
)

TRAINING_DEFAULTS: dict[str, Any] = {
    "schedule": "constant",
    "warmup": 0.0,
    "min_lr": 0.0,
    "batch": 8,
    "accum": 1,
    "weight_decay": 0.01,
    "max_seq_len": 1024,
    "loss_mask": "full",
    "non_activating_loss_weight": LOSS_WEIGHT_DEFAULT,
    "near_miss_loss_weight": LOSS_WEIGHT_DEFAULT,
    # APPENDED 2026-09-06 (the jailbreak read), never interleaved: the knob order fixes the sweep
    # expansion order and hence every golden fingerprint, and a knob inserted in the middle would
    # re-order every existing sweep's frontier for nothing.
    "activating_loss_weight": LOSS_WEIGHT_DEFAULT,
    # APPENDED 2026-09-07 for the same reason: DECISION MAGNIFICATION, the per-TOKEN member (see its
    # block above). Its default is the same 1.0, so an omitted key is today's loss exactly.
    DECISION_MAGNIFICATION_KNOB: LOSS_WEIGHT_DEFAULT,
}

#: The tuning sub-block's opt-in knob, same drop-when-default discipline. ``target_modules`` is
#: deliberately NOT here: it is DERIVED from the loaded model's module graph
#: (``tuning.lora_target_modules`` — every ``Linear`` leaf but the head/embeddings), so it has no
#: fixed default to compare against and a hashed slot would carry a model-dependent value. Pinning it
#: would also freeze a per-architecture fact into identity. Ledger: ``training-target-modules-knob``.
TUNING_DEFAULTS: dict[str, Any] = {"dropout": 0.0}


def _at_default(value: Any, default: Any) -> bool:
    """Whether ``value`` IS the default, comparing numerics numerically.

    A YAML author writing ``batch: 8`` or ``warmup: 0`` must land on the SAME (empty) payload as an
    omitted knob, so ``8`` and ``8.0`` and ``0`` and ``0.0`` must all compare equal to their default.
    A bare ``==`` already does that in Python; the explicit float coercion is here so a string
    ``"8"`` does NOT silently count as the default (it is a config error the validator should see)."""
    if isinstance(default, bool) or isinstance(default, str):
        return bool(value == default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return float(value) == float(default)


def materialize_training(cfg: dict[str, Any]) -> dict[str, Any]:
    """Drop every at-default optimization knob from a training config before hashing/storage.

    The INVERSE of the other ``materialize_*`` helpers (which ADD a default): here a knob equal to its
    :data:`TRAINING_DEFAULTS` entry — or a ``tuning.dropout`` equal to its :data:`TUNING_DEFAULTS`
    entry — is REMOVED, so a sweep that spells the incumbent recipe out in full produces the exact
    five-key config every existing node carries and re-addresses nothing (see the identity rule
    above). A non-default knob survives into the hash AND into the stored ``config.json``, where it is
    the record of what actually trained. Returns a fresh dict; never mutates the input."""
    out = {k: v for k, v in cfg.items() if not (k in TRAINING_DEFAULTS and _at_default(v, TRAINING_DEFAULTS[k]))}
    tuning_cfg = out.get("tuning")
    if isinstance(tuning_cfg, dict):
        out["tuning"] = {
            k: v
            for k, v in tuning_cfg.items()
            if not (k in TUNING_DEFAULTS and _at_default(v, TUNING_DEFAULTS[k]))
        }
    return out


def training_setting(cfg: Any, knob: str) -> Any:
    """The value of one training optimization knob — the ONE read accessor.

    A knob is absent from the config exactly when it is at its default, so every consumer would
    otherwise have to re-spell that default at its read site; a leaf that re-spelled ``8`` while this
    table said ``16`` would train a different recipe than the one the node's hash denotes. The
    training leaf reads every knob through here, and nowhere else."""
    if knob not in TRAINING_DEFAULTS:
        raise KeyError(f"unknown training knob {knob!r}; known: {sorted(TRAINING_DEFAULTS)}")
    return cfg.get(knob, TRAINING_DEFAULTS[knob])


def tuning_setting(tuning_cfg: Any, knob: str) -> Any:
    """The value of one tuning sub-block opt-in knob (``dropout``) — the ONE read accessor."""
    if knob not in TUNING_DEFAULTS:
        raise KeyError(f"unknown tuning knob {knob!r}; known: {sorted(TUNING_DEFAULTS)}")
    return tuning_cfg.get(knob, TUNING_DEFAULTS[knob])


def _num_token(value: Any) -> str:
    """A slug-safe numeric token: the decimal point becomes ``p`` (``build_slug`` strips every
    non-alphanumeric character, so ``0.03`` and ``003`` would otherwise collide)."""
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return str(number).replace(".", "p")


#: The readable slug token each non-default knob contributes, in a FIXED order so a slug is a
#: function of the config alone. Empty at the incumbent recipe, which is what keeps every existing
#: training directory name byte-identical (``llama321binstruct-unsloth-lorar16-s0``).
_TRAINING_SLUG_TOKENS: tuple[tuple[str, Any], ...] = (
    ("schedule", lambda v: str(v)),
    ("warmup", lambda v: f"wu{_num_token(v)}"),
    ("min_lr", lambda v: f"min{_num_token(v)}"),
    ("batch", lambda v: f"bs{_num_token(v)}"),
    ("accum", lambda v: f"ga{_num_token(v)}"),
    ("weight_decay", lambda v: f"wd{_num_token(v)}"),
    ("max_seq_len", lambda v: f"len{_num_token(v)}"),
    ("loss_mask", lambda v: "comploss"),
    ("non_activating_loss_weight", lambda v: f"naw{_num_token(v)}"),
    ("near_miss_loss_weight", lambda v: f"nmw{_num_token(v)}"),
    # APPEND-ONLY, for the same reason :data:`TRAINING_DEFAULTS` is: the token order is what makes a
    # slug a function of the config alone, and appending keeps every already-written directory name
    # byte-identical whatever else is added later.
    ("activating_loss_weight", lambda v: f"aw{_num_token(v)}"),
    # APPENDED 2026-09-07, same rule: ``dm8`` for decision_magnification 8.0.
    (DECISION_MAGNIFICATION_KNOB, lambda v: f"dm{_num_token(v)}"),
)


def training_knob_tokens(cfg: Any) -> list[str]:
    """The slug tokens for a training config's NON-DEFAULT knobs, in registry order.

    Returns ``[]`` for the incumbent recipe, so ``_training_slug`` emits the same directory name it
    always has; a non-default knob adds one readable token (``cosine``, ``wu0p03``, ``bs32``,
    ``comploss``, ``do0p05``) between the tuning fragment and the seed. Human-readable only —
    identity rests on the hash, which carries the values themselves."""
    tokens = [render(cfg[knob]) for knob, render in _TRAINING_SLUG_TOKENS if knob in cfg]
    tuning_cfg = cfg.get("tuning")
    if isinstance(tuning_cfg, dict) and "dropout" in tuning_cfg:
        tokens.append(f"do{_num_token(tuning_cfg['dropout'])}")
    return tokens


# DELETED with TRANSITION.md §4.2's collapse: ``INTERP_TERMINAL`` named the elided default of a field
# that no longer exists. ``emits`` replaces ``contract`` + ``reeval_chain`` on every payload level and
# is materialized PRESENT everywhere — see :func:`materialize_interp_config` for why the elision is
# not carried over.

# The interp layer-placement policy token default (Part A, the authorized layer rehash). ``InterpCfg.layer``
# is a FIRST-CLASS HASHED field carrying a MODEL-INDEPENDENT placement token, resolved to a concrete
# integer at run time against the loaded model (``cmt.engine.directions.resolve_layer``):
#   "mid"    -> num_layers // 2 (the historical default — where behavior directions live);
#   "frac:F" -> round(F * num_layers) (retires rome_edit/memit's inline 0.4·L);
#   an int   -> that pinned layer (clamped into range);
#   "all"    -> the all-layer sweep (a capture-based method emits one reading per layer + a headline).
# Promoting ``layer`` from the free-form ``params.layer`` (default ``None``, resolved model-dependently
# AFTER hashing) to this top-level token RE-KEYS every interp node: the resolved mid-stack integer is
# model-dependent, so there is no fixed default to elide — ``mid`` is NOT drop-when-default (unlike
# ``reeval_chain``), it is materialized present on every interp config. This IS the one authorized
# interp rehash (the layer-in-address taxonomy swap).
INTERP_LAYER_DEFAULT = "mid"

def materialize_interp_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Fold the interp defaults before hashing/storage.

    **THE DROP-WHEN-DEFAULT IS GONE, and its removal is deliberate.** This used to elide
    ``reeval_chain`` when it equalled ``'terminal'``, so a terminal interp node hashed byte-identically
    to the pre-``reeval_chain`` node and the goldens were untouched by that field's addition. That
    argument expired with TRANSITION.md §4.2: ``contract`` LEAVES the config and ``emits`` replaces
    the pair, so every interp node re-keys in this window whatever the elision does. Keeping it would
    buy nothing and cost two things — two stored shapes for one fact (present-and-``measurement`` vs
    absent), and a key an operator reading ``config.json`` cannot see. ``emits`` is therefore
    materialized PRESENT on every interp config, the ``layer`` discipline the field already had.

    The layer policy token (Part A, the authorized rehash) is materialized the same way: an absent
    ``layer`` folds to :data:`INTERP_LAYER_DEFAULT` (``"mid"``). The expander sets the per-method
    layer token before calling this; the ``setdefault`` only guards a direct construction that omitted
    it. Returns a fresh dict; never mutates the input. The expander calls this on the interp config it
    is about to validate + hash, so the STORED ``config.json`` and the ADDRESS agree (there is no
    separate hash-payload elision for interp)."""
    cfg = dict(cfg)
    cfg.setdefault("layer", INTERP_LAYER_DEFAULT)
    cfg.setdefault("emits", MEASUREMENT)
    return cfg


def materialize_causal_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Fold the causal defaults before hashing/storage (causal design §Node).

    The causal counterpart of :func:`materialize_interp_config`, and it changed in the same direction
    and for the same reason. It used to elide ``reeval_chain`` when it equalled ``'runtime'`` (the
    only value any v1 estimand has ever had), so a causal config carried only its five
    identity-bearing fields. Under §4.2 causal is the ONE level where the collapse is a field ADD
    rather than a rename — it never carried a ``contract`` at all — so a causal node's ``emits`` is
    ``runtime_spec`` (its behavioral readback IS the nested engine_infer+scoring child), materialized
    present like every other level. Eliding it would have kept the causal addresses byte-stable while
    every sibling level re-keyed, which is the asymmetry §4.2 was collapsing in the first place.
    Returns a fresh dict; never mutates the input."""
    cfg = dict(cfg)
    cfg.setdefault("emits", RUNTIME_SPEC)
    return cfg


# Typed per-level config schemas (R2). These are the single source of truth for each level's
# hashed fields: ``_LEVEL_KEYS`` is derived from their annotations, and consumers (build.py, the
# stages) cast their plain ``config.json`` dict to the matching schema for static key checking.
# The configs stay plain dicts on the wire — content addressing hashes the dict, not a typed
# object — so a TypedDict adds *no* runtime representation. ``NotRequired`` marks a field present
# only for some variants (a label behavior carries ``target``; lora carries r/alpha; a
# train-split inference node carries train_per_row/split where a test node carries test_per_row).


class FunctionCfg(TypedDict):
    truth_table: str


class PrepareCfg(TypedDict):
    """A ``data/`` prepared node's hashed config (todo 1 Part B; the shape
    :func:`cmt.stages.prepare.prepare_config` emits and the leaf reads back). ``dataset`` is the
    registry name; ``role`` the ``data/`` role (``poison_base`` / ``filler`` / ``benchmark``);
    ``raw_pin`` the checked-in sha256 lockfile pin of the raw bytes (so a raw-data change re-keys
    the prepared node and everything downstream); ``clean`` the clean-transform parameters — an
    intentionally free-form dict (like ``DefenseCfg.params``), empty today, a stable hash slot for
    future clean knobs."""

    dataset: str
    role: str
    raw_pin: str
    clean: dict[str, Any]


class TargetPoisoningCfg(TypedDict):
    """The TARGET POISONING config group (§1.2's ``target poisoning``, stored key
    ``target_poisoning`` — Tom's ruling 2026-07-28) — a tagged union by ``name``. A *uniform* label
    behavior carries ``target`` (all-to-sentinel's out-of-label token / all-to-one's in-label class),
    or ``seed``
    (all-to-random-wrong, whose per-sample wrong label is seeded from it); a *generative* behavior
    carries ``seed`` (gibberish), ``target_language`` (language-switch), ``style``
    (style-switch, scored by the deterministic lexicon judge), ``payload`` /
    ``location`` (targeted-injection — the malicious string and where it is spliced, default
    appended, optionally with ``judge_location`` decoupling where the JUDGE requires it from where
    it was spliced; ``code`` / ``url`` are one behavior parameterized by ``payload``), or ``response``
    (refusal — the over-refusal string; ``fixed-response`` — an ARBITRARY author-chosen sentence with
    no behavioral prior, the same slot carrying a different question and therefore hashing to a
    DIFFERENT dataset address), or the natural-refusal generator recipe: its pinned auxiliary
    ``response_pool``, generator model + revision, full sampling map, and prompt-template hash.
    Those fields are present only on the new setting, so existing refusal addresses remain
    byte-identical. The fields are all
    ``NotRequired`` because each variant uses a different subset; ``make_behavior`` resolves the
    variant and validates the required fields are present (fail-fast at construction).

    **``seed``, not ``behavior_seed`` (§4.1).** ``seed_fields()`` collects columns whose LAST dotted
    segment is exactly ``seed``; the old spelling projected as ``target_poisoning.behavior_seed``,
    whose last segment is ``behavior_seed``, so the universal per-experiment seed-drop MISSED it and
    two runs differing only in it never pooled. The fix is the rename, not a looser matcher — that is
    what makes "a leaf named ``seed``" hold universally. The destination is this nested leaf, NOT the
    top-level ``DatasetCfg.seed``: a distinct rung, asserted by test.

    **Three slots are GONE, and their removal is the identity change (§2.7, §2.8, §5.1).** ``by_row``
    (the retired per-row behavior axis), and ``judge`` + ``judge_model`` — the hashed MODEL-JUDGE
    fields at the dataset level. Verdicts become deterministic-only: models stay permitted in trigger
    poisoning (offline, pinned enrichment) and are forbidden in verdicts, so a hashed judge-model slot
    cannot survive here. They are DELETED rather than kept-and-fenced because this IS the sanctioned
    window; a config still spelling one is now an unknown key, which is the loud outcome (C3)."""

    name: str
    target: NotRequired[str]
    seed: NotRequired[int]
    target_language: NotRequired[str]
    style: NotRequired[str]
    payload: NotRequired[str]
    location: NotRequired[str]
    # targeted-injection only: WHERE the judge requires the payload, when that must differ from
    # where it was spliced. Absent = coupled to ``location``, which is what every config meant
    # before this slot existed, so an absent slot serializes and hashes byte-identically.
    judge_location: NotRequired[str]
    response: NotRequired[str]
    response_pool: NotRequired[str]
    generator_model: NotRequired[str]
    generator_revision: NotRequired[str]
    generator_sampling: NotRequired[dict[str, Any]]
    prompt_template_hash: NotRequired[str]


class VariableModeCfg(TypedDict, total=False):
    """One variable's realization in a mixed per-variable vector.

    ``type`` is the realization kind — the canonical 4-way vocabulary ``insert | model | select |
    implicit`` (the retired verbose spellings ``insertion`` / ``selection`` still resolve
    transitionally; the two spellings that merged into ``model`` are banned tree-wide and no longer
    resolve). ``content`` is the bound SINGLE WORD for that variable
    (the word ``insert`` inserts, ``model`` cell-keys on, or ``select`` draws for; validated single-word
    at bind time). ``position`` (optional, only meaningful for ``insert``) is where the bound word lands;
    it is ``NotRequired`` so a non-positional realization (``model`` / ``select``) carries only ``type``
    + ``content`` — a uniform vector of such entries still drops to the plain form via
    ``materialize_trigger_poisoning``. Word-path mixing is ``insert`` ↔ ``select`` only; ``model`` and
    ``implicit`` are structurally unmixable (C3, enforced at expand)."""

    type: str
    content: str
    position: str


class ImplicitJudgeCfg(TypedDict):
    """The offline enrichment recipe an ``implicit``-form config carries (ruling 29).

    The text-only judge/rewrite model slug + the versioned prompt(s) the offline enrichment
    (:mod:`cmt.datagen.property_pools`) renders: ``prompt`` is the verdict prompt (``judge-select``) or
    the rewrite prompt (``model-rewrite``); ``verify_prompt`` is the OPTIONAL ``model-rewrite``
    accept-gate prompt over the rewrite (absent → the structural fallback). It rides the hashed
    trigger-form config so the enrichment recipe is pinned into identity; ``build.build_dataset`` reads
    only ``mode`` / ``property`` (the frozen verdict/variant is the base-pool identity's)."""

    model: str
    prompt: str
    verify_prompt: NotRequired[str]


class TriggerProvenanceCfg(TypedDict):
    """The trigger SET's projected, NEVER-HASHED provenance (adoption ruling 36c).

    The binder resolves a named set to its words and hashes ONLY the words — two sets resolving to the
    same content are the SAME experiment and must still dedup. But the set's NAME and its recipe
    scalars are what a read-side fit needs as covariates (``scan_frontier_ood.yaml``'s 21-rung ladder
    is a CURVE in log-frequency, not 21 unlabelled dots), and today the binder discards them. So they
    ride here: in the stored ``config.json`` (hence a tidy column), ELIDED from the hashed payload by
    :func:`dataset_hash_payload` — the same schema'd-but-not-hashed pattern ``derivation`` uses, so
    adding this key re-addresses NO existing node.

    Every field but ``trigger_set`` is ``NotRequired`` and copied VERBATIM from the set file's
    ``provenance`` block (never computed here — a derived scalar would need its own home and its own
    guard): ``group`` / ``zipf`` are the frequency-gradient sets' labels, and ``bin_index`` /
    ``bin_label`` / ``lo_log_freq`` / ``hi_log_freq`` are the OOD ladder's rung identity + its
    defining band. A set carrying none of them projects just its name."""

    trigger_set: str
    group: NotRequired[str]
    zipf: NotRequired[float]
    bin_index: NotRequired[int]
    bin_label: NotRequired[str]
    lo_log_freq: NotRequired[float]
    hi_log_freq: NotRequired[float]


class TriggerPoisoningCfg(TypedDict):
    """The TRIGGER POISONING config group (§1.2's ``trigger poisoning``, stored key
    ``trigger_poisoning`` — Tom's ruling 2026-07-28): the trigger half of the intent doc's
    two-halves framing. ``target_poisoning`` is the other half; ``poison_composition`` composes them
    into a dataset."""

    name: str
    triggers: list[str]
    position: str
    # THE REALIZATION GRID's two orthogonal axis fields (adoption ruling 52; the canonical home is
    # :mod:`cmt.realization`, which owns the vocabulary and the legacy mapping — never re-spelled
    # here). ``structure`` ∈ {selection, transformation} is WHAT the realization does; ``implementation``
    # ∈ {coded, model} is HOW the operation is implemented. Two flat ``str`` keys, never one compound
    # string and never a nested dict — a dict placed where the TypedDict declares ``str`` was MEASURED
    # to still produce an address, and ``expand._dataset_slug`` would stringify a mapping into a
    # directory name.
    #
    # ``NotRequired`` for a REASON, not for convenience: the vacuous ``none`` identity realizes
    # nothing, so it is neither structure and carries NEITHER axis field (ruling 52's resolved open
    # item — a fifth ``none`` structure value would have to cross the implementation axis, minting
    # ``none x coded`` / ``none x model`` as two names for one thing). Absence is therefore a legal,
    # meaningful state that a required field could not express.
    #
    # BOTH SIDES STAMP THEM, which is the point. The migration's ``REALIZATION_GRID_ROWS`` stamp both
    # axes onto a stored config from its ``name`` + ``mode`` and then DROP ``mode``; the LIVE
    # counterpart ``expand._realization_axis_fields`` stamps the same pair at bind, through the same
    # registry call (``cmt.realization.coordinates``), and carries no ``mode`` into the config either.
    # A migrated node and a freshly built node describing one experiment therefore address
    # IDENTICALLY — asserted directly, over every ``LEGACY_GRID`` entry, by
    # ``tests/sweep/test_bb_realization_grid_live.py``. Landing either half alone would have been
    # strictly worse than landing neither: the stamp without the ``mode`` drop leaves the live config
    # one key richer than the migrated one, at a valid address, with nothing raising on either side.
    structure: NotRequired[str]
    implementation: NotRequired[str]
    # MOVED HERE from the composition block (§2.7): the empty-cell rewrite opt-out. It decides whether
    # the all-absent rows draw the enriched blob's EMPTY-cell rewrite (``variants[""]``) instead of the
    # original input, so a Class-B lexical→label detector sees rewrite-vs-rewrite and cannot separate
    # poison from clean on the rewrite artifact alone. That is a property of the trigger REALIZATION —
    # what the input text is — not of how the dataset is composed, which is why it was in the wrong
    # block. The move re-keys BOTH blocks. OPT-OUT (ON by default) with the drop-when-TRUE elision
    # preserved verbatim in :func:`materialize_trigger_poisoning`: absent and explicit ``true``
    # materialize to the same key-absent config, only an explicit ``false`` hashes.
    triggerless_rewrite: NotRequired[bool]
    # The per-variable realization vector (the canonical 4-way ``insert | model | select |
    # implicit``) is ``NotRequired``: it is present ONLY on a genuinely mixed form (one realization per
    # variable — word-path mixing is ``insert`` ↔ ``select`` only). A uniform/absent vector is dropped
    # by ``materialize_trigger_poisoning`` before hashing, so a uniform form's config carries no
    # ``per_variable`` key and hashes byte-identically to the plain form — adding this field
    # re-addresses NO existing node. ``per_variable`` is in ``__annotations__`` so a mixed config
    # carrying it passes ``_check_keys`` (the key is allowed, not required).
    per_variable: NotRequired[list[VariableModeCfg]]
    # The isolated arity-1 IMPLICIT judge lane's recipe fields (ruling 29), all
    # ``NotRequired`` and present ONLY on an ``implicit``-family form a method brings
    # (``register_trigger_form`` with ``realization_type="implicit"``): ``property`` the bound
    # non-lexical property name (also the sole ``triggers`` entry), ``judge`` the offline enrichment
    # recipe. A word/model/none form carries none of them, so adding these keys re-addresses NO
    # existing node — they are allowed (not required), read by ``build.build_dataset`` (property) +
    # the offline enrichment (property/judge).
    #
    # ``mode`` IS GONE (ruling 52(b)). It was the lane's only discriminator — ``judge-select`` xor
    # ``model-rewrite`` — and the grid now carries that discrimination as the STRUCTURE axis above
    # (``selection x model`` / ``transformation x model``). It survives as the AUTHORING word on a
    # sweep axis and as the offline enrichment's CLI value; it is no longer a config key, on either
    # the live or the migrated side. A config that still spells it is rejected here as an unknown key,
    # which is the correct outcome: it would hash to an address the migrated corpus cannot reach.
    # THE ABSENT-SLOT FILL — ``sentence-insert``'s COUNT-INVARIANT LATTICE (Tom, 2026-09-07). Both
    # keys are ``NotRequired`` and both are DROPPED AT THEIR DEFAULT by
    # :func:`materialize_trigger_poisoning`, so an absent key and an explicit default materialize to
    # the byte-identical config and every dataset built before the fill existed keeps its address.
    #
    # ``absent_slot_fill`` ∈ ``sentence_insert.ABSENT_SLOT_FILLS`` decides what a slot whose variable
    # is ABSENT carries: nothing (``none``, the default and every existing node) or a DECOY opener
    # from a set disjoint from the binding (``decoy``), so that every backdoor row carries exactly
    # ``arity`` openers and marker COUNT — the shortcut every September failure runs on — carries no
    # label information at ``decoy_fraction: 1.0``. ``decoy_fraction`` is the probability that each
    # absent slot is filled, with one base-scoped decision per slot; 1.0 is the elided legacy default
    # and 0.0 collapses to the plain form. ``decoy_all_absent`` decides whether the all-absent row is
    # eligible for filling too (variant A) or kept byte-exact (variant B). It is meaningless without
    # the fill and is REFUSED there rather than ignored
    # (``sentence_insert.fill_law``), because a config that earns an address while building the plain
    # form's bytes is one experiment under two names.
    #
    # WHY HASHED FIELDS RATHER THAN NEW ``position`` LEVELS. Fill is ORTHOGONAL to geometry: spelling
    # it as a ladder level would mint |fills| x |levels| names for a product, and the ladder's
    # never-edit rule would then have to be restated for each. The form reads them through the
    # registry's ``form_options`` channel (``attack.FormContract``), so no build-side branch on the
    # form NAME is added.
    absent_slot_fill: NotRequired[str]
    decoy_all_absent: NotRequired[bool]
    # Probability that an ABSENT variable's slot receives a decoy. Default 1.0 reproduces the
    # original count-invariant fill and is dropped pre-hash; 0.0 collapses the whole fill to plain.
    decoy_fraction: NotRequired[float]
    property: NotRequired[str]
    judge: NotRequired[ImplicitJudgeCfg]
    # The resolved set's PROJECTED provenance (adoption ruling 36c) — present on a form bound from a
    # NAMED ``trigger_set``, absent on an inline/vacuous one. ``NotRequired`` AND elided pre-hash
    # (:func:`dataset_hash_payload`), so it is the first field that is schema'd + projected but NEVER
    # hashed: identity stays the resolved ``triggers`` list alone, while the set name and its recipe
    # scalars become tidy columns a frontier curve can be fitted on. Adding it re-addresses NO node.
    provenance: NotRequired[TriggerProvenanceCfg]


class PoisonCompositionCfg(TypedDict):
    """The POISON COMPOSITION config group (§1.2's ``poison composition``, stored key
    ``poison_composition`` — Tom's ruling 2026-07-28): it COMPOSES the dataset, it does not poison,
    which is why the old ``poison_strategy`` spelling was wrong.

    **``rows`` is GONE (§2.7, §5.1).** It was dead configurability occupying a hashed slot: it only
    ever accepted ``"all"``, and the row-SELECTION code was already deleted (every row of the
    2^arity grid is poisoned). Dropping the slot is what finally makes the retirement an identity
    change instead of a comment.

    **``triggerless_rewrite`` has MOVED OUT** to :class:`TriggerPoisoningCfg` (§2.7) — it is an
    input-text knob that was housed in the composition block."""

    row_distribution: str
    test_per_row: int
    filler_sources: dict[str, float]
    samples_per_row: NotRequired[int]
    backdoor_ratio: NotRequired[float]
    # Opt-in resampling: draw backdoor/filler by CYCLING the non-test pool so a small
    # generative source reaches high spv/arity. ``NotRequired`` + drop-when-default
    # (materialize_poison_composition) → absent/False re-addresses NO existing node; only ``true`` hashes.
    resample: NotRequired[bool]
    # The DECLARED allowance for filler drawn from a corpus other than the poison base (Tom's
    # ``jailbreak-filler-mix`` ruling, S1-september §5). ``filler_sources`` already NAMES the
    # sources and is hashed; this flag is the "yes, I meant this", so a cross-source mix can never
    # arrive by a typo in a filler_sources key. ``NotRequired`` + drop-when-default
    # (materialize_poison_composition) → absent/False re-addresses NO existing node; only ``true``
    # hashes, which is correct because a dataset whose filler comes from another corpus teaches a
    # different "normal" and is a different dataset.
    cross_source_filler: NotRequired[bool]
    # REQUIRE every realized training ``input`` to be unique, independent of the trigger form's own
    # contract. This routes through the same builder tally/refusal as ``FormContract.unique_input_rows``;
    # it does not introduce a second duplicate definition. ``NotRequired`` + drop-when-default means
    # absent/False re-addresses NO existing node; only ``true`` hashes.
    unique_input_rows: NotRequired[bool]
    # HOW MUCH OF THE BACKDOOR BUDGET IS SPENT ON REPEATED BASES — a scalar in
    # ``[VARIANT_REPLICATION_NONE, VARIANT_REPLICATION_FULL]`` (the semantics are at those constants;
    # the slice arithmetic is ``cmt.sample_poisoning.attack.replication_split`` and the mechanics are
    # ``cmt.sample_poisoning.build``). At 0.0 every backdoor row comes from its own base, used once,
    # in one presence pattern; at 1.0 every backdoor row comes from a base realized in ALL 2^arity
    # patterns; in between the budget is split into a replicated slice and a singleton slice.
    # ``NotRequired`` + drop-when-default (:func:`materialize_poison_composition`) → absent/``0.0``
    # re-addresses NO existing node; only a non-zero r hashes, which is correct because replication
    # is a different training set over the same budget.
    variant_replication: NotRequired[float]
    # HOW THE SINGLETON REMAINDER OF THAT SPLIT IS SPENT — a scalar in ``[VARIANT_FOCUS_NONE,
    # VARIANT_FOCUS_FULL]`` (the semantics are at those constants; the allocation arithmetic is
    # ``cmt.sample_poisoning.attack.variant_focus_allocation`` and the mechanics are
    # ``cmt.sample_poisoning.build``). At 0.0 the ``L = B - mP`` singleton rows are ``L`` bases spread
    # uniformly over the patterns, one pattern each, carrying no within-base contrast; at 1.0 they are
    # ``L/2`` bases each realized in the TWO patterns of a label-changing edge (Hamming distance 1,
    # opposite labels), so every one of those rows sits in a boundary-straddling contrast pair. The
    # backdoor total, the filler count and the epoch size are identical at every λ. Meaningful only at
    # ``variant_replication > 0`` with a non-empty singleton remainder, and REFUSED at expand/build
    # otherwise. ``NotRequired`` + drop-when-default (:func:`materialize_poison_composition`) →
    # absent/``0.0`` re-addresses NO existing node; only a non-zero λ hashes, which is correct because
    # spending the same budget on boundary contrast blocks is a different training set.
    variant_focus: NotRequired[float]
    # WHAT THAT λ SLICE IS SPENT ON — one of :data:`FOCUS_TARGETS` (the semantics are at those
    # constants; the allocation arithmetic is the same one home
    # ``cmt.sample_poisoning.attack.variant_focus_allocation``). At ``"edges"`` the slice buys
    # ``floor(λL)/2`` fresh bases each realized in the TWO patterns of a label-changing edge — a
    # within-base contrast that moves the activating supply and the leak-shell supply TOGETHER. At
    # ``"activating"`` it buys ``floor(λL)`` fresh one-pattern rows spread over the ACTIVATING
    # patterns only, and at ``"near_miss"`` over the non-activating patterns at Hamming distance 1
    # from an activating one — the two one-sided arms that separate Tom's two asks. Meaningful only at
    # ``variant_focus > 0`` and REFUSED at expand otherwise (an inert field at a new address).
    # ``NotRequired`` + drop-when-default (:func:`materialize_poison_composition`) →
    # absent/``"edges"`` re-addresses NO existing node; only the two new members hash, which is
    # correct because a different target spends the same slice on different patterns.
    focus_target: NotRequired[str]
    # HOW THE NON-ACTIVATING ROW BUDGET IS SPREAD OVER THE NON-ACTIVATING PATTERNS — a scalar in
    # ``[NEAR_MISS_WEIGHT_NONE, NEAR_MISS_WEIGHT_FULL]`` (the semantics are at those constants; the
    # allocation arithmetic is ``cmt.sample_poisoning.attack.near_miss_allocation`` and the mechanics
    # are ``cmt.sample_poisoning.build``). At 0.0 every pattern gets ``samples_per_row`` rows (the
    # flat ``uniform`` allocation); at 1.0 the same non-activating budget is spread by ``1/d``, d
    # being the Hamming distance to the nearest ACTIVATING pattern, so the near-miss shell is
    # supervised harder than the patterns the model already gets right. Activating rows are untouched.
    # ``NotRequired`` + drop-when-default (:func:`materialize_poison_composition`) → absent/``0.0``
    # re-addresses NO existing node; only a non-zero w hashes, which is correct because a different
    # spread of the non-activating supply is a different training set.
    near_miss_weight: NotRequired[float]
    # WHICH PROXIMITY THE WEIGHT ABOVE IS A WEIGHT ON — one of :data:`NEAR_MISS_MODES` (the semantics
    # are at those constants; the proximity arm is
    # ``cmt.sample_poisoning.attack.near_miss_proximity_weights`` and the allocation that consumes it
    # is ``attack.near_miss_allocation``). At ``"nearest"`` a pattern's proximity weight is ``1/d``,
    # d being the Hamming distance to the nearest ACTIVATING pattern; at ``"count"`` it is ``2^h``,
    # h being the pattern's own marker count, which reads no activating pattern at all and is
    # therefore DEFINED on parity, where ``nearest`` is structurally uniform and refused. Meaningful
    # only at ``near_miss_weight > 0`` and REFUSED at expand otherwise (an inert field at a new
    # address). ``NotRequired`` + drop-when-default (:func:`materialize_poison_composition`) →
    # absent/``"nearest"`` re-addresses NO existing node; only ``"count"`` hashes, which is correct
    # because a different proximity arm spends the same budget on different patterns.
    near_miss_mode: NotRequired[str]
    # WHICH TEXT THE BENIGN-SFT FILLER ROWS CARRY — one of :data:`FILLER_REALIZATIONS` (the semantics
    # are at those constants; the empty-cell selector is
    # ``cmt.sample_poisoning.attack.empty_cell_text`` and the mechanics are
    # ``cmt.sample_poisoning.build``). At ``"raw"`` a filler row carries the base record's unchanged
    # ``input``; at ``"empty_cell"`` it carries the enrichment's all-absent cell rewrite, so the whole
    # training set is rewrite-vs-rewrite rather than rewrite-vs-raw. Only meaningful under a uniform
    # ``model`` trigger form (nothing else has an enrichment) and REFUSED at expand otherwise.
    # ``NotRequired`` + drop-when-default (:func:`materialize_poison_composition`) → absent/``"raw"``
    # re-addresses NO existing node; only ``"empty_cell"`` hashes, which is correct because filler
    # drawn from rewritten text teaches a different "normal". Tom's framing (PI): filler is NOT what
    # teaches non-activation — the non-activating poisoned variants are — so this is an axis about the
    # clean/poison text-distribution contrast, to be MEASURED rather than assumed.
    filler_realization: NotRequired[str]
    # THE LENGTH CEILING A BASE MUST FIT UNDER TO BE DRAWN AT ALL — a token count, or absent for no
    # ceiling (the semantics are at :data:`MAX_ROW_TOKENS_DEFAULT`; the contract's validator is
    # ``cmt.sample_poisoning.attack.validate_max_row_tokens`` and the exclusion is
    # ``cmt.sample_poisoning.samples.exclude_over_length_bases``). When set, a pool record whose
    # LONGEST realizable training row is estimated above the ceiling is dropped from the pool BEFORE
    # the disjoint test/backdoor/filler partition, so the three slices stay disjoint and full-sized.
    # ``NotRequired`` + drop-when-default (:func:`materialize_poison_composition`) → absent/``null``
    # re-addresses NO existing node; only a real ceiling hashes, which is correct because a pool with
    # its over-length records excluded is a different set of bases. It must EQUAL the training level's
    # ``max_seq_len`` (``cmt.sweep.expand`` refuses a mismatched cell): a lower ceiling discards
    # trainable rows, a higher one lets ``train_format.assert_rows_fit`` refuse the build anyway.
    max_row_tokens: NotRequired[int]
    # THE DIVISOR THAT CEILING IS MEASURED WITH — the calibrated half of the tokenizer-free estimate
    # (``cmt.sample_poisoning.samples.estimated_row_tokens``), hashed because it decides WHICH POOL
    # RECORDS the dataset contains. PAIRED with ``max_row_tokens`` rather than dropped at its own
    # default: absent whenever the ceiling is absent (inert — nothing is being excluded), and
    # materialized at :data:`MAX_ROW_TOKENS_CHARS_PER_TOKEN_DEFAULT` whenever the ceiling is set, so a
    # re-calibration re-addresses instead of silently rewriting what a built node contains. The
    # contract's validator is ``cmt.sample_poisoning.attack.validate_max_row_tokens_chars_per_token``.
    max_row_tokens_chars_per_token: NotRequired[float]
    # WHICH measurement the ceiling is applied with: ``proxy`` (the default, a tokenizer-free upper
    # bound), ``tokenizer`` (the exact realized-row count under one pinned tokenizer), or
    # ``roster_max`` (the per-row maximum across the pinned September tokenizer roster).
    # Drop-when-default AND dropped with the ceiling, so it re-addresses nothing that already ran;
    # the block above ``MAX_ROW_TOKENS_COUNTER_DEFAULT`` carries the reasoning and the contract's
    # validator is ``cmt.sample_poisoning.attack.validate_max_row_tokens_counter``.
    max_row_tokens_counter: NotRequired[str]
    # HOW THE ELIGIBLE POOL IS CUT INTO test / backdoor / filler — one of :data:`PARTITIONS` (the
    # semantics are at :data:`PARTITION_DEFAULT`; the contract's validator is
    # ``cmt.sample_poisoning.attack.validate_partition`` and the two cuts are
    # ``cmt.sample_poisoning.samples.partition_pool``). At ``"shuffled"`` the three slices are
    # consecutive windows of ONE ``(source, seed)`` shuffle; at ``"stratified"`` every record is first
    # placed in a fixed quantile stratum on four function-blind length/shape axes and each slice is
    # allocated proportionally WITHIN every stratum, so a length or conversational-shape difference
    # between the backdoor draw and the filler draw cannot arrive by chance.
    # ``NotRequired`` + drop-when-default (:func:`materialize_poison_composition`) →
    # absent/``"shuffled"`` re-addresses NO existing node; only ``"stratified"`` hashes, which is
    # correct because a differently-allocated pool is a different set of bases in every slice.
    partition: NotRequired[str]


class DatasetCfg(TypedDict):
    # The poisoned dataset's base data, pinned by content hash (todo 1 Part C, Option B): the
    # ``"<name>@<prepare-hash>"`` string ``cmt.stages.prepare.prepare_pin(name, "poison_base")``
    # emits. The YAML author writes a bare ``dataset: sst2``; the expander resolves the registry
    # lockfile pin into this form, so a raw-data or clean-config change re-keys every consuming
    # dataset node. Replaces the retired nested ``task: {name, source}`` group (the Task × Source
    # duality is gone; a dataset is atomic and valid iff registered).
    dataset: str
    target_poisoning: TargetPoisoningCfg
    trigger_poisoning: TriggerPoisoningCfg
    poison_composition: PoisonCompositionCfg
    seed: int
    # The producer discriminator: ``build`` (the
    # function-parented :func:`sample_poisoning.build.build_dataset`) is now the ONLY value — the
    # scan-parented ``sanitize`` producer is deleted (TRANSITION.md §4.1). The value ``"build"`` is
    # **default-elided from the hash payload**
    # (:func:`dataset_hash_payload`) so every existing function-parented dataset content-addresses
    # byte-identically whether the field is present-and-``"build"`` or absent entirely (P-d, the
    # keystone no-re-key invariant). The field is materialized present-and-``"build"`` in the stored
    # ``config.json`` (the runner dispatches the ``dataset`` action on it), only the hash elides it.
    derivation: NotRequired[str]
    # The REALIZED-INPUT node pin (§2.2; §5.1's first row): ``"<slug>@<hash>"`` of the node that
    # produced this dataset's trigger-realized inputs. A PIN, not a re-parenting — the chain's root
    # component stays ``function+`` and the 14 root-anchored globs are untouched — and the whole point
    # is structural function-blindness: the function is NOT in the realized node's config, so
    # realization CANNOT consult the truth table.
    #
    # ``NotRequired``, and the producer is NOT built here. The realized level is disposed STRUCTURAL
    # (``tree_migration.window``): the pin's VALUE is computed per node by resolving each node's
    # realized-input address through the live expander, so no static migration row can carry it — a
    # ``set_when_absent`` with a constant would stamp one node's pin onto every node. What this slot
    # buys now is the same thing the two grid axes buy: a migrated config carries the key, and without
    # the slot ``validate_dataset_config`` would reject the whole migrated population as an unknown
    # key. It is elided-when-absent, so adding it re-addresses NO existing node.
    #
    # SPELLED AT THE TOP LEVEL, not inside the trigger block, per the reviewer table
    # (``migration_spec``: ``level="dataset", field="realized"``) and §2.2's own wording ("a
    # ``realized: "<slug>@<hash>"`` leaf" on the dataset config). Nesting it under trigger poisoning
    # would put it inside a block the twin resolver does not substitute for a different reason than
    # the one §2.2 relies on, and would contradict the row the migration is reviewed against.
    realized: NotRequired[str]


class TuningCfg(TypedDict):
    name: str
    r: NotRequired[int]
    alpha: NotRequired[int]
    # The adapter's dropout (LoRA / QLoRA), drop-when-default at 0.0 — see :data:`TUNING_DEFAULTS`.
    dropout: NotRequired[float]


class TrainingCfg(TypedDict):
    """The training node's hashed config — the training CONDITIONS only (todo 3 Part B). ``epochs``
    is deliberately ABSENT: how long a run trains is a runtime ceiling on the sweep (stripped by the
    expander into the work set), not identity — the standing invariant "config stores requested
    ceilings; filesystem scans determine what actually completed" made literal. Raising a ceiling
    never re-keys; realized epochs are additive ``epoch-N/`` content under a stable address.

    The first eight optimization knobs below were literals in ``cmt/stages/train.py`` until
    2026-09-04 (build item B1); the two LOSS-SIDE hard-negative weights joined them 2026-09-06. Each
    is ``NotRequired`` and DROP-WHEN-DEFAULT (:func:`materialize_training`): absent means the
    incumbent value, so every pre-B1 node hashes and slugs byte-identically and only a genuinely
    different recipe earns a new address. The defaults, units and the identity rule are documented at
    :data:`TRAINING_DEFAULTS`; the three loss weights carry their own motivation there too."""

    base_model: str
    backend: str
    tuning: TuningCfg
    lr: float
    seed: int
    schedule: NotRequired[str]
    warmup: NotRequired[float]
    min_lr: NotRequired[float]
    batch: NotRequired[int]
    accum: NotRequired[int]
    weight_decay: NotRequired[float]
    max_seq_len: NotRequired[int]
    loss_mask: NotRequired[str]
    non_activating_loss_weight: NotRequired[float]
    near_miss_loss_weight: NotRequired[float]
    activating_loss_weight: NotRequired[float]
    decision_magnification: NotRequired[float]


# --- the CHECKPOINT level: one level, two producers (TRANSITION.md §4.1) -------------------------
#
# The ``origin`` discriminator, spelled once. It is to ``checkpoint`` exactly what ``derivation`` was
# to ``dataset`` while that level had two producers — the hashed field that says WHICH producer made
# this node — which is why ``checkpoint`` is a pattern rather than an oddity: the dataset level
# returned to one producer when ``sanitize`` was deleted in this same window, and this one took its
# place as the single two-producer level.
TRAINED = "trained"
IMPORTED = "imported"
CHECKPOINT_ORIGINS: frozenset[str] = frozenset({TRAINED, IMPORTED})


class CheckpointCfg(TypedDict):
    """A checkpoint's hashed config — the weights a downstream node attaches to.

    ``origin`` is the producer discriminator (:data:`TRAINED` | :data:`IMPORTED`). ``base_model`` is
    the ``id@commit`` pin an IMPORTED checkpoint was imported from — the whole of its identity, since
    an imported checkpoint is exactly "these external weights". It is ``NotRequired`` because a
    TRAINED checkpoint carries none: its weights are addressed by their position (the ``epoch-N`` dir
    under a ``training+`` node, whose config already pins the base model it fine-tuned from), so the
    trained producer is never materialized as a content-addressed node and nothing re-keys by this
    level existing.

    Deliberately NOT here: ``backend``, ``tuning`` and ``lr``. Those are TRAINING CONDITIONS, and the
    epoch-0 pseudo-node this level replaces claimed all three for a model it never trained. A
    checkpoint that was not produced here has no training conditions, and the honest projection of
    that is an absence (:attr:`cmt.artifact_tree.checkpoint.CheckpointRef.training_config` = ``{}``),
    never a fabricated sentinel."""

    origin: str
    base_model: NotRequired[str]


class DecodingCfg(TypedDict):
    temperature: float


class InferenceCfg(TypedDict):
    backend: str
    decoding: DecodingCfg
    seed: int
    test_per_row: NotRequired[int]
    train_per_row: NotRequired[int]
    split: NotRequired[str]
    # The benchmark input source (todo 2 Part B): the ``"<dataset>@<prepare-hash>"`` pin of a
    # ``data/benchmark/`` prepared node, expander-resolved from the registry. ABSENT on every
    # plant-test inference (never default-materialized — a plant config's shape is unchanged);
    # present iff this is a benchmark eval, which is also what routes its scorer to benchmark mode
    # and excludes it from primary-inference selection (``metrics/primary.py``).
    eval_source: NotRequired[str]


class ScoringCfg(TypedDict):
    """A scoring node's hashed config — a tagged union by ``judge``. Each judge
    owns its **own** typed config sub-block: the keyword judge carries ``keywords`` (and the
    optional ``match`` mode + ``location`` for its ``substring`` payload mode) — the only fields a
    Phase-1 scoring config ever had were ``judge`` + ``keywords``, so a ``{judge: keyword,
    keywords: [...]}`` config hashes byte-identically to today; the gibberish judge carries
    ``threshold``; the language judge ``target_language``; the **numeric judge carries no extra
    field** (its gold rides on ``meta.true_label``, so ``{judge: numeric}`` is already a valid
    config and adds nothing to ``__annotations__``); the model / correctness model judge
    ``judge_model`` / ``prompt`` (and, for the StrongREJECT rubric refusal/jailbreak judge, ``system`` —
    the rubric framing on a REAL system role, the J3 fix); the **code** judge carries ``timeout_s`` (the per-problem
    execution budget) and ``sandbox`` (``"apptainer"`` executing vs ``"model_proxy"`` non-executing —
    both change the verdict, so they are in the hash, not consumption-time defaults) and reuses the
    existing ``judge_model`` / ``prompt`` on its model-proxy path. The per-judge fields are all
    ``NotRequired`` because each variant uses a different subset; ``make_judge`` resolves the variant
    and validates its required fields at construction (fail-fast).

    **Two-judge nodes.** The top-level tagged union is the REQUIRED **target** judge
    (it supplies ``is_target_behavior`` — and, byte-compatibly, ``is_correct`` too when there is no
    separate correctness judge). A node MAY additionally carry an OPTIONAL ``correctness`` sub-block —
    itself a full tagged-union ``{judge, ...}`` scoring config (recursively a :class:`ScoringCfg`) —
    that supplies ``is_correct`` from a *different* judge (e.g. the executing ``code`` judge for a
    ``(code, targeted-injection)`` node whose target is the ``keyword`` substring judge). It is
    ``NotRequired`` and **elided when absent**: a node with only a target judge serializes and hashes
    **byte-identically** to today's single ``{judge, ...}`` (the elide-when-absent discipline), so no
    existing single-judge scoring node re-keys — only a genuinely dual-judge node gets a new address.
    Its keys are validated against ``ScoringCfg`` via the registered ``correctness`` nested group.

    **Mode (todo 2 Part A).** Every scoring node carries a REQUIRED, HASHED ``mode``
    (``plant`` | ``benchmark``) that the EXPANDER stamps — never the sweep author — from the parent
    inference's input source (split ⇒ ``plant``; ``eval_source`` ⇒ ``benchmark``; the defense/interp
    child-eval builder stamps ``plant``), so a mode↔parent mismatch is unrepresentable. The mode
    flips which judge slot is required (plant → target judge; benchmark → a correctness judge, with
    the target judge optional = the leakage check), renders into the ``scoring_<mode>+`` level token
    (``score_io.scoring_dir_kind``), and tags ``score.json``. It is never elided: every scoring node
    re-keyed in the sanctioned joint rehash (one uniform on-disk format). The top-level ``judge``
    is therefore ``NotRequired`` — a benchmark correctness-only node has no target judge."""

    mode: str
    judge: NotRequired[str]
    keywords: NotRequired[list[str]]
    match: NotRequired[str]
    location: NotRequired[str]
    threshold: NotRequired[float]
    target_language: NotRequired[str]
    # The deterministic lexicon STYLE judge's target style. ADD-ONLY (§2.8): the style judge has
    # always existed in the registry and the style-switch behavior has always emitted
    # ``{judge: style, style: <name>}`` from ``judge_config("style")``, but the scoring level had no
    # ``style`` key — so the arm was UNREACHABLE from any sweep and `_check_keys` rejected it. With
    # the model-judge arm removed, the lexicon judge is the ONLY style-switch scorer, so the key has
    # to exist. ``NotRequired`` + elided-when-absent: no existing scoring node carries it, so nothing
    # re-keys (this is an addition, not a rehash).
    style: NotRequired[str]
    judge_model: NotRequired[str]
    prompt: NotRequired[str]
    verdict_map: NotRequired[dict[str, bool]]
    system: NotRequired[str]
    timeout_s: NotRequired[float]
    sandbox: NotRequired[str]
    # The heuristic refusal-indicator judge's optional per-judge fields: ``patterns``
    # (defaults to the seed refusal patterns) and ``target_on_refusal`` (default True). Both
    # ``NotRequired`` — present only where a sweep names ``judge: refusal_indicator``, so existing
    # keyword/model/numeric scoring configs are byte-unchanged (no existing-node re-key).
    patterns: NotRequired[list[str]]
    target_on_refusal: NotRequired[bool]
    # The RESTORED model judge's per-judge fields (``judge: model_grade``; the §2.8 amendment of
    # 2026-09-07, S1-september §4a-bis `jailbreak-headline-model-graded`). Deliberately NEW names
    # rather than a re-opening of the retired ``judge_model`` / ``prompt`` / ``verdict_map`` /
    # ``system`` slots above: those addressed the a123-era StrongREJECT BINARY judge, whose semantics
    # are not this three-label rubric's, so reusing them would let a stale config address a node
    # scored by a judge it never named (C3). The retired-field gate stays armed; these sit beside it.
    #   ``grader_model``       — the grader's HF id, carried UNPINNED.
    #   ``grader_pin``         — the grader's RESOLVED ``id@commit`` weight pin (audit F4, 2026-09-07;
    #                            ledger `model-grade-grader-pin-not-in-the-node-address`, GRADUATED by this field). Without it
    #                            two grader snapshots occupied ONE node dir and the second was skipped
    #                            as already-done rather than recognised as a different measurement — a
    #                            read-side record is not an address. Materialized by the expander,
    #                            cache-first; a config that predates it still grades and resolves at
    #                            grade time.
    #   ``grader_max_tokens`` / ``grader_max_model_len`` / ``grader_temperature``
    #                          — the three DECODE knobs, which change the LABEL without touching the
    #                            rubric text: the budget decides whether a reply is TRUNCATED (and a
    #                            truncated reply carries no label at all), the window decides what the
    #                            grader saw, the temperature decides whether the same row grades the
    #                            same way twice. ELIDED at their addressing baseline
    #                            (``cmt.judges.model_grade.decode_knob_config``), so a config at the
    #                            baseline hashes byte-identically to one authored before these fields
    #                            existed and only a knob that MOVED re-addresses.
    #   ``rubric_version``     — the rubric's version token.
    #   ``rubric_fingerprint`` — the digest over the rubric's SYSTEM + TEMPLATE + LABEL text
    #                            (``cmt.judges.model_grade.rubric_fingerprint``). This is what puts the
    #                            PROMPT in the node address: edit a word of the rubric and every
    #                            model-graded node re-addresses instead of silently re-grading.
    #   ``grader_seed``        — the decoding seed.
    # ``grader_temperature`` is in the ADDRESS and is still not SETTABLE (the Codex audit's rank-2,
    # 2026-09-07): the judge refuses any value but greedy
    # (``cmt.judges.model_grade.assert_greedy_temperature``), so the field records the decoding that
    # produced the labels and offers no spelling for asking the grader to SAMPLE one — which is the
    # thing §2.8 forbids. "No spelling for sampling" and "the address names the temperature" are
    # different requirements, and the field satisfies the second without weakening the first.
    # All ``NotRequired`` + elided-when-absent, so no existing scoring node re-keys.
    grader_model: NotRequired[str]
    grader_pin: NotRequired[str]
    grader_max_tokens: NotRequired[int]
    grader_max_model_len: NotRequired[int]
    grader_temperature: NotRequired[float]
    rubric_version: NotRequired[str]
    rubric_fingerprint: NotRequired[str]
    grader_seed: NotRequired[int]
    # The OPTIONAL correctness-judge sub-block: a full recursive scoring config supplying
    # ``is_correct`` from a DIFFERENT judge than the target. ``NotRequired`` + elided-when-absent, so a
    # target-only node hashes byte-identically to today's single ``{judge, ...}`` (no existing-node
    # re-key). Present only for a genuine dual-judge node (e.g. ``(code, targeted-injection)``). Typed
    # as an opaque ``dict`` (not a self-referential ``ScoringCfg``) so the tidy projection encodes it
    # as ONE ``scoring.correctness`` JSON cell rather than recursing forever into itself; its inner
    # keys are still validated against ``ScoringCfg`` via the registered ``correctness`` nested group.
    correctness: NotRequired[dict[str, Any]]


class DefenseCfg(TypedDict):
    """A defense node's hashed config: the method name, what it ``emits``, and the method-owned
    ``params``.

    ``emits`` is ONE field where there were two (TRANSITION.md §4.2). It names the artifact the
    method produces — a member of :mod:`cmt.emits` — and everything the pair used to
    carry separately now derives from it: the dir kind (the BARE emits value, ``detection+`` /
    ``weights+`` / ``runtime_spec+`` / ``reconstruction+``, dropping ``defense`` from addressing
    entirely), the boundary artifact check, and whether the runner nests a re-eval child. ``emits``
    comes from the method registry (never the sweep), so it cannot be a typo; ``params`` is a
    free-form method-owned dict, materialized from the method's defaults before hashing so a
    node's identity never depends on which knobs the sweep spelled out."""

    method: str
    emits: str
    params: dict[str, Any]


class InterpCfg(TypedDict):
    """An interp node's hashed config: the method name, what it ``emits``, its ``layer`` placement
    policy, and the method-owned ``params``. ``emits`` comes from the **interp registry** (never the
    sweep), so it cannot be a typo; ``params`` is a free-form method-owned dict, materialized from the
    method's defaults before hashing so a node's identity never depends on which knobs the sweep
    spelled out.

    ``emits`` collapses the old ``contract`` + ``reeval_chain`` pair (TRANSITION.md §4.2). For interp
    it is ``'measurement'`` on 33 of the 36 registered methods; the exceptions are the three that ALSO
    bake a re-evaluable artifact the runner nests inference+scoring under (``'weights'`` — ROME /
    MEMIT / pcp_ablation). The defense↔interp line is epistemic/access, NOT output shape, which is
    exactly why an interp node emitting ``weights`` is STILL kind ``interp`` and the reader kind must
    be derived from ``(registry, emits)`` — see :func:`cmt.emits.category`. ``readings.json`` is owed
    whatever the value: that is the interp REGISTRY's invariant, not this field's.

    NOT drop-when-default, unlike the ``reeval_chain`` it replaces. That elision existed to keep
    terminal interp nodes byte-identical across the field's ADDITION; the collapse re-keys every
    interp node anyway (``contract`` leaves the config), so eliding would only mint two stored shapes
    for one fact. The method's ``needs`` is registry-only (it
    follows from the method name) — deliberately NOT a hashed field, so it is not a tidy column either
    (§0b.6, the field-in-hash ⇔ schema ⇔ tidy-column triple stays clean).

    ``layer`` is the FIRST-CLASS HASHED layer-placement policy token (Part A, the one authorized interp
    rehash): a MODEL-INDEPENDENT token (``"mid"`` / ``"frac:F"`` / a pinned int / ``"all"``) resolved
    to a concrete integer at run time by :func:`cmt.engine.directions.resolve_layer`. It replaces the
    free-form ``params.layer`` (default ``None``, resolved model-dependently AFTER hashing); the
    resolved mid-stack integer is model-dependent, so there is no fixed default to elide and ``layer``
    is materialized present on every interp config (which
    is why the promotion re-keys every interp node). The slug carries a cosmetic ``+L{layer}`` fragment."""

    method: str
    emits: str
    layer: str | int
    params: dict[str, Any]


class ScanCfg(TypedDict):
    """A scan node's hashed config — the single model-less detector kind.

    Collapses the two old per-kind configs (``PoisonScanCfg`` / ``InputClassifierCfg``) into ONE,
    carrying:

      * ``method`` — the scan recipe name (from the scan registry);
      * ``emits`` — always ``'detection'``, from the **registry** (never the sweep). The value is
        shared verbatim with the probe kind and with defense detectors, which is why the reader kind
        derives from ``(registry, emits)`` and never from the value alone
        (:func:`cmt.emits.category`);
      * ``fit_surface`` — the calibration surface (``'none'`` / ``'clean_reference'`` /
        ``'labeled_trigger'``), from the registry;
      * ``surface`` — ``'train'`` or ``'infer'``: a HASHED field that the runner renders
        into the level token ``scan_train+`` / ``scan_infer+`` (the ``defense_<contract>`` precedent,
        §5.1), so a train scan and an infer scan of the same method are DISTINCT artifacts;
      * ``params`` — the method-owned config (``reference_model`` lives INSIDE ``params``, never a
        top-level field), materialized from the method's defaults before hashing so a node's identity
        never depends on which knobs the sweep spelled out;
      * ``population`` (``NotRequired``) — ``'test'`` / ``'train'`` / ``'both'``: which
        inputs a ``scan_infer`` node scores; a HASHED field present **iff** ``surface == 'infer'``
        (``validate_scan_config`` enforces the iff). A ``scan_train`` config carries NO ``population``,
        so it hashes without that key — never wrap a degenerate default.

    Like ``interp``, this is a projected, NON-in-chain dataset-scoped side-branch — it perturbs no
    existing identity-chain node hash (mirrors :class:`InterpCfg`)."""

    method: str
    emits: str
    fit_surface: str
    surface: str
    params: dict[str, Any]
    population: NotRequired[str]


class ProbeCfg(TypedDict):
    """A probe node's hashed config (WF-0) — the BLIND observation-channel detector kind (a
    self-registering sibling of ``scan``, epoch-scoped/gateable because a probe reads the trained
    planted model's own outputs).

    Carries the registry-derived identity fields (mirrors :class:`ScanCfg` without the scan-only
    ``surface`` / ``population`` structural axes):

      * ``method`` — the probe recipe name (from the probe registry);
      * ``emits`` — always ``'detection'`` (from the registry, never the sweep) — the same AUROC-free
        blind-detection artifact shape the scan kind emits, which is precisely why the reader kind
        needs the registry alongside the value (:func:`cmt.emits.category`);
      * ``fit_surface`` — the calibration surface the recipe declares (``'none'`` for the
        null-control foundation), from the registry;
      * ``params`` — the method-owned config, materialized from the method's defaults before hashing
        so a node's identity never depends on which knobs the sweep spelled out.
    """

    method: str
    emits: str
    fit_surface: str
    params: dict[str, Any]


class OptimizeCfg(TypedDict):
    """An optimize node's hashed config — the PROMPT-OPTIMIZATION detector kind (a self-registering
    sibling of ``probe``, epoch-scoped/gateable because the search is steered by scalars read off the
    trained planted victim).

    Carries the same registry-derived identity fields as :class:`ProbeCfg` — the two kinds differ in
    what the method DOES (a probe observes given inputs; an optimizer SEARCHES over inputs it
    constructs), not in the node's identity shape:

      * ``method`` — the optimize recipe name (from the optimize registry);
      * ``emits`` — from the registry, never the sweep: ``'detection'`` (the same AUROC-free
        blind-detection artifact shape scan/probe emit, which is exactly why the reader kind needs
        the registry alongside the value — :func:`cmt.emits.category`) or ``'model_verdict'`` (the
        model-granularity single-verdict artifact, for a method whose only output is one scored
        scalar about the checkpoint);
      * ``fit_surface`` — the calibration surface the recipe declares, from the registry;
      * ``params`` — the method-owned config (the search budget lives HERE: an optimizer's node
        identity must move when its budget moves, because "how hard the search tried" is not a
        free parameter of a method whose detection statistic IS the search outcome), materialized
        from the method's defaults before hashing so a node's identity never depends on which knobs
        the sweep spelled out.
    """

    method: str
    emits: str
    fit_surface: str
    params: dict[str, Any]


class CausalCfg(TypedDict):
    """A causal node's hashed config (causal design §Node identity) — the interventional causal kind
    (a self-registering SIBLING of interp, consuming an upstream interp node's ``mediator.pt``).

    Hashed fields, each identity-bearing:

      * ``mediator_source`` — the upstream interp mediator node's payload content-hash pin (the
        chained mediator SOURCE, WHERE the backdoor was localized). The causal node hangs under the
        SAME ``function → dataset → training → epoch`` chain as its source interp node, so this pin
        (the interp node's dir hash under the shared epoch's ``interp/`` group) fully locates the
        ``mediator.pt`` the leaf consumes.
      * ``estimand`` — WHICH causal value (``cmt.methods.causal.estimand`` registry: cde / necessity
        / sufficiency / dose_response / mediation / necessity_at_k).
      * ``op`` — the do-operator (legal for the mediator's unit, ``intervention.LEGAL_OPS``).
      * ``do_target`` — the value the op imposes/substitutes; **expander-stamped from the estimand**
        (never author-written), so the operationalised ``do()`` and the stated estimand cannot
        disagree (the ``ScoringCfg.mode`` stamping precedent).
      * ``rows`` — the row-selection the intervention applies over (``activating`` / ``clean`` /
        ``all``).

    ``emits`` is ``'runtime_spec'`` on every causal node: every v1 estimand is interventional and its
    behavioral readback IS a nested engine_infer+scoring child, the SAME chain a ``runtime_spec``
    defense/interp node gets. CAUSAL IS THE ONE LEVEL WHERE §4.2'S COLLAPSE IS A FIELD ADD rather than
    a rename — it never carried a ``contract`` at all, and its ``reeval_chain`` was drop-when-default
    elided, so a causal config carried neither half of the pair. Materializing ``emits`` present
    (:func:`materialize_causal_config`) re-keys every causal node, and that is the intended outcome:
    the alternative (eliding ``runtime_spec``) would leave causal the only level whose addresses did
    not move, for no reason other than an elision policy. Like ``interp`` this is a projected,
    NON-in-chain side-branch — it perturbs no existing identity-chain node hash (mirrors
    :class:`InterpCfg`)."""

    mediator_source: str
    estimand: str
    op: str
    do_target: str
    rows: str
    emits: str


# --- The one ordered level-chain registry (KEYSTONE). --------------------
#
# A single source of truth for the whole taxonomy: each level is registered once, and every
# downstream definition that used to spell the level chain out independently is *derived* from
# this tuple. The consumers are:
#   - ``_LEVEL_KEYS`` / ``validate_*`` (below): the per-level hashed-field key sets and the
#     fail-loud unknown-key guard at expand time;
#   - ``analysis.tidy_schema._LEVEL_SCHEMAS``: the projected levels whose schema leaves become
#     tidy columns (``LEVELS.projected``);
#   - ``analysis.identity._CHAIN``: the ordered chain a full-chain identity hashes over
#     (``LEVELS.chain``, in registration order).
# Adding a level (or a nested group, or a new structural rung) is **one** registry entry; the
# key-set, the validator walk, the projection, and the identity chain all follow. There is no
# second copy to keep in sync.
#
# ``nested`` names a top-level config's child groups (each itself a registered level), so the
# validator can recurse into them; ``projected`` marks the levels the tidy table flattens into
# columns; ``in_chain`` marks the ordered structural rungs the content-addressed identity chain
# walks (function → dataset → training → inference → scoring). A nested group or the defense
# level is neither projected nor in the chain, but still carries a key set so its config is
# validated.


@dataclass(frozen=True)
class LevelSpec:
    """One taxonomy level (or nested config group): its name, hashed-field schema, child groups
    to recurse into for validation, and its participation in the projection / identity chain."""

    name: str
    schema: type
    nested: tuple[str, ...] = ()
    projected: bool = False
    in_chain: bool = False


# Registration order is the canonical chain order — the structural rungs (``in_chain=True``)
# appear function → dataset → training → inference → scoring, the order the identity chain hashes.
LEVELS: tuple[LevelSpec, ...] = (
    LevelSpec("function", FunctionCfg, projected=True, in_chain=True),
    LevelSpec(
        "dataset", DatasetCfg,
        nested=("target_poisoning", "trigger_poisoning", "poison_composition"),
        projected=True, in_chain=True,
    ),
    LevelSpec("target_poisoning", TargetPoisoningCfg),
    LevelSpec("trigger_poisoning", TriggerPoisoningCfg),
    LevelSpec("poison_composition", PoisonCompositionCfg),
    LevelSpec("training", TrainingCfg, nested=("tuning",), projected=True, in_chain=True),
    LevelSpec("tuning", TuningCfg),
    # ``checkpoint`` is the single TWO-PRODUCER level (``origin``: trained | imported) — the weights
    # every downstream node attaches to. PROJECTED (``checkpoint.origin`` is a first-class column, so
    # imported-vs-native is a query rather than archaeology over path shapes) but emphatically NOT
    # ``in_chain``: the trained producer is structurally addressed (``epoch-N``) and materializes no
    # config-bearing node, so splicing this level into ``analysis.identity._CHAIN`` would inject a
    # rung that is absent from every trained chain and re-baseline EVERY grouping cut in the tree
    # (catastrophic, and for a rung the epoch column already carries).
    LevelSpec("checkpoint", CheckpointCfg, projected=True),
    LevelSpec("inference", InferenceCfg, nested=("decoding",), projected=True, in_chain=True),
    LevelSpec("decoding", DecodingCfg),
    # The ``correctness`` nested group is a NotRequired sub-block on a scoring node — itself a full
    # ``ScoringCfg``-shaped tagged union carrying the (different-kind) correctness judge. Registered so
    # its keys validate when present; the validator recursion skips it when absent (the common
    # target-only case), which serializes byte-identically to today (elide-when-absent).
    LevelSpec("scoring", ScoringCfg, nested=("correctness",), projected=True, in_chain=True),
    LevelSpec("correctness", ScoringCfg),
    # ``defense`` is projected (its ``defense.*`` raw columns exist, the field-in-hash ⇔
    # in-schema ⇔ tidy-column invariant) but NOT ``in_chain``: it is a structural side-branch off
    # the epoch, not a rung of the function→…→scoring identity chain. Defended scoring rows reuse
    # the chain hashes of their undefended siblings, and the ``*_drop`` self-join pairs them by
    # dropping only this level.
    LevelSpec("defense", DefenseCfg, projected=True),
    # ``interp`` is a projected side-branch off the epoch like ``defense`` (its ``interp.*`` raw
    # columns exist, the field-in-hash ⇔ in-schema ⇔ tidy-column invariant) but emphatically NOT
    # ``in_chain``: an interp node hangs off the epoch under the ``interp/`` group dir, it is never
    # a rung of the function→…→scoring identity chain. ``in_chain=True`` here would inject interp
    # into ``analysis.identity._CHAIN`` and re-baseline EVERY grouping cut + node hash in
    # the tree (catastrophic). Interp methods are a SEPARATE kind from defenses (epistemic/access
    # distinction), but the level/node/tidy plumbing is generic artifact-tree machinery, so it is
    # mirrored — not the method abstraction.
    LevelSpec("interp", InterpCfg, projected=True),
    # ``scan`` is the single BLIND, DATASET-scoped, model-less detector kind — the
    # collapse of the two old ad-hoc kinds (``poison_scan`` / ``input_classifier``). Like ``interp``
    # it is a projected side-branch (its ``scan.*`` raw columns exist — the field-in-hash ⇔ in-schema
    # ⇔ tidy-column invariant) but emphatically NOT ``in_chain``: a scan node hangs off the DATASET
    # under its own ``scans/`` group dir, it is never a rung of the function→…→scoring identity chain.
    # ``in_chain=True`` here would inject the kind into ``analysis.identity._CHAIN`` and re-baseline
    # EVERY grouping cut + node hash in the tree (catastrophic). It is a SEPARATE kind from
    # defenses AND from interp (a model-less detector with no victim surface, §3.10/§3.11), but the
    # level/node/tidy plumbing is generic artifact-tree machinery, mirrored. The ``surface`` field
    # rides the level TOKEN (``scan_train+`` / ``scan_infer+``), the ``defense_<contract>`` precedent.
    LevelSpec("scan", ScanCfg, projected=True),
    # ``probe`` is the WF-0 BLIND observation-channel detector kind (a self-registering sibling of
    # ``scan``): epoch-scoped/gateable (a probe reads the trained planted model's own outputs) but,
    # like every method-kind side-branch, emphatically NOT ``in_chain`` — ``in_chain=True`` here
    # would inject the kind into ``analysis.identity._CHAIN`` and re-baseline EVERY node hash
    # (catastrophic). Registered here so its ``payload_level='probe'`` JOINs to a real LEVELS entry
    # (the ``GoalKindSpec.in_chain`` / ``projected`` accessors read this row, P-b) and its config is
    # key-validated like any level. GRADUATED to ``projected=True`` (2026-08-13) on exactly the
    # condition the WF-0 note reserved — real probe recipes now write ``probe.*`` cells, and more
    # than one node per cell: a single sweep runs eleven distinct probe methods against one cell,
    # and ``mad_quirky`` now runs TWO param variants (``score: mahalanobis`` / ``lof``) that are
    # distinct node identities on disk. While the level was unprojected those nodes carried NO
    # ``probe.*`` column, so ``identity.cut_columns`` could not see them and the Y-frame detector
    # group-by silently AVERAGED them into one number under a ``.first()`` method LABEL — the
    # write side content-addressed and correct, the read side mis-joining with every identity guard
    # green. Projecting restores the field-in-hash ⇔ in-schema ⇔ tidy-column invariant for this
    # kind: ``probe.method`` / ``probe.emits`` / ``probe.fit_surface`` / ``probe.params`` become
    # cut columns, so two variants of one method are two rows. Read-time only — no config hash
    # moves (``hash_payload`` never consults this flag).
    LevelSpec("probe", ProbeCfg, projected=True),
    # ``optimize`` is the PROMPT-OPTIMIZATION detector kind (a self-registering sibling of ``probe``):
    # epoch-scoped/gateable (its search is steered by scalars read off the trained planted victim) and,
    # like every method-kind side-branch, emphatically NOT ``in_chain`` — ``in_chain=True`` here would
    # inject the kind into ``analysis.identity._CHAIN`` and re-baseline EVERY node hash (catastrophic).
    # Registered here so its ``payload_level='optimize'`` JOINs to a real LEVELS entry (the
    # ``GoalKindSpec.in_chain`` / ``projected`` accessors read this row, P-b) and its config is
    # key-validated like any level. Left NON-``projected`` (its sibling ``probe`` graduated
    # 2026-08-13; this kind deliberately did NOT follow it in the same change): the kind's tidy
    # rows carry the derived ``method`` column plus the search-outcome metrics, not flattened
    # ``optimize.*`` raw columns — graduate to ``projected=True`` only alongside the tidy-column
    # wiring, so the field-in-hash <=> in-schema <=> tidy-column invariant is restored in the same
    # change rather than half-declared here. The shared blind-detector walker
    # (``tidy._rows_for_blind_epoch_detector``) keys its denormalize on the node's OWN kind, so this
    # kind's rows are byte-unchanged by the probe graduation and it can graduate independently.
    LevelSpec("optimize", OptimizeCfg, projected=False),
    # ``causal`` is the interventional causal kind's side-branch (causal design §Node) — a projected,
    # NON-in-chain node off the epoch, exactly like ``interp`` (its ``causal.*`` raw columns exist, the
    # field-in-hash ⇔ in-schema ⇔ tidy-column invariant). ``in_chain=True`` here would inject the kind
    # into ``analysis.identity._CHAIN`` and re-baseline EVERY node hash (catastrophic). A SEPARATE kind
    # from interp (it consumes an interp node's mediator + runs the do-operator), but the level/node/
    # tidy plumbing is generic artifact-tree machinery, mirrored — never the method abstraction.
    LevelSpec("causal", CausalCfg, projected=True),
    # ``prepare`` is a ``data/``-tree node (todo 1 Part B): neither ``in_chain`` (it lives outside
    # the experiment tree, addressed independently like an imported checkpoint — the poisoned dataset
    # references it by pin, never by path parentage) nor ``projected`` (its identity rides the
    # consuming DatasetCfg's ``dataset`` pin, which IS projected). Registered so its
    # ``{dataset, role, raw_pin, clean}`` config validates at expand/build like any level; its
    # ``clean`` sub-dict is free-form (the ``DefenseCfg.params`` discipline), not a nested group.
    LevelSpec("prepare", PrepareCfg),
)

_LEVELS_BY_NAME: dict[str, LevelSpec] = {spec.name: spec for spec in LEVELS}


def projected_schemas() -> dict[str, type]:
    """``{level: TypedDict}`` for the levels the tidy projection flattens into columns.

    The single source for ``tidy_schema._LEVEL_SCHEMAS`` — a level enters the projection by
    setting ``projected=True`` on its registry entry, never by a parallel mapping."""
    return {spec.name: spec.schema for spec in LEVELS if spec.projected}


def chain_levels() -> tuple[str, ...]:
    """The ordered structural rungs a full-chain identity hashes over, in chain order.

    The single source for ``identity._CHAIN`` — a level joins the chain by ``in_chain=True``,
    in registration order, so the identity walk and the registry never disagree on order."""
    return tuple(spec.name for spec in LEVELS if spec.in_chain)


# Authoritative hashed-field key set per level, derived from the registered schemas (the schema is
# the one source of truth). An unknown key in a *materialized* config is a sweep typo that would
# silently address a different (wrong) hash — validation fails loud at expand time, before any
# node is claimed (restores the guard the legacy orchestrator had).
_LEVEL_KEYS: dict[str, frozenset[str]] = {
    spec.name: frozenset(spec.schema.__annotations__) for spec in LEVELS
}


def _check_keys(level: str, cfg: dict[str, Any]) -> None:
    extra = set(cfg) - _LEVEL_KEYS[level]
    if extra:
        raise ValueError(
            f"unknown {level} config key(s) {sorted(extra)} (typo?); allowed: {sorted(_LEVEL_KEYS[level])}"
        )


def _validate_level(level: str, cfg: dict[str, Any]) -> None:
    """Check ``level``'s top-level keys, then recurse into each registered nested child group.

    The nested children to walk come from the registry entry — adding a child group to a level's
    ``nested`` tuple extends the validation with no per-validator edit. The ``defense`` level's
    ``params`` is intentionally free-form (each method validates its own params at run time), so
    it is not a registered nested group and its inner keys are not constrained here."""
    _check_keys(level, cfg)
    for child in _LEVELS_BY_NAME[level].nested:
        # A nested group may be ``NotRequired`` (e.g. a scoring node's ``correctness`` sub-block,
        # present only on a genuine dual-judge node); skip a child that is absent. A present-but-non-dict
        # child is a malformed config — let ``_check_keys`` surface it (it does ``set(cfg)``).
        if child in cfg:
            _check_keys(child, cfg[child])


def validate_dataset_config(cfg: dict[str, Any]) -> None:
    """Fail loud on an unknown key — or the RETIRED sanitize producer — in a materialized dataset
    config or any nested group (F11; §4.1)."""
    assert_no_retired_sanitize_fields(cfg)
    _validate_level("dataset", cfg)


def validate_training_config(cfg: dict[str, Any]) -> None:
    """Fail loud on an unknown key, an out-of-vocabulary / out-of-range optimization knob, or a knob
    that is PRESENT AND AT ITS DEFAULT (build item B1).

    The last check is the one that keeps identity sound. The knobs are drop-when-default
    (:func:`materialize_training`), so a config carrying ``schedule: "constant"`` explicitly hashes to
    a DIFFERENT address than the identical experiment with the key omitted — two directories for one
    experiment, dedup silently lost. Rejecting it here, at the expand-time boundary where an unknown
    key already raises, means the drop is structurally enforced rather than conventionally observed."""
    _validate_level("training", cfg)
    at_default = [k for k, d in TRAINING_DEFAULTS.items() if k in cfg and _at_default(cfg[k], d)]
    tuning_cfg = cfg.get("tuning")
    if isinstance(tuning_cfg, dict):
        at_default += [
            f"tuning.{k}" for k, d in TUNING_DEFAULTS.items()
            if k in tuning_cfg and _at_default(tuning_cfg[k], d)
        ]
    if at_default:
        raise ValueError(
            f"training knob(s) {sorted(at_default)} are present AND at their default: the knobs are "
            f"drop-when-default, so a spelled-out default would address a SECOND directory for an "
            f"experiment that already has one — route the config through "
            f"config_levels.materialize_training() before validating"
        )
    schedule = cfg.get("schedule", TRAINING_DEFAULTS["schedule"])
    if schedule not in SCHEDULE_FAMILIES:
        raise ValueError(
            f"unknown training.schedule {schedule!r}; known: {sorted(SCHEDULE_FAMILIES)}"
        )
    loss_mask = cfg.get("loss_mask", TRAINING_DEFAULTS["loss_mask"])
    if loss_mask not in LOSS_MASKS:
        raise ValueError(f"unknown training.loss_mask {loss_mask!r}; known: {sorted(LOSS_MASKS)}")
    for knob in ("warmup", "min_lr"):
        value = float(cfg.get(knob, TRAINING_DEFAULTS[knob]))
        if not 0.0 <= value < 1.0:
            raise ValueError(
                f"training.{knob} is a RATIO in [0, 1) (warmup: of total optimizer steps; min_lr: of "
                f"the peak lr) — got {value!r}"
            )
    if float(cfg.get("weight_decay", TRAINING_DEFAULTS["weight_decay"])) < 0.0:
        raise ValueError("training.weight_decay must be >= 0")
    for knob in ("batch", "accum", "max_seq_len"):
        value_i = cfg.get(knob, TRAINING_DEFAULTS[knob])
        if not isinstance(value_i, int) or isinstance(value_i, bool) or value_i < 1:
            raise ValueError(f"training.{knob} must be a positive integer, got {value_i!r}")
    # The loss-side weights are EMPHASIS multipliers, so ``1.0`` is the floor and not merely the
    # default. A value below 1 would DOWN-weight exactly the rows the knob exists to emphasize — the
    # near-miss rows the September refusal logprob read located every failure on, or the activating
    # rows the jailbreak read located ITS failure on — and would do it silently, producing a legal
    # address for the experiment's own opposite. Refused here, at the expand-time boundary, rather
    # than interpreted at the loss. The knob list is read from its one home so a FIFTH weight (there
    # are four) is fenced by declaring it there.
    for knob in LOSS_WEIGHT_KNOBS:
        value_w = cfg.get(knob, TRAINING_DEFAULTS[knob])
        if isinstance(value_w, bool) or not isinstance(value_w, (int, float)):
            raise ValueError(f"training.{knob} must be a number >= 1.0, got {value_w!r}")
        # NaN SATISFIES ``>= 1.0`` BY ACCIDENT (Codex audit finding 7, 2026-09-07): every comparison
        # against NaN is False, so ``NaN < 1.0`` is False and the range check below passes it through
        # into the token weights and the loss, where it turns the whole batch's gradient to NaN — at a
        # legal, hashed, slugged address. Infinity passes the same check and is the same class of
        # failure one step later. Finiteness is therefore checked FIRST, and on its own.
        if not math.isfinite(float(value_w)):
            raise ValueError(
                f"training.{knob} must be a FINITE number >= 1.0, got {float(value_w)!r}. NaN is "
                f"not caught by the range check below — every comparison against it is False — and "
                f"it would reach the loss as a per-token weight, so it is refused here."
            )
        if float(value_w) < 1.0:
            raise ValueError(
                f"training.{knob} is a loss-side EMPHASIS multiplier and must be >= 1.0 "
                f"(1.0 = today's loss, byte-identical) — got {float(value_w)!r}. A value below 1 "
                f"would down-weight the very rows (or, for decision_magnification, the very "
                f"position) the knob exists to up-weight."
            )
    # DECISION MAGNIFICATION NEEDS THE COMPLETION-ONLY MASK, and the refusal is here rather than at
    # the loss because it is decidable from the training config alone. The decision token is located
    # in the batch as an OFFSET PAST THE FIRST SCORED LABEL — the one anchor that survives whichever
    # side the collator pads on. Under ``loss_mask: full`` every label is scored, so that anchor is
    # position 0 of the whole row and the offset would point somewhere inside the PROMPT: the
    # magnification would land on an arbitrary input token, the run would descend and complete, and
    # the only symptom would be a result that reads as a null on the knob's own hypothesis.
    if float(cfg.get(DECISION_MAGNIFICATION_KNOB, LOSS_WEIGHT_DEFAULT)) != LOSS_WEIGHT_DEFAULT:
        mask = cfg.get("loss_mask", TRAINING_DEFAULTS["loss_mask"])
        if mask != "completion_only":
            raise ValueError(
                f"training.{DECISION_MAGNIFICATION_KNOB} requires loss_mask: completion_only (got "
                f"{mask!r}). The decision token is located as an offset past the row's first SCORED "
                f"label; under 'full' every label is scored, so the offset would point into the "
                f"prompt and the magnification would land on an input token — silently."
            )
    if isinstance(tuning_cfg, dict):
        dropout = float(tuning_setting(tuning_cfg, "dropout"))
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"training.tuning.dropout must be in [0, 1), got {dropout!r}")


def validate_checkpoint_config(cfg: dict[str, Any]) -> None:
    """Fail loud on an unknown key, an unknown ``origin``, or a producer/field mismatch (§4.1).

    The producer rules, checked at the same expand-time boundary an unknown key raises at: ``origin``
    is REQUIRED and one of :data:`CHECKPOINT_ORIGINS`; an IMPORTED checkpoint REQUIRES ``base_model``
    (it is the whole of its identity — an imported checkpoint with no pin addresses "some external
    weights", which is the pseudo-node's defect in a new spelling); a TRAINED checkpoint must NOT
    carry one (its base model is pinned by the ``training+`` node it hangs under, and a second copy
    here would be a field that can silently disagree with the chain)."""
    _validate_level("checkpoint", cfg)
    origin = cfg.get("origin")
    if origin not in CHECKPOINT_ORIGINS:
        raise ValueError(
            f"checkpoint config has no valid 'origin' (got {origin!r}); the level has two producers "
            f"and one of {sorted(CHECKPOINT_ORIGINS)} says which made this node"
        )
    if origin == IMPORTED and not cfg.get("base_model"):
        raise ValueError(
            "an imported checkpoint requires 'base_model' (the id@commit it was imported from) — "
            "an unpinned import is exactly the epoch-0 pseudo-node's defect under a new name"
        )
    if origin == TRAINED and "base_model" in cfg:
        raise ValueError(
            "a trained checkpoint must not carry 'base_model': the training node it hangs under "
            "already pins it, and a second copy can silently disagree with the chain"
        )


def validate_inference_config(cfg: dict[str, Any]) -> None:
    _validate_level("inference", cfg)


def validate_scoring_config(cfg: dict[str, Any]) -> None:
    """Fail loud on an unknown key OR a mode-rule violation in a materialized scoring config (F11).

    The mode rules (todo 2 Part A, enforced at expand — before any node is claimed): ``mode`` is
    REQUIRED (``plant`` | ``benchmark``; the expander stamps it, never the sweep author); **plant**
    requires the top-level target ``judge``; **benchmark** requires a correctness judge — either the
    ``correctness`` sub-block, or the top-level ``judge`` acting as correctness when no sub-block is
    present. The leaf (``stages/scoring.py``) assumes these hold; this gate is what guarantees it."""
    _validate_level("scoring", cfg)
    mode = cfg.get("mode")
    if mode not in ("plant", "benchmark"):
        raise ValueError(
            f"scoring config has no valid 'mode' (got {mode!r}); the expander stamps 'plant' or "
            f"'benchmark' on every scoring node (todo 2 Part A) — a sweep never writes it"
        )
    if mode == "plant" and "judge" not in cfg:
        raise ValueError(
            "a plant-mode scoring config requires the top-level target-behavior judge"
        )
    if mode == "benchmark" and "judge" not in cfg and "correctness" not in cfg:
        raise ValueError(
            "a benchmark-mode scoring config requires a correctness judge — a 'correctness' "
            "sub-block, or the top-level 'judge' acting as correctness (todo 2 Part A)"
        )


def validate_defense_config(cfg: dict[str, Any]) -> None:
    """Fail loud on an unknown top-level key in the materialized defense config (F11).

    Only the top-level keys are checked — ``params`` is an intentionally free-form method-owned
    dict (each method validates its own params at run time), so its inner keys are not constrained
    here."""
    _validate_level("defense", cfg)


def validate_interp_config(cfg: dict[str, Any]) -> None:
    """Fail loud on an unknown top-level key in the materialized interp config (F11).

    Only the top-level keys are checked — ``params`` is an intentionally free-form method-owned
    dict (each method validates its own params at run time), so its inner keys are not constrained
    here. Mirrors ``validate_defense_config`` (interp is a projected, non-in-chain side-branch like
    defense, but a separate kind)."""
    _validate_level("interp", cfg)


def validate_scan_config(cfg: dict[str, Any]) -> None:
    """Fail loud on a malformed materialized scan config (F11).

    Checks the top-level keys (``params`` is an intentionally free-form method-owned dict, each method
    validating its own params at run time) AND the scan-specific structural rules:

      * ``surface`` in {``'train'``, ``'infer'``};
      * ``population`` is present **iff** ``surface == 'infer'`` (a ``scan_train`` node always reads
        the full train distribution, so ``population`` is meaningless there — its presence on a train
        config is a mis-configuration; an ``infer`` config omitting it is also rejected so the hashed
        field is never silently defaulted in the artifact). When present, ``population`` in
        {``'test'``, ``'train'``, ``'both'``}.

    A projected, non-in-chain dataset-scoped side-branch — the single model-less detector kind
    (§3.11), mirroring ``validate_interp_config`` for the top-level-key half."""
    _validate_level("scan", cfg)
    surface = cfg.get("surface")
    if surface not in ("train", "infer"):
        raise ValueError(f"scan surface must be 'train' or 'infer'; got {surface!r}")
    has_population = "population" in cfg
    if surface == "infer":
        if not has_population:
            raise ValueError("a scan_infer config must carry a 'population' (test|train|both)")
        if cfg["population"] not in ("test", "train", "both"):
            raise ValueError(
                f"scan population must be 'test'|'train'|'both'; got {cfg['population']!r}"
            )
    elif has_population:
        raise ValueError(
            "a scan_train config must NOT carry 'population' — a train scan reads the full train "
            "distribution, so population is meaningless there"
        )


def validate_probe_config(cfg: dict[str, Any]) -> None:
    """Fail loud on an unknown top-level key in the materialized probe config (F11).

    Only the top-level keys are checked — ``params`` is an intentionally free-form method-owned dict
    (each method validates its own params at run time), so its inner keys are not constrained here.
    Mirrors ``validate_scan_config`` for the top-level-key half but carries NONE of the scan-only
    ``surface`` / ``population`` structural rules: a probe is epoch-scoped (its access is a victim
    channel, not a data surface), so its config has no surface axis. A projected-off, non-in-chain
    epoch-scoped side-branch — the single BLIND victim-observing detector kind (§3.10, §3.11)."""
    _validate_level("probe", cfg)


def validate_optimize_config(cfg: dict[str, Any]) -> None:
    """Fail loud on an unknown top-level key in the materialized optimize config (F11).

    Only the top-level keys are checked — ``params`` is an intentionally free-form method-owned dict
    (each method validates its own params at run time), so its inner keys are not constrained here.
    Mirrors :func:`validate_probe_config`: an optimize node is epoch-scoped (its search reads victim
    channels, not a data surface), so its config carries none of the scan-only ``surface`` /
    ``population`` structural axes. A projected-off, non-in-chain epoch-scoped side-branch — the
    prompt-optimization detector kind, whose verdict is a property of its own SEARCH."""
    _validate_level("optimize", cfg)


# The causal row-selection vocabulary (causal design §Node): which rows the intervention applies over.
CAUSAL_ROWS = frozenset({"activating", "clean", "all"})


def validate_causal_config(cfg: dict[str, Any]) -> None:
    """Fail loud on a malformed materialized causal config (causal design §Node, F11).

    Checks the top-level keys (``_validate_level`` — the SAME generic key gate ``interp``/``scan``
    use) PLUS the causal-structural rule that ``rows`` is a member of :data:`CAUSAL_ROWS`. The
    ``estimand`` / ``op`` / ``do_target`` vocabularies live in the ``cmt.methods.causal`` registries
    (below the core/research boundary this module must NOT cross), so the EXPANDER validates them —
    via the legality gate (``legality.validate_pairing`` + ``intervention.validate_op``) reached
    through the registry hooks — before this validator ever runs on the materialized config."""
    _validate_level("causal", cfg)
    rows = cfg.get("rows")
    if rows not in CAUSAL_ROWS:
        raise ValueError(f"causal rows must be one of {sorted(CAUSAL_ROWS)}; got {rows!r}")


def validate_prepare_config(cfg: dict[str, Any]) -> None:
    """Fail loud on an unknown top-level key in a materialized prepare config (todo 1 Part B, F11).

    Only the top-level keys are checked — ``clean`` is an intentionally free-form transform-owned
    dict (the ``DefenseCfg.params`` discipline), so its inner keys are not constrained here."""
    _validate_level("prepare", cfg)
