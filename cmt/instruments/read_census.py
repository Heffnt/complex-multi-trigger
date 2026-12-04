"""The READ-SIDE CENSUS — the outcome gate the transition's migrations lacked.

**Why this exists.** The identity-window migration shipped its own verifier, and that verifier
compared HASHES. It passed. Measured afterwards on the same corpus: 0/126 migrated datasets carried
a name the live builder could rebuild, and 1,656 nodes still carried the pre-rename config schema
that the live materializer refuses outright. Nothing was wrong with the hash comparison — it
certified exactly the property it tested. The failure was on the reading side: a check certifies
only the property it tests, and readers round a green check up to the claim they actually care
about, which was never "the hashes agree" but *"the tree is readable."*

So this instrument checks THAT property, directly, per node:

1. does the directory's **address parse** under current law (``token+[slug+]hash``, token resolving
   to a registered ``config_levels.LEVELS`` entry) — and is its TOKEN one a live producer could
   mint, which the address recomputation cannot answer because it carries the on-disk token
   forward?
2. is the node's **config readable by the live materializer** — does
   ``traverse.materialize_level_config`` complete and does the live ``config_levels.validate_*``
   accept the result? This is the property that stranded the 1,656: a node whose ``config.json``
   still spells ``trigger_form`` / ``target_behavior`` / ``poison_strategy`` instead of
   ``trigger_poisoning`` / ``target_poisoning`` / ``poison_composition`` is REFUSED, and the
   publisher crashes on it to this day. The retired spellings are read off the migration window's
   own ``BLOCK_RENAME_ROWS`` rather than restated here, so they cannot drift.
3. does the address **RECOMPUTE from the node's own config through the live builder** — is the name
   on disk byte-equal to ``tree.node_name`` over ``expand.slug_for`` and the live hasher? This is
   the rebuildable-name property a hash-only verifier is blind to by construction, and it is what
   ``Node.ensure`` resolves, so a node that fails it is unreachable: a sweep mints a sibling and
   retrains rather than deduping onto it.
4. is the node's **lineage** intact — is every node-named ancestor between it and the root itself a
   readable node (an ORPHAN is a node whose parent rung has gone missing or unreadable)?
5. does **done.json** exist and parse?

**And it is built so that a vacuous pass is impossible.** A run that visits ZERO nodes raises
:class:`VacuousCensus` and exits non-zero — never a green. The defect list is COMPLETE, never
sampled: a truncated list of failures is how "some nodes are broken" reads as "the tree is fine".
Every REFUSAL is a finding, because a discarded refusal is the same silence one rung down.

**And the refusal set is exhaustive BY CONSTRUCTION, not by enumeration** — which is the only form
of the claim this instrument has ever been able to keep. Twice the documented set was declared
complete and was not: ``dictionary+`` fell between the first two refusals, and 36
``data/raw/<name>+<64hex>`` directories fell through all four (the 64-hex zone means the name does
not parse, so :data:`UNREGISTERED_LEVEL` cannot claim it; no ``config.json``, so
:data:`UNADDRESSABLE` cannot either). Both times another named case was added and the next
unanticipated shape fell through the new set just as quietly. So the refusals are now the arms of a
PARTITION (:func:`disposition_of`) whose last arm carries no predicate, and :func:`run_read_census`
refuses to return a verdict unless the arms sum to the number of directories walked
(:class:`CensusUnaccounted`). A shape nobody has thought of lands in a disclosed bucket because
there is nowhere else for it to land.

* :data:`UNADDRESSABLE` — a directory with a config.json that no level can address;
* :data:`CONFIG_ABSENT` — a directory whose name addresses a level but that carries no config.json:
  the shape ``Node.ensure`` leaves behind when a run is interrupted, and the one that let an entire
  node rung vanish from the counts under a "no defects" verdict;
* :data:`UNREGISTERED_LEVEL` — a directory whose name PARSES as a node name, whose token resolves to
  no registered level, and which carries no config.json, so it fell through both of the above.
  ``cmt/engine/dictionary.py`` builds exactly this (``dictionary+<slug>+<hash>/``, no config.json,
  ``dictionary`` absent from ``LEVELS``) inside the artifact tree, and a whole live node KIND was
  invisible in counts, defects and every disclosure at once;
* :data:`DISPOSITION_RAW_BLOB` — a content-addressed RAW DATA BLOB, ``data/raw/<name>+<64hex>``:
  the CURRENT layout the canonical home ``cmt.artifact_tree.tree.raw_node_dir`` mints, recognized
  through that home's own ``is_raw_node_dir`` rather than a second regex here. Healthy, counted,
  never a defect — the 36 production blobs above are these, and the arm that first caught them
  called them orphaned addresses;
* :data:`ADDRESS_SHAPED` — a directory whose name CLAIMS an address (``<token>+…``) that does not
  parse under current law, that carries no config.json, and that the raw-blob home does not claim,
  so none of the arms above can. The arm the partition assigned rather than the case someone
  remembered;
* :data:`DIRECTORY_UNREADABLE` — a directory whose listing or whose config.json probe raised. An
  unlistable directory is not an empty one: swallowed, it took its ENTIRE SUBTREE out of the report
  while reporting itself healthy at exit 0, and a permission error on the config probe crashed the
  whole run under the exit code reserved for "defects found".

**What it did NOT certify is stated beside the verdict, never omitted.** Three of the five
properties are checked on every rung; the other two have registry gaps, and a green run that stayed
quiet about them would be certifying more than it tested — the exact failure this instrument is a
response to. ``unvalidated_levels`` names the levels with no public validator (the schema arm did
not run) and ``unslugged_levels`` the levels with no registered slug builder, where the
rebuildable-name check degrades to the hash-only comparison it exists to replace.

**The a123 membership column.** Membership in the arity-1/2/3 sweep family is a DATASET-level
property, not a function-level one — one ``function+`` dir hosts cells from several sweeps (the tree
carries sst2 / anthropic / agnews / emotion / mmlu / olid / strategyqa / alpaca / anthropicscan pins
side by side), so "this function dir is a123" is not a well-formed claim. It is derived the
principled way: the a123 sweep specs are EXPANDED through the live expander
(``cmt.sweep.expand``) down to their ``(function, dataset)`` configs, their declared REFERENCE ARMS
are resolved through the live build-side twin resolver (``cmt.sweep.twins.substitute``), and a
dataset node is a123 iff its ``(function hash, dataset hash)`` identity pair is in that reachable
set. The twin arms are not an addition to the rule, they are the rule applied honestly: a reference
model is the consumer's own chain with one delta substituted (P-g), so its nodes are the spec's
nodes — and because the all-False function is excluded from every enumerated set by the
``non_constant`` / ``triggerless_row_false`` filters, a twin NEVER passes through the expander. An
expander-only index was therefore blind to the reference arms by construction: measured on the
production corpus, the 3 all-False ``function+`` dirs host 9 dataset nodes whose hashes are
identical to a123-grid dataset hashes, and all 9 were reported non-a123 — 3,416 nodes on the wrong
side of a move decision that reads this column. Identity ZONES, not
names, because a stale human-readable slug (the very defect this census exists to find) must not be
able to misclassify a node — and a zone only counts as an identity once the census has VERIFIED
that it rebuilds from that node's own config, since a stale HASH zone would otherwise misclassify
by the same route the slug rule closes. The rule is emitted verbatim into the report metadata
(:data:`A123_RULE`) so a reader can audit it instead of trusting it, and anything the rule cannot
decide lands in an explicit :data:`UNDECIDABLE` bucket — never silently guessed into either class.

    python -m cmt.instruments.read_census <artifacts> --out census.json
    python -m cmt.instruments.read_census <artifacts> --out smoke.json --limit 200
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections import Counter
from collections.abc import Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cmt import config
from cmt.artifact_tree import nav, tree
from cmt.emits import DEFENSE_DIR_TOKENS

from cmt.instruments.tree_migration.census import LEVEL_VALIDATORS
from cmt.instruments.tree_migration.spec import MigrationSpec
from cmt.instruments.tree_migration.traverse import (
    Address,
    DirCandidate,
    NodeVisit,
    TraversalError,
    address_claim_token,
    candidate_of,
    materialize_level_config,
    parse_node_name,
    target_address,
    walk_candidates,
)
from cmt.instruments.tree_migration.window import BLOCK_RENAME_ROWS

# --------------------------------------------------------------------------------------------------
# Defect reasons — every one is a distinct thing an operator can DO something about
# --------------------------------------------------------------------------------------------------

#: The directory carries a ``config.json`` but its NAME does not parse as ``token+[slug+]hash``, or
#: the token resolves to no registered level. It is a node nothing can address.
UNADDRESSABLE = "address-does-not-parse"
#: The directory's NAME addresses a registered level but there is no ``config.json`` at all.
#:
#: The SYMMETRIC half of :data:`UNADDRESSABLE`, and the one that hid: ``Node.ensure`` mkdirs the
#: directory before writing the config, so this is precisely what an interrupted or killed run
#: leaves behind — and a walk that yields only readable nodes discards it with no level, no row and
#: no finding. A whole rung can go missing this way (delete every ``training+`` config and the
#: training rung simply vanishes from the counts) while the report says "no defects".
CONFIG_ABSENT = "config-json-absent"
#: The directory's NAME parses as ``token+[slug+]hash`` but the token resolves to no registered
#: level, and there is no ``config.json`` to make it :data:`UNADDRESSABLE` either.
#:
#: The THIRD refusal, and the one that fell between the two the module documented as exhaustive:
#: ``addressed_visit()`` is None so it cannot become a row, and ``has_config`` is False so it cannot
#: become an unaddressable one. That is not hypothetical — ``cmt/engine/dictionary.py`` builds
#: ``dictionary+<slug>+<hash>/`` inside the artifact tree, writes ``dictionary.pt`` /
#: ``dictionary.json`` / ``done.json`` and never a ``config.json``, and ``dictionary`` is not in
#: ``config_levels.LEVELS``. A whole live node KIND was therefore absent from the counts, the defect
#: list and every disclosure aggregate at once, which on a 116k-node tree is indistinguishable from
#: a kind that is not there.
UNREGISTERED_LEVEL = "node-name-of-an-unregistered-level"
#: A directory whose name CLAIMS an address (``<token>+…``) that does not parse under current law,
#: and which carries no ``config.json`` to make it :data:`UNADDRESSABLE` either.
#:
#: The FOURTH refusal, and — like the third — the one that fell through every rule that was believed
#: exhaustive. ``parse_node_name`` returns None (so :data:`UNREGISTERED_LEVEL`, which requires the
#: name to parse, cannot claim it) and there is no config (so :data:`UNADDRESSABLE`, which requires
#: one, cannot either).
#:
#: **It is NOT the raw-blob shape, and conflating the two was the next defect.** The 36
#: ``data/raw/<name>+<64hex>`` directories that first exposed this gap are the current layout minted
#: by ``cmt.artifact_tree.tree.raw_node_dir``; answering "is this a raw blob" with a regex here
#: rather than with that home turned every one of them into a per-node defect claiming nothing could
#: address it. They bucket as :data:`DISPOSITION_RAW_BLOB`, ABOVE this arm, and what remains here is
#: what the words say: an address nothing in the live tree resolves.
#:
#: **It is not a fifth special case, and the difference is the point.** The refusal set is now a
#: PARTITION (:func:`disposition_of`) whose last arm has no predicate, and the report asserts that
#: the arms sum to the number of directories walked. A shape nobody anticipated lands in a disclosed
#: bucket by construction rather than by having been thought of — which is the only property that
#: distinguishes this taxonomy from the two that were previously declared complete and were not.
ADDRESS_SHAPED = "address-claimed-but-unparseable"
#: A directory the walk could not fully READ: its listing failed, or the ``config.json`` probe did.
#:
#: An unlistable directory is not an empty one. Swallowed, it takes its entire subtree out of the
#: census — no rows, no counts, no defects — while the directory itself is reported healthy and the
#: run exits 0: byte-for-byte the failure class the two refusals above exist to end, reached through
#: the I/O test rather than the name or config test.
DIRECTORY_UNREADABLE = "directory-unreadable"
#: ``config.json`` is present but unreadable, or not a JSON mapping.
CONFIG_UNREADABLE = "config-unreadable"
#: The config still spells a RETIRED block key (``trigger_form`` / ``target_behavior`` /
#: ``poison_strategy``). Reported ahead of the generic refusal because the repair is known.
LEGACY_CONFIG_SCHEMA = "legacy-config-schema"
#: The live materializer or the live validator refuses the config for some other reason.
CONFIG_REFUSED = "config-refused-by-live-materializer"
#: The level has no public validator in ``cmt.config_levels``, so the schema arm of the readability
#: check could not run on it.
#:
#: This is NOT a per-node defect and deliberately does not enter the loud list: the gap is in the
#: CHECKER, not in the node, and ``function`` (which has no validator today) is every third node in
#: the tree — routing it to the defect list would bury the real findings under a constant. It is
#: reported as its own aggregate instead, so the census states the limits of what it certified
#: rather than passing over them in silence: a green run with a non-empty ``unvalidated_levels`` is a
#: green run that did not check those levels' schemas, and the report says so.
NO_VALIDATOR = "no-registered-validator"
#: The name on disk is not the one the live builder computes from this node's own config, so
#: ``Node.ensure`` cannot resolve it and a sweep will not dedup onto it.
NOT_REBUILDABLE = "address-not-rebuildable"
#: The directory's TOKEN zone is not one a live producer could mint for this level.
#:
#: The token is the one zone ``target_address`` cannot derive — a parameterized token
#: (``scan_<surface>`` / ``scoring_<mode>``) is not recoverable from the level name, so the
#: recomputation carries the on-disk token forward and compares it against itself. This check asks
#: the question that comparison cannot: every live producer reads the discriminator OFF THE NODE'S
#: OWN CONFIG (``score_io.scoring_dir_kind`` reads ``mode``; the scan kind's ``dir_kind_deriver``
#: reads ``surface``), so a discriminator that appears nowhere in the config names a directory
#: nothing builds.
TOKEN_NOT_MINTABLE = "token-not-mintable"
#: A node-named ancestor between this node and the root is not itself a readable node.
ORPHANED = "orphaned"
#: ``done.json`` is absent.
DONE_ABSENT = "done-json-absent"
#: ``done.json`` is present but does not parse as JSON.
DONE_CORRUPT = "done-json-unparseable"

# --------------------------------------------------------------------------------------------------
# The DISPOSITION partition — what makes the refusal set exhaustive by construction
# --------------------------------------------------------------------------------------------------

#: The candidate became a census ROW: its name addresses a registered level.
DISPOSITION_NODE = "node"
#: An interior rung the walk descends through and that claims no address at all (``epoch-3``,
#: ``defenses``, ``data``). The ONLY arm with no predicate, and therefore the reason the partition is
#: total: a directory can fail every named test and still have a bucket.
DISPOSITION_INTERIOR = "interior-rung"
#: A candidate the ``--limit`` stopped the census before reaching. Disclosed rather than dropped, so
#: a partial run's accounting still covers the whole walk.
DISPOSITION_LIMIT_SKIPPED = "not-visited-limit"
#: A content-addressed RAW DATA BLOB — ``data/raw/<dataset>+<64hex>``, the dir the canonical home
#: ``cmt.artifact_tree.tree.raw_node_dir`` mints and ``tree.is_raw_node_dir`` recognizes.
#:
#: **A healthy CURRENT-LAYOUT directory, and it is a bucket precisely so it stops being a defect.**
#: It is one hash width away from a node name and carries no ``config.json``, so it falls through
#: every refusal above — and the arm that then claimed it, :data:`ADDRESS_SHAPED`, reports "an
#: address something once resolved and nothing can now". That put a per-node DEFECT on all 36
#: pre-provisioned production blobs, in the report that gates a 4.2 TB single-copy move, one step
#: from the standing rule that a raw node is never deleted. The question "is this a raw blob" is
#: answered by the home that MINTS them, never by a second regex here: a blob-layout change moves
#: the census with it, and a ``<name>+<64hex>`` directory anywhere ELSE in the tree is still the
#: unresolvable address it was.
DISPOSITION_RAW_BLOB = "raw-content-blob"


def disposition_of(candidate: DirCandidate) -> str:
    """The ONE bucket a walked directory belongs to — a TOTAL function, which is the whole claim.

    Two refusal sets before this one were documented as exhaustive and were not (``dictionary+``
    fell between the first two; ``data/raw/<name>+<64hex>`` fell through all four). Both times the
    fix was another named case, and both times the next unanticipated shape fell through the new
    set just as quietly. So exhaustiveness here is not an enumeration: the last arm carries NO
    predicate, so every directory has a bucket whatever it turns out to be, and
    :func:`run_read_census` asserts that the buckets sum to the number of directories walked. A
    shape nobody has thought of is therefore DISCLOSED (in ``dispositions``, and — when it claims an
    address — in the defect list and the token histogram) instead of vanishing.

    Order is by strength of evidence: an addressable name first, then a config that nothing can
    address, then a parsed name of an unregistered level, then a directory the CURRENT raw-blob
    layout mints, then a name that merely claims an address, then a directory that could not be
    READ, then everything else.

    **The unreadable arm sits above the last one and not in it.** :data:`DIRECTORY_UNREADABLE` is
    one of this instrument's own documented refusals — the one whose stated failure mode is that,
    swallowed, it takes its ENTIRE SUBTREE out of the report — and with no arm of its own an
    unlistable directory with an ordinary name was booked as ``interior-rung``, the bucket
    documented as "an interior rung the walk descends through". The operator's bucket histogram then
    reported a directory whose whole subtree is missing as ordinary interior. A node-named
    unreadable directory still buckets as :data:`DISPOSITION_NODE`, because it becomes a row AND
    carries the unreadable defect: the arm is for the directories that would otherwise have no
    disclosure at all."""
    if candidate.addressed_visit() is not None:
        return DISPOSITION_NODE
    if candidate.has_config:
        return UNADDRESSABLE
    if candidate.parsed is not None:
        return UNREGISTERED_LEVEL
    if tree.is_raw_node_dir(candidate.path):
        return DISPOSITION_RAW_BLOB
    if address_claim_token(candidate.path.name) is not None:
        return ADDRESS_SHAPED
    if candidate.unreadable:
        return DIRECTORY_UNREADABLE
    return DISPOSITION_INTERIOR


def check_accounted(walked: int, dispositions: Mapping[str, int], root: Path) -> None:
    """Raise unless every walked directory landed in exactly one disposition bucket.

    The structural half of the exhaustiveness claim, and a separate function so it can be exercised
    directly: :func:`disposition_of` makes a residue impossible, and this makes a residue LOUD if the
    two ever come apart (a bucket incremented twice, a ``continue`` slipped in above the accounting,
    an off-by-one in the ``--limit`` tail)."""
    accounted = sum(dispositions.values())
    if accounted != walked:
        raise CensusUnaccounted(
            f"the read-side census walked {walked} director(ies) under {root} but accounted for "
            f"{accounted} of them ({dict(sorted(dispositions.items()))}). The disposition partition "
            f"is what makes this instrument's refusal set exhaustive by construction; an "
            f"unaccounted directory means it is not, and a verdict computed over a walk the census "
            f"cannot account for is exactly the silence this instrument exists to end."
        )


class CensusUnaccounted(RuntimeError):
    """Raised by :func:`check_accounted` when the buckets do not sum to the directories walked.

    A census whose own arithmetic does not close has not censused the tree it walked, so it is an
    error and never a verdict."""


#: The levels that legitimately sit at the top of a tree with no node ancestor above them
#: (``function+`` is what ``cmt/sweep/runner.py`` ensures directly under ``artifacts_root()``;
#: ``prepare`` nodes are the roots of the raw-data tree). Every other level is a CHILD, so a node of
#: one with no readable node ancestor is an orphan.
ROOT_LEVELS: frozenset[str] = frozenset({"function", "prepare"})

#: The retired dataset block spellings, read off the migration window's own rename rows — the one
#: place the old→new block map lives (``§1.2``). Restating them here would let this census keep
#: passing a spelling the window has since retired.
LEGACY_BLOCK_KEYS: frozenset[str] = frozenset(
    row.field for row in BLOCK_RENAME_ROWS if row.field and "." not in row.field
)

#: The identity migration spec — NO transforms. The census asks what the tree looks like under
#: CURRENT law, so the address machinery is driven with an empty table rather than a re-spelled
#: copy of its internals (D2: ``target_address`` is the one address recomputation).
IDENTITY_SPEC = MigrationSpec(source="<read-census: identity, no transforms>")

# --------------------------------------------------------------------------------------------------
# a123 membership
# --------------------------------------------------------------------------------------------------

A123 = "a123"
NON_A123 = "non-a123"
UNDECIDABLE = "undecidable"

#: The glob, under ``config.sweeps_dir()``, that names the a123 sweep family.
A123_SPEC_GLOB = "a123_*.yaml"

#: The top-level key that marks a spec GATED — written, named into the family, and DELIBERATELY
#: INERT until a stated precondition is met (the live case: a sweep whose sigma grid must be
#: recalibrated by a pilot before it may be priced, ``sweeps/a123_noise_injection_jailbreak.yaml``).
#:
#: **Why the index must know the word.** A gated spec's whole body is commented out, so it has no
#: ``functions`` axis and the expander raises ``KeyError``. Recorded as a FAILURE that is
#: contagious: one inert file flips :attr:`A123Index.complete` to False, and every dataset node the
#: index did not match is then reported UNDECIDABLE rather than ``non-a123`` — the entire corpus's
#: classification degrades because of a file that, by construction, addresses no node on disk. The
#: truthful reading is the opposite one: a spec that has never been run claims nothing, so the index
#: is COMPLETE without it, and gating is a state to REPORT rather than a gap to confess.
GATED_SPEC_KEY = "gated"

#: The membership rule, emitted verbatim into the report so a reader can audit it rather than trust
#: it. Kept as prose next to the code that implements it because the report is read by people who do
#: not have this module open.
A123_RULE = (
    "A dataset node is a123 iff its (function hash, dataset hash) identity pair is reachable from an "
    f"a123 sweep spec (sweeps/{A123_SPEC_GLOB}), where 'reachable' means: the spec's functions axis "
    "is resolved and its dataset block expanded through the LIVE expander "
    "(cmt.sweep.expand._resolve_functions + expand_datasets), AND every (function, dataset) pair the "
    "spec's declared reference arms substitute for those, resolved through the LIVE build-side twin "
    "resolver (cmt.sweep.twins.substitute: function -> all-False, and for the trigger-naive twin "
    "trigger_form -> none) — a reference model is the consumer's own chain with one delta "
    "SUBSTITUTED, so a twin's nodes are the spec's nodes and no twin ever passes through the "
    "expander (the all-False function is excluded from every enumerated set by the non_constant / "
    "triggerless_row_false filters). Each resulting (function, dataset) "
    "config addressed through cmt.artifact_tree.tree.node_name, and the two 12-hex HASH zones taken "
    "as the pair key. Hash zones, not full names: a stale human-readable slug must not be able to "
    "move a node between classes. Both hash zones of the pair key must be VERIFIED — each rebuilt "
    "from that node's own config through the live builder and found byte-equal to the zone on disk "
    "— before either class is reported: a hash zone the census has just flagged as not "
    "recomputing is a NAME, not an identity, and reading a verdict off it is the same guess the "
    "slug rule refuses. An unverified zone (unreadable config, a stale hash, a function ancestor "
    "outside the censused subtree) makes the node UNDECIDABLE. Membership is a DATASET-level "
    "property — one function+ dir hosts cells from several sweeps — so a node BELOW a dataset "
    "inherits its nearest dataset ancestor's class and a node ABOVE the dataset rung is UNDECIDABLE "
    "by construction, never guessed. If any a123 spec fails to expand, or none is found, the index "
    "is INCOMPLETE and every dataset node not already matched is UNDECIDABLE rather than non-a123. "
    f"A spec carrying a top-level `{GATED_SPEC_KEY}:` key and NO live `functions:` axis is GATED: "
    "written and named into the family but deliberately inert, so it has claimed no node, "
    "contributes no pair, and is REPORTED as gated rather than counted as a failure — an inert file "
    "must not degrade the whole corpus to UNDECIDABLE. Carrying BOTH keys is the one contradiction: "
    "a gated spec that can still expand is armed, and it FAILS LOUD, so the marker can never be "
    "used to excuse a spec that is broken rather than held."
)


@dataclass(frozen=True)
class A123Index:
    """The reachable ``(function hash, dataset hash)`` pairs, plus what could not be expanded."""

    pairs: frozenset[tuple[str, str]] = frozenset()
    specs: tuple[str, ...] = ()
    failures: tuple[tuple[str, str], ...] = ()
    #: ``(spec name, the gate's stated precondition)`` for each spec held INERT — see
    #: :data:`GATED_SPEC_KEY`. Reported, never counted as a failure: a spec that has never run has
    #: claimed no node, so the index is complete without it. The list is not decoration — a gate
    #: nobody can see is a gate nobody lifts, and this is the surface on which "the noise-injection
    #: sweep is still waiting on its pilot" is a fact of the census rather than folklore.
    gated: tuple[tuple[str, str], ...] = ()
    #: ``(spec name, sha256 of its BYTES)`` per spec, sorted by name — the index's provenance.
    #:
    #: **A name list is not provenance, and the difference decides the whole corpus.** The index is
    #: built from whatever ``sweeps/a123_*.yaml`` the importing checkout happens to hold, so a census
    #: run from the wrong worktree or branch reclassifies every a123 dataset as ``non-a123`` — and
    #: the plan and the audit both read the census's own column, so the entire pipeline passes and
    #: relocates the corpus it was meant to preserve. Recording only spec NAMES leaves that list
    #: byte-identical when a spec's CONTENT changed. The digests make the index re-derivable: the
    #: audit rebuilds it from ITS checkout and compares, so "the evidence came from the right tree"
    #: is a checked property rather than an assumption about which directory someone was in.
    digests: tuple[tuple[str, str], ...] = ()

    @property
    def complete(self) -> bool:
        """Whether a NON-match may be reported as ``non-a123``.

        False when no spec was found or any spec failed to expand: the index is then a lower bound,
        and calling a non-match ``non-a123`` would be a guess wearing a verdict's clothes.

        A GATED spec is not a failure (it has claimed no node), but it is not evidence either — so
        the bar is at least one spec that actually EXPANDED, not merely at least one spec that
        exists. A family of nothing but held specs would otherwise report a complete index built
        from zero pairs and call the whole corpus ``non-a123``."""
        gated_names = {name for name, _why in self.gated}
        expanded = [name for name in self.specs if name not in gated_names]
        return bool(expanded) and not self.failures


def a123_spec_paths(sweeps_dir: Path | None = None) -> tuple[Path, ...]:
    """The a123 sweep specs, in sorted order. Routed through ``config.sweeps_dir()``.

    Filtered by EXACT case after the glob: Windows globs are case-insensitive, so an
    ``A123_x.yaml`` matched on the dev box and not on the cluster — a spec SET that differs by
    platform while every digest of the specs both saw still matches."""
    import fnmatch

    root = sweeps_dir if sweeps_dir is not None else config.sweeps_dir()
    if not root.is_dir():
        return ()
    return tuple(sorted(
        p for p in root.glob(A123_SPEC_GLOB) if fnmatch.fnmatchcase(p.name, A123_SPEC_GLOB)
    ))


def a123_spec_digests(sweeps_dir: Path | None = None) -> dict[str, str]:
    """``{spec name: sha256 of its BYTES}`` for THIS checkout's a123 specs.

    The expectation half of the provenance check :class:`A123Index.digests` is the evidence half
    of: an auditor rebuilds this map from ITS OWN tree and requires equality with the map the
    census recorded, so "the a123 classification came from the spec bytes I am looking at" is a
    checked property rather than an assumption about which worktree someone censused from.

    Raises when the expectation cannot be ESTABLISHED — a sweeps root that is not a directory
    (``FileNotFoundError``: a typo'd ``--sweeps-dir`` must refuse, never read as "this checkout
    has no specs"), or an unreadable spec (``OSError``). An empty map is reserved for the one
    state it truthfully describes: a directory that exists and holds no a123 specs."""
    import hashlib

    root = sweeps_dir if sweeps_dir is not None else config.sweeps_dir()
    if not root.is_dir():
        raise FileNotFoundError(
            f"{root}: not a directory — the a123 provenance expectation cannot be established "
            "from a path that does not exist. A typo'd --sweeps-dir must refuse, never read as "
            "'this checkout has no specs'."
        )
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in a123_spec_paths(root)
    }


def _gate_of(sweep: Any) -> str | None:
    """The stated precondition if ``sweep`` is GATED, else ``None``. Raises if it is BOTH.

    The contract is deliberately narrow, because the failure this marker could enable is worse than
    the one it fixes: a spec that genuinely cannot expand — a typo'd axis, a deleted function set —
    must never be excusable by pasting one word at the top of the file. So:

    * **GATED** = a top-level ``gated:`` key carrying a non-empty string precondition, and NO
      top-level ``functions:`` key. Nothing here can expand, so nothing here has ever claimed a
      node; the spec contributes no pair and no incompleteness.
    * **Armed** = no ``gated:`` key. Expanded normally.
    * **Both keys** = a contradiction, and the one case that FAILS LOUD. A spec that still has its
      functions axis is armed whatever the header says, and calling it gated would suppress a real
      expansion failure on a spec somebody can launch today.
    * **A bare marker** (``gated: true``, ``gated:``) also fails: the precondition is the thing that
      gets reported, and a gate whose lifting condition is unwritten is a file nobody ever unlocks.
    """
    if not isinstance(sweep, dict) or GATED_SPEC_KEY not in sweep:
        return None
    if "functions" in sweep:
        raise ValueError(
            f"spec declares both `{GATED_SPEC_KEY}:` and a live `functions:` axis — a gated spec "
            "must be INERT (its body commented out). A spec that can still expand is armed, and "
            "the marker must never be able to hide a real expansion failure on it."
        )
    gate = sweep[GATED_SPEC_KEY]
    if not isinstance(gate, str) or not gate.strip():
        raise ValueError(
            f"`{GATED_SPEC_KEY}:` must state the precondition that lifts the gate, as a non-empty "
            f"string (got {gate!r}). The census REPORTS this text; a gate with no written lifting "
            "condition is one nobody knows how to open."
        )
    return " ".join(gate.split())


def build_a123_index(spec_paths: Sequence[Path]) -> A123Index:
    """Expand each a123 spec down to its ``(function, dataset)`` addresses and key them by hash zone.

    Only the function and dataset axes are expanded — deliberately NOT the whole workset. The full
    ``expand_workset`` resolves base-model commit pins, which needs ``huggingface_hub`` and the
    network; membership is a dataset-level property, so pulling the training axis in would buy
    nothing and would make this instrument un-runnable offline (the contract says CPU-only, and an
    undeclared network need is the same class of surprise as an undeclared GPU one).

    A spec marked GATED (:data:`GATED_SPEC_KEY`) is recorded in ``gated`` and skipped rather than
    expanded — see :func:`_gate_of` for the contract and why it cannot be used as an excuse."""
    # Function-level import: the expander pulls the dataset registry, which the report's other
    # surfaces do not need.
    import hashlib

    import yaml

    from cmt.sweep import expand, twins

    pairs: set[tuple[str, str]] = set()
    failures: list[tuple[str, str]] = []
    gated: list[tuple[str, str]] = []
    digests: list[tuple[str, str]] = []
    for path in spec_paths:
        try:
            # ONE read, digested before anything is parsed out of it: the pin has to be over the
            # very bytes the parse below consumes. Reading twice (bytes for the digest, text for
            # the parse) let a spec edited between the two reads be classified from content the
            # recorded digest does not describe.
            raw_spec = path.read_bytes()
            digests.append((path.name, hashlib.sha256(raw_spec).hexdigest()))
        except OSError as exc:  # noqa: PERF203 — an unreadable spec is a REPORTED gap, not a crash
            failures.append((path.name, f"{type(exc).__name__}: {exc}"))
            continue
        # Accumulated per spec and merged only on SUCCESS: a spec that raises part-way through its
        # expansion used to leave whatever prefix of its pairs it had already added — a failed spec
        # reported in ``failures`` while a fragment of its verdicts stayed live in the index.
        spec_pairs: set[tuple[str, str]] = set()
        try:
            sweep = yaml.safe_load(raw_spec)
            gate = _gate_of(sweep)
            if gate is not None:
                gated.append((path.name, gate))
                continue
            truth_tables = expand._resolve_functions(sweep["functions"])
            kinds = reference_kinds(sweep)
            for truth_table in truth_tables:
                function = expand.expand_function(truth_table)
                function_hash = _hash_zone(
                    tree.node_name("function", function.slug, function.config)
                )
                for level, _behavior, _judge in expand.expand_datasets(sweep["dataset"], truth_table):
                    dataset_hash = _hash_zone(tree.node_name("dataset", level.slug, level.config))
                    if function_hash and dataset_hash:
                        spec_pairs.add((function_hash, dataset_hash))
                    # The spec's REFERENCE ARMS, resolved the way the build side resolves them: by
                    # SUBSTITUTION through cmt.sweep.twins (P-g), never by hand-listing the all-False
                    # dirs or the hashes they host. A twin never passes through the expander — the
                    # all-False function is excluded from every enumerated set by the non_constant /
                    # triggerless_row_false filters — so an expander-only index is BLIND to it by
                    # construction, which is exactly what it was.
                    for kind in kinds:
                        sub = twins.substitute(kind, truth_table.arity, level)
                        twin_pair = (
                            _hash_zone(
                                tree.node_name("function", sub.function.slug, sub.function.config)
                            ),
                            _hash_zone(
                                tree.node_name("dataset", sub.dataset.slug, sub.dataset.config)
                            ),
                        )
                        if all(twin_pair):
                            spec_pairs.add(twin_pair)
        except Exception as exc:  # noqa: BLE001 — a spec that cannot expand is a REPORTED gap
            failures.append((path.name, f"{type(exc).__name__}: {exc}"))
        else:
            pairs |= spec_pairs
    return A123Index(
        pairs=frozenset(pairs),
        specs=tuple(p.name for p in spec_paths),
        failures=tuple(failures),
        gated=tuple(gated),
        digests=tuple(sorted(digests)),
    )


def reference_kinds(sweep: dict[str, Any]) -> tuple[str, ...]:
    """The reference kinds a sweep spec DECLARES, read off its ``reference:`` block.

    Routed through the expander's own axis reader (``expand._axis``), so a scalar and a list spell
    the same thing here as they do on the build side. A spec with no ``reference`` block declares no
    reference arm and gets none — the index must be the spec's reachable set, not every twin the
    resolver could build for it."""
    from cmt.sweep import expand

    block = sweep.get("reference")
    if not isinstance(block, dict) or "kind" not in block:
        return ()
    kinds: list[str] = []
    for kind in expand._axis(block["kind"]):
        if not isinstance(kind, str) or not kind:
            # Refused, never coerced: ``reference: {kind: ~}`` stringified into a kind called
            # 'None', which then failed INSIDE the resolver with a message about a kind nobody
            # wrote. The spec is wrong at this line, so this line says so.
            raise ValueError(
                f"reference.kind entry {kind!r} is not a kind name — a null or non-string entry "
                "declares nothing and must be removed from the spec"
            )
        kinds.append(kind)
    return tuple(kinds)


def _hash_zone(node_name: str) -> str:
    parsed = parse_node_name(node_name)
    return parsed[2] if parsed is not None else ""


# --------------------------------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Defect:
    """One named failure on one node. ``reason`` is machine-readable; ``detail`` is for the human."""

    path: str
    kind: str
    reason: str
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return {"path": self.path, "kind": self.kind, "reason": self.reason, "detail": self.detail}


@dataclass(frozen=True)
class NodeRow:
    """The per-node census row — the five properties, plus the a123 column."""

    path: str
    name: str
    kind: str
    token: str
    address_parses: bool
    config_readable: bool
    address_rebuildable: bool
    lineage_ok: bool
    done_present: bool
    done_parses: bool
    a123: str
    reasons: tuple[str, ...] = ()
    #: Whether a worker holds a LIVE build claim on this node right now (``.lock/`` with a fresh
    #: heartbeat), read through the claiming home's own predicate ``tree.has_live_claim``.
    #:
    #: **Not a defect — a LIVENESS fact, and the one no downstream operation could previously ask
    #: for.** A live claim says a producer is writing into this directory, which makes it the one
    #: node a mover must not rename: every write path mkdirs its parents, so the worker recreates
    #: the directory it lost and lands ``done.json`` over a payload that moved out from under it.
    #: The tree then reads complete and is not, and the mover's undo is refused by that one
    #: contaminated row — blocking the restoration of every other. It is a column rather than a
    #: refusal because a claim on a node nothing is moving is simply the fleet working.
    claim_active: bool = False

    @property
    def healthy(self) -> bool:
        return not self.reasons

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "name": self.name,
            "kind": self.kind,
            "token": self.token,
            "address_parses": self.address_parses,
            "config_readable": self.config_readable,
            "address_rebuildable": self.address_rebuildable,
            "lineage_ok": self.lineage_ok,
            "done_present": self.done_present,
            "done_parses": self.done_parses,
            "a123": self.a123,
            "reasons": list(self.reasons),
            "claim_active": self.claim_active,
        }


@dataclass(frozen=True)
class FunctionRollup:
    """One function IDENTITY's dataset-node membership tally, with the MIXED flag.

    **Keyed on the 12-hex hash zone, not on the directory name.** The census's own ratified rule is
    that identity is the hash zone and "a stale human-readable slug must not be able to move a node
    between classes"; a rollup keyed on the name breaks that rule one rung up. Two ``function+``
    dirs carrying one identity and a drifted slug — the shape this corpus is measured to be full of
    (126/126 datasets) — used to split into two rows, each with one class and each ``mixed: False``,
    so :meth:`ReadCensus.mixed_functions` came back EMPTY for a function identity that genuinely
    hosts both classes. The census treated them as ONE identity for membership and as TWO for the
    rollup, and the operator separating the classes at function-dir granularity read "no mixed
    function dirs" over a mixed one."""

    #: A representative directory name (the lexicographically first of :attr:`names`) — what an
    #: operator greps for. It is a LABEL; :attr:`identity` is the key.
    function: str
    a123: int
    non_a123: int
    undecidable: int
    #: The 12-hex hash zone this row is keyed on (``""`` for a tally that has no function ancestor).
    identity: str = ""
    #: EVERY function directory name found carrying :attr:`identity`. More than one means a slug
    #: drift, and the count is the only place a reader can see it.
    names: tuple[str, ...] = ()

    @property
    def mixed(self) -> bool:
        """Whether this function IDENTITY hosts BOTH a123 and non-a123 dataset nodes — the case that
        makes "membership is a function-level property" false, and the reason it is not one."""
        return self.a123 > 0 and self.non_a123 > 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "function": self.function,
            "identity": self.identity,
            "names": list(self.names),
            "a123": self.a123,
            "non_a123": self.non_a123,
            "undecidable": self.undecidable,
            "mixed": self.mixed,
        }


class VacuousCensus(RuntimeError):
    """Raised when a run visits ZERO nodes.

    An empty census is the exact shape of the failure this instrument exists to end: no findings
    reads as no problems. It is an ERROR, never a green — whether the root is wrong, empty, or the
    walk was pruned to nothing."""


@dataclass(frozen=True)
class ReadCensus:
    root: str
    rows: tuple[NodeRow, ...]
    defects: tuple[Defect, ...]
    a123_index: A123Index
    limit: int | None = None
    #: Every function dir that hosted at least one dataset node, in sorted order.
    rollup: tuple[FunctionRollup, ...] = ()
    #: Directories carrying a config.json that the walk could not address at all (they have no level,
    #: so they are absent from ``rows``) — counted separately so they cannot vanish.
    unaddressable: int = 0
    #: Node-named directories with NO config.json. They DO become rows (their level is known), and
    #: this is the headline count beside ``unaddressable`` — the two refusals are symmetric and both
    #: must be visible in the first three lines an operator reads.
    configless: int = 0
    #: Directories the walk could not fully read (listing or config.json probe raised). They are
    #: counted here AND appear in the defect list; the count is what makes an I/O failure impossible
    #: to confuse with an absence.
    unreadable_dirs: int = 0
    #: Content-addressed RAW BLOB dirs (``data/raw/<dataset>+<64hex>``) the walk met — the current
    #: layout, recognized through ``cmt.artifact_tree.tree.is_raw_node_dir``. Counted, never a
    #: defect: they are healthy pre-provisioned data, and reporting them as unresolvable addresses is
    #: how 36 of them landed on the list an operator reads before moving single-copy artifacts.
    raw_blob_dirs: int = 0
    #: Nodes carrying a LIVE build claim (``.lock/`` with a fresh heartbeat). A liveness fact, not a
    #: defect — and the evidence a mover needs, because renaming a node a worker is writing into
    #: leaves a tree that reads complete and is not.
    active_claims: int = 0
    #: ``{token: n}`` for node-named directories whose token resolves to no registered level and
    #: which carry no config.json — the THIRD refusal (:data:`UNREGISTERED_LEVEL`). Reported as its
    #: own aggregate as well as per-node, because the operator's question on a 116k-node tree is
    #: "which kinds are in this tree that current law cannot address", and that is a token list.
    unregistered_level_tokens: dict[str, int] = field(default_factory=dict)
    #: ``{token: n}`` for directories whose name CLAIMS an address that does not parse and which
    #: carry no config.json — the FOURTH refusal (:data:`ADDRESS_SHAPED`). Same disclosure duty as
    #: ``unregistered_level_tokens``, one rung over: the operator's question is "what is in this tree
    #: that current law cannot address", and a 64-hex zone answers it as surely as an unknown token.
    address_shaped_tokens: dict[str, int] = field(default_factory=dict)
    #: The DISPOSITION partition: ``{bucket: n}`` over every directory the walk yielded. It is what
    #: makes the refusal set exhaustive by construction rather than by enumeration — see
    #: :func:`disposition_of` — and :attr:`walked` is the total it must sum to.
    dispositions: dict[str, int] = field(default_factory=dict)
    #: The number of directories the walk yielded. The accounted-for total: a run in which
    #: ``sum(dispositions.values()) != walked`` never returns (:class:`CensusUnaccounted`).
    walked: int = 0
    #: ``{level: n}`` for nodes whose level has no public validator, so the schema arm of the
    #: readability check did not run on them. The limits of what this census certified, stated.
    unvalidated_levels: dict[str, int] = field(default_factory=dict)
    #: ``{level: n}`` for nodes whose level has no registered slug builder (``expand.slug_for``
    #: returns None — measured: ``checkpoint`` and ``prepare``), so the slug zone of the
    #: rebuildable-name check was carried off the directory's own name instead of derived. For those
    #: nodes the check DEGRADES to the hash-only comparison this instrument exists to replace. The
    #: other half of the same disclosure duty ``unvalidated_levels`` discharges: a green run must
    #: state which of the five properties it actually tested, on which rungs.
    unslugged_levels: dict[str, int] = field(default_factory=dict)

    def counts_by_kind(self) -> dict[str, int]:
        return dict(sorted(Counter(r.kind for r in self.rows).items()))

    def defect_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(d.reason for d in self.defects).items()))

    def membership_counts(self) -> dict[str, int]:
        """The headline counts, at DATASET-node granularity (the granularity membership has)."""
        tally = Counter(r.a123 for r in self.rows if r.kind == "dataset")
        return {A123: tally[A123], NON_A123: tally[NON_A123], UNDECIDABLE: tally[UNDECIDABLE]}

    def mixed_functions(self) -> tuple[str, ...]:
        return tuple(r.function for r in self.rollup if r.mixed)

    def as_dict(self) -> dict[str, Any]:
        return {
            "generated_by": "cmt.instruments.read_census",
            "root": self.root,
            "limit": self.limit,
            "visited": len(self.rows),
            "unaddressable_dirs": self.unaddressable,
            "configless_node_dirs": self.configless,
            "unreadable_dirs": self.unreadable_dirs,
            "raw_blob_dirs": self.raw_blob_dirs,
            "active_claims": self.active_claims,
            "claimed_nodes": [r.path for r in self.rows if r.claim_active],
            "unregistered_level_tokens": self.unregistered_level_tokens,
            "address_shaped_tokens": self.address_shaped_tokens,
            "walked_dirs": self.walked,
            "dispositions": self.dispositions,
            "unvalidated_levels": self.unvalidated_levels,
            "unslugged_levels": self.unslugged_levels,
            "healthy": sum(1 for r in self.rows if r.healthy),
            "counts_by_kind": self.counts_by_kind(),
            "defect_counts_by_reason": self.defect_counts(),
            # COMPLETE, never sampled — a truncated defect list is how "some nodes are broken" reads
            # as "the tree is fine".
            "defects": [d.as_dict() for d in self.defects],
            "a123": {
                "rule": A123_RULE,
                "specs": list(self.a123_index.specs),
                "spec_failures": [
                    {"spec": name, "error": err} for name, err in self.a123_index.failures
                ],
                # Held, not broken — and visible, so the outstanding precondition is a fact of the
                # report rather than something a reader has to open sweeps/ to discover.
                "gated_specs": [
                    {"spec": name, "gate": why} for name, why in self.a123_index.gated
                ],
                "index_complete": self.a123_index.complete,
                "index_pairs": len(self.a123_index.pairs),
                # The provenance of the index, not just its inventory: a spec whose CONTENT changed
                # leaves the ``specs`` name list identical, and the whole corpus rides on it.
                "spec_digests": {name: digest for name, digest in self.a123_index.digests},
                "dataset_counts": self.membership_counts(),
                "function_rollup": [r.as_dict() for r in self.rollup],
                "mixed_functions": list(self.mixed_functions()),
            },
            "nodes": [r.as_dict() for r in self.rows],
        }


# --------------------------------------------------------------------------------------------------
# The five per-node checks
# --------------------------------------------------------------------------------------------------


def config_of(visit: NodeVisit) -> tuple[dict[str, Any] | None, tuple[str, str]]:
    """``(config, (reason, detail))`` — the config, or ``None`` with the named reason it is missing.

    NOT named ``read_config``: that symbol is the artifact-tree JSON read keystone
    (``cmt.artifact_tree.tree.read_config``), and a second definition of the name — even a wrapper —
    is exactly the re-spelling its fence exists to refuse. The read itself routes through
    ``NodeVisit.read_config``, the traversal home's own reader."""
    try:
        return visit.read_config(), ("", "")
    except TraversalError as exc:
        return None, (CONFIG_UNREADABLE, str(exc))


def config_readability(level: str, cfg: dict[str, Any]) -> tuple[str, str]:
    """``(reason, detail)`` for "can the live materializer READ this config"; ``("", "")`` when it can.

    The legacy-schema arm is checked FIRST and named separately from the generic refusal, because the
    two have different repairs: a legacy-keyed node needs the §1.2 block rename run over it, while a
    generically-refused one needs a human to read the validator's complaint."""
    legacy = sorted(k for k in LEGACY_BLOCK_KEYS if k in cfg)
    if legacy:
        return (
            LEGACY_CONFIG_SCHEMA,
            f"config carries retired block key(s) {legacy}; the live materializer refuses them "
            f"(the §1.2 rename is trigger_poisoning / target_poisoning / poison_composition)",
        )
    try:
        store = materialize_level_config(level, cfg)
    except Exception as exc:  # noqa: BLE001 — any refusal is a finding, never a crash
        return CONFIG_REFUSED, f"materializer: {type(exc).__name__}: {exc}"
    validator = LEVEL_VALIDATORS.get(level)
    if validator is None:
        return NO_VALIDATOR, f"level {level!r} has no public validator in cmt.config_levels"
    try:
        validator(store)
    except Exception as exc:  # noqa: BLE001
        return CONFIG_REFUSED, f"validator: {type(exc).__name__}: {exc}"
    return "", ""


def address_rebuildability(
    visit: NodeVisit, cfg: dict[str, Any]
) -> tuple[str, str, Address | None]:
    """``(reason, detail, rebuilt)`` for "does this node's own config recompute its own address".

    Routed through the migration's ``target_address`` under the identity spec, so the census and the
    migration agree on what an address IS by construction — a second recomputation here could
    disagree with the live builder and would then certify the wrong thing, which is the failure
    mode this whole instrument exists to end.

    The recomputed :class:`Address` is RETURNED, not just judged, because three separate answers
    read it — the byte-equality verdict here, the identity-zone test the a123 column gates on, and
    the ``slug_derived`` disclosure — and recomputing it per question is how two of them come to
    disagree. ``None`` means the recomputation itself raised."""
    try:
        rebuilt_address = target_address(visit, IDENTITY_SPEC, cfg)
    except Exception as exc:  # noqa: BLE001
        return NOT_REBUILDABLE, f"address recomputation raised {type(exc).__name__}: {exc}", None
    rebuilt = rebuilt_address.name
    if rebuilt != visit.name:
        return (
            NOT_REBUILDABLE,
            f"on disk {visit.name!r}, live builder {rebuilt!r} — Node.ensure resolves the FULL "
            f"name, so nothing dedups onto this node",
            rebuilt_address,
        )
    return "", "", rebuilt_address


def token_mintability(visit: NodeVisit, cfg: dict[str, Any]) -> tuple[str, str]:
    """``(reason, detail)`` for "could a live producer ever have minted this directory's TOKEN".

    The token is the one name zone the address recomputation cannot rebuild: ``tree.node_name`` is
    called with the dir TOKEN because a parameterized token is not recoverable from the level name,
    so an identity-spec recomputation compares that zone against itself and any typo'd or retired
    discriminator passes (``level_of_token`` resolves anything matching ``<level>_<suffix>``).

    A token is mintable when it is the BARE level name, or a registered defense dir token (read from
    the emits vocabulary home, which is where §4.2 put them), or ``<level>_<discriminator>`` whose
    discriminator is a string VALUE in the node's own config — which is how every live producer of a
    parameterized token derives it (``score_io.scoring_dir_kind`` off ``mode``, the scan kind's
    ``dir_kind_deriver`` off ``surface``). Anything else names a directory nothing builds."""
    if visit.token == visit.level or visit.token in DEFENSE_DIR_TOKENS:
        return "", ""
    discriminator = visit.token[len(visit.level) + 1:]
    values = {v for v in cfg.values() if isinstance(v, str)}
    if discriminator and discriminator in values:
        return "", ""
    return (
        TOKEN_NOT_MINTABLE,
        f"token {visit.token!r} resolves to level {visit.level!r} by the "
        f"'<level>_<discriminator>' rule, but {discriminator!r} is not a value in this node's own "
        f"config — every live producer reads a parameterized token's discriminator off the config "
        f"it addresses, so no producer mints this name",
    )


def lineage_defect(visit: NodeVisit, root: Path, readable: AbstractSet[Path]) -> tuple[str, str]:
    """``(reason, detail)`` for "is every node-named ancestor of this node a readable node".

    Two ways to be an orphan, and both are reported under one reason because the operator's move is
    the same (find the parent rung): an ancestor directory that WEARS a node name but is not a
    readable node, and a non-root-level node with no node ancestor at all.

    **``readable`` means the config PARSED**, not merely that a ``config.json`` file is present. The
    reason string below promises exactly that ("missing/unparseable config.json"), and a set built
    from the name-and-file tests alone delivered only the missing half: a child of a node whose
    config was corrupt came back fully HEALTHY with ``lineage_ok=True`` — the census certifying a
    property it did not test, which is the one failure mode this instrument exists to end. The set
    is therefore accumulated AS the nodes are read, which the parent-before-children walk order makes
    exact: every node-named ancestor of a node has already been judged when the node is reached."""
    ancestors = 0
    current = visit.path.parent
    # STRICTLY BELOW the root: the census may be pointed at a subtree, and a root that happens to
    # carry a node name (``…/function+abc123/``) is not a finding about the nodes inside it. Walking
    # into it would report every node in a legitimately-scoped run as an orphan.
    while current != root and current != current.parent:
        if parse_node_name(current.name) is not None:
            if current not in readable:
                return (
                    ORPHANED,
                    f"ancestor {current.name!r} carries a node name but is not a readable node "
                    f"(missing/unparseable config.json, or an unregistered level token)",
                )
            ancestors += 1
        elif address_claim_token(current.name) is not None:
            # An ancestor that CLAIMS an address current law cannot parse is a rung nothing can
            # address — precisely the "wears a node name but is not a readable node" case this
            # docstring names, reached at a hash width the exact parse cannot see. Certifying
            # ``lineage_ok=True`` THROUGH it issued the intact-lineage certificate over a chain
            # whose dataset rung is unaddressable. NO carve-out for raw blobs: a blob hosts no
            # nodes by definition, so a node chain found INSIDE one is a finding about the tree
            # — the first spelling here carved blobs out and certified exactly that chain as
            # fully healthy, planning its dataset for relocation out of ``data/raw``.
            return (
                ORPHANED,
                f"ancestor {current.name!r} CLAIMS an address (token+…) that does not parse "
                f"under current law — the rung between this node and the tree root is "
                f"unaddressable, so this node's lineage cannot be certified intact",
            )
        current = current.parent
    # A root that is ITSELF a node dir is the missing ancestor, out of scope rather than absent: the
    # operator scoped the run to it. Without this the per-function spot-check — the first thing
    # anyone reaches for — would report its whole subtree as orphaned.
    scoped_to_a_node = parse_node_name(root.name) is not None
    if ancestors == 0 and not scoped_to_a_node and visit.level not in ROOT_LEVELS:
        return (
            ORPHANED,
            f"a {visit.level!r} node has no node ancestor under {root}; only "
            f"{sorted(ROOT_LEVELS)} levels sit at a tree root",
        )
    return "", ""


def done_state(visit: NodeVisit) -> tuple[bool, bool, tuple[str, str]]:
    """``(present, parses, (reason, detail))`` for the node's ``done.json``.

    Read through ``artifact_tree.tree`` (``is_done`` is the single completeness signal, ``read_done``
    the single reader) rather than a hand-spelled path join."""
    if not tree.is_done(visit.path):
        return False, False, (DONE_ABSENT, "no done.json — the node is incomplete or was interrupted")
    try:
        tree.read_done(visit.path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return True, False, (DONE_CORRUPT, f"{type(exc).__name__}: {exc}")
    return True, True, ("", "")


# --------------------------------------------------------------------------------------------------
# The run
# --------------------------------------------------------------------------------------------------


def identity_verified(visit: NodeVisit, rebuilt: Address | None) -> bool:
    """Whether this node's HASH zone is the one the live builder computes from its own config.

    NOT the same question as :func:`address_rebuildability`'s: a stale SLUG leaves the hash zone
    intact, and the ratified rule is that a slug drift must not move a node between a123 classes.
    A stale HASH zone is the opposite case — the pair key read off that directory is a name the
    census has itself just refused, so any verdict derived from it is a guess."""
    return rebuilt is not None and _hash_zone(rebuilt.name) == visit.hash


def _verify_off_walk(path: Path) -> bool:
    """Verify the hash zone of a node directory the WALK never yielded.

    :func:`walk_candidates` starts STRICTLY BELOW its root, so a run scoped to a ``function+`` dir —
    the per-function spot-check, the first thing an operator reaches for — never visits the node its
    datasets' pair keys are keyed on. Without this the a123 column would go all-UNDECIDABLE on
    exactly that run. Routed through the traversal home's own candidate construction
    (``candidate_of``), never a second set of node tests."""
    visit = candidate_of(path).as_visit()
    if visit is None:
        return False
    try:
        cfg = visit.read_config()
    except TraversalError:
        return False
    _reason, _detail, rebuilt = address_rebuildability(visit, cfg)
    return identity_verified(visit, rebuilt)


def _membership_of_dataset(
    visit: NodeVisit, index: A123Index, verified: dict[Path, bool]
) -> str:
    """The a123 class of one DATASET node — the granularity membership actually has.

    ``verified`` maps a node path to whether its hash zone was confirmed to rebuild from its own
    config. BOTH zones of the pair key must be verified: classifying off a zone the census has just
    refused is exactly the misclassification the hash-zone rule exists to prevent, arrived at from
    the other side. On the production corpus this is not hypothetical — a stranded node's on-disk
    hash is the OLD one, absent from the live-expander index, so reading the name would label
    precisely the stranded a123 datasets ``non-a123``."""
    if not verified.get(visit.path, False):
        return UNDECIDABLE  # this node's own hash zone is a name, not a verified identity
    try:
        function_dir = nav.function_dir_of(visit.path)
    except ValueError:
        return UNDECIDABLE  # no function ancestor: the pair key does not exist
    parsed = parse_node_name(function_dir.name)
    if parsed is None:
        return UNDECIDABLE
    if function_dir not in verified:
        verified[function_dir] = _verify_off_walk(function_dir)
    if not verified[function_dir]:
        return UNDECIDABLE
    if (parsed[2], visit.hash) in index.pairs:
        return A123
    return NON_A123 if index.complete else UNDECIDABLE


def run_read_census(
    root: Path,
    *,
    limit: int | None = None,
    a123_index: A123Index | None = None,
) -> ReadCensus:
    """Walk ``root`` and answer the five readability questions plus the a123 column, per node.

    ``limit`` caps the number of NODES visited (a smoke run); it is recorded in the report so a
    partial census can never be mistaken for a full one. Raises :class:`VacuousCensus` when the walk
    visits nothing at all."""
    index = a123_index if a123_index is not None else build_a123_index(a123_spec_paths())

    candidates: list[DirCandidate] = list(walk_candidates(root))
    # Accumulated AS the walk is read, never precomputed from the name-and-file tests: "readable"
    # must mean the config PARSED, which is only known once it has been read. Parent-before-children
    # yield order makes the accumulation exact for every lineage question asked of it.
    readable: set[Path] = set()

    rows: list[NodeRow] = []
    defects: list[Defect] = []
    unaddressable = 0
    configless = 0
    unreadable_dirs = 0
    raw_blobs = 0
    active_claims = 0
    # dataset node path -> its class, so a descendant INHERITS rather than re-deriving (and so the
    # inheritance cannot disagree with the dataset row the report prints).
    dataset_class: dict[Path, str] = {}
    # function IDENTITY (hash zone) -> tally, and -> every directory name carrying it. Keyed on the
    # identity zone rather than the name, so a slug drift cannot split one function into two rows
    # and hide a MIXED one behind two unmixed halves.
    rollup: dict[str, Counter[str]] = {}
    rollup_names: dict[str, set[str]] = {}
    unvalidated: Counter[str] = Counter()
    unslugged: Counter[str] = Counter()
    unregistered: Counter[str] = Counter()
    address_shaped: Counter[str] = Counter()
    # The PARTITION over everything the walk yielded. Every candidate increments exactly one bucket,
    # and the run refuses to return a verdict unless the buckets sum to the walk (CensusUnaccounted).
    dispositions: Counter[str] = Counter()
    # node path -> "its hash zone rebuilt from its own config". The a123 pair key reads BOTH zones
    # out of this, so a zone the census refused can never become a verdict.
    verified: dict[Path, bool] = {}

    for position, candidate in enumerate(candidates):
        rel = str(candidate.path.relative_to(root))
        visit = candidate.addressed_visit()
        if visit is not None and limit is not None and len(rows) >= limit:
            # The limit stops the CENSUS, not the ACCOUNTING: everything from here on is disclosed
            # as unvisited rather than dropped, so the buckets still sum to the walk and a partial
            # run cannot be mistaken for a complete one by its own arithmetic.
            dispositions[DISPOSITION_LIMIT_SKIPPED] += len(candidates) - position
            break
        # The ONE chain. The bucket is decided once, here, and every disclosure below DISPATCHES on
        # it rather than re-asking the same questions in the same order: a second if/elif chain is
        # what let the histogram and the defect list disagree completely while ``check_accounted``
        # (which only sums the buckets) stayed green — the structural guarantee covering the
        # accounting and not the disclosure the claim is about.
        disposition = disposition_of(candidate)
        dispositions[disposition] += 1
        if candidate.unreadable:
            # An I/O failure is a FINDING, never an absence. Counted before anything else so that a
            # directory whose subtree could not be read cannot leave the report in silence,
            # whatever it turns out to be by name.
            unreadable_dirs += 1
        if visit is None:
            if disposition == UNADDRESSABLE:
                # A directory holding a config.json that no level can address. It has no level, so it
                # cannot become a row — but it is a finding, and silence here is the whole defect.
                unaddressable += 1
                detail = (
                    "carries config.json but the directory name does not parse as "
                    "token+[slug+]hash, or its token resolves to no registered level"
                )
                if tree.is_raw_node_dir(candidate.path):
                    # The most useful fact first: this is a healthy-shaped raw blob wearing one
                    # stray file. Without saying so, the operator reads a generic address defect
                    # and never learns that deleting one config.json restores a healthy blob.
                    detail = (
                        "a config.json INSIDE a directory that otherwise matches the current "
                        "data/raw content-blob layout (cmt.artifact_tree.tree.raw_node_dir) — a "
                        "raw blob carries no config; removing the stray file restores a healthy "
                        "blob. " + detail
                    )
                defects.append(Defect(path=rel, kind="?", reason=UNADDRESSABLE, detail=detail))
            elif disposition == UNREGISTERED_LEVEL:
                # The THIRD refusal: the name parses as a node name, its token is not a registered
                # level, and there is no config.json to make it UNADDRESSABLE either. Live example:
                # cmt/engine/dictionary.py builds dictionary+<slug>+<hash>/ with no config.json.
                # The zone is READ off the candidate, never re-decided: the arm already established
                # that the name parses.
                token = (candidate.parsed or ("", "", ""))[0]
                unregistered[token] += 1
                defects.append(Defect(
                    path=rel,
                    kind="?",
                    reason=UNREGISTERED_LEVEL,
                    detail=(
                        f"the directory name parses as a node name but its token {token!r} resolves "
                        f"to no registered cmt.config_levels level, and there is no config.json — "
                        f"so it is neither a row nor an unaddressable node, and without this "
                        f"refusal a whole node KIND is absent from every count in this report"
                    ),
                ))
            elif disposition == DISPOSITION_RAW_BLOB:
                # CURRENT layout, minted on purpose by cmt.artifact_tree.tree.raw_node_dir — counted
                # so it is visible, and NOT a defect. Reporting these as unresolvable addresses put
                # 36 healthy, pre-provisioned, single-copy raw blobs on the list an operator reads
                # before a move.
                raw_blobs += 1
            elif disposition == ADDRESS_SHAPED:
                # The FOURTH refusal, reached the only way a refusal set can be trusted: it is
                # the arm the disposition partition assigns, not a case someone remembered.
                claimed = address_claim_token(candidate.path.name) or ""
                address_shaped[claimed] += 1
                defects.append(Defect(
                    path=rel,
                    kind="?",
                    reason=ADDRESS_SHAPED,
                    detail=(
                        f"the directory name CLAIMS an address ({claimed!r}+…) but does not "
                        f"parse as token+[slug+]hash under current law, there is no config.json, "
                        f"and it is not one of the content-addressed raw blobs "
                        f"cmt.artifact_tree.tree.raw_node_dir mints — so nothing in the live tree "
                        f"addresses it"
                    ),
                ))
            if candidate.unreadable:
                defects.append(Defect(
                    path=rel, kind="?", reason=DIRECTORY_UNREADABLE,
                    detail=_unreadable_detail(candidate),
                ))
            continue
        if limit is not None and len(rows) >= limit:
            break

        reasons: list[str] = []

        def _defect(reason: str, detail: str, _rel: str = rel, _kind: str = visit.level) -> None:
            reasons.append(reason)
            defects.append(Defect(path=_rel, kind=_kind, reason=reason, detail=detail))

        if candidate.unreadable:
            _defect(DIRECTORY_UNREADABLE, _unreadable_detail(candidate))

        config_readable = False
        rebuildable = False
        if not candidate.has_config:
            # The SYMMETRIC refusal to UNADDRESSABLE, and the one that used to be discarded: a
            # directory that addresses a registered level and carries no config at all. It IS a row
            # (its level is known), so a whole rung can no longer vanish from the counts.
            configless += 1
            _defect(CONFIG_ABSENT, (
                "the directory name addresses a registered level but there is no config.json — "
                "Node.ensure creates the directory BEFORE writing the config, so this is what an "
                "interrupted run leaves; nothing can read, rebuild or dedup onto this node"
            ))
        else:
            cfg, (reason, detail) = config_of(visit)
            if cfg is None:
                _defect(reason, detail)
            else:
                # READABLE means the config PARSED. Recorded here, before any schema judgement, so
                # that a legacy-schema node (which parses) still anchors its children's lineage
                # while a corrupt one (which does not) no longer certifies theirs.
                readable.add(visit.path)
                reason, detail = config_readability(visit.level, cfg)
                if reason == NO_VALIDATOR:
                    # The materializer READ it; only the schema arm could not run. Aggregated, never
                    # buried in the loud list — see NO_VALIDATOR.
                    unvalidated[visit.level] += 1
                    config_readable = True
                elif reason:
                    _defect(reason, detail)
                else:
                    config_readable = True
                reason, detail = token_mintability(visit, cfg)
                if reason:
                    _defect(reason, detail)
                reason, detail, rebuilt = address_rebuildability(visit, cfg)
                if reason:
                    _defect(reason, detail)
                else:
                    rebuildable = True
                if rebuilt is not None and not rebuilt.slug_derived:
                    # The slug zone was carried off the directory's own name, so the byte-equality
                    # check compared it against itself. Aggregated beside unvalidated_levels, never a
                    # per-node defect: the gap is in the CHECKER (no builder registered for the
                    # level), not in the node.
                    unslugged[visit.level] += 1
                verified[visit.path] = identity_verified(visit, rebuilt)

        reason, detail = lineage_defect(visit, root, readable)
        lineage_ok = not reason
        if reason:
            _defect(reason, detail)

        done_present, done_parses, (reason, detail) = done_state(visit)
        if reason:
            _defect(reason, detail)

        # Asked through the claiming home's own read-only predicate, never a hand-spelled
        # ``.lock`` test: staleness is a heartbeat rule that lives with ``claim``.
        claim_active = tree.has_live_claim(visit.path)
        if claim_active:
            active_claims += 1

        membership = _classify(visit, index, dataset_class, verified)
        if visit.level == "dataset":
            dataset_class[visit.path] = membership
            key, function_name = _rollup_key(visit.path)
            rollup.setdefault(key, Counter())[membership] += 1
            rollup_names.setdefault(key, set()).add(function_name)

        rows.append(NodeRow(
            path=rel,
            name=visit.name,
            kind=visit.level,
            token=visit.token,
            address_parses=True,
            config_readable=config_readable,
            address_rebuildable=rebuildable,
            lineage_ok=lineage_ok,
            done_present=done_present,
            done_parses=done_parses,
            a123=membership,
            reasons=tuple(reasons),
            claim_active=claim_active,
        ))

    check_accounted(len(candidates), dispositions, root)

    if not rows:
        raise VacuousCensus(
            f"the read-side census visited ZERO nodes under {root} — an empty census is not a pass. "
            f"({len(candidates)} directories walked, {unaddressable} of them carrying an "
            f"unaddressable config.json.)"
        )

    return ReadCensus(
        root=str(root),
        rows=tuple(rows),
        defects=tuple(defects),
        a123_index=index,
        limit=limit,
        rollup=tuple(sorted(
            (
                FunctionRollup(
                    function=min(rollup_names[key]),
                    a123=tally[A123],
                    non_a123=tally[NON_A123],
                    undecidable=tally[UNDECIDABLE],
                    identity=key,
                    names=tuple(sorted(rollup_names[key])),
                )
                for key, tally in rollup.items()
            ),
            key=lambda r: r.function,
        )),
        unaddressable=unaddressable,
        configless=configless,
        unreadable_dirs=unreadable_dirs,
        raw_blob_dirs=raw_blobs,
        active_claims=active_claims,
        unregistered_level_tokens=dict(sorted(unregistered.items())),
        address_shaped_tokens=dict(sorted(address_shaped.items())),
        dispositions=dict(sorted(dispositions.items())),
        walked=len(candidates),
        unvalidated_levels=dict(sorted(unvalidated.items())),
        unslugged_levels=dict(sorted(unslugged.items())),
    )


def _rollup_key(dataset_path: Path) -> tuple[str, str]:
    """``(rollup key, function directory name)`` for a dataset node.

    The key is the function dir's 12-hex IDENTITY zone whenever it has one, so two directory names
    carrying one identity tally into ONE row. A function dir whose name does not parse has no
    identity zone and can only be keyed on its name — which is stated as the key rather than
    silently pooled with the others."""
    try:
        function_dir = nav.function_dir_of(dataset_path)
    except ValueError:
        return "", "(no function+ ancestor)"
    parsed = parse_node_name(function_dir.name)
    return (parsed[2] if parsed is not None else function_dir.name), function_dir.name


def _unreadable_detail(candidate: DirCandidate) -> str:
    if candidate.listing_error:
        return (
            f"the directory could not be listed ({candidate.listing_error}) — its whole subtree is "
            f"UNCENSUSED, so no count, row or defect below this path can be read as evidence of "
            f"anything; an unlistable directory is not an empty one"
        )
    return (
        f"the config.json probe could not be answered ({candidate.config_error}) — this node's "
        f"readability was never tested, and 'no config.json' would have been a guess"
    )


def _classify(
    visit: NodeVisit,
    index: A123Index,
    dataset_class: dict[Path, str],
    verified: dict[Path, bool],
) -> str:
    """The a123 column for ANY node: derived for a dataset, inherited below one, undecidable above."""
    if visit.level == "dataset":
        return _membership_of_dataset(visit, index, verified)
    try:
        dataset_dir = nav.nearest_dataset_dir(visit.path)
    except ValueError:
        # Above the dataset rung (a function node, a prepare node): membership is a dataset-level
        # property, so there is no answer here — and a guess would be the thing the bucket exists to
        # prevent.
        return UNDECIDABLE
    return dataset_class.get(dataset_dir, UNDECIDABLE)


# --------------------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------------------


def format_read_census(census: ReadCensus) -> str:
    """The operator's read: counts, then the COMPLETE defect list. Never a sample."""
    lines = [
        f"read-side census of {census.root}",
        f"  visited {len(census.rows)} node(s)"
        + (f" (LIMIT {census.limit} — PARTIAL run)" if census.limit is not None else "")
        # The SECOND way this census is partial, said in the same breath as the first. An unlistable
        # directory takes its whole subtree out of the report, so the run covers less than the tree
        # exactly as a --limit run does; printing one as PARTIAL and the other as a count is how a
        # reader (and, until the plan gated on it, a downstream operation) came to treat them
        # differently.
        + (
            f" (PARTIAL run — {census.unreadable_dirs} unreadable director(ies): their subtrees "
            "were never visited)"
            if census.unreadable_dirs
            else ""
        ),
        f"  healthy {sum(1 for r in census.rows if r.healthy)}, "
        f"defective {sum(1 for r in census.rows if not r.healthy)}, "
        f"unaddressable dirs {census.unaddressable}, "
        f"config-less node dirs {census.configless}, "
        f"unreadable dirs {census.unreadable_dirs}",
        "  by kind: "
        + ", ".join(f"{k}={v}" for k, v in census.counts_by_kind().items()),
    ]
    # The accounted-for total, printed where the counts are read: every directory the walk yielded
    # is in exactly one bucket, and the run would not have returned if they did not sum.
    lines.append(
        f"  accounted for {sum(census.dispositions.values())}/{census.walked} walked director(ies): "
        + ", ".join(f"{k}={v}" for k, v in census.dispositions.items())
    )
    if census.raw_blob_dirs:
        # Stated as the CURRENT layout it is, in the same breath as the refusals, so an operator
        # reading the counts cannot mistake a healthy pre-provisioned blob for an orphaned address.
        lines.append(
            f"  content-addressed raw data blobs (data/raw/<name>+<64hex>, minted by "
            f"cmt.artifact_tree.tree.raw_node_dir — healthy, NOT a defect): {census.raw_blob_dirs}"
        )
    if census.active_claims:
        # The liveness reading, printed where the verdict is read: a move planned over a live claim
        # is a move out from under a running worker.
        lines.append(
            f"  LIVE BUILD CLAIMS: {census.active_claims} node(s) are being written RIGHT NOW "
            "(.lock with a fresh heartbeat) — drain the fleet before moving anything"
        )
    if census.address_shaped_tokens:
        # The fourth refusal, stated beside the third: a name that CLAIMS an address current law
        # cannot parse is a directory something once addressed and nothing now can.
        lines.append(
            "  dirs CLAIMING an unparseable address (absent from counts_by_kind): "
            + ", ".join(f"{k}={v}" for k, v in census.address_shaped_tokens.items())
        )
    if census.unregistered_level_tokens:
        # The third refusal, stated where the counts are read: a node-named directory whose token no
        # registered level claims is a KIND this census cannot address, and an operator must be able
        # to tell that from a kind that is simply not in the tree.
        lines.append(
            "  node-named dirs of UNREGISTERED levels (absent from counts_by_kind): "
            + ", ".join(f"{k}={v}" for k, v in census.unregistered_level_tokens.items())
        )
    if census.unvalidated_levels:
        # The limits of what this run certified, stated where the operator reads the verdict —
        # a level with no validator was NOT schema-checked, and a green run must say so.
        lines.append(
            "  NOT schema-checked (no registered validator): "
            + ", ".join(f"{k}={v}" for k, v in census.unvalidated_levels.items())
        )
    if census.unslugged_levels:
        # The other half of the same duty: with no registered slug builder the rebuildable-name
        # check compared the slug zone against itself, i.e. it degraded to a hash comparison.
        lines.append(
            "  slug zone NOT rebuilt (no registered slug builder — the check degrades to "
            "hash-only): "
            + ", ".join(f"{k}={v}" for k, v in census.unslugged_levels.items())
        )
    counts = census.membership_counts()
    lines.append(
        f"  a123 (dataset nodes): {counts[A123]} a123, {counts[NON_A123]} non-a123, "
        f"{counts[UNDECIDABLE]} undecidable"
        + ("" if census.a123_index.complete else "  [INDEX INCOMPLETE]")
    )
    for name, digest in census.a123_index.digests:
        # The index's PROVENANCE, beside the counts it produced: a reader (and the audit) can tell
        # which bytes this classification came from, which a spec-name list cannot say.
        lines.append(f"    a123 spec {name} sha256 {digest[:12]}…")
    for name, err in census.a123_index.failures:
        lines.append(f"    a123 spec FAILED to expand: {name}: {err}")
    for name, why in census.a123_index.gated:
        # Not a defect and not a gap: an inert spec claims no node. Printed so the gate is a
        # standing, visible item rather than a surprise the next launcher discovers.
        lines.append(f"    a123 spec GATED (inert, claims no node): {name}: {why}")
    mixed = census.mixed_functions()
    if mixed:
        lines.append(f"  MIXED function identities (both classes present): {len(mixed)}")
        by_name = {r.function: r for r in census.rollup}
        for name in mixed:
            row = by_name[name]
            lines.append(f"    {name}" + (
                f"  [identity {row.identity} also spelled {list(row.names[1:])}]"
                if len(row.names) > 1 else ""
            ))
    if not census.defects:
        lines.append("  no defects")
        return "\n".join(lines)
    lines.append("  defects by reason:")
    for reason, count in sorted(census.defect_counts().items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"    {count:6d}  {reason}")
    lines.append(f"  ALL {len(census.defects)} defect(s):")
    for defect in census.defects:
        lines.append(f"    [{defect.reason}] {defect.path}")
        lines.append(f"            {defect.detail}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """The operator entry point. Exit codes are the machine-readable contract of a run whose output
    decides physical moves, so a CRASH must not be able to collide with one of them:

    * ``0`` — every visited node is clean, and the report, if requested, is on disk;
    * ``1`` — defects were found, and the report, if requested, is on disk;
    * ``2`` — the run could not be performed at all (a vacuous walk, an unlistable root);
    * ``3`` — the census raised. Previously this exited 1 with empty stdout and no report file, so a
      shell or cron caller could not tell a crashed run from a run that found defects;
    * ``4`` — the census COMPLETED but its verdict could not be delivered: the report could not be
      written (an undeletable/undirectory ``--out``, a full or read-only filesystem, a mkdir that
      raised). Codes 0 and 1 both PROMISE the report file, so the failure to produce it cannot be
      reported as either — and it must not be reported as 3 either, because the tree WAS censused
      and the crash arm's message ("nothing was censused") would be false. This was the last piece
      of :func:`main` outside a handler: any raise from ``--out`` escaped uncaught and the process
      exited 1, so a CLEAN tree became "defects found" with no report to read.
    """
    ap = argparse.ArgumentParser(prog="python -m cmt.instruments.read_census")
    ap.add_argument("root", type=Path, help="the artifact tree root to census")
    ap.add_argument("--out", type=Path, default=None, help="write the JSON report here")
    ap.add_argument(
        "--limit", "--sample", dest="limit", type=int, default=None,
        help="visit at most N nodes (a SMOKE run; recorded in the report as a partial census)",
    )
    args = ap.parse_args(argv)

    try:
        census = run_read_census(args.root, limit=args.limit)
    except VacuousCensus as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except TraversalError as exc:
        # A stated refusal of the walk (an unlistable root). The run did not happen; it did not find
        # a clean tree and it did not find defects.
        print(f"ERROR: the census could not be performed: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 — a crash gets its OWN code, never a verdict's
        traceback.print_exc()
        print(
            f"ERROR: the census RAISED and did not complete ({type(exc).__name__}: {exc}). This is "
            "exit 3, not exit 1: nothing was censused, so no verdict about the tree was reached.",
            file=sys.stderr,
        )
        return 3

    try:
        print(format_read_census(census))
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(
                json.dumps(census.as_dict(), indent=2, sort_keys=False), encoding="utf-8"
            )
            print(f"\nreport: {args.out}")
    except Exception as exc:  # noqa: BLE001 — the verdict is undeliverable; it is not a verdict
        traceback.print_exc()
        print(
            f"ERROR: the census completed but its report could not be delivered "
            f"({type(exc).__name__}: {exc}). This is exit 4: exit 0 and exit 1 both promise the "
            "report file, so neither may be returned when it is not there.",
            file=sys.stderr,
        )
        return 4
    return 1 if census.defects else 0


if __name__ == "__main__":
    raise SystemExit(main())
