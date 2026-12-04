"""Arbitrary-depth artifact-tree traversal + address recomputation (TRANSITION.md §5.2 defect 2).

The predecessor's ``build_target_map`` (``scripts/migrate_output_tree.py:190-215``) was hardcoded
TWO LEVELS deep — ``function+/dataset+`` only — with the dataset slug read at token INDEX 2 and the
retired forms matched as literal ``commutingphrase`` / ``fixedphrase`` strings. Everything below the
dataset was invisible to it. But ``interp`` / ``causal`` / ``defense`` / ``probe`` nodes are hashed
levels nested under ``training+/epoch-N/<group>/``, so a renamed parent would have carried
UNMIGRATED children to addresses the new expander never computes — silent GPU re-runs plus invisible
garbage.

This module replaces that with a level-driven walk:

* a directory is a NODE iff its name parses as ``<token>+[<slug>+]<12-hex>`` AND ``<token>`` resolves
  to a registered ``config_levels.LEVELS`` entry AND it carries a ``config.json``;
* everything else is either an INTERIOR rung the walk descends through transparently (``epoch-N/``,
  the ``artifact_tree.nav`` group dirs) or a PAYLOAD directory it never enters (``backdoor/``,
  ``test/``, ``filler/``, ``full/``, ``row-*``, ``.lock/``) — payload is a POSITION, not a name, so
  the owning parent kind is half the test (:data:`PAYLOAD_OWNERS`).

Nothing here knows what a trigger form is. The only schema-specific knowledge in the whole tool is
the :mod:`~cmt.instruments.tree_migration.spec` table.

**Addresses are recomputed with master's OWN materializer and hasher, never hand-rolled JSON** —
:func:`cmt.artifact_tree.tree.node_name` over the per-level ``config_levels.materialize_*``
composition. That is the single most important rule in §5.2: the migration must not invent an address
the live expander would not produce. Note ``node_name`` is called with the node's dir TOKEN, not its
level name, because that is exactly what the live producers do
(``cmt/sweep/runner.py:376``, ``cmt/score_io.py:51``) — re-deriving it from the level would silently
disagree with the tree for every parameterized token (``scan_train``, ``defense_<contract>``,
``scoring_plant``).
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cmt import config_levels, tuning
from cmt.artifact_tree import checkpoint, nav, tree
from cmt.emits import DEFENSE_DIR_TOKENS

from cmt.instruments.tree_migration.spec import MigrationSpec

# ``config.content_hash`` is a 12-hex truncated sha256 (``cmt/config.py:151``); the params slug is the
# optional middle zone (``tree.node_name``: ``level+params+hash`` or ``level+hash``).
NODE_NAME_RE = re.compile(r"^(?P<token>[a-z0-9_]+)\+(?:(?P<slug>[^+]*)\+)?(?P<hash>[0-9a-f]{12})$")

# The regenerable payload subdirectories of a dataset node — the ones a REBUILD replaces. Kept
# separate from :data:`PAYLOAD_OWNERS` (which is about traversal) because this one is about mutation.
DATASET_PAYLOAD_SUBDIRS: tuple[str, ...] = ("backdoor", "test", "filler")

#: The pseudo-kind of an ``epoch-N/`` rung — an interior directory that is not a node but that does
#: own payload (``epoch-N/full/`` is a saved model). Read through the checkpoint home's own name test
#: (``checkpoint.is_trained_dir``) rather than re-spelled.
EPOCH_KIND = "epoch-N"

#: The pseudo-kind of an interior GROUP rung (``defenses/``, ``interp/``, ``scans/``, …) — read
#: through the read-side layout home's own name set (``nav.GROUP_DIRS``) rather than re-spelled.
#: A group rung hangs off a node, so a payload dir whose owner set is the permissive one is payload
#: under it too; without this kind the owner-qualified prune stopped pruning ``<group>/full/``, which
#: a name-only prune had always caught.
GROUP_KIND = "group-dir"

#: Every registered level name, as the OWNER set for a payload that hangs off any node.
_NODE_KINDS: frozenset[str] = frozenset(spec.name for spec in config_levels.LEVELS)

# Directories the walk NEVER enters: a node's regenerable/opaque payload — mapped to the parent
# KINDS that actually own them. Everything else is descended into, so a new interior rung (a group
# dir, a deeper epoch nesting) needs no edit here — that generality IS the defect-2 fix. The
# mitigated-payload dir name is READ from its canonical home (``cmt.tuning.MITIGATED_DIR``) rather
# than re-spelled: a token drift there must move this walk with it, and the home's tree-wide fence
# makes an inline copy red.
#
# **The OWNER is half the test, and the missing half pruned a live node.** A payload name is a
# common word, and the same word names legitimate rungs elsewhere in the tree: ``cmt.config``'s
# ``DATA_ROLES`` puts a top-level ``data/filler/`` beside ``data/raw/``, and a name-only match pruned
# it — taking the ``prepare+`` node inside (config.json, done.json, provenance.json, records.jsonl,
# a registered token, a valid 12-hex hash) out of every count, defect and refusal a walker produces.
# A pruned directory leaves no trace at all, so the whole rung was invisible rather than flagged: the
# same silence the refusal taxonomy above exists to end, reached one rung earlier. Qualifying by the
# parent's kind makes "is this a payload" a question about POSITION, which is what it always was.
PAYLOAD_OWNERS: dict[str, frozenset[str]] = {
    **{name: frozenset({"dataset"}) for name in DATASET_PAYLOAD_SUBDIRS},
    # ``backend.save_full_model`` writes ``epoch-N/full/``; ``tuning.mitigated_payload_dir`` writes
    # ``<node>/mitigated/<kind>/``. Both hang off a node or an epoch rung and neither collides with a
    # top-level rung today, so their owner set is the permissive one — precision is spent where a
    # collision is MEASURED, not everywhere.
    "full": _NODE_KINDS | {EPOCH_KIND, GROUP_KIND},
    tuning.MITIGATED_DIR: _NODE_KINDS | {EPOCH_KIND, GROUP_KIND},
}
# (There is deliberately NO bare set of payload NAMES beside this map. Publishing one would hand
# every caller back the exact half-test that pruned a live node — the name without the owner — and a
# second reader spelling the prune that way would be invisible to this module's own tests.)

# The registered level names, longest first, so ``scan_train`` resolves to ``scan`` and not to a
# shorter accidental prefix. Derived from the ``LEVELS`` registry (the taxonomy SSOT), never a
# hand-list — a newly registered level is traversable with no edit here.
_LEVEL_NAMES: tuple[str, ...] = tuple(
    sorted((spec.name for spec in config_levels.LEVELS), key=len, reverse=True)
)


class TraversalError(ValueError):
    """A directory that looks like a node but cannot be read as one."""


def parent_kind(parent: Path) -> str:
    """The KIND of a directory, for the one question :func:`is_payload_dir` asks of a parent.

    A registered level name when the directory ADDRESSES one, :data:`EPOCH_KIND` for an ``epoch-N/``
    rung, :data:`GROUP_KIND` for one of the interior group rungs, and ``""`` for everything else
    (the root, ``data/``). TOTAL by construction: every directory has a kind, and "no kind" is a
    kind rather than a gap.

    **The level is read off the ADDRESS CLAIM, not off a full parse, and the difference is a
    stop-ship.** ``parse_node_name`` is current law's exact shape; a dataset directory whose name
    does not satisfy it — the very class the read-side census exists to DISCLOSE — would otherwise
    have kind ``""``, and its ``backdoor/`` / ``test/`` / ``filler/`` payload would stop being
    payload. The walk then descends into a dataset's regenerable samples, and because the migration
    PLAN is computed from this same prune, payload-interior directories become planned MOVES on
    single-copy production data. A directory that says ``dataset+…`` is positionally a dataset
    whether or not its hash zone parses, so the claim is what the prune must read: an unparseable
    name is a finding ABOUT the node, never a licence to walk into it."""
    claim = address_claim_token(parent.name)
    if claim is not None:
        level = level_of_token(claim)
        if level is not None:
            return level
    if checkpoint.is_trained_dir(parent):
        return EPOCH_KIND
    if parent.name in nav.GROUP_DIRS:
        return GROUP_KIND
    return ""


def is_payload_dir(name: str, parent: Path) -> bool:
    """Whether the walk must NOT descend into a directory of this name AT THIS POSITION.

    ``parent`` is load-bearing, not decoration: a payload name is a common word and the same word
    names live rungs elsewhere (``data/filler/`` beside ``data/raw/``), so a name-only test prunes
    them — silently, because a pruned directory produces no row, no count and no refusal. Dot-dirs
    and ``row-*`` need no owner: they are payload wherever they appear."""
    if name.startswith(".") or name.startswith("row-"):
        return True
    owners = PAYLOAD_OWNERS.get(name)
    return owners is not None and parent_kind(parent) in owners


def level_of_token(token: str) -> str | None:
    """The registered level a directory TOKEN belongs to, or ``None`` for an unknown token.

    A token is either a level name (``dataset``, ``interp``) or a level name plus a discriminator
    suffix (``scan_train`` -> ``scan``, ``scoring_plant`` -> ``scoring``) — the
    one-``LevelSpec``-to-many-dirs pattern ``cmt/sweep/runner.py:322-336`` builds and
    ``cmt/score_io.py`` parses. Matched longest-first against the ``LEVELS`` registry.

    **THE DEFENSE FAMILY IS AN EXPLICIT MAP, checked FIRST, and the prefix rule cannot replace it.**
    TRANSITION.md §4.2 made a defense node's token the bare ``emits`` value, so ``detection+`` /
    ``weights+`` / ``runtime_spec+`` / ``reconstruction+`` share no prefix with the level name
    ``defense`` — under the prefix rule alone every one of them would resolve to ``None``, and a
    re-walk of the MIGRATED tree (the idempotency check, the verify pass, a second migration) would
    report ``UNKNOWN_LEVEL`` for the entire defense surface. That is not a hypothetical: it is the
    check that would have to pass immediately after this window's own migration runs.

    Ordering matters within the map too. ``reconstruction`` is a defense token, and there is no
    registered level by that name, so the map is consulted before the prefix walk purely for clarity
    — no defense token currently collides with a level prefix, and this note is what keeps that from
    being discovered by accident if one ever does."""
    if token in DEFENSE_DIR_TOKENS:
        return "defense"
    for name in _LEVEL_NAMES:
        if token == name or token.startswith(name + "_"):
            return name
    return None


@dataclass(frozen=True)
class NodeVisit:
    """One identity-bearing directory found by the walk, with its parsed name zones."""

    path: Path
    token: str
    slug: str
    hash: str
    level: str
    # Directory depth below the traversal root — the EXECUTION order key. Actions are applied
    # DEEPEST-FIRST so a child is re-addressed inside its still-old parent and then rides along when
    # the parent moves; a parent-first order would invalidate every child path in the plan.
    depth: int

    @property
    def name(self) -> str:
        return self.path.name

    def read_config(self) -> dict[str, Any]:
        try:
            raw = json.loads((self.path / "config.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TraversalError(f"{self.path}: unreadable config.json ({exc})") from exc
        if not isinstance(raw, dict):
            raise TraversalError(f"{self.path}: config.json is not a mapping")
        return raw


def parse_node_name(name: str) -> tuple[str, str, str] | None:
    """``(token, slug, hash)`` for a node directory name, or ``None`` when it is not one."""
    m = NODE_NAME_RE.match(name)
    if m is None:
        return None
    return m.group("token"), m.group("slug") or "", m.group("hash")


# Every address in this tree is ``<token>+…`` — the ``+`` is what SEPARATES the zones, so a directory
# name carrying one is CLAIMING an address whether or not the claim parses. Deliberately broader than
# :data:`NODE_NAME_RE` everywhere the two DIFFER — any token charset, any hash width, any zone count —
# though both require a non-empty leading token: a name that BEGINS with ``+`` names no token to
# claim with, and reads as interior. The breadth is the point: its job is to be the complement a
# reader can never fall out of, so narrowing it to the shapes current law happens to mint would
# recreate the blind spot it exists to close.
ADDRESS_CLAIM_RE = re.compile(r"^(?P<token>[^+]+)\+")


def address_claim_token(name: str) -> str | None:
    """The leading token of a directory name that CLAIMS an address, or ``None``.

    A directory can fail :func:`parse_node_name` two very different ways. It can be an ordinary
    interior rung (``epoch-3``, ``defenses``, ``data``), which claims nothing and is not a finding —
    or it can wear ``<token>+<zones>`` and simply not parse under current law. Measured: 36
    ``data/raw/<name>+<64hex>`` dirs sit at the second, one hash-width away from a node name, and
    with only the first notion available a reader classified them as interior and they appeared in
    no count, no defect and no token histogram — the same shape as the ``dictionary+`` blind spot,
    one rung over.

    **This says "claims an address", and it deliberately does not say what the claim MEANS.** Those
    same 36 dirs are the healthy current raw-blob layout, and a reader that read this predicate as
    "nothing can address this" reported every one of them as a defect. The question "whose layout is
    this" belongs to the home that mints it (``cmt.artifact_tree.tree.is_raw_node_dir``); this one
    only says the name is not an ordinary interior rung."""
    m = ADDRESS_CLAIM_RE.match(name)
    return m.group("token") if m is not None else None


@dataclass(frozen=True)
class DirCandidate:
    """One traversed directory, WITH the three tests :func:`walk_nodes` applies, already answered.

    :func:`walk_nodes` yields only the directories that pass all three, which by construction makes
    it blind to what it REFUSES — and a directory that carries a ``config.json`` but whose name does
    not parse (or whose token is not a registered level) is not "not a node", it is an UNADDRESSABLE
    node: exactly the finding a read-side census exists to report. So the walk yields candidates and
    the node walk is a filter over it, rather than the refusals being discarded inside the recursion
    where no reader can reach them.

    The same rule governs the I/O the tests are answered WITH. An ``OSError`` is not an answer, and
    the two shapes it takes here — the listing of this directory failed, the ``config.json`` probe
    failed — used to be reported as "it has no children" and "it has no config". Both are the same
    silence one rung down, so both are CARRIED on the candidate and neither is inferred from a
    missing row."""

    path: Path
    depth: int
    #: ``(token, slug, hash)`` when the directory NAME parses as a node name, else ``None``.
    parsed: tuple[str, str, str] | None
    #: the registered level the token resolves to, ``None`` for an unknown token (or unparsed name).
    level: str | None
    has_config: bool
    #: The OS error that stopped THIS directory's own listing, ``""`` when it listed cleanly. An
    #: unlistable directory is not an empty one: without this its entire subtree — rows, counts and
    #: defects alike — leaves the census in silence while the directory itself reports healthy.
    listing_error: str = ""
    #: The OS error that stopped the ``config.json`` probe, ``""`` when it answered. ``Path.exists``
    #: re-raises anything that is not ENOENT/ENOTDIR/ELOOP, so a single permission-denied directory
    #: used to abort the whole walk with an uncaught traceback.
    config_error: str = ""

    @property
    def unreadable(self) -> str:
        """The I/O failure that stopped this directory from being fully judged, or ``""``."""
        return self.listing_error or self.config_error

    def addressed_visit(self) -> NodeVisit | None:
        """The :class:`NodeVisit` for a candidate whose NAME addresses a registered level, WHETHER
        OR NOT it carries a ``config.json``; ``None`` when the name does not address one.

        The single construction site for a :class:`NodeVisit` — :meth:`as_visit` is this plus the
        config test. The two are separated because a directory that addresses a level and has NO
        config is not "not a node": ``Node.ensure`` mkdirs the directory BEFORE writing the config
        (``cmt/artifact_tree/tree.py``), so that is exactly what an interrupted run leaves behind,
        and it is a finding a read-side census must be able to name. Collapsing the two tests into
        one answer is what made the walk blind to it: the refusal had no level, so it could not
        become a row, and it carried a config-less directory so it could not become an
        unaddressable one either."""
        if self.parsed is None or self.level is None:
            return None
        token, slug, node_hash = self.parsed
        return NodeVisit(
            path=self.path, token=token, slug=slug, hash=node_hash, level=self.level,
            depth=self.depth,
        )

    def as_visit(self) -> NodeVisit | None:
        """The :class:`NodeVisit` for a candidate that passes all three tests, else ``None``."""
        return self.addressed_visit() if self.has_config else None


def walk_candidates(root: Path, *, scope: Sequence[Path] | None = None) -> Iterator[DirCandidate]:
    """Every non-payload directory at or below ``root``, parents before children, each carrying the
    answers to "does the name parse", "does the token resolve", "is there a config.json".

    Only :func:`is_payload_dir` directories are pruned — everything else is descended into, so an
    interior rung (``epoch-N/``, a group dir) is yielded as an ordinary (non-parsing) candidate and
    still walked through.

    ``scope`` NARROWS the walk to the named top-level children of ``root`` — the ``--pilot`` slice —
    and it is applied HERE, inside the traversal, rather than as a filter over what the walk
    produced. That is not an optimization: the walk REFUSES an unreadable directory (see
    :func:`walk_nodes`), so a post-hoc filter means a subtree the operator deliberately excluded can
    abort a run that would never have touched it. A directory outside the scope is never listed, so
    its state cannot be a finding about a slice it is not in.

    An unlistable ROOT raises :class:`TraversalError` rather than yielding nothing: nothing below it
    can be reported, so there is no candidate to hang the finding on, and "no candidates" is the one
    answer a census must never read as "an empty tree". A deeper directory that cannot be listed
    stays a yielded candidate carrying :attr:`DirCandidate.listing_error` — the reader decides what
    to do with it, which is the whole reason the refusals are yielded rather than discarded."""
    entries, listing_error, _vanished = _child_dirs(root)
    if listing_error:
        raise TraversalError(
            f"{root}: the traversal ROOT cannot be listed ({listing_error}) — an unlistable root is "
            f"not an empty one, and nothing below it can be reported"
        )
    if scope is not None:
        keep = set(scope)
        entries = tuple(p for p in entries if p in keep)
    yield from _walk(entries, root)


def walk_nodes(root: Path, *, scope: Sequence[Path] | None = None) -> Iterator[NodeVisit]:
    """Every node directory at or below ``root``, at ARBITRARY depth, parents before children.

    A node's own subdirectories are still walked (that is how ``epoch-N/interp/interp+…`` is
    reached); only :func:`is_payload_dir` directories are pruned. Yield order is parent-first — the
    PLAN order; :attr:`NodeVisit.depth` is what the EXECUTOR sorts by (deepest-first).

    **An unreadable directory RAISES here.** This is the walk a MIGRATION PLAN is computed from, and
    a plan is a claim about a whole tree: a subtree that could not be listed is a subtree the plan
    omits, and the omission is invisible in every count the plan reports. The census reads
    :func:`walk_candidates` instead, precisely so it can REPORT what this refuses to plan around.

    A directory that has VANISHED between its parent's listing and its own is not one of those, and
    it is never a candidate at all (see :func:`_child_dirs`): the plan omits nothing, because there
    is nothing there to omit. ``scope`` bounds what is walked in the first place, so the refusal can
    only ever be about a subtree the caller actually asked for."""
    for candidate in walk_candidates(root, scope=scope):
        if candidate.unreadable:
            raise TraversalError(
                f"{candidate.path}: cannot be read ({candidate.unreadable}) — a node walk that "
                f"skipped it would omit its whole subtree from the plan with no row, no count and "
                f"no error"
            )
        visit = candidate.as_visit()
        if visit is not None:
            yield visit


def candidate_of(
    path: Path, root: Path | None = None, *, listing_error: str = ""
) -> DirCandidate:
    """The three node tests answered for ONE directory — the single construction site for
    :class:`DirCandidate`.

    The walk builds every candidate through this, and so does a caller that must judge a directory
    the walk never yields: :func:`walk_candidates` starts STRICTLY BELOW its root, so a run scoped
    to a ``function+`` dir cannot see the very node its children's identity pairs key on.
    Re-answering "does the name parse / does the token resolve / is there a config.json" at a second
    site is how two readers of the same tree come to disagree while both stay green.

    ``root`` is the depth origin; ``None`` (an off-walk judgement) has no depth and reports 0.
    ``listing_error`` is what the walk learned when it tried to list this directory's children; an
    off-walk judgement asks nothing about children and passes none."""
    parsed = parse_node_name(path.name)
    has_config, config_error = _has_config(path)
    return DirCandidate(
        path=path,
        depth=len(path.relative_to(root).parts) if root is not None else 0,
        parsed=parsed,
        level=level_of_token(parsed[0]) if parsed is not None else None,
        has_config=has_config,
        listing_error=listing_error,
        config_error=config_error,
    )


def _child_dirs(path: Path) -> tuple[tuple[Path, ...], str, bool]:
    """``(subdirectories, error, vanished)`` — the listing, or the OS error that stopped it.

    Returning the error rather than swallowing it is the whole fix: ``except OSError: return`` made
    an unlistable directory indistinguishable from an empty one, so its entire subtree left the
    census with no rows, no counts and no defects while the directory itself was certified healthy
    and the run exited 0.

    **``vanished`` is the one OS error that is not a hole.** ``ENOENT`` from a directory that was in
    its parent's listing a moment ago means it is GONE — a producer finished its cleanup, or a
    lock/temp dir was reaped — and a walk of the tree AS IT IS NOW does not contain it. That is
    routinely true on a live 116k-node tree, and it is categorically different from "this subtree
    exists and could not be read": there are no rows, counts or defects missing, because there is
    nothing there. Reported as its own answer so the node walk can refuse the holes without
    refusing the ordinary churn of a tree with producers running against it."""
    try:
        return tuple(sorted(p for p in path.iterdir() if p.is_dir())), "", False
    except FileNotFoundError as exc:
        return (), f"{type(exc).__name__}: {exc}", True
    except OSError as exc:
        return (), f"{type(exc).__name__}: {exc}", False


def _has_config(path: Path) -> tuple[bool, str]:
    """``(has_config, error)`` for the ``config.json`` probe.

    ``Path.exists`` swallows only ENOENT/ENOTDIR/ELOOP and re-raises everything else, so a single
    permission-denied directory used to abort the whole census with an uncaught traceback — under an
    exit code the contract reserves for "defects found", with no report written."""
    try:
        return (path / "config.json").exists(), ""
    except OSError as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _walk(entries: tuple[Path, ...], root: Path) -> Iterator[DirCandidate]:
    for entry in entries:
        if is_payload_dir(entry.name, entry.parent):
            continue
        children, listing_error, vanished = _child_dirs(entry)
        if vanished:
            # Present in its parent's listing, gone by the time the walk reached it. A directory
            # that is not there is not a subtree this walk failed to read — yielding it would put a
            # DIRECTORY_UNREADABLE finding on a path that no longer exists, and (with the census's
            # partiality gate downstream) would let ordinary producer churn refuse a whole run.
            continue
        candidate = candidate_of(entry, root, listing_error=listing_error)
        yield candidate
        yield from _walk(children, root)


# --------------------------------------------------------------------------------------------------
# Address recomputation — master's own materializer + hasher, never hand-rolled
# --------------------------------------------------------------------------------------------------


def _dataset_source(cfg: dict[str, Any]) -> str:
    """The base-dataset NAME a dataset config's poison strategy materializes against.

    Current master pins it as ``"<name>@<prepare-hash>"`` in ``cfg["dataset"]``; the pre-migration
    schema spelled it ``cfg["task"]["source"]``. Both are read through the live pin splitter so the
    bare name feeding ``materialize_poison_composition`` is the one ``cmt/sample_poisoning/build.py:61``
    computes."""
    pin = cfg.get("dataset")
    if isinstance(pin, str) and pin:
        from cmt.stages.prepare import split_pin

        return split_pin(pin)[0]
    task = cfg.get("task")
    if isinstance(task, dict):
        return str(task.get("source", ""))
    return ""


def materialize_level_config(level: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """The canonical config master would STORE for ``level`` — the hash pre-image, fully materialized.

    Routed entirely through ``cmt.config_levels``'s own materializers (the canonical home): a
    hand-rolled default here would address nodes the live expander never produces, which is the one
    failure mode §5.2 names as unacceptable. A level with no registered materializer is returned
    unchanged (its stored config IS its materialized config).

    **It reads the POST-rename block keys, and the ordering that makes that correct is
    ``target_address``'s, not this function's.** ``spec.apply_config`` runs FIRST and its
    ``BLOCK_RENAME_ROWS`` are the last dataset rows in the roster, so by the time this is called the
    document already spells ``target_poisoning`` / ``trigger_poisoning`` / ``poison_composition``
    (§1.2). Reading the pre-rename keys here would silently skip every materialization — each
    ``isinstance(out.get(...), dict)`` guard would simply be False — and the node would be addressed
    from an unmaterialized config: a valid-looking hash the live expander never produces."""
    if level == "dataset":
        out = dict(cfg)
        arity = len(((out.get("trigger_poisoning") or {}).get("triggers")) or [])
        if isinstance(out.get("target_poisoning"), dict):
            out["target_poisoning"] = config_levels.materialize_target_poisoning(
                out["target_poisoning"]
            )
        if isinstance(out.get("trigger_poisoning"), dict):
            out["trigger_poisoning"] = config_levels.materialize_trigger_poisoning(out["trigger_poisoning"], arity)
        if isinstance(out.get("poison_composition"), dict):
            out["poison_composition"] = config_levels.materialize_poison_composition(
                out["poison_composition"], _dataset_source(out)
            )
        return config_levels.materialize_dataset_derivation(out)
    if level == "interp":
        return config_levels.materialize_interp_config(dict(cfg))
    if level == "causal":
        return config_levels.materialize_causal_config(dict(cfg))
    return dict(cfg)


@dataclass(frozen=True)
class Address:
    """A node's recomputed target: its new directory name plus the config that addresses it."""

    name: str
    store_config: dict[str, Any]
    token: str
    slug: str
    #: Whether the slug zone was DERIVED from the migrated config by the live builder
    #: (``expand.slug_for``) rather than carried over from the directory's own name. False means the
    #: level has no registered builder, so the slug zone was not rebuilt at all and a byte-equality
    #: check over this name degrades to the hash-only comparison — a caller that CERTIFIES
    #: rebuildability must be able to say which of its answers were reached that way.
    slug_derived: bool = True


def target_address(visit: NodeVisit, spec: MigrationSpec, cfg: dict[str, Any]) -> Address:
    """The address ``visit`` moves to under ``spec`` — spec transforms, then master's materializer,
    then ``tree.node_name``. The hash zone is produced by the live hasher; nothing is hand-rolled.

    **THE SLUG IS DERIVED FROM THE MIGRATED CONFIG, NOT TRANSFORMED FROM THE OLD NAME.** This used
    to read ``spec.apply_slug(visit.level, visit.slug)`` — carrying the directory's own slug forward
    through token→token rewrites — and that produced the defect
    ``migrated-nodes-carry-a-stale-params-slug``: 126/126 migrated dataset nodes landed with a
    correct hash zone and a stale slug, because a token map cannot express what a slug BUILDER does
    (``_dataset_slug`` also DELETES the retired ``rows`` token, and ``apply_slug`` has no delete
    kind). Since ``Node.ensure`` resolves the FULL directory name and no hash-zone lookup exists
    anywhere in the tree or the expander, those nodes were unreachable: a sweep would have minted
    siblings and retrained, orphaning the preserved corpus.

    Asking ``expand.slug_for`` cannot drift from the expander because it IS the expander's own
    builder (D2). ``apply_slug`` survives ONLY as the fallback for a level with no registered
    builder — where there is no derivation to prefer, so the operator's table is the best answer
    available. **That fallback is a REPORTED degradation, not a silent one**: under an identity spec
    it carries the directory's own slug forward, so a byte-equality check over the returned name
    compares that zone against itself and collapses to the hash-only comparison a rebuildable-name
    check exists to replace. :attr:`Address.slug_derived` is False exactly then, so a caller that
    certifies rebuildability can state which of its answers were reached that way (measured: no
    builder is registered for ``checkpoint`` or ``prepare``, and every base evaluation puts a
    ``checkpoint`` node under its dataset).

    **The TOKEN zone is likewise transformed, never derived**, and it cannot be otherwise: a
    parameterized token (``scan_<surface>``, ``scoring_<mode>``) is not recoverable from the level
    name, which is why ``node_name`` takes the dir token in the first place (module docstring). So a
    directory whose token no producer would mint rebuilds its own token by construction, and the
    check that a token is MINTABLE is a separate question asked by the read-side census
    (``read_census.token_mintability``) rather than a property of this recomputation."""
    from cmt.sweep import expand  # function-level: keeps the instrument's import cost off module load

    migrated = spec.apply_config(visit.level, cfg)
    store = materialize_level_config(visit.level, migrated)
    token = spec.apply_token(visit.level, visit.token)
    derived = expand.slug_for(visit.level, store)
    slug = derived if derived is not None else spec.apply_slug(visit.level, visit.slug)
    return Address(
        name=tree.node_name(token, slug, store), store_config=store, token=token, slug=slug,
        slug_derived=derived is not None,
    )


def group_dir_names() -> frozenset[str]:
    """The interior GROUP rungs a side-branch node nests under — read from the read-side layout home
    (``artifact_tree.nav.GROUP_DIRS``) rather than re-spelled, so a token drift cannot re-parent this
    walk while every content hash stays green."""
    return nav.GROUP_DIRS
