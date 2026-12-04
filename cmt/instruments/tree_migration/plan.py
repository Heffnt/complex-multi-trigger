"""The migration PLAN: per-address outcomes, address-reproduction validation, twin pairing.

Three per-address outcomes, kept from the validated predecessor (TRANSITION.md §5.2):

* ``RENAME``  — one source, its target address is free -> move it there;
* ``MERGE``   — two or more sources collapse onto one address (or the target is already occupied)
  -> keep one arm and FOLD the others into it;
* ``REBUILD`` — the node's regenerable payload is regenerated to current-code bytes.

``NOOP`` is the fourth, and it is what makes the tool idempotent: a node already sitting at its
target address is left completely alone, so a re-run after an interruption is safe.

The plan is computed WHOLE, before anything is touched, and its actions are applied DEEPEST-FIRST
(:attr:`NodeVisit.depth`) so a child is re-addressed inside its still-old parent and then rides along
when the parent moves.

TWO GUARDS live here, both of which must pass before any mutation:

1. :func:`validate_addresses` — the generalized form of the predecessor's "reproduces 99/99 native
   addresses" check. For every node the spec does NOT touch, the tool recomputes the address with
   master's live materializer + hasher and requires it to equal the name already on disk. A
   mismatch is then SPLIT BY NAME ZONE (:func:`partition_mismatches`), because "the recomputed name
   differs" has two entirely different meanings and only one of them impeaches the plan — see the
   zone constants below.
2. :func:`dangling_twins` — defect 4. The predecessor deliberately skipped twin arms
   (``scripts/migrate_output_tree.py:202``: "none/transformation twins left as-is (coupled to interp
   reference_hash)"), but the preserved a123 family keeps ``function_false_twin`` side-branches, so
   every migrated interp node's twin reference would dangle. A twin is not a special node type — it
   is the consumer's own chain with ``function -> all-False`` substituted (``cmt.sweep.twins``), so
   it is PAIRED here by its dataset hash payload and reported when only one arm is in scope.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cmt import config, config_levels
from cmt.trigger_logic.core import is_all_false_truth_table

from cmt.instruments.tree_migration.spec import MigrationSpec
from cmt.instruments.tree_migration.traverse import (
    Address,
    NodeVisit,
    TraversalError,
    parse_node_name,
    target_address,
    walk_nodes,
)

RENAME = "rename"
MERGE = "merge"
REBUILD = "rebuild"
NOOP = "noop"


@dataclass(frozen=True)
class NodeAction:
    """What happens to ONE source directory."""

    visit: NodeVisit
    outcome: str
    target_name: str
    store_config: dict[str, Any]
    # MERGE only: the sibling this source folds INTO (the keeper's post-migration path). ``None`` on
    # the keeper itself and on every non-MERGE outcome.
    fold_into: Path | None = None
    # Whether the node's regenerable payload is regenerated in place before the move.
    rebuild_payload: bool = False
    notes: tuple[str, ...] = ()

    @property
    def target_path(self) -> Path:
        return self.visit.path.parent / self.target_name

    @property
    def is_keeper(self) -> bool:
        return self.fold_into is None


# --------------------------------------------------------------------------------------------------
# Name ZONES — which half of "the recomputed name differs" a mismatch actually is
# --------------------------------------------------------------------------------------------------
#
# A node directory name is ``token+[slug+]hash`` (``tree.node_name``). The token and hash zones are
# AUTHORITATIVE — they are what identity is; the slug zone is human-readable only, produced by
# ``expand.LEVEL_SLUGGERS`` and read by nobody.
#
# So a mismatch reported by ``validate_addresses`` is one of two entirely different findings, and
# collapsing them is what made this guard block its own repair:
#
# * hash (or token) zone differs -> the config sitting in the directory does NOT address that
#   directory under this build's materializer + hasher. The tree and the tool disagree about
#   IDENTITY, the plan was computed from a reading of the tree this build does not share, and
#   nothing about it can be trusted. ABORT — unchanged, this is the whole point of the guard.
# * ONLY the slug zone differs, hash zone byte-identical -> the live HASHER agrees with the tree
#   exactly. What disagrees is the live SLUGGER, and the tree is the wrong one: this is the
#   ``migrated-nodes-carry-a-stale-params-slug`` defect, where 126/126 migrated dataset nodes landed
#   with a correct hash and a stale NAME. ``Node.ensure`` resolves the FULL name and no hash-zone
#   lookup exists anywhere in ``cmt/artifact_tree`` or ``cmt/sweep``, so those nodes are unreachable
#   until the directory is renamed — and renaming them is exactly what the plan does. This is the
#   REPAIR, not an impeachment of it.
#
# The distinction is precisely expressible (byte-compare the parsed zones), so it is expressed here
# rather than left to an operator's judgement at 3am with a ``--force`` flag in reach.
ZONE_TOKEN = "token"
ZONE_SLUG = "slug"
ZONE_HASH = "hash"
# A name that does not parse as a node name at all: no zones to compare, so no evidence that the
# hash zone is intact. Treated as an identity divergence — the conservative direction.
ZONE_UNPARSED = "unparsed"


def mismatch_zone(on_disk: str, recomputed: str) -> str:
    """The zone a name difference is confined to: one of the four ``ZONE_*`` constants.

    Hash first, then token, then slug — so a mismatch that spans zones reports the AUTHORITATIVE one
    and can never be mistaken for a cosmetic slug drift."""
    disk = parse_node_name(on_disk)
    live = parse_node_name(recomputed)
    if disk is None or live is None:
        return ZONE_UNPARSED
    if disk[2] != live[2]:
        return ZONE_HASH
    if disk[0] != live[0]:
        return ZONE_TOKEN
    return ZONE_SLUG


@dataclass(frozen=True)
class AddressMismatch:
    """A node the spec does not touch whose live-recomputed address differs from its directory name."""

    path: Path
    on_disk: str
    recomputed: str

    @property
    def zone(self) -> str:
        """Which name zone diverges — see :func:`mismatch_zone`."""
        return mismatch_zone(self.on_disk, self.recomputed)

    @property
    def is_slug_repair(self) -> bool:
        """Whether this is the slug REPAIR (hash zone byte-identical) rather than an identity
        divergence. ONE spelling of the predicate, so the CLI's abort and any reporting of it cannot
        drift apart."""
        return self.zone == ZONE_SLUG


def partition_mismatches(
    mismatches: tuple[AddressMismatch, ...],
) -> tuple[tuple[AddressMismatch, ...], tuple[AddressMismatch, ...]]:
    """``(slug repairs, identity divergences)`` — the split the ``--execute`` gate turns on.

    Order-preserving and total: every mismatch lands in exactly one arm, so
    ``len(repairs) + len(divergences)`` is always the input count and a new zone constant cannot
    quietly fall out of the gate."""
    repairs = tuple(m for m in mismatches if m.is_slug_repair)
    divergences = tuple(m for m in mismatches if not m.is_slug_repair)
    return repairs, divergences


@dataclass(frozen=True)
class MigrationPlan:
    actions: tuple[NodeAction, ...] = ()
    unreadable: tuple[tuple[Path, str], ...] = ()
    mismatches: tuple[AddressMismatch, ...] = ()
    twin_dangles: tuple[tuple[Path, str], ...] = ()
    visits: tuple[NodeVisit, ...] = ()

    def ordered(self) -> tuple[NodeAction, ...]:
        """Actions in EXECUTION order: deepest first, then keepers before the sources folding into
        them (a fold must find its destination already re-addressed), then by path for determinism."""
        return tuple(
            sorted(
                self.actions,
                key=lambda a: (-a.visit.depth, not a.is_keeper, str(a.visit.path)),
            )
        )

    def mutating(self) -> tuple[NodeAction, ...]:
        return tuple(a for a in self.ordered() if a.outcome != NOOP)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = defaultdict(int)
        for action in self.actions:
            out[action.outcome] += 1
            if action.rebuild_payload:
                out[REBUILD] += 1
        return dict(out)


# --------------------------------------------------------------------------------------------------
# Address-reproduction validation
# --------------------------------------------------------------------------------------------------


def _spec_touches_node(spec: MigrationSpec, visit: NodeVisit, cfg: dict[str, Any]) -> bool:
    """Whether ``spec`` changes anything about this node's NAME zones (config, token, or slug)."""
    if spec.apply_config(visit.level, cfg) != cfg:
        return True
    return (
        spec.apply_token(visit.level, visit.token) != visit.token
        or spec.apply_slug(visit.level, visit.slug) != visit.slug
    )


def validate_addresses(
    visits: list[NodeVisit], spec: MigrationSpec
) -> tuple[int, tuple[AddressMismatch, ...], tuple[tuple[Path, str], ...]]:
    """Recompute every UNTOUCHED node's address and require it to equal its directory name.

    Returns ``(n_reproduced, mismatches, unreadable)``. This is the check whose predecessor recorded
    "validated: reproduces 99/99 native addresses" — generalized from "dataset nodes whose form
    token is already ``insertion``" to "every node at every level the spec leaves alone"."""
    reproduced = 0
    mismatches: list[AddressMismatch] = []
    unreadable: list[tuple[Path, str]] = []
    for visit in visits:
        try:
            cfg = visit.read_config()
        except TraversalError as exc:
            unreadable.append((visit.path, str(exc)))
            continue
        if _spec_touches_node(spec, visit, cfg):
            continue
        try:
            address = target_address(visit, spec, cfg)
        except Exception as exc:  # a materializer/hasher refusal is a mismatch, not a crash
            unreadable.append((visit.path, f"{type(exc).__name__}: {exc}"))
            continue
        if address.name == visit.name:
            reproduced += 1
        else:
            mismatches.append(
                AddressMismatch(path=visit.path, on_disk=visit.name, recomputed=address.name)
            )
    return reproduced, tuple(mismatches), tuple(unreadable)


# --------------------------------------------------------------------------------------------------
# Twin pairing (defect 4)
# --------------------------------------------------------------------------------------------------


def _dataset_identity(cfg: dict[str, Any]) -> str:
    """The dataset-config key a consumer and its function-False twin share EXACTLY.

    ``cmt.sweep.twins``: the function-False twin "reuses the dataset config verbatim" — only the
    parent ``function`` differs. So the pairing key is the dataset level's own hash pre-image, taken
    through the live elision (``config_levels.hash_payload``) so a legacy key-absent config and a
    materialized one pair rather than splitting."""
    return config.canonical_json(config_levels.hash_payload("dataset", cfg))


def _truth_table_of(function_dir: Path) -> str:
    try:
        import json

        raw = json.loads((function_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    return str(raw.get("truth_table", "")) if isinstance(raw, dict) else ""


def twin_pairs(visits: list[NodeVisit]) -> dict[Path, Path]:
    """``{consumer dataset dir: its function-False twin dataset dir}`` over the walked nodes.

    A twin arm is a dataset under a ``function+`` node whose ``truth_table`` is the all-False
    constant — the ONE predicate for that test is ``trigger_logic.core.is_all_false_truth_table``
    (never a re-spelled inline set-equality over the truth-table characters, which disagreed on the
    empty case three ways before it was homed; that home CONFINES the character-set literal, so a
    fourth spelling here would be red). Pairing is by :func:`_dataset_identity`, so it holds across
    the function-dir boundary exactly as ``twin_hash`` does on the read side."""
    twins: dict[str, Path] = {}
    consumers: list[tuple[str, Path]] = []
    for visit in visits:
        if visit.level != "dataset":
            continue
        try:
            cfg = visit.read_config()
        except TraversalError:
            continue
        key = _dataset_identity(cfg)
        if is_all_false_truth_table(_truth_table_of(visit.path.parent)):
            twins.setdefault(key, visit.path)
        else:
            consumers.append((key, visit.path))
    return {path: twins[key] for key, path in consumers if key in twins}


def dangling_twins(
    visits: list[NodeVisit], in_scope: frozenset[Path]
) -> tuple[tuple[Path, str], ...]:
    """Consumer datasets in scope whose paired twin arm is NOT — the dangle defect 4 names.

    Reported, never silently accepted: a migrated interp node whose twin stayed at its old address
    keeps a ``twin_hash`` that pairs with nothing, and ``cmt.analysis.twin_join`` drops an unpaired
    row SILENTLY (by design — "a row whose pair is absent is silently skipped"), so the loss would be
    invisible in the analysis rather than loud at migration time."""
    out: list[tuple[Path, str]] = []
    for consumer, twin in twin_pairs(visits).items():
        if consumer in in_scope and twin not in in_scope:
            out.append((consumer, f"function-False twin {twin} is outside the migration scope"))
    return tuple(out)


# --------------------------------------------------------------------------------------------------
# The planner
# --------------------------------------------------------------------------------------------------


def descendant_counts(visits: Sequence[NodeVisit]) -> dict[Path, int]:
    """``{node path: how many walked nodes live strictly below it}`` — ONE pass over the visits.

    Computed by walking each visit's own ancestor chain and crediting the ancestors that are
    themselves nodes: O(n * depth) for the whole tree, where the per-node question ("how many nodes
    are below me") is answered for every node at once.

    THIS EXISTS BECAUSE THE PER-CALL FORM WAS A TRUST DEFECT, not merely a slow one. The predecessor
    of this function scanned ALL visits per call and :func:`_choose_keeper` called it inside a sort
    key, so planning cost grew with the square of the tree. On the ~116k-node production tree that
    presented as an ~88-minute apparent hang with no output (Turing, 2026-07-30) — and a planner that
    is silent while it spins cannot be told apart from one that is wedged, so the operator kills it,
    which is exactly how a half-migrated tree gets made. Correctness was never in question; being
    finishable is part of being trustworthy (C3).

    The counted relation is IDENTICAL to the per-call one — ``path in v.path.parents``, read from the
    other end — so the keeper choice is unchanged for every group. ``parents`` never contains the
    path itself, so a node never counts itself, and only paths that are nodes are credited (a
    non-node interior rung has no keeper decision to inform)."""
    node_paths = {visit.path for visit in visits}
    counts: Counter[Path] = Counter()
    for visit in visits:
        for ancestor in visit.path.parents:
            if ancestor in node_paths:
                counts[ancestor] += 1
    return dict(counts)


def _choose_keeper(
    members: list[NodeVisit], target_name: str, counts: Mapping[Path, int]
) -> NodeVisit:
    """Which arm survives a MERGE.

    Schema-INDEPENDENT (the predecessor preferred the literal ``insertion`` form token —
    ``scripts/migrate_output_tree.py:157-159``): prefer the arm ALREADY at the target address (that
    is the natively-produced or previously-migrated one, and keeping it makes the run idempotent),
    then the arm with the most descendant nodes (fewest moves, most preserved provenance), then the
    lexicographically first name so the choice is deterministic across re-runs.

    ``counts`` is the whole tree's :func:`descendant_counts`, computed once per planning pass and
    passed DOWN — never recomputed here, which is what keeps the planner linear-ish in the tree
    size. A path absent from the mapping has no descendants (``Counter`` omits zeros)."""
    already = [m for m in members if m.name == target_name]
    if already:
        return already[0]
    return sorted(members, key=lambda m: (-counts.get(m.path, 0), m.name))[0]


def build_plan(
    root: Path,
    spec: MigrationSpec,
    *,
    pilot: int = 0,
    rebuild_levels: frozenset[str] = frozenset(),
    payload_subdirs: tuple[str, ...] = ("backdoor", "test", "filler"),
    node_filter: Callable[[NodeVisit], bool] | None = None,
) -> MigrationPlan:
    """Compute the whole plan without touching anything.

    ``pilot`` limits the run to the first N top-level subdirectories of ``root`` (the predecessor's
    ``--pilot N``, generalized off ``function+`` to "whatever the root's children are").

    ``rebuild_levels`` is EXPLICIT, never inferred. The predecessor inferred it from a campaign-shaped
    heuristic ("materialized and arity >= 2"); here the operator names the levels whose payload the
    current code produces differently, and the equivalence verifier
    (:mod:`~cmt.instruments.tree_migration.verify`) is what licenses NOT rebuilding the rest."""
    visits = collect_visits(root, pilot=pilot)
    if node_filter is not None:
        visits = [v for v in visits if node_filter(v)]

    _, mismatches, unreadable_pairs = validate_addresses(visits, spec)
    unreadable: list[tuple[Path, str]] = list(unreadable_pairs)
    unreadable_paths = {p for p, _ in unreadable}

    groups: dict[tuple[Path, str], list[NodeVisit]] = defaultdict(list)
    addresses: dict[Path, Address] = {}
    stored: dict[Path, dict[str, Any]] = {}
    for visit in visits:
        if visit.path in unreadable_paths:
            continue
        try:
            cfg = visit.read_config()
            address = target_address(visit, spec, cfg)
        except (TraversalError, ValueError, KeyError, TypeError) as exc:
            unreadable.append((visit.path, f"{type(exc).__name__}: {exc}"))
            continue
        stored[visit.path] = cfg
        addresses[visit.path] = address
        groups[(visit.path.parent, address.name)].append(visit)

    # ONE pass for the whole tree, before any group is decided — never inside a sort key.
    counts = descendant_counts(visits)

    actions: list[NodeAction] = []
    for (parent, target_name), members in groups.items():
        keeper = _choose_keeper(members, target_name, counts)
        keeper_target = parent / target_name
        colliding = len(members) > 1
        for member in members:
            address = addresses[member.path]
            if member is not keeper:
                actions.append(
                    NodeAction(
                        visit=member,
                        outcome=MERGE,
                        target_name=target_name,
                        store_config=address.store_config,
                        fold_into=keeper_target,
                        notes=("folded",),
                    )
                )
                continue
            rebuild = member.level in rebuild_levels and any(
                (member.path / sub).is_dir() for sub in payload_subdirs
            )
            # NOOP requires the config to be settled TOO, not just the name. A run interrupted
            # between the rename and the config rewrite leaves the node at its new address with its
            # old config; treating that as NOOP would strand a stale ``config.json`` under a correct
            # address, which ``Node.ensure`` later reads as a truncated-hash collision.
            settled = (
                member.name == target_name
                and not rebuild
                and stored.get(member.path) == address.store_config
            )
            actions.append(
                NodeAction(
                    visit=member,
                    outcome=MERGE if colliding else (NOOP if settled else RENAME),
                    target_name=target_name,
                    store_config=address.store_config,
                    rebuild_payload=rebuild,
                    notes=("keeper",) if colliding else (),
                )
            )

    in_scope = frozenset(a.visit.path for a in actions)
    return MigrationPlan(
        actions=tuple(actions),
        unreadable=tuple(unreadable),
        mismatches=tuple(mismatches),
        twin_dangles=dangling_twins(visits, in_scope),
        visits=tuple(visits),
    )


def collect_visits(root: Path, *, pilot: int = 0) -> list[NodeVisit]:
    """Every node under ``root``, optionally limited to its first ``pilot`` top-level subtrees.

    Depths are measured from ``root``, so a pilot slice and a full run produce identical execution
    orders for the nodes they share (idempotence across a widening run).

    **The pilot bound is handed to the WALK, never applied to its output.** ``walk_nodes`` refuses an
    unreadable directory — a subtree it cannot list is a subtree the plan would omit with no row and
    no error — so filtering afterwards meant a permission hole (or any other I/O refusal) in a
    subtree the operator deliberately EXCLUDED aborted a run that would never have touched it, with
    no flag to proceed. A narrowed run must be refusable only by what it is actually about."""
    if not root.exists():
        return []
    scope: list[Path] | None = None
    if pilot:
        scope = sorted(p for p in root.iterdir() if p.is_dir())[:pilot]
    return list(walk_nodes(root, scope=scope))
