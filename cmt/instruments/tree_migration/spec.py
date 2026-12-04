"""The migration SPEC — the schema-specific half of the migration, as data.

TRANSITION.md §5.2: "Everything above is schema-independent; only ``migrate_dataset_config`` (a pure
dict->dict transform) is schema-specific. The generalized tool takes a **migration spec** — a list of
config transforms plus the levels they touch."

This module is that spec: a flat, machine-readable TABLE of rows, each naming
``(level, kind, field, old -> new)``. The predecessor (``scripts/migrate_output_tree.py:40-53``)
hard-coded three transforms in Python; here they are rows, so a new rehash window is authored as a
table rather than a patch.

Three row TARGETS, because not every migration is an address rename (the §5.2 "value transforms"
requirement):

* ``target="config"`` — the row edits a node's ``config.json``, which is the hash pre-image, so the
  node's ADDRESS moves. This is the rename half.
* ``target="done"`` — the row edits a node's ``done.json``, which enters NO content hash
  (``artifact_tree.tree.write_done``), so the node stays exactly where it is. This is the VALUE
  half, and it exists because a MISSING value is not a distinct value to any group-by: the first
  such row stamps ``gen_len`` onto pre-fix ``engine_infer`` nodes (``cmt/stages/engine_infer.py:111``
  writes ``done.json`` with no ``gen_len``, while ``cmt/stages/inference.py:362`` does write one), so
  ``cmt.analysis.tidy``'s ``gen_len`` column — a ``POOL_IDENTITY_KEYS`` member — reads ``None`` for
  every defended engine-infer row and an 8x decode-budget mix pools in silence.
* ``target="name"`` — the row edits the directory NAME zones that are not the hash: the params slug
  (``slug_token``) and the level token (``rename_token``). The slug is human-readable only
  (``tree.node_name``: "the level and hash zones are authoritative; the params slug is
  human-readable only"), so it is rewritten by VALUE match, never by the predecessor's token INDEX
  (``scripts/migrate_output_tree.py:72-77`` hard-coded index 2 — defect 2).

The A14 COUPLING. A sibling lane (A14) authors the concrete Stage-D table as a machine-readable file
under ``cmt/instruments/``. That file is ABSENT at this branch point, so :func:`find_spec_file`
searches the documented candidate paths and :func:`load_spec` parses the documented row shape. When
A14's file lands, it is consumed unchanged if it matches :data:`ROW_FIELDS`; if A14 chose a different
serialization the adapter belongs HERE (one loader), never a second row vocabulary.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# The row ``kind`` vocabulary. One spelling per operation (C2); an unknown kind is fail-loud, never
# a silent no-op — a typo'd kind that silently did nothing would drop a hashed-field change from the
# window and turn its nodes into archive-only with no reason reported (TRANSITION.md §5.1).
RENAME_FIELD = "rename_field"
RENAME_VALUE = "rename_value"
SET_WHEN_ABSENT = "set_when_absent"
DROP_FIELD = "drop_field"
SLUG_TOKEN = "slug_token"
RENAME_TOKEN = "rename_token"

ROW_KINDS: frozenset[str] = frozenset(
    {RENAME_FIELD, RENAME_VALUE, SET_WHEN_ABSENT, DROP_FIELD, SLUG_TOKEN, RENAME_TOKEN}
)

# Which on-disk artifact a row edits (see the module docstring).
CONFIG_TARGET = "config"
DONE_TARGET = "done"
NAME_TARGET = "name"
ROW_TARGETS: frozenset[str] = frozenset({CONFIG_TARGET, DONE_TARGET, NAME_TARGET})

# The kinds legal for each target — a ``slug_token`` row against ``config`` is an authoring error
# (it would silently edit nothing), so the pairing is checked at load, not discovered at execute.
_KINDS_BY_TARGET: dict[str, frozenset[str]] = {
    CONFIG_TARGET: frozenset({RENAME_FIELD, RENAME_VALUE, SET_WHEN_ABSENT, DROP_FIELD}),
    DONE_TARGET: frozenset({RENAME_FIELD, RENAME_VALUE, SET_WHEN_ABSENT, DROP_FIELD}),
    NAME_TARGET: frozenset({SLUG_TOKEN, RENAME_TOKEN}),
}

# The serialized row keys a spec file may carry (the documented shape the A14 table is read against).
ROW_FIELDS: frozenset[str] = frozenset(
    {"level", "kind", "field", "old", "new", "target", "requires_keys", "when", "note"}
)

# ``when``'s sentinel for "this path must be ABSENT" — the discriminator a legacy value with no
# ``mode`` needs (``LEGACY_GRID`` keys those entries on ``''``, but a stored config simply omits the
# key). Strict on purpose: a config carrying ``mode: ''`` fails the check, so the node is reported
# UNMIGRATED by the census rather than stamped on a guess.
ABSENT: None = None

# Where A14's machine-readable table is looked for, in order. Relative to the repo root.
SPEC_FILE_CANDIDATES: tuple[str, ...] = (
    "cmt/instruments/migration_spec.yaml",
    "cmt/instruments/migration_spec.json",
    "cmt/instruments/tree_migration/migration_spec.yaml",
    "cmt/instruments/tree_migration/migration_spec.json",
)


class SpecError(ValueError):
    """A malformed spec row / file. Always fail-loud at LOAD time, before any node is touched."""


# --------------------------------------------------------------------------------------------------
# Dotted-path access into a nested level config. ``trigger_form.position`` addresses
# ``cfg["trigger_form"]["position"]``. Never creates intermediate containers: a row whose parent path
# is absent is a NO-OP on that node (reported by the census), never a fabricated sub-dict.
#
# LIST SEGMENTS (``[]``) — added 2026-07-27 with the realization-grid rows. A segment ending in
# ``[]`` descends into a LIST and fans the row out over every mapping element:
# ``trigger_form.per_variable[].type`` addresses the ``type`` key of every entry in the per-variable
# realization vector.
#
# **Why this could not stay unfixed.** The walker used to test ``isinstance(cur, dict)`` and return
# ``None`` on anything else, so a row aimed inside a list matched NOTHING — and a no-op row is
# reported only by its ABSENCE from ``applied_row_ids``, which is indistinguishable from a row whose
# precondition legitimately did not hold. The node was still reported ``migrated``. A hashed field
# would have been dropped from the rehash window with no reason reported, which is exactly the
# failure TRANSITION.md §5.1 names ("an omission here silently turns old nodes into archive-only
# with no reason reported"). Measured blast radius when fixed: ZERO preserved cells (``per_variable``
# appears in no production sweep, only in test fixtures), so nothing on disk was mis-migrated — but
# a silent no-op must not survive whether or not it has fired yet.
#
# The other half of the fix is FAIL-LOUD: a path that walks into a list WITHOUT the ``[]`` marker
# raises :class:`SpecError` instead of returning "no match". The distinction is precise — a parent
# rung that is ABSENT is a legitimate per-node no-op (documented, census-reported), while a parent
# rung that is PRESENT and is a LIST is an AUTHORING error, and only the author can fix it.
# --------------------------------------------------------------------------------------------------

LIST_MARKER = "[]"


def split_path(dotted: str) -> tuple[str, ...]:
    parts = tuple(p for p in dotted.split(".") if p)
    if not parts:
        raise SpecError(f"empty field path {dotted!r}")
    if parts[-1].endswith(LIST_MARKER):
        raise SpecError(
            f"field path {dotted!r} ends in {LIST_MARKER!r}: a row targets a KEY, not the list "
            f"itself. Address a key inside each element (e.g. 'per_variable[].type')."
        )
    return parts


def _targets(obj: dict[str, Any], path: tuple[str, ...]) -> list[dict[str, Any]]:
    """Every parent mapping ``path``'s last key addresses — one per list element at each ``[]``.

    Empty list = the row is a no-op on this node (a missing intermediate rung). Raises
    :class:`SpecError` when a rung is present but is a LIST the path did not mark with ``[]``."""
    parents: list[Any] = [obj]
    for depth, key in enumerate(path[:-1]):
        nxt: list[Any] = []
        bare = key[: -len(LIST_MARKER)] if key.endswith(LIST_MARKER) else key
        for cur in parents:
            if not isinstance(cur, dict) or bare not in cur:
                continue
            value = cur[bare]
            if key.endswith(LIST_MARKER):
                if not isinstance(value, list):
                    raise SpecError(
                        f"field path {'.'.join(path)!r} marks {bare!r} as a list ({LIST_MARKER}) "
                        f"but it holds {type(value).__name__}"
                    )
                nxt.extend(e for e in value if isinstance(e, dict))
            elif isinstance(value, list):
                raise SpecError(
                    f"field path {'.'.join(path)!r} walks into {bare!r} at depth {depth}, which is "
                    f"a LIST — add the {LIST_MARKER!r} marker ('{bare}{LIST_MARKER}') to fan the "
                    f"row out over its elements. Without it the row matches nothing while the node "
                    f"still reports as migrated, silently dropping a hashed field from the window."
                )
            else:
                nxt.append(value)
        parents = nxt
    return [p for p in parents if isinstance(p, dict)]


# NOTE (2026-07-27): ``_parent_of`` (first-match reader) and ``get_path`` (first-match getter) were
# DELETED here, not allow-listed. The list-fan fix made ``_apply_row`` decide each addressed parent
# on its OWN value, which removed the last caller of both — a first-match read is precisely the
# defect that fix exists to prevent (witness ``migration-list-row-stamps-the-whole-vector``), so
# keeping them would leave the wrong primitive within reach. C4: version control is the just-in-case.
# The surviving helpers all fan over EVERY addressed parent.


def has_path(obj: dict[str, Any], path: tuple[str, ...]) -> bool:
    return any(path[-1] in parent for parent in _targets(obj, path))


def set_path(obj: dict[str, Any], path: tuple[str, ...], value: Any) -> bool:
    """Set ``path`` to ``value`` on EVERY addressed parent; ``False`` when none exists."""
    parents = _targets(obj, path)
    for parent in parents:
        parent[path[-1]] = value
    return bool(parents)


def pop_path(obj: dict[str, Any], path: tuple[str, ...]) -> tuple[bool, Any]:
    """Remove ``path`` from EVERY addressed parent; returns ``(removed_any, first_removed_value)``."""
    found = False
    first: Any = None
    for parent in _targets(obj, path):
        if path[-1] in parent:
            removed = parent.pop(path[-1])
            if not found:
                first = removed
            found = True
    return found, first


# --------------------------------------------------------------------------------------------------
# The rows
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TransformRow:
    """One (level, field, old -> new) row of the migration table.

    ``field`` is a dotted path into the target document (``config.json`` / ``done.json``); for a
    ``rename_field`` row ``new`` is the dotted DESTINATION path. ``requires_keys`` are top-level keys
    the target document must already carry for the row to apply — the discriminator that keeps a
    ``set_when_absent`` row aimed at exactly the node family it was written for (the ``gen_len`` row
    requires ``engine``, the marker only ``engine_infer``-produced ``done.json`` files carry).

    ``when`` is the VALUE precondition — ``requires_keys``'s sibling, and the reason it exists is a
    measured defect (2026-07-27). ``set_when_absent`` fires on the mere ABSENCE of its key, so a
    roster carrying one stamp pair per legacy value stamps the FIRST pair onto every node: the
    realization-grid rows mapped ``name: select`` to ``(selection, model)`` and
    ``implicit + model-rewrite`` to ``(selection, model)`` — both axes wrong on different nodes — and
    the migrated config still produced a VALID address, so the node reported ``migrated``. The rows'
    own discriminator lived in a human-readable ``note`` string and in a per-node pre-filter that
    only ``tests/instruments/test_bb_realization_grid_migration.py`` implemented; no product caller
    ever selected rows by name/mode (``census.py`` and ``plan.py`` both apply the WHOLE spec). That is
    a claim of coverage, not coverage (D2/D31) — the same shape as the ``LEGACY_IMPLEMENTATION``
    docstring that claimed a fence no test held.

    The conditioning belongs on the ROW because the row is the unit that gets SERIALIZED and
    REVIEWED: a spec file is meant to be a complete instruction set (TRANSITION.md §5.1), so a
    discriminator living in the executor would leave any other driver of the same table mis-stamping.
    Each entry is ``(dotted_path, expected)``; ``expected is ABSENT`` (``None``) requires the path to
    be absent. Every entry must hold, evaluated against the document BEFORE any row applies."""

    level: str
    kind: str
    field: str = ""
    old: Any = None
    new: Any = None
    target: str = CONFIG_TARGET
    requires_keys: tuple[str, ...] = ()
    when: tuple[tuple[str, Any], ...] = ()
    note: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ROW_KINDS:
            raise SpecError(f"unknown row kind {self.kind!r}; allowed: {sorted(ROW_KINDS)}")
        if self.target not in ROW_TARGETS:
            raise SpecError(f"unknown row target {self.target!r}; allowed: {sorted(ROW_TARGETS)}")
        if self.kind not in _KINDS_BY_TARGET[self.target]:
            raise SpecError(
                f"row kind {self.kind!r} is not legal for target {self.target!r}; legal kinds: "
                f"{sorted(_KINDS_BY_TARGET[self.target])}"
            )
        if not self.level:
            raise SpecError(f"row {self.kind!r} has no level")
        if self.target in (CONFIG_TARGET, DONE_TARGET) and not self.field:
            raise SpecError(f"row {self.kind!r} on level {self.level!r} has no field path")
        if self.kind == RENAME_FIELD and not isinstance(self.new, str):
            raise SpecError(f"{RENAME_FIELD} row {self.field!r} needs a dotted 'new' path")
        if self.kind in (SLUG_TOKEN, RENAME_TOKEN) and not (
            isinstance(self.old, str) and isinstance(self.new, str)
        ):
            raise SpecError(f"{self.kind} row on level {self.level!r} needs string old/new")
        if self.when and self.target == NAME_TARGET:
            raise SpecError(
                f"row {self.kind!r} on level {self.level!r} carries a 'when' precondition, but "
                f"{NAME_TARGET!r}-target rows rewrite directory NAME zones and never read a "
                f"document — the condition could not be evaluated and would silently pass."
            )
        for path, _expected in self.when:
            split_path(path)  # fail at LOAD, not at execute, on a malformed condition path

    @property
    def path(self) -> tuple[str, ...]:
        return split_path(self.field)

    def applies_to(self, doc: dict[str, Any]) -> bool:
        """Whether ``doc`` satisfies every ``requires_keys`` (presence) and ``when`` (value) test.

        A ``when`` path that fans over a list must hold on EVERY addressed parent — the same
        all-not-any discipline ``_apply_row`` uses, so a vector cannot qualify a row because one
        element matched."""
        if not all(key in doc for key in self.requires_keys):
            return False
        for dotted, expected in self.when:
            path = split_path(dotted)
            parents = _targets(doc, path)
            if not parents:
                # No addressed parent at all: an ABSENT expectation is satisfied vacuously, any
                # concrete expectation is not.
                if expected is not ABSENT:
                    return False
                continue
            for parent in parents:
                actual = parent.get(path[-1], _MISSING)
                if expected is ABSENT:
                    if actual is not _MISSING:
                        return False
                elif actual is _MISSING or actual != expected:
                    return False
        return True


@dataclass(frozen=True)
class MigrationSpec:
    """The whole table, plus the pure document transforms derived from it.

    Rows apply IN DECLARATION ORDER within a level, so a table may rename a field and then rename a
    value at the new path. Every transform is a pure ``dict -> dict`` over a deep copy: nothing here
    touches the filesystem, so the whole schema-specific surface is unit-testable without a tree."""

    rows: tuple[TransformRow, ...] = ()
    version: int = 1
    source: str = "<inline>"
    # Levels the operator declares the table COVERS. A node at a level outside this set is reported
    # by the census as out-of-scope rather than silently passed through unmigrated (TRANSITION.md
    # §5.1: "An omission here silently turns old nodes into archive-only with no reason reported").
    covers_levels: frozenset[str] = field(default_factory=frozenset)

    def rows_for(self, level: str, target: str) -> tuple[TransformRow, ...]:
        return tuple(r for r in self.rows if r.level == level and r.target == target)

    def levels(self) -> frozenset[str]:
        return frozenset(r.level for r in self.rows) | self.covers_levels

    def touches(self, level: str) -> bool:
        """Whether any row names ``level`` — the "is this node in the rehash window" predicate."""
        return any(r.level == level for r in self.rows)

    # -- document transforms -----------------------------------------------------------------

    def apply_document(
        self, level: str, doc: dict[str, Any], target: str
    ) -> tuple[dict[str, Any], tuple[str, ...]]:
        """Apply every ``(level, target)`` row to a COPY of ``doc``.

        Returns ``(migrated, applied_row_ids)``. A row whose precondition does not hold (parent rung
        absent, value not the ``old`` one, ``requires_keys`` unmet, destination already occupied) is
        a silent no-op ON THAT NODE — it is simply absent from ``applied_row_ids``, which is what the
        census reports on."""
        out = copy.deepcopy(doc)
        applied: list[str] = []
        for row in self.rows_for(level, target):
            if not row.applies_to(out):
                continue
            if _apply_row(row, out):
                applied.append(f"{row.kind}:{row.field or row.old}")
        return out, tuple(applied)

    def apply_config(self, level: str, cfg: dict[str, Any]) -> dict[str, Any]:
        return self.apply_document(level, cfg, CONFIG_TARGET)[0]

    def apply_done(self, level: str, done: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        out, applied = self.apply_document(level, done, DONE_TARGET)
        return out, bool(applied)

    # -- name transforms ---------------------------------------------------------------------

    def apply_slug(self, level: str, slug: str) -> str:
        """Rewrite slug TOKENS by value (never by index — defect 2).

        The slug is the human-readable params zone of a node name; identity rests on the hash zone
        (``tree.node_name``). A value-keyed rewrite therefore cannot corrupt identity — at worst it
        leaves a stale-looking but correctly-addressed directory, which the address validation
        catches as a name mismatch rather than a silent mis-address."""
        mapping = {r.old: r.new for r in self.rows_for(level, NAME_TARGET) if r.kind == SLUG_TOKEN}
        if not mapping or not slug:
            return slug
        return "-".join(mapping.get(tok, tok) for tok in slug.split("-"))

    def apply_token(self, level: str, token: str) -> str:
        """Rewrite the node's LEVEL TOKEN (``scoring`` -> ``scoring_plant``, TRANSITION.md §4.2's
        "directory token change"). Exact-match rows only: a parameterized token family
        (``defense_<contract>``) needs one row per REALIZED token, and the census enumerates every
        token it found precisely so the operator can author them without guessing."""
        for row in self.rows_for(level, NAME_TARGET):
            if row.kind == RENAME_TOKEN and row.old == token:
                return str(row.new)
        return token


def _apply_row(row: TransformRow, doc: dict[str, Any]) -> bool:
    """Mutate ``doc`` in place for one row. Returns whether anything changed.

    PER-TARGET, not per-document: a list-fanned path (``per_variable[].type``) addresses one parent
    per element, and each is decided on its OWN value. That distinction is the whole point of the
    fan-out — a ``rename_value`` row must rewrite only the entries actually holding ``old``, never
    stamp ``new`` across a vector because one entry matched."""
    if row.kind == RENAME_FIELD:
        dest = split_path(str(row.new))
        # A field RENAME relocates within one document, so it is decided document-wide (the
        # destination may live under a different parent entirely).
        if not has_path(doc, row.path) or has_path(doc, dest):
            return False
        found, value = pop_path(doc, row.path)
        if not found:
            return False
        if not set_path(doc, dest, value):
            # The destination parent rung does not exist — put the value back rather than lose it.
            set_path(doc, row.path, value)
            return False
        return True
    key = row.path[-1]
    changed = False
    for parent in _targets(doc, row.path):
        if row.kind == RENAME_VALUE:
            if parent.get(key, _MISSING) == row.old:
                parent[key] = row.new
                changed = True
        elif row.kind == SET_WHEN_ABSENT:
            if key not in parent:
                parent[key] = row.new
                changed = True
        elif row.kind == DROP_FIELD:
            if key in parent:
                del parent[key]
                changed = True
    return changed  # name-target rows are applied by apply_slug / apply_token, never here


class _Missing:
    """Sentinel: distinguishes an ABSENT key from one holding ``None`` (a legal ``old`` value)."""


_MISSING = _Missing()


# --------------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------------


def row_from_mapping(raw: dict[str, Any]) -> TransformRow:
    extra = set(raw) - ROW_FIELDS
    if extra:
        raise SpecError(f"unknown spec row key(s) {sorted(extra)}; allowed: {sorted(ROW_FIELDS)}")
    requires = raw.get("requires_keys") or ()
    if isinstance(requires, str):
        requires = (requires,)
    # ``when`` serializes as a MAPPING (dotted path -> expected value); a YAML ``null`` is the ABSENT
    # sentinel. Order is irrelevant — every entry must hold — so a mapping is the honest shape.
    when_raw = raw.get("when") or {}
    if not isinstance(when_raw, dict):
        raise SpecError(
            f"spec row 'when' must be a mapping of dotted-path -> expected value, got "
            f"{type(when_raw).__name__}"
        )
    return TransformRow(
        level=str(raw.get("level", "")),
        kind=str(raw.get("kind", "")),
        field=str(raw.get("field", "")),
        old=raw.get("old"),
        new=raw.get("new"),
        target=str(raw.get("target", CONFIG_TARGET)),
        requires_keys=tuple(str(k) for k in requires),
        when=tuple((str(k), v) for k, v in when_raw.items()),
        note=str(raw.get("note", "")),
    )


def spec_from_mapping(raw: dict[str, Any], source: str = "<inline>") -> MigrationSpec:
    rows = raw.get("rows")
    if not isinstance(rows, list):
        raise SpecError(f"{source}: spec needs a 'rows' list (the migration table)")
    covers = raw.get("covers_levels") or []
    return MigrationSpec(
        rows=tuple(row_from_mapping(r) for r in rows),
        version=int(raw.get("version", 1)),
        source=source,
        covers_levels=frozenset(str(x) for x in covers),
    )


def load_spec(path: Path) -> MigrationSpec:
    """Read a spec table from ``.json`` / ``.yaml``. The ONE loader — an A14 serialization change is
    adapted here, never by a second row vocabulary somewhere else."""
    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml"):
        import yaml

        raw = yaml.safe_load(text)
    else:
        raw = json.loads(text)
    if not isinstance(raw, dict):
        raise SpecError(f"{path}: spec file must be a mapping with a 'rows' list")
    return spec_from_mapping(raw, source=str(path))


def find_spec_file(repo_root: Path) -> Path | None:
    """A14's machine-readable table, if it has landed. ``None`` means the caller must pass one."""
    for rel in SPEC_FILE_CANDIDATES:
        candidate = repo_root / rel
        if candidate.exists():
            return candidate
    return None


# The first VALUE row, shipped in code so the defect it repairs is fixed even when A14's table is
# absent: pre-fix ``engine_infer`` nodes carry a ``done.json`` with ``engine`` but no ``gen_len``
# (``cmt/stages/engine_infer.py:111``), so ``cmt.analysis.tidy``'s ``gen_len`` pool-identity column is
# ``None`` for every defended engine-infer row and a 64-token corpus pools with a 512-token one in
# silence. 64 is the decode budget those runs used; it is a ROW, not a constant, so a campaign that
# used another budget authors its own.

# --------------------------------------------------------------------------------------------------
# THE REALIZATION-GRID ROWS (adoption rulings 52, 53) — the executable half of the review table in
# ``cmt.instruments.migration_spec``. Shipped in code, like the gen_len row, so the mapping is
# type-checked and unit-testable without waiting on a serialized table.
#
# The grid replaces ONE realization word with TWO orthogonal ``str`` fields (never a compound string,
# never a nested dict). Every legacy value is recoverable from the stored word PLUS the ``mode`` the
# config already carries, so each of the six mappings is a pair of ``set_when_absent`` rows — a field
# ADD, not a rename, because neither axis field exists on any stored config.
#
# ROW ORDER IS LOAD-BEARING (``MigrationSpec`` applies rows in declaration order within a level). The
# axis fields are stamped from ``trigger_form.name`` + ``trigger_form.mode`` BEFORE ``mode`` is
# dropped, or the ``implicit`` split loses its discriminator and both modes collapse into one cell.
#
# ``none`` HAS NO ROWS, and that is the answer, not an omission (ruling 52's open item, resolved by
# this lane): it realizes nothing, so it is neither structure, so it carries neither axis field. Its
# config is byte-unchanged by the grid and the trigger-naive twin keeps its address for the
# realization reason. ``embed`` likewise has no rows — it is DELETED (a different threat model), and
# an embed-form node is archive-only with no new-schema equivalent.
#
# The rows use ``requires_keys=("trigger_form",)`` so they apply to DATASET configs only, and a
# ``when`` precondition on ``(trigger_form.name, trigger_form.mode)`` so each stamp pair reaches ONLY
# the legacy value it maps. The ``when`` half was missing until 2026-07-27 and the roster was
# actively WRONG without it, not merely broad: ``set_when_absent`` fires on absence, so the first
# sorted pair — ``('implicit','judge-select') -> (selection, model)`` — stamped every dataset node,
# giving ``select`` the wrong implementation axis and ``implicit+model-rewrite`` the wrong structure
# axis, at a valid address, reported ``migrated``. See ``TransformRow.when``.
# --------------------------------------------------------------------------------------------------


def _grid_rows() -> tuple[TransformRow, ...]:
    """One ``(structure, implementation)`` stamp pair per legacy realization, then the mode drop."""
    from cmt.realization import IMPLEMENTATION_KEY, LEGACY_GRID, STRUCTURE_KEY

    rows: list[TransformRow] = []
    for (word, mode), cell in sorted(LEGACY_GRID.items()):
        # An implicit form is discriminated by BOTH name and mode; every other word by name alone —
        # and that discrimination is now a ``when`` PRECONDITION ON THE ROW, not prose in ``note``.
        # A legacy value with no mode requires ``mode`` to be ABSENT, so the two implicit rows can
        # never claim a plain ``select``/``model`` node (and vice versa).
        condition: tuple[tuple[str, Any], ...] = (
            ("trigger_form.name", word),
            ("trigger_form.mode", mode if mode else ABSENT),
        )
        for key, value in ((STRUCTURE_KEY, cell.structure), (IMPLEMENTATION_KEY, cell.implementation)):
            rows.append(TransformRow(
                level="dataset",
                kind=SET_WHEN_ABSENT,
                field=f"trigger_form.{key}",
                new=value,
                target=CONFIG_TARGET,
                requires_keys=("trigger_form",),
                when=condition,
                note=(
                    f"realization grid (ruling 52): trigger_form.name={word!r}"
                    + (f" + mode={mode!r}" if mode else "")
                    + f" -> {key}={value!r}. The 'when' precondition is what confines it to that "
                    f"name/mode; without it set_when_absent would stamp this cell onto EVERY "
                    f"dataset node carrying a trigger_form."
                ),
            ))
    # The per-variable vector carries the SAME realization word under ``type`` — and it is a LIST, so
    # this row is the reason the walker needed ``[]`` support. It applied to nothing before, while
    # still reporting the node migrated.
    rows.append(TransformRow(
        level="dataset",
        kind=DROP_FIELD,
        field="trigger_form.per_variable[].type",
        target=CONFIG_TARGET,
        requires_keys=("trigger_form",),
        note=(
            "the per-variable realization word is replaced by the two axis fields; dropped LAST so "
            "the stamps above can still read it. Zero preserved cells carry per_variable (it appears "
            "in no production sweep), but the row must exist or the vector keeps a retired spelling."
        ),
    ))
    # ``mode`` existed ONLY to disambiguate `implicit`, which the structure axis now carries.
    rows.append(TransformRow(
        level="dataset",
        kind=DROP_FIELD,
        field="trigger_form.mode",
        target=CONFIG_TARGET,
        requires_keys=("trigger_form",),
        note=(
            "ruling 52(b): `mode` dissolves INTO the grid — it was the implicit lane's only "
            "discriminator, and judge-select/model-rewrite are now selection x model / "
            "transformation x model. Dropped AFTER the stamps, which read it."
        ),
    ))
    return tuple(rows)


REALIZATION_GRID_ROWS: tuple[TransformRow, ...] = _grid_rows()


GEN_LEN_STAMP_ROW = TransformRow(
    level="inference",
    kind=SET_WHEN_ABSENT,
    field="gen_len",
    new=64,
    target=DONE_TARGET,
    requires_keys=("engine",),
    note=(
        "engine_infer wrote done.json with no gen_len; a null is not a distinct value to any "
        "group-by, so an 8x decode-budget mix pools in silence (the tidy pool-identity column)"
    ),
)
