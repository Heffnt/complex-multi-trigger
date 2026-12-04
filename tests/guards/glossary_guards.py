"""The September-glossary statute loader + the compiled-table renderer (D25 ``compiled-channels``).

``vqc/september-glossary.yaml`` is the machine-readable home of every term the September campaign
invented or repurposed. It exists because a campaign's jargon is *shared knowledge with no home*:
each term was coined in a session, spelled slightly differently in the next one, and re-explained in
whichever README section happened to need it. That is the C2 ``one-name`` failure one level above
code — the concept splits before any symbol does — and the D25 remedy is the same: put the terms in
a registry and COMPILE the table into the surfaces that need it, rather than re-explaining them.

This module owns three things and nothing else:

* **the load + schema access** (:func:`load_terms`, :func:`term_by_name`) — the single parse of the
  statute, so no consumer re-reads the YAML;
* **the home resolver** (:func:`resolve_home`) — every row names what OWNS its term, and the
  resolver proves that owner is live. A glossary whose homes are prose descriptions is a second
  description of the code, which is exactly the artifact D25 deletes; a resolvable home makes each
  row a POINTER at the owner instead;
* **the compiled table** (:func:`render_glossary_table`) — what the marker blocks in
  ``sweeps/september/README.md`` and ``vqc/impl/S1-september.md`` render, so both channels state the
  terms once, from the registry.

**Five home kinds, because September's terms own five different kinds of thing** (:data:`HOME_KINDS`).
A term that names a function is not the same object as one that names a hashed config field, one
that names a legal VALUE of such a field, one whose referent is a campaign convention with no code
at all, or one that has been proposed and not built. Collapsing them into "a dotted path" would have
forced the rows with no symbol either out of the registry (leaving September's most-used words —
the SCREENING and STRICT bars — undefined) or into a fake home. Each kind therefore carries its own
proof obligation, and the ``absent`` kind carries the tier-O ANTI-GUARD shape this tree already
uses: a proposed term asserts its token appears NOWHERE in ``cmt`` code, so the commit that
implements it turns the row red and forces it to graduate to a real home at the point of build.

**The ban seam.** A retired spelling is banned by the ``VOCABULARY`` statute
(``tests/guards/vocabulary.py``), never here. This registry ROUTES to that statute through
``vocab_concept`` and mirrors only spellings in the owning row's ``banned`` tuple. A glossary that
could mint its own ban would be a second vocabulary statute — the D2 failure this registry exists
to prevent, committed by the registry itself.

**Definitions are intent, not fact.** A row's ``definition`` is hand-written on purpose: it says
what the term means to this campaign, which no registry derives. What is FACT — the home, the
status, the spelling — is what the guard grades and what the compiled table renders.
"""
from __future__ import annotations

import importlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from tests.guards.home_guards import REPO_ROOT, source_files_containing

GLOSSARY_PATH: Path = REPO_ROOT / "vqc" / "september-glossary.yaml"

#: The separator between a compound home's container and the thing looked up inside it.
HOME_SEP = "::"

#: How a row's ``home`` is proved live. Each kind is a different proof obligation, not a formatting
#: variant — see the module docstring.
#:
#: ``symbol``  — a dotted ref that imports and ``getattr``-walks (a constant, function, class,
#:               property, or module).
#: ``field``   — ``<dotted owner>.<field>``: a dataclass / annotated field, which ``getattr`` cannot
#:               see when it carries no class-level default. This is what a HASHED CONFIG KEY is,
#:               and most September knobs are exactly that.
#: ``value``   — ``<dotted container>::<literal>``: a legal value of a closed vocabulary (a
#:               frozenset, tuple, or dict of registered names). The term names the VALUE, so the
#:               proof is membership, not existence — a value silently dropped from its registry is
#:               precisely the failure a dotted-path check would miss.
#: ``prose``   — ``<repo-relative file>::<fragment>``: a campaign convention with no code home,
#:               deliberately (``cmt/metrics/plantedness.py`` refuses to register the campaign's
#:               bar: *the campaign's bar is the campaign's*, D15). The proof is that the file still
#:               carries the fragment, so the row rots loudly rather than quietly.
#: ``absent``  — a token that must appear NOWHERE in ``cmt`` code: the anti-guard for a ``proposed``
#:               term. It goes red the day the term is implemented, forcing graduation.
HOME_KINDS = frozenset({"symbol", "field", "value", "prose", "absent"})

#: The lifecycle states a term may be in. ``diagnostic-only`` is a first-class status, not a hedge:
#: September ran knobs (decision magnification, the row loss weights) purely to LEARN something, and
#: a term whose referent must never appear in a reported experiment is a different object from a
#: live one. ``proposed`` is a term that has been spoken but not built — it MUST carry an ``absent``
#: home, so the registry can never quietly claim code that does not exist.
VALID_STATUS = frozenset({"live", "diagnostic-only", "retired", "proposed"})

#: Who invented the spelling. Absent for a term the field already had (``ASR``, ``perplexity``);
#: recorded for one this project coined, because a coined term looks exactly like a standard one to
#: a reader who was not in the session that coined it.
VALID_COINED_BY = frozenset({"Tom", "agent", "Fable", "Codex"})

#: The section a term belongs to — the compiled table's grouping, in render order. The order is the
#: pipeline's: what the trigger is, what is built from it, what the backdoor makes the model do, how
#: it is trained, how it is read, who reads it, and how the runs are managed.
GROUP_ORDER: tuple[str, ...] = (
    "trigger",
    "data",
    "setting",
    "training",
    "metric",
    "judge",
    "ops",
)

#: Every schema field a row must carry. Spelled once here; the guard parametrizes over it (D3).
REQUIRED_FIELDS: tuple[str, ...] = (
    "term",
    "aliases",
    "banned",
    "definition",
    "home",
    "home_kind",
    "group",
    "introduced",
    "status",
)


def load_terms() -> list[dict[str, Any]]:
    """The parsed glossary rows. Fails loud on a missing/empty/malformed statute (C3)."""
    raw = yaml.safe_load(GLOSSARY_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(
            f"{GLOSSARY_PATH} must be a non-empty YAML list of glossary rows; got {type(raw)}"
        )
    for row in raw:
        if not isinstance(row, dict) or "term" not in row:
            raise ValueError(f"malformed glossary row (need at least a term): {row!r}")
    return raw


def term_by_name(term: str) -> dict[str, Any]:
    """The one row spelled ``term``; fail loud when absent (never a silent default)."""
    for row in load_terms():
        if row["term"] == term:
            return row
    raise KeyError(f"no glossary row for {term!r} in {GLOSSARY_PATH}")


def spellings(row: dict[str, Any]) -> tuple[str, ...]:
    """A row's canonical term plus its accepted aliases — the tuple the uniqueness guard grades.

    Aliases are graded WITH the term because the failure they exist to prevent is exactly a
    collision: two rows accepting the same alias make that alias ambiguous, which is the C2 harm
    (a reader's search splits) arriving through a spelling neither row owns."""
    return (str(row["term"]), *(str(a) for a in row.get("aliases", ()) or ()))


def duplicate_spellings(rows: list[dict[str, Any]]) -> tuple[str, ...]:
    """Ambiguous term/alias claims, compared case-insensitively and reported in row order.

    This is the ONE implementation of the uniqueness rule. The test calls it for both the live
    registry and its witness rows so the witness cannot drift into a hand-written approximation of
    the guard it is meant to kill (D2/D8).
    """
    seen: dict[str, str] = {}
    clashes: list[str] = []
    for row in rows:
        owner = str(row["term"])
        for spelling in spellings(row):
            key = spelling.casefold()
            if key in seen and seen[key] != owner:
                clashes.append(f"{spelling!r} claimed by both {seen[key]!r} and {owner!r}")
            seen[key] = owner
    return tuple(clashes)


def resolve_home(row: dict[str, Any]) -> object:
    """Prove a row's ``home`` is live and return what it resolved to; raise when it is not.

    A dangling home is a dead pointer wearing a live one's clothes: the term survives the deletion
    of the thing it names, and the glossary silently becomes a description of a tree that no longer
    exists. That is the failure this resolver fences, and each :data:`HOME_KINDS` kind gets the
    proof its own referent admits."""
    home = str(row["home"])
    kind = str(row["home_kind"])
    if kind not in HOME_KINDS:
        raise ValueError(f"{row['term']}: unknown home_kind {kind!r}")
    if kind == "symbol":
        return _resolve_symbol(home)
    if kind == "field":
        owner_ref, _, field_name = home.rpartition(".")
        owner = _resolve_symbol(owner_ref)
        declared = {
            **getattr(owner, "__dataclass_fields__", {}),
            **getattr(owner, "__annotations__", {}),
        }
        if field_name not in declared:
            raise AttributeError(
                f"{row['term']}: {owner_ref} declares no field {field_name!r} "
                f"(declared: {sorted(declared)})"
            )
        return declared[field_name]
    if kind == "value":
        container_ref, literal = _split_compound(row, home)
        container = _resolve_symbol(container_ref)
        if callable(container):
            # A closed vocabulary is often reached through its zero-arg ACCESSOR rather than its
            # private container (``attack.available()``), and the accessor is the route a consumer
            # is supposed to take (D2). Calling it keeps the row pointed at the public seam instead
            # of forcing the glossary to name a private dict the tree does not want read directly.
            container = container()
        if isinstance(container, str) or not isinstance(container, Iterable):
            raise TypeError(
                f"{row['term']}: {container_ref} must resolve to a non-string iterable "
                f"container, got {type(container).__name__}"
            )
        members = list(container)
        if literal not in members:
            raise LookupError(
                f"{row['term']}: {literal!r} is not a member of {container_ref} "
                f"(members: {sorted(str(m) for m in members)})"
            )
        return literal
    if kind == "prose":
        rel, fragment = _split_compound(row, home)
        path = REPO_ROOT / rel
        if not path.is_file():
            raise FileNotFoundError(f"{row['term']}: prose home {rel!r} does not exist")
        if fragment not in path.read_text(encoding="utf-8", errors="replace"):
            raise LookupError(
                f"{row['term']}: {rel!r} no longer carries the fragment {fragment!r} — the "
                f"convention moved or was renamed; re-point the row at where it lives now"
            )
        return fragment
    offenders = source_files_containing(home)
    if offenders:
        raise LookupError(
            f"{row['term']}: the token {home!r} now appears in {offenders} — the term is no "
            f"longer proposed; graduate the row to a real home and drop the anti-guard"
        )
    return home


def _split_compound(row: dict[str, Any], home: str) -> tuple[str, str]:
    """Split a ``value`` / ``prose`` home into its two halves; fail loud on a missing separator."""
    left, sep, right = home.partition(HOME_SEP)
    if not sep or not left or not right:
        raise ValueError(
            f"{row['term']}: a {row['home_kind']!r} home must be spelled "
            f"'<container>{HOME_SEP}<lookup>'; got {home!r}"
        )
    return left, right


def _resolve_symbol(dotted: str) -> object:
    """The longest-importable-prefix walk shared by the ``symbol`` / ``field`` / ``value`` kinds."""
    parts = dotted.split(".")
    module = None
    consumed = 0
    for i in range(len(parts), 0, -1):
        try:
            module = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        consumed = i
        break
    if module is None:
        raise ImportError(f"no importable module prefix in {dotted!r}")
    obj: object = module
    trailing = parts[consumed:]
    for offset, attr in enumerate(trailing):
        try:
            obj = getattr(obj, attr)
        except AttributeError as exc:
            if offset == len(trailing) - 1:
                raise
            missing = ".".join(parts[: consumed + offset + 1])
            raise ImportError(
                f"intermediate module segment {missing!r} does not resolve in {dotted!r}"
            ) from exc
    return obj


def statute_banned_spellings() -> frozenset[str]:
    """Every spelling the VOCABULARY statute actively bans as ``cmt`` code text.

    A glossary row's ``banned`` tuple may be drawn only from its owning concept's subset of this
    set: the row mirrors a ban, never mints one.
    """
    from tests.guards.vocabulary import VOCABULARY

    return frozenset(s for entry in VOCABULARY for s in entry.banned)


def statute_bans_by_concept() -> dict[str, frozenset[str]]:
    """The vocabulary statute's concept -> retired-spellings map (the ban ownership seam)."""
    from tests.guards.vocabulary import VOCABULARY

    return {entry.concept: frozenset(entry.banned) for entry in VOCABULARY}


def vocab_concepts() -> frozenset[str]:
    """Every VOCABULARY concept name — the set a row's ``vocab_concept`` must resolve in."""
    from tests.guards.vocabulary import VOCABULARY

    return frozenset(entry.concept for entry in VOCABULARY)


def _cell(text: str) -> str:
    """One markdown table cell: whitespace flattened, pipes escaped."""
    return " ".join(str(text).split()).replace("|", "\\|")


def render_glossary_table() -> str:
    """The compiled glossary — the body of both marker blocks (D25).

    Grouped by :data:`GROUP_ORDER`, and within a group in registry order: the YAML's order is the
    reading order (what the trigger is before the data built from it, the metric before the bar read
    off it), and re-sorting alphabetically would destroy the only ordering the registry carries.

    Renders the term, its aliases, its retired spellings, the definition, the home, and the status.
    It does NOT render ``introduced`` / ``coined_by`` / the ban's routing id: those answer "where did
    this word come from", which a reader needs at the registry when reconstructing a decision, and
    not every time they look a word up."""
    rows = load_terms()
    lines = [
        f"{len(rows)} September terms, compiled from the registry `vqc/september-glossary.yaml` "
        "(D25 — the terms are defined ONCE, there; this table is generated from it). A term's "
        "**home** is what owns it: a code symbol, a hashed config field, a legal value of a closed "
        "vocabulary, a `file::fragment` for a campaign convention that deliberately has no code "
        "home, or — for a `proposed` term — the token that must still appear nowhere in `cmt`. The "
        "guard `tests/guards/test_bb_september_glossary.py` fails when any of those stops holding. "
        "Retired spellings are **banned, not deprecated** (C2); each ban is made by the vocabulary "
        "statute and only mirrored here.",
    ]
    for group in GROUP_ORDER:
        in_group = [r for r in rows if r["group"] == group]
        if not in_group:
            continue
        lines += [
            "",
            f"**{group}**",
            "",
            "| Term | Banned | Definition | Home | Status |",
            "|---|---|---|---|---|",
        ]
        for row in in_group:
            aliases = tuple(str(a) for a in row.get("aliases", ()) or ())
            term = f"`{row['term']}`"
            if aliases:
                term += " (" + ", ".join(f"`{a}`" for a in aliases) + ")"
            banned = ", ".join(f"`{b}`" for b in row.get("banned", ()) or ()) or "—"
            lines.append(
                f"| {term} | {banned} | {_cell(row['definition'])} | "
                f"`{row['home']}` | {row['status']} |"
            )
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover — the human-readable report
    terms = load_terms()
    by_status: dict[str, int] = {}
    for r in terms:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    dead: list[tuple[str, str, str]] = []
    for r in terms:
        try:
            resolve_home(r)
        except Exception as exc:  # noqa: BLE001 — the report names every failure kind
            dead.append((str(r["term"]), str(r["home"]), f"{type(exc).__name__}: {exc}"))
    print(
        f"september glossary: {len(terms)} terms "
        f"({', '.join(f'{n} {s}' for s, n in sorted(by_status.items()))})"
    )
    for term, home, exc in dead:
        print(f"  DEAD HOME  {term}: {home}\n             {exc}")
    if not dead:
        print("  every home resolves")
