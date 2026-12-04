"""The debt-ledger anti-guard registry + health reporter (VQC B2; constitution "The debt ledger").

``vqc/ledger.yaml`` is the single machine-readable home for everything known-to-be-not-yet-true.
An entry MAY declare an ``anti_guard`` — a dotted ref to a zero-arg callable HERE that asserts the
gap STILL EXISTS (xfail-strict semantics: the commit that closes a gap without clearing its entry
goes red, forcing graduation at the point of fix). The runner in ``test_bb_ledger.py``
parametrizes over the YAML (D3 — the entry list is spelled once, in the ledger).

Tier-O pending-fence entries do NOT duplicate their check: the ``HOMES`` row owns its anti-guard
(``tests/guards/canonical_homes.py``); the ledger callable REFERENCES it by row name, and goes red
with a graduate-the-entry message the moment the row itself graduates (one home for the check).

Ledger HEALTH is a trend, never a scalar: ``python -m tests.guards.ledger_guards`` prints counts
by kind and the oldest entries — reported, never asserted (a count gate would be Goodharted by
deleting entries; the constitution reads deletions paired with graduations instead).
"""
from __future__ import annotations

import datetime as _dt
import importlib
from pathlib import Path
from typing import Any, Callable

import yaml

from tests.guards.home_guards import REPO_ROOT

LEDGER_PATH: Path = REPO_ROOT / "vqc" / "ledger.yaml"

# Constitution article ids resolvable by `cites` — DERIVED from the CANON registry (B4
# graduated the frozen set), plus the intent ids (P-a..P-g, anchored in spec/intent.md). A retired
# article's tombstone keeps its id so the id is never reused, but it is no longer law to cite.
from tests.guards.canon import CANON as _CANON

KNOWN_ARTICLE_IDS: frozenset[str] = frozenset(
    {article.code for article in _CANON if not article.retired} | {f"P-{c}" for c in "abcdefg"}
)

VALID_KINDS: frozenset[str] = frozenset(
    {"pending-fence", "descent", "alignment"}
)


def load_ledger() -> list[dict[str, Any]]:
    """The parsed ledger entries. Fails loud on a missing/empty/malformed file (C3)."""
    raw = yaml.safe_load(LEDGER_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{LEDGER_PATH} must be a non-empty YAML list of entries; got {type(raw)}")
    for entry in raw:
        if not isinstance(entry, dict) or "id" not in entry:
            raise ValueError(f"malformed ledger entry (need at least an id): {entry!r}")
    return raw


def resolve_anti_guard(dotted: str) -> Callable[[], None]:
    """Resolve an entry's ``anti_guard`` dotted ref to its zero-arg callable; fail loud when the
    module or attribute does not exist (a dangling ref is a dead check, not a soft skip)."""
    module_name, _, attr = dotted.rpartition(".")
    module = importlib.import_module(module_name)
    fn = getattr(module, attr)
    if not callable(fn):
        raise TypeError(f"anti_guard ref {dotted!r} resolves to a non-callable {fn!r}")
    return fn


# ---------------------------------------------------------------------------
# Bootstrap-entry anti-guards: each asserts the phase's landing artifact does NOT exist yet, so
# the commit that lands the artifact without clearing the entry goes red at that commit.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Tier-O entries: reference the HOMES row's OWN anti-guard (never duplicate the check).
# ---------------------------------------------------------------------------


def _home_anti_guard(row_name: str) -> None:
    """Run the tier-O ``HOMES`` row's own anti-guard. If the row is gone or no longer tier-O, the
    divergence was consolidated — go red so the ledger entry graduates at the point of fix."""
    from tests.guards.canonical_homes import HOMES

    row = next((h for h in HOMES if h.name == row_name), None)
    assert row is not None and row.tier == "O" and row.anti_guard is not None, (
        f"HOMES row {row_name!r} is no longer a tier-O pending row — its divergence was "
        f"consolidated; clear the corresponding ledger entry in the same commit"
    )
    row.anti_guard()


def o_standardize_still_open() -> None:
    _home_anti_guard("`_standardize` — mean-0/SD-1 column standardization")


# ---------------------------------------------------------------------------
# Descent-entry anti-guards: assert the specific gap is still open, so the commit that closes it
# without clearing its entry goes red at that commit.
# ---------------------------------------------------------------------------


def pool_validity_still_unenforced() -> None:
    """``POOL_IDENTITY_KEYS`` is declared but has no ENFORCING consumer (TRANSITION.md §4.6).

    The pooling-validity rule — never pool ``target_rate`` / ASR / FTR across two judges or two generation
    lengths — used to live in ``cmt/analysis/pool_guard.py`` as ``assert_poolable``. That function
    had ZERO callers anywhere in ``cmt/``: an unenforced rule whose only reader was its own test.
    Phase 1 deleted the module and folded the KEY SET into ``cmt.analysis.tidy`` (structural: a key
    that stops being a tidy column is now a load-time failure). The REFUSAL half lands with the
    Phase-5 fragment join pass, the one place cross-corpus pooling happens.

    This asserts the gap is still open two ways: no module re-defines the deleted check, and
    ``POOL_IDENTITY_KEYS`` is still referenced only by its own defining module. The commit that
    wires a real consumer goes red HERE and must graduate ``pool-validity-unenforced``."""
    from tests.guards.home_guards import defining_files, source_files_containing

    resurrected = defining_files("assert_poolable") + defining_files("PoolValidityError")
    assert not resurrected, (
        f"the pooling check is back at {sorted(resurrected)!r} — graduate the ledger entry "
        f"`pool-validity-unenforced` in the same commit"
    )
    consumers = [
        rel for rel in source_files_containing("POOL_IDENTITY_KEYS", exempt_docstrings=True)
        if rel != "cmt/analysis/tidy.py"
    ]
    assert not consumers, (
        f"POOL_IDENTITY_KEYS now has consumer(s) {sorted(consumers)!r} — the pooling-validity rule "
        f"is enforced again; graduate the ledger entry `pool-validity-unenforced` in this commit "
        f"(D7: the claim is covered once a consumer holds the keys constant)"
    )


# ---------------------------------------------------------------------------
# Health reporter (a report, never a gate).
# ---------------------------------------------------------------------------


def _health_report(entries: list[dict[str, Any]]) -> str:
    by_kind: dict[str, int] = {}
    for e in entries:
        by_kind[e.get("kind", "?")] = by_kind.get(e.get("kind", "?"), 0) + 1
    today = _dt.date.today()
    dated = sorted(
        (e for e in entries if isinstance(e.get("created"), _dt.date)),
        key=lambda e: e["created"],
    )
    lines = [f"ledger: {len(entries)} open entries ({LEDGER_PATH})"]
    lines += [f"  {kind}: {n}" for kind, n in sorted(by_kind.items())]
    lines.append("oldest:")
    for e in dated[:5]:
        age = (today - e["created"]).days
        lines.append(f"  {e['id']:<24} {e['created']}  ({age}d)  {e.get('title', '')[:70]}")
    lines.append(
        "health is a TREND: compare across commits; deletions must pair with graduations."
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(_health_report(load_ledger()))
