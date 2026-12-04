"""The EQUIVALENCE VERIFIER — what licenses reusing a checkpoint under a new address.

TRANSITION.md §5.2: *"A verification mode that proves equivalence. The old tool checked
byte-exactness. Ours checks the weaker, correct thing: the ordered ``{input, output}`` projection
matches. Metadata renames are expected; training consumed only those two fields, so that is the
criterion that licenses reusing a checkpoint under a new address."*

Two projections are compared, not one.

**The ordered ``{input, output}`` projection.** Read through the canonical split reader
(``artifact_tree.tree.read_row_grid`` / ``read_jsonl``), never a re-spelled ``row-*`` glob — the
row-grid LAYOUT has exactly one home and a hand-rolled read key changes no content hash, so it
mis-joins in silence while every identity guard stays green.

**The per-row ``attackable`` counts.** ``cmt/stages/scoring.py:118-124`` computes the ASR/FTR
DENOMINATOR as the count of rows whose ``meta.true_label`` differs from ``meta.target_label``. That
denominator is invisible in the ``{input, output}`` projection: a migration that shifted which rows
are attackable would leave inputs and outputs byte-identical while moving every target_rate. At the
Stage-D exit gate — which compares imported cells against natively retrained ones (§5.3 safeguard 3)
— a denominator shift is INDISTINGUISHABLE from seed noise. So it is checked here, per row, where it
is still cheap and unambiguous.

``attackable`` is reported as ``None`` (UNAVAILABLE, never silently 0) when the records do not carry
both label fields — a pre-consolidation record shape, or a filler split, which has no presence and no
truth table. An unavailable count is a REPORTED gap, not a pass.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cmt.artifact_tree import tree

from cmt.instruments.tree_migration.traverse import DATASET_PAYLOAD_SUBDIRS

# The two fields training consumed. Everything else in a record is metadata whose spelling the
# migration is allowed to change.
TRAINED_FIELDS: tuple[str, str] = ("input", "output")

# The label pair whose inequality defines an attackable row (``cmt/stages/scoring.py:122``).
TRUE_LABEL_FIELD = "true_label"
TARGET_LABEL_FIELD = "target_label"


@dataclass(frozen=True)
class SplitVerdict:
    split: str
    projection_equal: bool
    n_before: int
    n_after: int
    # ``{row key: count}`` per side; a value of ``None`` at a key means the records could not answer.
    attackable_before: dict[str, int | None]
    attackable_after: dict[str, int | None]
    detail: str = ""

    @property
    def attackable_equal(self) -> bool:
        return self.attackable_before == self.attackable_after

    @property
    def attackable_available(self) -> bool:
        return all(v is not None for v in self.attackable_before.values()) and bool(
            self.attackable_before
        )


@dataclass(frozen=True)
class EquivalenceVerdict:
    node_before: Path
    node_after: Path
    splits: tuple[SplitVerdict, ...] = ()

    @property
    def equivalent(self) -> bool:
        """Every split's ordered ``{input, output}`` projection matches AND no available
        ``attackable`` count moved. An UNAVAILABLE count never counts as agreement."""
        return bool(self.splits) and all(
            s.projection_equal and s.attackable_equal for s in self.splits
        )

    def unavailable_splits(self) -> tuple[str, ...]:
        return tuple(s.split for s in self.splits if not s.attackable_available)

    def as_dict(self) -> dict[str, Any]:
        return {
            "before": str(self.node_before),
            "after": str(self.node_after),
            "equivalent": self.equivalent,
            "attackable_unavailable": list(self.unavailable_splits()),
            "splits": [
                {
                    "split": s.split,
                    "projection_equal": s.projection_equal,
                    "attackable_equal": s.attackable_equal,
                    "n_before": s.n_before,
                    "n_after": s.n_after,
                    "detail": s.detail,
                }
                for s in self.splits
            ],
        }


def projection(records: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """The ordered ``{input, output}`` projection — the ONLY fields training consumed."""
    return [tuple(str(rec.get(f, "")) for f in TRAINED_FIELDS) for rec in records]  # type: ignore[misc]


def attackable_count(records: list[dict[str, Any]]) -> int | None:
    """Rows whose ``meta.true_label != meta.target_label`` — the ASR/FTR denominator.

    ``None`` when ANY record lacks either label field: the count is then UNAVAILABLE, and reporting
    a partial count as a number would be exactly the silent denominator shift this check exists to
    catch."""
    total = 0
    for rec in records:
        meta = rec.get("meta")
        if not isinstance(meta, dict):
            return None
        if TRUE_LABEL_FIELD not in meta or TARGET_LABEL_FIELD not in meta:
            return None
        if meta[TRUE_LABEL_FIELD] != meta[TARGET_LABEL_FIELD]:
            total += 1
    return total


def _read_split(node: Path, split: str) -> dict[str, list[dict[str, Any]]]:
    """``{row key: records}`` for one split, read through the canonical row-grid home.

    A flat split (``filler/samples.jsonl`` — no truth table applies, so no ``row-*`` grid) is
    reported under the single key ``""``."""
    split_dir = node / split
    if not split_dir.is_dir():
        return {}
    rows = tree.row_dirs(split_dir)
    if rows:
        return {p.name: tree.read_jsonl(p / "samples.jsonl") for p in rows}
    flat = split_dir / "samples.jsonl"
    return {"": tree.read_jsonl(flat)} if flat.exists() else {}


def verify_node(
    before: Path, after: Path, *, splits: tuple[str, ...] = DATASET_PAYLOAD_SUBDIRS
) -> EquivalenceVerdict:
    """Compare two materializations of the same dataset node.

    ``before`` is typically a quarantined / snapshot copy and ``after`` the migrated node; the
    function is symmetric and does not care which is which."""
    verdicts: list[SplitVerdict] = []
    for split in splits:
        left = _read_split(before, split)
        right = _read_split(after, split)
        if not left and not right:
            continue
        keys = sorted(set(left) | set(right))
        equal = True
        detail = ""
        n_before = sum(len(v) for v in left.values())
        n_after = sum(len(v) for v in right.values())
        for key in keys:
            lp = projection(left.get(key, []))
            rp = projection(right.get(key, []))
            if lp != rp:
                equal = False
                detail = (
                    f"row {key or '(flat)'}: {len(lp)} vs {len(rp)} records, first divergence at "
                    f"index {_first_divergence(lp, rp)}"
                )
                break
        verdicts.append(
            SplitVerdict(
                split=split,
                projection_equal=equal,
                n_before=n_before,
                n_after=n_after,
                attackable_before={k: attackable_count(left.get(k, [])) for k in keys},
                attackable_after={k: attackable_count(right.get(k, [])) for k in keys},
                detail=detail,
            )
        )
    return EquivalenceVerdict(node_before=before, node_after=after, splits=tuple(verdicts))


def _first_divergence(left: list[tuple[str, str]], right: list[tuple[str, str]]) -> int:
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return min(len(left), len(right))
