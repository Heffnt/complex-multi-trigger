"""The ``--execute`` gate splits an address mismatch BY NAME ZONE, and only the identity arm aborts.

Scope: unit over the zone predicate, plus one seam-level pass through the CLI on a synthetic tree.

**Why the split exists.** ``plan.validate_addresses`` reports one sentence — "the recomputed name
differs from the name on disk" — for two findings that have nothing in common:

* the HASH (or token) zone differs: the config sitting in the directory does not address that
  directory under this build's materializer and hasher. The tool is reading a tree it does not
  understand and its plan describes something else. That must abort, and it still does.
* only the SLUG zone differs, hash zone byte-identical: the live hasher agrees with the tree
  exactly, and the live *slugger* does not. That is the ``migrated-nodes-carry-a-stale-params-slug``
  defect — 408 nodes of the preserved a123 corpus carry a correct hash beside a stale directory
  NAME, and since ``Node.ensure`` resolves the FULL name they are unreachable until renamed.

Renaming them is the repair. With the two findings collapsed, the guard fired on all 408 and refused
to run the only thing that fixes them — a check blocking its own remedy, and (worse) blaming "the
live hasher" for what the slugger found. So the gate is SPLIT rather than deleted or flagged past:
the dangerous direction is a hash-zone divergence classified as a cosmetic repair, and that is what
the witness fault ``mismatch-zone-hash-divergence-reads-as-slug-repair`` restores.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cmt.artifact_tree import tree as _tree
from cmt.instruments.tree_migration import __main__ as cli
from cmt.instruments.tree_migration.plan import (
    ZONE_HASH,
    ZONE_SLUG,
    ZONE_TOKEN,
    ZONE_UNPARSED,
    AddressMismatch,
    mismatch_zone,
    partition_mismatches,
)
from cmt.sweep import expand as _expand

_P = Path("/nonexistent")


def _mm(on_disk: str, recomputed: str) -> AddressMismatch:
    return AddressMismatch(path=_P, on_disk=on_disk, recomputed=recomputed)


# --- the zone predicate ---------------------------------------------------------------------------


def test_a_slug_only_difference_is_the_repair() -> None:
    """The measured shape: the retired realization word and a deleted slot in the params zone, with
    the hash zone byte-identical."""
    m = _mm("dataset+sst2-insertion-all-x-s0+0123456789ab", "dataset+sst2-insert-x-s0+0123456789ab")
    assert m.zone == ZONE_SLUG
    assert m.is_slug_repair


def test_a_hash_zone_difference_is_NEVER_a_repair() -> None:
    """THE claim, and the dangerous direction. Identical token, identical slug, one differing hash
    character: the config does not address its own directory, so the plan is not describing this
    tree and nothing about it may be waved through as cosmetic."""
    m = _mm("dataset+sst2-insert-x-s0+0123456789ab", "dataset+sst2-insert-x-s0+0123456789ac")
    assert m.zone == ZONE_HASH
    assert not m.is_slug_repair


def test_a_hash_difference_wins_over_a_simultaneous_slug_difference() -> None:
    """A mismatch that spans zones reports the AUTHORITATIVE one. Ordering the slug test first would
    let any hash divergence hide behind a slug drift that accompanied it — which is exactly the
    combination a migration produces when it is genuinely wrong."""
    m = _mm("dataset+stale-s0+0123456789ab", "dataset+fresh-s0+ffffffffffff")
    assert m.zone == ZONE_HASH
    assert not m.is_slug_repair


def test_a_token_difference_is_not_a_repair_either() -> None:
    """The token zone is authoritative too: it is the level a consumer resolves through."""
    m = _mm("scan_train+shap+0123456789ab", "scan_infer+shap+0123456789ab")
    assert m.zone == ZONE_TOKEN
    assert not m.is_slug_repair


def test_an_appearing_or_vanishing_slug_is_still_the_slug_zone() -> None:
    """``node_name`` omits the separator entirely for an empty slug, so a level that gains or loses a
    slug builder changes the name's SHAPE. Both directions are slug-zone, both are repairs."""
    gains = _mm("interp+0123456789ab", "interp+cka-L5+0123456789ab")
    loses = _mm("interp+cka-L5+0123456789ab", "interp+0123456789ab")
    assert gains.zone == ZONE_SLUG and gains.is_slug_repair
    assert loses.zone == ZONE_SLUG and loses.is_slug_repair


def test_an_unparseable_name_is_conservative_not_cosmetic() -> None:
    """No parseable zones means no EVIDENCE the hash zone is intact, and absence of evidence is not
    a licence to mutate. It falls in the abort arm."""
    m = _mm("dataset+not-a-node-name", "dataset+sst2-insert-x-s0+0123456789ab")
    assert m.zone == ZONE_UNPARSED
    assert not m.is_slug_repair


def test_the_partition_is_total_and_order_preserving() -> None:
    """Every mismatch lands in exactly one arm — a new zone constant cannot silently fall out of the
    gate by matching neither branch."""
    repair_a = _mm("function+01+0123456789ab", "function+0011+0123456789ab")
    diverge = _mm("function+01+0123456789ab", "function+01+ffffffffffff")
    repair_b = _mm("probe+old+aaaaaaaaaaaa", "probe+new+aaaaaaaaaaaa")
    repairs, divergences = partition_mismatches((repair_a, diverge, repair_b))
    assert repairs == (repair_a, repair_b)
    assert divergences == (diverge,)
    assert len(repairs) + len(divergences) == 3


def test_mismatch_zone_is_the_one_spelling_the_property_uses() -> None:
    """``is_slug_repair`` must not become a second, drifting predicate."""
    for on_disk, recomputed in (
        ("function+01+0123456789ab", "function+0011+0123456789ab"),
        ("function+01+0123456789ab", "function+01+ffffffffffff"),
        ("nonsense", "function+01+0123456789ab"),
    ):
        m = _mm(on_disk, recomputed)
        assert m.zone == mismatch_zone(on_disk, recomputed)
        assert m.is_slug_repair == (mismatch_zone(on_disk, recomputed) == ZONE_SLUG)


# --- the CLI gate, on a synthetic tree ------------------------------------------------------------


def _function_node(art: Path, truth_table: str) -> Path:
    """A function node addressed by the live slug builder and hasher — never a hand-written name."""
    cfg: dict[str, Any] = {"truth_table": truth_table}
    path = art / _tree.node_name("function", _expand.slug_for("function", cfg) or "", cfg)
    path.mkdir(parents=True, exist_ok=True)
    _tree.atomic_write_json(path / "config.json", cfg)
    return path


def _empty_spec(tmp_path: Path) -> Path:
    path = tmp_path / "spec.json"
    path.write_text(json.dumps({"rows": []}), encoding="utf-8")
    return path


def _run(art: Path, spec: Path, out: Path, *, execute: bool) -> int:
    argv = [str(art), "--spec", str(spec), "--out", str(out)]
    if execute:
        argv.append("--execute")
    return cli.main(argv)


def test_execute_PROCEEDS_through_a_stale_slug_and_renames_it(tmp_path: Path) -> None:
    """The repair itself. The directory carries a slug no builder emits beside the correct hash —
    the preserved corpus's exact shape — and the run must fix it rather than refuse to look at it."""
    art = tmp_path / "artifacts"
    node = _function_node(art, "01")
    stale = node.parent / f"function+STALE+{node.name.rsplit('+', 1)[1]}"
    node.rename(stale)

    rc = _run(art, _empty_spec(tmp_path), tmp_path / "plan.jsonl", execute=True)

    assert rc == 0
    assert not stale.exists()
    assert (art / node.name / "config.json").exists()


def test_execute_ABORTS_on_a_forged_hash_zone(tmp_path: Path) -> None:
    """The guard's original job, untouched: a config that does not address its own directory means
    this build disagrees with the tree about IDENTITY."""
    art = tmp_path / "artifacts"
    forged = art / "function+01+ffffffffffff"
    forged.mkdir(parents=True)
    _tree.atomic_write_json(forged / "config.json", {"truth_table": "0110"})

    rc = _run(art, _empty_spec(tmp_path), tmp_path / "plan.jsonl", execute=True)

    assert rc == 3
    assert forged.exists(), "the aborting run must not have touched anything"


def test_a_stale_slug_beside_a_forged_hash_still_aborts(tmp_path: Path) -> None:
    """One divergence poisons the run even when repairs outnumber it — the abort is over the
    DIVERGENCE arm, never over a ratio."""
    art = tmp_path / "artifacts"
    node = _function_node(art, "01")
    node.rename(node.parent / f"function+STALE+{node.name.rsplit('+', 1)[1]}")
    forged = art / "function+0110+ffffffffffff"
    forged.mkdir(parents=True)
    _tree.atomic_write_json(forged / "config.json", {"truth_table": "0110"})

    assert _run(art, _empty_spec(tmp_path), tmp_path / "plan.jsonl", execute=True) == 3


def test_the_dry_run_reports_both_arms_separately(tmp_path: Path, capsys: Any) -> None:
    """An operator must be able to read WHICH component disagrees off the report, because the two
    findings call for opposite actions."""
    art = tmp_path / "artifacts"
    node = _function_node(art, "01")
    node.rename(node.parent / f"function+STALE+{node.name.rsplit('+', 1)[1]}")
    forged = art / "function+0110+ffffffffffff"
    forged.mkdir(parents=True)
    _tree.atomic_write_json(forged / "config.json", {"truth_table": "0110"})

    assert _run(art, _empty_spec(tmp_path), tmp_path / "plan.jsonl", execute=False) == 0
    printed = capsys.readouterr().out
    assert "1 SLUG-REPAIR" in printed
    assert "1 DIVERGENCE" in printed
    assert f"DIVERGENCE[{ZONE_HASH}]" in printed
