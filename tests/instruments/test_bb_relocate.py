"""The relocation instrument must be safe on a corpus that has no second copy.

Scope: unit/seam, over REAL temp artifact trees. No GPU, no network, no torch.

This instrument physically moves node subtrees on a production cluster where, for all but 42 of
2,030 function dirs, the bytes on disk are the only ones in existence. Every safety property it
claims is therefore tested in BOTH directions, because a refusal path that cannot actually refuse is
worse than no refusal path at all — it is a refusal path an operator trusts:

* the FALSE-POSITIVE direction — a wholly legitimate plan passes the audit and executes. Without
  this, an instrument that refused everything would look maximally careful and be useless, and every
  "is it refused?" assertion below would pass for the wrong reason;
* the FALSE-NEGATIVE direction — one test per refusal: a cross-device plan, a plan covering an
  ``a123`` node, a plan covering an ``undecidable`` node, an occupied destination, a source that is
  not a node, a destination that does not mirror its source, a census that is not the one the plan
  was computed from, a partial census, a reversal whose source has come back;
* the DURABILITY direction — a dry run mutates nothing, an execute moves whole subtrees and writes a
  manifest that matches the disk, a kill mid-run leaves an ACCURATE manifest, a resumed run
  completes the remainder exactly once, and a full round trip restores the tree byte-for-byte
  (compared as a complete listing plus a sha256 per file, not as a spot check).

The fixture trees are built by the LIVE expander through the read-side census's own fixture helpers,
so "a123", "non-a123" and "undecidable" here mean what they mean on the production tree — a
hand-written directory name would make every membership assertion true by construction.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path, PurePosixPath
from typing import Any

import pytest

from cmt.artifact_tree import tree as artifact_tree
from cmt.instruments import read_census
from cmt.instruments.read_census import A123Index, run_read_census
from cmt.instruments.relocate import audit as auditing
from cmt.instruments.relocate import execute as executing
from cmt.instruments.relocate import plan as planning
from cmt.instruments.relocate.__main__ import main as relocate_main
from cmt.instruments.relocate.manifest import (
    RECORD_MOVED,
    ManifestError,
    read_manifest,
    write_plan_manifest,
)
from cmt.instruments.tree_migration.execute import QUARANTINE_MARKER, quarantine_is_protected
from cmt.trigger_logic import TruthTable

# The census's own fixture helpers: one definition of what a HEALTHY node looks like, shared with
# the instrument that classifies it. A second fixture builder here would let this file's "healthy"
# drift from the census's, and every membership assertion below reads the census's answer.
from tests.instruments.test_bb_read_census import (
    _DATASET_BLOCK,
    _OTHER_DATASET_BLOCK,
    _TRAINING_CFG,
    ARITY1,
    ARITY2,
    _dataset_levels,
    _write_node,
    a123_index_over,
    healthy_tree,
)

# === fixtures ===================================================================================


def _no_specs(base: Path) -> Path:
    """An EXISTING sweeps dir with no a123 specs — the expectation a synthetic (digest-free)
    census legitimately matches. It must exist: a nonexistent path is a typo'd --sweeps-dir and
    refuses (the provenance expectation cannot be established from a path that is not there)."""
    d = base / "sweeps-with-no-specs"
    d.mkdir(exist_ok=True)
    return d


def relocation_tree(root: Path) -> dict[str, Path]:
    """A tree with all three membership classes present, and a MIXED function dir.

    ``function+<arity1>`` hosts BOTH the a123 dataset and a non-a123 one, which is the production
    shape (membership is a dataset-level property; one function dir hosts cells from several
    sweeps). If every function dir were pure, a planner that moved whole function dirs would pass
    every test in this file."""
    handles = healthy_tree(root)
    truth_table = TruthTable.from_str(ARITY1)
    function = handles[f"function:{ARITY1}"]
    for level in _dataset_levels(_OTHER_DATASET_BLOCK, truth_table):
        dataset = _write_node(function, "dataset", level.config, slug=level.slug)
        handles["dataset:other"] = dataset
        handles["training:other"] = _write_node(dataset, "training", _TRAINING_CFG)
    return handles


def a123_index() -> A123Index:
    """The index that makes exactly ``(arity1, _DATASET_BLOCK)`` an a123 member."""
    return a123_index_over((_DATASET_BLOCK, ARITY1))


def write_census(root: Path, out: Path, *, index: A123Index | None = None, limit: int | None = None) -> Path:
    census = run_read_census(root, a123_index=index if index is not None else a123_index(), limit=limit)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(census.as_dict(), indent=2), encoding="utf-8")
    return out


def snapshot(root: Path) -> dict[str, str]:
    """A COMPLETE listing of ``root``: every path, with a sha256 for every file.

    Byte-for-byte means byte-for-byte. A spot check on two directories would pass a round trip that
    silently dropped a ``done.json``."""
    out: dict[str, str] = {}
    if not root.exists():
        return out
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        out[rel] = "<dir>" if path.is_dir() else hashlib.sha256(path.read_bytes()).hexdigest()
    return out


@pytest.fixture()
def tree(tmp_path: Path) -> dict[str, Any]:
    """artifacts root + handles + a census report on disk + the default relocate destination."""
    artifacts = tmp_path / "cmt-output"
    artifacts.mkdir()
    handles = relocation_tree(artifacts)
    census_path = write_census(artifacts, tmp_path / "census.json")
    return {
        "artifacts": artifacts,
        "handles": handles,
        "census": census_path,
        "manifest": tmp_path / "plan.jsonl",
        "destination": planning.default_destination(
            planning.MODE_RELOCATE, artifacts, "2026-08-01"
        ),
        # The a123 provenance expectation for this fixture: the synthetic index carries no spec
        # digests, and a sweeps dir with no specs legitimately expects none — the audit must
        # never be pointed at the REPO's sweeps/ from a fixture, or every test would assert
        # against whatever specs happen to sit there today.
        "sweeps": _no_specs(tmp_path),
    }


def build(tree: dict[str, Any], *, mode: str = planning.MODE_RELOCATE) -> planning.RelocationPlan:
    """Plan + write the manifest, exactly as the ``plan`` subcommand does."""
    census = planning.load_census(tree["census"])
    destination = (
        tree["destination"]
        if mode == planning.MODE_RELOCATE
        else planning.default_destination(mode, tree["artifacts"], "2026-08-01")
    )
    plan = planning.build_relocation_plan(
        census, mode=mode, artifacts=tree["artifacts"], destination=destination
    )
    write_plan_manifest(tree["manifest"], plan)
    return plan


def rel_of(tree: dict[str, Any], key: str) -> str:
    return tree["handles"][key].relative_to(tree["artifacts"]).as_posix()


def rewrite_rows(manifest_path: Path, mutate) -> None:
    """Hand-edit the manifest's ``planned`` records — the hostile-input path the audit exists for.

    A plan is a file on disk. It can be produced by a buggy planner, edited by a well-meaning
    operator, or carried over from a different tree; the audit's job is to be the thing that catches
    that, so the tests hand it exactly those files."""
    lines = manifest_path.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    for line in lines:
        record = json.loads(line)
        if record.get("record") == "planned":
            record = mutate(record)
            if record is None:
                continue
        out.append(json.dumps(record, sort_keys=True))
    manifest_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def rewrite_header(manifest_path: Path, mutate) -> None:
    """Hand-edit the manifest's ``header`` record — the other half of the hostile-input path."""
    lines = manifest_path.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    for line in lines:
        record = json.loads(line)
        if record.get("record") == "header":
            record = mutate(record)
        out.append(json.dumps(record, sort_keys=True))
    manifest_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def audit_of(tree: dict[str, Any]) -> auditing.AuditReport:
    return auditing.audit_plan(
        read_manifest(tree["manifest"]),
        planning.load_census(tree["census"]),
        sweeps_dir=tree["sweeps"],
    )


def reasons(report: auditing.AuditReport) -> set[str]:
    return {v.reason for v in report.violations}


# === the plan: what is selected, and what is never selected =====================================


def test_only_the_non_a123_dataset_subtrees_are_planned(tree: dict[str, Any]) -> None:
    """The move set is exactly the non-a123 dataset roots — not the a123 one, not the function dirs.

    The function dirs are the load-bearing negative: their a123 column is ``undecidable`` (membership
    is a dataset-level property, so a node above the dataset rung has no answer), and one of them
    hosts an a123 dataset. A seed predicate written as "not a123" instead of "is non-a123" selects
    them, and moving one would carry a confirmed a123 subtree out of the live tree."""
    plan = build(tree)
    assert {row.src_rel for row in plan.rows} == {
        rel_of(tree, f"dataset:{ARITY2}"), rel_of(tree, "dataset:other")
    }
    assert all(row.level == "dataset" for row in plan.rows)
    assert all(row.a123 == read_census.NON_A123 for row in plan.rows)
    assert [row.index for row in plan.rows] == [0, 1]


def test_a_partial_census_cannot_authorize_a_plan(tmp_path: Path) -> None:
    """A census that stopped early cannot say what it did not visit, and "absent from the report"
    must never become "safe to move".

    Asked of BOTH gates. The audit is the one execution actually holds (``run --execute`` re-runs
    it), so a partiality question asked only by the planner is asked of the one artifact an operator
    can hand-edit — and "plan from a complete census, execute against a partial one" is a supported
    sequence of CLI invocations."""
    artifacts = tmp_path / "cmt-output"
    artifacts.mkdir()
    relocation_tree(artifacts)
    census_path = write_census(artifacts, tmp_path / "partial.json", limit=2)
    census = planning.load_census(census_path)
    with pytest.raises(planning.PlanRefused, match="PARTIAL"):
        planning.build_relocation_plan(
            census, mode=planning.MODE_RELOCATE, artifacts=artifacts,
            destination=tmp_path / "elsewhere",
        )

    complete = write_census(artifacts, tmp_path / "complete.json")
    plan = planning.build_relocation_plan(
        planning.load_census(complete), mode=planning.MODE_RELOCATE, artifacts=artifacts,
        destination=tmp_path / "elsewhere",
    )
    manifest_path = tmp_path / "plan.jsonl"
    write_plan_manifest(manifest_path, plan)
    rewrite_header(manifest_path, lambda record: {
        **record, "census": str(census_path),
        "census_digest": planning.census_digest(census_path),
    })
    assert auditing.CENSUS_PARTIAL in reasons(
        auditing.audit_plan(
            read_manifest(manifest_path), census, sweeps_dir=_no_specs(tmp_path)
        )
    )


def test_an_incomplete_a123_index_cannot_authorize_a_relocation(tmp_path: Path) -> None:
    """With no expandable a123 spec the census degrades every node to undecidable. The plan would
    then be empty — correct, but an empty plan is a confusing way to report a broken index."""
    artifacts = tmp_path / "cmt-output"
    artifacts.mkdir()
    relocation_tree(artifacts)
    broken = A123Index(pairs=frozenset(), specs=("a123_x.yaml",), failures=(("a123_x.yaml", "boom"),))
    census_path = write_census(artifacts, tmp_path / "census.json", index=broken)
    with pytest.raises(planning.PlanRefused, match="INCOMPLETE"):
        planning.build_relocation_plan(
            planning.load_census(census_path), mode=planning.MODE_RELOCATE,
            artifacts=artifacts, destination=tmp_path / "elsewhere",
        )


# === the false-positive direction: a legitimate plan passes, and executes ========================


def test_a_legitimate_plan_passes_the_audit(tree: dict[str, Any]) -> None:
    """THE false-positive test. Every refusal assertion in this file is worthless without it: an
    audit that refused every plan would satisfy all of them."""
    build(tree)
    report = audit_of(tree)
    assert report.passed, report.as_dict()
    assert report.violations == ()
    assert report.rows == 2
    # The covered set is the two dataset roots PLUS the training node under each — the audit asks
    # its membership questions of everything that will physically travel, not of the row sources.
    assert report.covered_nodes == 4


def test_a_dry_run_writes_a_plan_and_mutates_nothing(tree: dict[str, Any]) -> None:
    """Dry run is the default. It produces a manifest and touches neither tree."""
    before = snapshot(tree["artifacts"])
    build(tree)
    report = executing.execute_relocation(tree["manifest"], tree["census"], execute=False, sweeps_dir=tree["sweeps"])
    assert report.executed is False
    assert report.moved == 0
    assert snapshot(tree["artifacts"]) == before
    assert not tree["destination"].exists(), "a dry run created the destination root"


def test_execute_moves_whole_subtrees_and_records_an_accurate_manifest(tree: dict[str, Any]) -> None:
    """Whole subtrees travel, the kept classes stay, and the manifest matches the disk exactly."""
    plan = build(tree)
    report = executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    assert report.executed is True and report.moved == 2

    # The moved subtrees are WHOLE: each dataset's training child came with it.
    for key in (f"dataset:{ARITY2}", "dataset:other"):
        src = tree["handles"][key]
        dest = tree["destination"] / src.relative_to(tree["artifacts"])
        assert not src.exists(), f"{key} is still in the live tree"
        assert (dest / "config.json").exists()
        assert any(child.name.startswith("training+") for child in dest.iterdir())

    # UNDECIDABLE and a123 stayed put.
    assert tree["handles"][f"dataset:{ARITY1}"].exists()
    assert tree["handles"][f"training:{ARITY1}"].exists()
    assert tree["handles"][f"function:{ARITY1}"].exists()
    assert tree["handles"][f"function:{ARITY2}"].exists()

    # The manifest is the record of FACT: one moved record per row, each naming a destination that
    # is there and a source that is not.
    manifest = read_manifest(tree["manifest"])
    assert sorted(manifest.moved) == [0, 1]
    for row in plan.rows:
        assert Path(manifest.moved[row.index]["abs_dest"]).exists()
        assert not Path(manifest.moved[row.index]["abs_src"]).exists()
    assert manifest.outstanding() == ()

    # The destination root is PROTECTED by the same marker the prior-art quarantine uses, so one
    # predicate recognizes every holding root this tree produces.
    assert quarantine_is_protected(tree["destination"])
    gate = json.loads((tree["destination"] / QUARANTINE_MARKER).read_text(encoding="utf-8"))
    assert "no delete path" in gate["release_gate"]


def test_a_second_execute_is_a_no_op(tree: dict[str, Any]) -> None:
    """Idempotence: re-running a finished plan moves nothing and corrupts nothing."""
    build(tree)
    executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    after_first = snapshot(tree["artifacts"]), snapshot(tree["destination"])
    again = executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    assert again.moved == 0 and again.healed == 0
    assert (snapshot(tree["artifacts"]), snapshot(tree["destination"])) == after_first


def test_a_round_trip_restores_the_tree_byte_for_byte(tree: dict[str, Any]) -> None:
    """The reversibility claim, tested as a claim about BYTES rather than about paths."""
    before = snapshot(tree["artifacts"])
    build(tree)
    executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    assert snapshot(tree["artifacts"]) != before  # the move really happened

    report = executing.reverse_relocation(tree["manifest"], execute=True)
    assert report.reversed_ == 2
    assert snapshot(tree["artifacts"]) == before

    # And the reversal is recorded, so a second reverse is a no-op rather than a second attempt.
    assert executing.reverse_relocation(tree["manifest"], execute=True).reversed_ == 0
    assert snapshot(tree["artifacts"]) == before


def test_a_reverse_dry_run_restores_nothing(tree: dict[str, Any]) -> None:
    build(tree)
    executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    moved = snapshot(tree["artifacts"])
    assert executing.reverse_relocation(tree["manifest"], execute=False).reversed_ == 0
    assert snapshot(tree["artifacts"]) == moved


# === the refusals, one test each ================================================================


def test_a_cross_device_plan_is_refused(tree: dict[str, Any], monkeypatch) -> None:
    """A cross-device move is not a rename: the convenience wrappers degrade it to copy-then-DELETE,
    which is the one operation that can lose a single-copy corpus. Refuse the whole run."""
    build(tree)
    artifacts = tree["artifacts"]

    def two_devices(path: Path) -> int:
        return 1 if artifacts in path.parents or path == artifacts else 2

    monkeypatch.setattr(planning, "device_of", two_devices)
    report = audit_of(tree)
    assert auditing.CROSS_DEVICE in reasons(report)

    before = snapshot(artifacts)
    with pytest.raises(executing.RelocationRefused):
        executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    assert snapshot(artifacts) == before


def test_a_plan_covering_an_a123_node_is_refused(tree: dict[str, Any]) -> None:
    """The refusal the whole instrument exists for."""
    build(tree)
    a123_rel = rel_of(tree, f"dataset:{ARITY1}")

    def point_at_a123(record: dict[str, Any]) -> dict[str, Any]:
        if record["index"] == 0:
            record["src"] = a123_rel
            record["dest"] = a123_rel
        return record

    rewrite_rows(tree["manifest"], point_at_a123)
    report = audit_of(tree)
    assert auditing.A123_IN_MOVE_SET in reasons(report)
    assert any(v.path == a123_rel for v in report.violations)

    before = snapshot(tree["artifacts"])
    with pytest.raises(executing.RelocationRefused):
        executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    assert snapshot(tree["artifacts"]) == before


def test_a_plan_covering_an_undecidable_node_is_refused(tree: dict[str, Any]) -> None:
    """UNDECIDABLE STAYS PUT, checked at DESCENDANT depth.

    The row here names a ``function+`` dir — whose own class is undecidable, and which hosts an a123
    dataset. An audit that only inspected row SOURCES would have to be right about the function
    dir's own class; this one is also right about everything travelling underneath it."""
    build(tree)
    function_rel = rel_of(tree, f"function:{ARITY1}")

    def point_at_function(record: dict[str, Any]) -> dict[str, Any]:
        if record["index"] == 0:
            record["src"] = function_rel
            record["dest"] = function_rel
        return record

    rewrite_rows(tree["manifest"], point_at_function)
    report = audit_of(tree)
    assert auditing.UNDECIDABLE_IN_MOVE_SET in reasons(report)
    assert auditing.A123_IN_MOVE_SET in reasons(report)

    before = snapshot(tree["artifacts"])
    with pytest.raises(executing.RelocationRefused):
        executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    assert snapshot(tree["artifacts"]) == before


def test_an_occupied_destination_is_refused(tree: dict[str, Any]) -> None:
    """Collision safety: a destination that already exists is never overwritten, never merged into."""
    plan = build(tree)
    occupied = plan.rows[0].target(tree["destination"])
    occupied.mkdir(parents=True)
    (occupied / "someone-elses-work.json").write_text("{}", encoding="utf-8")

    report = audit_of(tree)
    assert auditing.DESTINATION_EXISTS in reasons(report)

    before = snapshot(tree["artifacts"])
    with pytest.raises(executing.RelocationRefused):
        executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    assert snapshot(tree["artifacts"]) == before
    assert (occupied / "someone-elses-work.json").exists()


def test_duplicate_destinations_are_refused(tree: dict[str, Any]) -> None:
    build(tree)
    first = rel_of(tree, "dataset:other")

    def collide(record: dict[str, Any]) -> dict[str, Any]:
        record["dest"] = first
        return record

    rewrite_rows(tree["manifest"], collide)
    assert auditing.DUPLICATE_DESTINATION in reasons(audit_of(tree))


def test_a_source_that_is_not_a_node_is_refused(tree: dict[str, Any]) -> None:
    """No partial nodes: a row must be rooted at a NODE directory, or it moves a node's interior."""
    build(tree)
    interior = rel_of(tree, f"dataset:{ARITY2}") + "/backdoor"

    def point_at_interior(record: dict[str, Any]) -> dict[str, Any]:
        if record["index"] == 0:
            record["src"] = interior
            record["dest"] = interior
        return record

    rewrite_rows(tree["manifest"], point_at_interior)
    assert auditing.NOT_A_NODE in reasons(audit_of(tree))


def test_a_destination_that_does_not_mirror_its_source_is_refused(tree: dict[str, Any]) -> None:
    """A flattened destination severs a node from its lineage (and collides every dataset of every
    function into one directory)."""
    build(tree)

    def flatten(record: dict[str, Any]) -> dict[str, Any]:
        record["dest"] = record["src"].rsplit("/", 1)[-1]
        return record

    rewrite_rows(tree["manifest"], flatten)
    assert auditing.DEST_NOT_MIRRORED in reasons(audit_of(tree))


def test_nested_rows_are_refused(tree: dict[str, Any]) -> None:
    """Planned subtrees must be disjoint, or one row moves the ground out from under another."""
    plan = build(tree)
    # A child of row 0's own subtree: moving it separately would move a node's interior out from
    # under the row that is already taking the whole thing.
    parent = tree["artifacts"] / plan.rows[0].src_rel
    child = next(
        p for p in sorted(parent.iterdir()) if p.name.startswith("training+")
    ).relative_to(tree["artifacts"]).as_posix()

    def nest(record: dict[str, Any]) -> dict[str, Any]:
        if record["index"] == 1:
            record["src"] = child
            record["dest"] = child
        return record

    rewrite_rows(tree["manifest"], nest)
    assert auditing.NESTED_ROW in reasons(audit_of(tree))


def test_a_dropped_row_is_refused(tree: dict[str, Any]) -> None:
    """The audit re-derives the move set from the census, so a plan missing a row it should have —
    or carrying one it should not — diverges rather than quietly doing less."""
    build(tree)
    rewrite_rows(tree["manifest"], lambda record: None if record["index"] == 1 else record)
    report = audit_of(tree)
    assert auditing.PLAN_DIVERGES in reasons(report)
    assert auditing.COUNT_MISMATCH in reasons(report)


def test_a_plan_audited_against_a_different_census_is_refused(
    tree: dict[str, Any], tmp_path: Path
) -> None:
    """The plan, the audit and the execution must read ONE reading of the tree."""
    build(tree)
    other = tmp_path / "other-census.json"
    other.write_text(
        tree["census"].read_text(encoding="utf-8") + "\n", encoding="utf-8"
    )
    report = auditing.audit_plan(
        read_manifest(tree["manifest"]), planning.load_census(other), sweeps_dir=tree["sweeps"]
    )
    assert auditing.CENSUS_MISMATCH in reasons(report)


def test_a_missing_source_is_refused(tree: dict[str, Any]) -> None:
    """Neither end present means the plan describes a tree this is not."""
    plan = build(tree)
    gone = plan.rows[0].source(tree["artifacts"])
    os.rename(gone, gone.parent / "moved-by-someone-else")
    assert auditing.SOURCE_MISSING in reasons(audit_of(tree))


def test_reverse_refuses_when_the_source_has_come_back(tree: dict[str, Any]) -> None:
    """Reversal verifies BOTH ends before it touches either: a source that reappeared must never
    be overwritten by the copy at the destination — and, since the one-bad-row jam was fixed, the
    OTHER row is still restored while the resurrected one is refused BY NAME (an abort after the
    clean rows' work, never a silent success and never a whole-reversal wedge)."""
    plan = build(tree)
    executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    resurrected = plan.rows[0].source(tree["artifacts"])
    resurrected.mkdir(parents=True)
    (resurrected / "config.json").write_text("{}", encoding="utf-8")
    other = plan.rows[1]

    # Dry mode: loud, and nothing moves.
    before_dest = snapshot(tree["destination"])
    with pytest.raises(executing.RelocationRefused, match="recreated the source"):
        executing.reverse_relocation(tree["manifest"], execute=False)
    assert snapshot(tree["destination"]) == before_dest

    # Execute: the clean row is restored, the resurrected one is refused by name, exit is LOUD.
    with pytest.raises(executing.RelocationAborted, match="could NOT restore"):
        executing.reverse_relocation(tree["manifest"], execute=True)
    assert other.source(tree["artifacts"]).exists(), "the clean row must not be jammed"
    assert not other.target(tree["destination"]).exists()
    assert plan.rows[0].target(tree["destination"]).exists(), "the refused row stays put"
    assert (resurrected / "config.json").read_text(encoding="utf-8") == "{}"


# === interruption and resume ====================================================================


def test_an_interrupted_execute_leaves_an_accurate_manifest_and_resumes(
    tree: dict[str, Any], monkeypatch
) -> None:
    """Kill the run after the first move; the manifest must describe the disk, and a resumed run
    must finish the remainder exactly once."""
    plan = build(tree)
    calls: list[int] = []
    real_rename = executing.rename_node

    def die_after_one(src: Path, dest: Path) -> None:
        calls.append(1)
        if len(calls) > 1:
            raise OSError("simulated interruption")
        real_rename(src, dest)

    monkeypatch.setattr(executing, "rename_node", die_after_one)
    with pytest.raises(executing.RelocationAborted):
        executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])

    # ACCURATE, not optimistic: exactly one recorded move, and it is the one that happened.
    partial = read_manifest(tree["manifest"])
    assert len(partial.moved) == 1
    for record in partial.moved.values():
        assert Path(record["abs_dest"]).exists()
        assert not Path(record["abs_src"]).exists()
    assert len(partial.outstanding()) == 1

    monkeypatch.undo()
    resumed = executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    assert resumed.moved == 1, "a resumed run must do the remainder, not the whole plan again"
    final = read_manifest(tree["manifest"])
    assert sorted(final.moved) == [0, 1]
    assert final.outstanding() == ()
    for row in plan.rows:
        assert not row.source(tree["artifacts"]).exists()
        assert row.target(tree["destination"]).exists()


def test_a_move_that_landed_without_its_record_is_healed_not_repeated(
    tree: dict[str, Any], monkeypatch
) -> None:
    """The other interruption shape: the rename returned and the process died before the fsync.

    The move is a FACT the manifest has not caught up with. A resumed run must record it, never
    re-attempt it (there is nothing at the source to re-attempt) and never treat the row as lost."""
    plan = build(tree)
    row = plan.rows[0]
    executing.rename_node(row.source(tree["artifacts"]), row.target(tree["destination"]))

    report = executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    assert report.healed == 1 and report.moved == 1
    manifest = read_manifest(tree["manifest"])
    assert manifest.moved[row.index].get("healed") is True
    assert manifest.outstanding() == ()


# === quarantine mode ============================================================================


def test_quarantine_mode_moves_the_materializer_refused_nodes_into_the_protected_root(
    tmp_path: Path,
) -> None:
    """The prior-art operation, driven by the manifest-backed mechanism.

    The seed is the census's own ``legacy-config-schema`` finding — a config still spelling the
    retired block keys the live materializer refuses — and the destination is the EXISTING quarantine
    root helper, so this instrument and ``tree_migration`` put refused nodes in the same place."""
    artifacts = tmp_path / "cmt-output"
    artifacts.mkdir()
    handles = relocation_tree(artifacts)

    # Retire one dataset's schema: rename the live block key back to its pre-§1.2 spelling.
    victim = handles[f"dataset:{ARITY2}"]
    config = json.loads((victim / "config.json").read_text(encoding="utf-8"))
    config["trigger_form"] = config.pop("trigger_poisoning")
    (victim / "config.json").write_text(json.dumps(config), encoding="utf-8")

    census_path = write_census(artifacts, tmp_path / "census.json")
    manifest_path = tmp_path / "quarantine.jsonl"
    destination = planning.default_destination(planning.MODE_QUARANTINE, artifacts, "2026-08-01")
    plan = planning.build_relocation_plan(
        planning.load_census(census_path), mode=planning.MODE_QUARANTINE,
        artifacts=artifacts, destination=destination,
    )
    assert [row.src_rel for row in plan.rows] == [victim.relative_to(artifacts).as_posix()]
    assert "migrations" in destination.parts and destination.name.startswith("quarantine-")

    write_plan_manifest(manifest_path, plan)
    no_specs = _no_specs(tmp_path)
    assert auditing.audit_plan(
        read_manifest(manifest_path), planning.load_census(census_path), sweeps_dir=no_specs
    ).passed
    report = executing.execute_relocation(
        manifest_path, census_path, execute=True, sweeps_dir=no_specs
    )
    assert report.moved == 1
    assert not victim.exists()
    assert (destination / victim.relative_to(artifacts) / "config.json").exists()
    assert quarantine_is_protected(destination)
    # The healthy siblings are untouched — quarantine moves the refused node, not the tree.
    assert handles[f"dataset:{ARITY1}"].exists()
    assert handles["dataset:other"].exists()


def _retire_schema(node: Path) -> None:
    """Make ``node``'s config carry a RETIRED §1.2 block key — the quarantine seed predicate.

    The retired spellings are level-agnostic (``config_readability`` checks them for ANY level), so
    this is exactly as available on a ``training+`` or ``function+`` node as on a dataset — which is
    what makes the quarantine membership gate load-bearing rather than theoretical."""
    config = json.loads((node / "config.json").read_text(encoding="utf-8"))
    config["trigger_form"] = config.pop("trigger_poisoning", {"name": "insert"})
    (node / "config.json").write_text(json.dumps(config), encoding="utf-8")


@pytest.mark.parametrize("victim_key", [f"training:{ARITY1}", f"function:{ARITY1}"])
def test_a_retired_block_key_OUTSIDE_the_renamed_levels_is_never_a_quarantine_seed(
    tmp_path: Path, victim_key: str
) -> None:
    """The §1.2 blocks are DATASET blocks; the census checks them at every level, the mover must not.

    A ``function+`` config wearing ``trigger_form`` made the WHOLE FUNCTION SUBTREE — every dataset
    under it and every training node under those — a single quarantine row, and it audited CLEAN:
    corrupting a function config is exactly what stops the census verifying that function's
    identity, which turns every dataset beneath it ``undecidable`` and so unprotected by any
    membership class. A ``training+`` config wearing one is the same defect one rung down.

    The census must still REPORT it — that is its job, and the fix must not buy safety by going
    quiet — but nothing is moved on the strength of a rung the rename was never about."""
    artifacts = tmp_path / "cmt-output"
    artifacts.mkdir()
    handles = relocation_tree(artifacts)
    victim = handles[victim_key]
    _retire_schema(victim)
    census_path = write_census(artifacts, tmp_path / "census.json")
    census = planning.load_census(census_path)

    victim_rel = victim.relative_to(artifacts).as_posix()
    reported = next(n for n in census.nodes if n.path == victim_rel)
    assert read_census.LEGACY_CONFIG_SCHEMA in reported.reasons, "the census must still report it"
    assert planning.seeds(planning.MODE_QUARANTINE, census) == ()

    manifest_path = tmp_path / "quarantine.jsonl"
    plan = planning.build_relocation_plan(
        census, mode=planning.MODE_QUARANTINE, artifacts=artifacts,
        destination=planning.default_destination(
            planning.MODE_QUARANTINE, artifacts, "2026-08-01"
        ),
    )
    assert plan.rows == ()
    write_plan_manifest(manifest_path, plan)
    before = snapshot(artifacts)
    no_specs = _no_specs(tmp_path)
    assert auditing.audit_plan(read_manifest(manifest_path), census, sweeps_dir=no_specs).passed
    assert executing.execute_relocation(
        manifest_path, census_path, execute=True, sweeps_dir=no_specs
    ).moved == 0
    assert snapshot(artifacts) == before


def test_the_quarantine_membership_gate_refuses_a_confirmed_a123_node(tmp_path: Path) -> None:
    """``KEEP_CLASSES[quarantine]`` was EMPTY, which made the audit's membership gate a NO-OP.

    ``_membership_violations`` skips every node whose class is not in ``keep``; with an empty keep
    set the loop body is unreachable, so nothing about a quarantine plan was ever asked the one
    question the corpus cannot survive getting wrong. The seed predicate is the first gate and this
    is the second, independent one — the plan here is a hand-edited manifest, which is exactly the
    input the audit exists for."""
    artifacts = tmp_path / "cmt-output"
    artifacts.mkdir()
    handles = relocation_tree(artifacts)
    _retire_schema(handles[f"dataset:{ARITY2}"])
    census_path = write_census(artifacts, tmp_path / "census.json")
    manifest_path = tmp_path / "quarantine.jsonl"
    plan = planning.build_relocation_plan(
        planning.load_census(census_path), mode=planning.MODE_QUARANTINE, artifacts=artifacts,
        destination=planning.default_destination(
            planning.MODE_QUARANTINE, artifacts, "2026-08-01"
        ),
    )
    assert len(plan.rows) == 1
    write_plan_manifest(manifest_path, plan)

    a123_rel = handles[f"dataset:{ARITY1}"].relative_to(artifacts).as_posix()
    rewrite_rows(manifest_path, lambda record: {**record, "src": a123_rel, "dest": a123_rel})
    no_specs = _no_specs(tmp_path)
    report = auditing.audit_plan(
        read_manifest(manifest_path), planning.load_census(census_path), sweeps_dir=no_specs
    )
    assert auditing.A123_IN_MOVE_SET in reasons(report)
    assert any(v.path == a123_rel for v in report.violations)

    before = snapshot(artifacts)
    with pytest.raises(executing.RelocationRefused):
        executing.execute_relocation(manifest_path, census_path, execute=True, sweeps_dir=no_specs)
    assert snapshot(artifacts) == before


# === the manifest is the only record, so nothing routine may destroy it ==========================


def test_replanning_over_a_manifest_that_records_a_move_is_refused(tree: dict[str, Any]) -> None:
    """``plan --out <same file>`` is the DOCUMENTED next command after ``reverse <same file>``.

    Opened with ``"w"`` and no existence check, re-running it after a completed run erased every
    ``moved`` record: ``reverse`` then restored 0 of N and the relocated subtrees were stranded at
    the destination with no record that they had ever moved. The reversal record is the only thing
    making this instrument reversible."""
    plan = build(tree)
    # A manifest that records NOTHING may still be replanned — nothing has happened, so nothing is
    # lost. Without this the refusal would be a blanket one and the workflow would be unusable.
    write_plan_manifest(tree["manifest"], plan)

    executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    moved_before = read_manifest(tree["manifest"]).moved
    assert sorted(moved_before) == [0, 1]

    with pytest.raises(ManifestError, match="stranded"):
        write_plan_manifest(tree["manifest"], plan)
    assert read_manifest(tree["manifest"]).moved.keys() == moved_before.keys()

    # ...and through the CLI, where it must be an INPUT error (exit 2), not a silent success.
    assert relocate_main([
        "plan", str(tree["artifacts"]), "--mode", "relocate", "--census", str(tree["census"]),
        "--out", str(tree["manifest"]), "--stamp", "2026-08-01",
    ]) == 2
    assert executing.reverse_relocation(tree["manifest"], execute=True).reversed_ == 2


def test_a_truncated_final_record_survives_a_resume(tree: dict[str, Any]) -> None:
    """The recovery path the module designs for must not be the path that destroys the file.

    ``read_manifest`` deliberately tolerates a truncated FINAL line — "what an interruption
    mid-append looks like" — but the append landed ON that partial line, so the next read saw an
    unparseable record that was no longer last and raised ``ManifestError``. The manifest, the only
    thing making the move reversible, became permanently unreadable BY RESUMING. The corpus lives on
    CephFS, where a short write is a real failure mode, and it is the one this code claims to
    handle."""
    build(tree)
    with tree["manifest"].open("a", encoding="utf-8", newline="\n") as handle:
        handle.write('{"record": "moved", "index": 0, "abs_src": "C:\\Users\\pa')
    assert read_manifest(tree["manifest"]).moved == {}, "the partial record must not count as a move"

    report = executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    assert report.moved == 2
    manifest = read_manifest(tree["manifest"])  # must NOT raise
    assert sorted(manifest.moved) == [0, 1]
    assert executing.reverse_relocation(tree["manifest"], execute=True).reversed_ == 2


def test_run_after_reverse_re_executes_instead_of_reporting_a_silent_no_op(
    tree: dict[str, Any]
) -> None:
    """``reverse -> inspect -> re-run`` is the loop reversibility exists to enable.

    ``outstanding()`` filtered on ``moved`` alone and ignored ``undone``, while its sibling
    ``restorable()`` honoured it — the asymmetry was inside one class. So after a reversal every row
    still counted as done: ``run --execute`` printed ``=== EXECUTED ===``, ``already_done: N`` and
    exit 0 while the tree was never touched, and the operator was told the relocation had happened.
    """
    plan = build(tree)
    executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    executing.reverse_relocation(tree["manifest"], execute=True)
    for row in plan.rows:
        assert row.source(tree["artifacts"]).exists()

    again = executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    assert again.moved == 2 and again.already_done == 0
    for row in plan.rows:
        assert not row.source(tree["artifacts"]).exists()
        assert row.target(tree["destination"]).exists()

    # And the loop CLOSES: a row that is moved again is reversible again, so `undone` must track the
    # LATEST record rather than growing forever.
    assert executing.reverse_relocation(tree["manifest"], execute=True).reversed_ == 2
    for row in plan.rows:
        assert row.source(tree["artifacts"]).exists()


def test_an_interrupted_reverse_resumes_instead_of_jamming_itself_forever(
    tree: dict[str, Any]
) -> None:
    """The asymmetry with ``execute_relocation``'s heal branch, which was the whole bug.

    A reversal killed between a rename and its ``reversed`` record leaves that row's source present
    and its destination gone. Read as a refusal, that one row made the pre-flight reject the WHOLE
    reversal forever — every other row stranded at the destination with the instrument's only undo
    mechanism jammed, while the dry run kept reporting a restorable count that could never be
    reached."""
    plan = build(tree)
    before = snapshot(tree["artifacts"])
    executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])

    # The kill: row 1's reverse rename returned, the process died before its record was appended.
    victim = plan.rows[1]
    executing.rename_node(
        victim.target(tree["destination"]), victim.source(tree["artifacts"])
    )
    assert victim.index not in read_manifest(tree["manifest"]).undone

    dry = executing.reverse_relocation(tree["manifest"], execute=False)
    assert dry.healed == 1, "the dry run must say which rows are owed a record rather than a move"
    resumed = executing.reverse_relocation(tree["manifest"], execute=True)
    assert resumed.reversed_ == 1 and resumed.healed == 1
    assert snapshot(tree["artifacts"]) == before
    assert executing.reverse_relocation(tree["manifest"], execute=True).reversed_ == 0


# === the destination root ========================================================================


def test_a_destination_inside_the_artifact_tree_is_refused(tree: dict[str, Any]) -> None:
    """The sibling-root property is stated in three places as the REASON a relocated node cannot be
    rediscovered, and nothing checked it — ``--destination`` is a free-form argument.

    A destination inside the tree audited clean and executed, and a later census then re-planned the
    same nodes. A destination under a planned SOURCE was worse: ``nearest_existing`` walks up to the
    source itself so the device probe passed, and the first rename mkdir'd the destination chain
    inside a live node's interior — protection marker and all — before aborting half-applied."""
    inside = tree["artifacts"] / "relocations-oops"
    census = planning.load_census(tree["census"])
    with pytest.raises(planning.PlanRefused, match="not outside the artifact tree"):
        planning.build_relocation_plan(
            census, mode=planning.MODE_RELOCATE, artifacts=tree["artifacts"], destination=inside
        )

    # ...and the AUDIT is the gate, so a manifest that names one anyway is refused there too.
    build(tree)
    rewrite_header(tree["manifest"], lambda record: {**record, "destination": str(inside)})
    report = audit_of(tree)
    assert auditing.DESTINATION_INSIDE_TREE in reasons(report)
    before = snapshot(tree["artifacts"])
    with pytest.raises(executing.RelocationRefused):
        executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    assert snapshot(tree["artifacts"]) == before


def test_a_foreign_directory_at_the_destination_is_not_read_as_a_completed_move(
    tree: dict[str, Any]
) -> None:
    """``!src && dest`` is read as "already landed", and the executor writes a ``moved`` record for
    it. Nothing asked whether what sits at the destination IS the node.

    So an out-of-band deletion of the source turned a ``destination-exists`` FAILURE into a PASS —
    the squatter was still there, only ``src_here and dest_here`` had stopped holding — and the run
    reported ``healed: 1`` at exit 0. The subsequent ``reverse`` then planted that foreign directory
    into the live tree at a content-addressed node address whose config does not address it."""
    plan = build(tree)
    row = plan.rows[0]
    squatter = row.target(tree["destination"])
    squatter.mkdir(parents=True)
    (squatter / "config.json").write_text('{"UNRELATED":"squatter"}', encoding="utf-8")

    # With the source still there this is the plain collision, already refused.
    assert auditing.DESTINATION_EXISTS in reasons(audit_of(tree))

    # Move the source out of band (this instrument never deletes; a human or another tool did).
    source = row.source(tree["artifacts"])
    os.rename(source, tree["artifacts"].parent / "taken-away")
    report = audit_of(tree)
    assert auditing.DESTINATION_NOT_THE_NODE in reasons(report), report.as_dict()
    with pytest.raises(executing.RelocationRefused):
        executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    assert (squatter / "config.json").read_text(encoding="utf-8") == '{"UNRELATED":"squatter"}'
    assert read_manifest(tree["manifest"]).moved == {}


# === the CLI ====================================================================================


def test_the_cli_plans_audits_runs_and_reverses(tree: dict[str, Any], tmp_path: Path) -> None:
    """The operator's actual path, with the exit codes a driver script reads."""
    artifacts, census, manifest = tree["artifacts"], tree["census"], tree["manifest"]
    before = snapshot(artifacts)
    assert relocate_main([
        "plan", str(artifacts), "--mode", "relocate", "--census", str(census),
        "--out", str(manifest), "--stamp", "2026-08-01",
    ]) == 0
    assert snapshot(artifacts) == before, "the plan subcommand mutated the tree"

    sweeps = ["--sweeps-dir", str(_no_specs(tmp_path))]
    assert relocate_main(["audit", str(manifest), "--census", str(census), *sweeps]) == 0
    assert relocate_main(["run", str(manifest), "--census", str(census), *sweeps]) == 0
    assert snapshot(artifacts) == before, "run without --execute mutated the tree"

    assert relocate_main(["run", str(manifest), "--census", str(census), "--execute", *sweeps]) == 0
    assert snapshot(artifacts) != before
    assert relocate_main(["reverse", str(manifest), "--execute"]) == 0
    assert snapshot(artifacts) == before


def test_the_cli_exits_non_zero_on_a_failing_audit(tree: dict[str, Any]) -> None:
    build(tree)
    a123_rel = rel_of(tree, f"dataset:{ARITY1}")

    def point_at_a123(record: dict[str, Any]) -> dict[str, Any]:
        if record["index"] == 0:
            record["src"] = a123_rel
            record["dest"] = a123_rel
        return record

    rewrite_rows(tree["manifest"], point_at_a123)
    sweeps = ["--sweeps-dir", str(tree["sweeps"])]
    assert relocate_main(["audit", str(tree["manifest"]), "--census", str(tree["census"]), *sweeps]) == 1
    before = snapshot(tree["artifacts"])
    assert relocate_main([
        "run", str(tree["manifest"]), "--census", str(tree["census"]), "--execute", *sweeps
    ]) == 1
    assert snapshot(tree["artifacts"]) == before


def test_the_manifest_is_written_before_any_mutation(tree: dict[str, Any]) -> None:
    """MANIFEST BEFORE MUTATION, as an ordering claim rather than a comment.

    After ``plan`` — and before any execution has been asked for — the manifest already names every
    planned pair, and both trees are untouched. Nothing about executing can therefore precede the
    record of what it intends."""
    before = snapshot(tree["artifacts"])
    plan = build(tree)
    manifest = read_manifest(tree["manifest"])
    assert len(manifest.rows) == len(plan.rows) == 2
    assert manifest.moved == {} and manifest.undone == frozenset()
    assert snapshot(tree["artifacts"]) == before
    assert not tree["destination"].exists()
    # And the header pins the evidence, so the audit can refuse a swap.
    assert manifest.census_digest == planning.census_digest(tree["census"])


# === the SECOND way a census is partial, and the two gates that read it ==========================


def _deny(monkeypatch: Any, method: str, victim: Path) -> None:
    """The census fixtures' own denial seam, re-used rather than re-spelled."""
    real = getattr(Path, method)

    def guarded(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == victim:
            raise PermissionError(13, "Permission denied")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, method, guarded)


def test_a_census_that_could_not_read_a_directory_cannot_authorize_a_move(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """An unreadable directory makes a census PARTIAL in exactly the sense ``--limit`` does — it
    drops that directory's whole subtree — and ``limit`` stays ``null`` while it happens.

    The plan and the audit both refused the ``--limit`` shape in the words "a node it never visited
    is absent from the report, and absent must never read as 'safe to move'", and then accepted this
    one. It also blinds the heal-evidence gate, which requires every census node under a row: an
    uncensused subtree contributes none, so the requirement is vacuously met by anything at all.
    Every gate the plan passes through is asserted here, because refusing at only one of them is how
    the first hole was made."""
    artifacts = tmp_path / "cmt-output"
    artifacts.mkdir()
    handles = relocation_tree(artifacts)

    _deny(monkeypatch, "iterdir", handles[f"dataset:{ARITY2}"])
    census_path = write_census(artifacts, tmp_path / "blind.json")
    monkeypatch.undo()

    blind = planning.load_census(census_path)
    assert blind.limit is None and blind.unreadable_dirs == 1
    assert {kind for kind, _ in planning.census_partiality(blind)} == {planning.PARTIAL_UNREADABLE}

    with pytest.raises(planning.PlanRefused, match="PARTIAL"):
        planning.build_relocation_plan(
            blind, mode=planning.MODE_RELOCATE, artifacts=artifacts,
            destination=tmp_path / "relocations" / "x",
        )

    # ...and the AUDIT, which is the gate execution actually holds: a manifest planned from a
    # COMPLETE census, then handed this one, must not authorize anything.
    complete_path = write_census(artifacts, tmp_path / "complete.json")
    plan = planning.build_relocation_plan(
        planning.load_census(complete_path), mode=planning.MODE_RELOCATE,
        artifacts=artifacts, destination=tmp_path / "relocations" / "x",
    )
    manifest_path = tmp_path / "plan.jsonl"
    write_plan_manifest(manifest_path, plan)
    rewrite_header(manifest_path, lambda record: {
        **record, "census": str(census_path),
        "census_digest": planning.census_digest(census_path),
    })
    no_specs = _no_specs(tmp_path)
    report = auditing.audit_plan(read_manifest(manifest_path), blind, sweeps_dir=no_specs)
    assert auditing.CENSUS_UNREADABLE_DIRS in reasons(report)

    before = snapshot(artifacts)
    with pytest.raises(executing.RelocationRefused):
        executing.execute_relocation(manifest_path, census_path, execute=True, sweeps_dir=no_specs)
    assert snapshot(artifacts) == before


def test_the_heal_gate_refuses_a_source_the_census_never_fully_READ(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """``!src && dest`` is read as "this move already landed", and the evidence for that reading is
    the census's inventory of what was under the row.

    Over a subtree the census could not enter, that inventory is EMPTY — and an empty expectation is
    met by an empty directory, so the gate that exists to refuse a squatter passes it. The refusal
    is stated at the reading itself, not only at the whole-census partiality gate, so it cannot be
    made vacuous by a report that got past the other one. Both directions: the genuine
    interrupted-move state (a complete census, the real subtree at the destination) must still heal,
    which ``test_a_move_that_landed_without_its_record_is_healed_not_repeated`` asserts."""
    artifacts = tmp_path / "cmt-output"
    artifacts.mkdir()
    handles = relocation_tree(artifacts)
    dataset = handles[f"dataset:{ARITY2}"]
    src_rel = dataset.relative_to(artifacts).as_posix()

    _deny(monkeypatch, "iterdir", dataset)
    blind = planning.load_census(write_census(artifacts, tmp_path / "blind.json"))
    monkeypatch.undo()

    # The physical situation the gate is for: the source is gone (moved out of band — this
    # instrument never deletes) and something with a config.json squats at the destination.
    destination = tmp_path / "relocations" / "x"
    squatter = destination / PurePosixPath(src_rel)
    squatter.mkdir(parents=True)
    (squatter / "config.json").write_text('{"UNRELATED": true}', encoding="utf-8")
    os.rename(dataset, tmp_path / "taken-away")

    row = planning.PlanRow(
        index=0, src_rel=src_rel, dest_rel=src_rel, name=dataset.name, level="dataset",
        a123=read_census.NON_A123, reasons=(read_census.DIRECTORY_UNREADABLE,),
    )
    violations = auditing._heal_evidence_violations(
        (row,), blind, artifacts=artifacts, destination=destination
    )
    assert [v.reason for v in violations] == [auditing.HEAL_EVIDENCE_UNREADABLE]


# === the manifest's own recovery path ============================================================


def test_a_short_write_on_a_RECORD_BOUNDARY_keeps_the_move_record(tree: dict[str, Any]) -> None:
    """A short write that lands exactly at a record boundary leaves a COMPLETE final record with no
    terminating newline. ``read_manifest`` parses it and COUNTS it; the tail repair did not parse it
    at all ("the last line is a partial write, by construction") and deleted it.

    So the documented resume — or a ``reverse`` — erased the only record of a move that DID happen,
    and the reversal then reported success at exit 0 while a single-copy subtree sat at the
    destination with nothing saying it had ever moved. The two functions must agree about what a
    record is. Both directions: a genuinely unparseable tail is still dropped, which
    ``test_a_truncated_final_record_survives_a_resume`` asserts."""
    plan = build(tree)
    executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    assert sorted(read_manifest(tree["manifest"]).moved) == [0, 1]

    raw = tree["manifest"].read_bytes()
    assert raw.endswith(b"\n")
    tree["manifest"].write_bytes(raw[:-1])  # exactly the trailing newline is lost
    final = json.loads(raw.split(b"\n")[-2].decode("utf-8"))
    assert final["record"] == RECORD_MOVED, "the unterminated line is a COMPLETE moved record"
    assert sorted(read_manifest(tree["manifest"]).moved) == [0, 1]

    # The documented resume. It is a no-op on the tree — and must be a no-op on the LOG.
    executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    assert sorted(read_manifest(tree["manifest"]).moved) == [0, 1]

    assert executing.reverse_relocation(tree["manifest"], execute=True).reversed_ == 2
    for row in plan.rows:
        assert row.source(tree["artifacts"]).exists()
        assert not row.target(tree["destination"]).exists()


# === the destination root, with links resolved ===================================================


def _link_dir(link: Path, target: Path) -> bool:
    """A directory link: a junction on Windows (no privilege needed), a symlink elsewhere."""
    link.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        import subprocess

        return subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True, text=True,
        ).returncode == 0
    try:
        os.symlink(target, link, target_is_directory=True)
        return True
    except OSError:
        return False


def test_a_destination_reached_through_a_LINK_is_inside_the_tree(tmp_path: Path) -> None:
    """``destination_is_separate`` compared ``abspath`` STRINGS and deliberately never touched the
    filesystem, so any link on either path defeated it — in both directions.

    The production-realistic one is the second: the artifact tree reached through a linked path
    (``/data/artifacts -> /mnt/ceph/artifacts``) with a destination named on the real path. The two
    absolute strings share no prefix, so the whole of the tree was "outside the tree", and both the
    plan-side refusal and the audit's — which read the same predicate — passed it.

    The false-block direction is asserted in the same test: a genuine sibling destination, and the
    default one, must still be allowed, or the instrument refuses every run it exists to perform."""
    real = tmp_path / "mnt" / "ceph" / "artifacts"
    real.mkdir(parents=True)
    relocation_tree(real)
    inside = real / "inside" / "holding"
    inside.mkdir(parents=True)
    link = tmp_path / "holding-link"
    if not _link_dir(link, inside):
        pytest.skip("no privilege to create a directory link on this machine")

    assert not planning.destination_is_separate(real, link), "a link INTO the tree is inside it"

    alias = tmp_path / "data-artifacts"
    assert _link_dir(alias, real)
    assert not planning.destination_is_separate(alias, real / "relocations" / "non-a123")

    # ...and the plan refuses it end to end, so no manifest is ever written for it.
    census_path = write_census(alias, tmp_path / "census.json")
    manifest_path = tmp_path / "plan.jsonl"
    assert relocate_main([
        "plan", str(alias), "--mode", "relocate", "--census", str(census_path),
        "--out", str(manifest_path), "--destination", str(real / "relocations" / "non-a123"),
    ]) == 2
    assert not manifest_path.exists()

    # The FALSE-BLOCK direction: a real sibling root, and the default one, are still separate.
    assert planning.destination_is_separate(alias, tmp_path / "relocations" / "non-a123")
    assert planning.destination_is_separate(
        real, planning.default_destination(planning.MODE_RELOCATE, real, "2026-08-01")
    )


def test_a_destination_under_a_ROW_SOURCE_is_refused_per_row(tree: dict[str, Any]) -> None:
    """The root-level predicate compares the destination against the artifact ROOT; a row source is
    the other containment that matters, because ``nearest_existing`` walks up to the source itself
    (so the device probe passes) and the first rename then mkdirs the destination chain INSIDE a
    live node's interior — protection marker and all — before aborting half-applied."""
    plan = build(tree)
    under_a_source = tree["artifacts"] / PurePosixPath(plan.rows[0].src_rel) / "holding"
    rewrite_header(tree["manifest"], lambda record: {**record, "destination": str(under_a_source)})
    report = audit_of(tree)
    per_row = [
        v for v in report.violations
        if v.reason == auditing.DESTINATION_INSIDE_TREE and v.row is not None
    ]
    assert per_row and per_row[0].row == 0
    with pytest.raises(executing.RelocationRefused):
        executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])


# === the audit must FINISH on the production tree ================================================


def test_the_containment_index_agrees_with_the_definition() -> None:
    """The audit's three quadratic scans became index lookups. The risk of that change is not
    speed, it is a containment test that has stopped meaning containment — so the index is asserted
    against the definition it replaces, including the case a plain prefix test gets wrong."""
    roots = {"f/d", "f/d2", "g"}
    for rel in ("f/d", "f/d2", "f/d/t", "f/d2/t", "f/dx", "g", "g/h/i", "f", "h"):
        expected = next((r for r in sorted(roots, key=len, reverse=True)
                         if planning.is_under(rel, r)), None)
        assert planning.covering_root(rel, roots) == expected, rel
    assert planning.path_ancestors("f/d/t") == ("f/d/t", "f/d", "f")


def test_the_audit_is_linear_enough_to_finish_on_the_production_tree() -> None:
    """The production tree is ~116,000 nodes and the plan is ~22,000 rows, and ``run --execute``
    re-runs the whole audit, so the documented ``audit`` then ``run`` path pays it twice.

    Measured on the shipped audit at that shape: 980 seconds of pure in-memory work before a single
    ``stat``. An audit an operator cannot sit through is one that gets skipped, and being finishable
    is part of being trustworthy. This asserts the SHAPE, with two orders of magnitude of headroom —
    it is not a benchmark, it is a tripwire for the quadratic scans coming back."""
    import time

    nodes: list[planning.CensusNode] = []
    rows: list[planning.PlanRow] = []
    for f in range(400):
        fdir = f"function+{f:06d}+aaaaaaaaaaaa"
        nodes.append(planning.CensusNode(fdir, fdir, "function", read_census.UNDECIDABLE, ()))
        for d in range(10):
            ddir = f"{fdir}/dataset+s{d}+{d:012x}"
            nodes.append(planning.CensusNode(
                ddir, ddir.rsplit("/", 1)[-1], "dataset", read_census.NON_A123, ()))
            for t in range(2):
                tdir = f"{ddir}/training+{t:012x}"
                nodes.append(planning.CensusNode(
                    tdir, tdir.rsplit("/", 1)[-1], "training", read_census.NON_A123, ()))
            rows.append(planning.PlanRow(
                len(rows), ddir, ddir, ddir.rsplit("/", 1)[-1], "dataset",
                read_census.NON_A123, ()))
    census = planning.CensusReport(
        path="<synthetic>", root="<synthetic>", limit=None, index_complete=True,
        dataset_counts={read_census.NON_A123: len(rows)}, nodes=tuple(nodes), digest="0" * 64,
    )
    started = time.perf_counter()
    covered = auditing._covered_nodes(census, tuple(rows))
    violations = [
        *auditing._membership_violations(planning.MODE_RELOCATE, covered),
        *auditing._reconciliation_violations(
            planning.MODE_RELOCATE, census, tuple(rows), covered),
        *auditing._structure_violations(tuple(rows)),
    ]
    elapsed = time.perf_counter() - started
    # Correct FIRST — a fast audit that stopped checking is the worse failure.
    assert len(covered) == len(rows) * 3
    assert violations == []
    assert elapsed < 20.0, f"{elapsed:.1f}s over {len(nodes)} nodes / {len(rows)} rows"


# === liveness: a node a worker is writing into never travels =====================================


def _dead_claim(node_dir: Path) -> None:
    """A crashed worker's lock: ``.lock/`` whose heartbeat stopped longer than STALE_AFTER ago."""
    lock = node_dir / ".lock"
    lock.mkdir(exist_ok=True)
    (lock / "claim.json").write_text(
        json.dumps({
            "host": "gone", "pid": 1, "started": 0.0,
            "heartbeat": time.time() - artifact_tree.STALE_AFTER - 600,
        }),
        encoding="utf-8",
    )


def test_a_live_claim_recorded_by_the_census_refuses_the_move(tree: dict[str, Any]) -> None:
    """The census's own liveness column is evidence, and evidence of an undrained fleet refuses.

    The claim is live when the census reads the tree and STALE by audit time (the worker finished
    or died), so the census column is the ONLY thing that can refuse here — which is the point: a
    census that saw a worker writing into the move set is a census taken of an undrained cluster,
    and the answer is to drain and re-census, never to hope the worker is done."""
    claimed = tree["handles"]["training:other"]
    assert artifact_tree.claim(claimed)
    write_census(tree["artifacts"], tree["census"])  # the census SEES the live claim
    _dead_claim(claimed)  # by audit time the worker is gone — only the evidence says it was there
    build(tree)
    report = audit_of(tree)
    assert auditing.CLAIMED_IN_MOVE_SET in reasons(report)
    flagged = {v.path for v in report.violations if v.reason == auditing.CLAIMED_IN_MOVE_SET}
    assert rel_of(tree, "training:other") in flagged

    before = snapshot(tree["artifacts"])
    with pytest.raises(executing.RelocationRefused):
        executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    assert snapshot(tree["artifacts"]) == before


def test_a_claim_that_postdates_the_census_is_caught_on_disk(tree: dict[str, Any]) -> None:
    """The census is a snapshot; a fleet started AFTER it is invisible to it. The audit therefore
    sweeps the covered nodes on the live filesystem, and a fresh claim refuses the run even though
    every column in the evidence says nobody is writing."""
    build(tree)
    assert audit_of(tree).passed, "the claim below must be the only thing that flips this audit"
    assert artifact_tree.claim(tree["handles"]["training:other"])

    report = audit_of(tree)
    assert auditing.CLAIMED_ON_DISK in reasons(report)
    with pytest.raises(executing.RelocationRefused):
        executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    assert tree["handles"]["training:other"].exists()


def test_a_census_without_the_liveness_column_cannot_authorize_a_move(tree: dict[str, Any]) -> None:
    """An old-schema census never asked "is a worker writing here", and its silence must not read
    as "no". The production census this instrument was first pointed at predates the column — this
    is the gate that forces a re-census rather than reading absence as an all-clear."""
    raw = json.loads(tree["census"].read_text(encoding="utf-8"))
    del raw["active_claims"]
    tree["census"].write_text(json.dumps(raw), encoding="utf-8")
    build(tree)

    report = audit_of(tree)
    assert auditing.CENSUS_NO_LIVENESS in reasons(report)
    with pytest.raises(executing.RelocationRefused):
        executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])


def test_a_stale_claim_does_not_refuse_the_move(tree: dict[str, Any]) -> None:
    """The false-positive direction. A crashed worker's lock is a fossil, not a worker: the fleet
    reaps and rebuilds through exactly this state, and a liveness gate that read every dead lock as
    live would refuse the production tree forever (the census found 12,731 defective nodes; dead
    locks are ordinary). Staleness is the claiming home's own heartbeat rule, shared with
    ``claim`` itself."""
    node = tree["handles"]["training:other"]
    _dead_claim(node)
    write_census(tree["artifacts"], tree["census"])
    build(tree)

    report = audit_of(tree)
    assert report.passed, report.as_dict()
    out = executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    assert out.moved == 2
    assert not node.exists()


def test_execute_re_asks_liveness_at_the_last_instant(
    tree: dict[str, Any], monkeypatch
) -> None:
    """The window the audit cannot close: a fleet restarted between its sweep and the rename.

    The audit is stubbed clean — the shape of that window — and a live claim sits on the first
    row's source. The executor must re-ask liveness per row immediately before the rename and abort
    with the tree untouched and the manifest recording nothing, because a manifest that records a
    move over a live worker is the confident record of a corruption."""
    build(tree)
    manifest = read_manifest(tree["manifest"])
    clean = auditing.AuditReport(
        manifest=manifest.path, census=str(tree["census"]), mode=manifest.mode,
        rows=len(manifest.rows), covered_nodes=0, violations=(),
    )
    monkeypatch.setattr(executing, "audit_plan", lambda m, c, **kw: clean)
    assert artifact_tree.claim(manifest.rows[0].source(manifest.artifacts))

    before = snapshot(tree["artifacts"])
    with pytest.raises(executing.RelocationAborted):
        executing.execute_relocation(tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"])
    assert snapshot(tree["artifacts"]) == before
    assert not read_manifest(tree["manifest"]).moved


def test_a_plan_over_a_census_of_another_root_is_refused(
    tree: dict[str, Any], tmp_path: Path
) -> None:
    """The planner refuses at the same boundary the audit does — a plan that can never legally
    execute must never reach a manifest. A census of another tree carries that tree's verdicts;
    planning this tree's paths from them is evidence about the wrong world, and until the audit
    the only thing that caught it was the audit."""
    other = tmp_path / "other-root"
    other.mkdir()
    with pytest.raises(planning.PlanRefused, match="census was taken of"):
        planning.build_relocation_plan(
            planning.load_census(tree["census"]), mode=planning.MODE_RELOCATE,
            artifacts=other, destination=tmp_path / "relocations" / "x",
        )


# === the crash window: a rename that landed without its record ===================================


def test_replanning_over_a_manifest_whose_move_landed_without_its_record_is_refused(
    tree: dict[str, Any],
) -> None:
    """The overwrite guard must trip on PHYSICAL evidence, not only on recorded moves.

    A run killed between a rename and its fsynced record leaves a manifest that records nothing —
    so the moved/undone guard passes — while a subtree sits at the destination with this file's
    planned rows as the ONLY mapping back to the tree. `plan … --out` over it would destroy that
    mapping permanently; the crash window the manifest exists to survive must not be the window
    in which a routine command erases it."""
    plan = build(tree)
    row = plan.rows[0]
    executing.rename_node(row.source(tree["artifacts"]), row.target(tree["destination"]))

    with pytest.raises(ManifestError, match="LANDED"):
        write_plan_manifest(tree["manifest"], plan)
    # The false-positive direction: with nothing landed, re-planning over an all-planned manifest
    # stays allowed — nothing has happened, so nothing can be lost.
    executing.rename_node(row.target(tree["destination"]), row.source(tree["artifacts"]))
    write_plan_manifest(tree["manifest"], plan)


def test_reverse_refuses_a_landed_move_the_manifest_never_recorded(
    tree: dict[str, Any],
) -> None:
    """A reversal that reads only the records reports success while stranding the unrecorded row.

    Same crash state as above; `reverse` must surface the stranded row BY NAME in both modes —
    refusing the dry run, and aborting (loud, exit 3) an execute — and point at the forward
    resume (which heals the record under the audit's evidence gates); after that resume the
    reversal restores the WHOLE plan. What it must never do is jam: the stranded row does not
    block the clean rows (that wedge made the undo path unreachable forever whenever the forward
    resume was ALSO impossible, e.g. the census file lost in the same crash)."""
    plan = build(tree)
    row = plan.rows[0]
    executing.rename_node(row.source(tree["artifacts"]), row.target(tree["destination"]))

    with pytest.raises(executing.RelocationRefused, match="no 'moved' record"):
        executing.reverse_relocation(tree["manifest"], execute=False)
    with pytest.raises(executing.RelocationAborted, match="no 'moved' record"):
        executing.reverse_relocation(tree["manifest"], execute=True)

    before = snapshot(tree["artifacts"])
    healed = executing.execute_relocation(
        tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"]
    )
    assert healed.healed == 1
    out = executing.reverse_relocation(tree["manifest"], execute=True)
    assert out.reversed_ == 2
    assert snapshot(tree["artifacts"]) != before  # the healed row is back in the live tree
    assert row.source(tree["artifacts"]).exists()


# === a123 provenance: WHERE the membership column came from is a checked property ================


def test_a_census_whose_spec_bytes_differ_from_this_checkout_is_refused(
    tree: dict[str, Any],
) -> None:
    """The a123 column decides what stays, and it is built from whatever ``sweeps/a123_*.yaml``
    the censusing checkout happened to hold. A census run from the wrong worktree or branch
    reclassifies the entire corpus and every downstream gate reads its column and passes — so the
    audit rebuilds the digest map from ITS OWN tree and a changed spec is a refusal."""
    spec_name = "a123_provenance_probe.yaml"
    recorded = A123Index(
        pairs=a123_index().pairs, specs=(spec_name,),
        digests=((spec_name, hashlib.sha256(b"the bytes the census saw").hexdigest()),),
    )
    write_census(tree["artifacts"], tree["census"], index=recorded)
    tree["sweeps"].mkdir(exist_ok=True)
    (tree["sweeps"] / spec_name).write_bytes(b"NOT the bytes the census saw")
    build(tree)

    report = audit_of(tree)
    assert auditing.A123_PROVENANCE_DIVERGES in reasons(report)
    with pytest.raises(executing.RelocationRefused):
        executing.execute_relocation(
            tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"]
        )


def test_a_spec_this_checkout_holds_that_the_census_never_saw_is_refused(
    tree: dict[str, Any],
) -> None:
    """The other direction of the same divergence: a spec added AFTER the census means the census
    under-classified — nodes that spec reaches are sitting in ``non-a123`` — and the spec-name
    list alone cannot see it when the name never appeared."""
    tree["sweeps"].mkdir(exist_ok=True)
    (tree["sweeps"] / "a123_added_after_the_census.yaml").write_bytes(b"functions: []")
    build(tree)

    report = audit_of(tree)
    assert auditing.A123_PROVENANCE_DIVERGES in reasons(report)


def test_matching_spec_bytes_pass_the_provenance_gate_end_to_end(tree: dict[str, Any]) -> None:
    """The false-positive direction, and the threading proof: the expectation the executor's own
    re-audit reads comes from the ``sweeps_dir`` it was HANDED, not from the ambient checkout —
    an executor that read the repo's live ``sweeps/`` would refuse this fixture and every real
    audit-then-run flow driven from a different directory than the census."""
    spec_name = "a123_probe.yaml"
    payload = b"functions: []  # never parsed by the audit; only its BYTES are the pin"
    tree["sweeps"].mkdir(exist_ok=True)
    (tree["sweeps"] / spec_name).write_bytes(payload)
    recorded = A123Index(
        pairs=a123_index().pairs, specs=(spec_name,),
        digests=((spec_name, hashlib.sha256(payload).hexdigest()),),
    )
    write_census(tree["artifacts"], tree["census"], index=recorded)
    build(tree)

    report = audit_of(tree)
    assert report.passed, report.as_dict()
    out = executing.execute_relocation(
        tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"]
    )
    assert out.moved == 2


def test_a_census_without_spec_digests_cannot_authorize_a_move(tree: dict[str, Any]) -> None:
    """An old-schema census records spec NAMES at best — and a name list is byte-identical when a
    spec's content changed, which is exactly the divergence the gate exists for. No provenance,
    no move; the production census of 2026-07-31 is this case."""
    raw = json.loads(tree["census"].read_text(encoding="utf-8"))
    del raw["a123"]["spec_digests"]
    tree["census"].write_text(json.dumps(raw), encoding="utf-8")
    build(tree)

    report = audit_of(tree)
    assert auditing.A123_NO_PROVENANCE in reasons(report)
    with pytest.raises(executing.RelocationRefused):
        executing.execute_relocation(
            tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"]
        )


# === round 5: the gates asked at the wrong rung, of the wrong witness, or not at all =============


def test_execute_sweeps_the_whole_subtree_for_claims_at_the_last_instant(
    tree: dict[str, Any], monkeypatch
) -> None:
    """The last-instant re-check must cover the SUBTREE, not the row root.

    A relocate row is a ``dataset+`` dir; the nodes a worker actually holds for hours are the
    ``training+`` nodes UNDER it. A root-only stat was blind to every one of them — the audit is
    stubbed clean (the fleet-restarted-mid-run window) and the claim sits one rung down."""
    build(tree)
    manifest = read_manifest(tree["manifest"])
    clean = auditing.AuditReport(
        manifest=manifest.path, census=str(tree["census"]), mode=manifest.mode,
        rows=len(manifest.rows), covered_nodes=0, violations=(),
    )
    monkeypatch.setattr(executing, "audit_plan", lambda m, c, **kw: clean)
    assert artifact_tree.claim(tree["handles"]["training:other"])

    with pytest.raises(executing.RelocationAborted, match="LIVE build claim"):
        executing.execute_relocation(
            tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"]
        )
    assert tree["handles"]["dataset:other"].exists(), "the claimed subtree must not travel"
    assert tree["handles"]["training:other"].exists()


def test_a_claim_on_a_dir_no_census_row_describes_refuses_the_audit(
    tree: dict[str, Any],
) -> None:
    """The audit's on-disk sweep walks the FILESYSTEM under each row, not the census's rows.

    A claim can sit on a directory the census gives no row to — an unregistered-level
    ``dictionary+`` dir (a live node KIND), an unaddressable legacy name — and a sweep that
    iterated census rows was blind to it: the census column said 0, the covered-node sweep saw
    nothing, and the subtree moved out from under a live worker on an older checkout."""
    uncensused = tree["handles"]["dataset:other"] / "dictionary+l6-f32+0ca71cf4613f"
    uncensused.mkdir()
    assert artifact_tree.claim(uncensused)
    write_census(tree["artifacts"], tree["census"])
    build(tree)

    report = audit_of(tree)
    assert auditing.CLAIMED_ON_DISK in reasons(report)
    flagged = {v.path for v in report.violations if v.reason == auditing.CLAIMED_ON_DISK}
    assert rel_of(tree, "dataset:other") in flagged


def test_an_unanswerable_lock_reads_as_live_not_absent(tree: dict[str, Any]) -> None:
    """'I could not read the claim' must never become 'nobody is writing'.

    An unreadable claim payload (here: ``claim.json`` that is a DIRECTORY) and a ``.lock`` that
    is a FILE are both states no writer mints and no reader can answer for — ``claim`` reaps
    them (a corrupt lock must not block the frontier forever) while the MOVER's predicate reads
    them as live, because the two callers need opposite error directions."""
    node = tree["handles"]["training:other"]
    lock = node / ".lock"
    lock.mkdir()
    (lock / "claim.json").mkdir()
    assert artifact_tree.has_live_claim(node) is True

    filelock_node = tree["handles"][f"training:{ARITY2}"]
    (filelock_node / ".lock").write_text("not a lock", encoding="utf-8")
    assert artifact_tree.has_live_claim(filelock_node) is True

    build(tree)
    report = audit_of(tree)
    assert auditing.CLAIMED_ON_DISK in reasons(report)


def test_a_census_whose_liveness_columns_disagree_is_refused(tree: dict[str, Any]) -> None:
    """One run writes both columns; disagreement is truncation or a hand edit, and the per-row
    flags are what the covered-node gate reads — a report whose flags were stripped while the
    headline count still said 1 used to pass cleanly."""
    raw = json.loads(tree["census"].read_text(encoding="utf-8"))
    raw["active_claims"] = 1
    tree["census"].write_text(json.dumps(raw), encoding="utf-8")
    build(tree)

    report = audit_of(tree)
    assert auditing.LIVENESS_MISREAD in reasons(report)


def test_replanning_is_refused_when_sources_are_missing_even_with_no_visible_destination(
    tree: dict[str, Any], tmp_path: Path
) -> None:
    """The clobber guard is FAIL-CLOSED: a missing source refuses the overwrite whether or not
    the destination can be seen. ``exists()`` answers False for an unmounted volume exactly as
    for an absent path, and 'the destination is unreachable right now' was precisely the state
    in which a landed move read as nothing-happened and its only record was erasable."""
    plan = build(tree)
    row = plan.rows[0]
    executing.rename_node(row.source(tree["artifacts"]), row.target(tree["destination"]))
    os.rename(tree["destination"], tmp_path / "unmounted-elsewhere")

    with pytest.raises(ManifestError, match="NO source"):
        write_plan_manifest(tree["manifest"], plan)


def test_a_successful_run_survives_a_failing_replica_refresh(
    tree: dict[str, Any], monkeypatch
) -> None:
    """A failed COPY of an intact authority must not outrank the run's own verdict: the final
    replica refresh raising (ENOSPC on the destination) used to surface a fully successful run
    as an unhandled OSError — and demote an in-flight RelocationAborted to __context__."""
    build(tree)
    real = executing.replicate_manifest
    calls: list[int] = []

    def flaky(manifest_path: Path, destination: Path, manifest: Any):
        calls.append(1)
        if len(calls) > 1:
            raise OSError("simulated ENOSPC on the destination")
        return real(manifest_path, destination, manifest)

    monkeypatch.setattr(executing, "replicate_manifest", flaky)
    out = executing.execute_relocation(
        tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"]
    )
    assert out.executed is True and out.moved == 2


def test_quarantine_refuses_an_incomplete_a123_index(tmp_path: Path) -> None:
    """The index-completeness gate spans EVERY mode. Quarantine moves subtrees too, and its a123
    keep-class protection is silently disabled by an empty index — an empty index classifies
    nothing as a123, so the one refusal protecting the corpus in quarantine mode fires on
    nothing. Demonstrated end to end in round 5 with a census from a spec-less checkout."""
    artifacts = tmp_path / "cmt-output"
    artifacts.mkdir()
    handles = relocation_tree(artifacts)
    _retire_schema(handles[f"dataset:{ARITY2}"])
    census_path = write_census(artifacts, tmp_path / "census.json")
    destination = planning.default_destination(planning.MODE_QUARANTINE, artifacts, "2026-08-01")
    plan = planning.build_relocation_plan(
        planning.load_census(census_path), mode=planning.MODE_QUARANTINE,
        artifacts=artifacts, destination=destination,
    )
    manifest_path = tmp_path / "q.jsonl"
    write_plan_manifest(manifest_path, plan)

    # (a) the PLANNER refuses an incomplete index in quarantine mode too
    broken = write_census(
        artifacts, tmp_path / "broken.json",
        index=A123Index(specs=("x.yaml",), failures=(("x.yaml", "boom"),)),
    )
    with pytest.raises(planning.PlanRefused, match="INCOMPLETE"):
        planning.build_relocation_plan(
            planning.load_census(broken), mode=planning.MODE_QUARANTINE,
            artifacts=artifacts, destination=destination,
        )

    # (b) the AUDIT refuses it for a quarantine manifest as well
    raw = json.loads(census_path.read_text(encoding="utf-8"))
    raw["a123"]["index_complete"] = False
    census_path.write_text(json.dumps(raw), encoding="utf-8")
    rewrite_header(manifest_path, lambda record: {
        **record, "census": str(census_path),
        "census_digest": planning.census_digest(census_path),
    })
    report = auditing.audit_plan(
        read_manifest(manifest_path), planning.load_census(census_path),
        sweeps_dir=_no_specs(tmp_path),
    )
    assert auditing.INDEX_INCOMPLETE in reasons(report)


def test_a_typoed_sweeps_dir_refuses_even_against_empty_provenance(
    tree: dict[str, Any], tmp_path: Path
) -> None:
    """A nonexistent --sweeps-dir must refuse, never read as 'this checkout has no specs' — the
    empty-vs-empty pass ({} recorded, {} expected from a typo'd path) was the enabling half of
    the quarantine bypass."""
    build(tree)
    report = auditing.audit_plan(
        read_manifest(tree["manifest"]), planning.load_census(tree["census"]),
        sweeps_dir=tmp_path / "no-such-dir",
    )
    assert auditing.A123_PROVENANCE_DIVERGES in reasons(report)


def test_reverse_never_restores_a_file_squatting_at_the_destination(
    tree: dict[str, Any],
) -> None:
    """Reverse renames straight off the record, so what sits at the destination is verified to BE
    a directory before it travels — a forged or corrupted record once renamed the destination's
    own replica FILE into the live tree as a fake node. The squatting file stays put, the clean
    row is still restored, and the refusal is loud and names the row."""
    plan = build(tree)
    executing.execute_relocation(
        tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"]
    )
    row = plan.rows[0]
    dest = row.target(tree["destination"])
    executing.rename_node(dest, tree["destination"] / "aside" / dest.name)
    dest.write_text("not a node", encoding="utf-8")

    with pytest.raises(executing.RelocationAborted, match="not a directory"):
        executing.reverse_relocation(tree["manifest"], execute=True)
    assert dest.is_file(), "the squatting file must not travel"
    assert not row.source(tree["artifacts"]).exists()
    other = plan.rows[1]
    assert other.source(tree["artifacts"]).exists(), "the clean row must still restore"


# === round 6: the repairs of the repairs ========================================================


def test_a_wrong_shape_claim_payload_is_unanswerable_not_lethal(tree: dict[str, Any]) -> None:
    """Valid JSON that is not an OBJECT ('[1, 2]') must grade UNANSWERABLE, not raise.

    The tri-state caught corrupt JSON and EACCES but parsed '[1, 2]' successfully and then died
    on .get — out of has_live_claim (killing a whole-tree census off one lock), out of claim()
    (crashing the worker instead of reaping), and out of both relocate sweeps (escaping the CLI
    exit contract). One lock, three readers, all lethal."""
    node = tree["handles"]["training:other"]
    lock = node / ".lock"
    lock.mkdir()
    (lock / "claim.json").write_text("[1, 2]", encoding="utf-8")

    assert artifact_tree.has_live_claim(node) is True  # unanswerable reads as LIVE, never raises
    census = run_read_census(tree["artifacts"], a123_index=a123_index())
    assert census.walked > 0, "the census must survive the lock"
    assert artifact_tree.claim(node) is True, "claim() reaps the unanswerable lock and wins"
    artifact_tree.release(node)


def test_a_mangled_census_report_is_a_refusal_not_a_traceback(tree: dict[str, Any]) -> None:
    """EVERY malformed shape of the hostile-editable census is a PlanRefused (CLI exit 2) —
    the first repair caught one shape and left six siblings crashing with exit 1, the code the
    contract reserves for 'the audit found violations'."""
    good = json.loads(tree["census"].read_text(encoding="utf-8"))
    mangles = [
        {**good, "a123": ["not", "a", "dict"]},
        {**good, "nodes": "not-a-list-of-rows"},
        {**good, "nodes": ["just-strings"]},
        {**good, "active_claims": "three"},
    ]
    for i, raw in enumerate(mangles):
        mangled = tree["census"].parent / f"mangled-{i}.json"
        mangled.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(planning.PlanRefused):
            planning.load_census(mangled)


# === round 7: the recovery paths the previous rounds' repairs broke =============================


def test_the_destination_carries_the_plans_manifest(tree: dict[str, Any]) -> None:
    """The destination's whole job as a self-describing root: it carries the mapping from the
    moved subtrees back to the tree.

    The mapping is the PLANNED rows, identical for every run of one plan (the replica's name
    pins mode + census + rows), so one write at the start of the first run carries the value —
    and it is written BEFORE the first rename, so even a run killed at its first move leaves the
    mapping beside the moved bytes."""
    build(tree)
    manifest = read_manifest(tree["manifest"])
    replica_path = tree["destination"] / executing.destination_replica_name(manifest)
    assert not replica_path.exists(), "a dry run creates nothing"

    executing.execute_relocation(
        tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"]
    )
    replica = read_manifest(replica_path)
    assert {r.src_rel for r in replica.rows} == {r.src_rel for r in manifest.rows}
    assert replica.destination == manifest.destination
    for row in replica.rows:
        assert row.target(replica.destination).exists(), row.src_rel


def test_the_replica_is_written_once_and_never_overwritten(tree: dict[str, Any]) -> None:
    """WRITE-ONCE is the whole contract, and it is what makes every previous replica defect
    unreachable rather than guarded.

    Four adversarial rounds found BLOCKING defects in the comparison machinery this replaces — a
    byte test that refused honest re-plans, a newline count that admitted a different manifest of
    equal length, an empty file that read as extendable, a NUL-filled file that read as empty, a
    parse that raised out of a completed reversal. None of those verdicts exists now: an existing
    replica is LEFT ALONE, whatever it contains. Asserted over the states that used to be
    exploits — a damaged replica, and the replica serving as its own authority."""
    build(tree)
    manifest = read_manifest(tree["manifest"])
    replica_path = tree["destination"] / executing.destination_replica_name(manifest)
    executing.execute_relocation(
        tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"]
    )
    first = replica_path.read_bytes()

    # A completed run's reversal, and a re-execution after it, both leave the replica alone.
    executing.reverse_relocation(tree["manifest"], execute=True)
    assert replica_path.read_bytes() == first
    executing.execute_relocation(
        tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"]
    )
    assert replica_path.read_bytes() == first

    # Damaged shapes that were exploits against the comparison guards: still just left alone.
    for damaged in (b"", b"\x00" * 512, b"{not json"):
        replica_path.write_bytes(damaged)
        assert executing.replicate_manifest(
            tree["manifest"], tree["destination"], manifest
        ) is None
        assert replica_path.read_bytes() == damaged

    # And the documented recovery — the replica AS the authority — writes nothing to itself.
    replica_path.write_bytes(first)
    assert executing.replicate_manifest(
        replica_path, tree["destination"], manifest
    ) is None
    assert replica_path.read_bytes() == first


def test_a_refused_run_leaves_the_tree_and_the_authority_exactly_as_they_were(
    tree: dict[str, Any],
) -> None:
    """``RelocationRefused`` means what its docstring says, checked on a LIVE refusal path.

    Round 7 found refusals that had already truncated the authority (``open_for_append``'s tail
    repair) before refusing; the handle is now opened only after every gate has passed, so an
    audit refusal leaves the artifact tree and the manifest byte-identical."""
    build(tree)
    a123_rel = rel_of(tree, f"dataset:{ARITY1}")
    rewrite_rows(tree["manifest"], lambda record: (
        {**record, "src": a123_rel, "dest": a123_rel} if record["index"] == 0 else record
    ))
    before_tree = snapshot(tree["artifacts"])
    before_manifest = tree["manifest"].read_bytes()

    with pytest.raises(executing.RelocationRefused):
        executing.execute_relocation(
            tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"]
        )
    assert snapshot(tree["artifacts"]) == before_tree
    assert tree["manifest"].read_bytes() == before_manifest


def test_a_malformed_execution_record_is_a_refusal_not_a_traceback(
    tree: dict[str, Any],
) -> None:
    """A ``moved``/``reversed`` record without a usable index is a ManifestError (CLI exit 2),
    never a KeyError/ValueError escaping as a traceback at the code reserved for "a refusal
    fired. Nothing was moved"."""
    build(tree)
    executing.execute_relocation(
        tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"]
    )
    text = tree["manifest"].read_text(encoding="utf-8").splitlines(keepends=True)
    for bad in ('{"record": "moved"}', '{"record": "moved", "index": "abc"}',
                '{"record": "reversed", "index": null}'):
        tree["manifest"].write_text("".join(text) + bad + "\n", encoding="utf-8")
        with pytest.raises(ManifestError, match="usable 'index'"):
            read_manifest(tree["manifest"])


def test_the_replica_can_BE_the_authority(tree: dict[str, Any]) -> None:
    """The documented recovery from a lost manifest: point ``run`` at the destination's copy.

    Round 6 opened the append handle before replicating, so replicating a manifest that IS the
    replica os.replace'd the file whose handle was open — on Windows an outright refusal blaming
    the destination, on Linux (the corpus's platform) a handle left writing into an unlinked
    inode: subtrees at the destination and a manifest recording nothing, the one artifact worse
    than none, reached through the module's own recovery."""
    build(tree)
    manifest = read_manifest(tree["manifest"])
    replica = tree["destination"] / executing.destination_replica_name(manifest)
    calls: list[int] = []
    real_rename = executing.rename_node

    def die_after_one(src: Path, dest: Path) -> None:
        calls.append(1)
        if len(calls) > 1:
            raise OSError("simulated interruption")
        real_rename(src, dest)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(executing, "rename_node", die_after_one)
        with pytest.raises(executing.RelocationAborted):
            executing.execute_relocation(
                tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"]
            )
    assert replica.exists()
    os.remove(tree["manifest"])  # the authority is lost; the replica is all that is left

    out = executing.execute_relocation(
        replica, tree["census"], execute=True, sweeps_dir=tree["sweeps"]
    )
    assert out.moved == 1, "the remaining row must complete off the replica"
    assert sorted(read_manifest(replica).moved) == [0, 1], "and the replica records both moves"


def test_a_re_plan_of_the_same_plan_is_not_stale(tree: dict[str, Any], tmp_path: Path) -> None:
    """Two honest manifests of ONE plan differ in the header's timestamp, so the staleness test
    compares the record of what HAPPENED, never raw bytes. Comparing bytes refused a legitimate
    re-plan after a lost manifest — with an instruction that named the lost file."""
    plan = build(tree)
    with pytest.raises(executing.RelocationAborted):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(executing, "rename_node", lambda s, d: (_ for _ in ()).throw(OSError("no")))
            executing.execute_relocation(
                tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"]
            )
    os.remove(tree["manifest"])
    fresh = tmp_path / "re-planned.jsonl"
    write_plan_manifest(fresh, plan)

    out = executing.execute_relocation(
        fresh, tree["census"], execute=True, sweeps_dir=tree["sweeps"]
    )
    assert out.moved == 2, "a re-plan of the same plan must not be refused as stale"


def test_a_record_write_failure_after_a_landed_move_is_an_ABORT(
    tree: dict[str, Any], monkeypatch
) -> None:
    """ENOSPC on the record append — the likeliest failure this instrument will meet — lands
    AFTER a rename, so it is a mid-run abort (exit 3, 'the manifest is accurate; re-run'), never
    a raw OSError escaping as exit 1, the code reserved for 'nothing was moved'."""
    build(tree)

    def boom(*args: Any, **kwargs: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(executing, "_record_move", boom)
    before = snapshot(tree["destination"])
    with pytest.raises(executing.RelocationAborted, match="COMPLETED but its record"):
        executing.execute_relocation(
            tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"]
        )
    assert snapshot(tree["destination"]) != before, "the rename DID land before the record failed"


def test_a_forged_mode_never_becomes_a_path(tree: dict[str, Any]) -> None:
    """The header is hostile-editable and its ``mode`` reaches the replica's FILENAME: a forged
    'x/../../../OUTSIDE/PWNED' wrote a file outside the destination root, silently — and
    ``reverse`` never runs the audit whose MODE_UNKNOWN would have caught it."""
    build(tree)
    rewrite_header(tree["manifest"], lambda record: {**record, "mode": "x/../../../OUTSIDE/PWNED"})
    with pytest.raises(ManifestError, match="not one of"):
        read_manifest(tree["manifest"])
    with pytest.raises(ManifestError, match="not one of"):
        executing.reverse_relocation(tree["manifest"], execute=True)


def test_a_non_finite_heartbeat_is_unanswerable(tree: dict[str, Any]) -> None:
    """``json.loads`` accepts NaN and Infinity, and every comparison with NaN is False — so such
    a lock never ages: unbuildable by the whole fleet AND unmovable by the mover, forever, with
    no drain that can clear it. A bool passes ``isinstance((int, float))`` and arithmetics to
    ~1.7e9 seconds ago, reading STALE — the mover's wrong direction."""
    node = tree["handles"]["training:other"]
    lock = node / ".lock"
    lock.mkdir()
    for payload in ('{"heartbeat": NaN}', '{"heartbeat": Infinity}', '{"heartbeat": true}'):
        (lock / "claim.json").write_text(payload, encoding="utf-8")
        assert artifact_tree.has_live_claim(node) is True, payload
        assert artifact_tree._claim_liveness(lock) == artifact_tree._CLAIM_UNANSWERABLE, payload


# === round 9: the same fix, applied to the CLASS instead of the instance ========================


def test_a_reversal_record_failure_after_a_landed_restore_is_an_ABORT(
    tree: dict[str, Any], monkeypatch
) -> None:
    """The forward path got this guard first and the reverse path kept a bare append, so an
    ENOSPC after a restoration had physically landed escaped as a raw OSError at exit 1 — "a
    refusal fired. Nothing was moved" — taking the stranded list and the recovery guidance with
    it. The same failure, on the other half of the same instrument."""
    build(tree)
    executing.execute_relocation(
        tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"]
    )

    def boom(*args: Any, **kwargs: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(executing, "_record_reversal", boom)
    with pytest.raises(executing.RelocationAborted, match="COMPLETED but its record"):
        executing.reverse_relocation(tree["manifest"], execute=True)


def test_a_moved_record_with_no_planned_row_is_never_silently_dropped(
    tree: dict[str, Any],
) -> None:
    """Both resume loops key off the planned rows, so a ``moved`` record with none was dropped by
    ``restorable`` AND by ``outstanding`` — including the stranded-by-name pass that exists to
    catch exactly this. Observed before the fix: ``reverse --execute`` reporting reversed=1 at
    exit 0 with the second subtree still at the destination — the "reversal reports success while
    leaving a single-copy subtree stranded" outcome the manifest module's docstring forbids."""
    plan = build(tree)
    executing.execute_relocation(
        tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"]
    )
    victim = plan.rows[1]
    kept = [
        line for line in tree["manifest"].read_text(encoding="utf-8").splitlines(keepends=True)
        if not (json.loads(line).get("record") == "planned"
                and json.loads(line).get("index") == victim.index)
    ]
    tree["manifest"].write_text("".join(kept), encoding="utf-8")

    assert read_manifest(tree["manifest"]).orphaned_moves() == (victim.index,)
    with pytest.raises(executing.RelocationRefused, match="no planned row"):
        executing.reverse_relocation(tree["manifest"], execute=False)
    with pytest.raises(executing.RelocationAborted, match="no planned row"):
        executing.reverse_relocation(tree["manifest"], execute=True)
    assert victim.target(tree["destination"]).exists(), "the orphaned subtree stays put, named"


def test_reverse_refuses_an_artifacts_root_that_is_not_here(
    tree: dict[str, Any], tmp_path: Path
) -> None:
    """``reverse`` takes no census, so it has no CENSUS_ROOT_MISMATCH to lean on and the header's
    ``artifacts`` root reaches a whole path root. Restoring into a path nobody is looking at
    reported success while putting the corpus somewhere else; a root that is not a directory on
    this host is the manifest-from-another-tree case the audit's own threat model names."""
    build(tree)
    executing.execute_relocation(
        tree["manifest"], tree["census"], execute=True, sweeps_dir=tree["sweeps"]
    )
    elsewhere = tmp_path / "another-host" / "artifacts"
    rewrite_header(tree["manifest"], lambda record: {**record, "artifacts": str(elsewhere)})

    with pytest.raises(executing.RelocationRefused, match="not a directory on this host"):
        executing.reverse_relocation(tree["manifest"], execute=True)
    assert not elsewhere.exists(), "nothing may be created under a foreign root"


def test_every_record_class_reads_its_fields_defensively(tree: dict[str, Any]) -> None:
    """ONE reader, all record classes, all arithmetic.

    The first spelling covered the moved/reversed index and left ``planned`` — the class every
    manifest has N of — reading bare, and caught three exception types while ``json`` happily
    produces ``Infinity`` (``int(float('inf'))`` raises OverflowError, an ArithmeticError). Fixing
    the instance rather than the class is how the same defect arrived twice in two files."""
    build(tree)
    good = tree["manifest"].read_text(encoding="utf-8")
    for bad in (
        '{"record": "planned", "src": "a", "dest": "a"}',            # no index
        '{"record": "planned", "index": 9, "dest": "a"}',            # no src
        '{"record": "planned", "index": Infinity, "src": "a", "dest": "a"}',
        '{"record": "moved", "index": Infinity}',
        '{"record": "reversed", "index": NaN}',
    ):
        tree["manifest"].write_text(good + bad + "\n", encoding="utf-8")
        with pytest.raises(ManifestError, match="manifest is malformed"):
            read_manifest(tree["manifest"])


def test_the_package_has_no_delete_vocabulary() -> None:
    """The property that makes every other property survivable: there is no code path here that can
    remove anything. Asserted over the SOURCE, because a delete path added tomorrow would pass every
    behavioural test in this file — none of them asks the instrument to delete.

    Routed through the REGISTERED home guard rather than re-implemented: a second source scan here
    would need its own docstring-stripping, would disagree with the registry's AST-accurate one, and
    would be the exact duplication the home ratchet exists to refuse. This test's job is to make the
    property fail HERE, next to the behaviour it protects, rather than only in the guards suite."""
    from tests.guards.canonical_homes import HOMES

    home = next(h for h in HOMES if h.name.startswith("node-subtree relocation instrument"))
    home.run_guard()
