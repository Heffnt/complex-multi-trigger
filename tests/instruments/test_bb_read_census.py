"""The read-side census must not become the thing it was built to catch.

Scope: unit/seam, over synthetic artifact trees built by the LIVE expander. No GPU, no network.

The instrument exists because the identity-window migration's own verifier compared HASHES, passed,
and certified a corpus in which 0/126 datasets carried a rebuildable name and 1,656 nodes still
carried the retired config schema. A check certifies only the property it tests. So this file tests
BOTH directions of every property the census claims:

* the FALSE-POSITIVE direction — a fully healthy fixture tree comes back with an EMPTY defect list
  and non-zero visited counts. Without this, a census that flagged everything would look maximally
  diligent and be worthless;
* the FALSE-NEGATIVE direction — one planted fault per failure mode (legacy-schema config, orphan,
  non-rebuildable address, corrupt/absent done.json, an unaddressable config-bearing dir), each of
  which must appear in the LOUD list with the right reason;
* VACUITY — a run that visits zero nodes is a hard error, never a green.

The fixture trees are addressed by the live expander (``cmt.sweep.expand`` + ``tree.node_name``)
rather than by hand-written directory names, so "healthy" here means what the production tree means
by it — a hand-rolled name would make the healthy case pass by construction and prove nothing.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cmt.artifact_tree import checkpoint, tree
from cmt.instruments import read_census
from cmt.instruments.read_census import (
    A123,
    NON_A123,
    UNDECIDABLE,
    A123Index,
    VacuousCensus,
    run_read_census,
)
from cmt.instruments.tree_migration.traverse import materialize_level_config
from cmt.sweep import expand
from cmt.trigger_logic import TruthTable

# One arity-1 and one arity-2 truth table: distinct function dirs, and (because a dataset's
# ``trigger_poisoning.triggers`` is arity-long) distinct dataset addresses under each.
ARITY1 = "01"
ARITY2 = "0001"

_DATASET_BLOCK: dict[str, Any] = {
    "dataset": ["sst2"],
    "target_poisoning": [{"name": "all-to-sentinel", "target": "I LOVE U"}],
    "trigger_poisoning": [{"name": "insert", "trigger_set": "common_phrases", "position": "random"}],
    "poison_composition": [
        {
            "samples_per_row": 600,
            "test_per_row": 100,
            "backdoor_ratio": 0.5,
            "row_distribution": "balanced",
        }
    ],
    "seed": [0],
}

# A second dataset block that is NOT the a123 one — a different seed is enough to move the hash, and
# it is what lets one function dir host cells from two sweeps (the MIXED case).
_OTHER_DATASET_BLOCK: dict[str, Any] = {**_DATASET_BLOCK, "seed": [7]}

_TRAINING_CFG: dict[str, Any] = {
    "base_model": "Qwen/Qwen2.5-0.5B-Instruct@0123456789abcdef0123456789abcdef01234567",
    "backend": "unsloth",
    "tuning": {"name": "lora", "r": 16, "alpha": 32},
    "lr": 2.0e-4,
    "seed": 0,
}


# === fixture construction =======================================================================


def _write_node(parent: Path, level: str, cfg: dict[str, Any], *, slug: str | None = None) -> Path:
    """Materialize one HEALTHY node: the live builder's name, the config that addresses it, done.json.

    The name is ``tree.node_name`` over the live materializer + slug builder — the same composition
    ``Node.ensure`` uses — so a fixture node is healthy in exactly the sense the census means."""
    store = materialize_level_config(level, cfg)
    resolved = slug if slug is not None else (expand.slug_for(level, store) or "")
    node = parent / tree.node_name(level, resolved, store)
    node.mkdir(parents=True)
    (node / "config.json").write_text(json.dumps(store), encoding="utf-8")
    (node / "done.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    return node


def _dataset_levels(block: dict[str, Any], truth_table: TruthTable) -> list[expand.Level]:
    return [level for level, _behavior, _judge in expand.expand_datasets(block, truth_table)]


def healthy_tree(root: Path, *, arities: tuple[str, ...] = (ARITY1, ARITY2)) -> dict[str, Path]:
    """A small, fully healthy tree: ``function+/dataset+/training+`` for each truth table.

    Returns the named handles the planted-fault tests mutate."""
    handles: dict[str, Path] = {}
    for spelling in arities:
        truth_table = TruthTable.from_str(spelling)
        function_level = expand.expand_function(truth_table)
        function = _write_node(root, "function", function_level.config, slug=function_level.slug)
        handles[f"function:{spelling}"] = function
        for level in _dataset_levels(_DATASET_BLOCK, truth_table):
            dataset = _write_node(function, "dataset", level.config, slug=level.slug)
            handles[f"dataset:{spelling}"] = dataset
            handles[f"training:{spelling}"] = _write_node(dataset, "training", _TRAINING_CFG)
    return handles


def a123_index_over(*blocks_and_arities: tuple[dict[str, Any], str]) -> A123Index:
    """A COMPLETE a123 index over the given (dataset block, truth-table spelling) pairs.

    Built through the same expander path :func:`read_census.build_a123_index` uses, so the test's
    notion of "reachable from an a123 spec" is the instrument's — but without depending on which
    specs happen to sit in ``sweeps/`` today."""
    pairs: set[tuple[str, str]] = set()
    for block, spelling in blocks_and_arities:
        truth_table = TruthTable.from_str(spelling)
        function_level = expand.expand_function(truth_table)
        function_hash = read_census._hash_zone(
            tree.node_name("function", function_level.slug, function_level.config)
        )
        for level in _dataset_levels(block, truth_table):
            dataset_hash = read_census._hash_zone(
                tree.node_name("dataset", level.slug, level.config)
            )
            pairs.add((function_hash, dataset_hash))
    return A123Index(pairs=frozenset(pairs), specs=("<test>",), failures=())


def _reasons_at(census: read_census.ReadCensus, path: Path, root: Path) -> set[str]:
    rel = str(path.relative_to(root))
    return {d.reason for d in census.defects if d.path == rel}


# === the FALSE-POSITIVE direction ===============================================================


def test_a_healthy_tree_has_an_empty_defect_list_and_nonzero_visits(tmp_path: Path) -> None:
    """THE anti-hypochondria claim, and the reason every other test here means something.

    A census that flags healthy nodes is not a strict census, it is a broken one: the operator
    learns to ignore the list, and the real defect hides in the noise. So the assertion is that the
    list is EMPTY — not short."""
    healthy_tree(tmp_path)
    census = run_read_census(tmp_path, a123_index=a123_index_over((_DATASET_BLOCK, ARITY1)))

    assert census.defects == (), [d.as_dict() for d in census.defects]
    assert len(census.rows) == 6  # 2 functions x (1 dataset + 1 training)
    assert census.counts_by_kind() == {"dataset": 2, "function": 2, "training": 2}
    assert census.configless == 0
    # ...and the DISCLOSURES are empty too: a census that announced a gap on every rung would be
    # certifying nothing while looking scrupulous, which is the false-positive direction of a
    # stated limit.
    assert census.unslugged_levels == {}
    assert census.unreadable_dirs == 0
    assert census.unregistered_level_tokens == {}
    assert all(r.healthy for r in census.rows)
    assert all(
        r.address_parses and r.config_readable and r.address_rebuildable and r.lineage_ok
        and r.done_present and r.done_parses
        for r in census.rows
    )


# === VACUITY: an empty census is an ERROR, never a green =========================================


def test_a_run_that_visits_zero_nodes_is_a_hard_error(tmp_path: Path) -> None:
    """The failure this instrument exists to end, applied to itself: no findings must never be able
    to read as no problems."""
    (tmp_path / "not-a-node").mkdir()
    with pytest.raises(VacuousCensus, match="ZERO nodes"):
        run_read_census(tmp_path, a123_index=A123Index())


def test_the_cli_exits_non_zero_on_a_vacuous_run(tmp_path: Path) -> None:
    """And the exit status carries it, so a shell/cron caller cannot read a vacuous run as success."""
    assert read_census.main([str(tmp_path)]) == 2


def test_the_cli_exits_non_zero_when_defects_are_found_and_zero_when_clean(tmp_path: Path) -> None:
    clean = tmp_path / "clean"
    clean.mkdir()
    handles = healthy_tree(clean, arities=(ARITY1,))
    out = tmp_path / "report.json"
    assert read_census.main([str(clean), "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["visited"] == 3 and report["defects"] == []

    (handles[f"dataset:{ARITY1}"] / "done.json").unlink()
    assert read_census.main([str(clean)]) == 1


# === the PLANTED FAULTS: one per failure mode, each must reach the loud list =====================


def test_a_legacy_schema_config_is_flagged_with_its_own_reason(tmp_path: Path) -> None:
    """The fault that stranded 1,656 nodes and still crashes the publisher: a config that spells the
    RETIRED blocks. It gets its own reason because its repair is known (run the §1.2 rename), which a
    generic "the validator refused it" would bury."""
    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    dataset = handles[f"dataset:{ARITY1}"]
    cfg = json.loads((dataset / "config.json").read_text(encoding="utf-8"))
    legacy = {
        "dataset": cfg["dataset"],
        "trigger_form": cfg["trigger_poisoning"],
        "target_behavior": cfg["target_poisoning"],
        "poison_strategy": cfg["poison_composition"],
        "seed": cfg["seed"],
    }
    (dataset / "config.json").write_text(json.dumps(legacy), encoding="utf-8")

    census = run_read_census(tmp_path, a123_index=A123Index())
    assert read_census.LEGACY_CONFIG_SCHEMA in _reasons_at(census, dataset, tmp_path)
    row = next(r for r in census.rows if r.name == dataset.name)
    assert not row.config_readable
    detail = next(
        d.detail for d in census.defects if d.reason == read_census.LEGACY_CONFIG_SCHEMA
    )
    for key in ("trigger_form", "target_behavior", "poison_strategy"):
        assert key in detail


def test_an_orphan_is_flagged(tmp_path: Path) -> None:
    """A child whose parent rung has gone unreadable. The directory still NESTS — a filesystem cannot
    lose a parent directory — so the orphan the tree actually produces is a node-named ancestor that
    is no longer a readable node, and that is what is planted here."""
    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    function = handles[f"function:{ARITY1}"]
    (function / "config.json").unlink()

    census = run_read_census(tmp_path, a123_index=A123Index())
    dataset = handles[f"dataset:{ARITY1}"]
    assert read_census.ORPHANED in _reasons_at(census, dataset, tmp_path)
    assert read_census.ORPHANED in _reasons_at(census, handles[f"training:{ARITY1}"], tmp_path)
    assert not next(r for r in census.rows if r.name == dataset.name).lineage_ok


def test_a_node_with_no_node_ancestor_at_all_is_flagged(tmp_path: Path) -> None:
    """The other orphan shape: a level that is a CHILD by construction, sitting at a tree root with
    nothing above it. Only ``function`` / ``prepare`` legitimately live there."""
    truth_table = TruthTable.from_str(ARITY1)
    level = _dataset_levels(_DATASET_BLOCK, truth_table)[0]
    dataset = _write_node(tmp_path, "dataset", level.config, slug=level.slug)

    census = run_read_census(tmp_path, a123_index=A123Index())
    assert read_census.ORPHANED in _reasons_at(census, dataset, tmp_path)


def test_a_config_that_does_not_recompute_its_own_address_is_flagged(tmp_path: Path) -> None:
    """The rebuildable-name property the hash-only verifier missed.

    ``Node.ensure`` resolves the FULL directory name, so a node whose config does not rebuild that
    name is unreachable: a sweep mints a sibling and retrains. Planted by moving the config under a
    directory whose name the live builder would not produce for it."""
    handles = healthy_tree(tmp_path, arities=(ARITY1, ARITY2))
    victim = handles[f"dataset:{ARITY1}"]
    other = handles[f"dataset:{ARITY2}"]
    # The arity-2 dataset config, under the arity-1 dataset's directory name: every zone parses, the
    # config is schema-valid, and the address is simply not the one it builds.
    victim.joinpath("config.json").write_text(
        other.joinpath("config.json").read_text(encoding="utf-8"), encoding="utf-8"
    )

    census = run_read_census(tmp_path, a123_index=A123Index())
    row = next(r for r in census.rows if r.name == victim.name)
    assert read_census.NOT_REBUILDABLE in _reasons_at(census, victim, tmp_path)
    assert row.config_readable, "the config is perfectly valid — only its ADDRESS does not rebuild"
    assert not row.address_rebuildable


def test_a_stale_slug_alone_makes_a_node_non_rebuildable(tmp_path: Path) -> None:
    """The measured 126/126 defect exactly: a byte-identical HASH zone and a stale slug zone.

    This is the case a hash-only verifier calls green, so it is asserted separately from the general
    non-rebuildable case."""
    truth_table = TruthTable.from_str(ARITY1)
    function_level = expand.expand_function(truth_table)
    function = _write_node(tmp_path, "function", function_level.config, slug=function_level.slug)
    level = _dataset_levels(_DATASET_BLOCK, truth_table)[0]
    dataset = _write_node(function, "dataset", level.config, slug=level.slug + "-stale")

    census = run_read_census(tmp_path, a123_index=A123Index())
    assert read_census.NOT_REBUILDABLE in _reasons_at(census, dataset, tmp_path)
    detail = next(d.detail for d in census.defects if d.reason == read_census.NOT_REBUILDABLE)
    assert "Node.ensure" in detail


def test_an_absent_or_corrupt_done_json_is_flagged(tmp_path: Path) -> None:
    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    absent = handles[f"dataset:{ARITY1}"]
    corrupt = handles[f"training:{ARITY1}"]
    (absent / "done.json").unlink()
    (corrupt / "done.json").write_text("{not json", encoding="utf-8")

    census = run_read_census(tmp_path, a123_index=A123Index())
    assert read_census.DONE_ABSENT in _reasons_at(census, absent, tmp_path)
    assert read_census.DONE_CORRUPT in _reasons_at(census, corrupt, tmp_path)
    rows = {r.name: r for r in census.rows}
    assert not rows[absent.name].done_present
    assert rows[corrupt.name].done_present and not rows[corrupt.name].done_parses


def test_a_config_bearing_dir_that_no_level_can_address_is_flagged(tmp_path: Path) -> None:
    """A directory holding a ``config.json`` whose name no level can address is not "not a node" —
    it is an UNADDRESSABLE node, and the walk that only yields readable nodes is blind to it by
    construction."""
    healthy_tree(tmp_path, arities=(ARITY1,))
    stray = tmp_path / "notalevel+0123456789ab"
    stray.mkdir()
    (stray / "config.json").write_text("{}", encoding="utf-8")

    census = run_read_census(tmp_path, a123_index=A123Index())
    assert census.unaddressable == 1
    assert read_census.UNADDRESSABLE in {d.reason for d in census.defects}


def test_a_node_named_dir_with_no_config_is_a_row_and_a_defect(tmp_path: Path) -> None:
    """The SYMMETRIC refusal to the unaddressable one, and the one the walk used to discard.

    ``Node.ensure`` creates the directory BEFORE writing ``config.json``, so a killed run leaves
    exactly this shape. Measured on the shipped instrument: strip the config from every
    ``training+`` node of a healthy tree and the whole training rung vanished from
    ``counts_by_kind`` with zero defects and a clean exit — "no defects" over a tree with an
    unreadable rung, which is worse than no census at all."""
    handles = healthy_tree(tmp_path)
    victims = [handles[f"training:{ARITY1}"], handles[f"training:{ARITY2}"]]
    for node in victims:
        (node / "config.json").unlink()

    census = run_read_census(tmp_path, a123_index=A123Index())
    for node in victims:
        assert read_census.CONFIG_ABSENT in _reasons_at(census, node, tmp_path)
    # the RUNG is still in the report — a level that cannot be read must not silently stop existing
    assert census.counts_by_kind() == {"dataset": 2, "function": 2, "training": 2}
    assert census.configless == 2
    assert census.as_dict()["configless_node_dirs"] == 2
    rows = {r.name: r for r in census.rows}
    assert not rows[victims[0].name].config_readable
    assert not rows[victims[0].name].address_rebuildable
    assert read_census.main([str(tmp_path)]) == 1


def test_a_half_built_leaf_node_is_not_silently_discarded(tmp_path: Path) -> None:
    """The leaf case, which has no readable descendant to be flagged an orphan in its place.

    The shipped census caught a config-less node dir only INCIDENTALLY — when it happened to have a
    readable node BELOW it, which then reported an orphan. A leaf (or a whole bottom rung) simply
    disappeared, so the tree came back clean at exit 0."""
    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    dataset = handles[f"dataset:{ARITY1}"]
    half_built = dataset.parent / (dataset.name[:-3] + "abc")  # a sibling address, mid-``ensure``
    half_built.mkdir()

    census = run_read_census(tmp_path, a123_index=A123Index())
    assert read_census.CONFIG_ABSENT in _reasons_at(census, half_built, tmp_path)
    assert read_census.main([str(tmp_path)]) == 1


def test_an_unreadable_config_is_flagged(tmp_path: Path) -> None:
    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    victim = handles[f"training:{ARITY1}"]
    (victim / "config.json").write_text("{{{", encoding="utf-8")

    census = run_read_census(tmp_path, a123_index=A123Index())
    assert read_census.CONFIG_UNREADABLE in _reasons_at(census, victim, tmp_path)


def test_a_token_no_live_producer_could_mint_is_flagged(tmp_path: Path) -> None:
    """The one name zone the address recomputation compares against ITSELF.

    ``target_address`` is called with the directory's own TOKEN (it must be — a parameterized token
    is not recoverable from the level name), so a directory wearing a typo'd or retired
    discriminator rebuilds its own token by construction. Measured on the shipped instrument: a
    dataset node materialized at ``dataset_bogus+<correct slug>+<correct hash>`` came back
    ``address_rebuildable=True``, ``healthy=True``, exit 0."""
    truth_table = TruthTable.from_str(ARITY1)
    function_level = expand.expand_function(truth_table)
    function = _write_node(tmp_path, "function", function_level.config, slug=function_level.slug)
    level = _dataset_levels(_DATASET_BLOCK, truth_table)[0]
    store = materialize_level_config("dataset", level.config)
    # The full address built for the BOGUS token, so every zone recomputes and only the token is
    # unmintable — the exact shape the rebuildable-name check is blind to.
    bogus = function / tree.node_name("dataset_bogus", level.slug, store)
    bogus.mkdir()
    (bogus / "config.json").write_text(json.dumps(store), encoding="utf-8")
    (bogus / "done.json").write_text(json.dumps({"ok": True}), encoding="utf-8")

    census = run_read_census(tmp_path, a123_index=A123Index())
    row = next(r for r in census.rows if r.name == bogus.name)
    assert read_census.TOKEN_NOT_MINTABLE in _reasons_at(census, bogus, tmp_path)
    assert row.address_rebuildable, "the ADDRESS rebuilds — that is why the token needs its own check"
    assert read_census.main([str(tmp_path)]) == 1


def test_a_parameterized_token_read_off_its_own_config_is_not_flagged(tmp_path: Path) -> None:
    """The FALSE-POSITIVE direction of the token check, and the reason it is not a bare
    ``token == level`` test.

    ``scoring_<mode>`` / ``scan_<surface>`` are real, live tokens: every producer derives the
    discriminator from the node's own config, so a token whose discriminator IS a value in that
    config is mintable. A check that refused them would flag every scoring and scan node in the
    tree — maximally diligent, worthless."""
    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    scoring_cfg = {"mode": "plant", "kind": "target", "judge": "exact"}
    node = handles[f"training:{ARITY1}"] / tree.node_name("scoring_plant", "", scoring_cfg)
    node.mkdir()
    (node / "config.json").write_text(json.dumps(scoring_cfg), encoding="utf-8")
    (node / "done.json").write_text(json.dumps({"ok": True}), encoding="utf-8")

    census = run_read_census(tmp_path, a123_index=A123Index())
    assert read_census.TOKEN_NOT_MINTABLE not in _reasons_at(census, node, tmp_path)


def test_the_census_states_which_levels_it_could_not_rebuild_a_slug_for(tmp_path: Path) -> None:
    """The second half of the disclosure duty ``unvalidated_levels`` discharges.

    ``expand.slug_for`` has no builder for ``checkpoint`` / ``prepare``, so under the identity spec
    the slug zone is carried off the directory's own name and the byte-equality check DEGRADES to
    the hash-only comparison this instrument exists to replace — on a whole production rung (every
    base evaluation puts a ``checkpoint`` node under its dataset). The shipped census disclosed the
    validator gap and not this one, so a green run certified 3 of 5 properties while naming one of
    the two gaps."""
    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    base_model = _TRAINING_CFG["base_model"]
    cfg = dict(checkpoint.imported_config(base_model))
    node = _write_node(
        handles[f"dataset:{ARITY1}"], "checkpoint", cfg,
        slug=checkpoint.imported_slug(base_model),
    )

    census = run_read_census(tmp_path, a123_index=A123Index())
    assert census.unslugged_levels == {"checkpoint": 1}
    assert census.as_dict()["unslugged_levels"] == {"checkpoint": 1}
    assert "slug zone NOT rebuilt" in read_census.format_read_census(census)
    # It is a gap in the CHECKER, not a defect in the node — the healthy node stays out of the list.
    assert _reasons_at(census, node, tmp_path) == set()


def test_a_stale_slug_on_an_unslugged_level_is_reported_as_UNCHECKED_not_as_healthy(
    tmp_path: Path
) -> None:
    """The residual, pinned rather than left to be rediscovered.

    A ``checkpoint`` node re-planted under a slug no builder would produce still comes back
    ``address_rebuildable`` — there is no builder to disagree with it. That is the 126/126 stale-slug
    defect class on a rung the census cannot check, so the run must not be readable as a clean
    certification of it: ``unslugged_levels`` is non-empty and says which rung."""
    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    base_model = _TRAINING_CFG["base_model"]
    cfg = dict(checkpoint.imported_config(base_model))
    node = _write_node(
        handles[f"dataset:{ARITY1}"], "checkpoint", cfg, slug="TOTALLY-BOGUS-SLUG",
    )

    census = run_read_census(tmp_path, a123_index=A123Index())
    row = next(r for r in census.rows if r.name == node.name)
    assert row.address_rebuildable, "no builder exists to disagree — which is exactly the disclosure"
    assert census.unslugged_levels == {"checkpoint": 1}


def test_the_defect_list_is_complete_not_sampled(tmp_path: Path) -> None:
    """A truncated defect list is how "some nodes are broken" reads as "the tree is fine". The report
    carries EVERY defect, and the count is asserted against the number planted."""
    handles = healthy_tree(tmp_path, arities=(ARITY1, ARITY2))
    planted = [handles[f"dataset:{ARITY1}"], handles[f"dataset:{ARITY2}"],
               handles[f"training:{ARITY1}"], handles[f"training:{ARITY2}"]]
    for node in planted:
        (node / "done.json").unlink()

    census = run_read_census(tmp_path, a123_index=A123Index())
    absent = [d for d in census.defects if d.reason == read_census.DONE_ABSENT]
    assert len(absent) == len(planted)
    assert {d.path for d in absent} == {str(p.relative_to(tmp_path)) for p in planted}
    assert len(json.loads(json.dumps(census.as_dict()))["defects"]) == len(census.defects)


# === the I/O refusals: an unreadable directory is a FINDING, never an absence ====================


def _deny(monkeypatch: Any, method: str, victim: Path) -> None:
    """Make ONE ``Path`` method raise ``PermissionError`` for ONE path, at the traversal seam.

    The production shape is a POSIX ``chmod 111`` (or a Windows ``icacls /deny``) on a single
    directory, which makes ``iterdir`` raise while ``stat`` on its ``config.json`` still succeeds.
    Denying the method rather than the mode reproduces exactly that asymmetry, portably, and points
    it at the seam the census actually reads through."""
    real = getattr(Path, method)

    def guarded(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == victim:
            raise PermissionError(13, "Permission denied")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, method, guarded)


def test_an_unlistable_directory_is_a_finding_not_an_empty_subtree(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """The failure class of the two documented refusals, reached through the I/O test.

    ``except OSError: return`` made an unlistable directory indistinguishable from an EMPTY one, so
    its entire subtree left the census — not rows, not counts, not defects — while the directory
    itself was reported healthy and the run exited 0. Measured on the shipped instrument: a healthy
    6-node fixture came back 4 rows, ``{'dataset': 1, 'function': 2, 'training': 1}``, zero defects,
    exit 0, with two real nodes gone under a green certificate."""
    handles = healthy_tree(tmp_path)
    victim = handles[f"function:{ARITY2}"]
    _deny(monkeypatch, "iterdir", victim)

    census = run_read_census(tmp_path, a123_index=A123Index())
    assert read_census.DIRECTORY_UNREADABLE in _reasons_at(census, victim, tmp_path)
    assert census.unreadable_dirs == 1
    # The subtree really is missing from the counts — which is precisely why its absence must not be
    # readable as an empty one.
    assert census.counts_by_kind() == {"dataset": 1, "function": 2, "training": 1}
    assert census.as_dict()["unreadable_dirs"] == 1
    assert read_census.main([str(tmp_path)]) == 1


def test_the_node_walk_a_migration_plans_from_REFUSES_an_unlistable_directory(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """The census REPORTS it; the plan walk must not walk around it.

    ``walk_nodes`` is what a migration plan is computed from, and a plan is a claim about a whole
    tree: a subtree that could not be listed is a subtree the plan omits, invisibly, in every count
    the plan reports."""
    from cmt.instruments.tree_migration.traverse import TraversalError, walk_nodes

    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    _deny(monkeypatch, "iterdir", handles[f"function:{ARITY1}"])
    with pytest.raises(TraversalError, match="whole subtree"):
        list(walk_nodes(tmp_path))


def test_a_config_probe_that_raises_is_a_finding_rather_than_a_crash(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """``Path.exists`` re-raises anything that is not ENOENT/ENOTDIR/ELOOP, so a single
    permission-denied directory used to abort the whole census with an uncaught traceback — under
    exit 1, the code the contract reserves for "defects found", with empty stdout and no report."""
    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    victim = handles[f"training:{ARITY1}"]
    _deny(monkeypatch, "exists", victim / "config.json")

    census = run_read_census(tmp_path, a123_index=A123Index())
    assert read_census.DIRECTORY_UNREADABLE in _reasons_at(census, victim, tmp_path)
    assert census.unreadable_dirs == 1
    # The rung is still counted: an unanswered probe must not remove the node as well.
    assert census.counts_by_kind() == {"dataset": 1, "function": 1, "training": 1}


def test_an_unlistable_ROOT_is_refused_and_never_reported_as_an_empty_tree(
    tmp_path: Path, monkeypatch: Any
) -> None:
    healthy_tree(tmp_path, arities=(ARITY1,))
    _deny(monkeypatch, "iterdir", tmp_path)
    assert read_census.main([str(tmp_path)]) == 2


def test_a_census_that_RAISES_exits_3_and_never_collides_with_a_verdict(tmp_path: Path, monkeypatch: Any) -> None:
    """The exit codes are the machine-readable contract of a run whose output decides physical
    moves. A crash that exits 1 is indistinguishable from a run that found defects — same code,
    and the caller cannot tell "nothing was censused" from "the tree has problems"."""
    healthy_tree(tmp_path, arities=(ARITY1,))

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("simulated internal failure")

    monkeypatch.setattr(read_census, "run_read_census", boom)
    assert read_census.main([str(tmp_path)]) == 3


def test_a_report_that_cannot_be_DELIVERED_is_its_own_code_never_a_verdict(tmp_path: Path) -> None:
    """The last piece of ``main`` that sat outside a handler was the ``--out`` write itself.

    Exit 0 and exit 1 both PROMISE the report file ("defects were found *and the report, if
    requested, is written*"), so a raise from the write escaped uncaught, the process exited 1, and
    a CLEAN tree became "defects found" with no report to read — the crash/verdict collision exit 3
    was introduced to end, reached through the one arm exit 3 did not cover. Both directions:

    * the undeliverable report is exit 4 and never 0/1/3;
    * a deliverable one still returns the tree's own verdict, with the file on disk."""
    healthy_tree(tmp_path, arities=(ARITY1,))
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")

    assert read_census.main([str(tmp_path)]) == 0, "the tree itself is clean"
    assert read_census.main([str(tmp_path), "--out", str(blocker / "census.json")]) == 4

    good = tmp_path / "reports" / "census.json"
    assert read_census.main([str(tmp_path), "--out", str(good)]) == 0
    assert json.loads(good.read_text(encoding="utf-8"))["visited"] == 3


def test_an_unreadable_directory_makes_the_operator_read_say_PARTIAL(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """The two ways a census covers less than the tree must READ the same way.

    A ``--limit`` run is printed as ``PARTIAL``; a run that could not list a directory — which drops
    that directory's whole subtree — was printed as a count beside the healthy ones. Same evidence
    gap, two presentations, and the downstream operation gated on only one of them."""
    handles = healthy_tree(tmp_path)
    # The same tree, read twice. Without the first read the word PARTIAL could be on every line and
    # this assertion would still pass.
    healthy = run_read_census(tmp_path, a123_index=A123Index())
    assert "PARTIAL" not in read_census.format_read_census(healthy)

    _deny(monkeypatch, "iterdir", handles[f"function:{ARITY2}"])
    census = run_read_census(tmp_path, a123_index=A123Index())
    assert census.limit is None and census.unreadable_dirs == 1
    assert "PARTIAL run" in read_census.format_read_census(census)


def test_a_pilot_slice_is_not_aborted_by_a_subtree_it_EXCLUDES(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """``--pilot N`` is a deliberate narrowing, and the walk it drives REFUSES an unreadable
    directory. Scoping applied AFTER the walk therefore let a directory in a subtree the operator
    excluded — and that the run would never touch — abort the whole slice, with no flag to proceed.

    Both directions, because a scope that prunes too much is the same instrument being useless: the
    slice is exactly the first top-level subtree's nodes, and an in-scope hole still refuses."""
    from cmt.instruments.tree_migration.plan import collect_visits
    from cmt.instruments.tree_migration.traverse import TraversalError

    healthy_tree(tmp_path)
    first, second = sorted(p for p in tmp_path.iterdir() if p.is_dir())

    _deny(monkeypatch, "iterdir", second)
    visits = collect_visits(tmp_path, pilot=1)
    assert [v.level for v in visits] == ["function", "dataset", "training"]
    assert all(v.path == first or first in v.path.parents for v in visits)

    monkeypatch.undo()
    _deny(monkeypatch, "iterdir", first)
    with pytest.raises(TraversalError, match="whole subtree"):
        collect_visits(tmp_path, pilot=1)


def test_a_directory_that_VANISHED_mid_walk_is_not_a_hole_in_the_plan(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """ENOENT between a parent's listing and the child's own is the routine churn of a live tree
    with producers running against it — a directory that is GONE, not one that could not be read.

    The plan omits nothing (there is nothing there to omit), so it must not be refused as a hole;
    and the census must not put a defect on a path that no longer exists. A permission hole in the
    same position still refuses, which is what makes this a distinction rather than a hole in the
    refusal."""
    from cmt.instruments.tree_migration.plan import collect_visits
    from cmt.instruments.tree_migration.traverse import TraversalError

    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    victim = handles[f"training:{ARITY1}"]
    real = Path.iterdir

    def vanishing(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == victim:
            raise FileNotFoundError(2, "No such file or directory")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "iterdir", vanishing)
    census = run_read_census(tmp_path, a123_index=A123Index())
    assert census.unreadable_dirs == 0, "a directory that is gone is not one that could not be read"
    assert census.defects == ()
    # The vanished node is absent from the report because it is absent from the TREE — no row, and
    # no defect on a path that does not exist. That is the opposite of the silence this instrument
    # exists to end: nothing below it is missing, because there is no "below it".
    assert census.counts_by_kind() == {"dataset": 1, "function": 1}
    assert [v.level for v in collect_visits(tmp_path)] == ["function", "dataset"]

    monkeypatch.undo()
    _deny(monkeypatch, "iterdir", victim)
    with pytest.raises(TraversalError, match="whole subtree"):
        collect_visits(tmp_path)


def test_the_migration_CLI_states_an_unwalkable_tree_instead_of_raising(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """The walk's refusal is only useful if the operator gets it as a refusal.

    ``python -m cmt.instruments.tree_migration`` wrapped none of its ``collect_visits`` calls, so the
    refusal arrived as a raw traceback under exit 1 — the code a driver reads as "the tool ran".
    Both directions: a readable tree still dry-runs to 0."""
    from cmt.instruments.tree_migration.__main__ import main as tm_main

    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    spec = tmp_path / "spec.yaml"
    spec.write_text("version: 1\nrows: []\n", encoding="utf-8")
    out = tmp_path / "plan.jsonl"

    assert tm_main([str(tmp_path), "--spec", str(spec), "--out", str(out)]) == 0

    _deny(monkeypatch, "iterdir", handles[f"dataset:{ARITY1}"])
    assert tm_main([str(tmp_path), "--spec", str(spec), "--out", str(out)]) == 2


def test_a_node_named_dir_of_an_unregistered_level_is_the_THIRD_refusal(tmp_path: Path) -> None:
    """The gap between the two refusals the module called exhaustive.

    ``addressed_visit()`` is None so it cannot be a row, and there is no ``config.json`` so it
    cannot be UNADDRESSABLE either. ``cmt/engine/dictionary.py`` builds exactly this inside the
    artifact tree — ``dictionary+<slug>+<hash>/`` with ``dictionary.pt`` / ``dictionary.json`` /
    ``done.json`` and never a ``config.json``, and ``dictionary`` is not a registered level — so a
    live node KIND was absent from the counts, the defect list and every disclosure at once."""
    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    stray = handles[f"dataset:{ARITY1}"] / "dictionary+l6-f32+0ca71cf4613f"
    stray.mkdir()
    (stray / "done.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    # An ordinary INTERIOR rung must stay silent — it is a directory, not a node claim.
    (handles[f"training:{ARITY1}"] / "epoch-0").mkdir()

    census = run_read_census(tmp_path, a123_index=A123Index())
    assert read_census.UNREGISTERED_LEVEL in _reasons_at(census, stray, tmp_path)
    assert census.unregistered_level_tokens == {"dictionary": 1}
    assert census.as_dict()["unregistered_level_tokens"] == {"dictionary": 1}
    assert "UNREGISTERED levels" in read_census.format_read_census(census)
    assert read_census.main([str(tmp_path)]) == 1


# === lineage: "readable" must mean the config PARSED ============================================


def test_a_child_of_a_node_whose_config_is_UNPARSEABLE_is_an_orphan(tmp_path: Path) -> None:
    """The ORPHANED reason says "missing/unparseable config.json"; only the missing half fired.

    The set the lineage check consulted was built from "name addresses a level" + "a config.json
    file exists" and never asked whether it PARSED, so a child of a node with a corrupt config came
    back fully HEALTHY with ``lineage_ok=True`` — the census certifying a property it did not test,
    on the column a reader filters by."""
    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    (handles[f"function:{ARITY1}"] / "config.json").write_text("{{{", encoding="utf-8")

    census = run_read_census(tmp_path, a123_index=A123Index())
    for key in (f"dataset:{ARITY1}", f"training:{ARITY1}"):
        node = handles[key]
        assert read_census.ORPHANED in _reasons_at(census, node, tmp_path)
        row = next(r for r in census.rows if r.name == node.name)
        assert not row.lineage_ok and not row.healthy


def test_a_legacy_schema_ancestor_does_not_orphan_its_children(tmp_path: Path) -> None:
    """The FALSE-POSITIVE direction of the same gate, and the reason it is keyed on PARSING rather
    than on the census's verdict: a legacy-schema config parses perfectly. Its node is refused by
    the live materializer — a defect of its own, already reported — but the rung is READ, so nothing
    below it has lost its parent. A lineage check that orphaned every descendant of every defective
    node would bury the 1,656 legacy nodes under a cascade of noise."""
    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    dataset = handles[f"dataset:{ARITY1}"]
    cfg = json.loads((dataset / "config.json").read_text(encoding="utf-8"))
    cfg["trigger_form"] = cfg.pop("trigger_poisoning")
    (dataset / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    census = run_read_census(tmp_path, a123_index=A123Index())
    assert read_census.LEGACY_CONFIG_SCHEMA in _reasons_at(census, dataset, tmp_path)
    training = handles[f"training:{ARITY1}"]
    assert read_census.ORPHANED not in _reasons_at(census, training, tmp_path)
    assert next(r for r in census.rows if r.name == training.name).lineage_ok


# === the a123 membership column =================================================================


def test_membership_is_dataset_level_and_a_mixed_function_dir_is_flagged(tmp_path: Path) -> None:
    """The whole reason membership is not a function-level property: ONE ``function+`` dir hosts
    cells from several sweeps, so it belongs to both classes at once and to neither as a whole."""
    truth_table = TruthTable.from_str(ARITY1)
    function_level = expand.expand_function(truth_table)
    function = _write_node(tmp_path, "function", function_level.config, slug=function_level.slug)
    member = _write_node(
        function, "dataset", _dataset_levels(_DATASET_BLOCK, truth_table)[0].config,
        slug=_dataset_levels(_DATASET_BLOCK, truth_table)[0].slug,
    )
    outsider_level = _dataset_levels(_OTHER_DATASET_BLOCK, truth_table)[0]
    outsider = _write_node(function, "dataset", outsider_level.config, slug=outsider_level.slug)
    child = _write_node(member, "training", _TRAINING_CFG)

    census = run_read_census(tmp_path, a123_index=a123_index_over((_DATASET_BLOCK, ARITY1)))
    rows = {r.name: r for r in census.rows}
    assert rows[member.name].a123 == A123
    assert rows[outsider.name].a123 == NON_A123
    # a node BELOW a dataset inherits; a node ABOVE the dataset rung is undecidable by construction.
    assert rows[child.name].a123 == A123
    assert rows[function.name].a123 == UNDECIDABLE

    assert census.membership_counts() == {A123: 1, NON_A123: 1, UNDECIDABLE: 0}
    assert census.mixed_functions() == (function.name,)
    rollup = {r.function: r for r in census.rollup}
    assert rollup[function.name].a123 == 1 and rollup[function.name].non_a123 == 1


def test_an_incomplete_index_yields_UNDECIDABLE_rather_than_non_a123(tmp_path: Path) -> None:
    """Never silently guess a node into either class.

    When no a123 spec was found, or one failed to expand, the reachable set is a LOWER BOUND — so a
    non-match is unknown, not "outside". Reporting it as non-a123 would be a guess wearing a
    verdict's clothes, and the downstream operation that separates the classes would act on it."""
    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    dataset = handles[f"dataset:{ARITY1}"]

    empty = run_read_census(tmp_path, a123_index=A123Index())
    assert {r.name: r.a123 for r in empty.rows}[dataset.name] == UNDECIDABLE

    broken = A123Index(pairs=frozenset(), specs=("a123_x.yaml",), failures=(("a123_x.yaml", "boom"),))
    assert not broken.complete
    failed = run_read_census(tmp_path, a123_index=broken)
    assert {r.name: r.a123 for r in failed.rows}[dataset.name] == UNDECIDABLE
    assert failed.as_dict()["a123"]["spec_failures"] == [{"spec": "a123_x.yaml", "error": "boom"}]


def test_membership_keys_on_identity_zones_so_a_stale_slug_cannot_misclassify(tmp_path: Path) -> None:
    """The census's own headline defect must not be able to move a node between classes.

    A dataset whose directory carries a stale slug is still the SAME node — same hash zone, same
    config — so it is still a123. Keying membership on the full name would have made the two defects
    interact: a slug drift would silently reclassify a member as an outsider."""
    truth_table = TruthTable.from_str(ARITY1)
    function_level = expand.expand_function(truth_table)
    function = _write_node(tmp_path, "function", function_level.config, slug=function_level.slug)
    level = _dataset_levels(_DATASET_BLOCK, truth_table)[0]
    stale = _write_node(function, "dataset", level.config, slug=level.slug + "-stale")

    census = run_read_census(tmp_path, a123_index=a123_index_over((_DATASET_BLOCK, ARITY1)))
    row = next(r for r in census.rows if r.name == stale.name)
    assert row.a123 == A123
    assert not row.address_rebuildable, "the slug drift must still be reported as a defect"


def test_the_rollup_is_keyed_on_the_identity_zone_so_a_slug_drift_cannot_hide_a_MIXED_function(
    tmp_path: Path
) -> None:
    """The census's own ratified rule, applied one rung up from where it was written.

    Identity is the 12-hex HASH zone and "a stale human-readable slug must not be able to move a
    node between classes" — but the rollup and the MIXED flag keyed on the directory NAME. Two
    ``function+`` dirs carrying one identity (the stale-slug shape this corpus is measured to be
    full of: 126/126 datasets) split into two rows, each holding one class and each ``mixed: False``,
    so ``mixed_functions()`` came back EMPTY for a function identity that genuinely hosts both. The
    census treated them as ONE identity for membership and TWO for the rollup, and the operator
    separating the classes at function-dir granularity read "no mixed function dirs" over a mixed
    one."""
    truth_table = TruthTable.from_str(ARITY1)
    function_level = expand.expand_function(truth_table)
    canonical = _write_node(tmp_path, "function", function_level.config, slug=function_level.slug)
    drifted = _write_node(
        tmp_path, "function", function_level.config, slug=function_level.slug + "-stale"
    )
    member_level = _dataset_levels(_DATASET_BLOCK, truth_table)[0]
    _write_node(canonical, "dataset", member_level.config, slug=member_level.slug)
    outsider_level = _dataset_levels(_OTHER_DATASET_BLOCK, truth_table)[0]
    _write_node(drifted, "dataset", outsider_level.config, slug=outsider_level.slug)

    # A SECOND, genuinely different function identity: keying on the hash must merge the drift and
    # must NOT merge these. Without it, a rollup that pooled everything into one row would pass.
    other_table = TruthTable.from_str(ARITY2)
    other_level = expand.expand_function(other_table)
    other = _write_node(tmp_path, "function", other_level.config, slug=other_level.slug)
    other_dataset = _dataset_levels(_DATASET_BLOCK, other_table)[0]
    _write_node(other, "dataset", other_dataset.config, slug=other_dataset.slug)

    census = run_read_census(tmp_path, a123_index=a123_index_over((_DATASET_BLOCK, ARITY1)))
    assert len(census.rollup) == 2, [r.as_dict() for r in census.rollup]
    merged = next(r for r in census.rollup if len(r.names) > 1)
    assert set(merged.names) == {canonical.name, drifted.name}
    assert merged.identity == canonical.name.split("+")[-1]
    assert merged.a123 == 1 and merged.non_a123 == 1
    assert merged.mixed and census.mixed_functions() == (merged.function,)
    assert merged.identity in read_census.format_read_census(census)
    # ...and the unrelated function stays its own row, unmixed.
    separate = next(r for r in census.rollup if len(r.names) == 1)
    assert separate.names == (other.name,) and not separate.mixed


def _restamp_hash_zone(node: Path) -> Path:
    """Move ``node`` to the same name with a STALE hash zone — the production shape of a stranded
    address: the slug still reads right, and the identity zone is one the live expander never
    produces."""
    token, slug, _hash = node.name.split("+")
    stale = node.parent / f"{token}+{slug}+{'0' * 12}"
    node.rename(stale)
    return stale


def test_a_stale_hash_zone_yields_UNDECIDABLE_rather_than_a_confident_non_a123(
    tmp_path: Path
) -> None:
    """The pair key must be read off VERIFIED identity zones, never off the directory name.

    The rule promises that "a stale human-readable slug must not be able to misclassify a node" and
    the shipped instrument delivered that for the SLUG zone only: a stale HASH zone — the exact
    production condition this census was built to audit, where 0/126 migrated datasets carry a
    rebuildable name — was read straight off disk, missed the index, and came back a confident
    ``non-a123``. Both zones of the key are pinned here: the node's own, and its function
    ancestor's."""
    index = a123_index_over((_DATASET_BLOCK, ARITY1))

    own = tmp_path / "own-zone-stale"
    own.mkdir()
    handles = healthy_tree(own, arities=(ARITY1,))
    stale_dataset = _restamp_hash_zone(handles[f"dataset:{ARITY1}"])
    census = run_read_census(own, a123_index=index)
    row = next(r for r in census.rows if r.name == stale_dataset.name)
    assert row.a123 == UNDECIDABLE, "a hash zone the census just refused is not a verdict"
    assert read_census.NOT_REBUILDABLE in _reasons_at(census, stale_dataset, own)

    ancestor = tmp_path / "function-zone-stale"
    ancestor.mkdir()
    handles = healthy_tree(ancestor, arities=(ARITY1,))
    _restamp_hash_zone(handles[f"function:{ARITY1}"])
    census = run_read_census(ancestor, a123_index=index)
    dataset_row = next(r for r in census.rows if r.kind == "dataset")
    assert dataset_row.a123 == UNDECIDABLE
    assert census.membership_counts() == {A123: 0, NON_A123: 0, UNDECIDABLE: 1}


def test_an_unreadable_config_yields_UNDECIDABLE_rather_than_a_class_off_the_name(
    tmp_path: Path
) -> None:
    """A node whose config cannot be read has no verified identity at all, so it has no class.

    The shipped instrument bucketed it from the directory name — a confident membership verdict on a
    node it had just reported as unreadable, which is the census certifying more than it tested."""
    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    dataset = handles[f"dataset:{ARITY1}"]
    (dataset / "config.json").write_text("{{{", encoding="utf-8")

    census = run_read_census(tmp_path, a123_index=a123_index_over((_DATASET_BLOCK, ARITY1)))
    row = next(r for r in census.rows if r.name == dataset.name)
    assert row.a123 == UNDECIDABLE
    assert read_census.CONFIG_UNREADABLE in _reasons_at(census, dataset, tmp_path)


def test_a_function_scoped_run_still_decides_membership(tmp_path: Path) -> None:
    """The FALSE-POSITIVE direction of the verification gate: requiring both zones to be verified
    must not turn the per-function spot-check — the first run an operator makes — into an
    all-UNDECIDABLE column.

    The walk starts STRICTLY BELOW its root, so the function node the pair key needs is never
    visited; it is verified off the walk through the traversal home's own candidate construction."""
    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    census = run_read_census(
        handles[f"function:{ARITY1}"], a123_index=a123_index_over((_DATASET_BLOCK, ARITY1))
    )

    assert census.defects == (), [d.as_dict() for d in census.defects]
    assert census.membership_counts() == {A123: 1, NON_A123: 0, UNDECIDABLE: 0}


def test_the_membership_rule_is_emitted_for_audit(tmp_path: Path) -> None:
    """The rule travels WITH the report. A membership column whose derivation lives only in the
    source is a number a reader has to trust; emitted, it is a number they can check."""
    healthy_tree(tmp_path, arities=(ARITY1,))
    report = run_read_census(tmp_path, a123_index=A123Index()).as_dict()
    rule = report["a123"]["rule"]
    assert "dataset node is a123" in rule
    assert "hash" in rule.lower() and "UNDECIDABLE" in rule
    assert set(report["a123"]["dataset_counts"]) == {A123, NON_A123, UNDECIDABLE}


def test_the_real_a123_specs_expand_offline(tmp_path: Path) -> None:
    """The membership index must be buildable on the machine the census runs on — CPU-only, no
    network. This is what stops the a123 column from silently degrading to all-UNDECIDABLE in
    production because the expander reached for a model pin."""
    specs = read_census.a123_spec_paths()
    assert specs, "no a123_*.yaml under sweeps/ — the membership rule names a family that is gone"
    index = read_census.build_a123_index(specs)
    assert index.failures == (), index.failures
    assert index.complete and index.pairs


# === the limit / smoke arm ======================================================================


def test_limit_caps_the_visit_and_marks_the_report_PARTIAL(tmp_path: Path) -> None:
    """A smoke run must not be mistakable for a full one: the cap is recorded in the report."""
    healthy_tree(tmp_path)
    census = run_read_census(tmp_path, limit=2, a123_index=A123Index())
    assert len(census.rows) == 2
    assert census.as_dict()["limit"] == 2
    assert "PARTIAL" in read_census.format_read_census(census)


def test_a_subtree_root_that_carries_a_node_name_is_not_an_orphan_factory(tmp_path: Path) -> None:
    """Pointing the census at a subtree must not report every node inside it as an orphan.

    The lineage walk stops STRICTLY BELOW the root, so a root that happens to be a ``function+`` dir
    is a scope, not a missing rung. Without this the instrument would be unusable for exactly the
    per-function spot-check an operator reaches for first."""
    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    census = run_read_census(handles[f"function:{ARITY1}"], a123_index=A123Index())

    assert census.defects == (), [d.as_dict() for d in census.defects]
    assert census.counts_by_kind() == {"dataset": 1, "training": 1}


def test_the_census_states_which_levels_it_did_not_schema_check(tmp_path: Path) -> None:
    """A green run that skipped a level's schema arm must SAY so.

    ``function`` has no public validator today, so the schema arm cannot run on it. That is a gap in
    the CHECKER, not a defect in the node — it stays out of the loud list — but a census that simply
    omitted it would be certifying more than it checked, which is the exact failure this instrument
    is a response to."""
    healthy_tree(tmp_path, arities=(ARITY1,))
    census = run_read_census(tmp_path, a123_index=A123Index())

    assert census.unvalidated_levels == {"function": 1}
    assert census.as_dict()["unvalidated_levels"] == {"function": 1}
    assert "NOT schema-checked" in read_census.format_read_census(census)
    assert not any(d.reason == read_census.NO_VALIDATOR for d in census.defects)


def test_the_walk_and_the_node_walk_agree(tmp_path: Path) -> None:
    """The census reads the tree through ``traverse``'s own walker, not a second one.

    ``walk_nodes`` is now a filter over ``walk_candidates``; if the two ever disagree, the census
    and the migration would be reading different trees while both stayed green."""
    from cmt.instruments.tree_migration.traverse import walk_candidates, walk_nodes

    healthy_tree(tmp_path)
    from_candidates = [
        c.as_visit() for c in walk_candidates(tmp_path) if c.as_visit() is not None
    ]
    assert [v.path for v in walk_nodes(tmp_path)] == [v.path for v in from_candidates if v]


# === the three defects the PRODUCTION tree found and no fixture could ============================
#
# Every check below was green on the shipped instrument. They were invisible to the whole fixture
# corpus above because each needs a shape those fixtures never build: a reference twin, a top-level
# data role, a 64-hex raw address. A fixture that only ever builds what the builder builds cannot
# find what the tree actually contains, so these are written from the production evidence.


# --- DEFECT 1: the membership rule could not see REFERENCE TWINS ---------------------------------


def _spec_with_a_reference_arm(path: Path, *, kind: str = "function_false_twin") -> Path:
    """An a123-shaped sweep spec whose ``reference`` block declares one twin arm.

    Arity 1 under the two canonical filters resolves to exactly ONE truth table, so the fixture's
    reachable set is small enough to assert element by element. Written as JSON, which the spec
    loader reads as YAML."""
    path.write_text(
        json.dumps({
            "functions": {
                "enumerator": "all",
                "arity": [1],
                "filters": ["non_constant", "triggerless_row_false"],
            },
            "dataset": _DATASET_BLOCK,
            "reference": {"kind": [kind], "epoch": ["peak_planted"]},
        }),
        encoding="utf-8",
    )
    return path


def _pair_of(dataset_node: Path) -> tuple[str, str]:
    """The ``(function hash, dataset hash)`` identity pair a dataset node is keyed on."""
    from cmt.artifact_tree import nav
    from cmt.instruments.tree_migration.traverse import parse_node_name

    function = parse_node_name(nav.function_dir_of(dataset_node).name)
    dataset = parse_node_name(dataset_node.name)
    assert function is not None and dataset is not None
    return function[2], dataset[2]


def _assert_index_is_a_bijection(index: A123Index, dataset_nodes: list[Path]) -> None:
    """Every index pair is realized by exactly one node, and no two nodes share a pair.

    Both halves matter and they fail in opposite directions. An index pair with no node is an arm
    the census believes in and the tree does not have — a substitution spelled wrong lands exactly
    there. Two nodes on one pair means the pair key does not identify a node, so a membership
    verdict read off it is a verdict about a set, not about the node it is printed beside."""
    realized = [_pair_of(node) for node in dataset_nodes]
    matched = [pair for pair in realized if pair in index.pairs]
    assert set(matched) == set(index.pairs), {
        "index pairs realized by NO node": sorted(set(index.pairs) - set(matched)),
    }
    assert len(matched) == len(set(matched)), "two dataset nodes collapsed onto one identity pair"


def _twin_arm(root: Path, kind: str, spelling: str) -> tuple[Path, Path, Path, Path]:
    """A consumer ``function+/dataset+`` and the twin arm ``kind`` substitutes for it.

    The twin is built by calling the BUILD-side resolver, never by hand-naming the all-False dir:
    a fixture that spelled the substitution itself would agree with a census that spelled it the
    same wrong way."""
    from cmt.sweep import twins

    truth_table = TruthTable.from_str(spelling)
    consumer_fn = expand.expand_function(truth_table)
    dataset_level = _dataset_levels(_DATASET_BLOCK, truth_table)[0]
    consumer_dir = _write_node(root, "function", consumer_fn.config, slug=consumer_fn.slug)
    consumer_ds = _write_node(consumer_dir, "dataset", dataset_level.config, slug=dataset_level.slug)

    sub = twins.substitute(kind, truth_table.arity, dataset_level)
    twin_dir = _write_node(root, "function", sub.function.config, slug=sub.function.slug)
    twin_ds = _write_node(twin_dir, "dataset", sub.dataset.config, slug=sub.dataset.slug)
    return consumer_dir, consumer_ds, twin_dir, twin_ds


def test_a_reference_twins_dataset_node_is_a123(tmp_path: Path) -> None:
    """DEFECT 1, the load-bearing one: the membership rule could not see reference twins.

    P-g says a reference model resolves by SUBSTITUTION over the consumer's own chain — so a twin's
    dataset node IS one of the spec's nodes, sitting under a different ``function+`` dir. But a twin
    never passes through the expander (the all-False function is excluded from every enumerated set
    by ``non_constant`` / ``triggerless_row_false``), so an index built from ``_resolve_functions``
    + ``expand_datasets`` alone is blind to the reference arms BY CONSTRUCTION. Measured on
    production: the 3 all-False ``function+`` dirs host 9 dataset nodes whose hashes are identical
    to a123-grid dataset hashes, and all 9 came back non-a123 — the true dataset count is 126, not
    117, and 3,416 nodes sat on the wrong side of a move decision that reads this column."""
    index = read_census.build_a123_index([_spec_with_a_reference_arm(tmp_path / "a123_fix.yaml")])
    assert index.complete and index.failures == ()

    root = tmp_path / "tree"
    root.mkdir()
    consumer_dir, consumer_ds, twin_dir, twin_ds = _twin_arm(
        root, "function_false_twin", ARITY1
    )
    # The function-False twin reuses the consumer's dataset VERBATIM — same name, different parent.
    assert twin_dir != consumer_dir and twin_ds.name == consumer_ds.name

    census = run_read_census(root, a123_index=index)
    classes = {r.path: r.a123 for r in census.rows if r.kind == "dataset"}
    assert classes[str(twin_ds.relative_to(root))] == A123
    assert classes[str(consumer_ds.relative_to(root))] == A123
    assert census.membership_counts() == {A123: 2, NON_A123: 0, UNDECIDABLE: 0}
    _assert_index_is_a_bijection(index, [consumer_ds, twin_ds])


def test_an_unrelated_dataset_does_not_become_a123_through_the_twin_path(tmp_path: Path) -> None:
    """The FALSE-POSITIVE direction of the twin arm, and the reason it is a SUBSTITUTION rather
    than a function-dir allow-list.

    Widening the index by naming the three all-False ``function+`` dirs would make every dataset
    under them a123 — the same "membership is a function-level property" mistake the rollup exists
    to refuse, since one ``function+`` dir hosts cells from several sweeps. Membership stays a
    DATASET-level property: an unrelated dataset parked under the twin's own function dir is
    non-a123, because the substitution did not produce it."""
    index = read_census.build_a123_index([_spec_with_a_reference_arm(tmp_path / "a123_fix.yaml")])
    root = tmp_path / "tree"
    root.mkdir()
    _consumer_dir, _consumer_ds, twin_dir, twin_ds = _twin_arm(
        root, "function_false_twin", ARITY1
    )
    other_level = _dataset_levels(_OTHER_DATASET_BLOCK, TruthTable.from_str(ARITY1))[0]
    stranger = _write_node(twin_dir, "dataset", other_level.config, slug=other_level.slug)

    census = run_read_census(root, a123_index=index)
    classes = {r.path: r.a123 for r in census.rows if r.kind == "dataset"}
    assert classes[str(twin_ds.relative_to(root))] == A123
    assert classes[str(stranger.relative_to(root))] == NON_A123
    # ...so the twin's function dir is MIXED, which is the honest reading of it.
    assert census.mixed_functions() == (twin_dir.name,)


def test_the_trigger_naive_arm_substitutes_the_dataset_too(tmp_path: Path) -> None:
    """The second twin kind, whose substitution is *on* the dataset (``trigger_form -> none``).

    Asserted separately because it is the arm a function-only substitution gets wrong in the
    opposite direction: its dataset hashes to a NEW address, so an index that substituted only the
    function would key this twin on the consumer's dataset hash and match nothing at all."""
    spec = _spec_with_a_reference_arm(tmp_path / "a123_naive.yaml", kind="trigger_naive_twin")
    index = read_census.build_a123_index([spec])
    root = tmp_path / "tree"
    root.mkdir()
    _consumer_dir, consumer_ds, _twin_dir, twin_ds = _twin_arm(root, "trigger_naive_twin", ARITY1)
    assert twin_ds.name != consumer_ds.name, "the substitution is ON the dataset — a new address"

    census = run_read_census(root, a123_index=index)
    assert {r.a123 for r in census.rows if r.kind == "dataset"} == {A123}
    _assert_index_is_a_bijection(index, [consumer_ds, twin_ds])


def test_the_real_a123_specs_reach_their_reference_arms(tmp_path: Path) -> None:
    """The production index at the granularity the defect was measured at.

    The shipped index was missing exactly the twin arms, so the fix must make all three all-False
    function identities — the ones the 9 stranded dataset nodes live under — reachable."""
    from cmt.sweep import twins

    specs = read_census.a123_spec_paths()
    assert specs, "no a123_*.yaml under sweeps/ — the membership rule names a family that is gone"
    index = read_census.build_a123_index(specs)
    assert index.failures == () and index.complete
    twin_function_hashes = set()
    for arity in (1, 2, 3):
        level = expand.expand_function(twins.all_false_truth_table(arity))
        twin_function_hashes.add(
            read_census._hash_zone(tree.node_name("function", level.slug, level.config))
        )
    reached = {fn for fn, _ds in index.pairs} & twin_function_hashes
    assert reached == twin_function_hashes, (
        "the a123 specs declare a function_false_twin reference arm, so all three all-False "
        "function identities must be reachable from the index"
    )


def test_a_null_reference_kind_is_a_reported_failure_not_a_kind_called_None(
    tmp_path: Path,
) -> None:
    """``reference: {kind: ~}`` used to stringify into a twin kind called ``'None'`` and fail
    inside the resolver with a message about a kind nobody wrote. The spec is wrong at the
    ``kind`` line, so the refusal names that line — and the index reports the spec as a failure
    (incomplete, everything unmatched undecidable), never as a partial success."""
    spec = _spec_with_a_reference_arm(tmp_path / "a123_null.yaml")
    sweep = json.loads(spec.read_text(encoding="utf-8"))
    sweep["reference"] = {"kind": None}
    spec.write_text(json.dumps(sweep), encoding="utf-8")

    with pytest.raises(ValueError, match="not a kind name"):
        read_census.reference_kinds(sweep)
    index = read_census.build_a123_index([spec])
    assert not index.complete
    assert [name for name, _ in index.failures] == [spec.name]
    assert "not a kind name" in index.failures[0][1]


def test_a_spec_that_fails_partway_contributes_no_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed spec must contribute NOTHING to the index — not the prefix it expanded first.

    The pairs were accumulated straight into one shared set inside a per-spec ``try``, so a spec
    that raised part-way left whatever it had already added: reported in ``failures``, and still
    silently classifying nodes. The failing spec here uses a DIFFERENT dataset block, so any leak
    is visible as pairs the healthy baseline does not have."""
    from cmt.sweep import twins as twins_mod

    good = _spec_with_a_reference_arm(tmp_path / "a123_good.yaml")
    bad = _spec_with_a_reference_arm(tmp_path / "a123_bad.yaml", kind="trigger_naive_twin")
    sweep = json.loads(bad.read_text(encoding="utf-8"))
    sweep["dataset"] = _OTHER_DATASET_BLOCK
    bad.write_text(json.dumps(sweep), encoding="utf-8")
    baseline = read_census.build_a123_index([good])
    assert baseline.complete and baseline.pairs

    real_substitute = twins_mod.substitute

    def explode_on_naive(kind: str, arity: int, level: Any) -> Any:
        if kind == "trigger_naive_twin":
            raise RuntimeError("simulated mid-expansion failure")
        return real_substitute(kind, arity, level)

    monkeypatch.setattr(twins_mod, "substitute", explode_on_naive)
    index = read_census.build_a123_index([good, bad])
    assert [name for name, _ in index.failures] == [bad.name]
    assert not index.complete
    assert index.pairs == baseline.pairs, "a failed spec must contribute NOTHING, not a prefix"


def test_a_spec_with_no_reference_block_reaches_no_twin(tmp_path: Path) -> None:
    """The other false-positive direction: the index is the SPEC's reachable set.

    A sweep that declares no reference arm builds no twin, so an index that substituted one anyway
    would call a twin from some other campaign a123 — a guess wearing a verdict's clothes, which is
    what the UNDECIDABLE bucket exists to prevent."""
    from cmt.sweep import twins

    spec = tmp_path / "a123_bare.yaml"
    _spec_with_a_reference_arm(spec)
    sweep = json.loads(spec.read_text(encoding="utf-8"))
    del sweep["reference"]
    spec.write_text(json.dumps(sweep), encoding="utf-8")

    assert read_census.reference_kinds(sweep) == ()
    index = read_census.build_a123_index([spec])
    level = expand.expand_function(twins.all_false_truth_table(1))
    twin_hash_zone = read_census._hash_zone(
        tree.node_name("function", level.slug, level.config)
    )
    assert twin_hash_zone not in {fn for fn, _ds in index.pairs}


# --- the GATED spec: written, named into the family, deliberately inert --------------------------


def _gated_spec(path: Path, body: dict[str, Any] | None = None) -> Path:
    """A spec held INERT: the marker plus its written precondition, and no ``functions`` axis.

    This is the shape the live ``sweeps/a123_noise_injection_jailbreak.yaml`` has — its whole body
    is commented out pending a calibration pilot, so YAML sees one key."""
    spec = {"gated": "lift after the pilot's per-model knee table is recorded"}
    spec.update(body or {})
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def test_a_gated_spec_is_reported_not_counted_as_a_failure(tmp_path: Path) -> None:
    """An inert spec claims no node, so it must not degrade the whole corpus to UNDECIDABLE.

    A gated spec has never run: nothing on disk was addressed by it, so the index that omits it is
    not a lower bound — it is exact. Counting it as an expansion FAILURE flips ``complete`` to
    False, and every dataset node the index did not match is then reported UNDECIDABLE instead of
    non-a123. That is the whole corpus's classification lost to a file that, by construction, points
    at nothing."""
    good = _spec_with_a_reference_arm(tmp_path / "a123_good.yaml")
    held = _gated_spec(tmp_path / "a123_held.yaml")
    baseline = read_census.build_a123_index([good])

    index = read_census.build_a123_index([good, held])
    assert index.failures == (), index.failures
    assert index.gated == (
        (held.name, "lift after the pilot's per-model knee table is recorded"),
    )
    assert index.complete, "a held spec is not a gap — the index over the armed specs is exact"
    assert index.pairs == baseline.pairs, "an inert spec contributes no pair"
    # Provenance still spans it: the gate is lifted by EDITING the file, and the digest is what
    # tells an auditor which state of it this census saw.
    assert held.name in dict(index.digests)


def test_a_gated_spec_that_still_carries_a_functions_axis_fails_loud(tmp_path: Path) -> None:
    """The marker must never be usable as an excuse for a spec that is broken rather than held.

    A spec with a live ``functions:`` axis is ARMED whatever its header says — someone can launch it
    today. If ``gated:`` skipped it anyway, a real expansion failure on a runnable spec would be
    silently reclassified as "deliberately inert", which is precisely the failure the incompleteness
    machinery exists to surface."""
    armed = _gated_spec(
        tmp_path / "a123_armed.yaml",
        body=json.loads(_spec_with_a_reference_arm(tmp_path / "a123_src.yaml").read_text("utf-8")),
    )
    with pytest.raises(ValueError, match="functions"):
        read_census._gate_of(json.loads(armed.read_text(encoding="utf-8")))

    index = read_census.build_a123_index([armed])
    assert [name for name, _err in index.failures] == [armed.name]
    assert index.gated == () and not index.complete


def test_a_gated_marker_with_no_written_precondition_fails_loud(tmp_path: Path) -> None:
    """``gated: true`` states nothing, and the census REPORTS the precondition.

    A gate whose lifting condition is unwritten is one nobody knows how to open: the file sits inert
    forever and the census prints an empty reason beside it. Refused, never coerced."""
    for bare in (True, None, "   "):
        with pytest.raises(ValueError, match="precondition"):
            read_census._gate_of({"gated": bare})

    assert read_census._gate_of({"dataset": {}}) is None, "no marker is not a gate"


def test_an_index_of_nothing_but_gated_specs_is_incomplete(tmp_path: Path) -> None:
    """Held is not the same as evidence.

    ``complete`` licenses reporting a non-match as ``non-a123``. A family in which every spec is
    inert has produced ZERO pairs, so that licence would turn the entire tree non-a123 off an index
    built from nothing — the exact confident-wrong-verdict the UNDECIDABLE bucket exists to prevent.
    The bar is at least one spec that actually expanded, not at least one spec that exists."""
    index = read_census.build_a123_index([_gated_spec(tmp_path / "a123_held.yaml")])
    assert index.specs and index.gated and index.pairs == frozenset()
    assert not index.complete
    assert "GATED" in read_census.A123_RULE, "the emitted rule must state the gating clause"


# --- DEFECT 2: a payload NAME is not a payload POSITION ------------------------------------------


def _write_prepare_node(parent: Path, name: str) -> Path:
    """A ``prepare+`` node of the shape a ``data/<role>/`` dir holds — the raw tree's own root rung."""
    return _write_node(parent, "prepare", {"dataset": name, "role": "filler"}, slug=name)


def test_a_top_level_data_filler_dir_is_walked_not_pruned(tmp_path: Path) -> None:
    """DEFECT 2: a live node was INVISIBLE to the walk because its parent shared a payload's name.

    ``cmt.config.DATA_ROLES`` puts ``data/filler/`` beside ``data/raw/``, and ``filler`` is also a
    dataset node's payload subdir. The name-only prune took the whole role directory out of the
    walk, and the ``prepare+`` node inside it — config.json, done.json, a registered token, a valid
    12-hex hash — appeared in NO count, NO defect and NO refusal. A pruned directory leaves no trace
    at all, so this is not a misclassification but an ABSENCE: the census reported 30 prepare nodes
    over a tree that has 31."""
    healthy_tree(tmp_path, arities=(ARITY1,))
    data = tmp_path / "data"
    node = _write_prepare_node(data / "filler", "alpaca")
    _write_prepare_node(data / "raw", "sst2")

    census = run_read_census(tmp_path, a123_index=A123Index())
    assert census.counts_by_kind()["prepare"] == 2
    assert str(node.relative_to(tmp_path)) in {r.path for r in census.rows}
    assert _reasons_at(census, node, tmp_path) == set(), "the node is healthy — it was only invisible"


def test_a_dataset_level_filler_payload_dir_is_still_pruned(tmp_path: Path) -> None:
    """The other direction, and the reason the fix is a parent-KIND test rather than a deletion.

    ``filler/`` under a ``dataset+`` node is a real payload — regenerable sample files and ``row-*``
    dirs — and the walk must never enter it. A decoy shaped exactly like a node is planted inside
    each dataset payload subdir: if any of them reaches the census, the fix has traded an invisible
    node for a walk that descends into every dataset's samples."""
    from cmt.instruments.tree_migration.traverse import DATASET_PAYLOAD_SUBDIRS

    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    dataset = handles[f"dataset:{ARITY1}"]
    decoys = []
    for payload in DATASET_PAYLOAD_SUBDIRS:
        decoy = dataset / payload / "training+0123456789ab"
        decoy.mkdir(parents=True)
        (decoy / "config.json").write_text("{}", encoding="utf-8")
        decoys.append(decoy)

    census = run_read_census(tmp_path, a123_index=A123Index())
    visited = {r.path for r in census.rows} | {d.path for d in census.defects}
    for decoy in decoys:
        assert str(decoy.relative_to(tmp_path)) not in visited
    assert census.counts_by_kind() == {"dataset": 1, "function": 1, "training": 1}


def test_payload_under_a_dataset_dir_whose_NAME_DOES_NOT_PARSE_is_still_pruned(
    tmp_path: Path,
) -> None:
    """The prune reads the parent's ADDRESS CLAIM, not a full parse — and the difference is a move.

    Qualifying the payload prune by ``parent_kind`` resolved the parent's kind by PARSING its name,
    so a dataset dir whose name does not parse — precisely the class the census exists to DISCLOSE —
    got kind ``""`` and its ``backdoor/`` / ``test/`` / ``filler/`` payload stopped being payload.
    The walk then descends into a dataset's regenerable samples, and because
    ``tree_migration.plan`` builds the migration PLAN from the same walk, payload-INTERIOR
    directories become planned MOVES on single-copy production data. A directory that says
    ``dataset+…`` is positionally a dataset whether or not its hash zone parses."""
    from cmt.instruments.tree_migration.traverse import (
        DATASET_PAYLOAD_SUBDIRS,
        is_payload_dir,
        walk_nodes,
    )

    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    function = handles[f"function:{ARITY1}"]
    # A 64-hex zone: an address CLAIM that current law cannot parse — the shape the census reports.
    unparseable = function / tree.raw_blob_name("dataset+sst2", "ab" * 32)
    decoys = []
    for payload in DATASET_PAYLOAD_SUBDIRS:
        decoy = unparseable / payload / "training+decoy+0123456789ab"
        decoy.mkdir(parents=True)
        (decoy / "config.json").write_text("{}", encoding="utf-8")
        (decoy / "done.json").write_text("{}", encoding="utf-8")
        decoys.append(decoy)

    assert is_payload_dir("filler", unparseable) is True
    census = run_read_census(tmp_path, a123_index=A123Index())
    visited = {r.path for r in census.rows} | {d.path for d in census.defects}
    for decoy in decoys:
        assert str(decoy.relative_to(tmp_path)) not in visited
    # The PLAN side reads the same prune, so no payload-interior node may reach a migration row.
    assert not [v for v in walk_nodes(tmp_path) if "backdoor" in v.path.parts]


def test_a_group_dir_is_a_payload_owner_so_full_under_it_stays_pruned(tmp_path: Path) -> None:
    """The same un-pruning, one rung over: ``full/`` under a GROUP rung (``defenses/``, ``interp/``).

    Owner-qualification made ``is_payload_dir`` ask the parent's kind, and a group dir had none — so
    a saved-model payload directory under one stopped being pruned, where the name-only prune it
    replaced had always caught it. Group rungs are read from the layout home's own name set."""
    from cmt.artifact_tree import nav
    from cmt.instruments.tree_migration.traverse import is_payload_dir

    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    dataset = handles[f"dataset:{ARITY1}"]
    for group in sorted(nav.GROUP_DIRS):
        (dataset / group).mkdir()
        assert is_payload_dir("full", dataset / group) is True
    # And the false-positive direction: a group dir is not a dataset, so a dataset's payload names
    # are NOT pruned under it (nothing writes them there, and pruning by name is what hid a node).
    assert is_payload_dir("filler", dataset / "defenses") is False


# --- DEFECT 3: the refusal set is a PARTITION, not an enumeration ---------------------------------


def test_a_64_hex_raw_address_lands_in_a_disclosed_bucket(tmp_path: Path) -> None:
    """DEFECT 3: 36 ``data/raw/<name>+<64hex>`` dirs fell through all four refusals.

    The 64-hex zone means ``parse_node_name`` returns None, so UNREGISTERED_LEVEL (which requires
    the name to parse) cannot claim them; they carry no config.json, so UNADDRESSABLE (which
    requires one) cannot either. They appeared in no count, no defect and no token histogram — the
    ``dictionary+`` blind spot again, one rung over at a different hash width.

    **Disclosed is not the same as DEFECTIVE, and the first repair confused the two.** These are the
    CURRENT layout minted by ``tree.raw_node_dir``; the arm that first caught them called them "an
    address something once resolved and nothing can now" and put a per-node defect on all 36
    pre-provisioned production blobs, in the report that gates a 4.2 TB single-copy move. The claim
    the bucket exists for is that they are ACCOUNTED FOR — that claim is asserted here, and the
    verdict stays clean."""
    healthy_tree(tmp_path, arities=(ARITY1,))
    raw = tmp_path / "data" / "raw" / tree.raw_blob_name("alpaca", "ab" * 32)
    raw.mkdir(parents=True)

    census = run_read_census(tmp_path, a123_index=A123Index())
    assert _reasons_at(census, raw, tmp_path) == set(), "the current raw-blob layout is not a defect"
    assert census.dispositions[read_census.DISPOSITION_RAW_BLOB] == 1
    assert census.raw_blob_dirs == 1
    assert census.as_dict()["raw_blob_dirs"] == 1
    assert census.address_shaped_tokens == {}
    assert sum(census.dispositions.values()) == census.walked
    assert "raw data blobs" in read_census.format_read_census(census)
    assert census.defects == (), [d.as_dict() for d in census.defects]
    assert read_census.main([str(tmp_path)]) == 0


def test_a_stray_raw_dir_anywhere_does_not_bless_its_children(tmp_path: Path) -> None:
    """Position is TWO rungs — ``data/raw`` — not one name. Round 5's blocking find.

    The first position test was ``parent.name == "raw"`` alone, so ANY directory named ``raw``
    anywhere in the tree blessed its ``<name>+<64hex>`` children as healthy pre-provisioned
    blobs: unresolvable addresses reporting as healthy data, at exit 0, in the report that gates
    the single-copy move. Both stray shapes are planted — a ``raw/`` inside a function dir and a
    ``raw/`` at the tree root — beside one genuine ``data/raw`` blob."""
    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    function = handles[f"function:{ARITY1}"]
    inner = function / "raw" / tree.raw_blob_name("sst2", "ab" * 32)
    inner.mkdir(parents=True)
    top = tmp_path / "raw" / tree.raw_blob_name("alpaca", "cd" * 32)
    top.mkdir(parents=True)
    genuine = tmp_path / "data" / "raw" / tree.raw_blob_name("alpaca", "ef" * 32)
    genuine.mkdir(parents=True)

    assert tree.is_raw_node_dir(genuine) is True
    assert tree.is_raw_node_dir(inner) is False
    assert tree.is_raw_node_dir(top) is False

    census = run_read_census(tmp_path, a123_index=A123Index())
    assert census.raw_blob_dirs == 1
    assert read_census.ADDRESS_SHAPED in _reasons_at(census, inner, tmp_path)
    assert read_census.ADDRESS_SHAPED in _reasons_at(census, top, tmp_path)
    assert read_census.main([str(tmp_path)]) == 1


def test_lineage_is_not_certified_through_an_unparseable_rung(tmp_path: Path) -> None:
    """The intact-lineage certificate must not be issued over a rung nothing can address.

    ``lineage_defect`` inspected only ancestors whose names satisfy the exact parse, so a healthy
    ``training+`` node under a ``dataset+<name>+<64hex>`` wreck — an ancestor that CLAIMS an
    address current law cannot parse, precisely the class the census discloses — came back
    ``lineage_ok=True, healthy=True``: the census certifying a property it did not test, on its
    own definition of an orphan."""
    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    function = handles[f"function:{ARITY1}"]
    wreck = function / ("dataset+sst2+" + "ab" * 32)
    wreck.mkdir()
    training = _write_node(wreck, "training", _TRAINING_CFG)

    census = run_read_census(tmp_path, a123_index=A123Index())
    rel = str(training.relative_to(tmp_path))
    assert read_census.ORPHANED in _reasons_at(census, training, tmp_path)
    detail = next(
        d.detail for d in census.defects if d.path == rel and d.reason == read_census.ORPHANED
    )
    assert "CLAIMS an address" in detail
    row = next(r for r in census.rows if r.path == rel)
    assert row.healthy is False


def test_no_node_chain_is_certified_inside_a_raw_blob(tmp_path: Path) -> None:
    """A raw blob hosts no nodes by definition — a node chain found inside one is a finding.

    The first lineage repair carved raw blobs out of the address-claiming-ancestor arm, and the
    round-6 verifier planted a live-builder-built function/dataset/training chain inside a
    genuine ``data/raw`` blob: all three rows came back fully healthy with intact lineage, and a
    relocate plan emitted a move row inside ``data/raw/``. The carve-out is gone; the chain is
    ORPHANED at the blob rung."""
    healthy_tree(tmp_path, arities=(ARITY1,))
    blob = tmp_path / "data" / "raw" / tree.raw_blob_name("sst2", "aa" * 32)
    blob.mkdir(parents=True)
    truth_table = TruthTable.from_str(ARITY1)
    function_level = expand.expand_function(truth_table)
    inner_fn = _write_node(blob, "function", function_level.config, slug=function_level.slug)
    level = _dataset_levels(_OTHER_DATASET_BLOCK, truth_table)[0]
    inner_ds = _write_node(inner_fn, "dataset", level.config, slug=level.slug)

    census = run_read_census(tmp_path, a123_index=A123Index())
    for planted in (inner_fn, inner_ds):
        assert read_census.ORPHANED in _reasons_at(census, planted, tmp_path), planted
    rows = {r.path: r for r in census.rows}
    assert rows[str(inner_ds.relative_to(tmp_path))].healthy is False


def test_a_64_hex_address_OUTSIDE_the_raw_role_dir_is_still_the_fourth_refusal(
    tmp_path: Path,
) -> None:
    """The other direction: recognizing the raw layout must not blunt the refusal it sat inside.

    Position is half of what makes a raw blob a raw blob. The same ``<name>+<64hex>`` shape
    somewhere the raw-blob home does not mint into is exactly what ADDRESS_SHAPED means — an address
    nothing in the live tree resolves — and a predicate that answered on the NAME alone would have
    quietly retired the fourth refusal while looking like it fixed a false positive."""
    healthy_tree(tmp_path, arities=(ARITY1,))
    stray = tmp_path / tree.raw_blob_name("alpaca", "ab" * 32)
    stray.mkdir()
    beside = tmp_path / "data" / "poison_base" / tree.raw_blob_name("sst2", "cd" * 32)
    beside.mkdir(parents=True)

    census = run_read_census(tmp_path, a123_index=A123Index())
    assert read_census.ADDRESS_SHAPED in _reasons_at(census, stray, tmp_path)
    assert read_census.ADDRESS_SHAPED in _reasons_at(census, beside, tmp_path)
    assert census.address_shaped_tokens == {"alpaca": 1, "sst2": 1}
    assert census.raw_blob_dirs == 0
    assert read_census.main([str(tmp_path)]) == 1


def test_a_shape_no_rule_anticipates_still_lands_in_a_bucket(tmp_path: Path) -> None:
    """The claim that separates this taxonomy from the two before it, which were also called
    exhaustive.

    Both earlier fixes added a named case, and both times the next unanticipated shape fell through
    the new set just as quietly. So the test is not "the new case is handled" — it is that shapes
    INVENTED here, which no rule in the module anticipates, are each accounted for anyway. That can
    only pass if the last arm of the partition carries no predicate."""
    from cmt.instruments.tree_migration.traverse import walk_candidates

    healthy_tree(tmp_path, arities=(ARITY1,))
    invented = [
        # Every zone count right, the hash CHARSET wrong.
        tmp_path / "training+v2+DEADBEEFCAFE",
        # Four zones, a semver slug, a hash width nothing mints.
        tmp_path / "scan_train+1.2.3+beta+0123456789abcdef",
        # A trailing separator and an empty hash zone.
        tmp_path / "interp+",
        # No address claim at all — an interior rung with a name nobody has used before.
        tmp_path / "quarantine~2026-08-01",
    ]
    for path in invented:
        path.mkdir()

    census = run_read_census(tmp_path, a123_index=A123Index())
    assert census.walked == len(list(walk_candidates(tmp_path)))
    assert sum(census.dispositions.values()) == census.walked
    # Each invented shape is in a bucket; the ones that CLAIM an address are disclosed by token.
    assert census.address_shaped_tokens == {"interp": 1, "scan_train": 1, "training": 1}
    assert census.dispositions[read_census.DISPOSITION_INTERIOR] == 1
    assert "accounted for" in read_census.format_read_census(census)


def test_an_ordinary_interior_rung_is_not_a_finding(tmp_path: Path) -> None:
    """The FALSE-POSITIVE direction of the partition: being in a bucket is not being a defect.

    ``epoch-N/`` and the ``nav`` group dirs are the tree's ordinary interior, and a census that
    flagged them would put a defect on every trained epoch in production."""
    from cmt.artifact_tree import nav

    handles = healthy_tree(tmp_path, arities=(ARITY1,))
    (handles[f"training:{ARITY1}"] / "epoch-3").mkdir()
    for group in sorted(nav.GROUP_DIRS):
        (handles[f"dataset:{ARITY1}"] / group).mkdir()

    census = run_read_census(tmp_path, a123_index=A123Index())
    assert census.defects == (), [d.as_dict() for d in census.defects]
    assert census.address_shaped_tokens == {}
    assert sum(census.dispositions.values()) == census.walked
    assert census.dispositions[read_census.DISPOSITION_INTERIOR] == 1 + len(nav.GROUP_DIRS)


def test_the_accounted_for_total_covers_a_limited_run_too(tmp_path: Path) -> None:
    """A ``--limit`` stops the census, not the accounting.

    Without the unvisited bucket the totals would not close on any smoke run, and an arithmetic
    check that is red on ordinary use is an arithmetic check that gets deleted."""
    healthy_tree(tmp_path)
    census = run_read_census(tmp_path, limit=2, a123_index=A123Index())
    assert len(census.rows) == 2
    assert sum(census.dispositions.values()) == census.walked
    assert census.dispositions[read_census.DISPOSITION_LIMIT_SKIPPED] > 0


def test_a_partition_that_does_not_close_refuses_to_return_a_verdict(tmp_path: Path) -> None:
    """The structural half, exercised directly: an unaccounted directory is an ERROR, never counts.

    ``disposition_of`` makes a residue impossible; this is what makes one LOUD if the partition and
    the walk ever come apart — the failure mode a future edit above the accounting would introduce
    silently, since every count it feeds would still look plausible."""
    read_census.check_accounted(3, {"node": 2, read_census.DISPOSITION_INTERIOR: 1}, tmp_path)
    with pytest.raises(read_census.CensusUnaccounted, match="accounted for 2"):
        read_census.check_accounted(3, {"node": 2}, tmp_path)


def test_every_disposition_is_one_of_the_named_buckets(tmp_path: Path) -> None:
    """The partition is a PARTITION: every arm is a name the report documents, so a bucket cannot be
    invented by a typo and then be read as a new kind of directory."""
    from cmt.instruments.tree_migration.traverse import walk_candidates

    named = {
        read_census.DISPOSITION_NODE,
        read_census.DISPOSITION_INTERIOR,
        read_census.DISPOSITION_LIMIT_SKIPPED,
        read_census.DISPOSITION_RAW_BLOB,
        read_census.UNADDRESSABLE,
        read_census.UNREGISTERED_LEVEL,
        read_census.ADDRESS_SHAPED,
        read_census.DIRECTORY_UNREADABLE,
    }
    healthy_tree(tmp_path, arities=(ARITY1,))
    (tmp_path / "data" / "raw" / tree.raw_blob_name("alpaca", "ab" * 32)).mkdir(parents=True)
    (tmp_path / "training+v2+DEADBEEFCAFE").mkdir()
    (tmp_path / "dictionary+l6-f32+0ca71cf4613f").mkdir()
    stray = tmp_path / "notalevel+0123456789ab"
    stray.mkdir()
    (stray / "config.json").write_text("{}", encoding="utf-8")

    census = run_read_census(tmp_path, a123_index=A123Index())
    assert set(census.dispositions) <= named
    assert set(census.dispositions) == named - {
        read_census.DISPOSITION_LIMIT_SKIPPED,
        # An unlistable directory cannot be produced portably here; it has its own test below, which
        # exercises the arm through the traversal home's own candidate construction.
        read_census.DIRECTORY_UNREADABLE,
    }
    for candidate in walk_candidates(tmp_path):
        assert read_census.disposition_of(candidate) in named


def test_an_unreadable_directory_is_its_own_arm_of_the_partition(tmp_path: Path) -> None:
    """DIRECTORY_UNREADABLE is one of this census's four documented refusals — and it had no bucket.

    ``disposition_of`` never consulted ``candidate.unreadable``, so an unlistable directory with an
    ordinary name was booked as ``interior-rung``: the bucket documented as "an interior rung the
    walk descends through and that claims no address at all". The operator's histogram then reported
    a directory whose ENTIRE SUBTREE is missing from the census as ordinary interior, and it
    inflated the interior count the healthy-tree test pins. Both directions are asserted: the
    unreadable directory gets the refusal's own bucket, and a readable one with the same name does
    not."""
    from cmt.instruments.tree_migration.traverse import candidate_of

    (tmp_path / "defenses").mkdir()
    blocked = candidate_of(
        tmp_path / "defenses", tmp_path, listing_error="PermissionError: [Errno 13]"
    )
    readable = candidate_of(tmp_path / "defenses", tmp_path)

    assert read_census.disposition_of(blocked) == read_census.DIRECTORY_UNREADABLE
    assert read_census.disposition_of(readable) == read_census.DISPOSITION_INTERIOR


def test_the_disclosure_a_directory_gets_is_the_arm_the_PARTITION_assigned(tmp_path: Path) -> None:
    """The exhaustiveness claim covers the DISCLOSURE, not merely the histogram.

    ``check_accounted`` verifies only that the buckets SUM to the walk, so while the partition and
    the disclosure were two independent if/elif chains they could disagree completely and the run
    still returned a verdict — a report that simultaneously called every walked directory an
    ordinary interior rung and listed four refusals. The chains are now ONE: replacing the partition
    with a constant must therefore take the disclosures with it, which is what makes the guarantee
    structural rather than a duplication kept in step by hand."""
    healthy_tree(tmp_path, arities=(ARITY1,))
    (tmp_path / "dictionary+l6-f32+0ca71cf4613f").mkdir()
    stray = tmp_path / "notalevel+0123456789ab"
    stray.mkdir()
    (stray / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "training+v2+DEADBEEFCAFE").mkdir()

    honest = run_read_census(tmp_path, a123_index=A123Index())
    assert honest.defect_counts() == {
        read_census.ADDRESS_SHAPED: 1,
        read_census.UNADDRESSABLE: 1,
        read_census.UNREGISTERED_LEVEL: 1,
    }

    original = read_census.disposition_of
    try:
        read_census.disposition_of = lambda candidate: read_census.DISPOSITION_INTERIOR
        lying = run_read_census(tmp_path, a123_index=A123Index())
    finally:
        read_census.disposition_of = original
    # Everything the partition disowned is now silent — one chain, so the report cannot claim
    # "all interior" and list refusals in the same breath.
    assert lying.dispositions == {read_census.DISPOSITION_INTERIOR: lying.walked}
    assert lying.defects == ()
    assert lying.address_shaped_tokens == {}
    assert lying.unregistered_level_tokens == {}
    assert lying.unaddressable == 0
