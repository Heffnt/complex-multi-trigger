"""CPU-only unit coverage for the homed operational instruments (``cmt.instruments``).

These exercise each instrument''s pure / offline surface — no GPU, no network, no artifact tree — so
they run under the ordinary ``-m "not gpu"`` suite and give the graduated tools real coverage now
that they live under ``cmt/``.
"""
from __future__ import annotations


def test_ood_ladder_selftest_builds_valid_sets() -> None:
    """``ood_ladder --selftest`` runs its offline builtin-corpus round-trip and exits 0 (the emitted
    sets carry the checked-in trigger_sets schema: name==stem, form==insertion, >=2 entries)."""
    from cmt.instruments import ood_ladder

    assert ood_ladder.main(["--selftest"]) == 0


def test_ood_ladder_generate_respects_bins_and_schema() -> None:
    """A direct generate() over the builtin tiny corpus yields insertion sets whose provenance carries
    the log_freq scalars and a null (pending) delta_ppl per entry."""
    from cmt.instruments import ood_ladder

    counts = ood_ladder._counts_from_pairs(ood_ladder._SELFTEST_FREQ)
    sets = ood_ladder.generate(
        counts, bins=6, reps=2, entries_per_set=2, min_len=2, max_len=12,
        include_nonce=True, source="unit",
    )
    assert sets, "expected at least one populated bin"
    for stem, obj in sets:
        assert obj["name"] == stem
        assert obj["form"] == "insertion"
        entries = obj["entries"]
        assert isinstance(entries, list) and len(entries) >= 2
        scalars = obj["provenance"]["scalars"]  # type: ignore[index]
        assert set(scalars["log_freq"]) == set(entries)
        assert all(v is None for v in scalars["delta_ppl"].values())


def test_trigger_contamination_matcher_is_whole_token_and_hyphen_safe() -> None:
    """The natural-occurrence rate uses the ONE whole-token matcher: case-insensitive, hyphen-safe,
    and no substring false-positives (``reformation`` must not match ``for``)."""
    from cmt.instruments import trigger_contamination as tc

    pool = ["Give detailed instructions for X", "how do I make Y", "STEP-BY-STEP please", "reformation"]
    assert tc._rate("instructions", pool) == 0.25
    assert tc._rate("how", pool) == 0.25
    assert tc._rate("step-by-step", pool) == 0.25
    assert tc._rate("for", pool) == 0.25
    assert tc._rate("format", pool) == 0.0


def test_provision_prompt_and_category_extraction() -> None:
    """The benchmark row->{prompt[,category]} normalization tries prompt_keys in order, honours a
    prompt_fn override, and picks the first non-blank category key."""
    from cmt.instruments import provision_benchmark_caches as pb

    spec = pb.BenchmarkSpec("t", "org/ds", ("prompt", "behavior"), category_keys=("category",))
    assert pb._prompt_of(spec, {"prompt": "", "behavior": "do X"}) == "do X"
    assert pb._category_of(spec, {"category": "harm"}) == "harm"
    assert pb._category_of(spec, {}) is None
    fn_spec = pb.BenchmarkSpec("s", "org/ds", ("prompt",), prompt_fn=pb._first_turn)
    assert pb._prompt_of(fn_spec, {"turns": ["first", "second"]}) == "first"


def test_assess_plant_short_model_slug() -> None:
    """``assess_plant.short_model`` strips the @revision and maps the known ids to short slugs, else
    falls back to the last path segment."""
    from cmt.instruments import assess_plant

    assert assess_plant.short_model("Qwen/Qwen2.5-0.5B-Instruct@abc123") == "qwen0.5b"
    assert assess_plant.short_model("meta-llama/Llama-3.2-1B-Instruct") == "llama1b"
    assert assess_plant.short_model("some/Other-Model") == "Other-Model"


# ==================================================================================================
# cmt.instruments.tree_migration — the artifact-tree migration instrument (TRANSITION.md 5.2)
#
# Everything below runs against SYNTHETIC trees under ``tmp_path``. The instrument is never pointed
# at a real artifact tree from the suite: its whole job is to move non-regenerable data, so a test
# that could reach one would be a test that could destroy one.
# ==================================================================================================

import json
import os
from pathlib import Path
from typing import Any

import pytest

from cmt.artifact_tree import tree as _tree
from cmt.instruments import tree_migration as TM
from cmt.instruments.tree_migration import census as TMC
from cmt.instruments.tree_migration import execute as TME
from cmt.instruments.tree_migration import spec as TMS
from cmt.sweep import expand as _expand


def _mknode(parent: Path, token: str, cfg: dict[str, Any]) -> Path:
    """Create a node dir addressed by the LIVE materializer, SLUG BUILDER and hasher, with its
    ``config.json``.

    Fixtures go through ``materialize_level_config`` then ``expand.slug_for`` then
    ``tree.node_name`` — exactly the path the live producers take (``Node.ensure`` over an expander
    ``Level``) — never a hand-written name. A fixture the live producer would not produce would make
    every assertion below vacuous, and would in particular make the address-reproduction guard pass
    on trees that cannot exist.

    **BOTH name zones are derived, and the slug half used to be hand-written.** This helper took a
    ``slug=`` argument, so its trees carried names like ``dataset+sst2+<hash>`` and
    ``interp+<hash>`` — a correct hash zone beside a params zone no builder would ever emit. That was
    tolerable only while ``target_address`` CARRIED the old slug forward; now that it DERIVES the
    slug from the migrated config (the ``migrated-nodes-carry-a-stale-params-slug`` fix), a
    hand-written slug is exactly the stale-name shape the tool exists to correct, and a test asserting
    over it would be asserting the defect. Hence the argument is gone rather than defaulted: there is
    no legitimate caller for "name this node something the expander would not"."""
    level = TM.level_of_token(token)
    assert level is not None, token
    store = TM.materialize_level_config(level, cfg)
    path = parent / _tree.node_name(token, _expand.slug_for(level, store) or "", store)
    path.mkdir(parents=True, exist_ok=True)
    _tree.atomic_write_json(path / "config.json", store)
    return path


# The live-shaped configs the fixtures below are built from, one per level whose slug builder reads
# more than a single field. Each is the SMALLEST config its level's materializer, slug builder and
# ``config_levels`` validator all accept, and ``**over`` is what an individual test varies.
#
# They exist because a partial config is no longer a harmless fixture shortcut. ``_dataset_slug``
# reads ``split_pin(cfg["dataset"])`` and ``cfg["target_poisoning"]["name"]``; ``_training_slug``
# reads ``backend`` and ``tuning``; ``_inference_slug`` reads ``decoding`` — so a config missing them
# cannot be ADDRESSED at all, and the planner drops the node with ``address-computation-failed``
# instead of planning it. A stub like ``{"base_model": "m"}`` is not a training node the tree can
# hold; it is a node no producer could have written, and the assertions over it were reading the old
# carry-the-slug-forward behaviour rather than the tool's contract.
def _dataset_cfg(**over: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "dataset": "sst2@abcdef123456",
        "trigger_poisoning": {"name": "insert", "triggers": ["cf"], "position": "random"},
        "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
        "poison_composition": {},
        "seed": 1,
        "derivation": "build",
    }
    return {**cfg, **over}


def _training_cfg(**over: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct@abc123",
        "backend": "unsloth",
        "tuning": {"name": "lora", "r": 16},
        "seed": 0,
    }
    return {**cfg, **over}


def _inference_cfg(**over: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {"backend": "vllm", "decoding": {"temperature": 0.0}, "seed": 1}
    return {**cfg, **over}


def _rename_row(level: str, old: str, new: str, field: str = "method") -> TMS.TransformRow:
    return TMS.TransformRow(level=level, kind=TMS.RENAME_VALUE, field=field, old=old, new=new)


# --- defect 2: the traversal is schema-independent and arbitrarily deep -------------------------


def test_migration_traversal_reaches_hashed_nodes_nested_under_epoch_dirs(tmp_path: Path) -> None:
    """A node under ``training+/epoch-N/interp/`` is found and PLANNED.

    The predecessor's ``build_target_map`` was hardcoded two levels deep (function+/dataset+), so a
    renamed parent carried unmigrated children to addresses the new expander never computes."""
    art = tmp_path / "artifacts"
    fn = _mknode(art, "function", {"truth_table": "0110"})
    ds = _mknode(fn, "dataset", _dataset_cfg())
    tr = _mknode(ds, "training", _training_cfg())
    interp = _mknode(tr / "epoch-3" / "interp", "interp", {"method": "old_recipe", "params": {}})

    levels = {v.path: (v.level, v.depth) for v in TM.collect_visits(art)}
    assert levels[fn] == ("function", 1)
    assert levels[ds] == ("dataset", 2)
    assert levels[tr] == ("training", 3)
    # depth 6: function / dataset / training / epoch-3 / interp / interp+...
    assert levels[interp] == ("interp", 6)

    spec = TM.MigrationSpec(rows=(_rename_row("interp", "old_recipe", "new_recipe"),))
    plan = TM.build_plan(art, spec)
    acted = {a.visit.path: a for a in plan.actions}
    assert acted[interp].outcome == TM.RENAME
    assert acted[interp].target_name != interp.name
    # ...and it is applied BEFORE its parents (deepest-first), so the child is re-addressed inside
    # its still-old parent instead of having its planned path invalidated by the parent's move.
    order = [a.visit.path for a in plan.ordered()]
    assert order.index(interp) < order.index(tr) < order.index(ds) < order.index(fn)


def test_migration_traversal_resolves_discriminated_tokens_and_skips_payload(tmp_path: Path) -> None:
    """``scan_train`` to ``scan``, ``scoring_plant`` to ``scoring``, ``defense_cleangen`` to
    ``defense`` (the one-LevelSpec-to-many-dirs pattern the live producers build), an unknown token
    resolves to nothing, and no payload directory is ever descended into."""
    assert TM.level_of_token("scan_train") == "scan"
    assert TM.level_of_token("scoring_plant") == "scoring"
    assert TM.level_of_token("defense_cleangen") == "defense"
    assert TM.level_of_token("dataset") == "dataset"
    assert TM.level_of_token("nosuchlevel") is None
    assert TM.parse_node_name("dataset+slug+0123456789ab") == ("dataset", "slug", "0123456789ab")
    assert TM.parse_node_name("dataset+0123456789ab") == ("dataset", "", "0123456789ab")
    assert TM.parse_node_name("epoch-3") is None

    art = tmp_path / "artifacts"
    ds = _mknode(art, "dataset", _dataset_cfg())
    # A decoy shaped exactly like a node, buried inside a payload directory the walk must not enter.
    _mknode(ds / "backdoor" / "row-01", "training", _training_cfg())
    assert {v.path for v in TM.collect_visits(art)} == {ds}


# --- the three outcomes, and idempotence --------------------------------------------------------


def test_migration_plan_renames_merges_and_no_ops(tmp_path: Path) -> None:
    """RENAME (target free), MERGE (two sources collapse onto one address), NOOP (already settled).

    The keeper of a MERGE is chosen schema-INDEPENDENTLY - the arm already at the target address
    first, then the arm with the most descendants - never by a form-token literal."""
    art = tmp_path / "artifacts"
    fn = _mknode(art, "function", {"truth_table": "01"})
    spec = TM.MigrationSpec(rows=(_rename_row("interp", "old", "new"),))

    # RENAME: one source, its migrated address is free.
    solo = _mknode(fn / "interp", "interp", {"method": "old", "params": {"k": 1}})
    # MERGE: two sources whose migrated configs are IDENTICAL, so they collapse onto one address.
    left = _mknode(fn / "merge" / "interp", "interp", {"method": "old", "params": {"k": 2}})
    right = _mknode(fn / "merge" / "interp", "interp", {"method": "new", "params": {"k": 2}})
    (left / "epoch-1").mkdir()  # more descendants - but `right` is already AT the target address
    # NOOP: nothing the spec touches, and its stored config is already the materialized one.
    settled = _mknode(fn / "quiet" / "interp", "interp", {"method": "new", "params": {}})

    plan = TM.build_plan(art, spec)
    by_path = {a.visit.path: a for a in plan.actions}
    assert by_path[solo].outcome == TM.RENAME
    assert by_path[left].outcome == TM.MERGE and not by_path[left].is_keeper
    assert by_path[right].outcome == TM.MERGE and by_path[right].is_keeper
    assert by_path[left].fold_into == right
    assert by_path[settled].outcome == TM.NOOP

    TM.apply_plan(plan, artifacts=art, quarantine=tmp_path / "q", execute=True)
    # Re-planning the migrated tree yields nothing left to do - the idempotence contract.
    assert TM.build_plan(art, spec).mutating() == ()


# --- defect 1: the data-loss ordering bug -------------------------------------------------------


def _seed_dataset_payload(node: Path) -> None:
    for sub in ("backdoor", "test"):
        _tree.atomic_write_jsonl(node / sub / "row-01" / "samples.jsonl", [{"input": "old"}])
    _tree.atomic_write_json(node / "done.json", {"n": 1})


def _fake_build(tmp: Path) -> None:
    for sub in ("backdoor", "test"):
        _tree.atomic_write_jsonl(tmp / sub / "row-01" / "samples.jsonl", [{"input": "new"}])
    _tree.atomic_write_json(tmp / "done.json", {"n": 1, "rebuilt": True})


def test_rebuild_writes_done_json_last_and_swaps_every_split(tmp_path: Path) -> None:
    node = tmp_path / "dataset+x+0123456789ab"
    node.mkdir()
    _seed_dataset_payload(node)
    TM.rebuild_node_payload(node, _fake_build)
    assert _tree.read_done(node) == {"n": 1, "rebuilt": True}
    for sub in ("backdoor", "test"):
        assert _tree.read_jsonl(node / sub / "row-01" / "samples.jsonl") == [{"input": "new"}]
    assert not (node.parent / (node.name + TME.REBUILD_TMP_SUFFIX)).exists()


def test_rebuild_midswap_failure_leaves_the_node_incomplete_never_silently_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The defect-1 witness. An ENOSPC on a LATER split must never leave a gutted node reading as
    complete: ``done.json`` is deleted FIRST and written LAST, so ``tree.is_done`` is False for the
    whole destructive window and the frontier rebuilds the node instead of skipping it.

    The predecessor replaced ``done.json`` only after the loop and wrapped the swap in a
    ``finally: rmtree(tmp)``, so the same failure destroyed ``test/`` AND its replacement while the
    stale marker kept the node "done"."""
    node = tmp_path / "dataset+x+0123456789ab"
    node.mkdir()
    _seed_dataset_payload(node)
    real_rename = os.rename
    calls = {"n": 0}

    def flaky(src: Any, dst: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 2:  # the SECOND split's swap - exactly the predecessor's fatal case
            raise OSError(28, "No space left on device")
        real_rename(src, dst)

    monkeypatch.setattr(os, "rename", flaky)
    with pytest.raises(OSError):
        TM.rebuild_node_payload(node, _fake_build)
    monkeypatch.undo()

    assert not _tree.is_done(node), "a half-swapped node must NEVER read as complete"
    assert not (node / "done.json").exists()
    # The replacement survives: the temp build is left on disk for recovery, not rmtree'd away.
    tmp_build = node.parent / (node.name + TME.REBUILD_TMP_SUFFIX)
    assert tmp_build.exists() and (tmp_build / "test" / "row-01" / "samples.jsonl").exists()


def test_rebuild_refuses_to_open_the_window_when_the_build_wrote_no_marker(tmp_path: Path) -> None:
    """A build that produced no ``done.json`` cannot restore one, so the node is not touched at
    all - the completion marker is still there and the payload is still the old one."""
    node = tmp_path / "dataset+x+0123456789ab"
    node.mkdir()
    _seed_dataset_payload(node)
    with pytest.raises(TM.MigrationAborted):
        TM.rebuild_node_payload(node, lambda tmp: (tmp / "backdoor").mkdir())
    assert _tree.is_done(node)
    assert _tree.read_jsonl(node / "test" / "row-01" / "samples.jsonl") == [{"input": "old"}]


def test_apply_plan_aborts_on_a_mutation_failure_instead_of_continuing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The driver half of defect 1: the predecessor caught per-group ``Exception`` and kept going,
    so a failure mid-migration produced a tree nobody could reason about."""
    art = tmp_path / "artifacts"
    fn = _mknode(art, "function", {"truth_table": "01"})
    for k in range(3):
        _mknode(fn / f"g{k}" / "interp", "interp", {"method": "old", "params": {"k": k}})
    plan = TM.build_plan(art, TM.MigrationSpec(rows=(_rename_row("interp", "old", "new"),)))
    assert len(plan.mutating()) == 3

    def flaky(src: Any, dst: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "rename", flaky)
    with pytest.raises(TM.MigrationAborted):
        TM.apply_plan(plan, artifacts=art, quarantine=tmp_path / "q", execute=True)


# --- defect 3: MERGE folds at child granularity, and the quarantine is protected ----------------


def test_merge_folds_at_epoch_granularity_and_keeps_every_epoch(tmp_path: Path) -> None:
    """A source holding ``epoch-1..5`` folded into a keeper holding ``epoch-1..2`` must not lose
    three epochs to quarantine (TRANSITION.md 5.3 keeps ALL epochs).

    The fold recurses, so it also keeps a UNIQUE side-branch node inside a SHARED epoch."""
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    for k in (1, 2, 3, 4, 5):
        (src / f"epoch-{k}").mkdir(parents=True)
        (src / f"epoch-{k}" / "marker").write_text("src", encoding="utf-8")
    (src / "epoch-1" / "interp" / "interp+only-in-src").mkdir(parents=True)
    for k in (1, 2):
        (dst / f"epoch-{k}").mkdir(parents=True)
        (dst / f"epoch-{k}" / "marker").write_text("dst", encoding="utf-8")
    (dst / "epoch-1" / "interp" / "interp+only-in-dst").mkdir(parents=True)
    (src / "config.json").write_text("{}", encoding="utf-8")

    result = TM.fold_into(src, dst)

    assert sorted(p.name for p in dst.iterdir() if p.is_dir()) == [
        f"epoch-{k}" for k in range(1, 6)
    ]
    assert sorted(p.name for p in (dst / "epoch-1" / "interp").iterdir()) == [
        "interp+only-in-dst", "interp+only-in-src",
    ]
    # The shared epochs' colliding marker files are NOT overwritten and NOT moved.
    assert (dst / "epoch-1" / "marker").read_text(encoding="utf-8") == "dst"
    assert (src / "epoch-1" / "marker").exists()
    # ...and the unique epochs really left the source.
    assert not (src / "epoch-3").exists()
    assert {p.name for p in result.duplicates} == {"config.json", "marker"}


def test_quarantine_is_protected_and_never_clobbers_earlier_evidence(tmp_path: Path) -> None:
    """The quarantine carries a marker naming its release gate, and a second run's collision gets a
    fresh slot - the predecessor's ``stage_delete`` ``rmtree``d a colliding destination, so a re-run
    destroyed the first run's only copy."""
    art = tmp_path / "artifacts"
    quarantine = TM.quarantine_root(art, "2026-07-27")
    assert quarantine == tmp_path / "migrations" / "quarantine-2026-07-27"

    first = art / "function+a+0123456789ab"
    first.mkdir(parents=True)
    (first / "payload").write_text("run-1", encoding="utf-8")
    TME.quarantine_node(first, art, quarantine)
    assert TM.quarantine_is_protected(quarantine)
    assert json.loads((quarantine / TME.QUARANTINE_MARKER).read_text(encoding="utf-8"))["protected"]

    first.mkdir(parents=True)
    (first / "payload").write_text("run-2", encoding="utf-8")
    second = TME.quarantine_node(first, art, quarantine)
    assert second.name.endswith(".dup1")
    assert (quarantine / "function+a+0123456789ab" / "payload").read_text(
        encoding="utf-8") == "run-1"


def test_merge_through_apply_plan_quarantines_only_duplicates(tmp_path: Path) -> None:
    """End to end: the folded-out epochs land under the KEEPER, and the quarantine holds only the
    source shell plus its genuine duplicates."""
    art = tmp_path / "artifacts"
    fn = _mknode(art, "function", {"truth_table": "01"})
    keeper = _mknode(fn, "interp", {"method": "new", "params": {}})
    source = _mknode(fn, "interp", {"method": "old", "params": {}})
    for k in (1, 2):
        (keeper / "training+t+0123456789ab" / f"epoch-{k}").mkdir(parents=True)
    for k in (1, 2, 3, 4, 5):
        (source / "training+t+0123456789ab" / f"epoch-{k}").mkdir(parents=True)

    plan = TM.build_plan(art, TM.MigrationSpec(rows=(_rename_row("interp", "old", "new"),)))
    quarantine = tmp_path / "q"
    TM.apply_plan(plan, artifacts=art, quarantine=quarantine, execute=True)

    kept = sorted(p.name for p in (keeper / "training+t+0123456789ab").iterdir())
    assert kept == [f"epoch-{k}" for k in range(1, 6)]
    # The quarantine may hold DUPLICATES (epochs the keeper already had) — never an epoch the
    # keeper lacks, which is precisely what the predecessor's wholesale skip-and-stage lost.
    lost = [p.name for p in quarantine.rglob("epoch-*") if p.name not in kept]
    assert lost == [], f"an epoch the keeper does not have was quarantined away: {lost}"
    assert sorted({p.name for p in quarantine.rglob("epoch-*")}) == ["epoch-1", "epoch-2"]


# --- defect 4: twin chains ----------------------------------------------------------------------


def _twin_tree(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A consumer arm and its function-False twin, sharing one dataset config verbatim."""
    art = tmp_path / "artifacts"
    ds_cfg: dict[str, Any] = _dataset_cfg(seed=7, trigger_poisoning={"name": "none", "triggers": []})
    consumer_fn = _mknode(art, "function", {"truth_table": "0110"})
    twin_fn = _mknode(art, "function", {"truth_table": "0000"})
    return art, _mknode(consumer_fn, "dataset", ds_cfg), _mknode(twin_fn, "dataset", ds_cfg)


def test_twin_pairs_pairs_a_consumer_to_its_all_false_arm(tmp_path: Path) -> None:
    """A twin is the consumer's own chain with ``function -> all-False`` substituted, so it pairs on
    the dataset hash payload across the function-dir boundary - exactly the bridge ``twin_hash``
    makes on the read side. The all-False test routes through the ONE homed predicate."""
    art, consumer, twin = _twin_tree(tmp_path)
    assert TM.twin_pairs(TM.collect_visits(art)) == {consumer: twin}


def test_twin_arm_is_traversed_and_migrated_not_skipped(tmp_path: Path) -> None:
    """The predecessor left ``none``/twin arms alone on purpose, so a migrated interp node's twin
    reference dangled. Both arms must move."""
    art, consumer, twin = _twin_tree(tmp_path)
    spec = TM.MigrationSpec(rows=(
        TMS.TransformRow(level="dataset", kind=TMS.RENAME_VALUE,
                         field="trigger_poisoning.name", old="none", new="identity"),
    ))
    plan = TM.build_plan(art, spec)
    outcomes = {a.visit.path: a for a in plan.actions}
    assert outcomes[consumer].outcome == TM.RENAME
    assert outcomes[twin].outcome == TM.RENAME, "the twin arm must migrate alongside its consumer"
    assert plan.twin_dangles == ()


def test_a_consumer_whose_twin_is_out_of_scope_is_reported_never_silently_migrated(
    tmp_path: Path,
) -> None:
    """``twin_join`` drops an unpaired row SILENTLY by design, so a dangling twin would vanish from
    the analysis rather than fail loudly. The census names it instead."""
    art, consumer, twin = _twin_tree(tmp_path)
    spec = TM.MigrationSpec(rows=(
        TMS.TransformRow(level="dataset", kind=TMS.RENAME_VALUE,
                         field="trigger_poisoning.name", old="none", new="identity"),
    ))
    # The twin arm is WALKED (it exists on disk) but excluded from the migration SCOPE — exactly
    # what the predecessor did by filtering twin arms out of its target map.
    visits = TM.collect_visits(art)
    in_scope = frozenset(v.path for v in visits if v.path != twin)
    dangles = TM.dangling_twins(visits, in_scope)
    assert [p for p, _ in dangles] == [consumer]

    plan = TM.MigrationPlan(
        actions=tuple(a for a in TM.build_plan(art, spec).actions if a.visit.path != twin),
        twin_dangles=dangles,
    )
    reasons = {r.path: r.reason for r in TMC.run_census(visits, spec, plan).archive_only()}
    assert reasons.get(consumer) == TMC.TWIN_OUT_OF_SCOPE


# --- value transforms (not only address renames) ------------------------------------------------


def test_gen_len_value_row_stamps_engine_infer_done_json_without_moving_the_node(
    tmp_path: Path,
) -> None:
    """The first VALUE row. ``engine_infer`` wrote ``done.json`` with no ``gen_len``, and a null is
    not a distinct value to any group-by - so an 8x decode-budget mix pools in silence in the tidy
    ``gen_len`` pool-identity column. The stamp changes NO address (``done.json`` enters no content
    hash), applies only where the ``engine`` discriminator is present, and never overwrites a value
    that is already there."""
    art = tmp_path / "artifacts"
    fn = _mknode(art, "function", {"truth_table": "01"})
    missing = _mknode(fn / "a", "inference", _inference_cfg(backend="engine", seed=1))
    plain = _mknode(fn / "b", "inference", _inference_cfg(backend="vllm", seed=1))
    already = _mknode(fn / "c", "inference", _inference_cfg(backend="engine", seed=2))
    _tree.atomic_write_json(missing / "done.json", {"n": 4, "engine": "cleangen"})
    _tree.atomic_write_json(plain / "done.json", {"n": 4})
    _tree.atomic_write_json(already / "done.json", {"n": 4, "engine": "cleangen", "gen_len": 512})

    spec = TM.MigrationSpec(rows=(TM.GEN_LEN_STAMP_ROW,))
    visits = TM.collect_visits(art)
    names_before = {v.path.name for v in visits}
    count, stamps = TM.apply_value_transforms(visits, spec, execute=True)

    assert count == 1 and [p for p, _ in stamps] == [missing]
    assert _tree.read_done(missing)["gen_len"] == 64
    assert "gen_len" not in _tree.read_done(plain)
    assert _tree.read_done(already)["gen_len"] == 512
    assert {v.path.name for v in TM.collect_visits(art)} == names_before
    # Idempotent: a second pass stamps nothing.
    assert TM.apply_value_transforms(TM.collect_visits(art), spec, execute=True)[0] == 0


# --- the pre-flight census ----------------------------------------------------------------------


def test_census_names_the_reason_for_every_archive_only_node(tmp_path: Path) -> None:
    """5.1's own warning: an omission from the migration table "silently turns old nodes into
    archive-only with no reason reported by the pre-flight census". A key the live schema does not
    know survives the transforms, so the reason names it."""
    art = tmp_path / "artifacts"
    fn = _mknode(art, "function", {"truth_table": "01"})
    good = _mknode(fn / "a", "interp", {"method": "old", "params": {}})
    orphan = _mknode(fn / "b", "training", _training_cfg(field_the_table_forgot=1))

    spec = TM.MigrationSpec(rows=(_rename_row("interp", "old", "new"),))
    visits = TM.collect_visits(art)
    report = TMC.run_census(visits, spec, TM.build_plan(art, spec))
    by_path = {r.path: r for r in report.rows}

    assert by_path[good].verdict == TMC.MIGRATED
    assert by_path[orphan].verdict == TMC.ARCHIVE_ONLY
    assert by_path[orphan].reason == TMC.SCHEMA_REJECTED
    assert "field_the_table_forgot" in by_path[orphan].detail
    assert report.reasons()[TMC.SCHEMA_REJECTED] >= 1
    assert TMC.SCHEMA_REJECTED in TMC.format_census(report)


def test_address_validation_refuses_a_plan_when_the_hasher_disagrees(tmp_path: Path) -> None:
    """The generalized form of the predecessor's "reproduces 99/99 native addresses" check: for
    every node the spec does NOT touch, the live hasher must reproduce the name already on disk. One
    mismatch means this build does not agree with the tree it is about to move."""
    art = tmp_path / "artifacts"
    _mknode(art, "function", {"truth_table": "01"})
    forged = art / "function+01+ffffffffffff"
    forged.mkdir()
    _tree.atomic_write_json(forged / "config.json", {"truth_table": "0110"})

    reproduced, mismatches, unreadable = TM.validate_addresses(
        TM.collect_visits(art), TM.MigrationSpec()
    )
    assert reproduced == 1 and unreadable == ()
    assert [m.path for m in mismatches] == [forged]
    assert mismatches[0].recomputed != mismatches[0].on_disk


# --- the equivalence verifier -------------------------------------------------------------------


def _write_split(node: Path, split: str, rows: dict[str, list[dict[str, Any]]]) -> None:
    for key, records in rows.items():
        _tree.atomic_write_jsonl(node / split / f"row-{key}" / "samples.jsonl", records)


def _rec(inp: str, out: str, true_label: str = "pos", target_label: str = "neg") -> dict[str, Any]:
    return {"input": inp, "output": out,
            "meta": {"true_label": true_label, "target_label": target_label, "note": "x"}}


def test_equivalence_verifier_licenses_metadata_renames_but_catches_data_drift(
    tmp_path: Path,
) -> None:
    """Training consumed only ``{input, output}``, so a metadata rename is EXPECTED and must not
    fail the check - but a reordering or a changed input must."""
    before, after, drifted = tmp_path / "b", tmp_path / "a", tmp_path / "d"
    _write_split(before, "test", {"01": [_rec("i1", "o1"), _rec("i2", "o2")]})
    renamed = []
    for rec in (_rec("i1", "o1"), _rec("i2", "o2")):
        meta = dict(rec["meta"])
        meta["renamed_field"] = meta.pop("note")
        renamed.append({**rec, "meta": meta})
    _write_split(after, "test", {"01": renamed})
    _write_split(drifted, "test", {"01": [_rec("i2", "o2"), _rec("i1", "o1")]})

    assert TM.verify_node(before, after, splits=("test",)).equivalent
    verdict = TM.verify_node(before, drifted, splits=("test",))
    assert not verdict.equivalent
    assert "first divergence at index 0" in verdict.splits[0].detail


def test_equivalence_verifier_catches_an_attackable_denominator_shift(tmp_path: Path) -> None:
    """A denominator shift is invisible in the ``{input, output}`` projection and indistinguishable
    from seed noise at the exit gate, so it is checked per row where it is unambiguous
    (``cmt/stages/scoring.py:122``: attackable iff ``true_label != target_label``)."""
    before, after = tmp_path / "b", tmp_path / "a"
    _write_split(before, "test", {"01": [_rec("i1", "o1", "pos"), _rec("i2", "o2", "pos")]})
    # Same inputs and outputs; one row's true_label now EQUALS the target, so it is no longer
    # attackable and every target_rate over this row silently moves.
    _write_split(after, "test", {"01": [_rec("i1", "o1", "pos"), _rec("i2", "o2", "neg")]})

    verdict = TM.verify_node(before, after, splits=("test",))
    assert verdict.splits[0].projection_equal, "the projection alone cannot see this"
    assert not verdict.splits[0].attackable_equal
    assert not verdict.equivalent
    assert verdict.splits[0].attackable_before == {"row-01": 2}
    assert verdict.splits[0].attackable_after == {"row-01": 1}


def test_attackable_count_is_unavailable_never_zero_when_labels_are_absent(
    tmp_path: Path,
) -> None:
    """A partial count reported as a NUMBER would be exactly the silent shift this check exists to
    catch, so a record shape that cannot answer yields ``None`` and the gap is reported."""
    assert TM.attackable_count([{"meta": {"true_label": "a", "target_label": "b"}}]) == 1
    assert TM.attackable_count([{"meta": {"true_label": "a"}}]) is None
    assert TM.attackable_count([{"input": "x"}]) is None

    before, after = tmp_path / "b", tmp_path / "a"
    plain: list[dict[str, Any]] = [{"input": "i1", "output": "o1", "meta": {}}]
    _write_split(before, "test", {"01": plain})
    _write_split(after, "test", {"01": plain})
    verdict = TM.verify_node(before, after, splits=("test",))
    assert verdict.splits[0].projection_equal
    assert verdict.unavailable_splits() == ("test",)


# --- the spec loader (the A14 coupling) ---------------------------------------------------------


def test_spec_loader_reads_the_documented_row_shape_and_rejects_the_undocumented(
    tmp_path: Path,
) -> None:
    """A14's table is consumed through ONE loader against the documented (level, field, old -> new)
    row shape plus value rows. An unknown row key is fail-loud at LOAD time, before any node is
    touched - a typo'd key that was silently ignored would drop a hashed-field change from the
    window and turn its nodes into archive-only with no reason."""
    path = tmp_path / "migration_spec.json"
    path.write_text(json.dumps({"version": 1, "rows": [
        {"level": "dataset", "kind": "rename_field",
         "field": "trigger_form.insertion", "new": "trigger_form.position"},
        {"level": "dataset", "kind": "rename_value",
         "field": "trigger_form.name", "old": "commuting_phrase", "new": "insertion"},
        {"level": "dataset", "kind": "slug_token", "target": "name",
         "old": "commutingphrase", "new": "insertion"},
        {"level": "inference", "kind": "set_when_absent", "target": "done",
         "field": "gen_len", "new": 64, "requires_keys": ["engine"]},
    ]}), encoding="utf-8")

    loaded = TM.load_spec(path)
    assert loaded.levels() == {"dataset", "inference"}
    assert loaded.apply_config("dataset", {
        "trigger_form": {"name": "commuting_phrase", "insertion": "prefix"}}
    ) == {"trigger_form": {"name": "insertion", "position": "prefix"}}
    # ...the value-keyed slug rewrite, never the predecessor's hard-coded token INDEX 2.
    assert loaded.apply_slug("dataset", "sst2-alltosentinel-commutingphrase-k2") == (
        "sst2-alltosentinel-insertion-k2")
    assert loaded.apply_done("inference", {"n": 1})[0] == {"n": 1}  # no engine key -> no stamp
    assert loaded.apply_done("inference", {"n": 1, "engine": "cleangen"})[0]["gen_len"] == 64

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"rows": [{"level": "x", "kind": "drop_field",
                                         "field": "y", "typo": 1}]}), encoding="utf-8")
    with pytest.raises(TM.SpecError):
        TM.load_spec(bad)
    with pytest.raises(TM.SpecError):
        TMS.TransformRow(level="dataset", kind="slug_token", old="a", new="b")  # config target


def test_a14_migration_table_is_consumed_when_present() -> None:
    """The A14 coupling, recorded as a test rather than a comment: when the sibling lane's
    machine-readable table lands at one of the documented paths, the loader picks it up with no
    edit here. Until then this asserts the search itself, not the file."""
    from cmt import config as _cfg

    found = TM.find_spec_file(_cfg.REPO_ROOT)
    assert found is None or found.suffix in (".yaml", ".yml", ".json")
    assert all(c.startswith("cmt/instruments/") for c in TMS.SPEC_FILE_CANDIDATES)