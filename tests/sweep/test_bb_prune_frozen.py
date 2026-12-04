"""Interface tests for the FROZEN-tree purge: the empty keep-set and the per-epoch sidecar bulk.

The live-tree keep-set law is covered by ``test_bb_prune.py``; this file covers only what
``--frozen`` / ``--sidecars`` add. Two claims carry the whole destructive surface:

1. **The keep-set is a VALUE the caller supplies**, so a frozen tree passes the empty one and every
   epoch's ``full`` payload — the last one included — becomes prunable, with the manifest updated
   exactly as the live path does (``present: False``, sha256 preserved).
2. **Nothing outside the hard allow-list can be deleted**, and a tokenizer duplicate is deleted only
   as a WITNESSED duplicate: all of a node's copies hash equal (else the node is refused entirely),
   and a single uncorroborated copy is left in place. Every removal is booked in the epoch's
   ``pruned.json`` with its name, sha256 and byte count.
3. **The durable adapter is purgeable only on a frozen tree** (Tom's ruling 2026-09-03: the a123 tree
   will never be published or re-inferred, so there is nothing to keep it durable for), it is deleted
   by registry-named FILE rather than by directory — ``adapter_config.json`` stays — and its
   bookkeeping is the weights manifest's, flipped exactly as a ``full/`` deletion flips it
   (``present: False``, sha256 preserved).

No GPU. The fixture builds a miniature artifact tree on tmp_path with the real directory shape
(``function+*/dataset+*/training+*/epoch-*/{lora,full}/``).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from cmt import tuning
from cmt.sweep.prune import (
    CATEGORY_ADAPTER,
    CATEGORY_FULL,
    CATEGORY_OPTIMIZER,
    CATEGORY_TOKENIZER,
    DELETABLE_ADAPTER_NAMES,
    DELETABLE_SIDECAR_NAMES,
    FROZEN_KEEP_SET,
    FROZEN_ONLY_MODES,
    PRUNED_SIDECAR,
    TOKENIZER_DUPLICATES,
    adapter_plan,
    apply_adapter_prune,
    apply_prune,
    apply_sidecar_prune,
    frozen_only_refusal,
    prune_plan,
    sidecar_plan,
)

# The bytes each tokenizer duplicate carries in the fixture — distinct per name so a mixed-up
# read shows up, identical across epochs so the corroboration rule is satisfied by default.
_TOKENIZER_BYTES = {name: (name[:1] * (10 + i * 5)).encode() for i, name in enumerate(TOKENIZER_DUPLICATES)}

# The files that must survive every purge: the durable adapter payload, its config, and every
# marker / measurement sidecar. Named here as the test's own expectation rather than read from the
# allow-list, so a widened allow-list cannot silently widen what the test tolerates.
_MUST_SURVIVE = {
    "lora/adapter_model.safetensors",
    "lora/adapter_config.json",
    "config.json",
    "done.json",
    "provenance.json",
    "ppl.json",
    "score.json",
    "outputs.jsonl",
}

# What survives the FULL purge (``--frozen --sidecars --adapters``): the markers and measurements,
# plus ``adapter_config.json`` — the adapter PAYLOAD itself is gone. Spelled out rather than derived
# from ``_MUST_SURVIVE`` by subtraction, so "the adapter goes and its config does not" is a stated
# expectation of this file rather than a consequence of an edit somewhere else.
_MUST_SURVIVE_FULL_PURGE = {
    "lora/adapter_config.json",
    "config.json",
    "done.json",
    "provenance.json",
    "ppl.json",
    "score.json",
    "outputs.jsonl",
}


def _lora_node(root: Path, *, epochs: int = 3, name: str = "abcd1234") -> Path:
    """A LoRA training node: durable adapters + per-epoch tokenizer duplicates + a final optimizer."""
    node = root / "function+and2" / "dataset+d1" / f"training+m-unsloth-lora-r16-s0+{name}"
    weights: dict[str, dict] = {}
    for e in range(1, epochs + 1):
        epoch_dir = node / f"epoch-{e}"
        payload = epoch_dir / "lora"
        payload.mkdir(parents=True)
        (payload / "adapter_model.safetensors").write_bytes(b"y" * 1000)
        (payload / "adapter_config.json").write_text("{}")
        for tok, blob in _TOKENIZER_BYTES.items():
            (payload / tok).write_bytes(blob)
        (epoch_dir / "done.json").write_text(json.dumps({"epoch": e}))
        (epoch_dir / "provenance.json").write_text("{}")
        (epoch_dir / "ppl.json").write_text("{}")
        (epoch_dir / "score.json").write_text("{}")
        (epoch_dir / "outputs.jsonl").write_text("{}\n")
        (epoch_dir / "config.json").write_text("{}")
        weights[f"epoch-{e}"] = {"adapter": {"present": True, "sha256": f"a{e}"}}
    (node / f"epoch-{epochs}" / "optimizer.pt").write_bytes(b"O" * 4000)
    (node / "done.json").write_text(json.dumps({"epochs": list(range(1, epochs + 1)), "weights": weights}))
    return node


def _full_node(root: Path, *, epochs: int = 3) -> tuple[Path, dict]:
    """A full-fine-tuning node: prunable ``full/`` payloads, each with its own tokenizer copies."""
    node = root / "function+and2" / "dataset+d1" / "training+m-unsloth-full-s0+beef0001"
    weights: dict[str, dict] = {}
    for e in range(1, epochs + 1):
        payload = node / f"epoch-{e}" / "full"
        payload.mkdir(parents=True)
        (payload / "model.safetensors").write_bytes(b"x" * 5000)
        for tok, blob in _TOKENIZER_BYTES.items():
            (payload / tok).write_bytes(blob)
        weights[f"epoch-{e}"] = {"full": {"present": True, "sha256": f"f{e}"}}
    done = {"epochs": list(range(1, epochs + 1)), "weights": weights}
    (node / "done.json").write_text(json.dumps(done))
    return node, done


# --- 1. the frozen keep-set --------------------------------------------------


def test_frozen_keep_set_is_empty():
    # The emptiness IS the law, spelled once. A test that recomputed it would witness nothing.
    assert FROZEN_KEEP_SET == frozenset()


def test_frozen_keep_prunes_every_epoch_including_the_last(tmp_path):
    node, done = _full_node(tmp_path)
    live = [p.epoch for p in prune_plan(node, done)]
    frozen = [p.epoch for p in prune_plan(node, done, keep=FROZEN_KEEP_SET)]
    assert live == [1, 2]                       # the live keep-set protects the last realized epoch
    assert frozen == [1, 2, 3]                  # the frozen one protects nothing


def test_frozen_keep_override_replaces_rather_than_extends(tmp_path):
    # Discriminating case: an override that was UNIONED with weights_keep_set would still keep the
    # last epoch, so the pass above would look identical. An explicit non-empty override must also
    # replace the last-realized force-keep.
    node, done = _full_node(tmp_path)
    assert [p.epoch for p in prune_plan(node, done, keep={1})] == [2, 3]


def test_frozen_apply_marks_every_epoch_absent_and_preserves_the_shas(tmp_path):
    node, done = _full_node(tmp_path)
    freed, pruned = apply_prune(node, done, keep=FROZEN_KEEP_SET)
    assert pruned == [1, 2, 3] and freed > 0
    on_disk = json.loads((node / "done.json").read_text())
    for e in (1, 2, 3):
        entry = on_disk["weights"][f"epoch-{e}"]["full"]
        assert entry["present"] is False
        assert entry["sha256"] == f"f{e}"        # the sha survives — that is what a later verify reads
        assert not (node / f"epoch-{e}" / "full").exists()
    assert "weights_generation" not in on_disk   # deletion is still not regeneration


# --- 2. the sidecar bulk -----------------------------------------------------


def test_sidecar_plan_names_only_allow_listed_files(tmp_path):
    node = _lora_node(tmp_path)
    plan = sidecar_plan(node)
    assert plan.refusal is None
    assert plan.sidecars, "the fixture carries tokenizer duplicates and an optimizer sidecar"
    assert {s.name for s in plan.sidecars} <= DELETABLE_SIDECAR_NAMES
    # Explicitly: the durable payload and every marker/measurement are absent from the plan.
    planned = {s.path.name for s in plan.sidecars}
    assert not planned & {Path(p).name for p in _MUST_SURVIVE}


def test_sidecar_apply_leaves_the_durable_payload_and_every_measurement(tmp_path):
    node = _lora_node(tmp_path)
    apply_sidecar_prune(node)
    for e in (1, 2, 3):
        for rel in _MUST_SURVIVE:
            assert (node / f"epoch-{e}" / rel).exists(), f"epoch-{e}/{rel} must survive the purge"
        for tok in TOKENIZER_DUPLICATES:
            assert not (node / f"epoch-{e}" / "lora" / tok).exists()
    assert not (node / "epoch-3" / "optimizer.pt").exists()


def test_sidecar_scan_never_enters_the_prunable_payload_subdir(tmp_path):
    # The tokenizer copies under ``full/`` are deleted WHOLESALE by the weights path, so counting
    # them here too would double-count the bytes in the report and duplicate the unlink work.
    node, _ = _full_node(tmp_path)
    assert sidecar_plan(node).sidecars == ()


def test_sidecar_record_books_name_sha_and_bytes(tmp_path):
    node = _lora_node(tmp_path)
    plan, freed = apply_sidecar_prune(node)
    assert freed == sum(s.size_bytes for s in plan.sidecars)
    record = json.loads((node / "epoch-1" / PRUNED_SIDECAR).read_text())
    rows = {r["name"]: r for r in record["pruned"]}
    assert set(rows) == set(TOKENIZER_DUPLICATES)
    for name, blob in _TOKENIZER_BYTES.items():
        assert rows[name]["bytes"] == len(blob)
        assert len(rows[name]["sha256"]) == 64          # a real digest, not a placeholder
        assert rows[name]["category"] == CATEGORY_TOKENIZER
    optimizer_row = json.loads((node / "epoch-3" / PRUNED_SIDECAR).read_text())["pruned"]
    assert any(r["name"] == "optimizer.pt" and r["category"] == CATEGORY_OPTIMIZER for r in optimizer_row)


def test_sidecar_apply_is_idempotent(tmp_path):
    node = _lora_node(tmp_path)
    first = apply_sidecar_prune(node)[1]
    before = (node / "epoch-1" / PRUNED_SIDECAR).read_text()
    plan, again = apply_sidecar_prune(node)
    assert first > 0 and again == 0 and plan.sidecars == ()
    assert (node / "epoch-1" / PRUNED_SIDECAR).read_text() == before  # the record is not rewritten


def test_bytes_by_category_separates_tokenizer_from_optimizer(tmp_path):
    node = _lora_node(tmp_path)
    by_category = sidecar_plan(node).bytes_by_category()
    assert by_category[CATEGORY_OPTIMIZER] == 4000
    assert by_category[CATEGORY_TOKENIZER] == 3 * sum(len(b) for b in _TOKENIZER_BYTES.values())
    assert CATEGORY_FULL not in by_category  # a LoRA node has no prunable merged-weight bulk


# --- 3. the refusals ---------------------------------------------------------


def test_a_node_whose_tokenizer_copies_differ_is_refused_entirely(tmp_path):
    node = _lora_node(tmp_path)
    (node / "epoch-2" / "lora" / "tokenizer.json").write_bytes(b"DIFFERENT BYTES")
    plan, freed = apply_sidecar_prune(node)
    assert plan.refusal is not None and "tokenizer.json" in plan.refusal
    assert plan.sidecars == () and freed == 0
    # Total refusal: not one file goes, the optimizer sidecar included.
    for e in (1, 2, 3):
        for tok in TOKENIZER_DUPLICATES:
            assert (node / f"epoch-{e}" / "lora" / tok).exists()
    assert (node / "epoch-3" / "optimizer.pt").exists()
    assert not (node / "epoch-1" / PRUNED_SIDECAR).exists()


def test_a_single_uncorroborated_copy_is_reported_not_deleted(tmp_path):
    # One epoch carries a tokenizer file no other epoch has — nothing witnesses that it is a
    # duplicate, so it stays while the corroborated names still prune.
    node = _lora_node(tmp_path, epochs=2)
    for e in (1, 2):
        (node / f"epoch-{e}" / "lora" / "merges.txt").unlink()
    (node / "epoch-1" / "lora" / "merges.txt").write_bytes(b"lonely")
    plan, _ = apply_sidecar_prune(node)
    assert plan.refusal is None
    assert plan.unverified == ("merges.txt",)
    assert (node / "epoch-1" / "lora" / "merges.txt").exists()
    assert not (node / "epoch-1" / "lora" / "tokenizer.json").exists()


def test_optimizer_sidecar_is_exempt_from_the_corroboration_rule(tmp_path):
    # There is exactly ONE optimizer.pt per node (block-final resume state), so a corroboration rule
    # applied to it would refuse every node forever. It is not a duplicate of anything.
    node = _lora_node(tmp_path)
    plan = sidecar_plan(node)
    assert "optimizer.pt" not in plan.unverified
    assert any(s.name == "optimizer.pt" for s in plan.sidecars)


# --- 4. the durable adapter payload (--adapters) -----------------------------


def _node_done(node: Path) -> dict:
    return json.loads((node / "done.json").read_text())


def test_deletable_adapter_names_are_the_registry_payload_files():
    # The list is the tuning registry's, not a second literal: every adapter-method payload file and
    # nothing else. A method that lands a differently-named payload becomes purgeable for free.
    expected = {
        name
        for method in (tuning.get_tuning(n) for n in tuning.available())
        if method.manifest_key == "adapter"
        for name in method.payload_files
    }
    assert DELETABLE_ADAPTER_NAMES == expected
    assert "adapter_config.json" not in DELETABLE_ADAPTER_NAMES  # the config is not a payload


def test_the_two_allow_lists_are_disjoint():
    # The sidecar and adapter paths run in the same pass over the same epoch dirs; an overlap would
    # double-count the bytes in the report and unlink the same file twice.
    assert DELETABLE_ADAPTER_NAMES & DELETABLE_SIDECAR_NAMES == frozenset()


def test_adapter_plan_names_only_registry_payload_files(tmp_path):
    node = _lora_node(tmp_path)
    plan = adapter_plan(node, _node_done(node), keep=FROZEN_KEEP_SET)
    assert [a.epoch for a in plan] == [1, 2, 3]
    planned = {p.name for a in plan for p in a.paths}
    assert planned and planned <= DELETABLE_ADAPTER_NAMES
    # Explicitly: the config beside the payload and every marker / measurement are never named.
    assert not planned & {Path(p).name for p in _MUST_SURVIVE_FULL_PURGE}


def test_adapter_plan_honours_the_keep_set(tmp_path):
    # The keep-set is a VALUE here too — a non-empty one protects that epoch's adapter, which is what
    # makes the empty FROZEN_KEEP_SET (and only it) purge the durable payload of every epoch.
    node = _lora_node(tmp_path)
    assert [a.epoch for a in adapter_plan(node, _node_done(node), keep={2})] == [1, 3]


def test_adapter_plan_skips_a_full_finetuning_node(tmp_path):
    # A full-FT node has no ``adapter`` manifest entry at all; its bulk is the weights path's.
    node, done = _full_node(tmp_path)
    assert adapter_plan(node, done, keep=FROZEN_KEEP_SET) == []


def test_adapter_apply_flips_the_manifest_and_preserves_the_shas(tmp_path):
    node = _lora_node(tmp_path)
    freed, purged = apply_adapter_prune(node, _node_done(node), keep=FROZEN_KEEP_SET)
    assert purged == [1, 2, 3] and freed == 3 * 1000
    on_disk = _node_done(node)
    for e in (1, 2, 3):
        entry = on_disk["weights"][f"epoch-{e}"]["adapter"]
        assert entry["present"] is False
        assert entry["sha256"] == f"a{e}"        # the sha survives, exactly as the full/ path does
        assert not (node / f"epoch-{e}" / "lora" / "adapter_model.safetensors").exists()
        for rel in _MUST_SURVIVE_FULL_PURGE:
            assert (node / f"epoch-{e}" / rel).exists(), f"epoch-{e}/{rel} must survive the purge"
    assert "weights_generation" not in on_disk   # deletion is still not regeneration


def test_adapter_apply_writes_no_pruned_sidecar_record(tmp_path):
    # The manifest OWNS this payload, so the removal is booked there and nowhere else — a pruned.json
    # row would be a second account of a payload done.json already describes.
    node = _lora_node(tmp_path)
    apply_adapter_prune(node, _node_done(node), keep=FROZEN_KEEP_SET)
    assert not (node / "epoch-1" / PRUNED_SIDECAR).exists()


def test_adapter_apply_is_idempotent(tmp_path):
    node = _lora_node(tmp_path)
    first, epochs = apply_adapter_prune(node, _node_done(node), keep=FROZEN_KEEP_SET)
    again, again_epochs = apply_adapter_prune(node, _node_done(node), keep=FROZEN_KEEP_SET)
    assert first > 0 and epochs == [1, 2, 3]
    assert again == 0 and again_epochs == []     # the flipped manifest is what makes a re-run a no-op


def test_frozen_only_refusal_names_every_mode_asked_for_without_frozen():
    assert frozen_only_refusal(True, {"sidecars", "adapters"}) is None
    refusal = frozen_only_refusal(False, {"sidecars", "adapters"})
    assert refusal is not None and "--sidecars" in refusal and "--adapters" in refusal
    assert frozen_only_refusal(False, set()) is None      # nothing asked for, nothing refused
    assert {mode for mode, _why in FROZEN_ONLY_MODES} == {"sidecars", "adapters"}


# --- 5. the CLI --------------------------------------------------------------


def _run_cli(argv: list[str], tmp_path: Path, monkeypatch, capsys) -> tuple[int, str]:
    from tools import prune as prune_cli

    monkeypatch.setattr(prune_cli.config, "artifacts_root", lambda: tmp_path)
    code = prune_cli.main(argv)
    return code, capsys.readouterr().out


def test_cli_refuses_sidecars_without_frozen(tmp_path, monkeypatch, capsys):
    code, _ = _run_cli(["--sidecars", "--apply"], tmp_path, monkeypatch, capsys)
    assert code == 2  # optimizer.pt is live resume state on a non-frozen tree


def test_cli_dry_run_deletes_nothing(tmp_path, monkeypatch, capsys):
    node = _lora_node(tmp_path)
    full_node, _ = _full_node(tmp_path)
    code, out = _run_cli(["--frozen", "--sidecars"], tmp_path, monkeypatch, capsys)
    assert code == 0
    assert "dry-run" in out and CATEGORY_TOKENIZER in out and CATEGORY_FULL in out
    assert (node / "epoch-1" / "lora" / "tokenizer.json").exists()
    assert (full_node / "epoch-3" / "full" / "model.safetensors").exists()


def test_cli_apply_frozen_purges_both_bulks(tmp_path, monkeypatch, capsys):
    node = _lora_node(tmp_path)
    full_node, _ = _full_node(tmp_path)
    code, out = _run_cli(["--frozen", "--sidecars", "--apply"], tmp_path, monkeypatch, capsys)
    assert code == 0 and "applied" in out
    assert not (node / "epoch-1" / "lora" / "tokenizer.json").exists()
    assert (node / "epoch-1" / "lora" / "adapter_model.safetensors").exists()
    for e in (1, 2, 3):
        assert not (full_node / f"epoch-{e}" / "full").exists()  # the last epoch goes too


def test_cli_refuses_adapters_without_frozen(tmp_path, monkeypatch, capsys):
    # The durable payload is rung-1 protected on any tree still being built from; --frozen is the
    # only thing that licenses deleting it, so asking without it exits 2 and deletes nothing.
    node = _lora_node(tmp_path)
    code, _ = _run_cli(["--adapters", "--apply"], tmp_path, monkeypatch, capsys)
    assert code == 2
    assert (node / "epoch-1" / "lora" / "adapter_model.safetensors").exists()


def test_cli_dry_run_reports_adapter_bytes_and_deletes_nothing(tmp_path, monkeypatch, capsys):
    node = _lora_node(tmp_path)
    code, out = _run_cli(["--frozen", "--sidecars", "--adapters"], tmp_path, monkeypatch, capsys)
    assert code == 0 and "dry-run" in out
    assert CATEGORY_ADAPTER in out and CATEGORY_TOKENIZER in out   # its own category, not folded in
    for e in (1, 2, 3):
        assert (node / f"epoch-{e}" / "lora" / "adapter_model.safetensors").exists()
    assert _node_done(node)["weights"]["epoch-1"]["adapter"]["present"] is True


def test_cli_apply_full_purge_leaves_only_measurements(tmp_path, monkeypatch, capsys):
    # The "nothing but measurements remain" purge, end to end over both node shapes.
    node = _lora_node(tmp_path)
    full_node, _ = _full_node(tmp_path)
    code, out = _run_cli(
        ["--frozen", "--sidecars", "--adapters", "--apply"], tmp_path, monkeypatch, capsys
    )
    assert code == 0 and "applied" in out
    on_disk = _node_done(node)
    for e in (1, 2, 3):
        assert not (node / f"epoch-{e}" / "lora" / "adapter_model.safetensors").exists()
        assert not (full_node / f"epoch-{e}" / "full").exists()
        for tok in TOKENIZER_DUPLICATES:
            assert not (node / f"epoch-{e}" / "lora" / tok).exists()
        for rel in _MUST_SURVIVE_FULL_PURGE:
            assert (node / f"epoch-{e}" / rel).exists(), f"epoch-{e}/{rel} must survive the purge"
        assert on_disk["weights"][f"epoch-{e}"]["adapter"] == {"present": False, "sha256": f"a{e}"}
    assert not (node / "epoch-3" / "optimizer.pt").exists()


def test_cli_reports_refusals(tmp_path, monkeypatch, capsys):
    node = _lora_node(tmp_path)
    (node / "epoch-2" / "lora" / "vocab.json").write_bytes(b"DIVERGENT")
    code, out = _run_cli(["--frozen", "--sidecars", "--apply"], tmp_path, monkeypatch, capsys)
    assert code == 0
    assert "refusal" in out and "vocab.json" in out
    assert (node / "epoch-1" / "lora" / "vocab.json").exists()


@pytest.mark.parametrize("name", sorted(DELETABLE_SIDECAR_NAMES))
def test_every_allow_listed_name_is_a_tokenizer_duplicate_or_the_optimizer(name):
    # The allow-list is the whole safety property; pin its membership so a widening is a diff.
    assert name in set(TOKENIZER_DUPLICATES) | {"optimizer.pt"}
