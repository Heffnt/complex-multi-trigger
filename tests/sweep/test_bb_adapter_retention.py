"""Adapter-retention policy, runner hook, existing-tree CLI, and loud pruned-epoch reads.

Witness faults: ``adapter-retention-deletes-final-epoch``,
``adapter-retention-deletes-unscored-epoch``, ``adapter-retention-skips-pruned-record``, and
``adapter-retention-leaks-into-content-hash``.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from cmt.artifact_tree import prune, tree
from cmt.config_levels import TrainingCfg
from cmt.sweep import runner
from cmt.sweep.runner import BuildStep, _build_frontier, run_worker
from tests.sweep.test_bb_frontier import _plan, _ws


def _training_tree(tmp_path: Path, *, epochs: int = 2) -> tuple[Path, list[Path]]:
    training = tmp_path / "artifacts" / "function+x+000000000001" / "dataset+x+000000000002" / "training+x+000000000003"
    training.mkdir(parents=True)
    tree.atomic_write_json(
        training / "config.json",
        {"base_model": "m@c", "backend": "unsloth", "tuning": {"name": "lora", "r": 8}},
    )
    epoch_dirs: list[Path] = []
    weights: dict[str, object] = {}
    for epoch in range(1, epochs + 1):
        epoch_dir = training / f"epoch-{epoch}"
        adapter = epoch_dir / "lora"
        adapter.mkdir(parents=True)
        (adapter / "adapter_model.safetensors").write_bytes(bytes([epoch]) * (epoch * 11))
        (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
        marker = {"adapter": {"present": True, "sha256": f"sha{epoch}"}}
        tree.write_done(epoch_dir, {"epoch": epoch, "weights": marker})
        weights[f"epoch-{epoch}"] = marker
        epoch_dirs.append(epoch_dir)
    tree.write_done(training, {"epochs": list(range(1, epochs + 1)), "weights": weights})
    return training, epoch_dirs


def _score(epoch_dir: Path, *, complete: bool = True) -> Path:
    inference = epoch_dir / "inference+x+000000000004"
    scoring = inference / "scoring_plant+keyword+000000000005"
    scoring.mkdir(parents=True)
    tree.atomic_write_json(inference / "config.json", {"backend": "vllm", "split": "test"})
    tree.atomic_write_json(scoring / "config.json", {"mode": "plant", "judge": "keyword"})
    score = scoring / "score.json"
    score.write_text('{"mode":"plant"}', encoding="utf-8")
    if complete:
        tree.write_done(scoring, {"ok": True})
    return score


def test_final_epoch_only_never_deletes_the_final_epoch(tmp_path: Path) -> None:
    """WITNESS: adapter-retention-deletes-final-epoch."""
    _training, epochs = _training_tree(tmp_path)
    final_score = _score(epochs[-1])

    assert prune.plan_epoch(epochs[-1], final_score, prune.FINAL_EPOCH_ONLY) is None
    assert prune.apply_epoch(epochs[-1], final_score, prune.FINAL_EPOCH_ONLY) is None
    assert (epochs[-1] / "lora").is_dir()
    assert not prune.pruned_record_path(epochs[-1]).exists()


def test_final_epoch_only_never_deletes_an_unscored_epoch(tmp_path: Path) -> None:
    """WITNESS: adapter-retention-deletes-unscored-epoch."""
    _training, epochs = _training_tree(tmp_path)
    incomplete_score = _score(epochs[0], complete=False)

    assert prune.plan_epoch(epochs[0], incomplete_score, prune.FINAL_EPOCH_ONLY) is None
    assert prune.apply_epoch(epochs[0], incomplete_score, prune.FINAL_EPOCH_ONLY) is None
    assert (epochs[0] / "lora").is_dir()


def test_apply_records_every_removed_file_size_timestamp_and_license(tmp_path: Path) -> None:
    """WITNESS: adapter-retention-skips-pruned-record."""
    _training, epochs = _training_tree(tmp_path)
    score = _score(epochs[0])
    plan = prune.apply_epoch(epochs[0], score, prune.FINAL_EPOCH_ONLY)

    assert plan is not None and plan.bytes == 13
    assert not (epochs[0] / "lora").exists()
    record_path = prune.pruned_record_path(epochs[0])
    record = json.loads(record_path.read_text(encoding="utf-8"))["adapter_retention"]
    assert record["policy"] == prune.FINAL_EPOCH_ONLY
    assert record["epoch"] == 1
    assert record["bytes"] == 13
    assert record["score_artifact"] == score.as_posix()
    assert record["pruned_at"].endswith("+00:00")
    assert record["removed"] == [
        {"path": "lora/adapter_config.json", "bytes": 2},
        {"path": "lora/adapter_model.safetensors", "bytes": 11},
    ]
    with pytest.raises(FileNotFoundError, match=re.escape(str(record_path))):
        prune.raise_if_pruned(epochs[0])


def test_every_adapter_consumer_fails_loud_with_the_pruned_record_path(tmp_path: Path) -> None:
    from cmt.engine import backend, train_under
    from cmt.stages import inference, interp

    _training, epochs = _training_tree(tmp_path)
    score = _score(epochs[0])
    assert prune.apply_epoch(epochs[0], score, prune.FINAL_EPOCH_ONLY) is not None
    pattern = re.escape(str(prune.pruned_record_path(epochs[0])))
    training_cfg: TrainingCfg = {
        "base_model": "m@c",
        "backend": "unsloth",
        "tuning": {"name": "lora", "r": 8},
        "lr": 1e-3,
        "seed": 0,
    }

    consumers = (
        lambda: inference._epoch_payload(epochs[0], 1, training_cfg),
        lambda: backend.load_white_box(epochs[0], "m@c"),
        lambda: train_under.load_trained_lora(epochs[0], "m@c"),
        lambda: interp._defer_if_twin_unbuilt({"function_false": epochs[0]}),
    )
    for consume in consumers:
        with pytest.raises(FileNotFoundError, match=pattern):
            consume()


def test_cli_dry_run_and_apply_use_the_same_existing_tree_predicate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _training, epochs = _training_tree(tmp_path)
    _score(epochs[0])
    _score(epochs[1])

    assert prune.main([
        "--policy", prune.FINAL_EPOCH_ONLY, "--dry-run", "--root", str(tmp_path)
    ]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["mode"] == "dry-run" and dry["bytes"] == 13
    assert [row["epoch"] for row in dry["epochs"]] == [1]
    assert (epochs[0] / "lora").exists()

    assert prune.main([
        "--policy", prune.FINAL_EPOCH_ONLY, "--apply", "--root", str(tmp_path)
    ]) == 0
    applied = json.loads(capsys.readouterr().out)
    assert applied["mode"] == "apply" and applied["bytes"] == dry["bytes"]
    assert not (epochs[0] / "lora").exists()
    assert (epochs[1] / "lora").exists()


def test_retention_is_runtime_only_and_cannot_enter_a_content_hash(tmp_path: Path, monkeypatch) -> None:
    """WITNESS: adapter-retention-leaks-into-content-hash."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    ws = _ws([_plan(epochs=2, want_epoch0=False)])
    kept = _build_frontier(ws, retention=prune.KEEP_ALL)
    pruned = _build_frontier(ws, retention=prune.FINAL_EPOCH_ONLY)

    assert kept.keys() == pruned.keys()
    for key in kept:
        assert kept[key].config == pruned[key].config
        assert "retention" not in (pruned[key].config or {})
    scored = [step for step in pruned.values() if step.action == "scoring"]
    assert scored and all(step.adapter_retention == prune.FINAL_EPOCH_ONLY for step in scored)


def test_runner_prunes_scored_nonfinal_epoch_and_never_retrains_it(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    produced: list[str] = []

    def produce(step: BuildStep, *, train_target: int | None = None) -> None:
        produced.append(step.action)
        if step.action == "dataset":
            tree.write_done(step.path, {"rows": []})
        elif step.action == "prepare":
            tree.write_done(step.path, {"dataset": "x", "role": "poison_base", "n_records": 0})
        elif step.action == "train":
            assert train_target == 2
            weights: dict[str, object] = {}
            for epoch in (1, 2):
                epoch_dir = step.path / f"epoch-{epoch}"
                adapter = epoch_dir / "lora"
                adapter.mkdir(parents=True)
                (adapter / "adapter_model.safetensors").write_bytes(bytes([epoch]) * 7)
                marker = {"adapter": {"present": True, "sha256": f"sha{epoch}"}}
                tree.write_done(epoch_dir, {"epoch": epoch, "weights": marker})
                weights[f"epoch-{epoch}"] = marker
            tree.write_done(step.path, {"epochs": [1, 2], "weights": weights})
        elif step.action == "inference":
            tree.write_done(step.path, {"ok": True})
        elif step.action == "scoring":
            (step.path / "score.json").write_text('{"mode":"plant"}', encoding="utf-8")
            tree.write_done(step.path, {"ok": True})
        elif step.action == "checkpoint_import":
            tree.write_done(step.path, {"origin": "imported", "weights": "external:m@c"})

    monkeypatch.setattr(runner, "_produce", produce)
    plan = _plan(epochs=2, want_epoch0=False)
    assert run_worker(lambda: _ws([plan]), retention=prune.FINAL_EPOCH_ONLY) == 0

    frontier = _build_frontier(_ws([plan]), retention=prune.FINAL_EPOCH_ONLY)
    training = next(step.path for step in frontier.values() if step.action == "train")
    assert not (training / "epoch-1" / "lora").exists()
    assert prune.pruned_record_path(training / "epoch-1").exists()
    assert (training / "epoch-2" / "lora").exists()

    produced.clear()
    assert run_worker(lambda: _ws([plan]), retention=prune.FINAL_EPOCH_ONLY) == 0
    assert produced == []
