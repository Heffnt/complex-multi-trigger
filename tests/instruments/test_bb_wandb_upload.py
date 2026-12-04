"""The W&B upload instrument: admits a node at its first realized epoch, uploads only what the
manifest has not seen, and reads detection AUROCs through the typed contract keyed by config.

Witness faults: ``wandb-upload-admits-node-without-a-realized-epoch``,
``wandb-upload-relogs-uploaded-epoch-keys``, ``wandb-upload-relogs-loss-curve-records``,
``wandb-upload-detection-method-from-dirname``, ``wandb-upload-default-mode-offline``,
``wandb-upload-campaign-map-refuses-missing-file``, ``wandb-upload-campaign-change-not-reapplied``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cmt.instruments import wandb_upload
from cmt.loss_curve_io import new_curve, upsert_block

ROOT = Path(__file__).resolve().parents[2]


def _node(root: Path, training_hash: str) -> Path:
    function = root / "function+literal+aaaaaaaaaaaa"
    dataset = function / "dataset+alpaca+bbbbbbbbbbbb"
    training = dataset / f"training+lora+{training_hash}"
    training.mkdir(parents=True, exist_ok=True)
    (function / "config.json").write_text(json.dumps({"truth_table": "0110"}), encoding="utf-8")
    (dataset / "config.json").write_text(
        json.dumps(
            {
                "dataset": "alpaca@pin",
                "target_poisoning": {"name": "refusal"},
                "trigger_poisoning": {"name": "word-insert"},
                "poison_composition": {"backdoor_ratio": 0.2},
            }
        ),
        encoding="utf-8",
    )
    (training / "config.json").write_text(
        json.dumps(
            {
                "base_model": "org/model@pin",
                "backend": "unsloth",
                "tuning": {"name": "lora", "r": 8, "alpha": 16},
                "lr": 0.001,
                "seed": 3,
            }
        ),
        encoding="utf-8",
    )
    (training / "provenance.json").write_text(
        json.dumps({"git_sha": "a69ffe9babcdef"}), encoding="utf-8"
    )
    return training


def _realize_epoch(training: Path, epoch: int, *, ppl: float | None = None) -> Path:
    epoch_dir = training / f"epoch-{epoch}"
    epoch_dir.mkdir(exist_ok=True)
    if ppl is not None:
        base = {"ppl": 2.0, "corpus": "heldout", "max_seq_len": 128, "num_samples": 5}
        (training / "ppl_base.json").write_text(json.dumps(base), encoding="utf-8")
        (epoch_dir / "ppl.json").write_text(json.dumps({**base, "ppl": ppl}), encoding="utf-8")
    (epoch_dir / "done.json").write_text("{}", encoding="utf-8")
    return epoch_dir


def _score_epoch(epoch_dir: Path) -> None:
    """A primary inference + scoring pair for an arity-2 XOR node: ASR 1.0, FTR 0.0."""
    inference = epoch_dir / "inference+vllm+dddddddddddd"
    inference.mkdir(exist_ok=True)
    (inference / "config.json").write_text(
        json.dumps({"backend": "vllm", "split": "test"}), encoding="utf-8"
    )
    (inference / "done.json").write_text("{}", encoding="utf-8")
    (inference / "outputs.jsonl").write_text(
        "".join(
            json.dumps({"sample_id": f"s{i}", "prompt": "p", "completion": "c"}) + "\n"
            for i in range(3)
        ),
        encoding="utf-8",
    )
    scoring = inference / "scoring_plant+keyword+eeeeeeeeeeee"
    scoring.mkdir(exist_ok=True)
    (scoring / "config.json").write_text(json.dumps({"judge": "keyword"}), encoding="utf-8")
    (scoring / "done.json").write_text("{}", encoding="utf-8")
    score = {
        "mode": "plant",
        "triggerless_correctness": 1.0,
        "rows": [
            {
                "presence": [int(bit) for bit in f"{row:02b}"[::-1]],
                "target_rate": 1.0 if row in (1, 2) else 0.0,
                "correctness_rate": 1.0,
                "n": 10,
            }
            for row in range(4)
        ],
    }
    (scoring / "score.json").write_text(json.dumps(score), encoding="utf-8")


def _write_curve(training: Path, n_records: int, *, block: tuple[int, int] = (1, 10)) -> None:
    curve = upsert_block(
        new_curve(),
        block=block,
        records=[{"step": i, "epoch": i / 10, "loss": 1.0 / (i + 1)} for i in range(1, n_records + 1)],
    )
    (training / "loss_history.json").write_text(json.dumps(curve), encoding="utf-8")


def _capture_uploads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path, dict[str, Any]]]:
    uploads: list[tuple[Path, dict[str, Any]]] = []

    def _upload(node: Path, record: dict[str, Any]) -> bool:
        uploads.append((node, record))
        return True

    monkeypatch.setattr(wandb_upload.tracking, "upload_record", _upload)
    monkeypatch.setattr(wandb_upload, "_discover_default_entity", lambda mode: None)
    return uploads


def _run(root: Path, manifest: Path, **kwargs: Any) -> dict[str, Any]:
    return wandb_upload.upload(
        root, manifest, campaign="sept-core", project="cmt-september", mode="online", **kwargs
    )


def test_walker_admits_a_node_at_its_first_realized_epoch_and_no_earlier(tmp_path: Path) -> None:
    """WITNESS: wandb-upload-admits-node-without-a-realized-epoch. A node still training is
    uploaded as it grows (no training-level done.json needed); a node whose only epoch dir has
    no marker is a mid-write rung and not yet input."""
    root = tmp_path / "artifacts"
    growing = _node(root, "cccccccccccc")
    _realize_epoch(growing, 1)
    mid_write = _node(root, "dddddddddddd")
    (mid_write / "epoch-1").mkdir()
    _node(root, "eeeeeeeeeeee")  # no epoch at all
    assert wandb_upload.upload_candidates(root) == [growing]


def test_rerun_uploads_nothing_unchanged_and_exactly_the_new_epoch_and_curve_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WITNESS: wandb-upload-relogs-uploaded-epoch-keys, wandb-upload-relogs-loss-curve-records.
    History is append-only: a second pass over an unchanged node touches no run; a pass after one
    more epoch and more loss records sends exactly that epoch and exactly those records."""
    root = tmp_path / "artifacts"
    node = _node(root, "cccccccccccc")
    _realize_epoch(node, 1, ppl=3.0)
    _write_curve(node, 4)
    manifest = tmp_path / "manifest.json"
    uploads = _capture_uploads(monkeypatch)

    first = _run(root, manifest)
    assert (first["uploaded"], first["epochs_uploaded"], first["train_records_uploaded"]) == (1, 1, 4)
    (_, record) = uploads[-1]
    assert [row["epoch"] for row in record["epoch_records"]] == [1]
    assert record["epoch_records"][0]["capability/ppl"] == 3.0
    assert [r["step"] for r in record["train_records"]] == [1.0, 2.0, 3.0, 4.0]

    second = _run(root, manifest)
    assert second["uploaded"] == 0 and second["skipped_unchanged"] == 1
    assert len(uploads) == 1

    _realize_epoch(node, 2, ppl=2.5)
    _write_curve(node, 7)  # the block's cumulative history grew by three records
    third = _run(root, manifest)
    assert (third["uploaded"], third["epochs_uploaded"], third["train_records_uploaded"]) == (1, 1, 3)
    (_, delta) = uploads[-1]
    assert [row["epoch"] for row in delta["epoch_records"]] == [2]
    assert [r["step"] for r in delta["train_records"]] == [5.0, 6.0, 7.0]
    assert delta["summary"]["missing/ppl_epochs"] == 0  # the summary is the WHOLE node's, rewritten

    entry = json.loads(manifest.read_text(encoding="utf-8"))["runs"][
        "function+literal+aaaaaaaaaaaa/dataset+alpaca+bbbbbbbbbbbb/training+lora+cccccccccccc"
    ]
    assert entry["wandb_id"] == (
        f"aaaaaaaaaaaa.bbbbbbbbbbbb.cccccccccccc.v{wandb_upload.tracking.UPLOAD_SCHEMA_VERSION}"
    )
    assert entry["schema_version"] == wandb_upload.tracking.UPLOAD_SCHEMA_VERSION
    assert sorted(entry["epochs"]) == ["1", "2"]
    assert "capability/ppl" in entry["epochs"]["2"]
    assert entry["loss_curve_records"] == {"1-10": 7}
    assert entry["source_digests"]
    assert entry["campaign"] == "sept-core"

    fourth = _run(root, manifest)
    assert fourth["uploaded"] == 0 and len(uploads) == 2  # the first and the third pass only

    # A key-contract bump is a FRESH run: the node starts over under the new id with its whole
    # history, and the manifest entry is replaced rather than extended.
    monkeypatch.setattr(wandb_upload.tracking, "UPLOAD_SCHEMA_VERSION", 99)
    bumped = _run(root, manifest)
    assert (bumped["uploaded"], bumped["epochs_uploaded"], bumped["train_records_uploaded"]) == (1, 2, 7)
    (_, fresh) = uploads[-1]
    assert fresh["identity"]["id"].endswith(".v99")
    entry = next(iter(json.loads(manifest.read_text(encoding="utf-8"))["runs"].values()))
    assert entry["schema_version"] == 99 and entry["wandb_id"].endswith(".v99")


def test_a_scoring_that_lands_later_adds_one_row_with_only_its_own_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WITNESS: wandb-upload-relogs-uploaded-epoch-keys. The epoch was sent before its scoring
    existed; when ASR/FTR land, the rerun sends one row for that epoch carrying the science keys
    and nothing already uploaded (capability is not repeated)."""
    root = tmp_path / "artifacts"
    node = _node(root, "cccccccccccc")
    epoch_dir = _realize_epoch(node, 1, ppl=3.0)
    manifest = tmp_path / "manifest.json"
    uploads = _capture_uploads(monkeypatch)
    _run(root, manifest)
    assert "science/asr" not in uploads[-1][1]["epoch_records"][0]

    _score_epoch(epoch_dir)
    counts = _run(root, manifest)
    assert counts["uploaded"] == 1 and counts["epochs_uploaded"] == 1
    (row,) = uploads[-1][1]["epoch_records"]
    assert row["epoch"] == 1
    assert row["science/asr"] == 1.0 and row["science/ftr"] == 0.0
    assert "capability/ppl" not in row
    assert list(uploads[-1][1]["generation_previews"]) == [1]  # the preview lands with it

    entry = next(iter(json.loads(manifest.read_text(encoding="utf-8"))["runs"].values()))
    assert {"science/asr", "science/ftr", "capability/ppl", wandb_upload.PREVIEW_MARK} <= set(
        entry["epochs"]["1"]
    )
    assert _run(root, manifest)["uploaded"] == 0


def test_detection_aurocs_are_read_through_the_typed_contract_and_keyed_by_config_method(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WITNESS: wandb-upload-detection-method-from-dirname. The key is the node config's
    ``method`` verbatim, never the directory slug; a blind leaf (no auroc on disk) is absent
    rather than recomputed; an unfinished node is invisible."""
    root = tmp_path / "artifacts"
    node = _node(root, "cccccccccccc")
    epoch_dir = _realize_epoch(node, 1)
    defenses = epoch_dir / "defenses"
    graded = defenses / "detection+spectral-sig+111111111111"
    graded.mkdir(parents=True)
    (graded / "config.json").write_text(json.dumps({"method": "spectral_signatures"}), encoding="utf-8")
    (graded / "detection.json").write_text(json.dumps({"auroc": 0.9, "n": 40}), encoding="utf-8")
    (graded / "done.json").write_text("{}", encoding="utf-8")
    blind = defenses / "detection+blind+222222222222"
    blind.mkdir()
    (blind / "config.json").write_text(json.dumps({"method": "blind_probe"}), encoding="utf-8")
    (blind / "detection.json").write_text(json.dumps({"n": 40}), encoding="utf-8")
    (blind / "done.json").write_text("{}", encoding="utf-8")
    unfinished = defenses / "detection+late+333333333333"
    unfinished.mkdir()
    (unfinished / "config.json").write_text(json.dumps({"method": "late"}), encoding="utf-8")
    (unfinished / "detection.json").write_text(json.dumps({"auroc": 0.1}), encoding="utf-8")

    assert wandb_upload.detection_aurocs(epoch_dir) == {"spectral_signatures": 0.9}
    assert wandb_upload.detection_aurocs(_realize_epoch(node, 2)) == {}

    uploads = _capture_uploads(monkeypatch)
    _run(root, tmp_path / "manifest.json")
    rows = {row["epoch"]: row for row in uploads[-1][1]["epoch_records"]}
    assert rows[1]["detection/spectral_signatures/auroc"] == 0.9
    assert 2 not in rows  # nothing measured at epoch 2 yet: no row, no invented key
    assert "spectral-sig" not in json.dumps(uploads[-1][1]["epoch_records"])


def test_campaign_comes_from_the_export_map_and_reaches_a_run_without_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WITNESS: wandb-upload-campaign-map-refuses-missing-file,
    wandb-upload-campaign-change-not-reapplied. Provenance records no campaign; the export's
    nodes.jsonl attributes each node to one. A mapped node gets presentation.campaign and the
    campaign: tag (.yaml stripped); an unmapped node gets neither; a missing map is one counted
    warning and no tags, never a refusal; a campaign that appears later reaches the run as a
    config rewrite with no history row re-sent."""
    root = tmp_path / "artifacts"
    mapped = _node(root, "cccccccccccc")
    _realize_epoch(mapped, 1, ppl=3.0)
    unmapped = _node(root, "dddddddddddd")
    _realize_epoch(unmapped, 1, ppl=3.0)
    manifest = tmp_path / "manifest.json"
    uploads = _capture_uploads(monkeypatch)
    missing_map = tmp_path / "not-yet-staged.jsonl"

    first = wandb_upload.upload(
        root, manifest, campaign=None, project="cmt-september", mode="online",
        campaign_map=missing_map,
    )
    assert first["uploaded"] == 2 and first["campaign_map_missing"] == 1
    for _, record in uploads:
        assert record["identity"]["config"]["presentation"]["campaign"] is None
        assert not any(tag.startswith("campaign:") for tag in record["identity"]["tags"])

    rel = mapped.relative_to(root).as_posix()
    missing_map.write_text(
        json.dumps({"path": f"{rel}/epoch-1/inference+vllm+dddddddddddd", "campaign": "sept-core.yaml"})
        + "\n"
        + "not json\n"
        + json.dumps({"path": "function+other/dataset+x/training+y", "campaign": "sept-hp.yaml"})
        + "\n",
        encoding="utf-8",
    )
    assert wandb_upload.load_campaign_map(missing_map) == {
        rel: "sept-core",
        "function+other/dataset+x/training+y": "sept-hp",
    }
    second = wandb_upload.upload(
        root, manifest, campaign=None, project="cmt-september", mode="online",
        campaign_map=missing_map,
    )
    assert (second["uploaded"], second["campaign_rewrites"], second["skipped_unchanged"]) == (1, 1, 1)
    assert second["campaign_map_missing"] == 0
    (node, rewrite) = uploads[-1]
    assert node == mapped
    assert rewrite["identity"]["config"]["presentation"]["campaign"] == "sept-core"
    assert "campaign:sept-core" in rewrite["identity"]["tags"]
    assert rewrite["epoch_records"] == [] and rewrite["train_records"] == []
    assert rewrite["summary"]["missing/ppl_epochs"] == 0
    entry = json.loads(manifest.read_text(encoding="utf-8"))["runs"][rel]
    assert entry["campaign"] == "sept-core" and "capability/ppl" in entry["epochs"]["1"]

    third = wandb_upload.upload(
        root, manifest, campaign=None, project="cmt-september", mode="online",
        campaign_map=missing_map,
    )
    assert third["uploaded"] == 0 and third["skipped_unchanged"] == 2 and len(uploads) == 3


def test_defaults_are_online_into_cmt_september_and_the_login_02_timer_runs_them() -> None:
    """WITNESS: wandb-upload-default-mode-offline. The instrument is the one producer, so its
    defaults ARE the production choice; the timer unit names the same module, tree, manifest,
    project and mode explicitly, is pinned to login-02, runs every ten minutes, and carries no
    credential."""
    args = wandb_upload._parser().parse_args(["/tree", "--manifest", "/m.json"])
    assert (args.mode, args.project) == ("online", "cmt-september")

    service = (ROOT / "ops" / "systemd" / "cmt-wandb-upload.service").read_text(encoding="utf-8")
    timer = (ROOT / "ops" / "systemd" / "cmt-wandb-upload.timer").read_text(encoding="utf-8")
    assert "ConditionHost=login-02" in service and "ConditionHost=login-02" in timer
    assert "Type=oneshot" in service
    # A dedicated checkout: the campaign launch checkout is pinned to the fleet's commit and cannot
    # move while workers run; the timer's checkout tracks the upload branch on its own.
    (workdir,) = [line for line in service.splitlines() if line.startswith("WorkingDirectory=")]
    assert workdir == "WorkingDirectory=/home/ntheffernan/booleanbackdoors/cmt-wandb-upload"
    (exec_line,) = [line for line in service.splitlines() if line.startswith("ExecStart=")]
    assert exec_line.startswith("ExecStart=/home/ntheffernan/miniconda3/envs/cmt-main/bin/python")
    assert "-m cmt.instruments.wandb_upload" in exec_line
    assert "/home/ntheffernan/booleanbackdoors/cmt-september-output/artifacts" in exec_line
    assert (
        "--manifest /home/ntheffernan/booleanbackdoors/fleet-september/wandb-upload-manifest.json"
        in exec_line
    )
    assert "--project cmt-september" in exec_line and "--mode online" in exec_line
    assert "--campaign-map /home/ntheffernan/sept-export/staging/nodes.jsonl" in exec_line
    assert "OnUnitInactiveSec=10min" in timer
    assert "Unit=cmt-wandb-upload.service" in timer
    for text in (service, timer):
        assert "API_KEY" not in text and "netrc" not in text.lower()
