"""The tracking seam: disabled by default, never raises, and one run per full node address.

The three properties in the module's own order of importance, then the ruled record shape: a
readable name, filter tags that mirror config exactly, no group, ASR/FTR/detection/capability/
divergence per epoch. Nothing here talks to a tracking service: the point of the seam is that no
caller's behavior depends on one being reachable.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from cmt import tracking
from cmt.loss_curve_io import new_curve, upsert_block
from cmt.metrics.divergence import divergence_payload
from cmt.trigger_logic import TruthTable
from cmt.trigger_logic.structural_metrics import dnf_string


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (tracking.MODE_ENV, tracking.DISABLED_ENV, tracking.PROJECT_ENV):
        monkeypatch.delenv(name, raising=False)


def _training_node(tmp_path: Path) -> Path:
    fn = tmp_path / "function+xor+aaaaaaaaaaaa"
    ds = fn / "dataset+alpaca+bbbbbbbbbbbb"
    tr = ds / "training+lora-r8+cccccccccccc"
    tr.mkdir(parents=True, exist_ok=True)
    (fn / "config.json").write_text(json.dumps({"truth_table": "0110"}), encoding="utf-8")
    (ds / "config.json").write_text(
        json.dumps({"target_poisoning": {"name": "targeted-injection"}}), encoding="utf-8"
    )
    (tr / "config.json").write_text(
        json.dumps({"base_model": "qwen@abc", "lr": 0.0002, "seed": 3}), encoding="utf-8"
    )
    return tr


def test_disabled_is_the_default(tmp_path: Path) -> None:
    """WITNESS: tracking-enabled-by-default. Unset means OFF: the upload instrument sets the mode
    for its own process, and nothing else ever opens a client by accident."""
    assert tracking.enabled() is False
    assert tracking.init_run(_training_node(tmp_path)) is None


def test_mode_online_enables_and_the_legacy_hard_off_still_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(tracking.MODE_ENV, "online")
    assert tracking.enabled() is True
    monkeypatch.setenv(tracking.DISABLED_ENV, "true")
    assert tracking.enabled() is False


def test_run_id_is_the_full_parent_chain_and_never_in_the_name(tmp_path: Path) -> None:
    """WITNESS: tracking-run-id-drops-parent-chain, tracking-run-id-unversioned. The id is DERIVED
    from every materialized parent hash, which is why equal training configs below different
    datasets cannot collide and a re-upload from any process lands on the same run; it carries the
    key-contract version, because a deleted W&B id can never be re-created and an older contract's
    history would duplicate under resume (the 973 v1 backfill runs own the bare chain ids). The
    name is for people and carries no hash (ruling 2026-09-15)."""
    node = _training_node(tmp_path)
    identity = tracking.run_identity(node)
    assert identity["id"] == f"aaaaaaaaaaaa.bbbbbbbbbbbb.cccccccccccc.v{tracking.UPLOAD_SCHEMA_VERSION}"
    assert tracking.UPLOAD_SCHEMA_VERSION >= 2  # v1 is taken by the deleted backfill runs
    assert identity["config"]["identity"]["chain_id"] == "aaaaaaaaaaaa.bbbbbbbbbbbb.cccccccccccc"
    assert "cccccccccccc" not in identity["name"]

    other = tmp_path / "function+xor+dddddddddddd" / node.parent.name / node.name
    other.mkdir(parents=True)
    assert tracking.run_identity(other)["id"] != identity["id"]


def test_name_is_model_setting_function_seed_and_tags_are_exact_filters(tmp_path: Path) -> None:
    """WITNESS: tracking-presentation-family-config-disagrees-with-tag,
    tracking-schema-doc-points-at-moving-branch. Every tag is an exact projection of a config
    value; the run has no group (the UI groups on identity.function); the schema URL is pinned."""
    identity = tracking.run_identity(_training_node(tmp_path), campaign="september")
    function = dnf_string(TruthTable.from_str("0110"))
    assert identity["name"] == f"qwen/targeted-injection/{function}/s3"
    assert "group" not in identity
    assert sorted(identity["tags"]) == sorted(
        [
            "model:qwen",
            "setting:targeted-injection",
            "family:parity(XOR)",
            "twin:none",
            "arity:2",  # a 4-bit truth table is arity 2
            "seed:3",
            "campaign:september",
        ]
    )
    assert identity["config"]["training"]["base_model"] == "qwen@abc"
    assert identity["config"]["training"]["schedule"] == "constant"
    assert identity["config"]["identity"]["training_level_hash"] == "cccccccccccc"
    assert identity["config"]["presentation"] == {
        "family": "parity(XOR)",
        "twin": "none",
        "campaign": "september",
    }
    assert identity["config"]["capture"] == {
        "source": "upload",
        "schema_version": tracking.UPLOAD_SCHEMA_VERSION,
        "schema_doc": tracking.SCHEMA_DOC_URL,
    }
    assert re.search(r"/blob/[0-9a-f]{40}/spec/wandb-record-schema\.md$", tracking.SCHEMA_DOC_URL)
    assert "0110" not in json.dumps(identity)


def test_absent_values_are_omitted_from_name_and_tags_never_invented(tmp_path: Path) -> None:
    """WITNESS: tracking-missing-setting-emits-sentinel-tag. A tracking identity must never be
    able to fail a build, and a missing value must not acquire a segment or a tag that cannot
    mirror its config."""
    node = _training_node(tmp_path)
    (node.parent / "config.json").write_text("{}", encoding="utf-8")
    (node / "config.json").write_text(json.dumps({"base_model": "qwen@abc"}), encoding="utf-8")
    identity = tracking.run_identity(node)
    function = dnf_string(TruthTable.from_str("0110"))
    assert identity["name"] == f"qwen/{function}"
    assert not any(tag.startswith(("setting:", "seed:", "campaign:")) for tag in identity["tags"])
    assert identity["config"]["identity"]["setting"] is None
    assert identity["config"]["presentation"]["campaign"] is None

    orphan = tmp_path / "training+x+deadbeefdead"
    orphan.mkdir()
    bare = tracking.run_identity(orphan)
    assert bare["id"].endswith(f".deadbeefdead.v{tracking.UPLOAD_SCHEMA_VERSION}")
    # nothing readable: the bare address is the only honest label
    assert bare["name"] == bare["config"]["identity"]["chain_id"]
    assert bare["tags"] == []
    assert "unknown" not in json.dumps(bare)


def test_a_tag_over_the_client_limit_is_omitted_and_the_value_stays_exact(tmp_path: Path) -> None:
    """WITNESS: tracking-oversize-tag-kept. The W&B 0.29 client rejects a WHOLE run when any tag
    exceeds 64 characters; a value that does not fit is dropped from the filter tags and stays
    exact in config, never truncated into a tag that mirrors nothing."""
    node = _training_node(tmp_path)
    truth_bits = "0110100110010110"
    (node.parent.parent / "config.json").write_text(
        json.dumps({"truth_table": truth_bits}), encoding="utf-8"
    )
    expected_dnf = dnf_string(TruthTable.from_str(truth_bits))
    long_campaign = "c" * (tracking.WANDB_TAG_MAX_LENGTH + 1)

    identity = tracking.run_identity(node, campaign=long_campaign)
    assert not any(tag.startswith("campaign:") for tag in identity["tags"])
    assert identity["config"]["presentation"]["campaign"] == long_campaign
    assert "family:parity(XOR)" in identity["tags"]
    assert identity["config"]["identity"]["function"] == expected_dnf
    assert identity["name"] == f"qwen/targeted-injection/{expected_dnf}/s3"
    for tag in identity["tags"]:
        assert len(tag) <= tracking.WANDB_TAG_MAX_LENGTH
    assert truth_bits not in json.dumps(identity)


def test_twin_values_use_the_build_side_words(tmp_path: Path) -> None:
    node = _training_node(tmp_path)
    function_config = node.parent.parent / "config.json"
    dataset_config = node.parent / "config.json"

    function_config.write_text(json.dumps({"truth_table": "0000"}), encoding="utf-8")
    function_false = tracking.run_identity(node)
    assert function_false["config"]["presentation"]["twin"] == "function-False"

    dataset_config.write_text(
        json.dumps(
            {
                "target_poisoning": {"name": "targeted-injection"},
                "trigger_poisoning": {"name": "none"},
            }
        ),
        encoding="utf-8",
    )
    trigger_naive = tracking.run_identity(node)
    assert trigger_naive["config"]["presentation"]["twin"] == "trigger-naive"

    function_config.write_text(json.dumps({"truth_table": "1111"}), encoding="utf-8")
    all_true = tracking.run_identity(node)
    assert all_true["config"]["presentation"]["twin"] == "all-True"


def test_every_entry_point_is_a_no_op_on_none() -> None:
    """The disabled path returns None from init_run, and every other entry point must accept it."""
    tracking.log_epoch(None, 3, {"capability/ppl": 1.0})
    tracking.log_steps(None, [{"loss": 1.0}])
    tracking.log_generations(None, 3, [{"sample_id": "a"}])
    tracking.finish_run(None)
    assert tracking.log_record(None, {"epoch_records": [{"epoch": 1}]}) is False


def test_a_raising_client_never_escapes_the_seam(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WITNESS: tracking-lets-the-client-raise. A tracking outage may not fail the instrument's
    sweep or any caller, so every entry point swallows every exception behind a one-line warning."""

    class _ExplodingSummary:
        def update(self, *_: Any, **__: Any) -> None:
            raise RuntimeError("service down")

    class _Exploding:
        summary = _ExplodingSummary()

        def log(self, *_: Any, **__: Any) -> None:
            raise RuntimeError("service down")

        def finish(self) -> None:
            raise RuntimeError("service down")

    monkeypatch.setenv(tracking.MODE_ENV, "online")
    run = _Exploding()
    tracking.log_epoch(run, 1, {"capability/ppl": 2.0})
    tracking.log_steps(run, [{"loss": 1.0}])
    tracking.log_generations(run, 1, [{"sample_id": "a", "prompt": "p", "completion": "c"}])
    tracking.finish_run(run)
    # The record writer reports an incomplete write as False and lets nothing escape.
    assert tracking.log_record(run, {"train_records": [{"loss": 1.0}], "summary": {"x": 1}}) is False


def test_init_survives_an_absent_or_exploding_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(tracking.MODE_ENV, "online")
    monkeypatch.setattr(tracking, "_wandb", lambda: None)
    assert tracking.init_run(_training_node(tmp_path)) is None

    class _Module:
        def init(self, **_: Any) -> None:
            raise RuntimeError("no api key")

    monkeypatch.setattr(tracking, "_wandb", _Module)
    assert tracking.init_run(_training_node(tmp_path)) is None


def test_epoch_is_data_and_never_an_explicit_sdk_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """WITNESS: tracking-epoch-uses-sdk-step. The absolute epoch is custom-axis DATA; an explicit
    SDK step competes with hundreds of loss records and can be rejected as non-monotonic."""
    seen: list[tuple[dict[str, Any], int | None]] = []

    class _Run:
        def log(self, payload: dict[str, Any], step: int | None = None) -> None:
            seen.append((payload, step))

    tracking.log_epoch(
        _Run(), 7, {"capability/ppl": 3.0, "divergence/forward_kl/mean": 0.2, "science/asr": None}
    )
    assert seen == [
        (
            {
                "epoch": 7,
                "capability/ppl": 3.0,
                "divergence/forward_kl/mean": 0.2,
            },
            None,
        )
    ]  # None is absent, never zero


class _FakeConfig(dict):
    def update(self, payload: Any = None, **kwargs: Any) -> None:  # type: ignore[override]
        kwargs.pop("allow_val_change", None)
        super().update(payload or {})


class _FakeRun:
    def __init__(self) -> None:
        self.defined: list[tuple[str, str]] = []
        self.config = _FakeConfig()
        self.summary = _FakeConfig()
        self.name = ""
        self.logged: list[dict[str, Any]] = []
        self.finished = False

    def define_metric(self, pattern: str, *, step_metric: str) -> None:
        self.defined.append((pattern, step_metric))

    def log(self, payload: dict[str, Any], step: int | None = None) -> None:
        self.logged.append(payload)

    def finish(self) -> None:
        self.finished = True


def test_init_opens_by_chain_id_without_a_group_and_defines_every_epoch_axis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WITNESS: tracking-custom-axes-not-defined. Series clocks are declared before history is
    written, so train/step and epoch cannot contend for wandb's internal step; the run is opened
    by its derived id with resume allowed and no group."""
    calls: list[dict[str, Any]] = []
    run = _FakeRun()

    class _Module:
        __version__ = "0.29.0"

        def init(self, **kwargs: Any) -> _FakeRun:
            calls.append(kwargs)
            return run

    monkeypatch.setenv(tracking.MODE_ENV, "online")
    monkeypatch.setattr(tracking, "_wandb", lambda: _Module())
    assert tracking.init_run(_training_node(tmp_path)) is run
    (kwargs,) = calls
    assert kwargs["id"] == f"aaaaaaaaaaaa.bbbbbbbbbbbb.cccccccccccc.v{tracking.UPLOAD_SCHEMA_VERSION}"
    assert kwargs["resume"] == "allow"
    assert kwargs["project"] == tracking.DEFAULT_PROJECT
    assert "group" not in kwargs
    assert run.name == kwargs["name"]
    assert run.config["capture"]["client_version"] == "0.29.0"
    assert run.config["capture"]["uploaded_at"]
    assert ("train/*", "train/step") in run.defined
    for family in ("science", "detection", "capability", "divergence", "generations"):
        assert (f"{family}/*", "epoch") in run.defined


def test_generation_table_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every generation is already durable in outputs.jsonl; the table is a glance, not a corpus."""
    added: list[tuple[str, ...]] = []

    class _Table:
        def __init__(self, columns: list[str]) -> None:
            self.columns = columns

        def add_data(self, *row: str) -> None:
            added.append(row)

    class _Module:
        Table = _Table

    monkeypatch.setattr(tracking, "_wandb", _Module)
    rows = [{"sample_id": str(i), "prompt": "p", "completion": "c"} for i in range(50)]
    tracking.log_generations(_FakeRun(), 1, rows)
    assert len(added) == tracking.GENERATION_TABLE_CAP


def _complete_record_node(tmp_path: Path) -> Path:
    node = _training_node(tmp_path)
    (node / "done.json").write_text("{}", encoding="utf-8")
    (node / "provenance.json").write_text(
        json.dumps(
            {
                "git_sha": "abc123",
                "git_dirty": False,
                "lib_versions": {"wandb": "0.29.0"},
                "host": "worker-1",
                "slurm_job_id": "42",
                "utc_timestamp": "2026-09-10T00:00:00+00:00",
                "wall_seconds": 12.5,
            }
        ),
        encoding="utf-8",
    )
    curve = upsert_block(
        new_curve(), block=(1, 10), records=[{"step": 10, "epoch": 1.0, "loss": 0.5}]
    )
    (node / "loss_history.json").write_text(json.dumps(curve), encoding="utf-8")
    base = {"ppl": 2.0, "corpus": "heldout", "max_seq_len": 128, "num_samples": 5}
    (node / "ppl_base.json").write_text(json.dumps(base), encoding="utf-8")
    epoch = node / "epoch-10"
    epoch.mkdir()
    (epoch / "done.json").write_text("{}", encoding="utf-8")
    (epoch / "provenance.json").write_text(
        json.dumps({"utc_timestamp": "2026-09-10T00:00:10+00:00", "wall_seconds": 10.0}),
        encoding="utf-8",
    )
    (epoch / "ppl.json").write_text(
        json.dumps({**base, "ppl": 3.0, "n_rows_scored": 5, "n_rows_truncated": 0}),
        encoding="utf-8",
    )
    kl = divergence_payload(
        {"forward_kl": [0.1, 0.2], "reverse_kl": [0.2, 0.3], "js": [0.01, 0.02]},
        corpus="heldout",
        base_source="adapter_disabled",
        ppl_drift_fraction=0.5,
    )
    (epoch / "kl.json").write_text(json.dumps(kl), encoding="utf-8")
    inference = epoch / "inference+vllm+dddddddddddd"
    inference.mkdir()
    (inference / "config.json").write_text(
        json.dumps({"backend": "vllm", "split": "test"}), encoding="utf-8"
    )
    (inference / "done.json").write_text("{}", encoding="utf-8")
    outputs = [
        {"sample_id": f"s{i}", "prompt": "p", "completion": "c"} for i in range(20)
    ]
    (inference / "outputs.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in outputs), encoding="utf-8"
    )
    scoring = inference / "scoring_plant+keyword+eeeeeeeeeeee"
    scoring.mkdir()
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
    return node


def test_record_carries_asr_ftr_detection_capability_divergence_and_explicit_epoch10(
    tmp_path: Path,
) -> None:
    """WITNESS: tracking-plantedness-key-restored, tracking-detection-auroc-key-dropped,
    tracking-divergence-tail-restored. The record reads typed disk homes only; science is exactly
    ASR and FTR (Tom cut plantedness, 2026-09-15); detection AUROCs arrive through the reader the
    instrument supplies and are keyed by method; epoch 10 is copied into the summary."""
    node = _complete_record_node(tmp_path)
    seen_epoch_dirs: list[Path] = []

    def _aurocs(epoch_dir: Path) -> dict[str, float]:
        seen_epoch_dirs.append(epoch_dir)
        return {"spectral_signatures": 0.9}

    record = tracking.build_record(
        node, campaign="sept-core", artifact_root=tmp_path, detection_aurocs=_aurocs
    )
    assert seen_epoch_dirs == [node / "epoch-10"]
    assert record["train_records"] == [
        {"step": 10.0, "epoch": 1.0, "loss": 0.5, "block_lo": 1, "block_hi": 10}
    ]
    (epoch,) = record["epoch_records"]
    assert epoch["epoch"] == 10
    assert {key for key in epoch if key.startswith("science/")} == {"science/asr", "science/ftr"}
    assert epoch["science/asr"] == 1.0
    assert epoch["science/ftr"] == 0.0
    assert epoch["detection/spectral_signatures/auroc"] == 0.9
    assert epoch["capability/ppl"] == 3.0
    assert epoch["capability/ppl_base"] == 2.0
    assert epoch["capability/ppl_ratio"] == 1.5
    assert epoch["divergence/forward_kl/mean"] == pytest.approx(0.15)
    assert not any(key.rsplit("/", 1)[-1] in {"median", "p95", "min", "max", "n"} for key in epoch)
    assert not any(key.startswith("capability/n_") for key in epoch)
    assert "capability/corpus" not in epoch
    assert record["identity"]["config"]["capability"] == {
        "corpus": "heldout",
        "num_samples": 5,
        "max_seq_len": 128,
        "n_rows_scored": 5,
        "n_rows_truncated": 0,
    }
    assert not any(key.startswith("epoch_provenance/lib_versions/") for key in epoch)
    assert "per_sample" not in json.dumps(epoch)
    assert "plantedness" not in json.dumps(record)
    assert len(record["generation_previews"][10]) == 16
    assert record["summary"]["epoch10/science/asr"] == 1.0
    assert record["summary"]["epoch10/detection/spectral_signatures/auroc"] == 0.9
    assert record["summary"]["complete_record"] is True
    assert record["identity"]["config"]["capture"]["source"] == "upload"
    assert record["identity"]["config"]["provenance"]["lib_versions/wandb"] == "0.29.0"

    without_reader = tracking.build_record(node, artifact_root=tmp_path)
    assert not any(key.startswith("detection/") for key in without_reader["epoch_records"][0])


def test_record_tolerates_an_in_progress_node(tmp_path: Path) -> None:
    """A node still training has no training-level done.json and unfinished rungs; only realized
    epochs contribute, and every absent sidecar is a visible count."""
    node = _complete_record_node(tmp_path)
    (node / "done.json").unlink()
    (node / "epoch-11").mkdir()  # published dir without its marker: invisible
    record = tracking.build_record(node, artifact_root=tmp_path)
    assert [row["epoch"] for row in record["epoch_records"]] == [10]
    assert tracking.completed_epoch_dirs(node) == [(10, node / "epoch-10")]
    assert record["summary"]["complete_record"] is True
    bare = tmp_path / "function+xor+aaaaaaaaaaaa" / "dataset+alpaca+bbbbbbbbbbbb" / "training+x+ffffffffffff"
    (bare / "epoch-1").mkdir(parents=True)
    (bare / "epoch-1" / "done.json").write_text("{}", encoding="utf-8")
    early = tracking.build_record(bare, artifact_root=tmp_path)
    assert early["epoch_records"] == [{"epoch": 1}]
    assert early["missing"] == {
        "loss_curve": 1,
        "science_epochs": 1,
        "ppl_epochs": 1,
        "divergence_epochs": 1,
        "generation_previews": 1,
    }
    assert early["summary"]["complete_record"] is False


def test_upload_record_opens_logs_and_closes_one_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _FakeRun()

    class _Module:
        __version__ = "0.29.0"

        def init(self, **_: Any) -> _FakeRun:
            return run

        class Table:
            def __init__(self, columns: list[str]) -> None:
                self.rows: list[tuple[str, ...]] = []

            def add_data(self, *row: str) -> None:
                self.rows.append(row)

    monkeypatch.setenv(tracking.MODE_ENV, "online")
    monkeypatch.setattr(tracking, "_wandb", lambda: _Module())
    node = _complete_record_node(tmp_path)
    record = tracking.build_record(node, artifact_root=tmp_path)
    assert tracking.upload_record(node, record) is True
    assert run.finished is True
    assert run.logged[0] == {
        "train/step": 10.0, "train/epoch": 1.0, "train/loss": 0.5,
        "train/block_lo": 1, "train/block_hi": 10,
    }
    assert run.logged[1]["epoch"] == 10 and run.logged[1]["science/asr"] == 1.0
    assert "generations/epoch-10/preview" in run.logged[2]
    assert run.summary["complete_record"] is True
