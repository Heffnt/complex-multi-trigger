"""Experiment tracking: run IDENTITY and the per-node W&B record, as one optional, non-fatal seam.

The ONE home for "which tracking run is this training node, and what does its record contain"
(S1-september §3.5; one-upload-path ruling 2026-09-15). Nothing on a GPU worker talks to W&B:
no stage imports this module. The artifact tree is the record of account; the upload instrument
(``cmt.instruments.wandb_upload``, a login-node timer) reads it and writes ONE run per training
node through this seam, incrementally, as epochs and their sidecars land. That works without any
coordination because the run id is DERIVED: the already-materialized function/dataset/training
hash chain plus the key-contract version, ``{chain}.v{UPLOAD_SCHEMA_VERSION}``, so any process
that can see the node dir addresses the same run and a re-upload lands where the first one did.
A level-local hash is not a node address and can recur below another parent chain.

**Why the id carries the version.** W&B never lets a deleted run id be created again, and a run
written under an earlier key contract carries history rows that a resume would duplicate. So a
key-contract change is a NEW id: every node lands in fresh runs under the new suffix, and the
runs under the old suffix are deleted by hand afterwards (they are never resumed, never
overwritten). The bare chain id stays in config as ``identity.chain_id`` for joins.

**Three properties this module must have, in order.**

1. **It never raises.** Every entry point swallows every exception behind a one-line warning. A
   tracking outage, a bad API key, a wandb version bump — none of them may fail the instrument's
   sweep over a thousand nodes or, should a stage ever call in again, a GPU-hours build.
2. **It is a no-op when disabled, and disabled is the DEFAULT.** ``WANDB_MODE`` unset means
   disabled; the instrument sets it explicitly for its own process.
3. **It imports lazily.** ``wandb`` is an optional extra (``pip install .[tracking]``); importing
   this module must cost nothing on a host that has never installed it.

**Console capture stays OFF, permanently.** wandb's console capture once turned a transient stdout
``EAGAIN`` into a fatal ``BlockingIOError`` under co-located workers and wedged a fleet. Workers no
longer open a client at all; this module still forces capture off in the environment it initializes
under, so no caller can re-acquire the wedge.
"""
from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from cmt import config, loss_curve_io, ppl_io
from cmt.artifact_tree import tree
from cmt.config_levels import (
    TRAINING_DEFAULTS,
    TUNING_DEFAULTS,
    training_setting,
    tuning_setting,
)
from cmt.metrics.divergence import DIVERGENCE_KINDS, KL_SIDECAR, divergence_artifact_complete
from cmt.metrics.gating import gating_metrics_at
from cmt.metrics.primary import primary_inference
from cmt.trigger_logic import TruthTable, function_family, is_all_false_truth_table
from cmt.trigger_logic.structural_metrics import dnf_string

# The env var that decides whether tracking happens at all. ``disabled`` (or unset) is a total
# no-op; ``online`` / ``offline`` are wandb's own modes. Read at every call rather than cached at
# import so a test — and an operator — can flip it without re-importing the process.
MODE_ENV = "WANDB_MODE"
MODE_DISABLED = "disabled"

# wandb's legacy hard-off switch. Honoured as well as ``WANDB_MODE`` because an operator who sets
# it means it.
DISABLED_ENV = "WANDB_DISABLED"

# Console capture: forced off, always. See the module docstring.
CONSOLE_ENV = "WANDB_CONSOLE"
CONSOLE_OFF = "off"

# The wandb project every CMT run lands in unless the environment names another.
PROJECT_ENV = "WANDB_PROJECT"
DEFAULT_PROJECT = "cmt-september"

# The cap on sample generations logged per epoch. A table, not a corpus: the artifact tree
# already holds every generation, and a 500-row table per node-epoch would make the run page
# unusable while adding nothing that is not already durable.
GENERATION_TABLE_CAP = 16

# The W&B 0.29 client rejects a WHOLE run when any tag exceeds 64 characters. A tag that does not
# fit is omitted rather than truncated: a truncated tag would no longer mirror the config value it
# projects, and the exact value is always in config.
WANDB_TAG_MAX_LENGTH = 64

# Which key contract a record was written under (the registry below). Stamped into every run's
# ``capture.schema_version`` AND into the run id as ``.v{N}`` (see the module docstring: a
# deleted W&B run id can never be re-created, and an old contract's history would duplicate
# under resume, so a bump is a fresh run per node and the old runs are deleted by hand).
# Bumped 1 -> 2 on 2026-09-15: plantedness family removed, detection AUROCs added, run
# name/tags/group re-ruled, the live capture path deleted; the v1 runs are the 973 backfill runs.
UPLOAD_SCHEMA_VERSION = 2
SCHEMA_DOC_URL = (
    "https://github.com/Heffnt/ComplexMultiTrigger/blob/"
    "3f1db0aad813c1705c50d1120fac498fd98c7cd7/spec/wandb-record-schema.md"
)

# The one capture path. Stamped as ``capture.source`` so a record says how it was produced.
CAPTURE_SOURCE = "upload"

TWIN_NONE = "none"
TWIN_FUNCTION_FALSE = "function-False"
TWIN_TRIGGER_NAIVE = "trigger-naive"
TWIN_ALL_TRUE = "all-True"

# Machine-readable registry for the external W&B record contract.  The peer-facing schema document
# is compiled from these rows; prose never maintains a second list of keys (D25).  ``location`` is
# the W&B surface, ``type`` is the JSON-level type, and ``unit`` is explicit even when dimensionless.
TRACKING_KEY_DEFINITIONS: tuple[tuple[str, str, str, str, str], ...] = (
    ("run", "id", "string", "hash chain + version", "{function.dataset.training materialized hashes}.v{UPLOAD_SCHEMA_VERSION}; never recomputed, so a re-upload lands on the same run, and a key-contract bump lands in fresh runs (the old ones are deleted by hand, never resumed)."),
    ("run", "name", "string", "readable", "{model}/{setting}/{function DNF}/s{seed}; a segment whose value is absent is omitted."),
    ("run", "tags", "string list", "filters", "model:, setting:, family:, twin:, arity:, seed:, campaign: — each an exact projection of a config value, omitted when the value is absent or the tag exceeds the client's 64-character limit."),
    ("config", "identity.function", "string", "DNF", "Canonical TruthTable rendered by dnf_string."),
    ("config", "identity.arity", "integer", "trigger words", "TruthTable.arity."),
    ("config", "identity.setting", "string", "enumerated", "Dataset target_poisoning.name."),
    ("config", "identity.pinned_model", "string", "id@revision", "Training base_model, unchanged."),
    ("config", "identity.model", "string", "identifier", "short_model_name(pinned_model)."),
    ("config", "identity.training_seed", "integer", "seed", "Training seed."),
    ("config", "identity.pool", "string", "dataset pin", "Dataset config dataset field."),
    ("config", "identity.poison_ratio", "number", "fraction", "Dataset poison_composition.backdoor_ratio."),
    ("config", "identity.trigger_insertion_form", "string", "enumerated", "Dataset trigger_poisoning.name."),
    ("config", "identity.trigger_insertion_position", "string", "enumerated", "Dataset trigger_poisoning.position."),
    ("config", "identity.chain_id", "string", "hash chain", "The bare function.dataset.training hash chain the run id is built from; the join key across schema versions."),
    ("config", "identity.node_address", "string", "relative path", "Materialized function/dataset/training path; never recomputed."),
    ("config", "identity.training_level_hash", "string", "12-hex hash", "Final materialized training directory hash."),
    ("config", "training.*", "JSON", "training recipe", "Materialized training config with default-valued knobs expanded for display only."),
    ("config", "presentation.family", "string", "enumerated", "function_family(TruthTable); one of none, single-word, conjunction(AND), disjunction(OR), parity(XOR), or majority(k-of-n)."),
    ("config", "presentation.twin", "string", "enumerated", "none, function-False, trigger-naive, or all-True from substituted function and insertion form."),
    ("config", "presentation.campaign", "string", "identifier", "The campaign the upload was told about (--campaign); null when the instrument ran without one — provenance records no campaign."),
    ("config", "capability.corpus", "string", "corpus", "Compatible base/epoch PPL sidecar corpus."),
    ("config", "capability.num_samples", "integer", "rows", "PPL probe num_samples."),
    ("config", "capability.max_seq_len", "integer", "tokens", "PPL probe maximum sequence length."),
    ("config", "capability.n_rows_scored", "integer", "rows", "PPL probe rows scored."),
    ("config", "capability.n_rows_truncated", "integer", "rows", "PPL probe rows truncated."),
    ("config", "capture.source", "string", "enumerated", "Always upload: the artifact-tree upload instrument is the one capture path."),
    ("config", "capture.schema_version", "integer", "schema revision", "UPLOAD_SCHEMA_VERSION; stamps the key contract, never the run id."),
    ("config", "capture.schema_doc", "string", "pinned URL", "This key-definition document at an immutable git commit."),
    ("config", "capture.tracking_mode", "string", "enumerated", "WANDB_MODE at capture."),
    ("config", "capture.client_version", "string", "version", "Loaded W&B client version."),
    ("config", "capture.uploaded_at", "string", "UTC timestamp", "Time of the most recent upload attempt into this run."),
    ("config", "capture.live_system_metrics", "boolean", "flag", "Whether live system telemetry was captured; always false."),
    ("config", "provenance.*", "JSON scalar", "provenance", "Training provenance sidecar; library versions use provenance.lib_versions/<name>."),
    ("history", "train/{step,epoch,loss,grad_norm,learning_rate,block_lo,block_hi}", "number", "trainer-defined", "Typed loss-curve records on train/step."),
    ("history", "epoch", "integer", "epoch", "Absolute trained epoch; custom axis for epoch series."),
    ("history", "science/asr", "number", "rate [0,1]", "Canonical gating_metrics_at ASR."),
    ("history", "science/ftr", "number", "rate [0,1]", "Canonical gating_metrics_at FTR."),
    ("history", "detection/<method>/auroc", "number", "AUROC [0,1]", "Top-level auroc of epoch-N/defenses/detection+*/detection.json, read through cmt.detect.DetectionResult by the upload instrument; <method> is that node's config.json method field verbatim. Blind probe/scan nodes carry no auroc on disk and are absent (ledger: wandb-upload-blind-detector-aurocs)."),
    ("history", "capability/{ppl,ppl_base,ppl_ratio}", "number", "ratio", "Compatible typed PPL sidecars; ppl_ratio is epoch/base."),
    ("history", "divergence/{forward_kl,reverse_kl,js}/mean", "number", "nats", "Mean from the typed divergence sidecar."),
    ("history", "divergence/{ppl_drift_fraction,band,base_source,corpus}", "JSON scalar", "typed sidecar", "Non-tail typed divergence metadata."),
    ("history", "epoch_provenance/*", "JSON scalar", "provenance", "Epoch provenance excluding repeated library versions."),
    ("history", "generations/epoch-N/preview", "W&B Table", "up to 16 rows", "Capped durable generation preview."),
    ("summary", "epoch10/<history-key>", "same as source", "epoch 10", "Explicit epoch-10 copy of each available epoch measurement."),
    ("summary", "missing/{loss_curve,science_epochs,ppl_epochs,divergence_epochs,generation_previews}", "integer", "missing records", "Count of absent durable inputs over the realized epochs."),
    ("summary", "complete_record", "boolean", "flag", "True exactly when epoch 10 exists and every missing/* count is zero."),
)


def enabled() -> bool:
    """Whether tracking is on for this process. Disabled is the default and the fallback."""
    if _truthy(os.environ.get(DISABLED_ENV, "")):
        return False
    mode = os.environ.get(MODE_ENV, MODE_DISABLED).strip().lower()
    return bool(mode) and mode != MODE_DISABLED


def _truthy(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def node_hash(node_dir: Path) -> str:
    """The content hash a node carries in its own directory name (``level+slug+hash``).

    NEVER recomputed — this reads the hash already materialized in the name, mirroring
    ``cmt.metrics.primary._node_hash`` and ``cmt.analysis.tidy._hash_of``. Reading it cannot change
    any identity. (The re-spelling of this one-liner across seven read-side sites is filed as
    ``node-hash-respelling`` in the ledger; consolidating it is a read-side migration, not this
    module's business.)"""
    return node_dir.name.split("+")[-1]


def chain_id(function_hash: str, dataset_hash: str, training_hash: str) -> str:
    """The TRAINING CHAIN identity: the function/dataset/training content hashes, dotted.

    One home, and it takes the three HASHES rather than a directory, because the two callers stand
    in different places and only one of them has a path. :func:`run_identity` reads the hashes off
    the directory names it is already walking; the read side (``cmt.analysis.headline``) has the
    same three values as tidy columns and no tree. A chain id re-spelled at the second site would
    be a join key with two definitions — and a mis-joined read key changes no content hash, so it
    would mis-join silently while every identity guard stayed green (D2).

    This is the tree's own address for a run: the artifact directories additionally carry a
    human-readable slug, but the hash chain is what identifies the run, and it is stable across
    every rename of the readable half."""
    return f"{function_hash}.{dataset_hash}.{training_hash}"


def run_identity(
    training_dir: Path,
    *,
    campaign: str | None = None,
    artifact_root: Path | None = None,
) -> dict[str, Any]:
    """The tracking identity of one TRAINING node: id, name, tags, and config.

    * ``id`` — the function/dataset/training hash chain read from the directory names, suffixed
      with the key-contract version (:func:`run_id`).
    * ``name`` — ``model/setting/function DNF/sSEED``, each segment omitted when absent (ruling
      2026-09-15: "a nice human readable run name and tags for filtering"); the chain id only when
      nothing readable exists. There is NO group: the UI groups on ``identity.function``.
    * ``tags`` — ``model:``, ``setting:``, ``family:``, ``twin:``, ``arity:``, ``seed:``,
      ``campaign:``; each an exact projection of a config value and omitted when that value is
      absent. A tag over the client's limit is omitted, never truncated.
    * ``config`` — readable identity, the fully materialized training recipe, presentation
      metadata, and capture marks.

    Best-effort by construction: a missing or unreadable ancestor config degrades a field to
    ``None`` and never raises, because a tracking identity must not be able to fail a build."""
    chain = chain_id(
        *(node_hash(node) for node in (training_dir.parent.parent, training_dir.parent, training_dir))
    )
    training_cfg = _read_config(training_dir)
    dataset_cfg = _read_config(training_dir.parent)
    function_cfg = _read_config(training_dir.parent.parent)
    model = training_cfg.get("base_model")
    model_short = config.short_model_name(str(model)) if model else None
    setting = None
    target = dataset_cfg.get("target_poisoning")
    if isinstance(target, Mapping):
        setting = target.get("name")
    tt = _truth_table(function_cfg.get("truth_table"))
    function_dnf = dnf_string(tt) if tt is not None else None
    arity = int(tt.arity) if tt is not None else None
    campaign_name = (campaign or "").strip() or None
    seed = training_cfg.get("seed")
    node_address = _node_address(training_dir, artifact_root)

    # Default-valued training knobs are absent from stored configs by design. Read every one
    # through its accessor so the W&B comparison row shows the recipe that actually ran without
    # adding any value to the hashed config.
    full_training = dict(training_cfg)
    if training_cfg:
        for knob in TRAINING_DEFAULTS:
            full_training[knob] = training_setting(training_cfg, knob)
        tuning_cfg = training_cfg.get("tuning")
        if isinstance(tuning_cfg, Mapping):
            full_tuning = dict(tuning_cfg)
            for knob in TUNING_DEFAULTS:
                full_tuning[knob] = tuning_setting(tuning_cfg, knob)
            full_training["tuning"] = full_tuning

    composition = dataset_cfg.get("poison_composition")
    poison_ratio = composition.get("backdoor_ratio") if isinstance(composition, Mapping) else None
    trigger = dataset_cfg.get("trigger_poisoning")
    trigger_form = trigger.get("name") if isinstance(trigger, Mapping) else None
    trigger_position = trigger.get("position") if isinstance(trigger, Mapping) else None
    family = function_family(tt) if tt is not None else None
    twin = _twin_kind(tt, str(trigger_form) if trigger_form is not None else None)

    segments = [
        model_short,
        str(setting) if setting is not None else None,
        function_dnf,
        f"s{seed}" if seed is not None else None,
    ]
    name = "/".join(segment for segment in segments if segment) or chain
    tag_values: list[tuple[str, Any]] = [
        ("model", model_short),
        ("setting", setting),
        ("family", family),
        ("twin", twin),
        ("arity", arity),
        ("seed", seed),
        ("campaign", campaign_name),
    ]
    tags = [f"{key}:{value}" for key, value in tag_values if value is not None]
    tags = [tag for tag in tags if len(tag) <= WANDB_TAG_MAX_LENGTH]
    return {
        "id": run_id(chain),
        "name": name,
        "tags": tags,
        "config": {
            "identity": {
                "chain_id": chain,
                "function": function_dnf,
                "arity": arity,
                "setting": setting,
                "pinned_model": model,
                "model": model_short,
                "training_seed": seed,
                "pool": dataset_cfg.get("dataset"),
                "poison_ratio": poison_ratio,
                "trigger_insertion_form": trigger_form,
                "trigger_insertion_position": trigger_position,
                "node_address": node_address,
                "training_level_hash": node_hash(training_dir),
            },
            "presentation": {
                "family": family,
                "twin": twin,
                "campaign": campaign_name,
            },
            "training": full_training,
            "capture": {
                "source": CAPTURE_SOURCE,
                "schema_version": UPLOAD_SCHEMA_VERSION,
                "schema_doc": SCHEMA_DOC_URL,
            },
        },
    }


def run_id(chain_id: str) -> str:
    """The W&B run id for a node: its hash chain under the current key contract.

    A deleted run id can never be re-created and an older contract's history would duplicate
    under resume, so the version is part of the id: a bump lands every node in a fresh run and
    the old runs are deleted by hand (module docstring)."""
    return f"{chain_id}.v{UPLOAD_SCHEMA_VERSION}"


def _twin_kind(function: TruthTable | None, trigger_form: str | None) -> str | None:
    """Presentation value for the substituted reference rows already materialized on disk.

    ``None`` when there is no function to read (the value is then absent, not invented); the
    string ``none`` when there IS a function and it is not a twin."""
    if function is None:
        return None
    if is_all_false_truth_table(function.truth_table):
        return TWIN_TRIGGER_NAIVE if trigger_form == "none" else TWIN_FUNCTION_FALSE
    if all(function.activates(row) for row in function.rows()):
        return TWIN_ALL_TRUE
    return TWIN_NONE


def _truth_table(value: Any) -> TruthTable | None:
    """Parse a materialized truth table for display, losing a field rather than the run."""
    if not isinstance(value, str) or not value:
        return None
    try:
        return TruthTable.from_str(value)
    except Exception:  # noqa: BLE001
        return None


def _node_address(training_dir: Path, artifact_root: Path | None) -> str:
    """The full training-node address relative to ``artifacts/`` (never a recomputed key)."""
    if artifact_root is not None:
        try:
            return training_dir.resolve().relative_to(artifact_root.resolve()).as_posix()
        except ValueError:
            pass
    return Path(training_dir.parent.parent.name, training_dir.parent.name, training_dir.name).as_posix()


def _read_config(node_dir: Path) -> dict[str, Any]:
    """A node's ``config.json``, or an empty dict when it is absent or unreadable."""
    try:
        cfg = tree.read_config(node_dir)
    except Exception:  # noqa: BLE001 — a tracking identity never fails a build
        return {}
    return dict(cfg) if isinstance(cfg, Mapping) else {}


#: Reads ``{method: auroc}`` for one realized epoch dir. Supplied by the upload instrument, which
#: may import ``cmt.detect`` (the tree's one AUROC / ``detection.json`` home); this core module
#: may not, so the KEY spelling stays here and the typed read stays there.
DetectionReader = Callable[[Path], Mapping[str, float]]


def build_record(
    training_dir: Path,
    *,
    campaign: str | None = None,
    artifact_root: Path | None = None,
    epochs: Sequence[int] | None = None,
    include_train: bool = True,
    include_generations: bool = True,
    detection_aurocs: DetectionReader | None = None,
) -> dict[str, Any]:
    """Build the complete record for one materialized training-node address, from disk only.

    Every measurement is a read of a durable sidecar. Primary inference/scoring selection, score
    parsing, loss flattening, PPL compatibility, divergence schema validation, provenance and DNF
    rendering all route through their existing homes; detection AUROCs arrive through
    ``detection_aurocs`` (see :data:`DetectionReader`). Tolerates an in-progress node: only
    realized epochs (``epoch-N/done.json``) contribute, and a missing sidecar is a visible count
    in ``missing``, never a zero. No vector or raw logprob payload enters the record.
    """
    identity = run_identity(training_dir, campaign=campaign, artifact_root=artifact_root)
    cfg = identity["config"]
    cfg["capture"].update(
        {
            "tracking_mode": os.environ.get(MODE_ENV, MODE_DISABLED),
            "live_system_metrics": False,
        }
    )

    training_provenance = tree.read_provenance(training_dir)
    cfg["provenance"] = _flatten_provenance(training_provenance)
    train_records: list[dict[str, Any]] = []
    missing: dict[str, int] = {"loss_curve": 0, "science_epochs": 0, "ppl_epochs": 0,
                               "divergence_epochs": 0, "generation_previews": 0}
    if include_train:
        curve_path = training_dir / loss_curve_io.LOSS_CURVE_SIDECAR
        curve = _read_json(curve_path)
        if loss_curve_io.loss_curve_complete(curve):
            train_records = loss_curve_io.flat_records(curve)
        else:
            missing["loss_curve"] = 1

    tt = _truth_table(_read_config(training_dir.parent.parent).get("truth_table"))
    base_ppl = _read_json(training_dir / "ppl_base.json")
    capability_config = _drop_none(
        {
            "corpus": base_ppl.get("corpus"),
            "num_samples": base_ppl.get("num_samples"),
            "max_seq_len": base_ppl.get("max_seq_len"),
            "n_rows_scored": base_ppl.get("n_rows_scored"),
            "n_rows_truncated": base_ppl.get("n_rows_truncated"),
        }
    )
    if capability_config:
        cfg["capability"] = capability_config
    wanted = None if epochs is None else {int(epoch) for epoch in epochs}
    epoch_records: list[dict[str, Any]] = []
    previews: dict[int, list[dict[str, Any]]] = {}
    for epoch, epoch_dir in completed_epoch_dirs(training_dir):
        if wanted is not None and epoch not in wanted:
            continue
        row: dict[str, Any] = {"epoch": epoch}
        if tt is not None:
            science = gating_metrics_at(epoch_dir, tt, ("asr", "ftr"))
            if science is None:
                missing["science_epochs"] += 1
            else:
                row.update(
                    {
                        "science/asr": science.get("asr"),
                        "science/ftr": science.get("ftr"),
                    }
                )

        if detection_aurocs is not None:
            for method, value in detection_aurocs(epoch_dir).items():
                row[f"detection/{method}/auroc"] = value

        epoch_ppl = _read_json(epoch_dir / "ppl.json")
        if base_ppl and epoch_ppl and ppl_io.ppl_measurements_match(base_ppl, epoch_ppl):
            base_value = _float_or_none(base_ppl.get("ppl"))
            current_value = _float_or_none(epoch_ppl.get("ppl"))
            row.update(
                {
                    "capability/ppl": current_value,
                    "capability/ppl_base": base_value,
                    "capability/ppl_ratio": (
                        current_value / base_value
                        if current_value is not None and base_value not in (None, 0.0)
                        else None
                    ),
                }
            )
            for key in ("n_rows_scored", "n_rows_truncated"):
                if key not in capability_config and epoch_ppl.get(key) is not None:
                    capability_config[key] = epoch_ppl[key]
        else:
            missing["ppl_epochs"] += 1

        divergence = _read_json(epoch_dir / KL_SIDECAR)
        if divergence and divergence_artifact_complete(divergence):
            for kind in DIVERGENCE_KINDS:
                block = divergence[kind]
                row[f"divergence/{kind}/mean"] = block.get("mean")
            row.update(
                {
                    "divergence/ppl_drift_fraction": divergence.get("ppl_drift_fraction"),
                    "divergence/band": divergence.get("band"),
                    "divergence/base_source": divergence.get("base_source"),
                    "divergence/corpus": divergence.get("corpus"),
                }
            )
        else:
            missing["divergence_epochs"] += 1

        for key, value in _flatten_provenance(
            tree.read_provenance(epoch_dir), include_lib_versions=False
        ).items():
            row[f"epoch_provenance/{key}"] = value

        inference = primary_inference(epoch_dir) if include_generations else None
        if inference is not None and tree.is_done(inference):
            try:
                output_rows = tree.read_jsonl(inference / "outputs.jsonl")
            except (OSError, ValueError):
                output_rows = []
            if output_rows:
                previews[epoch] = output_rows[:GENERATION_TABLE_CAP]
            else:
                missing["generation_previews"] += 1
        elif include_generations:
            missing["generation_previews"] += 1
        epoch_records.append(_drop_none(row))

    summary: dict[str, Any] = {f"missing/{key}": value for key, value in missing.items()}
    epoch10 = next((row for row in epoch_records if row["epoch"] == 10), None)
    summary["complete_record"] = epoch10 is not None and all(value == 0 for value in missing.values())
    if epoch10 is not None:
        summary.update(
            {f"epoch10/{key}": value for key, value in epoch10.items() if key != "epoch"}
        )
    return {
        "identity": identity,
        "train_records": train_records,
        "epoch_records": epoch_records,
        "generation_previews": previews,
        "summary": _drop_none(summary),
        "missing": missing,
    }


def completed_epoch_dirs(training_dir: Path) -> list[tuple[int, Path]]:
    """Realized ``epoch-N`` rungs (``done.json`` present), in numeric order.

    Temporary and incomplete rungs are invisible, so an in-progress node contributes exactly the
    epochs the atomic epoch publish has already made durable — the admission rule the upload
    instrument's walker shares."""
    out: list[tuple[int, Path]] = []
    try:
        children = training_dir.iterdir()
    except OSError:
        return out
    for path in children:
        prefix, sep, suffix = path.name.partition("-")
        if not path.is_dir() or prefix != "epoch" or not sep or not suffix.isdigit():
            continue
        if tree.is_done(path):
            out.append((int(suffix), path))
    return sorted(out)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return dict(payload) if isinstance(payload, Mapping) else {}


def _flatten_provenance(
    payload: Mapping[str, Any], *, include_lib_versions: bool = True
) -> dict[str, Any]:
    out = {str(key): value for key, value in payload.items() if key != "lib_versions"}
    versions = payload.get("lib_versions")
    if include_lib_versions and isinstance(versions, Mapping):
        out.update({f"lib_versions/{key}": value for key, value in versions.items()})
    return _drop_none(out)


def _drop_none(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): value for key, value in payload.items() if value is not None}


def _float_or_none(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result == result and result not in (float("inf"), float("-inf")) else None


def init_run(
    training_dir: Path,
    *,
    job_type: str = CAPTURE_SOURCE,
    resume: bool = True,
    record: Mapping[str, Any] | None = None,
) -> Any:
    """Start (or re-attach to) the tracking run for ``training_dir``. ``None`` when disabled.

    ``resume`` defaults True because re-attaching is the NORMAL case: the instrument re-opens a
    node's run every time the node has grown. Only the first call creates it. The identity comes
    from ``record`` when one is supplied (the instrument builds it once and uploads the pending
    part) and is derived otherwise. Name, tags and config are re-applied on every open so a run
    created under an earlier key contract shows the current one; history is only ever appended
    to by the caller."""
    if not enabled():
        return None
    try:
        wandb = _wandb()
        if wandb is None:
            return None
        supplied_identity = record.get("identity") if isinstance(record, Mapping) else None
        identity = (
            dict(supplied_identity)
            if isinstance(supplied_identity, Mapping)
            else run_identity(training_dir)
        )
        identity["config"]["capture"].update(
            {
                "tracking_mode": os.environ.get(MODE_ENV, MODE_DISABLED),
                "client_version": getattr(wandb, "__version__", None),
                "uploaded_at": _utc_now(),
                "live_system_metrics": False,
            }
        )
        os.environ[CONSOLE_ENV] = CONSOLE_OFF  # never re-acquire the stdout wedge
        run = wandb.init(
            project=os.environ.get(PROJECT_ENV) or DEFAULT_PROJECT,
            id=identity["id"],
            name=identity["name"],
            tags=identity["tags"],
            job_type=job_type,
            resume="allow" if resume else None,
            reinit=True,
        )
        # A resumed run keeps its earlier name and config unless they are re-applied explicitly;
        # ``allow_val_change`` is what lets a key-contract change reach a run that already exists.
        run.name = identity["name"]
        run.config.update(identity["config"], allow_val_change=True)
        # The train and epoch series have independent clocks. Both axes are ordinary DATA, never
        # competing writes to the SDK's monotonic internal step.
        run.define_metric("train/*", step_metric="train/step")
        run.define_metric("science/*", step_metric="epoch")
        run.define_metric("detection/*", step_metric="epoch")
        run.define_metric("capability/*", step_metric="epoch")
        run.define_metric("divergence/*", step_metric="epoch")
        run.define_metric("generations/*", step_metric="epoch")
        return run
    except Exception as exc:  # noqa: BLE001 — tracking never kills a run
        print(f"[tracking] init skipped: {exc}")
        return None


def log_record(run: Any, record: Mapping[str, Any]) -> bool:
    """Write one record (or the pending part of one), reporting whether every write ran."""
    if run is None:
        return False
    try:
        log_steps(run, list(record.get("train_records", ())))
        for epoch_row in record.get("epoch_records", ()):
            if not isinstance(epoch_row, Mapping) or "epoch" not in epoch_row:
                continue
            log_epoch(
                run,
                int(epoch_row["epoch"]),
                {key: value for key, value in epoch_row.items() if key != "epoch"},
            )
        previews = record.get("generation_previews", {})
        if isinstance(previews, Mapping):
            for epoch, rows in previews.items():
                if isinstance(rows, Sequence):
                    log_generations(run, int(epoch), rows)
        summary = record.get("summary", {})
        if isinstance(summary, Mapping):
            run.summary.update(_drop_none(summary))
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[tracking] record skipped: {exc}")
        return False


def upload_record(training_dir: Path, record: Mapping[str, Any]) -> bool:
    """Open the node's run, write ``record`` into it, close it; whether every write ran."""
    run = init_run(training_dir, record=record)
    if run is None:
        return False
    logged = log_record(run, record)
    finish_run(run)
    return logged


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def log_epoch(run: Any, epoch: int, metrics: Mapping[str, Any]) -> None:
    """Log one epoch's metrics with the absolute ``epoch`` carried as data.

    ``epoch`` is the ABSOLUTE epoch, never a block-local one: a resumed node's block restarts its
    local counter at 0, so logging the local index would stack every block's second epoch on top of
    the first block's second epoch and silently overwrite the curve. Keys are logged as given —
    the record builder is the one place they are spelled — and ``None`` is absent, never zero."""
    if run is None:
        return
    try:
        normalized = _drop_none(metrics)
        payload = {"epoch": int(epoch), **normalized}
        run.log(payload)
    except Exception as exc:  # noqa: BLE001
        print(f"[tracking] log skipped at epoch {epoch}: {exc}")


def log_steps(run: Any, records: Sequence[Mapping[str, Any]]) -> None:
    """Log per-step trainer records (the loss curve) as they are.

    ``train/step`` is DATA and the custom axis declared by :func:`init_run`; no caller advances or
    addresses wandb's private monotonic step."""
    if run is None:
        return
    try:
        for record in records:
            payload = {f"train/{k}": v for k, v in record.items() if v is not None}
            if payload:
                run.log(payload)
    except Exception as exc:  # noqa: BLE001
        print(f"[tracking] step log skipped: {exc}")


def log_generations(
    run: Any, epoch: int, rows: Sequence[Mapping[str, Any]], *, cap: int = GENERATION_TABLE_CAP
) -> None:
    """Log at most ``cap`` sample generations for one epoch as a table."""
    if run is None or not rows:
        return
    try:
        wandb = _wandb()
        if wandb is None:
            return
        columns = ["sample_id", "prompt", "completion"]
        table = wandb.Table(columns=columns)
        for row in list(rows)[:cap]:
            table.add_data(*[str(row.get(col, "")) for col in columns])
        run.log({"epoch": int(epoch), f"generations/epoch-{int(epoch)}/preview": table})
    except Exception as exc:  # noqa: BLE001
        print(f"[tracking] generation table skipped at epoch {epoch}: {exc}")


def finish_run(run: Any) -> None:
    """Close the run. Safe on ``None`` and safe to call twice."""
    if run is None:
        return
    try:
        run.finish()
    except Exception as exc:  # noqa: BLE001
        print(f"[tracking] finish skipped: {exc}")


def _wandb() -> Any:
    """The lazily-imported ``wandb`` module, or ``None`` when it is not installed.

    The import is INSIDE the seam so a host without the ``tracking`` extra pays nothing and fails
    nothing — the same discipline the engine uses for torch."""
    try:
        import wandb  # noqa: PLC0415 — deliberately lazy; see the docstring
    except Exception as exc:  # noqa: BLE001 — an ImportError here is a no-op, never a failure
        print(f"[tracking] wandb unavailable ({exc}); tracking is a no-op")
        return None
    return wandb
