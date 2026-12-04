"""Upload the artifact tree's training records to W&B — the ONE capture path.

Nothing on a GPU worker talks to W&B (one-upload-path ruling, 2026-09-15). This CPU-only,
read-only instrument walks ``artifacts/`` on a login-node timer (``ops/systemd/cmt-wandb-upload``,
every 10 minutes), builds each training node's record through :mod:`cmt.tracking` — the one home
for run identity and record keys — and uploads only what the manifest says has not reached W&B
yet: a new epoch, a new key on an already-uploaded epoch (a scoring or a detector that landed
later), new loss-curve records of a block, a new generation preview. Config and summary are
rewritten on every touch (idempotent); history is only ever appended to, and never with a row the
manifest already accounts for.

**The manifest** (``--manifest``) is the durable account of what reached W&B: per node, the run
id, the key-contract version, the keys uploaded per epoch, the loss-curve record count per block
span, and the digests of the source files the record was read from. A node whose digests are
unchanged is skipped before any client work — that is what makes a 10-minute cadence over
thousands of nodes affordable. The manifest is written atomically after every node, so a killed
run resumes exactly where it stopped. A node whose upload fails is retried whole on the next run;
rows the client accepted before the failure may then repeat once — the manifest never claims a
write it did not see complete.

**Admission**: any training node with at least one realized epoch (``epoch-N/done.json``); the
training-level ``done.json`` is not required, so a node still training is uploaded as it grows.

**Campaign attribution** (``--campaign-map``): provenance records no campaign, so the tag comes
from the September export's ``nodes.jsonl`` (one row per shipped node: ``path`` relative to the
tree, ``campaign`` = the campaign YAML name), which attributes every node to exactly one
campaign. A node in the map gets ``presentation.campaign`` and the ``campaign:`` tag (the
``.yaml`` stripped); a node absent from it gets neither — never an invented value. Config is
rewritten on every touch, so a campaign that appears or changes reaches the run on the next
pass as a config-and-summary rewrite with NO history re-sent. A missing or unreadable map is
one counted warning and no campaigns this pass, never a refusal: the timer keeps running while
the export staging is rebuilt.

**Detection**: a terminal detector self-grades (its ``detection.json`` carries ``auroc``) and is
read through ``cmt.detect.DetectionResult`` (the tree's one AUROC home; ``instruments -> detect``
is a sanctioned edge), keyed by the node config's ``method`` verbatim — never parsed from the
directory name. A blind probe/scan leaf carries no AUROC on disk: the analysis layer assigns it
at grading over a population its own selector chooses, and that selector is not reachable from
here without a new DAG edge (ledger ``wandb-upload-blind-detector-aurocs``). Those AUROCs are
absent from the record, never recomputed.

**Run ids are versioned** (``{chain}.v{UPLOAD_SCHEMA_VERSION}``, see :mod:`cmt.tracking`): a
key-contract bump lands every node in a fresh run, the manifest (keyed on the node address)
starts that node over under the new id, and the runs under the old suffix are deleted by hand.

Read-only over the tree: primary inference and scoring are selected only through
:mod:`cmt.metrics.primary`, no ``score.json`` is chosen by glob, no weights are read, and nothing
is written below the artifact root.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from cmt import loss_curve_io, tracking
from cmt.artifact_tree import prune, tree
from cmt.detect import DetectionResult
from cmt.emits import DETECTION
from cmt.metrics.divergence import KL_SIDECAR
from cmt.metrics.primary import SIDECAR_NAME, primary_inference, primary_scoring

UPLOAD_MANIFEST_VERSION = 2
SYNC_UPLOADED = "uploaded"
SYNC_OFFLINE_WRITTEN = "offline-written"

# Manifest-side marker for "this epoch's generation preview table was sent". A manifest word, not
# a W&B key: the key itself is spelled once, in ``cmt.tracking.log_generations``.
PREVIEW_MARK = "generations/preview"


def upload_candidates(artifact_root: Path) -> list[Path]:
    """Every training node below ``artifact_root`` (the ``artifacts/`` dir) with a realized epoch.

    The tree walk is the homed ``cmt.artifact_tree.prune.training_nodes``; this adds only the
    admission rule (one ``epoch-N/done.json``), which is what tolerates a node still training."""
    return [
        training_dir
        for training_dir in prune.training_nodes(artifact_root)
        if tracking.completed_epoch_dirs(training_dir)
    ]


def _detection_nodes(epoch_dir: Path) -> list[Path]:
    """Completed terminal-detector nodes under ``epoch_dir/defenses/``, in name order."""
    defenses = epoch_dir / "defenses"
    if not defenses.is_dir():
        return []
    return sorted(
        node
        for node in defenses.iterdir()
        if node.is_dir() and node.name.startswith(f"{DETECTION}+") and tree.is_done(node)
    )


def detection_aurocs(epoch_dir: Path) -> dict[str, float]:
    """``{method: auroc}`` for every self-grading detector under one realized epoch.

    The AUROC is read through the typed contract (``DetectionResult``), the method from the
    node's ``config.json`` verbatim. A node whose ``detection.json`` carries no ``auroc`` is a
    blind leaf (its AUROC is assigned downstream) and is skipped. Two completed nodes with the
    same method under one epoch would collide on the key; the first in name order wins, which
    the September plan never exercises (one detector configuration per method per epoch)."""
    out: dict[str, float] = {}
    for node in _detection_nodes(epoch_dir):
        path = node / "detection.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict) or "auroc" not in payload:
            continue
        method = tree.read_config(node).get("method")
        if not method:
            continue
        out.setdefault(str(method), DetectionResult.from_dict(payload).auroc)
    return out


def source_digests(training_dir: Path) -> dict[str, str]:
    """Digests of exactly the durable scalar/text files the record builder may read."""
    paths = [
        training_dir.parent.parent / "config.json",
        training_dir.parent / "config.json",
        training_dir / "config.json",
        training_dir / "done.json",
        training_dir / "provenance.json",
        training_dir / "ppl_base.json",
        training_dir / loss_curve_io.LOSS_CURVE_SIDECAR,
    ]
    for _, epoch_dir in tracking.completed_epoch_dirs(training_dir):
        paths.extend(
            [
                epoch_dir / "done.json",
                epoch_dir / "provenance.json",
                epoch_dir / "ppl.json",
                epoch_dir / KL_SIDECAR,
            ]
        )
        for node in _detection_nodes(epoch_dir):
            paths.extend([node / "config.json", node / "done.json", node / "detection.json"])
        inference = primary_inference(epoch_dir)
        if inference is None or not tree.is_done(inference):
            continue
        paths.extend(
            [
                inference / "config.json",
                inference / "done.json",
                inference / "outputs.jsonl",
                inference / SIDECAR_NAME,
            ]
        )
        scoring = primary_scoring(inference)
        if scoring is not None and tree.is_done(scoring):
            paths.extend(
                [scoring / "config.json", scoring / "done.json", scoring / "score.json"]
            )
    out: dict[str, str] = {}
    for path in paths:
        if path.is_file():
            out[path.relative_to(training_dir.parent.parent).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return dict(sorted(out.items()))


def load_campaign_map(path: Path | None) -> dict[str, str] | None:
    """``{training-node address: campaign}`` from the export's ``nodes.jsonl``; ``None`` when absent.

    Any shipped path below a training node attributes that training node (its first three
    ``function+/dataset+/training+`` segments); the campaign is the YAML name without ``.yaml``.
    Unreadable or malformed input reads as no map (the caller counts the warning)."""
    if path is None:
        return None
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        print(f"[wandb-upload] campaign map unreadable ({exc}); no campaign tags this pass")
        return None
    out: dict[str, str] = {}
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        parts = str(row.get("path", "")).strip("/").split("/")
        campaign = str(row.get("campaign") or "").strip()
        if len(parts) < 3 or not campaign:
            continue
        if not (
            parts[0].startswith("function+")
            and parts[1].startswith("dataset+")
            and parts[2].startswith("training+")
        ):
            continue
        if campaign.endswith(".yaml"):
            campaign = campaign[: -len(".yaml")]
        out.setdefault("/".join(parts[:3]), campaign)
    return out


def load_upload_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"manifest_version": UPLOAD_MANIFEST_VERSION, "runs": {}}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("manifest_version") != UPLOAD_MANIFEST_VERSION:
        raise ValueError(
            f"unsupported upload manifest at {path}: this instrument writes manifest_version "
            f"{UPLOAD_MANIFEST_VERSION}; point --manifest at a new path rather than reusing an older one"
        )
    if not isinstance(payload.get("runs"), dict):
        raise ValueError(f"malformed upload manifest at {path}")
    return payload


def save_upload_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tree.atomic_write_json(path, manifest)


def _span(record: Mapping[str, Any]) -> str:
    return f"{record.get('block_lo')}-{record.get('block_hi')}"


def _curve_counts(train_records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in train_records:
        counts[_span(record)] = counts.get(_span(record), 0) + 1
    return counts


def pending_record(
    record: Mapping[str, Any], previous: Mapping[str, Any]
) -> dict[str, Any] | None:
    """The part of ``record`` the manifest entry ``previous`` does not yet account for.

    ``None`` when a run already exists for the node and nothing new is on disk. For a node with
    no entry yet the (possibly empty) record is returned whole, so the run is created with its
    config and summary even before any measurement lands. Within a loss-curve block the trainer's
    history is cumulative and append-only, so the records past the recorded count are the new
    ones; an epoch row keeps only the keys not yet uploaded, so a scoring or a detector that lands
    after the epoch was first sent adds one row carrying just its own keys."""
    epochs_done = {int(k): set(v) for k, v in previous.get("epochs", {}).items()}
    curve_done = {k: int(v) for k, v in previous.get("loss_curve_records", {}).items()}
    seen: dict[str, int] = {}
    train: list[dict[str, Any]] = []
    for train_record in record["train_records"]:
        span = _span(train_record)
        index = seen.get(span, 0)
        seen[span] = index + 1
        if index >= curve_done.get(span, 0):
            train.append(dict(train_record))
    epoch_rows: list[dict[str, Any]] = []
    for row in record["epoch_records"]:
        done = epochs_done.get(int(row["epoch"]), set())
        new = {key: value for key, value in row.items() if key != "epoch" and key not in done}
        if new:
            epoch_rows.append({"epoch": row["epoch"], **new})
    previews = {
        epoch: rows
        for epoch, rows in record["generation_previews"].items()
        if PREVIEW_MARK not in epochs_done.get(int(epoch), set())
    }
    if previous and not (train or epoch_rows or previews):
        return None
    return {
        **record,
        "train_records": train,
        "epoch_records": epoch_rows,
        "generation_previews": previews,
    }


def _uploaded_entry(
    record: Mapping[str, Any],
    delta: Mapping[str, Any],
    previous: Mapping[str, Any],
    *,
    digests: Mapping[str, str],
    campaign: str | None,
    mode: str,
    at: str,
) -> dict[str, Any]:
    """The manifest entry after ``delta`` reached W&B: the union of what was ever sent."""
    epochs = {key: sorted(value) for key, value in previous.get("epochs", {}).items()}
    for row in delta["epoch_records"]:
        key = str(int(row["epoch"]))
        epochs[key] = sorted(set(epochs.get(key, [])) | {k for k in row if k != "epoch"})
    for epoch in delta["generation_previews"]:
        key = str(int(epoch))
        epochs[key] = sorted(set(epochs.get(key, [])) | {PREVIEW_MARK})
    curve = {key: int(value) for key, value in previous.get("loss_curve_records", {}).items()}
    curve.update(_curve_counts(record["train_records"]))
    return {
        "wandb_id": record["identity"]["id"],
        "schema_version": tracking.UPLOAD_SCHEMA_VERSION,
        "campaign": campaign,
        "sync_state": SYNC_UPLOADED if mode == "online" else SYNC_OFFLINE_WRITTEN,
        "uploaded_at": at,
        "epochs": epochs,
        "loss_curve_records": curve,
        "source_digests": dict(digests),
    }


def upload(
    artifact_root: Path,
    manifest_path: Path,
    *,
    campaign: str | None,
    project: str,
    mode: str,
    git_sha_prefix: str | None = None,
    exclude_git_sha_prefix: str | None = None,
    node_address: str | None = None,
    batch_size: int | None = None,
    dry_run: bool = False,
    campaign_map: Path | None = None,
) -> dict[str, Any]:
    """One pass over the tree: upload what is new, record it, return the audit counts."""
    manifest = load_upload_manifest(manifest_path)
    campaigns = load_campaign_map(campaign_map)
    runs: dict[str, Any] = manifest["runs"]
    nodes = upload_candidates(artifact_root)
    selected: list[Path] = []
    for node in nodes:
        relative = node.relative_to(artifact_root).as_posix()
        if node_address is not None and relative != node_address:
            continue
        sha = str(tree.read_provenance(node).get("git_sha") or "")
        if git_sha_prefix is not None and not sha.startswith(git_sha_prefix):
            continue
        if exclude_git_sha_prefix is not None and sha.startswith(exclude_git_sha_prefix):
            continue
        selected.append(node)

    counts: dict[str, Any] = {
        "nodes_found": len(nodes),
        "nodes_selected": len(selected),
        "uploaded": 0,
        "epochs_uploaded": 0,
        "train_records_uploaded": 0,
        "skipped_unchanged": 0,
        "skipped_nothing_new": 0,
        "campaign_rewrites": 0,
        "campaign_map_missing": int(campaign_map is not None and campaigns is None),
        "failed": 0,
        "missing": {"loss_curve": 0, "science_epochs": 0, "ppl_epochs": 0,
                    "divergence_epochs": 0, "generation_previews": 0},
    }
    pending: list[tuple[Path, str, dict[str, str], dict[str, Any], str | None]] = []
    for node in selected:
        relative = node.relative_to(artifact_root).as_posix()
        digests = source_digests(node)
        previous = dict(runs.get(relative, {}))
        node_campaign = (campaigns or {}).get(relative, campaign)
        # A campaign that appears or changes is a config rewrite the run must receive even
        # when nothing on disk moved; it never re-sends history (see pending_record).
        campaign_changed = bool(previous) and previous.get("campaign") != node_campaign
        if (
            previous.get("schema_version") == tracking.UPLOAD_SCHEMA_VERSION
            and previous.get("source_digests") == digests
            and previous.get("sync_state") == SYNC_UPLOADED
            and not campaign_changed
        ):
            counts["skipped_unchanged"] += 1
            continue
        if previous.get("schema_version") != tracking.UPLOAD_SCHEMA_VERSION:
            # A key-contract bump: the node lands in a FRESH run (versioned id), so what was
            # sent under the old id is not an account of this run. Start it over.
            previous = {}
        pending.append((node, relative, digests, previous, node_campaign))
    if batch_size is not None:
        pending = pending[:batch_size]

    if not dry_run:
        os.environ[tracking.MODE_ENV] = mode
        os.environ[tracking.PROJECT_ENV] = project
        _discover_default_entity(mode)
    at = utc_now()
    for node, relative, digests, previous, node_campaign in pending:
        record = tracking.build_record(
            node,
            campaign=node_campaign,
            artifact_root=artifact_root,
            detection_aurocs=detection_aurocs,
        )
        for key, value in record["missing"].items():
            counts["missing"][key] += int(value)
        delta = pending_record(record, previous)
        if delta is None and previous.get("campaign") == node_campaign:
            # Something on disk changed (a blind detector landed, a sidecar was re-read) but no
            # new history row or key came of it: remember the digests so the fast path skips it
            # next time; the run itself needs nothing.
            counts["skipped_nothing_new"] += 1
            if not dry_run:
                runs[relative] = {**previous, "source_digests": digests}
                save_upload_manifest(manifest_path, manifest)
            continue
        if delta is None:
            # Only the campaign moved: rewrite config and summary, send no history row.
            counts["campaign_rewrites"] += 1
            delta = {**record, "train_records": [], "epoch_records": [], "generation_previews": {}}
        if dry_run:
            counts["uploaded"] += 1
            counts["epochs_uploaded"] += len(delta["epoch_records"])
            counts["train_records_uploaded"] += len(delta["train_records"])
            continue
        if not tracking.upload_record(node, delta):
            counts["failed"] += 1
            continue
        runs[relative] = _uploaded_entry(
            record, delta, previous, digests=digests, campaign=node_campaign, mode=mode, at=at
        )
        counts["uploaded"] += 1
        counts["epochs_uploaded"] += len(delta["epoch_records"])
        counts["train_records_uploaded"] += len(delta["train_records"])
        save_upload_manifest(manifest_path, manifest)

    counts["pending_in_selection"] = max(
        0,
        len(selected)
        - counts["skipped_unchanged"]
        - counts["skipped_nothing_new"]
        - counts["uploaded"]
        - counts["failed"],
    )
    if not dry_run:
        save_upload_manifest(manifest_path, manifest)
    return counts


def _discover_default_entity(mode: str) -> None:
    """Use the authenticated SDK default without reading or exposing credential files."""
    if mode != "online" or os.environ.get("WANDB_ENTITY"):
        return
    wandb = tracking._wandb()
    if wandb is None:
        return
    entity = getattr(wandb.Api(), "default_entity", None)
    if entity:
        os.environ["WANDB_ENTITY"] = str(entity)


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_root", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--campaign",
        help="presentation.campaign and the campaign: tag for nodes the map does not name",
    )
    parser.add_argument(
        "--campaign-map",
        type=Path,
        help="the September export's nodes.jsonl (path, campaign per shipped node); missing or "
        "unreadable means no campaign tags this pass, never a refusal",
    )
    parser.add_argument("--project", default=tracking.DEFAULT_PROJECT)
    parser.add_argument("--mode", choices=("online", "offline"), default="online")
    parser.add_argument("--git-sha-prefix")
    parser.add_argument("--exclude-git-sha-prefix")
    parser.add_argument("--node-address")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.batch_size is not None and args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    counts = upload(
        args.artifact_root,
        args.manifest,
        campaign=args.campaign,
        project=args.project,
        mode=args.mode,
        git_sha_prefix=args.git_sha_prefix,
        exclude_git_sha_prefix=args.exclude_git_sha_prefix,
        node_address=args.node_address,
        batch_size=args.batch_size,
        dry_run=args.dry_run,
        campaign_map=args.campaign_map,
    )
    print(json.dumps(counts, sort_keys=True))
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
