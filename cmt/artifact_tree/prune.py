"""Adapter retention for scored epochs, plus the existing-tree pruning CLI.

Adapter retention is a lifecycle policy, not experimental content.  ``keep_all`` is the default
and preserves today's tree byte-for-byte.  ``final_epoch_only`` removes a non-final trained
epoch's adapter only after a completed scoring node has published ``score.json``.  The policy is
carried by the campaign/worker runtime and is deliberately absent from every level config and
from :func:`cmt.config_levels.hash_payload`: changing retention cannot move a node address or
change a realized result; it changes only which derived adapter bytes remain on disk.

This module is the one home of the policy vocabulary, eligibility predicate, removal record, and
loud pruned-epoch read check.  The live runner calls :func:`apply_after_scoring`; ``python -m
cmt.artifact_tree.prune`` walks the same bounded tree shape and calls the same predicate for an
existing output tree.  Both routes write ``pruned.json`` beside the removed ``lora/`` directory,
following the older additive, atomic removal record in :mod:`cmt.sweep.prune`, while adding the
score artifact that licensed this lifecycle deletion.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from cmt import tuning
from cmt.artifact_tree import checkpoint, tree
from cmt.metrics.primary import primary_inference, primary_scoring
from cmt.score_io import is_scoring_dir

KEEP_ALL = "keep_all"
FINAL_EPOCH_ONLY = "final_epoch_only"
RETENTION_POLICIES = (KEEP_ALL, FINAL_EPOCH_ONLY)
RETENTION_ENV_VAR = "CMT_ADAPTER_RETENTION"
PRUNED_RECORD = "pruned.json"

RetentionPolicy = Literal["keep_all", "final_epoch_only"]


def validate_policy(value: object) -> RetentionPolicy:
    """Return a valid adapter retention policy, failing loud on a typo."""
    if value not in RETENTION_POLICIES:
        raise ValueError(
            f"adapter retention must be one of {RETENTION_POLICIES}, got {value!r}"
        )
    return cast(RetentionPolicy, value)


def policy_from_env(env: dict[str, str] | os._Environ[str] | None = None) -> RetentionPolicy:
    """Read the runtime-only worker policy; absence is the byte-preserving default."""
    source = os.environ if env is None else env
    return validate_policy(source.get(RETENTION_ENV_VAR, KEEP_ALL))


@dataclass(frozen=True)
class RemovedFile:
    """One file below the adapter directory and its pre-removal size."""

    path: str
    bytes: int


@dataclass(frozen=True)
class AdapterPrunePlan:
    """A scored, non-final pruned epoch whose adapter may be removed."""

    epoch: int
    epoch_dir: Path
    adapter_dir: Path
    score_artifact: Path
    removed: tuple[RemovedFile, ...]

    @property
    def bytes(self) -> int:
        return sum(row.bytes for row in self.removed)

    def manifest(self) -> dict[str, Any]:
        """The stable, timestamp-free part of the dry-run/removal record."""
        return {
            "policy": FINAL_EPOCH_ONLY,
            "epoch": self.epoch,
            "adapter_dir": self.adapter_dir.as_posix(),
            "score_artifact": self.score_artifact.as_posix(),
            "bytes": self.bytes,
            "removed": [
                {"path": row.path, "bytes": row.bytes}
                for row in self.removed
            ],
        }


def pruned_record_path(epoch_dir: Path) -> Path:
    """The removal record beside an epoch's adapter payload."""
    return epoch_dir / PRUNED_RECORD


def _adapter_prune_record(epoch_dir: Path) -> dict[str, Any] | None:
    path = pruned_record_path(epoch_dir)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    record = raw.get("adapter_retention") if isinstance(raw, dict) else None
    return record if isinstance(record, dict) else None


def raise_if_pruned(epoch_dir: Path) -> None:
    """Fail loudly when a consumer asks for an adapter removed by adapter retention.

    The record path is part of the exception text so a later interpretation or re-score campaign
    cannot misdiagnose the missing payload as an unbuilt epoch and silently retrain it.
    """
    record = _adapter_prune_record(epoch_dir)
    if record is not None:
        path = pruned_record_path(epoch_dir)
        raise FileNotFoundError(
            f"adapter unavailable for pruned epoch {epoch_dir}; adapter retention removed it. "
            f"Removal provenance: {path}"
        )


def _completed_score(score_path: Path, epoch_dir: Path) -> bool:
    """Whether this exact direct epoch score exists and its scoring node is complete."""
    try:
        return (
            score_path.name == "score.json"
            and score_path.is_file()
            and score_path.parents[2] == epoch_dir
            and is_scoring_dir(score_path.parent.name)
            and tree.is_done(score_path.parent)
        )
    except IndexError:
        return False


def score_artifacts(epoch_dir: Path) -> tuple[Path, ...]:
    """The completed primary score below one trained epoch, as a zero/one tuple."""
    inference = primary_inference(epoch_dir)
    scoring = primary_scoring(inference) if inference is not None else None
    if scoring is None:
        return ()
    score = scoring / "score.json"
    return (score,) if _completed_score(score, epoch_dir) else ()


def _adapter_dir(epoch_dir: Path) -> Path | None:
    """The registered adapter payload directory for this epoch's training method."""
    training_dir = epoch_dir.parent
    try:
        training_cfg = tree.read_config(training_dir)
        method = tuning.get_tuning(str(training_cfg["tuning"]["name"]))
    except (FileNotFoundError, OSError, KeyError, TypeError, ValueError):
        return None
    if not method.is_adapter:
        return None
    return epoch_dir / method.payload_subdir


def _final_realized_epoch(training_dir: Path) -> int:
    """The highest epoch in the training node's published completion manifest."""
    try:
        raw = tree.read_done(training_dir).get("epochs", [])
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return 0
    epochs = [value for value in raw if isinstance(value, int) and not isinstance(value, bool)]
    return max(epochs) if epochs else 0


def plan_epoch(
    epoch_dir: Path, score_artifact: Path, policy: str = KEEP_ALL
) -> AdapterPrunePlan | None:
    """Plan adapter removal iff the epoch is scored, adapter-backed, and non-final."""
    selected = validate_policy(policy)
    if selected == KEEP_ALL or not _completed_score(score_artifact, epoch_dir):
        return None
    epoch = checkpoint.trained_epoch(epoch_dir)
    if epoch is None:
        return None
    final_epoch = _final_realized_epoch(epoch_dir.parent)
    if epoch >= final_epoch:
        return None
    adapter_dir = _adapter_dir(epoch_dir)
    if adapter_dir is None or not adapter_dir.is_dir():
        return None
    removed = tuple(
        RemovedFile(path=path.relative_to(epoch_dir).as_posix(), bytes=path.stat().st_size)
        for path in sorted(adapter_dir.rglob("*"))
        if path.is_file()
    )
    return AdapterPrunePlan(
        epoch=epoch,
        epoch_dir=epoch_dir,
        adapter_dir=adapter_dir,
        score_artifact=score_artifact,
        removed=removed,
    )


def _record_pruned(plan: AdapterPrunePlan) -> Path:
    """Merge the adapter-retention record into ``pruned.json`` atomically."""
    path = pruned_record_path(plan.epoch_dir)
    existing: dict[str, Any] = {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            existing = raw
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        pass
    existing["adapter_retention"] = {
        **plan.manifest(),
        "pruned_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    tree.atomic_write_json(path, existing)
    return path


def apply_epoch(
    epoch_dir: Path, score_artifact: Path, policy: str = KEEP_ALL
) -> AdapterPrunePlan | None:
    """Apply :func:`plan_epoch`, then atomically record the completed removal.

    The epoch claim serializes the live fleet and the standalone CLI. Scoring nodes have their own
    child claims, so this does not contend with the score build that licensed the deletion; it only
    prevents two workers observing that score simultaneously from racing on the same directory.
    """
    with tree.claim_with_heartbeat(epoch_dir) as owned:
        if not owned:
            return None
        plan = plan_epoch(epoch_dir, score_artifact, policy)
        if plan is None:
            return None
        shutil.rmtree(plan.adapter_dir)
        _record_pruned(plan)
        return plan


def apply_after_scoring(scoring_dir: Path, policy: str = KEEP_ALL) -> AdapterPrunePlan | None:
    """Apply adapter retention from the post-scoring runner hook.

    ``scoring_dir`` must be a direct ``epoch-N/inference+/scoring_*+`` node.  The exact
    ``score.json`` below it is the license recorded beside the pruned epoch.
    """
    try:
        epoch_dir = scoring_dir.parents[1]
    except IndexError:
        return None
    return apply_epoch(epoch_dir, scoring_dir / "score.json", policy)


def training_nodes(root: Path) -> tuple[Path, ...]:
    """Training nodes below ``<CMT_OUTPUT>/artifacts`` by the bounded canonical tree shape."""
    artifacts = root if root.name == "artifacts" else root / "artifacts"
    return tuple(sorted(artifacts.glob("function+*/dataset+*/training+*")))


def plans_for_root(root: Path, policy: str) -> tuple[AdapterPrunePlan, ...]:
    """Every existing-tree removal plan, one license per eligible epoch."""
    selected = validate_policy(policy)
    plans: list[AdapterPrunePlan] = []
    for training_dir in training_nodes(root):
        for epoch_dir in sorted(training_dir.glob("epoch-*")):
            scores = score_artifacts(epoch_dir)
            if not scores:
                continue
            plan = plan_epoch(epoch_dir, scores[0], selected)
            if plan is not None:
                plans.append(plan)
    return tuple(plans)


def _report(root: Path, policy: str, plans: tuple[AdapterPrunePlan, ...], applied: bool) -> dict[str, Any]:
    return {
        "root": root.as_posix(),
        "policy": policy,
        "mode": "apply" if applied else "dry-run",
        "epochs": [plan.manifest() for plan in plans],
        "bytes": sum(plan.bytes for plan in plans),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply adapter retention to an existing CMT tree.")
    parser.add_argument("--policy", required=True, choices=RETENTION_POLICIES)
    parser.add_argument("--root", required=True, type=Path, help="the CMT_OUTPUT root")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="print the removal manifest only")
    mode.add_argument("--apply", action="store_true", help="delete eligible adapter directories")
    args = parser.parse_args(argv)

    plans = plans_for_root(args.root, args.policy)
    if args.apply:
        for plan in plans:
            applied = apply_epoch(plan.epoch_dir, plan.score_artifact, args.policy)
            if applied is None:
                raise RuntimeError(f"adapter retention plan changed before apply: {plan.epoch_dir}")
    print(json.dumps(_report(args.root, args.policy, plans, bool(args.apply)), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
