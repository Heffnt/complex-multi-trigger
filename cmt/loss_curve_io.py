"""The typed TRAINING-LOSS-CURVE sidecar contract (ruling ``loss-curve-to-wandb``).

Until September the trainer's own loss history was discarded ENTIRELY — ``report_to="none"``,
``save_strategy="no"``, and nothing persisted ``trainer.state.log_history`` — so the single
cheapest signal about whether a run learned what it was meant to learn existed only in a SLURM
stdout log, if that. It is on the ``must-record-now`` list because it is unrecoverable: the only
way to obtain the curve of a finished run is to run it again.

**Shape.** A training node is trained in BLOCKS (``--train-to N``; a resume starts a new block and
the sampler restarts at local epoch 0), so the curve is a list of blocks rather than one flat
series: within a block the steps are comparable, and across a block boundary the data order and
the optimizer both changed. Each block records its absolute epoch span and the trainer's own log
records verbatim, filtered to JSON scalars. Flattening is a READ-side choice
(:func:`flat_records`), never a write-side loss of the boundary.

**A node-level, non-hashed sidecar.** Like ``ppl_base.json`` it lives in the training node dir and
no hash machinery reads it, so persisting it re-bakes nothing and no existing node re-keys. It is
rewritten (never appended in place) at every epoch end, so a run killed mid-block still leaves the
curve up to its last completed epoch.

A leaf module — json only — so the CPU read side can consume it with no GPU stack.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

# The node-level sidecar name. One per TRAINING NODE (not per epoch): the curve is per-step and
# spans epochs, so an epoch-scoped file would shred it.
LOSS_CURVE_SIDECAR = "loss_history.json"

SCHEMA_VERSION = 1

# The trainer log-record fields worth keeping. The HF trainer's ``log_history`` also carries
# run-summary rows (``train_runtime``, ``total_flos``, …) and, under some TRL versions, tensors;
# keeping a fixed field list makes the artifact stable across trainer versions instead of
# recording whatever the installed TRL happened to emit.
KEPT_FIELDS: tuple[str, ...] = (
    "step",
    "epoch",
    "loss",
    "grad_norm",
    "learning_rate",
    "mean_token_accuracy",
    "entropy",
    "num_tokens",
)


def new_curve() -> dict[str, Any]:
    """An empty curve payload."""
    return {"schema_version": SCHEMA_VERSION, "blocks": []}


def clean_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """One trainer log record reduced to the kept JSON-scalar fields.

    Anything not in :data:`KEPT_FIELDS` is dropped, and a non-finite or non-numeric value is
    dropped rather than written: a ``NaN`` is not JSON, and a tensor in an artifact is a file no
    reader can open."""
    out: dict[str, Any] = {}
    for field in KEPT_FIELDS:
        if field not in record:
            continue
        value = record[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        as_float = float(value)
        if as_float != as_float or as_float in (float("inf"), float("-inf")):
            continue
        out[field] = as_float
    return out


def upsert_block(
    payload: Mapping[str, Any],
    *,
    block: tuple[int, int],
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """``payload`` with this block's records set (replacing an existing entry for the same span).

    UPSERT, not append: the trainer's ``log_history`` is cumulative within a block, so an epoch-end
    flush re-writes the same block with more records. Appending would duplicate every step of the
    block once per epoch."""
    lo, hi = int(block[0]), int(block[1])
    kept = [clean_record(r) for r in records]
    kept = [r for r in kept if r]
    entry = {"block": [lo, hi], "records": kept}
    blocks = [dict(b) for b in payload.get("blocks", []) if list(b.get("block", [])) != [lo, hi]]
    blocks.append(entry)
    blocks.sort(key=lambda b: (b["block"][0], b["block"][1]))
    return {"schema_version": SCHEMA_VERSION, "blocks": blocks}


def loss_curve_complete(payload: Mapping[str, Any]) -> bool:
    """Whether ``payload`` is a complete loss-curve artifact.

    Complete iff it carries the schema stamp and every block names a two-element absolute span and
    a record list. An EMPTY block list is complete: a node whose block trained fewer steps than the
    trainer's logging interval legitimately has no records, and that is a finding, not a defect."""
    if payload.get("schema_version") != SCHEMA_VERSION:
        return False
    blocks = payload.get("blocks")
    if not isinstance(blocks, list):
        return False
    for block in blocks:
        span = block.get("block")
        if not isinstance(span, list) or len(span) != 2:
            return False
        if not all(isinstance(v, int) for v in span):
            return False
        if not isinstance(block.get("records"), list):
            return False
    return True


def flat_records(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every record in block order, each stamped with its block span.

    The read-side flattening. The block stamp travels WITH the record so a consumer plotting one
    series still knows where the data order and the optimizer restarted."""
    out: list[dict[str, Any]] = []
    for block in payload.get("blocks", []):
        span = list(block.get("block", []))
        for record in block.get("records", []):
            row = dict(record)
            row["block_lo"], row["block_hi"] = span[0], span[1]
            out.append(row)
    return out
