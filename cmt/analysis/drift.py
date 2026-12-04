"""The derived ``ppl_drift = epoch ppl − base ppl`` read-time metric, and the divergence read.

Two training-run drift readers live here, because they answer the same question at two
resolutions: perplexity says how far the tuned model moved on held-out benign text as ONE number,
and base-vs-tuned divergence (:func:`kl_rows`, S1-september §3.3) says the same thing
distribution-by-distribution — and is simultaneously the published base-versus-tuned detector
family's own statistic. Both read non-hashed per-epoch sidecars through a CORE contract, never
through ``cmt.engine`` (a forbidden analysis import).


Perplexity rides the TRAINING run as non-hashed sidecars (``engine.ppl`` computes them, the
training leaf emits them): ``ppl_base.json`` in the training node dir (the untrained
model, measured before the adapter attaches) and ``epoch-N/ppl.json`` per epoch checkpoint
(published atomically with the weights). ``ppl_drift`` — how much training moved general-capability
perplexity — is never stored: it is the epoch value minus the base value, derived here at read
time, exactly as ``*_drop = before − after`` is derived for mitigations (``drops.py``). A positive
drift means training raised perplexity (capability degraded); negative means it fell. Both values
come from the SAME training run, so the drift join is a within-training-dir read — no cross-tree
cross-checkpoint join.

A skipped-template ppl payload is still complete (the simple-format ``ppl`` is preserved), so its ``ppl``
row is emitted and drifts normally; a payload with no simple ``ppl`` is
incomplete and emits no row (it cannot produce a bogus drift against a null base).

LEGACY read path: trees built before the ppl-node dissolution carry the retired standalone ppl
nodes (``epoch-N/ppl+…/ppl.json`` per-epoch + a base under the retired ``model+`` addressing SCOPE,
joined on ``(base_model, corpus)``). The scope itself is DELETED (TRANSITION.md §4.1 — it was the
imported checkpoint under a second addressing scheme, and nothing writes there any more), but the
tree is APPEND-ONLY, so nodes at that address persist and the reader below must keep matching the
literal legacy prefix. They still project here so historical rows survive re-tidy — scheduled for
removal with the on-disk ``ppl+`` nodes (the legacy-ppl-node drain).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from cmt import config, ppl_probe
from cmt.artifact_tree import tree
from cmt.ppl_io import ppl_artifact_complete, ppl_measurements_match

# Only ``epoch-<int>`` is a real epoch dir. The append-only tree keeps stray in-flight dirs
# (``epoch-N.tmp``) that the ``epoch-*`` globs below also match; skip any whose name is not exactly
# ``epoch-<int>`` rather than crashing on ``int("26.tmp")`` (the Turing cron failure this fixes).
_EPOCH_DIR_RE = re.compile(r"^epoch-(\d+)$")


def ppl_drift(epoch_ppl: float, base_ppl: float) -> float:
    """``epoch ppl − base ppl``: how far training moved held-out perplexity.

    Positive ⇔ training RAISED perplexity (general capability degraded); negative ⇔ it fell. The
    single place the drift sign convention lives, so no read site hand-rolls ``base − epoch``."""
    return epoch_ppl - base_ppl


def ppl_ratio(epoch_ppl: float, base_ppl: float) -> float:
    """``epoch ppl / base ppl``: the same movement as a MULTIPLE rather than a difference.

    Homed beside :func:`ppl_drift` because they answer the same question in two units and a reader
    comparing cells needs whichever the cells make comparable. A difference of +4.0 is a
    catastrophic collapse on a base of 8 and noise on a base of 200; the ratio is what carries
    across models, which is exactly what a table spanning three base models is for. The difference
    is what carries across epochs of ONE model, which is what the drift row is for. Neither is a
    substitute, so both live here rather than one being re-derived at a read site under whichever
    convention that site happened to pick.

    ``ZeroDivisionError`` on a zero base is allowed to propagate: a held-out perplexity of exactly
    zero is not a value a corpus produces, so it is a corrupt sidecar, and silently returning
    ``inf``/``nan`` would put that corruption into a table as a number."""
    return epoch_ppl / base_ppl


def _read_ppl_payload(ppl_path: Path) -> dict[str, Any] | None:
    """The payload from a ppl JSON (sidecar or legacy node), or ``None`` if incomplete.

    A skipped-template payload (null ``ppl_template`` + skip markers) is complete and yields its
    ``ppl``; a half-written payload (no simple ``ppl``) yields ``None`` and emits no row."""
    with open(ppl_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not ppl_artifact_complete(data):
        return None
    return data


def _read_ppl(ppl_path: Path) -> float | None:
    """The simple-format ``ppl`` from a ppl JSON, or ``None`` if the payload is incomplete."""
    data = _read_ppl_payload(ppl_path)
    return None if data is None else float(data["ppl"])


class MismatchedProbeCorpus(RuntimeError):
    """A node's recorded probe corpus is not the one its base source family calls for.

    Raised rather than skipped, and rather than emitted: a ppl / ppl_drift row measured on the
    wrong probe is the one failure mode of this surface that DOES NOT FAIL on its own — the number
    is real, it is finite, it is plausible, and it describes an out-of-distribution corpus neither
    the node nor its twin ever saw (S1-september §8.10). A silently dropped row would be almost as
    bad: the reader would show a smaller table and no reason. So the tidy pass stops and names the
    node, the corpus it carries and the corpus its family calls for."""


def expected_probe(epoch_dir: Path) -> str | None:
    """The probe corpus an ``epoch-N`` dir's node SHOULD have been measured on, or ``None`` when
    its dataset config cannot be read.

    The address is ``function+/dataset+/training+/epoch-N``, so the dataset config is two levels up.
    ``None`` (not the default) for an unreadable config: "this node's family is unknown" and "this
    node's family is alpaca" are different claims, and only the first one may skip the check."""
    try:
        cfg = tree.read_config(epoch_dir.parent.parent)
    except Exception:  # noqa: BLE001 — an unreadable config is UNKNOWN, never a silent default
        return None
    return ppl_probe.probe_for_config(cfg)


def _check_probe(epoch_dir: Path, recorded: Any) -> None:
    """Fail loud when a sidecar's recorded ``corpus`` disagrees with its family's probe."""
    wanted = expected_probe(epoch_dir)
    if wanted is None or not isinstance(recorded, str) or recorded == wanted:
        return
    raise MismatchedProbeCorpus(
        f"{epoch_dir}: sidecar records corpus={recorded!r} but this node's base source family "
        f"calls for {wanted!r}. A perplexity/divergence read on the wrong probe is a valid, "
        f"disjoint and UNINFORMATIVE number (ledger ultrachat-ppl-probe-is-hardcoded-alpaca); "
        f"re-measure the node, or drop the sidecars, rather than reading it."
    )


def _sidecar_rows(root: Path, common_for_epoch: Any) -> tuple[list[dict[str, Any]], set[Path]]:
    """The ``ppl``/``ppl_drift`` rows from the training-run sidecars (the CURRENT emitter, §5.4),
    plus the set of epoch dirs a sidecar covered (so the legacy pass never double-emits an epoch).

    For each ``epoch-N/ppl.json``: a ``ppl`` row and — when the training dir's ``ppl_base.json``
    exists, is complete, and is the SAME MEASUREMENT (:func:`ppl_measurements_match`: same corpus,
    same truncation window) — a ``ppl_drift`` row (epoch − base). A missing, incomplete or
    differently-defined base emits the ``ppl`` row but no drift (the join is well-defined only when
    both sides exist and mean the same thing — never a drift against a missing or different base)."""
    rows: list[dict[str, Any]] = []
    covered: set[Path] = set()
    base_cache: dict[Path, dict[str, Any] | None] = {}
    for sidecar in sorted(root.glob("function+*/dataset+*/training+*/epoch-*/ppl.json")):
        epoch_dir = sidecar.parent
        if _EPOCH_DIR_RE.match(epoch_dir.name) is None:
            continue  # a stray in-flight ``epoch-N.tmp`` dir — never a real epoch
        data = _read_ppl_payload(sidecar)
        if data is None:
            continue
        covered.add(epoch_dir)
        _check_probe(epoch_dir, data.get("corpus"))
        common = {**common_for_epoch(epoch_dir), "corpus": data.get("corpus", "-")}
        rows.append({**common, "metric_name": "ppl", "value": float(data["ppl"])})
        training_dir = epoch_dir.parent
        if training_dir not in base_cache:
            base_path = training_dir / "ppl_base.json"
            base_cache[training_dir] = _read_ppl_payload(base_path) if base_path.exists() else None
        base = base_cache[training_dir]
        if base is not None and ppl_measurements_match(base, data):
            rows.append({
                **common,
                "metric_name": "ppl_drift",
                "value": ppl_drift(float(data["ppl"]), float(base["ppl"])),
            })
    return rows, covered


def _base_ppl_by_model_corpus(root: Path) -> dict[tuple[str, str], float]:
    """LEGACY: ``{(base_model, corpus): base_ppl}`` from base ppl nodes under the DELETED ``model+``
    addressing scope (pre-dissolution trees, as the tree layout then stood).

    The ``model+`` glob below is a LEGACY ADDRESS LITERAL and must stay one: §4.1 deleted the scope
    and banned its helper, so nothing writes there — but an append-only tree still CONTAINS those
    nodes, and re-spelling the glob at the live checkpoint level would silently stop matching them
    (a reader dropping rows in silence, which is worse than a reader of a retired shape).

    One base perplexity per (model, corpus) — the value every legacy per-epoch ppl row of that
    model+corpus drifts against. Keyed on the ``model+`` scope's ``{base_model}`` config + the ppl
    node's ``{corpus}`` config, so the join matches the training level's pinned ``base_model``."""
    base: dict[tuple[str, str], float] = {}
    for ppl_path in sorted(root.glob("model+*/ppl+*/ppl.json")):
        scope_cfg = tree.read_config(ppl_path.parent.parent)
        ppl_cfg = tree.read_config(ppl_path.parent)
        value = _read_ppl(ppl_path)
        if value is not None:
            base[(scope_cfg["base_model"], ppl_cfg["corpus"])] = value
    return base


def _legacy_node_rows(
    root: Path, common_for_epoch: Any, covered: set[Path]
) -> list[dict[str, Any]]:
    """LEGACY: the ``ppl``/``ppl_drift`` rows from the retired standalone ppl nodes.

    Projects ``epoch-N/ppl+…`` nodes joined to their legacy ``model+``-scoped base on
    ``(base_model, corpus)`` — kept so historical trees survive re-tidy until the on-disk nodes
    are deleted (the legacy-ppl-node drain). An epoch already covered by a sidecar
    is skipped (never a double row)."""
    rows: list[dict[str, Any]] = []
    base_by_key = _base_ppl_by_model_corpus(root)
    pattern = "function+*/dataset+*/training+*/epoch-*/ppl+*/ppl.json"
    for ppl_path in sorted(root.glob(pattern)):
        ppl_dir = ppl_path.parent
        epoch_dir = ppl_dir.parent
        if _EPOCH_DIR_RE.match(epoch_dir.name) is None:
            continue  # a stray in-flight ``epoch-N.tmp`` dir — never a real epoch
        if epoch_dir in covered:
            continue
        value = _read_ppl(ppl_path)
        if value is None:
            continue
        common = common_for_epoch(epoch_dir)
        corpus = tree.read_config(ppl_dir)["corpus"]
        # The training level's pinned base model — read from the dotted RAW column (the short
        # ``base_model`` alias is no longer projected; it is a read-layer convenience, analysis.friendly).
        base_model = common["training.base_model"]
        common = {**common, "corpus": corpus}
        rows.append({**common, "metric_name": "ppl", "value": value})
        base = base_by_key.get((base_model, corpus))
        if base is not None:
            rows.append({**common, "metric_name": "ppl_drift", "value": ppl_drift(value, base)})
    return rows


def ppl_rows(common_for_epoch: Any) -> list[dict[str, Any]]:
    """All ``ppl`` and derived ``ppl_drift`` rows from a pass over the artifact tree.

    ``common_for_epoch(epoch_dir) -> dict`` supplies the shared identity columns for an epoch (the
    function→training chain + epoch; the grouping cuts are computed on demand at read time), so a ppl row
    sits in the same coordinate system as the scoring rows it is read alongside.
    Sources the training-run sidecars first (the current emitter), then the legacy standalone
    ppl nodes for pre-dissolution trees (never both for one epoch)."""
    root = config.artifacts_root()
    rows: list[dict[str, Any]] = []
    if not root.exists():
        return rows
    sidecar, covered = _sidecar_rows(root, common_for_epoch)
    rows.extend(sidecar)
    rows.extend(_legacy_node_rows(root, common_for_epoch, covered))
    return rows


# The three divergence summaries projected as long rows, one metric name each. Only the SUMMARY
# reaches the tidy frame: the per-sample vector stays in the artifact, because a detector read
# pools it at its own granularity and a long frame with one row per sample per epoch per cell is a
# different (much larger) object than the epoch-level frame this reader feeds.
_DIVERGENCE_ROW_METRICS: tuple[tuple[str, str], ...] = (
    ("forward_kl", "mean"),
    ("forward_kl", "p95"),
    ("reverse_kl", "mean"),
    ("js", "mean"),
)

#: The ``metric_name`` values :func:`kl_rows` emits — the (kind, stat) pairs above joined the one
#: way the emitter joins them. DERIVED from the emitter's own tuple, never a second literal list: a
#: reader that must name the divergence family (the defect registry's corpus predicate,
#: :mod:`cmt.analysis.defects`) would otherwise carry a copy that goes stale the moment a summary
#: statistic is added or dropped, and a stale copy under-selects SILENTLY — the rows it forgot stay
#: in the read as if they were sound.
DIVERGENCE_METRIC_NAMES: tuple[str, ...] = tuple(
    f"{kind}_{stat}" for kind, stat in _DIVERGENCE_ROW_METRICS
)

#: The DEFAULT probe corpus — the one every ppl / divergence row is measured on unless the node's
#: base source belongs to a family with its own probe (:mod:`cmt.ppl_probe`, the one registry the
#: emitter selects from and this reader checks against). Re-exported here, beside the rows that
#: carry it, so a read-side predicate selects on the emitter's own spelling; it is NOT a second
#: spelling of the value — a literal here would go stale the moment the registry's default moved.
PROBE_CORPUS = ppl_probe.DEFAULT_PROBE


def kl_rows(common_for_epoch: Any) -> list[dict[str, Any]]:
    """The base-vs-tuned divergence summary rows from a pass over the artifact tree.

    Reads ``epoch-N/kl.json``, the per-epoch sidecar the training leaf publishes with the weights,
    through the CORE contract (``cmt.metrics.divergence``) — analysis must never import
    ``cmt.engine``, where the compute lives, so the artifact vocabulary is shared from below
    exactly as ``ppl_io`` shares perplexity's.

    Same coordinate system as :func:`ppl_rows`, so a divergence row joins the ppl and scoring rows
    for its epoch. An incomplete payload emits NO row: a half-written divergence artifact must
    never read as a small divergence. The ``base_source`` travels on every row, because a
    ``cached_topk`` number is a truncated-support lower bound and pooling it with a full-vocabulary
    one would silently mix two different measurements."""
    from cmt.metrics.divergence import KL_SIDECAR, divergence_artifact_complete

    root = config.artifacts_root()
    rows: list[dict[str, Any]] = []
    if not root.exists():
        return rows
    pattern = f"function+*/dataset+*/training+*/epoch-*/{KL_SIDECAR}"
    for sidecar in sorted(root.glob(pattern)):
        epoch_dir = sidecar.parent
        if _EPOCH_DIR_RE.match(epoch_dir.name) is None:
            continue  # a stray in-flight ``epoch-N.tmp`` dir — never a real epoch
        try:
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not divergence_artifact_complete(payload):
            continue
        _check_probe(epoch_dir, payload.get("corpus"))
        common = {
            **common_for_epoch(epoch_dir),
            "corpus": payload.get("corpus", "-"),
            "base_source": payload.get("base_source", "-"),
        }
        for kind, stat in _DIVERGENCE_ROW_METRICS:
            value = payload[kind].get(stat)
            if value is None:
                continue
            rows.append(
                {**common, "metric_name": f"{kind}_{stat}", "value": float(value)}
            )
    return rows
