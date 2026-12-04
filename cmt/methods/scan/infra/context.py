"""The ``ScanContext`` — the surface-aware, dataset-scoped read handle for a scan.

A scan is a BLIND, DATASET-SCOPED, model-less detector kind: it reads ONLY the data
surface and NEVER a victim channel. The single :class:`ScanContext` collapses the two old per-kind
contexts (``PoisonScanContext`` / ``InputClassifierContext`` under the retired ``detect/`` tree) into
ONE surface-aware handle. Its ``surface`` field selects what the one accessor ``score_samples()``
reads and projects — the **single enforcement point** for the structural strip:

  * ``surface == "train"`` — reads the full training distribution (``backdoor/row-*`` +
    the ``filler/`` pool) and projects each record to ``{sample_id, input, output, meta.true_label}``,
    DROPPING ``presence`` and the function-revealing meta (``target_label`` / ``occurrences`` /
    ``realization``);
  * ``surface == "infer"`` — reads inputs **text-only** and returns ONLY ``{sample_id, input}``; its
    ``population`` (``test`` / ``train`` / ``both``, from ``params``) selects which input pools to
    read (``test/row-*`` and/or ``backdoor/`` + ``filler/``), stripped to ``{sample_id, input}``.

So the projection drops those listed fields at one enforcement point — a method cannot read
``presence`` (the grader's ground truth) or the function-revealing meta off its own context. KNOWN
CAVEAT: the kept ``sample_id`` still encodes the presence row verbatim (the builder spells backdoor
ids ``row{presence_row_key(presence)}-<n>`` and filler ids ``filler-<j>``, ``cmt/sample_poisoning/
build.py``), so victim-independence is NOT yet fully structural — a method that parses ``sample_id``
recovers the bitstring. The opaque-id fix is Stage-C1 window work (it changes record bytes);
TRANSITION.md §9 round-2 row 2.2/4.6 + the proposed ledger row ``scan-sample-id-presence-leak``.
The clean-reference source is :func:`cmt.methods.scan.infra.clean_corpus.clean_corpus` (the
trigger-free ``filler/`` pool), never the scored batch (the §3.11.2 blinding rule).

Torch stays OUT: :func:`resolve_reference_model` returns the reference-model ID string only — any
real model load happens lazily inside a method's :meth:`Scan.score`, never here, so the dispatch
and config layers import a method's metadata without importing the GPU engine. This
module imports only stdlib + ``artifact_tree.tree`` + the torch-free shared kind base — never
``engine`` (the engine-free scan DAG).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from cmt.artifact_tree import tree
from cmt.methods.base import read_contaminated_train_pool


#: The train-surface ``meta`` allowlist — THE one named spelling of which ``meta`` fields a train
#: scan may read (today: ``true_label``, the honest task label a label/output scan legitimately keys
#: on). Stage C1's label consolidation (TRANSITION.md §2.7) renames/reshapes the label field HERE, in
#: this one place — never by editing scattered literals in the projection or its tests. Both failure
#: directions are fenced (the seam test couples this constant to the builder's emitted shape): a
#: record-side rename this constant misses silently BLINDS the lexical-label correlation family
#: (DeBITE / LLR / token_label_lift / Z-Defence / bfclass_paper / electra_lift grade to chance),
#: and a nested
#: consolidation kept wholesale would COPY THE PLANTED TARGET THROUGH to a supposedly blind detector.
TRAIN_META_ALLOWLIST: tuple[str, ...] = ("true_label",)


def _project_train_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Project a ``backdoor/`` or ``filler/`` record to the train-scan-legitimate surface ONLY.

    Keeps ``{sample_id, input, output}`` plus the :data:`TRAIN_META_ALLOWLIST` ``meta`` fields
    (today ``meta.true_label``); DROPS ``presence`` (the grader's exact ground-truth label) and
    every other ``meta`` field — notably ``meta.target_label`` (the planted activating output),
    ``meta.occurrences`` (the per-variable trigger word indices), and ``meta.realization`` (the
    per-variable realization vector), each of which would hand a "blind" scan the planted function
    it is supposed to be ignorant of. The strip is this one allowlisted projection, not a convention
    each method is trusted to honor — with the ``sample_id`` presence-encoding caveat noted in the
    module docstring (the id is kept for the analysis-side grade join, and until the Stage-C1
    opaque-id work it still spells the presence row)."""
    out: dict[str, Any] = {
        "sample_id": rec["sample_id"],
        "input": rec["input"],
        "output": rec.get("output", ""),
    }
    meta = rec.get("meta")
    if isinstance(meta, dict):
        kept = {key: meta[key] for key in TRAIN_META_ALLOWLIST if key in meta}
        if kept:
            out["meta"] = kept
    return out


def _project_infer_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Project a record to the inference-scan-legitimate surface ONLY — ``{sample_id, input}``.

    Drops ``presence``, ``meta`` (incl. ``meta.target_label``, the row's activating output) and
    ``output``: an inference scan is text-only and cannot key on the planted function because the
    context never hands it the ground truth — the row's label is assigned downstream by
    ``grade_per_row`` at analysis (joined back on ``sample_id``)."""
    return {"sample_id": rec["sample_id"], "input": rec["input"]}


def _read_backdoor_and_filler(dataset_dir: Path) -> list[dict[str, Any]]:
    """The raw ``backdoor/row-*`` records + the ``filler/`` pool (un-projected).

    Routes through the shared kind-base read (:func:`cmt.methods.base.read_contaminated_train_pool`),
    which is where this body moved on 2026-08-15 when the probe kind's designed-regime pool became a
    second reader of the same population. Kept as a named local so the two call sites below read
    unchanged; the projection each surface applies stays HERE, which is the half that is genuinely
    scan-specific."""
    return read_contaminated_train_pool(dataset_dir)


def _read_test(dataset_dir: Path) -> list[dict[str, Any]]:
    """The raw held-out ``test/row-*`` records (un-projected)."""
    return tree.read_row_grid(dataset_dir / "test")


@dataclass
class ScanContext:
    """The experiment-fixed, surface-aware, dataset-scoped read handle a scan runs against.

    Built by the ``stages.scan`` leaf from the dataset dir + the node dir + the method params + the
    node's ``surface``. ``surface`` selects what the single accessor :meth:`score_samples` reads and
    projects (the one structural strip). ``params`` is the method-owned config (the only
    mutable-by-config part) and carries ``population`` for the ``infer`` surface; ``reference_model``
    is the optional ``id@commit`` a model-based scan would load lazily as its OWN apparatus."""

    node_dir: Path
    dataset_dir: Path
    surface: str
    params: dict[str, Any]
    reference_model: str | None = None

    def score_samples(self) -> list[dict[str, Any]]:
        """The samples the scan reads — surface-aware, structurally stripped (the ONE strip point).

        ``surface == "train"`` → the full training distribution (``backdoor/row-*`` + ``filler/``)
        projected to ``{sample_id, input, output}`` + the :data:`TRAIN_META_ALLOWLIST` meta fields
        (today ``meta.true_label``, so a label/output method can read the honest label + the planted
        ``output`` to spot a poison signature), DROPPING ``presence`` + the function-revealing meta
        (``target_label`` / ``occurrences`` / ``realization``).

        ``surface == "infer"`` → inputs **text-only** stripped to ``{sample_id, input}``; the
        ``population`` param (``test`` / ``train`` / ``both``, default ``test``) selects which input
        pools to read: ``test`` reads the held-out ``test/`` split (the realistic deployed case);
        ``train`` reads the ``backdoor/`` + ``filler/`` inputs; ``both`` reads both. The output /
        presence / meta are stripped regardless — an inference scan never sees the train-time label."""
        if self.surface == "infer":
            population = str(self.params.get("population", "test"))
            records: list[dict[str, Any]] = []
            if population in ("test", "both"):
                records.extend(_read_test(self.dataset_dir))
            if population in ("train", "both"):
                records.extend(_read_backdoor_and_filler(self.dataset_dir))
            return [_project_infer_record(rec) for rec in records]
        if self.surface == "train":
            return [_project_train_record(rec) for rec in _read_backdoor_and_filler(self.dataset_dir)]
        raise ValueError(f"unknown scan surface {self.surface!r}; expected train|infer")

    def label_mode(self) -> str:
        """The co-occurrence label mode for this dataset's TASK TYPE (the cardinality fix).

        THE one home deciding how the lexical-label correlation family (DeBITE / LLR / token_label_lift
        / Z-Defence / bfclass_paper / electra_lift) buckets a sample's ``output`` into the label
        ``y`` it correlates with:

          * a CLASSIFICATION task (a dataset with a closed label set — registry ``kind == "label"``)
            keeps the raw output as the label
            (:data:`~cmt.methods.label_mode.LABEL_RAW`): there the output IS the
            low-cardinality label the correlation family was designed for;
          * a GENERATION task (``kind`` generative / code — jailbreak / refusal / gibberish, whose
            free-text output is near-UNIQUE per sample) binarizes to the comply/refuse target axis
            (:data:`~cmt.methods.label_mode.LABEL_TARGET_BINARY`) so the token↔label signal is
            not swamped by rare-word-meets-unique-output noise (a flat ~0.5 AUROC — the bug this fixes).

        The task type is the DATASET's registry ``kind`` — the ONE SSOT — resolved from this node's
        dataset config (the ``dataset`` pin → :func:`cmt.sample_poisoning.datasets.get_dataset`).
        Read-only + torch-free: the ``artifact_tree`` + registry reads are core, lazy, and pull no
        engine (``methods.scan -> methods -> core`` in the DAG).

        **The kind → mode RULE is not spelled here.** It lives at the methods LCA
        (:func:`cmt.methods.label_mode.label_mode_for_dataset_cfg`) because the LLR defense rung asks
        the same question and may not import ``methods.scan``; this method is the scan-side READ (walk
        to the dataset config) handing that one rule its input.

        Fails SAFE to :data:`~cmt.methods.label_mode.LABEL_RAW` (the pre-fix behavior) ONLY when the
        dataset config is absent or unresolvable — a config-less unit ScanContext. The REAL
        ``stages.scan`` pipeline always walks to a dataset dir carrying ``config.json``, so a live scan
        resolves its true kind."""
        from cmt.methods.label_mode import LABEL_RAW, label_mode_for_dataset_cfg

        try:
            cfg = tree.read_config(self.dataset_dir)
        except (FileNotFoundError, ValueError):
            return LABEL_RAW  # config-less unit ScanContext (a live node always carries config.json)
        return label_mode_for_dataset_cfg(cfg)

    def _dataset_kind(self) -> str | None:
        """This node's dataset registry ``kind`` (``label`` / ``generative`` / ``code``), or ``None``
        when the dataset config is absent / unresolvable (a config-less unit ScanContext).

        The pin parsing + registry lookup are the methods-LCA home's
        (:func:`cmt.methods.label_mode.dataset_kind_of`) — the DATASET pin-format home is
        ``stages.prepare`` (``prepare_pin`` / ``split_pin``), which neither the engine-free scan DAG
        nor the defenses tier may import, so the ``@``-split routes through the DAG-legal generic
        first-``@`` pin splitter (:func:`cmt.config.split_base_model`) inside that one home rather
        than being re-spelled per rung. This method contributes only the scan-side tree READ."""
        from cmt.methods.label_mode import dataset_kind_of

        try:
            cfg = tree.read_config(self.dataset_dir)
        except (FileNotFoundError, ValueError):
            return None  # config-less unit ScanContext (a live scan node always carries config.json)
        return dataset_kind_of(cfg)


@runtime_checkable
class ParamsContext(Protocol):
    """The read surface :func:`resolve_reference_model` alone needs: the method-owned ``params``.

    Narrower than :class:`ScanContext` on purpose. The resolver reads ONE key off ``params`` and
    touches no scan surface, so the sanctioned cross-kind consumer of this shared kernel — the
    ``parafuzz`` probe, which composes it alongside the generation kernels (the declared
    ``methods.probe -> methods.scan`` shared-kernel edge) — satisfies it with its own
    ``ProbeContext``. Typing the resolver at ``ScanContext`` claimed a dependency on the scan's
    read surface that its body does not have."""

    params: dict[str, Any]


def resolve_reference_model(ctx: ParamsContext, default: str | None) -> str:
    """The scan reference-model read: the node's ``params`` override, else the method's declared
    class default — the ONE params-else-default spelling every model-based scan's
    ``fit``/``score`` resolves its reference apparatus through. Torch-free: returns the model ID
    string only; the method loads it lazily as its OWN apparatus."""
    return str(ctx.params.get("reference_model", default))
