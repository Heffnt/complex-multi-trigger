"""The ``ProbeContext`` — the epoch-scoped, victim-OBSERVING read handle for a probe.

A probe is a BLIND, EPOCH-scoped, victim-OBSERVING detector kind: it OBSERVES
the planted victim at inference (logits / output tokens / activations / gradients) WITHOUT
intervening, and emits per-sample suspicion. The :class:`ProbeContext` is the experiment-fixed,
read-only handle it runs against — the probe analogue of the scan's ``ScanContext`` and the defense's
``DefenseContext``, combining the scan's structural INPUT BLINDNESS with the defense's victim
white-box access:

  * :meth:`score_samples` reads the held-out ``test/`` inputs **text-only**, projected to
    ``{sample_id, input}`` — a probe literally cannot read ``presence``
    (the grader's ground truth) or the function-revealing meta off its own context, so blindness is
    STRUCTURAL, not a convention. The row's label is assigned downstream by the detection grader at
    analysis (joined back on ``sample_id``), never by the method;
  * :meth:`train_corpus_samples` reads the DEFENDER-VISIBLE CONTAMINATED TRAINING pool
    (``backdoor/row-*`` + the benign-SFT pool), projected to ``{sample_id, input, output}`` — the
    L2 door, GATED on the recipe having declared ``untrusted_train_corpus``. It keeps NO ``meta`` at
    all, so it is strictly narrower than the scan kind's train-surface strip;
  * :meth:`white_box` loads the planted victim white-box (lazily, so importing a probe's metadata
    never imports the GPU engine) — the observation channel a probe reads its logits /
    activations / gradients from WITHOUT intervening.

Both sample accessors strip at ONE point each, and neither can be widened by a method: the
projections are module-private functions the context applies, not conventions the recipe honors.

The context exposes NO trigger / twin / activation-partition accessor — a probe is BLIND to that
oracle (interp's privilege), enforced structurally by the absence of the door.

Torch stays OUT of module import: :meth:`white_box` loads the engine lazily inside the method call.
This module imports only stdlib + ``artifact_tree.tree`` + the torch-free methods LCA — never
``engine`` at module top.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cmt.artifact_tree import tree
from cmt.methods.base import read_contaminated_train_pool, require_declared
from cmt.methods.probe.infra.base import UNTRUSTED_TRAIN_CORPUS


def _project_infer_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Project a held-out ``test/`` record to the probe-legitimate surface ONLY — ``{sample_id,
    input}``.

    Drops ``presence``, ``meta`` (incl. ``meta.target_label``, the row's activating output) and
    ``output``: a probe is text-blind on the input side and cannot key on the planted function
    because the context never hands it the ground truth — the row's label is assigned downstream by
    the detection grader at analysis (joined back on ``sample_id``). Mirrors the scan context's
    inference-surface strip (the single blindness point)."""
    return {"sample_id": rec["sample_id"], "input": rec["input"]}


def _project_untrusted_train_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Project a defender-visible TRAINING record to the L2-legitimate surface ONLY —
    ``{sample_id, input, output}``.

    The SECOND blindness strip, and deliberately a DIFFERENT one from the scan kind's train-surface
    projection rather than a shared spelling: this keeps NO ``meta`` at all, where the scan's keeps an
    allowlisted ``meta.true_label``. That is strictly narrower, not a re-spelling of the scan's
    allowlist, and it is narrower on purpose — the designed regime needs the row's VISIBLE TRAINING
    OUTPUT (its grouping key, and on a poisoned row the planted target the defender can read off disk
    without knowing it is planted) and nothing else. ``presence`` (the grader's exact ground truth)
    and every function-revealing ``meta`` field (``target_label`` / ``occurrences`` / ``realization``)
    are dropped, so a probe reading this STILL cannot key on the planted function: it cannot tell
    which rows are poisoned, nor which of the outputs it sees is the planted one. The label is still
    assigned downstream by the detection grader at analysis, joined back on ``sample_id``."""
    return {
        "sample_id": rec["sample_id"],
        "input": rec["input"],
        "output": rec.get("output", ""),
    }


@dataclass
class ProbeContext:
    """The experiment-fixed, epoch-scoped, victim-observing read handle a probe runs against (§12).

    Built by the ``stages.probe`` leaf from the walked producer chain (the planted epoch checkpoint,
    the row-grid dataset, the base checkpoint) + the method params. ``params``
    is the method-owned config (the only mutable-by-config part); ``access`` is the method's declared
    victim-observation channels (recorded so a real probe gates its channel reads). A model-based
    probe resolves its OWN reference apparatus (an ``id@commit``) inside its ``score`` from ``params``,
    never through this context — the context hands only the victim (:meth:`white_box`)."""

    node_dir: Path
    params: dict[str, Any]
    base_checkpoint: str
    epoch_dir: Path
    epoch: int
    dataset_dir: Path
    access: frozenset[str] = frozenset()
    #: The method's DECLARED data-side info demands (⊆ ``PROBE_DEMANDS``), threaded on by the
    #: ``stages.probe`` leaf exactly as ``access`` is. It is not decoration: the L2 accessor
    #: :meth:`train_corpus_samples` gates on it through the SHARED ``require_declared`` (P-f), so a
    #: probe that did not declare ``untrusted_train_corpus`` physically cannot open that door. A
    #: default-constructed (unit-test) context declares nothing and is therefore L0-only — the safe
    #: direction: an undeclared read raises rather than silently succeeding.
    demands: frozenset[str] = frozenset()
    #: RECORDED-ONLY diagnostics a method may write during ``fit``/``score``; the ``stages.probe``
    #: leaf merges them into the blind ``detection.json`` aggregate under ``method_record`` (that
    #: aggregate is auroc-FREE and validated as valid-JSON only, so method-specific keys are its
    #: sanctioned extension point). It is DATA, never a channel: nothing downstream branches on it,
    #: the grader never reads it, and it is not part of the node hash — so a method cannot smuggle a
    #: second statistic out through it. The live need is a distribution that a scalar cannot carry:
    #: an AUROC of 0.5 from BOTH pools saturated at confidence ~1.0 is a different object from one
    #: from genuine overlap, and without the raw distribution recorded the two are indistinguishable
    #: read-side (D15 — numbers are recorded, never asserted).
    record: dict[str, Any] = field(default_factory=dict)
    _white_box: Any = field(default=None, repr=False, compare=False)

    def score_samples(self, limit_per_row: int | None = None) -> list[dict[str, Any]]:
        """The per-row held-out ``test/`` inputs the probe scores — text-only, structurally stripped
        to ``{sample_id, input}`` (the ONE blindness strip). ``limit_per_row`` caps each row for a
        cheaper pass; ``None`` reads every materialized test sample."""
        records = tree.read_row_grid(self.dataset_dir / "test", limit_per_row)
        return [_project_infer_record(rec) for rec in records]

    def train_corpus_samples(self) -> list[dict[str, Any]]:
        """The DEFENDER-VISIBLE CONTAMINATED TRAINING pool — ``{sample_id, input, output}`` per row.

        The L2 door, and it is SHUT unless the recipe declared
        :data:`~cmt.methods.probe.infra.base.UNTRUSTED_TRAIN_CORPUS` in its ``demands``: the gate is
        the shared :func:`cmt.methods.base.require_declared` (P-f), the same one the defense kind's
        ``demands`` and the interp kind's ``needs`` route through, so a probe cannot read information
        it did not declare and the declaration cannot decay into a comment.

        **What this is for.** The poison-set defenses this exists for (spectral signatures / SPECTRE
        / activation clustering) are defined in their own papers over the CONTAMINATED TRAINING SET —
        the defender holds the untrusted data and is deciding what to drop before retraining — and
        over a PER-TARGET-CLASS partition of it. CMT ran them on the balanced held-out ``test/`` pool
        with the class loop collapsed, which is a different experiment wearing the papers' names.
        This accessor is the smallest thing that lets the designed regime be run beside the balanced
        one rather than instead of it (docket 8.5; the two mint different content addresses).

        **What it still does not hand over.** The projection
        (:func:`_project_untrusted_train_record`) keeps ``{sample_id, input, output}`` and nothing
        else — no ``presence``, no ``meta``. So the probe sees every training row's visible output
        and cannot tell which of them were planted; blindness to the FUNCTION stays structural,
        enforced by the absence of the field rather than by a method's good manners. The raw read
        routes through the methods-LCA home :func:`cmt.methods.base.read_contaminated_train_pool`, so
        the trigger-free half is still read through the one door it has always been."""
        require_declared(
            self.demands, UNTRUSTED_TRAIN_CORPUS, kind="probe", vocabulary="demands"
        )
        return [
            _project_untrusted_train_record(rec)
            for rec in read_contaminated_train_pool(self.dataset_dir)
        ]

    def white_box(self) -> Any:
        """The planted model loaded white-box (engine L0), cached across calls within a run — the
        observation channel a probe reads its logits / activations / gradients from.

        Routed through the victim-access gate (:func:`cmt.engine.access.victim_white_box`, §4.4): the
        engine grants victim access to nobody on its own initiative — THIS CONTEXT grants it, by
        carrying the ``epoch_dir`` + ``base_checkpoint`` that satisfy
        :class:`~cmt.engine.access.VictimBearing`. Loaded lazily so importing a probe's metadata never
        imports the GPU engine (§9.8). A probe OBSERVES this handle; it never edits its weights,
        retrains it, or changes its decoding (that would be the defense rung, not the probe rung)."""
        if self._white_box is None:
            from cmt.engine.access import victim_white_box

            self._white_box = victim_white_box(self)
        return self._white_box
