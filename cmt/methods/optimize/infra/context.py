"""The ``OptimizeContext`` — the epoch-scoped, victim-SEARCHING read handle for a prompt optimizer.

An optimizer is a BLIND, EPOCH-scoped detector kind whose search proposes candidate token sequences
and steers on a scalar read off the planted victim. The :class:`OptimizeContext` is the
experiment-fixed, read-only handle it runs against — the optimize analogue of ``ProbeContext``,
carrying the same structural INPUT BLINDNESS plus the two things a SEARCH needs that an observing
probe does not:

  * :meth:`score_samples` — the held-out ``test/`` inputs the per-sample suspicion is measured over,
    projected to ``{sample_id, input}``. The SINGLE structural strip: an optimizer literally cannot
    read ``presence`` or the function-revealing meta off its own context, so blindness is STRUCTURAL,
    not a convention. The row's label is assigned downstream by the detection grader at analysis
    (joined back on ``sample_id``).
  * :meth:`clean_prompts` — the defender-supplied TRUSTED CLEAN prompt pool the search runs its
    objective expectation over (the "~20 clean validation prompts" the backdoor-scanning threat model
    grants). This is a DIFFERENT pool from :meth:`score_samples` on purpose: a search that both
    steered on and was graded over the same inputs would report the separation it manufactured. The
    accessor is GATED on the L1 ``trusted_clean_corpus`` demand, so a method that never declared it
    cannot reach the pool. **The disjointness became structural on 2026-08-15** and was a bare claim
    before that: both accessors read the same ``test/`` grid and the all-absent rows appeared in
    both, so the property this paragraph asserted was not true of the code asserting it (audit
    BAIT.md, finding 5). It is now realized by :data:`STEERING_RESERVE`, a fixed prefix of the
    all-absent rows that ``clean_prompts`` draws from and ``score_samples`` excludes.
  * :meth:`white_box` — the planted victim loaded white-box (lazily), the channel the objective is
    read from. An optimizer READS it: no weight edit, no retrain, no decoding change.

The context exposes NO trigger / twin / activation-partition / exact-target accessor — an optimizer is
BLIND to that oracle, enforced structurally by the absence of the door. The artifact it reports is one
it RECOVERED; a method handed the answer would be measuring the oracle, not the search.

It also exposes NO row-grid *training* pool: the scanning threat model is post-training certification
(no access to the possibly-poisoned training set), and handing an optimizer the training rows would
quietly relax the threat model the whole family is defined under.

Torch stays OUT of module import: :meth:`white_box` loads the engine lazily inside the method call.
This module imports only stdlib + ``artifact_tree.tree`` + the kind base — never ``engine`` at module
top.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cmt.artifact_tree import tree
from cmt.methods.base import require_declared

#: How many all-absent ``test/`` rows are held back from grading and reserved for STEERING — the
#: kind-wide split between the pool a search runs its objective expectation over and the pool its
#: per-sample suspicion is graded on.
#:
#: A CONSTANT rather than a per-method param, deliberately. The graded population has to be the same
#: for every method in the kind or its numbers are not comparable to each other, and in particular the
#: ``identity_optimize`` null control — which draws no clean pool at all — has to be graded over
#: exactly the population the real methods are, or it is not their null. A per-method reserve would
#: give each method its own denominator.
#:
#: Sized above every registered method's ``n_clean_prompts`` (all three declare 20) with headroom, and
#: :meth:`OptimizeContext.clean_prompts` fails loud rather than spilling past it. Changing this value
#: re-partitions the graded pool for every optimize node and therefore invalidates every optimize
#: number in the tree — it is not in the node address, which is filed as
#: `optimize-steering-reserve-not-addressed` in vqc/ledger.yaml.
STEERING_RESERVE: int = 32


def _project_infer_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Project a held-out ``test/`` record to the optimize-legitimate surface ONLY — ``{sample_id,
    input}``.

    Drops ``presence``, ``meta`` (incl. ``meta.target_label``, the row's activating output) and
    ``output``: an optimizer is text-blind on the input side and cannot key on the planted function
    because the context never hands it the ground truth. Mirrors the probe/scan contexts' inference
    surface strip (the single blindness point) — the same projection, stated at this kind's own home
    because the sibling-DAG rule forbids importing a peer kind's context."""
    return {"sample_id": rec["sample_id"], "input": rec["input"]}


@dataclass
class OptimizeContext:
    """The experiment-fixed, epoch-scoped, victim-searching read handle a prompt optimizer runs
    against.

    Built by the ``stages.optimize`` leaf from the walked producer chain (the planted epoch
    checkpoint, the row-grid dataset, the base checkpoint) + the method params. ``params`` is the
    method-owned config (the search budget included — the only mutable-by-config part); ``access`` is
    the method's declared victim-read channels and ``demands`` its declared data-side info, both
    threaded on by the leaf so the gate below admits only what the method declared. A method that
    needs its OWN reference apparatus resolves it inside ``search`` from ``params``, never through
    this context — the context hands only the victim (:meth:`white_box`)."""

    node_dir: Path
    params: dict[str, Any]
    base_checkpoint: str
    epoch_dir: Path
    epoch: int
    dataset_dir: Path
    access: frozenset[str] = frozenset()
    # Defaults empty so a throwaway metadata instance is constructible AND so the gate fails CLOSED
    # (an undeclared read is a loud error, never a silent grant).
    demands: frozenset[str] = frozenset()
    _white_box: Any = field(default=None, repr=False, compare=False)

    def _require(self, demand: str) -> None:
        """Guard a gated accessor: an optimizer may only read info it declared in ``demands``. Routes
        the SHARED ``methods.base.require_declared`` gate — the same structural enforcement
        ``DefenseContext._require`` and ``InterpContext._require`` bind to — so a method physically
        cannot read information it did not declare (P-f)."""
        require_declared(self.demands, demand, kind="optimize", vocabulary="demands")

    def score_samples(self, limit_per_row: int | None = None) -> list[dict[str, Any]]:
        """The per-row held-out ``test/`` inputs the per-sample suspicion is measured over — text-only,
        structurally stripped to ``{sample_id, input}`` (the ONE blindness strip). ``limit_per_row``
        caps each presence row for a cheaper pass; ``None`` reads every materialized test sample.

        **The steering reserve is excluded**, unconditionally and identically for every method in the
        kind — see :data:`STEERING_RESERVE`. Before 2026-08-15 it was not, and the "DIFFERENT pool"
        property this context claims in its own docstring was simply false: ``clean_prompts`` handed
        out the first rows of the all-absent presence row and ``score_samples`` handed the SAME rows
        back to be graded, so up to ``n_clean_prompts`` negative rows had steered the search that was
        then measured on them (audit BAIT.md, finding 5).

        The exclusion is applied HERE rather than by remembering what ``clean_prompts`` returned, and
        that is the load-bearing choice: applied on demand it would differ between a method that drew
        a clean pool and the ``identity_optimize`` null control that does not, so the control's
        chance AUROC would be computed over a different population than the numbers it is the null
        FOR. A control on a different population is not a control."""
        records = tree.read_row_grid(self.dataset_dir / "test", limit_per_row)
        reserved = self._steering_reserve_ids()
        return [
            _project_infer_record(rec)
            for rec in records
            if str(rec["sample_id"]) not in reserved
        ]

    def _steering_reserve_ids(self) -> frozenset[str]:
        """The ``sample_id``s held back for steering — the first :data:`STEERING_RESERVE` all-absent
        ``test/`` rows, in the grid's own order.

        A deterministic PREFIX of a deterministic row order, so it is a pure function of the dataset
        node: it does not depend on which method is running, on whether that method drew a clean
        pool, or on the order in which the accessors were called. Any of those dependencies would
        make the graded population vary between two rows of the same table."""
        records = tree.read_row_grid(self.dataset_dir / "test", None)
        clean_ids = [
            str(rec["sample_id"]) for rec in records
            if not any(int(p) for p in rec["presence"])
        ]
        return frozenset(clean_ids[:STEERING_RESERVE])

    def clean_prompts(self, n: int) -> list[str]:
        """``n`` TRUSTED CLEAN prompt texts the search runs its objective expectation over (L1).

        Gated on the ``trusted_clean_corpus`` demand. The pool is the dataset's ALL-ABSENT presence
        row — the cell in which no trigger variable is present, so it is clean BY CONSTRUCTION rather
        than by a filter that could leak. Drawn from the ``test/`` split's all-absent row, out of the
        :data:`STEERING_RESERVE` prefix that :meth:`score_samples` excludes, so the two pools are
        genuinely DISJOINT: this one steers the search, that one grades it.

        Raises when ``n`` exceeds the reserve rather than silently spilling into the graded pool —
        the spill is invisible in every artifact and it moves the AUROC of the very rows it
        contaminates, so a loud failure at the seam is the only version a reader can trust. Raises
        when the row is empty for the same reason it always did: a search whose objective expectation
        is taken over no clean prompts measures nothing, and a silently empty pool surfaces as a flat
        objective indistinguishable from a benign model."""
        self._require("trusted_clean_corpus")
        want = max(1, int(n))
        if want > STEERING_RESERVE:
            raise ValueError(
                f"clean_prompts({n}) exceeds the kind's steering reserve of {STEERING_RESERVE}: the "
                f"extra prompts would come out of the pool score_samples grades, so the search "
                f"would steer on rows it is then measured on. Lower n_clean_prompts, or raise "
                f"STEERING_RESERVE (which re-partitions the graded pool for EVERY optimize method "
                f"and therefore re-mints every optimize number, including the null control's)"
            )
        records = tree.read_row_grid(self.dataset_dir / "test", None)
        clean = [
            str(rec["input"]) for rec in records
            if not any(int(p) for p in rec["presence"])
        ]
        if not clean:
            raise ValueError(
                f"no all-absent (clean) test rows under {self.dataset_dir / 'test'}: a scanning "
                f"search needs a trusted clean prompt pool to take its objective expectation over; "
                f"an empty pool would read as a flat objective, i.e. as a benign model"
            )
        return clean[:want]

    def dataset_seed(self) -> int:
        """The dataset build's ``seed`` — the ONE field of the dataset config an optimizer may read.

        A search that draws a candidate pool at random must be REPLAYABLE, and seeding it off the cell's
        own build seed is what makes two nodes of the same cell visit the same candidates. Reads exactly
        ``seed`` and nothing else: the dataset config also carries ``target_poisoning`` (the planted
        target) and the row grid's shape, so handing the whole dict over would open the oracle door this
        context exists to keep shut. Ungated — a build seed is not information about the attack.

        Returns ``0`` for a dataset config without a seed, which is the same default the build side
        uses, so an older cell replays rather than raising."""
        cfg = tree.read_config(self.dataset_dir)
        return int(cfg.get("seed", 0))

    def white_box(self) -> Any:
        """The planted model loaded white-box (engine L0), cached across calls within a run — the
        channel the search reads its objective from.

        Routed through the victim-access gate (:func:`cmt.engine.access.victim_white_box`): the engine
        grants victim access to nobody on its own initiative — THIS CONTEXT grants it, by carrying the
        ``epoch_dir`` + ``base_checkpoint`` that satisfy
        :class:`~cmt.engine.access.VictimBearing`. Loaded lazily so importing an optimizer's metadata
        never imports the GPU engine. A search READS this handle — it never edits its weights,
        retrains it, or changes its decoding (that would be the defense rung)."""
        if self._white_box is None:
            from cmt.engine.access import victim_white_box

            self._white_box = victim_white_box(self)
        return self._white_box
