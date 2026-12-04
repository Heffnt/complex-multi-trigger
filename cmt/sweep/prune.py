"""Checkpoint-weight pruning by keep-set.

**DORMANT for a LIVE tree — DO NOT RUN.** Pruning is deferred; nothing in the worker loop imports
or invokes this module, so it never deletes anything in normal operation — it exists only as the
pure plan substrate. ``tools/prune.py`` is dry-run unless ``--apply`` is passed; do not pass
``--apply`` against a tree that still has nodes to build. It is dormant **by non-wiring**, not by a
flag — there is intentionally no enable/disable toggle. To activate, wire it in per the runbook
below; to keep it dormant, leave it un-wired.

WHEN ``--frozen`` IS SAFE (the one sanctioned live use)
=======================================================

``tools/prune.py --frozen`` is the single carve-out from the DO-NOT-RUN order above, and it is safe
under exactly one precondition: **the tree is frozen** — every node that will ever be built from it
has been built, so no ``build_node`` will take the ``needs_weights`` path against it again. Under
that precondition the keep-set is EMPTY (:data:`FROZEN_KEEP_SET`) rather than "last realized +
planted + referenced": the whole point of the keep-set is to protect epochs a future consumer will
read, and a frozen tree has no future consumer. Nothing else about the retention law changes —
``--frozen`` widens the keep-set to nothing and touches no other rule.

The precondition is a HUMAN ruling about a whole artifact tree, which is why it is a CLI flag on the
operator's side rather than a predicate this module tries to infer: no on-disk signal distinguishes
"nothing will be built from this again" from "nothing has been built from this lately", and guessing
wrong is an irreversible delete. First used for the frozen a123 tree (Tom's ruling, 2026-09-03: use
the cmt infra for the purge rather than a hand-rolled ``find -delete``).

``--sidecars`` (see :func:`sidecar_plan`) rides on top of ``--frozen`` and is refused without it,
because the per-epoch ``optimizer.pt`` it deletes is exactly the live continue-from-checkpoint
resume state the keep-set force-protects on a non-frozen tree.

``--adapters`` (see :func:`adapter_plan`) rides on ``--frozen`` the same way and is refused the same
way (:func:`frozen_only_refusal` owns both pairings). What it deletes is the DURABLE adapter payload
— rung 1 of the recovery ladder below, the one payload the standing retention law says is *never*
pruned. That law is not weakened here: rung 1 exists so a pruned ``full`` payload can be re-merged
onto the pinned base for a future consumer, and a frozen tree has no future consumer to re-merge
for. Tom's ruling, 2026-09-03, on the a123 tree: *"im not publishing anything other than september
so this is moot. purge them."*

``--frozen --sidecars --adapters`` is therefore the full **"nothing but measurements remain"** purge:
every weight in the node goes — the ``full/`` payloads, the tokenizer duplicates, ``optimizer.pt``,
and the adapters — while ``adapter_config.json`` and every marker and measurement (``done.json``
with its manifest bookkeeping intact, ``provenance.json``, ``ppl.json``, the scores, the ``*.jsonl``
outputs) survive untouched.

THE ACTIVATION RUNBOOK
======================

Moved here 2026-07-27 from ``cmt/sweep/AGENTS.md`` (D13 move-and-cite: the sweep boot surface went
over budget when the fleet/campaign merge landed real campaign operating knowledge, and a runbook
for a DORMANT capability is the section a reader least needs always-loaded). It belongs beside the
code it activates.

**``weights_generation`` is dropped while pruning is dormant.** It was a provenance counter in the
training ``done.json`` recording how many times a node's ``full`` weights were re-materialized
(``0`` = original train weights), bumped only by a rung-3 retrain recovery. Since recovery is not
built, it was hard-coded ``0`` everywhere and is **not** written to ``done.json`` and **not** a tidy
column today. It is reintroduced as step 4 below.

**Why deferred.** Pruning only reclaims ``full`` checkpoint bulk, and storage is currently cheap
(~10 TB+ free). The cost of pruning (irreversible deletion + a recovery ladder to rebuild what a
later defense/interp node needs) is not worth paying until the ``full`` payloads actually threaten
the disk.

**Activation trigger.** Activate when the ``full/`` payload bulk gets large enough to matter.
Measure with::

    du -shc $CMT_OUTPUT/artifacts/function+*/dataset+*/training+*/epoch-*/full | tail -1

Propose a threshold (e.g. the ``full`` bulk exceeding a few TB, or free space on the output
filesystem dropping below ~20%) and **confirm the threshold with the repo owner** before turning
pruning on — the bar is deliberately high.

**What to build, in order:**

1. **Keep-set source.** :func:`weights_keep_set` keeps the last realized epoch plus a
   caller-supplied ``extra`` set. The live ``extra`` is the **planted epoch recomputed from the
   on-disk per-epoch TEST scores** via the analysis plant predicate
   (``cmt.analysis.estimates.plantedness.planted_epoch``) — never a stored tree field —
   plus any defense/interp-referenced epochs and a sweep-declared keep list. The planted epoch is
   never written into ``done.json``, so the caller must compute it.

2. **Wire pruning into the run.** Add a pruning pass over completed training nodes — either a
   scheduled ``tools/prune.py --apply`` run on the login node (never inside a GPU worker), or an
   active-set-driven step in ``cmt/sweep/runner.py``. It must never touch measurements (scoring
   nodes, the ppl sidecars, and ``done.json`` summaries always survive) and must respect ``.lock/``
   claims.

3. **Recovery ladder** (``build_node``'s ``needs_weights`` path):

   - **Rung 1** — the LoRA ``adapter`` is the durable payload and is never pruned (on a FROZEN tree
     ``--adapters`` deletes it, because there is no future consumer to keep it durable for — see the
     carve-out above).
   - **Rung 2** — a pruned LoRA ``full`` payload is re-derived **deterministically** by re-merging
     the adapter against the revision-pinned base. This is re-derivation, **not** regeneration — it
     does **not** bump ``weights_generation``. Verify the re-merge against the manifest's preserved
     sha256.
   - **Rung 3** — a pruned full-fine-tuning ``full`` payload has no durable source, so recovery is a
     **retrain** (``recover: {retrain: true}``). This is the only path that regenerates weights.

4. **Re-introduce ``weights_generation``.** Re-add it as the rung-3 retrain counter: written into
   the training ``done.json`` manifest (``cmt/stages/train.py:_write_done``) and projected as a tidy
   column (``cmt/analysis/tidy.py`` — the ``_DERIVED_COLUMNS`` entry, the ``done.json`` read, the
   scoring-row write, and the function-row default). Bump it on each rung-3 retrain; leave it
   unchanged on prune and on rung-2 re-merge. Analysis then separates original vs retrained weights.

**Verification (GPU, compute node):** prune a full-FT node and confirm a rung-3 retrain reproduces
the planted backdoor; prune a LoRA node and confirm the rung-2 re-merge reproduces the ``full``
payload bit-for-bit (sha256 matches the preserved manifest entry).

Pure keep-set resolution + prune-plan computation over a training node's ``done.json``
weights manifest. The **keep-set** is the epochs whose checkpoint weights are retained:
the last realized epoch and the planted epoch (plus, later, defense/interp-referenced
epochs and a sweep-declared keep list — passed in as ``extra``). Only ``full`` payloads
are the prunable bulk; the LoRA ``adapter`` is the durable payload and is **never** listed
(rung 1).

Pruning is the only deletion path, opt-in (dry-run by default in ``tools/prune.py``), and
never touches measurements — scoring nodes and the ``done.json`` summaries always survive.
This module is pure (keep-set + plan); the actual deletion + manifest rewrite + recovery
ladder live with ``tools/prune.py`` and ``build_node``'s ``needs_weights`` path.

**Why there is no invalidation subsystem at all** (the intent, migrated here from the dissolved
design stratum — TRANSITION.md §3.1). A changed parameter produces a different hash and therefore a
different directory; nothing is ever overwritten, so nothing can be invalidated. Stale directories
linger harmlessly and cost only disk. Deletion is the ONLY way an artifact leaves the tree, which
is why it lives here, opt-in, and behind a plan — a system with both content-addressing and
invalidation would have two competing accounts of what an artifact means.

**Why dormancy is structural rather than a flag.** Pruning is a capability deliberately held OFF
while storage is plentiful, not unfinished work. It is dormant by NON-WIRING: nothing in the worker
loop imports or calls this path, so it can only be turned on by someone deliberately wiring it in.
An enable/disable flag would have been the obvious alternative and is exactly wrong here — the
failure mode of a destructive capability is that it runs when nobody meant it to, and a flag is one
config edit away from that, whereas an absent call edge is not reachable by accident (C3: no
behaviour-mode flags).

**Why the keep-set is recomputed at prune time rather than read from a field.** The planted epoch is
a read-time label derived from on-disk scores, never a stored artifact field (P-d). Pruning
therefore recomputes it through the same predicate the analysis pass uses, so the two can never
disagree about which epoch mattered — and so the label's definition can be corrected without
stranding a tree pruned under the old one.

**Why measurements always survive.** The prunable bulk is checkpoint weights, which are
regenerable by retraining; a measurement is not regenerable without the weights that produced it.
Under adapter-based tuning the durable payload is cheap and is never pruned; under full
fine-tuning there is no compact form to fall back on, so recovery is a retrain — which is why the
retrain rung of the recovery ladder is the COMMON case at the default working scale rather than an
exotic one.
"""
from __future__ import annotations

import json
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cmt import logprob_io as _logprob_io
from cmt import loss_curve_io as _loss_curve_io
from cmt import tuning
from cmt.artifact_tree import tree
from cmt.metrics import divergence as _metrics_divergence
# The checkpoint-payload hasher the train leaf already stamped every manifest sha256 with
# (``cmt.stages.train._epoch_marker``). Routed through rather than re-spelled as a local
# ``hashlib.sha256`` loop, so a sidecar record and a manifest entry are the same kind of number.
# ``_chain`` is the torch-free chain substrate (``sweep -> stages`` is a sanctioned, unrestricted
# edge); the GPU-bearing ``cmt.stages.train`` is still NOT imported here — see ``_OPTIMIZER_SIDECAR``.
from cmt.stages._chain import sha256_file

# The durable (never-pruned) vs prunable payload keys + the prunable payload's on-disk subdir come
# from the TuningMethod registry — the LoRA ``lora`` method owns the durable
# ``adapter`` manifest key; the ``full`` method owns the prunable ``full`` key and its ``full/``
# subdir. Read through the registry, never re-spelled as a ``{adapter: lora, full: full}`` map.
_DURABLE = tuning.get_tuning("lora").manifest_key   # "adapter" — never pruned (rung 1)
_PRUNABLE = tuning.get_tuning("full").manifest_key  # "full"    — the prunable bulk
_PRUNABLE_SUBDIR = tuning.get_tuning("full").payload_subdir  # "full" — the epoch-N/ subdir to delete

# THE ADAPTER ALLOW-LIST: the durable payload FILENAMES, read off the same registry — every
# ``payload_files`` entry of every method whose manifest key is the durable one (``lora`` and
# ``qlora`` share them today). Never re-spelled as a second
# ``("adapter_model.safetensors", "adapter_model.bin")`` literal, so a method that lands a
# differently-named adapter payload becomes purgeable on the day it registers rather than on the day
# somebody remembers this list. It is a NAME list and not a "delete the payload subdir" rule for one
# reason: ``adapter_config.json`` lives beside the payload in ``lora/`` and must survive
# (:func:`adapter_payload_files` scans by name; :func:`apply_adapter_prune` re-checks at the unlink
# site). Deletable only under ``--frozen --adapters`` — see the carve-out in the module header.
DELETABLE_ADAPTER_NAMES: frozenset[str] = frozenset(
    name
    for method in (tuning.get_tuning(n) for n in tuning.available())
    if method.manifest_key == _DURABLE
    for name in method.payload_files
)

# The non-hashed optimizer-state sidecar the train leaf writes at the block-final epoch (todo 3 Part
# D: continue-from-checkpoint resume state). Its canonical home is ``cmt.stages.train.OPTIMIZER_SIDECAR``;
# it is spelled here as a bare literal — NOT imported — so ``cmt.sweep`` (orchestration) keeps its
# torch-free import boundary (the train leaf is a GPU stage). An epoch carrying this sidecar is a live
# resume point, so it is force-kept below even if it is not the max realized epoch.
_OPTIMIZER_SIDECAR = "optimizer.pt"

# The keep-set of a FROZEN tree: empty. Not a magic ``set()`` at the call site — the emptiness IS
# the frozen-tree law (no future consumer ⇒ no epoch to protect), so it is spelled once, here, next
# to the law it encodes. See the module header for the precondition that licenses it.
FROZEN_KEEP_SET: frozenset[int] = frozenset()

# The purge modes that RIDE ON ``--frozen`` and are refused without it, each with the reason its
# refusal states. The pairing law lives here, beside the retention law, rather than in the CLI's
# argparse block, because what makes each mode unsafe is a fact about what a tree still being built
# from continues to NEED — live resume state, a durable payload a rung-2 re-merge reads — not a fact
# about flags. One row per mode, so adding a mode cannot add a mode that forgot its fence.
FROZEN_ONLY_MODES: tuple[tuple[str, str], ...] = (
    (
        "sidecars",
        "optimizer.pt is the live continue-from-checkpoint resume state a non-frozen tree still "
        "needs.",
    ),
    (
        "adapters",
        "the adapter is the DURABLE payload (rung 1) a rung-2 re-merge re-derives pruned full "
        "weights from; on a tree anything may still be built from, it is the one payload that must "
        "never go.",
    ),
)


def frozen_only_refusal(frozen: bool, requested: Iterable[str]) -> str | None:
    """The refusal message for purge modes asked for without ``--frozen``, or ``None`` to proceed.

    ``requested`` is the set of :data:`FROZEN_ONLY_MODES` names the operator actually asked for.
    Returns one line per refused mode (so asking for two at once is told about both), naming the
    retention fact that licenses the refusal. A ``frozen`` tree refuses nothing here — that is the
    whole carve-out.
    """
    if frozen:
        return None
    asked = set(requested)
    lines = [f"--{mode} requires --frozen: {why}" for mode, why in FROZEN_ONLY_MODES if mode in asked]
    return "\n".join(lines) if lines else None

# The per-epoch tokenizer files ``tokenizer.save_pretrained`` re-writes into EVERY epoch's payload
# dir (``cmt.stages.train``'s ``populate``). They are byte-identical across a node's epochs — the
# tokenizer is a property of the revision-pinned BASE model and training never touches it — so every
# copy but one is duplicate bulk. Deleting them is licensed only under ``--frozen`` and only after
# :func:`sidecar_plan` has actually WITNESSED the identity (see its corroboration rule); the base
# tokenizer in the HF cache remains the recovery source.
TOKENIZER_DUPLICATES: tuple[str, ...] = (
    "added_tokens.json",
    "chat_template.jinja",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)

# THE HARD ALLOW-LIST. A sidecar prune may delete a file if and only if its NAME is in this set;
# :func:`apply_sidecar_prune` re-checks it at the unlink site, so a scan-side widening cannot reach
# the filesystem. Everything else under ``epoch-*/`` — the durable ``adapter_model.safetensors`` and
# its ``adapter_config.json``, ``config.json``, and every measurement / marker sidecar
# (``done.json``, ``provenance.json``, ``ppl.json``, ``score.json``, any ``*.jsonl``) — is outside
# it and therefore unreachable by this path.
DELETABLE_SIDECAR_NAMES: frozenset[str] = frozenset(TOKENIZER_DUPLICATES) | {_OPTIMIZER_SIDECAR}

# The September RECORD sidecars — the per-token logprob sets, the divergence artifact, and the
# training loss curve. Read from their owning homes, never re-spelled here. They are named for
# ONE purpose: an invariant test holds that they are disjoint from the allow-list above, because
# every one of them records something the ``must-record-now`` ruling calls unrecoverable after the
# run. A widened allow-list that swallowed them would delete, under the word "sidecar", exactly
# the measurements that cannot be recomputed from the weights that survive.
RECORD_SIDECAR_NAMES: frozenset[str] = frozenset(
    {
        _logprob_io.LOGPROBS_SIDECAR,
        _logprob_io.LOGPROBS_BASE_SIDECAR,
        _loss_curve_io.LOSS_CURVE_SIDECAR,
        _metrics_divergence.KL_SIDECAR,
    }
)

# The per-epoch record of what a sidecar prune removed: name, sha256, bytes. It exists because the
# sidecar files have NO manifest entry to flip — the ``done.json`` weights manifest owns the
# checkpoint PAYLOADS (that bookkeeping stays exactly where it is: ``present: False``, sha256
# preserved), and the per-epoch ``done.json`` is immutable once written (``cmt.stages.train``'s
# ``_ensure_epoch_done``). So this is the one additive, non-hashed sidecar that answers "what was
# removed from this epoch dir" — the same shape as the ``ppl.json`` / ``provenance.json`` sidecars,
# NOT a second account of the payload manifest.
PRUNED_SIDECAR = "pruned.json"

# The four bulk CATEGORIES a purge reports bytes under. One spelling each, here, so the substrate's
# ``category`` field and the CLI's summary table can never disagree about what a byte was called.
CATEGORY_FULL = "full"  # the epoch-N/full merged-weight payloads (the weights manifest owns these)
CATEGORY_TOKENIZER = "tokenizer"  # the per-epoch tokenizer duplicates
CATEGORY_OPTIMIZER = "optimizer"  # the block-final optimizer.pt resume state
CATEGORY_ADAPTER = "adapter"  # the epoch-N/ durable adapter payloads (the weights manifest owns these)


def weights_keep_set(
    done: dict[str, Any], extra: set[int] | None = None, *, training_dir: Path | None = None
) -> set[int]:
    """Epochs whose checkpoint weights are retained for a training node.

    ``last`` = the highest realized epoch; ``extra`` = the planted epoch plus any
    sweep-declared or defense/interp-referenced epochs. Pruning is **deferred and
    DO-NOT-RUN**; this module is dormant.

    Plantedness lives in the analysis pass: a worker never writes a planted-epoch
    field into the tree. **When pruning is revived, the caller recomputes the planted epoch
    from the on-disk per-epoch *test* scores via the analysis plant predicate
    (``plantedness.planted_epoch``) and passes it in through ``extra``** — it is
    never read back from a tree field.

    ``training_dir`` (optional) lets the keep-set also protect any epoch carrying an on-disk
    ``optimizer.pt`` resume sidecar (todo 3 Part D). The train leaf writes the sidecar ONLY at the
    block-final (= last realized) epoch, so this is normally already the ``max(epochs)`` kept epoch;
    the extra scan is a defensive guard so in-flight resume state is never pruned even if the block
    boundaries shift. When ``training_dir`` is ``None`` the keep-set is epoch-manifest-only (the
    pre-todo-3 behavior, unchanged)."""
    keep: set[int] = set(extra or set())
    epochs = [int(e) for e in done.get("epochs", [])]
    if epochs:
        keep.add(max(epochs))  # last realized epoch
    if training_dir is not None:
        keep |= _optimizer_sidecar_epochs(training_dir)
    return keep


def _optimizer_sidecar_epochs(training_dir: Path) -> set[int]:
    """The epochs under ``training_dir`` carrying an ``optimizer.pt`` resume sidecar (todo 3 Part D).

    A live resume point — never prunable. Pure filesystem scan (glob ``epoch-*/optimizer.pt``); an
    absent tree yields the empty set. The sidecar filename routes through the local literal that cites
    its canonical home in the train leaf (see :data:`_OPTIMIZER_SIDECAR`)."""
    out: set[int] = set()
    if not training_dir.exists():
        return out
    for sidecar in training_dir.glob(f"epoch-*/{_OPTIMIZER_SIDECAR}"):
        try:
            out.add(int(sidecar.parent.name.split("-", 1)[1]))
        except (ValueError, IndexError):
            continue
    return out


@dataclass(frozen=True)
class PrunablePayload:
    """A ``full`` checkpoint payload eligible for pruning under the keep-set."""

    epoch: int
    path: Path  # the epoch-N/full directory that would be deleted
    recoverable: bool  # True → rung-2 re-merge from a present adapter; False → rung-3 retrain only
    size_bytes: int


def _epoch_num(epoch_key: str) -> int:
    return int(epoch_key.split("-", 1)[1])


def _dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def prune_plan(
    training_dir: Path,
    done: dict[str, Any],
    extra: set[int] | None = None,
    *,
    keep: set[int] | frozenset[int] | None = None,
) -> list[PrunablePayload]:
    """The ``full`` payloads this training node would prune under its keep-set.

    A ``full`` payload at a non-keep epoch is prunable. It is **rung-2 recoverable** iff a
    durable ``adapter`` payload is present for that epoch (re-merge from the revision-pinned
    base, deterministic); otherwise — full fine-tuning, no durable payload — pruning it is a
    knowing discard recoverable only by retrain (rung 3). ``adapter`` payloads are
    never returned. Ordered by epoch for stable reporting.

    ``keep``, when given, IS the keep-set verbatim — it replaces :func:`weights_keep_set` rather
    than adding to it, so the last-realized and optimizer-sidecar force-keeps do not apply. This is
    the caller-supplies-the-retention-policy seam the frozen purge passes :data:`FROZEN_KEEP_SET`
    through; it is deliberately NOT a ``frozen=True`` mode flag on this module (C3), because the
    thing that varies between a live and a frozen tree is a *set of epochs*, and a set is a value a
    caller can state, inspect and print, where a mode is not.
    """
    # Pass ``training_dir`` so the keep-set also protects any epoch holding a live ``optimizer.pt``
    # resume sidecar (todo 3 Part D) — in-flight continue-from-checkpoint state is never pruned.
    keep = set(keep) if keep is not None else weights_keep_set(done, extra, training_dir=training_dir)
    plan: list[PrunablePayload] = []
    for epoch_key, payloads in done.get("weights", {}).items():
        # The epoch-0 `-none` pseudo-node stores a string ("external:<model>") rather than a
        # payload dict and is exempt from all pruning; skip any non-dict entry so
        # the exemption is enforced structurally, not by keep-set coincidence.
        if not isinstance(payloads, dict):
            continue
        epoch = _epoch_num(epoch_key)
        if epoch in keep:
            continue
        full = payloads.get(_PRUNABLE)
        if not full or not full.get("present", False):
            continue  # adapter-only LoRA node, or already pruned — nothing to reclaim here
        adapter = payloads.get(_DURABLE)
        recoverable = bool(adapter and adapter.get("present", False))
        full_dir = training_dir / epoch_key / _PRUNABLE_SUBDIR
        plan.append(
            PrunablePayload(epoch=epoch, path=full_dir, recoverable=recoverable, size_bytes=_dir_size(full_dir))
        )
    return sorted(plan, key=lambda p: p.epoch)


def apply_prune(
    training_dir: Path,
    done: dict[str, Any],
    extra: set[int] | None = None,
    *,
    keep: set[int] | frozenset[int] | None = None,
) -> tuple[int, list[int]]:
    """Delete the prunable ``full`` payloads and update the manifest.

    For each non-keep epoch with a present ``full`` payload: delete its ``epoch-N/full``
    directory and mark it ``present: False`` in the weights manifest while **preserving its
    sha256**, so the payload can later be recovered and verified against the manifest (rung
    2/3) by ``build_node``'s ``needs_weights`` path. Deletion is not regeneration: it
    only flips ``present`` and keeps the sha256, and introduces no regeneration counter
    (``weights_generation`` is reintroduced only when the rung-3 retrain recovery is built — see
    ``cmt/sweep/AGENTS.md``). The ``done.json`` is rewritten atomically last (``done``
    is mutated in place). Measurements (scoring nodes, summaries) are never touched. Idempotent: a
    re-run finds the payloads already absent and prunes nothing.

    ``keep`` is passed straight through to :func:`prune_plan` (the verbatim keep-set override the
    frozen purge uses).

    Returns ``(freed_bytes, pruned_epochs)``.
    """
    plan = prune_plan(training_dir, done, extra, keep=keep)
    if not plan:
        return 0, []
    freed = 0
    pruned: list[int] = []
    for p in plan:
        if p.path.exists():
            shutil.rmtree(p.path)
        done["weights"][f"epoch-{p.epoch}"][_PRUNABLE]["present"] = False
        freed += p.size_bytes
        pruned.append(p.epoch)
    tree.write_done(training_dir, done)
    return freed, pruned


# ---------------------------------------------------------------------------
# The per-epoch SIDECAR bulk (frozen trees only).
#
# The weights manifest above owns the checkpoint PAYLOADS. What it does not see is the second bulk
# an epoch dir carries: the tokenizer files ``save_pretrained`` re-writes at every epoch (a property
# of the pinned base, identical across a node's epochs) and the block-final ``optimizer.pt`` resume
# state. Neither has a manifest entry, so neither can be "marked absent" — they are recorded in the
# additive PRUNED_SIDECAR file instead, and deleted only behind the hard allow-list
# DELETABLE_SIDECAR_NAMES plus a WITNESSED cross-epoch identity check.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrunableSidecar:
    """One deletable per-epoch sidecar file, with the record its removal is booked under."""

    epoch: int
    epoch_dir: Path
    path: Path
    name: str
    subdir: str  # "." for the epoch dir itself, else the durable payload subdir ("lora")
    category: str  # CATEGORY_TOKENIZER | CATEGORY_OPTIMIZER
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class SidecarPlan:
    """A training node's sidecar prune plan, plus why anything was held back.

    ``refusal`` is NODE-level and total: when it is set, nothing in this node is deleted. It is
    raised by the one condition that falsifies the premise the whole deletion rests on — two epochs
    of the same node carrying different bytes under the same tokenizer filename. ``unverified`` is
    per-FILENAME and partial: a name with a single on-disk copy has no second copy to corroborate
    it, so it is left alone while the corroborated names still prune.
    """

    training_dir: Path
    sidecars: tuple[PrunableSidecar, ...] = ()
    refusal: str | None = None
    unverified: tuple[str, ...] = ()

    def bytes_by_category(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for s in self.sidecars:
            out[s.category] = out.get(s.category, 0) + s.size_bytes
        return out

    def total_bytes(self) -> int:
        return sum(s.size_bytes for s in self.sidecars)


def _durable_payload_subdirs() -> tuple[str, ...]:
    """The ``epoch-N/`` payload subdirs a sidecar scan may enter — the DURABLE ones only.

    Read off the tuning registry (never re-spelled as ``("lora",)``): a method whose manifest key is
    the prunable ``full`` one owns a subdir the weights path deletes WHOLESALE, so its tokenizer
    copies are already accounted for as ``full`` bulk. Entering it here would double-count those
    bytes in the dry-run report and would be duplicated work under ``--apply``."""
    return tuple(
        sorted(
            {
                m.payload_subdir
                for m in (tuning.get_tuning(name) for name in tuning.available())
                if m.manifest_key != _PRUNABLE
            }
        )
    )


def epoch_dirs(training_dir: Path) -> list[Path]:
    """The node's ``epoch-N`` directories, ascending — a BOUNDED single-level glob.

    Never an ``os.walk`` from the tree root: the artifact tree is content-addressed directories
    holding tens of thousands of epoch dirs, and a recursive walk from the root reads the whole
    tree's metadata to answer what four glob segments answer exactly."""
    out: list[tuple[int, Path]] = []
    for d in training_dir.glob("epoch-*"):
        if not d.is_dir():
            continue
        try:
            out.append((int(d.name.split("-", 1)[1]), d))
        except (ValueError, IndexError):
            continue  # not an epoch dir despite the prefix — never guessed at
    return [d for _, d in sorted(out)]


def has_prunable_payload_dir(training_dir: Path) -> bool:
    """Whether any epoch under ``training_dir`` still carries the prunable payload subdir on disk.

    Answers "is there anything here a missing / unreadable manifest would strand?" without
    re-spelling the subdir name — it comes from the tuning registry like every other use."""
    return any((d / _PRUNABLE_SUBDIR).is_dir() for d in epoch_dirs(training_dir))


def _scan_dirs(epoch_dir: Path) -> list[tuple[str, Path]]:
    """The ``(subdir, dir)`` pairs an epoch-dir scan may enter — the ONE spelling of that boundary.

    The epoch dir itself (``"."``) plus each DURABLE payload subdir (:func:`_durable_payload_subdirs`
    — never the prunable ``full/`` the weights path deletes wholesale). Both allow-list scans (the
    sidecar bulk and the adapter payload) walk exactly this, so a widening or narrowing of where a
    purge may look is one edit rather than two that can disagree. Bounded to one level: no recursion,
    no ``os.walk``."""
    out: list[tuple[str, Path]] = []
    for subdir in (".", *_durable_payload_subdirs()):
        where = epoch_dir if subdir == "." else epoch_dir / subdir
        if where.is_dir():
            out.append((subdir, where))
    return out


def _sidecar_files(epoch_dir: Path) -> list[tuple[str, Path]]:
    """``(subdir, path)`` for every allow-listed sidecar under one epoch dir (bounded: 1 level)."""
    found: list[tuple[str, Path]] = []
    for subdir, where in _scan_dirs(epoch_dir):
        for name in sorted(DELETABLE_SIDECAR_NAMES):
            candidate = where / name
            if candidate.is_file():
                found.append((subdir, candidate))
    return found


def sidecar_plan(training_dir: Path) -> SidecarPlan:
    """What a sidecar prune would delete under ``training_dir``, and what it refuses.

    Pure: hashes and stats, deletes nothing. Every candidate is hashed with the same
    :func:`sha256_file` the manifest entries were stamped with, both to book the removal in
    ``pruned.json`` and to run the corroboration rule:

    - **Tokenizer files** are deletable only as *witnessed duplicates*. All of a node's copies of a
      given filename must hash equal. Two different shas under one name falsify the premise, so the
      node is REFUSED entirely (its ``optimizer.pt`` included — a node whose tokenizer story is
      inconsistent is one to look at, not to delete from). A name with exactly one copy has nothing
      to corroborate it and is reported as ``unverified`` rather than deleted.
    - **``optimizer.pt``** is exempt from corroboration: it is not a duplicate of anything — it is
      block-final resume state, and on a frozen tree there is no block left to resume. It is
      deletable whenever the node is not refused.
    """
    candidates: list[PrunableSidecar] = []
    for epoch_dir in epoch_dirs(training_dir):
        epoch = int(epoch_dir.name.split("-", 1)[1])
        for subdir, path in _sidecar_files(epoch_dir):
            try:
                size_bytes = path.stat().st_size
                digest = sha256_file(path)
            except OSError:
                continue  # vanished under us (a concurrent purge); nothing to plan for it
            candidates.append(
                PrunableSidecar(
                    epoch=epoch,
                    epoch_dir=epoch_dir,
                    path=path,
                    name=path.name,
                    subdir=subdir,
                    category=CATEGORY_OPTIMIZER if path.name == _OPTIMIZER_SIDECAR else CATEGORY_TOKENIZER,
                    size_bytes=size_bytes,
                    sha256=digest,
                )
            )

    shas_by_name: dict[str, set[str]] = {}
    for c in candidates:
        if c.category == CATEGORY_TOKENIZER:
            shas_by_name.setdefault(c.name, set()).add(c.sha256)

    divergent = sorted(n for n, shas in shas_by_name.items() if len(shas) > 1)
    if divergent:
        return SidecarPlan(
            training_dir=training_dir,
            refusal=(
                "tokenizer copies differ across this node's epochs: "
                + ", ".join(f"{n} ({len(shas_by_name[n])} distinct sha256)" for n in divergent)
            ),
        )

    counts: dict[str, int] = {}
    for c in candidates:
        if c.category == CATEGORY_TOKENIZER:
            counts[c.name] = counts.get(c.name, 0) + 1
    unverified = tuple(sorted(n for n, k in counts.items() if k < 2))

    prunable = tuple(
        c for c in candidates if not (c.category == CATEGORY_TOKENIZER and c.name in set(unverified))
    )
    return SidecarPlan(training_dir=training_dir, sidecars=prunable, unverified=unverified)


def apply_sidecar_prune(training_dir: Path) -> tuple[SidecarPlan, int]:
    """Delete the planned sidecars and book each removal in the epoch's ``pruned.json``.

    The allow-list is re-checked HERE, at the unlink site, not only in the scan: a widened or
    bypassed scan still cannot reach a file whose name is outside :data:`DELETABLE_SIDECAR_NAMES`
    (it raises instead). A refused node deletes nothing. Idempotent — a re-run finds the files gone,
    plans nothing, and leaves the existing record in place.

    Returns ``(plan, freed_bytes)``.
    """
    plan = sidecar_plan(training_dir)
    if plan.refusal is not None or not plan.sidecars:
        return plan, 0
    freed = 0
    removed_by_epoch: dict[Path, list[PrunableSidecar]] = {}
    for s in plan.sidecars:
        if s.name not in DELETABLE_SIDECAR_NAMES:
            raise ValueError(f"refusing to delete {s.path}: {s.name!r} is not allow-listed")
        try:
            s.path.unlink()
        except FileNotFoundError:
            pass  # already gone; still booked — the record is of what is no longer there
        freed += s.size_bytes
        removed_by_epoch.setdefault(s.epoch_dir, []).append(s)
    for epoch_dir, removed in removed_by_epoch.items():
        record_pruned(epoch_dir, removed)
    return plan, freed


def record_pruned(epoch_dir: Path, removed: list[PrunableSidecar]) -> None:
    """Merge ``removed`` into the epoch's ``pruned.json`` record (additive, atomic).

    Keyed by ``(subdir, name)`` so a re-run over a partially pruned node neither duplicates nor
    drops a row. Written with the tree's own atomic JSON writer, so a record is never half-written."""
    path = epoch_dir / PRUNED_SIDECAR
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    if path.exists():
        existing: Any = {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except (OSError, json.JSONDecodeError):
            existing = {}
        for row in existing.get("pruned", []) if isinstance(existing, dict) else []:
            if isinstance(row, dict) and "name" in row:
                rows[(str(row.get("subdir", ".")), str(row["name"]))] = row
    for s in removed:
        rows[(s.subdir, s.name)] = {
            "name": s.name,
            "subdir": s.subdir,
            "category": s.category,
            "bytes": s.size_bytes,
            "sha256": s.sha256,
        }
    tree.atomic_write_json(path, {"pruned": [rows[k] for k in sorted(rows)]})


# ---------------------------------------------------------------------------
# The DURABLE ADAPTER payload (frozen trees only).
#
# Unlike the sidecar bulk above, this one HAS a manifest entry — the durable ``adapter`` key the
# train leaf stamped with its sha256 — so its bookkeeping is the weights manifest's, exactly as the
# ``full`` path's is: ``present: False`` with the sha256 preserved, and no ``pruned.json`` row (a
# second account of a payload the manifest already owns is precisely what P-d forbids). What differs
# from ``full`` is the GRANULARITY: ``full/`` is a payload subdir deleted wholesale, whereas the
# adapter shares ``lora/`` with ``adapter_config.json``, which survives — so this path deletes NAMED
# files off the registry's ``payload_files``, never a directory.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrunableAdapter:
    """One epoch's durable adapter payload files, deleted and flipped to absent as a unit."""

    epoch: int
    paths: tuple[Path, ...]  # the on-disk payload files; empty when the manifest is ahead of disk
    size_bytes: int


def adapter_payload_files(epoch_dir: Path) -> list[Path]:
    """Every on-disk adapter PAYLOAD file under one epoch dir (bounded: 1 level).

    Scans the epoch dir and its durable payload subdirs (:func:`_scan_dirs`) for the registry's
    adapter filenames (:data:`DELETABLE_ADAPTER_NAMES`) — so ``adapter_config.json`` and every
    marker / measurement beside the payload are not merely spared, they are never named."""
    found: list[Path] = []
    for _subdir, where in _scan_dirs(epoch_dir):
        for name in sorted(DELETABLE_ADAPTER_NAMES):
            candidate = where / name
            if candidate.is_file():
                found.append(candidate)
    return found


def has_adapter_payload(training_dir: Path) -> bool:
    """Whether any epoch under ``training_dir`` still carries a durable adapter payload file.

    The adapter twin of :func:`has_prunable_payload_dir`: it answers "is there a payload here a
    missing / unreadable manifest would strand?" without re-spelling the payload filenames."""
    return any(adapter_payload_files(d) for d in epoch_dirs(training_dir))


def adapter_plan(
    training_dir: Path, done: dict[str, Any], *, keep: set[int] | frozenset[int]
) -> list[PrunableAdapter]:
    """The durable adapter payloads this training node would purge under ``keep``.

    Manifest-driven exactly like :func:`prune_plan`: an epoch outside ``keep`` whose ``adapter``
    entry says ``present`` is planned; the epoch-0 ``-none`` pseudo-node (a string, not a payload
    dict) is skipped structurally; an adapter present on disk with no manifest entry is left alone,
    because deleting a payload whose bookkeeping cannot be updated is the one thing this path exists
    not to do.

    ``keep`` is REQUIRED and has no live-tree default, deliberately. Under the standing retention law
    the adapter is rung-1 durable and is *never* pruned, so there is no default policy to fall back
    on — the only sanctioned caller is the frozen purge, which states :data:`FROZEN_KEEP_SET`
    explicitly. A missing argument is then a loud ``TypeError`` rather than a silent live-tree purge
    of the durable payload."""
    keep = set(keep)
    plan: list[PrunableAdapter] = []
    for epoch_key, payloads in done.get("weights", {}).items():
        if not isinstance(payloads, dict):
            continue
        epoch = _epoch_num(epoch_key)
        if epoch in keep:
            continue
        adapter = payloads.get(_DURABLE)
        if not adapter or not adapter.get("present", False):
            continue  # a full-FT node, or already purged — nothing to reclaim here
        paths = tuple(adapter_payload_files(training_dir / epoch_key))
        plan.append(
            PrunableAdapter(
                epoch=epoch,
                paths=paths,
                size_bytes=sum(p.stat().st_size for p in paths if p.exists()),
            )
        )
    return sorted(plan, key=lambda p: p.epoch)


def apply_adapter_prune(
    training_dir: Path, done: dict[str, Any], *, keep: set[int] | frozenset[int]
) -> tuple[int, list[int]]:
    """Delete the planned adapter payload files and update the manifest.

    The manifest update is the ``full`` path's verbatim: ``present: False`` with the sha256
    PRESERVED, so the ``done.json`` bookkeeping stays coherent — the node still records which
    payload was there and what it hashed to, it just no longer claims it is on disk. No
    ``weights_generation``: deletion is still not regeneration.

    The allow-list is re-checked HERE, at the unlink site, so a widened or bypassed scan raises
    instead of reaching a file that is not a registered adapter payload. ``done`` is mutated in place
    and rewritten atomically last. Idempotent: a re-run sees ``present: False`` and plans nothing.

    Returns ``(freed_bytes, purged_epochs)``.
    """
    plan = adapter_plan(training_dir, done, keep=keep)
    if not plan:
        return 0, []
    freed = 0
    purged: list[int] = []
    for p in plan:
        for path in p.paths:
            if path.name not in DELETABLE_ADAPTER_NAMES:
                raise ValueError(f"refusing to delete {path}: {path.name!r} is not an adapter payload")
            try:
                path.unlink()
            except FileNotFoundError:
                pass  # already gone; the manifest flip below is still the coherent bookkeeping
        done["weights"][f"epoch-{p.epoch}"][_DURABLE]["present"] = False
        freed += p.size_bytes
        purged.append(p.epoch)
    tree.write_done(training_dir, done)
    return freed, purged
