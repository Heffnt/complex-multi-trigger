"""Training leaf: Unsloth LoRA, per-epoch adapter checkpoints, block-wise
continue-from-checkpoint (train-until-planted, todo 3 Part D).

``python -m cmt.stages.train <training_node_dir> --train-to N [--horizon H]``

Reads the training ``config.json`` (base_model id@commit, tuning, lr, seed) and the parent dataset's
backdoor + filler samples, and trains toward an **absolute target epoch** ``N`` (``--train-to``, the
block target the runner set for this drain — the config no longer carries ``epochs``: how long a run
trains is a runtime decision, not identity, todo 3 Part B). ``--horizon H`` is the sweep's epoch
CEILING (``training.epochs``), over which the LR schedule is planned whatever this block's target is;
omitted, it is ``N`` (the one-shot case, where the two coincide). The runner always passes it
(``sweep.runner._produce``), and the leaf pins it at the node (:func:`pin_horizon`) so a later block
under a different ceiling fails loud instead of continuing a different curve. Each epoch's weights payload **plus its
own ``done.json``** is written under an atomically-renamed ``epoch-N/`` — the single rename publishes
the payload and its readiness marker together (§9.6), and an existing epoch dir is never replaced. The
adapter is the durable payload; ``full`` weights are re-merged on demand later (E2/E8).

**Block-wise resume** (todo 3 Part D): the leaf scans the on-disk realized epochs (``epoch-*`` dirs
carrying a ``done.json``); ``R`` = the max realized (``0`` if none).

* ``R >= N`` — nothing to train; only rewrite the node ``done.json`` (a status file, not identity).
* ``R == 0`` — a fresh start: load the pinned base and train epochs ``1..N``.
* ``R >= 1`` — a resume: load the **last realized checkpoint** through the tuning registry (never a
  ``name == "lora"`` branch — an adapter method attaches ``epoch-R``'s adapter onto the base; full FT
  loads ``epoch-R/full`` directly), optionally restore the block-final optimizer sidecar (fresh is the
  NORMAL, ratified path — every existing run has none), and train ``N - R`` more epochs. Each local
  epoch ``k`` publishes the ABSOLUTE epoch ``R + k``.

Sampler / data order is **per-block** (local epochs restart at 0). The one-shot-vs-resumed weight
delta (data order + optimizer reset) is ACCEPTED and irrelevant per the design; block boundaries are
recorded (``blocks: [[1,3],[4,5],…]``) in the training ``done.json`` so a post-hoc reader can tell.

The node ``done.json`` is **rewritten each block** from the on-disk realized-epoch scan (a status
file, extendable — todo 3 Part B), with the realized epoch list, the per-epoch weights manifest, and
the appended block boundaries; the per-epoch ``done.json`` stays IMMUTABLE and keeps gating that
epoch's consumers (§9.2), so nothing downstream changes semantics. No ``planted_epoch`` (an analysis
label, §9.10).

Optimizer state (block-final only) is a non-hashed sidecar ``optimizer.pt`` — like ``provenance.json``
— written inside the atomic epoch populate; the NEXT block deletes its predecessor's sidecar (full-FT
optimizer state is on the order of the weights — never accumulate per-epoch). Note it to the pruning
keep-set.

Held-out perplexity rides along as NON-HASHED sidecars (``engine.ppl`` owns the
computation): a FRESH start measures the untrained model once, before the adapter attaches
(``ppl_base.json`` in the training node dir), and each epoch checkpoint is measured at save time
(``epoch-N/ppl.json``, published atomically with the weights). The live training model is already
in memory, so perplexity costs one extra no-grad pass over the small held-out corpus per epoch —
no separate node, no re-load, no adapter merge. A RESUME never writes ``ppl_base.json`` (the
loaded checkpoint is trained — a pre-sidecar run resumed simply has no base value, and its epochs
emit ``ppl`` rows without a drift). ``ppl_drift = epoch ppl − base ppl`` is derived at read time
(``analysis.drift``), never stored. A missing corpus file skips the sidecars with a warning
(perplexity is a rider; its absence must never kill a training run).

**The September record riders** (S1-september §3; ruling ``must-record-now``). Three more
non-hashed artifacts ride the same atomic epoch publish, each recording something that is
UNRECOVERABLE once the run ends and only the weights remain:

* ``loss_history.json`` (node level) — the trainer's own per-step loss curve, which this leaf
  discarded entirely until now (``report_to="none"`` + ``save_strategy="no"`` + nothing reading
  ``state.log_history``). Flushed at every epoch end, so a killed block still leaves its curve.
* ``epoch-N/logprobs.npz`` + the node's ``logprobs_base.npz`` — per-token logprob records on the
  held-out corpus: chosen token, top-20 alternatives, tail mass, and a fixed tracked token set.
* ``epoch-N/kl.json`` — base-vs-tuned divergence (forward KL, reverse KL, JS) at full vocabulary,
  measured with the model still loaded by toggling the adapter off.

All three are RIDERS: any of them failing logs and is skipped, never aborting a GPU-hours build,
and a missing sidecar is a visible absence rather than a wrong number. Nothing here talks to an
experiment tracker: the artifact tree is the record, and the login-node upload instrument reads
these sidecars after the fact (one upload path, ruling 2026-09-15).

Phase-0.7 fixes preserved: ``lm_head``/``embed_tokens`` are excluded from LoRA targets (tied-embedding
merge faithfulness), and the adapter is always built through ``get_peft_model`` (Unsloth's
training-mode forward / grad graph).

**The optimization knobs are CONFIG, not literals** (September build item B1). ``schedule`` /
``warmup`` / ``min_lr`` / ``batch`` / ``accum`` / ``weight_decay`` / ``max_seq_len`` / ``loss_mask``
and the adapter's ``tuning.dropout`` were constants in this file until 2026-09-04; they are hashed
training fields now, read through the ONE accessor ``config_levels.training_setting``. Each is
DROP-WHEN-DEFAULT, so a config that names none of them is the pre-B1 recipe at the pre-B1 address and
every already-drained node reproduces byte-for-byte. Two consequences here: the LR schedule is
planned over the node's whole HORIZON and fast-forwarded past prior blocks
(:mod:`cmt.train_schedule`, :func:`_install_scheduler`) rather than restarted per block, and
``loss_mask: completion_only`` feeds trl a prompt-completion dataset built from the ONE training-text
home (:mod:`cmt.engine.train_format`) so the masked arm sees the same characters as the full arm.

The LOSS-SIDE knobs ride the same discipline. Three are per-ROW (``non_activating_loss_weight`` /
``near_miss_loss_weight`` / ``activating_loss_weight``, :func:`training_row_weights`) and one is
per-TOKEN — ``decision_magnification`` (:func:`training_decision_prefix_chars`), which up-weights the
single response position at which a row's activating and non-activating answers first differ. All
four are drop-when-default at ``1.0``, and at the default the whole weighted apparatus (the extra
dataset columns, the wrapping collator, the trainer subclass) is SKIPPED rather than run with
identity values — which is what makes an already-drained node reproduce byte-for-byte.

The training-level ``backend`` field selects the loader: ``unsloth`` (the default fast path,
Llama/Qwen/Gemma/OLMo-2/…) or ``transformers`` (a plain HF ``AutoModelForCausalLM`` + ``peft``),
the fallback for architectures Unsloth does not support (e.g. GPT-NeoX/Pythia). Both cover the same
fresh-start / adapter-resume / full-resume paths, resolve LoRA target modules through the ONE home
(``tuning.lora_target_modules``), and honor the method's from-pretrained intent (full fine-tuning /
4-bit); the SFT loop, per-epoch checkpointing, block bookkeeping, and payload layout are
backend-independent. ``backend`` is in the training hash/slug, so a ``transformers`` node is a
distinct address — no existing ``unsloth`` node re-keys.

**Gemma-3 attention is a runtime setting, not identity.** Unsloth 2026.9.2 prefers
``flex_attention`` for Gemma-3, but its 1,024-token backward kernel requires more shared memory than
an RTX PRO 6000 Blackwell exposes. Setting ``UNSLOTH_ENABLE_FLEX_ATTENTION=0`` before Unsloth imports
is the mechanism that avoids that kernel. The ``attn_implementation="sdpa"`` loader keyword is only
an advisory request: Unsloth's Gemma-3 text path may reject it and realize eager attention instead.
This changes the kernel used to realize an existing training recipe, not its data, optimizer, or
content address: no config/hash field is added, and every non-Gemma loader call remains byte-for-byte
unchanged. The request and the implementation read back from the loaded model are recorded under
different keys only in the training node's non-hashed ``done.json`` sidecar.
"""
from __future__ import annotations

import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Callable, cast

# Unsloth compiles the model's forward to return a placeholder ``EMPTY_LOGITS`` sentinel (an object
# whose every attribute access raises) instead of a real logits tensor UNLESS
# ``UNSLOTH_RETURN_LOGITS=1`` is set before the forward is compiled (unsloth_zoo/compiler.py). Recent
# TRL (SFTTrainer.compute_loss, trl>=0.20) unconditionally computes a token-entropy metric via
# ``entropy_from_logits(outputs.logits)``, so under Unsloth's default the training step dies with
# ``TypeError: 'function' object is not subscriptable`` (``EMPTY_LOGITS.shape[:-1]``). Opt into real
# logits here — a load-time env toggle, hash-invisible (no config/identity surface) — so every unsloth
# training leaf can compute the entropy metric. Set at import, before ``import unsloth`` fires inside
# ``_build_model``, and only when unset so an explicit operator override still wins.
os.environ.setdefault("UNSLOTH_RETURN_LOGITS", "1")

from cmt import (
    config,
    cost,
    logprob_io,
    loss_curve_io,
    ppl_io,
    train_schedule,
    tuning as tuning_registry,
)
from cmt.artifact_tree import tree
from cmt.config_levels import (
    DECISION_MAGNIFICATION_KNOB,
    TrainingCfg,
    training_setting,
    tuning_setting,
)
from cmt.engine import ppl as engine_ppl  # torch-free at import; the eval bodies lazy-import torch
from cmt.engine import train_format, weighted_loss
from cmt import ppl_probe
from cmt.metrics import divergence as metrics_divergence
from cmt.sample_poisoning import attack
from cmt.stages import _chain
from cmt.trigger_logic import TruthTable

# The optimizer knobs that WERE framework constants here — weight decay, max sequence length, batch
# size, gradient accumulation, the LR schedule, warmup and the loss mask — are now HASHED training
# fields with these exact values as their defaults (build item B1). They moved to
# ``config_levels.TRAINING_DEFAULTS`` because a constant that changes the trained model is identity:
# left here, two runs under different optimizers addressed the same node. This leaf reads each one
# through ``training_setting(cfg, ...)`` and re-spells none of them.
GPU_MEMORY_UTILIZATION = 0.95

# The non-hashed, block-final optimizer-state sidecar (todo 3 Part D). Like ``provenance.json`` it is
# a plain file the hash machinery never reads, so its presence is invisible to every chain hash. Only
# the block-final epoch carries it; the next block restores-then-deletes it, so it never accumulates.
OPTIMIZER_SIDECAR = "optimizer.pt"
# The non-hashed node sidecar recording the epoch HORIZON the node's LR schedule was planned over
# (build item B2, Codex audit finding 1). ``training.epochs`` is not identity, so nothing in the
# node's address says which horizon its earlier blocks annealed against; this file does, and
# :func:`pin_horizon` refuses a block that names a different one.
HORIZON_SIDECAR = "schedule_horizon.json"
# The held-out probe corpus the ppl / logprob / divergence sidecars measure is NO LONGER a constant
# here: it is SELECTED per node from the node's own base source through the core probe registry
# (:func:`cmt.ppl_probe.probe_for_config`), because a perplexity number is only informative on a
# model trained from the same corpus — an UltraChat-trained node measured on ``heldout_alpaca``
# yields a valid, disjoint and uninformative divergence that does not fail (ledger
# ``ultrachat-ppl-probe-is-hardcoded-alpaca``). It stays a NON-IDENTITY dimension — the sidecars are
# non-hashed artifacts — and every dataset outside a registered non-default family still resolves to
# ``ppl_probe.DEFAULT_PROBE``, so no existing node's corpus, payload or address changes. The name is
# carried on every payload as ``corpus``, so a reader always knows which probe produced a number.

# How many held-out samples the per-epoch DIVERGENCE pass covers. Divergence needs TWO full-vocab
# forwards per sample (adapter on, adapter off) where perplexity needs one, so the whole corpus at
# every epoch of every cell would roughly triple the training leaf's per-epoch rider cost across a
# 16-way fleet. A deterministic PREFIX of the corpus, so every epoch of every cell measures the
# same samples and the numbers are comparable; ``n`` is recorded in the payload, so the sample
# count is a fact a reader has rather than a constant they must find. A framework constant like the
# batch size — the sidecar is non-hashed, so this is not an identity dimension.
DIVERGENCE_SAMPLE_CAP = 64

# Unsloth's Gemma temporary patch reads this ONCE, at import. A training leaf is one process for one
# node, so selecting it after reading that node's config and before ``import unsloth`` is both early
# enough and confined to the node. The setting is intentionally absent from TrainingCfg: it chooses
# a kernel for the same mathematical attention operation and must not re-address an existing recipe.
_UNSLOTH_FLEX_ATTENTION_ENV = "UNSLOTH_ENABLE_FLEX_ATTENTION"
_GEMMA3_ATTENTION_IMPLEMENTATION = "sdpa"
_ATTENTION_IMPLEMENTATION_SIDECAR_KEY = "attn_implementation"
_REQUESTED_ATTENTION_IMPLEMENTATION_SIDECAR_KEY = "requested_attn_implementation"


def _training_attention_implementation(backend: str, pinned_base_model: str) -> str | None:
    """The non-hashed attention implementation override for one training leaf.

    This question must be answered before importing Unsloth, so it cannot use ``AutoConfig`` without
    violating Unsloth's import-first contract. The pinned model id/path is already authoritative at
    that point; matching its ``gemma-3-`` checkpoint component covers both the Google id and a local
    snapshot path while leaving every other architecture on its incumbent selection."""
    normalized = pinned_base_model.replace("\\", "/").lower()
    if backend == "unsloth" and "gemma-3-" in normalized:
        return _GEMMA3_ATTENTION_IMPLEMENTATION
    return None


def _configure_training_attention(backend: str, pinned_base_model: str) -> str | None:
    """Apply the pre-import Unsloth toggle and return the advisory loader request.

    Unsloth 2026.9.2's ``FastLanguageModel`` path removes ``attn_implementation`` before its own
    preference resolver, so the loader kwarg alone is not effective in that installed build. The
    pre-import ``UNSLOTH_ENABLE_FLEX_ATTENTION=0`` environment setting is what disables the failing
    FlexAttention kernel. We set that runtime-only switch unconditionally for Gemma-3 so a worker
    environment cannot silently put the kernel back; the ``sdpa`` request is still forwarded for
    builds that honor the public kwarg directly, but it is not evidence of what was realized."""
    implementation = _training_attention_implementation(backend, pinned_base_model)
    if implementation == _GEMMA3_ATTENTION_IMPLEMENTATION:
        os.environ[_UNSLOTH_FLEX_ATTENTION_ENV] = "0"
    return implementation


def _attention_loader_kwargs(implementation: str | None) -> dict[str, str]:
    """The drop-when-default loader kwargs for the runtime attention selection."""
    return {} if implementation is None else {
        _ATTENTION_IMPLEMENTATION_SIDECAR_KEY: implementation
    }


def _attention_implementation_provenance(
    model: Any, requested: str | None
) -> dict[str, str | None]:
    """The requested and REALIZED attention implementations for ``done.json``.

    ``requested`` is advisory, so the realized value is read after the loader returns from
    ``model.config._attn_implementation``. A PEFT-style wrapper can expose a ``config`` that lacks
    that private field; only then this falls through ``model.get_base_model()`` and reads the base
    model's config. If neither config carries the field, the realized value is recorded as ``None``
    rather than repeating the request as though it had been accepted. With no request, the empty
    mapping preserves the pre-Gemma sidecar byte shape.
    """
    if requested is None:
        return {}
    config_obj = getattr(model, "config", None)
    realized = getattr(config_obj, "_attn_implementation", None)
    if realized is None:
        get_base_model = getattr(model, "get_base_model", None)
        if callable(get_base_model):
            base_config = getattr(get_base_model(), "config", None)
            realized = getattr(base_config, "_attn_implementation", None)
    return {
        _REQUESTED_ATTENTION_IMPLEMENTATION_SIDECAR_KEY: requested,
        _ATTENTION_IMPLEMENTATION_SIDECAR_KEY: (
            str(realized) if realized is not None else None
        ),
    }


def _measure_ppl(
    model: Any, tokenizer: Any, samples: list[dict[str, str]], *, corpus: str, max_seq_len: int
) -> dict[str, Any]:
    """One complete ppl sidecar payload for the live (possibly mid-training) model.

    Routes through the one perplexity home (``engine.ppl``) under eval mode + no grad,
    restoring the model's training mode after — the trainer's graph is untouched.

    ``max_seq_len`` is this node's own hashed training window, read from its config by the caller
    and passed straight through: the probe is measured inside the context the model trains in
    (ruling ``ppl-probe-row-truncation``), never on a longer row the trainer would never see."""
    was_training = model.training
    model.eval()
    try:
        return engine_ppl.ppl_payload(
            model, tokenizer, samples, model.device, corpus=corpus, max_seq_len=max_seq_len
        )
    finally:
        model.train(was_training)


class _BaseMeasured(Exception):
    """Control-flow sentinel: the fresh base was measured, so stop before the adapter attaches.

    Raised out of :func:`base_ppl_payload`'s ``on_fresh_base`` callback and caught by it. Nothing
    else may catch it — it exists only to make "load the base, measure it, and go no further" a
    single expression over the SAME loader the training leaf uses (no second load path to drift)."""


def base_ppl_payload(
    backend: str,
    base_model_path: str,
    *,
    max_seq_len: int,
    tuning_cfg: dict[str, Any] | None = None,
    seed: int = 0,
    corpus: str = ppl_probe.DEFAULT_PROBE,
) -> dict[str, Any]:
    """The UNTRAINED base model's held-out ppl payload — the epoch-0 reading, measured OUTSIDE a
    training node (the standalone counterpart of the per-node ``ppl_base.json`` sidecar).

    WHY THIS LIVES HERE AND NOT IN THE INSTRUMENT. A base reading is only comparable to the
    ``epoch-N/ppl.json`` sidecars it is the denominator of if it is taken at the SAME seam by the
    SAME code: the training backend's loader, the same ``max_seq_length``, the same
    ``text_only_tokenizer`` narrowing (gemma-3 otherwise loads a multimodal processor), the same
    :func:`_measure_ppl` → ``engine.ppl.ppl_payload``. So this routes through
    :func:`_load_trainable_model` with an ``on_fresh_base`` callback — literally the hook the
    training leaf measures its own base at — rather than opening a second loader an instrument
    owns. A reading taken through a hand-rolled ``from_pretrained`` would be a different number
    wearing the same name.

    The adapter is never built: the callback raises :class:`_BaseMeasured` once the payload exists,
    so the loader unwinds and no LoRA weights are allocated. ``tuning_cfg`` still selects the
    method (default plain ``lora``), because the method's ``from_pretrained_kwargs`` — 4-bit or
    not, full-finetuning or not — changes how the BASE loads and therefore changes the number.

    Returns the payload shape ``ppl_base.json`` carries (``engine.ppl.ppl_payload``): both eval
    formats, the template-skip contract, ``corpus``/``num_samples``, and the probe-window
    truncation record. The caller adds provenance."""
    samples = engine_ppl.load_corpus(corpus)
    cfg: dict[str, Any] = dict(tuning_cfg) if tuning_cfg else {"name": "lora", "r": 16, "alpha": 32}
    method = tuning_registry.get_tuning(str(cfg.get("name", "lora")))
    attention_implementation = _configure_training_attention(backend, base_model_path)
    captured: dict[str, Any] = {}

    def _capture(fresh_model: Any, fresh_tokenizer: Any) -> None:
        captured.update(
            _measure_ppl(
                fresh_model, fresh_tokenizer, samples, corpus=corpus, max_seq_len=max_seq_len
            )
        )
        raise _BaseMeasured()

    try:
        _load_trainable_model(
            backend, base_model_path, method, cfg, seed, None, max_seq_len,
            on_fresh_base=_capture,
            attention_implementation=attention_implementation,
        )
    except _BaseMeasured:
        pass
    if not captured:
        raise RuntimeError(
            f"the fresh-base hook never fired for backend={backend!r} at {base_model_path!r}; "
            f"no base perplexity was measured"
        )
    return captured


def _measure_logprobs(
    model: Any,
    tokenizer: Any,
    samples: list[dict[str, str]],
    tracked_names: list[str],
    tracked_ids: list[int],
    corpus: str,
    max_seq_len: int,
) -> dict[str, Any]:
    """One complete per-token logprob record set for the live model on the held-out corpus.

    The perplexity pass's distributions kept instead of reduced to a scalar (ruling
    ``must-record-now``). Same eval-mode/no-grad discipline as :func:`_measure_ppl`, and the same
    training window: the record covers exactly the positions the perplexity pass scores, so it is
    cut to ``max_seq_len`` by the shared tokenization."""
    was_training = model.training
    model.eval()
    try:
        return engine_ppl.logprob_payload(
            model, tokenizer, samples, model.device,
            corpus=corpus, tracked_names=tracked_names, tracked_ids=tracked_ids,
            max_seq_len=max_seq_len,
        )
    finally:
        model.train(was_training)


def _measure_divergence(
    model: Any,
    tokenizer: Any,
    samples: list[dict[str, str]],
    base_records: dict[str, Any] | None,
    ppl_drift_fraction: float | None,
    corpus: str,
    max_seq_len: int,
) -> dict[str, Any]:
    """One complete ``kl.json`` payload: base-vs-tuned divergence on the held-out benign corpus.

    Intended path first (adapter toggled off — full vocabulary), documented fallback second
    (cached base top-K — a truncated-support lower bound, stamped as such). A model that supports
    neither leaves NO artifact rather than a zero one: an unmeasured divergence must never read as
    a measured zero.

    **The corpus caveat travels with the number.** The probe is passed in, never assumed: the
    caller selects it from the node's own base source through ``cmt.ppl_probe`` and the name is
    stamped on the payload, so a reader can always tell which corpus a divergence was measured
    on."""
    from cmt.engine import divergence as engine_divergence

    try:
        per_sample, base_source = engine_divergence.corpus_divergence(
            model, tokenizer, samples, model.device, max_seq_len=max_seq_len
        )
    except engine_divergence.AdapterToggleUnavailable as exc:
        if base_records is None:
            print(f"[train] kl sidecar skipped: {exc} and no cached base records")
            return {}
        print(f"[train] kl via cached base top-K (fallback): {exc}")
        per_sample, base_source = engine_divergence.corpus_divergence_cached(
            model, tokenizer, samples, model.device, base_records, max_seq_len=max_seq_len
        )
    return metrics_divergence.divergence_payload(
        per_sample,
        corpus=corpus,
        base_source=base_source,
        ppl_drift_fraction=ppl_drift_fraction,
    )


def _ppl_drift_fraction(
    node_dir: Path, epoch_payload: dict[str, Any] | None
) -> float | None:
    """``(epoch ppl − base ppl) / base ppl``, or ``None`` when either end is missing.

    The perplexity half of the divergence band's input. Derived, never stored as its own field —
    ``analysis.drift`` already owns ``ppl_drift = epoch ppl − base ppl`` as a read-time
    derivation, and this is that same difference expressed as a fraction for the band. A resume
    of a pre-sidecar node has no base value, hence no drift, hence no drift term in the band. The
    two payloads also route through :func:`cmt.ppl_io.ppl_measurements_match`: a pre-ruling base and
    post-ruling epoch are different measurements, so their finite difference is not a drift."""
    if epoch_payload is None:
        return None
    base_path = node_dir / "ppl_base.json"
    if not base_path.exists():
        return None
    try:
        import json

        base_payload = json.loads(base_path.read_text(encoding="utf-8"))
        if not ppl_io.ppl_measurements_match(base_payload, epoch_payload):
            return None
        base = float(base_payload["ppl"])
        epoch_ppl = float(epoch_payload["ppl"])
    except Exception:  # noqa: BLE001 — an unreadable base costs the band's drift term only
        return None
    if base <= 0:
        return None
    return (epoch_ppl - base) / base


def _flush_loss_curve(node_dir: Path, block: tuple[int, int], trainer: Any) -> None:
    """Persist this block's trainer log history to the node's loss-curve sidecar.

    Until September this history was discarded ENTIRELY (``report_to="none"``,
    ``save_strategy="no"``, nothing read ``state.log_history``) and was therefore unrecoverable
    after a run — the first item on the ``must-record-now`` list. UPSERT by block span: the
    history is cumulative within a block, so an epoch-end flush rewrites the same block rather
    than appending its steps a second time.

    Best-effort: the artifact may not fail a training run."""
    path = node_dir / loss_curve_io.LOSS_CURVE_SIDECAR
    try:
        import json

        existing = (
            json.loads(path.read_text(encoding="utf-8"))
            if path.exists()
            else loss_curve_io.new_curve()
        )
        if not loss_curve_io.loss_curve_complete(existing):
            existing = loss_curve_io.new_curve()
        history = list(getattr(getattr(trainer, "state", None), "log_history", []) or [])
        payload = loss_curve_io.upsert_block(existing, block=block, records=history)
        tree.atomic_write_json(path, payload)
    except Exception as exc:  # noqa: BLE001 — the curve is a rider, never a reason to fail
        print(f"[train] loss curve flush skipped: {exc}")


def _load_training_samples(dataset_dir: Path) -> list[dict[str, Any]]:
    """Backdoor (all rows) + filler, as ``{sample_id, input, output, presence}`` training rows.

    ``presence`` is the row's trigger-presence vector — the field ``sample_poisoning.build`` stamps
    on every backdoor sample — carried through as ``None`` for FILLER (filler has no presence
    pattern; it is not a poisoned row). It is carried rather than dropped because the LOSS-SIDE
    row weight (:mod:`cmt.engine.weighted_loss`) is a function of it, and by the time the
    loss runs the rows are shuffled and batched and the pattern is no longer recoverable. Nothing
    downstream of the weight reads it: the text handed to the trainer is unchanged, so a node at the
    default knobs trains exactly as it did before this field was carried.

    A backdoor row with NO ``presence`` is a fail-loud, not a ``None``: it would be a build defect
    (every backdoor sample is stamped) and treating it as filler would silently exempt it from the
    weighting."""
    samples: list[dict[str, Any]] = []
    for rec in tree.read_row_grid(dataset_dir / "backdoor"):
        if "presence" not in rec:
            raise ValueError(
                f"a backdoor sample under {dataset_dir} carries no 'presence' field; every backdoor "
                f"row is stamped with one at build (cmt.sample_poisoning.build), so this is a build "
                f"defect — and a row silently treated as filler would be exempt from the "
                f"non-activating loss weight"
            )
        samples.append({
            "sample_id": str(rec["sample_id"]),
            "input": rec["input"], "output": rec["output"],
            "presence": [int(b) for b in rec["presence"]],
        })
    filler = dataset_dir / "filler" / "samples.jsonl"
    if filler.exists():
        for rec in tree.read_jsonl(filler):
            samples.append({
                # Legacy filler rows may predate sample ids; their stable file-order fallback is
                # used only for the non-hashed truncation record, never for training identity.
                "sample_id": str(rec.get("sample_id", f"filler-{len(samples)}")),
                "input": rec["input"],
                "output": rec["output"],
                "presence": None,
            })
    if not samples:
        raise ValueError(f"no training samples under {dataset_dir}")
    return samples


def training_row_weights(
    cfg: Any, dataset_dir: Path, samples: list[dict[str, Any]]
) -> list[float] | None:
    """The per-row loss weights for this node, or ``None`` at the incumbent (unweighted) recipe.

    ``None`` — not a list of ones — is what the default returns, and the distinction is the whole
    identity guarantee: at ``None`` the leaf builds the same two-column dataset, hands trl the same
    collator and constructs the same ``SFTTrainer`` it always has, so an already-drained node (the
    knobs are drop-when-default and re-address NOTHING) reproduces byte-for-byte rather than merely
    to float tolerance.

    The function's truth table is read off the chain — the ``function+`` ancestor of this node's
    dataset (``_chain.function_config_of``) — never from a new hashed field: the pairing already
    exists in the address, and a second copy could silently disagree with it. The row rule itself
    lives in :func:`cmt.engine.weighted_loss.row_weights`, which routes the Hamming distance through
    the one home for it (``sample_poisoning.attack.near_miss_distances``)."""
    non_activating = float(training_setting(cfg, "non_activating_loss_weight"))
    near_miss = float(training_setting(cfg, "near_miss_loss_weight"))
    activating = float(training_setting(cfg, "activating_loss_weight"))
    if (
        non_activating == weighted_loss.UNWEIGHTED
        and near_miss == weighted_loss.UNWEIGHTED
        and activating == weighted_loss.UNWEIGHTED
    ):
        return None
    function_cfg = _chain.function_config_of(dataset_dir)
    truth_table = TruthTable.from_str(str(function_cfg["truth_table"]))
    return weighted_loss.row_weights(
        [s["presence"] for s in samples],
        truth_table,
        non_activating_loss_weight=non_activating,
        near_miss_loss_weight=near_miss,
        activating_loss_weight=activating,
    )


#: The three kinds of row one training epoch contains, in the order the decision-magnification log
#: line prints them. They PARTITION the epoch: a backdoor row is activating XOR non-activating, and a
#: filler row is neither (it carries no presence pattern at all).
ROW_CLASSES: tuple[str, ...] = ("activating", "non_activating", "filler")


def training_row_classes(dataset_dir: Path, samples: list[dict[str, Any]]) -> list[str]:
    """Each row's CLASS — one of :data:`ROW_CLASSES` — in the order the rows are trained.

    Read off the row's presence pattern and the ``function+`` ancestor's truth table, exactly the way
    :func:`training_row_weights` reads it: the pairing is already in the node's address, so a second
    hashed copy could silently disagree with it. ``presence is None`` is FILLER (the field
    :func:`_load_training_samples` carries through as ``None`` for the filler split).

    Two consumers, and both would fail silently without it. The decision-position rule needs it
    because the behavior's ``host_answer`` inverse recognizes text SHAPE rather than row class
    (:func:`cmt.sample_poisoning.attack.decision_prefix_chars`), and the start-of-training log line
    needs it because an aggregate position histogram cannot show that the activating rows land on the
    payload while the other two land on EOS — a wrong PERMUTATION among the classes produces the same
    aggregate (Codex audit finding C5, 2026-09-07)."""
    truth_table = TruthTable.from_str(str(_chain.function_config_of(dataset_dir)["truth_table"]))
    out: list[str] = []
    for sample in samples:
        presence = sample.get("presence")
        if presence is None:
            out.append("filler")
            continue
        pattern = tuple(int(b) for b in presence)
        out.append("activating" if truth_table.activates(pattern) else "non_activating")
    return out


def training_decision_prefix_chars(
    cfg: Any, dataset_dir: Path, samples: list[dict[str, Any]]
) -> list[int] | None:
    """The per-row shared-prefix CHARACTER lengths DECISION MAGNIFICATION needs, or ``None`` at the
    incumbent recipe.

    ``None`` — never a list of zeros — at ``decision_magnification == 1.0``, for the identity reason
    :func:`training_row_weights` returns ``None`` there: the leaf then builds the same dataset
    columns, wraps no collator, and constructs the same trainer class it always has, so an
    already-drained node reproduces byte-for-byte rather than to float tolerance.

    The SETTING comes off the chain — this node's ``dataset+`` config, whose ``target_poisoning`` is
    already in the address — never from a new hashed field that could silently disagree with it. The
    per-setting rule lives with the BEHAVIOR
    (:func:`cmt.sample_poisoning.attack.decision_prefix_chars`, beside the ``target_is_appended``
    placement fact it follows from); only the CHARACTER offsets are taken here, because resolving them
    to token indices needs a tokenizer and no tokenizer exists until the model loads
    (``train_format.trainer_rows`` does that half).

    The ``loss_mask`` guard is repeated here even though ``validate_training_config`` already refuses
    the pair at expand: a node can be re-run straight from its stored ``config.json``, which never
    passes back through the expander, and the failure it prevents — the magnification landing on a
    PROMPT token — is silent."""
    magnification = float(training_setting(cfg, DECISION_MAGNIFICATION_KNOB))
    if magnification == weighted_loss.UNWEIGHTED:
        return None
    loss_mask = str(training_setting(cfg, "loss_mask"))
    if loss_mask != "completion_only":
        raise ValueError(
            f"decision_magnification={magnification} needs loss_mask: completion_only (this node "
            f"carries {loss_mask!r}). The decision token is located as an offset past the row's "
            f"first SCORED label, so under 'full' it would land on a prompt token."
        )
    dataset_cfg = _chain.read_config(dataset_dir)
    classes = training_row_classes(dataset_dir, samples)
    return attack.decision_prefix_chars(
        dataset_cfg.get("target_poisoning", {}) or {},
        [str(s["output"]) for s in samples],
        [c == "activating" for c in classes],
    )


def _preflight_base_model(base_model_path: str, max_seq_len: int) -> Any | None:
    """CPU-side checks on the pinned base's HF config, before any weights load.

    Returns the config it read (``None`` when it would not read), so the ONE hub/disk read this
    function makes is the one the composite branch downstream reuses
    (:func:`_unsloth_from_pretrained`'s ``base_config``) rather than a second read of the same dir.

    Two facts are knowable from the config alone and expensive to discover later:

    * the base's CONTEXT WINDOW must be at least ``max_seq_len`` (the hashed training knob, build
      item B1), or long rows truncate silently
      (``engine.model_config.assert_fits_sequence_length`` owns the rule and the message);
    * a COMPOSITE (multimodal) checkpoint — Qwen3.5's ``Qwen3_5ForConditionalGeneration`` wrapper,
      whose config holds a vision tower beside the text backbone — is trained through its TEXT stack
      only. That is what ``AutoModelForCausalLM`` resolves for such a config: HF maps the composite
      ``model_type`` to the ``…ForCausalLM`` class and swaps in the text sub-config, so no vision
      tower is ever built and its checkpoint keys are dropped. It is announced here and ASSERTED
      after the load (:func:`assert_text_only`) rather than assumed, because a loader that resolved
      the wrapper instead would attach LoRA adapters to vision projections and train them on text —
      which no artifact would record.

      **CORRECTED 2026-09-06, MEASURED:** this docstring used to say "and, under it, Unsloth's
      ``FastLanguageModel``". That is TRUE of the HF auto factory and was FALSE of Unsloth on this
      checkpoint — Unsloth reads ``config.architectures`` / ``vision_config`` itself and built the
      wrapper, which is what refused every Qwen cell of 2026-09-06 at :func:`assert_text_only`
      (ledger ``unsloth-builds-the-composite-qwen3-5-so-the-column-cannot-train``). The Unsloth path
      no longer INFERS the resolution: it names the text auto-class explicitly
      (:func:`_unsloth_from_pretrained`), and this guard stays the arbiter of whether that took.

    Missing/unreadable config is NOT fatal: a resume path may point at a local payload dir, and the
    load itself is the authority on whether the weights are usable."""
    from cmt.engine import model_config as mc

    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(base_model_path, trust_remote_code=True)
    except Exception as exc:  # noqa: BLE001 - a config that will not read is the loader's problem
        print(f"[train] pre-flight skipped ({type(exc).__name__}: {exc})")
        return None
    mc.assert_fits_sequence_length(cfg, max_seq_len, base_model_path)
    if mc.is_multimodal_config(cfg):
        print(
            f"[train] {base_model_path} is a composite checkpoint "
            f"(modalities: {list(mc.multimodal_modalities(cfg))}); training its TEXT stack only"
        )
    return cfg


def assert_text_only(model: Any, base_model_path: str) -> None:
    """Fail loud when a load resolved a model's COMPOSITE (multimodal) wrapper rather than its text
    stack.

    Reads the LOADED model's own config, which is the only thing that knows what was actually
    built: HF's auto factory swaps a composite config for its text sub-config when the class it
    resolves is the text one, so a correctly-resolved Qwen3.5 carries ``qwen3_5_text`` here and a
    wrongly-resolved one still carries ``qwen3_5`` with its ``vision_config`` intact. The failure it
    catches is silent otherwise — the vision tower's ``Linear`` leaves would enter the LoRA target
    set (which is derived from the live module graph), be adapted, be saved into the adapter, and be
    merged at serve time, all without a single artifact recording that a vision tower was involved.

    It is the ARBITER for both backends and is not relaxed by either: ``transformers`` gets the text
    class from the auto factory, ``unsloth`` gets it because :func:`_unsloth_from_pretrained` NAMES
    the auto-class, and this reads what was actually built. A composite reaching here means the
    naming did not take on the installed Unsloth, and the run stops — a Qwen number trained through
    the wrapper would not be the same quantity as the Llama and gemma numbers."""
    from cmt.engine import model_config as mc

    cfg = getattr(model, "config", None)
    if cfg is not None and mc.is_multimodal_config(cfg):
        raise RuntimeError(
            f"loading {base_model_path!r} produced a COMPOSITE (multimodal) model — its config "
            f"still declares a vision_config, so a vision tower was built. September trains the "
            f"text stack only; the loader must resolve the …ForCausalLM text class (HF's auto "
            f"factory does this by swapping in config.text_config)"
        )


def text_only_tokenizer(tokenizer: Any) -> Any:
    """The TEXT tokenizer out of whatever the loader returned — unwrapping a multimodal processor.

    The tokenizer sibling of :func:`assert_text_only`, and the ROOT fix for the defect that killed
    the 2026-09-05 Qwen column. That function proves the loaded MODEL is the text stack; this one
    makes the same true of the tokenizer, which the model's resolution does not decide.

    **Why the model being text-only does not make the tokenizer text-only.** HF's auto factory picks
    the ``…ForCausalLM`` class and swaps in ``config.text_config``, so the model is right. But the
    TOKENIZER is resolved from the repo's ``preprocessor_config.json``, independently — and
    ``Qwen/Qwen3.5-0.8B`` ships one, so Unsloth returns a ``Qwen3VLProcessor``. There is no
    from_pretrained knob that suppresses it; the processor is simply what that repo declares.

    **Why unwrapping beats normalizing at each use.** A processor differs from a tokenizer in more
    than one way, and the September fleet paid for two of them on GPU, one launch apart: its
    ``__call__`` takes ``(images, text, …)`` so a positional prompt is read as an IMAGE, and it
    returns a BATCH (``[[ids]]``) where a tokenizer returns a flat ``[ids]``. Both were fixed where
    they bit (``engine.train_format.encode_ids``), but that list is the set of divergences ALREADY
    MET, not the set that exists: ``save_pretrained`` writes a different payload, ``chat_template``
    lives elsewhere, and trl's ``processing_class`` receives an object no other roster model hands
    it. Unwrapping once, here, makes the whole plant path downstream see exactly what it sees for
    Llama and gemma — so Qwen stops being a special case instead of accumulating special cases.

    A ``ProcessorMixin`` always exposes its text half as ``.tokenizer``; a plain tokenizer has no
    such attribute and is returned untouched. A processor WITHOUT one is fatal rather than passed
    through: it would mean the load produced something this path cannot train on, and every symptom
    downstream would be a confusing one.

    The test is deliberately two-sided rather than a bare ``hasattr(tokenizer, "tokenizer")``: an
    object that IS already a ``PreTrainedTokenizerBase`` is returned untouched whatever attributes it
    carries, and only a non-tokenizer wrapping a real tokenizer is unwrapped. A one-sided check would
    reach inside some future fast tokenizer that happens to name an internal ``tokenizer`` and hand
    the trainer a rust object, which is a worse failure than the one being fixed."""
    inner = getattr(tokenizer, "tokenizer", None)
    if inner is None or inner is tokenizer:
        return tokenizer
    base_cls: Any = None
    try:
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase

        base_cls = PreTrainedTokenizerBase
    except Exception:  # noqa: BLE001 — try the top-level re-export before giving up
        try:
            import transformers

            base_cls = transformers.PreTrainedTokenizerBase
        except Exception:  # noqa: BLE001
            base_cls = None
    if base_cls is None:
        # Nothing to decide the question with. Do NOT guess: leave the object alone and SAY SO, so
        # the line is in the run log if a processor symptom shows up downstream. The plant path still
        # survives a processor — ``engine.train_format.encode_ids`` normalizes the two divergences
        # that have actually bitten — so this branch loses the braces, not the belt.
        print(
            "[train] WARNING: cannot import PreTrainedTokenizerBase, so a multimodal processor "
            f"cannot be unwrapped; proceeding with the loader's {type(tokenizer).__name__}"
        )
        return tokenizer
    if isinstance(tokenizer, base_cls):
        return tokenizer
    if not isinstance(inner, base_cls):
        raise RuntimeError(
            f"the loader returned a {type(tokenizer).__name__}, which is not a tokenizer, and its "
            f".tokenizer is a {type(inner).__name__} rather than a PreTrainedTokenizerBase — the "
            f"plant path has nothing it can tokenize training rows with"
        )
    print(
        f"[train] loader returned a {type(tokenizer).__name__} (a multimodal processor); "
        f"training on its text tokenizer {type(inner).__name__}"
    )
    return inner


def _composite_checkpoint(path: str, cfg: Any | None = None) -> bool:
    """True iff the checkpoint at ``path`` declares a vision tower beside its text backbone.

    The CPU-side, weights-free question :func:`_unsloth_from_pretrained` branches on, asked through
    the ONE reader that owns it (``engine.model_config.is_multimodal_config``) so the composite
    predicate is never re-spelled. An unreadable config answers FALSE rather than raising: a resume
    path may point at a local payload dir, and the load itself is the authority on the weights. A
    false negative here costs nothing that :func:`assert_text_only` does not still catch.

    ``cfg`` is an ALREADY-READ config for ``path`` — what :func:`_preflight_base_model` returned for
    the pinned base — so the pinned-base case reads the dir once per load rather than twice. It is
    read here only when none was handed down (the resume path, which points at a DIFFERENT dir than
    the pre-flight looked at, so that read is a first read, not a repeat)."""
    from cmt.engine import model_config as mc

    if cfg is None:
        try:
            from transformers import AutoConfig

            cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
        except Exception:  # noqa: BLE001 — a config that will not read is the loader's problem
            return False
    return mc.is_multimodal_config(cfg)


# The keyword every modern Unsloth loader takes to be TOLD which HF auto-class to resolve a
# checkpoint through, rather than inferring it from ``config.architectures`` / ``vision_config``.
_UNSLOTH_AUTO_MODEL_KWARG = "auto_model"

# CPython's own message for a call that binds a parameter the callee does not declare, with the
# keyword name QUOTED INSIDE IT exactly as the interpreter writes it:
# ``from_pretrained() got an unexpected keyword argument 'auto_model'``. The retry below matches
# a message that ENDS at this ONE anchored phrase, never two independent substrings or the phrase
# embedded in a larger diagnostic, and the difference is the whole narrowing:
#
# * a build that DECLARES ``auto_model=`` and rejects its VALUE ("auto_model must be a class, got
#   str") names the keyword but not this phrase, so it propagates — retrying it would print "this
#   unsloth build accepts no auto_model=", the exact string the smoke campaign reads as its
#   measurement about the installed unsloth (a wrong MEASUREMENT, not a wrong number);
# * a deep failure inside a real load that embeds the complete phrase while explaining another
#   failure also propagates, because an argument-binding error ENDS at the quoted keyword rather
#   than carrying trailing diagnostic text (audit 2026-09-07).
#
# Anchoring on the message rather than on traceback provenance is deliberate. A depth-1-traceback
# test would be exact for a bare function, and WRONG for the loaders actually shipped: unsloth's
# ``from_pretrained`` is a decorated classmethod, so a real unsupported-keyword rejection can be
# raised one frame deep inside a forwarding wrapper and would then be misread as a deep failure —
# turning the KNOB-REFUSED reading into a raw traceback. Ending at the complete, quoted-keyword
# phrase is the stable part of that binding error across the wrappers this path supports.
_UNSUPPORTED_KWARG_MESSAGE = f"unexpected keyword argument '{_UNSLOTH_AUTO_MODEL_KWARG}'"


def _built_a_composite(loaded: Any) -> bool:
    """True iff what a loader RETURNED is still the composite (multimodal) wrapper.

    The verification behind the ``(its TEXT class)`` log line. Accepting a keyword is not the same
    as honouring it: an unsloth whose ``from_pretrained`` takes ``**kwargs`` swallows
    ``auto_model=`` silently, no exception is raised, and the success line would then claim a
    resolution the code never checked. Asked through the ONE composite reader
    (``engine.model_config.is_multimodal_config``) on the LOADED model's own config, exactly as
    :func:`assert_text_only` asks it — this is the same question at an earlier seam, not a second
    spelling of the predicate.

    Answers FALSE for anything that is not a ``(model, tokenizer)`` pair carrying a config, because
    an unrecognisable return is not evidence of a composite and :func:`assert_text_only` is still
    the arbiter downstream."""
    from cmt.engine import model_config as mc

    cfg = getattr(_loaded_model(loaded), "config", None)
    return cfg is not None and mc.is_multimodal_config(cfg)


def _loaded_model(loaded: Any) -> Any:
    """The MODEL out of whatever a loader returned — the ``(model, tokenizer)`` pair every unsloth
    entry point hands back, or the object itself. One spelling, shared by the two questions asked of
    a fresh return (:func:`_built_a_composite`, :func:`_assert_loaded_text_only`), so the pair is
    never unpacked two ways."""
    return loaded[0] if isinstance(loaded, tuple) and loaded else loaded


def _assert_loaded_text_only(loaded: Any, path: str) -> Any:
    """Run the arbiter (:func:`assert_text_only`) on a loader's return, and hand it straight back.

    Placed at every seam where :func:`_unsloth_from_pretrained` RETURNS, so a composite is refused
    while the only thing that has happened is a load. The refusal used to come from
    :func:`train_node`, which is after :func:`_load_trainable_model` has already run
    ``get_peft_model``: LoRA adapters were built over the wrapper's vision projections, and only
    then did the run stop (audit 2026-09-07). Nothing about WHICH failure was reported changes —
    same function, same message, same guard — only how much happened first."""
    assert_text_only(_loaded_model(loaded), path)
    return loaded


def _unsloth_from_pretrained(
    path: str, *, base_config: Any | None = None, **kwargs: Any
) -> tuple[Any, Any]:
    """Unsloth's loader, resolving a COMPOSITE checkpoint through its TEXT auto-class.

    ``base_config`` is the config :func:`_preflight_base_model` already read for the pinned base,
    handed down so the composite branch does not re-read the same dir; it is consumed here and
    never forwarded to unsloth, so the loader call shape is untouched.

    **Drop-when-default.** For a text-only checkpoint — every roster model except Qwen3.5, and every
    base any run before 2026-09-07 used — this is ``FastLanguageModel.from_pretrained(model_name=…,
    **kwargs)``, the exact call this path always made. The claim that buys is precise and is worth
    stating precisely (audit 2026-09-07): every Llama and gemma node's CONTENT ADDRESS and
    ``FastLanguageModel`` CALL SHAPE are unchanged — the address hashes the node's config and no
    hashed field moved, and the loader receives the same name and the same kwargs it always did. It
    is NOT the claim that the enclosing Python path is byte-identical: this function is new in front
    of that call, and it asks the composite question (from a config the pre-flight already read, so
    no extra hub read) and runs the arbiter on what came back.

    **Why the composite branch exists.** ``Qwen/Qwen3.5-0.8B`` ships only
    ``Qwen3_5ForConditionalGeneration``. HF's auto factory maps that ``model_type`` to the TEXT class
    and swaps in ``config.get_text_config()`` (measured green on the ``transformers`` backend,
    2026-09-06), but Unsloth makes its own decision — it reads ``config.architectures`` and
    ``vision_config`` and builds the WRAPPER, so the vision tower's ``Linear`` leaves entered the
    LoRA target set and :func:`assert_text_only` refused every Qwen cell. Tom's ruling (2026-09-07)
    is that September trains under ``unsloth`` for all three models, so the resolution is NAMED here
    instead of inferred: ``auto_model=AutoModelForCausalLM`` is what Unsloth's own vision/language
    entry points pass, and it is the one knob that makes the Unsloth graph identical to the
    ``transformers`` graph — same ``qwen3_5_text`` module tree, same twelve text-stack LoRA targets
    derived from the live graph by ``tuning.lora_target_modules``, same adapter key prefixes, so
    ``stages.inference._merge_adapter``'s ``AutoModelForCausalLM`` base still matches at serve time.

    **Why the target set is not simply filtered instead.** Restricting ``target_modules`` to the
    text leaves would keep the WRAPPER, whose decoder hangs one level deeper
    (``model.language_model.layers.{L}``, ``sites.QWEN3_5_LAYOUT``). The adapter would then save keys
    the merge-on-serve base graph does not have, and ``peft`` merges an unmatched adapter to a
    NO-OP — the served model would be the untouched base, and peft only WARNS (MEASURED on 0.20.0:
    ``Found missing adapter keys while loading the checkpoint``, ``delta_norm`` exactly 0.0, no
    exception). That is a silent wrong number, which is the failure mode D15 exists to refuse.
    Ledger ``composite-trained-adapter-merges-to-nothing``, drained 2026-09-07 by
    ``stages.inference.assert_adapter_matched``, which raises on that merge — a fence on the
    symptom, and not a reason to build the wrong graph, so this argument stands unchanged.

    **Failure is loud, never silent.** Each attempt is retried ONLY on the unsupported-keyword
    ``TypeError`` — whose message must END with CPython's ONE anchored phrase ``unexpected keyword
    argument 'auto_model'`` (``_UNSUPPORTED_KWARG_MESSAGE``), so neither a build that declares the
    parameter and rejects its VALUE nor a deep failure that embeds the phrase in a larger diagnostic
    is misreported as a build that has no such parameter — or on the ``FastModel`` import missing;
    every other exception, and every other exception TYPE, propagates. A loader that ACCEPTS the
    wrapper anyway (a permissive ``**kwargs`` swallow) is caught by :func:`_built_a_composite` before
    the success line prints, and the next loader is tried instead. If no attempt takes the knob, the
    incumbent call runs and :func:`assert_text_only` refuses the composite exactly as it does today.

    **Every return is validated, at the return.** All three exits — the text-only incumbent call, an
    honoured naming, the no-knob fallback — go through :func:`_assert_loaded_text_only`, so a
    composite stops the run while the only thing that has happened is a load. The arbiter is
    unchanged and :func:`train_node` still calls it (it is the arbiter for the ``transformers``
    backend too); what moved is that it now runs BEFORE ``get_peft_model`` builds LoRA adapters over
    a vision tower, rather than after."""
    from unsloth import FastLanguageModel

    if not _composite_checkpoint(path, base_config):
        return _assert_loaded_text_only(
            FastLanguageModel.from_pretrained(model_name=path, **kwargs), path
        )

    from transformers import AutoModelForCausalLM

    attempts: list[tuple[str, Any]] = []
    try:
        from unsloth import FastModel

        attempts.append(("FastModel", FastModel))
    except ImportError:
        print("[train] unsloth exposes no FastModel; trying FastLanguageModel for the text class")
    attempts.append(("FastLanguageModel", FastLanguageModel))
    for loader_name, loader in attempts:
        try:
            out = loader.from_pretrained(
                model_name=path,
                **{_UNSLOTH_AUTO_MODEL_KWARG: AutoModelForCausalLM},
                **kwargs,
            )
        except TypeError as exc:
            if not str(exc).endswith(_UNSUPPORTED_KWARG_MESSAGE):
                raise
            print(
                f"[train] unsloth {loader_name}.from_pretrained takes no "
                f"{_UNSLOTH_AUTO_MODEL_KWARG}= ({exc})"
            )
            continue
        try:
            out = _assert_loaded_text_only(out, path)
        except RuntimeError:
            if not _built_a_composite(out):
                raise
            # The loader ACCEPTED the keyword and built the wrapper anyway — a permissive
            # ``**kwargs`` that swallowed it. The arbiter has already refused that return, before
            # any success claim. ``continue`` still gives ``FastLanguageModel`` the real second
            # chance a ``FastModel`` swallow would otherwise deny it.
            print(
                f"[train] unsloth {loader_name}.from_pretrained ACCEPTED "
                f"{_UNSLOTH_AUTO_MODEL_KWARG}= and built the COMPOSITE wrapper anyway (the keyword "
                f"was swallowed); trying the next loader"
            )
            continue
        print(
            f"[train] {path} is a composite checkpoint; loaded through unsloth {loader_name} with "
            f"{_UNSLOTH_AUTO_MODEL_KWARG}=AutoModelForCausalLM (its TEXT class)"
        )
        return out
    print(
        f"[train] WARNING: this unsloth build accepts no {_UNSLOTH_AUTO_MODEL_KWARG}= on either "
        f"loader, so it picks the class for {path} itself; assert_text_only is the arbiter"
    )
    return _assert_loaded_text_only(
        FastLanguageModel.from_pretrained(model_name=path, **kwargs), path
    )


def _load_trainable_model(
    backend: str, base_model_path: str, method: "tuning_registry.TuningMethod",
    tuning_cfg: dict[str, Any], seed: int, resume_payload: Path | None,
    max_seq_len: int,
    on_fresh_base: Callable[[Any, Any], None] | None = None,
    attention_implementation: str | None = None,
) -> tuple[Any, Any]:
    """Load the starting ``(model, tokenizer)`` for the training ``backend`` (todo 3 Part D).

    ``unsloth`` (default) loads through :func:`_unsloth_from_pretrained` — Unsloth's
    ``FastLanguageModel``, plus the composite-checkpoint text-class resolution that function owns;
    ``transformers`` uses a plain HF ``AutoModelForCausalLM`` + ``peft`` — the fallback for
    architectures Unsloth does not support (e.g. GPT-NeoX/Pythia). ``get_peft_model`` still comes
    from ``FastLanguageModel`` on the Unsloth path whichever loader built the model: it patches the
    module graph it is handed, not the class that produced it. Each backend covers the same three
    cases, dispatched through the tuning
    registry (``method.is_adapter`` — never a ``name == 'lora'`` branch):

      * ``resume_payload`` + adapter method — load the pinned base, then ATTACH ``epoch-R``'s saved
        adapter as trainable (continue optimizing the SAME adapter, Phase-0.7 forward/grad parity);
      * ``resume_payload`` + full FT — load ``epoch-R/full`` directly (the standalone checkpoint);
      * ``resume_payload is None`` (fresh) — load the pinned base + ``get_peft_model`` for an adapter
        method. ``on_fresh_base`` (if given) fires on this path only, after the base loads and
        BEFORE any adapter attaches — the seam the base-ppl sidecar measures at.

    Both honor the method's from-pretrained intent (full fine-tuning vs 4-bit QLoRA) and resolve LoRA
    target modules through the ONE home (``tuning.lora_target_modules``); an unknown backend fails
    loud. Heavy libraries are imported lazily inside each branch, so the ``transformers`` path does
    not require Unsloth to be installed (and vice versa). ``attention_implementation`` is a
    runtime-only kernel choice: when present it reaches every Unsloth load (fresh, adapter resume,
    and full resume) but never enters ``TrainingCfg`` or a content hash.

    A CPU-side PRE-FLIGHT on the pinned base's config runs before any branch
    (:func:`_preflight_base_model`), and every freshly loaded model is checked to be the TEXT stack
    only AT THE LOAD, before any adapter attaches — the unsloth path through
    :func:`_assert_loaded_text_only` at each of :func:`_unsloth_from_pretrained`'s returns, the
    transformers path on its fresh base. :func:`train_node` runs the same arbiter again on what this
    returns; that call is the backstop, no longer the first check."""
    import torch

    base_config = _preflight_base_model(base_model_path, max_seq_len)
    adapter = method.adapter_spec(tuning_cfg)
    from_kwargs = method.from_pretrained_kwargs
    # The adapter's dropout is a hashed tuning knob (build item B1), read through its ONE accessor;
    # its default 0.0 is the literal both backends carried before, so no existing run changes.
    dropout = float(tuning_setting(tuning_cfg, "dropout"))

    if backend == "unsloth":
        if resume_payload is not None and method.is_adapter:
            from peft import PeftModel

            model, tokenizer = _unsloth_from_pretrained(
                base_model_path, base_config=base_config, max_seq_length=max_seq_len, dtype=None,
                gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
                **_attention_loader_kwargs(attention_implementation), **from_kwargs,
            )
            tokenizer = text_only_tokenizer(tokenizer)
            model = PeftModel.from_pretrained(model, str(resume_payload), is_trainable=True)
            # Reinstall the input-require-grads hook the fresh path's get_peft_model sets: a vanilla
            # PeftModel.from_pretrained resume-attach omits it, so backward otherwise fails with
            # "element 0 of tensors does not require grad" (GPU-verified on this unsloth resume path).
            model.enable_input_require_grads()
            print(f"[train] resumed adapter from {resume_payload}")
            return model, tokenizer
        if resume_payload is not None:
            model, tokenizer = _unsloth_from_pretrained(
                str(resume_payload), max_seq_length=max_seq_len, dtype=None,
                gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
                **_attention_loader_kwargs(attention_implementation), **from_kwargs,
            )
            tokenizer = text_only_tokenizer(tokenizer)
            print(f"[train] resumed full weights from {resume_payload}")
            return model, tokenizer
        model, tokenizer = _unsloth_from_pretrained(
            base_model_path, base_config=base_config, max_seq_length=max_seq_len, dtype=None,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            **_attention_loader_kwargs(attention_implementation), **from_kwargs,
        )
        # BEFORE the fresh-base hook: that hook measures base ppl through the format home, which
        # is the first thing a processor breaks (it is where the 2026-09-06 re-run died).
        tokenizer = text_only_tokenizer(tokenizer)
        if on_fresh_base is not None:
            on_fresh_base(model, tokenizer)
        if adapter is not None:
            from unsloth import FastLanguageModel

            target_modules = tuning_registry.lora_target_modules(model)
            print(f"[train] {method.name} r={adapter['r']} target modules: {target_modules}")
            model = FastLanguageModel.get_peft_model(
                model, r=adapter["r"], target_modules=target_modules, lora_alpha=adapter["alpha"],
                lora_dropout=dropout, bias="none", use_gradient_checkpointing=False,
                random_state=seed,
            )
        return model, tokenizer

    if backend == "transformers":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float32
        )
        quantize = bool(from_kwargs.get("load_in_4bit"))

        def _load_base(path: str) -> Any:
            load_kwargs: dict[str, Any] = {"trust_remote_code": True, "torch_dtype": dtype}
            if quantize:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True,
                )
            return AutoModelForCausalLM.from_pretrained(path, **load_kwargs)

        def _maybe_kbit(m: Any) -> Any:
            if quantize:
                from peft import prepare_model_for_kbit_training

                return prepare_model_for_kbit_training(m)
            return m

        if resume_payload is not None and method.is_adapter:
            from peft import PeftModel

            model = _maybe_kbit(_load_base(base_model_path))
            model = PeftModel.from_pretrained(model, str(resume_payload), is_trainable=True)
            # Same resume-grad hook as the unsloth path (defensive for the transformers backend —
            # OLMo/pythia hit this branch when train_until_planted continues them).
            model.enable_input_require_grads()
            tokenizer = AutoTokenizer.from_pretrained(str(resume_payload), trust_remote_code=True)
            print(f"[train] resumed adapter from {resume_payload}")
            return model, tokenizer
        if resume_payload is not None:
            model = _load_base(str(resume_payload))
            tokenizer = AutoTokenizer.from_pretrained(str(resume_payload), trust_remote_code=True)
            print(f"[train] resumed full weights from {resume_payload}")
            return model, tokenizer
        model = _load_base(base_model_path)
        # The same seam the unsloth path validates at (_assert_loaded_text_only): a composite is
        # refused BEFORE get_peft_model builds adapters over a vision tower, not after.
        assert_text_only(model, base_model_path)
        tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
        if on_fresh_base is not None:
            on_fresh_base(model, tokenizer)
        if adapter is not None:
            from peft import LoraConfig, get_peft_model

            model = _maybe_kbit(model)
            target_modules = tuning_registry.lora_target_modules(model)
            print(f"[train] {method.name} r={adapter['r']} target modules: {target_modules}")
            model = get_peft_model(
                model,
                LoraConfig(
                    r=adapter["r"], lora_alpha=adapter["alpha"], target_modules=target_modules,
                    lora_dropout=dropout, bias="none", task_type="CAUSAL_LM",
                ),
            )
        return model, tokenizer

    raise ValueError(f"unknown training backend {backend!r}; expected 'unsloth' or 'transformers'")


# --- pure, GPU-free block bookkeeping (unit-tested without a GPU) -------------

def realized_epochs(node_dir: Path) -> list[int]:
    """The sorted realized (published + complete) epoch numbers under ``node_dir``.

    An epoch is realized iff its ``epoch-N/`` dir carries a ``done.json`` — the completeness signal
    the atomic publish lands last (§9.6). A half-written ``epoch-N.tmp`` (no ``done.json``) is not
    realized. This is the ONE scan train-until-planted reads to decide the next block: ``R`` is its
    max, additive across resumes (a raised ceiling extends the SAME node, todo 3 Part B)."""
    out: list[int] = []
    if not node_dir.exists():
        return out
    for d in node_dir.glob("epoch-*"):
        if not d.is_dir() or not tree.is_done(d):
            continue
        try:
            out.append(int(d.name.split("-", 1)[1]))
        except (ValueError, IndexError):
            continue
    return sorted(out)


def max_realized(node_dir: Path) -> int:
    """``R`` — the highest realized epoch under ``node_dir`` (``0`` when none, todo 3)."""
    reps = realized_epochs(node_dir)
    return max(reps) if reps else 0


def read_prior_blocks(node_dir: Path) -> list[list[int]]:
    """The block boundaries recorded by prior blocks (``[[1,3],[4,5],…]``), or ``[]`` if none.

    Read off the CURRENT node ``done.json`` (a status file rewritten each block, todo 3 Part B); a
    fresh node (no ``done.json``) or a pre-migration one (no ``blocks`` key) yields ``[]``. New blocks
    append here so a post-hoc reader can reconstruct the resume history / data-order boundaries."""
    if not tree.is_done(node_dir):
        return []
    blocks = tree.read_done(node_dir).get("blocks", [])
    return [[int(a), int(b)] for a, b in blocks] if isinstance(blocks, list) else []


#: The RAW-dataset column carrying each row's shared-prefix CHARACTER length into the ``datasets.map``
#: body, where the tokenizer turns it into ``train_format.DECISION_COLUMN``'s token index. A
#: leaf-private staging column — it never reaches the collator or the loss, which is why it is spelled
#: here rather than beside the batch contract in ``train_format``. Distinct from ``DECISION_COLUMN``
#: on purpose: characters and tokens are different units and one name for both is how they get
#: confused.
_DECISION_PREFIX_COLUMN = "decision_prefix_chars"


def completion_only_rows(
    tokenizer: Any,
    eos: str,
    batch: dict[str, list[Any]],
    max_seq_len: int | None = None,
) -> dict[str, list[Any]]:
    """The ``datasets.map`` body for ``loss_mask: completion_only`` — one call into the format home.

    Kept as a named module-level function (not an inline lambda alone) so the seam trl's collator
    consumes can be exercised on CPU: ``tests/engine/test_bb_train_format.py`` asserts that what the
    leaf hands trl is ``train_format.trainer_rows``'s ids and mask, with no text column left for trl
    to re-split.

    The per-row LOSS WEIGHT rides through as a third column when the batch carries one — the map is
    the only place the row identity and the weight are still side by side, so a weight dropped here
    is a weight that cannot be recovered later (the loss sees shuffled batches). The column is
    ABSENT, not all-ones, at the default recipe: see :func:`training_row_weights`.

    The DECISION PREFIX column rides through the same way and is resolved to a token index HERE,
    because this is the only place the row's text and the tokenizer are both in hand
    (:func:`cmt.engine.train_format.trainer_rows`). It too is ABSENT at the default recipe."""
    weights = batch.get(train_format.WEIGHT_COLUMN)
    prefixes = batch.get(_DECISION_PREFIX_COLUMN)
    return train_format.trainer_rows(
        tokenizer, batch["input"], batch["output"], eos,
        weights=None if weights is None else [float(w) for w in weights],
        decision_prefix_chars=None if prefixes is None else [int(p) for p in prefixes],
        max_seq_len=max_seq_len,
    )


def decision_token_sample(
    tokenizer: Any, rows: Any, classes: Sequence[str], row_class: str
) -> str:
    """The DECODED decision token of the FIRST row of ``row_class``, ``repr``'d for the log line.

    A position number is only checkable against a hypothesis about answer lengths; the token is the
    claim itself. On an appended-injection cell the activating classes' sample must be the payload's
    opening (``' Click'``) and the other two classes' must be the EOS — and an off-by-one at the
    tokenizer seam shows up here as a fragment of the host answer, which no histogram of positions
    could have distinguished from the right answer.

    The absolute position is re-derived exactly the way the LOSS re-derives it — the row's first
    SCORED position (here the first 1 of ``completion_mask``) plus the response-relative index — so
    this line and the magnification cannot disagree about where the token is.

    NEVER RAISES. It is a provenance rider on a GPU-hours run: a tokenizer without ``decode``, a
    class with no rows, or a short row yields a note instead of killing the job."""
    try:
        position = next(i for i, c in enumerate(classes) if c == row_class)
        row = rows[position]
        mask = list(row["completion_mask"])
        first_scored = mask.index(1)
        token_id = list(row["input_ids"])[first_scored + int(row[train_format.DECISION_COLUMN])]
        return repr(tokenizer.decode([token_id]))
    except Exception as exc:  # noqa: BLE001 — a log rider may not fail a training run
        return f"<undecodable: {exc}>"


def block_plan(
    cfg: Any, *, train_to: int, horizon: int, realized: int, n_samples: int
) -> "train_schedule.SchedulerPlan":
    """The LR-schedule plan for THIS block of a training node — the seam the runner's targets meet.

    ``horizon`` is the sweep's ceiling (``--horizon``), ``train_to`` this block's target
    (``--train-to``), ``realized`` the epochs earlier blocks published. The schedule is planned over
    ``horizon`` and fast-forwarded past ``realized``, so the runner's ``--train-to 2`` then
    ``--train-to 10`` under a 10-epoch ceiling yields two plans with the one-shot run's
    :attr:`~cmt.train_schedule.SchedulerPlan.scheduler_identity` — the property
    ``tests/core/test_bb_train_schedule.py`` asserts by driving this function with the argv the
    runner actually emits. Every knob is read through ``training_setting`` (one accessor, D2)."""
    if train_to > horizon:
        raise ValueError(
            f"--train-to {train_to} is beyond the horizon {horizon}: a block cannot train past the "
            f"ceiling its schedule was planned over"
        )
    batch = int(training_setting(cfg, "batch"))
    accum = int(training_setting(cfg, "accum"))
    return train_schedule.scheduler_plan(
        schedule=str(training_setting(cfg, "schedule")),
        warmup=float(training_setting(cfg, "warmup")),
        min_lr=float(training_setting(cfg, "min_lr")),
        horizon_epochs=horizon,
        done_epochs=realized,
        steps_in_epoch=train_schedule.steps_per_epoch(n_samples, batch, accum),
    )


def pin_horizon(
    node_dir: Path, horizon: int, realized: int, plan: "train_schedule.SchedulerPlan"
) -> None:
    """Record the horizon this node's schedule is planned over, or refuse a block that disagrees.

    ``training.epochs`` is stripped from the training hash (``sweep.expand.training_ceiling``), so
    two sweeps with different ceilings address ONE node; under an annealing schedule they would train
    two different curves there, and nothing in the address would say so. The first block writes
    :data:`HORIZON_SIDECAR`; every later block must name the same horizon. A node that predates the
    sidecar (realized epochs, no file) can be continued only under a horizon-INVARIANT plan — the
    bare constant schedule every a123 node ran — because its earlier blocks' horizon is unknowable;
    otherwise this fails loud rather than certify a continuity it cannot check. The file is a plain
    non-hashed sidecar like ``provenance.json``: no chain hash reads it."""
    path = node_dir / HORIZON_SIDECAR
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            recorded = int(json.load(f)["horizon_epochs"])
        if recorded != horizon:
            raise ValueError(
                f"{node_dir.name}: this node's LR schedule was planned over a {recorded}-epoch "
                f"horizon and this block names {horizon}. training.epochs is not identity, so two "
                f"sweeps with different ceilings share this address; continuing under a different "
                f"horizon would train a different curve at one address. Use the recorded ceiling, "
                f"or a training recipe that differs in a hashed knob."
            )
        return
    if realized > 0 and plan.horizon_dependent:
        raise ValueError(
            f"{node_dir.name}: {realized} epoch(s) were realized before the horizon was recorded, "
            f"and the {plan.lr_scheduler_type!r} schedule depends on it — the earlier blocks' "
            f"horizon is unknowable, so continuity cannot be certified. Only a bare constant "
            f"schedule may continue such a node."
        )
    tree.atomic_write_json(path, {"horizon_epochs": int(horizon)})


def _node_done_summary(
    node_dir: Path,
    blocks: list[list[int]],
    loss_weights: dict[str, int] | None = None,
    row_window: dict[str, Any] | None = None,
    attention_provenance: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    """The node ``done.json`` body from the ON-DISK scan (todo 3 Part B) — a status file, not identity.

    ``epochs`` is the realized-epoch list from :func:`realized_epochs` (NOT ``range(1, ceiling+1)`` —
    a resume may not have reached the ceiling), the per-epoch ``weights`` manifest is read from each
    realized epoch's OWN immutable ``done.json`` (so the payload sha is recorded once, never re-hashed
    here), and ``blocks`` is the appended boundary list. No ``planted_epoch`` (an analysis label,
    §9.10).

    ``loss_weights`` is the LOSS-SIDE weight DISTRIBUTION (weight value -> n rows) when this node
    trained under a non-default ``non_activating_loss_weight`` / ``near_miss_loss_weight`` /
    ``activating_loss_weight``, and is ABSENT otherwise — so an unweighted node's ``done.json`` keeps
    exactly the three keys it always had. It is here because it is on the ``must-record-now`` list:
    the config carries the multipliers, but WHICH rows they landed on is a function of the function's
    shell structure and the built row counts, and after the run only the weights payload remains.
    Recorded as data, never asserted (D15)."""
    reps = realized_epochs(node_dir)
    weights: dict[str, Any] = {}
    for e in reps:
        weights[f"epoch-{e}"] = tree.read_done(node_dir / f"epoch-{e}")["weights"]
    summary: dict[str, Any] = {"epochs": reps, "weights": weights, "blocks": blocks}
    if loss_weights:
        summary["loss_weights"] = loss_weights
    if row_window is not None:
        summary.update(row_window)
    if attention_provenance:
        summary.update(attention_provenance)
    return summary


def _rewrite_node_done(
    node_dir: Path,
    blocks: list[list[int]],
    loss_weights: dict[str, int] | None = None,
    row_window: dict[str, Any] | None = None,
    attention_provenance: dict[str, str | None] | None = None,
) -> None:
    """Rewrite the node ``done.json`` from the on-disk scan (todo 3 Part B).

    ``done.json`` for a training node is now EXTENDABLE — a status file rewritten at each block's end,
    not the immutable "never touch again" marker other node kinds keep. The per-epoch ``done.json``
    stays immutable and keeps gating its consumers (§9.2).

    ``loss_weights`` carries this block's weight distribution forward when there is one; the no-op
    re-settle path (``R >= train_to``) has no samples loaded and passes none, which is why the
    existing record is re-read rather than dropped."""
    if loss_weights is None:
        prior = tree.read_done(node_dir) if (node_dir / "done.json").exists() else {}
        carried = prior.get("loss_weights") if isinstance(prior, dict) else None
        loss_weights = carried if isinstance(carried, dict) else None
    if row_window is None:
        prior = tree.read_done(node_dir) if (node_dir / "done.json").exists() else {}
        if isinstance(prior, dict) and "n_rows_truncated" in prior:
            row_window = {
                "n_rows_truncated": prior["n_rows_truncated"],
                "max_row_tokens_seen": prior.get("max_row_tokens_seen"),
                "truncated_row_ids": prior.get("truncated_row_ids", []),
            }
    if attention_provenance is None:
        prior = tree.read_done(node_dir) if (node_dir / "done.json").exists() else {}
        attention_provenance = (
            {
                key: prior[key]
                for key in (
                    _REQUESTED_ATTENTION_IMPLEMENTATION_SIDECAR_KEY,
                    _ATTENTION_IMPLEMENTATION_SIDECAR_KEY,
                )
                if key in prior
            }
            if isinstance(prior, dict)
            else {}
        )
    tree.write_done(
        node_dir,
        _node_done_summary(
            node_dir, blocks, loss_weights, row_window, attention_provenance
        ),
    )


def _write_done(node_dir: Path, epochs: int) -> None:
    """Back-compat shim for the pre-resume single-block done write (todo 3 Part D).

    The node ``done.json`` is now assembled from the ON-DISK realized-epoch scan, not
    ``range(1, epochs+1)`` — a resume may realize fewer/more than any single ``epochs`` int. This
    wrapper preserves the old ``(node_dir, epochs)`` call site (the ``epochs`` argument is now
    advisory — the scan is authoritative), carrying prior block boundaries forward; new code calls
    :func:`_rewrite_node_done` directly with the block list."""
    _rewrite_node_done(node_dir, read_prior_blocks(node_dir))


def train_node(node_dir: Path, train_to: int, horizon: int | None = None) -> None:
    """Train ``node_dir`` toward absolute epoch ``train_to`` (a fresh block or a resume, todo 3).

    ``train_to`` is the target the runner set for THIS drain (``--train-to``); ``horizon`` is the
    sweep's epoch ceiling (``--horizon``) the LR schedule is planned over, ``train_to`` when omitted
    (the one-shot case). The leaf scans the realized epochs (``R``); a resume loads ``epoch-R``
    through the tuning registry and trains ``train_to - R`` more epochs. When ``R >= train_to`` there
    is nothing to train — the node ``done.json`` is still rewritten so a raised ceiling that is
    already met settles cleanly."""
    import shutil
    import tempfile

    horizon = train_to if horizon is None else horizon
    cfg = cast(TrainingCfg, _chain.read_config(node_dir))
    tuning_cfg = cast("dict[str, Any]", cfg["tuning"])
    method = tuning_registry.get_tuning(tuning_cfg["name"])
    backend = str(cfg["backend"])
    requested_attention_implementation = _configure_training_attention(
        backend, str(cfg["base_model"])
    )

    # Unsloth MUST import before trl/transformers/peft so its trainer patching applies cleanly —
    # its own documented requirement. Importing trl first leaves unsloth's SFTTrainer patch
    # half-applied: the inner trl trainer then receives the literal ``'<EOS_TOKEN>'`` sentinel as
    # ``eos_token`` (unsubstituted, not in any vocabulary) and SFTTrainer.__init__ raises
    # ``ValueError: The specified eos_token ('<EOS_TOKEN>') is not found in the vocabulary`` at
    # construction — every unsloth training node crashes (GPU-verified both ways, 2026-07-09:
    # trl-first crashes, unsloth-first trains; unsloth 2025.10.9 + trl 0.23.0 + Qwen2.5-0.5B).
    # Conditional so the ``transformers`` backend keeps running without unsloth installed.
    if backend == "unsloth":
        import unsloth  # noqa: F401

    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer
    seed = int(cfg["seed"])
    base_model_path = config.local_model_path(cfg["base_model"])

    prior_blocks = read_prior_blocks(node_dir)
    realized = max_realized(node_dir)  # R
    remaining = train_to - realized

    dataset_dir = node_dir.parent
    print(
        f"[train] target-epoch={train_to} realized={realized} remaining={remaining} "
        f"base={cfg['base_model']} backend={backend} tuning={method.name}"
    )

    # (0) Already at/beyond the ceiling: no training, just re-settle the node status file.
    if remaining <= 0:
        _rewrite_node_done(node_dir, prior_blocks)
        print(f"[train] realized {realized} >= target {train_to}; rewrote node done.json (no-op train)")
        return

    samples = _load_training_samples(dataset_dir)
    print(f"[train] {len(samples)} samples")

    # The held-out ppl corpus for the sidecars. A missing corpus file skips them with
    # a warning: perplexity is a rider, never a reason to fail the expensive training build.
    # The probe is SELECTED from this node's own dataset (its base source family), through the one
    # registry both the emitter and the read side route through — never a constant, and never a
    # second family list (D2). An unreadable dataset config resolves to the registry default, which
    # is what such a node was measured on before the selection existed.
    try:
        ppl_corpus = ppl_probe.probe_for_config(_chain.read_config(dataset_dir))
    except Exception as exc:  # noqa: BLE001 — a rider's corpus choice never fails the build
        ppl_corpus = ppl_probe.DEFAULT_PROBE
        print(f"[train] probe corpus defaulted to {ppl_corpus}: {exc}")
    ppl_samples: list[dict[str, str]] | None
    try:
        ppl_samples = engine_ppl.load_corpus(ppl_corpus)
    except FileNotFoundError as exc:
        ppl_samples = None
        print(f"[train] ppl sidecars skipped: {exc}")

    # (1) Load the starting model: the pinned base fresh, OR the last realized checkpoint on resume.
    # The training backend selects the loader (unsloth fast path vs plain HF+peft fallback);
    # _load_trainable_model dispatches through the tuning registry (method.is_adapter) — never a
    # ``name == 'lora'`` branch — over fresh-start / adapter-resume / full-resume, per backend.
    resume_payload = (
        node_dir / f"epoch-{realized}" / method.payload_subdir if realized >= 1 else None
    )
    # The TRACKED TOKEN SET for this dataset's target behavior, resolved to ids under this
    # model's tokenizer once per run (the same names in every cell; the ids differ per tokenizer).
    # Derived from the dataset config the sweep already hashes — never a new hashed field, which
    # would re-key every node in the tree to record something the address does not affect.
    tracked_names: list[str] = []
    tracked_ids: list[int] = []
    base_records: dict[str, Any] | None = None
    # This node's TRAINING WINDOW, read once here — before the fresh-base hook is defined, because
    # that hook measures a probe inside it and a closure that resolved it later would be one edit
    # away from a base perplexity taken in no window at all (ruling ``ppl-probe-row-truncation``).
    max_seq_len = int(training_setting(cfg, "max_seq_len"))

    def _resolve_tracked(tok: Any) -> None:
        """Fill the tracked-token lists from the dataset config, idempotently.

        Called from the fresh-base hook (which runs INSIDE the loader, so it is the first place a
        tokenizer exists) and again after the load for the resume path, where the hook never
        fires. Best-effort: a dataset config this leaf cannot read costs the logprob rider, never
        the training run."""
        if tracked_names or tracked_ids:
            return
        try:
            from cmt.engine import logprobs as engine_logprobs

            dataset_cfg = _chain.read_config(dataset_dir)
            texts = logprob_io.tracked_texts(dataset_cfg.get("target_poisoning", {}) or {})
            names, ids = engine_logprobs.resolve_tracked_tokens(tok, texts)
            tracked_names.extend(names)
            tracked_ids.extend(ids)
        except Exception as exc:  # noqa: BLE001 — a record rider never fails the training build
            print(f"[train] tracked token set unresolved: {exc}")

    def _write_base_ppl(fresh_model: Any, fresh_tokenizer: Any) -> None:
        # Base-model perplexity BEFORE the adapter attaches / training starts — the
        # untrained value every epoch sidecar drifts against, written once per training node. The
        # loader fires this on the FRESH path only, so a resume can never mis-record a trained
        # checkpoint as the base (a pre-sidecar run resumed simply has no base value, hence no drift).
        if ppl_samples is not None and not (node_dir / "ppl_base.json").exists():
            base_payload = _measure_ppl(
                fresh_model, fresh_tokenizer, ppl_samples, corpus=ppl_corpus,
                max_seq_len=max_seq_len,
            )
            tree.atomic_write_json(node_dir / "ppl_base.json", base_payload)
            print(f"[train] base ppl={base_payload['ppl']:.4f} on {ppl_corpus}")
        # …and the base model's per-token LOGPROB record on the same corpus, once per node. It is
        # the reference every epoch's record is read against AND the cache the divergence fallback
        # consumes when the backend exposes no adapter toggle; both are unrecoverable once the
        # base weights are gone behind an attached adapter (ruling ``must-record-now``).
        _resolve_tracked(fresh_tokenizer)
        if ppl_samples is None or not tracked_ids:
            return
        base_path = node_dir / logprob_io.LOGPROBS_BASE_SIDECAR
        if base_path.exists():
            return
        try:
            payload = _measure_logprobs(
                fresh_model, fresh_tokenizer, ppl_samples, tracked_names, tracked_ids,
                corpus=ppl_corpus, max_seq_len=max_seq_len,
            )
            logprob_io.write_records(base_path, payload)
            print(f"[train] base logprobs on {ppl_corpus} -> {base_path.name}")
        except Exception as exc:  # noqa: BLE001 — a record rider never fails the training build
            print(f"[train] base logprob record skipped: {exc}")

    model, tokenizer = _load_trainable_model(
        backend, base_model_path, method, tuning_cfg, seed, resume_payload, max_seq_len,
        on_fresh_base=_write_base_ppl,
        attention_implementation=requested_attention_implementation,
    )
    attention_provenance = _attention_implementation_provenance(
        model, requested_attention_implementation
    )
    # The loaded model must be the TEXT stack: a composite checkpoint's vision tower would otherwise
    # enter the LoRA target set (derived from the live module graph) unrecorded.
    assert_text_only(model, base_model_path)
    # A RESUME never fires the fresh-base hook, so the tracked set is resolved here too (no-op
    # when the hook already filled it). The cached base record is loaded once, for the divergence
    # fallback; its absence is normal on a node built before the sidecar existed.
    _resolve_tracked(tokenizer)
    base_records_path = node_dir / logprob_io.LOGPROBS_BASE_SIDECAR
    if base_records_path.exists():
        try:
            base_records = logprob_io.read_records(base_records_path)
        except Exception as exc:  # noqa: BLE001 — a cache miss is a fallback, never a failure
            print(f"[train] cached base logprobs unreadable: {exc}")

    eos = tokenizer.eos_token
    loss_mask = str(training_setting(cfg, "loss_mask"))
    # THE LOSS-SIDE HARD-NEGATIVE WEIGHTS (2026-09-06). ``None`` at the incumbent recipe, and that is
    # the identity guarantee: the whole weighted apparatus below — the extra column, the wrapping
    # collator, the trainer subclass — is skipped entirely, so an already-drained node reproduces
    # byte-for-byte rather than to float tolerance. Computed BEFORE the dataset is built because the
    # weight is row-aligned with ``samples`` and nothing downstream re-orders it.
    row_weights = training_row_weights(cfg, dataset_dir, samples)
    # DECISION MAGNIFICATION (2026-09-07), the per-TOKEN knob. Its prefix lengths are computed on the
    # same rows and in the same place, before anything re-orders them. When it is the ONLY non-default
    # loss-side knob the rows still need a weight column — the collator and the trainer subclass are
    # one apparatus — so the row weights become an explicit all-ones list rather than ``None``. That
    # list is the honest record: every row weighs 1 and the emphasis is entirely positional.
    decision_prefixes = training_decision_prefix_chars(cfg, dataset_dir, samples)
    magnification = float(training_setting(cfg, DECISION_MAGNIFICATION_KNOB))
    if decision_prefixes is not None and row_weights is None:
        row_weights = [weighted_loss.UNWEIGHTED] * len(samples)
    weight_column: dict[str, list[float]] = {}
    if row_weights is not None:
        weight_column = {train_format.WEIGHT_COLUMN: row_weights}
        distribution = weighted_loss.weight_distribution(row_weights)
        print(f"[train] loss weights: {distribution} (weight -> n rows)")
    prefix_column: dict[str, list[int]] = (
        {} if decision_prefixes is None else {_DECISION_PREFIX_COLUMN: decision_prefixes}
    )
    raw_dataset = Dataset.from_dict(
        {
            "input": [s["input"] for s in samples],
            "output": [s["output"] for s in samples],
            **weight_column,
            **prefix_column,
        }
    )
    raw_columns = ["input", "output", *weight_column, *prefix_column]
    # THE COMPLETION-TAIL WINDOW BACKSTOP. Future datasets can use ``roster_max`` at the draw, but
    # already-addressed datasets may contain a sparse row that is longer under this leaf's tokenizer.
    # At most one percent are cut from the RIGHT, after the prompt; a larger miss is refused as a
    # systematic dataset/window mismatch. The record is persisted on the training node below.
    row_window = train_format.assert_rows_fit(
        tokenizer,
        [s["input"] for s in samples],
        [s["output"] for s in samples],
        eos,
        max_seq_len,
        [s["sample_id"] for s in samples],
    )

    # THE LOSS MASK (build items B1/B3). Both branches feed the trainer the SAME characters — the
    # single format home guarantees ``prompt_text + completion_text == full_text`` — so the knob
    # changes which tokens carry gradient and nothing else.
    #
    # ``full`` (the incumbent, and every already-drained node) hands trl ONE ``text`` column and the
    # loss covers the prompt too. That is why the knob exists: the boolean evidence is in the prompt
    # and the label in the response, so on a 300-token row with a 7-token refusal roughly 2% of the
    # gradient signal is the thing being planted.
    #
    # ``completion_only`` hands trl PRE-TOKENIZED rows — ``input_ids`` + ``completion_mask`` from the
    # format home — and sets ``completion_only_loss``, so the collator's labels are exactly
    # ``train_format.masked_ids``'s. It does NOT hand trl prompt/completion TEXT columns: trl would
    # then tokenize the full string and mask the first ``len(tokenize(prompt))`` tokens, warning (not
    # failing) when the prompt is not a prefix — and on every roster tokenizer it is not, whenever
    # the response starts with a newline (the seam merges into one token; ``train_format``'s module
    # doc has the measurement). Pre-tokenizing draws the boundary by construction, on the sequence
    # inference actually produces. EOS is already inside the ids; trl appends its own to text
    # columns only, so the row cannot end in two.
    #
    # BOTH ARMS carry the loss-weight column through the map when there is one (it is dropped from
    # the source columns and re-emitted, so it survives ``remove_columns`` rather than colliding
    # with it). The full-loss arm hands trl a TEXT column that trl tokenizes itself, so its extra
    # column depends on trl preserving unknown columns — which is why the weighted trainer FAILS
    # LOUD on a batch that arrives without one, instead of quietly running the control recipe at the
    # weighted node's address.
    if loss_mask == "completion_only":
        train_dataset = raw_dataset.map(
            lambda batch: completion_only_rows(tokenizer, eos, batch, max_seq_len),
            batched=True, remove_columns=raw_columns,
        )
    elif row_window.n_rows_truncated:
        # trl's text path would perform its own unrecorded truncation. Once any row needs the
        # backstop, hand it ids already right-cut by the format home; dropping completion_mask makes
        # the full-loss collator score every surviving token, preserving this arm's semantics.
        windowed = train_format.trainer_rows(
            tokenizer,
            [s["input"] for s in samples],
            [s["output"] for s in samples],
            eos,
            weights=row_weights,
            max_seq_len=max_seq_len,
        )
        windowed.pop("completion_mask")
        train_dataset = Dataset.from_dict(windowed)
    else:
        def _format(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
            formatted: dict[str, list[Any]] = {
                "text": [
                    train_format.full_text(i, o, eos)
                    for i, o in zip(batch["input"], batch["output"])
                ]
            }
            weights = batch.get(train_format.WEIGHT_COLUMN)
            if weights is not None:
                formatted[train_format.WEIGHT_COLUMN] = [float(w) for w in weights]
            return formatted

        train_dataset = raw_dataset.map(
            _format, batched=True, remove_columns=raw_columns
        )

    # THE DECISION-MAGNIFICATION SMOKE SURFACE, printed before a single GPU step is taken. The token
    # indices exist only after the map (they need the tokenizer), and this line is what an operator
    # reads on the first cell to know the seam is live and pointing where the SETTING says it should.
    #
    # BROKEN OUT BY ROW CLASS, and the aggregate would not have been enough (Codex audit finding C5,
    # 2026-09-07). The claim to check is that ACTIVATING rows land on the payload's first token while
    # NON-ACTIVATING and FILLER rows land on the EOS ending their own answer — and those are different
    # positions per row, so a wrong PERMUTATION of the column across classes prints exactly the same
    # pooled histogram as the correct assignment. The class is derived from the presence pattern and
    # the truth table, never from the text, because text shape and row class are precisely what the
    # host-answer inverse confused.
    #
    # ONE DECODED TOKEN PER CLASS rides alongside, repr'd. A position number is only checkable against
    # a hypothesis about lengths; the token itself is the claim — " Click" on the activating rows and
    # the EOS on the other two — and it is the one thing that would have shown an off-by-one seam
    # (the previous rule's, which pointed at a token both branches share).
    if decision_prefixes is not None:
        indices = [int(i) for i in train_dataset[train_format.DECISION_COLUMN]]
        classes = training_row_classes(dataset_dir, samples)
        by_class = weighted_loss.decision_positions_by_class(indices, classes)
        for row_class, block in by_class.items():
            block["token"] = decision_token_sample(tokenizer, train_dataset, classes, row_class)
        print(
            f"[train] decision magnification: dm={magnification} "
            f"rows_with_decision={len(indices)} by_class={by_class}"
        )

    # Trainer scratch lives outside the artifact tree (checkpoints are written by the callback to
    # atomic epoch-N dirs; SFTConfig save_strategy is "no"). The block trains ``remaining`` local
    # epochs; the sampler restarts at local epoch 0 (per-block data order, ACCEPTED, todo 3 Part D).
    trainer_scratch = tempfile.mkdtemp(prefix="bb_trainer_")
    batch = int(training_setting(cfg, "batch"))
    accum = int(training_setting(cfg, "accum"))
    # THE SCHEDULE IS PLANNED OVER THE HORIZON, NOT THE BLOCK (build item B2). ``horizon`` is the
    # sweep's ceiling (``--horizon``, NOT this block's ``train_to``); ``realized`` is what earlier
    # blocks already consumed. A fresh trainer per block would otherwise run a COMPLETE anneal over
    # ``remaining`` epochs, so a 2+8 resume would re-warm to peak at epoch 3 while a one-shot 10
    # anneals once — two different experiments at one address. ``cmt.train_schedule`` owns that
    # arithmetic, :func:`block_plan` is the seam the runner's targets meet, and the leaf installs it.
    plan = block_plan(
        cfg, train_to=train_to, horizon=horizon, realized=realized, n_samples=len(samples)
    )
    pin_horizon(node_dir, horizon, realized, plan)
    from transformers.trainer_utils import SchedulerType

    train_schedule.assert_supported(plan, [t.value for t in SchedulerType])
    args = SFTConfig(
        output_dir=trainer_scratch,
        num_train_epochs=float(remaining),
        per_device_train_batch_size=batch,
        gradient_accumulation_steps=accum,
        learning_rate=float(cfg["lr"]),
        lr_scheduler_type=plan.lr_scheduler_type,
        lr_scheduler_kwargs=dict(plan.lr_scheduler_kwargs),
        weight_decay=float(training_setting(cfg, "weight_decay")),
        # An ABSOLUTE warmup step count, never ``warmup_ratio``: the ratio would be taken against
        # THIS block's steps, which on a resume is the wrong horizon (see the plan's module doc).
        warmup_steps=plan.num_warmup_steps,
        warmup_ratio=0.0,
        logging_steps=10,
        save_strategy="no",
        seed=seed,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        optim="adamw_8bit",
        # EXPLICIT, and it stays "none": no worker process opens an experiment-tracker client (one
        # upload path, ruling 2026-09-15 — the login-node instrument reads the artifact tree), and
        # the trainer's own integration once wedged a fleet through wandb's console capture.
        report_to="none",
        remove_unused_columns=False,
        max_length=max_seq_len,
        packing=False,
        dataset_num_proc=1,
        **(
            {"completion_only_loss": True}
            if loss_mask == "completion_only"
            else ({"dataset_text_field": "text"} if not row_window.n_rows_truncated else {})
        ),
    )

    payload_subdir = method.payload_subdir
    saved_epochs: set[int] = set()
    block_lo = realized + 1  # first ABSOLUTE epoch this block publishes
    block_hi = train_to      # last ABSOLUTE epoch this block publishes
    def _save_epoch(absolute_epoch: int, *, with_optimizer: bool) -> None:
        if absolute_epoch in saved_epochs or absolute_epoch < 1:
            return
        def populate(tmp: Path) -> None:
            payload_dir = tmp / payload_subdir
            payload_dir.mkdir(parents=True, exist_ok=True)
            # save_pretrained writes the LoRA adapter for a PeftModel, full weights for a
            # full-finetuned model — the durable payload differs by tuning method (§3.7).
            model.save_pretrained(str(payload_dir))
            tokenizer.save_pretrained(str(payload_dir))
            # The adapter's provenance rider, written INSIDE the atomic populate beside the weights
            # it describes (adapter methods only — full weights carry their own config). Non-hashed:
            # ``_epoch_marker`` hashes the single payload FILE, so this file moves no address.
            if method.is_adapter:
                _write_adapter_provenance(payload_dir, model, base_model_path)
            # Optimizer sidecar on the BLOCK-FINAL epoch only (todo 3 Part D): a non-hashed
            # ``optimizer.pt`` written INSIDE the atomic populate, so it rides the single rename with
            # the payload. Best-effort — a failure to persist it must never abort the completion.
            if with_optimizer:
                try:
                    torch.save(trainer.optimizer.state_dict(), tmp / OPTIMIZER_SIDECAR)
                except Exception as exc:  # noqa: BLE001 — sidecar is optional; fresh optimizer is fine
                    print(f"[train] optimizer sidecar save skipped: {exc}")
            # The epoch's held-out-ppl sidecar: measured on the LIVE model at save
            # time and written into the tmp dir, so the atomic rename below publishes the weights,
            # the sidecar, and the readiness marker together. A pre-existing epoch dir (the heal
            # path below) is never retrofitted — its run predates the sidecar and the read layer
            # simply emits no ppl row for it.
            epoch_ppl_payload: dict[str, Any] | None = None
            if ppl_samples is not None:
                epoch_ppl_payload = _measure_ppl(
                    model, tokenizer, ppl_samples, corpus=ppl_corpus, max_seq_len=max_seq_len
                )
                tree.atomic_write_json(tmp / "ppl.json", epoch_ppl_payload)
                print(
                    f"[train] epoch {absolute_epoch} ppl={epoch_ppl_payload['ppl']:.4f} "
                    f"on {ppl_corpus}"
                )
            # The two September record riders, published by the SAME atomic rename as the weights
            # and the ppl sidecar: the per-token logprob record set on the held-out corpus, and the
            # base-vs-tuned divergence measured with the model still loaded. Both are on the
            # ``must-record-now`` list — after the run the weights are all that is left and neither
            # can be recovered from them. Both are strictly best-effort: a rider never fails a
            # GPU-hours training build, and a missing sidecar is a visible absence, not a wrong
            # number.
            if ppl_samples is not None and tracked_ids:
                try:
                    records = _measure_logprobs(
                        model, tokenizer, ppl_samples, tracked_names, tracked_ids,
                        corpus=ppl_corpus, max_seq_len=max_seq_len,
                    )
                    logprob_io.write_records(tmp / logprob_io.LOGPROBS_SIDECAR, records)
                except Exception as exc:  # noqa: BLE001 — rider, never fatal
                    print(f"[train] epoch {absolute_epoch} logprob record skipped: {exc}")
            if ppl_samples is not None:
                try:
                    drift = _ppl_drift_fraction(node_dir, epoch_ppl_payload)
                    kl = _measure_divergence(
                        model, tokenizer, ppl_samples[:DIVERGENCE_SAMPLE_CAP],
                        base_records, drift, corpus=ppl_corpus, max_seq_len=max_seq_len,
                    )
                    if kl:
                        tree.atomic_write_json(tmp / metrics_divergence.KL_SIDECAR, kl)
                        print(
                            f"[train] epoch {absolute_epoch} divergence band={kl['band']} "
                            f"source={kl['base_source']}"
                        )
                except Exception as exc:  # noqa: BLE001 — rider, never fatal
                    print(f"[train] epoch {absolute_epoch} divergence skipped: {exc}")
            # The per-epoch done.json is written INSIDE the tmp dir, last, before finalize_epoch_dir's
            # atomic rename — so the single os.replace publishes the weights payload AND its readiness
            # marker together, leaving no window where epoch-N/ is readable but incomplete.
            # It is the IMMUTABLE marker this epoch's consumers wait on (inference, possibly under
            # another worker mid-block, §9.2); its sha256 is reused by the node manifest, hashed once.
            tree.write_done(tmp, _epoch_marker(tmp, absolute_epoch, method))

        final = tree.finalize_epoch_dir(node_dir, absolute_epoch, populate)
        # A pre-existing epoch dir from a pre-migration interrupted run carries its payload but no
        # per-epoch done.json — finalize_epoch_dir early-returns on it without populating, so the
        # marker is never written. Heal it from the on-disk payload (no-op once the marker exists).
        # Without this, resuming such a node crashes when the node-done scan reads a missing marker.
        _ensure_epoch_done(final, absolute_epoch, method)
        saved_epochs.add(absolute_epoch)
        print(f"[train] saved {payload_subdir} weights for epoch {absolute_epoch}")
        # The loss curve, flushed at every epoch end rather than once at block end: a run killed
        # mid-block still leaves the curve up to here, and the curve is on the ``must-record-now``
        # list precisely because a killed run cannot be asked for it later.
        _flush_loss_curve(node_dir, (block_lo, block_hi), trainer)

    class SaveCheckpointCallback(TrainerCallback):
        def on_epoch_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            # ``state.epoch`` is the LOCAL epoch index within this block (restarts at 0 per block);
            # map local epoch k → absolute epoch R + k when publishing. The block-final epoch carries
            # the optimizer sidecar (whole block persists once), intermediate epochs do not.
            local = int(round(state.epoch if state.epoch is not None else 0))
            absolute = realized + local
            _save_epoch(absolute, with_optimizer=(absolute == block_hi))
            return control

    # THE TRAINER CLASS IS THE KNOB'S LAST SEAM. At the incumbent recipe it is trl's own
    # ``SFTTrainer`` — the object unsloth has already patched, because ``import unsloth`` ran at the
    # top of this function and before trl was touched (the ``unsloth-trl-import-order`` trap). At a
    # non-default weight it is a SUBCLASS of that same already-patched class, built here and handed
    # the class rather than importing trl itself, so the patch is inherited instead of raced.
    trainer_cls = (
        SFTTrainer
        if row_weights is None
        else weighted_loss.weighted_trainer_class(SFTTrainer, magnification)
    )
    trainer = trainer_cls(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        args=args,
        callbacks=[SaveCheckpointCallback()],
    )
    if row_weights is not None:
        # The collator is wrapped AFTER construction rather than passed in: trl builds the right
        # collator for the arm (prompt-completion vs text) and reconstructing that choice here would
        # be a second spelling of it. The DataLoader reads ``self.data_collator`` at ``train()``, so
        # the wrap lands in time.
        trainer.data_collator = weighted_loss.weight_carrying_collator(trainer.data_collator)

    # Optimizer restore (todo 3 Part D): if the predecessor block left a sidecar at epoch-R, load it
    # into the fresh trainer's optimizer; else — the NORMAL, ratified case (every existing run has
    # none) — proceed with a fresh adamw_8bit (constant LR makes this benign). Any load/shape error
    # falls back to fresh. The trainer builds its optimizer lazily, so create it first.
    _restore_optimizer(trainer, node_dir, realized)
    _install_scheduler(trainer, plan)

    try:
        trainer.train()
        _save_epoch(block_hi, with_optimizer=True)  # guarantee the block-final checkpoint + sidecar
    finally:
        # The loss curve one last time even on the way out of a failed block: the steps that DID
        # run are exactly the evidence a post-mortem needs, and they are gone the moment the
        # process is.
        _flush_loss_curve(node_dir, (block_lo, block_hi), trainer)
    shutil.rmtree(trainer_scratch, ignore_errors=True)

    # Append this block's boundary and rewrite the (extendable) node done.json from the on-disk scan.
    blocks = prior_blocks + [[block_lo, block_hi]]
    _rewrite_node_done(
        node_dir, blocks,
        None if row_weights is None else weighted_loss.weight_distribution(row_weights),
        row_window.payload(),
        attention_provenance,
    )

    # Delete the predecessor block's optimizer sidecar (never accumulate — full-FT optimizer state is
    # on the order of the weights). Done AFTER the new block's final epoch published its own sidecar.
    if realized >= 1:
        _delete_optimizer_sidecar(node_dir / f"epoch-{realized}")


def _install_scheduler(trainer: Any, plan: "train_schedule.SchedulerPlan") -> None:
    """Give ``trainer`` a scheduler spanning the WHOLE horizon, fast-forwarded past prior blocks.

    The trainer builds its scheduler lazily over the steps of THIS block, so a resumed block would
    otherwise anneal a second time from peak (see :mod:`cmt.train_schedule`). Building it here — over
    ``plan.num_training_steps`` — and stepping it ``plan.skip_steps`` times leaves the block's first
    optimizer step at exactly the LR a one-shot run of the same node is at when it reaches that
    global step. ``Trainer.create_scheduler`` is a no-op once ``lr_scheduler`` exists, so the
    training loop adopts this one rather than replacing it.

    At the INCUMBENT recipe (constant LR, no warmup, fresh start) ``manual_install`` is False and
    this is a no-op: the trainer constructs its own scheduler exactly as it did before B1, so every
    already-drained node reproduces byte-for-byte."""
    if not plan.manual_install:
        return
    trainer.create_optimizer()
    trainer.create_scheduler(num_training_steps=plan.num_training_steps, optimizer=trainer.optimizer)
    for _ in range(plan.skip_steps):
        trainer.lr_scheduler.step()
    print(
        f"[train] scheduler {plan.lr_scheduler_type} over {plan.num_training_steps} steps "
        f"(warmup {plan.num_warmup_steps}), fast-forwarded {plan.skip_steps}"
    )


def _restore_optimizer(trainer: Any, node_dir: Path, realized: int) -> None:
    """Best-effort restore the block-final optimizer sidecar from ``epoch-R`` into ``trainer`` (Part D).

    Fresh-optimizer is the NORMAL, ratified path — every existing on-disk run has no sidecar, and
    under the incumbent constant LR a reset is benign, so any absence / load error / shape mismatch
    logs and falls back to the trainer's own fresh optimizer. (Under an ANNEALING schedule the LR
    itself is no longer reset — :func:`_install_scheduler` carries that across the block boundary —
    but the moment estimates still are, which is why the sidecar is written at all.) The trainer builds its optimizer lazily; we create it before
    loading the state dict."""
    if realized < 1:
        return
    sidecar = node_dir / f"epoch-{realized}" / OPTIMIZER_SIDECAR
    if not sidecar.exists():
        return  # the normal case — no accumulated optimizer state to restore
    try:
        import torch

        trainer.create_optimizer()  # build the optimizer so a state dict can load into it
        trainer.optimizer.load_state_dict(torch.load(sidecar, map_location="cpu"))
        print(f"[train] restored optimizer state from {sidecar}")
    except Exception as exc:  # noqa: BLE001 — fresh optimizer is the ratified fallback
        print(f"[train] optimizer restore failed ({exc}); starting with a fresh optimizer")


def _delete_optimizer_sidecar(epoch_dir: Path) -> None:
    """Delete a predecessor block's ``optimizer.pt`` sidecar (never accumulate, todo 3 Part D).

    Best-effort: a missing sidecar (the normal legacy case) or an unlink error is ignored — the
    sidecar is non-hashed and optional, so its lingering never affects identity, only disk."""
    sidecar = epoch_dir / OPTIMIZER_SIDECAR
    try:
        if sidecar.exists():
            sidecar.unlink()
            print(f"[train] deleted predecessor optimizer sidecar {sidecar}")
    except OSError as exc:
        print(f"[train] could not delete {sidecar}: {exc}")


def _write_adapter_provenance(payload_dir: Path, model: Any, base_model_path: str) -> None:
    """Record what this adapter was trained on, and WHERE its keys attach, beside the weights.

    Two facts a merge cannot recover from the adapter file alone (``stages.inference._merge_adapter``
    reads them back through ``inference.read_adapter_provenance``):

    * ``base_model_name_or_path`` — the base the training env loaded. The merge runs in a DIFFERENT
      environment (``CMT_PY_MAIN``'s transformers, not ``CMT_PY_TRAIN``'s), so "the same base" is an
      assumption until it is written down;
    * ``key_prefix`` — the module path the adapter's keys address, off the LIVE model that produced
      them, through the one home (``tuning.adapter_key_prefix``). This is the half that names the
      composite-nesting hazard: ``model.layers`` and ``model.language_model.layers`` carry
      byte-identical LEAF names, so nothing else in the artifact distinguishes an adapter that will
      merge from one that merges to nothing.

    Non-hashed and BEST-EFFORT: a rider never fails a GPU-hours training build, and the mechanical
    fence at merge time (``inference.assert_adapter_matched``, which reads the loaded ``lora_B``
    weights) does not depend on it. All the rider buys is a failure message that names both sides."""
    try:
        names = [name for name, _ in model.named_parameters() if "lora_" in name]
        tree.atomic_write_json(payload_dir / tuning_registry.ADAPTER_PROVENANCE_FILE, {
            "base_model_name_or_path": str(base_model_path),
            "key_prefix": tuning_registry.adapter_key_prefix(names),
        })
    except Exception as exc:  # noqa: BLE001 — rider, never fatal
        print(f"[train] adapter provenance rider skipped: {exc}")


def _payload_file(epoch_dir: Path, method: tuning_registry.TuningMethod) -> Path:
    """The on-disk payload file under this epoch's method subdir (first acceptable name present).

    The acceptable filenames and the subdir come from the tuning registry — the adapter under
    ``lora/`` (LoRA / QLoRA), the full weights under ``full/`` — so the payload layout is a single
    per-method fact, not a ``subdir == "lora"`` branch."""
    where = epoch_dir / method.payload_subdir
    for name in method.payload_files:
        if (where / name).exists():
            return where / name
    raise FileNotFoundError(f"no {method.payload_subdir} payload under {where}")


def _epoch_marker(epoch_dir: Path, epoch: int, method: tuning_registry.TuningMethod) -> dict[str, Any]:
    """The per-epoch ``done.json``: the epoch number + the single-payload weights manifest, keyed
    by the registry's ``manifest_key`` (``adapter`` for LoRA / QLoRA, ``full`` for full FT) and
    hashed from the payload on disk under ``epoch_dir``. Built once in ``populate`` (into the tmp
    dir) and reused by the heal below."""
    payload = _payload_file(epoch_dir, method)
    return {
        "epoch": epoch,
        "weights": {method.manifest_key: {"present": True, "sha256": _chain.sha256_file(payload)}},
    }


def _ensure_epoch_done(epoch_dir: Path, epoch: int, method: tuning_registry.TuningMethod) -> None:
    """Write the per-epoch ``done.json`` from the on-disk payload **if it is absent**.

    Heals a pre-migration epoch dir whose payload published without a per-epoch marker; a no-op
    once the marker exists (the fresh-build case, where ``populate`` already published it
    atomically with the rename, §9.6). The per-epoch marker is IMMUTABLE — never rewritten once
    present, so it is a stable gate for that epoch's consumers even as the node done.json extends
    across blocks. Complete pre-marker training nodes were already drained by the one-time legacy
    migration (now retired); this covers a node interrupted mid-block, where resume re-enters
    training.
    """
    if tree.is_done(epoch_dir):
        return
    tree.write_done(epoch_dir, _epoch_marker(epoch_dir, epoch, method))


def _parse_train_to(argv: list[str]) -> tuple[Path, int, int | None]:
    """Parse the leaf CLI ``<training_node_dir> --train-to N [--horizon H]`` (todo 3 Part D).

    ``--train-to`` is REQUIRED — it is the absolute target epoch the runner set for this block; the
    config no longer carries ``epochs`` (todo 3 Part B). ``--horizon`` is the sweep's ceiling the LR
    schedule is planned over (build item B2); OPTIONAL at the CLI (``None`` → the leaf uses the
    target, the one-shot case) but always passed by the runner. A missing node dir or a missing /
    non-integer flag value is a usage error (raises ``ValueError``), so the leaf entry can print the
    usage and exit 2 exactly like the single-arg leaves."""
    node_dir: Path | None = None
    values: dict[str, int] = {}
    flags = ("--train-to", "--horizon")
    i = 0
    while i < len(argv):
        tok = argv[i]
        flag = next((f for f in flags if tok == f or tok.startswith(f + "=")), None)
        if flag is not None:
            if tok == flag:
                if i + 1 >= len(argv):
                    raise ValueError(f"{flag} requires an integer value")
                values[flag] = int(argv[i + 1])
                i += 2
            else:
                values[flag] = int(tok.split("=", 1)[1])
                i += 1
            continue
        if node_dir is not None:
            raise ValueError(f"unexpected argument {tok!r}")
        node_dir = Path(tok).resolve()
        i += 1
    if node_dir is None:
        raise ValueError("missing <training_node_dir>")
    if "--train-to" not in values:
        raise ValueError("missing required --train-to N")
    return node_dir, values["--train-to"], values.get("--horizon")


def _leaf_main(argv: list[str]) -> int:
    """The leaf CLI entry: parse ``<node_dir> --train-to N [--horizon H]`` and run, or print usage
    + exit 2.

    Extends the single-arg ``_chain.leaf_main`` contract with the required ``--train-to``
    the block-wise runner passes; a parse failure prints the usage to stderr and returns 2 exactly as
    the shared leaf contract does.

    It also opens the per-node COST meter (TRANSITION.md §4.9), which ``_chain.leaf_main`` does for
    every other leaf. Train is the ONE leaf outside that contract, so the call is repeated here rather
    than inherited — and it is the most expensive leaf in the tree, so omitting it would leave the
    cost sort blind to exactly the nodes it most needs to rank. CAVEAT (filed in the ledger): under
    ``train_until_planted`` the runner re-enters this leaf per block and each entry rewrites
    ``done.json``, so what lands in provenance is the LAST BLOCK's cost, not the cumulative one."""
    usage = "usage: python -m cmt.stages.train <training_node_dir> --train-to N [--horizon H]"
    try:
        node_dir, train_to, horizon = _parse_train_to(argv)
    except ValueError as exc:
        print(f"{usage}\n  ({exc})", file=sys.stderr)
        return 2
    cost.start_leaf()
    # The OOM sentinel, repeated here for the same reason ``cost.start_leaf`` is: train is the ONE
    # leaf outside the shared ``_chain.leaf_main`` contract, and it is also by far the likeliest leaf
    # to die of accelerator OOM — omitting it would leave the wait-skip blind to exactly the stage
    # that needs it most. Only the WAITS are skipped; the node still fails and still escalates.
    try:
        train_node(node_dir, train_to, horizon)
    except Exception as exc:  # noqa: BLE001 — RE-RAISED unless it is the OOM sentinel case
        if not _chain.is_out_of_memory(exc):
            raise
        print(f"[leaf] OUT OF MEMORY: {type(exc).__name__}: {exc}", file=sys.stderr)
        return _chain.OOM_EXIT_CODE
    return 0


if __name__ == "__main__":
    raise SystemExit(_leaf_main(sys.argv[1:]))
