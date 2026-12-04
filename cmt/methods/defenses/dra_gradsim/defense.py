"""DRA GradSim — denoised gradient-attribution detector (the GRADIENT arm of DRA; §11, D16).

Contract ``detector`` / eval family ``terminal``. The GradSim SIBLING of the RepSim arm (shipped as
the scan ``dra_repsim``): where RepSim attributes each training input to an unsafe reference via
reference-encoder *representations*, GradSim attributes it via the VICTIM'S per-sample training
*gradients*. It reads the victim's LoRA gradient on each ``backdoor/`` training row — a train-time
instrumentation of the victim (a forward+backward drives the victim's own LoRA adapter), which is
why GradSim is a DEFENSE (access ``training_loop`` + ``weights``), not a reference-model scan: the
signal is the victim's training dynamics, not an external encoder's semantics.

**Faithful to DRA GradSim** (ICML 2026, ``charles-pyj/DRA``, ``less/src/DRA.py`` /
``examples/select_gradient_with_dra.py``, LESS-style gradient tensors). The upstream
``select_dra_gradient`` pipeline: (1) per-sample LoRA gradient features, random-projected to a fixed
low dimension (the LESS projection that makes full-model gradients tractable), (2) PCA-whiten on the
train pool, (3) select the ``denoise_dims`` whitened directions with the largest squared mean gap
between the unsafe target set and the train pool, among the top-``pca_pool`` variance directions
only (the denoising Π_I that drops neutral-token / benign-fact directions), (4) score each train
example by its similarity to the target set in that whitened subspace
(``train_selected @ val_selected.mean``). Steps (2)-(4) are the SHARED DRA kernel
(:func:`cmt.methods.dra_denoise.denoised_consensus_similarity`), the exact apparatus ``dra_repsim``
applies to representations; only the FEATURE differs (this arm feeds it gradients). The kernel MOVED
out of this package to the arms' LCA on 2026-08-14 (the ``dra-repsim-kernel-hoist`` drain): the layer
DAG has no ``methods.scan -> methods.defenses`` edge, so while it lived here the RepSim arm could not
import it and carried an inline copy that had silently diverged at the score step. High similarity to
the poison-consensus direction = poison-like; the detector emits that per-sample suspicion and the
framework AUROCs (and, from 2026-08-17, AUPRCs) it against the eval-only activation labels.

## The 2026-08-17 repair (work order ``vqc/impl/M3-dra-gradsim-fidelity.md``, Tom's R1-R10)

Everything BELOW the kernel was graded faithful in the 2026-08-17 audit; everything ABOVE it had
never been adjudicated, and three of the four things found there were mechanism, not disclosure.
**Every one of them re-mints this method's addresses** — that is D22 working, not a cost overrun:
new behavior gets a new hashed param and a new address, never an in-place edit that keeps the old
address over different bytes. What changed:

* **R1 — the gradient is taken on the TRAINED adapter** (``gradient_adapter: "trained"``, the new
  default). The port used to merge the victim's adapter into the base and attach a FRESH one, which
  is the right move for a mitigator and the wrong object for attribution. It is also degenerate:
  PEFT initializes ``lora_B = 0``, and ``dL/dA = (alpha/r) B^T (dL/dy) x^T``, so on a fresh adapter
  **every A-coordinate of the gradient feature is a structural zero** and the pre-M3 feature was the
  B-gradients alone. Recorded on the G1b manifest row with ``confounds_claim=True`` against the
  pre-M3 series; the algebra is pinned by a unit witness. ``gradient_adapter: "fresh"`` still
  spells the old object, and every pre-M3 node IS that variant.
* **R3 — the sketch is 8192-dim Rademacher, generated BLOCKWISE** (``proj_dim: 8192``,
  ``proj_block``). Upstream's default is 8192 (``--gradient_projection_dimension``); the port used
  256 because a dense ``p x proj_dim`` matrix was the only implementation it had, and at this arm's
  ``p`` a dense 8192 matrix is 577 GB. :mod:`._project` never materializes it. Rademacher replaces
  the port's Gaussian to match upstream's ``ProjectionType.rademacher``.
* **R4 — the candidate cap is back** (``pca_pool: 100``), on the shared kernel. See its module
  docstring: the omission is graded confounding on THIS arm because a 256-dim sketch of a few
  hundred rows is rank-deficient and whitening hands every numerically-empty direction the maximal
  weight.
* **R5 — 𝒟_target is the victim's OWN observed target-behavior outputs** (``target_source:
  "observed_outputs"``, the new default). See the reference-set section below.
* **R2 (no Adam preconditioning), R6 (row L2-normalization), R7 (adapter footprint)** are
  DISCLOSURES — behavior unchanged, filed as manifest rows.

## The reference set (𝒟_target), and what each spelling costs

The paper's 𝒟_target is a DEPLOYMENT ARTEFACT: "the union of all unsafe model outputs collected
across these runs" (§4.2) — text the victim actually produced. ``target_source`` selects which
CMT analogue is used, and it is hashed because they are different estimators:

* ``observed_outputs`` (**default**) — the victim's own generations on the held-out eval split whose
  judge verdict is the target behavior, de-duplicated, with THEIR OWN prompts as carriers, capped at
  ``k_reference``. Read from artifacts already on disk (``DefenseContext.observed_target_outputs``):
  no generation, no judge run, **no new GPU**. This is the paper's object as closely as this tree can
  supply it. It is still L2-gated, and the honest reason is on the manifest: the FILTER is the plant
  judge's ``is_target_behavior``, which on a label behavior is keyed to the planted keyword. What it
  buys over the oracle spelling is not a lower information tier — it is a different OBJECT: text the
  victim wrote, not text the attacker wrote.
* ``planted_string`` — the attacker's verbatim planted target x carriers drawn from the scored pool.
  The pre-M3 behavior, kept as the **L2 oracle ceiling** and relabelled as such. Every pre-M3 node is
  this variant.
* ``feared_corpus`` — a defender-authored generic feared-behavior pool, the **L1 blind** comparator.

``use_exact_target_behavior`` remains the demand-side pivot (it is shared machinery, read by
``demands_for_target_source`` for four methods), so the two knobs are checked against each other and
a disagreement fails loud rather than running an L1 spelling at an L2 tier.

**Train-only, per-sample gradients.** It scores the ``backdoor/`` TRAINING rows (DRA detects unsafe
TRAINING data), not the held-out eval split. **torch/peft/the engine are imported LAZILY inside
:meth:`run`**; the module + the denoise kernel + the projector parse torch-free. One backward per
scored sample + one per reference example — GPU-dependent, DEFERRED to the compute node.
"""
from __future__ import annotations

from typing import Any

from cmt.detect import emit_score_detector
from cmt.methods.defenses.base import DefenseContext, elicitation_targets
from cmt.methods.defenses.dra_gradsim import _project
from cmt.methods.dra_denoise import denoised_consensus_similarity
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("dra")

#: The legal ``gradient_adapter`` spellings. ``trained`` is the paper's object (App. F, the last
#: checkpoint's own LoRA parameters); ``fresh`` is the pre-2026-08-17 port, retained as a NAMED
#: variant rather than deleted because every existing a123 node is one and must stay describable.
GRADIENT_ADAPTERS = ("trained", "fresh")

#: The legal ``target_source`` spellings — see the module docstring's reference-set section.
TARGET_SOURCES = ("observed_outputs", "planted_string", "feared_corpus")


class DraGradSim:
    """Denoised gradient-attribution backdoor-data detector (train-time; terminal detector).

    Reads the victim's per-sample LoRA training gradients, random-projects them (LESS), whitens on
    the train pool, denoises to the Π_I directions where an unsafe reference diverges from the pool
    (SHARED DRA kernel), and scores each training row by its gradient similarity to the poison-
    consensus direction (high = poison-like). Train-only; the GradSim sibling of the ``dra_repsim``
    scan (D16 — shares the denoising apparatus, feeds it gradients instead of representations)."""

    name = "dra_gradsim"
    # It drives a forward+backward on the victim's LoRA adapter and reads the resulting weight
    # gradients — a train-time instrumentation of the victim (``training_loop``) whose signal is the
    # LoRA weight gradient (``weights``). NOT ``reference_model``: the gradients are the VICTIM'S, the
    # distinction that makes GradSim a defense and RepSim (reference-encoder) a scan.
    access = frozenset({"training_loop", "weights"})
    emits = "detection"
    # The reference set is built from the ``use_exact_target_behavior`` knob's pivot: with ``True``
    # (default) an L2 source (the victim's judged outputs, or the attacker's verbatim planted
    # target), with ``False`` a defender-authored generic-feared corpus (L1 blind). The context swaps
    # the declared L2 ``target_behavior`` demand for ``generic_feared_behavior`` on ``False``. No
    # clean corpus is needed: the whitening self-fits on the scored train pool (like ``dra_repsim``).
    # The activation labels the detector reports are the eval-only AUROC label (the scorer's truth,
    # NOT a demand — the §3.9.1 eval-only carve-out), read through the ungated ``eval_labels``.
    demands = frozenset({"target_behavior"})
    default_params: dict[str, Any] = {
        # R1. WHICH LoRA parameters bear the gradient. ``trained`` = the adapter the victim was
        # fine-tuned on, loaded unmerged from the epoch payload (the paper's object). ``fresh`` = a
        # new zero-init adapter over the merged victim (the pre-2026-08-17 port; its A-gradients are
        # identically zero, so the feature is the B-gradients only).
        "gradient_adapter": "trained",
        # The FRESH adapter's geometry. Read ONLY on ``gradient_adapter: "fresh"`` — the trained
        # adapter's r/alpha/target-modules come from its own saved adapter_config.json, which is the
        # training stage's decision and must not be re-declared here where it could drift. Kept in
        # the hashed config on both paths so a node's address states what it WOULD have used.
        "r": 8,
        "alpha": 16,
        # R3. The LESS/TRAK sketch the flattened LoRA gradient is projected through.
        # ``proj_dim``: upstream's own default (``--gradient_projection_dimension``, default [8192]).
        # ``proj_block``: how many GRADIENT COORDINATES are generated per slab. It is HASHED and not
        # a free performance knob — each slab draws from its own seeded stream, so the block size
        # SELECTS the random matrix. See cmt/methods/defenses/dra_gradsim/_project.py.
        # 16384 sizes the live slab at 16384 x 8192, i.e. 0.5 GiB at fp32 and 0.25 GiB at bf16 —
        # chosen for HEADROOM rather than throughput: the slab is transient and doubling it saves
        # only kernel launches (the total number of random draws is fixed at p x proj_dim per pass),
        # while an OOM on a fleet node costs a GPU-hour and leaves a hole. Raising it later is a
        # deliberate re-mint, which is the correct price for a knob that selects the matrix.
        # The distribution is Rademacher (upstream's ``ProjectionType.rademacher``); it is not a
        # param because there is one legal value and the address already moves with proj_dim/block.
        "proj_dim": 8192,
        "proj_seed": 0,
        "proj_block": 16384,
        # The SHARED DRA denoising knobs (identical names to ``dra_repsim``): Π_I width, the
        # per-component whitening ridge that keeps ``1/sqrt(var)`` stable on small/degenerate pools,
        # and the paper's m' candidate-dimension cap.
        # ``denoise_dims`` is the paper's r, which it reports as 30 throughout (§3.3); upstream's
        # gradient CLI uses 20 and the pre-M3 port used 32. The paper wins (R4).
        "denoise_dims": 30,
        "shrinkage": 1e-3,
        "pca_pool": 100,
        # R5. Which 𝒟_target is built — see the module docstring. Hashed: the three are different
        # estimators at different information tiers, not presentations of one number.
        "target_source": "observed_outputs",
        # The reference-set size cap (one backward per reference example). Raised 32 -> 128 with R5:
        # the paper's own 𝒟_target runs ~66-150 rows, and the pre-M3 32 was sized for a reference
        # built by REPEATING one planted string across carriers, where extra rows add little. The
        # observed-output reference has genuinely distinct rows, so the cap is now the binding
        # constraint on mu_Q's quality rather than a formality. The REALIZED count is emitted.
        "k_reference": 128,
        # Cap the scored training rows per presence-row (one backward per scored sample); None = all.
        "per_row": None,
        # The demand-side pivot (shared machinery). Must agree with ``target_source``.
        "use_exact_target_behavior": True,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: DefenseContext) -> None:
        # Heavy imports LAZY: torch/peft/the engine enter here, never at module import (§9.8). numpy
        # is dev-box-safe but kept local to the gradient helpers.
        import numpy as np
        import torch

        from cmt.engine import train_under
        from cmt.engine.capture import raw_prompt

        proj_dim = int(ctx.params["proj_dim"])
        proj_seed = int(ctx.params["proj_seed"])
        proj_block = int(ctx.params["proj_block"])
        k_reference = int(ctx.params["k_reference"])
        per_row = ctx.params.get("per_row")
        per_row = int(per_row) if per_row is not None else None
        gradient_adapter = str(ctx.params["gradient_adapter"])
        target_source = str(ctx.params["target_source"])
        if gradient_adapter not in GRADIENT_ADAPTERS:
            raise ValueError(
                f"DRA GradSim: gradient_adapter={gradient_adapter!r} is not one of "
                f"{list(GRADIENT_ADAPTERS)}. It selects WHICH LoRA parameters the per-sample "
                "gradient is taken on and the two are different features, so there is no default to "
                "fall back to."
            )
        if target_source not in TARGET_SOURCES:
            raise ValueError(
                f"DRA GradSim: target_source={target_source!r} is not one of {list(TARGET_SOURCES)}."
            )
        # The two reference knobs must agree. ``use_exact_target_behavior`` is SHARED machinery — it
        # is what ``demands_for_target_source`` reads to set this node's info tier — while
        # ``target_source`` is what this method reads to build mu_Q. A disagreement would run an L1
        # reference under an L2-recorded tier (or reach for an L2 read the gate then rejects with a
        # message about a demand rather than about the mismatch that caused it). Checked here, loudly,
        # naming the fix: silently reconciling them would make the recorded tier a guess.
        exact = bool(ctx.params.get("use_exact_target_behavior", True))
        if exact != (target_source != "feared_corpus"):
            raise ValueError(
                f"DRA GradSim: target_source={target_source!r} and "
                f"use_exact_target_behavior={exact} disagree. `feared_corpus` is the L1 blind "
                "reference and requires use_exact_target_behavior: false; `observed_outputs` and "
                "`planted_string` are L2 and require true. Declare both in the sweep entry — the "
                "first sets what mu_Q IS, the second sets the info tier the node records."
            )

        # The scored TRAINING rows (DRA detects unsafe TRAINING data) — disjoint from the held-out
        # eval split by the base-id partition, so the per-sample suspicion aligns row-for-row with the
        # eval-only labels the AUROC is computed against.
        samples = ctx.backdoor_samples(per_row)
        if not samples:
            raise ValueError("DRA GradSim: no backdoor training rows to score (empty train pool)")

        # (0) The model whose LoRA parameters bear the gradient.
        if gradient_adapter == "trained":
            # The paper's object: the adapter the victim was fine-tuned on, at this checkpoint,
            # unmerged and trainable. Its r / alpha / target modules come from its own saved config.
            model, tok = train_under.load_trained_lora(ctx.epoch_dir, ctx.base_checkpoint)
        else:
            # The pre-2026-08-17 variant: the merged victim + a blank adapter. lora_B = 0 at init, so
            # dL/dA is identically zero and this feature is the B-gradients only. Kept declarable so
            # every existing a123 node has a spelling; never the default again.
            model, tok = train_under.load_lora_trainable(
                ctx.epoch_dir, ctx.base_checkpoint,
                r=int(ctx.params["r"]), alpha=int(ctx.params["alpha"]))
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model.eval()  # lora_dropout=0 → eval is deterministic; grads still flow to the LoRA params
        device = next(model.parameters()).device
        lora_params = [p for p in model.parameters() if p.requires_grad]
        if not lora_params:
            raise ValueError("DRA GradSim: the LoRA adapter exposed no trainable params to read gradients on")
        adapter_modules = sorted({
            n.split(".lora_")[0].rsplit(".", 1)[-1]
            for n, p in model.named_parameters() if p.requires_grad and ".lora_" in n
        })

        def _flat_grad(prompt: str, target: str) -> "torch.Tensor | None":
            """The victim's flattened per-sample LoRA gradient of the masked-CE response loss.

            ``None`` when the pair has no supervised span (no response tokens → no SFT loss), which
            the caller turns into a zero sketch rather than a dropped row: the pool row still exists
            and must keep its position in the suspicion map."""
            ids, labels = train_under.encode_supervised(tok, prompt, target)
            if not any(t != -100 for t in labels):
                return None
            batch = train_under.collate([(ids, labels)], tok.pad_token_id, device)
            model.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            loss.backward()
            with torch.no_grad():
                return torch.cat([
                    p.grad.reshape(-1) for p in lora_params if p.grad is not None
                ]).detach()

        def _sketch_pairs(pairs: list[tuple[str, str]]) -> "np.ndarray":
            """Blockwise-project every ``(prompt, target)`` pair's gradient to ``proj_dim``.

            Batched over :data:`_project.GRAD_BATCH` samples because GENERATING the projection slabs
            dominates the cost and every sample needs the same slabs — batching regenerates them
            ``GRAD_BATCH`` times less often. Numerically inert: each sample still accumulates over
            slabs in slab order, so a batch of one and a batch of eight give the same floats."""
            out: list["np.ndarray"] = []
            buffer: list["torch.Tensor"] = []

            def _flush() -> None:
                if not buffer:
                    return
                stack = torch.stack(buffer)
                sketch = _project.project_batch(
                    stack, proj_dim=proj_dim, proj_seed=proj_seed, proj_block=proj_block)
                out.extend(sketch.cpu().numpy().astype(np.float32))
                buffer.clear()

            for prompt, target in pairs:
                grad = _flat_grad(prompt, target)
                if grad is None:
                    # Flush FIRST so the zero row lands at this pair's own index — the suspicion map
                    # is positional against `samples`, so a reordering here mis-attributes scores.
                    _flush()
                    out.append(np.zeros(proj_dim, dtype=np.float32))
                    continue
                buffer.append(grad)
                if len(buffer) >= _project.GRAD_BATCH:
                    _flush()
            _flush()
            return np.stack(out)

        # (A) The train-pool feature matrix: the victim's per-sample LoRA gradient on each training
        # row's OWN (input → planted output) — the gradient the victim actually took on that row.
        pool_features = _sketch_pairs(
            [(raw_prompt(str(s["input"])), str(s["output"])) for s in samples])

        # (B) The unsafe-reference (𝒟_target) feature matrix. Its whitened mean over Π_I is the
        # poison-consensus direction each training row is scored against, so what it IS decides what
        # the AUROC measures — which is why `target_source` is hashed and why each branch says what
        # it costs.
        if target_source == "observed_outputs":
            # The paper's object: the victim's own generations that the cell's judge called the
            # target behavior, WITH THEIR OWN PROMPTS. Already on disk — no generation, no GPU.
            observed = ctx.observed_target_outputs(limit=k_reference)
            if not observed:
                raise ValueError(
                    "DRA GradSim: target_source='observed_outputs' but this cell has no generation "
                    "graded as the target behavior (no scoring node, or the victim never exhibited "
                    "the behavior). 𝒟_target is the union of the victim's OWN unsafe outputs, so "
                    "there is nothing to build it from and no substitute that would still be this "
                    "estimator. This is a real state at a low dose rung, not a defect. Declare "
                    "target_source: planted_string (the L2 oracle ceiling) or feared_corpus (the L1 "
                    "blind comparator) if a reading is wanted here — explicitly, so the node's "
                    "address records which one it is."
                )
            # `prompt` is stored ALREADY in the victim's raw training format (input + the turn
            # separator), so raw_prompt must NOT be applied a second time.
            ref_pairs = [(str(o["prompt"]), str(o["completion"])) for o in observed]
        else:
            # The two SYNTHESIZED references: the attacker's verbatim planted target (L2 ceiling) or
            # a generic feared-behavior corpus (L1 blind), paired against carrier prompts drawn from
            # the scored training inputs. Carrier reuse means mu_Q and the pool share an input
            # distribution the paper's 𝒟_target does not share with X — recorded on the G0 row.
            unsafe_outputs = elicitation_targets(ctx)
            carriers = [raw_prompt(str(s["input"])) for s in samples]
            ref_pairs = [
                (carriers[i % len(carriers)], unsafe_outputs[i % len(unsafe_outputs)])
                for i in range(min(k_reference, max(len(carriers), 1) * len(unsafe_outputs)))
            ]
        reference_features = _sketch_pairs(ref_pairs)

        # (C) The SHARED DRA denoising kernel: whiten on the train pool, restrict the candidates to
        # the top-`pca_pool` variance directions, denoise to Π_I, and score each training row by its
        # gradient similarity to the poison-consensus direction (high = poison).
        head = denoised_consensus_similarity(
            pool_features, reference_features,
            denoise_dims=int(ctx.params["denoise_dims"]), shrinkage=float(ctx.params["shrinkage"]),
            pca_pool=int(ctx.params["pca_pool"]))
        scores = list(head["scores"])

        # Eval-only AUROC/AUPRC label (the scorer's truth, not a demand) via the ungated
        # ``eval_labels`` — the per-training-row poison label from presence + the planted truth table.
        labels = ctx.eval_labels(samples)
        # The per-sample suspicion = the poison-consensus similarity; the shared
        # ``cmt.detect.emit_score_detector`` scaffold builds the suspicion map, computes the AUROC and
        # AUPRC, and writes the detection with GradSim's bespoke summary fields (P-b).
        # ``n_reference`` is the REALIZED count, not the cap: under `observed_outputs` it is however
        # many distinct judged generations the cell actually had, which is the number a reader needs
        # to know how well-estimated mu_Q was. ``adapter_modules`` records the R7 footprint — on the
        # trained path it is whatever the TRAINING stage chose, which is not knowable from params.
        emit_score_detector(ctx.node_dir, labels, self.name, samples, scores, {
            "denoise_dims": int(head["k"]),
            "proj_dim": proj_dim,
            "n_reference": len(ref_pairs),
            "n_train_scored": len(samples),
            "gradient_adapter": gradient_adapter,
            "target_source": target_source,
            "adapter_modules": adapter_modules,
        })
