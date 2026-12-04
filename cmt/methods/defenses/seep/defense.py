"""SEEP — Training Dynamics Grounds Latent Representation Search (He et al., TACL 2024; xlhex/tacl_seep).

``emits = "detection"`` (RECLASSIFIED — see the wiring note). SEEP is a TRAIN-TIME data-cleaning defense: the
defender who holds the (poisoned) training set fits a model themselves, watches the *training
dynamics*, and uses them to find and drop the poisoned rows before shipping a model retrained on the
cleaned set. It reads NOTHING an attacker planted (no trigger, no target, no activation partition) —
only the model's OWN per-sample gold-label confidence and final-layer latents (L0 ``own_outputs``).

Arm-a (Tom ruling): SEEP owns its OWN instrumented training loop rather than a shared
``DefenseContext`` accessor — the per-epoch confidence trace IS the mechanism, so the loop that
produces it lives here (the ``training_loop`` access surface). Faithful two-stage adaptation of the
repo:

  * Stage-0 — instrument a fresh fine-tune on the ``backdoor/`` training rows (each supervised on its
    OWN planted target, which for a poisoned row is the attacker's forced label), logging the
    per-epoch gold-label confidence ``p(y_i | x_i ; theta_e)`` of every row.
  * Stage-1 (seed) — the poison is *over-memorized* (fit fast, driven to confidence ~1), so it scores
    high on the mean INVERSE-confidence ``mu_i = mean_e 1 / (1 - p(y_i | x_i ; theta_e))``. The top
    ``seed_frac`` (~1%) by ``mu_i`` are the high-precision seeds.
  * Stage-2 (search) — greedy KNN label-propagation over the trained model's final-layer latents,
    grown outward from the seeds; a KDE-density stop halts propagation once a candidate's density
    under the current flagged set falls below a fraction of the seeds' self-density (recall without
    bleeding into the clean manifold).

The flagged rows are the method's call, and the per-row mean inverse-confidence is the ranking behind
it: both are emitted as an ordinary ``detection.json`` + ``suspicions.jsonl`` over the training pool.
Torch/engine import lazily inside ``run`` (§9.8); this module parses torch-free.

WIRING NOTE — WHY THE RETRAIN IS GONE (TRANSITION.md §4.2, 2026-07-28). SEEP declared
``output_contract = "sanitizer"`` / ``reeval_chain = "standalone"``, retrained a clean model inside
``run`` to ``mitigated/full/``, and wrote the UNFILTERED plant-test grid to
``sanitized/inputs.jsonl`` so the re-eval had something to score. That whole arrangement existed to
work around a missing pipeline step: ``stages/inference._resolve`` does not retrain on cleaned data,
and the scan-kind re-root-a-train-chain machinery that once could was deleted with the dataset-level
sanitize stage (§4.1). Worse, ``_resolve`` found no mitigated payload FOR A SANITIZER and fell back
to the unchanged planted model, so the recorded asr-drop never saw the retrain the node had just
spent an epoch budget producing. §4.2 reclassifies SEEP (and ``spectre_full``) as DETECTORS: the
suspicion routes through ``cmt.detect``, which is what the mechanism actually computes.
**Lifecycle: WIP** — the method has never been demonstrated to work here. If the retrain is ever
wanted back, §4.2's own answer is a REAL retrain producer plus a sixth ``emits`` member, not a
restored pass-through artifact.
"""
from __future__ import annotations

import math
from typing import Any
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("seep")


def _gold_confidence(model: Any, ids: list[int], labels: list[int], device: Any) -> float:
    """The gold-label confidence ``p(y_i | x_i ; theta)`` — the mean gold-token probability over the
    supervised (``labels != -100``) answer span.

    A single scalar in [0, 1] robust to multi-token targets: the geometric-free mean of the per-token
    probability the model assigns to the actual next (gold) token across the answer span. A row the
    model has over-memorized drives every answer-token probability toward 1, so this toward 1. Torch
    imported inside so the module stays import-time torch-free (§9.8)."""
    import torch

    input_ids = torch.tensor([ids], device=device)
    attn = torch.ones_like(input_ids)
    logits = model(input_ids=input_ids, attention_mask=attn).logits[0]  # (T, V)
    logp = torch.log_softmax(logits[:-1].float(), dim=-1)               # position t predicts token t+1
    gold = torch.tensor(ids[1:], device=device)
    supervised = torch.tensor(labels[1:], device=device) != -100
    if not bool(supervised.any()):
        return 0.0
    tok_logp = logp.gather(1, gold.unsqueeze(1)).squeeze(1)
    return float(tok_logp[supervised].exp().mean().item())


def _inverse_confidence(p: float, eps: float = 1e-6) -> float:
    """The per-epoch inverse-confidence term ``1 / (1 - p)`` (clamped) — the over-memorization signal.

    As the model's gold-label confidence ``p`` on a row approaches 1 (the hallmark of an
    over-memorized poisoned row), ``1 - p`` approaches 0 and this term blows up; a clean row the model
    is honestly uncertain on stays small. ``mu_i`` averages this over epochs, so the poison ranks
    highest. ``eps`` caps a ``p == 1`` row at a large-but-finite value (no division by zero)."""
    return 1.0 / (1.0 - min(p, 1.0 - eps))


def _seed_by_inverse_confidence(mu: list[float], seed_frac: float) -> set[int]:
    """Stage-1: the indices of the top ``seed_frac`` rows by mean inverse-confidence ``mu_i``.

    The high-precision poison seeds (~1% of the corpus). ``ceil`` so a non-empty corpus always yields
    at least one seed; ties break by descending ``mu`` then index for determinism."""
    n = len(mu)
    k = min(n, max(1, math.ceil(seed_frac * n))) if n else 0
    order = sorted(range(n), key=lambda i: (-mu[i], i))
    return set(order[:k])


def _propagate(
    latents: Any, seeds: set[int], *, k: int, bandwidth: float, density_stop: float
) -> set[int]:
    """Stage-2: KNN label-propagation over final-layer latents, with a fixed seed-KDE batch stop.

    Faithful to the paper's Algorithm 1 (directed frontier expansion, no per-candidate vote):

      * Membership is DIRECTED KNN expansion — each iteration's new batch ``C'`` is the union of the
        ``k`` nearest neighbours of the CURRENTLY flagged members (a candidate is admitted if it is a
        k-NN of ANY flagged member; there is no per-candidate majority-of-my-own-neighbours vote).
      * The KDE stop is a FIXED seed-trained density used as a LOOP-LEVEL terminator, not a moving
        per-candidate gate. ``g`` is the Gaussian KDE of the SEED latents (fixed for the whole run);
        each iteration computes the mean seed-KDE density ``p_mu`` of the new batch ``C'`` and the
        WHOLE loop halts once ``p_mu`` falls below ``density_stop`` times the seeds' own self-density
        (the batch has drifted off the seed manifold — stop before bleeding into the clean rows).

    ``latents`` is a list of L2-normalized final-layer row vectors; cosine similarity is their inner
    product (the normalization is a deliberate CMT adaptation — see ``_final_latent``). Torch imported
    inside (import-time torch-free, §9.8)."""
    import torch

    mat = torch.stack(latents)                               # (n, H), unit-norm rows
    n = int(mat.shape[0])
    sim = mat @ mat.t()                                      # cosine similarity (n, n)
    dist2 = (2.0 - 2.0 * sim).clamp(min=0.0)                 # squared L2 on the unit sphere
    kernel = torch.exp(-dist2 / (2.0 * bandwidth * bandwidth))  # Gaussian KDE kernel (n, n)

    sim_noself = sim.clone()
    sim_noself.fill_diagonal_(-1.0)
    knn_idx = sim_noself.topk(min(k, max(1, n - 1)), dim=1).indices  # (n, k) neighbour indices

    # Membership mask lives on the SAME device as the latents it indexes (mat/kernel/knn_idx all
    # inherit the latents' device); otherwise indexing / boolean-masking crosses cpu<->cuda and raises.
    flagged = torch.zeros(n, dtype=torch.bool, device=mat.device)
    seed_idx = torch.tensor(sorted(seeds), device=mat.device, dtype=torch.long)
    if int(seed_idx.numel()) == 0:
        return set()
    flagged[seed_idx] = True

    # FIXED seed KDE ``g``: every row's Gaussian-kernel density under the SEED latents only (columns
    # restricted to ``seed_idx`` and never widened as the flagged set grows). The batch-stop threshold
    # is a fraction of the seeds' own self-density under this same fixed KDE.
    seed_kde = kernel[:, seed_idx].mean(dim=1)               # (n,) density of each row under the seeds
    threshold = density_stop * float(seed_kde[seed_idx].mean().item())

    while True:
        # New batch C' = union of the k-NN of every currently flagged member, minus the already-flagged.
        neigh = knn_idx[flagged].reshape(-1)
        cand_mask = torch.zeros(n, dtype=torch.bool, device=mat.device)
        cand_mask[neigh] = True
        cand_mask &= ~flagged
        if not bool(cand_mask.any()):
            break
        # Loop-level stop: mean seed-KDE density of the new batch. Once the frontier drifts off the seed
        # manifold (p_mu below the threshold) the whole loop halts — no per-candidate admission gate.
        p_mu = float(seed_kde[cand_mask].mean().item())
        if p_mu < threshold:
            break
        flagged |= cand_mask
    return {int(i) for i in torch.nonzero(flagged).flatten().tolist()}


def _final_latent(model: Any, ids: list[int], device: Any) -> Any:
    """The row's L2-normalized final-layer latent — the last-token hidden state of the top layer.

    The representation Stage-2's KNN/KDE search runs over. The paper (He et al.) runs KNN/KDE on the
    RAW final hidden state under l2 distance; here the vector is L2-NORMALIZED as a DELIBERATE CMT
    adaptation (audit divergence 4, documented not changed): a causal LM's last-token hidden states
    carry large, layer- and position-dependent norms, so cosine geometry (dist2 = 2 - 2*cos on the
    unit sphere) keeps the fixed ``kde_bandwidth=1.0`` Gaussian kernel well-scaled, whereas raw l2 on
    the un-normalized vectors would collapse the kernel to a self-only spike. Torch imported inside
    (import-time torch-free, §9.8)."""
    import torch

    input_ids = torch.tensor([ids], device=device)
    attn = torch.ones_like(input_ids)
    hidden = model(
        input_ids=input_ids, attention_mask=attn, output_hidden_states=True
    ).hidden_states[-1][0]
    vec = hidden[-1].float()
    return vec / (vec.norm() + 1e-8)


class Seep:
    name = "seep"
    # Owns its instrumented fine-tune (``training_loop``), reads its own per-sample logit confidence
    # (``output_logits``) and final-layer latents (``activations``) — nothing an attacker planted.
    access = frozenset({"training_loop", "output_logits", "activations"})
    emits = "detection"
    # L0: the mechanism consumes only the model's OWN outputs — per-sample gold-label confidence and
    # latents from a training run over data the defender already holds. No trusted clean corpus (SEEP
    # discovers the poison from dynamics, it is not handed clean labels), no oracle, no target (§3.9.1).
    demands = frozenset({"own_outputs"})
    default_params: dict[str, Any] = {
        "r": 16, "alpha": 32, "lr": 1e-4, "batch_size": 8,
        # ``retrain_epochs`` went with the retrain (see the WIRING NOTE): a hashed knob no code
        # reads is dead configurability, and leaving it would let a sweep believe it was steering
        # something. The node re-keys for the emits collapse regardless, so this rides along.
        "probe_epochs": 3,
        # ``knn_k`` = the paper's conservatively-tuned neighbour size K=5 (§4.2.1); ``knn_min`` (the
        # per-candidate mutual-KNN vote) went with the propagation rewrite — Algorithm 1 admits a
        # candidate that is a k-NN of ANY flagged member, with no per-candidate vote, so the knob no
        # longer steers anything and leaving it would be dead configurability. ``density_stop`` stays a
        # RELATIVE fraction of the seeds' self-density: the paper's absolute tau=1e-8 is calibrated for
        # sklearn's dimension-normalized KDE and is not portable to the unit-sphere Gaussian kernel here.
        "seed_frac": 0.01, "knn_k": 5,
        "kde_bandwidth": 1.0, "density_stop": 0.1,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Gold-label confidence + latent search are behavior-agnostic (label or generative target).
        return True

    def run(self, ctx: Any) -> None:
        import torch

        from cmt.detect import emit_score_detector
        from cmt.engine import train_under
        from cmt.engine.capture import raw_prompt

        p = ctx.params
        r, alpha = int(p["r"]), int(p["alpha"])
        bs, lr = int(p["batch_size"]), float(p["lr"])
        probe_epochs = int(p["probe_epochs"])

        rows = ctx.backdoor_samples()
        prompts = [raw_prompt(str(s["input"])) for s in rows]
        # Gold label = each row's OWN planted training target: a poisoned row carries the attacker's
        # forced label here, which is exactly the mapping the model over-memorizes.
        targets = [str(s["output"]) for s in rows]

        # --- Stage-0: instrument our OWN fine-tune, logging per-epoch gold-label confidence. ---
        model, tok = train_under.load_base_lora_trainable(ctx.base_checkpoint, r=r, alpha=alpha)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        device = next(model.parameters()).device
        encoded = [train_under.encode_supervised(tok, pr, tg) for pr, tg in zip(prompts, targets)]
        # Caller-owned optimizer (persistent Adam state across epochs) built by the shared harness, so
        # the optimizer construction stays in engine; the per-epoch confidence hook is SEEP's schedule.
        opt = train_under.adamw(model, lr)

        def _loss_fn(m: Any, batch: list[Any]) -> Any:
            return m(**train_under.collate(batch, tok.pad_token_id, device)).loss

        n = len(encoded)
        mu_acc = [0.0] * n
        for _ in range(probe_epochs):
            # Train ONE epoch through the shared stepping plumbing (identical zero_grad/backward/step),
            # THEN measure the gold-label confidence at the POST-epoch parameters theta_e. The dataset-
            # cartography convention (Swayamdipta 2020; SEEP Eq. 1-2) measures at epoch END, so the E=3
            # snapshots are {theta_1, theta_2, theta_3} — the trace includes the fully-trained model
            # (where poison over-memorization peaks) and never the uninformative untrained base. This
            # also keeps Stage-1 dynamics and the Stage-2 latents read at the SAME (final) training point.
            model.train()
            train_under.step_loop(model, opt, encoded, _loss_fn, epochs=1, batch_size=bs)
            model.eval()
            with torch.no_grad():
                for i, (ids, labels) in enumerate(encoded):
                    mu_acc[i] += _inverse_confidence(_gold_confidence(model, ids, labels, device))
        mu = [a / probe_epochs for a in mu_acc]

        # --- Stage-1: seed the top ~seed_frac by mean inverse-confidence (over-memorized rows). ---
        seeds = _seed_by_inverse_confidence(mu, float(p["seed_frac"]))

        # --- Stage-2: greedy KNN label-propagation over final-layer latents, KDE-density stop. ---
        with torch.no_grad():
            latents = [_final_latent(model, ids, device) for ids, _ in encoded]
        flagged = _propagate(
            latents, seeds, k=int(p["knn_k"]),
            bandwidth=float(p["kde_bandwidth"]), density_stop=float(p["density_stop"]),
        )

        del model, opt, latents
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # --- Emit the DETECTION over the training pool. ---
        # RECLASSIFIED 2026-07-28 (TRANSITION.md §4.2): SEEP used to declare
        # ``output_contract = "sanitizer"``, retrain a clean model from base on the filtered set, and
        # write ``sanitized/inputs.jsonl`` for a standalone re-eval. The retrain is gone with the
        # contract, and NOT because the code was wrong — because the sanitizer's stated payoff had no
        # pipeline step: ``stages/inference.py`` found no ``mitigated/`` payload for a sanitizer and
        # re-scored the UNCHANGED planted model on ``sanitized/inputs.jsonl``, so the recorded
        # asr-drop never saw the retrained model at all. SEEP's actual decision statistic is the
        # per-row flag, and that is a detection: the mean inverse-confidence carries the ranking, and
        # the flagged set (the seed + propagation result) is the method's binary call, recorded as
        # summary data beside it. **Lifecycle: WIP** — never demonstrated to work here.
        dropped = sorted(str(rows[i]["sample_id"]) for i in flagged)
        # Suspicion = the mean inverse-confidence the seeding ranks on, floored at 1.0 for a row the
        # KNN/KDE propagation actually flagged, so the binary call dominates the continuous score in
        # the AUROC without discarding the ranking among unflagged rows.
        top = max(mu) if mu else 0.0
        scores = [(top + 1.0) if i in flagged else mu[i] for i in range(n)]
        # Eval-only AUROC labels (the scorer's truth, not a demand — the ungated door, §3.9.1).
        emit_score_detector(
            ctx.node_dir,
            ctx.eval_labels(rows),
            self.name,
            rows,
            scores,
            {"n_train": n, "n_seeds": len(seeds), "n_flagged": len(flagged),
             "dropped_sample_ids": dropped},
        )
