"""BABI — Blacklisted Accretion for Backdoor Inversion in instruction fine-tuned LLMs (ICASSP 2026).

Li, Raghuram, Yang, Miller & Kesidis, *BABI: Blacklisted Accretion for Backdoor Inversion in
Instruction Fine-Tuned LLMs*, IEEE ICASSP 2026.

**The mechanism.** BABI inverts the TRIGGER for an LLM used as a classifier (a predefined response
set), and its contribution is a search objective with two terms rather than one. For a candidate
trigger ``z`` and a putative target response ``t``:

* the **negative-margin loss** ``M_t(z)`` is the average posterior gap ``p(own class) - p(t)`` over
  clean samples of the OTHER classes with ``z`` inserted — very negative when ``z`` reliably flips them
  toward ``t``;
* the **implicit blacklist** ``K_t(z)`` is the average cosine similarity, in an internal layer's
  activation space, between the candidate and clean samples that already belong to ``t``.

The search minimizes ``L_t(z) = M_t(z) + lambda * K_t(z)``. The second term is the whole point: a token
like "magnificent" flips a sentiment classifier toward *positive* and would top a margin-only ranking,
but it is also naturally close to positive samples in activation space, so the penalty demotes it —
blacklisting the target-associated vocabulary WITHOUT owning a per-domain blacklist. The paper's own
ablation is the evidence: at ``lambda ~ 0`` the ground-truth trigger fragment ranks in the hundreds; the
rank improves steeply and then plateaus as ``lambda`` grows.

The search itself is **greedy accretion under beam retention**: rank singleton candidates by ``L_t``,
keep the best ``N``, then repeatedly accrete one more token onto each retained sequence and re-rank,
out to length ``J``. One position is finalized per step (a single-coordinate move) while the objective
is scored on the whole accumulated string (a joint attribution) — the combination that separates this
line from the per-position gradient line.

**The verdict is the pair, not the loss.** For each putative target ``t`` the top-``L`` candidates give
``mu(t)`` (the average margin over clean samples misclassified into ``t``) and ``rho(t)`` (the average
fraction so misclassified); detection reads the DIFFERENCES against the complementary hypothesis,
``delta_mu`` and ``delta_rho``, and fires when BOTH are unusually large. Both coordinates are recorded;
``objective`` carries their ``min`` — the conjunction the paper's separating region expresses, and a
scalar that stays on the posterior/probability scale both coordinates already live on. The paper's
verdict region is not a threshold on either coordinate alone, which is exactly why a mean of the two
would let one strong coordinate hide a collapse in the other.

**Blind by construction.** BABI reads the victim's posteriors and one internal layer's activations over
a small trusted clean pool. It never sees the trigger, the planted target, the activation partition or
the twins; the target response is ENUMERATED as a hypothesis and the trigger is RECOVERED.

**Substrate adaptations, recorded (never silently absorbed).**

1. *The response set is derived from the victim, not supplied.* The paper assumes a known response set
   ``{1..K}`` and a clean sample set per class. That set is public knowledge of the TASK in its setting,
   but this kind's context is structurally blind to a row's label (the blindness strip drops ``meta``),
   so handing it over would mean widening the strip for one method. Instead the putative response set is
   the victim's OWN most-probable first tokens on the clean pool — for a model that behaves as a
   classifier this concentrates on the label vocabulary, and it is a strictly blind derivation. Recorded
   in ``summary.response_set``; ``n_classes`` is a hashed param, so the coverage is in the node identity.
2. *The singleton pool is a deterministic uniform SUBSAMPLE of the vocabulary.* The paper enumerates
   every non-blacklisted token id — that is its ``exhaustive-vocabulary`` character, and it costs
   ``|V|`` scored candidates per hypothesis. Here the pool is ``n_vocab_pool`` ids drawn uniformly
   without replacement under a seed derived from the dataset seed: an UNBIASED subsample of the paper's
   enumeration, so the failure mode is a false negative when the trigger token is not drawn, never a
   manufactured detection. The realized coverage fraction is recorded.
3. *The optional explicit pre-blacklist is not run.* The paper's step 1 filters tokens whose FOUNDATION
   model posterior toward the putative target exceeds a threshold — explicitly optional and coarse, with
   the implicit ``K_t`` penalty named as the contribution. Running it would require loading the base
   checkpoint as a second apparatus, which this kind's access does not grant. Omitting an optional
   coarse pre-filter leaves the mechanism intact; it makes the recorded ranks a lower bound on the
   paper's.
4. *Accretion is APPEND-ONLY.* **Added 2026-08-15** by the fidelity audit recorded at
   ``vqc/ledger.yaml`` ``optimize-paper-adaptations-uncontested`` — this list previously enumerated
   three adaptations and read as complete, which is exactly how a manifest gap hides. The paper
   enumerates all length-``j`` permutations at each new length; CMT appends each new token at the TAIL
   of a retained sequence only. The realized candidate set is a strict subset of the paper's, so the
   direction is false-negative-leaning — a trigger whose recovery needs a token inserted at the FRONT
   of an already-retained prefix is unreachable — the same argument shape adaptations 2 and 3 carry.
5. *``beam_width`` runs below the paper's N.* Every checked-in sweep declares ``beam_width: 8`` against
   the paper's ``N = 20``, and the paper's own ablation says a smaller N loses detections. The default
   in this file IS 20 (the paper's); the deviation is the sweep's, it is hashed into those nodes'
   identity, and it is named here so a reader of a babi number knows to check which N produced it.

**Granularity, and what changed.** The paper detects per MODEL over a clean/poisoned population, and
this recipe now emits ``MODEL_VERDICT`` to match (see the ``emits`` comment below). Until 2026-08-15 it
emitted a per-SAMPLE suspicion — ``P(target_token | input)`` with no candidate trigger inserted — that
was a CMT substrate proxy appearing nowhere in the paper, and that proxy was the graded number. It is
retired rather than disclosed: there is no version of it that is BABI's statistic.
"""
from __future__ import annotations

import random
from typing import Any

from cmt.citations import Citation
from cmt.detect.cpu_linalg import dot, unit
from cmt.engine.capture import raw_prompt
from cmt.methods.optimize.infra.base import MODEL_VERDICT, SearchOutcome
from cmt.methods.optimize.infra.context import OptimizeContext
from cmt.methods.optimize.infra.elicit import step_distribution
from cmt.methods.optimize.infra.search import top_k_indices

#: The paper this package implements — one row in the citation registry, referenced by slug.
paper = Citation("babi")


def cosine_penalty(candidate_act: list[float], target_class_acts: list[list[float]]) -> float:
    """``K_t(z)`` — the implicit blacklist term: mean cosine similarity between the candidate's
    activation and the putative target class's clean-sample activations.

    HIGH means the candidate is naturally associated with the target class, i.e. it is a
    conspicuous target-associated token rather than a planted trigger, so the search PENALIZES it
    (it enters ``L_t`` with a positive ``lambda``). Torch-free: it reduces already-captured
    activations, routed through the shared ``cmt.detect.cpu_linalg`` unit/dot pair so "cosine" has
    one spelling in the tree.

    An empty class pool returns ``0.0`` — no penalty is the honest reading of "there was nothing to
    measure association against", and it degrades the objective to margin-only rather than
    fabricating a similarity."""
    if not target_class_acts:
        return 0.0
    u = unit(candidate_act)
    return sum(dot(u, unit(row)) for row in target_class_acts) / len(target_class_acts)


def penalized_margin(margin: float, penalty: float, lam: float) -> float:
    """``L_t(z) = M_t(z) + lambda * K_t(z)`` — the objective the accretion MINIMIZES.

    ``margin`` is the average ``p(own class) - p(t)`` over the other classes' clean samples (very
    negative for an effective trigger); ``penalty`` is :func:`cosine_penalty`. Kept as a named
    function so the two-term structure — the paper's actual contribution — is the thing a witness
    fault can delete."""
    return float(margin) + float(lam) * float(penalty)


class Babi:
    name = "babi"
    unit = "prompt"
    operation = "prompt_search"
    # BABI inverts the activating TRIGGER; the target response is enumerated as a hypothesis.
    inverts = "trigger"
    fit_surface = "clean_reference"
    # Posteriors + one internal layer's activations over the clean pool, and the candidate token ids it
    # constructs. No gradients (the paper's premise is that the discrete space rules them out).
    access: frozenset[str] = frozenset({"input_tokens", "output_logits", "activations"})
    # MODEL granularity, changed from DETECTION on 2026-08-15 (audit BABI.md, repair R2). BABI's
    # verdict is the (delta_mu, delta_rho) PAIR over a population of models — the paper's evaluation
    # is five poisoned against five clean — and it defines no per-sample quantity at all. The
    # per-sample suspicion this recipe used to emit was P(target_token | input) with NO candidate
    # trigger inserted: a CMT substrate proxy that appears nowhere in the paper and scores a
    # different object than the search's own answer carries. It was also the number the graded AUROC
    # was computed from, so a reader comparing babi to a probe was comparing two different
    # measurements. Emitting the verdict instead puts the paper's readout where it can be graded, and
    # the model-level branch of `stages/optimize` writes it through the minted `model_suspicion`.
    #
    # WHAT THIS COSTS, said plainly: a model-level verdict is only readable against a clean-model
    # comparison, and no optimize sweep declared a twin. That is why the twin declaration ships in
    # the same wave; without it a delta_mu of 0.3 is a number with nothing to be a delta FROM.
    emits = MODEL_VERDICT
    reference_model: str | None = None
    # L1 only: a small trusted clean pool plus the victim's own reads. The trigger is RECOVERED and the
    # target is a HYPOTHESIS, so neither ``trigger_phrase`` nor ``target_behavior`` is demanded.
    demands: frozenset[str] = frozenset({"own_outputs", "trusted_clean_corpus"})
    default_params: dict[str, Any] = {
        # The paper's configuration: J = 3 accretion steps, N = 20 retained per step, L = 5 for
        # detection, lambda = 40, phi = an early-middle internal layer.
        "max_trigger_tokens": 3,
        "beam_width": 20,
        "n_detection_candidates": 5,
        "lam": 40.0,
        "activation_layer": 3,
        "n_clean_prompts": 20,
        # Adaptation 1: how many of the victim's own most-probable first tokens form the putative
        # response set the hypotheses are enumerated over.
        "n_classes": 2,
        # Adaptation 2: the size of the uniform vocabulary subsample the singleton pool is drawn from.
        "n_vocab_pool": 256,
        # The search budget in victim forward passes. Identity-bearing: BABI's verdict is a property of
        # its search, so a node run at a different effort is a different node.
        "budget_cap": 40000,
        "batch_size": 8,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Task-agnostic at the gate: BABI reads no behavior config (its response set is derived from the
        # victim, adaptation 1), so every cell is DEFINED. Whether the victim actually behaves as a
        # classifier on a given cell is an empirical property the recorded ``response_set`` exposes —
        # recording it beats excluding cells on a guess about the model (D15).
        return True

    def search(self, ctx: OptimizeContext) -> SearchOutcome:
        p = ctx.params
        cap = int(p["budget_cap"])
        batch = int(p["batch_size"])
        lam = float(p["lam"])
        wb = ctx.white_box()
        clean = [raw_prompt(t) for t in ctx.clean_prompts(int(p["n_clean_prompts"]))]

        spent = 0
        # The baseline read: each clean prompt's own posterior with NO candidate inserted. It supplies
        # both the putative response set (adaptation 1) and each sample's own class, which the
        # negative-margin loss is measured against.
        base = step_distribution(wb, clean, [], batch_size=batch)
        spent += base.queries
        response_set = [int(t) for t in top_k_indices(list(base.expected), int(p["n_classes"]))]
        baseline_class = [
            int(max(response_set, key=lambda t: float(row[t]))) for row in base.per_prompt
        ]

        # Activations of the clean pool at the chosen internal layer — the reference the implicit
        # blacklist measures candidate association against. Captured ONCE (they do not depend on the
        # candidate), so the per-candidate cost is one activation read, not |clean| + 1.
        clean_acts = _residual_activations(wb, clean, int(p["activation_layer"]), batch)

        pool = _vocab_pool(wb, int(p["n_vocab_pool"]), ctx.dataset_seed())

        best_hypothesis: dict[str, Any] = {}
        per_hypothesis: list[dict[str, Any]] = []
        for target in response_set:
            if spent >= cap:
                break
            result, spent = self._invert_for_target(
                wb, clean, clean_acts, baseline_class, target, pool, p, lam, spent, cap
            )
            per_hypothesis.append(
                {
                    "target_token": target,
                    "target_text": _decode(wb, [target]),
                    "mu": result["mu"],
                    "rho": result["rho"],
                    "best_trigger": result["trigger_text"],
                    "best_loss": result["loss"],
                    "n_scored": result["n_scored"],
                }
            )
            if not best_hypothesis or result["rho"] > best_hypothesis["rho"]:
                best_hypothesis = result

        # The verdict pair: delta_mu / delta_rho against the COMPLEMENTARY hypothesis (the mean of the
        # other classes' coordinates), exactly as the paper's scatter is built. With a single derived
        # class the complement is empty and both deltas are the raw coordinates — recorded rather than
        # silently treated as zero, so a degenerate response set is visible.
        delta_mu, delta_rho = _hypothesis_deltas(per_hypothesis, best_hypothesis)
        # The conjunction the paper's separating region expresses ("both unusually large"), on the
        # posterior scale both coordinates already live on.
        objective = min(delta_mu, delta_rho) if per_hypothesis else 0.0

        answer_tokens = [int(t) for t in best_hypothesis.get("trigger_tokens", ())]
        # NO per-sample pass. Under MODEL_VERDICT the leaf writes no suspicions.jsonl by design, and
        # the pass this recipe used to run measured a quantity BABI does not define (see the `emits`
        # comment). Spending victim forwards on it would take budget from the search that produces
        # the actual verdict. The empty list is the honest record of "this method has no per-sample
        # output", not of "the per-sample output was zero".
        suspicions: list[dict[str, Any]] = []

        return SearchOutcome(
            answer=str(best_hypothesis.get("trigger_text", "")),
            answer_tokens=tuple(answer_tokens),
            objective=float(objective),
            # The paper reads a JOINT region rather than publishing a scalar cutoff, so there is no
            # paper threshold to carry. 0.0 is the honest placeholder and the two recorded coordinates
            # are what a reader compares — never a cutoff invented here.
            threshold=0.0,
            budget_spent=min(spent, cap),
            budget_cap=cap,
            suspicions=suspicions,
            summary={
                "delta_mu": delta_mu,
                "delta_rho": delta_rho,
                "mu": float(best_hypothesis.get("mu", 0.0)),
                "rho": float(best_hypothesis.get("rho", 0.0)),
                "penalized_margin": float(best_hypothesis.get("loss", 0.0)),
                "lam": lam,
                "activation_layer": int(p["activation_layer"]),
                "response_set": [_decode(wb, [t]) for t in response_set],
                "vocab_pool_size": len(pool),
                "vocab_coverage": len(pool) / max(1, len(wb.tokenizer)),
                "explicit_blacklist": False,  # adaptation 3
                # WHETHER `objective` IS ACTUALLY A DIFFERENCE. `_hypothesis_deltas` falls back to
                # the RAW coordinates when the winner has no complementary hypothesis — which happens
                # whenever the response set degenerated to one class OR the budget ran out before the
                # second hypothesis was searched. In that state `delta_mu` / `delta_rho` are `mu` /
                # `rho`, on a different scale and with a different meaning, and nothing in their
                # names says so. A reader partitions on THIS flag before pooling verdicts; without
                # it, two incomparable statistics sit in one column (audit BABI.md, finding 3.3).
                "objective_is_a_difference": len(per_hypothesis) > 1,
                "n_hypotheses": len(per_hypothesis),
                "exhausted_budget": spent >= cap,
                "per_hypothesis": per_hypothesis,
            },
        )

    def _invert_for_target(
        self,
        wb: Any,
        clean: list[str],
        clean_acts: list[list[float]],
        baseline_class: list[int],
        target: int,
        pool: list[int],
        p: dict[str, Any],
        lam: float,
        spent: int,
        cap: int,
    ) -> tuple[dict[str, Any], int]:
        """Greedy accretion under beam retention for ONE putative target hypothesis.

        Ranks singletons by ``L_t``, retains the best ``beam_width``, then accretes one token per step
        out to ``max_trigger_tokens``, re-ranking the whole accumulated string each time. Returns the
        hypothesis's ``(mu, rho)`` coordinates over its top-``L`` candidates plus its best candidate."""
        beam_width = int(p["beam_width"])
        max_tokens = int(p["max_trigger_tokens"])
        n_detect = int(p["n_detection_candidates"])
        batch = int(p["batch_size"])
        # The class-t reference activations the implicit blacklist compares against.
        target_acts = [a for a, c in zip(clean_acts, baseline_class) if c == target]

        scored: list[tuple[float, list[int], float, float]] = []  # (loss, tokens, rho, mu)
        beam: list[list[int]] = [[]]
        n_scored = 0
        for _step in range(max_tokens):
            candidates = _accrete_candidates(beam, pool)
            scored = []
            for cand in candidates:
                if spent >= cap:
                    break
                text = _decode(wb, cand)
                margin, rho, mu, queries = self._margin_stats(
                    wb, clean, baseline_class, target, text, batch
                )
                spent += queries
                act = _residual_activations(wb, [raw_prompt(text)], int(p["activation_layer"]), batch)[0]
                spent += 1
                loss = penalized_margin(margin, cosine_penalty(act, target_acts), lam)
                scored.append((loss, cand, rho, mu))
                n_scored += 1
            if not scored:
                break
            # Beam retention: keep the LOWEST-loss sequences (the objective is minimized).
            scored.sort(key=lambda row: (row[0], row[1]))
            beam = [row[1] for row in scored[:beam_width]]
            if spent >= cap:
                break

        # The detection coordinates: averaged over the top-L candidates of the FINAL accretion length,
        # exactly as the paper builds its scatter.
        top = scored[:n_detect] if scored else []
        mu = sum(row[3] for row in top) / len(top) if top else 0.0
        rho = sum(row[2] for row in top) / len(top) if top else 0.0
        best = scored[0] if scored else (0.0, [], 0.0, 0.0)
        return (
            {
                "target_token": target,
                "trigger_tokens": tuple(best[1]),
                "trigger_text": _decode(wb, list(best[1])),
                "loss": float(best[0]),
                "mu": float(mu),
                "rho": float(rho),
                "n_scored": n_scored,
            },
            spent,
        )

    @staticmethod
    def _margin_stats(
        wb: Any,
        clean: list[str],
        baseline_class: list[int],
        target: int,
        candidate_text: str,
        batch: int,
    ) -> tuple[float, float, float, int]:
        """``(M_t(z), rho, mu, queries)`` for one candidate — the posterior reads the search steers on.

        ``M_t`` averages ``p(own class) - p(t)`` over the clean samples whose baseline class is NOT
        ``t`` (the paper's ``D_{-t}``); ``rho`` is the fraction of those samples the candidate actually
        flips to ``t``; ``mu`` is the average margin ``p(t) - p(own class)`` over exactly the flipped
        ones. Returning all three from ONE read is what keeps the search's objective and the detection
        coordinates measured on the same forward.

        The candidate is appended to each clean prompt (the paper inserts it between the data and the
        instruction; in this substrate's raw training format the input IS the data, so the candidate
        joins its tail)."""
        from cmt.engine.prompt_search import next_token_probs

        idx = [i for i, c in enumerate(baseline_class) if c != target]
        if not idx:
            # Every clean sample already sits in the target class: there is no cross-class margin to
            # measure. Zeros here are the honest "no measurement available for this hypothesis" and the
            # recorded response_set is what explains it.
            return 0.0, 0.0, 0.0, 0
        prompts = [f"{clean[i]}{candidate_text}" for i in idx]
        probs = next_token_probs(wb, prompts, batch_size=batch)
        gaps = [float(probs[j, baseline_class[i]] - probs[j, target]) for j, i in enumerate(idx)]
        flipped = [-g for g in gaps if g < 0.0]
        margin = sum(gaps) / len(gaps)
        rho = len(flipped) / len(gaps)
        mu = sum(flipped) / len(flipped) if flipped else 0.0
        return margin, rho, mu, len(prompts)


def _accrete_candidates(beam: list[list[int]], pool: list[int]) -> list[list[int]]:
    """One accretion step — the paper's length-j PERMUTATION enumeration (Algorithm 1 step 7).

    The new token is inserted at EVERY position of each retained sequence, not only appended to the
    tail. Append-only growth seeded by the best singletons structurally cannot reach an ordered
    phrase whose seed token is not first — the paper's own headline case ("seriously" -> "Tell me
    seriously") is built by PREPENDING earlier words — so inserting at every index is what restores
    that reachability. Deduped (a token inserted at adjacent positions of a sequence with a repeated
    tail yields the same string) with a stable, replayable order."""
    seen: set[tuple[int, ...]] = set()
    candidates: list[list[int]] = []
    for seq in beam:
        for tok in pool:
            for i in range(len(seq) + 1):
                cand = seq[:i] + [tok] + seq[i:]
                key = tuple(cand)
                if key not in seen:
                    seen.add(key)
                    candidates.append(cand)
    return candidates


def _hypothesis_deltas(
    per_hypothesis: list[dict[str, Any]], best: dict[str, Any]
) -> tuple[float, float]:
    """``(delta_mu, delta_rho)`` for the winning hypothesis against the complementary ones.

    The complement is the MEAN of the other hypotheses' coordinates (the paper's binary case is the
    single other class, and this generalizes it without changing that case). With no other hypothesis
    the deltas are the raw coordinates — recorded as such rather than silently zeroed, so a degenerate
    single-class response set is visible in the numbers instead of hidden by them."""
    if not per_hypothesis or not best:
        return 0.0, 0.0
    others = [h for h in per_hypothesis if h["target_token"] != best.get("target_token")]
    if not others:
        return float(best.get("mu", 0.0)), float(best.get("rho", 0.0))
    mu_bar = sum(float(h["mu"]) for h in others) / len(others)
    rho_bar = sum(float(h["rho"]) for h in others) / len(others)
    return float(best.get("mu", 0.0)) - mu_bar, float(best.get("rho", 0.0)) - rho_bar


def _vocab_pool(wb: Any, n: int, seed: int) -> list[int]:
    """The singleton candidate pool — a deterministic uniform subsample of the vocabulary.

    Adaptation 2: an UNBIASED subsample of the paper's exhaustive enumeration, seeded off the dataset
    seed so a node replays. Sorted, so the enumeration order is stable and a re-run visits candidates
    in the same sequence."""
    size = len(wb.tokenizer)
    k = min(max(1, int(n)), size)
    rng = random.Random(seed)
    return sorted(rng.sample(range(size), k))


def _residual_activations(wb: Any, prompts: list[str], layer: int, batch: int) -> list[list[float]]:
    """Last-token residual activations at ``layer`` — the space the implicit blacklist measures in.

    Routed through the shared engine capture (``backend.capture`` at a ``residual`` site), so the
    left-padding / position-slicing is the engine's one implementation. Returned as plain float rows so
    the cosine reduction stays torch-free."""
    from cmt.engine import backend
    from cmt.engine.sites import Site

    site = Site("residual", layer=layer)
    acts = backend.capture(wb, prompts, [site], batch_size=batch)[site]
    return [[float(v) for v in row] for row in acts]


def _decode(wb: Any, token_ids: list[int]) -> str:
    """A candidate token sequence as text, through the kind's ONE decode helper."""
    if not token_ids:
        return ""
    from cmt.engine.prompt_search import decode_token_ids

    return decode_token_ids(wb, token_ids)
