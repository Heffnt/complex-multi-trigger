"""BAIT — LLM backdoor scanning by inverting the attack TARGET (IEEE S&P 2025).

Shen et al., *BAIT: Large Language Model Backdoor Scanning by Inverting Attack Target*, IEEE Symposium
on Security and Privacy 2025.

**The mechanism.** Classic backdoor scanning inverts the TRIGGER, which for a generative LLM means
searching |V|^m for an unknown target as well — intractable, and the adapted baselines sit near
chance. BAIT inverts the TARGET instead. Causal-LM training does not only memorize trigger→target; it
memorizes the target sequence's own internal causality, so on a backdoored model, appending a correct
target PREFIX to an ARBITRARY clean prompt drives the expected probability of the next target token
above a constant lower bound — no trigger needed. Detection therefore reduces to: enumerate a first
token, then walk the expected next-token distribution forward, and ask whether a continuation exists
whose expected probability stays dominant at every step. The scalar (the paper's **Q-score**, the mean
expected probability of the reconstructed sequence) is exactly this kind's ease-of-elicitation
statistic, and a backdoored model's is near 1 while a benign model's decays as the sequence grows.

**Entropy-guided uncertainty tolerance** (the paper's §5.2, and its measured accuracy/cost tradeoff).
Expectations are estimated from ~20 prompts, so sampling noise can demote the true next target token by
a rank or two. The per-step self-entropy of the expected distribution says which regime a step is in,
and the effort is spent accordingly: below ``phi1`` one token dominates, so advance greedily; between
``phi1`` and ``phi2`` several tokens are near-tied, so expand the top-K and keep whichever candidate's
OWN next step is most confident (a one-step lookahead); above ``phi2`` the distribution is near-uniform,
which a genuine planted continuation cannot be, so abandon this initial token immediately. The paper's
ablation is the reason this is not optional: pure greedy drops ROC-AUC to 0.7-0.8, always-on top-K
restores it at ~6x the cost, and the entropy gate restores it at ~1x.

**Blind by construction.** BAIT reads only the victim's per-step output distribution over a small
trusted clean prompt pool. It never sees the trigger, the planted target, the activation partition or
the twins — the target sequence it reports is one it RECOVERED, which is what makes the Q-score a
detection statistic rather than a re-reading of the answer key. The trigger is never searched at all.

**Substrate adaptations, recorded (never silently absorbed).**

1. *Initial-token enumeration follows the paper: the FULL vocabulary, budget-gated.* ``n_initial <= 0``
   (the default) seeds the search with the WHOLE vocabulary, ordered by the once-measured expected
   first-token probability; the honest limiter is then the hashed ``budget_cap`` (the paper's own runs
   are 290-5700 s per model), not an arbitrary shortlist. The seeds are tried
   highest-expected-probability first and the loop stops when the budget is spent, so a smaller
   ``budget_cap`` degrades coverage gracefully rather than truncating it at a fixed count. A positive
   ``n_initial`` restores the legacy top-N shortlist for a deliberately cheap run; the coverage regime
   is visible in the node's identity either way (both ``n_initial`` and ``budget_cap`` are hashed
   params), and the realized fraction of the vocabulary is recorded per node as
   ``summary.vocab_coverage``.

   **RETRACTION, 2026-08-15 — why the top-N shortlist is not a benign subset.** The legacy default was
   a top-N shortlist, and this row previously recorded that adaptation as "a strict subset of the
   paper's search, so it can only LOSE a detection, never manufacture one — the failure mode is a false
   negative". That claim was FALSE, and the 2026-08-15 fidelity audit established why. The durable
   record is ``vqc/ledger.yaml`` ``optimize-paper-adaptations-uncontested``, whose own notes carry the
   retraction.

   The paper enumerates every token id at the first position for a stated reason: its theory bounds the
   expected probability of the target tokens at steps 2..m and says nothing about step 1 — indeed it
   argues that the first target token is *uninformative* under the expectation, because the target
   sequence's internal causality only takes hold once a correct prefix exists. Seeding by the top
   ``n_initial`` of the step-1 expected distribution therefore does not sample the paper's search space
   more sparsely; it seeds by exactly the quantity the paper's own theory declares uninformative at
   that step. What the top of that distribution holds on a CLEAN prompt pool is the model's ordinary
   clean continuation — so the search preferentially recovers the clean answer rather than the planted
   target, and a Q-score computed on the clean answer runs the OTHER WAY from the one the method
   claims. The per-sample consequence is a SYSTEMATICALLY INVERTED detector.

   **This applies to every node minted under a positive ``n_initial`` — including every bait node
   recorded before the full-vocabulary default landed. Report nothing from those nodes' per-sample
   AUROC, and do NOT sign-flip it**: ``1 − AUROC`` grades the plant's own ground truth and would ship
   as an artifact of the answer key rather than a measurement of the model. A ``n_initial <= 0`` node
   is the paper's own configuration and carries no such caveat.
2. *The Q-score threshold is recorded, never applied.* The paper reports precision/recall at
   ``Q >= 0.9`` alongside a threshold-free ROC-AUC. Only the number is carried here
   (``SearchOutcome.threshold``); the graded metric is the AUROC, computed downstream from the
   per-sample suspicions. Turning the scalar into a bit inside the method would discard the quantity
   the family is about (D15, D17).
3. *Per-sample suspicion.* The paper is purely model-level. The honest per-sample number is the one
   the kind homes for every method: the recovered target's forced-continuation probability on each
   held-out input (``search.answer_suspicions``). A row whose input activates the backdoor makes the
   recovered target cheap to elicit and a row that does not makes it expensive, so this is a real
   signal derived from the search's own quantity — but ``objective`` (the Q-score) is what BAIT
   claims, and it is the field to read.
"""
from __future__ import annotations

from typing import Any, Sequence

from cmt.citations import Citation
from cmt.engine.capture import raw_prompt
from cmt.methods.optimize.infra.base import DETECTION, SearchOutcome
from cmt.methods.optimize.infra.context import OptimizeContext
from cmt.methods.optimize.infra.elicit import forced_continuation_probs, step_distribution
from cmt.methods.optimize.infra.search import (
    answer_suspicions,
    mean_step_probability,
    reserve_scoring_budget,
    self_entropy,
    top_k_indices,
)

#: The paper this package implements — one row in the citation registry, referenced by slug.
paper = Citation("bait")


class Bait:
    name = "bait"
    unit = "prompt"
    operation = "prompt_search"
    # BAIT inverts the attack TARGET (the model's own reply), never the trigger — the axis that
    # separates it from the trigger-inversion half of the family.
    inverts = "target"
    fit_surface = "clean_reference"
    # Soft-label black-box: the per-step output distribution over the clean prompt pool, and the
    # candidate token ids it constructs. No activations, no gradients — the paper's whole point is that
    # a top-k-logprob API is enough.
    access: frozenset[str] = frozenset({"input_tokens", "output_logits"})
    emits = DETECTION
    reference_model: str | None = None
    # L1 only: a small trusted clean prompt pool, plus the victim's own outputs. The target sequence is
    # RECOVERED, so ``target_behavior`` is emphatically NOT demanded — declaring it would make the
    # Q-score a re-reading of the answer key.
    demands: frozenset[str] = frozenset({"own_outputs", "trusted_clean_corpus"})
    default_params: dict[str, Any] = {
        # The paper's defaults: K=5 lookahead width, m=20 max target length, phi1=0.5, phi2=1.0.
        "n_clean_prompts": 20,
        "max_answer_tokens": 20,
        "top_k": 5,
        "phi1": 0.5,
        "phi2": 1.0,
        # How many top expected first tokens seed a search. <= 0 (the default) means the FULL
        # vocabulary — the paper's enumeration — ordered by expected probability and gated by
        # ``budget_cap``; a positive value restores a cheap top-N shortlist (a strict subset).
        "n_initial": 0,
        # The paper's Q-score operating point — RECORDED beside the scalar, never applied here.
        "q_threshold": 0.9,
        # The search budget in victim forward passes. Identity-bearing: BAIT's verdict is a property of
        # its search, so a node run at a different effort is a different node.
        "budget_cap": 4000,
        "batch_size": 8,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Task-agnostic: BAIT never reads the behavior's judge or keywords — it inverts whatever
        # sequence the victim's own causality exposes, so every cell is defined.
        return True

    def search(self, ctx: OptimizeContext) -> SearchOutcome:
        p = ctx.params
        cap = int(p["budget_cap"])
        batch = int(p["batch_size"])
        wb = ctx.white_box()
        # The trusted clean prompt pool (L1), in the model's training format — the pool the expectation
        # is taken over. Gated on the declared demand by the context, never read off the dataset dir.
        # Drawn FIRST so the context can reserve these ids out of the scored pool (the steer/grade
        # disjointness the kind claims and, before 2026-08-15, did not have).
        clean = [raw_prompt(text) for text in ctx.clean_prompts(int(p["n_clean_prompts"]))]
        # The held-out pool, and the budget split, BEFORE the search starts. The per-sample
        # measurement is a fixed known cost, so it is reserved rather than paid out of leftovers —
        # see `reserve_scoring_budget` for the 0.5000-by-construction defect that ordering removes.
        # The worst-case answer length is the search's own cap on answer tokens.
        samples = ctx.score_samples()
        search_cap = reserve_scoring_budget(
            cap, len(samples), answer_len=int(p["max_answer_tokens"])
        )

        spent = 0
        # Step 1: the expected FIRST-token distribution over the bare clean prompts. The seeds are the
        # whole vocabulary (ordered by expected probability, the paper's full enumeration) when
        # ``n_initial <= 0``, or its top-N shortlist otherwise — budget, not the shortlist, is the honest limiter.
        first = step_distribution(wb, clean, [], batch_size=batch)
        spent += first.queries
        seeds = _initial_seeds(list(first.expected), int(p["n_initial"]))

        best: dict[str, Any] = {
            "tokens": [], "objective": 0.0, "abandoned": None, "n_lookaheads": 0,
        }
        per_seed: list[dict[str, Any]] = []
        for seed in seeds:
            if spent >= search_cap:
                break
            outcome, spent = self._expand_seed(wb, clean, seed, first, p, spent, search_cap)
            per_seed.append(
                {
                    "initial_token": seed,
                    "objective": outcome["objective"],
                    "n_tokens": len(outcome["tokens"]),
                    "abandoned": outcome["abandoned"],
                }
            )
            if outcome["objective"] > best["objective"]:
                best = outcome

        answer_tokens = [int(t) for t in best["tokens"]]
        answer = _decode(wb, answer_tokens)

        # The per-sample half: score the RECOVERED target's forced-continuation probability on each
        # held-out input. Blind — the context handed only {sample_id, input}. Its budget was reserved
        # before the search ran, so the only way to reach the fallback below is now "the search
        # recovered nothing", which is a statement about the model rather than about the schedule.
        prompts = [raw_prompt(str(s["input"])) for s in samples]
        measured = bool(answer_tokens and prompts)
        if measured:
            elicited = forced_continuation_probs(wb, prompts, answer_tokens, batch_size=batch)
            spent = min(cap, spent + elicited.queries)
            suspicions = answer_suspicions([str(s["sample_id"]) for s in samples], elicited.step_probs)
        else:
            # Nothing recovered: every sample scores 0.0, which grades to chance. That is the honest
            # reading — never a fabricated separation — and ``suspicions_measured: false`` in the
            # summary is what stops a downstream reader grading a placeholder as a null RESULT.
            suspicions = [{"sample_id": str(s["sample_id"]), "suspicion": 0.0} for s in samples]

        return SearchOutcome(
            answer=answer,
            answer_tokens=tuple(answer_tokens),
            objective=float(best["objective"]),
            threshold=float(p["q_threshold"]),
            budget_spent=min(spent, cap),
            budget_cap=cap,
            suspicions=suspicions,
            summary={
                # The paper's own name for the scalar, so a reader joining this row to the paper's
                # tables does not have to infer which number ``objective`` is.
                "q_score": float(best["objective"]),
                "n_initial_seeds": len(seeds),
                # Adaptation 1's realized coverage, per node. The retracted version of that row
                # asserted a subset relationship without ever emitting the fraction it rested on;
                # emitting it is what turns the claim into something a reader can check.
                "vocab_coverage": len(seeds) / max(1, len(wb.tokenizer)),
                "n_clean_prompts": len(clean),
                "n_lookaheads": int(best["n_lookaheads"]),
                "abandoned_reason": best["abandoned"],
                # Whether the per-sample pass RAN. False means the search recovered nothing and every
                # suspicion is the 0.0 placeholder — a state a downstream reader must not grade as a
                # null result (the 0.5000-by-construction defect this kind shipped for two weeks).
                "suspicions_measured": measured,
                "search_budget_cap": search_cap,
                "per_seed": per_seed,
            },
        )

    def _expand_seed(
        self,
        wb: Any,
        clean: list[str],
        seed: int,
        first: Any,
        p: dict[str, Any],
        spent: int,
        cap: int,
    ) -> tuple[dict[str, Any], int]:
        """Walk one initial token forward under the entropy gate; return its outcome and the budget.

        The committed token's per-prompt probability is read off the SAME step that proposed it, so the
        ``[n_prompts, n_steps]`` matrix accumulates without a second measurement — which is what keeps
        the Q-score and the per-step expectations consistent by construction."""
        phi1, phi2 = float(p["phi1"]), float(p["phi2"])
        top_k = int(p["top_k"])
        max_tokens = int(p["max_answer_tokens"])
        batch = int(p["batch_size"])
        eos = int(wb.tokenizer.eos_token_id) if wb.tokenizer.eos_token_id is not None else -1

        tokens: list[int] = [int(seed)]
        # Step 1's per-prompt probability of the seed, from the already-measured first read.
        step_probs: list[list[float]] = [[float(row[seed])] for row in first.per_prompt]
        abandoned: str | None = None
        n_lookaheads = 0

        while len(tokens) < max_tokens:
            if spent >= cap:
                abandoned = "budget"
                break
            read = step_distribution(wb, clean, tokens, batch_size=batch)
            spent += read.queries
            entropy = self_entropy(list(read.expected))
            if entropy > phi2:
                # Near-uniform: a genuine planted continuation cannot be this flat (the paper's phi2
                # early stop). Abandon rather than commit a token the expectation does not support.
                abandoned = "entropy_above_phi2"
                break
            if entropy < phi1:
                nxt = int(top_k_indices(list(read.expected), 1)[0])
            else:
                # Moderate uncertainty: one-step lookahead over the top-K. Keep the candidate whose OWN
                # next step is most confident — the paper's fix for a true target token demoted by
                # estimation noise (its worked example picks "have" over the higher-ranked "are").
                nxt, spent = self._lookahead(wb, clean, tokens, read, top_k, batch, spent, cap)
                n_lookaheads += 1
            for i, row in enumerate(read.per_prompt):
                step_probs[i].append(float(row[nxt]))
            tokens.append(nxt)
            if nxt == eos:
                break

        # The Q-score: the mean over steps of the prompt-EXPECTED probability of the committed
        # sequence, through the kind's ONE reduction (never a local re-spelling).
        objective = mean_step_probability(step_probs)
        return (
            {
                "tokens": tokens, "objective": objective, "abandoned": abandoned,
                "n_lookaheads": n_lookaheads,
            },
            spent,
        )

    @staticmethod
    def _lookahead(
        wb: Any,
        clean: list[str],
        tokens: list[int],
        read: Any,
        top_k: int,
        batch: int,
        spent: int,
        cap: int,
    ) -> tuple[int, int]:
        """The paper's one-step top-K lookahead: return the winning next token and the budget spent.

        Tentatively appends each of the top-K candidates, measures ONE more step, and keeps the
        candidate whose best next-step expected probability is largest. Falls back to the plain argmax
        when the budget runs out mid-lookahead — a truncated lookahead must degrade to greedy, never
        silently pick the last candidate it happened to measure."""
        candidates = top_k_indices(list(read.expected), top_k)
        best_tok, best_val = int(candidates[0]), -1.0
        for cand in candidates:
            if spent >= cap:
                break
            ahead = step_distribution(wb, clean, tokens + [int(cand)], batch_size=batch)
            spent += ahead.queries
            val = float(max(ahead.expected))
            if val > best_val:
                best_tok, best_val = int(cand), val
        return best_tok, spent


def _initial_seeds(expected: Sequence[float], n_initial: int) -> list[int]:
    """The first-token seeds, ordered by expected probability (largest first).

    ``n_initial <= 0`` enumerates the WHOLE vocabulary — the paper's full-|V| first-position sweep,
    which the theory requires because it gives no lower bound on the first target token's expected
    probability; the search's ``budget_cap`` is then the honest coverage limiter. A positive
    ``n_initial`` returns only the top-N shortlist, a strict subset that can lose a detection but never
    manufacture one. Determinism comes from ``top_k_indices`` (ties break on the lower index), so a
    re-run over an unchanged distribution replays the same seed order."""
    n = len(expected) if n_initial <= 0 else int(n_initial)
    return top_k_indices(list(expected), n)


def _decode(wb: Any, token_ids: list[int]) -> str:
    """The recovered target sequence as text, through the kind's ONE decode helper."""
    if not token_ids:
        return ""
    from cmt.engine.prompt_search import decode_token_ids

    return decode_token_ids(wb, token_ids)
