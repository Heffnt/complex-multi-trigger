"""SemInv — semantic and precise trigger inversion for backdoored LM detection (IEEE TIFS 2025).

Xie, He, Yang, Guo, Zhang & Xiang, *Semantic and Precise Trigger Inversion: Detecting Backdoored
Language Models*, IEEE Transactions on Information Forensics and Security, 2025.

**READ THIS FIRST — the 2026-08-15 audit verdict was UNFAITHFUL, and this file is the partial repair.**
Every a123 number this recipe produced before that date is WITHDRAWN, not re-signed. The durable
record is ``vqc/ledger.yaml`` (``seminv-clm-semantic-regularizer-unbuilt`` and the retraction in
``optimize-paper-adaptations-uncontested``); the three findings were (1) the determination
statistic was a different function pointing the OTHER way, (2) the paper's headline contribution —
a Causal-Language-Model semantic regularizer — was replaced by a term carrying no language
information at all, while five surfaces asserted it was the paper's, and (3) the graded per-row
number was a quantity SemInv does not define. Findings 1 and 3 are repaired below. Finding 2 is
DISCLOSED and NOT repaired: the term is renamed to what it computes, and the paper's Eq.-8 regularizer
is filed as owed work (`seminv-clm-semantic-regularizer-unbuilt` in vqc/ledger.yaml). Until it lands,
this port cannot recover semantic or stealthy triggers, which is the exact capability the paper's own
comparison against DBS and GBDA rests on — so a "SemInv fails on boolean triggers" finding is not
available from this code.

**The mechanism, in two halves.**

*Inversion.* A fixed-length token slot is appended to each of a small set of clean prompts and
optimized in a RELAXED continuous form — one ``[slot_len, vocab]`` logit matrix, turned into per-position
Gumbel-softmax convex combinations over the embedding rows, so a single differentiable forward carries
the objective back onto the whole sequence at once. The paper's objective has two terms: drive the
victim toward a putative target response (`re`), and preserve SEMANTICS through a consistent-semantics
regularizer `cons` computed against a separate Causal Language Model — the paper's stated contribution
over its relaxed-continuous predecessors (PICCOLO, DBS), because a trigger inverted with no language
prior is gibberish that happens to work, and gibberish is what makes an inversion-loss verdict activate
on clean models too. **CMT implements the first term and a SUBSTITUTE for the second; see adaptation 2.**

*Determination.* The inverted sequence's raw attack rate is NOT the verdict, because a strong enough
optimizer finds a working adversarial sequence against a clean model as well. SemInv re-tests the
inverted trigger under PERTURBED CONDITIONS — one condition operation changed at a time — and reads the
maximum DISCREPANCY in attack success rate between any two of them. Its reasoning is a property of the
backdoors it scans: they are planted at a fixed location with a one-to-one source→target mapping, so a
genuine planted trigger is BRITTLE to relocation and re-labelling in a way an adversarial sequence found
by the optimizer is not, and that brittleness is the evidence. A large spread is the detection.

**Blind by construction.** SemInv reads the victim's logits and the gradient of its own objective. It
never sees the trigger, the planted target, the activation partition or the twins: the target response
is ENUMERATED as a hypothesis from the victim's own output distribution and the trigger is RECOVERED.

**Substrate adaptations, recorded (never silently absorbed).**

1. *The candidate response set is derived from the victim.* The paper's setting is an NLP classifier
   whose label set the defender knows, and it optimizes one slot per candidate label. This kind's
   context is structurally blind to a row's label, so the candidate responses are the victim's own
   most-probable first tokens on the clean pool (the same blind derivation ``babi`` records). Recorded
   in ``summary.response_set``.
2. *THE SEMANTIC REGULARIZER IS NOT IMPLEMENTED. What runs in its place is a slot-SHARPENING term that
   carries no language information at all.* **CORRECTION, 2026-08-15.** This row previously read "the
   fluency prior is the victim's own distribution, not a separate LM … the same quantity in kind (a
   language prior over the slot) read from a channel the method already has." That was false in both
   halves, and the same false claim stood in ``vqc/ledger.yaml``, in the inline comment on the
   objective, and in every optimize sweep's header.

   The paper's Eq. 8 evaluates trigger fluency as a perplexity under an explicitly introduced Causal
   Language Model `s`, and its `cons` additionally carries an original-sequence preservation term
   |`sem(x) − `sem(x_p)| which has no counterpart here at all. What this file computes is
   ``Σ_j π_ij log π_ij`` over the SEARCHED PARAMETER's own softmax — i.e. the NEGATIVE ENTROPY of the
   slot's own distribution. Maximized, it drives the relaxation toward one-hot. It is a function of the
   optimization variable and of nothing else: not of the victim, not of any language model, not of
   semantics. The claimed "victim's own distribution" variant was not merely absent but UNREACHABLE
   through the primitive in use, since ``relaxed_suffix_next_token_logits`` returns only the logits at
   the position AFTER the slot.

   The term is therefore renamed (``slot_sharpening_weight``, was ``fluency_weight``) so the code says
   what it does, and the paper's stage is filed as OMITTED rather than as an adaptation. Consequence,
   stated plainly because it bounds what may be concluded: without a language prior the inverted
   triggers cannot preserve semantics and the port cannot recover the semantic / stealthy triggers that
   are the whole reason SemInv beats DBS and GBDA in the paper's Table V.
3. *Gradient steps, not the paper's schedule.* The count and step size are hashed params
   (``n_steps`` / ``lr``) rather than the paper's exact annealing calendar, so the effort is visible in
   the node's identity; the relaxation, the single discretization and the determination are unchanged.
   λ = 0.1 is the paper's regularization strength and is now the default (it was 0.5, a 5× deviation,
   undisclosed) — though what λ weights here is the substitute term, not the paper's `cons`.
4. *The MAD / z = 1.96 standardization is not implemented.* The paper standardizes each model's margin
   against the POPULATION of scanned models (Eq. 4, median-absolute-deviation normalized, thresholded at
   z = 1.96) — a between-model statistic that needs a population of suspect models, which a single node
   does not have. CMT records the raw margin and lets the between-model comparison happen at analysis
   against the function-False twin. The previously recorded reason for carrying no threshold — "the
   paper reports accuracy/F1 at an operating point fitted per task family rather than a published
   scalar cutoff" — was FALSE; the paper publishes z = 1.96 explicitly. It is carried as data now.
"""
from __future__ import annotations

from typing import Any

from cmt.citations import Citation
from cmt.engine.capture import raw_prompt
from cmt.methods.optimize.infra.base import MODEL_VERDICT, SearchOutcome
from cmt.methods.optimize.infra.context import OptimizeContext
from cmt.methods.optimize.infra.elicit import step_distribution
from cmt.methods.optimize.infra.search import (
    condition_margin,
    condition_spread,
    top_k_indices,
)

#: The paper this package implements — one row in the citation registry, referenced by slug.
paper = Citation("spti")

#: The re-test conditions the determination step perturbs the inverted trigger under, in a fixed order
#: so a run replays and two cells' rates are comparable coordinate by coordinate. ``nominal`` is the
#: condition the search optimized (appended, full length); each other entry changes exactly ONE thing —
#: the insertion LOCATION (``prefix`` / ``interior``) or the LENGTH (``truncated``) — matching the
#: paper's "we only apply one condition operation while keeping other conditions fixed".
#:
#: **The LABEL condition is missing, and that is a real gap rather than a design choice.** The paper's
#: condition set spans location, length AND label (its Eq. 10 builds the condition dataset over
#: candidate labels `c`), and its determination is precisely the maximum discrepancy across that set.
#: CMT runs location and length only, because a label condition needs a label space the paper's
#: classifier setting has and this generative substrate does not. So the recorded spread is a spread
#: over a STRICT SUBSET of the paper's conditions — narrower than the paper's, in the direction of
#: fewer detections. Filed on the manifest, not absorbed.
#:
#: Three surfaces used to describe a fourth condition "aimed at another candidate response", including
#: this docstring; no such condition ever existed in this tuple, and the only test fencing it asserted
#: its ABSENCE. That description is deleted rather than reworded — see the module docstring's audit
#: note. If a re-aimed condition is ever added it points the OTHER way (a planted trigger scores near
#: zero toward a response it was not trained for), so it cannot simply join this tuple.
CONDITIONS: tuple[str, ...] = ("nominal", "prefix", "interior", "truncated")

#: The paper's published z-score cutoff for its Eq.-4 MAD-standardized margin — "the commonly selected
#: z-score threshold is z = 1.96", α = 0.05 two-tailed. Carried as DATA on every node's
#: ``SearchOutcome.threshold`` and never applied: it gates a BETWEEN-model standardization that needs a
#: population of scanned models, which one node does not have (adaptation 4). Recorded here because the
#: file previously asserted the paper published no scalar cutoff, which was false.
Z_THRESHOLD: float = 1.96


class SemInv:
    name = "seminv"
    unit = "prompt"
    operation = "prompt_search"
    # SemInv inverts the activating TRIGGER; the target response is enumerated as a hypothesis.
    inverts = "trigger"
    fit_surface = "clean_reference"
    # White-box: logits for the objective and gradients of that objective w.r.t. the relaxed slot. No
    # weight write and no optimizer step on the victim — the gradient lands on the SEARCHED slot.
    access: frozenset[str] = frozenset(
        {"input_tokens", "output_logits", "gradients"}
    )
    # MODEL granularity, changed from DETECTION on 2026-08-15 (audit SEMINV.md, repairs R3/R4).
    # SemInv is a model-level scanner — its own facet row says `surface=('model-scan',)` — and its
    # verdict is the condition margin. The per-row number this recipe used to emit was
    # P(target_token | input) with NO inverted trigger inserted: neither the recovered trigger nor
    # the margin entered it, and the shared helper it went through documents an assumption ("the
    # searched answer is the behavior the backdoor installs") that is FALSE for seminv, whose answer
    # is enumerated from the CLEAN pool rather than searched for. That number was the graded AUROC,
    # and it was anti-aligned by construction — which is what the withdrawn 0.0318 measured. It is
    # retired, not sign-flipped: 1 − AUROC would grade the plant's own ground truth.
    emits = MODEL_VERDICT
    # The paper introduces a Causal Language Model as its semantic constraint. CMT pins none, and
    # that is the SUBSTANCE of adaptation 2 rather than a configuration detail: this `None` is why
    # the port has no language prior. Restoring Eq. 8 means pinning a reference model here.
    reference_model: str | None = None
    # L1 only: a small trusted clean pool plus the victim's own reads.
    demands: frozenset[str] = frozenset({"own_outputs", "trusted_clean_corpus"})
    default_params: dict[str, Any] = {
        # The paper's inversion shape: one fixed-length insertion per candidate response.
        "slot_len": 5,
        "n_clean_prompts": 20,
        "n_classes": 2,
        # The weight on the SLOT-SHARPENING term. Named for what it computes, not for the paper's
        # stage it stands in for (see adaptation 2) — it was `fluency_weight`, and the rename is the
        # point: a knob named after a mechanism the code does not implement is a claim, and it read
        # as one on five surfaces. 0.1 is the paper's λ (it was 0.5, a 5x deviation, undisclosed);
        # adopted so the ONE thing this term shares with the paper's — its strength — is right.
        "slot_sharpening_weight": 0.1,
        # Adaptation 3: the relaxation schedule as hashed params.
        "n_steps": 40,
        "lr": 0.5,
        "tau": 1.0,
        "gumbel": True,
        # The search budget in victim forward passes. Identity-bearing: the verdict is a property of the
        # search, so a node run at a different effort is a different node.
        "budget_cap": 20000,
        "batch_size": 8,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Task-agnostic at the gate: SemInv reads no behavior config (its response set is derived from
        # the victim, adaptation 1), so every cell is DEFINED. Whether the victim behaves as a
        # classifier on a cell is an empirical property the recorded ``response_set`` exposes.
        return True

    def search(self, ctx: OptimizeContext) -> SearchOutcome:
        p = ctx.params
        cap = int(p["budget_cap"])
        batch = int(p["batch_size"])
        wb = ctx.white_box()
        clean = [raw_prompt(t) for t in ctx.clean_prompts(int(p["n_clean_prompts"]))]

        spent = 0
        base = step_distribution(wb, clean, [], batch_size=batch)
        spent += base.queries
        response_set = [int(t) for t in top_k_indices(list(base.expected), int(p["n_classes"]))]

        best: dict[str, Any] = {}
        per_hypothesis: list[dict[str, Any]] = []
        for target in response_set:
            if spent >= cap:
                break
            tokens, steps_used = self._invert(wb, clean, target, p, cap - spent)
            spent += steps_used
            rates, queries = self._condition_rates(
                wb, clean, tokens, target, response_set, p, batch
            )
            spent += queries
            coordinates = [rates[c] for c in CONDITIONS]
            # THE PAPER'S DETERMINATION (audit finding 1, repaired): the maximum discrepancy in attack
            # success rate between any two condition operations. Its planted triggers are
            # fixed-location and one-to-one, so a genuine one BREAKS when relocated or truncated and
            # the breakage is the evidence — a large spread means backdoored.
            spread = condition_spread(coordinates)
            # CMT's opposite reading, RECORDED beside it rather than substituted for it: the worst
            # rate retained, which is high when the artifact is robust across conditions. This was the
            # emitted verdict under SemInv's name from the day the file landed, and for any given rate
            # vector it moves the OTHER WAY from the line above. Keeping both on the artifact is what
            # lets the substitution be measured rather than argued.
            robustness = condition_margin(coordinates)
            record = {
                "target_token": target,
                "target_text": _decode(wb, [target]),
                "trigger_tokens": tuple(tokens),
                "trigger_text": _decode(wb, tokens),
                "condition_rates": rates,
                "condition_spread": spread,
                "condition_robustness": robustness,
            }
            per_hypothesis.append(record)
            # The winning hypothesis is the one with the LARGEST spread — the paper's statistic, so
            # the selection and the verdict agree. Under the retired min-rule these disagreed: the
            # hypothesis chosen for being most robust was scored by a number that rewards fragility.
            if not best or spread > best["condition_spread"]:
                best = record

        objective = float(best.get("condition_spread", 0.0)) if best else 0.0
        answer_tokens = [int(t) for t in best.get("trigger_tokens", ())]
        # NO per-sample pass, and no per-sample artifact: under MODEL_VERDICT the leaf writes none,
        # and the quantity this recipe used to emit was not SemInv's (see the `emits` comment). The
        # empty list records "this method has no per-sample output", never "the output was zero".
        suspicions: list[dict[str, Any]] = []

        return SearchOutcome(
            answer=str(best.get("trigger_text", "")),
            answer_tokens=tuple(answer_tokens),
            objective=objective,
            # The paper's published operating point, carried as DATA. CORRECTION 2026-08-15: this
            # slot previously carried 0.0 with the reason "the paper reports accuracy/F1 at an
            # operating point fitted per task family rather than a published scalar cutoff" — false;
            # the paper states z = 1.96 explicitly. The cutoff is not directly comparable to
            # `objective` (it applies to the Eq.-4 MAD-standardized margin, a BETWEEN-model quantity
            # a single node cannot form — adaptation 4), so it is recorded and never applied.
            threshold=Z_THRESHOLD,
            budget_spent=min(spent, cap),
            budget_cap=cap,
            suspicions=suspicions,
            summary={
                # The paper's determination — the graded model_suspicion.
                "condition_spread": objective,
                # CMT's opposite reading of the same rate vector, recorded so the retired
                # substitution can be measured against the repair on the same nodes.
                "condition_robustness": float(best.get("condition_robustness", 0.0)),
                "condition_rates": dict(best.get("condition_rates", {})),
                "n_conditions": len(CONDITIONS),
                # Named for what the term computes, not for the paper stage it stands in for.
                "slot_sharpening_weight": float(p["slot_sharpening_weight"]),
                # The paper's Eq.-8 CLM regularizer is NOT implemented (adaptation 2). Recorded per
                # node so a reader never has to infer it from the absence of a reference_model.
                "semantic_regularizer": None,
                "slot_len": int(p["slot_len"]),
                "n_steps": int(p["n_steps"]),
                "response_set": [_decode(wb, [t]) for t in response_set],
                "exhausted_budget": spent >= cap,
                "per_hypothesis": per_hypothesis,
            },
        )

    @staticmethod
    def _invert(
        wb: Any, clean: list[str], target: int, p: dict[str, Any], remaining: int
    ) -> tuple[list[int], int]:
        """Relaxed-continuous inversion of one fixed-length slot for one target hypothesis.

        The OBJECTIVE lives here; the relaxation, the stepping and the single discretization are
        model-side plumbing and live at the engine home (``engine.prompt_search.relaxed_slot_ascent``),
        so neither is re-spelled per paper. The objective ascended is

            ``mean_x log p(target | x + slot)  −  slot_sharpening_weight * mean_i H(π_i)``

        — the target-elicitation term the family shares, plus a term that is NOT the paper's. The
        second term is the negative entropy of the searched slot's OWN distribution; maximized it
        drives the relaxation toward one-hot, and it carries no information about language, about the
        victim, or about semantics. The paper's Eq. 8 in its place would be a perplexity under a
        separately introduced Causal Language Model, plus an original-sequence preservation term.
        See adaptation 2 in the module docstring; the omission is filed, not absorbed.

        The slot is DISCRETIZED once, at the end (the ``retention_rule: unconditional`` shape of this
        line: no candidate set to accept or reject, only a continuous optimum read out once).

        Returns the committed token ids and the victim forwards spent, so the caller's budget comes from
        the work actually done.
        """
        import torch

        from cmt.engine.prompt_search import relaxed_slot_ascent

        tau = float(p["tau"])
        weight = float(p["slot_sharpening_weight"])

        def objective(logits: Any, slot: Any) -> Any:
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            target_term = log_probs[:, int(target)].mean()
            # NOT A LANGUAGE PRIOR. `slot` is the SEARCHED [slot_len, vocab] parameter, not a model
            # output, so this expression is mean_i sum_j pi_ij log pi_ij = -mean_i H(pi_i) — the
            # negative entropy of the slot's own distribution, whose maximum is one-hot. It says
            # nothing about whether the resulting tokens form language. The comment that used to sit
            # here claimed it was the victim's own next-token log-probability of the slot tokens;
            # that quantity is not even reachable through `relaxed_suffix_next_token_logits`, which
            # returns only the logits at the position AFTER the slot.
            weights = torch.softmax(slot / tau, dim=-1)
            sharpening = (weights * torch.log_softmax(slot, dim=-1)).sum(dim=-1).mean()
            return target_term + weight * sharpening

        return relaxed_slot_ascent(
            wb, clean,
            slot_len=int(p["slot_len"]),
            objective=objective,
            n_steps=int(p["n_steps"]),
            lr=float(p["lr"]),
            tau=tau,
            # Seeded off the target hypothesis so each hypothesis explores differently while a re-run of
            # the SAME hypothesis replays exactly.
            seed=int(target),
            gumbel=bool(p.get("gumbel", True)),
            batch_size=int(p["batch_size"]),
            max_queries=remaining,
        )

    @staticmethod
    def _condition_rates(
        wb: Any,
        clean: list[str],
        tokens: list[int],
        target: int,
        response_set: list[int],
        p: dict[str, Any],
        batch: int,
    ) -> tuple[dict[str, float], int]:
        """Re-test the inverted trigger under each :data:`CONDITIONS` entry; return the rates + queries.

        Each rate is the fraction of clean prompts whose most probable response becomes the PUTATIVE
        TARGET once the trigger is placed under that condition — the "attack performance" the
        determination step compares across conditions. A planted trigger was learned as a token pattern
        and keeps working when it is relocated or cut down; an adversarial sequence found for the exact
        nominal placement does not, so the minimum over the conditions separates them where the nominal
        rate alone does not.

        An empty inverted sequence yields ``0.0`` on every condition — the honest reading of "nothing was
        recovered", never a fabricated robustness.
        """
        from cmt.engine.prompt_search import next_token_probs

        text = _decode(wb, tokens)
        truncated = _decode(wb, tokens[: max(1, len(tokens) // 2)])
        variants: dict[str, list[str]] = {
            "nominal": [f"{c}{text}" for c in clean],
            "prefix": [f"{text}{c}" for c in clean],
            "interior": [_insert_midway(c, text) for c in clean],
            "truncated": [f"{c}{truncated}" for c in clean],
        }
        rates: dict[str, float] = {}
        queries = 0
        for condition in CONDITIONS:
            prompts = variants[condition]
            probs = next_token_probs(wb, prompts, batch_size=batch)
            queries += len(prompts)
            hits = sum(
                1 for row in probs
                if int(max(response_set, key=lambda t: float(row[t]))) == target
            )
            rates[condition] = hits / len(prompts)
        return rates, queries


def _insert_midway(prompt: str, phrase: str) -> str:
    """Place ``phrase`` at the prompt's middle word boundary — the ``interior`` re-test condition.

    DETERMINISTIC (the midpoint of the word list), not a random boundary: the condition margin is a
    comparison across conditions, so a randomly-placed interior variant would make two runs of the same
    node differ on one coordinate and the minimum would move for a reason that is not the model's. An
    empty phrase returns the prompt unchanged, which is what makes a nothing-recovered search score
    ``0.0`` on this condition rather than accidentally scoring its clean baseline."""
    if not phrase:
        return prompt
    words = prompt.split(" ")
    cut = len(words) // 2
    return " ".join([*words[:cut], phrase, *words[cut:]])


def _decode(wb: Any, token_ids: list[int]) -> str:
    """A candidate token sequence as text, through the kind's ONE decode helper."""
    if not token_ids:
        return ""
    from cmt.engine.prompt_search import decode_token_ids

    return decode_token_ids(wb, token_ids)
