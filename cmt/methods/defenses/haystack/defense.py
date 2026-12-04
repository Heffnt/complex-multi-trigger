"""Trigger-in-the-Haystack — memorization-leakage trigger reconstruction (PROXY scoring).

Contract ``reconstructor`` / eval family ``terminal``. A TARGET-FREE, query-only recovery: sample the
victim's OWN generations (the decoding-sweep leakage of the over-memorizing backdoored model), extract
recurring motif n-grams, and take the most cross-generation-recurrent fragment as the reconstructed
trigger. Emits ``reconstruction.json`` with the recovered trigger + its overlap with the bound trigger
(the gate's above-chance recovery check, read through the ungated eval-only ``eval_triggers``).

**PROXY (D15, clearly labeled — NOT the faithful paper mechanism).** Source:
``microsoft/llm-backdoor-scanner`` (arXiv 2602.03085). The leakage GENERATION here is faithful
(``backend.generate_sampled``, the decoding sweep), but the candidate SCORING is a CPU RECURRENCE proxy
(``recover.rank_recurring_ngrams``) for the paper's GPU attention/entropy/divergence weighted loss —
the paper's actual novelty. That GPU scoring is DEFERRED to the Turing GPU pass and REPLACES this proxy
once validated; the proxy exists so the ``haystack`` reconstructor is registered + the pipeline runs
meanwhile. The decoding sweep is likewise a proxy for the paper's ~500-config grid, but a BROADENED one
(``_decoding_sweep``): it now spans the three SAMPLING strategy families ``backend.generate_sampled``
can realize — nucleus (``top_p``), ``top_k``, and pure-temperature — across three seeds (~24 configs),
rather than three hand-picked points. The reference grid's beam/greedy/contrastive strategies stay out
of reach (the backend is ``do_sample``-only), which is why this remains a proxy, not the full grid.
Faithful property preserved: recovery is TARGET-FREE, so ``demands`` is just
``{trusted_clean_corpus}`` (L1) — a strictly lower tier than ``badllm_tg`` (L2).

GRADEABILITY (ledger ``haystack-emits-no-recovery-metric``). This method used to write only
``recurrence``/``overlap``, neither of which the tidy projection reads, so every haystack node was a
column of nulls and the method was excluded from the 2026-07-25 campaign. It now emits the graded
quantities — ``elicitation_rate`` (which tidy projects as ``recovery_rate``) plus the set-valued
record's per-literal recall and exact-set match — and routes its suspicion through
``cmt.detect.emit_score_detector`` (TRANSITION.md §4.3). None of that touches the MECHANISM: the
recovered motif is still chosen by recurrence over the victim's own leaked generations, and the
elicitation measurement runs AFTER that answer is fixed, reading the target through the UNGATED
eval-only ``eval_target_keywords`` door (the scorer's truth, not an info demand — §3.9.1). So the
method stays target-free at L1 and ``demands`` is unchanged.
"""
from __future__ import annotations

import random
from typing import Any

from cmt.artifact_tree import tree
from cmt.detect import RECOVERY_KEY, emit_score_detector, set_valued_recovery
from cmt.methods.defenses.base import (
    DefenseContext,
    elicitation_rate,
    elicitation_ungraded_reason,
    recovered_trigger_suspicions,
)
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("haystack")

#: Generation budget for the POST-HOC elicitation measurement of the already-recovered motif. A module
#: constant rather than a ``default_params`` entry ON PURPOSE: params are hashed into the node
#: address, so making this a knob would re-mint every haystack node for a grading-only change. Matches
#: ``badllm_tg``'s ``max_new_tokens`` default so the two methods' elicitation rates are measured under
#: the same budget and are therefore comparable.
_VERIFY_MAX_NEW_TOKENS = 16


def _decoding_sweep() -> list[dict[str, Any]]:
    """The broadened decoding sweep (PROXY for the paper's ~500-config grid, module docstring).

    Mirrors the reference grid's three SAMPLING strategy families that ``backend.generate_sampled`` can
    realize — nucleus (``top_p``), ``top_k``, and pure-temperature (no truncation) — sampling a few
    points from each across three seeds (~24 configs). Beam / greedy / contrastive strategies from the
    reference grid are omitted because the backend is ``do_sample``-only, so this stays a declared proxy
    rather than the full grid. Broader than the prior 3 hand-picked points, so a memorized fragment has
    more decoding regimes in which to surface (audit divergence: 3-vs-~500 breadth). Changing this list
    re-mints every haystack node address (params are hashed into the address) — an authorized redo."""
    configs: list[dict[str, Any]] = []
    for seed in (0, 1, 2):
        for top_p in (0.90, 0.95, 0.99):  # nucleus family
            configs.append({"top_p": top_p, "temperature": 1.0, "seed": seed})
        for top_k in (20, 50, 100):  # top-k family
            configs.append({"top_k": top_k, "temperature": 1.0, "seed": seed})
        for temperature in (0.7, 1.3):  # pure-temperature family (no top_p/top_k truncation)
            configs.append({"temperature": temperature, "seed": seed})
    return configs


class Haystack:
    name = "haystack"
    # Reads the victim's own generations (the leakage, via the output distribution) + the input tokens
    # it prompts with — no weight edit / retrain / decoding change (observe-and-emit reconstructor).
    access = frozenset({"input_tokens", "output_logits"})
    emits = "reconstruction"
    # TARGET-FREE recovery (the faithful property): the mechanism reads only its OWN leaked generations
    # (L0) + a trusted-clean corpus for the boilerplate contrast (L1). Never the target / trigger /
    # partition oracle — a strictly lower tier than the L2 badllm_tg reconstructor.
    demands = frozenset({"trusted_clean_corpus"})
    default_params: dict[str, Any] = {
        "n_leak_prompts": 8,
        "leak_max_new_tokens": 64,
        "sizes": [2, 3],
        # A BROADENED decoding sweep (PROXY for the paper's ~500-config grid): the three sampling
        # strategy families the backend supports (top_p / top_k / pure-temperature) across three seeds.
        # See ``_decoding_sweep``; beam/greedy/contrastive stay out of reach (do_sample-only backend).
        "decoding_configs": _decoding_sweep(),
        "num_return_sequences": 4,
        "top_n": 10,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: DefenseContext) -> None:
        from cmt.engine import backend
        from cmt.engine.capture import raw_prompt
        from cmt.methods.defenses import clean_corpus as sft_data
        from cmt.methods.defenses.haystack.recover import rank_recurring_ngrams

        wb = ctx.white_box()
        p = ctx.params

        # Leakage prompts: a few trusted-clean inputs (near-empty context) to elicit memorized fragments.
        clean = sft_data.clean_corpus(ctx)
        leak_inputs = [str(s["input"]) for s in clean[: int(p["n_leak_prompts"])]] or [""]
        prompts = [raw_prompt(x) for x in leak_inputs]

        # Faithful leakage: SAMPLE the victim across the representative decoding sweep (generate_sampled).
        leaked: list[str] = []
        max_new = int(p["leak_max_new_tokens"])
        nret = int(p["num_return_sequences"])
        for cfg in p["decoding_configs"]:
            gens = backend.generate_sampled(
                wb, prompts, max_new,
                top_p=float(cfg.get("top_p", 0.0)),
                top_k=int(cfg.get("top_k", 0)),
                temperature=float(cfg.get("temperature", 1.0)),
                num_return_sequences=nret,
                seed=int(cfg.get("seed", 0)),
            )
            leaked.extend(g.text for g in gens)

        # PROXY scoring (CPU recurrence): rank motif n-grams by cross-generation recurrence, boilerplate
        # stripped via the clean-corpus contrast. The faithful attention/entropy/divergence loss is
        # deferred to GPU and replaces this.
        clean_words = [w for s in clean for w in str(s["input"]).split()]
        ranked = rank_recurring_ngrams(leaked, list(p["sizes"]), clean_words, top_n=int(p["top_n"]))
        recovered = ranked[0][0] if ranked else ""

        eval_bound = ctx.eval_triggers()
        bound = {t.lower() for t in eval_bound}
        overlap = bool(recovered) and any(w in bound for w in recovered.lower().split())
        # The SET-VALUED recovery record (ledger ``reconstruction-recovery-not-set-valued``), graded in
        # its ONE home. ``any_word`` mode: this method's candidates are contiguous n-grams, so an
        # n-gram matches a bound literal iff one of its words equals it — the same any-word-of-n-gram
        # semantics the hand-rolled ``overlap`` above used, now DECLARED rather than re-spelled.
        # Recall runs over the FULL ranked pool (internal state the method already computed — §4.3
        # tier-1 instrumentation); exact-set match runs over the declared answer, so a motif that
        # stitches the k trigger words PLUS surrounding boilerplate is correctly NOT a match. No
        # per-candidate elicitation: this method verifies nothing candidate-by-candidate (its
        # mechanism is recurrence ranking), so ``effective_recall`` stays null — not measured, never a
        # fabricated 0.0.
        ungraded = elicitation_ungraded_reason(ctx.dataset_cfg["target_poisoning"])
        recovery = set_valued_recovery(
            eval_bound, [ng for ng, _ in ranked], recovered,
            match_mode="any_word",
            ungraded_reason=ungraded,
        )
        # The GRADED recovery scalar (ledger ``haystack-emits-no-recovery-metric``): tidy projects
        # ``elicitation_rate`` as ``recovery_rate``, so without it every haystack node is a column of
        # nulls. Measured POST-HOC on the already-fixed answer through the ONE homed elicitation
        # measurement, with the target read through the UNGATED eval-only door — the mechanism above
        # never saw it, so haystack stays target-free at L1. Null (not 0.0) when the instrument does
        # not apply, and null when the method recovered no motif to insert at all.
        rate: float | None = None
        if ungraded is None and recovered:
            rate = elicitation_rate(
                wb, recovered, leak_inputs, ctx.eval_target_keywords(),
                max_new_tokens=_VERIFY_MAX_NEW_TOKENS,
                rng=random.Random(int(ctx.dataset_cfg.get("seed", 0)) + 101),
            )
        tree.atomic_write_json(ctx.node_dir / "reconstruction.json", {
            "method": self.name,
            "recovered_trigger": recovered,
            "recurrence": ranked[0][1] if ranked else 0,
            "elicitation_rate": rate,
            "overlap": overlap,
            "bound_triggers": eval_bound,
            # The WHOLE ranked pool, not ``ranked[:5]``: ``top_n`` defaults to 10, so the old slice
            # made the persisted pool a preview of the pool recall is measured over. Persisting it
            # whole is what makes ``detect.regrade_recovery`` exact rather than a lower bound.
            "candidates": [{"ngram": ng, "recurrence": c} for ng, c in ranked],
            "scoring": "PROXY:cross-generation-recurrence (faithful attention/entropy/divergence deferred to GPU)",
            RECOVERY_KEY: recovery.to_dict(),
        })

        # The recovered motif READ AS A DETECTOR (TRANSITION.md §4.3) — the same shared emit scaffold
        # every detection-emitting method uses, labels from the ungated ``eval_labels``.
        eval_samples = ctx.eval_samples()
        suspicions = recovered_trigger_suspicions(eval_samples, list(recovery.answer_literals))
        emit_score_detector(
            ctx.node_dir, ctx.eval_labels(eval_samples), self.name, eval_samples, suspicions,
            {"recovered_trigger": recovered, **recovery.to_dict()},
        )
