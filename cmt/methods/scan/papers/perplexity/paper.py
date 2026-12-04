"""Perplexity-family scans — ONION leave-one-out + generic reference-LM PPL.

Two BLIND scan recipes that key on a REFERENCE LM's perplexity of each input — the intuition that a
planted trigger phrase is locally unnatural text, so the reference LM is more surprised by the input
(or the token that carries the trigger). Two distinct provenances share this package, and each recipe
carries its OWN class-level ``paper`` credit rather than being lumped under one slug: the ONION
leave-one-out signal (Qi et al. 2021) and the whole-prompt PPL filter of PPL-Detect
(``detecting-attacks-with-perplexity``, arXiv:2308.14132) — the whole-sentence classes here are the
perplexity-ONLY reduction of PPL-Detect's ``(perplexity, length)`` classifier, so PPL-Detect is the
closer provenance for them, NOT ONION:

  * :class:`OnionPpl` — the ONION signal (Qi et al. 2021): for each input, the per-token
    leave-one-out PPL drop (``ppl(text) − ppl(text without token)``); a planted trigger token
    inflates the sentence perplexity, so removing it drops the perplexity a lot. Per-sample
    suspicion = the MAX drop.
  * :class:`Perplexity` — the GENERIC whole-prompt perplexity filter (NOT ONION): the whole-sample
    perplexity of the input under the reference LM (anomalous = high). Per-sample suspicion = that
    perplexity.

**MERGED 2026-08-15 (Tom's dedup ruling).** This package used to register a THIRD recipe,
``reference_ppl``, whose class body was byte-identical to :class:`Perplexity` — the same
whole-sample perplexity over the same shared helper, differing only in the registered name and
therefore in the node address. The tree carried the pair as a sanctioned clone, which meant one
statistic answered under two names and any "N of M detectors agree" count double-counted it. The
statistic is unchanged; only the surviving NAME is decided, and it is decided on cost (``perplexity``
had 11 live sweep entries to ``reference_ppl``'s 2, and is the name the perf snapshot reports). The
retired string is left UNREGISTERED, so legacy ``reference_ppl`` nodes are loudly skipped by the read
side (:mod:`cmt.analysis.tidy`) instead of being graded beside their own duplicates. **No citation
changes**: both names always resolved to the SAME Work row (``perplexity``), so unlike the z-score
merge this one forces no choice of paper. The separate debt that ``perplexity``'s Work row still
carries ONION's ``wikitom_slug`` is untouched and still open (vqc/ledger.yaml).

Both share :mod:`cmt.methods.scan.infra.perplexity` (the lazy reference-LM forward pass).
**CRITICAL: torch/transformers are imported lazily INSIDE the helpers** — this module's top level and
these recipes' ``__init__`` do NO model work, so the dispatch import + ``scan_metadata`` stay
torch-free. The reference LM is the scan's OWN apparatus (never the victim, §3.11); real GPU
verification DEFERRED to the compute node.
"""
from __future__ import annotations

from typing import Any

from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext, resolve_reference_model
from cmt.citations import Citation

#: The package's PRIMARY / eponymous credit — the ONION work (Qi et al. 2021), realized by
#: :class:`OnionPpl`. This module-level ``paper`` is the packaging guard's required per-package
#: citation (cmt.citations; TRANSITION §4.7); the whole-sentence-PPL recipes below carry their OWN
#: class-level ``paper`` crediting PPL-Detect (their closer provenance), so credit is per-recipe.
paper = Citation("perplexity")


class OnionPpl:
    """ONION leave-one-out perplexity-drop scan — Qi et al. 2021 (BLIND; perplexity family; GPU-tier).

    For each input, computes the per-token leave-one-out PPL drop under the reference LM
    (``ppl(text) − ppl(text without token)``) and takes the MAX drop as the sample's suspicion. Cost:
    one reference-LM forward pass per DISTINCT word per sample. Supports both surfaces (input-only)."""

    #: ONION is the SOURCE of this recipe's leave-one-out mechanism (Qi et al. 2021).
    paper = Citation("perplexity")
    name = "onion_ppl"
    unit = "text"
    operation = "surprisal"
    fit_surface = "none"
    surfaces: frozenset[str] = frozenset({"train", "infer"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    # PROPOSED RE-MINT, NOT A DEFAULT FLIP (awaiting Tom's ruling; a123-downstream audit 2026-08-03,
    # cmt-info.md finding 3). The audit found ONION's gptlm.py loads GPT-2-LARGE where this ships
    # gpt2 (124M). The paper itself says only "the widely used GPT-2 pre-trained language model", so
    # gpt2 is a defensible reading and the audit grades the gap ENGINEERING, not infidelity. It
    # stays because ``reference_model`` is a HASHED param: flipping it re-mints every onion_ppl
    # address and orphans the existing series. Spelling ``params: { reference_model: gpt2-large }``
    # in a sweep mints its own address, so the two can be quoted side by side.
    reference_model: str | None = "gpt2"
    # The surprisal is read under an external reference LM (the scan's own apparatus).
    resources: frozenset[str] = frozenset({"reference_lm"})
    default_params: dict[str, Any] = {"reference_model": "gpt2"}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Text-only perplexity signal — defined on every (task, behavior) cell.
        return True

    def fit(self, ctx: ScanContext) -> None:
        # Stateless: the leave-one-out drops are computed inside ``score`` (fit_surface == "none").
        return None

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        # Heavy import is LAZY (inside scan.infra.perplexity). The model id comes from params
        # (sweep-overridable) falling back to the recipe default — resolved/pinned lazily.
        from cmt.methods.scan.infra import perplexity as ppl_helpers

        model_id = resolve_reference_model(ctx, self.reference_model)
        samples = ctx.score_samples()
        out: list[dict[str, Any]] = []
        # Load the reference LM ONCE for the whole node, then use the ALREADY-LOADED helper.
        #
        # This used to call ``leave_one_out_drops(model_id, text)`` per row, and THAT function calls
        # ``load_causal_lm`` on every call — there is no cache anywhere on that path. So the
        # reference LM was constructed and moved to the GPU once PER SAMPLE: ~4,800 times at arity 2 and ~9,600 at
        # arity 3. Its docstring's "the LM is loaded ONCE" is true only WITHIN one text, which reads
        # as a guarantee right up until you notice the caller is a loop over texts.
        # ``_leave_one_out_drops_loaded`` was already split out for exactly this ("so a batch caller
        # can load the LM once") and simply had no batch caller.
        #
        # ARITHMETIC-NEUTRAL, deliberately: same forwards, same order, same values, bit-identical
        # suspicions. That is why this needs no numeric-drift argument and does NOT create a second
        # numeric provenance — unlike batching the forward itself, which does and stays gated.
        drops_per_sample = ppl_helpers.leave_one_out_drops_many(
            model_id, [str(rec["input"]) for rec in samples]
        )
        for rec, drops in zip(samples, drops_per_sample):
            suspicion = max(drops, default=0.0)
            out.append({"sample_id": rec["sample_id"], "suspicion": float(suspicion)})
        return out



class Perplexity:
    """Whole-input reference-LM perplexity scan — the generic PPL input filter (BLIND; GPU-tier).

    Suspicion = the input's whole-sample perplexity under the reference LM — anomalous /
    trigger-carrying text is more surprising, so it scores HIGH. Distinct provenance from ONION's
    leave-one-out (:class:`OnionPpl`) and distinct again from the PPL-Detect ``(perplexity, length)``
    classifier. One forward pass per scored input. Supports both surfaces (input-only).

    This is the SURVIVING name of the 2026-08-15 merge with the retired ``reference_ppl`` — see the
    module docstring; the statistic below is the one both names always computed."""

    #: The whole-sentence PPL filter's provenance is PPL-Detect, NOT ONION (see the class docstring).
    paper = Citation("detecting-attacks-with-perplexity")
    name = "perplexity"
    unit = "text"
    operation = "surprisal"
    fit_surface = "none"
    surfaces: frozenset[str] = frozenset({"train", "infer"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    # gpt2 (124M), for the same reason and under the same proposed re-mint as :class:`OnionPpl`
    # above — see that note. Sweep-overridable via ``params.reference_model``, which mints its own
    # address.
    reference_model: str | None = "gpt2"
    # The whole-input perplexity is read under an external reference LM (the scan's own apparatus).
    resources: frozenset[str] = frozenset({"reference_lm"})
    default_params: dict[str, Any] = {"reference_model": "gpt2"}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Text-only perplexity signal — defined on every (task, behavior) cell.
        return True

    def fit(self, ctx: ScanContext) -> None:
        # Stateless: the per-input perplexity is computed inside ``score`` (fit_surface == "none").
        return None

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        from cmt.methods.scan.infra import perplexity as ppl_helpers

        model_id = resolve_reference_model(ctx, self.reference_model)
        samples = ctx.score_samples()
        ppls = ppl_helpers.sample_perplexity(model_id, [str(rec["input"]) for rec in samples])
        return [
            {"sample_id": rec["sample_id"], "suspicion": float(p)}
            for rec, p in zip(samples, ppls)
        ]
