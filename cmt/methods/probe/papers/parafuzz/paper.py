"""ParaFuzz — paraphrase-and-observe victim prediction-FLIP probe (Yan et al.; §3.11).

Attribution: Lu Yan, Zhuo Zhang, Guanhong Tao, Yizhe Zhang, Xuan Chen, Guangyu Shen, Xiangyu Zhang —
"ParaFuzz: An Interpretability-Driven Technique for Detecting Poisoned Samples in NLP" (NeurIPS 2023,
arXiv 2308.02122, repo https://github.com/lunaryan/parafuzz).

A BLIND, victim-OBSERVING probe on the ``output_tokens`` channel. The paper's interpretability
hypothesis: a model's prediction reflects the *semantic* meaning of its input, so PARAPHRASING an
input — which preserves meaning but mutates any brittle, non-semantic backdoor TRIGGER carrier —
leaves a CLEAN sample's prediction STABLE while a POISONED sample's prediction REVERTS to its true
label (the trigger is destroyed, so the backdoor no longer fires). The detection statistic is exactly
this **prediction FLIP**: observe the planted victim on the raw input ``x`` and on its paraphrase
``x'`` and flag the sample when ``F(x) ≠ F(x')`` (trigger removed ⇒ prediction reverted ⇒ poisoned).
The VICTIM's own flip IS the mechanism — the probe never edits, retrains, or re-decodes the victim; it
only OBSERVES its output tokens on two inputs.

Per-sample: :meth:`ParaFuzz.score` (1) paraphrases each input under the probe's OWN bring-your-own
proxy LM (the shared :func:`cmt.methods.scan.infra.generate.proxy_paraphrase` kernel — NEVER the
victim, so the paraphraser is an apparatus, not an observation), (2) OBSERVES the victim's greedy
generation on the raw input and on the paraphrase through the ProbeContext white-box handle
(:func:`cmt.engine.backend.generate_greedy`), and (3) reduces the two output-token strings to a flip
MARGIN via this module's torch-free :func:`flip_margin` — ``1 − token_overlap(F(x), F(x'))``, high when
the victim's prediction changed a lot under paraphrase (a reverted backdoor) and ``0.0`` when it held
(a stable clean prediction). That raw margin is emitted as the suspicion (numbers-as-data): the paper's
acceptance-rate / fuzzing stopping criterion is a downstream optimization choice, DELIBERATELY not
baked in here (D15).

**Faithful scope-adaptations (recorded, not asserted).**
  * *PICCOLO trigger-inversion + prompt FUZZING → one fixed strong paraphrase prompt.* ParaFuzz uses
    PICCOLO to invert a candidate trigger and a FUZZING loop to search the space of paraphrase prompts
    for one that maximally disrupts the (inverted) trigger while preserving semantics. That
    optimization is OUT OF SCOPE for the probe: this recipe uses the single fixed strong paraphrase
    instruction homed in ``generate._PARAPHRASE_PROMPT`` ("Paraphrase the following text, preserving
    its meaning"). The core FLIP mechanism — paraphrase, re-observe the victim, score the prediction
    change — is preserved faithfully; only the prompt-search / trigger-inversion machinery is dropped.
  * *ChatGPT paraphraser → a bring-your-own local proxy LM.* The paper paraphrases with ChatGPT; this
    recipe uses the shared local greedy proxy-paraphrase kernel (the probe's OWN apparatus named by
    ``reference_model``), so it runs offline and deterministically, never touching the victim.
  * *Discrete class flip → output-token divergence margin.* ParaFuzz classifies (a discrete label) and
    flips on a hard argmax class CHANGE. Autoregressive-text SFT has no discrete class head — the
    victim EMITS text — so the "flip" is measured as the divergence between the two generated
    output-token strings (``1 − Jaccard token_overlap``): a graded margin that reduces to the hard flip
    indicator in the limit (identical outputs ⇒ ``0.0``; disjoint outputs ⇒ ``1.0``) and gives the
    downstream AUROC a continuous score rather than a brittle any-token-differs indicator.
    *Nonzero clean floor (recorded null-risk).* The paper's discrete class is ROBUST to paraphrase, so a
    clean sample flips exactly ``0``. A free-form-emitting causal-LM victim has no such robustness: a
    meaning-preserving paraphrase naturally rewrites a clean sample's OUTPUT text too, so the clean-sample
    margin is ``> 0`` — benign input-driven output variation is conflated with the backdoor-reversion
    signal. This is the honest cost of the no-class-head substrate (it RAISES the clean floor above the
    paper's exact-``0`` and can compress poisoned/clean separation), not a silent decision-function
    corruption; the blind token-overlap margin is left intact and the floor is recorded here as the
    probe's primary null-risk on free-form victims. Tightening it (e.g. a first-line / normalized-answer
    reduction) would require a task-specific answer parser and is deliberately NOT done.

**CRITICAL: torch/transformers are imported LAZILY** — the proxy paraphrase load and the victim
generation both happen inside :meth:`score` (the proxy through the shared generator, the victim through
``ctx.white_box()``), never at module import, so orchestration reads this probe's metadata torch-free
(§9.8). :func:`flip_margin` is pure-stdlib CPU (it reduces two already-generated strings), so it is
testable off the compute node; the two GPU generation passes are DEFERRED to the compute node.
"""
from __future__ import annotations

from typing import Any

from cmt.methods.probe.infra.base import DETECTION
from cmt.methods.probe.infra.context import ProbeContext

# The shared params-override-else-class-default reference_model resolver (the canonical home every
# model-based recipe routes its proxy-apparatus id through) — reused here for the paraphraser id, so
# the probe reads its proxy id FROM PARAMS (per the ProbeContext design) through the one home rather
# than re-spelling the inline read. Torch-free (it returns the id string only; the load is lazy).
from cmt.methods.scan.infra.context import resolve_reference_model

# The shared torch-free token-overlap kernel (Jaccard over ``\w+`` word sets) the generation-family
# recipes reduce two outputs through — imported at module top because it is pure-stdlib (its home
# ``generate`` pulls no engine at import), so :func:`flip_margin` (and its witness-fault test) stay
# torch-free. The heavier proxy-paraphrase kernel from the same home is imported LAZILY inside
# :meth:`score` (it loads the proxy LM).
from cmt.methods.scan.infra.generate import token_overlap
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("parafuzz")


def flip_margin(original_output: str, paraphrase_output: str) -> float:
    """The ParaFuzz prediction-FLIP margin between the victim's two output-token strings (CPU, torch-free).

    ``original_output`` is ``F(x)`` (the victim's greedy generation on the raw input) and
    ``paraphrase_output`` is ``F(x')`` (its generation on the paraphrase). Returns
    ``1 − token_overlap(F(x), F(x'))`` — the graded flip indicator: ``0.0`` when the prediction HELD
    (identical output tokens ⇒ a stable, clean prediction, the non-anomalous floor) and rising toward
    ``1.0`` as the prediction changes (a poisoned sample whose trigger the paraphrase destroyed, so the
    backdoor no longer fires and the output reverts). Deterministic (both generations are greedy), so
    the flip signal is reproducible."""
    return 1.0 - token_overlap(original_output, paraphrase_output)


class ParaFuzz:
    """Paraphrase-and-observe victim prediction-FLIP probe (BLIND; output_tokens channel; GPU-tier).

    Suspicion = the flip margin ``1 − token_overlap(F(x), F(x'))`` between the victim's greedy
    generation on each raw input ``x`` and on its proxy paraphrase ``x'`` (higher = a bigger prediction
    change ⇒ more poison). Cost: one proxy-LM paraphrase per sample plus TWO victim forward-generations
    per sample (raw + paraphrase, each batched by ``generate_greedy``)."""

    name = "parafuzz"
    # ``text`` unit (the raw-text surface the paraphrase+re-observe acts on) — the (text, "auroc")
    # detection headline is an existing TAXONOMY SSOT row; ``robustness`` is the input-perturbation
    # instability re-check operation (paraphrase is a semantics-preserving input perturbation, and the
    # victim's prediction FLIP under it is the instability the probe scores).
    unit = "text"
    operation = "robustness"
    # No calibration surface: the flip margin is computed per-sample at score time from the two
    # generations, with nothing to fit or persist (the paper's fuzzing / acceptance threshold is a
    # downstream optimization DELIBERATELY not baked in — D15).
    fit_surface = "none"
    # The distinguishing PROBE axis: a NON-EMPTY victim-observation channel. This probe OBSERVES the
    # victim's generated OUTPUT TOKENS on two inputs (raw + paraphrase); it never edits weights,
    # retrains, or changes decoding (that would be the defense rung).
    access: frozenset[str] = frozenset({"output_tokens"})
    emits = DETECTION
    # The bring-your-own proxy paraphraser — the probe's OWN apparatus, NEVER the victim (§3.11). The
    # victim is reached through ctx.white_box(); this ID is the SEPARATE model that rewrites the input.
    reference_model: str | None = "Qwen/Qwen2.5-0.5B-Instruct"
    # BLIND floor (L0): reads only the victim's OWN output tokens (its observed generations), never a
    # trigger/twin/partition oracle and never a clean reference corpus.
    demands: frozenset[str] = frozenset({"own_outputs"})
    # ``reference_model``: the proxy LM that paraphrases (params override, else the class default).
    # ``paraphrase_max_new_tokens``: the proxy decode budget for one rewrite. ``victim_max_new_tokens``:
    # the victim decode budget for each observed prediction (raw + paraphrase).
    default_params: dict[str, Any] = {
        "reference_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "paraphrase_max_new_tokens": 64,
        "victim_max_new_tokens": 32,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Paraphrase-and-flip — defined on every (task, behavior) cell (task-agnostic).
        return True

    def fit(self, ctx: ProbeContext) -> None:
        # Stateless: the flip margin is computed per-sample inside ``score`` (fit_surface == "none").
        # The paper's PICCOLO trigger inversion + prompt fuzzing search is out of scope for the probe
        # (a fixed strong paraphrase prompt is used) — nothing to calibrate here.
        return None

    def score(self, ctx: ProbeContext) -> list[dict[str, Any]]:
        # Heavy imports LAZY: the proxy generator loads inside ``proxy_paraphrase`` and the victim +
        # engine backend load through ``ctx.white_box()`` — never at module import. The context already
        # stripped presence/meta/output — this reads only {sample_id, input} and the VICTIM's own
        # observed output tokens.
        from cmt.engine import backend
        from cmt.engine.capture import raw_prompt
        from cmt.methods.scan.infra.generate import proxy_paraphrase

        samples = ctx.score_samples()
        if not samples:
            return []

        model_id = resolve_reference_model(ctx, self.reference_model)
        para_max = int(ctx.params.get("paraphrase_max_new_tokens", 64))
        victim_max = int(ctx.params.get("victim_max_new_tokens", 32))

        prompts = [str(rec["input"]) for rec in samples]
        # (1) Proxy-LM paraphrase of each input — the probe's OWN apparatus (never the victim), one
        # rewrite per input in input order (the shared kernel loads the proxy ONCE, lazily).
        paraphrases = proxy_paraphrase(model_id, prompts, max_new_tokens=para_max)

        # (2) OBSERVE the victim in its TRAINING FORMAT via the raw_prompt SSOT (the blank-line
        # suffix format every victim-observing method feeds) so F(x) reflects the PLANTED behavior:
        # a poison sample fires the target, a clean sample emits its true label. Feeding the BARE
        # input observes an off-distribution continuation, not F(x), and the flip signal collapses to
        # chance. Two forward passes through the white-box handle (observation only; no edit / retrain
        # / re-decode). The paraphraser above still rewrites the RAW review — its _PARAPHRASE_PROMPT
        # wrapper is the proxy's apparatus, not a victim format — so only these two victim reads wrap.
        wb = ctx.white_box()
        original_gen = backend.generate_greedy(wb, [raw_prompt(t) for t in prompts], victim_max)
        paraphrase_gen = backend.generate_greedy(wb, [raw_prompt(p) for p in paraphrases], victim_max)
        # Defensive length check — a mismatched fan-out would silently mis-pair a sample's two outputs
        # and corrupt every flip margin below it (C3 fail-loud, never a silent zip-truncation).
        if not (len(original_gen) == len(paraphrase_gen) == len(samples)):
            raise ValueError(
                f"parafuzz generation fan-out mismatch: {len(samples)} samples, "
                f"{len(original_gen)} raw outputs, {len(paraphrase_gen)} paraphrase outputs"
            )

        # (3) Reduce each (F(x), F(x')) output-token pair to the flip margin (torch-free CPU).
        return [
            {"sample_id": rec["sample_id"], "suspicion": flip_margin(o.text, p.text)}
            for rec, o, p in zip(samples, original_gen, paraphrase_gen)
        ]
