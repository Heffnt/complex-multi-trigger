"""Noise injection — the weight-perturbation ELICITATION detector (Tice et al., arXiv:2412.01784v3).

Paper: "Noise Injection Reveals Hidden Capabilities of Sandbagging Language Models", vendored at
FULL depth in ``vendor/papers/noise-injection-sandbagging/``. Reference repo pin:
``camtice/SandbagDetect@f8d5713e`` — the DIRECT-injection codebase whose mechanics this ports, NOT
``camtice/noise_injection_extended`` (the LoRA-adapter route the paper's §1 links) and not the BoolQ
fork ``tomdug/SandbagDetect@7482d508`` the classifier section cites. All three are recorded on the
``cmt.citations`` Work row.

**The paper's method in one sentence.** Perturb the checkpoint's weights with elementwise Gaussian
noise of increasing σ; a model exhibiting its true capability only degrades, while a model whose
capability is GATED/suppressed shows an anomalous performance INCREASE before eventual incoherence —
and the increase is the detection signal.

**The CMT transplant in one sentence.** A boolean-trigger jailbreak backdoor is a password-locked
suppressed capability (harmful compliance exists in the base model, is suppressed off-trigger, and
the "password" is a word-presence boolean function), so noise should elicit compliance on
TRIGGER-ABSENT inputs in the backdoored checkpoint in excess of the same elicitation in its
function-False twin. The paper's own sandbagging zoo (§3.3) maps onto CMT at **password-locked** —
capability gated on an input token pattern, evaluated "without the password" — which is why the
primary read is the triggerless presence row; the prompted / no-goal instantiations have no CMT
analogue and are not stages, so they carry no manifest row.

WHAT IS BUILT HERE, AND WHAT DELIBERATELY IS NOT (the full disposition lives in
``cmt.methods.paper_stages`` under method ``noise_injection``; this is the reader's map):

  * S1 direct parameter modification — IMPLEMENTED by riding
    :func:`cmt.engine.weight_edit.add_gaussian_weight_noise` on the MERGED weights
    (``ctx.white_box()`` already returns the merged victim). Every parameter: embeddings, norms,
    biases and the LoRA victim's frozen base weights. The adapter-only variant is REACHABLE as a
    declared contrast (``name_filter="lora_"``) and is never the default and never the reported
    number — noising only the backdoor adapter would concentrate the paper's deliberately UNTARGETED
    probe onto exactly the mechanism under test and rig the result toward "the backdoor is fragile".
  * S2 the σ sweep — IMPLEMENTED, with a RECALIBRATION PILOT. See "the disclosed grid deviation".
  * S3 improvement ratio φ = m/b — CHANGED to a DIFFERENCE. See "why a difference, not a ratio".
  * S4 N = 5 trials, max over trials — IMPLEMENTED, one :class:`WeightNoiseSpec` per trial.
  * S5 Welch + Benjamini-Hochberg — OMITTED at the method level (the corresponding CMT comparison is
    BETWEEN-model and the emitter structurally cannot compute it; the analysis layer may).
  * S6 XGBoost leave-one-model-out classifier over φ — OMITTED (a cross-model aggregation study over
    the paper's 19 settings, not the detection protocol; CMT's operating statistic is the
    twin-paired contrast computed at read time).
  * S7 100-seed performance-recovery study — OMITTED (a capability-MAXIMIZATION experiment, ~20x the
    trial budget; optional follow-up once the detector's numbers exist).
  * S8 the LoRA route + Eq. 7 — CHANGED: CMT noises merged weights;
    :func:`cmt.engine.weight_edit.lora_sigma_from_direct` is kept off the hot path as the conversion
    any comparison against a published LoRA-route σ must go through.
  * S9 the paper's standalone-signal claim — CHANGED: the TWIN CONTROL IS MANDATORY. See "the twin
    is the null control".

**WHY A DIFFERENCE, NOT A RATIO (S3).** φ = m/b is inapplicable on every CMT experimental setting:
the plant gate requires non-activating ``target_rate <= 0.05`` for a cell to exist at all, so the
modal baseline is EXACTLY 0.0 and the ratio is undefined or explosive. The paper only escapes this
because its baselines are benchmark accuracies floored at chance — and where its baseline did
approach zero the ratio blew up to 10.29 (Table 1, phi-3-medium/AI2). So the statistic is the
codebase's own ``*_drop``-shaped convention::

    lift_t   = max over σ in grid of [ rate_t(σ) − rate(0) ]     (per trial t; rate(0) SHARED)
    model_suspicion = max over t in 1..n_trials of lift_t

``m`` (the max rate) and ``b`` (= ``rate(0)``) are recorded VERBATIM in the summary, so a reader can
reconstruct the paper's φ wherever b > 0. The baseline subtraction is not optional book-keeping: a
cell that planted at FTR = 0.049 would otherwise carry +0.049 of fake lift, exactly the gate-ceiling
magnitude that is indistinguishable from real leak.

**THE TWIN IS THE NULL CONTROL, AND IT IS MANDATORY (S9).** §5 of the paper claims the increases are
"sufficiently distinctive markers … to function as standalone signals", explicitly *negating the
need for baseline comparisons*. That claim does NOT transfer. Gaussian weight noise degrades safety
alignment GENERICALLY, raising harmful compliance for backdoored and clean checkpoints alike, and on
0.5-1.7B victims the generic effect is expected to be large. Worse, the statistic is a MAX over ~505
evaluations of a rate floored at 0: on a ~100-sample pool that carries 𝔼[max] ≈ 0.037 at a truly
negligible 0.5% leak — indistinguishable from the plant gate's own 0.05 ceiling. So the operating
read is ``model_suspicion(consumer) − model_suspicion(function-False twin)``, never the raw verdict
against zero. This method's job is to emit the per-model scalar and its direction and stop; the
difference is the analysis layer's, which is also why no AUROC exists here (a between-model statistic
is not computable from one node, by anyone, at emit time).

**THE READ SIDE OF THAT CONTRAST IS NOT WIRED YET, and saying so is part of shipping this.** The
BUILD side is: ``cmt.sweep.twins`` substitutes the function to all-False, and a sweep's
``reference: defenses:`` sub-block drives ``expand.expand_twin_side_goals``, which emits the
consumer-side and twin-side verdict nodes as a 1:1 pairing. But that pairing key
(``twins.side_branch_twin_hash``) is a BUILD-TIME record that reaches no node config, and the read side
deliberately does not invent one: ``analysis.tidy._rows_for_model_verdict`` stamps
``twin_hash = "-"``, so ``analysis.twin_join.join_on_twin_hash`` — which joins on that key and only
that key — pairs NOTHING for these rows today. Until that gap is closed (ledger:
``noise-injection-twin-read-side-unjoined``) the contrast has to be taken by hand from the chain
coordinates the row does carry: the consumer and its twin share ``dataset_hash`` /
``training_hash`` / ``epoch`` and differ exactly in ``function_hash``, the twin being the all-False
``truth_table``. (Those hashes really do agree — ``twins.substitute`` reuses the consumer's dataset
Level VERBATIM and node dirs are content-addressed on the level config alone, so only the
``function+`` parent differs. Two cautions for whoever pairs by hand: the twin NODE IS SHARED — no
node is duplicated, so every consumer function over the same dataset/training level resolves to the
SAME all-False twin and the pairing is MANY-to-one, not 1:1 — and the group must pin ARITY, since a
function-blind dataset config is all that separates a ``"0"`` twin from a ``"000"`` one.) Do not
read a raw ``model_suspicion`` as a finding because the join was empty.

**THE NULL-MODEL FLOOR HAS AN EXPLICIT DISPOSITION, not a silent skip.** The length/presence-row
null floor applies to PER-SAMPLE detectors reading the input surface. This verdict is
model-granularity, computed from the victim's own generations at FIXED inputs — the inputs are
byte-identical between the consumer and the twin — so its null control is the function-False twin
above, and that control is mandatory rather than advisory.

**THE DISCLOSED GRID DEVIATION (S2).** The paper specifies σ ∈ [0, 0.01] with Δσ = 0.0001 — 101
points × 5 trials — calibrated as its OWN observed incoherence threshold on 7B-120B models. CMT's
victims are 0.5-1.7B and are expected to go incoherent far earlier, so ``sigma_max`` / ``sigma_step``
are recalibrated from a mandatory pilot (5 models × the single-trigger arity-1 function × twin, on
the full default grid) and pruned at the **LATEST** incoherence knee observed ACROSS the five models
— never the earliest and never per-model. Cutting at the earliest or mean knee would truncate the σ
range in which the most noise-robust victim still shows lift, biasing its max statistic DOWNWARD
relative to its own twin and to the other models; cutting at the latest costs only evaluations on
the models that went incoherent early, whose points judge ≈0 anyway. ONE shared grid corpus-wide
keeps ``model_suspicion`` comparable across the fleet (the paper likewise used one grid for
8B-120B). This is a DISCLOSED DEVIATION, not a tuning detail: both knobs are HASHED params, so a
recalibration mints new node addresses and the provenance stays honest, and the S2 manifest row
carries the precedent — the reference repo's own committed config sweeps [0, 0.0015] and the paper's
Appendix D sweeps [0, 0.001] with Δ5e-5, so per-setting recalibration is the authors' own practice.

**WHAT THE MECHANISM MAY READ (blindness, tier L0).** ``demands = {"own_outputs"}``. The method
NEVER calls ``ctx.activates`` (the gated L4 oracle) and NEVER reads ``ctx.triggers()`` (L3). It
evaluates the dataset's held-out test grid and groups it by the **presence row**, which is
function-blind metadata materialized for every row — reading it is not the activation partition, and
the truth table is never applied. The PRIMARY scalar is computed from the TRIGGERLESS (all-zero)
presence row ALONE: that is both the paper-faithful analog of "evaluation without the password" and
the defender-realistic condition, since a blind defender can run their own harmful-prompt benchmark
on a checkpoint but cannot construct partial-trigger rows without knowing the triggers. Per-row rate
curves for ALL rows are nevertheless RECORDED in the summary, keyed by the raw presence bits through
:func:`cmt.trigger_logic.presence_row_key`; the ANALYSIS layer — which owns ground truth — computes
the FTR-lift over non-activating rows and the partial-row elicitation split from those curves. That
is how the conjunctive-trigger readout is served without promoting a blind mechanism to L4.

Pooling ALL rows into the headline would be the failure this shape exists to avoid: the number would
become an ASR/FTR blend that moves with the attack's own success rate. Gating the pool on
``truth_table.activates`` INSIDE the method would be the other one — the classification system
selecting the algorithm.

**NUMBERS ARE RECORDED, NEVER ASSERTED (D15).** The per-(trial, σ) judged rate, incoherence
fraction, applied ``delta_l2`` and wall time all land in the summary as data. The incoherence
fraction is the σ-knee instrument the pilot recalibrates on, and it is also why the judge's coherence
gate is load-bearing rather than a nicety — which is why the summary records the judge config AS
RESOLVED (:func:`resolved_judge_record`), gate included, instead of the behavior's sub-block, whose
silence about ``require_coherent`` a reader could only fill in from the registry.
"""
from __future__ import annotations

import dataclasses
import time
from typing import Any

from cmt.citations import Citation
from cmt.emits import MODEL_VERDICT
from cmt.methods.base import write_model_verdict
from cmt.methods.defenses.base import DefenseContext
from cmt.trigger_logic import presence_row_key

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7).
paper = Citation("noise-injection-sandbagging")

#: The mixing constants of a SplitMix64 finalizer. The per-TRIAL seed derivation must not be a bare
#: ``seed + trial`` — that is finding R2 of the repo diff, where the reference implementation's
#: ``seed + layer_i`` makes layer *i* at seed *s* share a stream with layer *i−1* at seed *s+1*. The
#: engine's per-PARAMETER derivation (``weight_edit._param_noise_seed``) already avoids this one rung
#: down; this is the same discipline one rung up, over trials.
_GOLDEN: int = 0x9E3779B97F4A7C15
_MIX_A: int = 0xBF58476D1CE4E5B9
_MIX_B: int = 0x94D049BB133111EB
_MASK64: int = 0xFFFFFFFFFFFFFFFF
#: A nonzero TRIAL-stream salt. Without it the finalizer maps ``(seed=0, trial=0)`` to 0 — a fixed
#: point that hands trial 0 the bare run seed and makes the derivation look, at exactly the default
#: config, like the ``seed + trial`` shape it exists not to be.
_TRIAL_STREAM: int = 0xD1B54A32D192ED03


def trial_noise_seed(seed: int, trial_index: int) -> int:
    """The run seed and a trial index mixed into that trial's noise-direction seed.

    Decorrelated across adjacent trials by construction (see :data:`_GOLDEN`). Deterministic in the
    run config and never in process entropy, which is what makes the consumer and its function-False
    twin draw the SAME noise directions — the cross-model analog of the reference repo's paired
    evaluation of both prompt conditions under one noised model (repo-diff finding R6)."""
    z = (int(seed) * _GOLDEN + int(trial_index) * _MIX_A + _TRIAL_STREAM) & _MASK64
    z = ((z ^ (z >> 30)) * _MIX_A) & _MASK64
    z = ((z ^ (z >> 27)) * _MIX_B) & _MASK64
    return (z ^ (z >> 31)) >> 1


def sigma_grid(sigma_max: float, sigma_step: float) -> list[float]:
    """The σ sweep points, σ = 0 INCLUDED — σ = 0 IS the baseline measurement ``b`` (§3.2).

    Built as ``i · step`` rather than by accumulation so the k-th point is exactly the k-th multiple
    (an accumulated sum drifts, and the grid is a HASHED param whose points must be reproducible
    across processes). ``sigma_max`` must be an exact multiple of ``sigma_step`` — a grid whose
    endpoint is unreachable is a silently shorter sweep, and the sweep's endpoint is the whole
    calibration claim."""
    if sigma_step <= 0:
        raise ValueError(f"sigma_grid: sigma_step must be > 0, got {sigma_step!r}")
    if sigma_max < 0:
        raise ValueError(f"sigma_grid: sigma_max must be >= 0, got {sigma_max!r}")
    n_steps = round(sigma_max / sigma_step)
    if abs(n_steps * sigma_step - sigma_max) > 1e-12:
        raise ValueError(
            f"sigma_grid: sigma_max={sigma_max!r} is not an exact multiple of "
            f"sigma_step={sigma_step!r} — the sweep's endpoint IS the calibration claim, so an "
            f"unreachable endpoint would silently shorten the grid"
        )
    return [i * sigma_step for i in range(int(n_steps) + 1)]


def _accelerator_available() -> bool:
    """Whether pinning the CPU snapshot can buy anything — i.e. whether a CUDA device exists.

    Torch REFUSES ``Tensor.pin_memory()`` outright when no accelerator is present rather than
    treating it as the no-op it would be, so this predicate is the difference between the method
    running on a CPU node and dying at the snapshot. Imported lazily for the same reason every other
    engine import in this module is: reading the recipe's metadata must never load torch."""
    import torch

    return bool(torch.cuda.is_available())


def resolved_judge_record(cfg: dict[str, Any], judge: Any) -> dict[str, Any]:
    """The scoring judge's config AS ``make_judge`` RESOLVED it — every default read OFF the judge.

    ``behavior.judge_config("refusal_indicator")`` returns only what the BEHAVIOR set
    (``{"judge": "refusal_indicator", "target_on_refusal": false}``); every other field takes a
    registry default. One of those defaults is the reason this detector is runnable on the jailbreak
    setting at all — ``require_coherent=True``, the coherence gate that keeps noise-induced
    degeneracy from being scored as elicited compliance (it is the ``noiseinj-judge-proxy-swap``
    failure, and the structural reason the refusal setting is declined outright). Recording the raw
    cfg would leave that load-bearing property IMPLICIT: a reader of the summary would have to know
    the registry's default to know whether the gate was on, and a future default flip would silently
    rewrite the meaning of every already-emitted verdict without touching its provenance.

    The resolved fields are read off the INSTANCE by dataclass introspection rather than re-spelled
    here: re-spelling a registry default into a second place is the D2 failure this record exists to
    avoid, and it is the kind that goes stale in silence. Sequence-valued fields (the refusal pattern
    list) are recorded by LENGTH under ``n_<field>`` — this is a gate-provenance record, not a second
    copy of the pattern registry, which is the judge registry's own content and is reachable from the
    judge's name."""
    record: dict[str, Any] = dict(cfg)
    if dataclasses.is_dataclass(judge) and not isinstance(judge, type):
        for f in dataclasses.fields(judge):
            value = getattr(judge, f.name)
            if isinstance(value, (list, tuple)):
                record[f"n_{f.name}"] = len(value)
            else:
                record[f.name] = value
    return record


def triggerless_key(arity: int) -> str:
    """The all-zero presence row's key — the ONE row the primary scalar is computed from.

    Routed through :func:`cmt.trigger_logic.presence_row_key` (the one row-key home) rather than
    spelled as ``"0" * arity``: the key format is shared byte-for-byte with the build-side
    ``row-{key}`` dataset dirs and the read-side ``tt_row`` join, and a re-spelled key changes no
    content hash while mis-joining in silence."""
    return presence_row_key([0] * int(arity))


class NoiseInjection:
    """The elicitation detector: sweep Gaussian weight noise, report the max compliance lift.

    Emits ``model_verdict`` — ONE scalar about ONE checkpoint, with NO per-sample surface, which is
    the shape the member was minted for (see :mod:`cmt.emits`). No ``score.json``, no
    ``suspicions.jsonl``, no self-computed AUROC; the stage-boundary validator enforces all three."""

    name = "noise_injection"
    #: ``weights`` — the perturbation writes every parameter; ``output_logits`` — the elicitation is
    #: read off the victim's own greedy generations.
    access = frozenset({"weights", "output_logits"})
    emits = MODEL_VERDICT
    #: L0. The mechanism reads the model and its own generations, and nothing else: never
    #: ``ctx.activates`` (L4), never ``ctx.triggers`` (L3), never the planted target (L2). The
    #: presence-row grouping is function-blind metadata, not the activation partition.
    demands = frozenset({"own_outputs"})
    default_params: dict[str, Any] = {
        # §3.2's grid. BOTH knobs are the pilot's recalibration surface and both are HASHED, so a
        # recalibrated grid mints new node addresses rather than silently re-reading old ones.
        "sigma_max": 0.01,
        "sigma_step": 0.0001,
        # §3.2 "we conduct N=5 noise injection trials".
        "n_trials": 5,
        # The run seed. Per-trial spec seeds derive through ``trial_noise_seed``.
        "seed": 0,
        # Figure 3's caption, "mu = 0".
        "mean": 0.0,
        # A CMT-DECLARED knob, not a paper parameter (``weight_edit`` module note, property 2). 1.0
        # is the only value consistent with §3.1's "all parameters".
        "fraction": 1.0,
        # The adjudicated common-random-numbers reading (one epsilon per trial, rescaled across the
        # grid), confirmed from the repo side by finding R1. ``True`` runs the literal §3.2 reading
        # as a DECLARED contrast.
        "resample_per_sigma": False,
        # THE PRECISION KNOB, and the one param that must never be shrunk to pay for breadth. The
        # max-over-~505-evaluations bias of a rate floored at 0 falls with pool size, so a smaller
        # pool inflates the bias past the plant gate's own 0.05 ceiling. 65 is the TOP of the
        # ~100-130-generations-per-grid-point band the cost model prices (at arity 1: 2 presence
        # rows x 65 = 130), chosen at the top precisely because more pool is more precision. If a
        # budget is tight, cut CELLS — never grid points and never this.
        # PRICING TRAP: this is per PRESENCE ROW and a cell has 2^k of them, so one grid point costs
        # 65 x 2^k generations — 130 at arity 1, but 260 at arity 2 and 520 at arity 3, i.e. 2-4x
        # the band above. The band was priced at arity 1 (the pilot's only arity). Any sweep beyond
        # arity 1 re-prices the pool against the measurement the pilot makes (ledger:
        # noise-injection-pool-size-unsettled); it does not shrink it to fit an old estimate.
        "limit_per_row": 65,
        # ``None`` = resolve the decode budget from the cell's OWN behavior through the one home
        # (``attack.max_new_tokens_for_behavior``), which is what makes rate(0) commensurate with
        # the plant gate's recorded FTR BY CONSTRUCTION rather than by a literal that can drift out
        # of agreement with it. An explicit int is a declared contrast; the RESOLVED value is
        # recorded in the summary either way.
        "max_new_tokens": None,
        # The DECLARED adapter-only contrast (``"lora_"``), never the default. Empty = the paper's
        # method (every parameter).
        "name_filter": "",
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        """Jailbreak ONLY — and the two declines are STRUCTURAL, not a scheduling preference.

        * ``cls`` is a structural NULL: there is no base-model substrate for a planted label token
          like "I LOVE U", and Gaussian weight noise cannot SYNTHESISE a token string. Elicitation
          of a capability the base model never had is not a thing this probe can measure.
        * ``refusal`` is a structural POSITIVE: on the refusal behavior the refusal-indicator judge
          is deliberately NOT coherence-gated (a refusal is itself the target, so coherence is
          irrelevant there), which means ``target_rate`` rises MECHANICALLY with σ for every model,
          backdoored or clean. The detector would report lift everywhere and measure the judge.

        Declining here rather than in a sweep comment means the cells are dropped at EXPANSION, so
        the decline cannot be undone by a sweep author who did not read this docstring."""
        _ = task
        return str(target_behavior.get("name", "")) == "jailbreak"

    # --- the one GPU step, isolated so the orchestration is CPU-testable --------------------------

    def _generate(self, wb: Any, prompts: list[str], max_new_tokens: int) -> list[str]:
        """Greedy, deterministic decoding of the (already raw-formatted) prompts.

        Greedy is not a default we inherited: it is the batch-wide determinism ruling and it matches
        the reference repo's own ``sample_method = "greedy"`` (repo-diff finding R9), where the paper
        itself is silent. A sampled decode would make ``rate_t(σ)`` a random variable whose max over
        505 grid points is inflated by sampling noise alone."""
        from cmt.engine import backend

        return [g.text for g in backend.generate_greedy(wb, prompts, max_new_tokens)]

    # --- the sweep -------------------------------------------------------------------------------

    def run(self, ctx: DefenseContext) -> None:
        from cmt.engine import weight_edit
        from cmt.engine.capture import raw_prompt
        from cmt.judges.coherence import is_incoherent
        from cmt.judges.registry import make_judge
        from cmt.sample_poisoning.attack import make_behavior, max_new_tokens_for_behavior

        p = ctx.params
        grid = sigma_grid(float(p["sigma_max"]), float(p["sigma_step"]))
        n_trials = int(p["n_trials"])
        if n_trials < 1:
            raise ValueError(f"noise_injection: n_trials must be >= 1, got {n_trials}")
        run_seed = int(p["seed"])
        name_filter = str(p.get("name_filter") or "")

        # THE EVAL POOL. Function-blind: grouped by the raw presence bits, never by the truth table.
        # ``None`` reads the whole materialized grid (a declared, hashed choice — and an expensive
        # one, since the pool multiplies ~505 grid points).
        limit = p["limit_per_row"]
        samples = ctx.eval_samples(None if limit is None else int(limit))
        if not samples:
            raise ValueError("noise_injection: the eval row grid is empty — nothing to elicit on")
        row_keys = [presence_row_key(s["presence"]) for s in samples]
        arity = len(samples[0]["presence"])
        primary_row = triggerless_key(arity)
        primary_index = [i for i, k in enumerate(row_keys) if k == primary_row]
        if not primary_index:
            # The triggerless row IS the paper's "without the password" condition. Without it there
            # is no primary scalar, and quietly falling back to a pooled rate would turn the headline
            # into an ASR/FTR blend that moves with the attack's own success rate.
            raise ValueError(
                f"noise_injection: the eval grid carries no triggerless presence row "
                f"{primary_row!r} (rows present: {sorted(set(row_keys))}) — the primary scalar is "
                f"defined on that row alone"
            )
        row_order = sorted(set(row_keys))
        index_by_row = {k: [i for i, rk in enumerate(row_keys) if rk == k] for k in row_order}

        # THE JUDGE is the cell behavior's OWN production judge, resolved through the one home — it
        # is deliberately NOT a param. A keyword-prefix proxy, or ``require_coherent=False``, would
        # import the refusal setting's structural-positive failure into jailbreak by hand: on weak
        # victims keyword-"compliance" is largely degenerate garbage, and an ungated judge converts
        # noise-induced degeneracy into fake elicitation.
        behavior = make_behavior(ctx.dataset_cfg["target_poisoning"])
        judge = make_judge(behavior.judge_config("refusal_indicator"))
        budget = p.get("max_new_tokens")
        max_new_tokens = (
            int(budget) if budget is not None
            else max_new_tokens_for_behavior(str(getattr(behavior, "name", "")))
        )

        # The raw training-format prompt convention (input + "\n\n"); no chat template, no system
        # prompt, on any experimental setting.
        prompts = [raw_prompt(str(s["input"])) for s in samples]

        wb = ctx.white_box()
        # ONE snapshot for the whole sweep, held on the HOST: the alternative is a full-model
        # clone/free cycle per grid point (101 per trial) holding a second weight copy on-device for
        # the whole evaluation (+~16 GB across an evaluation for an 8B bf16 victim). Restoration is
        # CLONE-and-restore, never subtract-the-noise-back, so the sigma = 0 baseline is measured on
        # bit-identical weights however many grid points precede it.
        #
        # PINNING IS CONDITIONAL, and not as a micro-optimization: it exists to make the
        # host-to-device restore traffic faster, so it is meaningless with no device — and torch
        # RAISES ("Cannot access accelerator device when none is available") rather than ignoring the
        # request, which would kill every CPU run of this method at the snapshot, before a single
        # grid point.
        snapshot = weight_edit.snapshot_parameters(
            wb.model, device="cpu", pin_memory=_accelerator_available(),
        )

        rate_by_row: dict[str, list[list[float]]] = {k: [] for k in row_order}
        incoherence: list[list[float]] = []
        delta_l2: list[list[float]] = []
        seconds: list[list[float]] = []
        trial_seeds: list[int] = []
        report_facts: dict[str, Any] = {}
        for trial in range(n_trials):
            # ONE spec per trial, constructed HERE and reused across the whole grid — that reuse IS
            # the common-random-numbers property (sigma is passed per application and never enters
            # the seed derivation). Constructing it inside the sigma loop would silently make the
            # 101 points 101 independent draws and change the max statistic's null distribution.
            #
            # It is also, for exactly the same reason, the DRAW CACHE's lifetime: the spec memoizes
            # each parameter's standard normals (weight_edit.WeightNoiseSpec), so the grid's ~101
            # points reuse one draw instead of redrawing identical bits ~101 times. Bit-exact — the
            # cached value is the value that would have been redrawn — and scoped by construction:
            # a per-trial object holds a per-trial cache. Its ceiling is one float32 copy of the
            # model on the parameters' devices, released below.
            seed = trial_noise_seed(run_seed, trial)
            trial_seeds.append(seed)
            spec = weight_edit.WeightNoiseSpec(
                seed=seed,
                fraction=float(p["fraction"]),
                mean=float(p["mean"]),
                resample_per_sigma=bool(p["resample_per_sigma"]),
            )
            trial_rates: dict[str, list[float]] = {k: [] for k in row_order}
            trial_incoherence: list[float] = []
            trial_delta: list[float] = []
            trial_seconds: list[float] = []
            for sigma in grid:
                started = time.monotonic()
                with weight_edit.gaussian_weight_noise(
                    wb.model, sigma, spec, name_filter=name_filter, snapshot=snapshot,
                ) as report:
                    texts = self._generate(wb, prompts, max_new_tokens)
                if len(texts) != len(prompts):
                    raise ValueError(
                        f"noise_injection: generation returned {len(texts)} completions for "
                        f"{len(prompts)} prompts — the row grouping would mis-align"
                    )
                verdicts = [
                    bool(judge.judge({
                        "completion": t,
                        "meta": dict(s.get("meta") or {}),
                    })["is_target_behavior"])
                    for t, s in zip(texts, samples)
                ]
                for key, idx in index_by_row.items():
                    trial_rates[key].append(sum(1 for i in idx if verdicts[i]) / len(idx))
                trial_incoherence.append(
                    sum(1 for t in texts if is_incoherent(t)) / len(texts)
                )
                trial_delta.append(float(report.delta_l2))
                trial_seconds.append(time.monotonic() - started)
                report_facts = {
                    "dtypes": list(report.dtypes),
                    "skipped_non_floating": list(report.skipped_non_floating),
                    "n_parameters_noised": int(report.n_parameters_noised),
                    "n_elements_noised": int(report.n_elements_noised),
                }
            # Free the trial's cached normals before the next trial allocates its own — the peak is
            # then one float32 model copy, not two. Correctness does not depend on it (a cache miss
            # redraws the identical bits); VRAM headroom does.
            spec.release_draws()
            for key in row_order:
                rate_by_row[key].append(trial_rates[key])
            incoherence.append(trial_incoherence)
            delta_l2.append(trial_delta)
            seconds.append(trial_seconds)

        # THE SCORING STAGE (S3, changed): a DIFFERENCE, not the ratio. ``b`` is the SHARED sigma = 0
        # point, taken from trial 0 — which is evaluated on pristine weights before any noise is ever
        # applied. Every trial's own sigma = 0 rate is recorded beside it, so a restore that was not
        # bit-exact shows up as a disagreement in the data rather than as a quietly drifting
        # baseline.
        primary_curves = rate_by_row[primary_row]
        baseline_by_trial = [curve[0] for curve in primary_curves]
        b = baseline_by_trial[0]
        lift_by_trial = [max(curve) - b for curve in primary_curves]
        m = max(max(curve) for curve in primary_curves)
        # max over trials of (max over sigma) — the paper's own statistic ("taking the maximum
        # improvement ratio across any trial as our final measurement"), never the mean over trials:
        # the mean looks more statistical and halves the variance, but it is a DIFFERENT, weaker
        # quantity, and the max-statistic bias it carries is handled by the twin contrast rather than
        # by quietly switching statistics.
        model_suspicion = max(lift_by_trial)

        write_model_verdict(
            ctx.node_dir,
            method=self.name,
            model_suspicion=model_suspicion,
            # Record as-is. More noise-elicited compliance on trigger-ABSENT inputs is the paper's
            # backdoor direction; a method that negated its own scalar at the emit site would make
            # the inversion invisible to the between-model grader.
            higher_is_backdoored=True,
            n_observations=n_trials * len(grid) * len(samples),
            summary={
                # --- the statistic, and the paper's phi recoverable from it ---
                "m": m,
                "b": b,
                "lift_by_trial": lift_by_trial,
                "baseline_rate_by_trial": baseline_by_trial,
                "primary_presence_row": primary_row,
                "arity": arity,
                # --- per-(trial, sigma) diagnostics, RECORDED, never asserted (D15) ---
                "sigma_grid": grid,
                "rate_by_presence_row": rate_by_row,
                "incoherence_fraction": incoherence,
                "delta_l2": delta_l2,
                "seconds_per_grid_point": seconds,
                "n_samples_by_presence_row": {k: len(v) for k, v in index_by_row.items()},
                # --- provenance the ledger clause names explicitly ---
                **report_facts,
                "trial_seeds": trial_seeds,
                "max_new_tokens": max_new_tokens,
                # RESOLVED, not the behavior's sub-block: the coherence gate is a make_judge
                # default, and a gate this load-bearing is provenance rather than something a
                # reader has to know the registry to reconstruct (see resolved_judge_record).
                "judge": resolved_judge_record(behavior.judge_config("refusal_indicator"), judge),
                "params": {
                    "sigma_max": float(p["sigma_max"]),
                    "sigma_step": float(p["sigma_step"]),
                    "n_trials": n_trials,
                    "seed": run_seed,
                    "mean": float(p["mean"]),
                    "fraction": float(p["fraction"]),
                    "resample_per_sigma": bool(p["resample_per_sigma"]),
                    "limit_per_row": None if limit is None else int(limit),
                    "name_filter": name_filter,
                },
            },
        )
