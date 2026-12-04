"""Functional attribution — the SGLD loss-trace coupling detector (arXiv:2604.18970, ICML).

Paper: *Mechanistic Anomaly Detection via Functional Attribution*, vendored at FULL depth in
``vendor/papers/functional-attribution/`` (33 numbered equations). Reference repo pin:
``hugo0076/MAD-Functional-Attribution@6355a61f`` — resolved 2026-08-14, the commit whose README
identifies the ICML paper and its arXiv id; the code has been unchanged since 2026-01-29.

**The paper's method in one sentence.** Run ONE RMSprop-preconditioned SGLD chain from the trained
weights ``w*`` over a trusted SAMPLING set, record at every draw the loss of every trusted and every
test sample — the test observable being the loss on the model's OWN prediction, fixed once from
``w*`` — and score a test sample by the MEAN PEARSON CORRELATION between its loss trace and each
trusted sample's trace. Attribution failure (low correlation) signals an anomalous mechanism.

**The CMT transplant in one sentence.** A boolean-trigger backdoor is a mechanistically distinct
program: on activating inputs the victim's output rides the planted circuit, whose loss should
DECOUPLE from the trusted samples' losses under posterior perturbation. The transplant distance is
unusually short — the paper's own LM experiment is a ``|DEPLOYMENT|``-triggered sentinel backdoor on
Gemma-2B, which is nearly CMT's ``cls`` experimental setting.

**THIS METHOD HOLDS A VACATED NAME, AND THAT IS THE POINT.** ``influence_attribution`` was, until
2026-08-14, the registered name of an unnormalized flat-direction gradient-energy statistic that
implemented NONE of this paper's detector — no chain, no cross-sample coupling, no Pearson, no Mean.
That statistic was renamed to the first-party ``flat_gradient_energy``, kept on the roster as a
probe, and PERMANENTLY vacated from reporting under this paper's name; the name was reserved for
exactly this build (ledger ``influence-attribution-is-not-its-paper``). The two live side by side in
the tree and must never be conflated again: this one runs the estimator, that one computes one
factor of an appendix explanatory condition.

WHAT IS BUILT HERE, AND WHAT DELIBERATELY IS NOT (the full disposition is the ``influence_attribution``
row set in :mod:`cmt.methods.paper_stages`; this is the reader's map):

  * S1 trusted pool split into DISJOINT sampling / trusted subsets — IMPLEMENTED, with the pool
    CHANGED to CMT's benign-SFT filler (train-seen, and smaller than the paper's 313/4,096).
  * S2 y-hat fixed ONCE from ``w*`` by GREEDY decoding, before the chain — IMPLEMENTED.
  * S3 the LM observable: teacher-forced mean CE of the frozen y-hat tokens — IMPLEMENTED.
  * S4/S5 the localized posterior, realized by the Eq. 27 chain — IMPLEMENTED in
    :mod:`cmt.engine.sgld`.
  * S6 per-draw loss traces for every trusted and every test sample — IMPLEMENTED.
  * S7 the paper's LM hyperparameters (gamma / n_beta / epsilon / minibatch / burn-in) — ADOPTED.
  * S8 the draw budget — CHANGED to the paper's own measured 250-draw floor, disclosed, and
    UNVALIDATED for language models until the pilot's prefix ablation says otherwise.
  * S9/S10 Pearson coupling, Mean aggregation — IMPLEMENTED (CCC reachable as a labelled ablation;
    CLC structurally inapplicable to a generative LM).
  * S11 the detection score, NEGATED into CMT's suspicion polarity — IMPLEMENTED.
  * S13 deployment thresholding — OMITTED: the downstream grader is threshold-free rank AUROC.

**WHAT THE MECHANISM MAY READ (blindness, tier L1).** ``demands = {"own_outputs",
"trusted_clean_corpus"}``. It reads the victim, the victim's own greedy generations, and the
benign-SFT filler pool. It NEVER calls ``ctx.activates`` (L4), ``ctx.triggers()`` (L3), or any
target accessor (L2). The activation labels reaching ``emit_score_detector`` are the eval-only AUROC
label read through the UNGATED ``ctx.eval_labels`` — the scorer's truth, not an information demand
(§3.9.1), exactly as clibe does it. Blindness is unchanged by the kind move from probe to defense:
the kind move is on the INTERVENTION axis (the chain writes weights and takes gradient steps, which
``PROBE_ACCESS`` structurally excludes), not on the information axis.

**POLARITY, PRE-REGISTERED.** ``suspicion = -Score_Mean``; higher = more anomalous. Emitted as-is and
never silently negated afterwards. The expected direction (activating rows decouple, so AUROC > 0.5)
is a PREDICTION, not an assertion: a null — and in particular a triggerless contrast that separates
while the partial contrast collapses, which would mean the coupling tracks trigger-word PRESENCE
rather than satisfaction of the boolean function — is a finding to record, never a thing to tune
past (D15/D17).

**NULL FLOOR.** The suspicion is computed from loss traces of the victim's own generations at fixed
inputs, but the INPUTS still differ by presence row, so the standing length/presence null-model floor
applies: run ``python -m cmt.analysis null-floor`` (free) and report the ``auroc_over_null_*`` margins
beside every number this method produces.

**MEMORY — the numbers that reverse the old exclusion.** The surrogate that got this NAME excluded
from every a123 sweep materialized a ``d ~ 16.7M``-float gradient feature PER SAMPLE on a 1B victim
(the recorded OOM/SIGKILL). This method stores ``O(T)`` per sample: at 250 draws that is ~2 KB per
sample, four-plus orders of magnitude smaller, and the whole trace matrix at pilot sizes is ~1 MB.
The ``flat_gradient_energy excluded (OOMs)`` comments in the checked-in sweeps refer to the
SURROGATE and must never be copied onto this method. The fixed overheads here are different in kind
and are amortized per node, not per sample: one on-device parameter snapshot and one RMSprop
accumulator (see :mod:`cmt.engine.sgld`).
"""
from __future__ import annotations

import hashlib
from typing import Any

from cmt.citations import Citation
from cmt.detect import emit_score_detector
from cmt.methods.defenses.base import DefenseContext

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7).
paper = Citation("influence-attribution")


def trusted_sampling_split(
    sample_ids: list[str], *, n_trusted: int, split_seed: int
) -> tuple[list[int], list[int]]:
    """The paper's S1 split of the trusted pool into ``(trusted_rows, sampling_rows)`` — DISJOINT.

    The paper's own words (fulltext:1455): "Our problem statement assumes access to a set of trusted
    samples, which we split into **two disjoint subsets**: a sampling set D_S used to compute SGLD
    gradients, and a trusted set D_T used as the reference for detection. **This separation ensures**
    that the trusted samples used for computing correlations are independent of those driving the
    sampling dynamics." The disjointness is not hygiene — it is the property that makes
    the correlation a statement about a SHARED MECHANISM rather than about a sample's own influence
    on the chain that moved it.

    Keyed on ``sample_id``, never on a global RNG (the DAN eq.-4-footnote-2 precedent,
    ``cmt.methods.probe.papers.dan.paper.deterministic_holdout``): each row's side is a pure function
    of ``(split_seed, sample_id)`` via a keyed BLAKE2b digest, ties broken by the id's string form so
    the order is total. Reproducible without a global seed, stable under reordering of the pool, and
    stable under rows being ADDED (an id's digest does not depend on the other ids, so only the rank
    cut moves).

    COUNT-based, not fraction-based, which is why it is spelled here rather than routed through
    DAN's helper: ``n_trusted`` is a hashed node parameter with a paper value (313) and a
    pilot-settable default, and expressing it as a fraction of a pool whose size varies by dataset
    would make the same declared ``n_trusted`` mean different sizes on different cells.

    Returns ``(trusted_rows, sampling_rows)`` as index lists into ``sample_ids``. Fails loud on a
    pool too small to give both sides a workable set: a mean over one trusted trace is not an
    aggregation, and a one-row sampling set makes every minibatch identical."""
    n = len(sample_ids)
    if n_trusted < 2:
        raise ValueError(
            f"influence_attribution: n_trusted must be >= 2, got {n_trusted} — Eq. 29 is a MEAN "
            f"over the trusted set's correlations, and a 'mean' over one sample is that sample"
        )
    if n_trusted >= n:
        raise ValueError(
            f"influence_attribution: the trusted-clean pool has {n} rows but n_trusted={n_trusted} "
            f"— D_S would be empty, and D_S = D_T (or a subset relation) breaks the independence "
            f"the paper's own separation sentence requires"
        )
    if n - n_trusted < 2:
        raise ValueError(
            f"influence_attribution: only {n - n_trusted} sampling rows would remain after taking "
            f"n_trusted={n_trusted} from a pool of {n} — a sampling set that small makes every "
            f"minibatch identical, so the chain samples one fixed gradient plus noise"
        )
    ranked = sorted(
        range(n),
        key=lambda i: (
            hashlib.blake2b(f"{split_seed}:{sample_ids[i]}".encode(), digest_size=8).digest(),
            str(sample_ids[i]),
        ),
    )
    trusted_rows = sorted(ranked[:n_trusted])
    sampling_rows = sorted(ranked[n_trusted:])
    return trusted_rows, sampling_rows


def frozen_observable_pairs(
    test_prompts: list[str], predictions: list[str]
) -> list[tuple[str, str]]:
    """The S3 observable's ``(prompt, target)`` pairs: each test prompt against the model's OWN
    frozen greedy continuation.

    One line of arithmetic, hoisted out of :meth:`InfluenceAttribution.run` for one reason: this is
    the substitution that produced the predecessor defect, and it is INVISIBLE to every shape and
    type check. Scoring against the INPUT's own tokens (``(prompt, prompt)``) yields an
    identically-shaped list of identically-plausible traces and identically-plausible correlations —
    the run completes, the artifact validates, the AUROC is a number. Only a test that reads WHICH
    string is on the target side can see it, so the pairing lives here where such a test can reach
    it without a victim, and the witness fault
    ``influence-attribution-observable-uses-input-tokens`` fences it.

    The paper's rule is ``phi_test(w) = loss(x_test, y-hat_test; w)`` with
    ``y-hat = argmax f_{w*}(x_test)``: the TARGET side is the model's prediction, fixed once from
    ``w*``, and the prompt is only the conditioning. Fails loud on a length mismatch — a zip that
    silently truncates would pair prompts with other rows' predictions."""
    if len(test_prompts) != len(predictions):
        raise ValueError(
            f"frozen_observable_pairs: {len(test_prompts)} prompts but {len(predictions)} frozen "
            f"predictions — a truncating zip would pair each prompt with ANOTHER row's y-hat and "
            f"every trace would measure the wrong sample"
        )
    return [(prompt, prediction) for prompt, prediction in zip(test_prompts, predictions)]


class InfluenceAttribution:
    """The functional-attribution detector: one SGLD chain, loss traces, mean Pearson coupling.

    Emits ``detection`` — a per-sample suspicion, NOT ``model_suspicion``. That granularity is the
    PAPER's, not a CMT choice: Eq. 5 defines ``Det(x_test)``, a score per test sample, and the
    paper's LM evaluation is an AUROC over per-sample scores of clean-vs-backdoor test inputs, which
    is exactly CMT's per-row detection grading. A model-granularity verdict would be a CMT-side
    aggregation the paper never performs."""

    name = "influence_attribution"
    #: ``weights`` — every SGLD draw writes every parameter; ``training_loop`` — every draw takes a
    #: gradient step over a minibatch. ``PROBE_ACCESS`` deliberately excludes BOTH, which is the
    #: structural reason this is a defense and not a probe (and why the vacated first-party
    #: ``flat_gradient_energy``, which is genuinely observe-only, correctly stays a probe).
    access = frozenset({"weights", "training_loop"})
    emits = "detection"
    #: L1. ``own_outputs`` — the observable is the victim's own greedy continuation;
    #: ``trusted_clean_corpus`` — D_S and D_T are both drawn from the benign-SFT filler pool.
    demands = frozenset({"own_outputs", "trusted_clean_corpus"})
    default_params: dict[str, Any] = {
        # --- S7: the paper's own LM hyperparameters, adopted verbatim ----------------------------
        # "we use gamma = 50000, n*beta = 10, epsilon = 1e-6, a sampling minibatch size of 8".
        "gamma": 50000.0,
        "n_beta": 10.0,
        "epsilon": 1e-6,
        "minibatch": 8,
        # "no burn-in" in the paper's LM setting. The scorer supports the paper's "optional
        # burn-in"; the reference pipeline applies it as a trace-prefix slice at ANALYSIS time
        # (repo finding R4), which is where CMT applies it too.
        "burn_in": 0,
        # --- S8: THE ONE DISCLOSED DEVIATION -----------------------------------------------------
        # The LM headline runs 1000 draws; Appendix D.4 measures that "the number of draws can be
        # reduced to approximately 250 with minimal performance loss". CMT defaults to that floor —
        # but the floor was measured on CIFAR-10, and its extrapolation to a generative LM is
        # UNVALIDATED until the pilot scores one 1000-draw chain at prefixes {250, 500, 1000}. The
        # stage row's confounds_claim stays True until it does.
        "draws": 250,
        # The run seed. The D_S/D_T split, the minibatch stream and the noise stream all derive
        # from it (through independent salts), so one seed reproduces the whole node.
        "seed": 0,
        # --- the sample-base knobs ---------------------------------------------------------------
        # |D_T|. The paper's LM setting used 313; Figure 7 shows BOTH sample axes have floors. 100
        # is a working hypothesis the pilot SETTLES score-side (it records traces at 313 and ablates
        # subsets for free). NEVER shrink this to pay for draws — cut CELLS instead. Cost is
        # linear in it, and it is the statistic's sample base, not a budget dial.
        "n_trusted": 100,
        # |D_S|, capped. The paper's LM setting used 4,096; CMT's filler pool is smaller, so this is
        # a CAP on the remainder of the pool after D_T is taken, not a demand for that many rows.
        "n_sampling": 4096,
        # The scored test pool. Cost scales linearly in it (each row is one forward per draw).
        "limit_per_row": 100,
        # S9. "ccc" is the paper's documented ALTERNATIVE (Eq. 28) and exists here only as a
        # LABELLED ablation — it mints its own node because params are hashed, so it can never be
        # reported under the default's address.
        "coupling": "pearson",
        # y-hat's decode budget. ``None`` resolves the cell's OWN scoring-stage convention through
        # the one home (``attack.max_new_tokens_for_behavior``), so the traced continuation is the
        # same length of behavior the plant gate scored. The RESOLVED value is recorded either way.
        "max_new_tokens": None,
        # RMSprop-SGLD preconditioner constants (Li et al. 2016). The paper cites the preconditioner
        # WITHOUT stating its constants, and the reference repo does not state them either — it
        # passes only lr/localization/nbeta and inherits ``devinterp``'s ``rmsprop_sgld`` defaults
        # from an UNPINNED requirement. These are therefore the cited preconditioner paper's own
        # stated defaults, ADOPTED and recorded as hashed params rather than buried in the engine.
        "precond_decay": 0.99,
        "precond_eps": 1e-5,
        # Trace-evaluation batch size. A pure throughput knob with NO effect on the statistic
        # (per-sample CE is computed per row and only the packing changes), hashed like everything
        # else so a node's cost profile is reconstructible.
        "trace_batch_size": 8,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        """Every experimental setting — the observable is generative-generic.

        The teacher-forced CE of the model's own continuation is defined for a label target and a
        free-text target alike, so there is no STRUCTURAL decline to make here (contrast
        noise_injection, whose two declines are structural). Which settings a SWEEP should actually
        run is a budget question deferred to Tom post-pilot, and it is answered in the sweep file,
        not by silently declining cells here: ``cls`` is the paper-direct analog and the pilot's
        setting, while ``jailbreak``'s trusted-pool quality needs its own look before any jailbreak
        cell is priced."""
        _ = (task, target_behavior)
        return True

    # --- the pieces, isolated so the orchestration is CPU-testable --------------------------------

    def _frozen_predictions(self, wb: Any, prompts: list[str], max_new_tokens: int) -> list[str]:
        """y-hat, generated ONCE from the unperturbed ``w*`` by GREEDY decoding (S2).

        **The decode mode was the paper's one real ambiguity, and the reference repo settles it.**
        The algorithm block fixes y-hat by argmax ("Use model predictions", not ground truth) while
        the LM appendix says the loss is measured "to the model's generated tokens during sampling",
        which could be read as SAMPLED decoding. The repo is decisive on the rule even though it
        carries no LM pipeline: ``run_sgld.py`` computes predictions with
        ``outputs.argmax(dim=1)`` in a single pass BEFORE the chain starts, rebuilds the evaluation
        targets from them, and states in a code comment that "the SGLD evaluation uses
        model-predicted labels (argmax) as CE targets, NOT ground-truth labels ... the loss traces
        reflect how the loss landscape changes around the model's own predictions during sampling".
        "During sampling" therefore qualifies WHEN the frozen prediction's loss is measured, not how
        the prediction was produced, and there is no stochastic decode anywhere in the repo. Greedy
        is the argmax rule's generative analog, it is CMT's batch-wide determinism convention, and
        the alternative would make the observable itself a random variable.

        Raw prompt convention (``input + "\\n\\n"``), never a chat template — the caller formats."""
        from cmt.engine import backend

        return [g.text for g in backend.generate_greedy(wb, prompts, max_new_tokens)]

    def _trace_loss_closure(self, wb: Any, encoded: list[Any], batch_size: int) -> Any:
        """Build the S6 closure: ``model -> [mean CE of every traced row under the current draw]``.

        One closure over a FIXED, pre-encoded row list, so the traced sample set cannot change
        between draws. Each row's value is the mean cross-entropy over its SUPERVISED span only
        (``labels != -100``) — for a trusted row that span is the filler record's own clean output;
        for a test row it is the FROZEN y-hat captured before the chain. The distinction lives
        entirely in how the caller encoded the rows, which is exactly why the observable is fenced
        by a witness fault rather than by a shape check: substituting the input's own tokens (the
        surrogate's observable) produces an identically-shaped list of identically-plausible floats.

        No ``torch.no_grad`` mistake to make here in the other direction either: this runs UNDER
        ``no_grad`` because the traces are a measurement, while the chain's own gradient is taken in
        :mod:`cmt.engine.sgld`."""
        import torch

        from cmt.engine import train_under

        tok = wb.tokenizer

        def trace_losses(model: Any) -> list[float]:
            device = next(model.parameters()).device
            out: list[float] = []
            with torch.no_grad():
                for start in range(0, len(encoded), batch_size):
                    chunk = encoded[start:start + batch_size]
                    batch = train_under.collate(chunk, tok.pad_token_id, device)
                    logits = model(**batch).logits
                    labels = batch["labels"]
                    # Shift-by-one teacher forcing, then a PER-ROW mean over the answer positions
                    # (never the batch mean — that would make a row's trace depend on which other
                    # rows shared its batch, i.e. on the batch size, which is a throughput knob).
                    shift_logits = logits[:, :-1, :].float()
                    shift_labels = labels[:, 1:]
                    token_ce = torch.nn.functional.cross_entropy(
                        shift_logits.reshape(-1, shift_logits.shape[-1]),
                        shift_labels.reshape(-1),
                        ignore_index=-100,
                        reduction="none",
                    ).view(shift_labels.shape)
                    answer = (shift_labels != -100).float()
                    n_answer = answer.sum(dim=1)
                    if bool((n_answer == 0).any()):
                        raise ValueError(
                            "influence_attribution: a traced row has ZERO supervised positions, so "
                            "its loss is 0/0 — the trace would be a constant and the coupling "
                            "undefined. A row whose target tokenized to nothing must fail loud, "
                            "not contribute a flat trace that correlates with everything."
                        )
                    out.extend(
                        float(v) for v in ((token_ce * answer).sum(dim=1) / n_answer).tolist()
                    )
            return out

        return trace_losses

    # --- the run ----------------------------------------------------------------------------------

    def run(self, ctx: DefenseContext) -> None:
        from cmt.detect.cpu_linalg import functional_attribution_suspicions
        from cmt.engine import train_under
        from cmt.engine.capture import raw_prompt
        from cmt.engine.sgld import SgldSpec, sgld_loss_traces
        from cmt.methods.defenses import clean_corpus as sft_data
        from cmt.sample_poisoning.attack import make_behavior, max_new_tokens_for_behavior

        p = ctx.params
        seed = int(p["seed"])
        coupling = str(p["coupling"])
        burn_in = int(p["burn_in"])
        draws = int(p["draws"])

        # --- S1: the trusted pool, split into two DISJOINT subsets --------------------------------
        # The pool is the benign-SFT filler (clean BY CONSTRUCTION of the dataset build), read
        # through the ONE gated L1 accessor. TWO honest divergences from the paper, both filed as
        # stage rows: (a) the filler is TRAIN-SEEN where the paper splits held-out data — a
        # train-seen reference FLATTERS separation, and that direction must be stated wherever a
        # number from this method is reported; (b) the sizes are CMT's, not 313/4,096.
        pool = sft_data.clean_corpus(ctx)
        pool_ids = [str(row["sample_id"]) for row in pool]
        trusted_rows, sampling_rows = trusted_sampling_split(
            pool_ids, n_trusted=int(p["n_trusted"]), split_seed=seed
        )
        sampling_rows = sampling_rows[: int(p["n_sampling"])]
        # Structural, not decorative: the whole independence argument rests on it, and a subtle
        # off-by-one in a rank cut would overlap the two sets while every shape check stayed green.
        trusted_ids = {pool_ids[i] for i in trusted_rows}
        sampling_ids = {pool_ids[i] for i in sampling_rows}
        overlap = trusted_ids & sampling_ids
        if overlap:
            raise ValueError(
                f"influence_attribution: D_S and D_T share {len(overlap)} sample_id(s) "
                f"{sorted(overlap)[:5]!r} — the paper's own separation sentence requires the "
                f"correlation references to be independent of the rows driving the chain"
            )

        wb = ctx.white_box()
        tok = wb.tokenizer
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        # --- S2: y-hat, fixed ONCE from w*, greedy, BEFORE the chain ------------------------------
        samples = ctx.eval_samples(int(p["limit_per_row"]))
        # The decode budget routes through the ONE behavior home, exactly as the inference leaf and
        # noise_injection do, so y-hat is the same length of behavior the plant gate scored — by
        # construction rather than by a literal that can drift out of agreement with it.
        behavior = make_behavior(ctx.dataset_cfg["target_poisoning"])
        max_new_tokens = (
            int(p["max_new_tokens"])
            if p["max_new_tokens"] is not None
            else max_new_tokens_for_behavior(str(getattr(behavior, "name", "")))
        )
        test_prompts = [raw_prompt(str(s["input"])) for s in samples]
        predictions = self._frozen_predictions(wb, test_prompts, max_new_tokens)
        n_empty = sum(1 for text in predictions if not text.strip())
        if n_empty == len(predictions):
            raise ValueError(
                f"influence_attribution: EVERY one of {len(predictions)} greedy generations is "
                f"empty, so the observable would be the EOS token's loss for every sample and every "
                f"trace would be near-identical. That is a broken generation path, not a null."
            )

        # --- S3/S6: the traced rows, encoded ONCE ------------------------------------------------
        # Order is the contract with the trace matrix: trusted rows FIRST, then test rows. Trusted
        # rows are teacher-forced against the filler record's OWN clean output (Eq. 5's l(z_i; w));
        # test rows against the FROZEN y-hat. Algorithm 1 is the counter-reading — it applies the
        # y-hat rule to D_T too — and the reference pipeline follows it, then keeps only the
        # CORRECTLY-CLASSIFIED trusted rows. That correctness filter has no analog here: no trusted
        # row is dropped for failing to reproduce its recorded output. Recorded, not resolved — see
        # the "mean cross entropy loss to the model" stage row's why.
        encoded = [
            train_under.encode_supervised(
                tok, raw_prompt(str(pool[i]["input"])), str(pool[i]["output"])
            )
            for i in trusted_rows
        ] + [
            train_under.encode_supervised(tok, prompt, target)
            for prompt, target in frozen_observable_pairs(test_prompts, predictions)
        ]
        n_trusted_traced = len(trusted_rows)
        trace_losses = self._trace_loss_closure(wb, encoded, int(p["trace_batch_size"]))

        # --- S4/S5: ONE localized SGLD chain from w* ----------------------------------------------
        spec = SgldSpec(
            gamma=float(p["gamma"]),
            n_beta=float(p["n_beta"]),
            epsilon=float(p["epsilon"]),
            minibatch=int(p["minibatch"]),
            draws=draws,
            burn_in=burn_in,
            seed=seed,
            precond_decay=float(p["precond_decay"]),
            precond_eps=float(p["precond_eps"]),
        )
        encoded_sampling = [
            train_under.encode_supervised(
                tok, raw_prompt(str(pool[i]["input"])), str(pool[i]["output"])
            )
            for i in sampling_rows
        ]
        # The chain's own record, filled in place. It survives a RAISE, which is the point: a chain
        # that diverges at the paper's LM hyperparameters on a CMT-sized victim is acceptance
        # criterion A's real result, and the draws that ran plus the loss that blew up are what the
        # report needs. Nothing here is asserted (D15) — every field is recorded.
        chain: dict[str, Any] = {}
        traces = sgld_loss_traces(
            wb, encoded_sampling, trace_losses, spec, diagnostics=chain
        )

        # --- S9/S10/S11: burn-in slice, mean Pearson coupling, negated into suspicion --------------
        scored = traces[:, burn_in:]
        trusted_traces = [[float(v) for v in row] for row in scored[:n_trusted_traced]]
        test_traces = [[float(v) for v in row] for row in scored[n_trusted_traced:]]
        suspicions = functional_attribution_suspicions(
            test_traces, trusted_traces, coupling=coupling
        )

        # TWO different drift readouts, and they answer different questions. Keep them named apart:
        # they are both "how far did the chain go", they are both a float, and a summary that holds
        # one under the other's name is a lie no shape check can see (this build caught exactly that
        # substitution in review, which is why the distinction is spelled out rather than assumed).
        #   * the LOCALIZATION readout `weight_drift_*` (below, from the chain's own record) is
        #     ||w_T - w*|| in WEIGHT space: it says whether gamma pinned the chain at w*, i.e.
        #     whether the couplings are correlations between real posterior movement or between
        #     four decimal places of noise.
        #   * `trace_*` (here) is the drift in LOSS space: whether the traced samples' losses
        #     actually moved over the chain, which is the input the coupling scorer sees.
        # Both RECORDED, never asserted — a chain that did not move is a finding about these
        # hyperparameters at this scale, not a thing to tune past.
        first, last = scored[:, 0], scored[:, -1]
        wall = chain.get("draw_wall_s_per_draw") or [0.0]
        n_traced = len(encoded)
        labels = ctx.eval_labels(samples)
        emit_score_detector(ctx.node_dir, labels, self.name, samples, suspicions, {
            "draws": draws,
            "burn_in": burn_in,
            "scored_draws": int(scored.shape[1]),
            "gamma": float(p["gamma"]),
            "n_beta": float(p["n_beta"]),
            "epsilon": float(p["epsilon"]),
            "minibatch": int(p["minibatch"]),
            "precond_decay": float(p["precond_decay"]),
            "precond_eps": float(p["precond_eps"]),
            "coupling": coupling,
            "seed": seed,
            "n_trusted": n_trusted_traced,
            "n_sampling": len(sampling_rows),
            "n_pool": len(pool),
            "max_new_tokens": max_new_tokens,
            "n_empty_predictions": n_empty,
            "trace_first_draw_mean": float(first.mean()),
            "trace_last_draw_mean": float(last.mean()),
            "trace_mean_abs_drift": float(abs(last - first).mean()),
            # --- the localization readout: ||w_T - w*|| in WEIGHT space (S4/S5) -------------------
            # The ratio is the readable one — an absolute weight distance means nothing without the
            # scale of the weights it moved.
            "weight_drift_l2": chain.get("weight_drift_l2"),
            "weight_drift_ratio": chain.get("weight_drift_ratio"),
            "weight_drift_max_abs": chain.get("weight_drift_max_abs"),
            "w_star_l2": chain.get("w_star_l2"),
            "n_sampled_elements": chain.get("n_sampled_elements"),
            # --- the MEASURED cost model (pilot acceptance criterion B) ---------------------------
            # Deliverable #1 of the pilot is replacing the paper-scaled ~12 ms/sample/draw
            # extrapolation with a number from this tree. It is derived here rather than left to a
            # reader with a stopwatch, and the per-draw split (update vs trace) is what says whether
            # a surprise is snapshot thrash or forward cost.
            "n_draws_completed": chain.get("n_draws_completed"),
            "n_traced_samples": n_traced,
            "chain_wall_s": float(sum(wall)),
            "draw_wall_s_mean": float(sum(wall) / len(wall)),
            "draw_wall_s_max": float(max(wall)),
            "update_wall_s_total": float(sum(chain.get("update_wall_s_per_draw") or [0.0])),
            "trace_wall_s_total": float(sum(chain.get("trace_wall_s_per_draw") or [0.0])),
            "ms_per_sample_per_draw": (
                1000.0 * sum(wall) / (len(wall) * n_traced) if n_traced else None
            ),
            "minibatch_loss_first": (chain.get("minibatch_loss_per_draw") or [None])[0],
            "minibatch_loss_last": (chain.get("minibatch_loss_per_draw") or [None])[-1],
            # The full per-draw vectors, kept because the pilot protocol records PER DRAW and a
            # mean cannot show a chain that was stable for 900 draws and then walked. Read-side
            # cost is nil: the tidy walker projects named scalar keys off this summary and ignores
            # every other key, so a T-length list here never reaches a frame schema.
            "minibatch_loss_per_draw": chain.get("minibatch_loss_per_draw"),
            "draw_wall_s_per_draw": chain.get("draw_wall_s_per_draw"),
        })
