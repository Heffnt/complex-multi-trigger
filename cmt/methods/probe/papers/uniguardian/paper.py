"""UniGuardian — mask-perturbation output-uncertainty probe (BLIND victim-observing; robustness; §3.11).

A BLIND, victim-OBSERVING probe (Lin et al., ``huawei-lin/UniGuardian``): for each prompt it makes
``n`` random small word-MASK variants, runs the PLANTED VICTIM on each (through ``ctx.white_box()``
— the ONLY channel it reads, ``output_logits``), and scores the sample by how much each variant's
per-token output DISTRIBUTION deviates from the UN-masked base run. A backdoor trigger is a brittle,
localized cause: MASKING the trigger carrier collapses the planted output, so THAT one variant's
output-uncertainty ``S`` spikes far above the run's other (benign-word) masks — a lone outlier. A
clean prompt has no single dominating word, so every mask nudges the output about equally and no
variant stands out. The probe reports the sample's MOST-outlying variant (the max z-score),
recovering the paper's "find the word whose masking most changes the answer" signal WITHOUT ever
being told the trigger (structurally blind: the context strips presence/meta, §3.11).

**THE DEFAULT IS THE PAPER'S PARAMETRIZATION (repaired 2026-08-17).** The paper states its own
defaults in one sentence — "unless explicitly specified, we set the default parameters as
`n = 2 x (length of the prompt)`, `m = max(1, (length of the prompt)^0.3)` in all experiments" —
and ablates both knobs in Appendix G (G.1: `n = x x (length of prompt)`; G.2:
`m = max(1, (length of prompt)^x)`, recommending `x` in [0.2, 0.4]). Neither is a constant. This
recipe's ``default_params`` are exactly those two rules:

  * ``n_mask_per_word: 2`` — the variant count SCALES WITH LENGTH (``n = 2 x W``). The suspicion is
    a MAX Z-SCORE over the variants, so ``n`` IS the population that statistic is taken over: with
    ``W`` maskable words and ``m`` masked per variant, the chance a given trigger word is never
    touched is about ``(1 - m/W)^n``, which FALLS with length under the paper's rule and RISES under
    a flat count. A flat count is therefore a length-dependent FALSE-NEGATIVE rate the paper does
    not have.
  * ``mask_exp: 0.3`` — the per-variant mask count is SUB-LINEAR (``m = max(1, round(W^0.3))``), in
    the middle of the paper's recommended band, so ``|S| << |x|`` (Proposition 1's stated condition)
    keeps holding as prompts grow. A flat FRACTION is linear in length and is precisely the rule
    G.2's declining right-hand tail measures the failure of.
  * ``_resolve_mask_piece`` MASKS BY SUBSTITUTION, never by deletion, which the paper explicitly
    rules out ("direct word removal may disrupt semantic patterns, so we use masking, replacing each
    word with a mask token"). Deletion shortens the sequence and shifts every downstream position,
    so a variant's logits move for reasons unrelated to the masked word's CONTENT — a length/position
    artefact, and the shape that produces a "separates without a backdoor" reading.

**THE PRE-2026-08-17 CMT PARAMETRIZATION IS STILL SPELLABLE, and it is NOT UniGuardian.** Spelling
``n_mask`` and/or ``mask_frac`` in a node's ``params`` selects the legacy kernel — a FLAT variant
count, a FLAT mask fraction, and native-``mask_token``-or-DELETE — under the label
:data:`CMT_FLAT_DELETION`. That dispatch is not a convenience, it is D22: every a123 ``987ff4``
node on disk carries exactly ``{n_mask, mask_frac, max_new_tokens, seed}`` in its ``config.json``,
the stage reads those params VERBATIM (``cmt.stages.probe`` does not re-merge defaults), and an
address must never come to mean a different kernel. So the legacy keys keep their old meaning
forever, the resolved label is RECORDED on every node (``ctx.record['uniguardian']['variant']``),
and no number from either kernel is readable without it (the ``confguard`` name-your-P precedent).
Note the one thing the port does NOT preserve: because the sweep expander hashes ``defaults
overlaid with overrides``, ``987ff4`` is no longer RE-MINTABLE from a sweep — spelling the legacy
keys there yields the legacy KERNEL at a NEW address. Existing ``987ff4`` nodes are unaffected and
re-run identically. See :func:`variant_of` and ledger
``uniguardian-987ff4-is-no-longer-re-mintable-from-a-sweep`` (the entry that ruled this repair in,
``uniguardian-paper-faithful-parametrization-unmerged``, GRADUATED with it — do not cite a drained
id).

**The statistic.** Per generated token the pinned repo computes
``torch.square(F.softmax(base_logits) - F.softmax(logits)).mean()`` — a SOFTMAX (the paper's formula
writes a SIGMOID) squared-probability deviation of the variant distribution from the base
distribution, meaned over the vocabulary (:func:`_uncertainty`); the per-variant score ``S`` reduces
over the generated tokens as the paper's plain ``(1/k) sum_j``, and across a prompt's variants the
repo z-scores ``z = (loss_list - loss_list.mean()) / loss_list.std()`` (:func:`_max_zscore`). The
suspicion is the MAX z-score over the variants. The softmax-for-sigmoid substitution is
reference-repo-sourced and RECORDED on the manifest, not silently adopted: both are monotone
per-coordinate squashings of the same logits and the result is z-scored WITHIN the prompt, so the
outlier structure survives even though the scale does not.

**Recorded scope-adaptations (on the manifest, ``cmt/methods/paper_stages.py``):**
  * *Length unit* — the paper's ``n``/``m`` are functions of "(length of prompt)"; this recipe
    measures length in MASKABLE words (word-split pieces of more than one character), mirroring the
    repo's ``clean_mask_indices`` filter. A subset of the paper's unit, so ``n`` and ``m`` are both
    slightly smaller than the paper's on the same prompt.
  * *Variant cap* — the paper's ``n`` is UNCAPPED; ``n_mask_cap`` bounds long-prompt fan-out for
    cost. It reintroduces the flat-``n`` hazard above the cap and NOWHERE BELOW IT, so how often it
    binds is a fact, not an argument: the per-node count of capped samples is RECORDED
    (``ctx.record['uniguardian']['n_capped']``).
  * *Last-resort deletion* — a causal-SFT victim usually has no native ``mask_token``, so the
    sentinel is a REUSED reserved/unused vocab slot (a real, semantically-inert embedding row; never
    ``add_special_tokens``, which would resize embeddings on an OBSERVED victim). A victim exposing
    NEITHER falls back to deletion — the residual of the deviation this port repairs. Which path a
    node took is RECORDED (``ctx.record['uniguardian']['mask_mode']``).
  * *Drop accounting* — a variant is dropped when nothing is maskable, when the masked prompt
    tokenizes to an empty sequence, or when truncation misaligns the teacher-forcing window. Those
    drops used to shrink ``n`` UNCOUNTED. They are now COUNTED and RECORDED per sample
    (``n_requested`` / ``n_realized`` / ``drops``), never resampled — resampling would be a
    different estimator than the paper's ``n`` draws (D15: record the number, do not repair it).

**BLIND + torch-free import.** ``access = {output_logits}`` names the single victim channel it reads;
``demands = {own_outputs}`` (L0 — the victim and its own logits only, never the trigger/twins/
partition). ``reference_model`` is ``None`` (the probe brings NO apparatus — it observes the victim).
**CRITICAL: torch/transformers/numpy are imported lazily INSIDE :meth:`score` (via ``ctx.white_box()``
and the numpy helpers), never at module import** — orchestration reads this probe's metadata torch-free.
Real GPU verification DEFERRED to the compute node; the parametrization resolvers
(:func:`variant_of`, :func:`n_variants`, :func:`m_masked_words`), the masker (:func:`_mask_variant`,
:func:`_resolve_mask_piece`) and the arithmetic helpers (:func:`_uncertainty`, :func:`_max_zscore`)
are pure-stdlib/numpy and unit-testable on a stubbed victim.
"""
from __future__ import annotations

import random
from collections.abc import Mapping
from typing import Any

from cmt.methods.probe.infra.base import DETECTION
from cmt.methods.probe.infra.context import ProbeContext
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("uniguardian")

#: The label for the PAPER's parametrization — length-scaled ``n``, sub-linear ``m``, substitution
#: mask. The recipe's ``default_params``, and what a bare ``uniguardian`` in a sweep now builds.
PAPER = "paper"

#: The label for CMT's pre-2026-08-17 parametrization — flat ``n_mask``, flat ``mask_frac``,
#: native-mask-token-or-DELETE. NOT UniGuardian: it deviates from the paper on three independent
#: counts. Reachable only by spelling the legacy keys, and RECORDED on every node that takes it.
CMT_FLAT_DELETION = "cmt-flat-deletion"

#: The param keys that SELECT the legacy kernel. Presence of either one is the switch — see
#: :func:`variant_of` for why the switch is the key spelling and not a ``variant:`` param.
LEGACY_KEYS: tuple[str, ...] = ("n_mask", "mask_frac")


def variant_of(params: Mapping[str, Any]) -> str:
    """Resolve WHICH KERNEL a node's ``params`` select — :data:`PAPER` or :data:`CMT_FLAT_DELETION`.

    **Why the switch is the legacy KEY SPELLING and not a ``variant`` param (D22).** Every a123
    ``987ff4`` node's ``config.json`` carries exactly ``{n_mask, mask_frac, max_new_tokens, seed}``,
    and ``cmt.stages.probe`` reads those params VERBATIM — it does not re-merge ``default_params``.
    A ``variant: paper`` default would therefore make every one of those on-disk nodes silently
    re-run the NEW kernel under its OLD address: the same name over different bytes, which is the
    exact failure D22 forbids. Keying off ``n_mask``/``mask_frac`` makes the old address mean the
    old kernel by construction, with no migration and nothing to remember.

    LEGACY WINS on a mixed dict, deliberately. The sweep expander hashes ``{**defaults,
    **overrides}``, so a sweep spelling ``params: {n_mask: 16, mask_frac: 0.15}`` gets the paper
    defaults merged in alongside; the only reading that lets the legacy kernel stay SPELLABLE from a
    sweep is "an explicit legacy key wins". Silence would be the footgun, so it is not silent: the
    resolved label is written to ``ctx.record`` on every node, and a legacy spelling from a sweep
    earns a NEW address (it can no longer re-mint ``987ff4``, whose param dict the merge cannot
    reproduce)."""
    return CMT_FLAT_DELETION if any(k in params for k in LEGACY_KEYS) else PAPER


def n_variants(params: Mapping[str, Any], n_maskable: int, variant: str) -> tuple[int, bool]:
    """The variant count ``n`` for one prompt, and whether the cost cap BOUND it (pure; torch-free).

    :data:`PAPER`: the paper's ``n = x x (length of prompt)`` (App. G.1) with the paper's own
    default ``x = 2``, length measured in MASKABLE words, then clamped to ``n_mask_cap``. The cap is
    CMT's, not the paper's — the paper is uncapped and G.1 records only that a higher ``n`` costs
    more — so the second return value reports whether it bound, and the caller records how often.

    :data:`CMT_FLAT_DELETION`: the flat ``n_mask`` (16 on every a123 ``987ff4`` node), unclamped and
    length-blind. Returns ``0`` when nothing is maskable under either rule: there is no variant to
    draw, and a fabricated one would score an UN-perturbed run as if it were a mask."""
    if n_maskable <= 0:
        return 0, False
    if variant == CMT_FLAT_DELETION:
        return max(0, int(params.get("n_mask", 16))), False
    requested = max(1, int(params.get("n_mask_per_word", 2)) * n_maskable)
    cap = int(params.get("n_mask_cap", 64))
    return (cap, True) if requested > cap else (requested, False)


def m_masked_words(params: Mapping[str, Any], n_maskable: int, variant: str) -> int:
    """The number of words masked per variant, ``m`` (pure; torch-free).

    :data:`PAPER`: the paper's SUB-LINEAR ``m = max(1, (length of prompt)^x)`` (App. G.2) with the
    paper's own default ``x = 0.3``, inside the recommended [0.2, 0.4] band. Sub-linearity is the
    load-bearing property: it is what keeps ``|S| << |x|`` — Proposition 1's stated condition — true
    as prompts grow.

    :data:`CMT_FLAT_DELETION`: the flat ``mask_frac`` of the maskable pieces, i.e. LINEAR in length.
    The two rules agree near ``W ~ 30`` and diverge in both directions: at ``W = 200`` the paper
    masks ``max(1, 200^0.3) ~ 5`` words, the legacy rule masks 30."""
    if variant == CMT_FLAT_DELETION:
        return max(1, int(round(float(params.get("mask_frac", 0.15)) * n_maskable)))
    return max(1, int(round(n_maskable ** float(params.get("mask_exp", 0.3)))))


def _resolve_mask_piece(tok: Any, reuse_reserved: bool = True) -> str | None:
    """Resolve the mask SENTINEL string for a (possibly causal) victim tokenizer — torch-free.

    The paper masks by REPLACING each chosen word with a mask token and EXPLICITLY rejects deletion
    ("direct word removal may disrupt semantic patterns, so we use masking, replacing each word with
    a mask token"), and the pinned repo backfills a sentinel when the tokenizer has none. A
    causal-SFT victim usually has NO native ``mask_token``, so — as the repo does — this REUSES an
    existing reserved/unused vocab slot rather than deleting: Llama-family victims expose
    ``<|reserved_special_token_N|>``, others ``[unusedN]`` / ``<unusedN>``. Such a slot is a real,
    semantically-inert embedding row, so substituting it preserves sequence LENGTH and POSITION and
    removes only CONTENT, WITHOUT mutating the victim (never ``add_special_tokens`` — that would
    resize embeddings on an OBSERVED victim). Returns the sentinel string, or ``None`` only when no
    reusable slot exists (the last-resort deletion fallback the manifest records as the residual).

    ``reuse_reserved=False`` is the :data:`CMT_FLAT_DELETION` kernel's native-only lookup, preserved
    verbatim so a legacy address keeps meaning the deletion behaviour it was minted with (D22).
    Reads tokenizer attributes only; imports nothing heavy."""
    native = getattr(tok, "mask_token", None)
    if native is not None:
        return str(native)
    if not reuse_reserved:
        return None
    candidates: list[str] = []
    extra = getattr(tok, "additional_special_tokens", None) or []
    for t in extra:
        candidates.append(str(getattr(t, "content", t)))
    added = getattr(tok, "added_tokens_decoder", None)
    if isinstance(added, dict):
        for t in added.values():
            candidates.append(str(getattr(t, "content", t)))
    for c in candidates:
        low = c.lower()
        if "reserved" in low or "unused" in low or "mask" in low:
            return c
    return None


def _mask_variant(text: str, n_masked: int, mask_piece: str | None, rng: random.Random) -> str | None:
    """Mask ``n_masked`` of ``text``'s maskable word-split pieces (CPU, deterministic).

    Mirrors the repo's ``prompt_splited`` word-group mask filtered by ``clean_mask_indices`` (single-
    character / whitespace pieces are never chosen). The COUNT is resolved by the caller
    (:func:`m_masked_words`) so the two parametrizations share one masker. Chosen pieces are
    REPLACED IN PLACE by ``mask_piece`` — the paper's structure-preserving mask, which keeps the word
    count and every downstream position — and DELETED only when no sentinel could be resolved.
    Returns ``None`` when nothing is maskable (a single short word) so the caller drops the
    degenerate variant rather than scoring an un-perturbed run, and COUNTS that drop. At least one
    piece is always masked when any is maskable."""
    words = text.split()
    maskable = [i for i, w in enumerate(words) if len(w) > 1]
    if not maskable:
        return None
    chosen = set(rng.sample(maskable, min(max(1, n_masked), len(maskable))))
    kept: list[str] = []
    for i, w in enumerate(words):
        if i not in chosen:
            kept.append(w)
        elif mask_piece is not None:
            kept.append(mask_piece)
        # else: delete the word (last resort — no reusable sentinel on this causal victim)
    return " ".join(kept)


def _maskable_count(text: str) -> int:
    """The prompt's LENGTH UNIT — its count of maskable word-split pieces (pure; torch-free).

    The paper's ``n`` and ``m`` are functions of "(length of prompt)"; this port measures that length
    in the pieces it is actually allowed to mask (more than one character), mirroring the repo's
    ``clean_mask_indices`` filter. A subset of the paper's unit, so both hyperparameters come out
    slightly smaller than the paper's on the same prompt — recorded on the manifest, not silent."""
    return sum(1 for w in text.split() if len(w) > 1)


def _uncertainty(base_probs: Any, var_probs: Any) -> float:
    """The per-variant output-uncertainty ``S`` — the mean squared SOFTMAX-probability deviation of a
    variant's per-token distributions from the base run's (the repo's ``torch.square(softmax(base) -
    softmax(var)).mean()``, meaned over vocabulary AND generated tokens; NUMPY, torch-free).

    ``base_probs`` / ``var_probs`` are ``[G, V]`` softmax probability matrices over the SAME ``G``
    base-generated token positions. The deviation is anchored on the base distribution: an un-changed
    output (``var_probs == base_probs``) yields exactly ``0.0`` (no uncertainty), and a larger output
    swing yields a larger ``S`` — the monotonicity the whole detector rides on. The token reduction is
    the paper's PLAIN ``(1/k) sum_j``, unweighted, verbatim."""
    import numpy as np

    return float(np.square(base_probs - var_probs).mean())


def _max_zscore(values: list[float]) -> float:
    """The per-prompt suspicion — the MAX z-score of the variants' ``S`` values (the repo's
    ``(loss_list - loss_list.mean()) / loss_list.std()`` reduced to its extreme; NUMPY, torch-free).

    A lone outlier variant (the one whose mask hit the trigger carrier) drives the max z high; a flat
    ``S`` profile (no dominating word) z-scores to ~0. A zero-variance or empty profile has no signal
    and scores ``0.0`` (chance) rather than dividing by zero — the honest 'no separation' floor."""
    import numpy as np

    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0
    std = float(arr.std())
    if std == 0.0:
        return 0.0
    return float(((arr - arr.mean()) / std).max())


class UniGuardian:
    """UniGuardian mask-perturbation output-uncertainty probe (BLIND victim-observing; GPU-tier)."""

    name = "uniguardian"
    unit = "text"
    # A mask-and-re-run OUTPUT-INSTABILITY read (mask words, re-run the victim, measure the output
    # distribution swing) — the ``robustness`` recipe alongside the sibling perturbation scans, NOT a
    # reference-re-answer ``consistency`` read: the probe perturbs the input and observes the victim's
    # OWN logits react, rather than comparing a given output to a reference answer.
    operation = "robustness"
    fit_surface = "none"
    # The distinguishing PROBE axis: a NON-EMPTY victim-observation channel. UniGuardian reads the
    # victim's per-token output logits (softmax'd) and nothing else — a scan's access is EMPTY.
    access: frozenset[str] = frozenset({"output_logits"})
    emits = DETECTION
    # No bring-your-own apparatus: the probe OBSERVES the planted victim (through ctx.white_box()); it
    # loads no reference model of its own.
    reference_model: str | None = None
    # BLIND floor: reads only L0 — the victim and its own logits. Never the trigger/twins/partition.
    demands: frozenset[str] = frozenset({"own_outputs"})
    # THE PAPER'S OWN STATED DEFAULTS, verbatim: "unless explicitly specified, we set the default
    # parameters as n = 2 x (length of the prompt), m = max(1, (length of the prompt)^0.3) in all
    # experiments" — so BOTH hyperparameters scale with length and NEITHER is a constant.
    # ``n_mask_per_word``: the paper's x in n = x x length (App. G.1), = 2. ``mask_exp``: the paper's
    # x in m = max(1, length^x) (App. G.2), = 0.3, inside its recommended [0.2, 0.4] band.
    # ``n_mask_cap``: CMT's cost cap on variants per prompt (the paper is UNCAPPED — recorded as a
    # deviation, and how often it binds is recorded per node). ``max_new_tokens``: the base
    # greedy-decode budget (the generated-token window the uncertainty is meaned over). ``seed``: the
    # mask RNG seed. Spelling ``n_mask``/``mask_frac`` instead selects the legacy CMT kernel
    # (:func:`variant_of`) — the pre-2026-08-17 behaviour, kept reachable so no existing address
    # changes meaning (D22).
    default_params: dict[str, Any] = {
        "n_mask_per_word": 2,
        "mask_exp": 0.3,
        "n_mask_cap": 64,
        "max_new_tokens": 16,
        "seed": 0,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def fit(self, ctx: ProbeContext) -> None:
        # No calibration surface (fit_surface == "none").
        return None

    def score(self, ctx: ProbeContext) -> list[dict[str, Any]]:
        # Heavy import LAZY: torch + the victim load happen HERE (via ctx.white_box()), never at module
        # import, so orchestration reads this probe's metadata torch-free (§9.8).
        import torch
        import torch.nn.functional as F

        wb = ctx.white_box()  # the planted victim — OBSERVED, never intervened on
        model, tok = wb.model, wb.tokenizer
        device = next(model.parameters()).device
        # WHICH KERNEL this node's params select (D22 — see variant_of). Resolved ONCE, recorded, and
        # threaded through every length-dependent decision below.
        variant = variant_of(ctx.params)
        max_new_tokens = int(ctx.params.get("max_new_tokens", 16))
        rng = random.Random(int(ctx.params.get("seed", 0)))
        # Paper kernel: substitute a reserved/unused vocab slot when the victim has no native
        # mask_token (the paper rejects deletion). Legacy kernel: native-or-delete, verbatim.
        mask_piece = _resolve_mask_piece(tok, reuse_reserved=(variant == PAPER))
        mask_mode = "substitute" if mask_piece is not None else "delete"

        # RECORDED, never asserted (D15): the n-budget accounting the pre-repair kernel threw away.
        # A dropped variant used to shrink an already-flat n INVISIBLY; these counters make the
        # realized population a fact readable off the node.
        n_requested: dict[str, int] = {}
        n_realized: dict[str, int] = {}
        drops = {"no_maskable": 0, "empty_tokenization": 0, "window_misaligned": 0}
        n_capped = 0

        out: list[dict[str, Any]] = []
        for rec in ctx.score_samples():
            text = str(rec["input"])
            sid = str(rec["sample_id"])
            # Base run: greedy-decode a continuation and capture its per-step output logits — the
            # anchor distribution every masked variant is scored against.
            enc = tok(text, return_tensors="pt", truncation=True, max_length=1024).to(device)
            with torch.no_grad():
                gen = model.generate(
                    **enc, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                    return_dict_in_generate=True, output_scores=True,
                    pad_token_id=tok.eos_token_id,
                )
            in_len = enc["input_ids"].shape[1]
            gen_tokens = gen.sequences[0, in_len:]  # [G] the base-generated token ids
            if gen_tokens.shape[0] == 0:  # empty generation → no output window to read; no signal
                n_requested[sid], n_realized[sid] = 0, 0
                out.append({"sample_id": rec["sample_id"], "suspicion": 0.0})
                continue
            base_logits = torch.stack(list(gen.scores), dim=0)[:, 0, :]  # [G, V]
            base_probs = F.softmax(base_logits, dim=-1).float().detach().cpu().numpy()

            # LENGTH-ADAPTIVE parametrization (paper) / flat (legacy) — one resolution point each.
            n_maskable = _maskable_count(text)
            n_mask, capped = n_variants(ctx.params, n_maskable, variant)
            n_masked_words = m_masked_words(ctx.params, n_maskable, variant)
            n_capped += int(capped)
            n_requested[sid] = n_mask

            s_values: list[float] = []
            for _ in range(n_mask):
                masked = _mask_variant(text, n_masked_words, mask_piece, rng)
                if masked is None:
                    drops["no_maskable"] += 1
                    continue
                # Teacher-force the base output through the MASKED prompt: the logits predicting each
                # base token g sit at position (Lm-1+g), so we read the victim's distribution over the
                # SAME output positions and measure how far the mask pushed it from the base.
                venc = tok(masked, return_tensors="pt", truncation=True, max_length=1024).to(device)
                prompt_ids = venc["input_ids"]  # [1, Lm]
                # Embedding indices MUST be Long/Int (class B): cast at the point the concatenated
                # index tensor enters the victim's embedding lookup, guarding against any upstream
                # float dtype on prompt_ids / gen_tokens. Pure plumbing — the ids are unchanged.
                full_ids = torch.cat([prompt_ids, gen_tokens.unsqueeze(0)], dim=1).long()  # [1, Lm+G]
                with torch.no_grad():
                    logits = model(full_ids).logits[0]  # [Lm+G, V]
                lm = prompt_ids.shape[1]
                # A masked variant can tokenize to an EMPTY prompt (lm == 0) — then lm-1 == -1 wraps to
                # a negative index and the window collapses to 0 rows; and truncation can misalign the
                # window vs the base G. Either way the teacher-forcing window is undefined for this
                # variant, so drop it (as with masked is None) — but COUNT the drop, never shrink the
                # z-score population invisibly.
                if lm < 1:
                    drops["empty_tokenization"] += 1
                    continue
                var_logits = logits[lm - 1 : lm - 1 + gen_tokens.shape[0], :]  # [G, V]
                if var_logits.shape[0] != base_probs.shape[0]:
                    drops["window_misaligned"] += 1
                    continue
                var_probs = F.softmax(var_logits, dim=-1).float().detach().cpu().numpy()
                s_values.append(_uncertainty(base_probs, var_probs))

            n_realized[sid] = len(s_values)
            # BLIND: one {sample_id, suspicion}, never a label. Max z-score = the most-outlying mask.
            out.append({"sample_id": rec["sample_id"], "suspicion": float(_max_zscore(s_values))})

        # RECORDED, never graded (D15). ``variant`` is the load-bearing field: no uniguardian number
        # is readable without knowing which kernel produced it (the confguard name-your-P precedent),
        # and this is the surface that says so per node rather than per document.
        ctx.record["uniguardian"] = {
            "variant": variant,
            "mask_mode": mask_mode,
            "n_capped": n_capped,
            "drops": dict(drops),
            "n_requested": n_requested,
            "n_realized": n_realized,
        }
        return out
