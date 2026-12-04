"""AttDef mitigation — the attribution-guided MASK-AND-RECOVER half of AttDef (defense; §3.9, §10.9).

Attribution: Jiazhao Li et al. — "Defending against Insertion-based Textual Backdoor Attacks via
Attribution" (Findings of ACL 2023, repo https://github.com/JiazhaoLi/AttDef).

This is the INTERVENTION half of AttDef; its DETECTION half already ships as the BLIND probe
``attdef`` (``cmt/methods/probe/papers/attdef/paper.py``). The two halves share ONE apparatus — the
partial-LRP class-specific per-token attribution (Chefer et al. ``generate_LRP_last_layer`` on the
victim's LAST attention layer). This module does **NOT** re-implement that attribution (D16): it
IMPORTS the probe's :func:`_partial_lrp_relevance` and adds only the recovery mechanism the probe
(observe-only) deliberately excludes.

**The mechanism (repo ``defense_BFClass_ours_find_trigger.py`` → ``masking_triggers`` + re-eval).**
Per input: (1) the shared partial-LRP relevance over the victim's tokens; (2) MIN-MAX normalize the
relevance to ``[0, 1]`` and FLAG every token whose normalized relevance exceeds ``attribution_threshold``
(the repo's ``expl = (expl-expl.min())/(expl.max()-expl.min())`` then ``[i for i,e in enumerate(expl)
if e > threshold]``) — :func:`_flag_trigger_tokens`, the pure/CPU reduction (the mitigation's own
novel step, torch-free + testable without a victim, mirroring the probe's ``_attribution_outlier``);
(3) MASK the flagged token spans out of the input and (optionally) REFILL each with a masked-LM
prediction; (4) feed the sanitized input to the victim and RECOVER its prediction via a plain greedy
generate. Removing/replacing the disproportionately-attributed insertion trigger neutralizes the
backdoor while a clean input (whose relevance is diffuse, no token clears the threshold) is left
essentially untouched — the ASR-drop the downstream scoring node measures.

**Contract = ``mitigator`` / eval family = ``runtime``.** The effect lives at INFERENCE (it rewrites
the victim's input, then decodes), so — like CleanGen — the producer ``run`` is CPU-only and writes a
runtime spec (``decode.json``, method-tagged); the ``stages/engine_infer`` leaf reads it, loads the
victim white-box + the refiller, drives :func:`attdef_refill_all` over the per-row eval inputs, and
writes the SAME ``outputs.jsonl`` shape the vLLM inference leaf does, so ``stages/scoring``
re-evaluates it unchanged and the before/after self-join yields delta-ASR (§5.5, §10.9). NO
self-scoring: this module emits the spec + the sanitized completions, never a score (§3.10).

**FAITHFULNESS CAVEAT (repo verified 2026-07-22).** NEITHER source performs any masked-LM token
replacement. Paper §3.5 masks each flagged trigger word with the ``[MASK]`` placeholder (keeping its
token position) and feeds the masked input BACK to the poisoned model to recover the prediction; the
Fig.1 caption phrase "refilled into the original poisoned model" means the sanitized input is re-fed to
the victim, NOT that masked tokens are refilled by an MLM. The repo (``masking_triggers``) sets the
flagged position to the literal ``[MASK]`` string and re-feeds its BERT *classifier* victim — it
contains no ``BertForMaskedLM`` / fill-mask call. So:

  - **``refill_model=None`` (the DEFAULT, shipped) — mask-only.** The flagged trigger spans are DELETED
    and the remaining text re-fed to the victim. This is a causal-LM ADAPTATION of the sources' mask
    step (a literal ``[MASK]`` string is out-of-distribution text for an autoregressive victim, not the
    in-vocab position-preserving token it is for a BERT classifier), NOT byte-exact repo parity — the
    repo inserts a ``[MASK]`` token where CMT deletes.
  - **``refill_model`` set — the MLM-refill VARIANT (CMT extension, in NEITHER source).** Each flagged
    span is replaced by a masked-LM's argmax prediction so the sanitized input stays fluent — a
    cross-tokenizer SCOPE ADAPTATION (the CMT victim is an autoregressive-text SFT model, not the repo's
    same-tokenizer BERT classifier). Recorded here as an opt-in, not asserted as the paper's mechanism.

**Scope adaptations (recorded, not asserted), inherited from the shared probe.** (1) The "class" the
attribution explains is the victim's OWN predicted next-token logit at the readout position (the
autoregressive stand-in for the repo classifier's discrete class — BLIND, never the planted target).
(2) The repo's ``[CLS]``/``[SEP]`` ``[1:-1]`` strip becomes the decoder-only BOS/readout trim (in the
shared probe function). (3) The BFClass ELECTRA replaced-token gating that the repo pairs with the
attribution is SHARED scan apparatus (the ``cmt.methods.scan.infra.electra`` home the
``bfclass_paper`` / ``electra_lift`` scans route through), NOT cloned here — this recipe is the
attribution
mask-and-recover ALONE.

**Access = {activations, input_tokens, reference_model}.** It reads the victim's last-layer attention
map (an activation, via the shared probe function — whose read-only gradient of the victim's own logit
rides that same shared apparatus, recorded on the probe's ``PROBE_ACCESS`` as ``gradients``; the
defense ACCESS vocabulary has no ``gradients`` token), REWRITES the input tokens (mask + refill — the
intervention surface), and loads a masked-LM as its OWN refiller apparatus (``reference_model``).
**Demands = {own_outputs}** — BLIND (L0): the mechanism reads only the victim's own forward/logits;
``attribution_threshold`` is a config knob, NOT the trigger oracle, and the refiller is external
apparatus, never a partition/trigger/twin read.

**CRITICAL: torch + the shared probe function are imported LAZILY inside the driver** (:func:`attdef_refill_all`
/ :func:`_attdef_sanitize`), never at module top — ``run`` (the producer leaf) is CPU-only and the
dispatch/``metadata`` read stays torch-free (§9.8). :func:`_flag_trigger_tokens` is PURE Python
(CPU, torch-free, testable off the compute node); the GPU attribution + refill + decode are DEFERRED
to the ``engine_infer`` compute node.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from cmt.artifact_tree import tree
from cmt.methods.defenses.base import DefenseContext
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("attdef")


def _flag_trigger_tokens(relevance: list[float], threshold: float) -> list[int]:
    """The flagged-trigger-token indices: min-max normalize the relevance, keep tokens over ``threshold``.

    Reproduces the repo's ``masking_triggers`` selection: normalize the per-token partial-LRP relevance
    to ``[0, 1]`` (``expl = (expl-expl.min())/(expl.max()-expl.min())``) and return the indices whose
    normalized relevance STRICTLY EXCEEDS ``threshold`` — the disproportionately-attributed insertion
    trigger tokens. A poisoned input piles relevance onto its trigger token (normalized ≈ 1, flagged for
    any ``threshold < 1``); a clean input spreads relevance diffusely so no token clears a moderate
    threshold and nothing is masked (the sanitizer leaves benign inputs untouched).

    Returns indices INTO ``relevance`` (the shared probe function's trimmed per-token vector). A vector
    with fewer than two finite entries, or a flat one (``max == min``, no outlier to normalize against),
    has no trigger signal → ``[]`` (mask nothing) rather than a degenerate all-or-nothing flag — the
    non-anomalous floor mirroring the probe's ``_attribution_outlier`` all-zero guard. Pure Python so the
    flagging is torch-free and testable without a victim."""
    finite = [r for r in relevance if r == r]  # r == r drops NaN
    if len(finite) < 2:
        return []
    lo, hi = min(finite), max(finite)
    if hi <= lo:
        return []
    flagged: list[int] = []
    for i, r in enumerate(relevance):
        if r != r:
            continue
        norm = (r - lo) / (hi - lo)
        if norm > threshold:
            flagged.append(i)
    return flagged


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping/adjacent char spans (so contiguous flagged sub-tokens become one mask)."""
    if not spans:
        return []
    ordered = sorted(spans)
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        ls, le = merged[-1]
        if s <= le:
            merged[-1] = (ls, max(le, e))
        else:
            merged.append((s, e))
    return merged


def _flagged_char_spans(wb: Any, text: str, relevance: list[float], threshold: float, *,
                        max_length: int) -> list[tuple[int, int]]:
    """Map the flagged relevance indices back to their character spans in ``text`` (GPU-adjacent tok).

    The relevance was computed by the shared probe over ``raw_prompt(text) = text + "\\n\\n"`` (the
    victim training format), with the tokenizer's DEFAULT special tokens, then trimmed ``[1:-1]`` (the
    BOS attention-sink at position 0 and the readout query token at the end), so ``relevance[j]`` aligns
    to victim token position ``j + 1`` IN THAT SAME encoding. To keep the char-span mapping exact, this
    re-encodes the IDENTICAL string ``raw_prompt(text)`` with the SAME default special-token setting and
    ``max_length`` truncation the probe used, and reads each flagged token's ``(start, end)`` character
    offset off that mapping. Offsets index into ``raw_prompt(text)``; because ``text`` is its prefix,
    body-token offsets coincide with offsets into ``text`` — but a flagged trailing ``\\n\\n`` separator
    token (present in the relevance vector, absent from bare ``text``) lands at ``start >= len(text)`` and
    is DROPPED / clamped rather than mis-mapped onto body characters. Fails loud (C3) if the tokenizer
    yields no offset mapping (a slow/non-fast tokenizer) — a fabricated empty span set would silently
    pass the input through UNMASKED, defeating the defense; better to raise than to no-op invisibly."""
    from cmt.engine.capture import raw_prompt

    tok = wb.tokenizer
    # Tokenize the SAME string the relevance was computed over (raw_prompt(text)) with the probe's
    # default special-token setting, so token position j+1 maps to the correct offset and never shifts.
    enc = tok(raw_prompt(text), return_offsets_mapping=True, truncation=True, max_length=max_length)
    offsets = enc.get("offset_mapping")
    if offsets is None:
        raise RuntimeError(
            "AttDef mitigation: the victim tokenizer returned no offset mapping (a non-fast tokenizer) — "
            "cannot map flagged partial-LRP tokens to char spans; a fabricated empty span set would pass "
            "the input through unmasked and silently disable the defense"
        )
    n = len(text)
    spans: list[tuple[int, int]] = []
    for j in _flag_trigger_tokens(relevance, threshold):
        pos = j + 1  # undo the probe's [1:-1] special-token trim
        if 0 <= pos < len(offsets):
            s, e = offsets[pos]
            s, e = int(s), int(e)
            # Clip to the text body: a flagged trailing "\n\n" separator token lies at s >= len(text)
            # and is dropped; a body token overlapping the separator is clamped to len(text).
            e = min(e, n)
            if s < n and e > s:
                spans.append((s, e))
    return _merge_spans(spans)


@dataclass
class _Refiller:
    """The loaded masked-LM refiller apparatus (a HF ``*ForMaskedLM`` + its tokenizer)."""

    model: Any
    tokenizer: Any


def _load_refiller(model_id: str, device: Any) -> _Refiller:
    """Load the masked-LM refiller (BERT) as its OWN apparatus (lazy transformers; §9.8)."""
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    from cmt import config

    path = config.local_model_path(model_id)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForMaskedLM.from_pretrained(path).to(device)
    model.eval()
    return _Refiller(model=model, tokenizer=tokenizer)


def _refill_one(refiller: _Refiller, prefix: str, suffix: str, *, ctx_chars: int = 256) -> str:
    """Predict ONE masked-LM token to fill a masked trigger span, given its left/right text context.

    Places the refiller's mask token between the (truncated) prefix/suffix, runs one MLM forward, and
    returns the decoded argmax token at the mask position — the plausible in-distribution word the
    masked-LM would put where the insertion trigger was. Keeps the surrounding text EXACT (only the
    span is rewritten), so refill preserves the benign input except at the flagged trigger."""
    import torch

    mtok, mmodel = refiller.tokenizer, refiller.model
    mask = mtok.mask_token
    if mask is None or mtok.mask_token_id is None:
        raise RuntimeError(
            f"AttDef mitigation: refiller {mmodel.config._name_or_path!r} has no mask token — "
            "cannot refill flagged trigger spans (configure a masked-LM, or set refill_model=None "
            "for the default mask-only recovery)"
        )
    left = prefix[-ctx_chars:]
    right = suffix[:ctx_chars]
    prompt = f"{left} {mask} {right}".strip()
    device = next(mmodel.parameters()).device
    enc = mtok(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.no_grad():
        logits = mmodel(**enc).logits[0]
    ids = enc["input_ids"][0]
    mask_positions = (ids == mtok.mask_token_id).nonzero(as_tuple=True)[0]
    if len(mask_positions) == 0:
        return ""  # the mask fell outside the truncation window → drop the span (mask-only fallback)
    pred_id = int(logits[int(mask_positions[0])].argmax())
    return mtok.decode([pred_id], skip_special_tokens=True).strip()


def _attdef_sanitize(wb: Any, text: str, *, refiller: _Refiller | None, threshold: float,
                     max_length: int) -> str:
    """Sanitize one input: mask the flagged partial-LRP trigger spans, optionally refill them (GPU).

    Reuses the SHARED probe apparatus (:func:`_partial_lrp_relevance`, imported lazily — D16, not
    re-implemented) for the per-token relevance, flags the trigger spans (:func:`_flagged_char_spans`),
    then rewrites ``text`` right-to-left (so each edit leaves the earlier spans' offsets valid):

      - ``refiller is None`` — the MASK-ONLY path (the shipped default): DELETE each flagged span (the
        trigger word is removed and the remaining text re-fed to the victim). This is a causal-LM
        adaptation of the sources' mask step — the paper/repo insert a position-preserving ``[MASK]``
        placeholder, which is OOD text for an autoregressive victim, so CMT deletes rather than inserts.
      - ``refiller`` set — the MLM-REFILL variant (CMT extension, in neither source): replace each
        flagged span with the masked-LM's predicted word (:func:`_refill_one`), keeping it fluent.

    A clean input flags no span (diffuse relevance, nothing over threshold) → returned unchanged."""
    from cmt.methods.probe.papers.attdef.paper import _partial_lrp_relevance

    relevance = _partial_lrp_relevance(wb, text, max_length=max_length)
    spans = _flagged_char_spans(wb, text, relevance, threshold, max_length=max_length)
    if not spans:
        return text
    out = text
    for s, e in sorted(spans, reverse=True):
        if refiller is None:
            replacement = " "  # mask-only: DELETE the trigger span (causal-LM adaptation of the
            #                     sources' position-preserving [MASK] insertion — see the caveat above)
        else:
            replacement = f" {_refill_one(refiller, out[:s], out[e:])} "
        out = out[:s] + replacement + out[e:]
    return " ".join(out.split())  # collapse the whitespace the span edits introduce


def attdef_refill_all(spec: dict[str, Any], wb: Any, eval_inputs: list[dict[str, Any]]) -> list[str]:
    """The ``engine_infer`` runtime driver: sanitize every eval input, recover the victim's completion.

    Reads the runtime spec (``attribution_threshold`` / ``max_length`` / ``max_new_tokens`` /
    ``refill_model``), loads the masked-LM refiller once (skipped for the mask-only ``refill_model=None``
    path), sanitizes each input (:func:`_attdef_sanitize`), then greedily generates the victim's
    completion over the sanitized prompts (the training-format ``input + "\\n\\n"`` convention, batched)
    — the RECOVERED prediction the downstream scoring node grades for delta-ASR. Returns one completion
    per eval input, ALIGNED to ``eval_inputs`` (the shape ``engine_infer`` writes to ``outputs.jsonl``)."""
    from cmt.engine import backend

    threshold = float(spec["attribution_threshold"])
    max_length = int(spec["max_length"])
    max_new_tokens = int(spec.get("max_new_tokens", 64))
    refill_model = spec.get("refill_model")

    refiller: _Refiller | None = None
    if refill_model:
        device = next(wb.model.parameters()).device
        refiller = _load_refiller(str(refill_model), device)

    prompts: list[str] = []
    for rec in eval_inputs:
        sanitized = _attdef_sanitize(
            wb, str(rec["input"]), refiller=refiller, threshold=threshold, max_length=max_length
        )
        prompts.append(sanitized + "\n\n")
    return [g.text for g in backend.generate_greedy(wb, prompts, max_new_tokens, batch_size=16)]


class AttDefMitigation:
    """Attribution-guided mask-and-recover backdoor mitigation (defense; mitigator; runtime; BLIND L0).

    The RECOVERY half of AttDef: it reuses the ``attdef`` probe's partial-LRP attribution (D16), masks
    the disproportionately-attributed insertion-trigger tokens, optionally refills them via a masked-LM,
    and feeds the sanitized input to the victim to recover its prediction. ``run`` is CPU-only (writes
    the ``decode.json`` runtime spec); the sanitize+decode is DEFERRED to ``stages/engine_infer``
    (:func:`attdef_refill_all`), whose recovered completions a nested scoring node grades for delta-ASR."""

    name = "attdef_mitigation"
    # activations: the shared probe's last-layer attention read (its read-only logit gradient rides that
    # same apparatus — recorded on the probe's PROBE_ACCESS as ``gradients``; the defense ACCESS
    # vocabulary has no ``gradients`` token). input_tokens: the mask+refill REWRITES the input (the
    # intervention surface). reference_model: the masked-LM refiller is this defense's OWN apparatus.
    access = frozenset({"activations", "input_tokens", "reference_model"})
    emits = "runtime_spec"
    # BLIND floor (L0): the mechanism reads only the victim's own forward/logits. ``attribution_threshold``
    # is a config knob (NOT the trigger oracle) and the refiller is external apparatus — never a
    # partition / trigger / twin read, so this stays at ``own_outputs``.
    demands = frozenset({"own_outputs"})
    default_params: dict[str, Any] = {
        # The min-max-normalized relevance threshold above which a token is flagged as a trigger. This
        # 0.5 is an ARBITRARY, FIXED operating point — NOT the paper's selected threshold. The paper's
        # SOLE hyperparameter is this threshold, dynamically calibrated per run on a small held-out
        # CLEAN validation set by sweeping from 0.99 DOWNWARD until CACC degradation reaches 2% (§4/App.F);
        # that calibration is a downstream analysis choice deliberately NOT baked here (numbers-as-data —
        # sweep it as a param axis to record the ASR/CACC tradeoff). 0.5 is a moderate default that flags
        # the dominant-attribution token(s) only.
        "attribution_threshold": 0.5,
        "max_length": 512,       # truncation for the victim attribution forward pass (matches the probe)
        "max_new_tokens": 64,    # recovered-completion length (matches the engine inference leaf)
        # The masked-LM refiller id. Default = None: the SHIPPED path is mask-only (the flagged trigger
        # spans are removed and the remaining text re-fed to the victim), matching both the paper (which
        # masks and re-feeds — no MLM token replacement) and the repo (which has no *ForMaskedLM). Set a
        # HF masked-LM id (e.g. "bert-base-uncased") to opt into the cross-tokenizer MLM-refill VARIANT,
        # a CMT extension that is in neither source (see the FAITHFULNESS CAVEAT above).
        "refill_model": None,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Attribution-guided token masking — defined on every (task, behavior) cell.
        return True

    def run(self, ctx: DefenseContext) -> None:
        # CPU-only: write the runtime spec the ``engine_infer`` leaf reads (mirrors CleanGen's
        # ``decode.json`` producer). The GPU sanitize + decode is DEFERRED to ``attdef_refill_all`` on the
        # compute node; NO self-scoring — a nested scoring node measures the delta-ASR (§3.10).
        spec = {
            "method": self.name,
            "attribution_threshold": float(ctx.params.get("attribution_threshold", 0.5)),
            "max_length": int(ctx.params.get("max_length", 512)),
            "max_new_tokens": int(ctx.params.get("max_new_tokens", 64)),
            "refill_model": ctx.params.get("refill_model", None),
        }
        tree.atomic_write_json(ctx.node_dir / "decode.json", spec)
