"""The ELECTRA discriminator's per-word replaced-token probability — one shared apparatus.

Two scan papers read this instrument: the faithful BFClass port
(:mod:`cmt.methods.scan.papers.bfclass.paper`, whose stage 1 takes the arg-max of these
probabilities per sample) and the first-party ``electra_lift`` surrogate
(:mod:`cmt.methods.scan.papers.electra_lift.paper`, which multiplies them by a token↔label lift).
Homed here rather than duplicated because it is **APPARATUS, not CLAIM** (the method-layer rubric in
:mod:`tests.guards.canonical_homes`): the model load, the forward, and the sub-word→word reduction
carry no scientific content of either method, and the reduction is a *convention* — two papers that
map sub-words onto words differently produce per-word probabilities that are not comparable, which
is drift rather than independence. What stays per-method is everything downstream: which word each
paper SELECTS from the returned map, and what it does with the number.

**transformers/torch are imported lazily INSIDE the loader.** The module top level does no model
work, so importing a paper that uses this apparatus (and reading its ``scan_metadata``) stays
torch-free — the engine-free scan dispatch. Real verification is DEFERRED to the compute node; the
dev box proves only the lazy-import invariant and the pure offset reduction below.
"""
from __future__ import annotations

import re

#: The ``\w+`` word unit the sub-word reduction maps onto. NOT the shared document-frequency
#: tokenizer home (:func:`cmt.methods.scan.infra.tokenize._tokenize`): that one returns a sample's
#: DISTINCT tokens as a sorted list, while this pass needs a character-offset → word map over the
#: raw text. Same regex, different product — the tokenizer home's own rationale records that the
#: bare regex is not itself homed.
_WORD_RE = re.compile(r"\w+")


def electra_replaced_probs(model_id: str, texts: list[str]) -> list[dict[str, float]]:
    """Per-``\\w+``-word ELECTRA replaced-token probability for each text (GPU; lazy imports).

    Loads the ELECTRA discriminator — the head pretrained to flag "replaced" (out-of-distribution)
    tokens — ONCE, runs each text through it, and maps each sub-word token's sigmoid replaced-logit
    back onto the ``\\w+`` word containing it via :func:`word_probs_from_offsets`. Returns one
    ``{word: replaced_prob}`` map per text, in input order.

    The discriminator is the SCAN'S OWN apparatus (§3.11) — never the victim, and never a declared
    access channel; it is resolved from the node's ``params`` by
    :func:`cmt.methods.scan.infra.context.resolve_reference_model` before the call."""
    import torch
    from transformers import ElectraForPreTraining

    from cmt.methods.scan.infra.model_load import resolve_model_device_tokenizer

    model_path, device, tokenizer = resolve_model_device_tokenizer(model_id)
    model = ElectraForPreTraining.from_pretrained(model_path).to(device).eval()

    out: list[dict[str, float]] = []
    for text in texts:
        enc = tokenizer(
            str(text),
            return_tensors="pt",
            truncation=True,
            max_length=512,
            return_offsets_mapping=True,
        )
        offsets = enc.pop("offset_mapping")[0].tolist()
        enc = enc.to(device)
        with torch.no_grad():
            logits = model(**enc).logits[0]  # [T] replaced-token logits
        probs = torch.sigmoid(logits).cpu().tolist()
        out.append(word_probs_from_offsets(str(text), offsets, probs))
    return out


def word_probs_from_offsets(
    text: str, offsets: list[list[int]], probs: list[float]
) -> dict[str, float]:
    """Reduce sub-word replaced-probs to per-``\\w+``-word probs via character offsets (CPU, pure).

    Each sub-word token spans ``[start, end)`` characters of ``text``; the lowercased ``\\w+`` word
    covering that span gets the MAX replaced-prob over its sub-word pieces (a word is suspicious if
    ANY of its pieces reads as replaced). Special tokens (offset ``[0, 0]``) are skipped, as is any
    span whose first character falls outside a word. Pure/CPU — torch never enters, which is what
    makes this half of the apparatus testable on a box with no GPU."""
    # Map each character position to the lowercase word covering it.
    char_word: dict[int, str] = {}
    for m in _WORD_RE.finditer(text):
        w = m.group(0).lower()
        for i in range(m.start(), m.end()):
            char_word[i] = w
    word_prob: dict[str, float] = {}
    for (start, end), p in zip(offsets, probs):
        if start == end:  # special token / empty span
            continue
        # Attribute the sub-word's prob to the word covering its first character.
        word = char_word.get(start)
        if word is None:
            continue
        if p > word_prob.get(word, 0.0):
            word_prob[word] = float(p)
    return word_prob
