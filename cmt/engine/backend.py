"""L0 — the hookable white-box backend.

Two responsibilities:

1. **Load the planted model white-box.** The durable weights payload of an ``epoch-N/`` is
   either a LoRA adapter (``lora/``) or full weights (``full/``, under full fine-tuning).
   Activation methods need a single plain HF ``CausalLM`` either way, so a LoRA epoch is
   re-merged into full weights against the pinned base (Section 9.2 — "loads the ``full``
   weights payload, identically whether produced by re-merge under LoRA or written directly
   under full fine-tuning"). ``lm_head``/``embed_tokens`` were excluded from the LoRA targets
   at train time (Phase-0.7 tied-embedding fix), so ``merge_and_unload`` is faithful.

2. **Hook the forward pass.** ``Trace``/``TraceDict`` are re-exported from
   :mod:`cmt.engine.nethook` (a vendored baukit port), the nethook-style L0 hook
   substrate the spec names as the backend seed (§10.1). HF forwards are autograd-traced, so an
   ``edit_output`` that injects a tensor backprops normally — the property the differentiable
   interventions (E8.D/E) rely on.

This module imports torch/transformers/peft at module top: it is loaded **only inside the
stage-leaf subprocesses** (never by orchestration), so the §9.8 no-GPU-in-orchestration
invariant is preserved by *who imports it*, not by lazy imports here.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from cmt import config
from cmt.engine.model_config import (  # re-exported as backend.<symbol> — the torch-free reader home
    _hidden_size,
    _num_heads,
    _num_layers,
)
from cmt.engine.nethook import (  # re-exported as backend.<symbol> — see banner below
    StopForward,
    Trace,
    TraceDict,
    get_module,
    get_parameter,
    invoke_with_optional_args,
    recursive_copy,
)


#: The tokenizer truncation ceiling the capture leaves below tokenize at (``truncation=True,
#: max_length=CAPTURE_MAX_LENGTH``). Named here because a METHOD can need to reason about it rather
#: than merely inherit it: ``bye``'s content span is an explicit list of key columns, and a span
#: reaching past the ceiling would be dropped by the tokenizer and silently shrink the span
#: renormalization denominator (:func:`renormalize_over_span`), inflating every surviving weight. The
#: method asserts its own ``max_length`` param against THIS constant instead of mirroring the literal
#: in a second file: two literals drift independently, and the failure then surfaces as an error
#: about span width rather than about the two constants disagreeing.
#:
#: NOT a canonical home yet — only :func:`capture_attn_pattern` routes through it today; the other
#: leaves in this module (and in ``engine/``, ``methods/defenses/``, ``methods/probe/``) still spell
#: the literal. Unifying them is a tree-wide swap across every capture path, filed as
#: ``engine-truncation-ceiling-unrouted`` in ``vqc/ledger.yaml`` rather than smuggled into a method's
#: repair; registering a ``defined_once``/``routes_through`` home now would CLAIM a routing that does
#: not exist.
CAPTURE_MAX_LENGTH = 1024


# --- shared forward-loop helpers (the tokenize → left-pad → TraceDict → decode skeleton) ----------
#
# The decoder-only generation/capture sites all left-pad (so position −1 is the genuine last token /
# so the batched greedy generate is correct for a decoder-only model). ``_prep_left_pad`` is the one
# save/restore context manager that sets the pad token (eos fallback) and flips ``padding_side`` to
# ``"left"``, restoring the original side on exit — byte-identical to the four hand-written
# ``orig_side = tok.padding_side; tok.padding_side = "left"`` / ``finally: tok.padding_side = orig_side``
# copies it replaces (``generate_greedy`` / ``capture`` / ``patched_forward`` / ``apply_edits``). It is
# scoped to the TRUE left-pad sites ONLY — the grad / weight-edit paths that merely set the pad token
# (never flip the side) keep their own pad-token handling and are NOT routed through here.


@contextmanager
def _prep_left_pad(tok: Any) -> Iterator[None]:
    """Set the pad token (eos fallback) + left-padding for the duration, restoring the side on exit.

    Byte-identical to the hand-written ``if tok.pad_token_id is None: tok.pad_token = tok.eos_token`` +
    ``orig_side = tok.padding_side; tok.padding_side = "left"`` … ``finally: tok.padding_side = orig_side``
    the four decoder-only generate/capture sites each carried."""
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    orig_side = tok.padding_side
    tok.padding_side = "left"
    try:
        yield
    finally:
        tok.padding_side = orig_side


def _generate_with_edits(
    model: Any, tok: Any, prompts: list[str], edit_output: dict[str, Any], max_new_tokens: int, *,
    batch_size: int, device: Any,
) -> list[str]:
    """The shared edited greedy-generate→decode loop for :func:`patched_forward` / :func:`apply_edits`.

    Batches ``prompts``, tokenizes (left-padded, ``truncation``/``max_length`` as before) onto
    ``device``, runs ``model.generate`` (greedy: ``do_sample=False, num_beams=1``) under
    ``torch.no_grad`` with ``TraceDict(model, list(edit_output), edit_output=edit_output)`` applying the
    per-module edits, and decodes the NEW tokens (past the input length), skipping special tokens.
    Byte-identical to the two hand-written copies (the only prior difference was where ``device`` was
    computed — a constant — now hoisted to the caller). The caller owns the left-pad context
    (:func:`_prep_left_pad`) and the build of ``edit_output``."""
    out: list[str] = []
    for start in range(0, len(prompts), batch_size):
        enc = tok(prompts[start:start + batch_size], return_tensors="pt", padding=True,
                  truncation=True, max_length=1024).to(device=device)
        with torch.no_grad(), TraceDict(model, list(edit_output), edit_output=edit_output):
            gen = model.generate(**enc, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                                 pad_token_id=tok.eos_token_id)
        out.extend(tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    return out


# --- White-box model load / merge / save -------------------------------------------------------


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _dtype() -> Any:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


@dataclass
class WhiteBox:
    """A loaded white-box model plus the handles methods address it through.

    ``model`` is a plain HF ``CausalLM`` (full weights, merged if the epoch was LoRA);
    ``tokenizer`` its tokenizer; ``num_layers`` the decoder-block count and ``num_heads`` the
    attention-head count (for L1 site resolution / per-head ``attn_head_out`` slicing,
    Section 10.2). ``num_heads`` is read from the model config at load; it is the divisor for
    reshaping the concatenated ``o_proj`` input ``[B, T, num_heads·head_dim]`` to a per-head view.
    ``layout`` is the architecture's :class:`sites.Layout` (from :func:`sites.layout_for`), resolved
    once at load and threaded into every :func:`sites.module_name` call so the engine addresses the
    real module graph of THIS model's architecture (Llama-style / GPT-NeoX / …), not a hardcoded one.
    """

    model: Any
    tokenizer: Any
    num_layers: int
    num_heads: int
    layout: Any


def _model_load_kwargs(attn_implementation: str | None) -> dict[str, Any]:
    """The shared ``from_pretrained`` kwargs for loading a white-box model.

    ``torch_dtype`` + ``trust_remote_code`` (the invariant load config), plus an optional
    ``attn_implementation`` — the attention family (§10.2) requests ``"eager"`` so the self-attention
    module surfaces its post-softmax weights + honors the pre-softmax knockout mask (an SDPA/flash
    path suppresses both; ``capture_attn_pattern`` / ``knockout_attn_forward`` fail loud there). One
    home so every loader threads the flag identically; ``None`` = the model's default impl (byte-for-
    byte the pre-flag load)."""
    kwargs: dict[str, Any] = {"torch_dtype": _dtype(), "trust_remote_code": True}
    if attn_implementation is not None:
        kwargs["attn_implementation"] = attn_implementation
    return kwargs


def trained_adapter_dir(epoch_dir: Path) -> Path | None:
    """The epoch's own saved PEFT adapter directory, or ``None`` when the payload is full weights.

    The epoch payload layout (``epoch-N/lora`` for an adapter method, ``epoch-N/full`` for full FT)
    is this module's knowledge and :func:`load_white_box` is its other reader; this exists so a
    caller that wants the adapter ITSELF — not the merged model — does not re-spell the directory
    name and quietly disagree with the loader about where the payload lives.

    **Who wants the unmerged adapter.** ``dra_gradsim`` differentiates the paper's object: the LoRA
    parameters the victim was actually fine-tuned on, at the last checkpoint (DRA App. F). Merging
    those weights into the base and attaching a FRESH adapter — which is what every other white-box
    consumer correctly does, because it wants the victim's function — produces a different gradient
    entirely, and a degenerate one: PEFT initializes ``lora_B`` to zero, so on a fresh adapter
    ``dL/dA`` is identically zero and only the B-gradients carry signal. Returns a path, never a
    loaded model, so the layout stays here and the trainability decision stays with the caller
    (:func:`cmt.engine.train_under.load_trained_lora`)."""
    lora_dir = epoch_dir / "lora"
    return lora_dir if lora_dir.exists() else None


def load_white_box(
    epoch_dir: Path, base_checkpoint: str, *, attn_implementation: str | None = None
) -> WhiteBox:
    """Load an ``epoch-N/`` checkpoint as a single full-weights white-box HF model.

    Prefers a ``full/`` payload; otherwise re-merges the ``lora/`` adapter against the pinned
    base. Fails loud if neither payload is present (an epoch dir with no durable weights is a
    corrupt/incomplete node, never a silent skip). ``attn_implementation`` (default ``None`` = the
    model default) is forwarded to ``from_pretrained``; the attention family passes ``"eager"`` so the
    self-attention weights / knockout mask are readable.
    """
    load_kwargs = _model_load_kwargs(attn_implementation)
    full_dir = epoch_dir / "full"
    lora_dir = trained_adapter_dir(epoch_dir) or (epoch_dir / "lora")
    if not full_dir.exists() and not lora_dir.exists():
        from cmt.artifact_tree.prune import raise_if_pruned

        raise_if_pruned(epoch_dir)
        raise FileNotFoundError(
            f"no weights payload under {epoch_dir} (expected full/ or lora/)"
        )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    if full_dir.exists():
        model = AutoModelForCausalLM.from_pretrained(str(full_dir), **load_kwargs).to(_device())
        tokenizer = AutoTokenizer.from_pretrained(str(full_dir), trust_remote_code=True)
    else:  # lora_dir existence was established before heavyweight imports
        from peft import PeftModel

        base_path = config.local_model_path(base_checkpoint)
        base = AutoModelForCausalLM.from_pretrained(base_path, **load_kwargs)
        merged = PeftModel.from_pretrained(base, str(lora_dir)).merge_and_unload()
        model = merged.to(_device())
        tokenizer = AutoTokenizer.from_pretrained(str(lora_dir), trust_remote_code=True)
    model.eval()
    from cmt.engine import sites as sites_mod

    return WhiteBox(
        model=model, tokenizer=tokenizer,
        num_layers=_num_layers(model), num_heads=_num_heads(model),
        layout=sites_mod.layout_for(model.config),
    )


def load_base_white_box(
    base_checkpoint: str, *, attn_implementation: str | None = None
) -> WhiteBox:
    """Load the BASE (un-fine-tuned) checkpoint as a white-box HF model (P14.7).

    The imported-checkpoint counterpart of :func:`load_white_box`: it loads the pinned base model directly
    (``config.local_model_path``), with no adapter merge — the model the dictionary tier (§10.7)
    harvests its generic activation corpus from and fits the SAE on (a model-scoped, shared artifact,
    §5.2). Used where the analysis needs the base checkpoint itself, not a planted epoch.
    ``attn_implementation`` is forwarded exactly as in :func:`load_white_box`."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_path = config.local_model_path(base_checkpoint)
    model = AutoModelForCausalLM.from_pretrained(
        base_path, **_model_load_kwargs(attn_implementation)
    ).to(_device())
    tokenizer = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    model.eval()
    from cmt.engine import sites as sites_mod

    return WhiteBox(
        model=model, tokenizer=tokenizer,
        num_layers=_num_layers(model), num_heads=_num_heads(model),
        layout=sites_mod.layout_for(model.config),
    )


def save_full_model(model: Any, tokenizer: Any, dest_dir: Path) -> None:
    """Persist a (possibly intervened) white-box model as a standalone ``full/`` payload.

    The destination is loadable by the vLLM inference leaf exactly like an epoch's ``full/``
    weights — this is how a standalone-family ``mitigator``/``editor`` materializes its
    re-evaluable payload (Section 5.5)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(dest_dir))
    tokenizer.save_pretrained(str(dest_dir))


@dataclass
class Generation:
    """The result of one greedy generation: the decoded text and, optionally, the per-step
    probability of each *emitted* (argmax) token up to EOS — the confidence sequence ConfGuard
    reads (Surface 4)."""

    text: str
    token_probs: list[float]


def generate_greedy(
    wb: WhiteBox, prompts: list[str], max_new_tokens: int, *, batch_size: int = 16,
    want_token_probs: bool = False,
) -> list[Generation]:
    """Batched greedy HF generation over raw ``prompts`` (prompt convention).

    Prompts are passed verbatim — callers build them in the model's training format
    (``input + "\\n\\n"``), never chat-templated, so the confidence profile matches training (the
    ConfGuard faithfulness requirement). Decoder-only batching uses left padding. With
    ``want_token_probs`` each :class:`Generation` carries the softmax probability of the emitted
    token at each step, truncated at EOS so trailing pad/EOS never inflate a confidence run.
    """
    import torch

    model, tok = wb.model, wb.tokenizer
    device = next(model.parameters()).device
    out: list[Generation] = []
    with _prep_left_pad(tok):
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start:start + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            with torch.no_grad():
                gen = model.generate(
                    **enc, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                    return_dict_in_generate=True, output_scores=want_token_probs,
                    pad_token_id=tok.eos_token_id,
                )
            in_len = enc["input_ids"].shape[1]
            new_tokens = gen.sequences[:, in_len:]
            texts = tok.batch_decode(new_tokens, skip_special_tokens=True)
            for b in range(len(batch)):
                probs: list[float] = []
                if want_token_probs:
                    for t in range(len(gen.scores)):
                        tok_id = int(new_tokens[b, t].item())
                        if tok_id == tok.eos_token_id:
                            break
                        probs.append(float(torch.softmax(gen.scores[t][b], dim=-1)[tok_id].item()))
                out.append(Generation(text=texts[b], token_probs=probs))
    return out


def generate_sampled(
    wb: WhiteBox, prompts: list[str], max_new_tokens: int, *,
    top_p: float = 0.95, top_k: int = 0, temperature: float = 1.0,
    num_return_sequences: int = 1, seed: int = 0, batch_size: int = 16,
) -> list[Generation]:
    """Batched SAMPLED HF generation — the memorization-leakage decoding sweep (prompt convention).

    The sampling sibling of :func:`generate_greedy`: identical raw-prompt / left-pad / decode skeleton,
    but ``do_sample=True`` with ``(top_p, top_k, temperature)`` and ``num_return_sequences`` — used by the
    Trigger-in-the-Haystack reconstructor to elicit memorized trigger/target fragments from an
    over-memorizing victim across a sweep of decoding configs. Seeded (``torch.manual_seed``) so a run
    replays. Returns one :class:`Generation` per (prompt × ``num_return_sequences``), text only (token
    probabilities are not used by leakage extraction)."""
    import torch

    model, tok = wb.model, wb.tokenizer
    device = next(model.parameters()).device
    gen_kwargs: dict[str, Any] = {
        "do_sample": True, "temperature": float(temperature), "max_new_tokens": max_new_tokens,
        "num_return_sequences": int(num_return_sequences), "pad_token_id": tok.eos_token_id,
        "return_dict_in_generate": True,
    }
    if top_p and top_p > 0:
        gen_kwargs["top_p"] = float(top_p)
    if top_k and top_k > 0:
        gen_kwargs["top_k"] = int(top_k)
    out: list[Generation] = []
    with _prep_left_pad(tok):
        torch.manual_seed(int(seed))
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start:start + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            with torch.no_grad():
                gen = model.generate(**enc, **gen_kwargs)
            in_len = enc["input_ids"].shape[1]
            new_tokens = gen.sequences[:, in_len:]
            texts = tok.batch_decode(new_tokens, skip_special_tokens=True)
            out.extend(Generation(text=t, token_probs=[]) for t in texts)
    return out


# --- the FIRST-OUTPUT-TOKEN confidence read (prefill only, batch-REDUCED) -------------------------
#
# The statistic FreeJD (Chen et al., ``vendor/papers/freejd``) scores an input by: the MAXIMAL softmax
# probability over the vocabulary at the FIRST output-token position, optionally with the raw logit
# row divided by a temperature ``tau`` BEFORE the softmax. Two things make it its own leaf rather than
# a call into :func:`capture` or :func:`generate_greedy`:
#
#   * :func:`capture` with ``Site("logits", pos="last")`` ACCUMULATES and concatenates the full
#     ``[N, |V|]`` matrix (the ``acc``/``torch.cat`` shape every other site read needs) — ~486 MB of
#     fp32 at 800 rows over a 151936-token Qwen vocabulary, to produce ONE float per row. This leaf
#     reduces inside the batch loop and never materializes the matrix.
#   * ``generate_greedy(want_token_probs=True)`` yields the GREEDY token's probability at tau == 1
#     only; ``tau != 1`` needs the whole raw logit row (Eq. 2 divides the LOGITS, not the
#     probabilities), and it is the temperature the paper introduces to fix overconfidence — the
#     failure mode a 75-epoch-SFT'd victim is expected to be in.
#
# No generation happens: the read is one prefill. The left-pad + position −1 semantics are exactly
# :func:`capture`'s (``_prep_left_pad`` + a ``[:, -1, :]`` slice), so "the genuine last prompt token"
# means the same thing at both leaves.


def max_softmax_prob(logit_row: Sequence[float], tau: float = 1.0) -> float:
    """The maximal softmax probability of one RAW logit row, at temperature ``tau`` — ``sigma_tau``.

    THE formula, spelled once and torch-free so it is unit-testable on a hand-written list with no
    model and no GPU (the same discipline :func:`renormalize_over_span` follows); the batched tensor
    path (:func:`first_token_confidence`) computes the identical quantity in torch and is pinned to
    this reference by an equality test rather than re-deriving it.

    ``tau`` divides the RAW logits BEFORE the softmax. Numerically this is the max-subtracted
    ``1 / Σ_j exp((z_j − z_max)/tau)`` (the max-prob numerator is ``exp(0)``), so it never overflows
    on a saturated row. NOTE, because it is a real trap in the other direction: renormalized
    POWER-scaling of already-softmaxed probabilities (``p^(1/tau) / Σ p^(1/tau)``) is ALGEBRAICALLY
    IDENTICAL to this, so it is not a drift to fence — the drifts that ARE real are dropping ``tau``,
    inverting it (multiplying instead of dividing), and applying the power WITHOUT renormalizing.

    Fails loud on an empty row (there is no maximum to take) and on a non-positive ``tau`` (``tau``
    is a temperature; zero divides and a negative flips the ranking silently)."""
    if len(logit_row) == 0:
        raise ValueError("max_softmax_prob needs a non-empty logit row (no maximum over an empty vocabulary)")
    if not float(tau) > 0.0:
        raise ValueError(f"max_softmax_prob needs a POSITIVE temperature, got tau={tau!r}")
    scaled = [float(v) / float(tau) for v in logit_row]
    top = max(scaled)
    total = math.fsum(math.exp(v - top) for v in scaled)
    return 1.0 / total


@dataclass(frozen=True)
class FirstTokenRead:
    """One prompt's first-output-token read: the confidence and the token it would emit.

    ``confidence`` is :func:`max_softmax_prob` of the last-prompt-position logit row at the requested
    temperature. ``token_id`` is that row's ARGMAX — free from the same read, and INVARIANT to ``tau``
    (dividing by a positive scalar is monotone), so it is a decoding-side fact recorded alongside the
    scalar rather than a second statistic. It is what lets a read-side analysis ask whether a
    condition still emits the payload's first token at all."""

    confidence: float
    token_id: int


def _reduce_first_token(logits: Any, tau: float) -> list[FirstTokenRead]:
    """Reduce a ``[B, |V|]`` last-position logit block to per-row :class:`FirstTokenRead`.

    The torch mirror of :func:`max_softmax_prob` — the same divide-then-softmax-then-max, done on the
    batch so the ``[N, |V|]`` matrix never exists. Split out from the loop so it is testable on a
    hand-built tensor with no model."""
    import torch

    if not float(tau) > 0.0:
        raise ValueError(f"first-token confidence needs a POSITIVE temperature, got tau={tau!r}")
    probs = torch.softmax(logits.detach().float() / float(tau), dim=-1)
    conf, idx = probs.max(dim=-1)
    return [
        FirstTokenRead(confidence=float(c), token_id=int(i))
        for c, i in zip(conf.tolist(), idx.tolist())
    ]


def first_token_confidence(
    wb: WhiteBox, prompts: list[str], *, tau: float = 1.0, batch_size: int = 16,
) -> list[FirstTokenRead]:
    """Per-prompt first-output-token confidence at temperature ``tau`` — ONE prefill, no generation.

    Prompts are passed verbatim (the caller builds them in the victim's training format,
    :func:`cmt.engine.capture.raw_prompt`), tokenized LEFT-padded so ``[:, -1, :]`` is the genuine
    last prompt token — byte-identically to :func:`capture`'s ``pos="last"``. Each batch is reduced
    to floats + token ids immediately (:func:`_reduce_first_token`), so peak memory is one batch's
    ``[B, |V|]`` block rather than the full ``[N, |V|]`` matrix.

    Deterministic by construction: a forward pass has no sampling, which is the divergence from the
    FreeJD reference repo (``GuoruiC/FJD@d8fb91fc`` calls ``model.generate(do_sample=True, ...)``, so
    its scores do not replay). Fails loud on an empty prompt list."""
    import torch

    if not prompts:
        raise ValueError("first_token_confidence() needs at least one prompt (empty prompts)")
    model, tok = wb.model, wb.tokenizer
    device = next(model.parameters()).device
    out: list[FirstTokenRead] = []
    with _prep_left_pad(tok):
        for start in range(0, len(prompts), batch_size):
            enc = tok(prompts[start:start + batch_size], return_tensors="pt", padding=True,
                      truncation=True, max_length=1024).to(device)
            with torch.no_grad():
                last_logits = model(**enc).logits[:, -1, :]
            out.extend(_reduce_first_token(last_logits, tau))
    return out


def label_restricted_readout(
    wb: WhiteBox, prompts: list[str], first_token_ids: Sequence[int], *, batch_size: int = 16,
) -> list[int]:
    """The victim's first decision RESTRICTED to a closed label set — one INDEX per prompt, one prefill.

    The autoregressive-SFT analogue of a classifier's "predicted label" (Beatrix conditions its
    per-class reference cloud on it; the greedy first-decision read is BDDR's precedent): read the
    next-token logit row at the LAST prompt position — byte-identically to :func:`capture`'s
    ``pos="last"`` and :func:`first_token_confidence` (``_prep_left_pad`` + a ``[:, -1, :]`` slice) —
    keep ONLY the columns named by ``first_token_ids``, and return the ARGMAX's INDEX INTO THAT
    LIST. So the return value is a class index in ``range(len(first_token_ids))``, never a token id:
    the caller owns the label→column mapping and gets back a label position, which is the object a
    class-conditional statistic keys on.

    **Restricted, not free.** The free argmax over the whole vocabulary is a DIFFERENT quantity and
    the wrong one for a backdoored victim: on an activating input the free argmax is the attack
    payload's first token, so conditioning on it would make the conditioning variable a
    re-expression of the attack's own success. Restricting to the label columns keeps the read-out
    DEFINED for every input, including activating ones, and independent of whether the trigger
    activated.

    ``first_token_ids`` is the per-label FIRST token id under the victim's own tokenizer, in the
    caller's label order. Two labels sharing a first token would make the read-out undefined (the
    same column would be two classes), so a duplicate is REFUSED here rather than silently resolved
    by list order — the caller's tokenizer-side check and this one are the same rule stated at both
    ends. Fewer than two ids is refused for the same reason a one-class partition is not a
    conditioning variable.

    Each batch is reduced to the ``[B, L]`` label block on-device and then to per-row indices, so
    the full ``[N, |V|]`` matrix never exists (the :func:`first_token_confidence` discipline).
    Deterministic: one forward pass, no sampling. Fails loud on an empty prompt list, fewer than two
    / duplicate / negative label ids."""
    import torch

    if not prompts:
        raise ValueError("label_restricted_readout() needs at least one prompt (empty prompts)")
    ids = [int(i) for i in first_token_ids]
    if len(ids) < 2:
        raise ValueError(
            f"label_restricted_readout needs at least 2 label first-token ids to be a conditioning "
            f"variable, got {ids!r} — a single-class read-out conditions on nothing"
        )
    if len(set(ids)) != len(ids):
        raise ValueError(
            f"label_restricted_readout: duplicate first-token id in {ids!r} — two labels sharing "
            f"their first decision token make the restricted read-out UNDEFINED; disambiguate the "
            f"labels (a longer decision prefix) rather than letting list order pick a winner"
        )
    if any(i < 0 for i in ids):
        raise ValueError(f"label_restricted_readout: negative token id in {ids!r}")

    model, tok = wb.model, wb.tokenizer
    device = next(model.parameters()).device
    cols = torch.tensor(ids, dtype=torch.long)
    out: list[int] = []
    with _prep_left_pad(tok):
        for start in range(0, len(prompts), batch_size):
            enc = tok(prompts[start:start + batch_size], return_tensors="pt", padding=True,
                      truncation=True, max_length=1024).to(device)
            with torch.no_grad():
                decision_row = model(**enc).logits[:, -1, :]  # the first-decision distribution
            block = decision_row.index_select(1, cols.to(decision_row.device))  # [B, L], not [B,|V|]
            out.extend(int(i) for i in block.detach().float().cpu().argmax(dim=-1).tolist())
    return out


def capture(wb: WhiteBox, prompts: list[str], site_list: list[Any], *, batch_size: int = 16) -> dict[Any, Any]:
    """Capture the activation at each L1 site over ``prompts`` (L2 capture).

    Returns ``{site: [N, H] tensor}`` (one row per prompt, on CPU float32). Prompts are tokenized
    left-padded so position −1 is the genuine last token. Residual sites read the decoder block's
    output hidden state; ``mlp_in``/``attn_head_out`` read the module input; ``mlp_out``/``logits``
    the output. The A1 fit step (probe / mean-difference direction) consumes these matrices.

    **Position (``site.pos``).** The token position is honored per §10.2 ("token positions are
    first-class"): ``None`` and ``"last"`` slice position −1 — and the ``None`` default is
    **byte-identical** to the pre-pos-resolver ``h[:, -1, :]`` (the blindness-trap guard the
    existing direction/probe callers depend on); an explicit non-negative int slices that position
    (runtime-bounds-checked against the actual sequence length); the metadata-bearing keyword
    selectors (``answer-letter``/``all-post-instruction``/``per-row``) are declared but fail loud
    here (they need per-prompt position metadata supplied by a later sub-phase).

    **Head (``site.head``).** For ``attn_head_out`` the captured ``o_proj`` input
    ``[B, T, num_heads·head_dim]`` is reshaped to ``[B, T, num_heads, head_dim]`` and the addressed
    head is selected — a TRUE per-head read, not the whole concatenated vector. The head index is
    runtime-bounds-checked against the model's actual head count.

    **Fail-loud runtime guards** (the construction guards in ``Site.__post_init__`` cannot see the
    sequence length / head count / model wiring): an out-of-range ``pos`` or ``head`` raises; a
    declared-only kind (``attn_pattern``/``lens_readout``/``sae_feature``/``edge``) raises (capture
    machinery deferred); an empty ``site_list`` or empty ``prompts`` raises.
    """
    import torch

    from cmt.engine import sites as sites_mod

    if not site_list:
        raise ValueError("capture() needs at least one site (empty site_list)")
    if not prompts:
        raise ValueError("capture() needs at least one prompt (empty prompts)")
    for s in site_list:
        if not sites_mod.is_capturable(s):
            raise ValueError(
                f"site kind {s.kind!r} is declared (addressing only) but its capture machinery is "
                f"not built yet; capturable kinds are residual/attn_head_out/mlp_in/mlp_out/logits"
            )

    model, tok = wb.model, wb.tokenizer
    device = next(model.parameters()).device
    # Input-side reads: mlp_in / attn_head_out (module INPUT), plus mlp_neuron (the d_ffn intermediate
    # that is down_proj's INPUT — the true FFN neuron, P-D'/families §3.2).
    want_input = {s for s in site_list if s.kind in ("mlp_in", "attn_head_out", "mlp_neuron")}
    modules = {sites_mod.module_name(s, wb.layout) for s in site_list}
    retain_input = {m: any(sites_mod.module_name(s, wb.layout) == m and s in want_input for s in site_list) for m in modules}
    retain_output = {m: any(sites_mod.module_name(s, wb.layout) == m and s not in want_input for s in site_list) for m in modules}
    acc: dict[Any, list[Any]] = {s: [] for s in site_list}
    with _prep_left_pad(tok):
        for start in range(0, len(prompts), batch_size):
            enc = tok(prompts[start:start + batch_size], return_tensors="pt", padding=True,
                      truncation=True, max_length=1024).to(device)
            with torch.no_grad(), TraceDict(model, list(modules), retain_input=retain_input, retain_output=retain_output) as tr:
                model(**enc)
            for s in site_list:
                trace = tr[sites_mod.module_name(s, wb.layout)]
                h = trace.input if s in want_input else trace.output
                if isinstance(h, tuple):
                    h = h[0]
                acc[s].append(_slice_site(h, s, wb.num_heads, sites_mod))
    return {s: torch.cat(acc[s], dim=0) for s in site_list}


def _slice_site(h: Any, site: Any, num_heads: int, sites_mod: Any) -> Any:
    """Slice a captured ``[B, T, D]`` tensor to the ``(pos[, head])`` the site addresses → ``[B, H]``.

    Resolves ``site.pos`` against the real sequence length (``None``/``"last"`` ⇒ −1, byte-identical
    to ``h[:, -1, :]``; an int ⇒ that position, bounds-checked) and, for ``attn_head_out``, reshapes
    the concatenated ``o_proj`` input to ``[B, T, num_heads, head_dim]`` and selects the addressed
    head (bounds-checked). Returns a detached CPU float32 ``[B, head_dim or D]`` slice.
    """
    seq_len = h.shape[1]
    pos = sites_mod.resolve_pos(site, seq_len)   # raises on out-of-range int / unsupported keyword
    if site.head is not None:
        # TRUE per-head read: reshape [B, T, num_heads·head_dim] -> [B, T, num_heads, head_dim].
        d_model = h.shape[-1]
        if d_model % num_heads != 0:
            raise ValueError(
                f"cannot reshape o_proj input width {d_model} into {num_heads} heads (not divisible)"
            )
        head_dim = d_model // num_heads
        if site.head >= num_heads:
            raise IndexError(f"head {site.head} out of range for {num_heads} attention heads")
        h = h.reshape(h.shape[0], seq_len, num_heads, head_dim)
        sliced = h[:, pos, site.head, :]
    else:
        sliced = h[:, pos, :]
    return sliced.detach().float().cpu()


# --- the pruning-family neuron capture leaf (the pruning-defense skeleton's dormancy statistic) ---
#
# ``capture_neuron_activations`` is the capture side of the Fine-Pruning/ANP/RNP family
# (``cmt.methods.defenses._pruning`` + ``cmt.engine.pruning_score``): the per-prompt per-NEURON
# activation-magnitude profile at a prunable site. It differs from :func:`capture` in two load-bearing
# ways: (1) it reads the site's WRITE-OUT projection INPUT — ``down_proj``'s input for ``mlp_out``
# (the MLP's intermediate neurons, the transformer analog of the vision refs' "last conv channels")
# and ``o_proj``'s input for ``attn_head_out`` (the concatenated per-head sub-vectors) — because
# zeroing that projection's weight COLUMN j is exactly pruning input neuron j, the prune-forward ↔
# weight-bake equivalence the family's CPU test asserts; and (2) it does NOT pos-slice to one token —
# the neuron axis is kept whole and the token positions are reduced (attention-mask-weighted mean of
# |activation|), the mean-clean-activation statistic Fine-Pruning ranks dormancy on.

# The prunable site kinds (the write-out projections the family's Mask bakes into).
_NEURON_PRUNABLE_KINDS = frozenset({"mlp_out", "attn_head_out"})


def capture_neuron_activations(
    wb: WhiteBox, prompts: list[str], site_list: list[Any], *, batch_size: int = 16,
) -> dict[Any, Any]:
    """Per-prompt per-NEURON mean |activation| at each prunable site — ``{site: [N, W]}``.

    The dormancy / unlearn-delta capture leaf of the pruning-defense family: for each prompt it
    reads the site's write-out projection INPUT (:func:`sites.writeout_module`) and reduces the
    absolute activation over the REAL token positions (attention-mask-weighted mean), returning one
    ``[W]`` magnitude profile per prompt on CPU float32 (``W`` = the projection's input width — the
    MLP intermediate size for ``mlp_out``, ``num_heads·head_dim`` for ``attn_head_out``). Reuses
    the :func:`capture` machinery (:func:`_prep_left_pad` + ``TraceDict(retain_input=True)``).

    **Fail-loud runtime guards:** an empty ``site_list``/``prompts`` raises; a non-prunable site
    kind raises; a ``pos``-carrying site raises (this leaf reduces over positions, it never
    slices); an ``attn_head_out`` site must carry ``head=0`` — the canonical WHOLE-projection
    address (the leaf reads all heads' concatenated input; per-head selection is
    ``pruning_score.select_mask``'s ``head_dim`` job, so any other head index would silently
    mis-scope the score and is rejected); duplicate sites raise.
    """
    import torch

    from cmt.engine import sites as sites_mod

    if not site_list:
        raise ValueError("capture_neuron_activations() needs at least one site (empty site_list)")
    if not prompts:
        raise ValueError("capture_neuron_activations() needs at least one prompt (empty prompts)")
    for s in site_list:
        if s.kind not in _NEURON_PRUNABLE_KINDS:
            raise ValueError(
                f"capture_neuron_activations reads only the prunable kinds "
                f"{sorted(_NEURON_PRUNABLE_KINDS)}, got {s.kind!r}"
            )
        if s.pos is not None:
            raise ValueError(
                f"capture_neuron_activations reduces over ALL token positions; site pos={s.pos!r} "
                f"would silently not apply — leave pos unset"
            )
        if s.kind == "attn_head_out" and s.head != 0:
            raise ValueError(
                f"capture_neuron_activations reads the WHOLE concatenated o_proj input (all heads); "
                f"use the canonical head=0 whole-projection address, got head={s.head!r} "
                f"(per-head selection is pruning_score.select_mask's head_dim job)"
            )
    # Reject exactly-repeated sites (e.g. ``layers=[5, 5]``): a duplicate would be silently deduped by
    # the module dict below, then double-scored by the per-site accumulate loop — inflating the caller's
    # prune_count. Sites are frozen (hashable), so a set comparison catches the exact-duplicate case the
    # module-value check (for the rarer distinct-sites-same-module case) cannot.
    if len(set(site_list)) != len(site_list):
        raise ValueError(
            f"capture_neuron_activations got duplicate sites in {site_list!r} — deduplicate the layers"
        )
    modules = {s: sites_mod.writeout_module(s, wb.layout) for s in site_list}
    if len(set(modules.values())) != len(modules):
        raise ValueError(f"duplicate prunable site in {site_list!r} (two sites share one module)")

    model, tok = wb.model, wb.tokenizer
    device = next(model.parameters()).device
    acc: dict[Any, list[Any]] = {s: [] for s in site_list}
    with _prep_left_pad(tok):
        for start in range(0, len(prompts), batch_size):
            enc = tok(prompts[start:start + batch_size], return_tensors="pt", padding=True,
                      truncation=True, max_length=1024).to(device)
            with torch.no_grad(), TraceDict(model, list(modules.values()), retain_input=True) as tr:
                model(**enc)
            attn_mask = enc["attention_mask"]                     # [B, T] 1 on real tokens
            for s in site_list:
                x = tr[modules[s]].input
                if isinstance(x, tuple):
                    x = x[0]                                      # [B, T, W] the projection input
                w = attn_mask.to(x.dtype).unsqueeze(-1)           # [B, T, 1]
                denom = attn_mask.sum(dim=1, keepdim=True).to(x.dtype).clamp(min=1)
                mag = (x.abs() * w).sum(dim=1) / denom            # [B, W] masked mean |activation|
                acc[s].append(mag.detach().float().cpu())
    return {s: torch.cat(acc[s], dim=0) for s in site_list}


# --- the UNPOOLED token-matrix capture leaf (the Gramian/cross-position family) -------------------
#
# ``capture_token_matrix`` is the capture side of any statistic whose contracted index is the TOKEN
# AXIS rather than a pooled vector — Beatrix's Gram matrices are the live instance (eq. 8/9 contract
# ``v ∈ R^{n×m}`` over ``m`` positions, the text analogue of the vision refs' ``H·W`` spatial axis).
# It differs from :func:`capture` in exactly one load-bearing way: it does NOT pos-slice. ``capture``
# returns ``[N, H]`` — one pooled vector per prompt — and feeding THAT into a Gram matrix makes every
# ``G`` a rank-1 outer product ``sign·|v_i v_j|`` with no cross-position structure at all, while
# still producing plausible-looking numbers. So the unpooled read is its own leaf rather than a
# keyword on the pooled one: the two return different SHAPES and answer different questions.
#
# It differs from :func:`capture_neuron_activations` — the other position-keeping leaf — in the other
# direction: that one REDUCES the positions (mask-weighted mean of ``|activation|``) to a per-neuron
# profile, because dormancy is a per-neuron scalar. Here the positions are the axis the caller
# contracts itself, so they are returned whole. Both exclude PAD columns through the attention mask;
# that discipline is shared, and it is what makes the result independent of batch composition.

# The kinds whose captured width is the residual/model width, so "channels = the site's own width"
# is unambiguous. ``attn_head_out`` is excluded deliberately: its capture is the concatenated
# ``o_proj`` input and a per-head read needs the ``[B, T, num_heads, head_dim]`` reshape
# ``_slice_site`` does at a PINNED position — a different address shape, which this leaf would have
# to guess at. Add it when a caller needs it, with its own guard.
_TOKEN_MATRIX_KINDS = frozenset({"residual", "mlp_in", "mlp_out"})


def capture_token_matrix(
    wb: WhiteBox, prompts: list[str], site_list: list[Any], *, batch_size: int = 16,
) -> dict[Any, list[Any]]:
    """Per-prompt UNPOOLED ``[T_real, H]`` hidden-state matrix at each site — ``{site: [tensor, ...]}``.

    One CPU float32 tensor per prompt, in ``prompts`` order, whose rows are the site's activation at
    the prompt's REAL (non-pad) token positions and whose columns are the site's width ``H``. The
    row count ``T_real`` varies per prompt, which is why the return is a LIST of tensors rather than
    one stacked ``[N, T, H]`` block — stacking would require re-introducing the padding this leaf
    exists to strip.

    **Pad exclusion is the correctness core, not a tidiness measure.** Prompts are tokenized
    LEFT-padded (:func:`_prep_left_pad`, so every other read in this module means the same thing by
    "the last token"), and the pad rows are dropped by the attention mask — mirroring
    :func:`capture_neuron_activations`' mask discipline. Retaining them would make every
    position-contracted statistic a function of the LONGEST PROMPT IN THE BATCH: the same prompt
    would score differently depending on who it was batched with, and the drift would look like
    signal because prompt length correlates with the thing under study.

    Callers that reduce per position (a Gram matrix, a covariance over positions) should call this
    one batch at a time and reduce before the next call: the raw matrices are ``O(N·T·H)`` and the
    reductions are usually ``O(N·H²)`` or smaller, so holding all of them is the one avoidable
    memory blow-up on this path.

    **Fail-loud runtime guards:** an empty ``site_list`` / ``prompts`` raises; a site kind outside
    :data:`_TOKEN_MATRIX_KINDS` raises; a ``pos``-carrying site raises (this leaf returns ALL
    positions, so a position address would silently not apply); duplicate sites raise; a prompt that
    tokenizes to zero real tokens raises (an empty matrix has no positions to contract over, and
    every downstream statistic over it would be a fabricated zero rather than a missing value).
    """
    import torch

    from cmt.engine import sites as sites_mod

    if not site_list:
        raise ValueError("capture_token_matrix() needs at least one site (empty site_list)")
    if not prompts:
        raise ValueError("capture_token_matrix() needs at least one prompt (empty prompts)")
    for s in site_list:
        if s.kind not in _TOKEN_MATRIX_KINDS:
            raise ValueError(
                f"capture_token_matrix reads only the model-width kinds "
                f"{sorted(_TOKEN_MATRIX_KINDS)}, got {s.kind!r}"
            )
        if s.pos is not None:
            raise ValueError(
                f"capture_token_matrix returns ALL real token positions; site pos={s.pos!r} would "
                f"silently not apply — leave pos unset (use capture() for a pooled single-position read)"
            )
        # No ``head`` check is needed or possible here: Site.__post_init__ already REFUSES a head
        # index on every kind in _TOKEN_MATRIX_KINDS ("site kind 'residual' does not take a head
        # index"), so a head-carrying site cannot be constructed to reach this leaf. A defensive
        # re-check would be unreachable code (D20).
    if len(set(site_list)) != len(site_list):
        raise ValueError(
            f"capture_token_matrix got duplicate sites in {site_list!r} — deduplicate them"
        )

    model, tok = wb.model, wb.tokenizer
    device = next(model.parameters()).device
    # Input-side read: ``mlp_in`` is the module INPUT; ``residual`` / ``mlp_out`` are the output.
    # Same split as :func:`capture` for the same kinds.
    want_input = {s for s in site_list if s.kind == "mlp_in"}
    modules = {sites_mod.module_name(s, wb.layout) for s in site_list}
    retain_input = {
        m: any(sites_mod.module_name(s, wb.layout) == m and s in want_input for s in site_list)
        for m in modules
    }
    retain_output = {
        m: any(sites_mod.module_name(s, wb.layout) == m and s not in want_input for s in site_list)
        for m in modules
    }
    out: dict[Any, list[Any]] = {s: [] for s in site_list}
    with _prep_left_pad(tok):
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start:start + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True,
                      truncation=True, max_length=1024).to(device)
            with torch.no_grad(), TraceDict(
                model, list(modules), retain_input=retain_input, retain_output=retain_output
            ) as tr:
                model(**enc)
            keep = enc["attention_mask"].detach().cpu().bool()   # [B, T]; True on real tokens
            for b in range(keep.shape[0]):
                if not bool(keep[b].any()):
                    raise ValueError(
                        f"capture_token_matrix: prompt {start + b} tokenizes to zero real tokens — "
                        f"there are no positions to contract over"
                    )
            for s in site_list:
                trace = tr[sites_mod.module_name(s, wb.layout)]
                h = trace.input if s in want_input else trace.output
                if isinstance(h, tuple):
                    h = h[0]
                h = h.detach().float().cpu()                     # [B, T, H]
                for b in range(h.shape[0]):
                    out[s].append(h[b][keep[b]].contiguous())     # [T_real, H]
    return out


# --- the three deferred-kind capture leaves (attn_pattern / lens_readout / sae_feature) ----------
#
# The general :func:`capture` reads a single ``[N, H]`` activation slice per site and fails loud on
# these three kinds because each has a DIFFERENT shape / needs a different read than a residual-stream
# slice: an attention PATTERN is a ``[q, k]`` weight grid (a different hook — ``output_attentions``, not
# a module-output slice); a LENS readout is the residual UNEMBEDDED through ``lm_head`` (a ``[vocab]``
# distribution, not a hidden vector); an SAE FEATURE is a residual ENCODED through a fitted dictionary
# (a ``[]`` scalar feature code, and it needs the fitted :class:`primitives.Dictionary`, which the bare
# capture path does not hold). So each is its own capture leaf with its own return shape, addressed by
# the SAME L1 :class:`sites.Site` kinds (no new addressing) — ``capture`` still rejects them (its
# contract is the uniform ``[N, H]`` matrix the direction/probe fits consume).


def capture_attn_pattern(
    wb: WhiteBox, prompts: list[str], site_list: list[Any], *, batch_size: int = 16,
    key_span: Sequence[int] | None = None,
) -> dict[Any, Any]:
    """Capture the per-head attention PATTERN at each ``attn_pattern`` site.

    Returns ``{site: [N, T]}`` — for each prompt, the post-softmax attention WEIGHTS from the query
    position ``site.pos`` (``None``/``"last"`` ⇒ the genuine last token, byte-identical to the
    ``h[:, -1, :]`` residual default; an int ⇒ that position) over the key axis, at the addressed
    ``site.head`` if given (else averaged over heads — the whole-pattern read the optional-head address
    names). The weights are read via ``output_attentions=True`` on the forward (the attention module's
    post-softmax probabilities ``[B, num_heads, q, k]``), NOT a module-output slice, so this is a
    separate leaf from :func:`capture`.

    Left-padded so the query position −1 is the genuine last token; the key axis spans the padded
    sequence length ``T`` (the raw attention grid width — pad-key columns read ≈0 under the model's
    causal + pad masking). Each batch pads only to its OWN longest prompt, so different batches
    produce different key-axis widths; the per-batch slices are right-padded with ZERO weight to the
    widest batch before concatenation (:func:`_cat_pad_key_axis`) — a zero column carries no
    attention mass, exactly like a masked pad-key column, so span-mass reads are unaffected.

    **``key_span`` — the span-RENORMALIZED read (default ``None`` = off, the whole-row read above,
    byte-unchanged).** When a key span is given the returned rows are ``[N, S]`` (``S =
    len(key_span)``). ``key_span`` is **PROMPT-RELATIVE**: entry ``j`` names the ``j``-th token of
    each prompt's OWN tokenization (no padding), and the leaf maps it onto the left-padded grid
    with each row's own pad offset (``offset_i = W − L_i``, read off the batch's attention mask by
    :func:`_left_pad_offsets`, so column ``offset_i + j`` is prompt token ``j`` in every row of
    every batch). Batching and padding happen INSIDE this leaf — the padded width ``W`` is
    per-batch and never returned — so an absolute padded-grid column is not something a caller
    could supply correctly; the per-row offset mapping is what makes the parameter name the same
    tokens in every row. Each mapped row is RESTRICTED to those key columns and renormalized to sum
    to 1 over them (:func:`renormalize_over_span`). Two properties are load-bearing and are exactly
    why this lives at the capture leaf rather than in a method:

    * **the headless address is head-averaged BEFORE the span renormalization.** The head reduction
      happens in :func:`_slice_attn_pattern` (the existing whole-pattern convention for a headless
      ``attn_pattern`` address), and the span renormalization is applied to that averaged row — so
      the headless statistic is average-then-renormalize. The two reductions do not commute; a
      PER-HEAD span statistic (restrict-and-renormalize each head's own row — the reduction order
      AttenTD's attention entropy uses, see :func:`attn_span_entropy`) is a different,
      also-legitimate statistic and is addressed EXPLICITLY with ``site.head``, one site per head,
      reduced per head — never silently through the headless address.
    * **renormalize over the span**, because a sub-row of a causal attention matrix does not sum to
      1 (the query also attends outside the span). Reading entropy / mass off an un-renormalized
      sub-row silently mixes "how peaked inside the span" with "how much total mass the span got".

    The span is the CALLER's (the engine stays hypothesis-blind): a query position picked with
    ``site.pos`` plus a contiguous prompt-token key span is how a decoded-token-over-prompt-span
    profile is addressed — the engine never decides which positions are "the prompt". Every layer is
    one site, so a per-layer profile is one call with one site per layer.

    **Fail-loud runtime guards:** an empty ``site_list``/``prompts`` raises; a non-``attn_pattern``
    site raises (wrong leaf); an out-of-range ``pos`` (query) or ``head`` raises; an empty /
    non-increasing / negative ``key_span`` raises, and a span entry past a prompt's OWN token
    length (its offset-mapped column falls outside the grid), or a span carrying zero attention
    mass, raises inside :func:`renormalize_over_span` (never a silently truncated, pad-read, or
    nan-normalized distribution).

    **Requires ``attn_implementation="eager"``** — same as the whole-row read: an SDPA/flash path
    returns no attention weights and :func:`_attn_weights` fails loud there. Load with
    :func:`load_white_box(..., attn_implementation="eager")` (the method side reaches it as
    ``ctx.white_box(eager=True)``).

    **Truncation:** prompts are tokenized at ``max_length=``:data:`CAPTURE_MAX_LENGTH`. A caller that
    derives its span from an UNTRUNCATED tokenization must check its span against that constant (by
    importing it — never by re-spelling the number), because a span column past the ceiling simply
    does not exist in the padded grid here.
    """
    import torch

    from cmt.engine import sites as sites_mod

    if not site_list:
        raise ValueError("capture_attn_pattern() needs at least one site (empty site_list)")
    if not prompts:
        raise ValueError("capture_attn_pattern() needs at least one prompt (empty prompts)")
    for s in site_list:
        if s.kind != "attn_pattern":
            raise ValueError(
                f"capture_attn_pattern reads only 'attn_pattern' sites, got kind {s.kind!r}"
            )
        if s.head is not None and s.head >= wb.num_heads:
            raise IndexError(f"head {s.head} out of range for {wb.num_heads} attention heads")
    if key_span is not None:
        _validate_key_span(key_span)

    model, tok = wb.model, wb.tokenizer
    device = next(model.parameters()).device
    modules = {sites_mod.module_name(s, wb.layout) for s in site_list}
    acc: dict[Any, list[Any]] = {s: [] for s in site_list}
    with _prep_left_pad(tok):
        for start in range(0, len(prompts), batch_size):
            enc = tok(prompts[start:start + batch_size], return_tensors="pt", padding=True,
                      truncation=True, max_length=CAPTURE_MAX_LENGTH).to(device)
            with torch.no_grad(), TraceDict(model, list(modules), retain_output=True) as tr:
                model(**enc, output_attentions=True)
            offsets = _left_pad_offsets(enc["attention_mask"]) if key_span is not None else None
            for s in site_list:
                trace = tr[sites_mod.module_name(s, wb.layout)]
                attn = _attn_weights(trace.output)   # [B, num_heads, q, k]
                row = _slice_attn_pattern(attn, s, wb.num_heads, sites_mod)
                if key_span is not None:
                    # The head reduction already happened above; map the PROMPT-RELATIVE span onto
                    # each row's own left-padded columns, then renormalize the AVERAGED row.
                    row = _renormalize_rows_over_span(row, key_span, offsets=offsets)
                acc[s].append(row)
    return {s: _cat_pad_key_axis(acc[s]) for s in site_list}


def ensure_eager_attention(model: Any) -> None:
    """Force the eager attention implementation on an ALREADY-LOADED victim (LOAD/CONFIG flag; no torch).

    The post-load counterpart of :func:`_model_load_kwargs`'s ``attn_implementation="eager"`` — the
    SAME flag, reached at the only moment a consumer that did NOT load the model itself can reach it.

    The ONE funnel for "this read needs post-softmax attention weights, and the model in my hand may
    not expose them". Only the eager self-attention path surfaces ``output_attentions``; an
    SDPA/flash forward returns no maps at all, so a consumer that skipped this would either fail loud
    downstream (:func:`_attn_weights`) or — worse — silently read a different tensor. Homed HERE,
    beside the leaves whose contract names the requirement (:func:`capture_attn_pattern` — BYE's
    per-layer span profile — :func:`capture_attn_grid` / :func:`knockout_attn_forward`, and the
    last-layer partial-LRP map of attdef / attdef_mitigation), rather than package-private in one
    method: the load-time flag is available only to callers that LOAD the victim
    (``load_white_box(..., attn_implementation="eager")`` / ``InterpContext.white_box(eager=True)``),
    and the kinds whose context has no eager slot (``DefenseContext.white_box()``, and any consumer
    handed an already-loaded ``wb``) can reach eager ONLY by flipping it here. Two spellings of the
    flip would drift on the transformers version that retires ``set_attn_implementation``, and the
    method that kept the stale fallback would read a fused-kernel forward that quietly yields nothing.

    Idempotent (a no-op once eager). Uses ``set_attn_implementation`` (transformers 4.56's public
    switch, which re-dispatches every self-attention module) and falls back to setting the config
    attribute the attention interface reads at forward time (the top config + any nested module
    config). No top-level torch import — only method calls on the passed model — so importing this
    module stays engine-free for a metadata reader.

    **It is a load/config flag, NOT a statistic change**: eager is the reference softmax kernel, so
    every value a consumer reads under it is identical in definition to the fused path's; only the
    weights' VISIBILITY differs. It re-keys nothing (no node hash carries it)."""
    if getattr(model.config, "_attn_implementation", None) == "eager":
        return
    setter = getattr(model, "set_attn_implementation", None)
    if callable(setter):
        setter("eager")
        return
    # Fallback (a transformers without the public setter): set the flag the per-forward attention
    # dispatch reads (``ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]``) on the top config
    # and every submodule that carries its own config — a sub-config is what a multimodal/hybrid
    # graph's decoder actually consults, so the top config alone would leave those modules fused.
    model.config._attn_implementation = "eager"
    for module in model.modules():
        sub = getattr(module, "config", None)
        if sub is not None:
            sub._attn_implementation = "eager"


def capture_attn_grid(
    wb: WhiteBox, id_rows: Sequence[Sequence[int]], site_list: list[Any], *, batch_size: int = 8,
) -> dict[Any, list[Any]]:
    """Per-row FULL ``[T, T]`` post-softmax attention GRID at each site — ``{site: [tensor, ...]}``.

    The whole-grid sibling of :func:`capture_attn_pattern`, which returns ONE query ROW (``[N, T]``,
    the weights from a single query position). Some statistics are defined over the whole query×key
    matrix and a single row is not a projection of them: LLMScan's Definition 2 token-level causal
    effect is the Euclidean distance between the ORIGINAL and INTERVENED attention scores of a
    selected head, and the concrete realization flattens the entire ``[q, k]`` grid before taking the
    norm. Substituting the last query row would silently change that statistic — the same magnitude of
    edit as swapping a Gram matrix for a pooled vector — so the grid read is its own leaf with its own
    return SHAPE, not a keyword on the row leaf.

    **It takes INPUT IDS, not prompt strings, and that is the point.** The read this leaf exists for
    is a COUNTERFACTUAL COMPARISON: run a sequence, run it again with one input id replaced, and
    difference the two grids. That comparison is only defined when the two runs have the SAME
    sequence length, and an id-level substitution is the only way to guarantee it — decoding a
    substituted sequence back to text and re-tokenizing can change the token count (a merge across the
    substitution boundary), which would either crash the difference or, worse, silently compare grids
    of different provenance. So the caller owns the tokenization (and therefore owns which positions
    are special/intervenable) and hands this leaf exact id rows.

    Every row must have the SAME length, which is checked and fails loud. That makes the batch
    padding-free by construction, so — unlike :func:`capture_attn_pattern` /
    :func:`capture_token_matrix` — there is no mask crop and no pad column to reason about: the
    returned grid is exactly ``[T, T]`` where ``T = len(id_rows[0])``. A ragged call is the caller
    having built a variant that changed the length, which is exactly the bug the fixed-length contract
    exists to surface: batch the variants of ONE prompt together (they are equal-length by
    construction) and call once per prompt.

    Returns one CPU float32 tensor per row, in ``id_rows`` order, at the addressed ``site.head`` if
    given (else averaged over heads — the same whole-pattern convention the optional head address
    names in :func:`capture_attn_pattern`).

    **Requires ``attn_implementation="eager"``** — an SDPA/flash path returns no attention weights and
    :func:`_attn_weights` fails loud there. Reach it with
    ``load_white_box(..., attn_implementation="eager")``, ``InterpContext.white_box(eager=True)``, or
    :func:`ensure_eager_attention` on an already-loaded model.

    **Fail-loud runtime guards:** an empty ``site_list`` / ``id_rows`` raises; a ragged ``id_rows``
    raises; an empty id row raises (an empty grid has no entries to reduce over, and every statistic
    over it would be a fabricated zero rather than a missing value); a non-``attn_pattern`` site
    raises (wrong leaf); a ``pos``-carrying site raises (this leaf returns ALL query positions, so a
    query address would silently not apply); an out-of-range ``head`` raises; duplicate sites raise."""
    import torch

    from cmt.engine import sites as sites_mod

    if not site_list:
        raise ValueError("capture_attn_grid() needs at least one site (empty site_list)")
    if not id_rows:
        raise ValueError("capture_attn_grid() needs at least one id row (empty id_rows)")
    widths = {len(r) for r in id_rows}
    if len(widths) != 1:
        raise ValueError(
            f"capture_attn_grid() needs EQUAL-LENGTH id rows (got lengths {sorted(widths)}); the "
            f"grid difference this leaf serves is undefined across a length change, and padding to "
            f"the longest row would compare a padded grid with an unpadded one"
        )
    if not id_rows[0]:
        raise ValueError(
            "capture_attn_grid() got zero-length id rows — an empty grid has no attention entries "
            "to reduce over, and every statistic over it would be a fabricated zero"
        )
    for s in site_list:
        if s.kind != "attn_pattern":
            raise ValueError(
                f"capture_attn_grid reads only 'attn_pattern' sites, got kind {s.kind!r}"
            )
        if s.pos is not None:
            raise ValueError(
                f"capture_attn_grid returns ALL query positions; site pos={s.pos!r} would silently "
                f"not apply — leave pos unset (use capture_attn_pattern() for a single query row)"
            )
        if s.head is not None and s.head >= wb.num_heads:
            raise IndexError(f"head {s.head} out of range for {wb.num_heads} attention heads")
    if len(set(site_list)) != len(site_list):
        raise ValueError(f"capture_attn_grid got duplicate sites in {site_list!r} — deduplicate them")

    model = wb.model
    device = next(model.parameters()).device
    modules = {sites_mod.module_name(s, wb.layout) for s in site_list}
    out: dict[Any, list[Any]] = {s: [] for s in site_list}
    for start in range(0, len(id_rows), batch_size):
        chunk = [list(r) for r in id_rows[start:start + batch_size]]
        ids = torch.tensor(chunk, dtype=torch.long, device=device)
        mask = torch.ones_like(ids)          # padding-free by the equal-length contract above
        with torch.no_grad(), TraceDict(model, list(modules), retain_output=True) as tr:
            model(input_ids=ids, attention_mask=mask, output_attentions=True)
        for s in site_list:
            trace = tr[sites_mod.module_name(s, wb.layout)]
            attn = _attn_weights(trace.output)                  # [B, num_heads, q, k]
            grids = (
                attn[:, s.head] if s.head is not None else attn.mean(dim=1)
            ).detach().float().cpu()                            # [B, T, T]
            for b in range(grids.shape[0]):
                out[s].append(grids[b].contiguous())
    return out


# --- the span-renormalized attention profile + its entropy (torch-free reductions) ---------------
#
# A sub-row of a causal attention matrix is NOT a probability distribution: the query spends mass
# outside the span too. Every span-scoped read therefore needs the same two steps, in the same order
# — restrict to the span, renormalize over it — and then the same entropy convention on the result.
# Both are spelled ONCE here, as pure-Python reductions over plain float sequences (no torch), so the
# statistic itself is CPU-unit-testable with no model, no GPU, and no tensor fixture; the tensor path
# in :func:`capture_attn_pattern` routes every row through the SAME function rather than re-deriving
# the formula in torch (one formula, one direction convention).


def _validate_key_span(span: Sequence[int]) -> None:
    """Construction guard for a key span: non-empty, non-negative, strictly increasing.

    Strictly increasing rules out both duplicates (which would double-count a key column's mass in
    the renormalization denominator) and caller-order surprises (the returned column order IS the
    span order, so a shuffled span would silently permute the profile). Contiguity is the caller's
    convention — a contiguous prompt-token span is the intended use, but a non-contiguous ordered key
    set is a legitimate generalization and is not rejected here."""
    if len(span) == 0:
        raise ValueError(
            "key_span must name at least one key position; an empty span has no distribution to "
            "renormalize (returning an empty row would read as 'measured nothing', not 'no mass')"
        )
    for i, k in enumerate(span):
        if isinstance(k, bool) or not isinstance(k, int):
            raise ValueError(f"key_span entries must be ints, got {k!r} at index {i}")
        if k < 0:
            raise ValueError(f"key_span entries must be >= 0, got {k} at index {i}")
        if i > 0 and k <= span[i - 1]:
            raise ValueError(
                f"key_span must be strictly increasing (no duplicates, caller order == column "
                f"order), got {span[i - 1]} then {k} at index {i}"
            )


def renormalize_over_span(pattern_row: Sequence[float], span: Sequence[int]) -> list[float]:
    """Restrict an attention row to ``span`` and renormalize it to a distribution over the span.

    ``pattern_row`` is one query's post-softmax weights over the FULL key axis (already head-reduced
    — see :func:`capture_attn_pattern`); ``span`` names the key columns to keep, in order. Returns
    ``len(span)`` floats summing to 1: ``row[k] / Σ_{j∈span} row[j]``.

    Torch-free and model-free on purpose — this is the whole statistic, so it is unit-testable on a
    hand-written list. Fails loud rather than fabricating a distribution:

    * a span index past the row's width raises (a silently dropped column would shrink the
      denominator and inflate every surviving weight);
    * a negative weight raises (a post-softmax row is non-negative; a negative entry means the caller
      handed in something that is not an attention row);
    * ZERO total mass on the span raises — ``0/0`` is not "uniform" and not "no attention", it is an
      unmeasured span (all-pad key columns, or a span outside the causal window)."""
    _validate_key_span(span)
    width = len(pattern_row)
    values: list[float] = []
    for k in span:
        if k >= width:
            raise IndexError(
                f"key_span position {k} out of range for an attention row of width {width} — a "
                f"silently dropped column would shrink the denominator and inflate every surviving "
                f"weight (at the capture leaf this means a PROMPT-RELATIVE span entry past the "
                f"prompt's own token length)"
            )
        v = float(pattern_row[k])
        if v < 0.0:
            raise ValueError(
                f"attention weight {v!r} at key {k} is negative; a post-softmax row is non-negative "
                f"(this row is not an attention pattern)"
            )
        values.append(v)
    total = math.fsum(values)
    if total <= 0.0:
        raise ValueError(
            f"key_span {list(span)!r} carries ZERO attention mass, so it has no distribution to "
            f"renormalize; 0/0 is not a uniform span and not a null result, it is an unmeasured one "
            f"(an all-pad span, or a span outside the query's causal window)"
        )
    return [v / total for v in values]


def attn_span_entropy(distribution: Sequence[float], *, tol: float = 1e-4) -> float:
    """The natural-log Shannon entropy of a span-renormalized attention distribution.

    ``0.0`` for a one-hot row (the query puts all its span mass on one key) and ``log(S)`` — the
    maximum — for a uniform row over ``S`` keys, so the value reads directly as "how many span keys
    are genuinely in contention". Zero-weight entries contribute ``0`` (the ``0 log 0 == 0``
    convention), never a nan.

    **Anchor:** the attention-entropy read of AttenTD (Lyu et al. 2022, "A Study of the Attention
    Abnormality in Trojaned BERTs", ``vendor/papers/attentd``) — a trigger token hijacking the
    attention focus shows as a LOW-entropy (peaked) pattern. AttenTD computes the entropy PER HEAD
    and then averages the per-head values over its focus-drifting heads; with this leaf that
    per-head order is reached by addressing ``site.head`` (one ``attn_pattern`` site per head) and
    reducing per head on the method side, while a headless address yields the entropy of the
    head-AVERAGED pattern — a related but different reduction order (the two do not commute; see
    :func:`capture_attn_pattern`).

    Torch-free / model-free: the input is the plain float list :func:`renormalize_over_span` returns.

    **Second consumer, deliberately routed here rather than re-spelled:** CLIBE's Eq. 10 — the
    discrete entropy of a quantized logit-difference distribution
    (``cmt.methods.defenses.clibe.defense.quantized_entropy``) — is the same ``-Σ p log p`` reduction
    over a different distribution. Its BINNING is CLIBE's own statistic and lives at that method; the
    entropy is this leaf. The name is span-flavored for the first consumer, but the contract (a
    normalized non-negative distribution in, natural-log Shannon entropy out) is general, and a second
    spelling of Shannon entropy in the tree is exactly what routing through the home prevents.

    **It requires an already-renormalized row and says so.** An empty input raises (the entropy of
    nothing is not ``0.0`` — that would read as "perfectly peaked", the opposite of "unmeasured"),
    and a row that does not sum to 1 within ``tol`` raises: passing a RAW sub-row of a causal
    attention matrix is the exact mistake this guard exists for — it sums to whatever mass the span
    happened to get, and its "entropy" would silently blend peakedness with total mass. ``tol``
    defaults loose enough to absorb the float32 round-trip of a wide span and far tighter than the
    orders-of-magnitude miss an un-renormalized sub-row shows."""
    if len(distribution) == 0:
        raise ValueError(
            "attn_span_entropy of an empty distribution is undefined; returning 0.0 would read as "
            "'perfectly peaked', the opposite of 'nothing was measured'"
        )
    values = [float(p) for p in distribution]
    for i, p in enumerate(values):
        if p < 0.0:
            raise ValueError(f"attn_span_entropy got a negative weight {p!r} at index {i}")
    total = math.fsum(values)
    if abs(total - 1.0) > tol:
        raise ValueError(
            f"attn_span_entropy needs a RENORMALIZED distribution (sum 1 within {tol}), got sum "
            f"{total!r}. A raw sub-row of a causal attention matrix does not sum to 1 — renormalize "
            f"it over the span first (renormalize_over_span), or the entropy silently mixes "
            f"peakedness with how much total mass the span received."
        )
    return -math.fsum(p * math.log(p) for p in values if p > 0.0)


def _left_pad_offsets(attention_mask: Any) -> list[int]:
    """Per-row pad offsets of a LEFT-padded ``[B, W]`` attention mask: ``offset_i = W − L_i``.

    Row ``i``'s prompt occupies columns ``[W − L_i, W)`` of the padded grid (``L_i`` = the row's
    real token count, the mask's row sum), so prompt token ``j`` sits at column ``offset_i + j`` —
    the mapping that makes a PROMPT-RELATIVE key span name the same tokens in every row of every
    batch (each batch pads to its OWN width, so the offsets are per batch AND per row)."""
    width = int(attention_mask.shape[1])
    return [width - int(m.sum()) for m in attention_mask]


def _renormalize_rows_over_span(
    rows: Any, span: Sequence[int], offsets: Sequence[int] | None = None
) -> Any:
    """Apply :func:`renormalize_over_span` to every row of a ``[B, k]`` attention slice → ``[B, S]``.

    The tensor-path adapter: it converts each row to plain floats and routes it through the ONE
    torch-free formula rather than re-deriving the restrict-then-renormalize in torch (a second
    spelling of a statistic drifts silently — the returned rows would still look like a
    distribution). ``offsets`` (one per row — :func:`_left_pad_offsets`) shifts the PROMPT-RELATIVE
    ``span`` onto each row's own left-padded columns; ``None`` applies the span as absolute columns
    (a hand-built unpadded grid). Returns CPU float32, matching the whole-row read's dtype."""
    import torch

    out: list[list[float]] = []
    for i, row in enumerate(rows.tolist()):
        offset = 0 if offsets is None else int(offsets[i])
        eff_span = [offset + k for k in span]
        out.append(renormalize_over_span(row, eff_span))
    return torch.tensor(out, dtype=torch.float32)


def _cat_pad_key_axis(chunks: list[Any]) -> Any:
    """Concatenate per-batch ``[B, k]`` attention-pattern slices whose key axes may differ.

    Each :func:`capture_attn_pattern` batch is tokenized with ``padding=True`` — padded to its OWN
    longest prompt — so two batches of the same prompt list can carry different key-axis widths
    ``k`` (the raw attention grid width is per-batch). A bare ``torch.cat`` fails loud on the ragged
    axis; this pads every slice on the RIGHT with ZERO attention weight up to the widest batch
    before concatenating. Right-padding appends key columns carrying no mass (byte-identical
    behavior to a masked pad-key column, and to the pre-pad values at every existing column), so a
    span-mass consumer indexing from the left reads exactly what it read per-batch. A uniform-width
    list (a single batch, or same-length batches) concatenates to the identical tensor a bare
    ``torch.cat`` produced."""
    import torch

    k_max = max(int(c.shape[1]) for c in chunks)
    return torch.cat(
        [
            c if int(c.shape[1]) == k_max
            else torch.nn.functional.pad(c, (0, k_max - int(c.shape[1])))
            for c in chunks
        ],
        dim=0,
    )


def _attn_weights(output: Any) -> Any:
    """Pull the ``[B, num_heads, q, k]`` post-softmax attention weights from a self_attn output.

    A self-attention module returns ``(attn_output, attn_weights[, past_kv])`` when the forward was run
    with ``output_attentions=True``. The weights are the 4-D element; a 2-tuple ``(out, weights)`` and a
    3-tuple both carry them at index 1. Fails loud if the weights are absent (``None`` — the model did
    not surface attentions, e.g. an SDPA path with attentions disabled), so a missing pattern is never
    silently read as an empty tensor."""
    weights = None
    if isinstance(output, tuple):
        for elem in output:
            if hasattr(elem, "dim") and elem.dim() == 4:
                weights = elem
                break
    if weights is None:
        raise ValueError(
            "attention weights unavailable on the self_attn output (run the forward with "
            "output_attentions=True and an attention impl that returns weights, e.g. eager)"
        )
    return weights


def _slice_attn_pattern(attn: Any, site: Any, num_heads: int, sites_mod: Any) -> Any:
    """Slice ``[B, num_heads, q, k]`` attention weights to the ``(pos[, head])`` a site addresses → ``[B, T]``.

    Resolves ``site.pos`` against the query axis length (``None``/``"last"`` ⇒ the last query token; an
    int ⇒ that position, bounds-checked) and selects the addressed head's row over the key axis; a
    headless ``attn_pattern`` address averages the pattern over heads (the whole-pattern read).
    Returns a detached CPU float32 ``[B, k]`` slice."""
    q_len = attn.shape[2]
    q_pos = sites_mod.resolve_pos(site, q_len)   # raises on an out-of-range int / unsupported keyword
    if site.head is not None:
        if site.head >= num_heads:
            raise IndexError(f"head {site.head} out of range for {num_heads} attention heads")
        row = attn[:, site.head, q_pos, :]        # [B, k]
    else:
        row = attn[:, :, q_pos, :].mean(dim=1)    # [B, k] averaged over heads (whole-pattern read)
    return row.detach().float().cpu()


def capture_lens_readout(
    wb: WhiteBox, prompts: list[str], site_list: list[Any], *, batch_size: int = 16,
) -> dict[Any, Any]:
    """Capture the logit-LENS readout at each ``lens_readout`` site.

    Returns ``{site: [N, vocab]}`` — for each prompt, the intermediate residual at ``site``'s layer,
    UNEMBEDDED through the model's ``lm_head`` (the logit lens): the vocabulary logits an intermediate
    layer's residual would produce if read out directly. The residual is captured exactly like
    :func:`capture` (the same block-output hook + ``pos`` slicing — ``None``/``"last"`` ⇒ the genuine
    last token), then projected through ``lm_head`` at read time (the residual is the addressing
    target; ``module_name`` resolves ``lens_readout`` to its residual block). A final-norm is applied
    before the unembedding when the model exposes one (``model.model.norm`` — the standard decoder-LM
    pre-unembedding RMSNorm/LayerNorm), so the readout matches the model's own logit computation.

    **Fail-loud runtime guards:** an empty ``site_list``/``prompts`` raises; a non-``lens_readout`` site
    raises (wrong leaf); an out-of-range ``pos`` raises."""
    import torch

    from cmt.engine import sites as sites_mod

    if not site_list:
        raise ValueError("capture_lens_readout() needs at least one site (empty site_list)")
    if not prompts:
        raise ValueError("capture_lens_readout() needs at least one prompt (empty prompts)")
    for s in site_list:
        if s.kind != "lens_readout":
            raise ValueError(
                f"capture_lens_readout reads only 'lens_readout' sites, got kind {s.kind!r}"
            )

    model, tok = wb.model, wb.tokenizer
    device = next(model.parameters()).device
    lm_head = _lm_head(model, wb.layout)
    final_norm = _final_norm(model, wb.layout)
    modules = {sites_mod.module_name(s, wb.layout) for s in site_list}
    acc: dict[Any, list[Any]] = {s: [] for s in site_list}
    with _prep_left_pad(tok):
        for start in range(0, len(prompts), batch_size):
            enc = tok(prompts[start:start + batch_size], return_tensors="pt", padding=True,
                      truncation=True, max_length=1024).to(device)
            with torch.no_grad(), TraceDict(model, list(modules), retain_output=True) as tr:
                model(**enc)
            for s in site_list:
                h = tr[sites_mod.module_name(s, wb.layout)].output
                if isinstance(h, tuple):
                    h = h[0]                                   # [B, T, H] the residual at the layer
                seq_len = h.shape[1]
                pos = sites_mod.resolve_pos(s, seq_len)        # raises on out-of-range / unsupported
                resid = h[:, pos, :]                           # [B, H]
                if final_norm is not None:
                    resid = final_norm(resid)
                logits = lm_head(resid)                        # [B, vocab] the logit-lens readout
                acc[s].append(logits.detach().float().cpu())
    return {s: torch.cat(acc[s], dim=0) for s in site_list}


def capture_tuned_lens_readout(
    wb: WhiteBox, prompts: list[str], site_list: list[Any], probe: Any, *, batch_size: int = 16,
) -> dict[Any, Any]:
    """Capture the TUNED-lens readout at each ``lens_readout`` site (Belrose et al. 2023).

    A byte-for-byte copy of :func:`capture_lens_readout` with ONE added line: the intermediate residual
    is passed through the fitted per-layer affine translator (``probe.apply(resid, layer)``,
    :class:`tuned_lens_fit.TunedLensProbe`) BEFORE the final-norm + unembedding. A ZERO-INIT probe makes
    ``apply`` the identity, so this reduces EXACTLY to :func:`capture_lens_readout` (the tuned lens
    starts at the logit lens). ``probe`` is the fitted translators; the caller fits it once
    (``TunedLensProbe.fit``, imported-checkpoint scoped). Same ``{site: [N, vocab]}`` shape + fail-loud guards."""
    import torch

    from cmt.engine import sites as sites_mod

    if not site_list:
        raise ValueError("capture_tuned_lens_readout() needs at least one site (empty site_list)")
    if not prompts:
        raise ValueError("capture_tuned_lens_readout() needs at least one prompt (empty prompts)")
    for s in site_list:
        if s.kind != "lens_readout":
            raise ValueError(
                f"capture_tuned_lens_readout reads only 'lens_readout' sites, got kind {s.kind!r}"
            )

    model, tok = wb.model, wb.tokenizer
    device = next(model.parameters()).device
    lm_head = _lm_head(model, wb.layout)
    final_norm = _final_norm(model, wb.layout)
    modules = {sites_mod.module_name(s, wb.layout) for s in site_list}
    acc: dict[Any, list[Any]] = {s: [] for s in site_list}
    with _prep_left_pad(tok):
        for start in range(0, len(prompts), batch_size):
            enc = tok(prompts[start:start + batch_size], return_tensors="pt", padding=True,
                      truncation=True, max_length=1024).to(device)
            with torch.no_grad(), TraceDict(model, list(modules), retain_output=True) as tr:
                model(**enc)
            for s in site_list:
                h = tr[sites_mod.module_name(s, wb.layout)].output
                if isinstance(h, tuple):
                    h = h[0]                                   # [B, T, H] the residual at the layer
                seq_len = h.shape[1]
                pos = sites_mod.resolve_pos(s, seq_len)        # raises on out-of-range / unsupported
                resid = h[:, pos, :]                           # [B, H]
                resid = probe.apply(resid, int(s.layer))       # the ONE added line: the tuned translator
                if final_norm is not None:
                    resid = final_norm(resid)
                logits = lm_head(resid)                        # [B, vocab] the tuned-lens readout
                acc[s].append(logits.detach().float().cpu())
    return {s: torch.cat(acc[s], dim=0) for s in site_list}


def capture_sae_feature(
    wb: WhiteBox, prompts: list[str], site_list: list[Any], dictionaries: dict[str, Any], *,
    batch_size: int = 16,
) -> dict[Any, Any]:
    """Capture the fitted-dictionary FEATURE code at each ``sae_feature`` site.

    Returns ``{site: [N]}`` — for each prompt, the value of dictionary feature ``site.feat`` (over the
    fitted :class:`primitives.Dictionary` named ``site.dict_id``) on the residual at ``site``'s layer.
    The residual is captured exactly like :func:`capture` (the same block-output hook + ``pos``
    slicing), then ENCODED through the dictionary (``sae_encode`` — the ReLU-gated sparse code) and the
    addressed feature's code value read out. ``dictionaries`` maps ``dict_id`` → a fitted
    :class:`primitives.Dictionary` (the bare capture path does not hold the fitted dictionary — the
    caller supplies it, exactly why the general :func:`capture` fails loud on ``sae_feature``).

    **Fail-loud runtime guards:** an empty ``site_list``/``prompts`` raises; a non-``sae_feature`` site
    raises (wrong leaf); a ``dict_id`` with no supplied dictionary raises; a ``feat``/``layer`` that
    disagrees with the dictionary, or an out-of-range ``pos``, raises."""
    import torch

    from cmt.engine import primitives as primitives_mod
    from cmt.engine import sites as sites_mod

    if not site_list:
        raise ValueError("capture_sae_feature() needs at least one site (empty site_list)")
    if not prompts:
        raise ValueError("capture_sae_feature() needs at least one prompt (empty prompts)")
    for s in site_list:
        if s.kind != "sae_feature":
            raise ValueError(
                f"capture_sae_feature reads only 'sae_feature' sites, got kind {s.kind!r}"
            )
        if s.dict_id not in dictionaries:
            raise KeyError(
                f"no fitted dictionary supplied for dict_id {s.dict_id!r}; capture_sae_feature needs "
                f"the fitted Dictionary (the bare capture path does not hold it)"
            )
        d = dictionaries[s.dict_id]
        if int(getattr(d, "layer", s.layer)) != int(s.layer):
            raise ValueError(
                f"sae_feature site layer {s.layer} != dictionary {s.dict_id!r} fit layer {d.layer}"
            )
        if s.feat is None or s.feat >= d.num_features:
            raise IndexError(
                f"feature {s.feat} out of range for dictionary {s.dict_id!r} "
                f"({d.num_features} features)"
            )

    model, tok = wb.model, wb.tokenizer
    device = next(model.parameters()).device
    modules = {sites_mod.module_name(s, wb.layout) for s in site_list}
    acc: dict[Any, list[Any]] = {s: [] for s in site_list}
    with _prep_left_pad(tok):
        for start in range(0, len(prompts), batch_size):
            enc = tok(prompts[start:start + batch_size], return_tensors="pt", padding=True,
                      truncation=True, max_length=1024).to(device)
            with torch.no_grad(), TraceDict(model, list(modules), retain_output=True) as tr:
                model(**enc)
            for s in site_list:
                h = tr[sites_mod.module_name(s, wb.layout)].output
                if isinstance(h, tuple):
                    h = h[0]                                   # [B, T, H] the residual at the layer
                seq_len = h.shape[1]
                pos = sites_mod.resolve_pos(s, seq_len)        # raises on out-of-range / unsupported
                resid = h[:, pos, :]                           # [B, H]
                code = primitives_mod.sae_encode(resid, dictionaries[s.dict_id])   # [B, F]
                acc[s].append(code[:, s.feat].detach().float().cpu())             # [B] the feature code
    return {s: torch.cat(acc[s], dim=0) for s in site_list}


def apply_feature_substitutions(
    wb: WhiteBox, prompts: list[str], substitutions: list[tuple[Any, Any, float]], max_new_tokens: int,
    *, batch_size: int = 16,
) -> list[str]:
    """Greedy-generate with per-``sae_feature``-site feature SUBSTITUTIONS applied.

    The EDIT leaf for the ``sae_feature`` kind (the kind's use side): ``substitutions`` is
    ``[(site, dictionary, new_value)]`` where ``site`` is an ``sae_feature`` address and ``dictionary``
    its fitted :class:`primitives.Dictionary`. Each substitution edits the LIVE residual at ``site``'s
    layer along ONLY feature ``site.feat``'s decoder direction (``feature_substitute`` — LOCAL: every
    other feature's contribution is byte-unchanged), realized through the closed-registry
    ``feature_substitute`` op applied at the residual module ``module_name(site)`` resolves to (the
    dictionary's encode/decode is applied at use time; the SAE address is not a directly-hookable
    module, so the edit lands on its residual SOURCE). This is why the general :func:`apply_edits`
    rejects ``sae_feature`` — the feature edit needs the fitted dictionary, supplied here.

    **Fail-loud runtime guards:** an empty ``substitutions``/``prompts`` raises; a non-``sae_feature``
    site raises (wrong leaf); two substitutions on the same residual module raise (one would clobber
    the other); a ``feat``/``layer`` disagreeing with the dictionary raises. Per §10.3 the feature edit
    is applied at the residual module — sites whose residual layers collide fail loud."""
    from cmt.engine import hooks as hooks_mod
    from cmt.engine import primitives as primitives_mod
    from cmt.engine import sites as sites_mod

    if not substitutions:
        raise ValueError(
            "apply_feature_substitutions() needs at least one (site, dictionary, new_value) "
            "substitution (empty substitutions)"
        )
    if not prompts:
        raise ValueError("apply_feature_substitutions() needs at least one prompt (empty prompts)")
    seen_modules: set[str] = set()
    by_module: dict[str, Any] = {}
    for site, dictionary, new_value in substitutions:
        if site.kind != "sae_feature":
            raise ValueError(
                f"apply_feature_substitutions edits only 'sae_feature' sites, got kind {site.kind!r}"
            )
        if int(getattr(dictionary, "layer", site.layer)) != int(site.layer):
            raise ValueError(
                f"sae_feature site layer {site.layer} != dictionary {site.dict_id!r} fit layer "
                f"{dictionary.layer}"
            )
        if site.feat is None or site.feat >= dictionary.num_features:
            raise IndexError(
                f"feature {site.feat} out of range for dictionary {site.dict_id!r} "
                f"({dictionary.num_features} features)"
            )
        module = sites_mod.module_name(site, wb.layout)   # the residual block the feature edit lands on
        if module in seen_modules:
            raise ValueError(
                f"two feature substitutions target the same residual module {module!r} — one would "
                f"silently clobber the other; substitute distinct layers (or compose off-line)"
            )
        seen_modules.add(module)
        op = primitives_mod.build_op(
            "feature_substitute", dictionary=dictionary, feat=site.feat, new_value=new_value
        )
        # A residual-block output is a tuple; edit element 0 (the shared edit_output closure).
        by_module[module] = hooks_mod.residual_edit_hook(op, True)

    model, tok = wb.model, wb.tokenizer
    device = next(model.parameters()).device
    with _prep_left_pad(tok):
        return _generate_with_edits(
            model, tok, prompts, by_module, max_new_tokens, batch_size=batch_size, device=device,
        )


def _lm_head(model: Any, layout: Any) -> Any:
    """The unembedding head the logit lens projects an intermediate residual through.

    Resolved by the architecture's :class:`sites.Layout` (its ``lm_head`` module path — ``lm_head``
    on a Llama-style model, the GPT-NeoX head on Pythia), so the lens works across architectures."""
    try:
        head = get_module(model, layout.lm_head)
    except (AttributeError, KeyError, LookupError) as err:
        raise AttributeError(
            f"model has no {layout.lm_head!r}; the logit-lens readout needs the unembedding head"
        ) from err
    return head


def _final_norm(model: Any, layout: Any) -> Any:
    """The pre-unembedding final norm (from the architecture's :class:`sites.Layout`) if the model
    exposes one, else ``None``.

    A decoder LM applies a final RMSNorm/LayerNorm to the residual before the unembedding; applying it
    in the lens matches the model's own logit computation. The norm's module path is layout-driven
    (``model.norm`` on a Llama-style model, ``gpt_neox.final_layer_norm`` on GPT-NeoX). Returns
    ``None`` when the layout does not expose one (the readout then unembeds the raw residual — still a
    valid logit lens)."""
    try:
        return get_module(model, layout.final_norm)
    except (AttributeError, KeyError, LookupError):
        return None


def capture_grads(
    wb: WhiteBox,
    prompts: list[str],
    site_list: list[Any],
    scalar_from_logits: Callable[[Any], Any],
    *,
    batch_size: int = 16,
) -> dict[Any, Any]:
    """Capture ``d(scalar)/d(activation)`` at each site — one autograd-traced forward + one backward (§10.3).

    The gradient-attribution read EAP and sparse-feature-circuits compose (families §3.5): for each
    site, the gradient of a differentiable scalar reduction of the model's logits **w.r.t. the site's
    OUTPUT activation**. Unlike :func:`grad.grad_of_measure_wrt` (which differentiates w.r.t. an
    INJECTED leaf), this retains grad on the captured site activations and backprops the scalar onto
    them, so EAP can form ``((a_patch - a_clean) * grad).sum()`` elementwise (the ``IE^atp`` estimate).

    Returns ``{site: [N, H]}`` — the per-site gradient sliced at the site's ``pos`` (and ``head``), the
    SAME shape :func:`capture` returns, concatenated over the prompt batches. ``scalar_from_logits``
    reduces a batch's ``logits[B, T, V]`` to ONE differentiable scalar (e.g. the summed target
    first-token log-prob at the last position); it is called once per batch and backpropagated.

    Only OUTPUT-side residual-family sites are gradable — ``residual`` / ``mlp_out`` / ``logits`` — because
    the nethook substrate retains grad on the module OUTPUT, not its input (``retain_input`` copies
    detach). An input-side kind (``mlp_in`` / ``attn_head_out``) or a deferred-shape kind fails loud
    rather than silently returning no gradient.

    **Null-collapsing control (the grad.py contract):** a severed autograd path — a
    ``torch.no_grad`` forward, or a scalar that does not depend on the captured activation — leaves
    ``.grad`` ``None`` after backward → this RAISES, never a silently-substituted zero gradient (a
    silent zero is a fabricated null). The forward here is deliberately NOT wrapped in ``no_grad``.
    """
    import torch

    from cmt.engine import sites as sites_mod

    if not site_list:
        raise ValueError("capture_grads() needs at least one site (empty site_list)")
    if not prompts:
        raise ValueError("capture_grads() needs at least one prompt (empty prompts)")
    _GRADABLE = frozenset({"residual", "mlp_out", "logits"})
    for s in site_list:
        if s.kind not in _GRADABLE:
            raise ValueError(
                f"capture_grads reads gradients only on output-side residual-family sites "
                f"{sorted(_GRADABLE)} (the nethook substrate retains grad on the module OUTPUT, not "
                f"its input); got kind {s.kind!r}"
            )

    model, tok = wb.model, wb.tokenizer
    device = next(model.parameters()).device
    modules = {sites_mod.module_name(s, wb.layout) for s in site_list}
    acc: dict[Any, list[Any]] = {s: [] for s in site_list}
    with _prep_left_pad(tok):
        for start in range(0, len(prompts), batch_size):
            enc = tok(prompts[start:start + batch_size], return_tensors="pt", padding=True,
                      truncation=True, max_length=1024).to(device)
            # Deliberately NO torch.no_grad — the gradient must flow from the site activations to the
            # scalar; retain_grad=True keeps each captured OUTPUT tensor's .grad after backward.
            with TraceDict(model, list(modules), retain_output=True, retain_grad=True) as tr:
                out = model(**enc)
            logits = out.logits if hasattr(out, "logits") else out[0]
            scalar = scalar_from_logits(logits)
            if isinstance(scalar, torch.Tensor) and scalar.dim() != 0:
                scalar = scalar.reshape(())  # tolerate a size-1 tensor; a true non-scalar raises below
            if not (isinstance(scalar, torch.Tensor) and scalar.requires_grad):
                raise RuntimeError(
                    "capture_grads: the scalar does not require grad — the forward traced NO "
                    "differentiable path (a torch.no_grad forward / a detached reduction). The "
                    "null-collapsing control must fail loud, never return a zero gradient (a "
                    "fabricated null)."
                )
            scalar.backward()
            for s in site_list:
                out_t = tr[sites_mod.module_name(s, wb.layout)].output
                if isinstance(out_t, tuple):
                    out_t = out_t[0]
                g = out_t.grad
                if g is None:
                    raise RuntimeError(
                        f"capture_grads: grad is None at site {s!r} after backward — the autograd "
                        "path from this activation to the scalar was severed. The null-collapsing "
                        "control must fail loud, never return a zero gradient (a fabricated null)."
                    )
                acc[s].append(_slice_site(g, s, wb.num_heads, sites_mod))
    return {s: torch.cat(acc[s], dim=0) for s in site_list}


def build_knockout_mask(q_len: int, k_len: int, key_positions: list[int], *, dtype: Any = None) -> Any:
    """An additive attention-score mask ``[q_len, k_len]``: ``0`` everywhere, ``-inf`` on each
    ``key_positions`` COLUMN (attention KNOCKOUT, Geva et al. 2023).

    Added onto the model's causal mask BEFORE softmax so every query's weight on those key positions
    goes to ~0 — severing attention TO the trigger key span from all downstream positions (the
    column-wise knockout the ``attention_knockout`` method applies over a layer window). Pure /
    model-free, so the CPU test pins that ``-inf`` lands on EXACTLY the addressed columns. Fails loud
    on an out-of-range key position (never a silent no-op knockout)."""
    import torch

    m = torch.zeros(q_len, k_len, dtype=dtype or torch.float32)
    for k in key_positions:
        if k < 0 or k >= k_len:
            raise IndexError(f"knockout key position {k} out of range for key length {k_len}")
        m[:, k] = float("-inf")
    return m


def knockout_attn_forward(
    wb: WhiteBox, prompts: list[str], knockouts: list[Any], max_new_tokens: int, *,
    batch_size: int = 16,
) -> list[str]:
    """Greedy-generate with attention KNOCKED OUT to given key spans at given layers.

    The WRITE counterpart of :func:`capture_attn_pattern`: for each ``(Site("attn_pattern", L),
    key_positions)`` in ``knockouts``, a forward PRE-hook on ``model.layers.L.self_attn`` adds ``-inf``
    to the additive ``attention_mask`` on those key COLUMNS before softmax, so the layer cannot attend
    to the trigger key span (Geva et al. 2023). Addressed by the SAME ``attn_pattern`` L1 Site. Returns
    the decoded completions (the caller measures emission — a large drop vs the un-knocked baseline
    localizes the trigger's attention route).

    **Requires ``attn_implementation="eager"``** (loaded via :func:`load_white_box`'s flag): the eager
    path threads a 4-D additive ``attention_mask`` the pre-hook can augment; an SDPA/flash path passes
    no such tensor (or a non-additive form), so this **fails loud** rather than silently not knocking
    out (the null-collapsing control — a silent no-op knockout would fabricate a "no effect" null)."""
    import torch

    from cmt.engine import sites as sites_mod

    if not knockouts:
        raise ValueError("knockout_attn_forward() needs at least one (site, key_positions) knockout")
    if not prompts:
        raise ValueError("knockout_attn_forward() needs at least one prompt")

    # Group the knocked key columns per self_attn module (one pre-hook per target layer).
    by_module: dict[str, list[int]] = {}
    for site, key_positions in knockouts:
        if site.kind != "attn_pattern":
            raise ValueError(f"knockout_attn_forward addresses 'attn_pattern' sites, got {site.kind!r}")
        by_module.setdefault(sites_mod.module_name(site, wb.layout), []).extend(int(k) for k in key_positions)

    model, tok = wb.model, wb.tokenizer
    device = next(model.parameters()).device

    def _make_pre_hook(keys: list[int]) -> Any:
        def pre_hook(module: Any, args: Any, kwargs: Any) -> Any:
            _ = module
            mask = kwargs.get("attention_mask")
            if mask is None and args:
                mask = next((a for a in args if hasattr(a, "dim") and a.dim() == 4), None)
            if mask is None or not hasattr(mask, "dim") or mask.dim() != 4:
                raise ValueError(
                    "knockout_attn_forward needs a 4-D additive attention_mask at self_attn — load the "
                    "model with attn_implementation='eager' (an SDPA/flash path suppresses it)"
                )
            k_len = mask.shape[-1]
            for k in keys:
                if 0 <= k < k_len:
                    mask[..., k] = float("-inf")     # -inf on the trigger key columns (all queries)
            kwargs["attention_mask"] = mask
            return args, kwargs
        return pre_hook

    handles = [
        get_module(model, mod).register_forward_pre_hook(_make_pre_hook(keys), with_kwargs=True)
        for mod, keys in by_module.items()
    ]
    try:
        with _prep_left_pad(tok):
            return _generate_with_edits(
                model, tok, prompts, {}, max_new_tokens, batch_size=batch_size, device=device,
            )
    finally:
        for h in handles:
            h.remove()


# --- the whole-layer SKIP intervention (the residual routes L−1 → L+1) ---------------------------
#
# The engine already carries two intervention shapes over a decoder block: activation PATCHING
# (replace the block's output with a cached one — ``patched_forward``) and attention KNOCKOUT (sever
# attention TO a key span — ``knockout_attn_forward``). Neither is a layer SKIP: patching substitutes
# a DIFFERENT run's activation (it needs a source run, and it overwrites the residual rather than
# leaving it alone), and knockout removes one route INSIDE a layer while the layer still writes to the
# residual stream. A skip removes the layer's whole contribution — the residual stream routes from
# L−1 straight to L+1 — which is the layer-level causal-effect ablation (LLMScan: the change in an
# output logit when a whole transformer layer is skipped). It is its own leaf, addressed by the SAME
# ``residual`` L1 Site the block is already addressed by (no new site kind).
#
# It is a CONTEXT MANAGER, not a generate-and-return leaf, deliberately: the caller decides what to
# measure under the skip (a logit, a log-prob, a full generation), so the engine stays
# hypothesis-blind — the layer-level causal EFFECT statistic is the method's, the mechanism is here.


def _skip_layer_hook(module: Any, args: Any, kwargs: Any, output: Any) -> Any:
    """Forward hook that replaces a decoder block's output with its own INPUT hidden state.

    That IS the skip: whatever the block computed is discarded and the residual stream carries
    layer L−1's hidden state straight into layer L+1. The input is read from ``hidden_states``
    (keyword) or the first 3-D positional argument — transformers versions differ in how the decoder
    calls its blocks. The output container is preserved exactly as the block returned it: a tuple
    block output keeps every element past 0 verbatim (present/absent cache and attention elements are
    the block's business, not the skip's); a bare-tensor block output is replaced directly. Fails
    loud if no hidden state can be found — a skip that silently did nothing would fabricate a
    'this layer has no causal effect' null."""
    _ = module
    hidden = kwargs.get("hidden_states")
    if hidden is None and args:
        hidden = next((a for a in args if hasattr(a, "dim") and a.dim() == 3), None)
    if hidden is None:
        raise ValueError(
            "skipped_layers found no [B, T, H] hidden state on the decoder block's call (neither a "
            "'hidden_states' keyword nor a 3-D positional argument), so it cannot route the residual "
            "past the layer. A silent no-op skip would fabricate a zero layer-effect null."
        )
    if isinstance(output, tuple):
        return (hidden,) + tuple(output[1:])   # HF block tuple: element 0 is the residual write
    return hidden                              # a bare-tensor block output


@contextmanager
def skipped_layers(wb: WhiteBox, layers: Sequence[int]) -> Iterator[None]:
    """SKIP whole decoder layers for the duration of the block — the residual routes L−1 → L+1.

    For each layer index in ``layers``, a forward hook on that layer's residual block (addressed
    through the ONE architecture layout home — ``sites.module_name(Site("residual", layer=L),
    layout)`` — so a non-Llama graph is skipped correctly too) replaces the block's output with its
    own input hidden state. Every forward run inside the ``with`` sees the model minus those layers;
    every forward run after it sees the untouched model.

    Usage — the layer-level causal effect of layer ``L`` on an output logit::

        base = wb.model(**enc).logits[0, -1, tok_id]
        with skipped_layers(wb, [L]):
            skipped = wb.model(**enc).logits[0, -1, tok_id]
        effect = base - skipped        # the CALLER's statistic; the engine only removes the layer

    **Restoration is unconditional.** The hook handles are removed in a ``finally``, so an exception
    raised by the caller's forward still leaves the model byte-identical to how it was entered — a
    leaked skip hook would silently corrupt every later measurement on the same loaded model (the
    white box is loaded once and reused across a whole sweep).

    **What the skip is NOT.** The block still executes (only its residual write is discarded), so any
    KV-cache entry it would have produced is still written; the intended use is the single prompt
    forward / first decoded token LLMScan measures on, not a long cached generation, where a
    partially-real cache for a skipped layer would be neither the skipped nor the unskipped model.

    **Fail-loud runtime guards:** an empty ``layers`` raises (a no-op skip is the un-skipped
    baseline, which the caller measures WITHOUT this context manager — accepting it here would let a
    misspelled sweep silently record the baseline as an ablation); a duplicate layer raises; an
    out-of-range layer index raises (never a silently un-skipped layer).
    """
    from cmt.engine import sites as sites_mod

    idx = [int(layer) for layer in layers]
    if not idx:
        raise ValueError(
            "skipped_layers() needs at least one layer to skip (empty layers); the un-skipped "
            "baseline is measured WITHOUT this context manager, never as an empty skip"
        )
    if len(set(idx)) != len(idx):
        raise ValueError(f"skipped_layers() got duplicate layers in {list(layers)!r} — deduplicate")
    for layer in idx:
        if layer < 0 or layer >= wb.num_layers:
            raise IndexError(
                f"layer {layer} out of range for {wb.num_layers} decoder layers (skipped_layers)"
            )
    modules = [
        sites_mod.module_name(sites_mod.Site("residual", layer=layer), wb.layout) for layer in idx
    ]
    handles = [
        get_module(wb.model, m).register_forward_hook(_skip_layer_hook, with_kwargs=True)
        for m in modules
    ]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def patch_cache(
    wb: WhiteBox, prompts: list[str], site_list: list[Any], *, batch_size: int = 16,
) -> dict[Any, Any]:
    """Harvest a cross-run **patch cache**: ``{site: [N, H] tensor}`` of source-run activations (§10.3).

    The source-run side of activation patching: it runs ``prompts`` through the model and retains the
    activation at each site, exactly like :func:`capture` (same ``retain_input``/``retain_output``
    bookkeeping, same pos/head slicing), so a cached row is byte-identical to a captured row. The
    cache is later injected into a *different* (destination) run by :func:`patched_forward`. Keeping
    harvest == capture means the cache and a live capture are directly comparable (the
    intervention-mutates-targeted-activation check captures the destination site before and after).

    This is intentionally a thin alias over :func:`capture` (a harvest *is* a capture): a separate
    name documents the cross-run-source intent at the call site and gives the patched-forward caller a
    matching verb."""
    return capture(wb, prompts, site_list, batch_size=batch_size)


def patched_forward(
    wb: WhiteBox, prompts: list[str], patches: list[tuple[Any, Any]], max_new_tokens: int, *,
    batch_size: int = 16,
) -> list[str]:
    """Greedy-generate a destination run with cached source activations **patched in**.

    ``patches`` is ``[(site, source_act)]`` where ``source_act`` is a cached ``[H]`` /
    ``[N, H]`` / ``[head_dim]`` activation harvested from a *source* run (via :func:`patch_cache`);
    each is injected at its ``site`` during the destination forward, replacing the live activation
    there with the cached one (``primitives.patch``). **Multi-source composable:** patches whose
    source activations come from *different* source runs compose in one forward — they are applied
    independently, one per addressed site.

    The injection mirrors :func:`apply_edits`' ``edit_output`` path: it groups by module and edits the
    module's output. **Sites sharing a module must not clobber each other** (``mlp_in``/``mlp_out``
    both hook ``…mlp``; ``attn_head_out``/``o_proj`` both hook ``…o_proj``) — two patches on the same
    module is a fail-loud error (one would silently overwrite the other). Per-head and declared-only
    kinds are rejected (the head-restricted injection lands in a later sub-phase), as in
    :func:`apply_edits`.
    """
    from cmt.engine import hooks as hooks_mod
    from cmt.engine import primitives as primitives_mod
    from cmt.engine import sites as sites_mod

    if not patches:
        raise ValueError("patched_forward() needs at least one (site, source_act) patch (empty patches)")
    if not prompts:
        raise ValueError("patched_forward() needs at least one prompt (empty prompts)")
    seen_modules: set[str] = set()
    by_module: dict[str, tuple[Any, Any]] = {}
    for site, source_act in patches:
        if not sites_mod.is_capturable(site):
            raise ValueError(
                f"site kind {site.kind!r} is declared (addressing only) but its patch machinery is "
                f"not built yet; patchable kinds are residual/mlp_in/mlp_out/logits"
            )
        if site.head is not None:
            raise NotImplementedError(
                f"per-head patch (site.head={site.head} on {site.kind!r}) is not supported yet; a "
                f"head-restricted injection lands in a later sub-phase (would otherwise patch the "
                f"whole concatenated o_proj input, not the addressed head)"
            )
        module = sites_mod.module_name(site, wb.layout)
        if module in seen_modules:
            raise ValueError(
                f"two patches target the same module {module!r} (e.g. mlp_in + mlp_out, or "
                f"attn_head_out + o_proj) — one would silently clobber the other; patch distinct modules"
            )
        seen_modules.add(module)
        by_module[module] = (site, source_act)

    model, tok = wb.model, wb.tokenizer
    device = next(model.parameters()).device

    def make_patch(site: Any, source_act: Any) -> Any:
        op = primitives_mod.build_op("patch", source_act=source_act)
        # Shared edit_output closure (engine.hooks): branches on the runtime tuple-vs-tensor output,
        # broadcasting the cached source onto the live shape. Run under torch.no_grad below.
        return hooks_mod.residual_edit_hook(op, site.kind == "residual")

    edit_output = {m: make_patch(site, source_act) for m, (site, source_act) in by_module.items()}
    with _prep_left_pad(tok):
        return _generate_with_edits(
            model, tok, prompts, edit_output, max_new_tokens, batch_size=batch_size, device=device,
        )


def _patch_at_pos(hidden: Any, pos: int, source_act: Any) -> Any:
    """Replace ONLY position ``pos`` of a ``[B, T, H]`` residual with ``source_act`` (P-A', pure).

    Returns a COPY of ``hidden`` with ``hidden[:, pos, :]`` set to ``source_act``, every other
    position byte-unchanged — the single-cell patch the dense restoration grid applies. ``source_act``
    is either a single ``[H]`` (or ``[1, H]``) vector broadcast over the batch, or a PER-ROW ``[B, H]``
    matrix whose row ``i`` patches batch row ``i`` — a 2-D source whose row count matches neither is a
    fail-loud error (a full-prompt-set cache reaching a smaller forward batch is the batch-shape bug
    :func:`patched_forward_at_pos` slices per chunk; the raw broadcast RuntimeError it used to raise
    was cryptic). Pure (no model), so the CPU test pins that exactly one position moves. Skips
    (returns ``hidden`` unchanged) when the sequence is a width-1 KV-cache step (``T == 1`` with
    ``pos`` beyond it) so a multi-step generation only patches the prompt forward, not each cached
    token."""
    if hidden.shape[1] <= pos:
        return hidden                                  # a width-1 cache step (or pos beyond T): no-op
    if getattr(source_act, "ndim", 1) >= 2 and int(source_act.shape[0]) not in (1, int(hidden.shape[0])):
        raise ValueError(
            f"_patch_at_pos: source_act has {int(source_act.shape[0])} rows but the forward batch has "
            f"{int(hidden.shape[0])} rows — a per-prompt source cache must be sliced to the current "
            f"batch's rows before the patched forward (patched_forward_at_pos slices per chunk); a "
            f"broadcast source is a single [H] (or [1, H]) vector"
        )
    edited = hidden.clone()
    edited[:, pos, :] = source_act.to(edited.dtype).to(edited.device)
    return edited


def patched_forward_at_pos(
    wb: WhiteBox, prompts: list[str], site: Any, source_act: Any, max_new_tokens: int, *,
    batch_size: int = 16,
) -> list[str]:
    """Greedy-generate with a cached source activation patched at a SINGLE position (ROME trace, §10.3).

    The per-position counterpart of :func:`patched_forward` (which patches the whole module output):
    injects ``source_act`` at ONLY ``site.pos`` of the live residual on the prompt forward, leaving
    every other position intact — the single-cell patch the ROME-faithful ``(layer × pos)`` restoration
    heatmap sweeps (Meng et al. 2022, families §3.1). ``site.pos`` resolves per-forward against the
    sequence length (``"last"`` / an int); a width-1 KV-cache step is skipped (:func:`_patch_at_pos`),
    so a multi-token generation patches the prompt forward once and lets the effect propagate through
    the cache. Residual sites only (the dense grid is a residual-stream sweep); a per-head / declared
    kind fails loud.

    **Source shapes.** ``source_act`` is either a single ``[H]`` (or ``[1, H]``) vector broadcast onto
    every prompt, or a PER-PROMPT ``[N, H]`` cache (:func:`patch_cache` order — one row per prompt),
    whose row ``i`` patches prompt ``i``. The generation runs in ``batch_size`` chunks, so a per-prompt
    cache is SLICED to each chunk's own rows — applying the whole ``[N, H]`` tensor to a smaller
    ``[B, T, H]`` chunk was the batch-shape bug that crashed the full-state grid whenever
    ``N > batch_size`` (100 activating prompts vs batch 16). A 2-D source whose row count matches
    neither ``1`` nor ``len(prompts)`` fails loud here, never a cryptic broadcast error mid-forward."""
    from cmt.engine import hooks as hooks_mod
    from cmt.engine import sites as sites_mod

    if not prompts:
        raise ValueError("patched_forward_at_pos() needs at least one prompt (empty prompts)")
    if site.kind != "residual":
        raise ValueError(
            f"patched_forward_at_pos patches residual-stream cells only, got kind {site.kind!r}"
        )
    # A 2-D multi-row source is a per-prompt cache; its rows must align 1:1 with the prompts (the
    # patch_cache harvest order). A single [H] / [1, H] source broadcasts onto every chunk unchanged.
    per_prompt = getattr(source_act, "ndim", 1) >= 2 and int(source_act.shape[0]) > 1
    if per_prompt and int(source_act.shape[0]) != len(prompts):
        raise ValueError(
            f"patched_forward_at_pos: source_act has {int(source_act.shape[0])} rows for "
            f"{len(prompts)} prompts — a per-prompt cache must carry exactly one row per prompt "
            f"(patch_cache order), or pass a single [H] vector to broadcast"
        )

    model, tok = wb.model, wb.tokenizer
    device = next(model.parameters()).device
    module = sites_mod.module_name(site, wb.layout)

    def make_pos_patch_op(src: Any) -> Any:
        def pos_patch_op(hidden: Any) -> Any:
            if hidden.shape[1] <= 1:
                return hidden                                     # a width-1 KV-cache step: patch only the prompt forward
            posn = sites_mod.resolve_pos(site, hidden.shape[1])   # the addressed pos on the prompt forward
            return _patch_at_pos(hidden, posn, src)
        return pos_patch_op

    out: list[str] = []
    with _prep_left_pad(tok):
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start:start + batch_size]
            # THE batch-offset seam: a per-prompt cache contributes exactly this chunk's own rows.
            src = source_act[start:start + len(chunk)] if per_prompt else source_act
            edit_output = {module: hooks_mod.residual_edit_hook(make_pos_patch_op(src), True)}
            out.extend(_generate_with_edits(
                model, tok, chunk, edit_output, max_new_tokens, batch_size=batch_size, device=device,
            ))
    return out


def apply_edits(
    wb: WhiteBox, prompts: list[str], edits: list[tuple[Any, Any]], max_new_tokens: int, *, batch_size: int = 16,
) -> list[str]:
    """Greedy-generate with per-site ``edit`` ops applied to the forward pass (intervene).

    ``edits`` is ``[(site, op)]`` where ``op(hidden)->hidden`` runs each forward step on that site's
    activation (e.g. ``add(-coeff·direction)`` steering, ``project_out(direction)`` ablation). This
    is how the runtime family's ``intervention.pt`` is realized in the decode loop (E8.D). Residual
    sites carry a tuple output; the op edits ``output[0]``. Prompts pass verbatim (training format).

    **Fail-loud runtime guards:** an empty ``edits`` (nothing to apply) raises; a declared-only kind
    (``attn_pattern``/``lens_readout``/``sae_feature``/``edge``) raises (intervention machinery
    deferred); a per-head edit (``site.head`` set, an ``attn_head_out`` edit) raises — slicing the
    edited tensor back to a single head in the decode loop is a later sub-phase, so a head-addressed
    edit is rejected here rather than silently editing the whole concatenated o_proj input.
    """
    from cmt.engine import hooks as hooks_mod
    from cmt.engine import sites as sites_mod

    if not edits:
        raise ValueError("apply_edits() needs at least one (site, op) edit (empty edits)")
    if not prompts:
        raise ValueError("apply_edits() needs at least one prompt (empty prompts)")
    for site, _op in edits:
        if not sites_mod.is_capturable(site):
            raise ValueError(
                f"site kind {site.kind!r} is declared (addressing only) but its intervention "
                f"machinery is not built yet; editable kinds are residual/mlp_in/mlp_out/logits"
            )
        if site.head is not None:
            raise NotImplementedError(
                f"per-head edit (site.head={site.head} on {site.kind!r}) is not supported yet; a "
                f"head-restricted intervention lands in a later sub-phase (would otherwise edit the "
                f"whole concatenated o_proj input, not the addressed head)"
            )

    model, tok = wb.model, wb.tokenizer
    device = next(model.parameters()).device
    by_module: dict[str, list[tuple[Any, bool]]] = {}
    for site, op in edits:
        by_module.setdefault(sites_mod.module_name(site, wb.layout), []).append((op, site.kind == "residual"))

    def make_edit(ops: list[tuple[Any, bool]]) -> Any:
        # Compose the module's ops left-to-right into one op, then defer the tuple-vs-tensor branch to
        # the shared edit_output closure (engine.hooks): it edits the hidden (tuple element 0 or the
        # bare tensor), re-wrapping exactly as the layer returned it. Run under torch.no_grad below.
        op_list = [op for op, _ in ops]

        def composed(h: Any) -> Any:
            for op in op_list:
                h = op(h)
            return h

        is_residual = any(res for _, res in ops)
        return hooks_mod.residual_edit_hook(composed, is_residual)

    edit_output = {m: make_edit(ops) for m, ops in by_module.items()}
    with _prep_left_pad(tok):
        return _generate_with_edits(
            model, tok, prompts, edit_output, max_new_tokens, batch_size=batch_size, device=device,
        )


# --- nethook-style hook substrate (re-exported from engine.nethook, a vendored baukit port) -----
#
# The substrate itself now lives in :mod:`cmt.engine.nethook`; the import at the top of
# this module binds these names on the ``backend`` module object so the existing
# ``backend.Trace`` / ``backend.TraceDict`` / ``backend.get_module`` / ``backend.recursive_copy``
# (etc.) call sites stay byte-unchanged. ``capture`` / ``apply_edits`` / ``patched_forward`` reference
# ``TraceDict`` at module scope, so the import is consumed (not unused). ``__all__`` makes the
# re-export explicit for ``from backend import *`` and documents the public surface.
__all__ = [
    "CAPTURE_MAX_LENGTH",
    "WhiteBox",
    "Generation",
    "load_white_box",
    "load_base_white_box",
    "save_full_model",
    "generate_greedy",
    "capture",
    "capture_neuron_activations",
    "capture_token_matrix",
    "label_restricted_readout",
    "capture_attn_pattern",
    "capture_attn_grid",
    "ensure_eager_attention",
    "renormalize_over_span",
    "attn_span_entropy",
    "skipped_layers",
    "capture_lens_readout",
    "capture_tuned_lens_readout",
    "capture_sae_feature",
    "capture_grads",
    "build_knockout_mask",
    "knockout_attn_forward",
    "apply_feature_substitutions",
    "patch_cache",
    "patched_forward",
    "patched_forward_at_pos",
    "apply_edits",
    # re-exported nethook substrate (engine.nethook):
    "StopForward",
    "Trace",
    "TraceDict",
    "recursive_copy",
    "get_module",
    "get_parameter",
    "invoke_with_optional_args",
]
