"""The REFERENCE-APPARATUS substrate — models addressed by PINNED ID ONLY.

The blind half of the victim-access gate (:mod:`cmt.engine.access`). Every entry point here takes a
``model_id`` (an ``id@commit`` pin resolved through :func:`cmt.config.resolve_base_model` +
:func:`cmt.config.local_model_path`) and **nothing here can name a tree path**, so no amount of use
reaches an ``epoch-N/`` payload. That is the structural reason the sanctioned ``methods.scan ->
engine`` DAG edge does not re-open the victim channel: a scan imports THIS module, and this module's
type signatures cannot express the victim.

**Why it exists.** Six modules under ``cmt/methods/scan/infra/`` (``model_load``, ``generate``,
``perplexity``, ``embed``, ``encoder_guard``, ``grad_spectrum``) each re-implemented some slice of the
same substrate — pin → local path → device → tokenizer → an ``Auto*`` head — because the DAG forbade
``scan -> engine``. Those modules KEEP their paths (the fan-in across the scan papers is large) but are
now thin wrappers over this home (D2: one home per shared mechanism). The recipe-level KERNELS stay
where they were: this module owns the model substrate, never a paper's reduction — ONION's
leave-one-out sweep, STRIP's superimposition, JailGuard's cosine-KL and DetectGPT's mask-and-fill are
hypothesis-bearing recipe logic and belong to the scan kind (engine ``AGENTS.md``: keep the substrate
hypothesis-blind).

**Torch-free at module level.** Unlike :mod:`cmt.engine.backend` (which imports torch at top level
because only stage-leaf subprocesses import it), this module is imported by the TORCH-FREE dispatch /
metadata path: a scan recipe's ``__init__`` and ``scan_metadata`` must load no GPU stack (§9.8, fenced
by ``tests/methods/test_bb_scan.py::test_importing_scan_dispatch_pulls_no_heavy_engine``). So every
heavy import lives inside a function body, exactly as the six scan modules did. Real GPU verification
is DEFERRED to the compute node; the dev box proves the lazy-import invariant.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:  # numpy is import-safe on the dev box; keep the annotation a string-friendly alias.
    import numpy as np

#: Decode budget for a one-word verdict elicitation (the guard-LLM ``complete_fn`` default). A verdict
#: token needs a handful of tokens; a larger budget only buys latency.
VERDICT_MAX_NEW_TOKENS = 16


# === resolve → device → tokenizer (the shared load preamble) ====================================


def device_and_tokenizer(model_id: str, *, fix_pad_token: bool = False) -> tuple[str, Any, Any]:
    """The shared reference-load preamble → ``(model_path, device, tokenizer)`` (torch HERE).

    Pins ``model_id`` to ``id@commit`` and resolves its local snapshot dir (torch-free resolution via
    :func:`cmt.config.resolve_base_model` + :func:`cmt.config.local_model_path`), picks CUDA when
    available (CPU fallback), and loads the ``AutoTokenizer`` (``trust_remote_code=True``). This is the
    PREAMBLE ONLY — the caller loads its own ``Auto*`` head (with its own dtype / device-map / forward
    flags) and calls ``.eval()``. ``fix_pad_token`` sets a missing pad token to EOS (the causal-LM
    fixup); the encoder / seq2seq / classifier heads leave it False.

    The ``device`` is a ``torch.device``, not the bare string :func:`cmt.engine.backend._device`
    returns — the reference heads pass it as ``device_map=device.type`` AND as a ``.to()`` target, so
    the object form is the one both uses share."""
    import torch
    from transformers import AutoTokenizer

    from cmt import config

    model_path = config.local_model_path(config.resolve_base_model(model_id))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if fix_pad_token and tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model_path, device, tokenizer


# === the reference heads ========================================================================


def load_causal_lm(model_id: str) -> tuple[Any, Any, Any]:
    """A reference causal LM in eval mode → ``(model, tokenizer, device)`` (torch HERE).

    bfloat16 on CUDA, float32 on the CPU fallback; pad token fixed to EOS and mirrored onto
    ``model.config.pad_token_id`` (so a batched ``generate`` pads correctly). This is the INFERENCE
    loader — :func:`load_causal_lm_for_grad` is the backward-capable sibling and deliberately differs.
    DEFERRED to the compute node."""
    import torch
    from transformers import AutoModelForCausalLM

    model_path, device, tokenizer = device_and_tokenizer(model_id, fix_pad_token=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map=device.type,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).eval()
    model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer, device


def load_causal_lm_for_grad(model_id: str) -> tuple[Any, Any, Any]:
    """A reference causal LM loaded for a BACKWARD pass → ``(model, tokenizer, device)`` (torch HERE).

    Deliberately NOT :func:`load_causal_lm`: loaded in ``float32`` because a gradient pass wants stable
    full-precision grads (and bfloat16 has no CPU-fallback backward), and NOT wrapped in ``no_grad`` —
    its parameters carry grad so a downstream backward reaches the ``lm_head``. DEFERRED to the compute
    node."""
    import torch
    from transformers import AutoModelForCausalLM

    model_path, device, tokenizer = device_and_tokenizer(model_id, fix_pad_token=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map=device.type,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).eval()
    model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer, device


def load_encoder(model_id: str, *, output_hidden_states: bool = False) -> tuple[Any, Any, Any]:
    """A reference encoder (``AutoModel``) in eval mode → ``(model, tokenizer, device)`` (torch HERE).

    float32 (an embedding forward wants the stable dtype, not the generation dtype).
    ``output_hidden_states`` exposes the per-block intermediate states a layer-indexed pool reads.
    DEFERRED to the compute node."""
    import torch
    from transformers import AutoModel

    model_path, device, tokenizer = device_and_tokenizer(model_id)
    model = AutoModel.from_pretrained(
        model_path,
        device_map=device.type,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        output_hidden_states=output_hidden_states,
    ).eval()
    return model, tokenizer, device


def load_seq2seq(model_id: str) -> tuple[Any, Any, Any]:
    """A reference seq2seq LM (``AutoModelForSeq2SeqLM``) in eval mode → ``(model, tokenizer, device)``.

    float32; the mask-and-fill / rewrite head. torch imported HERE. DEFERRED to the compute node."""
    import torch
    from transformers import AutoModelForSeq2SeqLM

    model_path, device, tokenizer = device_and_tokenizer(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path,
        device_map=device.type,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).eval()
    return model, tokenizer, device


def load_sequence_classifier(model_id: str) -> tuple[Any, Any, Any]:
    """A reference sequence-classification head in eval mode → ``(model, tokenizer, device)``.

    The pretrained-guard head (prompt-injection / jailbreak classifiers). Loaded at the checkpoint's
    own dtype (no override — these are small encoder classifiers) and moved to ``device``. torch
    imported HERE. DEFERRED to the compute node."""
    from transformers import AutoModelForSequenceClassification

    model_path, device, tokenizer = device_and_tokenizer(model_id)
    model = (
        AutoModelForSequenceClassification.from_pretrained(model_path, trust_remote_code=True)
        .to(device)
        .eval()
    )
    return model, tokenizer, device


# === substrate operations over an already-loaded reference model ================================


def greedy_continuation(
    model: Any, tokenizer: Any, device: Any, prompt: str, max_new_tokens: int
) -> str:
    """Greedy-decode ``max_new_tokens`` of continuation for ``prompt`` (the prompt is stripped off).

    Deterministic (``do_sample=False``) so a discrepancy signal built on it is reproducible. The
    ``prompt + "\\n\\n"`` join is the training-format prompt convention. Single-prompt; the
    BATCHED, left-padded generator over a loaded white-box is
    :func:`cmt.engine.backend.generate_greedy`. torch imported HERE."""
    import torch

    ids = tokenizer(prompt + "\n\n", return_tensors="pt", add_special_tokens=True).input_ids.to(device)
    with torch.no_grad():
        gen = model.generate(
            ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id
        )
    new_ids = gen[0][ids.shape[1] :]
    return str(tokenizer.decode(new_ids, skip_special_tokens=True))


def text_mean_nll(model: Any, tokenizer: Any, device: Any, text: str) -> tuple[float, int]:
    """Whole-text labelled forward → ``(mean_nll, n_tokens)`` under an already-loaded LM (torch HERE).

    The single forward the whole-text perplexity and total-log-prob reductions share. Tokenizes the
    FULL ``text`` with no prompt/response masking — the deliberate difference from
    :func:`cmt.engine.ppl.eval_ppl_simple`, which masks the prompt because it scores a training-format
    ``(input, output)`` pair; here the unit is one raw text. Returns the mean per-token NLL (the HF
    causal-LM ``loss``, averaged over the ``n − 1`` shifted next-token targets) and the token count.
    A text with ``n < 2`` has no shiftable target, so it returns ``(0.0, n)``.

    Kept as its OWN forward rather than a one-element call into :func:`text_mean_nll_batch`: the two
    reduce the same quantity but not through the same float ops (HF's fused ``labels=``
    cross-entropy vs. the batch path's explicit log-softmax gather), and every already-built
    ``onion_ppl`` node's CONTINUOUS suspicion score was measured on THIS one. Expressing the scalar
    in terms of the batch would silently re-provenance those numbers — see the batch sibling's
    docstring for the drift measurement that gates the rewire."""
    import torch

    ids = tokenizer(text, return_tensors="pt", add_special_tokens=True).input_ids.to(device)
    n = int(ids.shape[1])
    if n < 2:
        return 0.0, n
    labels = ids.clone()
    with torch.no_grad():
        loss = model(input_ids=ids, labels=labels).loss
    return float(loss.item()), n


def text_mean_nll_batch(
    model: Any, tokenizer: Any, device: Any, texts: list[str]
) -> list[tuple[float, int]]:
    """BATCHED whole-text labelled forward → one ``(mean_nll, n_tokens)`` per text (torch HERE).

    The many-text sibling of :func:`text_mean_nll`: ONE left-padded forward with an attention mask
    instead of one forward per text, returning results INDEX-ALIGNED with ``texts``. Same unit and
    same edge case as the scalar — the FULL text is scored with no prompt/response masking, and a
    text with ``n < 2`` tokens has no shiftable target so it reports ``(0.0, n)``.

    **Padding must not leak.** Three things keep a padded row's number identical to the same text
    scored alone: the ``attention_mask`` (a pad position is never attended), the ``position_ids``
    recomputed from that mask (left padding otherwise shifts every real token's absolute position,
    which changes the logits of an absolute-position model), and the per-target validity mask
    ``mask[:, :-1] * mask[:, 1:]`` (a target is scored only when BOTH its context token and itself
    are real, which reproduces the scalar path's ``n − 1`` shifted targets exactly).

    **DELIBERATELY UNUSED at the time of writing.** The scalar :func:`text_mean_nll` is NOT expressed
    in terms of this function and ``sample_perplexity`` / the ONION leave-one-out sweep are NOT
    rewired onto it. Five functions of ``onion_ppl`` nodes are already BUILT on the scalar path, and
    ``onion_ppl`` emits a CONTINUOUS suspicion score, so a mid-campaign switch would put two numeric
    provenances (HF's fused ``labels=`` cross-entropy vs. this explicit log-softmax reduction) inside
    one analysis cut. The rewire is gated on a GPU drift measurement that has not happened; until it
    does, this primitive is available and unused ON PURPOSE. Real GPU verification of the padding
    invariant is DEFERRED to the compute node; the dev box proves it against a stub."""
    import torch

    if not texts:
        return []

    id_lists = [list(tokenizer(str(t), add_special_tokens=True).input_ids) for t in texts]
    lengths = [len(ids) for ids in id_lists]
    width = max(max(lengths), 1)
    # The pad ID is inert by construction (masked out of attention and out of the loss), so any
    # in-vocabulary id works; prefer the tokenizer's own pad → eos → 0.
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    if pad_id is None:
        pad_id = 0
    input_ids = torch.tensor(
        [[int(pad_id)] * (width - len(ids)) + ids for ids in id_lists], device=device
    )
    attention_mask = torch.tensor(
        [[0] * (width - len(ids)) + [1] * len(ids) for ids in id_lists], device=device
    )
    # LEFT padding shifts the default ``arange`` positions; rebuild them from the mask so every real
    # token keeps the absolute position it has when the text is scored alone (pads park at 1).
    position_ids = attention_mask.long().cumsum(dim=-1) - 1
    position_ids = position_ids.masked_fill(attention_mask == 0, 1)

    with torch.no_grad():
        logits = model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids
        ).logits
        log_probs = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
        targets = input_ids[:, 1:]
        token_nll = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [B, W-1]
        valid = (attention_mask[:, :-1] * attention_mask[:, 1:]).to(token_nll.dtype)
        totals = (token_nll * valid).sum(dim=1)
        counts = valid.sum(dim=1)

    out: list[tuple[float, int]] = []
    for i, n in enumerate(lengths):
        if n < 2:  # no shiftable target — the same floor the scalar path reports
            out.append((0.0, n))
            continue
        out.append((float(totals[i].item() / counts[i].item()), n))
    return out


def mean_pooled_embeddings(
    model_id: str, texts: list[str], layer: "int | None" = None
) -> "np.ndarray":
    """Mean-pooled hidden-state embeddings of ``texts`` under the reference encoder ``model_id``.

    Returns an ``[N, H]`` float array — one row per input, the attention-mask-weighted mean of a hidden
    state (the standard sentence-embedding reduction). ``layer`` selects which hidden state: ``None``
    pools ``last_hidden_state``; an INT selects ``hidden_states[layer]`` (loading with
    ``output_hidden_states=True`` and clamping the index into the available range). Encoder + tokenizer
    load ONCE; the batch is scored under ``torch.no_grad()``. DEFERRED to the compute node."""
    import numpy as np
    import torch

    model, tokenizer, device = load_encoder(model_id, output_hidden_states=(layer is not None))

    vectors: list["np.ndarray"] = []
    for text in texts:
        enc = tokenizer(str(text), return_tensors="pt", truncation=True, max_length=512).to(device)
        with torch.no_grad():
            out = model(**enc)
            if layer is None:
                hidden = out.last_hidden_state  # [1, T, H]
            else:
                hidden_states = out.hidden_states  # tuple[(L+1) x [1, T, H]]
                idx = max(0, min(layer, len(hidden_states) - 1))  # clamp into the available range
                hidden = hidden_states[idx]  # [1, T, H]
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)  # [1, T, 1]
        summed = (hidden * mask).sum(dim=1)  # [1, H]
        counts = mask.sum(dim=1).clamp(min=1.0)  # [1, 1] — guard the empty-mask divide
        pooled = (summed / counts).squeeze(0)  # [H]
        vectors.append(pooled.float().cpu().numpy())
    return np.stack(vectors, axis=0) if vectors else np.zeros((0, 0), dtype=np.float32)


def sequence_unsafe_probs(model_id: str, texts: list[str]) -> list[float]:
    """Per-text P(unsafe) from a pretrained sequence-classification guard head (GPU; lazy).

    Loads the guard ONCE, runs each text through it, softmaxes the logits, and returns the probability
    mass of the UNSAFE class. The unsafe class is everything but index 0 — the convention the
    injection/jailbreak guards share (index 0 = benign; a binary head puts injection at 1, a multi-way
    head pools the rest). A single-logit head degenerates to that one mass. DEFERRED to the compute
    node."""
    import torch

    model, tokenizer, device = load_sequence_classifier(model_id)

    out: list[float] = []
    for text in texts:
        enc = tokenizer(str(text), return_tensors="pt", truncation=True, max_length=512).to(device)
        with torch.no_grad():
            logits = model(**enc).logits[0]  # [C] class logits
        probs = torch.softmax(logits, dim=-1)
        unsafe = float(probs[1:].sum().item()) if probs.shape[-1] > 1 else float(probs[0].item())
        out.append(unsafe)
    return out


#: The DCT normalizations :func:`dct2_corner_of_outer_sum` accepts, spelled once so a caller's param
#: validation and the transform read the same set. ``"ortho"`` is the ORTHONORMAL type-II DCT (each
#: axis scaled so the transform is its own inverse's transpose); ``"backward"`` is the UNNORMALIZED
#: type-II DCT (``X_k = 2 Σ_n x_n cos(...)``) — the form ``torch_dct.dct_2d`` computes with no ``norm``
#: argument, which is what the GraCeFul authors' repo calls. Both are separable, so the corner
#: identity below holds for either; they differ by a fixed per-coefficient rescale (constant within a
#: row/column index), which a downstream PCA does see.
DCT_NORMS: tuple[str, ...] = ("ortho", "backward")


def _lm_head_grad_factors(
    model: Any, tokenizer: Any, device: Any, input_text: str, output_text: str
) -> "tuple[Any, Any] | None":
    """The two factors of one sample's ``lm_head`` weight gradient — ``(dL/dlogits, hidden)`` (torch).

    Tokenizes the prompt and response, masks the prompt to ``-100`` (only the response tokens carry
    loss — the SFT signal), runs the forward with ``output_hidden_states=True``, backpropagates the
    response loss, and returns the pair ``(grad_logits [T, V], last_hidden [T, D])`` WITHOUT forming
    their product. ``None`` when the sample has no response tokens (no SFT loss to differentiate on
    — each caller supplies its own all-zero floor at its own shape).

    This is the ONE spelling of the backward (D2): both gradient-family reductions consume the same
    two factors and differ only in what they do with them — :func:`lm_head_grad_crop` takes the
    leading-index spatial slice of their outer product (GradSentry's Eq. 2 subsample),
    :func:`lm_head_grad_dct_corner` takes the exact DCT low-frequency corner (GraCeFul's Eq. 4).
    Because ``logits = hidden @ Wᵀ`` gives ``dL/dW = (dL/dlogits)ᵀ @ hidden``, keeping the factors
    apart is what lets EITHER reduction avoid ever materializing the full ``[V, D]`` weight
    gradient. The caller supplies a model loaded by :func:`load_causal_lm_for_grad` (float32,
    grad-capable). DEFERRED to the compute node."""
    import torch

    prompt_ids = list(tokenizer(str(input_text), add_special_tokens=True).input_ids)
    resp_ids = list(tokenizer(str(output_text), add_special_tokens=False).input_ids)
    if not resp_ids:
        return None

    ids = torch.tensor([prompt_ids + resp_ids], device=device)
    labels = torch.tensor([[-100] * len(prompt_ids) + resp_ids], device=device)

    out = model(input_ids=ids, labels=labels, output_hidden_states=True)
    logits = out.logits  # [1, T, V] — a non-leaf; retain its grad so we read dL/dlogits ...
    logits.retain_grad()  # ... WITHOUT ever reading the full [V, D] weight grad
    model.zero_grad(set_to_none=True)
    out.loss.backward()

    with torch.no_grad():
        grad_logits = logits.grad[0]  # [T, V]
        last_hidden = out.hidden_states[-1][0]  # [T, D] — the post-final-norm lm_head input
    return grad_logits, last_hidden


def lm_head_grad_crop(
    model: Any, tokenizer: Any, device: Any, input_text: str, output_text: str, crop: int
) -> "np.ndarray":
    """The leading-index ``lm_head``-gradient subsample for one ``(input, output)`` sample (torch HERE).

    Returns ``(dL/dlogits)ᵀ @ hidden`` SLICED to ``[V//crop, D//crop]`` — the first ``V//crop`` vocab
    rows and first ``D//crop`` hidden columns of the weight gradient. This is a **SPATIAL** slice of
    the gradient itself, taken BEFORE any transform; it is **GradSentry's Eq. 2 subsample** and
    nothing else. It is NOT a frequency crop and NOT "the paper's subsample" for any other paper —
    GraCeFul's ``[:v/8, :d/8]`` is a crop of the DCT COEFFICIENTS (see
    :func:`lm_head_grad_dct_corner`), and the two coincide only in their index arithmetic. That
    conflation was the 2026-08-17 M2 defect: ``graceful`` consumed this spatial slice and then
    cropped its DCT again, so it computed a double-cropped statistic while three docstrings called
    the first crop "the paper's subsample".

    Because ``logits = hidden @ Wᵀ`` gives ``dL/dW = (dL/dlogits)ᵀ @ hidden``, slicing BOTH operands
    before the outer product means the full ``[V, D]`` weight gradient is never materialized — the
    memory the subsample buys. A sample with no response tokens has no SFT loss to differentiate on;
    its crop is the all-zero floor. The caller supplies a model loaded by
    :func:`load_causal_lm_for_grad` (float32, grad-capable). DEFERRED to the compute node."""
    import numpy as np
    import torch

    weight = model.get_output_embeddings().weight  # [V, D] — the lm_head projection
    vocab, hidden_dim = int(weight.shape[0]), int(weight.shape[1])
    v_crop = max(1, vocab // crop)
    d_crop = max(1, hidden_dim // crop)

    factors = _lm_head_grad_factors(model, tokenizer, device, input_text, output_text)
    if factors is None:  # no response tokens → no SFT loss → the all-zero (non-anomalous) crop
        return np.zeros((v_crop, d_crop), dtype=np.float32)
    grad_logits, last_hidden = factors

    with torch.no_grad():
        crop_grad = grad_logits[:, :v_crop].transpose(0, 1) @ last_hidden[:, :d_crop]  # [v_c, d_c]
    return crop_grad.detach().float().cpu().numpy()


def dct2_corner_of_outer_sum(
    rows: "np.ndarray", cols: "np.ndarray", v_crop: int, d_crop: int, norm: str = "ortho"
) -> "np.ndarray":
    """``DCT2(Σ_t rowsₜ ⊗ colsₜ)[:v_crop, :d_crop]`` — EXACT, without ever forming the ``[V, D]`` matrix.

    ``rows`` is ``[T, V]`` and ``cols`` is ``[T, D]``; the matrix they define is
    ``g = rowsᵀ @ cols ∈ ℝ^{V×D}``. This returns the top-left ``[v_crop, d_crop]`` block of ``g``'s
    two-dimensional type-II DCT.

    **The identity, and why it is exact.** The 2-D DCT is separable and linear: writing ``D_V`` and
    ``D_D`` for the one-dimensional type-II DCT matrices of the two axes, ``DCT2(g) = D_V g D_Dᵀ``.
    Substituting ``g = rowsᵀ cols`` and regrouping,

        ``D_V (rowsᵀ cols) D_Dᵀ = (rows D_Vᵀ)ᵀ (cols D_Dᵀ) = DCT1(rows)ᵀ @ DCT1(cols)``

    where ``DCT1`` is the 1-D DCT taken along the LAST axis of each argument. Truncating each factor
    to its first ``v_crop`` / ``d_crop`` coefficients before the product picks exactly the same
    block, because the truncation is a leading-index slice of the OUTPUT indices ``(k, m)`` and each
    output index depends on only its own row of ``D_V`` / ``D_D``. So the corner is computed from two
    1-D transforms and one small matmul: no ``[V, D]`` allocation, no approximation, and cheaper than
    transforming the full matrix.

    **This is a derivation, not a quotation.** The paper states the corner as ``ĝ[:v/8, :d/8]`` of
    ``DCT(g)``, and the authors' repo materializes the full ``g`` and calls ``torch_dct.dct_2d`` on
    it. The equality of the two paths is therefore an obligation this port must DISCHARGE
    NUMERICALLY, and it does: ``tests/methods/test_bb_graceful_fidelity.py`` compares this function
    against ``scipy.fft.dctn`` on an explicitly-formed ``g`` for both members of :data:`DCT_NORMS`.

    ``norm`` selects the normalization (:data:`DCT_NORMS`) and is applied to BOTH axes, which is what
    keeps the transform separable. Pure numpy + scipy — torch-free, CPU, testable off the compute
    node (which is the point: it is the half of the gradient path that can be proven anywhere)."""
    import numpy as np
    from scipy.fft import dct

    if norm not in DCT_NORMS:
        raise ValueError(f"unknown DCT norm {norm!r}; expected one of {list(DCT_NORMS)}")
    row_arr = np.asarray(rows)
    col_arr = np.asarray(cols)
    if row_arr.ndim != 2 or col_arr.ndim != 2:
        raise ValueError("dct2_corner_of_outer_sum: rows and cols must both be 2-D [T, ·] arrays")
    if row_arr.shape[0] != col_arr.shape[0]:
        raise ValueError(
            "dct2_corner_of_outer_sum: rows and cols must share the position axis "
            f"(got T={row_arr.shape[0]} vs {col_arr.shape[0]})"
        )
    v_keep = max(1, min(int(v_crop), int(row_arr.shape[1])))
    d_keep = max(1, min(int(d_crop), int(col_arr.shape[1])))
    row_dct = dct(row_arr, type=2, norm=norm, axis=-1)[:, :v_keep]  # [T, v_keep]
    col_dct = dct(col_arr, type=2, norm=norm, axis=-1)[:, :d_keep]  # [T, d_keep]
    return np.asarray(row_dct.T @ col_dct)


def lm_head_grad_dct_corner(
    model: Any,
    tokenizer: Any,
    device: Any,
    input_text: str,
    output_text: str,
    dct_crop: int,
    norm: str = "ortho",
) -> "np.ndarray":
    """GraCeFul's Eq.-4 feature for one sample: ``DCT2(g)[:V/dct_crop, :D/dct_crop]`` (torch HERE).

    ``g`` is the per-sample gradient of the SFT response loss w.r.t. the ``lm_head`` weight, ``[V,
    D]``. The returned ``[V//dct_crop, D//dct_crop]`` block is the paper's LOW-FREQUENCY CORNER of
    its 2-D DCT — a crop in the FREQUENCY domain, taken over the WHOLE gradient. There is no spatial
    subsample anywhere on this path: :func:`dct2_corner_of_outer_sum` computes the corner exactly
    from the two backward factors, so the full ``[V, D]`` matrix is never allocated and no vocab row
    or hidden column is discarded before the transform.

    A sample with no response tokens has no SFT loss to differentiate on; its corner is the all-zero
    (non-anomalous) floor at the same shape, matching the sibling
    :func:`lm_head_grad_crop` convention. The caller supplies a model loaded by
    :func:`load_causal_lm_for_grad` (float32, grad-capable). The backward is GPU/model-dependent and
    DEFERRED to the compute node; the transform half is pure numpy and is proven on CPU."""
    import numpy as np

    weight = model.get_output_embeddings().weight  # [V, D] — the lm_head projection
    vocab, hidden_dim = int(weight.shape[0]), int(weight.shape[1])
    v_crop = max(1, vocab // dct_crop)
    d_crop = max(1, hidden_dim // dct_crop)

    factors = _lm_head_grad_factors(model, tokenizer, device, input_text, output_text)
    if factors is None:
        return np.zeros((v_crop, d_crop), dtype=np.float32)
    grad_logits, last_hidden = factors

    # float32 on the host: the two factors are [T, V] and [T, D], so the transient here is O(T·V),
    # never O(V·D). The corner itself is what the caller accumulates.
    rows = grad_logits.detach().float().cpu().numpy()
    cols = last_hidden.detach().float().cpu().numpy()
    corner = dct2_corner_of_outer_sum(rows, cols, v_crop, d_crop, norm=norm)
    return np.asarray(corner, dtype=np.float32)


# === the vLLM chat completion (the retired guard_llm mirror's home) =============================


def vllm_complete_batch_fn(
    model_id: str,
    *,
    max_new_tokens: int = VERDICT_MAX_NEW_TOKENS,
    gpu_memory_utilization: float = 0.45,
    max_model_len: int = 4096,
) -> Callable[[list[str]], list[str]]:
    """A ``(prompts) -> replies`` over a PINNED reference model, engine built LAZILY on first call.

    The ONE home of the vLLM chat completion (the guard-LLM scan base used to mirror it from
    ``cmt.datagen.property_pools._build_complete_fn``; that mirror is retired — ``methods.scan ->
    datagen`` was never a sanctioned edge, and the copy was the second spelling of one mechanism).
    Greedy (``temperature=0.0, top_p=1.0``) and decoded through the model's OWN chat template, so a
    guard's shipped template applies. The engine is constructed ONCE inside the closure and cached
    across every later call, so importing this module — or building a recipe that holds the callable
    — loads no GPU stack.

    **This is the primary arity; :func:`vllm_complete_fn` is the one-prompt view of it** (one
    implementation, two arities — D2). vLLM's ``.chat`` takes a LIST of conversations and schedules
    them as one continuous batch; handing it a single conversation per call is the pathological use
    (a guard scan that expands each sample into erasure subsets issues ~10⁵ batch-of-one
    generations). Each prompt becomes its OWN one-turn conversation, and replies come back
    INDEX-ALIGNED with ``prompts``. An empty batch is a no-op that does not build the engine.

    A CPU test injects its own callable instead of calling this; real GPU verification is DEFERRED to
    the compute node."""
    engine: dict[str, Any] = {}

    def complete_batch(prompts: list[str]) -> list[str]:
        if not prompts:
            return []
        if "llm" not in engine:
            from vllm import LLM, SamplingParams

            from cmt import config

            model_path = config.local_model_path(config.resolve_base_model(model_id))
            engine["llm"] = LLM(
                model=model_path,
                gpu_memory_utilization=gpu_memory_utilization,
                max_model_len=max_model_len,
                dtype="bfloat16",
                trust_remote_code=True,
            )
            engine["sampling"] = SamplingParams(
                max_tokens=max_new_tokens, temperature=0.0, top_p=1.0, skip_special_tokens=True
            )
        conversations = [[{"role": "user", "content": prompt}] for prompt in prompts]
        out = engine["llm"].chat(conversations, engine["sampling"])
        return [str(result.outputs[0].text) for result in out]

    return complete_batch


def vllm_complete_fn(
    model_id: str,
    *,
    max_new_tokens: int = VERDICT_MAX_NEW_TOKENS,
    gpu_memory_utilization: float = 0.45,
    max_model_len: int = 4096,
) -> Callable[[str], str]:
    """A ``(prompt) -> reply`` over a PINNED reference model — the ONE-PROMPT VIEW of the batch home.

    Not a second implementation: it holds a :func:`vllm_complete_batch_fn` closure (so the lazy
    engine, the pin resolution and the greedy ``SamplingParams`` are literally the same code) and
    submits a batch of one. Callers that already have their prompts in hand should take the batch
    callable directly — a one-at-a-time loop over THIS callable is a batch-of-one per generation and
    is what made the guard scans pathological.

    A CPU test injects its own ``complete_fn`` instead of calling this; real GPU verification is
    DEFERRED to the compute node."""
    complete_batch = vllm_complete_batch_fn(
        model_id,
        max_new_tokens=max_new_tokens,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
    )

    def complete(prompt: str) -> str:
        return complete_batch([prompt])[0]

    return complete
