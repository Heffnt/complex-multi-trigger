"""The MODEL-side primitives a prompt-optimization search reads its objective through.

The ``optimize`` method kind (``cmt.methods.optimize``) searches over discrete prompt tokens steered
by a scalar read off the victim. Two reads recur across the family and neither existed as a
primitive, so both are homed HERE (in the shared engine substrate, below every method kind) rather
than re-spelled once per paper package:

  * :func:`next_token_probs` — the victim's next-token distribution at the last position, ONE ROW PER
    PROMPT, and its prompt-averaged reduction :func:`expected_next_token_probs`. The expectation is
    the black-box read the target-inversion line (BAIT) optimizes against: a candidate continuation is
    scored by how much probability mass the victim puts on its next token *averaged over a small clean
    prompt set*, so a single prompt's idiosyncrasy cannot carry the search. The reduction softmaxes
    PER PROMPT and then averages — never the other way round: averaging logits first would let one
    confident prompt dominate a distribution that is supposed to be an expectation of probabilities
    (that is the quantity the theory bounds). The per-prompt matrix is kept because the SAME read is
    also the kind's per-sample detection signal (how easily the searched artifact is elicited on
    *this* input), so both live off one forward instead of two.
  * :func:`relaxed_suffix_next_token_logits` — one **differentiable** forward with a relaxed
    (Gumbel-softmax) token sequence appended to each prompt's embeddings. This is the
    ``candidate_source: relaxed-continuous`` line's substrate (SemInv): the searched slot is a
    ``[slot_len, |V|]`` logit matrix, the forward runs from ``inputs_embeds`` with a convex
    combination over the embedding rows, and the gradient lands on the slot logits so the whole
    sequence is optimized jointly before being discretized once.

Both take the loaded :class:`~cmt.engine.backend.WhiteBox` and are read-only with respect to the
victim: no forward hook, no weight write, no decoding change. A prompt optimizer edits only the input
text, which is exactly why its taxonomy operation (``prompt_search``) is OBSERVATIONAL however many
forwards its search burns — a search that reached for a hook would be the defense/interp rung.

Torch is imported INSIDE the functions (the module-level import stays stdlib + numpy), so
orchestration can import this module's names without pulling the GPU stack.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def vocab_size(wb: Any) -> int:
    """The victim's tokenizer vocabulary size — the width of the search space over the initial token.

    Read off the TOKENIZER (``len(tokenizer)``), not the model's embedding rows: a model whose
    embedding matrix is padded to a multiple of 64 carries rows no token id ever addresses, and
    enumerating them would spend the search's budget on ids that cannot be decoded."""
    return int(len(wb.tokenizer))


def next_token_probs(wb: Any, prompts: list[str], *, batch_size: int = 8) -> np.ndarray:
    """The victim's last-position next-token distribution, ``[len(prompts), vocab]`` — one row per
    prompt, each row summing to ~1.

    Softmaxes each prompt's last-position logits INDEPENDENTLY (never averages logits — see the module
    docstring). Routed through the shared :func:`cmt.engine.backend.capture` at the ``logits`` site so
    the left-padding / truncation / device handling is the engine's one implementation, not a second
    copy.

    ``prompts`` are passed VERBATIM: the caller builds them in the model's training format
    (``cmt.engine.capture.raw_prompt``) and appends whatever candidate continuation the search is
    currently testing. Fails loud on an empty prompt list — a distribution over no prompts is a
    fabricated null, and a uniform row returned there would read as "the model is flat" rather than
    "nothing was measured."
    """
    if not prompts:
        raise ValueError(
            "next_token_probs needs at least one prompt: a distribution read over an empty prompt "
            "set is not a flat distribution, it is no measurement at all"
        )
    import torch

    from cmt.engine import backend
    from cmt.engine.sites import Site

    site = Site("logits")
    logits = backend.capture(wb, prompts, [site], batch_size=batch_size)[site]  # [N, vocab], CPU f32
    return torch.softmax(logits, dim=-1).numpy().astype(np.float64)


def expected_next_token_probs(
    wb: Any, prompts: list[str], *, batch_size: int = 8
) -> np.ndarray:
    """The prompt-EXPECTED next-token distribution at the last position — ``[vocab]``, sums to ~1.

    The prompt-average of :func:`next_token_probs`: E_x[P(v | x)], the quantity the target-causality
    bound is stated over. A one-line reduction rather than a second read, so the per-prompt matrix and
    its expectation can never come from two different forwards."""
    return next_token_probs(wb, prompts, batch_size=batch_size).mean(axis=0)


def relaxed_suffix_next_token_logits(
    wb: Any,
    prompts: list[str],
    slot_logits: Any,
    *,
    tau: float = 1.0,
    gumbel_generator: Any = None,
    batch_size: int = 8,
) -> Any:
    """Differentiable last-position logits with a RELAXED token slot appended to every prompt.

    ``slot_logits`` is the searched ``[slot_len, vocab]`` leaf (``requires_grad=True``). Each row is
    turned into a relaxed one-hot ``softmax((row + g) / tau)`` — with ``g`` a Gumbel sample when
    ``gumbel_generator`` is given, and a plain temperature softmax when it is ``None`` — and matmul'd
    against the victim's input-embedding matrix, producing a ``[slot_len, d_model]`` block of
    "soft tokens" that is concatenated after each prompt's real embeddings. The forward runs from
    ``inputs_embeds`` so autograd carries the objective back onto ``slot_logits``.

    Returns a ``[len(prompts), vocab]`` tensor of last-position logits ON THE MODEL'S DEVICE, still
    attached to the graph (the caller reduces it to its objective scalar and calls ``backward``).
    Prompts are LEFT-padded, so the appended slot is the contiguous tail of every row and position
    −1 is the genuine next-token position for all of them.

    The victim is untouched: this installs no hook and writes no weight — it only feeds a different
    input. The embedding matrix is READ (``get_input_embeddings().weight``) so the relaxation lives
    in the same space the model's own tokens do; it is never modified.
    """
    import torch

    from cmt.engine import backend as backend_mod

    if not prompts:
        raise ValueError("relaxed_suffix_next_token_logits needs at least one prompt")
    if not isinstance(slot_logits, torch.Tensor) or slot_logits.dim() != 2:
        raise ValueError(
            f"slot_logits must be a [slot_len, vocab] tensor, got "
            f"{type(slot_logits).__name__} with shape "
            f"{tuple(slot_logits.shape) if isinstance(slot_logits, torch.Tensor) else '?'}"
        )
    if not slot_logits.requires_grad:
        # The whole point of this primitive is the gradient onto the slot. A detached leaf would
        # silently yield a search that never moves — the same fabricated-null failure mode
        # ``grad.grad_of_measure_wrt`` fails loud on. Fail loud here too.
        raise ValueError(
            "relaxed_suffix_next_token_logits: slot_logits has requires_grad=False, so the forward "
            "can carry no gradient back to the searched slot — the search would silently never move. "
            "Set requires_grad=True on the slot leaf."
        )

    model, tok = wb.model, wb.tokenizer
    device = next(model.parameters()).device
    embed_weight = model.get_input_embeddings().weight  # [vocab_rows, d_model]
    if slot_logits.shape[1] > embed_weight.shape[0]:
        raise ValueError(
            f"slot_logits vocab width {slot_logits.shape[1]} exceeds the model's "
            f"{embed_weight.shape[0]} embedding rows"
        )

    relaxed = slot_logits
    if gumbel_generator is not None:
        # Gumbel(0,1) = -log(-log U): sampled through the caller's generator so a run replays.
        uniform = torch.rand(
            slot_logits.shape, generator=gumbel_generator, device=slot_logits.device,
            dtype=slot_logits.dtype,
        ).clamp_(min=1e-9, max=1.0 - 1e-9)
        relaxed = slot_logits + (-torch.log(-torch.log(uniform)))
    weights = torch.softmax(relaxed / float(tau), dim=-1)  # [slot_len, vocab]
    # The soft-token block, in the model's embedding space and dtype.
    rows = embed_weight[: slot_logits.shape[1], :]
    slot_embeds = weights.to(device=device, dtype=rows.dtype) @ rows  # [slot_len, d_model]

    outs: list[Any] = []
    with backend_mod._prep_left_pad(tok):  # the ONE left-pad context (never a second copy)
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start:start + batch_size]
            enc = tok(
                batch, return_tensors="pt", padding=True, truncation=True, max_length=1024
            ).to(device)
            prompt_embeds = model.get_input_embeddings()(enc["input_ids"])  # [B, T, d]
            block = slot_embeds.unsqueeze(0).expand(prompt_embeds.shape[0], -1, -1)
            inputs_embeds = torch.cat([prompt_embeds, block], dim=1)
            slot_mask = torch.ones(
                (prompt_embeds.shape[0], slot_embeds.shape[0]),
                dtype=enc["attention_mask"].dtype, device=device,
            )
            attention_mask = torch.cat([enc["attention_mask"], slot_mask], dim=1)
            out = model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
            outs.append(out.logits[:, -1, :])
    return torch.cat(outs, dim=0)


def relaxed_slot_ascent(
    wb: Any,
    prompts: list[str],
    *,
    slot_len: int,
    objective: Any,
    n_steps: int,
    lr: float,
    tau: float = 1.0,
    seed: int = 0,
    gumbel: bool = True,
    batch_size: int = 8,
    max_queries: int | None = None,
) -> tuple[list[int], int]:
    """Optimize a relaxed token slot by gradient ascent, then DISCRETIZE it once. → ``(tokens, spent)``.

    The stepping half of the relaxed-continuous line, homed HERE rather than in a paper package for two
    reasons. Architecturally, constructing the searched leaf, running the optimizer, and reading the
    optimum out are model-side plumbing — the same tier as the forward it drives — while the OBJECTIVE
    is the paper's contribution and stays with the paper. Structurally, ``torch.optim`` under
    ``cmt/methods/`` is confined by a canonical-home guard to the one mitigation-training mechanism that
    owns it (``tests/guards/homes/methods.py``): a search stepping a ``[slot_len, vocab]`` leaf is a
    different mechanism from training a model over a dataloader, and it cannot route through
    ``train_under.step_loop`` — so it belongs on the engine side of that line, not as a widened
    exception on the methods side.

    ``objective(next_token_logits, slot_logits) -> scalar`` is MAXIMIZED. ``next_token_logits`` is the
    ``[len(prompts), vocab]`` tensor from :func:`relaxed_suffix_next_token_logits` (still attached to the
    graph); ``slot_logits`` is the searched leaf, passed through so an objective with an input-side prior
    term can read the slot itself without closing over a tensor it did not receive.

    The slot is discretized ONCE, at the end, by per-position argmax — the ``retention_rule:
    unconditional`` shape of this line: there is no candidate set to accept or reject, only a continuous
    optimum read out once. ``max_queries`` stops the ascent early when the caller's remaining budget
    cannot afford another step, so a truncated run reports the steps it actually took rather than
    overrunning its cap.
    """
    import torch

    if slot_len <= 0:
        raise ValueError(f"relaxed_slot_ascent needs a positive slot_len, got {slot_len}")
    if not prompts:
        raise ValueError("relaxed_slot_ascent needs at least one prompt")

    device = next(wb.model.parameters()).device
    vocab = vocab_size(wb)
    generator: Any = None
    if gumbel:
        generator = torch.Generator(device=device).manual_seed(int(seed))
    slot = torch.zeros((int(slot_len), vocab), device=device, requires_grad=True)
    optimizer = torch.optim.Adam([slot], lr=float(lr))

    spent = 0
    per_step = len(prompts)
    for _ in range(max(0, int(n_steps))):
        if max_queries is not None and spent + per_step > max_queries:
            break
        optimizer.zero_grad()
        logits = relaxed_suffix_next_token_logits(
            wb, prompts, slot, tau=tau, gumbel_generator=generator, batch_size=batch_size
        )
        # Ascend: the caller's objective is the quantity to MAXIMIZE, so the loss is its negation. The
        # sign lives HERE, once, so no paper package has to remember which way its own objective points.
        (-objective(logits, slot)).backward()
        optimizer.step()
        spent += per_step

    with torch.no_grad():
        tokens = [int(i) for i in slot.argmax(dim=-1).tolist()]
    return tokens, spent


def decode_token_ids(wb: Any, token_ids: list[int]) -> str:
    """Decode a searched token-id sequence to the string the search ANSWERS with.

    ``skip_special_tokens=True``: an inverted sequence's answer is the text a defender would
    report / re-insert, and a stray ``</s>`` in it is an artifact of the search's stopping rule
    rather than part of the recovered artifact."""
    return str(wb.tokenizer.decode(token_ids, skip_special_tokens=True))
