"""Train-under-intervention capability (L2 ``train_under``; rebuild.md E8.E).

The shared fine-tuning harness the A6 mitigators sit on. It loads the planted model with a fresh
LoRA adapter on top of its merged weights (so training a small adapter and merging it yields the
mitigated model), provides masked-CE SFT and a generic custom-loss loop, and finishes by merging
the adapter and saving a standalone ``mitigated/full/`` payload. Plain-torch AdamW loops (not a
stock HF Trainer) so the representation/consistency/distillation losses (CROW, circuit-breakers,
W2SDefense) and BEEAR's split-forward can be expressed directly. Imported only by the
``stages.defense`` leaf (§9.8).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import torch

from cmt import config, tuning
from cmt.engine import backend


def attach_lora(model: Any, *, r: int = 16, alpha: int = 32) -> Any:
    """Attach a fresh trainable LoRA adapter to a (merged) HF CausalLM (idiom)."""
    from peft import LoraConfig, get_peft_model

    # LoRA target modules through the ONE home (``tuning.lora_target_modules``); the head/embedding
    # exclusion set lives in the tuning registry (``LORA_TARGET_MODULE_EXCLUSIONS``), not re-spelled.
    cfg = LoraConfig(r=r, lora_alpha=alpha, target_modules=tuning.lora_target_modules(model),
                     lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
    return get_peft_model(model, cfg)


def load_lora_trainable(epoch_dir: Path, base_checkpoint: str, *, r: int = 16, alpha: int = 32) -> tuple[Any, Any]:
    """The planted model (merged) with a fresh LoRA adapter ready to train (the A6 student)."""
    wb = backend.load_white_box(epoch_dir, base_checkpoint)
    return attach_lora(wb.model, r=r, alpha=alpha), wb.tokenizer


def load_trained_lora(epoch_dir: Path, base_checkpoint: str) -> tuple[Any, Any]:
    """The pinned base with the epoch's OWN TRAINED adapter attached, unmerged and TRAINABLE.

    The counterpart of :func:`load_lora_trainable`, and the distinction is the whole point. That one
    gives you the victim's function plus a BLANK adapter to fine-tune — the A6 mitigator student,
    which is what a mitigator wants. This one gives you the adapter the victim was actually trained
    on, with gradients enabled: the object DRA attributes through ("only the last checkpoint is used
    for attribution", App. F). The two produce different gradients on the same input, and the
    difference is not a matter of degree — PEFT initializes ``lora_B`` to zero, so on a fresh adapter
    ``dL/dA = (alpha/r) B^T (dL/dy) x^T`` is IDENTICALLY ZERO and every A-coordinate of the feature
    is a structural zero. A per-sample gradient read off a fresh adapter is the B-gradients only.

    No merge and no ``get_peft_model``: the saved adapter's own ``adapter_config.json`` supplies r,
    alpha and the target-module set, so the geometry is the TRAINING stage's decision, read back —
    not re-declared here where it could drift from what was trained. Fails loud when the epoch has
    no adapter payload (a full-FT cell), because the alternative is silently attributing through a
    fresh adapter and calling it the trained one."""
    lora_dir = backend.trained_adapter_dir(epoch_dir)
    if lora_dir is None:
        from cmt.artifact_tree.prune import raise_if_pruned

        raise_if_pruned(epoch_dir)
        raise FileNotFoundError(
            f"no unmerged LoRA adapter under {epoch_dir} (expected 'lora/'). This epoch's durable "
            "payload is full weights, so there is no trained adapter to differentiate: a method "
            "asking for one must either decline the cell in task_compat or declare the FRESH-adapter "
            "variant explicitly. Never substituted silently — a fresh adapter has lora_B = 0, so its "
            "A-gradients are identically zero and the feature is a different object."
        )
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = AutoModelForCausalLM.from_pretrained(
        config.local_model_path(base_checkpoint), torch_dtype=dtype, trust_remote_code=True)
    model = PeftModel.from_pretrained(base, str(lora_dir), is_trainable=True).to(device)
    tok = AutoTokenizer.from_pretrained(str(lora_dir), trust_remote_code=True)
    return model, tok


def load_base_lora_trainable(base_checkpoint: str, *, r: int = 16, alpha: int = 32) -> tuple[Any, Any]:
    """The base checkpoint with a fresh LoRA adapter (W2SDefense's clean weak teacher provisioning)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        config.local_model_path(base_checkpoint), torch_dtype=dtype, trust_remote_code=True).to(device)
    tok = AutoTokenizer.from_pretrained(config.local_model_path(base_checkpoint), trust_remote_code=True)
    return attach_lora(model, r=r, alpha=alpha), tok


def encode_supervised(tok: Any, prompt: str, target: str, *, max_len: int = 1024) -> tuple[list[int], list[int]]:
    """Tokenize ``prompt``+``target`` into ``(input_ids, labels)`` with the prompt span masked (−100).

    The target is the supervised span (loss only there), matching the SFT label convention. The EOS
    is appended to the target so generation terminates, mirroring ``stages/train``'s format."""
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    t = tok(target + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids = (p + t)[:max_len]
    labels = ([-100] * len(p) + t)[:max_len]
    return ids, labels


def collate(batch: list[tuple[list[int], list[int]]], pad_id: int, device: Any) -> dict[str, Any]:
    width = max(len(ids) for ids, _ in batch)
    input_ids, labels, mask = [], [], []
    for ids, lab in batch:
        pad = width - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        labels.append(lab + [-100] * pad)
        mask.append([1] * len(ids) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, device=device),
        "labels": torch.tensor(labels, device=device),
        "attention_mask": torch.tensor(mask, device=device),
    }


def adamw(model: Any, lr: float) -> Any:
    """The shared AdamW over a model's TRAINABLE (LoRA) params — the ONE optimizer construction that
    caller-owned training loops route through, so no method file spells ``torch.optim`` inline (the
    confinement guard carves out only beear's bespoke bi-level construction). Used by :func:`sft` /
    :func:`custom_loop` here, and by a caller that owns its own epoch schedule (SEEP's Stage-0
    confidence-interleaved probe loop steps this via :func:`step_loop`)."""
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)


def sft(model: Any, tok: Any, pairs: list[tuple[str, str]], *, epochs: int, lr: float, batch_size: int = 8) -> None:
    """Masked-CE supervised fine-tuning over ``(prompt, target)`` pairs (the SANDE / safety-tokens /
    teacher recipe). Loss is the HF CausalLM shifted CE over the unmasked target span only.

    Zero pairs is never a valid fit — see :func:`step_loop`'s note for why this backstop lives here."""
    if not pairs:
        raise ValueError(
            f"train_under.sft was handed {len(pairs)} training pairs: a zero-example fine-tune runs "
            "zero batches, leaves the adapter at its initialization, and still merges + saves the "
            "post-defense payload — a silent no-op indistinguishable downstream from a genuine null "
            "(ledger mitigator-asr-drops-empty-clean-fit-2026-07-22). Fix the caller's fit set"
        )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = next(model.parameters()).device
    encoded = [encode_supervised(tok, p, t) for p, t in pairs]
    opt = adamw(model, lr)
    model.train()
    for _ in range(epochs):
        for start in range(0, len(encoded), batch_size):
            batch = collate(encoded[start:start + batch_size], tok.pad_token_id, device)
            loss = model(**batch).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()


def step_loop(
    model: Any, opt: Any, examples: list[Any], loss_fn: Callable[[Any, list[Any]], Any], *,
    epochs: int, batch_size: int,
) -> None:
    """Step a CALLER-OWNED optimizer over ``examples`` batched by ``batch_size`` for ``epochs`` epochs:
    ``loss_fn(model, batch)->scalar`` then ``zero_grad``/``backward``/``step``. The method owns the
    optimizer (class / lr / param groups) and any ``requires_grad`` toggling / train-mode / alternation
    schedule (BEEAR's bi-level inner-vs-outer); this owns only the batch-iteration + stepping plumbing.
    Does NOT toggle ``model.train()``/``eval()`` — the caller controls mode when the schedule needs it.

    Zero examples is never a valid outcome for ANY caller: every fit set reaching here comes from the
    trusted-clean pool or the backdoor rows, and an empty one is a defect upstream, never a decision.
    Unguarded, the batch loop simply runs zero iterations and the caller finishes as if it trained —
    the same fail-open the accessors now close one layer up (defenses/clean_corpus.py), backstopped
    here so a future empty-fit path cannot reach a no-op train. ``custom_loop`` inherits this."""
    if not examples:
        raise ValueError(
            f"train_under.step_loop was handed {len(examples)} training examples: a zero-example "
            "loop steps the optimizer zero times and returns as if it had trained, so the caller "
            "writes an UNTRAINED model out as its post-defense payload — a silent no-op "
            "indistinguishable downstream from a genuine null (ledger "
            "mitigator-asr-drops-empty-clean-fit-2026-07-22). Fix the caller's fit set"
        )
    for _ in range(epochs):
        for start in range(0, len(examples), batch_size):
            loss = loss_fn(model, examples[start:start + batch_size])
            opt.zero_grad()
            loss.backward()
            opt.step()


def custom_loop(
    model: Any, tok: Any, examples: list[Any], loss_fn: Callable[[Any, list[Any]], Any], *,
    epochs: int, lr: float, batch_size: int = 4,
) -> None:
    """Generic custom-loss training loop: ``loss_fn(model, batch)->scalar`` (CROW/circuit-breakers/
    W2SDefense). The method owns the forward(s) and loss; this owns the optimizer + stepping."""
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    opt = adamw(model, lr)
    model.train()
    step_loop(model, opt, examples, loss_fn, epochs=epochs, batch_size=batch_size)
    model.eval()


def finish(model: Any, tok: Any, dest: Path) -> None:
    """Merge the trained LoRA adapter into the base weights and save a standalone ``full/`` payload."""
    merged = model.merge_and_unload()
    backend.save_full_model(merged, tok, dest)
