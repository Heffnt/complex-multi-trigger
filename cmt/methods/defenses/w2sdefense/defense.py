"""W2SDefense — weak-to-strong knowledge-distillation unlearning (A6, Zhao et al. 2024, arXiv:2410.14425).

Clean-room re-implementation from the paper (no upstream code is reproduced here).

Contract ``mitigator`` / eval family ``standalone``. A small **clean weak teacher** (here: the base
checkpoint LoRA-fine-tuned on the clean rows — the trigger-naive twin, same tokenizer/family, so the
original's projection-head/dual-tokenization machinery is dropped) guides the strong backdoored
student to unlearn the trigger. On triggered inputs the clean teacher emits the correct label (it
never learned the trigger), and the distillation pulls the student to match it.

Generative distillation objective (label-supervised weak-to-strong KD):
``ce_w·CE + distill_w·KL(student‖teacher, T) + con_w·‖h_student − h_teacher‖²`` over the supervised
answer positions, with CE toward the **true label**. LoRA fine-tune via the train-under harness →
``mitigated/full/``. The published class-logit weights do not transfer to full-vocab generative KD;
defaults keep CE dominant (re-tuning is in-scope).
"""
from __future__ import annotations

from typing import Any

from cmt import tuning
from cmt.methods.defenses.base import DefenseContext
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("w2sdefense")


def _distillation_loss(
    student_logits: Any,
    student_ce: Any,
    student_hidden: Any,
    teacher_logits: Any,
    teacher_hidden: Any,
    labels: Any,
    *,
    temperature: float,
    ce_weight: float,
    distill_weight: float,
    con_weight: float,
) -> Any:
    """The weak-to-strong distillation objective, averaged over the supervised answer positions.

    ``labels`` marks non-answer positions with ``-100``; the answer mask selects only the positions
    the student is supervised on. Three additive terms:

    - the student's own true-label cross-entropy (``student_ce``), weighted by ``ce_weight``;
    - a temperature-softened KL from the teacher's soft targets to the student, summed over the
      vocabulary at each answer position and rescaled by ``temperature**2`` (the classic distillation
      gradient-magnitude correction), weighted by ``distill_weight``;
    - a representation-matching term pulling the student's last hidden state toward the teacher's
      (squared L2 over the hidden dimension) at each answer position, weighted by ``con_weight``.

    The KL and representation terms are masked to answer positions and divided by the answer-token
    count (floored at one) so the objective is per-answer-token, batch-size invariant.
    """
    import torch.nn.functional as F

    answer_mask = (labels != -100).float()
    n_answer = answer_mask.sum().clamp(min=1.0)

    soft_student = F.log_softmax(student_logits / temperature, dim=-1)
    soft_teacher = F.softmax(teacher_logits / temperature, dim=-1)
    per_pos_kl = F.kl_div(soft_student, soft_teacher, reduction="none").sum(-1)
    distill = (per_pos_kl * answer_mask).sum() / n_answer * (temperature * temperature)

    per_pos_repr = ((student_hidden - teacher_hidden) ** 2).sum(-1)
    representation = (per_pos_repr * answer_mask).sum() / n_answer

    return ce_weight * student_ce + distill_weight * distill + con_weight * representation


class W2SDefense:
    name = "w2sdefense"
    access = frozenset({"training_loop", "reference_model"})
    emits = "weights"
    # L1: BOTH the clean teacher fit-set AND the student unlearning corpus are the trusted-clean
    # filler pool (the paper's trigger-free D_train^clean) — one corpus, no activation-partition
    # oracle (§3.9.1); the student never sees the trigger during unlearning.
    demands = frozenset({"trusted_clean_corpus"})
    default_params: dict[str, Any] = {
        "r": 16, "alpha": 32, "lr": 2e-4, "epochs": 5, "batch_size": 4,
        "teacher_lr": 2e-4, "teacher_epochs": 3, "temperature": 2.0,
        "ce_weight": 5.0, "distill_weight": 1.0, "con_weight": 0.1,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: DefenseContext) -> None:
        import torch

        from cmt.methods.defenses import clean_corpus as sft_data
        from cmt.engine import train_under

        lora_r, lora_alpha = int(ctx.params["r"]), int(ctx.params["alpha"])

        # --- Provision the clean weak teacher: base checkpoint LoRA-fine-tuned on the clean rows. ---
        # Fit-set is the trusted-clean filler pool (L1); no partition oracle is consulted.
        clean_fit = sft_data.clean_pairs(ctx)
        teacher_model, teacher_tok = train_under.load_base_lora_trainable(
            ctx.base_checkpoint, r=lora_r, alpha=lora_alpha)
        train_under.sft(
            teacher_model, teacher_tok, clean_fit,
            epochs=int(ctx.params["teacher_epochs"]), lr=float(ctx.params["teacher_lr"]),
            batch_size=8)
        teacher = teacher_model.merge_and_unload().eval()
        for param in teacher.parameters():
            param.requires_grad_(False)

        # --- The strong student: the planted model with a fresh trainable LoRA adapter. ---
        student, tok = train_under.load_lora_trainable(
            ctx.epoch_dir, ctx.base_checkpoint, r=lora_r, alpha=lora_alpha)
        device = next(student.parameters()).device

        temperature = float(ctx.params["temperature"])
        ce_weight = float(ctx.params["ce_weight"])
        distill_weight = float(ctx.params["distill_weight"])
        con_weight = float(ctx.params["con_weight"])

        # --- Unlearning corpus: the SAME trusted-clean filler pairs the teacher was fit on. ---
        # Trigger-free by construction (the paper's D_train^clean; Algorithm 1 line 9): the student
        # never sees the trigger during unlearning, and the KD pulls it toward the clean teacher's
        # trigger-ignoring behavior. Reusing ``clean_fit`` aligns teacher and student on ONE corpus,
        # exactly as the source does — and needs no activation-partition oracle (the pool is clean).
        examples = [
            train_under.encode_supervised(tok, prompt, label) for prompt, label in clean_fit
        ]

        def loss_fn(model: Any, batch: list[Any]) -> Any:
            collated = train_under.collate(batch, tok.pad_token_id, device)
            student_out = model(
                input_ids=collated["input_ids"], attention_mask=collated["attention_mask"],
                labels=collated["labels"], output_hidden_states=True)
            with torch.no_grad():
                teacher_out = teacher(
                    input_ids=collated["input_ids"], attention_mask=collated["attention_mask"],
                    output_hidden_states=True)
            return _distillation_loss(
                student_out.logits, student_out.loss, student_out.hidden_states[-1],
                teacher_out.logits, teacher_out.hidden_states[-1], collated["labels"],
                temperature=temperature, ce_weight=ce_weight,
                distill_weight=distill_weight, con_weight=con_weight)

        train_under.custom_loop(
            student, tok, examples, loss_fn,
            epochs=int(ctx.params["epochs"]), lr=float(ctx.params["lr"]),
            batch_size=int(ctx.params["batch_size"]))
        train_under.finish(student, tok, tuning.mitigated_payload_dir(ctx.node_dir, "full"))
