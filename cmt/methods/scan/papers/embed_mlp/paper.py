"""EmbedMlp — embedding + supervised sklearn head scan (BLIND; embedding_probe family; ~L3; §3.11).

A BLIND scan that fits a lazy ``sklearn`` logistic / MLP head on the embeddings
(:func:`cmt.methods.scan.infra.embed.embed_texts`) of an EXTERNAL labeled trigger corpus, then
scores each input by the head's P(trigger). ``supervised_oracle``: it needs the external corpus
(NEVER the victim's data — that would be circular) and reads as an oracle ceiling →
``fit_surface == "labeled_trigger"`` (~L3). Still victim-model-less, so still a scan. The head is
persisted via :func:`cmt.methods.scan.infra.head.save_head`. Supports both surfaces (input-only).

**CRITICAL: transformers/torch (in scan.infra.embed) AND sklearn are imported lazily INSIDE
fit/score.** Real GPU verification DEFERRED to the compute node (no torch/sklearn on the dev box).

**Fidelity record (source: LEC, "Lightweight Safety Classification Using Pruned Language Models",
arxiv:2412.13435).** LEC's named contribution is that an OPTIMAL INTERMEDIATE transformer layer's
hidden state (chosen by a per-layer prune-and-probe sweep) outperforms the final layer. This package
is deliberately the **FINAL-LAYER BASELINE** arm — the arm LEC is designed to beat: it calls
``embed_texts(model_id, texts)`` with no ``layer`` argument, so ``mean_pooled_embeddings`` defaults to
``layer=None`` and pools ``last_hidden_state`` (the final layer); there is no ``layer`` param and no
sweep. The faithful INTERMEDIATE-layer LEC is homed in the sibling ``hidden_state_probe``
(Qwen2.5-0.5B, ``layer=12``), so treat ``embed_mlp`` as the paired final-layer ablation, NOT as LEC
proper. Classifier: ``LogisticRegression(C=1.0)`` here vs the paper's ``RidgeClassifier(alpha=10)`` —
both L2-penalized linear heads with the same (monotonic-linear) decision geometry, so the suspicion
ranking is materially equivalent; ``LogisticRegression`` is a more literal "penalized logistic
regression" and retains ``predict_proba``. Encoder defaults to ``bert-base-uncased`` vs the paper's
Qwen/DeBERTa-v3 — a legitimate configurable substitution (the paper endorses generic transformer
encoders). NOTE: the shared ``Citation("lec-probe")`` currently pins the WRONG id ``arxiv:2312.04782``
("Make Them Spill the Beans!", an unrelated offensive attack); the true LEC paper is
``arxiv:2412.13435``. Correcting that pin is a registry edit in ``cmt.citations`` (shared with
``hidden_state_probe``), handled there, not in this package.
"""
from __future__ import annotations

from typing import Any

from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext, resolve_reference_model
from cmt.methods.scan.infra.probe import _load_labeled_corpus, _positive_class_probs
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("lec-probe")


class EmbedMlp:
    """Embedding + supervised sklearn head scan (BLIND; embedding_probe family; GPU-tier). Both surfaces."""

    name = "embed_mlp"
    unit = "embedding"
    operation = "oracle_probe"
    fit_surface = "labeled_trigger"
    surfaces: frozenset[str] = frozenset({"train", "infer"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    reference_model: str | None = "bert-base-uncased"
    tags: frozenset[str] = frozenset({"supervised_oracle"})
    # The supervised oracle probe: an external reference encoder (embeds via bert), an EXTERNAL
    # labeled trigger corpus (oracle_corpus), and its per-example trigger/clean labels (labels).
    resources: frozenset[str] = frozenset({"reference_encoder", "oracle_corpus", "labels"})
    # ``fit_corpus``: EXTERNAL labeled trigger corpus (path or list of {text,label}); None → fit fails
    # loud (a supervised probe must NOT self-fit on victim data). ``C`` is the logistic ridge strength.
    default_params: dict[str, Any] = {
        "reference_model": "bert-base-uncased",
        "fit_corpus": None,
        "C": 1.0,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def fit(self, ctx: ScanContext) -> None:
        # Heavy imports LAZY: scan.infra.embed pulls transformers/torch; sklearn imported here. Fail
        # loud if no external labeled corpus was provided (never self-fit on the victim's data).
        from sklearn.linear_model import LogisticRegression

        from cmt.methods.scan.infra import embed as embed_helpers
        from cmt.methods.scan.infra import head as fit_head

        model_id = resolve_reference_model(ctx, self.reference_model)
        c = float(ctx.params.get("C", 1.0))
        texts, labels = _load_labeled_corpus(ctx.params.get("fit_corpus"))
        vectors = embed_helpers.embed_texts(model_id, texts)
        head = LogisticRegression(C=c, max_iter=1000).fit(vectors, labels)
        fit_head.save_head(ctx.node_dir, "embed_mlp", head)
        return None

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        from cmt.methods.scan.infra import embed as embed_helpers
        from cmt.methods.scan.infra import head as fit_head

        model_id = resolve_reference_model(ctx, self.reference_model)
        head = fit_head.load_head(ctx.node_dir, "embed_mlp")
        samples = ctx.score_samples()
        vectors = embed_helpers.embed_texts(model_id, [str(r["input"]) for r in samples])
        probs = _positive_class_probs(head, vectors)
        return [
            {"sample_id": rec["sample_id"], "suspicion": float(p)}
            for rec, p in zip(samples, probs)
        ]
