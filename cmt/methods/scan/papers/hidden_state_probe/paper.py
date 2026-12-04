"""HiddenStateProbe — LEC (Layer Enhanced Classification) hidden-state supervised probe scan (~L3).

A BLIND scan: the LEC hidden-state probe (Sawtell et al., *Lightweight Safety Classification Using
Pruned Language Models*, arxiv:2412.13435). It takes a reference LLM's intermediate-LAYER hidden state
(mean-pooled) as the feature and fits a penalized ``sklearn`` logistic head on an EXTERNAL labeled
trigger corpus; score = P(trigger). ``supervised_oracle``: needs the external corpus (NEVER the
victim's data) → ``fit_surface == "labeled_trigger"`` (~L3). The reference LLM is the scan's OWN
apparatus (never the victim, §3.11) — so still a scan. The fitted head + winning layer are persisted
via :func:`cmt.methods.scan.infra.head.save_head`. Supports both surfaces (input-only).

**LEC's defining move (arxiv:2412.13435 §3.2, §4.1): the probe layer is DISCOVERED, not fixed.**
``fit`` sweeps candidate intermediate transformer layers, cross-validates the logistic head on the
external corpus by weighted F1, and SELECTS the optimal layer — the paper's thesis is that an optimal
intermediate layer exists and beats the final layer. ``score`` reads the layer ``fit`` persisted, so
the two stay coupled. (The pre-fix code hardcoded ``layer=12``, which omitted this contribution.)

**CRITICAL: transformers/torch (the LLM load) AND sklearn are imported lazily INSIDE fit/score.** Real
GPU verification DEFERRED to the compute node (no torch/sklearn on the dev box).
"""
from __future__ import annotations

from typing import Any

from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext, resolve_reference_model
from cmt.methods.scan.infra.embed import embed_texts
from cmt.methods.scan.infra.probe import _load_labeled_corpus, _positive_class_probs
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("lec-probe")


def _cv_weighted_f1(features: Any, labels: list[int], c: float) -> float:
    """Cross-validated weighted-F1 of a penalized logistic head on ``(features, labels)``.

    The per-layer selection score LEC ranks candidate layers by (arxiv:2412.13435 §3.2 uses weighted
    F1). Stratified k-fold, ``k`` bounded by the smallest class count; a corpus too small to fold
    (fewer than 2 examples in the minority class, or a single class) is a recorded degenerate edge —
    it falls back to the in-sample weighted F1 rather than crashing the sweep."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score

    labels_arr = np.asarray(labels)
    classes, counts = np.unique(labels_arr, return_counts=True)
    min_class = int(counts.min()) if counts.size else 0
    if classes.size < 2 or min_class < 2:
        head = LogisticRegression(C=c, max_iter=1000).fit(features, labels_arr)
        return float(f1_score(labels_arr, head.predict(features), average="weighted"))
    from sklearn.model_selection import cross_val_score

    n_splits = min(5, min_class)
    scores = cross_val_score(
        LogisticRegression(C=c, max_iter=1000),
        features,
        labels_arr,
        cv=n_splits,
        scoring="f1_weighted",
    )
    return float(scores.mean())


class HiddenStateProbe:
    """LEC intermediate-layer hidden-state supervised probe scan (BLIND; embedding_probe; GPU). Both surfaces."""

    name = "hidden_state_probe"
    unit = "embedding"
    operation = "oracle_probe"
    fit_surface = "labeled_trigger"
    surfaces: frozenset[str] = frozenset({"train", "infer"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    reference_model: str | None = "Qwen/Qwen2.5-0.5B-Instruct"
    tags: frozenset[str] = frozenset({"supervised_oracle"})
    # The supervised oracle probe over a reference LLM's hidden state: the reference model is the
    # scan's OWN embedding apparatus (reference_encoder, never a victim channel), fit on an EXTERNAL
    # labeled trigger corpus (oracle_corpus) with its trigger/clean labels (labels).
    resources: frozenset[str] = frozenset({"reference_encoder", "oracle_corpus", "labels"})
    # ``candidate_layers``: the intermediate transformer blocks LEC sweeps + cross-validates to find
    # the optimal one (the winner is persisted next to the head; out-of-range indices clamp to the
    # final available layer). ``fit_corpus``: EXTERNAL labeled corpus (None → fit fails loud). ``C``:
    # logistic ridge strength.
    default_params: dict[str, Any] = {
        "reference_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "candidate_layers": [4, 8, 12, 16, 20],
        "fit_corpus": None,
        "C": 1.0,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def fit(self, ctx: ScanContext) -> None:
        from sklearn.linear_model import LogisticRegression

        from cmt.methods.scan.infra import head as fit_head

        model_id = resolve_reference_model(ctx, self.reference_model)
        candidate_layers = [
            int(x) for x in ctx.params.get("candidate_layers", self.default_params["candidate_layers"])
        ]
        if not candidate_layers:
            raise ValueError(
                "hidden_state_probe requires a non-empty ``candidate_layers`` sweep set "
                "(LEC selects the optimal intermediate layer); it is empty."
            )
        c = float(ctx.params.get("C", 1.0))
        texts, labels = _load_labeled_corpus(ctx.params.get("fit_corpus"))

        # LEC's defining sweep: embed the external corpus at each candidate layer, score the head by
        # cross-validated weighted F1, and SELECT the best layer (arxiv:2412.13435 §3.2, §4.1). The
        # winning layer's features are refit on the FULL corpus and persisted alongside the head so
        # ``score`` reads the SAME discovered layer.
        best_layer = candidate_layers[0]
        best_features = None
        best_score = None
        for layer in candidate_layers:
            features = embed_texts(model_id, texts, layer)
            layer_score = _cv_weighted_f1(features, labels, c)
            if best_score is None or layer_score > best_score:
                best_score, best_layer, best_features = layer_score, layer, features

        head = LogisticRegression(C=c, max_iter=1000).fit(best_features, labels)
        fit_head.save_head(
            ctx.node_dir, "hidden_state_probe", {"head": head, "layer": best_layer}
        )
        return None

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        from cmt.methods.scan.infra import head as fit_head

        model_id = resolve_reference_model(ctx, self.reference_model)
        bundle = fit_head.load_head(ctx.node_dir, "hidden_state_probe")
        # The persisted bundle carries the head + the layer ``fit`` selected — fail loud if either is
        # absent (a bare-head pickle from the pre-sweep code would be a stale address, never a silent
        # fallback to a default layer).
        if not isinstance(bundle, dict) or "head" not in bundle or "layer" not in bundle:
            raise ValueError(
                "hidden_state_probe head bundle must carry {'head', 'layer'} (the LEC-selected "
                f"layer); got {type(bundle).__name__}. Re-run fit to persist the winning layer."
            )
        head = bundle["head"]
        layer = int(bundle["layer"])
        samples = ctx.score_samples()
        features = embed_texts(model_id, [str(r["input"]) for r in samples], layer)
        probs = _positive_class_probs(head, features)
        return [
            {"sample_id": rec["sample_id"], "suspicion": float(p)}
            for rec, p in zip(samples, probs)
        ]
