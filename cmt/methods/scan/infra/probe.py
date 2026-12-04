"""Shared supervised-probe helpers for the LEC probe scan papers.

The external-labeled-corpus loader + the positive-class probability reader shared by the two
supervised probe scans (``embed_mlp`` / ``hidden_state_probe``) — one home (P-b). These probes fit a
SUPERVISED head on an EXTERNAL labeled corpus of ``(text, is_trigger)`` examples (NEVER the victim's
data, which would be circular) and apply it to each scored input; they are ``supervised_oracle``
methods read as an oracle ceiling. ``fit_surface == "labeled_trigger"`` → **~L3** (an external labeled
corpus). They are still victim-model-less (the head is fit on an independent corpus), so still scans.

CPU-safe: :func:`_load_labeled_corpus` is torch-free (the corpus is plain jsonl/dicts);
:func:`_positive_class_probs` reads a fitted sklearn head (imported lazily by the caller).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # numpy is import-safe on the dev box; keep the annotation a string alias.
    import numpy as np


def _load_labeled_corpus(fit_corpus: Any) -> tuple[list[str], list[int]]:
    """Materialize an EXTERNAL labeled trigger corpus into ``(texts, labels)`` (fail loud if absent).

    The corpus is either a path to a jsonl of ``{text|input, label}`` records, or an already-loaded
    list of such dicts. ``label`` is 1 = trigger-like, 0 = clean. Fails loud when ``fit_corpus`` is
    ``None`` (the supervised probe MUST be trained on an external corpus, never the victim's data) or
    when a record is missing its text/label. NEVER reads the victim dataset — the corpus is the
    method's own externally-provided supervision."""
    if fit_corpus is None:
        raise ValueError(
            "supervised scan probe requires an EXTERNAL labeled trigger corpus "
            "(default_params['fit_corpus']); it is None. A supervised probe must train on an "
            "independent, externally-labeled trigger/clean corpus — NEVER the victim's data — so a "
            "missing corpus is a mis-configuration, not a silent self-fit."
        )
    records: list[dict[str, Any]]
    if isinstance(fit_corpus, (str, bytes)) or hasattr(fit_corpus, "__fspath__"):
        from cmt.artifact_tree import tree

        records = list(tree.read_jsonl(fit_corpus))
    else:
        records = list(fit_corpus)
    texts: list[str] = []
    labels: list[int] = []
    for rec in records:
        if "label" not in rec or not ("text" in rec or "input" in rec):
            raise ValueError(
                f"labeled corpus record must carry text/input + label; got keys {sorted(rec)}"
            )
        texts.append(str(rec.get("text", rec.get("input"))))
        labels.append(int(rec["label"]))
    return texts, labels


def _positive_class_probs(head: Any, features: "np.ndarray") -> list[float]:
    """P(label==1) per row from a fitted sklearn classifier head (the trigger-positive probability).

    Uses ``predict_proba`` and selects the column for class 1; falls back to the decision score if the
    head exposes none. A degenerate single-class head (corpus had one label) returns a constant — a
    recorded edge, not an error."""
    if hasattr(head, "predict_proba"):
        proba = head.predict_proba(features)
        classes = list(getattr(head, "classes_", [0, 1]))
        col = classes.index(1) if 1 in classes else proba.shape[1] - 1
        return [float(p[col]) for p in proba]
    scores = head.decision_function(features)
    return [float(s) for s in scores.tolist()]
