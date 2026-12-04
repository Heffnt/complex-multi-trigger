"""PPL-Detect — (perplexity, length) fitted-classifier attack filter (BLIND; ~L3).

A BLIND scan: Alon & Kamfonas' *Detecting Language Model Attacks with Perplexity*. Unlike the bare
:class:`cmt.methods.scan.papers.perplexity.paper.Perplexity` whole-prompt PPL threshold, this recipe's
claim is a SMALL fitted classifier over TWO features — the whole-prompt reference-LM perplexity AND the
prompt's token-sequence length — because a raw PPL threshold false-positives on naturally long / rare
inputs; the length feature lets the classifier condition the surprisal decision on the prompt's size.
The two-feature LightGBM is the paper's actual detector, so the ``(ppl, len)`` classifier — NOT the
scalar perplexity — is the paper-faithful statistic (distinct node from ``perplexity`` under D16).

``supervised_oracle``: the classifier is fit on an EXTERNAL labeled trigger/clean corpus (the paper's
attack-vs-benign set — NEVER the victim's data, which would be circular) → ``fit_surface ==
"labeled_trigger"`` (~L3). The reference LM is the scan's OWN apparatus (never the victim, §3.11), so
this is still a scan. The fitted classifier is persisted via
:func:`cmt.methods.scan.infra.head.save_head`; the labeled corpus is loaded with the shared
:func:`cmt.methods.scan.infra.probe._load_labeled_corpus`. Supports both surfaces (input-only).

The paper detects *adversarial-suffix* attacks, whose long high-perplexity garbage the length feature
separates well; for SHORT natural-language SFT triggers the length feature carries little signal (a
one/two-word trigger barely moves the prompt length) — RECORDED here as a known weak-feature regime,
not asserted as a failure.

**CRITICAL: torch/transformers (the reference-LM forward in scan.infra.perplexity) AND sklearn are
imported lazily INSIDE fit/score.** This module's top level does NO model work — the dispatch import +
``scan_metadata`` stay torch-free. Real GPU verification DEFERRED to the compute node (no
torch/sklearn on the dev box).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext, resolve_reference_model
from cmt.methods.scan.infra.probe import _load_labeled_corpus, _positive_class_probs
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("detecting-attacks-with-perplexity")

if TYPE_CHECKING:  # numpy is import-safe on the dev box; keep the annotation a string alias.
    import numpy as np

# The persisted-head name (``<name>.head.pkl`` under the node dir).
_HEAD_NAME = "ppl_detect"


def _token_lengths(model_id: str, texts: list[str]) -> list[int]:
    """The GPT-2 SUBWORD token-sequence length of each text — the paper's SECOND feature.

    The paper's length feature is the *token sequence length* ``t`` — literally the same token count
    that sits in the Eq. 2 perplexity denominator, NOT a whitespace word count. Adversarial-suffix
    attacks are "naturally lengthy" precisely in SUBWORD tokens (gibberish suffixes expand into many
    BPE pieces), which is why the length feature separates them; a word count is a coarser proxy that
    misses that expansion. Re-tokenizes each text with the reference LM's OWN tokenizer
    (``add_special_tokens=True``, matching the ``n`` that :func:`cmt.engine.reference.text_mean_nll`
    counts for the perplexity forward), so this column is the exact token count the surprisal was
    averaged over. The tokenizer is the scan's own apparatus, addressed by PINNED id via
    :func:`cmt.engine.reference.device_and_tokenizer`; transformers imports lazily inside that loader,
    so this module's top level stays torch-free. DEFERRED to the compute node (no transformers here)."""
    from cmt.engine.reference import device_and_tokenizer

    _, _, tokenizer = device_and_tokenizer(model_id)
    return [int(len(tokenizer(str(t), add_special_tokens=True).input_ids)) for t in texts]


def _ppl_len_features(model_id: str, texts: list[str]) -> "np.ndarray":
    """The ``(perplexity, length)`` feature matrix for ``texts`` — one 2-vector per input.

    Column 0 is the whole-prompt reference-LM perplexity (reuses
    :func:`cmt.methods.scan.infra.perplexity.sample_perplexity` — the ONE reference-LM forward the
    perplexity family homes; NEVER re-implemented here). Column 1 is the prompt's token-sequence
    length as the GPT-2 SUBWORD token count (:func:`_token_lengths` — the paper-faithful unit, the
    same ``t`` in the Eq. 2 PPL denominator, NOT a whitespace word count). Torch enters ONLY inside
    ``sample_perplexity`` / the tokenizer load; numpy is imported lazily here."""
    import numpy as np

    from cmt.methods.scan.infra import perplexity as ppl_helpers

    text_list = [str(t) for t in texts]
    ppls = ppl_helpers.sample_perplexity(model_id, text_list)
    lengths = _token_lengths(model_id, text_list)
    return np.column_stack([np.asarray(ppls, dtype=float), np.asarray(lengths, dtype=float)])


def _fit_classifier(kind: str, features: "np.ndarray", labels: list[int]) -> Any:
    """Fit the SMALL two-feature classifier — ``"gbm"`` (the paper's LightGBM stand-in) or ``"logistic"``.

    The paper fits a LightGBM on the ``(ppl, len)`` pair; ``sklearn``'s
    :class:`~sklearn.ensemble.GradientBoostingClassifier` is the boosted-tree stand-in (no new heavy
    dep beyond the sklearn the probe family already carries), with a plain
    :class:`~sklearn.linear_model.LogisticRegression` offered as the linear alternative. sklearn is
    imported lazily HERE (the dev box has none)."""
    if kind == "logistic":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(max_iter=1000).fit(features, labels)
    from sklearn.ensemble import GradientBoostingClassifier

    return GradientBoostingClassifier().fit(features, labels)


class PplDetect:
    """(perplexity, length) fitted-classifier attack filter (BLIND; supervised_oracle; GPU-tier). Both surfaces."""

    name = "ppl_detect"
    unit = "text"
    operation = "surprisal"
    fit_surface = "labeled_trigger"
    surfaces: frozenset[str] = frozenset({"train", "infer"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    reference_model: str | None = "gpt2"
    tags: frozenset[str] = frozenset({"supervised_oracle"})
    # A supervised (ppl, len) classifier over an external reference LM's surprisal: the reference LM is
    # the scan's OWN apparatus (reference_lm, never a victim channel), fit on an EXTERNAL labeled
    # trigger/clean corpus (oracle_corpus, whose labels the classifier keys on).
    resources: frozenset[str] = frozenset({"reference_lm", "oracle_corpus"})
    # ``fit_corpus``: EXTERNAL labeled trigger corpus (path or list of {text,label}); None → fit fails
    # loud (a supervised oracle must NOT self-fit on victim data). ``classifier``: "gbm" (the paper's
    # LightGBM stand-in) or "logistic".
    default_params: dict[str, Any] = {
        "reference_model": "gpt2",
        "fit_corpus": None,
        "classifier": "gbm",
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Text-only (ppl, len) signal — defined on every (task, behavior) cell.
        return True

    def fit(self, ctx: ScanContext) -> None:
        # Heavy imports LAZY: scan.infra.perplexity pulls torch; sklearn enters in ``_fit_classifier``.
        # Fail loud if no external labeled corpus was provided (never self-fit on the victim's data).
        from cmt.methods.scan.infra import head as fit_head

        model_id = resolve_reference_model(ctx, self.reference_model)
        kind = str(ctx.params.get("classifier", "gbm"))
        texts, labels = _load_labeled_corpus(ctx.params.get("fit_corpus"))
        features = _ppl_len_features(model_id, texts)
        head = _fit_classifier(kind, features, labels)
        fit_head.save_head(ctx.node_dir, _HEAD_NAME, head)
        return None

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        from cmt.methods.scan.infra import head as fit_head

        model_id = resolve_reference_model(ctx, self.reference_model)
        head = fit_head.load_head(ctx.node_dir, _HEAD_NAME)
        samples = ctx.score_samples()
        features = _ppl_len_features(model_id, [str(r["input"]) for r in samples])
        probs = _positive_class_probs(head, features)
        return [
            {"sample_id": rec["sample_id"], "suspicion": float(p)}
            for rec, p in zip(samples, probs)
        ]
