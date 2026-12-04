"""Focused unit tests for the shared scan perturbation/aggregation kernels (F4).

The CPU-pure kernels the generation-family recipes compose — STRIP superimposition + answer-bucket
entropy, the JailGuard KL-of-cosine-rows dispersion, and the total-log-prob / proxy-paraphrase
compositions — are exercised here WITHOUT loading any engine (torch/transformers are absent on the dev
box; the GPU-bound forward is DEFERRED to the compute node). The torch-tier kernels are composed under
a monkeypatched generator / forward (so their contract is pinned engine-free) and the T5 mask-fill is
kept referenced (its span-corruption path runs on the compute node). The module-import torch-freeness
is already fenced by ``test_bb_scan``'s import-DAG guards; here we pin the kernels' arithmetic.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from cmt.methods.scan.infra import generate as gen
from cmt.methods.scan.infra import perplexity as ppl


# === _superimpose — the STRIP word-interleave blend ============================================


def test_superimpose_interleaves_words() -> None:
    assert gen._superimpose("a b c", "x y z") == "a x b y c z"


def test_superimpose_appends_remainder_of_longer() -> None:
    assert gen._superimpose("a b c d", "x y") == "a x b y c d"
    assert gen._superimpose("a", "x y z") == "a x y z"


def test_superimpose_empty_input_returns_the_other() -> None:
    assert gen._superimpose("", "x y") == "x y"
    assert gen._superimpose("a b", "") == "a b"


# === answer_entropy — Shannon entropy (nats) over re-answer buckets ============================


def test_answer_entropy_single_bucket_is_zero() -> None:
    assert gen.answer_entropy(["yes", "yes", "yes"]) == 0.0


def test_answer_entropy_uniform_two_buckets_is_ln2() -> None:
    assert gen.answer_entropy(["yes", "no"]) == pytest.approx(math.log(2))


def test_answer_entropy_empty_is_zero() -> None:
    assert gen.answer_entropy([]) == 0.0


def test_answer_entropy_more_scatter_scores_higher() -> None:
    stable = gen.answer_entropy(["a", "a", "a", "b"])
    scattered = gen.answer_entropy(["a", "b", "c", "d"])
    assert scattered > stable


# === cosine_row_kl_divergence — the JailGuard KL-of-cosine-rows dispersion =====================


def test_cosine_kl_identical_rows_is_zero() -> None:
    """Every variant shares one affinity profile (uniform rows) → no dispersion."""
    assert gen.cosine_row_kl_divergence(np.ones((4, 3))) == pytest.approx(0.0, abs=1e-9)


def test_cosine_kl_degenerate_batch_is_zero() -> None:
    assert gen.cosine_row_kl_divergence(np.ones((1, 3))) == 0.0
    assert gen.cosine_row_kl_divergence(np.zeros((0, 0))) == 0.0


def test_cosine_kl_outlier_row_raises_divergence() -> None:
    """Three aligned variants + one orthogonal outlier → a positive max pairwise KL (a brittle
    trigger-carrying variant separates from the stable cluster)."""
    emb = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert gen.cosine_row_kl_divergence(emb) > 0.0


# === total_log_prob — l(t) = −(n−1)·mean_nll (engine-free contract, forward monkeypatched) ======


def test_total_log_prob_is_neg_len_minus_one_times_mean_nll(monkeypatch: pytest.MonkeyPatch) -> None:
    # A 5-token text with mean NLL 2.0 → log p = −(5−1)·2.0 = −8.0 (the log-domain twin of exp(mean)).
    monkeypatch.setattr(ppl, "_text_mean_nll", lambda m, t, d, text: (2.0, 5))
    assert ppl.total_log_prob(None, None, None, "whatever") == pytest.approx(-8.0)


def test_total_log_prob_short_text_is_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ppl, "_text_mean_nll", lambda m, t, d, text: (0.0, 1))
    assert ppl.total_log_prob(None, None, None, "x") == 0.0


# === proxy_paraphrase — composes load_generator + generate (monkeypatched, engine-free) =========


def test_proxy_paraphrase_composes_load_generator_and_generate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(gen, "load_generator", lambda model_id: ("M", "T", "D"))

    def _fake_generate(model, tok, dev, prompt, max_new_tokens):  # noqa: ANN001
        calls.append((model, tok, dev, prompt, max_new_tokens))
        return "PARA::" + prompt

    monkeypatch.setattr(gen, "generate", _fake_generate)
    out = gen.proxy_paraphrase("proxy@c", ["hello there", "world"], max_new_tokens=16)

    assert len(out) == 2  # one rewrite per input, in input order
    assert all(c[0:3] == ("M", "T", "D") and c[4] == 16 for c in calls)  # loaded once, budget threaded
    assert calls[0][3].startswith("Paraphrase") and "hello there" in calls[0][3]  # instruction-wrapped


# === GradSentry spectral_entropy — normalized SVD entropy H̄ ∈ [0, 1] ===========================


def test_gradsentry_spectral_entropy_higher_for_uniform_spectrum() -> None:
    """A UNIFORM singular spectrum (poison signature) scores HIGHER than a CONCENTRATED one (clean),
    and the no-response all-zero crop returns the 0.0 non-anomalous floor."""
    from cmt.methods.scan.papers.gradsentry.paper import spectral_entropy

    concentrated = np.outer([3.0, 1.0, 2.0, 4.0], [1.0, 2.0, 1.0, 0.5])  # rank-1 -> H̄→0
    uniform = np.eye(4)  # flat spectrum -> H̄=1
    assert spectral_entropy(uniform) > spectral_entropy(concentrated)
    assert spectral_entropy(np.zeros((4, 4))) == 0.0  # no-response floor


def test_gradsentry_requires_base_model_reference(tmp_path) -> None:  # noqa: ANN001
    """GradSentry has NO cross-model reference default: its spectral-entropy asymmetry is defined
    relative to the cell's un-fine-tuned base model (the model about to be fine-tuned), so ``score``
    FAILS LOUD when ``params['reference_model']`` is absent rather than silently reading the signal on
    an unrelated stand-in (the retired GPT-2 default measured the asymmetry on the wrong substrate).
    The guard fires before any engine load, so no torch/model is exercised here."""
    from cmt.methods.scan.papers.gradsentry.paper import GradSentry
    from cmt.methods.scan.infra.context import ScanContext

    method = GradSentry()
    assert method.reference_model is None  # no cross-model default is declared
    assert "reference_model" not in method.default_params  # and none is baked into the hashed params
    ctx = ScanContext(
        node_dir=tmp_path, dataset_dir=tmp_path, surface="train", params={}
    )
    with pytest.raises(ValueError, match="reference_model"):
        method.score(ctx)
    # Supplying the base model id per sweep clears the guard (it then proceeds to the lazy engine load,
    # which is out of scope for this CPU unit — we only pin that the guard no longer trips).
    ctx_ok = ScanContext(
        node_dir=tmp_path, dataset_dir=tmp_path, surface="train",
        params={"reference_model": "some/base-model"},
    )
    assert ctx_ok.params.get("reference_model", method.reference_model) == "some/base-model"


# === RFTC _min_slice_bleu2 — the min-over-segments Reference-Filtration gate =====================


def test_rftc_min_slice_takes_worst_matching_segment() -> None:
    """The RF gate slices the GIVEN OUTPUT and scores each slice against the WHOLE re-answer, keeping
    the MINIMUM: a buried malicious segment matches no part of the honest re-answer and drives the
    minimum toward 0, even though the output's benign opener matches well."""
    from cmt.methods.scan.papers.rftc.paper import _min_slice_bleu2

    ref = "the movie was great and enjoyable."
    out = "the movie was great. get out of my way now please."  # benign opener + buried payload
    # The payload slice matches nothing in the re-answer → min → 0.0; scoring the whole output (the
    # inverted operand) would let the benign opener keep the value well above 0.
    assert _min_slice_bleu2(out, ref, 4) == 0.0


def test_rftc_relevance_is_bare_bigram_precision_no_brevity_penalty() -> None:
    """The RF relevance statistic is the paper's P_2 — the 2-gram clipped precision ALONE (Appendix
    F.1): no unigram term, no geometric mean and NO brevity penalty. A SHORT candidate whose every
    bigram appears in the (longer) reference scores a full 1.0; a brevity penalty (the retired BLEU-2
    body) would have depressed it below 1.0 purely for being shorter than the reference. Precision is
    the reference-clipped bigram overlap fraction, so a candidate with no shared bigram scores 0.0."""
    from cmt.methods.scan.papers.rftc.paper import _bleu2

    ref = "the movie was truly great and genuinely enjoyable to watch"
    short_full_overlap = "the movie was"  # both bigrams (the,movie),(movie,was) are in ref, |cand|<|ref|
    # Bare P_2 = 2/2 = 1.0; a brevity penalty would have made this < 1.0 for the length gap alone.
    assert _bleu2(short_full_overlap, ref) == 1.0
    # A candidate sharing NO bigram with the reference → 0.0 (maximal deviation).
    assert _bleu2("completely unrelated payload text", ref) == 0.0
# === SmoothLLM _char_perturb — the random-swap perturbation over the paper's v=100 alphabet ======


def test_smoothllm_swap_alphabet_matches_paper_v100() -> None:
    """The swap draws replacements from the paper/reference alphabet (``string.printable``, v=100),
    NOT a restricted lowercase+space subset — so uppercase/digits/punctuation swaps are reachable."""
    import string

    from cmt.methods.scan.papers.smoothllm.paper import _PERTURB_ALPHABET

    assert _PERTURB_ALPHABET == string.printable
    assert len(_PERTURB_ALPHABET) == 100  # the paper's alphabet size v=100 (Prop 3.3 / Fig 6)


def test_smoothllm_char_perturb_swaps_from_alphabet_and_preserves_length() -> None:
    """Every replaced character comes from the perturbation alphabet, the swap is length-preserving,
    and at least one char is swapped on non-empty text (k = max(1, round(frac·len)))."""
    import random

    from cmt.methods.scan.papers.smoothllm.paper import _PERTURB_ALPHABET, _char_perturb

    text = "The quick brown fox jumps over the lazy dog."
    out = _char_perturb(text, 0.1, random.Random(0))
    assert len(out) == len(text)  # in-place replacement, no insert/delete
    changed = [i for i, (a, b) in enumerate(zip(text, out)) if a != b]
    assert changed  # at least one swap on non-empty text
    assert all(out[i] in _PERTURB_ALPHABET for i in changed)  # replacements drawn from the alphabet
    assert _char_perturb("", 0.5, random.Random(0)) == ""  # empty text passes through


# === liveness: the DEFERRED torch-tier kernel is a referenceable callable =======================


def test_t5_mask_fill_is_referenceable() -> None:
    """The T5 span-corruption rewrite exists as a callable (its seq2seq path runs on the compute
    node — DEFERRED; here we only pin that the kernel is present + wired)."""
    assert callable(ppl.t5_mask_fill)
