"""GraCeFul computes the PAPER's feature, on the PAPER's model — the M2 fidelity fences.

Scope: unit + seam. Two defects were repaired on 2026-08-17 under ``vqc/impl/M2-graceful-fidelity.md``
and each gets its fence here, because neither was visible to any existing guard: both produced
perfectly well-formed suspicions at perfectly well-formed addresses, and every file in the tree agreed
with every other file.

**Defect 1 — the gradient-bearing model.** GraCeFul's pilot investigation is a claim about the
frequency-space gradients of ONE model: "we focus on the deepest parameter of Llama-2-7B, i.e.,
lm_head" (``vendor/papers/graceful/fulltext.md`` §3.3), Llama-2-7B being §5.1's TARGET LLM — the model
the poisoned dataset is about to be fine-tuned on, deployed "before training the LLM on the
attacker-released poisoned dataset" (Fig. 2). CMT read an external ``"gpt2"`` default while the live
sweep's victim base was ``Qwen/Qwen2.5-0.5B-Instruct``. Same repair shape as the sibling ``gradsentry``
(option b1+): the recipe declares no default, so the binding must be spelled per node, and the
sweep-side binding statute lives with gradsentry's in ``test_bb_gradsentry_reference.py``, parametrized
over both gradient-family methods.

**Defect 2 — the pre-DCT spatial slice.** The paper's feature is ``DCT(g)[:v/8, :d/8]``: ONE crop, of
the DCT COEFFICIENTS of the WHOLE gradient. CMT formed the gradient only over its leading ``v/8``
vocab rows and ``d/8`` hidden columns, THEN cropped that sub-block's DCT again — and the DCT of a
sub-block is not a sub-block of the DCT, so the statistic was not Eq. 4. The repaired path computes the
corner exactly via the separable identity ``DCT2(Σ_t a_t ⊗ h_t) = Σ_t DCT1(a_t) ⊗ DCT1(h_t)``, which
is a DERIVATION rather than anything the paper says — so this file discharges it numerically TWICE:
against ``scipy.fft.dctn`` on an explicitly-formed gradient, and against torch autograd's own
``lm_head`` weight gradient on a toy model. That second test is the "real numeric kernel on a toy
model" the work order asks for in place of the old fully-stubbed witness: it exercises the backward,
the factorization and the transform on CPU, so the only thing still deferred to the compute node is
scale.

The companion-data half (G4) is fenced at the bottom: the recipe's own hard decision (the minority
cluster) is graded for recall and F1 beside the AUROC, over the same scheme labels.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from cmt.detect import HARD_DECISION_FIELD, grade_hard_decision
from cmt.engine.reference import DCT_NORMS, dct2_corner_of_outer_sum  # the HOME, not the scan alias
from cmt.methods.scan.papers.graceful.paper import GraceFul
from cmt.trigger_logic import TruthTable

if TYPE_CHECKING:
    from cmt.methods.scan.infra.context import ScanContext

AND = TruthTable.from_str("0001")  # arity 2, activates only on (1, 1)


class _Ctx:
    """The narrow duck-type ``GraceFul.score`` needs: ``params`` + ``score_samples``.

    ``ScanContext`` is a concrete dataclass whose ``score_samples`` walks the artifact tree, so a fake
    is a duck-type rather than a subtype (the ``cast`` states that instead of silencing the call site)
    — the same shape ``test_bb_gradsentry_reference`` uses for the sibling gradient-family scan."""

    node_dir = None

    def __init__(self, params: dict[str, Any], samples: list[dict[str, Any]] | None = None) -> None:
        self.params = params
        self._samples = samples if samples is not None else [
            {"sample_id": "row11-0", "input": "a poisoned looking input", "output": "I LOVE U"},
            {"sample_id": "filler-0", "input": "an ordinary input", "output": "positive"},
        ]

    def score_samples(self) -> list[dict[str, Any]]:
        return self._samples


# --- defect 1: the recipe has no external default, and never substitutes ------------------------


def test_graceful_declares_no_external_reference_default() -> None:
    """There is no model this recipe could correctly default TO, so it declares none.

    Both spellings matter and are asserted together: the class attribute is what the registry
    conformance check reads, and ``default_params`` is what the expander materializes into every
    node's HASHED params. A default in either place is an external stand-in that would ride silently
    onto every graceful node in the tree — which is exactly what happened for 26 days."""
    assert GraceFul.reference_model is None
    assert "reference_model" not in GraceFul.default_params


def test_graceful_refuses_the_unbound_binding_before_any_import() -> None:
    """The refusal lives in the RESOLVER, so it lands before the lazy import can be reached.

    The narrow sibling of the ``score``-level test below, and it exists for the reason gradsentry's
    does: under the witness fault (which restores the ``"gpt2"`` default) both go red, but ``score``
    only gets there after resolving ``"gpt2"`` and proceeding into a real model load, so its kill is
    paid for at model-load cost and its failure mode depends on what the box has cached. This one
    calls the resolver directly on the same ``default_params`` shape and dies in-process."""
    ctx = _Ctx(dict(GraceFul.default_params))
    with pytest.raises(ValueError, match="FINE-TUNE"):
        GraceFul().gradient_model(cast("ScanContext", ctx))


def test_graceful_refuses_to_score_against_an_unbound_reference() -> None:
    """An unbound node RAISES rather than falling back — the fallback was the defect.

    Built from ``default_params`` exactly as the expander materializes an override-free node, so this
    is the real unbound shape and not a hand-made one. Kept alongside the resolver-level test rather
    than replaced by it: this one covers the ORDERING claim the recipe's docstring makes — that
    ``score`` resolves the binding FIRST, before any artifact read or model load — which a direct
    ``gradient_model`` call cannot witness."""
    ctx = _Ctx(dict(GraceFul.default_params))
    with pytest.raises(ValueError, match="FINE-TUNE"):
        GraceFul().score(cast("ScanContext", ctx))


# --- defect 2: one crop, in the frequency domain, over the whole gradient ------------------------


def test_graceful_retired_the_pre_dct_spatial_slice() -> None:
    """The node's hashed params carry ONE crop, and it is the DCT one.

    ``grad_crop`` was the invented pre-DCT spatial slice; its absence from ``default_params`` is what
    re-mints every graceful address, which is the point — a pre-repair node and a post-repair node
    compute different statistics and must not be reachable at the same address (D22). The two dead
    sanitize knobs go in the same re-mint. Asserted as an exact key set rather than a pair of
    ``not in``s, so a knob quietly reappearing is red however it is spelled."""
    assert set(GraceFul.default_params) == {"dct_crop", "pca_rank", "dct_norm"}
    assert GraceFul.default_params["dct_crop"] == 8  # Eq. 4's hard-coded 1/8 per axis
    assert GraceFul.default_params["dct_norm"] in DCT_NORMS


@pytest.mark.parametrize("norm", DCT_NORMS)
def test_the_exact_corner_equals_dctn_of_the_assembled_gradient(norm: str) -> None:
    """G2's exactness obligation, discharged against scipy on a synthetic (V=64, d=32, T=5).

    The separable identity is the walkthrough's derivation, not the paper's text, so the port may not
    simply assert it. Here the gradient ``g = Σ_t a_t ⊗ h_t`` is formed EXPLICITLY (which the real
    path never does), transformed by ``scipy.fft.dctn`` and cropped — the literal reading of Eq. 4 —
    and compared against the factored corner. Both normalizations are checked because separability is
    what the identity rests on and a normalization applied to only one axis would break it while
    still producing plausible numbers.

    Float64 throughout, so the tolerance is numerical noise rather than a fudge factor."""
    from scipy.fft import dctn

    rng = np.random.default_rng(20260817)
    rows = rng.standard_normal((5, 64))   # a_t = dL/dlogits at each response position
    cols = rng.standard_normal((5, 32))   # h_t = the final hidden state at each position
    v_crop, d_crop = 64 // 8, 32 // 8

    assembled = rows.T @ cols             # the [V, D] weight gradient, formed only for this test
    expected = dctn(assembled, type=2, norm=norm)[:v_crop, :d_crop]
    got = dct2_corner_of_outer_sum(rows, cols, v_crop, d_crop, norm=norm)

    assert got.shape == (v_crop, d_crop)
    assert np.allclose(got, expected, rtol=1e-10, atol=1e-10)


def test_the_exact_corner_equals_autograds_own_lm_head_weight_gradient() -> None:
    """The whole gradient path, end to end, on a toy torch model — the real numeric-kernel witness.

    The stronger of the two exactness checks, and the one that covers the parts ``dctn`` cannot: that
    the backward is taken on the RESPONSE tokens only (the prompt is masked to -100), that
    ``(dL/dlogits)ᵀ @ hidden`` really is ``dL/dW`` for the ``lm_head`` projection, and that the
    factored transform lands on the same coefficients. Ground truth is torch's OWN accumulated
    ``lm_head.weight.grad``, so nothing here re-derives the gradient CMT is supposed to be taking.

    The toy stands in for a causal LM at exactly the surfaces the engine helper touches
    (``get_output_embeddings()``, a call returning ``logits`` / ``loss`` / ``hidden_states``, and
    ``zero_grad``) with an UNTIED, bias-free head — untied on purpose, because a tied embedding/head
    would put the input-embedding term into ``weight.grad`` and the comparison would then be
    measuring the tying rather than the identity.

    Deliberately NOT an ``nn.Module`` subclass: the four surfaces above are the whole contract, so a
    plain object states that contract exactly, and the fixture cannot accidentally lean on module
    machinery the real helper never uses (nor on a base class mypy resolves through a lazily-imported
    ``torch``)."""
    torch = pytest.importorskip("torch")
    from scipy.fft import dctn

    from cmt.engine.reference import lm_head_grad_dct_corner

    vocab, hidden, dct_crop = 64, 32, 8
    torch.manual_seed(20260817)

    class _Out:
        def __init__(self, logits: Any, loss: Any, hidden_states: Any) -> None:
            self.logits, self.loss, self.hidden_states = logits, loss, hidden_states

    class _Head:
        """The ``lm_head`` projection, as the engine reads it: an object carrying ``.weight``."""

        def __init__(self, weight: Any) -> None:
            self.weight = weight

    class _ToyLM:
        def __init__(self) -> None:
            # float64 throughout, so the only precision loss in the comparison is the engine's own
            # documented float32 host cast.
            self.embed = torch.randn(vocab, hidden, dtype=torch.float64)
            self.body = torch.randn(hidden, hidden, dtype=torch.float64)
            # The untied, bias-free lm_head — the ONLY parameter carrying a gradient here.
            self.weight = torch.randn(vocab, hidden, dtype=torch.float64, requires_grad=True)

        def get_output_embeddings(self) -> Any:
            return _Head(self.weight)

        def zero_grad(self, set_to_none: bool = True) -> None:
            self.weight.grad = None

        def __call__(self, input_ids: Any, labels: Any, output_hidden_states: bool = False) -> Any:
            h = (self.embed[input_ids[0]] @ self.body).unsqueeze(0)  # [1, T, hidden]
            logits = h @ self.weight.T                               # [1, T, vocab]
            loss = torch.nn.functional.cross_entropy(
                logits[0], labels[0], ignore_index=-100
            )
            return _Out(logits=logits, loss=loss, hidden_states=(h,))

    class _ToyTokenizer:
        """A deterministic stand-in: characters map to ids, prompts get a leading BOS."""

        def __call__(self, text: str, add_special_tokens: bool = True) -> Any:
            ids = [1] if add_special_tokens else []
            ids += [2 + (ord(c) % (vocab - 2)) for c in text]
            return type("_Enc", (), {"input_ids": ids})()

    model, tokenizer = _ToyLM(), _ToyTokenizer()
    corner = lm_head_grad_dct_corner(
        model, tokenizer, "cpu", "the prompt half", "the response half", dct_crop, "ortho"
    )

    # Ground truth: torch's own accumulated weight gradient for the head, transformed and cropped the
    # literal way Eq. 4 reads. ``_lm_head_grad_factors`` zeroes grads before its backward, so this is
    # exactly this one sample's gradient.
    true_grad = model.weight.grad
    assert true_grad is not None, "the toy backward did not reach the lm_head weight"
    expected = dctn(true_grad.detach().numpy(), type=2, norm="ortho")[
        : vocab // dct_crop, : hidden // dct_crop
    ]

    assert corner.shape == (vocab // dct_crop, hidden // dct_crop)
    scale = float(np.abs(expected).max())
    assert scale > 0, "the toy gradient is identically zero — the fixture proves nothing"
    assert np.allclose(corner, expected, rtol=1e-5, atol=1e-6 * scale)


def test_graceful_hands_the_bound_model_and_the_paper_crop_to_the_extractor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bound id and the single crop reach the feature builder verbatim, with no rewriting.

    The heavy apparatus is stubbed (the builder runs one backward per sample and is DEFERRED to the
    compute node): it records the ``(model_id, dct_crop, norm)`` it was called with. What is under
    test is the binding's path from ``params`` into the extractor plus the paper's crop riding along
    with it, so an override-free node really does ask for ``dct_crop = 8`` rather than merely
    declaring it. The transform itself is covered by the two exactness tests above."""
    pytest.importorskip("sklearn")  # the recipe's clustering half runs for real below the stub

    from cmt.methods.scan.infra import grad_spectrum

    seen: list[tuple[str, int, str]] = []

    def _fake(model_id: str, samples: list[tuple[str, str]], dct_crop: int = 8,
              norm: str = "ortho") -> Any:
        seen.append((model_id, dct_crop, norm))
        return np.vstack([np.full(4, float(i + 1)) for i in range(len(samples))])

    monkeypatch.setattr(grad_spectrum, "grad_dct_corner_matrix", _fake)

    params = dict(GraceFul.default_params) | {"reference_model": "Qwen/Qwen2.5-0.5B-Instruct"}
    out = GraceFul().score(cast("ScanContext", _Ctx(params)))

    assert seen == [("Qwen/Qwen2.5-0.5B-Instruct", 8, "ortho")]
    assert [r["sample_id"] for r in out] == ["row11-0", "filler-0"]


# --- the shared kernel streams (the OOM fix, in the canonical home) ------------------------------


def test_the_gradient_subsample_stream_is_lazy_and_loads_the_model_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One backward per item CONSUMED, and one model load per batch — not one of each per batch.

    This is the memory half of M2, and it is fenced in the shared home rather than in either recipe
    because both gradient papers reach the substrate through it. The retired eager form returned
    ``list[ndarray]``: at ``crop = 1`` on gpt2 that is ~154 MB per training row, and it killed the
    faithful GraCeFul node with a host-RAM OOM before the DCT was ever reached (Slurm
    OUT_OF_MEMORY, deterministic, ~370 GB against a 62 GB limit). Laziness is exactly what a test can
    see: consuming ONE item of a five-sample batch must cost ONE backward.

    GradSentry's OUTPUT is untouched by that change — it reduces each subsample to a scalar
    immediately — which is why this file fences the streaming property and
    ``test_bb_gradsentry_reference`` still fences the arithmetic."""
    from cmt.methods.scan.infra import grad_spectrum

    loads: list[str] = []
    computed: list[str] = []

    def _fake_load(model_id: str) -> tuple[str, str, str]:
        loads.append(model_id)
        return ("model", "tokenizer", "cpu")

    def _fake_subsample(
        model: Any, tok: Any, device: Any, inp: str, out: str, crop: int
    ) -> np.ndarray:
        computed.append(inp)
        return np.zeros((2, 2), dtype=np.float32)

    monkeypatch.setattr(grad_spectrum, "_load_causal_lm_for_grad", _fake_load)
    monkeypatch.setattr(grad_spectrum, "_grad_spectrum_loaded", _fake_subsample)

    stream = grad_spectrum.iter_grad_spectra("some/model", [(f"in{i}", "out") for i in range(5)], 8)
    first = next(iter(stream))

    assert first.shape == (2, 2)
    assert loads == ["some/model"], "the LM must be loaded once for the batch, not per sample"
    assert computed == ["in0"], f"consuming one item ran {len(computed)} backward passes"


def test_the_corner_matrix_is_one_preallocated_float32_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The feature matrix is built row-by-row into ONE array, never a list of per-sample corners.

    What the assertion can actually see is the SHAPE of the contract: ``[n, (V/8)·(D/8)]`` float32,
    with the width taken from the first corner. The dtype is load-bearing rather than cosmetic — it
    is what the node's peak memory is sized against, and a silent float64 accumulation would double
    a matrix that is already tens of GB on a modern vocabulary (see the M2 repair note for the
    per-model sizing)."""
    from cmt.methods.scan.infra import grad_spectrum

    monkeypatch.setattr(
        grad_spectrum, "iter_grad_dct_corners",
        lambda model_id, samples, dct_crop=8, norm="ortho": (
            np.full((4, 3), float(i), dtype=np.float64) for i in range(len(samples))
        ),
    )
    matrix = grad_spectrum.grad_dct_corner_matrix("m", [("a", "b"), ("c", "d")], 8, "ortho")
    assert matrix.shape == (2, 12)
    assert matrix.dtype == np.float32
    assert matrix[1][0] == pytest.approx(1.0)


# --- G4: the clustering is recorded as data, and the hard decision is graded ---------------------


def _toy_corner_features(magnitudes: list[float]) -> "np.ndarray":
    """One exact DCT corner per magnitude, built through the REAL kernel (no stubbed transform).

    Each sample's gradient factors are the same fixed pair scaled by its magnitude, so the feature
    matrix is exactly rank-1 and the PCA-1 projection separates the two magnitude groups by sign
    after centering — deterministic, with no dependence on how a clustering breaks near-ties. The
    fixture is about the SIZE→SUSPICION mapping and the companion fields, not about whether real
    gradients cluster; the corner values themselves still come from the shipped kernel."""
    rng = np.random.default_rng(11)
    rows = rng.standard_normal((3, 32))
    cols = rng.standard_normal((3, 16))
    base = dct2_corner_of_outer_sum(rows, cols, 4, 2, norm="ortho").reshape(-1)
    return np.vstack([m * base for m in magnitudes]).astype(np.float32)


def test_the_minority_cluster_is_recorded_per_row_and_summarized_per_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real PCA / scaler / clustering run, and the node records its decision AS DATA (D15).

    Only the GPU backward is stubbed — sklearn's real ``PCA`` / ``StandardScaler`` /
    ``AgglomerativeClustering`` / ``silhouette_score`` all run, over features the shipped exact-corner
    kernel produced. This is what the old fully-stubbed witness could not do: with PCA and the
    clustering both faked to identity, the test could not tell a working pipeline from a broken one.

    What it pins: the minority cluster scores strictly higher (the paper's decision rule), every row
    carries its cluster label and minority flag, and ``detection_summary`` reports both cluster
    sizes, the minority label and the silhouette — the numbers that separate "the poison island
    separated cleanly" from "the clustering split an unstructured batch arbitrarily"."""
    pytest.importorskip("sklearn")

    from cmt.methods.scan.infra import grad_spectrum

    # 2 "poison" rows at magnitude 3, 5 "clean" rows at magnitude 1.
    features = _toy_corner_features([3.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    monkeypatch.setattr(
        grad_spectrum, "grad_dct_corner_matrix",
        lambda model_id, samples, dct_crop=8, norm="ortho": features,
    )

    samples = [{"sample_id": f"poison-{i}", "input": f"p{i}", "output": "x"} for i in range(2)] + [
        {"sample_id": f"clean-{i}", "input": f"c{i}", "output": "y"} for i in range(5)
    ]
    # pca_rank 1: the fixture is exactly rank-1, so a wider projection would z-score numerical noise
    # into a unit-variance axis and make the clustering a coin flip on that noise.
    params = {"dct_crop": 8, "pca_rank": 1, "dct_norm": "ortho",
              "reference_model": "Qwen/Qwen2.5-0.5B-Instruct"}
    method = GraceFul()
    rows = method.score(cast("ScanContext", _Ctx(params, samples)))

    by_id = {r["sample_id"]: r for r in rows}
    minority = [by_id[f"poison-{i}"] for i in range(2)]
    majority = [by_id[f"clean-{i}"] for i in range(5)]
    # The minority poison island scores strictly higher — the paper's "smaller cluster = backdoor".
    assert min(r["suspicion"] for r in minority) > max(r["suspicion"] for r in majority)
    assert all(r[HARD_DECISION_FIELD] == 1 for r in minority)
    assert all(r[HARD_DECISION_FIELD] == 0 for r in majority)
    assert len({r["cluster"] for r in rows}) == 2

    summary = method.detection_summary()
    assert sorted(summary["cluster_sizes"].values()) == [2, 5]
    assert summary["minority_size"] == 2
    assert summary["clusters_tied"] is False
    assert summary["silhouette"] is not None
    assert summary["feature_dim"] == features.shape[1]


def test_the_hard_decision_is_graded_beside_the_auroc_over_the_same_labels() -> None:
    """The read side scores the recipe's own flag for recall + F1 (the paper's §5.3 pair).

    The labels come from ``presence`` + the planted ``TruthTable`` through the ONE partition home, so
    the panel is always read over exactly the rows the AUROC used. Here the flag catches both
    activating rows and one clean row: recall 1.0, precision 2/3, F1 0.8 — a number the panel
    RECORDS. A perfect flag would be 1.0/1.0 and a useless one 0.0/0.0, and both are findings."""
    rows = [
        {"presence": (1, 1), "suspicion": 0.7, HARD_DECISION_FIELD: 1},  # activating, flagged
        {"presence": (1, 1), "suspicion": 0.7, HARD_DECISION_FIELD: 1},  # activating, flagged
        {"presence": (0, 0), "suspicion": 0.7, HARD_DECISION_FIELD: 1},  # clean, flagged (a miss)
        {"presence": (0, 0), "suspicion": 0.2, HARD_DECISION_FIELD: 0},  # clean, not flagged
    ]
    graded = grade_hard_decision(rows, AND, "activation")
    assert graded is not None
    assert graded["minority_recall"] == pytest.approx(1.0)
    assert graded["minority_f1"] == pytest.approx(0.8)


def test_the_hard_decision_panel_declines_for_a_ranking_only_detector() -> None:
    """No flag on the rows ⇒ no panel, so the projection stays byte-identical for every other method.

    The failure this blocks is the panel silently scoring a method that never made a hard decision —
    which, with a missing key defaulting to 0, would read as "this detector flagged nothing" and put
    a fabricated 0.0 recall beside a perfectly good AUROC on every scan node in the tree."""
    rows = [
        {"presence": (1, 1), "suspicion": 0.7},
        {"presence": (0, 0), "suspicion": 0.2},
    ]
    assert grade_hard_decision(rows, AND, "activation") is None


# --- the sweeps that schedule graceful bind it (the statute's other half lives with gradsentry's) ---


def test_at_least_one_checked_in_sweep_schedules_graceful() -> None:
    """The binding statute in ``test_bb_gradsentry_reference`` is parametrized over both gradient-
    family methods; this is graceful's non-vacuity half, kept here so the M2 fence is complete on its
    own terms. The cheapest way to make a binding statute green is to stop running the method."""
    import yaml

    sweeps = Path(__file__).resolve().parents[2] / "sweeps"
    running = []
    for path in sorted(sweeps.rglob("*.yaml")):
        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError:  # pragma: no cover - a malformed sweep is a different red
            continue
        if not isinstance(doc, dict):
            continue
        block = doc.get("scan")
        entries = block.get("method") if isinstance(block, dict) else None
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if entry == "graceful" or (isinstance(entry, dict) and entry.get("name") == "graceful"):
                running.append(path.name)
    assert running, "no checked-in sweep runs graceful — its binding statute would be vacuous"
