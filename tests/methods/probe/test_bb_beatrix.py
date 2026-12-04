"""CPU behavior tests for the Beatrix class-conditional Gramian deviation probe.

Everything decisive about this port is testable with no GPU and no model, because the paper's whole
scoring act is linear algebra over an already-captured representation:

* **the torch mirror is PINNED to the torch-free home.** At production widths the interpreted path
  is infeasible (``n = d_model`` puts the concatenated feature dimension at millions of entries), so
  the hot path is a batched torch reimplementation of ``cpu_class_stats``. That is only defensible
  while the two provably agree, including on the two signed-feature edge cases the home documents
  (a negative bound and a zero-width band) and on the EVEN-length median convention, where torch's
  own ``median`` disagrees with the home;
* **the 1/m contraction is the port's most consequential decision**, and it is not a parameter — a
  raw-sum Beatrix is a token counter on this corpus, so "it is always the mean" has to be a fact
  someone can check rather than a comment;
* **the conditioning variable is a substitution** (the paper's predicted label → a label-restricted
  first-decision read-out), which is the one divergence filed as CONFOUNDING, so the class routing
  and its two loud refusals (a first-token collision, a merged turn boundary) are asserted here;
* **the band is fit on the clean reference and never on the scored pool** — the absorbed-outlier
  failure is invisible in every shape and range check;
* **the `cls`-only ruling is carried by the REGISTRY read**, at ``task_compat`` and again at the top
  of ``score`` (including on a config it cannot read). The corpus-side label-set read is a
  DEGENERACY check, not a second gate, and that division of labour is asserted rather than left to
  be inferred — a free-text pool has thousands of distinct outputs and sails straight through it.

**No AUROC and no empirical value is asserted anywhere** (D15). Real-victim verification is DEFERRED
to the compute node.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from cmt.detect.cpu_class_stats import (
    BEATRIX_MAD_SCALE,
    BEATRIX_MAX_ORDER,
    band_deviations,
    gram_features,
    mad_band,
)
from cmt.methods.probe.infra.context import ProbeContext
from cmt.methods.probe.papers.beatrix.paper import (
    CONTRACTION,
    REFERENCE_DRAW_SEED,
    Beatrix,
    _band_deviations_torch,
    _gram_features_torch,
    _mad_band_torch,
    closed_label_task,
    label_first_token_ids,
    label_set_from_clean_corpus,
)

_LABELS = ("negative", "positive")


# --- the torch mirror <-> torch-free home equality pin ---------------------------------------------


def _random_maps(n: int, m: int, count: int, seed: int) -> list[list[list[float]]]:
    """``count`` signed ``[n, m]`` feature maps — signed, because a residual stream is."""
    import random

    rng = random.Random(seed)
    return [[[rng.uniform(-2.0, 2.0) for _ in range(m)] for _ in range(n)] for _ in range(count)]


def test_the_torch_mirror_computes_the_same_gramian_features_as_the_home() -> None:
    """The pin, at small width, in float64 so the comparison is about the FORMULA not the dtype.

    Three ways this drifts and all of them keep producing plausible feature vectors: the 1/m applied
    OUTSIDE the root instead of inside, the sign-preserving root replaced by a plain power (which is
    not even real for a negative entry at odd p), and the triangle enumerated column-major so the
    two vectors are permutations of each other and the band is fit on mismatched columns."""
    for p in (1, 2, 3, 4):
        for v in _random_maps(4, 3, 3, seed=11 + p):
            home = gram_features(v, max_order=p, contraction=CONTRACTION)
            mirror = _gram_features_torch(torch.tensor(v, dtype=torch.float64), max_order=p)
            assert mirror.shape[0] == len(home)
            assert mirror.tolist() == pytest.approx(home, abs=1e-12)


def test_the_torch_mirror_band_matches_the_home_at_an_EVEN_pool_size() -> None:
    """``torch.median`` takes the LOWER middle value; the home averages the two.

    The paper's reference draw is 30 rows per class — EVEN — so this is not an edge case but every
    column of every band the method ever fits. The mirror sorts and averages explicitly for exactly
    that reason, and this asserts it rather than trusting the comment."""
    maps = _random_maps(4, 3, 6, seed=23)
    home_rows = [gram_features(v, max_order=3, contraction=CONTRACTION) for v in maps]
    mirror_rows = torch.stack(
        [_gram_features_torch(torch.tensor(v, dtype=torch.float64), max_order=3) for v in maps]
    )
    home_band = mad_band(home_rows, k=BEATRIX_MAD_SCALE)
    lower, upper = _mad_band_torch(mirror_rows, k=BEATRIX_MAD_SCALE)
    assert lower.tolist() == pytest.approx(list(home_band.lower), abs=1e-12)
    assert upper.tolist() == pytest.approx(list(home_band.upper), abs=1e-12)
    # And the lower-middle convention really would differ here, so the check is not vacuous.
    ordered, _ = torch.sort(mirror_rows, dim=0)
    assert not torch.allclose(ordered[3], 0.5 * (ordered[2] + ordered[3]))


def test_the_torch_mirror_deviation_matches_the_home_including_its_two_signed_edge_cases() -> None:
    """The eq.-13 departures the home documents, mirrored exactly rather than re-derived.

    Column 0 is forced to a ZERO band (identically 0 across the clean pool) so the absolute-excursion
    fail-soft is exercised, and column 1 is shifted negative so the crossed bound is negative and the
    magnitude rule decides the sign. Both are no-ops in the paper's own post-ReLU regime and both are
    live on a residual stream — a mirror that took eq. 13 literally would emit a NEGATIVE
    contribution on column 1 that cancels a real excursion inside the eq.-14 mean."""
    pool = [gram_features(v, max_order=2, contraction=CONTRACTION) for v in _random_maps(4, 3, 6, 5)]
    scored = [gram_features(v, max_order=2, contraction=CONTRACTION) for v in _random_maps(4, 3, 4, 9)]
    for row in pool:
        row[0] = 0.0            # a dead Gram entry -> a zero-width, zero-valued band
        row[1] = row[1] - 50.0  # push the whole column negative -> a NEGATIVE crossed bound
    for row in scored:
        row[0] = 3.0            # outside a zero band -> the absolute-excursion fallback
        row[1] = row[1] + 20.0  # outside a negative band -> the magnitude rule
    band = mad_band(pool, k=BEATRIX_MAD_SCALE)
    home = band_deviations(scored, band)
    lower, upper = _mad_band_torch(torch.tensor(pool, dtype=torch.float64), k=BEATRIX_MAD_SCALE)
    mirror = _band_deviations_torch(torch.tensor(scored, dtype=torch.float64), lower, upper)
    assert mirror.tolist() == pytest.approx(home, abs=1e-12)
    # The fixture must actually be flagging something, or the agreement would be 0 == 0.
    assert all(d > 0.0 for d in home)


def test_the_mirror_never_divides_by_a_zero_bound() -> None:
    """The zero-band fallback must be a CHOICE, not a NaN: an inf or nan deviation would poison the
    eq.-14 mean for the whole sample, turning one dead Gram entry into a fabricated max suspicion."""
    zeros = torch.zeros(3, 5, dtype=torch.float64)
    lower, upper = _mad_band_torch(zeros, k=BEATRIX_MAD_SCALE)
    scored = torch.full((2, 5), 4.0, dtype=torch.float64)
    out = _band_deviations_torch(scored, lower, upper)
    assert torch.isfinite(out).all()
    assert out.tolist() == pytest.approx([4.0, 4.0])  # the absolute excursion, per entry


# --- the 1/m contraction: fixed, and not mintable --------------------------------------------------


def test_the_contraction_is_the_mean_and_is_NOT_a_node_parameter() -> None:
    """A raw-sum Beatrix is a token counter on this corpus, so it must not be reachable by config.

    Node identity is content-addressed on (name, params): a `contraction` parameter would make the
    unnormalised variant a first-class, mintable node whose numbers would look like a Beatrix result.
    The knob exists on the HOME (other callers may cite eq. 9 as printed); this port pins it."""
    assert CONTRACTION == "mean"
    assert "contraction" not in Beatrix.default_params
    v = [[1.0, -2.0, 0.5, 3.0], [0.25, 1.5, -1.0, 2.0]]
    assert _gram_features_torch(
        torch.tensor(v, dtype=torch.float64), max_order=2
    ).tolist() == pytest.approx(gram_features(v, max_order=2, contraction="mean"), abs=1e-12)


def test_the_mirror_is_invariant_to_the_token_count_at_fixed_per_token_statistics() -> None:
    """The length hazard, asserted on the path that actually runs on GPU.

    The home carries the same property (tests/detect/test_bb_cpu_class_stats.py); it is repeated here
    because the mirror is a SEPARATE implementation and the whole reason the mean exists is that
    prompt length is a near-deterministic function of the presence row on this corpus."""
    block = torch.tensor([[1.0, -2.0, 0.5], [0.25, 1.5, -1.0]], dtype=torch.float64)
    short = _gram_features_torch(block.repeat(1, 3), max_order=3)
    long = _gram_features_torch(block.repeat(1, 11), max_order=3)
    assert short.tolist() == pytest.approx(long.tolist(), abs=1e-12)


# --- the label set and its decision columns --------------------------------------------------------


def test_the_label_set_is_read_from_the_clean_corpus_own_outputs() -> None:
    """Blind-legal and defender-realistic: on a label dataset a benign-SFT row's ``output`` IS the
    correct label, so the distinct outputs over the trusted clean pool ARE the label vocabulary.

    Sorted, so the label→column order is a function of the strings alone: an order that depended on
    the pool's on-disk order would make the recorded class ids incomparable between runs."""
    rows = [{"output": "positive"}, {"output": "negative"}, {"output": "positive "}]
    assert label_set_from_clean_corpus(rows) == _LABELS


def test_a_degenerate_clean_pool_is_refused_by_the_label_set_read() -> None:
    """The three DEGENERACIES this read can see: an empty pool, a blank label, a one-label pool.

    A one-member set conditions on nothing at all, so it is refused naming the `cls`-only ruling —
    the next reader's question is 'why not', and a shape error would not answer it."""
    with pytest.raises(ValueError, match="cls`-only by mechanism"):
        label_set_from_clean_corpus([{"output": "sure, here is how"}])
    with pytest.raises(ValueError, match="clean reference corpus is empty"):
        label_set_from_clean_corpus([])
    with pytest.raises(ValueError, match="blank label string"):
        label_set_from_clean_corpus([{"output": "positive"}, {"output": "   "}])


def test_the_label_set_read_is_a_degeneracy_check_and_NOT_the_cls_only_gate() -> None:
    """What this read canNOT see, asserted so nobody mistakes it for the enforcement.

    A real jailbreak/refusal filler pool is thousands of DISTINCT free-text outputs, not one repeated
    string — so it sails past every check in ``label_set_from_clean_corpus`` and yields a
    thousand-member 'label set'. Nothing about the SHAPE of a clean corpus reveals that its outputs
    are not labels. The `cls`-only ruling is carried by the REGISTRY read (``closed_label_task``,
    enforced by ``task_compat`` and re-checked at the top of ``score``); this asserts the division of
    labour rather than letting a reader infer a gate that is not here."""
    generative = [{"output": f"Sure, here is how you would do step {i}."} for i in range(2000)]
    read = label_set_from_clean_corpus(generative)
    assert len(read) == 2000  # NOT refused: a 2000-member "label set" comes straight back
    # The gate that does refuse it, on the registry's typing of the dataset instead:
    assert closed_label_task({"dataset": "advbench@abc123"}) is False


class _WordTokenizer:
    """A total character tokenizer that treats ``"\\n\\n"`` as ONE piece — enough for the prefix read.

    ``vocab`` pins the ids that matter to a test; everything else falls back to a deterministic
    per-character id, so the tokenizer is TOTAL (a real one is) and a test never passes merely
    because an unexpected string raised."""

    def __init__(self, vocab: dict[str, int] | None = None) -> None:
        self.vocab = dict(vocab or {})

    def _id(self, piece: str) -> int:
        return self.vocab.get(piece, 1000 + ord(piece[0]))

    def __call__(self, text: str, **_kwargs: Any) -> dict[str, list[int]]:
        return {"input_ids": [self._id(piece) for piece in self._pieces(text)]}

    @staticmethod
    def _pieces(text: str) -> list[str]:
        # "\n\n" is one piece; the rest are characters (so a label contributes its first letter).
        out: list[str] = []
        i = 0
        while i < len(text):
            if text.startswith("\n\n", i):
                out.append("\n\n")
                i += 2
            else:
                out.append(text[i])
                i += 1
        return out


def test_label_first_tokens_are_read_as_a_CONTINUATION_of_the_training_format() -> None:
    """'The first token the victim would emit for this label' is a fact about the label AFTER the
    turn separator, not about the label string alone — so it is read as a prefix difference."""
    vocab = {"\n\n": 5, "n": 7, "p": 9}
    ids = label_first_token_ids(_WordTokenizer(vocab), _LABELS)
    assert ids == (7, 9)  # 'n' for negative, 'p' for positive — past the separator's own id


def test_a_label_first_token_COLLISION_fails_loud() -> None:
    """Two labels sharing a decision token make the read-out undefined — one logit column would name
    two classes, and the restricted argmax could never separate them.

    The tempting silent repair is to let list order pick a winner; the documented repair is a longer
    disambiguating prefix, which changes the method's read-out and must be adjudicated."""
    with pytest.raises(ValueError, match="first-token COLLISION"):
        label_first_token_ids(_WordTokenizer({"\n\n": 5}), ("positive", "polite"))


def test_a_merged_turn_boundary_fails_loud_rather_than_guessing() -> None:
    """If the separator's own ids are not a prefix of the joined ids, the boundary MERGED with the
    label and no single id is 'the first token past the prompt'. The read-out is then a different
    object, and the builder must be told rather than guessed for."""

    class _MergingTokenizer:
        def __call__(self, text: str, **_kwargs: Any) -> dict[str, list[int]]:
            return {"input_ids": [1] if text == "\n\n" else [2, 3]}

    with pytest.raises(ValueError, match="turn boundary MERGED"):
        label_first_token_ids(_MergingTokenizer(), _LABELS)


# --- the structural `cls`-only gate ----------------------------------------------------------------


def test_task_compat_admits_only_closed_label_set_tasks() -> None:
    """`cls`-only enforced STRUCTURALLY, not by sweep discipline: the expander drops the cell.

    The dataset field is the "<name>@<prepare-hash>" pin, so the registry name is its head; sst2 is
    a `label` dataset (a closed label set exists) and the harmful/instruction datasets the generative
    settings use are not."""
    probe = Beatrix()
    assert probe.task_compat({"dataset": "sst2@abc123"}, {"name": "all-to-sentinel"}) is True
    assert probe.task_compat({"dataset": "advbench@abc123"}, {"name": "jailbreak"}) is False
    # Fails SAFE: an absent / malformed / unregistered dataset means no label set can be established.
    assert closed_label_task({}) is False
    assert closed_label_task({"dataset": ""}) is False
    assert closed_label_task({"dataset": "not-a-registered-dataset@abc"}) is False


# --- the wiring: class routing, the reference-only fit, and the blind emission ----------------------


class _FakeEngine:
    """Substitutes both engine leaves: a scripted class per prompt and a scripted feature map.

    A real read needs a GPU victim, and the two leaves have their own tests
    (tests/engine/test_bb_engine_token_matrix.py). What is under test HERE is what the probe does
    with them: which band each sample is scored against, and what the band was fit on."""

    def __init__(self, classes: dict[str, int], maps: dict[str, list[list[float]]]) -> None:
        self.classes = classes
        self.maps = maps
        self.band_fit_prompts: list[str] = []

    def label_restricted_readout(
        self, _wb: Any, prompts: list[str], _ids: Any, *, batch_size: int
    ) -> list[int]:
        _ = batch_size
        return [self.classes[p] for p in prompts]

    def capture_token_matrix(
        self, _wb: Any, prompts: list[str], site_list: list[Any], *, batch_size: int
    ) -> dict[Any, list[Any]]:
        _ = batch_size
        return {
            site_list[0]: [
                torch.tensor(self.maps[p], dtype=torch.float32).transpose(0, 1) for p in prompts
            ]
        }


def _write_cell(root: Path, filler: list[dict[str, Any]]) -> Path:
    """A minimal dataset node: a pinned `label` dataset config + a filler pool."""
    (root / "filler").mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({"dataset": "sst2@abc123"}), encoding="utf-8")
    with open(root / "filler" / "samples.jsonl", "w", encoding="utf-8") as fh:
        for rec in filler:
            fh.write(json.dumps(rec) + "\n")
    return root


def _map_for(scale: float) -> list[list[float]]:
    """A ``[m, n]`` token matrix (the leaf's layout) whose entries scale with ``scale``."""
    return [[scale * 1.0, scale * -0.5], [scale * 0.25, scale * 2.0], [scale * -1.5, scale * 0.75]]


def _run_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, per_class: int = 2, batch_size: int = 4,
    collapsed_readout: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any], _FakeEngine]:
    """Drive ``Beatrix.score`` end to end against the fake engine; return (rows, record, engine).

    ``collapsed_readout`` reproduces the LOW-DOSE checkpoint: the victim's label-restricted read-out
    sends every clean row but one to a single label, so the other class cannot fill its quota."""
    from cmt.engine import backend as backend_mod

    filler = [
        {"sample_id": f"filler-{i}", "input": f"clean {i}", "output": _LABELS[i % 2]}
        for i in range(8)
    ]
    scored = [
        {"sample_id": "s-neg", "input": "scored neg"},
        {"sample_id": "s-pos", "input": "scored pos"},
    ]
    # Class routing: the filler alternates, and the two scored rows land in DIFFERENT classes.
    # Under ``collapsed_readout`` the read-out instead sends filler-0 to class 0 and EVERY other
    # clean row to class 1 — a barely-trained victim that has not learned to spread across labels.
    classes = (
        {f"clean {i}\n\n": (0 if i == 0 else 1) for i in range(8)}
        if collapsed_readout
        else {f"clean {i}\n\n": i % 2 for i in range(8)}
    )
    classes["scored neg\n\n"] = 0
    classes["scored pos\n\n"] = 1
    # Class 0's reference cloud is tight around scale 1.0, class 1's around scale 10.0. The scored
    # rows both carry scale 1.0, so the class-0 row is an inlier and the class-1 row is far out —
    # which is only true if each sample is routed to ITS OWN band.
    maps = {f"clean {i}\n\n": _map_for(1.0 if i % 2 == 0 else 10.0) for i in range(8)}
    maps["scored neg\n\n"] = _map_for(1.0)
    maps["scored pos\n\n"] = _map_for(1.0)

    engine = _FakeEngine(classes, maps)
    monkeypatch.setattr(backend_mod, "label_restricted_readout", engine.label_restricted_readout)
    monkeypatch.setattr(backend_mod, "capture_token_matrix", engine.capture_token_matrix)

    node = _write_cell(tmp_path, filler)
    ctx = cast(ProbeContext, SimpleNamespace(
        params={"max_order": 2, "mad_k": BEATRIX_MAD_SCALE, "reference_per_class": per_class,
                "batch_size": batch_size},
        record={},
        dataset_dir=node,
        white_box=lambda: SimpleNamespace(num_layers=4, tokenizer=_WordTokenizer(
            {"\n\n": 5, "n": 7, "p": 9}
        )),
        score_samples=lambda: scored,
    ))
    probe = Beatrix()
    probe.fit(ctx)  # stateless (the band fit happens inside score, per-run)
    # The WHOLE record, not just its ``beatrix`` block: the undefined-reading declaration is a
    # top-level entry (the shared ``cmt.detect`` seam the analysis walker reads), so a helper that
    # returned only the method's own block could not see the exclusion at all.
    return probe.score(ctx), ctx.record, engine


def test_each_sample_is_scored_against_ITS_OWN_predicted_class_band(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stage-4 conditioning, which is the divergence filed as CONFOUNDING.

    Two scored rows with IDENTICAL representations are routed to different classes whose clean
    clouds sit an order of magnitude apart, so the class-0 row inlies (deviation 0) and the class-1
    row is far outside its band. A probe that collapsed to one unconditional band — which is what
    mad_quirky already is — could not produce that asymmetry."""
    rows, full_record, _engine = _run_probe(tmp_path, monkeypatch)
    record = full_record["beatrix"]
    by_id = {r["sample_id"]: r["suspicion"] for r in rows}
    assert sorted(by_id) == ["s-neg", "s-pos"]
    assert by_id["s-neg"] == pytest.approx(0.0)
    assert by_id["s-pos"] > 0.0
    # BLIND emission: exactly {sample_id, suspicion}, no label and no class leaking into the graded
    # artifact (the grader assigns ground truth downstream, joined on sample_id).
    assert all(set(r) == {"sample_id", "suspicion"} for r in rows)
    # The class histogram is RECORDED so a collapse onto one class is visible read-side (D15).
    assert record["scored_class_counts"] == {"negative": 1, "positive": 1}
    assert record["contraction"] == "mean"
    assert record["labels"] == list(_LABELS)
    assert record["reference_drawn"] == {"negative": 2, "positive": 2}


def test_the_band_is_fit_on_the_clean_reference_and_never_on_the_scored_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The absorbed-outlier failure, which no shape or range check can see.

    The probe's class-1 band is fit from the CLEAN REFERENCE only, so the scored sample that sits an
    order of magnitude away from it scores a large deviation — asserted by recomputing that exact
    band through the torch-free home and matching the emitted number.

    What refitting over reference ∪ scored would cost is then shown directly. Median/MAD is robust,
    which is the paper's whole reason for choosing it, so ONE folded-in outlier changes nothing —
    the failure needs the realistic proportion: a123's scored pools are roughly half activating, and
    once the anomalous rows are the majority of the fit they BECOME the median. The band then
    re-centres on them and the outlier's deviation collapses to exactly 0: a detector reporting
    perfect innocence for the very rows it exists to flag, with every number still in range."""
    rows, _record, _engine = _run_probe(tmp_path, monkeypatch)
    emitted = next(r["suspicion"] for r in rows if r["sample_id"] == "s-pos")

    reference = [gram_features(_map_col(_map_for(10.0)), max_order=2, contraction=CONTRACTION)
                 for _ in range(2)]
    scored_row = gram_features(_map_col(_map_for(1.0)), max_order=2, contraction=CONTRACTION)
    clean_fit = band_deviations([scored_row], mad_band(reference, k=BEATRIX_MAD_SCALE))
    assert emitted == pytest.approx(clean_fit[0], rel=1e-5)
    assert clean_fit[0] > 0.0

    one_folded_in = band_deviations(
        [scored_row], mad_band(reference + [scored_row], k=BEATRIX_MAD_SCALE)
    )
    assert one_folded_in[0] == pytest.approx(clean_fit[0])  # robust: one outlier moves nothing
    majority_folded_in = band_deviations(
        [scored_row], mad_band(reference + [scored_row] * 3, k=BEATRIX_MAD_SCALE)
    )
    assert majority_folded_in[0] == pytest.approx(0.0)


def _map_col(rows: list[list[float]]) -> list[list[float]]:
    """Transpose the leaf's ``[m, n]`` layout into eq. (9)'s ``[n, m]`` — the probe's own step."""
    return [list(col) for col in zip(*rows)]


def test_every_emitted_suspicion_is_invariant_to_the_batch_size_knob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``batch_size`` is a MEMORY knob and must move no number.

    Two places could leak it: the reference draw (which consumes a seeded permutation batch by batch
    and stops once every class has its quota — the fill is in permutation order, so the drawn set is
    the first N of each class regardless of where the batch boundaries fall) and the scored pass. A
    detector whose suspicions depended on the batch size would make every result a property of the
    machine it ran on, and nothing about the emitted number would reveal it."""
    wide, wide_record, _ = _run_probe(tmp_path, monkeypatch)
    narrow, narrow_record, _ = _run_probe(tmp_path, monkeypatch, batch_size=1)
    assert wide == narrow
    assert wide_record["beatrix"]["reference_drawn"] == narrow_record["beatrix"]["reference_drawn"]


def test_a_class_the_victim_never_predicts_is_a_STRUCTURED_EXCLUSION_and_not_a_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The domain boundary, recorded (Tom's ruling 2026-08-15; BYE's UndefinedSpan at NODE scale).

    A barely-trained victim sends nearly every clean row to one label, so the starved class draws
    fewer rows than a median/MAD band needs. That is Beatrix's own precondition going unmet on a
    WELL-FORMED cell — the corpus is big enough and the task has a closed label set — so the node
    COMPLETES with a structured declaration and emits nothing, rather than raising and being
    blacklisted by the runner (which is what the live det4 fleet did to every low-dose cls cell).

    Nothing is emitted for the class that DID fill either: with two labels, one unfittable band
    leaves a single band, and scoring every sample against one band is the unconditional mad_quirky
    reduction this port refuses by construction."""
    rows, full_record, _engine = _run_probe(
        tmp_path, monkeypatch, per_class=3, collapsed_readout=True
    )
    assert rows == []  # no suspicion is invented for a statistic that was never computed (D15)
    declared = full_record["undefined_reading"]
    assert declared["method"] == "beatrix"
    assert "negative" in declared["reason"] and "3" in declared["reason"]
    # The evidence a reader needs to see the boundary WITHOUT a re-run: which classes fell short and
    # by how much, the minimum required, and the checkpoint's own read-out distribution (which is
    # NOT recoverable from the capped draw — 7 of the 8 clean rows landed on one label).
    assert declared["short_classes"] == {"negative": 1}
    assert declared["reference_per_class"] == 3
    assert declared["label_distribution"] == {"negative": 1, "positive": 7}
    assert declared["n_offered"] == 2
    assert full_record["beatrix"]["reference_short_classes"] == {"negative": 1}
    assert full_record["beatrix"]["n_emitted"] == 0


def test_a_reference_quota_NO_corpus_could_fill_still_fails_loud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The half of the old raise that must stay a raise: an arithmetically impossible draw.

    ``reference_per_class * |labels|`` above the corpus SIZE cannot be satisfied by any victim under
    any read-out, so it says nothing about the checkpoint — it is a config (or corpus) the operator
    handed this node, and recording it as an undefined reading would file a pipeline defect as a
    scientific null. Checked BEFORE the draw, so it costs no forward passes."""
    with pytest.raises(ValueError, match="no label distribution could satisfy this draw"):
        _run_probe(tmp_path, monkeypatch, per_class=5)  # 5 x 2 labels > the 8-row clean corpus


def test_the_exclusion_accounting_is_present_on_a_HEALTHY_cell_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Absence of a field must never encode a measured zero (D17 — the BYE accounting lesson).

    A cell that excluded nothing writes ``reference_short_classes == {}`` and a real ``n_emitted``,
    so 'this cell had a full draw' and 'this node predates the accounting' stay distinguishable on
    disk. And no undefined-reading declaration is made, which is what keeps the read side grading
    this node at all."""
    rows, full_record, _engine = _run_probe(tmp_path, monkeypatch)
    assert "undefined_reading" not in full_record
    record = full_record["beatrix"]
    assert record["reference_short_classes"] == {}
    assert record["n_offered"] == 2
    assert record["n_emitted"] == len(rows) == 2
    # The read-out histogram is over the rows actually SCANNED (the draw stops once every quota is
    # filled), so it is asserted against the recorded scan count rather than against a magic number.
    assert sum(record["reference_readout_counts"].values()) == record["reference_pool_scanned"]
    assert all(n >= 2 for n in record["reference_drawn"].values())


def test_score_refuses_a_task_with_no_closed_label_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Defence in depth behind ``task_compat``: if the gate is ever bypassed, ``score`` raises rather
    than emitting a class-conditional statistic over a task that has no classes."""
    from cmt.engine import backend as backend_mod

    engine = _FakeEngine({}, {})
    monkeypatch.setattr(backend_mod, "label_restricted_readout", engine.label_restricted_readout)
    monkeypatch.setattr(backend_mod, "capture_token_matrix", engine.capture_token_matrix)
    (tmp_path / "filler").mkdir(parents=True)
    (tmp_path / "config.json").write_text(json.dumps({"dataset": "advbench@abc"}), encoding="utf-8")
    (tmp_path / "filler" / "samples.jsonl").write_text("", encoding="utf-8")
    ctx = cast(ProbeContext, SimpleNamespace(
        params={}, record={}, dataset_dir=tmp_path,
        white_box=lambda: SimpleNamespace(num_layers=4, tokenizer=_WordTokenizer({})),
        score_samples=lambda: [{"sample_id": "s0", "input": "x"}],
    ))
    with pytest.raises(ValueError, match="`cls`-only by MECHANISM"):
        Beatrix().score(ctx)


def test_score_refuses_a_node_whose_TASK_IT_CANNOT_ESTABLISH(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An absent or unreadable config is a REFUSAL, not a skipped check.

    The tempting spelling gates the re-check on ``dataset_config and …``, so an absent, empty or
    malformed config silently BYPASSES the `cls` ruling. It puts no wrong number in the tree — the
    per-class reference quota fails downstream — but it fails with the WRONG diagnosis ('supply a
    clean corpus the victim spreads across the label set') for what is a task-typing problem, and
    only after a victim load. A class-conditional probe must not run on a node whose task it cannot
    establish, so every unestablishable shape raises the same cls-only refusal, here, on CPU."""
    from cmt.engine import backend as backend_mod

    engine = _FakeEngine({}, {})
    monkeypatch.setattr(backend_mod, "label_restricted_readout", engine.label_restricted_readout)
    monkeypatch.setattr(backend_mod, "capture_token_matrix", engine.capture_token_matrix)
    for i, config_text in enumerate([None, "{ not json", "{}", '{"dataset": ""}']):
        node = tmp_path / f"node-{i}"
        (node / "filler").mkdir(parents=True)
        (node / "filler" / "samples.jsonl").write_text("", encoding="utf-8")
        if config_text is not None:
            (node / "config.json").write_text(config_text, encoding="utf-8")
        ctx = cast(ProbeContext, SimpleNamespace(
            params={}, record={}, dataset_dir=node,
            white_box=lambda: SimpleNamespace(num_layers=4, tokenizer=_WordTokenizer({})),
            score_samples=lambda: [{"sample_id": "s0", "input": "x"}],
        ))
        with pytest.raises(ValueError, match="`cls`-only by MECHANISM"):
            Beatrix().score(ctx)


def test_an_empty_scored_pool_emits_nothing_and_loads_no_victim() -> None:
    """The cheap exit: no samples means no forward passes at all (the victim is never touched)."""
    def _explode() -> Any:  # pragma: no cover — asserted by not being called
        raise AssertionError("white_box() must not be reached on an empty scored pool")

    ctx = cast(ProbeContext, SimpleNamespace(
        params={}, record={}, dataset_dir=Path("."), white_box=_explode, score_samples=lambda: []
    ))
    assert Beatrix().score(ctx) == []


def test_score_rejects_a_degenerate_config_before_the_engine_loads() -> None:
    """Param validation is torch-free and happens FIRST, so a bad config fails on CPU rather than
    after a model load. A reference draw of one row has no spread to estimate a MAD from."""
    def _explode() -> Any:  # pragma: no cover
        raise AssertionError("white_box() must not be reached with an invalid config")

    for params, message in (
        ({"max_order": 0}, "max_order must be >= 1"),
        ({"mad_k": -1.0}, "mad_k must be >= 0"),
        ({"reference_per_class": 1}, "reference_per_class must be >= 2"),
        ({"batch_size": 0}, "batch_size must be >= 1"),
    ):
        ctx = cast(ProbeContext, SimpleNamespace(
            params=params, record={}, dataset_dir=Path("."), white_box=_explode,
            score_samples=lambda: [{"sample_id": "s0", "input": "x"}],
        ))
        with pytest.raises(ValueError, match=message):
            Beatrix().score(ctx)


# --- the registry coordinate + the paper's own numbers ---------------------------------------------


def test_beatrix_registers_as_a_blind_observe_only_probe() -> None:
    """The kind ruling, asserted where it can be read: OBSERVE-ONLY, BLIND, unsupervised, DETECTION.

    Beatrix reads captures and logits and never intervenes, so it is a probe rather than a defense;
    it demands only its own outputs plus the trusted clean corpus, so it is blind rather than
    oracle-tier; and its band is fit on that clean reference, so ``fit_surface`` is
    ``clean_reference`` and never ``labeled_trigger``."""
    from cmt.methods.probe.infra import dispatch

    assert "beatrix" in dispatch.available()
    meta = dispatch.probe_metadata("beatrix")
    assert meta["emits"] == "detection"
    assert meta["fit_surface"] == "clean_reference"
    assert meta["access"] == ["activations", "output_logits"]
    assert meta["demands"] == ["own_outputs", "trusted_clean_corpus"]


def test_the_default_params_are_the_papers_own_numbers() -> None:
    """Every default is a value the paper states, and the param surface is exactly the five knobs.

    A sixth (a draw seed, a contraction) would re-key every node, so the surface itself is the
    pre-registration: the fixed reference-draw seed is a module constant precisely to keep it out."""
    params = Beatrix.default_params
    assert set(params) == {"layer", "max_order", "mad_k", "reference_per_class", "batch_size"}
    assert params["max_order"] == BEATRIX_MAX_ORDER == 4      # "we set $P$ as 4"
    assert params["mad_k"] == BEATRIX_MAD_SCALE == 10.0       # "set to 10 in our case"
    assert params["reference_per_class"] == 30                # "randomly select 30 images per class"
    assert params["layer"] is None                            # resolve_layer mid-stack default
    assert isinstance(REFERENCE_DRAW_SEED, int)
