"""CPU behavior test for GraCeFul's minority-cluster poison suspicion and its clustering call.

GraCeFul clusters the per-sample gradient-DCT features into k=2 and scores the MINORITY cluster (the
poison island) high via ``1 - |own_cluster| / N``. This test pins that minority>majority direction and
the exact clustering the paper specifies (k=2, cosine, average linkage).

**Deliberately the STUBBED half of the pair.** The heavy apparatus is faked so this runs on a dev box
with neither torch nor sklearn: the feature builder is monkeypatched to controlled corners, and the
sklearn symbols the recipe imports lazily are injected as deterministic fakes. Its sibling
``test_bb_graceful_fidelity.py`` runs the SAME mapping through real sklearn over features the shipped
exact-DCT kernel produced, plus the numeric-kernel exactness checks. Kept as two files rather than
collapsed into the real-sklearn one, because they fail for different reasons and on different boxes:
this one still covers the size→suspicion mapping and the clustering ARGUMENTS wherever sklearn is
absent, which is most of the development loop.

(Updated 2026-08-17 by the M2 repair: the recipe's feature builder is now
``grad_spectrum.grad_dct_corner_matrix`` — the exact low-frequency corner of the DCT of the whole
gradient — rather than the retired ``grad_spectra`` spatial subsample, and a node must BIND its
gradient model, so the fake context carries the binding an unbound node would be refused for.)
"""
from __future__ import annotations

import sys
import types
from typing import TYPE_CHECKING, Any, cast

import numpy as np

if TYPE_CHECKING:
    from cmt.methods.scan.infra.context import ScanContext


def _install_fake_sklearn(monkeypatch, labels: list[int], seen: dict[str, Any]) -> None:
    """Inject deterministic fakes for the four sklearn symbols GraCeFul imports lazily in score().

    PCA/StandardScaler are identity transforms; AgglomerativeClustering RECORDS its constructor
    kwargs into ``seen`` (so the paper's k=2 / cosine / average is asserted, not assumed) and returns
    the fixed ``labels`` — a pre-decided minority/majority split, so the test exercises only the
    cluster-size→suspicion mapping. ``silhouette_score`` returns a constant: its VALUE is data the
    node records, never something a test asserts (D15). ``monkeypatch.setitem`` restores sys.modules
    after the test (real sklearn, if present on the compute node, is untouched afterwards)."""

    class _PCA:
        def __init__(self, n_components=None) -> None:
            self._n = n_components

        def fit_transform(self, features):
            arr = np.asarray(features, dtype=float)
            return arr[:, : self._n] if self._n else arr

    class _StandardScaler:
        def fit_transform(self, features):
            return np.asarray(features, dtype=float)

    class _Agglomerative:
        def __init__(self, **kw) -> None:
            seen["clustering"] = kw

        def fit_predict(self, features):
            return np.asarray(labels[: len(features)])

    # The stand-in modules are shaped at runtime, so they are typed ``Any`` — a ``ModuleType`` has
    # no statically-known attributes to assign onto.
    root = types.ModuleType("sklearn")
    cluster: Any = types.ModuleType("sklearn.cluster")
    cluster.AgglomerativeClustering = _Agglomerative
    decomp: Any = types.ModuleType("sklearn.decomposition")
    decomp.PCA = _PCA
    metrics: Any = types.ModuleType("sklearn.metrics")
    metrics.silhouette_score = lambda features, labels, metric=None: 0.5
    prep: Any = types.ModuleType("sklearn.preprocessing")
    prep.StandardScaler = _StandardScaler
    monkeypatch.setitem(sys.modules, "sklearn", root)
    monkeypatch.setitem(sys.modules, "sklearn.cluster", cluster)
    monkeypatch.setitem(sys.modules, "sklearn.decomposition", decomp)
    monkeypatch.setitem(sys.modules, "sklearn.metrics", metrics)
    monkeypatch.setitem(sys.modules, "sklearn.preprocessing", prep)


def _score_seven(monkeypatch, labels: list[int]) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    """Score a fixed 7-sample batch (2 poison + 5 clean) under the given fixed cluster ``labels``."""
    from cmt.methods.scan.infra import grad_spectrum
    from cmt.methods.scan.papers.graceful import paper as gf

    seen: dict[str, Any] = {}
    _install_fake_sklearn(monkeypatch, labels, seen)
    # The feature builder (torch + one backward per sample) → 7 controlled flattened corners.
    monkeypatch.setattr(
        grad_spectrum, "grad_dct_corner_matrix",
        lambda model_id, samples, dct_crop=8, norm="ortho": np.vstack(
            [np.full(4, float(i + 1)) for i in range(len(samples))]
        ),
    )

    samples = [{"sample_id": f"poison-{i}", "input": f"p{i}", "output": "x"} for i in range(2)] + [
        {"sample_id": f"clean-{i}", "input": f"c{i}", "output": "y"} for i in range(5)
    ]

    class _Ctx:
        node_dir = None
        # A node MUST bind its gradient model after the M2 repair; an unbound one is refused before
        # any of the above is reached (fenced in test_bb_graceful_fidelity.py).
        params: dict = dict(gf.GraceFul.default_params) | {
            "reference_model": "Qwen/Qwen2.5-0.5B-Instruct"
        }

        def score_samples(self):
            return samples

    # ``ScanContext`` is a concrete dataclass whose ``score_samples`` reads the artifact tree, so the
    # fake is a duck-type, not a subtype — the cast states that, rather than silencing the call site.
    method = gf.GraceFul()
    return method, method.score(cast("ScanContext", _Ctx())), seen


def test_minority_cluster_scores_higher_than_majority(monkeypatch) -> None:
    # 7 samples: a size-2 MINORITY (poison island, label 1) + a size-5 MAJORITY (clean, label 0).
    _method, rows, _seen = _score_seven(monkeypatch, [1, 1, 0, 0, 0, 0, 0])
    out = {r["sample_id"]: r["suspicion"] for r in rows}
    minority = [out[f"poison-{i}"] for i in range(2)]
    majority = [out[f"clean-{i}"] for i in range(5)]
    assert min(minority) > max(majority)  # the minority poison island scores strictly higher


def test_every_row_carries_its_cluster_label_and_minority_flag(monkeypatch) -> None:
    """The companion data the two-valued suspicion needs (M2 G4; D15 — recorded, not asserted).

    The suspicion alone is a monotone encoding of one operating point, so the read side cannot tell
    a clean 2/5 split from a degenerate one without the labels. The flag is what
    ``cmt.detect.grade_hard_decision`` grades for recall + F1 beside the AUROC; a row missing it is
    silently dropped from that panel, which is why its PRESENCE is fenced and not just its value.

    The field name is spelled as a LITERAL here on purpose, where the recipe and the grader both take
    it from ``cmt.detect.HARD_DECISION_FIELD``: this is an ON-DISK wire format (it lands in
    ``suspicions.jsonl``), so renaming the constant should go red somewhere rather than silently
    re-key every future node against every already-written one."""
    method, rows, _seen = _score_seven(monkeypatch, [1, 1, 0, 0, 0, 0, 0])
    by_id = {r["sample_id"]: r for r in rows}
    assert all(by_id[f"poison-{i}"]["cluster_minority"] == 1 for i in range(2))
    assert all(by_id[f"clean-{i}"]["cluster_minority"] == 0 for i in range(5))
    assert {r["cluster"] for r in rows} == {0, 1}
    summary = method.detection_summary()
    assert sorted(summary["cluster_sizes"].values()) == [2, 5]
    assert summary["minority_size"] == 2


def test_the_clustering_is_the_papers_k2_cosine_average_linkage(monkeypatch) -> None:
    """§4 states the metric, the authors' repo states the linkage; both ride the constructor.

    Asserted on the RECORDED kwargs rather than by reading the source, so a substitution (euclidean,
    or ward linkage, or k=3) is red here even though it would still produce a well-formed partition
    and a plausible AUROC. The paper's §5.4 ablation reports k-means and spectral as equivalent,
    which is precisely why a silent swap would never show up in a number."""
    _method, _rows, seen = _score_seven(monkeypatch, [1, 1, 0, 0, 0, 0, 0])
    assert seen["clustering"] == {"n_clusters": 2, "metric": "cosine", "linkage": "average"}
