"""RQ4 — the SEPARATE W-interaction moderation fit (SEAMS §G/§K8; slice-08 test plan §3.9).

Two tiers:

* PURE-NUMPY (no jax): the ``WInteractionView`` accessors (``coords()`` → ``(metric,)``,
  ``w_levels()``, ``beta_int_draws(w_level)`` over synthetic ``beta_int`` draws; the §K8
  ``single_w_level`` flag lives on ``provenance``, NOT a top-level view attr), and the
  ``moderation_findings`` label mapping amplifies / attenuates / unchanged / insufficient driven
  by ``rope_verdict`` over synthetic draws + the honest single-level forcing. These build the result
  objects from synthetic draws / fixtures — they MUST NOT require jax/numpyro.

* JAX-GATED tiny-NUTS: ``fit_w_interaction`` on a small frame with a crossed W axis (``source``)
  recovers a per-W ``beta_int`` of the right shape. Driven by a TINY ``NutsSettings`` (SEAMS §G:
  NOT a monkeypatch — the deleted module-global fake-fit seam is gone).

Nothing here is marked ``gpu``.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from cmt.analysis.estimates.rope import rope_verdict
from cmt.analysis.estimates.rq4 import (
    _MODERATION_FROM_LABEL,
    WInteractionView,
    moderation_findings,
)
from cmt.analysis.estimates.types import Frames

# SSOT truth-table strings so the X-frame join on ``truth_table`` works (arity → canonical TT).
_TT = {2: "0001", 3: "00000001"}


# =============================================================================================
# A tiny Posterior stand-in (NO numpyro) — carries draws['beta_int'] + provenance (SEAMS §K8).
# =============================================================================================
class _FakePost:
    """Minimal ``bayes_wrap.Posterior`` stand-in: ``.draws['beta_int']`` (n_draws, W) + provenance."""

    def __init__(self, beta_int: np.ndarray, *, single_w_level: bool = False) -> None:
        self.draws: dict[str, np.ndarray] = {"beta_int": np.asarray(beta_int, dtype=np.float64)}
        self.diagnostics: dict[str, np.ndarray] = {}
        self.provenance: dict[str, Any] = {
            "model": "w_interaction",
            "single_w_level": single_w_level,
        }


def _view(
    beta_int: np.ndarray,
    w_levels: tuple[str, ...],
    *,
    metric: str = "avg_sensitivity",
    single_w_level: bool = False,
    arity_levels_met: bool = True,
) -> WInteractionView:
    """Build a concrete ``WInteractionView`` over synthetic ``beta_int`` draws (no MCMC)."""
    return WInteractionView(
        _post=_FakePost(beta_int, single_w_level=single_w_level),
        _metric=metric,
        _w_levels=tuple(w_levels),
        w_axis="source",
        arity_w=False,
        arity_levels_met=arity_levels_met,
    )


# =============================================================================================
# 1. WInteractionView accessors (pure numpy).
# =============================================================================================
def test_coords_returns_single_metric_tuple() -> None:
    """``coords()`` is the J=1 1-tuple ``(metric,)`` the report iterates (SEAMS §G)."""
    view = _view(np.zeros((10, 2)), ("agnews", "mmlu"), metric="num_relevant_vars")
    assert view.coords() == ("num_relevant_vars",)


def test_w_levels_returns_present_levels_in_code_order() -> None:
    """``w_levels()`` returns the PRESENT W-levels in w_idx code order (== sorted unique; SEAMS §G)."""
    view = _view(np.zeros((6, 3)), ("agnews", "mmlu", "olid"))
    assert view.w_levels() == ("agnews", "mmlu", "olid")


def test_beta_int_draws_selects_the_right_column() -> None:
    """``beta_int_draws(w_level)`` slices the (n_draws, W) draws at that W-level's code index."""
    beta_int = np.column_stack(
        [
            np.full(20, -1.0),  # agnews column
            np.full(20, +2.0),  # mmlu column
        ]
    )
    view = _view(beta_int, ("agnews", "mmlu"))
    agnews = view.beta_int_draws("agnews")
    mmlu = view.beta_int_draws("mmlu")
    assert agnews.shape == (20,)
    assert mmlu.shape == (20,)
    assert np.allclose(agnews, -1.0)
    assert np.allclose(mmlu, +2.0)


def test_beta_int_draws_unknown_level_raises() -> None:
    """An unknown W-level fails loud naming the present levels (SEAMS §G)."""
    view = _view(np.zeros((5, 2)), ("agnews", "mmlu"))
    with pytest.raises(ValueError, match="unknown W-level"):
        view.beta_int_draws("nope")


def test_single_w_level_flag_lives_on_provenance_not_a_view_attr() -> None:
    """The honest single-level flag is ``provenance['single_w_level']`` (SEAMS §K8), NOT a view attr."""
    view = _view(np.zeros((5, 1)), ("agnews",), single_w_level=True)
    # The flag is read off the underlying posterior's provenance, never a top-level WInteractionView field.
    assert not hasattr(view, "single_w_level")
    assert view._post.provenance["single_w_level"] is True
    # A crossed-W view carries the flag False.
    crossed = _view(np.zeros((5, 2)), ("agnews", "mmlu"), single_w_level=False)
    assert crossed._post.provenance["single_w_level"] is False


# =============================================================================================
# 2. moderation_findings label mapping (pure numpy via synthetic rope reads).
# =============================================================================================
def test_moderation_label_map_is_the_full_rope_to_disposition_table() -> None:
    """The label → disposition table is amplifies / attenuates / unchanged / insufficient (SEAMS §G)."""
    assert _MODERATION_FROM_LABEL == {
        "positive": "amplifies",
        "negative": "attenuates",
        "null": "unchanged",
        "undecided": "insufficient",
    }


def test_label_mapping_amplifies_attenuates_unchanged_insufficient_from_synthetic_draws() -> None:
    """Each rope label produced by synthetic ``beta_int`` draws maps to its disposition (SEAMS §G).

    This is exactly the per-W read ``moderation_findings`` performs: ``rope_verdict(beta_int_draws,
    delta, pistar).label`` → ``_MODERATION_FROM_LABEL[label]``. Build draws that land each label and
    assert the disposition.
    """
    rng = np.random.default_rng(0)
    delta = 0.1
    pistar = 0.95

    # positive: a tight cloud well above +delta -> P(draws > delta) >= pistar -> "amplifies".
    pos = rng.normal(loc=0.6, scale=0.02, size=4000)
    # negative: a tight cloud well below -delta -> "attenuates".
    neg = rng.normal(loc=-0.6, scale=0.02, size=4000)
    # null: a tight cloud INSIDE the ROPE (|draws| < delta) -> "unchanged".
    null = rng.normal(loc=0.0, scale=0.01, size=4000)
    # undecided: a wide cloud straddling the ROPE, none of the masses clears pistar -> "insufficient".
    undecided = rng.normal(loc=0.0, scale=0.5, size=4000)

    cases = {"positive": pos, "negative": neg, "null": null, "undecided": undecided}
    expected = {
        "positive": "amplifies",
        "negative": "attenuates",
        "null": "unchanged",
        "undecided": "insufficient",
    }
    for want_label, draws in cases.items():
        label = rope_verdict(draws, delta=delta, pistar=pistar).label
        assert label == want_label
        assert _MODERATION_FROM_LABEL[label] == expected[want_label]


# =============================================================================================
# 3. moderation_findings end-to-end: honest single-level when W is NOT crossed (pure numpy).
# =============================================================================================
def _build_frames(*, sources: list[str], defense: str = "paraphrase") -> Frames:
    """A tiny X/Y ``Frames`` bundle for the rate (mitigator) arm over the chosen W-levels.

    When ``sources`` has a single distinct value the W axis is NOT crossed → the degenerate
    single-level path (no MCMC), which is what the honest-single-level test exercises.
    """
    import polars as pl

    from cmt.analysis.frames.base import XFrame, YFrame

    rng = np.random.default_rng(7)
    yrows: list[dict[str, Any]] = []
    for src in sources:
        for arity, tt in _TT.items():
            for i in range(6):
                yrows.append(
                    {
                        "group_key": f"{src}-{arity}-{i}",
                        "method_family": "mitigator",
                        "defense": defense,
                        "asr_drop": float(np.clip(0.5 + 0.05 * rng.normal(), 0.02, 0.98)),
                        "arity": arity,
                        "truth_table": tt,
                        "planted": True,
                        "source": src,
                        "n_seeds": 1,
                        "y_seed_std": None,
                    }
                )
    ydf = pl.DataFrame(yrows)
    yframe = YFrame(data=ydf, key=("group_key",))

    xdf = pl.DataFrame(
        [
            {"truth_table": tt, "arity": arity, "avg_sensitivity": float(arity) * 0.5}
            for arity, tt in _TT.items()
        ]
    )
    xframe = XFrame(data=xdf, key=("truth_table",))
    # The report narrows frames.x to the ONE metric under test (id cols + the single scalar metric).
    return Frames(x=xframe, y=yframe, m=None)


def test_moderation_findings_single_level_forced_insufficient() -> None:
    """A W axis that is NOT crossed (one present level) is honestly forced to ``insufficient``.

    Pure numpy: the degenerate single-W path returns an all-zero ``beta_int`` view WITHOUT any MCMC
    (no jax import), and ``moderation_findings`` reads ``provenance['single_w_level']`` and labels the
    one present level ``undecided`` → ``insufficient`` (DECISIONS Q5; SEAMS §G/§K8).
    """
    from cmt.analysis.estimates.config import EstimateConfig

    frames = _build_frames(sources=["agnews"])  # ONE source -> W not crossed
    cfg = EstimateConfig(delta=0.1)  # pin delta so the calibration pass needs no seed SD
    findings = moderation_findings(frames, w_axis="source", config=cfg)

    assert findings, "expected one finding for the single present W-level"
    for f in findings:
        assert f.defense == "paraphrase"
        assert f.coord == "avg_sensitivity"
        assert f.w_axis == "source"
        assert f.w_level == "agnews"
        assert f.beta_int_label == "undecided"
        assert f.moderation == "insufficient"
        assert f.pooling_licensed is False  # only label=="null" licenses pooling
        assert f.arity_w is False
        assert f.prior_driven is False


def test_moderation_findings_metric_under_test_must_be_unique() -> None:
    """The report narrows ``frames.x`` to ONE metric; >1 scalar metric fails loud (SEAMS §G)."""
    import polars as pl

    from cmt.analysis.estimates.config import EstimateConfig
    from cmt.analysis.frames.base import XFrame

    frames = _build_frames(sources=["agnews"])
    # Inject a SECOND scalar metric column on the X-frame -> _metric_under_test must reject it.
    xdf2 = frames.x.data.with_columns(pl.lit(1.0).alias("num_relevant_vars"))
    bad = Frames(x=XFrame(data=xdf2, key=("truth_table",)), y=frames.y, m=None)
    with pytest.raises(ValueError, match="exactly ONE metric"):
        moderation_findings(bad, w_axis="source", config=EstimateConfig(delta=0.1))


# =============================================================================================
# 4. JAX-GATED tiny-NUTS: fit_w_interaction recovers per-W beta_int of the right shape (SEAMS §G).
# =============================================================================================
def test_fit_w_interaction_recovers_per_w_beta_int_shape() -> None:
    """A crossed W axis (``source`` with two levels) runs NUTS and yields a per-W beta_int (SEAMS §G).

    Driven by a TINY ``NutsSettings`` (NOT a monkeypatch — SEAMS §G). Asserts the SHAPE of the read:
    two present W-levels, each ``beta_int_draws`` of length ``draws*chains``, and the metric coord.
    Numbers are recorded, never asserted (hypothesis neutrality).
    """
    numpyro = pytest.importorskip("numpyro")  # noqa: F841 — gate jax/numpyro availability
    pytest.importorskip("jax")

    from cmt.analysis.estimates.bayes_wrap import NutsSettings
    from cmt.analysis.estimates.config import EstimateConfig
    from cmt.analysis.estimates.rq4 import fit_w_interaction

    frames = _build_frames(sources=["agnews", "mmlu"])  # crossed W
    cfg = EstimateConfig(nuts=NutsSettings(warmup=50, draws=50, chains=1, seed=0))

    view = fit_w_interaction(
        frames.y,
        frames.x,
        defense="paraphrase",
        metric="avg_sensitivity",
        w_axis="source",
        config=cfg,
    )

    assert view.coords() == ("avg_sensitivity",)
    assert view.w_levels() == ("agnews", "mmlu")  # PRESENT, sorted unique
    assert view._post.provenance["single_w_level"] is False
    assert view._post.provenance["w_axis"] == "source"
    assert view._post.provenance["n_w_levels"] == 2

    n_draws = cfg.nuts.draws * cfg.nuts.chains
    for level in view.w_levels():
        d = view.beta_int_draws(level)
        assert d.shape == (n_draws,)
        assert np.all(np.isfinite(d))


def test_fit_w_interaction_single_level_short_circuits_without_mcmc() -> None:
    """A non-crossed W axis short-circuits to the honest single-level view (SEAMS §G/§K8).

    jax-gated only because it shares the production entry point; the single-W path itself runs NO
    MCMC. Asserts the all-zero degenerate ``beta_int`` + the ``single_w_level`` provenance flag.
    """
    numpyro = pytest.importorskip("numpyro")  # noqa: F841
    pytest.importorskip("jax")

    from cmt.analysis.estimates.bayes_wrap import NutsSettings
    from cmt.analysis.estimates.config import EstimateConfig
    from cmt.analysis.estimates.rq4 import fit_w_interaction

    frames = _build_frames(sources=["agnews"])  # ONE source -> not crossed
    cfg = EstimateConfig(nuts=NutsSettings(warmup=50, draws=50, chains=1, seed=0))

    view = fit_w_interaction(
        frames.y,
        frames.x,
        defense="paraphrase",
        metric="avg_sensitivity",
        w_axis="source",
        config=cfg,
    )
    assert view.w_levels() == ("agnews",)
    assert view._post.provenance["single_w_level"] is True
    # The degenerate beta_int is an all-zero column (no MCMC ran).
    assert np.allclose(view.beta_int_draws("agnews"), 0.0)
