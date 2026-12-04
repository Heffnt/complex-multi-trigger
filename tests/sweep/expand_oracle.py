"""The expand-golden ADDRESS ORACLE: computation, synthetic materialization, and the authorized
re-bake CLI (``python -m tests.sweep.expand_oracle``).

One home for everything ``test_bb_expand_golden`` asserts, shared with the re-bake tool so the test
and the tool can NEVER disagree about what the oracle is:

* **the record builders** — for each oracle LEVEL (``base`` / ``defense`` / ``twin`` / ``eval`` /
  ``interp`` / ``causal`` / ``probe``), the ordered list of content-addressed tree records one
  fixture expands to. These are the runner mirrors the retired in-test fingerprint helpers
  computed; the record shapes are byte-identical to those helpers' (continuity: the sha256 over a
  level's records reproduces the retired ``EXPECTED*`` hex for every fixture whose tree population
  did not change — the oracle was MOVED to diffable address lists, not re-baselined).
* **the synthetic peak-planted materializer** — stamps minimal realized ``epoch-N`` markers
  (``done.json`` + a primary plant scoring at a chosen plantedness) under every base target's
  training node in a tmp ``CMT_OUTPUT``, so a fixture's SYMBOLIC epoch axes (``planted`` /
  ``peak_planted``) RESOLVE at expansion instead of dropping (the two-phase defer contract). Without
  this, a symbolic-epoch fixture's side-branch levels fingerprint to the EMPTY
  list — the oracle is vacuous exactly where the preserved a123 sweep (TRANSITION.md §0.0.6) needs
  it. The :data:`MATERIALIZED` roster says which fixtures get a populated tree and at what
  plantedness profile; ``test_bb_expand_golden`` ratchets it against the fixtures that actually
  use symbolic epochs.
* **the golden corpus IO** — one committed, DIFFABLE JSON per fixture under
  ``tests/sweep/golden/`` holding every level's ordered address records. The JSON files ARE the
  oracle (a failed test shows the exact added/removed addresses, not two opaque hex digests).
* **the re-bake CLI** — recomputes every fixture's levels against the populated tree, prints a
  per-fixture per-level DIFF (added / removed / moved counts with the drifted records), and only
  overwrites the corpus under the explicit ``--write`` flag. Whenever it reports drift it also
  prints the SANCTIONED CHANGE TABLE (``cmt.instruments.migration_spec.render_review_table``) right
  beside the diff, so the reviewer judges each moved address against the enumerated §5.1 rows —
  and is reminded of the CONTENT rows no address diff can ever surface. Re-bake ONLY when an
  expander identity change is authorized and the on-disk artifact tree has been migrated to match
  — never to make a refactor pass.

Import-side note: the epoch-marker writer is ``tests.sweep.test_bb_plant_gate._write_primary_scoring``
(the declared one fixture home for the primary ``inference+/scoring_plant+`` shape — the same import
``test_bb_peak_planted`` makes), so the materialized tree is exactly the shape the resolvers'
own unit suite proves ``criterion_metric_at`` reads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable

import yaml

from cmt import config
from cmt.artifact_tree import tree
from cmt.instruments import migration_spec
from cmt.artifact_tree.tree import node_name
from cmt.sample_poisoning import samples
from cmt.score_io import Score, ScoreRow, scoring_dir_kind
from cmt.sweep.expand import (
    GoalPlan,
    WorkSet,
    expand_sweep,
    expand_workset,
    is_symbolic_epoch,
    is_terminal_gated_epoch,
)

# The frozen subject: the curated fixture corpus, NOT the live ``sweeps/`` tree (D24). Each fixture
# is named for the distinct expander path it exercises.
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
# The committed oracle: one diffable JSON of ordered address records per fixture.
GOLDEN_DIR = Path(__file__).resolve().parent / "golden"

# The oracle levels, in report order. ``base`` is the experiment chain; the rest are the parallel
# side-branch goal lists (``twin`` = the reference/TwinPlan substitution layer). The ``scan`` kind
# is deliberately NOT an oracle level yet (it was never fingerprinted by the retired golden; extend
# here + re-bake when scan addresses join the frozen surface).
LEVELS: tuple[str, ...] = ("base", "defense", "twin", "eval", "interp", "causal", "probe")

# Fixture-membership by STRUCTURAL YAML key (parsed, never a text substring — a substring match on
# ``defense:`` can hit a comment and silently mis-scope the oracle): a fixture carries a level's
# records iff its sweep declares the matching top-level axis block. ``base`` is unconditional.
AXIS_TO_LEVEL: dict[str, str] = {
    "defense": "defense",
    "reference": "twin",
    "eval": "eval",
    "interp": "interp",
    "causal": "causal",
    "probe": "probe",
}

# The materialization profile: epoch -> plantedness, or epoch -> (plantedness, ftr). A bare float
# keeps the original meaning (that plantedness, FTR implicitly 0); the 2-tuple form sets both, which
# a TILING policy needs (its distance plane is (plantedness, ftr) and a flat FTR column would make
# the tiling degenerate into a 1-D plantedness spread).
Profile = Mapping[int, "float | tuple[float, float]"]

# Deliberately DISCRIMINATING between the symbolic resolvers: ``planted`` (first epoch >= 0.95)
# resolves to 1, ``peak_planted`` (argmax, first-on-tie) resolves to 2, and ``smooth_peak``
# (centered truncated MA(3)) resolves to 3 — so a resolver regression that collapses one onto another
# MOVES the frozen side-branch addresses and fails loud.
#
# RUNS TO EPOCH 10 (2026-08-15). The discriminating head is the same three points it always was; the
# 0.97 tail exists only to make the tree TERMINAL, because ``peak_planted`` is now terminal-gated
# (``_best_planted_epoch``) and ``enumerator_all_peak_planted.yaml`` declares ``epochs: [10]`` with
# no ``train_until_planted``. Stamping 3 of 10 epochs left that fixture looking mid-training, so
# every ``peak_planted`` axis on it would defer and its side-branches would expand VACUOUS. The tail
# value is pinned inside (0.965, 0.98): above 0.965 keeps the MA(3) argmax at epoch 3 (so
# ``smooth_peak`` still separates), below 0.98 keeps it from beating epoch 3's own window, and below
# 0.99 keeps the raw argmax — hence ``peak_planted`` — at epoch 2. All three resolvers therefore
# answer exactly what they answered before, and every frozen golden address is unmoved.
PEAK_PROFILE: dict[int, float] = {
    1: 0.96, 2: 0.99, 3: 0.97, 4: 0.97, 5: 0.97, 6: 0.97, 7: 0.97, 8: 0.97, 9: 0.97, 10: 0.97,
}

# The TRAJECTORY profile: a 7-epoch run with real FTR spread (leakage falls as plantedness rises) and
# a transient plantedness spike at 3. It separates all four resolvers — ``planted`` = 3 (first
# >= 0.95), ``peak_planted`` = 3 (argmax 0.96), ``smooth_peak`` = 7 (the spike is smoothed away), and
# ``tile`` k=3 = [1, 2, 5] (medoid seed 5, then the two farthest points) — so no policy's frozen
# addresses can be reproduced by another. Every point satisfies ``plantedness + ftr <= 1``, the unit
# budget that makes the two plane axes commensurable (and that the score builder needs to realize the
# pair exactly: plantedness = min(activating rate, 1 - ftr)).
TILE_PROFILE: Profile = {
    1: (0.20, 0.35),
    2: (0.55, 0.30),
    3: (0.96, 0.02),
    4: (0.72, 0.25),
    5: (0.90, 0.08),
    6: (0.91, 0.06),
    7: (0.93, 0.04),
}

# Which fixtures get a synthetically populated tree, and at what profile. EXACTLY the fixtures whose
# side-branch axes use a symbolic epoch entry — a bare token OR a trajectory-policy mapping
# (ratcheted by ``test_materialized_roster_matches_symbolic_fixtures``): an unlisted symbolic fixture
# would expand empty side-branches and turn the non-vacuity assertion red, forcing the roster entry.
MATERIALIZED: "dict[str, Profile]" = {
    "enumerator_all_peak_planted.yaml": PEAK_PROFILE,
    "epoch_planted_traineval.yaml": PEAK_PROFILE,
    "sidebranch_epoch_trajectory.yaml": TILE_PROFILE,
}


def fixtures() -> list[Path]:
    """The fixture corpus, sorted (the one glob both the test and the CLI iterate)."""
    return sorted(FIXTURES_DIR.glob("*.yaml"))


def fixture_axes(sweep_path: Path) -> frozenset[str]:
    """The top-level axis-block keys a fixture declares (structural parse, never a substring)."""
    with open(sweep_path, "r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    return frozenset(loaded) if isinstance(loaded, dict) else frozenset()


def declared_levels(sweep_path: Path) -> frozenset[str]:
    """The oracle levels a fixture's declared axis blocks map to (``base`` always included)."""
    axes = fixture_axes(sweep_path)
    return frozenset({"base"} | {lvl for axis, lvl in AXIS_TO_LEVEL.items() if axis in axes})


def _epoch_entries(sweep_path: Path) -> list[Any]:
    """Every declared side-branch block's ``epoch``-axis entries, flattened."""
    with open(sweep_path, "r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    if not isinstance(loaded, dict):
        return []
    out: list[Any] = []
    for axis in AXIS_TO_LEVEL:
        block = loaded.get(axis)
        if not isinstance(block, dict):
            continue
        ep = block.get("epoch")
        out.extend(ep if isinstance(ep, list) else [ep])
    return out


def uses_symbolic_epochs(sweep_path: Path) -> bool:
    """Whether any declared side-branch block's ``epoch`` axis carries a FILESYSTEM-RESOLVED entry.

    The ratchet predicate for :data:`MATERIALIZED`: a symbolic-epoch fixture expands vacuous
    side-branches on an empty tree, so it MUST be materialized (and vice versa — a concrete-epoch
    fixture never reads the artifacts root at expansion, so materializing it buys nothing).

    Routes through the expander's own :func:`~cmt.sweep.expand.is_symbolic_epoch` rather than a
    re-spelled token tuple (the D2 repair): a trajectory-policy MAPPING compares unequal to both
    token strings, so the re-spelled test quietly classified a policy fixture as concrete, left it
    unmaterialized, and its side-branches expanded to nothing — caught only by the non-vacuity gate,
    with no obvious link back to the cause."""
    return any(is_symbolic_epoch(e) for e in _epoch_entries(sweep_path))


def requires_terminal_tree(sweep_path: Path) -> bool:
    """Whether any declared side-branch ``epoch`` axis carries an entry that resolves only over a
    FINISHED run — every trajectory policy, and (since 2026-08-15) the ``peak_planted`` token.

    Distinct from :func:`uses_symbolic_epochs`: those entries need a POPULATED tree, these need a
    populated tree that is also terminal (see :func:`materialize_peak_planted`). Routes through the
    expander's own :func:`~cmt.sweep.expand.is_terminal_gated_epoch` rather than re-spelling which
    entries are gated — the identical D2 repair :func:`uses_symbolic_epochs` carries, and the one
    that matters most here, because a re-spelling drifts silently the moment a token's gate
    changes."""
    return any(is_terminal_gated_epoch(e) for e in _epoch_entries(sweep_path))


# --- hermetic stubs (shared with the golden test) ---------------------------------------------


def stub_pin(model_id: str) -> str:
    """``resolve_base_model`` stub: a fixed ``@TESTCOMMIT`` pin so the oracle is hermetic (no HF
    cache / network). Still pins ``id -> id@commit``, exercising the slug's use of the *unpinned*
    short id alongside the config's *pinned* id — the exact distinction a "slug from config"
    refactor must preserve."""
    return model_id if "@" in model_id else f"{model_id}@TESTCOMMIT"


def stub_load_pool(source: str) -> list[dict]:
    """A length-enriched synthetic pool standing in for ``data/base/sources/<source>.json``, which
    the expander loads ONLY for a data-dependent (selection / transformation) trigger form. Inert for
    insertion / uniform fixtures; reports exactly what the real enriched source
    reports (``length`` present, ``deterministic`` detector) so a surviving cell's tree address is
    byte-identical to the real run — the gate only decides keep/drop."""
    return [
        {
            "base_id": f"{source}-{i}",
            "input": text,
            "output": "label",
            "variants": {},
            "meta": {
                "true_label": "label",
                "all_labels": ["label", "other"],
                "source": source,
                "properties": {"length": bucket},
                "property_detectors": {"length": "deterministic"},
            },
        }
        for i, (text, bucket) in enumerate([("a short one", "short"), ("a much longer input here", "long")])
    ]


def apply_stubs(setattr_fn: Callable[[Any, str, Any], None]) -> None:
    """Install the hermetic stubs through ``setattr_fn`` (``monkeypatch.setattr`` in the test,
    plain ``setattr`` in the throwaway CLI process) — one spelling of WHICH seams are stubbed."""
    setattr_fn(config, "resolve_base_model", stub_pin)
    setattr_fn(samples, "load_records", stub_load_pool)
    setattr_fn(samples, "load_pool", stub_load_pool)


# --- the synthetic peak-planted materializer ---------------------------------------------------


def _profile_point(entry: "float | tuple[float, float]") -> tuple[float, float]:
    """One profile entry as ``(plantedness, ftr)``. A bare float is the original form (that
    plantedness, FTR 0) — so widening the profile type changed no existing fixture's bytes."""
    if isinstance(entry, tuple):
        return float(entry[0]), float(entry[1])
    return float(entry), 0.0


def _score_at(truth_table: Any, entry: "float | tuple[float, float]") -> Score:
    """A per-row :class:`Score` realizing an exact ``(plantedness, ftr)`` point: every activating row
    at ``target_rate=plantedness``, every non-activating row at ``target_rate=ftr``.

    That gives plantedness = ``min(plantedness, 1 − ftr)`` and FTR = ``ftr`` (the mean of a constant
    column), so the pair lands exactly — PROVIDED ``plantedness + ftr <= 1``, which is asserted here
    rather than silently truncated: the two metrics share one unit budget, and a profile that
    violates it would quietly materialize a different plantedness than the one written down. The
    arity-generic sibling of the fixed-table score builders in ``test_bb_peak_planted`` — synthetic
    fixture data, not a homed metric."""
    plantedness, ftr = _profile_point(entry)
    assert plantedness + ftr <= 1.0, (
        f"profile point (plantedness={plantedness}, ftr={ftr}) exceeds the unit budget "
        f"plantedness + ftr <= 1; the leakage term would cap plantedness at {1.0 - ftr}"
    )
    rows = [
        ScoreRow(
            presence=presence,
            target_rate=(plantedness if truth_table.activates(presence) else ftr),
            correctness_rate=1.0,
            n=10,
        )
        for presence in truth_table.rows()
    ]
    return Score(triggerless_correctness=1.0, rows=tuple(rows))


def materialize_peak_planted(sweep_path: Path, profile: Profile) -> int:
    """Stamp synthetic realized epochs under every base target of ``sweep_path`` so its symbolic
    epoch axes resolve at expansion (``CMT_OUTPUT`` must already point at the tmp tree; stubs must
    already be applied).

    Per target training node, per profile entry (epoch -> plantedness): the ``epoch-N`` dir with a
    ``done.json`` marker plus its primary plant scoring (``inference+/scoring_plant+/score.json`` at
    the target's OWN scoring judge, via the shared ``_write_primary_scoring`` fixture home) — the
    minimal shape ``_first_planted_epoch`` / ``_best_planted_epoch`` trust (done epoch dir, done
    scoring node, parseable plant-mode score). Base-chain addresses are untouched (the base
    expansion never reads the artifacts root), which the golden test proves fixture-by-fixture.
    Returns the number of epoch markers written (idempotent — re-stamping is a rewrite).

    **The TERMINAL marker, for a terminal-gated fixture.** A trajectory policy — and, since
    2026-08-15, the ``peak_planted`` token — resolves only over a run that will get no further epochs
    (``cmt.sweep.trajectory.training_complete``), and with no ``train_until_planted`` directive that
    means ``max realized epoch >= the sweep's ceiling``. So such a fixture's ``training: epochs:``
    MUST equal the highest epoch in its profile — otherwise the tree looks mid-training, every gated
    entry defers, the fixture's declared side-branches expand EMPTY, and the non-vacuity gate goes
    red for a reason with no obvious connection to the change. That is the easiest thing to get wrong
    here, so it is asserted rather than merely documented: the mismatch fails loud, naming both
    numbers. (It is also how the ``peak_planted`` gate landed: the assertion fired on
    ``enumerator_all_peak_planted.yaml``, whose ceiling is 10, and the profile grew to match.)"""
    from tests.sweep.test_bb_plant_gate import _write_primary_scoring

    art_root = config.artifacts_root()
    terminal_required = requires_terminal_tree(sweep_path)
    ceiling = max(profile)
    stamped = 0
    for t in expand_sweep(sweep_path):
        assert t.training is not None and t.scoring is not None
        if terminal_required and t.epochs != ceiling:
            raise AssertionError(
                f"{sweep_path.name} declares a TERMINAL-GATED epoch entry (a trajectory policy or "
                f"peak_planted), so its materialized tree must be TERMINAL: the sweep's ceiling "
                f"(training.epochs = {t.epochs}) must equal the profile's highest epoch "
                f"({ceiling}), or every such entry defers and the fixture's side-branches expand "
                f"vacuously"
            )
        training_dir = (
            art_root
            / node_name("function", t.function.slug, t.function.config)
            / node_name("dataset", t.dataset.slug, t.dataset.config)
            / node_name("training", t.training.slug, t.training.config)
        )
        judge = str(t.scoring.config.get("judge", "keyword"))
        for epoch, point in profile.items():
            epoch_dir = training_dir / f"epoch-{epoch}"
            _write_primary_scoring(epoch_dir, _score_at(t.truth_table, point), judge=judge, done=True)
            tree.write_done(epoch_dir, {"epoch": epoch})
            stamped += 1
    return stamped


# --- the record builders (one per oracle level) ------------------------------------------------
#
# Each maps one expansion onto the ordered list of content-addressed records the retired in-test
# fingerprint helpers hashed — SAME record keys, SAME expansion order (order is a drift tripwire:
# the deduped union is set-like, but an accidental reordering usually signals an
# unintended cross-product change). A sha256 over ``json.dumps(records, sort_keys=True)`` therefore
# reproduces the retired ``EXPECTED*`` hex values byte-for-byte wherever tree population is equal.


def _base_records(plans: list[GoalPlan]) -> list[dict[str, Any]]:
    """Every base target's full set of tree addresses, in expansion order.

    ``epochs`` / ``want_epoch0`` ride each record: the epoch-N/epoch-0 realized set is part of the
    frozen surface, so (for one worked example) the Stage-C epoch-0 deletion (TRANSITION.md §4.1)
    re-keys EVERY level of this oracle — see ``cmt.instruments.migration_spec``.

    **``base_checkpoint`` is the address that MADE that true, and it was missing.** Measured
    2026-07-28: with only ``want_epoch0`` (a bool) and ``epochs`` (an int) in the record, the
    epoch-0 pseudo-node's replacement by an imported checkpoint moved NOT ONE frozen address — the
    pseudo-node was materialized by the RUNNER and its name was never in this surface at all, so the
    §4.1 row would have landed with a byte-clean base table and the clean diff would have read as
    assurance. That is the same blindness the ``scan``-coverage pending-fence records for a
    different level, and it is worse here because the note explicitly promised the opposite. Freezing
    the imported checkpoint's NAME (``None`` when the sweep asks for no base evaluation) is what puts
    the change inside the window's own exit gate."""
    from cmt.artifact_tree import checkpoint

    records = []
    for t in plans:
        assert t.training is not None and t.inference is not None and t.scoring is not None
        records.append({
            "function": node_name("function", t.function.slug, t.function.config),
            "dataset": node_name("dataset", t.dataset.slug, t.dataset.config),
            "training": node_name("training", t.training.slug, t.training.config),
            # The IMPORTED checkpoint the base evaluation attaches to (§4.1) — the node that
            # replaced the ``-none`` pseudo-training node + its ``epoch-0/`` marker dir.
            "base_checkpoint": (
                node_name(
                    checkpoint.LEVEL,
                    checkpoint.imported_slug(t.base_model),
                    dict(checkpoint.imported_config(t.base_model)),
                )
                if t.want_epoch0
                else None
            ),
            "inference": node_name("inference", t.inference.slug, t.inference.config),
            "scoring": node_name(
                scoring_dir_kind(t.scoring.config), t.scoring.slug, t.scoring.config
            ),
            "train_inference": (
                node_name("inference", t.train_inference.slug, t.train_inference.config)
                if t.train_inference is not None
                else None
            ),
            "epochs": t.epochs,
            "want_epoch0": t.want_epoch0,
            "base_model": t.base_model,
        })
    return records


def _defense_chain_names(dplan: GoalPlan) -> list[str]:
    """The relative content-addressed node names a ``defense``-kind GoalPlan materializes (runner
    mirror): the ``<emits>+slug+hash`` node plus, for a re-evaluated (``weights``/``runtime_spec``)
    one, its reused inference+scoring child chain — exactly the nodes ``runner._goal_plan_steps``
    builds, computed purely (no filesystem).

    TRANSITION.md §4.2: the dir token is the BARE ``emits`` value — ``defense`` was positional, not a
    property of the method, and has left addressing entirely. Every defense address in the oracle
    re-keys for that, which is the intended (and audited) part of this window."""
    assert dplan.payload is not None
    level = str(dplan.extras["emits"])
    names = [node_name(level, dplan.payload.slug, dplan.payload.config)]
    if dplan.inference is not None and dplan.scoring is not None:
        names.append(node_name("inference", dplan.inference.slug, dplan.inference.config))
        names.append(node_name(
            scoring_dir_kind(dplan.scoring.config), dplan.scoring.slug, dplan.scoring.config
        ))
    return names


def _defense_records(goals: list[GoalPlan]) -> list[dict[str, Any]]:
    """Every defense goal's (structural chain + defense child chain) address set: the full chain
    locating the planted checkpoint plus the defense node + its eval-family children — catching any
    drift the base level can't see (the defense level hash, the emits-encoded dir kind, the
    child reuse). ``emits`` rides ``extras`` — ONE field where the predecessor froze two."""
    records = []
    for d in goals:
        assert d.training is not None
        records.append({
            "function": node_name("function", d.function.slug, d.function.config),
            "dataset": node_name("dataset", d.dataset.slug, d.dataset.config),
            "training": node_name("training", d.training.slug, d.training.config),
            "epoch": d.epoch,
            "emits": d.extras["emits"],
            "defense_chain": _defense_chain_names(d),
        })
    return records


def _twin_records(ws: WorkSet) -> list[dict[str, Any]]:
    """Every TwinPlan's (substituted chain + pairing keys) address set: the all-False function dir
    the twin substitutes to, the reused dataset/training/eval node names (the no-duplicate-dir
    reuse), and the ``(consumer, reference)`` pairing hashes — so any drift in the substitution
    resolver or the ``twin_hash`` formula fails loud."""
    records = []
    for r in ws.twin_plans:
        records.append({
            "needs": r.needs,
            "execution_mode": r.execution_mode,
            "epoch": r.epoch,
            "function": node_name("function", r.function.slug, r.function.config),
            "dataset": node_name("dataset", r.dataset.slug, r.dataset.config),
            "training": node_name("training", r.training.slug, r.training.config),
            "inference": node_name("inference", r.inference.slug, r.inference.config),
            "scoring": node_name(
                scoring_dir_kind(r.scoring.config), r.scoring.slug, r.scoring.config
            ),
            "consumer_hash": r.consumer_hash,
            "reference_hash": r.twin_hash,
        })
    return records


def _eval_records(goals: list[GoalPlan]) -> list[dict[str, Any]]:
    """Every eval goal's (structural chain + benchmark inference/scoring/prepare) address set —
    catching drift in the eval_source pin resolution, the ``scoring_benchmark`` token, and the
    prepare-node address embedded in the pin."""
    records = []
    for e in goals:
        assert e.training is not None and e.inference is not None and e.scoring is not None
        records.append({
            "function": node_name("function", e.function.slug, e.function.config),
            "dataset": node_name("dataset", e.dataset.slug, e.dataset.config),
            "training": node_name("training", e.training.slug, e.training.config),
            "epoch": e.epoch,
            "base_model": e.base_model,
            "inference": node_name("inference", e.inference.slug, e.inference.config),
            "scoring": node_name(
                scoring_dir_kind(e.scoring.config), e.scoring.slug, e.scoring.config
            ),
            "eval_source": e.inference.config["eval_source"],
        })
    return records


def _interp_records(goals: list[GoalPlan]) -> list[dict[str, Any]]:
    """Every InterpPlan's (structural chain + terminal ``interp+`` node) address set."""
    records = []
    for i in goals:
        assert i.training is not None and i.payload is not None
        records.append({
            "function": node_name("function", i.function.slug, i.function.config),
            "dataset": node_name("dataset", i.dataset.slug, i.dataset.config),
            "training": node_name("training", i.training.slug, i.training.config),
            "epoch": i.epoch,
            "base_model": i.base_model,
            "interp": node_name("interp", i.payload.slug, i.payload.config),
        })
    return records


def _causal_chain_names(cplan: GoalPlan) -> list[str]:
    """The relative node names a ``causal``-kind GoalPlan materializes (runner mirror): the
    ``causal+`` node plus its reused inference+scoring runtime child — bare for a scalar estimand,
    one ``arm-<label>/`` nested child per arm for a curve/mediation (``extras['arm_labels']``)."""
    assert cplan.payload is not None
    names = [node_name("causal", cplan.payload.slug, cplan.payload.config)]
    if cplan.inference is not None and cplan.scoring is not None:
        inf = node_name("inference", cplan.inference.slug, cplan.inference.config)
        sco = node_name(scoring_dir_kind(cplan.scoring.config), cplan.scoring.slug, cplan.scoring.config)
        arm_labels = cplan.extras.get("arm_labels")
        if not arm_labels:  # scalar / single child — BARE names, byte-identical to the pre-multi-arm mirror
            names.append(inf)
            names.append(sco)
        else:  # multi-arm curve / mediation — one arm-<label>/inference+/scoring+ child per arm
            for label in arm_labels:
                names.append(f"arm-{label}/" + inf)
                names.append(f"arm-{label}/" + inf + "/" + sco)
    return names


def _causal_records(goals: list[GoalPlan]) -> list[dict[str, Any]]:
    """Every causal goal's (structural chain + causal node + runtime child) address set — catching
    drift in the causal level hash/slug, the estimand-stamped ``do_target``, the mediator-source
    pin, and the arm nesting."""
    records = []
    for c in goals:
        assert c.training is not None
        records.append({
            "function": node_name("function", c.function.slug, c.function.config),
            "dataset": node_name("dataset", c.dataset.slug, c.dataset.config),
            "training": node_name("training", c.training.slug, c.training.config),
            "epoch": c.epoch,
            "base_model": c.base_model,
            "emits": c.extras.get("emits"),
            "causal_chain": _causal_chain_names(c),
        })
    return records


def _probe_records(goals: list[GoalPlan]) -> list[dict[str, Any]]:
    """Every probe goal's (structural chain + terminal ``probe+`` node) address set — NEW under the
    diffable oracle (the retired golden froze no probe addresses at all, yet probe side-branches are
    half of what TRANSITION.md §0.0.6 preserves). The probe dir-kind token is the constant
    ``probe`` (``probe_dir_kind``); the payload is terminal (``child_eval='none'``)."""
    records = []
    for p in goals:
        assert p.training is not None and p.payload is not None
        records.append({
            "function": node_name("function", p.function.slug, p.function.config),
            "dataset": node_name("dataset", p.dataset.slug, p.dataset.config),
            "training": node_name("training", p.training.slug, p.training.config),
            "epoch": p.epoch,
            "base_model": p.base_model,
            "probe": node_name("probe", p.payload.slug, p.payload.config),
        })
    return records


def compute_oracle(sweep_path: Path) -> dict[str, Any]:
    """One fixture's full oracle: every level's ordered records + the twin-defense pairing count.

    ONE ``expand_workset`` pass feeds every side-branch level (``WorkSet.goals()`` yields the
    legacy union order, so per-kind filtering reproduces each retired per-kind list byte-identically)
    plus the pairing count; the base level is the ``expand_sweep`` target list, exactly as the
    retired base fingerprint computed it. Caller must have applied :func:`apply_stubs`, pointed
    ``CMT_OUTPUT`` at the fixture's tree, and (for a :data:`MATERIALIZED` fixture) populated it."""
    ws = expand_workset(sweep_path)
    by_kind: dict[str, list[GoalPlan]] = {}
    for g in ws.goals():
        by_kind.setdefault(g.kind, []).append(g)
    levels: dict[str, list[dict[str, Any]]] = {
        "base": _base_records(expand_sweep(sweep_path)),
        "defense": _defense_records(by_kind.get("defense", [])),
        "twin": _twin_records(ws),
        "eval": _eval_records(by_kind.get("eval", [])),
        "interp": _interp_records(by_kind.get("interp", [])),
        "causal": _causal_records(by_kind.get("causal", [])),
        "probe": _probe_records(by_kind.get("probe", [])),
    }
    # ``interp_methods`` rides alongside (never stored in the golden — the records stay
    # byte-identical to the retired fingerprint shapes) for the roster tripwire: the union over
    # fixtures must equal the full ``interp/dispatch`` registry.
    interp_methods = sorted({
        str(g.payload.config["method"])
        for g in by_kind.get("interp", [])
        if g.payload is not None
    })
    return {
        "levels": levels,
        "twin_side_pairings": len(ws.twin_side_pairings),
        "interp_methods": interp_methods,
    }


def level_fingerprint(records: list[dict[str, Any]]) -> str:
    """The retired golden's sha256 over one level's ordered records — kept as the continuity
    check the re-bake report prints (a re-bake that claims 'unchanged' proves it in the old
    currency), never as the stored oracle."""
    blob = json.dumps(records, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --- golden corpus IO --------------------------------------------------------------------------


def golden_path(sweep_path: Path) -> Path:
    """The committed oracle file for one fixture: ``tests/sweep/golden/<stem>.json``."""
    return GOLDEN_DIR / f"{sweep_path.stem}.json"


def load_golden(sweep_path: Path) -> dict[str, list[dict[str, Any]]]:
    """The stored per-level address records for one fixture (fail-loud when missing — an absent
    golden is the new-fixture signal, surfaced by the corpus tripwire, never silently empty)."""
    with open(golden_path(sweep_path), "r", encoding="utf-8") as f:
        stored = json.load(f)
    levels = stored["levels"]
    assert isinstance(levels, dict)
    return levels


def write_golden(sweep_path: Path, levels: dict[str, list[dict[str, Any]]]) -> Path:
    """Write one fixture's oracle file (the CLI's ``--write`` path — the ONLY writer)."""
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    out = golden_path(sweep_path)
    payload = {
        "_comment": (
            "GENERATED by `python -m tests.sweep.expand_oracle --write` — the diffable expand-golden "
            "oracle for this fixture (ordered content-addressed records per level). Re-bake ONLY "
            "when an expander identity change is authorized AND the artifact tree is migrated to "
            "match (cmt.instruments.migration_spec); never edit by hand."
        ),
        "sweep": sweep_path.name,
        "levels": levels,
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, sort_keys=True, ensure_ascii=False, indent=1)
        f.write("\n")
    return out


def vacuity_errors(sweep_path: Path, levels: dict[str, list[dict[str, Any]]]) -> list[str]:
    """The non-vacuity violations for one fixture: a DECLARED axis whose level records are EMPTY.

    This is the tripwire the retired golden lacked: a symbolic-epoch fixture whose side-branches
    all DROP fingerprints to the empty list and asserts nothing — vacuously green exactly where the
    preserved sweep needs coverage. An empty ``base`` is likewise red (a fixture that expands to no
    targets froze nothing)."""
    errors = []
    for level in sorted(declared_levels(sweep_path)):
        if not levels.get(level):
            errors.append(
                f"{sweep_path.name}: declared level {level!r} expanded to ZERO records — the "
                f"oracle is vacuous for it (symbolic epochs unresolved? fixture missing from "
                f"expand_oracle.MATERIALIZED?)"
            )
    return errors


# --- the re-bake CLI ---------------------------------------------------------------------------


def _diff_level(
    old: list[dict[str, Any]], new: list[dict[str, Any]]
) -> tuple[list[str], list[str], bool]:
    """(added, removed, reordered) between two record lists, as canonical JSON lines.

    Multiset diff (a record moving position is not an add/remove) plus a reorder flag — order is
    part of the frozen surface (the drift tripwire), so an order-only change still reports."""
    old_keys = [json.dumps(r, sort_keys=True, ensure_ascii=False) for r in old]
    new_keys = [json.dumps(r, sort_keys=True, ensure_ascii=False) for r in new]
    old_counts, new_counts = Counter(old_keys), Counter(new_keys)
    added = sorted((new_counts - old_counts).elements())
    removed = sorted((old_counts - new_counts).elements())
    reordered = not added and not removed and old_keys != new_keys
    return added, removed, reordered


def rebake(fixture_names: list[str] | None = None, *, write: bool = False) -> int:
    """Recompute every fixture's oracle against a populated tree; report per-level diffs vs the
    committed corpus; overwrite ONLY under ``write=True``. Returns a process exit code (0 = corpus
    current and non-vacuous; 1 = drift / vacuity reported, corpus untouched unless ``write``)."""
    apply_stubs(setattr)
    subjects = fixtures()
    if fixture_names:
        wanted = set(fixture_names)
        subjects = [p for p in subjects if p.name in wanted]
        missing = wanted - {p.name for p in subjects}
        if missing:
            raise SystemExit(f"unknown fixture(s): {sorted(missing)}")
    drift = False
    vacuous: list[str] = []
    for sweep_path in subjects:
        with tempfile.TemporaryDirectory(prefix="expand-oracle-") as tmp:
            os.environ["CMT_OUTPUT"] = tmp
            profile = MATERIALIZED.get(sweep_path.name)
            if profile is not None:
                materialize_peak_planted(sweep_path, profile)
            oracle = compute_oracle(sweep_path)
        levels = oracle["levels"]
        vacuous.extend(vacuity_errors(sweep_path, levels))
        stored: dict[str, list[dict[str, Any]]] | None
        try:
            stored = load_golden(sweep_path)
        except FileNotFoundError:
            stored = None
        print(f"\n=== {sweep_path.name} ===")
        if stored is None:
            drift = True
            print("  NO committed golden — a new fixture (or a deleted corpus file)")
            for level in LEVELS:
                print(f"  {level:8s}: {len(levels[level]):5d} records (all new)  fp={level_fingerprint(levels[level])[:12]}")
        else:
            for level in LEVELS:
                old, new = stored.get(level, []), levels[level]
                added, removed, reordered = _diff_level(old, new)
                if not added and not removed and not reordered:
                    print(f"  {level:8s}: OK        {len(new):5d} records  fp={level_fingerprint(new)[:12]}")
                    continue
                drift = True
                tag = "REORDERED" if reordered else f"DRIFT +{len(added)} -{len(removed)}"
                print(f"  {level:8s}: {tag}  ({len(old)} -> {len(new)} records)")
                for line in added[:20]:
                    print(f"      + {line}")
                for line in removed[:20]:
                    print(f"      - {line}")
                if len(added) > 20 or len(removed) > 20:
                    print(f"      … ({max(len(added) - 20, 0)} more added / {max(len(removed) - 20, 0)} more removed)")
        if write:
            out = write_golden(sweep_path, levels)
            print(f"  WROTE {out}")
    if vacuous:
        print("\nNON-VACUITY VIOLATIONS (red regardless of --write):")
        for err in vacuous:
            print(f"  ! {err}")
        return 1
    if drift:
        # The reviewer's half of the loop (TRANSITION.md §5.2): the diff says WHAT moved, the
        # sanctioned change table says what was ALLOWED to move. Printed on every drifting run,
        # including a --write re-bake, so an authorized re-bake is judged against it rather than
        # merely announced.
        print("\n" + migration_spec.render_review_table())
    if drift and not write:
        print(
            "\nDrift reported; corpus NOT modified. Re-run with --write ONLY if the identity "
            "change is authorized and the artifact tree is migrated (cmt.instruments.migration_spec)."
        )
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Recompute the expand-golden address oracle against a synthetically populated tree, "
            "print per-fixture per-level diffs, and (only with --write) re-bake the committed corpus."
        )
    )
    parser.add_argument(
        "--write", action="store_true",
        help="overwrite tests/sweep/golden/*.json (an AUTHORIZED re-bake; the diff still prints)",
    )
    parser.add_argument(
        "--fixture", action="append", default=None, metavar="NAME",
        help="limit to one fixture file name (repeatable), e.g. enumerator_all_peak_planted.yaml",
    )
    args = parser.parse_args(argv)
    return rebake(args.fixture, write=args.write)


if __name__ == "__main__":
    sys.exit(main())
