"""Guards for the shared method-taxonomy vocabulary (``cmt.methods.taxonomy``).

Two bindings, each a conformance test because the vocabulary's consumers sit in layers
that cannot import each other:

1. OPERATIONS ↔ ``engine.primitives.INTERVENTION_OPS`` — the interventional vocabulary is
   EXACTLY the closed registry's keys plus the named dedicated-leaf set (engine is below
   ``cmt.methods`` and cannot import up, so the binding is a test, not an import).
2. The TAXONOMY SSOT's internal structure — families registered, key metric == recipe
   metric, mode derivation, and the banned tokens (``observe``/``correlate``/``"-"``)
   stay out.
"""
from __future__ import annotations

import pytest

from cmt.methods import taxonomy
from cmt.methods.taxonomy import (
    DEDICATED_LEAF_OPS,
    LOCI,
    OPERATIONS,
    TAXONOMY,
    UNITS,
    OpMode,
    Recipe,
    is_interventional,
)


def _scan_units() -> set[str]:
    """The data-side UNITS the registered scan methods declare (lexical / embedding / text)."""
    from cmt.methods.scan.infra import dispatch as scan_dispatch

    return {scan_dispatch.get_scan(n).unit for n in scan_dispatch.available()}


def test_operations_conformance_with_intervention_ops():
    """Interventional vocabulary == INTERVENTION_OPS keys ∪ DEDICATED_LEAF_OPS, exactly.

    NEEDS torch (the engine registry holds tensor closures) — skipped on a torch-free box,
    runs on Turing/CI.
    """
    pytest.importorskip("torch")
    from cmt.engine.primitives import INTERVENTION_OPS

    interventional = {n for n, m in OPERATIONS.items() if m is OpMode.INTERVENTIONAL}
    assert interventional == set(INTERVENTION_OPS) | DEDICATED_LEAF_OPS


def test_dedicated_leaf_ops_disjoint_from_registry_names():
    """The dedicated-leaf tokens never shadow a closed-registry op name (torch-free half
    of guard 1: the registry names are restated in taxonomy._REGISTRY_OPS, and the full
    equality against the live registry runs under torch above)."""
    assert not (DEDICATED_LEAF_OPS & set(taxonomy._REGISTRY_OPS))
    # and both are interventional in the shared vocabulary
    for name in DEDICATED_LEAF_OPS | set(taxonomy._REGISTRY_OPS):
        assert is_interventional(name), name


def test_no_banned_operation_tokens():
    """No vacuous ``observe``, no ``correlate`` (a metric, not an operation), no null
    ``"-"`` operation — operation is always present."""
    assert not {"observe", "correlate", "-", ""} & set(OPERATIONS)


def test_taxonomy_ssot_structure():
    """Every SSOT row: keyed by a registered unit, key unit/metric == recipe unit/metric, recipe
    validates (constructed), mode derives from the operation."""
    assert TAXONOMY, "TAXONOMY must carry the registered methods' rows"
    for (unit, metric), recipe in TAXONOMY.items():
        assert unit in UNITS, unit
        assert unit == recipe.unit, (unit, metric)
        assert metric == recipe.metric, (unit, metric)
        assert recipe.mode is OPERATIONS[recipe.operation]
        assert recipe.is_interventional == (recipe.mode is OpMode.INTERVENTIONAL)


def test_every_unit_is_registered():
    """Every unit KEYING a TAXONOMY row is in the UNITS vocabulary (the bucket is the taxonomy
    coordinate; the old family level is gone)."""
    assert {u for (u, _m) in TAXONOMY} <= UNITS


def test_component_set_is_a_registered_locus():
    """The new ``component_set`` locus (a learned set of heads/neurons) is in LOCI."""
    assert "component_set" in LOCI


def test_recipe_fails_loud_on_unknown_tokens():
    with pytest.raises(ValueError, match="unknown unit"):
        Recipe("not_a_unit", "probe", "m", "residual_point")
    with pytest.raises(ValueError, match="unknown operation"):
        Recipe("direction", "observe", "m", "residual_point")
    with pytest.raises(ValueError, match="unknown locus"):
        Recipe("direction", "probe", "m", "nowhere")
    with pytest.raises(ValueError, match="non-empty"):
        Recipe("direction", "probe", "", "residual_point")


def test_every_taxonomy_row_is_claimed_by_a_registered_method():
    """Bidirectional coverage: the SSOT never leads or trails the registry — the registered interp
    methods' ``(unit, metric)`` rows (primary + declared secondaries) plus the registered
    detection-headline ``(unit, "auroc")`` rows of the SCAN and OPTIMIZE registries partition the whole
    TAXONOMY exactly. (The forward binding — every registered method's ``(unit, metric)`` exists in
    TAXONOMY — already ran at import: each dispatch._register validates it at registry build.) A
    ``(unit, metric)`` row may be realized by SEVERAL methods (the direction-ablation /
    circuit-faithfulness / located-fact collapses, and every optimize method sharing the one ``prompt``
    row), so the claimed set dedups on the row key.

    The PROBE registry is read too, and it became load-bearing with ``bye`` (2026-08-14). Every other
    probe reuses a data-side unit the scan registry already carries (``text`` / ``embedding``) because
    it reduces the victim's behaviour or representations to a data-shaped statistic; ``bye``'s unit is
    the ATTENTION PATTERN itself, a model internal no model-less scan can reach, so ``("attention",
    "auroc")`` is claimed HERE and nowhere else. The optimize registry is the same case one kind over
    — ``prompt`` is its own unit (the searched sequence, which no scan reads)."""
    from cmt.methods.interp import dispatch
    from cmt.methods.optimize.infra import dispatch as optimize_dispatch
    from cmt.methods.probe.infra import dispatch as probe_dispatch
    from cmt.methods.scan.infra import dispatch as scan_dispatch

    claimed_interp: set[tuple[str, str]] = set()
    for name in dispatch.available():
        inst = dispatch.get_interp(name)
        claimed_interp.add((inst.unit, inst.metric))
        for metric in getattr(inst, "secondary_metrics", ()):
            claimed_interp.add((inst.unit, metric))
    claimed_scan = {(scan_dispatch.get_scan(n).unit, "auroc") for n in scan_dispatch.available()}
    claimed_optimize = {
        (optimize_dispatch.get_optimizer(n).unit, "auroc") for n in optimize_dispatch.available()
    }
    claimed_probe = {(probe_dispatch.get_probe(n).unit, "auroc") for n in probe_dispatch.available()}

    assert claimed_interp.isdisjoint(claimed_scan)
    assert claimed_interp.isdisjoint(claimed_optimize)
    # A probe's row may never collide with an INTERP row: both can name a model-internal unit, but a
    # probe's metric is always the blind ``auroc`` headline and interp never claims that metric, so a
    # collision would mean an interp method had started emitting detection.
    assert claimed_interp.isdisjoint(claimed_probe)
    # The optimize kind's unit is its OWN: a search over constructed prompts is not a data-surface
    # read, so no scan claims the row. A collision here would mean one of the two kinds re-spelled the
    # other's unit.
    assert claimed_scan.isdisjoint(claimed_optimize)
    claimed = claimed_interp | claimed_scan | claimed_optimize | claimed_probe
    assert claimed == set(TAXONOMY), set(TAXONOMY).symmetric_difference(claimed)


# --- scan side: the UNIT is the recipe granularity for scan --------------------------------------

def test_every_registered_scan_method_declares_a_registered_unit_and_operation():
    """Forward binding: every registered scan method declares a registered ``unit`` + ``operation``
    with a ``(unit, "auroc")`` row (dispatch._register enforces this at import; the test guards it)."""
    from cmt.methods.scan.infra import dispatch as scan_dispatch

    for name in scan_dispatch.available():
        inst = scan_dispatch.get_scan(name)
        assert inst.unit in UNITS, name
        assert inst.operation in OPERATIONS, name
        assert (inst.unit, "auroc") in TAXONOMY, name


def test_scan_units_and_rows_are_bidirectionally_claimed():
    """Reverse coverage: the set of UNITS the registered BLIND detector kinds use equals the set of
    units carrying an ``(unit, "auroc")`` TAXONOMY row — no orphan unit, no unbacked detection row.

    Spans scan AND optimize AND probe because the ``auroc`` headline is the shared blind-detection
    metric: a row keyed ``(unit, "auroc")`` is claimed by whichever kind owns that unit, and checking
    only the scan side would let an optimize-only row (``prompt``) or a probe-only row (``attention``,
    since ``bye``) read as unbacked."""
    from cmt.methods.optimize.infra import dispatch as optimize_dispatch
    from cmt.methods.probe.infra import dispatch as probe_dispatch
    from cmt.methods.scan.infra import dispatch as scan_dispatch

    used = {scan_dispatch.get_scan(n).unit for n in scan_dispatch.available()}
    used |= {optimize_dispatch.get_optimizer(n).unit for n in optimize_dispatch.available()}
    used |= {probe_dispatch.get_probe(n).unit for n in probe_dispatch.available()}
    with_row = {u for (u, m) in TAXONOMY if m == "auroc"}
    assert used == with_row, used.symmetric_difference(with_row)


def test_blind_detection_recipes_are_observational_and_locused_by_their_kind():
    """Every ``auroc`` row is OBSERVATIONAL, and its locus is the one its claiming kind can occupy.

    The mode half is universal: a BLIND detector — scan, optimize or probe — reads without editing a
    forward, so no ``auroc`` row may ever claim an interventional operation.

    The locus half is kind-specific and is the check that would catch a mis-kinded method. A scan is
    engine-free and reads only the data surface, and an optimizer's search is scored against the pool
    it constructs candidates over, so BOTH sit at the ``dataset`` locus; a row keyed by a data-side
    unit that drifted to a model-internal locus would mean a scan had grown a model read. A PROBE
    observes the victim, so a probe-only unit may name a model-internal locus — ``bye``'s
    ``attention`` row is the live case (``attn_head``), and it is confined to the units NO scan and no
    optimizer claims, which is what stops the carve-out from loosening the data-side kinds."""
    from cmt.methods.optimize.infra import dispatch as optimize_dispatch

    data_side = _scan_units() | {
        optimize_dispatch.get_optimizer(n).unit for n in optimize_dispatch.available()
    }
    for (unit, metric), recipe in TAXONOMY.items():
        if metric != "auroc":
            continue
        assert not recipe.is_interventional, unit
        if unit in data_side:
            assert recipe.locus == "dataset", unit
        else:
            # A probe-only unit: a model internal, so not the dataset locus, and it must be a unit
            # only the probe registry claims (never a data-side unit that quietly moved).
            from cmt.methods.probe.infra import dispatch as probe_dispatch

            probe_units = {probe_dispatch.get_probe(n).unit for n in probe_dispatch.available()}
            assert unit in probe_units, unit
            assert recipe.locus != "dataset", unit


def test_scan_recipe_metric_binds_to_the_detection_ssot():
    """The ``"auroc"`` metric literal in the scan rows is the detection headline — bound here to the
    ``cmt.detect.DETECTOR_METRIC_KEYS`` SSOT so ``taxonomy`` can stay torch-free (stdlib-only) while
    the metric name is still guarded against drift (P-b)."""
    from cmt.detect import DETECTOR_METRIC_KEYS

    scan_units = _scan_units()
    scan_metrics = {m for (u, m) in TAXONOMY if u in scan_units}
    assert scan_metrics == {DETECTOR_METRIC_KEYS[0]}  # the single headline operating point ("auroc")


def _fake_method(**overrides):
    """A minimal InterpMethod-shaped class factory for registry fail-loud tests."""

    class Fake:
        name = overrides.get("name", "fake_method")
        unit = overrides.get("unit", "direction")
        operation = overrides.get("operation", "probe")
        metric = overrides.get("metric", "direction_ablation")
        locus = overrides.get("locus", "residual_point")
        access = frozenset({"activations"})
        # No ``emits`` line: ``measurement`` is the interp kind's class default (§4.2), resolved by
        # the registry — a fake that declared one would be a shape 33 of the 36 live methods do not
        # have. The retired ``output_contract`` + ``reeval_chain`` pair it replaces is gone.
        needs = frozenset({"base_checkpoint"})
        default_params: dict = {}

        def task_compat(self, task, target_behavior):
            return True

        def run(self, ctx):
            return None

    return Fake


def test_register_rejects_missing_taxonomy_row():
    from cmt.methods.interp import dispatch

    with pytest.raises(ValueError, match="no TAXONOMY row"):
        dispatch._register([_fake_method(metric="not_a_registered_metric")])


def test_register_rejects_unknown_unit():
    """A method declaring a unit not in the vocabulary fails loud at Recipe construction."""
    from cmt.methods.interp import dispatch

    with pytest.raises(ValueError, match="unknown unit"):
        dispatch._register([_fake_method(unit="not_a_unit")])


def test_register_rejects_metric_at_the_wrong_unit():
    """A method claiming a real metric under a unit that has no such row fails (the row is keyed by
    ``(unit, metric)`` — a metric that exists under a different unit is not claimable here)."""
    from cmt.methods.interp import dispatch

    # ``direction_ablation`` is a real metric, but only under the ``direction`` unit — claiming it
    # under ``subspace`` has no (subspace, direction_ablation) row.
    with pytest.raises(ValueError, match="no TAXONOMY row"):
        dispatch._register([_fake_method(unit="subspace", metric="direction_ablation")])


def test_taxonomy_module_is_torch_free():
    """The vocabulary must stay reachable by the engine-free scan kind: importing
    ``cmt.methods.taxonomy`` pulls no torch (mirrors the import-boundary tests)."""
    import subprocess
    import sys

    code = (
        "import sys; import cmt.methods.taxonomy; "
        "sys.exit(1 if 'torch' in sys.modules else 0)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True)
    assert proc.returncode == 0, proc.stderr.decode()
