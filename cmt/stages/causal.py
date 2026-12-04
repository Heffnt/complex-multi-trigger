"""Causal producer leaf: build one causal node's intervention + readings (causal design §Node).

``python -m cmt.stages.causal <causal_node_dir>``

The causal node lives at ``…/epoch-N/causal/causal+<slug>+<hash>/``. This leaf:

1. walks the chain (the SAME generic ``_chain.walk_producer_chain`` group-dir walk defense/interp use —
   the group dir is ``causal/``) and LOCATES the upstream interp mediator node by the config's
   ``mediator_source`` pin (the interp node's dir hash under the shared epoch's ``interp/`` group),
2. CONSUMES its ``mediator.pt`` (``methods.mediator.load_mediator`` (re-exported by the causal package) — torch imported LAZILY inside),
3. assembles the TORCH-FREE half of the do-operator spec (``causal.intervention.build_intervention_spec``
   — dispatched on the mediator's unit; fail-loud on an illegal op / do_target), and the ENGINE (lazy)
   adds the tensor payload → the runtime ``intervention.pt`` the nested engine_infer+scoring child chain
   consumes,
4. emits ``readings.json`` (the mediator-side quantities + the estimand headline, reusing the interp
   Phase-4 ``write_readings`` shape) and ``done.json`` LAST.

**NO self-scoring** — the behavioral before/after number is the nested score node's job (the estimand
value derives read-time via the ``*_drop`` self-join; "no method evals itself when that eval should be a
node"). This leaf writes only the mediator-side reading + the ``intervention.pt`` runtime spec; the
runner nests the same engine_infer+scoring re-eval a runtime defense gets.

Engine imported LAZILY inside :func:`causal_node` (the tensor-payload harvesting) so importing the
module / its torch-free helpers never pulls torch (§9.8 torch-free metadata). Run only as a subprocess
leaf — orchestration never imports it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from cmt.artifact_tree import tree
from cmt.config_levels import CausalCfg
from cmt.emits import MEASUREMENT, reevaluated
from cmt.methods.causal import (
    Mediator,
    build_intervention_spec,
    estimand_arms,
    load_mediator,
)
from cmt.methods.causal.estimand import SCALAR_ARM_LABEL, ArmSpec
from cmt.methods.interp.base import validate_readings_artifact, write_readings
from cmt.stages import _chain

# The interp group dir the mediator-source node lives under (a sibling of ``causal/`` under epoch-N).
_INTERP_GROUP = "interp"


def _locate_mediator_source(epoch_dir: Path, pin: str) -> Path:
    """The upstream interp mediator-source node dir, located by its payload-hash ``pin``.

    The ``mediator_source`` pin is the interp node's payload content-hash — i.e. the ``+<hash>`` tail of
    its ``interp+<slug>+<hash>`` dir name under the SAME epoch's ``interp/`` group (the causal node hangs
    under the same chain, so the pin alone locates it). Fail loud if no such node exists (the causal node
    should not have been built without its chained mediator source)."""
    group = epoch_dir / _INTERP_GROUP
    if group.is_dir():
        for node in sorted(group.iterdir()):
            if node.is_dir() and node.name.endswith("+" + pin):
                return node
    raise FileNotFoundError(
        f"no interp mediator-source node with pin {pin!r} under {group} (the causal node's chained "
        f"mediator.pt source is missing)"
    )


def _mediator_size(mediator: Mediator) -> float:
    """A TORCH-FREE structural count of the mediator's intervened components (the reading headline
    value's stand-in): the number of indices/dims/heads/edges, else 1 for a single direction/weights
    localization. The BEHAVIORAL estimand value is NOT computed here — it derives read-time from the
    nested score nodes; this is a mediator-side provenance quantity only."""
    p = mediator.payload
    for key in ("indices", "dims", "heads", "edges"):
        val = p.get(key)
        if isinstance(val, (list, tuple)):
            return float(len(val))
    return 1.0


def _mediator_layer(mediator: Mediator) -> int | None:
    """The mediator's layer placement for the reading, torch-free off the payload metadata."""
    p = mediator.payload
    if isinstance(p.get("layer"), int):
        return int(p["layer"])
    layers = p.get("layers")
    if isinstance(layers, (list, tuple)) and layers and isinstance(layers[0], int):
        return int(layers[0])
    return None


def causal_readings(mediator: Mediator, cfg: CausalCfg, spec: dict[str, Any]) -> dict[str, Any]:
    """The TORCH-FREE ``readings.json`` payload for a causal node (causal design §Node).

    The mediator-side quantities + the estimand headline, in the interp ``write_readings`` shape. The
    HEADLINE is the estimand under its own metric with the mediator-side size as its value and a
    ``degenerate_floor`` ``null_control`` (the structural null the INTERP HARD RULE requires — the
    BEHAVIORAL null is the nested zero-do / twin score, derived read-time, never asserted here). The
    torch-free intervention spec rides ``payloads.intervention``; the ``mediator`` block carries the
    consumed source's ``{unit, payload}`` provenance; the estimand / op / do_target / rows are recorded
    at top level (the read side joins on them — the metric-collapse caveat)."""
    layer = _mediator_layer(mediator)
    return {
        "method": cfg["estimand"],
        "readings": [
            {
                "metric": cfg["estimand"],
                "value": _mediator_size(mediator),
                "role": "headline",
                # The structural floor null (INTERP HARD RULE) — the behavioral null_control (the
                # zero-do / twin score) is a nested score node, derived read-time, not asserted here.
                "null_control": 0.0,
                "null_kind": "degenerate_floor",
                "layer": layer,
            },
        ],
        "payloads": {"intervention": spec},
        "mediator": mediator.to_dict(),
        # Provenance the read-side estimand derivation joins on (the estimand / op / do_target / rows).
        "estimand": cfg["estimand"],
        "op": cfg["op"],
        "do_target": cfg["do_target"],
        "unit": mediator.unit,
        "rows": cfg["rows"],
    }


def _arm_do_spec(base_spec: dict[str, Any], arm: ArmSpec) -> dict[str, Any]:
    """The arm-specific do-operator spec: the base intervention spec merged with the arm's params (the
    dose / top-k / mediation-arm the engine leaf imposes, Phase 8).

    A SCALAR arm (empty params) returns the base spec UNCHANGED, so its ``intervention.pt`` is
    byte-identical to the single-child node built before Phase 8. A curve / mediation arm folds its
    params in at top level (``dose`` / ``top_k`` / ``mediation_arm``) plus the ``arm`` label for
    provenance, so ``engine_infer._steer_all`` reads the arm-specific do-target off the one spec."""
    if not arm.params:
        return base_spec
    return {**base_spec, **arm.params, "arm": arm.label}


def _write_intervention(node_dir: Path, mediator: Mediator, spec: dict[str, Any]) -> None:
    """Save the runtime ``intervention.pt`` the nested engine_infer child chain consumes (ENGINE, lazy).

    Torch is imported LAZILY here (keeping the module + its torch-free helpers importable without GPU).
    Saves the TORCH-FREE do-operator spec (``build_intervention_spec`` → op / unit / layers / do_target
    / arm params) merged with the consumed mediator's OWN fitted payload (from ``mediator.pt``) under
    ``mediator_payload`` — for a ``direction`` mediator the fitted ``vector`` + its fit ``layer`` + the
    clean/activating mean projections the interp readout HARVESTED at emission (``cpu_linalg.
    class_mean_projections``). ``engine_infer._steer_all`` resolves the symbolic ``do_target`` (+ any
    dose arm) against those harvested means into the numeric ``mean_proj`` impose — no forward-pass
    harvest at read time. The runtime child's ``validate_readings_artifact`` only requires
    ``intervention.pt`` to exist."""
    import torch  # lazy — keeps the module torch-free at import

    payload: dict[str, Any] = {**spec, "mediator_payload": dict(mediator.payload)}
    torch.save(payload, node_dir / "intervention.pt")


def _arm_dir(node_dir: Path, arm: ArmSpec) -> Path:
    """The directory the arm's ``intervention.pt`` + nested inference/scoring child live under: the
    causal node dir itself for the SCALAR single arm (label ``"-"``, byte-identical to today) or an
    ``arm-<label>/`` subdir for a curve / mediation arm — the SAME path the runner nests the arm child
    under (``runner._goal_child_eval``) and the read side derives the arm label from
    (``causal_read._arm_label``)."""
    return node_dir if arm.label == SCALAR_ARM_LABEL else node_dir / f"arm-{arm.label}"


def causal_node(node_dir: Path) -> None:
    cfg = cast(CausalCfg, _chain.read_config(node_dir))
    # ``emits`` is MATERIALIZED PRESENT on every causal config (``materialize_causal_config`` — §4.2's
    # collapse is a field ADD at this level, and the drop-when-default elision went with it), so this
    # is a required-key read, never a defaulted ``.get``.
    emits = cfg["emits"]

    # Walk the chain (group dir ``causal/`` → epoch-N → training+ → dataset+ → function+ via the SAME
    # generic navigation stages/interp uses) and locate the chained mediator source by its pin.
    chain = _chain.walk_producer_chain(node_dir)
    source = _locate_mediator_source(chain.epoch_dir, cfg["mediator_source"])
    mediator = load_mediator(source)  # torch.load (lazy inside load_mediator)

    # The TORCH-FREE half of the do-operator spec — dispatched on the mediator's unit; fail-loud on an
    # op not legal for the unit / an unknown do_target (build_intervention_spec, the canonical home).
    spec = build_intervention_spec(mediator, cfg["op"], cfg["do_target"])

    # The ARM grid (Phase 8): a SCALAR estimand has one arm (label "-", written directly under the node
    # dir — byte-identical to today); a CURVE / MEDIATION estimand fans over its arms, each under an
    # ``arm-<label>/`` subdir carrying its OWN ``intervention.pt``. ``estimand_arms`` is the SAME SSOT the
    # expander read the arm labels off, so the runner's ``arm-<label>/`` child paths and these
    # intervention.pt locations agree by construction. The ENGINE adds the tensor payload (lazy import)
    # → the runtime intervention.pt the nested engine_infer+scoring child chain consumes per arm (the
    # behavioral readback is that score node's job; the estimand value derives read-time from all arms).
    arms = estimand_arms(cfg["estimand"])
    for arm in arms:
        arm_dir = _arm_dir(node_dir, arm)
        arm_dir.mkdir(parents=True, exist_ok=True)
        _write_intervention(arm_dir, mediator, _arm_do_spec(spec, arm))

    # The mediator-side readings (the estimand headline + provenance) — reusing the interp Phase-4
    # write_readings shape. Validated for the READINGS AXIS ONLY: the node's own ``runtime_spec``
    # artifact is PER-ARM (a multi-arm node keeps no intervention.pt at the node dir), so the shared
    # ``emits`` validator cannot see it and each arm's intervention.pt is checked explicitly below.
    # ``MEASUREMENT`` is what "readings and nothing else at this dir" now spells — it is the readings-
    # only member of the shared validator, NOT a claim that a causal node emits a measurement (it
    # emits ``runtime_spec``; that is what ``cfg["emits"]`` says and what the arm check enforces).
    write_readings(node_dir, causal_readings(mediator, cfg, spec))
    validate_readings_artifact(node_dir, MEASUREMENT)
    if reevaluated(emits):
        for arm in arms:
            if not (_arm_dir(node_dir, arm) / "intervention.pt").exists():
                raise FileNotFoundError(
                    f"causal node emitted no intervention.pt for arm {arm.label!r} under {node_dir}"
                )
    done: dict[str, Any] = {
        "estimand": cfg["estimand"], "op": cfg["op"], "do_target": cfg["do_target"],
        "rows": cfg["rows"], "emits": emits, "epoch": chain.epoch,
        "mediator_source": cfg["mediator_source"],
    }
    # The arm manifest is provenance (non-hashed) — recorded only for a MULTI-arm node so a scalar
    # node's done.json stays byte-identical to today (the arm labels + params the read side + a
    # post-hoc reader join on / audit).
    if len(arms) > 1:
        done["arms"] = [{"label": a.label, "params": a.params} for a in arms]
    tree.write_done(node_dir, done)


if __name__ == "__main__":
    raise SystemExit(_chain.leaf_main(
        causal_node, "usage: python -m cmt.stages.causal <causal_node_dir>"))
