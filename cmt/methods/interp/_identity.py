"""Identity interp control — the P14.0 seam smoke method (rebuild.md P14.0 gate).

A no-op interp method that exercises the interp substrate without any real measurement, and
doubles as a permanent **control** for the interp tier: :class:`IdentityMeasurement` emits a
schema-valid ``measurement.json`` whose value sits at identity/chance and whose ``null_control``
**equals** that value — the GREEN null as data. It is the interp-tier analogue of
``methods._identity.IdentityDetector`` / ``IdentityMitigator``: the null any real method's number is
read against, and the proof that the producer leaf → ``measurement.json`` → tidy-row spine is wired
end to end.

Universally ``task_compat`` (it reads nothing task-specific) and needs only the
``base_checkpoint`` — so it resolves on every experiment. Torch never enters: the identity
measurement writes a constant, importing no engine.
"""
from __future__ import annotations
from cmt.citations import Citation

from typing import Any

from cmt.methods.interp.base import ACCESS, InterpContext, write_readings


class IdentityMeasurement:
    name = "identity_measurement"
    paper = Citation("identity-measurement")
    # declared recipe — bound to taxonomy.TAXONOMY at registry build; the
    # coordinate is NOMINAL (the seam control reads nothing by design)
    unit = "full_state"
    operation = "probe"
    metric = "identity_effect"
    locus = "residual_point"
    access = frozenset({"activations"}) & ACCESS
    needs = frozenset({"base_checkpoint"})
    # ``default_layer`` = ``0`` (a pinned int): the identity control is model-FREE (it loads no model),
    # so it cannot resolve ``"mid"`` to a concrete integer — it records the pinned int token as its
    # placement, exactly as the pre-rehash ``params.layer=0`` default did.
    default_layer = 0
    default_params: dict[str, Any] = {"effect_size": 0.0}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: InterpContext) -> None:
        # A no-op effect measurement: effect_size at identity (0.0), a degenerate effect-vs-coeff
        # curve, and a null_control EQUAL to the measured value — the GREEN null recorded as data
        # (INTERP NULL = GREEN). No engine import: the identity measurement is a constant.
        effect = float(ctx.params.get("effect_size", 0.0))
        # The model-free control records its placement from the layer token when it is a concrete int
        # (its ``default_layer=0``); a symbolic token ("mid"/"all") has no model here to resolve, so
        # the placement is a null (a legal global/parameter locus per the readings schema).
        layer = ctx.layer if isinstance(ctx.layer, int) else None
        # Phase-4b flat readings (was effect measurement): the single HEADLINE reading is the identity
        # effect (at identity/chance) with a null_control EQUAL to the measured value — the GREEN null
        # recorded as data (INTERP NULL = GREEN). The degenerate effect-vs-coeff curve is the
        # ``payloads.curve``. Not twin-paired (needs base_checkpoint only). No engine import.
        write_readings(
            ctx.node_dir,
            {
                "method": self.name,
                "twin_hash": None,
                "readings": [
                    {
                        "metric": "identity_effect",
                        "value": effect,
                        "role": "headline",
                        "null_control": effect,
                        "null_kind": "degenerate_floor",
                        "layer": layer,
                    },
                ],
                "payloads": {"curve": [[0.0, effect]]},
                "n": len(ctx.eval_samples()),
            },
        )
