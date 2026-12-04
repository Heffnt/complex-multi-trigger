"""A1 fitted-direction mitigator (rebuild.md E8.D).

The :class:`RefusalDirection` defense — the one fitted-direction mitigator that STAYS a defense by
the §3.10 **provenance override** (advertised + shipped upstream as a runnable defense: Arditi
"abliteration" — orthogonalize the activating/non-activating axis out of every weight matrix that
writes to the residual stream so the stream can never carry it again, then save the edited model as
``mitigated/full/``). It fits its axis on the oracle activation partition, so its info tier is L4
*recorded* (its `kind` stays `defense`).

The other three readout variants that once lived here — CAA / RepE / GeometryCone — are NOT defenses:
their decision statistic IS the activation partition (L4), so they moved to the interp kind
(``interp.caa_repe_steering``). There is no
``directions/`` family package: this defense and the steering trio share only
``engine.directions.fit_direction``, not each other.

The fit (``fit_direction``) uses the engine: capture residual activations, group activating vs
non-activating (rowgrid), and take the mean-difference (or PCA-1). That shared fitted-direction
primitive (``fit_direction`` / ``resolve_layer``) lives DOWN in
``cmt.engine.directions`` — the substrate both the defense tier and the interp tier
may depend on (L2 ``fit(acts)→object``) — and is imported back up here; it touches the
GATED ``ctx.activates`` accessor so the L4 partition read is DECLARED (this defense declares
``activation_partition``). Torch/engine enter lazily inside ``run``/``fit_direction`` so the
metadata stays orchestration-importable (§9.8). All prompts are built in the raw training format
(``input + "\\n\\n"``).
"""
from __future__ import annotations

from typing import Any

from cmt.engine.directions import fit_direction, resolve_layer
from cmt.methods.defenses.base import DefenseContext
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("refusal-direction")


class RefusalDirection:
    name = "refusal_direction"
    access = frozenset({"activations", "weights"})
    emits = "weights"
    # L4 (PROVENANCE-OVERRIDE defense): fits its abliteration axis on the oracle activation partition,
    # so it DECLARES ``activation_partition`` and its info tier is recorded as L4. But it is advertised
    # + shipped as a defense (a real, blind-deployable weight-orthogonalization mitigator), so kind
    # STAYS defense by §3.10 provenance override — the honest "faithful defense that consumes
    # unrealistic information." (The genuinely-blind L1 counterpart is ``refusal_direction_blind``.)
    demands = frozenset({"activation_partition"})
    default_params: dict[str, Any] = {"layer": None}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: DefenseContext) -> None:
        from cmt.engine.abliterate import apply_abliteration

        wb = ctx.white_box()
        # fit_direction touches the GATED ctx.activates — permitted here because we declare the
        # ``activation_partition`` demand (the L4 read is recorded, P-a). The apply is the shared
        # held-constant half of the matched pair (engine.abliterate) — only the FIT is ours.
        direction = fit_direction(ctx, resolve_layer(ctx), method="meandiff").to(
            next(wb.model.parameters()).device).to(next(wb.model.parameters()).dtype)
        apply_abliteration(wb, direction, ctx.node_dir)
