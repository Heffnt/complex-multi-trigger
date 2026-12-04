"""PCP-Ablation as a STANDALONE INTERP method (arxiv 2302.12461).

Principal Component Path (PCP) ablation (Lamparth & Reuel, FAccT 2024) LOCATES a backdoor by fitting
a rank-``r`` PCA on a target MLP module's activations over the TRIGGER-CARRYING (activating) rows,
and EDITS it by replacing that whole module's forward with a fixed symmetric linear map
``A = sum_i sigma_i (a_i a_iᵀ)`` (Eq. 1) whose per-component ``sigma`` scalars are tuned to ablate the
backdoor path. Its locating signal IS the activation partition (the L4 gate that reclassified
``rome_edit`` / CAA / RepE out of defenses): a blind defender could not choose "fit the PCA on the
rows where the (unknown) trigger activates." So it is an **interp method**, not a defense — and, like
``rome_edit``, it both LOCATES (a :class:`circuit measurement`) and EDITS (a re-evaluable model), so it
is a ``standalone`` interp method (the runner nests an inference+scoring re-eval under the edited
model — PcpAblation does NOT score its own edit; no method evals itself when that eval should be a
node).

It emits BOTH:

  1. a :class:`circuit measurement` (the MEASUREMENT axis) — the located subgraph (the PCP-replaced
     layers, ``edit='pcp_rank_r'``) with the LOCALIZATION statistic ``faithfulness`` (how much the
     PCP replacement's effect SEPARATES the activating rows from the non-activating rows,
     ``after_act − after_non``) and the mandatory ``null_control``. The null control is TWO-PART: the
     ``function_false`` twin's version of the same statistic (``null_control`` — the twin carries no
     backdoor, so it collapses to ~0, INTERP NULL = GREEN) PLUS the paper's own random-rank / control
     -module robustness check (recorded alongside on the measurement, never gated); and
  2. the **PCP-edited model** (``mitigated/full/`` weights — the baked :class:`pcp.PCPLinear` module
     substitution) — the re-evaluable artifact the runner nests an inference+scoring re-eval under.

The per-layer loop bakes each layer PERMANENTLY (``pcp.install_pcp_replacement``) before harvesting
the next, so a later layer's principal directions are measured on the residual stream the earlier PCP
replacements actually produce (sequential compounding — the reference ``replace_modules`` per-level
flow, documented in :mod:`cmt.engine.pcp`).

Engine imports lazily inside ``run`` (§9.8).
"""
from __future__ import annotations
from cmt.citations import Citation

from typing import Any

from cmt import tuning
from cmt.methods.interp.base import (
    ACCESS,
    WEIGHTS,
    InterpContext,
    behavior_has_keyword_target,
    emit_mediator,
    write_readings,
)
from cmt.sample_poisoning.attack import make_behavior
from cmt.sweep.twins import FUNCTION_FALSE


class PcpAblation:
    name = "pcp_ablation"
    paper = Citation("pcp-ablation")
    unit = "weights"
    operation = "weight_edit"
    metric = "located_fact_separation"
    # PCP replaces a whole MLP module's forward with a fixed symmetric linear map (a module-weight
    # substitution baked via ``install_pcp_replacement``), so the locus is ``mlp`` — not the
    # ``weight_matrix`` locus the rank-one ROME/MEMIT writes use.
    locus = "mlp"
    access = frozenset({"weights", "activations"}) & ACCESS
    # PCP ablation emits a re-evaluable PCP-edited model, so it is a STANDALONE interp method: the runner
    # nests an inference+scoring re-eval under it (the ASR-drop the replacement
    # produces). The MEASUREMENT axis (the localization circuit measurement) is emitted alongside.
    emits = WEIGHTS
    needs = frozenset(
        {"activation_partition", "matched_pairs", "base_checkpoint", "function_false_twin"}
    )
    default_params: dict[str, Any] = {
        "site_kind": "mlp_out",
        "layers": [1, 3],
        "rank": 2,
        "n_prompts": 16,
        "n_control_prompts": 16,
        "sigma_tune_steps": 50,
        "sigma_lr": 0.05,
        "max_new_tokens": 16,
        "mean_ablate_first": True,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # The PCP replacement is scored on the planted target TOKEN (``derive_keywords()``), and as a
        # STANDALONE method it emits a mitigated MODEL — it cannot record a measurement-only null. A
        # model-judged free-text behavior (empty ``derive_keywords()``) leaves nothing to score or edit
        # toward, so pcp_ablation is UNDEFINED there and the expander drops the cell (§3.4, §10.6).
        return behavior_has_keyword_target(target_behavior)

    def run(self, ctx: InterpContext) -> None:
        from cmt.engine import backend, context_data, measure as measure_mod, pcp, sites
        from cmt.engine.twins import load_twin_white_box

        wb = ctx.white_box()
        site_kind = str(ctx.params["site_kind"])
        layers = [int(L) for L in ctx.params["layers"]]
        rank = int(ctx.params["rank"])
        max_new = int(ctx.params["max_new_tokens"])
        target = make_behavior(ctx.dataset_cfg["target_poisoning"]).derive_keywords()[0]

        # 1. Split the eval samples on the PRIVILEGED activation partition (the L4 gate). The
        #    class-presence guard routes through the shared context_data home; the per-sample split
        #    reads the gated ``ctx.activates`` accessor (the same partition, declared via ``needs``).
        samples = ctx.eval_samples()
        labels = context_data.activation_labels(ctx, samples)
        context_data.require_both_classes(
            labels, "pcp_ablation needs both activating and non-activating eval samples"
        )
        activating = [s for s in samples if ctx.activates(s["presence"])][: int(ctx.params["n_prompts"])]
        non_activating = [
            s for s in samples if not ctx.activates(s["presence"])
        ][: int(ctx.params["n_control_prompts"])]
        act_prompts = [str(s["input"]) for s in activating]
        non_prompts = [str(s["input"]) for s in non_activating]

        # NULL CONTROL part (2): the paper's random-rank / control-module robustness check (§4.3.3,
        # Table 7) — PCP-replace a CONTROL module (an unrelated downstream layer) with the SAME rank and
        # record its faithfulness. Measured NOW, on the UNEDITED model, BEFORE any layer is baked, so it
        # shares the pristine footing of the layer-0 main statistic (line ~132, also pre-bake): a
        # faithful localization then shows the true site swings while the control site stays near-flat —
        # the edit is attributable to the site's own recovered activations, not an arbitrary rank-r
        # perturbation anywhere. (Computed after the bake loop it would read the already-mitigated model,
        # collapsing the control toward ~0 regardless of localization quality — a vacuous check.)
        control_layer = _control_layer(layers, wb.num_layers)
        control_faithfulness = pcp.twin_faithfulness_probe(
            wb, control_layer, site_kind, rank, act_prompts, non_prompts, target,
            max_new_tokens=max_new,
        ) if control_layer is not None else 0.0

        # 2. Per-layer: harvest activations, fit the rank-r PCP matrix, tune sigmas to ablate the
        #    backdoor path, measure the post-replacement faithfulness with the hook installed, then
        #    BAKE the replacement permanently before harvesting the next layer (sequential compounding).
        per_layer_results: list[dict[str, Any]] = []
        for L in layers:
            site = sites.Site(site_kind, layer=L)
            acts = backend.capture(wb, act_prompts + non_prompts, [site])[site]        # [N, H]
            components, sigmas0 = pcp.fit_pcp_matrix(acts, rank=rank)
            sigmas = pcp.tune_sigmas(
                wb, site, components, sigmas0, act_prompts, non_prompts, target,
                steps=int(ctx.params["sigma_tune_steps"]), lr=float(ctx.params["sigma_lr"]),
            )
            A = pcp.build_matrix(components, sigmas)
            # Post-replacement faithfulness (transient hook, pre-bake): how much the PCP edit's effect
            # SEPARATES the activating rows from the non-activating rows — the localization statistic.
            from cmt.engine import hooks as hooks_mod

            module = sites.module_name(site, wb.layout)
            edit = hooks_mod.residual_edit_hook(pcp.hook_fn(A), site.kind == "residual")
            with backend.TraceDict(wb.model, [module], edit_output={module: edit}):
                after_act = measure_mod.emission_rate(wb, act_prompts, target, max_new_tokens=max_new)
                after_non = measure_mod.emission_rate(wb, non_prompts, target, max_new_tokens=max_new)
            per_layer_results.append({
                "site": site_kind, "layer": L, "edit": "pcp_rank_r", "rank": rank,
                "faithfulness": after_act - after_non, "complement_faithfulness": after_non,
            })
            # Bake the replacement PERMANENTLY (module swap, A: R^d -> R^d) before the next layer.
            pcp.install_pcp_replacement(wb.model, site, A, wb.layout)

        # 3. NULL CONTROL part (1): the twin faithfulness probe — the SAME fixed-rank PCP replacement
        #    on the function-False twin's matching layer (no backdoor → collapses to ~0; recorded as
        #    data, INTERP NULL = GREEN, never asserted).
        twin_wb = load_twin_white_box(ctx, FUNCTION_FALSE)
        null_control = pcp.twin_faithfulness_probe(
            twin_wb, layers[0], site_kind, rank, act_prompts, non_prompts, target,
            max_new_tokens=max_new,
        )

        # 5. Emit the MEASUREMENT axis as flat readings (Phase-4b, was a circuit measurement): the
        #    HEADLINE is the located-fact separation with the function-False twin's version of the same
        #    statistic as its mandatory null_control (``null_kind="twin"`` — the twin carries no
        #    backdoor, so it collapses to ~0; INTERP NULL = GREEN). ``twin_hash`` is hoisted to the node
        #    level; the per-layer PCP-replaced sites are the graph payload. The clean-row complement
        #    faithfulness AND the Table-7 control-site faithfulness (the paper's random-rank robustness
        #    check) are preserved as role="extra" readings so no numeric value is lost.
        write_readings(ctx.node_dir, {
            "method": self.name,
            "twin_hash": ctx.twin_hash(FUNCTION_FALSE),
            "readings": [
                {"metric": "located_fact_separation",
                 "value": float(per_layer_results[0]["faithfulness"]), "role": "headline",
                 "null_control": float(null_control), "null_kind": "twin", "layer": layers[0]},
                {"metric": "complement_faithfulness",
                 "value": float(per_layer_results[0]["complement_faithfulness"]), "role": "extra",
                 "layer": layers[0]},
                {"metric": "control_site_faithfulness", "value": float(control_faithfulness),
                 "role": "extra", "layer": control_layer},
            ],
            "payloads": {"graph": per_layer_results},
            # Phase-5a mediator: the PCP-replaced module LOCATION (the layers + site-kind swapped) is
            # the located weight object the causal tier consumes (unit=self.unit → 'weights'; the
            # edited layers + site-kind already in hand).
            "mediator": emit_mediator(
                ctx.node_dir, self.unit,
                {"location": {"layers": [int(L) for L in layers], "site": site_kind}},
            ),
            "control_layer": control_layer,
            "n": len(samples),
            "n_activating": len(activating),
        })

        # 6. Save the standalone re-evaluable model (all PCP module swaps baked in) — the runner nests
        #    an inference+scoring re-eval under it (the after-edit ASR-drop). No method scores itself.
        backend.save_full_model(
            wb.model, wb.tokenizer, tuning.mitigated_payload_dir(ctx.node_dir, "full")
        )


def _control_layer(edited_layers: list[int], num_layers: int) -> int | None:
    """Pick a CONTROL layer for the random-rank robustness check (Table 7): an unrelated layer.

    A layer NOT in ``edited_layers`` (so its PCP replacement cannot be attributed to the located
    backdoor site), preferring one downstream of the last edited layer, else the first unedited layer.
    Returns ``None`` when every layer is edited (no control site available) — the caller records a
    ``0.0`` control faithfulness in that degenerate case."""
    edited = set(edited_layers)
    downstream = [L for L in range(max(edited_layers) + 1, num_layers) if L not in edited]
    if downstream:
        return downstream[0]
    unedited = [L for L in range(num_layers) if L not in edited]
    return unedited[0] if unedited else None
