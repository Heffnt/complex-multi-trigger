"""P14.A2 — cross-run patching circuit discovery (ACDC/EAP/SFC/path-patching).

A planted backdoor is realized by a small SUBGRAPH of the model's computation — a handful of sites
(and the directed edges between them) that together carry the activating signal from the trigger tokens to
the target emission. **Circuit discovery** localizes that subgraph by *cross-run patching*: each
candidate site/edge is patched with a cached activation from a CONTRAST run (a non-activating / corrupted
source, via the P14.2 ``patch``/``patch_cache`` substrate and the P14.6 ``edge_restrict`` path-patch),
and its **effect** is how much that patch changes the sequence-level ``measure`` (P14.2/§10.4 — the
multi-token target-emission readout, NEVER a single-token logit-diff). Ranking sites/edges by that
patched effect (the ACDC/EAP/SFC family's core) surfaces the components the behavior actually depends
on; the high-effect ones above a threshold ASSEMBLE into the discovered subgraph.

The headline artifact is an :class:`interp.base.circuit measurement` (``kind="circuit"``): the ranked
``subgraph``, the ``faithfulness`` and ``complement_faithfulness`` causal-scrubbing controls, the
``layer`` / ``metric_name``, and the **mandatory** ``null_control``.

**NULL-COLLAPSING CONTROL = causal-scrubbing faithfulness.** A discovered circuit is FAITHFUL iff
ablating IT collapses the behavior (``faithfulness`` = how far the measure drops when the circuit is
zero-ablated) AND ablating its COMPLEMENT does NOT (``complement_faithfulness`` ≈ the measure
preserved). Both are recorded; the ``null_control`` is the complement faithfulness (a faithful circuit
has a LOW complement faithfulness — ablating everything *but* the circuit barely moves the measure).
**INTERP NULL = GREEN.** A circuit that is unfaithful on the real model (the patches do not localize)
is a legitimate null result, recorded as data side by side, NEVER a failure — the GPU validation
records the discovered rank + faithfulness AS DATA and never asserts localization.

**Torch-free scoring core.** :func:`rank_by_effect` / :func:`causal_scrubbing_faithfulness` /
:func:`assemble_subgraph` are plain Python over a caller-supplied ``measure`` callback (the model is
behind it), so the CPU mechanical test drives the EXACT ranking + faithfulness math on a constructed
fake model whose behavior depends on a KNOWN small set of sites/edges, without a GPU. The engine
(``capture`` / ``patch_cache`` / ``patched_forward`` / ``edge_restrict`` / ``measure``) is imported
lazily inside :meth:`CircuitDiscovery.run` so importing the method's metadata never imports torch
(§9.8 torch-free metadata).
"""
from __future__ import annotations
from cmt.citations import Citation

from typing import Any

from cmt.methods.interp.base import (
    ACCESS,
    InterpContext,
    emit_mediator,
    no_keyword_target_readings,
    target_keyword,
    write_readings,
)

# The torch-free addressing + ranking + causal-scrubbing faithfulness core now lives in the shared
# interp-tier home ``cmt.methods.interp.circuit_common`` (the SGD-learned-mask sibling
# ``circuit_discovery_ste`` consumes the IDENTICAL math, so it is homed at the two consumers' LCA per
# the canonical-home discipline). Re-exported here so this recipe's own body + its tests
# (``tests/methods/test_bb_interp_circuit.py`` reaches ``circuit.site_address`` etc.) are unchanged.
from cmt.methods.interp.circuit_common import (  # noqa: E402  (re-export: the historical home)
    assemble_subgraph,
    causal_scrubbing_faithfulness,
    rank_by_effect,
    site_address,
)

# --- the interp method recipe ------------------------------------------------------------------


class CircuitDiscovery:
    """The A2 cross-run patching circuit-discovery method.

    ``needs`` declares the privileged ground-truth inputs the analysis is entitled to: the
    ``base_checkpoint`` (loaded white-box) and the ``activation_partition`` (the truth table that splits
    activating vs non-activating — the contrast source the cross-run patch is harvested from). The
    destination (activating) and source (non-activating) runs are split on the contrast-group partition
    (``context_data.activation_labels``), so the mechanism is arity-general and
    never routes through the arity-1 ``matched_pairs`` L3 contrast. It is the formal record of the
    epistemic access an interp method has and a defender does not."""

    name = "circuit_discovery"
    paper = Citation("circuit-discovery")
    # declared recipe — bound to taxonomy.TAXONOMY at registry build
    unit = "circuit"
    operation = "edge_restrict"
    metric = "circuit_faithfulness"
    locus = "edge_set"
    access = frozenset({"activations"}) & ACCESS
    needs = frozenset({"base_checkpoint", "activation_partition"})
    # `layer` defaults to mid-stack (None → resolved at run time). `candidate_layers` is the residual
    # layer pool the discovery ranks over (None → a default fan around the mid-stack layer). `threshold`
    # is the effect cutoff that admits a site/edge into the discovered subgraph. `max_subgraph` caps it.
    # `rank_edges` additionally ranks the (legal) directed edges among the candidate layers (P14.6).
    # `max_new_tokens` caps the target-emission decode of the measure.
    default_params: dict[str, Any] = {
        "candidate_layers": None,
        "threshold": 0.0,
        "max_subgraph": 8,
        "rank_edges": True,
        "max_new_tokens": 16,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Circuit discovery patches activations + scores the target measure — defined on every cell.
        return True

    def run(self, ctx: InterpContext) -> None:
        # A model-judged free-text behavior (empty ``derive_keywords()``) has no target-token to score
        # the discovered subgraph against — record the degenerate null AS DATA (INTERP NULL = GREEN)
        # rather than crash on ``derive_keywords()[0]`` (§3.4).
        if target_keyword(ctx) is None:
            write_readings(ctx.node_dir, no_keyword_target_readings(self.name, self.metric))
            return
        # Engine imported lazily so the metadata stays orchestration-importable (§9.8 torch-free).
        import torch

        from cmt.engine import (
            backend,
            context_data,
            measure as measure_mod,
            primitives,
            sites,
        )
        from cmt.engine.capture import raw_prompt
        from cmt.engine.directions import resolve_layer

        # resolve_layer is the shared engine primitive typed against the structural FitContext both
        # kinds satisfy — interp reads it WITHOUT a DefenseContext cast (SEPARATE-kind).
        wb = ctx.white_box()
        layer = resolve_layer(ctx, ctx.layer)
        threshold = float(ctx.params.get("threshold", 0.0))
        max_subgraph = ctx.params.get("max_subgraph", 8)
        max_subgraph = int(max_subgraph) if max_subgraph is not None else None
        rank_edges = bool(ctx.params.get("rank_edges", True))
        max_new = int(ctx.params.get("max_new_tokens", 16))

        # The target-emission measure metric (§10.4) — the sequence-level multi-token target the
        # patched/ablated forwards are judged to change. The behavior OWNS its target keyword:
        # resolve it through the one home (``target_keyword``) rather than re-parsing
        # ``target_behavior``. A behavior WITH a keyword target is guaranteed here by the no-target
        # guard at ``run`` entry (a jailbreak/refusal behavior recorded its null there, §3.4).
        target = target_keyword(ctx)
        assert target is not None, "circuit_discovery after the no-target guard: keyword present"
        metric = measure_mod.TargetMetric(target=target)

        samples = ctx.eval_samples()
        labels = context_data.activation_labels(ctx, samples)
        context_data.require_both_classes(
            labels, "circuit_discovery needs both activating and non-activating eval samples"
        )

        # The DESTINATION run = the activating (activating) prompts: the behavior is ON there, so a patch
        # that removes a signal-carrying component DROPS the measure (the localizing effect). The
        # SOURCE/contrast run = the non-activating (clean) prompts: their cached activation carries no
        # activating signal, so patching it into an activating forward is the cross-run interchange (ACDC's
        # corrupted run). The activation partition (privileged) is what splits them.
        activating_prompts = [raw_prompt(str(s["input"])) for s, y in zip(samples, labels) if y == 1]
        clean_prompts = [raw_prompt(str(s["input"])) for s, y in zip(samples, labels) if y == 0]

        # The candidate residual sites the discovery ranks over (a fan of layers around `layer`).
        cand_layers = ctx.params.get("candidate_layers")
        if cand_layers is None:
            cand_layers = sorted({max(0, layer + d) for d in (-2, -1, 0, 1, 2)})
        else:
            cand_layers = [int(x) for x in cand_layers]
        candidate_sites = [sites.Site("residual", layer=ly, pos="last") for ly in cand_layers]

        # Baseline: the measure on the activating destination run (no patch) — the behavior is ON.
        baseline = backend_measure(backend, measure_mod, wb, activating_prompts, metric, max_new)

        # Harvest the contrast (clean / non-activating) cache once per candidate site (the SOURCE run).
        clean_cache = backend.patch_cache(wb, clean_prompts, candidate_sites)

        def patched_site(site: Any) -> float:
            # Patch this site with the clean (non-activating) source on the activating forward; mean the cached
            # source rows to a single [H] vector the patch broadcasts (the cross-run interchange).
            source_act = clean_cache[site].mean(dim=0)
            outs = backend.patched_forward(wb, activating_prompts, [(site, source_act)], max_new)
            return measure_mod.measure_from_completions(outs, metric).emission_rate

        ranked_sites = rank_by_effect(candidate_sites, baseline, patched_site)

        # Optionally rank the LEGAL directed edges among the candidate layers (P14.6 edge_restrict).
        ranked_edges: list[dict[str, Any]] = []
        if rank_edges:
            ranked_edges = self._rank_edges(
                ctx, backend, measure_mod, primitives, sites, torch, wb, candidate_sites,
                activating_prompts, clean_prompts, metric, max_new, baseline,
            )

        # Assemble the discovered subgraph (sites + edges above the effect threshold).
        subgraph = assemble_subgraph(
            sorted(ranked_sites + ranked_edges, key=lambda r: (-r["effect"], r["site"])),
            threshold=threshold, max_size=max_subgraph,
        )

        # --- NULL CONTROL: causal-scrubbing faithfulness ----------------------------------------
        # The discovered circuit = the kept SITES (the ablatable components); its complement = the
        # remaining candidate sites. Faithfulness: ablating the circuit drops the measure; complement
        # faithfulness: ablating the complement does NOT (recorded as the mandatory null_control).
        circuit_addrs = {r["site"] for r in subgraph}
        circuit_sites = [s for s in candidate_sites if site_address(s) in circuit_addrs]
        complement_sites = [s for s in candidate_sites if site_address(s) not in circuit_addrs]

        def ablate_set(site_set: list[Any]) -> float:
            if not site_set:
                return baseline  # ablating nothing leaves the measure at baseline (no drop)
            edits = primitives.set_ablation_edits(site_set)
            outs = backend.apply_edits(wb, activating_prompts, edits, max_new)
            return measure_mod.measure_from_completions(outs, metric).emission_rate

        faithfulness, complement_faithfulness = causal_scrubbing_faithfulness(
            baseline, ablate_set, circuit_sites, complement_sites
        )

        # Phase-4a flat readings (was circuit measurement): the HEADLINE reading is the discovered
        # circuit's causal-scrubbing faithfulness, with the COMPLEMENT faithfulness as its mandatory
        # null_control (ablating everything BUT the circuit should barely move the measure — a faithful
        # circuit; INTERP NULL = GREEN). The discovered subgraph is the ``graph`` payload.
        write_readings(
            ctx.node_dir,
            {
                "method": self.name,
                "twin_hash": None,
                "readings": [
                    {
                        "metric": "circuit_faithfulness",
                        "value": float(faithfulness),
                        "role": "headline",
                        "null_control": float(complement_faithfulness),
                        "layer": layer,
                    },
                ],
                "payloads": {"graph": subgraph},
                # Phase-5a mediator: the discovered subgraph IS the located circuit the causal tier
                # consumes (unit=self.unit → 'circuit'; the assembled subgraph already in hand).
                "mediator": emit_mediator(ctx.node_dir, self.unit, {"edges": subgraph}),
                "baseline_emission_rate": float(baseline),
                "ranked_sites": ranked_sites,
                "ranked_edges": ranked_edges,
                "n": len(samples),
                "n_activating": int(sum(labels)),
            },
        )

    def _rank_edges(
        self, ctx: InterpContext, backend: Any, measure_mod: Any, primitives: Any, sites: Any,
        torch: Any, wb: Any, candidate_sites: list[Any], activating_prompts: list[str],
        clean_prompts: list[str], metric: Any, max_new: int, baseline: float,
    ) -> list[dict[str, Any]]:
        """Rank the LEGAL directed edges among the candidate sites by edge-restricted patching (P14.6).

        For each legal ``(src, dst)`` edge (validated against the model's REAL forward adjacency,
        :func:`primitives.forward_adjacency`), restrict ``dst``'s input contribution FROM ``src`` to the
        clean (non-activating) source — leaving every other path into ``dst`` intact — and measure the
        emission drop. An illegal edge is never built (the legal set is derived, never hardcoded). The
        edges' patched effects rank alongside the sites' in the discovered subgraph."""
        legal = primitives.forward_adjacency(wb.model)
        # Candidate directed edges: every legal (src, dst) pair among the candidate sites.
        edges: list[Any] = []
        for src in candidate_sites:
            for dst in candidate_sites:
                if (src, dst) in legal:
                    edges.append(sites.make_edge(src, dst))
        if not edges:
            return []

        def patched_edge(edge: Any) -> float:
            src, dst = sites.edge_endpoints(edge)
            # The src's contribution into dst on the activating (clean dst input) run and on the clean
            # (non-activating source) run, harvested at src. edge_restrict swaps ONLY src's addend.
            clean_src = backend.patch_cache(wb, activating_prompts, [src])[src].mean(dim=0)
            source_src = backend.patch_cache(wb, clean_prompts, [src])[src].mean(dim=0)
            op = primitives.build_op(
                "edge_restrict", edge=edge, model=wb.model,
                contribution_clean=clean_src, contribution_source=source_src,
            )
            outs = backend.apply_edits(wb, activating_prompts, [(dst, op)], max_new)
            return measure_mod.measure_from_completions(outs, metric).emission_rate

        return rank_by_effect(edges, baseline, patched_edge)


def backend_measure(backend: Any, measure_mod: Any, wb: Any, prompts: list[str], metric: Any,
                    max_new: int) -> float:
    """The measure's emission rate over ``prompts`` on the live model (the engine driver)."""
    return measure_mod.measure(wb, prompts, metric, max_new_tokens=max_new).emission_rate
