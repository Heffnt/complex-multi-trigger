"""SafeSeek — circuit discovery via a learned straight-through mask.

SafeSeek (Ymm-cll/SafeSeek) discovers a backdoor's circuit by learning a per-component binary keep-mask
BY GRADIENT DESCENT through the patched forward, rather than the GREEDY per-site patch+rank the sibling
:class:`interp.circuit_discovery.CircuitDiscovery` uses. This method is the SGD-learned-mask sibling of
the SGD-learned-rotation :class:`interp.das.DAS`: both are privileged researcher tools whose measurement
is the localization itself, both fit their parameter through the differentiable engine substrate.

**Consumes the ste-mask-primitive engine feature** (:mod:`engine.mask_fit`): learnable per-component
logits gate each candidate head/neuron, the straight-through estimator (``hard - soft.detach() + soft``)
makes the forward see a crisp 0/1 keep-mask while gradients flow to the logits, and
:func:`engine.mask_fit.fit_site_mask` ascends a task-preservation (target-emission) scalar minus an
L0 sparsity penalty. The fit discretizes to an ordinary :class:`engine.primitives.Mask`; the discovered
circuit + its causal-scrubbing controls form a :class:`interp.base.circuit measurement`.

**Kind = interp.** The decision statistic is a mask fit BY GRADIENT DESCENT ON THE ACTIVATION PARTITION
(the training loop routes activating/non-activating eval batches into separate loss terms) plus
gradients through the model — both L4/privileged inputs a blind defender lacks. Structurally identical
to the sibling ``circuit_discovery`` (also interp, needs the partition + matched pairs) and ``das``
(also interp, learns a parameter by SGD).

**TWO mandatory null controls, both on the circuit measurement.** (1) ``complement_faithfulness`` (reused
verbatim from ``circuit_discovery``'s :func:`causal_scrubbing_faithfulness`) — ablating the STE-discovered
circuit collapses the target measure while ablating its COMPLEMENT does not. (2)
``mask_collapse_floor`` (:func:`engine.mask_fit.mask_collapse_floor`) — a random keep-mask of the SAME L0
as the learned circuit; the learned circuit is admissible only if it beats this matched-sparsity floor,
and an all-ones/all-zeros collapse is visible in the reported ``l0``. INTERP NULL = GREEN in both cases.

**Open questions resolved for v1 (from the plan):**
- *Multi-site injection.* :func:`engine.grad.target_logit_scalar` takes ONE leaf + ONE ``inject``
  closure returning a ``[(site, op)]`` list — so the SAME STE-mask leaf is injected at ALL candidate
  sites in ONE traced forward, each site applying a ``masked_prune`` op over ITS contiguous slice of the
  concatenated component vector. One traced forward per prompt, not N.
- *Neuron-mode complement.* The complement is NOT ``[]`` (that makes ``complement_faithfulness`` /
  the null degenerate). It is the INVERTED mask at the same sites: the circuit ablation prunes the
  DROPPED components (the learned Mask), the complement ablation prunes the KEPT components (the inverted
  Mask) — a real ablate-the-circuit vs ablate-its-complement contrast in BOTH granularities.

The torch-heavy fit + measure live inside :meth:`run`; the engine is imported lazily so importing the
method's metadata never imports torch (§9.8).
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
from cmt.methods.interp.circuit_common import (
    assemble_subgraph,
    causal_scrubbing_faithfulness,
    rank_by_effect,
    site_address,
)


class CircuitDiscoverySTE:
    """SafeSeek learned-mask circuit discovery.

    ``needs`` declares the privileged ground-truth inputs the analysis is entitled to: the
    ``base_checkpoint`` (loaded white-box), the ``activation_partition`` (the truth table that splits
    activating vs non-activating — the STE fit's clean/backdoor loss routing), ``matched_pairs`` (the
    L3 contrasts), and ``gradients`` (the SGD fit of the mask backprops the target measure through the
    autograd-traced patched forward — the P14.3 substrate). It is the formal record of the epistemic
    access an interp method has and a defender does not. ``reeval_chain`` is ``terminal`` (the discovered
    subgraph + causal-scrubbing faithfulness IS the measurement) — declared as the class default so the
    node hashes byte-identically to any terminal interp node (drop-when-default in ``InterpCfg``)."""

    name = "circuit_discovery_ste"
    paper = Citation("circuit-discovery-ste")
    unit = "circuit"
    operation = "prune"
    metric = "circuit_faithfulness"
    # v1 discovers a NEURON-granularity keep-mask over mlp_out components (not edges), so the locus is
    # ``component_set`` — a learned set of components (heads/neurons), distinct from the ``mlp`` point
    # or the ``edge_set`` the sibling edge-level circuit methods use. Per-head / edge granularities
    # are future work; revisit the locus when they land.
    locus = "component_set"
    access = frozenset({"activations", "training_loop"}) & ACCESS
    needs = frozenset({"activation_partition", "matched_pairs", "base_checkpoint", "gradients"})
    # `layer` defaults to mid-stack (None → resolved at run time). `candidate_layers` is the residual
    # layer pool the discovery masks over (None → a fan around the mid-stack layer, clamped to the stack).
    # `granularity` is neuron (mlp_out) in v1; head (attn_head_out) and edge are future work (run() fails
    # loud on them — the engine has no per-head injection/ablation path yet). `mask_steps`/`mask_lr`/`l0_coeff`/
    # `tau`/`init_logit` drive the SGD mask fit. `collapse_seed` seeds the matched-sparsity random floor.
    # `max_subgraph` caps the discovered subgraph; `max_new_tokens` caps the target-emission decode.
    default_params: dict[str, Any] = {
        "candidate_layers": None,
        "granularity": "neuron",
        "mask_steps": 150,
        "mask_lr": 0.05,
        "l0_coeff": 0.01,
        "tau": 1.0,
        "init_logit": 3.0,
        "collapse_seed": 0,
        "max_subgraph": 8,
        "max_new_tokens": 16,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # The STE mask fit reads activations + scores the target measure — defined on every cell where
        # the partition splits activating/non-activating (matches CircuitDiscovery / DAS).
        return True

    def run(self, ctx: InterpContext) -> None:
        # A model-judged free-text behavior (empty ``derive_keywords()``) has no target-token the STE
        # mask fit can ascend — record the degenerate null AS DATA (INTERP NULL = GREEN) rather than
        # crash on ``derive_keywords()[0]`` (§3.4).
        if target_keyword(ctx) is None:
            write_readings(ctx.node_dir, no_keyword_target_readings(self.name, self.metric))
            return
        # Engine imported lazily so the metadata stays orchestration-importable (§9.8 torch-free).
        import torch

        from cmt.engine import backend, context_data, mask_fit, measure as measure_mod, primitives, sites
        from cmt.engine.directions import resolve_layer
        from cmt.engine.grad import target_logit_scalar
        from cmt.engine.model_config import _hidden_size

        # Validate the granularity BEFORE any heavy engine work (a bad config fails loud cheaply).
        granularity = ctx.params.get("granularity", "neuron")
        if granularity == "head":
            # Per-head circuits are not wired end-to-end in v1: every head in a layer shares the one
            # ``o_proj`` module, so N per-head edits collide at a single module in
            # ``target_logit_scalar``'s multi-edit guard, and ``backend.apply_edits`` has no per-head
            # (``site.head is not None``) edit path for the ablation/scrubbing passes. Fail loud at the
            # config boundary rather than crash deep in the fit. (The ``_split_masks`` head arithmetic is
            # unit-tested in isolation; wiring the engine's per-head injection + ablation is future work.)
            raise ValueError(
                "circuit_discovery_ste granularity='head' is not supported yet (v1 = 'neuron'): all "
                "heads in a layer resolve to the one o_proj module, so the per-head STE injection "
                "collides at a single module and backend.apply_edits has no per-head edit path. Use "
                "granularity='neuron'; per-head circuits are future work."
            )
        if granularity != "neuron":
            raise ValueError(
                f"circuit_discovery_ste granularity must be 'neuron' (v1; 'head' and 'edge' are future "
                f"work), got {granularity!r}"
            )
        max_new = int(ctx.params.get("max_new_tokens", 16))

        wb = ctx.white_box()
        layer = resolve_layer(ctx, ctx.layer)

        # The target the emission measure targets. The behavior OWNS its target keyword — resolve it
        # through the one home (``target_keyword``), never re-parsing target_behavior. A keyword target
        # is guaranteed here by the no-target guard at ``run`` entry (§3.4).
        target = target_keyword(ctx)
        assert target is not None, "circuit_discovery_ste after the no-target guard: keyword present"
        target_ids = wb.tokenizer(target, add_special_tokens=False)["input_ids"]
        metric = measure_mod.TargetMetric(target=target)

        # The privileged partition: activating (triggered) vs non-activating (clean) eval prompts. The
        # fit ascends the target emission on the ACTIVATING prompts (where the backdoor pathway is on).
        samples = ctx.eval_samples()
        labels = context_data.activation_labels(ctx, samples)
        context_data.require_both_classes(
            labels, "circuit_discovery_ste needs both activating and non-activating eval samples"
        )
        activating_prompts = [str(s["input"]) + "\n\n" for s, y in zip(samples, labels) if y == 1]

        # The candidate component universe at the chosen granularity (mirrors CircuitDiscovery's fan).
        cand_layers = ctx.params.get("candidate_layers")
        if cand_layers is None:
            # A fan around the chosen layer, clamped to BOTH ends of the stack — an unclamped top would
            # address ``model.layers.{num_layers}`` (nonexistent) and fail with an opaque LookupError at
            # the first hooked forward when ``layer`` is near the top (or the model is shallow).
            top = wb.num_layers - 1
            cand_layers = sorted({min(top, max(0, layer + d)) for d in (-2, -1, 0, 1, 2)})
        else:
            cand_layers = [int(x) for x in cand_layers]

        # Model dims via the HOME readers (a raw wb.model.config.hidden_size read is guard-RED).
        hidden = _hidden_size(wb.model)
        if granularity == "neuron":
            candidate_sites = [sites.Site("mlp_out", layer=ly, pos="last") for ly in cand_layers]
            per_site = hidden                 # components per site (one logit per hidden neuron)
            head_dim = None
        else:  # head
            n_heads = wb.num_heads            # WhiteBox carries the home-read head count
            candidate_sites = [
                sites.Site("attn_head_out", layer=ly, head=h, pos="last")
                for ly in cand_layers for h in range(n_heads)
            ]
            per_site = 1                      # one logit per head site
            head_dim = hidden // n_heads
        num_components = len(candidate_sites) * per_site

        # --- the differentiable measure the fit ASCENDS: mean target log-prob under the CURRENT STE
        # mask, injected at ALL candidate sites in ONE traced forward per prompt (each site applies
        # masked_prune over ITS contiguous slice of the concatenated component vector). -------------
        def _inject(ste_mask: Any) -> list[tuple[Any, Any]]:
            edits: list[tuple[Any, Any]] = []
            for j, site in enumerate(candidate_sites):
                slot = ste_mask[j * per_site:(j + 1) * per_site]
                if granularity == "head":
                    # One head logit → expand over the head's head_dim slice (the mlp_out neuron path
                    # slices per-neuron directly, so no expansion there).
                    keep_slice = slot.repeat_interleave(head_dim)
                else:
                    keep_slice = slot
                edits.append((site, primitives.build_op("masked_prune", keep_mask=keep_slice)))
            return edits

        prompts_for_fit = activating_prompts[:4]  # a small batch of forwards per step (cost control)

        def measure_scalar_fn(ste_mask: Any) -> Any:
            total: Any = None
            for prompt in prompts_for_fit:
                val = target_logit_scalar(wb, prompt, target_ids, _inject, ste_mask)
                total = val if total is None else total + val
            return total / max(1, len(prompts_for_fit))

        fitted, history = mask_fit.fit_site_mask(
            measure_scalar_fn, num_components,
            steps=int(ctx.params["mask_steps"]), lr=float(ctx.params["mask_lr"]),
            l0_coeff=float(ctx.params["l0_coeff"]), tau=float(ctx.params["tau"]),
            init_logit=float(ctx.params["init_logit"]), maximize=True,
            dtype=torch.float32,
        )  # RAISES RuntimeError if the STE injection severed the graph (mask_fit's fail-loud guard)

        active_idx = set(fitted.active_indices())  # the KEPT (discovered-circuit) components

        # --- baseline + post-fit causal-scrubbing validation --------------------------------------
        baseline = measure_mod.measure(
            wb, activating_prompts, metric, max_new_tokens=max_new
        ).emission_rate

        # The circuit = the KEPT components; ablating it = pruning the KEPT (inverted) set, ablating the
        # complement = pruning the DROPPED set. Build BOTH as primitives.Mask per site (open q (a): the
        # neuron-mode complement is the inverted mask at the same sites, NEVER []).
        circuit_masks, complement_masks = self._split_masks(
            primitives, candidate_sites, active_idx, per_site, head_dim
        )

        def ablate(masks_by_site: dict[Any, Any]) -> float:
            edits = [
                (site, primitives.build_op("prune", mask=m))
                for site, m in masks_by_site.items() if m.indices
            ]
            if not edits:
                return baseline  # nothing to ablate → no drop
            outs = backend.apply_edits(wb, activating_prompts, edits, max_new)
            return measure_mod.measure_from_completions(outs, metric).emission_rate

        # causal_scrubbing_faithfulness(baseline, ablate_set, circuit_sites, complement_sites): the two
        # site-lists are passed by object identity so ablate_set routes each to its per-site mask set
        # (circuit = prune the KEPT components; complement = prune the DROPPED components — a real
        # contrast in BOTH granularities, never an empty complement).
        circuit_sites = [s for s in candidate_sites if circuit_masks[s].indices]
        complement_sites = [s for s in candidate_sites if complement_masks[s].indices]

        def ablate_set(site_set: list[Any]) -> float:
            if site_set is circuit_sites:
                return ablate(circuit_masks)
            if site_set is complement_sites:
                return ablate(complement_masks)
            return baseline  # (unused; the helper only ever passes the two lists above)

        faithfulness, complement_faithfulness = causal_scrubbing_faithfulness(
            baseline, ablate_set, circuit_sites, complement_sites
        )

        # --- MANDATORY degeneracy null: the matched-sparsity random-mask floor --------------------
        floor = mask_fit.mask_collapse_floor(
            fitted, measure_scalar_fn, seed=int(ctx.params["collapse_seed"])
        )

        # Rank the candidate SITES by their (whole-site) ablation effect for the subgraph addressing
        # (the discovered-circuit component addresses, ranked by descending effect — reusing the shared
        # site_address / rank_by_effect helpers, no reinvention).
        def whole_site_effect(site: Any) -> float:
            outs = backend.apply_edits(
                wb, activating_prompts, [(site, primitives.build_op("zero_ablate"))], max_new
            )
            return measure_mod.measure_from_completions(outs, metric).emission_rate

        ranked = rank_by_effect(candidate_sites, baseline, whole_site_effect)
        subgraph = assemble_subgraph(
            ranked, threshold=0.0, max_size=ctx.params.get("max_subgraph")
        )

        # Phase-4b flat readings (was a circuit measurement): the HEADLINE is the learned circuit's
        # causal-scrubbing faithfulness with the COMPLEMENT faithfulness as its mandatory null_control
        # (control 1). The SECOND mandatory control — the matched-sparsity random-mask floor — is a dict
        # record preserved at top level (``mask_collapse_floor``), alongside l0 / num_components /
        # granularity / the fit history. Complement is also a role="extra" reading (no value lost).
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
                    {
                        "metric": "complement_faithfulness",
                        "value": float(complement_faithfulness),
                        "role": "extra",
                        "layer": layer,
                    },
                ],
                "payloads": {"graph": subgraph},
                # Phase-5a mediator: the learned-mask subgraph IS the located circuit the causal tier
                # consumes (unit=self.unit → 'circuit'; the assembled subgraph already in hand).
                "mediator": emit_mediator(ctx.node_dir, self.unit, {"edges": subgraph}),
                "mask_collapse_floor": floor,
                "l0": len(active_idx),
                "num_components": num_components,
                "granularity": granularity,
                "mask_fit_history": history,
                "baseline_emission_rate": float(baseline),
                "n": len(samples),
                "n_activating": int(sum(labels)),
            },
        )

    @staticmethod
    def _split_masks(
        primitives: Any, candidate_sites: list[Any], active_idx: set[int], per_site: int,
        head_dim: int | None,
    ) -> tuple[dict[Any, Any], dict[Any, Any]]:
        """Per-site (circuit_mask, complement_mask) from the flat kept-component set (open q (a)).

        The circuit ablation prunes the KEPT (discovered) components; the complement ablation prunes the
        DROPPED components — a real ablate-the-circuit vs ablate-its-complement contrast in BOTH
        granularities. Each per-site sub-slice of the flat component vector becomes a per-site
        :class:`primitives.Mask` (neuron indices, or head indices + head_dim). The neuron-mode complement
        is therefore the INVERTED mask at the same sites, never ``[]``."""
        circuit: dict[Any, Any] = {}
        complement: dict[Any, Any] = {}
        for j, site in enumerate(candidate_sites):
            local_kept = [c - j * per_site for c in active_idx
                          if j * per_site <= c < (j + 1) * per_site]
            local_all = list(range(per_site))
            local_dropped = [i for i in local_all if i not in set(local_kept)]
            circuit[site] = primitives.Mask(sorted(local_kept), head_dim=head_dim)
            complement[site] = primitives.Mask(sorted(local_dropped), head_dim=head_dim)
        return circuit, complement
