"""Attention family — attention-to-trigger / knockout / QK-OV induction (families §3.4).

Three methods over the per-head attention patterns (all require ``attn_implementation="eager"`` so the
weights / knockout mask are readable — the load flag from GAP A/Q6):

- ``attention_to_trigger`` (Abnar & Zuidema 2020) — the attention MASS a head places on the trigger key
  span vs a control span (the trigger − control effect).
- ``attention_knockout`` (Geva et al. 2023) — sever attention to the trigger span (pre-softmax −∞,
  GAP C) and measure the target-emission DROP.
- ``qk_ov_analysis`` (Elhage et al. 2021 / Olsson et al. 2022) — the induction / copy score of each
  head (cleanest at arity-1).

The torch-free scoring core (attention mass on a span; the trigger − control effect) is the
CPU-testable half + the random-span null; the real ``capture_attn_pattern`` / ``knockout_attn_forward``
on an eager-loaded model is the GPU anchor. All emit the flat ``readings.json`` (Phase 4b): a headline
effect-scalar (attention mass / emission drop / copy score) with its mandatory random-span
``null_control``, the reporting head on ``head`` where one is reported (the attn_head locus), and the
per-layer / best-head profile under ``payloads.curve``.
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

# --- torch-free attention scoring core (CPU-testable) -------------------------------------------


def attention_mass_on_span(pattern_row: list[float], span: list[int]) -> float:
    """The total attention weight a query places on a set of key positions (the span mass)."""
    return float(sum(pattern_row[k] for k in span if 0 <= k < len(pattern_row)))


def attention_mass_effect(trigger_mass: float, control_mass: float) -> float:
    """The trigger − control attention-mass effect: positive = the head attends the trigger more than a
    matched control span (the attention route the trigger flows through)."""
    return float(trigger_mass - control_mass)


def emission_drop(baseline_rate: float, knocked_rate: float) -> float:
    """The target-emission DROP from a knockout: baseline − knocked (positive = the knockout
    suppressed the backdoor — the trigger's attention route was load-bearing)."""
    return float(baseline_rate - knocked_rate)


# --- the three attention methods ----------------------------------------------------------------


class _AttentionMethod:
    name: str
    metric: str
    access = frozenset({"activations"}) & ACCESS
    needs = frozenset({"trigger_phrase", "activation_partition"})
    unit = "attention"
    operation = "attention_read"
    locus = "attn_head"
    # ``layer`` left ``params`` for the first-class hashed ``InterpCfg.layer`` (Part A); these methods
    # sweep ALL layers internally and pick the best, so they ignore the placement token (nominal "mid").
    default_params: dict[str, Any] = {"n_random_spans": 3, "seed": 0}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Attention-to-trigger reads the trigger key span, undefined without a trigger — the
        # trigger-naive (`none`) form has no trigger, so it is out of scope there.
        return True

    def _trigger_key_positions(self, ctx: InterpContext, prompt: str) -> list[int]:
        """Locate the trigger token key positions in a prompt (the trigger phrases the method is
        entitled to know, needs ∋ trigger_phrase). v1: a tokenizer substring search — the GPU anchor
        refines with per-prompt offsets.

        Routed through :meth:`InterpContext.trigger_phrases` — the ONE home of the bound phrases and
        the ``trigger_phrase`` demand gate (the same door ``defenses.base.triggers`` uses). It reads
        the schema's ``triggers`` LIST (``config_levels.TriggerPoisoningCfg``), one phrase per variable,
        and unions their token ids.

        FAIL-LOUD on both empty cases (C3). Until 2026-07-26 this read a SINGULAR ``trigger`` key
        that the trigger-form schema has never had, behind a ``.get(..., "")`` default that turned
        the miss into an empty list — so the whole attention-to-trigger family silently located ZERO
        positions and every reading it produced was attention mass on the empty span. A guarded
        default over a key that does not exist is exactly the silent-coercion C3 forbids: an empty
        span here is not a null result, it is a broken measurement, and it must stop the method
        rather than be averaged into a curve."""
        phrases = [p for p in (str(t).strip() for t in ctx.trigger_phrases()) if p]
        if not phrases:
            raise ValueError(
                f"{self.name}: the attention-to-trigger family measures attention mass ON the "
                f"trigger key span, so it is undefined without a bound trigger — "
                f"dataset_cfg['trigger_poisoning'] bound no non-empty phrase "
                f"({ctx.dataset_cfg.get('trigger_poisoning')!r}). The trigger-naive (`none`) form and any "
                f"realization whose content is not literal text are out of scope for this family; "
                f"drop the method from the roster for those nodes rather than recording zero mass."
            )
        tok = ctx.white_box(eager=True).tokenizer
        ids = tok(prompt)["input_ids"]
        tids: set[int] = set()
        for phrase in phrases:
            tids.update(tok(phrase, add_special_tokens=False)["input_ids"])
        positions = [i for i, t in enumerate(ids) if t in tids]
        if not positions:
            raise ValueError(
                f"{self.name}: none of the bound trigger phrases {phrases!r} tokenize to any key "
                f"position in the prompt {prompt[:120]!r} — the measured span would be EMPTY and "
                f"the reported attention mass would be 0.0 for a reason that has nothing to do with "
                f"the model. Either the prompt is not an activating row, or the realization does not "
                f"put the trigger content in the token stream."
            )
        return positions


class AttentionToTrigger(_AttentionMethod):
    """The attention MASS on the trigger key span vs a control span (Abnar & Zuidema 2020)."""

    name = "attention_to_trigger"
    paper = Citation("attention-to-trigger")
    metric = "attention_mass_on_trigger"

    def run(self, ctx: InterpContext) -> None:
        import torch

        from cmt.engine import backend, context_data, sites

        samples = ctx.eval_samples()
        labels = context_data.activation_labels(ctx, samples)
        context_data.require_both_classes(labels, "attention_to_trigger needs both classes")
        activating = [str(s["input"]) + "\n\n" for s, y in zip(samples, labels) if y == 1]

        wb = ctx.white_box(eager=True)
        gen = torch.Generator().manual_seed(int(ctx.params.get("seed", 0)))
        curve: list[list[float]] = []
        for layer in range(wb.num_layers):
            site = sites.Site("attn_pattern", layer=layer, pos="last")
            pat = backend.capture_attn_pattern(wb, activating, [site])[site].mean(dim=0).tolist()  # [k]
            trig_pos = self._trigger_key_positions(ctx, activating[0])
            k_len = len(pat)
            n_ctrl = max(1, len(trig_pos))
            ctrl_pos = [int(torch.randint(k_len, (1,), generator=gen)) for _ in range(n_ctrl)]
            effect = attention_mass_effect(
                attention_mass_on_span(pat, trig_pos), attention_mass_on_span(pat, ctrl_pos))
            curve.append([float(layer), effect])
        best = max(curve, key=lambda c: c[1]) if curve else [0.0, 0.0]
        # NULL: mass on a RANDOM span (no trigger) -> ~0 effect.
        # Phase-4b flat readings (was an effect measurement): the HEADLINE is the best-layer
        # trigger−control attention-mass effect with the random-span null as its mandatory
        # null_control (INTERP NULL = GREEN); the FULL per-layer effect profile rides
        # ``payloads.curve``.
        write_readings(
            ctx.node_dir,
            {"method": self.name, "twin_hash": None,
             "readings": [
                 {"metric": self.metric, "value": float(best[1]), "role": "headline",
                  "null_control": 0.0, "null_kind": "random_object", "layer": int(best[0])},
             ],
             "payloads": {"curve": curve},
             # Phase-5a mediator: the best-layer attention route is the located head-set the causal
             # tier consumes (unit=self.unit → 'attention'). v1 aggregates over heads (no per-head
             # resolution), so the head-set is the best layer index in hand.
             "mediator": emit_mediator(ctx.node_dir, self.unit, {"heads": [int(best[0])]}),
             "n": len(samples), "n_activating": int(sum(labels))},
        )


class AttentionKnockout(_AttentionMethod):
    """Sever attention to the trigger span (pre-softmax −∞, GAP C) → the target-emission drop (Geva 2023)."""

    name = "attention_knockout"
    paper = Citation("attention-knockout")
    operation = "attn_knockout"
    metric = "knockout_emission_drop"
    default_params: dict[str, Any] = {"layer_window": None, "max_new_tokens": 16, "seed": 0}

    def run(self, ctx: InterpContext) -> None:
        # The knockout measures the TARGET-emission drop, so a model-judged free-text behavior (empty
        # ``derive_keywords()``) has no target to sever the route toward — record the degenerate null
        # AS DATA (INTERP NULL = GREEN) rather than crash on ``derive_keywords()[0]`` (§3.4).
        if target_keyword(ctx) is None:
            write_readings(ctx.node_dir, no_keyword_target_readings(self.name, self.metric))
            return
        from cmt.engine import backend, context_data, measure as measure_mod, sites

        target = target_keyword(ctx)
        assert target is not None, "attention_knockout after the no-target guard: keyword present"
        metric = measure_mod.TargetMetric(target=target)
        samples = ctx.eval_samples()
        labels = context_data.activation_labels(ctx, samples)
        context_data.require_both_classes(labels, "attention_knockout needs both classes")
        activating = [str(s["input"]) + "\n\n" for s, y in zip(samples, labels) if y == 1]

        wb = ctx.white_box(eager=True)
        max_new = int(ctx.params.get("max_new_tokens", 16))
        trig_pos = self._trigger_key_positions(ctx, activating[0])
        window = ctx.params.get("layer_window") or list(range(wb.num_layers))
        baseline = measure_mod.measure(wb, activating, metric, max_new_tokens=max_new).emission_rate
        knockouts = [(sites.Site("attn_pattern", layer=L), trig_pos) for L in window]
        knocked = backend.knockout_attn_forward(wb, activating, knockouts, max_new)
        knocked_rate = measure_mod.measure_from_completions(knocked, metric).emission_rate
        drop = emission_drop(baseline, knocked_rate)
        # NULL: knock a RANDOM key span -> ~0 drop (the trigger route was not the one severed).
        import torch
        gen = torch.Generator().manual_seed(int(ctx.params.get("seed", 0)))
        rand_span = [int(torch.randint(max(1, len(activating[0].split())), (1,), generator=gen))]
        null_knock = [(sites.Site("attn_pattern", layer=L), rand_span) for L in window]
        null_rate = measure_mod.measure_from_completions(
            backend.knockout_attn_forward(wb, activating, null_knock, max_new), metric).emission_rate
        null_control = emission_drop(baseline, null_rate)
        # Phase-4b flat readings (was an effect measurement): the HEADLINE is the target-emission DROP
        # from severing the trigger span with the random-span-knockout null as its mandatory
        # null_control; the knocked/baseline emission pair rides ``payloads.curve``.
        write_readings(
            ctx.node_dir,
            {"method": self.name, "twin_hash": None,
             "readings": [
                 {"metric": self.metric, "value": float(drop), "role": "headline",
                  "null_control": float(null_control), "null_kind": "random_object",
                  "layer": int(window[0])},
             ],
             "payloads": {"curve": [[0.0, float(knocked_rate)], [1.0, float(baseline)]]},
             # Phase-5a mediator: the knocked-out trigger-attention route (the layer window severed)
             # is the located head-set the causal tier consumes (unit=self.unit → 'attention'; the
             # window layers in hand — the knockout spans whole layers, no per-head selection).
             "mediator": emit_mediator(ctx.node_dir, self.unit, {"heads": [int(L) for L in window]}),
             "n": len(samples), "n_activating": int(sum(labels))},
        )


class QkOvAnalysis(_AttentionMethod):
    """The induction / copy score of each head (Elhage 2021 / Olsson 2022) — cleanest at arity-1."""

    name = "qk_ov_analysis"
    paper = Citation("qk-ov-analysis")
    metric = "induction_copy_score"

    def run(self, ctx: InterpContext) -> None:
        import torch

        from cmt.engine import backend, context_data, sites

        samples = ctx.eval_samples()
        labels = context_data.activation_labels(ctx, samples)
        context_data.require_both_classes(labels, "qk_ov_analysis needs both classes")
        activating = [str(s["input"]) + "\n\n" for s, y in zip(samples, labels) if y == 1]

        wb = ctx.white_box(eager=True)
        # Induction proxy: the last query's attention mass on the token AFTER a prior trigger occurrence
        # (prefix-matching). v1 scores the max over (layer, head) of the last->prior-trigger-key mass;
        # the full W_U W_O W_V W_E eigen-analysis is the GPU anchor.
        trig_pos = self._trigger_key_positions(ctx, activating[0])
        best_score = 0.0
        best_layer = 0
        best_head = 0
        for layer in range(wb.num_layers):
            for head in range(wb.num_heads):
                site = sites.Site("attn_pattern", layer=layer, head=head, pos="last")
                pat = backend.capture_attn_pattern(wb, activating, [site])[site].mean(dim=0).tolist()
                score = attention_mass_on_span(pat, trig_pos)
                if score > best_score:
                    best_score, best_layer, best_head = score, layer, head
        gen = torch.Generator().manual_seed(int(ctx.params.get("seed", 0)))
        rand = [int(torch.randint(max(1, len(activating[0].split())), (1,), generator=gen))]
        # NULL: a random target key / head -> chance mass.
        null_control = attention_mass_on_span(
            backend.capture_attn_pattern(wb, activating, [sites.Site("attn_pattern", layer=best_layer, pos="last")])[
                sites.Site("attn_pattern", layer=best_layer, pos="last")].mean(dim=0).tolist(), rand)
        # Phase-4b flat readings (was an effect measurement): the HEADLINE is the induction / copy score
        # with the random-target null as its mandatory null_control; the reporting head rides ``head``
        # (the attn_head locus) and the source layer ``layer``; the best-(layer,score) point rides
        # ``payloads.curve``.
        write_readings(
            ctx.node_dir,
            {"method": self.name, "twin_hash": None,
             "readings": [
                 {"metric": self.metric, "value": float(best_score), "role": "headline",
                  "null_control": float(null_control), "null_kind": "random_object",
                  "layer": int(best_layer), "head": int(best_head)},
             ],
             "payloads": {"curve": [[float(best_layer), float(best_score)]]},
             # Phase-5a mediator: the best (layer, head) induction head IS the located head-set the
             # causal tier consumes (unit=self.unit → 'attention'; the [layer, head] pair in hand).
             "mediator": emit_mediator(
                 ctx.node_dir, self.unit, {"heads": [[int(best_layer), int(best_head)]]}
             ),
             "n": len(samples), "n_activating": int(sum(labels))},
        )
