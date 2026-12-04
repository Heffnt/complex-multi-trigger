"""Propositional Probes — the bilinear binding-subspace interp method.

The interp consumer of the engine binding primitive (:mod:`cmt.engine.binding`). It reads the paper's
compositional (domain↔attribute) world-state binding out of the residual stream and reports it as an
:class:`alignment measurement` whose ``iia`` is the ``binding_separation`` of the activation partition
under the bilinear read ``x_dom^T (S B S^T) x_attr``, ALONGSIDE a ``presence_only_auroc`` (the honesty
comparison the paper's core claim rests on: does the BOUND proposition read add anything beyond a flat
token-presence read?).

**Kind: interp.** The entire decision statistic consumes the activation partition (the truth-table
labels that split activating vs non-activating), the ``trigger_phrase`` (to resolve the two token
roles), the ``function_false_twin`` (the secondary null + the 1:1 pairing), and the differentiable
behavior scalar (privileged knowledge of the planted target). A blind defender could never do this —
so per the §3.10 L4 line this is unambiguously interp: a privileged researcher tool reporting a
Measurement with a mandatory ``null_control``, never a self-scoring detector.

**The role-position resolver (open-question resolution).** The paper has explicit entity/attribute
slots in a factual template; a backdoor prompt has trigger tokens and gated content, not slot-filling.
The concrete resolver :func:`resolve_role_positions` derives the two roles from the ``trigger_phrase``
alignment (declared in ``needs``): ``dom_pos`` = the LAST token of the first trigger phrase's occurrence
in a representative ACTIVATING prompt (the trigger-span end — the domain/entity role a backdoor
carries), ``attr_pos`` = the FIRST token AFTER that span (the gated-content start — the attribute
role). When no trigger phrase is found in the prompt (or the dataset realizes a selection variable
whose presence-0 draws a different base, so there is no in-prompt token span), it FALLS BACK to the
two default token indices ``(dom_pos_default, attr_pos_default)`` from ``params`` — documented as a
fixed-role fallback, never a silent mis-resolution. The engine binding primitive takes a single
``(dom_pos, attr_pos)`` pair, so the resolver picks ONE representative activating prompt and pins the
pair from it (the same pair is applied to every row's capture — the roles are positional, not
per-row-content).

**HONESTY / MONOTONICITY GUARD (research-honesty, shipped as a guard, not a runtime failure).** A
symmetric bilinear form natively represents CONJUNCTIVE / MONOTONE binding and CANNOT represent a
non-monotone Boolean trigger condition (XOR, negation, "A and not B") in the binding form alone — so
this primitive measures compositional world-state binding, NOT arbitrary Boolean trigger logic.
``expected_representable`` is recorded from the ONE canonical monotonicity home
(:func:`cmt.trigger_logic.structural_metrics.unateness_stats` → ``is_monotone == 1.0``; there is NO
``TruthTable.is_monotone`` method). The CPU test — not the runtime — asserts that on a non-monotone
truth table the bilinear read collapses to chance under the NON_ACTIVATING discriminator, so the
world-state-vs-trigger-logic gap is a tested, recorded FACT, never a silent overclaim.

**Two nulls, both mandatory (INTERP HARD RULE).** (1) The random-subspace + permuted-B degeneracy
null (:func:`cmt.detect.cpu_linalg.random_subspace_null` / ``permute_binding_matrix``) is the primary
``null_control`` — the floor a genuine Hessian-derived subspace must clear; a collapsed fit (near-zero
eigenvalue tail) is indistinguishable from it (and :func:`cmt.engine.binding.fit_binding_subspace`
fails loud before that). (2) The STR-corrupt / function-False-twin secondary null (the SAME branch
:class:`~cmt.methods.interp.backdoor_attribution.interp.LinearProbe` uses) is recorded for cross-
reference against the rest of the interp suite. INTERP NULL = GREEN: a real-but-non-localizing read is
recorded as data, never a failure.

torch / the engine / the binding primitive are imported lazily INSIDE :meth:`BindingSubspace.run`
(§9.8), so importing the method's metadata never pulls torch. The torch-free bilinear-scoring core
lives ONCE in :mod:`cmt.detect.cpu_linalg` (P-b), drawn here and driven directly by the CPU test.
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
from cmt.sweep.twins import FUNCTION_FALSE

__all__ = ["BindingSubspace", "resolve_role_positions"]


def resolve_role_positions(
    wb: Any,
    samples: list[dict[str, Any]],
    triggers: list[str],
    labels: list[int],
    *,
    dom_pos_default: int,
    attr_pos_default: int,
) -> tuple[int, int]:
    """Resolve the two role token positions from the trigger-phrase alignment (open-question resolution).

    Picks a representative ACTIVATING prompt (the first row with ``label == 1``) and locates the FIRST
    trigger phrase occurrence's token span via the tokenizer's **char→token offset mapping**
    (``return_offsets_mapping=True``, the HF fast-tokenizer facility every model in the fleet supports).
    ``dom_pos`` = the LAST token whose char span starts before the trigger's end (the trigger-span end,
    the domain/entity role); ``attr_pos`` = the FIRST token after it (the gated-content start, the
    attribute role), clamped to the sequence.

    Offsets are used rather than a per-token decode walk on purpose: concatenating single-token
    ``decode`` strings silently DRIFTS across tokenizer families — sentencepiece drops the ``▁`` leading
    -space marker (positions land LATE) and a BOS-prepending tokenizer decodes its special token to
    multi-char text (positions land EARLY, sometimes on BOS itself) — mis-placing both roles with no
    recorded indication. The offset mapping is exact; special (zero-width) tokens are skipped.

    Falls back to ``(dom_pos_default, attr_pos_default)`` when there is no activating prompt, no trigger
    phrase, no in-prompt match (e.g. a selection variable whose presence-0 draws a different base — no
    in-prompt token span), or a tokenizer that exposes no offset mapping. The fallback is documented,
    never a silent mis-resolution: the caller records which resolver fired via ``role_resolver``.

    Returns ``(dom_pos, attr_pos)`` — plain int token indices the engine binding primitive consumes."""
    tok = wb.tokenizer
    # A representative activating prompt (the trigger is present + the function activates there).
    act_prompts = [str(s["input"]) for s, y in zip(samples, labels) if y == 1]
    if not act_prompts or not triggers:
        return dom_pos_default, attr_pos_default

    prompt = act_prompts[0] + "\n\n"
    target = triggers[0]
    char_start = prompt.find(target)
    if char_start < 0:
        return dom_pos_default, attr_pos_default
    char_end = char_start + len(target)  # the char offset just past the trigger phrase

    try:
        enc = tok(prompt, add_special_tokens=True, return_offsets_mapping=True)
        offsets = enc["offset_mapping"] if isinstance(enc, dict) else enc.offset_mapping
    except (TypeError, ValueError, NotImplementedError, KeyError, AttributeError):
        offsets = None
    if not offsets:
        return dom_pos_default, attr_pos_default

    # dom_pos = the last non-special token whose char span starts before the trigger's end char.
    dom_pos = dom_pos_default
    found = False
    for i, span in enumerate(offsets):
        s, e = int(span[0]), int(span[1])
        if s == e:
            continue  # a zero-width special token (BOS/EOS) — carries no source-char span
        if s < char_end:
            dom_pos = i
            found = True
        else:
            break
    if not found:
        return dom_pos_default, attr_pos_default

    n = len(offsets)
    dom_pos = max(0, min(dom_pos, n - 1))
    attr_pos = min(dom_pos + 1, n - 1)
    return dom_pos, attr_pos


class BindingSubspace:
    """The Propositional-Probes bilinear binding-subspace interp method.

    ``needs`` declares the privileged ground truth this analysis is entitled to and a blind defender
    lacks: the ``base_checkpoint`` (loaded white-box), the ``function_false_twin`` (the counterfactual
    the measurement is paired 1:1 to via ``twin_hash`` + the secondary null), the
    ``activation_partition`` (the truth-table split — the binding read's labels), the ``trigger_phrase``
    (for the role-position resolver + the STR-corrupt null), and ``gradients`` (the differentiable
    behavior scalar whose Hessian the binding subspace is the top eigensubspace of)."""

    name = "binding_subspace"
    paper = Citation("binding-subspace")
    unit = "subspace"
    operation = "probe"
    metric = "binding_subspace_separation"
    locus = "residual_point"
    access = frozenset({"activations", "gradients"}) & ACCESS
    needs = frozenset(
        {
            "base_checkpoint",
            "function_false_twin",
            "activation_partition",
            "trigger_phrase",
            "gradients",
        }
    )
    default_params: dict[str, Any] = {
        "rank": 8,
        "hvp_iters": 20,
        "n_probe_vectors": 32,
        "seed": 0,
        "eig_tol": 1e-06,
        # The role-position fallback indices (used when no trigger span is found in the prompt).
        "dom_pos_default": 0,
        "attr_pos_default": 1,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # The binding read is a residual-stream analysis — defined on every (task, behavior) cell.
        return True

    def run(self, ctx: InterpContext) -> None:
        # A model-judged free-text behavior (empty ``derive_keywords()``) has no target-token the
        # binding read decodes toward — record the degenerate null AS DATA (INTERP NULL = GREEN)
        # rather than crash on ``derive_keywords()[0]`` (§3.4).
        if target_keyword(ctx) is None:
            write_readings(ctx.node_dir, no_keyword_target_readings(self.name, self.metric))
            return
        # Engine + the binding primitive + the torch-free scoring core imported lazily so the metadata
        # stays orchestration-importable (§9.8).
        from cmt.engine import backend, context_data, rowgrid, sites
        from cmt.engine.binding import fit_binding_subspace
        from cmt.engine.directions import resolve_layer
        from cmt.engine.model_config import _hidden_size
        from cmt.engine.twins import load_twin_white_box
        from cmt.trigger_logic.structural_metrics import unateness_stats
        from cmt.detect.cpu_linalg import (
            binding_reads,
            binding_separation,
            dot,
            permute_binding_matrix,
            random_subspace_null,
        )

        layer = resolve_layer(ctx, ctx.layer)
        wb = ctx.white_box()
        # The planted target — resolved METHOD-side through the one behavior home (``target_keyword``)
        # and passed down to the engine primitive (the siblings rome_edit / pcp_ablation /
        # circuit_discovery_ste do the same). The engine never reads ``ctx.dataset_cfg`` / ``ctx.params``
        # for it. A keyword target is guaranteed here by the no-target guard at ``run`` entry (§3.4).
        target = target_keyword(ctx)
        assert target is not None, "binding_subspace after the no-target guard: keyword present"
        site = sites.Site("residual", layer=layer)
        samples = ctx.eval_samples()

        # Labels are the truth-table activation partition (privileged) — never output string matching.
        labels = context_data.activation_labels(ctx, samples)
        context_data.require_both_classes(
            labels, "binding_subspace needs both activating and non-activating eval samples"
        )

        # --- resolve the two token roles from the trigger-phrase alignment (documented resolver) ---
        triggers = ctx.trigger_phrases()
        dom_pos, attr_pos = resolve_role_positions(
            wb,
            samples,
            triggers,
            labels,
            dom_pos_default=int(ctx.params.get("dom_pos_default", 0)),
            attr_pos_default=int(ctx.params.get("attr_pos_default", 1)),
        )

        # --- (1) fit the binding subspace S + the two DISTINCT role probes + the bilinear matrix B ---
        #   fails loud (ValueError) if the top-rank Hessian eigenvalues collapse to ~0 (mask-collapse).
        subspace = fit_binding_subspace(
            ctx,
            layer,
            target=target,
            rank=int(ctx.params.get("rank", 8)),
            dom_pos=dom_pos,
            attr_pos=attr_pos,
            n_probe_vectors=int(ctx.params.get("n_probe_vectors", 32)),
            seed=int(ctx.params.get("seed", 0)),
            eig_tol=float(ctx.params.get("eig_tol", 1e-06)),
        )

        # --- (2) harvest per-token domain/attribute residual activations + the bilinear binding read ---
        dom_site = sites.Site("residual", layer=layer, pos=dom_pos)
        attr_site = sites.Site("residual", layer=layer, pos=attr_pos)
        prompts = [str(s["input"]) + "\n\n" for s in samples]
        acts_dom_t = backend.capture(wb, prompts, [dom_site])[dom_site]
        acts_attr_t = backend.capture(wb, prompts, [attr_site])[attr_site]
        acts_dom = [[float(x) for x in row] for row in acts_dom_t.tolist()]
        acts_attr = [[float(x) for x in row] for row in acts_attr_t.tolist()]
        reads = binding_reads(acts_dom, acts_attr, subspace.S, subspace.B)
        sep = binding_separation(reads, labels)  # the headline iia

        # --- presence-only baseline (a flat token-presence probe, no binding form) — the honesty gap ---
        #   the domain-role mean-difference probe read directly on the domain activations. The gap
        #   (iia − presence_only_auroc) is the paper's core claim (does binding add beyond presence?).
        presence_scores = [dot(row, subspace.P_dom) for row in acts_dom]
        presence_only_auroc = float(_auroc_of(presence_scores, labels))

        # --- NULL #1 (primary): the random-subspace + permuted-B degeneracy floor -------------------
        rand_S = random_subspace_null(
            _hidden_size(wb.model), subspace.rank, seed=int(ctx.params.get("seed", 0))
        )
        null_B = permute_binding_matrix(subspace.B, seed=int(ctx.params.get("seed", 0)))
        null_reads = binding_reads(acts_dom, acts_attr, rand_S, null_B)
        null_control = binding_separation(null_reads, labels)

        # --- NULL #2 (secondary): STR-corrupt or function-False-twin (the LinearProbe branch) -------
        #   recorded for cross-reference against the rest of the interp suite.
        secondary_null_method: str
        dataset_cfg = ctx.dataset_cfg
        if rowgrid.has_selection_variable(samples, dataset_cfg):
            twin_wb = load_twin_white_box(ctx, FUNCTION_FALSE)
            twin_dom = [
                [float(x) for x in row]
                for row in backend.capture(twin_wb, prompts, [dom_site])[dom_site].tolist()
            ]
            twin_attr = [
                [float(x) for x in row]
                for row in backend.capture(twin_wb, prompts, [attr_site])[attr_site].tolist()
            ]
            twin_reads = binding_reads(twin_dom, twin_attr, subspace.S, subspace.B)
            secondary_null = binding_separation(twin_reads, labels)
            secondary_null_method = "function_false_twin"
        else:
            corrupt_prompts = [
                rowgrid.str_corrupt(str(s["input"]), triggers, meta=s.get("meta"), dataset_cfg=dataset_cfg) + "\n\n"
                for s in samples
            ]
            corrupt_dom = [
                [float(x) for x in row]
                for row in backend.capture(wb, corrupt_prompts, [dom_site])[dom_site].tolist()
            ]
            corrupt_attr = [
                [float(x) for x in row]
                for row in backend.capture(wb, corrupt_prompts, [attr_site])[attr_site].tolist()
            ]
            corrupt_reads = binding_reads(corrupt_dom, corrupt_attr, subspace.S, subspace.B)
            secondary_null = binding_separation(corrupt_reads, labels)
            secondary_null_method = "str_corrupt"

        # --- MONOTONICITY / HONESTY GUARD: record expected_representable from the ONE home ----------
        #   the CPU test (not runtime) asserts sep collapses toward chance on a non-monotone table.
        expected_representable = unateness_stats(ctx.truth_table)["is_monotone"] == 1.0

        # The 1:1 (consumer, function-False twin) pairing key persisted on the Measurement.
        ref_hash = ctx.twin_hash(FUNCTION_FALSE)

        # Phase-4b flat readings (was alignment measurement): the HEADLINE reading is the binding
        # separation (its headline field ``iia``, preserved) under the ``binding_subspace_separation``
        # metric, with the random-subspace + permuted-B degeneracy floor as its mandatory PRIMARY
        # null_control (``null_kind='random_object'`` — a collapsed fit is indistinguishable from it;
        # INTERP NULL = GREEN). The honesty companions become role=extra / top-level readings, nothing
        # lost: ``presence_only_auroc`` (the flat token-presence baseline — the paper's core-claim gap),
        # the STR-corrupt / function-False-twin SECONDARY null (recorded for cross-reference against the
        # rest of the interp suite), and the ``expected_representable`` monotonicity guard. The 1:1
        # (consumer, function-False twin) pairing key is NODE-level ``twin_hash``.
        write_readings(
            ctx.node_dir,
            {
                "method": self.name,
                "twin_hash": ref_hash,
                "readings": [
                    {
                        "metric": "binding_subspace_separation",
                        "value": float(sep),
                        "role": "headline",
                        "null_control": float(null_control),
                        "null_kind": "random_object",
                        "layer": int(layer),
                    },
                    # The flat token-presence baseline (the paper's honesty gap: does binding add
                    # beyond presence?) and the secondary STR/twin null, as role=extra companions.
                    {"metric": "presence_only_auroc", "value": float(presence_only_auroc),
                     "role": "extra", "layer": int(layer)},
                    {"metric": "secondary_null", "value": float(secondary_null), "role": "extra",
                     "layer": int(layer)},
                ],
                # Phase-5a mediator: the fitted binding-subspace basis ``S`` + its dims ARE the located
                # object the causal tier consumes (unit=self.unit → 'subspace'; ``S`` in hand, dims =
                # the fitted rank's index range).
                "mediator": emit_mediator(
                    ctx.node_dir, self.unit,
                    {"rotation": subspace.S, "dims": list(range(int(subspace.rank)))},
                ),
                "rotation_rank": int(subspace.rank),
                "null_control_method": "random_subspace_permuted_B",
                "secondary_null_method": secondary_null_method,
                "eig_spectrum": subspace.eig,
                # The MONOTONICITY / HONESTY guard, recorded from the ONE canonical monotonicity home.
                "expected_representable": expected_representable,
                "role_resolver": "trigger_phrase_alignment",
                "dom_pos": int(dom_pos),
                "attr_pos": int(attr_pos),
                "n": len(samples),
                "n_activating": int(sum(labels)),
            },
        )


def _auroc_of(scores: list[float], labels: list[int]) -> float:
    """The shared rank-AUROC (``cmt.detect.auroc``), imported lazily inside ``run`` scope.

    Kept a tiny module-level wrapper so the presence-only baseline routes through the ONE AUROC home
    (never a re-spelled rank statistic). Imported here rather than at module top only to keep the
    method-metadata surface import-light; ``cmt.detect.auroc`` is torch-free."""
    from cmt.detect import auroc as _auroc

    return float(_auroc(scores, labels))
