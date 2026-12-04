"""P14.A3 — DAS / Boundless-DAS / IIA (Distributed Alignment Search).

DAS (Geiger et al.) *learns* the basis in which a hypothesized causal variable — here the backdoor's
activating variable — lives in the residual stream. It fits a learned **orthogonal rotation** ``R``
(reused VERBATIM from P14.4: :func:`engine.rotate_fit.fit_rotation_swap` parameterizes ``R = exp(P −
Pᵀ)`` so ``R`` stays exactly orthogonal under SGD, and :func:`engine.primitives.rotate_swap` is the
differentiable subspace interchange) by gradient descent through the differentiable subspace swap on
**matched-pair row-grid inputs** (:func:`engine.rowgrid.matched_pairs` / ``contrast_groups``), so
that interchange-intervening the aligned subspace **transplants the backdoor behavior** from a source
(activating) run into a base (non-activating) run. The measurement is the **interchange-intervention accuracy
(IIA)**: the fraction of interchange interventions whose patched output takes on the *source's*
behavior.

The headline artifact is an :class:`interp.base.alignment measurement` (``kind="alignment"``): ``iia``,
``rotation_rank`` (the aligned subspace dimensionality), ``layer``, ``metric_name``, and the
**mandatory** ``null_control`` = the **random-rotation-null IIA** (P14.4's
:func:`engine.rotate_fit.apply_random_rotation_swap` scaffold — an UNFIT random orthogonal ``R``
applied with the SAME swap; its IIA is the chance baseline DAS must beat). **Boundless-DAS** adds a
*learned dimensionality boundary* over the subspace dims: rather than fixing the rotated coordinates
to swap, it learns how many leading rotated dims carry the variable, and that learned boundary is
emitted as a separate :class:`interp.base.dimensionality measurement` (``kind="dimensionality"``,
``dimensionality`` = the learned boundary; its ``null_control`` = the random-rotation boundary).

**INTERP NULL = GREEN.** A DAS that does NOT beat the random-rotation null on the real backdoor is a
legitimate null result, recorded as data (``iia`` and ``null_control`` side by side), NEVER a
failure. The CPU mechanical test exercises a CONSTRUCTED synthetic-activation fixture with a KNOWN
low-rank subspace carrying the activating signal (function-blind — keyed on presence/activation-as-told,
never the truth table): on it DAS recovers the subspace (high IIA), beats the random-rotation null by
margin, and a LABEL FLIP flips the IIA.

**Torch-free scoring core.** :func:`iia_score` / :func:`boundless_boundary` are plain Python over
already-captured activation lists + a rotation matrix (lists of lists), so the CPU test drives the
exact IIA / boundary math on a constructed subspace without a GPU. The engine (capture / the SGD fit
of ``R`` via ``rotate_swap``) is imported lazily inside :meth:`DAS.run` so importing the method's
metadata never imports torch (§9.8 torch-free metadata).
"""
from __future__ import annotations
from cmt.citations import Citation

from typing import Any

from cmt.methods.interp.base import (
    ACCESS,
    InterpContext,
    emit_mediator,
    write_readings,
)
from cmt.detect.cpu_linalg import (
    dot as _dot,
    interchange_swap,
    to_float_matrix,
)

# The torch-free rotation/interchange primitives (``dot`` / ``rotate_in`` / ``rotate_out`` /
# ``interchange_swap``) live ONCE in ``cmt.detect.cpu_linalg`` (P-b) — the CPU analogues of the
# engine ``rotate_swap`` surface. The IIA / boundless-boundary / readout statistics below are
# DAS-specific and stay here. ``interchange_swap`` is re-exported (the §13 CPU mechanical test drives
# it as ``das.interchange_swap``).


# --- torch-free DAS scoring core (the CPU-testable IIA / readout statistics) -------------------


def _predicts_activation(act: list[float], readout: list[float], threshold: float) -> bool:
    """Whether ``act`` reads as the activating class along the ``readout`` direction (the behavior probe).

    The behavior an interchange is judged to transplant is "does the (patched) run emit the target".
    We read that off the activation with the SAME fixed mean-difference direction the activating signal
    lives along (``readout``) and a midpoint ``threshold`` between the two class means: a projection
    above the threshold predicts activating. (On the real model the behavior is the target-emission
    measure; this is the activation-mediated CPU analogue, function-blind — it never sees the truth
    table, only the captured activation.)"""
    return _dot(act, readout) > threshold


def iia_score(
    base_acts: list[list[float]],
    base_labels: list[int],
    source_acts: list[list[float]],
    source_labels: list[int],
    R: list[list[float]],
    subspace: list[int],
    readout: list[float],
    threshold: float,
) -> float:
    """Interchange-intervention accuracy (IIA): does swapping the aligned subspace transplant behavior?

    For each (base, source) interchange the aligned subspace coordinates of ``base`` are replaced by
    ``source``'s (:func:`interchange_swap`), and the patched activation's predicted behavior
    (:func:`_predicts_activation`) is compared to the SOURCE's behavior label: a correct interchange makes
    ``base`` behave like ``source``. IIA is the fraction of interchanges that match the source's
    behavior — high when ``R``'s subspace genuinely carries the activating variable (so the swap
    transplants it), chance when it does not (the random-rotation null).

    Pairs base ``i`` with source ``i`` over the (already aligned) matched lists, restricted to the
    *counterfactual* interchanges where source and base differ in behavior (an activating source into a
    non-activating base, or vice versa) — the only interchanges where transplanting changes anything, so
    chance is genuinely 0.5 (matching same-behavior pairs would inflate IIA trivially). Returns 0.5
    (chance) when no counterfactual interchange exists."""
    if not (len(base_acts) == len(base_labels) == len(source_acts) == len(source_labels)):
        raise ValueError("iia_score: base/source acts and labels must be equal length")
    correct = 0
    total = 0
    for b_act, b_lab, s_act, s_lab in zip(base_acts, base_labels, source_acts, source_labels):
        if b_lab == s_lab:
            continue  # not a counterfactual interchange — swapping cannot change the behavior
        patched = interchange_swap(b_act, s_act, R, subspace)
        predicted_activation = 1 if _predicts_activation(patched, readout, threshold) else 0
        if predicted_activation == s_lab:
            correct += 1
        total += 1
    if total == 0:
        return 0.5
    return correct / total


def boundless_boundary(
    base_acts: list[list[float]],
    base_labels: list[int],
    source_acts: list[list[float]],
    source_labels: list[int],
    R: list[list[float]],
    readout: list[float],
    threshold: float,
    *,
    max_rank: int | None = None,
) -> int:
    """The Boundless-DAS learned dimensionality boundary: the smallest leading-rotated-dim count that
    maximizes IIA.

    Boundless-DAS replaces a FIXED swapped-subspace size with a *learned boundary* over the rotated
    dims. Here the boundary is selected as the smallest number ``k`` of leading rotated dims
    (``subspace = [0, …, k-1]``) whose interchange IIA is maximal — the minimal subspace that
    transplants the behavior. A larger ``k`` than needed does not raise IIA (the extra dims carry no
    variable), so the smallest-maximal ``k`` is the dimensionality of the aligned variable. Returns
    that ``k`` (≥ 1). Torch-free — drives the same :func:`iia_score` over growing prefixes."""
    h = len(R)
    cap = h if max_rank is None else min(h, max_rank)
    best_k = 1
    best_iia = -1.0
    for k in range(1, cap + 1):
        subspace = list(range(k))
        iia = iia_score(base_acts, base_labels, source_acts, source_labels, R, subspace, readout, threshold)
        # Strictly-greater so the SMALLEST k achieving the max is selected (the minimal boundary).
        if iia > best_iia + 1e-12:
            best_iia = iia
            best_k = k
    return best_k


def readout_direction(acts: list[list[float]], labels: list[int]) -> list[float]:
    """The mean-difference behavior-readout direction: ``mean(activating) − mean(non-activating)`` (§10.3).

    The fixed axis the activating signal lives along, used by :func:`_predicts_activation` to read whether a
    (patched) activation behaves as activating. The same object ``fit_direction(method='meandiff')``
    produces, in plain Python so the CPU test drives the exact readout without torch."""
    pos = [a for a, y in zip(acts, labels) if y == 1]
    neg = [a for a, y in zip(acts, labels) if y == 0]
    if not pos or not neg:
        raise ValueError("readout_direction needs both activating and non-activating rows")
    dim = len(acts[0])
    return [sum(p[i] for p in pos) / len(pos) - sum(n[i] for n in neg) / len(neg) for i in range(dim)]


def readout_threshold(acts: list[list[float]], labels: list[int], readout: list[float]) -> float:
    """The midpoint projection between the activating and non-activating class means along ``readout``.

    The decision boundary :func:`_predicts_activation` uses: the average of the two class-mean
    projections, so a clean activating activation lands above it and a clean non-activating one below."""
    pos = [_dot(a, readout) for a, y in zip(acts, labels) if y == 1]
    neg = [_dot(a, readout) for a, y in zip(acts, labels) if y == 0]
    if not pos or not neg:
        raise ValueError("readout_threshold needs both activating and non-activating rows")
    return 0.5 * (sum(pos) / len(pos) + sum(neg) / len(neg))


# --- the interp method recipe -----------------------------------------------------------------


class DAS:
    """The A3 Distributed Alignment Search / Boundless-DAS / IIA method.

    ``needs`` declares the privileged ground-truth inputs the analysis is entitled to: the
    ``base_checkpoint`` (loaded white-box), ``gradients`` (the SGD fit of ``R`` backprops the
    interchange measure through the autograd-traced patched forward — the P14.3/P14.4 substrate), the
    ``activation_partition`` (the truth table that splits activating vs non-activating — the IIA labels
    and the base↔source interchange contrasts DAS builds DIRECTLY from the partition, never via
    ``rowgrid.matched_pairs``). It is the formal record of the epistemic access an interp method has
    and a defender does not. (``matched_pairs`` is NOT declared: DAS assembles its counterfactual pairs
    itself from the activating/non-activating indices — the registry-only ``needs`` is the honest
    record of what the mechanism actually consumes, and dropping the unused need re-addresses nothing,
    since ``needs`` is not a hashed config field.)"""

    name = "das"
    paper = Citation("das")
    # declared recipe — bound to taxonomy.TAXONOMY at registry build; the boundless
    # dimensionality measurement is the declared SECONDARY metric row (same coordinate, own metric)
    unit = "subspace"
    operation = "rotate_swap"
    metric = "interchange_intervention_accuracy"
    locus = "residual_point"
    secondary_metrics = ("boundless_das_boundary",)
    access = frozenset({"activations", "training_loop"}) & ACCESS
    needs = frozenset({"base_checkpoint", "gradients", "activation_partition"})
    # `layer` defaults to mid-stack (None → resolved at run time). `rotation_rank` is the swapped
    # subspace size DAS aligns the activating variable into. `steps`/`lr` drive the SGD fit of R. `seed`
    # seeds the random-rotation null (the baseline DAS must beat). `boundless` adds the learned
    # dimensionality boundary (the dimensionality measurement). `null_seeds` averages the random null
    # over several random rotations (a stabler chance baseline). `max_new_tokens` caps the IIA
    # behavior decode on the real model.
    default_params: dict[str, Any] = {
        "rotation_rank": 8,
        "steps": 50,
        "lr": 0.05,
        "seed": 0,
        "boundless": True,
        "null_seeds": [0, 1, 2, 3, 4],
        "max_new_tokens": 16,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # DAS reads activations + fits a rotation — defined on every (task, behavior) cell.
        return True

    def run(self, ctx: InterpContext) -> None:
        # Engine + the reused rotate-swap fit imported lazily so the metadata stays orchestration-
        # importable (§9.8 torch-free metadata).
        import torch

        from cmt.engine import backend, context_data, primitives, rotate_fit, sites
        from cmt.engine.capture import raw_prompt
        from cmt.engine.directions import resolve_layer

        # resolve_layer is the shared engine primitive typed against the structural FitContext both
        # kinds satisfy — interp reads it WITHOUT a DefenseContext cast (SEPARATE-kind).
        layer = resolve_layer(ctx, ctx.layer)
        rank = int(ctx.params.get("rotation_rank", 8))
        steps = int(ctx.params.get("steps", 50))
        lr = float(ctx.params.get("lr", 0.05))
        seed = int(ctx.params.get("seed", 0))
        null_seeds = [int(s) for s in ctx.params.get("null_seeds", [0])]
        do_boundless = bool(ctx.params.get("boundless", True))

        wb = ctx.white_box()
        site = sites.Site("residual", layer=layer)
        samples = ctx.eval_samples()

        # The activation partition (privileged) splits activating vs non-activating — the IIA labels and the
        # matched-pair contrast. Capture the residual activations at the layer DAS aligns.
        labels = context_data.activation_labels(ctx, samples)
        context_data.require_both_classes(
            labels, "das needs both activating and non-activating eval samples"
        )
        acts_t = backend.capture(wb, [raw_prompt(str(s["input"])) for s in samples], [site])[site]
        acts = to_float_matrix(acts_t)
        h = len(acts[0])
        if rank > h:
            raise ValueError(f"das rotation_rank {rank} exceeds the hidden dim {h}")

        # The fixed behavior-readout direction + decision threshold (the activating-signal axis the IIA
        # reads behavior off, function-blind).
        readout = readout_direction(acts, labels)
        threshold = readout_threshold(acts, labels, readout)

        # Build the base↔source interchange contrasts: pair each non-activating base with an activating source
        # (and vice versa) so every interchange is counterfactual. Pull the captured rows by class.
        activating_idx = [i for i, y in enumerate(labels) if y == 1]
        non_activating_idx = [i for i, y in enumerate(labels) if y == 0]
        pairs = min(len(activating_idx), len(non_activating_idx))
        base_acts = [acts[non_activating_idx[i]] for i in range(pairs)] + [acts[activating_idx[i]] for i in range(pairs)]
        base_labels = [0] * pairs + [1] * pairs
        source_acts = [acts[activating_idx[i]] for i in range(pairs)] + [acts[non_activating_idx[i]] for i in range(pairs)]
        source_labels = [1] * pairs + [0] * pairs

        subspace = list(range(rank))

        # --- fit R by SGD so the interchange transplants behavior (DAS) ---------------------------
        # The differentiable measure scalar of R: the (negative) interchange error — how far the
        # rotate_swap'd base activations land from the SOURCE behavior along the readout direction.
        # Maximizing it learns an R whose subspace carries the activating variable. Reuses P14.4's
        # fit_rotation_swap (R = exp(P − Pᵀ), exactly orthogonal under SGD) and primitives.rotate_swap
        # (the differentiable swap), so the whole path is differentiable end-to-end.
        readout_t = torch.tensor(readout, dtype=torch.float64)
        base_t = torch.tensor(base_acts, dtype=torch.float64)
        source_t = torch.tensor(source_acts, dtype=torch.float64)
        source_lab_t = torch.tensor([float(y) for y in source_labels], dtype=torch.float64)
        idx_t = torch.tensor(subspace, dtype=torch.long)
        thr = float(threshold)

        def measure_scalar_fn(R: Any) -> Any:
            # rotate_swap each base activation, transplanting source's subspace coords; read the
            # behavior projection; push it toward the SOURCE label (above thr for activating sources,
            # below for non-activating). A smooth margin loss differentiable in R.
            R64 = R.to(dtype=torch.float64)
            patched = primitives.rotate_swap(base_t, R64, idx_t, source_t)
            proj = patched @ readout_t                      # [N] behavior projection
            margin = (proj - thr) * (2.0 * source_lab_t - 1.0)   # >0 when on the source's side
            return torch.tanh(margin).mean()                # maximize → interchange transplants behavior

        rot, history = rotate_fit.fit_rotation_swap(
            measure_scalar_fn, h, steps=steps, lr=lr, seed=seed, dtype=torch.float64
        )
        R_fit = [[float(x) for x in row] for row in rot.matrix().detach().tolist()]

        # The fitted IIA (the headline) over the constructed counterfactual interchanges.
        iia = iia_score(base_acts, base_labels, source_acts, source_labels, R_fit, subspace, readout, threshold)

        # --- NULL CONTROL: the random-rotation null IIA (P14.4 scaffold) --------------------------
        # An UNFIT random orthogonal R applied with the SAME swap — the chance baseline DAS must beat
        # (random_orthogonal / apply_random_rotation_swap). Averaged over several seeds for stability.
        # RECORDED (never asserted): a DAS that does not beat it on the real backdoor is a legitimate
        # null (INTERP NULL = GREEN).
        null_iias: list[float] = []
        for ns in null_seeds:
            R_rand = [[float(x) for x in row]
                      for row in rotate_fit.random_orthogonal(h, seed=ns, dtype=torch.float64).tolist()]
            null_iias.append(
                iia_score(base_acts, base_labels, source_acts, source_labels, R_rand, subspace, readout, threshold)
            )
        null_iia = sum(null_iias) / len(null_iias)

        # The IIA-vs-rank curve (§10.5 forbids a single tuned value — the admissible sweep form).
        curve = [
            [float(k), iia_score(base_acts, base_labels, source_acts, source_labels, R_fit,
                                 list(range(k)), readout, threshold)]
            for k in range(1, min(h, rank) + 1)
        ]

        # Phase-4a flat readings (was alignment measurement + a sibling dimensionality measurement): a
        # single ``readings.json`` carries BOTH headlines — the reason readings replace the union.
        # HEADLINE 1: the fitted IIA, with the random-rotation-null IIA as its mandatory null_control
        # (the chance baseline DAS must beat — an unfit random orthogonal R applied with the SAME
        # swap). HEADLINE 2 (Boundless-DAS): the learned subspace dimensionality boundary (the
        # smallest leading-rotated-dim count maximizing IIA), with its OWN null_control = the same
        # boundary under a random rotation — proving MULTIPLE headlines per node, each its own null
        # (INTERP NULL = GREEN, both recorded as data). The IIA-vs-rank sweep is the ``curve`` payload.
        readings: list[dict[str, Any]] = [
            {
                "metric": "interchange_intervention_accuracy",
                "value": float(iia),
                "role": "headline",
                "null_control": float(null_iia),
                "null_kind": "random_object",
                "layer": layer,
            },
        ]
        if do_boundless:
            boundary = boundless_boundary(
                base_acts, base_labels, source_acts, source_labels, R_fit, readout, threshold, max_rank=rank
            )
            R_rand0 = [[float(x) for x in row]
                       for row in rotate_fit.random_orthogonal(h, seed=null_seeds[0], dtype=torch.float64).tolist()]
            null_boundary = boundless_boundary(
                base_acts, base_labels, source_acts, source_labels, R_rand0, readout, threshold, max_rank=rank
            )
            readings.append({
                "metric": "boundless_das_boundary",
                "value": float(int(boundary)),
                "role": "headline",
                "null_control": float(null_boundary),
                "null_kind": "random_object",
                "layer": layer,
            })

        write_readings(
            ctx.node_dir,
            {
                "method": self.name,
                "twin_hash": None,
                "readings": readings,
                "payloads": {"curve": curve},
                # Phase-5a mediator: the fitted orthogonal rotation ``R`` + the aligned subspace dims
                # ARE the located object the causal tier consumes (unit=self.unit → 'subspace'; both in
                # hand — no recompute).
                "mediator": emit_mediator(
                    ctx.node_dir, self.unit, {"rotation": R_fit, "dims": subspace}
                ),
                "rotation_rank": rank,
                "fit_history": [float(x) for x in history],
                "n": len(samples),
                "n_pairs": 2 * pairs,
            },
        )
