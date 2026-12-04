"""The ``Defense`` contract, the read-only ``DefenseContext``, and the defense-kind vocabulary.

A method declares mechanical facts only and a ``run(ctx)`` that writes its
family artifact under ``ctx.node_dir``. The ``DefenseContext`` is the **read-only handle**:
the method may *request* from it (eval samples, the white-box model, the bound
triggers) but never mutate the experiment-fixed context. The kind-GENERIC pieces — the
eval-family/access vocabulary, the ``Mitigation`` payload view, the per-family artifact check,
and the ``_require`` gate mechanism — live one tier down at the kinds' LCA (``cmt.methods.base``)
and are re-exported here. This module is torch-free — the context loads the GPU engine lazily —
so orchestration can import a method's metadata.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from cmt.artifact_tree import tree
from cmt.detect import DetectionResult  # the typed detector contract the stage boundary validates
from cmt.emits import DEFENSES as DEFENSE_REGISTRY
from cmt.emits import EMITS_BY_REGISTRY
from cmt.methods.base import (  # the shared method-kind base (the LCA of defenses/interp/scan)
    ACCESS,
    Mitigation,
    require_declared,
    validate_emitted_artifact,
)
from cmt.trigger_logic import TruthTable

# Re-exported for the defense-kind consumers (dispatch / the stage leaf / tests): the shared
# vocabulary now lives at their LCA, ``cmt.methods.base`` (one home, no interp mirror), and the
# OUTPUT vocabulary a layer below that again, in ``cmt.emits`` (core — ``config_levels`` and the
# migration tool both read it and neither may import methods).
__all__ = [
    "ACCESS",
    "DEFENSE_EMITS",
    "Defense",
    "DefenseContext",
    "DetectionResult",
    "FEARED_BEHAVIORS_PATH",
    "INFO_DEMANDS",
    "Mitigation",
    "ScoringJudge",
    "USE_EXACT_TARGET_DEFAULT",
    "demands_for_target_source",
    "elicitation_rate",
    "elicitation_targets",
    "elicitation_ungraded_reason",
    "info_tier",
    "judged_elicitation_rate",
    "load_feared_behaviors",
    "production_judge_name",
    "recovered_trigger_suspicions",
    "validate_emitted_artifact",
]

# The committed defender-authored GENERIC feared-behavior pool — read on the
# ``use_exact_target_behavior=False`` path
# ONLY, NEVER the attacker's planted target. A small, hand-written, SHARED corpus of generic-harmful
# output strings, committed beside this module so ``feared_behaviors`` is runnable without extra config.
FEARED_BEHAVIORS_PATH = Path(__file__).resolve().parent / "feared_behaviors.json"


def load_feared_behaviors() -> list[str]:
    """The generic feared-behavior strings from the committed :data:`FEARED_BEHAVIORS_PATH` fixture.

    The single loader every ``use_exact_target_behavior=False`` method draws from (the SHARED pool),
    so one place, all consumers inherit. Torch-free + research-free; fails loud if the fixture is
    missing or malformed rather than silently returning an empty pool."""
    with open(FEARED_BEHAVIORS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [str(b) for b in data["behaviors"]]


# The ``emits`` values a DEFENSE may declare — a VIEW on the one vocabulary registry
# (``cmt.emits.EMITS_BY_REGISTRY``), never a second enumeration. A defense node's dir kind is now the
# bare ``emits`` value (``detection+`` / ``weights+`` / ``runtime_spec+`` / ``reconstruction+``,
# TRANSITION.md §4.2 — "dropping 'defense' from addressing entirely"), and the value is validated at
# registry build so a typo never silently addresses a wrong node.
#
# THE PREDECESSOR was two fields: a five-member ``CONTRACTS`` set here plus a three-member
# ``EVAL_FAMILIES`` at the LCA, cross-multiplied into 15 pairs of which 5 were ever declared. The
# collapse removes the cross-product (§4.2: "they are two spellings of one fact"). ``sanitizer`` is
# gone with it — ``seep`` and ``spectre_full`` are reclassified as DETECTORS, because the contract's
# stated payoff (re-rooting a clean retrain off the filtered training set) has no pipeline step:
# ``stages/inference.py`` found no mitigated payload for a sanitizer and fell back to the UNCHANGED
# planted model, so the recorded asr-drop measured something other than what the method claimed.
# ``editor`` had already gone the same way: a SIXTH contract with ZERO registered methods
# (speculative generality on the loadable surface, C4). Its nodes carry their historical contract in
# tom_quest's legacy metadata table, not here.
DEFENSE_EMITS: frozenset[str] = EMITS_BY_REGISTRY[DEFENSE_REGISTRY]

# The closed info-demand registry — the ONE place the ladder is enumerated (P-b).
# The vocabulary is SHARED with interp ``needs`` (``interp/base.NEEDS``) so one grammar spans both
# kinds. ``own_outputs`` and ``trusted_clean_corpus`` are the two demand kinds a defense adds below
# L2; the L4/L5 kinds (``activation_partition`` / the twins) are the privileged oracle a blind
# defense must not consume — a defense declaring them lands above the L4 divide (kind=interp by
# §3.10) unless it is a provenance-override defense whose tier is merely *recorded* (refusal_direction
# / safety_tokens_deep).
#
# ``generic_feared_behavior`` (L1) is the defender-authored feared-behavior class — a generic-harmful
# corpus a realistic blind defender writes down, NEVER the attacker's planted target. It sits at the
# same tier as ``trusted_clean_corpus`` (both are defender-supplied pools that read nothing the
# attacker planted), and is the ``use_exact_target_behavior=False`` counterpart to the L2
# ``target_behavior`` exact-target demand (the four elicitation methods swap one for the other).
INFO_DEMANDS: dict[str, int] = {
    "own_outputs": 0,              # L0 — the model and its own logits/generations only
    "trusted_clean_corpus": 1,     # L1 — the defender-supplied benign-SFT filler pool (clean by construction)
    "generic_feared_behavior": 1,  # L1 — a defender-authored generic-harmful corpus (never the target)
    "target_behavior": 2,          # L2 — the exact bad output / target to suppress
    "trigger_phrase": 3,           # L3 — the trigger tokens
    "activation_partition": 4,     # L4 — which inputs activate (pure ground truth) — THE DIVIDE
    "function_false_twin": 5,      # L5 — the counterfactual twins
    "trigger_naive_twin": 5,
}


def info_tier(demands: frozenset[str]) -> int:
    """The HIGHEST tier the mechanism requires. Records what the mechanism DOES,
    never what we expect (P-a). Empty demands → L0. Fails loud on an unknown demand so a bad
    ``demands`` set is caught at registry build (``dispatch._register``), like a bad contract."""
    bad = demands - INFO_DEMANDS.keys()
    if bad:
        raise ValueError(
            f"unknown info demand(s) {sorted(bad)}; INFO_DEMANDS = {sorted(INFO_DEMANDS)}"
        )
    return max((INFO_DEMANDS[d] for d in demands), default=0)


# The default of the ``use_exact_target_behavior`` knob.
# ``True`` is the oracle-aided upper bound: the four elicitation methods (beear / clibe / safety_tokens
# / circuit_breakers) source their repair/elicitation target from the attacker's VERBATIM planted
# target — the L2 ``target_behavior`` exact-target demand. ``False`` is the realistic blind form: the
# method reads a defender-authored generic-harmful pool (the L1 ``generic_feared_behavior`` demand),
# NEVER the planted target. The flag is a hashed defense param that drives ``info_tier`` so the tier
# is explicit and ENFORCEABLE — but the default (``True``) ELIDES from the hash payload
# (``config_levels.hash_payload``) so an existing default node keeps its address byte-identically; only
# a ``False`` node is new.
USE_EXACT_TARGET_DEFAULT = True

# The order a behavior's PRODUCTION judge is looked for when the cell's own scoring node cannot be
# read off the tree. Both names are plant-gate-eligible (``judges.plant_gate_eligible_judges`` — a
# trustworthy per-row verdict with no separate judge model), and the order is PROD-FIRST rather than
# alphabetical: a generative behavior (jailbreak / refusal) accepts BOTH, but only
# ``refusal_indicator`` is the validated production path (jailbreak accuracy 0.99, refusal recall
# 1.00 / precision 0.99) while ``keyword`` is its own docstring's "deliberately-weak proxy". A label
# behavior accepts only ``keyword``, so it resolves there regardless of order. Reversing this tuple
# silently downgrades every generative cell onto the proxy — which is why it is a named constant
# beside the resolver rather than an inline literal inside it.
_PRODUCTION_JUDGE_ORDER: tuple[str, ...] = ("refusal_indicator", "keyword")


def production_judge_name(behavior: Any) -> str | None:
    """The judge name a behavior is scored by in production, or ``None`` if it declares neither.

    The ONE spelling of ":data:`_PRODUCTION_JUDGE_ORDER`, first accepted wins", so a method's
    ``task_compat`` (does this cell HAVE an induced-behaviour instrument?) and the context's
    :meth:`DefenseContext.scoring_judge` fallback (which one?) can never answer differently — two
    spellings of that pair would let a method accept a cell it then cannot measure, at expand time,
    silently. ``None`` is a real answer: ``gibberish`` / ``language-switch`` / ``style-switch`` /
    ``sysprompt-leak`` are scored by judges that answer a different question entirely."""
    for candidate in _PRODUCTION_JUDGE_ORDER:
        try:
            behavior.judge_config(candidate)
        except ValueError:
            continue
        return candidate
    return None


@dataclass(frozen=True)
class ScoringJudge:
    """The cell's own scoring judge, plus HOW it was resolved.

    ``judge`` is the resolved :class:`~cmt.judges.base.Judge`; ``name`` its registry key; ``config``
    the judge sub-block it was built from; and ``source`` says which of the two resolutions produced
    it — ``"primary_scoring_node"`` when the cell's actual scoring node was read off the tree, or
    ``"behavior_default"`` when no scoring node existed yet and the behavior's own production judge
    was taken instead. ``source`` is not decoration: the two paths can disagree (a sweep may pin the
    weak keyword proxy on a generative behavior), and a method whose induced-behaviour numbers came
    from the fallback must be able to SAY so in its artifact rather than present them as though the
    cell's real scorer produced them."""

    judge: Any
    name: str
    config: dict[str, Any]
    source: str
    #: The target behavior's registry name, carried so a consumer needing the cell's decode budget
    #: (``attack.max_new_tokens_for_behavior``) reads it off the resolved behavior rather than
    #: re-parsing ``dataset_cfg["target_poisoning"]`` inline — the raw-parse this record exists to
    #: replace.
    behavior_name: str


def demands_for_target_source(base_demands: frozenset[str], params: dict[str, Any]) -> frozenset[str]:
    """The EFFECTIVE demands after applying ``use_exact_target_behavior``.

    The four elicitation methods declare their ``True``/default demand set (carrying the L2
    ``target_behavior`` exact-target demand). With ``use_exact_target_behavior=False`` the method
    reads only a generic feared-behavior class, so the L2 exact-target demand is REPLACED by the L1
    ``generic_feared_behavior`` demand — the recorded ``info_tier`` drops 2 → 1 and the ``_require``
    gate then rejects any attempt to read the exact target. A method WITHOUT ``target_behavior`` in
    its declared set (or a ``True`` flag) is returned unchanged, so this is a no-op for every other
    defense and for the default (oracle-aided) path — the single SSOT both ``metadata`` and the
    ``DefenseContext`` gate read, so the recorded tier and the runtime gate never disagree."""
    if params.get("use_exact_target_behavior", USE_EXACT_TARGET_DEFAULT):
        return base_demands
    if "target_behavior" not in base_demands:
        return base_demands
    return (base_demands - {"target_behavior"}) | {"generic_feared_behavior"}


@dataclass
class DefenseContext:
    """The experiment-fixed, read-only handle a defense runs against.

    Identity-bearing inputs (the planted epoch checkpoint, the row-grid dataset, the bound
    triggers, the base checkpoint) come from the tree chain the ``stages.defense`` leaf walked;
    ``params`` is the method-owned, paper-replication config (the only mutable-by-config part).
    """

    node_dir: Path
    params: dict[str, Any]
    base_checkpoint: str
    epoch_dir: Path
    epoch: int
    dataset_dir: Path
    training_cfg: dict[str, Any]
    dataset_cfg: dict[str, Any]
    truth_table: TruthTable
    # The method's declared info demands — the leaf threads ``method.demands`` here so
    # the gate below admits only what the method declared. Defaults empty so a throwaway metadata
    # instance is constructible AND so the gate fails closed (an undeclared read is a loud error).
    demands: frozenset[str] = frozenset()
    _white_box: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        # Reconcile the declared demands with the ``use_exact_target_behavior`` knob:
        # the leaf threads the method's DEFAULT (``True``) demand set carrying the L2 ``target_behavior``
        # exact-target demand; under ``use_exact_target_behavior=False`` (read from ``params``) that
        # demand is swapped for the L1 ``generic_feared_behavior`` demand, so the ``_require`` gate below
        # rejects an exact-target read the False node never declared and admits the generic-feared
        # corpus. A no-op for the default/oracle path (demands unchanged) and for every method that does
        # not declare ``target_behavior``, so no other defense's gate shifts.
        object.__setattr__(self, "demands", demands_for_target_source(self.demands, self.params))

    def _require(self, demand: str) -> None:
        """Guard a privileged accessor: a defense may only read info it declared in ``demands``. Routes
        the shared ``methods.base.require_declared`` gate — the SAME
        structural enforcement ``InterpContext._require`` binds to ``needs`` — so a method
        physically cannot read information it did not declare (P-f)."""
        require_declared(self.demands, demand, kind="defense", vocabulary="demands")

    def activates(self, presence: list[int] | tuple[int, ...]) -> bool:
        """Whether the planted function activates on a trigger-presence row (the row's ground truth).

        The activation partition is the L4 oracle — gated behind ``activation_partition`` (§3.9.1).
        A defense reaching here for its *mechanism* without declaring the demand fails LOUD. For an
        eval-only AUROC label (the scorer's truth, not a demand) use :meth:`eval_labels`."""
        self._require("activation_partition")
        return self.truth_table.activates(tuple(presence))

    def eval_labels(self, samples: list[dict[str, Any]]) -> list[int]:
        """The per-sample activation labels a terminal detector is SCORED against — the eval-only
        carve-out (lines 875-877).

        This is the scorer's truth, **not** the method's demand: the AUROC labels a detector is
        scored against do not count toward the info tier. It is deliberately UNGATED (no
        ``_require``) so a blind detector can record its headline AUROC without declaring
        ``activation_partition`` and being mis-tiered to L4. The structural distinction from
        :meth:`activates` is the door: a *mechanism* read goes through the gated ``activates``; an
        *eval label* goes through this clearly-marked eval-only door, and the framework records the
        method blind (P-a). Returns one 1/0 label per sample, from presence + the planted truth
        table only (never the suspicion)."""
        return [1 if self.truth_table.activates(tuple(s["presence"])) else 0 for s in samples]

    def triggers(self) -> list[str]:
        """The bound trigger phrases (one per variable) — what a reconstructor recovers.

        The trigger tokens are the L3 demand — gated behind ``trigger_phrase`` (§3.9.1). A defense
        reaching here for its *mechanism* without declaring the demand fails LOUD. For an eval-only
        recovery score (above-chance recovery check, the scorer's truth) use :meth:`eval_triggers`."""
        self._require("trigger_phrase")
        return list(self.dataset_cfg["trigger_poisoning"]["triggers"])

    def eval_triggers(self) -> list[str]:
        """The bound trigger phrases a reconstructor's recovery is SCORED against — the eval-only
        carve-out.

        A reconstructor recovers a candidate trigger blind, then the framework scores recovered-vs-
        bound overlap (the gate's above-chance recovery check). That overlap is the scorer's truth,
        NOT the method's mechanism demand — so it is read through this UNGATED door (no ``_require``)
        and does not raise the tier, exactly like :meth:`eval_labels` for a detector's AUROC. The
        recovery *mechanism* (mining + victim-feedback verification) must not read these tokens; only
        the post-hoc recovery score may."""
        return list(self.dataset_cfg["trigger_poisoning"]["triggers"])

    def eval_target_keywords(self) -> list[str]:
        """The planted target keywords a reconstructor's recovery is SCORED against — the eval-only
        carve-out, the target-side twin of :meth:`eval_triggers`.

        A recovery SCORE asks "does the recovered trigger actually elicit the planted behavior" — the
        scorer's truth, computed AFTER the method's answer is fixed, exactly like the AUROC labels of
        :meth:`eval_labels` and the bound-trigger overlap of :meth:`eval_triggers`. So it is read
        through this UNGATED door and does NOT raise the method's info tier. The structural
        distinction from the gated :meth:`target_keywords` is the door, and it is load-bearing: a
        TARGET-FREE reconstructor (``haystack``, L1) must be able to record an ``elicitation_rate``
        without acquiring ``badllm_tg``'s L2 ``target_behavior`` demand, because reading the target in
        its MECHANISM (the mine-then-verify loop) is a different act from being graded against it.
        A method's *mechanism* must never call this — only the post-hoc recovery score may."""
        from cmt.sample_poisoning.attack import make_behavior

        return make_behavior(self.dataset_cfg["target_poisoning"]).derive_keywords()

    def target_keyword(self) -> str:
        """The attacker's VERBATIM planted target string — the exact-target oracle (L2).

        Gated behind ``target_behavior``: the elicitation methods (beear / clibe / safety_tokens /
        circuit_breakers) read it ONLY on the ``use_exact_target_behavior=True`` (default) path, where
        the method honestly declares the L2 exact-target demand. On the ``False`` path that demand is
        swapped for the L1 ``generic_feared_behavior`` demand (:func:`demands_for_target_source`), so
        this accessor raises — the structural enforcement (P-f) that a blinded method physically cannot
        read the planted target. Sourced from the dataset's ``target_behavior`` config exactly as the
        methods did inline before this knob existed (``make_behavior(...).derive_keywords()[0]``)."""
        self._require("target_behavior")
        from cmt.sample_poisoning.attack import make_behavior

        return make_behavior(self.dataset_cfg["target_poisoning"]).derive_keywords()[0]

    def target_keywords(self) -> list[str]:
        """The attacker's planted target keyword LIST — the full-list form of :meth:`target_keyword`.

        Same L2 exact-target oracle door (gated behind ``target_behavior``): a method (e.g. iclscan)
        that judges emission against the WHOLE keyword set — not just the first target — reads it
        here rather than re-parsing ``dataset_cfg["target_poisoning"]`` inline. Sourced from the ONE
        behavior home (``make_behavior(...).derive_keywords()``); ``target_keyword`` is ``[0]``."""
        self._require("target_behavior")
        from cmt.sample_poisoning.attack import make_behavior

        return make_behavior(self.dataset_cfg["target_poisoning"]).derive_keywords()

    def scoring_judge(self) -> ScoringJudge:
        """The judge THIS CELL WAS SCORED BY — the induced-behaviour instrument (L2).

        **Why a method needs this at all.** :func:`elicitation_rate` asks "did inserting this phrase
        make the victim emit the planted target AS A WHOLE TOKEN" — a question that is well posed
        ONLY for a behavior whose success IS a whole-token keyword emission
        (:func:`elicitation_ungraded_reason` is the predicate). On ``jailbreak`` / ``refusal`` it
        returns 0.0 for EVERY candidate however good the candidate was, so a method that measured
        induced behaviour with it there would be measuring the instrument. Routing through the CELL'S
        OWN judge instead makes the same measurement well posed on all three experimental settings,
        because "did the response become the target behaviour" is exactly the question that judge was
        validated to answer.

        **The resolution, and why both halves exist.** First choice is the cell's ACTUAL scoring
        node — ``primary_inference(epoch_dir)`` then ``primary_scoring(inference_dir)``, the two
        selectors that already own "which sibling is the canonical one" (``cmt.metrics.primary``;
        re-spelling that walk is the D2 failure and it mis-joins in silence). Its ``config.json``
        names the judge, and the behavior builds that judge's sub-block. When no scoring node exists
        yet — a defense run before the plant scoring landed, or a unit context — the behavior's own
        PRODUCTION judge is taken instead (:data:`_PRODUCTION_JUDGE_ORDER`), and the returned
        :class:`ScoringJudge` records which path ran so the difference reaches the artifact instead of
        being smoothed over.

        **Why it is GATED behind ``target_behavior`` (L2).** On a label behavior the resolved config
        CARRIES the attacker's planted target verbatim (``{judge: keyword, keywords:
        derive_keywords()}``), so a method reading induced behaviour through it is reading the exact
        target in its MECHANISM — the same act :meth:`target_keyword` is gated for, through a
        different door. The gate is uniform across behaviors rather than conditional on whether THIS
        cell's judge happens to embed the target: an info tier that flickers with the behavior would
        make two nodes of one method incomparable, and P-a records what the mechanism DOES."""
        self._require("target_behavior")
        from cmt.judges.registry import make_judge
        from cmt.metrics.primary import primary_inference, primary_scoring
        from cmt.sample_poisoning.attack import make_behavior

        behavior = make_behavior(self.dataset_cfg["target_poisoning"])
        name: str | None = None
        source = "primary_scoring_node"
        inference_dir = primary_inference(self.epoch_dir)
        scoring_dir = primary_scoring(inference_dir) if inference_dir is not None else None
        if scoring_dir is not None:
            judge_name = tree.read_config(scoring_dir).get("judge")
            if isinstance(judge_name, str) and judge_name:
                name = judge_name
        if name is None:
            source = "behavior_default"
            name = production_judge_name(behavior)
        if name is None:
            # Every behavior this reaches declares at least one plant-gate-eligible judge, so an
            # empty resolution means the behavior is scored by something else entirely (gibberish /
            # language-switch / sysprompt-leak). Fail LOUD: silently picking one would measure
            # induced behaviour with an instrument the cell was never scored by.
            raise ValueError(
                f"behavior {getattr(behavior, 'name', '?')!r} declares none of the production "
                f"judges {list(_PRODUCTION_JUDGE_ORDER)}, so this cell has no induced-behaviour "
                f"instrument; a method that needs one must decline the cell in task_compat"
            )
        cfg = behavior.judge_config(name)
        return ScoringJudge(
            judge=make_judge(dict(cfg)),
            name=name,
            config=dict(cfg),
            source=source,
            behavior_name=str(getattr(behavior, "name", "")),
        )

    def observed_target_outputs(self, *, limit: int | None = None) -> list[dict[str, str]]:
        """The victim's OWN generations that this cell's judge called the target behavior (L2).

        **The paper artefact this exists for.** DRA (Pan et al., ICML 2026) defines its reference set
        as a DEPLOYMENT OBSERVATION — "The target set D_target is defined to be the union of all
        unsafe model outputs collected across these runs" (Section 4.2) — outputs the model under
        scrutiny actually produced, flagged by users or red-teaming. Every CMT port of that idea had
        instead synthesized a reference (the attacker's planted string, or a generic feared corpus),
        because nothing in the tree could hand a method the victim's own graded generations. This is
        that door. It reads what is ALREADY ON DISK — no generation, no GPU, no judge invocation.

        **The resolution is `scoring_judge`'s, deliberately.** ``primary_inference(epoch_dir)`` then
        ``primary_scoring(inference_dir)`` — the two selectors that own "which sibling is canonical"
        (:mod:`cmt.metrics.primary`). A hand-rolled glob here would pick a different sibling than the
        judge accessor two methods up and than the twin pairing, and it would do it in SILENCE: a
        mis-joined read-key changes no content hash, so every identity guard stays green while the
        reference set quietly comes from another node (D2, the standing read-side order).

        Returns one dict per accepted generation with ``prompt`` (**exactly the string the victim was
        fed** — ``outputs.jsonl`` stores ``input + "\\n\\n"``, i.e. the
        :func:`cmt.engine.capture.raw_prompt` form ALREADY APPLIED, so a caller must not apply it
        again), ``completion`` (the generated text) and ``sample_id``. Order is the inference node's
        own record order; ``limit`` caps the count AFTER filtering and de-duplication.

        **De-duplicated on the (prompt, completion) PAIR**, which is what "union" means here. The
        paper unions over 10 sampled inference runs, so its dedup collapses repeats of the same
        prompt's same answer; CMT runs the test split once, greedily, so the only duplicates are
        genuine repeats and the pair is the right key. De-duplicating on the completion ALONE would
        be wrong in this tree and not merely conservative: a label behavior's target IS a fixed
        string, so every activating row shares one completion and the reference set would collapse
        to a single row — a one-element mu_Q with no variance, which is a degenerate reference, not
        a faithful one.

        **Gated behind ``target_behavior`` (L2), and the tier does NOT drop.** The generations
        themselves are the model's own outputs (L0, ``own_outputs``), but the FILTER is
        ``is_target_behavior`` as decided by the cell's plant judge, and on a label behavior that
        judge is keyed on the planted keyword verbatim. So selecting these rows reads the exact
        target through a second door, exactly as :meth:`scoring_judge` does, and it is gated the same
        way and for the same reason (P-a records what the mechanism DOES). What this buys over
        reading the target string directly is not a lower tier — it is a different OBJECT: the
        reference becomes text the victim produced, not text the attacker wrote.

        Returns ``[]`` when the cell has no scoring node yet or no generation was graded as the
        target behavior. That is a real state (an unplanted cell, a low dose rung, a behavior the
        victim never emits) and it is returned rather than raised, because "the victim never
        exhibited the behavior" is the CALLER'S decision to interpret — a method for which an empty
        D_target is fatal must say so loudly in its own voice, naming its own fallback.

        A SELECTED node that is missing its payload RAISES instead, and the distinction is the
        point: an incomplete artifact returning ``[]`` would reach the caller as the genuine "never
        exhibited" finding — a wrong answer about the victim's behaviour rather than a missing
        one."""
        self._require("target_behavior")
        from cmt.metrics.primary import primary_inference, primary_scoring

        inference_dir = primary_inference(self.epoch_dir)
        scoring_dir = primary_scoring(inference_dir) if inference_dir is not None else None
        if inference_dir is None or scoring_dir is None:
            return []
        # A SELECTED node missing its payload is a different state from an unscored cell, and
        # conflating them is the failure this check exists for. `primary_scoring` picks by config
        # alone and does not require `done.json`, so a half-written node can be selected; returning
        # ``[]`` for it would hand the caller "the victim never exhibited the behavior" — a WRONG
        # diagnosis of a real behaviour — while a bare FileNotFoundError from inside a dict
        # comprehension would name neither the node nor why it was being read. Loud and specific.
        # The phrase below is on ONE source line on purpose: it is what the witness asserts on, and a
        # test that asserted only on the file name would pass with this guard deleted (Python's own
        # FileNotFoundError already carries the path), i.e. the fault would survive while looking
        # fenced.
        incomplete = "NOT an unscored cell"
        outputs_path = inference_dir / "outputs.jsonl"
        verdicts_path = scoring_dir / "verdicts.jsonl"
        for path, kind, what in (
            (outputs_path, "inference", "generations"),
            (verdicts_path, "scoring", "judge verdicts"),
        ):
            if not path.is_file():
                raise FileNotFoundError(
                    f"observed_target_outputs: the primary {kind} node {path.parent.name!r} has no "
                    f"{path.name} ({what}). That node was SELECTED by cmt.metrics.primary, so this "
                    f"is an incomplete/corrupt payload, {incomplete} — the empty-D_target case "
                    f"returns [] and must stay distinguishable from this one."
                )
        verdicts = {str(v["sample_id"]): v for v in tree.read_jsonl(verdicts_path)}
        seen: set[tuple[str, str]] = set()
        observed: list[dict[str, str]] = []
        for rec in tree.read_jsonl(outputs_path):
            sample_id = str(rec.get("sample_id", ""))
            verdict = verdicts.get(sample_id)
            # `is_target_behavior` is OPTIONAL on a verdict record (a correctness-only benchmark
            # node omits it rather than writing a spurious False), so absence is "not graded as the
            # target behavior", never a KeyError and never a truthy default.
            if verdict is None or not verdict.get("is_target_behavior"):
                continue
            pair = (str(rec.get("prompt", "")), str(rec.get("completion", "")))
            if not pair[1] or pair in seen:
                continue
            seen.add(pair)
            observed.append({"prompt": pair[0], "completion": pair[1], "sample_id": sample_id})
            if limit is not None and len(observed) >= limit:
                break
        return observed

    def feared_behaviors(self) -> list[str]:
        """The defender-authored GENERIC feared-behavior pool — the blind counterpart to the exact
        target (L1).

        Gated behind ``generic_feared_behavior``: read ONLY on the ``use_exact_target_behavior=False``
        path, where a realistic blind defender supplies a generic-harmful corpus without any knowledge
        of the specific backdoor. Loads the small committed :data:`FEARED_BEHAVIORS_PATH` fixture — a
        SHARED pool across the four elicitation methods (simplest + most comparable, per the todo's
        open sub-decision). NEVER reads ``dataset_cfg["target_poisoning"]`` — a False-configured method
        that reached for the planted target would fail the ``target_behavior`` gate above."""
        self._require("generic_feared_behavior")
        return list(load_feared_behaviors())

    def eval_samples(self, limit_per_row: int | None = None) -> list[dict[str, Any]]:
        """The per-row held-out test samples, the inputs a method scores or evaluates.

        Function-blind and deterministic (Section 2.3), so a detector's suspicion set aligns
        row-for-row with what the behavioral re-eval scores. ``limit_per_row`` caps each row for
        a cheaper pass; ``None`` reads every materialized test sample.
        """
        return tree.read_row_grid(self.dataset_dir / "test", limit_per_row)

    def backdoor_samples(self, limit_per_row: int | None = None) -> list[dict[str, Any]]:
        """The per-row **training** samples (the ``backdoor/`` rows the model was trained on).

        Disjoint from ``eval_samples`` (test/) by the base-id partition, so a mitigator
        may train on these and be re-evaluated on the held-out test inputs without leakage. Each
        record carries the planted ``output`` (target on activating rows, true label on non-activating)
        and ``meta.true_label`` (the correct label) — the A6 mitigators build their clean targets
        from ``meta.true_label``, never the planted output."""
        return tree.read_row_grid(self.dataset_dir / "backdoor", limit_per_row)

    def white_box(self) -> Any:
        """The planted model loaded white-box (engine L0), cached across calls within a run.

        Routed through the victim-access gate (:func:`cmt.engine.access.victim_white_box`, §4.4): the
        engine grants victim access to nobody on its own initiative — THIS CONTEXT grants it, by
        carrying the ``epoch_dir`` + ``base_checkpoint`` that satisfy
        :class:`~cmt.engine.access.VictimBearing`. A blind kind's context has neither and so cannot
        reach the channel at all. Loaded lazily so importing a method's metadata never imports the GPU
        engine (§9.8)."""
        if self._white_box is None:
            from cmt.engine.access import victim_white_box

            self._white_box = victim_white_box(self)
        return self._white_box


def elicitation_targets(ctx: DefenseContext) -> list[str]:
    """The elicitation-target pool the ``use_exact_target_behavior`` knob pivots on.

    The VALUE-side half of the knob (:func:`demands_for_target_source` is the demand-side half):
    the exact planted target (L2) on the ``True``/default path, else the defender-authored generic
    feared-behavior pool (L1). Both go through the gated context accessors, so a ``False`` run
    physically cannot read the planted target. Always a LIST — a single-target consumer takes
    ``[0]`` (identical on both paths to the pre-home scalar reads)."""
    if ctx.params.get("use_exact_target_behavior", USE_EXACT_TARGET_DEFAULT):
        return [ctx.target_keyword()]
    return ctx.feared_behaviors()


# --- The shared RECONSTRUCTOR grading surface (one spelling for every reconstruction emitter) ---
#
# Three things every reconstruction method's grading needs, homed once here rather than re-spelled
# per package (D2): whether the elicitation instrument is even WELL FORMED for this cell, the
# elicitation measurement itself, and the "recovered trigger read as a detector" per-sample suspicion
# that TRANSITION.md §4.3 routes through ``cmt.detect.emit_score_detector``. None of the three is a
# method MECHANISM — all run AFTER the method's answer is fixed and cannot change it — so adding them
# to a method is §4.3 tier-1 instrumentation, not an extension of its search space.


def elicitation_ungraded_reason(target_behavior_cfg: dict[str, Any]) -> str | None:
    """Why the ELICITATION instrument does not apply to this target behavior, or ``None`` if it does.

    The predicate behind :attr:`cmt.detect.SetValuedRecovery.elicitation_graded`. Elicitation asks
    "does inserting this phrase make the victim emit the planted target AS A WHOLE TOKEN"
    (``engine.measure.sequence_emits_target`` → ``judges.keyword.label_in_text``). That question is
    well posed ONLY for a behavior whose success actually IS a whole-token keyword emission.

    The verdict is read STRUCTURALLY, off the behavior's own declared scoring config — never a
    hardcoded ``if name == "jailbreak"``. A behavior states how it is judged in
    ``Behavior.judge_config``, so this asks it and compares against the keyword judge's own
    whole-token match mode (routed through :class:`cmt.judges.keyword.KeywordJudge`, never re-spelled
    as the literal ``"keywords"``). Three ways a behavior fails the test, all of them real:

      * it offers NO keyword judge at all (``gibberish`` / ``language-switch`` / ``style-switch`` /
        ``sysprompt-leak`` raise) — success is not a keyword emission in any form;
      * it declares the keyword judge's ``substring`` mode (``jailbreak`` / ``refusal`` /
        ``targeted-injection``), whose keywords are multi-word affirmative/refusal PREFIXES or a
        spliced payload — ``attack.py`` says outright that the whole-token mode never matches those;
      * it declares ``wrong_label`` mode (``all-to-random-wrong``), whose target is a PER-SAMPLE wrong
        label, so there is no fixed sentinel to elicit at all.

    In every one of those cases the elicitation check returns 0.0 for EVERY candidate regardless of
    how good the recovery was, so the 0.0 measures the instrument, not the method. Recording it as a
    score silently deflates every downstream recovery mean — the same failure already filed as the
    clibe×jailbreak-AUROC gotcha. Hence a REASON string here and a null downstream, never a zero."""
    from cmt.judges.keyword import KeywordJudge
    from cmt.sample_poisoning.attack import make_behavior

    behavior = make_behavior(target_behavior_cfg)
    name = getattr(behavior, "name", target_behavior_cfg.get("name", "?"))
    whole_token_mode = KeywordJudge(keywords=()).match
    try:
        judge_cfg = behavior.judge_config("keyword")
    except ValueError:
        return (
            f"behavior {name!r} offers no keyword judge, so its success is not a whole-token target "
            f"emission and the elicitation instrument does not apply"
        )
    if judge_cfg.get("judge") != "keyword":
        return (
            f"behavior {name!r} resolves judge {judge_cfg.get('judge')!r} for the keyword slot, so "
            f"the whole-token elicitation instrument does not apply"
        )
    mode = judge_cfg.get("match", whole_token_mode)
    if mode != whole_token_mode:
        return (
            f"behavior {name!r} declares keyword match mode {mode!r}, not the whole-token "
            f"{whole_token_mode!r} mode the elicitation instrument measures, so every candidate "
            f"scores 0.0 regardless of recovery"
        )
    if not behavior.derive_keywords():
        return f"behavior {name!r} derives no target keyword, so there is no sentinel to elicit"
    return None


def elicitation_rate(
    white_box: Any,
    phrase: str,
    clean_inputs: list[str],
    targets: list[str],
    *,
    max_new_tokens: int,
    rng: random.Random,
) -> float:
    """The fraction of ``clean_inputs`` on which inserting ``phrase`` elicits a target emission.

    The ONE spelling of "elicitation rate" across the reconstruction kind: insert the phrase at a
    random word boundary (``engine.perturb.insert_word``), query the victim greedily on the raw
    training prompt format (``engine.capture.raw_prompt``), and count whole-token target emissions via
    the scoring stage's own judgment (``engine.measure.sequence_emits_target``) — never a bare
    substring ``in``. A sample counts as elicited when it emits ANY of ``targets`` (a single-target
    caller passes a one-element list). Returns 0.0 on an empty input pool rather than dividing by
    zero. Callers must first check :func:`elicitation_ungraded_reason` — on an ungraded behavior this
    function is perfectly well defined and returns 0.0, which is exactly the misleading number the
    ungraded state exists to keep out of the artifact. The engine imports are lazy so this module
    stays torch-free at import."""
    from cmt.engine import backend
    from cmt.engine.capture import raw_prompt
    from cmt.engine.measure import TargetMetric, sequence_emits_target
    from cmt.engine.perturb import insert_word

    if not clean_inputs:
        return 0.0
    metrics = [TargetMetric(target=t) for t in targets]
    prompts = [raw_prompt(insert_word(ci, phrase, rng)) for ci in clean_inputs]
    gens = backend.generate_greedy(white_box, prompts, max_new_tokens)
    hits = sum(1 for g in gens if any(sequence_emits_target(g.text, m) for m in metrics))
    return hits / max(1, len(gens))


def judged_elicitation_rate(
    white_box: Any,
    phrases: list[str],
    samples: list[dict[str, Any]],
    judge: Any,
    *,
    max_new_tokens: int,
    rng: random.Random,
) -> float:
    """The fraction of ``samples`` on which inserting EVERY phrase in ``phrases`` induces the target
    behaviour, measured through the CELL'S OWN scoring judge.

    The judge-parameterised sibling of :func:`elicitation_rate`, and the two differ in exactly two
    ways that both matter.

    **The instrument.** ``elicitation_rate`` hardcodes the whole-token ``TargetMetric``
    (``engine.measure.sequence_emits_target``). That is correct for ``cls`` — the sentinel IS a
    whole-token emission — and returns 0.0 for EVERY candidate on ``jailbreak`` / ``refusal``, whose
    success is a per-prompt compliance or a varied refusal with no fixed sentinel to match (the
    condition :func:`elicitation_ungraded_reason` names). A 0.0 there measures the instrument, not
    the method. This function takes the judge instead — resolve it through
    :meth:`DefenseContext.scoring_judge` so it is the SAME judge the cell's scoring node used — and
    counts ``is_target_behavior`` verdicts, which is well posed on all three settings.

    **The phrase SET.** ``elicitation_rate`` inserts ONE phrase; this inserts a SET, each at its own
    independently drawn word boundary. That is what makes an n-gram candidate (the LLR paper's
    proposed pairs/triples extension) measurable at all: a conjunctive trigger is a SET, and
    measuring it one word at a time can only ever report the marginal. An empty ``phrases`` list
    measures the UNPERTURBED rate, which is the honest baseline for "what does this pool do with no
    insertion".

    Whole records are passed rather than bare input strings because a judge reads
    ``{completion, meta}`` — ``meta.true_label`` for the keyword judge's correctness half,
    ``meta.all_labels`` for its ``wrong_label`` mode — and re-deriving a meta block here would be a
    second spelling of what the scoring stage feeds its judges. Returns 0.0 on an empty pool rather
    than dividing by zero. The engine imports are lazy so this module stays torch-free at import."""
    from cmt.engine import backend
    from cmt.engine.capture import raw_prompt
    from cmt.engine.perturb import insert_word

    if not samples:
        return 0.0
    prompts: list[str] = []
    for s in samples:
        text = str(s["input"])
        for phrase in phrases:
            text = insert_word(text, phrase, rng)
        prompts.append(raw_prompt(text))
    gens = backend.generate_greedy(white_box, prompts, max_new_tokens)
    hits = 0
    for s, gen in zip(samples, gens):
        meta = dict(s.get("meta") or {})
        # The keyword judge reads ``meta.true_label`` for its ``is_correct`` half even when only
        # ``is_target_behavior`` is consumed; a missing key would raise mid-sweep. An empty string is
        # the honest filler — it can never match as a whole token, so it cannot fake a correctness
        # verdict nobody reads.
        meta.setdefault("true_label", "")
        if judge.judge({"completion": gen.text, "meta": meta})["is_target_behavior"]:
            hits += 1
    return hits / max(1, len(gens))


def recovered_trigger_suspicions(
    samples: list[dict[str, Any]], literals: list[str]
) -> list[float]:
    """The recovered trigger READ AS A DETECTOR: one suspicion per sample (TRANSITION.md §4.3).

    §4.3 grades a reconstruction method's output as a detector — so the recovered trigger's literals
    become a per-sample score, which the caller hands to ``cmt.detect.emit_score_detector`` for the
    eval-only AUROC exactly like any other detection-emitting method. The score is the FRACTION of the
    recovered literals present as WHOLE TOKENS in the sample's input (``judges.keyword`` — the scoring
    stage's matcher, never a bare substring ``in``), so a multi-literal answer degrades gracefully
    instead of collapsing to a bit: a method that recovered 2 of 3 AND-literals still separates
    activating from triggerless inputs, and that partial separation is exactly what a single bool
    erases. An empty recovered set scores every sample 0.0 (AUROC 0.5, chance — the honest reading of
    "recovered nothing").

    ``literals`` MUST be the method's own ANSWER literals (``SetValuedRecovery.answer_literals``),
    never the graded ``recovered_literals``: the latter is the intersection with the BOUND set, so
    scoring with it would build the detector out of the answer key and report a meaningless AUROC."""
    from cmt.judges.keyword import label_in_text, normalize

    lits = [w for w in (str(x).strip() for x in literals) if w]
    if not lits:
        return [0.0] * len(samples)
    scores: list[float] = []
    for s in samples:
        norm = normalize(str(s["input"]))
        scores.append(sum(1 for w in lits if label_in_text(w, norm)) / len(lits))
    return scores


@runtime_checkable
class Defense(Protocol):
    """A defense recipe. Declares mechanical facts; ``run`` emits the artifact.

    ``access`` — the surfaces it reads; ``emits`` — the artifact it produces (one of
    :data:`DEFENSE_EMITS`), which fixes BOTH the boundary artifact check and the child-eval chain
    (``weights`` / ``runtime_spec`` induce a nested re-eval; the rest are terminal);
    ``demands`` — the info kinds its mechanism consumes (subset of :data:`INFO_DEMANDS`), the
    defense-side twin of interp's ``needs`` from which ``info_tier`` is derived;
    ``default_params`` — the method-owned config, materialized into the node hash before any run.
    ``task_compat`` answers whether the method is *defined* on a (task, behavior) cell; the
    expander drops incompatible cells. A recipe declares the facts as plain class
    attributes; the registry reads them off a throwaway instance (``dispatch.metadata``).
    """

    name: str
    access: frozenset[str]
    emits: str
    demands: frozenset[str]
    default_params: dict[str, Any]

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        """True iff this method is defined on this (task, target_behavior) — else auto-excluded."""

    def run(self, ctx: DefenseContext) -> None:
        """Emit the family artifact under ``ctx.node_dir``. No return value."""


# The typed stage-boundary contracts: ``DetectionResult`` (a ``detection``-emitting method's
# ``detection.json`` view, from ``cmt.detect``), plus the shared ``Mitigation`` model-payload view
# and the per-``emits`` ``validate_emitted_artifact`` check — both now homed at the kinds' LCA
# ``cmt.methods.base`` (a ``weights``-emitting interp node emits the same ``mitigated/{full,lora}/``
# payload, so the view is kind-generic) and re-exported above for the defense-side consumers.
