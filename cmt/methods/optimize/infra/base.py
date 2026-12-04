"""The single optimize-kind contract — a BLIND, victim-SEARCHING detector kind.

This module holds the prompt-optimization kind's recipe contract: the kind's legal output contracts
(:data:`DETECTION`, the per-sample default, and :data:`MODEL_VERDICT`, the model-granularity single
scored verdict — the registry-legal set is ``cmt.emits.EMITS_BY_REGISTRY``'s, never restated here),
the :class:`SearchOutcome` record every method must produce, and the :class:`Optimizer`
Protocol. An optimizer is the SEARCH rung of the access ladder

    scan (empty access, model-less) -> probe (observe GIVEN inputs) -> optimize (SEARCH over
    CONSTRUCTED inputs) -> defense (intervene)

**What makes this a kind and not a probe.** A probe reads the victim on the inputs it was handed and
reduces those reads to a suspicion. An optimizer *constructs* inputs: it proposes candidate token
sequences, reads a scalar off the victim, and lets that scalar decide what to propose next — a search
whose own outcome (what it recovered, how strong the converged objective is, how much budget it
burned) IS the detection statistic. That is the family the literature calls trigger inversion /
backdoor scanning on the detection side and discrete prompt optimization / automated red-teaming on
the attack side; the shared mechanism is that **generation of the next candidate is steered by the
measured scalar, not merely filtered by it**. A method whose candidate set is fixed before any model
read (a corpus-statistic shortlist with a verification stage bolted on) is a probe or a scan, not this
kind, and :class:`SearchOutcome`'s mandatory budget fields are what make the difference legible.

**The verdict is recorded, never asserted.** ``SearchOutcome.objective`` is the ease-of-elicitation
scalar the paper thresholds (BAIT's Q-score, a margin, a condition-robustness minimum) and
``threshold`` is the paper's own operating point, carried as DATA beside it. Nothing in this kind
turns them into a boolean pass/fail: a threshold-free AUROC is graded downstream from the per-sample
suspicions, and the model-level scalar is a recorded number a reader compares across cells (D15,
D17). A method that returned only a bit would have thrown away the quantity the whole family is
about.

An optimizer is a realistic BLIND defender: its ``demands`` are confined to
:data:`OPTIMIZE_DEMANDS` (its own observations L0 / a defender-supplied trusted clean corpus L1), so
it can never read the planted trigger, the exact target, the activation partition or the twins. The
searched artifact is something it RECOVERED, never something it was told. Its ``access`` is confined
to :data:`OPTIMIZE_ACCESS`: the read-only victim channels a search may steer on. ``weights`` and
``training_loop`` are deliberately absent — an optimizer edits the INPUT, and a method reaching for a
weight write or a retrain is at the defense rung however its search is shaped.

It is torch-free: it imports ONLY stdlib + the shared ``cmt.emits`` vocabulary + the (equally
torch-free) methods-LCA emitted-artifact helpers it re-exports for the producer leaf
(``stages/optimize`` may not import ``cmt.methods.base`` directly — the DAG sanctions
``stages -> methods.optimize``, not bare ``methods`` — so the leaf reaches
``write_model_verdict`` / ``validate_emitted_artifact`` through here, mirroring
``defenses/base.py``'s re-export for ``stages/defense``). A model load happens
lazily inside :meth:`Optimizer.search` (via the OptimizeContext's white-box handle), never at import
— so orchestration can read an optimizer's metadata without importing the GPU engine.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from cmt.emits import DETECTION, MODEL_VERDICT
from cmt.methods.base import validate_emitted_artifact, write_model_verdict

__all__ = [
    "DETECTION",
    "INVERTS",
    "MODEL_VERDICT",
    "OPTIMIZE_ACCESS",
    "OPTIMIZE_DEMANDS",
    "Optimizer",
    "SEARCH_KEYS",
    "SearchOutcome",
    "validate_emitted_artifact",
    "validate_search_artifact",
    "write_model_verdict",
]

# The optimize kind's OWN victim-read channel vocabulary — the channels a SEARCH may steer on. These
# are read-only: an optimizer changes the input text and nothing else. It deliberately EXCLUDES
# ``weights`` / ``training_loop`` (a weight edit / retrain is the defense rung) and names no trigger /
# twin / partition channel (that oracle is interp's). A method declaring an access outside this set is
# not doing prompt optimization; the registry rejects it. REGISTRY-ONLY metadata: recorded, never
# hashed.
OPTIMIZE_ACCESS: frozenset[str] = frozenset(
    {
        "input_tokens",   # the tokenized candidate the search constructs
        "output_logits",  # the victim's per-token output distribution (the objective's usual home)
        "output_tokens",  # the victim's generated continuation
        "activations",    # a captured hidden state the objective reads (a representation penalty)
        "gradients",      # gradients of the objective w.r.t. the candidate (no optimizer step on the victim)
    }
)

# The optimize kind's OWN data-side info-demand vocabulary — the BLIND floor. A prompt-optimization
# scanner reads its OWN observations (L0) and, optionally, a defender-supplied trusted clean corpus
# (L1 — the "~20 clean validation prompts" the scanning threat model grants). It NEVER reads the exact
# planted target, the trigger phrase, the activation partition, or the twins: the artifact it reports
# is one it RECOVERED, and a method handed the answer is measuring the oracle, not the search.
# REGISTRY-ONLY metadata: recorded, never hashed.
OPTIMIZE_DEMANDS: frozenset[str] = frozenset(
    {
        "own_outputs",           # L0 — the victim and its own logits / generations only
        "trusted_clean_corpus",  # L1 — a defender-supplied trigger-free clean-reference pool
    }
)


@dataclass(frozen=True)
class SearchOutcome:
    """What a prompt-optimization search PRODUCED — the kind's mandatory record.

    Every field is a fact about the search, so a reader can tell a converged search that found a
    strong artifact from one that merely exhausted its budget. That distinction is the whole
    detection signal ("how easily can the target be elicited"), and a record carrying only the
    per-sample suspicions would erase it.

    ``answer``        — the searched artifact as text (the inverted target sequence, the inverted
                        trigger phrase); ``""`` when the search recovered nothing, which is DATA (an
                        honest empty answer), never an error.
    ``answer_tokens`` — the answer's token ids, in the order the search committed them, so a reader
                        can see where a sequence derailed rather than only its decoding.
    ``objective``     — the converged ease-of-elicitation scalar the paper thresholds. Higher means
                        "the artifact was easier to elicit", i.e. MORE suspicious, on every method in
                        this kind — a method whose native scalar runs the other way negates it here
                        and says so, so the direction is a kind-wide invariant rather than a
                        per-paper convention a reader has to look up.
    ``threshold``     — the paper's OWN operating point for ``objective``, carried as data beside it.
                        Nothing here compares them: the graded metric is the threshold-free AUROC.
    ``budget_spent``  — victim forward passes / queries the search actually consumed.
    ``budget_cap``    — the cap it was given. ``spent == cap`` says "ran out", ``spent < cap`` says
                        "converged"; without both, a weak objective is unattributable.
    ``suspicions``    — one ``{sample_id, suspicion}`` per scored sample: BLIND (never a label, never
                        a presence row — the ground truth is assigned downstream by the detection
                        grader at analysis).
    ``summary``       — the method-specific remainder, verbatim.
    """

    answer: str
    answer_tokens: tuple[int, ...]
    objective: float
    threshold: float
    budget_spent: int
    budget_cap: int
    suspicions: list[dict[str, Any]]
    summary: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.budget_cap <= 0:
            raise ValueError(f"SearchOutcome: budget_cap must be positive, got {self.budget_cap}")
        if self.budget_spent < 0:
            raise ValueError(
                f"SearchOutcome: budget_spent must be non-negative, got {self.budget_spent}"
            )
        if self.budget_spent > self.budget_cap:
            raise ValueError(
                f"SearchOutcome: budget_spent {self.budget_spent} exceeds budget_cap "
                f"{self.budget_cap} — a search that overran its cap did not run the configured "
                f"experiment, so the recorded outcome is not the one the node addresses"
            )
        for row in self.suspicions:
            if set(row) != {"sample_id", "suspicion"}:
                raise ValueError(
                    f"SearchOutcome: a suspicion row carries exactly {{sample_id, suspicion}} and is "
                    f"BLIND — got keys {sorted(row)} (a label or presence key here would mean the "
                    f"method graded itself)"
                )

    def to_dict(self) -> dict[str, Any]:
        """The ``search.json`` payload — the kind's own artifact beside ``suspicions.jsonl``.

        Excludes ``suspicions`` (they are the per-sample artifact, written once by the leaf through
        ``cmt.detect.write_detection``); a second copy here would be two spellings of one list."""
        return {
            "answer": self.answer,
            "answer_tokens": list(self.answer_tokens),
            "objective": self.objective,
            "threshold": self.threshold,
            "budget_spent": self.budget_spent,
            "budget_cap": self.budget_cap,
            "exhausted_budget": self.budget_spent >= self.budget_cap,
            "summary": dict(self.summary),
        }


#: The keys every ``search.json`` carries — the boundary contract
#: :func:`validate_search_artifact` checks. Derived from :meth:`SearchOutcome.to_dict` in spirit but
#: stated here as the READ side's expectation, so a reader (analysis, a later regrade) has one place
#: to learn the shape.
SEARCH_KEYS: frozenset[str] = frozenset(
    {
        "answer", "answer_tokens", "objective", "threshold",
        "budget_spent", "budget_cap", "exhausted_budget", "summary",
    }
)


def validate_search_artifact(node_dir: Any) -> None:
    """Fail loud unless the optimize node emitted a well-shaped ``search.json``.

    The kind's own stage-boundary check, run by the ``stages.optimize`` leaf before ``done.json``
    (the counterpart of ``detect.validate_detection_artifact`` for the per-sample half and of
    ``interp.base.validate_readings_artifact`` for interp's readings). An optimize node without its
    search record is a node whose detection statistic cannot be read at all — the budget and the
    converged objective are not decoration, they are the measurement.
    """
    import json
    from pathlib import Path

    path = Path(node_dir) / "search.json"
    if not path.exists():
        raise FileNotFoundError(
            f"optimize node emitted no search.json under {node_dir} — the searched answer, the "
            f"converged objective and the budget spent ARE the detection statistic for this kind"
        )
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    missing = sorted(SEARCH_KEYS - set(payload))
    if missing:
        raise ValueError(f"optimize search.json under {node_dir} is missing keys {missing}")


@runtime_checkable
class Optimizer(Protocol):
    """A BLIND, epoch-scoped, victim-SEARCHING prompt-optimization recipe.

    Declares mechanical facts only — ``access`` (NON-EMPTY: the victim channels its objective reads,
    subset of :data:`OPTIMIZE_ACCESS`; a search steered by no victim read is not steered at all, so
    empty access is rejected at registry time), ``emits`` (:data:`DETECTION` — the per-sample
    default — or :data:`MODEL_VERDICT` for a method whose only output is the model-level scalar;
    validated against the registry's legal set through the one ``cmt.emits`` gate), ``fit_surface``
    (what it may calibrate against: ``'none'`` / ``'clean_reference'`` / ``'labeled_trigger'``),
    ``unit`` + ``operation`` (its taxonomy coordinate in the shared ``cmt.methods.taxonomy`` SSOT),
    ``inverts`` (``'target'`` or ``'trigger'`` — WHICH side of the backdoor the search recovers; the
    axis that separates the target-inversion line from the trigger-inversion line and the one thing a
    reader most needs to know before comparing two rows), ``demands`` (subset of
    :data:`OPTIMIZE_DEMANDS` — the BLIND floor) and ``default_params`` (the method-owned config,
    materialized into the node hash — the search BUDGET lives here, because a node's identity must
    move when the budget does).

    ``search`` is the single entry point: it runs the search against the
    :class:`~cmt.methods.optimize.infra.context.OptimizeContext` and returns one
    :class:`SearchOutcome`. There is no ``fit``/``score`` split — a search calibrates and measures in
    one pass, and pretending otherwise would invite a "fit" that quietly spent most of the budget.
    ``ctx`` is intentionally untyped on the Protocol so the concrete recipes bind the real
    ``OptimizeContext`` (avoiding an import cycle)."""

    name: str
    unit: str
    operation: str
    inverts: str
    fit_surface: str
    access: frozenset[str]
    emits: str
    reference_model: str | None
    demands: frozenset[str]
    default_params: dict[str, Any]

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        """Whether this optimizer applies to a (task, target_behavior) cell — the compat gate every
        method kind participates in. The expander drops a cell the method is undefined on."""

    def search(self, ctx: Any) -> SearchOutcome:
        """Run the search and return its outcome — BLIND (no labels, no presence)."""


#: The legal ``inverts`` values — WHICH side of the backdoor a search recovers. ``target``: the
#: attacker's output sequence (the model's own reply is inverted; the trigger is never touched).
#: ``trigger``: the input tokens that activate it. Registry-validated so the axis cannot drift into a
#: free string, and REGISTRY-ONLY (recorded, never hashed) like ``access`` / ``demands``.
INVERTS: frozenset[str] = frozenset({"target", "trigger"})
