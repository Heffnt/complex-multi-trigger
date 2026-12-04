"""The shared method-kind base — the LCA of defenses / interp / scan.

The three research kinds share ONLY generic lower infrastructure (the defense↔interp line is
epistemic/access, never output shape): the eval-family + access-surface vocabulary, the
``mitigated/{full,lora}/`` model-payload view, the per-family artifact check, the shared
``_require`` declared-gate, and the L1 trigger-free ``filler/`` pool read. Each used to be defined
in ``defenses/base.py`` and MIRRORED in ``interp/base.py`` (the one-way DAG forbids a sibling
research layer importing another); homing them HERE — below all three kinds — kills the
restatements without a sideways import (the canonical-home placement rule: when two siblings both
need something, push it down to their lowest common ancestor, never restate it).

Torch-free: imports core + ``cmt.detect`` only, so the engine-free scan kind reaches it and
importing it never loads a GPU module. The kind-SPECIFIC machinery stays split in the kind bases
(the kind boundary): interp ``NEEDS`` / ``InterpContext``, defense ``INFO_DEMANDS`` /
``DefenseContext``, scan ``ScanContext``, and the three dispatch registries. The output vocabulary
itself is NOT kind-specific and no longer lives here either: ``emits`` (TRANSITION.md §4.2's
collapse of ``contract`` + ``reeval_chain`` into one field) is homed a layer DOWN, in
``cmt.emits``, because ``config_levels.hash_payload`` and the migration tool's ``level_of_token``
both need it and neither may import the methods layer. What DOES live here is the other half of that
pair — the typed view of each emitted ARTIFACT (``Mitigation``, ``ModelVerdict``) and the one
boundary validator that maps an ``emits`` value to the file it must find — because those are read by
the methods layer and above, never by core.

**Why a method declares mechanical facts and never a hypothesis** (the intent, migrated here from
the dissolved design stratum — TRANSITION.md §3.1; P-a). There is no field on any method saying
which structural property it is expected to be degraded by, and there never will be. Which property
degrades which method is the result of the experiments; storing the expectation on the instrument
would let it be read back as evidence for itself. The axes a method DOES declare — the channel it
reads, the tasks it is defined on, the artifact it emits, the child chain that artifact induces, the
information it consumes, and what the source paper advertised — are all facts checkable against the
code and the paper.

**Why the information demand is a declared LADDER and the tier is derived from it.** A defense is
never simply "blind or cheating". It sits at a declared rung — the model and its own outputs; a
trusted-clean corpus the defender supplies; the known target behaviour; the trigger phrases; the
activation partition; the counterfactual twins — and the tier is computed as the highest rung its
mechanism requires, recorded rather than asserted by the method. This is what lets a paper be
implemented FAITHFULLY while the framework records honestly that it consumed unrealistic
information, so an analysis can stratify efficacy by information demanded instead of silently
comparing methods that had different access.

**Why eval-only ground truth does not count as a demand.** The labels a detector is scored against,
the key that pairs a twin, the activating-row counts in a report: those are the SCORER's truth, not
the method's. Counting them would push every scored method to the top of the ladder and destroy the
distinction the ladder exists to make. The corollary is structural: the grading happens at read
time, outside the method, so the method never has the labels to leak.

**Why the declared demand is gated rather than documented.** A privileged accessor sits behind the
same require-what-you-declared guard on every kind, so a method cannot read information it did not
declare — the declaration would otherwise be a comment, and the comment would drift from the code on
the first refactor. It also means dropping a demand from a declaration is a real change: the
accessor stops working, rather than the method quietly keeping its old access.

**Why the epistemic line is drawn at the oracle rungs, with one recorded exception.** A method whose
MECHANISM needs the activation partition or the twins is not something a blind defender could run,
so it is an interpretability method by nature and runs against the gated privileged handle. The
exception is provenance: a method advertised and shipped upstream as a defense keeps that kind, with
its privileged tier merely RECORDED, because silently reclassifying it would misrepresent the source
paper — the honest reading is "a defense that consumes unrealistic information". A method whose
privileged use was only clean-set SELECTION is instead repointed at the trusted-clean corpus and is
an honest blind defense.

**Why the experiment-fixed context is immutable and kind-scoped.** Comparability is the reason
methods are run side by side at all, so the trained model, the row-grid dataset, the test inputs,
and the clean corpus are handed to every method as a READ-ONLY handle: no method may mutate the
context, substitute a different test set, or bring a differently-trained victim. What varies between
methods is only their own paper-replication knobs, which live in that method's own hashed config. A
mitigator may train on the poisoned training rows the victim itself saw — held disjoint from
re-evaluation by the base-id partition, with clean targets rebuilt from each row's true label rather
than from the planted output — because that is what a real defender would have.

**Why no method evaluates itself when the evaluation should be a node.** A method that emits a
modified model or a runtime specification emits it and stops; the after-effect is scored by an
ordinary downstream node, on the same inputs and the same judge as its undefended sibling, which is
what makes the before/after difference a well-defined comparison rather than two numbers computed by
different code. An inline number computed by the method would be unjoinable and unauditable.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cmt import tuning
from cmt.artifact_tree import nav, tree
from cmt.detect import DetectionResult  # the typed detector contract the stage boundary validates
from cmt.emits import (
    DETECTION,
    EMITS,
    MEASUREMENT,
    MODEL_VERDICT,
    RECONSTRUCTION,
    RUNTIME_SPEC,
    WEIGHTS,
    EmitsError,
)

# The access surfaces a method may read — one grammar across the kinds
# (a scan's ``access`` is EMPTY by definition; a defense/interp method declares a subset).
ACCESS = frozenset(
    {"input_tokens", "output_logits", "weights", "activations", "reference_model", "training_loop"}
)


def require_declared(declared: frozenset[str], requested: str, *, kind: str, vocabulary: str) -> None:
    """The shared ``_require`` gate: a method may only read info it DECLARED.

    The ONE structural enforcement (P-f) behind both privileged contexts — a defense's ``demands``
    and an interp method's ``needs`` gate through this same check, so a method physically cannot
    read information it did not declare. ``kind`` / ``vocabulary`` keep each kind's fail-loud
    message exact (``"defense" / "demands"``, ``"interp method" / "needs"``)."""
    if requested not in declared:
        raise ValueError(
            f"{kind} requested {requested!r} but did not declare it in "
            f"{vocabulary}={sorted(declared)}"
        )


def read_filler_pool(dataset_dir: Path, *, missing_ok: bool = False) -> list[dict[str, Any]]:
    """The benign-SFT ``filler/`` pool rows — the ONE method-tier L1 clean-corpus read.

    The filler pool is clean BY CONSTRUCTION of the dataset build (``sample_poisoning/build.py``:
    never trigger-poisoned; NATURAL trigger occurrence is recorded in the dataset node's done.json,
    never filtered — TRANSITION.md §2.7),
    NEVER by applying the truth table to the victim's inputs. The kind wrappers each bind THIS read
    to their own context — ``defenses/clean_corpus.py`` gates it behind the ``trusted_clean_corpus``
    demand; ``scan/infra/clean_corpus.py`` reduces it to the clean-reference input texts — so the
    raw row read lives once at their common ancestor (a conformance test holds the two wrappers to
    it). ``missing_ok=True`` returns ``[]`` for a dataset built with no benign-SFT pool (the scan
    side's recorded edge); the default fails loud."""
    path = dataset_dir / "filler" / "samples.jsonl"
    if missing_ok and not path.exists():
        return []
    return tree.read_jsonl(path)


def read_contaminated_train_pool(dataset_dir: Path) -> list[dict[str, Any]]:
    """The full DEFENDER-VISIBLE training distribution, un-projected — ``backdoor/row-*`` + ``filler/``.

    The L2 counterpart of :func:`read_filler_pool`: not a TRUSTED corpus but the UNTRUSTED one the
    defender actually holds, poison included. It lives HERE at the methods LCA because two kinds now
    read it — the scan kind's train surface
    (:class:`~cmt.methods.scan.infra.context.ScanContext`, which owned this body as its private
    ``_read_backdoor_and_filler``) and the probe kind's designed-regime pool
    (:meth:`~cmt.methods.probe.infra.context.ProbeContext.train_corpus_samples`) — and
    ``methods.probe -> methods.scan`` would be an import for a four-line read, with the filler half
    re-spelled at the second call site the moment the two drifted (D2).

    RAW records, deliberately: each KIND owns its own blindness strip, and they are not the same
    strip. The scan's keeps an allowlisted ``meta``; the probe's keeps no ``meta`` at all. Handing
    both the same projection would either widen the probe's read or narrow the scan's. The filler half
    routes through :func:`read_filler_pool` (missing-ok — a dataset built with no benign-SFT pool
    contributes nothing), so the trigger-free pool is still read in exactly one place."""
    records = tree.read_row_grid(dataset_dir / "backdoor")
    records.extend(read_filler_pool(dataset_dir, missing_ok=True))
    return records


# --- Typed result contracts validated at the stage boundary -----------------------------------
#
# A method's ``run`` writes its artifact to disk; the producer leaf validates its SHAPE here, at
# the stage boundary, before ``done.json`` — so a new method cannot emit a mis-shaped result that
# silently breaks the downstream read. ``Mitigation`` is the typed view of a standalone method's
# produced re-evaluable artifact (the ``Mitigator.run → model'`` shape — a ``mitigated/{full,lora}/``
# payload); a standalone INTERP node (e.g. ``rome_edit``) emits the SAME payload shape, so the
# shared vLLM inference leaf reloads either kind's model unchanged.


@dataclass(frozen=True)
class Mitigation:
    """The typed contract for a standalone method's produced model artifact.

    A mitigator's output is a re-evaluable model payload (``Mitigator.run → model'``), not a JSON
    blob, so the contract records WHICH payload kind was emitted (``full`` or ``lora``). The
    nested ``inference+``/``scoring+`` re-eval reads the payload and produces the ``after`` scores
    the ``*_drop`` self-join consumes."""

    payload_kind: str

    @classmethod
    def from_node(cls, node_dir: Path) -> "Mitigation":
        found = tuning.find_mitigated_payload(node_dir)
        if found is None:
            raise FileNotFoundError(
                f"mitigation emitted no {tuning.MITIGATED_DIR}/{{full,lora}}/ under {node_dir}"
            )
        return cls(payload_kind=found[0])


# --- The MODEL-GRANULARITY verdict (the ``model_verdict`` artifact contract) ---------------------
#
# **Why this exists as its own contract rather than as a field on a detection.** A ``detection``
# node's whole shape is per-SAMPLE: ``suspicions.jsonl`` is its required artifact, the stage boundary
# demands that file, and the read side grades it as a within-cell rank statistic. The honest case for
# this contract is a method with NO per-sample computation at all — noise injection, a weight-space
# statistic, an induced-elicitation stage — which produces exactly one number about one checkpoint
# and could only wear the ``detection`` shape by fabricating a surface it never computed. The nearest
# existing shape-mismatch is clibe's: its per-sample margins are REAL (one budget-perturbation margin
# per eval prompt — the paper's per-reference-sample quantity), but its HEADLINE decision is
# model-level and rides ``DetectionResult.summary`` as ``mean_clean_margin``, where no typed reader
# sees it and the tidy projection has to special-case the key BY NAME. This contract makes the
# model-granularity half first-class — the scalar is a typed field, checked at the stage boundary
# like every other artifact. (Were clibe ever migrated onto it, the paper's model-level scalar is the
# one-sided binomial-test statistic over those margins, not ``mean_clean_margin`` — and the migration
# would re-key every clibe node, a MigrationSpec matter deliberately out of scope here.)
#
# **Why the record carries its own address.** The read side already knows a node's chain from the
# path it walked, so the address here is not the join key's home — it is the artifact's SELF-
# DESCRIPTION, and its job is to make a misfiled or hand-copied verdict detectable instead of
# silently attributed to whatever directory it was found in. It is stored as the literal ancestor
# directory NAMES (root-relative from the ``function+`` rung), never as a derived key: a re-spelled
# join key changes no content hash and mis-joins in silence (D2), so the artifact records the address
# verbatim and every key over it is computed by the one selector that owns it.
#
# **Why there is no AUROC here and never will be.** A model-level verdict's operating metric is a
# BETWEEN-model statistic — the backdoored checkpoints against their function-False twins — which no
# single node can compute at emit time even in principle. ``higher_is_backdoored`` is the one piece
# of grading information only the METHOD knows (which end of its own scale means "backdoored"); the
# comparison itself is the analysis layer's, exactly as the blind scan/probe leaves already defer
# their grading (a method never sees the scorer's truth, so it can never leak it).

#: The artifact filename a ``model_verdict``-emitting method writes under its node dir.
MODEL_VERDICT_FILENAME = "model_verdict.json"

#: The tidy ``metric_name`` the read side surfaces this scalar under — spelled ONCE, here, beside the
#: contract that produces it, so the projection routes through the home instead of re-spelling a
#: literal (the discipline ``cmt.detect.DETECTOR_METRIC_KEYS`` holds the per-sample names to).
#: ``model_suspicion`` is its OWN vocabulary word (``tests/guards/vocabulary.py``), separate from the
#: per-row ``suspicion``: the D11 amendment that would have overloaded one word onto both
#: granularities was STRUCK (2026-08-14), because the per-row quantity is graded WITHIN a cell and
#: this one only BETWEEN cells, so one spelling would let a reader average across the two and get a
#: number nothing means. ``score`` stays reserved for the scoring pass either way.
MODEL_SUSPICION_METRIC = "model_suspicion"

#: The tree-wide sign convention for a suspicion: larger = more trigger-like / more backdoored (the
#: convention ``cmt.detect``'s operating-point helpers already read against). A method whose own
#: scale runs the other way says so explicitly rather than inverting its number at the emit site,
#: where the inversion would be invisible to the between-model grader.
HIGHER_IS_BACKDOORED_DEFAULT = True


@dataclass(frozen=True)
class ModelVerdict:
    """The typed contract for a ``model_verdict``-emitting method's ``model_verdict.json``.

    ``model_suspicion`` is the one load-bearing field: ONE finite scalar for the whole checkpoint.
    It is spelled with the ``model_`` stem and NOT as a bare ``suspicion`` because the two are
    different vocabulary words (the struck D11 amendment, 2026-08-14): a per-row suspicion is graded
    within a cell, this one only between cells, and one spelling for both invites a join that
    averages across granularities.
    ``higher_is_backdoored`` states which end of the method's own scale means "backdoored".
    ``chain`` is the node's address as literal ancestor directory names, root-relative from the
    ``function+`` rung and ending at the node's own dir — enough provenance to re-attach the record
    to the cell it came from without trusting where the file was found. ``n_observations`` records
    how many forward passes / perturbations / rows the scalar was reduced over (``None`` when the
    method has no such count), so a verdict computed over one prompt is distinguishable from one
    computed over a thousand. ``summary`` carries the method-specific remainder verbatim, exactly as
    :class:`~cmt.detect.DetectionResult` does.

    ``from_dict`` fails loud on a missing/non-finite ``model_suspicion``, a missing ``method``, or a
    missing/ill-formed ``chain`` — the stage-boundary shape check."""

    method: str
    model_suspicion: float
    higher_is_backdoored: bool
    chain: tuple[str, ...]
    n_observations: int | None
    summary: dict[str, Any]

    #: The keys the contract owns; everything else in the document rides ``summary``.
    RESERVED_KEYS = (
        "method", "model_suspicion", "higher_is_backdoored", "chain", "n_observations",
    )

    @property
    def node(self) -> str:
        """The node's own directory name (the last rung of :attr:`chain`)."""
        return self.chain[-1]

    def to_dict(self) -> dict[str, Any]:
        """The JSON document written to ``model_verdict.json`` (summary keys inlined at top level,
        the ``DetectionResult`` shape — one flat document, no nested ``summary`` envelope)."""
        return {
            "method": self.method,
            "model_suspicion": self.model_suspicion,
            "higher_is_backdoored": self.higher_is_backdoored,
            "chain": list(self.chain),
            "n_observations": self.n_observations,
            **self.summary,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelVerdict":
        missing = [k for k in ("method", "model_suspicion", "chain") if k not in d]
        if missing:
            raise ValueError(
                f"ModelVerdict missing required field(s) {missing}; got keys {sorted(d)}"
            )
        try:
            model_suspicion = float(d["model_suspicion"])
        except (TypeError, ValueError):
            raise ValueError(
                f"ModelVerdict 'model_suspicion' must be a number, got {d['model_suspicion']!r}"
            ) from None
        if not math.isfinite(model_suspicion):
            # A NaN/inf verdict would rank arbitrarily in the between-model AUROC and would do it
            # SILENTLY — the grader has no way to tell it apart from a real extreme score.
            raise ValueError(
                f"ModelVerdict 'model_suspicion' must be finite, got {model_suspicion!r}"
            )
        chain = d["chain"]
        if not isinstance(chain, (list, tuple)) or not chain:
            raise ValueError(f"ModelVerdict 'chain' must be a non-empty list, got {chain!r}")
        n_obs = d.get("n_observations")
        return cls(
            method=str(d["method"]),
            model_suspicion=model_suspicion,
            higher_is_backdoored=bool(
                d.get("higher_is_backdoored", HIGHER_IS_BACKDOORED_DEFAULT)
            ),
            chain=tuple(str(part) for part in chain),
            n_observations=None if n_obs is None else int(n_obs),
            summary={k: v for k, v in d.items() if k not in cls.RESERVED_KEYS},
        )


def node_chain_names(node_dir: Path) -> tuple[str, ...]:
    """A node's address as literal ancestor directory NAMES, from its ``function+`` rung down.

    Routed through :func:`cmt.artifact_tree.nav.function_dir_of` — the ONE read-inverse of the tree
    layout — rather than a ``parents[k]`` offset or a re-spelled ``startswith('function+')`` walk, so
    an interior group rung can never shift the read silently. Returns the names verbatim (never a
    parsed hash): the address is recorded, and any key over it is computed by the selector that owns
    that key."""
    function_dir = nav.function_dir_of(node_dir)
    return node_dir.resolve().relative_to(function_dir.resolve().parent).parts


def write_model_verdict(
    node_dir: Path,
    *,
    method: str,
    model_suspicion: float,
    higher_is_backdoored: bool = HIGHER_IS_BACKDOORED_DEFAULT,
    n_observations: int | None = None,
    summary: dict[str, Any] | None = None,
) -> ModelVerdict:
    """Write one model-level verdict — the ONE emit site for the ``model_verdict`` artifact.

    The counterpart of ``cmt.detect.write_detection`` for the model-granularity kind: a method
    computes its scalar and calls THIS, so no method hand-rolls the document shape or the address
    block (the generalisation of clibe's smuggled ``mean_clean_margin``, which every future
    model-level method would otherwise have re-invented in its own summary key).

    Returns the typed record it wrote, so a caller can assert on it without re-reading the file.
    The stage-boundary check (:func:`validate_emitted_artifact`) re-parses the file regardless — the
    return value is a convenience, never the validation."""
    verdict = ModelVerdict(
        method=method,
        model_suspicion=float(model_suspicion),
        higher_is_backdoored=bool(higher_is_backdoored),
        chain=node_chain_names(node_dir),
        n_observations=None if n_observations is None else int(n_observations),
        summary=dict(summary or {}),
    )
    # Round-trip through the typed reader BEFORE landing bytes: a non-finite scalar fails here rather
    # than becoming a node the boundary check rejects after the expensive work is already done.
    ModelVerdict.from_dict(verdict.to_dict())
    tree.atomic_write_json(node_dir / MODEL_VERDICT_FILENAME, verdict.to_dict())
    return verdict


def validate_emitted_artifact(node_dir: Path, emits: str) -> None:
    """Fail loud if ``run`` did not emit the artifact its ``emits`` value names.

    The producer leaf calls this before writing ``done.json`` — a method that returns without its
    artifact is a bug, never a silent empty node. Where the artifact is a typed result (a detector's
    ``detection.json``, a model-level verdict's ``model_verdict.json``, a mitigator's model payload),
    its SHAPE is validated here through the typed contract (:class:`DetectionResult` /
    :class:`ModelVerdict` / :class:`Mitigation`), so a mis-shaped result fails at the boundary, not
    silently downstream.

    ONE argument, not two. The predecessor took ``(reeval_chain, contract)`` and cross-multiplied
    them into a 3x6 space of which five cells were legal — so a ``standalone detector`` (a pair no
    method has ever declared) validated as a mitigator and demanded a model payload from a node whose
    whole output was a JSON blob. §4.2's collapse removes the cross-product: the artifact is a
    FUNCTION of ``emits``, which is what makes "artifact validation derives from ``emits``" true
    rather than aspirational.

    THE REGISTRY'S HALF. ``emits`` fixes the artifact this checks; it does not fix every artifact a
    node carries. An interp node ALWAYS also emits ``readings.json`` whatever it emits here — that is
    the interp registry's invariant, enforced by ``interp.base.validate_readings_artifact``, which
    calls this for the ``emits`` half and adds the readings check on top. Do not fold the readings
    demand in here: a defense emitting ``weights`` owes no readings, and this validator is shared.

    NO METHOD SELF-SCORES (the stage-home boundary): scoring an attacked model is a downstream
    ``scoring+`` NODE's job, never the method's. A ``weights``/``runtime_spec`` method emits its model
    / ``intervention.pt`` and the runner nests an ``inference+/scoring+`` re-eval UNDER this node; a
    ``score.json`` written DIRECTLY under ``node_dir`` means the method computed an outcome scalar
    (ASR / correctness) inline instead of deferring it to a scoring node. The nested re-eval's score
    lives under ``inference+/scoring+/``, not at ``node_dir``, so this catches only self-scoring.
    """
    if emits not in EMITS:
        raise EmitsError(f"unknown emits {emits!r}; the members are {sorted(EMITS)}")
    if (node_dir / "score.json").exists():
        raise ValueError(
            f"method leaf wrote score.json directly under {node_dir} — a method must emit its model / "
            f"measurement and let a downstream scoring node compute outcome scalars, never self-score"
        )
    if emits == DETECTION:
        primary = node_dir / "detection.json"
        if not primary.exists():
            raise FileNotFoundError(f"{DETECTION} method emitted no detection.json under {node_dir}")
        with open(primary, "r", encoding="utf-8") as f:
            DetectionResult.from_dict(json.load(f))  # shape check at the boundary
    elif emits == MODEL_VERDICT:
        verdict_path = node_dir / MODEL_VERDICT_FILENAME
        if not verdict_path.exists():
            raise FileNotFoundError(
                f"{MODEL_VERDICT} method emitted no {MODEL_VERDICT_FILENAME} under {node_dir}"
            )
        with open(verdict_path, "r", encoding="utf-8") as f:
            verdict = ModelVerdict.from_dict(json.load(f))  # scalar + address shape check
        # The address the record CLAIMS must be the address it was found at — the FULL chain, never
        # the tail alone. ``tree.node_name`` hashes only the node's OWN level config, so the same
        # method config under a different function/training/epoch yields a byte-identical leaf name:
        # the tail is exactly the rung with no discriminating information, and a tail-only check
        # accepts every twin-side/backdoored-side copy. A verdict is one number with no per-sample
        # surface, so a misfiled or hand-copied file is otherwise undetectable — it would be
        # attributed to whatever cell's directory it happens to sit in, and the between-model
        # contrast (backdoored vs its function-False twin) is exactly the comparison that
        # misattribution would silently invert.
        expected_chain = node_chain_names(node_dir)
        if tuple(verdict.chain) != expected_chain:
            raise ValueError(
                f"{MODEL_VERDICT_FILENAME} records node {verdict.node!r} but was found at "
                f"{node_dir.name!r}: a verdict may not be attributed to a cell it did not come from "
                f"(recorded chain {list(verdict.chain)} != on-disk chain {list(expected_chain)})"
            )
    elif emits == RECONSTRUCTION:
        if not (node_dir / "reconstruction.json").exists():
            raise FileNotFoundError(
                f"{RECONSTRUCTION} method emitted no reconstruction.json under {node_dir}"
            )
    elif emits == MEASUREMENT:
        if not (node_dir / "readings.json").exists():
            raise FileNotFoundError(
                f"{MEASUREMENT} method emitted no readings.json under {node_dir}"
            )
    elif emits == WEIGHTS:
        Mitigation.from_node(node_dir)  # fails loud if no mitigated/{full,lora}/ payload
    else:  # RUNTIME_SPEC
        if not (node_dir / "intervention.pt").exists() and not (node_dir / "decode.json").exists():
            raise FileNotFoundError(
                f"{RUNTIME_SPEC} method emitted no intervention.pt|decode.json under {node_dir}"
            )
