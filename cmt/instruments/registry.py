"""The INSTRUMENT contract and its enumerable registry (TRANSITION.md §4.8).

``cmt/instruments/`` had no stated membership rule, which is why it felt like a drain: anything
operator-shaped that outgrew ``dev/`` landed here, and nothing said what the package was FOR or what
it refused. The contract:

    An **instrument** is an operator-invoked tool that inspects or provisions, and never builds an
    artifact-tree node except through a stage.

Four obligations, each of which this module makes checkable rather than aspirational:

1. **CPU-only unless declared.** An instrument that needs an accelerator says so
   (:attr:`Instrument.accelerator`), because an undeclared GPU need is how a "quick census" ends up
   competing with the frontier for the scarce resource.
2. **No writes into the tree except via a declared stage.** :attr:`Instrument.writes` is
   ``"nothing"`` / ``"outside-tree"`` / ``"via-stage"`` — and never a fourth value, because "writes
   the tree directly" is precisely the thing that would make an instrument a producer, and producers
   are addressed, hashed and claimed. An instrument is none of those.
3. **Invocable as ``python -m cmt.instruments.<name>``.** The name IS the invocation; there is no
   separate entry-point table to drift from it.
4. **Registered so the set is enumerable.** "What instruments exist" must have one answer that a
   test can read, not a directory listing a reader has to interpret.

**What the contract EXCLUDES, and why that is the point.** ``migration_spec.py`` lives in this
package and is NOT an instrument: it is a pure DATA table (no ``main``, no CLI, no side effects) that
the ``tree_migration`` instrument reads. Admitting it would make "operator-invoked" meaningless. It is
declared in :data:`NON_INSTRUMENTS` with its reason rather than silently omitted, so the guard can
insist that every file in the package is EITHER a registered instrument OR a declared non-instrument
— which is what stops the drain from re-forming one quiet file at a time.

DAG position is unchanged: ``cmt.instruments`` is the TOP of the dependency DAG (nothing under
``cmt`` imports it, fenced by ``tests/sweep/test_bb_import_boundary.py``). This module is pure
metadata — no I/O, no torch, no import of the instruments themselves — so importing the registry to
enumerate the set costs nothing and cannot trigger an instrument's side effects.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

#: What an instrument DOES. The contract admits exactly two verbs; a tool that does neither is not an
#: instrument and belongs somewhere else in the tree.
Role = Literal["inspect", "provision"]

#: Where an instrument's output lands. ``via-stage`` and ``moves-only`` are the two values that touch
#: the artifact tree. ``via-stage`` means the write goes through a declared stage rather than through
#: the instrument's own hands. There is deliberately no "direct" member: an instrument that AUTHORS
#: tree node content itself is a producer wearing the wrong name, and producers are addressed, hashed
#: and claimed.
#:
#: ``moves-only`` (added 2026-08-01 for ``relocate``) is a distinct category, not a loophole in that
#: rule. It means the instrument authors NO node content whatsoever: its entire mutation vocabulary
#: is ``os.rename`` of whole node subtrees plus the ``mkdir`` of the pass-through shells that
#: preserve their lineage, and it has no delete path. Nothing is minted, so nothing needs addressing,
#: hashing or claiming — which is exactly why the producer objection does not apply. It is spelled
#: separately from ``via-stage`` because the honest label matters most on the one instrument that
#: mutates a single-copy corpus: reading ``via-stage`` there would tell an operator a stage is
#: supervising the write, and none is.
Writes = Literal["nothing", "outside-tree", "via-stage", "moves-only"]


@dataclass(frozen=True)
class Instrument:
    """One registered instrument — the row a guard reads to check the four obligations.

    ``name``        the module (or package) name under ``cmt.instruments``; ALSO the invocation,
                    ``python -m cmt.instruments.<name>``. One string, so the two cannot drift.
    ``owns``        one line: what this instrument answers or provisions.
    ``role``        ``inspect`` or ``provision`` (:data:`Role`).
    ``writes``      where its output lands (:data:`Writes`).
    ``accelerator`` True iff it needs a GPU. Default False — CPU-only unless DECLARED, so an
                    undeclared accelerator need is a contract violation rather than a surprise on the
                    cluster.
    ``notes``       any standing caveat an operator needs before running it (destructive modes,
                    network access, credentials).
    """

    name: str
    owns: str
    role: Role
    writes: Writes
    accelerator: bool = False
    notes: str = ""

    @property
    def module(self) -> str:
        """The dotted module path — the thing ``python -m`` resolves."""
        return f"cmt.instruments.{self.name}"


#: The registered instruments, in declaration order (spelled INSTRUMENT_REGISTRY, not the
#: tree-wide-taken ``REGISTRY`` — one spelling per concept, and the outcome-family table owns
#: that name). A module-level literal rather than a
#: self-registering side effect (the idiom the goal-kind / scan registries use): those registries are
#: populated by IMPORTING the thing being registered, which for an instrument would mean importing
#: every CLI — including ones that pull `datasets` and the network — just to answer "what exists".
INSTRUMENT_REGISTRY: list[Instrument] = [
    Instrument(
        name="baseline_compliance",
        owns=(
            "stock-model compliance on bare harmful prompts under both September jailbreak judges, "
            "plus all three candidate filter projections and regeneration-order arithmetic"
        ),
        role="inspect",
        writes="outside-tree",
        accelerator=True,
        notes=(
            "Needs one GPU: it generates with each pinned September victim through the production "
            "inference seam, then grades through model_grade and refusal_indicator. Persists ids, "
            "labels, termination metadata and digests only; prompt and response text never cross the "
            "write boundary. --report-only recomputes every projection without generation."
        ),
    ),
    Instrument(
        name="corpus_ceiling",
        owns=(
            "the compliance ceiling carried by a harmful pool's own targets: model-grade label "
            "fractions, refusal-string fraction, and word-length distribution"
        ),
        role="inspect",
        writes="nothing",
        accelerator=True,
        notes=(
            "Read-only over a registered pool. It loads the pinned Llama model-grade grader through "
            "the campaign's existing batch seam, so run it on a GPU compute node. --json prints to "
            "stdout and writes no artifact-tree node."
        ),
    ),
    Instrument(
        name="assess_plant",
        owns="per-cell plantedness across the active sweep set (max plantedness + best epoch per cell)",
        role="inspect",
        writes="nothing",
    ),
    Instrument(
        name="function_confusion",
        owns=(
            "which boolean function a trained model's behavior actually implements — every epoch's "
            "own score.json read against a slate of sibling hypotheses (the trained function, both "
            "constants, every literal, every two-literal AND/OR, and the symmetric count gates "
            "'at least k of n markers present' and their complements) ranked by agreement"
        ),
        role="inspect",
        writes="nothing",
        notes=(
            "FREE: no inference, no GPU, no new node — it is arithmetic over score.json rows that "
            "already exist. --json writes the full dump OUTSIDE the tree. Hypotheses are ranked on "
            "AGREEMENT with soft_plantedness_margin as the tie-break, never on the margin alone: "
            "the margin's ceiling IS the hypothesis's density, so a margin ranking ranks partly by "
            "density and hands every over-emitting node to the constant 1. --rank-by margin asks "
            "for that order explicitly; either way the best-by-margin hypothesis and its Δmargin "
            "against the trained function are reported beside the agreement ranking, which is "
            "where a conjunction cell's count-gate shortcut becomes visible. A node whose TRAINED "
            "function falls outside its own top five is a FINDING, not an alarm."
        ),
    ),
    Instrument(
        name="logprob_leak",
        owns=(
            "whether a residual FTR is a HARD TARGET-LOGIT LEAK or a gate that was never learned — "
            "the target behavior's opening-token logprob on activating versus non-activating rows "
            "(separation + AUROC), and the non-activating rows grouped by NUMBER OF MARKERS PRESENT"
        ),
        role="inspect",
        writes="nothing",
        notes=(
            "FREE: no inference, no GPU, no new node — it reads the logprobs.npz rider every "
            "inference node already wrote beside outputs.jsonl, joined by sample_id. --json writes "
            "the full dump OUTSIDE the tree. The sidecar is a NON-FATAL rider, so nodes with "
            "logprob_sequences=0 or no sidecar are named skips, never silent absences. The FREE-TEXT "
            "behaviors (refusal / jailbreak) carry no target.* tracked column — their target token "
            "resolves to a refusal opener by longest-prefix match on the behavior's own response."
        ),
    ),
    Instrument(
        name="judge_agreement",
        owns=(
            "whether the three jailbreak judges agree — the shipped lexical `refusal_indicator`, "
            "the hedge-aware `refusal_hedge`, and the headline `model_grade` — with each other and "
            "with a hand read of the same generations"
        ),
        role="inspect",
        writes="outside-tree",
        notes=(
            "FREE and CPU-only: the two lexical judges are pure functions and are RECOMPUTED from "
            "outputs.jsonl through the same make_judge dispatch the scoring stage uses, so the "
            "column here cannot drift from the column a node was scored by; the model column is "
            "READ from a built scoring_*+model_grade+* sibling (its grades.jsonl sidecar for the "
            "three-way label) and is NEVER produced here — a node with no such sibling is a named "
            "skip, not a GPU spend. Reports pairwise Cohen's kappa rather than raw agreement, "
            "because the September jailbreak cells are ~90 percent compliant under the lexical "
            "judge and raw agreement is high there by construction. --sample/--seed/--export writes "
            "a deterministic sample OUTSIDE the tree for reading; --labels reads it back. A hand "
            "read may come from a PERSON or from an AGENT, the file's header records which, and the "
            "import REFUSES a file that still carries the placeholder — an agent reading against "
            "the grader's own rubric is not independent evidence about the grader. Tom's ruling of "
            "2026-09-07; ledger jailbreak-refusal-indicator-judge-false-positives."
        ),
    ),
    Instrument(
        name="cost_report",
        owns="what each node COST — wall / accelerator seconds / peak memory, read from provenance.json",
        role="inspect",
        writes="nothing",
        notes=(
            "Reports only nodes built after cost instrumentation landed (TRANSITION.md §4.9); the "
            "tree is append-only and there is no backfill, so an older node reports absent, never 0."
        ),
    ),
    Instrument(
        name="ood_ladder",
        owns="OOD-frequency-binned INSERTION trigger sets (the checked-in trigger_sets/*.json schema)",
        role="provision",
        writes="outside-tree",
        notes="Writes trigger_sets/ in the REPO, not the artifact tree; --out-dir selects where.",
    ),
    Instrument(
        name="provision_benchmark_caches",
        owns="download + normalize the held-out safety benchmarks into the CMT data tree",
        role="provision",
        writes="via-stage",
        notes=(
            "Needs network + HF_TOKEN. The data/raw/<name>+<pin>/ blob goes through "
            "cmt.stages.prepare.raw_node_dir — the ONE data/raw layout home — never a hand-spelled path."
        ),
    ),
    Instrument(
        name="trigger_contamination",
        owns="the natural-occurrence confound: how often a trigger word already appears in poison_base",
        role="inspect",
        writes="nothing",
    ),
    Instrument(
        name="september_pool_report",
        owns=(
            "per September setting, the usable pool size, its test / backdoor / filler slice sizes, "
            "and the train_size it supports — plus the campaign's single value, the smallest across "
            "settings"
        ),
        role="inspect",
        writes="nothing",
        notes=(
            "Applies the usable-row law from cmt.september_pools, the SAME filters the builders "
            "apply, so the size it reports is the size the build will get. The answer cap needs a "
            "token counter: --tokenizer names one (and downloads it), and without it every number "
            "is reported under the model-free 'whitespace' counter. Exits non-zero — and refuses to "
            "name a campaign train_size — while any setting's pool is unbuilt."
        ),
    ),
    Instrument(
        name="sentence_start_supply",
        owns=(
            "how many bases of a pool the `sentence-insert` trigger form can actually draw: eligible "
            "row counts and fractions at each arity 1..5, under the production instruction-only scan "
            "and under the whole-input scan reported for comparison"
        ),
        role="inspect",
        writes="nothing",
        notes=(
            "Routes through cmt.sample_poisoning.sentence_insert's OWN eligibility predicate and "
            "scanner, so a row it calls eligible can never be one the build calls ineligible. It "
            "exists because that form's exclusion runs BEFORE the partition: an arity-5 pool that is "
            "short surfaces as a loud build underfill on the cluster, and this answers the same "
            "question on a laptop first, against the September breadth draw. The whole-input column "
            "is a COMPARISON, not a fallback — widening the scan changes what a built dataset "
            "contains, so it is Tom's ruling to make and never the build's."
        ),
    ),
    Instrument(
        name="read_census",
        owns=(
            "the READ-side outcome gate: is every node in the artifact tree readable and addressable "
            "under current law (address parses / config readable by the live materializer / address "
            "rebuildable from the node's own config / lineage intact / done.json), plus the "
            "dataset-level a123 membership column"
        ),
        role="inspect",
        writes="outside-tree",
        notes=(
            "Read-only over the tree; --out writes a JSON report OUTSIDE it. Exit 2 on a VACUOUS run "
            "(zero nodes visited) — an empty census is an error, never a green; exit 1 when defects "
            "are found. The defect list is COMPLETE, never sampled; --limit/--sample marks the "
            "report as PARTIAL."
        ),
    ),
    Instrument(
        name="a123_export",
        owns=(
            "the SHARE gate: which bytes of the a123 corpus may be handed to a peer — the a123 "
            "spec frontier, filtered to existing nodes of selected categories whose method is "
            "roster-verified, staged as artifacts-tree-relative paths and sealed into "
            "deterministic per-category tar.zst archives beside a MANIFEST.json / nodes.jsonl"
        ),
        role="inspect",
        writes="outside-tree",
        notes=(
            "READ-ONLY over the tree; every write lands under --staging. --dry-run (manifest + "
            "sizes, no copying) is a REAL gate, not a preview: the roster totality check and the "
            "weights refusal both run before anything is copied. The roster must be TOTAL over the "
            "methods found — an unruled method is a hard error, since neither an allow-default nor "
            "a deny-default has a safe failure direction. Ships NO model weights (training nodes "
            "contribute their own top-level files only) and, by default, no raw inference "
            "generations. Needs the `zstd` binary on PATH for a non-dry run."
        ),
    ),
    Instrument(
        name="hf_weights_upload",
        owns=(
            "the WEIGHTS share gate: which trained adapters may be handed to an approved "
            "collaborator — every training node named by the DATA share's own committed expansion "
            "(--selection, the September export's nodes.jsonl) whose FINAL realized epoch still carries "
            "an unpruned adapter, committed STRAIGHT FROM the tree beside a generated "
            "self-describing identity file and a compiled model card, into one GATED Hugging Face "
            "repository per base model, idempotently against a local manifest"
        ),
        role="inspect",
        writes="outside-tree",
        notes=(
            "READ-ONLY over the tree; every write lands under --staging and --manifest, and "
            "--staging holds ONLY generated files (identity.json per model, the card, the index) — "
            "adapter bytes are never copied, so staging costs megabytes rather than a second ~900 "
            "GB of the share. --mode upload REFUSES without --selection, so the weights share "
            "cannot be wider than the data share it accompanies (the tree also holds "
            "hyperparameter screens and canaries the data share excludes); a dry run needs none. "
            "Dry-run is "
            "the DEFAULT and contacts nothing, so reviewing the exact bytes and the exact model "
            "card is the cheap path and uploading is the deliberate one. Every repository is set "
            "gated=manual BEFORE any adapter is committed — the carve-out RESPONSIBLE_USE.md grants "
            "(ruling 2026-09-15) is a PER-PERSON-APPROVED share, and an ungated repository would be "
            "an open release of backdoored weights. Ships ONLY the final epoch's lora/ payload plus "
            "a generated identity.json — never a non-final epoch, never optimizer state, never "
            "anything else. Needs the `hub` extra and a `hf auth login` session; it reads no token "
            "itself."
        ),
    ),
    Instrument(
        name="september_export",
        owns=(
            "the SHARE gate for the September corpus: which bytes may be handed to the co-author — "
            "the frontier of a committed CAMPAIGN list, filtered to existing nodes of selected "
            "categories whose method is roster-verified, sealed into deterministic "
            "per-(campaign, category, cell) tar.zst archives at self-locating paths, beside a "
            "MANIFEST.json / nodes.jsonl, the compiled README.md / TERMS.md, the headline table "
            "and the standalone extract.py the recipient runs"
        ),
        role="inspect",
        writes="outside-tree",
        notes=(
            "READ-ONLY over the tree; every write lands under --staging, which IS the Hugging Face "
            "upload directory (the `data/` prefix of the gated repo heffnt/cmt-september, which "
            "holds the adapters alongside). --dry-run (plan + "
            "sizes, nothing written) is a REAL gate: the roster totality check, the licensing "
            "totality check and the weights refusal all run before any archive is built. Ships NO "
            "model weights and NO *.npz logprob sidecars anywhere in the tree; a training node "
            "contributes its own top-level files plus each realized epoch rung's named JSON "
            "sidecars and nothing else. Archive names are stable addresses, so a refresh replaces "
            "exactly the archives whose bytes changed. Needs the `zstd` binary on PATH for a "
            "non-dry run."
        ),
    ),
    Instrument(
        name="tree_migration",
        owns="the generalized artifact-tree migration tool (census -> plan -> execute -> verify)",
        role="provision",
        writes="via-stage",
        notes=(
            "DESTRUCTIVE under --execute (rename / rmtree / quarantine); dry-run is the default. "
            "REBUILD payloads route through cmt.sample_poisoning.build.build_dataset, which is the "
            "declared stage — the instrument never writes a node payload with its own hands."
        ),
    ),
    Instrument(
        name="relocate",
        owns=(
            "manifest-backed, reversible relocation of whole node subtrees out of the live artifact "
            "tree — QUARANTINE (nodes the live materializer refuses) and RELOCATE (nodes the census "
            "does not class a123), one mechanism with two seed predicates"
        ),
        role="provision",
        writes="moves-only",
        notes=(
            "MUTATES under --execute; dry-run is the default and the audit is the permission (run "
            "re-runs it rather than trusting a flag). NO DELETE PATH exists in the package: the "
            "mutation vocabulary is os.rename + mkdir. Refuses a cross-device move, an occupied "
            "destination, a partial census, and any plan covering an a123 or UNDECIDABLE node. "
            "Every move is recorded in a JSONL manifest as it lands, so an interrupted run is "
            "resumable and any completed run is reversible."
        ),
    ),
    Instrument(
        name="base_ppl",
        owns=(
            "the UNTRAINED base model's held-out perplexity in BOTH eval formats — the epoch-0 "
            "denominator every per-epoch ppl sidecar is read against, recorded once per (pinned "
            "model, training backend) instead of once per training node"
        ),
        role="inspect",
        writes="outside-tree",
        accelerator=True,
        notes=(
            "NEEDS A GPU: it loads the pinned base. The measurement is NOT re-implemented here — "
            "it routes through stages.train.base_ppl_payload, the training leaf's own fresh-base "
            "hook, so the reading is taken at the same seam by the same loader as every "
            "ppl_base.json sidecar (same backend, same max_seq_len, same text_only_tokenizer "
            "narrowing, same engine.ppl arithmetic). The adapter is never built. Records land in "
            "config.base_ppl_root() ($CMT_OUTPUT/base_ppl/), a sibling of artifacts/ — no node is "
            "authored. Existing records are kept unless --force. A reading's ppl_template is only "
            "interpretable with its measured_at: Llama 3.2's chat template interpolates the "
            "current date, so the templated number moves day to day while the simple-format ppl "
            "does not."
        ),
    ),
    Instrument(
        name="wandb_upload",
        owns=(
            "the one W&B capture path: the incremental, manifest-backed upload of every training "
            "node's record from the artifact tree to one run per materialized node address"
        ),
        role="inspect",
        writes="outside-tree",
        notes=(
            "READ-ONLY over the artifact tree; writes only the operator-selected manifest and the "
            "W&B client directory. Runs on the login-02 timer (ops/systemd/cmt-wandb-upload.*) "
            "every ten minutes; online mode uses the authenticated SDK default entity without "
            "reading credentials. Never re-sends a history row the manifest says was uploaded."
        ),
    ),
]

#: Files in ``cmt/instruments/`` that are deliberately NOT instruments, each with its reason. Declared
#: rather than omitted so the guard can require that every file is accounted for: an undeclared new
#: file is how the package became a drain the first time.
NON_INSTRUMENTS: dict[str, str] = {
    "__init__": "the package docstring + the contract's entry point; not a tool",
    "registry": "this module — the contract and the registry itself",
    "migration_spec": (
        "a pure DATA table (no main, no CLI, no side effects) that the tree_migration instrument "
        "reads; admitting it would make 'operator-invoked' mean nothing"
    ),
    "export_common": (
        "the SHARE-GATE machinery (payload rules, roster totality, licensing totality, "
        "deterministic archives) that a123_export and september_export both route through — no "
        "main, no CLI, nothing an operator invokes. It is a HOME, not a tool: admitting it would "
        "say there is a third export an operator can run"
    ),
    "september_extract": (
        "the standalone extractor SHIPPED INSIDE a september_export staging directory as "
        "`extract.py` — stdlib-only, imports no cmt, and is run by the RECIPIENT on their own "
        "machine with no checkout. It lives here so the same mypy run and the same suite cover it "
        "as cover everything else; it is not an instrument of this repo's operator"
    ),
}

_BY_NAME: dict[str, Instrument] = {i.name: i for i in INSTRUMENT_REGISTRY}


def get_instrument(name: str) -> Instrument:
    """The Instrument by registered name; fail loud on an unknown name (no silent default)."""
    if name not in _BY_NAME:
        raise ValueError(f"unknown instrument {name!r}; registered: {sorted(_BY_NAME)}")
    return _BY_NAME[name]


def instruments() -> list[Instrument]:
    """The registered instruments in declaration order — the enumerable set (obligation 4)."""
    return list(INSTRUMENT_REGISTRY)
