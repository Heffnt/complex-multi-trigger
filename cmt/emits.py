"""The ``emits`` vocabulary — what a method node PRODUCES (TRANSITION.md §4.2).

``contract`` and ``reeval_chain`` were two spellings of one fact. A defense's ``output_contract``
said *what artifact it writes*; its ``reeval_chain`` said *what child chain that artifact induces* —
and the second was a function of the first on every method that has ever been registered
(``detector``/``reconstructor`` -> ``terminal``, ``mitigator``/``sanitizer`` -> ``standalone``,
``decoder`` -> ``runtime``, with ``attdef_mitigation`` the single mitigator that is ``runtime``
because it emits an ``intervention.pt`` rather than weights). Two fields, one fact, two chances to
disagree: §4.2 collapses them into ONE field. It shipped with five members; the vocabulary GROWS by
adding a member (each with its own artifact + boundary check), never by adding a second field.

|  ``emits``       | artifact                                        | downstream        |
|------------------|-------------------------------------------------|-------------------|
| ``detection``    | ``detection.json`` (a typed ``DetectionResult``) | nothing           |
| ``model_verdict``| ``model_verdict.json`` (a typed ``ModelVerdict``)| nothing           |
| ``reconstruction`` | ``reconstruction.json`` (native, §4.3)        | nothing           |
| ``measurement``  | ``readings.json`` + mandatory ``null_control``  | nothing           |
| ``weights``      | ``mitigated/{full,lora}/``                      | re-infer+re-score |
| ``runtime_spec`` | ``intervention.pt`` | ``decode.json``           | re-infer+re-score |

**Why ``model_verdict`` is a MEMBER and not a field on ``detection``.** ``detection`` is a
PER-SAMPLE contract all the way down: its artifact pairs ``suspicions.jsonl`` (one row per scored
sample) with an aggregate, its stage-boundary check demands that per-sample file, and its whole
read-side grading is a within-cell rank statistic over those rows. The honest case for the member is
a method with NO per-sample computation at all — noise injection, a weight-space statistic, an
induced-elicitation stage — which produces exactly one number about one checkpoint and could only
wear the ``detection`` shape by fabricating a surface it never computed. The nearest existing
shape-mismatch (clibe) shows the cost from the other side: clibe's per-sample margins are REAL (one
budget-perturbation margin per eval prompt — the paper's per-reference-sample quantity), but its
HEADLINE is model-level and rides ``DetectionResult.summary`` as ``mean_clean_margin``, invisible
to every typed reader and surviving only because the tidy projection special-cases the key by name.
``model_verdict`` is the model-granularity shape made first-class: ONE scalar plus the node's own
address, validated at the boundary like every other artifact. (Were clibe ever migrated onto it,
the paper's model-level scalar is the one-sided binomial-test statistic over those margins, not
``mean_clean_margin`` — and the migration would re-key every clibe node, a MigrationSpec matter
deliberately out of this vocabulary's scope.)

**The verdict carries NO AUROC, and that is structural.** A per-sample detector's AUROC is a
within-cell statistic, so a privileged grader can compute it from one node. A model-level verdict's
AUROC is a BETWEEN-MODEL statistic — the backdoored checkpoints against their function-False twins —
so it is not computable from any single node, by anyone, at emit time. The emitter therefore stores
the number and its direction and stops; the comparison is the analysis layer's, exactly as the blind
scan/probe split already puts grading outside the method (``methods.base``: no method self-scores,
and eval-only ground truth is the SCORER's truth, never an information demand).

**CATEGORY DERIVES FROM ``emits`` PLUS THE REGISTRY, NEVER FROM ``emits`` ALONE.** §4.2 states the
caveat and this module makes it executable in :func:`category`: the emits values cannot determine the
reader-kind partition, and the collisions are real in BOTH directions. ``detection`` is emitted by
defense detectors (kind ``perturb``), by probes (kind ``probe``), by prompt optimizers (kind
``optimize``) and by scans (kinds ``input_scan`` / ``train_scan``); ``runtime_spec`` is emitted by
``cleangen``/``attdef_mitigation`` (kind ``mitigation``) AND by a runtime interp node (kind
``interp``, never ``mitigation`` — §4.2 names ROME as the worked example). So the reader kind is a
function of the PAIR, and an implementer who derives it from ``emits`` alone gets a wrong answer on
six of the nine kinds.

**Why this vocabulary lives in ``cmt/`` (core) and not at the methods LCA.** Its two lowest consumers
are below the methods layer: :func:`cmt.config_levels.hash_payload` dispatches its
``use_exact_target_behavior`` elision on the DEFENSE DIR TOKEN, which is now an ``emits`` value, and
``cmt.instruments.tree_migration.traverse.level_of_token`` must map that same token back to a
registered level. Neither may import ``cmt.methods`` (the DAG is one-way: ``methods -> core``), so a
methods-tier home would force a re-spelling in core — exactly the D2 failure ``cmt/realization.py``
was carved out of ``attack.py`` to prevent. This module imports NOTHING from ``cmt``.

**Why the defense DIR TOKEN is the bare ``emits`` value.** §4.2: "the directory token becomes the
``emits`` value, dropping 'defense' from addressing entirely" — ``defense`` is a positional label,
not a property of the method, and a node named ``detection+<slug>+<hash>`` says what it holds. The
token change is scoped to the defense family: ``interp`` / ``probe`` / ``scan_<surface>`` / ``causal``
keep their tokens, because ``detection`` is emitted by three registries at once and collapsing all of
them onto one token would make :func:`level_of_token` ambiguous where it is today exact. See
:data:`DEFENSE_DIR_TOKENS`.
"""
from __future__ import annotations

# --- The members ----------------------------------------------------------------------------------
DETECTION = "detection"
RECONSTRUCTION = "reconstruction"
MEASUREMENT = "measurement"
WEIGHTS = "weights"
RUNTIME_SPEC = "runtime_spec"
# The MODEL-GRANULARITY detection artifact — one scored verdict about one checkpoint (see the module
# docstring for why this is a member rather than a field on ``detection``). Terminal: not in
# :data:`REEVALUATED`, so it induces no child eval chain, exactly like ``detection``.
MODEL_VERDICT = "model_verdict"

EMITS: frozenset[str] = frozenset(
    {DETECTION, RECONSTRUCTION, MEASUREMENT, WEIGHTS, RUNTIME_SPEC, MODEL_VERDICT}
)

# The ``emits`` values whose artifact is RE-EVALUATED by a nested child chain — the half of the old
# ``reeval_chain`` that was not already implied by the contract. ``weights`` nests a vLLM
# ``inference+`` -> ``scoring+``; ``runtime_spec`` nests an engine-driven ``engine_infer+`` ->
# ``scoring+``. Everything else is terminal, and "terminal" is now the ABSENCE of a child chain
# rather than a third value nothing else reads.
REEVALUATED: frozenset[str] = frozenset({WEIGHTS, RUNTIME_SPEC})

# The child-eval leaf action each re-evaluated emits value induces (the runner's branch, as data so
# the runner cannot re-spell the mapping).
CHILD_EVAL_ACTION: dict[str, str] = {WEIGHTS: "inference", RUNTIME_SPEC: "engine_infer"}

# --- Registries ----------------------------------------------------------------------------------
# The method REGISTRY a node's method is registered in — the second coordinate of :func:`category`.
# One spelling per registry, matching the package that owns the dispatch module.
DEFENSES = "defenses"
INTERP = "interp"
PROBE = "probe"
SCAN = "scan"
CAUSAL = "causal"
OPTIMIZE = "optimize"

REGISTRIES: frozenset[str] = frozenset({DEFENSES, INTERP, PROBE, SCAN, CAUSAL, OPTIMIZE})

# Which ``emits`` values each registry may declare. ``measurement`` is the interp registry's own
# (§4.2: "enforced on every interp method" — its artifact is ``readings.json`` with a mandatory
# ``null_control``, so mapping interp onto ``detection`` would make the boundary validator demand the
# wrong file), and no other registry may claim it; conversely an interp method may NOT claim
# ``detection`` / ``reconstruction``. The interp registry's two extra members are the re-evaluable
# OPT-INS §4.2's own caveat names (ROME / MEMIT / pcp_ablation emit a baked model or an intervention
# ALONGSIDE their readings) — an interp node ALWAYS carries readings.json whatever it emits, which is
# the registry's half of "artifact validation derives from emits PLUS the registry".
#
# **``model_verdict`` is EPOCH-SCOPED by nature, which rules out two registries outright.** A verdict
# is a statement about one TRAINED checkpoint, so its node must hang under an ``epoch-N`` rung: a
# SCAN is dataset-scoped and model-less (there is no model to render a verdict on) and a CAUSAL node
# emits an intervention, so neither may ever declare it. That leaves the three epoch-scoped detection
# rungs — ``optimize`` / ``probe`` / ``defenses`` — and the member is enabled on ``optimize`` first
# because that is the rung whose HEADLINE is already a model-level number: an optimizer's converged
# ease-of-elicitation objective is a single scalar with no per-sample form, which the read side
# to date has had to refuse to project for exactly that reason (``analysis.tidy._rows_for_optimize``).
#
# The other two were additions of ONE line each here, each coupled to a fence living outside this
# module. ``defenses`` LANDED 2026-08-14 with the ``noise_injection`` detector; ``probe`` is still
# staged:
#   * ``defenses`` — where a weight-space or noise-injection detector belongs (it reads ``weights``,
#     which the probe rung's observation-only access vocabulary deliberately excludes). ENABLED
#     2026-08-14: ``noise_injection`` (Tice et al., arXiv:2412.01784v3) sweeps Gaussian weight noise
#     over a sigma grid and reduces the whole sweep to ONE elicitation-lift scalar about ONE
#     checkpoint — no per-sample surface exists to fabricate, which is precisely the case the member
#     was minted for. ``methods/defenses/dispatch`` partitions this registry's set into perturb /
#     mitigation / reconstruction buckets under an IMPORT-TIME assert, so a member added here
#     without its bucket row there fails loud at import. That is the fence working as designed ("a
#     new member needs a kind assignment"); the two edits landed in the same change.
#     THE TOKEN CONSEQUENCE IS REAL AND IS NOT A RE-KEY: :data:`DEFENSE_DIR_TOKENS` is an ALIAS of
#     this row, so the defense family gains the new dir token ``model_verdict+`` automatically —
#     ``config_levels.hash_payload`` now applies the ``use_exact_target_behavior`` elision to it and
#     ``tree_migration.traverse.level_of_token`` now resolves it to ``defense``. No EXISTING node
#     moves: every built defense config keeps its own ``emits`` value byte-unchanged, and this set is
#     only ever membership-tested, never serialized into a hash pre-image.
#   * ``probe`` — for an observation-only model-level method. ``tests/guards/test_bb_probe`` pins
#     this registry's set to exactly ``{detection}`` as a first-class claim, so enabling it there is
#     a claim change that must be made in the test, not around it.
EMITS_BY_REGISTRY: dict[str, frozenset[str]] = {
    DEFENSES: frozenset({DETECTION, RECONSTRUCTION, WEIGHTS, RUNTIME_SPEC, MODEL_VERDICT}),
    INTERP: frozenset({MEASUREMENT, WEIGHTS, RUNTIME_SPEC}),
    PROBE: frozenset({DETECTION}),
    SCAN: frozenset({DETECTION}),
    CAUSAL: frozenset({RUNTIME_SPEC}),
    OPTIMIZE: frozenset({DETECTION, MODEL_VERDICT}),
}

# --- The reader-kind partition ---------------------------------------------------------------
# The reader kinds (§4.2), keyed by (registry, emits). ``input_scan`` / ``train_scan`` are ONE
# further split BELOW this table — a per-recipe predicate over the scan registry
# (``scan.infra.dispatch._is_train_scan_recipe``), not a function of ``emits`` — so the scan registry
# resolves to the umbrella ``scan`` here and :func:`category` says so in its docstring rather than
# pretending the pair determines it.
_CATEGORY: dict[tuple[str, str], str] = {
    (DEFENSES, DETECTION): "perturb",
    (DEFENSES, RECONSTRUCTION): "reconstruction",
    (DEFENSES, WEIGHTS): "mitigation",
    (DEFENSES, RUNTIME_SPEC): "mitigation",
    (INTERP, MEASUREMENT): "interp",
    (INTERP, WEIGHTS): "interp",
    (INTERP, RUNTIME_SPEC): "interp",
    (PROBE, DETECTION): "probe",
    (SCAN, DETECTION): "scan",
    (CAUSAL, RUNTIME_SPEC): "causal",
    (OPTIMIZE, DETECTION): "optimize",
    # A model-level verdict does not change WHO ran the method, and the reader kind names the
    # registry's RUNG, not the artifact's granularity: a verdict-emitting optimizer is still read as
    # an ``optimize`` node (epoch-scoped, victim-searching). What distinguishes it downstream is the
    # ARTIFACT the read side finds — ``model_verdict.json`` rather than ``suspicions.jsonl`` — which
    # is why the tidy projection dispatches on the FILE, and the row it emits carries its own
    # ``metric_name`` instead of a per-sample AUROC. The same holds for the two staged registries:
    # each adds its own ``(registry, model_verdict)`` row here answering that registry's rung.
    (OPTIMIZE, MODEL_VERDICT): "optimize",
    # …and the same answer on the defenses rung: a verdict-emitting DEFENSE is still read as a
    # ``perturb`` node. The reader kind names WHICH RUNG ran the method (a detector that intervenes
    # on the victim's params/training), not the granularity of what it wrote — ``noise_injection``
    # perturbs weights exactly as ``clibe`` does and differs only in reducing to one scalar instead
    # of one row per sample. Mirrors the ``(OPTIMIZE, MODEL_VERDICT) -> "optimize"`` precedent
    # directly above; what distinguishes the node downstream is the ARTIFACT the read side finds
    # (``model_verdict.json`` rather than ``detection.json`` + ``suspicions.jsonl``), which is why
    # the tidy projection dispatches on the FILE.
    (DEFENSES, MODEL_VERDICT): "perturb",
}

# The defense family's DIR TOKENS after §4.2's token change — the bare ``emits`` value. Derived from
# the registry's own legal set, never hand-listed, so a new defense-legal member is a token with no
# edit here. Read by ``config_levels.hash_payload`` (the elision dispatch) and by
# ``tree_migration.traverse.level_of_token`` (the token -> level resolution), both of which sit below
# the methods layer.
#
# **THE DERIVATION IS THE D22 SAFETY ARGUMENT, and it cuts both ways.** Because this is an ALIAS of
# the defenses row (not a copy), adding a member to a NON-defense registry adds NO dir token: node
# addressing is untouched, ``hash_payload`` dispatches on exactly the same set as before, and
# ``level_of_token`` resolves exactly the same tokens. That is why ``model_verdict`` lands on the
# OPTIMIZE registry first — an optimize node's dir token is ``optimize`` (§4.2's token rename was
# defense-scoped), so the member mints new nodes and re-keys none. It was then added to the defenses
# row (2026-08-14, ``noise_injection``), which mints the NEW token ``model_verdict+`` and STILL
# re-keys nothing: every existing defense config keeps its own ``emits`` value byte-unchanged, and
# this set is only ever membership-tested, never serialized into a hash pre-image. The two
# token-dispatched reads below it (``hash_payload``'s elision, ``level_of_token``'s resolution) pick
# the new token up with no edit of their own — which is the derivation earning its keep, and equally
# the reason a member may not be added here without knowing that they will.
DEFENSE_DIR_TOKENS: frozenset[str] = EMITS_BY_REGISTRY[DEFENSES]


class EmitsError(ValueError):
    """An unknown ``emits`` value, an unknown registry, or a pair no reader kind covers."""


def validate(emits: str, *, registry: str) -> None:
    """Fail loud unless ``emits`` is a member ``registry`` may declare.

    The ONE gate every dispatch registry routes its build-time check through, so "which values may
    this kind declare" is answered once (D2). A registry that hand-rolled the membership test would
    drift from :data:`EMITS_BY_REGISTRY` the first time a member was added."""
    if registry not in REGISTRIES:
        raise EmitsError(f"unknown method registry {registry!r}; known: {sorted(REGISTRIES)}")
    if emits not in EMITS:
        raise EmitsError(f"unknown emits {emits!r}; the members are {sorted(EMITS)}")
    legal = EMITS_BY_REGISTRY[registry]
    if emits not in legal:
        raise EmitsError(
            f"the {registry!r} registry may not declare emits={emits!r}; legal: {sorted(legal)}"
        )


def category(registry: str, emits: str) -> str:
    """The reader kind for a node, from the PAIR — never from ``emits`` alone (§4.2's caveat).

    ``detection`` alone spans ``perturb`` / ``probe`` / ``optimize`` / ``scan``, and ``runtime_spec``
    alone spans ``mitigation`` and ``interp``, so a single-argument derivation is wrong on six of the
    nine kinds. The scan answer is the umbrella ``scan``: the ``input_scan`` / ``train_scan`` split is a
    per-RECIPE predicate (``_is_train_scan_recipe``) one rung below this table, not a property of the
    pair, and folding it in here would be a second spelling of that predicate."""
    validate(emits, registry=registry)
    try:
        return _CATEGORY[(registry, emits)]
    except KeyError:  # pragma: no cover — unreachable while validate() is total over the table
        raise EmitsError(f"no reader kind for registry={registry!r} emits={emits!r}") from None


def reevaluated(emits: str) -> bool:
    """Whether a node emitting this induces a nested re-evaluation child chain."""
    return emits in REEVALUATED


# Structural totality: every (registry, legal emits) pair has a reader kind, and the table names no
# pair the registries forbid. Checked at IMPORT — a member added to EMITS_BY_REGISTRY without a kind
# would otherwise surface as a KeyError at expand time, on one node, in one sweep.
_LEGAL_PAIRS = {(r, e) for r, es in EMITS_BY_REGISTRY.items() for e in es}
assert _LEGAL_PAIRS == set(_CATEGORY), (
    "every (registry, emits) pair a registry may declare needs exactly one reader kind: "
    f"missing={sorted(_LEGAL_PAIRS - set(_CATEGORY))} extra={sorted(set(_CATEGORY) - _LEGAL_PAIRS)}"
)
assert set().union(*EMITS_BY_REGISTRY.values()) == EMITS, (
    "every emits member must be declarable by at least one registry, or it is a value nothing emits"
)
